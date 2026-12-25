# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable  # noqa: TC003 - registry annotation resolution
from typing import TYPE_CHECKING, ClassVar
from weakref import WeakValueDictionary

from pyrit.common import default_values
from pyrit.exceptions import EmptyResponseException, PyritException, RateLimitException, pyrit_target_retry
from pyrit.exceptions.exception_classes import ServerErrorException
from pyrit.models import ComponentIdentifier, Message, MessagePiece, construct_response_from_request
from pyrit.prompt_target.common.prompt_target import PromptTarget
from pyrit.prompt_target.common.target_capabilities import CapabilityName, TargetCapabilities
from pyrit.prompt_target.common.target_configuration import TargetConfiguration
from pyrit.prompt_target.common.utils import limit_requests_per_minute

if TYPE_CHECKING:
    from microsoft_agents.activity import Activity
    from microsoft_agents.copilotstudio.client import CopilotClient

logger = logging.getLogger(__name__)

# The client reports a failed request as "Error sending request: <status>" without the status as a field.
# Matched in full, so a port number in a connection error is never read as a status.
_STATUS_IN_CLIENT_ERROR = re.compile(r"Error sending request: (\d{3})")

# The target has no way to pass a custom cloud address, and the client treats UNKNOWN as the public cloud.
_UNSUPPORTED_CLOUDS = frozenset({"OTHER", "UNKNOWN"})


class CopilotStudioTarget(PromptTarget):
    """
    A PromptTarget for agents built in Microsoft Copilot Studio.

    The target uses the Copilot Studio client from the Microsoft 365 Agents SDK
    (`microsoft-agents-copilotstudio-client`), which connects to a published agent with the user's
    Entra token. This works with the default "Authenticate with Microsoft" setting of new agents,
    unlike Direct Line.

    Each PyRIT conversation maps to one Copilot Studio conversation. The first turn starts the
    conversation, which runs the agent's Conversation Start topic, and sends the prompt to it; later
    turns reuse the Copilot Studio conversation ID, so the agent keeps its own state across turns.
    The text of the agent's message activities in a turn is joined into one response.
    """

    ENVIRONMENT_ID_ENVIRONMENT_VARIABLE: str = "COPILOT_STUDIO_ENVIRONMENT_ID"
    AGENT_IDENTIFIER_ENVIRONMENT_VARIABLE: str = "COPILOT_STUDIO_AGENT_IDENTIFIER"

    not_saveable_reason: ClassVar[str | None] = (
        "It needs a Microsoft Entra user token, which saved targets can't hold yet."
    )
    environment_backed_parameters: ClassVar[frozenset[str]] = frozenset({"environment_id", "agent_identifier"})

    _DEFAULT_CONFIGURATION: TargetConfiguration = TargetConfiguration(
        capabilities=TargetCapabilities(
            supports_multi_turn=True,
            input_modalities=frozenset({frozenset(["text"])}),
        )
    )

    def __init__(
        self,
        *,
        auth_token: str | Callable[[], Awaitable[str]],
        environment_id: str | None = None,
        agent_identifier: str | None = None,
        cloud: str | None = None,
        max_requests_per_minute: int | None = None,
        custom_configuration: TargetConfiguration | None = None,
    ) -> None:
        """
        Initialize the CopilotStudioTarget.

        Args:
            auth_token (str | Callable[[], Awaitable[str]]): Entra user token for the Power Platform API
                (`https://api.powerplatform.com/.default` in the public cloud), or an async provider
                that returns one. The provider is called before every turn and owns token refresh.
                The signed-in user needs the delegated `CopilotStudio.Copilots.Invoke` permission.
            environment_id (str | None): Power Platform environment ID of the agent. Defaults to the
                `COPILOT_STUDIO_ENVIRONMENT_ID` environment variable.
            agent_identifier (str | None): Schema name of the agent, for example `cr123_myAgent`.
                Defaults to the `COPILOT_STUDIO_AGENT_IDENTIFIER` environment variable.
            cloud (str | None): Name of a `PowerPlatformCloud` member, for example "PROD" or "GOV".
                "OTHER" and "UNKNOWN" are not accepted. Defaults to None, which means "PROD", the public cloud.
            max_requests_per_minute (int | None): Rate limit for requests to the agent.
            custom_configuration (TargetConfiguration | None): Custom target capabilities override.

        Raises:
            ImportError: If the Copilot Studio client is not installed.
            ValueError: If the token, environment ID, agent identifier, cloud or capabilities are invalid.
        """
        try:
            from microsoft_agents.copilotstudio.client import PowerPlatformCloud
        except ImportError as exc:
            raise ImportError(
                "The microsoft-agents-copilotstudio-client package is required for CopilotStudioTarget. "
                "Install it with `pip install pyrit[copilot-studio]`."
            ) from exc

        if isinstance(auth_token, str) and not auth_token.strip():
            raise ValueError("auth_token must not be blank.")
        if custom_configuration:
            self._validate_capabilities(custom_configuration.capabilities)

        resolved_environment_id = default_values.get_required_value(
            env_var_name=self.ENVIRONMENT_ID_ENVIRONMENT_VARIABLE, passed_value=environment_id
        )
        resolved_agent_identifier = default_values.get_required_value(
            env_var_name=self.AGENT_IDENTIFIER_ENVIRONMENT_VARIABLE, passed_value=agent_identifier
        )
        allowed_clouds = [name for name in PowerPlatformCloud.__members__ if name not in _UNSUPPORTED_CLOUDS]
        resolved_cloud = "PROD" if cloud is None else cloud.upper()
        if resolved_cloud not in allowed_clouds:
            raise ValueError(
                f"Unsupported Copilot Studio cloud '{cloud}'. Expected one of: {', '.join(allowed_clouds)}."
            )

        super().__init__(
            max_requests_per_minute=max_requests_per_minute,
            custom_configuration=custom_configuration,
        )

        self._auth_token = auth_token
        self._environment_id: str = resolved_environment_id
        self._agent_identifier: str = resolved_agent_identifier
        self._cloud: str = resolved_cloud
        self._copilot_conversation_ids: dict[str, str] = {}
        self._conversation_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier(
            params={
                "environment_id": self._environment_id,
                "agent_identifier": self._agent_identifier,
                "cloud": self._cloud,
            }
        )

    @staticmethod
    def _validate_capabilities(capabilities: TargetCapabilities) -> None:
        if not capabilities.supports_multi_turn:
            raise ValueError("CopilotStudioTarget requires supports_multi_turn=True because the agent keeps state.")
        for name, modalities in (
            ("input", capabilities.input_modalities),
            ("output", capabilities.output_modalities),
        ):
            if modalities != frozenset({frozenset({"text"})}):
                raise ValueError(f"CopilotStudioTarget only supports text {name} modality.")
        for capability in CapabilityName:
            if capability not in (CapabilityName.MULTI_TURN, CapabilityName.RESPONSES) and capabilities.includes(
                capability=capability
            ):
                raise ValueError(f"CopilotStudioTarget does not support {capability.value}.")

    def apply_capabilities(self, *, capabilities: TargetCapabilities) -> None:
        """Replace capabilities only if the text-only adapter can implement them."""
        self._validate_capabilities(capabilities)
        super().apply_capabilities(capabilities=capabilities)

    def _validate_request(self, *, normalized_conversation: list[Message]) -> None:
        self._validate_capabilities(self.capabilities)
        super()._validate_request(normalized_conversation=normalized_conversation)

    async def reset_conversation_async(self, *, conversation_id: str) -> None:
        """
        Forget the Copilot Studio conversation held for a PyRIT conversation.

        Args:
            conversation_id (str): PyRIT conversation ID.
        """
        lock = self._conversation_locks.setdefault(conversation_id, asyncio.Lock())
        async with lock:
            self._copilot_conversation_ids.pop(conversation_id, None)

    async def _get_token_async(self) -> str:
        token = self._auth_token if isinstance(self._auth_token, str) else await self._auth_token()
        if not isinstance(token, str) or not token.strip():
            raise ValueError("The Copilot Studio token provider must return a non-empty token string.")
        return token

    async def _create_client_async(self) -> CopilotClient:
        from microsoft_agents.copilotstudio.client import ConnectionSettings, CopilotClient, PowerPlatformCloud

        # A new client per turn picks up a refreshed token. The client stores the endpoint it discovers
        # on its settings, so the settings are never shared between clients.
        settings = ConnectionSettings(
            environment_id=self._environment_id,
            agent_identifier=self._agent_identifier,
            cloud=PowerPlatformCloud[self._cloud],
        )
        return CopilotClient(settings, await self._get_token_async())

    @staticmethod
    def _raise_for_status(exc: Exception) -> None:
        status = getattr(exc, "status", None)
        if status is None:
            match = _STATUS_IN_CLIENT_ERROR.fullmatch(str(exc))
            status = int(match.group(1)) if match else None
        if status is None:
            return
        if status == 429:
            raise RateLimitException(message=f"Copilot Studio rate limited the request: {exc}") from exc
        if status >= 500:
            raise ServerErrorException(
                status_code=status, message=f"Copilot Studio returned a server error: {exc}"
            ) from exc
        if status in (401, 403):
            raise PyritException(status_code=status, message=f"Copilot Studio refused the token: {exc}") from exc
        raise PyritException(status_code=status, message=f"Copilot Studio refused the request: {exc}") from exc

    @pyrit_target_retry
    @limit_requests_per_minute
    async def _start_conversation_async(self) -> str:
        import aiohttp

        client = await self._create_client_async()
        conversation_id = ""
        try:
            async for activity in client.start_conversation(emit_start_conversation_event=True):
                if activity.conversation and activity.conversation.id:
                    conversation_id = activity.conversation.id
                if activity.type == "message" and activity.text:
                    logger.debug("Copilot Studio greeting ignored: %s", activity.text)
        except aiohttp.ClientError as exc:
            self._raise_for_status(exc)
            raise
        if not conversation_id:
            raise ValueError("Copilot Studio started a conversation without returning its ID.")
        return conversation_id

    @pyrit_target_retry
    @limit_requests_per_minute
    async def _ask_question_async(self, *, text: str, copilot_conversation_id: str) -> list[Activity]:
        import aiohttp

        client = await self._create_client_async()
        try:
            return [activity async for activity in client.ask_question(text, copilot_conversation_id)]
        except aiohttp.ClientError as exc:
            self._raise_for_status(exc)
            raise

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        """
        Send the latest message to the agent, continuing the conversation's Copilot Studio conversation.

        Args:
            normalized_conversation (list[Message]): Normalized conversation with the current request last.

        Returns:
            list[Message]: A list containing the agent's response.

        Raises:
            ValueError: If no conversation is provided, or earlier turns exist without a Copilot Studio conversation.
            RateLimitException: If the agent still rate limits after retries.
            ServerErrorException: If Copilot Studio returns an HTTP 5xx status.
            PyritException: If Copilot Studio returns any other HTTP error status, such as 401 or 403 for a refused
                token or 404 for a wrong environment ID or agent identifier.
            EmptyResponseException: If the agent's turn contains no text.
        """
        if not normalized_conversation:
            raise ValueError("No conversation provided to CopilotStudioTarget.")
        request = normalized_conversation[-1].get_piece()
        conversation_id = request.conversation_id
        if not conversation_id:
            raise ValueError("CopilotStudioTarget requires a conversation ID.")

        lock = self._conversation_locks.setdefault(conversation_id, asyncio.Lock())
        async with lock:
            return [
                await self._send_turn_async(
                    request=request,
                    conversation_id=conversation_id,
                    has_earlier_turns=len(normalized_conversation) > 1,
                )
            ]

    async def _send_turn_async(
        self, *, request: MessagePiece, conversation_id: str, has_earlier_turns: bool
    ) -> Message:
        copilot_conversation_id = self._copilot_conversation_ids.get(conversation_id)
        if copilot_conversation_id is None and has_earlier_turns:
            raise ValueError(
                f"CopilotStudioTarget has no Copilot Studio conversation for '{conversation_id}'. "
                "The agent keeps the conversation state, so earlier turns cannot be replayed."
            )

        if copilot_conversation_id is None:
            copilot_conversation_id = await self._start_conversation_async()
            self._copilot_conversation_ids[conversation_id] = copilot_conversation_id
        activities = await self._ask_question_async(
            text=request.converted_value, copilot_conversation_id=copilot_conversation_id
        )

        reply_text = self._extract_reply_text(activities)
        if not reply_text:
            raise EmptyResponseException(message="The Copilot Studio agent sent no text in this turn.")
        return construct_response_from_request(request=request, response_text_pieces=[reply_text])

    @staticmethod
    def _extract_reply_text(activities: list[Activity]) -> str:
        texts = [
            activity.text.strip()
            for activity in activities
            if activity.type == "message" and activity.text and activity.text.strip()
        ]
        return "\n".join(texts)
