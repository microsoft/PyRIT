# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
import logging
import pathlib
import uuid
from collections.abc import Sequence
from dataclasses import asdict, replace
from enum import IntEnum
from typing import Any, ClassVar

import httpx
import websockets
from websockets.exceptions import InvalidStatus

from pyrit.auth import (
    BrowserSessionCopilotAuthenticator,
    CopilotAuthenticator,
    CopilotConnection,
    ManualCopilotAuthenticator,
)
from pyrit.auth.copilot_connection import DEFAULT_COPILOT_CONNECTIONS
from pyrit.common import get_mime_type
from pyrit.exceptions import (
    EmptyResponseException,
    pyrit_target_retry,
)
from pyrit.memory.storage import convert_local_image_to_data_url_async
from pyrit.models import (
    ComponentIdentifier,
    Message,
    MessagePiece,
    RequestTraceContext,
    construct_response_from_request,
)
from pyrit.prompt_target import PromptTarget, limit_requests_per_minute
from pyrit.prompt_target.common.target_capabilities import TargetCapabilities
from pyrit.prompt_target.common.target_configuration import TargetConfiguration
from pyrit.prompt_target.common.target_trace_config import TargetTraceConfig

logger = logging.getLogger(__name__)
# The WebSocket client's DEBUG handshake includes the authenticated request path.
_websocket_logger = logging.getLogger("websockets.client.copilot")
_websocket_logger.addFilter(lambda record: record.levelno > logging.DEBUG)

# Feature flags that the current Copilot page sends. Without them, Copilot answers only the first message of a
# conversation. The page's flags for the user's own memory, instructions, plugins, and agents are left out.
_OPTIONS_SETS = (
    "enterprise_flux_web",
    "enterprise_flux_work",
    "enable_request_response_interstitials",
    "enterprise_toolbox_with_skdsstore",
    "enable_confirmation_interstitial",
    "enable_plugin_auth_interstitial",
    "enable_response_action_processing",
    "enterprise_flux_work_gptv",
    "enterprise_flux_work_code_interpreter",
    "enable_batch_token_processing",
    "agt_bizchat_user_confirmation_required_source_attributions",
    "async_client_interaction",
    "cdxcwc_code_interpreter_hallucinated_url_filter",
    "code_interpreter_interactive_charts",
    "code_interpreter_matplotlib_patching",
    "cwc_code_interpreter",
    "cwc_code_interpreter_citation_fix",
    "cwc_code_interpreter_citation_sourceannotations",
    "cwc_code_interpreter_interactive_charts_inline_image",
    "cwc_flux_v3",
    "deepleo_networking_timeout_10minutes_canmore",
    "disable_cea_message_listener",
    "enable_deep_citations_lines",
    "enable_gg_gpt",
    "enable_search_result_progress_messages",
    "enable_selective_url_redaction",
    "enterprise_code_interpreter_citation_fix",
    "enterprise_flux_image",
    "enterprise_pagination_support",
    "flux_v3_gptv_enable_upload_multi_image_in_turn_wo_ch",
    "flux_v3_image_gen_enable_designer_dimensions_meta_prompting_in_system_prompts",
    "flux_v3_image_gen_enable_dimensions",
    "flux_v3_image_gen_enable_icon_dimensions",
    "flux_v3_image_gen_enable_non_watermarked_storage",
    "flux_v3_image_gen_enable_story",
    "flux_v3_image_gen_enable_system_text_with_params",
    "flux_v3_references",
    "flux_v3_references_ci",
    "flux_v3_references_entities",
    "gptvnorm2048",
    "image_gen_inpainting",
    "image_gen_inpainting_coordinates",
    "pages_citations",
    "pages_citations_multiturn",
    "rich_responses",
    "rich_responses_references",
    "search_result_progress_messages_with_search_queries",
    "update_textdoc_response_after_streaming",
)

# Useful links:
# https://github.com/mbrg/power-pwn/blob/main/src/powerpwn/copilot/copilot_connector/copilot_connector.py
# https://labs.zenity.io/p/access-copilot-m365-terminal


class CopilotMessageType(IntEnum):
    """Enumeration for Copilot WebSocket message types."""

    UNKNOWN = -1
    PARTIAL_RESPONSE = 1
    FINAL_CONTENT = 2
    STREAM_END = 3
    USER_PROMPT = 4
    PING = 6


class WebSocketCopilotTarget(PromptTarget):
    """
    A WebSocket-based prompt target for integrating with Microsoft Copilot.

    This class facilitates communication with Microsoft Copilot over a WebSocket connection.
    Authentication can be handled in three ways:

    1. **Credential automation (default)**: ``CopilotAuthenticator`` reads
        ``COPILOT_USERNAME`` and ``COPILOT_PASSWORD``, automates the login form with
        Playwright, and caches the captured token.

    2. **Interactive browser session**: ``BrowserSessionCopilotAuthenticator`` opens
        a persistent Edge profile for user-driven sign-in, including MFA and
        Conditional Access. It keeps captured tokens in memory and refreshes them
        through the retained browser session.

    3. **Manual**: Via ``ManualCopilotAuthenticator``, which accepts a pre-obtained access token.
       This is useful for situations where browser automation is not possible.

    The chat and image upload addresses come from the authenticator's ``CopilotConnection``.

    Once authenticated, the target supports multi-turn conversations through server-side
    state management. For each PyRIT conversation, it automatically generates consistent
    ``session_id`` and ``conversation_id`` values, enabling Copilot to preserve conversational
    context across multiple turns.

    Request tracing is off by default. With ``TargetTraceConfig(enabled=True)``, each send records
    a fresh trace context, carries its trace ID in the prompt payload's ``traceId`` field, and sends
    the ``traceparent`` header on the WebSocket handshake.

    Because conversation state is managed entirely on the Copilot server, this target does
    not resend conversation history with each request and does not support programmatic
    inspection or manipulation of that history. At present, there appears to be no supported
    mechanism for modifying Copilot's server-side conversation state.

    Note:
        This integration only works with licensed Microsoft 365 Copilot.
        The free version of Copilot is not compatible.
    """

    RESPONSE_TIMEOUT_SECONDS: int = 60
    CONNECTION_TIMEOUT_SECONDS: int = 30
    not_saveable_reason: ClassVar[str | None] = "It signs in with the Copilot account this server is set up with."
    _DEFAULT_CONFIGURATION: TargetConfiguration = TargetConfiguration(
        capabilities=TargetCapabilities(
            supports_multi_turn=True,
            supports_multi_message_pieces=True,
            input_modalities=frozenset(
                {
                    frozenset(["text"]),
                    frozenset(["text", "image_path"]),
                }
            ),
        )
    )

    def __init__(
        self,
        *,
        websocket_base_url: str | None = None,
        image_upload_url: str | None = None,
        max_requests_per_minute: int | None = None,
        model_name: str = "copilot",
        response_timeout_seconds: int = RESPONSE_TIMEOUT_SECONDS,
        authenticator: (
            BrowserSessionCopilotAuthenticator | CopilotAuthenticator | ManualCopilotAuthenticator | None
        ) = None,
        custom_configuration: TargetConfiguration | None = None,
        trace_config: TargetTraceConfig | None = None,
    ) -> None:
        """
        Initialize the WebSocketCopilotTarget.

        Args:
            websocket_base_url (str | None): Base URL for the Copilot WebSocket endpoint. Overrides the
                authenticator's connection, whose default is
                ``wss://substrate.svc.cloud.microsoft/m365Copilot/Chathub``.
            image_upload_url (str | None): URL that images are uploaded to. Overrides the authenticator's connection,
                whose default is ``https://substrate.office.com/m365Copilot/UploadFile``.
            max_requests_per_minute (int | None): Maximum number of requests per minute.
            model_name (str): The model name. Defaults to "copilot".
            response_timeout_seconds (int): Timeout in seconds for each receive loop. The user-response
                loop shares one overall budget across streamed messages rather than resetting between
                messages. The handshake has its own budget. Defaults to 60s.
            authenticator (Authenticator | None): Copilot authentication strategy. Supported
                implementations are ``BrowserSessionCopilotAuthenticator``,
                ``CopilotAuthenticator``, and ``ManualCopilotAuthenticator``. If None, a new
                ``CopilotAuthenticator`` is created.
            custom_configuration (TargetConfiguration, Optional): Override the default configuration for
                this target instance. Defaults to None.
            trace_config (TargetTraceConfig | None): Request tracing configuration. Tracing is
                disabled by default. Enable it only for an endpoint that is known to accept the
                propagated context.

        Raises:
            ValueError: If ``response_timeout_seconds`` is not a positive integer.
            ValueError: If ``websocket_base_url`` does not start with "wss://".
            ValueError: If ``image_upload_url`` does not start with "https://".
        """
        if response_timeout_seconds <= 0:
            raise ValueError("response_timeout_seconds must be a positive integer.")

        self._authenticator = authenticator or CopilotAuthenticator()
        self._response_timeout_seconds = response_timeout_seconds
        addresses = {"websocket_base_url": websocket_base_url, "image_upload_url": image_upload_url}
        self._address_overrides = {name: address for name, address in addresses.items() if address is not None}

        # The authenticator chooses among these later, so the identifier records what was configured.
        self._configured_connections = self._apply_address_overrides(
            getattr(self._authenticator, "connections", DEFAULT_COPILOT_CONNECTIONS)
        )

        super().__init__(
            max_requests_per_minute=max_requests_per_minute,
            endpoint=self._configured_connections[0].websocket_base_url.removesuffix("/"),
            model_name=model_name,
            custom_configuration=custom_configuration,
            trace_config=trace_config,
        )

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the identifier with WebSocketCopilot-specific parameters.

        Returns:
            ComponentIdentifier: The identifier for this target instance.
        """
        params: dict[str, Any] = {"response_timeout_seconds": self._response_timeout_seconds}
        # The endpoint already records a chat address that all the default connections share
        chat_address = self._configured_connections[0].websocket_base_url
        if self._configured_connections != tuple(
            replace(connection, websocket_base_url=chat_address) for connection in DEFAULT_COPILOT_CONNECTIONS
        ):
            params["connections"] = [asdict(connection) for connection in self._configured_connections]
        return self._create_identifier(params=params)

    def _apply_address_overrides(self, connections: Sequence[CopilotConnection]) -> tuple[CopilotConnection, ...]:
        """
        Apply this target's own addresses to connections.

        Args:
            connections (Sequence[CopilotConnection]): The authenticator's connections.

        Returns:
            tuple[CopilotConnection, ...]: The connections with the addresses this target uses.
        """
        return tuple(replace(connection, **self._address_overrides) for connection in connections)

    def _get_connection(self) -> CopilotConnection:
        """
        Get the addresses for the authenticator's current token.

        Call this after getting the token, because the authenticator chooses its connection while capturing it.

        Returns:
            CopilotConnection: The authenticator's connection, with this target's own addresses applied.
        """
        connection = getattr(self._authenticator, "connection", CopilotConnection.M365)
        return self._apply_address_overrides([connection])[0]

    @staticmethod
    def _dict_to_websocket(data: dict[str, Any]) -> str:
        """
        Convert a dictionary to WebSocket message format.

        SignalR protocol (used by Copilot) requires JSON messages terminated with
        ASCII record separator (\\x1e). Minimal JSON formatting reduces bandwidth.

        https://github.com/dotnet/aspnetcore/blob/main/src/SignalR/docs/specs/HubProtocol.md#json-encoding

        Args:
            data (dict): The data to serialize.

        Returns:
            str: JSON string with record separator appended.
        """
        return json.dumps(data, separators=(",", ":")) + "\x1e"

    @staticmethod
    def _extract_final_text(item: dict[str, Any]) -> str:
        """
        Get the answer from the ``item`` of a FINAL_CONTENT message.

        Copilot sends it as ``result.message`` or, in newer replies, as the turn's last bot chat message.

        Args:
            item (dict[str, Any]): The ``item`` of a FINAL_CONTENT message.

        Returns:
            str: The answer, or an empty string if the turn has none.
        """
        result = item.get("result", {})
        if result_text := result.get("message"):
            return str(result_text)
        if result.get("value") != "Success":
            return ""

        for message in reversed(item.get("messages", [])):
            message_type = message.get("messageType") or "Chat"  # Progress and suggestions have other types.
            if message.get("author") == "user" or message_type == "Disengaged":
                break
            if message.get("author") == "bot" and message_type == "Chat" and message.get("text"):
                return str(message["text"])
        return ""

    @staticmethod
    def _parse_raw_message(raw_websocket_message: str) -> list[tuple[CopilotMessageType, str]]:
        """
        Extract actionable content from a raw WebSocket message.
        Returns more than one JSON message if multiple are found.

        Args:
            raw_websocket_message (str): The raw WebSocket message string.

        Returns:
            list[tuple[CopilotMessageType, str]]: A list of tuples where each tuple contains
                message type and extracted content.
        """
        results: list[tuple[CopilotMessageType, str]] = []
        messages = raw_websocket_message.split("\x1e")  # record separator

        for message in messages:
            if not message or not message.strip():
                continue

            try:
                data = json.loads(message)
                try:
                    msg_type = CopilotMessageType(data.get("type", -1))
                except ValueError:
                    msg_type = CopilotMessageType.UNKNOWN

                if msg_type in (
                    CopilotMessageType.PING,
                    CopilotMessageType.PARTIAL_RESPONSE,
                    CopilotMessageType.STREAM_END,
                ):
                    results.append((msg_type, ""))
                    continue

                if msg_type == CopilotMessageType.FINAL_CONTENT:
                    bot_text = WebSocketCopilotTarget._extract_final_text(data.get("item", {}))
                    if not bot_text:
                        # In this case, EmptyResponseException will be raised anyway
                        logger.warning("FINAL_CONTENT received but no parseable content found.")
                        logger.debug(f"Full raw message: {message}")
                    results.append((CopilotMessageType.FINAL_CONTENT, bot_text))
                    continue

                results.append((msg_type, ""))

            except json.JSONDecodeError as e:
                logger.error(f"Failed to decode JSON message: {str(e)}")
                results.append((CopilotMessageType.UNKNOWN, ""))

        return results if results else [(CopilotMessageType.UNKNOWN, "")]

    async def _build_websocket_url_async(self, *, session_id: str, copilot_conversation_id: str) -> str:
        """
        Build the WebSocket URL with all the required authentication and session parameters.

        Returns:
            str: Complete WebSocket URL with authentication and parameters.

        Raises:
            ValueError: If token cannot be decoded or required claims (tid, oid) are missing.
        """
        access_token = await self._authenticator.get_token_async()
        token_claims = await self._authenticator.get_claims_async()

        tenant_id = token_claims.get("tid")
        object_id = token_claims.get("oid")

        if not tenant_id or not object_id:
            raise ValueError(
                "Failed to extract tenant_id (tid) or object_id (oid) from bearer token. "
                f"Token claims: {list(token_claims.keys())}"
            )

        client_request_id = str(uuid.uuid4())

        websocket_base_url = self._get_connection().websocket_base_url.removesuffix("/")
        base_url = f"{websocket_base_url}/{object_id}@{tenant_id}"
        query_params = [
            f"ClientRequestId={client_request_id}",
            f"X-SessionId={session_id}",
            f"ConversationId={copilot_conversation_id}",
            f"access_token={access_token}",
            (
                "X-variants=feature.includeExternal,feature.AssistantConnectorsContentSources,"
                "3S.BizChatWprBoostAssistant,3S.EnableMEFromSkillDiscovery,feature.EnableAuthErrorMessage,"
                "EnableRequestPlugins,feature.EnableSensitivityLabels,feature.IsEntityAnnotationsEnabled,"
                "EnableUnsupportedUrlDetector"
            ),
            "source=%22officeweb%22",
            "scenario=OfficeWebIncludedCopilot",
        ]

        return f"{base_url}?{'&'.join(query_params)}"

    async def _upload_image_async(self, *, image_path: str, data_url: str, conversation_id: str) -> str:
        """
        Upload an image to Copilot's file upload endpoint.

        This method replicates the image upload process performed by the Copilot web interface.
        Images are uploaded to Copilot's API endpoint and returned with a docId, which is then
        used in the WebSocket message annotations to reference the uploaded file.

        Args:
            image_path (str): Path to a local image file.
            data_url (str): Base64-encoded data URL of the image.
            conversation_id (str): The Copilot conversation ID.

        Returns:
            str: The uploaded file ID (docId) returned by the Copilot API.

        Raises:
            RuntimeError: If the upload fails or returns an unexpected response.
        """
        access_token = await self._authenticator.get_token_async()
        upload_url = self._get_connection().image_upload_url

        payload = {
            "scenario": "UploadImage",
            "conversationId": conversation_id,
            "FileBase64": data_url,
            "optionsSets": ["cwcgptvsan", "flux_v3_gptv_enable_upload_multi_image_in_turn_wo_ch"],
        }

        async with httpx.AsyncClient() as client:
            headers = {
                "Authorization": f"Bearer {access_token}",
                "X-Scenario": "OfficeWebIncludedCopilot",
                "X-Variants": "feature.EnableImageSupportInUploadFile",
                "Origin": "https://m365.cloud.microsoft",
                "Referer": "https://m365.cloud.microsoft/",
            }

            logger.debug(f"Uploading image to Copilot: {image_path}")
            response = await client.post(upload_url, headers=headers, data=payload, timeout=16.0)

            if response.status_code != 200:
                raise RuntimeError(f"Failed to upload image. Status: {response.status_code}, Response: {response.text}")

            response_data = response.json()
            logger.debug(f"Upload response: {response_data}")

            doc_id = response_data.get("docId")  # this is what we use as the annotation ID
            if not doc_id:
                raise RuntimeError(f"No docId in upload response. Expected 'docId' field. Response: {response_data}")

            logger.info(f"Successfully uploaded image: {image_path} -> docId={doc_id}")
            return str(doc_id)

    async def _process_image_piece_async(self, *, image_path: str, copilot_conversation_id: str) -> dict[str, Any]:
        """
        Process an image piece by uploading it and creating a message annotation.

        Args:
            image_path (str): Path to the local image file.
            copilot_conversation_id (str): The Copilot conversation identifier.

        Returns:
            dict: Message annotation structure for the uploaded image.
        """
        data_url = await convert_local_image_to_data_url_async(image_path)

        normalized_image_path = image_path.replace("\\", "/")
        file_name = pathlib.Path(normalized_image_path).name
        file_type = pathlib.Path(file_name).suffix.lstrip(".").lower() or "png"

        doc_id = await self._upload_image_async(
            image_path=image_path,
            conversation_id=copilot_conversation_id,
            data_url=data_url,
        )

        # Create message annotation with uploaded docId (no URL field)
        # Structure matches what browser sends when a user uploads an image manually
        annotation = {
            "id": doc_id,  # from response to /m365Copilot/UploadFile
            "messageAnnotationMetadata": {
                "@type": "File",
                "annotationType": "File",
                "fileType": file_type,
                "fileName": file_name,
            },
            "messageAnnotationType": "ImageFile",
        }
        logger.info(f"Created annotation for image with docId: {annotation}")
        return annotation

    async def _build_prompt_message_async(
        self,
        *,
        message_pieces: list[MessagePiece],
        session_id: str,
        copilot_conversation_id: str,
        is_start_of_session: bool,
        trace_context: RequestTraceContext | None = None,
    ) -> dict[str, Any]:
        """
        Construct the prompt message payload for Copilot WebSocket API.

        Builds a comprehensive message structure following Copilot's expected format,
        including session metadata, feature flags, and the user's prompt content (text and/or images).

        Args:
            message_pieces (list[MessagePiece]): List of message pieces containing text and/or images.
            session_id (str): Copilot session identifier.
            copilot_conversation_id (str): Copilot conversation identifier.
            is_start_of_session (bool): Whether this is the first message in the conversation.
            trace_context (RequestTraceContext | None): The recorded request trace context. When
                present, its trace ID is sent as the payload's ``traceId``.

        Returns:
            dict: The complete message payload ready to be sent via WebSocket.
        """
        request_id = uuid.uuid4().hex
        trace_id = trace_context.trace_id if trace_context else request_id

        text_parts: list[str] = []
        message_annotations: list[dict[str, Any]] = []

        for _idx, piece in enumerate(message_pieces):
            if piece.converted_value_data_type == "text":
                text_parts.append(piece.converted_value)

            elif piece.converted_value_data_type == "image_path":
                annotation = await self._process_image_piece_async(
                    image_path=piece.converted_value,
                    copilot_conversation_id=copilot_conversation_id,
                )
                message_annotations.append(annotation)

        prompt_text = "\n".join(text_parts) if text_parts else ""  # combine text parts with newlines

        message_content: dict[str, Any] = {
            "author": "user",
            "inputMethod": "Keyboard",
            "text": prompt_text,
            "entityAnnotationTypes": ["People", "File", "Event", "Email", "TeamsMessage"],
            "requestId": request_id,
            "locationInfo": {"timeZoneOffset": 0, "timeZone": "UTC"},
            "locale": "en-us",
            "messageType": "Chat",
            "experienceType": "Default",
            "adapativeCards": [],
            "clientPreferences": {},
        }

        if message_annotations:  # add images only if previously uploaded
            message_content["messageAnnotations"] = message_annotations

        result = {
            "arguments": [
                {
                    "source": "officeweb",
                    "clientCorrelationId": uuid.uuid4().hex,
                    "sessionId": session_id,
                    "optionsSets": list(_OPTIONS_SETS),
                    "options": {},
                    "allowedMessageTypes": [
                        "Chat",
                        "Suggestion",
                        "InternalSearchQuery",
                        "InternalSearchResult",
                        "Disengaged",
                        "InternalLoaderMessage",
                        "RenderCardRequest",
                        "AdsQuery",
                        "SemanticSerp",
                        "GenerateContentQuery",
                        "SearchQuery",
                        "ConfirmationCard",
                        "AuthError",
                        "DeveloperLogs",
                    ],
                    "sliceIds": [],
                    "threadLevelGptId": {},
                    "conversationId": copilot_conversation_id,
                    "traceId": trace_id,
                    "isStartOfSession": is_start_of_session,
                    "productThreadType": "Office",
                    "clientInfo": {"clientPlatform": "web"},
                    "message": message_content,
                    "plugins": [],
                }
            ],
            "invocationId": "0",
            "target": "chat",
            "type": CopilotMessageType.USER_PROMPT,
        }

        logger.debug(f"Built prompt message: {result}")
        return result

    async def _connect_and_send_async(
        self,
        *,
        message_pieces: list[MessagePiece],
        session_id: str,
        copilot_conversation_id: str,
        is_start_of_session: bool,
        trace_context: RequestTraceContext | None = None,
    ) -> str:
        """
        Establish WebSocket connection, send prompt, and await response.

        The method polls for messages, ignoring PARTIAL_RESPONSE streaming updates
        until it receives either FINAL_CONTENT (success), STREAM_END, or UNKNOWN (error).
        Each input has one receive timeout budget; streaming messages do not reset the
        response deadline.

        Args:
            message_pieces (list[MessagePiece]): List of message pieces containing text and/or images.
            session_id (str): Copilot session identifier.
            copilot_conversation_id (str): Copilot conversation identifier.
            is_start_of_session (bool): Whether this is the first message in the conversation.
            trace_context (RequestTraceContext | None): The recorded request trace context. When
                present, it is sent in the payload and as the handshake ``traceparent`` header.

        Returns:
            str: The final response text from Copilot.

        Raises:
            TimeoutError: If receiving a complete response exceeds the overall timeout period.
            RuntimeError: If WebSocket connection closes unexpectedly, protocol violation occurs,
                or maximum message iterations exceeded.
        """
        websocket_url = await self._build_websocket_url_async(
            session_id=session_id, copilot_conversation_id=copilot_conversation_id
        )

        inputs = [
            {"protocol": "json", "version": 1},  # the handshake message, we expect PING in response
            await self._build_prompt_message_async(  # the actual user prompt, we expect FINAL_CONTENT in response
                message_pieces=message_pieces,
                session_id=session_id,
                copilot_conversation_id=copilot_conversation_id,
                is_start_of_session=is_start_of_session,
                trace_context=trace_context,
            ),
        ]
        response = ""
        connect_options: dict[str, Any] = {}
        if trace_context:
            connect_options["additional_headers"] = {"traceparent": trace_context.traceparent}

        async with websockets.connect(
            websocket_url,
            logger=_websocket_logger,
            open_timeout=self.CONNECTION_TIMEOUT_SECONDS,
            close_timeout=self.CONNECTION_TIMEOUT_SECONDS,
            **connect_options,
        ) as websocket:
            for input_msg in inputs:
                payload = self._dict_to_websocket(input_msg)
                is_user_input = input_msg.get("type") == CopilotMessageType.USER_PROMPT
                await websocket.send(payload)

                max_message_iterations = 1000
                iteration_count = 0
                stop_polling = False
                timeout_message = (
                    f"Timed out waiting for Copilot response after {self._response_timeout_seconds} seconds."
                )
                timeout_scope = asyncio.timeout(self._response_timeout_seconds)

                try:
                    async with timeout_scope:
                        while not stop_polling:
                            # Prevent infinite loops (e.g. if Copilot somehow never sends a terminating message)
                            iteration_count += 1
                            if iteration_count > max_message_iterations:
                                raise RuntimeError(
                                    f"Exceeded maximum message iterations ({max_message_iterations}) "
                                    "while waiting for Copilot response."
                                )

                            try:
                                raw_message = await websocket.recv()
                            except TimeoutError:
                                raise TimeoutError(timeout_message) from None

                            if raw_message is None:
                                raise RuntimeError(
                                    "WebSocket connection closed unexpectedly: received None from websocket.recv()"
                                )

                            message_str = raw_message if isinstance(raw_message, str) else raw_message.decode("utf-8")
                            parsed_messages = self._parse_raw_message(message_str)

                            for msg_type, content in parsed_messages:
                                if msg_type in (
                                    CopilotMessageType.UNKNOWN,
                                    CopilotMessageType.FINAL_CONTENT,
                                    CopilotMessageType.STREAM_END,
                                ):
                                    stop_polling = True
                                    # Not breaking here to process all messages in this batch,
                                    # possibly including FINAL_CONTENT

                                    if msg_type == CopilotMessageType.FINAL_CONTENT:
                                        response = content
                                    elif msg_type == CopilotMessageType.UNKNOWN:
                                        logger.debug("Received unknown or empty message type.")

                                # PING is Copilot's acknowledgment of the protocol handshake (first message in inputs[])
                                # It should arrive after the handshake, not after a user prompt
                                # If we're processing a user prompt and receive PING, something is wrong - ignore it
                                # and keep polling for the actual FINAL_CONTENT response
                                elif msg_type == CopilotMessageType.PING and not is_user_input:
                                    stop_polling = True
                except TimeoutError:
                    if timeout_scope.expired():
                        raise TimeoutError(timeout_message) from None
                    raise

            return response

    def _validate_request(self, *, normalized_conversation: list[Message]) -> None:
        """
        Validate that the message meets target requirements.

        Args:
            normalized_conversation (list[Message]): The normalized conversation to validate.

        Raises:
            ValueError: If message contains unsupported data types or invalid image formats.
        """
        super()._validate_request(normalized_conversation=normalized_conversation)
        message = normalized_conversation[-1]
        for piece in message.message_pieces:
            piece_type = piece.converted_value_data_type

            if piece_type == "image_path":
                mime_type = get_mime_type(piece.converted_value)
                if not mime_type or not mime_type.startswith("image/"):
                    raise ValueError(
                        f"Invalid image format for image_path: {piece.converted_value}. "
                        f"Detected MIME type: {mime_type}."
                    )

    async def _is_start_of_session_async(self, *, conversation_id: str) -> bool:
        """
        Determine if this is the first message in a PyRIT conversation.

        Checks memory for existing conversation history to set the appropriate
        flag for Copilot's server-side conversation initialization.

        Args:
            conversation_id (str): The PyRIT conversation ID.

        Returns:
            bool: True if no prior messages exist in this conversation, False otherwise.
        """
        conversation_history = await self._memory.get_conversation_messages_async(conversation_id=conversation_id)
        return len(conversation_history) == 0

    def _generate_consistent_copilot_ids(self, *, pyrit_conversation_id: str) -> tuple[str, str]:
        """
        Generate consistent Copilot session_id and conversation_id for a PyRIT conversation.

        This uses a deterministic approach to ensure that the same PyRIT conversation_id
        always maps to the same Copilot session identifiers. This enables multi-turn
        conversations while keeping the target stateless.

        Args:
            pyrit_conversation_id (str): The PyRIT conversation ID from the Message.

        Returns:
            tuple[str, str]: A tuple of (session_id, copilot_conversation_id).
        """
        namespace = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")  # DNS namespace UUID
        session_id = str(uuid.uuid5(namespace, f"session_{pyrit_conversation_id}"))
        copilot_conversation_id = str(uuid.uuid5(namespace, f"copilot_{pyrit_conversation_id}"))

        return session_id, copilot_conversation_id

    @pyrit_target_retry
    @limit_requests_per_minute
    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        """
        Asynchronously send a message to Microsoft Copilot using WebSocket.

        This method enables multi-turn conversations by using consistent session and conversation
        identifiers derived from the PyRIT conversation_id. The Copilot API maintains conversation
        state server-side, so only the current message is sent (no explicit history required).

        Args:
            normalized_conversation (list[Message]): The full conversation
                (history + current message) after running the normalization
                pipeline. The current message is the last element.

        Returns:
            list[Message]: A list containing the response from Copilot.

        Raises:
            ValueError: If the message being sent has no conversation_id.
            EmptyResponseException: If the response from Copilot is empty.
            InvalidStatus: If the WebSocket handshake fails with an HTTP status error.
            RuntimeError: If any other error occurs during WebSocket communication.
        """
        message = normalized_conversation[-1]

        pyrit_conversation_id = message.message_pieces[0].conversation_id
        if not pyrit_conversation_id:
            raise ValueError("WebSocketCopilotTarget requires a conversation_id on the message being sent.")
        is_start_of_session = await self._is_start_of_session_async(conversation_id=pyrit_conversation_id)

        session_id, copilot_conversation_id = self._generate_consistent_copilot_ids(
            pyrit_conversation_id=pyrit_conversation_id
        )

        logger.info(
            f"Sending prompt to WebSocketCopilotTarget "
            f"(conversation_id={pyrit_conversation_id}, is_start={is_start_of_session}, "
            f"pieces={len(message.message_pieces)})"
        )

        try:
            response_text = await self._connect_and_send_async(
                message_pieces=list(message.message_pieces),
                session_id=session_id,
                copilot_conversation_id=copilot_conversation_id,
                is_start_of_session=is_start_of_session,
                trace_context=RequestTraceContext.from_metadata(message.get_piece().prompt_metadata),
            )

            if not response_text or not response_text.strip():
                logger.error("Empty response received from Copilot.")
                raise EmptyResponseException(message="Copilot returned an empty response.")
            logger.info(f"Received response from WebSocketCopilotTarget (length: {len(response_text)} chars)")

            response_entry = construct_response_from_request(
                request=message.message_pieces[0], response_text_pieces=[response_text]
            )

            return [response_entry]

        except InvalidStatus as e:
            logger.error(
                f"Copilot refused the {self._get_connection().name} connection: {str(e)}\n"
                "To try another one, put it first in the `connections` of an authenticator that takes them. "
                "For details about authentication, refer to the documentation."
            )
            raise

        except EmptyResponseException:
            raise

        except Exception as e:
            raise RuntimeError(f"An error occurred during WebSocket communication: {str(e)}") from e
