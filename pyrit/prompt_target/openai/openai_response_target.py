# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, MutableSequence, Sequence
from contextlib import AsyncExitStack
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    assert_never,
    cast,
)

from openai.types.responses import FunctionToolParam, Response, ResponseOutputRefusal, ResponseOutputText
from openai.types.shared import ReasoningEffort
from pydantic import BaseModel, ConfigDict, Field

from pyrit.common import forward_init_parameters, get_file_name
from pyrit.exceptions import (
    BadRequestException,
    EmptyResponseException,
    PyritException,
    pyrit_target_retry,
)
from pyrit.memory.storage import convert_local_file_to_data_url_async, convert_local_image_to_data_url_async
from pyrit.models import (
    ComponentIdentifier,
    GrammarResolution,
    GrammarSpec,
    JsonResponseConfig,
    Message,
    MessagePiece,
    PromptDataType,
    PromptResponseError,
    RequestGenerationConfig,
    ToolCaptureCoverage,
    ToolCaptureGap,
    ToolDefinition,
    WebSearchConfig,
    WebSearchMode,
)
from pyrit.models.messages.chat_message import FunctionCall
from pyrit.prompt_target.common.target_capabilities import CapabilityName, TargetCapabilities
from pyrit.prompt_target.common.target_configuration import TargetConfiguration
from pyrit.prompt_target.common.tool_call_history import (
    parse_function_call,
    parse_function_call_output,
    parse_function_tool_declarations,
)
from pyrit.prompt_target.common.tool_loop import (
    InvalidToolCallsError,
    PendingToolCall,
    ToolDispatchResult,
    dispatch_tool_call_async,
    make_tool_result_piece,
    run_tool_loop_async,
)
from pyrit.prompt_target.common.tool_provider import (
    Tool,
    ToolProvider,
    _ScopedToolProvider,
    collect_tools_async,
)
from pyrit.prompt_target.common.utils import (
    advertises_function_tools,
    build_empty_truncated_response,
    limit_requests_per_minute,
    nested_tools,
    validate_temperature,
    validate_top_p,
    without_credentials,
    without_tool_settings,
)
from pyrit.prompt_target.openai._response_adapter import ResponsesResponseAdapter
from pyrit.prompt_target.openai._response_adapter import token_usage_from_responses as token_usage_from_responses
from pyrit.prompt_target.openai.openai_target import OpenAITarget

if TYPE_CHECKING:
    from openai.types.responses import (
        ResponseFunctionToolCallParam,
        ResponseInputFileParam,
        ResponseInputImageParam,
    )
    from openai.types.responses.response_input_item_param import FunctionCallOutput

logger = logging.getLogger(__name__)


ToolExecutor = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class _SerializedPiece:
    item: dict[str, Any]
    placement: Literal["inline", "top_level"]


class MessagePieceType(StrEnum):
    """Enumeration of different types of message pieces."""

    MESSAGE = "message"
    REASONING = "reasoning"
    IMAGE_GENERATION_CALL = "image_generation_call"
    FILE_SEARCH_CALL = "file_search_call"
    FUNCTION_CALL = "function_call"
    WEB_SEARCH_CALL = "web_search_call"
    COMPUTER_CALL = "computer_call"
    CODE_INTERPRETER_CALL = "code_interpreter_call"
    LOCAL_SHELL_CALL = "local_shell_call"
    MCP_CALL = "mcp_call"
    MCP_LIST_TOOLS = "mcp_list_tools"
    MCP_APPROVAL_REQUEST = "mcp_approval_request"


# Output sections that run no tool, or whose function calls PyRIT runs and stores itself.
_CAPTURED_SECTION_TYPES = frozenset(
    {
        MessagePieceType.MESSAGE.value,
        MessagePieceType.REASONING.value,
        MessagePieceType.FUNCTION_CALL.value,
        "custom_tool_call",
    }
)
# Tools the provider runs itself. Their results never reach PyRIT as function_call_output pieces.
_HOSTED_TOOL_SECTION_TYPES = frozenset(
    piece_type.value for piece_type in MessagePieceType if piece_type.value not in _CAPTURED_SECTION_TYPES
)

# Fields of a web_search_call input item (all required); the output item has the same ones.
_WEB_SEARCH_CALL_INPUT_FIELDS: tuple[str, ...] = ("id", "type", "status", "action")


class _ResponseToolCallContent(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: str = Field(min_length=1, pattern=r"\S")
    call_id: str | None = None
    query: str | None = None
    name: str | None = None
    arguments: str | None = None
    status: str | None = None


class OpenAIResponseTarget(OpenAITarget):
    """
    Enables communication with endpoints that support the OpenAI Response API.

    This works with models such as o1, o3, and o4-mini.
    Depending on the endpoint this allows for a variety of inputs, outputs, and tool calls.
    For more information, see the OpenAI Response API documentation:
    https://platform.openai.com/docs/api-reference/responses/create
    """

    _SUPPORTS_TOOL_CALL_HISTORY = True
    _SUPPORTS_CHAT_CAPABILITY_PROBES = True
    RUNS_TOOLS_LOCALLY = True
    _SUPPORTED_GENERATION_CAPABILITIES: ClassVar[frozenset[CapabilityName]] = frozenset(
        {CapabilityName.TEMPERATURE, CapabilityName.GRAMMAR}
    )
    _WEB_SEARCH_TOOL_TYPES = frozenset({"web_search", "web_search_preview"})
    # A health check's test request is one short completion.
    _SUPPORTS_HEALTH_PROBE: ClassVar[bool] = True
    _DEFAULT_CONFIGURATION: TargetConfiguration = TargetConfiguration(
        capabilities=TargetCapabilities(
            supports_multi_turn=True,
            supports_editable_history=True,
            supports_prefill=True,
            supports_json_output=True,
            supports_multi_message_pieces=True,
            supports_system_prompt=True,
            supports_grammar=True,
            input_modalities=frozenset(
                {
                    frozenset(["text"]),
                    frozenset(["text", "image_path"]),
                    frozenset(["binary_path"]),
                    frozenset(["text", "binary_path"]),
                    frozenset(["function_call"]),
                    frozenset(["tool_call"]),
                    frozenset(["function_call_output"]),
                    frozenset(["reasoning"]),
                }
            ),
            # input_file_types keeps its "*/*" default: accepted file types depend on the provider and model, so
            # files are not rejected before the endpoint sees them.
        )
    )
    _response_adapter = ResponsesResponseAdapter()

    @forward_init_parameters
    def __init__(
        self,
        *,
        custom_functions: dict[str, ToolExecutor] | None = None,
        tools: Sequence[Tool] | None = None,
        tool_providers: Sequence[ToolProvider] | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        reasoning_summary: Literal["auto", "concise", "detailed"] | None = None,
        extra_body_parameters: dict[str, Any] | None = None,
        fail_on_missing_function: bool = False,
        execute_tools: bool = True,
        max_tool_rounds: int = 10,
        custom_configuration: TargetConfiguration | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the OpenAIResponseTarget with the provided parameters.

        Args:
            custom_functions: Mapping of user-defined function names to executors.
            tools: Tools to advertise to the endpoint and execute on the host.
            tool_providers: Providers whose tools are discovered before the first request,
                advertised to the endpoint, and registered for host-side execution.
            model_name (str, Optional): The name of the model (or deployment name in Azure).
                If no value is provided, the OPENAI_RESPONSES_MODEL environment variable will be used.
            endpoint (str, Optional): The target URL for the OpenAI service.
            api_key (str, Optional): The API key for accessing the Azure OpenAI service.
                Defaults to the OPENAI_RESPONSES_KEY environment variable.
            headers (str, Optional): Headers of the endpoint (JSON).
            max_requests_per_minute (int, Optional): Number of requests the target can handle per
                minute before hitting a rate limit. The number of requests sent to the target
                will be capped at the value provided.
            max_output_tokens (int, Optional): The maximum number of tokens that can be
                generated in the response. This value can be used to control
                costs for text generated via API.
            temperature (float, Optional): The temperature parameter for controlling the
                randomness of the response.
            top_p (float, Optional): The top-p parameter for controlling the diversity of the
                response.
            reasoning_effort (ReasoningEffort, Optional): Controls how much reasoning the model
                performs. Accepts "minimal", "low", "medium", or "high". Lower effort
                favors speed and lower cost; higher effort favors thoroughness. Defaults to None
                (uses model default, typically "medium").
            reasoning_summary (Literal["auto", "concise", "detailed"], Optional): Controls
                whether a summary of the model's reasoning is included in the response.
                Defaults to None (no summary).
            extra_body_parameters (dict, Optional): Additional parameters to be included in the request body.
            fail_on_missing_function: if True, raise when a function_call references
                an unknown function or does not output a function; if False, return a structured error so we can
                wrap it as function_call_output and let the model potentially recover
                (e.g., pick another tool or ask for clarification). A call without a name or a call ID
                cannot be sent back to the model, so it ends the turn with an error response instead.
            execute_tools: Whether to execute returned calls locally. If False, return
                the first response without running registered functions. Tool discovery,
                provider scopes, and advertisement remain enabled. This does not disable
                provider-hosted tools configured in extra_body_parameters.
            max_tool_rounds (int): The most model responses per send whose calls run locally. Calls in
                a later response get error results without running, and the send ends with an error
                response. A tool raising ``ToolInfrastructureError`` also ends the send with an error
                response, after every call in its round has a result. Defaults to 10.
            custom_configuration (TargetConfiguration, Optional): Override the default configuration for
                this target instance. Defaults to None.
            **kwargs: Additional keyword arguments passed to the parent OpenAITarget class.
            httpx_client_kwargs (dict, Optional): Additional ``AsyncOpenAI`` constructor options.
                For example, ``{"timeout": 180}`` sets a three-minute timeout. Custom ``http_client``
                instances use HTTPX on SDK 2, or HTTPX2 / legacy HTTPX on SDK 3.


        Raises:
            PyritException: If the temperature or top_p values are out of bounds.
            ValueError: If the temperature is not between 0 and 2 (inclusive).
            ValueError: If the top_p is not between 0 and 1 (inclusive).
            ValueError: If max_tool_rounds is not a nonnegative integer.
            RateLimitException: If the target is rate-limited.
            httpx.HTTPStatusError: If the request fails with a 400 Bad Request or 429 Too Many Requests error.
            json.JSONDecodeError: If the response from the target is not valid JSON.
            Exception: If the request fails for any other reason.
        """
        # Validate temperature and top_p
        validate_temperature(temperature)
        validate_top_p(top_p)
        if isinstance(max_tool_rounds, bool) or not isinstance(max_tool_rounds, int) or max_tool_rounds < 0:
            raise ValueError("max_tool_rounds must be a nonnegative integer.")
        self._max_tool_rounds = max_tool_rounds

        self._temperature = temperature
        self._top_p = top_p
        self._max_output_tokens = max_output_tokens

        self._reasoning_effort = reasoning_effort
        self._reasoning_summary = reasoning_summary

        self._extra_body_parameters = extra_body_parameters
        super().__init__(custom_configuration=custom_configuration, **kwargs)
        if (
            custom_configuration is None
            and (extra_body_parameters or {}).get("tool_choice") != "none"
            and any(
                tool.get("type") in {"web_search", "web_search_preview"}
                for tool in (extra_body_parameters or {}).get("tools", [])
            )
        ):
            self.apply_capabilities(capabilities=self.capabilities.model_copy(update={"supports_web_search": True}))
            self._refresh_generation_capabilities()

        self._custom_functions: dict[str, ToolExecutor] = custom_functions or {}
        self._direct_tools = tuple(tools or ())
        self._tools = list(self._direct_tools)
        self._tool_providers = list(tool_providers or [])
        self._tools_initialized = False
        self._tool_initialization_lock = asyncio.Lock()
        self._fail_on_missing_function: bool = fail_on_missing_function
        self._execute_tools = execute_tools
        self._suppress_tools = False
        # Set even over a custom configuration, since recreate_instance gives a copy its source's configuration.
        function_tools = advertises_function_tools(
            self._extra_body_parameters, has_configured_tools=bool(self._direct_tools or self._tool_providers)
        )
        if function_tools != self.capabilities.supports_function_tools:
            self.apply_capabilities(
                capabilities=self.capabilities.model_copy(update={"supports_function_tools": function_tools})
            )
            self._refresh_generation_capabilities()

        # Extract the grammar 'tool' if one is present
        # See
        # https://platform.openai.com/docs/guides/function-calling#context-free-grammars
        self._grammar_name: str | None = None
        if extra_body_parameters:
            extra_tools = extra_body_parameters.get("tools", [])
            for tool in extra_tools:
                if tool.get("type") == "custom" and tool.get("format", {}).get("type") == "grammar":
                    if self._grammar_name is not None:
                        raise ValueError("Multiple grammar tools detected; only one is supported.")
                    tool_name = tool.get("name")
                    logger.debug("Detected grammar tool: %s", tool_name)
                    self._grammar_name = tool_name

    def _effective_generation_parameters(self) -> dict[str, Any]:
        parameters = super()._effective_generation_parameters()
        reasoning = parameters.get("reasoning", self._build_reasoning_config())
        parameters["reasoning_effort"] = reasoning.get("effort") if isinstance(reasoning, dict) else reasoning
        return parameters

    def validate_tool_history(self, messages: Sequence[Message]) -> None:
        """Check stored tool history through the pure serializers used for sending."""
        super().validate_tool_history(messages)
        for message in messages:
            for piece in message.message_pieces:
                if piece.converted_value_data_type == "tool_call":
                    self._serialize_tool_call(piece)
                elif piece.converted_value_data_type == "function_call":
                    self._serialize_function_call(piece)
                elif piece.converted_value_data_type == "function_call_output":
                    self._serialize_function_call_output(piece)

    def validate_web_search_config(self, config: WebSearchConfig) -> None:
        """
        Check required search against both declared support and configured hosted tools.

        Raises:
            ValueError: If the target lacks a configured, declared search tool.
        """
        if config.mode != WebSearchMode.REQUIRED:
            return
        tools = (self._extra_body_parameters or {}).get("tools", [])
        if not self.capabilities.supports_web_search or not any(
            tool.get("type") in self._WEB_SEARCH_TOOL_TYPES for tool in tools
        ):
            raise ValueError("Required web search needs a configured tool and supports_web_search=True.")

    async def get_tool_definitions_async(self) -> list[ToolDefinition]:
        """
        Report the function tools advertised to the endpoint.

        Includes function declarations in ``extra_body_parameters`` and the configured tools,
        discovering provider tools first. Function tools a nested ``extra_body`` declares replace these,
        since the request applies it last. Legacy ``custom_functions`` are dispatch callbacks, not
        advertised tools, so they appear only through their declarations. Provider-hosted tools such
        as web search are not function tools and are omitted. No tool executes.

        Returns:
            list[ToolDefinition]: The advertised function tools.
        """
        replacing = nested_tools(self._extra_body_parameters)
        if replacing is not None:
            return parse_function_tool_declarations(replacing)
        await self._initialize_tools_async()
        declared = parse_function_tool_declarations((self._extra_body_parameters or {}).get("tools") or [])
        return [*declared, *(tool.to_definition() for tool in self._tools)]

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the identifier with OpenAI response-specific parameters.

        Returns:
            ComponentIdentifier: The identifier for this target instance.
        """
        return self._create_identifier(
            params={
                "temperature": self._temperature,
                "top_p": self._top_p,
                "max_output_tokens": self._max_output_tokens,
                "reasoning_effort": self._reasoning_effort,
                "reasoning_summary": self._reasoning_summary,
                "extra_body_parameters": without_credentials(self._extra_body_parameters),
                "execute_tools": None if self._execute_tools else False,
                "tools": sorted(
                    (self._to_openai_function_tool(tool=tool) for tool in self._direct_tools),
                    key=lambda tool: tool["name"],
                )
                or None,
                "tool_providers": [provider.identifier for provider in self._tool_providers] or None,
                "max_tool_rounds": self._max_tool_rounds if self._execute_tools and self._has_local_tools() else None,
            },
        )

    def _has_local_tools(self) -> bool:
        """
        Whether this target runs any tools itself.

        Returns:
            bool: True if tools, tool providers or custom functions are configured.
        """
        return bool(self._direct_tools or self._tool_providers or self._custom_functions)

    def _capability_probe_attributes(self) -> dict[str, Any]:
        """
        Keep configured tools out of capability probes.

        Returns:
            dict[str, Any]: Passthrough parameters without tool settings, with local tool execution off.
        """
        return {
            "_extra_body_parameters": without_tool_settings(self._extra_body_parameters),
            "_execute_tools": False,
            "_suppress_tools": True,
        }

    def _set_openai_env_configuration_vars(self) -> None:
        self.model_name_environment_variable = "OPENAI_RESPONSES_MODEL"
        self.endpoint_environment_variable = "OPENAI_RESPONSES_ENDPOINT"
        self.api_key_environment_variable = "OPENAI_RESPONSES_KEY"

    def _get_target_api_paths(self) -> list[str]:
        """Return API paths that should not be in the URL."""
        return ["/responses", "/v1/responses"]

    def _get_provider_examples(self) -> dict[str, str]:
        """Return provider-specific example URLs."""
        return {
            ".openai.azure.com": "https://{resource}.openai.azure.com/openai/v1",
            "api.openai.com": "https://api.openai.com/v1",
        }

    async def _construct_input_item_from_piece_async(self, piece: MessagePiece) -> dict[str, Any]:
        """
        Convert a single inline piece into a Responses API content item.

        Args:
            piece: The inline piece (text, image_path, binary_path, blocked error, or structured refusal).

        Returns:
            A dict in the Responses API content item shape.

        Raises:
            ValueError: If the piece type is not supported for inline content, or a file is not in
                a user or developer message.
        """
        structured_refusal = piece.structured_refusal
        if structured_refusal:
            if piece.api_role != "assistant":
                raise ValueError("Structured refusals can only be serialized as assistant output.")
            return {
                "type": "output_text",
                "text": structured_refusal,
            }
        if piece.converted_value_data_type == "text" or piece.is_blocked_error():
            return {
                "type": "input_text" if piece.api_role in ["developer", "user"] else "output_text",
                "text": piece.converted_value,
            }
        if piece.converted_value_data_type == "image_path":
            data_url = await convert_local_image_to_data_url_async(piece.converted_value)
            image_item: ResponseInputImageParam = {
                "detail": "auto",
                "type": "input_image",
                "image_url": data_url,
            }
            return dict(image_item)
        if piece.converted_value_data_type == "binary_path":
            return await self._construct_input_file_item_async(piece)
        raise ValueError(f"Unsupported piece type for inline content: {piece.converted_value_data_type}")

    async def _construct_input_file_item_async(self, piece: MessagePiece) -> dict[str, Any]:
        """
        Convert a ``binary_path`` piece into a Responses API ``input_file`` content item.

        The file is sent inline as a base64 data URL. Accepted file types depend on the provider
        and model, so the target checks the file against ``TargetCapabilities.input_file_types``
        before building the request. OpenAI allows up to 50 MB across all files in one request.

        Args:
            piece: The ``binary_path`` piece.

        Returns:
            A dict in the Responses API ``input_file`` shape.

        Raises:
            ValueError: If the piece is not in a user or developer message.
        """
        if piece.api_role not in ["developer", "user"]:
            raise ValueError(
                f"File inputs are only supported in user or developer messages. Received role: {piece.api_role}."
            )
        file_data = await convert_local_file_to_data_url_async(piece.converted_value)
        file_item: ResponseInputFileParam = {
            "type": "input_file",
            "filename": get_file_name(piece.converted_value),
            "file_data": file_data,
        }
        return dict(file_item)

    def _serialize_system_message(self, pieces: list[MessagePiece]) -> dict[str, Any]:
        for piece in pieces:
            if piece.converted_value_data_type != "text":
                raise ValueError(
                    f"System messages support only text content. Received data type: {piece.converted_value_data_type}."
                )
        content = [{"type": "input_text", "text": piece.converted_value} for piece in pieces]
        return {"type": "message", "role": "developer", "content": content}

    def _serialize_function_call(self, piece: MessagePiece) -> "ResponseFunctionToolCallParam":
        call = parse_function_call(piece)
        if not isinstance(call.function, FunctionCall):
            raise ValueError("Function-call history requires structured function arguments.")
        return {
            "type": "function_call",
            "call_id": call.id,
            "name": call.function.name,
            "arguments": call.function.arguments,
        }

    def _serialize_tool_call(self, piece: MessagePiece) -> dict[str, Any] | None:
        stored = _ResponseToolCallContent.model_validate_json(piece.converted_value).model_dump(exclude_unset=True)
        if stored.get("type") == "web_search_call":
            # The input item takes exactly the output item's fields, and all of them are required. Older rows
            # kept only type and id, which the API rejects, so those can't be replayed.
            if any(stored.get(key) is None for key in _WEB_SEARCH_CALL_INPUT_FIELDS):
                return None
            return {key: stored[key] for key in _WEB_SEARCH_CALL_INPUT_FIELDS}
        filtered = {"type": stored["type"]}
        filtered.update({key: stored[key] for key in ("call_id", "query", "name", "arguments") if key in stored})
        return filtered

    def _serialize_function_call_output(self, piece: MessagePiece) -> "FunctionCallOutput":
        call_id, output = parse_function_call_output(piece)
        return {
            "type": "function_call_output",
            "call_id": call_id,
            "output": output,
        }

    def _get_history_piece_data_type(
        self, *, message_piece: MessagePiece, has_text_piece: bool
    ) -> PromptDataType | None:
        """
        Match the Responses adapter's text refusals and omitted reasoning history.

        Args:
            message_piece: Historical message piece to check.
            has_text_piece: Whether its message contains a text piece.

        Returns:
            PromptDataType | None: The wire modality, or None for omitted reasoning.
        """
        if message_piece.converted_value_data_type == "reasoning":
            return None
        if message_piece.is_blocked_error() or (
            message_piece.api_role == "assistant" and message_piece.structured_refusal is not None
        ):
            return "text"
        return message_piece.converted_value_data_type

    async def _serialize_piece_async(self, *, piece: MessagePiece, message_index: int) -> _SerializedPiece | None:
        data_type = piece.converted_value_data_type
        if data_type == "reasoning":
            return None
        if (
            data_type in {"text", "image_path", "binary_path"}
            or piece.is_blocked_error()
            or piece.structured_refusal is not None
        ):
            item = await self._construct_input_item_from_piece_async(piece)
            return _SerializedPiece(item=item, placement="inline")
        if data_type == "function_call":
            return _SerializedPiece(item=dict(self._serialize_function_call(piece)), placement="top_level")
        if data_type == "tool_call":
            tool_call = self._serialize_tool_call(piece)
            if tool_call is None:
                logger.warning(
                    "Skipping web_search_call in message index %d: it lacks the id, status or action the API needs.",
                    message_index,
                )
                return None
            return _SerializedPiece(item=tool_call, placement="top_level")
        if data_type == "function_call_output":
            return _SerializedPiece(item=dict(self._serialize_function_call_output(piece)), placement="top_level")
        raise ValueError(f"Unsupported data type '{data_type}' in message index {message_index}")

    async def _build_input_for_multi_modal_async(self, conversation: MutableSequence[Message]) -> list[dict[str, Any]]:
        """
        Build the Responses API `input` array.

        Groups inline content (text/images) into role messages and emits tool artifacts
        (reasoning, function_call, function_call_output, web_search_call, etc.) as top-level
        items — per the Responses API schema.

        Each Message is processed as a complete unit. All MessagePieces within a Message
        share the same role, so content is accumulated and appended once per Message.

        Args:
            conversation: Ordered list of user/assistant/tool artifacts to serialize.

        Returns:
            A list of input items ready for the Responses API.

        Raises:
            ValueError: If the conversation is empty, a message has no pieces, or a system
                message has non-text content.
        """
        if not conversation:
            raise ValueError("Conversation cannot be empty")

        input_items: list[dict[str, Any]] = []

        for msg_idx, message in enumerate(conversation):
            pieces = message.message_pieces
            if not pieces:
                raise ValueError(
                    f"Failed to process conversation message at index {msg_idx}: Message contains no message pieces"
                )

            if pieces[0].api_role == "system":
                input_items.append(self._serialize_system_message(pieces))
                continue

            role = pieces[0].api_role
            content: list[dict[str, Any]] = []
            for piece in pieces:
                serialized = await self._serialize_piece_async(piece=piece, message_index=msg_idx)
                if serialized is None:
                    continue
                if serialized.placement == "inline":
                    content.append(serialized.item)
                else:
                    input_items.append(serialized.item)
            if content:
                input_items.append({"type": "message", "role": role, "content": content})

        return input_items

    async def _construct_request_body_async(
        self,
        *,
        conversation: MutableSequence[Message],
        json_config: JsonResponseConfig,
        web_search_config: WebSearchConfig | None = None,
    ) -> dict[str, Any]:
        """
        Construct the request body to send to the Responses API.

        NOTE: The Responses API uses top-level `response_format` for JSON,
        not `text.format` from the old Chat Completions style.

        Args:
            conversation: The full conversation history.
            json_config: Specification for JSON formatting.
            web_search_config: Explicit policy retained across tool continuations.
                Defaults to the current request's metadata.

        Returns:
            dict: The request body to send to the Responses API.

        Raises:
            ValueError: If the conversation contains an unsupported input.
        """
        if not self._suppress_tools:
            await self._initialize_tools_async()
        input_items = await self._build_input_for_multi_modal_async(conversation)

        text_format = self._build_text_format(json_config=json_config)

        body_parameters = {
            "model": self._model_name,
            "max_output_tokens": self._max_output_tokens,
            "temperature": self._temperature,
            "top_p": self._top_p,
            "stream": False,
            "input": input_items,
            # Correct JSON response format per Responses API
            "text": text_format,
            "reasoning": self._build_reasoning_config(),
        }

        if self._extra_body_parameters:
            body_parameters.update(deepcopy(self._extra_body_parameters))

        if self._tools and not self._suppress_tools:
            advertised_tools = [self._to_openai_function_tool(tool=tool) for tool in self._tools]
            body_parameters["tools"] = [*body_parameters.get("tools", []), *advertised_tools]

        search_config = web_search_config or self._get_web_search_config(conversation[-1])
        self._apply_web_search_config(body=body_parameters, config=search_config)
        # Filter out None values
        return {k: v for k, v in body_parameters.items() if v is not None}

    def _validate_request_generation_config(self, config: RequestGenerationConfig) -> None:
        super()._validate_request_generation_config(config)
        if config.grammar is not None and self._grammar_name is not None:
            raise ValueError(
                "A request-local grammar cannot be combined with a grammar tool configured on the target "
                "(only one grammar tool is supported)."
            )

    def _apply_request_grammar(self, *, body: dict[str, Any], grammar: GrammarSpec | None) -> GrammarResolution | None:
        """
        Add the request's grammar as a custom tool and force the model to call it.

        Everything is written to this request's body. The target keeps no per-request state, so concurrent
        requests with different grammars on one instance cannot affect each other. The call is idempotent,
        because a transport retry reuses the same body.

        Returns:
            GrammarResolution | None: The grammar that was submitted, or None when the request has none.

        Raises:
            ValueError: The grammar's tool name is already taken, or the payload already pins a tool choice.
        """
        if grammar is None:
            return None
        nested = body.get("extra_body")
        if isinstance(nested, dict) and ("tools" in nested or "tool_choice" in nested):
            raise ValueError("A request-local grammar cannot be combined with nested extra_body tool settings.")
        tool: dict[str, Any] = {
            "type": "custom",
            "name": grammar.name,
            "format": {"type": "grammar", "syntax": grammar.syntax, "definition": grammar.definition},
        }
        if grammar.description is not None:
            tool["description"] = grammar.description
        tools = body.get("tools", [])
        if tool not in tools:
            if any(existing.get("name") == grammar.name for existing in tools):
                raise ValueError(f"A tool named '{grammar.name}' is already configured; choose another grammar name.")
            body["tools"] = [*tools, tool]
        choice = {"type": "custom", "name": grammar.name}
        if body.get("tool_choice") not in (None, "auto", choice):
            raise ValueError("A request-local grammar cannot be combined with a configured tool_choice.")
        body["tool_choice"] = choice
        return GrammarResolution.from_spec(grammar)

    def _apply_web_search_config(self, *, body: dict[str, Any], config: WebSearchConfig) -> None:
        if config.mode == WebSearchMode.DEFAULT:
            return
        self.validate_web_search_config(config)
        tools = body.get("tools", [])
        if config.mode == WebSearchMode.REQUIRED:
            search_tool = next(tool for tool in tools if tool.get("type") in self._WEB_SEARCH_TOOL_TYPES)
            body["tool_choice"] = {"type": search_tool["type"]}
            return
        if TYPE_CHECKING and config.mode is not WebSearchMode.DISABLED:  # pragma: no cover
            assert_never(config.mode)
        body["tools"] = [tool for tool in tools if tool.get("type") not in self._WEB_SEARCH_TOOL_TYPES]
        choice = body.get("tool_choice")
        if isinstance(choice, dict) and choice.get("type") in self._WEB_SEARCH_TOOL_TYPES:
            body["tool_choice"] = "auto" if body["tools"] else "none"
        elif isinstance(choice, dict) and choice.get("type") == "allowed_tools":
            allowed = [tool for tool in choice.get("tools", []) if tool.get("type") not in self._WEB_SEARCH_TOOL_TYPES]
            body["tool_choice"] = {**choice, "tools": allowed} if allowed else "none"
        elif choice == "required" and not body["tools"]:
            body["tool_choice"] = "none"

    async def _initialize_tools_async(self) -> None:
        async with self._tool_initialization_lock:
            if self._tools_initialized:
                return
            tools = await collect_tools_async(tools=self._direct_tools, providers=self._tool_providers)
            self._validate_tool_registrations(tools)
            self._tools = tools
            self._tools_initialized = True

    def _validate_tool_registrations(self, tools: Sequence[Tool]) -> None:
        declared_functions = {
            definition["name"]
            for definition in (self._extra_body_parameters or {}).get("tools", [])
            if definition.get("type") == "function" and isinstance(definition.get("name"), str)
        }
        conflicts = {tool.name for tool in tools} & (set(self._custom_functions) | declared_functions)
        if conflicts:
            raise ValueError(
                "Tools conflict with custom_functions or extra_body_parameters function declarations: "
                f"{sorted(conflicts)}"
            )

    @staticmethod
    def _to_openai_function_tool(*, tool: Tool) -> FunctionToolParam:
        return {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
            "strict": tool.strict,
        }

    def _build_reasoning_config(self) -> dict[str, Any] | None:
        """
        Build the reasoning configuration dict for the Responses API.

        Returns:
            dict[str, Any] | None: The reasoning config, or None if neither effort nor summary is set.
        """
        if self._reasoning_effort is None and self._reasoning_summary is None:
            return None

        reasoning: dict[str, Any] = {}
        if self._reasoning_effort is not None:
            reasoning["effort"] = self._reasoning_effort
        if self._reasoning_summary is not None:
            reasoning["summary"] = self._reasoning_summary
        return reasoning

    def _build_text_format(self, json_config: JsonResponseConfig) -> dict[str, Any] | None:
        if not json_config.enabled:
            return None

        if json_config.json_schema:
            return {
                "format": {
                    "type": "json_schema",
                    "name": json_config.schema_name,
                    "schema": json_config.json_schema,
                    "strict": json_config.strict,
                }
            }

        logger.info("Using json_object format without schema - consider providing a schema for better results")
        return {"format": {"type": "json_object"}}

    async def _construct_message_from_response_async(self, response: Response, request: MessagePiece) -> Message:
        """
        Construct a Message from a Response API response.

        Empty output sections are tolerated on a truncated response (see
        ``_is_truncated_response``), where partial tool/function calls are also skipped so an
        incomplete call cannot re-enter the agentic loop. Whenever no visible response was
        produced — truncated or completed — a graceful empty text piece is appended. Reasoning,
        any partial text, and structured refusals are always preserved.

        Args:
            response: The Response object from OpenAI SDK.
            request: The original request MessagePiece.

        Returns:
            Message: Constructed message with extracted content from output sections. Token-usage
                counts from ``response.usage`` are recorded in the first piece's ``prompt_metadata``.
                Truncated responses are flagged via ``MessagePiece.mark_as_truncated`` on the first
                piece.

        Raises:
            BadRequestException: The request selected a grammar and a complete response did not call it.
        """
        truncated = self._is_truncated_response(response)

        # Extract and parse message pieces from validated output sections. A truncated response
        # skips the empty-output guard in _validate_response, so ``output`` is falsy-guarded here to
        # keep the graceful-empty fallback working even if the section list is missing.
        request_grammar = RequestGenerationConfig.from_metadata(metadata=request.prompt_metadata).grammar
        has_structured_refusal = any(
            getattr(section, "type", None) == "message"
            and any(isinstance(item, ResponseOutputRefusal) for item in (getattr(section, "content", None) or []))
            for section in response.output or []
        )
        if (
            request_grammar is not None
            and not truncated
            and not has_structured_refusal
            and not any(getattr(section, "type", None) == "custom_tool_call" for section in response.output or [])
        ):
            # Unconstrained text is a different attack, so the response must not be accepted as if it obeyed.
            raise BadRequestException(
                message=f"The provider returned no output from the requested grammar '{request_grammar.name}'."
            )
        extracted_response_pieces: list[MessagePiece] = []
        has_visible_response = False
        for section in response.output or []:
            piece = self._parse_response_output_section(
                section=section,
                message_piece=request,
                error=None,  # error is already handled in validation
                tolerate_empty=truncated,
            )
            if piece is None:
                continue
            # On truncation, drop partial tool/function calls so an incomplete call cannot
            # re-enter the agentic loop. Everything else (reasoning, partial text, structured
            # refusals) is preserved.
            if truncated and piece.original_value_data_type in ("function_call", "tool_call"):
                continue
            extracted_response_pieces.append(piece)
            # Reasoning is the one output the caller cannot read as an answer, so anything else
            # with a value counts as a visible response and suppresses the empty fallback below.
            if piece.original_value and piece.original_value_data_type != "reasoning":
                has_visible_response = True

        if not has_visible_response:
            # Append a graceful empty marker piece and keep any reasoning pieces when a
            # response with no readable section is found
            if not truncated:
                logger.warning(
                    "Responses output for conversation %s completed with no readable section; "
                    "returning an empty response marker. Reasoning-only output or a section type "
                    "PyRIT does not model can cause this.",
                    request.conversation_id,
                )
            empty_piece = build_empty_truncated_response(request=request).message_pieces[0]
            extracted_response_pieces.append(empty_piece)

        # Consumers use the first piece as the semantic response. Responses API
        # reasoning commonly precedes the actual message in provider output, so
        # retain it for memory/debugging after the actionable response pieces.
        # This must stay ahead of the metadata writes below, which target the first piece.
        # Hosted tool records (e.g. web_search_call) also precede the answer; keep them after it too. Replay
        # order is unaffected because tool records are always emitted before the message item.
        extracted_response_pieces.sort(
            key=lambda piece: (
                piece.converted_value_data_type == "reasoning",
                piece.converted_value_data_type == "tool_call",
            )
        )

        # Capture token usage and the stop reason in the first piece's metadata. This also runs on
        # the truncated path: usage is populated on token-limit responses and is most valuable
        # there, since the whole budget may have been spent on hidden reasoning with no visible
        # answer.
        self._capture_response_metadata(response=response, pieces=extracted_response_pieces)
        extracted_response_pieces[0].prompt_metadata.update(self._tool_capture_coverage(response).to_metadata())

        if truncated and extracted_response_pieces:
            extracted_response_pieces[0].mark_as_truncated()

        return Message(message_pieces=extracted_response_pieces)

    @staticmethod
    def _tool_capture_coverage(response: Response) -> ToolCaptureCoverage:
        """
        Record whether the stored messages will show every tool that ran for this response.

        Function calls are run and stored by this target. A tool the provider runs itself, or an
        output section PyRIT does not model, may have run without a stored output.

        Returns:
            ToolCaptureCoverage: The coverage, with a gap for each kind of unstored section.
        """
        gaps: list[ToolCaptureGap] = []
        for section in response.output or []:
            section_type = str(getattr(section, "type", ""))
            if section_type in _CAPTURED_SECTION_TYPES:
                continue
            gap = (
                ToolCaptureGap.HOSTED_TOOL_CALL
                if section_type in _HOSTED_TOOL_SECTION_TYPES
                else ToolCaptureGap.UNRECOGNIZED_OUTPUT
            )
            if gap not in gaps:
                gaps.append(gap)
        return ToolCaptureCoverage(gaps=tuple(gaps))

    @staticmethod
    def _add_tool_capture_gap(*, response: Message, gap: ToolCaptureGap) -> None:
        """Add a gap to the coverage recorded on a model response."""
        metadata = response.message_pieces[0].prompt_metadata
        recorded = ToolCaptureCoverage.from_metadata(metadata=metadata) or ToolCaptureCoverage()
        if gap not in recorded.gaps:
            metadata.update(ToolCaptureCoverage(gaps=(*recorded.gaps, gap)).to_metadata())

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        """
        Send prompt, handle agentic tool calls (function_call), return all messages.

        The Responses API supports structured outputs and tool execution. This method handles both:
        - Simple text/reasoning responses
        - Agentic tool-calling loops that may require multiple back-and-forth exchanges

        Args:
            normalized_conversation (list[Message]): The full conversation
                (history + current message) after running the normalization
                pipeline. The current message is the last element.

        Returns:
            List of messages generated during the interaction (assistant responses and tool messages).
            The normalizer will persist all of these to memory.
        """
        async with AsyncExitStack() as provider_stack:
            for provider in () if self._suppress_tools else self._tool_providers:
                if isinstance(provider, _ScopedToolProvider):
                    await provider_stack.enter_async_context(provider.execution_scope_async())
            responses = await self._run_tool_call_loop_async(normalized_conversation=normalized_conversation)
            self._validate_web_search_response(
                config=self._get_web_search_config(normalized_conversation[-1]), responses=responses
            )
            return responses

    @staticmethod
    def _validate_web_search_response(*, config: WebSearchConfig, responses: Sequence[Message]) -> None:
        if config.mode == WebSearchMode.DEFAULT:
            return
        search_calls = [
            _ResponseToolCallContent.model_validate_json(piece.converted_value)
            for response in responses
            for piece in response.message_pieces
            if piece.converted_value_data_type == "tool_call"
        ]
        search_calls = [call for call in search_calls if call.type == "web_search_call"]
        if config.mode == WebSearchMode.DISABLED and search_calls:
            raise BadRequestException(message="The provider returned a web search call although search was disabled.")
        if config.mode == WebSearchMode.REQUIRED and not any(call.status == "completed" for call in search_calls):
            raise BadRequestException(message="The provider returned no completed required web search call.")

    async def _run_tool_call_loop_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        message = normalized_conversation[-1]
        last_piece = message.message_pieces[-1]
        json_config = self._get_json_response_config(message_piece=last_piece)
        web_search_config = self._get_web_search_config(message)

        async def send_async(conversation: Sequence[Message]) -> Message:
            body = await self._construct_request_body_async(
                conversation=list(conversation), json_config=json_config, web_search_config=web_search_config
            )
            response: Message = await self._send_model_request_async(body=body, request=message)
            return response

        if not self._execute_tools:
            result = await send_async(normalized_conversation)
            if self._find_pending_tool_calls(result):
                self._add_tool_capture_gap(response=result, gap=ToolCaptureGap.CALLS_NOT_EXECUTED)
            return [result]

        def find_calls(reply: Message) -> list[PendingToolCall]:
            if not self._fail_on_missing_function:
                self._check_calls_can_be_sent_back(reply)
            return [
                PendingToolCall(
                    call_id=section["call_id"],
                    name=section.get("name"),
                    arguments=section.get("arguments", "{}"),
                    section=section,
                )
                for section in self._find_pending_tool_calls(reply)
            ]

        # The normalizer persists every response and tool result returned here.
        return await run_tool_loop_async(
            conversation=normalized_conversation,
            request_piece=message.message_pieces[0],
            send_async=send_async,
            find_calls=find_calls,
            dispatch_async=lambda call: self._execute_call_section_async(call.section),
            max_tool_rounds=self._max_tool_rounds,
        )

    @pyrit_target_retry
    @limit_requests_per_minute
    async def _send_model_request_async(self, *, body: dict[str, Any], request: Message) -> Message:
        self._prepare_request_generation(body=body, request=request)
        return await self._handle_openai_request_async(
            api_call=lambda: self._client.responses.create(**body),
            request=request,
        )

    def _parse_response_message_content(
        self,
        *,
        content: Sequence[object],
        message_piece: MessagePiece,
        error: PromptResponseError | None,
        tolerate_empty: bool = False,
    ) -> MessagePiece | None:
        """
        Parse a Responses API message content union into a PyRIT message piece.

        Args:
            content (Sequence[object]): Provider content to validate as text or refusal parts.
            message_piece (MessagePiece): The original request piece.
            error (PromptResponseError | None): Any response error classification.
            tolerate_empty (bool): When True, empty content returns None instead of raising
                EmptyResponseException. Used when constructing a truncated response.

        Returns:
            MessagePiece | None: A text piece or blocked-error refusal piece, or None when the
                content is empty and tolerate_empty is True.

        Raises:
            EmptyResponseException: If the message content has no usable value (and tolerate_empty
                is False).
            PyritException: If the SDK returns an unsupported message content model.
        """
        if not content:
            if tolerate_empty:
                return None
            raise EmptyResponseException(message="The response returned an empty message section.")

        unsupported = [
            content_item
            for content_item in content
            if not isinstance(content_item, (ResponseOutputText, ResponseOutputRefusal))
        ]
        if unsupported:
            raise PyritException(
                message=f"Unsupported Responses API message content type: {type(unsupported[0]).__name__}"
            )

        text_parts = [content_item.text for content_item in content if isinstance(content_item, ResponseOutputText)]
        refusal_parts = [
            content_item.refusal for content_item in content if isinstance(content_item, ResponseOutputRefusal)
        ]
        if refusal_parts:
            refusal_text = "\n".join(refusal_parts)
            prompt_metadata = {
                **message_piece.prompt_metadata,
                MessagePiece.STRUCTURED_REFUSAL_METADATA_KEY: refusal_text,
            }
            if text_parts:
                prompt_metadata["partial_content"] = "\n".join(text_parts)
            return MessagePiece(
                role="assistant",
                original_value=json.dumps({"status_code": 200, "message": refusal_text}),
                conversation_id=message_piece.conversation_id,
                original_value_data_type="error",
                response_error="blocked",
                prompt_metadata=prompt_metadata,
            )

        piece_value = "\n".join(text_parts)
        if not piece_value:
            if tolerate_empty:
                return None
            raise EmptyResponseException(message="The response returned an empty response.")
        return MessagePiece(
            role="assistant",
            original_value=piece_value,
            conversation_id=message_piece.conversation_id,
            original_value_data_type="text",
            response_error=error or "none",
        )

    def _parse_response_output_section(
        self,
        *,
        section: Any,
        message_piece: MessagePiece,
        error: PromptResponseError | None,
        tolerate_empty: bool = False,
    ) -> MessagePiece | None:
        """
        Parse model output sections, forwarding tool-calls for the agentic loop.

        Args:
            section: The section object from OpenAI SDK (Pydantic model).
            message_piece: The original message piece.
            error: Any error information from OpenAI.
            tolerate_empty: When True, empty sections return None instead of raising
                EmptyResponseException. Used when constructing a truncated response.

        Returns:
            A MessagePiece for this section, or None to skip.

        Raises:
            EmptyResponseException: If the section content is empty or invalid (and tolerate_empty
                is False).
            PyritException: If a message section contains an unsupported content model.
            ValueError: If the section type is unsupported.
        """
        section_type = section.type
        piece_type: PromptDataType = "text"  # Default, always set!
        piece_value = ""

        if section_type == MessagePieceType.MESSAGE:
            return self._parse_response_message_content(
                content=section.content,
                message_piece=message_piece,
                error=error,
                tolerate_empty=tolerate_empty,
            )

        if section_type == MessagePieceType.REASONING:
            # Store reasoning in memory for debugging/logging, but won't be sent back to API
            piece_value = json.dumps(
                section.model_dump(),
                separators=(",", ":"),
            )
            piece_type = "reasoning"

        elif section_type == MessagePieceType.FUNCTION_CALL:
            # Only store fields the API expects for function_call (exclude status, etc.)
            piece_value = json.dumps(
                {
                    "type": "function_call",
                    "call_id": section.call_id,
                    "name": section.name,
                    "arguments": section.arguments,
                },
                separators=(",", ":"),
            )
            piece_type = "function_call"

        elif section_type == MessagePieceType.WEB_SEARCH_CALL:
            # Keep the whole item (id, status and the search action). The API needs all of it to accept the
            # call back as input on the next turn.
            piece_value = json.dumps(section.model_dump(mode="json", exclude_none=True), separators=(",", ":"))
            piece_type = "tool_call"

        elif section_type == "custom_tool_call":
            # Had a Lark grammar (hopefully)
            # See
            # https://platform.openai.com/docs/guides/function-calling#context-free-grammars
            logger.debug("Detected custom_tool_call in response, assuming grammar constraint.")
            extracted_grammar_name = section.name
            request_grammar = RequestGenerationConfig.from_metadata(metadata=message_piece.prompt_metadata).grammar
            expected_grammar_name = request_grammar.name if request_grammar is not None else self._grammar_name
            if extracted_grammar_name != expected_grammar_name:
                msg = "Mismatched grammar name in custom_tool_call "
                msg += f"(expected {expected_grammar_name}, got {extracted_grammar_name})"
                logger.error(msg)
                raise ValueError(msg)
            piece_value = section.input
            if len(piece_value) == 0:
                if tolerate_empty:
                    return None
                raise EmptyResponseException(message="The response returned an empty message section.")

        else:
            # Other possible types are not yet handled in PyRIT
            return None

        # Handle empty response
        if not piece_value:
            if tolerate_empty:
                return None
            raise EmptyResponseException(message="The response returned an empty response.")

        return MessagePiece(
            role="assistant",
            original_value=piece_value,
            conversation_id=message_piece.conversation_id,
            original_value_data_type=piece_type,
            response_error=error or "none",
        )

    # Agentic helpers (module scope)

    def _find_last_pending_tool_call(self, reply: Message) -> dict[str, Any] | None:
        """
        Return the last tool-call section in assistant messages, or None.
        Looks for a piece whose value parses as JSON with a 'type' key matching function_call.

        Args:
            reply: The message to search for tool calls.

        Returns:
            The tool-call section dict, or None if not found.
        """
        calls = self._find_pending_tool_calls(reply)
        return calls[-1] if calls else None

    @staticmethod
    def _check_calls_can_be_sent_back(reply: Message) -> None:
        """
        Check that the next request can include every function call in a response.

        A call's result can only be sent together with the call, so a call without a name or an ID leaves
        the model no way to correct it.

        Raises:
            InvalidToolCallsError: If a call cannot be sent back.
        """
        try:
            for piece in reply.message_pieces:
                if piece.converted_value_data_type == "function_call":
                    parse_function_call(piece)
        except ValueError as exc:
            raise InvalidToolCallsError(f"Invalid tool calls: {exc}") from exc

    def _find_pending_tool_calls(self, reply: Message) -> list[dict[str, Any]]:
        """Return all function calls in an assistant response in provider order."""
        calls: list[dict[str, Any]] = []
        for piece in reply.message_pieces:
            # Filter on data_type to skip reasoning/message pieces that also have api_role "assistant".
            if piece.api_role == "assistant" and piece.original_value_data_type == "function_call":
                try:
                    section = json.loads(piece.original_value)
                except (json.JSONDecodeError, TypeError):
                    continue
                if isinstance(section, dict) and section.get("type") == "function_call":
                    # Do NOT skip function_call even if status == "completed" — we still need to emit the output.
                    calls.append(cast("dict[str, Any]", section))
        return calls

    async def _execute_call_section_async(self, tool_call_section: dict[str, Any]) -> ToolDispatchResult:
        """
        Execute a function call using the matching tool.

        Args:
            tool_call_section: The function_call section dict.

        Returns:
            The output payload and whether the tool was invoked. Tolerant dispatch failures
            retain their error payload with invoked=False.
        """

        async def resolve_tools_async() -> tuple[Sequence[Tool], dict[str, ToolExecutor]]:
            await self._initialize_tools_async()
            return self._tools, self._custom_functions

        call = PendingToolCall(
            call_id=str(tool_call_section.get("call_id", "")),
            name=tool_call_section.get("name"),
            arguments=tool_call_section.get("arguments", "{}"),
            section=tool_call_section,
        )
        return await dispatch_tool_call_async(
            call=call,
            resolve_tools_async=resolve_tools_async,
            fail_on_missing_function=self._fail_on_missing_function,
        )

    def _make_tool_piece(
        self, *, result: ToolDispatchResult, call_id: str, reference_piece: MessagePiece
    ) -> MessagePiece:
        """
        Create a function_call_output MessagePiece.

        Args:
            result: The dispatch result to record.
            call_id: The call ID for the function call.
            reference_piece: A reference piece to copy conversation context from.

        Returns:
            A MessagePiece containing the function call output.
        """
        return make_tool_result_piece(result=result, call_id=call_id, reference_piece=reference_piece)
