# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any, ClassVar

from pyrit.common import forward_init_parameters
from pyrit.models import ComponentIdentifier, JsonResponseConfig, Message, MessagePiece, construct_response_from_request
from pyrit.models.messages.chat_message import FunctionCall
from pyrit.prompt_target.common.chat_completions_response_parser import capture_usage_and_finish_reason
from pyrit.prompt_target.common.target_configuration import TargetConfiguration
from pyrit.prompt_target.common.tool_call_history import parse_function_call
from pyrit.prompt_target.common.tool_provider import Tool
from pyrit.prompt_target.litellm_chat_target import LiteLLMChatTarget


class ClaudeChatTarget(LiteLLMChatTarget):
    """Use Claude through LiteLLM's native Anthropic Messages adapter."""

    _API_KEY_ENVIRONMENT_VARIABLE = "ANTHROPIC_API_KEY"
    _ENDPOINT_ENVIRONMENT_VARIABLE = None
    destination_parameters: ClassVar[Mapping[str, bool]] = MappingProxyType({"endpoint": False})
    # The native Anthropic route doesn't use the OpenAI SDK.
    server_header_variables: ClassVar[tuple[str, ...]] = ()
    _JSON_OUTPUT_TOOL_NAME = "pyrit_claude_json_output"
    # Recorded when a target asks for thinking, since earlier versions forced the JSON tool and so skipped the thinking.
    # Increment it when that choice changes again.
    _JSON_TOOL_CHOICE_VERSION: ClassVar[int] = 1

    @forward_init_parameters
    def __init__(
        self,
        *,
        model_name: str,
        api_key: str | Callable[[], str | Awaitable[str]] | None = None,
        endpoint: str | None = None,
        headers: dict[str, str] | None = None,
        custom_configuration: TargetConfiguration | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the native Claude target.

        Args:
            model_name: A Claude name, with or without the ``anthropic/`` prefix.
            api_key: Explicit API key or sync/async token provider. Defaults to
                ``ANTHROPIC_API_KEY``, never ``LITELLM_API_KEY``; an empty string skips that default.
            endpoint: Optional Anthropic API base URL; ignores ``LITELLM_ENDPOINT``.
            headers: Additional request headers, copied at construction.
            custom_configuration: Override model-specific capabilities and policy.
            **kwargs: Forwarded LiteLLM generation, tool, and tracing parameters.

        Raises:
            ValueError: If the model or passthrough parameters select another provider.
        """
        raw_model = model_name.removeprefix("anthropic/")
        if re.fullmatch(r"claude-[A-Za-z0-9][A-Za-z0-9._-]*", raw_model) is None:
            raise ValueError("model_name must be a Claude name or an anthropic/claude-... route.")
        routed_model = f"anthropic/{raw_model}"
        underlying = kwargs.pop("underlying_model", raw_model)
        if underlying not in (None, raw_model, routed_model):
            raise ValueError("underlying_model must match the Claude model_name.")
        extra = kwargs.get("extra_body_parameters") or {}
        if (
            extra.get("model", routed_model) != routed_model
            or extra.get("custom_llm_provider", "anthropic") != "anthropic"
        ):
            raise ValueError("ClaudeChatTarget requires the native anthropic provider route.")
        if {"api_key", "api_base", "headers", "extra_headers", "provider_specific_header"} & extra.keys():
            raise ValueError("Configure Claude credentials, endpoint, and headers through constructor parameters.")
        super().__init__(
            model_name=routed_model,
            underlying_model=raw_model,
            api_key=api_key,
            headers=dict(headers) if headers is not None else None,
            endpoint=endpoint,
            custom_configuration=custom_configuration,
            **kwargs,
        )

    def _build_identifier(self) -> ComponentIdentifier:
        thinks = self._asks_for_thinking(self._extra_body_parameters or {})
        return self._create_identifier(
            params={
                **super()._build_identifier().params,
                "headers": self._identifier_headers(),
                "json_tool_choice_version": self._JSON_TOOL_CHOICE_VERSION if thinks else None,
            }
        )

    def _validate_tool_definitions(self, tools: Sequence[Tool]) -> None:
        super()._validate_tool_definitions(tools)
        names = {tool.name for tool in tools} | {
            definition.get("function", {}).get("name")
            for definition in (self._extra_body_parameters or {}).get("tools") or []
        }
        if self._JSON_OUTPUT_TOOL_NAME in names:
            raise ValueError(f"Tool name {self._JSON_OUTPUT_TOOL_NAME!r} is reserved for Claude JSON output.")

    def _construct_request_body(
        self,
        *,
        messages: list[dict[str, Any]],
        json_config: JsonResponseConfig,
        api_key: str | None = None,
    ) -> dict[str, Any]:
        body = super()._construct_request_body(messages=messages, json_config=json_config, api_key=api_key)
        if not json_config.enabled or json_config.json_schema is not None:
            return body
        # Anthropic's native schema output cannot represent an unconstrained JSON object,
        # and LiteLLM's bare json_object hint does not install a formatting tool.
        body.pop("response_format", None)
        body["tools"] = [
            *body.get("tools", []),
            {
                "type": "function",
                "function": {
                    "name": self._JSON_OUTPUT_TOOL_NAME,
                    "description": "Return the final answer as a JSON object.",
                    "parameters": {"type": "object", "additionalProperties": True},
                },
            },
        ]
        has_user_tools = bool(
            len(body["tools"]) > 1 or (not self._suppress_tools and (self._direct_tools or self._tool_providers))
        )
        force_formatter = not has_user_tools and self._accepts_forced_tool_call(body)
        body.setdefault(
            "tool_choice",
            {"type": "function", "function": {"name": self._JSON_OUTPUT_TOOL_NAME}} if force_formatter else "auto",
        )
        return body

    def _accepts_forced_tool_call(self, body: dict[str, Any]) -> bool:
        """
        Check whether Claude accepts a request that forces a tool call.

        Extended thinking and several newer models reject a forced call with a 400, and forcing one
        with adaptive thinking skips the thinking. Every model accepts ``auto``, so a model missing
        from LiteLLM's model map is treated as one that rejects forced calls.

        Args:
            body (dict[str, Any]): The request body, after passthrough parameters are merged.

        Returns:
            bool: True if the request doesn't ask for thinking and the model is known to allow a forced call.
        """
        if self._asks_for_thinking(body):
            return False
        model_info = self._import_litellm().model_cost.get(self._model_name.removeprefix("anthropic/"))
        return model_info is not None and model_info.get("supports_forced_tool_use") is not False

    @staticmethod
    def _asks_for_thinking(parameters: dict[str, Any]) -> bool:
        # LiteLLM merges a nested ``extra_body`` over the request just before sending it.
        settings = {**parameters, **(parameters.get("extra_body") or {})}
        thinking, effort = settings.get("thinking"), settings.get("reasoning_effort")
        return thinking not in (None, {"type": "disabled"}) or effort not in (None, "none")

    async def _construct_message_from_response_async(self, *, response: Any, request: MessagePiece) -> Message:
        message = await super()._construct_message_from_response_async(response=response, request=request)
        if not self._get_json_response_config(message_piece=request).enabled or any(
            piece.is_truncated or piece.response_error != "none" for piece in message.message_pieces
        ):
            return message
        # The formatting call carries the JSON answer; return it as text, unvalidated, so the
        # caller validates it as it does other targets' JSON replies.
        formatting: list[MessagePiece] = []
        remaining: list[MessagePiece] = []
        for piece in message.message_pieces:
            call = parse_function_call(piece) if piece.converted_value_data_type == "function_call" else None
            if (
                call is not None
                and isinstance(call.function, FunctionCall)
                and call.function.name == self._JSON_OUTPUT_TOOL_NAME
            ):
                formatting.extend(
                    construct_response_from_request(
                        request=request, response_text_pieces=[call.function.arguments], response_type="text"
                    ).message_pieces
                )
            else:
                remaining.append(piece)
        if not formatting:
            return message
        cost = message.message_pieces[0].prompt_metadata.get("token_usage_cost")
        pieces = [*formatting, *remaining]
        capture_usage_and_finish_reason(pieces=pieces, response=response)
        if cost is not None:
            pieces[0].prompt_metadata["token_usage_cost"] = cost
        return Message(message_pieces=pieces)
