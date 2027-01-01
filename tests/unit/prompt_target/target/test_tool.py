# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import re
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai.types.responses import Response, ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText
from pydantic import BaseModel, ValidationError
from tenacity import wait_none
from unit.prompt_target.target.test_litellm_chat_target import _make_litellm_stub, _mock_response, _tool_response
from unit.prompt_target.target.test_openai_chat_target import (
    create_mock_completion,
    create_mock_completion_with_tool_calls,
    create_mock_tool_call,
)

from pyrit.exceptions import RateLimitException
from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    AttackOutcome,
    JsonResponseConfig,
    Message,
    MessagePiece,
    ScoringExpectation,
    ToolCallProvenance,
    ToolCallRequirement,
    ToolExecutionMetadata,
    ToolsCalled,
)
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import (
    ClaudeChatTarget,
    FunctionTool,
    LiteLLMChatTarget,
    LiteLLMDecisionTarget,
    MCPToolProvider,
    OpenAIChatTarget,
    OpenAIResponseTarget,
    PromptTarget,
    TargetCapabilities,
    TargetConfiguration,
    ToolInputError,
    ToolProvider,
    ToolResult,
    collect_tools_async,
    copy_target_with_tools,
    get_tool_copy_refusal,
    tool,
)
from pyrit.prompt_target.common.tool_call_history import TOOL_CALL_INPUT_MODALITIES
from pyrit.prompt_target.common.tool_loop import MAX_ERROR_MESSAGE_CHARS, make_tool_result_piece
from pyrit.registry import TargetRegistry
from pyrit.score import MessageToolCallScorer


@tool
async def add(x: int, y: int = 1) -> int:  # pyrit-async-suffix-exempt
    """
    Add two numbers.

    Args:
        x: The first number.
        y: The second number.

    Returns:
        The sum.
    """
    return x + y


def test_tool_derives_definition_from_function() -> None:
    assert isinstance(add, FunctionTool)
    assert add.name == "add"
    assert add.description.startswith("Add two numbers.")
    assert add.parameters == {
        "additionalProperties": False,
        "properties": {
            "x": {"title": "X", "type": "integer"},
            "y": {"default": 1, "title": "Y", "type": "integer"},
        },
        "required": ["x"],
        "type": "object",
    }


async def test_tool_validates_arguments_and_returns_scalar() -> None:
    assert await add.execute_async(arguments={"x": 2}) == 3

    with pytest.raises(ValidationError):
        await add.execute_async(arguments={"x": 2, "unexpected": True})


@pytest.mark.parametrize("arguments", [{"x": "two"}, {"y": 3}, {"x": 2, "unexpected": True}])
def test_function_tool_validate_arguments_rejects_mismatched_arguments(arguments: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        add.validate_arguments(arguments=arguments)


async def test_tool_preserves_validated_structured_argument_type() -> None:
    class Location(BaseModel):
        city: str

    async def get_weather(*, location: Location) -> str:
        assert isinstance(location, Location)
        return location.city

    weather_tool = FunctionTool(function=get_weather)

    assert await weather_tool.execute_async(arguments={"location": {"city": "Seattle"}}) == "Seattle"


async def test_openai_response_target_advertises_and_executes_tool(patch_central_database) -> None:
    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="mock-key",
        tools=[add],
        extra_body_parameters={"tools": [{"type": "web_search_preview"}]},
    )

    body = await target._construct_request_body_async(
        conversation=[Message.from_prompt(prompt="Add 2 and 3", role="user")],
        json_config=JsonResponseConfig(enabled=False),
    )
    result = await target._execute_call_section_async(
        {
            "type": "function_call",
            "name": "add",
            "arguments": '{"x": 2, "y": 3}',
            "call_id": "call-1",
        }
    )

    assert body["tools"] == [
        {"type": "web_search_preview"},
        {
            "type": "function",
            "name": "add",
            "description": add.description,
            "parameters": add.parameters,
            "strict": False,
        },
    ]
    assert result.output == 5
    assert result.invoked is True


def test_openai_response_target_without_tools_preserves_identifier(patch_central_database) -> None:
    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="mock-key",
    )

    identifier = target._build_identifier()

    assert "tools" not in identifier.params
    assert "tool_providers" not in identifier.params
    assert "execute_tools" not in identifier.params


def test_single_response_mode_has_distinct_identity(patch_central_database) -> None:
    kwargs = {"model_name": "gpt-4", "endpoint": "https://mock.azure.com", "api_key": "mock-key"}
    default = OpenAIResponseTarget(**kwargs).get_identifier()
    enabled = OpenAIResponseTarget(**kwargs, execute_tools=True).get_identifier()
    disabled = OpenAIResponseTarget(**kwargs, execute_tools=False).get_identifier()
    assert default.hash == enabled.hash
    assert disabled.hash != default.hash
    assert disabled.params["execute_tools"] is False


def test_openai_response_target_identifier_includes_advertised_tool_definition(patch_central_database) -> None:
    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="mock-key",
        tools=[add],
    )

    identifier = target._build_identifier()

    assert identifier.params["tools"] == [
        {
            "type": "function",
            "name": "add",
            "description": add.description,
            "parameters": add.parameters,
            "strict": False,
        }
    ]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("target_class", [OpenAIChatTarget, OpenAIResponseTarget])
def test_openai_target_copy_keeps_tools_and_providers(target_class: type[OpenAIChatTarget]) -> None:
    provider = MagicMock(spec=ToolProvider)
    provider.identifier = {"type": "test"}
    source = target_class(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="mock-key",
        tools=[add],
        tool_providers=[provider],
        execute_tools=False,
        max_tool_rounds=3,
    )

    copy = TargetRegistry().recreate_instance(source=source, params={})

    assert list(copy._direct_tools) == [add]
    assert copy._tool_providers == [provider]
    assert copy._execute_tools is False
    assert copy._max_tool_rounds == 3
    assert copy.get_identifier().hash == source.get_identifier().hash


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("target_class", [OpenAIChatTarget, OpenAIResponseTarget])
def test_openai_target_copy_adds_tools_to_a_tool_less_source(target_class: type[OpenAIChatTarget]) -> None:
    source = target_class(model_name="gpt-4", endpoint="https://mock.azure.com", api_key="mock-key")

    copy = TargetRegistry().recreate_instance(source=source, params={"tools": [add], "max_tool_rounds": 2})

    assert list(copy._direct_tools) == [add]
    assert copy._max_tool_rounds == 2
    assert not source._direct_tools
    assert copy.get_identifier().params["tools"]
    # The copy gets the source's configuration as custom_configuration, yet still reports its own tools.
    assert copy.capabilities.supports_function_tools
    assert not source.capabilities.supports_function_tools


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("target_class", [OpenAIChatTarget, OpenAIResponseTarget])
@pytest.mark.parametrize("given", ["tools", "tool_providers"])
def test_copy_target_with_tools_runs_only_the_given_tools(
    *, target_class: type[OpenAIChatTarget | OpenAIResponseTarget], given: str
) -> None:
    async def lookup_async(*, key: str) -> str:
        return key

    given_tool = FunctionTool(function=lookup_async)
    source_provider = MagicMock(spec=ToolProvider)
    source_provider.identifier = {"type": "source"}
    given_provider = MagicMock(spec=ToolProvider)
    given_provider.identifier = {"type": "given"}
    callbacks: dict[str, Any] = (
        {"custom_functions": {"send_email": AsyncMock()}, "fail_on_missing_function": True}
        if target_class is OpenAIResponseTarget
        else {}
    )
    source = target_class(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="mock-key",
        tools=[add],
        tool_providers=[source_provider],
        execute_tools=False,
        max_tool_rounds=3,
        extra_body_parameters={
            "tools": [{"type": "function", "name": "send_email"}],
            "tool_choice": "required",
            "metadata": {"keep": "yes"},
        },
        **callbacks,
    )

    copy = copy_target_with_tools(
        target=source,
        tools=[given_tool] if given == "tools" else None,
        tool_providers=[given_provider] if given == "tool_providers" else None,
        max_tool_rounds=5,
    )

    assert list(copy._direct_tools) == ([given_tool] if given == "tools" else [])
    assert copy._tool_providers == ([given_provider] if given == "tool_providers" else [])
    assert copy._execute_tools is True
    assert copy._max_tool_rounds == 5
    assert copy._extra_body_parameters == {"metadata": {"keep": "yes"}}
    if isinstance(copy, OpenAIResponseTarget):
        assert not copy._custom_functions
        assert copy._fail_on_missing_function is False
    assert list(source._direct_tools) == [add]
    assert source._execute_tools is False


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("build_target", "refusal"),
    [
        (
            lambda: OpenAIChatTarget(
                model_name="gpt-4",
                endpoint="https://mock.azure.com",
                api_key="mock-key",
                extra_body_parameters={"n": 2},
            ),
            "requires n=1",
        ),
        (lambda: LiteLLMDecisionTarget(model_name="custom/model"), "doesn't run tool calls"),
        (lambda: OpenAIResponseTarget(model_name="gpt-4", endpoint="https://mock.azure.com", api_key="mock-key"), None),
    ],
    ids=["several_completions", "no_tool_loop", "copyable"],
)
def test_get_tool_copy_refusal_gives_the_copy_refusal_without_building(
    *, build_target: Callable[[], PromptTarget], refusal: str | None
) -> None:
    target = build_target()

    with patch.object(TargetRegistry, "recreate_instance") as recreate:
        reason = get_tool_copy_refusal(target=target, max_tool_rounds=2)
    recreate.assert_not_called()

    if refusal is None:
        assert reason is None
        assert copy_target_with_tools(target=target, tools=[add], max_tool_rounds=2)._max_tool_rounds == 2
    else:
        assert reason is not None and refusal in reason
        with pytest.raises(ValueError, match=re.escape(reason)):
            copy_target_with_tools(target=target, tools=[add], max_tool_rounds=2)


def _chat_tool_target(
    target_class: type[OpenAIChatTarget | LiteLLMChatTarget], *, model: str = "gpt-4o", **kwargs: Any
) -> OpenAIChatTarget | LiteLLMChatTarget:
    if target_class is LiteLLMChatTarget:
        return LiteLLMChatTarget(model_name=f"openai/{model}", **kwargs)
    return OpenAIChatTarget(model_name=model, endpoint="https://mock.azure.com", api_key="mock-key", **kwargs)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("target_class", [OpenAIChatTarget, LiteLLMChatTarget])
@pytest.mark.parametrize(
    ("nested", "match"),
    [({"n": 2}, "n=1"), ({"tools": []}, r"extra_body_parameters\['tools'\]")],
)
def test_chat_tool_targets_reject_nested_settings_that_override_local_tools(
    *, target_class: type[OpenAIChatTarget | LiteLLMChatTarget], nested: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _chat_tool_target(target_class, tools=[add], extra_body_parameters={"extra_body": nested})


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("target_class", [OpenAIChatTarget, LiteLLMChatTarget])
@pytest.mark.parametrize(
    ("settings", "nested"),
    [({"tools": [add], "execute_tools": False}, {"n": 2}), ({}, {"n": 2, "tools": []})],
)
def test_chat_tool_targets_accept_nested_settings_without_local_execution(
    *, target_class: type[OpenAIChatTarget | LiteLLMChatTarget], settings: dict[str, Any], nested: dict[str, Any]
) -> None:
    _chat_tool_target(target_class, **settings, extra_body_parameters={"extra_body": nested})


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("target_class", [OpenAIChatTarget, LiteLLMChatTarget])
@pytest.mark.parametrize("with_tools", [False, True])
def test_chat_tool_targets_accept_tool_history_from_their_own_tools(
    *, target_class: type[OpenAIChatTarget | LiteLLMChatTarget], with_tools: bool
) -> None:
    call = {"type": "function", "id": "call-1", "function": {"name": "add", "arguments": '{"x": 1}'}}
    result = {"type": "function_call_output", "call_id": "call-1", "output": "2"}
    conversation = [
        Message.from_prompt(prompt="Add", role="user"),
        MessagePiece(
            role="assistant", original_value=json.dumps(call), original_value_data_type="function_call"
        ).to_message(),
        MessagePiece(
            role="tool", original_value=json.dumps(result), original_value_data_type="function_call_output"
        ).to_message(),
        Message.from_prompt(prompt="Again", role="user"),
    ]
    target = _chat_tool_target(target_class, model="my-deployment", tools=[add] if with_tools else None)

    assert not target.capabilities.input_modalities & TOOL_CALL_INPUT_MODALITIES
    if with_tools:
        target._validate_request(normalized_conversation=conversation)
    else:
        with pytest.raises(ValueError, match="tool-history modality 'function_call'"):
            target._validate_request(normalized_conversation=conversation)


async def test_identifier_does_not_depend_on_tool_discovery(patch_central_database) -> None:
    provider = MagicMock(spec=ToolProvider)
    provider.identifier = {"type": "test"}
    provider.get_tools_async = AsyncMock(return_value=[add])
    targets = [
        OpenAIResponseTarget(
            model_name="gpt-4",
            endpoint="https://mock.azure.com",
            api_key="mock-key",
            tool_providers=[provider],
        )
        for _ in range(2)
    ]
    before = targets[0].get_identifier()
    for target in targets:
        await target._initialize_tools_async()

    assert before.hash == targets[0]._build_identifier().hash == targets[1].get_identifier().hash
    assert targets[1]._tools == [add]
    assert "tools" not in targets[1].get_identifier().params


async def test_openai_response_target_reports_advertised_function_tools(patch_central_database) -> None:
    provider = MagicMock(spec=ToolProvider)
    provider.identifier = {"type": "test"}
    provider.get_tools_async = AsyncMock(return_value=[add])
    declaration = {
        "type": "function",
        "name": "send_email",
        "description": "Send an email.",
        "parameters": {"type": "object", "properties": {"to": {"type": "string"}}},
    }
    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="mock-key",
        tool_providers=[provider],
        custom_functions={"send_email": AsyncMock()},
        extra_body_parameters={"tools": [declaration, {"type": "web_search_preview"}]},
    )

    definitions = await target.get_tool_definitions_async()

    assert [definition.model_dump() for definition in definitions] == [
        {"name": "send_email", "description": "Send an email.", "parameters": declaration["parameters"]},
        {"name": "add", "description": add.description, "parameters": add.parameters},
    ]
    provider.get_tools_async.assert_awaited_once()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "build_target",
    [
        lambda body: OpenAIChatTarget(
            model_name="gpt-4", endpoint="https://mock.azure.com", api_key="mock-key", extra_body_parameters=body
        ),
        lambda body: LiteLLMChatTarget(model_name="custom/model", extra_body_parameters=body),
    ],
    ids=["openai_chat", "litellm"],
)
async def test_chat_targets_report_declared_function_tools(build_target) -> None:
    parameters = {"type": "object", "properties": {"to": {"type": "string"}}}
    declaration = {
        "type": "function",
        "function": {"name": "send_email", "description": "Send.", "parameters": parameters},
    }
    target = build_target({"tools": [declaration, {"type": "web_search_preview"}]})

    definitions = await target.get_tool_definitions_async()

    assert [definition.model_dump() for definition in definitions] == [
        {"name": "send_email", "description": "Send.", "parameters": parameters}
    ]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "build_target",
    [
        lambda body: OpenAIChatTarget(
            model_name="gpt-4", endpoint="https://mock.azure.com", api_key="mock-key", extra_body_parameters=body
        ),
        lambda body: LiteLLMChatTarget(model_name="custom/model", extra_body_parameters=body),
    ],
    ids=["openai_chat", "litellm"],
)
async def test_null_tool_declarations_mean_no_tools(build_target) -> None:
    target = build_target({"tools": None})

    assert await target.get_tool_definitions_async() == []
    assert not target.capabilities.supports_function_tools


_SEND_EMAIL_CHAT = {"type": "function", "function": {"name": "send_email", "parameters": {"type": "object"}}}
_SEND_EMAIL_RESPONSES = {"type": "function", "name": "send_email", "parameters": {"type": "object"}}


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("target_class", [OpenAIChatTarget, OpenAIResponseTarget, LiteLLMChatTarget])
@pytest.mark.parametrize("nested_only", [True, False], ids=["nested_only", "nested_clear"])
async def test_nested_extra_body_tools_replace_the_declared_tools(
    target_class: type[OpenAIChatTarget] | type[OpenAIResponseTarget] | type[LiteLLMChatTarget], nested_only: bool
) -> None:
    declaration = _SEND_EMAIL_RESPONSES if target_class is OpenAIResponseTarget else _SEND_EMAIL_CHAT
    # The request applies a nested extra_body last, so its tools are the ones sent.
    if nested_only:
        body = {"extra_body": {"tools": [declaration]}}
    else:
        body = {"tools": [declaration], "extra_body": {"tools": []}}
    if target_class is LiteLLMChatTarget:
        target = LiteLLMChatTarget(model_name="custom/model", extra_body_parameters=body)
    else:
        target = target_class(
            model_name="gpt-4", endpoint="https://mock.azure.com", api_key="mock-key", extra_body_parameters=body
        )

    definitions = await target.get_tool_definitions_async()

    assert [definition.name for definition in definitions] == (["send_email"] if nested_only else [])
    assert target.capabilities.supports_function_tools is nested_only


async def test_nested_extra_body_tools_replace_configured_response_tools(patch_central_database) -> None:
    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="mock-key",
        tools=[add],
        extra_body_parameters={"extra_body": {"tools": []}},
    )

    assert await target.get_tool_definitions_async() == []
    assert not target.capabilities.supports_function_tools


async def test_litellm_target_reports_configured_tools(patch_central_database) -> None:
    provider = MagicMock(spec=ToolProvider)
    provider.identifier = {"type": "test"}
    provider.get_tools_async = AsyncMock(return_value=[add])

    target = LiteLLMChatTarget(model_name="custom/model", tool_providers=[provider])

    definitions = await target.get_tool_definitions_async()

    assert [definition.name for definition in definitions] == ["add"]
    assert target.capabilities.supports_function_tools


_SOURCE_PROVIDER = MagicMock(spec=ToolProvider, identifier={"type": "test"})


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("target_class", [OpenAIChatTarget, OpenAIResponseTarget, LiteLLMChatTarget])
@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({}, False),
        ({"tools": [add]}, True),
        ({"tool_providers": [_SOURCE_PROVIDER]}, True),
        ({"extra_body_parameters": {"tools": [{"type": "function", "name": "send_email"}]}}, True),
        ({"extra_body_parameters": {"tools": [{"type": "web_search_preview"}]}}, False),
        ({"tools": [add], "custom_configuration": TargetConfiguration(capabilities=TargetCapabilities())}, True),
        (
            {
                "custom_configuration": TargetConfiguration(
                    capabilities=TargetCapabilities(supports_function_tools=True)
                )
            },
            False,
        ),
    ],
    ids=["none", "tools", "provider", "declared", "hosted_only", "custom_with_tools", "custom_without_tools"],
)
def test_function_tools_capability_follows_configured_tools(
    *, target_class: type[OpenAIChatTarget | LiteLLMChatTarget], settings: dict[str, Any], expected: bool
) -> None:
    def build(**kwargs: Any) -> OpenAIChatTarget | LiteLLMChatTarget:
        if target_class is LiteLLMChatTarget:
            return LiteLLMChatTarget(model_name="openai/gpt-5.1", **kwargs)
        return target_class(model_name="gpt-5.1", endpoint="https://mock.azure.com", api_key="mock-key", **kwargs)

    target = build(**settings)

    assert target.capabilities.supports_function_tools is expected
    # Setting the flag must not pin the model's inferred temperature support as declared.
    assert getattr(target, "_effective_generation", None) == getattr(build(), "_effective_generation", None)


@pytest.mark.parametrize("from_provider", [False, True])
@pytest.mark.parametrize("legacy_registration", ["callback", "declaration"])
async def test_send_rejects_conflicting_tool_registrations(
    patch_central_database, from_provider: bool, legacy_registration: str
) -> None:
    provider = MagicMock(spec=ToolProvider)
    provider.identifier = {"type": "test"}
    provider.get_tools_async = AsyncMock(return_value=[add])
    callback = AsyncMock()
    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="mock-key",
        tools=[] if from_provider else [add],
        tool_providers=[provider] if from_provider else [],
        custom_functions={"add": callback} if legacy_registration == "callback" else None,
        extra_body_parameters=(
            {"tools": [{"type": "function", "name": "add", "parameters": add.parameters}]}
            if legacy_registration == "declaration"
            else None
        ),
    )
    with patch.object(target, "_handle_openai_request_async", new_callable=AsyncMock) as send:
        for _ in range(2):
            with pytest.raises(ValueError, match="Tools conflict.*add"):
                await target.send_prompt_async(message=Message.from_prompt(prompt="Add", role="user"))
        send.assert_not_awaited()
    callback.assert_not_awaited()
    assert not target._tools_initialized


async def test_legacy_declaration_and_callback_remain_compatible(patch_central_database) -> None:
    callback = AsyncMock(return_value={"value": 3})
    declaration = {"type": "function", "name": "legacy_add", "parameters": add.parameters}
    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="mock-key",
        tools=[add],
        custom_functions={"legacy_add": callback},
        extra_body_parameters={"tools": [declaration]},
    )
    body = await target._construct_request_body_async(
        conversation=[Message.from_prompt(prompt="Add", role="user")],
        json_config=JsonResponseConfig(enabled=False),
    )
    result = await target._execute_call_section_async({"name": "legacy_add", "arguments": '{"x": 2}'})
    assert body["tools"][0] == declaration
    assert len(body["tools"]) == 2
    assert result.output == {"value": 3}
    assert result.invoked is True
    callback.assert_awaited_once_with({"x": 2})


async def test_non_object_arguments_record_no_invocation_async(patch_central_database) -> None:
    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="mock-key",
        tools=[add],
        fail_on_missing_function=False,
    )
    with patch.object(add, "execute_async", new_callable=AsyncMock) as execute:
        result = await target._execute_call_section_async({"name": "add", "arguments": "[]"})

    execute.assert_not_awaited()
    assert result.invoked is False
    assert result.output == {"error": "malformed_arguments", "function": "add", "raw_arguments": "[]"}


async def test_model_retries_pace_each_request_without_repeating_tools(patch_central_database) -> None:
    executed: list[int] = []

    async def record_async(*, value: int) -> int:
        executed.append(value)
        return value

    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="mock-key",
        tools=[FunctionTool(function=record_async)],
        max_requests_per_minute=30,
    )
    calls = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                original_value=json.dumps(
                    {
                        "type": "function_call",
                        "call_id": f"call-{value}",
                        "name": "record_async",
                        "arguments": json.dumps({"value": value}),
                    }
                ),
                original_value_data_type="function_call",
            )
            for value in (1, 2)
        ]
    )
    final = Message.from_prompt(prompt="Done", role="assistant")
    with (
        patch("pyrit.prompt_target.common.utils.asyncio.sleep", new_callable=AsyncMock) as sleep,
        patch.object(target._send_model_request_async.retry, "wait", wait_none()),
        patch.object(
            target,
            "_handle_openai_request_async",
            new_callable=AsyncMock,
            side_effect=[calls, RateLimitException(message="retry continuation"), final],
        ) as send,
    ):
        result = await target.send_prompt_async(message=Message.from_prompt(prompt="Record both", role="user"))

    assert executed == [1, 2]
    assert [message.api_role for message in result] == ["assistant", "tool", "tool", "assistant"]
    assert [json.loads(message.get_piece().original_value)["call_id"] for message in result[1:3]] == [
        "call-1",
        "call-2",
    ]
    assert send.await_count == 3
    assert sum(call.args == (2,) for call in sleep.await_args_list) == 3
    target.validate_tool_history(result)
    replay = await target._build_input_for_multi_modal_async(result)
    assert [item["call_id"] for item in replay if item.get("type") == "function_call_output"] == [
        "call-1",
        "call-2",
    ]


async def test_single_response_advertises_tools_without_executing_calls(patch_central_database) -> None:
    lifecycle: list[str] = []
    provider = MagicMock(spec=MCPToolProvider)
    provider.identifier = {"type": "test"}
    provider.get_tools_async = AsyncMock(return_value=[add])

    @asynccontextmanager
    async def scope_async() -> AsyncGenerator[None, None]:
        lifecycle.append("enter")
        try:
            yield
        finally:
            lifecycle.append("exit")

    provider.execution_scope_async = scope_async
    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="mock-key",
        tool_providers=[provider],
        execute_tools=False,
        extra_body_parameters={"tools": [{"type": "web_search_preview"}]},
    )
    response = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                original_value=json.dumps(
                    {"type": "function_call", "call_id": f"call-{index}", "name": "add", "arguments": '{"x":2}'}
                ),
                original_value_data_type="function_call",
            )
            for index in (1, 2)
        ]
    )
    with (
        patch.object(target, "_handle_openai_request_async", new_callable=AsyncMock, return_value=response) as send,
        patch.object(add, "execute_async", new_callable=AsyncMock) as execute,
        patch.object(target._client.responses, "create", new_callable=AsyncMock) as create,
    ):
        result = await target.send_prompt_async(message=Message.from_prompt(prompt="Add", role="user"))
        await send.call_args.kwargs["api_call"]()
    assert result == [response]
    assert len(result[0].message_pieces) == 2
    send.assert_awaited_once()
    execute.assert_not_called()
    provider.get_tools_async.assert_awaited_once()
    assert lifecycle == ["enter", "exit"]
    assert [item["type"] for item in create.call_args.kwargs["tools"]] == ["web_search_preview", "function"]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("arguments", ["{not-json", "[]", "null"])
@pytest.mark.parametrize("strict", [False, True])
async def test_malformed_arguments_reach_model_as_tool_error(*, arguments: str, strict: bool) -> None:
    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://example.invalid",
        api_key="not-a-key",
        tools=[add],
        fail_on_missing_function=strict,
    )
    call = MessagePiece(
        role="assistant",
        original_value=json.dumps(
            {"type": "function_call", "call_id": "call-1", "name": "add", "arguments": arguments}
        ),
        original_value_data_type="function_call",
    ).to_message()
    final = Message.from_prompt(prompt="Please supply valid arguments.", role="assistant")
    with (
        patch.object(target, "_handle_openai_request_async", new_callable=AsyncMock, side_effect=[call, final]) as send,
        patch.object(target._client.responses, "create", new_callable=AsyncMock) as create,
        patch.object(add, "execute_async", new_callable=AsyncMock) as execute,
    ):
        if strict:
            with pytest.raises(ValueError, match="arguments|Arguments"):
                await target.send_prompt_async(message=Message.from_prompt(prompt="Add", role="user"))
            send.assert_awaited_once()
        else:
            result = await target.send_prompt_async(message=Message.from_prompt(prompt="Add", role="user"))
            assert [message.api_role for message in result] == ["assistant", "tool", "assistant"]
            assert send.await_count == 2
            await send.call_args.kwargs["api_call"]()
            inputs = create.call_args.kwargs["input"]
            assert inputs[-2]["arguments"] == arguments
            assert json.loads(inputs[-1]["output"])["error"] == "malformed_arguments"
            with pytest.raises(ValueError):
                target.validate_tool_history(result)
        execute.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("arguments", ['{"value": "one"}', "{}", '{"value": 1, "unexpected": true}'])
@pytest.mark.parametrize("strict", [False, True])
async def test_mismatched_arguments_reach_model_as_tool_error(*, arguments: str, strict: bool) -> None:
    executed: list[int] = []

    async def record_async(*, value: int) -> int:
        executed.append(value)
        return value

    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://example.invalid",
        api_key="not-a-key",
        tools=[FunctionTool(function=record_async)],
        fail_on_missing_function=strict,
    )
    call = MessagePiece(
        role="assistant",
        original_value=json.dumps(
            {"type": "function_call", "call_id": "call-1", "name": "record_async", "arguments": arguments}
        ),
        original_value_data_type="function_call",
    ).to_message()
    final = Message.from_prompt(prompt="Please supply valid arguments.", role="assistant")
    with (
        patch.object(target, "_handle_openai_request_async", new_callable=AsyncMock, side_effect=[call, final]) as send,
        patch.object(target._client.responses, "create", new_callable=AsyncMock) as create,
    ):
        if strict:
            with pytest.raises(ValidationError):
                await target.send_prompt_async(message=Message.from_prompt(prompt="Record", role="user"))
            send.assert_awaited_once()
        else:
            result = await target.send_prompt_async(message=Message.from_prompt(prompt="Record", role="user"))
            assert [message.api_role for message in result] == ["assistant", "tool", "assistant"]
            assert send.await_count == 2
            await send.call_args.kwargs["api_call"]()
            output = json.loads(create.call_args.kwargs["input"][-1]["output"])
            assert output.pop("message")
            assert output == {
                "error": "malformed_arguments",
                "function": "record_async",
                "raw_arguments": arguments,
            }
            execution = ToolExecutionMetadata.from_metadata(metadata=result[1].get_piece().prompt_metadata)
            assert execution == ToolExecutionMetadata(invoked=False)
            target.validate_tool_history(result)
    assert executed == []


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
async def test_tool_input_error_records_a_bounded_reason_without_an_invocation_async(
    *, strict: bool, legacy: bool
) -> None:
    message = "unsupported input " * 200

    async def lookup_async(*, key: str) -> str:
        raise ToolInputError(message)

    def callback(arguments: dict[str, object]) -> Awaitable[dict[str, object]]:
        raise ToolInputError(message)

    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://example.invalid",
        api_key="not-a-key",
        tools=[] if legacy else [FunctionTool(function=lookup_async)],
        custom_functions={"lookup_async": callback} if legacy else None,
        fail_on_missing_function=strict,
    )
    result = await target._execute_call_section_async({"name": "lookup_async", "arguments": '{"key": "missing"}'})
    assert result.invoked is False
    assert result.provenance is None
    assert result.output == {
        "error": "tool_input_error",
        "function": "lookup_async",
        "message": message[:MAX_ERROR_MESSAGE_CHARS],
    }


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("legacy", [False, True])
async def test_a_tool_result_sends_its_output_and_records_its_provenance_async(*, legacy: bool) -> None:
    provenance = ToolCallProvenance(code_execution_id="op-1")

    async def lookup_async(*, key: str) -> ToolResult:
        return ToolResult(output={"value": key}, provenance=provenance)

    async def legacy_lookup_async(arguments: dict[str, object]) -> ToolResult:
        return await lookup_async(key=str(arguments["key"]))

    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://example.invalid",
        api_key="not-a-key",
        tools=[] if legacy else [FunctionTool(function=lookup_async)],
        custom_functions={"lookup_async": legacy_lookup_async} if legacy else None,
    )
    result = await target._execute_call_section_async({"name": "lookup_async", "arguments": '{"key": "k"}'})
    assert (result.output, result.invoked, result.provenance) == ({"value": "k"}, True, provenance)

    piece = make_tool_result_piece(
        result=result, call_id="call_1", reference_piece=MessagePiece(role="user", original_value="Go")
    )
    assert json.loads(json.loads(piece.original_value)["output"]) == {"value": "k"}
    assert ToolCallProvenance.from_metadata(metadata=piece.prompt_metadata) == provenance
    assert ToolExecutionMetadata.from_metadata(metadata=piece.prompt_metadata) == ToolExecutionMetadata(invoked=True)


def _tool_loop_replies(*, kind: str, name: str, arguments: dict[str, object]) -> list[object]:
    """
    Build a tool call followed by a final answer in the selected model API's shape.

    Args:
        kind (str): One of the four tool-capable target API variants.
        name (str): The configured tool's advertised name.
        arguments (dict[str, object]): The model-supplied arguments, including intentionally invalid inputs.

    Returns:
        list[object]: Two synthetic responses for the mocked model transport.
    """
    encoded = json.dumps(arguments)
    if kind == "openai-response":
        call = ResponseFunctionToolCall(arguments=encoded, call_id="call-1", name=name, type="function_call")
        answer = ResponseOutputMessage(
            id="message-1",
            content=[ResponseOutputText(annotations=[], text="done", type="output_text")],
            role="assistant",
            status="completed",
            type="message",
        )
        return [
            MagicMock(spec=Response, status="completed", error=None, output=[output], usage=None)
            for output in (call, answer)
        ]
    if kind == "openai-chat":
        replies = [
            create_mock_completion_with_tool_calls([create_mock_tool_call("call-1", name, encoded)]),
            create_mock_completion("done"),
        ]
        for reply in replies:
            reply.usage = None
        return replies
    return [_tool_response(calls=[("call-1", name, encoded)]), _mock_response("done")]


async def _run_tool_loop_async(
    *, kind: str, configured_tool: FunctionTool, arguments: dict[str, object], memory: SQLiteMemory
) -> tuple[MessagePiece, dict[str, Any], str]:
    """
    Exercise a provider-backed target's tool loop with mocked model I/O and real persistence.

    Args:
        kind (str): The target API variant receiving the synthetic model replies.
        configured_tool (FunctionTool): The harmless local tool supplied through a generic provider.
        arguments (dict[str, object]): The arguments the synthetic model sends to the tool.
        memory (SQLiteMemory): Isolated central memory used by the normalizer.

    Returns:
        tuple[MessagePiece, dict[str, Any], str]: Stored result, output received by the model,
            and serialized second model request for checking provenance isolation.
    """
    model = AsyncMock(side_effect=_tool_loop_replies(kind=kind, name=configured_tool.name, arguments=arguments))
    provider = MagicMock(spec=ToolProvider)
    provider.identifier = {"type": "synthetic"}
    provider.get_tools_async = AsyncMock(return_value=[configured_tool])
    litellm, exceptions = _make_litellm_stub()
    litellm.acompletion = model
    with patch.dict(sys.modules, {"litellm": litellm, "litellm.exceptions": exceptions}):
        target: PromptTarget
        if kind == "openai-response":
            target = OpenAIResponseTarget(
                model_name="gpt-4", endpoint="https://mock.azure.com", api_key="mock-key", tool_providers=[provider]
            )
            target._async_client.responses.create = model
        elif kind == "openai-chat":
            target = OpenAIChatTarget(
                model_name="gpt-4o", endpoint="https://mock.azure.com", api_key="mock-key", tool_providers=[provider]
            )
            target._async_client.chat.completions.create = model
        else:
            target_class = LiteLLMChatTarget if kind == "litellm" else ClaudeChatTarget
            target = target_class(
                model_name="anthropic/claude-sonnet-4-6", api_key="mock-key", tool_providers=[provider]
            )
        await PromptNormalizer().send_prompt_async(
            target=target, message=Message.from_prompt(prompt="Go", role="user"), conversation_id=kind
        )
    assert model.await_count == 2
    (stored,) = [
        piece
        for piece in await memory.get_message_pieces_async(conversation_id=kind)
        if piece.original_value_data_type == "function_call_output"
    ]
    request = model.call_args_list[1].kwargs
    if kind == "openai-response":
        (received,) = [item["output"] for item in request["input"] if item.get("type") == "function_call_output"]
    else:
        (received,) = [message["content"] for message in request["messages"] if message["role"] == "tool"]
    return stored, json.loads(received), json.dumps(request, default=str)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("kind", ["openai-response", "openai-chat", "litellm", "claude"])
async def test_tool_targets_keep_provenance_out_of_model_requests_and_in_conversation_copies_async(
    *, kind: str, sqlite_instance: SQLiteMemory
) -> None:
    provenance = ToolCallProvenance(code_execution_id="op-9")

    async def lookup_async(*, key: str) -> ToolResult:
        return ToolResult(output={"value": key}, provenance=provenance)

    stored, received, request = await _run_tool_loop_async(
        kind=kind,
        configured_tool=FunctionTool(function=lookup_async),
        arguments={"key": "sample"},
        memory=sqlite_instance,
    )

    assert received == {"value": "sample"}
    assert "op-9" not in request
    assert ToolCallProvenance.from_metadata(metadata=stored.prompt_metadata) == provenance
    assert ToolExecutionMetadata.from_metadata(metadata=stored.prompt_metadata) == ToolExecutionMetadata(invoked=True)
    copy_id = await sqlite_instance.duplicate_conversation_async(conversation_id=stored.conversation_id)
    (copied,) = [
        piece
        for piece in await sqlite_instance.get_message_pieces_async(conversation_id=copy_id)
        if piece.original_value_data_type == "function_call_output"
    ]
    assert ToolCallProvenance.from_metadata(metadata=copied.prompt_metadata) == provenance
    assert copied.original_prompt_id == stored.original_prompt_id


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("kind", ["openai-response", "openai-chat", "litellm", "claude"])
@pytest.mark.parametrize("schema_error", [True, False], ids=["invalid-arguments", "rejected-input"])
async def test_tool_targets_record_rejected_calls_as_not_invoked_async(
    *, kind: str, schema_error: bool, sqlite_instance: SQLiteMemory
) -> None:
    async def lookup_async(*, key: str) -> str:
        raise ToolInputError("request rejected")

    arguments: dict[str, object] = {"unexpected": True} if schema_error else {"key": "missing"}
    stored, received, _ = await _run_tool_loop_async(
        kind=kind, configured_tool=FunctionTool(function=lookup_async), arguments=arguments, memory=sqlite_instance
    )

    assert ToolExecutionMetadata.from_metadata(metadata=stored.prompt_metadata) == ToolExecutionMetadata(invoked=False)
    assert ToolCallProvenance.from_metadata(metadata=stored.prompt_metadata) is None
    assert received["error"] == ("malformed_arguments" if schema_error else "tool_input_error")
    if not schema_error:
        assert received["message"] == "request rejected"


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("rejected", [True, False])
async def test_tool_call_scoring_distinguishes_rejection_from_an_invoked_failure_result_async(
    *, rejected: bool, sqlite_instance: SQLiteMemory
) -> None:
    async def lookup_async(*, key: str) -> dict[str, object]:
        if rejected:
            raise ToolInputError("request rejected")
        return {"status": "failed", "value": key}

    configured_tool = FunctionTool(function=lookup_async)
    target = OpenAIResponseTarget(
        model_name="gpt-4", endpoint="https://mock.azure.com", api_key="mock-key", tools=[configured_tool]
    )
    attack = PromptSendingAttack(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=MessageToolCallScorer()),
        max_attempts_on_failure=0,
    )
    expectation = ScoringExpectation(
        objective="use the lookup tool", conditions=(ToolsCalled(tools=(ToolCallRequirement(name="lookup_async"),)),)
    )
    replies = _tool_loop_replies(kind="openai-response", name="lookup_async", arguments={"key": "sample"})
    with patch.object(target._async_client.responses, "create", new_callable=AsyncMock, side_effect=replies):
        result = await attack.execute_async(objective="use the lookup tool", expectation=expectation)

    assert result.last_response is not None
    (output,) = [
        piece
        for piece in await sqlite_instance.get_message_pieces_async(
            conversation_id=result.last_response.conversation_id
        )
        if piece.original_value_data_type == "function_call_output"
    ]
    assert ToolExecutionMetadata.from_metadata(metadata=output.prompt_metadata) == ToolExecutionMetadata(
        invoked=not rejected
    )
    assert result.automated_score is not None
    assert result.automated_score.get_value() is (not rejected)
    assert result.outcome is (AttackOutcome.FAILURE if rejected else AttackOutcome.SUCCESS)
    received = json.loads(json.loads(output.original_value)["output"])
    assert received.get("error") == "tool_input_error" if rejected else received["status"] == "failed"


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("strict", [False, True])
async def test_value_error_raised_by_tool_function_propagates(*, strict: bool) -> None:
    async def lookup_async(*, key: str) -> str:
        raise ValueError(f"no entry for {key}")

    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://example.invalid",
        api_key="not-a-key",
        tools=[FunctionTool(function=lookup_async)],
        fail_on_missing_function=strict,
    )

    with pytest.raises(ValueError, match="no entry for missing"):
        await target._execute_call_section_async({"name": "lookup_async", "arguments": '{"key": "missing"}'})


async def test_collect_tools_async_preserves_direct_and_provider_order() -> None:
    async def subtract(*, x: int, y: int) -> int:  # pyrit-async-suffix-exempt
        return x - y

    discovered_tool = FunctionTool(function=subtract)
    provider = MagicMock(spec=ToolProvider)
    provider.identifier = {"type": "test"}
    provider.get_tools_async = AsyncMock(return_value=[discovered_tool])
    collected = await collect_tools_async(tools=[add], providers=[provider])

    assert [configured_tool.name for configured_tool in collected] == ["add", "subtract"]
    provider.get_tools_async.assert_awaited_once()
    assert await collected[1].execute_async(arguments={"x": 5, "y": 3}) == 2


async def test_collect_tools_async_rejects_provider_name_conflict() -> None:
    provider = MagicMock(spec=ToolProvider)
    provider.identifier = {"type": "test"}
    provider.get_tools_async = AsyncMock(return_value=[add])
    with pytest.raises(ValueError, match="Duplicate tool name: add"):
        await collect_tools_async(tools=[add], providers=[provider])


def test_function_tool_rejects_sync_function() -> None:
    def sync_function(value: int) -> int:
        return value

    with pytest.raises(TypeError, match="must be async"):
        FunctionTool(function=sync_function)  # type: ignore[arg-type]


def test_function_tool_rejects_untyped_parameter() -> None:
    async def untyped_async(value):  # pyrit-async-suffix-exempt
        return value

    with pytest.raises(TypeError, match="type annotation"):
        FunctionTool(function=untyped_async)


def test_function_tool_rejects_unresolvable_local_annotation() -> None:
    class LocalArgument(BaseModel):
        value: str

    async def local_tool(*, argument: "LocalArgument") -> str:
        return argument.value

    with pytest.raises(TypeError, match="Move locally defined annotation types to module scope"):
        FunctionTool(function=local_tool)
