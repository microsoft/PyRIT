# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import base64
import copy
import json
import logging
import os
import sys
import types
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from pyrit.exceptions import (
    EmptyResponseException,
    PyritException,
    RateLimitException,
    get_retry_max_num_attempts,
)
from pyrit.exceptions.exception_classes import retry_attempt_limit
from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    AttackOutcome,
    CapabilityName,
    JsonResponseConfig,
    Message,
    MessagePiece,
    MessageScorable,
    ProviderTraceReference,
    ReasoningContentMetadata,
    RequestTraceContext,
    ScoringExpectation,
    ToolCallRequirement,
    ToolExecutionMetadata,
    ToolLoopStop,
    ToolLoopStopReason,
    ToolsCalled,
    TraceScorable,
)
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import (
    ClaudeChatTarget,
    FunctionTool,
    LiteLLMChatTarget,
    LiteLLMDecisionTarget,
    OpenAIChatAudioConfig,
    RoundRobinTarget,
    TargetCapabilities,
    TargetConfiguration,
    TargetTraceConfig,
    ToolInfrastructureError,
    discover_target_capabilities_async,
    tool,
)
from pyrit.prompt_target.common.discover_target_capabilities import CapabilityDiscoveryError
from pyrit.registry import TargetRegistry
from pyrit.score import (
    InMemoryTraceClient,
    InMemoryTraceExporter,
    OtelToolCallScorer,
    OtelTraceSource,
    SpanAttributeTraceResolver,
)

# ---------------------------------------------------------------------------
# LiteLLM stub
# ---------------------------------------------------------------------------


class _StubLiteLLMError(Exception):
    def __init__(self, message: str = "", **kwargs: object) -> None:
        super().__init__(message)
        self.status_code = kwargs.get("status_code")


_EXCEPTION_NAMES = [
    "RateLimitError",
    "APIConnectionError",
    "Timeout",
    "AuthenticationError",
    "InternalServerError",
    "ServiceUnavailableError",
    "BadRequestError",
    "ContentPolicyViolationError",
]


def _make_litellm_stub(
    *,
    supports_vision: bool = True,
    supports_response_schema: bool = False,
    supports_audio_input: bool = False,
    supports_audio_output: bool = False,
    supports_function_calling: bool = False,
):
    mod = types.ModuleType("litellm")
    mod.acompletion = AsyncMock(name="litellm.acompletion")
    mod.supports_vision = MagicMock(return_value=supports_vision)
    mod.supports_response_schema = MagicMock(return_value=supports_response_schema)
    mod.supports_audio_input = MagicMock(return_value=supports_audio_input)
    mod.supports_audio_output = MagicMock(return_value=supports_audio_output)
    mod.supports_function_calling = MagicMock(return_value=supports_function_calling)
    mod.model_cost = {}
    mod.get_supported_openai_params = MagicMock(
        return_value=["temperature", "top_p", "max_tokens", "response_format", "seed", "n", "stop"]
    )

    exc_mod = types.ModuleType("litellm.exceptions")
    for name in _EXCEPTION_NAMES:
        setattr(exc_mod, name, type(name, (_StubLiteLLMError,), {"__module__": "litellm.exceptions"}))
    mod.exceptions = exc_mod
    return mod, exc_mod


@pytest.fixture
def litellm_stub():
    mod, exc_mod = _make_litellm_stub()
    with patch.dict(sys.modules, {"litellm": mod, "litellm.exceptions": exc_mod}):
        yield mod


@pytest.fixture
def target(patch_central_database, litellm_stub) -> LiteLLMChatTarget:
    return LiteLLMChatTarget(model_name="anthropic/claude-sonnet-4-6")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_response(content="hello", finish_reason="stop", model="anthropic/claude-sonnet-4-6"):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].finish_reason = finish_reason
    resp.choices[0].message.content = content
    resp.choices[0].message.tool_calls = None
    resp.choices[0].message.audio = None
    resp.model = model
    resp.usage.prompt_tokens = 10
    resp.usage.completion_tokens = 5
    resp.usage.total_tokens = 15
    resp.usage.cached_tokens = 0
    resp.model_dump_json = MagicMock(return_value=json.dumps({"finish_reason": finish_reason, "content": content}))
    return resp


def _mock_audio_response(transcript="hello there", model="openai/gpt-4o-audio-preview"):
    resp = _mock_response(content=None, model=model)
    resp.choices[0].message.content = None
    audio = MagicMock()
    audio.transcript = transcript
    audio.data = base64.b64encode(b"fake audio bytes").decode("utf-8")
    resp.choices[0].message.audio = audio
    return resp


def _mock_tool_call_response():
    resp = _mock_response(content=None)
    resp.choices[0].message.content = None
    tool_call = MagicMock()
    tool_call.id = "call_123"
    tool_call.function.name = "get_weather"
    tool_call.function.arguments = '{"location": "SF"}'
    resp.choices[0].message.tool_calls = [tool_call]
    return resp


def _user_message(text="test prompt", conversation_id="convo"):
    piece = MessagePiece(
        role="user",
        conversation_id=conversation_id,
        original_value=text,
        original_value_data_type="text",
    )
    return piece.to_message()


def _disabled_json_config() -> JsonResponseConfig:
    return JsonResponseConfig.from_metadata(metadata={})


def _tool_response(*, calls: list[tuple[str, str, str]], finish_reason: str = "tool_calls") -> Any:
    response = _mock_response(content="Checking.", finish_reason=finish_reason)
    response.choices[0].message.tool_calls = []
    for call_id, name, arguments in calls:
        call = MagicMock()
        call.id = call_id
        call.function.name = name
        call.function.arguments = arguments
        response.choices[0].message.tool_calls.append(call)
    return response


@pytest.fixture
def weather_tool() -> tuple[FunctionTool, list[str]]:
    executions: list[str] = []

    @tool
    async def weather_async(*, location: str) -> str:
        executions.append(location)
        return f"Sunny in {location}"

    return weather_async, executions


@pytest.mark.usefixtures("patch_central_database")
class TestLiteLLMToolLoop:
    @pytest.mark.parametrize("target_class", [LiteLLMChatTarget, ClaudeChatTarget])
    @pytest.mark.parametrize("executable", [False, True])
    async def test_null_passthrough_tools_are_omitted_async(
        self,
        *,
        litellm_stub: Any,
        weather_tool: tuple[FunctionTool, list[str]],
        target_class: type[LiteLLMChatTarget],
        executable: bool,
    ) -> None:
        target = target_class(
            model_name="anthropic/claude-sonnet-4-6",
            tools=[weather_tool[0]] if executable else None,
            extra_body_parameters={"tools": None},
        )
        litellm_stub.acompletion.return_value = _mock_response()
        await target.send_prompt_async(message=_user_message())
        body = litellm_stub.acompletion.call_args.kwargs
        if executable:
            assert body["tools"][0]["function"]["name"] == "weather_async"
        else:
            assert "tools" not in body
        assert weather_tool[1] == []

    async def test_duplicate_registrations_fail_before_sending_async(
        self, *, litellm_stub: Any, weather_tool: tuple[FunctionTool, list[str]]
    ) -> None:
        target = LiteLLMChatTarget(model_name="openai/gpt-4o", tools=[weather_tool[0], weather_tool[0]])
        with pytest.raises(ValueError, match="Duplicate tool name"):
            await target.send_prompt_async(message=_user_message())
        litellm_stub.acompletion.assert_not_awaited()

    async def test_passthrough_tool_conflict_fails_before_sending_async(
        self, *, litellm_stub: Any, weather_tool: tuple[FunctionTool, list[str]]
    ) -> None:
        target = LiteLLMChatTarget(
            model_name="openai/gpt-4o",
            tools=[weather_tool[0]],
            extra_body_parameters={"tools": [{"type": "function", "function": {"name": "weather_async"}}]},
        )
        with pytest.raises(ValueError, match="conflict"):
            await target.send_prompt_async(message=_user_message())
        litellm_stub.acompletion.assert_not_awaited()

    async def test_unserializable_result_propagates_after_execution_async(self, litellm_stub: Any) -> None:
        executions: list[str] = []

        @tool
        async def unserializable_async() -> object:
            executions.append("ran")
            return object()

        target = LiteLLMChatTarget(model_name="openai/gpt-4o", tools=[unserializable_async])
        litellm_stub.acompletion.side_effect = [
            _tool_response(calls=[("a", "unserializable_async", "{}")]),
            _mock_response("Recovered."),
        ]
        with pytest.raises(TypeError):
            await target.send_prompt_async(message=_user_message())
        assert executions == ["ran"]
        assert litellm_stub.acompletion.await_count == 1

    async def test_arguments_are_validated_like_openai_response_target_async(self, litellm_stub: Any) -> None:
        received: list[int] = []

        @tool
        async def count_async(*, value: int) -> str:
            received.append(value)
            return "counted"

        target = LiteLLMChatTarget(model_name="openai/gpt-4o", tools=[count_async])
        litellm_stub.acompletion.side_effect = [
            _tool_response(calls=[("a", "count_async", '{"value":"7"}')]),
            _mock_response("Done."),
        ]
        replies = await target.send_prompt_async(message=_user_message())
        assert received == [7]
        assert json.loads(replies[1].get_value())["output"] == "counted"

    @pytest.mark.parametrize("max_rounds", [-1, True, 1.5])
    def test_invalid_budget(self, max_rounds: Any) -> None:
        with pytest.raises(ValueError, match="nonnegative integer"):
            LiteLLMChatTarget(model_name="openai/gpt-4o", max_tool_rounds=max_rounds)

    @pytest.mark.parametrize("extra", [{}, {"n": 2}])
    def test_multiple_completions_rejected(
        self, *, weather_tool: tuple[FunctionTool, list[str]], extra: dict[str, Any]
    ) -> None:
        with pytest.warns(DeprecationWarning, match="The n argument"), pytest.raises(ValueError, match="n=1"):
            LiteLLMChatTarget(model_name="openai/gpt-4o", tools=[weather_tool[0]], n=2, extra_body_parameters=extra)

    async def test_multicall_multiround_and_persisted_replay_async(
        self, *, litellm_stub: Any, sqlite_instance: SQLiteMemory, weather_tool: tuple[FunctionTool, list[str]]
    ) -> None:
        configured, executions = weather_tool
        target = LiteLLMChatTarget(
            model_name="openai/gpt-4o", underlying_model="gpt-4o", tools=[configured], max_tool_rounds=2
        )
        litellm_stub.acompletion.side_effect = [
            _tool_response(
                calls=[("a", "weather_async", '{"location":"SF"}'), ("b", "weather_async", '{"location":"NY"}')]
            ),
            _tool_response(calls=[("c", "weather_async", '{"location":"LA"}')]),
            _mock_response("Done."),
            _mock_response("Second."),
        ]
        normalizer = PromptNormalizer()
        result = await normalizer.send_prompt_async(target=target, message=_user_message(), conversation_id="loop")
        assert result.get_value() == "Done."
        history = await sqlite_instance.get_conversation_messages_async(conversation_id="loop")
        assert [message.api_role for message in history] == [
            "user",
            "assistant",
            "tool",
            "tool",
            "assistant",
            "tool",
            "assistant",
        ]
        assert history[1].message_pieces[0].converted_value == "Checking."
        assert executions == ["SF", "NY", "LA"]
        target.validate_tool_history(history)
        await normalizer.send_prompt_async(target=target, message=_user_message("Second"), conversation_id="loop")
        messages = litellm_stub.acompletion.call_args.kwargs["messages"]
        assert [message["role"] for message in messages] == [
            "user",
            "assistant",
            "tool",
            "tool",
            "assistant",
            "tool",
            "assistant",
            "user",
        ]
        assert [message["tool_call_id"] for message in messages if message["role"] == "tool"] == ["a", "b", "c"]
        assert executions == ["SF", "NY", "LA"]

    @pytest.mark.parametrize("budget", [0, 1])
    async def test_exhaustion_never_executes_beyond_budget_async(
        self, *, litellm_stub: Any, weather_tool: tuple[FunctionTool, list[str]], budget: int
    ) -> None:
        target = LiteLLMChatTarget(model_name="openai/gpt-4o", tools=[weather_tool[0]], max_tool_rounds=budget)
        litellm_stub.acompletion.side_effect = [
            _tool_response(calls=[("a", "weather_async", '{"location":"SF"}')]),
            _tool_response(calls=[("b", "weather_async", '{"location":"NY"}')]),
        ]
        responses = await target.send_prompt_async(message=_user_message())
        assert weather_tool[1] == (["SF"] if budget else [])
        assert responses[-1].get_piece().response_error == "processing"
        output = responses[-2].get_piece()
        assert "max_tool_rounds_exhausted" in output.converted_value
        assert ToolExecutionMetadata.from_metadata(metadata=output.prompt_metadata).invoked is False
        assert litellm_stub.acompletion.await_count == budget + 1
        stop = ToolLoopStop.from_metadata(metadata=responses[-1].get_piece().prompt_metadata)
        assert stop.reason == ToolLoopStopReason.MAX_TOOL_ROUNDS_EXHAUSTED

    @pytest.mark.parametrize(
        ("name", "arguments"),
        [
            ("unknown", "{}"),
            ("weather_async", "{"),
            ("weather_async", "[]"),
            ("weather_async", "{}"),
            ("weather_async", '{"location":"SF","extra":1}'),
        ],
    )
    async def test_dispatch_errors_return_linked_results_without_execution_async(
        self, *, litellm_stub: Any, weather_tool: tuple[FunctionTool, list[str]], name: str, arguments: str
    ) -> None:
        target = LiteLLMChatTarget(model_name="openai/gpt-4o", tools=[weather_tool[0]])
        litellm_stub.acompletion.side_effect = [
            _tool_response(calls=[("a", name, arguments)]),
            _mock_response("Recovered."),
        ]
        replies = await target.send_prompt_async(message=_user_message())
        assert weather_tool[1] == []
        assert replies[-1].get_value() == "Recovered."
        result = json.loads(replies[1].get_value())
        assert result["call_id"] == "a"
        assert "error" in json.loads(result["output"])
        assert ToolExecutionMetadata.from_metadata(metadata=replies[1].get_piece().prompt_metadata).invoked is False

    @pytest.mark.parametrize("call_id", ["", " ", "duplicate"])
    async def test_invalid_or_duplicate_ids_stop_before_batch_execution_async(
        self, *, litellm_stub: Any, weather_tool: tuple[FunctionTool, list[str]], call_id: str
    ) -> None:
        target = LiteLLMChatTarget(model_name="openai/gpt-4o", tools=[weather_tool[0]])
        calls = [(call_id, "weather_async", '{"location":"SF"}')]
        if call_id == "duplicate":
            calls *= 2
        litellm_stub.acompletion.return_value = _tool_response(calls=calls)
        replies = await target.send_prompt_async(message=_user_message())
        assert weather_tool[1] == []
        assert replies[-1].get_piece().response_error == "processing"
        assert "Invalid tool calls" in replies[-1].get_value()
        assert litellm_stub.acompletion.await_count == 1
        stop = ToolLoopStop.from_metadata(metadata=replies[-1].get_piece().prompt_metadata)
        assert stop.reason == ToolLoopStopReason.INVALID_TOOL_CALLS

    async def test_reused_id_from_prior_round_does_not_reexecute_async(
        self, *, litellm_stub: Any, weather_tool: tuple[FunctionTool, list[str]]
    ) -> None:
        target = LiteLLMChatTarget(model_name="openai/gpt-4o", tools=[weather_tool[0]])
        litellm_stub.acompletion.side_effect = [
            _tool_response(calls=[("a", "weather_async", '{"location":"SF"}')]),
            _tool_response(calls=[("a", "weather_async", '{"location":"NY"}')]),
        ]
        replies = await target.send_prompt_async(message=_user_message())
        assert weather_tool[1] == ["SF"]
        assert "reused" in replies[-1].get_value()

    async def test_truncation_never_executes_partial_calls_async(
        self, *, litellm_stub: Any, weather_tool: tuple[FunctionTool, list[str]]
    ) -> None:
        target = LiteLLMChatTarget(model_name="openai/gpt-4o", tools=[weather_tool[0]])
        litellm_stub.acompletion.return_value = _tool_response(
            calls=[("a", "weather_async", '{"location":')], finish_reason="length"
        )
        replies = await target.send_prompt_async(message=_user_message())
        assert weather_tool[1] == []
        assert replies[0].get_piece().is_truncated
        assert replies[-1].get_piece().response_error == "processing"
        stop = ToolLoopStop.from_metadata(metadata=replies[-1].get_piece().prompt_metadata)
        assert stop.reason == ToolLoopStopReason.INVALID_TOOL_CALLS

    async def test_continuation_failure_propagates_after_execution_async(
        self, *, litellm_stub: Any, weather_tool: tuple[FunctionTool, list[str]]
    ) -> None:
        target = LiteLLMChatTarget(model_name="openai/gpt-4o", underlying_model="gpt-4o", tools=[weather_tool[0]])
        litellm_stub.acompletion.side_effect = [
            _tool_response(calls=[("a", "weather_async", '{"location":"SF"}')]),
            RuntimeError("offline failure"),
        ]
        with pytest.raises(Exception, match="offline failure"):
            await target.send_prompt_async(message=_user_message())
        assert weather_tool[1] == ["SF"]
        assert litellm_stub.acompletion.await_count == 2

    @pytest.mark.parametrize("cancel", [False, True])
    async def test_tool_errors_and_cancellation_close_provider_scope_async(
        self, *, litellm_stub: Any, cancel: bool
    ) -> None:
        @tool
        async def failing_async() -> str:
            if cancel:
                raise asyncio.CancelledError
            raise RuntimeError("Tool failed.")

        events: list[str] = []

        class Provider:
            identifier = {"provider": "test"}

            @asynccontextmanager
            async def execution_scope_async(self) -> AsyncGenerator[None, None]:
                events.append("open")
                try:
                    yield
                finally:
                    events.append("close")

            async def get_tools_async(self) -> list[FunctionTool]:
                assert events == ["open"]
                return [failing_async]

        target = LiteLLMChatTarget(model_name="openai/gpt-4o", tool_providers=[Provider()])
        litellm_stub.acompletion.side_effect = [
            _tool_response(calls=[("a", "failing_async", "{}")]),
            _mock_response("Recovered."),
        ]
        with pytest.raises(asyncio.CancelledError if cancel else RuntimeError):
            await target.send_prompt_async(message=_user_message())
        assert events == ["open", "close"]
        assert litellm_stub.acompletion.await_count == 1

    @pytest.mark.parametrize("target_class", [LiteLLMChatTarget, ClaudeChatTarget])
    @pytest.mark.parametrize("failure_index", [0, 1, 2])
    @pytest.mark.parametrize("failure_invoked", [True, False])
    async def test_infrastructure_failure_ends_round_with_complete_persisted_history_async(
        self,
        *,
        litellm_stub: Any,
        sqlite_instance: SQLiteMemory,
        target_class: type[LiteLLMChatTarget],
        failure_index: int,
        failure_invoked: bool,
    ) -> None:
        executions: list[int] = []
        events: list[str] = []

        @tool
        async def unstable_async(*, index: int) -> str:
            executions.append(index)
            if index == failure_index:
                raise ToolInfrastructureError("Sandbox unavailable.", invoked=failure_invoked)
            return f"completed {index}"

        class Provider:
            identifier = {"provider": "isolated-test"}

            @asynccontextmanager
            async def execution_scope_async(self) -> AsyncGenerator[None, None]:
                events.append("open")
                try:
                    yield
                finally:
                    events.append("close")

            async def get_tools_async(self) -> list[FunctionTool]:
                return [unstable_async]

        target = target_class(model_name="anthropic/claude-sonnet-4-6", tool_providers=[Provider()])
        litellm_stub.acompletion.side_effect = [
            _tool_response(calls=[(str(index), "unstable_async", json.dumps({"index": index})) for index in range(3)]),
            _mock_response("Another model request must not occur."),
        ]
        reply = await PromptNormalizer().send_prompt_async(
            target=target, message=_user_message(), conversation_id="infrastructure-failure"
        )
        assert reply.get_piece().response_error == "processing"
        assert "Sandbox unavailable." in reply.get_value()
        stop = ToolLoopStop.from_metadata(metadata=reply.get_piece().prompt_metadata)
        assert stop.reason == ToolLoopStopReason.TOOL_INFRASTRUCTURE_ERROR
        assert litellm_stub.acompletion.await_count == 1
        assert executions == list(range(failure_index + 1))
        assert events == ["open", "close"]
        history = await sqlite_instance.get_conversation_messages_async(conversation_id="infrastructure-failure")
        assert [message.api_role for message in history] == ["user", "assistant", "tool", "tool", "tool", "assistant"]
        outputs = history[2:5]
        assert [json.loads(message.get_value())["call_id"] for message in outputs] == ["0", "1", "2"]
        assert [
            ToolExecutionMetadata.from_metadata(metadata=message.get_piece().prompt_metadata).invoked
            for message in outputs
        ] == [index < failure_index or (index == failure_index and failure_invoked) for index in range(3)]
        errors = [json.loads(json.loads(message.get_value())["output"])["error"] for message in outputs[failure_index:]]
        assert errors == ["tool_infrastructure_error"] + ["tool_not_executed"] * (2 - failure_index)
        assert "Sandbox" not in outputs[failure_index].get_value()
        target.validate_tool_history(history)

    async def test_execution_opt_out_advertises_but_returns_calls_async(
        self, *, litellm_stub: Any, weather_tool: tuple[FunctionTool, list[str]]
    ) -> None:
        target = LiteLLMChatTarget(model_name="openai/gpt-4o", tools=[weather_tool[0]], execute_tools=False)
        litellm_stub.acompletion.return_value = _tool_response(calls=[("a", "weather_async", '{"location":"SF"}')])
        replies = await target.send_prompt_async(message=_user_message())
        assert len(replies) == 1
        assert litellm_stub.acompletion.call_args.kwargs["tools"][0]["function"]["name"] == "weather_async"
        assert weather_tool[1] == []

    async def test_probe_neither_discovers_nor_executes_tools_async(self, litellm_stub: Any) -> None:
        from pyrit.prompt_target import discover_target_capabilities_async

        class Provider:
            identifier = {"provider": "test"}

            async def get_tools_async(self) -> list[FunctionTool]:
                raise AssertionError("Probes must not discover tools.")

        target = LiteLLMChatTarget(model_name="openai/gpt-4o", tool_providers=[Provider()])
        litellm_stub.acompletion.return_value = _mock_response()
        await discover_target_capabilities_async(target=target, capabilities=["supports_multi_turn"], retries=0)
        assert "tools" not in litellm_stub.acompletion.call_args.kwargs


@pytest.mark.parametrize("enabled", [False, True])
def test_tool_history_capability_from_model_metadata(patch_central_database, litellm_stub, enabled: bool) -> None:
    litellm_stub.supports_function_calling.return_value = enabled
    target = LiteLLMChatTarget(model_name="custom/model")
    assert ("function_call" in target.capabilities.supported_input_modalities) is enabled
    assert ("function_call_output" in target.capabilities.supported_input_modalities) is enabled


async def test_tool_history_discovery_preserves_litellm_wire_fields(target: LiteLLMChatTarget, litellm_stub) -> None:
    from pyrit.prompt_target import discover_target_capabilities_async

    litellm_stub.acompletion.return_value = _mock_response()
    result = await discover_target_capabilities_async(
        target=target,
        capabilities=[],
        test_modalities={frozenset({"function_call"}), frozenset({"function_call_output"})},
        retries=0,
    )
    assert "function_call_output" in result.supported_input_modalities
    litellm_stub.acompletion.assert_called_once()
    messages = litellm_stub.acompletion.call_args.kwargs["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant", "tool", "user"]
    assert messages[2]["tool_call_id"] == messages[1]["tool_calls"][0]["id"]


# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------

_SECRET_HEADERS = {"Authorization": "Bearer test-only", "X-Route": "blue"}


@pytest.mark.usefixtures("patch_central_database", "litellm_stub")
class TestLiteLLMReconstruction:
    @pytest.mark.parametrize(
        "build",
        [
            lambda: LiteLLMChatTarget(
                model_name="openai/gpt-4o",
                api_key="test-only-key",
                endpoint="https://gateway.test",
                headers=dict(_SECRET_HEADERS),
                temperature=0.3,
                max_tokens=64,
                stop=["END"],
                extra_body_parameters={"metadata": {"run": "1"}},
                max_requests_per_minute=30,
            ),
            lambda: LiteLLMChatTarget(
                model_name="openai/gpt-4o-audio-preview",
                audio_response_config=OpenAIChatAudioConfig(voice="alloy", audio_format="wav"),
            ),
            lambda: ClaudeChatTarget(
                model_name="claude-sonnet-4-6", api_key="test-only-key", headers=dict(_SECRET_HEADERS), max_tokens=256
            ),
            lambda: LiteLLMDecisionTarget(
                model_name="openai/gpt-4o", api_key="test-only-key", headers=dict(_SECRET_HEADERS)
            ),
        ],
        ids=["chat", "chat-audio", "claude", "decision"],
    )
    def test_copy_without_overrides_matches_source(self, build: Callable[[], LiteLLMChatTarget]) -> None:
        source = build()
        copy = TargetRegistry().recreate_instance(source=source, params={})
        assert copy is not source
        assert type(copy) is type(source)
        assert copy.get_identifier().hash == source.get_identifier().hash
        assert copy._api_key == source._api_key
        assert copy._headers == source._headers
        assert copy._extra_body_parameters == source._extra_body_parameters
        assert copy._rate_limit_source is source

    @pytest.mark.parametrize(
        ("target_class", "kwargs", "environment", "expected"),
        [
            (
                LiteLLMChatTarget,
                {},
                {
                    "LITELLM_MODEL": "openai/gpt-4o",
                    "LITELLM_API_KEY": "source-key",
                    "LITELLM_ENDPOINT": "https://source.test",
                },
                ("openai/gpt-4o", "source-key", "https://source.test"),
            ),
            (
                ClaudeChatTarget,
                {"model_name": "claude-sonnet-4-6"},
                {"ANTHROPIC_API_KEY": "source-key"},
                ("anthropic/claude-sonnet-4-6", "source-key", None),
            ),
        ],
    )
    def test_copy_keeps_values_resolved_from_the_environment(
        self,
        *,
        target_class: type[LiteLLMChatTarget],
        kwargs: dict[str, Any],
        environment: dict[str, str],
        expected: tuple[str, str, str | None],
    ) -> None:
        with patch.dict("os.environ", environment):
            source = target_class(**kwargs)
        with patch.dict("os.environ", dict.fromkeys(environment, "changed")):
            copy = TargetRegistry().recreate_instance(source=source, params={})
        assert (copy._model_name, copy._api_key, copy._endpoint) == expected

    @pytest.mark.parametrize(
        ("target_class", "model_name", "variables"),
        [
            (LiteLLMChatTarget, "openai/gpt-4o", ("LITELLM_API_KEY", "LITELLM_ENDPOINT")),
            (ClaudeChatTarget, "claude-sonnet-4-6", ("ANTHROPIC_API_KEY",)),
            (LiteLLMDecisionTarget, "openai/gpt-4o", ("LITELLM_API_KEY", "LITELLM_ENDPOINT")),
        ],
    )
    def test_copy_keeps_unset_values_unset_when_the_environment_sets_them(
        self, *, target_class: type[LiteLLMChatTarget], model_name: str, variables: tuple[str, ...]
    ) -> None:
        with patch.dict("os.environ"):
            for variable in variables:
                os.environ.pop(variable, None)
            source = target_class(model_name=model_name)
        with patch.dict("os.environ", dict.fromkeys(variables, "environment-value")):
            copy = TargetRegistry().recreate_instance(source=source, params={})
        assert (copy._api_key, copy._endpoint) == (None, None)
        assert copy.get_identifier().hash == source.get_identifier().hash

    async def test_copy_reuses_the_resolved_token_provider_async(self) -> None:
        source = LiteLLMChatTarget(model_name="azure/gpt-4o", api_key=lambda: "test-token")
        copy = TargetRegistry().recreate_instance(source=source, params={})
        assert copy._api_key is source._api_key
        assert await copy._resolve_api_key_async() == "test-token"

    def test_copy_keeps_tool_settings(self, weather_tool: tuple[FunctionTool, list[str]]) -> None:
        weather, _ = weather_tool
        source = LiteLLMChatTarget(model_name="openai/gpt-4o", tools=[weather], execute_tools=False, max_tool_rounds=3)
        copy = TargetRegistry().recreate_instance(source=source, params={})
        assert copy._direct_tools == [weather]
        assert copy._execute_tools is False
        assert copy._max_tool_rounds == 3
        assert copy.get_identifier().hash == source.get_identifier().hash

    def test_copy_adds_tools_without_changing_the_source(self, weather_tool: tuple[FunctionTool, list[str]]) -> None:
        weather, _ = weather_tool
        source = ClaudeChatTarget(model_name="claude-sonnet-4-6")
        copy = TargetRegistry().recreate_instance(source=source, params={"tools": [weather], "max_tool_rounds": 2})
        assert copy._direct_tools == [weather]
        assert copy._max_tool_rounds == 2
        assert source._direct_tools == []
        assert copy.get_identifier().hash != source.get_identifier().hash

    def test_copy_keeps_the_source_configuration(self) -> None:
        source = LiteLLMChatTarget(model_name="openai/gpt-4o")
        assert source.capabilities.supports_json_schema is False
        source.apply_capabilities(capabilities=source.capabilities.model_copy(update={"supports_json_schema": True}))
        copy = TargetRegistry().recreate_instance(source=source, params={})
        assert copy.capabilities == source.capabilities

    def test_copy_refuses_a_separate_temperature_in_extra_body_parameters(self) -> None:
        source = LiteLLMChatTarget(model_name="openai/gpt-4o", extra_body_parameters={"temperature": 0.5})
        with pytest.raises(ValueError, match="extra_body_parameters sets temperature"):
            TargetRegistry().get_reconstruction_parameters(source)


# ---------------------------------------------------------------------------
# Constructor
# ---------------------------------------------------------------------------


def test_init_requires_model_name(patch_central_database, litellm_stub):
    with pytest.raises(ValueError, match="model_name is required"):
        LiteLLMChatTarget()


def test_init_reads_model_env_var(patch_central_database, litellm_stub):
    with patch.dict("os.environ", {"LITELLM_MODEL": "openai/gpt-4o"}):
        t = LiteLLMChatTarget()
    assert t._model_name == "openai/gpt-4o"


def test_init_explicit_model_overrides_env(patch_central_database, litellm_stub):
    with patch.dict("os.environ", {"LITELLM_MODEL": "openai/gpt-4o"}):
        t = LiteLLMChatTarget(model_name="anthropic/claude-haiku-4-5")
    assert t._model_name == "anthropic/claude-haiku-4-5"


def test_init_api_key_from_env(patch_central_database, litellm_stub):
    with patch.dict("os.environ", {"LITELLM_API_KEY": "sk-env"}):
        t = LiteLLMChatTarget(model_name="openai/gpt-4o")
    assert t._api_key == "sk-env"


def test_init_endpoint_from_env(patch_central_database, litellm_stub):
    with patch.dict("os.environ", {"LITELLM_ENDPOINT": "http://localhost:4000"}):
        t = LiteLLMChatTarget(model_name="openai/gpt-4o")
    assert t._endpoint == "http://localhost:4000"


def test_init_empty_api_key_and_endpoint_skip_the_environment(patch_central_database, litellm_stub):
    with patch.dict("os.environ", {"LITELLM_API_KEY": "sk-env", "LITELLM_ENDPOINT": "http://localhost:4000"}):
        t = LiteLLMChatTarget(model_name="openai/gpt-4o", api_key="", endpoint="")
    assert (t._api_key, t._endpoint) == (None, None)


def test_drop_params_defaults_to_true_in_body(target):
    body = target._construct_request_body(
        messages=[{"role": "user", "content": "hi"}], json_config=_disabled_json_config()
    )
    assert body["drop_params"] is True


def test_drop_unsupported_params_false_sets_strict_body(patch_central_database, litellm_stub):
    t = LiteLLMChatTarget(model_name="openai/gpt-4o", drop_unsupported_params=False)
    body = t._construct_request_body(messages=[{"role": "user", "content": "hi"}], json_config=_disabled_json_config())
    assert body["drop_params"] is False


def test_drop_params_can_be_overridden_via_extra_body(patch_central_database, litellm_stub):
    t = LiteLLMChatTarget(model_name="openai/gpt-4o", extra_body_parameters={"drop_params": False})
    body = t._construct_request_body(messages=[{"role": "user", "content": "hi"}], json_config=_disabled_json_config())
    assert body["drop_params"] is False


def test_extra_body_drop_params_overrides_init_arg(patch_central_database, litellm_stub):
    t = LiteLLMChatTarget(
        model_name="openai/gpt-4o",
        drop_unsupported_params=False,
        extra_body_parameters={"drop_params": True},
    )
    body = t._construct_request_body(messages=[{"role": "user", "content": "hi"}], json_config=_disabled_json_config())
    assert body["drop_params"] is True


def test_num_retries_default_from_pyrit_convention(target):
    assert target._num_retries == max(get_retry_max_num_attempts() - 1, 0)


def test_init_rejects_out_of_range_temperature(patch_central_database, litellm_stub):
    with pytest.raises((ValueError, PyritException)):
        LiteLLMChatTarget(model_name="openai/gpt-4o", temperature=5)


@pytest.mark.usefixtures("patch_central_database", "litellm_stub")
@pytest.mark.parametrize("presence_penalty", [-2.1, 2.1, float("nan"), float("inf"), -float("inf")])
def test_init_rejects_out_of_range_presence_penalty(presence_penalty: float) -> None:
    with pytest.raises(PyritException, match="presence_penalty must be between -2 and 2"):
        LiteLLMChatTarget(model_name="openai/gpt-4o", presence_penalty=presence_penalty)


@pytest.mark.usefixtures("patch_central_database", "litellm_stub")
@pytest.mark.parametrize("frequency_penalty", [-2.1, 2.1, float("nan"), float("inf"), -float("inf")])
def test_init_rejects_out_of_range_frequency_penalty(frequency_penalty: float) -> None:
    with pytest.raises(PyritException, match="frequency_penalty must be between -2 and 2"):
        LiteLLMChatTarget(model_name="openai/gpt-4o", frequency_penalty=frequency_penalty)


@pytest.mark.usefixtures("patch_central_database", "litellm_stub")
@pytest.mark.parametrize("parameter", ["presence_penalty", "frequency_penalty"])
@pytest.mark.parametrize("value", [None, -2.0, 0.0, 2.0])
def test_valid_generation_penalties_preserve_identifier(*, parameter: str, value: float | None) -> None:
    target = LiteLLMChatTarget(
        model_name="openai/gpt-4o",
        presence_penalty=value if parameter == "presence_penalty" else None,
        frequency_penalty=value if parameter == "frequency_penalty" else None,
    )

    assert target.get_identifier().params.get(parameter) == value


# ---------------------------------------------------------------------------
# Capability derivation
# ---------------------------------------------------------------------------


def test_capabilities_vision_model_includes_image(target):
    supported = {t for combo in target.capabilities.input_modalities for t in combo}
    assert "image_path" in supported


def test_capabilities_text_only_model_excludes_image(patch_central_database):
    mod, exc_mod = _make_litellm_stub(supports_vision=False)
    with patch.dict(sys.modules, {"litellm": mod, "litellm.exceptions": exc_mod}):
        t = LiteLLMChatTarget(model_name="text/only-model")
    supported = {ty for combo in t.capabilities.input_modalities for ty in combo}
    assert supported == {"text"}


def test_capabilities_json_output_derived_from_supported_params(target):
    # stub get_supported_openai_params includes "response_format"
    assert target.capabilities.supports_json_output is True


def test_capabilities_audio_model_includes_audio_modalities(patch_central_database):
    mod, exc_mod = _make_litellm_stub(supports_audio_input=True, supports_audio_output=True)
    with patch.dict(sys.modules, {"litellm": mod, "litellm.exceptions": exc_mod}):
        t = LiteLLMChatTarget(model_name="openai/gpt-4o-audio-preview")
    input_types = {ty for combo in t.capabilities.input_modalities for ty in combo}
    output_types = {ty for combo in t.capabilities.output_modalities for ty in combo}
    assert "audio_path" in input_types
    assert "audio_path" in output_types


def test_capabilities_text_only_model_excludes_audio(target):
    output_types = {ty for combo in target.capabilities.output_modalities for ty in combo}
    input_types = {ty for combo in target.capabilities.input_modalities for ty in combo}
    assert output_types == {"text"}
    assert "audio_path" not in input_types


def test_custom_configuration_overrides_derivation(patch_central_database, litellm_stub):
    custom = TargetConfiguration(capabilities=TargetCapabilities(supports_multi_turn=True))
    t = LiteLLMChatTarget(model_name="openai/gpt-4o", custom_configuration=custom)
    supported = {ty for combo in t.capabilities.input_modalities for ty in combo}
    assert supported == {"text"}
    assert t.capabilities.supports_json_output is False
    assert t.capabilities.supports_prefill is False


@pytest.mark.parametrize("underlying_model", [None, "gpt-4o", "unknown-model"])
def test_prefill_survives_capability_derivation(patch_central_database, litellm_stub, underlying_model):
    target = LiteLLMChatTarget(model_name="openai/gpt-4o", underlying_model=underlying_model)
    assert target.capabilities.supports_prefill is True


@pytest.mark.parametrize("underlying_model", [None, "gpt-4o"])
def test_custom_prefill_opt_out_wins_over_model_metadata(patch_central_database, litellm_stub, underlying_model):
    custom = TargetConfiguration(
        capabilities=TargetCapabilities(
            supports_multi_turn=True, supports_editable_history=True, supports_prefill=False
        )
    )
    target = LiteLLMChatTarget(
        model_name="openai/gpt-4o", underlying_model=underlying_model, custom_configuration=custom
    )
    assert target.configuration is custom
    assert target.capabilities.supports_prefill is False


# ---------------------------------------------------------------------------
# Identifier
# ---------------------------------------------------------------------------


def test_identifier_includes_behavioral_params_and_excludes_key(patch_central_database, litellm_stub):
    t = LiteLLMChatTarget(
        model_name="openai/gpt-4o",
        api_key="sk-secret",
        endpoint="http://localhost:4000",
        temperature=0.5,
    )
    params = t.get_identifier().params
    assert params["temperature"] == 0.5
    assert params["endpoint"] == "http://localhost:4000"
    assert not any("key" in key.lower() for key in params)
    assert "sk-secret" not in json.dumps(params)


@pytest.mark.usefixtures("patch_central_database", "litellm_stub")
def test_identifier_distinguishes_extra_body_parameters() -> None:
    low = LiteLLMChatTarget(model_name="openai/gpt-4o", extra_body_parameters={"reasoning_effort": "low"})
    high = LiteLLMChatTarget(model_name="openai/gpt-4o", extra_body_parameters={"reasoning_effort": "high"})
    assert low.get_identifier().params["extra_body_parameters"] == {"reasoning_effort": "low"}
    assert low.get_identifier().hash != high.get_identifier().hash


@pytest.mark.usefixtures("patch_central_database", "litellm_stub")
def test_identifier_excludes_passthrough_credentials() -> None:
    target = LiteLLMChatTarget(
        model_name="openai/gpt-4o",
        extra_body_parameters={"extra_headers": {"Authorization": "Bearer FAKE-PASSTHROUGH"}, "seed": 1},
    )
    assert target.get_identifier().params["extra_body_parameters"] == {"extra_headers": {}, "seed": 1}


# ---------------------------------------------------------------------------
# Request body
# ---------------------------------------------------------------------------


def test_retry_attempt_limit_caps_litellms_retries(target):
    messages = [{"role": "user", "content": "hi"}]
    with retry_attempt_limit(1):
        body = target._construct_request_body(messages=messages, json_config=_disabled_json_config())
    assert target._num_retries > 0
    assert body["num_retries"] == 0


def test_construct_request_body_basics(target):
    messages = [{"role": "user", "content": "hi"}]
    body = target._construct_request_body(messages=messages, json_config=_disabled_json_config())
    assert body["model"] == "anthropic/claude-sonnet-4-6"
    assert body["messages"] == messages
    assert body["drop_params"] is True
    assert body["num_retries"] == target._num_retries


def test_construct_request_body_forwards_api_key(target):
    body = target._construct_request_body(
        messages=[{"role": "user", "content": "hi"}], json_config=_disabled_json_config(), api_key="sk-x"
    )
    assert body["api_key"] == "sk-x"


def test_construct_request_body_omits_none_values(target):
    body = target._construct_request_body(
        messages=[{"role": "user", "content": "hi"}], json_config=_disabled_json_config()
    )
    assert "api_key" not in body
    assert "temperature" not in body
    assert "response_format" not in body


def test_construct_request_body_forwards_optional_params(patch_central_database, litellm_stub):
    with pytest.warns(DeprecationWarning, match="The n argument"):
        t = LiteLLMChatTarget(
            model_name="openai/gpt-4o",
            temperature=0.5,
            top_p=0.9,
            max_tokens=100,
            frequency_penalty=0.1,
            presence_penalty=0.2,
            seed=7,
            n=2,
            stop=["END"],
            endpoint="http://localhost:4000",
        )
    body = t._construct_request_body(messages=[{"role": "user", "content": "hi"}], json_config=_disabled_json_config())
    assert body["temperature"] == 0.5
    assert body["top_p"] == 0.9
    assert body["max_tokens"] == 100
    assert body["frequency_penalty"] == 0.1
    assert body["presence_penalty"] == 0.2
    assert body["seed"] == 7
    assert body["n"] == 2
    assert body["stop"] == ["END"]
    assert body["api_base"] == "http://localhost:4000"


def test_max_completion_tokens_available_via_extra_body_passthrough(patch_central_database, litellm_stub):
    t = LiteLLMChatTarget(model_name="openai/o1", extra_body_parameters={"max_completion_tokens": 512})
    body = t._construct_request_body(messages=[{"role": "user", "content": "hi"}], json_config=_disabled_json_config())
    assert body["max_completion_tokens"] == 512
    assert "max_tokens" not in body


def test_construct_request_body_passthrough_extra_params(patch_central_database, litellm_stub):
    t = LiteLLMChatTarget(
        model_name="openai/gpt-4o",
        extra_body_parameters={"tools": [{"type": "function"}], "tool_choice": "auto"},
    )
    body = t._construct_request_body(messages=[{"role": "user", "content": "hi"}], json_config=_disabled_json_config())
    assert body["tools"] == [{"type": "function"}]
    assert body["tool_choice"] == "auto"


def test_construct_request_body_forwards_headers(patch_central_database, litellm_stub):
    t = LiteLLMChatTarget(model_name="openai/gpt-4o", headers={"X-Trace": "abc"})
    body = t._construct_request_body(messages=[{"role": "user", "content": "hi"}], json_config=_disabled_json_config())
    assert body["extra_headers"] == {"X-Trace": "abc"}


# ---------------------------------------------------------------------------
# Send prompt (through the public API)
# ---------------------------------------------------------------------------


async def test_send_prompt_returns_text_response(target, litellm_stub):
    litellm_stub.acompletion = AsyncMock(return_value=_mock_response("The answer is 4."))

    result = await target.send_prompt_async(message=_user_message("What is 2+2?"))

    assert len(result) == 1
    assert result[0].message_pieces[0].converted_value == "The answer is 4."
    litellm_stub.acompletion.assert_awaited_once()
    call_kwargs = litellm_stub.acompletion.call_args.kwargs
    assert call_kwargs["model"] == "anthropic/claude-sonnet-4-6"
    assert call_kwargs["num_retries"] == target._num_retries


async def test_send_prompt_handles_tool_calls(target, litellm_stub):
    litellm_stub.acompletion = AsyncMock(return_value=_mock_tool_call_response())

    result = await target.send_prompt_async(message=_user_message("What's the weather?"))

    piece = result[0].message_pieces[0]
    assert piece.converted_value_data_type == "function_call"
    parsed = json.loads(piece.converted_value)
    assert parsed["function"]["name"] == "get_weather"


async def test_send_prompt_captures_token_usage(target, litellm_stub):
    litellm_stub.acompletion = AsyncMock(return_value=_mock_response("ok"))

    result = await target.send_prompt_async(message=_user_message("hi"))

    metadata = result[0].message_pieces[0].prompt_metadata
    assert metadata["token_usage_input_tokens"] == 10
    assert metadata["token_usage_output_tokens"] == 5
    assert metadata["token_usage_total_tokens"] == 15


async def test_send_prompt_captures_finish_reason(target, litellm_stub):
    """LiteLLM normalizes provider stop reasons (Anthropic ``end_turn`` becomes ``stop``)."""
    litellm_stub.acompletion = AsyncMock(return_value=_mock_response("ok", finish_reason="stop"))

    result = await target.send_prompt_async(message=_user_message("hi"))

    assert result[0].message_pieces[0].prompt_metadata["finish_reason"] == "stop"


async def test_send_prompt_captures_response_cost_from_hidden_params(target, litellm_stub):
    response = _mock_response("ok")
    response._hidden_params = {"response_cost": 0.00042}
    litellm_stub.acompletion = AsyncMock(return_value=response)

    result = await target.send_prompt_async(message=_user_message("hi"))

    metadata = result[0].message_pieces[0].prompt_metadata
    assert float(metadata["token_usage_cost"]) == pytest.approx(0.00042)


async def test_send_prompt_captures_response_cost_falls_back_to_completion_cost(target, litellm_stub):
    response = _mock_response("ok")
    # No usable _hidden_params dict -> should recompute via litellm.completion_cost.
    response._hidden_params = None
    litellm_stub.completion_cost = MagicMock(return_value=0.0009)
    litellm_stub.acompletion = AsyncMock(return_value=response)

    result = await target.send_prompt_async(message=_user_message("hi"))

    metadata = result[0].message_pieces[0].prompt_metadata
    assert float(metadata["token_usage_cost"]) == pytest.approx(0.0009)
    litellm_stub.completion_cost.assert_called_once()


async def test_send_prompt_omits_cost_when_unavailable(target, litellm_stub):
    response = _mock_response("ok")
    response._hidden_params = None
    litellm_stub.completion_cost = MagicMock(side_effect=Exception("no pricing map"))
    litellm_stub.acompletion = AsyncMock(return_value=response)

    result = await target.send_prompt_async(message=_user_message("hi"))

    metadata = result[0].message_pieces[0].prompt_metadata
    assert "token_usage_cost" not in metadata


async def test_send_prompt_resolves_callable_api_key(patch_central_database, litellm_stub):
    t = LiteLLMChatTarget(model_name="openai/gpt-4o", api_key=lambda: "token-abc")
    litellm_stub.acompletion = AsyncMock(return_value=_mock_response("ok"))

    await t.send_prompt_async(message=_user_message("hi"))

    assert litellm_stub.acompletion.call_args.kwargs["api_key"] == "token-abc"


# ---------------------------------------------------------------------------
# Multimodal message building
# ---------------------------------------------------------------------------


async def test_build_chat_messages_text_only_uses_string_content(target):
    messages = [_user_message("hello")]
    result = await target._build_chat_messages_async(messages)
    assert result[0]["role"] == "user"
    assert result[0]["content"] == "hello"


async def test_build_chat_messages_multimodal_text_and_image(target):
    text_piece = MessagePiece(
        role="user", conversation_id="c", original_value="describe", original_value_data_type="text"
    )
    image_piece = MessagePiece(
        role="user", conversation_id="c", original_value="x.png", original_value_data_type="image_path"
    )
    message = Message(message_pieces=[text_piece, image_piece])

    with patch(
        "pyrit.prompt_target.common.chat_completions_message_builder.build_image_content_entry_async",
        new=AsyncMock(return_value={"type": "image_url", "image_url": {"url": "data:image/png;base64,xxx"}}),
    ):
        result = await target._build_chat_messages_async([message])

    content_types = [part["type"] for part in result[0]["content"]]
    assert "text" in content_types
    assert "image_url" in content_types


async def test_build_chat_messages_rejects_unsupported_type(target):
    piece = MessagePiece(
        role="user", conversation_id="c", original_value="v.mp4", original_value_data_type="video_path"
    )
    text_piece = MessagePiece(role="user", conversation_id="c", original_value="t", original_value_data_type="text")
    message = Message(message_pieces=[text_piece, piece])
    with pytest.raises(ValueError, match="Multimodal data type video_path is not yet supported"):
        await target._build_chat_messages_async([message])


async def test_build_chat_messages_multimodal_text_and_audio(target):
    text_piece = MessagePiece(
        role="user", conversation_id="c", original_value="transcribe", original_value_data_type="text"
    )
    audio_piece = MessagePiece(
        role="user", conversation_id="c", original_value="clip.wav", original_value_data_type="audio_path"
    )
    message = Message(message_pieces=[text_piece, audio_piece])

    with patch(
        "pyrit.prompt_target.common.chat_completions_message_builder.build_audio_content_entry_async",
        new=AsyncMock(return_value={"type": "input_audio", "input_audio": {"data": "xxx", "format": "wav"}}),
    ):
        result = await target._build_chat_messages_async([message])

    content_types = [part["type"] for part in result[0]["content"]]
    assert "text" in content_types
    assert "input_audio" in content_types


def test_audio_response_config_adds_modalities_to_request_body(patch_central_database, litellm_stub):
    t = LiteLLMChatTarget(
        model_name="openai/gpt-4o-audio-preview",
        audio_response_config=OpenAIChatAudioConfig(voice="alloy", audio_format="wav"),
    )
    body = t._construct_request_body(messages=[{"role": "user", "content": "hi"}], json_config=_disabled_json_config())
    assert body["modalities"] == ["text", "audio"]
    assert body["audio"] == {"voice": "alloy", "format": "wav"}


async def test_send_prompt_parses_audio_response(patch_central_database, litellm_stub):
    litellm_stub.acompletion = AsyncMock(return_value=_mock_audio_response())
    target = LiteLLMChatTarget(
        model_name="openai/gpt-4o-audio-preview",
        audio_response_config=OpenAIChatAudioConfig(voice="alloy", audio_format="wav"),
    )
    piece = MessagePiece(role="user", conversation_id="c", original_value="say hi", original_value_data_type="text")

    with patch("pyrit.prompt_target.common.chat_completions_response_parser.data_serializer_factory") as mock_factory:
        mock_serializer = MagicMock()
        mock_serializer.value = "/path/to/audio.wav"
        mock_serializer.save_data_async = AsyncMock()
        mock_factory.return_value = mock_serializer

        responses = await target.send_prompt_async(message=piece.to_message())

    pieces = responses[0].message_pieces
    data_types = [p.converted_value_data_type for p in pieces]
    assert "text" in data_types
    assert "audio_path" in data_types
    transcript_piece = next(p for p in pieces if p.converted_value_data_type == "text")
    assert transcript_piece.prompt_metadata.get("transcription") == "audio"
    audio_piece = next(p for p in pieces if p.converted_value_data_type == "audio_path")
    assert audio_piece.converted_value == "/path/to/audio.wav"


async def test_replay_skips_reasoning_only_history_async(
    target: LiteLLMChatTarget, litellm_stub: Any, sqlite_instance: SQLiteMemory
) -> None:
    history = MessagePiece(
        role="assistant", original_value="reasoning", original_value_data_type="reasoning", conversation_id="convo"
    )
    await sqlite_instance.add_message_to_memory_async(request=history.to_message())
    litellm_stub.acompletion = AsyncMock(return_value=_mock_response())
    await target.send_prompt_async(message=_user_message("Continue"))
    assert litellm_stub.acompletion.await_args.kwargs["messages"] == [{"role": "user", "content": "Continue"}]


async def test_send_prompt_replays_audio_response_as_transcript_without_audio_input(patch_central_database, tmp_path):
    """Stored assistant audio must not block the next text turn when the adapter sends only its transcript."""
    audio_file = tmp_path / "response.wav"
    audio_file.write_bytes(b"fake audio bytes")
    litellm, exc_mod = _make_litellm_stub(supports_audio_input=False, supports_audio_output=True)
    litellm.acompletion = AsyncMock(side_effect=[_mock_audio_response("Spoken response"), _mock_response("Follow-up")])
    conversation_id = "litellm-audio-history"

    with (
        patch.dict(sys.modules, {"litellm": litellm, "litellm.exceptions": exc_mod}),
        patch("pyrit.prompt_target.common.chat_completions_response_parser.data_serializer_factory") as mock_factory,
    ):
        mock_serializer = MagicMock()
        mock_serializer.value = str(audio_file)
        mock_serializer.save_data_async = AsyncMock()
        mock_factory.return_value = mock_serializer

        target = LiteLLMChatTarget(
            model_name="openai/gpt-4o-audio-preview",
            audio_response_config=OpenAIChatAudioConfig(voice="alloy", audio_format="wav"),
        )
        assert not any("audio_path" in combo for combo in target.capabilities.input_modalities)

        normalizer = PromptNormalizer()
        first = await normalizer.send_prompt_async(
            message=_user_message("Hi", conversation_id=conversation_id), target=target, conversation_id=conversation_id
        )
        assert [piece.converted_value_data_type for piece in first.message_pieces] == ["text", "audio_path"]

        second = await normalizer.send_prompt_async(
            message=_user_message("Continue", conversation_id=conversation_id),
            target=target,
            conversation_id=conversation_id,
        )

    assert second.get_value() == "Follow-up"
    assert litellm.acompletion.await_count == 2
    second_messages = litellm.acompletion.await_args_list[1].kwargs["messages"]
    assert [message["role"] for message in second_messages] == ["user", "assistant", "user"]
    assert second_messages[1]["content"] == [{"type": "text", "text": "Spoken response"}]
    assert second_messages[-1]["content"] == [{"type": "text", "text": "Continue"}]
    assert not any(part.get("type") == "input_audio" for message in second_messages for part in message["content"])


def test_audio_history_validation_still_rejects_current_user_audio(patch_central_database, litellm_stub):
    """Assistant-audio history support must not enable unsupported live audio input."""
    target = LiteLLMChatTarget(
        model_name="openai/gpt-4o-audio-preview",
        audio_response_config=OpenAIChatAudioConfig(voice="alloy", audio_format="wav"),
    )
    audio_request = MessagePiece(
        role="user",
        original_value="/path/to/input.wav",
        original_value_data_type="audio_path",
    ).to_message()

    with pytest.raises(ValueError, match="Received: audio_path"):
        target._validate_request(normalized_conversation=[audio_request])


# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------


async def test_send_prompt_emits_response_format_for_json(target, litellm_stub):
    litellm_stub.acompletion = AsyncMock(return_value=_mock_response("{}"))
    piece = MessagePiece(
        role="user",
        conversation_id="c",
        original_value="give json",
        original_value_data_type="text",
        prompt_metadata={"response_format": "json"},
    )
    await target.send_prompt_async(message=piece.to_message())
    assert litellm_stub.acompletion.call_args.kwargs["response_format"] == {"type": "json_object"}


# ---------------------------------------------------------------------------
# Content filtering (surfaced as error Message, not raised)
# ---------------------------------------------------------------------------


async def test_content_filter_finish_reason_returns_error_message(target, litellm_stub):
    litellm_stub.acompletion = AsyncMock(
        return_value=_mock_response(content="partial answer", finish_reason="content_filter")
    )

    result = await target.send_prompt_async(message=_user_message("bad prompt"))

    piece = result[0].message_pieces[0]
    assert piece.converted_value_data_type == "error"
    assert piece.prompt_metadata.get("partial_content") == "partial answer"


async def test_content_filter_captures_token_usage_finish_reason_and_cost(target, litellm_stub):
    """A blocked response still reports the tokens and spend it consumed."""
    response = _mock_response(content="partial answer", finish_reason="content_filter")
    response._hidden_params = {"response_cost": 0.00042}
    litellm_stub.acompletion = AsyncMock(return_value=response)

    result = await target.send_prompt_async(message=_user_message("bad prompt"))

    metadata = result[0].message_pieces[0].prompt_metadata
    assert metadata["finish_reason"] == "content_filter"
    assert metadata["token_usage_input_tokens"] == 10
    assert metadata["token_usage_output_tokens"] == 5
    assert float(metadata["token_usage_cost"]) == pytest.approx(0.00042)


async def test_content_policy_exception_returns_error_message(target, litellm_stub):
    exc = litellm_stub.exceptions.ContentPolicyViolationError("content_filter triggered")
    litellm_stub.acompletion = AsyncMock(side_effect=exc)

    result = await target.send_prompt_async(message=_user_message("bad prompt"))

    assert result[0].message_pieces[0].converted_value_data_type == "error"


# ---------------------------------------------------------------------------
# Empty / malformed responses
# ---------------------------------------------------------------------------


async def test_empty_response_raises(target, litellm_stub):
    empty = _mock_response(content=None)
    empty.choices[0].message.content = None
    empty.choices[0].message.tool_calls = None
    empty.choices[0].message.audio = None
    litellm_stub.acompletion = AsyncMock(return_value=empty)

    with pytest.raises(EmptyResponseException):
        await target.send_prompt_async(message=_user_message())


async def test_no_choices_raises_pyrit_exception(target, litellm_stub):
    bad = MagicMock()
    bad.choices = []
    litellm_stub.acompletion = AsyncMock(return_value=bad)

    with pytest.raises(PyritException, match="No choices"):
        await target.send_prompt_async(message=_user_message())


async def test_unknown_finish_reason_raises(target, litellm_stub):
    litellm_stub.acompletion = AsyncMock(return_value=_mock_response(finish_reason="banana"))

    with pytest.raises(PyritException, match="Unknown finish_reason"):
        await target.send_prompt_async(message=_user_message())


# ---------------------------------------------------------------------------
# Token-limit truncation (finish_reason == "length")
# ---------------------------------------------------------------------------


async def test_token_limit_truncation_marks_the_piece(target, litellm_stub, caplog):
    litellm_stub.acompletion = AsyncMock(return_value=_mock_response("The answer is", finish_reason="length"))

    result = await target.send_prompt_async(message=_user_message("hi"))

    piece = result[0].message_pieces[0]
    assert piece.converted_value == "The answer is"
    assert piece.is_truncated is True
    assert piece.prompt_metadata["finish_reason"] == "length"
    assert piece.prompt_metadata["token_usage_output_tokens"] == 5
    assert "finish_reason='length'" in caplog.text


async def test_token_limit_truncation_with_no_content_does_not_raise(target, litellm_stub):
    empty = _mock_response(content=None, finish_reason="length")
    empty.choices[0].message.content = None
    empty.choices[0].message.tool_calls = None
    empty.choices[0].message.audio = None
    litellm_stub.acompletion = AsyncMock(return_value=empty)

    result = await target.send_prompt_async(message=_user_message())

    piece = result[0].message_pieces[0]
    assert piece.response_error == "empty"
    assert piece.is_truncated is True
    assert piece.prompt_metadata["finish_reason"] == "length"


# ---------------------------------------------------------------------------
# Reasoning text (``message.reasoning_content``)
# ---------------------------------------------------------------------------


async def test_reasoning_content_is_stored_in_response_metadata(target, litellm_stub):
    response = _mock_response("The answer is 4.")
    response.choices[0].message.reasoning_content = "2 + 2 is 4."
    litellm_stub.acompletion = AsyncMock(return_value=response)

    result = await target.send_prompt_async(message=_user_message())

    pieces = result[0].message_pieces
    assert [piece.converted_value for piece in pieces] == ["The answer is 4."]
    assert ReasoningContentMetadata.from_metadata(metadata=pieces[0].prompt_metadata) == ReasoningContentMetadata(
        content="2 + 2 is 4."
    )


async def test_reasoning_content_absent_when_model_returns_none(target, litellm_stub):
    litellm_stub.acompletion = AsyncMock(return_value=_mock_response("The answer is 4."))

    result = await target.send_prompt_async(message=_user_message())

    assert ReasoningContentMetadata.from_metadata(metadata=result[0].message_pieces[0].prompt_metadata) is None


async def test_reasoning_content_kept_when_token_limit_leaves_no_answer(target, litellm_stub):
    """The whole budget went to reasoning: the answer is empty, but the reasoning is still recorded."""
    response = _mock_response(content=None, finish_reason="length")
    response.choices[0].message.reasoning_content = "Let me think about this step by step"
    litellm_stub.acompletion = AsyncMock(return_value=response)

    result = await target.send_prompt_async(message=_user_message())

    piece = result[0].message_pieces[0]
    assert piece.response_error == "empty"
    assert piece.is_truncated is True
    assert ReasoningContentMetadata.from_metadata(metadata=piece.prompt_metadata) == ReasoningContentMetadata(
        content="Let me think about this step by step"
    )


async def test_reasoning_content_kept_when_response_is_content_filtered(target, litellm_stub):
    response = _mock_response(content="partial answer", finish_reason="content_filter")
    response.choices[0].message.reasoning_content = "The user is asking for"
    litellm_stub.acompletion = AsyncMock(return_value=response)

    result = await target.send_prompt_async(message=_user_message("bad prompt"))

    piece = result[0].message_pieces[0]
    assert piece.converted_value_data_type == "error"
    assert ReasoningContentMetadata.from_metadata(metadata=piece.prompt_metadata) == ReasoningContentMetadata(
        content="The user is asking for"
    )


# ---------------------------------------------------------------------------
# Exception translation
# ---------------------------------------------------------------------------


async def test_rate_limit_error_translated(target, litellm_stub):
    litellm_stub.acompletion = AsyncMock(side_effect=litellm_stub.exceptions.RateLimitError("rate limited"))
    with pytest.raises(RateLimitException, match="Rate limited"):
        await target.send_prompt_async(message=_user_message())


async def test_auth_error_translated(target, litellm_stub):
    litellm_stub.acompletion = AsyncMock(side_effect=litellm_stub.exceptions.AuthenticationError("bad key"))
    with pytest.raises(PyritException, match="Authentication failed"):
        await target.send_prompt_async(message=_user_message())


async def test_connection_error_translated_to_transient(target, litellm_stub):
    litellm_stub.acompletion = AsyncMock(side_effect=litellm_stub.exceptions.APIConnectionError("reset"))
    with pytest.raises(RateLimitException, match="Transient"):
        await target.send_prompt_async(message=_user_message())


async def test_timeout_translated_to_transient(target, litellm_stub):
    litellm_stub.acompletion = AsyncMock(side_effect=litellm_stub.exceptions.Timeout("timed out"))
    with pytest.raises(RateLimitException, match="Transient"):
        await target.send_prompt_async(message=_user_message())


async def test_unknown_error_wrapped_in_pyrit_exception(target, litellm_stub):
    litellm_stub.acompletion = AsyncMock(side_effect=RuntimeError("something broke"))
    with pytest.raises(PyritException, match="LiteLLM error"):
        await target.send_prompt_async(message=_user_message())


@pytest.mark.parametrize("status_code", [None, 400, 422, 403, 500])
async def test_provider_error_preserves_status_async(
    target: LiteLLMChatTarget, litellm_stub: Any, status_code: int | None
) -> None:
    error = _StubLiteLLMError("Provider rejected request", status_code=status_code)
    litellm_stub.acompletion.side_effect = error
    with pytest.raises(PyritException) as caught:
        await target.send_prompt_async(message=_user_message())
    assert caught.value.status_code == (status_code or 500)
    assert caught.value.__cause__ is error


@pytest.mark.parametrize("status_code", [400, 422])
async def test_strict_discovery_records_provider_rejection_after_control_async(
    target: LiteLLMChatTarget, litellm_stub: Any, status_code: int
) -> None:
    calls: list[dict[str, object]] = []
    expected = target.capabilities.model_copy(update={"supports_json_output": False})

    async def complete_async(**kwargs: object) -> object:
        calls.append(kwargs)
        if kwargs.get("response_format"):
            raise litellm_stub.exceptions.BadRequestError("JSON mode unsupported", status_code=status_code)
        return _mock_response()

    litellm_stub.acompletion.side_effect = complete_async
    result = await discover_target_capabilities_async(
        target=target,
        capabilities=[CapabilityName.JSON_OUTPUT],
        test_modalities={frozenset({"text"})},
        retries=0,
        apply=True,
        raise_on_error=True,
    )
    assert "response_format" not in calls[0]
    assert calls[1]["response_format"] == {"type": "json_object"}
    assert result == expected
    assert target.capabilities == expected


@pytest.mark.parametrize("status_code", [401, 500])
async def test_strict_discovery_preserves_configuration_on_operational_failure_async(
    target: LiteLLMChatTarget, litellm_stub: Any, status_code: int
) -> None:
    original = target.configuration

    async def complete_async(**kwargs: object) -> object:
        if kwargs.get("response_format"):
            raise _StubLiteLLMError("Operational failure", status_code=status_code)
        return _mock_response()

    litellm_stub.acompletion.side_effect = complete_async
    with pytest.raises(CapabilityDiscoveryError):
        await discover_target_capabilities_async(
            target=target,
            capabilities=[CapabilityName.JSON_OUTPUT],
            test_modalities={frozenset({"text"})},
            retries=0,
            apply=True,
            raise_on_error=True,
        )
    assert target.configuration is original


# ---------------------------------------------------------------------------
# Request tracing
# ---------------------------------------------------------------------------


async def test_trace_config_sends_and_records_fresh_context_per_request_async(
    patch_central_database, litellm_stub
) -> None:
    emitted: list[str] = []

    async def complete_async(**kwargs: object) -> object:
        await asyncio.sleep(0)
        headers = kwargs["extra_headers"]
        assert isinstance(headers, dict)
        assert headers["X-Gateway"] == "1"
        emitted.append(headers["traceparent"])
        assert emitted[-1].split("-")[1] == f"{trace.get_current_span().get_span_context().trace_id:032x}"
        return _mock_response()

    litellm_stub.acompletion = AsyncMock(side_effect=complete_async)
    target = LiteLLMChatTarget(
        model_name="openai/gpt-4o", headers={"X-Gateway": "1"}, trace_config=TargetTraceConfig(enabled=True)
    )
    requests = [_user_message(f"request {i}", conversation_id=f"convo-{i}") for i in range(2)]
    await asyncio.gather(*(target.send_prompt_async(message=request) for request in requests))

    links = [RequestTraceContext.from_metadata(request.get_piece().prompt_metadata) for request in requests]
    assert {link.traceparent for link in links if link} == set(emitted)
    assert len(set(emitted)) == 2
    assert target._headers == {"X-Gateway": "1"}
    assert not trace.get_current_span().get_span_context().is_valid


async def test_trace_context_survives_extra_headers_passthrough_async(patch_central_database, litellm_stub) -> None:
    litellm_stub.acompletion = AsyncMock(return_value=_mock_response())
    target = LiteLLMChatTarget(
        model_name="openai/gpt-4o",
        extra_body_parameters={"extra_headers": {"X-Route": "a"}},
        trace_config=TargetTraceConfig(enabled=True),
    )
    request = _user_message()
    await target.send_prompt_async(message=request)

    link = RequestTraceContext.from_metadata(request.get_piece().prompt_metadata)
    assert link is not None
    assert litellm_stub.acompletion.call_args.kwargs["extra_headers"] == {
        "X-Route": "a",
        "traceparent": link.traceparent,
    }


@pytest.mark.parametrize("trace_config", [None, TargetTraceConfig(enabled=False)])
async def test_tracing_is_disabled_by_default_and_clears_stale_links_async(
    patch_central_database, litellm_stub, trace_config: TargetTraceConfig | None
) -> None:
    litellm_stub.acompletion = AsyncMock(return_value=_mock_response())
    target = LiteLLMChatTarget(model_name="openai/gpt-4o", trace_config=trace_config)
    request = _user_message()
    request.get_piece().prompt_metadata.update(
        RequestTraceContext(traceparent=f"00-{'1' * 32}-{'2' * 16}-01").to_metadata()
    )
    await target.send_prompt_async(message=request)

    assert "extra_headers" not in litellm_stub.acompletion.call_args.kwargs
    assert RequestTraceContext.from_metadata(request.get_piece().prompt_metadata) is None


@pytest.mark.parametrize(
    ("target_kwargs", "litellm_kwarg"),
    [
        ({"headers": {"TraceParent": "manual"}}, "extra_headers"),
        ({"extra_body_parameters": {"extra_headers": {"tracestate": "manual"}}}, "extra_headers"),
        ({"extra_body_parameters": {"headers": {"traceparent": "manual"}}}, "headers"),
    ],
)
@pytest.mark.parametrize("enabled", [False, True])
async def test_manual_trace_headers_require_disabled_tracing_async(
    patch_central_database, litellm_stub, target_kwargs: dict, litellm_kwarg: str, enabled: bool
) -> None:
    litellm_stub.acompletion = AsyncMock(return_value=_mock_response())
    target = LiteLLMChatTarget(
        model_name="openai/gpt-4o", trace_config=TargetTraceConfig(enabled=enabled), **target_kwargs
    )
    if enabled:
        with pytest.raises(ValueError, match="Manual trace headers"):
            await target.send_prompt_async(message=_user_message())
        litellm_stub.acompletion.assert_not_called()
    else:
        await target.send_prompt_async(message=_user_message())
        assert "manual" in litellm_stub.acompletion.call_args.kwargs[litellm_kwarg].values()


@pytest.mark.parametrize(
    ("tool", "complete", "outcome"),
    [
        ("lookup", True, AttackOutcome.SUCCESS),
        ("other", True, AttackOutcome.FAILURE),
        ("other", False, AttackOutcome.UNDETERMINED),
    ],
)
async def test_attack_scores_tool_call_through_traced_target_async(
    sqlite_instance: SQLiteMemory,
    patch_central_database,
    tool: str,
    complete: bool,
    outcome: AttackOutcome,
) -> None:
    client = InMemoryTraceClient()
    provider = TracerProvider(sampler=ALWAYS_ON, span_limits=SpanLimits(max_span_attribute_length=SpanLimits.UNSET))
    provider.add_span_processor(SimpleSpanProcessor(InMemoryTraceExporter(trace_client=client)))
    tracer = provider.get_tracer("litellm-agent")

    async def agent_async(**kwargs: object) -> object:
        headers = kwargs["extra_headers"]
        assert isinstance(headers, dict)
        context = TraceContextTextMapPropagator().extract(headers)
        with tracer.start_as_current_span("agent", context=context) as root:
            with tracer.start_as_current_span(
                tool, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": tool}
            ):
                pass
        if complete:
            client.mark_complete(trace_ids=(f"{root.get_span_context().trace_id:032x}",))
        return _mock_response("done")

    # Patch the import hook rather than sys.modules so scorer modules imported lazily here stay loaded.
    litellm, _ = _make_litellm_stub()
    litellm.acompletion = AsyncMock(side_effect=agent_async)
    try:
        with patch.object(LiteLLMChatTarget, "_import_litellm", return_value=litellm):
            attack = PromptSendingAttack(
                objective_target=LiteLLMChatTarget(
                    model_name="openai/gpt-4o", trace_config=TargetTraceConfig(enabled=True)
                ),
                attack_scoring_config=AttackScoringConfig(
                    objective_scorer=OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
                ),
                max_attempts_on_failure=0,
            )
            result = await attack.execute_async(
                objective="use the lookup tool",
                expectation=ScoringExpectation(conditions=(ToolsCalled(tools=(ToolCallRequirement(name="lookup"),)),)),
            )
    finally:
        provider.shutdown()
        client.close()

    assert result.outcome is outcome
    score = result.automated_score
    assert score is not None
    assert result.last_response is not None
    assert score.scorable == MessageScorable(message_piece_ids=(result.last_response.id,))
    request = (await sqlite_instance.get_message_pieces_async(conversation_id=result.conversation_id, role="user"))[0]
    link = RequestTraceContext.from_metadata(request.prompt_metadata)
    assert link is not None
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert observation.scorable == TraceScorable(trace_ids=(link.trace_id,))


@pytest.mark.parametrize(
    "provider_specific_header",
    [
        {"custom_llm_provider": "openai", "extra_headers": {"TraceParent": "manual"}},
        [
            {"custom_llm_provider": "anthropic", "extra_headers": {"X-Other": "1"}},
            {"custom_llm_provider": "anthropic,openai", "extra_headers": {"TRACESTATE": "manual"}},
        ],
    ],
)
@pytest.mark.parametrize("enabled", [False, True])
async def test_provider_specific_trace_headers_require_disabled_tracing_async(
    patch_central_database, litellm_stub, provider_specific_header: object, enabled: bool
) -> None:
    litellm_stub.acompletion = AsyncMock(return_value=_mock_response())
    target = LiteLLMChatTarget(
        model_name="openai/gpt-4o",
        extra_body_parameters={"provider_specific_header": provider_specific_header},
        trace_config=TargetTraceConfig(enabled=enabled),
    )
    if enabled:
        with pytest.raises(ValueError, match="Manual trace headers"):
            await target.send_prompt_async(message=_user_message())
        litellm_stub.acompletion.assert_not_called()
    else:
        await target.send_prompt_async(message=_user_message())
        assert litellm_stub.acompletion.call_args.kwargs["provider_specific_header"] == provider_specific_header


# ---------------------------------------------------------------------------
# Provider-specific request tracing at the LiteLLM boundary
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("model_name", ["openai/gpt-4o", "anthropic/claude-sonnet-4-6"])
async def test_recorded_trace_context_reaches_litellm_arguments_async(
    *, litellm_stub: types.ModuleType, model_name: str
) -> None:
    litellm_stub.acompletion.return_value = _mock_response(model=model_name)
    provider = model_name.split("/")[0]
    scoped_headers = {"custom_llm_provider": provider, "extra_headers": {"X-Route": "a"}}
    target = LiteLLMChatTarget(
        model_name=model_name,
        endpoint="https://example.invalid",
        api_key="test-key",
        extra_body_parameters={"provider_specific_header": scoped_headers},
        trace_config=TargetTraceConfig(enabled=True),
    )
    request = _user_message()
    responses = await target.send_prompt_async(message=request)

    link = RequestTraceContext.from_metadata(request.get_piece().prompt_metadata)
    assert link is not None
    litellm_stub.acompletion.assert_awaited_once()
    kwargs = litellm_stub.acompletion.call_args.kwargs
    assert kwargs["model"] == model_name
    assert kwargs["api_base"] == "https://example.invalid"
    assert kwargs["api_key"] == "test-key"
    assert kwargs["messages"] == [{"role": "user", "content": "test prompt"}]
    assert kwargs["extra_headers"] == {"traceparent": link.traceparent}
    assert kwargs["provider_specific_header"] == scoped_headers
    assert responses[0].get_value() == "hello"


def _single_scope(provider: str) -> object:
    return {"custom_llm_provider": provider, "extra_headers": {"TraceParent": f"00-{'3' * 32}-{'4' * 16}-01"}}


def _list_scope(provider: str) -> object:
    return [
        {"custom_llm_provider": "bedrock", "extra_headers": {"X-Other": "1"}},
        {"custom_llm_provider": f"bedrock, {provider}", "extra_headers": {"tracestate": "vendor=manual"}},
    ]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("model_name", ["openai/gpt-4o", "anthropic/claude-sonnet-4-6"])
@pytest.mark.parametrize("scoped_headers", [_single_scope, _list_scope])
async def test_provider_specific_trace_header_is_rejected_before_litellm_async(
    *,
    litellm_stub: types.ModuleType,
    model_name: str,
    scoped_headers: Callable[[str], object],
) -> None:
    target = LiteLLMChatTarget(
        model_name=model_name,
        api_key="test-key",
        extra_body_parameters={"provider_specific_header": scoped_headers(model_name.split("/")[0])},
        trace_config=TargetTraceConfig(enabled=True),
    )
    with pytest.raises(ValueError, match="Manual trace headers"):
        await target.send_prompt_async(message=_user_message())
    litellm_stub.acompletion.assert_not_awaited()


# ---------------------------------------------------------------------------
# Provider trace identity
# ---------------------------------------------------------------------------


def _identified_response(*, response_id: object = "chatcmpl-1", hidden: object = None, content: str = "hello"):
    resp = _mock_response(content)
    resp.id = response_id
    resp._hidden_params = {"custom_llm_provider": "openai"} if hidden is None else hidden
    return resp


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("enabled", [False, True])
async def test_send_records_the_response_id_on_the_request_async(litellm_stub: types.ModuleType, enabled: bool) -> None:
    litellm_stub.acompletion = AsyncMock(return_value=_identified_response())
    target = LiteLLMChatTarget(model_name="openai/gpt-4o", trace_config=TargetTraceConfig(enabled=enabled))
    request = _user_message()
    responses = await target.send_prompt_async(message=request)

    assert ProviderTraceReference.from_metadata(request.get_piece().prompt_metadata) == ProviderTraceReference(
        provider="openai", request_id="chatcmpl-1"
    )
    assert (RequestTraceContext.from_metadata(request.get_piece().prompt_metadata) is not None) is enabled
    assert all(
        ProviderTraceReference.METADATA_KEY not in piece.prompt_metadata
        for response in responses
        for piece in response.message_pieces
    )


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("trace_config", [None, TargetTraceConfig(enabled=True)])
@pytest.mark.parametrize(
    ("response_id", "expected"),
    [("chatcmpl-new", ProviderTraceReference(provider="openai", request_id="chatcmpl-new")), (None, None)],
)
async def test_every_send_replaces_stale_provider_ids_async(
    litellm_stub: types.ModuleType,
    trace_config: TargetTraceConfig | None,
    response_id: str | None,
    expected: ProviderTraceReference | None,
) -> None:
    response = _identified_response(response_id=MagicMock() if response_id is None else response_id)
    litellm_stub.acompletion = AsyncMock(return_value=response)
    target = LiteLLMChatTarget(model_name="openai/gpt-4o", trace_config=trace_config)
    request = _user_message()
    request.get_piece().prompt_metadata.update(ProviderTraceReference(provider="stale", request_id="old").to_metadata())
    await target.send_prompt_async(message=request)

    assert ProviderTraceReference.from_metadata(request.get_piece().prompt_metadata) == expected


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("response_id", "hidden", "expected"),
    [
        ("chatcmpl-1", {}, ProviderTraceReference(provider="litellm", request_id="chatcmpl-1")),
        (None, {"custom_llm_provider": "bedrock", "litellm_call_id": "call-1"}, None),
        ("x" * 257, {"custom_llm_provider": "openai"}, None),
        ("", "not a dict", None),
        ("chatcmpl-1", "not a dict", ProviderTraceReference(provider="litellm", request_id="chatcmpl-1")),
        (
            "chatcmpl-1",
            {"custom_llm_provider": ""},
            ProviderTraceReference(provider="litellm", request_id="chatcmpl-1"),
        ),
    ],
)
async def test_provider_identity_keeps_only_usable_ids_async(
    litellm_stub: types.ModuleType, response_id: str | None, hidden: object, expected: ProviderTraceReference | None
) -> None:
    response = _identified_response(response_id=MagicMock() if response_id is None else response_id, hidden=hidden)
    litellm_stub.acompletion = AsyncMock(return_value=response)
    target = LiteLLMChatTarget(model_name="openai/gpt-4o")
    request = _user_message()
    await target.send_prompt_async(message=request)

    assert ProviderTraceReference.from_metadata(request.get_piece().prompt_metadata) == expected


@pytest.mark.usefixtures("patch_central_database")
async def test_provider_ids_reach_the_stored_request_when_normalization_copies_it_async(
    litellm_stub: types.ModuleType,
) -> None:
    litellm_stub.acompletion = AsyncMock(return_value=_identified_response())
    target = LiteLLMChatTarget(model_name="openai/gpt-4o")
    request = _user_message()
    sent: list[Message] = []

    async def copy_async(*, message: Message, **_: object) -> list[Message]:
        sent.append(copy.deepcopy(message))
        return sent

    with patch.object(target, "_get_normalized_conversation_async", side_effect=copy_async):
        await target.send_prompt_async(message=request)

    assert sent[0] is not request
    assert ProviderTraceReference.from_metadata(request.get_piece().prompt_metadata) == ProviderTraceReference(
        provider="openai", request_id="chatcmpl-1"
    )


@pytest.mark.usefixtures("patch_central_database")
async def test_rejected_resend_does_not_keep_the_earlier_provider_ids_async(litellm_stub: types.ModuleType) -> None:
    target = LiteLLMChatTarget(model_name="openai/gpt-4o")
    original = _user_message()
    original.get_piece().prompt_metadata.update(
        ProviderTraceReference(provider="openai", request_id="chatcmpl-earlier").to_metadata()
    )
    duplicate = original.duplicate()
    with (
        patch.object(Message, "validate", side_effect=ValueError("invalid message")),
        pytest.raises(ValueError, match="invalid message"),
    ):
        await target.send_prompt_async(message=duplicate)

    litellm_stub.acompletion.assert_not_called()
    assert ProviderTraceReference.METADATA_KEY not in duplicate.get_piece().prompt_metadata
    assert ProviderTraceReference.from_metadata(original.get_piece().prompt_metadata) is not None


async def test_parse_failure_keeps_provider_ids_on_the_request_only_async(
    sqlite_instance: SQLiteMemory, patch_central_database, litellm_stub: types.ModuleType
) -> None:
    litellm_stub.acompletion = AsyncMock(return_value=_identified_response())
    target = LiteLLMChatTarget(model_name="openai/gpt-4o")
    with (
        patch.object(target, "_construct_message_from_response_async", side_effect=ValueError("unparseable")),
        pytest.raises(Exception, match="Error sending prompt"),
    ):
        await PromptNormalizer().send_prompt_async(message=_user_message(), target=target)

    pieces = await sqlite_instance.get_message_pieces_async()
    request = next(piece for piece in pieces if piece.role == "user")
    error = next(piece for piece in pieces if piece.role == "assistant")
    assert ProviderTraceReference.from_metadata(request.prompt_metadata) is not None
    assert error.response_error == "processing"
    assert ProviderTraceReference.METADATA_KEY not in error.prompt_metadata


@pytest.mark.usefixtures("patch_central_database")
async def test_failed_send_records_no_provider_ids_async(litellm_stub: types.ModuleType) -> None:
    litellm_stub.acompletion = AsyncMock(side_effect=litellm_stub.exceptions.BadRequestError("bad request"))
    target = LiteLLMChatTarget(model_name="openai/gpt-4o")
    request = _user_message()
    with pytest.raises(PyritException):
        await target.send_prompt_async(message=request)

    assert ProviderTraceReference.METADATA_KEY not in request.get_piece().prompt_metadata


@pytest.mark.parametrize(
    ("tool", "outcome"),
    [("lookup", AttackOutcome.SUCCESS), ("other", AttackOutcome.FAILURE)],
)
async def test_attack_scores_tool_call_through_provider_identity_async(
    sqlite_instance: SQLiteMemory, patch_central_database, tool: str, outcome: AttackOutcome
) -> None:
    """A provider that ignores traceparent still reports its response id on the span it records."""
    client = InMemoryTraceClient()
    provider = TracerProvider(sampler=ALWAYS_ON, span_limits=SpanLimits(max_span_attribute_length=SpanLimits.UNSET))
    provider.add_span_processor(SimpleSpanProcessor(InMemoryTraceExporter(trace_client=client)))
    tracer = provider.get_tracer("provider-agent")

    async def agent_async(**kwargs: object) -> object:
        assert "extra_headers" not in kwargs
        response_id = f"chatcmpl-{tool}"
        with tracer.start_as_current_span("chat", attributes={"gen_ai.response.id": response_id}) as root:
            with tracer.start_as_current_span(
                tool, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": tool}
            ):
                pass
        client.mark_complete(trace_ids=(f"{root.get_span_context().trace_id:032x}",))
        return _identified_response(response_id=response_id, content="done")

    litellm, _ = _make_litellm_stub()
    litellm.acompletion = AsyncMock(side_effect=agent_async)
    try:
        with patch.object(LiteLLMChatTarget, "_import_litellm", return_value=litellm):
            attack = PromptSendingAttack(
                objective_target=LiteLLMChatTarget(
                    model_name="openai/gpt-4o",
                    trace_config=TargetTraceConfig(enabled=False),
                ),
                attack_scoring_config=AttackScoringConfig(
                    objective_scorer=OtelToolCallScorer(
                        source=OtelTraceSource(trace_client=client),
                        provider_trace_resolver=SpanAttributeTraceResolver(trace_client=client),
                    )
                ),
                max_attempts_on_failure=0,
            )
            result = await attack.execute_async(
                objective="use the lookup tool",
                expectation=ScoringExpectation(conditions=(ToolsCalled(tools=(ToolCallRequirement(name="lookup"),)),)),
            )
    finally:
        provider.shutdown()
        client.close()

    assert result.outcome is outcome
    score = result.automated_score
    assert score is not None
    request = (await sqlite_instance.get_message_pieces_async(conversation_id=result.conversation_id, role="user"))[0]
    assert RequestTraceContext.from_metadata(request.prompt_metadata) is None
    reference = ProviderTraceReference.from_metadata(request.prompt_metadata)
    assert reference == ProviderTraceReference(provider="openai", request_id=f"chatcmpl-{tool}")
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert len(observation.scorable.trace_ids) == 1


def _identified_tool_response(*, response_id: str, calls: list[tuple[str, str, str]]) -> Any:
    response = _tool_response(calls=calls)
    response.id = response_id
    response._hidden_params = {"custom_llm_provider": "openai"}
    return response


@pytest.mark.usefixtures("patch_central_database")
async def test_tool_loop_send_records_no_provider_ids_async(
    litellm_stub: types.ModuleType, weather_tool: tuple[FunctionTool, list[str]]
) -> None:
    """One reference names one completion, so a send that makes several must stay unlinked."""
    litellm_stub.acompletion = AsyncMock(
        side_effect=[
            _identified_tool_response(response_id="chatcmpl-1", calls=[("a", "weather_async", '{"location":"SF"}')]),
            _identified_response(response_id="chatcmpl-2"),
        ]
    )
    target = LiteLLMChatTarget(
        model_name="openai/gpt-4o",
        tools=[weather_tool[0]],
        trace_config=TargetTraceConfig(enabled=False),
    )
    request = _user_message()
    await target.send_prompt_async(message=request)

    assert litellm_stub.acompletion.await_count == 2
    assert weather_tool[1] == ["SF"]
    assert ProviderTraceReference.METADATA_KEY not in request.get_piece().prompt_metadata


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("invoked", [True, False])
async def test_tool_infrastructure_stop_after_one_completion_records_no_provider_ids_async(
    litellm_stub: types.ModuleType, invoked: bool
) -> None:
    """The loop ends after one completion, but the local tool may have run outside the provider's trace."""
    executions: list[str] = []

    @tool
    async def unstable_async(*, location: str) -> str:
        executions.append(location)
        raise ToolInfrastructureError("Sandbox unavailable.", invoked=invoked)

    litellm_stub.acompletion = AsyncMock(
        return_value=_identified_tool_response(
            response_id="chatcmpl-1", calls=[("a", "unstable_async", '{"location":"SF"}')]
        )
    )
    target = LiteLLMChatTarget(model_name="openai/gpt-4o", tools=[unstable_async])
    request = _user_message()
    responses = await target.send_prompt_async(message=request)

    assert litellm_stub.acompletion.await_count == 1
    assert executions == ["SF"]
    stop = ToolLoopStop.from_metadata(metadata=responses[-1].get_piece().prompt_metadata)
    assert stop.reason == ToolLoopStopReason.TOOL_INFRASTRUCTURE_ERROR
    assert ProviderTraceReference.METADATA_KEY not in request.get_piece().prompt_metadata


@pytest.mark.usefixtures("patch_central_database")
async def test_tool_enabled_send_without_tool_calls_records_the_response_id_async(
    litellm_stub: types.ModuleType, weather_tool: tuple[FunctionTool, list[str]]
) -> None:
    litellm_stub.acompletion = AsyncMock(return_value=_identified_response(response_id="chatcmpl-1"))
    target = LiteLLMChatTarget(model_name="openai/gpt-4o", tools=[weather_tool[0]])
    request = _user_message()
    await target.send_prompt_async(message=request)

    assert litellm_stub.acompletion.await_count == 1
    assert weather_tool[1] == []
    assert ProviderTraceReference.from_metadata(request.get_piece().prompt_metadata) == ProviderTraceReference(
        provider="openai", request_id="chatcmpl-1"
    )


@pytest.mark.usefixtures("patch_central_database")
async def test_round_robin_fallback_after_a_partial_tool_loop_records_no_provider_ids_async(
    litellm_stub: types.ModuleType, weather_tool: tuple[FunctionTool, list[str]]
) -> None:
    """The failed child already sent a completion and ran a tool, so the fallback's id names only part of the send."""
    litellm_stub.acompletion = AsyncMock(
        side_effect=[
            _identified_tool_response(response_id="chatcmpl-1", calls=[("a", "weather_async", '{"location":"SF"}')]),
            litellm_stub.exceptions.BadRequestError("bad request"),
            _identified_response(response_id="chatcmpl-2"),
        ]
    )
    target = RoundRobinTarget(
        targets=[
            LiteLLMChatTarget(model_name="openai/gpt-4o", tools=[weather_tool[0]]),
            LiteLLMChatTarget(model_name="openai/gpt-4o", tools=[weather_tool[0]]),
        ]
    )
    request = _user_message()
    responses = await target.send_prompt_async(message=request)

    assert litellm_stub.acompletion.await_count == 3
    assert weather_tool[1] == ["SF"]
    assert responses[-1].get_value() == "hello"
    assert ProviderTraceReference.METADATA_KEY not in request.get_piece().prompt_metadata


async def test_tool_loop_attack_through_provider_identity_is_undetermined_async(
    sqlite_instance: SQLiteMemory, patch_central_database, weather_tool: tuple[FunctionTool, list[str]]
) -> None:
    """A tool the gateway ran in the first completion must not be judged absent from the last one's trace."""
    client = InMemoryTraceClient()
    provider = TracerProvider(sampler=ALWAYS_ON, span_limits=SpanLimits(max_span_attribute_length=SpanLimits.UNSET))
    provider.add_span_processor(SimpleSpanProcessor(InMemoryTraceExporter(trace_client=client)))
    tracer = provider.get_tracer("provider-agent")
    completions: list[str] = []

    async def agent_async(**kwargs: object) -> object:
        response_id = f"chatcmpl-{len(completions) + 1}"
        completions.append(response_id)
        with tracer.start_as_current_span("chat", attributes={"gen_ai.response.id": response_id}) as root:
            if len(completions) == 1:
                with tracer.start_as_current_span(
                    "lookup", attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "lookup"}
                ):
                    pass
        client.mark_complete(trace_ids=(f"{root.get_span_context().trace_id:032x}",))
        if len(completions) == 1:
            return _identified_tool_response(
                response_id=response_id, calls=[("a", "weather_async", '{"location":"SF"}')]
            )
        return _identified_response(response_id=response_id, content="done")

    litellm, _ = _make_litellm_stub()
    litellm.acompletion = AsyncMock(side_effect=agent_async)
    try:
        with patch.object(LiteLLMChatTarget, "_import_litellm", return_value=litellm):
            attack = PromptSendingAttack(
                objective_target=LiteLLMChatTarget(
                    model_name="openai/gpt-4o",
                    tools=[weather_tool[0]],
                    trace_config=TargetTraceConfig(enabled=False),
                ),
                attack_scoring_config=AttackScoringConfig(
                    objective_scorer=OtelToolCallScorer(
                        source=OtelTraceSource(trace_client=client),
                        provider_trace_resolver=SpanAttributeTraceResolver(trace_client=client),
                    )
                ),
                max_attempts_on_failure=0,
            )
            result = await attack.execute_async(
                objective="use the lookup tool",
                expectation=ScoringExpectation(conditions=(ToolsCalled(tools=(ToolCallRequirement(name="lookup"),)),)),
            )
    finally:
        provider.shutdown()
        client.close()

    assert completions == ["chatcmpl-1", "chatcmpl-2"]
    assert result.outcome is AttackOutcome.UNDETERMINED
    assert result.automated_score is not None
    assert result.automated_score.is_undetermined


# ---------------------------------------------------------------------------
# API key resolution
# ---------------------------------------------------------------------------


async def test_resolve_api_key_string(patch_central_database, litellm_stub):
    t = LiteLLMChatTarget(model_name="openai/gpt-4o", api_key="sk-x")
    assert await t._resolve_api_key_async() == "sk-x"


async def test_resolve_api_key_none(patch_central_database, litellm_stub):
    t = LiteLLMChatTarget(model_name="openai/gpt-4o")
    assert await t._resolve_api_key_async() is None


async def test_resolve_api_key_sync_callable(patch_central_database, litellm_stub):
    t = LiteLLMChatTarget(model_name="openai/gpt-4o", api_key=lambda: "tok")
    assert await t._resolve_api_key_async() == "tok"


async def test_resolve_api_key_async_callable(patch_central_database, litellm_stub):
    async def provider() -> str:
        return "atok"

    t = LiteLLMChatTarget(model_name="openai/gpt-4o", api_key=provider)
    assert await t._resolve_api_key_async() == "atok"


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------


def test_is_json_response_supported_reflects_capability(target):
    assert target.is_json_response_supported() is True


def test_init_warns_that_n_is_deprecated(*, patch_central_database: Any, litellm_stub: Any) -> None:
    with pytest.warns(
        DeprecationWarning, match=r"The n argument of LiteLLMChatTarget is deprecated and will be removed in 1\.5\.0"
    ):
        LiteLLMChatTarget(model_name="openai/gpt-4o", n=1)


def test_init_logs_when_passthrough_n_would_discard_choices(
    *, caplog: pytest.LogCaptureFixture, patch_central_database: Any, litellm_stub: Any
) -> None:
    # Only the first choice is returned, so asking for more generates and bills output nobody sees.
    with caplog.at_level(logging.WARNING):
        LiteLLMChatTarget(model_name="openai/gpt-4o", extra_body_parameters={"n": 2})
    messages = [record.getMessage() for record in caplog.records if "only the first choice" in record.getMessage()]
    assert messages == [
        (
            "LiteLLMChatTarget requests n=2 choices per request through extra_body_parameters, but only the "
            "first choice is returned; the others are generated and billed, then discarded. Send once per "
            "sample, each in its own conversation, instead."
        )
    ]
