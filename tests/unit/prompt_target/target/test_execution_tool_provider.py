# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai.types.responses import ResponseOutputText
from unit.prompt_target.target.test_litellm_chat_target import _make_litellm_stub, _mock_response, _tool_response
from unit.prompt_target.target.test_openai_chat_target import (
    create_mock_completion,
    create_mock_completion_with_tool_calls,
    create_mock_tool_call,
)

from pyrit._code_execution import (
    ExecutionCapabilities,
    ExecutionClient,
    ExecutionInfrastructureError,
    ExecutionInputError,
    RuntimeProfile,
)
from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack
from pyrit.models import (
    AttackOutcome,
    ComponentIdentifier,
    Message,
    MessagePiece,
    ScoringExpectation,
    ToolCallProvenance,
    ToolCallRequirement,
    ToolExecutionMetadata,
    ToolsCalled,
)
from pyrit.models.code_execution import _ExecutionRun, _ProgramExecutionEvent
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import (
    ClaudeChatTarget,
    ExecutionToolProvider,
    LiteLLMChatTarget,
    OpenAIChatTarget,
    OpenAIResponseTarget,
    PromptTarget,
    Tool,
    ToolInfrastructureError,
    ToolInputError,
    ToolResult,
)
from pyrit.score import MessageToolCallScorer

if TYPE_CHECKING:
    from collections.abc import Callable

    from pyrit.memory import SQLiteMemory
    from pyrit.models.code_execution import _ProgramInvocation

_CAPABILITIES = ExecutionCapabilities(
    runtime_profiles=(RuntimeProfile(name="python"), RuntimeProfile(name="bash")),
    fresh_per_invocation=True,
    description="a test backend",
    max_timeout_seconds=60.0,
    default_timeout_seconds=30.0,
)


@dataclass(frozen=True)
class _Run:
    program: str
    runtime_profile_name: str
    arguments: tuple[str, ...]
    stdin: str | None
    timeout_seconds: float


class _FakeClient:
    """An execution client that never runs code: it records each run and answers with ``handler``."""

    def __init__(
        self,
        *,
        capabilities: ExecutionCapabilities = _CAPABILITIES,
        handler: Callable[[_Run], _ProgramExecutionEvent | _ExecutionRun] | None = None,
    ) -> None:
        self._capabilities = capabilities
        self._handler = handler
        self.error: Exception | None = None
        self.runs: list[_Run] = []

    def get_identifier(self) -> ComponentIdentifier:
        return ComponentIdentifier.of(self, params={"name": "fake"})

    def get_capabilities(self) -> ExecutionCapabilities:
        return self._capabilities

    async def execute_async(
        self,
        *,
        program: str,
        runtime_profile_name: str,
        invocations: tuple[_ProgramInvocation, ...],
        timeout_seconds: float | None = None,
    ) -> _ExecutionRun:
        timeout = self._capabilities.validate_request(
            program=program,
            runtime_profile_name=runtime_profile_name,
            invocations=invocations,
            timeout_seconds=timeout_seconds,
        )
        if self.error is not None:
            raise self.error
        events = []
        for index, invocation in enumerate(invocations):
            run = _Run(program, runtime_profile_name, invocation.arguments, invocation.stdin, timeout)
            self.runs.append(run)
            answer = self._handler(run) if self._handler else _event(exit_code=0)
            if isinstance(answer, _ExecutionRun):
                return answer
            events.append(answer.model_copy(update={"invocation_index": index}))
        return _ExecutionRun(events=tuple(events))


def _event(**fields: Any) -> _ProgramExecutionEvent:
    return _ProgramExecutionEvent(invocation_index=0, runtime_profile_name="python", duration_ms=5, **fields)


async def _tools_async(provider: ExecutionToolProvider) -> dict[str, Tool]:
    return {tool.name: tool for tool in await provider.get_tools_async()}


async def _call_async(tool: Tool, **arguments: Any) -> Any:
    tool.validate_arguments(arguments=arguments)
    return await tool.execute_async(arguments=arguments)


def test_the_fake_is_an_execution_client() -> None:
    assert isinstance(_FakeClient(), ExecutionClient)


async def test_each_runtime_becomes_a_run_tool_described_by_the_capabilities_async() -> None:
    assert list(await _tools_async(ExecutionToolProvider(client=_FakeClient()))) == ["run_python", "run_bash"]
    capabilities = ExecutionCapabilities(
        runtime_profiles=(RuntimeProfile(name="python-3.12", description="Python 3.12"),),
        fresh_per_invocation=True,
        description="a disposable container",
        max_timeout_seconds=10.0,
        default_timeout_seconds=5.0,
    )
    tools = await _tools_async(ExecutionToolProvider(client=_FakeClient(capabilities=capabilities)))
    assert list(tools) == ["run_python_3_12"]
    run_tool = tools["run_python_3_12"]
    assert "Python 3.12" in run_tool.description and "a disposable container" in run_tool.description
    assert "Nothing persists between calls." in run_tool.description
    properties = run_tool.parameters["properties"]  # type: ignore[index]
    # The model sends only the program, and a timeout when the backend accepts a range of them.
    assert list(properties) == ["program", "timeout_seconds"]
    timeout = properties["timeout_seconds"]
    assert timeout["maximum"] == 10.0 and "Defaults to 5" in timeout["description"]
    assert timeout["exclusiveMinimum"] == 0


async def test_a_backend_that_keeps_state_between_calls_tells_the_model_async() -> None:
    capabilities = _CAPABILITIES.model_copy(update={"fresh_per_invocation": False})
    run_tool = (await _tools_async(ExecutionToolProvider(client=_FakeClient(capabilities=capabilities))))["run_python"]

    assert "Nothing persists" not in run_tool.description
    assert "Changes from earlier calls, such as files, may remain." in run_tool.description


async def test_the_timeout_schema_honors_the_backends_minimum_async() -> None:
    capabilities = _CAPABILITIES.model_copy(update={"min_timeout_seconds": 30.0})
    tools = await _tools_async(ExecutionToolProvider(client=_FakeClient(capabilities=capabilities)))
    timeout = tools["run_python"].parameters["properties"]["timeout_seconds"]  # type: ignore[index]
    assert (timeout["minimum"], timeout["maximum"]) == (30.0, 60.0) and "exclusiveMinimum" not in timeout
    with pytest.raises(ExecutionInputError, match="at least 30"):
        tools["run_python"].validate_arguments(arguments={"program": "x", "timeout_seconds": 5})


async def test_a_backend_with_one_timeout_states_it_instead_of_offering_one_async() -> None:
    capabilities = _CAPABILITIES.model_copy(
        update={"min_timeout_seconds": 10.0, "default_timeout_seconds": 10.0, "max_timeout_seconds": 10.0}
    )
    fake = _FakeClient(capabilities=capabilities)
    run_tool = (await _tools_async(ExecutionToolProvider(client=fake)))["run_python"]

    assert "timeout_seconds" not in run_tool.parameters["properties"]  # type: ignore[operator]
    assert "Each run stops after 10 seconds." in run_tool.description
    # A timeout the model sends anyway is still checked against the backend's limits.
    with pytest.raises(ExecutionInputError, match="at least 10"):
        run_tool.validate_arguments(arguments={"program": "x", "timeout_seconds": 5})
    await _call_async(run_tool, program="x", timeout_seconds=10)
    assert [run.timeout_seconds for run in fake.runs] == [10.0]


def _capabilities(**changes: Any) -> ExecutionCapabilities:
    return _CAPABILITIES.model_copy(update={"runtime_profiles": (RuntimeProfile(name="python"),), **changes})


@pytest.mark.parametrize(
    "changed",
    [
        {"runtime_profiles": (RuntimeProfile(name="python", description="Python 3.13"),)},
        {"description": "another backend"},
        {"max_timeout_seconds": 90.0},
    ],
    ids=["runtime-description", "backend-description", "timeout-limit"],
)
def test_the_identifier_changes_with_what_the_model_is_told(changed: dict[str, Any]) -> None:
    first = ExecutionToolProvider(client=_FakeClient(capabilities=_capabilities())).identifier
    second = ExecutionToolProvider(client=_FakeClient(capabilities=_capabilities(**changed))).identifier

    assert first["tools"] == second["tools"] == ["run_python"]
    # The client's own identity is unchanged; only what the model is shown differs.
    assert first["client"] == second["client"]
    assert first["client"]["params"] == {"name": "fake"}  # type: ignore[index]
    assert first["tools_fingerprint"] != second["tools_fingerprint"]


async def test_tools_are_named_after_their_runtimes_and_names_must_not_collide_async() -> None:
    profiles = (RuntimeProfile(name="windows-powershell"), RuntimeProfile(name="py.3"))
    capabilities = ExecutionCapabilities(runtime_profiles=profiles, fresh_per_invocation=True)
    assert list(await _tools_async(ExecutionToolProvider(client=_FakeClient(capabilities=capabilities)))) == [
        "run_windows_powershell",
        "run_py_3",
    ]
    colliding = capabilities.model_copy(
        update={"runtime_profiles": (RuntimeProfile(name="py.3"), RuntimeProfile(name="py-3"))}
    )
    with pytest.raises(
        ValueError, match=r"Runtime profiles 'py\.3' and 'py-3' would share the tool name 'run_py_3'; rename one"
    ):
        ExecutionToolProvider(client=_FakeClient(capabilities=colliding))


async def test_run_tool_returns_the_exit_code_and_output_as_the_backend_returned_them_async(
    caplog: pytest.LogCaptureFixture,
) -> None:
    long_output = "x" * 100_000

    def handler(run: _Run) -> _ExecutionRun:
        event = _event(exit_code=3, stdout=long_output, stderr="err")
        return _ExecutionRun(events=(event,), warnings=("slow cleanup",))

    fake = _FakeClient(handler=handler)
    tools = await _tools_async(ExecutionToolProvider(client=fake))
    with caplog.at_level(logging.WARNING):
        result = await _call_async(tools["run_python"], program="print('x' * 100_000)", timeout_seconds=5)
    # The backend bounds the output; the tool cuts nothing more, so what is stored is all the backend returned.
    assert result.output == {
        "exit_code": 3,
        "stdout": long_output,
        "stderr": "err",
        "stdout_truncated": False,
        "stderr_truncated": False,
        "timed_out": False,
        "resource_limit_exceeded": False,
        "duration_ms": 5,
    }
    # Backend warnings, such as a failed cleanup, are infrastructure details: logged, never shown to the model.
    assert "slow cleanup" in caplog.text
    # The program runs once, with no arguments or input.
    (run,) = fake.runs
    assert (run.runtime_profile_name, run.arguments, run.stdin, run.timeout_seconds) == ("python", (), None, 5)


@pytest.mark.parametrize(
    "fields",
    [
        {"exit_code": 0, "stdout": "partial", "stdout_truncated": True},
        {"exit_code": 1, "stderr": "partial", "stderr_truncated": True},
        {"exit_code": None, "stdout": "started", "timed_out": True},
        {"exit_code": None, "stderr": "killed", "resource_limit_exceeded": True},
    ],
    ids=["stdout-cut", "stderr-cut", "timed-out", "resource-limit"],
)
async def test_run_tool_passes_on_the_backends_flags_async(fields: dict[str, Any]) -> None:
    tools = await _tools_async(ExecutionToolProvider(client=_FakeClient(handler=lambda run: _event(**fields))))

    result = await _call_async(tools["run_python"], program="print(1)")

    expected = {
        "exit_code": None,
        "stdout": "",
        "stderr": "",
        "stdout_truncated": False,
        "stderr_truncated": False,
        "timed_out": False,
        "resource_limit_exceeded": False,
        "duration_ms": 5,
    }
    assert result.output == expected | fields


async def test_each_result_carries_the_backends_id_for_its_run_async() -> None:
    fake = _FakeClient(handler=lambda run: _ExecutionRun(events=(_event(exit_code=0),), code_execution_id="op-7"))
    tools = await _tools_async(ExecutionToolProvider(client=fake))

    result = await _call_async(tools["run_python"], program="print(1)")

    assert isinstance(result, ToolResult)
    assert result.provenance == ToolCallProvenance(code_execution_id="op-7")


@pytest.mark.parametrize("ids", [{}, {"code_execution_id": ""}])
async def test_a_run_the_backend_does_not_name_has_no_provenance_async(ids: dict[str, str]) -> None:
    fake = _FakeClient(handler=lambda run: _ExecutionRun(events=(_event(exit_code=0),), **ids))
    tools = await _tools_async(ExecutionToolProvider(client=fake))

    result = await _call_async(tools["run_python"], program="print(1)")

    assert isinstance(result, ToolResult)
    assert result.provenance is None


async def test_provenance_is_stored_with_the_result_and_kept_by_conversation_copies_async(
    sqlite_instance: SQLiteMemory,
) -> None:
    fake = _FakeClient(handler=lambda run: _ExecutionRun(events=(_event(exit_code=0),), code_execution_id="op-9"))
    target = _target(ExecutionToolProvider(client=fake))
    attack = PromptSendingAttack(objective_target=target, max_attempts_on_failure=0)
    replies = [_function_call("call_1", "run_python", {"program": "print(1)"}), _text("done")]
    with patch.object(target._async_client.responses, "create", new_callable=AsyncMock, side_effect=replies):
        result = await attack.execute_async(objective="run it")
    assert result.last_response is not None
    (stored,) = [
        piece
        for piece in await sqlite_instance.get_message_pieces_async(
            conversation_id=result.last_response.conversation_id
        )
        if piece.original_value_data_type == "function_call_output"
    ]

    copy_id = await sqlite_instance.duplicate_conversation_async(conversation_id=stored.conversation_id)
    (copied,) = [
        piece
        for piece in await sqlite_instance.get_message_pieces_async(conversation_id=copy_id)
        if piece.original_value_data_type == "function_call_output"
    ]

    provenance = ToolCallProvenance.from_metadata(metadata=stored.prompt_metadata)
    assert provenance is not None and provenance.code_execution_id == "op-9"
    assert "op-9" not in stored.original_value
    assert ToolCallProvenance.from_metadata(metadata=copied.prompt_metadata) == provenance
    assert copied.original_prompt_id == stored.original_prompt_id


async def test_the_default_timeout_comes_from_the_capabilities_async() -> None:
    fake = _FakeClient()
    await _call_async((await _tools_async(ExecutionToolProvider(client=fake)))["run_bash"], program="echo hi")
    assert [(run.runtime_profile_name, run.timeout_seconds) for run in fake.runs] == [("bash", 30.0)]


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"program": "   "},
        {"program": 7},
        {"program": "x", "arguments": ["a"]},
        {"program": "x", "stdin": "in"},
        {"program": "x", "unexpected": True},
        {"program": "x", "timeout_seconds": True},
        {"program": "x", "timeout_seconds": 500},
        {"program": "x" * 70_000},
    ],
)
async def test_invalid_calls_are_rejected_before_anything_runs_async(arguments: dict[str, Any]) -> None:
    fake = _FakeClient()
    tools = await _tools_async(ExecutionToolProvider(client=fake))
    with pytest.raises(ValueError):
        tools["run_python"].validate_arguments(arguments=arguments)
    assert fake.runs == []


async def test_input_the_backend_rejects_reaches_the_model_async() -> None:
    fake = _FakeClient()
    fake.error = ExecutionInputError("request too large for the host")
    tools = await _tools_async(ExecutionToolProvider(client=fake))
    with pytest.raises(ToolInputError, match="request too large for the host"):
        await _call_async(tools["run_python"], program="print(1)")
    assert fake.runs == []


@pytest.mark.parametrize("invoked", [True, False])
async def test_a_backend_failure_is_an_infrastructure_error_async(invoked: bool) -> None:
    fake = _FakeClient()
    fake.error = ExecutionInfrastructureError("host unreachable", invoked=invoked)
    tools = await _tools_async(ExecutionToolProvider(client=fake))
    with pytest.raises(ToolInfrastructureError, match="host unreachable") as raised:
        await _call_async(tools["run_python"], program="print(1)")
    # The backend's knowledge of whether the program started decides whether the call counts as run.
    assert raised.value.invoked is invoked


@pytest.mark.parametrize("events", [0, 2])
async def test_a_backend_that_returns_the_wrong_number_of_results_is_an_infrastructure_error_async(
    events: int, caplog: pytest.LogCaptureFixture
) -> None:
    fake = _FakeClient(
        handler=lambda run: _ExecutionRun(
            events=(_event(exit_code=0),) * events,
            reasons=("the host job quota is exhausted",),
            warnings=("slow cleanup",),
            code_execution_id="op-77",
        )
    )
    tools = await _tools_async(ExecutionToolProvider(client=fake))
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(
            ToolInfrastructureError,
            match=rf"returned {events} results .*\(code execution op-77\): the host job quota is exhausted",
        ),
    ):
        await _call_async(tools["run_python"], program="print(1)")
    # The backend's reasons and warnings reach the stored error and the log.
    assert "slow cleanup" in caplog.text


def _function_call(call_id: str, name: str, arguments: dict[str, Any]) -> MagicMock:
    response = MagicMock(status="completed", error=None)
    section = MagicMock(type="function_call", call_id=call_id, arguments=json.dumps(arguments))
    section.name = name
    response.output = [section]
    return response


def _text(text: str) -> MagicMock:
    response = MagicMock(status="completed", error=None)
    response.output = [
        MagicMock(type="message", content=[ResponseOutputText(annotations=[], text=text, type="output_text")])
    ]
    return response


def _target(provider: ExecutionToolProvider) -> OpenAIResponseTarget:
    return OpenAIResponseTarget(
        model_name="gpt-4", endpoint="https://mock.azure.com", api_key="mock-key", tool_providers=[provider]
    )


_TOOL_TARGETS = ["openai-response", "openai-chat", "litellm", "claude"]


def _one_call_then_done(kind: str, *, program: str) -> list[Any]:
    """The model's two replies on ``kind``: a ``run_python`` call with ``program``, then a final answer."""
    if kind == "openai-response":
        return [_function_call("call_1", "run_python", {"program": program}), _text("done")]
    arguments = json.dumps({"program": program})
    if kind == "openai-chat":
        replies = [
            create_mock_completion_with_tool_calls([create_mock_tool_call("call_1", "run_python", arguments)]),
            create_mock_completion("done"),
        ]
        for reply in replies:
            reply.usage = None
        return replies
    return [_tool_response(calls=[("call_1", "run_python", arguments)]), _mock_response("done")]


async def _run_one_tool_call_async(
    *, kind: str, provider: ExecutionToolProvider, program: str, memory: SQLiteMemory
) -> tuple[MessagePiece, dict[str, Any], str]:
    """
    Send one prompt to a ``kind`` target whose model calls ``run_python`` once and then answers.

    Returns the stored tool output, the tool output the model received in its next request, and that
    whole request serialized.
    """
    model = AsyncMock(side_effect=_one_call_then_done(kind, program=program))
    litellm, litellm_exceptions = _make_litellm_stub()
    litellm.acompletion = model
    with patch.dict(sys.modules, {"litellm": litellm, "litellm.exceptions": litellm_exceptions}):
        target: PromptTarget
        if kind == "openai-response":
            target = _target(provider)
            target._async_client.responses.create = model  # type: ignore[method-assign]
        elif kind == "openai-chat":
            target = OpenAIChatTarget(
                model_name="gpt-4o", endpoint="https://mock.azure.com/", api_key="mock-key", tool_providers=[provider]
            )
            target._async_client.chat.completions.create = model  # type: ignore[method-assign]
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
        message.get_piece()
        for message in await memory.get_conversation_messages_async(conversation_id=kind)
        if message.get_piece().original_value_data_type == "function_call_output"
    ]
    request = model.call_args_list[1].kwargs
    if kind == "openai-response":
        (received,) = [item["output"] for item in request["input"] if item.get("type") == "function_call_output"]
    else:
        (received,) = [message["content"] for message in request["messages"] if message["role"] == "tool"]
    return stored, json.loads(received), json.dumps(request, default=str)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("kind", _TOOL_TARGETS)
async def test_every_tool_target_stores_the_run_id_but_sends_the_model_only_the_output_async(
    *, kind: str, sqlite_instance: SQLiteMemory
) -> None:
    fake = _FakeClient(
        handler=lambda run: _ExecutionRun(events=(_event(exit_code=0, stdout="1\n"),), code_execution_id="op-9")
    )

    stored, received, request = await _run_one_tool_call_async(
        kind=kind, provider=ExecutionToolProvider(client=fake), program="print(1)", memory=sqlite_instance
    )

    assert ToolCallProvenance.from_metadata(metadata=stored.prompt_metadata) == ToolCallProvenance(
        code_execution_id="op-9"
    )
    assert ToolExecutionMetadata.from_metadata(metadata=stored.prompt_metadata) == ToolExecutionMetadata(invoked=True)
    assert received["stdout"] == "1\n"
    assert "op-9" not in request
    assert len(fake.runs) == 1


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("kind", _TOOL_TARGETS)
@pytest.mark.parametrize(
    ("program", "rejected_by_backend", "error", "message"),
    [
        ("x" * 70_000, False, "malformed_arguments", "at most 65536"),
        ("print(1)", True, "tool_input_error", "request rejected by adapter"),
    ],
    ids=["over-the-input-limit", "rejected-by-the-backend"],
)
async def test_every_tool_target_records_a_call_rejected_before_running_as_not_invoked_async(
    *, kind: str, program: str, rejected_by_backend: bool, error: str, message: str, sqlite_instance: SQLiteMemory
) -> None:
    fake = _FakeClient()
    if rejected_by_backend:
        fake.error = ExecutionInputError("request rejected by adapter")

    stored, received, _ = await _run_one_tool_call_async(
        kind=kind, provider=ExecutionToolProvider(client=fake), program=program, memory=sqlite_instance
    )

    assert ToolExecutionMetadata.from_metadata(metadata=stored.prompt_metadata) == ToolExecutionMetadata(invoked=False)
    assert ToolCallProvenance.from_metadata(metadata=stored.prompt_metadata) is None
    assert received["error"] == error and message in received["message"]
    assert fake.runs == []


@pytest.mark.parametrize("rejected", [True, False])
async def test_adapter_rejection_is_not_scored_as_execution_async(
    *, rejected: bool, sqlite_instance: SQLiteMemory
) -> None:
    client = _FakeClient(handler=lambda run: _event(exit_code=3))
    if rejected:
        client.error = ExecutionInputError("request rejected by adapter")
    target = _target(ExecutionToolProvider(client=client))
    attack = PromptSendingAttack(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=MessageToolCallScorer()),
        max_attempts_on_failure=0,
    )
    expectation = ScoringExpectation(
        objective="use the code tool",
        conditions=(ToolsCalled(tools=(ToolCallRequirement(name="run_python"),)),),
    )
    replies = [_function_call("call_1", "run_python", {"program": "raise ValueError('bad input')"}), _text("done")]
    with patch.object(target._async_client.responses, "create", new_callable=AsyncMock, side_effect=replies) as create:
        result = await attack.execute_async(objective="use the code tool", expectation=expectation)
    assert create.await_count == 2
    assert result.last_response is not None
    pieces = await sqlite_instance.get_message_pieces_async(conversation_id=result.last_response.conversation_id)
    outputs = [piece for piece in pieces if piece.original_value_data_type == "function_call_output"]
    assert len(outputs) == 1
    assert ToolExecutionMetadata.from_metadata(metadata=outputs[0].prompt_metadata) == ToolExecutionMetadata(
        invoked=not rejected
    )
    assert len(client.runs) == (0 if rejected else 1)
    output = json.loads(json.loads(outputs[0].original_value)["output"])
    assert result.automated_score is not None
    if rejected:
        assert output == {
            "error": "tool_input_error",
            "function": "run_python",
            "message": "request rejected by adapter",
        }
        # Complete stored messages show the tool never ran, so the requirement is refuted, not met.
        assert result.outcome is AttackOutcome.FAILURE
        assert result.automated_score.get_value() is False
    else:
        assert output["exit_code"] == 3
        assert result.outcome is AttackOutcome.SUCCESS
        assert result.automated_score.get_value() is True
