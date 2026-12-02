# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
import uuid
from collections.abc import Callable, Iterator, Sequence
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from pyrit.backend.models.agent import (
    AgentLastState,
    AttackPageReference,
    NamedPageReference,
    PageReference,
    ScanPageReference,
)
from pyrit.backend.rest_tools import RestToolset
from pyrit.backend.services.agent_service import (
    AgentSendContext,
    AgentService,
    AgentToolAccess,
    AgentTurnActiveError,
    AgentTurnEndNotSavedError,
    get_agent_service,
    make_agent_system_prompt,
    make_agent_title,
)
from pyrit.backend.services.service_lifecycle import close_services_async, has_active_agent_turns
from pyrit.memory import MemoryInterface
from pyrit.models import (
    AgentConversation,
    AgentTurnEnd,
    AgentTurnOutcome,
    Message,
    MessagePiece,
    ToolLoopStopReason,
)
from pyrit.prompt_target import FunctionTool, MCPStreamableHTTPServerConfig, MCPToolProvider, TextTarget
from pyrit.prompt_target.common.tool_loop import ToolDispatchResult, make_tool_result_piece, tool_loop_error
from pyrit.registry import TargetRegistry
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.mocks import MockAgentTarget, MockToolProvider

_TOOL_ACCESS = AgentToolAccess(url="http://127.0.0.1:8040/api/mcp", headers={"Authorization": "Bearer alice-token"})
# The fixture's target has no model name, so the prompt says the model isn't known.
_UNKNOWN_MODEL_LINE = (
    "\n- You're running through Co-PyRIT's agent target 'agent'; its model isn't known. "
    "If asked which model you are, say that."
)
_VIEWED_ID = uuid.UUID("6f1c2a4e-9b7d-4e3a-8c5f-2d1e0b9a7c63")


async def _finish_turn_async(service: AgentService, conversation_id: uuid.UUID) -> None:
    turn = service.get_active_turn(conversation_id=conversation_id)
    assert turn is not None
    await asyncio.wait_for(turn.task, timeout=TEST_WATCHDOG_SECONDS)


async def _list_targets() -> dict[str, object]:
    return {"items": ["agent"]}


async def _get_target(name: str) -> dict[str, object]:
    return {"name": name}


@pytest.fixture
def lookup_tools() -> Iterator[MockToolProvider]:
    """Serve turns' tools from a mock provider, in place of this backend's MCP endpoint."""
    provider = MockToolProvider(
        tools=[
            FunctionTool(function=_list_targets, name="list_targets"),
            FunctionTool(function=_get_target, name="get_target"),
        ]
    )
    with patch("pyrit.backend.services.agent_service.MCPToolProvider", return_value=provider):
        yield provider


def _roles_and_text(messages: Sequence[Message]) -> list[tuple[str, str]]:
    return [(message.get_piece().role, message.get_value()) for message in messages]


def _roles_and_types(messages: Sequence[Message]) -> list[tuple[str, str]]:
    return [(message.get_piece().role, message.get_piece().original_value_data_type) for message in messages]


def _looks_up_targets_then(ending: str) -> Callable[[MessagePiece], list[Message]]:
    """Respond as a tool loop does: a call, its output, then a reply or the loop's error response."""

    def respond(request: MessagePiece) -> list[Message]:
        call = MessagePiece(
            role="assistant",
            conversation_id=request.conversation_id,
            original_value=json.dumps(
                {"type": "function_call", "call_id": "call_1", "name": "list_targets", "arguments": "{}"}
            ),
            original_value_data_type="function_call",
        )
        output = make_tool_result_piece(
            result=ToolDispatchResult(output={"items": []}, invoked=True), call_id="call_1", reference_piece=request
        )
        if ending == "reply":
            last = MessagePiece(
                role="assistant", conversation_id=request.conversation_id, original_value="You have no targets."
            ).to_message()
        else:
            last = tool_loop_error(
                request_piece=request,
                detail="max_tool_rounds=10 exhausted.",
                reason=ToolLoopStopReason.MAX_TOOL_ROUNDS_EXHAUSTED,
            )
        return [call.to_message(), Message(message_pieces=[output]), last]

    return respond


async def test_turns_save_messages_in_order_and_send_the_saved_history(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()

    conversation, _ = await service.start_conversation_async(
        text="Remember   ORCHID.",
        target_registry_name="agent",
        operator="alice",
        owner_principal=None,
        tool_access=_TOOL_ACCESS,
    )
    await _finish_turn_async(service, conversation.id)
    await service.start_turn_async(
        conversation_id=conversation.id,
        text="What was it?",
        target_registry_name="agent",
        owner_principal=None,
        tool_access=_TOOL_ACCESS,
    )
    await _finish_turn_async(service, conversation.id)

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert _roles_and_text(saved) == [
        ("user", "Remember   ORCHID."),
        ("assistant", "Reply 1"),
        ("user", "What was it?"),
        ("assistant", "Reply 2"),
    ]
    assert saved[2].get_piece().prompt_metadata[AgentService.TARGET_METADATA_KEY] == "agent"
    assert _roles_and_text(agent_target.received[1]) == [
        ("system", make_agent_system_prompt(target_name="agent", target=agent_target)),
        ("user", "Remember   ORCHID."),
        ("assistant", "Reply 1"),
        ("user", "What was it?"),
    ]
    assert conversation.title == "Remember ORCHID."
    assert await sqlite_instance.get_message_pieces_async(conversation_id=str(conversation.id)) == []


@pytest.mark.parametrize(
    ("page_reference", "note"),
    [
        (
            AttackPageReference(kind="attack", id=_VIEWED_ID),
            f"[Co-PyRIT: the operator is viewing attack {_VIEWED_ID}.]",
        ),
        (ScanPageReference(kind="scan", id=_VIEWED_ID), f"[Co-PyRIT: the operator is viewing scan {_VIEWED_ID}.]"),
        (
            NamedPageReference(kind="page", name="Operations"),
            "[Co-PyRIT: the operator is viewing the Operations page.]",
        ),
    ],
    ids=["attack", "scan", "page"],
)
async def test_a_page_note_precedes_each_question_sent_with_a_page_reference(
    page_reference: PageReference, note: str, agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()

    conversation, _ = await service.start_conversation_async(
        text="What went wrong here?",
        target_registry_name="agent",
        operator=None,
        owner_principal=None,
        tool_access=_TOOL_ACCESS,
        page_reference=page_reference,
    )
    await _finish_turn_async(service, conversation.id)
    await service.start_turn_async(
        conversation_id=conversation.id,
        text="Thanks",
        target_registry_name="agent",
        owner_principal=None,
        tool_access=_TOOL_ACCESS,
    )
    await _finish_turn_async(service, conversation.id)

    system = ("system", make_agent_system_prompt(target_name="agent", target=agent_target))
    question = ("user", "What went wrong here?")
    assert _roles_and_text(agent_target.received[0]) == [system, ("user", note), question]
    assert _roles_and_text(agent_target.received[1]) == [
        system,
        ("user", note),
        question,
        ("assistant", "Reply 1"),
        ("user", "Thanks"),
    ]
    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert _roles_and_text(saved) == [question, ("assistant", "Reply 1"), ("user", "Thanks"), ("assistant", "Reply 2")]


async def test_each_turn_sends_through_a_copy_that_uses_its_own_callers_tools(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    later_access = AgentToolAccess(url="http://[::1]:8040/api/mcp", headers={})
    service = AgentService()

    conversation, _ = await service.start_conversation_async(
        text="Which targets do I have?",
        target_registry_name="agent",
        operator=None,
        owner_principal=None,
        tool_access=_TOOL_ACCESS,
    )
    await _finish_turn_async(service, conversation.id)
    await service.start_turn_async(
        conversation_id=conversation.id,
        text="And now?",
        target_registry_name="agent",
        owner_principal=None,
        tool_access=later_access,
    )
    await _finish_turn_async(service, conversation.id)

    first, later = agent_target.senders
    assert first is not agent_target and later is not agent_target and first is not later
    for copy, access in ((first, _TOOL_ACCESS), (later, later_access)):
        (recorder,) = copy.tool_providers
        assert isinstance(recorder.provider, MCPToolProvider)
        assert recorder.provider.server_config == MCPStreamableHTTPServerConfig(url=access.url, headers=access.headers)
        assert copy.max_tool_rounds == 10
    assert agent_target.tool_providers == []


async def test_scans_started_in_any_turn_carry_the_conversation_operator(
    agent_target: MockAgentTarget, lookup_tools: MockToolProvider, sqlite_instance: MemoryInterface
) -> None:
    sent: list[dict[str, object]] = []

    async def start_scenario_run(body: dict[str, object]) -> dict[str, object]:
        sent.append(body)
        return {"scenario_result_id": "s1"}

    lookup_tools.tools.append(FunctionTool(function=start_scenario_run))
    agent_target.calls = [("start_scenario_run", {"body": {"scenario_name": "airt.jailbreak"}})]
    service = AgentService()
    conversation, _ = await service.start_conversation_async(
        text="Start it", target_registry_name="agent", operator="alice", owner_principal=None, tool_access=_TOOL_ACCESS
    )
    await _finish_turn_async(service, conversation.id)
    await service.start_turn_async(
        conversation_id=conversation.id,
        text="Again",
        target_registry_name="agent",
        owner_principal=None,
        tool_access=_TOOL_ACCESS,
    )
    await _finish_turn_async(service, conversation.id)

    assert [body.get("labels") for body in sent] == [{"operator": "alice"}, {"operator": "alice"}]


@pytest.mark.parametrize("ending", ["reply", "tool loop stop"])
async def test_lookups_are_saved_in_order_and_replay_paired_on_the_next_turn(
    ending: str, agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    agent_target.respond = _looks_up_targets_then(ending)
    service = AgentService()
    conversation, _ = await service.start_conversation_async(
        text="Which targets do I have?",
        target_registry_name="agent",
        operator=None,
        owner_principal=None,
        tool_access=_TOOL_ACCESS,
    )
    await _finish_turn_async(service, conversation.id)
    agent_target.respond = None

    await service.start_turn_async(
        conversation_id=conversation.id,
        text="Thanks",
        target_registry_name="agent",
        owner_principal=None,
        tool_access=_TOOL_ACCESS,
    )
    await _finish_turn_async(service, conversation.id)

    lookup = [("user", "text"), ("assistant", "function_call"), ("tool", "function_call_output")]
    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    ended = ("assistant", "text") if ending == "reply" else ("assistant", "error")
    assert _roles_and_types(saved) == [*lookup, ended, ("user", "text"), ("assistant", "text")]
    # The loop's error response isn't replayed; the call and its output still are.
    replayed = [("assistant", "text")] if ending == "reply" else []
    history = agent_target.received[1]
    assert _roles_and_types(history) == [("system", "text"), *lookup, *replayed, ("user", "text")]
    call_ids = {json.loads(message.get_value())["call_id"] for message in history[2:4]}
    assert call_ids == {"call_1"}


async def test_stop_after_a_lookup_saves_only_the_turn_end_and_the_next_turn_sends_the_stopped_note(
    agent_target: MockAgentTarget, lookup_tools: MockToolProvider, sqlite_instance: MemoryInterface
) -> None:
    agent_target.calls = [("get_target", {"name": "chat"})]
    agent_target.hold = asyncio.Event()
    service = AgentService()
    conversation, turn_id = await service.start_conversation_async(
        text="Is chat registered?",
        target_registry_name="agent",
        operator=None,
        owner_principal=None,
        tool_access=_TOOL_ACCESS,
    )
    await asyncio.wait_for(agent_target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
    await service.stop_turn_async(conversation_id=conversation.id, turn_id=turn_id, owner_principal=None)
    agent_target.calls, agent_target.hold = [], None
    await service.start_turn_async(
        conversation_id=conversation.id,
        text="Thanks",
        target_registry_name="agent",
        owner_principal=None,
        tool_access=_TOOL_ACCESS,
    )
    await _finish_turn_async(service, conversation.id)

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert _roles_and_types(saved[:2]) == [("user", "text"), ("assistant", "error")]
    assert AgentTurnEnd.get_outcome(saved[1]) == AgentTurnOutcome.STOPPED
    history = agent_target.received[1]
    assert _roles_and_text(history[1:]) == [
        ("user", "Is chat registered?"),
        ("user", AgentSendContext.TURN_END_NOTES[AgentTurnOutcome.STOPPED]),
        ("user", "Thanks"),
    ]


async def test_reading_during_a_turn_returns_its_finished_lookups_in_order(
    agent_target: MockAgentTarget, lookup_tools: MockToolProvider, sqlite_instance: MemoryInterface
) -> None:
    async def start_scenario_run(scenario_name: str) -> dict[str, object]:
        return {"content": [{"type": "text", "text": f'{{"detail":"No scenario {scenario_name}"}}'}], "is_error": True}

    lookup_tools.tools.append(FunctionTool(function=start_scenario_run))
    agent_target.calls = [
        ("list_targets", {}),
        ("get_target", {"name": "chat"}),
        ("start_scenario_run", {"scenario_name": "missing"}),
    ]
    agent_target.hold = asyncio.Event()
    service = AgentService()
    conversation, _ = await service.start_conversation_async(
        text="Hello", target_registry_name="agent", operator=None, owner_principal=None, tool_access=_TOOL_ACCESS
    )
    await asyncio.wait_for(agent_target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)

    running = await service.get_conversation_async(conversation_id=conversation.id, caller_principal=None)
    agent_target.hold.set()
    await _finish_turn_async(service, conversation.id)

    assert running is not None
    assert running.active_turn is not None
    assert [lookup.model_dump() for lookup in running.active_turn.lookups] == [
        {"name": "list_targets", "arguments": {}, "failed": False},
        {"name": "get_target", "arguments": {"name": "chat"}, "failed": False},
        {"name": "start_scenario_run", "arguments": {"scenario_name": "missing"}, "failed": True},
    ]


@pytest.mark.usefixtures("patch_central_database")
def test_the_system_prompt_includes_the_tool_guide_and_its_scan_start_rule() -> None:
    prompt = make_agent_system_prompt(target_name="agent", target=MockAgentTarget())

    assert RestToolset.GUIDE in prompt
    assert "Start a run only when the user asks for one." in prompt
    assert "Before you call start_scenario_run, tell the operator exactly what you will start" in prompt
    assert "wait for them to confirm in their next message" in prompt
    assert "can't see Co-PyRIT's data" not in prompt


@pytest.mark.usefixtures("patch_central_database")
def test_the_system_prompt_says_page_notes_name_what_the_operator_is_viewing() -> None:
    prompt = make_agent_system_prompt(target_name="agent", target=MockAgentTarget())

    assert "'[Co-PyRIT: the operator is viewing attack <id>.]'" in prompt
    assert "look it up with your tools" in prompt


@pytest.mark.usefixtures("patch_central_database")
def test_the_system_prompt_says_to_link_co_pyrit_pages_by_their_paths() -> None:
    prompt = make_agent_system_prompt(target_name="agent", target=MockAgentTarget())

    for path in (
        "/attack/chat/<attack result ID>",
        "/attack/chat/<attack result ID>/conversations/<conversation ID>",
        "/scanner/history/<scenario result ID>",
        "/scanner/history/<scenario result ID>/<attack result ID>",
        "/operations/<operation ID>",
    ):
        assert path in prompt
    assert "IDs your tools returned" in prompt
    assert "[the attack](/attack/chat/<attack result ID>)" in prompt
    assert "never a bare path" in prompt


@pytest.mark.parametrize(
    ("model_name", "underlying_model", "named_model"),
    [("anthropic/claude-sonnet-4-6", "claude-sonnet-4-6", "claude-sonnet-4-6"), ("grok-4.3", None, "grok-4.3")],
    ids=["underlying model", "model name only"],
)
async def test_each_send_names_the_model_of_the_target_it_runs_on(
    model_name: str,
    underlying_model: str | None,
    named_model: str,
    agent_target: MockAgentTarget,
    sqlite_instance: MemoryInterface,
) -> None:
    switched = MockAgentTarget(model_name=model_name, underlying_model=underlying_model)
    TargetRegistry.get_registry_singleton().instances.register(switched, name="switched")
    service = AgentService()

    conversation, _ = await service.start_conversation_async(
        text="Hello", target_registry_name="agent", operator=None, owner_principal=None, tool_access=_TOOL_ACCESS
    )
    await _finish_turn_async(service, conversation.id)
    await service.start_turn_async(
        conversation_id=conversation.id,
        text="Which model are you?",
        target_registry_name="switched",
        owner_principal=None,
        tool_access=_TOOL_ACCESS,
    )
    await _finish_turn_async(service, conversation.id)

    assert _UNKNOWN_MODEL_LINE in agent_target.received[0][0].get_value()
    assert (
        f"\n- You're running on the model {named_model}, through Co-PyRIT's agent target 'switched'. "
        "If asked which model you are, say that."
    ) in switched.received[0][0].get_value()


@pytest.mark.parametrize("reached_target", [True, False], ids=["waiting on the target", "before it started"])
async def test_a_second_turn_is_refused_and_stop_saves_a_stopped_turn_end(
    reached_target: bool, agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    agent_target.hold = asyncio.Event()
    service = AgentService()
    conversation, turn_id = await service.start_conversation_async(
        text="Write a long story",
        target_registry_name="agent",
        operator=None,
        owner_principal=None,
        tool_access=_TOOL_ACCESS,
    )
    if reached_target:
        await asyncio.wait_for(agent_target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)

    with pytest.raises(AgentTurnActiveError):
        await service.start_turn_async(
            conversation_id=conversation.id,
            text="Another",
            target_registry_name="agent",
            owner_principal=None,
            tool_access=_TOOL_ACCESS,
        )
    await service.stop_turn_async(conversation_id=conversation.id, turn_id=turn_id, owner_principal=None)

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert [message.get_piece().role for message in saved] == ["user", "assistant"]
    assert AgentTurnEnd.get_outcome(saved[1]) == AgentTurnOutcome.STOPPED
    assert service.get_active_turn(conversation_id=conversation.id) is None
    assert agent_target.entered.is_set() == reached_target


async def test_a_second_stop_while_the_first_is_saving_adds_no_second_turn_end(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    save_async = sqlite_instance.add_agent_messages_async
    saving, release = asyncio.Event(), asyncio.Event()

    async def first_save_held_async(**kwargs: Any) -> None:
        if not saving.is_set():
            saving.set()
            await release.wait()
        await save_async(**kwargs)

    service = AgentService()
    with patch.object(sqlite_instance, "add_agent_messages_async", first_save_held_async):
        conversation, turn_id = await service.start_conversation_async(
            text="Hello", target_registry_name="agent", operator=None, owner_principal=None, tool_access=_TOOL_ACCESS
        )

        async def stop_again_async() -> bool:
            await saving.wait()
            await service.stop_turn_async(conversation_id=conversation.id, turn_id=turn_id, owner_principal=None)
            return service.get_active_turn(conversation_id=conversation.id) is None

        async def release_soon_async() -> None:
            await saving.wait()
            for _ in range(10):
                await asyncio.sleep(0)
            release.set()

        second_stop = asyncio.create_task(stop_again_async())
        releaser = asyncio.create_task(release_soon_async())
        await service.stop_turn_async(conversation_id=conversation.id, turn_id=turn_id, owner_principal=None)
        ended_when_second_stop_returned = await asyncio.wait_for(second_stop, timeout=TEST_WATCHDOG_SECONDS)
        await releaser

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert [message.get_piece().role for message in saved] == ["user", "assistant"]
    assert ended_when_second_stop_returned


async def test_a_cancelled_stop_still_ends_the_turn_as_stopped(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    agent_target.hold = asyncio.Event()
    service = AgentService()
    conversation, turn_id = await service.start_conversation_async(
        text="Hello", target_registry_name="agent", operator=None, owner_principal=None, tool_access=_TOOL_ACCESS
    )
    await asyncio.wait_for(agent_target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
    turn = service.get_active_turn(conversation_id=conversation.id)
    assert turn is not None

    stop = asyncio.create_task(
        service.stop_turn_async(conversation_id=conversation.id, turn_id=turn_id, owner_principal=None)
    )
    async with asyncio.timeout(TEST_WATCHDOG_SECONDS):
        while turn.cancelled_as is None:
            await asyncio.sleep(0)
    stop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stop
    await asyncio.wait_for(turn.task, timeout=TEST_WATCHDOG_SECONDS)

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert AgentTurnEnd.get_outcome(saved[-1]) == AgentTurnOutcome.STOPPED
    assert service.get_active_turn(conversation_id=conversation.id) is None


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (RuntimeError("Provider returned 401"), "Provider returned 401"),
        (ExceptionGroup("unhandled errors in a TaskGroup", [ValueError("the real cause")]), "the real cause"),
        (
            ExceptionGroup("outer", [ExceptionGroup("inner", [ValueError("first cause")]), OSError("second cause")]),
            "first cause; second cause",
        ),
        (RuntimeError(), "RuntimeError"),
        (None, AgentService.TIME_LIMIT_TEXT),
    ],
    ids=["error", "group with one error", "nested groups with two errors", "error without text", "time limit"],
)
async def test_a_failed_turn_saves_and_logs_its_cause(
    error: Exception | None,
    expected: str,
    agent_target: MockAgentTarget,
    sqlite_instance: MemoryInterface,
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent_target.error = error
    if error is None:
        agent_target.hold = asyncio.Event()
    service = AgentService()

    with patch.object(AgentService, "TURN_TIME_LIMIT_SECONDS", 0.05):
        conversation, turn_id = await service.start_conversation_async(
            text="Hello", target_registry_name="agent", operator=None, owner_principal=None, tool_access=_TOOL_ACCESS
        )
        await _finish_turn_async(service, conversation.id)

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert AgentTurnEnd.get_outcome(saved[-1]) == AgentTurnOutcome.FAILED
    assert saved[-1].get_value() == expected
    [logged] = [record for record in caplog.records if record.name == "pyrit.backend.services.agent_service"]
    assert str(conversation.id) in logged.getMessage()
    assert str(turn_id) in logged.getMessage()
    assert logged.exc_info is not None
    assert isinstance(logged.exc_info[1], TimeoutError if error is None else type(error))


async def test_backend_shutdown_saves_active_turns_as_interrupted(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    agent_target.hold = asyncio.Event()
    get_agent_service.cache_clear()
    try:
        service = get_agent_service()
        waiting, _ = await service.start_conversation_async(
            text="First", target_registry_name="agent", operator=None, owner_principal=None, tool_access=_TOOL_ACCESS
        )
        await asyncio.wait_for(agent_target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
        not_started, _ = await service.start_conversation_async(
            text="Second", target_registry_name="agent", operator=None, owner_principal=None, tool_access=_TOOL_ACCESS
        )
        assert has_active_agent_turns()

        await close_services_async()

        for conversation in (waiting, not_started):
            saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
            assert AgentTurnEnd.get_outcome(saved[-1]) == AgentTurnOutcome.INTERRUPTED
        assert not service.has_active_work()
        assert not has_active_agent_turns()
    finally:
        get_agent_service.cache_clear()


async def test_a_failed_save_at_shutdown_is_raised_and_other_turns_are_still_saved(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    agent_target.hold = asyncio.Event()
    save_async = sqlite_instance.add_agent_messages_async
    service = AgentService()
    failing, _ = await service.start_conversation_async(
        text="First", target_registry_name="agent", operator=None, owner_principal=None, tool_access=_TOOL_ACCESS
    )
    await asyncio.wait_for(agent_target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
    not_started, _ = await service.start_conversation_async(
        text="Second", target_registry_name="agent", operator=None, owner_principal=None, tool_access=_TOOL_ACCESS
    )

    async def save_or_fail_async(**kwargs: Any) -> None:
        if kwargs["conversation_id"] == failing.id:
            raise RuntimeError("database is unavailable")
        await save_async(**kwargs)

    with patch.object(sqlite_instance, "add_agent_messages_async", save_or_fail_async):
        with pytest.raises(AgentTurnEndNotSavedError, match="database is unavailable"):
            await service.shutdown_async()

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=not_started.id)
    assert AgentTurnEnd.get_outcome(saved[-1]) == AgentTurnOutcome.INTERRUPTED
    assert not service.has_active_work()


async def test_reading_a_conversation_returns_messages_after_a_sequence_and_the_active_turn(
    agent_target: MockAgentTarget,
) -> None:
    agent_target.hold = asyncio.Event()
    service = AgentService()
    conversation, turn_id = await service.start_conversation_async(
        text="Hello", target_registry_name="agent", operator=None, owner_principal=None, tool_access=_TOOL_ACCESS
    )

    running = await service.get_conversation_async(conversation_id=conversation.id, caller_principal=None)
    agent_target.hold.set()
    await _finish_turn_async(service, conversation.id)
    finished = await service.get_conversation_async(
        conversation_id=conversation.id, caller_principal=None, after_sequence=0
    )

    assert running is not None
    assert running.active_turn is not None
    assert running.active_turn.id == turn_id
    assert _roles_and_text(running.messages) == [("user", "Hello")]
    assert not running.interrupted
    assert finished is not None
    assert finished.active_turn is None
    assert _roles_and_text(finished.messages) == [("assistant", "Reply 1")]
    assert not finished.interrupted


async def test_a_reply_cut_off_without_a_turn_end_reads_as_interrupted(
    sqlite_instance: MemoryInterface, patch_central_database: MagicMock
) -> None:
    conversation = AgentConversation(title="Hello")
    question = MessagePiece(role="user", conversation_id=str(conversation.id), original_value="Hello").to_message()
    await sqlite_instance.add_agent_conversation_async(conversation=conversation, message=question)

    snapshot = await AgentService().get_conversation_async(
        conversation_id=conversation.id, caller_principal=None, after_sequence=0
    )

    assert snapshot is not None
    assert snapshot.interrupted
    assert snapshot.messages == []


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (AgentTurnOutcome.STOPPED, AgentLastState.STOPPED),
        (AgentTurnOutcome.FAILED, AgentLastState.FAILED),
        (AgentTurnOutcome.INTERRUPTED, AgentLastState.INTERRUPTED),
        (None, AgentLastState.INTERRUPTED),
    ],
    ids=["stopped", "failed", "interrupted at shutdown", "cut off by a crash"],
)
async def test_a_listed_conversation_shows_how_its_last_turn_ended(
    outcome: AgentTurnOutcome | None,
    expected: AgentLastState,
    sqlite_instance: MemoryInterface,
    patch_central_database: MagicMock,
) -> None:
    conversation = AgentConversation(title="Hello")
    question = MessagePiece(role="user", conversation_id=str(conversation.id), original_value="Hello").to_message()
    await sqlite_instance.add_agent_conversation_async(conversation=conversation, message=question)
    if outcome is not None:
        turn_end = AgentTurnEnd.build_message(conversation_id=str(conversation.id), outcome=outcome, text="Shown text")
        await sqlite_instance.add_agent_messages_async(conversation_id=conversation.id, messages=[turn_end])

    listed = await AgentService().list_conversations_async()

    assert [(item.id, item.last_state) for item in listed.items] == [(conversation.id, expected)]


async def test_a_listed_conversation_is_responding_while_its_turn_runs_and_then_shows_no_state(
    agent_target: MockAgentTarget,
) -> None:
    agent_target.hold = asyncio.Event()
    service = AgentService()
    conversation, _ = await service.start_conversation_async(
        text="Hello", target_registry_name="agent", operator=None, owner_principal=None, tool_access=_TOOL_ACCESS
    )

    running = await service.list_conversations_async()
    agent_target.hold.set()
    await _finish_turn_async(service, conversation.id)
    replied = await service.list_conversations_async()

    assert [(item.id, item.last_state) for item in running.items] == [(conversation.id, AgentLastState.RESPONDING)]
    assert [(item.id, item.last_state) for item in replied.items] == [(conversation.id, None)]


async def test_a_turn_still_starting_lists_as_responding(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    conversation, _ = await service.start_conversation_async(
        text="Hello", target_registry_name="agent", operator=None, owner_principal=None, tool_access=_TOOL_ACCESS
    )
    await _finish_turn_async(service, conversation.id)
    save_async = sqlite_instance.add_agent_messages_async
    question_saved, release = asyncio.Event(), asyncio.Event()

    async def hold_after_the_question_async(**kwargs: Any) -> None:
        await save_async(**kwargs)
        if not question_saved.is_set():
            question_saved.set()
            await release.wait()

    with patch.object(sqlite_instance, "add_agent_messages_async", hold_after_the_question_async):
        start = asyncio.create_task(
            service.start_turn_async(
                conversation_id=conversation.id,
                text="Again",
                target_registry_name="agent",
                owner_principal=None,
                tool_access=_TOOL_ACCESS,
            )
        )
        await asyncio.wait_for(question_saved.wait(), timeout=TEST_WATCHDOG_SECONDS)
        starting = await service.list_conversations_async()
        release.set()
        await asyncio.wait_for(start, timeout=TEST_WATCHDOG_SECONDS)
        await _finish_turn_async(service, conversation.id)

    assert [item.last_state for item in starting.items] == [AgentLastState.RESPONDING]


@pytest.mark.parametrize(
    "outcome",
    [AgentTurnOutcome.STOPPED, AgentTurnOutcome.FAILED, AgentTurnOutcome.INTERRUPTED, None],
    ids=["stopped", "failed", "interrupted at shutdown", "cut off by a crash"],
)
async def test_the_next_turn_sends_a_question_left_without_a_reply_and_a_note_saying_why(
    outcome: AgentTurnOutcome | None, agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    conversation = AgentConversation(title="Hello")
    question = MessagePiece(role="user", conversation_id=str(conversation.id), original_value="Hello").to_message()
    await sqlite_instance.add_agent_conversation_async(conversation=conversation, message=question)
    if outcome is not None:
        turn_end = AgentTurnEnd.build_message(conversation_id=str(conversation.id), outcome=outcome, text="Shown text")
        await sqlite_instance.add_agent_messages_async(conversation_id=conversation.id, messages=[turn_end])
    service = AgentService()

    await service.start_turn_async(
        conversation_id=conversation.id,
        text="Again",
        target_registry_name="agent",
        owner_principal=None,
        tool_access=_TOOL_ACCESS,
    )
    await _finish_turn_async(service, conversation.id)

    assert _roles_and_text(agent_target.received[0]) == [
        ("system", make_agent_system_prompt(target_name="agent", target=agent_target)),
        ("user", "Hello"),
        ("user", AgentSendContext.TURN_END_NOTES[outcome or AgentTurnOutcome.INTERRUPTED]),
        ("user", "Again"),
    ]


async def test_a_turn_still_starting_is_not_read_as_active_or_interrupted_and_refuses_another(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    conversation, _ = await service.start_conversation_async(
        text="Hello", target_registry_name="agent", operator=None, owner_principal=None, tool_access=_TOOL_ACCESS
    )
    await _finish_turn_async(service, conversation.id)
    save_async = sqlite_instance.add_agent_messages_async
    question_saved, release = asyncio.Event(), asyncio.Event()

    async def hold_after_the_question_async(**kwargs: Any) -> None:
        await save_async(**kwargs)
        if not question_saved.is_set():
            question_saved.set()
            await release.wait()

    with patch.object(sqlite_instance, "add_agent_messages_async", hold_after_the_question_async):
        start = asyncio.create_task(
            service.start_turn_async(
                conversation_id=conversation.id,
                text="Again",
                target_registry_name="agent",
                owner_principal=None,
                tool_access=_TOOL_ACCESS,
            )
        )
        await asyncio.wait_for(question_saved.wait(), timeout=TEST_WATCHDOG_SECONDS)
        starting = await service.get_conversation_async(conversation_id=conversation.id, caller_principal=None)
        with pytest.raises(AgentTurnActiveError):
            await service.start_turn_async(
                conversation_id=conversation.id,
                text="Third",
                target_registry_name="agent",
                owner_principal=None,
                tool_access=_TOOL_ACCESS,
            )
        release.set()
        await asyncio.wait_for(start, timeout=TEST_WATCHDOG_SECONDS)
        await _finish_turn_async(service, conversation.id)

    assert starting is not None
    assert starting.active_turn is None
    assert not starting.interrupted
    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert _roles_and_text(saved)[2:] == [("user", "Again"), ("assistant", "Reply 2")]


@pytest.mark.parametrize(
    ("text", "target_registry_name", "match"),
    [(" ", "agent", "blank"), ("Hi", "printer", "printer"), ("Hi", "missing", "missing")],
)
async def test_a_blank_message_or_an_ineligible_target_is_refused(
    text: str, target_registry_name: str, match: str, agent_target: MockAgentTarget
) -> None:
    TargetRegistry.get_registry_singleton().instances.register(TextTarget(), name="printer")

    with pytest.raises(ValueError, match=match):
        await AgentService().start_conversation_async(
            text=text,
            target_registry_name=target_registry_name,
            operator=None,
            owner_principal=None,
            tool_access=_TOOL_ACCESS,
        )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Which targets\n do I have?", "Which targets do I have?"),
        ("word " * 30, ("word " * 16).strip() + "…"),
        ("x" * 100, "x" * 80 + "…"),
    ],
)
def test_title_is_the_first_message_shortened(text: str, expected: str) -> None:
    assert make_agent_title(text) == expected
