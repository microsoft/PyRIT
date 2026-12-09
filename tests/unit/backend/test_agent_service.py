# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
import uuid
from collections.abc import Callable, Sequence
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from pyrit.backend.rest_tools import RestToolset
from pyrit.backend.services.agent_service import (
    AgentProposalStartedError,
    AgentScanStartError,
    AgentScanStartNotRecordedError,
    AgentService,
    AgentTurnActiveError,
    AgentTurnEndNotSavedError,
    get_agent_service,
    make_agent_system_prompt,
    make_agent_title,
)
from pyrit.backend.services.service_lifecycle import close_services_async, has_active_agent_turns
from pyrit.memory import MemoryInterface
from pyrit.models import (
    CoPyRITAgentConversation,
    CoPyRITAgentLookup,
    CoPyRITAgentMessageContext,
    CoPyRITAgentTurnEnd,
    CoPyRITAgentTurnOutcome,
    CoPyRITAttackPageReference,
    CoPyRITNamedPageReference,
    CoPyRITPageReference,
    CoPyRITProposalStart,
    CoPyRITScanPageReference,
    Message,
    MessagePiece,
    ToolLoopStopReason,
    construct_response_from_request,
)
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.prompt_target.common.tool_loop import tool_loop_error
from pyrit.registry import TargetRegistry
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.backend.mocks import MockRestToolset, save_agent_conversation_async
from unit.mocks import MockAgentTarget

_AUTHORIZATION = "Bearer alice-token"
# The fixture's target has no model name, so the prompt says the model isn't known.
_UNKNOWN_MODEL_LINE = (
    "\n- You're running through Co-PyRIT's agent target 'agent'; its model isn't known. "
    "If asked which model you are, say that."
)
_VIEWED_ID = uuid.UUID("6f1c2a4e-9b7d-4e3a-8c5f-2d1e0b9a7c63")


async def _start_async(
    service: AgentService,
    text: str = "Hello",
    *,
    target: str = "agent",
    operator: str | None = None,
    page_reference: CoPyRITPageReference | None = None,
    toolset: MockRestToolset | None = None,
) -> tuple[CoPyRITAgentConversation, uuid.UUID]:
    return await service.start_turn_async(
        conversation_id=None,
        text=text,
        target_registry_name=target,
        operator=operator,
        owner_principal=None,
        toolset=toolset or MockRestToolset(),
        authorization=_AUTHORIZATION,
        page_reference=page_reference,
    )


async def _continue_async(
    service: AgentService,
    conversation_id: uuid.UUID,
    text: str = "Again",
    *,
    target: str = "agent",
    toolset: MockRestToolset | None = None,
    authorization: str = _AUTHORIZATION,
) -> uuid.UUID:
    _, turn_id = await service.start_turn_async(
        conversation_id=conversation_id,
        text=text,
        target_registry_name=target,
        operator=None,
        owner_principal=None,
        toolset=toolset or MockRestToolset(),
        authorization=authorization,
    )
    return turn_id


async def _finish_turn_async(service: AgentService, conversation_id: uuid.UUID) -> None:
    turn = service.get_active_turn(conversation_id=conversation_id)
    assert turn is not None
    await asyncio.wait_for(turn.task, timeout=TEST_WATCHDOG_SECONDS)


@pytest.fixture
def lookup_tools() -> MockRestToolset:
    """This backend's REST tools, as turns call them."""
    return MockRestToolset(results={"list_targets": {"items": ["agent"]}, "get_target": {"name": "chat"}})


def _roles_and_text(messages: Sequence[Message]) -> list[tuple[str, str]]:
    return [(message.get_piece().role, message.get_value()) for message in messages]


def _roles_and_types(messages: Sequence[Message]) -> list[tuple[str, str]]:
    return [(message.get_piece().role, message.get_piece().original_value_data_type) for message in messages]


async def _saved_async(memory: MemoryInterface, conversation_id: uuid.UUID) -> list[Message]:
    return list(await memory.get_conversation_messages_async(conversation_id=str(conversation_id)))


def _question(conversation: CoPyRITAgentConversation, text: str = "Hello") -> Message:
    return CoPyRITAgentMessageContext(target_registry_name="agent").build_message(
        conversation_id=str(conversation.id), text=text
    )


async def test_turns_save_messages_in_order_and_send_the_saved_history(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()

    conversation, _ = await _start_async(service, "Remember   ORCHID.", operator="alice")
    await _finish_turn_async(service, conversation.id)
    await _continue_async(service, conversation.id, "What was it?")
    await _finish_turn_async(service, conversation.id)

    saved = await _saved_async(sqlite_instance, conversation.id)
    assert _roles_and_text(saved) == [
        ("user", "Remember   ORCHID."),
        ("assistant", "Reply 1"),
        ("user", "What was it?"),
        ("assistant", "Reply 2"),
    ]
    assert CoPyRITAgentMessageContext.from_message(saved[2]) == CoPyRITAgentMessageContext(target_registry_name="agent")
    assert _roles_and_text(agent_target.received[1]) == [
        ("system", make_agent_system_prompt(target_name="agent", target=agent_target)),
        ("user", "Remember   ORCHID."),
        ("assistant", "Reply 1"),
        ("user", "What was it?"),
    ]
    # The service saves each piece once; the sends save nothing.
    assert len(await sqlite_instance.get_message_pieces_async(conversation_id=str(conversation.id))) == 4


@pytest.mark.parametrize(
    ("page_reference", "note"),
    [
        (
            CoPyRITAttackPageReference(kind="attack", id=_VIEWED_ID),
            f"[Co-PyRIT: the operator is viewing attack {_VIEWED_ID}.]",
        ),
        (
            CoPyRITScanPageReference(kind="scan", id=_VIEWED_ID),
            f"[Co-PyRIT: the operator is viewing scan {_VIEWED_ID}.]",
        ),
        (
            CoPyRITNamedPageReference(kind="page", name="Operations"),
            "[Co-PyRIT: the operator is viewing the Operations page.]",
        ),
    ],
    ids=["attack", "scan", "page"],
)
async def test_a_page_note_precedes_each_question_sent_with_a_page_reference(
    page_reference: CoPyRITPageReference, note: str, agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    # Chat Completions targets copy the question's metadata, its page reference included, onto their reply.
    agent_target.respond = lambda request: [
        construct_response_from_request(request=request, response_text_pieces=["Ok"])
    ]
    service = AgentService()

    conversation, _ = await _start_async(service, "What went wrong here?", page_reference=page_reference)
    await _finish_turn_async(service, conversation.id)
    await _continue_async(service, conversation.id, "Thanks")
    await _finish_turn_async(service, conversation.id)

    system = ("system", make_agent_system_prompt(target_name="agent", target=agent_target))
    question = ("user", "What went wrong here?")
    assert _roles_and_text(agent_target.received[0]) == [system, ("user", note), question]
    assert _roles_and_text(agent_target.received[1]) == [
        system,
        ("user", note),
        question,
        ("assistant", "Ok"),
        ("user", "Thanks"),
    ]
    saved = await _saved_async(sqlite_instance, conversation.id)
    assert _roles_and_text(saved) == [question, ("assistant", "Ok"), ("user", "Thanks"), ("assistant", "Ok")]


async def test_each_turn_calls_its_tools_through_its_own_copy_as_its_caller(
    agent_target: MockAgentTarget, lookup_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    agent_target.calls = [("list_targets", {})]
    service = AgentService()

    conversation, _ = await _start_async(service, "Which targets?", toolset=lookup_tools)
    await _finish_turn_async(service, conversation.id)
    await _continue_async(service, conversation.id, "And now?", toolset=lookup_tools, authorization="Bearer later")
    await _finish_turn_async(service, conversation.id)

    first, later = agent_target.released
    assert first is not agent_target and later is not agent_target and first is not later
    assert agent_target.tool_providers == []
    assert [authorization for _, _, authorization in lookup_tools.calls] == [_AUTHORIZATION, "Bearer later"]


async def test_a_target_that_cant_be_copied_for_a_turn_refuses_the_message_and_saves_nothing(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    TargetRegistry.get_registry_singleton().instances.register(
        OpenAIChatTarget(
            model_name="gpt-4o",
            endpoint="https://example.test/v1",
            api_key="test-only-key",
            extra_body_parameters={"n": 2},
        ),
        name="several",
    )
    service = AgentService()

    with pytest.raises(ValueError, match="n=1"):
        await _start_async(service, "Hi", target="several")
    conversation, _ = await _start_async(service, "Hi")
    await _finish_turn_async(service, conversation.id)
    with pytest.raises(ValueError, match="n=1"):
        await _continue_async(service, conversation.id, "And now?", target="several")

    page = await sqlite_instance.get_copyrit_agent_conversations_async(limit=10)
    assert [saved.id for saved, _ in page] == [conversation.id]
    saved = await _saved_async(sqlite_instance, conversation.id)
    assert _roles_and_text(saved) == [("user", "Hi"), ("assistant", "Reply 1")]
    assert not service.has_active_work()


@pytest.mark.parametrize("ending", ["reply", "error", "stopped before it started"])
async def test_each_turn_releases_its_copy_once_it_ends(
    ending: str, agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    agent_target.error = RuntimeError("Provider returned 401") if ending == "error" else None
    service = AgentService()

    conversation, turn_id = await _start_async(service, "Hi")
    if ending == "stopped before it started":
        await service.stop_turn_async(conversation_id=conversation.id, turn_id=turn_id, owner_principal=None)
    else:
        await _finish_turn_async(service, conversation.id)

    assert len(agent_target.released) == 1
    assert agent_target.released[0] is not agent_target


async def test_a_turn_whose_question_cant_be_saved_releases_its_copy_without_hiding_why(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()

    with (
        patch.object(
            MockAgentTarget, "cleanup_target_async", side_effect=RuntimeError("client already closed")
        ) as release,
        patch.object(sqlite_instance, "add_message_to_memory_async", side_effect=RuntimeError("database is locked")),
        pytest.raises(RuntimeError, match="database is locked"),
    ):
        await _start_async(service, "Hi")

    release.assert_awaited_once()
    assert agent_target.received == []
    assert not service.has_active_work()
    assert await sqlite_instance.get_copyrit_agent_conversations_async(limit=10) == []


@pytest.mark.parametrize(
    ("ending", "outcome", "lookups_failed"),
    [
        ("stopped", CoPyRITAgentTurnOutcome.STOPPED, [False, False]),
        ("stopped during a lookup", CoPyRITAgentTurnOutcome.STOPPED, [True]),
        ("time limit", CoPyRITAgentTurnOutcome.FAILED, [False, False]),
        ("error", CoPyRITAgentTurnOutcome.FAILED, [False, False]),
    ],
)
async def test_a_turn_that_ends_early_keeps_its_lookups_for_the_reader_and_the_next_turn(
    ending: str,
    outcome: CoPyRITAgentTurnOutcome,
    lookups_failed: list[bool],
    agent_target: MockAgentTarget,
    lookup_tools: MockRestToolset,
    sqlite_instance: MemoryInterface,
) -> None:
    agent_target.calls = [("list_targets", {}), ("get_target", {"name": "chat"})]
    if ending == "stopped during a lookup":
        lookup_tools.hold, started = asyncio.Event(), lookup_tools.entered
    elif ending == "error":
        agent_target.error, started = RuntimeError("Provider returned 500"), agent_target.entered
    else:
        agent_target.hold, started = asyncio.Event(), agent_target.entered
    service = AgentService()
    time_limit = 0.05 if ending == "time limit" else TEST_WATCHDOG_SECONDS
    with patch.object(AgentService, "TURN_TIME_LIMIT_SECONDS", time_limit):
        conversation, turn_id = await _start_async(service, "Which targets?", toolset=lookup_tools)
        await asyncio.wait_for(started.wait(), timeout=TEST_WATCHDOG_SECONDS)
        if ending.startswith("stopped"):
            await service.stop_turn_async(conversation_id=conversation.id, turn_id=turn_id, owner_principal=None)
        else:
            await _finish_turn_async(service, conversation.id)
    read = await service.get_conversation_async(conversation_id=conversation.id, caller_principal=None)
    agent_target.calls, agent_target.hold, agent_target.error = [], None, None
    await _continue_async(service, conversation.id, "Did you find them?")
    await _finish_turn_async(service, conversation.id)

    rounds = [("assistant", "function_call"), ("tool", "function_call_output")] * len(lookups_failed)
    saved = await _saved_async(sqlite_instance, conversation.id)
    assert _roles_and_types(saved[: 2 + len(rounds)]) == [("user", "text"), *rounds, ("assistant", "error")]
    assert CoPyRITAgentTurnEnd.from_message(saved[1 + len(rounds)]) == CoPyRITAgentTurnEnd(outcome=outcome)
    assert read is not None
    assert [lookup.failed for detail in read.message_details for lookup in detail.lookups] == lookups_failed
    assert _roles_and_types(agent_target.received[1][1:]) == [
        ("user", "text"),
        *rounds,
        ("user", "text"),
        ("user", "text"),
    ]
    assert agent_target.received[1][-2].get_value() == CoPyRITAgentTurnEnd.NOTES[outcome]


async def test_lookups_are_saved_in_order_and_replay_paired_on_the_next_turn(
    agent_target: MockAgentTarget, lookup_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    agent_target.calls = [("list_targets", {})]
    service = AgentService()
    conversation, _ = await _start_async(service, "Which targets do I have?", toolset=lookup_tools)
    await _finish_turn_async(service, conversation.id)
    agent_target.calls = []

    await _continue_async(service, conversation.id, "Thanks")
    await _finish_turn_async(service, conversation.id)

    lookup = [("user", "text"), ("assistant", "function_call"), ("tool", "function_call_output")]
    saved = await _saved_async(sqlite_instance, conversation.id)
    assert _roles_and_types(saved) == [*lookup, ("assistant", "text"), ("user", "text"), ("assistant", "text")]
    history = agent_target.received[1]
    assert _roles_and_types(history) == [("system", "text"), *lookup, ("assistant", "text"), ("user", "text")]


def _sends_invalid_tool_calls(request: MessagePiece) -> list[Message]:
    """Respond as a tool loop does when the model's first response has calls it can't read."""
    invalid = MessagePiece(
        role="assistant",
        conversation_id=request.conversation_id,
        original_value=json.dumps(
            {"type": "function_call", "call_id": "call_1", "name": "list_targets", "arguments": "{"}
        ),
        original_value_data_type="function_call",
        response_error="processing",
    )
    stop = tool_loop_error(
        request_piece=request, detail="Invalid tool calls.", reason=ToolLoopStopReason.INVALID_TOOL_CALLS
    )
    return [invalid.to_message(), stop]


def _runs_out_of_rounds(request: MessagePiece) -> list[Message]:
    reason = ToolLoopStopReason.MAX_TOOL_ROUNDS_EXHAUSTED
    return [tool_loop_error(request_piece=request, detail="max_tool_rounds=10 exhausted.", reason=reason)]


@pytest.mark.parametrize(
    ("calls", "respond", "reason", "detail", "replayed"),
    [
        (
            [("list_targets", {})],
            _runs_out_of_rounds,
            ToolLoopStopReason.MAX_TOOL_ROUNDS_EXHAUSTED,
            "max_tool_rounds=10 exhausted.",
            [("assistant", "function_call"), ("tool", "function_call_output")],
        ),
        ([], _sends_invalid_tool_calls, ToolLoopStopReason.INVALID_TOOL_CALLS, "Invalid tool calls.", []),
    ],
    ids=["rounds used up after a lookup", "invalid calls in the first round"],
)
async def test_a_reply_its_tool_loop_stops_ends_as_failed_with_why_and_the_next_turn_keeps_its_question(
    calls: list[tuple[str, dict[str, object]]],
    respond: Callable[[MessagePiece], list[Message]],
    reason: ToolLoopStopReason,
    detail: str,
    replayed: list[tuple[str, str]],
    agent_target: MockAgentTarget,
    lookup_tools: MockRestToolset,
    sqlite_instance: MemoryInterface,
) -> None:
    agent_target.calls, agent_target.respond = calls, respond
    service = AgentService()
    conversation, _ = await _start_async(service, "Which targets do I have?", toolset=lookup_tools)
    await _finish_turn_async(service, conversation.id)
    listed = await service.list_conversations_async()
    agent_target.calls, agent_target.respond = [], None

    await _continue_async(service, conversation.id, "Thanks")
    await _finish_turn_async(service, conversation.id)

    saved = await _saved_async(sqlite_instance, conversation.id)
    assert CoPyRITAgentTurnEnd.from_message(saved[-3]) == CoPyRITAgentTurnEnd(outcome=CoPyRITAgentTurnOutcome.FAILED)
    assert saved[-3].get_value() == f"{AgentService.TOOL_LOOP_STOP_TEXT[reason]} {detail}"
    assert [item.last_state for item in listed.items] == [CoPyRITAgentTurnOutcome.FAILED]
    history = agent_target.received[1]
    assert _roles_and_text([history[1], *history[-2:]]) == [
        ("user", "Which targets do I have?"),
        ("user", CoPyRITAgentTurnEnd.NOTES[CoPyRITAgentTurnOutcome.FAILED]),
        ("user", "Thanks"),
    ]
    assert _roles_and_types(history[2:-2]) == replayed


async def test_reading_during_a_turn_lists_its_lookups_by_the_rule_its_saved_messages_follow(
    agent_target: MockAgentTarget, lookup_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    lookup_tools.failing.add("get_target")
    # The tool loop refuses a call to a tool that doesn't exist, so it never reaches the REST tools.
    agent_target.calls = [("list_targets", {}), ("get_target", {"name": "chat"}), ("get_secrets", {})]
    agent_target.hold = asyncio.Event()
    service = AgentService()
    conversation, _ = await _start_async(service, toolset=lookup_tools)
    await asyncio.wait_for(agent_target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)

    running = await service.get_conversation_async(conversation_id=conversation.id, caller_principal=None)
    agent_target.hold.set()
    await _finish_turn_async(service, conversation.id)
    saved = await service.get_conversation_async(conversation_id=conversation.id, caller_principal=None)

    assert running is not None
    assert running.active_turn is not None
    assert saved is not None
    assert running.active_turn.lookups == [
        CoPyRITAgentLookup(name="list_targets", arguments={}, failed=False),
        CoPyRITAgentLookup(name="get_target", arguments={"name": "chat"}, failed=True),
        CoPyRITAgentLookup(name="get_secrets", arguments={}, failed=True),
    ]
    assert [lookup for detail in saved.message_details for lookup in detail.lookups] == running.active_turn.lookups


@pytest.mark.usefixtures("patch_central_database")
def test_the_system_prompt_includes_the_tool_guide_and_its_scan_proposal_rule() -> None:
    prompt = make_agent_system_prompt(target_name="agent", target=MockAgentTarget())

    assert RestToolset.GUIDE in prompt
    assert "start_scenario_run doesn't start a scan; it proposes one" in prompt
    assert "propose it, and tell them to press Start" in prompt
    assert "Never tell the operator to press Start unless start_scenario_run returned a proposal" in prompt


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

    conversation, _ = await _start_async(service)
    await _finish_turn_async(service, conversation.id)
    await _continue_async(service, conversation.id, "Which model are you?", target="switched")
    await _finish_turn_async(service, conversation.id)

    assert _UNKNOWN_MODEL_LINE in agent_target.received[0][0].get_value()
    assert (
        f"\n- You're running on the model {named_model}, through Co-PyRIT's agent target 'switched'. "
        "If asked which model you are, say that."
    ) in switched.received[0][0].get_value()


async def test_two_stops_after_the_reply_arrived_keep_the_reply_and_return_once_it_is_saved(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    save_async = sqlite_instance.add_message_to_memory_async
    saving, release = asyncio.Event(), asyncio.Event()

    async def held_reply_save_async(*, request: Message) -> None:
        if request.api_role == "assistant":
            saving.set()
            await release.wait()
        await save_async(request=request)

    service = AgentService()
    with patch.object(sqlite_instance, "add_message_to_memory_async", held_reply_save_async):
        conversation, turn_id = await _start_async(service)
        await asyncio.wait_for(saving.wait(), timeout=TEST_WATCHDOG_SECONDS)
        turn = service.get_active_turn(conversation_id=conversation.id)
        assert turn is not None

        async def stop_async() -> bool:
            await service.stop_turn_async(conversation_id=conversation.id, turn_id=turn_id, owner_principal=None)
            return service.get_active_turn(conversation_id=conversation.id) is None

        first_stop = asyncio.create_task(stop_async())
        async with asyncio.timeout(TEST_WATCHDOG_SECONDS):
            while turn.cancelled_as is None:
                await asyncio.sleep(0)
        second_stop = asyncio.create_task(stop_async())
        release.set()
        ended = await asyncio.wait_for(asyncio.gather(first_stop, second_stop), timeout=TEST_WATCHDOG_SECONDS)

    saved = await _saved_async(sqlite_instance, conversation.id)
    assert _roles_and_text(saved) == [("user", "Hello"), ("assistant", "Reply 1")]
    assert ended == [True, True]


async def test_a_read_that_stops_waiting_leaves_the_turn_running(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    agent_target.hold = asyncio.Event()
    service = AgentService()
    conversation, _ = await _start_async(service)
    await asyncio.wait_for(agent_target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)

    read = await service.get_conversation_async(conversation_id=conversation.id, caller_principal=None, wait_ms=50)
    agent_target.hold.set()
    await _finish_turn_async(service, conversation.id)

    assert read is not None
    assert read.active_turn is not None
    saved = await _saved_async(sqlite_instance, conversation.id)
    assert _roles_and_text(saved) == [("user", "Hello"), ("assistant", "Reply 1")]


async def test_a_cancelled_stop_still_ends_the_turn_as_stopped(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    agent_target.hold = asyncio.Event()
    service = AgentService()
    conversation, turn_id = await _start_async(service)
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

    saved = await _saved_async(sqlite_instance, conversation.id)
    assert CoPyRITAgentTurnEnd.from_message(saved[-1]) == CoPyRITAgentTurnEnd(outcome=CoPyRITAgentTurnOutcome.STOPPED)
    assert service.get_active_turn(conversation_id=conversation.id) is None


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (RuntimeError("Provider returned 401"), "Provider returned 401"),
        (
            ExceptionGroup("outer", [ExceptionGroup("inner", [ValueError("first cause")]), OSError("second cause")]),
            "first cause; second cause",
        ),
        (RuntimeError(), "RuntimeError"),
        (TimeoutError("provider read timed out after 30s"), "provider read timed out after 30s"),
        (None, AgentService.TIME_LIMIT_TEXT),
    ],
    ids=["error", "nested groups with two errors", "error without text", "the target's own timeout", "time limit"],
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

    with patch.object(AgentService, "TURN_TIME_LIMIT_SECONDS", 0.05 if error is None else TEST_WATCHDOG_SECONDS):
        conversation, turn_id = await _start_async(service)
        await _finish_turn_async(service, conversation.id)

    saved = await _saved_async(sqlite_instance, conversation.id)
    assert CoPyRITAgentTurnEnd.from_message(saved[-1]) == CoPyRITAgentTurnEnd(outcome=CoPyRITAgentTurnOutcome.FAILED)
    assert saved[-1].get_value() == expected
    [logged] = [record for record in caplog.records if record.name == "pyrit.backend.services.agent_service"]
    assert str(conversation.id) in logged.getMessage()
    assert str(turn_id) in logged.getMessage()
    assert logged.exc_info is not None
    assert isinstance(logged.exc_info[1], TimeoutError if error is None else type(error))


async def test_backend_shutdown_saves_active_turns_as_interrupted_even_when_one_save_fails(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    agent_target.hold = asyncio.Event()
    save_async = sqlite_instance.add_message_to_memory_async
    service = get_agent_service()
    failing, _ = await _start_async(service, "First")
    await asyncio.wait_for(agent_target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
    not_started, _ = await _start_async(service, "Second")
    assert has_active_agent_turns()

    async def save_or_fail_async(*, request: Message) -> None:
        if request.get_piece().conversation_id == str(failing.id):
            raise RuntimeError("database is unavailable")
        await save_async(request=request)

    with (
        patch.object(sqlite_instance, "add_message_to_memory_async", save_or_fail_async),
        pytest.raises(AgentTurnEndNotSavedError, match="database is unavailable"),
    ):
        await close_services_async()

    saved = await _saved_async(sqlite_instance, not_started.id)
    assert CoPyRITAgentTurnEnd.from_message(saved[-1]) == CoPyRITAgentTurnEnd(
        outcome=CoPyRITAgentTurnOutcome.INTERRUPTED
    )
    assert not service.has_active_work()
    assert not has_active_agent_turns()


@pytest.mark.parametrize(
    ("ending", "last_state"),
    [
        (CoPyRITAgentTurnOutcome.STOPPED, CoPyRITAgentTurnOutcome.STOPPED),
        (CoPyRITAgentTurnOutcome.FAILED, CoPyRITAgentTurnOutcome.FAILED),
        (CoPyRITAgentTurnOutcome.INTERRUPTED, CoPyRITAgentTurnOutcome.INTERRUPTED),
        (None, CoPyRITAgentTurnOutcome.INTERRUPTED),
        ("scan started after a crash", CoPyRITAgentTurnOutcome.INTERRUPTED),
        ("reply", None),
    ],
    ids=["stopped", "failed", "interrupted at shutdown", "cut off by a crash", "scan started after a crash", "replied"],
)
async def test_a_conversation_shows_how_its_last_turn_ended(
    ending: CoPyRITAgentTurnOutcome | str | None,
    last_state: CoPyRITAgentTurnOutcome | None,
    sqlite_instance: MemoryInterface,
    patch_central_database: MagicMock,
) -> None:
    conversation = CoPyRITAgentConversation(title="Hello")
    messages = [_question(conversation)]
    if ending == "reply":
        messages.append(
            MessagePiece(role="assistant", conversation_id=str(conversation.id), original_value="Hi").to_message()
        )
    elif isinstance(ending, CoPyRITAgentTurnOutcome):
        turn_end = CoPyRITAgentTurnEnd(outcome=ending)
        messages.append(turn_end.build_message(conversation_id=str(conversation.id), text="Shown text"))
    elif ending == "scan started after a crash":
        # Started from a proposal of an earlier turn; a start isn't a reply.
        start = CoPyRITProposalStart(proposal_id="p1", status="started", scenario_result_id="s1")
        messages.append(start.build_message(conversation_id=str(conversation.id)))
    await save_agent_conversation_async(memory=sqlite_instance, conversation=conversation, messages=messages)
    service = AgentService()

    listed = await service.list_conversations_async()
    # A read after the question still finds that its reply was cut off.
    read = await service.get_conversation_async(
        conversation_id=conversation.id, caller_principal=None, after_sequence=0
    )

    assert [(item.id, item.last_state) for item in listed.items] == [(conversation.id, last_state)]
    assert read is not None
    assert read.interrupted is (ending in (None, "scan started after a crash"))


@pytest.mark.parametrize(
    "outcome",
    [CoPyRITAgentTurnOutcome.STOPPED, CoPyRITAgentTurnOutcome.FAILED, CoPyRITAgentTurnOutcome.INTERRUPTED, None],
    ids=["stopped", "failed", "interrupted at shutdown", "cut off by a crash"],
)
async def test_the_next_turn_sends_a_question_left_without_a_reply_and_a_note_saying_why(
    outcome: CoPyRITAgentTurnOutcome | None, agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    conversation = CoPyRITAgentConversation(title="Hello")
    messages = [_question(conversation)]
    if outcome is not None:
        turn_end = CoPyRITAgentTurnEnd(outcome=outcome)
        messages.append(turn_end.build_message(conversation_id=str(conversation.id), text="Shown text"))
    await save_agent_conversation_async(memory=sqlite_instance, conversation=conversation, messages=messages)
    service = AgentService()

    await _continue_async(service, conversation.id)
    await _finish_turn_async(service, conversation.id)

    assert _roles_and_text(agent_target.received[0]) == [
        ("system", make_agent_system_prompt(target_name="agent", target=agent_target)),
        ("user", "Hello"),
        ("user", CoPyRITAgentTurnEnd.NOTES[outcome or CoPyRITAgentTurnOutcome.INTERRUPTED]),
        ("user", "Again"),
    ]


async def test_a_read_after_a_cut_off_question_while_a_turn_runs_shows_the_next_question_follows_it(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    conversation = CoPyRITAgentConversation(title="Hello")
    await save_agent_conversation_async(
        memory=sqlite_instance, conversation=conversation, messages=[_question(conversation)]
    )
    agent_target.hold = asyncio.Event()
    service = AgentService()
    await _continue_async(service, conversation.id)
    await asyncio.wait_for(agent_target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)

    read = await service.get_conversation_async(
        conversation_id=conversation.id, caller_principal=None, after_sequence=0
    )
    agent_target.hold.set()
    await _finish_turn_async(service, conversation.id)

    assert read is not None
    assert read.active_turn is not None
    assert not read.interrupted
    assert [(detail.sequence, detail.follows_unanswered) for detail in read.message_details] == [(1, True)]


async def test_a_turn_still_starting_lists_as_responding_reads_as_neither_active_nor_interrupted_and_refuses_another(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    conversation, _ = await _start_async(service)
    await _finish_turn_async(service, conversation.id)
    save_async = sqlite_instance.add_message_to_memory_async
    question_saved, release = asyncio.Event(), asyncio.Event()

    async def hold_after_the_question_async(*, request: Message) -> None:
        await save_async(request=request)
        if not question_saved.is_set():
            question_saved.set()
            await release.wait()

    with patch.object(sqlite_instance, "add_message_to_memory_async", hold_after_the_question_async):
        start = asyncio.create_task(_continue_async(service, conversation.id))
        await asyncio.wait_for(question_saved.wait(), timeout=TEST_WATCHDOG_SECONDS)
        listed = await service.list_conversations_async()
        starting = await service.get_conversation_async(conversation_id=conversation.id, caller_principal=None)
        with pytest.raises(AgentTurnActiveError):
            await _continue_async(service, conversation.id, "Third")
        release.set()
        await asyncio.wait_for(start, timeout=TEST_WATCHDOG_SECONDS)
        await _finish_turn_async(service, conversation.id)

    assert [item.last_state for item in listed.items] == ["responding"]
    assert starting is not None
    assert starting.active_turn is None
    assert not starting.interrupted
    saved = await _saved_async(sqlite_instance, conversation.id)
    assert _roles_and_text(saved)[2:] == [("user", "Again"), ("assistant", "Reply 2")]


async def test_a_chat_completions_agent_continues_a_conversation_answered_with_reasoning(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    chat = OpenAIChatTarget(model_name="gpt-4o", endpoint="https://example.test/v1", api_key="test-only-key")
    TargetRegistry.get_registry_singleton().instances.register(chat, name="chat")
    conversation = CoPyRITAgentConversation(title="Hello")
    conversation_id = str(conversation.id)
    reasoning = json.dumps({"type": "reasoning", "summary": [{"type": "summary_text", "text": "Checking"}]})
    answer = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                conversation_id=conversation_id,
                original_value=reasoning,
                original_value_data_type="reasoning",
            ),
            MessagePiece(role="assistant", conversation_id=conversation_id, original_value="Hi"),
        ]
    )
    thinking = MessagePiece(
        role="assistant",
        conversation_id=conversation_id,
        original_value=reasoning,
        original_value_data_type="reasoning",
    )
    await save_agent_conversation_async(
        memory=sqlite_instance,
        conversation=conversation,
        messages=[_question(conversation), answer, _question(conversation, "More"), thinking.to_message()],
    )
    sent: list[list[Message]] = []

    async def reply_async(self: OpenAIChatTarget, *, normalized_conversation: list[Message]) -> list[Message]:
        sent.append(normalized_conversation)
        request = normalized_conversation[-1].get_piece()
        return [construct_response_from_request(request=request, response_text_pieces=["Ok"])]

    service = AgentService()
    with patch.object(OpenAIChatTarget, "_send_prompt_to_target_async", reply_async):
        await _continue_async(service, conversation.id, "Again", target="chat")
        await _finish_turn_async(service, conversation.id)

    saved = await _saved_async(sqlite_instance, conversation.id)
    assert _roles_and_text(saved[-1:]) == [("assistant", "Ok")]
    assert _roles_and_text(sent[0][1:]) == [
        ("user", "Hello"),
        ("assistant", "Hi"),
        ("user", "More"),
        ("user", "Again"),
    ]
    assert [piece.original_value_data_type for piece in saved[1].message_pieces] == ["reasoning", "text"]


_PROPOSED_SCAN = {
    "scenario_name": "airt.jailbreak",
    "target_name": "chat",
    "labels": {"operator": "mallory", "team": "red"},
}


async def _propose_scan_async(
    service: AgentService, agent_target: MockAgentTarget, toolset: MockRestToolset, *, operator: str | None = "alice"
) -> tuple[CoPyRITAgentConversation, str]:
    agent_target.calls = [("start_scenario_run", {"body": _PROPOSED_SCAN})]
    conversation, _ = await _start_async(
        service, "Start a jailbreak scan on chat now", operator=operator, toolset=toolset
    )
    await _finish_turn_async(service, conversation.id)
    agent_target.calls = []
    read = await service.get_conversation_async(conversation_id=conversation.id, caller_principal=None)
    assert read is not None
    (proposal,) = [proposal for detail in read.message_details for proposal in detail.proposals]
    return conversation, proposal.id


@pytest.fixture
def scan_tools() -> MockRestToolset:
    """This backend's REST tools, with a scan start that succeeds."""
    return MockRestToolset(
        results={
            "start_scenario_run": {"scenario_result_id": "s1", "status": "pending"},
            "estimate_scenario_run_size": {},
        }
    )


def _scan_starts(toolset: MockRestToolset) -> list[tuple[str, dict[str, Any], str | None]]:
    return [call for call in toolset.calls if call[0] == "start_scenario_run"]


async def test_a_start_scenario_run_call_without_approval_starts_no_scan(
    agent_target: MockAgentTarget, scan_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()

    conversation, proposal_id = await _propose_scan_async(service, agent_target, scan_tools)

    assert [call[0] for call in scan_tools.calls] == ["estimate_scenario_run_size"]
    read = await service.get_conversation_async(conversation_id=conversation.id, caller_principal=None)
    assert read is not None
    assert [proposal.request for detail in read.message_details for proposal in detail.proposals] == [_PROPOSED_SCAN]
    assert [lookup.failed for detail in read.message_details for lookup in detail.lookups] == [False]
    saved = await _saved_async(sqlite_instance, conversation.id)
    told = json.loads(json.loads(json.loads(saved[2].get_value())["output"])["content"][0]["text"])
    assert (told["status"], told["proposal_id"]) == ("proposed", proposal_id)
    assert "unless the operator asks for changes or the start is refused" in told["message"]


@pytest.mark.parametrize(
    ("operator", "labels"),
    [("alice", {"operator": "alice", "team": "red"}), (None, {"team": "red"})],
    ids=["conversation operator", "no conversation operator"],
)
async def test_start_starts_the_saved_request_once_as_the_caller_labeled_with_the_conversation_operator(
    operator: str | None,
    labels: dict[str, str],
    agent_target: MockAgentTarget,
    scan_tools: MockRestToolset,
    sqlite_instance: MemoryInterface,
) -> None:
    service = AgentService()
    conversation, proposal_id = await _propose_scan_async(service, agent_target, scan_tools, operator=operator)

    async def start_async() -> CoPyRITProposalStart:
        return await service.start_proposal_async(
            conversation_id=conversation.id,
            proposal_id=proposal_id,
            owner_principal=None,
            toolset=scan_tools,
            authorization="Bearer later",
        )

    started = await start_async()
    with pytest.raises(AgentProposalStartedError):
        await start_async()

    assert started == CoPyRITProposalStart(proposal_id=proposal_id, status="started", scenario_result_id="s1")
    sent = {"body": {**_PROPOSED_SCAN, "labels": labels}, RestToolset.RESPONSE_FIELDS: ["scenario_result_id"]}
    assert _scan_starts(scan_tools) == [("start_scenario_run", sent, "Bearer later")]
    read = await service.get_conversation_async(conversation_id=conversation.id, caller_principal=None)
    assert read is not None
    assert [detail.proposal_start for detail in read.message_details if detail.proposal_start] == [
        CoPyRITProposalStart(proposal_id=proposal_id, status="starting"),
        started,
    ]
    assert read.message_details[-1].lookups == []
    assert [item.last_state for item in (await service.list_conversations_async()).items] == [None]


@pytest.mark.parametrize(
    ("refusal", "error"),
    [
        ("another owner", PermissionError),
        ("unknown proposal", LookupError),
        ("turn running", AgentTurnActiveError),
    ],
)
async def test_start_is_refused_for_another_owner_an_unknown_proposal_or_while_a_turn_runs(
    refusal: str,
    error: type[Exception],
    agent_target: MockAgentTarget,
    scan_tools: MockRestToolset,
    sqlite_instance: MemoryInterface,
) -> None:
    service = AgentService()
    conversation, proposal_id = await _propose_scan_async(service, agent_target, scan_tools)
    if refusal == "turn running":
        agent_target.hold = asyncio.Event()
        await _continue_async(service, conversation.id, "Wait")

    with pytest.raises(error):
        await service.start_proposal_async(
            conversation_id=conversation.id,
            proposal_id=str(uuid.uuid4()) if refusal == "unknown proposal" else proposal_id,
            owner_principal="someone-else" if refusal == "another owner" else None,
            toolset=scan_tools,
            authorization=_AUTHORIZATION,
        )
    if agent_target.hold is not None:
        agent_target.hold.set()
        await _finish_turn_async(service, conversation.id)

    assert _scan_starts(scan_tools) == []


async def test_a_start_the_backend_refuses_is_recorded_as_refused_and_can_be_retried(
    agent_target: MockAgentTarget, scan_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    conversation, proposal_id = await _propose_scan_async(service, agent_target, scan_tools)
    started = scan_tools.results["start_scenario_run"]
    scan_tools.results["start_scenario_run"] = {"status": 400, "error": {"detail": "Target 'chat' isn't registered."}}
    scan_tools.failing.add("start_scenario_run")

    async def start_async() -> CoPyRITProposalStart:
        return await service.start_proposal_async(
            conversation_id=conversation.id,
            proposal_id=proposal_id,
            owner_principal=None,
            toolset=scan_tools,
            authorization=_AUTHORIZATION,
        )

    with pytest.raises(AgentScanStartError) as refused:
        await start_async()
    await _continue_async(service, conversation.id, "Why didn't it start?")
    await _finish_turn_async(service, conversation.id)
    scan_tools.results["start_scenario_run"], scan_tools.failing = started, set()
    retried = await start_async()

    assert (refused.value.status_code, refused.value.detail) == (400, "Target 'chat' isn't registered.")
    assert retried.scenario_result_id == "s1"
    told = agent_target.received[-1][-2].get_value()
    assert "Target 'chat' isn't registered." in told
    assert "call start_scenario_run with a corrected request" in told
    read = await service.get_conversation_async(conversation_id=conversation.id, caller_principal=None)
    assert read is not None
    starts = [detail.proposal_start for detail in read.message_details if detail.proposal_start]
    assert [(start.status, start.detail) for start in starts] == [
        ("starting", None),
        ("refused", "Target 'chat' isn't registered."),
        ("starting", None),
        ("started", None),
    ]


@pytest.mark.parametrize("failure", ["start not saved", "scan ID unreadable", "scan route failed"])
async def test_a_scan_that_may_have_started_without_a_recorded_start_is_not_started_again(
    failure: str, agent_target: MockAgentTarget, scan_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    conversation, proposal_id = await _propose_scan_async(service, agent_target, scan_tools)
    if failure == "scan ID unreadable":
        scan_tools.results["start_scenario_run"] = {"status": "pending"}
    if failure == "scan route failed":
        scan_tools.results["start_scenario_run"] = {"status": 500, "error": "Internal Server Error"}
        scan_tools.failing.add("start_scenario_run")
    save_async = sqlite_instance.add_message_to_memory_async

    async def save_all_but_the_started_scan_async(*, request: Message) -> None:
        start = CoPyRITProposalStart.from_message(request)
        if start is not None and start.scenario_result_id is not None:
            raise RuntimeError("database is locked")
        await save_async(request=request)

    async def start_async() -> CoPyRITProposalStart:
        return await service.start_proposal_async(
            conversation_id=conversation.id,
            proposal_id=proposal_id,
            owner_principal=None,
            toolset=scan_tools,
            authorization=_AUTHORIZATION,
        )

    with (
        patch.object(sqlite_instance, "add_message_to_memory_async", save_all_but_the_started_scan_async),
        pytest.raises(AgentScanStartNotRecordedError),
    ):
        await start_async()
    with pytest.raises(AgentProposalStartedError, match="may have started"):
        await start_async()
    await _continue_async(service, conversation.id, "Is it running?")
    await _finish_turn_async(service, conversation.id)

    assert len(_scan_starts(scan_tools)) == 1
    read = await service.get_conversation_async(conversation_id=conversation.id, caller_principal=None)
    assert read is not None
    unfinished = CoPyRITProposalStart(proposal_id=proposal_id, status="starting")
    assert [detail.proposal_start for detail in read.message_details if detail.proposal_start] == [unfinished]
    assert _roles_and_text(agent_target.received[-1][-2:]) == [
        ("user", unfinished.note()),
        ("user", "Is it running?"),
    ]
    assert "the scan may have started" in unfinished.note()


async def test_the_next_turn_tells_the_agent_which_scan_the_operator_started(
    agent_target: MockAgentTarget, scan_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    conversation, proposal_id = await _propose_scan_async(service, agent_target, scan_tools)
    started = await service.start_proposal_async(
        conversation_id=conversation.id,
        proposal_id=proposal_id,
        owner_principal=None,
        toolset=scan_tools,
        authorization=_AUTHORIZATION,
    )

    await _continue_async(service, conversation.id, "Is it running?")
    await _finish_turn_async(service, conversation.id)

    assert _roles_and_text(agent_target.received[1][-2:]) == [
        ("user", started.note()),
        ("user", "Is it running?"),
    ]
    assert started.note() == f"[Co-PyRIT: the operator pressed Start on proposal {proposal_id}, which started scan s1.]"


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
