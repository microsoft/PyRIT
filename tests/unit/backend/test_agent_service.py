# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable, Sequence
from datetime import timedelta
from functools import partial
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from pyrit.backend.main import app
from pyrit.backend.models.agent import AgentCallView, AgentConversationResponse
from pyrit.backend.rest_tools import RestToolset
from pyrit.backend.routes import scenarios
from pyrit.backend.services import ScenarioRunService, ScenarioService
from pyrit.backend.services.agent_approval import AgentDecisionNotRecordedError, AgentProposalConflictError
from pyrit.backend.services.agent_service import (
    AgentService,
    AgentTurnActiveError,
    AgentTurnEndNotSavedError,
    get_agent_service,
    make_agent_system_prompt,
    make_agent_title,
)
from pyrit.backend.services.agent_tools import AgentRestToolset
from pyrit.backend.services.service_lifecycle import close_services_async, has_active_agent_turns
from pyrit.memory import MemoryInterface
from pyrit.models import (
    CoPyRITAgentConversation,
    CoPyRITAgentLookup,
    CoPyRITAgentMessageContext,
    CoPyRITAgentTurnEnd,
    CoPyRITAgentTurnOutcome,
    CoPyRITPageReference,
    Message,
    MessagePiece,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    ToolExecutionMetadata,
    ToolLoopStopReason,
    construct_response_from_request,
)
from pyrit.models.agent_conversation import (
    CoPyRITAttackPageReference,
    CoPyRITNamedPageReference,
    CoPyRITScanPageReference,
)
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.prompt_target.common.tool_loop import tool_loop_error
from pyrit.registry import TargetRegistry
from pyrit.scenario.core import DatasetFetchError
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.backend.mocks import MockRestToolset, failing_saves
from unit.mocks import MockAgentTarget, save_agent_conversation_async

_AUTHORIZATION = "Bearer alice-token"
# The fixture's target has no model name, so the prompt says the model isn't known.
_UNKNOWN_MODEL_LINE = (
    "\n- You're running through Co-PyRIT's agent target 'agent'; its model isn't known. "
    "If asked which model you are, say that."
)
_VIEWED_ID = uuid.UUID("6f1c2a4e-9b7d-4e3a-8c5f-2d1e0b9a7c63")


async def _send_async(
    service: AgentService,
    text: str = "Hello",
    *,
    conversation_id: uuid.UUID | None = None,
    wait: bool = True,
    target: str = "agent",
    operator: str | None = None,
    page_reference: CoPyRITPageReference | None = None,
    toolset: MockRestToolset | None = None,
    authorization: str = _AUTHORIZATION,
) -> tuple[CoPyRITAgentConversation, uuid.UUID]:
    conversation, turn_id = await service.start_turn_async(
        conversation_id=conversation_id,
        text=text,
        target_registry_name=target,
        operator=operator,
        owner_principal=None,
        toolset=toolset or MockRestToolset(),
        authorization=authorization,
        page_reference=page_reference,
    )
    if wait:
        await _finish_turn_async(service, conversation.id)
    return conversation, turn_id


async def _finish_turn_async(service: AgentService, conversation_id: uuid.UUID) -> None:
    turn = service.get_active_turn(conversation_id=conversation_id)
    assert turn is not None
    await asyncio.wait_for(turn.task, timeout=TEST_WATCHDOG_SECONDS)


async def _read_async(
    service: AgentService, conversation_id: uuid.UUID, *, caller_principal: str | None = None, **kwargs: Any
) -> AgentConversationResponse:
    read = await service.get_conversation_async(
        conversation_id=conversation_id, caller_principal=caller_principal, **kwargs
    )
    assert read is not None
    return read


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

    conversation, _ = await _send_async(service, "Remember   ORCHID.", operator="alice")
    await _send_async(service, "What was it?", conversation_id=conversation.id)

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

    conversation, _ = await _send_async(service, "What went wrong here?", page_reference=page_reference)
    await _send_async(service, "Thanks", conversation_id=conversation.id)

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

    conversation, _ = await _send_async(service, "Which targets?", toolset=lookup_tools)
    await _send_async(
        service, "And now?", conversation_id=conversation.id, toolset=lookup_tools, authorization="Bearer later"
    )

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
        await _send_async(service, "Hi", target="several")
    conversation, _ = await _send_async(service, "Hi")
    with pytest.raises(ValueError, match="n=1"):
        await _send_async(service, "And now?", conversation_id=conversation.id, target="several")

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

    conversation, turn_id = await _send_async(service, "Hi", wait=ending != "stopped before it started")
    if ending == "stopped before it started":
        await service.stop_turn_async(conversation_id=conversation.id, turn_id=turn_id, owner_principal=None)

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
        patch.object(
            sqlite_instance, "add_copyrit_agent_conversation_async", side_effect=RuntimeError("database is locked")
        ),
        pytest.raises(RuntimeError, match="database is locked"),
    ):
        await _send_async(service, "Hi")

    release.assert_awaited_once()
    assert agent_target.received == []
    assert not service.has_active_work()
    assert await sqlite_instance.get_copyrit_agent_conversations_async(limit=10) == []


async def test_failed_header_insert_leaves_no_question_or_conversation_async(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    async with await sqlite_instance.get_session_async() as session, session.begin():
        await session.execute(
            text(
                "CREATE TRIGGER fail_header BEFORE INSERT ON AgentConversationEntries "
                "BEGIN SELECT RAISE(ABORT, 'header unavailable'); END"
            )
        )
    with pytest.raises(IntegrityError, match="header unavailable"):
        await _send_async(AgentService(), "Hello")
    assert agent_target.received == []
    assert await sqlite_instance.get_message_pieces_async() == []
    async with await sqlite_instance.get_session_async() as session:
        assert await session.scalar(text("SELECT count(*) FROM Conversations")) == 0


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
    time_limit = 1.0 if ending == "time limit" else TEST_WATCHDOG_SECONDS
    with patch.object(AgentService, "TURN_TIME_LIMIT_SECONDS", time_limit):
        conversation, turn_id = await _send_async(service, "Which targets?", toolset=lookup_tools, wait=False)
        await asyncio.wait_for(started.wait(), timeout=TEST_WATCHDOG_SECONDS)
        if ending.startswith("stopped"):
            await service.stop_turn_async(conversation_id=conversation.id, turn_id=turn_id, owner_principal=None)
        else:
            await _finish_turn_async(service, conversation.id)
    read = await _read_async(service, conversation.id)
    agent_target.calls, agent_target.hold, agent_target.error = [], None, None
    await _send_async(service, "Did you find them?", conversation_id=conversation.id)

    rounds = [("assistant", "function_call"), ("tool", "function_call_output")] * len(lookups_failed)
    saved = await _saved_async(sqlite_instance, conversation.id)
    assert _roles_and_types(saved[: 2 + len(rounds)]) == [("user", "text"), *rounds, ("assistant", "error")]
    assert CoPyRITAgentTurnEnd.from_message(saved[1 + len(rounds)]) == CoPyRITAgentTurnEnd(outcome=outcome)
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
    conversation, _ = await _send_async(service, "Which targets do I have?", toolset=lookup_tools)
    agent_target.calls = []

    await _send_async(service, "Thanks", conversation_id=conversation.id)

    lookup = [("user", "text"), ("assistant", "function_call"), ("tool", "function_call_output")]
    saved = await _saved_async(sqlite_instance, conversation.id)
    assert _roles_and_types(saved) == [*lookup, ("assistant", "text"), ("user", "text"), ("assistant", "text")]
    history = agent_target.received[1]
    assert _roles_and_types(history) == [("system", "text"), *lookup, ("assistant", "text"), ("user", "text")]


async def test_a_failed_tool_result_save_keeps_only_complete_rounds_for_the_next_turn_async(
    agent_target: MockAgentTarget, lookup_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    # Fail the second round's result after its call has been inserted.
    async with await sqlite_instance.get_session_async() as session, session.begin():
        await session.execute(
            text(
                "CREATE TRIGGER fail_result BEFORE INSERT ON PromptMemoryEntries "
                "WHEN NEW.role = 'tool' AND NEW.sequence = 4 "
                "BEGIN SELECT RAISE(ABORT, 'result unavailable'); END"
            )
        )
    agent_target.calls = [("list_targets", {}), ("get_target", {"name": "chat"})]
    service = AgentService()
    conversation, _ = await _send_async(service, "Which targets?", toolset=lookup_tools)

    saved = await _saved_async(sqlite_instance, conversation.id)
    complete = [("user", "text"), ("assistant", "function_call"), ("tool", "function_call_output")]
    assert _roles_and_types(saved) == [*complete, ("assistant", "error")]
    assert CoPyRITAgentTurnEnd.from_message(saved[-1]) == CoPyRITAgentTurnEnd(outcome=CoPyRITAgentTurnOutcome.FAILED)

    agent_target.calls = []
    await _send_async(service, "Next question", conversation_id=conversation.id)
    assert _roles_and_types(agent_target.received[-1][1:-2]) == complete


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
    conversation, _ = await _send_async(service, "Which targets do I have?", toolset=lookup_tools)
    listed = await service.list_conversations_async()
    agent_target.calls, agent_target.respond = [], None

    await _send_async(service, "Thanks", conversation_id=conversation.id)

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
    scan = {"body": {"scenario_name": "airt.jailbreak", "target_name": "chat"}}
    lookup_tools.failing.add("get_target")
    lookup_tools.results.update({"start_scenario_run": {}, "estimate_scenario_run_size": {}})
    lookup_tools.writes.add("start_scenario_run")
    agent_target.calls = [("list_targets", {}), ("get_target", {"name": "chat"}), ("start_scenario_run", scan)]
    agent_target.hold = asyncio.Event()
    service = AgentService()
    conversation, _ = await _send_async(service, toolset=lookup_tools, wait=False)
    await asyncio.wait_for(agent_target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)

    running = await _read_async(service, conversation.id)
    agent_target.hold.set()
    await _finish_turn_async(service, conversation.id)
    saved = await _read_async(service, conversation.id)

    assert running.active_turn is not None
    assert running.active_turn.lookups == [
        CoPyRITAgentLookup(name="list_targets", arguments={}, failed=False),
        CoPyRITAgentLookup(name="get_target", arguments={"name": "chat"}, failed=True),
        CoPyRITAgentLookup(name="start_scenario_run", arguments=scan, failed=False),
    ]
    assert [name for name, _, _ in lookup_tools.calls] == ["list_targets", "get_target", "estimate_scenario_run_size"]
    assert [lookup for detail in saved.message_details for lookup in detail.lookups] == running.active_turn.lookups


@pytest.mark.usefixtures("patch_central_database")
def test_the_system_prompt_limits_the_tool_guide_to_lookups_and_adds_its_scan_proposal_rule() -> None:
    prompt = make_agent_system_prompt(target_name="agent", target=MockAgentTarget())

    assert RestToolset.guide(read_only=True) in prompt
    assert "Start a run" not in prompt
    assert "Starting a run" not in prompt
    assert "Write tools return awaiting_approval" in prompt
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

    conversation, _ = await _send_async(service)
    await _send_async(service, "Which model are you?", conversation_id=conversation.id, target="switched")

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
        conversation, turn_id = await _send_async(service, wait=False)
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
    conversation, _ = await _send_async(service, wait=False)
    await asyncio.wait_for(agent_target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)

    read = await _read_async(service, conversation.id, wait_ms=50)
    agent_target.hold.set()
    await _finish_turn_async(service, conversation.id)

    assert read.active_turn is not None
    saved = await _saved_async(sqlite_instance, conversation.id)
    assert _roles_and_text(saved) == [("user", "Hello"), ("assistant", "Reply 1")]


async def test_a_cancelled_stop_still_ends_the_turn_as_stopped(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    agent_target.hold = asyncio.Event()
    service = AgentService()
    conversation, turn_id = await _send_async(service, wait=False)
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
        conversation, turn_id = await _send_async(service)

    saved = await _saved_async(sqlite_instance, conversation.id)
    assert CoPyRITAgentTurnEnd.from_message(saved[-1]) == CoPyRITAgentTurnEnd(outcome=CoPyRITAgentTurnOutcome.FAILED)
    assert saved[-1].get_value() == expected
    [logged] = [record for record in caplog.records if record.name == "pyrit.backend.services.agent_service"]
    assert str(conversation.id) in logged.getMessage()
    assert str(turn_id) in logged.getMessage()
    assert logged.exc_info is not None
    assert isinstance(logged.exc_info[1], TimeoutError if error is None else type(error))


async def test_a_turn_end_that_cant_be_saved_is_logged_with_its_conversation(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface, caplog: pytest.LogCaptureFixture
) -> None:
    agent_target.error = RuntimeError("Provider returned 500")
    unsaved = RuntimeError("database is down")
    service = AgentService()
    with failing_saves(sqlite_instance, when=lambda request: request.api_role == "assistant", error=unsaved):
        conversation, turn_id = await _send_async(service, wait=False)
        turn = service.get_active_turn(conversation_id=conversation.id)
        assert turn is not None
        await asyncio.wait([turn.task], timeout=TEST_WATCHDOG_SECONDS)
        await asyncio.sleep(0)

    [logged] = [record for record in caplog.records if record.exc_info and record.exc_info[1] is unsaved]
    assert str(conversation.id) in logged.getMessage()
    assert str(turn_id) in logged.getMessage()


async def test_missing_turn_end_after_a_lookup_is_interrupted_in_history_and_on_replay_async(
    agent_target: MockAgentTarget, lookup_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    agent_target.calls = [("list_targets", {})]
    service = AgentService()
    with failing_saves(
        sqlite_instance, when=lambda request: request.api_role == "assistant", error=RuntimeError("write failed")
    ):
        conversation, _ = await _send_async(service, toolset=lookup_tools, wait=False)
        with pytest.raises(RuntimeError, match="write failed"):
            await _finish_turn_async(service, conversation.id)

    read = await _read_async(service, conversation.id, after_sequence=0)
    assert read.interrupted
    assert [lookup.name for detail in read.message_details for lookup in detail.lookups] == ["list_targets"]
    assert (await service.list_conversations_async()).items[0].last_state == CoPyRITAgentTurnOutcome.INTERRUPTED

    agent_target.calls = []
    await _send_async(service, "Continue", conversation_id=conversation.id)
    follow_up = await _read_async(service, conversation.id, after_sequence=read.message_details[-1].sequence)
    assert follow_up.message_details[0].follows_unanswered
    assert not follow_up.interrupted
    assert agent_target.received[-1][-3].api_role == "tool"
    assert agent_target.received[-1][-2].get_value() == CoPyRITAgentTurnEnd.NOTES[CoPyRITAgentTurnOutcome.INTERRUPTED]


async def test_backend_shutdown_saves_active_turns_as_interrupted_even_when_one_save_fails(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    agent_target.hold = asyncio.Event()
    service = get_agent_service()
    failing, _ = await _send_async(service, "First", wait=False)
    await asyncio.wait_for(agent_target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
    not_started, _ = await _send_async(service, "Second", wait=False)
    assert has_active_agent_turns()

    with (
        failing_saves(
            sqlite_instance,
            when=lambda request: request.get_piece().conversation_id == str(failing.id),
            error=RuntimeError("database is unavailable"),
        ),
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
        ("reply", None),
    ],
    ids=["stopped", "failed", "interrupted at shutdown", "cut off by a crash", "replied"],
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
    await save_agent_conversation_async(memory=sqlite_instance, conversation=conversation, messages=messages)
    service = AgentService()

    listed = await service.list_conversations_async()
    # A read after the question still finds that its reply was cut off.
    read = await _read_async(service, conversation.id, after_sequence=0)

    assert [(item.id, item.last_state) for item in listed.items] == [(conversation.id, last_state)]
    assert read.interrupted is (ending is None)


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

    await _send_async(service, "Again", conversation_id=conversation.id)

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
    await _send_async(service, "Again", conversation_id=conversation.id, wait=False)
    await asyncio.wait_for(agent_target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)

    read = await _read_async(service, conversation.id, after_sequence=0)
    agent_target.hold.set()
    await _finish_turn_async(service, conversation.id)

    assert read.active_turn is not None
    assert not read.interrupted
    assert [(detail.sequence, detail.follows_unanswered) for detail in read.message_details] == [(1, True)]


async def test_a_read_shows_another_workers_turn_that_started_while_its_messages_were_read(
    sqlite_instance: MemoryInterface,
) -> None:
    conversation = CoPyRITAgentConversation(title="Hello")
    await save_agent_conversation_async(
        memory=sqlite_instance, conversation=conversation, messages=[_question(conversation)]
    )
    remote_turn = uuid.uuid4()

    # The other worker saved its question and took the lease after the first lease read.
    with patch.object(
        sqlite_instance, "get_copyrit_agent_lease_holder_async", new_callable=AsyncMock, side_effect=[None, remote_turn]
    ):
        read = await _read_async(AgentService(), conversation.id)

    assert read.active_turn is not None and read.active_turn.id == remote_turn
    assert not read.interrupted


def _recording_renewals(memory: MemoryInterface) -> tuple[list[uuid.UUID], asyncio.Event, Any]:
    """Record each lease renewal's holder, renewing every second of a three second lease."""
    holders: list[uuid.UUID] = []
    renewed = asyncio.Event()
    renew = memory.renew_copyrit_agent_lease_async

    async def renew_async(*, conversation_id: uuid.UUID, holder_id: uuid.UUID) -> bool:
        holders.append(holder_id)
        renewed.set()
        return await renew(conversation_id=conversation_id, holder_id=holder_id)

    patched = (
        patch.object(MemoryInterface, "COPYRIT_AGENT_LEASE", timedelta(seconds=3)),
        patch.object(memory, "renew_copyrit_agent_lease_async", side_effect=renew_async),
    )
    return holders, renewed, patched


async def test_a_running_turn_renews_its_lease_until_it_ends(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    holders, renewed, (short_lease, recorded) = _recording_renewals(sqlite_instance)
    agent_target.hold = asyncio.Event()
    service = AgentService()

    with short_lease, recorded:
        conversation, turn_id = await _send_async(service, wait=False)
        await asyncio.wait_for(renewed.wait(), timeout=TEST_WATCHDOG_SECONDS)
        assert await sqlite_instance.get_copyrit_agent_lease_holder_async(conversation_id=conversation.id) == turn_id
        agent_target.hold.set()
        await _finish_turn_async(service, conversation.id)

    assert set(holders) == {turn_id}
    assert await sqlite_instance.get_copyrit_agent_lease_holder_async(conversation_id=conversation.id) is None


async def test_a_turn_that_loses_its_lease_stops_and_saves_nothing_more(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    agent_target.hold = asyncio.Event()
    service = AgentService()

    with (
        patch.object(MemoryInterface, "COPYRIT_AGENT_LEASE", timedelta(seconds=3)),
        patch.object(sqlite_instance, "renew_copyrit_agent_lease_async", new_callable=AsyncMock, return_value=False),
    ):
        conversation, _ = await _send_async(service, wait=False)
        await _finish_turn_async(service, conversation.id)

    assert _roles_and_text(await _saved_async(sqlite_instance, conversation.id)) == [("user", "Hello")]
    assert (await _read_async(service, conversation.id)).interrupted


async def test_an_approved_call_renews_its_lease_and_reads_as_a_decision_not_a_turn(
    agent_target: MockAgentTarget, scan_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    conversation, call_id, start = await _propose_scan_async(service, agent_target, scan_tools)
    holders, renewed, (short_lease, recorded) = _recording_renewals(sqlite_instance)
    scan_tools.hold = asyncio.Event()

    with short_lease, recorded:
        decision = asyncio.create_task(start())
        await asyncio.wait_for(renewed.wait(), timeout=TEST_WATCHDOG_SECONDS)
        running = await _read_async(service, conversation.id)
        scan_tools.hold.set()
        decided = await asyncio.wait_for(decision, timeout=TEST_WATCHDOG_SECONDS)

    assert [(item.id, item.status) for item in running.calls] == [(call_id, "executing")]
    assert running.active_turn is None and not running.interrupted
    assert decided.status == "succeeded"
    assert set(holders) == {call_id}
    assert await sqlite_instance.get_copyrit_agent_lease_holder_async(conversation_id=conversation.id) is None


async def test_a_turn_still_starting_lists_as_responding_reads_as_neither_active_nor_interrupted_and_refuses_another(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    conversation, _ = await _send_async(service)
    save_async = sqlite_instance.add_message_to_memory_async
    question_saved, release = asyncio.Event(), asyncio.Event()

    async def hold_after_the_question_async(*, request: Message) -> None:
        await save_async(request=request)
        if not question_saved.is_set():
            question_saved.set()
            await release.wait()

    with patch.object(sqlite_instance, "add_message_to_memory_async", hold_after_the_question_async):
        start = asyncio.create_task(_send_async(service, "Again", conversation_id=conversation.id, wait=False))
        await asyncio.wait_for(question_saved.wait(), timeout=TEST_WATCHDOG_SECONDS)
        listed = await service.list_conversations_async()
        starting = await _read_async(service, conversation.id)
        with pytest.raises(AgentTurnActiveError):
            await _send_async(service, "Third", conversation_id=conversation.id)
        release.set()
        await asyncio.wait_for(start, timeout=TEST_WATCHDOG_SECONDS)
        await _finish_turn_async(service, conversation.id)

    assert [item.last_state for item in listed.items] == ["responding"]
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
    summary = json.dumps({"type": "reasoning", "summary": [{"type": "summary_text", "text": "Checking"}]})

    def reasoning() -> MessagePiece:
        return MessagePiece(
            role="assistant",
            conversation_id=conversation_id,
            original_value=summary,
            original_value_data_type="reasoning",
        )

    answer = Message(
        message_pieces=[
            reasoning(),
            MessagePiece(role="assistant", conversation_id=conversation_id, original_value="Hi"),
        ]
    )
    await save_agent_conversation_async(
        memory=sqlite_instance,
        conversation=conversation,
        messages=[_question(conversation), answer, _question(conversation, "More"), reasoning().to_message()],
    )
    sent: list[list[Message]] = []

    async def reply_async(self: OpenAIChatTarget, *, normalized_conversation: list[Message]) -> list[Message]:
        sent.append(normalized_conversation)
        request = normalized_conversation[-1].get_piece()
        return [construct_response_from_request(request=request, response_text_pieces=["Ok"])]

    service = AgentService()
    with patch.object(OpenAIChatTarget, "_send_prompt_to_target_async", reply_async):
        await _send_async(service, "Again", conversation_id=conversation.id, target="chat")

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
    service: AgentService,
    agent_target: MockAgentTarget,
    toolset: AgentRestToolset,
    *,
    operator: str | None = "alice",
    request: dict[str, Any] = _PROPOSED_SCAN,
) -> tuple[CoPyRITAgentConversation, uuid.UUID, Callable[..., Awaitable[AgentCallView]]]:
    agent_target.calls = [("start_scenario_run", {"body": request})]
    conversation, _ = await _send_async(
        service, "Start a jailbreak scan on chat now", operator=operator, toolset=toolset
    )
    agent_target.calls = []
    read = await _read_async(service, conversation.id)
    (proposal,) = read.calls
    start = partial(
        service.decide_call_async,
        conversation_id=conversation.id,
        call_id=proposal.id,
        dismiss=False,
        owner_principal=None,
        toolset=toolset,
        authorization=_AUTHORIZATION,
    )
    return conversation, proposal.id, start


@pytest.fixture
def scan_tools() -> MockRestToolset:
    """This backend's REST tools, with a scan start that succeeds."""
    return MockRestToolset(
        results={
            "start_scenario_run": {"scenario_result_id": "s1", "status": "pending"},
            "estimate_scenario_run_size": {},
        },
        writes={"start_scenario_run"},
    )


def _scan_starts(toolset: MockRestToolset) -> list[tuple[str, dict[str, Any], str | None]]:
    return [call for call in toolset.calls if call[0] == "start_scenario_run"]


async def test_a_start_scenario_run_call_without_approval_starts_no_scan(
    agent_target: MockAgentTarget, scan_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()

    conversation, proposal_id, _ = await _propose_scan_async(service, agent_target, scan_tools)

    assert [call[0] for call in scan_tools.calls] == ["estimate_scenario_run_size"]
    read = await _read_async(service, conversation.id)
    assert [proposal.arguments["body"] for proposal in read.calls] == [
        {**_PROPOSED_SCAN, "labels": {"operator": "alice", "team": "red"}, "prepare_in_background": True}
    ]
    assert [lookup.failed for detail in read.message_details for lookup in detail.lookups] == [False]
    saved = await _saved_async(sqlite_instance, conversation.id)
    told = json.loads(json.loads(json.loads(saved[2].get_value())["output"])["content"][0]["text"])
    assert told == {"status": "awaiting_approval", "call_id": str(proposal_id)}
    assert read.calls[0].sequence == saved[2].sequence


async def test_a_scan_proposal_reviews_an_estimate_too_large_for_a_lookup_and_the_routes_concurrency(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    components = [ScenarioRunSizeComponent(label=f"Technique {index} {'x' * 200}", count=1) for index in range(300)]
    scenario_service = MagicMock(spec=ScenarioService)
    scenario_service.estimate_scenario_run_size_async = AsyncMock(
        return_value=ScenarioRunSizeEstimate(total_attack_count=300, components=components)
    )

    with patch.object(scenarios, "get_scenario_service", return_value=scenario_service):
        conversation, _, _ = await _propose_scan_async(service, agent_target, AgentRestToolset(app=app))

    (proposal,) = (await _read_async(service, conversation.id)).calls
    estimate = proposal.review["estimate"]
    assert (estimate["status"], estimate["estimated_attack_count"]) == ("exact", 300)
    assert [component["label"] for component in estimate["components"]] == [item.label for item in components]
    assert proposal.review["max_concurrency"] == 10


async def test_a_scan_that_names_no_target_reviews_the_default_target_readiness_binds(
    agent_target: MockAgentTarget, scan_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    default = {"class_name": "OpenAIChatTarget", "hash": "grok-hash", "model_name": "grok-4"}
    scan_tools.results["get_scenario_readiness"] = {
        "bindings": [
            {"role": "objective_scorer", "component": "airt.jailbreak", "identifier": {"class_name": "J", "hash": "j"}},
            {"role": "objective_target", "component": "airt.jailbreak", "identifier": default},
        ]
    }
    request = {key: value for key, value in _PROPOSED_SCAN.items() if key != "target_name"}

    conversation, _, _ = await _propose_scan_async(service, agent_target, scan_tools, request=request)

    (proposal,) = (await _read_async(service, conversation.id)).calls
    assert proposal.review["default_target"] == default
    assert [call[0] for call in scan_tools.calls] == ["estimate_scenario_run_size", "get_scenario_readiness"]


async def test_a_scan_the_estimate_refuses_is_saved_as_a_call_that_never_ran_and_proposes_nothing(
    agent_target: MockAgentTarget, scan_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    scan_tools.results["estimate_scenario_run_size"] = {"status": 404, "error": {"detail": "Scenario not found"}}
    scan_tools.failing.add("estimate_scenario_run_size")
    agent_target.calls = [("start_scenario_run", {"body": _PROPOSED_SCAN})]

    conversation, _ = await _send_async(service, "Start a jailbreak scan on chat now", toolset=scan_tools)

    read = await _read_async(service, conversation.id)
    assert read.calls == []
    assert [lookup.failed for detail in read.message_details for lookup in detail.lookups] == [True]
    saved = await _saved_async(sqlite_instance, conversation.id)
    assert ToolExecutionMetadata.from_metadata(metadata=saved[2].get_piece().prompt_metadata) == ToolExecutionMetadata(
        invoked=False
    )


@pytest.mark.parametrize(
    ("operator", "proposed", "expected"),
    [
        ("alice", {}, {"labels": {"operator": "alice", "team": "red"}, "prepare_in_background": True}),
        (None, {}, {"labels": {"team": "red"}, "prepare_in_background": True}),
        (None, {"prepare_in_background": False}, {"labels": {"team": "red"}, "prepare_in_background": True}),
        (None, {"scenario_result_id": "s0"}, {"labels": {"team": "red"}, "scenario_result_id": "s0"}),
    ],
    ids=["conversation operator", "no operator", "new scan", "resumed scan"],
)
async def test_owner_approval_uses_the_saved_request_and_conversation_operator_once(
    operator: str | None,
    proposed: dict[str, Any],
    expected: dict[str, Any],
    agent_target: MockAgentTarget,
    scan_tools: MockRestToolset,
    sqlite_instance: MemoryInterface,
) -> None:
    service = AgentService()
    conversation, proposal_id, start = await _propose_scan_async(
        service, agent_target, scan_tools, operator=operator, request={**_PROPOSED_SCAN, **proposed}
    )

    started = await start(authorization="Bearer later")
    with pytest.raises(AgentProposalConflictError):
        await start(authorization="Bearer later")

    assert (
        started.id == proposal_id and started.status == "succeeded" and started.result == {"scenario_result_id": "s1"}
    )
    sent = {"body": {**_PROPOSED_SCAN, **expected}, "client_request_id": str(proposal_id)}
    assert _scan_starts(scan_tools) == [("start_scenario_run", sent, "Bearer later")]
    read = await _read_async(service, conversation.id)
    assert read.calls == [started]
    assert read.message_details[-1].lookups == []
    assert [item.last_state for item in (await service.list_conversations_async()).items] == [None]


async def test_start_preserves_the_scan_routes_dataset_fetch_error_async(
    agent_target: MockAgentTarget, scan_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    _, _, start = await _propose_scan_async(service, agent_target, scan_tools)
    reason = "Couldn't fetch dataset 'example' from its provider: Connection refused"
    runs = MagicMock(spec=ScenarioRunService)
    runs.start_run_async.side_effect = DatasetFetchError(reason, dataset_name="example")

    with patch.object(scenarios, "get_scenario_run_service", return_value=runs):
        refused = await start(toolset=AgentRestToolset(app=app))

    assert refused.detail is not None and reason in refused.detail


async def test_start_is_refused_while_a_turn_runs(
    agent_target: MockAgentTarget, scan_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    conversation, _, start = await _propose_scan_async(service, agent_target, scan_tools)
    agent_target.hold = asyncio.Event()
    await _send_async(service, "Wait", conversation_id=conversation.id, wait=False)

    with pytest.raises(AgentProposalConflictError):
        await start()
    agent_target.hold.set()
    await _finish_turn_async(service, conversation.id)

    assert _scan_starts(scan_tools) == []


async def test_a_start_the_backend_refuses_is_recorded_as_refused_and_can_be_retried(
    agent_target: MockAgentTarget, scan_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    conversation, _, start = await _propose_scan_async(service, agent_target, scan_tools)
    started = scan_tools.results["start_scenario_run"]
    _refuse_scan_starts(scan_tools)

    refused = await start()
    await _send_async(service, "Why didn't it start?", conversation_id=conversation.id)
    scan_tools.results["start_scenario_run"], scan_tools.failing = started, set()
    retried = await start()

    assert (refused.status, refused.detail) == ("failed", "Target 'chat' isn't registered.")
    assert retried.result == {"scenario_result_id": "s1"}
    told = agent_target.received[-1][-2].get_value()
    assert "Target 'chat' isn't registered." in told
    read = await _read_async(service, conversation.id)
    assert read.calls == [retried]
    assert retried.detail is None


def _refuse_scan_starts(toolset: MockRestToolset) -> None:
    toolset.results["start_scenario_run"] = {"status": 400, "error": {"detail": "Target 'chat' isn't registered."}}
    toolset.failing.add("start_scenario_run")


async def test_a_read_after_a_sequence_sends_each_proposal_again_with_its_latest_start(
    agent_target: MockAgentTarget, scan_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    conversation, proposal_id, start = await _propose_scan_async(service, agent_target, scan_tools)
    last = (await _read_async(service, conversation.id)).message_details[-1].sequence
    _refuse_scan_starts(scan_tools)
    await start()

    own = await _read_async(service, conversation.id, after_sequence=last)
    others = await _read_async(service, conversation.id, caller_principal="someone-else", after_sequence=last)

    (refused,) = own.calls
    assert refused.id == proposal_id and refused.status == "failed"
    assert refused.detail == "Target 'chat' isn't registered."
    assert others.calls == [refused.model_copy(update={"detail": None})]
    assert own.messages == own.message_details == []


async def test_a_refused_start_whose_record_cant_be_saved_is_not_repeatable(
    agent_target: MockAgentTarget, scan_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    _, _, start = await _propose_scan_async(service, agent_target, scan_tools)
    _refuse_scan_starts(scan_tools)

    with patch.object(sqlite_instance, "finish_copyrit_agent_call_async", return_value=False):
        with pytest.raises(AgentDecisionNotRecordedError, match="could not be recorded"):
            await start()
        with pytest.raises(AgentProposalConflictError):
            await start()
    assert len(_scan_starts(scan_tools)) == 1


async def test_two_workers_racing_to_approve_only_dispatch_once(
    agent_target: MockAgentTarget, scan_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    conversation, proposal_id, _ = await _propose_scan_async(AgentService(), agent_target, scan_tools)

    async def approve_async() -> str:
        try:
            result = await AgentService().decide_call_async(
                conversation_id=conversation.id,
                call_id=proposal_id,
                owner_principal=None,
                dismiss=False,
                toolset=scan_tools,
                authorization=None,
            )
            return result.status
        except AgentProposalConflictError:
            return "conflict"

    outcomes = await asyncio.gather(approve_async(), approve_async())
    assert sorted(outcomes) == ["conflict", "succeeded"]
    assert len(_scan_starts(scan_tools)) == 1


async def test_while_a_scan_starts_another_start_and_a_new_turn_are_refused(
    agent_target: MockAgentTarget, scan_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    conversation, proposal_id, start = await _propose_scan_async(service, agent_target, scan_tools)
    scan_tools.hold = asyncio.Event()
    scan_tools.entered.clear()
    first = asyncio.create_task(start())
    await asyncio.wait_for(scan_tools.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)

    second_worker = AgentService()
    page = await second_worker.get_conversation_async(conversation_id=conversation.id, caller_principal=None)
    assert page is not None and page.active_turn is None
    assert [(item.id, item.status) for item in page.calls] == [(proposal_id, "executing")]
    with pytest.raises(AgentProposalConflictError):
        await second_worker.decide_call_async(
            conversation_id=conversation.id,
            call_id=proposal_id,
            owner_principal=None,
            dismiss=False,
            toolset=scan_tools,
            authorization=None,
        )
    with pytest.raises(AgentTurnActiveError, match="is processing a proposal"):
        await _send_async(second_worker, "Is it running?", conversation_id=conversation.id)
    scan_tools.hold.set()
    started = await asyncio.wait_for(first, timeout=TEST_WATCHDOG_SECONDS)

    assert started.status == "succeeded"
    assert "executing" not in {item.status for item in (await _read_async(service, conversation.id)).calls}
    assert len(_scan_starts(scan_tools)) == 1


@pytest.mark.parametrize("failure", ["scan ID unreadable", "scan route failed", "prior outcome unknown"])
async def test_a_scan_that_may_have_started_without_a_recorded_start_is_not_started_again(
    failure: str, agent_target: MockAgentTarget, scan_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    conversation, proposal_id, start = await _propose_scan_async(service, agent_target, scan_tools)
    if failure == "scan ID unreadable":
        scan_tools.results["start_scenario_run"] = {"status": "pending"}
    if failure == "scan route failed":
        scan_tools.results["start_scenario_run"] = {"status": 500, "error": "Internal Server Error"}
        scan_tools.failing.add("start_scenario_run")
    if failure == "prior outcome unknown":
        scan_tools.results["start_scenario_run"] = {
            "status": 409,
            "error": {"type": "/errors/scenario-start-outcome-unknown", "detail": "Check history."},
        }
        scan_tools.failing.add("start_scenario_run")

    assert (await start()).status == "unknown"
    with pytest.raises(AgentProposalConflictError):
        await start()
    await _send_async(service, "Is it running?", conversation_id=conversation.id)

    assert len(_scan_starts(scan_tools)) == 1
    read = await _read_async(service, conversation.id)
    (unfinished,) = read.calls
    assert unfinished.id == proposal_id and unfinished.status == "unknown"
    assert "executing" not in {item.status for item in read.calls}
    assert "unknown" in agent_target.received[-1][-2].get_value()


async def test_the_next_turn_tells_the_agent_which_scan_the_operator_started(
    agent_target: MockAgentTarget, scan_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    conversation, proposal_id, start = await _propose_scan_async(service, agent_target, scan_tools)
    started = await start()

    await _send_async(service, "Is it running?", conversation_id=conversation.id)

    assert started.id == proposal_id
    assert _roles_and_text(agent_target.received[1][-2:]) == [
        ("user", f"[Co-PyRIT: proposal {proposal_id} (start_scenario_run): succeeded scan s1.]"),
        ("user", "Is it running?"),
    ]


async def test_a_later_turn_keeps_a_decision_note_where_the_decision_happened(
    agent_target: MockAgentTarget, scan_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    conversation, proposal_id, start = await _propose_scan_async(service, agent_target, scan_tools)
    await start()
    await _send_async(service, "Is it running?", conversation_id=conversation.id)

    await _send_async(service, "Thanks", conversation_id=conversation.id)

    sent = [message.get_value() for message in agent_target.received[-1]]
    note = f"[Co-PyRIT: proposal {proposal_id} (start_scenario_run): succeeded scan s1.]"
    assert sent.count(note) == 1
    assert sent[sent.index(note) + 1] == "Is it running?"
    assert sent[-1] == "Thanks"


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
