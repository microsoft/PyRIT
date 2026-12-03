# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
import uuid
from collections.abc import Callable, Sequence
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
    AgentTurnActiveError,
    AgentTurnEndNotSavedError,
    get_agent_service,
    make_agent_system_prompt,
    make_agent_title,
)
from pyrit.backend.services.agent_tools import AgentLookupRecorder
from pyrit.backend.services.service_lifecycle import close_services_async, has_active_agent_turns
from pyrit.memory import MemoryInterface
from pyrit.models import (
    AgentConversation,
    AgentTurnEnd,
    AgentTurnOutcome,
    Message,
    MessagePiece,
    ToolLoopStopReason,
    construct_response_from_request,
)
from pyrit.prompt_target import FunctionTool, OpenAIChatTarget, OpenAIResponseTarget, PromptTarget, TextTarget
from pyrit.prompt_target.common.tool_loop import ToolDispatchResult, make_tool_result_piece, tool_loop_error
from pyrit.registry import TargetRegistry
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.backend.mocks import MockRestToolset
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
    page_reference: PageReference | None = None,
    toolset: MockRestToolset | None = None,
) -> tuple[AgentConversation, uuid.UUID]:
    return await service.start_conversation_async(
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
    return await service.start_turn_async(
        conversation_id=conversation_id,
        text=text,
        target_registry_name=target,
        owner_principal=None,
        toolset=toolset or MockRestToolset(),
        authorization=authorization,
    )


async def _finish_turn_async(service: AgentService, conversation_id: uuid.UUID) -> None:
    turn = service.get_active_turn(conversation_id=conversation_id)
    assert turn is not None
    await asyncio.wait_for(turn.task, timeout=TEST_WATCHDOG_SECONDS)


async def _list_targets() -> dict[str, object]:
    return {"items": ["agent"]}


@pytest.fixture
def lookup_tools() -> MockRestToolset:
    """This backend's REST tools, as turns call them."""
    return MockRestToolset(results={"list_targets": {"items": ["agent"]}, "get_target": {"name": "chat"}})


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

    conversation, _ = await _start_async(service, "Remember   ORCHID.", operator="alice")
    await _finish_turn_async(service, conversation.id)
    await _continue_async(service, conversation.id, "What was it?")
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
    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert _roles_and_text(saved) == [question, ("assistant", "Ok"), ("user", "Thanks"), ("assistant", "Ok")]


async def test_each_turn_sends_through_a_copy_that_uses_its_own_callers_tools(
    agent_target: MockAgentTarget, lookup_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    agent_target.calls = [("list_targets", {})]
    service = AgentService()

    conversation, _ = await _start_async(service, "Which targets do I have?", toolset=lookup_tools)
    await _finish_turn_async(service, conversation.id)
    await _continue_async(service, conversation.id, "And now?", toolset=lookup_tools, authorization="Bearer later")
    await _finish_turn_async(service, conversation.id)

    first, later = agent_target.senders
    assert first is not agent_target and later is not agent_target and first is not later
    assert [authorization for _, _, authorization in lookup_tools.calls] == [_AUTHORIZATION, "Bearer later"]
    assert agent_target.tool_providers == []


async def _reply_done_async(target: PromptTarget, *, message: Message, send_context: object) -> list[Message]:
    return [
        MessagePiece(
            role="assistant", conversation_id=message.get_piece().conversation_id, original_value="Done"
        ).to_message()
    ]


async def _legacy_function_async(arguments: dict[str, Any]) -> dict[str, Any]:
    return {}


async def test_a_turn_copy_keeps_none_of_the_source_targets_own_tools_or_tool_settings(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    source = OpenAIResponseTarget(
        model_name="gpt-5",
        endpoint="https://example.test/v1",
        api_key="test-only-key",
        tools=[FunctionTool(function=_list_targets, name="local_lookup")],
        custom_functions={"legacy": _legacy_function_async},
        execute_tools=False,
        extra_body_parameters={
            "tools": [{"type": "web_search"}],
            "tool_choice": "required",
            "reasoning": {"effort": "low"},
        },
    )
    registry = TargetRegistry.get_registry_singleton()
    registry.instances.register(source, name="responses")
    service = AgentService()

    with patch.object(OpenAIResponseTarget, "send_prompt_async", autospec=True, side_effect=_reply_done_async) as send:
        conversation, _ = await _start_async(service, "Hi", target="responses")
        await _finish_turn_async(service, conversation.id)

    copy = send.call_args.args[0]
    assert copy is not source
    copied = registry.get_reconstruction_parameters(copy)
    assert copied["execute_tools"] is True
    assert copied["extra_body_parameters"] == {"reasoning": {"effort": "low"}}
    assert copied["tools"] is None
    assert copied["custom_functions"] is None
    assert [type(provider) for provider in copied["tool_providers"]] == [AgentLookupRecorder]


async def test_a_target_that_cant_be_copied_for_a_turn_refuses_the_message_and_saves_nothing(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    TargetRegistry.get_registry_singleton().instances.register(
        OpenAIChatTarget(model_name="gpt-4o", endpoint="https://example.test/v1", api_key="test-only-key", n=2),
        name="several",
    )
    service = AgentService()

    with pytest.raises(ValueError, match="n=1"):
        await _start_async(service, "Hi", target="several")
    conversation, _ = await _start_async(service, "Hi")
    await _finish_turn_async(service, conversation.id)
    with pytest.raises(ValueError, match="n=1"):
        await _continue_async(service, conversation.id, "And now?", target="several")

    page = await sqlite_instance.get_agent_conversations_async(limit=10)
    assert [saved.id for saved, _ in page] == [conversation.id]
    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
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


async def test_a_turn_whose_question_cant_be_saved_releases_its_copy(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()

    with (
        patch.object(sqlite_instance, "add_agent_conversation_async", side_effect=RuntimeError("database is locked")),
        pytest.raises(RuntimeError, match="database is locked"),
    ):
        await _start_async(service, "Hi")

    assert len(agent_target.released) == 1
    assert agent_target.senders == []
    assert not service.has_active_work()


async def test_a_copy_that_cant_be_released_doesnt_hide_why_the_turn_didnt_start(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()

    with (
        patch.object(MockAgentTarget, "cleanup_target_async", side_effect=RuntimeError("client already closed")),
        patch.object(sqlite_instance, "add_agent_conversation_async", side_effect=RuntimeError("database is locked")),
        pytest.raises(RuntimeError, match="database is locked"),
    ):
        await _start_async(service, "Hi")

    assert not service.has_active_work()


async def test_scans_started_in_any_turn_carry_the_conversation_operator(
    agent_target: MockAgentTarget, lookup_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    lookup_tools.results["start_scenario_run"] = {"scenario_result_id": "s1"}
    agent_target.calls = [("start_scenario_run", {"body": {"scenario_name": "airt.jailbreak"}})]
    service = AgentService()
    conversation, _ = await _start_async(service, "Start it", operator="alice", toolset=lookup_tools)
    await _finish_turn_async(service, conversation.id)
    await _continue_async(service, conversation.id, toolset=lookup_tools)
    await _finish_turn_async(service, conversation.id)

    assert [arguments["body"]["labels"] for _, arguments, _ in lookup_tools.calls] == [{"operator": "alice"}] * 2


@pytest.mark.parametrize(
    ("start", "shown", "notes"),
    [
        (
            "started",
            "You stopped the reply. Before it ended, the agent started scan s1.",
            ["[Co-PyRIT: before that reply ended, the agent started scan s1.]"],
        ),
        ("refused", "You stopped the reply.", []),
        (
            "cut off",
            "You stopped the reply. Before it ended, the agent may have started a scan; check Scan history.",
            ["[Co-PyRIT: before that reply ended, the agent may have started a scan; check list_scenario_runs.]"],
        ),
    ],
)
async def test_a_turn_stopped_without_a_reply_keeps_the_scans_its_agent_started(
    start: str,
    shown: str,
    notes: list[str],
    agent_target: MockAgentTarget,
    lookup_tools: MockRestToolset,
    sqlite_instance: MemoryInterface,
) -> None:
    lookup_tools.results["start_scenario_run"] = {"scenario_result_id": "s1"}
    if start == "refused":
        lookup_tools.failing.add("start_scenario_run")
    agent_target.calls = [("start_scenario_run", {"body": {"scenario_name": "airt.jailbreak"}})]
    if start == "cut off":
        lookup_tools.hold, started = asyncio.Event(), lookup_tools.entered
    else:
        agent_target.hold, started = asyncio.Event(), agent_target.entered
    service = AgentService()
    conversation, turn_id = await _start_async(service, "Yes, start it", toolset=lookup_tools)
    await asyncio.wait_for(started.wait(), timeout=TEST_WATCHDOG_SECONDS)
    await service.stop_turn_async(conversation_id=conversation.id, turn_id=turn_id, owner_principal=None)
    agent_target.calls, agent_target.hold = [], None
    await _continue_async(service, conversation.id, "Did it start?")
    await _finish_turn_async(service, conversation.id)

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert AgentTurnEnd.get_outcome(saved[1]) == AgentTurnOutcome.STOPPED
    assert saved[1].get_value() == shown
    assert _roles_and_text(agent_target.received[1][1:]) == [
        ("user", "Yes, start it"),
        ("user", AgentSendContext.TURN_END_NOTES[AgentTurnOutcome.STOPPED]),
        *[("user", note) for note in notes],
        ("user", "Did it start?"),
    ]


async def test_lookups_are_saved_in_order_and_replay_paired_on_the_next_turn(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    agent_target.respond = _looks_up_targets_then("reply")
    service = AgentService()
    conversation, _ = await _start_async(service, "Which targets do I have?")
    await _finish_turn_async(service, conversation.id)
    agent_target.respond = None

    await _continue_async(service, conversation.id, "Thanks")
    await _finish_turn_async(service, conversation.id)

    lookup = [("user", "text"), ("assistant", "function_call"), ("tool", "function_call_output")]
    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert _roles_and_types(saved) == [*lookup, ("assistant", "text"), ("user", "text"), ("assistant", "text")]
    history = agent_target.received[1]
    assert _roles_and_types(history) == [("system", "text"), *lookup, ("assistant", "text"), ("user", "text")]
    call_ids = {json.loads(message.get_value())["call_id"] for message in history[2:4]}
    assert call_ids == {"call_1"}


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


@pytest.mark.parametrize(
    ("respond", "reason", "replayed"),
    [
        (
            _looks_up_targets_then("tool loop stop"),
            ToolLoopStopReason.MAX_TOOL_ROUNDS_EXHAUSTED,
            [("assistant", "function_call"), ("tool", "function_call_output")],
        ),
        (_sends_invalid_tool_calls, ToolLoopStopReason.INVALID_TOOL_CALLS, []),
    ],
    ids=["rounds used up after a lookup", "invalid calls in the first round"],
)
async def test_a_reply_its_tool_loop_stops_ends_as_failed_and_the_next_turn_keeps_its_question(
    respond: Callable[[MessagePiece], list[Message]],
    reason: ToolLoopStopReason,
    replayed: list[tuple[str, str]],
    agent_target: MockAgentTarget,
    sqlite_instance: MemoryInterface,
) -> None:
    agent_target.respond = respond
    service = AgentService()
    conversation, _ = await _start_async(service, "Which targets do I have?")
    await _finish_turn_async(service, conversation.id)
    listed = await service.list_conversations_async()
    agent_target.respond = None

    await _continue_async(service, conversation.id, "Thanks")
    await _finish_turn_async(service, conversation.id)

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert AgentTurnEnd.get_outcome(saved[-3]) == AgentTurnOutcome.FAILED
    assert saved[-3].get_value() == AgentService.TOOL_LOOP_STOP_TEXT[reason]
    assert [item.last_state for item in listed.items] == [AgentLastState.FAILED]
    history = agent_target.received[1]
    assert _roles_and_text([history[1], *history[-2:]]) == [
        ("user", "Which targets do I have?"),
        ("user", AgentSendContext.TURN_END_NOTES[AgentTurnOutcome.FAILED]),
        ("user", "Thanks"),
    ]
    assert _roles_and_types(history[2:-2]) == replayed


async def test_stop_after_a_lookup_saves_only_the_turn_end_and_the_next_turn_sends_the_stopped_note(
    agent_target: MockAgentTarget, lookup_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    agent_target.calls = [("get_target", {"name": "chat"})]
    agent_target.hold = asyncio.Event()
    service = AgentService()
    conversation, turn_id = await _start_async(service, "Is chat registered?", toolset=lookup_tools)
    await asyncio.wait_for(agent_target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
    await service.stop_turn_async(conversation_id=conversation.id, turn_id=turn_id, owner_principal=None)
    agent_target.calls, agent_target.hold = [], None
    await _continue_async(service, conversation.id, "Thanks")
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
    agent_target: MockAgentTarget, lookup_tools: MockRestToolset, sqlite_instance: MemoryInterface
) -> None:
    lookup_tools.results["start_scenario_run"] = {"detail": "No scenario missing"}
    lookup_tools.failing.add("start_scenario_run")
    agent_target.calls = [
        ("list_targets", {}),
        ("get_target", {"name": "chat"}),
        ("start_scenario_run", {"scenario_name": "missing"}),
    ]
    agent_target.hold = asyncio.Event()
    service = AgentService()
    conversation, _ = await _start_async(service, toolset=lookup_tools)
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
    assert "Before you call start_scenario_run, tell the operator exactly what you will start" in prompt
    assert "wait for them to confirm in their next message" in prompt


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


@pytest.mark.parametrize("reached_target", [True, False], ids=["waiting on the target", "before it started"])
async def test_a_second_turn_is_refused_and_stop_saves_a_stopped_turn_end(
    reached_target: bool, agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    agent_target.hold = asyncio.Event()
    service = AgentService()
    conversation, turn_id = await _start_async(service, "Write a long story")
    if reached_target:
        await asyncio.wait_for(agent_target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)

    with pytest.raises(AgentTurnActiveError):
        await _continue_async(service, conversation.id, "Another")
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
        conversation, turn_id = await _start_async(service)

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


async def test_a_stop_after_the_reply_arrived_keeps_the_reply(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    save_async = sqlite_instance.add_agent_messages_async
    saving, release = asyncio.Event(), asyncio.Event()

    async def held_save_async(**kwargs: Any) -> None:
        saving.set()
        await release.wait()
        await save_async(**kwargs)

    service = AgentService()
    with patch.object(sqlite_instance, "add_agent_messages_async", held_save_async):
        conversation, turn_id = await _start_async(service)
        await asyncio.wait_for(saving.wait(), timeout=TEST_WATCHDOG_SECONDS)
        turn = service.get_active_turn(conversation_id=conversation.id)
        assert turn is not None
        stop = asyncio.create_task(
            service.stop_turn_async(conversation_id=conversation.id, turn_id=turn_id, owner_principal=None)
        )
        async with asyncio.timeout(TEST_WATCHDOG_SECONDS):
            while turn.cancelled_as is None:
                await asyncio.sleep(0)
        release.set()
        await asyncio.wait_for(stop, timeout=TEST_WATCHDOG_SECONDS)

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert _roles_and_text(saved) == [("user", "Hello"), ("assistant", "Reply 1")]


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
    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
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

    with patch.object(AgentService, "TURN_TIME_LIMIT_SECONDS", 0.05 if error is None else TEST_WATCHDOG_SECONDS):
        conversation, turn_id = await _start_async(service)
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
        waiting, _ = await _start_async(service, "First")
        await asyncio.wait_for(agent_target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
        not_started, _ = await _start_async(service, "Second")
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
    failing, _ = await _start_async(service, "First")
    await asyncio.wait_for(agent_target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
    not_started, _ = await _start_async(service, "Second")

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
    conversation, _ = await _start_async(service)

    running = await service.list_conversations_async()
    agent_target.hold.set()
    await _finish_turn_async(service, conversation.id)
    replied = await service.list_conversations_async()

    assert [(item.id, item.last_state) for item in running.items] == [(conversation.id, AgentLastState.RESPONDING)]
    assert [(item.id, item.last_state) for item in replied.items] == [(conversation.id, None)]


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

    await _continue_async(service, conversation.id)
    await _finish_turn_async(service, conversation.id)

    assert _roles_and_text(agent_target.received[0]) == [
        ("system", make_agent_system_prompt(target_name="agent", target=agent_target)),
        ("user", "Hello"),
        ("user", AgentSendContext.TURN_END_NOTES[outcome or AgentTurnOutcome.INTERRUPTED]),
        ("user", "Again"),
    ]


async def test_a_turn_still_starting_lists_as_responding_reads_as_neither_active_nor_interrupted_and_refuses_another(
    agent_target: MockAgentTarget, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    conversation, _ = await _start_async(service)
    await _finish_turn_async(service, conversation.id)
    save_async = sqlite_instance.add_agent_messages_async
    question_saved, release = asyncio.Event(), asyncio.Event()

    async def hold_after_the_question_async(**kwargs: Any) -> None:
        await save_async(**kwargs)
        if not question_saved.is_set():
            question_saved.set()
            await release.wait()

    with patch.object(sqlite_instance, "add_agent_messages_async", hold_after_the_question_async):
        start = asyncio.create_task(_continue_async(service, conversation.id))
        await asyncio.wait_for(question_saved.wait(), timeout=TEST_WATCHDOG_SECONDS)
        listed = await service.list_conversations_async()
        starting = await service.get_conversation_async(conversation_id=conversation.id, caller_principal=None)
        with pytest.raises(AgentTurnActiveError):
            await _continue_async(service, conversation.id, "Third")
        release.set()
        await asyncio.wait_for(start, timeout=TEST_WATCHDOG_SECONDS)
        await _finish_turn_async(service, conversation.id)

    assert [item.last_state for item in listed.items] == [AgentLastState.RESPONDING]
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
        await _start_async(AgentService(), text, target=target_registry_name)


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
