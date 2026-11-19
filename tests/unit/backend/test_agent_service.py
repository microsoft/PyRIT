# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import uuid
from collections.abc import Iterator, Sequence
from typing import Any
from unittest.mock import patch

import pytest

from pyrit.backend.services.agent_service import (
    SYSTEM_PROMPT,
    AgentService,
    AgentTurnActiveError,
    get_agent_service,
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
    PromptDataType,
    TargetCapabilities,
)
from pyrit.prompt_target import TargetConfiguration, TextTarget, Tool
from pyrit.prompt_target.common.tool_call_history import TOOL_CALL_INPUT_MODALITIES
from pyrit.registry import TargetRegistry
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.mocks import MockPromptTarget

_TEXT: frozenset[frozenset[PromptDataType]] = frozenset({frozenset({"text"})})


class _RecordingTarget(MockPromptTarget):
    """An eligible agent target that records each conversation it receives."""

    def __init__(self, *, tools: Sequence[Tool] | None = None, max_tool_rounds: int = 10) -> None:
        super().__init__(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(
                    supports_multi_turn=True,
                    supports_system_prompt=True,
                    input_modalities=_TEXT | TOOL_CALL_INPUT_MODALITIES,
                )
            )
        )
        self.received: list[list[Message]] = []
        self.entered = asyncio.Event()
        self.hold: asyncio.Event | None = None
        self.error: Exception | None = None

    def get_reconstruction_parameters(self) -> dict[str, object]:
        return {}

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        self.received.append(normalized_conversation)
        self.entered.set()
        if self.hold is not None:
            await self.hold.wait()
        if self.error is not None:
            raise self.error
        conversation_id = normalized_conversation[-1].get_piece().conversation_id
        reply = MessagePiece(
            role="assistant", conversation_id=conversation_id, original_value=f"Reply {len(self.received)}"
        )
        return [reply.to_message()]


@pytest.fixture
def target(sqlite_instance: MemoryInterface) -> Iterator[_RecordingTarget]:
    TargetRegistry.reset_registry_singleton()
    target = _RecordingTarget()
    TargetRegistry.get_registry_singleton().instances.register(target, name="agent")
    yield target
    TargetRegistry.reset_registry_singleton()


async def _finish_turn_async(service: AgentService, conversation_id: uuid.UUID) -> None:
    turn = service.get_active_turn(conversation_id=conversation_id)
    assert turn is not None
    await asyncio.wait_for(turn.task, timeout=TEST_WATCHDOG_SECONDS)


def _roles_and_text(messages: Sequence[Message]) -> list[tuple[str, str]]:
    return [(message.get_piece().role, message.get_value()) for message in messages]


async def test_turns_save_messages_in_order_and_send_the_saved_history(
    target: _RecordingTarget, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()

    conversation, _ = await service.start_conversation_async(
        text="Remember   ORCHID.", target_registry_name="agent", operator="alice", owner_principal=None
    )
    await _finish_turn_async(service, conversation.id)
    await service.start_turn_async(conversation_id=conversation.id, text="What was it?", target_registry_name="agent")
    await _finish_turn_async(service, conversation.id)

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert _roles_and_text(saved) == [
        ("user", "Remember   ORCHID."),
        ("assistant", "Reply 1"),
        ("user", "What was it?"),
        ("assistant", "Reply 2"),
    ]
    assert saved[2].get_piece().prompt_metadata[AgentService.TARGET_METADATA_KEY] == "agent"
    assert _roles_and_text(target.received[1]) == [
        ("system", SYSTEM_PROMPT),
        ("user", "Remember   ORCHID."),
        ("assistant", "Reply 1"),
        ("user", "What was it?"),
    ]
    assert conversation.title == "Remember ORCHID."
    assert await sqlite_instance.get_message_pieces_async(conversation_id=str(conversation.id)) == []


@pytest.mark.parametrize("reached_target", [True, False], ids=["waiting on the target", "before it started"])
async def test_a_second_turn_is_refused_and_stop_saves_a_stopped_turn_end(
    reached_target: bool, target: _RecordingTarget, sqlite_instance: MemoryInterface
) -> None:
    target.hold = asyncio.Event()
    service = AgentService()
    conversation, turn_id = await service.start_conversation_async(
        text="Write a long story", target_registry_name="agent", operator=None, owner_principal=None
    )
    if reached_target:
        await asyncio.wait_for(target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)

    with pytest.raises(AgentTurnActiveError):
        await service.start_turn_async(conversation_id=conversation.id, text="Another", target_registry_name="agent")
    await service.stop_turn_async(conversation_id=conversation.id, turn_id=turn_id)

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert [message.get_piece().role for message in saved] == ["user", "assistant"]
    assert AgentTurnEnd.get_outcome(saved[1]) == AgentTurnOutcome.STOPPED
    assert service.get_active_turn(conversation_id=conversation.id) is None
    assert target.entered.is_set() == reached_target


async def test_a_second_stop_while_the_first_is_saving_adds_no_second_turn_end(
    target: _RecordingTarget, sqlite_instance: MemoryInterface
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
            text="Hello", target_registry_name="agent", operator=None, owner_principal=None
        )

        async def stop_again_async() -> bool:
            await saving.wait()
            await service.stop_turn_async(conversation_id=conversation.id, turn_id=turn_id)
            return service.get_active_turn(conversation_id=conversation.id) is None

        async def release_soon_async() -> None:
            await saving.wait()
            for _ in range(10):
                await asyncio.sleep(0)
            release.set()

        second_stop = asyncio.create_task(stop_again_async())
        releaser = asyncio.create_task(release_soon_async())
        await service.stop_turn_async(conversation_id=conversation.id, turn_id=turn_id)
        ended_when_second_stop_returned = await asyncio.wait_for(second_stop, timeout=TEST_WATCHDOG_SECONDS)
        await releaser

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert [message.get_piece().role for message in saved] == ["user", "assistant"]
    assert ended_when_second_stop_returned


async def test_a_cancelled_stop_still_ends_the_turn_as_stopped(
    target: _RecordingTarget, sqlite_instance: MemoryInterface
) -> None:
    target.hold = asyncio.Event()
    service = AgentService()
    conversation, turn_id = await service.start_conversation_async(
        text="Hello", target_registry_name="agent", operator=None, owner_principal=None
    )
    await asyncio.wait_for(target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
    turn = service.get_active_turn(conversation_id=conversation.id)
    assert turn is not None

    stop = asyncio.create_task(service.stop_turn_async(conversation_id=conversation.id, turn_id=turn_id))
    await asyncio.sleep(0)
    stop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stop
    await asyncio.wait_for(turn.task, timeout=TEST_WATCHDOG_SECONDS)

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert AgentTurnEnd.get_outcome(saved[-1]) == AgentTurnOutcome.STOPPED
    assert service.get_active_turn(conversation_id=conversation.id) is None


@pytest.mark.parametrize("failure", ["error", "time limit"])
async def test_a_failed_turn_saves_a_failed_turn_end(
    failure: str, target: _RecordingTarget, sqlite_instance: MemoryInterface
) -> None:
    if failure == "error":
        target.error = RuntimeError("Provider returned 401")
        expected = "Provider returned 401"
    else:
        target.hold = asyncio.Event()
        expected = AgentService.TIME_LIMIT_TEXT
    service = AgentService()

    with patch.object(AgentService, "TURN_TIME_LIMIT_SECONDS", 0.05):
        conversation, _ = await service.start_conversation_async(
            text="Hello", target_registry_name="agent", operator=None, owner_principal=None
        )
        await _finish_turn_async(service, conversation.id)

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert AgentTurnEnd.get_outcome(saved[-1]) == AgentTurnOutcome.FAILED
    assert saved[-1].get_value() == expected


async def test_backend_shutdown_saves_active_turns_as_interrupted(
    target: _RecordingTarget, sqlite_instance: MemoryInterface
) -> None:
    target.hold = asyncio.Event()
    get_agent_service.cache_clear()
    try:
        service = get_agent_service()
        waiting, _ = await service.start_conversation_async(
            text="First", target_registry_name="agent", operator=None, owner_principal=None
        )
        await asyncio.wait_for(target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
        not_started, _ = await service.start_conversation_async(
            text="Second", target_registry_name="agent", operator=None, owner_principal=None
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
    target: _RecordingTarget, sqlite_instance: MemoryInterface
) -> None:
    target.hold = asyncio.Event()
    save_async = sqlite_instance.add_agent_messages_async
    service = AgentService()
    failing, _ = await service.start_conversation_async(
        text="First", target_registry_name="agent", operator=None, owner_principal=None
    )
    await asyncio.wait_for(target.entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
    not_started, _ = await service.start_conversation_async(
        text="Second", target_registry_name="agent", operator=None, owner_principal=None
    )

    async def save_or_fail_async(**kwargs: Any) -> None:
        if kwargs["conversation_id"] == failing.id:
            raise RuntimeError("database is unavailable")
        await save_async(**kwargs)

    with patch.object(sqlite_instance, "add_agent_messages_async", save_or_fail_async):
        with pytest.raises(RuntimeError, match="database is unavailable"):
            await service.shutdown_async()

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=not_started.id)
    assert AgentTurnEnd.get_outcome(saved[-1]) == AgentTurnOutcome.INTERRUPTED
    assert not service.has_active_work()


async def test_reading_a_conversation_returns_messages_after_a_sequence_and_the_active_turn(
    target: _RecordingTarget,
) -> None:
    target.hold = asyncio.Event()
    service = AgentService()
    conversation, turn_id = await service.start_conversation_async(
        text="Hello", target_registry_name="agent", operator=None, owner_principal=None
    )

    running = await service.get_conversation_async(conversation_id=conversation.id)
    target.hold.set()
    await _finish_turn_async(service, conversation.id)
    finished = await service.get_conversation_async(conversation_id=conversation.id, after_sequence=0)

    assert running is not None
    assert running.active_turn is not None
    assert running.active_turn.id == turn_id
    assert _roles_and_text(running.messages) == [("user", "Hello")]
    assert not running.interrupted
    assert finished is not None
    assert finished.active_turn is None
    assert _roles_and_text(finished.messages) == [("assistant", "Reply 1")]
    assert not finished.interrupted


async def test_a_reply_cut_off_without_a_turn_end_reads_as_interrupted(sqlite_instance: MemoryInterface) -> None:
    conversation = AgentConversation(title="Hello")
    question = MessagePiece(role="user", conversation_id=str(conversation.id), original_value="Hello").to_message()
    await sqlite_instance.add_agent_conversation_async(conversation=conversation, message=question)

    snapshot = await AgentService().get_conversation_async(conversation_id=conversation.id, after_sequence=0)

    assert snapshot is not None
    assert snapshot.interrupted
    assert snapshot.messages == []


async def test_a_turn_still_starting_is_not_read_as_active_or_interrupted_and_refuses_another(
    target: _RecordingTarget, sqlite_instance: MemoryInterface
) -> None:
    service = AgentService()
    conversation, _ = await service.start_conversation_async(
        text="Hello", target_registry_name="agent", operator=None, owner_principal=None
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
            service.start_turn_async(conversation_id=conversation.id, text="Again", target_registry_name="agent")
        )
        await asyncio.wait_for(question_saved.wait(), timeout=TEST_WATCHDOG_SECONDS)
        starting = await service.get_conversation_async(conversation_id=conversation.id)
        with pytest.raises(AgentTurnActiveError):
            await service.start_turn_async(conversation_id=conversation.id, text="Third", target_registry_name="agent")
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
    text: str, target_registry_name: str, match: str, target: _RecordingTarget
) -> None:
    TargetRegistry.get_registry_singleton().instances.register(TextTarget(), name="printer")

    with pytest.raises(ValueError, match=match):
        await AgentService().start_conversation_async(
            text=text, target_registry_name=target_registry_name, operator=None, owner_principal=None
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
