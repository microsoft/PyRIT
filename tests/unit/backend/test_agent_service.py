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
    make_agent_title,
)
from pyrit.memory import MemoryInterface
from pyrit.models import AgentTurnEnd, AgentTurnOutcome, Message, MessagePiece, PromptDataType, TargetCapabilities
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


async def test_a_turn_end_is_saved_even_if_the_turn_is_cancelled_while_saving_it(
    target: _RecordingTarget, sqlite_instance: MemoryInterface
) -> None:
    target.error = RuntimeError("Provider returned 401")
    save_async = sqlite_instance.add_agent_messages_async
    saving, release = asyncio.Event(), asyncio.Event()

    async def held_save_async(**kwargs: Any) -> None:
        saving.set()
        await release.wait()
        await save_async(**kwargs)

    service = AgentService()
    with patch.object(sqlite_instance, "add_agent_messages_async", held_save_async):
        conversation, _ = await service.start_conversation_async(
            text="Hello", target_registry_name="agent", operator=None, owner_principal=None
        )
        turn = service.get_active_turn(conversation_id=conversation.id)
        assert turn is not None
        await asyncio.wait_for(saving.wait(), timeout=TEST_WATCHDOG_SECONDS)
        turn.task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(turn.task, timeout=TEST_WATCHDOG_SECONDS)

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert AgentTurnEnd.get_outcome(saved[-1]) == AgentTurnOutcome.FAILED
    assert service.get_active_turn(conversation_id=conversation.id) is None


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
