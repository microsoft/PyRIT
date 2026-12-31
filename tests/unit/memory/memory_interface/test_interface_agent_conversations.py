# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import uuid
from datetime import UTC, datetime

import pytest
from unit.mocks import save_agent_conversation_async

from pyrit.common.pagination import DecodedKeysetCursor
from pyrit.memory import MemoryInterface
from pyrit.models import CoPyRITAgentConversation, Message, MessagePiece

CREATED_AT = datetime(2026, 1, 1, tzinfo=UTC)
# (number, operator, updated day in January). Numbers become IDs, so 3 sorts before 2 at their shared time.
LISTED = [(1, "alice", 2), (2, "bob", 3), (3, "carol", 3), (4, "alice", 4), (5, None, 1)]


def _text_message(*, conversation: CoPyRITAgentConversation, role: str, text: str) -> Message:
    return MessagePiece(role=role, conversation_id=str(conversation.id), original_value=text).to_message()


async def _save_listed_async(memory: MemoryInterface) -> None:
    for number, operator, day in LISTED:
        conversation = CoPyRITAgentConversation(
            id=uuid.UUID(int=number),
            title=f"Conversation {number}",
            operator=operator,
            created_at=CREATED_AT,
            updated_at=datetime(2026, 1, day, tzinfo=UTC),
        )
        question = _text_message(conversation=conversation, role="user", text="Hello")
        await save_agent_conversation_async(memory=memory, conversation=conversation, messages=[question])


def _numbers(page: list[tuple[CoPyRITAgentConversation, Message | None]]) -> list[int]:
    return [conversation.id.int for conversation, _ in page]


async def test_agent_conversation_header_round_trips_and_is_marked_updated(sqlite_instance: MemoryInterface) -> None:
    conversation = CoPyRITAgentConversation(
        title="Which targets do I have?", operator="alice", created_at=CREATED_AT, updated_at=CREATED_AT
    )
    question = _text_message(conversation=conversation, role="user", text="Hello")
    await sqlite_instance.add_copyrit_agent_conversation_async(conversation=conversation, first_message=question)

    assert await sqlite_instance.get_copyrit_agent_conversation_async(conversation_id=conversation.id) == conversation
    await sqlite_instance.mark_copyrit_agent_conversation_updated_async(conversation_id=conversation.id)
    header = await sqlite_instance.get_copyrit_agent_conversation_async(conversation_id=conversation.id)
    assert header is not None
    assert header.created_at == CREATED_AT
    assert header.updated_at > CREATED_AT


async def test_marking_an_unknown_agent_conversation_updated_raises(sqlite_instance: MemoryInterface) -> None:
    conversation = CoPyRITAgentConversation(title="Never saved")
    with pytest.raises(LookupError, match=str(conversation.id)):
        await sqlite_instance.mark_copyrit_agent_conversation_updated_async(conversation_id=conversation.id)


@pytest.mark.parametrize("invalid", ["different conversation", "assistant", "ephemeral"])
async def test_invalid_first_question_does_not_create_an_agent_conversation_async(
    sqlite_instance: MemoryInterface, invalid: str
) -> None:
    conversation = CoPyRITAgentConversation(title="Hello")
    question = MessagePiece(
        role="assistant" if invalid == "assistant" else "user",
        conversation_id=str(uuid.uuid4() if invalid == "different conversation" else conversation.id),
        original_value="Hello",
        not_in_memory=invalid == "ephemeral",
    )
    with pytest.raises(ValueError, match="first message"):
        await sqlite_instance.add_copyrit_agent_conversation_async(
            conversation=conversation, first_message=question.to_message()
        )
    assert await sqlite_instance.get_copyrit_agent_conversation_async(conversation_id=conversation.id) is None
    assert await sqlite_instance.get_message_pieces_async() == []


async def test_agent_conversation_operators_are_listed_once_each(sqlite_instance: MemoryInterface) -> None:
    await _save_listed_async(sqlite_instance)

    assert await sqlite_instance.get_copyrit_agent_conversation_operators_async() == ["alice", "bob", "carol"]


async def test_agent_conversations_page_after_a_position_without_gaps_or_repeats(
    sqlite_instance: MemoryInterface,
) -> None:
    await _save_listed_async(sqlite_instance)

    def after(page: list[tuple[CoPyRITAgentConversation, Message | None]]) -> DecodedKeysetCursor:
        last = page[-1][0]
        return DecodedKeysetCursor(timestamp=last.updated_at, identifier=str(last.id))

    first = await sqlite_instance.get_copyrit_agent_conversations_async(limit=2)
    second = await sqlite_instance.get_copyrit_agent_conversations_async(after=after(first), limit=2)
    third = await sqlite_instance.get_copyrit_agent_conversations_async(after=after(second), limit=2)

    assert [_numbers(page) for page in (first, second, third)] == [[4, 3], [2, 1], [5]]
    assert await sqlite_instance.get_copyrit_agent_conversations_async(after=after(third), limit=2) == []


async def test_agent_conversations_come_with_their_last_saved_message(sqlite_instance: MemoryInterface) -> None:
    answered = CoPyRITAgentConversation(title="Which targets?")
    unanswered = CoPyRITAgentConversation(title="Hello")
    question = _text_message(conversation=answered, role="user", text="Which targets?")
    reply = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                conversation_id=str(answered.id),
                original_value=text,
                timestamp=datetime(2026, 1, 1, second=second, tzinfo=UTC),
            )
            for second, text in [(1, "chat"), (2, "and responses.")]
        ]
    )
    lone = _text_message(conversation=unanswered, role="user", text="Hello")
    await save_agent_conversation_async(memory=sqlite_instance, conversation=answered, messages=[question, reply])
    await save_agent_conversation_async(memory=sqlite_instance, conversation=unanswered, messages=[lone])

    page = await sqlite_instance.get_copyrit_agent_conversations_async(limit=10)

    assert {conversation.id: last for conversation, last in page} == {answered.id: reply, unanswered.id: lone}
