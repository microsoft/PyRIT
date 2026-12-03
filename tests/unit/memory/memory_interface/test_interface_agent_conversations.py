# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import uuid
from datetime import UTC, datetime, timedelta

import pytest

from pyrit.common.pagination import DecodedKeysetCursor
from pyrit.memory import MemoryInterface
from pyrit.models import AgentConversation, AgentTurnEnd, AgentTurnOutcome, Message, MessagePiece

CREATED_AT = datetime(2026, 1, 1, tzinfo=UTC)
# (number, operator, updated day in January). Numbers become IDs, so 3 sorts before 2 at their shared time.
LISTED = [(1, "alice", 2), (2, "bob", 3), (3, "carol", 3), (4, "alice", 4), (5, None, 1)]


def _text_message(*, conversation: AgentConversation, role: str, text: str) -> Message:
    return MessagePiece(role=role, conversation_id=str(conversation.id), original_value=text).to_message()


async def _save_listed_async(memory: MemoryInterface) -> None:
    for number, operator, day in LISTED:
        conversation = AgentConversation(
            id=uuid.UUID(int=number),
            title=f"Conversation {number}",
            operator=operator,
            created_at=CREATED_AT,
            updated_at=datetime(2026, 1, day, tzinfo=UTC),
        )
        question = _text_message(conversation=conversation, role="user", text="Hello")
        await memory.add_agent_conversation_async(conversation=conversation, message=question)


def _numbers(page: list[tuple[AgentConversation, Message | None]]) -> list[int]:
    return [conversation.id.int for conversation, _ in page]


async def test_agent_messages_round_trip_in_consecutive_sequences(sqlite_instance: MemoryInterface) -> None:
    conversation = AgentConversation(
        title="Which targets do I have?", operator="alice", created_at=CREATED_AT, updated_at=CREATED_AT
    )
    question = _text_message(conversation=conversation, role="user", text="Which targets do I have?")
    reply = _text_message(conversation=conversation, role="assistant", text="Two OpenAI targets.")
    follow_up = _text_message(conversation=conversation, role="user", text="Use the first one.")
    stopped = AgentTurnEnd.build_message(
        conversation_id=str(conversation.id), outcome=AgentTurnOutcome.STOPPED, text="Stopped"
    )

    await sqlite_instance.add_agent_conversation_async(conversation=conversation, message=question)
    await sqlite_instance.add_agent_messages_async(conversation_id=conversation.id, messages=[reply])
    await sqlite_instance.add_agent_messages_async(conversation_id=conversation.id, messages=[follow_up, stopped])

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert [message.get_piece().sequence for message in saved] == [0, 1, 2, 3]
    assert saved == [question, reply, follow_up, stopped]
    after_reply = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id, after_sequence=1)
    assert after_reply == [follow_up, stopped]
    header = await sqlite_instance.get_agent_conversation_async(conversation_id=conversation.id)
    assert header is not None
    assert header.created_at == CREATED_AT
    assert header.updated_at > CREATED_AT
    assert await sqlite_instance.get_message_pieces_async(conversation_id=str(conversation.id)) == []


async def test_agent_message_pieces_read_back_in_the_order_they_were_saved(sqlite_instance: MemoryInterface) -> None:
    conversation = AgentConversation(title="Hello")
    question = _text_message(conversation=conversation, role="user", text="Hello")
    await sqlite_instance.add_agent_conversation_async(conversation=conversation, message=question)
    # A target can put a piece it made earlier after a later one, and pieces made together can share a time.
    made_at = [CREATED_AT, CREATED_AT - timedelta(seconds=1), CREATED_AT]
    reply = Message(
        message_pieces=[
            MessagePiece(role="assistant", conversation_id=str(conversation.id), original_value=text, timestamp=at)
            for text, at in zip(["first", "second", "third"], made_at, strict=True)
        ]
    )

    await sqlite_instance.add_agent_messages_async(conversation_id=conversation.id, messages=[reply])

    saved = await sqlite_instance.get_agent_messages_async(conversation_id=conversation.id)
    assert [piece.original_value for piece in saved[-1].message_pieces] == ["first", "second", "third"]


async def test_agent_conversation_operators_are_listed_once_each(sqlite_instance: MemoryInterface) -> None:
    await _save_listed_async(sqlite_instance)

    assert await sqlite_instance.get_agent_conversation_operators_async() == ["alice", "bob", "carol"]


async def test_add_agent_messages_to_unknown_conversation_raises(sqlite_instance: MemoryInterface) -> None:
    conversation = AgentConversation(title="Never saved")
    with pytest.raises(LookupError, match=str(conversation.id)):
        await sqlite_instance.add_agent_messages_async(
            conversation_id=conversation.id,
            messages=[_text_message(conversation=conversation, role="user", text="Hello")],
        )


async def test_add_agent_conversation_saves_nothing_when_its_message_fails(sqlite_instance: MemoryInterface) -> None:
    conversation = AgentConversation(title="Mismatched")
    other = AgentConversation(title="Other")
    with pytest.raises(ValueError, match="conversation"):
        await sqlite_instance.add_agent_conversation_async(
            conversation=conversation, message=_text_message(conversation=other, role="user", text="Hello")
        )
    assert await sqlite_instance.get_agent_conversation_async(conversation_id=conversation.id) is None


@pytest.mark.parametrize(
    ("operators", "expected"),
    [(["alice"], [4, 1]), (["alice", "bob"], [4, 2, 1]), (None, [4, 3, 2, 1, 5])],
    ids=["one operator", "several operators", "no operator"],
)
async def test_agent_conversations_list_newest_first_for_any_of_the_operators(
    operators: list[str] | None, expected: list[int], sqlite_instance: MemoryInterface
) -> None:
    await _save_listed_async(sqlite_instance)

    page = await sqlite_instance.get_agent_conversations_async(operators=operators, limit=10)

    assert _numbers(page) == expected


async def test_agent_conversations_page_after_a_position_without_gaps_or_repeats(
    sqlite_instance: MemoryInterface,
) -> None:
    await _save_listed_async(sqlite_instance)

    def after(page: list[tuple[AgentConversation, Message | None]]) -> DecodedKeysetCursor:
        last = page[-1][0]
        return DecodedKeysetCursor(timestamp=last.updated_at, identifier=str(last.id))

    first = await sqlite_instance.get_agent_conversations_async(limit=2)
    second = await sqlite_instance.get_agent_conversations_async(after=after(first), limit=2)
    third = await sqlite_instance.get_agent_conversations_async(after=after(second), limit=2)

    assert [_numbers(page) for page in (first, second, third)] == [[4, 3], [2, 1], [5]]
    assert await sqlite_instance.get_agent_conversations_async(after=after(third), limit=2) == []


async def test_agent_conversations_come_with_their_last_message(sqlite_instance: MemoryInterface) -> None:
    answered = AgentConversation(title="Which targets?")
    unanswered = AgentConversation(title="Hello")
    question = _text_message(conversation=answered, role="user", text="Which targets?")
    exchange = [
        _text_message(conversation=answered, role="assistant", text="Two."),
        _text_message(conversation=answered, role="user", text="Which ones?"),
    ]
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
    await sqlite_instance.add_agent_conversation_async(conversation=answered, message=question)
    await sqlite_instance.add_agent_messages_async(conversation_id=answered.id, messages=exchange)
    await sqlite_instance.add_agent_messages_async(conversation_id=answered.id, messages=[reply])
    await sqlite_instance.add_agent_conversation_async(conversation=unanswered, message=lone)

    page = await sqlite_instance.get_agent_conversations_async(limit=10)

    assert {conversation.id: last for conversation, last in page} == {answered.id: reply, unanswered.id: lone}
