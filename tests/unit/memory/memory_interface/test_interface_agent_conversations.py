# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from datetime import UTC, datetime

import pytest

from pyrit.memory import MemoryInterface
from pyrit.models import AgentConversation, AgentTurnEnd, AgentTurnOutcome, Message, MessagePiece

CREATED_AT = datetime(2026, 1, 1, tzinfo=UTC)


def _text_message(*, conversation: AgentConversation, role: str, text: str) -> Message:
    return MessagePiece(role=role, conversation_id=str(conversation.id), original_value=text).to_message()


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
