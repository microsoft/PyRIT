# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from pyrit.memory.memory_models import AgentConversationEntry, AgentMessageEntry
from pyrit.memory.migration import run_schema_migrations
from pyrit.models import AgentConversation, AgentTurnEnd, AgentTurnOutcome, MessagePiece


def test_agent_conversation_round_trips_through_sqlite() -> None:
    conversation = AgentConversation(title="Which targets do I have?", operator="alice", owner_principal="local")
    question = MessagePiece(
        role="user",
        conversation_id=str(conversation.id),
        sequence=0,
        original_value="Which targets do I have? \U0001f600",
        prompt_metadata={"agent_target_registry_name": "azure_openai_gpt5_4", "page": {"kind": "page"}},
    )
    turn_end = AgentTurnEnd.build_message(
        conversation_id=str(conversation.id), outcome=AgentTurnOutcome.FAILED, text="Provider returned 401"
    ).get_piece()
    turn_end.sequence = 1
    engine = sa.create_engine("sqlite:///:memory:")
    try:
        run_schema_migrations(engine=engine)
        with Session(engine) as session:
            session.add(AgentConversationEntry(conversation))
            session.add_all([AgentMessageEntry(question), AgentMessageEntry(turn_end)])
            session.commit()
        with Session(engine) as session:
            assert session.scalars(sa.select(AgentConversationEntry)).one().get_agent_conversation() == conversation
            stored = session.scalars(sa.select(AgentMessageEntry).order_by(AgentMessageEntry.sequence)).all()
            assert [entry.get_message_piece() for entry in stored] == [question, turn_end]
    finally:
        engine.dispose()


def test_message_entry_requires_a_conversation_id() -> None:
    with pytest.raises(ValueError, match="conversation"):
        AgentMessageEntry(MessagePiece(role="user", original_value="Hi", sequence=0))
