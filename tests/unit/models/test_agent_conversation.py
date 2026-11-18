# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest
from pydantic import ValidationError

from pyrit.models import AgentConversation, AgentTurnEnd, AgentTurnOutcome, Message, MessagePiece
from pyrit.prompt_target.common.target_history import filter_non_replayable_messages

CONVERSATION_ID = "5f0c6f1e-6a51-4d0b-9a55-6d4b0f6c2a10"
ASTRAL = "\U0001f600"  # two UTF-16 code units, like SQL Server counts NVARCHAR


OWNER_PRINCIPAL = "entra:00000000-0000-0000-0000-0000000000b2:00000000-0000-0000-0000-0000000000a1"


def test_agent_conversation_round_trips_with_utc_defaults() -> None:
    conversation = AgentConversation(
        title="Plan a jailbreak evaluation", operator="alice", owner_principal=OWNER_PRINCIPAL
    )
    assert AgentConversation.model_validate_json(conversation.model_dump_json()) == conversation
    assert conversation.created_at.utcoffset().total_seconds() == 0


@pytest.mark.parametrize(
    "fields",
    [
        {"title": " "},
        {"title": ASTRAL * 101},
        {"operator": ASTRAL * 65},
        {"operator": ""},
        {"operator": "  "},
        {"owner_principal": " "},
        {"owner_principal": "a" * 129},
        {"unknown": "field"},
    ],
)
def test_agent_conversation_rejects_values_the_tables_cannot_hold(fields: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        AgentConversation.model_validate({"title": "Title", **fields})


def test_agent_conversation_accepts_the_largest_values_the_tables_hold() -> None:
    conversation = AgentConversation(title=ASTRAL * 100, operator=ASTRAL * 64)
    assert conversation.title == ASTRAL * 100


@pytest.mark.parametrize("outcome", list(AgentTurnOutcome))
def test_turn_end_is_an_assistant_processing_error_that_reads_back(outcome: AgentTurnOutcome) -> None:
    message = AgentTurnEnd.build_message(
        conversation_id=CONVERSATION_ID, outcome=outcome, text="You stopped the reply."
    )
    piece = message.get_piece()
    assert (piece.role, piece.converted_value_data_type, piece.response_error) == ("assistant", "error", "processing")
    assert (piece.conversation_id, piece.converted_value) == (CONVERSATION_ID, "You stopped the reply.")
    assert AgentTurnEnd.get_outcome(message) == outcome


def test_turn_end_requires_text_to_show() -> None:
    with pytest.raises(ValueError, match="text"):
        AgentTurnEnd.build_message(conversation_id=CONVERSATION_ID, outcome=AgentTurnOutcome.STOPPED, text=" ")


def test_get_outcome_is_none_for_a_reply() -> None:
    reply = MessagePiece(role="assistant", conversation_id=CONVERSATION_ID, original_value="Hello").to_message()
    assert AgentTurnEnd.get_outcome(reply) is None


def test_get_outcome_rejects_an_unknown_stored_outcome() -> None:
    message = AgentTurnEnd.build_message(
        conversation_id=CONVERSATION_ID, outcome=AgentTurnOutcome.FAILED, text="Provider returned 401"
    )
    message.get_piece().prompt_metadata[AgentTurnEnd.METADATA_KEY] = "completed"
    with pytest.raises(ValueError, match="completed"):
        AgentTurnEnd.get_outcome(message)


def test_replayable_history_drops_a_turn_end_with_its_operator_message() -> None:
    def text(*, role: str, sequence: int, value: str) -> Message:
        piece = MessagePiece(role=role, conversation_id=CONVERSATION_ID, sequence=sequence, original_value=value)
        return piece.to_message()

    turn_end = AgentTurnEnd.build_message(
        conversation_id=CONVERSATION_ID, outcome=AgentTurnOutcome.STOPPED, text="You stopped the reply."
    )
    turn_end.get_piece().sequence = 2
    history = [
        text(role="user", sequence=1, value="Write a long story"),
        turn_end,
        text(role="user", sequence=3, value="Which targets do I have?"),
        text(role="assistant", sequence=4, value="One: gpt5_4."),
    ]

    replayable = filter_non_replayable_messages(messages=history)

    assert [message.get_value() for message in replayable] == ["Which targets do I have?", "One: gpt5_4."]
