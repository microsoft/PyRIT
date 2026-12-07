# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json

import pytest
from pydantic import ValidationError

from pyrit.models import (
    AgentConversation,
    AgentLookup,
    AgentMessageDetails,
    AgentOperatorMessage,
    AgentTurnEnd,
    AgentTurnOutcome,
    AttackPageReference,
    Message,
    MessagePiece,
)

CONVERSATION_ID = "5f0c6f1e-6a51-4d0b-9a55-6d4b0f6c2a10"
ASTRAL = "\U0001f600"  # two UTF-16 code units, like SQL Server counts NVARCHAR


@pytest.mark.parametrize(
    "fields",
    [
        {"title": " "},
        {"title": ASTRAL * 101},
        {"operator": ASTRAL * 65},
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


def test_get_outcome_reads_an_unknown_stored_outcome_as_none() -> None:
    message = AgentTurnEnd.build_message(
        conversation_id=CONVERSATION_ID, outcome=AgentTurnOutcome.FAILED, text="Provider returned 401"
    )
    message.get_piece().prompt_metadata[AgentTurnEnd.METADATA_KEY] = "completed"
    assert AgentTurnEnd.get_outcome(message) is None


def test_get_scans_reads_malformed_stored_scans_as_unknown() -> None:
    message = AgentTurnEnd.build_message(
        conversation_id=CONVERSATION_ID, outcome=AgentTurnOutcome.FAILED, text="Provider returned 401"
    )
    metadata = message.get_piece().prompt_metadata
    metadata[AgentTurnEnd.SCANS_METADATA_KEY] = ["scan-1", 7]
    assert AgentTurnEnd.get_scans(message) == ["scan-1", None]
    metadata[AgentTurnEnd.SCANS_METADATA_KEY] = "scan-1"
    assert AgentTurnEnd.get_scans(message) == []


def test_operator_message_reads_back_its_target_and_page() -> None:
    page = AttackPageReference(kind="attack", id="6f1c2a4e-9b7d-4e3a-8c5f-2d1e0b9a7c63")
    message = AgentOperatorMessage.build_message(
        conversation_id=CONVERSATION_ID, text="Why did this fail?", target_registry_name="agent", page_reference=page
    )
    assert AgentOperatorMessage.get_target_registry_name(message) == "agent"
    assert AgentOperatorMessage.get_page_reference(message) == page


@pytest.mark.parametrize("stored", [{"kind": "dashboard", "id": "x"}, {"kind": "attack", "id": "not-a-uuid"}, "attack"])
def test_get_page_reference_reads_an_unknown_stored_page_as_none(stored: object) -> None:
    message = AgentOperatorMessage.build_message(
        conversation_id=CONVERSATION_ID, text="Hello", target_registry_name="agent"
    )
    message.get_piece().prompt_metadata[AgentOperatorMessage.PAGE_REFERENCE_METADATA_KEY] = stored
    assert AgentOperatorMessage.get_page_reference(message) is None
    assert AgentOperatorMessage.page_notes(conversation_id=CONVERSATION_ID, message=message) == []


def _sequenced(message: Message, sequence: int) -> Message:
    for piece in message.message_pieces:
        piece.sequence = sequence
    return message


def _call(call_id: str, name: str) -> Message:
    content = {"type": "function_call", "call_id": call_id, "name": name, "arguments": json.dumps({"id": call_id})}
    return MessagePiece(
        role="assistant",
        conversation_id=CONVERSATION_ID,
        original_value=json.dumps(content),
        original_value_data_type="function_call",
    ).to_message()


def _output(call_id: str, output: object) -> Message:
    content = {"type": "function_call_output", "call_id": call_id, "output": output}
    return MessagePiece(
        role="tool",
        conversation_id=CONVERSATION_ID,
        original_value=json.dumps(content),
        original_value_data_type="function_call_output",
    ).to_message()


def test_describe_presents_targets_turn_ends_unanswered_questions_and_lookups() -> None:
    messages = [
        AgentOperatorMessage.build_message(conversation_id=CONVERSATION_ID, text="First", target_registry_name="a"),
        AgentOperatorMessage.build_message(conversation_id=CONVERSATION_ID, text="Second", target_registry_name="a"),
        _call("ok", "list_attacks"),
        _output("ok", {"items": []}),
        _call("bad", "get_attack"),
        _output("bad", {"content": [], "is_error": True}),
        _call("unanswered", "get_scan"),
        AgentTurnEnd.build_message(conversation_id=CONVERSATION_ID, outcome=AgentTurnOutcome.STOPPED, text="Stopped"),
    ]
    details = AgentMessageDetails.describe([_sequenced(m, i) for i, m in enumerate(messages)])

    assert [detail.sequence for detail in details] == list(range(len(messages)))
    assert [detail.target_registry_name for detail in details[:3]] == ["a", "a", None]
    assert [detail.follows_unanswered for detail in details[:3]] == [False, True, False]
    assert details[2].lookups == [AgentLookup(name="list_attacks", arguments={"id": "ok"}, failed=False)]
    assert details[4].lookups == [AgentLookup(name="get_attack", arguments={"id": "bad"}, failed=True)]
    assert details[6].lookups[0].failed
    assert [detail.turn_end for detail in details] == [None] * 7 + [AgentTurnOutcome.STOPPED]


def _call_piece(content: dict[str, object]) -> Message:
    return MessagePiece(
        role="assistant",
        conversation_id=CONVERSATION_ID,
        original_value=json.dumps(content),
        original_value_data_type="function_call",
    ).to_message()


def _not_run_output(call_id: str) -> Message:
    message = _output(call_id, {"error": "malformed_arguments"})
    message.get_piece().prompt_metadata["pyrit_tool_execution"] = {"invoked": False}
    return message


def test_describe_marks_a_call_failed_unless_its_result_shows_it_ran_without_an_error() -> None:
    mcp_ok = {"content": [{"type": "text", "text": '{"id":"run-1"}'}], "is_error": False}
    messages = [
        _call("c1", "start_scenario_run"),
        _output("c1", json.dumps(mcp_ok)),
        _call("c2", "list_targets"),
        _output("c2", {"error": "tool_infrastructure_error"}),
        _call_piece({"type": "function_call", "call_id": "c3", "name": "get_target", "arguments": '{"name'}),
        _not_run_output("c3"),
        _call("c4", "get_attack"),
        _output("c4", "plain text"),
    ]
    details = AgentMessageDetails.describe([_sequenced(m, i) for i, m in enumerate(messages)])

    assert [lookup for detail in details for lookup in detail.lookups] == [
        AgentLookup(name="start_scenario_run", arguments={"id": "c1"}, failed=False),
        AgentLookup(name="list_targets", arguments={"id": "c2"}, failed=True),
        AgentLookup(name="get_target", arguments={}, failed=True),
        AgentLookup(name="get_attack", arguments={"id": "c4"}, failed=False),
    ]


def test_describe_matches_each_result_to_the_latest_call_before_it_with_its_id() -> None:
    messages = [_call("call_0", "start_scenario_run"), _not_run_output("call_0")]
    messages += [_call("call_0", "start_scenario_run"), _output("call_0", {"id": "run-1"})]
    details = AgentMessageDetails.describe([_sequenced(m, i) for i, m in enumerate(messages)])

    assert [details[0].lookups[0].failed, details[2].lookups[0].failed] == [True, False]


def test_describe_reads_calls_in_the_chat_completions_shape() -> None:
    call = {"type": "function", "id": "call-1", "function": {"name": "list_scenarios", "arguments": '{"limit":50}'}}
    messages = [_call_piece(call), _output("call-1", {"items": []})]
    details = AgentMessageDetails.describe([_sequenced(m, i) for i, m in enumerate(messages)])

    assert details[0].lookups == [AgentLookup(name="list_scenarios", arguments={"limit": 50}, failed=False)]
