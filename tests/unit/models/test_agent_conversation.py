# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json

import pytest
from pydantic import ValidationError

from pyrit.models import (
    CoPyRITAgentConversation,
    CoPyRITAgentLookup,
    CoPyRITAgentMessageContext,
    CoPyRITAgentMessageDetails,
    CoPyRITAgentTurnEnd,
    CoPyRITAgentTurnOutcome,
    Message,
    MessagePiece,
)
from pyrit.models.agent_conversation import CoPyRITAttackPageReference

CONVERSATION_ID = "5f0c6f1e-6a51-4d0b-9a55-6d4b0f6c2a10"
ASTRAL = "\U0001f600"  # two UTF-16 code units, like SQL Server counts NVARCHAR
STOPPED = CoPyRITAgentTurnOutcome.STOPPED
INTERRUPTED = CoPyRITAgentTurnOutcome.INTERRUPTED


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
        CoPyRITAgentConversation.model_validate({"title": "Title", **fields})


def test_agent_conversation_accepts_the_largest_values_the_tables_hold() -> None:
    conversation = CoPyRITAgentConversation(title=ASTRAL * 100, operator=ASTRAL * 64)
    assert conversation.title == ASTRAL * 100


@pytest.mark.parametrize("outcome", list(CoPyRITAgentTurnOutcome))
def test_turn_end_is_an_assistant_processing_error_that_reads_back(outcome: CoPyRITAgentTurnOutcome) -> None:
    message = CoPyRITAgentTurnEnd(outcome=outcome).build_message(
        conversation_id=CONVERSATION_ID, text="You stopped the reply."
    )
    piece = message.get_piece()
    assert (piece.role, piece.converted_value_data_type, piece.response_error) == ("assistant", "error", "processing")
    assert (piece.conversation_id, piece.converted_value) == (CONVERSATION_ID, "You stopped the reply.")
    assert piece.prompt_metadata == {"pyrit_copyrit_turn_end": {"outcome": outcome.value}}
    assert CoPyRITAgentTurnEnd.from_message(message) == CoPyRITAgentTurnEnd(outcome=outcome)


def test_turn_end_requires_text_to_show() -> None:
    with pytest.raises(ValueError, match="text"):
        CoPyRITAgentTurnEnd(outcome=CoPyRITAgentTurnOutcome.STOPPED).build_message(
            conversation_id=CONVERSATION_ID, text=" "
        )


@pytest.mark.parametrize("stored", [{"outcome": "completed"}, {}, "stopped", None])
def test_turn_end_reads_a_missing_or_unknown_stored_outcome_as_unset(stored: object) -> None:
    assert CoPyRITAgentTurnEnd.from_metadata(metadata={"pyrit_copyrit_turn_end": stored}) is None


def test_operator_message_reads_back_its_target_and_page() -> None:
    page = CoPyRITAttackPageReference(kind="attack", id="6f1c2a4e-9b7d-4e3a-8c5f-2d1e0b9a7c63")
    context = CoPyRITAgentMessageContext(target_registry_name="agent", page_reference=page)
    message = context.build_message(conversation_id=CONVERSATION_ID, text="Why did this fail?")

    assert message.get_piece().prompt_metadata == {
        "pyrit_copyrit_message": {
            "target_registry_name": "agent",
            "page_reference": {"kind": "attack", "id": "6f1c2a4e-9b7d-4e3a-8c5f-2d1e0b9a7c63"},
        }
    }
    assert CoPyRITAgentMessageContext.from_message(message) == context


@pytest.mark.parametrize("stored", [{"kind": "dashboard", "id": "x"}, {"kind": "attack", "id": "not-a-uuid"}, "attack"])
def test_operator_message_reads_an_unknown_stored_page_as_unset(stored: object) -> None:
    metadata = {"pyrit_copyrit_message": {"target_registry_name": "agent", "page_reference": stored, "added": 1}}
    message = MessagePiece(
        role="user", conversation_id=CONVERSATION_ID, original_value="Hello", prompt_metadata=metadata
    ).to_message()

    context = CoPyRITAgentMessageContext.from_message(message)

    assert context == CoPyRITAgentMessageContext(target_registry_name="agent")
    assert context.page_notes(conversation_id=CONVERSATION_ID) == []


def _sequenced(message: Message, sequence: int) -> Message:
    for piece in message.message_pieces:
        piece.sequence = sequence
    return message


def _question(text: str) -> Message:
    return CoPyRITAgentMessageContext(target_registry_name="a").build_message(
        conversation_id=CONVERSATION_ID, text=text
    )


def _reply(text: str) -> Message:
    return MessagePiece(role="assistant", conversation_id=CONVERSATION_ID, original_value=text).to_message()


def test_a_question_cut_off_before_another_question_and_its_reply_reads_as_unanswered_everywhere() -> None:
    unsequenced = [_question("First"), _question("Second"), _reply("Answer")]
    messages = [_sequenced(m, i) for i, m in enumerate(unsequenced)]

    sent = CoPyRITAgentTurnEnd.history_with_notes(conversation_id=CONVERSATION_ID, history=messages)

    assert CoPyRITAgentMessageDetails.unanswered(messages) == [True, False, False]
    assert [detail.follows_unanswered for detail in CoPyRITAgentMessageDetails.describe(messages)] == [
        False,
        True,
        False,
    ]
    assert [message.get_value() for message in sent] == [
        "First",
        CoPyRITAgentTurnEnd.NOTES[INTERRUPTED],
        "Second",
        "Answer",
    ]
    assert CoPyRITAgentMessageDetails.last_outcome(messages) is None
    assert CoPyRITAgentMessageDetails.last_outcome(messages[:1]) is INTERRUPTED


def _call(call_id: str, name: str) -> Message:
    arguments = {"id": call_id}
    return _call_piece({"type": "function_call", "call_id": call_id, "name": name, "arguments": json.dumps(arguments)})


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
        _question("First"),
        _question("Second"),
        _call("ok", "list_attacks"),
        _output("ok", {"items": []}),
        _call("bad", "get_attack"),
        _output("bad", {"content": [], "is_error": True}),
        _call("unanswered", "get_scan"),
        CoPyRITAgentTurnEnd(outcome=STOPPED).build_message(conversation_id=CONVERSATION_ID, text="Stopped"),
    ]
    details = CoPyRITAgentMessageDetails.describe([_sequenced(m, i) for i, m in enumerate(messages)])

    assert [detail.sequence for detail in details] == list(range(len(messages)))
    assert [detail.target_registry_name for detail in details[:3]] == ["a", "a", None]
    assert [detail.follows_unanswered for detail in details[:3]] == [False, True, False]
    assert details[2].lookups == [CoPyRITAgentLookup(name="list_attacks", arguments={"id": "ok"}, failed=False)]
    assert details[4].lookups == [CoPyRITAgentLookup(name="get_attack", arguments={"id": "bad"}, failed=True)]
    assert details[6].lookups[0].failed
    assert [detail.turn_end for detail in details] == [None] * 7 + [STOPPED]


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
        _call("c1", "get_scenario_run"),
        _output("c1", json.dumps(mcp_ok)),
        _call("c2", "list_targets"),
        _output("c2", {"error": "tool_infrastructure_error"}),
        _call_piece({"type": "function_call", "call_id": "c3", "name": "get_target", "arguments": '{"name'}),
        _not_run_output("c3"),
        _call("c4", "get_attack"),
        _output("c4", "plain text"),
    ]
    details = CoPyRITAgentMessageDetails.describe([_sequenced(m, i) for i, m in enumerate(messages)])

    assert [lookup for detail in details for lookup in detail.lookups] == [
        CoPyRITAgentLookup(name="get_scenario_run", arguments={"id": "c1"}, failed=False),
        CoPyRITAgentLookup(name="list_targets", arguments={"id": "c2"}, failed=True),
        CoPyRITAgentLookup(name="get_target", arguments={}, failed=True),
        CoPyRITAgentLookup(name="get_attack", arguments={"id": "c4"}, failed=False),
    ]


def test_describe_matches_each_result_to_the_latest_call_before_it_with_its_id() -> None:
    messages = [_call("call_0", "get_scenario_run"), _not_run_output("call_0")]
    messages += [_call("call_0", "get_scenario_run"), _output("call_0", {"id": "run-1"})]
    details = CoPyRITAgentMessageDetails.describe([_sequenced(m, i) for i, m in enumerate(messages)])

    assert [details[0].lookups[0].failed, details[2].lookups[0].failed] == [True, False]


@pytest.mark.parametrize("first_name", ["get_scan", ""])
def test_calls_sharing_an_id_in_one_response_are_answered_in_order(first_name: str) -> None:
    calls = Message(
        message_pieces=[_call("call_0", first_name).get_piece(), _call("call_0", "list_attacks").get_piece()]
    )
    messages = [calls, _not_run_output("call_0"), _output("call_0", {"items": []})]

    details = CoPyRITAgentMessageDetails.describe(messages)
    summarized = CoPyRITAgentMessageDetails.messages_for_other_readers(messages)

    # A call without a name is not shown, but its result is still not another call's.
    shown = [("get_scan", True)] if first_name else []
    assert [(lookup.name, lookup.failed) for lookup in details[0].lookups] == [*shown, ("list_attacks", False)]
    assert [json.loads(json.loads(message.get_value())["output"]) for message in summarized[1:]] == [
        {"tool": first_name or None, "status": "failed"},
        {"tool": "list_attacks", "status": "succeeded"},
    ]


def test_a_result_answers_the_latest_unsaved_response_that_used_its_id() -> None:
    # Messages of a running turn are not saved yet, so they all have the same sequence.
    messages = [_call("call_0", "get_scan"), _call("call_0", "list_attacks"), _output("call_0", {"items": []})]
    details = CoPyRITAgentMessageDetails.describe(messages)

    assert [detail.lookups[0].failed for detail in details[:2]] == [True, False]


def test_describe_reads_calls_in_the_chat_completions_shape() -> None:
    call = {"type": "function", "id": "call-1", "function": {"name": "list_scenarios", "arguments": '{"limit":50}'}}
    messages = [_call_piece(call), _output("call-1", {"items": []})]
    details = CoPyRITAgentMessageDetails.describe([_sequenced(m, i) for i, m in enumerate(messages)])

    assert details[0].lookups == [CoPyRITAgentLookup(name="list_scenarios", arguments={"limit": 50}, failed=False)]


def _mcp_output(call_id: str, result: object, *, is_error: bool = False) -> Message:
    return _output(
        call_id, json.dumps({"content": [{"type": "text", "text": json.dumps(result)}], "is_error": is_error})
    )


def test_other_readers_get_tool_calls_as_saved_and_results_as_tool_and_status() -> None:
    messages = [
        _call("c2", "list_targets"),
        _mcp_output("c2", {"items": [{"target_registry_name": "private"}]}),
        _call("c3", "get_target"),
        _mcp_output("c3", {"detail": "not found"}, is_error=True),
        _output("orphan", "private"),
    ]

    summarized = CoPyRITAgentMessageDetails.messages_for_other_readers(messages)

    outputs = [json.loads(summarized[index].get_value()) for index in (1, 3, 4)]
    assert [output.get("call_id") for output in outputs] == ["c2", "c3", "orphan"]
    assert [json.loads(output["output"]) for output in outputs] == [
        {"tool": "list_targets", "status": "succeeded"},
        {"tool": "get_target", "status": "failed"},
        {"tool": None, "status": "failed"},
    ]
    calls = (0, 2)
    assert [summarized[index].get_value() for index in calls] == [messages[index].get_value() for index in calls]
    assert "private" in messages[1].get_value()
