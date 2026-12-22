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
    CoPyRITProposalDecision,
    CoPyRITProposalStart,
    CoPyRITScanProposal,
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


@pytest.mark.parametrize(
    "stored",
    [
        {"proposal_id": "p1"},
        {"proposal_id": "p1", "status": "started"},
        {"proposal_id": "p1", "status": "starting", "scenario_result_id": "s1"},
        {"proposal_id": "p1", "status": "queued"},
        "p1",
    ],
)
def test_proposal_start_reads_an_incomplete_stored_start_as_unset(stored: object) -> None:
    assert CoPyRITProposalStart.from_metadata(metadata={"pyrit_copyrit_proposal_start": stored}) is None


@pytest.mark.parametrize(
    "stored",
    [
        {"proposal_id": "p1", "status": "starting", "detail": "Refused."},
        {"proposal_id": "p1", "status": "started", "scenario_result_id": "s1", "detail": "Refused."},
    ],
    ids=["starting", "started"],
)
def test_proposal_start_gives_a_reason_only_when_refused(stored: dict[str, str]) -> None:
    with pytest.raises(ValidationError, match="Only a refused record gives a reason"):
        CoPyRITProposalStart.model_validate(stored)
    assert CoPyRITProposalStart.from_metadata(metadata={"pyrit_copyrit_proposal_start": stored}) is None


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


_STARTED = CoPyRITProposalStart(proposal_id="p1", status="started", scenario_result_id="s1")


@pytest.mark.parametrize("scan_started", [False, True], ids=["questions only", "a scan started in between"])
def test_a_question_cut_off_before_another_question_and_its_reply_reads_as_unanswered_everywhere(
    scan_started: bool,
) -> None:
    # A scan the operator started from an earlier proposal is recorded between turns, and isn't a reply.
    between = [_STARTED.build_message(conversation_id=CONVERSATION_ID)] if scan_started else []
    unsequenced = [_question("First"), *between, _question("Second"), _reply("Answer")]
    messages = [_sequenced(m, i) for i, m in enumerate(unsequenced)]

    sent = CoPyRITAgentTurnEnd.history_with_notes(conversation_id=CONVERSATION_ID, history=messages)

    assert CoPyRITAgentMessageDetails.unanswered(messages) == [True, *[False] * len(between), False, False]
    assert [detail.follows_unanswered for detail in CoPyRITAgentMessageDetails.describe(messages)] == [
        False,
        *[False] * len(between),
        True,
        False,
    ]
    assert [message.get_value() for message in sent] == [
        "First",
        CoPyRITAgentTurnEnd.NOTES[INTERRUPTED],
        *[_STARTED.note()] * len(between),
        "Second",
        "Answer",
    ]
    assert CoPyRITAgentMessageDetails.last_outcome(messages) is None
    assert CoPyRITAgentMessageDetails.last_outcome(messages[: 1 + len(between)]) is INTERRUPTED


@pytest.mark.parametrize(
    "decision",
    [_STARTED, CoPyRITProposalDecision(proposal_id="p1", status="dismissed")],
    ids=["start", "dismiss"],
)
def test_a_decision_after_a_cut_off_tool_round_does_not_hide_the_interruption(
    decision: CoPyRITProposalStart | CoPyRITProposalDecision,
) -> None:
    unsequenced = [
        _question("First"),
        _call("c1", "list_targets"),
        _output("c1", {"items": []}),
        decision.build_message(conversation_id=CONVERSATION_ID),
    ]
    messages = [_sequenced(m, i) for i, m in enumerate(unsequenced)]

    sent = CoPyRITAgentTurnEnd.history_with_notes(conversation_id=CONVERSATION_ID, history=messages)

    assert CoPyRITAgentMessageDetails.unanswered(messages) == [False, False, True, False]
    assert [message.get_value() for message in sent][-2:] == [CoPyRITAgentTurnEnd.NOTES[INTERRUPTED], decision.note()]
    assert CoPyRITAgentMessageDetails.last_outcome(messages) is INTERRUPTED


def test_only_a_start_left_unfinished_or_refused_tells_the_agent_so() -> None:
    starting = CoPyRITProposalStart(proposal_id="p1", status="starting")
    refused = CoPyRITProposalStart(proposal_id="p1", status="refused")
    history = [
        start.build_message(conversation_id=CONVERSATION_ID)
        for start in (starting, refused, starting, _STARTED, CoPyRITProposalStart(proposal_id="p2", status="starting"))
    ]

    sent = CoPyRITAgentTurnEnd.history_with_notes(conversation_id=CONVERSATION_ID, history=history)

    assert [message.get_value() for message in sent] == [
        refused.note(),
        _STARTED.note(),
        CoPyRITProposalStart(proposal_id="p2", status="starting").note(),
    ]


def test_a_refused_start_tells_the_agent_why_and_to_propose_again_but_other_readers_get_no_reason() -> None:
    refused = CoPyRITProposalStart(proposal_id="p1", status="refused", detail="Target 'private' isn't registered.")
    body = {"scenario_name": "airt.jailbreak", "target_name": "private"}
    messages = [
        _call("c1", "start_scenario_run", {"body": body}),
        _mcp_output("c1", CoPyRITScanProposal.result_for(proposal_id="p1")),
        refused.build_message(conversation_id=CONVERSATION_ID),
    ]
    without_reason = refused.model_copy(update={"detail": None})

    details = CoPyRITAgentMessageDetails.describe([_sequenced(m, i) for i, m in enumerate(messages)])
    other_details = [detail.for_other_readers() for detail in details]
    other = CoPyRITAgentMessageDetails.messages_for_other_readers(messages)

    assert "Target 'private' isn't registered." in refused.note()
    assert "call start_scenario_run with a corrected request" in refused.note()
    assert details[2].proposal_start == refused
    assert details[1].proposals == [CoPyRITScanProposal(id="p1", request=body, start=refused)]
    assert other_details[2].proposal_start == without_reason
    assert other_details[1].proposals == [CoPyRITScanProposal(id="p1", request=body, start=without_reason)]
    assert CoPyRITProposalStart.from_message(other[2]) == without_reason
    assert "isn't registered" not in other[2].get_value() + json.dumps(other[2].get_piece().prompt_metadata)


def _call(call_id: str, name: str, arguments: dict[str, object] | None = None) -> Message:
    arguments = arguments or {"id": call_id}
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
        _call("c1", "start_scenario_run"),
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
        CoPyRITAgentLookup(name="start_scenario_run", arguments={"id": "c1"}, failed=False),
        CoPyRITAgentLookup(name="list_targets", arguments={"id": "c2"}, failed=True),
        CoPyRITAgentLookup(name="get_target", arguments={}, failed=True),
        CoPyRITAgentLookup(name="get_attack", arguments={"id": "c4"}, failed=False),
    ]


def test_describe_matches_each_result_to_the_latest_call_before_it_with_its_id() -> None:
    messages = [_call("call_0", "start_scenario_run"), _not_run_output("call_0")]
    messages += [_call("call_0", "start_scenario_run"), _output("call_0", {"id": "run-1"})]
    details = CoPyRITAgentMessageDetails.describe([_sequenced(m, i) for i, m in enumerate(messages)])

    assert [details[0].lookups[0].failed, details[2].lookups[0].failed] == [True, False]


def test_describe_reads_calls_in_the_chat_completions_shape() -> None:
    call = {"type": "function", "id": "call-1", "function": {"name": "list_scenarios", "arguments": '{"limit":50}'}}
    messages = [_call_piece(call), _output("call-1", {"items": []})]
    details = CoPyRITAgentMessageDetails.describe([_sequenced(m, i) for i, m in enumerate(messages)])

    assert details[0].lookups == [CoPyRITAgentLookup(name="list_scenarios", arguments={"limit": 50}, failed=False)]


def _mcp_output(call_id: str, result: object, *, is_error: bool = False) -> Message:
    return _output(
        call_id, json.dumps({"content": [{"type": "text", "text": json.dumps(result)}], "is_error": is_error})
    )


def test_describe_reads_a_proposal_from_a_start_scenario_run_result_that_names_one_with_its_latest_start() -> None:
    body = {"scenario_name": "airt.jailbreak", "target_name": "chat"}
    proposed = CoPyRITScanProposal.result_for(proposal_id="p1")
    starting = CoPyRITProposalStart(proposal_id="p1", status="starting")
    started = CoPyRITProposalStart(proposal_id="p1", status="started", scenario_result_id="s1")
    messages = [
        _call("c1", "start_scenario_run", {"body": body}),
        _mcp_output("c1", proposed),
        _call("c2", "start_scenario_run", {"body": body}),
        _mcp_output("c2", proposed, is_error=True),
        _call("c3", "list_scenarios"),
        _mcp_output("c3", proposed),
        starting.build_message(conversation_id=CONVERSATION_ID),
        started.build_message(conversation_id=CONVERSATION_ID),
    ]
    details = CoPyRITAgentMessageDetails.describe([_sequenced(m, i) for i, m in enumerate(messages)])

    assert [detail.proposals for detail in details] == [
        [],
        [CoPyRITScanProposal(id="p1", request=body, start=started)],
        *[[]] * 6,
    ]
    assert [detail.proposal_start for detail in details] == [None] * 6 + [starting, started]


def test_other_readers_get_tool_calls_as_saved_and_results_as_tool_and_status() -> None:
    messages = [
        _call("c1", "start_scenario_run", {"body": {"scenario_name": "airt.jailbreak"}}),
        _mcp_output("c1", CoPyRITScanProposal.result_for(proposal_id="p1")),
        _call("c2", "list_targets"),
        _mcp_output("c2", {"items": [{"target_registry_name": "private"}]}),
        _call("c3", "get_target"),
        _mcp_output("c3", {"detail": "not found"}, is_error=True),
        _output("orphan", "private"),
    ]

    summarized = CoPyRITAgentMessageDetails.messages_for_other_readers(messages)

    outputs = [json.loads(summarized[index].get_value()) for index in (1, 3, 5, 6)]
    assert [output.get("call_id") for output in outputs] == ["c1", "c2", "c3", "orphan"]
    assert [json.loads(output["output"]) for output in outputs] == [
        {"tool": "start_scenario_run", "status": "proposed"},
        {"tool": "list_targets", "status": "succeeded"},
        {"tool": "get_target", "status": "failed"},
        {"tool": None, "status": "failed"},
    ]
    calls = (0, 2, 4)
    assert [summarized[index].get_value() for index in calls] == [messages[index].get_value() for index in calls]
    assert "private" in messages[3].get_value()
