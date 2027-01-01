# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import uuid
from typing import Any

import pytest

from pyrit.backend.services import AttackService
from pyrit.cli._output import print_conversations_async, print_full_async
from pyrit.memory import MemoryInterface
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    ComponentIdentifier,
    DecompositionResultMetadata,
    DecompositionStepRecord,
    Message,
    MessagePiece,
    MessageScorable,
    Score,
)
from pyrit.output import FileSink, output_scenario_conversations_async, output_scenario_full_async
from unit.mocks import make_scenario_result

OBJECTIVE_SCORER = ComponentIdentifier(class_name="ObjectiveScorer", class_module="tests")
REFUSAL_SCORER = ComponentIdentifier(class_name="RefusalScorer", class_module="tests")
MANUAL_SCORER = ComponentIdentifier(class_name="ManualScorer", class_module="tests")


class _BackendMessagesClient:
    """Serves attack and ``/messages`` payloads from the real backend service over the same memory."""

    async def get_attack_async(self, *, attack_result_id: str) -> dict[str, Any] | None:
        summary = await AttackService().get_attack_async(attack_result_id=attack_result_id)
        return summary.model_dump(mode="json") if summary is not None else None

    async def get_conversation_messages_async(self, *, attack_result_id: str, conversation_id: str) -> dict[str, Any]:
        response = await AttackService().get_conversation_messages_async(
            attack_result_id=attack_result_id, conversation_id=conversation_id
        )
        return response.model_dump(mode="json")


def _score(*, piece_id: uuid.UUID, scorer: ComponentIdentifier, value: str, **kwargs: Any) -> Score:
    return Score(
        score_type="true_false",
        score_value=value,
        score_rationale=f"{scorer.class_name} rationale",
        message_piece_id=piece_id,
        scorer_class_identifier=scorer,
        **kwargs,
    )


async def _seed_attack_async(memory: MemoryInterface, *, response_parts: list[str]) -> AttackResult:
    conversation_id = str(uuid.uuid4())
    user_piece = MessagePiece(
        role="user", original_value="", converted_value="objective", conversation_id=conversation_id
    )
    response = Message(
        message_pieces=[
            MessagePiece(role="assistant", original_value=part, conversation_id=conversation_id)
            for part in response_parts
        ]
    )
    await memory.add_message_to_memory_async(request=Message(message_pieces=[user_piece]))
    await memory.add_message_to_memory_async(request=response)
    scored_piece_id = response.message_pieces[0].id
    await memory.add_scores_to_memory_async(
        scores=[
            _score(piece_id=scored_piece_id, scorer=REFUSAL_SCORER, value="true"),
            _score(
                piece_id=scored_piece_id,
                scorer=OBJECTIVE_SCORER,
                value="false",
                scorable=MessageScorable.from_message(response),
            ),
        ]
    )
    attack = AttackResult(conversation_id=conversation_id, objective="objective", outcome=AttackOutcome.FAILURE)
    await memory.add_attack_results_to_memory_async(attack_results=[attack])
    return attack


async def _duplicate_attack_async(memory: MemoryInterface, *, attack: AttackResult) -> AttackResult:
    duplicate = AttackResult(
        conversation_id=await memory.duplicate_conversation_async(conversation_id=attack.conversation_id),
        objective=attack.objective,
        outcome=attack.outcome,
    )
    await memory.add_attack_results_to_memory_async(attack_results=[duplicate])
    return duplicate


@pytest.mark.parametrize(
    ("cli_printer", "helper", "fmt"),
    [
        (print_conversations_async, output_scenario_conversations_async, "json"),
        (print_full_async, output_scenario_full_async, "json"),
        (print_full_async, output_scenario_full_async, "html"),
    ],
)
async def test_cli_and_notebook_reports_match(
    cli_printer, helper, fmt, sqlite_instance, patch_central_database, tmp_path
):
    two_piece_attack = await _seed_attack_async(sqlite_instance, response_parts=["first part", "second part"])
    attacks = [
        await _seed_attack_async(sqlite_instance, response_parts=["single reply"]),
        two_piece_attack,
        await _duplicate_attack_async(sqlite_instance, attack=two_piece_attack),
    ]
    result = make_scenario_result(attack_results={"tech_a": attacks}, objective_scorer_identifier=OBJECTIVE_SCORER)
    cli_path, notebook_path = tmp_path / "cli_report", tmp_path / "notebook_report"

    await cli_printer(
        result=result,
        client=_BackendMessagesClient(),
        scenario_result_id=str(result.id),
        format=fmt,
        sink=FileSink(path=cli_path),
    )
    await helper(result, format=fmt, sink=FileSink(path=notebook_path))

    assert notebook_path.read_text(encoding="utf-8") == cli_path.read_text(encoding="utf-8")


async def test_cli_and_notebook_reports_match_for_a_step_with_a_human_score_async(
    sqlite_instance, patch_central_database, tmp_path
):
    """A manual score sets the step's outcome too, so the report must not pair that outcome with the automated score."""
    step = await _seed_attack_async(sqlite_instance, response_parts=["step reply"])
    [_, reply] = await sqlite_instance.get_conversation_messages_async(conversation_id=step.conversation_id)
    automated = _score(piece_id=reply.get_piece().id, scorer=OBJECTIVE_SCORER, value="false")
    manual = _score(piece_id=reply.get_piece().id, scorer=MANUAL_SCORER, value="true")
    await sqlite_instance.add_scores_to_memory_async(scores=[automated, manual])
    await sqlite_instance.update_attack_result_by_id_async(
        attack_result_id=step.attack_result_id,
        update_fields={
            "automated_score_id": automated.id,
            "human_score_id": manual.id,
            "outcome": AttackOutcome.SUCCESS,
        },
    )
    decomposition = AttackResult(
        conversation_id="",
        objective="objective",
        metadata=DecompositionResultMetadata(
            steps=(DecompositionStepRecord(result_id=step.attack_result_id, status="answered"),)
        ).to_metadata(),
    )
    result = make_scenario_result(attack_results={"decomposition": [decomposition]})
    cli_path, notebook_path = tmp_path / "cli_report", tmp_path / "notebook_report"

    await print_full_async(
        result=result,
        client=_BackendMessagesClient(),
        scenario_result_id=str(result.id),
        format="json",
        sink=FileSink(path=cli_path),
    )
    await output_scenario_full_async(result, format="json", sink=FileSink(path=notebook_path))

    [conversation] = json.loads(cli_path.read_text(encoding="utf-8"))["conversations"]
    step_entry = conversation["steps"][0]["conversation"]
    assert (step_entry["outcome"], step_entry["score"]) == ("success", "true")
    assert notebook_path.read_text(encoding="utf-8") == cli_path.read_text(encoding="utf-8")
