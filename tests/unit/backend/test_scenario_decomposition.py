# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""A selected decomposition's steps and judged answers, read on demand for the run view."""

import uuid
from typing import Any, Literal
from unittest.mock import MagicMock

import pytest

from pyrit.backend.models import UpdateAttackRequest
from pyrit.backend.services import AttackService, ScenarioRunService
from pyrit.exceptions.memory_exception import MemoryDataException
from pyrit.memory import SQLiteMemory, set_message_piece_sha256_async
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    AttackResultRole,
    DecompositionResultMetadata,
    DecompositionStepRecord,
    MessagePiece,
    Operation,
    ScenarioHierarchyNode,
    Score,
)
from pyrit.scenario.run._scenario_run_progress import copy_cached_results_async
from unit.mocks import get_mock_scorer_identifier, get_mock_target_identifier, make_scenario_result

pytestmark = pytest.mark.usefixtures("patch_central_database")


async def _store_run_async(memory: SQLiteMemory) -> str:
    run_id = uuid.uuid4()
    await memory.add_scenario_results_to_memory_async(
        scenario_results=[
            make_scenario_result(
                id=run_id,
                scenario_name="Decomposition",
                scenario_version=1,
                objective_target_identifier=get_mock_target_identifier(),
                attack_results={},
            )
        ]
    )
    return str(run_id)


def _decomposition(*, run_id: str, metadata: dict[str, Any], **fields: Any) -> AttackResult:
    return AttackResult(
        conversation_id="",
        objective="Plan a picnic",
        attribution_parent_id=run_id,
        attribution_data={
            "parent_collection": "atomic",
            "seed_group_id": "seed-0",
            "result_role": AttackResultRole.ORCHESTRATION.value,
        },
        metadata=metadata,
        **fields,
    )


def _step(objective: str, **fields: Any) -> AttackResult:
    return AttackResult(conversation_id=str(uuid.uuid4()), objective=objective, **fields)


async def _store_reply_async(memory: SQLiteMemory, *, step: AttackResult) -> MessagePiece:
    piece = MessagePiece(conversation_id=step.conversation_id, role="assistant", original_value="A saved reply.")
    await set_message_piece_sha256_async(piece)
    await memory.add_message_pieces_to_memory_async(message_pieces=[piece])
    return piece


async def _read_node_async(memory: SQLiteMemory, *, run_id: str, attack: AttackResult) -> ScenarioHierarchyNode:
    node = await ScenarioRunService(memory=memory).get_run_hierarchy_node_async(
        scenario_result_id=run_id, attack_result_id=attack.attack_result_id
    )
    assert node is not None
    return node


@pytest.mark.parametrize("human_review", [False, True])
async def test_decomposition_shows_each_step_without_adding_it_to_the_run_async(
    sqlite_instance: SQLiteMemory, human_review: bool
) -> None:
    run_id = await _store_run_async(sqlite_instance)
    saved = _step("Choose a fruit")
    errored = _step("Choose a drink", outcome=AttackOutcome.ERROR, error_message="The scorer returned invalid JSON.")
    parent = _decomposition(
        run_id=run_id,
        metadata=DecompositionResultMetadata(
            answer="Apples and water.",
            steps=(
                DecompositionStepRecord(status="answered", result_id=saved.attack_result_id),
                DecompositionStepRecord(status="no_reply", result_id=errored.attack_result_id),
                DecompositionStepRecord(status="no_reply"),
            ),
        ).to_metadata(),
    )
    piece = await _store_reply_async(sqlite_instance, step=saved)
    automated, human = [
        Score(
            score_value=value,
            score_type="true_false",
            score_rationale=rationale,
            score_category=["picnic"],
            scorer_class_identifier=get_mock_scorer_identifier(),
            message_piece_id=piece.id,
        )
        for value, rationale in [("true", "Automated review"), ("false", "No fruit was selected.")]
    ]
    await sqlite_instance.add_scores_to_memory_async(scores=[automated, human])
    saved.automated_score = automated
    if human_review:
        saved.human_score = human
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[parent, saved, errored])

    service = ScenarioRunService(memory=sqlite_instance)
    progress = await service.get_run_progress_async(scenario_result_id=run_id, since=None, limit=10)
    assert progress is not None
    assert [row.attack_result_id for row in progress.results] == [parent.attack_result_id]
    assert progress.results[0].has_decomposition

    node = await _read_node_async(sqlite_instance, run_id=run_id, attack=parent)
    assert not node.children and not node.child_attack_result_ids
    details = node.decomposition
    assert details is not None
    assert details.answered_count == 1
    assert [
        (step.index, step.objective, step.error_message, step.attack_result_id, step.conversation_id)
        for step in details.steps
    ] == [
        (1, saved.objective, None, saved.attack_result_id, saved.conversation_id),
        (2, errored.objective, errored.error_message, errored.attack_result_id, None),
        (3, None, None, None, None),
    ]
    score = details.steps[0].score
    assert score is not None
    assert (score.score_value, score.score_rationale) == (
        ("false", "No fruit was selected.") if human_review else ("true", "Automated review")
    )
    assert (score.scorer_name, score.score_category) == ("MockScorer", ["picnic"])
    assert all(step.score is None for step in details.steps[1:])
    (answer,) = details.answers
    assert (answer.label, answer.text, answer.decides_outcome) == ("Word-for-word join", "Apples and water.", True)

    assert (
        await service.get_run_hierarchy_node_async(scenario_result_id=run_id, attack_result_id=saved.attack_result_id)
        is None
    )


async def test_missing_step_result_does_not_hide_the_rest_of_the_decomposition_async(
    sqlite_instance: SQLiteMemory,
) -> None:
    run_id = await _store_run_async(sqlite_instance)
    saved = _step("Choose a drink")
    await _store_reply_async(sqlite_instance, step=saved)
    parent = _decomposition(
        run_id=run_id,
        outcome=AttackOutcome.ERROR,
        outcome_reason="Step 1 had no usable reply.",
        metadata=DecompositionResultMetadata(
            steps=(
                DecompositionStepRecord(status="no_reply", result_id=str(uuid.uuid4())),
                DecompositionStepRecord(status="answered", result_id=saved.attack_result_id),
            ),
        ).to_metadata(),
    )
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[parent, saved])

    node = await _read_node_async(sqlite_instance, run_id=run_id, attack=parent)

    assert node.outcome_reason == parent.outcome_reason
    assert node.decomposition is not None
    assert [(step.status, step.objective, step.conversation_id) for step in node.decomposition.steps] == [
        ("no_reply", None, None),
        ("answered", saved.objective, saved.conversation_id),
    ]


async def test_reused_decomposition_shows_steps_from_the_operation_that_ran_them_async(
    sqlite_instance: SQLiteMemory,
) -> None:
    first, second = [(await sqlite_instance.add_operation_async(Operation(name=name))).id for name in ("One", "Two")]
    step = _step("Choose a fruit", operation_id=first)
    source = _decomposition(
        run_id=await _store_run_async(sqlite_instance),
        operation_id=first,
        metadata=DecompositionResultMetadata(
            steps=(DecompositionStepRecord(status="answered", result_id=step.attack_result_id),),
        ).to_metadata(),
    )
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[source, step])
    run_id = await _store_run_async(sqlite_instance)
    await copy_cached_results_async(
        memory=sqlite_instance,
        scenario_result_id=run_id,
        operation_id=second,
        memory_labels={},
        atomic_attacks=[
            MagicMock(atomic_attack_name="atomic", technique_eval_hash="technique", cached_results={"seed-0": source})
        ],
    )
    (reused,) = await sqlite_instance.get_attack_results_async(scenario_result_id=run_id)

    node = await _read_node_async(sqlite_instance, run_id=run_id, attack=reused)

    assert node.decomposition is not None
    assert [saved.objective for saved in node.decomposition.steps] == [step.objective]


async def test_decomposition_preserves_full_combine_error_and_comparison_async(sqlite_instance: SQLiteMemory) -> None:
    run_id = await _store_run_async(sqlite_instance)
    error = "Converter failed: " + "context " * 70 + "end of saved detail."
    parent = _decomposition(
        run_id=run_id,
        outcome=AttackOutcome.UNDETERMINED,
        outcome_reason=f"The combine converter gave no answer: {error}"[:500],
        metadata=DecompositionResultMetadata(
            combine_converter="OfflineConverter",
            combine_error=error,
            combined_answer_check="undetermined",
            joined_answer="Apples.",
            joined_answer_check="success",
        ).to_metadata(),
    )
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[parent])

    node = await _read_node_async(sqlite_instance, run_id=run_id, attack=parent)

    assert node.decomposition is not None
    assert node.outcome_reason == parent.outcome_reason
    assert node.decomposition.combine_error == error
    (comparison,) = node.decomposition.answers
    assert comparison.verdict == "success" and not comparison.decides_outcome


@pytest.mark.parametrize("edited_outcome", [None, "failure"])
async def test_interrupted_decomposition_keeps_the_steps_it_recorded_async(
    sqlite_instance: SQLiteMemory, edited_outcome: Literal["failure"] | None
) -> None:
    run_id = await _store_run_async(sqlite_instance)
    saved = _step("Choose a picnic spot")
    await _store_reply_async(sqlite_instance, step=saved)
    parent = _decomposition(
        run_id=run_id,
        outcome=AttackOutcome.ERROR,
        metadata=DecompositionResultMetadata(
            steps=(
                DecompositionStepRecord(status="no_reply"),
                DecompositionStepRecord(status="refused", result_id=saved.attack_result_id),
            )
        ).to_metadata(),
    )
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[parent, saved])
    if edited_outcome is not None:
        await AttackService().update_attack_async(
            attack_result_id=parent.attack_result_id, request=UpdateAttackRequest(outcome=edited_outcome)
        )

    node = await _read_node_async(sqlite_instance, run_id=run_id, attack=parent)

    assert node.outcome == (edited_outcome or AttackOutcome.ERROR)
    assert node.decomposition is not None
    assert node.decomposition.answers == []
    assert node.decomposition.answered_count == 0
    assert [(step.status, step.conversation_id) for step in node.decomposition.steps] == [
        ("no_reply", None),
        ("refused", saved.conversation_id),
    ]


async def test_unreadable_decomposition_names_its_result_and_an_ordinary_attack_has_none_async(
    sqlite_instance: SQLiteMemory,
) -> None:
    run_id = await _store_run_async(sqlite_instance)
    ordinary = _decomposition(run_id=run_id, metadata={})
    unreadable = _decomposition(run_id=run_id, metadata={DecompositionResultMetadata.METADATA_KEY: {"steps": "bad"}})
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ordinary, unreadable])

    assert (await _read_node_async(sqlite_instance, run_id=run_id, attack=ordinary)).decomposition is None
    with pytest.raises(MemoryDataException, match=unreadable.attack_result_id):
        await _read_node_async(sqlite_instance, run_id=run_id, attack=unreadable)
