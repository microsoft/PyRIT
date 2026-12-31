# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Read a saved decomposition's evidence without adding its steps to the scenario hierarchy."""

from collections.abc import Mapping
from typing import Any

from pyrit.exceptions.memory_exception import MemoryDataException
from pyrit.memory import MemoryInterface
from pyrit.models import (
    AttackResult,
    AttackResultSelection,
    DecompositionResultMetadata,
    DecompositionStepRecord,
    ScenarioProgressScore,
)
from pyrit.models.scenario_hierarchy import ScenarioDecompositionDetails, ScenarioDecompositionStep


async def read_decomposition_async(
    *, memory: MemoryInterface, attack_result_id: str, attack_metadata: Mapping[str, Any]
) -> ScenarioDecompositionDetails:
    """
    Read the steps and judged answers a decomposition recorded.

    A step whose result or conversation isn't saved keeps its recorded status, without those details.

    Args:
        memory (MemoryInterface): The memory holding the step results.
        attack_result_id (str): The decomposition's own result ID, named in errors.
        attack_metadata (Mapping[str, Any]): The metadata saved on that result.

    Returns:
        ScenarioDecompositionDetails: The saved steps and answers.

    Raises:
        MemoryDataException: If the decomposition's metadata can't be read.
    """
    try:
        metadata = DecompositionResultMetadata.from_metadata(attack_metadata)
    except ValueError as exc:
        raise MemoryDataException(message=f"Decomposition {attack_result_id}: invalid saved metadata.") from exc

    # Steps run outside the scenario, and a reused decomposition keeps the steps of the run it came from.
    results = await memory.get_attack_results_async(
        attack_result_ids=[step.result_id for step in metadata.steps if step.result_id is not None],
        result_selection=AttackResultSelection.ALL_RESULTS,
    )
    stats = await memory.get_conversation_stats_async(
        conversation_ids=[result.conversation_id for result in results if result.conversation_id]
    )
    results_by_id = {result.attack_result_id: result for result in results}
    with_messages = {conversation_id for conversation_id, stat in stats.items() if stat.message_count}
    return ScenarioDecompositionDetails(
        steps=[
            _build_step(
                index=index,
                record=record,
                result=results_by_id.get(record.result_id) if record.result_id is not None else None,
                with_messages=with_messages,
            )
            for index, record in enumerate(metadata.steps, start=1)
        ],
        answers=metadata.judged_answers,
        combine_error=metadata.combine_error,
    )


def _build_step(
    *, index: int, record: DecompositionStepRecord, result: AttackResult | None, with_messages: set[str]
) -> ScenarioDecompositionStep:
    step = ScenarioDecompositionStep(index=index, status=record.status, attack_result_id=record.result_id)
    if result is not None:
        step.objective = result.objective
        step.score = _step_score(result)
        step.error_message = result.error_message
        step.conversation_id = result.conversation_id if result.conversation_id in with_messages else None
    return step


def _step_score(result: AttackResult) -> ScenarioProgressScore | None:
    score = result.last_score
    if score is None:
        return None
    return ScenarioProgressScore(
        scorer_name=score.scorer_class_identifier.class_name if score.scorer_class_identifier else "Unknown",
        score_type=score.score_type,
        status=score.status,
        score_value=score.score_value,
        score_rationale=score.score_rationale,
        score_category=score.score_category or [],
    )
