# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Read a saved decomposition's evidence without adding its steps to the scenario hierarchy."""

import logging
from uuid import UUID

from pyrit.memory import MemoryInterface
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    AttackResultSelection,
    DecompositionResultMetadata,
    DecompositionStepResultMetadata,
    ScenarioProgressScore,
)
from pyrit.models.scenario_hierarchy import (
    ScenarioDecompositionAnswer,
    ScenarioDecompositionDetails,
    ScenarioDecompositionStep,
)
from pyrit.output._derivation import linked_steps, orchestration_answers

logger = logging.getLogger(__name__)


async def read_decomposition_async(
    *, memory: MemoryInterface, scenario_result_id: str, attack_result_id: str
) -> ScenarioDecompositionDetails | None:
    """
    Resolve only the links recorded by the selected, scenario-owned parent.

    Returns:
        ScenarioDecompositionDetails | None: Saved evidence, or None for missing or malformed parent data.
    """
    parents = await memory.get_attack_results_async(
        scenario_result_id=scenario_result_id, attack_result_ids=[attack_result_id]
    )
    if not parents:
        return None
    parent = parents[0]
    if DecompositionResultMetadata.METADATA_KEY not in parent.metadata:
        return None
    try:
        metadata = DecompositionResultMetadata.from_metadata(parent.metadata)
        links = linked_steps(parent)
        answers = orchestration_answers(parent)
    except ValueError:
        logger.warning("Invalid decomposition metadata on attack result %s.", attack_result_id)
        return None

    steps: list[ScenarioDecompositionStep] = []
    requested: dict[str, ScenarioDecompositionStep] = {}
    for link in links:
        if link.status is None:
            return None
        step = ScenarioDecompositionStep(index=link.index, status=link.status)
        steps.append(step)
        if not link.attack_result_id:
            continue
        try:
            result_id = str(UUID(link.attack_result_id))
        except ValueError:
            continue
        requested.setdefault(result_id, step)
    if requested:
        await _resolve_steps_async(memory=memory, parent=parent, metadata=metadata, requested=requested)
    return ScenarioDecompositionDetails(
        steps=steps,
        answers=[
            ScenarioDecompositionAnswer(**answer, decides_outcome=index == 0 and metadata.answer is not None)
            for index, answer in enumerate(answers)
        ],
    )


async def _resolve_steps_async(
    *,
    memory: MemoryInterface,
    parent: AttackResult,
    metadata: DecompositionResultMetadata,
    requested: dict[str, ScenarioDecompositionStep],
) -> None:
    # Step executions have no scenario attribution. Never follow a link into another run.
    results = await memory.get_attack_results_async(
        attack_result_ids=list(requested),
        include_scenario_attacks=False,
        result_selection=AttackResultSelection.ALL_RESULTS,
    )
    # Interrupted parents record only the path so far, without a root ID or total.
    interrupted = parent.outcome == AttackOutcome.ERROR and not metadata.root_id
    available: list[AttackResult] = []
    for result in results:
        step = requested[result.attack_result_id]
        if result.operation_id != parent.operation_id:
            continue
        try:
            placement = DecompositionStepResultMetadata.from_metadata(result.metadata)
        except ValueError:
            continue
        if placement.index != step.index or not placement.root_id or not placement.step_id:
            continue
        if not interrupted and metadata.root_id != placement.root_id:
            continue
        if placement.steps_total is None or placement.steps_total < len(metadata.steps):
            continue
        if metadata.steps_total is not None and placement.steps_total != metadata.steps_total:
            continue
        step.objective = result.objective
        score = result.last_score
        if score is not None:
            step.score = ScenarioProgressScore(
                scorer_name=score.scorer_class_identifier.class_name if score.scorer_class_identifier else "Unknown",
                score_type=score.score_type,
                status=score.status,
                score_value=score.score_value,
                score_rationale=score.score_rationale,
                score_category=score.score_category or [],
            )
        if result.conversation_id:
            available.append(result)

    if not available:
        return
    stats = await memory.get_conversation_stats_async(conversation_ids=[result.conversation_id for result in available])
    for result in available:
        if result.conversation_id in stats and stats[result.conversation_id].message_count:
            step = requested[result.attack_result_id]
            step.attack_result_id = result.attack_result_id
            step.conversation_id = result.conversation_id
