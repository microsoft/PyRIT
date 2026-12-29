# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Read a saved decomposition's evidence without adding its steps to the scenario hierarchy."""

from uuid import UUID

from pydantic import ValidationError

from pyrit.exceptions.memory_exception import MemoryDataException
from pyrit.memory import MemoryInterface
from pyrit.models import (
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
    ScenarioStepConversation,
)
from pyrit.output._derivation import LinkedStep, linked_steps, orchestration_answers
from pyrit.output.scenario_result.steps import LinkedStepReader


async def read_decomposition_async(
    *, memory: MemoryInterface, scenario_result_id: str, attack_result_id: str
) -> ScenarioDecompositionDetails | None:
    """
    Resolve only the links recorded by the selected, scenario-owned parent.

    Returns:
        ScenarioDecompositionDetails | None: Saved evidence, or None if the parent or decomposition is absent.

    Raises:
        MemoryDataException: If the saved decomposition or a non-null step link is damaged.
    """
    parents = await memory.get_attack_results_async(
        scenario_result_id=scenario_result_id, attack_result_ids=[attack_result_id]
    )
    if not parents:
        return None
    parent = parents[0]
    if DecompositionResultMetadata.METADATA_KEY not in parent.metadata:
        return None
    if parent.metadata[DecompositionResultMetadata.METADATA_KEY] is None:
        raise MemoryDataException(message=f"Decomposition {attack_result_id}: saved metadata is null.")
    try:
        metadata = DecompositionResultMetadata.from_metadata(parent.metadata)
    except ValueError as exc:
        location = f"Decomposition {attack_result_id}"
        if isinstance(exc, ValidationError):
            path = exc.errors()[0]["loc"]
            if len(path) >= 2 and path[0] == "steps" and isinstance(path[1], int):
                location += f", step {path[1] + 1}"
        raise MemoryDataException(message=f"{location}: invalid saved metadata.") from exc

    steps: list[ScenarioDecompositionStep] = []
    for index, record in enumerate(metadata.steps, start=1):
        step = ScenarioDecompositionStep(index=index, status=record.status)
        if record.result_id is not None:
            try:
                step.attack_result_id = str(UUID(record.result_id.lower()))
            except ValueError as exc:
                raise MemoryDataException(
                    message=f"Decomposition {attack_result_id}, step {index}: invalid saved result ID."
                ) from exc
        steps.append(step)
    await _resolve_steps_async(memory=memory, parent=parent, metadata=metadata, steps=steps)
    return ScenarioDecompositionDetails(
        steps=steps,
        combine_error=metadata.combine_error,
        answers=[
            ScenarioDecompositionAnswer(**answer, decides_outcome=index == 0 and metadata.answer is not None)
            for index, answer in enumerate(orchestration_answers(parent))
        ],
    )


def _saved_links(attack: AttackResult) -> list[LinkedStep]:
    # Memory returns canonical UUIDs even when the persisted link used a different spelling.
    key = DecompositionResultMetadata.METADATA_KEY
    if key in attack.metadata and attack.metadata[key] is None:
        raise ValueError("Linked decomposition metadata is null.")
    return [
        link._replace(attack_result_id=str(UUID(link.attack_result_id.lower())))
        if link.attack_result_id is not None
        else link
        for link in linked_steps(attack)
    ]


async def _resolve_steps_async(
    *,
    memory: MemoryInterface,
    parent: AttackResult,
    metadata: DecompositionResultMetadata,
    steps: list[ScenarioDecompositionStep],
) -> None:
    requested = [step.attack_result_id for step in steps if step.attack_result_id is not None]
    if not requested:
        return

    # A reused result belongs to the new run's operation, but its steps stay in the operation that ran them.
    operation_id = parent.operation_id
    source_id = parent.metadata.get("cached_from_attack_result_id")
    if source_id is not None:
        sources = await memory.get_attack_results_async(
            attack_result_ids=[source_id], result_selection=AttackResultSelection.ALL_RESULTS
        )
        if not sources:
            raise MemoryDataException(
                message=f"Decomposition {parent.attack_result_id}: the result it was reused from is missing."
            )
        operation_id = sources[0].operation_id

    async def read_standalone_async(ids: list[str]) -> list[AttackResult]:
        # Step executions and their descendants have no scenario attribution.
        children = await memory.get_attack_results_async(
            attack_result_ids=ids,
            include_scenario_attacks=False,
            result_selection=AttackResultSelection.ALL_RESULTS,
        )
        return [child for child in children if child.operation_id == operation_id]

    first_by_owner: dict[str, DecompositionStepResultMetadata] = {}

    def validate_placement(*, owner: AttackResult, index: int, child: AttackResult) -> None:
        path = metadata if owner is parent else DecompositionResultMetadata.from_metadata(owner.metadata)
        placement = DecompositionStepResultMetadata.from_metadata(child.metadata)
        path.validate_step_placement(
            placement=placement,
            index=index,
            first=first_by_owner.setdefault(owner.attack_result_id, placement),
        )

    results = {result.attack_result_id: result for result in await read_standalone_async(requested)}
    available: list[tuple[ScenarioDecompositionStep, AttackResult]] = []
    for step in steps:
        if step.attack_result_id is None:
            continue
        location = f"Decomposition {parent.attack_result_id}, step {step.index}"
        result = results.get(step.attack_result_id)
        if result is None:
            raise MemoryDataException(message=f"{location}: saved result is missing or outside this operation or run.")
        try:
            validate_placement(owner=parent, index=step.index, child=result)
        except ValueError as exc:
            raise MemoryDataException(message=f"{location}: saved result has invalid step placement.") from exc
        step.objective = result.objective
        step.score = _step_score(result)
        step.error_message = result.error_message
        destinations = {result.attack_result_id: result}
        reader = LinkedStepReader(read_async=read_standalone_async, links=_saved_links)
        try:
            async for owner, link, child in reader.walk_async(attack=result):
                if child is None:
                    continue
                if link.status is not None:
                    validate_placement(owner=owner, index=link.index, child=child)
                destinations[child.attack_result_id] = child
        except ValueError as exc:
            raise MemoryDataException(message=f"{location}: invalid or missing linked child result.") from exc
        available.extend((step, child) for child in destinations.values() if child.conversation_id)

    if not available:
        return
    stats = await memory.get_conversation_stats_async(
        conversation_ids=[result.conversation_id for _, result in available]
    )
    for step, result in available:
        if result.conversation_id not in stats or not stats[result.conversation_id].message_count:
            continue
        if result.attack_result_id == step.attack_result_id:
            step.conversation_id = result.conversation_id
        else:
            step.child_conversations.append(
                ScenarioStepConversation(
                    attack_result_id=result.attack_result_id, conversation_id=result.conversation_id
                )
            )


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
