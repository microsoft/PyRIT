# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Build the plan saved with a run, and restore the planned atomic attacks when it resumes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pyrit.common.utils import to_sha256
from pyrit.models import (
    SCENARIO_RUN_PLAN_METADATA_KEY,
    ScenarioRunPlan,
    ScenarioRunPlanAtomicGroup,
    ScenarioRunPlanGroupKind,
    ScenarioRunPlanSeedGroup,
    ScenarioRunPlanSeedPrompt,
)
from pyrit.scenario.attack_techniques.atomic_attack import compute_atomic_group_id

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.models import AttackSeedGroup, ScenarioResult
    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
    from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique


def build_run_plan(
    *,
    atomic_attacks: Sequence[AtomicAttack],
    technique_class: type[ScenarioTechnique],
    scenario_registry_name: str | None,
) -> ScenarioRunPlan:
    """
    Build the plan saved with a new run.

    Args:
        atomic_attacks (Sequence[AtomicAttack]): The run's attacks, before any of them ran.
        technique_class (type[ScenarioTechnique]): The scenario's techniques, for their descriptions and tags.
        scenario_registry_name (str | None): The scenario's registry name.

    Returns:
        ScenarioRunPlan: The versioned run plan.
    """
    # Reading an ID hashes the whole seed group, so read each one once.
    planned = [
        [(group.logical_id, group) for group in (*atomic_attack.seed_groups, *atomic_attack.cached_seed_groups)]
        for atomic_attack in atomic_attacks
    ]
    # Attacks can share seed groups. The plan saves the first one with an ID, and the metadata of all of them.
    seed_groups: dict[str, AttackSeedGroup] = {}
    seed_metadata: dict[str, list[dict[str, Any]]] = {}
    for seed_group_id, seed_group in (pair for pairs in planned for pair in pairs):
        seed_groups.setdefault(seed_group_id, seed_group)
        _add_seed_metadata(seed_group, snapshots=seed_metadata.setdefault(seed_group_id, []))
    return ScenarioRunPlan(
        scenario_registry_name=scenario_registry_name,
        atomic_groups=[
            _plan_atomic_group(
                atomic_attack,
                technique_class=technique_class,
                seed_group_ids=list(dict.fromkeys(seed_group_id for seed_group_id, _ in pairs)),
            )
            for atomic_attack, pairs in zip(atomic_attacks, planned, strict=True)
        ],
        seed_groups=[
            _plan_seed_group(seed_group, seed_group_id=seed_group_id, seed_metadata=seed_metadata[seed_group_id])
            for seed_group_id, seed_group in seed_groups.items()
        ],
        stores_seed_groups=True,
    )


def get_stored_run_plan(stored_result: ScenarioResult) -> ScenarioRunPlan:
    """
    Read a saved run's plan.

    Args:
        stored_result (ScenarioResult): The saved run.

    Returns:
        ScenarioRunPlan: The plan.

    Raises:
        ValueError: If an older version saved the run without the seed groups it planned.
    """
    raw_plan = stored_result.metadata.get(SCENARIO_RUN_PLAN_METADATA_KEY)
    plan = ScenarioRunPlan.model_validate(raw_plan) if raw_plan is not None else None
    if plan is None or plan.stores_seed_groups is not True:
        raise ValueError(
            f"Scenario result id '{stored_result.id}' cannot resume: it was created by an older "
            "PyRIT version that didn't store the seeds it planned. Drop scenario_result_id to start a new run."
        )
    return plan


def format_dataset_resume_error(*, scenario_result_id: str, reason: str) -> str:
    """
    Say why a run can't resume when a dataset its scenario reads is gone or changed.

    Args:
        scenario_result_id (str): The run.
        reason (str): What is missing, without a trailing period.

    Returns:
        str: The message, ending with the two ways to recover.
    """
    return (
        f"Scenario result id '{scenario_result_id}' cannot resume: {reason}. "
        "To resume, re-import the dataset content this run used; "
        "otherwise drop scenario_result_id to start a new run."
    )


def match_attacks_to_plan(
    *, atomic_attacks: Sequence[AtomicAttack], stored_plan: ScenarioRunPlan, scenario_result_id: str
) -> list[AtomicAttack]:
    """
    Keep the planned atomic groups in plan order, each with exactly the seed groups it planned.

    Args:
        atomic_attacks (Sequence[AtomicAttack]): The attacks rebuilt from the stored seed groups.
        stored_plan (ScenarioRunPlan): The plan saved with the run.
        scenario_result_id (str): The run, for messages.

    Returns:
        list[AtomicAttack]: The planned attacks.

    Raises:
        ValueError: If a planned atomic group is missing or rebuilds different seed groups.
    """
    current_by_id = {atomic_attack.logical_group_id: atomic_attack for atomic_attack in atomic_attacks}
    missing_groups = {group.id for group in stored_plan.atomic_groups} - current_by_id.keys()
    if missing_groups:
        raise ValueError(
            f"Scenario result id '{scenario_result_id}' cannot resume: "
            f"{len(missing_groups)} planned atomic group(s) are no longer reconstructable. "
            "Drop scenario_result_id to start a new run."
        )
    for planned_group in stored_plan.atomic_groups:
        rebuilt = {seed_group.logical_id for seed_group in current_by_id[planned_group.id].seed_groups}
        # The population is the stored planned groups, so a difference here means the scenario or a
        # technique now builds this group differently. Re-importing data can't fix that.
        if rebuilt != set(planned_group.seed_group_ids):
            raise ValueError(
                f"Scenario result id '{scenario_result_id}' cannot resume: atomic group "
                f"'{planned_group.atomic_attack_name}' no longer builds the seed groups it planned. "
                "Drop scenario_result_id to start a new run."
            )
    return [current_by_id[planned_group.id] for planned_group in stored_plan.atomic_groups]


def _plan_atomic_group(
    atomic_attack: AtomicAttack, *, technique_class: type[ScenarioTechnique], seed_group_ids: list[str]
) -> ScenarioRunPlanAtomicGroup:
    technique_name = atomic_attack.technique_name
    baseline = atomic_attack.group_kind is ScenarioRunPlanGroupKind.BASELINE
    # A baseline runs no technique, even when its display group shares a technique's name.
    if not isinstance(technique_name, str) and not baseline:
        technique_name = atomic_attack.display_group
    technique = next((candidate for candidate in technique_class if candidate.value == technique_name), None)
    # Reading the hash builds it from the whole technique, so read it once.
    technique_eval_hash = str(atomic_attack.technique_eval_hash)
    return ScenarioRunPlanAtomicGroup(
        id=compute_atomic_group_id(
            atomic_attack_name=atomic_attack.atomic_attack_name,
            technique_eval_hash=technique_eval_hash,
            objective_scorer_binding=atomic_attack.objective_scorer_binding,
        ),
        atomic_attack_name=atomic_attack.atomic_attack_name,
        display_group=atomic_attack.display_group,
        technique_name=technique_name if technique else None,
        technique_eval_hash=technique_eval_hash,
        seed_group_ids=seed_group_ids,
        description=technique.description if technique else None,
        tags=sorted(technique.tags) if technique else [],
        kind=atomic_attack.group_kind,
        is_compound=atomic_attack.attack_technique.attack.IS_COMPOUND,
        objective_scorer_binding=atomic_attack.objective_scorer_binding,
        trial_index=atomic_attack.trial_index,
        selected_technique_eval_hashes=atomic_attack.selected_technique_eval_hashes,
    )


def _plan_seed_group(
    seed_group: AttackSeedGroup, *, seed_group_id: str, seed_metadata: list[dict[str, Any]]
) -> ScenarioRunPlanSeedGroup:
    return ScenarioRunPlanSeedGroup(
        id=seed_group_id,
        objective_sha256=to_sha256(seed_group.objective.value),
        objective=seed_group.objective.value,
        seed_metadata=seed_metadata,
        prompts=[
            ScenarioRunPlanSeedPrompt(
                value=prompt.value,
                data_type=prompt.data_type,
                role=prompt.role,
                sequence=prompt.sequence,
                parameters=list(prompt.parameters or []),
            )
            for prompt in seed_group.prompts
        ],
    )


def _add_seed_metadata(seed_group: AttackSeedGroup, *, snapshots: list[dict[str, Any]]) -> None:
    """Add each of the group's seeds that isn't in ``snapshots`` yet, without its value."""
    for seed in seed_group.seeds:
        snapshot = seed.model_dump(mode="json", exclude={"value"})
        if snapshot not in snapshots:
            snapshots.append(snapshot)
