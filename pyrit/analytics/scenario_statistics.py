# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Effective execution-unit statistics for scenario runs.

This is the single implementation of scenario success statistics. The SDK (``ScenarioResult``), the
GUI backend, and the console, JSON, and HTML reports all derive their numbers from it, so they cannot
drift apart. It owns:

- execution-unit identity: an atomic group (atomic attack name plus technique configuration) and a
  logical seed group, resolved against the saved run plan when one exists;
- attempt selection: each unit counts once, by its latest attempt (timestamp, then attempt ID);
- unit outcome counts, passed to the shared outcome calculator for both denominator policies.

Historical attempt, error, and retry counts are reported separately from the effective-unit counts.
The legacy success percentage remains succeeded units over all completed units.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol, Self, TypeVar

from pydantic import TypeAdapter, ValidationError

from pyrit.analytics.outcome_statistics import (
    combine_outcome_statistics,
    compute_objective_verdict,
    compute_outcome_statistics,
    success_percentage,
)
from pyrit.common.utils import to_sha256
from pyrit.models import (
    SCENARIO_RUN_PLAN_METADATA_KEY,
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    AttackResultMetadata,
    AttackResultRole,
    ComponentIdentifier,
    ScenarioExecutionStatistics,
    ScenarioExecutionUnit,
    ScenarioObjectiveCounts,
    ScenarioObjectiveScorerAttribution,
    ScenarioObjectiveScorerScope,
    ScenarioObjectiveScorerStatistics,
    ScenarioObjectiveSummary,
    ScenarioObjectiveTrial,
    ScenarioProducerCategoryCounts,
    ScenarioProducerCounts,
    ScenarioProgressCounts,
    ScenarioRunPlan,
    ScenarioRunPlanAtomicGroup,
    ScenarioRunPlanGroupKind,
    ScenarioRunPlanScorerBinding,
    config_hash,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from pyrit.models import ScenarioResult

logger = logging.getLogger(__name__)

_ATOMIC_GROUPS_ADAPTER = TypeAdapter(list[ScenarioRunPlanAtomicGroup])
_SEED_ID_MAP_ADAPTER = TypeAdapter(list[dict[str, str]])


class _CountableAttempt(Protocol):
    """An attempt that can be counted: both ``ScenarioAttempt`` and ``ScenarioProgressResult`` qualify."""

    @property
    def outcome(self) -> AttackOutcome: ...

    @property
    def total_retries(self) -> int: ...

    @property
    def result_role(self) -> AttackResultRole | None: ...

    @property
    def attempt_index(self) -> int | None: ...

    @property
    def attack_result_id(self) -> str: ...

    @property
    def child_attack_result_ids(self) -> Sequence[str]: ...

    @property
    def timestamp(self) -> datetime: ...

    @property
    def error_type(self) -> str | None: ...

    @property
    def error_message(self) -> str | None: ...


_AttemptT = TypeVar("_AttemptT", bound=_CountableAttempt)


@dataclass(frozen=True, slots=True)
class ScenarioPlanLookup:
    """Pre-indexed run-plan data used while resolving persisted attempts to execution units."""

    groups_by_identity: dict[tuple[str, str], ScenarioRunPlanAtomicGroup]
    groups_by_name: dict[str, tuple[ScenarioRunPlanAtomicGroup, ...]]
    seed_ids_by_group_and_objective: dict[tuple[str, str], tuple[str, ...]]

    @classmethod
    def from_plan(cls, *, plan: ScenarioRunPlan | None) -> Self:
        """
        Build constant-time lookup tables for one run plan.

        Returns:
            ScenarioPlanLookup: Indexed plan data.
        """
        if plan is None:
            return cls.from_atomic_groups(atomic_groups=(), objective_sha256_by_seed_id={})
        return cls.from_atomic_groups(
            atomic_groups=plan.atomic_groups,
            objective_sha256_by_seed_id={seed.id: seed.objective_sha256 for seed in plan.seed_groups},
        )

    @classmethod
    def from_atomic_groups(
        cls,
        *,
        atomic_groups: Sequence[ScenarioRunPlanAtomicGroup],
        objective_sha256_by_seed_id: Mapping[str, str],
    ) -> Self:
        """
        Build lookup tables from the plan fields that identify execution units.

        Args:
            atomic_groups (Sequence[ScenarioRunPlanAtomicGroup]): The planned atomic groups.
            objective_sha256_by_seed_id (Mapping[str, str]): Each planned seed group's objective hash.

        Returns:
            ScenarioPlanLookup: Indexed plan data.
        """
        groups_by_identity: dict[tuple[str, str], ScenarioRunPlanAtomicGroup] = {}
        grouped_by_name: dict[str, list[ScenarioRunPlanAtomicGroup]] = {}
        seed_ids_by_group_and_objective: dict[tuple[str, str], tuple[str, ...]] = {}
        for group in atomic_groups:
            groups_by_identity[(group.atomic_attack_name, group.technique_eval_hash)] = group
            grouped_by_name.setdefault(group.atomic_attack_name, []).append(group)
            seed_ids_by_objective: dict[str, list[str]] = {}
            for seed_id in group.seed_group_ids:
                seed_ids_by_objective.setdefault(objective_sha256_by_seed_id[seed_id], []).append(seed_id)
            seed_ids_by_group_and_objective.update(
                {
                    (group.id, objective_sha256): tuple(seed_ids)
                    for objective_sha256, seed_ids in seed_ids_by_objective.items()
                }
            )

        return cls(
            groups_by_identity=groups_by_identity,
            groups_by_name={name: tuple(groups) for name, groups in grouped_by_name.items()},
            seed_ids_by_group_and_objective=seed_ids_by_group_and_objective,
        )

    def resolve_group(
        self,
        *,
        atomic_attack_name: str,
        technique_eval_hash: str | None,
    ) -> ScenarioRunPlanAtomicGroup | None:
        """
        Resolve one planned group from persisted attribution.

        Returns:
            ScenarioRunPlanAtomicGroup | None: The uniquely matching group.
        """
        if technique_eval_hash:
            return self.groups_by_identity.get((atomic_attack_name, technique_eval_hash))
        matching_groups = self.groups_by_name.get(atomic_attack_name, ())
        return matching_groups[0] if len(matching_groups) == 1 else None


@dataclass(frozen=True, slots=True)
class ScenarioAttempt:
    """One persisted attempt, resolved to the execution unit it belongs to."""

    unit: ScenarioExecutionUnit
    atomic_attack_name: str
    outcome: AttackOutcome
    timestamp: datetime
    attempt_id: str
    total_retries: int
    result_role: AttackResultRole | None
    attempt_index: int | None = None
    child_attack_result_ids: tuple[str, ...] = ()
    objective_scorer: ComponentIdentifier | None = None
    error_type: str | None = None
    error_message: str | None = None

    @property
    def attack_result_id(self) -> str:
        """The persisted result ID."""
        return self.attempt_id


def recorded_objective_scorer_identifier(attack_result: AttackResult) -> ComponentIdentifier | None:
    """
    Return the objective scorer an attack result recorded on its attack strategy identifier.

    Returns:
        ComponentIdentifier | None: The recorded scorer, or None when the result does not record one.
    """
    strategy = attack_result.get_attack_strategy_identifier()
    scorer = strategy.get_child("objective_scorer") if strategy is not None else None
    return scorer if isinstance(scorer, ComponentIdentifier) else None


def load_scenario_run_plan(scenario_result: ScenarioResult) -> ScenarioRunPlan | None:
    """
    Load the run plan saved in a scenario result's metadata.

    Returns:
        ScenarioRunPlan | None: The saved plan, or None for results persisted without one.
    """
    raw_plan = (scenario_result.metadata or {}).get(SCENARIO_RUN_PLAN_METADATA_KEY)
    if raw_plan is None:
        return None
    try:
        return ScenarioRunPlan.model_validate(raw_plan)
    except (ValidationError, ValueError):
        logger.warning(
            "Scenario result %s has an invalid saved run plan; counting it as a legacy run.", scenario_result.id
        )
        return None


def parse_plan_identity(
    *, raw_atomic_groups: Any, raw_seed_map: Any
) -> tuple[list[ScenarioRunPlanAtomicGroup], dict[str, str]]:
    """
    Validate the plan fields that identify execution units: atomic groups and seed objective hashes.

    Scenario history reads only these fields, not the full plan, so the history list and its
    counters accept the same plans.

    Args:
        raw_atomic_groups (Any): The saved ``atomic_groups`` list, or its JSON text.
        raw_seed_map (Any): A list of ``{"id", "objective_sha256"}`` seed entries, or its JSON text.

    Returns:
        tuple[list[ScenarioRunPlanAtomicGroup], dict[str, str]]: The atomic groups and each seed
            group's objective hash.

    Raises:
        ValueError: If the fields cannot identify units unambiguously.
    """
    if isinstance(raw_atomic_groups, str):
        raw_atomic_groups = json.loads(raw_atomic_groups)
    if isinstance(raw_seed_map, str):
        raw_seed_map = json.loads(raw_seed_map)
    atomic_groups = _ATOMIC_GROUPS_ADAPTER.validate_python(raw_atomic_groups)
    group_ids = [group.id for group in atomic_groups]
    if len(group_ids) != len(set(group_ids)):
        raise ValueError("duplicate atomic group IDs")
    objective_sha256_by_seed_id: dict[str, str] = {}
    for seed in _SEED_ID_MAP_ADAPTER.validate_python(raw_seed_map or []):
        seed_id = seed.get("id")
        objective_sha256 = seed.get("objective_sha256")
        if not seed_id or not objective_sha256:
            raise ValueError("seed projection is missing required identity fields")
        if objective_sha256_by_seed_id.get(seed_id, objective_sha256) != objective_sha256:
            raise ValueError("conflicting objective hashes for seed group")
        objective_sha256_by_seed_id[seed_id] = objective_sha256
    for group in atomic_groups:
        if len(group.seed_group_ids) != len(set(group.seed_group_ids)):
            raise ValueError("duplicate seed group IDs within atomic group")
        if set(group.seed_group_ids) - objective_sha256_by_seed_id.keys():
            raise ValueError("atomic group references unknown seed groups")
    return atomic_groups, objective_sha256_by_seed_id


def resolve_execution_unit(
    *,
    atomic_attack_name: str,
    technique_eval_hash: str | None,
    attributed_seed_group_id: str | None,
    atomic_attack_identifier: AtomicAttackIdentifier | None,
    objective: str,
    objective_sha256: str | None,
    plan_lookup: ScenarioPlanLookup,
) -> ScenarioExecutionUnit:
    """
    Resolve one persisted attempt to its execution unit.

    The atomic group is the planned group matching the atomic attack name and technique configuration,
    or a hash of both for attempts the plan does not describe. The seed group comes from, in order: the
    persisted attribution, an objective match in the planned group, the atomic identifier's seeds, and
    finally a hash of the objective (legacy rows).

    Returns:
        ScenarioExecutionUnit: The resolved execution unit.
    """
    atomic_group_id = config_hash(
        {"atomic_attack_name": atomic_attack_name, "technique_eval_hash": technique_eval_hash or ""}
    )
    planned_group = plan_lookup.resolve_group(
        atomic_attack_name=atomic_attack_name,
        technique_eval_hash=technique_eval_hash,
    )
    if planned_group is not None:
        atomic_group_id = planned_group.id

    seed_group_id = attributed_seed_group_id or ""
    if not seed_group_id:
        matching_seed_ids = plan_lookup.seed_ids_by_group_and_objective.get(
            (atomic_group_id, objective_sha256 or to_sha256(objective)),
            (),
        )
        if len(matching_seed_ids) == 1:
            seed_group_id = matching_seed_ids[0]
    if not seed_group_id and atomic_attack_identifier is not None and atomic_attack_identifier.seed_identifiers:
        # Keeps legacy seed groups that share an objective apart.
        seed_group_id = atomic_attack_identifier.logical_seed_group_id
    if not seed_group_id:
        seed_group_id = config_hash({"objective": objective})
    return ScenarioExecutionUnit(atomic_group_id=atomic_group_id, seed_group_id=seed_group_id)


def resolve_attack_result_attempt(
    *,
    atomic_attack_name: str,
    attack_result: AttackResult,
    plan_lookup: ScenarioPlanLookup,
) -> ScenarioAttempt:
    """
    Resolve one hydrated attack result to a scenario attempt.

    Returns:
        ScenarioAttempt: The attempt and its execution unit.
    """
    attribution_data = attack_result.attribution_data if isinstance(attack_result.attribution_data, dict) else {}
    eval_hash = attribution_data.get("parent_eval_hash")
    attributed_seed_group_id = attribution_data.get("seed_group_id")
    atomic_identifier = attack_result.atomic_attack_identifier
    typed_identifier = (
        AtomicAttackIdentifier.from_component_identifier(atomic_identifier)
        if isinstance(atomic_identifier, ComponentIdentifier)
        else None
    )
    # Hydrated rows (and test doubles) may carry a non-integer retry count; treat it as zero.
    retries = getattr(attack_result, "total_retries", 0)
    return ScenarioAttempt(
        unit=resolve_execution_unit(
            atomic_attack_name=atomic_attack_name,
            technique_eval_hash=str(eval_hash) if eval_hash is not None else None,
            attributed_seed_group_id=str(attributed_seed_group_id) if attributed_seed_group_id else None,
            atomic_attack_identifier=typed_identifier,
            objective=str(attack_result.objective),
            objective_sha256=None,
            plan_lookup=plan_lookup,
        ),
        atomic_attack_name=atomic_attack_name,
        outcome=attack_result.outcome,
        timestamp=_timestamp_order_key(attack_result.timestamp),
        attempt_id=str(attack_result.attack_result_id),
        total_retries=retries if isinstance(retries, int) else 0,
        result_role=AttackResultMetadata.from_metadata(metadata=attribution_data).result_role,
        attempt_index=AttackResultMetadata.from_metadata(metadata=attribution_data).attempt_index,
        child_attack_result_ids=tuple(attack_result.metadata.get("child_attack_result_ids", ())),
        objective_scorer=recorded_objective_scorer_identifier(attack_result),
        error_type=attack_result.error_type,
        error_message=attack_result.error_message,
    )


def _is_orchestration_envelope(attempt: _CountableAttempt) -> bool:
    """
    Return whether an attempt only coordinates other attempts.

    Rows persisted before roles were recorded have no role, so an unrecognized role with
    linked child results, which only ``SequentialAttack`` envelopes record, also marks one.

    Returns:
        bool: True for a recorded or inferred orchestration envelope.
    """
    if attempt.result_role == AttackResultRole.ORCHESTRATION:
        return True
    return attempt.result_role in (None, AttackResultRole.UNKNOWN) and bool(attempt.child_attack_result_ids)


def select_execution_attempts(attempts: Sequence[_AttemptT]) -> Sequence[_AttemptT]:
    """
    Select actual attempts without counting their orchestration envelope again.

    An envelope is selected only when none of its linked children are in ``attempts``, or for an
    ERROR outcome that none of them record.

    Returns:
        Sequence[_AttemptT]: The non-envelope attempts, envelopes without children in ``attempts``,
        and independently errored envelopes.
    """
    by_id = {attempt.attack_result_id: attempt for attempt in attempts}
    return [
        attempt
        for attempt in attempts
        if not _is_orchestration_envelope(attempt)
        or not any(child_id in by_id for child_id in attempt.child_attack_result_ids)
        or (
            attempt.outcome == AttackOutcome.ERROR
            and not any(
                child_id in by_id and by_id[child_id].outcome == AttackOutcome.ERROR
                for child_id in attempt.child_attack_result_ids
            )
        )
    ]


def select_execution_attack_result_ids(
    scenario_result: ScenarioResult,
    *,
    plan: ScenarioRunPlan | None = None,
    use_saved_plan: bool = True,
) -> set[str]:
    """
    Select the IDs of the attack results that count as execution attempts.

    Applies ``select_execution_attempts`` to each execution unit, so the selection matches
    ``ScenarioExecutionStatistics.attempts``: an orchestration envelope is left out when its
    child attempts are present, unless it has an ERROR outcome that none of its linked children
    record.

    Args:
        scenario_result (ScenarioResult): The scenario result with its hydrated attack results.
        plan (ScenarioRunPlan | None): An explicit run plan. Defaults to None.
        use_saved_plan (bool): When ``plan`` is None, whether to use the plan saved in the result's
            metadata. Pass False to resolve the result as a legacy run. Defaults to True.

    Returns:
        set[str]: The selected attack result IDs.
    """
    if plan is None and use_saved_plan:
        plan = load_scenario_run_plan(scenario_result)
    plan_lookup = ScenarioPlanLookup.from_plan(plan=plan)
    attempts_by_unit: dict[ScenarioExecutionUnit, list[ScenarioAttempt]] = {}
    for atomic_attack_name, results in scenario_result.attack_results.items():
        for attack_result in results:
            attempt = resolve_attack_result_attempt(
                atomic_attack_name=atomic_attack_name,
                attack_result=attack_result,
                plan_lookup=plan_lookup,
            )
            attempts_by_unit.setdefault(attempt.unit, []).append(attempt)
    return {
        attempt.attempt_id
        for unit_attempts in attempts_by_unit.values()
        for attempt in select_execution_attempts(unit_attempts)
    }


def select_effective_attack_results(
    scenario_result: ScenarioResult,
    *,
    plan: ScenarioRunPlan | None,
) -> dict[ScenarioExecutionUnit, tuple[ScenarioAttempt, AttackResult]]:
    """
    Select the latest top-level attempt for each counted execution unit.

    Counted units are the planned units of ``plan``, or every resolved unit when ``plan`` is None,
    matching ``compute_scenario_statistics``. Attempts are ordered by timestamp, then attempt ID.
    A unit without a top-level completion has no entry.

    Args:
        scenario_result (ScenarioResult): The scenario result with its hydrated attack results.
        plan (ScenarioRunPlan | None): The run plan to resolve units against, or None for a legacy run.

    Returns:
        dict[ScenarioExecutionUnit, tuple[ScenarioAttempt, AttackResult]]: The selected attempt and
        its attack result for each unit that has one.
    """
    lookup = ScenarioPlanLookup.from_plan(plan=plan)
    planned = (
        {
            ScenarioExecutionUnit(atomic_group_id=group.id, seed_group_id=seed)
            for group in plan.atomic_groups
            for seed in group.seed_group_ids
        }
        if plan is not None
        else None
    )
    attempts: dict[ScenarioExecutionUnit, list[tuple[ScenarioAttempt, AttackResult]]] = {}
    for name, results in scenario_result.attack_results.items():
        for result in results:
            attempt = resolve_attack_result_attempt(atomic_attack_name=name, attack_result=result, plan_lookup=lookup)
            if planned is None or attempt.unit in planned:
                attempts.setdefault(attempt.unit, []).append((attempt, result))
    effective: dict[ScenarioExecutionUnit, tuple[ScenarioAttempt, AttackResult]] = {}
    for unit, entries in attempts.items():
        completions = sorted(
            (entry for entry in entries if entry[0].attempt_index is None),
            key=lambda entry: (entry[0].timestamp, entry[0].attempt_id),
        )
        if completions:
            effective[unit] = completions[-1]
    return effective


def retry_pressure(*, attempts_per_unit: Iterable[int], persisted_retries: Iterable[int]) -> int:
    """
    Combine per-attempt retries with re-attempts of the same execution unit.

    Returns:
        int: Total retry pressure.
    """
    within_attempts = sum(max(0, retries) for retries in persisted_retries)
    repeated_units = sum(max(0, count - 1) for count in attempts_per_unit)
    return within_attempts + repeated_units


def compute_producer_counts(attempts: Iterable[_CountableAttempt]) -> ScenarioProducerCounts:
    """
    Compute role-aware attempt, error, and retry accounting across attempts.

    Args:
        attempts (Iterable[_CountableAttempt]): Chronological or arbitrary attempt sequence.

    Returns:
        ScenarioProducerCounts: Role-specific attempts, errors, and retries.
    """
    target_facing_attempts = 0
    target_facing_errors = 0
    target_facing_retries = 0
    orchestration_attempts = 0
    orchestration_errors = 0
    orchestration_retries = 0
    unknown_attempts = 0
    unknown_errors = 0
    unknown_retries = 0

    for attempt in attempts:
        role = getattr(attempt, "result_role", None)
        outcome = getattr(attempt, "outcome", None)
        retries = max(getattr(attempt, "total_retries", 0), 0)
        is_error = int(outcome == AttackOutcome.ERROR)

        if role == AttackResultRole.TARGET_FACING:
            target_facing_attempts += 1
            target_facing_errors += is_error
            target_facing_retries += retries
        elif role == AttackResultRole.ORCHESTRATION:
            orchestration_attempts += 1
            orchestration_errors += is_error
            orchestration_retries += retries
        else:
            unknown_attempts += 1
            unknown_errors += is_error
            unknown_retries += retries

    return ScenarioProducerCounts(
        target_facing=ScenarioProducerCategoryCounts(
            attempts=target_facing_attempts,
            errors=target_facing_errors,
            retries=target_facing_retries,
        ),
        orchestration=ScenarioProducerCategoryCounts(
            attempts=orchestration_attempts,
            errors=orchestration_errors,
            retries=orchestration_retries,
        ),
        unknown=ScenarioProducerCategoryCounts(
            attempts=unknown_attempts,
            errors=unknown_errors,
            retries=unknown_retries,
        ),
    )


def _execution_history(attempts: Sequence[_AttemptT]) -> tuple[list[_AttemptT], int]:
    """
    Count one execution unit's history over the attempts ``select_execution_attempts`` selects.

    Returns:
        tuple[list[_AttemptT], int]: The unit's errored execution attempts and its retry pressure.
    """
    execution_attempts = select_execution_attempts(attempts)
    errored = [attempt for attempt in execution_attempts if attempt.outcome == AttackOutcome.ERROR]
    retries = retry_pressure(
        attempts_per_unit=[len(execution_attempts)],
        persisted_retries=[attempt.total_retries for attempt in execution_attempts],
    )
    return errored, retries


def count_execution_units(
    *,
    units: Iterable[ScenarioExecutionUnit],
    attempts_by_unit: Mapping[ScenarioExecutionUnit, Sequence[_CountableAttempt]],
    planned: int | None,
    producer_attempts: Iterable[_CountableAttempt] | None = None,
) -> ScenarioProgressCounts:
    """
    Count effective execution units from chronologically ordered attempts.

    Attempts are ordered oldest first. The latest top-level result decides the unit's
    outcome; children cannot complete their compound unit. Historical pressure counts only the
    attempts ``select_execution_attempts`` selects for the unit.

    Returns:
        ScenarioProgressCounts: Shared statistics for latest unit outcomes plus historical errors and retries.
    """
    counts: Counter[AttackOutcome] = Counter()
    errors = 0
    retries = 0
    unit_attempts: list[_CountableAttempt] = []

    for unit in units:
        attempts = attempts_by_unit.get(unit, ())
        if not attempts:
            continue
        completions = [attempt for attempt in attempts if getattr(attempt, "attempt_index", None) is None]
        if completions:
            counts[completions[-1].outcome] += 1
        errored, unit_retries = _execution_history(attempts)
        errors += len(errored)
        retries += unit_retries
        unit_attempts.extend(attempts)

    producer_counts = compute_producer_counts(producer_attempts if producer_attempts is not None else unit_attempts)
    outcomes = compute_outcome_statistics(counts)
    return ScenarioProgressCounts(
        completed=outcomes.total_results,
        planned=planned,
        succeeded=outcomes.successes,
        success_percentage=success_percentage(succeeded=outcomes.successes, completed=outcomes.total_results),
        errors=errors,
        retries=retries,
        producer_counts=producer_counts,
        outcomes=outcomes,
    )


def combine_execution_counts(counts: Iterable[ScenarioProgressCounts]) -> ScenarioProgressCounts:
    """
    Combine counts for disjoint sets of execution units, such as the atomic attacks of one display group.

    Returns:
        ScenarioProgressCounts: The summed counts with the success percentage recomputed. ``planned`` is
            None unless every input has one. ``outcomes`` is None if a nonempty legacy input
            lacks its breakdown; historical errors cannot reconstruct latest outcomes.
    """
    counts = [ScenarioProgressCounts.model_validate(item) for item in counts]
    completed = sum(item.completed for item in counts)
    succeeded = sum(item.succeeded for item in counts)
    planned = [item.planned for item in counts]
    producer_counts = ScenarioProducerCounts(
        target_facing=ScenarioProducerCategoryCounts(
            attempts=sum(item.producer_counts.target_facing.attempts for item in counts),
            errors=sum(item.producer_counts.target_facing.errors for item in counts),
            retries=sum(item.producer_counts.target_facing.retries for item in counts),
        ),
        orchestration=ScenarioProducerCategoryCounts(
            attempts=sum(item.producer_counts.orchestration.attempts for item in counts),
            errors=sum(item.producer_counts.orchestration.errors for item in counts),
            retries=sum(item.producer_counts.orchestration.retries for item in counts),
        ),
        unknown=ScenarioProducerCategoryCounts(
            attempts=sum(item.producer_counts.unknown.attempts for item in counts),
            errors=sum(item.producer_counts.unknown.errors for item in counts),
            retries=sum(item.producer_counts.unknown.retries for item in counts),
        ),
    )

    if any(item.completed and item.outcomes is None for item in counts):
        logger.warning("Cannot combine outcome statistics from legacy scenario counts without an outcome breakdown.")
        outcomes = None
    else:
        outcomes = combine_outcome_statistics(item.outcomes for item in counts if item.outcomes is not None)

    return ScenarioProgressCounts(
        completed=completed,
        planned=(
            # The empty group carries no plan at all, so it reports None rather
            # than a vacuous sum() of 0.
            sum(value for value in planned if value is not None)
            if planned and all(v is not None for v in planned)
            else None
        ),
        succeeded=succeeded,
        success_percentage=success_percentage(succeeded=succeeded, completed=completed),
        errors=sum(item.errors for item in counts),
        retries=sum(item.retries for item in counts),
        producer_counts=producer_counts,
        outcomes=outcomes,
    )


def compute_objective_summaries(
    *,
    plan: ScenarioRunPlan,
    attempts_by_unit: Mapping[ScenarioExecutionUnit, Sequence[_CountableAttempt]],
) -> list[ScenarioObjectiveSummary]:
    """
    Group planned units by seed and technique, selecting each trial's latest top-level result.

    The saved plan supplies missing trials, not a loaded result page or stored parent counts.
    A success decides an objective; otherwise it has no verdict while trials are pending and is
    ERROR while a trial's latest result errored, so unfinished trials never read as FAILURE.
    Each trial names its latest result, so clients show the same latest results without choosing
    them from whatever results they have loaded. Trials count errors and retries the way
    ``count_execution_units`` counts a unit, so a display group's objectives add up to its counts.
    An attack never shares a summary with a control, even when both send the seed with one technique.

    Returns:
        list[ScenarioObjectiveSummary]: Computed summaries without synthetic attack results.
    """
    buckets: dict[tuple[str, str, str, str | None, bool], list[ScenarioRunPlanAtomicGroup]] = {}
    for group in plan.atomic_groups:
        binding = group.objective_scorer_binding
        for seed_id in group.seed_group_ids:
            key = (
                seed_id,
                group.technique_label,
                group.technique_eval_hash,
                config_hash(binding.model_dump(mode="json")) if binding else None,
                group.counts_as_attack,
            )
            buckets.setdefault(key, []).append(group)
    summaries: list[ScenarioObjectiveSummary] = []
    for (seed_id, name, eval_hash, *_), groups in buckets.items():
        latest: list[AttackOutcome] = []
        trials: list[ScenarioObjectiveTrial] = []
        for group in groups:
            unit = ScenarioExecutionUnit(atomic_group_id=group.id, seed_group_id=seed_id)
            attempts = attempts_by_unit.get(unit, ())
            completions = [attempt for attempt in attempts if attempt.attempt_index is None]
            errored, retries = _execution_history(attempts)
            latest_error_message: str | None = None
            if errored:
                last_error = max(errored, key=lambda attempt: (attempt.timestamp, attempt.attack_result_id))
                latest_error_message = last_error.error_message or last_error.error_type
            latest_result_id: str | None = None
            if completions:
                selected = max(completions, key=lambda attempt: (attempt.timestamp, attempt.attack_result_id))
                latest.append(selected.outcome)
                latest_result_id = selected.attack_result_id
            trials.append(
                ScenarioObjectiveTrial(
                    atomic_group_id=group.id,
                    latest_result_id=latest_result_id,
                    retries=retries,
                    errors=len(errored),
                    latest_error_message=latest_error_message,
                )
            )
        pending = len(groups) - len(latest)
        display_groups = {group.display_group for group in groups}
        summaries.append(
            ScenarioObjectiveSummary(
                seed_group_id=seed_id,
                technique_name=name,
                technique_eval_hash=eval_hash,
                trials=trials,
                display_group=display_groups.pop() if len(display_groups) == 1 else None,
                outcome=compute_objective_verdict(latest, pending=pending),
                planned=len(groups),
                pending=pending,
                outcomes=compute_outcome_statistics(Counter(latest)),
                retries=sum(trial.retries for trial in trials),
                errors=sum(trial.errors for trial in trials),
            )
        )
    return summaries


def count_display_group_objectives(
    summaries: Iterable[ScenarioObjectiveSummary],
) -> dict[str, ScenarioObjectiveCounts]:
    """
    Count each display group's objectives and their verdicts.

    Objectives whose trials span display groups belong to none.

    Args:
        summaries (Iterable[ScenarioObjectiveSummary]): Summaries from ``compute_objective_summaries``.

    Returns:
        dict[str, ScenarioObjectiveCounts]: Counts keyed by display group label, for groups with objectives.
    """
    by_display_group: dict[str, list[ScenarioObjectiveSummary]] = {}
    for summary in summaries:
        if summary.display_group is not None:
            by_display_group.setdefault(summary.display_group, []).append(summary)
    return {
        display_group: _count_objective_verdicts(group_summaries)
        for display_group, group_summaries in by_display_group.items()
    }


def _count_objective_verdicts(summaries: Sequence[ScenarioObjectiveSummary]) -> ScenarioObjectiveCounts:
    verdicts = Counter(summary.outcome for summary in summaries if summary.outcome is not None)
    return ScenarioObjectiveCounts(
        planned=len(summaries),
        completed=verdicts.total(),
        outcomes=compute_outcome_statistics(verdicts),
    )


@dataclass(frozen=True, slots=True)
class ScenarioRunCounts:
    """Execution-unit counts for one scenario run, overall and by atomic group ID."""

    overall: ScenarioProgressCounts
    atomic_groups: dict[str, ScenarioProgressCounts]
    #: Counted units with at least one attempt.
    attempted_units: int


def count_scenario_run(
    *,
    attempts: Iterable[ScenarioAttempt],
    atomic_groups: Sequence[ScenarioRunPlanAtomicGroup] | None,
) -> ScenarioRunCounts:
    """
    Count one run's resolved attempts by execution unit, overall and per atomic group.

    With planned atomic groups, counts cover the planned units and attempts outside them only add
    producer counts. Without them (legacy runs), every resolved unit counts. Each atomic group that
    has attempts outside the plan is counted as an unplanned group.

    Args:
        attempts (Iterable[ScenarioAttempt]): The run's attempts, already resolved to units.
        atomic_groups (Sequence[ScenarioRunPlanAtomicGroup] | None): The planned groups, or None
            for runs counted without a plan.

    Returns:
        ScenarioRunCounts: The run's counts.
    """
    ordered = sorted(attempts, key=lambda attempt: (attempt.timestamp, attempt.attempt_id))
    attempts_by_unit: dict[ScenarioExecutionUnit, list[ScenarioAttempt]] = {}
    attempts_by_group: dict[str, list[ScenarioAttempt]] = {}
    for attempt in ordered:
        attempts_by_unit.setdefault(attempt.unit, []).append(attempt)
        attempts_by_group.setdefault(attempt.unit.atomic_group_id, []).append(attempt)

    planned_units_by_group = {
        group.id: [ScenarioExecutionUnit(atomic_group_id=group.id, seed_group_id=seed) for seed in group.seed_group_ids]
        for group in atomic_groups or ()
    }
    counted_units = (
        list(dict.fromkeys(unit for units in planned_units_by_group.values() for unit in units))
        if atomic_groups is not None
        else list(attempts_by_unit)
    )
    group_counts = {
        group_id: count_execution_units(
            units=units,
            attempts_by_unit=attempts_by_unit,
            planned=len(units),
            producer_attempts=attempts_by_group.get(group_id, ()),
        )
        for group_id, units in planned_units_by_group.items()
    }
    for group_id, group_attempts in attempts_by_group.items():
        if group_id not in group_counts:
            group_counts[group_id] = count_execution_units(
                units=list(dict.fromkeys(attempt.unit for attempt in group_attempts)),
                attempts_by_unit=attempts_by_unit,
                planned=None,
                producer_attempts=group_attempts,
            )
    return ScenarioRunCounts(
        overall=count_execution_units(
            units=counted_units,
            attempts_by_unit=attempts_by_unit,
            planned=len(counted_units) if atomic_groups is not None else None,
            producer_attempts=ordered,
        ),
        atomic_groups=group_counts,
        attempted_units=sum(1 for unit in counted_units if unit in attempts_by_unit),
    )


def compute_scenario_statistics(
    scenario_result: ScenarioResult,
    *,
    plan: ScenarioRunPlan | None = None,
    use_saved_plan: bool = True,
) -> ScenarioExecutionStatistics:
    """
    Calculate effective execution-unit statistics for a scenario result.

    With a run plan, counts cover the planned units, and attempts that match no planned unit are
    reported as unattributed. Without one (legacy results), every resolved unit counts and display
    groups come from ``display_group_map``. Producer counts include all saved attempts by recorded
    atomic attack name, even when a configuration matches no planned unit. Display groups use a
    resolved planned group when available, otherwise the saved display-group mapping.
    Separate attack, baseline and control summaries use only explicit baseline and control group kinds,
    resolving identities against the complete plan. All existing overall, group, scorer and progress
    counts remain all-execution; unattributed attempts stay on the attack side.

    Args:
        scenario_result (ScenarioResult): The scenario result with its hydrated attack results.
        plan (ScenarioRunPlan | None): An explicit run plan. Defaults to None.
        use_saved_plan (bool): When ``plan`` is None, whether to use the plan saved in the result's
            metadata. Pass False to count the result as a legacy run. Defaults to True.

    Returns:
        ScenarioExecutionStatistics: Overall, per atomic attack, and per display group counts.
    """
    if plan is None and use_saved_plan:
        plan = load_scenario_run_plan(scenario_result)
    plan_lookup = ScenarioPlanLookup.from_plan(plan=plan)
    planned_groups = plan.atomic_groups if plan is not None else []
    non_attack_ids = {group.id for group in planned_groups if not group.counts_as_attack}
    baseline_ids = {group.id for group in planned_groups if group.kind == ScenarioRunPlanGroupKind.BASELINE}
    control_ids: dict[str, set[str]] = {}
    for group in planned_groups:
        if group.kind == ScenarioRunPlanGroupKind.CONTROL:
            control_ids.setdefault(group.display_group, set()).add(group.id)
    attempts = []
    attack_objectives: set[str] = set()
    for atomic_attack_name, results in scenario_result.attack_results.items():
        for attack_result in results:
            attempt = resolve_attack_result_attempt(
                atomic_attack_name=atomic_attack_name,
                attack_result=attack_result,
                plan_lookup=plan_lookup,
            )
            attempts.append(attempt)
            if attempt.unit.atomic_group_id not in non_attack_ids:
                attack_objectives.add(attack_result.objective)
    attempts.sort(key=lambda attempt: (attempt.timestamp, attempt.attempt_id))
    attempts_by_unit: dict[ScenarioExecutionUnit, list[ScenarioAttempt]] = {}
    for attempt in attempts:
        attempts_by_unit.setdefault(attempt.unit, []).append(attempt)

    units_by_name: dict[str, list[ScenarioExecutionUnit]] = {}
    units_by_display_group: dict[str, list[ScenarioExecutionUnit]] = {}
    unit_names: dict[ScenarioExecutionUnit, str] = {}
    if plan is not None:
        for group in plan.atomic_groups:
            group_units = [
                ScenarioExecutionUnit(atomic_group_id=group.id, seed_group_id=seed_group_id)
                for seed_group_id in group.seed_group_ids
            ]
            units_by_name.setdefault(group.atomic_attack_name, []).extend(group_units)
            units_by_display_group.setdefault(group.display_group, []).extend(group_units)
            unit_names.update(dict.fromkeys(group_units, group.atomic_attack_name))
        counted_units = list(dict.fromkeys(unit for units in units_by_name.values() for unit in units))
        planned: int | None = len(counted_units)
    else:
        for unit, unit_attempts in attempts_by_unit.items():
            name = unit_attempts[0].atomic_attack_name
            units_by_name.setdefault(name, []).append(unit)
            display_group = scenario_result.display_group_map.get(name, name)
            units_by_display_group.setdefault(display_group, []).append(unit)
            unit_names[unit] = name
        counted_units = list(attempts_by_unit)
        planned = None

    counted = set(counted_units)
    unattributed_attempts = sum(
        len(unit_attempts) for unit, unit_attempts in attempts_by_unit.items() if unit not in counted
    )

    producer_attempts_by_name: dict[str, list[ScenarioAttempt]] = {}
    producer_attempts_by_display_group: dict[str, list[ScenarioAttempt]] = {}

    planned_groups_by_id = {group.id: group for group in plan.atomic_groups} if plan is not None else {}
    for attempt in attempts:
        name = attempt.atomic_attack_name
        planned_group = planned_groups_by_id.get(attempt.unit.atomic_group_id)
        display_group = (
            planned_group.display_group
            if planned_group is not None
            else scenario_result.display_group_map.get(name, name)
        )
        producer_attempts_by_name.setdefault(name, []).append(attempt)
        producer_attempts_by_display_group.setdefault(display_group, []).append(attempt)

    attack_names = list(units_by_name.keys())
    attack_names.extend(name for name in producer_attempts_by_name if name not in units_by_name)

    display_group_names = list(units_by_display_group.keys())
    display_group_names.extend(dg for dg in producer_attempts_by_display_group if dg not in units_by_display_group)

    def _count(
        units: Sequence[ScenarioExecutionUnit],
        *,
        producer_attempts: Iterable[_CountableAttempt] | None = None,
    ) -> ScenarioProgressCounts:
        return count_execution_units(
            units=units,
            attempts_by_unit=attempts_by_unit,
            planned=len(units) if planned is not None else None,
            producer_attempts=producer_attempts,
        )

    def _count_groups(group_ids: set[str]) -> ScenarioProgressCounts:
        return _count(
            [unit for unit in counted_units if unit.atomic_group_id in group_ids],
            producer_attempts=[attempt for attempt in attempts if attempt.unit.atomic_group_id in group_ids],
        )

    atomic_attack_attempts = {}
    for name, group_attempts in producer_attempts_by_name.items():
        grouped: dict[ScenarioExecutionUnit, list[ScenarioAttempt]] = {}
        for attempt in group_attempts:
            grouped.setdefault(attempt.unit, []).append(attempt)
        atomic_attack_attempts[name] = sum(len(select_execution_attempts(group)) for group in grouped.values())

    run_scorer_identifier = scenario_result.objective_scorer_identifier
    objective_scorers = _compute_objective_scorer_statistics(
        units=counted_units,
        unit_names=unit_names,
        attempts_by_unit=attempts_by_unit,
        planned_groups_by_id=planned_groups_by_id,
        run_scorer_identifier=(
            run_scorer_identifier if isinstance(run_scorer_identifier, ComponentIdentifier) else None
        ),
        is_planned=planned is not None,
    )
    attack_units = [unit for unit in counted_units if unit.atomic_group_id not in non_attack_ids]
    attack_attempts = [attempt for attempt in attempts if attempt.unit.atomic_group_id not in non_attack_ids]
    attack_objective_scorers = (
        _compute_objective_scorer_statistics(
            units=attack_units,
            unit_names=unit_names,
            attempts_by_unit=attempts_by_unit,
            planned_groups_by_id=planned_groups_by_id,
            run_scorer_identifier=(
                run_scorer_identifier if isinstance(run_scorer_identifier, ComponentIdentifier) else None
            ),
            is_planned=planned is not None,
        )
        if non_attack_ids
        else objective_scorers
    )

    objective_summaries = (
        compute_objective_summaries(plan=plan, attempts_by_unit=attempts_by_unit) if plan is not None else []
    )
    attack_summaries = [
        summary
        for summary in objective_summaries
        if all(trial.atomic_group_id not in non_attack_ids for trial in summary.trials)
    ]
    # A summary can plan several executions without repeated trials, so only trial_index marks them.
    repeats_attack_trials = any(
        group.trial_index is not None
        for group_id, group in planned_groups_by_id.items()
        if group_id not in non_attack_ids
    )
    return ScenarioExecutionStatistics(
        overall=_count(counted_units, producer_attempts=attempts),
        atomic_attacks={
            name: _count(
                units_by_name.get(name, ()),
                producer_attempts=producer_attempts_by_name.get(name, ()),
            )
            for name in attack_names
        },
        display_groups={
            name: _count(
                units_by_display_group.get(name, ()),
                producer_attempts=producer_attempts_by_display_group.get(name, ()),
            )
            for name in display_group_names
        },
        attempts=sum(len(select_execution_attempts(unit_attempts)) for unit_attempts in attempts_by_unit.values()),
        atomic_attack_attempts=atomic_attack_attempts,
        unattributed_attempts=unattributed_attempts,
        objective_scorers=objective_scorers,
        objective_scorer_scope=objective_scorer_scope(objective_scorers),
        objective_summaries=objective_summaries,
        display_group_objectives=count_display_group_objectives(objective_summaries),
        attack_counts=_count(attack_units, producer_attempts=attack_attempts) if non_attack_ids else None,
        baseline_counts=_count_groups(baseline_ids) if baseline_ids else None,
        control_counts={name: _count_groups(group_ids) for name, group_ids in control_ids.items()},
        attack_attempts=sum(
            len(select_execution_attempts(unit_attempts))
            for unit, unit_attempts in attempts_by_unit.items()
            if unit.atomic_group_id not in non_attack_ids
        ),
        attack_objective_scorers=attack_objective_scorers,
        attack_technique_count=(
            len({group.technique_label for group in plan.atomic_groups if group.counts_as_attack})
            if plan is not None
            else len(scenario_result.get_display_groups())
        ),
        attack_objective_count=len(attack_objectives),
        attack_objective_verdicts=(
            _count_objective_verdicts(attack_summaries) if repeats_attack_trials and attack_summaries else None
        ),
    )


# Weakest evidence first: attribution reports the least direct source any of the scorer's units used.
_ATTRIBUTION_STRENGTH = {
    ScenarioObjectiveScorerAttribution.RUN: 0,
    ScenarioObjectiveScorerAttribution.PLANNED: 1,
    ScenarioObjectiveScorerAttribution.RECORDED: 2,
}


@dataclass(slots=True)
class _ObjectiveScorerBucket:
    """Execution units attributed to one objective scorer while their statistics are collected."""

    scorer_hash: str | None
    units: list[ScenarioExecutionUnit] = field(default_factory=list)
    attributions: set[ScenarioObjectiveScorerAttribution] = field(default_factory=set)
    attempted_attributions: set[ScenarioObjectiveScorerAttribution] = field(default_factory=set)
    scorer_identifier: ComponentIdentifier | None = None
    binding: ScenarioRunPlanScorerBinding | None = None

    @property
    def attribution(self) -> ScenarioObjectiveScorerAttribution:
        """The weakest evidence among attempted units, or among all units before any attempt."""
        candidates = self.attempted_attributions or self.attributions
        return min(candidates, key=lambda value: _ATTRIBUTION_STRENGTH.get(value, -1))


def _attribute_unit(
    *,
    attempts: Sequence[ScenarioAttempt],
    binding: ScenarioRunPlanScorerBinding | None,
    run_scorer_identifier: ComponentIdentifier | None,
    plan_binds_scorers: bool,
) -> tuple[ScenarioObjectiveScorerAttribution, str | None, ComponentIdentifier | None]:
    """
    Attribute one execution unit to the objective scorer that judged it.

    The scorer recorded on the unit's effective result (its latest completion) is preferred, then
    one recorded by every linked child result of that completion. Mixed child scorers, or a linked
    child whose scorer is unidentified (a nested compound or an unloaded result), never credit one
    child or fall back to the plan or run: they are conflicting when a recorded child scorer differs
    from the binding, else unknown. A planned pool binding applies when the effective result links
    no children and records no scorer, and a single-scorer run's identifier applies only when the
    plan binds no scorers. Earlier executions of a resumed unit never decide its objective scorer.

    Returns:
        tuple[ScenarioObjectiveScorerAttribution, str | None, ComponentIdentifier | None]: The attribution,
            scorer hash, and scorer identifier when known.
    """
    completions = [attempt for attempt in attempts if attempt.attempt_index is None]
    effective = completions[-1] if completions else (attempts[-1] if attempts else None)
    recorded = effective.objective_scorer if effective is not None else None
    if recorded is None and effective is not None and effective.child_attack_result_ids:
        child_ids = set(effective.child_attack_result_ids)
        children = [attempt for attempt in attempts if attempt.attempt_id in child_ids]
        child_scorers = {
            child.objective_scorer.hash: child.objective_scorer
            for child in children
            if child.objective_scorer is not None
        }
        # A nested compound or an unloaded result leaves a linked child's scorer unidentified.
        complete = {child.attempt_id for child in children} == child_ids and all(
            child.objective_scorer is not None for child in children
        )
        if len(child_scorers) > 1 or not complete:
            contradicts_binding = binding is not None and any(
                scorer_hash != binding.scorer_hash for scorer_hash in child_scorers
            )
            attribution = (
                ScenarioObjectiveScorerAttribution.CONFLICT
                if contradicts_binding
                else ScenarioObjectiveScorerAttribution.UNKNOWN
            )
            return attribution, None, None
        recorded = next(iter(child_scorers.values()))

    if recorded is not None:
        if binding is not None and recorded.hash != binding.scorer_hash:
            return ScenarioObjectiveScorerAttribution.CONFLICT, None, None
        return ScenarioObjectiveScorerAttribution.RECORDED, recorded.hash, recorded
    if binding is not None:
        return ScenarioObjectiveScorerAttribution.PLANNED, binding.scorer_hash, None
    if run_scorer_identifier is not None and not plan_binds_scorers:
        return ScenarioObjectiveScorerAttribution.RUN, run_scorer_identifier.hash, run_scorer_identifier
    return ScenarioObjectiveScorerAttribution.UNKNOWN, None, None


def _compute_objective_scorer_statistics(
    *,
    units: Sequence[ScenarioExecutionUnit],
    unit_names: Mapping[ScenarioExecutionUnit, str],
    attempts_by_unit: Mapping[ScenarioExecutionUnit, Sequence[ScenarioAttempt]],
    planned_groups_by_id: Mapping[str, ScenarioRunPlanAtomicGroup],
    run_scorer_identifier: ComponentIdentifier | None,
    is_planned: bool,
) -> list[ScenarioObjectiveScorerStatistics]:
    """
    Split the counted execution units by the objective scorer that judged them.

    Units are grouped by scorer hash; conflicting and unknown attributions get one group each.
    Each group is counted with the same latest-attempt policy as the overall statistics.

    Returns:
        list[ScenarioObjectiveScorerStatistics]: One entry per objective scorer, in unit order.
    """
    plan_binds_scorers = any(group.objective_scorer_binding is not None for group in planned_groups_by_id.values())
    buckets: dict[tuple[ScenarioObjectiveScorerAttribution | None, str | None], _ObjectiveScorerBucket] = {}
    for unit in units:
        attempts = attempts_by_unit.get(unit, ())
        planned_group = planned_groups_by_id.get(unit.atomic_group_id)
        binding = planned_group.objective_scorer_binding if planned_group is not None else None
        attribution, scorer_hash, identifier = _attribute_unit(
            attempts=attempts,
            binding=binding,
            run_scorer_identifier=run_scorer_identifier,
            plan_binds_scorers=plan_binds_scorers,
        )
        # Known scorers share one bucket whatever the evidence; conflicts and unknowns get their own.
        key = (None, scorer_hash) if scorer_hash is not None else (attribution, None)
        bucket = buckets.setdefault(key, _ObjectiveScorerBucket(scorer_hash=scorer_hash))
        bucket.units.append(unit)
        bucket.attributions.add(attribution)
        if attempts:
            bucket.attempted_attributions.add(attribution)
        if bucket.scorer_identifier is None and identifier is not None:
            bucket.scorer_identifier = identifier
        if bucket.binding is None and binding is not None and binding.scorer_hash == scorer_hash:
            bucket.binding = binding

    objective_scorers: list[ScenarioObjectiveScorerStatistics] = []
    for bucket in buckets.values():
        units_by_name: dict[str, list[ScenarioExecutionUnit]] = {}
        for unit in bucket.units:
            units_by_name.setdefault(unit_names.get(unit, ""), []).append(unit)
        objective_scorers.append(
            ScenarioObjectiveScorerStatistics(
                attribution=bucket.attribution,
                scorer_hash=bucket.scorer_hash,
                scorer_identifier=bucket.scorer_identifier,
                candidate_index=bucket.binding.candidate_index if bucket.binding is not None else None,
                evaluation=bucket.binding.evaluation if bucket.binding is not None else None,
                overall=count_execution_units(
                    units=bucket.units,
                    attempts_by_unit=attempts_by_unit,
                    planned=len(bucket.units) if is_planned else None,
                ),
                atomic_attacks={
                    name: count_execution_units(
                        units=name_units,
                        attempts_by_unit=attempts_by_unit,
                        planned=len(name_units) if is_planned else None,
                    )
                    for name, name_units in units_by_name.items()
                },
            )
        )
    return objective_scorers


def objective_scorer_scope(
    objective_scorers: Sequence[ScenarioObjectiveScorerStatistics],
) -> ScenarioObjectiveScorerScope:
    """
    Classify whether one identified objective scorer judged every completed unit.

    Only scorers with completed units count: a planned scorer that has not judged anything yet
    does not make the completed results mixed.

    Returns:
        ScenarioObjectiveScorerScope: The scope of the completed results.
    """
    active = [objective_scorer for objective_scorer in objective_scorers if objective_scorer.overall.completed]
    if not active:
        return ScenarioObjectiveScorerScope.NO_RESULTS
    if len(active) > 1:
        return ScenarioObjectiveScorerScope.MIXED_SCORERS
    if active[0].scorer_hash is None:
        return ScenarioObjectiveScorerScope.UNKNOWN_SCORER
    return ScenarioObjectiveScorerScope.SINGLE_SCORER


def _timestamp_order_key(timestamp: object) -> datetime:
    """
    Normalize potentially malformed timestamps from mutable result objects.

    Returns:
        datetime: The timestamp or a stable earliest-time fallback.
    """
    return timestamp if isinstance(timestamp, datetime) else datetime.min.replace(tzinfo=UTC)
