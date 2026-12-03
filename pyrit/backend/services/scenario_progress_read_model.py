# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Incremental read model for persisted scenario progress."""

import asyncio
import logging
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncGenerator, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pyrit.analytics import (
    combine_outcome_statistics,
    compute_independent_trial_statistics,
    compute_outcome_statistics,
    compute_scenario_statistics,
    compute_trial_success_rate,
    count_execution_units,
)
from pyrit.analytics.scenario_statistics import (
    ScenarioPlanLookup,
    resolve_attack_result_attempt,
    resolve_execution_unit,
    retry_attempt_count,
    retry_pressure,
)
from pyrit.common.path import SCORER_EVALS_PATH
from pyrit.common.utils import to_sha256
from pyrit.memory import AttackResultKeysetCursor, MemoryInterface
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    AttackResultMetadata,
    AttackResultRole,
    AttackTechniqueIdentifier,
    ComponentIdentifier,
    ConversationSummary,
    IndependentTrialSummary,
    OutcomeStatistics,
    ScenarioAtomicGroupProgress,
    ScenarioAttackResultDelta,
    ScenarioAttackTechniqueDetails,
    ScenarioComponentIdentity,
    ScenarioDisplayGroupProgress,
    ScenarioExecutionUnit,
    ScenarioHierarchyDiagnostics,
    ScenarioHierarchyGroup,
    ScenarioHierarchyNode,
    ScenarioHierarchyProjection,
    ScenarioObjectiveScorer,
    ScenarioObjectiveScorerMetrics,
    ScenarioOrchestrationParentSummary,
    ScenarioProgressCounts,
    ScenarioProgressResult,
    ScenarioProgressSummary,
    ScenarioResult,
    ScenarioRunPlan,
    ScenarioRunPlanAtomicGroup,
    ScenarioRunPlanGroupKind,
    ScenarioRunPlanSeedGroup,
    ScenarioRunState,
    ScenarioScorerIdentity,
    ScenarioSeedGroupProgress,
    ScenarioTechniqueProgress,
    ScorerEvaluationIdentifier,
    ScorerIdentifier,
    project_behavioral_identity,
)
from pyrit.models.catalog import AttackErrorSummary, AttackRetrySummary
from pyrit.score import find_objective_metrics_by_eval_hash

logger = logging.getLogger(__name__)

# Execution-unit identity and plan lookup live in ``pyrit.analytics`` so the SDK, backend, and reports
# share one implementation. These names remain importable from here for compatibility.
ResultUnitIdentity = ScenarioExecutionUnit
__all__ = ["ResultUnitIdentity", "ScenarioPlanLookup", "ScenarioProgressReadModel", "ScenarioProgressSnapshot"]

# Technique seeds are rendered as content, so the REST payload carries only the
# fields the UI displays. All other narrowing is declared by identifier types and
# applied by ``project_behavioral_identity``.
_TECHNIQUE_SEEDS_CHILD = "technique_seeds"
_TECHNIQUE_SEED_DISPLAY_PARAMS = ("value", "data_type")
_MAX_HIERARCHY_DEPTH = 10
_MAX_HIERARCHY_NODES = 1000
_MAX_DIAGNOSTIC_ITEMS = 100
_MAX_RETRIES_PER_NODE = 100
_MAX_CHILD_REFERENCES = 500


def _resolve_executed_turns(delta: ScenarioAttackResultDelta) -> int:
    """
    Safely resolve executed turns without falling through on 0 or crashing on invalid metadata.

    Returns:
        int: The resolved turn count.
    """
    if delta.executed_turns is not None:
        return delta.executed_turns
    raw_val = delta.attack_metadata.get("executed_turns")
    if raw_val is not None:
        try:
            return int(raw_val)
        except (ValueError, TypeError):
            pass
    return 0


@dataclass(frozen=True, slots=True)
class ScenarioProgressSnapshot:
    """Immutable boundary returned after refreshing one run's progress state."""

    deltas: tuple[ScenarioAttackResultDelta, ...]
    results: tuple[ScenarioProgressResult, ...]
    summary: ScenarioProgressSummary
    plan: ScenarioRunPlan
    has_more: bool = False


@dataclass(frozen=True, slots=True)
class _ProgressSummaryState:
    """Inputs that determine whether a cached progress summary remains valid."""

    active_group_ids: tuple[str, ...]
    terminal: bool
    plan_complete: bool
    scorer_identity: str | None
    scorer_metrics: ScenarioObjectiveScorerMetrics | None


@dataclass
class _ProgressRefreshState:
    """Refresh ownership shared by a run's current caller and waiters."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    callers: int = 0


@dataclass
class _ProgressCacheEntry:
    """Hydrated and mapped progress state for one scenario run."""

    plan_signature: str | None = None
    deltas: list[ScenarioAttackResultDelta] = field(default_factory=list)
    results: list[ScenarioProgressResult] = field(default_factory=list)
    cursor: AttackResultKeysetCursor | None = None
    summary: ScenarioProgressSummary | None = None
    summary_state: _ProgressSummaryState | None = None
    has_more: bool = True


class ScenarioProgressReadModel:
    """Hydrate, map, cache, and summarize persisted progress with an event-loop-owned refresh lock per run."""

    _CACHE_MAX_RUNS = 32
    _STORAGE_PAGE_SIZE = 500
    # Covers coarse filesystem timestamps, up to FAT's 2-second resolution.
    _RECENT_FILE_WINDOW_NS = 2_000_000_000

    def __init__(self, *, memory: MemoryInterface) -> None:
        """Initialize a read model over the scenario-result store."""
        self._memory = memory
        self._cache: OrderedDict[str, _ProgressCacheEntry] = OrderedDict()
        self._refresh_states: dict[str, _ProgressRefreshState] = {}

    async def get_snapshot_async(
        self,
        *,
        scenario_result_id: str,
        plan: ScenarioRunPlan | None,
        plan_complete: bool,
        active_group_ids: Sequence[str],
        terminal: bool,
        objective_scorer_identifier: ComponentIdentifier | None,
        max_deltas: int | None = None,
    ) -> ScenarioProgressSnapshot:
        """
        Refresh and return the mapped progress state for one run.

        Args:
            scenario_result_id (str): Persisted scenario run ID.
            plan (ScenarioRunPlan | None): Saved run plan, if available.
            plan_complete (bool): Whether the plan includes all work.
            active_group_ids (Sequence[str]): Groups that are running.
            terminal (bool): Whether the run has stopped.
            objective_scorer_identifier (ComponentIdentifier | None): Objective scorer identity.
            max_deltas (int | None): Maximum deltas to hydrate, bounding cold queries.

        Returns:
            ScenarioProgressSnapshot: Deltas, mapped results, summary, and effective plan.
        """
        async with self._refresh_run_async(scenario_result_id=scenario_result_id):
            entry = self._get_cache_entry(scenario_result_id=scenario_result_id, plan=plan, terminal=terminal)
            first_new_index = len(entry.results)
            deltas_updated = await self._hydrate_new_deltas_async(
                scenario_result_id=scenario_result_id,
                entry=entry,
                terminal=terminal,
                max_deltas=max_deltas,
            )
            scorer_metrics = (
                await asyncio.to_thread(
                    self._load_objective_metrics,
                    eval_hash=ScorerEvaluationIdentifier(objective_scorer_identifier).eval_hash,
                )
                if objective_scorer_identifier is not None
                else None
            )
            return self._build_snapshot(
                entry=entry,
                first_new_index=first_new_index,
                plan=plan,
                plan_complete=plan_complete,
                active_group_ids=active_group_ids,
                terminal=terminal,
                objective_scorer_identifier=objective_scorer_identifier,
                deltas_updated=deltas_updated,
                scorer_metrics=scorer_metrics,
            )

    @asynccontextmanager
    async def _refresh_run_async(self, *, scenario_result_id: str) -> AsyncGenerator[None, None]:
        """Keep one run's lock and cache entry protected until its last caller exits."""
        state = self._refresh_states.get(scenario_result_id)
        if state is None:
            state = _ProgressRefreshState()
            self._refresh_states[scenario_result_id] = state
        state.callers += 1
        try:
            async with state.lock:
                yield
        finally:
            state.callers -= 1
            if state.callers == 0:
                del self._refresh_states[scenario_result_id]
            self._trim_cache()

    def _get_cache_entry(
        self, *, scenario_result_id: str, plan: ScenarioRunPlan | None, terminal: bool
    ) -> _ProgressCacheEntry:
        plan_signature = plan.model_dump_json() if plan is not None else None
        entry = self._cache.get(scenario_result_id)
        if entry is not None and entry.plan_signature == plan_signature:
            has_unenriched_identifier = any(
                delta.atomic_attack_identifier is not None and not delta.atomic_attack_identifier.seed_identifiers
                for delta in entry.deltas
            )
            was_terminal = entry.summary_state is not None and entry.summary_state.terminal
            # Concurrent attacks stamp a result when it finishes but may save it after a later-stamped
            # one, behind a cursor read while the run was live. Every result is saved before the run
            # stops, so the first read of a stopped run starts again from the beginning.
            if (terminal and not was_terminal) or (has_unenriched_identifier and not terminal):
                entry = None
        if entry is None or entry.plan_signature != plan_signature:
            entry = _ProgressCacheEntry(plan_signature=plan_signature)
            self._cache[scenario_result_id] = entry
        self._cache.move_to_end(scenario_result_id)
        self._trim_cache()

        return entry

    def _trim_cache(self) -> None:
        """Evict idle LRU entries; protected runs may temporarily exceed the limit."""
        if len(self._cache) <= self._CACHE_MAX_RUNS:
            return
        for scenario_result_id in list(self._cache):
            if len(self._cache) <= self._CACHE_MAX_RUNS:
                break
            if scenario_result_id not in self._refresh_states:
                del self._cache[scenario_result_id]

    def _build_snapshot(
        self,
        *,
        entry: _ProgressCacheEntry,
        first_new_index: int,
        plan: ScenarioRunPlan | None,
        plan_complete: bool,
        active_group_ids: Sequence[str],
        terminal: bool,
        objective_scorer_identifier: ComponentIdentifier | None,
        deltas_updated: bool = False,
        scorer_metrics: ScenarioObjectiveScorerMetrics | None = None,
    ) -> ScenarioProgressSnapshot:
        summary_plan = plan or self._synthesize_legacy_plan(deltas=entry.deltas)
        if len(entry.results) < len(entry.deltas):
            plan_lookup = ScenarioPlanLookup.from_plan(plan=summary_plan)
            entry.results.extend(
                self._map_progress_delta(delta=delta, plan_lookup=plan_lookup)
                for delta in entry.deltas[len(entry.results) :]
            )

        summary_state = _ProgressSummaryState(
            active_group_ids=tuple(active_group_ids),
            terminal=terminal,
            plan_complete=plan_complete,
            scorer_identity=(
                objective_scorer_identifier.model_dump_json() if objective_scorer_identifier is not None else None
            ),
            scorer_metrics=scorer_metrics,
        )
        if (
            entry.summary is None
            or deltas_updated
            or first_new_index < len(entry.deltas)
            or entry.summary_state != summary_state
        ):
            technique_details_by_group = self._build_technique_details_by_group(
                deltas=entry.deltas,
                results=entry.results,
            )
            entry.summary = self._build_progress_summary(
                plan=summary_plan,
                plan_complete=plan_complete,
                results=entry.results,
                active_group_ids=active_group_ids,
                terminal=terminal,
                objective_scorer_identifier=objective_scorer_identifier,
                technique_details_by_group=technique_details_by_group,
                scorer_metrics=scorer_metrics,
            )
            entry.summary_state = summary_state

        return ScenarioProgressSnapshot(
            deltas=tuple(entry.deltas),
            results=tuple(entry.results),
            summary=entry.summary,
            plan=summary_plan,
            has_more=entry.has_more,
        )

    async def _hydrate_new_deltas_async(
        self,
        *,
        scenario_result_id: str,
        entry: _ProgressCacheEntry,
        terminal: bool = False,
        max_deltas: int | None = None,
    ) -> bool:
        """
        Hydrate persisted deltas while preserving their timestamp/ID keyset order.

        Returns:
            bool: Whether any delta was appended or replaced, so the summary rebuilds.
        """
        if max_deltas is not None and len(entry.deltas) >= max_deltas:
            return False
        changed = False
        while True:
            fetch_limit = (
                min(self._STORAGE_PAGE_SIZE, max_deltas - len(entry.deltas))
                if max_deltas is not None
                else self._STORAGE_PAGE_SIZE
            )
            page, has_more = await self._memory.get_scenario_attack_result_deltas_async(
                scenario_result_id=scenario_result_id, cursor=entry.cursor, limit=fetch_limit
            )
            # The keyset is ordered by (timestamp, id), so an edited row whose timestamp
            # moved forward is emitted again after the cursor. Such a re-emission is an
            # update of an attempt already cached, never a second attempt (#3183).
            positions = {delta.attack_result_id: index for index, delta in enumerate(entry.deltas)}
            replaced_from: int | None = None
            for delta in page:
                position = positions.get(delta.attack_result_id)
                if position is None:
                    positions[delta.attack_result_id] = len(entry.deltas)
                    entry.deltas.append(delta)
                    changed = True
                else:
                    entry.deltas[position] = delta
                    changed = True
                    replaced_from = position if replaced_from is None else min(replaced_from, position)
            if replaced_from is not None:
                # Timestamp bumps move attempts forward; paging and latest-attempt
                # selection need the affected suffix in keyset order.
                entry.deltas[replaced_from:] = sorted(
                    entry.deltas[replaced_from:], key=lambda delta: (delta.timestamp, delta.attack_result_id)
                )
                del entry.results[replaced_from:]
            if page:
                last = page[-1]
                entry.cursor = AttackResultKeysetCursor(
                    timestamp=last.timestamp,
                    attack_result_id=last.attack_result_id,
                )
            if max_deltas is not None and len(entry.deltas) >= max_deltas:
                entry.has_more = has_more
                return changed
            if not has_more:
                entry.has_more = False
                return changed
            if not page:
                raise RuntimeError("Scenario progress storage returned an empty page with has_more=True.")

    @staticmethod
    def resolve_result_unit_identity(
        *,
        atomic_attack_name: str,
        attack_result: AttackResult,
        plan_lookup: ScenarioPlanLookup,
    ) -> ResultUnitIdentity:
        """
        Resolve one attack attempt to its stable planned-unit identity.

        Returns:
            ResultUnitIdentity: The atomic-group and seed-group IDs.
        """
        return resolve_attack_result_attempt(
            atomic_attack_name=atomic_attack_name,
            attack_result=attack_result,
            plan_lookup=plan_lookup,
        ).unit

    @staticmethod
    def calculate_progress_counts(
        *,
        scenario_result: ScenarioResult,
        plan: ScenarioRunPlan | None,
    ) -> ScenarioProgressCounts:
        """
        Calculate planned-unit totals without inflating retries or error attempts.

        Delegates to ``pyrit.analytics.scenario_statistics`` so run details match the SDK and reports.

        Returns:
            ScenarioProgressCounts: The calculated progress counts.
        """
        return compute_scenario_statistics(scenario_result, plan=plan, use_saved_plan=False).overall

    @staticmethod
    def total_retry_pressure(*, attempts_per_unit: Iterable[int], persisted_retries: Iterable[int]) -> int:
        """
        Combine per-attempt retries with re-attempts of the same execution unit.

        Returns:
            int: Total retry pressure.
        """
        return retry_pressure(attempts_per_unit=attempts_per_unit, persisted_retries=persisted_retries)

    @staticmethod
    def _build_technique_details_by_group(
        *,
        deltas: Sequence[ScenarioAttackResultDelta],
        results: Sequence[ScenarioProgressResult],
    ) -> dict[str, ScenarioAttackTechniqueDetails]:
        """
        Build one technique-details projection for each enriched atomic group.

        Returns:
            dict[str, ScenarioAttackTechniqueDetails]: Details keyed by atomic group ID.
        """
        details_by_group: dict[str, ScenarioAttackTechniqueDetails] = {}
        for delta, result in zip(deltas, results, strict=True):
            atomic_identifier = delta.atomic_attack_identifier
            if (
                result.atomic_group_id in details_by_group
                or atomic_identifier is None
                or not atomic_identifier.seed_identifiers
                or atomic_identifier.attack_technique is None
            ):
                continue
            details_by_group[result.atomic_group_id] = ScenarioProgressReadModel._build_attack_technique_details(
                technique_identifier=atomic_identifier.attack_technique
            )
        return details_by_group

    @staticmethod
    def _build_progress_summary(
        *,
        plan: ScenarioRunPlan,
        plan_complete: bool,
        results: Sequence[ScenarioProgressResult],
        active_group_ids: Sequence[str],
        terminal: bool,
        objective_scorer_identifier: ComponentIdentifier | None,
        technique_details_by_group: dict[str, ScenarioAttackTechniqueDetails],
        scorer_metrics: ScenarioObjectiveScorerMetrics | None = None,
    ) -> ScenarioProgressSummary:
        """
        Build canonical progress rollups from a plan and persisted attempts.

        Build a lookup of each seed's planned work to avoid searching all groups
        and results again for every seed.

        Returns:
            ScenarioProgressSummary: Progress grouped for client display.
        """
        attempts_by_unit: dict[ResultUnitIdentity, list[ScenarioProgressResult]] = {}
        for result in results:
            identity = ResultUnitIdentity(
                atomic_group_id=result.atomic_group_id,
                seed_group_id=result.seed_group_id,
            )
            attempts_by_unit.setdefault(identity, []).append(result)

        def aggregate(
            *,
            units: Sequence[ResultUnitIdentity],
            planned: int | None,
            producer_attempts: Sequence[ScenarioProgressResult] | None = None,
        ) -> ScenarioProgressCounts:
            return count_execution_units(
                units=units,
                attempts_by_unit=attempts_by_unit,
                planned=planned,
                producer_attempts=producer_attempts,
            )

        group_units: dict[str, list[ResultUnitIdentity]] = {
            group.id: [
                ResultUnitIdentity(atomic_group_id=group.id, seed_group_id=seed_group_id)
                for seed_group_id in group.seed_group_ids
            ]
            for group in plan.atomic_groups
        }
        units_by_seed: dict[str, list[ResultUnitIdentity]] = {}
        for units in group_units.values():
            for unit in units:
                units_by_seed.setdefault(unit.seed_group_id, []).append(unit)
        overall_units = (
            [unit for units in group_units.values() for unit in units] if plan_complete else list(attempts_by_unit)
        )
        overall = aggregate(
            units=overall_units,
            planned=len(overall_units) if plan_complete else None,
            producer_attempts=results,
        )
        planned_units = set(overall_units)
        unattributed_attempts = sum(
            len(attempts) for unit, attempts in attempts_by_unit.items() if unit not in planned_units
        )
        if unattributed_attempts:
            logger.warning(
                "%d persisted attempt(s) matched no planned execution unit and are excluded from "
                "logical-unit progress rollups, but retained in overall producer counts.",
                unattributed_attempts,
            )
        latest_by_unit = {
            unit: completions[-1]
            for unit in overall_units
            if (completions := [result for result in attempts_by_unit.get(unit, ()) if result.attempt_index is None])
        }
        objective_scorer = ScenarioProgressReadModel._build_objective_scorer(
            scorer_identifier=objective_scorer_identifier,
            results=list(latest_by_unit.values()),
            metrics=scorer_metrics,
        )

        results_by_atomic_group_id: dict[str, list[ScenarioProgressResult]] = {}
        for result in results:
            results_by_atomic_group_id.setdefault(result.atomic_group_id, []).append(result)

        active_ids = set(active_group_ids)
        atomic_groups: list[ScenarioAtomicGroupProgress] = []
        for group in plan.atomic_groups:
            units = group_units[group.id]
            counts = aggregate(
                units=units,
                planned=len(units) if plan_complete else None,
                producer_attempts=results_by_atomic_group_id.get(group.id, ()),
            )
            if not terminal and group.id in active_ids:
                group_status: Literal["RUNNING", "PENDING", "INCOMPLETE", "COMPLETED"] = "RUNNING"
            elif counts.planned is not None and counts.planned > 0 and counts.completed >= counts.planned:
                group_status = "COMPLETED"
            elif terminal:
                group_status = "INCOMPLETE"
            else:
                group_status = "PENDING"
            atomic_groups.append(
                ScenarioAtomicGroupProgress(
                    id=group.id,
                    atomic_attack_name=group.atomic_attack_name,
                    display_group=group.display_group,
                    status=group_status,
                    technique_details=technique_details_by_group.get(group.id),
                    kind=group.kind or ScenarioRunPlanGroupKind.UNKNOWN,
                    **counts.model_dump(),
                )
            )
        status_order = {"RUNNING": 0, "PENDING": 1, "INCOMPLETE": 2, "COMPLETED": 3}
        atomic_groups.sort(
            key=lambda group: (
                status_order[group.status],
                group.display_group,
                group.atomic_attack_name,
            )
        )

        groups_by_technique: dict[str, list[ScenarioRunPlanAtomicGroup]] = {}
        groups_by_display: dict[str, list[ScenarioRunPlanAtomicGroup]] = {}
        for group in plan.atomic_groups:
            groups_by_technique.setdefault(group.technique_label, []).append(group)
            groups_by_display.setdefault(group.display_group, []).append(group)
        display_groups: list[ScenarioDisplayGroupProgress] = []
        for display_group, groups in groups_by_display.items():
            units = [unit for group in groups for unit in group_units[group.id]]
            counts = aggregate(
                units=units,
                planned=len(units) if plan_complete else None,
                producer_attempts=[r for group in groups for r in results_by_atomic_group_id.get(group.id, ())],
            )
            display_groups.append(
                ScenarioDisplayGroupProgress(
                    id=display_group,
                    display_group=display_group,
                    atomic_attack_names=list(dict.fromkeys(group.atomic_attack_name for group in groups)),
                    atomic_group_ids=[group.id for group in groups],
                    **counts.model_dump(),
                )
            )
        display_groups.sort(key=lambda group: group.display_group)

        techniques: list[ScenarioTechniqueProgress] = []
        for technique_name, groups in groups_by_technique.items():
            units = [unit for group in groups for unit in group_units[group.id]]
            counts = aggregate(
                units=units,
                planned=len(units) if plan_complete else None,
                producer_attempts=[r for group in groups for r in results_by_atomic_group_id.get(group.id, ())],
            )
            descriptions = list(dict.fromkeys(group.description for group in groups if group.description))
            tags = sorted({tag for group in groups for tag in group.tags})
            techniques.append(
                ScenarioTechniqueProgress(
                    id=technique_name,
                    display_group=technique_name,
                    atomic_attack_names=list(dict.fromkeys(group.atomic_attack_name for group in groups)),
                    atomic_group_ids=[group.id for group in groups],
                    description=descriptions[0] if descriptions else None,
                    tags=tags,
                    **counts.model_dump(),
                )
            )
        techniques.sort(key=lambda technique: technique.display_group)

        seed_by_id = {seed.id: seed for seed in plan.seed_groups}
        seed_groups: list[ScenarioSeedGroupProgress] = []
        for seed_id, seed in seed_by_id.items():
            units = units_by_seed.get(seed_id, [])
            latest = [latest_by_unit[unit] for unit in units if unit in latest_by_unit]
            counts = aggregate(
                units=units,
                planned=len(units) if plan_complete else None,
            )
            trial_outcomes = (
                combine_outcome_statistics(
                    result.trial_outcomes
                    if result.trial_outcomes is not None
                    else compute_outcome_statistics({result.outcome: 1})
                    for result in latest
                )
                if any(result.trial_outcomes is not None for result in latest)
                else None
            )
            seed_groups.append(
                ScenarioSeedGroupProgress(
                    id=seed_id,
                    objective=seed.objective,
                    trial_outcomes=trial_outcomes,
                    trial_success_rate=(
                        compute_trial_success_rate(trial_outcomes) if trial_outcomes is not None else None
                    ),
                    **counts.model_dump(),
                )
            )
        seed_groups.sort(key=lambda seed: seed.objective or seed.id)

        return ScenarioProgressSummary(
            overall=overall,
            objective_scorer=objective_scorer,
            display_groups=display_groups,
            techniques=techniques,
            seed_groups=seed_groups,
            atomic_groups=atomic_groups,
            unattributed_attempts=unattributed_attempts,
        )

    @staticmethod
    def _load_objective_metrics(*, eval_hash: str) -> ScenarioObjectiveScorerMetrics | None:
        """
        Check for file changes off-loop before reusing a scorer's saved metrics.

        Skips caching on read failures so transient I/O errors retry on the next poll
        instead of caching as "no metrics" until the file changes.

        Returns:
            ScenarioObjectiveScorerMetrics | None: Display metrics, or None if no entry exists.
        """
        file_path = SCORER_EVALS_PATH / "objective" / "objective_achieved_metrics.jsonl"
        try:
            file_stat = file_path.stat()
        except FileNotFoundError:
            file_version = None
        else:
            # A same-length rewrite within one timestamp tick keeps this metadata, so it only proves
            # the file is unchanged once the tick has passed. Until then, read without caching.
            if time.time_ns() - file_stat.st_mtime_ns < ScenarioProgressReadModel._RECENT_FILE_WINDOW_NS:
                return ScenarioProgressReadModel._read_objective_metrics(eval_hash=eval_hash, file_path=file_path)
            # Check file metadata so unchanged metrics can be reused without rereading the file.
            file_version = (file_stat.st_mtime_ns, file_stat.st_ctime_ns, file_stat.st_size, file_stat.st_ino)

        result = ScenarioProgressReadModel._load_unchanged_objective_metrics(
            eval_hash=eval_hash, file_path=file_path, _file_version=file_version
        )

        # If file exists but we got None, a read error likely occurred (not a missing entry).
        # Skip caching so the next poll can retry instead of staying stuck on None.
        if result is None and file_path.exists():
            return None

        return result

    @staticmethod
    @lru_cache(maxsize=_CACHE_MAX_RUNS)
    def _load_unchanged_objective_metrics(
        *, eval_hash: str, file_path: Path, _file_version: tuple[int, int, int, int] | None
    ) -> ScenarioObjectiveScorerMetrics | None:
        """
        Reuse metrics for the same scorer and file version, including absent entries.

        The file version is part of the cache key, so edits trigger a fresh lookup.
        Cache key includes file_path and _file_version; changes to either bypass the cache.

        Returns:
            ScenarioObjectiveScorerMetrics | None: Display metrics, or None if no entry exists or read fails.
        """
        return ScenarioProgressReadModel._read_objective_metrics(eval_hash=eval_hash, file_path=file_path)

    @staticmethod
    def _read_objective_metrics(*, eval_hash: str, file_path: Path) -> ScenarioObjectiveScorerMetrics | None:
        """
        Read a scorer's saved metrics from the metrics file without caching.

        Returns:
            ScenarioObjectiveScorerMetrics | None: Display metrics, or None if no entry exists or read fails.
        """
        official_metrics = find_objective_metrics_by_eval_hash(eval_hash=eval_hash, file_path=file_path)
        if official_metrics is None:
            return None
        return ScenarioObjectiveScorerMetrics(
            accuracy=official_metrics.accuracy,
            accuracy_standard_error=official_metrics.accuracy_standard_error,
            f1_score=official_metrics.f1_score,
            precision=official_metrics.precision,
            recall=official_metrics.recall,
            average_score_time_seconds=official_metrics.average_score_time_seconds,
            num_responses=official_metrics.num_responses,
            num_input_responses=official_metrics.num_input_responses,
        )

    @staticmethod
    def _build_objective_scorer(
        *,
        scorer_identifier: ComponentIdentifier | None,
        results: Sequence[ScenarioProgressResult],
        metrics: ScenarioObjectiveScorerMetrics | None = None,
    ) -> ScenarioObjectiveScorer | None:
        """
        Build the objective scorer identity and its official evaluation metrics.

        Returns:
            ScenarioObjectiveScorer | None: Scorer information, or None when no scorer is known.
        """
        if scorer_identifier is None:
            scorer_names = {result.score.scorer_name for result in results if result.score is not None}
            if len(scorer_names) != 1:
                return None
            return ScenarioObjectiveScorer(component_name=next(iter(scorer_names)))

        identity = ScenarioProgressReadModel._build_scorer_identity(scorer_identifier=scorer_identifier)
        return ScenarioObjectiveScorer(**identity.model_dump(), metrics=metrics)

    @staticmethod
    def _build_scorer_identity(*, scorer_identifier: ComponentIdentifier) -> ScenarioScorerIdentity:
        """
        Project the complete scorer identity used to distinguish configurations.

        Returns:
            ScenarioScorerIdentity: Scorer parameters and nested component identities.
        """
        projected = project_behavioral_identity(
            scorer_identifier,
            identifier_type=ScorerIdentifier,
        )
        identity = ScenarioProgressReadModel._build_component_identity(component_identifier=projected)
        return ScenarioScorerIdentity(
            component_name=identity.component_name,
            parameters=identity.parameters,
            children=identity.children,
        )

    @staticmethod
    def _build_component_identity(*, component_identifier: ComponentIdentifier) -> ScenarioComponentIdentity:
        """
        Project a component identifier without duplicating component-specific schemas.

        Returns:
            ScenarioComponentIdentity: Behavioral parameters and recursive child identities.
        """
        children: dict[str, list[ScenarioComponentIdentity]] = {}
        for child_name, child_value in component_identifier.children.items():
            child_identifiers = child_value if isinstance(child_value, list) else [child_value]
            children[child_name] = [
                ScenarioProgressReadModel._build_component_identity(component_identifier=child)
                for child in child_identifiers
            ]
        return ScenarioComponentIdentity(
            component_name=component_identifier.class_name,
            parameters=dict(component_identifier.params),
            children=children,
        )

    @staticmethod
    def _build_attack_technique_details(
        *,
        technique_identifier: ComponentIdentifier,
    ) -> ScenarioAttackTechniqueDetails:
        """
        Build REST details for an attack technique.

        Returns:
            ScenarioAttackTechniqueDetails: The projected technique details.
        """
        projected = project_behavioral_identity(
            technique_identifier,
            identifier_type=AttackTechniqueIdentifier,
        )
        details = ScenarioProgressReadModel._build_attack_technique_component_details(component_identifier=projected)
        return ScenarioAttackTechniqueDetails(
            component_name=details.component_name,
            parameters=details.parameters,
            children=details.children,
        )

    @staticmethod
    def _build_attack_technique_component_details(
        *,
        component_identifier: ComponentIdentifier,
    ) -> ScenarioComponentIdentity:
        """
        Map an already-projected technique component to its REST shape.

        Returns:
            ScenarioComponentIdentity: The mapped component details.
        """
        children: dict[str, list[ScenarioComponentIdentity]] = {}
        for child_name, child_value in component_identifier.children.items():
            child_identifiers = child_value if isinstance(child_value, list) else [child_value]
            if child_name == _TECHNIQUE_SEEDS_CHILD:
                children[child_name] = [
                    ScenarioProgressReadModel._build_technique_seed_details(seed_identifier=child)
                    for child in child_identifiers
                ]
            else:
                children[child_name] = [
                    ScenarioProgressReadModel._build_attack_technique_component_details(component_identifier=child)
                    for child in child_identifiers
                ]

        return ScenarioComponentIdentity(
            component_name=component_identifier.class_name,
            parameters=dict(component_identifier.params),
            children=children,
        )

    @staticmethod
    def _build_technique_seed_details(*, seed_identifier: ComponentIdentifier) -> ScenarioComponentIdentity:
        """
        Keep only seed content needed by the REST attack details.

        Returns:
            ScenarioComponentIdentity: The simplified seed details.
        """
        parameters = {
            name: seed_identifier.params[name]
            for name in _TECHNIQUE_SEED_DISPLAY_PARAMS
            if seed_identifier.params.get(name) is not None
        }
        return ScenarioComponentIdentity(
            component_name=seed_identifier.class_name,
            parameters=parameters,
        )

    @staticmethod
    def _map_progress_delta(
        *,
        delta: ScenarioAttackResultDelta,
        plan_lookup: ScenarioPlanLookup,
    ) -> ScenarioProgressResult:
        """
        Map a lightweight memory row to its REST progress representation.

        Returns:
            ScenarioProgressResult: The mapped progress delta.
        """
        atomic_attack_name = str(delta.attribution_data.get("parent_collection") or "")
        eval_hash = delta.attribution_data.get("parent_eval_hash")
        attributed_seed_group_id = delta.attribution_data.get("seed_group_id")
        unit = resolve_execution_unit(
            atomic_attack_name=atomic_attack_name,
            technique_eval_hash=str(eval_hash) if eval_hash is not None else None,
            attributed_seed_group_id=str(attributed_seed_group_id) if attributed_seed_group_id else None,
            atomic_attack_identifier=delta.atomic_attack_identifier,
            objective=delta.objective,
            objective_sha256=delta.objective_sha256,
            plan_lookup=plan_lookup,
        )
        atomic_group_id = unit.atomic_group_id
        seed_group_id = unit.seed_group_id
        result_metadata = AttackResultMetadata.from_metadata(metadata=delta.attribution_data)
        trial_outcomes = ScenarioProgressReadModel._read_trial_outcomes(attack_metadata=delta.attack_metadata)
        return ScenarioProgressResult(
            attack_result_id=delta.attack_result_id,
            conversation_id=delta.conversation_id,
            atomic_group_id=atomic_group_id,
            atomic_attack_name=atomic_attack_name,
            seed_group_id=seed_group_id,
            outcome=delta.outcome,
            execution_time_ms=delta.execution_time_ms,
            timestamp=delta.timestamp,
            total_retries=delta.total_retries,
            retries=delta.retry_events,
            error_type=delta.error_type,
            error_message=delta.error_message,
            score=delta.score,
            seed_identifiers=[
                ScenarioProgressReadModel._build_component_identity(component_identifier=seed)
                for seed in delta.atomic_attack_identifier.seed_identifiers
            ]
            if delta.atomic_attack_identifier is not None
            else [],
            result_role=result_metadata.result_role,
            child_attack_result_ids=ScenarioProgressReadModel._read_child_attack_result_ids(
                attack_metadata=delta.attack_metadata
            ),
            related_conversation_ids=ScenarioProgressReadModel._read_related_conversation_ids(delta=delta),
            attempt_index=result_metadata.attempt_index,
            trial_outcomes=trial_outcomes,
            trial_success_rate=compute_trial_success_rate(trial_outcomes) if trial_outcomes is not None else None,
        )

    @staticmethod
    def _read_trial_outcomes(*, attack_metadata: dict[str, Any]) -> OutcomeStatistics | None:
        """
        Project persisted independent trials without loading their child rows.

        Returns:
            OutcomeStatistics | None: Recorded trial outcomes, or None for ordinary attacks.

        Raises:
            ValueError: If independent-trial metadata is malformed or incomplete.
        """
        summary = IndependentTrialSummary.from_metadata(metadata=attack_metadata)
        return compute_independent_trial_statistics(summary) if summary is not None else None

    @staticmethod
    def _read_related_conversation_ids(*, delta: ScenarioAttackResultDelta) -> list[str]:
        """
        Read related conversation IDs from typed delta or validate legacy metadata fallback.

        Returns:
            list[str]: Validated list of string conversation IDs.
        """
        raw_ids: Any = delta.related_conversation_ids
        if isinstance(raw_ids, (list, tuple, set)):
            valid: list[str] = [str(cid) for cid in raw_ids if isinstance(cid, str) and cid]
            if valid:
                return valid
        fallback: Any = delta.attack_metadata.get("related_conversation_ids")
        if isinstance(fallback, (list, tuple, set)):
            return [str(cid) for cid in fallback if isinstance(cid, str) and cid]
        return []

    @staticmethod
    def _read_child_attack_result_ids(*, attack_metadata: dict[str, Any]) -> list[str]:
        """
        Read the ordered child result IDs that ``SequentialAttack`` stores in its metadata.

        Returns:
            list[str]: The child IDs in stored order, or an empty list when none are recorded.
        """
        child_ids = attack_metadata.get("child_attack_result_ids")
        if not isinstance(child_ids, list):
            return []
        identifiers: list[str] = []
        for index, child_id in enumerate(child_ids):
            if not isinstance(child_id, str):
                identifiers.append(f"<invalid child reference at position {index}>")
                continue
            try:
                identifiers.append(str(uuid.UUID(child_id.lower())))
            except ValueError:
                identifiers.append(child_id)
        return identifiers

    @staticmethod
    def _synthesize_legacy_plan(*, deltas: list[ScenarioAttackResultDelta]) -> ScenarioRunPlan:
        """
        Synthesize only known completed legacy units without claiming pending totals.

        Returns:
            ScenarioRunPlan: An incomplete plan containing only known units.
        """
        seeds: dict[str, ScenarioRunPlanSeedGroup] = {}
        groups: dict[str, ScenarioRunPlanAtomicGroup] = {}
        seen_seed_ids_by_group: dict[str, set[str]] = {}
        empty_plan_lookup = ScenarioPlanLookup.from_plan(plan=None)
        for delta in deltas:
            mapped = ScenarioProgressReadModel._map_progress_delta(
                delta=delta,
                plan_lookup=empty_plan_lookup,
            )
            seeds.setdefault(
                mapped.seed_group_id,
                ScenarioRunPlanSeedGroup(
                    id=mapped.seed_group_id,
                    objective_sha256=delta.objective_sha256 or to_sha256(delta.objective),
                    objective=delta.objective,
                ),
            )
            group = groups.setdefault(
                mapped.atomic_group_id,
                ScenarioRunPlanAtomicGroup(
                    id=mapped.atomic_group_id,
                    atomic_attack_name=mapped.atomic_attack_name,
                    display_group=mapped.atomic_attack_name,
                    technique_eval_hash=str(delta.attribution_data.get("parent_eval_hash") or ""),
                    seed_group_ids=[],
                ),
            )
            seen_seed_ids = seen_seed_ids_by_group.setdefault(mapped.atomic_group_id, set())
            if mapped.seed_group_id not in seen_seed_ids:
                seen_seed_ids.add(mapped.seed_group_id)
                group.seed_group_ids.append(mapped.seed_group_id)
        return ScenarioRunPlan(atomic_groups=list(groups.values()), seed_groups=list(seeds.values()))

    @staticmethod
    def build_scenario_hierarchy(
        *,
        scenario_result_id: str,
        scenario_name: str,
        scenario_version: int,
        status: ScenarioRunState,
        snapshot: ScenarioProgressSnapshot,
        max_nodes: int = _MAX_HIERARCHY_NODES,
        overall_counts: ScenarioProgressCounts | None = None,
        exact_total_errors: int | None = None,
        exact_total_retries: int | None = None,
        exact_retrying_attacks_count: int | None = None,
        exact_group_counts: Mapping[str, ScenarioProgressCounts] | None = None,
        root_result_ids: Sequence[str] | None = None,
    ) -> ScenarioHierarchyProjection:
        """
        Assemble the scenario result hierarchy projection with cycle, depth, and node budget guards.

        Args:
            scenario_result_id: Persisted scenario run ID.
            scenario_name: Scenario name.
            scenario_version: Scenario version.
            status: Terminal or running state of the scenario.
            snapshot: Hydrated progress snapshot containing deltas, mapped results, and summary.
            max_nodes: Maximum nodes to assemble in the hierarchy tree.
            overall_counts: Optional exact run-wide progress counts overriding truncated snapshot totals.
            exact_total_errors: Optional exact run-wide error count from database aggregates.
            exact_total_retries: Optional exact run-wide retry count from database aggregates.
            exact_retrying_attacks_count: Optional exact run-wide count of retrying attacks from aggregates.
            exact_group_counts: Optional mapping of atomic group ID to exact counts from aggregates.
            root_result_ids: Optional authoritative, run-scoped root page returned by storage.

        Returns:
            ScenarioHierarchyProjection: Bounded hierarchy projection with diagnostics.
        """
        deltas_by_id: dict[str, ScenarioAttackResultDelta] = {d.attack_result_id: d for d in snapshot.deltas}
        results_by_id: dict[str, ScenarioProgressResult] = {r.attack_result_id: r for r in snapshot.results}

        referenced_child_ids: set[str] = set()
        for result in results_by_id.values():
            for child_id in result.child_attack_result_ids:
                referenced_child_ids.add(child_id)

        root_results = [r for r in results_by_id.values() if r.attack_result_id not in referenced_child_ids]
        root_results.sort(key=lambda r: (r.timestamp, r.attack_result_id))
        if root_result_ids is not None:
            root_results = [results_by_id[identifier] for identifier in root_result_ids if identifier in results_by_id]
        reserved_root_ids = {result.attack_result_id for result in root_results}

        visited_ids: set[str] = set()
        total_nodes_count = 0
        hierarchy_truncated = bool(snapshot.has_more)

        def _build_node(
            *,
            attack_result_id: str,
            parent_id: str | None,
            child_index: int | None,
            active_path: set[str],
            depth: int,
        ) -> ScenarioHierarchyNode | None:
            nonlocal total_nodes_count, hierarchy_truncated
            delta = deltas_by_id.get(attack_result_id)
            result = results_by_id.get(attack_result_id)
            if delta is None or result is None:
                return None

            if total_nodes_count >= max_nodes:
                hierarchy_truncated = True
                return None

            total_nodes_count += 1
            visited_ids.add(attack_result_id)

            node = ScenarioProgressReadModel._map_hierarchy_node(
                delta=delta, result=result, parent_id=parent_id, child_index=child_index
            )
            current_active_path = active_path | {attack_result_id}
            children: list[ScenarioHierarchyNode] = []
            unresolved_children: list[str] = []
            seen_child_ids: set[str] = set()
            node.children_truncated = node.child_references_truncated
            if node.child_references_truncated:
                hierarchy_truncated = True

            for idx, c_id in enumerate(node.child_attack_result_ids):
                if c_id in current_active_path or c_id in seen_child_ids or c_id not in deltas_by_id:
                    unresolved_children.append(c_id)
                    if c_id not in deltas_by_id and snapshot.has_more:
                        node.children_truncated = True
                elif depth >= _MAX_HIERARCHY_DEPTH or total_nodes_count >= max_nodes - len(reserved_root_ids):
                    node.children_truncated = True
                    hierarchy_truncated = True
                    unresolved_children.append(c_id)
                else:
                    seen_child_ids.add(c_id)
                    child_node = _build_node(
                        attack_result_id=c_id,
                        parent_id=attack_result_id,
                        child_index=idx,
                        active_path=current_active_path,
                        depth=depth + 1,
                    )
                    if child_node is not None:
                        children.append(child_node)
                    else:
                        unresolved_children.append(c_id)

            node.children = children
            node.unresolved_child_attack_result_ids = unresolved_children[:_MAX_CHILD_REFERENCES]
            node.unresolved_child_references_truncated = (
                len(unresolved_children) > _MAX_CHILD_REFERENCES or node.child_references_truncated
            )
            return node

        roots_by_group: dict[str, list[ScenarioHierarchyNode]] = {}
        for root_result in root_results:
            reserved_root_ids.discard(root_result.attack_result_id)
            if total_nodes_count >= max_nodes:
                hierarchy_truncated = True
                break
            root_node = _build_node(
                attack_result_id=root_result.attack_result_id,
                parent_id=None,
                child_index=None,
                active_path=set(),
                depth=0,
            )
            if root_node is not None:
                roots_by_group.setdefault(root_node.atomic_group_id, []).append(root_node)

        # Handle unreached/disconnected components (including detached cycles) in a single linear pass
        if root_result_ids is None and total_nodes_count < max_nodes:
            unreached = [r for r in results_by_id.values() if r.attack_result_id not in visited_ids]
            unreached.sort(
                key=lambda r: (
                    r.timestamp,
                    r.attack_result_id,
                )
            )
            for next_root in unreached:
                if total_nodes_count >= max_nodes:
                    hierarchy_truncated = True
                    break
                if next_root.attack_result_id in visited_ids:
                    continue
                root_node = _build_node(
                    attack_result_id=next_root.attack_result_id,
                    parent_id=None,
                    child_index=None,
                    active_path=set(),
                    depth=0,
                )
                if root_node is not None:
                    roots_by_group.setdefault(root_node.atomic_group_id, []).append(root_node)
                else:
                    visited_ids.add(next_root.attack_result_id)

        if not hierarchy_truncated and any(r.attack_result_id not in visited_ids for r in results_by_id.values()):
            hierarchy_truncated = True

        for g_roots in roots_by_group.values():
            g_roots.sort(key=lambda n: n.timestamp)

        groups: list[ScenarioHierarchyGroup] = []
        seen_group_ids: set[str] = set()

        for ag in snapshot.summary.atomic_groups:
            seen_group_ids.add(ag.id)
            group_roots = roots_by_group.get(ag.id, [])
            if exact_group_counts and ag.id in exact_group_counts:
                exact_g = exact_group_counts[ag.id]
                counts = ScenarioProgressCounts(
                    completed=exact_g.completed,
                    planned=ag.planned,
                    succeeded=exact_g.succeeded,
                    success_percentage=exact_g.success_percentage,
                    errors=exact_g.errors,
                    retries=exact_g.retries,
                    producer_counts=exact_g.producer_counts,
                    outcomes=exact_g.outcomes,
                )
            else:
                counts = ScenarioProgressCounts(
                    completed=ag.completed,
                    planned=ag.planned,
                    succeeded=ag.succeeded,
                    success_percentage=ag.success_percentage,
                    errors=ag.errors,
                    retries=ag.retries,
                    producer_counts=ag.producer_counts,
                    outcomes=ag.outcomes,
                )
            groups.append(
                ScenarioHierarchyGroup(
                    atomic_group_id=ag.id,
                    atomic_attack_name=ag.atomic_attack_name,
                    display_group=ag.display_group,
                    technique=ag.technique_details,
                    roots=group_roots,
                    counts=counts,
                )
            )

        for gid, group_roots in roots_by_group.items():
            if gid not in seen_group_ids:
                first_root = group_roots[0]
                group_results = [r for r in snapshot.results if r.atomic_group_id == gid]
                attempts_by_unit: dict[ResultUnitIdentity, list[ScenarioProgressResult]] = {}
                for r in group_results:
                    unit = ResultUnitIdentity(atomic_group_id=r.atomic_group_id, seed_group_id=r.seed_group_id)
                    attempts_by_unit.setdefault(unit, []).append(r)

                if exact_group_counts and gid in exact_group_counts:
                    counts = exact_group_counts[gid]
                else:
                    counts = count_execution_units(
                        units=list(attempts_by_unit.keys()),
                        attempts_by_unit=attempts_by_unit,
                        planned=None,
                        producer_attempts=group_results,
                    )
                groups.append(
                    ScenarioHierarchyGroup(
                        atomic_group_id=gid,
                        atomic_attack_name=first_root.atomic_attack_name,
                        display_group=first_root.atomic_attack_name,
                        technique=None,
                        roots=group_roots,
                        counts=counts,
                    )
                )

        all_failed_attacks: list[AttackErrorSummary] = []
        all_attack_retries: list[AttackRetrySummary] = []

        for delta, result in zip(snapshot.deltas, snapshot.results, strict=True):
            if result.outcome == AttackOutcome.ERROR:
                all_failed_attacks.append(
                    AttackErrorSummary(
                        atomic_attack_name=result.atomic_attack_name,
                        objective=delta.objective,
                        error_type=result.error_type,
                        error_message=result.error_message,
                        total_retries=result.total_retries,
                    )
                )
            if result.retries or (result.total_retries and result.total_retries > 0):
                retries_list = list(result.retries) if result.retries else []
                retries_truncated = False
                if len(retries_list) > _MAX_RETRIES_PER_NODE:
                    retries_list = retries_list[:_MAX_RETRIES_PER_NODE]
                    retries_truncated = True
                all_attack_retries.append(
                    AttackRetrySummary(
                        attack_result_id=result.attack_result_id,
                        atomic_attack_name=result.atomic_attack_name,
                        total_retries=result.total_retries,
                        retries=retries_list,
                        retries_truncated=retries_truncated,
                    )
                )

        failed_attacks_count = (
            max(len(all_failed_attacks), exact_total_errors)
            if exact_total_errors is not None
            else len(all_failed_attacks)
        )
        failed_attacks_truncated = bool(
            (snapshot.has_more and failed_attacks_count > len(all_failed_attacks))
            or failed_attacks_count > _MAX_DIAGNOSTIC_ITEMS
        )
        failed_attacks = all_failed_attacks[:_MAX_DIAGNOSTIC_ITEMS]

        if exact_total_retries is not None:
            diagnostic_retries = exact_total_retries
        else:
            raw_attempts_by_unit: dict[tuple[str, str], list[ScenarioProgressResult]] = {}
            for r in snapshot.results:
                raw_attempts_by_unit.setdefault((r.atomic_group_id, r.seed_group_id), []).append(r)
            diagnostic_retries = max(
                snapshot.summary.overall.retries,
                ScenarioProgressReadModel.total_retry_pressure(
                    attempts_per_unit=(
                        retry_attempt_count(attempts=attempts) for attempts in raw_attempts_by_unit.values()
                    ),
                    persisted_retries=(r.total_retries for r in snapshot.results),
                ),
            )

        total_persisted_retries = sum(r.total_retries for r in snapshot.results)
        attack_retries_count = (
            max(len(all_attack_retries), exact_retrying_attacks_count)
            if exact_retrying_attacks_count is not None
            else len(all_attack_retries)
        )
        attack_retries_truncated = bool(
            (
                snapshot.has_more
                and (diagnostic_retries > total_persisted_retries or attack_retries_count > len(all_attack_retries))
            )
            or attack_retries_count > _MAX_DIAGNOSTIC_ITEMS
        )
        attack_retries = all_attack_retries[:_MAX_DIAGNOSTIC_ITEMS]

        diagnostics = ScenarioHierarchyDiagnostics(
            failed_attacks=failed_attacks,
            failed_attacks_count=failed_attacks_count,
            failed_attacks_truncated=failed_attacks_truncated,
            attack_retries=attack_retries,
            attack_retries_count=attack_retries_count,
            attack_retries_truncated=attack_retries_truncated,
            total_retries=diagnostic_retries,
        )

        effective_overall_counts = overall_counts if overall_counts is not None else snapshot.summary.overall

        return ScenarioHierarchyProjection(
            scenario_result_id=scenario_result_id,
            scenario_name=scenario_name,
            scenario_version=scenario_version,
            status=status,
            groups=groups,
            overall_counts=effective_overall_counts,
            diagnostics=diagnostics,
            truncated=hierarchy_truncated,
        )

    @staticmethod
    def build_hierarchy_node(
        *,
        delta: ScenarioAttackResultDelta,
        result: ScenarioProgressResult,
        children_deltas: Sequence[ScenarioAttackResultDelta] = (),
        children_results: Sequence[ScenarioProgressResult] = (),
        conversations: Sequence[ConversationSummary] = (),
        conversations_count: int | None = None,
        conversations_truncated: bool = False,
        children_truncated: bool = False,
        max_child_references: int = _MAX_CHILD_REFERENCES,
        child_offset: int = 0,
        child_limit: int | None = None,
        next_children_cursor: str | None = None,
    ) -> ScenarioHierarchyNode:
        """
        Assemble a single hierarchy node with its immediate children and shared conversation metadata.

        Args:
            delta: The attack result delta for the target node.
            result: The mapped progress result for the target node.
            children_deltas: Deltas for immediate children resolved in a single batch.
            children_results: Mapped results for immediate children.
            conversations: Canonical read-only conversation summaries.
            conversations_count: Total conversations count for this node.
            conversations_truncated: Flag indicating if conversations list was truncated.
            children_truncated: Flag indicating if immediate children list was truncated.
            max_child_references: Maximum number of child references to retain before truncating.
            child_offset: Position of the first reference in this page.
            child_limit: Optional ordered-reference page size.
            next_children_cursor: Continuation for the next reference page.

        Returns:
            ScenarioHierarchyNode: The assembled node.
        """
        node = ScenarioProgressReadModel._map_hierarchy_node(
            delta=delta, result=result, max_child_references=max_child_references
        )
        node.conversations = list(conversations)
        node.conversations_count = conversations_count if conversations_count is not None else len(node.conversations)
        node.conversations_truncated = conversations_truncated
        children_deltas_by_id = {d.attack_result_id: d for d in children_deltas}
        children_results_by_id = {r.attack_result_id: r for r in children_results}
        page_child_ids = (
            result.child_attack_result_ids[child_offset : child_offset + child_limit]
            if child_limit is not None
            else result.child_attack_result_ids[child_offset:]
        )
        node.child_attack_result_ids = page_child_ids[:max_child_references]
        node.child_references_truncated = len(result.child_attack_result_ids) > len(node.child_attack_result_ids)
        node.child_offset = child_offset
        node.next_children_cursor = next_children_cursor
        node.children_truncated = children_truncated or len(page_child_ids) > max_child_references
        if node.orchestration is not None:
            node.orchestration.child_attack_result_ids = list(node.child_attack_result_ids)
            node.orchestration.child_references_truncated = node.child_references_truncated
        unresolved_children: list[str] = []
        seen_child_ids = set(result.child_attack_result_ids[:child_offset])
        for idx, c_id in enumerate(node.child_attack_result_ids, start=child_offset):
            if (
                c_id == result.attack_result_id
                or c_id in seen_child_ids
                or c_id not in children_deltas_by_id
                or c_id not in children_results_by_id
            ):
                unresolved_children.append(c_id)
                continue
            seen_child_ids.add(c_id)
            node.children.append(
                ScenarioProgressReadModel._map_hierarchy_node(
                    delta=children_deltas_by_id[c_id],
                    result=children_results_by_id[c_id],
                    parent_id=result.attack_result_id,
                    child_index=idx,
                    max_child_references=max_child_references,
                )
            )
        node.unresolved_child_attack_result_ids = unresolved_children[:max_child_references]
        node.unresolved_child_references_truncated = (
            len(unresolved_children) > max_child_references or len(page_child_ids) > max_child_references
        )
        return node

    @staticmethod
    def _map_hierarchy_node(
        *,
        delta: ScenarioAttackResultDelta,
        result: ScenarioProgressResult,
        parent_id: str | None = None,
        child_index: int | None = None,
        max_child_references: int = _MAX_CHILD_REFERENCES,
    ) -> ScenarioHierarchyNode:
        """
        Map shared result fields once for tree previews and direct node expansion.

        Returns:
            ScenarioHierarchyNode: A bounded node before attaching resolved children or conversations.
        """
        retries = result.retries[:_MAX_RETRIES_PER_NODE]
        retries_truncated = len(result.retries) > _MAX_RETRIES_PER_NODE
        executed_turns = _resolve_executed_turns(delta)
        outcome_reason = (
            delta.outcome_reason
            or delta.attribution_data.get("outcome_reason")
            or delta.attack_metadata.get("outcome_reason")
        )
        child_ids = result.child_attack_result_ids[:max_child_references]
        child_refs_truncated = len(result.child_attack_result_ids) > max_child_references
        orchestration = None
        if result.result_role == AttackResultRole.ORCHESTRATION or result.child_attack_result_ids:
            completion_policy = delta.attack_metadata.get("completion_policy")
            orchestration = ScenarioOrchestrationParentSummary(
                attack_result_id=result.attack_result_id,
                result_role=result.result_role,
                outcome=result.outcome,
                outcome_reason=outcome_reason,
                attempt_index=result.attempt_index,
                execution_time_ms=result.execution_time_ms,
                executed_turns=executed_turns,
                completion_policy=str(completion_policy) if completion_policy is not None else None,
                child_attack_result_ids=child_ids,
                child_references_truncated=child_refs_truncated,
                error_type=result.error_type,
                error_message=result.error_message,
                timestamp=result.timestamp,
                total_retries=result.total_retries,
                retries=retries,
                retries_truncated=retries_truncated,
            )
        has_conversations = bool(
            result.conversation_id
            or result.related_conversation_ids
            or ScenarioProgressReadModel._read_related_conversation_ids(delta=delta)
        )
        return ScenarioHierarchyNode(
            attack_result_id=result.attack_result_id,
            conversation_id=result.conversation_id or "",
            parent_attack_result_id=parent_id,
            child_index=child_index,
            result_role=result.result_role,
            attempt_index=result.attempt_index,
            atomic_attack_name=result.atomic_attack_name,
            atomic_group_id=result.atomic_group_id,
            seed_group_id=result.seed_group_id,
            objective=delta.objective,
            outcome=result.outcome,
            outcome_reason=outcome_reason,
            execution_time_ms=result.execution_time_ms,
            executed_turns=executed_turns,
            timestamp=result.timestamp,
            score=result.score,
            trial_outcomes=result.trial_outcomes,
            error_type=result.error_type,
            error_message=result.error_message,
            total_retries=result.total_retries,
            retries=retries,
            retries_truncated=retries_truncated,
            child_attack_result_ids=child_ids,
            child_references_truncated=child_refs_truncated,
            children_count=len(result.child_attack_result_ids),
            children_truncated=bool(result.child_attack_result_ids),
            conversations_count=None if has_conversations else 0,
            conversations_truncated=has_conversations,
            orchestration=orchestration,
        )
