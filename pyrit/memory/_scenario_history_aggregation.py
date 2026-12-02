# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Private scenario-history counting over attempt summaries read from memory.

Memory reads each run's attempt summaries and compact plan fields once. The statistics come from
``pyrit.analytics.scenario_statistics``; this module adds only history's raw attempt sums.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pyrit.analytics.scenario_statistics import (
    ScenarioPlanLookup,
    ScenarioRunCounts,
    count_scenario_run,
    parse_plan_identity,
    retry_pressure,
)
from pyrit.models import AttackOutcome

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from datetime import datetime

    from pyrit.memory.memory_interface import ScenarioAttemptSeedSummary
    from pyrit.models import ScenarioRunPlanAtomicGroup


@dataclass(frozen=True, slots=True, kw_only=True)
class ScenarioHistoryCounts:
    """Execution-unit counts for one run plus the raw attempt sums scenario history reports."""

    counts: ScenarioRunCounts
    latest_attempt_timestamp: datetime
    raw_total_errors: int
    raw_total_retries: int
    raw_retrying_attacks_count: int


def count_scenario_history(
    *,
    summaries_by_run: Mapping[str, Sequence[ScenarioAttemptSeedSummary]],
    plans_by_run: Mapping[str, tuple[Any, Any]],
) -> dict[str, ScenarioHistoryCounts]:
    """
    Count each run's attempts, resolving them against the run's compact plan fields when usable.

    Args:
        summaries_by_run (Mapping[str, Sequence[ScenarioAttemptSeedSummary]]): Attempts by run ID.
        plans_by_run (Mapping[str, tuple[Any, Any]]): Saved atomic groups and seed objective-hash
            entries by run ID. Runs without usable entries are counted without a plan.

    Returns:
        dict[str, ScenarioHistoryCounts]: Counts by run ID, for runs with attempts.
    """
    history: dict[str, ScenarioHistoryCounts] = {}
    for run_id, summaries in summaries_by_run.items():
        atomic_groups, plan_lookup = _parse_plan(plans_by_run.get(run_id))
        attempts = [summary.to_scenario_attempt(plan_lookup=plan_lookup) for summary in summaries]
        history[run_id] = ScenarioHistoryCounts(
            counts=count_scenario_run(attempts=attempts, atomic_groups=atomic_groups),
            latest_attempt_timestamp=max(summary.timestamp for summary in summaries),
            raw_total_errors=sum(1 for summary in summaries if summary.outcome == AttackOutcome.ERROR),
            raw_total_retries=retry_pressure(
                attempts_per_unit=Counter(attempt.unit for attempt in attempts).values(),
                persisted_retries=(summary.total_retries for summary in summaries),
            ),
            raw_retrying_attacks_count=sum(1 for summary in summaries if summary.has_retries),
        )
    return history


def _parse_plan(
    raw_plan: tuple[Any, Any] | None,
) -> tuple[list[ScenarioRunPlanAtomicGroup] | None, ScenarioPlanLookup]:
    """
    Parse one run's compact plan fields with the same rule the history service applies.

    Returns:
        tuple[list[ScenarioRunPlanAtomicGroup] | None, ScenarioPlanLookup]: The planned groups and
            their lookup, or None and an empty lookup when the fields are missing or unusable.
    """
    if raw_plan is not None and raw_plan[0] is not None:
        try:
            atomic_groups, objective_sha256_by_seed_id = parse_plan_identity(
                raw_atomic_groups=raw_plan[0], raw_seed_map=raw_plan[1]
            )
        except ValueError:
            pass
        else:
            return atomic_groups, ScenarioPlanLookup.from_atomic_groups(
                atomic_groups=atomic_groups, objective_sha256_by_seed_id=objective_sha256_by_seed_id
            )
    return None, ScenarioPlanLookup.from_plan(plan=None)
