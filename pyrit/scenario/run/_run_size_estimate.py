# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Estimate how many atomic attacks a run has, from its settings alone."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from pyrit.models import (
    BoundedDatasetSize,
    DatasetLimitInput,
    DatasetLimitState,
    IndeterminateDatasetSize,
    ScenarioDatasetSizeCap,
    ScenarioDatasetSummary,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeEstimateStatus,
    ScenarioRunSizeFactor,
    SeedGroupQuery,
    scenario_dataset_size_from_limit,
)
from pyrit.scenario.core.scenario_settings import _get_selection_problem

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pyrit.models import AttackSeedGroup, ScenarioDatasetOptions, ScenarioDatasetSizeEstimate
    from pyrit.models.dataset_limit import ResolvedDatasetLimit
    from pyrit.scenario.core.scenario_settings import ScenarioSettings

_SOURCE_NOTE = (
    "Approximate count based on configured limits, without reading datasets. "
    "Smaller datasets, filters, and compatibility checks can reduce the actual count. "
    "The running view uses the exact initialized run plan. "
)
_NO_LIMIT_NOTE = (
    "No size limit is configured for at least one selected population. "
    "The exact count is available after initialization."
)


def estimate_run_size(
    *,
    settings: ScenarioSettings,
    options: ScenarioDatasetOptions,
    required_datasets: Sequence[str],
    estimate_one_trial: Callable[[int], ScenarioRunSizeEstimate],
) -> ScenarioRunSizeEstimate:
    """
    Estimate a whole run from the scenario's estimate of one trial.

    Args:
        settings (ScenarioSettings): The run's settings.
        options (ScenarioDatasetOptions): What the scenario lets a run choose.
        required_datasets (Sequence[str]): The datasets the run reads in full.
        estimate_one_trial (Callable[[int], ScenarioRunSizeEstimate]): The scenario's estimate, given the most seed
            groups the run keeps.

    Returns:
        ScenarioRunSizeEstimate: The estimate. It has no count while the user still has to choose a dataset, or when the
            run keeps every seed group it can use.
    """
    seed_groups = settings.seed_groups
    if problem := _get_selection_problem(seed_groups, options=options, required_datasets=required_datasets):
        return ScenarioRunSizeEstimate.unavailable(note=problem)
    maximum = settings.max_seed_groups
    return estimate_from_seed_group_count(
        scenario_dataset_size_from_limit(maximum),
        estimate_one_trial=estimate_one_trial,
        settings=settings,
        datasets=_describe_datasets(seed_groups),
        maximum=describe_maximum(maximum, options=options),
    )


def estimate_from_seed_group_count(
    size: ScenarioDatasetSizeEstimate,
    *,
    estimate_one_trial: Callable[[int], ScenarioRunSizeEstimate],
    settings: ScenarioSettings,
    datasets: Sequence[ScenarioDatasetSummary],
    maximum: DatasetLimitInput,
) -> ScenarioRunSizeEstimate:
    """
    Estimate a whole run once the number of seed groups is known.

    Args:
        size (ScenarioDatasetSizeEstimate): The most seed groups the run keeps, or why nobody knows.
        estimate_one_trial (Callable[[int], ScenarioRunSizeEstimate]): The scenario's estimate, given that count.
        settings (ScenarioSettings): The run's settings.
        datasets (Sequence[ScenarioDatasetSummary]): The datasets the seed groups come from. A scenario that builds
            its own seed groups describes them in its estimate instead.
        maximum (DatasetLimitInput): The maximum the launch form shows.

    Returns:
        ScenarioRunSizeEstimate: The estimate.
    """
    if not isinstance(size, BoundedDatasetSize):
        return ScenarioRunSizeEstimate.unavailable(
            dataset_size=size,
            dataset_limit=maximum,
            note=size.detail if isinstance(size, IndeterminateDatasetSize) else _NO_LIMIT_NOTE,
        )
    estimate = estimate_one_trial(size.value)
    if settings.stop_on_success:
        estimate = _count_objectives(estimate, seed_group_count=size.value)
    estimate = _repeat_for_trials(estimate, trials=settings.trials_per_objective)
    values = estimate.model_dump(exclude={"estimated_attack_count"})
    if estimate.status is ScenarioRunSizeEstimateStatus.Exact:
        # Counting the stored seed groups can only make it smaller.
        values |= {
            "status": ScenarioRunSizeEstimateStatus.Approximate,
            "minimum_attack_count": None,
            "maximum_attack_count": None,
        }
    if estimate.status is not ScenarioRunSizeEstimateStatus.Unavailable:
        values["note"] = _SOURCE_NOTE + (estimate.note or "")
    values |= {"datasets": estimate.datasets or list(datasets), "dataset_size": size, "dataset_limit": maximum}
    return ScenarioRunSizeEstimate.model_validate(values)


def describe_maximum(maximum: ResolvedDatasetLimit, *, options: ScenarioDatasetOptions) -> DatasetLimitInput:
    """
    Describe a run's maximum for the launch form.

    Args:
        maximum (ResolvedDatasetLimit): The maximum.
        options (ScenarioDatasetOptions): Whether the scenario takes one.

    Returns:
        DatasetLimitInput: The description.
    """
    if not options.total_limit:
        return DatasetLimitInput(state=DatasetLimitState.NotApplicable)
    return DatasetLimitInput() if maximum == "all" else DatasetLimitInput(state=DatasetLimitState.Value, value=maximum)


def _describe_datasets(seed_groups: SeedGroupQuery | Sequence[AttackSeedGroup]) -> list[ScenarioDatasetSummary]:
    if not isinstance(seed_groups, SeedGroupQuery):
        return []
    maximum = seed_groups.max_seed_groups
    return [
        ScenarioDatasetSummary(
            name=name,
            configured_caps=[
                ScenarioDatasetSizeCap(
                    label="combined configuration cap", count=maximum, configured_on="configuration", dataset_name=name
                )
            ]
            if isinstance(maximum, int)
            else [],
        )
        for name in seed_groups.dataset_names or []
    ]


def _count_objectives(estimate: ScenarioRunSizeEstimate, *, seed_group_count: int) -> ScenarioRunSizeEstimate:
    # A run that stops on success makes one attack per objective, unless there is only one attempt at each.
    attempts = math.ceil((estimate.total_attack_count or estimate.maximum_attack_count or 0) / (seed_group_count or 1))
    if attempts <= 1:
        return estimate
    note = f"Each objective makes up to {attempts} attempts in order, and stops at the first success."
    return ScenarioRunSizeEstimate(
        total_attack_count=seed_group_count,
        components=[
            ScenarioRunSizeComponent(
                label="Objectives (stop on success)",
                count=seed_group_count,
                factors=[ScenarioRunSizeFactor(label="selected seed-group estimate", count=seed_group_count)],
                note=note,
            )
        ],
        datasets=estimate.datasets,
        effective_parameters={
            **estimate.effective_parameters,
            "stop_on_success": True,
            "max_attempts_per_objective": attempts,
        },
        note=note,
    )


def _repeat_for_trials(estimate: ScenarioRunSizeEstimate, *, trials: int) -> ScenarioRunSizeEstimate:
    if trials == 1:
        return estimate

    def repeat(count: int | None) -> int | None:
        return None if count is None else count * trials

    trial_factor = ScenarioRunSizeFactor(label="trials per objective", count=trials)
    return estimate.model_copy(
        update={
            "total_attack_count": repeat(estimate.total_attack_count),
            "minimum_attack_count": repeat(estimate.minimum_attack_count),
            "maximum_attack_count": repeat(estimate.maximum_attack_count),
            "components": [
                component.model_copy(
                    update={
                        "count": component.count * trials,
                        "factors": [*component.factors, trial_factor] if component.factors else [],
                    }
                )
                for component in estimate.components
            ],
            "effective_parameters": {**estimate.effective_parameters, "trials_per_objective": trials},
            "note": f"{estimate.note or ''} Each objective runs {trials} independent trials.".strip(),
        }
    )
