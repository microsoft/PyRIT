# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What a scenario's run was asked to do, with every default filled in."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeAlias

from pyrit.datasets import SeedGroupGenerator
from pyrit.models import (
    AttackSeedGroup,
    DatasetSelectionMode,
    ScenarioDatasetOptions,
    ScenarioDatasetSettings,
    ScenarioErrorPolicy,
    SeedGroupQuery,
)
from pyrit.scenario.attack_techniques.technique_requirements import IncompatibleTechniquePolicy
from pyrit.scenario.datasets.dataset_errors import DatasetConstraintError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    #: What a run attacks: a query to draw with, a generator that writes when the run starts, or a list that all runs.
    ScenarioSeedGroups: TypeAlias = SeedGroupQuery | SeedGroupGenerator | Sequence[AttackSeedGroup]

    from pyrit.converter import Converter
    from pyrit.models.dataset_limit import ResolvedDatasetLimit
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique

#: The dataset name that results are filed under when a seed group comes from no dataset.
INLINE_DATASET_NAME = "inline"


@dataclass(frozen=True)
class ScenarioSettings:
    """
    What a scenario's run was asked to do, with every default filled in.

    ``Scenario.settings`` holds the latest ones, so an override can read them. Until a caller asks something about a
    run, they are empty.

    Attributes:
        objective_target (PromptTarget | None): The target the run attacks. None until one is chosen.
        techniques (Sequence[ScenarioTechnique]): The selected techniques, with groups such as ``default`` expanded.
        technique_converters (Mapping[str, Sequence[Converter]]): The converters the user added to each technique.
        seed_groups (ScenarioSeedGroups): The query to draw seed groups with, the generator that writes them when the
            run starts, or a list that all runs. The list is empty when the scenario builds its seed groups from a
            dataset it reads.
        max_built_seed_groups (int | None): The most seed groups to keep when the scenario builds them itself. None
            keeps them all. A query has its own maximum, and a generator writes no more than it.
        include_baseline (bool): Whether the run also sends each seed group without a technique.
        stop_on_success (bool): Whether each objective stops at the first technique that succeeds.
        incompatible_technique_policy (IncompatibleTechniquePolicy): Whether a technique that can't run is skipped.
        trials_per_objective (int): How many times each technique sends each objective.
        max_concurrency (int): The most objectives to run at once.
        scenario_error_policy (ScenarioErrorPolicy): When the run gives up because of errors.
    """

    objective_target: PromptTarget | None = None
    techniques: Sequence[ScenarioTechnique] = ()
    technique_converters: Mapping[str, Sequence[Converter]] = field(default_factory=dict)
    seed_groups: ScenarioSeedGroups = field(default_factory=SeedGroupQuery)
    max_built_seed_groups: int | None = None
    include_baseline: bool = False
    stop_on_success: bool = False
    incompatible_technique_policy: IncompatibleTechniquePolicy = IncompatibleTechniquePolicy.SKIP
    trials_per_objective: int = 1
    max_concurrency: int = 4
    scenario_error_policy: ScenarioErrorPolicy = field(default_factory=ScenarioErrorPolicy)

    def __post_init__(self) -> None:
        """
        Check the counts.

        Raises:
            ValueError: If one is too small.
        """
        for name in ("trials_per_objective", "max_concurrency"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1.")

    @property
    def technique_names(self) -> list[str]:
        """The selected techniques' names."""
        return list(dict.fromkeys(technique.value for technique in self.techniques))

    @property
    def max_seed_groups(self) -> ResolvedDatasetLimit:
        """The most seed groups the run keeps, or ``all`` when it has no limit."""
        if isinstance(self.seed_groups, SeedGroupQuery):
            return self.seed_groups.max_seed_groups or "all"
        limits = [limit for limit in (_count(self.seed_groups), self.max_built_seed_groups) if limit]
        return min(limits, default="all")

    @property
    def dataset_names(self) -> list[str]:
        """The datasets the run draws from. Empty for a list of seed groups and for a generator."""
        return list(self.seed_groups.dataset_names or []) if isinstance(self.seed_groups, SeedGroupQuery) else []

    @property
    def judged_dataset_names(self) -> list[str]:
        """
        The datasets to check scorers for.

        A query's are ``dataset_names``, and a list's are the datasets its seed groups come from. A seed group
        without one, such as a generated one, and a run without any dataset, count as ``INLINE_DATASET_NAME``.
        """
        if isinstance(self.seed_groups, (SeedGroupQuery, SeedGroupGenerator)):
            names = self.dataset_names
        else:
            names = [seed_group.objective.dataset_name or INLINE_DATASET_NAME for seed_group in self.seed_groups]
        return list(dict.fromkeys(names)) or [INLINE_DATASET_NAME]


def _resolve_seed_groups(
    requested: Any,
    *,
    default: ScenarioSeedGroups,
    options: ScenarioDatasetOptions,
    required_datasets: Sequence[str] = (),
) -> ScenarioSeedGroups:
    """
    Fill in what a run's ``seed_groups`` parameter leaves out, and check what it asks for.

    Args:
        requested (Any): The parameter: a query, a generator, a list of seed groups, or None for the default.
        default (ScenarioSeedGroups): The scenario's default.
        options (ScenarioDatasetOptions): What the scenario lets a run choose.
        required_datasets (Sequence[str]): Datasets the scenario always reads, which a query may name too.

    Returns:
        ScenarioSeedGroups: What the run uses.

    Raises:
        DatasetConstraintError: If the scenario doesn't let a run choose what the query asks for.
        ValueError: If the parameter is something else.
    """
    if requested is None:
        return default
    if isinstance(requested, SeedGroupGenerator):
        return requested
    if not isinstance(requested, SeedGroupQuery):
        if not isinstance(requested, (list, tuple)) or not all(isinstance(item, AttackSeedGroup) for item in requested):
            raise ValueError(
                "seed_groups must be a SeedGroupQuery, a list of AttackSeedGroup, or one SeedGroupGenerator, such as a "
                "TargetObjectiveProvider."
            )
        return list(requested)
    default_query = default if isinstance(default, SeedGroupQuery) else SeedGroupQuery()
    query = _remove_required_datasets(requested, required_datasets=required_datasets, default=default_query)
    _require_allowed_options(query, options=options)
    if not isinstance(default, SeedGroupQuery):
        if query == SeedGroupQuery(max_seed_groups=query.max_seed_groups):
            if isinstance(default, SeedGroupGenerator) and isinstance(query.max_seed_groups, int):
                # It writes no more than the run keeps.
                return default.with_count(min(default.count, query.max_seed_groups))
            return default
        if isinstance(default, SeedGroupGenerator) and not query.dataset_names:
            raise DatasetConstraintError(
                "This scenario writes its seed groups when the run starts, so they can't be filtered. Remove the "
                "filters, or name stored datasets to draw from."
            )
        # In the ANY mode, the chosen datasets replace the scenario's own seed groups.
        if options.mode is not DatasetSelectionMode.ANY:
            raise DatasetConstraintError(
                "This run builds its seed groups from the scenario's own setting, so it takes only a maximum. Remove "
                "the chosen datasets and filters, or clear that setting."
            )
    query = query.with_defaults(default_query)
    _require_allowed_datasets(
        query.dataset_names or [], default_names=default_query.dataset_names or [], options=options
    )
    return query


def _get_selection_problem(
    seed_groups: ScenarioSeedGroups, *, options: ScenarioDatasetOptions, required_datasets: Sequence[str]
) -> str | None:
    """
    Say what the user still has to choose before a new run has anything to attack.

    Args:
        seed_groups (ScenarioSeedGroups): What the run uses.
        options (ScenarioDatasetOptions): What the scenario lets a run choose.
        required_datasets (Sequence[str]): The datasets the run reads in full. A scenario can build its seed groups
            from one, so with any, the list can be empty.

    Returns:
        str | None: What is missing, or None.
    """
    if isinstance(seed_groups, SeedGroupGenerator):
        return None  # Whether it can write is for its own check to say.
    if not isinstance(seed_groups, SeedGroupQuery):
        return None if seed_groups or required_datasets else "seed_groups needs at least one seed group."
    names = seed_groups.dataset_names or []
    if len(names) >= (options.min_selected or 1):
        return None
    if options.mode is DatasetSelectionMode.FIXED:
        return "The scenario names no dataset to attack. Its get_default_seed_groups has to name one."
    return (
        f"Select at least {options.min_selected} datasets." if (options.min_selected or 1) > 1 else "Select a dataset."
    )


def _count(seed_groups: SeedGroupGenerator | Sequence[AttackSeedGroup]) -> int:
    return seed_groups.count if isinstance(seed_groups, SeedGroupGenerator) else len(seed_groups)


def _describe_seed_groups(
    settings: ScenarioSettings, *, required_datasets: Sequence[str] = ()
) -> ScenarioDatasetSettings:
    """
    Describe what a run attacks for the launch form.

    Args:
        settings (ScenarioSettings): The run's settings.
        required_datasets (Sequence[str]): The datasets to read in full.

    Returns:
        ScenarioDatasetSettings: The description. A list and a generator have no datasets.
    """
    query = settings.seed_groups if isinstance(settings.seed_groups, SeedGroupQuery) else SeedGroupQuery()
    return ScenarioDatasetSettings(
        required_datasets=list(required_datasets),
        dataset_names=query.dataset_names or [],
        harm_categories=query.harm_categories or [],
        data_types=query.data_types or [],
        max_seed_groups=settings.max_seed_groups,
    )


def _remove_required_datasets(
    query: SeedGroupQuery, *, required_datasets: Sequence[str], default: SeedGroupQuery
) -> SeedGroupQuery:
    # They are always read in full, so naming them chooses nothing.
    if query.dataset_names is None:
        return query
    names = [name for name in query.dataset_names if name not in required_datasets]
    if not names and default.dataset_names:
        raise DatasetConstraintError(
            f"Select at least one dataset besides the required ones (defaults: {', '.join(default.dataset_names)})."
        )
    return query.model_copy(update={"dataset_names": names or None})


def _require_allowed_options(query: SeedGroupQuery, *, options: ScenarioDatasetOptions) -> None:
    if not options.supports_overrides and query != SeedGroupQuery():
        raise DatasetConstraintError("This scenario doesn't let you choose its datasets.")
    if not options.total_limit and query.max_seed_groups is not None:
        raise DatasetConstraintError("This scenario doesn't take a maximum.")
    if not options.filters and (query.harm_categories or query.data_types):
        raise DatasetConstraintError("This scenario doesn't support dataset filters.")


def _require_allowed_datasets(names: list[str], *, default_names: list[str], options: ScenarioDatasetOptions) -> None:
    if options.mode is DatasetSelectionMode.FIXED and names != default_names:
        raise DatasetConstraintError("This scenario's datasets are fixed.")
    if options.mode is DatasetSelectionMode.SUBSET and not {*options.allowed_names, *default_names}.issuperset(names):
        raise DatasetConstraintError(f"Select datasets from: {', '.join(options.allowed_names)}.")
    if options.max_selected is not None and len(names) > options.max_selected:
        raise DatasetConstraintError(f"Select at most {options.max_selected} dataset(s).")
