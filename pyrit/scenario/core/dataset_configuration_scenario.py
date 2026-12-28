# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
The base of the scenarios that still read their datasets with a ``DatasetAttackConfiguration``.

Temporary, so don't write a new scenario with it. Each scenario leaves it by defining ``get_default_seed_groups``
instead, and the last one takes this file and ``DatasetAttackConfiguration`` with it.
"""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal, cast

from pyrit.models import (
    BoundedDatasetSize,
    ScenarioDatasetSizeCap,
    ScenarioDatasetSummary,
    ScenarioRunSizeEstimate,
    SeedGroupQuery,
)
from pyrit.scenario.attack_techniques.technique_requirements import (
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
)
from pyrit.scenario.core.scenario import Scenario, _ScenarioComponents
from pyrit.scenario.core.scenario_settings import _describe_seed_groups
from pyrit.scenario.datasets._attack_seed_group_selector import _AttackSeedGroupSelector
from pyrit.scenario.datasets.dataset_configuration import (
    DatasetAttackConfiguration,
    DatasetConstraintError,
    DatasetSource,
    get_datasets_to_load,
)
from pyrit.scenario.datasets.dataset_sampling import sample_with_coverage
from pyrit.scenario.datasets.scenario_datasets import ScenarioDatasets, _may_meet_requirements
from pyrit.scenario.run._run_size_estimate import describe_maximum, estimate_from_seed_group_count
from pyrit.scenario.run.scenario_readiness_checker import ScenarioReadinessChecker

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.datasets import SeedDatasetProvider
    from pyrit.models import AttackSeedGroup, PromptDataType, ScenarioDatasetSizeEstimate, SeedDatasetGroupProfile
    from pyrit.scenario.datasets._attack_seed_group_checker import _AttackSeedGroupChecker
    from pyrit.scenario.datasets.required_data import ScenarioRequiredData

logger = logging.getLogger(__name__)


class DatasetConfigurationScenario(Scenario):
    """
    A scenario whose ``DatasetAttackConfiguration`` says what it reads, how it builds seed groups, and its limits.

    It reads everything the configuration names, checks it, and then samples. Other scenarios draw seed groups one by
    one until they have enough.
    """

    def __init__(self, *, default_dataset_config: DatasetAttackConfiguration, **scenario: Any) -> None:
        """
        Set up the scenario.

        Args:
            default_dataset_config (DatasetAttackConfiguration): What a run reads when it doesn't say.
            **scenario (Any): What ``Scenario`` takes.
        """
        super().__init__(**scenario)
        self._default_dataset_config = default_dataset_config
        #: What the run reads: the default, with what the run's query changes.
        self._dataset_config = default_dataset_config
        #: The run's ``get_required_data``, with the filters that apply to it.
        self._required_data: ScenarioRequiredData | None = None
        self._checker: _AttackSeedGroupChecker | None = None

    # ----- For the scenarios to override -----

    def _get_default_dataset_config(self) -> DatasetAttackConfiguration:
        # Override it when the default depends on the parameters.
        return self._default_dataset_config

    def get_required_data(self) -> ScenarioRequiredData | None:
        """
        Return how to read ``REQUIRED_DATASETS``.

        Returns:
            ScenarioRequiredData | None: The datasets with their checks, or None when there are none.
        """
        return None

    def _get_seed_group_budget(self) -> ScenarioDatasetSizeEstimate:
        # The most seed groups a run can have, before its maximum.
        return self._dataset_config.get_size_budget()

    def _get_required_seed_group_types(self) -> list[str]:
        # What a sample must keep at least one seed group of each of, as keys of _build_seed_groups_async.
        return []

    def _get_dataset_providers(self) -> dict[str, SeedDatasetProvider]:
        # What loads some datasets, instead of the registered provider with their name.
        required = self._required_data.sources if self._required_data is not None else ()
        return get_datasets_to_load([*required, *self._dataset_config._get_named_sources()])[1]

    async def _build_seed_groups_async(self, *, apply_sampling: bool) -> dict[str, list[AttackSeedGroup]]:
        """
        Read or build the run's seed groups. Readiness calls it too, so don't save anything.

        Args:
            apply_sampling (bool): Whether to keep to the configuration's limits.

        Returns:
            dict[str, list[AttackSeedGroup]]: The seed groups by dataset name, without those the run can't use.
        """
        selection = await self._dataset_config._resolve_attack_groups_async()
        seed_groups = selection.configuration._require_selected_groups(selection.select(apply_sampling=False))
        # Every technique checks every seed group; keep that work off the event loop.
        usable_ids = await asyncio.to_thread(self._find_usable, seed_groups)

        def keep_usable(groups: dict[str, list[AttackSeedGroup]]) -> dict[str, list[AttackSeedGroup]]:
            return {name: [group for group in values if id(group) in usable_ids] for name, values in groups.items()}

        if not apply_sampling:
            return keep_usable(seed_groups)
        return selection.select(
            apply_sampling=True,
            sampler=lambda *, configuration, groups: configuration._sample_groups_by_dataset(keep_usable(groups)),
        )

    # ----- What the base asks -----

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """
        Describe the default configuration as a query, for the launch form.

        Returns:
            SeedGroupQuery: The query.
        """
        return _to_query(self._get_default_dataset_config())

    def _resolve_seed_groups(self, requested: Any) -> SeedGroupQuery | Sequence[AttackSeedGroup]:
        resolved = super()._resolve_seed_groups(requested)
        config = self._get_default_dataset_config().with_overrides()
        if isinstance(requested, SeedGroupQuery) and isinstance(resolved, SeedGroupQuery):
            config = _apply_query(config, query=resolved, replaces_limits=requested.max_seed_groups is not None)
        self._dataset_config = config
        self._required_data = self.get_required_data()
        if self._required_data is not None and not config.dataset_names:
            # The configuration then only limits what the scenario builds, so its filters are for the required data.
            self._required_data = self._required_data.with_filters(config.filters)
        return _to_query(config) if isinstance(resolved, SeedGroupQuery) else resolved

    def _validate_runtime_configuration(self) -> None:
        self._dataset_config.validate_configuration()
        maximum = self._dataset_config.max_total
        minimum = max(1, len(self._get_required_seed_group_types()))
        if maximum != "all" and maximum < minimum:
            raise ValueError(f"Select at least {minimum} objectives, or select fewer techniques.")

    def get_run_size_estimate(self) -> ScenarioRunSizeEstimate:
        """
        Estimate how many atomic attacks the configured run has, from the configuration's limits.

        Returns:
            ScenarioRunSizeEstimate: The estimate.
        """
        self._resolve_settings()
        if not isinstance(self.settings.seed_groups, SeedGroupQuery):
            return super().get_run_size_estimate()
        maximum = self._dataset_config.max_total
        budget = self._get_seed_group_budget()
        if maximum != "all" and isinstance(budget, BoundedDatasetSize):
            budget = BoundedDatasetSize(value=min(maximum, budget.value))
        options = self.get_dataset_options()
        estimate = estimate_from_seed_group_count(
            budget,
            estimate_one_trial=lambda count: self._estimate_one_trial(seed_group_count=count),
            settings=self.settings,
            datasets=self._describe_datasets(),
            maximum=describe_maximum(maximum, options=options),
        )
        effective = _describe_seed_groups(self.settings.seed_groups, required_datasets=self.get_required_datasets())
        return estimate.model_copy(
            update={
                "dataset_options": options,
                "dataset_defaults": self.get_default_dataset_settings(),
                "effective_datasets": effective,
            }
        )

    def _describe_datasets(
        self, *, dataset_type: Literal["dataset", "synthesized"] = "dataset"
    ) -> list[ScenarioDatasetSummary]:
        # For an estimate: each dataset, or each group of seed groups the scenario builds, with its limits.
        return [
            ScenarioDatasetSummary(
                name=name,
                kind=dataset_type,
                configured_caps=[
                    ScenarioDatasetSizeCap(label=label, count=count, configured_on=owner, dataset_name=name)
                    for label, count, owner in limits
                ],
            )
            for name, limits in self._dataset_config.size_caps_by_dataset().items()
        ]

    def _create_components(self) -> _ScenarioComponents:
        components = super()._create_components()
        if not isinstance(self.settings.seed_groups, SeedGroupQuery):
            return components
        self._checker = components.seed_group_checker
        seed_group_selector = _ConfiguredSeedGroupSelector(self)
        datasets = _ConfiguredDatasets(
            self._dataset_config,
            settings=self.settings,
            required_datasets=self.get_required_datasets(),
            defaults=self.get_default_dataset_settings(),
            options=self.get_dataset_options(),
            requirements=self.get_requirements().seed_group,
            memory=self._memory,
            get_providers=self._get_dataset_providers,
        )
        readiness_checker = ScenarioReadinessChecker(
            scenario_name=self.name,
            settings=self.settings,
            requirements=self.get_requirements(),
            technique_checker=components.technique_checker,
            scorer_selector=components.scorer_selector,
            uses_default_build=self._uses_default_build,
            add_target_and_scorer_checks=self._check_own_targets_and_scorers,
            datasets=datasets,
            seed_group_selector=seed_group_selector,
            seed_group_checker=components.seed_group_checker,
        )
        return replace(
            components, datasets=datasets, seed_group_selector=seed_group_selector, readiness_checker=readiness_checker
        )

    # ----- Choosing seed groups -----

    async def _select_seed_groups_async(self, *, apply_sampling: bool) -> dict[str, list[AttackSeedGroup]]:
        seed_groups = await self._build_seed_groups_async(apply_sampling=apply_sampling)
        maximum = self._dataset_config.max_total
        if apply_sampling and maximum != "all" and sum(map(len, seed_groups.values())) > maximum:
            seed_groups = sample_with_coverage(
                groups_by_dataset=seed_groups,
                cap=maximum,
                required_keys=self._get_required_seed_group_types(),
                key=lambda name, _: name,
            )
        await asyncio.to_thread(self._require_requirements, seed_groups)
        return seed_groups

    def _require_requirements(self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]]) -> None:
        requirements = self.get_requirements().seed_group
        for name, seed_groups in seed_groups_by_dataset.items():
            for seed_group in seed_groups:
                if errors := requirements.check(seed_group=seed_group):
                    raise DatasetConstraintError(
                        f"Dataset '{seed_group.objective.dataset_name or name}' has a seed group that doesn't meet "
                        f"the scenario's requirements ('{seed_group.objective.value}'). {' '.join(errors)}"
                    )

    def _find_usable(self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]]) -> set[int]:
        """
        Find the seed groups that a selected technique can use.

        Returns:
            set[int]: Their object IDs, because seed groups that differ only in metadata share a logical ID.

        Raises:
            DatasetConstraintError: If a seed group doesn't meet the scenario's requirements, or none can be used.
            IncompatibleTechniqueError: If a technique can't use one and the policy is to raise.
        """
        assert self._checker is not None  # Set with the components, which every caller starts from.
        self._require_requirements(seed_groups_by_dataset)
        usable_ids: set[int] = set()
        skipped: Counter[str] = Counter()
        for name, seed_groups in seed_groups_by_dataset.items():
            for seed_group in seed_groups:
                skip_reason = self._checker.check(seed_group, dataset_name=name, must_check=()).skip_reason
                if skip_reason is None:
                    usable_ids.add(id(seed_group))
                else:
                    skipped[f"Dataset '{name}': {skip_reason}"] += 1
        if not skipped:
            return usable_ids
        reasons = " ".join(f"{reason} ({count})" for reason, count in skipped.most_common())
        if self.settings.incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE:
            raise IncompatibleTechniqueError(
                f"The incompatible technique policy is 'raise', and some selected seed groups can't run. {reasons}"
            )
        if not usable_ids:
            raise DatasetConstraintError(f"The run can't use any of the seed groups. {reasons}")
        logger.warning(f"Leaving out {skipped.total()} seed group(s) that the run can't use. {reasons}")
        return usable_ids


class _ConfiguredSeedGroupSelector(_AttackSeedGroupSelector):
    """Gets a run's seed groups from its scenario's configuration."""

    def __init__(self, scenario: DatasetConfigurationScenario) -> None:
        self._scenario = scenario
        self.draw_report = None

    async def select_async(self, *, for_launch: bool) -> dict[str, list[AttackSeedGroup]]:
        return await self._scenario._select_seed_groups_async(apply_sampling=for_launch)


class _ConfiguredDatasets(ScenarioDatasets):
    """Says which datasets a scenario can use when its configuration reads them."""

    def __init__(self, config: DatasetAttackConfiguration, **datasets: Any) -> None:
        super().__init__(**datasets)
        # The stored facts describe a dataset before such a configuration makes other seed groups of it.
        self._makes_seed_groups = type(config) is not DatasetAttackConfiguration

    def _get_selection_problem(self) -> str | None:
        # The scenario can build every seed group from the datasets it always reads.
        if self._required and not self._options.min_selected:
            return None
        return super()._get_selection_problem()

    def _may_use(self, profiles: Sequence[SeedDatasetGroupProfile]) -> bool:
        # Without a draw, one seed group that doesn't meet the requirements refuses the run.
        return self._makes_seed_groups or all(
            _may_meet_requirements(self._requirements, profile=profile) for profile in profiles
        )


def _to_query(config: DatasetAttackConfiguration) -> SeedGroupQuery:
    budget = config.get_size_budget()
    has_budget = isinstance(budget, BoundedDatasetSize) and budget.value
    return SeedGroupQuery(
        dataset_names=config.dataset_names or None,
        harm_categories=config.filters.get("harm_categories"),
        data_types=cast("list[PromptDataType] | None", config.filters.get("data_types")),
        max_seed_groups=budget.value if has_budget else config.max_total,
    )


def _apply_query(
    config: DatasetAttackConfiguration, *, query: SeedGroupQuery, replaces_limits: bool
) -> DatasetAttackConfiguration:
    changes: dict[str, Any] = {}
    sources = list(config.sources)
    if replaces_limits:
        # The maximum is then the only limit.
        sources = [replace(source, max_size="default") for source in sources]
        changes = {"max_total": query.max_seed_groups, "max_per_dataset": "all"}
    names = query.dataset_names or []
    if names != config.dataset_names:
        by_name = {source.name: source for source in sources}
        sources = [by_name.get(name) or DatasetSource(name=name) for name in names]
    if sources != list(config.sources):
        changes["sources"] = sources
    filters = {"harm_categories": query.harm_categories, "data_types": query.data_types}
    return config.with_overrides(
        **changes, filters={key: list(values) for key, values in filters.items() if values is not None}
    )
