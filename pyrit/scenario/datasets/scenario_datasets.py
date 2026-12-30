# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Say which datasets a scenario can use, and load the ones a run needs."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import TYPE_CHECKING

from pyrit.datasets import (
    find_missing_datasets_async,
    get_dataset_names_differing_from_packaged_async,
    load_datasets_async,
)
from pyrit.models import (
    DatasetSelectionMode,
    ScenarioDatasetOptions,
    ScenarioDatasetSettings,
    SeedGroupQuery,
    SeedGroupRequirements,
)
from pyrit.scenario.core.scenario_settings import _get_selection_problem
from pyrit.scenario.datasets.dataset_configuration import (
    DatasetConstraintError,
    MissingDatasetError,
    provider_errors_as_constraint_errors,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from pyrit.datasets import SeedDatasetProvider
    from pyrit.memory import MemoryInterface
    from pyrit.models import SeedDatasetGroupProfile
    from pyrit.scenario.core.scenario_settings import ScenarioSettings

logger = logging.getLogger(__name__)


class ScenarioDatasets:
    """
    Says which datasets a scenario can use, and which of a run's datasets aren't stored yet. It can load those.

    It looks at names and stored facts, never at the seeds. Whether a run can use them is for readiness to say.
    """

    def __init__(
        self,
        *,
        settings: ScenarioSettings,
        required_datasets: Sequence[str],
        defaults: ScenarioDatasetSettings,
        options: ScenarioDatasetOptions,
        requirements: SeedGroupRequirements,
        memory: MemoryInterface,
        get_providers: Callable[[], Mapping[str, SeedDatasetProvider]] = dict,
    ) -> None:
        """
        Set up the answers for one configured scenario.

        Args:
            settings (ScenarioSettings): The run's settings, with the datasets it draws from.
            required_datasets (Sequence[str]): The datasets this run reads in full.
            defaults (ScenarioDatasetSettings): The scenario's default datasets, and all that a run can require.
            options (ScenarioDatasetOptions): Which other datasets it takes.
            requirements (SeedGroupRequirements): What it needs from a seed group.
            memory (MemoryInterface): Where datasets are stored.
            get_providers (Callable[[], Mapping[str, SeedDatasetProvider]]): Returns what loads some datasets, instead
                of the registered provider with their name. It is called when they are looked for.
        """
        self._seed_groups = settings.seed_groups
        self._required = list(defaults.required_datasets)
        self._required_by_run = list(required_datasets)
        self._names = [*required_datasets, *settings.dataset_names]
        self._defaults = defaults
        self._options = options
        self._requirements = requirements
        self._memory = memory
        self._get_providers = get_providers

    async def list_compatible_async(
        self, *, dataset_names: Sequence[str], loaded_dataset_names: Collection[str]
    ) -> list[str]:
        """
        List the datasets the scenario may be able to use, for the dataset picker.

        A listed dataset can still turn out to hold nothing the run can use. A stored one is left out when the facts
        saved about it already show that. For one that isn't stored nothing is known, so a scenario with requirements
        lists only its own.

        Args:
            dataset_names (Sequence[str]): The datasets to choose from.
            loaded_dataset_names (Collection[str]): Those that are stored.

        Returns:
            list[str]: The names, in the order given.
        """
        permitted = self._get_permitted_names()
        names = [name for name in dataset_names if permitted is None or name in permitted]
        if self._requirements == SeedGroupRequirements():
            return names
        ruled_out = await self._find_ruled_out_async()
        own = {*self._defaults.dataset_names, *(permitted or ())}
        return [
            name
            for name in names
            if name in self._required or (name not in ruled_out if name in loaded_dataset_names else name in own)
        ]

    def list_searchable(self, *, seed_types_by_dataset: Mapping[str, Collection[str]]) -> list[str]:
        """
        List the datasets to look for seed groups in, when the user picks them one by one.

        A search over a large database is fast only when it skips the datasets without objectives.

        Args:
            seed_types_by_dataset (Mapping[str, Collection[str]]): The types of the stored seeds in each dataset that
                ``list_compatible_async`` lists.

        Returns:
            list[str]: The datasets that hold objectives, in the order given, without the ones the scenario always
                reads.
        """
        return [
            name
            for name, seed_types in seed_types_by_dataset.items()
            if "objective" in seed_types and name not in self._required
        ]

    async def find_missing_async(self) -> list[str]:
        """
        Find the run's datasets that aren't stored, without loading them.

        Returns:
            list[str]: The missing datasets that ``load_missing_async`` can load.

        Raises:
            DatasetConstraintError: If the user has to choose a dataset first, or nothing can load a missing one.
        """
        if problem := self._get_selection_problem():
            raise DatasetConstraintError(problem)
        with provider_errors_as_constraint_errors():
            return await find_missing_datasets_async(names=self._names, providers=self._get_providers())

    def _get_selection_problem(self) -> str | None:
        return _get_selection_problem(self._seed_groups, options=self._options, required_datasets=self._required_by_run)

    async def require_stored_async(self) -> None:
        """
        Refuse to start a run while a dataset it needs isn't stored.

        Raises:
            MissingDatasetError: If one isn't. It says how to load it.
        """
        missing = await self.find_missing_async()
        if missing:
            names = ", ".join(f"'{name}'" for name in missing)
            raise MissingDatasetError(
                f"The run needs datasets that aren't stored: {names}. "
                "Load them with: await scenario.load_datasets_async()",
                dataset_name=missing[0],
            )

    async def load_missing_async(self) -> None:
        """
        Load the run's datasets that aren't stored. Stored ones stay as they are.

        A warning names the stored ones that ship with PyRIT but differ from the version this PyRIT build installs.

        Raises:
            DatasetConstraintError: If nothing can load a missing dataset.
            DatasetFetchError: If a dataset can't be fetched.
        """
        # Checked before loading, so only the copies the run keeps are read.
        differing = await get_dataset_names_differing_from_packaged_async(
            dataset_names=self._names, memory=self._memory
        )
        with provider_errors_as_constraint_errors():
            await load_datasets_async(names=self._names, providers=self._get_providers())
        if differing:
            logger.warning(
                f"The run uses the stored copies of {differing}, which differ from the versions this PyRIT build "
                "installs. To use those versions, reload the datasets on the Datasets page or with "
                "load_datasets_async(names=..., reload=True); that replaces the stored copies, including any edits."
            )

    def _get_permitted_names(self) -> set[str] | None:
        # None means any dataset.
        if self._options.mode is DatasetSelectionMode.ANY:
            return None
        chosen = (
            self._defaults.dataset_names
            if self._options.mode is DatasetSelectionMode.FIXED
            else self._options.allowed_names
        )
        return {*chosen, *self._required}

    async def _find_ruled_out_async(self) -> set[str]:
        """
        Find the stored datasets whose facts show that the scenario can't use them.

        Returns:
            set[str]: The names. None with filters, because the facts describe a dataset before they apply.
        """
        query = self._seed_groups
        if isinstance(query, SeedGroupQuery) and (query.harm_categories or query.data_types):
            return set()
        checks = self._requirements.checks
        profiles = await self._memory.get_seed_dataset_group_profiles_async(
            metadata_keys=[check.objective_metadata_key for check in checks if check.objective_metadata_key],
            condition_types=[
                check.objective_condition_type.get_discriminator()
                for check in checks
                if check.objective_condition_type is not None
            ],
        )
        by_dataset: defaultdict[str, list[SeedDatasetGroupProfile]] = defaultdict(list)
        for profile in profiles:
            by_dataset[profile.dataset_name].append(profile)
        return {name for name, stored in by_dataset.items() if not self._may_use(stored)}

    def _may_use(self, profiles: Sequence[SeedDatasetGroupProfile]) -> bool:
        # A draw skips the seed groups it can't use, so one that may meet the requirements is enough.
        return any(_may_meet_requirements(self._requirements, profile=profile) for profile in profiles)


def _may_meet_requirements(requirements: SeedGroupRequirements, *, profile: SeedDatasetGroupProfile) -> bool:
    """
    Say whether stored seed groups may meet a scenario's requirements, from their structure alone.

    Args:
        requirements (SeedGroupRequirements): The requirements.
        profile (SeedDatasetGroupProfile): The facts about the stored seed groups that share a structure.

    Returns:
        bool: False when the facts rule them out, with the reason in the debug log. True never shows that their
            contents are valid.
    """
    conflict = _find_conflict(requirements, profile=profile)
    if conflict is not None:
        logger.debug(f"{profile.group_count} seed groups of '{profile.dataset_name}' can't be used: {conflict}")
    return conflict is None


def _find_conflict(requirements: SeedGroupRequirements, *, profile: SeedDatasetGroupProfile) -> str | None:
    if not profile.single_objective:
        return "Each needs exactly one objective."
    for check in requirements.checks:
        key, condition = check.objective_metadata_key, check.objective_condition_type
        if key is not None and key not in profile.metadata_keys:
            return f"Their objectives have no '{key}' metadata."
        if condition is not None and condition.get_discriminator() not in profile.condition_types:
            return f"Their objectives have no {condition.__name__} condition."
    if requirements.required_user_prompt and not profile.has_user_prompt:
        return "They have no user prompt."
    if requirements.objective_only and not requirements.try_adapt and not profile.single_seed:
        return "They have more than an objective."
    if requirements.user_prompts_only and (profile.has_non_user_prompt or profile.has_simulated_conversation):
        return "They have more than static user prompts."
    return None
