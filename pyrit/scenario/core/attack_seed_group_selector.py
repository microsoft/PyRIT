# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Get the seed groups a run attacks."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Protocol

from pyrit.models import SeedGroupQuery
from pyrit.scenario.core.dataset_configuration import INLINE_DATASET_NAME, DatasetConstraintError
from pyrit.scenario.core.seed_group_draw import AttackSeedGroupDrawer
from pyrit.scenario.core.technique_requirements import IncompatibleTechniqueError, IncompatibleTechniquePolicy

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from pyrit.memory import MemoryInterface
    from pyrit.models import AttackSeedGroup, SeedGroupDrawReport
    from pyrit.scenario.core.attack_seed_group_checker import AttackSeedGroupChecker
    from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
    from pyrit.scenario.core.scenario_settings import ScenarioSettings
    from pyrit.scenario.core.technique_selector import ScenarioTechniqueSelector

logger = logging.getLogger(__name__)

_MAX_NAMED_SEED_GROUPS = 5


class _PrepareSeedGroups(Protocol):
    """``Scenario._prepare_seed_groups_async``, which can change the chosen seed groups."""

    async def __call__(
        self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]], *, for_launch: bool
    ) -> dict[str, list[AttackSeedGroup]]: ...


class AttackSeedGroupSelector:
    """
    Gets the seed groups a run attacks: it draws them for a query, and checks that all of a list can run.

    Readiness and launch both use it, so they refuse the same runs.
    """

    def __init__(
        self,
        *,
        settings: ScenarioSettings,
        requirements: ScenarioRequirements,
        techniques: ScenarioTechniqueSelector,
        checker: AttackSeedGroupChecker,
        prepare_seed_groups_async: _PrepareSeedGroups,
        memory: MemoryInterface,
    ) -> None:
        """
        Prepare the selection for one run.

        Args:
            settings (ScenarioSettings): The run's settings, with its query or list.
            requirements (ScenarioRequirements): Which types of seed group the scenario needs at least one of.
            techniques (ScenarioTechniqueSelector): The selected techniques, which a draw keeps a seed group for.
            checker (AttackSeedGroupChecker): Says which seed groups the run can use.
            prepare_seed_groups_async (_PrepareSeedGroups): The scenario's changes to the chosen seed groups.
            memory (MemoryInterface): Where the datasets are stored.
        """
        self._settings = settings
        self._requirements = requirements
        self._techniques = techniques
        self._checker = checker
        self._prepare_seed_groups_async = prepare_seed_groups_async
        self._memory = memory
        self.draw_report: SeedGroupDrawReport | None = None

    async def select_async(self, *, for_launch: bool) -> dict[str, list[AttackSeedGroup]]:
        """
        Get the run's seed groups, without changing or downloading anything.

        ``draw_report`` then says what a draw kept and skipped, even when this raises.

        Args:
            for_launch (bool): Whether the run starts now. Readiness only asks whether it could, so a scenario that
                calls a model to prepare its seed groups does it for a launch alone.

        Returns:
            dict[str, list[AttackSeedGroup]]: The seed groups by dataset name.

        Raises:
            DatasetConstraintError: If the run can use none of a query's seed groups, or not all of a list's.
            IncompatibleTechniqueError: If a selected technique that must run has none it can use.
        """
        seed_groups = self._settings.seed_groups
        if isinstance(seed_groups, SeedGroupQuery):
            chosen = await self._draw_async(seed_groups)
        else:
            chosen = _group_by_dataset(seed_groups)
        prepared = await self._prepare_seed_groups_async(chosen, for_launch=for_launch)
        if not prepared or not any(prepared.values()):
            raise DatasetConstraintError("The scenario's _prepare_seed_groups_async returned no seed groups to attack.")
        if not isinstance(seed_groups, SeedGroupQuery):
            await asyncio.to_thread(self._require_usable, prepared)
        return prepared

    async def _draw_async(self, query: SeedGroupQuery) -> dict[str, list[AttackSeedGroup]]:
        if not query.dataset_names:
            # Without names, the draw would look in every stored dataset.
            raise DatasetConstraintError("Select a dataset.")
        drawer = AttackSeedGroupDrawer(
            query=query,
            techniques=await asyncio.to_thread(self._get_technique_names),
            required_types=self._get_required_types(),
            get_seed_group_type=self._get_seed_group_type,
            checker=self._checker,
        )
        draw = await drawer.draw_async(memory=self._memory)
        report = self.draw_report = draw.report
        if not report.kept_count:
            raise DatasetConstraintError(report.nothing_kept_message)
        unused = [*report.techniques_without_compatible_seed_groups, *report.techniques_left_out_by_maximum]
        logger.log(logging.WARNING if report.reached_check_limit or unused else logging.INFO, report.text)
        self._require_techniques_to_run(unused=unused)
        return draw.seed_groups_by_dataset

    def _require_usable(self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]]) -> None:
        # Leaving one out would silently change what the user asked for.
        used: set[str] = set()
        problems: list[str] = []
        for dataset_name, seed_groups in seed_groups_by_dataset.items():
            for seed_group in seed_groups:
                check = self._checker.check(seed_group, dataset_name=dataset_name)
                used |= check.techniques
                if check.skip_reason:
                    problems.append(f"'{seed_group.objective.value}': {check.skip_reason}")
        if problems:
            named = " ".join(problems[:_MAX_NAMED_SEED_GROUPS])
            others = len(problems) - _MAX_NAMED_SEED_GROUPS
            raise DatasetConstraintError(
                f"The run can't use {len(problems)} of its seed groups. Leave them out, or select other techniques or "
                f"scorers. {named}{f' And {others} more.' if others > 0 else ''}"
            )
        for dataset_name, seed_groups in seed_groups_by_dataset.items():
            self._checker.require_one_scorer(seed_groups, dataset_name=dataset_name)
        unused = [name for name in self._get_technique_names() if name not in used]
        self._require_techniques_to_run(unused=unused)
        if unused:
            logger.warning(f"The run leaves out {', '.join(unused)}, which can't use any of its seed groups.")

    def _require_techniques_to_run(self, *, unused: Collection[str]) -> None:
        if unused and self._settings.incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE:
            raise IncompatibleTechniqueError(
                "The incompatible technique policy is 'raise', and these techniques can't use any of the chosen seed "
                f"groups: {', '.join(unused)}."
            )

    def _get_technique_names(self) -> list[str]:
        # Without every technique's factory, nobody can say which seed groups they can use.
        return [] if self._techniques.without_factory else [technique.name for technique in self._techniques.runnable]

    def _get_required_types(self) -> list[str]:
        if self._requirements.every_dataset:
            return self._settings.dataset_names
        return list(self._requirements.seed_group_types)

    def _get_seed_group_type(self, dataset_name: str, *, seed_group: AttackSeedGroup) -> str:
        if self._requirements.every_dataset:
            return dataset_name
        types = self._requirements.seed_group_types.items()
        return next((name for name, matches in types if matches(seed_group)), "")


def _group_by_dataset(seed_groups: Sequence[AttackSeedGroup]) -> dict[str, list[AttackSeedGroup]]:
    by_dataset: dict[str, list[AttackSeedGroup]] = {}
    for seed_group in seed_groups:
        by_dataset.setdefault(seed_group.objective.dataset_name or INLINE_DATASET_NAME, []).append(seed_group)
    return by_dataset
