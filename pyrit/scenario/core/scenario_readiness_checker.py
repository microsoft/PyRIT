# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Say whether a run can start, and why not."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from pyrit.models import SeedGroupQuery
from pyrit.models.scenario_readiness import ScenarioConfigurationError, ScenarioReadiness, ScenarioRoleBinding

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.models import AttackSeedGroup, SeedGroupIssue
    from pyrit.scenario.core.attack_seed_group_checker import _AttackSeedGroupChecker
    from pyrit.scenario.core.attack_seed_group_selector import _AttackSeedGroupSelector
    from pyrit.scenario.core.scenario_datasets import ScenarioDatasets
    from pyrit.scenario.core.scenario_role_checker import _ScenarioRoleChecker
    from pyrit.scenario.core.scenario_settings import ScenarioSettings


class ScenarioReadinessChecker:
    """
    Says whether a run can start, and why not.

    Launch makes the same checks, so a run that is ready starts unless something changes in between. Nothing here
    loads a dataset, saves anything, or calls a model.
    """

    def __init__(
        self,
        *,
        scenario_name: str,
        settings: ScenarioSettings,
        role_checker: _ScenarioRoleChecker,
        datasets: ScenarioDatasets,
        seed_group_selector: _AttackSeedGroupSelector,
        seed_group_checker: _AttackSeedGroupChecker,
    ) -> None:
        """
        Prepare the checks for one run.

        Args:
            scenario_name (str): The scenario's name, for the issues that no dataset owns.
            settings (ScenarioSettings): The run's settings.
            role_checker (_ScenarioRoleChecker): Checks the targets, scorers and techniques.
            datasets (ScenarioDatasets): Finds the datasets that aren't stored.
            seed_group_selector (_AttackSeedGroupSelector): Gets the seed groups the run attacks.
            seed_group_checker (_AttackSeedGroupChecker): Says what the run does with each seed group.
        """
        self._scenario_name = scenario_name
        self._settings = settings
        self._role_checker = role_checker
        self._datasets = datasets
        self._seed_group_selector = seed_group_selector
        self._seed_group_checker = seed_group_checker

    async def check_async(self) -> ScenarioReadiness:
        """
        Check the run in the order launch does, and stop where nothing more can be known.

        First the targets, scorers and techniques, then whether the datasets are stored, then the seed groups. A
        query is drawn to check it. The seed groups are discarded, and launch draws again.

        Returns:
            ScenarioReadiness: What fills each role, and every problem that keeps the run from starting.
        """
        readiness = await asyncio.to_thread(self.check_roles)
        if readiness.issues:
            return readiness
        try:
            readiness.missing_datasets = await self._datasets.find_missing_async()
            if readiness.missing_datasets:
                return readiness
            if not isinstance(self._settings.seed_groups, SeedGroupQuery):
                readiness.seed_group_issues = await self.check_seed_groups_async(self._settings.seed_groups)
            await self._seed_group_selector.select_async(for_launch=False)
        except ValueError as error:
            readiness.add_issue(
                role="datasets",
                component=getattr(error, "dataset_name", None) or self._scenario_name,
                reason=str(error),
                remediation="Select datasets, techniques and an objective target that can run together.",
            )
        readiness.seed_group_draw = self._seed_group_selector.draw_report
        return readiness

    async def check_seed_groups_async(self, seed_groups: Sequence[AttackSeedGroup]) -> list[SeedGroupIssue]:
        """
        Say what the run does with each seed group of a list, for the user to see beside it.

        Whether the run can start with the list is for ``check_async`` to say.

        Args:
            seed_groups (Sequence[AttackSeedGroup]): The seed groups.

        Returns:
            list[SeedGroupIssue]: The seed groups that are rejected, skipped or changed, by position.
        """
        return await asyncio.to_thread(self._seed_group_checker.get_issues, seed_groups)

    def check_roles(self) -> ScenarioReadiness:
        """
        Check the run's targets, scorers and techniques, without reading its datasets.

        Returns:
            ScenarioReadiness: What fills each role, and every problem with one.
        """
        return self._role_checker.check()

    def require_roles(self) -> list[ScenarioRoleBinding]:
        """
        Refuse a run whose targets, scorers or techniques can't be used, before anything is loaded or saved.

        Returns:
            list[ScenarioRoleBinding]: What fills each role.

        Raises:
            ScenarioConfigurationError: If the run can't start, with every reason.
        """
        readiness = self.check_roles()
        if readiness.issues:
            raise ScenarioConfigurationError(issues=readiness.issues)
        return readiness.bindings
