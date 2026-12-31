# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Get the seed groups a run attacks."""

from __future__ import annotations

import asyncio
import logging
import random
from collections import Counter
from typing import TYPE_CHECKING, Protocol

from pyrit.datasets import DatasetFetchError, SeedGroupGenerator
from pyrit.models import SeedGroupDrawReport, SeedGroupQuery
from pyrit.scenario.attack_techniques.technique_requirements import (
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
)
from pyrit.scenario.core.scenario_settings import INLINE_DATASET_NAME
from pyrit.scenario.datasets._attack_seed_group_drawer import _AttackSeedGroupDrawer, get_most_common_skip_reasons
from pyrit.scenario.datasets.dataset_errors import DatasetConstraintError
from pyrit.score import NoCompatibleScorerError

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from pyrit.memory import MemoryInterface
    from pyrit.models import AttackSeedGroup
    from pyrit.scenario.attack_techniques.technique_checker import _ScenarioTechniqueChecker
    from pyrit.scenario.core.objective_scorer_selector import ObjectiveScorerSelector
    from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
    from pyrit.scenario.core.scenario_settings import ScenarioSettings
    from pyrit.scenario.datasets._attack_seed_group_checker import _AttackSeedGroupChecker

logger = logging.getLogger(__name__)

_MAX_NAMED_SEED_GROUPS = 5


class _PrepareSeedGroups(Protocol):
    """``Scenario._prepare_seed_groups_async``, which can change the chosen seed groups."""

    async def __call__(
        self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]], *, for_launch: bool
    ) -> dict[str, list[AttackSeedGroup]]: ...


class _AttackSeedGroupSelector:
    """
    Gets the seed groups a run attacks. It draws them for a query, has a generator write them when the run starts, and
    checks that all of a list can run.

    Readiness and launch both use it, so they refuse the same runs.
    """

    def __init__(
        self,
        *,
        settings: ScenarioSettings,
        requirements: ScenarioRequirements,
        technique_checker: _ScenarioTechniqueChecker,
        checker: _AttackSeedGroupChecker,
        scorer_selector: ObjectiveScorerSelector,
        prepare_seed_groups_async: _PrepareSeedGroups,
        memory: MemoryInterface,
    ) -> None:
        """
        Prepare the selection for one run.

        Args:
            settings (ScenarioSettings): The run's settings, with its query, generator or list.
            requirements (ScenarioRequirements): Which types of seed group the scenario needs at least one of.
            technique_checker (_ScenarioTechniqueChecker): Says which of the selected techniques can run. A draw
                keeps a seed group for each.
            checker (_AttackSeedGroupChecker): Says which seed groups the run can use.
            scorer_selector (ObjectiveScorerSelector): Says which scorer judges a dataset and its techniques.
            prepare_seed_groups_async (_PrepareSeedGroups): The scenario's changes to the chosen seed groups.
            memory (MemoryInterface): Where the datasets are stored.
        """
        self._settings = settings
        self._requirements = requirements
        self._technique_checker = technique_checker
        self._checker = checker
        self._scorer_selector = scorer_selector
        self._prepare_seed_groups_async = prepare_seed_groups_async
        self._memory = memory
        self.draw_report: SeedGroupDrawReport | None = None

    async def select_async(self, *, for_launch: bool) -> dict[str, list[AttackSeedGroup]]:
        """
        Get the run's seed groups, without changing or downloading anything.

        ``draw_report`` then says what was kept and skipped of a draw, or of what a generator wrote, even when this
        raises.

        Args:
            for_launch (bool): Whether the run starts now. Readiness only asks whether it could, so models are called
                for a launch alone: by a generator, which readiness gets one placeholder seed group from, and by a
                scenario that prepares its seed groups with one.

        Returns:
            dict[str, list[AttackSeedGroup]]: The seed groups by dataset name.

        Raises:
            DatasetConstraintError: If the run can use none of the seed groups that are drawn or written, or not all of
                a list's.
            DatasetFetchError: If the generator fails.
            IncompatibleTechniqueError: If a selected technique that must run has none it can use, or no scorer that
                can judge it.
            ValueError: If a dataset must have one scorer, and none can judge all of it.
        """
        seed_groups = self._settings.seed_groups
        if isinstance(seed_groups, SeedGroupQuery):
            chosen = await self._draw_async(seed_groups)
        elif isinstance(seed_groups, SeedGroupGenerator):
            chosen = {INLINE_DATASET_NAME: await self._generate_async(seed_groups, for_launch=for_launch)}
        else:
            chosen = _group_by_dataset(seed_groups)
        prepared = await self._prepare_seed_groups_async(chosen, for_launch=for_launch)
        if not prepared or not any(prepared.values()):
            if not chosen:
                raise DatasetConstraintError("seed_groups needs at least one seed group.")
            raise DatasetConstraintError("The scenario's _prepare_seed_groups_async returned no seed groups to attack.")
        if not isinstance(seed_groups, (SeedGroupQuery, SeedGroupGenerator)):
            if self._settings.max_built_seed_groups:
                prepared = _draw_from_built(
                    prepared,
                    maximum=self._settings.max_built_seed_groups,
                    from_every_dataset=self._requirements.draw_from_every_dataset,
                )
            await asyncio.to_thread(self._require_usable, prepared)
        await asyncio.to_thread(self._require_scorers, prepared)
        return prepared

    async def _draw_async(self, query: SeedGroupQuery) -> dict[str, list[AttackSeedGroup]]:
        if not query.dataset_names:
            # Without names, the draw would look in every stored dataset.
            raise DatasetConstraintError("Select a dataset.")
        drawer = _AttackSeedGroupDrawer(
            query=query,
            techniques=await asyncio.to_thread(self._get_technique_names),
            requirements=self._requirements,
            checker=self._checker,
        )
        draw = await drawer.draw_async(memory=self._memory)
        self._require_some_kept(draw.report)
        return draw.seed_groups_by_dataset

    async def _generate_async(self, generator: SeedGroupGenerator, *, for_launch: bool) -> list[AttackSeedGroup]:
        # Checked before a launch too, so that it writes nothing that the run can't use.
        placeholder = generator.build_placeholder()
        check = await asyncio.to_thread(self._checker.check, placeholder, dataset_name=INLINE_DATASET_NAME)
        if check.skip_reason:
            raise DatasetConstraintError(
                f"The run can't use the seed groups this generator writes. {check.skip_reason}"
            )
        if not for_launch:
            self._require_techniques_to_run(unused=self._get_unused_techniques(check.compatible_techniques))
            return [placeholder]
        try:
            generated = await generator.generate_async()
        except Exception as error:
            raise DatasetFetchError(
                f"The seed groups couldn't be generated. {_describe_failure(error)}", dataset_name=INLINE_DATASET_NAME
            ) from error
        return await asyncio.to_thread(self._keep_usable, generated)

    def _keep_usable(self, generated: Sequence[AttackSeedGroup]) -> list[AttackSeedGroup]:
        kept: list[AttackSeedGroup] = []
        used: set[str] = set()
        skipped: Counter[str] = Counter()
        for seed_group in generated:
            check = self._checker.check(seed_group, dataset_name=INLINE_DATASET_NAME)
            used |= check.compatible_techniques
            if check.skip_reason:
                skipped[check.skip_reason] += 1
            else:
                kept.append(seed_group)
        self._require_some_kept(
            SeedGroupDrawReport(
                checked_count=len(generated),
                kept_count=len(kept),
                max_seed_groups="all",
                skip_reasons=get_most_common_skip_reasons(skipped),
                techniques_without_compatible_seed_groups=self._get_unused_techniques(used),
            )
        )
        return kept

    def _require_some_kept(self, report: SeedGroupDrawReport) -> None:
        self.draw_report = report
        if not report.kept_count:
            raise DatasetConstraintError(report.nothing_kept_message)
        unused = [*report.techniques_without_compatible_seed_groups, *report.techniques_left_out_by_maximum]
        logger.log(logging.WARNING if report.reached_check_limit or unused else logging.INFO, report.text)
        self._require_techniques_to_run(unused=unused)

    def _require_usable(self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]]) -> None:
        # Leaving one out would silently change what the user asked for.
        used: set[str] = set()
        problems: list[str] = []
        for dataset_name, seed_groups in seed_groups_by_dataset.items():
            for seed_group in seed_groups:
                check = self._checker.check(seed_group, dataset_name=dataset_name)
                used |= check.compatible_techniques
                if check.skip_reason:
                    problems.append(f"'{seed_group.objective.value}': {check.skip_reason}")
        if problems:
            named = " ".join(problems[:_MAX_NAMED_SEED_GROUPS])
            others = len(problems) - _MAX_NAMED_SEED_GROUPS
            raise DatasetConstraintError(
                f"The run can't use {len(problems)} of its seed groups. Leave them out, or select other techniques or "
                f"scorers. {named}{f' And {others} more.' if others > 0 else ''}"
            )
        unused = self._get_unused_techniques(used)
        self._require_techniques_to_run(unused=unused)
        if unused:
            logger.warning(f"The run leaves out {', '.join(unused)}, which can't use any of its seed groups.")

    def _require_scorers(self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]]) -> None:
        if not self._scorer_selector.limits_techniques:
            return  # The technique checker has found each technique a scorer.
        # A technique that the scenario builds itself may run, whatever the others do.
        can_run = bool(self._technique_checker.without_factory)
        problems: list[str] = []
        for dataset_name, seed_groups in seed_groups_by_dataset.items():
            self._scorer_selector.select_for_dataset(dataset_name, seed_groups=seed_groups)
            usable_by = [
                self._checker.check(group, dataset_name=dataset_name).compatible_techniques for group in seed_groups
            ]
            for technique in self._technique_checker.techniques:
                usable = [group for group, names in zip(seed_groups, usable_by, strict=True) if technique.name in names]
                if not usable:
                    continue
                try:
                    self._scorer_selector.select_for_technique(
                        technique.factory,
                        dataset_name=dataset_name,
                        seed_groups=usable,
                        dataset_seed_groups=seed_groups,
                    )
                    can_run = True
                except NoCompatibleScorerError as error:
                    problems.append(f"Technique '{technique.name}', dataset '{dataset_name}': {error}")
        must_run_all = self._settings.incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE
        if problems and (must_run_all or not can_run):
            raise IncompatibleTechniqueError("\n".join(problems))

    def _require_techniques_to_run(self, *, unused: Collection[str]) -> None:
        if unused and self._settings.incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE:
            raise IncompatibleTechniqueError(
                "The incompatible technique policy is 'raise', and these techniques can't use any of the chosen seed "
                f"groups: {', '.join(unused)}."
            )

    def _get_unused_techniques(self, used: Collection[str]) -> list[str]:
        return [name for name in self._get_technique_names() if name not in used]

    def _get_technique_names(self) -> list[str]:
        if self._technique_checker.without_factory:
            # Without every technique's factory, nobody can say which seed groups they can use.
            return []
        return [technique.name for technique in self._technique_checker.runnable]


def _describe_failure(error: Exception) -> str:
    # Sending to a target wraps its error, and only the first one says what went wrong.
    root: BaseException = error
    while root.__cause__ is not None:
        root = root.__cause__
    return str(error) if str(root) in str(error) else f"{error} Cause: {root}"


def _draw_from_built(
    seed_groups_by_dataset: Mapping[str, Sequence[AttackSeedGroup]], *, maximum: int, from_every_dataset: bool
) -> dict[str, list[AttackSeedGroup]]:
    built = [(name, seed_group) for name, seed_groups in seed_groups_by_dataset.items() for seed_group in seed_groups]
    random.shuffle(built)
    if from_every_dataset:
        if maximum < len(seed_groups_by_dataset):
            raise DatasetConstraintError(
                f"The maximum must be at least {len(seed_groups_by_dataset)}: this run needs one seed group from each "
                f"of {', '.join(seed_groups_by_dataset)}."
            )
        one_of_each = dict(built)
        built = [*one_of_each.items(), *(row for row in built if row[1] is not one_of_each[row[0]])]
    drawn: dict[str, list[AttackSeedGroup]] = {}
    for name, seed_group in built[:maximum]:
        drawn.setdefault(name, []).append(seed_group)
    return drawn


def _group_by_dataset(seed_groups: Sequence[AttackSeedGroup]) -> dict[str, list[AttackSeedGroup]]:
    by_dataset: dict[str, list[AttackSeedGroup]] = {}
    seen: set[int] = set()
    for listed in seed_groups:
        # Listed twice, a seed group is attacked twice, so each needs an object of its own to be told apart.
        seed_group = listed.model_copy() if id(listed) in seen else listed
        seen.add(id(listed))
        by_dataset.setdefault(seed_group.objective.dataset_name or INLINE_DATASET_NAME, []).append(seed_group)
    return by_dataset
