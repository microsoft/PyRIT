# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Say whether a run can start, and why not."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Protocol

from pyrit.datasets import SeedGroupGenerator
from pyrit.models import SeedGroupQuery
from pyrit.models.scenario_readiness import ScenarioConfigurationError, ScenarioReadiness, ScenarioRoleBinding
from pyrit.scenario.attack_techniques.technique_requirements import (
    IncompatibleTechniquePolicy,
    describe_target_incompatibility,
)
from pyrit.scenario.core.scenario_target_defaults import (
    TargetRoleConfigurationError,
    validate_default_adversarial_target,
)
from pyrit.score import CompatibleScorers

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.models import AttackSeedGroup, SeedGroupIssue
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.attack_techniques.technique_checker import ResolvedTechnique, _ScenarioTechniqueChecker
    from pyrit.scenario.core.objective_scorer_selector import ObjectiveScorerSelector
    from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
    from pyrit.scenario.core.scenario_settings import ScenarioSettings
    from pyrit.scenario.datasets._attack_seed_group_checker import _AttackSeedGroupChecker
    from pyrit.scenario.datasets._attack_seed_group_selector import _AttackSeedGroupSelector
    from pyrit.scenario.datasets.scenario_datasets import ScenarioDatasets


class _AddTargetAndScorerChecks(Protocol):
    def __call__(self, readiness: ScenarioReadiness, *, techniques: Sequence[ResolvedTechnique]) -> None: ...


class ScenarioReadinessChecker:
    """
    Says whether a run can start, and why not.

    Launch makes the same checks, so a run that is ready starts unless something changes in between. Nothing here
    loads a dataset, saves anything, or calls a model.

    It also records which targets, scorers, techniques and converters the run uses, as bindings. They are saved with a
    run, so that a resumed one uses the same.
    """

    def __init__(
        self,
        *,
        scenario_name: str,
        settings: ScenarioSettings,
        requirements: ScenarioRequirements,
        technique_checker: _ScenarioTechniqueChecker,
        scorer_selector: ObjectiveScorerSelector,
        uses_default_build: bool,
        takes_objective_scorer: bool,
        add_target_and_scorer_checks: _AddTargetAndScorerChecks,
        datasets: ScenarioDatasets,
        seed_group_selector: _AttackSeedGroupSelector,
        seed_group_checker: _AttackSeedGroupChecker,
    ) -> None:
        """
        Prepare the checks for one run.

        Args:
            scenario_name (str): The scenario's name, for the issues that no part of the run owns.
            settings (ScenarioSettings): The run's settings.
            requirements (ScenarioRequirements): What the scenario needs.
            technique_checker (_ScenarioTechniqueChecker): Says which of the selected techniques can run.
            scorer_selector (ObjectiveScorerSelector): Holds the run's scorer or pool, and says which datasets it
                can judge.
            uses_default_build (bool): Whether ``Scenario`` builds the attacks. It needs a factory for each technique.
            takes_objective_scorer (bool): Whether a run can choose its objective scorer.
            add_target_and_scorer_checks (_AddTargetAndScorerChecks): Checks the targets and scorers only this
                scenario has, given the techniques the run is built with.
            datasets (ScenarioDatasets): Finds the datasets that aren't stored.
            seed_group_selector (_AttackSeedGroupSelector): Gets the seed groups the run attacks.
            seed_group_checker (_AttackSeedGroupChecker): Says what the run does with each seed group.
        """
        self._scenario_name = scenario_name
        self._settings = settings
        self._requirements = requirements
        self._technique_checker = technique_checker
        self._scorer_selector = scorer_selector
        self._uses_default_build = uses_default_build
        self._takes_objective_scorer = takes_objective_scorer
        self._add_target_and_scorer_checks = add_target_and_scorer_checks
        self._datasets = datasets
        self._seed_group_selector = seed_group_selector
        self._seed_group_checker = seed_group_checker
        self._judged_dataset_names = settings.judged_dataset_names

    async def check_async(self) -> ScenarioReadiness:
        """
        Check the run in the order launch does, and stop where nothing more can be known.

        First the targets, scorers and techniques, then whether the datasets are stored, then the seed groups. A
        query is drawn to check it. The seed groups are discarded, and launch draws again. A generator isn't run: one
        seed group like those it writes is checked instead.

        Returns:
            ScenarioReadiness: What the run uses, and every problem that keeps the run from starting.
        """
        readiness = await asyncio.to_thread(self.check_targets_and_scorers)
        if readiness.issues:
            return readiness
        try:
            readiness.missing_datasets = await self._datasets.find_missing_async()
            if readiness.missing_datasets:
                return readiness
            seed_groups = self._settings.seed_groups
            if isinstance(seed_groups, SeedGroupGenerator):
                seed_groups = [seed_groups.build_placeholder()]
            if not isinstance(seed_groups, SeedGroupQuery):
                readiness.seed_group_issues = await self.check_seed_groups_async(seed_groups)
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

    def check_targets_and_scorers(self, *, resuming: bool = False) -> ScenarioReadiness:
        """
        Check the run's targets, scorers and techniques, without reading its datasets.

        Args:
            resuming (bool): Whether the run has its seed groups already, so its generator doesn't write any.

        Returns:
            ScenarioReadiness: What the run uses, and every problem with it.
        """
        readiness = ScenarioReadiness()
        self._check_objective_target(readiness)
        # The objective scorer comes before the techniques, because whether a technique can run depends on it.
        self._check_objective_scorer(readiness)
        self._check_techniques(readiness)
        self._check_adversarial_chats(readiness)
        if not resuming:
            self._check_generator(readiness)
        self._add_target_and_scorer_checks(readiness, techniques=self._technique_checker.techniques_to_build)
        return readiness

    def require_targets_and_scorers(self, *, resuming: bool = False) -> list[ScenarioRoleBinding]:
        """
        Refuse a run whose targets, scorers or techniques can't be used, before anything is loaded or saved.

        Args:
            resuming (bool): Whether the run has its seed groups already, so its generator doesn't write any.

        Returns:
            list[ScenarioRoleBinding]: What the run uses.

        Raises:
            ScenarioConfigurationError: If the run can't start, with every reason.
        """
        readiness = self.check_targets_and_scorers(resuming=resuming)
        if readiness.issues:
            raise ScenarioConfigurationError(issues=readiness.issues)
        return readiness.bindings

    def _check_objective_target(self, readiness: ScenarioReadiness) -> None:
        target = self._settings.objective_target
        if target is None:
            readiness.add_issue(
                role="objective_target",
                component=self._scenario_name,
                reason="objective_target is required; no target selected.",
                remediation="Create and select the target to scan.",
            )
            return
        readiness.add_binding(
            role="objective_target", component=self._scenario_name, identifier=target.get_identifier()
        )
        for reason in self._requirements.objective_target.check(target=target):
            readiness.add_issue(
                role="objective_target",
                component=self._scenario_name,
                reason=reason,
                remediation="Select an objective target with the required capabilities.",
            )

    def _check_objective_scorer(self, readiness: ScenarioReadiness) -> None:
        try:
            scorer = self._scorer_selector.scorer_or_pool
        except ValueError as error:
            readiness.add_issue(
                role="scoring_target" if isinstance(error, TargetRoleConfigurationError) else "objective_scorer",
                component=self._scenario_name,
                reason=str(error),
                remediation=(
                    "Select an objective scorer, or register a default one."
                    if self._takes_objective_scorer or not isinstance(error, TargetRoleConfigurationError)
                    else "Select a scoring target, or register an 'objective_scorer_chat' target."
                ),
            )
            return
        if isinstance(scorer, CompatibleScorers):
            unmet = self._bind_candidates(readiness, scorers=scorer)
        else:
            readiness.add_binding(
                role="objective_scorer", component=self._scenario_name, identifier=scorer.get_identifier()
            )
            unmet = self._requirements.objective_scorer.check(scorer=scorer)
        for reason in unmet:
            readiness.add_issue(
                role="objective_scorer",
                component=self._scenario_name,
                reason=reason,
                remediation="Select an objective scorer that meets this scenario's requirements.",
            )
        if not unmet:
            self._check_datasets_can_be_judged(readiness)

    def _bind_candidates(self, readiness: ScenarioReadiness, *, scorers: CompatibleScorers) -> list[str]:
        unmet: list[str] = []
        for index, candidate in enumerate(scorers.candidates):
            readiness.add_binding(
                role=f"objective_scorer_candidate:{index}",
                component=candidate.evaluation or self._scenario_name,
                identifier=candidate.scorer.get_identifier(),
            )
            reasons = self._requirements.objective_scorer.check(scorer=candidate.scorer)
            unmet.extend(f"Candidate #{index} {candidate.label}: {reason}" for reason in reasons)
        return unmet

    def _check_datasets_can_be_judged(self, readiness: ScenarioReadiness) -> None:
        for name in self._judged_dataset_names:
            try:
                self._scorer_selector.select_for_dataset(name)
            except ValueError as error:
                readiness.add_issue(
                    role="objective_scorer",
                    component=name,
                    reason=str(error),
                    remediation="Select an objective scorer that can judge this dataset, or other datasets.",
                )

    def _check_generator(self, readiness: ScenarioReadiness) -> None:
        generator = self._settings.seed_groups
        if not isinstance(generator, SeedGroupGenerator):
            return
        if unsupported_reason := generator.find_unsupported_reason(self._requirements.seed_group):
            readiness.add_issue(
                role="datasets",
                component=self._scenario_name,
                reason=unsupported_reason,
                remediation="Select other seed groups, or another scenario.",
            )
            return
        for reason in generator.check_settings():
            readiness.add_issue(
                role="datasets",
                component=self._scenario_name,
                reason=reason,
                remediation="Change the settings of what writes the seed groups.",
            )
        if any(issue.role == "adversarial_target" for issue in readiness.issues):
            return  # It may be the target that writes, and then this would say the same again.
        for reason in generator.check_targets():
            readiness.add_issue(
                role="generation_target",
                component=self._scenario_name,
                reason=reason,
                remediation="Select a target that can write them, or register a multi-turn 'adversarial_chat' target.",
            )

    def _check_techniques(self, readiness: ScenarioReadiness) -> None:
        for reason in self._requirements.check_techniques(selected=self._settings.technique_names):
            readiness.add_issue(
                role="configuration",
                component=self._scenario_name,
                reason=reason,
                remediation="Select every technique this scenario requires.",
            )
        for name in self._technique_checker.without_factory if self._uses_default_build else ():
            readiness.add_issue(
                role="configuration",
                component=name,
                reason=f"Nothing builds the technique '{name}': no registered technique has that name.",
                remediation=(
                    "Correct the name, register the technique (for PyRIT's own, await TechniqueInitializer()"
                    ".initialize_async()), or return its factory from _get_technique_factories."
                ),
            )
        for name in self._settings.technique_names:
            for index, converter in enumerate(self._settings.technique_converters.get(name, ())):
                readiness.add_binding(
                    role=f"converter:{name}:{index}", component=name, identifier=converter.get_identifier()
                )
        # A run skips the techniques that can't run, unless it must raise for them or none is left.
        raises = self._settings.incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE
        must_run = raises or not (self._technique_checker.runnable or self._technique_checker.without_factory)
        for technique in self._technique_checker.techniques:
            readiness.add_binding(
                role=f"technique:{technique.name}",
                component=technique.name,
                identifier=self._technique_checker.factories[technique.name].get_identifier(),
            )
            if must_run:
                self._report_mismatches(readiness, technique=technique)

    def _report_mismatches(self, readiness: ScenarioReadiness, *, technique: ResolvedTechnique) -> None:
        if errors := self._technique_checker.get_target_errors(technique):
            readiness.add_issue(
                role="objective_target",
                component=technique.name,
                reason=describe_target_incompatibility(technique_name=technique.name, errors=errors),
                remediation="Select a compatible target or technique.",
            )
            return
        datasets_by_reason: dict[str, list[str]] = {}
        for name in self._judged_dataset_names:
            if reason := self._technique_checker.get_mismatch(technique, dataset_name=name):
                datasets_by_reason.setdefault(reason, []).append(f"'{name}'")
        for reason, names in datasets_by_reason.items():
            readiness.add_issue(
                role="objective_scorer",
                component=technique.name,
                reason=f"No objective scorer can judge technique '{technique.name}' in {', '.join(names)}: {reason}",
                remediation="Select a scorer that meets this technique's needs, other techniques, or other datasets.",
            )

    def _check_adversarial_chats(self, readiness: ScenarioReadiness) -> None:
        techniques = self._technique_checker.techniques_to_build
        for technique in techniques:
            chat = technique.factory.adversarial_chat
            if chat is not None and (errors := get_adversarial_chat_errors(chat, techniques=[technique])):
                readiness.add_issue(
                    role="adversarial_target",
                    component=technique.name,
                    reason="; ".join(errors),
                    remediation="Reconfigure this technique with a compatible adversarial target.",
                )
        try:
            chat = self._technique_checker.adversarial_chat
        except ValueError as error:
            readiness.add_issue(
                role="adversarial_target",
                component=self._scenario_name,
                reason=str(error),
                remediation="Create and select a multi-turn generation target, or register adversarial_chat.",
            )
            return
        if chat is None:
            return
        generates = isinstance(self._settings.seed_groups, SeedGroupGenerator)
        if generates and not self._technique_checker.needs_adversarial_chat:
            return  # It can only have written the seed groups, so a resumed run may have another one, or none.
        readiness.add_binding(
            role="adversarial_target", component=self._scenario_name, identifier=chat.get_identifier()
        )
        users = [technique for technique in techniques if technique.uses_default_adversarial_target]
        errors = [
            *self._requirements.adversarial_chat.check(target=chat),
            *get_adversarial_chat_errors(chat, techniques=users),
        ]
        for reason in dict.fromkeys(errors):
            readiness.add_issue(
                role="adversarial_target",
                component=self._scenario_name,
                reason=reason,
                remediation="Select a generation target compatible with the selected consumers.",
            )


def get_adversarial_chat_errors(chat: PromptTarget, *, techniques: Sequence[ResolvedTechnique]) -> list[str]:
    """
    Say why techniques can't generate their messages with a chat.

    Args:
        chat (PromptTarget): The adversarial chat.
        techniques (Sequence[ResolvedTechnique]): The techniques that use it.

    Returns:
        list[str]: The reasons, each once.
    """
    try:
        validate_default_adversarial_target(chat)
    except ValueError as error:
        return [str(error)]
    errors = [error for technique in techniques for error in technique.factory.check_adversarial_target(target=chat)]
    return list(dict.fromkeys(errors))
