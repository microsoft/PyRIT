# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Check the targets, scorers and techniques a run uses, without reading a dataset."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from pyrit.models.scenario_readiness import ScenarioReadiness
from pyrit.scenario.core.scenario_target_defaults import (
    TargetRoleConfigurationError,
    validate_default_adversarial_target,
)
from pyrit.scenario.core.technique_requirements import IncompatibleTechniquePolicy, describe_target_incompatibility
from pyrit.score import CompatibleScorers

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.core.objective_scorer_selector import ObjectiveScorerSelector
    from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
    from pyrit.scenario.core.scenario_settings import ScenarioSettings
    from pyrit.scenario.core.technique_selector import ResolvedTechnique, _ScenarioTechniqueSelector


class _AddRoleChecks(Protocol):
    def __call__(self, readiness: ScenarioReadiness, *, techniques: Sequence[ResolvedTechnique]) -> None: ...


class _ScenarioRoleChecker:
    """
    Checks the targets, scorers and techniques a run uses. ``ScenarioReadinessChecker`` adds the datasets.

    It is a class of its own because it reads no dataset: a scenario that loads its datasets first checks that the run
    could start once they are there, which readiness can't say yet.

    It also records what fills each role, as bindings. They are saved with a run, so that a resumed one uses the same.
    """

    def __init__(
        self,
        *,
        scenario_name: str,
        settings: ScenarioSettings,
        requirements: ScenarioRequirements,
        techniques: _ScenarioTechniqueSelector,
        scorers: ObjectiveScorerSelector,
        uses_default_build: bool,
        add_role_checks: _AddRoleChecks,
    ) -> None:
        """
        Prepare the checks for one run.

        Args:
            scenario_name (str): The scenario's name, for the issues that no part of the run owns.
            settings (ScenarioSettings): The run's settings.
            requirements (ScenarioRequirements): What the scenario needs from each role.
            techniques (_ScenarioTechniqueSelector): The selected techniques.
            scorers (ObjectiveScorerSelector): The run's objective scorers.
            uses_default_build (bool): Whether ``Scenario`` builds the attacks. It needs a factory for each technique.
            add_role_checks (_AddRoleChecks): Checks the roles
                only this scenario has, given the techniques the run is built with.
        """
        self._scenario_name = scenario_name
        self._settings = settings
        self._requirements = requirements
        self._techniques = techniques
        self._scorers = scorers
        self._uses_default_build = uses_default_build
        self._dataset_names = settings.judged_dataset_names
        self._add_role_checks = add_role_checks

    def check(self) -> ScenarioReadiness:
        """
        Check every role.

        Returns:
            ScenarioReadiness: The bindings, and an issue for each problem that keeps the run from starting.
        """
        readiness = ScenarioReadiness()
        self._check_objective_target(readiness)
        # The objective scorer comes before the techniques, because whether a technique can run depends on it.
        self._check_objective_scorer(readiness)
        self._check_techniques(readiness)
        self._check_adversarial_chats(readiness)
        self._add_role_checks(readiness, techniques=self._techniques.techniques_to_build)
        return readiness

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

    def _check_techniques(self, readiness: ScenarioReadiness) -> None:
        for reason in self._requirements.check_techniques(selected=self._settings.technique_names):
            readiness.add_issue(
                role="configuration",
                component=self._scenario_name,
                reason=reason,
                remediation="Select every technique this scenario requires.",
            )
        for name in self._techniques.without_factory if self._uses_default_build else ():
            readiness.add_issue(
                role="configuration",
                component=name,
                reason=f"Nothing builds the technique '{name}': no registered technique has that name.",
                remediation=(
                    "Correct the name, or register the technique. PyRIT's own need await TechniqueInitializer()"
                    ".initialize_async() from pyrit.setup.initializers.techniques, and a scenario returns its own from "
                    "_get_technique_factories."
                ),
            )
        for name in self._settings.technique_names:
            for index, converter in enumerate(self._settings.technique_converters.get(name, ())):
                readiness.add_binding(
                    role=f"converter:{name}:{index}", component=name, identifier=converter.get_identifier()
                )
        # A run skips the techniques that can't run, unless it must raise for them or none is left.
        raises = self._settings.incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE
        must_run = raises or not (self._techniques.runnable or self._techniques.without_factory)
        for technique in self._techniques.techniques:
            readiness.add_binding(
                role=f"technique:{technique.name}",
                component=technique.name,
                identifier=self._techniques.factories[technique.name].get_identifier(),
            )
            if must_run:
                self._report_mismatches(readiness, technique=technique)

    def _report_mismatches(self, readiness: ScenarioReadiness, *, technique: ResolvedTechnique) -> None:
        if errors := self._techniques.get_target_errors(technique):
            readiness.add_issue(
                role="objective_target",
                component=technique.name,
                reason=describe_target_incompatibility(technique_name=technique.name, errors=errors),
                remediation="Select a compatible target or technique.",
            )
            return
        datasets_by_reason: dict[str, list[str]] = {}
        for name in self._dataset_names:
            if reason := self._techniques.get_mismatch(technique, dataset_name=name):
                datasets_by_reason.setdefault(reason, []).append(f"'{name}'")
        for reason, names in datasets_by_reason.items():
            readiness.add_issue(
                role="objective_scorer",
                component=technique.name,
                reason=f"No objective scorer can judge technique '{technique.name}' in {', '.join(names)}: {reason}",
                remediation="Select a scorer that meets this technique's needs, other techniques, or other datasets.",
            )

    def _check_objective_scorer(self, readiness: ScenarioReadiness) -> None:
        try:
            scorer = self._scorers.scorer
        except ValueError as error:
            readiness.add_issue(
                role="scoring_target" if isinstance(error, TargetRoleConfigurationError) else "objective_scorer",
                component=self._scenario_name,
                reason=str(error),
                remediation="Select an objective scorer, or register a default one.",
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
        for name in self._dataset_names:
            try:
                self._scorers.select_for_dataset(name)
            except ValueError as error:
                readiness.add_issue(
                    role="objective_scorer",
                    component=name,
                    reason=str(error),
                    remediation="Select an objective scorer that can judge this dataset, or other datasets.",
                )

    def _check_adversarial_chats(self, readiness: ScenarioReadiness) -> None:
        techniques = self._techniques.techniques_to_build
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
            chat = self._techniques.adversarial_chat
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
