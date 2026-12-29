# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Check what a run does with each seed group."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pyrit.models import SeedGroupIssue, SeedGroupOutcome
from pyrit.scenario.attack_techniques.technique_requirements import (
    IncompatibleTechniquePolicy,
    _classify_seed_group,
    _SeedGroupClassification,
)
from pyrit.scenario.datasets.dataset_configuration import INLINE_DATASET_NAME
from pyrit.score import AmbiguousConditionError, ExpectationMismatchError

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from pyrit.models import AttackSeedGroup
    from pyrit.scenario.attack_techniques.technique_checker import ResolvedTechnique, _ScenarioTechniqueChecker
    from pyrit.scenario.core.objective_scorer_selector import ObjectiveScorerSelector
    from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
    from pyrit.scenario.core.scenario_settings import ScenarioSettings
    from pyrit.score import TrueFalseScorer

_BASELINE = "baseline"


@dataclass(frozen=True)
class _SeedGroupCheck:
    """
    What a run does with one seed group.

    Attributes:
        skip_reason (str | None): Why the run can't use it. None when it can.
        compatible_techniques (frozenset[str]): The selected techniques that can use it.
        outcomes (dict[str, _SeedGroupClassification]): Which techniques skip it or send it changed, and why. The
            baseline counts as one here.
    """

    skip_reason: str | None = None
    compatible_techniques: frozenset[str] = frozenset()
    outcomes: dict[str, _SeedGroupClassification] = field(default_factory=dict)


class _AttackSeedGroupChecker:
    """
    Says what a run does with a seed group: which techniques can use it, and why the others can't.

    The answer for one seed group never depends on the others.
    """

    def __init__(
        self,
        *,
        settings: ScenarioSettings,
        requirements: ScenarioRequirements,
        technique_checker: _ScenarioTechniqueChecker,
        scorer_selector: ObjectiveScorerSelector,
        get_own_scorers: Callable[[str], Sequence[TrueFalseScorer] | None],
    ) -> None:
        """
        Prepare the checks for one run.

        Args:
            settings (ScenarioSettings): The run's settings.
            requirements (ScenarioRequirements): What the scenario and its baseline need from a seed group.
            technique_checker (_ScenarioTechniqueChecker): Says which of the selected techniques can run.
            scorer_selector (ObjectiveScorerSelector): Says which of the run's scorers may judge a dataset.
            get_own_scorers (Callable[[str], Sequence[TrueFalseScorer] | None]): Returns the scorers the scenario judges
                a dataset with instead, given its name. None for the run's, and an empty one to not check any.
        """
        self._requirements = requirements
        self._technique_checker = technique_checker
        self._scorer_selector = scorer_selector
        self._get_own_scorers = get_own_scorers
        self._include_baseline = settings.include_baseline
        self._raises = settings.incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE

    def check(
        self, seed_group: AttackSeedGroup, *, dataset_name: str, must_check: Collection[str] | None = None
    ) -> _SeedGroupCheck:
        """
        Find what the run does with a seed group.

        Args:
            seed_group (AttackSeedGroup): The seed group.
            dataset_name (str): Its dataset.
            must_check (Collection[str] | None): The techniques that are always checked. The others are only checked
                until one can use the seed group, which saves most of the time in a large draw. None checks them all.

        Returns:
            _SeedGroupCheck: The answer.
        """
        if rejection := self._get_rejection(seed_group, dataset_name=dataset_name):
            return _SeedGroupCheck(skip_reason=rejection)
        usable_by: set[str] = set()
        outcomes: dict[str, _SeedGroupClassification] = {}
        for technique in self._technique_checker.techniques:
            is_optional = must_check is not None and technique.name not in must_check and not self._raises
            if not technique.receives_seed_group(seed_group) or (usable_by and is_optional):
                continue
            classification = self._check_technique(technique, seed_group=seed_group, dataset_name=dataset_name)
            if classification is not None:
                outcomes[technique.name] = classification
            if not _is_skip(classification):
                usable_by.add(technique.name)
        if self._include_baseline:
            classification = _classify_seed_group(
                seed_group=seed_group, requirements=self._requirements.baseline_seed_group
            )
            if classification is not None:
                outcomes[_BASELINE] = classification
        return _SeedGroupCheck(
            skip_reason=self._get_skip_reason(usable_by, outcomes=outcomes),
            compatible_techniques=frozenset(usable_by),
            outcomes=outcomes,
        )

    def get_issues(self, seed_groups: Sequence[AttackSeedGroup]) -> list[SeedGroupIssue]:
        """
        List each seed group the run rejects, and each one a technique or the baseline skips or changes.

        A rejected seed group keeps the run from starting, so it is reported as rejected whether the
        scenario's own rules refuse it or no selected technique can use it. Its reason gives the
        techniques' reasons, so their own marks are left out; the baseline's reason, which that reason
        leaves out, is kept.

        Args:
            seed_groups (Sequence[AttackSeedGroup]): The seed groups.

        Returns:
            list[SeedGroupIssue]: The issues, which name each seed group by its position.
        """
        issues: list[SeedGroupIssue] = []
        for index, seed_group in enumerate(seed_groups):
            check = self.check(seed_group, dataset_name=seed_group.objective.dataset_name or INLINE_DATASET_NAME)
            said: set[str] = set()
            if check.skip_reason:
                issues.append(
                    SeedGroupIssue(
                        index=index, technique=None, outcome=SeedGroupOutcome.REJECTED, reason=check.skip_reason
                    )
                )
                said = {name for name, outcome in check.outcomes.items() if _is_skip(outcome) and name != _BASELINE}
                baseline = check.outcomes.get(_BASELINE)
                if baseline is not None and " ".join(baseline.reason.split()) == check.skip_reason:
                    said.add(_BASELINE)
            issues.extend(
                SeedGroupIssue(
                    index=index, technique=name, outcome=classification.outcome, reason=classification.reason
                )
                for name, classification in check.outcomes.items()
                if name not in said
            )
        return issues

    def _get_rejection(self, seed_group: AttackSeedGroup, *, dataset_name: str) -> str:
        # Why nothing can use the seed group, whichever technique sends it.
        if errors := self._requirements.seed_group.check(seed_group=seed_group):
            return f"The scenario can't use it. {' '.join(errors)}"
        if errors := self._get_simulated_conversation_errors(seed_group, dataset_name=dataset_name):
            return f"An adversarial chat has to write its simulated conversation. {' '.join(errors)}"
        if self._technique_checker.without_factory:
            # The scenario builds those techniques itself, so it may also change what an objective expects.
            return ""
        # The run's scorers come first, because a scenario may make its own ones together with the default.
        scorers: Sequence[TrueFalseScorer] = self._scorer_selector.get_scorers_for_dataset(dataset_name)
        own_scorers = self._get_own_scorers(dataset_name)
        reasons: list[str] = []
        for scorer in scorers if own_scorers is None else own_scorers:
            try:
                scorer.prepare_expectation(expectation=seed_group.scoring_expectation)
            except (AmbiguousConditionError, ExpectationMismatchError) as error:
                reasons.append(str(error))
            else:
                return ""
        return " ".join(dict.fromkeys(reasons))

    def _get_simulated_conversation_errors(self, seed_group: AttackSeedGroup, *, dataset_name: str) -> list[str]:
        simulation = seed_group.simulated_conversation_config
        if simulation is None:
            return []
        # A technique or baseline with a classification skips the seed group, or sends only its objective.
        is_sent = any(
            self._check_technique(technique, seed_group=seed_group, dataset_name=dataset_name) is None
            for technique in self._technique_checker.techniques_to_build
            if technique.factory.adversarial_chat is None and technique.receives_seed_group(seed_group)
        )
        if self._include_baseline:
            is_sent = is_sent or not self._requirements.baseline_seed_group.check(seed_group=seed_group)
        if not is_sent and not self._technique_checker.without_factory:
            return []
        return self._technique_checker.get_simulated_conversation_errors(simulation)

    def _check_technique(
        self, technique: ResolvedTechnique, *, seed_group: AttackSeedGroup, dataset_name: str
    ) -> _SeedGroupClassification | None:
        if mismatch := self._technique_checker.get_mismatch(technique, dataset_name=dataset_name):
            return _SeedGroupClassification(outcome=SeedGroupOutcome.SKIPPED, reason=mismatch)
        return _classify_seed_group(
            seed_group=seed_group,
            requirements=technique.requirements.seed_group,
            seed_technique=technique.factory.seed_technique,
            validate_group=technique.seed_group_validator,
        )

    def _get_skip_reason(
        self, usable_by: Collection[str], *, outcomes: Mapping[str, _SeedGroupClassification]
    ) -> str | None:
        if self._technique_checker.without_factory:
            return None
        skips = {name: " ".join(outcome.reason.split()) for name, outcome in outcomes.items() if _is_skip(outcome)}
        baseline_skip = skips.pop(_BASELINE, None)
        if not self._technique_checker.techniques:
            return baseline_skip if self._include_baseline else "No technique is selected and the baseline is off."
        if not usable_by:
            return f"No selected technique can use it. {_describe_skips(skips)}".strip()
        if skips and self._raises:
            names = ", ".join(skips)
            return f"The incompatible technique policy is 'raise', and {names} can't use it. {_describe_skips(skips)}"
        return None


def _is_skip(classification: _SeedGroupClassification | None) -> bool:
    return classification is not None and classification.outcome is SeedGroupOutcome.SKIPPED


def _describe_skips(reasons_by_technique: Mapping[str, str]) -> str:
    # The techniques are only named when their reasons differ.
    names_by_reason: dict[str, list[str]] = {}
    for name, reason in reasons_by_technique.items():
        names_by_reason.setdefault(reason, []).append(name)
    if len(names_by_reason) == 1:
        return next(iter(names_by_reason))
    return " ".join(f"{', '.join(names)}: {reason}" for reason, names in names_by_reason.items())
