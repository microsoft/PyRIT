# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Check which seed groups a run can use, for launch, readiness, the draw, and the compatible-dataset listing."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from pyrit.models import SeedGroupIssue, SeedGroupOutcome
from pyrit.scenario.core.dataset_configuration import DatasetConstraintError
from pyrit.scenario.core.seed_group_draw import AttackSeedGroupCompatibility
from pyrit.scenario.core.technique_requirements import (
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
    classify_seed_group,
)
from pyrit.score import AmbiguousConditionError, ExpectationMismatchError

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    from pyrit.models import (
        AttackSeedGroup,
        AttackTechniqueSeedGroup,
        SeedDatasetGroupProfile,
        SeedGroupRequirements,
    )
    from pyrit.score import TrueFalseScorer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PopulationCoverage:
    """
    The selected seed groups that a run can use.

    Groups are identified by object ID: logical IDs can coincide when only metadata differs. A selected technique
    can use the ``technique_usable_ids``; ``usable_ids`` adds the ones that only the baseline can use.
    ``exclusion_reasons`` holds, for each dataset with groups that nothing can use, the
    ``describe_skips`` lines that say why, without the dataset's name.
    """

    technique_usable_ids: frozenset[int]
    usable_ids: frozenset[int]
    exclusion_reasons: dict[str, list[str]] = field(default_factory=dict)

    def keep_usable(self, population: dict[str, list[AttackSeedGroup]]) -> dict[str, list[AttackSeedGroup]]:
        """
        Leave out the groups that no selected technique or the baseline can use.

        Returns:
            dict[str, list[AttackSeedGroup]]: The remaining groups, keeping every dataset's key.
        """
        return {
            name: [group for group in groups if id(group) in self.usable_ids] for name, groups in population.items()
        }


@dataclass(frozen=True)
class GroupOutcome:
    """
    How a selected technique, the baseline, or the scenario itself treats one selected group.

    ``technique`` is None for the scenario's own seed-group rules, and ``outcome`` is None when the
    group runs unchanged. A technique the objective target can't run skips every group, so it has a single
    outcome without a group or dataset, which stands for all of them.
    """

    technique: str | None
    outcome: SeedGroupOutcome | None = None
    reason: str = ""
    dataset_name: str | None = None
    group: AttackSeedGroup | None = None


@dataclass(frozen=True)
class PopulationOutcomes:
    """Each selected group's outcome for every selected technique, and for the baseline when it runs."""

    techniques: list[GroupOutcome]
    baseline: list[GroupOutcome]


@dataclass(frozen=True)
class SeedGroupIssueReport:
    """
    The passed seed groups' issues, and the selected techniques the issues don't cover.

    ``unresolved_techniques`` names selected techniques that can't be resolved before the run is
    initialized, so the issues leave out what they do with each group.
    """

    issues: list[SeedGroupIssue]
    unresolved_techniques: list[str] = field(default_factory=list)


def validate_scenario_groups(
    *, population: dict[str, list[AttackSeedGroup]], requirements: SeedGroupRequirements
) -> None:
    """
    Reject malformed scenario data before sampling, regardless of technique policy.

    Raises:
        DatasetConstraintError: Naming the first group that fails the scenario contract, its dataset, and why.
            A population key need not be a dataset name, so the objective's dataset name is preferred.
    """
    for name, groups in population.items():
        for group in groups:
            errors = requirements.check(seed_group=group)
            if errors:
                dataset_name = group.objective.dataset_name or name
                raise DatasetConstraintError(
                    f"Dataset '{dataset_name}' has a seed group that doesn't meet the scenario's requirements "
                    f"('{group.objective.value}'). {' '.join(errors)}"
                )


def assess_technique_groups(
    *,
    name: str,
    population: dict[str, list[AttackSeedGroup]],
    requirements: SeedGroupRequirements,
    seed_technique: AttackTechniqueSeedGroup | None = None,
    validate_group: Callable[[AttackSeedGroup], None] | None = None,
) -> list[GroupOutcome]:
    """
    Run the same preparation and prompt-slot checks as execution, without constructing attacks.

    Returns:
        list[GroupOutcome]: One outcome per group, in population order.
    """
    outcomes: list[GroupOutcome] = []
    for dataset_name, groups in population.items():
        for group in groups:
            result = classify_seed_group(
                seed_group=group,
                requirements=requirements,
                seed_technique=seed_technique,
                validate_group=validate_group,
            )
            outcomes.append(
                GroupOutcome(
                    technique=name,
                    outcome=result.outcome if result is not None else None,
                    reason=result.reason if result is not None else "",
                    dataset_name=dataset_name,
                    group=group,
                )
            )
    return outcomes


def describe_skips(outcomes: Iterable[GroupOutcome]) -> list[str]:
    """
    Count skipped groups by technique, dataset, and reason, in first-seen order.

    Returns:
        list[str]: One line per technique, dataset, and reason. A technique the target can't run keeps its own reason.
    """
    counts: Counter[tuple[str | None, str | None, str]] = Counter(
        (outcome.technique, outcome.dataset_name, outcome.reason)
        for outcome in outcomes
        if outcome.outcome is SeedGroupOutcome.SKIPPED
    )
    return [
        reason if dataset_name is None else f"Dataset '{dataset_name}': '{technique}' skips {count} group(s): {reason}"
        for (technique, dataset_name, reason), count in counts.items()
    ]


@dataclass(frozen=True)
class ResolvedTechnique:
    """
    A selected technique, with everything that decides which seed groups it can use worked out for the run.

    Attributes:
        name (str): The technique.
        seed_group_requirements (SeedGroupRequirements): What it needs from a seed group.
        seed_technique (AttackTechniqueSeedGroup | None): The seed group it merges into each one.
        validate_seed_group (Callable[[AttackSeedGroup], None] | None): Its check that it can send a prepared
            seed group, which raises ``IncompatibleTechniqueError``.
        receives_seed_group (Callable[[AttackSeedGroup], bool] | None): Whether the scenario gives it a seed group.
            None means it gets every one.
        target_mismatch (str | None): Why the objective target can't run it, if it can't.
        scorer_mismatch_by_dataset (Mapping[str, str]): Why no objective scorer can judge it, for each dataset
            where none can.
    """

    name: str
    seed_group_requirements: SeedGroupRequirements
    seed_technique: AttackTechniqueSeedGroup | None = None
    validate_seed_group: Callable[[AttackSeedGroup], None] | None = None
    receives_seed_group: Callable[[AttackSeedGroup], bool] | None = None
    target_mismatch: str | None = None
    scorer_mismatch_by_dataset: Mapping[str, str] = field(default_factory=dict)

    def assess(self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]]) -> list[GroupOutcome]:
        """
        Find how the technique treats each seed group that the scenario gives it.

        Args:
            seed_groups_by_dataset (dict[str, list[AttackSeedGroup]]): The seed groups, by dataset.

        Returns:
            list[GroupOutcome]: The outcomes, in the seed groups' order.
        """
        receives = self.receives_seed_group
        if receives is not None:
            seed_groups_by_dataset = {
                name: [group for group in groups if receives(group)] for name, groups in seed_groups_by_dataset.items()
            }
        if self.target_mismatch is not None:
            skip = GroupOutcome(technique=self.name, outcome=SeedGroupOutcome.SKIPPED, reason=self.target_mismatch)
            if receives is None:
                return [skip]
            # It gets only some of the seed groups, so the skip covers only those.
            return [replace(skip, group=group) for groups in seed_groups_by_dataset.values() for group in groups]
        outcomes = assess_technique_groups(
            name=self.name,
            population=seed_groups_by_dataset,
            requirements=self.seed_group_requirements,
            seed_technique=self.seed_technique,
            validate_group=self.validate_seed_group,
        )
        return [self._skip_without_scorer(outcome) for outcome in outcomes]

    def _skip_without_scorer(self, outcome: GroupOutcome) -> GroupOutcome:
        reason = self.scorer_mismatch_by_dataset.get(outcome.dataset_name or "")
        if reason is None or outcome.outcome is SeedGroupOutcome.SKIPPED:
            return outcome
        return replace(outcome, outcome=SeedGroupOutcome.SKIPPED, reason=reason)


class AttackSeedGroupChecker:
    """
    Checks which seed groups a run can use, before anything is sent.

    A run can use a seed group that meets the scenario's requirements when a selected technique or the baseline
    can send it. A seed group gets the same answer whichever others are checked with it.
    """

    def __init__(
        self,
        *,
        seed_group_requirements: SeedGroupRequirements,
        techniques: Sequence[ResolvedTechnique],
        unresolved_techniques: Sequence[str],
        baseline_seed_group_requirements: SeedGroupRequirements | None,
        baseline_needs_technique: bool,
        objective_scorers_by_dataset: Mapping[str, Sequence[TrueFalseScorer]],
        incompatible_technique_policy: IncompatibleTechniquePolicy,
    ) -> None:
        """
        Prepare the checks for one run.

        Args:
            seed_group_requirements (SeedGroupRequirements): What the scenario needs from every seed group.
            techniques (Sequence[ResolvedTechnique]): The selected techniques, in selection order.
            unresolved_techniques (Sequence[str]): The selected techniques that can't be resolved before the run is
                initialized. A run with any can check only the scenario's requirements.
            baseline_seed_group_requirements (SeedGroupRequirements | None): What the baseline needs from a seed
                group. None when the run has no baseline.
            baseline_needs_technique (bool): Whether the baseline sends only seed groups that a selected
                technique also runs.
            objective_scorers_by_dataset (Mapping[str, Sequence[TrueFalseScorer]]): The scorers that may judge each
                dataset, with an entry for every dataset the checks will see.
            incompatible_technique_policy (IncompatibleTechniquePolicy): Whether a technique that can't use a
                seed group skips it or fails the run.
        """
        self._seed_group_requirements = seed_group_requirements
        self._techniques = list(techniques)
        self._unresolved_techniques = list(unresolved_techniques)
        self._baseline_seed_group_requirements = baseline_seed_group_requirements
        self._baseline_needs_technique = baseline_needs_technique and bool(techniques)
        self._objective_scorers_by_dataset = objective_scorers_by_dataset
        self._raises = incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE
        self._can_tell_what_runs = not unresolved_techniques and (
            bool(techniques) or baseline_seed_group_requirements is not None
        )

    @property
    def runnable_techniques(self) -> list[str]:
        """The techniques that the objective target can run and that a scorer can judge in some dataset."""
        if not self._can_tell_what_runs:
            return []
        return [
            technique.name
            for technique in self._techniques
            if technique.target_mismatch is None
            and any(name not in technique.scorer_mismatch_by_dataset for name in self._objective_scorers_by_dataset)
        ]

    def check_selection(self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]]) -> PopulationCoverage:
        """
        Find which seed groups of a whole selection the run can use.

        The selection already meets the scenario's requirements. A run whose techniques can't be resolved yet
        counts every seed group as usable.

        Args:
            seed_groups_by_dataset (dict[str, list[AttackSeedGroup]]): The selected seed groups, by dataset.

        Returns:
            PopulationCoverage: The usable seed groups, and why each dataset's others are left out.

        Raises:
            IncompatibleTechniqueError: If no selected technique can use any of them, if neither a technique nor the
                baseline can, or if a technique would skip one under the RAISE policy. The baseline is optional, so
                what it skips never fails the RAISE policy. The message gives each technique's reasons.
        """
        if not self._can_tell_what_runs:
            every_id = frozenset(id(group) for groups in seed_groups_by_dataset.values() for group in groups)
            return PopulationCoverage(technique_usable_ids=every_id, usable_ids=every_id)
        outcomes = self._assess(seed_groups_by_dataset)
        technique_usable_ids = _get_unskipped_ids(outcomes.techniques)
        usable_ids = self._get_usable_ids(outcomes)
        reasons = describe_skips(outcomes.techniques)
        summary = None
        if self._techniques and not technique_usable_ids:
            summary = (
                "No usable selected techniques. A usable baseline alone is not enough; select a suitable "
                "technique, target or objective scorer, or generate the inputs the selected technique needs."
            )
        elif not usable_ids:
            summary = "No selected technique or baseline has usable inputs."
            reasons.extend(describe_skips(outcomes.baseline))
        elif reasons and self._raises:
            summary = "The incompatible technique policy is 'raise', and some selected groups can't run."
        if summary is not None:
            raise IncompatibleTechniqueError(" ".join([summary, *dict.fromkeys(reasons)]))
        return PopulationCoverage(
            technique_usable_ids=technique_usable_ids,
            usable_ids=usable_ids,
            exclusion_reasons=self._describe_exclusions(
                seed_groups_by_dataset, outcomes=outcomes, usable_ids=usable_ids
            ),
        )

    def check_drawn_seed_groups(
        self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]], *, uncovered_techniques: Collection[str]
    ) -> dict[int, AttackSeedGroupCompatibility]:
        """
        Say which techniques can use each drawn seed group, or why the draw skips it.

        Args:
            seed_groups_by_dataset (dict[str, list[AttackSeedGroup]]): The drawn seed groups, by dataset.
            uncovered_techniques (Collection[str]): The techniques to check on every seed group. For the others,
                one that can use a seed group is enough.

        Returns:
            dict[int, AttackSeedGroupCompatibility]: Each seed group's compatibility, by object ID.
        """
        compatibility_by_id: dict[int, AttackSeedGroupCompatibility] = {}
        accepted: dict[str, list[AttackSeedGroup]] = {}
        for name, groups in seed_groups_by_dataset.items():
            for group in groups:
                reason = " ".join(self._seed_group_requirements.check(seed_group=group))
                if not reason and self._can_tell_what_runs:
                    reason = self._describe_unscored_objective(group, dataset_name=name)
                compatibility_by_id[id(group)] = AttackSeedGroupCompatibility(skip_reason=reason or None)
                if not reason:
                    accepted.setdefault(name, []).append(group)
        if not accepted or not self._can_tell_what_runs:
            return compatibility_by_id
        outcomes = self._assess(accepted, check_fully=uncovered_techniques)
        usable_ids = self._get_usable_ids(outcomes)
        skips_of_every_group: list[GroupOutcome] = []
        outcomes_by_id: dict[int, list[GroupOutcome]] = {}
        for outcome in outcomes.techniques:
            if outcome.group is None:
                skips_of_every_group.append(outcome)
            else:
                outcomes_by_id.setdefault(id(outcome.group), []).append(outcome)
        for group in (group for groups in accepted.values() for group in groups):
            group_outcomes = outcomes_by_id.get(id(group), [])
            skips = [outcome for outcome in group_outcomes if outcome.outcome is SeedGroupOutcome.SKIPPED]
            skips = [*skips_of_every_group, *skips]
            can_run = id(group) in usable_ids and not (self._raises and skips)
            compatibility_by_id[id(group)] = AttackSeedGroupCompatibility(
                compatible_techniques=frozenset(
                    str(outcome.technique)
                    for outcome in group_outcomes
                    if outcome.outcome is not SeedGroupOutcome.SKIPPED
                ),
                skip_reason=None if can_run else self._describe_incompatibility(skips),
            )
        return compatibility_by_id

    def get_issues(
        self, *, passed: Sequence[AttackSeedGroup], seed_groups_by_dataset: dict[str, list[AttackSeedGroup]]
    ) -> SeedGroupIssueReport:
        """
        List each passed seed group that the scenario rejects, or that a technique or the baseline skips or adapts.

        A seed group that fails the scenario's requirements is ``rejected``, and isn't checked further.

        Args:
            passed (Sequence[AttackSeedGroup]): The passed seed groups, in the order given.
            seed_groups_by_dataset (dict[str, list[AttackSeedGroup]]): The same objects, by dataset.

        Returns:
            SeedGroupIssueReport: The issues, ordered by the seed group's position, and the techniques they leave out.
        """
        group_outcomes: list[GroupOutcome] = []
        accepted: dict[str, list[AttackSeedGroup]] = {}
        for name, groups in seed_groups_by_dataset.items():
            for group in groups:
                if errors := self._seed_group_requirements.check(seed_group=group):
                    rejection = GroupOutcome(technique=None, outcome=SeedGroupOutcome.REJECTED, reason=" ".join(errors))
                    group_outcomes.append(replace(rejection, group=group))
                else:
                    accepted.setdefault(name, []).append(group)
        if accepted:
            outcomes = self._assess(accepted, check_fully=[technique.name for technique in self._techniques])
            for outcome in [*outcomes.techniques, *outcomes.baseline]:
                if outcome.group is not None:
                    group_outcomes.append(outcome)
                else:
                    group_outcomes.extend(
                        replace(outcome, group=group) for groups in accepted.values() for group in groups
                    )
        positions: dict[int, list[int]] = {}
        for index, group in enumerate(passed):
            positions.setdefault(id(group), []).append(index)
        issues = [
            SeedGroupIssue(index=index, technique=outcome.technique, outcome=outcome.outcome, reason=outcome.reason)
            for outcome in group_outcomes
            if outcome.outcome is not None
            for index in positions[id(outcome.group)]
        ]
        return SeedGroupIssueReport(
            issues=sorted(issues, key=lambda issue: issue.index),
            unresolved_techniques=self._unresolved_techniques if accepted else [],
        )

    def _assess(
        self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]], *, check_fully: Collection[str] = ()
    ) -> PopulationOutcomes:
        """
        Find how each technique and the baseline treat the seed groups.

        Under SKIP, one technique that can use a seed group is enough, so a technique checks only the seed groups
        still without one, unless ``check_fully`` names it. Under RAISE, every technique checks them all.

        Returns:
            PopulationOutcomes: The outcomes, complete for each seed group that no technique can use.
        """
        techniques: list[GroupOutcome] = []
        technique_usable_ids: set[int] = set()
        for technique in self._techniques:
            to_check = seed_groups_by_dataset
            if technique_usable_ids and not self._raises and technique.name not in check_fully:
                to_check = {
                    name: [group for group in groups if id(group) not in technique_usable_ids]
                    for name, groups in seed_groups_by_dataset.items()
                }
            outcomes = technique.assess(to_check)
            techniques.extend(outcomes)
            technique_usable_ids |= _get_unskipped_ids(outcomes)
        requirements = self._baseline_seed_group_requirements
        baseline = (
            assess_technique_groups(name="baseline", population=seed_groups_by_dataset, requirements=requirements)
            if requirements is not None
            else []
        )
        return PopulationOutcomes(techniques=techniques, baseline=baseline)

    def _get_usable_ids(self, outcomes: PopulationOutcomes) -> frozenset[int]:
        technique_usable_ids = _get_unskipped_ids(outcomes.techniques)
        if self._baseline_needs_technique:
            return technique_usable_ids
        return technique_usable_ids | _get_unskipped_ids(outcomes.baseline)

    def _describe_unscored_objective(self, group: AttackSeedGroup, *, dataset_name: str) -> str:
        """
        Say why no objective scorer can judge what a seed group's objective expects.

        Returns:
            str: Each scorer's reason. Empty when one can judge it, or there are none to check.
        """
        reasons: list[str] = []
        for scorer in self._objective_scorers_by_dataset[dataset_name]:
            try:
                scorer.prepare_expectation(expectation=group.scoring_expectation)
            except (AmbiguousConditionError, ExpectationMismatchError) as error:
                reasons.append(str(error))
            else:
                return ""
        return " ".join(dict.fromkeys(reasons))

    @staticmethod
    def _describe_exclusions(
        seed_groups_by_dataset: dict[str, list[AttackSeedGroup]],
        *,
        outcomes: PopulationOutcomes,
        usable_ids: frozenset[int],
    ) -> dict[str, list[str]]:
        """
        Say why each dataset's seed groups that nothing can use are left out.

        Returns:
            dict[str, list[str]]: The ``describe_skips`` lines for each dataset with left-out groups, without its name.
        """
        dataset_by_id = {
            id(group): name
            for name, groups in seed_groups_by_dataset.items()
            for group in groups
            if id(group) not in usable_ids
        }
        if not dataset_by_id:
            return {}
        skips_of_every_group = [outcome for outcome in outcomes.techniques if outcome.group is None]
        left_out: dict[str, list[GroupOutcome]] = {name: [] for name in dataset_by_id.values()}
        for outcome in [*outcomes.techniques, *outcomes.baseline]:
            if outcome.group is not None and id(outcome.group) in dataset_by_id:
                left_out[dataset_by_id[id(outcome.group)]].append(outcome)
        return {
            name: [
                line.removeprefix(f"Dataset '{name}': ")
                for line in describe_skips([*skips_of_every_group, *group_outcomes])
            ]
            for name, group_outcomes in left_out.items()
        }

    @staticmethod
    def _describe_incompatibility(skips: Sequence[GroupOutcome]) -> str:
        """
        Say why nothing can use a seed group, naming the techniques when their reasons differ.

        Returns:
            str: The reasons.
        """
        by_reason: dict[str, list[str]] = {}
        for skip in skips:
            by_reason.setdefault(" ".join(skip.reason.split()), []).append(str(skip.technique))
        if not by_reason:
            return "No selected technique or the baseline can use it."
        if len(by_reason) == 1:
            return next(iter(by_reason))
        return " ".join(f"{', '.join(names)}: {reason}" for reason, names in by_reason.items())


def _get_unskipped_ids(outcomes: Iterable[GroupOutcome]) -> frozenset[int]:
    return frozenset(
        id(outcome.group)
        for outcome in outcomes
        if outcome.group is not None and outcome.outcome is not SeedGroupOutcome.SKIPPED
    )


def assess_candidate_profiles(
    *, profiles: Sequence[SeedDatasetGroupProfile], requirements: SeedGroupRequirements
) -> list[str]:
    """
    Use stored structure only to rule a dataset out; it never proves the contents valid.

    Every group needs exactly one objective. A check can rule a dataset out here only if it names an objective
    metadata key or condition type.

    Returns:
        list[str]: Why the dataset can't comply, or nothing when its contents still need checking.
    """
    hinted_checks = [
        check
        for check in requirements.checks
        if check.objective_metadata_key is not None or check.objective_condition_type is not None
    ]
    failures: Counter[str] = Counter()
    for profile in profiles:
        if not profile.single_objective:
            logger.debug("Stored groups of dataset '%s' don't have exactly one objective.", profile.dataset_name)
            failures["Each attack seed group needs exactly one objective."] += profile.group_count
        for check in hinted_checks:
            key = check.objective_metadata_key
            condition_type = check.objective_condition_type
            if key is not None and key not in profile.metadata_keys:
                missing = f"'{key}' metadata"
            elif condition_type is not None and condition_type.get_discriminator() not in profile.condition_types:
                missing = f"{condition_type.__name__} condition"
            else:
                continue
            logger.debug(
                "Check '%s' rules out stored groups of dataset '%s': their objectives have no %s.",
                check.name,
                profile.dataset_name,
                missing,
            )
            reason = f"Requires valid {check.description} ({check.name}): the objective has no {missing}."
            failures[reason] += profile.group_count
        if requirements.required_user_prompt and not profile.has_user_prompt:
            failures["A stored user prompt is required."] += profile.group_count
        if requirements.objective_only and not requirements.try_adapt and not profile.single_seed:
            failures["Only objective-only inputs are accepted."] += profile.group_count
        if requirements.user_prompts_only and (profile.has_non_user_prompt or profile.has_simulated_conversation):
            failures["Only static user prompts are accepted."] += profile.group_count
    return [f"{message} ({count} group(s))" for message, count in failures.items()]
