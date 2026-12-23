# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Dataset checks shared by scenario preparation, run-size estimates, and the compatible-dataset listing."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pyrit.models import SeedGroupOutcome
from pyrit.scenario.core.dataset_configuration import DatasetConstraintError
from pyrit.scenario.core.technique_requirements import classify_seed_group

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from pyrit.models import (
        AttackSeedGroup,
        AttackTechniqueSeedGroup,
        SeedDatasetGroupProfile,
        SeedGroupIssue,
        SeedGroupRequirements,
    )

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PopulationCoverage:
    """
    The selected source groups a technique or the baseline can use, and why launch fails when it can't run.

    Groups are identified by object ID: logical IDs can coincide when only metadata differs.
    ``exclusion_reasons`` holds, for each dataset with groups that nothing can use, the
    ``describe_skips`` lines that say why, without the dataset's name. The dataset check fills them;
    a coverage built from outcomes alone leaves them empty, even when it leaves groups out.
    """

    usable_ids: frozenset[int]
    eligible_ids: frozenset[int]
    failure: str | None = None
    exclusion_reasons: dict[str, list[str]] = field(default_factory=dict)

    def keep_eligible(self, population: dict[str, list[AttackSeedGroup]]) -> dict[str, list[AttackSeedGroup]]:
        """
        Leave out the groups that no selected technique or the baseline can use.

        Returns:
            dict[str, list[AttackSeedGroup]]: The remaining groups, keeping every dataset's key.
        """
        return {
            name: [group for group in groups if id(group) in self.eligible_ids] for name, groups in population.items()
        }


@dataclass(frozen=True)
class GroupOutcome:
    """
    How a selected technique, the baseline, or the scenario itself treats one selected group.

    ``technique`` is None for the scenario's own seed-group rules, and ``outcome`` is None when the
    group runs unchanged. A technique the objective target can't run has a single outcome
    without a group or dataset: it skips every group.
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
    The passed seed groups' issues, the selected techniques the issues don't cover, and why launch fails.

    ``unresolved_techniques`` names selected techniques that can't be resolved before the run is
    initialized, so the issues leave out what they do with each group. ``launch_failure`` says why
    launch fails on these groups, or is None when it can run them or an unresolved technique leaves
    that to launch.
    """

    issues: list[SeedGroupIssue]
    unresolved_techniques: list[str] = field(default_factory=list)
    launch_failure: str | None = None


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


def assess_candidate_profiles(
    *, profiles: Sequence[SeedDatasetGroupProfile], requirements: SeedGroupRequirements
) -> list[str]:
    """
    Use stored structure only to rule a dataset out; it never proves the contents valid.

    Only seed group checks that name an objective metadata key or condition type can rule a dataset out here.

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
        if hinted_checks and not profile.single_objective:
            logger.debug(
                "Checks %s rule out stored groups of dataset '%s': not every group has exactly one objective.",
                ", ".join(repr(check.name) for check in hinted_checks),
                profile.dataset_name,
            )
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
