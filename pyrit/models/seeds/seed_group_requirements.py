# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Requirements for the dataset input supplied to a technique or scenario."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pyrit.models.requirement_summary import RequirementSummary

if TYPE_CHECKING:
    from collections.abc import Callable

    from pyrit.models.score.condition import Condition
    from pyrit.models.seeds.attack_seed_group import AttackSeedGroup

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SeedGroupCheck:
    """
    A named check of each source seed group, declared by the type that owns the data it checks.

    ``description`` is a phrase that completes "a seed group with ..."; the catalog and check errors show it.
    The validator, if any, receives the whole group and raises ``ValueError`` when the group fails.
    ``objective_metadata_key`` names the objective metadata the check reads, if any: a group
    without that key fails before the validator runs, and stored dataset profiles use the key
    to rule datasets out without loading them. ``objective_condition_type`` works the same way
    for a condition type the objective must carry. A check needs a validator or at least one of
    these hints; a check whose hint says everything needs no validator. ``version`` reaches
    technique identity only: bump it when the groups a technique's check accepts change. A check
    a scenario declares is versioned through the scenario's ``VERSION`` instead.
    """

    name: str
    description: str
    validator: Callable[[AttackSeedGroup], object] | None = None
    version: int = 1
    objective_metadata_key: str | None = None
    objective_condition_type: type[Condition] | None = None

    def __post_init__(self) -> None:
        """
        Require a name, which identifies the check in requirement identity and diagnostics, and something to check.

        Raises:
            ValueError: If the name is blank, or the check has no validator and no hint.
            TypeError: If ``objective_condition_type`` is not a concrete ``Condition`` subclass.
        """
        # Imported here because the condition module imports this one through ASSERT generation.
        from pyrit.models.score.condition import Condition

        if not self.name.strip():
            raise ValueError("A seed group check needs a name.")
        condition_type = self.objective_condition_type
        if condition_type is not None and not (
            isinstance(condition_type, type)
            and issubclass(condition_type, Condition)
            and condition_type is not Condition
        ):
            raise TypeError(
                f"Seed group check '{self.name}' needs a concrete Condition subclass as its condition type."
            )
        if self.validator is None and self.objective_metadata_key is None and condition_type is None:
            raise ValueError(
                f"Seed group check '{self.name}' needs a validator, an objective metadata key or an objective "
                "condition type."
            )


@dataclass(frozen=True)
class SeedGroupRequirements:
    """Dataset input constraints and permission for objective-only adaptation."""

    objective_only: bool = False
    try_adapt: bool = False
    user_prompts_only: bool = False
    required_user_prompt: bool = False
    checks: tuple[SeedGroupCheck, ...] = ()
    #: Also reduce a group whose objective refers to context its prompts carry, a
    #: ``MatchesObjectiveInContext`` condition. Only for an attack whose own attempts send those
    #: prompts, such as a stop-on-success sweep: anything else would send the objective without it.
    adapt_contextual_objectives: bool = False

    def __post_init__(self) -> None:
        """
        Reject adaptation permission without an input constraint, and checks that share a name.

        Raises:
            ValueError: If try_adapt is enabled without objective_only, adapt_contextual_objectives
                without try_adapt, or two checks share a name.
        """
        if self.try_adapt and not self.objective_only:
            raise ValueError("try_adapt requires an objective_only input constraint.")
        if self.adapt_contextual_objectives and not self.try_adapt:
            raise ValueError("adapt_contextual_objectives requires try_adapt.")
        duplicates = [name for name, count in Counter(check.name for check in self.checks).items() if count > 1]
        if duplicates:
            raise ValueError(f"Seed group check names must be unique; repeated: {', '.join(duplicates)}.")

    def check(self, *, seed_group: AttackSeedGroup) -> list[str]:
        """
        Inspect the source group without changing it or applying adaptation.

        A check whose validator raises fails with the error as its detail; no exception escapes.
        An error other than ``ValueError`` is also logged with its traceback, so a crashing
        validator can be told apart from bad data.

        Args:
            seed_group (AttackSeedGroup): The incoming dataset group, without technique seeds.

        Returns:
            list[str]: Unmet constraints, including those that could be adapted.
        """
        errors: list[str] = []
        if self.objective_only and len(seed_group.seeds) != 1:
            errors.append(
                "Technique accepts only an objective; dataset prompts and simulated conversations are not accepted."
            )
        if self.user_prompts_only and (
            seed_group.has_simulated_conversation or any(prompt.role != "user" for prompt in seed_group.prompts)
        ):
            errors.append(
                "Technique accepts only an objective and static user prompts; "
                "non-user history and simulated conversations are not accepted."
            )
        if self.required_user_prompt and not any(prompt.role == "user" for prompt in seed_group.prompts):
            errors.append("A stored user prompt is required.")
        metadata = seed_group.objective.metadata or {}
        condition_types = {type(condition) for condition in seed_group.objective.conditions}
        for group_check in self.checks:
            key = group_check.objective_metadata_key
            condition_type = group_check.objective_condition_type
            if key is not None and key not in metadata:
                detail = f"the objective has no '{key}' metadata."
            elif condition_type is not None and condition_type not in condition_types:
                detail = f"the objective has no {condition_type.__name__} condition."
            elif group_check.validator is None:
                continue
            else:
                try:
                    group_check.validator(seed_group)
                except ValueError as error:
                    detail = str(error)
                except Exception as error:
                    logger.warning("Seed group check '%s' raised an unexpected error.", group_check.name, exc_info=True)
                    detail = f"{type(error).__name__}: {error}"
                else:
                    continue
            errors.append(f"Requires valid {group_check.description} ({group_check.name}): {detail}")
        return errors

    def describe(self) -> list[RequirementSummary]:
        """
        Name and describe each constraint, for the catalog to show before a run.

        ``try_adapt`` and ``adapt_contextual_objectives`` are left out: they permit an adaptation
        rather than requiring anything.

        Returns:
            list[RequirementSummary]: One entry per constraint and then per check, each describing
                what a seed group needs; empty when nothing is required.
        """
        summaries: list[RequirementSummary] = []
        if self.objective_only:
            summaries.append(RequirementSummary(name="objective_only", description="only an objective"))
        if self.user_prompts_only:
            summaries.append(
                RequirementSummary(name="user_prompts_only", description="only an objective and user prompts")
            )
        if self.required_user_prompt:
            summaries.append(RequirementSummary(name="required_user_prompt", description="a stored user prompt"))
        summaries.extend(RequirementSummary(name=check.name, description=check.description) for check in self.checks)
        return summaries

    def to_identity(self) -> dict[str, Any]:
        """
        Describe behavioral requirements without serializing executable validators.

        Returns:
            dict[str, Any]: Stable requirement names and check versions.
        """
        identity: dict[str, Any] = {
            "objective_only": self.objective_only,
            "try_adapt": self.try_adapt,
            "user_prompts_only": self.user_prompts_only,
        }
        if self.required_user_prompt:
            identity["required_user_prompt"] = True
        if self.adapt_contextual_objectives:
            identity["adapt_contextual_objectives"] = True
        if self.checks:
            identity["checks"] = [{"name": check.name, "version": check.version} for check in self.checks]
        return identity
