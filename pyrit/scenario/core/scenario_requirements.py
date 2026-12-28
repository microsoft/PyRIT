# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Everything a scenario needs from its targets, datasets and scorer, declared in one place."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pyrit.models import RequirementSummary, ScenarioRequirementsSummary, SeedGroupRequirements
from pyrit.prompt_target import TargetRequirements
from pyrit.score import ScorerRequirements

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping

    from pyrit.models import AttackSeedGroup


@dataclass(frozen=True)
class ScenarioRequirements:
    """
    What a scenario needs from each part of a run. What is left out requires nothing.

    Readiness reports what isn't met, and launch refuses it. Seed groups are different: a draw skips the ones it can't
    use, and a list can leave out some of the ``seed_group_types_to_draw``. What a technique needs is in its
    ``TechniqueRequirements`` instead.

    Attributes:
        objective_target (TargetRequirements): What the objective target must support.
        seed_group (SeedGroupRequirements): What every seed group must have. A draw skips the others, and a list with
            one of them is refused. The dataset picker hides datasets that can't have any, as far as stored facts tell.
        baseline_seed_group (SeedGroupRequirements): What a seed group needs besides to join the baseline. The others
            only run with techniques. A scenario that builds its own baseline applies it from ``context.requirements``.
        objective_scorer (ScorerRequirements): What the objective scorer, or every scorer in a pool, must provide.
        adversarial_chat (TargetRequirements): What the adversarial chat must support beyond what the selected
            techniques need, such as for a converter that uses it.
        required_techniques (tuple[str, ...]): The names of the techniques that every selection must include.
        draw_from_every_dataset (bool): Whether the results only mean something with a seed group from every selected
            dataset. A draw then keeps at least one of each.
        seed_group_types_to_draw (Mapping[str, Callable[[AttackSeedGroup], bool]]): The types of seed group the results
            need at least one of, by name, with what says whether a seed group is one. A draw keeps one of each type
            that the datasets hold. For example, Biosafety needs objectives the target should refuse and ones it
            should answer.
        objective_scorer_by_dataset (Mapping[str, ScorerRequirements]): What some datasets need from the objective
            scorer besides ``objective_scorer``, by name. Only for a scenario that takes a scorer pool.
    """

    objective_target: TargetRequirements = field(default_factory=TargetRequirements)
    seed_group: SeedGroupRequirements = field(default_factory=SeedGroupRequirements)
    baseline_seed_group: SeedGroupRequirements = field(default_factory=SeedGroupRequirements)
    objective_scorer: ScorerRequirements = field(default_factory=ScorerRequirements)
    adversarial_chat: TargetRequirements = field(default_factory=TargetRequirements)
    required_techniques: tuple[str, ...] = ()
    draw_from_every_dataset: bool = False
    seed_group_types_to_draw: Mapping[str, Callable[[AttackSeedGroup], bool]] = field(default_factory=dict)
    objective_scorer_by_dataset: Mapping[str, ScorerRequirements] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """
        Check each field's type, and keep technique-only adaptation off the scenario's seed groups.

        Raises:
            TypeError: If a field has the wrong requirements type, or ``required_techniques`` holds
                anything but technique names.
            ValueError: If ``seed_group`` sets ``objective_only`` or ``try_adapt``, or
                ``baseline_seed_group`` sets ``try_adapt``.
        """
        expected_types = {
            "objective_target": TargetRequirements,
            "seed_group": SeedGroupRequirements,
            "baseline_seed_group": SeedGroupRequirements,
            "objective_scorer": ScorerRequirements,
            "adversarial_chat": TargetRequirements,
            "required_techniques": tuple,
        }
        for name, expected_type in expected_types.items():
            if not isinstance(getattr(self, name), expected_type):
                raise TypeError(f"ScenarioRequirements.{name} must be {expected_type.__name__}.")
        if not all(isinstance(name, str) for name in self.required_techniques):
            raise TypeError("ScenarioRequirements.required_techniques must hold technique names.")
        if self.seed_group.objective_only or self.seed_group.try_adapt:
            raise ValueError(
                "objective_only and try_adapt describe how a technique adapts its input; "
                "declare them in TechniqueRequirements, not on the scenario's seed_group."
            )
        if self.baseline_seed_group.try_adapt:
            raise ValueError(
                "baseline_seed_group only chooses which groups join the baseline and never adapts them; "
                "remove try_adapt from it."
            )

    def describe(self) -> ScenarioRequirementsSummary:
        """
        Describe every role's requirements, for the catalog to show before a run.

        Each requirement type describes itself. Technique requirements are not included.

        Returns:
            ScenarioRequirementsSummary: One list of named requirements per role.
        """
        return ScenarioRequirementsSummary(
            objective_target=self.objective_target.describe(),
            seed_group=self.seed_group.describe(),
            baseline_seed_group=self.baseline_seed_group.describe(),
            objective_scorer=self.objective_scorer.describe(),
            adversarial_chat=self.adversarial_chat.describe(),
            required_techniques=[
                RequirementSummary(name=name, description=f"the '{name}' technique")
                for name in self.required_techniques
            ],
        )

    def check_techniques(self, *, selected: Collection[str]) -> list[str]:
        """
        Say which required techniques a selection leaves out.

        Args:
            selected (Collection[str]): The names of the selected techniques.

        Returns:
            list[str]: One reason per missing technique, in declaration order; empty when none is missing.
        """
        return [
            f"The '{name}' technique is required but not selected."
            for name in self.required_techniques
            if name not in selected
        ]
