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
    from collections.abc import Collection


@dataclass(frozen=True)
class ScenarioRequirements:
    """
    The requirements a scenario places on each role of a run.

    Each field applies only when its role is part of the run, and an empty value requires nothing.
    Unmet requirements block the run, except ``baseline_seed_group``: groups that fail it are left
    out of the baseline. Techniques declare their own needs in ``TechniqueRequirements``.

    Attributes:
        objective_target (TargetRequirements): What the objective target must support. Readiness
            reports a mismatch, and the run-size estimate and launch reject it.
        seed_group (SeedGroupRequirements): What every selected seed group must contain. The
            compatible-dataset list leaves out stored datasets that stored facts rule out, but it reads
            no contents, so a listed dataset can still fail. The estimate rejects a stored selection
            that fails. Launch checks the population before sampling and again after, and resume checks
            the stored population. Readiness reads no datasets, so it doesn't check this.
        baseline_seed_group (SeedGroupRequirements): What a seed group needs to join the baseline,
            applied when the baseline's groups are built. The matrix builder leaves failing groups
            out of its baseline, and the builder gets it as ``context.baseline_seed_group_requirements``.
            A scenario that builds its own baseline applies it itself, as ASSERT does. When a run
            includes a baseline, the population assessment also keeps a group that only the baseline
            can use, instead of excluding it before sampling.
        objective_scorer (ScorerRequirements): What the objective scorer must provide. Readiness, and
            so launch, checks its required capabilities and conditions against the scorer or every
            pool candidate. A required evaluation is checked by readiness, the estimate and launch for
            scenarios that accept a scorer pool. Readiness and the builders also check it per selected
            technique and dataset, combined with their own requirements, under the incompatible
            technique policy. The builder gets it as ``context.objective_scorer_requirements``.
        adversarial_chat (TargetRequirements): What the default adversarial chat must support beyond
            what the selected techniques' factories declare, such as an LLM converter's needs.
            Readiness, and so launch, checks it and each factory's own chat needs when the scenario
            uses the default chat.
        required_techniques (tuple[str, ...]): The names of the techniques every selection must
            include, because the scenario can't run without them. Readiness reports a missing one,
            and the run-size estimate and launch reject it. Readiness reads no datasets for it.
    """

    objective_target: TargetRequirements = field(default_factory=TargetRequirements)
    seed_group: SeedGroupRequirements = field(default_factory=SeedGroupRequirements)
    baseline_seed_group: SeedGroupRequirements = field(default_factory=SeedGroupRequirements)
    objective_scorer: ScorerRequirements = field(default_factory=ScorerRequirements)
    adversarial_chat: TargetRequirements = field(default_factory=TargetRequirements)
    required_techniques: tuple[str, ...] = ()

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
