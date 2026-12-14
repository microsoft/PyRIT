# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Everything a scenario needs from its targets, datasets and scorer, declared in one place."""

from __future__ import annotations

from dataclasses import dataclass, field

from pyrit.models import SeedGroupRequirements
from pyrit.prompt_target import TargetRequirements
from pyrit.score import ScorerRequirements


@dataclass(frozen=True)
class ScenarioRequirements:
    """
    The requirements a scenario places on each role of a run.

    Each field applies only when its role is part of the run, and an empty value requires nothing.
    Unmet requirements block the run, except ``baseline_seed_group``: groups that fail it are left
    out of the baseline. Techniques declare their own needs in ``TechniqueRequirements``.

    Attributes:
        objective_target (TargetRequirements): What the objective target must support.
        seed_group (SeedGroupRequirements): What every selected seed group must contain.
        baseline_seed_group (SeedGroupRequirements): What a seed group needs to join the baseline.
        objective_scorer (ScorerRequirements): What the objective scorer must provide.
        adversarial_chat (TargetRequirements): What the default adversarial chat must support.
    """

    objective_target: TargetRequirements = field(default_factory=TargetRequirements)
    seed_group: SeedGroupRequirements = field(default_factory=SeedGroupRequirements)
    baseline_seed_group: SeedGroupRequirements = field(default_factory=SeedGroupRequirements)
    objective_scorer: ScorerRequirements = field(default_factory=ScorerRequirements)
    adversarial_chat: TargetRequirements = field(default_factory=TargetRequirements)

    def __post_init__(self) -> None:
        """
        Check each field's type, and keep technique-only adaptation off the scenario's seed groups.

        Raises:
            TypeError: If a field has the wrong requirements type.
            ValueError: If ``seed_group`` sets ``objective_only`` or ``try_adapt``.
        """
        expected_types = {
            "objective_target": TargetRequirements,
            "seed_group": SeedGroupRequirements,
            "baseline_seed_group": SeedGroupRequirements,
            "objective_scorer": ScorerRequirements,
            "adversarial_chat": TargetRequirements,
        }
        for name, expected_type in expected_types.items():
            if not isinstance(getattr(self, name), expected_type):
                raise TypeError(f"ScenarioRequirements.{name} must be {expected_type.__name__}.")
        if self.seed_group.objective_only or self.seed_group.try_adapt:
            raise ValueError(
                "objective_only and try_adapt describe how a technique adapts its input; "
                "declare them in TechniqueRequirements, not on the scenario's seed_group."
            )
