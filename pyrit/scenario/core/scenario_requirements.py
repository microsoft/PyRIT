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
        objective_target (TargetRequirements): What the objective target must support. Readiness
            reports a mismatch, and the run-size estimate and launch reject it.
        seed_group (SeedGroupRequirements): What every selected seed group must contain. Stored
            datasets that can't comply are left out of the compatible-dataset list, and the estimate
            rejects a stored selection that fails. Launch checks the population before sampling and
            again after, and resume checks the stored population. Readiness reads no datasets, so it
            doesn't check this.
        baseline_seed_group (SeedGroupRequirements): What a seed group needs to join the baseline,
            applied when the baseline's groups are built. The matrix builder leaves failing groups
            out of its baseline, and the builder gets it as ``context.baseline_seed_group_requirements``.
            A scenario that builds its own baseline applies it itself, as ASSERT does. When a run
            includes a baseline, the population assessment also keeps a group that only the baseline
            can use, instead of excluding it before sampling.
        objective_scorer (ScorerRequirements): What the objective scorer must provide. Readiness, and
            so launch, checks its required capabilities and conditions against the scorer or every
            pool candidate. A required evaluation is checked by readiness, the estimate and launch for
            scenarios that accept a scorer pool. At launch the matrix builder also checks the scorer,
            or each pool candidate, per dataset and technique, combined with their own requirements.
            The builder gets it as ``context.objective_scorer_requirements``.
        adversarial_chat (TargetRequirements): What the default adversarial chat must support,
            checked by readiness, and so at launch, when the scenario uses the default chat.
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
            ValueError: If ``seed_group`` sets ``objective_only`` or ``try_adapt``, or
                ``baseline_seed_group`` sets ``try_adapt``.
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
        if self.baseline_seed_group.try_adapt:
            raise ValueError(
                "The baseline sends each group as stored and never adapts it; "
                "remove try_adapt from baseline_seed_group."
            )
