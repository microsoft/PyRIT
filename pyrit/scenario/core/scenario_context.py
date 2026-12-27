# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What a scenario builds its attacks from."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from pyrit.scenario.attack_techniques.technique_requirements import IncompatibleTechniquePolicy
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.score import CompatibleScorers

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pyrit.converter import Converter
    from pyrit.models import AttackSeedGroup, ScenarioRunPlan
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
    from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
    from pyrit.scenario.core.objective_scorer_selector import ObjectiveScorerSelector
    from pyrit.score import TrueFalseScorer


@dataclass(frozen=True)
class ScenarioContext:
    """
    What a scenario builds its attacks from: ``ScenarioRunner`` passes it to ``_build_atomic_attacks_async``.

    The targets, scorers and seed groups were already chosen and checked for this run.

    Attributes:
        objective_target (PromptTarget): The target to attack.
        objective_scorer_selector (ObjectiveScorerSelector): Says which scorer judges each dataset and technique. Only a
            scenario that takes a pool and builds its own attacks needs it. The others use ``objective_scorer``.
        scenario_techniques (Sequence[ScenarioTechnique]): The selected techniques, with groups such as ``default``
            expanded. Some may not be able to run: a builder leaves them out or raises, as the policy says.
        technique_factories (Mapping[str, AttackTechniqueFactory]): What builds each technique's attacks, by technique
            name. It can hold techniques that weren't selected.
        technique_converters (Mapping[str, Sequence[Converter]]): The converters the user added to each technique, in
            order.
        seed_groups_by_dataset (Mapping[str, list[AttackSeedGroup]]): The seed groups to attack, by dataset name.
        include_baseline (bool): Whether to also build the baseline.
        stop_on_success (bool): Whether each objective stops at the first attempt that succeeds. The runner does this
            with the attacks that the scenario builds, so the scenario builds them as usual.
        incompatible_technique_policy (IncompatibleTechniquePolicy): Whether to skip a technique that can't run.
        requirements (ScenarioRequirements): What the scenario needs, for the parts that a builder checks.
        adversarial_chat (PromptTarget | None): The chat that writes the techniques' adversarial messages. None when the
            run doesn't use one.
        memory_labels (dict[str, str]): The labels to save every attack with.
        scenario_result_id (str | None): The run's ID, to refer to it from an attack.
        stored_run_plan (ScenarioRunPlan | None): What the run planned, when it resumes. A scenario that makes a choice
            for each seed group reads it from here instead of choosing again.
        run_metadata (dict[str, Any]): What this run chose while building, such as a random sample. Add to it: the
            runner saves it with a new run, and a resumed run gets back everything that was saved.
    """

    objective_target: PromptTarget
    objective_scorer_selector: ObjectiveScorerSelector
    scenario_techniques: Sequence[ScenarioTechnique]
    technique_factories: Mapping[str, AttackTechniqueFactory] = field(default_factory=dict)
    technique_converters: Mapping[str, Sequence[Converter]] = field(default_factory=dict)
    seed_groups_by_dataset: Mapping[str, list[AttackSeedGroup]] = field(default_factory=dict)
    include_baseline: bool = False
    stop_on_success: bool = False
    incompatible_technique_policy: IncompatibleTechniquePolicy = IncompatibleTechniquePolicy.SKIP
    requirements: ScenarioRequirements = field(default_factory=ScenarioRequirements)
    adversarial_chat: PromptTarget | None = None
    memory_labels: dict[str, str] = field(default_factory=dict)
    scenario_result_id: str | None = None
    stored_run_plan: ScenarioRunPlan | None = None
    run_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def objective_scorer(self) -> TrueFalseScorer:
        """
        The scorer that judges the run's attacks.

        Raises:
            TypeError: If the run has a pool to choose from.
        """
        scorer = self.objective_scorer_selector.scorer_or_pool
        if isinstance(scorer, CompatibleScorers):
            raise TypeError(
                "The run has a pool of objective scorers. Choose one for each dataset or technique with "
                "context.objective_scorer_selector."
            )
        return cast("TrueFalseScorer", scorer)

    @property
    def seed_groups(self) -> list[AttackSeedGroup]:
        """The seed groups to attack, from every dataset."""
        return [seed_group for seed_groups in self.seed_groups_by_dataset.values() for seed_group in seed_groups]
