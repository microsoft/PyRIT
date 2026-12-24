# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Resolved runtime inputs for building a scenario's atomic attacks.

``ScenarioContext`` is the single bundle of values a scenario needs to construct
its ``AtomicAttack`` list. The base ``Scenario`` resolves these during
``initialize_async`` and passes them to ``_build_atomic_attacks_async``, so a
scenario builds its attacks from the context it is given.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pyrit.models import SeedGroupRequirements
from pyrit.scenario.core.technique_requirements import IncompatibleTechniquePolicy
from pyrit.score import ScorerRequirements

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pyrit.converter import Converter
    from pyrit.models import AttackSeedGroup, ScenarioRunPlan
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration
    from pyrit.scenario.core.scenario_technique import ScenarioTechnique


@dataclass(frozen=True)
class ScenarioContext:
    """
    Immutable snapshot of the inputs needed to build a scenario's atomic attacks.

    Constructed by ``Scenario._build_scenario_context`` from the values resolved in
    ``initialize_async`` and handed to ``_build_atomic_attacks_async``. A scenario
    builds its attacks from this context, independent of instance-attribute
    initialization order.

    Attributes:
        objective_target (PromptTarget): The target system the scenario attacks.
        scenario_techniques (Sequence[ScenarioTechnique]): The resolved, concrete
            techniques selected for this run (aggregates already expanded).
        dataset_config (DatasetAttackConfiguration): The effective dataset configuration
            (caller-supplied or the scenario's default).
        memory_labels (dict[str, str]): Labels applied to every attack run.
        technique_converters (dict[str, list[Converter]]): Additional request converters
            for each technique, in application order.
        include_baseline (bool): Whether a baseline atomic attack should be emitted
            for this run, already resolved against the scenario's
            ``BASELINE_ATTACK_POLICY``.
        incompatible_technique_policy (IncompatibleTechniquePolicy): Resolved action
            for technique target or dataset incompatibility.
        seed_groups (Sequence[AttackSeedGroup]): The scenario's seed groups, resolved
            and sampled once by the base ``Scenario`` (flattened across datasets). Use
            these to build attacks so every atomic attack — and the baseline — draws from
            the same population.
        seed_groups_by_dataset (Mapping[str, list[AttackSeedGroup]]): The same resolved
            seed groups keyed by originating dataset name, for scenarios that map datasets
            onto separate attacks or display groups.
        stored_run_plan (ScenarioRunPlan | None): The original plan on resume. Builders
            with per-input choices restore them from this plan instead of selecting again.
        run_metadata (dict[str, Any]): What this run chose while building, such as a random sample. Add to it: the
            runner saves it with a new run, and a resumed run gets back everything that was saved.
        scenario_result_id (str | None): The ``ScenarioResult`` id of this run: the stored id
            on resume, or the id the new result will be created with on a fresh run.
        is_resume (bool): Whether initialization restores a prior run rather than a newly persisted pending run.
        objective_scorer_requirements (ScorerRequirements): What the scenario requires of the objective
            scorer for this run, from ``Scenario.get_requirements``.
        scorer_requirements_by_dataset (Mapping[str, ScorerRequirements]): What the scenario requires of the
            scorer for some datasets besides that, keyed by dataset name.
        baseline_seed_group_requirements (SeedGroupRequirements): What a seed group needs to join the
            baseline, from ``Scenario.get_requirements``. Groups that fail it are left out of the baseline.
    """

    objective_target: PromptTarget
    scenario_techniques: Sequence[ScenarioTechnique]
    dataset_config: DatasetAttackConfiguration
    memory_labels: dict[str, str] = field(default_factory=dict)
    include_baseline: bool = False
    incompatible_technique_policy: IncompatibleTechniquePolicy = IncompatibleTechniquePolicy.SKIP
    seed_groups: Sequence[AttackSeedGroup] = field(default_factory=tuple)
    seed_groups_by_dataset: Mapping[str, list[AttackSeedGroup]] = field(default_factory=dict)
    stored_run_plan: ScenarioRunPlan | None = None
    run_metadata: dict[str, Any] = field(default_factory=dict)
    scenario_result_id: str | None = None
    is_resume: bool = False
    technique_converters: dict[str, list[Converter]] = field(default_factory=dict)
    objective_scorer_requirements: ScorerRequirements = field(default_factory=ScorerRequirements)
    scorer_requirements_by_dataset: Mapping[str, ScorerRequirements] = field(default_factory=dict)
    baseline_seed_group_requirements: SeedGroupRequirements = field(default_factory=SeedGroupRequirements)
