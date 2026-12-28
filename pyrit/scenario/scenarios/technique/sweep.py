# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Run selected techniques independently across supplied datasets or inline seed groups."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from pyrit.models import (
    Parameter,
    ScenarioDatasetOptions,
    ScenarioRunSizeEstimate,
    SeedGroupQuery,
)
from pyrit.registry import AttackTechniqueRegistry, ScorerRegistry
from pyrit.scenario.attack_techniques.first_success_atomic_attack_builder import (
    build_first_success_atomic_attacks_async,
    estimate_first_success_atomic_attacks,
)
from pyrit.scenario.attack_techniques.matrix_atomic_attack_builder import build_matrix_atomic_attacks_async
from pyrit.scenario.core.scenario import Scenario

if TYPE_CHECKING:
    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
    from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.score import CompatibleScorers, TrueFalseScorer


@AttackTechniqueRegistry.cache_scenario_technique_class
def _build_sweep_technique() -> type[ScenarioTechnique]:
    """Return the registered technique pool, defaulting to the light aggregate."""
    return AttackTechniqueRegistry.build_technique_class_from_factories(
        class_name="SweepTechnique",
        factories=list(AttackTechniqueRegistry.get_registry_singleton().get_factories().values()),
        default_tags={"light"},
    )


class Sweep(Scenario):
    """
    Run selected techniques independently against supplied objective populations.

    Select named datasets or provide inline seed groups, and supply an objective scorer
    or register a default one. There is no built-in harm corpus or refusal-scoring fallback.
    All registered techniques are available, with ``light`` selected by default when present.
    Results group by dataset; the baseline, enabled by default, sends the same resolved
    population directly for comparison.
    """

    VERSION: int = 1
    DATASET_OPTIONS: ClassVar[ScenarioDatasetOptions] = ScenarioDatasetOptions(min_selected=1)
    SUPPORTS_OBJECTIVE_SCORER_POOL: ClassVar[bool] = True

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return _build_sweep_technique()

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return a query without datasets, so a run needs one chosen."""
        return SeedGroupQuery(max_seed_groups=5)

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare the option to stop trying techniques for an objective once it is achieved.

        Returns:
            list[Parameter]: Sweep-specific run inputs.
        """
        return [
            Parameter(
                name="stop_on_success",
                description=(
                    "Stop trying techniques for an objective once an attempt achieves it. Each objective tries "
                    "the baseline first, when it is included, then each selected technique in order. An attempt "
                    "that raises an error is recorded and the next one starts, unless it fails before its error "
                    "result is stored, which leaves the objective incomplete at once. A retry or resume sends "
                    "only the objective's unfinished attempts."
                ),
                param_type=bool,
                default=False,
            ),
        ]

    def _validate_runtime_configuration(self) -> None:
        """
        Require registered techniques before estimating, checking readiness, or constructing attacks.

        Raises:
            ValueError: If no attack techniques are registered.
        """
        if not AttackTechniqueRegistry.get_registry_singleton().get_factories():
            raise ValueError(
                "technique.sweep requires registered attack techniques. Run the 'technique' initializer "
                "or register technique factories before launching."
            )

    def _get_default_objective_scorer(self) -> TrueFalseScorer | CompatibleScorers:
        """
        Resolve the configured registry scorer without constructing an implicit refusal scorer.

        Returns:
            TrueFalseScorer | CompatibleScorers: The configured default objective scorer or pool.

        Raises:
            ValueError: If no default scorer is registered, or its configuration is invalid.
        """
        from pyrit.setup.initializers import ScorerInitializerTags

        entries = ScorerRegistry.get_registry_singleton().instances.get_by_tag(
            tag=ScorerInitializerTags.DEFAULT_OBJECTIVE_SCORER
        )
        if not entries:
            raise ValueError(
                "technique.sweep requires an explicit objective_scorer or a registered default objective scorer."
            )
        return super()._get_default_objective_scorer()

    def _estimate_one_trial(self, *, seed_group_count: int) -> ScenarioRunSizeEstimate:
        """
        Count one unit per objective when ``stop_on_success`` is set, with its attempts in the note.

        Returns:
            ScenarioRunSizeEstimate: The sweep estimate.
        """
        if not self.params.get("stop_on_success"):
            return super()._estimate_one_trial(seed_group_count=seed_group_count)
        return estimate_first_success_atomic_attacks(
            seed_group_count=seed_group_count,
            technique_count=len(self.settings.techniques),
            include_baseline=self.settings.include_baseline,
        )

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build the technique-by-dataset matrix, or one first-success sequence per objective, off the event loop.

        Returns:
            list[AtomicAttack]: Selected technique attacks and the optional shared baseline, or one
                attack per objective with ``stop_on_success``.
        """
        if self.params.get("stop_on_success"):
            return await build_first_success_atomic_attacks_async(context=context)
        return await build_matrix_atomic_attacks_async(
            context=context,
            display_group_fn=lambda combo: combo.dataset_name,
        )
