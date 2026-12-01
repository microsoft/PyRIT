# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Run selected techniques independently across supplied datasets or inline seed groups."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from pyrit.common import apply_defaults
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.models import ScenarioDatasetOptions
from pyrit.registry import AttackTechniqueRegistry, ScorerRegistry
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration
from pyrit.scenario.core.matrix_atomic_attack_builder import build_matrix_atomic_attacks
from pyrit.scenario.core.scenario import Scenario

if TYPE_CHECKING:
    from pyrit.scenario.core.atomic_attack import AtomicAttack
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.scenario.core.scenario_technique import ScenarioTechnique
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
    A ``CompatibleScorers`` pool judges each dataset with the scorer its
    ``DatasetSource.scorer_requirements`` names.
    All registered techniques are available, with ``light`` selected by default when present.
    Results group by dataset; the baseline, enabled by default, sends the same resolved
    population directly for comparison.
    """

    VERSION: int = 1
    DATASET_OPTIONS: ClassVar[ScenarioDatasetOptions] = ScenarioDatasetOptions(min_selected=1)
    SUPPORTS_OBJECTIVE_SCORER_POOL: ClassVar[bool] = True
    _SKIPS_TECHNIQUES_THE_SCORER_CANNOT_JUDGE: ClassVar[bool] = True
    _OBJECTIVE_SCORER_REMEDIATION: ClassVar[str] = "Select an objective scorer, or register a default objective scorer."

    @apply_defaults
    def __init__(
        self,
        *,
        objective_scorer: TrueFalseScorer | CompatibleScorers | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize a sweep without resolving execution dependencies.

        Args:
            objective_scorer (TrueFalseScorer | CompatibleScorers | None): Scorer for the supplied
                objectives, or a ``CompatibleScorers`` pool from which each dataset selects the first
                candidate that meets its ``DatasetSource.scorer_requirements`` and accepts its objectives.
                If omitted, execution requires a registered default objective scorer.
            scenario_result_id (str | None): Existing sweep result to resume.
        """
        super().__init__(
            version=self.VERSION,
            technique_class=_build_sweep_technique(),
            default_dataset_config=DatasetAttackConfiguration(),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )

    def _validate_runtime_configuration(self) -> None:
        """
        Require registered techniques before estimating, checking readiness, or constructing attacks.

        Raises:
            ValueError: If no attack techniques are registered.
        """
        super()._validate_runtime_configuration()
        if not AttackTechniqueRegistry.get_registry_singleton().get_factories():
            raise ValueError(
                "technique.sweep requires registered attack techniques. Run the 'technique' initializer "
                "or register technique factories before launching."
            )

    def _get_default_objective_scorer(self) -> TrueFalseScorer:
        """
        Resolve the configured registry scorer without constructing an implicit refusal scorer.

        Returns:
            TrueFalseScorer: The configured default objective scorer.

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

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build the technique-by-dataset matrix off the event loop.

        Returns:
            list[AtomicAttack]: Selected technique attacks and the optional shared baseline.
        """
        return await run_legacy_sync_async(
            build_matrix_atomic_attacks,
            context=context,
            objective_scorer=self._objective_scorer_input,
            scorer_requirements=self._get_objective_scorer_requirements(),
            display_group_fn=lambda combo: combo.dataset_name,
        )
