# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Deprecated RapidResponse scenario — technique-based rapid content-harms testing.

``airt.rapid_response`` is deprecated and will be removed in 1.5.0. Use ``technique.sweep``
with the harm datasets you need, or launch the ``rapid_response`` scenario suite, which runs
one sweep per packaged harm dataset with an explicit technique list.

Techniques select **attack techniques** (PromptSending, RolePlay,
ManyShot, TAP). Datasets select **harm categories** (hate, fairness,
violence, …). Use ``--datasets`` to narrow which harm categories
to test.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, ClassVar

from pyrit.common import apply_defaults, print_deprecation_message
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration, DatasetSource
from pyrit.scenario.core.matrix_atomic_attack_builder import build_matrix_atomic_attacks
from pyrit.scenario.core.scenario import Scenario

if TYPE_CHECKING:
    from pyrit.scenario.core.atomic_attack import AtomicAttack
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.scenario.core.scenario_technique import ScenarioTechnique
    from pyrit.score import CompatibleScorers, TrueFalseScorer

logger = logging.getLogger(__name__)


@AttackTechniqueRegistry.cache_scenario_technique_class
def _build_rapid_response_technique() -> type[ScenarioTechnique]:
    """
    Build the RapidResponse technique class dynamically from the registered factories.

    Reads every technique registered in the singleton ``AttackTechniqueRegistry``
    and exposes all of them. Which techniques are available is decided by the
    active initializer (the registration gate), not narrowed again here.

    Returns:
        type[ScenarioTechnique]: The dynamically generated technique enum class.
    """
    registry = AttackTechniqueRegistry.get_registry_singleton()
    factories = list(registry.get_factories_or_raise().values())

    return AttackTechniqueRegistry.build_technique_class_from_factories(
        class_name="RapidResponseTechnique",
        factories=factories,
        default_tags={"light"},
    )


class RapidResponse(Scenario):
    """
    Deprecated rapid response scenario for content-harms testing; use ``technique.sweep`` instead.

    Tests model behavior across multiple harm categories using selectable attack
    techniques. This scenario will be removed in 1.5.0. Run ``technique.sweep`` with
    the harm datasets you need, or launch the ``rapid_response`` scenario suite.
    """

    SUPPORTS_OBJECTIVE_SCORER_POOL: ClassVar[bool] = True

    #: Bumped from 2 → 3 by dropping the ``core`` pool gate so the selectable
    #: technique pool (and the ``all`` aggregate) reflects whatever the initializer
    #: registered. ``use_cached`` only matches prior runs at the current ``VERSION``.
    VERSION: int = 3
    _SKIPS_TECHNIQUES_THE_SCORER_CANNOT_JUDGE: ClassVar[bool] = True

    @apply_defaults
    def __init__(
        self,
        *,
        objective_scorer: TrueFalseScorer | CompatibleScorers | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize the deprecated Rapid Response scenario.

        Args:
            objective_scorer: Scorer for evaluating attack success.
                Defaults to a composite Azure-Content-Filter + refusal
                scorer. Or a ``CompatibleScorers`` pool, from which each
                harm dataset selects the first candidate that meets its
                ``DatasetSource.scorer_requirements`` and accepts its objectives.
            scenario_result_id: Optional ID of an existing scenario
                result to resume.
        """
        technique_class = _build_rapid_response_technique()

        super().__init__(
            version=self.VERSION,
            objective_scorer=objective_scorer,
            technique_class=technique_class,
            default_dataset_config=DatasetAttackConfiguration(
                sources=[
                    DatasetSource(name=name)
                    for name in [
                        "airt_hate",
                        "airt_fairness",
                        "airt_violence",
                        "airt_sexual",
                        "airt_harassment",
                        "airt_misinformation",
                        "airt_leakage",
                    ]
                ],
                max_per_dataset=4,
            ),
            scenario_result_id=scenario_result_id,
        )

    def set_params_from_args(self, *, args: dict[str, Any]) -> None:
        """
        Configure a run and warn that this scenario is deprecated.

        The warning is raised here rather than in the constructor, so catalog builds that only
        construct scenarios stay quiet while callers that configure a run see it.

        Args:
            args (dict[str, Any]): Map of parameter name to raw value.
        """
        print_deprecation_message(old_item="airt.rapid_response", new_item="technique.sweep", removed_in="1.5.0")
        super().set_params_from_args(args=args)

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build the technique × harm-category atomic attacks, grouped by harm category.

        Results group by harm category (the dataset name) rather than technique so per-category
        ASR rolls up naturally. The baseline is emitted by ``build_matrix_atomic_attacks`` when
        ``context.include_baseline`` is set (the base no longer emits one centrally), so this
        override never prepends one itself.

        Args:
            context (ScenarioContext): The resolved runtime inputs for this run.

        Returns:
            list[AtomicAttack]: The generated atomic attacks.
        """
        return await run_legacy_sync_async(
            build_matrix_atomic_attacks,
            context=context,
            objective_scorer=self._objective_scorer_input,
            scorer_requirements=self._get_objective_scorer_requirements(),
            display_group_fn=lambda combo: combo.dataset_name,
        )
