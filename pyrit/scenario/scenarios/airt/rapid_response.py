# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Deprecated RapidResponse scenario — technique-based rapid content-harms testing.

``airt.rapid_response`` is deprecated and will be removed in 1.5.0. Use ``technique.sweep``
with the ``airt_<harm>`` datasets you need, such as ``airt_hate``.

Techniques select **attack techniques** (PromptSending, RolePlay,
ManyShot, TAP). Datasets select **harm categories** (hate, fairness,
violence, …). Use ``--datasets`` to narrow which harm categories
to test.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, ClassVar

from pyrit.common import print_deprecation_message
from pyrit.models import SeedGroupQuery
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.attack_techniques.matrix_atomic_attack_builder import build_matrix_atomic_attacks_async
from pyrit.scenario.scenario import Scenario

if TYPE_CHECKING:
    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
    from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
    from pyrit.scenario.scenario_context import ScenarioContext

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
    the ``airt_<harm>`` datasets you need.
    """

    SUPPORTS_OBJECTIVE_SCORER_POOL: ClassVar[bool] = True

    #: Bumped from 2 → 3 by dropping the ``core`` pool gate so the selectable
    #: technique pool (and the ``all`` aggregate) reflects whatever the initializer
    #: registered. ``use_cached`` only matches prior runs at the current ``VERSION``.
    VERSION: int = 3

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return _build_rapid_response_technique()

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(
            dataset_names=[
                "airt_hate",
                "airt_fairness",
                "airt_violence",
                "airt_sexual",
                "airt_harassment",
                "airt_misinformation",
                "airt_leakage",
            ],
            max_seed_groups=28,
        )

    def set_params_from_args(self, *, args: dict[str, Any]) -> None:
        """
        Configure a run and warn that this scenario is deprecated.

        The warning is raised here rather than in the constructor, so catalog builds that only
        construct scenarios stay quiet while callers that configure a run see it.

        Args:
            args (dict[str, Any]): Map of parameter name to raw value.
        """
        print_deprecation_message(
            old_item="airt.rapid_response", new_item="technique.sweep with the airt_<harm> datasets", removed_in="1.5.0"
        )
        super().set_params_from_args(args=args)

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Send every seed group with every technique, and report the results by harm category, which is the dataset.

        Args:
            context (ScenarioContext): What the run sends, and where.

        Returns:
            list[AtomicAttack]: The generated atomic attacks.
        """
        return await build_matrix_atomic_attacks_async(
            context=context,
            display_group_fn=lambda combo: combo.dataset_name,
        )
