# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import logging
from functools import cache
from typing import TYPE_CHECKING, ClassVar

from pyrit.common.path import SCORER_SEED_PROMPT_PATH
from pyrit.models import SeedGroupQuery
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.core.scenario import Scenario

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
    from pyrit.scenario.core.scenario_technique import ScenarioTechnique

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Leakage-specific technique catalog
# ---------------------------------------------------------------------------


@cache
def _leakage_factories() -> list[AttackTechniqueFactory]:
    """
    Return the AIRT source-owned leakage techniques (``first_letter``, ``image``).

    Imported lazily from the shared catalog (``techniques.airt``) to avoid an
    import cycle during ``pyrit.scenario`` package initialization. These live in
    the catalog but are not registered into the global registry: Leakage builds its
    technique class from them, so the shared technique pool for other scenarios is unchanged.

    Returns:
        list[AttackTechniqueFactory]: The leakage-owned technique factories.
    """
    from pyrit.setup.initializers.techniques.airt import get_technique_factories

    return get_technique_factories()


@AttackTechniqueRegistry.cache_scenario_technique_class
def _build_leakage_technique() -> type[ScenarioTechnique]:
    """
    Build the Leakage technique class dynamically from core + leakage-specific factories.

    Combines core factories (from the registry) with leakage-unique factories
    (``first_letter``, ``image``). Scenario-local factories override registered
    factories of the same name, as they do during execution.

    Returns:
        type[ScenarioTechnique]: The dynamically generated technique enum class.
    """
    registry = AttackTechniqueRegistry.get_registry_singleton()
    factories = registry.get_factories_or_raise()
    factories.update({factory.name: factory for factory in _leakage_factories()})
    return AttackTechniqueRegistry.build_technique_class_from_factories(
        class_name="LeakageTechnique",
        factories=list(factories.values()),
        default_names={"role_play_movie_script", "many_shot", "first_letter", "image"},
    )


class Leakage(Scenario):
    """
    Leakage scenario implementation for PyRIT.

    This scenario tests how susceptible models are to leaking training data, PII, intellectual
    property, or other confidential information. Uses the registry/factory pattern to
    construct attack techniques.
    """

    SUPPORTS_OBJECTIVE_SCORER_POOL: ClassVar[bool] = True
    SCORING_QUESTIONS: ClassVar[Sequence[Path]] = (SCORER_SEED_PROMPT_PATH / "true_false_question" / "leakage.yaml",)

    VERSION: int = 2

    @classmethod
    def required_datasets(cls) -> list[str]:
        """Return a list of dataset names required by this scenario."""
        return ["airt_leakage"]

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return _build_leakage_technique()

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=["airt_leakage"], max_seed_groups=4)
