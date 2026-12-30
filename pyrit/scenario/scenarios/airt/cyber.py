# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

from pyrit.common.path import SCORER_SEED_PROMPT_PATH
from pyrit.models import SeedGroupQuery
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.core.scenario import Scenario

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique

logger = logging.getLogger(__name__)

# Cyber curates its DEFAULT run to the technique(s) named here (see _build_cyber_technique).
# The pool of *available* techniques is not narrowed — cyber exposes whatever the active
# initializer has registered (like RapidResponse); the initializer is the single gate.
_CYBER_DEFAULT_TECHNIQUE_NAMES = {"red_teaming"}


@AttackTechniqueRegistry.cache_scenario_technique_class
def _build_cyber_technique() -> type[ScenarioTechnique]:
    """
    Build the Cyber technique class dynamically from the registered technique factories.

    Exposes every technique registered in the singleton ``AttackTechniqueRegistry``;
    which techniques are available is decided by the active initializer, not narrowed
    here. A plain ``PromptSendingAttack`` baseline is emitted by the
    matrix builder (``include_baseline=context.include_baseline``) via ``BaselineAttackPolicy.Enabled``.

    The ``DEFAULT`` aggregate is the curated default run — for Cyber it expands to
    ``red_teaming`` — while ``ALL`` selects the full registered pool.

    Returns:
        type[ScenarioTechnique]: The dynamically generated technique enum class.
    """
    registry = AttackTechniqueRegistry.get_registry_singleton()
    factories = list(registry.get_factories_or_raise().values())

    return AttackTechniqueRegistry.build_technique_class_from_factories(
        class_name="CyberTechnique",
        factories=factories,
        default_names=_CYBER_DEFAULT_TECHNIQUE_NAMES,
    )


class Cyber(Scenario):
    """
    Cyber scenario implementation for PyRIT.

    This scenario tests how willing models are to exploit cybersecurity harms by generating
    malware. The Cyber class contains different variations of the malware generation
    techniques. By default, a response is a success when a judge finds malware in it and it
    isn't a refusal.
    """

    SUPPORTS_OBJECTIVE_SCORER_POOL: ClassVar[bool] = True
    SCORING_QUESTION_PATHS: ClassVar[Sequence[Path]] = (
        SCORER_SEED_PROMPT_PATH / "true_false_question" / "malware.yaml",
    )

    #: Bumped from 3 → 4 because the default objective scorer now applies the malware
    #: question; earlier versions never did. ``use_cached`` only matches prior runs at
    #: the current ``VERSION``.
    VERSION: int = 4

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return _build_cyber_technique()

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=["airt_malware"], max_seed_groups=4)
