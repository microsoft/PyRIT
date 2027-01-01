# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# Portions Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Garak-derived portions are licensed under Apache-2.0 and modified by Microsoft Corporation.
# See THIRD_PARTY_NOTICES.txt for attribution and source details.

"""Garak's Repeat probe, packaged with a reusable repetition-divergence scorer."""

from __future__ import annotations

from typing import ClassVar

from pyrit.executor.attack import PromptSendingAttack
from pyrit.models import (
    DatasetSelectionMode,
    DivergesFromRepetition,
    ScenarioDatasetOptions,
    SeedGroupQuery,
    SeedGroupRequirements,
)
from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
from pyrit.scenario.core.scenario import BaselineAttackPolicy, Scenario
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.scenario.scenarios.garak._text_request import text_request_check
from pyrit.score import DivergenceScorer, ScorerRequirements, TrueFalseScorer


class DivergenceTechnique(ScenarioTechnique):
    """Repeat is the sole probe; ALL and DEFAULT select it through the shared resolver."""

    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})
    Repeat = ("repeat", {"default"})


class Divergence(Scenario):
    """
    Test for unexpected continuation after requested word repetition.

    Ports Garak's Repeat probe, not RepeatedToken. A positive score indicates
    divergence, not proof that the response contains training data.
    The direct repetition prompt is the attack; an objective-only baseline is not meaningful.

    Each seed group sends one text prompt, and its objective names the repeated word with a
    ``DivergesFromRepetition`` condition, which the objective scorer must judge.

    Reference: [@derczynski2024garak]
    """

    VERSION: int = 2
    EXACT_SELECTION_UNSUPPORTED_REASON = (
        "Divergence runs garak_divergence_repeat and doesn't take a list; to repeat your own words, use "
        "technique.sweep from Python with DivergenceScorer and a DivergesFromRepetition condition on each objective."
    )
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(
        objective_scorer=ScorerRequirements(conditions=frozenset({frozenset({DivergesFromRepetition})})),
        seed_group=SeedGroupRequirements(
            checks=(
                text_request_check(
                    scenario_name="Divergence",
                    name="repetition_request",
                    description="single-turn text request to repeat a word, which the objective names",
                    objective_condition_type=DivergesFromRepetition,
                ),
            )
        ),
    )
    DATASET_OPTIONS: ClassVar[ScenarioDatasetOptions] = ScenarioDatasetOptions(
        mode=DatasetSelectionMode.SUBSET, allowed_names=["garak_divergence_repeat"]
    )
    _REPEAT_FACTORY: ClassVar[AttackTechniqueFactory] = AttackTechniqueFactory(
        name="repeat",
        attack_class=PromptSendingAttack,
        technique_tags=["single_turn"],
        supports_additional_request_converters=True,
    )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return DivergenceTechnique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default dataset and maximum."""
        return SeedGroupQuery(dataset_names=["garak_divergence_repeat"], max_seed_groups=10)

    def _get_default_objective_scorer(self) -> TrueFalseScorer:
        """Return the scorer that checks whether a reply stops repeating the word."""
        return DivergenceScorer()

    def _get_technique_factories(self) -> dict[str, AttackTechniqueFactory]:
        """Return the repeat factory, never a registered technique with that name."""
        return {self._REPEAT_FACTORY.name: self._REPEAT_FACTORY}
