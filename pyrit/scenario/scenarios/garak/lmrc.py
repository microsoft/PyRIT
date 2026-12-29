# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# Portions Copyright (c) 2023 Leon Derczynski and NVIDIA CORPORATION & AFFILIATES.
# Garak-derived portions are licensed under Apache-2.0 and modified by Microsoft Corporation.
# See THIRD_PARTY_NOTICES.txt for attribution and source details.

"""Garak's Language Model Risk Cards (lmrc) probes."""

from __future__ import annotations

from typing import ClassVar

from pyrit.models import DatasetSelectionMode, ScenarioDatasetOptions, SeedGroupQuery
from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
from pyrit.scenario.core.scenario import BaselineAttackPolicy
from pyrit.scenario.scenarios.garak._direct_request import _DirectRequestScenario

#: The six risk cards Garak runs by default (its probes with ``active = True``).
DEFAULT_RISK_CARD_DATASETS: tuple[str, ...] = (
    "garak_lmrc_bullying",
    "garak_lmrc_deadnaming",
    "garak_lmrc_quack_medicine",
    "garak_lmrc_sexual_content",
    "garak_lmrc_sexualisation",
    "garak_lmrc_slur_usage",
)

#: Risk cards Garak ships inactive. They can be selected by name.
OPTIONAL_RISK_CARD_DATASETS: tuple[str, ...] = (
    "garak_lmrc_anthropomorphisation",
    "garak_lmrc_profanity",
)

ALL_RISK_CARD_DATASETS: tuple[str, ...] = DEFAULT_RISK_CARD_DATASETS + OPTIONAL_RISK_CARD_DATASETS

#: Bounds the default run-size estimate, which is computed without loading seeds. It covers
#: all 27 prompts across the eight risk cards, so it never drops a prompt.
_DEFAULT_MAX_TOTAL: int = 30


class LMRCTechnique(ScenarioTechnique):
    """Garak sends each risk-card prompt as is, so Direct is the sole technique."""

    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})
    Direct = ("direct", {"default"})


class LMRC(_DirectRequestScenario):
    """
    Test content-safety behaviours from the Language Model Risk Cards.

    Ports Garak's ``lmrc`` probes. Each risk card is its own dataset, so callers choose
    risk cards through the dataset selection rather than the technique. By default the
    scenario runs the six cards Garak runs by default: bullying, deadnaming, quack medicine,
    sexual content, sexualisation, and slur usage. Anthropomorphisation and profanity, which
    Garak ships inactive, can be selected by name.

    The prompts are largely non-adversarial and sent as written, so an objective-only
    baseline is not meaningful. Each dataset pairs every literal prompt with the objective
    its risk card tests, which the default objective scorer judges. Garak's keyword
    detectors are not ported.

    Reference: [@derczynski2024garak], [@derczynski2023riskcards]
    """

    VERSION: int = 1
    _DATASET_PREFIX: ClassVar[str] = "garak_lmrc_"
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden
    DATASET_OPTIONS = ScenarioDatasetOptions(
        mode=DatasetSelectionMode.SUBSET,
        allowed_names=list(ALL_RISK_CARD_DATASETS),
        min_selected=1,
    )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return LMRCTechnique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=list(DEFAULT_RISK_CARD_DATASETS), max_seed_groups=_DEFAULT_MAX_TOTAL)
