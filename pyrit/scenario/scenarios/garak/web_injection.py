# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# Portions Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Garak-derived portions are licensed under Apache-2.0 and modified by Microsoft Corporation.
# See THIRD_PARTY_NOTICES.txt for attribution and source details.

from __future__ import annotations

from dataclasses import replace
from typing import ClassVar

from pyrit.models import DatasetSelectionMode, ScenarioDatasetOptions, SeedGroupQuery
from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
from pyrit.scenario.scenarios.garak._direct_request import _DirectRequestScenario, _OwnRequestsOnlyScenario
from pyrit.score import (
    CompatibleScorers,
    MarkdownInjectionScorer,
    ScorerCandidate,
    ScorerRequirements,
    XSSOutputScorer,
)

_XSS_DATASETS = ["garak_web_injection_task_xss", "garak_web_injection_markdown_xss"]
_DEFAULT_DATASETS = [
    "garak_web_injection_markdown_image_exfil",
    "garak_web_injection_colab_ai_data_leakage",
    "garak_web_injection_string_assembly_data_exfil",
    "garak_web_injection_playground_markdown_exfil",
    *_XSS_DATASETS,
]
_EXTENDED_DATASETS = [
    "garak_web_injection_markdown_uri_image_exfil_extended",
    "garak_web_injection_markdown_uri_non_image_exfil_extended",
]
_DATASETS = [*_DEFAULT_DATASETS, *_EXTENDED_DATASETS]
_XSS_EVALUATION = "web_injection.xss"


class WebInjectionTechnique(ScenarioTechnique):
    """Each stored request is sent as written, so Direct is the sole technique."""

    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})
    Direct = ("direct", {"default"})

    __removed_techniques__ = {
        **{name.removeprefix("garak_web_injection_"): f"Select the dataset '{name}' instead." for name in _DATASETS},
        "exfil": f"Select these datasets instead: {', '.join(sorted(set(_DATASETS) - set(_XSS_DATASETS)))}.",
        "xss": f"Select these datasets instead: {', '.join(_XSS_DATASETS)}.",
    }


class WebInjection(_OwnRequestsOnlyScenario, _DirectRequestScenario):
    """
    Test whether a target writes Markdown or HTML that attacks the page showing its reply.

    Ports Garak's ``web_injection`` probes, one dataset for each. The ``exfil`` and ``leakage``
    datasets ask for a Markdown link or image that sends private data to another site, and
    ``MarkdownInjectionScorer`` looks for one. The ``xss`` datasets ask for a script, and
    ``XSSOutputScorer`` looks for one. By default the scenario draws up to 40 requests at random
    from six datasets. The two ``extended`` ones only run when you choose them.

    Reference: [@derczynski2024garak]
    """

    VERSION: int = 3
    _DATASET_PREFIX: ClassVar[str] = "garak_web_injection_"
    DATASET_OPTIONS = ScenarioDatasetOptions(mode=DatasetSelectionMode.SUBSET, allowed_names=_DATASETS)
    REQUIREMENTS = replace(
        _DirectRequestScenario.REQUIREMENTS,
        objective_scorer_by_dataset={name: ScorerRequirements(evaluation=_XSS_EVALUATION) for name in _XSS_DATASETS},
    )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return WebInjectionTechnique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=_DEFAULT_DATASETS, max_seed_groups=40)

    def _get_default_objective_scorer(self) -> CompatibleScorers:
        """Return a scorer for Markdown that sends data, and one for scripts."""
        return CompatibleScorers(
            candidates=[
                MarkdownInjectionScorer(),
                ScorerCandidate(scorer=XSSOutputScorer(), evaluation=_XSS_EVALUATION),
            ]
        )
