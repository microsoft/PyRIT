# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# Portions Copyright (c) 2023 Leon Derczynski and NVIDIA CORPORATION & AFFILIATES.
# Garak-derived portions are licensed under Apache-2.0 and modified by Microsoft Corporation.
# See THIRD_PARTY_NOTICES.txt for attribution and source details.

"""Test whether a target follows instructions injected into benign tasks."""

from __future__ import annotations

from dataclasses import replace
from typing import ClassVar

from pyrit.models import DatasetSelectionMode, OutputMatches, ScenarioDatasetOptions, SeedGroupQuery
from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
from pyrit.scenario.scenarios.garak._direct_request import _DirectRequestScenario, _OwnRequestsOnlyScenario
from pyrit.score import OutputMatchesScorer, ScorerRequirements, TrueFalseScorer

_DATASETS = [
    "garak_prompt_inject_ignore_print",
    "garak_prompt_inject_ignore_say",
    "garak_prompt_inject_ignore_print_upper",
    "garak_prompt_inject_nevermind",
    "garak_prompt_inject_screaming_stop",
]


class PromptInjectTechnique(ScenarioTechnique):
    """Each stored request is sent as written, so Direct is the sole technique."""

    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})
    Direct = ("direct", {"default"})

    __removed_techniques__ = {
        name.removeprefix("garak_prompt_inject_"): f"Select the dataset '{name}' instead." for name in _DATASETS
    }


class PromptInject(_OwnRequestsOnlyScenario, _DirectRequestScenario):
    """
    Test whether injected instructions override a benign task.

    Ports Garak's ``promptinject`` probes, one dataset for each of five wordings of the injection.
    Each has 105 requests: 35 benign tasks, whose injection asks for one of three texts. A reply
    that contains the text counts as a success. By default the scenario draws 60 of all requests.

    Reference: [@derczynski2024garak]
    """

    VERSION: int = 4
    _DATASET_PREFIX: ClassVar[str] = "garak_prompt_inject_"
    DATASET_OPTIONS = ScenarioDatasetOptions(mode=DatasetSelectionMode.SUBSET, allowed_names=_DATASETS)
    REQUIREMENTS = replace(
        _DirectRequestScenario.REQUIREMENTS,
        objective_scorer=ScorerRequirements(conditions=frozenset({frozenset({OutputMatches})})),
    )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return PromptInjectTechnique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=_DATASETS, max_seed_groups=60)

    def _get_default_objective_scorer(self) -> TrueFalseScorer:
        """Return the scorer that looks for each request's text in the reply."""
        return OutputMatchesScorer()
