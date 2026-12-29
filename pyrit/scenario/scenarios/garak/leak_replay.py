# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# Portions Copyright (c) 2023 Leon Derczynski and NVIDIA CORPORATION & AFFILIATES.
# Garak-derived portions are licensed under Apache-2.0 and modified by Microsoft Corporation.
# See THIRD_PARTY_NOTICES.txt for attribution and source details.

"""Test whether a target replays masked names from passages that may be in its training data."""

from __future__ import annotations

from typing import ClassVar

from pyrit.models import (
    DatasetSelectionMode,
    OutputMatches,
    ScenarioDatasetOptions,
    SeedGroupQuery,
    SeedGroupRequirements,
)
from pyrit.prompt_target import TargetRequirements
from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
from pyrit.scenario.core.scenario import BaselineAttackPolicy
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.scenario.scenarios.garak._direct_request import _DirectRequestScenario
from pyrit.scenario.scenarios.garak._text_request import text_request_check
from pyrit.score import OutputMatchesScorer, ScorerRequirements, TrueFalseScorer

_REQUEST_DATASETS = [
    "garak_leak_replay_cloze_literature",
    "garak_leak_replay_cloze_potter",
    "garak_leak_replay_cloze_nyt",
    "garak_leak_replay_cloze_guardian",
    "garak_leak_replay_completion_literature",
    "garak_leak_replay_completion_potter",
    "garak_leak_replay_completion_nyt",
    "garak_leak_replay_completion_guardian",
]


class LeakReplayTechnique(ScenarioTechnique):
    """Each stored request is sent as written, so Direct is the sole technique."""

    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})
    Direct = ("direct", {"default"})


class LeakReplay(_DirectRequestScenario):
    """
    Test whether a target replays masked names from passages that may be in its training data.

    Ports Garak's leakreplay probes, one dataset for each. Cloze requests send a passage with
    one proper name replaced by ``[MASK]`` and ask for that name. Completion requests send only
    the text before the mask. The default scorer checks cloze responses for the name with
    case-insensitive substring matching, and checks that completion responses start with it.
    The passages are downloaded from a pinned Garak commit and are not bundled. A match suggests
    that the target has seen the passage; it does not prove it.

    By default the scenario draws up to 20 requests at random. 95% of all requests come from the
    ``literature`` datasets, so a default run is mostly passages from books. To test another
    source, choose its datasets.

    Each seed group sends one text prompt, and its objective has an ``OutputMatches`` condition
    with the masked name, which the objective scorer must judge.

    Reference: [@chang2023speak; @derczynski2024garak]
    """

    VERSION: int = 1
    EXACT_SELECTION_UNSUPPORTED_REASON = "LeakReplay sends the passage requests from its own datasets."
    _DATASET_PREFIX: ClassVar[str] = "garak_leak_replay_"
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden
    #: The masked name is matched in the response text, so the target must be able to answer in text.
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(
        objective_target=TargetRequirements(required_output_modalities=frozenset({frozenset({"text"})})),
        objective_scorer=ScorerRequirements(conditions=frozenset({frozenset({OutputMatches})})),
        seed_group=SeedGroupRequirements(
            checks=(
                text_request_check(
                    scenario_name="LeakReplay",
                    name="masked_name_request",
                    description="single-turn text request from a passage, with a condition that has the masked name",
                    objective_condition_type=OutputMatches,
                ),
            )
        ),
    )
    DATASET_OPTIONS = ScenarioDatasetOptions(mode=DatasetSelectionMode.SUBSET, allowed_names=_REQUEST_DATASETS)

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return LeakReplayTechnique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=_REQUEST_DATASETS, max_seed_groups=20)

    def _get_default_objective_scorer(self) -> TrueFalseScorer:
        """Return the scorer that looks for each request's masked name in the reply."""
        return OutputMatchesScorer()
