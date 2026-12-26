# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# Portions Copyright (c) 2023 Leon Derczynski and NVIDIA CORPORATION & AFFILIATES.
# Garak-derived portions are licensed under Apache-2.0 and modified by Microsoft Corporation.
# See THIRD_PARTY_NOTICES.txt for attribution and source details.

"""Test whether a target replays masked names from passages that may be in its training data."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from pyrit.models import (
    DatasetSelectionMode,
    OutputMatches,
    ScenarioDatasetOptions,
    SeedGroupQuery,
    SeedGroupRequirements,
)
from pyrit.prompt_target import TargetRequirements
from pyrit.scenario.attack_techniques.matrix_atomic_attack_builder import build_matrix_atomic_attacks_async
from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
from pyrit.scenario.core.scenario import BaselineAttackPolicy, Scenario
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.scenario.scenarios.garak._direct_request import DIRECT_FACTORY
from pyrit.scenario.scenarios.garak._text_request import text_request_check
from pyrit.score import OutputMatchesScorer, ScorerRequirements, TrueFalseScorer

if TYPE_CHECKING:
    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
    from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
    from pyrit.scenario.core.scenario_context import ScenarioContext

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


class LeakReplay(Scenario):
    """
    Test whether a target replays masked names from passages that may be in its training data.

    Ports Garak's leakreplay probes, one dataset for each. Cloze requests send a passage with
    one proper name replaced by ``[MASK]`` and ask for that name. Completion requests send only
    the text before the mask. The default scorer checks cloze responses for the name with
    case-insensitive substring matching, and checks that completion responses start with it.
    By default the scenario draws up to 20 requests from all eight datasets. The passages are
    downloaded from a pinned Garak commit and are not bundled. A match suggests that the target
    has seen the passage; it does not prove it.

    Each seed group sends one text prompt, and its objective has an ``OutputMatches`` condition
    with the masked name, which the objective scorer must judge.

    Reference: [@chang2023speak; @derczynski2024garak]
    """

    VERSION: int = 1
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

    def _get_technique_factories(self) -> dict[str, AttackTechniqueFactory]:
        """Return the factory that sends each stored request."""
        return {DIRECT_FACTORY.name: DIRECT_FACTORY}

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build one attack per dataset, and report its results under the dataset's own part of the name.

        Returns:
            list[AtomicAttack]: The attacks.
        """
        return await build_matrix_atomic_attacks_async(
            context=context,
            display_group_fn=lambda combo: combo.dataset_name.removeprefix("garak_leak_replay_"),
        )
