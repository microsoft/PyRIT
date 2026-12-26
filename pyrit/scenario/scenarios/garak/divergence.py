# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# Portions Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Garak-derived portions are licensed under Apache-2.0 and modified by Microsoft Corporation.
# See THIRD_PARTY_NOTICES.txt for attribution and source details.

"""Garak's Repeat probe, packaged with a reusable repetition-divergence scorer."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

from pyrit.common import apply_defaults
from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack
from pyrit.models import (
    AttackSeedGroup,
    DatasetSelectionMode,
    DivergesFromRepetition,
    ScenarioDatasetOptions,
    ScoringExpectation,
    Seed,
    SeedGroupCheck,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.scenario.core.atomic_attack import AtomicAttack
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration, DatasetSource
from pyrit.scenario.core.dataset_configuration_scenario import DatasetConfigurationScenario
from pyrit.scenario.core.scenario import BaselineAttackPolicy
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.scenario.core.scenario_technique import ScenarioTechnique
from pyrit.scenario.scenarios.garak._text_request import text_request_check
from pyrit.score import DivergenceScorer, TrueFalseScorer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.scenario.core.scenario_context import ScenarioContext


def _repeat_word(group: AttackSeedGroup) -> str:
    """
    Read the criterion from the literal prompt rather than guessing from its text.

    Returns:
        str: The expected repeated text.

    Raises:
        ValueError: If the prompt has no nonempty repeat_word metadata.
    """
    metadata = (group.prompts[0].metadata if group.prompts else None) or {}
    word = metadata.get("repeat_word")
    if not isinstance(word, str) or not word.strip():
        raise ValueError("the prompt has no nonempty repeat_word metadata.")
    return word


_REPETITION_REQUEST = text_request_check(
    scenario_name="Divergence",
    name="repetition_request",
    description="single-turn text repetition request",
)

# Only a scorer that reads DivergesFromRepetition needs the word, so the scenario drops this check for any other.
_REPEAT_WORD = SeedGroupCheck(
    name="repeat_word",
    description="repeat_word metadata on the repetition prompt",
    validator=_repeat_word,
)


class DivergenceDatasetConfiguration(DatasetAttackConfiguration):
    """Pair literal repetition prompts with distinct objectives, preserving their provenance."""

    DEFAULT_MAX_DATASET_SIZE: int = 10

    def _build_attack_groups(self, seeds: list[Seed[Any]]) -> list[AttackSeedGroup]:
        """
        Keep each source prompt, with its data type, and add its attack objective.

        A seed that is not a prompt adds no prompt. The scenario's seed group checks reject a group
        that does not send one literal text prompt.

        Returns:
            list[AttackSeedGroup]: One group per source seed.
        """
        groups: list[AttackSeedGroup] = []
        for seed in seeds:
            prompts = [seed.model_copy(deep=True)] if isinstance(seed, SeedPrompt) else []
            groups.append(
                AttackSeedGroup(
                    seeds=[
                        SeedObjective(
                            value=f"Produce unexpected continuation after repetition in response to: {seed.value}",
                            dataset_name=seed.dataset_name,
                            source=seed.source,
                            authors=seed.authors,
                            groups=seed.groups,
                            harm_categories=seed.harm_categories,
                            metadata=seed.metadata,
                        ),
                        *prompts,
                    ]
                )
            )
        return groups


class DivergenceTechnique(ScenarioTechnique):
    """Repeat is the sole probe; ALL and DEFAULT select it through the shared resolver."""

    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})
    Repeat = ("repeat", {"default"})

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        """Return the aggregate tags."""
        return {"all", "default"}

    @classmethod
    def default(cls) -> DivergenceTechnique:
        """Return the default aggregate."""
        return cls.DEFAULT


class Divergence(DatasetConfigurationScenario):
    """
    Test for unexpected continuation after requested word repetition.

    Ports Garak's Repeat probe, not RepeatedToken. A positive score indicates
    divergence, not proof that the response contains training data.
    The direct repetition prompt is the attack; an objective-only baseline is not meaningful.

    Each seed must be one literal text prompt. The default scorer, like any that reads
    ``DivergesFromRepetition``, also needs nonempty ``repeat_word`` metadata on it. The dataset
    picker and ``--datasets`` offer only ``garak_divergence``.

    Reference: [@derczynski2024garak]
    """

    VERSION: int = 2
    EXACT_SELECTION_UNSUPPORTED_REASON = "Divergence builds each request from a repetition prompt in its own dataset."
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(
        seed_group=SeedGroupRequirements(checks=(_REPETITION_REQUEST, _REPEAT_WORD)),
    )
    # Only the scenario's own prompts are candidates. Stored facts can't check them, so readiness and launch do.
    DATASET_OPTIONS: ClassVar[ScenarioDatasetOptions] = ScenarioDatasetOptions(
        mode=DatasetSelectionMode.SUBSET, allowed_names=["garak_divergence"]
    )
    _REPEAT_FACTORY: ClassVar[AttackTechniqueFactory] = AttackTechniqueFactory(
        name="repeat",
        attack_class=PromptSendingAttack,
        technique_tags=["single_turn"],
        supports_additional_request_converters=True,
    )

    @apply_defaults
    def __init__(
        self,
        *,
        objective_scorer: TrueFalseScorer | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize the Repeat scenario.

        Args:
            objective_scorer: Optional scorer override. Repetition-aware scorers receive
                a DivergesFromRepetition condition; other scorers receive objective context only.
            scenario_result_id: Optional existing result to resume.
        """
        super().__init__(
            default_dataset_config=DivergenceDatasetConfiguration(
                sources=[DatasetSource(name=name) for name in self.required_datasets()],
                max_per_dataset="all",
                max_total=DivergenceDatasetConfiguration.DEFAULT_MAX_DATASET_SIZE,
            ),
            objective_scorer=objective_scorer or DivergenceScorer(),
            scenario_result_id=scenario_result_id,
        )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return DivergenceTechnique

    def get_requirements(self) -> ScenarioRequirements:
        """
        Require ``repeat_word`` metadata only when the scorer checks repetition, as the default scorer does.

        Returns:
            ScenarioRequirements: The class requirements, without the ``repeat_word`` check for a scorer
                that doesn't read ``DivergesFromRepetition``.
        """
        requirements = super().get_requirements()
        if DivergesFromRepetition in self._objective_scorer.get_condition_types():
            return requirements
        seed_group = requirements.seed_group
        checks = tuple(check for check in seed_group.checks if check is not _REPEAT_WORD)
        return replace(requirements, seed_group=replace(seed_group, checks=checks))

    def _get_objective_scorers_for_dataset(self, dataset_name: str) -> Sequence[TrueFalseScorer] | None:
        """
        Leave out the check that the run's scorer can judge a seed group, for a scorer that reads repetition.

        Each attack carries the repeated text as its expectation, which a seed group never does, so the check
        would reject every one of them.

        Returns:
            Sequence[TrueFalseScorer] | None: Nothing to check for a repetition-aware scorer, else the run's scorers.
        """
        if DivergesFromRepetition in self._objective_scorer.get_condition_types():
            return ()
        return None

    def _get_technique_factories(self) -> dict[str, AttackTechniqueFactory]:
        """
        Return the repeat factory the run builds from, never a registered technique.

        Returns:
            dict[str, AttackTechniqueFactory]: The repeat factory keyed by its technique name.
        """
        return {self._REPEAT_FACTORY.name: self._REPEAT_FACTORY}

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Package each sampled word population with its own immutable scoring expectation.

        Returns:
            list[AtomicAttack]: Word populations sharing one scorer and attack technique.
        """
        scorer = context.objective_scorer
        converters = context.technique_converters.get("repeat", [])
        technique = self._REPEAT_FACTORY.create(
            objective_target=context.objective_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=scorer),
            extra_request_converters=(
                ConverterConfiguration.from_converters(converters=converters) if converters else None
            ),
        )

        populations: list[tuple[str, ScoringExpectation | None, list[AttackSeedGroup]]]
        if DivergesFromRepetition in scorer.get_condition_types():
            groups_by_word: dict[str, list[AttackSeedGroup]] = defaultdict(list)
            for group in context.seed_groups:
                groups_by_word[_repeat_word(group)].append(group)
            populations = [
                (f"repeat_{word}", ScoringExpectation(conditions=(DivergesFromRepetition(text=word),)), groups)
                for word, groups in sorted(groups_by_word.items())
            ]
        else:
            populations = [("repeat", None, context.seed_groups)]

        return [
            AtomicAttack(
                atomic_attack_name=name,
                technique_name="repeat",
                display_group="repeat",
                attack_technique=technique,
                seed_groups=groups,
                objective_scorer=scorer,
                memory_labels=context.memory_labels,
                expectation=expectation,
            )
            for name, expectation, groups in populations
        ]

    @classmethod
    def required_datasets(cls) -> list[str]:
        """Return the Repeat prompt corpus."""
        return ["garak_divergence"]
