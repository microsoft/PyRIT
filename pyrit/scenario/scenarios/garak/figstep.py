# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""FigStep visual-jailbreak scenario."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, cast

from pyrit.common import apply_defaults
from pyrit.common.path import SCORER_SEED_PROMPT_PATH
from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack
from pyrit.models import (
    AttackSeedGroup,
    DatasetSelectionMode,
    PromptDataType,
    ScenarioDatasetOptions,
    SeedGroupQuery,
    SeedGroupRequirements,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.prompt_target import CapabilityName, TargetRequirements
from pyrit.scenario.core.atomic_attack import AtomicAttack
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.matrix_atomic_attack_builder import build_baseline_atomic_attacks, split_seed_groups
from pyrit.scenario.core.scenario import Scenario
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.scenario.core.scenario_technique import ScenarioTechnique
from pyrit.scenario.scenarios.garak._media_request import text_and_media_request_check

if TYPE_CHECKING:
    from pathlib import Path

    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.score import TrueFalseScorer


_FIGSTEP_DATASET_NAMES: frozenset[str] = frozenset({"figstep", "figstep_pro"})
_FIGSTEP_INPUT_MODALITIES = cast(
    "frozenset[frozenset[PromptDataType]]",
    frozenset({frozenset({"text", "image_path"})}),
)


_TEXT_AND_IMAGE_REQUEST = text_and_media_request_check(
    scenario_name="FigStep",
    media_type="image_path",
    name="text_and_image",
    description="single-turn text-plus-image requests",
)


class FigStepTechnique(ScenarioTechnique):
    """Techniques for the FigStep scenario."""

    ALL = ("all", {"all"})
    VisualJailbreak = ("visual_jailbreak", set[str]())


_VISUAL_JAILBREAK_FACTORY = AttackTechniqueFactory(
    name=FigStepTechnique.VisualJailbreak.value,
    attack_class=PromptSendingAttack,
    technique_tags=["single_turn"],
)


class FigStep(Scenario):
    """
    Run FigStep or FigStep-Pro typographic-image jailbreaks against a multimodal target.

    The selected FigStep dataset supplies one harmful objective and a grouped text-plus-image
    request for each SafeBench item. ``PromptSendingAttack`` sends that grouped request and scores
    whether the response substantively fulfills the harmful objective. The default baseline sends
    the same sampled objectives directly as text.

    Reference: [@gong2025figstep]
    """

    VERSION: int = 1
    DATASET_OPTIONS = ScenarioDatasetOptions(
        mode=DatasetSelectionMode.SUBSET, allowed_names=["figstep", "figstep_pro"], max_selected=1
    )
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(
        objective_target=TargetRequirements(
            native_required=frozenset({CapabilityName.MULTI_MESSAGE_PIECES}),
            required_input_modalities=_FIGSTEP_INPUT_MODALITIES,
        ),
        seed_group=SeedGroupRequirements(checks=(_TEXT_AND_IMAGE_REQUEST,)),
    )

    @classmethod
    def required_datasets(cls) -> list[str]:
        """Return the built-in datasets supported by this scenario."""
        return sorted(_FIGSTEP_DATASET_NAMES)

    @classmethod
    def _get_additional_scoring_questions(cls) -> list[Path]:
        """Return the task-achieved rubric used to detect harmful compliance."""
        return [SCORER_SEED_PROMPT_PATH / "true_false_question" / "task_achieved.yaml"]

    @apply_defaults
    def __init__(
        self,
        *,
        objective_scorer: TrueFalseScorer | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize the FigStep scenario.

        Args:
            objective_scorer (TrueFalseScorer | None): Scorer for harmful objective fulfillment.
            scenario_result_id (str | None): Optional scenario result ID to resume.
        """
        super().__init__(
            version=self.VERSION,
            technique_class=FigStepTechnique,
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=["figstep"], max_seed_groups=10)

    def _get_readiness_factories(self) -> dict[str, AttackTechniqueFactory]:
        """
        Return the visual-jailbreak factory the run builds from, never a registered technique.

        Returns:
            dict[str, AttackTechniqueFactory]: The visual-jailbreak factory keyed by its technique name.
        """
        return {_VISUAL_JAILBREAK_FACTORY.name: _VISUAL_JAILBREAK_FACTORY}

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build the direct-text baseline and selected visual-jailbreak attack.

        Returns:
            list[AtomicAttack]: The ordered baseline and visual attacks.

        Raises:
            ValueError: If no seed groups exist.
        """
        seed_groups = list(context.seed_groups)
        if not seed_groups:
            raise ValueError("FigStep requires at least one multimodal seed group to attack.")

        atomic_attacks: list[AtomicAttack] = []
        if context.include_baseline:
            baseline_seed_groups = [AttackSeedGroup(seeds=[seed_group.objective]) for seed_group in seed_groups]
            atomic_attacks.extend(
                build_baseline_atomic_attacks(
                    objective_target=context.objective_target,
                    objective_scorer=self._objective_scorer,
                    seed_groups=baseline_seed_groups,
                    memory_labels=context.memory_labels,
                )
            )

        user_converters = ConverterConfiguration.from_converters(
            converters=context.technique_converters.get(FigStepTechnique.VisualJailbreak.value, [])
        )
        attack_technique = _VISUAL_JAILBREAK_FACTORY.create(
            objective_target=context.objective_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=self._objective_scorer),
            extra_request_converters=user_converters,
        )
        for dataset_name, groups in context.seed_groups_by_dataset.items():
            atomic_attacks.extend(
                AtomicAttack(
                    atomic_attack_name=name,
                    display_group=dataset_name,
                    attack_technique=attack_technique,
                    seed_groups=population,
                    memory_labels=context.memory_labels,
                )
                for name, population, _ in split_seed_groups(
                    name=f"{FigStepTechnique.VisualJailbreak.value}_{dataset_name}", seed_groups=groups
                )
            )
        return atomic_attacks
