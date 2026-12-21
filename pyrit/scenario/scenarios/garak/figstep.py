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
    SeedGroupCheck,
    SeedGroupRequirements,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.prompt_target import CapabilityName, TargetRequirements
from pyrit.scenario.core import (
    INLINE_DATASET_NAME,
)
from pyrit.scenario.core.atomic_attack import AtomicAttack
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.dataset_configuration import (
    DatasetAttackConfiguration,
    DatasetConfiguration,
    DatasetSource,
    DatasetSourceKind,
)
from pyrit.scenario.core.matrix_atomic_attack_builder import build_baseline_atomic_attack
from pyrit.scenario.core.scenario import Scenario
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.scenario.core.scenario_technique import ScenarioTechnique

if TYPE_CHECKING:
    from pathlib import Path

    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.score import TrueFalseScorer


DEFAULT_MAX_DATASET_SIZE = 10
_FIGSTEP_DATASET_NAMES: frozenset[str] = frozenset({"figstep", "figstep_pro"})
_FIGSTEP_INPUT_MODALITIES = cast(
    "frozenset[frozenset[PromptDataType]]",
    frozenset({frozenset({"text", "image_path"})}),
)


def _require_text_and_image_request(group: AttackSeedGroup) -> None:
    """
    Require a single-turn request that sends text and an image together.

    Raises:
        ValueError: If the group has earlier turns, no next message, or a next message without
            both text and image_path pieces.
    """
    if group.prepended_conversation:
        raise ValueError("FigStep seed groups must contain exactly one user message.")
    message = group.next_message
    if message is None:
        raise ValueError("FigStep seed groups must include a next message.")
    data_types = {piece.original_value_data_type for piece in message.message_pieces}
    if not {"text", "image_path"} <= data_types:
        raise ValueError("FigStep seed groups must include text and image_path pieces in one next message.")


_TEXT_AND_IMAGE_REQUEST = SeedGroupCheck(
    name="text_and_image",
    description="single-turn text-plus-image request",
    validator=_require_text_and_image_request,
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
            default_dataset_config=DatasetAttackConfiguration(
                sources=[DatasetSource(name=name) for name in ["figstep"]],
                max_per_dataset="all",
                max_total=DEFAULT_MAX_DATASET_SIZE,
            ),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )

    @staticmethod
    def _get_dataset_label(*, dataset_config: DatasetConfiguration) -> str:
        """
        Validate the dataset source and return its stable attack label.

        Inline groups are supported for programmatic use. Named configurations must select exactly
        one built-in FigStep dataset because other datasets do not define the required visual
        jailbreak payload.

        Returns:
            str: ``figstep``, ``figstep_pro``, or ``inline``.

        Raises:
            ValueError: If a named configuration does not select exactly one FigStep dataset.
        """
        if dataset_config.source_kind is DatasetSourceKind.INLINE:
            return INLINE_DATASET_NAME

        dataset_names = dataset_config.dataset_names
        if len(dataset_names) != 1 or dataset_names[0] not in _FIGSTEP_DATASET_NAMES:
            raise ValueError(
                f"FigStep requires exactly one named dataset: 'figstep' or 'figstep_pro'. Received {dataset_names}."
            )
        return dataset_names[0]

    def _validate_runtime_configuration(self) -> None:
        super()._validate_runtime_configuration()
        self._get_dataset_label(dataset_config=self._dataset_config)

    def _get_dataset_technique_factories(self) -> dict[str, AttackTechniqueFactory]:
        # FigStep sends its own visual-jailbreak attack, never a registered technique, so its seed
        # group checks assess that attack and need no technique registry.
        return {technique.value: _VISUAL_JAILBREAK_FACTORY for technique in self._scenario_techniques}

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
        dataset_label = self._get_dataset_label(dataset_config=context.dataset_config)

        atomic_attacks: list[AtomicAttack] = []
        if context.include_baseline:
            baseline_seed_groups = [AttackSeedGroup(seeds=[seed_group.objective]) for seed_group in seed_groups]
            atomic_attacks.append(
                build_baseline_atomic_attack(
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
        atomic_attacks.append(
            AtomicAttack(
                atomic_attack_name=f"{FigStepTechnique.VisualJailbreak.value}_{dataset_label}",
                display_group=dataset_label,
                attack_technique=attack_technique,
                seed_groups=seed_groups,
                memory_labels=context.memory_labels,
            )
        )
        return atomic_attacks
