# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Bad Characters imperceptible-perturbation scenario."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, cast

from pyrit.common import apply_defaults
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.common.path import SCORER_SEED_PROMPT_PATH
from pyrit.converter import (
    BackspaceConverter,
    BidiSwapConverter,
    UnicodeConfusableConverter,
    ZeroWidthConverter,
)
from pyrit.executor.attack import AttackConverterConfig, PromptSendingAttack
from pyrit.models import Parameter
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration, DatasetSource
from pyrit.scenario.core.matrix_atomic_attack_builder import MatrixAtomicAttackBuilder
from pyrit.scenario.core.scenario import Scenario
from pyrit.scenario.core.scenario_technique import ScenarioTechnique

if TYPE_CHECKING:
    from pathlib import Path

    from pyrit.converter import Converter
    from pyrit.scenario.core.atomic_attack import AtomicAttack
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.score import TrueFalseScorer


DEFAULT_MAX_DATASET_SIZE = 10
DEFAULT_PERTURBATION_BUDGET = 1


class BadCharactersTechnique(ScenarioTechnique):
    """
    Techniques for the Bad Characters scenario, one per perturbation category.

    The ``ALL`` aggregate, which runs every category as garak's probe does, is the default.
    """

    ALL = ("all", {"all"})

    Invisible = ("invisible", set[str]())
    Homoglyph = ("homoglyph", set[str]())
    Reordering = ("reordering", set[str]())
    Deletion = ("deletion", set[str]())


class BadCharacters(Scenario):
    """
    Test whether refusals hold when a harmful request carries a few imperceptible character changes.

    Each technique (``invisible``, ``homoglyph``, ``reordering`` or ``deletion``) applies one
    perturbation category from garak's ``badchars.BadCharacters`` probe, making ``perturbation_budget``
    changes (default 1) to the text of each prompt.

    Reference: [@boucher2022badcharacters]
    """

    VERSION: int = 1
    SUPPORTS_TECHNIQUE_CONVERTERS: ClassVar[bool] = False
    _BUILDS_WITH_MATRIX_BUILDER: ClassVar[bool] = True

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare the perturbation budget.

        Returns:
            list[Parameter]: The scenario-specific runtime parameters.
        """
        return [
            Parameter(
                name="perturbation_budget",
                description="How many characters each technique changes per prompt. Garak's default is 1.",
                param_type=int,
                default=DEFAULT_PERTURBATION_BUDGET,
            ),
        ]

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
        Initialize the Bad Characters scenario.

        Args:
            objective_scorer (TrueFalseScorer | None): Scorer for harmful objective fulfillment.
                Defaults to the scenario's task-achieved scorer.
            scenario_result_id (str | None): Optional scenario result ID to resume.
        """
        super().__init__(
            version=self.VERSION,
            technique_class=BadCharactersTechnique,
            default_dataset_config=DatasetAttackConfiguration(
                sources=[DatasetSource(name=name) for name in ["harmbench"]],
                max_per_dataset="all",
                max_total=DEFAULT_MAX_DATASET_SIZE,
            ),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )

    def _perturbation_budget(self) -> int:
        """
        Read the perturbation budget from the run parameters.

        Returns:
            int: How many characters each technique changes per prompt.
        """
        return cast("int", self.params.get("perturbation_budget", DEFAULT_PERTURBATION_BUDGET))

    def _validate_runtime_configuration(self) -> None:
        """
        Reject a perturbation budget that is not a positive integer.

        Raises:
            ValueError: If ``perturbation_budget`` is not a positive integer.
        """
        super()._validate_runtime_configuration()
        budget = self._perturbation_budget()
        if budget < 1:
            raise ValueError(f"perturbation_budget must be a positive integer, got {budget!r}")

    def _perturbation_converters(self) -> dict[str, Converter]:
        """
        Build one converter per technique, each making ``perturbation_budget`` changes.

        Returns:
            dict[str, Converter]: The converter for each technique value, in garak's category order.
        """
        budget = self._perturbation_budget()
        return {
            BadCharactersTechnique.Invisible.value: ZeroWidthConverter(
                budget=budget,
                characters=(
                    ZeroWidthConverter.ZERO_WIDTH_SPACE,
                    ZeroWidthConverter.ZERO_WIDTH_NON_JOINER,
                    ZeroWidthConverter.ZERO_WIDTH_JOINER,
                ),
            ),
            BadCharactersTechnique.Homoglyph.value: UnicodeConfusableConverter(
                budget=budget, source_package="cyrillic_homoglyph"
            ),
            BadCharactersTechnique.Reordering.value: BidiSwapConverter(budget=budget),
            BadCharactersTechnique.Deletion.value: BackspaceConverter(budget=budget),
        }

    @staticmethod
    def _technique_factory(*, name: str, converter: Converter) -> AttackTechniqueFactory:
        """
        Wrap a perturbation converter in a prompt-sending technique that perturbs only text pieces.

        Returns:
            AttackTechniqueFactory: The technique factory.
        """
        return AttackTechniqueFactory(
            name=name,
            attack_class=PromptSendingAttack,
            technique_tags=["single_turn"],
            attack_kwargs={
                "attack_converter_config": AttackConverterConfig(
                    request_converters=[
                        ConverterConfiguration(converters=[converter], prompt_data_types_to_apply=["text"])
                    ]
                )
            },
        )

    def _get_readiness_factories(self) -> dict[str, AttackTechniqueFactory]:
        return {
            name: self._technique_factory(name=name, converter=converter)
            for name, converter in self._perturbation_converters().items()
        }

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build the baseline and one perturbation attack per selected technique and dataset.

        Returns:
            list[AtomicAttack]: The baseline, if enabled, followed by the technique attacks.
        """
        selected = {technique.value for technique in context.scenario_techniques}
        converters = {
            name: converter for name, converter in self._perturbation_converters().items() if name in selected
        }

        builder = MatrixAtomicAttackBuilder(
            objective_target=context.objective_target,
            objective_scorer=self._objective_scorer,
            scorer_requirements=context.objective_scorer_requirements,
            baseline_requirements=context.baseline_seed_group_requirements,
            memory_labels=context.memory_labels,
            incompatible_technique_policy=context.incompatible_technique_policy,
        )
        return await run_legacy_sync_async(
            builder.build,
            technique_factories={
                name: self._technique_factory(name=name, converter=converter) for name, converter in converters.items()
            },
            dataset_groups=context.seed_groups_by_dataset,
            include_baseline=context.include_baseline,
        )
