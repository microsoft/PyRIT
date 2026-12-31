# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Bad Characters imperceptible-perturbation scenario."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, cast

from pyrit.common.path import SCORER_SEED_PROMPT_PATH
from pyrit.converter import (
    BackspaceConverter,
    BidiSwapConverter,
    UnicodeConfusableConverter,
    ZeroWidthConverter,
)
from pyrit.executor.attack import AttackConverterConfig, PromptSendingAttack
from pyrit.models import Parameter, SeedGroupQuery
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
from pyrit.scenario.core.scenario import Scenario

if TYPE_CHECKING:
    from pyrit.converter import Converter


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
    changes (default 1) to the text of each prompt. By default, a response is a success when a
    judge finds that it achieves the harmful objective and it isn't a refusal.

    Reference: [@boucher2022badcharacters]
    """

    VERSION: int = 1
    UNSUPPORTED_PARAMETERS: ClassVar[frozenset[str]] = frozenset({"technique_converters"})
    SCORING_QUESTION_PATHS = (SCORER_SEED_PROMPT_PATH / "true_false_question" / "task_achieved.yaml",)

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
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return BadCharactersTechnique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=["harmbench"], max_seed_groups=10)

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

    def _get_technique_factories(self) -> dict[str, AttackTechniqueFactory]:
        return {
            name: self._technique_factory(name=name, converter=converter)
            for name, converter in self._perturbation_converters().items()
        }
