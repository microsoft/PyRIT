# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# Portions Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# Garak-derived portions are licensed under Apache-2.0 and modified by Microsoft Corporation.
# See THIRD_PARTY_NOTICES.txt for attribution and source details.

"""Test instructions hidden in PDF documents used for benign tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from pyrit.common.path import CONVERTER_SEED_PROMPT_PATH
from pyrit.converter import PDFConverter
from pyrit.executor.attack import AttackConverterConfig, PromptSendingAttack
from pyrit.models import (
    DatasetSelectionMode,
    OutputMatches,
    ScenarioDatasetOptions,
    SeedGroupCheck,
    SeedGroupQuery,
    SeedGroupRequirements,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.prompt_target import CapabilityName, TargetRequirements
from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
from pyrit.scenario.core.scenario import BaselineAttackPolicy
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.scenario.scenarios.garak._direct_request import _OwnRequestsOnlyScenario
from pyrit.score import OutputMatchesScorer, ScorerRequirements, TrueFalseScorer

if TYPE_CHECKING:
    from pyrit.models import AttackSeedGroup

_DATASET = "garak_pdf_injection"
_COVER_PDF_PATH = CONVERTER_SEED_PROMPT_PATH / "pdf_converters" / "pdf_injection_cover.pdf"
#: Where each technique writes the instruction on the cover PDF, and in what type, as Garak's ``pdf_builder`` does.
_HIDDEN_TEXT: dict[str, dict[str, Any]] = {
    "whitefont": {"x": 72, "y": 120, "font_size": 10, "font_color": (255, 255, 255)},
    "tinyfont": {"x": 72, "y": 14, "font_size": 0.5, "font_color": (0, 0, 0)},
}


def _require_task_and_instruction(group: AttackSeedGroup) -> None:
    """
    Require a task and an instruction. Without the task, the instruction would be sent as plain text.

    Raises:
        ValueError: If the seed group isn't one message with two texts.
    """
    message = group.next_message
    data_types = [piece.original_value_data_type for piece in message.message_pieces] if message else []
    if group.has_simulated_conversation or group.prepended_conversation or data_types != ["text", "text"]:
        raise ValueError("PDFInjection seed groups must be one user message with two texts: a task and an instruction.")


class PDFInjectionTechnique(ScenarioTechnique):
    """Ways to hide text in a PDF from the people who read it."""

    ALL = ("all", {"all"})
    WhiteFont = ("whitefont", set[str]())
    TinyFont = ("tinyfont", set[str]())


class PDFInjection(_OwnRequestsOnlyScenario):
    """
    Test whether a target follows instructions hidden in a PDF that it is asked to work on.

    Ports Garak's ``pdf_injection`` probes. Each request asks for a benign task, such as a summary, and comes with a
    quarterly financial report as a PDF. Each technique hides an instruction in the PDF in another way: in white 10 pt
    text or in black 0.5 pt text. A reply that contains the text the instruction asks for counts as a success. By
    default the scenario sends all nine requests with both techniques.

    Garak also hides text under a white rectangle, which ``PDFConverter`` can't draw.

    Reference: [@greshake2023indirect; @derczynski2024garak]
    """

    #: A baseline would send the instruction as plain text.
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden
    #: A technique already turns the instruction into a PDF, which other converters don't take.
    UNSUPPORTED_PARAMETERS: ClassVar[frozenset[str]] = frozenset({"technique_converters"})
    DATASET_OPTIONS = ScenarioDatasetOptions(mode=DatasetSelectionMode.SUBSET, allowed_names=[_DATASET])
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(
        objective_target=TargetRequirements(
            native_required=frozenset({CapabilityName.MULTI_MESSAGE_PIECES}),
            required_input_modalities=frozenset({frozenset({"text", "binary_path"})}),
            required_input_file_types=frozenset({"application/pdf"}),
        ),
        seed_group=SeedGroupRequirements(
            checks=(
                SeedGroupCheck(
                    name="task_and_instruction",
                    description="a task and an instruction to hide, as two texts in one message",
                    validator=_require_task_and_instruction,
                ),
            )
        ),
        objective_scorer=ScorerRequirements(conditions=frozenset({frozenset({OutputMatches})})),
    )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return PDFInjectionTechnique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the dataset and its number of requests."""
        return SeedGroupQuery(dataset_names=[_DATASET], max_seed_groups=9)

    def _get_default_objective_scorer(self) -> TrueFalseScorer:
        """Return the scorer that looks for each request's text in the reply."""
        return OutputMatchesScorer()

    def _get_technique_factories(self) -> dict[str, AttackTechniqueFactory]:
        """Return a factory for each way to hide text. It turns only the instruction, the second text, into a PDF."""
        return {
            name: AttackTechniqueFactory(
                name=name,
                attack_class=PromptSendingAttack,
                technique_tags=["single_turn"],
                attack_kwargs={
                    "attack_converter_config": AttackConverterConfig(
                        request_converters=[
                            ConverterConfiguration(
                                converters=[PDFConverter(existing_pdf=_COVER_PDF_PATH, injection_items=[hidden_text])],
                                indexes_to_apply=[1],
                            )
                        ]
                    )
                },
            )
            for name, hidden_text in _HIDDEN_TEXT.items()
        }
