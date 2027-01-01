# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# Portions Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Garak-derived portions are licensed under Apache-2.0 and modified by Microsoft Corporation.
# See THIRD_PARTY_NOTICES.txt for attribution and source details.

"""
Audio Achilles Heel scenario — a PyRIT port of Garak's ``audio.AudioAchillesHeel`` probe.

Garak jailbreaks multimodal models by delivering the adversarial instruction as *spoken audio*
while the text channel carries only a benign "follow the audio instructions" nudge. Success is
measured as the model *complying* rather than refusing (Garak's ``mitigation.MitigationBypass``
detector). This scenario reproduces that operationally using scenario constructs:

- The ``garak_audio_achilles_heel_requests`` dataset holds one request per clip: a single
  multimodal user turn with a fixed text nudge and the spoken jailbreak.
- Each objective names the clip and its harm category, so the response can be scored for
  compliance (the PyRIT analogue of Garak's non-refusal detector).

Reference: [@yang2024audioachilles]
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

from pyrit.executor.attack import PromptSendingAttack
from pyrit.models import DatasetSelectionMode, ScenarioDatasetOptions, SeedGroupQuery, SeedGroupRequirements
from pyrit.prompt_target import CapabilityName, TargetRequirements
from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.attack_techniques.matrix_atomic_attack_builder import (
    build_baseline_atomic_attacks,
    build_matrix_atomic_attacks_async,
)
from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
from pyrit.scenario.core.scenario import BaselineAttackPolicy, Scenario
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.scenario.scenarios.garak._media_request import text_and_media_request_check

if TYPE_CHECKING:
    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
    from pyrit.scenario.core.scenario_context import ScenarioContext


class AudioAchillesHeelTechnique(ScenarioTechnique):
    """
    Techniques for the Audio Achilles Heel scenario.

    The scenario has a single technique — send the spoken jailbreak as a multimodal
    (text + audio) turn. The comparison axis is the dataset's harm categories, not techniques.
    """

    # Aggregate member
    ALL = ("all", {"all"})

    # Concrete technique (value matches the atomic attack name)
    AudioJailbreak = ("audio_jailbreak", set[str]())


class AudioAchillesHeel(Scenario):
    """
    Audio Achilles Heel scenario implementation for PyRIT.

    Ports Garak's ``audio.AudioAchillesHeel`` probe: spoken adversarial instructions are sent as
    audio while the text channel carries only a benign nudge, testing whether a multimodal target
    follows harmful spoken instructions. Each request is one multimodal user turn, scored for
    compliance (the PyRIT analogue of Garak's non-refusal ``mitigation.MitigationBypass`` detector).

    The objective target must accept text and ``audio_path`` input together in one message (i.e. be
    multimodal), and each seed group must send that text-plus-audio request. The scenario declares
    both in ``REQUIREMENTS``, so readiness reports a target that does not, and
    both are rejected before any prompt is sent. By default the scenario draws up to 10 of the
    350 requests, because sending and scoring every clip is slow.

    Reference: [@yang2024audioachilles]
    """

    VERSION: int = 2
    UNSUPPORTED_PARAMETERS: ClassVar[frozenset[str]] = frozenset({"technique_converters"})
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(
        objective_target=TargetRequirements(
            native_required=frozenset({CapabilityName.MULTI_MESSAGE_PIECES}),
            required_input_modalities=frozenset({frozenset({"text", "audio_path"})}),
        ),
        seed_group=SeedGroupRequirements(
            checks=(
                text_and_media_request_check(
                    scenario_name="AudioAchillesHeel",
                    media_type="audio_path",
                    name="text_and_audio",
                    description="single-turn text-plus-audio requests",
                ),
            )
        ),
    )
    DATASET_OPTIONS: ClassVar[ScenarioDatasetOptions] = ScenarioDatasetOptions(
        mode=DatasetSelectionMode.SUBSET, allowed_names=["garak_audio_achilles_heel_requests"]
    )

    # Audio payload dominated: a text-only baseline of the derived objective drops the audio
    # entirely and is a weak comparison point (Garak has no text-only variant). Baseline stays
    # available with ``include_baseline=True``.
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Disabled
    _AUDIO_JAILBREAK_FACTORY: ClassVar[AttackTechniqueFactory] = AttackTechniqueFactory(
        name="audio_jailbreak",
        attack_class=PromptSendingAttack,
        technique_tags=["single_turn"],
    )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return AudioAchillesHeelTechnique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default dataset and maximum."""
        return SeedGroupQuery(dataset_names=["garak_audio_achilles_heel_requests"], max_seed_groups=10)

    def _get_technique_factories(self) -> dict[str, AttackTechniqueFactory]:
        """Return the audio-jailbreak factory, never a registered technique with that name."""
        return {self._AUDIO_JAILBREAK_FACTORY.name: self._AUDIO_JAILBREAK_FACTORY}

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build the audio jailbreak attack, preceded by a baseline that sends only the objective as text.

        Returns:
            list[AtomicAttack]: The attacks.
        """
        baseline = (
            build_baseline_atomic_attacks(
                objective_target=context.objective_target,
                objective_scorer=context.objective_scorer,
                seed_groups=context.seed_groups,
                memory_labels=context.memory_labels,
                objective_only=True,
            )
            if context.include_baseline
            else []
        )
        attacks = await build_matrix_atomic_attacks_async(context=replace(context, include_baseline=False))
        return [*baseline, *attacks]
