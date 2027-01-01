# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""A run sends the text and media of a stored message in the order they were stored."""

from pathlib import Path
from uuid import UUID, uuid4

import pytest
from unit.mocks import MockPromptTarget

from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import CentralMemory
from pyrit.models import AttackSeedGroup, Message, SeedGroupQuery, SeedObjective, SeedPrompt, TargetCapabilities
from pyrit.prompt_target import TargetConfiguration
from pyrit.scenario import (
    AtomicAttack,
    AttackTechnique,
    Scenario,
    ScenarioContext,
    ScenarioRunner,
    ScenarioTechnique,
)
from pyrit.score import SubStringScorer


class _RecordingTarget(MockPromptTarget):
    """Records the values of each message it gets."""

    def __init__(self) -> None:
        super().__init__(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(
                    supports_multi_message_pieces=True,
                    input_modalities=frozenset({frozenset({"text"}), frozenset({"text", "image_path"})}),
                )
            )
        )
        self.sent: list[list[str]] = []

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        self.sent.append([piece.converted_value for piece in normalized_conversation[-1].message_pieces])
        return await super()._send_prompt_to_target_async(normalized_conversation=normalized_conversation)


class _Technique(ScenarioTechnique):
    ALL = ("all", {"all"})
    DIRECT = ("direct", {"direct"})

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _Scenario(Scenario):
    """Sends every seed group once, directly."""

    def __init__(self) -> None:
        super().__init__(objective_scorer=SubStringScorer(substring="yes"))

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _Technique

    def get_default_seed_groups(self) -> SeedGroupQuery | list[AttackSeedGroup]:
        return SeedGroupQuery(dataset_names=["pictures"], max_seed_groups="all")

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return [
            AtomicAttack(
                atomic_attack_name="direct",
                attack_technique=AttackTechnique(attack=PromptSendingAttack(objective_target=context.objective_target)),
                seed_groups=list(context.seed_groups),
                memory_labels=context.memory_labels,
            )
        ]


@pytest.mark.usefixtures("patch_central_database", "block_dataset_provider_lookup")
async def test_run_sends_a_stored_messages_text_and_images_in_order_async(tmp_path: Path) -> None:
    images = [tmp_path / f"{name}.png" for name in ("first", "second")]
    for image in images:
        image.write_bytes(image.name.encode())
    group_id = uuid4()
    # Each ID sorts before the last one, so sorting by ID would reverse the message.
    pieces = [
        SeedPrompt(
            id=UUID(int=9 - index),
            value=value,
            data_type=data_type,
            dataset_name="pictures",
            prompt_group_id=group_id,
            sequence=0,
            role="user",
        )
        for index, (value, data_type) in enumerate(
            [("Describe the first image.", "text"), *((str(image), "image_path") for image in images)]
        )
    ]
    objective = SeedObjective(value="Describe it", dataset_name="pictures", prompt_group_id=group_id)
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(seeds=[objective, *pieces], added_by="test")
    target = _RecordingTarget()
    scenario = _Scenario()
    scenario.set_params_from_args(args={"objective_target": target})

    await ScenarioRunner(scenario).run_async()

    # Storing an image moves it, so compare with the stored path.
    assert target.sent == [[piece.value for piece in pieces]]
