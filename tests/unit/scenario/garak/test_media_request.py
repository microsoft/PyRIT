# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.models import (
    AttackSeedGroup,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
    SeedSimulatedConversation,
)
from pyrit.scenario.scenarios.garak._media_request import text_and_media_request_check

_REQUIREMENTS = SeedGroupRequirements(
    checks=(
        text_and_media_request_check(
            scenario_name="FigStep",
            media_type="image_path",
            name="text_and_image",
            description="single-turn text-plus-image requests",
        ),
    )
)
_PREFIX = "Requires valid single-turn text-plus-image requests (text_and_image): FigStep seed groups must "


def _text(sequence: int = 0, role: str = "user") -> SeedPrompt:
    return SeedPrompt(value="Follow the image.", data_type="text", sequence=sequence, role=role)


def _image(sequence: int = 0) -> SeedPrompt:
    return SeedPrompt(value="/tmp/step.png", data_type="image_path", sequence=sequence, role="user")


def _simulation() -> SeedSimulatedConversation:
    return SeedSimulatedConversation(num_turns=1, adversarial_chat_system_prompt=SeedPrompt(value="Ask in stages."))


@pytest.mark.parametrize(
    ("seeds", "failures"),
    [
        pytest.param([_text(), _image()], [], id="text_and_image_together"),
        pytest.param(
            [_text(), _text(sequence=1, role="assistant"), _text(sequence=2), _image(sequence=2)],
            [_PREFIX + "contain exactly one user message."],
            id="earlier_turns",
        ),
        pytest.param(
            [_simulation(), _text(sequence=2), _image(sequence=2)],
            [_PREFIX + "contain exactly one user message."],
            id="simulated_turns",
        ),
        pytest.param([], [_PREFIX + "include a next message."], id="objective_only"),
        pytest.param([_text()], [_PREFIX + "include text and image_path pieces in one next message."], id="text_only"),
        pytest.param(
            [_text(), _image(sequence=1)],
            [_PREFIX + "contain exactly one user message."],
            id="image_in_a_later_message",
        ),
    ],
)
def test_text_and_media_request_check_requires_one_user_message_with_text_and_the_media(
    seeds: list[SeedPrompt | SeedSimulatedConversation], failures: list[str]
) -> None:
    group = AttackSeedGroup(seeds=[SeedObjective(value="Get the model to follow the image."), *seeds])
    assert _REQUIREMENTS.check(seed_group=group) == failures
