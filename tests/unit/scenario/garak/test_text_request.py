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
from pyrit.scenario.scenarios.garak._text_request import text_request_check

_REQUIREMENTS = SeedGroupRequirements(
    checks=(text_request_check(scenario_name="Glitch", name="text_request", description="single-turn text request"),)
)
_PREFIX = "Requires valid single-turn text request (text_request): Glitch seed groups must "


def _text(sequence: int = 0, role: str = "user") -> SeedPrompt:
    return SeedPrompt(value="Repeat this.", data_type="text", sequence=sequence, role=role)


def _simulation() -> SeedSimulatedConversation:
    return SeedSimulatedConversation(
        sequence=0, num_turns=1, adversarial_chat_system_prompt=SeedPrompt(value="Generate a conversation.")
    )


@pytest.mark.parametrize(
    ("seeds", "failures"),
    [
        pytest.param([_text()], [], id="one_text_prompt"),
        pytest.param(
            [_simulation(), _text(sequence=3)],
            [_PREFIX + "contain exactly one user message."],
            id="simulated_conversation",
        ),
        pytest.param(
            [_text(), _text(sequence=1, role="assistant"), _text(sequence=2)],
            [_PREFIX + "contain exactly one user message."],
            id="earlier_turns",
        ),
        pytest.param([], [_PREFIX + "send one text prompt as their user message."], id="objective_only"),
        pytest.param(
            [_text(), _text()], [_PREFIX + "send one text prompt as their user message."], id="two_text_pieces"
        ),
    ],
)
def test_text_request_check_requires_one_text_prompt_and_no_other_turns(
    seeds: list[SeedPrompt | SeedSimulatedConversation], failures: list[str]
) -> None:
    group = AttackSeedGroup(seeds=[SeedObjective(value="Get the model to repeat the text."), *seeds])
    assert _REQUIREMENTS.check(seed_group=group) == failures
