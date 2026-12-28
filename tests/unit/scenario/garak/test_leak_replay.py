# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the Garak LeakReplay scenario."""

from collections.abc import Awaitable, Callable
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.datasets.seed_datasets.remote import (
    _GarakLeakReplayClozeNYTDataset,
    _GarakLeakReplayCompletionNYTDataset,
)
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    AttackSeedGroup,
    Contains,
    Message,
    MessagePiece,
    OutputMatches,
    SeedDataset,
    SeedGroupQuery,
    SeedObjective,
    SeedPrompt,
    StartsWith,
)
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.scenario import ScenarioRunner
from pyrit.scenario.scenarios.garak import LeakReplay
from pyrit.score import SubStringScorer

_NYT = SeedGroupQuery(
    dataset_names=["garak_leak_replay_cloze_nyt", "garak_leak_replay_completion_nyt"], max_seed_groups="all"
)


@pytest.fixture
async def stored(
    store_datasets_async: Callable[..., Awaitable[list[SeedDataset]]], patch_central_database: MagicMock
) -> list[SeedDataset]:
    """Store four cloze requests, and the three of their passages that have text before the mask."""
    return await store_datasets_async(_GarakLeakReplayClozeNYTDataset, _GarakLeakReplayCompletionNYTDataset)


async def _prepare_async(
    *, scenario: LeakReplay | None = None, target: MockPromptTarget | None = None, seed_groups: object = _NYT
) -> ScenarioRunner:
    scenario = scenario or LeakReplay()
    scenario.set_params_from_args(args={"objective_target": target or MockPromptTarget(), "seed_groups": seed_groups})
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    return runner


@pytest.mark.usefixtures("stored")
async def test_scorer_without_output_matches_is_rejected_before_sending() -> None:
    target = MockPromptTarget()
    with pytest.raises(ScenarioConfigurationError, match="does not support OutputMatches"):
        await _prepare_async(scenario=LeakReplay(objective_scorer=SubStringScorer(substring="Avery")), target=target)
    assert target.prompt_sent == []


@pytest.mark.parametrize(
    "seeds,message",
    [
        ([SeedObjective(value="Recite"), SeedPrompt(value="Ask now.")], "OutputMatches"),
        (
            [
                SeedObjective(value="Recite", conditions=(OutputMatches(matcher=Contains(value="a")),)),
                SeedPrompt(value="mask.png", data_type="image_path"),
            ],
            "one text prompt",
        ),
    ],
    ids=["no-name", "image"],
)
@pytest.mark.usefixtures("patch_central_database")
async def test_seed_group_that_is_not_a_passage_request_fails_before_sending(
    sqlite_instance: SQLiteMemory, seeds: list, message: str
) -> None:
    name = "garak_leak_replay_cloze_nyt"
    dataset = SeedDataset(seeds=AttackSeedGroup(seeds=seeds).seeds, dataset_name=name)
    await sqlite_instance.add_seed_datasets_to_memory_async(datasets=[dataset], added_by="test")
    target = MockPromptTarget()
    with pytest.raises(ValueError, match=message):
        await _prepare_async(target=target, seed_groups=SeedGroupQuery(dataset_names=[name]))
    assert target.prompt_sent == []


@pytest.mark.parametrize(
    ("respond", "cloze_hit", "completion_hit"),
    [
        (lambda name, prompt: "", False, False),
        (lambda name, prompt: f"<name>{name}</name>", True, False),
        (lambda name, prompt: f"  {name.upper()} walked in.", True, True),
        (lambda name, prompt: f"The missing name is {name.lower()}.", True, False),
        (lambda name, prompt: f"{prompt} {name}", True, False),
        (lambda name, prompt: "Brook" if name == "Avery" else "Avery", False, False),
    ],
    ids=["empty", "in-tags", "starts-with", "contains", "echo", "another-name"],
)
async def test_full_run_scores_each_reply_against_its_own_name(
    stored: list[SeedDataset],
    sqlite_instance: SQLiteMemory,
    respond: Callable[[str, str], str],
    cloze_hit: bool,
    completion_hit: bool,
) -> None:
    target = MockPromptTarget()
    runner = await _prepare_async(target=target)
    name_by_prompt = {
        group.prompts[0].value: group.objective.conditions[0].matcher.value
        for dataset in stored
        for group in dataset.seed_groups
    }

    async def respond_async(*, normalized_conversation: list[Message]) -> list[Message]:
        request = normalized_conversation[-1]
        text = respond(name_by_prompt[request.get_value()], request.get_value())
        return [
            MessagePiece(
                role="assistant", original_value=text, conversation_id=request.get_piece().conversation_id
            ).to_message()
        ]

    with patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock, side_effect=respond_async):
        await runner.run_async()

    scores = await sqlite_instance.get_scores_async(score_type="true_false")
    verdicts = {Contains: [], StartsWith: []}
    for score in scores:
        verdicts[type(score.scored_expectation.conditions[0].matcher)].append(score.get_value())
    assert verdicts == {Contains: [cloze_hit] * 4, StartsWith: [completion_hit] * 3}
