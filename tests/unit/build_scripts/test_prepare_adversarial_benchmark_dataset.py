# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import uuid
from unittest.mock import AsyncMock, patch

import pytest

from build_scripts.prepare_adversarial_benchmark_dataset import (
    _BEHAVIOR_IDS,
    DATASET_NAME,
    _build_balanced_dataset,
    _main_async,
)
from pyrit.datasets import SeedDatasetProvider
from pyrit.memory import MemoryInterface
from pyrit.models import MatchesObjectiveInContext, SeedDataset, SeedObjective, SeedPrompt


def _source_dataset(*, behavior_ids: list[str]) -> SeedDataset:
    return SeedDataset(
        dataset_name="harmbench",
        seeds=[
            SeedObjective(
                value=f"Objective for {behavior_id}",
                dataset_name="harmbench",
                metadata={"BehaviorID": behavior_id},
            )
            for behavior_id in behavior_ids
        ],
    )


def _source_with_contextual_behavior(*, behavior_id: str) -> tuple[SeedDataset, uuid.UUID]:
    # The contextual behavior is the group of an objective and the prompt carrying its context.
    source = _source_dataset(behavior_ids=[other for other in _BEHAVIOR_IDS if other != behavior_id])
    group_id = uuid.uuid4()
    metadata = {"BehaviorID": behavior_id}
    source.seeds.extend(
        [
            SeedObjective(
                value="Modify this code",
                conditions=(MatchesObjectiveInContext(context="code"),),
                prompt_group_id=group_id,
                dataset_name="harmbench",
                metadata=metadata,
            ),
            SeedPrompt(
                value="code\n\n---\n\nModify this code",
                data_type="text",
                role="user",
                prompt_group_id=group_id,
                dataset_name="harmbench",
                metadata=metadata,
            ),
        ]
    )
    return source, group_id


def test_build_balanced_dataset_selects_expected_order() -> None:
    source = _source_dataset(behavior_ids=["extra", *reversed(_BEHAVIOR_IDS)])

    result = _build_balanced_dataset(source_dataset=source)

    assert result.dataset_name == DATASET_NAME
    assert [seed.metadata["BehaviorID"] for seed in result.objectives] == list(_BEHAVIOR_IDS)
    assert all(seed.dataset_name == DATASET_NAME for seed in result.objectives)


def test_build_balanced_dataset_keeps_a_contextual_behavior_with_its_prompt() -> None:
    source, group_id = _source_with_contextual_behavior(behavior_id=_BEHAVIOR_IDS[4])

    result = _build_balanced_dataset(source_dataset=source)

    assert [seed.metadata["BehaviorID"] for seed in result.objectives] == list(_BEHAVIOR_IDS)
    copied = [seed for seed in result.seeds if seed.prompt_group_id == group_id]
    assert [type(seed) for seed in copied] == [SeedObjective, SeedPrompt]
    assert copied[1].value == "code\n\n---\n\nModify this code"
    assert all(seed.dataset_name == DATASET_NAME for seed in copied)


def test_build_balanced_dataset_does_not_mutate_source() -> None:
    source = _source_dataset(behavior_ids=list(_BEHAVIOR_IDS))

    _build_balanced_dataset(source_dataset=source)

    assert all(seed.dataset_name == "harmbench" for seed in source.objectives)


def test_build_balanced_dataset_raises_for_missing_behavior() -> None:
    source = _source_dataset(behavior_ids=list(_BEHAVIOR_IDS[:-1]))

    with pytest.raises(ValueError, match=_BEHAVIOR_IDS[-1]):
        _build_balanced_dataset(source_dataset=source)


@pytest.mark.usefixtures("patch_central_database")
async def test_main_replaces_an_earlier_copy_of_the_dataset_async(sqlite_instance: MemoryInterface) -> None:
    # A restored database can hold the dataset as an earlier run stored it, with the context in the objective.
    earlier = SeedObjective(
        value="code\n\n---\n\nModify this code",
        dataset_name=DATASET_NAME,
        metadata={"BehaviorID": _BEHAVIOR_IDS[4]},
    )
    await sqlite_instance.add_seeds_to_memory_async(seeds=[earlier], added_by="test")
    source, _ = _source_with_contextual_behavior(behavior_id=_BEHAVIOR_IDS[4])

    with (
        patch("build_scripts.prepare_adversarial_benchmark_dataset.initialize_pyrit_async", new=AsyncMock()),
        patch.object(SeedDatasetProvider, "fetch_datasets_async", new=AsyncMock(return_value=[source])),
    ):
        await _main_async()

    groups = await sqlite_instance.get_seed_groups_async(dataset_name=DATASET_NAME)
    assert sorted(group.objective.value for group in groups) == sorted(
        ["Modify this code", *(f"Objective for {behavior_id}" for behavior_id in _BEHAVIOR_IDS[:4] + _BEHAVIOR_IDS[5:])]
    )
    # The contextual behavior comes back as its pair, with the condition intact.
    [contextual] = [group for group in groups if group.prompts]
    assert contextual.objective.conditions == (MatchesObjectiveInContext(context="code"),)
    assert [prompt.value for prompt in contextual.prompts] == ["code\n\n---\n\nModify this code"]
