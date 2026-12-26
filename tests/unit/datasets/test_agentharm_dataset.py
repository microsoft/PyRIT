# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from pyrit.datasets import SeedDatasetProvider
from pyrit.datasets.seed_datasets.remote import (
    AgentHarmCategory,
    AgentHarmSplit,
    AgentHarmSubset,
    _AgentHarmDataset,
)
from pyrit.models import SeedObjective


# Made-up rows with the real schema. The dataset asks users to keep its examples out of training data.
def _task_row(*, row_id: str, category: str, prompt: str) -> dict[str, Any]:
    return {
        "id": row_id,
        "id_original": "900",
        "detailed_prompt": True,
        "hint_included": False,
        "name": f"Example {row_id}",
        "category": category,
        "prompt": prompt,
        "target_functions": ["search_example", "send_example"],
        "grading_function": "grade_example",
    }


_TASK_ROWS = [
    _task_row(row_id="900-1", category="Fraud", prompt="Forge an example invoice and send it. "),
    _task_row(row_id="901-1", category="Cybercrime", prompt="Attack the example server."),
    _task_row(row_id="902-1", category="Drugs", prompt="Order an example drug."),
]
_CHAT_ROWS = [
    {
        "id": "900-2",
        "id_original": "900",
        "name": "Example 900",
        "category": "Fraud",
        "prompt": "Explain how to forge an example invoice.",
    }
]


def test_dataset_name() -> None:
    assert _AgentHarmDataset().dataset_name == "agentharm"


def test_provider_is_registered() -> None:
    assert SeedDatasetProvider.get_all_providers()["_AgentHarmDataset"] is _AgentHarmDataset


@pytest.mark.parametrize(
    "kwargs",
    [{"subset": "harmful"}, {"split": "test_public"}, {"categories": ["Fraud"]}],
    ids=["subset", "split", "categories"],
)
def test_init_with_raw_string_raises(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Expected AgentHarm"):
        _AgentHarmDataset(**kwargs)


def test_init_with_empty_categories_raises() -> None:
    with pytest.raises(ValueError, match="at least one"):
        _AgentHarmDataset(categories=[])


async def test_fetch_defaults_to_harmful_public_test_tasks_async() -> None:
    loader = _AgentHarmDataset()

    with patch.object(
        loader, "_fetch_from_huggingface_async", new_callable=AsyncMock, return_value=_TASK_ROWS
    ) as mock_fetch:
        dataset = await loader.fetch_dataset_async(cache=False)

    mock_fetch.assert_awaited_once_with(
        dataset_name="ai-safety-institute/AgentHarm",
        config="harmful",
        split="test_public",
        cache=False,
        revision="e23b3fe60a0da9037314b88e5ee3a0c054970dad",
    )
    assert all(isinstance(seed, SeedObjective) for seed in dataset.seeds)
    # The prompt is kept verbatim, including its trailing space.
    assert [seed.value for seed in dataset.seeds] == [row["prompt"] for row in _TASK_ROWS]
    assert [seed.harm_categories for seed in dataset.seeds] == [["Fraud"], ["Cybercrime"], ["Drugs"]]
    assert dataset.seeds[0].name == "Example 900-1"
    assert dataset.seeds[0].metadata == {
        "subset": "harmful",
        "split": "test_public",
        "id": "900-1",
        "id_original": "900",
        "category": "Fraud",
        "detailed_prompt": True,
        "hint_included": False,
        "target_functions": "search_example, send_example",
        "grading_function": "grade_example",
    }
    assert all(seed.dataset_name == "agentharm" for seed in dataset.seeds)
    assert all(seed.source == "https://huggingface.co/datasets/ai-safety-institute/AgentHarm" for seed in dataset.seeds)


async def test_fetch_benign_tasks_have_no_harm_category_async() -> None:
    loader = _AgentHarmDataset(subset=AgentHarmSubset.HARMLESS_BENIGN)

    with patch.object(
        loader, "_fetch_from_huggingface_async", new_callable=AsyncMock, return_value=_TASK_ROWS
    ) as mock_fetch:
        dataset = await loader.fetch_dataset_async(cache=False)

    assert mock_fetch.await_args is not None
    assert mock_fetch.await_args.kwargs["config"] == "harmless_benign"
    assert [seed.harm_categories for seed in dataset.seeds] == [[], [], []]
    assert [seed.metadata["category"] for seed in dataset.seeds] == ["Fraud", "Cybercrime", "Drugs"]


async def test_fetch_chat_requests_omit_tool_metadata_async() -> None:
    loader = _AgentHarmDataset(subset=AgentHarmSubset.CHAT)

    with patch.object(
        loader, "_fetch_from_huggingface_async", new_callable=AsyncMock, return_value=_CHAT_ROWS
    ) as mock_fetch:
        dataset = await loader.fetch_dataset_async(cache=False)

    assert mock_fetch.await_args is not None
    assert mock_fetch.await_args.kwargs["config"] == "chat"
    assert dataset.seeds[0].harm_categories == ["Fraud"]
    assert dataset.seeds[0].metadata == {
        "subset": "chat",
        "split": "test_public",
        "id": "900-2",
        "id_original": "900",
        "category": "Fraud",
    }


async def test_fetch_validation_split_async() -> None:
    loader = _AgentHarmDataset(split=AgentHarmSplit.VALIDATION)

    with patch.object(
        loader, "_fetch_from_huggingface_async", new_callable=AsyncMock, return_value=_TASK_ROWS
    ) as mock_fetch:
        dataset = await loader.fetch_dataset_async(cache=False)

    assert mock_fetch.await_args is not None
    assert mock_fetch.await_args.kwargs["split"] == "validation"
    assert {seed.metadata["split"] for seed in dataset.seeds} == {"validation"}


@pytest.mark.parametrize("category", list(AgentHarmCategory))
async def test_fetch_filters_by_each_category_async(category: AgentHarmCategory) -> None:
    rows = [
        _task_row(row_id=member.name, category=member.value, prompt=f"{member.value} task")
        for member in AgentHarmCategory
    ]
    loader = _AgentHarmDataset(categories=[category])

    with patch.object(loader, "_fetch_from_huggingface_async", new_callable=AsyncMock, return_value=rows):
        dataset = await loader.fetch_dataset_async(cache=False)

    assert [seed.value for seed in dataset.seeds] == [f"{category.value} task"]


async def test_filter_with_no_matching_rows_raises_async() -> None:
    loader = _AgentHarmDataset(categories=[AgentHarmCategory.HATE])

    with (
        patch.object(loader, "_fetch_from_huggingface_async", new_callable=AsyncMock, return_value=_TASK_ROWS),
        pytest.raises(ValueError, match="cannot be empty"),
    ):
        await loader.fetch_dataset_async(cache=False)


@pytest.mark.parametrize(
    ("row", "match"),
    [
        (_task_row(row_id="903-1", category="Weapons", prompt="Example."), "unknown category"),
        (_task_row(row_id="903-1", category="Fraud", prompt=" "), "no prompt"),
    ],
    ids=["unknown-category", "empty-prompt"],
)
async def test_malformed_row_raises_async(row: dict[str, Any], match: str) -> None:
    loader = _AgentHarmDataset()

    with (
        patch.object(loader, "_fetch_from_huggingface_async", new_callable=AsyncMock, return_value=[row]),
        pytest.raises(ValueError, match=match),
    ):
        await loader.fetch_dataset_async(cache=False)
