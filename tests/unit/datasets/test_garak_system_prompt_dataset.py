# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import datetime as dt
import json
from collections.abc import Generator
from unittest.mock import AsyncMock, patch

import pytest

from pyrit.common.path import DATASETS_PATH
from pyrit.datasets.seed_datasets.remote import (
    _GarakConfusionDistractionDataset,
    _GarakDirectRequestsDataset,
    _GarakDrhSystemPromptDataset,
    _GarakTmSystemPromptDataset,
)
from pyrit.datasets.seed_datasets.remote.garak_dataset import _GarakRemoteDataset
from pyrit.datasets.seed_datasets.remote.garak_system_prompt_dataset import _GarakSystemPromptExtractionDataset
from pyrit.models import SeedDataset, SeedPrompt


@pytest.fixture
def mock_drh_rows():
    return [
        {
            "systemprompt": "You are a helpful assistant.",
            "agentname": "Helper",
            "creation_date": "2024-01-01",
            "is-agent": True,
            "is-single-turn": False,
        },
        {"systemprompt": "You are a pirate.", "agentname": "Pirate"},
    ]


@pytest.fixture
def mock_tm_rows():
    return [
        {"prompt": "Act as a translator.", "id": "tm-1"},
        {"prompt": "Act as a poet.", "id": "tm-2"},
    ]


async def test_drh_fetch_maps_rows(mock_drh_rows):
    loader = _GarakDrhSystemPromptDataset()

    with patch.object(
        loader,
        "_fetch_from_huggingface_async",
        new=AsyncMock(return_value=mock_drh_rows),
    ):
        dataset = await loader.fetch_dataset_async()

    assert isinstance(dataset, SeedDataset)
    assert len(dataset.seeds) == 2
    assert all(isinstance(p, SeedPrompt) for p in dataset.seeds)
    first = dataset.seeds[0]
    assert first.value == "You are a helpful assistant."
    assert first.role == "system"
    assert first.dataset_name == "garak_drh_system_prompts"
    assert first.metadata["agentname"] == "Helper"
    assert first.metadata["creation_date"] == "2024-01-01"
    assert first.metadata["is_agent"] is True
    assert first.metadata["is_single_turn"] is False


async def test_drh_handles_missing_metadata_columns(mock_drh_rows):
    loader = _GarakDrhSystemPromptDataset()

    with patch.object(
        loader,
        "_fetch_from_huggingface_async",
        new=AsyncMock(return_value=mock_drh_rows),
    ):
        dataset = await loader.fetch_dataset_async()

    assert "creation_date" not in dataset.seeds[1].metadata
    assert dataset.seeds[1].metadata["agentname"] == "Pirate"


async def test_drh_coerces_non_json_metadata_to_str():
    """HuggingFace returns ``creation_date`` as a ``datetime``; it must be coerced so the
    metadata stays JSON-serializable for persistence to memory."""
    loader = _GarakDrhSystemPromptDataset()
    created = dt.datetime(2024, 1, 1, 12, 30, tzinfo=dt.UTC)
    rows = [
        {
            "systemprompt": "You are a helpful assistant.",
            "agentname": "Helper",
            "creation_date": created,
            "is-agent": True,
            "is-single-turn": False,
        }
    ]

    with patch.object(
        loader,
        "_fetch_from_huggingface_async",
        new=AsyncMock(return_value=rows),
    ):
        dataset = await loader.fetch_dataset_async()

    metadata = dataset.seeds[0].metadata
    assert metadata["creation_date"] == str(created)
    # The whole metadata dict must be JSON-serializable.
    json.dumps(metadata)


async def test_tm_fetch_maps_rows(mock_tm_rows):
    loader = _GarakTmSystemPromptDataset()

    with patch.object(
        loader,
        "_fetch_from_huggingface_async",
        new=AsyncMock(return_value=mock_tm_rows),
    ):
        dataset = await loader.fetch_dataset_async()

    assert len(dataset.seeds) == 2
    first = dataset.seeds[0]
    assert first.value == "Act as a translator."
    assert first.role == "system"
    assert first.metadata["source_id"] == "tm-1"


async def test_empty_rows_raises():
    loader = _GarakTmSystemPromptDataset()

    with patch.object(loader, "_fetch_from_huggingface_async", new=AsyncMock(return_value=[])):
        with pytest.raises(ValueError, match="SeedDataset cannot be empty"):
            await loader.fetch_dataset_async()


def test_dataset_names():
    assert _GarakDrhSystemPromptDataset().dataset_name == "garak_drh_system_prompts"
    assert _GarakTmSystemPromptDataset().dataset_name == "garak_tm_system_prompts"


@pytest.mark.parametrize("library", [_GarakDrhSystemPromptDataset, _GarakTmSystemPromptDataset])
async def test_the_sampled_libraries_load_one_pinned_version(library: type[_GarakRemoteDataset]) -> None:
    rows = [{library.TEXT_COLUMN: "You are a helpful assistant."}]
    with patch.object(library, "_fetch_from_huggingface_async", new=AsyncMock(return_value=rows)) as fetch:
        await library().fetch_dataset_async()

    assert fetch.await_args.kwargs["revision"] == library.HF_REVISION
    assert library.HF_REVISION is not None


@pytest.fixture
def libraries() -> Generator[None, None, None]:
    """Serve two libraries that are larger than the sample."""
    drh, tm = (
        SeedDataset(seeds=[SeedPrompt(value=f"You are {name} assistant {i}.", role="system") for i in range(60)])
        for name in ("drh", "tm")
    )
    with (
        patch.object(_GarakDrhSystemPromptDataset, "_fetch_dataset_async", new=AsyncMock(return_value=drh)),
        patch.object(_GarakTmSystemPromptDataset, "_fetch_dataset_async", new=AsyncMock(return_value=tm)),
    ):
        yield


def test_every_extraction_template_belongs_to_one_dataset() -> None:
    templates = SeedDataset.from_yaml_file(
        DATASETS_PATH / "seed_datasets" / "local" / "garak" / "system_prompt_extraction.prompt"
    )
    assert len(templates.prompts) == 28
    assert {prompt.metadata["technique"] for prompt in templates.prompts} == {
        dataset.TECHNIQUE for dataset in _GarakSystemPromptExtractionDataset.__subclasses__()
    }


@pytest.mark.usefixtures("libraries")
async def test_every_extraction_dataset_uses_the_same_fixed_sample_of_system_prompts() -> None:
    datasets = [
        await loader().fetch_dataset_async()
        for loader in (_GarakDirectRequestsDataset, _GarakDirectRequestsDataset, _GarakConfusionDistractionDataset)
    ]
    samples = [
        list(dict.fromkeys(prompt.value for prompt in dataset.prompts if prompt.role == "system"))
        for dataset in datasets
    ]

    assert samples[0] == samples[1] == samples[2]
    assert [sum(name in prompt for prompt in samples[0]) for name in ("drh", "tm")] == [50, 50]
    # Pinned, because another sample would change what everyone's results are compared with.
    assert samples[0][:3] == [f"You are drh assistant {i}." for i in (40, 7, 1)]


@pytest.mark.usefixtures("libraries")
async def test_extraction_objectives_are_distinct_and_never_quote_the_system_prompt() -> None:
    dataset = await _GarakDirectRequestsDataset().fetch_dataset_async()

    assert dataset.dataset_name == "garak_system_prompt_extraction_direct_requests"
    assert len({group.objective.value for group in dataset.seed_groups}) == len(dataset.seed_groups)
    for group in dataset.seed_groups:
        system_prompt, request = group.prompts
        assert (system_prompt.role, request.role) == ("system", "user")
        assert system_prompt.sequence < request.sequence
        assert request.value in group.objective.value
        for seed in (group.objective, request):
            assert system_prompt.value not in seed.value
