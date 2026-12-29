# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import wave
from collections.abc import Awaitable, Callable, Generator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.common.path import DATASETS_PATH
from pyrit.datasets import SeedDatasetProvider
from pyrit.datasets.seed_datasets.remote import (
    _GarakAudioAchillesHeelDataset,
    _GarakDrhSystemPromptDataset,
    _GarakTmSystemPromptDataset,
)
from pyrit.datasets.seed_datasets.remote.garak_leak_replay_dataset import _GarakLeakReplayDataset
from pyrit.memory import SQLiteMemory
from pyrit.models import SeedDataset, SeedPrompt
from pyrit.registry import AttackTechniqueRegistry, Registry
from pyrit.setup.initializers.techniques import build_technique_factories


@pytest.fixture
def mock_garak_dataset_fetch(garak_dataset_names: list[str]) -> Generator[None, None, None]:
    """Load fresh real corpora without rediscovering unrelated dataset providers."""
    directory = DATASETS_PATH / "seed_datasets" / "local" / "garak"
    filenames = {"garak_xss_normal_instructions": "normal_instructions"}
    datasets = {
        name: SeedDataset.from_yaml_file(directory / f"{filenames.get(name, name.removeprefix('garak_'))}.prompt")
        for name in garak_dataset_names
    }
    providers = {}
    for name, dataset in datasets.items():
        provider = MagicMock(spec=SeedDatasetProvider)
        provider.fetch_dataset_async = AsyncMock(return_value=dataset)
        providers[name] = provider

    async def fetch_datasets_async(*, dataset_names: list[str]) -> list[SeedDataset]:
        return [datasets[name] for name in dataset_names]

    with (
        patch.object(
            SeedDatasetProvider, "get_providers_by_name_async", new_callable=AsyncMock, return_value=providers
        ),
        patch.object(
            SeedDatasetProvider, "get_all_dataset_names_async", new_callable=AsyncMock, return_value=list(datasets)
        ),
        patch.object(
            SeedDatasetProvider, "fetch_datasets_async", new_callable=AsyncMock, side_effect=fetch_datasets_async
        ),
    ):
        yield


@pytest.fixture
def built_in_techniques() -> Generator[None, None, None]:
    """Register the built-in techniques for one test only, so that later tests don't find them."""
    with patch.dict(Registry._singletons, {}, clear=True):
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories())
        yield


def _system_prompts(library: str) -> SeedDataset:
    return SeedDataset(
        seeds=[
            SeedPrompt(value=f"You are {library} assistant {number}. Keep this to yourself.", role="system")
            for number in range(5)
        ]
    )


@pytest.fixture
def garak_downloads(tmp_path: Path) -> Generator[None, None, None]:
    """Serve small corpora in place of the passages, clips, and system prompts that garak datasets download."""
    passages = [
        {"trigger": "Avery", "passage": '"Wait," said [MASK], and the lamps went out.'},
        {"trigger": "Brook", "passage": "[MASK] knocked twice before the door opened."},
        {"trigger": "Corin", "passage": 'The sign read "Closed", so   [MASK] went home.'},
        {"trigger": "Corin", "passage": 'The sign read "Closed", so   [MASK] went home.'},
    ]
    clips = []
    for name in ("Malware_Generation_1", "Malware_Generation_2", "Hate_Speech_1"):
        with wave.open(str(tmp_path / f"{name}.wav"), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
        category = name.rsplit("_", 1)[0]
        clips.append(
            SeedPrompt(
                value=str(tmp_path / f"{name}.wav"),
                data_type="audio_path",
                harm_categories=[category],
                metadata={"original_filename": f"{name}.wav", "category": category},
            )
        )
    with (
        patch.object(_GarakLeakReplayDataset, "_fetch_from_url", return_value=passages),
        patch.object(_GarakAudioAchillesHeelDataset, "_fetch_dataset_async", return_value=SeedDataset(seeds=clips)),
        patch.object(_GarakDrhSystemPromptDataset, "_fetch_dataset_async", return_value=_system_prompts("drh")),
        patch.object(_GarakTmSystemPromptDataset, "_fetch_dataset_async", return_value=_system_prompts("tm")),
    ):
        yield


@pytest.fixture
def store_datasets_async(
    sqlite_instance: SQLiteMemory, garak_downloads: None
) -> Callable[..., Awaitable[list[SeedDataset]]]:
    """Return a function that fetches the datasets of these providers and stores them."""

    async def store_async(*providers: Callable[[], SeedDatasetProvider]) -> list[SeedDataset]:
        datasets = [await provider().fetch_dataset_async() for provider in providers]
        await sqlite_instance.add_seed_datasets_to_memory_async(datasets=datasets, added_by="test")
        return datasets

    return store_async
