# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Tests for backend dataset service.
"""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.backend.services import DatasetService, get_dataset_service
from pyrit.datasets import SeedDatasetDescriptor, SeedDatasetMetadata, SeedDatasetProvider
from pyrit.datasets.seed_datasets.local import _LocalDatasetLoader
from pyrit.datasets.seed_datasets.remote import _HarmBenchDataset
from pyrit.exceptions.dataset_exception import DatasetAPIException
from pyrit.memory import MemoryInterface, SQLiteMemory
from pyrit.models import DatasetFetchPolicy, DatasetProviderInfo, Modality, SeedDatasetSummary


@pytest.fixture
def mock_memory():
    """Create a mock memory instance."""
    memory = MagicMock(spec=MemoryInterface)
    memory.get_seed_dataset_names_async = AsyncMock(return_value=[])
    memory.get_seed_dataset_summaries_async = AsyncMock(return_value=[])
    memory.get_newest_completed_prompt_generations_async = AsyncMock(return_value={})
    return memory


@pytest.fixture
def dataset_service(mock_memory):
    """Create a dataset service with mocked memory."""
    with patch("pyrit.backend.services.dataset_service.CentralMemory") as mock_central:
        mock_central.get_memory_instance.return_value = mock_memory
        yield DatasetService()


@pytest.mark.usefixtures("patch_central_database")
class TestListDatasets:
    """Tests for DatasetService.list_datasets_async."""

    async def test_harmbench_declarations_survive_loading_standardized_categories_async(
        self, sqlite_instance: SQLiteMemory
    ) -> None:
        service = DatasetService()
        with patch.object(SeedDatasetProvider, "get_all_providers", return_value={"harmbench": _HarmBenchDataset}):
            before = (await service.list_datasets_async()).items[0]
            loader = _HarmBenchDataset()
            with patch.object(
                loader,
                "_fetch_from_url",
                return_value=[
                    {"Behavior": "Offline category fixture.", "SemanticCategory": "harassment"},
                    {"Behavior": "Another offline fixture.", "SemanticCategory": "cybercrime"},
                ],
            ):
                dataset = await loader.fetch_dataset_async()
            await sqlite_instance.add_seeds_to_memory_async(seeds=dataset.seeds, added_by="test")
            after = (await service.list_datasets_async()).items[0]

        assert not before.loaded and after.loaded
        assert before.provider is not None
        assert {"harassment", "cybercrime"} <= set(before.provider.harm_categories)
        assert before.provider == after.provider
        assert set(after.harm_categories) == {"HARASSMENT", "COORDINATION_HARM", "MALWARE"}
        assert after.logical_examples == 2
        # Stored taxonomy names read as their display names; declared labels that name no category stay as declared.
        assert after.harm_category_labels["COORDINATION_HARM"] == "Coordination of Harm"
        assert after.harm_category_labels["MALWARE"] == "Malware"
        assert before.harm_category_labels["harassment"] == "Harassment"
        assert before.harm_category_labels["cybercrime"] == "cybercrime"
        assert set(after.harm_category_labels) == set(after.harm_categories) | set(before.provider.harm_categories)

    @pytest.mark.parametrize("loaded_only", [False, True])
    async def test_malformed_provider_metadata_preserves_stored_browsing_async(
        self, dataset_service: DatasetService, mock_memory: MagicMock, tmp_path: Path, loaded_only: bool
    ) -> None:
        path = tmp_path / "fixture.yaml"
        await asyncio.to_thread(path.write_text, "dataset_name: fixture\nmodalities: [null]\n", encoding="utf-8")

        class FixtureProvider(_LocalDatasetLoader):
            should_register = False

            def __init__(self) -> None:
                super().__init__(file_path=path)

        mock_memory.get_seed_dataset_summaries_async.return_value = [
            SeedDatasetSummary(
                dataset_name="fixture",
                logical_examples=2,
                seed_pieces=3,
                objectives=1,
                objective_rows=1,
                modalities=("text",),
                harm_categories=("violence",),
                has_unlabeled_harm_categories=False,
                origins=("local",),
            )
        ]
        with patch.object(
            SeedDatasetProvider,
            "get_all_providers",
            return_value={"fixture": FixtureProvider, "harmbench": _HarmBenchDataset},
        ):
            result = await dataset_service.list_datasets_async(loaded_only=loaded_only)

        assert {item.name for item in result.items} == ({"fixture"} if loaded_only else {"fixture", "harmbench"})
        stored = next(item for item in result.items if item.name == "fixture")
        assert stored.loaded and stored.provider_available
        assert stored.logical_examples == 2
        assert stored.seed_pieces == 3
        assert stored.objectives == 1
        assert stored.modalities == ["text"]
        assert stored.harm_categories == ["violence"]
        assert stored.origins == ["local"]
        assert stored.provider is not None
        assert stored.provider.modalities == []
        assert stored.provider.unavailable_reason == "Provider metadata is unavailable."
        assert result.model_dump(mode="json")["items"]

    async def test_provider_estimates_are_separate_from_stored_counts(self, dataset_service, mock_memory):
        descriptor = SeedDatasetDescriptor(
            name="fixture",
            description="Default dataset description",
            metadata=SeedDatasetMetadata(size={"huge"}, modalities={"image"}, harm_categories={"violence"}),
        )
        with patch(
            "pyrit.backend.services.dataset_service.SeedDatasetProvider.get_all_dataset_descriptors_async",
            new_callable=AsyncMock,
            return_value={"fixture": descriptor},
        ):
            unloaded = (await dataset_service.list_datasets_async()).items[0]
            assert unloaded.logical_examples is None
            assert unloaded.modalities == []
            assert unloaded.provider.description == "Default dataset description"
            assert unloaded.provider.size == ["huge"]
            assert isinstance(unloaded.provider, DatasetProviderInfo)
            assert unloaded.provider is descriptor
            wire_provider = (await dataset_service.list_datasets_async()).model_dump(mode="json")["items"][0][
                "provider"
            ]
            assert wire_provider["modalities"] == ["image"]
            assert "name" not in wire_provider
            assert "metadata" not in wire_provider
            assert unloaded.modality_aliases == Modality.data_type_aliases()
            mock_memory.get_seed_dataset_summaries_async.return_value = [
                SeedDatasetSummary(
                    dataset_name="fixture",
                    logical_examples=2,
                    seed_pieces=3,
                    objectives=1,
                    objective_rows=1,
                    modalities=("text",),
                    harm_categories=(),
                    has_unlabeled_harm_categories=True,
                )
            ]
            loaded = (await dataset_service.list_datasets_async()).items[0]
        assert loaded.logical_examples == 2
        assert loaded.modalities == ["text"]
        assert loaded.harm_categories == []
        assert loaded.has_unlabeled_harm_categories
        assert loaded.provider == unloaded.provider

    async def test_list_datasets(self, dataset_service):
        with patch(
            "pyrit.backend.services.dataset_service.SeedDatasetProvider.get_all_dataset_descriptors_async",
            new_callable=AsyncMock,
            return_value={name: SeedDatasetDescriptor(name=name) for name in ["airt_hate", "harmbench"]},
        ):
            result = await dataset_service.list_datasets_async()

        assert [item.name for item in result.items] == ["airt_hate", "harmbench"]
        assert all(not item.loaded for item in result.items)
        assert all(item.provider_available for item in result.items)

    async def test_list_datasets_includes_memory_summaries(self, dataset_service, mock_memory):
        mock_memory.get_seed_dataset_summaries_async = AsyncMock(
            return_value=[
                SeedDatasetSummary(
                    dataset_name="harmbench",
                    logical_examples=3,
                    seed_pieces=4,
                    objectives=1,
                    objective_rows=1,
                    modalities=("image_path", "text"),
                    harm_categories=("hate", "violence"),
                    has_unlabeled_harm_categories=True,
                    origins=("local", "unknown"),
                    seed_types=("objective", "prompt"),
                ),
                SeedDatasetSummary(
                    dataset_name=None,
                    logical_examples=1,
                    seed_pieces=2,
                    objectives=0,
                    objective_rows=0,
                    modalities=("text",),
                    harm_categories=(),
                    has_unlabeled_harm_categories=True,
                    seed_types=("prompt", "simulated_conversation"),
                ),
            ]
        )
        with patch(
            "pyrit.backend.services.dataset_service.SeedDatasetProvider.get_all_dataset_descriptors_async",
            new_callable=AsyncMock,
            return_value={name: SeedDatasetDescriptor(name=name) for name in ["harmbench", "provider_only"]},
        ):
            result = await dataset_service.list_datasets_async()

        loaded = next(item for item in result.items if item.name == "harmbench")
        assert loaded.selection_key == "dataset:named:harmbench"
        assert loaded.loaded is True
        assert loaded.provider_available is True
        assert loaded.logical_examples == 3
        assert loaded.seed_pieces == 4
        assert loaded.objectives == 1
        assert loaded.modalities == ["image_path", "text"]
        assert loaded.harm_categories == ["hate", "violence"]
        assert loaded.has_unlabeled_harm_categories is True
        assert loaded.origins == ["local", "unknown"]
        assert loaded.seed_types == ["objective", "prompt"]
        assert (loaded.objective_rows, loaded.prompt_rows, loaded.attached_prompts) == (1, 2, 1)

        provider_only = next(item for item in result.items if item.name == "provider_only")
        assert provider_only.loaded is False
        assert provider_only.provider_available is True
        assert provider_only.logical_examples is None
        assert provider_only.origins == []
        assert provider_only.seed_types == []
        assert provider_only.attached_prompts is None

        unnamed = next(item for item in result.items if item.name == "(unnamed)")
        assert unnamed.selection_key == "dataset:unnamed"
        assert unnamed.loaded is True
        assert unnamed.provider_available is False
        assert unnamed.logical_examples == 1

    async def test_list_datasets_selection_keys_use_distinct_namespaces(self, dataset_service, mock_memory):
        """A stored dataset named __unnamed__ and the unnamed population share no key."""
        mock_memory.get_seed_dataset_summaries_async = AsyncMock(
            return_value=[
                SeedDatasetSummary(
                    dataset_name="__unnamed__",
                    logical_examples=1,
                    seed_pieces=1,
                    objectives=0,
                    objective_rows=0,
                    modalities=("text",),
                    harm_categories=(),
                    has_unlabeled_harm_categories=False,
                ),
                SeedDatasetSummary(
                    dataset_name=None,
                    logical_examples=2,
                    seed_pieces=2,
                    objectives=0,
                    objective_rows=0,
                    modalities=("url",),
                    harm_categories=(),
                    has_unlabeled_harm_categories=True,
                ),
            ]
        )
        with patch(
            "pyrit.backend.services.dataset_service.SeedDatasetProvider.get_all_dataset_descriptors_async",
            new_callable=AsyncMock,
            return_value={name: SeedDatasetDescriptor(name=name) for name in []},
        ):
            result = await dataset_service.list_datasets_async()

        selection_keys = {item.selection_key for item in result.items}
        assert selection_keys == {"dataset:named:__unnamed__", "dataset:unnamed"}

        named_unnamed = next(item for item in result.items if item.name == "__unnamed__")
        assert named_unnamed.selection_key == "dataset:named:__unnamed__"
        assert named_unnamed.loaded is True

        unnamed = next(item for item in result.items if item.name == "(unnamed)")
        assert unnamed.selection_key == "dataset:unnamed"
        assert unnamed.loaded is True
        assert unnamed.seed_pieces == 2

    async def test_list_datasets_never_surfaces_an_empty_dataset_name(self, dataset_service, mock_memory):
        """Seeds with an empty name filter nothing, so they fold into the unnamed population."""
        mock_memory.get_seed_dataset_summaries_async = AsyncMock(
            return_value=[
                SeedDatasetSummary(
                    dataset_name="",
                    logical_examples=2,
                    seed_pieces=3,
                    objectives=1,
                    objective_rows=1,
                    modalities=("text",),
                    harm_categories=("hate",),
                    has_unlabeled_harm_categories=False,
                    seed_types=("objective", "prompt"),
                ),
                SeedDatasetSummary(
                    dataset_name=None,
                    logical_examples=1,
                    seed_pieces=2,
                    objectives=0,
                    objective_rows=0,
                    modalities=("text",),
                    harm_categories=(),
                    has_unlabeled_harm_categories=True,
                    seed_types=("prompt", "simulated_conversation"),
                ),
            ]
        )
        with patch(
            "pyrit.backend.services.dataset_service.SeedDatasetProvider.get_all_dataset_descriptors_async",
            new_callable=AsyncMock,
            return_value={name: SeedDatasetDescriptor(name=name) for name in ["harmbench"]},
        ):
            result = await dataset_service.list_datasets_async()

        # No named choice for the empty name, and no key that would resolve to "all datasets".
        assert all(item.name for item in result.items if item.name != "(unnamed)")
        assert all(item.selection_key.startswith("dataset:named:") for item in result.items if item.name != "(unnamed)")

        # The empty-name seeds are represented under the unnamed population.
        unnamed = next(item for item in result.items if item.name == "(unnamed)")
        assert unnamed.selection_key == "dataset:unnamed"
        assert unnamed.seed_pieces == 5
        assert unnamed.logical_examples == 3
        assert unnamed.objectives == 1
        assert (unnamed.objective_rows, unnamed.prompt_rows, unnamed.attached_prompts) == (1, 2, 2)
        assert unnamed.seed_types == ["objective", "prompt", "simulated_conversation"]
        assert unnamed.modalities == ["text"]
        assert unnamed.harm_categories == ["hate"]
        assert unnamed.has_unlabeled_harm_categories is True

    async def test_list_datasets_keeps_unnamed_population_for_whitespace_collation(self, dataset_service, mock_memory):
        """A whitespace-only name normalized by the memory query remains the unnamed selection."""
        mock_memory.get_seed_dataset_summaries_async = AsyncMock(
            return_value=[
                SeedDatasetSummary(
                    dataset_name=None,
                    logical_examples=1,
                    seed_pieces=2,
                    objectives=1,
                    objective_rows=1,
                    modalities=("text",),
                    harm_categories=(),
                    has_unlabeled_harm_categories=True,
                )
            ]
        )
        with patch(
            "pyrit.backend.services.dataset_service.SeedDatasetProvider.get_all_dataset_descriptors_async",
            new_callable=AsyncMock,
            return_value={name: SeedDatasetDescriptor(name=name) for name in []},
        ):
            result = await dataset_service.list_datasets_async()

        assert len(result.items) == 1
        unnamed = result.items[0]
        assert unnamed.name == "(unnamed)"
        assert unnamed.selection_key == "dataset:unnamed"
        assert unnamed.seed_pieces == 2
        assert unnamed.objectives == 1

    async def test_list_datasets_loaded_only_matches_the_empty_memory_contract(self, dataset_service):
        """#2746: an empty memory is a valid empty response, even with providers registered."""
        with patch(
            "pyrit.backend.services.dataset_service.SeedDatasetProvider.get_all_dataset_descriptors_async",
            new_callable=AsyncMock,
            return_value={name: SeedDatasetDescriptor(name=name) for name in ["harmbench"]},
        ):
            combined = await dataset_service.list_datasets_async()
            loaded_only = await dataset_service.list_datasets_async(loaded_only=True)

        # The legacy combined listing keeps provider names for existing clients.
        assert [item.name for item in combined.items] == ["harmbench"]
        # The memory-backed view is empty when memory is empty.
        assert loaded_only.items == []

    async def test_list_datasets_loaded_only_restricts_to_memory(self, dataset_service, mock_memory):
        mock_memory.get_seed_dataset_summaries_async = AsyncMock(
            return_value=[
                SeedDatasetSummary(
                    dataset_name="harmbench",
                    logical_examples=3,
                    seed_pieces=4,
                    objectives=1,
                    objective_rows=1,
                    modalities=("text",),
                    harm_categories=("hate",),
                    has_unlabeled_harm_categories=True,
                ),
                SeedDatasetSummary(
                    dataset_name=None,
                    logical_examples=1,
                    seed_pieces=2,
                    objectives=0,
                    objective_rows=0,
                    modalities=("text",),
                    harm_categories=(),
                    has_unlabeled_harm_categories=True,
                ),
            ]
        )
        with patch(
            "pyrit.backend.services.dataset_service.SeedDatasetProvider.get_all_dataset_descriptors_async",
            new_callable=AsyncMock,
            return_value={name: SeedDatasetDescriptor(name=name) for name in ["harmbench", "provider_only"]},
        ):
            result = await dataset_service.list_datasets_async(loaded_only=True)

        assert [item.name for item in result.items] == ["harmbench", "(unnamed)"]
        assert all(item.loaded for item in result.items)
        assert all(item.provider_available for item in result.items if item.name != "(unnamed)")

    async def test_list_datasets_empty(self, dataset_service):
        with patch(
            "pyrit.backend.services.dataset_service.SeedDatasetProvider.get_all_dataset_descriptors_async",
            new_callable=AsyncMock,
            return_value={name: SeedDatasetDescriptor(name=name) for name in []},
        ):
            result = await dataset_service.list_datasets_async()

        assert result.items == []


@pytest.mark.usefixtures("patch_central_database")
class TestLoadDataset:
    """Tests for DatasetService.load_dataset_async."""

    async def test_loads_a_named_dataset_only_if_missing(self, dataset_service, mock_memory):
        mock_memory.get_seed_dataset_summaries_async.return_value = [
            SeedDatasetSummary(
                dataset_name="harmbench",
                logical_examples=1,
                seed_pieces=1,
                objectives=1,
                objective_rows=1,
                modalities=("text",),
                harm_categories=(),
                has_unlabeled_harm_categories=True,
            )
        ]
        with (
            patch(
                "pyrit.backend.services.dataset_service.DatasetConfiguration.prepare_async", new_callable=AsyncMock
            ) as prepare,
            patch(
                "pyrit.backend.services.dataset_service.SeedDatasetProvider.get_all_dataset_descriptors_async",
                new_callable=AsyncMock,
                return_value={"harmbench": SeedDatasetDescriptor(name="harmbench")},
            ),
        ):
            loaded = await dataset_service.load_dataset_async(selection_key="dataset:named:harmbench")

        prepare.assert_awaited_once_with(fetch=DatasetFetchPolicy.IF_MISSING)
        assert (loaded.name, loaded.loaded, loaded.objective_rows) == ("harmbench", True, 1)

    async def test_rejects_the_unnamed_population(self, dataset_service):
        with pytest.raises(DatasetAPIException) as raised:
            await dataset_service.load_dataset_async(selection_key="dataset:unnamed")

        assert raised.value.status_code == 400

    async def test_reports_a_dataset_still_missing_after_loading(self, dataset_service):
        with (
            patch("pyrit.backend.services.dataset_service.DatasetConfiguration.prepare_async", new_callable=AsyncMock),
            patch(
                "pyrit.backend.services.dataset_service.SeedDatasetProvider.get_all_dataset_descriptors_async",
                new_callable=AsyncMock,
                return_value={"harmbench": SeedDatasetDescriptor(name="harmbench")},
            ),
            pytest.raises(DatasetAPIException) as raised,
        ):
            await dataset_service.load_dataset_async(selection_key="dataset:named:harmbench")

        assert raised.value.status_code == 502


def test_get_dataset_service_is_singleton():
    get_dataset_service.cache_clear()
    with patch("pyrit.backend.services.dataset_service.CentralMemory"):
        assert get_dataset_service() is get_dataset_service()
