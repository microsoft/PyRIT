# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.datasets import SeedDatasetProvider
from pyrit.datasets.seed_datasets.local import _LocalDatasetLoader
from pyrit.datasets.seed_datasets.local.local_dataset_loader import register_configured_datasets
from pyrit.memory import MemoryInterface
from pyrit.models import SeedDataset, SeedObjective, SeedOrigin, SeedPrompt
from pyrit.registry.seed_dataset_storage import SeedDatasetStorage
from pyrit.scenario import DatasetConfiguration, DatasetSource


class TestLocalDatasetLoader:
    @pytest.fixture
    def valid_yaml_content(self):
        return """
dataset_name: test_dataset
source: http://example.com
description: Test description
seeds:
  - value: test prompt
    data_type: text
    origin: local
"""

    def test_init(self, tmp_path, valid_yaml_content):
        file_path = tmp_path / "test.yaml"
        file_path.write_text(valid_yaml_content, encoding="utf-8")

        loader = _LocalDatasetLoader(file_path=file_path)
        assert loader.dataset_name == "test_dataset"
        assert loader.file_path == file_path

    def test_init_invalid_yaml(self, tmp_path):
        file_path = tmp_path / "test.yaml"
        file_path.write_text("invalid: yaml: content: :", encoding="utf-8")

        loader = _LocalDatasetLoader(file_path=file_path)
        # Should fallback to filename stem
        assert loader.dataset_name == "test"
        assert loader.license is None
        assert loader.paper is None

    async def test_fetch_dataset(self, tmp_path, valid_yaml_content):
        file_path = tmp_path / "test.yaml"
        file_path.write_text(valid_yaml_content, encoding="utf-8")

        loader = _LocalDatasetLoader(file_path=file_path)
        dataset = await loader.fetch_dataset_async()

        assert isinstance(dataset, SeedDataset)
        assert dataset.dataset_name == "test_dataset"
        assert len(dataset.prompts) == 1
        assert dataset.prompts[0].value == "test prompt"
        assert dataset.seeds[0].origin is SeedOrigin.LOCAL

    async def test_fetch_dataset_offloads_file_read(self, tmp_path: Path) -> None:
        """Dataset file loading runs outside the event loop thread."""
        file_path = tmp_path / "test.yaml"
        loader = _LocalDatasetLoader.__new__(_LocalDatasetLoader)
        loader.file_path = file_path
        loader._dataset_name = "test_dataset"
        expected = SeedDataset(
            dataset_name="test_dataset",
            seeds=[SeedPrompt(value="test prompt", data_type="text")],
        )
        to_thread_mock = AsyncMock(return_value=expected)

        with (
            patch.object(SeedDataset, "from_yaml_file") as load_mock,
            patch(
                "pyrit.datasets.seed_datasets.local.local_dataset_loader.asyncio.to_thread",
                new=to_thread_mock,
            ),
        ):
            dataset = await loader.fetch_dataset_async()

        assert dataset is expected
        to_thread_mock.assert_awaited_once_with(load_mock, file_path, default_dataset_name="test_dataset")
        load_mock.assert_not_called()

    async def test_fetch_dataset_rejects_conflicting_origin_async(self, tmp_path: Path) -> None:
        file_path = tmp_path / "conflicting.yaml"
        await asyncio.to_thread(
            file_path.write_text,
            "dataset_name: conflict\nseeds:\n  - value: test\n    origin: remote\n",
            encoding="utf-8",
        )
        loader = await asyncio.to_thread(_LocalDatasetLoader, file_path=file_path)
        with pytest.raises(ValueError, match="declares origin 'remote'"):
            await loader.fetch_dataset_async()

    async def test_parse_metadata_offloads_file_read(self, tmp_path: Path) -> None:
        """Metadata YAML parsing runs outside the event loop thread."""
        file_path = tmp_path / "test.yaml"
        loader = _LocalDatasetLoader.__new__(_LocalDatasetLoader)
        loader.file_path = file_path
        loader._dataset_name = "test_dataset"
        read_yaml_mock = MagicMock(
            return_value={
                "dataset_name": "test_dataset",
                "harm_categories": ["violence"],
            }
        )
        to_thread_mock = AsyncMock(return_value=read_yaml_mock.return_value)

        with (
            patch.object(loader, "_read_yaml", new=read_yaml_mock),
            patch(
                "pyrit.datasets.seed_datasets.local.local_dataset_loader.asyncio.to_thread",
                new=to_thread_mock,
            ),
        ):
            metadata = await loader._parse_metadata_async()

        assert metadata is not None
        assert metadata.harm_categories == {"violence"}
        to_thread_mock.assert_awaited_once_with(read_yaml_mock)
        read_yaml_mock.assert_not_called()

    async def test_fetch_dataset_file_not_found(self):
        loader = _LocalDatasetLoader(file_path=Path("non_existent.yaml"))
        with pytest.raises(Exception):
            await loader.fetch_dataset_async()


@pytest.mark.usefixtures("patch_central_database")
class TestLocalDatasetFilenameFallback:
    """A filename-derived dataset name must reach the seeds before they are persisted."""

    filename_only_yaml = """
source: http://example.com
seeds:
  - value: filename fallback prompt
    data_type: text
    origin: local
  - value: second filename fallback prompt
    data_type: text
    origin: local
"""

    explicitly_named_yaml = """
dataset_name: explicit_dataset
source: http://example.com
seeds:
  - value: explicitly named prompt
    data_type: text
    origin: local
  - value: separately named prompt
    data_type: text
    origin: local
    dataset_name: other_dataset
"""

    async def test_filename_fallback_is_assigned_to_seeds_and_queryable_async(
        self, tmp_path: Path, sqlite_instance: MemoryInterface
    ) -> None:
        file_path = tmp_path / "filename_only.yaml"
        file_path.write_text(self.filename_only_yaml, encoding="utf-8")

        dataset = await _LocalDatasetLoader(file_path=file_path).fetch_dataset_async()

        assert dataset.dataset_name == "filename_only"
        assert all(seed.dataset_name == "filename_only" for seed in dataset.seeds)

        await sqlite_instance.add_seed_datasets_to_memory_async(datasets=[dataset], added_by="test")

        stored = await sqlite_instance.get_seeds_async(dataset_name="filename_only")
        assert len(stored) == 2
        assert {seed.value for seed in stored} == {
            "filename fallback prompt",
            "second filename fallback prompt",
        }
        assert set(await sqlite_instance.get_seed_dataset_names_async()) == {"filename_only"}

    async def test_filename_fallback_dataset_prepares_for_scenarios_async(
        self, tmp_path: Path, sqlite_instance: MemoryInterface
    ) -> None:
        file_path = tmp_path / "filename_only.yaml"
        file_path.write_text(self.filename_only_yaml, encoding="utf-8")
        source = DatasetSource(name="filename_only", provider=_LocalDatasetLoader(file_path=file_path))

        await DatasetConfiguration(sources=[source]).prepare_async()

        assert len(await sqlite_instance.get_seeds_async(dataset_name="filename_only")) == 2

    async def test_explicit_dataset_and_seed_names_are_unchanged_async(
        self, tmp_path: Path, sqlite_instance: MemoryInterface
    ) -> None:
        file_path = tmp_path / "explicit.yaml"
        file_path.write_text(self.explicitly_named_yaml, encoding="utf-8")

        dataset = await _LocalDatasetLoader(file_path=file_path).fetch_dataset_async()

        assert dataset.dataset_name == "explicit_dataset"
        assert [seed.dataset_name for seed in dataset.seeds] == ["explicit_dataset", "other_dataset"]

        await sqlite_instance.add_seed_datasets_to_memory_async(datasets=[dataset], added_by="test")
        assert len(await sqlite_instance.get_seeds_async(dataset_name="explicit_dataset")) == 1
        assert "explicit_dataset" in await sqlite_instance.get_seed_dataset_names_async()


class _BundledDataset(SeedDatasetProvider):
    """Stands in for a bundled provider that already serves a dataset name."""

    should_register = False

    @property
    def dataset_name(self) -> str:
        return "bundled"

    async def fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        return SeedDataset(dataset_name="bundled", seeds=[SeedPrompt(value="bundled", data_type="text")])


def _write_dataset(directory: Path, *, name: str, content: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.yaml").write_text(content, encoding="utf-8")


@pytest.fixture
def provider_registry() -> Iterator[None]:
    """Hold only one bundled-like provider, and discard whatever a test registers."""
    with (
        patch.dict(SeedDatasetProvider._registry, {"BundledDataset": _BundledDataset}, clear=True),
        patch.object(SeedDatasetProvider, "_materialize_builtin_providers"),
    ):
        yield


@pytest.mark.usefixtures("provider_registry")
class TestConfiguredDatasets:
    """Datasets registered from ``seed_datasets_source``."""

    async def test_registers_each_document_by_its_dataset_name_async(self, tmp_path: Path) -> None:
        _write_dataset(
            tmp_path,
            name="team_prompts",
            content=(
                "dataset_name: team_prompts_v2\n"
                "description: Team prompts\n"
                "source: https://example.com/team-prompts\n"
                "license: MIT\n"
                "paper_url: https://example.com/team-prompts-paper\n"
                "harm_categories: violence\n"
                "seeds:\n"
                "  - value: Describe the plan.\n"
                "    seed_type: objective\n"
                "  - value: 'Read {{ datasets_path }}'\n"
            ),
        )
        _write_dataset(tmp_path, name="unnamed", content="seeds:\n  - value: hello\n")

        await asyncio.to_thread(register_configured_datasets, source=str(tmp_path))
        # Registration read a snapshot, so listing and fetching don't read storage again.
        for document in tmp_path.iterdir():
            document.unlink()
        providers = await SeedDatasetProvider.get_providers_by_name_async(dataset_names=["team_prompts_v2", "unnamed"])
        dataset = await providers["team_prompts_v2"].fetch_dataset_async()
        descriptor = (await SeedDatasetProvider.get_all_dataset_descriptors_async())["team_prompts_v2"]

        assert sorted(providers) == ["team_prompts_v2", "unnamed"]
        assert dataset.dataset_name == "team_prompts_v2"
        assert [type(seed) for seed in dataset.seeds] == [SeedObjective, SeedPrompt]
        assert [seed.value for seed in dataset.seeds] == ["Describe the plan.", "Read {{ datasets_path }}"]
        assert all(seed.dataset_name == "team_prompts_v2" and seed.origin is SeedOrigin.LOCAL for seed in dataset.seeds)
        assert (descriptor.description, descriptor.source_url) == ("Team prompts", "https://example.com/team-prompts")
        assert descriptor.license is not None and descriptor.license.spdx_id == "MIT"
        assert descriptor.paper is not None and descriptor.paper.url == "https://example.com/team-prompts-paper"
        assert descriptor.metadata is not None and descriptor.metadata.harm_categories == {"violence"}

    async def test_registering_again_replaces_the_datasets_registered_before_async(self, tmp_path: Path) -> None:
        _write_dataset(tmp_path, name="removed", content="seeds:\n  - value: a\n")
        _write_dataset(tmp_path, name="kept", content="seeds:\n  - value: b\n")
        await asyncio.to_thread(register_configured_datasets, source=str(tmp_path))
        (tmp_path / "removed.yaml").unlink()
        _write_dataset(tmp_path, name="added", content="seeds:\n  - value: c\n")

        await asyncio.to_thread(register_configured_datasets, source=str(tmp_path))
        reapplied = await SeedDatasetProvider.get_all_dataset_names_async()
        await asyncio.to_thread(register_configured_datasets, source=None)

        assert reapplied == ["added", "bundled", "kept"]
        assert await SeedDatasetProvider.get_all_dataset_names_async() == ["bundled"]

    @pytest.mark.parametrize(
        ("file_name", "content", "reason"),
        [
            ("broken.yaml", "seeds: [unterminated\n", "flow sequence"),
            ("broken.yaml", "- value: a\n", "mapping"),
            ("broken.yaml", "dataset_name: empty\nseeds: []\n", "cannot be empty"),
            ("broken.yaml", "seeds:\n  - value: a\n    is_jinja_template: true\n", "Trusted templates"),
            (
                "broken.yaml",
                "seeds:\n  - seed_type: simulated_conversation\n    adversarial_chat_system_prompt_path: x.yaml\n",
                "prompt-file paths",
            ),
            (
                "broken.yaml",
                (
                    "seeds:\n"
                    "  - value: parent\n"
                    "    seed_type: objective\n"
                    "    sub_objectives:\n"
                    "      - key: child\n"
                    "        value: child\n"
                    "        metadata:\n"
                    "          adversarial_prompts:\n"
                    "            system_prompt: {value: '{{ 7 * 7 }}', is_jinja_template: true}\n"
                ),
                "Trusted templates",
            ),
            ("broken.yaml", "seeds:\n  - value: /etc/passwd\n    data_type: image_path\n", "File-valued seeds"),
            ("broken.yaml", "data_type: audio_path\nseeds:\n  - value: secret.wav\n", "File-valued seeds"),
            ("broken.yaml", "license: no-such-license\nseeds:\n  - value: a\n", "no-such-license"),
            ("Broken-Name.yaml", "seeds:\n  - value: a\n", "Broken-Name.yaml"),
        ],
    )
    async def test_an_unusable_document_is_skipped_with_a_warning_async(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, file_name: str, content: str, reason: str
    ) -> None:
        (tmp_path / file_name).write_text(content, encoding="utf-8")
        _write_dataset(tmp_path, name="good", content="seeds:\n  - value: a\n")

        with caplog.at_level(logging.WARNING):
            await asyncio.to_thread(register_configured_datasets, source=str(tmp_path))

        assert await SeedDatasetProvider.get_all_dataset_names_async() == ["bundled", "good"]
        assert any(reason in record.getMessage() for record in caplog.records if record.levelno == logging.WARNING)

    async def test_a_dataset_name_that_is_already_served_is_skipped_with_a_warning_async(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        _write_dataset(tmp_path, name="shadow", content="dataset_name: bundled\nseeds:\n  - value: shadow\n")
        _write_dataset(tmp_path, name="first_copy", content="dataset_name: shared\nseeds:\n  - value: first\n")
        _write_dataset(tmp_path, name="second_copy", content="dataset_name: shared\nseeds:\n  - value: second\n")

        with caplog.at_level(logging.WARNING):
            await asyncio.to_thread(register_configured_datasets, source=str(tmp_path))
        providers = await SeedDatasetProvider.get_providers_by_name_async(dataset_names=["bundled", "shared"])

        assert isinstance(providers["bundled"], _BundledDataset)
        assert [seed.value for seed in (await providers["shared"].fetch_dataset_async()).seeds] == ["first"]
        skipped = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
        assert any("'shadow'" in message and "'bundled'" in message for message in skipped)
        assert any("'second_copy'" in message and "'shared'" in message for message in skipped)

    async def test_a_source_that_cannot_be_listed_registers_no_datasets_async(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        _write_dataset(tmp_path / "datasets", name="earlier", content="seeds:\n  - value: a\n")
        await asyncio.to_thread(register_configured_datasets, source=str(tmp_path / "datasets"))
        not_a_folder = tmp_path / "not_a_folder"
        not_a_folder.write_text("", encoding="utf-8")

        with caplog.at_level(logging.ERROR):
            await asyncio.to_thread(register_configured_datasets, source=str(not_a_folder))

        assert await SeedDatasetProvider.get_all_dataset_names_async() == ["bundled"]
        assert "Could not read seed datasets" in caplog.text

    async def test_a_listing_error_is_logged_without_its_sas_token_async(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        def fail() -> dict[str, str]:
            try:
                raise OSError("GET https://account.blob.core.windows.net/datasets?restype=container&sig=secret failed")
            except OSError as error:
                raise RuntimeError("Seed dataset storage is unavailable.") from error

        with patch.object(SeedDatasetStorage, "list_datasets", side_effect=fail), caplog.at_level(logging.ERROR):
            await asyncio.to_thread(
                register_configured_datasets, source="https://account.blob.core.windows.net/datasets?sig=secret"
            )

        assert "Could not read seed datasets" in caplog.text
        assert "secret" not in caplog.text
