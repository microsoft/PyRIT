# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Unit tests for the LoadDatasets initializer and its deprecated LoadDefaultDatasets name.
"""

import asyncio
import gc
import re
import weakref
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import get_ident
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.datasets import SeedDatasetProvider
from pyrit.memory import MemoryInterface
from pyrit.models import SeedDataset, SeedObjective
from pyrit.prompt_target import PromptTarget
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, TargetRegistry
from pyrit.scenario.core import DatasetFetchError
from pyrit.setup.initializers import LoadDatasets, LoadDefaultDatasets
from pyrit.setup.initializers.techniques import build_technique_factories


@dataclass
class _FakeMetadata:
    registry_name: str
    default_datasets: tuple[str, ...] = field(default_factory=tuple)


def _provider(
    name: str, *, values: list[str] | None = None, error: Exception | None = None, gate: asyncio.Event | None = None
) -> MagicMock:
    dataset = SeedDataset(
        dataset_name=name, seeds=[SeedObjective(value=value, dataset_name=name) for value in values or [name]]
    )

    async def fetch_async(*, cache: bool = True) -> SeedDataset:
        if gate is not None:
            await gate.wait()
        if error is not None:
            raise error
        return dataset

    provider = MagicMock(spec=SeedDatasetProvider)
    provider.dataset_name = name
    provider.fetch_dataset_async = AsyncMock(side_effect=fetch_async)
    return provider


@contextmanager
def _fake_registry(
    providers: list[MagicMock], *, scenario_defaults: tuple[str, ...] = (), tagged: list[str] | None = None
) -> Generator[None, None, None]:
    """Stand in for the provider registry and the scenario catalog, which unit tests must not reach."""
    by_name = {provider.dataset_name: provider for provider in providers}
    event_loop_thread = get_ident()

    async def names_async(filters: object = None) -> list[str]:
        return list(tagged or []) if filters is not None else sorted(by_name)

    async def lookup_async(*, dataset_names: list[str]) -> dict[str, MagicMock]:
        return {name: by_name[name] for name in dataset_names if name in by_name}

    def scenario_metadata() -> list[_FakeMetadata]:
        assert get_ident() != event_loop_thread
        return [_FakeMetadata(registry_name="scenario", default_datasets=scenario_defaults)]

    with (
        patch.object(SeedDatasetProvider, "get_all_dataset_names_async", side_effect=names_async),
        patch.object(SeedDatasetProvider, "get_providers_by_name_async", side_effect=lookup_async),
        patch.object(ScenarioRegistry, "get_all_registered_class_metadata", side_effect=scenario_metadata),
    ):
        yield


def _initializer(args: dict[str, object] | None = None, *, cls: type[LoadDatasets] = LoadDatasets) -> LoadDatasets:
    initializer = cls()
    initializer.set_params_from_args(args=args or {})
    return initializer


async def _stored_values_async(memory: MemoryInterface, *, dataset_name: str) -> set[str]:
    return {seed.value for seed in await memory.get_seeds_async(dataset_name=dataset_name)}


@pytest.fixture(autouse=True)
def no_background_load() -> Iterator[None]:
    """Give each test its own background-load slot and cancel a load a test leaves running."""
    LoadDatasets._background_load = None
    yield
    task = LoadDatasets._background_load
    if task is not None and not task.done():
        task.cancel()
    LoadDatasets._background_load = None


@pytest.fixture
def populated_technique_registry() -> Iterator[None]:
    """Populate the technique + target registries so scenario metadata building succeeds."""
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()

    adv_target = MagicMock(spec=PromptTarget)
    adv_target.capabilities.includes.return_value = True
    TargetRegistry.get_registry_singleton().instances.register(adv_target, name="adversarial_chat")

    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories())
    yield
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()


def test_supported_parameters_defaults() -> None:
    params = {parameter.name: parameter.default for parameter in LoadDatasets.supported_parameters()}

    assert params == {"all": False, "dataset_names": [], "tags": [], "reload": False, "background": False}


@pytest.mark.usefixtures("patch_central_database")
class TestLoadDatasetsSelection:
    """Which datasets load; memory is a real SQLite database and every provider is a fake."""

    async def test_default_loads_the_scenario_datasets_not_stored_yet_async(
        self, sqlite_instance: MemoryInterface
    ) -> None:
        await sqlite_instance.add_seeds_to_memory_async(
            seeds=[SeedObjective(value="stored copy", dataset_name="stored")], added_by="user"
        )
        stored, missing, unused = _provider("stored"), _provider("missing", values=["one", "two"]), _provider("unused")

        with _fake_registry([stored, missing, unused], scenario_defaults=("stored", "missing", "stored")):
            await _initializer().initialize_async()

        stored.fetch_dataset_async.assert_not_awaited()
        unused.fetch_dataset_async.assert_not_awaited()
        missing.fetch_dataset_async.assert_awaited_once()
        assert await _stored_values_async(sqlite_instance, dataset_name="stored") == {"stored copy"}
        assert await _stored_values_async(sqlite_instance, dataset_name="missing") == {"one", "two"}

    async def test_all_loads_every_registered_dataset_async(self, sqlite_instance: MemoryInterface) -> None:
        with _fake_registry([_provider("a"), _provider("b"), _provider("c")], scenario_defaults=("a",)):
            await _initializer({"all": True}).initialize_async()

        assert sorted(await sqlite_instance.get_seed_dataset_names_async()) == ["a", "b", "c"]

    async def test_dataset_names_limits_the_selection_async(self, sqlite_instance: MemoryInterface) -> None:
        wanted, other = _provider("wanted"), _provider("other")

        with _fake_registry([wanted, other], scenario_defaults=("other",)):
            await _initializer({"dataset_names": ["wanted", "wanted"]}).initialize_async()

        wanted.fetch_dataset_async.assert_awaited_once()
        other.fetch_dataset_async.assert_not_awaited()
        assert await sqlite_instance.get_seed_dataset_names_async() == ["wanted"]

    async def test_tags_select_datasets_by_metadata_async(self, sqlite_instance: MemoryInterface) -> None:
        with _fake_registry([_provider("a"), _provider("b")], tagged=["b"]):
            await _initializer({"tags": ["safety"]}).initialize_async()

        assert await sqlite_instance.get_seed_dataset_names_async() == ["b"]

    async def test_empty_selection_loads_nothing_async(
        self, *, sqlite_instance: MemoryInterface, caplog: pytest.LogCaptureFixture
    ) -> None:
        with _fake_registry([_provider("a")], tagged=[]):
            await _initializer({"tags": ["unmatched"]}).initialize_async()

        assert await sqlite_instance.get_seed_dataset_names_async() == []
        assert "No datasets matched the requested selection" in caplog.text

    @pytest.mark.parametrize(
        "args",
        [
            {"all": True, "dataset_names": ["a"]},
            {"all": True, "tags": ["safety"]},
            {"dataset_names": ["a"], "tags": ["safety"]},
        ],
    )
    async def test_conflicting_selectors_fail_before_fetching_async(
        self, *, sqlite_instance: MemoryInterface, args: dict[str, object]
    ) -> None:
        provider = _provider("a")

        with _fake_registry([provider], tagged=["a"]), pytest.raises(ValueError, match="Set only one of"):
            await _initializer(args).initialize_async()

        provider.fetch_dataset_async.assert_not_awaited()
        assert await sqlite_instance.get_seed_dataset_names_async() == []

    async def test_unknown_dataset_name_fails_before_fetching_async(self, sqlite_instance: MemoryInterface) -> None:
        known = _provider("known")

        with (
            _fake_registry([known]),
            pytest.raises(ValueError, match=r"Datasets \['typo'\] have no registered provider"),
        ):
            await _initializer({"dataset_names": ["known", "typo"]}).initialize_async()

        known.fetch_dataset_async.assert_not_awaited()
        assert await sqlite_instance.get_seed_dataset_names_async() == []


@pytest.mark.usefixtures("patch_central_database")
class TestLoadDatasetsLoading:
    """Reloading, failures, and loading one dataset at a time."""

    async def test_reload_replaces_stored_copies_from_the_provider_async(
        self, sqlite_instance: MemoryInterface
    ) -> None:
        await sqlite_instance.add_seeds_to_memory_async(
            seeds=[SeedObjective(value="old", dataset_name="d")], added_by="user"
        )
        provider = _provider("d", values=["new"])

        with (
            _fake_registry([provider]),
            patch(
                "pyrit.datasets.get_recorded_generation_providers_async",
                side_effect=AssertionError("reload must not generate datasets again"),
            ),
        ):
            await _initializer({"dataset_names": ["d"], "reload": "true"}).initialize_async()

        provider.fetch_dataset_async.assert_awaited_once_with(cache=False)
        assert await _stored_values_async(sqlite_instance, dataset_name="d") == {"new"}

    async def test_failed_reload_keeps_the_stored_copy_async(self, sqlite_instance: MemoryInterface) -> None:
        await sqlite_instance.add_seeds_to_memory_async(
            seeds=[SeedObjective(value="old", dataset_name="d")], added_by="user"
        )

        with (
            _fake_registry([_provider("d", values=["new"], error=ConnectionError("upstream down"))]),
            pytest.raises(DatasetFetchError, match="'d'.*upstream down") as raised,
        ):
            await _initializer({"dataset_names": ["d"], "reload": True}).initialize_async()

        assert raised.value.dataset_name == "d"
        assert await _stored_values_async(sqlite_instance, dataset_name="d") == {"old"}

    async def test_failed_dataset_raises_and_keeps_the_datasets_stored_before_it_async(
        self, sqlite_instance: MemoryInterface
    ) -> None:
        gated = _provider("gated", error=PermissionError("401 gated"))
        last = _provider("last")

        with (
            _fake_registry([_provider("first"), gated, last], scenario_defaults=("first", "gated", "last")),
            pytest.raises(DatasetFetchError, match="'gated'.*401 gated") as raised,
        ):
            await _initializer().initialize_async()

        assert raised.value.dataset_name == "gated"
        last.fetch_dataset_async.assert_not_awaited()
        assert await sqlite_instance.get_seed_dataset_names_async() == ["first"]

    async def test_next_start_loads_only_what_is_still_missing_async(self, sqlite_instance: MemoryInterface) -> None:
        first = _provider("first")

        with _fake_registry([first, _provider("gated", error=PermissionError("401 gated"))]):
            with pytest.raises(DatasetFetchError):
                await _initializer({"dataset_names": ["first", "gated"]}).initialize_async()

        gated = _provider("gated")
        with _fake_registry([first, gated]):
            await _initializer({"dataset_names": ["first", "gated"]}).initialize_async()

        first.fetch_dataset_async.assert_awaited_once()
        gated.fetch_dataset_async.assert_awaited_once()
        assert sorted(await sqlite_instance.get_seed_dataset_names_async()) == ["first", "gated"]

    async def test_loads_one_dataset_at_a_time_and_keeps_none_async(self, sqlite_instance: MemoryInterface) -> None:
        fetched: list[weakref.ref[SeedObjective]] = []
        alive_when_fetching: list[int] = []
        active = most_active = 0

        def tracked_provider(name: str) -> MagicMock:
            async def fetch_async(*, cache: bool = True) -> SeedDataset:
                nonlocal active, most_active
                active += 1
                most_active = max(most_active, active)
                gc.collect()
                alive_when_fetching.append(sum(ref() is not None for ref in fetched))
                await asyncio.sleep(0)
                seed = SeedObjective(value=f"{name} objective", dataset_name=name)
                fetched.append(weakref.ref(seed))
                active -= 1
                return SeedDataset(dataset_name=name, seeds=[seed])

            provider = MagicMock(spec=SeedDatasetProvider)
            provider.dataset_name = name
            provider.fetch_dataset_async = AsyncMock(side_effect=fetch_async)
            return provider

        with _fake_registry([tracked_provider(name) for name in ("a", "b", "c")]):
            await _initializer({"all": True}).initialize_async()

        gc.collect()
        assert most_active == 1
        assert alive_when_fetching == [0, 0, 0]
        assert not any(ref() is not None for ref in fetched)
        assert sorted(await sqlite_instance.get_seed_dataset_names_async()) == ["a", "b", "c"]


@pytest.mark.usefixtures("patch_central_database")
class TestLoadDatasetsBackground:
    """``background`` starts the load as a task and returns without waiting for it."""

    async def test_returns_before_the_load_finishes_then_stores_async(self, sqlite_instance: MemoryInterface) -> None:
        gate = asyncio.Event()
        provider = _provider("slow", gate=gate)

        with _fake_registry([provider], scenario_defaults=("slow",)):
            await _initializer({"background": True}).initialize_async()
            task = LoadDatasets._background_load
            assert task is not None
            await asyncio.sleep(0)
            assert not task.done()
            assert await sqlite_instance.get_seed_dataset_names_async() == []

            gate.set()
            await task

        assert await sqlite_instance.get_seed_dataset_names_async() == ["slow"]

    async def test_second_start_is_skipped_while_one_runs_async(
        self, *, sqlite_instance: MemoryInterface, caplog: pytest.LogCaptureFixture
    ) -> None:
        gate = asyncio.Event()
        first, second = _provider("first", gate=gate), _provider("second")

        with _fake_registry([first, second]):
            await _initializer({"dataset_names": ["first"], "background": True}).initialize_async()
            task = LoadDatasets._background_load
            with caplog.at_level("INFO"):
                await _initializer({"dataset_names": ["second"], "background": True}).initialize_async()
            assert LoadDatasets._background_load is task

            gate.set()
            assert task is not None
            await task

        second.fetch_dataset_async.assert_not_awaited()
        assert await sqlite_instance.get_seed_dataset_names_async() == ["first"]
        assert "A background dataset load is already running" in caplog.text

    async def test_unexpected_error_is_logged_not_raised_async(
        self, *, sqlite_instance: MemoryInterface, caplog: pytest.LogCaptureFixture
    ) -> None:
        with (
            _fake_registry([_provider("a")], scenario_defaults=("a",)),
            patch.object(
                sqlite_instance, "get_seed_dataset_names_async", side_effect=RuntimeError("database unavailable")
            ),
        ):
            await _initializer({"background": True}).initialize_async()
            task = LoadDatasets._background_load
            assert task is not None
            await task

        assert "Background dataset loading stopped before it finished: RuntimeError: database unavailable" in (
            caplog.text
        )

    async def test_failed_dataset_is_logged_as_an_error_with_urls_redacted_async(
        self, *, sqlite_instance: MemoryInterface, caplog: pytest.LogCaptureFixture
    ) -> None:
        gated = _provider("gated", error=PermissionError("401 for https://example.test/data?token=hunter2"))

        with _fake_registry([_provider("first"), gated], scenario_defaults=("first", "gated")):
            await _initializer({"background": True}).initialize_async()
            task = LoadDatasets._background_load
            assert task is not None
            await task

        assert task.exception() is None
        errors = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
        assert len(errors) == 1
        assert "DatasetFetchError" in errors[0]
        assert "'gated'" in errors[0]
        assert "https://example.test/data" in errors[0]
        assert "hunter2" not in caplog.text
        assert await sqlite_instance.get_seed_dataset_names_async() == ["first"]


@pytest.mark.usefixtures("patch_central_database")
class TestLoadDefaultDatasets:
    """The deprecated name warns and otherwise behaves exactly like ``LoadDatasets``."""

    def test_is_a_renamed_load_datasets(self) -> None:
        assert issubclass(LoadDefaultDatasets, LoadDatasets)
        assert LoadDefaultDatasets.supported_parameters() == LoadDatasets.supported_parameters()

    async def test_warns_and_loads_the_scenario_datasets_async(
        self, *, sqlite_instance: MemoryInterface, caplog: pytest.LogCaptureFixture
    ) -> None:
        message = (
            "LoadDefaultDatasets (load_default_datasets) is deprecated and will be removed in 1.5.0. "
            "Use LoadDatasets (load_datasets) instead."
        )
        with (
            _fake_registry([_provider("a"), _provider("b"), _provider("c")], scenario_defaults=("a", "b")),
            pytest.warns(DeprecationWarning, match=re.escape(message)),
            caplog.at_level("WARNING", logger="pyrit.setup.initializers.load_default_datasets"),
        ):
            await _initializer(cls=LoadDefaultDatasets).initialize_async()

        # Default filters hide the DeprecationWarning in servers and notebooks, so the same text is logged.
        alias_logs = [record for record in caplog.records if record.name.endswith("load_default_datasets")]
        assert [(record.levelname, record.getMessage()) for record in alias_logs] == [("WARNING", message)]
        assert sorted(await sqlite_instance.get_seed_dataset_names_async()) == ["a", "b"]

    async def test_tags_still_select_datasets_async(self, sqlite_instance: MemoryInterface) -> None:
        with _fake_registry([_provider("a"), _provider("b")], tagged=["b"]), pytest.warns(DeprecationWarning):
            await _initializer({"tags": ["safety"]}, cls=LoadDefaultDatasets).initialize_async()

        assert await sqlite_instance.get_seed_dataset_names_async() == ["b"]


@pytest.mark.usefixtures("patch_central_database")
async def test_registered_datasets_include_every_scenario_default_async(populated_technique_registry) -> None:
    """Every dataset a registered scenario uses by default has a registered provider, so the default selection loads."""
    available_datasets = set(await SeedDatasetProvider.get_all_dataset_names_async())

    with patch("pyrit.prompt_target.OpenAIChatTarget", side_effect=AssertionError("Implicit provider")):
        registry = ScenarioRegistry.get_registry_singleton()
        registry._metadata_cache = None
        metadata_list = list(registry.get_all_registered_class_metadata())

    missing_datasets = [
        f"{metadata.registry_name} requires '{dataset_name}'"
        for metadata in metadata_list
        for dataset_name in metadata.default_datasets
        if dataset_name not in available_datasets
    ]
    assert not missing_datasets, "Scenarios require datasets no provider registers:\n" + "\n".join(missing_datasets)
