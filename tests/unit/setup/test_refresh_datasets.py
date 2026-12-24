# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Unit tests for the RefreshDatasets initializer.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.datasets import SeedDatasetProvider
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import SeedDataset, SeedPrompt
from pyrit.setup.initializers import RefreshDatasets

LOAD = "pyrit.setup.initializers.refresh_datasets.load_datasets_async"


class TestRefreshDatasetsProperties:
    """Property and parameter surface tests."""

    def test_description_mentions_refresh(self) -> None:
        description = RefreshDatasets().description
        assert isinstance(description, str)
        assert "refresh" in description.lower()

    def test_required_env_vars_is_empty(self) -> None:
        assert RefreshDatasets().required_env_vars == []

    def test_supported_parameters_defaults(self) -> None:
        params = {p.name: p for p in RefreshDatasets.supported_parameters()}
        assert params["days"].default == RefreshDatasets.DEFAULT_DAYS
        assert params["dataset_names"].default == []
        assert "tags" not in params


class TestRefreshDatasetsDays:
    """Validation of the days parameter."""

    def test_default_when_absent(self) -> None:
        initializer = RefreshDatasets()
        assert initializer.params["days"] == RefreshDatasets.DEFAULT_DAYS

    def test_zero_allowed(self) -> None:
        initializer = RefreshDatasets()
        initializer.set_params_from_args(args={"days": ["0"]})
        assert initializer.params["days"] == 0

    @pytest.mark.parametrize("bad", [["abc"], ["3.5"], ["1", "2"], []])
    def test_invalid_days(self, bad: list[str]) -> None:
        initializer = RefreshDatasets()
        with pytest.raises(ValueError):
            initializer.set_params_from_args(args={"days": bad})

    @pytest.mark.parametrize("days", [0.5, -0.5, 3.5])
    def test_fractional_yaml_days_fail_before_memory_access(self, days: float) -> None:
        initializer = RefreshDatasets()
        with patch.object(CentralMemory, "get_memory_instance", side_effect=AssertionError("Memory accessed")):
            with pytest.raises(ValueError):
                initializer.set_params_from_args(args={"days": days})

    async def test_negative_days_fail_before_memory_access(self) -> None:
        initializer = RefreshDatasets()
        initializer.set_params_from_args(args={"days": -1})
        with patch.object(CentralMemory, "get_memory_instance", side_effect=AssertionError("Memory accessed")):
            with pytest.raises(ValueError, match="non-negative"):
                await initializer.initialize_async()


class TestRefreshDatasetsSelection:
    """Selection precedence and provider-registration filtering (memory mocked)."""

    def _mock_memory(self, *, names_in_memory: list[str]) -> MagicMock:
        memory = MagicMock(spec=MemoryInterface)
        memory.get_seed_dataset_names_async = AsyncMock(return_value=names_in_memory)
        return memory

    async def test_empty_memory_returns_without_fetch(self) -> None:
        initializer = RefreshDatasets()
        memory = self._mock_memory(names_in_memory=[])

        with (
            patch.object(CentralMemory, "get_memory_instance", return_value=memory),
            patch(LOAD, new_callable=AsyncMock) as load,
        ):
            await initializer.initialize_async()

        load.assert_not_called()

    async def test_explicit_names_skip_unregistered_and_not_in_memory(self) -> None:
        initializer = RefreshDatasets()
        initializer.set_params_from_args(
            args={"days": 0, "dataset_names": ["in_both", "not_registered", "not_in_memory"]}
        )
        memory = self._mock_memory(names_in_memory=["in_both", "not_registered"])

        with (
            patch.object(CentralMemory, "get_memory_instance", return_value=memory),
            patch.object(
                SeedDatasetProvider,
                "get_all_dataset_names_async",
                new_callable=AsyncMock,
                return_value=["in_both", "not_in_memory"],
            ),
            patch(LOAD, new_callable=AsyncMock) as load,
        ):
            await initializer.initialize_async()

        # Only "in_both" is both in memory and registered.
        load.assert_awaited_once_with(names=["in_both"], reload=True, memory=memory)

    async def test_names_only_consider_registered_and_in_memory(self) -> None:
        # dataset_names selection ignores the tag filter entirely (tags are not a parameter).
        initializer = RefreshDatasets()
        initializer.set_params_from_args(args={"days": 0, "dataset_names": ["a"]})
        memory = self._mock_memory(names_in_memory=["a", "b"])

        with (
            patch.object(CentralMemory, "get_memory_instance", return_value=memory),
            patch.object(
                SeedDatasetProvider,
                "get_all_dataset_names_async",
                new_callable=AsyncMock,
                return_value=["a", "b"],
            ) as mock_names,
            patch(LOAD, new_callable=AsyncMock) as load,
        ):
            await initializer.initialize_async()

        # selection should never consult a tag filter
        for call in mock_names.call_args_list:
            assert call.kwargs.get("filters") is None
        load.assert_awaited_once_with(names=["a"], reload=True, memory=memory)


@pytest.mark.usefixtures("patch_central_database")
class TestRefreshDatasetsStaleness:
    """Staleness threshold behavior against a real SQLite memory."""

    async def _seed(self, memory: MemoryInterface, *, dataset_name: str, days_old: int) -> None:
        date_added = datetime.now(tz=UTC) - timedelta(days=days_old)
        seed = SeedPrompt(value=f"v-{dataset_name}", dataset_name=dataset_name, data_type="text", date_added=date_added)
        await memory.add_seeds_to_memory_async(seeds=[seed], added_by="seeding")

    async def test_days_zero_refreshes_recent_dataset(self, sqlite_instance: MemoryInterface) -> None:
        await self._seed(sqlite_instance, dataset_name="fresh", days_old=0)
        initializer = RefreshDatasets()
        assert (await initializer._is_stale_async(memory=sqlite_instance, dataset_name="fresh", days=0)) is True

    async def test_recent_dataset_not_stale(self, sqlite_instance: MemoryInterface) -> None:
        await self._seed(sqlite_instance, dataset_name="fresh", days_old=1)
        initializer = RefreshDatasets()
        assert (await initializer._is_stale_async(memory=sqlite_instance, dataset_name="fresh", days=30)) is False

    async def test_old_dataset_is_stale(self, sqlite_instance: MemoryInterface) -> None:
        await self._seed(sqlite_instance, dataset_name="old", days_old=40)
        initializer = RefreshDatasets()
        assert (await initializer._is_stale_async(memory=sqlite_instance, dataset_name="old", days=30)) is True

    async def test_cutoff_is_inclusive(self, sqlite_instance: MemoryInterface) -> None:
        fixed_now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)
        at_cutoff = fixed_now - timedelta(days=30)
        just_newer = at_cutoff + timedelta(microseconds=1)

        seed_at = SeedPrompt(value="at", dataset_name="at_cutoff", data_type="text", date_added=at_cutoff)
        seed_new = SeedPrompt(value="new", dataset_name="just_newer", data_type="text", date_added=just_newer)
        await sqlite_instance.add_seeds_to_memory_async(seeds=[seed_at, seed_new], added_by="seeding")

        initializer = RefreshDatasets()
        with patch("pyrit.setup.initializers.refresh_datasets.datetime") as mock_dt:
            mock_dt.now.return_value = fixed_now
            assert (
                await initializer._is_stale_async(memory=sqlite_instance, dataset_name="at_cutoff", days=30)
            ) is True
            assert (
                await initializer._is_stale_async(memory=sqlite_instance, dataset_name="just_newer", days=30)
            ) is False

    async def test_no_op_when_all_fresh(self, sqlite_instance: MemoryInterface) -> None:
        await self._seed(sqlite_instance, dataset_name="fresh", days_old=1)
        initializer = RefreshDatasets()
        initializer.set_params_from_args(args={"days": 30})

        with (
            patch.object(
                SeedDatasetProvider,
                "get_all_dataset_names_async",
                new_callable=AsyncMock,
                return_value=["fresh"],
            ),
            patch(LOAD, new_callable=AsyncMock) as load,
        ):
            await initializer.initialize_async()

        load.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
async def test_one_failed_dataset_keeps_its_copy_and_the_rest_refresh(
    sqlite_instance: MemoryInterface, caplog: pytest.LogCaptureFixture
) -> None:
    names = ["a", "b", "c"]
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedPrompt(value="old", dataset_name=name, data_type="text") for name in names], added_by="seeding"
    )
    providers = {}
    for name in names:
        provider = MagicMock(spec=SeedDatasetProvider, dataset_name=name)
        provider.fetch_dataset_async = AsyncMock(
            return_value=SeedDataset(
                dataset_name=name, seeds=[SeedPrompt(value="new", dataset_name=name, data_type="text")]
            )
        )
        providers[name] = provider
    providers["b"].fetch_dataset_async.side_effect = RuntimeError("network down")
    initializer = RefreshDatasets()
    initializer.set_params_from_args(args={"days": 0})

    with (
        patch.object(SeedDatasetProvider, "get_all_dataset_names_async", return_value=names),
        patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value=providers),
    ):
        await initializer.initialize_async()

    stored = {name: [s.value for s in await sqlite_instance.get_seeds_async(dataset_name=name)] for name in names}
    assert stored == {"a": ["new"], "b": ["old"], "c": ["new"]}
    assert "Skipping refresh for dataset 'b'" in caplog.text
