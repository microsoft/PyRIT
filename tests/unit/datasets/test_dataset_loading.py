# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Loading missing datasets into memory, and reloading stored ones."""

import asyncio
import uuid
from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import event, update
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from unit.async_utils import get_defined_tasks, settle_tasks_async, wait_for_completion_async, wait_for_event_async

from pyrit.datasets import (
    DatasetFetchError,
    SeedDatasetProvider,
    dataset_loading,
    find_missing_datasets_async,
    load_datasets_async,
)
from pyrit.memory import MemoryInterface, SeedEntry, SQLiteMemory
from pyrit.memory.dataset_mutation import DatasetVersionConflictError
from pyrit.memory.memory_interface import PreparedSeedBatch
from pyrit.models import SeedDataset, SeedObjective, SeedOrigin


def _dataset(name: str, count: int = 12) -> SeedDataset:
    return SeedDataset(
        dataset_name=name,
        seeds=[SeedObjective(value=f"{name}-{index}", dataset_name=name) for index in range(count)],
    )


def _provider(name: str, *, result: SeedDataset | None = None) -> MagicMock:
    provider = MagicMock(spec=SeedDatasetProvider)
    provider.dataset_name = name
    provider.fetch_dataset_async = AsyncMock(return_value=result or _dataset(name))
    return provider


@contextmanager
def _fail_after_seed_insert(error: Exception) -> Generator[None]:
    """Raise right after the database inserts seeds, before they are committed."""

    def fail(connection: Any, cursor: Any, statement: str, parameters: Any, context: Any, executemany: bool) -> None:
        if statement.startswith(f'INSERT INTO "{SeedEntry.__tablename__}"'):
            raise error

    event.listen(Engine, "after_cursor_execute", fail)
    try:
        yield
    finally:
        event.remove(Engine, "after_cursor_execute", fail)


@pytest.fixture
def memory() -> MagicMock:
    """Memory that stores datasets a, b and c."""
    instance = MagicMock(spec=MemoryInterface)
    instance.get_seed_dataset_names_async = AsyncMock(return_value=["a", "b", "c"])
    instance.add_seed_datasets_to_memory_async = AsyncMock()
    instance.prepare_seed_batch_async = AsyncMock(
        side_effect=lambda *, seeds, added_by: PreparedSeedBatch(_seeds=tuple(seeds))
    )
    return instance


@pytest.fixture(params=[False, True], ids=["registered", "configured"])
def configured(request: pytest.FixtureRequest) -> bool:
    """Whether the caller passes the provider or it's registered."""
    value = request.param
    assert isinstance(value, bool)
    return value


def _registered(*providers: MagicMock) -> Any:
    return patch.object(
        SeedDatasetProvider,
        "get_providers_by_name_async",
        return_value={provider.dataset_name: provider for provider in providers},
    )


@pytest.mark.parametrize("reload", [False, True])
async def test_load_checks_every_provider_before_any_fetch_async(
    *, memory: MagicMock, reload: bool, configured: bool
) -> None:
    provider = _provider("registered")
    with (
        _registered(provider),
        pytest.raises(ValueError, match=r"\['memory_only'\].*no provider"),
    ):
        await load_datasets_async(
            names=["registered", "memory_only"],
            providers={"registered": provider} if configured else None,
            reload=reload,
            memory=memory,
        )
    provider.fetch_dataset_async.assert_not_awaited()
    memory.add_seed_datasets_to_memory_async.assert_not_awaited()
    memory.replace_prepared_seed_batch_async.assert_not_awaited()


async def test_load_keeps_stored_datasets_without_reading_seeds_async(memory: MagicMock) -> None:
    memory.get_seeds_async.side_effect = AssertionError("Loading must not read seed contents")
    provider = _provider("a")
    with _registered() as lookup:
        await load_datasets_async(names=["a", "b"], providers={"a": provider}, memory=memory)
    lookup.assert_not_awaited()
    provider.fetch_dataset_async.assert_not_awaited()
    memory.add_seed_datasets_to_memory_async.assert_not_awaited()


async def test_find_missing_lists_what_load_would_fetch_without_fetching_async(memory: MagicMock) -> None:
    fresh, remote = _provider("fresh"), _provider("remote")
    with _registered(remote):
        missing = await find_missing_datasets_async(
            names=["fresh", "a", "remote", "fresh"], providers={"fresh": fresh}, memory=memory
        )
    assert missing == ["fresh", "remote"]
    fresh.fetch_dataset_async.assert_not_awaited()
    remote.fetch_dataset_async.assert_not_awaited()


async def test_find_missing_rejects_a_dataset_nothing_can_load_async(memory: MagicMock) -> None:
    with _registered(), pytest.raises(ValueError, match=r"\['absent'\] are missing and have no provider"):
        await find_missing_datasets_async(names=["a", "absent"], memory=memory)


async def test_no_names_need_no_memory_async() -> None:
    await load_datasets_async(names=[])
    assert await find_missing_datasets_async(names=[]) == []


@pytest.mark.parametrize(
    "failure",
    [ValueError("Expecting value: line 1 column 1 (char 0)"), ConnectionError("Max retries exceeded")],
    ids=["provider-value-error", "unreachable-source"],
)
async def test_provider_failure_names_the_dataset_and_stores_nothing_async(
    *, memory: MagicMock, failure: Exception
) -> None:
    provider = _provider("fresh")
    provider.fetch_dataset_async.side_effect = failure
    for _ in range(2):
        with pytest.raises(DatasetFetchError) as raised:
            await load_datasets_async(names=["fresh"], providers={"fresh": provider}, memory=memory)
    assert provider.fetch_dataset_async.await_count == 2
    assert raised.value.dataset_name == "fresh"
    assert raised.value.__cause__ is failure
    assert str(raised.value) == f"Couldn't fetch dataset 'fresh' from its provider: {type(failure).__name__}: {failure}"
    memory.add_seed_datasets_to_memory_async.assert_not_awaited()


@pytest.mark.usefixtures("patch_central_database")
async def test_load_stores_the_whole_dataset_once_async(*, sqlite_instance: SQLiteMemory, configured: bool) -> None:
    provider = _provider("fresh")
    providers = {"fresh": provider} if configured else None
    with _registered(provider) as lookup:
        await load_datasets_async(names=["fresh"], providers=providers)
        stored = await sqlite_instance.get_seeds_async(dataset_name="fresh")
        assert len(stored) == 12
        assert all(seed.added_by == "DatasetConfiguration" for seed in stored)
        await load_datasets_async(names=["fresh"], providers=providers)
        provider.fetch_dataset_async.assert_awaited_once_with()
        assert lookup.await_count == (0 if configured else 1)
        await sqlite_instance.remove_seeds_from_memory_async(dataset_name="fresh")
        await load_datasets_async(names=["fresh"], providers=providers)
    assert provider.fetch_dataset_async.await_count == 2
    assert len(await sqlite_instance.get_seeds_async(dataset_name="fresh")) == 12


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("reload, changed", [(False, False), (True, False), (True, True)])
async def test_writers_of_one_dataset_take_turns_and_recheck_storage_async(
    *, sqlite_instance: SQLiteMemory, dataset_writer_wait: asyncio.Event, reload: bool, changed: bool
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def hold_fetch(**kwargs: Any) -> SeedDataset:
        entered.set()
        await release.wait()
        return _dataset("shared", 3)

    holder = _provider("shared")
    holder.fetch_dataset_async.side_effect = hold_fetch
    waiter = _provider(
        "shared",
        result=SeedDataset(
            dataset_name="shared",
            seeds=[SeedObjective(value=f"waiter-{index}", dataset_name="shared") for index in range(2)],
        ),
    )

    async def load_async(provider: MagicMock) -> None:
        await load_datasets_async(names=["shared"], providers={"shared": provider}, reload=reload)

    holding: asyncio.Task[None] | None = None
    waiting: asyncio.Task[None] | None = None
    try:
        holding = asyncio.create_task(load_async(holder))
        await wait_for_event_async(event=entered, tasks=[holding])
        waiting = asyncio.create_task(load_async(waiter))
        await wait_for_event_async(event=dataset_writer_wait, tasks=[waiting])
        assert not holding.done()
        waiter.fetch_dataset_async.assert_not_awaited()
        if changed:
            await _change_async(sqlite_instance, name="shared", change="add")
        release.set()
        conflict = pytest.raises(DatasetVersionConflictError, match="'shared' changed")
        with conflict if changed else nullcontext():
            await wait_for_completion_async(future=holding)
        with conflict if reload else nullcontext():
            await wait_for_completion_async(future=waiting)
    finally:
        release.set()
        await settle_tasks_async(*get_defined_tasks(holding, waiting))

    stored = {seed.value for seed in await sqlite_instance.get_seeds_async(dataset_name="shared")}
    if reload:
        holder.fetch_dataset_async.assert_awaited_once_with(cache=False)
        waiter.fetch_dataset_async.assert_awaited_once_with(cache=False)
        assert stored == ({"Added"} if changed else {"shared-0", "shared-1", "shared-2"})
    else:
        holder.fetch_dataset_async.assert_awaited_once_with()
        waiter.fetch_dataset_async.assert_not_awaited()
        assert stored == {"shared-0", "shared-1", "shared-2"}
    assert not dataset_loading._dataset_writers


@pytest.mark.usefixtures("patch_central_database")
async def test_loads_naming_shared_datasets_in_opposite_orders_both_finish_async(
    *, sqlite_instance: SQLiteMemory
) -> None:
    writer_class = dataset_loading._DatasetWriter
    arrived: set[asyncio.Task[Any] | None] = set()
    both_arrived = asyncio.Event()

    class _MeetingLock(asyncio.Lock):
        # A load holds its first writer until the other load reaches its writers too.
        async def acquire(self) -> Any:
            task = asyncio.current_task()
            first = task not in arrived
            arrived.add(task)
            if len(arrived) == 2:
                both_arrived.set()
            acquired = await super().acquire()
            if first:
                await both_arrived.wait()
            return acquired

    providers = {name: _provider(name, result=_dataset(name, 2)) for name in ("first", "second")}
    tasks: list[asyncio.Task[None]] = []
    with patch.object(dataset_loading, "_DatasetWriter", new=lambda: writer_class(lock=_MeetingLock())):
        try:
            tasks = [
                asyncio.create_task(load_datasets_async(names=names, providers=providers))
                for names in (["first", "second"], ["second", "first"])
            ]
            for task in tasks:
                await wait_for_completion_async(future=task)
        finally:
            await settle_tasks_async(*tasks)

    for name in ("first", "second"):
        assert len(await sqlite_instance.get_seeds_async(dataset_name=name)) == 2
    assert not dataset_loading._dataset_writers


@pytest.mark.usefixtures("patch_central_database")
async def test_insert_failure_rolls_back_the_whole_dataset_async(sqlite_instance: SQLiteMemory) -> None:
    with (
        _fail_after_seed_insert(RuntimeError("injected insert failure")),
        pytest.raises(RuntimeError, match="injected insert failure"),
    ):
        await load_datasets_async(names=["fresh"], providers={"fresh": _provider("fresh", result=_dataset("fresh", 2))})
    assert await sqlite_instance.get_seeds_async(dataset_name="fresh") == []


@pytest.mark.parametrize(
    "name, seeds",
    [
        ("wrong", [SeedObjective(value="x", dataset_name="wrong")]),
        ("fresh", []),
        ("fresh", [SeedObjective(value="x", dataset_name="wrong")]),
    ],
)
async def test_invalid_provider_result_is_never_stored_async(
    *, memory: MagicMock, name: str, seeds: list[SeedObjective], configured: bool
) -> None:
    result = _dataset(name)
    result.seeds = seeds
    provider = _provider("fresh", result=result)
    with _registered(provider), pytest.raises(ValueError, match="non-empty seeds"):
        await load_datasets_async(names=["fresh"], providers={"fresh": provider} if configured else None, memory=memory)
    memory.add_seed_datasets_to_memory_async.assert_not_awaited()


@pytest.mark.parametrize("reload", [False, True])
async def test_passed_provider_wins_over_a_registered_one_async(*, memory: MagicMock, reload: bool) -> None:
    configured_provider, other = _provider("fresh"), _provider("remote")
    with _registered(other) as lookup:
        await load_datasets_async(
            names=["fresh", "remote"], providers={"fresh": configured_provider}, reload=reload, memory=memory
        )
    lookup.assert_awaited_once_with(dataset_names=["remote"])
    configured_provider.fetch_dataset_async.assert_awaited_once()
    other.fetch_dataset_async.assert_awaited_once()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("stored", [False, True])
async def test_reload_replaces_the_whole_dataset_async(
    *, sqlite_instance: SQLiteMemory, configured: bool, stored: bool
) -> None:
    if stored:
        await sqlite_instance.add_seeds_to_memory_async(
            seeds=[SeedObjective(value="Manual edit", dataset_name="fresh", origin=SeedOrigin.USER)], added_by="user"
        )
    await sqlite_instance.add_seeds_to_memory_async(seeds=_dataset("other", 1).seeds, added_by="test")
    provider = _provider("fresh", result=_dataset("fresh", 3))
    with _registered(provider):
        for count in (3, 2):
            provider.fetch_dataset_async.return_value = _dataset("fresh", count)
            await load_datasets_async(
                names=["fresh"], providers={"fresh": provider} if configured else None, reload=True
            )
            seeds = await sqlite_instance.get_seeds_async(dataset_name="fresh")
            assert {seed.value for seed in seeds} == {f"fresh-{index}" for index in range(count)}
            provider.fetch_dataset_async.assert_awaited_with(cache=False)
    assert provider.fetch_dataset_async.await_count == 2
    assert len(await sqlite_instance.get_seeds_async(dataset_name="other")) == 1


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("failure", ["fetch", "cancel", "empty", "dataset-name", "seed-name", "prepare", "insert"])
async def test_failed_reload_keeps_the_stored_copy_async(*, sqlite_instance: SQLiteMemory, failure: str) -> None:
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedObjective(value="Keep this edit", dataset_name="fresh", origin=SeedOrigin.USER)], added_by="user"
    )
    before = await sqlite_instance.get_seeds_async(dataset_name="fresh")
    result = _dataset("wrong" if failure == "dataset-name" else "fresh", 2)
    if failure == "empty":
        result.seeds = []
    elif failure == "seed-name":
        result.seeds[0].dataset_name = "wrong"
    provider = _provider("fresh", result=result)
    if failure == "fetch":
        provider.fetch_dataset_async.side_effect = RuntimeError("Fetch failed")
    elif failure == "cancel":
        provider.fetch_dataset_async.side_effect = asyncio.CancelledError("Fetch cancelled")

    preparation = sqlite_instance._prepare_seed_for_storage_async
    with (
        patch.object(
            sqlite_instance,
            "_prepare_seed_for_storage_async",
            side_effect=RuntimeError("Preparation failed") if failure == "prepare" else preparation,
        ),
        _fail_after_seed_insert(SQLAlchemyError("Insert failed")) if failure == "insert" else nullcontext(),
        pytest.raises(
            (RuntimeError, asyncio.CancelledError, ValueError, SQLAlchemyError),
            match="failed|cancelled|must return",
        ),
    ):
        await load_datasets_async(names=["fresh"], providers={"fresh": provider}, reload=True)
    after = await sqlite_instance.get_seeds_async(dataset_name="fresh")
    assert [seed.model_dump(mode="json") for seed in after] == [seed.model_dump(mode="json") for seed in before]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("failure", ["fetch", "invalid", "missing-parent", "prepare"])
async def test_reload_checks_every_dataset_before_storing_any_async(
    *, sqlite_instance: SQLiteMemory, failure: str
) -> None:
    for name in ("first", "last"):
        await sqlite_instance.add_seeds_to_memory_async(
            seeds=[SeedObjective(value="Original", dataset_name=name)], added_by="test"
        )
    providers = {
        "first": _provider("first", result=_dataset("first", 1)),
        "last": _provider("last", result=_dataset("wrong" if failure == "invalid" else "last", 1)),
    }
    if failure == "fetch":
        providers["last"].fetch_dataset_async.side_effect = RuntimeError("Last fetch failed")
    elif failure == "missing-parent":
        providers["last"].fetch_dataset_async.return_value.seeds[0].parent_objective_id = uuid.uuid4()
    prepare = sqlite_instance.prepare_seed_batch_async

    async def prepare_async(*, seeds: list[SeedObjective], added_by: str) -> PreparedSeedBatch:
        if failure == "prepare" and seeds[0].dataset_name == "last":
            raise RuntimeError("Last preparation failed")
        return await prepare(seeds=seeds, added_by=added_by)

    with (
        patch.object(sqlite_instance, "prepare_seed_batch_async", side_effect=prepare_async),
        pytest.raises((RuntimeError, ValueError), match="Last .* failed|must return|parent"),
    ):
        await load_datasets_async(names=["first", "last"], providers=providers, reload=True)
    for name in ("first", "last"):
        assert [seed.value for seed in await sqlite_instance.get_seeds_async(dataset_name=name)] == ["Original"]


async def _change_async(memory: SQLiteMemory, *, name: str, change: str) -> None:
    if change == "edit":
        async with await memory.get_session_async() as session, session.begin():
            await session.execute(
                update(SeedEntry)
                .where(SeedEntry.dataset_name == name, SeedEntry.value == "First")
                .values(value="Edited")
            )
    elif change == "delete":
        await memory.remove_seeds_from_memory_async(dataset_name=name, value="First")
    else:
        await memory.add_seeds_to_memory_async(seeds=[SeedObjective(value="Added", dataset_name=name)], added_by="user")


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("moment", ["fetch", "replace"])
@pytest.mark.parametrize(
    "change, kept",
    [
        ("edit", ["Edited", "Second"]),
        ("add", ["Added", "First", "Second"]),
        ("delete", ["Second"]),
        ("appear", ["Added"]),
    ],
)
async def test_reload_keeps_a_dataset_changed_meanwhile_async(
    *, sqlite_instance: SQLiteMemory, change: str, kept: list[str], moment: str
) -> None:
    if change != "appear":
        await sqlite_instance.add_seeds_to_memory_async(
            seeds=[SeedObjective(value=value, dataset_name="fresh") for value in ("First", "Second")], added_by="test"
        )
    provider = _provider("fresh")
    replace = sqlite_instance.replace_prepared_seed_batch_async

    async def fetch_async(**kwargs: Any) -> SeedDataset:
        if moment == "fetch":
            await _change_async(sqlite_instance, name="fresh", change=change)
        return _dataset("fresh")

    async def replace_async(**kwargs: Any) -> int:
        if moment == "replace":
            await _change_async(sqlite_instance, name="fresh", change=change)
        return await replace(**kwargs)

    provider.fetch_dataset_async.side_effect = fetch_async
    with (
        patch.object(sqlite_instance, "replace_prepared_seed_batch_async", side_effect=replace_async),
        pytest.raises(DatasetVersionConflictError, match="'fresh' changed while it was reloading.*Reload it again"),
    ):
        await load_datasets_async(names=["fresh"], providers={"fresh": provider}, reload=True)
    stored = await sqlite_instance.get_seeds_async(dataset_name="fresh")
    assert sorted(seed.value for seed in stored) == kept


@pytest.mark.usefixtures("patch_central_database")
async def test_reload_replaces_no_dataset_when_a_later_one_changed_meanwhile_async(
    sqlite_instance: SQLiteMemory,
) -> None:
    for name in ("first", "last"):
        await sqlite_instance.add_seeds_to_memory_async(
            seeds=[SeedObjective(value="First", dataset_name=name)], added_by="test"
        )
    last = _provider("last")

    async def fetch_async(**kwargs: Any) -> SeedDataset:
        await _change_async(sqlite_instance, name="last", change="edit")
        return _dataset("last")

    last.fetch_dataset_async.side_effect = fetch_async
    with pytest.raises(DatasetVersionConflictError, match="'last' changed"):
        await load_datasets_async(
            names=["first", "last"], providers={"first": _provider("first"), "last": last}, reload=True
        )
    for name, value in (("first", "First"), ("last", "Edited")):
        assert [seed.value for seed in await sqlite_instance.get_seeds_async(dataset_name=name)] == [value]


@pytest.mark.usefixtures("patch_central_database")
async def test_reload_accepts_seeds_that_keep_their_stored_ids_async(sqlite_instance: SQLiteMemory) -> None:
    seed_id = uuid.uuid4()
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedObjective(id=seed_id, value="Old", dataset_name="fresh")], added_by="test"
    )
    result = SeedDataset(dataset_name="fresh", seeds=[SeedObjective(id=seed_id, value="New", dataset_name="fresh")])
    await load_datasets_async(names=["fresh"], providers={"fresh": _provider("fresh", result=result)}, reload=True)
    stored = await sqlite_instance.get_seeds_async(dataset_name="fresh")
    assert [(seed.id, seed.value) for seed in stored] == [(seed_id, "New")]
