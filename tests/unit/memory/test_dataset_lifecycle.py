# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Independent file-backed connections exercise restart durability and real writer contention."""

import asyncio
import hashlib
import os
import signal
import sys
from collections.abc import AsyncIterator
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, assert_type
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event, insert, select, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.util.concurrency import await_only

from pyrit.backend.models.datasets import DatasetUploadManifest
from pyrit.backend.services.dataset_upload_service import _validated_seeds
from pyrit.common import Singleton
from pyrit.memory import AzureBlobStorageIO, CentralMemory, PromptMemoryEntry, SeedEntry, SQLiteMemory
from pyrit.memory.dataset_lifecycle import (
    DatasetCleanupResult,
    DatasetNameConflictError,
    _media_keys,
    entry_references_dataset_assets,
    media_key,
)
from pyrit.memory.dataset_mutation import (
    DatasetMutationResult,
    DatasetSeedMutationResult,
    DatasetVersionConflictError,
    dataset_version,
    editable_seed,
)
from pyrit.memory.dataset_upload_lease import _try_file_lease
from pyrit.memory.memory_models import DatasetLifecycleEntry, ScenarioPlanSeedGroupEntry
from pyrit.models import (
    AttackSeedGroup,
    MessagePiece,
    ScenarioRunState,
    SeedObjective,
    SeedPrompt,
    SeedRecord,
    SeedUnion,
)
from pyrit.setup import SQLITE, initialize_pyrit_async
from pyrit.setup.pyrit_initializer import PyRITInitializer
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.mocks import get_mock_target_identifier, make_scenario_result, run_memory_session_async

if TYPE_CHECKING:
    from sqlalchemy.sql.dml import Insert, Update


async def test_media_keys_deduplicates_path_aliases_async(sqlite_instance: SQLiteMemory, tmp_path: Path) -> None:
    asset = str(tmp_path / "image.png")
    alias = str(tmp_path / "subdirectory" / ".." / "image.png")

    keys = await run_memory_session_async(
        memory=sqlite_instance, operation=lambda session: _media_keys(session, values=[asset, alias])
    )

    assert keys == {media_key(asset)}


@pytest.mark.parametrize(
    ("url", "name"),
    [
        (
            "https://account.blob.core.windows.net/container/figures/r%C3%A9sum%C3%A9%201%23.png?sv=signed",
            "figures/résumé 1#.png",
        ),
        (
            "https://account.blob.core.windows.net/container/figures/literal%2520plus%2B.png",
            "figures/literal%20plus+.png",
        ),
        ("https://account.blob.core.windows.net/container/figures\\image.png", "figures/image.png"),
    ],
)
def test_media_key_without_storage_matches_blob_storage_identity(url: str, name: str) -> None:
    storage = AzureBlobStorageIO(container_url="https://account.blob.core.windows.net/container")
    assert media_key(url) == media_key(name, storage=storage)


async def _open_memory_async(path: Path) -> SQLiteMemory:
    def create() -> SQLiteMemory:
        memory = SQLiteMemory.__new__(SQLiteMemory)
        with patch.object(memory, "cleanup"):
            memory.__init__(db_path=path, skip_schema_migration=True)
        memory.results_path = str(path.parent)
        return memory

    return await asyncio.to_thread(create)


@pytest.fixture
async def memories(migrated_db_path: Path) -> AsyncIterator[tuple[SQLiteMemory, SQLiteMemory]]:
    first = await _open_memory_async(migrated_db_path)
    second = await _open_memory_async(migrated_db_path)
    try:
        yield first, second
    finally:
        await first.dispose_engine_async()
        await second.dispose_engine_async()


async def _create_media_dataset_async(memory: SQLiteMemory) -> Path:
    path = Path(memory.results_path) / "media.bin"
    upload_id = await memory.reserve_dataset_upload_async(dataset_name="owned", paths=[str(path)])
    seed = SeedPrompt(
        value=str(path),
        data_type="binary_path",
        dataset_name="owned",
        added_by="test",
        value_sha256=hashlib.sha256(b"bytes").hexdigest(),
    )

    async def write_async() -> None:
        await memory.results_storage_io.write_file_async(path, b"bytes")

    await memory.commit_dataset_upload_async(upload_id=upload_id, seeds=[seed], write_media=write_async)
    return path


async def _mutate_async(
    memory: SQLiteMemory, *, version: str, raw: list[dict[str, Any]], deletes: list[UUID] | None = None
) -> DatasetMutationResult:
    operation_id = await memory.reserve_dataset_mutation_async(dataset_name="owned", paths=[])
    manifest = DatasetUploadManifest(
        name="owned",
        mode="update",
        expected_version=version,
        seeds=raw,
        delete_seed_ids=[str(value) for value in deletes or []],
    )

    def prepare(records: dict[UUID, SeedRecord]) -> list[SeedUnion]:
        return _validated_seeds(manifest=manifest, files={}, added_by="mutation", records=records)

    async def write_async(seeds: list[SeedUnion]) -> None:
        for seed in seeds:
            seed.value_sha256 = hashlib.sha256(seed.value.encode("utf-8")).hexdigest()

    try:
        result = await memory.commit_dataset_mutation_async(
            upload_id=operation_id,
            expected_version=version,
            delete_ids=deletes or [],
            prepare_seeds=prepare,
            write_media=write_async,
            max_records=10000,
            max_bytes=10000000,
        )
    except BaseException:
        await memory.cleanup_dataset_media_async(operation_id=operation_id, abandon_upload=True)
        raise
    finally:
        await memory.release_dataset_upload_async(operation_id)
    await memory.cleanup_dataset_media_async(operation_id=operation_id)
    return result


async def test_independent_file_connections_serialize_mutations_and_reject_stale_state(
    memories: tuple[SQLiteMemory, SQLiteMemory],
) -> None:
    first, second = memories
    await first.add_seeds_to_memory_async(
        seeds=[SeedPrompt(value="old", data_type="text", dataset_name="owned")], added_by="sdk"
    )
    snapshot = await first.get_dataset_editing_snapshot_async("owned")
    results = await asyncio.gather(
        *(
            _mutate_async(memory, version=snapshot.version, raw=[{"data_type": "text", "value": "new"}])
            for memory in memories
        ),
        return_exceptions=True,
    )
    assert sum(isinstance(result, dict) for result in results) == 1
    assert sum(isinstance(result, (DatasetNameConflictError, DatasetVersionConflictError)) for result in results) == 1
    current = await second.get_dataset_editing_snapshot_async("owned")
    assert len(current.records) == 2
    with pytest.raises(DatasetVersionConflictError):
        await _mutate_async(first, version=snapshot.version, raw=[{"data_type": "text", "value": "retry"}])
    assert len((await second.get_dataset_editing_snapshot_async("owned")).records) == 2


async def test_editing_snapshot_waits_for_sdk_write_and_matches_its_committed_rows(
    memories: tuple[SQLiteMemory, SQLiteMemory],
) -> None:
    first, second = memories
    await first.add_seeds_to_memory_async(
        seeds=[SeedPrompt(value="old", data_type="text", dataset_name="owned")], added_by="sdk"
    )
    original = await second.get_dataset_editing_snapshot_async("owned")
    identifier = original.records[0].id
    async with await first.get_session_async() as session:
        await session.execute(
            update(SeedEntry).where(SeedEntry.id == identifier).values(value="new", description="metadata")
        )
        waiting = asyncio.create_task(second.get_dataset_editing_snapshot_async("owned"))
        await session.commit()
    snapshot = await asyncio.wait_for(waiting, TEST_WATCHDOG_SECONDS)
    assert snapshot.records[0].value == "new" and snapshot.records[0].description == "metadata"
    assert snapshot.version != original.version
    assert snapshot.version == (await first.get_dataset_editing_snapshot_async("owned")).version
    with pytest.raises(DatasetVersionConflictError):
        await _mutate_async(second, version=original.version, raw=[{"data_type": "text", "value": "stale"}])


async def test_mutation_adds_seeds_after_the_stored_ones_and_keeps_an_edited_seeds_place(
    memories: tuple[SQLiteMemory, SQLiteMemory],
) -> None:
    memory, _ = memories
    group_id = uuid4()
    # Each ID sorts before the last one, so sorting by ID would reverse the turn.
    pieces = [
        SeedPrompt(id=UUID(int=9 - index), value=value, dataset_name="owned", prompt_group_id=group_id, sequence=0)
        for index, value in enumerate(["first", "second"])
    ]
    await memory.add_seeds_to_memory_async(seeds=pieces, added_by="sdk")
    snapshot = await memory.get_dataset_editing_snapshot_async("owned")
    added = [
        {"data_type": "text", "value": value, "prompt_group_id": str(group_id), "sequence": 0}
        for value in ("third", "fourth", "fifth", "sixth")
    ]
    edited = {"id": str(pieces[0].id), "data_type": "text", "value": "edited first", "sequence": 0}

    await _mutate_async(memory, version=snapshot.version, raw=[*added, edited])

    stored = await memory.get_seed_group_members_async(dataset_name="owned", group_id=group_id)
    assert [seed.value for seed in stored] == ["edited first", "second", "third", "fourth", "fifth", "sixth"]


async def test_concurrent_additions_to_a_seed_group_do_not_mix_their_pieces_async(
    memories: tuple[SQLiteMemory, SQLiteMemory],
) -> None:
    waiting_writer, saving_writer = memories
    group_id = uuid4()

    def pieces(*seeds: tuple[int, str]) -> list[SeedPrompt]:
        return [
            SeedPrompt(id=UUID(int=number), value=value, dataset_name="owned", prompt_group_id=group_id, sequence=0)
            for number, value in seeds
        ]

    is_waiting = asyncio.Event()
    additions: list[asyncio.Task[None]] = []

    @event.listens_for(waiting_writer._get_async_engine().sync_engine, "before_cursor_execute", named=True)
    def note_wait(*, statement: str, **_: Any) -> None:
        if additions and statement == "BEGIN IMMEDIATE":
            is_waiting.set()

    @event.listens_for(saving_writer._get_async_engine().sync_engine, "after_cursor_execute", named=True)
    def add_before_commit(*, statement: str, **_: Any) -> None:
        # The other writer now has to wait for this transaction to end before it can store anything.
        if not additions and statement.startswith('INSERT INTO "SeedPromptEntries"'):
            seeds = pieces((1, "later text"), (3, "later image"))
            additions.append(asyncio.create_task(waiting_writer.add_seeds_to_memory_async(seeds=seeds, added_by="b")))
            await_only(is_waiting.wait())

    # The IDs of the two additions alternate, so equal positions would mix their pieces.
    async with asyncio.timeout(TEST_WATCHDOG_SECONDS):
        await saving_writer.add_seeds_to_memory_async(seeds=pieces((2, "text"), (4, "image")), added_by="a")
        await asyncio.gather(*additions)

    stored = await saving_writer.get_seed_group_members_async(dataset_name="owned", group_id=group_id)
    assert [seed.value for seed in stored] == ["text", "image", "later text", "later image"]


async def test_mutation_and_exact_dataset_delete_race_cannot_resurrect_population(
    memories: tuple[SQLiteMemory, SQLiteMemory],
) -> None:
    first, second = memories
    await first.add_seeds_to_memory_async(
        seeds=[SeedPrompt(value="old", data_type="text", dataset_name="owned")], added_by="sdk"
    )
    snapshot = await first.get_dataset_editing_snapshot_async("owned")
    results = await asyncio.gather(
        _mutate_async(first, version=snapshot.version, raw=[{"data_type": "text", "value": "new"}]),
        second.delete_dataset_async(dataset_name="owned"),
        return_exceptions=True,
    )
    assert isinstance(results[1], UUID)
    assert isinstance(results[0], (dict, LookupError))
    await second.cleanup_dataset_media_async(operation_id=results[1])
    with pytest.raises(LookupError):
        await first.get_dataset_editing_snapshot_async("owned")


async def test_mutation_restart_recovers_only_new_staging_and_preserves_old_owned_assets(
    migrated_db_path: Path, tmp_path: Path
) -> None:
    memory = await _open_memory_async(migrated_db_path)
    try:
        original = await _create_media_dataset_async(memory)
        staged = tmp_path / "new.bin"
        operation_id = await memory.reserve_dataset_mutation_async(dataset_name="owned", paths=[str(staged)])
        await memory.results_storage_io.write_file_async(staged, b"partial")
        # A second runtime may recover abandoned operations but must skip a native live owner.
        other = await _open_memory_async(migrated_db_path)
        try:
            await other.recover_dataset_cleanup_async()
            assert original.exists() and staged.exists()
        finally:
            await other.dispose_engine_async()
    finally:
        await memory.dispose_engine_async()
    recovered = await _open_memory_async(migrated_db_path)
    try:
        await recovered.recover_dataset_cleanup_async()
        assert original.exists() and not staged.exists()
        snapshot = await recovered.get_dataset_editing_snapshot_async("owned")
        assert len(snapshot.records) == 1 and snapshot.records[0].value == str(original)
        status = await recovered.cleanup_dataset_media_async(operation_id=operation_id)
        assert_type(status, DatasetCleanupResult)
        assert_type(status["error"], str | None)
        assert status.keys() == DatasetCleanupResult.__required_keys__
        assert status["status"] == "completed"
        assert status["error"] is None
    finally:
        await recovered.dispose_engine_async()


async def test_complete_state_token_accepts_equivalent_aba_but_not_membership(
    memories: tuple[SQLiteMemory, SQLiteMemory],
) -> None:
    first, second = memories
    await first.add_seeds_to_memory_async(
        seeds=[SeedPrompt(value="old", data_type="text", dataset_name="owned")], added_by="sdk"
    )
    original = await first.get_dataset_editing_snapshot_async("owned")
    identifier = original.records[0].id
    async with await second.get_session_async() as session:
        await session.execute(update(SeedEntry).where(SeedEntry.id == identifier).values(description="temporary"))
        await session.commit()
        await session.execute(update(SeedEntry).where(SeedEntry.id == identifier).values(description=None))
        await session.commit()
    assert (await first.get_dataset_editing_snapshot_async("owned")).version == original.version
    response = await _mutate_async(
        first, version=original.version, raw=[editable_seed(record=original.records[0], version=original.version)]
    )
    assert response["updated"] == 1 and response["version"] == original.version
    async with await second.get_session_async() as session:
        await session.execute(update(SeedEntry).where(SeedEntry.id == identifier).values(prompt_group_id=uuid4()))
        await session.commit()
    with pytest.raises(DatasetVersionConflictError):
        await _mutate_async(first, version=original.version, raw=[{"data_type": "text", "value": "new"}])


async def test_a_dataset_with_nan_in_its_metadata_has_a_version(sqlite_instance: SQLiteMemory) -> None:
    metadata = {"score": float("nan"), "limit": float("inf")}
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedPrompt(value="old", data_type="text", dataset_name="owned", metadata=metadata)], added_by="sdk"
    )

    snapshot = await sqlite_instance.get_dataset_editing_snapshot_async("owned")

    assert snapshot.version == await sqlite_instance._run_database_operation_async(
        sqlite_instance._get_dataset_version, dataset_name="owned"
    )


def test_content_token_and_retention_handle_ignore_signed_display_url_parameters() -> None:
    entry = SeedEntry(
        entry=SeedPrompt(
            value="https://account.blob.core.windows.net/container/item.bin?sig=old",
            data_type="binary_path",
            dataset_name="owned",
            added_by="sdk",
            value_sha256="stored-bytes-hash",
        )
    )
    version = dataset_version(entries=[entry], storage=None)
    projected = editable_seed(record=entry.get_seed_record(), version=version)
    entry.value = "https://account.blob.core.windows.net/container/item.bin?sig=new&se=later"
    assert dataset_version(entries=[entry], storage=None) == version
    assert editable_seed(record=entry.get_seed_record(), version=version) == projected


async def test_restart_completes_committed_mutation_cleanup_without_removing_new_live_media(
    migrated_db_path: Path, tmp_path: Path
) -> None:
    memory = await _open_memory_async(migrated_db_path)
    try:
        old_path = await _create_media_dataset_async(memory)
        original = await memory.get_dataset_editing_snapshot_async("owned")
        new_path = tmp_path / "new-live.bin"
        operation_id = await memory.reserve_dataset_mutation_async(dataset_name="owned", paths=[str(new_path)])
        seed = SeedPrompt(
            value=str(new_path),
            data_type="binary_path",
            dataset_name="owned",
            added_by="mutation",
            value_sha256=hashlib.sha256(b"new").hexdigest(),
        )

        async def write_async(seeds: list[SeedUnion]) -> None:
            await memory.results_storage_io.write_file_async(new_path, b"new")

        result = await memory.commit_dataset_mutation_async(
            upload_id=operation_id,
            expected_version=original.version,
            delete_ids=[original.records[0].id],
            prepare_seeds=lambda records: [seed],
            write_media=write_async,
            max_records=10000,
            max_bytes=10000000,
        )
        await memory.release_dataset_upload_async(operation_id)
        with patch.object(memory.results_storage_io, "delete_file_async", side_effect=OSError("offline")):
            status = await memory.cleanup_dataset_media_async(operation_id=operation_id)
        assert status.keys() == DatasetCleanupResult.__required_keys__
        assert status["status"] == "pending" and status["error"] is not None
        assert_type(result, DatasetMutationResult)
        assert_type(result["version"], str | None)
        assert result.keys() == DatasetMutationResult.__required_keys__
        assert result["seeds"][0].keys() == DatasetSeedMutationResult.__required_keys__
        assert result["seeds"] == [{"index": 0, "id": seed.id, "group_id": seed.id, "operation": "added"}]
        assert result["added"] == result["deleted"] == 1
        assert old_path.exists() and new_path.exists()
    finally:
        await memory.dispose_engine_async()
    recovered = await _open_memory_async(migrated_db_path)
    try:
        await recovered.recover_dataset_cleanup_async()
        assert not old_path.exists() and new_path.read_bytes() == b"new"
        snapshot = await recovered.get_dataset_editing_snapshot_async("owned")
        assert len(snapshot.records) == 1 and snapshot.records[0].id == seed.id
        assert snapshot.version == result["version"]
    finally:
        await recovered.dispose_engine_async()


async def test_independent_connections_cannot_reserve_the_same_dataset(
    memories: tuple[SQLiteMemory, SQLiteMemory],
) -> None:
    results = await asyncio.gather(
        *(memory.reserve_dataset_upload_async(dataset_name="same", paths=[]) for memory in memories),
        return_exceptions=True,
    )
    assert sum(isinstance(result, UUID) for result in results) == 1
    assert sum(isinstance(result, DatasetNameConflictError) for result in results) == 1
    # SDK writes participate in reservations too, not only API imports.
    async with await memories[1].get_session_async() as session:
        session.add(SeedEntry(entry=SeedPrompt(value="sdk", dataset_name="same", added_by="sdk")))
        with pytest.raises(DatasetNameConflictError, match="reserved"):
            await session.commit()


async def test_seeds_cannot_be_saved_under_a_dataset_name_an_upload_reserved(
    memories: tuple[SQLiteMemory, SQLiteMemory],
) -> None:
    first, second = memories
    await second.reserve_dataset_upload_async(dataset_name="reserved", paths=[])
    async with await first.get_session_async() as session:
        engine = session.bind.sync_engine
    statements: list[str] = []

    def record(_connection: Any, _cursor: Any, statement: str, *_args: Any) -> None:
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        with pytest.raises(DatasetNameConflictError, match="reserved"):
            await first.add_seeds_to_memory_async(
                seeds=[SeedPrompt(value="late", dataset_name="reserved")], added_by="test"
            )
    finally:
        event.remove(engine, "before_cursor_execute", record)

    # Without the write lock, an upload could reserve the name after the check and before the insert.
    assert "BEGIN IMMEDIATE" in statements
    assert await first.get_seeds_async(dataset_name="reserved") == []


async def test_bulk_reference_validation_preserves_unflushed_orm_changes(
    memories: tuple[SQLiteMemory, SQLiteMemory],
) -> None:
    memory = memories[0]
    first = SeedPrompt(value="original", dataset_name="first", added_by="test")
    second = SeedPrompt(value="other", dataset_name="second", added_by="test")
    async with await memory.get_session_async() as session:
        session.add_all([SeedEntry(entry=first), SeedEntry(entry=second)])
        await session.commit()
        entry = await session.get(SeedEntry, first.id)
        assert entry is not None
        entry.value = "pending"
        with session.no_autoflush:
            await session.execute(update(SeedEntry.__table__).where(SeedEntry.id == second.id).values(value="bulk"))
        assert entry.value == "pending"
        await session.commit()
    async with await memory.get_session_async() as session:
        assert dict((await session.execute(select(SeedEntry.dataset_name, SeedEntry.value))).all()) == {
            "first": "pending",
            "second": "bulk",
        }


@pytest.mark.parametrize("reserved_target", [False, True])
@pytest.mark.parametrize("operation", ["insert", "update", "upsert"])
async def test_bulk_seed_write_checks_only_affected_reserved_population(
    memories: tuple[SQLiteMemory, SQLiteMemory], reserved_target: bool, operation: str
) -> None:
    first, second = memories
    reserved = SeedPrompt(value="reserved original", dataset_name="reserved", added_by="test")
    unrelated = SeedPrompt(value="unrelated original", dataset_name="unrelated", added_by="test")
    async with await first.get_session_async() as session:
        session.add_all([SeedEntry(entry=reserved), SeedEntry(entry=unrelated)])
        await session.commit()
    await second.reserve_dataset_mutation_async(dataset_name="reserved", paths=[])
    target = reserved if reserved_target else unrelated
    addition = SeedEntry(entry=SeedPrompt(value="bulk replacement", dataset_name=target.dataset_name, added_by="test"))
    async with await first.get_session_async() as session:
        statement: Insert | Update = (
            update(SeedEntry.__table__).where(SeedEntry.id == target.id).values(value="bulk replacement")
        )
        if operation == "insert":
            statement = insert(SeedEntry.__table__).values(
                **{column.name: getattr(addition, column.name) for column in SeedEntry.__table__.columns}
            )
        elif operation == "upsert":
            existing = await session.get(SeedEntry, target.id)
            statement = (
                sqlite_insert(SeedEntry.__table__)
                .values(**{column.name: getattr(existing, column.name) for column in SeedEntry.__table__.columns})
                .on_conflict_do_update(index_elements=["id"], set_={"value": "bulk replacement"})
            )
        if reserved_target:
            with pytest.raises(DatasetNameConflictError, match="reserved"):
                await session.execute(statement)
        else:
            await session.execute(statement)
        await session.commit()
    async with await second.get_session_async() as session:
        stored = {entry.id: entry.value for entry in (await session.scalars(select(SeedEntry))).all()}
    assert stored[reserved.id] == "reserved original"
    assert stored[unrelated.id] == (
        "unrelated original" if reserved_target or operation == "insert" else "bulk replacement"
    )
    if operation == "insert":
        assert (addition.id in stored) == (not reserved_target)


@pytest.mark.parametrize("operation", ["insert", "update"])
async def test_bulk_message_write_ignores_unrelated_seed_reservation(
    memories: tuple[SQLiteMemory, SQLiteMemory], operation: str
) -> None:
    first, second = memories
    await first.add_seeds_to_memory_async(
        seeds=[SeedPrompt(value="existing", dataset_name="reserved")], added_by="test"
    )
    await second.reserve_dataset_mutation_async(dataset_name="reserved", paths=[])
    entry = PromptMemoryEntry(entry=MessagePiece(role="user", original_value="hello", conversation_id="c"))
    entry_id = entry.id
    async with await first.get_session_async() as session:
        statement: Insert | Update
        if operation == "update":
            session.add(entry)
            await session.commit()
            statement = (
                update(PromptMemoryEntry.__table__).where(PromptMemoryEntry.id == entry_id).values(original_value="new")
            )
        else:
            statement = insert(PromptMemoryEntry.__table__).values(
                **{column.name: getattr(entry, column.name) for column in PromptMemoryEntry.__table__.columns}
            )
        await session.execute(statement)
        await session.commit()
    async with await second.get_session_async() as session:
        value = await session.scalar(select(PromptMemoryEntry.original_value).where(PromptMemoryEntry.id == entry_id))
        assert value == ("new" if operation == "update" else "hello")


async def test_deletion_waits_for_reference_writer_then_retains_shared_asset(
    memories: tuple[SQLiteMemory, SQLiteMemory],
) -> None:
    first, second = memories
    path = await _create_media_dataset_async(first)
    attached, release, deletion_started = asyncio.Event(), asyncio.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()
    async with await second.get_session_async() as session:
        engine = session.bind.sync_engine

    def trace(*args: Any) -> None:
        if args[2] == "BEGIN IMMEDIATE":
            loop.call_soon_threadsafe(deletion_started.set)

    async def attach_async() -> None:
        async with await first.get_session_async() as session:
            session.add(
                SeedEntry(
                    entry=SeedPrompt(
                        value=str(path.parent / "unused" / ".." / path.name),
                        data_type="binary_path",
                        dataset_name="shared",
                        added_by="test",
                    )
                )
            )
            await session.flush()
            attached.set()
            await release.wait()
            await session.commit()

    writer = asyncio.create_task(attach_async())
    deletion = None
    event.listen(engine, "before_cursor_execute", trace)
    try:
        await asyncio.wait_for(attached.wait(), TEST_WATCHDOG_SECONDS)
        deletion = asyncio.create_task(second.delete_dataset_async(dataset_name="owned"))
        await asyncio.wait_for(deletion_started.wait(), TEST_WATCHDOG_SECONDS)
        assert not deletion.done()
    finally:
        release.set()
        await asyncio.wait_for(writer, TEST_WATCHDOG_SECONDS)
        event.remove(engine, "before_cursor_execute", trace)
    assert deletion is not None
    operation_id = await asyncio.wait_for(deletion, TEST_WATCHDOG_SECONDS)
    result = await second.cleanup_dataset_media_async(operation_id=operation_id)
    assert result["status"] == "completed"
    assert path.read_bytes() == b"bytes"


async def test_upload_and_pending_cleanup_survive_memory_restart(migrated_db_path: Path, tmp_path: Path) -> None:
    memory = await _open_memory_async(migrated_db_path)
    try:
        path = await _create_media_dataset_async(memory)
    finally:
        await memory.dispose_engine_async()
    memory = await _open_memory_async(migrated_db_path)
    try:
        async with await memory.get_session_async() as session:
            stored = (await session.scalars(select(SeedEntry))).all()
            assert len(stored) == 1 and stored[0].value == str(path)
        deletion_id = await memory.delete_dataset_async(dataset_name="owned")
        assert path.exists()
    finally:
        await memory.dispose_engine_async()
    memory = await _open_memory_async(migrated_db_path)
    try:
        await memory.recover_dataset_cleanup_async()
        assert not path.exists()
        assert (await memory.cleanup_dataset_media_async(operation_id=deletion_id))["status"] == "completed"
        abandoned = tmp_path / "abandoned.bin"
        await memory.reserve_dataset_upload_async(dataset_name="abandoned", paths=[str(abandoned)])
        abandoned.write_bytes(b"partial")
    finally:
        await memory.dispose_engine_async()
    memory = await _open_memory_async(migrated_db_path)
    try:
        await memory.recover_dataset_cleanup_async()
        assert not abandoned.exists()
        async with await memory.get_session_async() as session:
            assert not (await session.scalars(select(SeedEntry))).all()
    finally:
        await memory.dispose_engine_async()


async def test_initialization_recovers_abandoned_upload_before_seed_initializer(
    memories: tuple[SQLiteMemory, SQLiteMemory],
) -> None:
    first, second = memories
    await first.reserve_dataset_upload_async(dataset_name="default", paths=[])
    await first.dispose_engine_async()
    initializer = MagicMock(spec=PyRITInitializer, background=False, runs_last=False)

    async def insert_default_async() -> None:
        await second.add_seeds_to_memory_async(
            seeds=[SeedPrompt(value="default prompt", dataset_name="default")], added_by="initializer"
        )

    initializer.initialize_with_tracking_async.side_effect = insert_default_async
    with (
        patch.object(CentralMemory, "_memory_instance", second),
        patch.object(Singleton, "_instances", {SQLiteMemory: second}),
        patch("pyrit.setup.initialization.load_environment_async"),
    ):
        await initialize_pyrit_async(memory_db_type=SQLITE, initializers=[initializer])
    async with await second.get_session_async() as session:
        assert (await session.scalars(select(SeedEntry.dataset_name))).all() == ["default"]


@pytest.mark.parametrize("prior_work", [False, True])
async def test_rejected_core_update_cannot_be_caught_then_committed(
    memories: tuple[SQLiteMemory, SQLiteMemory], prior_work: bool
) -> None:
    first, second = memories
    seed = SeedPrompt(value="unchanged", dataset_name="existing", added_by="test")
    async with await first.get_session_async() as session:
        session.add(SeedEntry(entry=seed))
        await session.commit()
    await second.reserve_dataset_upload_async(dataset_name="reserved", paths=[])
    async with await first.get_session_async() as session:
        if prior_work:
            entry = await session.get(SeedEntry, seed.id)
            entry.value = "valid caller work"
        with pytest.raises(DatasetNameConflictError, match="reserved"):
            await session.execute(
                update(SeedEntry.__table__).where(SeedEntry.id == seed.id).values(dataset_name="reserved")
            )
        await session.commit()
    async with await second.get_session_async() as session:
        stored = await session.get(SeedEntry, seed.id)
        assert stored.dataset_name == "existing"
        assert stored.value == ("valid caller work" if prior_work else "unchanged")


async def test_collation_equivalent_stored_and_staging_names_conflict(
    memories: tuple[SQLiteMemory, SQLiteMemory],
) -> None:
    first, second = memories
    seed = SeedPrompt(value="existing", dataset_name="Foo", added_by="test")
    async with await first.get_session_async() as session:
        session.add(SeedEntry(entry=seed))
        await session.commit()
    async with await second.get_session_async() as session:
        engine = session.bind.sync_engine

    def collated_comparison(
        conn: Any, cursor: Any, statement: str, parameters: Any, context: Any, executemany: bool
    ) -> tuple[str, Any]:
        # Emulate case-insensitive SQL equality without claiming a live SQL Server test.
        return (
            statement.replace(".dataset_name = ?", ".dataset_name COLLATE NOCASE = ?").replace(
                ".dataset_name IN (", ".dataset_name COLLATE NOCASE IN ("
            ),
            parameters,
        )

    event.listen(engine, "before_cursor_execute", collated_comparison, retval=True)
    try:
        with pytest.raises(DatasetNameConflictError):
            await second.reserve_dataset_upload_async(dataset_name="foo", paths=[])
        async with await second.get_session_async() as session:
            session.add(SeedEntry(entry=SeedPrompt(value="legacy alias", dataset_name="foo", added_by="sdk")))
            await session.commit()
        await second.delete_dataset_async(dataset_name="foo")
        async with await second.get_session_async() as session:
            assert (await session.scalars(select(SeedEntry.dataset_name))).all() == ["Foo"]
        await second.reserve_dataset_upload_async(dataset_name="Reserved", paths=[])
        with pytest.raises(DatasetNameConflictError):
            await second.reserve_dataset_upload_async(dataset_name="reserved", paths=[])
        async with await second.get_session_async() as session:
            session.add(SeedEntry(entry=SeedPrompt(value="sdk", dataset_name="reserved", added_by="sdk")))
            with pytest.raises(DatasetNameConflictError):
                await session.commit()
    finally:
        event.remove(engine, "before_cursor_execute", collated_comparison)


async def test_recovery_does_not_consume_another_runtime_live_reservation(
    memories: tuple[SQLiteMemory, SQLiteMemory],
) -> None:
    first, second = memories
    upload_id = await first.reserve_dataset_upload_async(dataset_name="live", paths=[])
    await second.recover_dataset_cleanup_async()
    seed = SeedPrompt(
        value="live",
        dataset_name="live",
        added_by="test",
        value_sha256=hashlib.sha256(b"live").hexdigest(),
    )

    async def write_async() -> None:
        return None

    await first.commit_dataset_upload_async(upload_id=upload_id, seeds=[seed], write_media=write_async)
    async with await second.get_session_async() as session:
        assert (await session.scalars(select(SeedEntry.dataset_name))).all() == ["live"]


async def _wait_for_abandoned_lease_async(*, database: Path, upload_id: UUID) -> None:
    """Wait until a dead holder's native lease is released; Windows may unlock it after the process exits."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + TEST_WATCHDOG_SECONDS
    while (
        lease := await asyncio.to_thread(_try_file_lease, database=str(database), upload_id=upload_id, loop=loop)
    ) is None:
        if loop.time() >= deadline:
            pytest.fail("The dead reservation holder's native lease was never released.")
        await asyncio.sleep(0.01)

    def _release_probe() -> None:
        assert lease.file is not None
        try:
            # Unlock explicitly: closing an outstanding lock may release it asynchronously.
            if os.name == "nt":
                import msvcrt

                lease.file.seek(0)
                msvcrt.locking(lease.file.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            lease.file.close()

    await asyncio.to_thread(_release_probe)


async def test_recovery_proves_process_abandonment_before_reclaiming(
    memories: tuple[SQLiteMemory, SQLiteMemory], tmp_path: Path
) -> None:
    first, second = memories
    path = tmp_path / "process-partial.bin"
    script = """
import asyncio, os, sys
from pathlib import Path
from pyrit.memory import SQLiteMemory
async def main_async():
    memory = SQLiteMemory(db_path=sys.argv[1], silent=True)
    operation = await memory.reserve_dataset_upload_async(dataset_name="process-owned", paths=[sys.argv[2]])
    await asyncio.to_thread(Path(sys.argv[2]).write_bytes, b"partial")
    print(f"LEASE:{operation}:{os.getpid()}", flush=True)
    await asyncio.Event().wait()
asyncio.run(main_async())
"""
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        str(first.db_path),
        str(path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    holder_pid: int | None = None
    try:
        assert process.stdout is not None
        while True:
            line = await asyncio.wait_for(process.stdout.readline(), TEST_WATCHDOG_SECONDS)
            assert line, "Reservation process exited before announcing its lease."
            if line.startswith(b"LEASE:"):
                operation, pid = line.decode().strip().removeprefix("LEASE:").rsplit(":", 1)
                operation_id, holder_pid = UUID(operation), int(pid)
                break
        await second.recover_dataset_cleanup_async()
        async with await second.get_session_async() as session:
            assert (await session.get(DatasetLifecycleEntry, operation_id)).status == "staging"
        assert path.read_bytes() == b"partial"
    finally:
        if process.returncode is None:
            if holder_pid is None:
                process.terminate()
            else:
                # A Windows venv python.exe is a launcher that exits only after the lock holder it waits on.
                with suppress(ProcessLookupError, PermissionError):
                    os.kill(holder_pid, signal.SIGTERM)
        await asyncio.wait_for(process.communicate(), TEST_WATCHDOG_SECONDS)
    await _wait_for_abandoned_lease_async(database=first.db_path, upload_id=operation_id)
    await second.recover_dataset_cleanup_async()
    assert not path.exists()
    async with await second.get_session_async() as session:
        assert (await session.get(DatasetLifecycleEntry, operation_id)).status == "completed"
        assert not (await session.scalars(select(SeedEntry))).all()


async def test_upload_publication_is_fenced_after_ownership_is_lost(
    memories: tuple[SQLiteMemory, SQLiteMemory],
) -> None:
    first, second = memories
    upload_id = await first.reserve_dataset_upload_async(dataset_name="fenced", paths=[])
    lease = first._dataset_upload_leases[upload_id]
    write = AsyncMock()
    with patch.object(lease, "active_async", return_value=False):
        with pytest.raises(DatasetNameConflictError, match="owner"):
            await first.commit_dataset_upload_async(
                upload_id=upload_id,
                seeds=[SeedPrompt(value="fenced", dataset_name="fenced", added_by="test")],
                write_media=write,
            )
    write.assert_not_awaited()
    await first.release_dataset_upload_async(upload_id)
    await second.recover_dataset_cleanup_async()


def test_only_seeds_and_media_rows_reference_dataset_assets(tmp_path: Path) -> None:
    text = PromptMemoryEntry(entry=MessagePiece(conversation_id="c", role="user", original_value="hello"))
    media = PromptMemoryEntry(
        entry=MessagePiece(
            conversation_id="c",
            role="user",
            original_value=str(tmp_path / "image.png"),
            original_value_data_type="image_path",
        )
    )
    seed = SeedEntry(entry=SeedPrompt(value="text seed", dataset_name="any", added_by="test"))
    assert not entry_references_dataset_assets(text)
    assert entry_references_dataset_assets(media)
    assert entry_references_dataset_assets(seed)


async def test_text_message_writes_skip_the_lifecycle_lock_but_seeds_take_it(
    memories: tuple[SQLiteMemory, SQLiteMemory],
) -> None:
    memory = memories[0]
    async with await memory.get_session_async() as session:
        session.add(PromptMemoryEntry(entry=MessagePiece(conversation_id="c", role="user", original_value="hi")))
        await session.flush()
        assert not session.info.get("dataset_lifecycle_locked")
        session.add(SeedEntry(entry=SeedPrompt(value="seed", dataset_name="locked", added_by="test")))
        await session.flush()
        assert session.info.get("dataset_lifecycle_locked")
        await session.commit()


async def _plan_media_run_async(memory: SQLiteMemory, *, path: Path, state: ScenarioRunState) -> str:
    group = AttackSeedGroup(
        seeds=[SeedObjective(value="objective"), SeedPrompt(value=str(path), data_type="binary_path")]
    )
    result = make_scenario_result(
        objective_target_identifier=get_mock_target_identifier(), attack_results={}, scenario_run_state=state
    )
    await memory.add_planned_scenario_result_async(scenario_result=result, seed_groups_by_dataset={"owned": [group]})
    return str(result.id)


@pytest.mark.parametrize(("state", "kept"), [(ScenarioRunState.FAILED, True), (ScenarioRunState.COMPLETED, False)])
async def test_dataset_delete_keeps_media_an_incomplete_run_planned(
    memories: tuple[SQLiteMemory, SQLiteMemory], state: ScenarioRunState, kept: bool
) -> None:
    memory = memories[0]
    path = await _create_media_dataset_async(memory)
    await _plan_media_run_async(memory, path=path, state=state)

    deletion_id = await memory.delete_dataset_async(dataset_name="owned")
    result = await memory.cleanup_dataset_media_async(operation_id=deletion_id)

    assert result["status"] == "completed"
    assert path.exists() is kept


async def test_run_cannot_plan_media_queued_for_deletion(memories: tuple[SQLiteMemory, SQLiteMemory]) -> None:
    memory = memories[0]
    path = await _create_media_dataset_async(memory)
    await memory.delete_dataset_async(dataset_name="owned")

    with pytest.raises(ValueError, match="reserved for dataset cleanup"):
        await _plan_media_run_async(memory, path=path, state=ScenarioRunState.CREATED)


async def test_reopened_run_with_deleted_planned_media_does_not_block_unrelated_bulk_writes(
    memories: tuple[SQLiteMemory, SQLiteMemory],
) -> None:
    memory = memories[0]
    path = await _create_media_dataset_async(memory)
    run_id = await _plan_media_run_async(memory, path=path, state=ScenarioRunState.COMPLETED)
    deletion_id = await memory.delete_dataset_async(dataset_name="owned")
    await memory.cleanup_dataset_media_async(operation_id=deletion_id)
    assert not path.exists()
    await memory.update_scenario_run_state_async(scenario_result_id=run_id, scenario_run_state=ScenarioRunState.FAILED)
    other = SeedPrompt(value="original", dataset_name="other", added_by="test")
    await memory.add_seeds_to_memory_async(seeds=[other], added_by="test")

    async with await memory.get_session_async() as session:
        await session.execute(update(SeedEntry.__table__).where(SeedEntry.id == other.id).values(value="bulk"))
        await session.commit()

    async with await memory.get_session_async() as session:
        assert await session.scalar(select(SeedEntry.value).where(SeedEntry.id == other.id)) == "bulk"


async def test_bulk_planned_group_insert_cannot_reference_media_queued_for_deletion(
    memories: tuple[SQLiteMemory, SQLiteMemory],
) -> None:
    memory = memories[0]
    path = await _create_media_dataset_async(memory)
    result = make_scenario_result(objective_target_identifier=get_mock_target_identifier(), attack_results={})
    await memory.add_planned_scenario_result_async(scenario_result=result, seed_groups_by_dataset={})
    await memory.delete_dataset_async(dataset_name="owned")
    entry = ScenarioPlanSeedGroupEntry(
        scenario_result_id=result.id,
        dataset_name="owned",
        position=0,
        seed_group=AttackSeedGroup(
            seeds=[SeedObjective(value="objective"), SeedPrompt(value=str(path), data_type="binary_path")]
        ),
    )
    table = ScenarioPlanSeedGroupEntry.__table__

    async with await memory.get_session_async() as session:
        with pytest.raises(ValueError, match="reserved for dataset cleanup"):
            await session.execute(
                insert(table).values(**{column.name: getattr(entry, column.name) for column in table.columns})
            )


@pytest.mark.parametrize("planned_media", [True, False])
async def test_planning_media_takes_the_lifecycle_lock_before_inserting_the_run(
    memories: tuple[SQLiteMemory, SQLiteMemory], planned_media: bool
) -> None:
    # Cleanup takes this lock before reading runs, so writers must take it before inserting one.
    memory = memories[0]
    path = await _create_media_dataset_async(memory)
    seeds = [SeedObjective(value="objective")]
    if planned_media:
        seeds.append(SeedPrompt(value=str(path), data_type="binary_path"))
    result = make_scenario_result(objective_target_identifier=get_mock_target_identifier(), attack_results={})
    async with await memory.get_session_async() as session:
        engine = session.bind.sync_engine
    statements: list[str] = []

    def record(_connection: Any, _cursor: Any, statement: str, *_args: Any) -> None:
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        await memory.add_planned_scenario_result_async(
            scenario_result=result, seed_groups_by_dataset={"owned": [AttackSeedGroup(seeds=seeds)]}
        )
    finally:
        event.remove(engine, "before_cursor_execute", record)

    run_insert = next(i for i, sql in enumerate(statements) if sql.startswith('INSERT INTO "ScenarioResultEntries"'))
    locks = [i for i, sql in enumerate(statements) if '"DatasetLifecycleLock"' in sql]
    assert (locks[0] < run_insert) if planned_media else not locks


@pytest.mark.parametrize("planned_media", [True, False])
async def test_completing_a_pending_run_with_media_takes_the_lifecycle_lock_before_reading_the_run(
    memories: tuple[SQLiteMemory, SQLiteMemory], planned_media: bool
) -> None:
    # Cleanup takes this lock before reading runs, so writers must take it before changing one.
    memory = memories[0]
    path = await _create_media_dataset_async(memory)
    seeds = [SeedObjective(value="objective")]
    if planned_media:
        seeds.append(SeedPrompt(value=str(path), data_type="binary_path"))
    result = make_scenario_result(objective_target_identifier=get_mock_target_identifier(), attack_results={})
    await memory.add_scenario_results_to_memory_async(scenario_results=[result])
    async with await memory.get_session_async() as session:
        engine = session.bind.sync_engine
    statements: list[str] = []

    def record(_connection: Any, _cursor: Any, statement: str, *_args: Any) -> None:
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        await memory.complete_pending_scenario_result_async(
            scenario_result=result, seed_groups_by_dataset={"owned": [AttackSeedGroup(seeds=seeds)]}
        )
    finally:
        event.remove(engine, "before_cursor_execute", record)

    run_access = next(i for i, sql in enumerate(statements) if '"ScenarioResultEntries"' in sql)
    locks = [i for i, sql in enumerate(statements) if '"DatasetLifecycleLock"' in sql]
    assert (locks[0] < run_access) if planned_media else not locks
    stored = await memory.get_planned_seed_groups_async(scenario_result_id=str(result.id))
    assert stored == {"owned": [AttackSeedGroup(seeds=seeds)]}


@pytest.mark.parametrize("references_stale_media", [False, True])
async def test_stale_planned_media_does_not_block_unrelated_bulk_plan_inserts(
    memories: tuple[SQLiteMemory, SQLiteMemory], references_stale_media: bool
) -> None:
    memory = memories[0]
    path = await _create_media_dataset_async(memory)
    run_id = await _plan_media_run_async(memory, path=path, state=ScenarioRunState.COMPLETED)
    deletion_id = await memory.delete_dataset_async(dataset_name="owned")
    await memory.cleanup_dataset_media_async(operation_id=deletion_id)
    await memory.update_scenario_run_state_async(scenario_result_id=run_id, scenario_run_state=ScenarioRunState.FAILED)
    result = make_scenario_result(objective_target_identifier=get_mock_target_identifier(), attack_results={})
    await memory.add_planned_scenario_result_async(scenario_result=result, seed_groups_by_dataset={})
    seeds = [SeedObjective(value="objective")]
    if references_stale_media:
        seeds.append(SeedPrompt(value=str(path), data_type="binary_path"))
    entry = ScenarioPlanSeedGroupEntry(
        scenario_result_id=result.id,
        dataset_name="text",
        position=0,
        seed_group=AttackSeedGroup(seeds=seeds),
    )
    table = ScenarioPlanSeedGroupEntry.__table__
    statement = insert(table).values(**{column.name: getattr(entry, column.name) for column in table.columns})

    async with await memory.get_session_async() as session:
        if references_stale_media:
            # The reopened run already names this media, so only a count check catches the new reference.
            with pytest.raises(ValueError, match="reserved for dataset cleanup"):
                await session.execute(statement)
            return
        await session.execute(statement)
        await session.commit()

    assert await memory.get_planned_seed_groups_async(scenario_result_id=str(result.id)) == {
        "text": [entry.get_seed_group()]
    }
