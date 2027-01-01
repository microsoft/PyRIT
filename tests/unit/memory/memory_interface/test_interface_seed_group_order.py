# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Every way to store a seed group keeps the order of the seeds that share a turn, and every reader returns it."""

import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import update
from sqlalchemy.orm import Session

from pyrit.common.utils import to_sha256
from pyrit.memory import SeedEntry, SQLiteMemory
from pyrit.models import (
    PromptGenerationProgress,
    PromptGenerationRecord,
    PromptGenerationStatus,
    SeedDataset,
    SeedGroup,
    SeedObjective,
    SeedPrompt,
)

DATASET = "ordered"
VALUES = ["Describe the first picture.", "picture A", "picture B"]


def _pieces(
    *values: str, group_id: uuid.UUID, dataset_name: str = DATASET, first_id: int = 1_000_000
) -> list[SeedPrompt]:
    # Each ID sorts before the last one, so sorting by ID would reverse the pieces.
    return [
        SeedPrompt(
            id=uuid.UUID(int=first_id - index),
            value=value,
            dataset_name=dataset_name,
            prompt_group_id=group_id,
            sequence=0,
            role="user",
        )
        for index, value in enumerate(values)
    ]


async def _stored_values_async(
    memory: SQLiteMemory, *, group_id: uuid.UUID, dataset_name: str = DATASET
) -> list[str | None]:
    return [
        seed.value for seed in await memory.get_seed_group_members_async(dataset_name=dataset_name, group_id=group_id)
    ]


async def _add_seeds_async(memory: SQLiteMemory, pieces: list[SeedPrompt]) -> None:
    await memory.add_seeds_to_memory_async(seeds=pieces, added_by="test")


async def _add_seeds_one_at_a_time_async(memory: SQLiteMemory, pieces: list[SeedPrompt]) -> None:
    for piece in pieces:
        await memory.add_seeds_to_memory_async(seeds=[piece], added_by="test")


async def _add_group_async(memory: SQLiteMemory, pieces: list[SeedPrompt]) -> None:
    await memory.add_seed_groups_to_memory_async(prompt_groups=[SeedGroup(seeds=pieces)], added_by="test")


async def _add_dataset_async(memory: SQLiteMemory, pieces: list[SeedPrompt]) -> None:
    await memory.add_seed_datasets_to_memory_async(datasets=[SeedDataset(seeds=pieces)], added_by="test")


async def _add_decomposition_async(memory: SQLiteMemory, pieces: list[SeedPrompt]) -> None:
    root = SeedObjective(value="root", dataset_name=DATASET)
    step = SeedObjective(
        value="step", dataset_name=DATASET, parent_objective_id=root.id, prompt_group_id=pieces[0].prompt_group_id
    )
    await memory.add_seeds_to_memory_async(seeds=[root, step, *pieces], added_by="test")


async def _replace_dataset_async(memory: SQLiteMemory, pieces: list[SeedPrompt]) -> None:
    await memory.add_seeds_to_memory_async(seeds=[SeedPrompt(value="old", dataset_name=DATASET)], added_by="test")
    await memory.replace_seeds_for_dataset_async(dataset_name=DATASET, seeds=pieces, added_by="test")


async def _upload_async(memory: SQLiteMemory, pieces: list[SeedPrompt]) -> None:
    for piece in pieces:
        piece.added_by, piece.value_sha256 = "test", to_sha256(piece.value)
    upload_id = await memory.reserve_dataset_upload_async(dataset_name=DATASET, paths=[])
    await memory.commit_dataset_upload_async(upload_id=upload_id, seeds=pieces, write_media=AsyncMock())


async def _generate_async(memory: SQLiteMemory, pieces: list[SeedPrompt]) -> None:
    now, owner = datetime(2026, 12, 29, tzinfo=UTC), uuid.uuid4()
    generation = PromptGenerationRecord(
        id=uuid.uuid4(),
        generator="target_objective",
        dataset_name=DATASET,
        status=PromptGenerationStatus.RUNNING,
        execution_id=owner,
        request={"instructions": "Ask for order details.", "count": 1},
        targets={"generation": "openai_chat"},
        progress=PromptGenerationProgress(current_stage="objectives", items_total=1),
        created_at=now,
        updated_at=now,
    )
    await memory.add_prompt_generations_async(generations=[generation])
    assert await memory.commit_prompt_generation_dataset_async(
        generation=generation, expected_execution_id=owner, dataset=SeedDataset(seeds=pieces), added_by="test"
    )


WAYS_TO_STORE_SEEDS = [
    _add_seeds_async,
    _add_seeds_one_at_a_time_async,
    _add_group_async,
    _add_dataset_async,
    _replace_dataset_async,
    _upload_async,
    _generate_async,
]


@pytest.mark.parametrize("store_async", [*WAYS_TO_STORE_SEEDS, _add_decomposition_async])
async def test_every_way_to_store_a_seed_group_keeps_its_order_async(
    sqlite_instance: SQLiteMemory, store_async: Callable[[SQLiteMemory, list[SeedPrompt]], Awaitable[None]]
) -> None:
    group_id = uuid.uuid4()

    await store_async(sqlite_instance, _pieces(*VALUES, group_id=group_id))

    assert [value for value in await _stored_values_async(sqlite_instance, group_id=group_id) if value != "step"] == (
        VALUES
    )


async def test_a_backend_with_its_own_kind_of_session_keeps_the_order_async(sqlite_instance: SQLiteMemory) -> None:
    class CustomMemory(SQLiteMemory):
        def get_session(self) -> Session:
            return Session(bind=self.engine)

    memory = CustomMemory.__new__(CustomMemory)
    memory.__dict__.update(sqlite_instance.__dict__)
    group_id = uuid.uuid4()

    with pytest.warns(DeprecationWarning, match="synchronous backend"):
        await _add_seeds_async(memory, _pieces(*VALUES, group_id=group_id))

    assert await _stored_values_async(sqlite_instance, group_id=group_id) == VALUES


async def test_seeds_added_to_a_stored_group_go_after_it_async(sqlite_instance: SQLiteMemory) -> None:
    group_id = uuid.uuid4()
    await _add_seeds_async(sqlite_instance, _pieces(*VALUES[:2], group_id=group_id))

    await _add_seeds_async(sqlite_instance, _pieces(VALUES[2], "picture C", group_id=group_id, first_id=10))

    assert await _stored_values_async(sqlite_instance, group_id=group_id) == [*VALUES, "picture C"]


@pytest.mark.parametrize("store_async", WAYS_TO_STORE_SEEDS)
async def test_a_seed_group_in_two_datasets_keeps_the_order_it_was_stored_in_async(
    sqlite_instance: SQLiteMemory, store_async: Callable[[SQLiteMemory, list[SeedPrompt]], Awaitable[None]]
) -> None:
    group_id = uuid.uuid4()
    text, *images = _pieces(*VALUES, group_id=group_id)
    text.dataset_name = "other"
    await _add_seeds_async(sqlite_instance, [text])

    await store_async(sqlite_instance, images)

    groups = await sqlite_instance.get_seed_groups_async(prompt_group_ids=[group_id])
    assert [[prompt.value for prompt in group.prompts] for group in groups] == [VALUES]


async def test_a_seed_group_with_an_image_from_another_dataset_keeps_its_order_async(
    sqlite_instance: SQLiteMemory,
) -> None:
    group_id = uuid.uuid4()
    pieces = _pieces(*VALUES, group_id=group_id)
    pieces[-1].dataset_name = "other"
    objective = SeedObjective(value="objective", dataset_name=DATASET, prompt_group_id=group_id)
    await sqlite_instance.add_seeds_to_memory_async(seeds=[*pieces, objective], added_by="test")

    [group] = await sqlite_instance.get_seed_groups_async(dataset_name=DATASET)

    assert [prompt.value for prompt in group.prompts] == VALUES


async def test_a_copy_of_a_stored_group_keeps_its_order_async(sqlite_instance: SQLiteMemory) -> None:
    pieces = _pieces(*VALUES, group_id=uuid.uuid4())
    await _add_seeds_async(sqlite_instance, pieces)

    for piece in pieces:
        piece.dataset_name = "copy"
    await _add_seeds_async(sqlite_instance, pieces)

    [group_id] = {piece.prompt_group_id for piece in pieces}
    assert group_id is not None
    assert await _stored_values_async(sqlite_instance, group_id=group_id, dataset_name="copy") == VALUES


async def test_every_reader_returns_the_stored_order_whatever_order_the_rows_come_in_async(
    sqlite_instance: SQLiteMemory,
) -> None:
    first, second = uuid.uuid4(), uuid.uuid4()
    pieces = [*_pieces(*VALUES, group_id=first), *_pieces(*VALUES, group_id=second, first_id=10)]
    for piece in pieces:
        piece.added_by = "test"
        piece.date_added = datetime(2026, 12, 29, tzinfo=UTC)
    async with await sqlite_instance.get_session_async() as session:
        # SQL Server reads rows in the order of their IDs, and SQLite in the order they were added.
        session.add_all(SeedEntry(entry=piece) for piece in sorted(pieces, key=lambda piece: str(piece.id)))
        await session.flush()
        for position, piece in enumerate(pieces):
            await session.execute(update(SeedEntry).where(SeedEntry.id == piece.id).values(position=position))
        await session.commit()
    keys = [(DATASET, first), (DATASET, second)]

    by_keys = await sqlite_instance.get_seed_group_members_by_keys_async(keys=keys)
    page, _, _ = await sqlite_instance.get_seed_group_page_async(dataset_names=[DATASET], limit=2)
    snapshot = await sqlite_instance.get_dataset_editing_snapshot_async(DATASET)
    seeds = await sqlite_instance.get_seeds_async(dataset_name=DATASET)
    groups = await sqlite_instance.get_seed_groups_async(dataset_name=DATASET)

    for group_id, key in zip((first, second), keys, strict=True):
        assert [seed.value for seed in by_keys[key]] == VALUES
        assert page[key] == by_keys[key]
        assert [record for record in snapshot.records if record.prompt_group_id == group_id] == by_keys[key]
        assert [seed.value for seed in seeds if seed.prompt_group_id == group_id] == VALUES
    assert [[seed.value for seed in group.seeds] for group in groups] == [VALUES, VALUES]


async def test_seeds_stored_without_a_position_come_first_by_id_async(sqlite_instance: SQLiteMemory) -> None:
    # SQL Server can't say in which order it stored the seeds from before the position was recorded.
    group_id = uuid.uuid4()
    legacy = _pieces("larger ID", "smaller ID", group_id=group_id)
    for piece in legacy:
        piece.added_by, piece.date_added = "test", datetime(2026, 12, 1, tzinfo=UTC)
    async with await sqlite_instance.get_session_async() as session:
        session.add_all(SeedEntry(entry=piece) for piece in legacy)
        await session.flush()
        await session.execute(update(SeedEntry).values(position=None))
        await session.commit()

    await _add_seeds_async(sqlite_instance, _pieces("new", "newest", group_id=group_id, first_id=10))

    expected = ["smaller ID", "larger ID", "new", "newest"]
    assert await _stored_values_async(sqlite_instance, group_id=group_id) == expected
    assert [seed.value for seed in await sqlite_instance.get_seeds_async(dataset_name=DATASET)] == expected
