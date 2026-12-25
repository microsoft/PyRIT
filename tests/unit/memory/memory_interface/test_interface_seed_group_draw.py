# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Reading a random sample of stored seed groups for a scenario to draw from."""

from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy.dialects import mssql

from pyrit.memory import AzureSQLMemory, MemoryInterface, SeedEntry
from pyrit.models import Seed, SeedObjective, SeedPrompt


async def _add(memory: MemoryInterface, *seeds: Seed[Any]) -> None:
    await memory.add_seeds_to_memory_async(seeds=list(seeds), added_by="test")


async def test_keys_name_only_seed_groups_with_an_objective_async(sqlite_instance: MemoryInterface) -> None:
    grouped, single = uuid4(), uuid4()
    await _add(
        sqlite_instance,
        SeedObjective(value="objective", dataset_name="a", prompt_group_id=grouped),
        SeedPrompt(value="its prompt", dataset_name="a", prompt_group_id=grouped),
        SeedObjective(value="alone", dataset_name="b", id=single),
        SeedPrompt(value="prompt only", dataset_name="b"),
        SeedObjective(value="other dataset", dataset_name="c"),
    )

    keys = await sqlite_instance.draw_seed_group_keys_async(dataset_names=["a", "b"])

    assert set(keys) == {("a", grouped), ("b", single)}
    assert len(keys) == 2


async def test_keys_follow_the_filters_of_any_seed_and_ignore_case_async(
    sqlite_instance: MemoryInterface, tmp_path: Path
) -> None:
    matching = uuid4()
    picture = tmp_path / "picture.png"
    picture.write_bytes(b"image")
    await _add(
        sqlite_instance,
        SeedObjective(value="image", dataset_name="a", prompt_group_id=matching, harm_categories=["Hate"]),
        SeedPrompt(value=str(picture), data_type="image_path", dataset_name="a", prompt_group_id=matching),
        SeedObjective(value="text", dataset_name="a", harm_categories=["hate"]),
        SeedObjective(value="violence", dataset_name="a", harm_categories=["violence"]),
    )

    keys = await sqlite_instance.draw_seed_group_keys_async(
        dataset_names=["a"], data_types=["image_path"], harm_categories=["HATE"]
    )

    assert keys == [("a", matching)]


async def test_a_limited_read_differs_between_draws_async(sqlite_instance: MemoryInterface) -> None:
    await _add(sqlite_instance, *(SeedObjective(value=str(index), dataset_name="a") for index in range(60)))

    draws = [await sqlite_instance.draw_seed_group_keys_async(dataset_names=["a"], limit=20) for _ in range(3)]

    assert [len(set(draw)) for draw in draws] == [20, 20, 20]
    assert len({tuple(draw) for draw in draws}) > 1


async def test_members_are_whole_seed_groups_in_the_order_of_the_keys_async(sqlite_instance: MemoryInterface) -> None:
    first, second = uuid4(), uuid4()
    await _add(
        sqlite_instance,
        SeedPrompt(value="first prompt", dataset_name="a", prompt_group_id=first),
        SeedObjective(value="first objective", dataset_name="a", prompt_group_id=first),
        SeedObjective(value="second objective", dataset_name="b", prompt_group_id=second),
        # The same ID in another dataset is another seed group.
        SeedObjective(value="not asked for", dataset_name="b", prompt_group_id=first),
    )
    keys = [("b", second), ("a", first), ("a", uuid4())]

    members = await sqlite_instance.get_seed_group_members_by_keys_async(keys=keys)

    assert list(members) == keys[:2]
    assert [seed.value for seed in members["a", first]] == ["first objective", "first prompt"]
    assert await sqlite_instance.get_seed_group_members_by_keys_async(keys=[]) == {}


def test_azure_sql_sends_the_group_ids_as_one_parameter() -> None:
    group_ids = [uuid4() for _ in range(1_000)]
    condition = object.__new__(AzureSQLMemory)._get_seed_group_ids_condition(group_ids=group_ids)

    compiled = condition.compile(dialect=mssql.dialect())

    assert len(compiled.params) == 1
    assert all(str(group_id) in next(iter(compiled.params.values())) for group_id in group_ids)
    assert "openjson(" in str(compiled).lower()
    assert "CAST(anon_1.value AS UNIQUEIDENTIFIER)" in str(compiled)
    assert SeedEntry.__tablename__ in str(compiled)
