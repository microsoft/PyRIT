# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Azure SQL execution of the seed-group read queries."""

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import delete

from pyrit.memory import AzureSQLMemory, SeedEntry
from pyrit.memory.memory_interface import get_seed_group_position
from pyrit.models import SeedObjective, SeedPrompt


@pytest.mark.run_only_if_all_tests
async def test_seed_group_page_on_azure_sql(azuresql_instance: AzureSQLMemory):
    test_id = str(uuid4())
    dataset = f"2748-azure-{test_id}"
    group = UUID("ffffffff-ffff-ffff-ffff-000000000000")
    older = UUID("00000000-0000-0000-0000-000000000001")
    newer = uuid4()
    base_time = datetime(2024, 1, 1, tzinfo=UTC)
    seeds = [
        SeedPrompt(value="hello", dataset_name=dataset, prompt_group_id=group, date_added=base_time),
        SeedObjective(
            value="objective",
            dataset_name=dataset,
            prompt_group_id=group,
            harm_categories=["Violence"],
            date_added=base_time,
        ),
        SeedPrompt(
            value="literal 100% a_b [ab] \\",
            dataset_name=dataset,
            prompt_group_id=newer,
            date_added=base_time + timedelta(1),
        ),
        SeedPrompt(value="older", dataset_name=dataset, prompt_group_id=older, date_added=base_time),
    ]
    await azuresql_instance.add_seeds_to_memory_async(seeds=seeds, added_by=test_id)

    async def ids(**filters) -> list:
        groups, _, _ = await azuresql_instance.get_seed_group_page_async(dataset_names=[dataset], limit=100, **filters)
        return [group_id for _, group_id in groups]

    try:
        assert await ids() == [newer, group, older]
        assert await ids(harm_categories=["missing", "VIOLENCE"], value_search="HELLO") == [group]
        assert await ids(seed_types=["objective"], data_types=["text"]) == [group]
        for search in ["100%", "a_b", "[ab]", "\\"]:
            assert await ids(value_search=search) == [newer]
        assert await ids(value_search="0_") == []

        first, _, after = await azuresql_instance.get_seed_group_page_async(dataset_names=[dataset], limit=2)
        rest, _, last = await azuresql_instance.get_seed_group_page_async(
            dataset_names=[dataset], limit=100, after=after
        )
        assert after is not None
        # Group IDs are unique within one dataset, so its cursor needs no tiebreaker.
        assert (after.identifier, after.tiebreaker) == (str(group), None)
        assert list(first) == [(dataset, newer), (dataset, group)]
        assert list(rest) == [(dataset, older)]
        assert last is None
        assert [group_id for _, group_id in [*first, *rest]] == await ids()

        detail = await azuresql_instance.get_seed_group_members_async(dataset_name=dataset, group_id=group)
        assert [seed.id for seed in detail] == [seeds[1].id, seeds[0].id]
        batched = await azuresql_instance.get_seed_group_members_by_ids_async(
            dataset_name=dataset, group_ids=[group, newer, older]
        )
        assert list(batched) == [group, newer, older]
        assert batched[group] == detail
        assert batched[newer] == await azuresql_instance.get_seed_group_members_async(
            dataset_name=dataset, group_id=newer
        )
    finally:
        async with await azuresql_instance.get_session_async() as session:
            await session.execute(delete(SeedEntry).where(SeedEntry.added_by == test_id))
            await session.commit()


@pytest.mark.run_only_if_all_tests
async def test_seed_group_page_across_datasets_on_azure_sql(azuresql_instance: AzureSQLMemory):
    test_id = str(uuid4())
    alpha, beta = f"2748-alpha-{test_id}", f"2748-beta-{test_id}"
    shared, newest, oldest = uuid4(), uuid4(), uuid4()
    # The SQL text of a UUID sorts as Python's does, so the smallest IDs here are the smallest in the database.
    in_alpha, in_beta = (sorted((uuid4() for _ in range(4)), key=str)[index : index + 2] for index in (0, 2))
    base_time = datetime(2024, 1, 1, tzinfo=UTC)
    seeds = [
        SeedPrompt(value="newest", dataset_name=alpha, id=newest, date_added=base_time + timedelta(3)),
        # One group ID in two datasets: equal dates and group IDs, told apart by the smallest seed ID.
        SeedObjective(
            value="objective",
            dataset_name=alpha,
            id=in_alpha[0],
            prompt_group_id=shared,
            harm_categories=["Violence"],
            date_added=base_time + timedelta(2),
        ),
        SeedPrompt(
            value="say hello",
            dataset_name=alpha,
            id=in_alpha[1],
            prompt_group_id=shared,
            date_added=base_time + timedelta(2),
        ),
        SeedObjective(
            value="objective",
            dataset_name=beta,
            id=in_beta[0],
            prompt_group_id=shared,
            date_added=base_time + timedelta(2),
        ),
        SeedPrompt(
            value="say goodbye",
            dataset_name=beta,
            id=in_beta[1],
            prompt_group_id=shared,
            date_added=base_time + timedelta(2),
        ),
        SeedPrompt(value="oldest", dataset_name=beta, id=oldest, date_added=base_time),
    ]
    await azuresql_instance.add_seeds_to_memory_async(seeds=seeds, added_by=test_id)

    async def keys(names: list[str] | None = None, **filters) -> list:
        groups, _, _ = await azuresql_instance.get_seed_group_page_async(
            dataset_names=names or [alpha, beta], limit=100, **filters
        )
        return list(groups)

    try:
        assert await keys() == [(alpha, newest), (beta, shared), (alpha, shared), (beta, oldest)]
        assert await keys(harm_categories=["VIOLENCE"]) == [(alpha, shared)]
        assert await keys(value_search="goodbye") == [(beta, shared)]
        assert await keys(harm_categories=["violence"], value_search="goodbye") == []
        # SQL Server once failed to plan multi-filter searches over long name lists (error 8623).
        padded = [alpha, beta, *(f"2748-unused-{test_id}-{i}" for i in range(98))]
        assert await keys(padded, seed_types=["objective"], data_types=["text"]) == [(beta, shared), (alpha, shared)]

        first, total, after = await azuresql_instance.get_seed_group_page_async(dataset_names=[alpha, beta], limit=2)
        rest, _, last = await azuresql_instance.get_seed_group_page_async(
            dataset_names=[alpha, beta], limit=100, after=after
        )
        assert total == 4
        assert after is not None
        assert (after.identifier, after.tiebreaker) == (str(shared), str(in_beta[0]))
        assert [*first, *rest] == await keys()
        assert [seed.value for seed in rest[(alpha, shared)]] == ["objective", "say hello"]
        assert last is None

        # A page of only seed groups with an objective takes its cursor from the objective.
        goals, goal_total, goal_after = await azuresql_instance.get_seed_group_page_async(
            dataset_names=[alpha, beta], limit=1, seed_types=["objective"]
        )
        more, more_total, end = await azuresql_instance.get_seed_group_page_async(
            dataset_names=[alpha, beta], limit=1, seed_types=["objective"], after=goal_after
        )
        assert (list(goals), list(more), end) == ([(beta, shared)], [(alpha, shared)], None)
        assert goal_total == more_total == 2
        assert goal_after == get_seed_group_position(members=goals[(beta, shared)], seed_types=["objective"])
    finally:
        async with await azuresql_instance.get_session_async() as session:
            await session.execute(delete(SeedEntry).where(SeedEntry.added_by == test_id))
            await session.commit()


@pytest.mark.run_only_if_all_tests
@pytest.mark.parametrize("microseconds", [3_333, 6_667])
async def test_seed_group_pages_over_equal_dates_on_azure_sql(azuresql_instance: AzureSQLMemory, microseconds: int):
    # DATETIME stores .003333 and .006667 and reads them back as .003 and .007.
    test_id = str(uuid4())
    alpha, beta = f"5763-alpha-{test_id}", f"5763-beta-{test_id}"
    when = datetime(2024, 1, 1, tzinfo=UTC) + timedelta(microseconds=microseconds)
    seeds = [
        SeedObjective(value=f"objective {index}", dataset_name=name, date_added=when)
        for index in range(3)
        for name in (alpha, beta)
    ]
    await azuresql_instance.add_seeds_to_memory_async(seeds=seeds, added_by=test_id)
    try:
        for names in ([alpha], [alpha, beta]):
            found, after = [], None
            for _ in range(len(seeds)):
                groups, _, after = await azuresql_instance.get_seed_group_page_async(
                    dataset_names=names, limit=2, seed_types=["objective"], after=after
                )
                found += groups
                if after is None:
                    break
            assert after is None
            assert sorted(found) == sorted((seed.dataset_name, seed.id) for seed in seeds if seed.dataset_name in names)
    finally:
        async with await azuresql_instance.get_session_async() as session:
            await session.execute(delete(SeedEntry).where(SeedEntry.added_by == test_id))
            await session.commit()


@pytest.mark.run_only_if_all_tests
async def test_seed_group_reads_of_a_name_in_another_case_on_azure_sql(azuresql_instance: AzureSQLMemory):
    test_id = str(uuid4())
    dataset = f"2748-Case-{test_id}"
    group, split = uuid4(), uuid4()
    base_time = datetime(2024, 1, 1, tzinfo=UTC)
    seeds = [
        SeedObjective(value="goal", dataset_name=dataset, prompt_group_id=group, date_added=base_time + timedelta(1)),
        SeedPrompt(
            value="turn", dataset_name=dataset, prompt_group_id=group, sequence=0, date_added=base_time + timedelta(1)
        ),
        # One seed group stored under two spellings the default collation compares as equal.
        SeedObjective(value="split goal", dataset_name=dataset, prompt_group_id=split, date_added=base_time),
        SeedPrompt(
            value="split turn", dataset_name=dataset.upper(), prompt_group_id=split, sequence=0, date_added=base_time
        ),
    ]
    await azuresql_instance.add_seeds_to_memory_async(seeds=seeds, added_by=test_id)
    requested = dataset.lower()

    try:
        page, total, _ = await azuresql_instance.get_seed_group_page_async(dataset_names=[requested], limit=10)
        detail = await azuresql_instance.get_seed_group_members_async(dataset_name=requested, group_id=split)
        by_id = await azuresql_instance.get_seed_group_members_by_ids_async(
            dataset_name=requested, group_ids=[group, split]
        )
        # Rows name the dataset as requested, and every reader returns each seed group whole.
        assert list(page) == [(requested, group), (requested, split)]
        assert total == 2
        assert [seed.value for seed in page[(requested, split)]] == ["split goal", "split turn"]
        assert detail == page[(requested, split)]
        assert by_id == {group: page[(requested, group)], split: page[(requested, split)]}
    finally:
        async with await azuresql_instance.get_session_async() as session:
            await session.execute(delete(SeedEntry).where(SeedEntry.added_by == test_id))
            await session.commit()
