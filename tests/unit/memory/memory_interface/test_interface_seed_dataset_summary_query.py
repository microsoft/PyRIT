# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from collections.abc import Awaitable
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

from sqlalchemy import Engine, event

from pyrit.memory import MemoryInterface, SeedEntry
from pyrit.memory.memory_session import MemorySession
from pyrit.models import SeedDatasetSummary, SeedObjective, SeedOrigin, SeedPrompt, SeedSimulatedConversation


async def test_dataset_origins_aggregate_without_seed_hydration(sqlite_instance: MemoryInterface) -> None:
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            SeedPrompt(value="local", dataset_name="mixed", origin=SeedOrigin.LOCAL),
            SeedPrompt(value="unknown", dataset_name="mixed", origin=SeedOrigin.UNKNOWN),
        ],
        added_by="test",
    )
    with patch.object(sqlite_instance, "get_seeds_async", side_effect=AssertionError("No hydration")):
        summaries = await sqlite_instance.get_seed_dataset_summaries_async()
    assert summaries[0].origins == ("local", "unknown")
    assert summaries[0].seed_group_count == summaries[0].seed_pieces == 2


async def test_get_seed_dataset_summaries_avoids_metadata_row_multiplication(
    sqlite_instance: MemoryInterface,
):
    """Metadata projection returns one row per stored seed, not a modality/harm Cartesian product."""
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            SeedPrompt(value="prompt one", dataset_name="dataset", data_type="text", harm_categories=["harm"]),
            SeedPrompt(value="prompt two", dataset_name="dataset", data_type="reasoning", harm_categories=["harm"]),
            SeedPrompt(
                value="https://example.com/three", dataset_name="dataset", data_type="url", harm_categories=["harm"]
            ),
        ],
        added_by="tester",
    )

    original_execute = MemorySession.execute
    captured_rows: list[object] = []

    def execute(session, statement, *args, **kwargs):
        result = original_execute(session, statement, *args, **kwargs)

        original_mappings = getattr(result, "mappings", None)
        if original_mappings:

            def mappings_wrapper():
                m_result = original_mappings()
                original_all = m_result.all

                def all_rows():
                    rows = original_all()
                    captured_rows.extend(rows)
                    return rows

                m_result.all = all_rows
                return m_result

            result.mappings = mappings_wrapper

        original_all = result.all

        def all_rows():
            rows = original_all()
            captured_rows.extend(rows)
            return rows

        result.all = all_rows
        return result

    with patch.object(MemorySession, "execute", execute):
        summaries = await sqlite_instance.get_seed_dataset_summaries_async()

    assert len(captured_rows) == 3
    assert len(summaries) == 1
    assert summaries[0].seed_pieces == 3
    assert summaries[0].modalities == ("reasoning", "text", "url")
    assert summaries[0].harm_categories == ("harm",)


async def _store_turn_rows(memory: MemoryInterface) -> None:
    """Store rows with two objectives, an objective with turns, prompt turns with a configuration, and a lone prompt."""
    two_objectives, objective_and_turns, prompt_turns = uuid4(), uuid4(), uuid4()
    await memory.add_seeds_to_memory_async(
        seeds=[
            SeedObjective(value="first", dataset_name="rows", prompt_group_id=two_objectives),
            SeedObjective(value="second", dataset_name="rows", prompt_group_id=two_objectives),
            SeedObjective(value="goal", dataset_name="rows", prompt_group_id=objective_and_turns),
            SeedPrompt(value="turn one", dataset_name="rows", prompt_group_id=objective_and_turns, sequence=0),
            SeedPrompt(value="turn two", dataset_name="rows", prompt_group_id=objective_and_turns, sequence=1),
            SeedPrompt(value="prompt", dataset_name="rows", prompt_group_id=prompt_turns, sequence=0),
            SeedSimulatedConversation(
                dataset_name="rows",
                prompt_group_id=prompt_turns,
                num_turns=2,
                sequence=1,
                adversarial_chat_system_prompt=SeedPrompt(value="adversarial", parameters=["objective"]),
            ),
            SeedPrompt(value="alone", dataset_name="rows"),
        ],
        added_by="tester",
    )


async def test_summary_counts_rows_by_their_main_seed(sqlite_instance: MemoryInterface) -> None:
    """A row with an objective counts once however many objectives it has; other seeds are attached prompts."""
    await _store_turn_rows(sqlite_instance)

    summary = await sqlite_instance.get_seed_dataset_summary_async(dataset_name="rows")

    assert (summary.seed_group_count, summary.seed_pieces, summary.objectives) == (4, 8, 3)
    assert (summary.objective_rows, summary.prompt_rows, summary.attached_prompts) == (2, 2, 4)
    assert summary.seed_types == ("objective", "prompt", "simulated_conversation")
    assert SeedDatasetSummary.count_attached_prompts(seed_pieces=3, rows=1) == 2
    assert SeedDatasetSummary.count_attached_prompts(seed_pieces=3, rows=1, inline_media=1) == 1


async def _store_media_rows(memory: MemoryInterface) -> None:
    """Store media rows: text with images in two turns, images with a file, an objective with an image, and more."""
    text_and_image, images_only, objective_and_image, unsequenced = uuid4(), uuid4(), uuid4(), uuid4()

    def image(group: UUID, sequence: int, name: str = "picture.png", dataset_name: str = "media") -> SeedPrompt:
        return SeedPrompt(
            value=f"/tmp/{name}",
            data_type="image_path",
            prompt_group_id=group,
            sequence=sequence,
            dataset_name=dataset_name,
        )

    unnamed_group = uuid4()
    seeds = [
        SeedPrompt(value="describe it", dataset_name="media", prompt_group_id=text_and_image, sequence=0),
        image(text_and_image, 0),
        image(text_and_image, 1, "later.png"),
        image(images_only, 0, "a.png"),
        image(images_only, 0, "b.png"),
        SeedPrompt(
            value="/tmp/file.bin",
            data_type="binary_path",
            dataset_name="media",
            prompt_group_id=images_only,
            sequence=0,
        ),
        SeedObjective(value="goal", dataset_name="media", prompt_group_id=objective_and_image),
        image(objective_and_image, 0),
        SeedPrompt(value="no turn", dataset_name="media", prompt_group_id=unsequenced),
        image(unsequenced, 0),
        SeedPrompt(value="unnamed text", prompt_group_id=unnamed_group, sequence=0),
        image(unnamed_group, 0, dataset_name=""),
    ]
    for seed in seeds:
        seed.added_by = "tester"
    entries = [SeedEntry(entry=seed) for seed in seeds]
    # Legacy rows can store no sequence; a turn without one still matches its main prompt's.
    for entry in entries:
        if entry.prompt_group_id == unsequenced:
            entry.sequence = None
    # Stored directly: the media files don't exist, and only the stored rows matter here.
    async with await memory.get_session_async() as session:
        session.add_all(entries)
        await session.commit()


async def test_summary_leaves_media_shown_with_a_main_prompt_out_of_attached_prompts(
    sqlite_instance: MemoryInterface,
) -> None:
    """Media in the main prompt's turn show with the row; media elsewhere or beside an objective stay attached."""
    await _store_media_rows(sqlite_instance)

    media = await sqlite_instance.get_seed_dataset_summary_async(dataset_name="media")
    unnamed = await sqlite_instance.get_seed_dataset_summary_async(dataset_name=None)

    # Rows: text + its image (1 inline), two images + a file (1 inline), objective + image (0), text + image (1).
    assert (media.seed_group_count, media.seed_pieces, media.inline_media) == (4, 10, 3)
    assert media.attached_prompts == 3
    assert (unnamed.inline_media, unnamed.attached_prompts) == (1, 0)


async def _get_query_plans_async(memory: MemoryInterface, *, read: Awaitable[Any]) -> list[list[str]]:
    """Run a read and return the steps SQLite plans for each of its statements."""
    statements: list[tuple[str, Any]] = []

    def record(conn, cursor, statement, parameters, context, executemany):
        statements.append((statement, parameters))

    event.listen(Engine, "before_cursor_execute", record)
    try:
        await read
    finally:
        event.remove(Engine, "before_cursor_execute", record)
    async with await memory.get_session_async() as session:
        connection = await session.connection()
        return [
            [step[-1] for step in await connection.exec_driver_sql(f"EXPLAIN QUERY PLAN {statement}", parameters)]
            for statement, parameters in statements
        ]


async def test_summary_of_one_dataset_reads_no_other_seeds(sqlite_instance: MemoryInterface) -> None:
    await _store_media_rows(sqlite_instance)

    plans = await _get_query_plans_async(
        sqlite_instance, read=sqlite_instance.get_seed_dataset_summary_async(dataset_name="media")
    )

    steps = [step for plan in plans for step in plan]
    assert any("ix_SeedPromptEntries_dataset_name" in step for step in steps)
    assert not [step for step in steps if step.startswith("SCAN SeedPromptEntries")]


async def test_newest_objective_seed_group_read_finds_its_groups_in_one_pass(sqlite_instance: MemoryInterface) -> None:
    await _store_media_rows(sqlite_instance)

    plans = await _get_query_plans_async(
        sqlite_instance,
        read=sqlite_instance.get_newest_objective_seed_group_members_async(dataset_names=["media"]),
    )

    # The groups, then the newest one's members. Joining the groups to the seeds would read the dataset once per group.
    assert [sum("SeedPromptEntries" in step for step in plan) for plan in plans] == [1, 1]


async def test_looking_up_copied_seeds_does_not_read_their_whole_dataset(sqlite_instance: MemoryInterface) -> None:
    # Enough IDs that SQLite would rather read a whole dataset by name.
    seeds = [SeedPrompt(value=str(i), dataset_name="stored", prompt_group_id=uuid4()) for i in range(50)]
    await sqlite_instance.add_seeds_to_memory_async(seeds=seeds, added_by="tester")

    plans = await _get_query_plans_async(
        sqlite_instance,
        read=sqlite_instance._run_database_operation_async(
            sqlite_instance._get_copied_group_ids,
            seeds=seeds,
            stored_groups={seed.id: seed.prompt_group_id for seed in seeds},
            copy_unit=lambda member: (member.prompt_group_id, None),
        ),
    )

    # The name index would read the dataset again for every batch of IDs.
    assert [step for plan in plans for step in plan] == [
        "SEARCH SeedPromptEntries USING INDEX sqlite_autoindex_SeedPromptEntries_1 (id=?)"
    ]


async def test_summary_lists_authors_and_groups_in_the_order_seeds_were_added(sqlite_instance: MemoryInterface) -> None:
    """The earliest-added seeds' lists come first, then names not yet listed; lists added together sort by name."""
    first = datetime(2026, 11, 1, 12, tzinfo=UTC)

    def prompt(value: str, *, days: int, authors: list[str] | None, groups: list[str] | None = None) -> SeedPrompt:
        return SeedPrompt(
            value=value,
            dataset_name="papers",
            authors=authors,
            groups=groups,
            date_added=first + timedelta(days=days),
        )

    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            prompt("later", days=1, authors=["Mantas Mazeika", "Long Phan"], groups=["Center for AI Safety"]),
            prompt("earliest", days=0, authors=["Ada First"], groups=["Early Lab"]),
            prompt("no authors", days=1, authors=None),
            prompt("latest", days=2, authors=["Long Phan", "Xuwang Yin", " "], groups=["Center for AI Safety"]),
            prompt("tie b", days=3, authors=["Zoe Tie"]),
            prompt("tie a", days=3, authors=["Yan Tie"]),
            SeedPrompt(value="other dataset", dataset_name="other", authors=["Not Listed"]),
        ],
        added_by="tester",
    )

    summary = await sqlite_instance.get_seed_dataset_summary_async(dataset_name="papers")

    assert summary.authors == ("Ada First", "Mantas Mazeika", "Long Phan", "Xuwang Yin", "Yan Tie", "Zoe Tie")
    assert summary.groups == ("Early Lab", "Center for AI Safety")
    assert summary.first_added_at == first


async def test_catalog_summaries_leave_authors_and_first_added_unread(sqlite_instance: MemoryInterface) -> None:
    """Listing every dataset reads no authors, groups, or first added time, so the catalog keeps its cost."""
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedPrompt(value="one", dataset_name="papers", authors=["Ada First"], groups=["Early Lab"])],
        added_by="tester",
    )

    [listed] = await sqlite_instance.get_seed_dataset_summaries_async()

    assert (listed.authors, listed.groups, listed.first_added_at) == (None, None, None)


async def test_rows_attached_prompts_add_up_to_the_summary(sqlite_instance: MemoryInterface) -> None:
    """Each listed row's attached prompts, counted in Python, add up to the dataset's count from SQL."""
    await _store_turn_rows(sqlite_instance)
    await _store_media_rows(sqlite_instance)

    for listed in await sqlite_instance.get_seed_dataset_summaries_async():
        summary = await sqlite_instance.get_seed_dataset_summary_async(dataset_name=listed.dataset_name)
        rows, total, _ = await sqlite_instance.get_seed_group_page_async(
            dataset_names=[summary.dataset_name], limit=100
        )
        assert total == len(rows) == summary.seed_group_count
        row_counts = [SeedDatasetSummary.count_row_attached_prompts(seeds) for seeds in rows.values()]
        assert sum(row_counts) == summary.attached_prompts, summary.dataset_name
        mains = [SeedDatasetSummary.main_seed(seeds) for seeds in rows.values()]
        assert sum(main is not None and main.seed_type == "objective" for main in mains) == summary.objective_rows


async def test_summaries_read_category_lists_of_any_length(sqlite_instance: MemoryInterface) -> None:
    """Lists too long for SQL Server to compare by hash keep every category, even when they start alike."""
    shared = [f"category {position:04}" for position in range(400)]
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            SeedPrompt(value="one", dataset_name="long", harm_categories=[*shared, "only one"]),
            SeedPrompt(value="two", dataset_name="long", harm_categories=[*shared, "only two"]),
            SeedPrompt(value="three", dataset_name="long", harm_categories=["short"]),
        ],
        added_by="tester",
    )

    [summary] = await sqlite_instance.get_seed_dataset_summaries_async()

    assert (summary.seed_pieces, summary.seed_group_count) == (3, 3)
    assert summary.harm_categories == (*shared, "only one", "only two", "short")
    assert not summary.has_unlabeled_harm_categories


async def test_summaries_count_null_and_empty_names_as_one_dataset(sqlite_instance: MemoryInterface) -> None:
    """A group stored under both NULL and an empty name is one row of the dataset without a name."""
    group = uuid4()
    entries = [
        SeedEntry(entry=SeedObjective(value="goal", prompt_group_id=group, dataset_name=None, added_by="tester")),
        SeedEntry(entry=SeedPrompt(value="turn", prompt_group_id=group, dataset_name="", added_by="tester")),
        SeedEntry(entry=SeedPrompt(value="alone", dataset_name="", harm_categories=["harm"], added_by="tester")),
        SeedEntry(entry=SeedPrompt(value="named", dataset_name="named", added_by="tester")),
    ]
    async with await sqlite_instance.get_session_async() as session:
        session.add_all(entries)
        await session.commit()

    summaries = {summary.dataset_name: summary for summary in await sqlite_instance.get_seed_dataset_summaries_async()}

    assert set(summaries) == {None, "named"}
    unnamed = summaries[None]
    assert (unnamed.seed_pieces, unnamed.seed_group_count) == (3, 2)
    assert (unnamed.objectives, unnamed.objective_rows) == (1, 1)
    assert (unnamed.harm_categories, unnamed.has_unlabeled_harm_categories) == (("harm",), True)


async def test_summary_of_a_text_dataset_has_no_inline_media(sqlite_instance: MemoryInterface) -> None:
    """A dataset without media reports none without counting its rows' seeds, and a listing leaves them unknown."""
    await _store_turn_rows(sqlite_instance)

    with patch.object(type(sqlite_instance), "_seed_inline_media_counts", side_effect=AssertionError("Counted media")):
        summary = await sqlite_instance.get_seed_dataset_summary_async(dataset_name="rows")
        [listed] = await sqlite_instance.get_seed_dataset_summaries_async()

    assert (summary.inline_media, summary.attached_prompts) == (0, 4)
    assert (listed.inline_media, listed.attached_prompts) == (None, None)
