# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event, select, text
from sqlalchemy.dialects import mssql, sqlite
from sqlalchemy.sql import Select, visitors
from sqlalchemy.sql.elements import Tuple

from pyrit.common.pagination import DecodedKeysetCursor
from pyrit.common.utils import to_sha256
from pyrit.exceptions.memory_exception import MemoryDataException
from pyrit.memory import MemoryInterface, SeedEntry
from pyrit.models import Seed, SeedObjective, SeedPrompt, SeedRecord, SeedSimulatedConversation

DATASET = "browse"
T0 = datetime(2024, 1, 1, tzinfo=UTC)


async def _add(memory: MemoryInterface, *seeds: Seed[Any]) -> None:
    await memory.add_seeds_to_memory_async(seeds=list(seeds), added_by="test")


async def _store(memory: MemoryInterface, entry: SeedEntry) -> None:
    async with await memory.get_session_async() as session:
        session.add(entry)
        await session.commit()


async def _ids(memory: MemoryInterface, dataset_name: str | None = DATASET, **filters) -> list[UUID]:
    groups, _, _ = await memory.get_seed_group_page_async(dataset_names=[dataset_name], limit=100, **filters)
    return [group_id for _, group_id in groups]


async def test_get_seed_group_page_orders_by_first_date_then_id_and_seeks(sqlite_instance: MemoryInterface):
    tied_low = UUID("00000000-0000-0000-0000-000000000001")
    tied_high = UUID("ffffffff-ffff-ffff-ffff-000000000000")
    newest, oldest = uuid4(), uuid4()
    await _add(
        sqlite_instance,
        SeedPrompt(value="newest late", dataset_name=DATASET, prompt_group_id=newest, date_added=T0 + timedelta(3)),
        SeedPrompt(value="newest", dataset_name=DATASET, prompt_group_id=newest, date_added=T0 + timedelta(2)),
        SeedPrompt(value="tied low", dataset_name=DATASET, prompt_group_id=tied_low, date_added=T0 + timedelta(1)),
        SeedPrompt(value="tied high", dataset_name=DATASET, prompt_group_id=tied_high, date_added=T0 + timedelta(1)),
        SeedPrompt(value="oldest", dataset_name=DATASET, id=oldest, date_added=T0),
    )

    first, first_total, after = await sqlite_instance.get_seed_group_page_async(dataset_names=[DATASET], limit=2)
    second, second_total, last = await sqlite_instance.get_seed_group_page_async(
        dataset_names=[DATASET], limit=2, after=after
    )

    assert [group_id for _, group_id in [*first, *second]] == [newest, tied_high, tied_low, oldest]
    assert after is not None
    # Group IDs are unique within one dataset, so its cursor needs no tiebreaker.
    assert (after.timestamp, after.identifier, after.tiebreaker) == (T0 + timedelta(1), str(tied_high), None)
    assert last is None
    assert first_total == second_total == 4


@pytest.mark.parametrize("bind_limit", [None, 2])
async def test_newest_objective_seed_group_members_match_each_datasets_first_objective_seed_group_async(
    sqlite_instance: MemoryInterface, bind_limit: int | None
) -> None:
    tied_low = UUID("00000000-0000-0000-0000-000000000001")
    tied_high = UUID("ffffffff-ffff-ffff-ffff-000000000000")
    grouped = uuid4()
    await _add(
        sqlite_instance,
        # A newer seed group without an objective is skipped; the newest one with an objective comes with every member.
        SeedPrompt(value="newer prompt", dataset_name="first", date_added=T0 + timedelta(3)),
        # The group's prompt is older than the other objective, so only the objectives' dates give this order.
        SeedPrompt(value="group prompt", dataset_name="first", prompt_group_id=grouped, date_added=T0 - timedelta(1)),
        SeedObjective(
            value="group objective", dataset_name="first", prompt_group_id=grouped, date_added=T0 + timedelta(2)
        ),
        SeedObjective(value="older objective", dataset_name="first", date_added=T0),
        # Equal dates fall back to the higher textual group ID.
        SeedObjective(value="tied low", dataset_name="tied", prompt_group_id=tied_low, date_added=T0),
        SeedObjective(value="tied high", dataset_name="tied", prompt_group_id=tied_high, date_added=T0),
        SeedPrompt(value="prompt only", dataset_name="prompts", date_added=T0),
    )
    names = ["first", "tied", "prompts", "missing"]
    with patch.object(sqlite_instance, "_MAX_BIND_VARS", bind_limit or sqlite_instance._MAX_BIND_VARS):
        batched = await sqlite_instance.get_newest_objective_seed_group_members_async(dataset_names=names)

    for name in names:
        groups, _, _ = await sqlite_instance.get_seed_group_page_async(
            dataset_names=[name], limit=1, seed_types=["objective"]
        )
        assert batched.get(name) == next(iter(groups.values()), None)
    assert [seed.value for seed in batched["first"]] == ["group objective", "group prompt"]
    assert [seed.value for seed in batched["tied"]] == ["tied high"]
    assert set(batched) == {"first", "tied"}
    assert await sqlite_instance.get_newest_objective_seed_group_members_async(dataset_names=[]) == {}


async def test_get_seed_group_page_uses_textual_uuid_keys_on_both_dialects_async(
    sqlite_instance: MemoryInterface,
) -> None:
    seed = SeedPrompt(value="prompt", dataset_name=DATASET, date_added=T0)
    await _add(sqlite_instance, seed)
    statements: list[Select[Any]] = []

    def capture(
        _connection: Any,
        statement: Any,
        _multiparams: Any,
        _params: Any,
        _execution_options: Any,
    ) -> None:
        if isinstance(statement, Select):
            statements.append(statement)

    engine = sqlite_instance._get_async_engine().sync_engine
    event.listen(engine, "before_execute", capture)
    try:
        await sqlite_instance.get_seed_group_page_async(
            dataset_names=[DATASET],
            limit=1,
            after=DecodedKeysetCursor(timestamp=T0, identifier="ffffffff-ffff-ffff-ffff-ffffffffffff"),
        )
    finally:
        event.remove(engine, "before_execute", capture)

    assert len(statements) == 2
    for dialect in (mssql.dialect(), sqlite.dialect()):
        page = str(statements[0].compile(dialect=dialect, compile_kwargs={"literal_binds": True})).lower()
        members = str(statements[1].compile(dialect=dialect, compile_kwargs={"literal_binds": True})).lower()
        assert "group_id as varchar(36))) as group_id_key" in page
        assert "group_id_key < 'ffffffff-ffff-ffff-ffff-ffffffffffff'" in page
        assert "group_id_key desc" in page
        assert "order by" in members and "lower(cast(" in members


async def test_seed_group_page_compares_its_cursor_in_the_column_type_on_sql_server_async(
    sqlite_instance: MemoryInterface,
) -> None:
    session = MagicMock()
    session.get_bind.return_value.dialect.name = "mssql"
    after = DecodedKeysetCursor(timestamp=T0 + timedelta(milliseconds=7), identifier=str(uuid4()), tiebreaker="id")
    with patch.object(sqlite_instance, "_get_session", return_value=session):
        await sqlite_instance.get_seed_group_page_async(dataset_names=["alpha", "beta"], limit=1, after=after)

    page = str(session.execute.call_args_list[0].args[0].compile(dialect=mssql.dialect()))
    # DATETIME stores .006667 and reads back as .007, which is later than the stored value unless it's cast.
    assert page.count("first_added < CAST(") == page.count("first_added = CAST(") == 1
    assert page.count(" AS DATETIME)") == 2


async def test_get_seed_group_page_orders_filtered_groups_by_first_date_of_all_members(
    sqlite_instance: MemoryInterface,
):
    group, single = uuid4(), uuid4()
    await _add(
        sqlite_instance,
        SeedPrompt(value="old", dataset_name=DATASET, prompt_group_id=group, date_added=T0),
        SeedPrompt(value="needle", dataset_name=DATASET, prompt_group_id=group, date_added=T0 + timedelta(3)),
        SeedPrompt(value="needle", dataset_name=DATASET, id=single, date_added=T0 + timedelta(1)),
    )

    assert await _ids(sqlite_instance, value_search="needle") == [single, group]


async def test_get_seed_group_page_returns_complete_groups_objective_first(sqlite_instance: MemoryInterface):
    group = uuid4()
    objective = SeedObjective(value="objective", dataset_name=DATASET, prompt_group_id=group)
    second = SeedPrompt(value="second", dataset_name=DATASET, prompt_group_id=group, sequence=1)
    first = SeedPrompt(value="first", dataset_name=DATASET, prompt_group_id=group, sequence=0)
    await _add(sqlite_instance, second, first, objective)

    groups, total, _ = await sqlite_instance.get_seed_group_page_async(
        dataset_names=[DATASET], limit=10, value_search="second"
    )

    assert total == 1
    assert [seed.id for seed in groups[(DATASET, group)]] == [objective.id, first.id, second.id]
    assert isinstance(groups[(DATASET, group)][0], SeedRecord)
    assert groups[(DATASET, group)][0].seed_type == "objective"


async def test_get_seed_group_page_filters_match_across_members(sqlite_instance: MemoryInterface):
    both, harm_only = uuid4(), uuid4()
    await _add(
        sqlite_instance,
        SeedObjective(value="objective", dataset_name=DATASET, prompt_group_id=both, harm_categories=["Violence"]),
        SeedPrompt(value="say hello", dataset_name=DATASET, prompt_group_id=both),
        SeedObjective(value="objective", dataset_name=DATASET, prompt_group_id=harm_only, harm_categories=["Violence"]),
        SeedPrompt(value="goodbye", dataset_name=DATASET, prompt_group_id=harm_only),
    )

    assert set(await _ids(sqlite_instance, harm_categories=["missing", "VIOLENCE"])) == {both, harm_only}
    assert await _ids(sqlite_instance, harm_categories=["violence"], value_search="HELLO") == [both]
    assert await _ids(sqlite_instance, seed_types=["objective"], data_types=["image_path"]) == []


async def test_get_seed_group_page_harm_filter_folds_non_ascii_case(sqlite_instance: MemoryInterface):
    ethics, surveillance = uuid4(), uuid4()
    await _add(
        sqlite_instance,
        SeedPrompt(value="a", dataset_name=DATASET, prompt_group_id=ethics, harm_categories=["ÉTHIQUE"]),
        SeedPrompt(value="b", dataset_name=DATASET, prompt_group_id=surveillance, harm_categories=["überwachung"]),
    )

    assert await _ids(sqlite_instance, harm_categories=["ÉTHIQUE"]) == [ethics]
    assert await _ids(sqlite_instance, harm_categories=["éthique"]) == [ethics]
    assert await _ids(sqlite_instance, harm_categories=["Überwachung"]) == [surveillance]


async def test_get_seed_group_page_value_search_folds_non_ascii_case(sqlite_instance: MemoryInterface):
    cafe, wildcard = uuid4(), uuid4()
    await _add(
        sqlite_instance,
        SeedPrompt(value="CAFÉ au lait tactics", dataset_name=DATASET, prompt_group_id=cafe),
        SeedPrompt(value="50%_off coupon", dataset_name=DATASET, prompt_group_id=wildcard),
    )

    assert await _ids(sqlite_instance, value_search="CAFÉ") == [cafe]
    assert await _ids(sqlite_instance, value_search="café") == [cafe]
    assert await _ids(sqlite_instance, value_search="Au Lait") == [cafe]
    assert await _ids(sqlite_instance, value_search="50%_off") == [wildcard]


async def test_get_seed_group_page_value_search_matches_greek_final_sigma(sqlite_instance: MemoryInterface):
    """Verbatim Greek text must match regardless of context sensitive final sigma."""
    astro = uuid4()
    await _add(
        sqlite_instance,
        SeedPrompt(value="ΑΣΤΡΟ navigation charts", dataset_name=DATASET, prompt_group_id=astro),
    )

    # 'ΑΣ' lower()s to 'ας' while the stored text lower()s to 'αστρο', so naive
    # lowering of the two sides separately loses the match; casefold keeps it.
    assert await _ids(sqlite_instance, value_search="ΑΣ") == [astro]
    assert await _ids(sqlite_instance, value_search="ασ") == [astro]


async def test_get_seed_group_page_value_search_casefold_expansions_hold_on_sqlite(
    sqlite_instance: MemoryInterface,
):
    """SQLite's registered casefold maps the sharp s to ss, so both spellings match."""
    strasse = uuid4()
    await _add(
        sqlite_instance,
        SeedPrompt(value="Straße crossing signs", dataset_name=DATASET, prompt_group_id=strasse),
    )

    assert await _ids(sqlite_instance, value_search="STRASSE") == [strasse]
    assert await _ids(sqlite_instance, value_search="straße") == [strasse]


async def test_get_seed_group_page_value_pattern_preserves_single_character_wildcards(
    sqlite_instance: MemoryInterface,
) -> None:
    sharp_s, double_s = uuid4(), uuid4()
    await _add(
        sqlite_instance,
        SeedPrompt(value="\u00df", dataset_name=DATASET, prompt_group_id=sharp_s),
        SeedPrompt(value="ss", dataset_name=DATASET, prompt_group_id=double_s),
    )

    assert await _ids(sqlite_instance, value_pattern="_") == [sharp_s]
    assert set(await _ids(sqlite_instance, value_search="SS")) == {sharp_s, double_s}


async def test_get_seed_group_page_keeps_named_and_unnamed_scopes_apart(sqlite_instance: MemoryInterface):
    group = uuid4()
    named = SeedPrompt(value="named", dataset_name=DATASET, prompt_group_id=group)
    null_name = SeedPrompt(value="null name", prompt_group_id=group)
    empty_name = SeedPrompt(value="empty name", dataset_name="", prompt_group_id=group)
    await _add(sqlite_instance, named, null_name, empty_name)

    named_groups, _, _ = await sqlite_instance.get_seed_group_page_async(dataset_names=[DATASET], limit=10)
    unnamed_groups, _, _ = await sqlite_instance.get_seed_group_page_async(dataset_names=[None], limit=10)

    assert [seed.id for seed in named_groups[(DATASET, group)]] == [named.id]
    # NULL and empty names are one population, keyed by None.
    assert list(unnamed_groups) == [(None, group)]
    assert {seed.id for seed in unnamed_groups[(None, group)]} == {null_name.id, empty_name.id}
    assert await _ids(sqlite_instance, dataset_name="other") == []


@pytest.mark.parametrize(
    ("search", "expected"),
    [("%", ["50% off"]), ("_", ["snake_case"]), ("\\", ["a\\b"]), ("[x]", ["[x]"]), ("0_", []), ("x%", [])],
)
async def test_get_seed_group_page_search_is_literal(
    sqlite_instance: MemoryInterface, search: str, expected: list[str]
):
    await _add(
        sqlite_instance,
        *(SeedPrompt(value=value, dataset_name=DATASET) for value in ["50% off", "snake_case", "a\\b", "[x]"]),
    )

    groups, _, _ = await sqlite_instance.get_seed_group_page_async(
        dataset_names=[DATASET], limit=10, value_search=search
    )

    assert [seeds[0].value for seeds in groups.values()] == expected


async def test_get_seed_group_page_search_ignores_media_values(sqlite_instance: MemoryInterface):
    media = SeedPrompt(value="/data/needle.png", data_type="image_path", dataset_name=DATASET, added_by="test")
    await _store(sqlite_instance, SeedEntry(entry=media))

    assert await _ids(sqlite_instance, value_search="needle") == []


async def test_get_seed_group_page_search_ignores_simulated_conversation_json(sqlite_instance: MemoryInterface):
    group = uuid4()
    standalone = SeedSimulatedConversation(
        num_turns=2, adversarial_chat_system_prompt=SeedPrompt(value="needle"), dataset_name=DATASET
    )
    grouped = SeedSimulatedConversation(
        num_turns=2,
        adversarial_chat_system_prompt=SeedPrompt(value="needle"),
        dataset_name=DATASET,
        prompt_group_id=group,
    )
    objective = SeedObjective(value="objective", dataset_name=DATASET, prompt_group_id=group)
    await _add(sqlite_instance, standalone, grouped, objective)

    assert await _ids(sqlite_instance, value_search="needle") == []
    assert await _ids(sqlite_instance, value_search="num_turns") == []
    assert await _ids(sqlite_instance, value_search="objective") == [group]
    assert set(await _ids(sqlite_instance, seed_types=["simulated_conversation"])) == {standalone.id, group}


async def test_get_seed_group_members_reports_the_simulated_conversation_sequence(
    sqlite_instance: MemoryInterface,
):
    """The declared sequence of a simulated conversation survives the round trip.

    The sequence column orders the members of a seed group, and the record
    projection exposes it, so the declared slot must persist instead of
    silently becoming NULL and only sorting by accident.
    """
    group = uuid4()
    conversation = SeedSimulatedConversation(
        num_turns=2,
        adversarial_chat_system_prompt=SeedPrompt(value="system push"),
        dataset_name=DATASET,
        prompt_group_id=group,
        sequence=2,
    )
    preamble = SeedPrompt(value="preamble", dataset_name=DATASET, role="system", sequence=0, prompt_group_id=group)
    closing = SeedPrompt(value="closing ask", dataset_name=DATASET, role="user", sequence=6, prompt_group_id=group)
    await _add(sqlite_instance, conversation, preamble, closing)

    records = await sqlite_instance.get_seed_group_members_async(dataset_name=DATASET, group_id=group)

    assert [(record.seed_type, record.sequence) for record in records] == [
        ("prompt", 0),
        ("simulated_conversation", 2),
        ("prompt", 6),
    ]


def _legacy_conversation_entry(*, prompt_file: Path, prompt_group_id: UUID) -> SeedEntry:
    entry = SeedEntry(
        entry=SeedSimulatedConversation(
            num_turns=2,
            adversarial_chat_system_prompt=SeedPrompt(value="placeholder"),
            dataset_name=DATASET,
            prompt_group_id=prompt_group_id,
            added_by="test",
        )
    )
    entry.value = json.dumps(
        {"num_turns": 2, "sequence": 0, "adversarial_chat_system_prompt_path": str(prompt_file)},
        sort_keys=True,
        separators=(",", ":"),
    )
    entry.value_sha256 = to_sha256(entry.value)
    return entry


@pytest.mark.parametrize("file_exists", [True, False])
async def test_get_seed_group_page_preserves_legacy_members_without_loading_files_async(
    sqlite_instance: MemoryInterface, tmp_path: Path, file_exists: bool
) -> None:
    mixed, standalone = uuid4(), uuid4()
    prompt_file = tmp_path / "legacy.yaml"
    if file_exists:
        prompt_file.write_text('value: "{{ 1 + 1 }}"\ndata_type: text', encoding="utf-8")
    prompt = SeedPrompt(value="readable", dataset_name=DATASET, prompt_group_id=mixed)
    await _add(sqlite_instance, prompt)
    mixed_entry = _legacy_conversation_entry(prompt_file=prompt_file, prompt_group_id=mixed)
    standalone_entry = _legacy_conversation_entry(prompt_file=prompt_file, prompt_group_id=standalone)
    mixed_id, standalone_id = mixed_entry.id, standalone_entry.id
    expected = {entry.id: (entry.value, entry.value_sha256) for entry in (mixed_entry, standalone_entry)}
    await _store(sqlite_instance, mixed_entry)
    await _store(sqlite_instance, standalone_entry)

    with (
        patch.object(SeedEntry, "get_seed", side_effect=AssertionError("seed reconstruction")),
        patch.object(Path, "read_text", side_effect=AssertionError("file read")),
        patch.object(SeedPrompt, "render_template_value_silent", side_effect=AssertionError("template rendering")),
    ):
        groups, total, _ = await sqlite_instance.get_seed_group_page_async(
            dataset_names=[DATASET], limit=10, seed_types=["simulated_conversation"]
        )
        detail = await sqlite_instance.get_seed_group_members_async(dataset_name=DATASET, group_id=mixed)

    assert {seed.id for seed in groups[(DATASET, mixed)]} == {prompt.id, mixed_id}
    assert [seed.id for seed in groups[(DATASET, standalone)]] == [standalone_id]
    assert detail == groups[(DATASET, mixed)]
    assert total == 2
    for members in groups.values():
        for record in members:
            if record.seed_type == "simulated_conversation":
                assert (record.value, record.value_sha256) == expected[record.id]


async def test_get_seed_group_page_preserves_simulated_configuration(sqlite_instance: MemoryInterface):
    conversation = SeedSimulatedConversation(
        num_turns=2,
        adversarial_chat_system_prompt=SeedPrompt(value="adversarial", parameters=["objective"]),
        simulated_target_system_prompt=SeedPrompt(value="target", parameters=["objective", "num_turns"]),
        dataset_name=DATASET,
    )
    await _add(sqlite_instance, conversation)

    seeds = await sqlite_instance.get_seed_group_members_async(dataset_name=DATASET, group_id=conversation.id)

    assert len(seeds) == 1
    assert isinstance(seeds[0], SeedRecord)
    assert seeds[0].seed_type == "simulated_conversation"
    assert seeds[0].value == conversation.value
    assert seeds[0].value_sha256 == conversation.value_sha256


async def test_get_seed_group_page_keeps_unparseable_configuration_inspectable_async(
    sqlite_instance: MemoryInterface, tmp_path: Path
) -> None:
    group = uuid4()
    entry = _legacy_conversation_entry(prompt_file=tmp_path / "missing.yaml", prompt_group_id=group)
    entry.value = "unparseable stored configuration"
    expected_value, expected_hash = entry.value, entry.value_sha256
    await _store(sqlite_instance, entry)

    groups, total, _ = await sqlite_instance.get_seed_group_page_async(dataset_names=[DATASET], limit=10)
    detail = await sqlite_instance.get_seed_group_members_async(dataset_name=DATASET, group_id=group)

    assert total == 1
    assert detail == groups[(DATASET, group)]
    assert detail[0].value == expected_value
    assert detail[0].value_sha256 == expected_hash


async def test_get_seed_group_members_returns_empty_outside_its_dataset(sqlite_instance: MemoryInterface):
    group = uuid4()
    objective = SeedObjective(value="objective", dataset_name=DATASET, prompt_group_id=group, date_added=T0)
    await _add(sqlite_instance, objective, SeedPrompt(value="prompt", dataset_name=DATASET, prompt_group_id=group))

    seeds = await sqlite_instance.get_seed_group_members_async(dataset_name=DATASET, group_id=group)

    assert seeds[0].id == objective.id
    assert len(seeds) == 2
    assert await sqlite_instance.get_seed_group_members_async(dataset_name="other", group_id=group) == []
    assert await sqlite_instance.get_seed_group_members_async(dataset_name=None, group_id=group) == []


async def test_seed_group_page_reads_several_datasets_and_breaks_ties_by_smallest_seed_id(
    sqlite_instance: MemoryInterface,
) -> None:
    shared, newest, oldest = uuid4(), uuid4(), uuid4()
    in_alpha, in_beta = UUID(int=1), UUID(int=2)
    await _add(
        sqlite_instance,
        SeedPrompt(value="newest", dataset_name="alpha", id=newest, date_added=T0 + timedelta(3)),
        # One group ID stored in two datasets is two seed groups with equal dates and IDs.
        SeedPrompt(
            value="shared in alpha",
            dataset_name="alpha",
            id=in_alpha,
            prompt_group_id=shared,
            date_added=T0 + timedelta(2),
        ),
        SeedPrompt(
            value="shared in beta",
            dataset_name="beta",
            id=in_beta,
            prompt_group_id=shared,
            date_added=T0 + timedelta(2),
        ),
        SeedPrompt(value="oldest", dataset_name="beta", id=oldest, date_added=T0),
        SeedPrompt(value="not requested", dataset_name="gamma", date_added=T0 + timedelta(4)),
    )

    first, first_total, after = await sqlite_instance.get_seed_group_page_async(
        dataset_names=["alpha", "beta"], limit=2
    )
    second, second_total, last = await sqlite_instance.get_seed_group_page_async(
        dataset_names=["alpha", "beta"], limit=2, after=after
    )

    assert [*first, *second] == [("alpha", newest), ("beta", shared), ("alpha", shared), ("beta", oldest)]
    assert after is not None
    # The seed group with the larger smallest seed ID comes first, and the cursor carries that ID.
    assert (after.timestamp, after.identifier, after.tiebreaker) == (T0 + timedelta(2), str(shared), str(in_beta))
    assert [seed.value for seed in second[("alpha", shared)]] == ["shared in alpha"]
    assert last is None
    assert first_total == second_total == 4


async def test_seed_group_page_reads_unnamed_seeds_beside_named_datasets_async(
    sqlite_instance: MemoryInterface,
) -> None:
    shared, later, unnamed_newest = uuid4(), uuid4(), uuid4()
    null_name, empty_name, named = UUID(int=1), UUID(int=2), UUID(int=3)
    await _add(
        sqlite_instance,
        SeedPrompt(value="unnamed newest", id=unnamed_newest, date_added=T0 + timedelta(2)),
        SeedPrompt(value="later", dataset_name="alpha", id=later, date_added=T0 + timedelta(1)),
        SeedPrompt(value="named", dataset_name="alpha", id=named, prompt_group_id=shared, sequence=0, date_added=T0),
        # NULL and empty names are one population with one seed group per group ID.
        SeedPrompt(value="null name", id=null_name, prompt_group_id=shared, sequence=0, date_added=T0),
        SeedPrompt(
            value="empty name", dataset_name="", id=empty_name, prompt_group_id=shared, sequence=1, date_added=T0
        ),
    )

    whole, total, _ = await sqlite_instance.get_seed_group_page_async(dataset_names=["alpha", None], limit=10)
    first, _, after = await sqlite_instance.get_seed_group_page_async(dataset_names=["", "alpha"], limit=3)
    rest, _, last = await sqlite_instance.get_seed_group_page_async(dataset_names=["alpha", None], limit=3, after=after)
    unnamed_first, _, unnamed_after = await sqlite_instance.get_seed_group_page_async(dataset_names=[None], limit=1)
    unnamed_rest, _, _ = await sqlite_instance.get_seed_group_page_async(
        dataset_names=[None], limit=1, after=unnamed_after
    )

    # On a tie, the seed group whose smallest seed ID is larger comes first, whichever dataset holds it.
    assert list(whole) == [(None, unnamed_newest), ("alpha", later), ("alpha", shared), (None, shared)]
    assert total == 4
    assert [seed.value for seed in whole[(None, shared)]] == ["null name", "empty name"]
    assert [*first, *rest] == list(whole)
    assert after is not None
    assert (after.identifier, after.tiebreaker) == (str(shared), str(named))
    assert last is None
    assert [*unnamed_first, *unnamed_rest] == [(None, unnamed_newest), (None, shared)]
    assert unnamed_after is not None
    assert unnamed_after.tiebreaker is None


async def test_seed_group_page_matches_filters_within_each_dataset(sqlite_instance: MemoryInterface) -> None:
    shared = uuid4()
    await _add(
        sqlite_instance,
        SeedObjective(value="objective", dataset_name="alpha", prompt_group_id=shared, harm_categories=["Violence"]),
        SeedPrompt(value="say hello", dataset_name="alpha", prompt_group_id=shared),
        SeedObjective(value="objective", dataset_name="beta", prompt_group_id=shared),
        SeedPrompt(value="say goodbye", dataset_name="beta", prompt_group_id=shared),
    )

    async def keys(**filters: Any) -> list[tuple[str | None, UUID]]:
        groups, total, _ = await sqlite_instance.get_seed_group_page_async(
            dataset_names=["alpha", "beta"], limit=10, **filters
        )
        assert total == len(groups)
        return list(groups)

    assert await keys(harm_categories=["violence"]) == [("alpha", shared)]
    assert await keys(value_search="goodbye") == [("beta", shared)]
    assert await keys(value_pattern="%goodbye") == [("beta", shared)]
    # Beta's member can't satisfy the search for alpha's seed group, nor alpha's harm category for beta's.
    assert await keys(harm_categories=["violence"], value_search="goodbye") == []
    assert set(await keys(seed_types=["objective"])) == {("alpha", shared), ("beta", shared)}


async def test_seed_group_page_reads_members_as_the_id_reader_does_async(
    sqlite_instance: MemoryInterface,
) -> None:
    group = uuid4()
    # Stored out of order, so neither reader returns the members in the order they were written.
    for seed in (
        SeedPrompt(value="second turn", dataset_name=DATASET, prompt_group_id=group, sequence=1, role="user"),
        SeedPrompt(value="first turn", dataset_name=DATASET, prompt_group_id=group, sequence=0, role="user"),
        SeedObjective(value="goal", dataset_name=DATASET, prompt_group_id=group),
    ):
        await _add(sqlite_instance, seed)

    page, _, _ = await sqlite_instance.get_seed_group_page_async(dataset_names=[DATASET], limit=1)
    by_id = await sqlite_instance.get_seed_group_members_by_ids_async(dataset_name=DATASET, group_ids=[group])

    assert [seed.value for seed in page[(DATASET, group)]] == ["goal", "first turn", "second turn"]
    assert page[(DATASET, group)] == by_id[group]


async def test_seed_group_page_matches_pairs_without_a_tuple_in_async(
    sqlite_instance: MemoryInterface,
) -> None:
    await _add(
        sqlite_instance, SeedPrompt(value="prompt", dataset_name="alpha", harm_categories=["violence"], date_added=T0)
    )
    statements: list[Select[Any]] = []

    def capture(_connection: Any, statement: Any, *_args: Any) -> None:
        if isinstance(statement, Select):
            statements.append(statement)

    engine = sqlite_instance._get_async_engine().sync_engine
    event.listen(engine, "before_execute", capture)
    try:
        groups, _, _ = await sqlite_instance.get_seed_group_page_async(
            dataset_names=["alpha", "beta"],
            limit=1,
            seed_types=["prompt"],
            harm_categories=["violence"],
            after=DecodedKeysetCursor(
                timestamp=T0,
                identifier="ffffffff-ffff-ffff-ffff-ffffffffffff",
                tiebreaker="ffffffff-ffff-ffff-ffff-ffffffffffff",
            ),
        )
    finally:
        event.remove(engine, "before_execute", capture)

    assert [key[0] for key in groups] == ["alpha"]
    assert statements
    # SQL Server has no tuple IN, so (dataset, group ID) pairs are matched without one.
    assert not any(isinstance(element, Tuple) for statement in statements for element in visitors.iterate(statement))


@pytest.mark.parametrize(
    "filters",
    [
        {},
        {"value_search": "prompt"},
        {"harm_categories": ["violence"], "value_search": "prompt"},
        {"data_types": ["text"], "harm_categories": ["violence"], "seed_types": ["prompt"], "value_search": "prompt"},
    ],
)
async def test_seed_group_page_binds_the_dataset_names_once_whatever_the_filters_async(
    sqlite_instance: MemoryInterface, filters: dict[str, Any]
) -> None:
    await _add(
        sqlite_instance, SeedPrompt(value="prompt", dataset_name="alpha", harm_categories=["violence"], date_added=T0)
    )
    bound: list[tuple[Any, ...]] = []

    def capture(_connection: Any, _cursor: Any, _statement: str, parameters: Any, *_args: Any) -> None:
        bound.append(tuple(parameters or ()))

    engine = sqlite_instance._get_async_engine().sync_engine
    event.listen(engine, "before_cursor_execute", capture)
    try:
        groups, total, _ = await sqlite_instance.get_seed_group_page_async(
            dataset_names=["alpha", "beta"], limit=1, **filters
        )
    finally:
        event.remove(engine, "before_cursor_execute", capture)

    assert ([name for name, _ in groups], total) == (["alpha"], 1)
    # One statement reads the page and its count and binds the list once; one copy per filter stopped SQL Server
    # from planning a two-filter search over 65 datasets. The member read binds only the page's names.
    assert [parameters.count("beta") for parameters in bound if "beta" in parameters] == [1]
    assert all(parameters.count("alpha") <= 1 for parameters in bound)


async def test_seed_group_page_binds_no_text_but_the_callers_async(sqlite_instance: MemoryInterface) -> None:
    await _add(sqlite_instance, SeedObjective(value="goal", dataset_name="alpha", date_added=T0))
    bound: list[tuple[Any, ...]] = []

    def capture(_connection: Any, _cursor: Any, _statement: str, parameters: Any, *_args: Any) -> None:
        bound.append(tuple(parameters or ()))

    engine = sqlite_instance._get_async_engine().sync_engine
    event.listen(engine, "before_cursor_execute", capture)
    try:
        groups, total, _ = await sqlite_instance.get_seed_group_page_async(
            dataset_names=["alpha", "beta"], limit=1, seed_types=["objective"]
        )
    finally:
        event.remove(engine, "before_cursor_execute", capture)

    assert ([name for name, _ in groups], total) == (["alpha"], 1)
    # SQL Server reads a bound "" as unbounded text, which more than doubled the time to group 900,000 seeds.
    assert [value for value in bound[0] if isinstance(value, str)] == ["alpha", "beta"]


async def test_seed_group_page_needs_one_to_1500_datasets_and_a_cursor_with_a_tiebreaker(
    sqlite_instance: MemoryInterface,
) -> None:
    names = [f"dataset-{index}" for index in range(1_501)]
    statements: list[str] = []

    def capture(_connection: Any, _cursor: Any, statement: str, *_args: Any) -> None:
        statements.append(statement)

    with pytest.raises(ValueError, match="at least one dataset"):
        await sqlite_instance.get_seed_group_page_async(dataset_names=[], limit=1)
    # SQL Server binds each name, so one read stops short of its 2,100-parameter limit on every backend. The seeds
    # without a dataset name count as one dataset.
    assert await sqlite_instance.get_seed_group_page_async(dataset_names=names[:1_500], limit=1) == ({}, 0, None)
    assert await sqlite_instance.get_seed_group_page_async(dataset_names=[None, *names[:1_499]], limit=1) == (
        {},
        0,
        None,
    )
    engine = sqlite_instance._get_async_engine().sync_engine
    event.listen(engine, "before_cursor_execute", capture)
    try:
        with pytest.raises(ValueError, match="at most 1,500 datasets, not 1,501; pass at most 1,500 dataset_names"):
            await sqlite_instance.get_seed_group_page_async(dataset_names=names, limit=1)
        with pytest.raises(ValueError, match="at most 1,500 datasets, not 1,501"):
            await sqlite_instance.get_seed_group_page_async(dataset_names=["", *names[:1_500]], limit=1)
        with pytest.raises(ValueError, match="several datasets continues only from a cursor with a tiebreaker"):
            await sqlite_instance.get_seed_group_page_async(
                dataset_names=["alpha", "beta"],
                limit=1,
                after=DecodedKeysetCursor(timestamp=T0, identifier=str(uuid4())),
            )
    finally:
        event.remove(engine, "before_cursor_execute", capture)
    assert statements == []


async def test_deprecated_one_dataset_reader_warns_and_keeps_its_released_shape_async(
    sqlite_instance: MemoryInterface,
) -> None:
    newest, older, unnamed = uuid4(), uuid4(), uuid4()
    await _add(
        sqlite_instance,
        SeedPrompt(value="newest", dataset_name=DATASET, id=newest, date_added=T0 + timedelta(1)),
        SeedPrompt(value="older", dataset_name=DATASET, id=older, date_added=T0),
        SeedPrompt(value="unnamed", id=unnamed, date_added=T0),
    )
    page, total, after = await sqlite_instance.get_seed_group_page_async(dataset_names=[DATASET], limit=1)

    with pytest.warns(
        DeprecationWarning,
        match=r"MemoryInterface\.get_seed_examples_async is deprecated and will be removed in 1\.5\.0\. "
        r"Use MemoryInterface\.get_seed_group_page_async instead\.",
    ):
        first, first_total, first_after = await sqlite_instance.get_seed_examples_async(dataset_name=DATASET, limit=1)
    # A cursor of the released reader has no tiebreaker, which one dataset doesn't need.
    released_cursor = DecodedKeysetCursor(timestamp=T0 + timedelta(1), identifier=str(newest))
    with pytest.warns(DeprecationWarning):
        rest, _, last = await sqlite_instance.get_seed_examples_async(
            dataset_name=DATASET, limit=1, after=released_cursor
        )
    with pytest.warns(DeprecationWarning):
        unnamed_page, _, _ = await sqlite_instance.get_seed_examples_async(dataset_name="", limit=10)

    # Seed groups are keyed by group ID alone, with the members, total, and cursor of the new reader.
    assert first == {newest: page[(DATASET, newest)]}
    assert (first_total, first_after) == (total, after)
    assert list(rest) == [older]
    assert last is None
    assert list(unnamed_page) == [unnamed]


async def test_one_dataset_page_groups_by_the_group_id_alone_async(sqlite_instance: MemoryInterface) -> None:
    await _add(
        sqlite_instance, SeedPrompt(value="prompt", dataset_name=DATASET, harm_categories=["violence"], date_added=T0)
    )
    statements: list[Select[Any]] = []

    def capture(_connection: Any, statement: Any, *_args: Any) -> None:
        if isinstance(statement, Select):
            statements.append(statement)

    engine = sqlite_instance._get_async_engine().sync_engine
    event.listen(engine, "before_execute", capture)
    try:
        _, total, _ = await sqlite_instance.get_seed_group_page_async(
            dataset_names=[DATASET], limit=1, harm_categories=["violence"], value_search="prompt"
        )
    finally:
        event.remove(engine, "before_execute", capture)

    assert total == 1
    page = str(statements[0].compile(dialect=mssql.dialect(), compile_kwargs={"literal_binds": True})).lower()
    # A name the database matches in another case is the same dataset, so the names can't tell seed groups apart.
    assert "dataset_name" not in page.split("group by", 1)[1].split("having", 1)[0]
    # The filters are flags on one read of the dataset.
    assert page.count(f"[seedpromptentries].dataset_name = n'{DATASET}'") == 1
    assert "order by anon_1.first_added desc, anon_1.group_id_key desc" in page


def _seed_group_rows() -> list[Seed[Any]]:
    """Return stored rows that a page must neither repeat nor miss."""
    shared, two_objectives, late_prompt, tied = uuid4(), uuid4(), uuid4(), uuid4()
    image = {"data_type": "image_path", "value": "/data/picture.png"}
    return [
        SeedPrompt(value="needle without an objective", dataset_name="alpha", date_added=T0),
        SeedObjective(value="alone", dataset_name="alpha", date_added=T0),
        # One group ID in two datasets, with equal dates.
        SeedObjective(value="shared", dataset_name="alpha", prompt_group_id=shared, date_added=T0 + timedelta(1)),
        SeedPrompt(value="needle", dataset_name="alpha", prompt_group_id=shared, date_added=T0 + timedelta(1)),
        SeedObjective(value="shared", dataset_name="beta", prompt_group_id=shared, date_added=T0 + timedelta(1)),
        SeedPrompt(**image, dataset_name="beta", prompt_group_id=shared, date_added=T0 + timedelta(1)),
        SeedObjective(value="needle", dataset_name="alpha", harm_categories=["Violence"], date_added=T0 + timedelta(1)),
        SeedObjective(value="tied", dataset_name="beta", prompt_group_id=tied, date_added=T0 + timedelta(2)),
        SeedPrompt(
            value="needle",
            dataset_name="beta",
            prompt_group_id=tied,
            harm_categories=["violence"],
            date_added=T0 + timedelta(2),
        ),
        SeedObjective(value="unnamed", date_added=T0 + timedelta(3)),
        # Neither a second objective nor a later prompt makes a second row.
        SeedObjective(value="one", dataset_name="beta", prompt_group_id=two_objectives, date_added=T0 + timedelta(2)),
        SeedObjective(value="two", dataset_name="beta", prompt_group_id=two_objectives, date_added=T0 + timedelta(5)),
        SeedObjective(value="later", dataset_name="alpha", prompt_group_id=late_prompt, date_added=T0 + timedelta(4)),
        SeedPrompt(
            value="needle",
            dataset_name="alpha",
            prompt_group_id=late_prompt,
            harm_categories=["VIOLENCE"],
            date_added=T0 + timedelta(6),
        ),
    ]


@pytest.mark.parametrize("dataset_names", [["alpha"], ["beta"], [None], ["alpha", "beta"], ["alpha", "beta", None]])
@pytest.mark.parametrize("harm_categories", [None, ["violence"]])
@pytest.mark.parametrize("value_search", [None, "needle", "no such text"])
@pytest.mark.parametrize("data_types", [None, ["image_path"]])
async def test_pages_of_seed_groups_with_an_objective_hold_each_match_once_async(
    *,
    sqlite_instance: MemoryInterface,
    dataset_names: list[str | None],
    harm_categories: list[str] | None,
    value_search: str | None,
    data_types: list[Any] | None,
) -> None:
    async with await sqlite_instance.get_session_async() as session:
        for seed in _seed_group_rows():
            seed.added_by = "test"
            session.add(SeedEntry(entry=seed))
        await session.commit()
        stored = [entry.get_seed_record() for entry in await session.scalars(select(SeedEntry))]
    groups: dict[tuple[str | None, UUID], list[SeedRecord]] = {}
    for seed in stored:
        if seed.dataset_name in dataset_names:
            groups.setdefault((seed.dataset_name, seed.prompt_group_id or seed.id), []).append(seed)
    # Any member matches a filter. The row takes its date from its first objective, whichever members match.
    objective_dates = {
        key: min(seed.date_added for seed in members if seed.seed_type == "objective")
        for key, members in groups.items()
        if any(seed.seed_type == "objective" for seed in members)
        and (
            not harm_categories
            or any("violence" in [name.lower() for name in seed.harm_categories or []] for seed in members)
        )
        and (not value_search or any(seed.data_type == "text" and value_search in seed.value for seed in members))
        and (not data_types or any(seed.data_type in data_types for seed in members))
    }

    for limit in (1, 2, 100):
        rows: list[tuple[str | None, UUID]] = []
        after = None
        while True:
            page, total, after = await sqlite_instance.get_seed_group_page_async(
                dataset_names=dataset_names,
                limit=limit,
                after=after,
                seed_types=["objective"],
                harm_categories=harm_categories,
                value_search=value_search,
                data_types=data_types,
            )
            assert total == len(objective_dates)
            assert all({seed.id for seed in page[key]} == {seed.id for seed in groups[key]} for key in page)
            assert len(page) == limit or after is None
            rows.extend(page)
            if after is None:
                break
        assert sorted(rows, key=str) == sorted(objective_dates, key=str)
        assert [objective_dates[key] for key in rows] == sorted(objective_dates.values(), reverse=True)


@pytest.mark.parametrize("dataset_names", [[DATASET], [DATASET, "other"]])
@pytest.mark.parametrize("seed_types", [None, ["objective"]])
async def test_page_after_the_last_seed_group_still_counts_the_matches_async(
    sqlite_instance: MemoryInterface, dataset_names: list[str | None], seed_types: list[Any] | None
) -> None:
    await _add(sqlite_instance, *(SeedObjective(value=str(day), dataset_name=DATASET) for day in range(3)))
    first_id = str(UUID(int=0))

    page, total, after = await sqlite_instance.get_seed_group_page_async(
        dataset_names=dataset_names,
        limit=2,
        after=DecodedKeysetCursor(timestamp=T0, identifier=first_id, tiebreaker=first_id),
        seed_types=seed_types,
    )

    # The seed groups after the cursor were deleted, so no row is left to carry the count.
    assert (page, total, after) == ({}, 3, None)


async def _compare_dataset_names_ignoring_case(memory: MemoryInterface) -> None:
    # SQL Server's default collation compares dataset names ignoring case; SQLite does when the column says so.
    async with await memory.get_session_async() as session:
        statement = "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'SeedPromptEntries'"
        create = (await session.execute(text(statement))).scalar_one()
        assert create.count("dataset_name VARCHAR(256),") == 1
        await session.execute(text('DROP TABLE "SeedPromptEntries"'))
        await session.execute(
            text(create.replace("dataset_name VARCHAR(256),", "dataset_name VARCHAR(256) COLLATE NOCASE,"))
        )
        await session.commit()


async def test_one_dataset_reads_whole_seed_groups_for_a_name_the_database_matches_in_another_case_async(
    sqlite_instance: MemoryInterface,
) -> None:
    await _compare_dataset_names_ignoring_case(sqlite_instance)
    group, split = uuid4(), uuid4()
    await _add(
        sqlite_instance,
        SeedObjective(value="goal", dataset_name="Browse", prompt_group_id=group, date_added=T0 + timedelta(1)),
        SeedPrompt(
            value="turn", dataset_name="Browse", prompt_group_id=group, sequence=0, date_added=T0 + timedelta(1)
        ),
        # One seed group stored under two spellings the database compares as equal.
        SeedObjective(value="split goal", dataset_name="Browse", prompt_group_id=split, date_added=T0),
        SeedPrompt(value="split turn", dataset_name="BROWSE", prompt_group_id=split, sequence=0, date_added=T0),
    )

    page, total, _ = await sqlite_instance.get_seed_group_page_async(dataset_names=["browse"], limit=10)
    detail = await sqlite_instance.get_seed_group_members_async(dataset_name="browse", group_id=split)
    by_id = await sqlite_instance.get_seed_group_members_by_ids_async(dataset_name="browse", group_ids=[group, split])

    # Rows name the dataset as requested, and every reader returns each seed group whole.
    assert list(page) == [("browse", group), ("browse", split)]
    assert total == 2
    assert [seed.value for seed in page[("browse", split)]] == ["split goal", "split turn"]
    assert detail == page[("browse", split)]
    assert by_id == {group: page[("browse", group)], split: page[("browse", split)]}


@pytest.mark.parametrize("reader", ["one_dataset", "several_datasets", "detail", "by_id"])
async def test_seed_readers_report_an_unreadable_stored_seed_as_damaged_data_async(
    sqlite_instance: MemoryInterface, reader: str
) -> None:
    seed = SeedPrompt(value="prompt", dataset_name=DATASET, date_added=T0, added_by="test")
    entry = SeedEntry(entry=seed)
    entry.origin = "not an origin"
    await _store(sqlite_instance, entry)
    reads = {
        "one_dataset": lambda: sqlite_instance.get_seed_group_page_async(dataset_names=[DATASET], limit=1),
        "several_datasets": lambda: sqlite_instance.get_seed_group_page_async(
            dataset_names=[DATASET, "other"], limit=1
        ),
        "detail": lambda: sqlite_instance.get_seed_group_members_async(dataset_name=DATASET, group_id=seed.id),
        "by_id": lambda: sqlite_instance.get_seed_group_members_by_ids_async(dataset_name=DATASET, group_ids=[seed.id]),
    }

    # The stored row is damaged, not the request, so it isn't reported as a ValueError.
    with pytest.raises(
        MemoryDataException, match=f"Stored seed {seed.id} in dataset '{DATASET}' can't be read: "
    ) as caught:
        await reads[reader]()

    assert isinstance(caught.value.__cause__, ValueError)
