# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Seed old-layout rows before upgrading, on SQLite and disposable SQL Server."""

import contextlib
import copy
import datetime as dt
import importlib
import json
import logging
import logging.handlers
import os
import sys
import time
import uuid
from collections.abc import Generator, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import sqlalchemy as sa
from alembic import command
from sqlalchemy.orm import Session

from build_scripts.check_sqlserver_migrations import _temporary_database
from pyrit.memory import AttackResultEntry, AzureSQLMemory, MemoryInterface, SQLiteMemory
from pyrit.memory.alembic.versions import f2c6a8e0b419_nest_legacy_atomic_attack_identifiers as migration
from pyrit.memory.alembic.versions.ab8f2c1a9d07_pre_alembic_release_schema import _CustomUUID
from pyrit.memory.alembic.versions.e5f7a9c1b3d2_add_identifiers_tables import IdentifierGraphInserter
from pyrit.memory.attack_analytics import AttackAnalyticsReader
from pyrit.memory.memory_interface import _AttackResultQuery
from pyrit.memory.migration import (
    _make_config,
    _repair_legacy_attack_identifiers,
    check_schema_migrations,
    run_schema_migrations,
)
from pyrit.memory.query_control import QueryControl
from pyrit.models import (
    AtomicAttackIdentifier,
    AttackAnalyticsDimension,
    AttackAnalyticsQuery,
    AttackIdentifier,
    ComponentIdentifier,
    ConverterIdentifier,
    IdentifierFilter,
    IdentifierType,
    SeedIdentifier,
    TargetIdentifier,
)
from unit.async_utils import TEST_WATCHDOG_SECONDS


@pytest.mark.parametrize("with_converters", [False, True])
def test_nested_identifier_preserves_legacy_fields(with_converters: bool) -> None:
    attack = {"class_name": "LegacyAttack", "hash": "child-hash", "children": {}}
    if with_converters:
        attack["children"] = {
            "request_converters": [{"class_name": "RequestConverter", "custom": "retained"}],
            "response_converters": [{"class_name": "ResponseConverter"}],
        }
    document = {
        "hash": "old-hash",
        "eval_hash": "old-eval-hash",
        "class_name": "AtomicAttack",
        "custom": {"unicode": "caf\u00e9", "nested": [1, None]},
        "children": {"attack": attack, "seed_identifiers": [{"hash": "seed-hash"}]},
    }
    original = copy.deepcopy(document)
    actual = migration._nested_identifier(document=document)
    assert actual is not None
    assert document == original
    assert actual["custom"] == original["custom"]
    assert actual["class_name"] == "AtomicAttack"
    assert actual["children"]["seed_identifiers"] == original["children"]["seed_identifiers"]
    technique = actual["children"]["attack_technique"]
    assert technique["class_name"] == "AttackTechnique"
    assert technique["class_module"] == "pyrit.scenario.core.attack_technique"
    assert technique["children"]["attack"] == attack
    assert "attack" not in actual["children"]
    assert "hash" not in actual and "eval_hash" not in actual
    assert migration._nested_identifier(document=actual) is None


@pytest.mark.parametrize(
    "document",
    [
        None,
        [],
        123,
        "not-an-object",
        {},
        {"children": None},
        {"children": []},
        {"children": {"attack": None}},
        {"children": {"attack": []}},
        {"children": {"attack": {}, "attack_technique": "unsupported"}},
        {"children": {"attack": {}, "attack_technique": {"children": []}}},
        {"children": {"attack": {}, "attack_technique": {"children": {"attack": {"class_name": "Current"}}}}},
    ],
)
def test_nested_identifier_leaves_other_layouts_untouched(document: object) -> None:
    original = copy.deepcopy(document)
    assert migration._nested_identifier(document=document) is None
    assert document == original


def test_nested_identifier_preserves_existing_technique_fields() -> None:
    actual = migration._nested_identifier(
        document={
            "children": {
                "attack": {"class_name": "Legacy"},
                "attack_technique": {
                    "class_name": "CustomTechnique",
                    "hash": "stale",
                    "eval_hash": "stale",
                    "custom": True,
                    "children": {"technique_seeds": [{"hash": "seed"}]},
                },
            },
        }
    )
    assert actual is not None
    technique = actual["children"]["attack_technique"]
    assert technique == {
        "class_name": "CustomTechnique",
        "custom": True,
        "children": {"technique_seeds": [{"hash": "seed"}], "attack": {"class_name": "Legacy"}},
    }


@contextlib.contextmanager
def _disposable_engine(*, backend: str, sqlite_path: Path) -> Generator[sa.Engine, None, None]:
    """Yield an empty database: a SQLite file, or a temporary database on a disposable SQL Server."""
    if backend == "sqlserver":
        if not os.environ.get("PYRIT_TEST_SQLSERVER_URL"):
            pytest.skip("Requires a disposable SQL Server, not Azure production access")
        with _temporary_database() as engine:
            yield engine
        return
    engine = sa.create_engine(f"sqlite:///{sqlite_path}")
    # SQLite memory installs its Unicode fold functions on every connection it opens.
    SQLiteMemory._register_analytics_lower(engine=engine)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture(params=["sqlite", "sqlserver"])
def legacy_engine(request, tmp_path):
    with _disposable_engine(backend=request.param, sqlite_path=tmp_path / "legacy.sqlite") as engine:
        yield engine


def test_upgrade_normalizes_seeded_rows_and_clears_stale_hashes(legacy_engine) -> None:
    engine = legacy_engine
    legacy = {
        "class_name": "AtomicAttack",
        "custom": "retained",
        "children": {
            "attack": {
                "class_name": "LegacyAttack",
                "children": {
                    "request_converters": [{"class_name": "RequestConverter"}],
                    "response_converters": [{"class_name": "ResponseConverter"}],
                },
            },
            "seed_identifiers": [],
        },
    }
    plain = {"children": {"attack": {"class_name": "WithoutConverters"}}}
    current = {
        "hash": "c" * 64,
        "children": {"attack_technique": {"children": {"attack": {"class_name": "CurrentAttack"}}}},
    }
    mixed = copy.deepcopy(current)
    mixed["children"]["attack"] = {"class_name": "IgnoredLegacy"}
    hashed = copy.deepcopy(legacy)
    hashed["hash"] = "a" * 64
    hashed["eval_hash"] = "b" * 64
    documents = [legacy, plain, hashed, current, mixed, None, [], {"unrelated": "value"}]
    # More than one production-sized batch, with UUID ordering unrelated to insertion.
    documents.extend(copy.deepcopy(plain) for _ in range(501))
    surrogate = copy.deepcopy(plain)
    surrogate["prompt"] = "escaped \ud800 surrogate"
    documents.append(surrogate)
    with engine.begin() as connection:
        config = _make_config(connection=connection)
        command.upgrade(config, migration.down_revision)
        results = sa.Table(
            "AttackResultEntries",
            sa.MetaData(),
            sa.Column("id", _CustomUUID(), primary_key=True),
            sa.Column("atomic_attack_identifier", sa.JSON()),
            autoload_with=connection,
        )
        identifiers = sa.Table(
            "AtomicAttackIdentifiers", sa.MetaData(), sa.Column("identifier_json", sa.JSON()), autoload_with=connection
        )
        connection.execute(identifiers.insert().values(hash="a" * 64, identifier_json=hashed))
        ids = [uuid.uuid4() for _ in documents]
        for index, (result_id, document) in enumerate(zip(ids, documents, strict=True)):
            connection.execute(
                results.insert().values(
                    id=result_id,
                    conversation_id="migration-test",
                    objective="Synthetic objective",
                    outcome="success",
                    timestamp=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
                    executed_turns=0,
                    execution_time_ms=0,
                    atomic_attack_identifier=document,
                    atomic_attack_identifier_hash="a" * 64 if index in (2, 5) else None,
                )
            )
        # Include a genuine SQL NULL as well as the JSON null above.
        null_id = uuid.uuid4()
        connection.execute(
            results.insert().values(
                id=null_id,
                conversation_id="migration-test",
                objective="Synthetic objective",
                outcome="success",
                timestamp=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
                executed_turns=0,
                execution_time_ms=0,
                atomic_attack_identifier=sa.null(),
            )
        )
    with engine.begin() as connection:
        # Later revisions drop the inline column, so observe this revision's rewrite directly.
        config = _make_config(connection=connection)
        command.upgrade(config, migration.revision)
        command.upgrade(config, migration.revision)
        rows = {row.id: row for row in connection.execute(sa.select(results)).mappings()}
        for index, result_id in enumerate(ids):
            row = rows[result_id]
            actual = row.atomic_attack_identifier
            if index < 3 or index >= 8:
                assert "attack" not in actual["children"]
                assert (
                    actual["children"]["attack_technique"]["children"]["attack"]
                    == documents[index]["children"]["attack"]
                )
                assert actual["children"]["attack_technique"]["class_name"] == "AttackTechnique"
                if "prompt" in documents[index]:
                    assert actual["prompt"] == documents[index]["prompt"]
                assert "hash" not in actual and "eval_hash" not in actual
                if index in (0, 2):
                    assert actual["custom"] == "retained"
                    assert actual["children"]["seed_identifiers"] == []
                assert row.atomic_attack_identifier_hash is None
                assert row.resolved_atomic_attack_identifier_hash is None
            else:
                assert actual == documents[index]
        assert rows[null_id].atomic_attack_identifier is None
        assert rows[ids[5]].atomic_attack_identifier_hash == "a" * 64
        assert rows[ids[5]].resolved_atomic_attack_identifier_hash == "a" * 64
        assert rows[ids[3]].resolved_atomic_attack_identifier_hash == "c" * 64
        assert connection.execute(sa.select(identifiers.c.identifier_json)).scalar_one() == hashed
        before = {key: dict(value) for key, value in rows.items()}
        command.downgrade(config, migration.down_revision)
        command.upgrade(config, migration.revision)
        after = {row.id: dict(row) for row in connection.execute(sa.select(results)).mappings()}
        assert before == after
    run_schema_migrations(engine=engine)
    check_schema_migrations(engine=engine)


_INLINE = importlib.import_module("pyrit.memory.alembic.versions.4a7c2e9f1b36_drop_inline_atomic_attack_identifiers")
_SENTINEL_KEY = "__pyrit_legacy_unsupported_identifier__"
# Before the analytics revision, so ``run_schema_migrations``' repair of malformed JSON still applies.
_SEED_REVISION = "34a18645c7e9"


def _atomic(*, attack_class: str, converters: tuple[str, ...] = (), eval_hash: str | None = None) -> dict:
    identifier = AtomicAttackIdentifier.model_validate(
        {
            **AtomicAttackIdentifier.build(
                attack_identifier=AttackIdentifier(
                    class_name=attack_class,
                    class_module="tests",
                    objective_target=TargetIdentifier(class_name="Target", class_module="tests", model_name="model"),
                    request_converters=[
                        ConverterIdentifier(class_name=name, class_module="tests") for name in converters
                    ],
                )
            ).model_dump(),
            "seed_identifiers": [SeedIdentifier(class_name="SeedObjective", class_module="tests", value=attack_class)],
        }
    )
    return (identifier.with_eval_hash(eval_hash) if eval_hash else identifier).model_dump()


def _pre_v1_document() -> dict:
    """A never-linked pre-nesting row: the attack sits directly under the atomic identifier."""
    nested = _atomic(attack_class="LegacyAttack", converters=("LegacyConverter",))
    attack = nested["children"]["attack_technique"]["children"]["attack"]
    # The oldest releases named the class with ``__type__``.
    attack["__type__"] = attack.pop("class_name")
    return {
        "class_name": "AtomicAttack",
        "class_module": "pyrit.scenario.core.atomic_attack",
        "hash": "f" * 64,
        "eval_hash": "e" * 64,
        "pyrit_version": "0.9.0",
        "children": {
            "attack": nested["children"]["attack_technique"]["children"]["attack"],
            "seed_identifiers": nested["children"]["seed_identifiers"],
        },
    }


def _sentinel_hash(raw: str) -> str:
    return ComponentIdentifier.model_validate({_SENTINEL_KEY: raw}).hash


_UNLINKED = _atomic(attack_class="NestedAttack", converters=("NestedConverter",), eval_hash="1" * 64)
_LINKED_INLINE = _atomic(attack_class="CurrentAttack", eval_hash="2" * 64)
# Written by an older PyRIT whose evaluation rules gave the same content another hash.
_LINKED_STORED = _atomic(attack_class="CurrentAttack", eval_hash="9" * 64)
_OTHER = _atomic(attack_class="OtherAttack")
_DANGLING = _atomic(attack_class="DanglingAttack")
_EVAL_HASHES = ("1" * 64, "2" * 64, "9" * 64, "e" * 64)
_WITH_CONVERTERS = {"pre_v1", "unlinked", "unlinked_copy"}
_UNSUPPORTED = {"malformed", "array", "json_null", "empty", "sql_null"}


def _inline_values(*, dialect: str) -> dict[str, tuple[str | None, str | None]]:
    """Each seeded result's inline JSON and identifier link, by name."""
    values: dict[str, tuple[str | None, str | None]] = {
        "pre_v1": (json.dumps(_pre_v1_document()), None),
        "unlinked": (json.dumps(_UNLINKED), None),
        "unlinked_copy": (json.dumps(_UNLINKED), None),
        "linked": (json.dumps(_LINKED_INLINE), _LINKED_STORED["hash"]),
        # Linked rows whose inline JSON records other content, or nothing.
        "other_content": (json.dumps(_OTHER), _LINKED_STORED["hash"]),
        "cleared": (None, _LINKED_STORED["hash"]),
        "malformed": ("not json {", None),
        "array": ("[1, 2]", None),
        "json_null": ("null", None),
        "empty": ("{}", None),
        "sql_null": (None, None),
    }
    if dialect == "sqlite":
        # Only SQLite can hold a link to a missing identifier row; SQL Server enforces the foreign key.
        values["dangling"] = (json.dumps(_DANGLING), "d" * 64)
    return values


def _expected_links(*, names: Iterable[str]) -> dict[str, str | None]:
    links = {
        "pre_v1": ComponentIdentifier.model_validate(migration._nested_identifier(document=_pre_v1_document())).hash,
        "unlinked": _UNLINKED["hash"],
        "unlinked_copy": _UNLINKED["hash"],
        "linked": _LINKED_STORED["hash"],
        "other_content": _LINKED_STORED["hash"],
        "cleared": _LINKED_STORED["hash"],
        "malformed": _sentinel_hash("not json {"),
        "array": _sentinel_hash("[1, 2]"),
        "dangling": _DANGLING["hash"],
    }
    return {name: links.get(name) for name in names}


def _seed_inline_rows(*, connection: sa.Connection) -> dict[str, uuid.UUID]:
    """
    Seed every kind of stored inline value, then upgrade to the last revision with the inline column.

    Returns:
        dict[str, uuid.UUID]: The seeded result IDs by name.
    """
    config = _make_config(connection=connection)
    command.upgrade(config, _SEED_REVISION)
    IdentifierGraphInserter(bind=connection).insert_atomic_attack(_LINKED_STORED)
    results = sa.Table(
        "AttackResultEntries",
        sa.MetaData(),
        sa.Column("id", _CustomUUID(), primary_key=True),
        sa.Column("atomic_attack_identifier", sa.UnicodeText()),
        autoload_with=connection,
    )
    ids = {}
    for name, (raw, link) in _inline_values(dialect=connection.dialect.name).items():
        ids[name] = uuid.uuid4()
        connection.execute(
            results.insert().values(
                id=ids[name],
                conversation_id=f"conversation-{name}",
                objective="Synthetic objective",
                outcome="success",
                timestamp=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
                executed_turns=0,
                execution_time_ms=0,
                atomic_attack_identifier=raw,
                atomic_attack_identifier_hash=link,
            )
        )
    _repair_legacy_attack_identifiers(connection=connection, table_names=set(sa.inspect(connection).get_table_names()))
    command.upgrade(config, _INLINE.down_revision)
    return ids


def _old_eval_hash_matches(connection: sa.Connection, eval_hash: str) -> set[uuid.UUID]:
    """The inline-JSON condition ``get_attack_results`` used for evaluation hashes before the column drop."""
    if connection.dialect.name == "mssql":
        condition = "ISJSON(atomic_attack_identifier) = 1 AND JSON_VALUE(atomic_attack_identifier, '$.eval_hash') = :h"
    else:
        condition = "json_extract(atomic_attack_identifier, '$.eval_hash') = :h"
    rows = connection.execute(sa.text(f'SELECT id FROM "AttackResultEntries" WHERE {condition}'), {"h": eval_hash})
    return {uuid.UUID(str(row.id)) for row in rows}


def _result_values(*, connection: sa.Connection, ids: dict[str, uuid.UUID], column: str) -> dict[str, Any]:
    rows = connection.execute(sa.text(f'SELECT id, {column} FROM "AttackResultEntries"'))
    by_id = {uuid.UUID(str(result_id)): value for result_id, value in rows}
    return {name: by_id[result_id] for name, result_id in ids.items()}


def _stored_identifiers(*, connection: sa.Connection) -> dict[str, Any]:
    table = sa.Table(
        "AtomicAttackIdentifiers", sa.MetaData(), sa.Column("identifier_json", sa.JSON()), autoload_with=connection
    )
    return {row.hash: row.identifier_json for row in connection.execute(sa.select(table))}


@contextlib.contextmanager
def _captured_logs() -> Generator[list[logging.LogRecord], None, None]:
    """Capture INFO logs for a fixture shared across tests, which caplog's per-test capture cannot serve."""
    handler = logging.handlers.BufferingHandler(capacity=sys.maxsize)
    root = logging.getLogger()
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        yield handler.buffer
    finally:
        root.removeHandler(handler)
        root.setLevel(level)


@dataclass(frozen=True)
class _Migrated:
    """A database upgraded through the inline drop, and what its tests compare against."""

    engine: sa.Engine
    ids: dict[str, uuid.UUID]
    # The results each evaluation hash matched in the inline JSON before the drop, by name.
    before: dict[str, set[str]]
    log: tuple[str, ...]

    def names(self, result_ids: Iterable[Any]) -> list[str]:
        by_id = {result_id: name for name, result_id in self.ids.items()}
        return [by_id[uuid.UUID(str(result_id))] for result_id in result_ids]


@pytest.fixture(scope="module", params=["sqlite", "sqlserver"])
def migrated(request, tmp_path_factory) -> Iterator[_Migrated]:
    """Seed every kind of inline value and upgrade through the drop once; the tests only read the result."""
    sqlite_path = tmp_path_factory.mktemp("inline") / "migrated.sqlite"
    with _disposable_engine(backend=request.param, sqlite_path=sqlite_path) as engine:
        with engine.begin() as connection:
            ids = _seed_inline_rows(connection=connection)
            by_id = {result_id: name for name, result_id in ids.items()}
            before = {
                eval_hash: {by_id[result_id] for result_id in _old_eval_hash_matches(connection, eval_hash)}
                for eval_hash in _EVAL_HASHES
            }
            with _captured_logs() as records:
                command.upgrade(_make_config(connection=connection), "head")
        yield _Migrated(engine=engine, ids=ids, before=before, log=tuple(record.getMessage() for record in records))


def test_inline_drop_removes_the_inline_column_and_its_lookup(migrated: _Migrated) -> None:
    with migrated.engine.connect() as connection:
        columns = {column["name"] for column in sa.inspect(connection).get_columns("AttackResultEntries")}
    assert not {"atomic_attack_identifier", "resolved_atomic_attack_identifier_hash"} & columns
    check_schema_migrations(engine=migrated.engine)


def test_inline_drop_links_every_result_to_its_identifier_row(migrated: _Migrated) -> None:
    with migrated.engine.connect() as connection:
        links = _result_values(connection=connection, ids=migrated.ids, column="atomic_attack_identifier_hash")
    assert links == _expected_links(names=migrated.ids)


def test_inline_drop_stores_unparseable_values_as_sentinel_rows(migrated: _Migrated) -> None:
    with migrated.engine.connect() as connection:
        stored = _stored_identifiers(connection=connection)
    assert stored[_sentinel_hash("not json {")] == {_SENTINEL_KEY: "not json {"}
    assert stored[_sentinel_hash("[1, 2]")] == {_SENTINEL_KEY: "[1, 2]"}


def test_inline_drop_builds_the_identifier_chain_for_pre_v1_rows(migrated: _Migrated) -> None:
    with migrated.engine.connect() as connection:
        attack_class = connection.execute(
            sa.text(
                'SELECT attack.class_name FROM "AtomicAttackIdentifiers" atomic '
                'JOIN "AttackTechniqueIdentifiers" technique '
                "ON technique.hash = atomic.attack_technique_identifier_hash "
                'JOIN "AttackIdentifiers" attack ON attack.hash = technique.attack_identifier_hash '
                "WHERE atomic.hash = :h"
            ),
            {"h": _expected_links(names=["pre_v1"])["pre_v1"]},
        ).scalar_one()
    assert attack_class == "LegacyAttack"


def test_inline_drop_keeps_each_results_evaluation_hash(migrated: _Migrated) -> None:
    with migrated.engine.connect() as connection:
        eval_hashes = _result_values(connection=connection, ids=migrated.ids, column="atomic_attack_eval_hash")
        stored = _stored_identifiers(connection=connection)
    # The nesting migration dropped the pre-v1 row's stale evaluation hash.
    expected = {"unlinked": "1" * 64, "unlinked_copy": "1" * 64, "linked": "2" * 64}
    assert eval_hashes == {name: expected.get(name) for name in migrated.ids}
    # The shared identifier row keeps the hash of the release that wrote it first.
    assert stored[_LINKED_STORED["hash"]]["eval_hash"] == "9" * 64


def test_inline_drop_logs_what_it_linked(migrated: _Migrated) -> None:
    if migrated.engine.dialect.name == "sqlite":
        linked = "Linked 6 attack result(s) to 3 inline atomic attack identifier(s); 2 value(s) recorded no identifier."
    else:
        # No dangling link, and the startup repair already stored the JSON null as SQL NULL.
        linked = "Linked 5 attack result(s) to 2 inline atomic attack identifier(s); 1 value(s) recorded no identifier."
    assert linked in migrated.log
    assert (
        "Preserved 2 unsupported inline atomic attack identifier value(s) as sentinel identifier rows."
    ) in migrated.log


def test_inline_drop_warns_about_links_their_json_does_not_record(migrated: _Migrated) -> None:
    # Counts other_content and cleared, not linked, whose JSON differs only in its evaluation hash.
    assert (
        "2 attack result(s) link an atomic attack identifier their inline JSON does not record; "
        "they now read the linked identifier."
    ) in migrated.log


def _memory_on(connection: sa.Connection) -> MemoryInterface:
    """A memory of the connection's dialect whose sessions run on the connection."""
    memory_class = AzureSQLMemory if connection.dialect.name == "mssql" else SQLiteMemory
    memory = memory_class.__new__(memory_class)
    memory._get_session = lambda: Session(bind=connection)
    return memory


def _matching(migrated: _Migrated, **filters: Any) -> set[str]:
    """Names of the results the memory's attack-result conditions select."""
    with migrated.engine.connect() as connection:
        conditions = _memory_on(connection)._build_attack_result_conditions(query=_AttackResultQuery(**filters))
        result_ids = connection.execute(sa.select(AttackResultEntry.id).where(*conditions)).scalars()
        return set(migrated.names(result_ids))


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({"attack_classes": ["LegacyAttack"]}, {"pre_v1"}),
        ({"attack_classes": ["CurrentAttack"]}, {"linked", "other_content", "cleared"}),
        ({"converter_classes": ["LegacyConverter"]}, {"pre_v1"}),
        ({"converter_classes": ["NestedConverter"]}, {"unlinked", "unlinked_copy"}),
        ({"has_converters": True}, _WITH_CONVERTERS),
    ],
)
def test_migrated_results_match_identifier_filters(
    migrated: _Migrated, filters: dict[str, Any], expected: set[str]
) -> None:
    assert _matching(migrated, **filters) == expected


def test_migrated_results_without_converters_match_an_empty_converter_filter(migrated: _Migrated) -> None:
    assert _matching(migrated, converter_classes=[]) == set(migrated.ids) - _WITH_CONVERTERS


@pytest.mark.parametrize("filter_kind", ["eval_hashes", "identifier_filter"])
def test_migrated_results_match_the_evaluation_hash_they_were_written_with(
    migrated: _Migrated, filter_kind: str
) -> None:
    # The linked row shares an identifier row stamped with another evaluation hash.
    assert migrated.before["2" * 64] == {"linked"} and not migrated.before["9" * 64]
    for eval_hash, expected in migrated.before.items():
        if filter_kind == "eval_hashes":
            filters: dict[str, Any] = {"atomic_attack_eval_hashes": [eval_hash]}
        else:
            # Cached-result reuse filters the same hash through a generic identifier filter.
            by_filter = IdentifierFilter(
                identifier_type=IdentifierType.ATTACK, property_path="$.eval_hash", value=eval_hash
            )
            filters = {"identifier_filters": [by_filter]}
        assert _matching(migrated, **filters) == expected


def test_migrated_results_fill_the_option_lists(migrated: _Migrated) -> None:
    attack_classes = {"CurrentAttack", "LegacyAttack", "NestedAttack"}
    if "dangling" in migrated.ids:
        attack_classes.add("DanglingAttack")
    with migrated.engine.connect() as connection:
        memory = _memory_on(connection)
        assert memory._execute_get_unique_attack_class_names() == sorted(attack_classes)
        assert memory._execute_get_unique_converter_class_names() == ["LegacyConverter", "NestedConverter"]


def test_migrated_results_keep_their_seed_keys(migrated: _Migrated) -> None:
    documents = {
        "pre_v1": _pre_v1_document(),
        "unlinked": _UNLINKED,
        "unlinked_copy": _UNLINKED,
        "linked": _LINKED_STORED,
        "other_content": _LINKED_STORED,
        "cleared": _LINKED_STORED,
        "dangling": _DANGLING,
    }
    with migrated.engine.connect() as connection:
        seed_key = _memory_on(connection)._get_scenario_attempt_unit_expressions()[3]
        rows = connection.execute(sa.select(AttackResultEntry.id, seed_key)).all()
    keys = dict(zip(migrated.names(row[0] for row in rows), (row[1] for row in rows), strict=True))
    assert keys == {
        name: documents[name]["children"]["seed_identifiers"][0]["hash"] if name in documents else None
        for name in migrated.ids
    }


def test_migrated_results_read_their_identifiers(migrated: _Migrated) -> None:
    with Session(bind=migrated.engine) as session:
        entries = session.scalars(sa.select(AttackResultEntry)).all()
        results = dict(
            zip(
                migrated.names(entry.id for entry in entries),
                (entry.get_attack_result() for entry in entries),
                strict=True,
            )
        )
    legacy = results["pre_v1"].get_attack_strategy_identifier()
    assert legacy is not None and legacy.class_name == "LegacyAttack"
    assert {name for name, result in results.items() if result.atomic_attack_identifier is None} == _UNSUPPORTED


def test_migrated_projections_carry_each_results_evaluation_hash(migrated: _Migrated) -> None:
    with migrated.engine.connect() as connection:
        rows = connection.execute(MemoryInterface._scenario_attack_result_delta_statement()).mappings().all()
    identifiers = dict(
        zip(
            migrated.names(row["id"] for row in rows),
            (MemoryInterface._row_atomic_attack_identifier(row) for row in rows),
            strict=True,
        )
    )
    assert identifiers["linked"] is not None
    assert (identifiers["linked"].hash, identifiers["linked"].eval_hash) == (_LINKED_STORED["hash"], "2" * 64)
    assert {name for name, identifier in identifiers.items() if identifier is None} == _UNSUPPORTED


async def test_migrated_results_group_by_attack_type(migrated: _Migrated) -> None:
    if migrated.engine.dialect.name != "sqlite":
        pytest.skip("The analytics reader needs a full memory instance, which this test builds only for SQLite")
    memory = SQLiteMemory.__new__(SQLiteMemory)
    with patch.object(memory, "cleanup"):
        memory.__init__(db_path=migrated.engine.url.database, skip_schema_migration=True)
    try:
        report = await AttackAnalyticsReader(memory=memory).report_async(
            query=AttackAnalyticsQuery(group_by=AttackAnalyticsDimension(name="attack_type")),
            control=QueryControl(deadline=time.monotonic() + TEST_WATCHDOG_SECONDS),
        )
    finally:
        await memory.dispose_engine_async()
    counts = {group.option.key.value: group.counts for group in report.groups}
    assert counts["legacyattack"] == {"success": 1}
    assert counts["currentattack"] == {"success": 3}


def test_inline_drop_downgrade_restores_inline_identifiers(legacy_engine) -> None:
    columns = ("atomic_attack_identifier_hash", "atomic_attack_eval_hash")
    with legacy_engine.begin() as connection:
        ids = _seed_inline_rows(connection=connection)
        config = _make_config(connection=connection)
        command.upgrade(config, "head")
        upgraded = {column: _result_values(connection=connection, ids=ids, column=column) for column in columns}
        command.downgrade(config, _INLINE.down_revision)
        restored = _result_values(connection=connection, ids=ids, column="atomic_attack_identifier")
        resolved = _result_values(connection=connection, ids=ids, column="resolved_atomic_attack_identifier_hash")
        command.upgrade(config, "head")
        again = {column: _result_values(connection=connection, ids=ids, column=column) for column in columns}
    check_schema_migrations(engine=legacy_engine)
    assert json.loads(restored["linked"]) == _LINKED_STORED | {"eval_hash": "2" * 64}
    assert json.loads(restored["unlinked"]) == _UNLINKED
    assert json.loads(restored["malformed"]) == {_SENTINEL_KEY: "not json {"}
    assert restored["sql_null"] is None
    assert resolved["pre_v1"] == _expected_links(names=["pre_v1"])["pre_v1"]
    assert again == upgraded


@pytest.mark.parametrize("document", [None, {}, {_SENTINEL_KEY: "[]"}], ids=["sql-null", "empty", "sentinel"])
def test_projected_rows_read_no_identifier_from_unsupported_values(document) -> None:
    row = {"atomic_attack_identifier": document, "atomic_attack_eval_hash": None}
    assert MemoryInterface._row_atomic_attack_identifier(row) is None


def test_projected_rows_keep_the_evaluation_hash_they_were_written_with() -> None:
    document = _atomic(attack_class="CurrentAttack", eval_hash="9" * 64)
    identifier = MemoryInterface._row_atomic_attack_identifier(
        {"atomic_attack_identifier": document, "atomic_attack_eval_hash": "2" * 64}
    )
    assert identifier is not None
    assert (identifier.hash, identifier.eval_hash) == (document["hash"], "2" * 64)
