# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Store component identifiers only in the identifier tables.

Since v1.0 every domain row links its component identifier by content hash and also keeps a
copy of it inline. This revision links the rows the v1.0 backfill left unlinked, stores each
value it cannot link in an identifier row of its own, reports the counts, and then drops the
inline columns. Upgrade a deployment's database before deploying code from this revision.

* ``ScoreEntries.scorer_class_identifier``: scores link ``ScorerIdentifiers`` through
  ``scorer_identifier_hash``. The eval hash each score was written with moves to
  ``scorer_eval_hash``, because one identifier row serves scores that PyRIT versions with
  different evaluation rules wrote.
* ``ObservationEntries.source_identifier``: observations link the new
  ``ObservationSourceIdentifiers`` table through ``source_identifier_hash``, which every
  observation must have. No filter reads a per-observation stamp from the source identifier.
* ``Conversations.target_identifier``: conversations link ``TargetIdentifiers`` through
  ``target_identifier_hash``. Targets carry no eval hash, and the version that wrote each
  conversation stays in ``Conversations.pyrit_version``, which takes the inline target's version
  where the ``b2f4c6a8d1e3`` backfill left it NULL.
* ``PromptMemoryEntries.converter_identifiers``: each message piece links its converters in
  ``ConverterIdentifiers``, in the order it applied them, through ``PromptConverterIdentifiers``.
  The v1.0 backfill skipped converters it could not read and numbered the rest without them, so
  every list whose links differ from it is linked again. Converters carry no eval hash, and the
  version that wrote each piece stays in ``PromptMemoryEntries.pyrit_version``.
* ``ScenarioResultEntries.scenario_identifier``, ``objective_target_identifier``, and
  ``objective_scorer_identifier``: scenario results link ``ScenarioIdentifiers`` through
  ``scenario_identifier_hash``, and their objective target and scorer through the new
  ``objective_target_identifier_hash`` and ``objective_scorer_identifier_hash``. Since v1.0 those two are
  the scenario identifier's children, but results written before v1.0 record them nowhere else. The
  scorer's eval hash moves to ``objective_scorer_eval_hash``, as it does for scores. Readers recompute
  the scenario's own eval hash and no filter reads it, so it is not kept per result.

Revision ID: b8e2d4f6a0c3
Revises: 4a7c2e9f1b36
Create Date: 2026-12-11 12:00:00.000000
"""

import hashlib
import importlib
import json
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import sqlalchemy as sa
from alembic import op

from pyrit.memory.memory_models import LEGACY_PYRIT_VERSION

# revision identifiers, used by Alembic.
revision: str = "b8e2d4f6a0c3"
down_revision: str | None = "4a7c2e9f1b36"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# The v1.0 revision owns the frozen identifier graph inserter and the staged link update, so the
# rows it left unlinked are linked the same way it linked the others.
_V1_IDENTIFIERS = importlib.import_module("pyrit.memory.alembic.versions.e5f7a9c1b3d2_add_identifiers_tables")
# The observations revision owns the SQLite triggers that protect observation evidence.
_OBSERVATIONS = importlib.import_module("pyrit.memory.alembic.versions.2c4e6a8b0d1f_add_observations")

#: Wraps an inline value no identifier model can read, as ``pyrit.memory.migration`` does for attack
#: identifiers. A link to an identifier row holding only this key reads as no identifier where the owning
#: model allows none and raises where it needs one. The downgrade restores the wrapper inline.
_UNSUPPORTED_IDENTIFIER_KEY = "__pyrit_legacy_unsupported_identifier__"
_UNREADABLE = object()
_OBSERVATION_SOURCE_FOREIGN_KEY = "fk_observation_entries_source_identifier_hash"
#: Bounds each page the downgrade reads, and each statement that lists row ids below SQL Server's 2,100 parameters.
_BATCH_SIZE = 500
#: How many row ids an error names.
_REPORTED_ROWS = 10


@dataclass(frozen=True)
class _InlineIdentifier:
    """An inline identifier JSON column and the content-hash link that replaces it."""

    table: str
    id_column: str
    column: str
    hash_column: str
    identifier_table: str
    insert_graph: Callable[[Any, dict[str, Any]], str | None]
    #: Whether a row may record no identifier (``{}`` or null), which then stays unlinked.
    optional: bool = True
    #: Whether rows are keyed by free-form conversation id rather than by UUID.
    keyed_by_conversation_id: bool = False

    @property
    def name(self) -> str:
        """The qualified column name used in progress messages."""
        return f"{self.table}.{self.column}"

    def records_nothing(self, value: Any) -> bool:
        """
        Report whether a decoded value means the row has no identifier.

        Returns:
            bool: True for an empty value in a column where the identifier is optional.
        """
        return self.optional and value in (None, {})


def _insert_observation_source(  # pyrit-keyword-only-exempt v1.0 link step calls insert(inserter, identifier)
    inserter: Any, identifier: dict[str, Any]
) -> str:
    """
    Insert an observation source's row. No reader filters on a source's children, so they stay in its JSON.

    Returns:
        str: The stored hash.
    """
    return _insert_identifier_row(
        bind=inserter._bind,
        table="ObservationSourceIdentifiers",
        document=identifier,
        identifier_hash=identifier["hash"],
    )


_SCORER_IDENTIFIER = _InlineIdentifier(
    table="ScoreEntries",
    id_column="id",
    column="scorer_class_identifier",
    hash_column="scorer_identifier_hash",
    identifier_table="ScorerIdentifiers",
    insert_graph=_V1_IDENTIFIERS.IdentifierGraphInserter.insert_scorer,
)
_OBSERVATION_SOURCE_IDENTIFIER = _InlineIdentifier(
    table="ObservationEntries",
    id_column="id",
    column="source_identifier",
    hash_column="source_identifier_hash",
    identifier_table="ObservationSourceIdentifiers",
    insert_graph=_insert_observation_source,
    optional=False,
)
_CONVERSATION_TARGET_IDENTIFIER = _InlineIdentifier(
    table="Conversations",
    id_column="conversation_id",
    column="target_identifier",
    hash_column="target_identifier_hash",
    identifier_table="TargetIdentifiers",
    insert_graph=_V1_IDENTIFIERS.IdentifierGraphInserter.insert_target,
    keyed_by_conversation_id=True,
)
_SCENARIO_IDENTIFIER = _InlineIdentifier(
    table="ScenarioResultEntries",
    id_column="id",
    column="scenario_identifier",
    hash_column="scenario_identifier_hash",
    identifier_table="ScenarioIdentifiers",
    insert_graph=_V1_IDENTIFIERS.IdentifierGraphInserter.insert_scenario,
)
_SCENARIO_TARGET_IDENTIFIER = _InlineIdentifier(
    table="ScenarioResultEntries",
    id_column="id",
    column="objective_target_identifier",
    hash_column="objective_target_identifier_hash",
    identifier_table="TargetIdentifiers",
    insert_graph=_V1_IDENTIFIERS.IdentifierGraphInserter.insert_target,
)
_SCENARIO_SCORER_IDENTIFIER = _InlineIdentifier(
    table="ScenarioResultEntries",
    id_column="id",
    column="objective_scorer_identifier",
    hash_column="objective_scorer_identifier_hash",
    identifier_table="ScorerIdentifiers",
    insert_graph=_V1_IDENTIFIERS.IdentifierGraphInserter.insert_scorer,
)
#: The links scenario results gain, by the identifier table each one names.
_SCENARIO_LINK_FOREIGN_KEYS = {
    "objective_target_identifier_hash": (
        "TargetIdentifiers",
        "fk_scenario_result_entries_objective_target_identifier_hash",
    ),
    "objective_scorer_identifier_hash": (
        "ScorerIdentifiers",
        "fk_scenario_result_entries_objective_scorer_identifier_hash",
    ),
}


@dataclass
class _LinkCounts:
    """What linking one inline column did."""

    by_recorded_hash: int = 0
    legacy: int = 0
    sentinel: int = 0
    empty: int = 0


@dataclass
class _ConverterListCounts:
    """What linking the inline converter lists did."""

    kept: int = 0
    linked: int = 0
    relinked: int = 0
    legacy: int = 0
    sentinel: int = 0
    empty: int = 0


def upgrade() -> None:
    """Link every inline identifier, then drop the inline columns."""
    bind = op.get_bind()
    # SQLite memory requires SQLite 3.35.5, which drops columns in place, so dropping an inline column does not
    # rebuild its table. Only making a column required or adding a foreign key still rebuilds one.
    op.add_column("ScoreEntries", sa.Column("scorer_eval_hash", sa.String(64), nullable=True))
    _copy_inline_stamps(
        bind=bind,
        inline=_SCORER_IDENTIFIER,
        stamps=[_InlineStamp(key="eval_hash", column="scorer_eval_hash", max_length=_EVAL_HASH_STAMP_LENGTH)],
    )
    _unlink_missing_identifier_rows(bind=bind, inline=_SCORER_IDENTIFIER)
    _link_inline_identifiers(bind=bind, inline=_SCORER_IDENTIFIER)
    op.drop_column("ScoreEntries", "scorer_class_identifier")

    _create_observation_source_identifiers_table()
    op.add_column("ObservationEntries", sa.Column("source_identifier_hash", sa.String(64), nullable=True))
    _link_inline_identifiers(bind=bind, inline=_OBSERVATION_SOURCE_IDENTIFIER)
    # Every observation has a source, so the link is required. SQLite rebuilds the table for that and the
    # foreign key, and drops the inline column in the same rebuild.
    with _without_sqlite_evidence_triggers(bind=bind), op.batch_alter_table("ObservationEntries") as batch_op:
        batch_op.alter_column("source_identifier_hash", existing_type=sa.String(64), nullable=False)
        batch_op.create_foreign_key(
            _OBSERVATION_SOURCE_FOREIGN_KEY, "ObservationSourceIdentifiers", ["source_identifier_hash"], ["hash"]
        )
        batch_op.drop_column("source_identifier")

    # Conversations b2f4c6a8d1e3 backfilled record their writer's version only in the inline target.
    _copy_inline_stamps(
        bind=bind,
        inline=_CONVERSATION_TARGET_IDENTIFIER,
        stamps=[_InlineStamp(key="pyrit_version", column="pyrit_version")],
    )
    _unlink_missing_identifier_rows(bind=bind, inline=_CONVERSATION_TARGET_IDENTIFIER)
    _link_inline_identifiers(bind=bind, inline=_CONVERSATION_TARGET_IDENTIFIER)
    op.drop_column("Conversations", "target_identifier")

    _link_converter_lists(bind=bind)
    op.drop_column("PromptMemoryEntries", "converter_identifiers")

    _add_scenario_result_links(bind=bind)
    _copy_inline_stamps(
        bind=bind,
        inline=_SCENARIO_SCORER_IDENTIFIER,
        stamps=[_InlineStamp(key="eval_hash", column="objective_scorer_eval_hash", max_length=_EVAL_HASH_STAMP_LENGTH)],
    )
    _unlink_missing_identifier_rows(bind=bind, inline=_SCENARIO_IDENTIFIER)
    for inline in (_SCENARIO_IDENTIFIER, _SCENARIO_TARGET_IDENTIFIER, _SCENARIO_SCORER_IDENTIFIER):
        _link_inline_identifiers(bind=bind, inline=inline)
    # Never rebuild ScenarioResultEntries on SQLite: a rebuild drops the trigger that deletes a run's planned
    # seed groups and turns operation_id's column constraint into a table constraint, which c8d3e5f7a901's
    # downgrade cannot drop in place.
    for inline in (_SCENARIO_IDENTIFIER, _SCENARIO_TARGET_IDENTIFIER, _SCENARIO_SCORER_IDENTIFIER):
        op.drop_column(inline.table, inline.column)


def downgrade() -> None:
    """
    Restore the inline columns from the identifier rows.

    The previous release compares the schema with its models whenever it opens a database, so each
    restored column is required again where it was. SQLite does that by rebuilding the table, except
    for ScenarioResultEntries, whose required columns it adds in place with a default.
    """
    bind = op.get_bind()
    _restore_scenario_result_identifiers(bind=bind)
    with _without_sqlite_evidence_triggers(bind=bind):
        op.add_column("PromptMemoryEntries", sa.Column("converter_identifiers", sa.JSON(), nullable=True))
        _restore_converter_lists(bind=bind)

        op.add_column("Conversations", sa.Column("target_identifier", sa.JSON(), nullable=True))
        _restore_inline_identifiers(bind=bind, inline=_CONVERSATION_TARGET_IDENTIFIER)

        op.add_column("ObservationEntries", sa.Column("source_identifier", sa.JSON(), nullable=True))
        _restore_inline_identifiers(bind=bind, inline=_OBSERVATION_SOURCE_IDENTIFIER)
        with op.batch_alter_table("ObservationEntries") as batch_op:
            batch_op.alter_column("source_identifier", existing_type=sa.JSON(), nullable=False)
            batch_op.drop_constraint(_OBSERVATION_SOURCE_FOREIGN_KEY, type_="foreignkey")
            batch_op.drop_column("source_identifier_hash")
    op.drop_table("ObservationSourceIdentifiers")

    op.add_column("ScoreEntries", sa.Column("scorer_class_identifier", sa.JSON(), nullable=True))
    _restore_inline_identifiers(
        bind=bind, inline=_SCORER_IDENTIFIER, unlinked="{}", eval_hash_column="scorer_eval_hash"
    )
    with op.batch_alter_table("ScoreEntries") as batch_op:
        batch_op.alter_column("scorer_class_identifier", existing_type=sa.JSON(), nullable=False)
        batch_op.drop_column("scorer_eval_hash")


def _link_inline_identifiers(*, bind: Any, inline: _InlineIdentifier) -> None:
    """
    Link every row that has an inline identifier but no hash, and refuse to continue if one is left.

    Values carrying the content hash they were written with get the v1.0 identifier graph. Older
    values the identifier models still read, but which record no hash, are stored as written under
    the SHA-256 of their JSON. Anything else is kept verbatim in a sentinel identifier row.

    Raises:
        RuntimeError: If a row with an inline identifier is still unlinked, so the column must stay.
    """
    counts = _LinkCounts()
    by_recorded_hash: list[tuple[Any, Any]] = []
    unlinkable: list[tuple[Any, Any, Any]] = []
    for row_id, raw_value in _unlinked_rows(bind=bind, inline=inline):
        value = _decode(raw_value)
        if inline.records_nothing(value):
            counts.empty += 1
        elif _V1_IDENTIFIERS.load_identifier(value) is not None:
            by_recorded_hash.append((row_id, value))
        else:
            unlinkable.append((row_id, raw_value, value))

    links, skipped = _V1_IDENTIFIERS._materialize_identifier_row_links(
        bind=bind, rows=by_recorded_hash, name=inline.identifier_table, insert=inline.insert_graph
    )
    counts.by_recorded_hash = len(links)
    stored_hashes: set[str] = set()
    for row_id, raw_value, value in unlinkable:
        if isinstance(value, dict):
            counts.legacy += 1
        else:
            counts.sentinel += 1
        identifier_hash = _store_unlinkable_value(
            bind=bind, table=inline.identifier_table, raw_value=raw_value, value=value, stored_hashes=stored_hashes
        )
        links.append((row_id, identifier_hash))

    _update_row_links(bind=bind, inline=inline, links=links)
    remaining = sum(
        1 for _, raw_value in _unlinked_rows(bind=bind, inline=inline) if not inline.records_nothing(_decode(raw_value))
    )
    if skipped or remaining:
        raise RuntimeError(
            f"{remaining} {inline.name} value(s) could not be linked, so the column was not dropped. "
            "The warnings above name the identifiers that failed."
        )
    _V1_IDENTIFIERS._report_progress(
        f"{inline.name}: linked {counts.by_recorded_hash} row(s) by their recorded hash and {counts.legacy} "
        f"legacy row(s) without one, and kept {counts.sentinel} unreadable value(s) in sentinel rows; "
        f"{counts.empty} row(s) record no identifier."
    )


def _update_row_links(*, bind: Any, inline: _InlineIdentifier, links: Sequence[tuple[Any, str]]) -> None:
    """
    Point each row at its identifier row through the v1.0 staged update.

    The v1.0 row-link staging table holds UUIDs on SQL Server, so conversations use the v1.0
    conversation staging table. Its 36-character ids fit every conversation SQL Server stored before
    v1.0, and conversations written since were linked when they were written.
    """
    if inline.keyed_by_conversation_id:
        _V1_IDENTIFIERS._update_conversation_target_links(bind=bind, links=links)
        return
    _V1_IDENTIFIERS._update_identifier_row_links(
        bind=bind,
        links=links,
        name=inline.identifier_table,
        target_table=inline.table,
        target_id_column=inline.id_column,
        target_hash_column=inline.hash_column,
    )


def _unlinked_rows(*, bind: Any, inline: _InlineIdentifier) -> Sequence[Any]:
    return bind.execute(
        sa.text(
            f'SELECT "{inline.id_column}", "{inline.column}" FROM "{inline.table}" '
            f'WHERE "{inline.hash_column}" IS NULL AND "{inline.column}" IS NOT NULL ORDER BY "{inline.id_column}"'
        )
    ).fetchall()


def _decode(raw_value: Any) -> Any:
    """
    Decode a stored JSON value.

    Returns:
        Any: The decoded value, or ``_UNREADABLE`` when the text is not JSON.
    """
    if not isinstance(raw_value, str):
        return raw_value
    try:
        return json.loads(raw_value)
    except ValueError:
        return _UNREADABLE


def _store_unlinkable_value(*, bind: Any, table: str, raw_value: Any, value: Any, stored_hashes: set[str]) -> str:
    """
    Store a value without a usable recorded hash in its own identifier row, keyed by the SHA-256 of its JSON.

    Returns:
        str: The identifier row's hash.
    """
    if isinstance(value, dict):
        document = value
    else:
        document = {_UNSUPPORTED_IDENTIFIER_KEY: raw_value if isinstance(raw_value, str) else json.dumps(raw_value)}
    return _insert_identifier_row(bind=bind, table=table, document=document, stored_hashes=stored_hashes)


def _insert_identifier_row(
    *,
    bind: Any,
    table: str,
    document: dict[str, Any],
    identifier_hash: str | None = None,
    stored_hashes: set[str] | None = None,
) -> str:
    """
    Store ``document`` in an identifier row unless that hash already has one.

    Args:
        bind (Any): The migration connection.
        table (str): The identifier table.
        document (dict[str, Any]): The identifier JSON to store.
        identifier_hash (str | None): The hash to store it under. Defaults to the SHA-256 of its JSON.
        stored_hashes (set[str] | None): The hashes the calling pass already stored or found in ``table``, which
            gains this one. Many rows share each value, so the pass looks each hash up once rather than once per row.

    Returns:
        str: The identifier row's hash.
    """
    identifier_json = json.dumps(document, sort_keys=True)
    identifier_hash = identifier_hash or hashlib.sha256(identifier_json.encode("utf-8")).hexdigest()
    if stored_hashes is not None:
        if identifier_hash in stored_hashes:
            return identifier_hash
        stored_hashes.add(identifier_hash)
    if bind.execute(sa.text(f'SELECT 1 FROM "{table}" WHERE hash = :hash'), {"hash": identifier_hash}).first():
        return identifier_hash
    class_name, class_module = _legacy_class(document)
    pyrit_version = document.get("pyrit_version")
    values = {
        "hash": identifier_hash,
        "class_name": class_name,
        "class_module": class_module,
        "identifier_json": identifier_json,
        "pyrit_version": pyrit_version if isinstance(pyrit_version, str) else None,
    }
    bind.execute(
        sa.text(f'INSERT INTO "{table}" ({", ".join(values)}) VALUES ({", ".join(f":{name}" for name in values)})'),
        values,
    )
    return identifier_hash


def _legacy_class(value: dict[str, Any]) -> tuple[str | None, str | None]:
    """
    Read the class name and module of an identifier, including the pre-v0.10 ``__type__`` keys.

    Returns:
        tuple[str | None, str | None]: The class name and module, when they are strings.
    """
    class_name = value.get("class_name", value.get("__type__"))
    class_module = value.get("class_module", value.get("__module__"))
    return (
        class_name if isinstance(class_name, str) else None,
        class_module if isinstance(class_module, str) else None,
    )


@dataclass(frozen=True)
class _InlineStamp:
    """A stamp an inline identifier records, and the column on its own row that keeps it once the copy is gone."""

    key: str
    column: str
    #: The longest value the column stores.
    max_length: int | None = None


_EVAL_HASH_STAMP_LENGTH = 64


def _copy_inline_stamps(*, bind: Any, inline: _InlineIdentifier, stamps: Sequence[_InlineStamp]) -> None:
    """
    Keep the stamps each row's inline identifier was written with, which the shared identifier row cannot hold.

    Each stamp is copied into a column that is still NULL. The values are decoded in Python, as the link pass
    decodes them, so JSON the database's own JSON functions reject (such as ``NaN``) keeps its stamps too. Many
    rows share each stamp, so each value is written to its rows in batches rather than one row at a time.

    Raises:
        RuntimeError: If a row records a stamp that is not a string that fits its column, so the column must stay.
    """
    null_columns = " OR ".join(f'"{stamp.column}" IS NULL' for stamp in stamps)
    selected = ", ".join(f'"{stamp.column}"' for stamp in stamps)
    rows = bind.execute(
        sa.text(
            f'SELECT "{inline.id_column}", "{inline.column}", {selected} FROM "{inline.table}" '
            f'WHERE "{inline.column}" IS NOT NULL AND ({null_columns}) ORDER BY "{inline.id_column}"'
        )
    ).fetchall()
    for stamp_index, stamp in enumerate(stamps):
        row_ids_by_stamp: dict[str, list[Any]] = {}
        unfit = []
        for row in rows:
            value = _decode(row[1])
            stamped = value.get(stamp.key) if isinstance(value, dict) else None
            if row[2 + stamp_index] is not None or stamped is None:
                continue
            if not isinstance(stamped, str) or (stamp.max_length is not None and len(stamped) > stamp.max_length):
                unfit.append(row[0])
                continue
            row_ids_by_stamp.setdefault(stamped, []).append(row[0])
        if unfit:
            limit = "" if stamp.max_length is None else f" of at most {stamp.max_length} characters"
            raise RuntimeError(
                f"{len(unfit)} {inline.name} value(s) record a stamp ({stamp.key}) that {inline.table}.{stamp.column} "
                f"cannot hold (not a string{limit}), so the column was not dropped. Rows: {_row_ids(unfit)}"
            )
        table = sa.table(
            inline.table,
            # Conversation ids are VARCHAR(128). Bound as NVARCHAR, they make SQL Server convert the column under a
            # SQL_ collation, so each batch would scan the table instead of seeking its key.
            sa.column(inline.id_column, sa.String(128) if inline.keyed_by_conversation_id else None),
            sa.column(stamp.column),
        )
        row_id = table.c[inline.id_column]
        for stamp_value, row_ids in row_ids_by_stamp.items():
            for start in range(0, len(row_ids), _BATCH_SIZE):
                batch = row_ids[start : start + _BATCH_SIZE]
                bind.execute(sa.update(table).where(row_id.in_(batch)).values({stamp.column: stamp_value}))


def _restore_inline_identifiers(
    *, bind: Any, inline: _InlineIdentifier, unlinked: str | None = None, eval_hash_column: str | None = None
) -> None:
    """
    Copy each row's linked identifier back inline, stamped with the row's own version and eval hash.

    Rows from different releases share an identifier row, which keeps its first writer's stamps, and the
    previous release reads each row's stamps from its inline JSON. So each row gets back the stamps it reads
    with here: its own version on every node (``_stamp_row_version``) and, where the row keeps one, its own
    eval hash. The stamps go on the parsed identifier, as 4a7c2e9f1b36 does, because SQLite's json_set writes
    ``NaN`` as null and SQL Server's JSON_MODIFY rejects it.

    Args:
        bind (Any): The migration connection.
        inline (_InlineIdentifier): The inline column to restore.
        unlinked (str | None): The JSON to restore in rows that link no identifier. Defaults to null.
        eval_hash_column (str | None): A column holding the eval hash each row was written with, which
            replaces the identifier row's, or removes it when the row has none.

    Raises:
        RuntimeError: If a row links an identifier row that is missing or has no identifier JSON.
    """
    columns = [inline.id_column, inline.column, inline.hash_column, "pyrit_version"]
    if eval_hash_column is not None:
        columns.append(eval_hash_column)
    rows = sa.table(inline.table, *(sa.column(name) for name in columns))
    identifiers = sa.table(inline.identifier_table, sa.column("hash"), sa.column("identifier_json"))
    row_id, link = rows.c[inline.id_column], rows.c[inline.hash_column]
    damaged = (
        bind.execute(
            sa.select(row_id)
            .select_from(rows.outerjoin(identifiers, identifiers.c.hash == link))
            .where(link.is_not(None), identifiers.c.identifier_json.is_(None))
            .order_by(row_id)
        )
        .scalars()
        .all()
    )
    if damaged:
        raise RuntimeError(
            f"{len(damaged)} {inline.table}.{inline.hash_column} link(s) name a missing {inline.identifier_table} "
            f"row or one without identifier JSON, so {inline.column} was not restored. Rows: {_row_ids(damaged)}"
        )
    if unlinked is not None:
        bind.execute(sa.update(rows).where(link.is_(None)).values({inline.column: unlinked}))

    page = (
        sa.select(
            row_id,
            sa.cast(identifiers.c.identifier_json, sa.UnicodeText()),
            rows.c.pyrit_version,
            rows.c[eval_hash_column] if eval_hash_column is not None else sa.null(),
        )
        .select_from(rows.join(identifiers, identifiers.c.hash == link))
        .order_by(row_id)
        .limit(_BATCH_SIZE)
    )
    update = sa.update(rows).where(row_id == sa.bindparam("row_id")).values({inline.column: sa.bindparam("document")})
    last_id = None
    while True:
        # Read each page before writing it, as pyodbc without MARS requires.
        batch = bind.execute(page if last_id is None else page.where(row_id > last_id)).all()
        if not batch:
            break
        updates = []
        for owner_id, identifier_json, pyrit_version, eval_hash in batch:
            document = json.loads(identifier_json)
            if _stamp_row_version(document, pyrit_version=pyrit_version) and eval_hash_column is not None:
                if eval_hash is None:
                    document.pop("eval_hash", None)
                else:
                    document["eval_hash"] = eval_hash
            updates.append({"row_id": owner_id, "document": json.dumps(document)})
        bind.execute(update, updates)
        last_id = batch[-1][0]


def _stamp_row_version(document: Any, *, pyrit_version: str | None) -> bool:
    """
    Stamp the version of the row that links an identifier on it and every identifier nested in it, as readers do.

    Sentinel rows and legacy values without a recorded hash are keyed by their whole JSON, so only rows that
    stored the same value share one, and they come back as stored.

    Returns:
        bool: Whether the document records its hash and was stamped.
    """
    if _V1_IDENTIFIERS.load_identifier(document) is None:
        return False
    nodes = [document]
    while nodes:
        node = nodes.pop()
        node["pyrit_version"] = pyrit_version or LEGACY_PYRIT_VERSION
        children = node.get("children")
        if isinstance(children, dict):
            for child in children.values():
                nodes.extend(item for item in (child if isinstance(child, list) else [child]) if isinstance(item, dict))
    return True


def _row_ids(row_ids: Sequence[Any]) -> str:
    """
    Name the first of the rows an error is about.

    Returns:
        str: Up to ``_REPORTED_ROWS`` row ids, and how many more there are.
    """
    named = ", ".join(str(row_id) for row_id in row_ids[:_REPORTED_ROWS])
    more = len(row_ids) - _REPORTED_ROWS
    return f"{named}, and {more} more" if more > 0 else named


def _add_scenario_result_links(*, bind: Any) -> None:
    """Add the scenario result links to its objective target and scorer, and the scorer's eval hash per result."""
    for column, (identifier_table, foreign_key) in _SCENARIO_LINK_FOREIGN_KEYS.items():
        if bind.dialect.name == "sqlite":
            # Added as a column constraint, the foreign key goes with the column when SQLite drops it in place.
            op.execute(
                sa.text(
                    f'ALTER TABLE "ScenarioResultEntries" ADD COLUMN {column} VARCHAR(64) '
                    f'CONSTRAINT "{foreign_key}" REFERENCES "{identifier_table}" (hash)'
                )
            )
        else:
            op.add_column("ScenarioResultEntries", sa.Column(column, sa.String(64), nullable=True))
            op.create_foreign_key(foreign_key, "ScenarioResultEntries", identifier_table, [column], ["hash"])
    op.add_column("ScenarioResultEntries", sa.Column("objective_scorer_eval_hash", sa.String(64), nullable=True))


def _unlink_missing_identifier_rows(*, bind: Any, inline: _InlineIdentifier) -> None:
    """
    Clear each link whose identifier row is missing, so the row is linked again from its inline value.

    SQLite does not enforce these foreign keys, so a row could link an identifier row that was never
    written; updating a scenario result, for one, did not store its identifier graph. Dropping the inline
    column would otherwise lose the only copy of that identifier.
    """
    missing = bind.execute(
        sa.text(
            f'UPDATE "{inline.table}" SET "{inline.hash_column}" = NULL WHERE "{inline.hash_column}" IS NOT NULL '
            f'AND NOT EXISTS (SELECT 1 FROM "{inline.identifier_table}" AS identifiers '
            f'WHERE identifiers.hash = "{inline.table}"."{inline.hash_column}")'
        )
    ).rowcount
    if missing:
        _V1_IDENTIFIERS._report_progress(
            f"{inline.name}: {missing} row(s) linked a missing {inline.identifier_table} row and are linked again."
        )


def _restore_scenario_result_identifiers(*, bind: Any) -> None:
    """
    Copy each scenario result's identifiers back inline, then drop the links this revision added.

    SQLite adds a required column in place only with a default, so the restored required columns keep
    one there. The previous release does not compare defaults, and it writes every column itself.
    """
    is_sqlite = bind.dialect.name == "sqlite"
    for inline, unlinked in ((_SCENARIO_IDENTIFIER, "null"), (_SCENARIO_TARGET_IDENTIFIER, "{}")):
        op.add_column(
            inline.table,
            sa.Column(inline.column, sa.JSON(), nullable=not is_sqlite, server_default=unlinked if is_sqlite else None),
        )
        _restore_inline_identifiers(bind=bind, inline=inline, unlinked=unlinked)
        if not is_sqlite:
            op.alter_column(inline.table, inline.column, existing_type=sa.JSON(), nullable=False)
    op.add_column("ScenarioResultEntries", sa.Column("objective_scorer_identifier", sa.JSON(), nullable=True))
    _restore_inline_identifiers(
        bind=bind, inline=_SCENARIO_SCORER_IDENTIFIER, eval_hash_column="objective_scorer_eval_hash"
    )
    op.drop_column("ScenarioResultEntries", "objective_scorer_eval_hash")
    for column, (_, foreign_key) in _SCENARIO_LINK_FOREIGN_KEYS.items():
        if not is_sqlite:
            op.drop_constraint(foreign_key, "ScenarioResultEntries", type_="foreignkey")
        op.drop_column("ScenarioResultEntries", column)


def _create_observation_source_identifiers_table() -> None:
    op.create_table(
        "ObservationSourceIdentifiers",
        sa.Column("hash", sa.String(64), primary_key=True, nullable=False),
        sa.Column("class_name", sa.String(), nullable=True),
        sa.Column("class_module", sa.String(), nullable=True),
        sa.Column("identifier_json", sa.JSON(), nullable=True),
        sa.Column("pyrit_version", sa.String(), nullable=True),
    )


@contextmanager
def _without_sqlite_evidence_triggers(*, bind: Any) -> Generator[None, None, None]:
    """
    Drop the SQLite observation evidence triggers for the block, then create them again.

    The triggers abort every update of a message piece an observation cites, which restoring its
    converter list is, and SQLite refuses to rename a rebuilt ``ObservationEntries`` while triggers on
    other tables name it.

    Yields:
        None: Control to the block, with the triggers absent on SQLite.
    """
    is_sqlite = bind.dialect.name == "sqlite"
    if is_sqlite:
        _OBSERVATIONS._drop_sqlite_evidence_triggers()
    yield
    if is_sqlite:
        _OBSERVATIONS._create_sqlite_evidence_triggers()


def _link_converter_lists(*, bind: Any) -> None:
    """
    Link every message piece's inline converter list in order, and refuse to continue if one still differs.

    Converters carrying the hash they were written with get the v1.0 identifier graph. Older dicts the
    identifier models still read are stored as written under the SHA-256 of their JSON, and anything
    else, including a stored value that is not a list, is kept verbatim in a sentinel row. A piece that
    applied one converter twice links it twice. Entries that record no converter (null or ``{}``) are skipped.

    Raises:
        RuntimeError: If a piece's links still differ from its inline list, so the column must stay.
    """
    counts = _ConverterListCounts()
    inserter = _V1_IDENTIFIERS.IdentifierGraphInserter(bind=bind)
    stored_hashes: set[str] = set()
    relinked_piece_ids: list[Any] = []
    new_links: list[tuple[Any, int, str]] = []
    for piece_id, raw_value, links in _converter_lists(bind=bind):
        counts.empty += _empty_converter_entries(raw_value)
        hashes = [
            _store_converter(
                bind=bind, inserter=inserter, stored_hashes=stored_hashes, raw_value=raw, value=value, counts=counts
            )
            for raw, value in _inline_converters(raw_value)
        ]
        if links == dict(enumerate(hashes)):
            counts.kept += 1
            continue
        if links:
            counts.relinked += 1
        else:
            counts.linked += 1
        relinked_piece_ids.append(piece_id)
        new_links.extend((piece_id, position, identifier_hash) for position, identifier_hash in enumerate(hashes))

    _replace_converter_links(bind=bind, piece_ids=relinked_piece_ids, links=new_links)
    remaining = sum(
        1
        for _, raw_value, links in _converter_lists(bind=bind)
        if _links_differ(converters=_inline_converters(raw_value), links=links)
    )
    if remaining:
        raise RuntimeError(
            f"{remaining} PromptMemoryEntries.converter_identifiers list(s) could not be linked in order, "
            "so the column was not dropped."
        )
    _V1_IDENTIFIERS._report_progress(
        f"PromptMemoryEntries.converter_identifiers: kept {counts.kept} piece(s) already linked in order, linked "
        f"{counts.linked} never-linked piece(s), and relinked {counts.relinked} whose links differed from their "
        f"list; stored {counts.legacy} converter(s) without a recorded hash as written and kept {counts.sentinel} "
        f"unreadable value(s) in sentinel rows; skipped {counts.empty} null or empty value(s) that record no converter."
    )


def _converter_lists(*, bind: Any) -> list[tuple[Any, Any, dict[int, str]]]:
    """
    Read every message piece that records converters or links them, with its inline list and its links.

    Returns:
        list[tuple[Any, Any, dict[int, str]]]: Each piece's id, stored list, and links by position.
    """
    links: dict[str, dict[int, str]] = {}
    for piece_id, position, identifier_hash in bind.execute(
        sa.text('SELECT prompt_memory_entry_id, position, converter_identifier_hash FROM "PromptConverterIdentifiers"')
    ):
        links.setdefault(_piece_key(piece_id), {})[position] = identifier_hash
    pieces = bind.execute(
        sa.text(
            "SELECT id, converter_identifiers FROM \"PromptMemoryEntries\" WHERE converter_identifiers <> '[]' "
            'OR id IN (SELECT prompt_memory_entry_id FROM "PromptConverterIdentifiers") ORDER BY id'
        )
    ).fetchall()
    return [(piece_id, raw_value, links.get(_piece_key(piece_id), {})) for piece_id, raw_value in pieces]


def _piece_key(piece_id: Any) -> str:
    # SQL Server returns UNIQUEIDENTIFIER values as upper-case text; SQLite returns the stored text.
    return str(piece_id).lower()


def _inline_converters(raw_value: Any) -> list[tuple[Any, Any]]:
    """
    Split a stored converter list into the converters it records.

    Returns:
        list[tuple[Any, Any]]: Each converter's stored and decoded value. A stored value that is not a
            list is one unreadable converter, kept whole. Entries that record no converter (null or
            ``{}``) are left out, as the previous release skipped them when it read the list.
    """
    value = _decode(raw_value)
    if value is None:
        return []
    if not isinstance(value, list):
        return [(raw_value, _UNREADABLE)]
    return [(converter, converter) for converter in value if not _records_no_converter(converter)]


def _empty_converter_entries(raw_value: Any) -> int:
    """
    Count the entries of a stored converter list that record no converter.

    Returns:
        int: The number of null or ``{}`` entries.
    """
    value = _decode(raw_value)
    return sum(1 for converter in value if _records_no_converter(converter)) if isinstance(value, list) else 0


def _records_no_converter(value: Any) -> bool:
    return value is None or (isinstance(value, dict) and not value)


def _store_converter(
    *, bind: Any, inserter: Any, stored_hashes: set[str], raw_value: Any, value: Any, counts: _ConverterListCounts
) -> str:
    """
    Store one inline converter in ``ConverterIdentifiers`` unless its row exists.

    A converter that records its hash gets its v1.0 identifier graph once per pass. Its hash covers the hashes of the
    targets and converters it nests, so storing it for another piece would write nothing, but would still look up
    the edges of each nested target that holds other targets, one round trip each.

    Returns:
        str: The hash of the converter's identifier row.

    Raises:
        RuntimeError: If the v1.0 identifier graph does not store a converter that records its hash.
    """
    identifier = _V1_IDENTIFIERS.load_identifier(value)
    if identifier is None:
        if isinstance(value, dict):
            counts.legacy += 1
        else:
            counts.sentinel += 1
        return _store_unlinkable_value(
            bind=bind, table="ConverterIdentifiers", raw_value=raw_value, value=value, stored_hashes=stored_hashes
        )
    if identifier["hash"] in stored_hashes:
        identifier_hash = identifier["hash"]
    else:
        identifier_hash = inserter.insert_converter(identifier)
    if not isinstance(identifier_hash, str):
        raise RuntimeError(f"Converter identifier {identifier['hash']} could not be stored in ConverterIdentifiers.")
    stored_hashes.add(identifier_hash)
    return identifier_hash


def _links_differ(*, converters: Sequence[tuple[Any, Any]], links: dict[int, str]) -> bool:
    """
    Report whether a piece's links miss one of its converters or link another converter than it records.

    Returns:
        bool: True when a position has no link, a link has no converter, or a converter that records its
            hash is linked to another one.
    """
    if sorted(links) != list(range(len(converters))):
        return True
    for position, (_, value) in enumerate(converters):
        identifier = _V1_IDENTIFIERS.load_identifier(value)
        if identifier is not None and links[position] != identifier["hash"]:
            return True
    return False


def _replace_converter_links(*, bind: Any, piece_ids: Sequence[Any], links: Sequence[tuple[Any, int, str]]) -> None:
    """Delete the listed pieces' converter links, then insert their new ones."""
    delete = sa.text('DELETE FROM "PromptConverterIdentifiers" WHERE prompt_memory_entry_id IN :piece_ids').bindparams(
        sa.bindparam("piece_ids", expanding=True)
    )
    for start in range(0, len(piece_ids), _BATCH_SIZE):
        bind.execute(delete, {"piece_ids": list(piece_ids[start : start + _BATCH_SIZE])})
    _V1_IDENTIFIERS._insert_converter_link_chunks(bind=bind, links=links)


def _restore_converter_lists(*, bind: Any) -> None:
    """
    Copy each piece's linked converter identifiers back inline, in order; pieces without links stay null.

    Each converter gets back the piece's own version on every node, as the inline identifiers do.

    Raises:
        RuntimeError: If a piece links a ConverterIdentifiers row that is missing.
    """
    lists: dict[Any, list[Any]] = {}
    for piece_id, pyrit_version, identifier_hash, stored_hash, identifier_json in bind.execute(
        sa.text(
            "SELECT links.prompt_memory_entry_id, pieces.pyrit_version, links.converter_identifier_hash, "
            'identifiers.hash, identifiers.identifier_json FROM "PromptConverterIdentifiers" AS links '
            'JOIN "PromptMemoryEntries" AS pieces ON pieces.id = links.prompt_memory_entry_id '
            'LEFT JOIN "ConverterIdentifiers" AS identifiers ON identifiers.hash = links.converter_identifier_hash '
            "ORDER BY links.prompt_memory_entry_id, links.position"
        )
    ):
        if stored_hash is None:
            raise RuntimeError(
                f"Message piece {piece_id} links converter identifier {identifier_hash}, "
                "but that ConverterIdentifiers row is missing."
            )
        converter = json.loads(identifier_json)
        _stamp_row_version(converter, pyrit_version=pyrit_version)
        lists.setdefault(piece_id, []).append(converter)
    rows = [{"piece_id": piece_id, "converters": json.dumps(converters)} for piece_id, converters in lists.items()]
    statement = sa.text('UPDATE "PromptMemoryEntries" SET converter_identifiers = :converters WHERE id = :piece_id')
    for start in range(0, len(rows), _BATCH_SIZE):
        bind.execute(statement, rows[start : start + _BATCH_SIZE])
