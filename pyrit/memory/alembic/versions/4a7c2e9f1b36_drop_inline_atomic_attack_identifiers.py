# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Keep atomic attack identifiers only in ``AtomicAttackIdentifiers``.

Links every result to the identifier its inline JSON records, completes identifier graphs
an earlier backfill stored in part, keeps each result's write-time evaluation hash in a
typed column, then drops the inline JSON column and the computed lookup that read it.
The inline JSON is the newest write: releases before 1.2 updated it without the link, so
a result linked to another identifier is relinked, and the old row stays. A value that is
not an identifier, including one startup repair wrapped in a sentinel because this
database's JSON functions reject it, becomes a sentinel identifier row that its result
links, also over an existing link, so no stored text is lost.

Revision ID: 4a7c2e9f1b36
Revises: 9eb25f4dd8ef
Create Date: 2026-12-11 09:00:00.000000
"""

import hashlib
import importlib
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import sqlalchemy as sa
from alembic import op

from pyrit.memory.memory_models import _LEGACY_UNSUPPORTED_ATTACK_IDENTIFIER_KEY, LEGACY_PYRIT_VERSION
from pyrit.models import ComponentIdentifier

revision: str = "4a7c2e9f1b36"
down_revision: str | None = "9eb25f4dd8ef"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_IDENTIFIERS_REVISION = importlib.import_module("pyrit.memory.alembic.versions.e5f7a9c1b3d2_add_identifiers_tables")
_TABLE = "AttackResultEntries"
_INLINE_COLUMN = "atomic_attack_identifier"
_RESOLVED_COLUMN = "resolved_atomic_attack_identifier_hash"
_EVAL_HASH_COLUMN = "atomic_attack_eval_hash"
_BATCH_SIZE = 500
_LOGGER = logging.getLogger(__name__)


class _IdentifierGraphInserter(_IDENTIFIERS_REVISION.IdentifierGraphInserter):
    """
    The v1.0 backfill inserter, plus the promoted columns later revisions added.

    The v1.0 backfill skipped children without a hash, so a row it stored can lack child
    links and edges. Storing the same identifier again, now with every child's hash,
    completes that row instead of keeping it as it is.
    """

    _LATER_PROMOTED: ClassVar[dict[str, tuple[str, ...]]] = {
        "TargetIdentifiers": ("http_request_fingerprint",),
        "AttackIdentifiers": ("adversarial_prompt_template", "use_score_as_feedback"),
        "ScorerIdentifiers": ("require_refuses_condition",),
    }
    _CHILD_LINK_COLUMNS: ClassVar[dict[str, tuple[str, ...]]] = {
        "AtomicAttackIdentifiers": ("attack_technique_identifier_hash",),
        "AttackTechniqueIdentifiers": ("attack_identifier_hash",),
        "AttackIdentifiers": ("objective_target_hash", "adversarial_chat_hash", "objective_scorer_hash"),
        "ScorerIdentifiers": ("prompt_target_hash",),
        "ConverterIdentifiers": ("converter_target_hash", "sub_converter_hash"),
    }
    _EDGE_PARENT_COLUMNS: ClassVar[dict[str, str]] = {
        "AtomicAttackSeedIdentifiers": "atomic_attack_identifier_hash",
        "AttackTechniqueSeedIdentifiers": "attack_technique_identifier_hash",
        "AttackRequestConverterIdentifiers": "attack_identifier_hash",
        "AttackResponseConverterIdentifiers": "attack_identifier_hash",
        "TargetIdentifierChildren": "parent_hash",
        "ScorerIdentifierChildren": "parent_hash",
    }

    def __init__(self, *, bind: Any) -> None:
        """Load the stored hashes, the child links stored rows lack, and each parent's edge count."""
        super().__init__(bind=bind)
        self._missing_links: dict[str, dict[str, set[str]]] = {}
        for table, columns in self._CHILD_LINK_COLUMNS.items():
            names = ", ".join(f'"{column}"' for column in columns)
            missing = " OR ".join(f'"{column}" IS NULL' for column in columns)
            rows = bind.execute(sa.text(f'SELECT hash, {names} FROM "{table}" WHERE {missing}'))
            self._missing_links[table] = {
                row[0]: {column for column, value in zip(columns, row[1:], strict=True) if value is None}
                for row in rows
            }
        self._edge_counts: dict[str, dict[str, int]] = {
            table: {
                row[0]: row[1]
                for row in bind.execute(sa.text(f'SELECT "{parent}", COUNT(*) FROM "{table}" GROUP BY "{parent}"'))
            }
            for table, parent in self._EDGE_PARENT_COLUMNS.items()
        }

    def has_atomic_attack(self, identifier_hash: str | None) -> bool:
        """
        Check whether an atomic attack identifier row is stored.

        Returns:
            bool: True when the row exists.
        """
        return identifier_hash in self._hashes["AtomicAttackIdentifiers"]

    def _insert_identifier(
        self,
        *,
        table: str,
        identifier: dict[str, Any],
        promoted: Sequence[str] = (),
        extra: dict[str, Any] | None = None,
    ) -> str | None:
        missing = self._missing_links.get(table, {}).get(identifier.get("hash"), set())
        links = {column: value for column, value in (extra or {}).items() if column in missing and value}
        if links:
            assignments = ", ".join(f'"{column}" = :{column}' for column in links)
            self._bind.execute(
                sa.text(f'UPDATE "{table}" SET {assignments} WHERE hash = :hash'), {**links, "hash": identifier["hash"]}
            )
            missing.difference_update(links)
        promoted = (*promoted, *self._LATER_PROMOTED.get(table, ()))
        return super()._insert_identifier(table=table, identifier=identifier, promoted=promoted, extra=extra)

    def _insert_edges(
        self,
        *,
        table: str,
        parent_column: str,
        parent_hash: str,
        child_column: str,
        child_hashes: Sequence[str],
    ) -> None:
        stored = self._edge_counts[table].get(parent_hash, 0)
        if stored >= len(child_hashes):
            return
        if stored:
            # The v1.0 backfill numbered only the children that had a hash, so rebuild the order.
            self._bind.execute(
                sa.text(f'DELETE FROM "{table}" WHERE "{parent_column}" = :parent_hash'), {"parent_hash": parent_hash}
            )
        self._bind.execute(
            sa.text(
                f'INSERT INTO "{table}" ("{parent_column}", position, "{child_column}") '
                "VALUES (:parent_hash, :position, :child_hash)"
            ),
            [
                {"parent_hash": parent_hash, "position": position, "child_hash": child_hash}
                for position, child_hash in enumerate(child_hashes)
            ],
        )
        self._edge_counts[table][parent_hash] = len(child_hashes)

    def insert_sentinel(self, *, sentinel: dict[str, Any]) -> str:
        """
        Store an unsupported value exactly, so readers still recognize it as unsupported.

        Returns:
            str: The hash the identifier readers recompute from the stored JSON.
        """
        identifier_hash = ComponentIdentifier.model_validate(sentinel).hash
        if identifier_hash not in self._hashes["AtomicAttackIdentifiers"]:
            self._bind.execute(
                sa.text('INSERT INTO "AtomicAttackIdentifiers" (hash, identifier_json) VALUES (:hash, :document)'),
                {"hash": identifier_hash, "document": json.dumps(sentinel, sort_keys=True)},
            )
            self._hashes["AtomicAttackIdentifiers"].add(identifier_hash)
        return identifier_hash


def _sentinel(*, raw: str) -> dict[str, Any]:
    """
    Wrap stored text the way ``pyrit.memory.migration`` preserves unsupported identifiers.

    Returns:
        dict[str, Any]: The sentinel object.
    """
    return {_LEGACY_UNSUPPORTED_ATTACK_IDENTIFIER_KEY: raw}


def _parse(*, raw: str) -> Any:
    """
    Decode one stored inline value, wrapping text that is not JSON in a sentinel.

    Returns:
        Any: The decoded value.
    """
    try:
        return json.loads(raw)
    except ValueError:
        return _sentinel(raw=raw)


def _identifier_document(*, document: Any) -> dict[str, Any] | None:
    """
    Normalize a stored identifier object into the flat shape, with every node's hash.

    Returns:
        dict[str, Any] | None: The identifier, or None when the value is not a usable identifier.
    """
    if not isinstance(document, dict):
        return None
    try:
        return ComponentIdentifier.model_validate(document).model_dump()
    except ValueError:
        return None


@dataclass(frozen=True)
class _InlineValue:
    """What one stored inline value records."""

    #: The hash of the identifier graph stored for the value, when it is an identifier.
    identifier_hash: str | None = None
    #: The sentinel that preserves a value that is not an identifier.
    sentinel: dict[str, Any] | None = None
    #: The evaluation hash the identifier was written with.
    eval_hash: str | None = None


def _store_inline_value(*, inserter: _IdentifierGraphInserter, raw: str) -> _InlineValue:
    """
    Parse one stored inline value and store, or complete, the identifier graph it records.

    Returns:
        _InlineValue: The stored identifier, the sentinel for a value that is not one, or nothing.

    Raises:
        ValueError: If the identifier graph cannot be stored.
    """
    document = _parse(raw=raw)
    if document is None or document == {}:
        return _InlineValue()
    if isinstance(document, dict) and set(document) == {_LEGACY_UNSUPPORTED_ATTACK_IDENTIFIER_KEY}:
        # Startup repair wraps only values this database's JSON functions reject, such as
        # identifiers with NaN on SQL Server, so the wrapped value stays a sentinel.
        return _InlineValue(sentinel=document)
    identifier = _identifier_document(document=document)
    if identifier is None:
        return _InlineValue(sentinel=_sentinel(raw=raw))
    identifier_hash = inserter.insert_atomic_attack(identifier)
    if identifier_hash is None:
        raise ValueError(f"Could not store the atomic attack identifier graph {identifier['hash']!r}.")
    eval_hash = document.get("eval_hash")
    return _InlineValue(identifier_hash=identifier_hash, eval_hash=eval_hash if isinstance(eval_hash, str) else None)


def _link_inline_identifiers(*, bind: sa.Connection) -> None:
    """
    Link every result to the identifier its inline JSON records, in bounded keyset batches.

    Releases before 1.2 updated the inline JSON without the link, so the JSON is the newest
    write: a result linked to another identifier is relinked, and a link to a missing row
    (SQLite does not enforce foreign keys) is rebuilt. A result whose JSON holds a value that
    is not an identifier, or a startup-repair sentinel, links the sentinel row that keeps the
    value, so it still reads as having no identifier; a result whose JSON is empty keeps its
    link. Each result's evaluation hash comes from the same parsed JSON, which corrects rows
    SQL could not read, such as JSON with NaN on SQLite 3.42+.
    """
    results = sa.Table(
        _TABLE,
        sa.MetaData(),
        sa.Column(_INLINE_COLUMN, sa.UnicodeText()),
        autoload_with=bind,
        include_columns=["id", _INLINE_COLUMN, "atomic_attack_identifier_hash", _EVAL_HASH_COLUMN],
        resolve_fks=False,
    )
    page = (
        # SQLite's JSON column has numeric affinity, so text such as '123' reads back as a number.
        sa.select(
            results.c.id,
            sa.cast(results.c[_INLINE_COLUMN], sa.UnicodeText()),
            results.c.atomic_attack_identifier_hash,
            results.c[_EVAL_HASH_COLUMN],
        )
        .where(results.c[_INLINE_COLUMN].is_not(None))
        .order_by(results.c.id)
        .limit(_BATCH_SIZE)
    )
    update = (
        sa.update(results)
        .where(results.c.id == sa.bindparam("result_id"))
        .values(
            {
                "atomic_attack_identifier_hash": sa.bindparam("identifier_hash"),
                _EVAL_HASH_COLUMN: sa.bindparam("eval_hash"),
            }
        )
    )
    inserter: _IdentifierGraphInserter | None = None
    # Keyed by a digest so repeated large values are decoded and stored once.
    values: dict[str, _InlineValue] = {}
    sentinel_hashes: set[str] = set()
    counts = {"linked": 0, "relinked": 0, "empty": 0, "sentinel": 0, "replaced": 0}
    last_id = None
    while True:
        # Finish reading each batch before writing, including with pyodbc without MARS.
        rows = bind.execute(page.where(results.c.id > last_id) if last_id is not None else page).all()
        if not rows:
            break
        inserter = inserter or _IdentifierGraphInserter(bind=bind)
        updates = []
        for result_id, raw, link, eval_hash in rows:
            link_exists = inserter.has_atomic_attack(link)
            digest = hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()
            if digest not in values:
                values[digest] = _store_inline_value(inserter=inserter, raw=raw)
                if values[digest] == _InlineValue():
                    counts["empty"] += 1
            value = values[digest]
            identifier_hash = value.identifier_hash
            if identifier_hash is None and value.sentinel is not None:
                identifier_hash = inserter.insert_sentinel(sentinel=value.sentinel)
                sentinel_hashes.add(identifier_hash)
                counts["sentinel"] += 1
                if link_exists and link != identifier_hash:
                    counts["replaced"] += 1
            new_link = identifier_hash or link
            if (new_link, value.eval_hash) == (link, eval_hash):
                continue
            if new_link != link and value.sentinel is None:
                counts["relinked" if link_exists else "linked"] += 1
            updates.append({"result_id": result_id, "identifier_hash": new_link, "eval_hash": value.eval_hash})
        if updates:
            bind.execute(update, updates)
        last_id = rows[-1].id
    _LOGGER.info(
        "Linked %d attack result(s) and relinked %d to the atomic attack identifier their inline JSON records; "
        "%d inline value(s) recorded no identifier.",
        counts["linked"],
        counts["relinked"],
        counts["empty"],
    )
    if sentinel_hashes:
        _LOGGER.warning(
            "Preserved %d unsupported inline atomic attack identifier value(s) as sentinel identifier rows; "
            "%d attack result(s) link one and read as having no identifier, %d in place of a stored identifier.",
            len(sentinel_hashes),
            counts["sentinel"],
            counts["replaced"],
        )


def _copy_eval_hashes(*, bind: sa.Connection) -> None:
    """Copy evaluation hashes out of the inline JSON SQL can read; the linking pass corrects the rest."""
    if bind.dialect.name == "mssql":
        statement = f"""
            UPDATE [{_TABLE}]
            SET [{_EVAL_HASH_COLUMN}] = JSON_VALUE([{_INLINE_COLUMN}], '$.eval_hash')
            WHERE ISJSON([{_INLINE_COLUMN}]) = 1
        """
    else:
        # SQLite may evaluate an AND in either order, and json_type raises on malformed JSON.
        statement = f"""
            UPDATE "{_TABLE}"
            SET {_EVAL_HASH_COLUMN} = CASE
                WHEN json_type({_INLINE_COLUMN}, '$.eval_hash') = 'text'
                THEN json_extract({_INLINE_COLUMN}, '$.eval_hash')
            END
            WHERE json_valid({_INLINE_COLUMN})
        """
    bind.execute(sa.text(statement))


def _restore_inline_identifiers(*, bind: sa.Connection) -> None:
    """
    Copy each linked identifier back inline, stamped with the result's own evaluation hash and version.

    Results from different releases share an identifier row, and releases before this revision read
    an identifier's version from its inline JSON, so each result gets back the version it reads with
    here: its own, or the legacy version when it predates version tracking. The stamps go on the
    parsed identifier, as the upgrade reads it, because the database JSON functions cannot rewrite
    every stored identifier: SQLite's json_set rejects NaN before 3.42 and writes it as null from
    3.42 on, and SQL Server's JSON_MODIFY rejects it. Sentinels come back unchanged.
    """
    results = sa.Table(
        _TABLE,
        sa.MetaData(),
        sa.Column(_INLINE_COLUMN, sa.UnicodeText()),
        autoload_with=bind,
        include_columns=["id", _INLINE_COLUMN, "atomic_attack_identifier_hash", _EVAL_HASH_COLUMN, "pyrit_version"],
        resolve_fks=False,
    )
    identifiers = sa.table("AtomicAttackIdentifiers", sa.column("hash"), sa.column("identifier_json"))
    page = (
        sa.select(
            results.c.id,
            sa.cast(identifiers.c.identifier_json, sa.UnicodeText()),
            results.c[_EVAL_HASH_COLUMN],
            results.c.pyrit_version,
        )
        .select_from(results.join(identifiers, identifiers.c.hash == results.c.atomic_attack_identifier_hash))
        .where(identifiers.c.identifier_json.is_not(None))
        .order_by(results.c.id)
        .limit(_BATCH_SIZE)
    )
    update = (
        sa.update(results)
        .where(results.c.id == sa.bindparam("result_id"))
        .values({_INLINE_COLUMN: sa.bindparam("document")})
    )
    last_id = None
    while True:
        # Finish reading each batch before writing, including with pyodbc without MARS.
        rows = bind.execute(page.where(results.c.id > last_id) if last_id is not None else page).all()
        if not rows:
            break
        updates = []
        for result_id, raw, eval_hash, version in rows:
            document = json.loads(raw)
            if set(document) != {_LEGACY_UNSUPPORTED_ATTACK_IDENTIFIER_KEY}:
                if eval_hash is None:
                    document.pop("eval_hash", None)
                else:
                    document["eval_hash"] = eval_hash
                document["pyrit_version"] = version or LEGACY_PYRIT_VERSION
            updates.append({"result_id": result_id, "document": json.dumps(document)})
        bind.execute(update, updates)
        last_id = rows[-1].id


def _create_analytics_facts_index(*, dialect: str, hash_column: str) -> None:
    """Create the analytics facts index, keyed by the given identifier hash column."""
    if dialect == "sqlite":
        op.create_index(
            "ix_AttackResultEntries_analytics_facts_sqlite",
            _TABLE,
            [hash_column, "outcome", "targeted_harm_categories", "operation", "operator"],
        )
    else:
        op.create_index(
            "ix_AttackResultEntries_analytics_facts_mssql",
            _TABLE,
            [hash_column, "outcome", "operation", "operator"],
            mssql_include=["targeted_harm_categories"],
        )


def _drop_analytics_facts_index(*, dialect: str) -> None:
    """Drop the analytics facts index before its key column changes."""
    suffix = "sqlite" if dialect == "sqlite" else "mssql"
    op.drop_index(f"ix_AttackResultEntries_analytics_facts_{suffix}", table_name=_TABLE)


def upgrade() -> None:
    """Link inline identifiers, keep their evaluation hashes, and drop the inline column."""
    bind = op.get_bind()
    dialect = bind.dialect.name
    op.add_column(_TABLE, sa.Column(_EVAL_HASH_COLUMN, sa.String(64), nullable=True))
    _copy_eval_hashes(bind=bind)
    _link_inline_identifiers(bind=bind)
    _drop_analytics_facts_index(dialect=dialect)
    op.drop_column(_TABLE, _RESOLVED_COLUMN)
    # Drop natively, which SQLite memory's minimum SQLite version supports, not in batch mode:
    # rebuilding the SQLite table would turn the column foreign keys of earlier revisions into
    # table constraints their downgrades cannot drop.
    op.drop_column(_TABLE, _INLINE_COLUMN)
    _create_analytics_facts_index(dialect=dialect, hash_column="atomic_attack_identifier_hash")


def downgrade() -> None:
    """Restore inline identifiers from the identifier rows, then the computed lookup."""
    bind = op.get_bind()
    dialect = bind.dialect.name
    _drop_analytics_facts_index(dialect=dialect)
    op.add_column(_TABLE, sa.Column(_INLINE_COLUMN, sa.JSON(), nullable=True))
    _restore_inline_identifiers(bind=bind)
    op.drop_column(_TABLE, _EVAL_HASH_COLUMN)
    expression = (
        f"CONVERT(varchar(64), coalesce(atomic_attack_identifier_hash, JSON_VALUE({_INLINE_COLUMN}, '$.hash')))"
        if dialect == "mssql"
        else f"coalesce(atomic_attack_identifier_hash, json_extract({_INLINE_COLUMN}, '$.hash'))"
    )
    op.add_column(
        _TABLE,
        sa.Column(_RESOLVED_COLUMN, sa.String(64), sa.Computed(expression, persisted=False), nullable=True),
    )
    _create_analytics_facts_index(dialect=dialect, hash_column=_RESOLVED_COLUMN)
