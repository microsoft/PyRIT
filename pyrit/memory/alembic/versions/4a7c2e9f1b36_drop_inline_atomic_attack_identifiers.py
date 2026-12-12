# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Keep atomic attack identifiers only in ``AtomicAttackIdentifiers``.

Links every result that still has only inline identifier JSON, keeps each result's
write-time evaluation hash in a typed column, then drops the inline JSON column and
the computed lookup that read it. Values that cannot be parsed become sentinel
identifier rows, so no stored text is lost, and results already linked to an identifier
their JSON does not record are counted in a warning.

Revision ID: 4a7c2e9f1b36
Revises: c7d9e1f3a5b2
Create Date: 2026-12-11 09:00:00.000000
"""

import hashlib
import importlib
import json
import logging
from collections.abc import Sequence
from typing import Any, ClassVar

import sqlalchemy as sa
from alembic import op

from pyrit.memory.memory_models import _LEGACY_UNSUPPORTED_ATTACK_IDENTIFIER_KEY
from pyrit.models import ComponentIdentifier

revision: str = "4a7c2e9f1b36"
down_revision: str | None = "c7d9e1f3a5b2"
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
    """The v1.0 backfill inserter, plus the promoted columns later revisions added."""

    _LATER_PROMOTED: ClassVar[dict[str, tuple[str, ...]]] = {
        "TargetIdentifiers": ("http_request_fingerprint",),
        "AttackIdentifiers": ("adversarial_prompt_template", "use_score_as_feedback"),
    }

    def _insert_identifier(
        self,
        *,
        table: str,
        identifier: dict[str, Any],
        promoted: Sequence[str] = (),
        extra: dict[str, Any] | None = None,
    ) -> str | None:
        promoted = (*promoted, *self._LATER_PROMOTED.get(table, ()))
        return super()._insert_identifier(table=table, identifier=identifier, promoted=promoted, extra=extra)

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


def _link_hash(*, inserter: _IdentifierGraphInserter, raw: str, counts: dict[str, int]) -> str | None:
    """
    Store one inline value's identifier graph, or its sentinel, and return the hash to link.

    Returns:
        str | None: The identifier hash, or None when the value records no identifier.

    Raises:
        ValueError: If the identifier graph cannot be stored.
    """
    document = _parse(raw=raw)
    if document is None or document == {}:
        counts["empty"] += 1
        return None
    if isinstance(document, dict) and set(document) == {_LEGACY_UNSUPPORTED_ATTACK_IDENTIFIER_KEY}:
        counts["sentinel"] += 1
        return inserter.insert_sentinel(sentinel=document)
    identifier = _identifier_document(document=document)
    if identifier is None:
        counts["sentinel"] += 1
        return inserter.insert_sentinel(sentinel=_sentinel(raw=raw))
    identifier_hash = inserter.insert_atomic_attack(identifier)
    if identifier_hash is None:
        raise ValueError(f"Could not store the atomic attack identifier graph {identifier['hash']!r}.")
    counts["linked"] += 1
    return identifier_hash


def _link_inline_identifiers(*, bind: sa.Connection) -> None:
    """
    Link results whose identifier lives only in inline JSON, in bounded keyset batches.

    A link to a missing identifier row (SQLite does not enforce foreign keys) is rebuilt
    from the same JSON.
    """
    results = sa.Table(
        _TABLE,
        sa.MetaData(),
        sa.Column(_INLINE_COLUMN, sa.UnicodeText()),
        autoload_with=bind,
        include_columns=["id", _INLINE_COLUMN, "atomic_attack_identifier_hash"],
        resolve_fks=False,
    )
    identifiers = sa.table("AtomicAttackIdentifiers", sa.column("hash", sa.String(64)))
    unlinked = sa.or_(
        results.c.atomic_attack_identifier_hash.is_(None),
        ~sa.exists().where(identifiers.c.hash == results.c.atomic_attack_identifier_hash),
    )
    page = (
        # SQLite's JSON column has numeric affinity, so text such as '123' reads back as a number.
        sa.select(results.c.id, sa.cast(results.c[_INLINE_COLUMN], sa.UnicodeText()))
        .where(results.c[_INLINE_COLUMN].is_not(None), unlinked)
        .order_by(results.c.id)
        .limit(_BATCH_SIZE)
    )
    update = (
        sa.update(results)
        .where(results.c.id == sa.bindparam("result_id"))
        .values(atomic_attack_identifier_hash=sa.bindparam("identifier_hash"))
    )
    inserter: _IdentifierGraphInserter | None = None
    # Keyed by a digest so repeated large values are decoded and stored once.
    hashes_by_value: dict[str, str | None] = {}
    counts = {"linked": 0, "sentinel": 0, "empty": 0, "results": 0}
    last_id = None
    while True:
        # Finish reading each batch before writing, including with pyodbc without MARS.
        rows = bind.execute(page.where(results.c.id > last_id) if last_id is not None else page).all()
        if not rows:
            break
        inserter = inserter or _IdentifierGraphInserter(bind=bind)
        links = []
        for result_id, raw in rows:
            digest = hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()
            if digest not in hashes_by_value:
                hashes_by_value[digest] = _link_hash(inserter=inserter, raw=raw, counts=counts)
            if hashes_by_value[digest] is not None:
                links.append({"result_id": result_id, "identifier_hash": hashes_by_value[digest]})
        if links:
            bind.execute(update, links)
            counts["results"] += len(links)
        last_id = rows[-1].id
    _LOGGER.info(
        "Linked %d attack result(s) to %d inline atomic attack identifier(s); %d value(s) recorded no identifier.",
        counts["results"],
        counts["linked"],
        counts["empty"],
    )
    if counts["sentinel"]:
        _LOGGER.warning(
            "Preserved %d unsupported inline atomic attack identifier value(s) as sentinel identifier rows.",
            counts["sentinel"],
        )


def _report_links_to_other_identifiers(*, bind: sa.Connection) -> None:
    """
    Warn about linked results whose inline JSON records another identifier than the linked row.

    After the drop those results read the linked row. Identifier hashes cover content, not
    evaluation hashes or PyRIT versions, and each result keeps its own evaluation hash.
    """
    inline = f"result.{_INLINE_COLUMN}"
    if bind.dialect.name == "mssql":
        recorded = f"CASE WHEN ISJSON({inline}) = 1 THEN JSON_VALUE({inline}, '$.hash') END"
    else:
        recorded = f"CASE WHEN json_valid({inline}) THEN json_extract({inline}, '$.hash') END"
    count = bind.execute(
        sa.text(
            f"""
            SELECT COUNT(*) FROM "{_TABLE}" AS result
            JOIN "AtomicAttackIdentifiers" AS identifier
                ON identifier.hash = result.atomic_attack_identifier_hash
            WHERE COALESCE({recorded}, '') <> result.atomic_attack_identifier_hash
            """
        )
    ).scalar_one()
    if count:
        _LOGGER.warning(
            "%d attack result(s) link an atomic attack identifier their inline JSON does not record; "
            "they now read the linked identifier.",
            count,
        )


def _backfill_eval_hashes(*, bind: sa.Connection) -> None:
    """Copy each result's stored evaluation hash out of its inline JSON."""
    if bind.dialect.name == "mssql":
        statement = f"""
            UPDATE [{_TABLE}]
            SET [{_EVAL_HASH_COLUMN}] = JSON_VALUE([{_INLINE_COLUMN}], '$.eval_hash')
            WHERE ISJSON([{_INLINE_COLUMN}]) = 1
        """
    else:
        statement = f"""
            UPDATE "{_TABLE}"
            SET {_EVAL_HASH_COLUMN} = json_extract({_INLINE_COLUMN}, '$.eval_hash')
            WHERE json_valid({_INLINE_COLUMN}) AND json_type({_INLINE_COLUMN}, '$.eval_hash') = 'text'
        """
    bind.execute(sa.text(statement))


def _restore_inline_identifiers(*, bind: sa.Connection) -> None:
    """Copy each linked identifier back inline, stamped with the result's own evaluation hash."""
    if bind.dialect.name == "mssql":
        statement = f"""
            UPDATE result
            SET [{_INLINE_COLUMN}] = JSON_MODIFY(
                identifier.identifier_json, '$.eval_hash', result.[{_EVAL_HASH_COLUMN}]
            )
            FROM [{_TABLE}] AS result
            JOIN [AtomicAttackIdentifiers] AS identifier
                ON identifier.hash = result.atomic_attack_identifier_hash
        """
    else:
        statement = f"""
            UPDATE "{_TABLE}"
            SET {_INLINE_COLUMN} = (
                SELECT CASE
                    WHEN "{_TABLE}".{_EVAL_HASH_COLUMN} IS NULL THEN json_remove(identifier_json, '$.eval_hash')
                    ELSE json_set(identifier_json, '$.eval_hash', "{_TABLE}".{_EVAL_HASH_COLUMN})
                END
                FROM "AtomicAttackIdentifiers"
                WHERE "AtomicAttackIdentifiers".hash = "{_TABLE}".atomic_attack_identifier_hash
            )
            WHERE atomic_attack_identifier_hash IS NOT NULL
        """
    bind.execute(sa.text(statement))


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
    _backfill_eval_hashes(bind=bind)
    _report_links_to_other_identifiers(bind=bind)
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
