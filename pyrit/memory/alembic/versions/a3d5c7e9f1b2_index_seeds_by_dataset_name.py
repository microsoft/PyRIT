# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Index seeds by dataset name, so reading one dataset doesn't scan every stored seed.

On SQL Server the index also holds the columns that dataset lists, summaries, and pages read, about a
tenth of the table, so they don't read whole seeds.

SQL Server can't index unbounded text, so dataset names are limited to 256 characters, as in the
other tables that store them.

Revision ID: a3d5c7e9f1b2
Revises: d5446ff64bef
Create Date: 2026-12-22 14:30:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "a3d5c7e9f1b2"
down_revision: str | Sequence[str] | None = "d5446ff64bef"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "SeedPromptEntries"
_INDEX = "ix_SeedPromptEntries_dataset_name"
_MAX_LENGTH = 256


def upgrade() -> None:
    """Limit dataset names to 256 characters and index them."""
    _reject_long_names()
    _change_name_length(old=None, new=_MAX_LENGTH)
    op.create_index(
        _INDEX,
        _TABLE,
        ["dataset_name"],
        mssql_include=["prompt_group_id", "seed_type", "role", "data_type", "origin", "harm_categories", "date_added"],
    )


def downgrade() -> None:
    """Drop the index and restore unbounded dataset names."""
    op.drop_index(_INDEX, table_name=_TABLE)
    _change_name_length(old=_MAX_LENGTH, new=None)


def _change_name_length(*, old: int | None, new: int | None) -> None:
    """Change the length of the name column and nothing else."""
    connection = op.get_bind()
    collation = None
    if connection.dialect.name == "mssql":
        # SQL Server resets a changed column to the database's collation unless the statement names one.
        query = f"SELECT collation_name FROM sys.columns WHERE object_id = OBJECT_ID('{_TABLE}') AND name = :name"
        collation = connection.execute(sa.text(query), {"name": "dataset_name"}).scalar_one()
    with op.batch_alter_table(_TABLE) as batch_op:
        batch_op.alter_column(
            "dataset_name",
            existing_type=sa.Unicode(old),
            type_=sa.Unicode(new, collation=collation),
            existing_nullable=True,
        )


def _reject_long_names() -> None:
    """
    Stop before the shorter column could truncate a stored name or fail with a database error.

    Raises:
        ValueError: If a stored dataset name is longer than 256 characters.
    """
    connection = op.get_bind()
    # The limit counts UTF-16 units, as NVARCHAR does, so characters such as emoji count twice. DATALENGTH counts
    # them, and unlike LEN it counts trailing spaces. SQLite counts UTF-8 bytes, never fewer, so its candidates are
    # measured below; its count of characters would stop at a NUL.
    length = (
        "DATALENGTH(dataset_name) / 2" if connection.dialect.name == "mssql" else "length(CAST(dataset_name AS BLOB))"
    )
    candidates = connection.execute(
        sa.text(f'SELECT DISTINCT dataset_name FROM "{_TABLE}" WHERE {length} > {_MAX_LENGTH}')
    ).scalars()
    names = [name for name in candidates if len(name.encode("utf-16-le")) // 2 > _MAX_LENGTH]
    if names:
        raise ValueError(
            f"{len(names)} stored dataset name(s) are longer than {_MAX_LENGTH} characters, the most this release "
            "stores. With PyRIT 1.2.1, save any seeds you want to keep and delete these datasets from Python with "
            "memory.remove_seeds_from_memory_async(dataset_name=...). Then upgrade again, and add the saved seeds "
            "back under shorter names: " + ", ".join(repr(name) for name in names)
        )
