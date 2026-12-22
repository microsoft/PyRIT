# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Index seeds by dataset name, so reading one dataset doesn't scan every stored seed.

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
    with op.batch_alter_table(_TABLE) as batch_op:
        batch_op.alter_column(
            "dataset_name", existing_type=sa.Unicode(), type_=sa.Unicode(_MAX_LENGTH), existing_nullable=True
        )
    op.create_index(_INDEX, _TABLE, ["dataset_name"])


def downgrade() -> None:
    """Drop the index and restore unbounded dataset names."""
    op.drop_index(_INDEX, table_name=_TABLE)
    with op.batch_alter_table(_TABLE) as batch_op:
        batch_op.alter_column(
            "dataset_name", existing_type=sa.Unicode(_MAX_LENGTH), type_=sa.Unicode(), existing_nullable=True
        )


def _reject_long_names() -> None:
    """
    Stop before the shorter column could truncate a stored name or fail with a database error.

    Raises:
        ValueError: If a stored dataset name is longer than 256 characters.
    """
    connection = op.get_bind()
    # DATALENGTH counts bytes, two for each NVARCHAR unit, and unlike LEN it counts trailing spaces.
    length = "DATALENGTH(dataset_name) / 2" if connection.dialect.name == "mssql" else "length(dataset_name)"
    names = (
        connection.execute(sa.text(f'SELECT DISTINCT dataset_name FROM "{_TABLE}" WHERE {length} > {_MAX_LENGTH}'))
        .scalars()
        .all()
    )
    if names:
        raise ValueError(
            f"{len(names)} stored dataset name(s) are longer than {_MAX_LENGTH} characters, the most this release "
            "stores. Rename or delete these datasets with the release that stored them, then upgrade again: "
            + ", ".join(repr(name) for name in names)
        )
