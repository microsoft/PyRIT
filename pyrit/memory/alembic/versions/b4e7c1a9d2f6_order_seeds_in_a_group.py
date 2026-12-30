# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Record the order of the seeds in a seed group.

The pieces of one message share a sequence and their IDs are random, so nothing stored said which came first.

Revision ID: b4e7c1a9d2f6
Revises: 7f79f84535f1
Create Date: 2026-12-29 20:30:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b4e7c1a9d2f6"
down_revision: str | Sequence[str] | None = "7f79f84535f1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "SeedPromptEntries"
_INDEX = "ix_SeedPromptEntries_position"


def upgrade() -> None:
    """Add the position, and fill it in where the database still knows the order."""
    op.add_column(_TABLE, sa.Column("position", sa.INTEGER(), nullable=True))
    if op.get_bind().dialect.name == "sqlite":
        # SQLite numbers rows as they are added. SQL Server keeps rows by ID, so it can't tell.
        op.execute(sa.text(f'UPDATE "{_TABLE}" SET position = rowid'))
    op.create_index(_INDEX, _TABLE, ["position"])


def downgrade() -> None:
    """Remove the position."""
    with op.batch_alter_table(_TABLE) as batch_op:
        batch_op.drop_index(_INDEX)
        batch_op.drop_column("position")
