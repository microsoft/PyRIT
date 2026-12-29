# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Add an optional summary to operations.

Revision ID: b6e1f4a8c302
Revises: a3d5c7e9f1b2
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b6e1f4a8c302"
down_revision: str | None = "a3d5c7e9f1b2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Start existing operations with an empty summary."""
    op.add_column("OperationEntries", sa.Column("summary", sa.Unicode(), nullable=False, server_default=""))


def downgrade() -> None:
    """Remove operation summaries."""
    with op.batch_alter_table("OperationEntries") as batch_op:
        batch_op.drop_column("summary", mssql_drop_default=True)
