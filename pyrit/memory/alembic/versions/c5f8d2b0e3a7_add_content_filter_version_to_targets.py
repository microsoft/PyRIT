# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Add the completion content-filter version to TargetIdentifiers.

Revision ID: c5f8d2b0e3a7
Revises: b4e7c1a9d2f6
Create Date: 2027-01-01 17:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c5f8d2b0e3a7"
down_revision: str | None = "b4e7c1a9d2f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add the column. Stored targets have no version, because they predate it, so it stays empty."""
    with op.batch_alter_table("TargetIdentifiers") as batch_op:
        batch_op.add_column(sa.Column("content_filter_version", sa.INTEGER(), nullable=True))


def downgrade() -> None:
    """Remove the column. The value stays in ``identifier_json``."""
    with op.batch_alter_table("TargetIdentifiers") as batch_op:
        batch_op.drop_column("content_filter_version")
