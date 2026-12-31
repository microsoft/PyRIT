# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Add the HTTP error-status version to TargetIdentifiers.

Revision ID: a9d3f7c1e5b2
Revises: c2e4a6b8d0f3
Create Date: 2026-12-30 18:30:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "a9d3f7c1e5b2"
down_revision: str | None = "c2e4a6b8d0f3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add the column. Stored targets have no version, because they predate the check, so it stays empty."""
    with op.batch_alter_table("TargetIdentifiers") as batch_op:
        batch_op.add_column(sa.Column("error_status_version", sa.INTEGER(), nullable=True))


def downgrade() -> None:
    """Remove the column. The value stays in ``identifier_json``."""
    with op.batch_alter_table("TargetIdentifiers") as batch_op:
        batch_op.drop_column("error_status_version")
