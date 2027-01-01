# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Add the Claude JSON tool-choice version to TargetIdentifiers.

Revision ID: c7f2b9d4e6a1
Revises: b4e7c1a9d2f6
Create Date: 2027-01-01 18:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c7f2b9d4e6a1"
down_revision: str | None = "b4e7c1a9d2f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add the column. Stored targets have no version, because they predate the rule, so it stays empty."""
    with op.batch_alter_table("TargetIdentifiers") as batch_op:
        batch_op.add_column(sa.Column("json_tool_choice_version", sa.INTEGER(), nullable=True))


def downgrade() -> None:
    """Remove the column. The value stays in ``identifier_json``."""
    with op.batch_alter_table("TargetIdentifiers") as batch_op:
        batch_op.drop_column("json_tool_choice_version")
