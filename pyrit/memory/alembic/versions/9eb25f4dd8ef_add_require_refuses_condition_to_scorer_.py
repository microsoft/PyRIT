# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Add the refusal scorer's require_refuses_condition to scorer identifiers.

Revision ID: 9eb25f4dd8ef
Revises: c7d9e1f3a5b2
Create Date: 2026-12-09 14:12:09.007367
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "9eb25f4dd8ef"
down_revision: str | None = "c7d9e1f3a5b2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add storage for the refusal scorer's require_refuses_condition."""
    with op.batch_alter_table("ScorerIdentifiers") as batch_op:
        batch_op.add_column(sa.Column("require_refuses_condition", sa.Boolean(), nullable=True))


def downgrade() -> None:
    """Remove storage for the refusal scorer's require_refuses_condition."""
    with op.batch_alter_table("ScorerIdentifiers") as batch_op:
        batch_op.drop_column("require_refuses_condition")
