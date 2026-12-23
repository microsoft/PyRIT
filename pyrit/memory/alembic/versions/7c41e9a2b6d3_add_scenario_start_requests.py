# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Add idempotent scenario start requests.

Creates ``ScenarioStartRequestEntries``, which binds a client's start request ID to its caller,
its request, and the run it started. Downgrading drops the records.

Revision ID: 7c41e9a2b6d3
Revises: 3d5d59bf1fe0
Create Date: 2026-12-23 13:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from pyrit.memory.memory_models import CustomUUID, UTCDateTime

revision: str = "7c41e9a2b6d3"
down_revision: str | None = "3d5d59bf1fe0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create the start request table."""
    op.create_table(
        "ScenarioStartRequestEntries",
        sa.Column("id", CustomUUID(), primary_key=True),
        sa.Column("caller_principal", sa.Unicode(128), nullable=True),
        sa.Column("request_sha256", sa.String(64), nullable=False),
        sa.Column("scenario_result_id", sa.Unicode(), nullable=True),
        sa.Column("created_at", UTCDateTime(), nullable=False),
    )


def downgrade() -> None:
    """Drop the start request table."""
    op.drop_table("ScenarioStartRequestEntries")
