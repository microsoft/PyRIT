# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Add agent call approvals and conversation leases.

Creates ``AgentCallEntries`` for proposed operations and adds a lease, held by a running turn or
approved call, to ``AgentConversationEntries``. Downgrading drops approvals and leases.

Revision ID: 3d5d59bf1fe0
Revises: a3d5c7e9f1b2
Create Date: 2026-12-23 12:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from pyrit.memory.memory_models import CustomUUID, UTCDateTime

revision: str = "3d5d59bf1fe0"
down_revision: str | None = "a3d5c7e9f1b2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create the call table and add the lease columns."""
    with op.batch_alter_table("AgentConversationEntries") as batch_op:
        batch_op.add_column(sa.Column("lease_holder_id", CustomUUID(), nullable=True))
        batch_op.add_column(sa.Column("lease_expires_at", UTCDateTime(), nullable=True))
    op.create_table(
        "AgentCallEntries",
        sa.Column("id", CustomUUID(), primary_key=True),
        sa.Column("conversation_id", CustomUUID(), nullable=False),
        sa.Column("tool_call_id", sa.Unicode(), nullable=False),
        sa.Column("sequence", sa.INTEGER(), nullable=False),
        sa.Column("operation", sa.Unicode(), nullable=False),
        sa.Column("arguments", sa.JSON(), nullable=False),
        sa.Column("review", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.Column("detail", sa.Unicode(), nullable=True),
        sa.Column("revises_proposal_id", CustomUUID(), nullable=True),
        sa.Column("superseded_by", CustomUUID(), nullable=True),
        sa.Column("decided_by", sa.Unicode(128), nullable=True),
        sa.Column("created_at", UTCDateTime(), nullable=False),
        sa.Column("decided_at", UTCDateTime(), nullable=True),
        sa.ForeignKeyConstraint(
            ["conversation_id"], ["AgentConversationEntries.id"], name="fk_agent_calls_conversation"
        ),
    )
    op.create_index("ix_AgentCallEntries_conversation_id_sequence", "AgentCallEntries", ["conversation_id", "sequence"])


def downgrade() -> None:
    """Drop the call table and the lease columns."""
    op.drop_index("ix_AgentCallEntries_conversation_id_sequence", table_name="AgentCallEntries")
    op.drop_table("AgentCallEntries")
    with op.batch_alter_table("AgentConversationEntries") as batch_op:
        batch_op.drop_column("lease_expires_at")
        batch_op.drop_column("lease_holder_id")
