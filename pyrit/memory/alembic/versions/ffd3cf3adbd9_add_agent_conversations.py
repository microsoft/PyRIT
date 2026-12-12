# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Add Co-PyRIT agent conversations.

Creates ``AgentConversationEntries`` for each conversation's header. Its messages are
``PromptMemoryEntries`` rows with the conversation's ID.

Revision ID: ffd3cf3adbd9
Revises: c7d9e1f3a5b2
Create Date: 2026-11-17 12:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from pyrit.memory.memory_models import CustomUUID, UTCDateTime

# revision identifiers, used by Alembic.
revision: str = "ffd3cf3adbd9"
down_revision: str | None = "c7d9e1f3a5b2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create the agent conversation table."""
    op.create_table(
        "AgentConversationEntries",
        sa.Column("id", CustomUUID(), primary_key=True),
        sa.Column("operator", sa.Unicode(128), nullable=True),
        sa.Column("owner_principal", sa.Unicode(128), nullable=True),
        sa.Column("title", sa.Unicode(200), nullable=False),
        sa.Column("created_at", UTCDateTime(), nullable=False),
        sa.Column("updated_at", UTCDateTime(), nullable=False),
        sa.Column("pyrit_version", sa.String(), nullable=True),
    )
    op.create_index(
        "ix_AgentConversationEntries_operator_updated_at_id",
        "AgentConversationEntries",
        ["operator", "updated_at", "id"],
    )
    op.create_index("ix_AgentConversationEntries_updated_at_id", "AgentConversationEntries", ["updated_at", "id"])


def downgrade() -> None:
    """Drop the agent conversation table."""
    op.drop_index("ix_AgentConversationEntries_updated_at_id", table_name="AgentConversationEntries")
    op.drop_index("ix_AgentConversationEntries_operator_updated_at_id", table_name="AgentConversationEntries")
    op.drop_table("AgentConversationEntries")
