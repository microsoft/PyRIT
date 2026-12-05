# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Add agent conversations and their messages.

Creates ``AgentConversationEntries`` for each conversation's header and
``AgentMessageEntries`` for its messages, one serialized ``MessagePiece`` per row.
Agent messages are kept apart from ``PromptMemoryEntries``.

Revision ID: ffd3cf3adbd9
Revises: 5c6cb7e7554e
Create Date: 2026-11-17 12:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from pyrit.memory.memory_models import CustomUUID, UTCDateTime

# revision identifiers, used by Alembic.
revision: str = "ffd3cf3adbd9"
down_revision: str | None = "5c6cb7e7554e"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create the agent conversation and message tables."""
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
    op.create_table(
        "AgentMessageEntries",
        sa.Column("id", CustomUUID(), primary_key=True),
        sa.Column("conversation_id", CustomUUID(), nullable=False),
        sa.Column("sequence", sa.INTEGER(), nullable=False),
        sa.Column("piece", sa.JSON(), nullable=False),
        sa.Column("pyrit_version", sa.String(), nullable=True),
        sa.ForeignKeyConstraint(
            ["conversation_id"], ["AgentConversationEntries.id"], name="fk_agent_messages_conversation"
        ),
    )
    op.create_index(
        "ix_AgentMessageEntries_conversation_sequence_id",
        "AgentMessageEntries",
        ["conversation_id", "sequence", "id"],
    )


def downgrade() -> None:
    """Drop the agent conversation and message tables."""
    op.drop_index("ix_AgentMessageEntries_conversation_sequence_id", table_name="AgentMessageEntries")
    op.drop_table("AgentMessageEntries")
    op.drop_index("ix_AgentConversationEntries_updated_at_id", table_name="AgentConversationEntries")
    op.drop_index("ix_AgentConversationEntries_operator_updated_at_id", table_name="AgentConversationEntries")
    op.drop_table("AgentConversationEntries")
