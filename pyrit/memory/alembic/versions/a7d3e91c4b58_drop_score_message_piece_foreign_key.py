# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Drop the foreign key from ScoreEntries.prompt_request_response_id to PromptMemoryEntries.

Revision ID: a7d3e91c4b58
Revises: b4e7c1a9d2f6
Create Date: 2027-01-02 12:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "a7d3e91c4b58"
down_revision: str | None = "b4e7c1a9d2f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_COLUMN = "prompt_request_response_id"
_CONSTRAINT = "fk_score_entries_prompt_request_response_id"
# SQLite reflects the original key without a name, so batch mode needs a convention to address it.
_NAMING_CONVENTION = {"fk": "fk_score_entries_%(column_0_name)s"}


def upgrade() -> None:
    """
    Drop the key: a score is anchored to ``original_prompt_id``, which may name a piece that was never stored.

    Raises:
        RuntimeError: If the foreign key cannot be found.
    """
    keys = sa.inspect(op.get_bind()).get_foreign_keys("ScoreEntries")
    key = next((key for key in keys if key["constrained_columns"] == [_COLUMN]), None)
    if key is None:
        raise RuntimeError(f"ScoreEntries has no foreign key on {_COLUMN}.")

    with op.batch_alter_table("ScoreEntries", naming_convention=_NAMING_CONVENTION) as batch_op:
        batch_op.drop_constraint(key["name"] or _CONSTRAINT, type_="foreignkey")


def downgrade() -> None:
    """
    Restore the key.

    Raises:
        RuntimeError: If a score names a message piece that was never stored.
    """
    orphans = op.get_bind().scalar(
        sa.text(
            'SELECT COUNT(*) FROM "ScoreEntries" AS s WHERE s.prompt_request_response_id IS NOT NULL '
            'AND NOT EXISTS (SELECT 1 FROM "PromptMemoryEntries" AS p WHERE p.id = s.prompt_request_response_id)'
        )
    )
    if orphans:
        raise RuntimeError(
            f"Cannot restore the foreign key: {orphans} score(s) name a message piece that was never stored."
        )

    with op.batch_alter_table("ScoreEntries") as batch_op:
        batch_op.create_foreign_key(_CONSTRAINT, "PromptMemoryEntries", [_COLUMN], ["id"])
