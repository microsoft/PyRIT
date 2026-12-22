# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Merge agent conversations and the identifier tables migration.

Both branches change different tables, so the merge has no schema changes.

Revision ID: d5446ff64bef
Revises: 76e379ad846d, b8e2d4f6a0c3
Create Date: 2026-12-21 16:43:36.314803
"""

from collections.abc import Sequence

revision: str = "d5446ff64bef"
down_revision: str | Sequence[str] | None = ("76e379ad846d", "b8e2d4f6a0c3")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Join the two revision branches."""


def downgrade() -> None:
    """Split the two revision branches."""
