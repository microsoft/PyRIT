# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Merge agent conversations and main.

Both branches change different tables, so the merge has no schema changes.

Revision ID: 76e379ad846d
Revises: 4a7c2e9f1b36, ffd3cf3adbd9
Create Date: 2026-12-17 18:21:34.256543
"""

from collections.abc import Sequence

revision: str = "76e379ad846d"
down_revision: str | Sequence[str] | None = ("4a7c2e9f1b36", "ffd3cf3adbd9")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Join the two revision branches."""


def downgrade() -> None:
    """Split the two revision branches."""
