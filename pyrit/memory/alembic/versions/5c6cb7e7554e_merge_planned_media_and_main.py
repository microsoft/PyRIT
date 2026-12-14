# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Merge the planned seed group media flag and main.

Both branches change different tables, so the merge has no schema changes.

Revision ID: 5c6cb7e7554e
Revises: d43b1bcf9c56, cc714ae17d07
Create Date: 2026-12-01 16:00:00.000000
"""

from collections.abc import Sequence

revision: str = "5c6cb7e7554e"
down_revision: str | Sequence[str] | None = ("d43b1bcf9c56", "cc714ae17d07")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Join the two revision branches."""


def downgrade() -> None:
    """Split the two revision branches."""
