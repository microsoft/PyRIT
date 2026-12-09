# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Merge the legacy atomic identifier nesting and main.

Both branches change different tables, so the merge has no schema changes.

Revision ID: 2356bc84ba53
Revises: 5c6cb7e7554e, f2c6a8e0b419
Create Date: 2026-12-02 05:39:43.000000
"""

from collections.abc import Sequence

revision: str = "2356bc84ba53"
down_revision: str | Sequence[str] | None = ("5c6cb7e7554e", "f2c6a8e0b419")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Join the two revision branches."""


def downgrade() -> None:
    """Split the two revision branches."""
