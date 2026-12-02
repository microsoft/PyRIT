# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Merge the finding edit versions and main.

Both branches change different tables, so the merge has no schema changes.

Revision ID: b4e8d2a6c951
Revises: 8c2d4e6f0a13, 5c6cb7e7554e
Create Date: 2026-12-02 16:00:00.000000
"""

from collections.abc import Sequence

revision: str = "b4e8d2a6c951"
down_revision: str | Sequence[str] | None = ("8c2d4e6f0a13", "5c6cb7e7554e")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Join the two revision branches."""


def downgrade() -> None:
    """Split the two revision branches."""
