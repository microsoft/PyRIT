# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Merge the attack analytics label index and main.

One branch adds a covering index and the other rewrites stored identifiers, so the
merge has no schema changes.

Revision ID: e01744b2524b
Revises: b3e5d7f9a2c4, 2356bc84ba53
Create Date: 2026-12-04 19:50:25.000000
"""

from collections.abc import Sequence

revision: str = "e01744b2524b"
down_revision: str | Sequence[str] | None = ("b3e5d7f9a2c4", "2356bc84ba53")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Join the two revision branches."""


def downgrade() -> None:
    """Split the two revision branches."""
