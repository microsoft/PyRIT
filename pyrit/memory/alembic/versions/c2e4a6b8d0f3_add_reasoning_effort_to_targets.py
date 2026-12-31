# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Add the reasoning effort to TargetIdentifiers.

Revision ID: c2e4a6b8d0f3
Revises: 7f79f84535f1
Create Date: 2026-12-29 12:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c2e4a6b8d0f3"
down_revision: str | None = "7f79f84535f1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add the column, and fill it for stored targets that already record a reasoning effort."""
    with op.batch_alter_table("TargetIdentifiers") as batch_op:
        batch_op.add_column(sa.Column("reasoning_effort", sa.String(), nullable=True))
    # One stored identifier that is not strict JSON, such as one holding NaN, must not stop the upgrade.
    if op.get_bind().dialect.name == "mssql":
        value, readable = "JSON_VALUE(identifier_json, '$.reasoning_effort')", "ISJSON(identifier_json) = 1"
    else:
        value, readable = "json_extract(identifier_json, '$.reasoning_effort')", "json_valid(identifier_json)"
    op.execute(sa.text(f'UPDATE "TargetIdentifiers" SET reasoning_effort = {value} WHERE {readable}'))


def downgrade() -> None:
    """Remove the column. The value stays in ``identifier_json``."""
    with op.batch_alter_table("TargetIdentifiers") as batch_op:
        batch_op.drop_column("reasoning_effort")
