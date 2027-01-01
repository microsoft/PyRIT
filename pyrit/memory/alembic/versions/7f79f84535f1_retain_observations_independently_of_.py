# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Retain observations independently of scores.

Revision ID: 7f79f84535f1
Revises: a3d5c7e9f1b2
Create Date: 2026-12-22 17:05:10.407010
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import mssql

# revision identifiers, used by Alembic.
revision: str = "7f79f84535f1"
down_revision: str | None = "a3d5c7e9f1b2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Keep existing observations score-owned and preserve exact observation timestamps."""
    op.add_column(
        "ObservationEntries",
        sa.Column("is_explicitly_retained", sa.Boolean(), server_default=sa.false(), nullable=False),
    )
    if op.get_bind().dialect.name == "mssql":
        op.alter_column(
            "ObservationEntries",
            "observed_at",
            existing_type=sa.DateTime(),
            type_=mssql.DATETIME2(precision=6),
            existing_nullable=False,
        )
        # A direct widening exposes DATETIME's fractional milliseconds (.003 becomes .003333).
        # Normalize only these legacy rows to the milliseconds previously returned to Python.
        op.execute(
            sa.text(
                """
                UPDATE [ObservationEntries]
                SET [observed_at] = CONVERT(
                    datetime2(6),
                    CONVERT(varchar(23), CONVERT(datetime, CONVERT(datetime2(6), [observed_at])), 121)
                )
                """
            )
        )


def downgrade() -> None:
    """
    Restore legacy storage only after preflighting ownership and timestamp fidelity.

    Raises:
        ValueError: If retained observations or timestamps would lose their existing guarantees.
    """
    connection = op.get_bind()
    retained = connection.execute(
        sa.text("SELECT COUNT(*) FROM ObservationEntries WHERE is_explicitly_retained = 1")
    ).scalar_one()
    if retained:
        raise ValueError("Remove explicitly retained observations before downgrading observation storage.")
    if connection.dialect.name == "mssql":
        lossy = connection.execute(
            sa.text(
                """
                SELECT COUNT(*) FROM [ObservationEntries]
                WHERE TRY_CONVERT(datetime, [observed_at]) IS NULL
                   OR [observed_at] <> CONVERT(
                       datetime2(6),
                       CONVERT(varchar(23), TRY_CONVERT(datetime, [observed_at]), 121)
                   )
                """
            )
        ).scalar_one()
        if lossy:
            raise ValueError("Observation timestamps cannot return to legacy DATETIME storage without loss.")
        op.alter_column(
            "ObservationEntries",
            "observed_at",
            existing_type=mssql.DATETIME2(precision=6),
            type_=sa.DateTime(),
            existing_nullable=False,
        )
    op.drop_column("ObservationEntries", "is_explicitly_retained", mssql_drop_default=True)
