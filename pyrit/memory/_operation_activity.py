# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Private query component that summarizes what was run for each operation."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import func, literal, null, select

from pyrit.memory.analytics_sql import JsonScalar
from pyrit.memory.memory_models import (
    AtomicAttackIdentifierEntry,
    AttackIdentifierEntry,
    AttackResultEntry,
    AttackTechniqueIdentifierEntry,
    ScenarioResultEntry,
    TargetIdentifierEntry,
    _linked_identifier_json,
)
from pyrit.models import OperationActivity, TargetIdentifier

if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Sequence

    from sqlalchemy import Row, Select
    from sqlalchemy.ext.asyncio import AsyncSession

    from pyrit.memory.memory_interface import MemoryInterface


class _OperationActivityQueries:
    """
    Private query builder for operation activity.

    The database groups attacks and scenario runs by operation, operator, and objective target, so only the few
    groups are read, never the results. Not exported from pyrit.memory.
    """

    def __init__(self, *, memory: MemoryInterface) -> None:
        """Inject MemoryInterface for session management."""
        self._memory = memory

    async def get_activity_async(self) -> dict[uuid.UUID, OperationActivity]:
        """
        Read and merge the attack and scenario-run groups of every operation.

        Returns:
            dict[uuid.UUID, OperationActivity]: Activity by operation ID, for operations with any.
        """
        async with await self._memory.get_session_async() as session:
            rows = [
                *(await session.execute(self._attack_groups())).all(),
                *(await session.execute(self._scenario_groups())).all(),
            ]
            models = await self._read_target_models_async(
                session=session, hashes=sorted({row.target_hash for row in rows if row.target_hash is not None})
            )
        groups: dict[uuid.UUID, list[Row[Any]]] = defaultdict(list)
        for row in rows:
            groups[row.operation_id].append(row)
        return {
            operation_id: self._merge(rows=operation_rows, models=models)
            for operation_id, operation_rows in groups.items()
        }

    @staticmethod
    def _attack_groups() -> Select[*tuple[Any, ...]]:
        """
        Group attacks, reaching the objective target through each attack's identifiers.

        An attack's ``timestamp`` moves with each change, so an attack created in the GUI also records when it
        started in its metadata.

        Returns:
            Select[Any]: One row per operation, operator, and objective target.
        """
        # SQL Server requires a JSON property to be projected before it is grouped or aggregated.
        attacks = (
            select(
                AttackResultEntry.operation_id,
                AttackResultEntry.operator,
                AttackIdentifierEntry.objective_target_hash.label("target_hash"),
                JsonScalar(AttackResultEntry.attack_metadata, "$.created_at").label("created_at"),
                AttackResultEntry.timestamp,
            )
            .select_from(AttackResultEntry)
            .outerjoin(
                AtomicAttackIdentifierEntry,
                AtomicAttackIdentifierEntry.hash == AttackResultEntry.atomic_attack_identifier_hash,
            )
            .outerjoin(
                AttackTechniqueIdentifierEntry,
                AttackTechniqueIdentifierEntry.hash == AtomicAttackIdentifierEntry.attack_technique_identifier_hash,
            )
            .outerjoin(
                AttackIdentifierEntry,
                AttackIdentifierEntry.hash == AttackTechniqueIdentifierEntry.attack_identifier_hash,
            )
            .where(AttackResultEntry.operation_id.is_not(None))
            .subquery()
        )
        return select(
            attacks.c.operation_id,
            attacks.c.operator,
            attacks.c.target_hash,
            func.count().label("attacks"),
            literal(0).label("scenario_runs"),
            func.min(attacks.c.created_at).label("created_at"),
            func.min(attacks.c.timestamp).label("first_timestamp"),
            func.max(attacks.c.timestamp).label("last_timestamp"),
        ).group_by(attacks.c.operation_id, attacks.c.operator, attacks.c.target_hash)

    @staticmethod
    def _scenario_groups() -> Select[*tuple[Any, ...]]:
        """
        Group scenario runs by when they started. Their attacks, which are grouped separately, show how long they ran.

        Returns:
            Select[Any]: One row per operation, operator, and objective target.
        """
        runs = (
            select(
                ScenarioResultEntry.operation_id,
                JsonScalar(ScenarioResultEntry.labels, "$.operator").label("operator"),
                ScenarioResultEntry.objective_target_identifier_hash.label("target_hash"),
                ScenarioResultEntry.timestamp,
            )
            .where(ScenarioResultEntry.operation_id.is_not(None))
            .subquery()
        )
        return select(
            runs.c.operation_id,
            runs.c.operator,
            runs.c.target_hash,
            literal(0).label("attacks"),
            func.count().label("scenario_runs"),
            null().label("created_at"),
            func.min(runs.c.timestamp).label("first_timestamp"),
            func.max(runs.c.timestamp).label("last_timestamp"),
        ).group_by(runs.c.operation_id, runs.c.operator, runs.c.target_hash)

    async def _read_target_models_async(self, *, session: AsyncSession, hashes: Sequence[str]) -> dict[str, list[str]]:
        """
        Name the underlying models of each target identifier.

        Args:
            session (AsyncSession): The open database session.
            hashes (Sequence[str]): Hashes of the target identifiers to read.

        Returns:
            dict[str, list[str]]: Model names by hash, without targets whose legacy identifier is unreadable.
        """
        stored: dict[str, Any] = {}
        batch_size = self._memory._MAX_BIND_VARS
        for start in range(0, len(hashes), batch_size):
            statement = select(TargetIdentifierEntry.hash, TargetIdentifierEntry.identifier_json).where(
                TargetIdentifierEntry.hash.in_(hashes[start : start + batch_size])
            )
            stored.update((row.hash, row.identifier_json) for row in (await session.execute(statement)).all())
        models: dict[str, list[str]] = {}
        for target_hash in hashes:
            identifier = _linked_identifier_json(
                identifier_hash=target_hash,
                row_found=target_hash in stored,
                identifier_json=stored.get(target_hash),
                link=f"An operation's activity links objective target {target_hash}",
                table="TargetIdentifiers",
                optional=True,
            )
            if identifier is not None:
                models[target_hash] = TargetIdentifier.model_validate(identifier).get_underlying_model_names()
        return models

    @staticmethod
    def _merge(*, rows: Sequence[Row[Any]], models: dict[str, list[str]]) -> OperationActivity:
        """
        Combine one operation's groups.

        Returns:
            OperationActivity: The operation's totals, names, and time span.
        """
        return OperationActivity(
            attacks=sum(row.attacks for row in rows),
            scenario_runs=sum(row.scenario_runs for row in rows),
            target_models=_sorted_names(name for row in rows for name in models.get(row.target_hash, [])),
            operators=_sorted_names(row.operator for row in rows if row.operator),
            first_activity_at=min(_started_at(row) for row in rows),
            last_activity_at=max(row.last_timestamp for row in rows),
        )


def _started_at(row: Row[Any]) -> datetime:
    """
    Read when the earliest activity of a group started.

    Returns:
        datetime: The earliest recorded creation time or timestamp.
    """
    if row.created_at is None:
        return row.first_timestamp
    return min(datetime.fromisoformat(row.created_at), row.first_timestamp)


def _sorted_names(names: Iterable[str]) -> list[str]:
    """
    Order distinct names alphabetically, ignoring case.

    Returns:
        list[str]: The names.
    """
    return sorted(set(names), key=lambda name: (name.casefold(), name))
