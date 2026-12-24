# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Private query component that summarizes what was run for each operation."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError
from sqlalchemy import func, literal, select

from pyrit.memory._scenario_history import latest_scenario_activity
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

logger = logging.getLogger(__name__)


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
            target_names = await self._read_target_names_async(
                session=session, hashes=sorted({row.target_hash for row in rows if row.target_hash is not None})
            )
        groups: dict[uuid.UUID, list[Row[Any]]] = defaultdict(list)
        for row in rows:
            groups[row.operation_id].append(row)
        return {
            operation_id: self._merge(rows=operation_rows, target_names=target_names)
            for operation_id, operation_rows in groups.items()
        }

    @staticmethod
    def _attack_groups() -> Select[*tuple[Any, ...]]:
        """
        Group attacks, reaching the objective target through each attack's identifiers.

        Returns:
            Select[Any]: One row per operation, operator, and objective target.
        """
        return (
            select(
                AttackResultEntry.operation_id,
                AttackResultEntry.operator,
                AttackIdentifierEntry.objective_target_hash.label("target_hash"),
                func.count().label("attacks"),
                literal(0).label("scenario_runs"),
                func.max(AttackResultEntry.timestamp).label("last_activity_at"),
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
            .group_by(
                AttackResultEntry.operation_id, AttackResultEntry.operator, AttackIdentifierEntry.objective_target_hash
            )
        )

    @staticmethod
    def _scenario_groups() -> Select[*tuple[Any, ...]]:
        """
        Group scenario runs. Their attacks are grouped separately.

        Returns:
            Select[Any]: One row per operation, operator, and objective target.
        """
        # SQL Server requires a JSON property to be projected before it is grouped, and can't aggregate a subquery.
        runs = (
            select(
                ScenarioResultEntry.operation_id,
                JsonScalar(ScenarioResultEntry.labels, "$.operator").label("operator"),
                ScenarioResultEntry.objective_target_identifier_hash.label("target_hash"),
                latest_scenario_activity().label("last_activity_at"),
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
            func.max(runs.c.last_activity_at).label("last_activity_at"),
        ).group_by(runs.c.operation_id, runs.c.operator, runs.c.target_hash)

    async def _read_target_names_async(self, *, session: AsyncSession, hashes: Sequence[str]) -> dict[str, list[str]]:
        """
        Name what each target identifier sends to.

        Args:
            session (AsyncSession): The open database session.
            hashes (Sequence[str]): Hashes of the target identifiers to read.

        Returns:
            dict[str, list[str]]: Target names by hash. As in scan history, a target whose identifier is unreadable
                is left out.
        """
        stored: dict[str, Any] = {}
        batch_size = self._memory._MAX_BIND_VARS
        for start in range(0, len(hashes), batch_size):
            statement = select(TargetIdentifierEntry.hash, TargetIdentifierEntry.identifier_json).where(
                TargetIdentifierEntry.hash.in_(hashes[start : start + batch_size])
            )
            stored.update((row.hash, row.identifier_json) for row in (await session.execute(statement)).all())
        names: dict[str, list[str]] = {}
        for target_hash in hashes:
            identifier = _linked_identifier_json(
                identifier_hash=target_hash,
                row_found=target_hash in stored,
                identifier_json=stored.get(target_hash),
                link=f"An operation's activity links objective target {target_hash}",
                table="TargetIdentifiers",
                optional=True,
            )
            if identifier is None:
                continue
            try:
                names[target_hash] = TargetIdentifier.model_validate(identifier).get_model_or_class_names()
            except ValidationError:
                logger.warning("Objective target %s has invalid persisted metadata; omitting its name.", target_hash)
        return names

    @staticmethod
    def _merge(*, rows: Sequence[Row[Any]], target_names: dict[str, list[str]]) -> OperationActivity:
        """
        Combine one operation's groups.

        Returns:
            OperationActivity: The operation's totals, names, and latest activity.
        """
        return OperationActivity(
            attacks=sum(row.attacks for row in rows),
            scenario_runs=sum(row.scenario_runs for row in rows),
            targets=_sorted_names(name for row in rows for name in target_names.get(row.target_hash, [])),
            operators=_sorted_names(row.operator for row in rows if row.operator),
            last_activity_at=max(row.last_activity_at for row in rows),
        )


def _sorted_names(names: Iterable[str]) -> list[str]:
    """
    Order distinct names alphabetically, ignoring case.

    Returns:
        list[str]: The names.
    """
    return sorted(set(names), key=lambda name: (name.casefold(), name))
