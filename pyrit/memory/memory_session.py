# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Transaction boundaries and last-reference cleanup for memory sessions."""

import asyncio
import uuid
from collections.abc import Callable, Sequence
from sqlite3 import Connection as SQLiteConnection
from typing import Any, TypeVar

from aiosqlite import Connection as AsyncSQLiteConnection
from sqlalchemy import delete, event, inspect, select
from sqlalchemy.orm import ORMExecuteState, Session, SessionTransaction
from sqlalchemy.util.concurrency import await_only

from pyrit.memory.memory_models import (
    ObservationEntry,
    ObservationMessagePieceEntry,
    PromptMemoryEntry,
    ScenarioPlanSeedGroupEntry,
    ScorableContentEntry,
    ScoreEntry,
    ScoreObservationEntry,
    SeedEntry,
)

Result = TypeVar("Result")


def _begin_sqlite_write(session: Session) -> None:
    """
    Start a physical SQLite transaction before validation reads.

    Raises:
        TypeError: If the SQLite session is not backed by a sqlite3 connection.
    """
    if session.get_bind().dialect.name == "sqlite":
        connection = session.connection()
        driver_connection = connection.connection.driver_connection
        if not isinstance(driver_connection, (SQLiteConnection, AsyncSQLiteConnection)):
            raise TypeError("SQLite memory requires a sqlite3 or aiosqlite connection.")
        if not driver_connection.in_transaction:
            connection.exec_driver_sql("BEGIN IMMEDIATE")


def run_off_event_loop(*, session: Session, compute: Callable[[], Result]) -> Result:
    """
    Run CPU-bound work in a thread when an event loop drives the session, so the loop stays responsive.

    Args:
        session (Session): The session of the current database operation.
        compute (Callable[[], Result]): The work. It must not use the session.

    Returns:
        Result: What the work returns.
    """
    return await_only(asyncio.to_thread(compute)) if session.get_bind().dialect.is_async else compute()


def _lock_observations(*, session: Session, observation_ids: Sequence[uuid.UUID | str]) -> set[str]:
    """
    Serialize reference changes on parent rows, including SQL Server FK inserts.

    Returns:
        set[str]: Existing observation IDs, locked until the transaction ends.
    """
    found: set[str] = set()
    requested = sorted({str(value) for value in observation_ids})
    is_mssql = session.get_bind().dialect.name == "mssql"
    # SQL Server needs deterministic parent-lock ordering; ORDER BY on a batched
    # SELECT does not guarantee lock acquisition order. SQLite already holds its writer lock.
    batch_size = 1 if is_mssql else MemorySession._MAX_BIND_VARS
    for start in range(0, len(requested), batch_size):
        statement = select(ObservationEntry.id).where(ObservationEntry.id.in_(requested[start : start + batch_size]))
        if is_mssql:
            statement = statement.with_hint(ObservationEntry, "WITH (XLOCK, HOLDLOCK)", dialect_name="mssql")
        found.update(str(value) for value in session.scalars(statement))
    return found


class MemorySession(Session):
    """A session that releases evidence only after its last score is removed."""

    _MAX_BIND_VARS = 500

    def flush(self, objects: Sequence[Any] | None = None) -> None:
        """
        Flush ORM changes and clean up unreferenced observations transactionally.

        Raises:
            ValueError: If a new score references an observation that no longer exists.
        """
        if self._flushing:
            super().flush(objects)
            return
        writes = [
            entry
            for entry in self.new | self.dirty | self.deleted
            if isinstance(entry, (SeedEntry, PromptMemoryEntry, ScorableContentEntry, ScenarioPlanSeedGroupEntry))
        ]
        if writes:
            from pyrit.memory.dataset_lifecycle import (
                entry_references_dataset_assets,
                lock_dataset_lifecycle,
                validate_dataset_reference_writes,
            )

            # Only seeds and media-bearing rows, including planned seed groups, can reference dataset assets.
            # Text-only message writes skip the global lifecycle lock so concurrent conversations are not serialized.
            references = [entry for entry in writes if entry_references_dataset_assets(entry)]
            if references:
                lock_dataset_lifecycle(self)
                validate_dataset_reference_writes(
                    session=self, entries=[entry for entry in references if entry not in self.deleted]
                )
            else:
                _begin_sqlite_write(self)
        with self.no_autoflush:
            removed = [entry for entry in self.deleted if isinstance(entry, ScoreEntry)]
            removed_links = [entry for entry in self.deleted if isinstance(entry, ScoreObservationEntry)]
            for entry in self.dirty | self.deleted:
                if isinstance(entry, ScoreEntry):
                    removed_links.extend(inspect(entry).attrs.observation_links.history.deleted)
            links = [entry for entry in self.new if isinstance(entry, ScoreObservationEntry)]
            if not removed and not removed_links and not links:
                super().flush(objects)
                return
            _begin_sqlite_write(self)
            candidates = {link.observation_id for link in removed_links if link.observation_id is not None}
            affected_score_ids = {entry.id for entry in removed} | {
                link.score_id for link in removed_links if link.score_id is not None
            }
            candidates.update(self._get_persisted_score_observation_ids(sorted(affected_score_ids, key=str)))
            new_ids = {
                link.observation_id if link.observation_id is not None else link.observation.id for link in links
            }
            found = _lock_observations(
                session=self,
                observation_ids=list(candidates | new_ids),
            )
            pending = {str(entry.id) for entry in self.new if isinstance(entry, ObservationEntry)}
            if missing := {str(value) for value in new_ids} - found - pending:
                raise ValueError(f"Score references observations not found in memory: {sorted(missing)}.")
            super().flush(objects)
            self._delete_remaining_score_links([entry for entry in removed if inspect(entry).deleted])
            self._delete_unreferenced_observations(candidates)

    def _get_persisted_score_observation_ids(self, score_ids: Sequence[uuid.UUID]) -> set[uuid.UUID]:
        """
        Find affected scores' observations without relying on cached relationships.

        Returns:
            set[uuid.UUID]: Persisted observation IDs to check after deleting the links.
        """
        candidates: set[uuid.UUID] = set()
        for start in range(0, len(score_ids), self._MAX_BIND_VARS):
            statement = select(ScoreObservationEntry.observation_id).where(
                ScoreObservationEntry.score_id.in_(score_ids[start : start + self._MAX_BIND_VARS])
            )
            if self.get_bind().dialect.name == "mssql":
                statement = statement.with_hint(ScoreObservationEntry, "WITH (UPDLOCK, HOLDLOCK)", dialect_name="mssql")
            candidates.update(self.scalars(statement))
        return candidates

    def _delete_remaining_score_links(self, scores: Sequence[ScoreEntry]) -> None:
        """Remove links missed by ORM cascades when database FK cascades are disabled."""
        score_ids = [entry.id for entry in scores]
        for start in range(0, len(score_ids), self._MAX_BIND_VARS):
            self.execute(
                delete(ScoreObservationEntry).where(
                    ScoreObservationEntry.score_id.in_(score_ids[start : start + self._MAX_BIND_VARS])
                )
            )

    def _delete_unreferenced_observations(self, observation_ids: set[uuid.UUID]) -> None:
        """
        Release score-owned evidence after its final link disappears.

        Args:
            observation_ids (set[uuid.UUID]): Locked parent IDs affected by removed score links.
        """
        # Parent X locks (or SQLite's writer lock) survive until commit. An FK insert
        # cannot race the last-reference check and cascade-delete a new score's link.
        for observation_id in sorted(observation_ids, key=str):
            retained = self.scalar(
                select(ObservationEntry.is_explicitly_retained).where(ObservationEntry.id == observation_id)
            )
            if retained:
                continue
            referenced = (
                select(ScoreObservationEntry.score_id)
                .where(ScoreObservationEntry.observation_id == observation_id)
                .limit(1)
            )
            if self.scalar(referenced) is not None:
                continue
            self.execute(
                delete(ObservationMessagePieceEntry).where(
                    ObservationMessagePieceEntry.observation_id == observation_id
                )
            )
            self.execute(delete(ObservationEntry).where(ObservationEntry.id == observation_id))


@event.listens_for(Session, "before_flush")
def _set_seed_positions(session: Session, *_: Any) -> None:
    """Record the order of new seeds, also in the plain session of a custom backend."""
    from pyrit.memory.dataset_lifecycle import get_next_seed_position

    # The session lists new entries in the order they were added.
    new_seeds = [entry for entry in session.new if isinstance(entry, SeedEntry)]
    if new_seeds:
        for position, seed in enumerate(new_seeds, start=get_next_seed_position(session)):
            seed.position = position


@event.listens_for(MemorySession, "after_transaction_end")
def _release_dataset_lock_state(session: Session, transaction: SessionTransaction) -> None:
    if transaction.parent is None:
        session.info.pop("dataset_lifecycle_locked", None)
        session.info.pop("dataset_upload_id", None)


@event.listens_for(MemorySession, "do_orm_execute", retval=True)
def _guard_bulk_media_writes(state: ORMExecuteState) -> Any:
    """
    Include Core/bulk seed and message updates in the same reference protocol.

    Returns:
        Any: The original SQLAlchemy execution result.
    """
    table = getattr(state.statement, "table", None)
    table_name = getattr(table, "name", None)
    if not (state.is_insert or state.is_update or state.is_delete) or table_name not in {
        SeedEntry.__tablename__,
        PromptMemoryEntry.__tablename__,
        ScorableContentEntry.__tablename__,
        ScenarioPlanSeedGroupEntry.__tablename__,
    }:
        return state.invoke_statement()
    from pyrit.memory.dataset_lifecycle import (
        lock_dataset_lifecycle,
        planned_media_key_counts,
        reserved_seed_state,
        validate_stored_dataset_references,
    )

    lock_dataset_lifecycle(state.session)
    if state.is_delete:
        return state.invoke_statement()
    with state.session.begin_nested():
        reserved_seeds = reserved_seed_state(state.session) if table_name == SeedEntry.__tablename__ else None
        planned_before = (
            planned_media_key_counts(state.session) if table_name == ScenarioPlanSeedGroupEntry.__tablename__ else None
        )
        result = state.invoke_statement()
        validate_stored_dataset_references(state.session, reserved_seeds=reserved_seeds, planned_before=planned_before)
    return result
