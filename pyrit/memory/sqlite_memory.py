# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
import sqlite3
import threading
import uuid
import weakref
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import closing
from contextvars import ContextVar
from itertools import chain
from pathlib import Path
from sqlite3 import Connection as SQLiteConnection
from sqlite3 import Cursor as SQLiteCursor
from types import TracebackType
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from sqlalchemy import and_, case, create_engine, event, func, insert, or_, select, text
from sqlalchemy.engine import AdaptedConnection, ExceptionContext
from sqlalchemy.engine.base import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.orm import InstrumentedAttribute, sessionmaker
from sqlalchemy.orm.session import Session
from sqlalchemy.pool import StaticPool
from sqlalchemy.util.concurrency import greenlet_spawn

from pyrit.common import Singleton
from pyrit.common.path import DB_DATA_PATH
from pyrit.memory.analytics_sql import UnicodeCaseFold, UnicodeLower, text_match, validate_text_search
from pyrit.memory.dataset_lifecycle import (
    get_next_seed_position,
    lock_dataset_lifecycle,
    validate_dataset_reference_writes,
)
from pyrit.memory.memory_interface import MemoryInterface
from pyrit.memory.memory_models import (
    AtomicAttackIdentifierEntry,
    AtomicAttackSeedIdentifierEntry,
    AttackResultEntry,
    Base,
    PromptMemoryEntry,
    ScenarioResultEntry,
    SeedEntry,
    UTCDateTime,
)
from pyrit.memory.memory_session import MemorySession, run_off_event_loop
from pyrit.memory.storage import DiskStorageIO, StorageIO
from pyrit.models import ConversationStats

if TYPE_CHECKING:
    from sqlalchemy.engine import Connection

logger = logging.getLogger(__name__)
_sqlite_session_cleanup: ContextVar[bool] = ContextVar("sqlite_session_cleanup", default=False)


class _CursorClosingSQLiteConnection(SQLiteConnection):
    """A native SQLite connection that finalizes live cursors before disconnecting."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._cursors: weakref.WeakSet[SQLiteCursor] = weakref.WeakSet()

    def cursor(self, *args: Any, **kwargs: Any) -> SQLiteCursor:
        return self._track_cursor(super().cursor(*args, **kwargs))

    def execute(self, *args: Any, **kwargs: Any) -> SQLiteCursor:
        return self._track_cursor(super().execute(*args, **kwargs))

    def executemany(self, *args: Any, **kwargs: Any) -> SQLiteCursor:
        return self._track_cursor(super().executemany(*args, **kwargs))

    def executescript(self, *args: Any, **kwargs: Any) -> SQLiteCursor:
        return self._track_cursor(super().executescript(*args, **kwargs))

    def close(self) -> None:
        for cursor in tuple(self._cursors):
            cursor.close()
        self._cursors.clear()
        super().close()

    def _track_cursor(self, cursor: SQLiteCursor) -> SQLiteCursor:
        self._cursors.add(cursor)
        return cursor


async def _finish_sqlite_cleanup_async(cleanup: Awaitable[None]) -> asyncio.CancelledError | None:
    """
    Drain SQLite cleanup and retain cancellation received while waiting.

    Returns:
        asyncio.CancelledError | None: The first cancellation received during cleanup.
    """
    task = asyncio.ensure_future(cleanup)
    cancellation: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as error:
            if cancellation is None:
                cancellation = error
        except Exception:
            break
    try:
        task.result()
    except Exception as error:
        if cancellation is not None:
            raise cancellation from error
        raise
    return cancellation


def _cleanup_interrupted_sqlite_connection(context: ExceptionContext) -> None:
    execution_context, connection = context.execution_context, context.connection
    cancelled = isinstance(context.original_exception, asyncio.CancelledError)
    if connection is None or not (cancelled or _sqlite_session_cleanup.get()):
        return
    # The public interface has empty slots, but implementations expose these writable flags.
    context.is_disconnect = True  # type: ignore[ty:missing-slot]
    context.invalidate_pool_on_disconnect = False  # type: ignore[ty:missing-slot]
    dbapi_connection = connection.connection.dbapi_connection
    if not isinstance(dbapi_connection, AdaptedConnection):
        raise TypeError("Async SQLite memory requires an adapted driver connection.")
    cursor = execution_context.cursor if execution_context is not None else None

    def close_and_invalidate() -> None:
        # SQLAlchemy skips cursor cleanup on cancellation. SQLite keeps an active
        # statement's transaction lock even after its connection is closed.
        if cursor is not None:
            cursor.close()
        connection.invalidate(context.original_exception)

    try:
        dbapi_connection.run_async(lambda _: _finish_sqlite_cleanup_async(greenlet_spawn(close_and_invalidate)))
    except (asyncio.CancelledError, Exception) as error:
        if cancelled:
            cause = (
                error.__cause__ if isinstance(error, asyncio.CancelledError) and error.__cause__ is not None else error
            )
            raise context.original_exception from cause
        raise


class _SQLiteAsyncSession(AsyncSession):
    def __init__(
        self, *, engine: AsyncEngine, storage: StorageIO | None, release: Callable[[], None] | None = None
    ) -> None:
        super().__init__(bind=engine, sync_session_class=MemorySession, info={"dataset_storage_io": storage})
        self._release: Callable[[], None] | None = release

    async def close(self) -> None:  # pyrit-async-suffix-exempt
        try:
            cancellation = await _finish_sqlite_cleanup_async(self._close_session_async())
        finally:
            if self._release is not None:
                release, self._release = self._release, None
                release()
        if cancellation is not None:
            raise cancellation

    async def __aexit__(
        self,
        type_: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            await self.close()
        except asyncio.CancelledError as error:
            if isinstance(value, asyncio.CancelledError):
                cause = error.__cause__ if error.__cause__ is not None else value.__cause__
                raise value from cause
            raise
        except Exception as error:
            if isinstance(value, asyncio.CancelledError):
                raise value from error
            raise

    async def _close_session_async(self) -> None:
        # A failed rollback must discard its connection before the ORM drops
        # the transaction reference and before exclusive access is released.
        token = _sqlite_session_cleanup.set(True)
        try:
            await super().close()
        finally:
            _sqlite_session_cleanup.reset(token)


def _metadata_entry_matches(*, entries: Any, key: str, value: Any) -> list[Any]:
    """
    Build the conditions matching one metadata key and value in a json_each() table.

    json_each() reports JSON true as the integer 1 and false as 0, so the value alone can't tell a
    bool from a number. Its ``type`` column can, so a bool filter matches only JSON true or false,
    an int filter only JSON integers and a str filter only JSON strings, as the SQL Server
    implementation does.

    Returns:
        list[Any]: The SQLAlchemy conditions for the key, the value and its JSON kind.
    """
    conditions = [entries.c.key == key]
    if isinstance(value, bool):
        return [*conditions, entries.c.type == ("true" if value else "false")]
    conditions.append(entries.c.value == value)
    if isinstance(value, int):
        conditions.append(entries.c.type == "integer")
    elif isinstance(value, str):
        conditions.append(entries.c.type == "text")
    return conditions


class SQLiteMemory(MemoryInterface, metaclass=Singleton):
    """
    A memory interface that uses SQLite as the backend database.

    This class provides functionality to insert, query, and manage conversation data
    using SQLite. It supports both file-based and in-memory databases.

    Cancellation finalizes active cursors and closes interrupted connections before
    returning to the caller. Session cleanup also finishes under repeated cancellation.
    Failed disconnects and session rollbacks preserve the original cancellation
    and expose cleanup failures as its cause.

    File-backed databases wait up to 2 minutes for locks held by other connections
    before failing with ``database is locked``.

    Note: this is replacing the old DuckDB implementation.
    """

    DEFAULT_DB_FILE_NAME = "pyrit.db"
    # SQLite has a single write lock, and one save holds it from start to end so that no reader sees part of a
    # dataset. The 554,762 Python package names take about 40 seconds.
    _FILE_BUSY_TIMEOUT_SECONDS: ClassVar[float] = 120.0
    # Random seed IDs touch pages all over their index. A large insert that doesn't fit in SQLite's 2 MB default
    # keeps rereading them, with the write lock held.
    _INSERT_CACHE_KIB: ClassVar[int] = 16 * 1024
    # Memory migrations drop columns natively and analytics materializes reused projections;
    # SQLite added both in 3.35, and 3.35.5 fixed defects in the new DROP COLUMN.
    _MINIMUM_SQLITE_VERSION: ClassVar[tuple[int, int, int]] = (3, 35, 5)

    def __init__(
        self,
        *,
        db_path: Path | str | None = None,
        verbose: bool = False,
        skip_schema_migration: bool = False,
        silent: bool = False,
        _defer_initialization: bool = False,
    ) -> None:
        """
        Initialize the SQLiteMemory instance.

        Args:
            db_path (Path | str | None): Path to the SQLite database file.
                Defaults to "pyrit.db".
            verbose (bool): Whether to enable verbose logging.
                Defaults to False.
            skip_schema_migration (bool): Whether to skip schema migration.
                Defaults to False.
            silent (bool): If True, suppresses schema migration console output.
                Defaults to False.
        """
        self._require_supported_sqlite()
        super().__init__()

        if db_path == ":memory:":
            self.db_path: Path | str = ":memory:"
        else:
            self.db_path = Path(db_path or Path(DB_DATA_PATH, self.DEFAULT_DB_FILE_NAME)).resolve()
        self.results_path = str(DB_DATA_PATH)
        self._memory_uri = f"file:pyrit-{uuid.uuid4().hex}?mode=memory&cache=shared&uri=true"
        self._skip_schema_migration = skip_schema_migration
        self._silent = silent
        self._keepalive: Connection | None = None
        self._verbose = verbose

        # Shared-cache SQLite does not wait on table locks. Serialize whole transactions
        # across sync callers and all event loops, not just within each connection pool.
        self._connection_lock = threading.RLock() if self.db_path == ":memory:" else None
        self._transaction_lock = threading.Lock() if self.db_path == ":memory:" else None
        # Queues each event loop's async sessions. Keyed by the loop's engine, so disposing the engine drops the queue.
        self._session_turns: weakref.WeakKeyDictionary[AsyncEngine, asyncio.Lock] = weakref.WeakKeyDictionary()
        self._sync_session_depth = 0
        self._sync_session_thread: int | None = None

        self.engine = self._create_engine(has_echo=verbose)
        self.SessionFactory = sessionmaker(bind=self.engine, class_=MemorySession)
        if not _defer_initialization:
            self._initialize_schema()
            self._initialized = True

    @classmethod
    def _require_supported_sqlite(cls) -> None:
        """
        Fail before connecting when Python links an SQLite older than memory supports.

        Raises:
            RuntimeError: If the linked SQLite library is older than the minimum version.
        """
        if sqlite3.sqlite_version_info < cls._MINIMUM_SQLITE_VERSION:
            required = ".".join(str(part) for part in cls._MINIMUM_SQLITE_VERSION)
            raise RuntimeError(
                f"SQLite memory requires SQLite {required} or newer, but this Python links SQLite "
                f"{sqlite3.sqlite_version}. Use a uv- or conda-managed Python, which bundles a newer SQLite."
            )

    def _initialize_schema(self) -> None:
        if self.engine is None:
            raise RuntimeError("Engine is not initialized.")
        if self.db_path == ":memory:" and self._keepalive is None:
            self._keepalive = self.engine.connect()
        if not self._skip_schema_migration:
            self._run_schema_migration(silent=self._silent)

    def _create_async_engine(self) -> AsyncEngine:
        database = self._memory_uri if self.db_path == ":memory:" else str(self.db_path)
        connect_args: dict[str, Any] = {"factory": _CursorClosingSQLiteConnection}
        kwargs: dict[str, Any] = {"connect_args": connect_args}
        if self.db_path == ":memory:":
            kwargs["poolclass"] = StaticPool
        else:
            connect_args["timeout"] = self._FILE_BUSY_TIMEOUT_SECONDS
            # Operations that wait for the lock keep their connections, so the pool must wait as long.
            kwargs["pool_timeout"] = self._FILE_BUSY_TIMEOUT_SECONDS
        engine = create_async_engine(f"sqlite+aiosqlite:///{database}", echo=self._verbose, **kwargs)
        self._register_analytics_lower(engine=engine.sync_engine)
        event.listen(engine.sync_engine, "handle_error", _cleanup_interrupted_sqlite_connection)
        return engine

    @staticmethod
    def _unicode_lower(value: str | int | float | bytes | None) -> str | None:
        """
        Lowercase SQLite text with Unicode rules, retaining NULL semantics.

        Returns:
            str | None: The folded value, or SQL NULL.
        """
        return str(value).lower() if value is not None else None

    @staticmethod
    def _unicode_casefold(value: str | int | float | bytes | None) -> str | None:
        """
        Casefold SQLite text per character, retaining NULL semantics.

        Returns:
            str | None: The folded value, or SQL NULL.
        """
        return str(value).casefold() if value is not None else None

    @staticmethod
    def _register_analytics_lower(*, engine: Engine) -> None:
        """Install the Unicode fold functions for analytics and JSON filters on every pooled SQLite connection."""

        @event.listens_for(engine, "connect")
        def register(dbapi_connection: Any, connection_record: Any) -> None:
            dbapi_connection.create_function(
                UnicodeLower.SQLITE_FUNCTION_NAME, 1, SQLiteMemory._unicode_lower, deterministic=True
            )
            dbapi_connection.create_function(
                UnicodeCaseFold.SQLITE_FUNCTION_NAME, 1, SQLiteMemory._unicode_casefold, deterministic=True
            )

    async def get_session_async(self) -> AsyncSession:
        """
        Create a session with cancellation-safe SQLite cleanup.

        In-memory sessions also have exclusive access to the shared database.

        Returns:
            AsyncSession: A session that finishes cleanup before releasing exclusive access.

        Raises:
            NotImplementedError: If a custom sync session hook has not been migrated.
            RuntimeError: If this thread already holds a synchronous session.
        """
        if self._uses_legacy_session_override():
            raise NotImplementedError("Override get_session_async when customizing the legacy get_session hook.")
        if self._sync_session_thread == threading.get_ident():
            raise RuntimeError("Close the synchronous memory session before opening an async session on this thread.")
        connection_lock = self._transaction_lock
        if connection_lock is None:
            return _SQLiteAsyncSession(engine=self._get_async_engine(), storage=self.results_storage_io)
        # A session keeps its loop's turn until it closes, so tasks on one loop wait without polling. Only the
        # task whose turn it is polls, for a session held by another loop or a synchronous caller. Several polling
        # tasks can keep each other spinning on Windows before Python 3.13, where asyncio's clock is coarser than
        # the poll interval, and starve the session they wait for.
        turn = self._session_turns.setdefault(self._get_async_engine(), asyncio.Lock())
        await turn.acquire()
        try:
            while not connection_lock.acquire(blocking=False):
                await asyncio.sleep(0.01)
        except BaseException:
            turn.release()
            raise

        def release() -> None:
            connection_lock.release()
            turn.release()

        try:
            return _SQLiteAsyncSession(
                engine=self._get_async_engine(), storage=self.results_storage_io, release=release
            )
        except BaseException:
            release()
            raise

    def _uses_legacy_session_override(self) -> bool:
        return super()._uses_legacy_session_override() or (
            type(self).get_session is not MemoryInterface.get_session
            and type(self).get_session_async is SQLiteMemory.get_session_async
        )

    def _dispose_sync_engine(self) -> None:
        if self._keepalive is not None:
            self._keepalive.close()
            self._keepalive = None
        super()._dispose_sync_engine()

    def _init_storage_io(self) -> None:
        # Handles disk-based storage for SQLite local memory.
        self.results_storage_io = DiskStorageIO()

    def _create_engine(self, *, has_echo: bool) -> Engine:
        """
        Create the SQLAlchemy engine for SQLite.

        Creates an engine bound to the specified database file. The `has_echo` parameter
        controls the verbosity of SQL execution logging.

        For in-memory databases, the sync pool and each async pool connect to an
        instance-specific named database. A keepalive connection preserves its
        contents while async pools are closed between event loops.

        Args:
            has_echo (bool): Flag to enable detailed SQL execution logging.

        Returns:
            Engine: The SQLAlchemy engine bound to the SQLite database.

        Raises:
            SQLAlchemyError: If there's an issue creating the engine.
        """
        try:
            extra_kwargs: dict[str, Any] = {}

            if self.db_path == ":memory:":
                # Use StaticPool so every checkout returns the same underlying
                # DBAPI connection, keeping all threads on a single in-memory
                # database.  ``check_same_thread=False`` is required because
                # the connection will be shared across threads.
                extra_kwargs["poolclass"] = StaticPool
                extra_kwargs["connect_args"] = {"check_same_thread": False}
            else:
                extra_kwargs["connect_args"] = {"timeout": self._FILE_BUSY_TIMEOUT_SECONDS}

            database = self._memory_uri if self.db_path == ":memory:" else str(self.db_path)
            engine = create_engine(f"sqlite:///{database}", echo=has_echo, **extra_kwargs)
            self._register_analytics_lower(engine=engine)
            logger.info(f"Engine created successfully for database: {self.db_path}")
            return engine
        except SQLAlchemyError as e:
            logger.exception(f"Error creating the engine for the database: {e}")
            raise

    def _insert_seed_entries(self, *, session: Session, entries: Sequence[SeedEntry]) -> None:
        """
        Insert many seeds per statement, so that saving a large dataset doesn't lock out other writers.

        After each statement, sqlite3 waits for Python's global interpreter lock. While a scan keeps the event
        loop busy that takes milliseconds, and SQLite's only write lock is held meanwhile. With one statement
        per seed, other writers time out.

        Args:
            session (Session): The session whose transaction stores the seeds.
            entries (Sequence[SeedEntry]): The new rows. They are not attached to the session.
        """
        if not entries:
            return
        dialect = session.get_bind().dialect
        # Convert the values first, so that adding seeds doesn't hold the write lock meanwhile.
        converters = [
            (column.key, column.type.dialect_impl(dialect).bind_processor(dialect) or (lambda value: value))
            for column in SeedEntry.__table__.columns
        ]
        rows = run_off_event_loop(
            session=session,
            compute=lambda: [[convert(getattr(entry, key)) for key, convert in converters] for entry in entries],
        )
        insert_into, placeholders = str(insert(SeedEntry).compile(dialect=dialect)).split(" VALUES ")

        def insert_rows(batches: list[list[list[Any]]]) -> None:
            statement = f"{insert_into} VALUES {', '.join([placeholders] * len(batches[0]))}"
            session.connection().exec_driver_sql(statement, [tuple(chain.from_iterable(batch)) for batch in batches])

        session.connection().exec_driver_sql(f"PRAGMA cache_size = -{self._INSERT_CACHE_KIB}")
        # Statements on the connection skip the session's own reference checks, so make them here.
        lock_dataset_lifecycle(session)
        validate_dataset_reference_writes(session=session, entries=entries)
        # The rows were converted before the lock, and another save may have added seeds since.
        position_index = SeedEntry.__table__.columns.keys().index("position")
        for position, row in enumerate(rows, start=get_next_seed_position(session)):
            row[position_index] = position
        size = dialect.insertmanyvalues_max_parameters // len(converters)
        batches = [rows[start : start + size] for start in range(0, len(rows), size)]
        # The driver runs batches of one size together, so only the last, shorter one needs its own statement.
        if len(batches) > 1:
            insert_rows(batches[:-1])
        insert_rows(batches[-1:])

    def _get_message_pieces_prompt_metadata_conditions(self, *, prompt_metadata: dict[str, str | int]) -> list[Any]:
        """
        Generate SQLAlchemy filter conditions for filtering conversation pieces by prompt metadata.

        Match literal object keys through json_each(), without interpreting keys as JSON paths.
        Each filter value matches only stored values of its own JSON kind, as on SQL Server.

        Returns:
            list: A list of SQLAlchemy conditions.
        """
        conditions = []
        metadata_entries = func.json_each(PromptMemoryEntry.prompt_metadata).table_valued("key", "value", "type")
        for key, value in prompt_metadata.items():
            conditions.append(
                select(1)
                .select_from(metadata_entries)
                .where(*_metadata_entry_matches(entries=metadata_entries, key=key, value=value))
                .correlate(PromptMemoryEntry)
                .exists()
            )
        return conditions

    def _get_seed_metadata_conditions(self, *, metadata: dict[str, str | int]) -> Any:
        """
        Generate SQLAlchemy filter conditions for filtering seed prompts by metadata.

        Match literal object keys through json_each(), without interpreting keys as JSON paths.
        Each filter value matches only stored values of its own JSON kind, as on SQL Server.

        Returns:
            Any: A SQLAlchemy condition matching every requested metadata key and value.
        """
        metadata_entries = func.json_each(SeedEntry.prompt_metadata).table_valued("key", "value", "type")
        conditions = [
            select(1)
            .select_from(metadata_entries)
            .where(*_metadata_entry_matches(entries=metadata_entries, key=key, value=value))
            .correlate(SeedEntry)
            .exists()
            for key, value in metadata.items()
        ]
        return and_(*conditions)

    def _get_condition_json_property_match(
        self,
        *,
        json_column: InstrumentedAttribute[Any],
        property_path: str,
        value: str | None = None,
        value_pattern: str | None = None,
        partial_match: bool = False,
        case_sensitive: bool = False,
    ) -> Any:
        """
        Return a SQLite DB condition for matching a value at a given path within a JSON object.

        Args:
            json_column (InstrumentedAttribute[Any]): The JSON-backed model field to query.
            property_path (str): The JSON path for the property to match.
            value (str | None): The string value to match, exactly unless partial_match is True.
            value_pattern (str | None): A full case-insensitive LIKE pattern instead of value.
            partial_match (bool): Whether value is a case-insensitive literal substring. Defaults to False.
            case_sensitive (bool): Whether the match should be case-sensitive. Defaults to False.

        Returns:
            Any: A SQLAlchemy condition for the backend-specific JSON query.

        Raises:
            ValueError: If filters conflict, a pattern is invalid, or an exact value is absent.
        """
        raw = func.json_extract(json_column, property_path)
        validate_text_search(value=value, pattern=value_pattern)
        if partial_match and case_sensitive:
            raise ValueError("case_sensitive is not reliably supported with partial_match across all backends")
        if value_pattern is not None and (partial_match or case_sensitive):
            raise ValueError("Cannot use value_pattern with partial_match or case_sensitive")
        if partial_match or value_pattern is not None:
            return text_match(column=raw, value=value, pattern=value_pattern)
        if value is None:
            raise ValueError("An exact JSON property match requires value")
        if case_sensitive:
            extracted_value, target = raw, value
        else:
            extracted_value, target = UnicodeLower(raw), value.lower()

        return extracted_value == target

    def _get_condition_json_array_match(
        self,
        *,
        json_column: InstrumentedAttribute[Any],
        property_path: str,
        array_element_path: str | None = None,
        array_to_match: Sequence[str],
        match_mode: Literal["all", "any"] = "all",
    ) -> Any:
        """
        Return a SQLite DB condition for matching an array at a given path within a JSON object.

        Args:
            json_column (InstrumentedAttribute[Any]): The JSON-backed SQLAlchemy field to query.
            property_path (str): The JSON path for the target array.
            array_element_path (str | None): An optional JSON path applied to each array item before matching.
            array_to_match (Sequence[str]): The array that must match the extracted JSON array values.
                Combination semantics for multiple entries are controlled by ``match_mode``.
                If ``array_to_match`` is empty, the condition matches only if the target is also an
                empty array or None (overloaded "absence" semantics, regardless of ``match_mode``).
            match_mode (Literal["all", "any"]): How to combine multiple entries in ``array_to_match``.
                ``"all"`` (default) requires every listed value to be present in the JSON array.
                ``"any"`` requires at least one listed value to be present.

        Returns:
            Any: A database-specific SQLAlchemy condition.
        """
        array_expr = func.json_extract(json_column, property_path)
        if len(array_to_match) == 0:
            return or_(
                json_column.is_(None),
                array_expr.is_(None),
                array_expr == "[]",
            )

        uid = self._uid()
        table_name = json_column.class_.__tablename__
        column_name = json_column.key
        pp_param = f"property_path_{uid}"
        sp_param = f"array_element_path_{uid}"
        element = f"json_extract(value, :{sp_param})" if array_element_path else "value"
        # SQLite's LOWER folds ASCII only; match the Unicode folding applied to the values below.
        value_expression = f"{UnicodeLower.SQLITE_FUNCTION_NAME}({element})"

        conditions = []
        bindparams_dict: dict[str, str] = {pp_param: property_path}
        if array_element_path:
            bindparams_dict[sp_param] = array_element_path

        for index, match_value in enumerate(array_to_match):
            mv_param = f"mv_{uid}_{index}"
            conditions.append(
                f"""EXISTS(SELECT 1 FROM json_each(
                        json_extract("{table_name}".{column_name}, :{pp_param}))
                        WHERE {value_expression} = :{mv_param})"""
            )
            bindparams_dict[mv_param] = match_value.lower()

        joiner = " OR " if match_mode == "any" else " AND "
        combined = joiner.join(conditions)
        return text(f"({combined})").bindparams(**bindparams_dict)

    def get_all_table_models(self) -> list[type[Base]]:
        """
        Return a list of all table models used in the database by inspecting the Base registry.

        Returns:
            list[Base]: A list of SQLAlchemy model classes.
        """
        # The '__subclasses__()' method returns a list of all subclasses of Base, which includes table models
        return Base.__subclasses__()

    def _get_sync_session(self) -> Session:
        """
        Provide a SQLAlchemy session for transactional operations.

        For an in-memory database every session borrows the same DBAPI connection, so the
        session is handed out under a lock that is only released when it is closed. That keeps
        a whole transaction, not just a single statement, isolated from the other threads.

        Returns:
            Session: A SQLAlchemy session bound to the engine.

        Raises:
            RuntimeError: If acquiring a session would block an event loop.
        """
        session = self.SessionFactory(info={"dataset_storage_io": self.results_storage_io})
        connection_lock = self._connection_lock
        if connection_lock is None:
            return session

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_event_loop = False
        else:
            on_event_loop = True

        if not connection_lock.acquire(blocking=not on_event_loop):
            raise RuntimeError("A synchronous memory session cannot wait on an event loop. Use the async API.")
        if self._sync_session_depth == 0:
            assert self._transaction_lock is not None
            if not self._transaction_lock.acquire(blocking=not on_event_loop):
                connection_lock.release()
                raise RuntimeError("A synchronous memory session cannot overlap an async session. Use the async API.")
        self._sync_session_depth += 1
        self._sync_session_thread = threading.get_ident()
        close_session = session.close
        released = False
        owner_thread = threading.get_ident()

        def release_once() -> None:
            # Also runs if the session is discarded without being closed, so one caller that
            # forgets cannot leave the lock held and stall every other thread forever.
            nonlocal released
            if released:
                return
            if threading.get_ident() != owner_thread:
                logger.warning("An in-memory session was discarded by a thread that did not open it.")
                return
            released = True
            self._sync_session_depth -= 1
            if self._sync_session_depth == 0:
                self._sync_session_thread = None
                assert self._transaction_lock is not None
                self._transaction_lock.release()
            try:
                connection_lock.release()
            except RuntimeError:
                logger.warning("An in-memory session was discarded by a thread that did not open it.")

        def close_and_release() -> None:
            try:
                close_session()
            finally:
                release_once()

        session.close = close_and_release  # type: ignore[ty:invalid-assignment]
        weakref.finalize(session, release_once)
        return session

    def _print_schema(self) -> None:
        """
        Print the schema of all tables in the SQLite database.
        """
        print("Database Schema:")
        print("================")
        for table_name, table in Base.metadata.tables.items():
            print(f"\nTable: {table_name}")
            print("-" * (len(table_name) + 7))  # +7 to align to be under header ("table: " is 7 chars)
            for column in table.columns:
                nullable = "NULL" if column.nullable else "NOT NULL"
                default = f" DEFAULT {column.default}" if column.default else ""
                print(f"  {column.name}: {column.type} {nullable}{default}")

    def _get_attack_result_label_condition(self, *, labels: dict[str, str | Sequence[str]]) -> Any:
        """
        SQLite implementation for filtering AttackResults by labels.
        Uses json_extract() function specific to SQLite.

        Matches labels directly on the AttackResultEntry.

        Keys are AND-combined. For each key, a string value is an equality match;
        a sequence value is an OR-within-key match (any listed value matches).
        Empty sequences are no-ops (no constraint on that key).

        Returns:
            Any: A SQLAlchemy condition for filtering by labels.
        """
        per_key_are_conditions = []
        for key, raw_value in labels.items():
            values = [raw_value] if isinstance(raw_value, str) else list(raw_value)
            if not values:
                continue
            are_col = func.json_extract(AttackResultEntry.labels, f'$."{key}"')
            per_key_are_conditions.append(are_col.in_(values))

        return and_(
            AttackResultEntry.labels.isnot(None),
            *per_key_are_conditions,
        )

    def _get_attack_result_literal_label_condition(self, *, labels: dict[str, str | Sequence[str]]) -> Any:
        """
        SQLite implementation that matches label names literally through json_each().

        Returns:
            Any: A SQLAlchemy condition for filtering by labels.
        """
        label_entries = func.json_each(AttackResultEntry.labels).table_valued("key", "value")
        per_key_conditions = []
        for key, raw_value in labels.items():
            values = [raw_value] if isinstance(raw_value, str) else list(raw_value)
            if not values:
                continue
            per_key_conditions.append(
                select(1)
                .select_from(label_entries)
                .where(label_entries.c.key == key, label_entries.c.value.in_(values))
                .correlate(AttackResultEntry)
                .exists()
            )
        return and_(AttackResultEntry.labels.isnot(None), *per_key_conditions)

    def _execute_get_unique_attack_class_names(self) -> list[str]:
        """
        SQLite implementation: extract unique class_name values from the
        atomic attack identifiers stored results link to.

        Returns:
            Sorted list of unique attack class name strings.
        """
        class_name = func.json_extract(
            AtomicAttackIdentifierEntry.identifier_json, "$.children.attack_technique.children.attack.class_name"
        )
        statement = (
            select(class_name)
            .where(
                AtomicAttackIdentifierEntry.hash.in_(select(AttackResultEntry.atomic_attack_identifier_hash)),
                class_name.is_not(None),
            )
            .distinct()
        )
        with closing(self._get_session()) as session:
            rows = session.execute(statement).all()
        return sorted(row[0] for row in rows)

    def _execute_get_unique_converter_class_names(self) -> list[str]:
        """
        SQLite implementation: extract unique converter class_name values from the
        request_converters array of the atomic attack identifiers stored results link to.

        Returns:
            Sorted list of unique converter class name strings.
        """
        with closing(self._get_session()) as session:
            rows = session.execute(
                text(
                    """SELECT DISTINCT json_extract(j.value, '$.class_name') AS cls
                    FROM "AtomicAttackIdentifiers",
                    json_each(
                        json_extract("AtomicAttackIdentifiers".identifier_json,
                            '$.children.attack_technique.children.attack.children.request_converters')
                    ) AS j
                    WHERE "AtomicAttackIdentifiers".hash IN (
                        SELECT atomic_attack_identifier_hash FROM "AttackResultEntries"
                    )
                    AND cls IS NOT NULL"""
                )
            ).fetchall()
        return sorted(row[0] for row in rows)

    def _execute_get_conversation_stats(self, *, conversation_ids: Sequence[str]) -> dict[str, ConversationStats]:
        """
        SQLite implementation: lightweight aggregate stats per conversation.

        Executes a single SQL query that returns message count (distinct
        sequences), a truncated last-message preview, and the earliest
        timestamp for each conversation_id.

        Args:
            conversation_ids: The conversation IDs to query.

        Returns:
            Mapping from conversation_id to ConversationStats.
        """
        if not conversation_ids:
            return {}

        batch_size = max(1, self._MAX_BIND_VARS)
        result: dict[str, ConversationStats] = {}

        with closing(self._get_session()) as session:
            for start in range(0, len(conversation_ids), batch_size):
                chunk = conversation_ids[start : start + batch_size]
                placeholders = ", ".join(f":cid{i}" for i in range(len(chunk)))
                params = {f"cid{i}": cid for i, cid in enumerate(chunk)}

                sql = text(
                    f"""
                    WITH aggregate_rows AS (
                        SELECT
                            conversation_id,
                            COUNT(DISTINCT sequence) AS msg_count,
                            MIN(timestamp) AS created_at
                        FROM "PromptMemoryEntries"
                        WHERE conversation_id IN ({placeholders})
                        GROUP BY conversation_id
                    )
                    SELECT
                        aggregate_rows.conversation_id,
                        aggregate_rows.msg_count,
                        SUBSTR(latest.converted_value, 1, {ConversationStats.PREVIEW_FETCH_MAX_LEN}) AS last_preview,
                        latest.converted_value_data_type AS last_data_type,
                        aggregate_rows.created_at
                    FROM aggregate_rows
                    LEFT JOIN "PromptMemoryEntries" latest
                        ON latest.id = (
                            SELECT p2.id
                            FROM "PromptMemoryEntries" p2
                            WHERE p2.conversation_id = aggregate_rows.conversation_id
                            ORDER BY p2.sequence DESC, p2.timestamp DESC, p2.id DESC
                            LIMIT 1
                        )
                    """
                ).columns(created_at=UTCDateTime())

                rows = session.execute(sql, params).fetchall()

                for row in rows:
                    conv_id, msg_count, last_preview, last_data_type, created_at = row
                    result[conv_id] = ConversationStats(
                        message_count=msg_count,
                        last_message_preview=last_preview,
                        last_message_data_type=last_data_type,
                        created_at=created_at,
                    )

        return result

    def _get_scenario_result_label_condition(self, *, labels: dict[str, str]) -> Any:
        """
        Filter ScenarioResults by legacy single-value labels.

        Returns:
            Any: SQLAlchemy condition for all supplied labels.
        """
        return and_(
            *(func.json_extract(ScenarioResultEntry.labels, f'$."{key}"') == value for key, value in labels.items())
        )

    def _get_scenario_result_labels_condition(self, *, labels: Mapping[str, str | Sequence[str]]) -> Any:
        """
        SQLite implementation for filtering ScenarioResults by multi-value labels.
        Uses json_extract() function specific to SQLite.

        Returns:
            Any: A SQLAlchemy exists subquery condition.
        """
        conditions = []
        for key, raw_value in labels.items():
            values = [raw_value] if isinstance(raw_value, str) else list(raw_value)
            if values:
                conditions.append(func.json_extract(ScenarioResultEntry.labels, f'$."{key}"').in_(values))
        return and_(*conditions)

    def _get_scenario_registry_name_condition(self, *, scenario_names: Sequence[str]) -> Any:
        """
        Match requested scenario registry names inside the persisted run plan.

        Returns:
            Any: SQLite JSON condition for the requested names.
        """
        registry_name = func.json_extract(
            ScenarioResultEntry.scenario_metadata,
            "$.run_plan.scenario_registry_name",
        )
        return registry_name.in_(scenario_names)

    def _get_scenario_history_plan_expressions(self) -> tuple[Any, Any, Any]:
        """Return compact SQLite run-plan fields without objective-bearing seed groups."""
        seed_groups = case(
            (
                func.json_type(
                    ScenarioResultEntry.scenario_metadata,
                    "$.run_plan.seed_groups",
                )
                == "array",
                func.json_extract(
                    ScenarioResultEntry.scenario_metadata,
                    "$.run_plan.seed_groups",
                ),
            ),
            else_="[]",
        )
        seed_rows = func.json_each(
            seed_groups,
        ).table_valued("value", "type")
        seed_json = case((seed_rows.c.type == "object", seed_rows.c.value), else_="{}")
        compact_seed_map = (
            select(
                func.json_group_array(
                    func.json_object(
                        "id",
                        func.json_extract(seed_json, "$.id"),
                        "objective_sha256",
                        func.json_extract(seed_json, "$.objective_sha256"),
                    )
                )
            )
            .select_from(seed_rows)
            .scalar_subquery()
        )
        return (
            func.json_extract(
                ScenarioResultEntry.scenario_metadata,
                "$.run_plan.scenario_registry_name",
            ),
            func.json_extract(
                ScenarioResultEntry.scenario_metadata,
                "$.run_plan.atomic_groups",
            ),
            compact_seed_map,
        )

    def _get_scenario_started_at_expression(self) -> Any:
        """Return the persisted execution start without loading full scenario metadata."""
        return func.json_extract(ScenarioResultEntry.scenario_metadata, "$.started_at")

    def _get_scenario_attempt_unit_expressions(self) -> tuple[Any, Any, Any, Any]:
        """Return SQLite JSON expressions for persisted scenario attempt attribution."""
        atomic_name = func.coalesce(
            func.json_extract(AttackResultEntry.attribution_data, '$."parent_collection"'),
            "",
        )
        technique_hash = func.coalesce(
            func.json_extract(AttackResultEntry.attribution_data, '$."parent_eval_hash"'),
            "",
        )
        attributed_seed_group_id = func.nullif(
            func.json_extract(AttackResultEntry.attribution_data, '$."seed_group_id"'),
            "",
        )
        seeds = AtomicAttackSeedIdentifierEntry
        # group_concat takes no ORDER BY before SQLite 3.44, so concatenate from a subquery ordered by
        # position, as the SQL Server key orders WITHIN GROUP; SQLite never flattens an ordered
        # subquery into an aggregate, so the aggregate reads the seeds in that order.
        ordered_seeds = (
            select(seeds.seed_identifier_hash)
            .where(seeds.atomic_attack_identifier_hash == AttackResultEntry.atomic_attack_identifier_hash)
            .order_by(seeds.position)
            .correlate(AttackResultEntry)
            .subquery()
        )
        identifier_seed_key = select(func.group_concat(ordered_seeds.c.seed_identifier_hash, ",")).scalar_subquery()
        return atomic_name, technique_hash, attributed_seed_group_id, identifier_seed_key
