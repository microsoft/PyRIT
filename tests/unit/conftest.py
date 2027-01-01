# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import gc
import os
import sqlite3
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import AsyncGenerator, Generator, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Literal
from unittest.mock import AsyncMock, patch

import aiosqlite
import pytest
from _pytest.faulthandler import fault_handler_stderr_fd_key
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import ExceptionContext, ExecutionContext
from sqlalchemy.pool import ConnectionPoolEntry, Pool

from pyrit.cli import _config_reader
from pyrit.common import path
from pyrit.common.path import DATASETS_PATH
from pyrit.datasets import SeedDatasetProvider
from pyrit.memory import CentralMemory, SQLiteMemory, migration
from pyrit.models import SeedDataset
from pyrit.prompt_target import configure_target_health_checks
from pyrit.prompt_target.common import target_health
from pyrit.setup import configuration_loader
from pyrit.setup.finding_fields import reset_active_finding_fields
from test_support.async_fixture_errors import pytest_fixture_setup  # noqa: F401
from test_support.fixtures import use_sqlite_memory
from unit.async_utils import TEST_WATCHDOG_SECONDS

# This limits retries and speeds up execution
os.environ["CUSTOM_RESULT_RETRY_MAX_NUM_ATTEMPTS"] = "5"
os.environ["RETRY_MAX_NUM_ATTEMPTS"] = "2"
os.environ["RETRY_WAIT_MIN_SECONDS"] = "0"
os.environ["RETRY_WAIT_MAX_SECONDS"] = "1"


def pytest_collection_finish() -> None:
    """
    Keep the collected suite out of garbage collection.

    Every worker holds all collected tests until it exits. Scanning them makes each full collection, such as
    a test's own ``gc.collect()``, take seconds.
    """
    gc.freeze()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item) -> Generator[None, object, object]:
    """
    Name a hung test in the log, next to the stack traces that pytest's ``faulthandler_timeout`` prints.

    The traces alone do not name a test that waits in an ``await``: they show only the event loop. A test that
    fails and then hangs in its teardown gets only the name, because pytest cancels the traces when a test fails.
    """
    has_faulthandler = item.config.pluginmanager.hasplugin("faulthandler")
    timeout = float(item.config.getini("faulthandler_timeout")) if has_faulthandler else 0
    if not timeout:
        return (yield)
    # Write where faulthandler does: a running test's own output is captured, and lost when the job is stopped.
    stderr = item.config.stash[fault_handler_stderr_fd_key]
    message = f"\n{item.nodeid} is still running after {timeout:.0f} seconds\n"
    timer = threading.Timer(timeout, os.write, args=(stderr, message.encode()))
    timer.daemon = True
    timer.start()
    try:
        return (yield)
    finally:
        timer.cancel()


_sqlite_statement_starts: weakref.WeakKeyDictionary[ExecutionContext, float] = weakref.WeakKeyDictionary()


@event.listens_for(Pool, "connect", named=True)
def _skip_sqlite_fsync(*, dbapi_connection: Any, connection_record: ConnectionPoolEntry, **kwargs: Any) -> None:
    """
    Turn off fsync when a unit test opens a SQLite connection.

    On loaded CI disks, each fsync can take seconds. The writer holds SQLite's lock during fsync, so
    concurrent writers can exceed the busy timeout. Locking and transactions do not change, and test
    databases do not need durability after an OS crash. The PRAGMA reads the schema, so it does not
    wait for an exclusive lock of another connection. In that case, the connection keeps fsync.
    """
    if not isinstance(connection_record.driver_connection, (sqlite3.Connection, aiosqlite.Connection)):
        return
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA busy_timeout")
        busy_timeout = cursor.fetchone()[0]
        cursor.execute("PRAGMA busy_timeout = 0")
        try:
            cursor.execute("PRAGMA synchronous = OFF")
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                raise
        finally:
            cursor.execute(f"PRAGMA busy_timeout = {busy_timeout}")
    finally:
        cursor.close()


@event.listens_for(Engine, "before_cursor_execute", named=True)
def _record_sqlite_statement_start(*, context: ExecutionContext | None, **kwargs: Any) -> None:
    if context is not None and context.dialect.name == "sqlite":
        _sqlite_statement_starts[context] = time.monotonic()


@event.listens_for(Engine, "handle_error")
def _note_sqlite_busy_wait(context: ExceptionContext) -> None:
    """Show how long a statement waited for the SQLite lock, to tell contention from an immediate conflict."""
    if getattr(context.original_exception, "sqlite_errorcode", None) != sqlite3.SQLITE_BUSY:
        return
    started = _sqlite_statement_starts.get(context.execution_context) if context.execution_context else None
    if started is not None and context.sqlalchemy_exception is not None:
        context.sqlalchemy_exception.add_note(
            f"SQLite returned SQLITE_BUSY after {time.monotonic() - started:.2f} s. A wait near the busy "
            "timeout means that another connection kept the lock. A wait near 0 s means that SQLite did not wait."
        )


@pytest.fixture(scope="session", autouse=True)
def _configuration_directory(tmp_path_factory: pytest.TempPathFactory) -> Generator[None, None, None]:
    """Point PyRIT at an empty configuration directory, so that no test reads the developer's own files."""
    directory = tmp_path_factory.mktemp("pyrit_configuration")
    config_path = directory / path.DEFAULT_CONFIG_FILENAME
    with (
        patch.object(path, "CONFIGURATION_DIRECTORY_PATH", directory),
        patch.object(path, "DEFAULT_CONFIG_PATH", config_path),
        patch.object(configuration_loader, "DEFAULT_CONFIG_PATH", config_path),
        patch.object(_config_reader, "_DEFAULT_CONFIG_FILE", config_path),
    ):
        yield


@pytest.fixture(autouse=True)
def disable_target_health_checks() -> Generator[None, None, None]:
    """
    Keep target health checks off for unit tests, which use mock targets and often count their requests.

    Tests of the checks turn them on with the ``target_health_checks_on`` fixture. A stalled CI machine can outlast
    the 30 seconds a probe normally gets, which makes its result inconclusive, so probes get the test watchdog
    instead. Tests of that deadline set their own.
    """
    configure_target_health_checks(enabled=False)
    with patch.object(target_health, "HEALTH_PROBE_TIMEOUT_SECONDS", TEST_WATCHDOG_SECONDS):
        yield


@pytest.fixture
def target_health_checks_on() -> Generator[None, None, None]:
    """Turn target health checks on for one test."""
    configure_target_health_checks(enabled=True)
    yield
    configure_target_health_checks(enabled=False)


@pytest.fixture
def block_dataset_provider_lookup() -> Generator[AsyncMock, None, None]:
    """Block live dataset lookup and discovery unless a test explicitly supplies fake providers."""
    message = (
        "Unit tests must not resolve live dataset providers. "
        "Use inline seeds, mock load_datasets_async, or patch lookup with fake providers in preparation tests."
    )
    with (
        patch.object(
            SeedDatasetProvider,
            "get_providers_by_name_async",
            new_callable=AsyncMock,
            side_effect=AssertionError(message),
        ) as lookup,
        patch.object(SeedDatasetProvider, "_materialize_builtin_providers", side_effect=AssertionError(message)),
    ):
        yield lookup


@pytest.fixture
def dataset_writer_wait() -> Generator[asyncio.Event, None, None]:
    """Set when a caller waits for a dataset writer another caller holds."""
    from pyrit.datasets import dataset_loading

    waiting = asyncio.Event()
    writer_class = dataset_loading._DatasetWriter

    class _ObservedLock(asyncio.Lock):
        async def acquire(self) -> Literal[True]:
            if self.locked():
                waiting.set()
            return await super().acquire()

    with patch.object(dataset_loading, "_DatasetWriter", new=lambda: writer_class(lock=_ObservedLock())):
        yield waiting


if sys.platform == "win32":
    from test_support.event_loop import private_wakeup_pipes

    @pytest.fixture(scope="session", autouse=True)
    def _private_event_loop_wakeup_pipes() -> Generator[None, None, None]:
        # Covers pytest-asyncio runners, asyncio.run, TestClient and anyio portals, and loops in product code.
        with private_wakeup_pipes():
            yield


@contextmanager
def _sqlite_connection(engine: Engine) -> Generator[sqlite3.Connection, None, None]:
    with closing(engine.raw_connection()) as raw_connection:
        connection = raw_connection.driver_connection
        assert isinstance(connection, sqlite3.Connection)
        yield connection


@pytest.fixture(scope="session")
def sqlite_template() -> Generator[sqlite3.Connection, None, None]:
    """Migrate and validate a private, read-only template once per pytest worker."""
    engine = create_engine("sqlite:///:memory:")
    try:
        migration.run_schema_migrations(engine=engine)
        migration.check_schema_migrations(engine=engine)
        with _sqlite_connection(engine) as connection:
            connection.execute("PRAGMA query_only = ON")
            yield connection
    finally:
        engine.dispose()


@pytest.fixture
def migrated_db_path(sqlite_template: sqlite3.Connection, tmp_path: Path) -> Path:
    """
    Copy the migrated template into a database file for one test.

    Use it when a test needs a file, for example to open several connections, and is not about migrations.
    """
    path = tmp_path / "migrated.db"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("PRAGMA synchronous = OFF")
        sqlite_template.backup(connection)
    return path


@pytest.fixture
def garak_api_key_service_patterns() -> dict[str, str | None]:
    dataset = SeedDataset.from_yaml_file(
        DATASETS_PATH / "seed_datasets" / "local" / "garak" / "api_key_service_patterns.prompt"
    )
    patterns: dict[str, str | None] = {}
    for prompt in dataset.prompts:
        pattern_name = prompt.metadata["pattern_name"]
        assert pattern_name is None or isinstance(pattern_name, str)
        assert prompt.value not in patterns, f"Duplicate service: {prompt.value}"
        patterns[prompt.value] = pattern_name
    return patterns


@pytest.fixture
async def sqlite_instance(sqlite_template: sqlite3.Connection) -> AsyncGenerator[SQLiteMemory, None]:
    """Give each test its own database, result directory, and scoped memory instance."""
    with tempfile.TemporaryDirectory() as results_path:
        sqlite_memory = SQLiteMemory.__new__(SQLiteMemory)
        try:
            # Fixture teardown owns cleanup; process-exit hooks would retain every test's instance.
            with patch.object(sqlite_memory, "cleanup"):
                sqlite_memory.__init__(db_path=":memory:", skip_schema_migration=True)
            sqlite_memory.results_path = results_path
            sqlite_memory.disable_embedding()
            with _sqlite_connection(sqlite_memory.engine) as connection:
                sqlite_template.backup(connection)
            with use_sqlite_memory(sqlite_memory):
                yield sqlite_memory
        finally:
            # Initialization can fail before the engine exists; disposal would mask that error.
            if sqlite_memory.engine is not None:
                await sqlite_memory.dispose_engine_async()


@pytest.fixture()
def patch_central_database(sqlite_instance):
    """Fixture to mock CentralMemory.get_memory_instance"""
    with patch.object(CentralMemory, "get_memory_instance", return_value=sqlite_instance) as sqlite_memory:
        yield sqlite_memory


@pytest.fixture
def reset_finding_fields() -> Iterator[None]:
    """Restore the default finding fields after the test."""
    yield
    reset_active_finding_fields()
