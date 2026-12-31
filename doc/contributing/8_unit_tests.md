# 8. Unit Tests

All new functionality needs unit tests in `tests/unit`. These rules apply the [test principles](../code/framework.md#tests).

- **Test one behavior per test.** Name the test for that behavior. Use `pytest.mark.parametrize` to check the same behavior across inputs.
- **Make tests deterministic.** Don't make network calls, sleep, or assert wall-clock deadlines; coordinate concurrent work with events (see below). Declare every fixture a test needs, including memory, and never rely on state another test left behind.
- **Fix flaky tests at the cause.** Don't hide a flake with retries, skips, or longer timeouts. A timeout that only prevents a hang uses the shared watchdogs described below.
- **Test through public interfaces.** Cover normal behavior, boundaries, and failures. Don't test private helpers, our dependencies, or permutations that exercise the same code path.
- **Mock external services, not the logic under test.** Use `MagicMock` and `AsyncMock` (with `spec=` when the real class has a fixed shape) and `patch` for external calls. Isolate memory with `sqlite_instance` for a real, isolated SQLite database, or `patch_central_database` when patching `CentralMemory`; never touch a shared or persistent database.
- **Reuse shared helpers.** Use fixtures, `unit.mocks`, and `integration.mocks` instead of building your own.
- **Get coverage from unit tests.** Don't rely on notebooks or integration tests for it.

For an example that follows most of these rules, see [test_tts_send_prompt_file_save_async](../../tests/unit/prompt_target/target/test_tts_target.py).

## Async timing and cancellation

Use events to coordinate concurrent operations and assert their ordering or concurrency bounds.
Timeouts that only prevent a test from hanging should allow for busy CI runners, rather than
acting as performance assertions.

For isolation tests, hold one operation at an explicit gate and observe the other operation
reaching its intended milestone before releasing that gate. Wait for unrelated persistence or
finalization separately, rather than including it in a short deadline for the behavior under test.

When observing an operation's cancellation or cleanup, use `wait_for_completion_async` from
`unit.async_utils`. Unlike `asyncio.wait_for`, its watchdog does not send another cancellation
request to the operation when the wait expires. Release blocked workers and drain owned tasks
in `finally` so a failed assertion does not leave background work behind.
Use `settle_tasks_async` for the final join: it retains the gather, cancels pending work
if its watchdog expires, and drains cancellation cleanup before raising `TimeoutError`.
That final drain intentionally waits for cooperative cleanup rather than abandoning a task
at a second deadline. An outer test timeout can interrupt this drain; it is a deadlock
backstop, not a guarantee that an uncooperative task settles. A whole-test timeout equal
to an inner watchdog can fire before that watchdog's expiry handling runs.
Use `wait_for_event_async` to watch readiness alongside owned tasks, so a task failure
before readiness is reported immediately instead of waiting for an event. Once readiness
is set, the caller observes the task's outcome separately, even if it has already failed.

For deadline tests, expire a real `asyncio.Timeout` with `reschedule` once the operation reaches
the intended pending await. Check the configured timeout arguments, cancellation, cleanup, and
original outcome. This avoids short wall-clock deadlines expiring during unrelated setup.

## Windows event loops

Windows unit tests keep a native Proactor event loop for each test. On Windows,
asyncio connects each loop's private wakeup channel over loopback TCP. Creating a
loop then takes TCP ports, and any test that starts a loop can fail when Windows
cannot bind or connect that socket.

While tests run, a session fixture in `tests/unit/conftest.py` gives every Proactor
loop a private named pipe instead, so creating a loop takes no port. This covers
pytest-asyncio runners, `asyncio.run`, Starlette `TestClient` and anyio portals,
and loops that product code creates, so new loop creators need no extra setup.
Application sockets, subprocess support, cancellation, the event-loop policy, and
function-scoped loop isolation stay unchanged. Do not share loops between tests or
retry loop creation to hide allocation failures.

The fixture replaces a private asyncio method. `tests/test_support/event_loop.py`
lists the asyncio members it uses, the Python versions they were compared on, and
when to remove it. `tests/unit/test_event_loop.py` checks that creating a loop
makes no TCP bind or connect call, so a Python or plugin upgrade that bypasses the
pipe fails explicitly.

If loop creation fails while an async fixture is being set up, pytest 9.1 and later
can turn that one error into an `assert not self._finalizers` setup error for every
later test that uses the fixture ([pytest#14800](https://github.com/pytest-dev/pytest/issues/14800)).
The unit, integration, and partner-integration conftests import a `pytest_fixture_setup`
hook from `tests/test_support/async_fixture_errors.py` that caches the setup error the way
pytest's own hook does. The isolated regression checks each tier's hook registration.
The test that hit the error still reports it, and later tests run normally.
Remove the hook once the locked pytest includes a fix, and keep its regression test.

## SQLite memory fixtures

`sqlite_instance` stays function-scoped. Each test gets a fresh in-memory database and results directory, and its SQLite singleton and CentralMemory registrations are restored afterward. The fixture owns disposal of its memory instance instead of registering process-exit cleanup callbacks for every test.

Declare the memory fixture explicitly even in constructor or identity tests that create targets, scorers, or attacks. Do not rely on another test leaving CentralMemory initialized.

Run `uv sync --extra all` before validating fixture changes with `make unit-test` so optional target tests also exercise memory isolation.

To avoid replaying the migration history for every ordinary test, `sqlite_template` runs the real Alembic migrations and schema check once per pytest session (once in each xdist worker). SQLite's backup API copies that private, read-only template into each test's database. Rows, schema changes, temporary tables, and result files are not shared between tests.

When a test needs a database file, for example to open several connections or to reopen it, declare `migrated_db_path`. It copies the same template into a file in `tmp_path`. Opening a new file instead replays every migration. `SQLiteMemory(...)` returns the registered instance when one exists, so create a separate one and dispose it:

```python
memory = SQLiteMemory.__new__(SQLiteMemory)
with patch.object(memory, "cleanup"):  # Do not register a process-exit hook.
    memory.__init__(db_path=migrated_db_path, skip_schema_migration=True)
memory.results_path = str(migrated_db_path.parent)  # The default is the shared dbdata/ directory.
try:
    ...
finally:
    await memory.dispose_engine_async()
```

Tests of initialization, upgrades, downgrades, schema checks, and `reset_database_async()` must still call those production paths explicitly. The fixtures do not replace or patch migration or reset APIs. When many tests upgrade from the same older revision, replay the history up to that revision once and give each test a copy, as `test_inline_identifier_migration.py` does.

`tests/unit/conftest.py` turns off fsync (`PRAGMA synchronous=OFF`) when a unit test opens a SQLite connection, including file-backed databases in `tmp_path`. A commit then does not wait for the disk, so a loaded CI disk cannot keep SQLite's write lock for seconds and push concurrent writers past the busy timeout. Locking and transactions do not change. If another connection holds an exclusive lock at that time, the new connection does not wait and keeps fsync. When a statement fails with `SQLITE_BUSY`, the error has a note with the time that SQLite waited for the lock. A wait near the busy timeout shows lock contention. A wait near 0 s shows that SQLite did not wait.
