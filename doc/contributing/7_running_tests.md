# 7. Running Tests

Testing plays a crucial role in PyRIT development. Ensuring robust tests in PyRIT is crucial for verifying that functionalities are implemented correctly and for preventing unintended alterations to these functionalities when changes are made to PyRIT.

For running PyRIT tests, you need to have `pytest` package installed, but if you've already set up your development environment with
`uv sync`, `pytest` should be included in that setup.


## Running the unit tests

Unit tests are the tier you will run most often. Run the full suite through `make` rather
than invoking `pytest` directly on `tests/unit`. The target runs in parallel
(`pytest -n 4 --dist=loadfile`), which is several times faster than a serial run:

```bash
make unit-test
```

```{note}
`make` is not part of the [local dev setup](../getting_started/install_local_dev.md) and is
often missing on Windows. If you get `make: command not found` (or
`'make' is not recognized`), run the equivalent command directly — this is exactly what the
target expands to:

    uv run -m pytest -n 4 --dist=loadfile tests/unit

The same substitution works for the other targets on this page.
```

`make unit-test-junit` also writes per-test timings to `junit/test-results.xml` and
prints the 25 slowest test phases. Override the report path with
`make unit-test-junit JUNIT_XML=junit/custom-results.xml`.
CI uploads JUnit reports for every OS, Python version, and extras combination,
including failed test runs, with those dimensions in each artifact name.
If a unit test runs for more than 10 minutes there, the job's log names the test and
shows the stack of every thread (only the name if the test had already failed).

LiteLLM unit tests mock the SDK and do not need tokenizer data or a local HTTP
server, including when the `litellm` or `all` extra is installed. Real adapter
and outgoing-header checks run separately as
[loopback integration tests](./9_integration_tests.md#litellm-loopback-integration-tests).

Backend tests that use `sqlite_instance` dispose its async pools on each
`TestClient` portal's owning event loop before that portal closes. Context-managed
clients keep their pool throughout the application lifespan. Tests must still
finish their background work before leaving the client or fixture; this cleanup
does not suppress worker exceptions or replace production shutdown.

### What CI runs before a merge

`build_and_test.yml` has one unit-test job for each OS (Ubuntu and Windows), Python
version, and extras set. Each job runs a quarter of the test files, rotated so that
every test runs on every Python version, and on each OS with and without the extras.
The merge queue rotates differently from the PR checks, so between them every test
also runs on every Python version on each OS, and with and without the extras. Test
files are assigned automatically. To run the same files as one job, list them first,
with `--event merge_group` for a merge-queue job:

```bash
uv run python -m build_scripts.choose_test_shard --os windows-latest --python 3.12 --extras dev --event pull_request --output test_shard.txt
make unit-test UNIT_TESTS=@test_shard.txt
```

Without `make` in PowerShell, quote the file argument: `uv run -m pytest -n 4 --dist=loadfile "@test_shard.txt"`.

`unit_tests_full.yml` runs the whole suite in every combination, including macOS,
twice a day on `main`. Scheduled runs file an issue when a job fails. Run it by hand on
a branch when a change is likely to depend on the platform.

### CodeQL merge-group uploads

CodeQL still analyzes all three languages on PRs, merge groups, main/release pushes,
manual runs and its weekly schedule. Merge groups publish the analyzer's prepared
SARIF through the documented code-scanning API so an expired queue ref can be
distinguished from a genuine upload failure. Categories and fingerprints are
preserved; failed analysis retains CodeQL's native diagnostic upload.
The merge-group helper uses the authenticated client and context supplied by the
pinned `actions/github-script` action, with no separate HTTP client or Python setup.

Only a successful matching-refs response proving that the exact queue ref is absent
or points to another SHA permits retirement. A missing-ref upload rejection is
rechecked to cover deletion between verification and upload. Authentication,
service, processing and analysis failures stay failures. Retirement cancels the
verified current CodeQL run, never reports a skipped scan as success, and refuses
cancellation when a matrix job has already failed. The CodeQL job needs
`actions: write` for self-cancellation; workflow-wide permissions remain empty.
Fork PRs use native CodeQL publishing and GitHub's read-only fork token policy.

Run the deterministic, offline regression coverage with Node.js installed.
The pytest entry point runs the Node scenario tests and checks workflow wiring.
It runs `node:test` in a single Node process, with the shared 300-second correctness
watchdog to allow for startup and filesystem delays on busy Windows runners.
The watchdog is a hang backstop, not a performance requirement; API calls and
polling delays remain mocked.

```bash
uv run --frozen pytest tests/unit/build_scripts/test_codeql_merge_group.py -q
```

The helper's scenarios can also run directly with
`node --test-reporter=tap tests/unit/build_scripts/test_codeql_merge_group.cjs`.

The documentation JavaScript suites in `test_docs_javascript.py` also use one
Node process per suite and the shared correctness watchdog. Their per-VM
execution limits remain unchanged.

The Bash deployment helper in `test_code_deployment.py` uses the same shared
watchdog for subprocess completion. Readiness and rollback tests retain their
simulated operation deadlines, polling assertions, and signal exit-code checks.

The seeded-converter worker-thread test also uses the shared watchdog for its
two-worker barrier. It still requires distinct random generators and identical
seeded draws; worker startup speed is not part of that contract.

## Running a subset while iterating

For a narrower run, invoke `pytest` directly. You can invoke pytest if it's in your path or via python; either `pytest` or `python -m pytest`. For the following examples, we will use `pytest`.

Correctness tests using the `analytics` fixture in `tests/unit/analytics/` or the
`analytics_service` fixture in `tests/unit/backend/` use finite 300-second query
budgets to allow for SQL compilation and scheduling delays on busy
CI workers. These are deadlock backstops, not expected runtimes. Production deadlines
are unchanged. Deadline and cancellation tests use explicit controls and keep their
separate timing assertions.

Async correctness tests can use `TEST_WATCHDOG_SECONDS` from `tests/unit/async_utils.py`
for a finite 300-second deadlock backstop. Tests that start background tasks must
release any test-controlled waits and join their tasks before removing mocks or
disposing fixtures, including when a watchdog expires. When waiting for a task to
signal readiness, also watch for that task finishing so an early exception is not
hidden by the readiness timeout.
The analytics quick-lane capacity test observes request admission and completion
with these shared watchdogs, then releases its reader gate and drains all requests
before restoring mocks. Its 503/Retry-After and independent-execution assertions
remain unchanged.
Use `wait_for_event_async` to observe readiness and `wait_for_completion_async` to
observe the outcome, including failures after readiness. Observation timeouts do
not cancel owned work. Release gates before calling `settle_tasks_async` in `finally`.

For held thread workers, release the gate in `finally` and use `drain_tasks_async`
while patches and fixtures remain active. Unlike `settle_tasks_async`, this helper
does not cancel worker-owning tasks when the observer is cancelled or its watchdog
expires: cancelling `asyncio.to_thread` cannot stop the underlying thread. It waits
through repeated observer cancellation and then propagates the original cancellation
message. Watchdog expiry explicitly reports incomplete cleanup; it cannot force a
worker that never returns to finish.

Use `wait_for_event_async` to observe the readiness event and its owning task together,
so failures before readiness are reported immediately. For a worker held behind a
gate, check the owner is still pending after observation; call `task.result()` first
if it has finished so its original exception is preserved. Keep the outer test timeout
larger than the combined readiness and cleanup watchdogs, allowing `finally` to release
and drain workers before mocks are removed.

The discovery provider-state test and Copilot cancellation-test startup use the
shared `TEST_WATCHDOG_SECONDS` backstop in `tests/unit/async_utils.py`. Discovery
timeout coverage expires the real cancellation path only after the request starts.
Event-controlled analytics expiry tests freeze both deadline clocks so floating-point
rounding cannot turn a valid query budget into a failed assertion.

For thread-backed concurrency tests, signal an `asyncio.Event` from the worker with
`loop.call_soon_threadsafe(started.set)`. Do not observe readiness through
`asyncio.to_thread(threading_event.wait)`: that observer can queue behind the very
worker it is waiting for when the executor is full. Use
`wait_for_worker_ready_async(started=started, operation=task)` from
`tests/unit/async_utils.py` when the worker must remain held during concurrent
assertions. It builds on `wait_for_event_async` but also rejects completion after
the readiness signal, propagating worker failure/cancellation immediately.

Cancelling a task wrapping `asyncio.to_thread` does not join its thread. Prefer
releasing the worker and joining the owned operation with `drain_tasks_async`,
which defers caller cancellation until the owned tasks finish. Inspect task results
separately to assert operation outcomes. If the operation can finish on cancellation
before its thread exits, also observe actual worker completion.
Gate timeouts should raise on the shared `TEST_WATCHDOG_SECONDS` deadlock backstop,
not silently release workers after a short elapsed time. Exercise these patterns
with constrained executors, including a single worker, and failure/cancellation
paths so readiness never depends on spare executor capacity.

File-surface cancellation tests hold an in-flight read at an explicit checkpoint.
Cancellation returns before that read is released; the worker may finish that chunk,
but must stop before starting another. Wait for worker cleanup before checking final read
counts or removing patches, rather than assuming fixed sleeps let the worker settle.

Backend manual-send completion and first-request analytics correctness tests also
use the shared watchdog. Manual sends are polled until a terminal snapshot, including
finalization. Expiring the test's wait does not cancel the send; its lifecycle owner
still drains pending work before mocks and memory close. Explicit zero-timeout tests
check this ownership without requiring the send to finish quickly.
The async and repeated manual-send test classes use 600-second whole-test backstops
so the 300-second completion watchdog can expire and allow cleanup before pytest stops the test.

The target-type route test starts target metadata discovery, waits for a signal
that it has started, and keeps it paused while checking that `/api/health`
responds within 10 seconds. Waiting for that signal does not use an extra worker
thread. The waits for discovery to start and for background work to finish use
the shared 300-second timeout, so the test fails rather than waiting forever if
work gets stuck. This timeout is separate from the health-response requirement.
The test runs with one or two worker threads, including failure and cancellation
cases. In every case, the request and discovery worker finish before the test
restores patched functions and closes the HTTP client.

The scorer-validation cancellation test keeps its five-second observer around
scorer draining and native SQLite connection cleanup. ERROR-result persistence is
held behind an event until those assertions pass, then awaited separately with the
finite completion watchdog. The blocked validation read is not released to make
either step finish.

For scenario correctness tests, wait for the owned task to finish, including
persistence and scheduler handoff. Use events to control concurrent steps and a
finite test watchdog to detect deadlocks, not short per-step latency limits.
Catalog queue-admission and configured-estimate independence tests use the existing
estimate watchdog fixture. Observe the queued semaphore acquisition before checking
that its execution deadline has not started, and verify configured completion while
catalog capacity is still occupied. Check each deadline against completed admissions
and spy on catalog acquisition during configured work to assert independence directly.
Release gates and drain owned requests and service workers in `finally`, including
when a readiness assertion fails.
For frontend modal tests, use fake timers and wait for an accessible control on
the destination page. A route change does not mean that modal cleanup has restored
background accessibility.

  * To run every test under a subdirectory:

      ```bash
      pytest tests/unit/converter
      ```

  * To run tests from a specific file (e.g. `test_base64_converter.py`), from the PyRIT directory, use:

     ```bash
     pytest tests/unit/converter/test_base64_converter.py
     ```

  * To execute a specific test (`test_base64_converter_default`) within the test module (`test_base64_converter.py`),

     ```bash
     pytest tests/unit/converter/test_base64_converter.py::test_base64_converter_default
     ```

## Running the other test tiers

### SQL Server migration check

The `SQL Server migrations` CI job uses disposable SQL Server 2022 Developer on GitHub-hosted Linux, without Azure credentials. On PRs and merge groups, it runs migrations on a fresh database to the **checked-out branch's Alembic head**, then checks schema agreement with models. It also runs seeded identifier and observation migration tests on SQL Server. The observation cases cover retention defaults, guarded downgrade, legacy timestamp preservation, and exact microsecond saves through native async storage. These checks do not cover every data-dependent backfill.

To run locally, install ODBC Driver 18 and the normal `uv sync` dependencies.
Set `PYRIT_TEST_SQLSERVER_URL` to a disposable server's `mssql+pyodbc://.../master`
SQL-authentication URL with permission to create/drop test databases:

```bash
uv run --frozen python -m build_scripts.check_sqlserver_migrations
uv run --frozen python -m pytest tests/unit/memory/test_legacy_atomic_identifier_migration.py
uv run --frozen python -m pytest tests/unit/memory/test_observation_migration.py -q -k sqlserver
```

```{note}
Avoid `pytest tests`. It collects the integration, end-to-end, and partner-integration tiers
alongside the unit tests. The end-to-end tier is not gated behind `RUN_ALL_TESTS`, and its
session fixture starts a real `pyrit_backend` process and drives scenarios against live
endpoints.
```

Run those tiers deliberately, through their own targets:

```bash
make integration-test
make end-to-end-test
make partner-integration-test
```

Integration tests additionally require `RUN_ALL_TESTS=true` and real credentials. See
[Unit Tests](./8_unit_tests.md) and [Integration Tests](./9_integration_tests.md) for details.

## Coverage checks

`make unit-test-cov-xml` runs unit tests, enforces 78% overall coverage, and produces
the same JUnit timing report.
`make unit-test-diff-cover` checks an existing `coverage.xml` and requires at least
90% coverage on changed executable lines. `make diff-cover` runs both checks.

CI measures coverage in the four Ubuntu jobs with all extras on Python 3.12 and later,
which run every quarter of the tests between them, and combines the results in the
`coverage` job.

Local diff coverage defaults to a two-dot comparison against `origin/main`.
Override the baseline with `make unit-test-diff-cover DIFF_COVER_BASE=<revision>`
(or the same variable with `make diff-cover`).

For pull requests targeting `main`, CI tests GitHub's PR merge commit and sets
`DIFF_COVER_BASE=HEAD^1`, its first parent. This compares the tested merge against
the exact target-branch revision it was built from, rather than a moving
`origin/main`. Full checkout history supplies that parent, including for fork PRs;
no fetch of the contributor's branch is needed. This baseline assumes the default
PR merge checkout, not an explicit checkout of the PR head. Merge-group and
manually dispatched runs enforce overall coverage only. Pushes don't check coverage.
