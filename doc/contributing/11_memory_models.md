# Memory Models & Migrations

This guide covers how to work with PyRIT's memory models — where they live, how to add or update them, and how the migration system works.

## Where Things Live

| What | Path |
|---|---|
| ORM models (SQLAlchemy) | `pyrit/memory/memory_models.py` |
| Domain objects they map to | `pyrit/models/` (e.g. `MessagePiece`, `Score`, `Seed`, `AttackResult`, `ScenarioResult`) |
| Alembic migration environment | `pyrit/memory/alembic/env.py` |
| Migration revisions | `pyrit/memory/alembic/versions/` |
| Migration helpers | `pyrit/memory/migration.py` |
| CLI migration tool | `build_scripts/memory_migrations.py` |
| Schema diagram | `doc/code/memory/9_schema_diagram.md` |

## Current Models

All models inherit from the SQLAlchemy `Base` declarative class and live in `memory_models.py`:

- **`PromptMemoryEntry`** — prompt/response data (`PromptMemoryEntries` table)
- **`ScoreEntry`** — evaluation results (`ScoreEntries` table)
- **`EmbeddingDataEntry`** — embeddings for semantic search (`EmbeddingData` table)
- **`SeedEntry`** — dataset prompts/templates (`SeedPromptEntries` table)
- **`AttackResultEntry`** — attack execution results (`AttackResultEntries` table)
- **`ScenarioResultEntry`** — scenario execution metadata (`ScenarioResultEntries` table)

Each entry model has a corresponding domain object and conversion methods (e.g. `PromptMemoryEntry.__init__(entry: MessagePiece)` and `get_message_piece()`).

## Adding or Updating a Model

### 1. Edit the model

Make your changes in `pyrit/memory/memory_models.py`. Follow these conventions:

- Use `mapped_column()` with explicit types.
- Use `CustomUUID` for all UUID columns (handles cross-database compatibility).
- Add foreign keys where relationships exist.
- Include `pyrit_version` on new entry models.

### 2. Generate a migration

```bash
python -m build_scripts.memory_migrations generate -m "short description of change"
```

This creates a new revision file under `pyrit/memory/alembic/versions/`. **Review the generated file carefully** — auto-generated migrations may need manual adjustments (e.g. for data migrations or default values).

### 3. Validate the migration

```bash
python -m build_scripts.memory_migrations check
```

This verifies the schema produced by running all migrations matches the current models. Both pre-commit hooks (see below) and CI run this check.

### 4. Update the schema diagram

If you changed the schema in a meaningful way (added a table, added a foreign key, etc.), update the Mermaid diagram in `doc/code/memory/9_schema_diagram.md`.

## How Migrations Run at Startup

SQLite keeps automatic schema initialization (`skip_schema_migration=False`). Azure SQL defaults to `skip_schema_migration=True`: construction and `initialize_pyrit_async("AzureSQL")` check the schema without changing it. Granting SQL DDL permission does not enable automatic migrations.

For Azure SQL, run the explicit deployment migration command:

```bash
uv run --no-sync python -m pyrit.cli.pyrit_migrate \
  --config-file /path/to/.pyrit_conf \
  --expected-server <server>.database.windows.net \
  --expected-database <database>
```

The command validates the database target, applies migrations, and checks the resulting schema. It can migrate production because the command is an explicit action. It does not run PyRIT initializers.

Add `--check-only` to validate the target and check the schema without applying migrations. The command returns a nonzero exit code if the check fails. Internal deployments use this check to avoid stopping the app when the schema is already current.

Add `--check-upgradable` instead to check that migrating can change the database. It fails when the database is stamped with a revision that this release's migrations do not contain, which means a newer release already migrated it, or when the database is already at this release's head, so upgrading cannot fix a schema mismatch. Internal deployments run this check before stopping the app to migrate.

Add `--rehearsal-database <copy>` instead to validate the target as usual, then upgrade and check `<copy>`, a copy of the expected database on the same server. It refuses a blank name and the expected database itself. Internal deployments rehearse each migration on a copy before stopping the app, so a migration that fails or runs too long stops the deployment while the app still serves.

For non-production Azure SQL initialization, callers can instead explicitly pass `skip_schema_migration=False` to `AzureSQLMemory` or `initialize_pyrit_async`. The production connection guard and `PYRIT_REQUIRE_CURRENT_SCHEMA=true` still prevent initialization from migrating, even with this opt-in.

When initialization runs a migration, the inherited `_run_schema_migration()` method on `MemoryInterface` runs:

```
SQLiteMemory.__init__() / AzureSQLMemory.__init__()
  → _run_schema_migration()                      # pyrit/memory/memory_interface.py
      → run_schema_migrations(engine=...)         # pyrit/memory/migration.py
          → alembic upgrade head
      → check_schema_migrations(engine=...)       # pyrit/memory/migration.py
          → alembic check
```

Both SQLite and AzureSQL follow the same migration path: first `run_schema_migrations` applies any pending Alembic revisions (`alembic upgrade head`), then `check_schema_migrations` verifies the resulting schema matches the current models (`alembic check`). The behavior depends on database state:

| Database state | What happens |
|---|---|
| **Fresh (no tables)** | All migrations apply from scratch |
| **Already versioned** | Only unapplied migrations run (idempotent) |
| **Legacy (tables exist, no version tracking)** | Validates schema matches models, stamps current version, then upgrades. Raises `RuntimeError` on mismatch to prevent data corruption |

Migrations run inside a transaction (`engine.begin()`), so a failed migration rolls back cleanly. The version tracking table is `pyrit_memory_alembic_version`.

Users can skip SQLite migrations by passing `skip_schema_migration=True` to the memory class constructor. When using `initialize_pyrit_async()`, this can be forwarded via `**memory_instance_kwargs`:

```python
await initialize_pyrit_async("SQLite", skip_schema_migration=True)
```

Azure SQL check-only initialization logs a warning on schema mismatch. Internal deployments set `PYRIT_REQUIRE_CURRENT_SCHEMA=true` to fail startup on a mismatch. SQLite behavior is unchanged.

## Important Rules

### Observation retention

`ObservationEntries.is_explicitly_retained` is storage ownership, not part of the immutable `Observation` model or its metadata. Existing rows and ordinary score writes default to false. Only `save_observation_async` creates or promotes explicit retention; last-score cleanup reads the current marker before releasing evidence-message links. See [Observations](../code/memory/3_memory_data_types.md#observations) for the public lifecycle.

On SQL Server, only `ObservationEntries.observed_at` uses `DATETIME2(6)`, retaining the existing UTC conversion and preserving new Python microseconds. The migration preserves legacy `DATETIME` values exactly as previously returned to Python, including rounded milliseconds. It cannot recover precision already lost in old writes, and its legacy correction runs only during upgrade. Unrelated timestamp columns are unchanged.

Downgrade refuses **before changing the schema** if explicitly retained observations remain, or a SQL Server observation timestamp cannot return to its legacy app-visible value without loss. Explicitly delete retained evidence when unlinked before downgrading; do not silently discard or round it. Upgrade application writers together with the schema: old writers do not understand retention and are unsupported against the upgraded database. SQLite keeps automatic startup migrations; Azure SQL still needs the explicit deployment migration described above.

### Stored-result analytics queries

`pyrit.memory.attack_analytics.AttackAnalyticsReader` reads raw saved-outcome
counts, grouped metadata, lightweight result pages, and bounded facets through
`report_async`, `results_async`, and `facets_async` on native async sessions.
`AttackAnalyticsQueryCompiler` builds the SQLite or SQL Server statements;
`analytics_sql` supplies dialect-specific JSON expressions. These internal memory
modules do not import an analytics SDK, calculate success rates, rescore outcomes,
or load scores, conversations, media, or complete `AttackResult` objects.

The query grain is a distinct stored `AttackResultEntry.id`. Different result IDs
sharing a conversation remain different results. For callers that need full result
objects, `MemoryInterface.get_attack_results_async` accepts the opt-in
`result_selection=AttackResultSelection.ALL_RESULTS` mode. The deprecated sync
method also accepts this mode. Both still default to `LATEST_PER_CONVERSATION`.
The backend's Attack History listing explicitly requests `ALL_RESULTS` and
fingerprints that mode in its cursor; unrelated SDK and scenario callers keep
their existing selection. Turn bounds apply after selection, and neither mode
deletes or rewrites stored duplicates.

Revision `901e6c7bf9d4` follows the published `main` head `34a18645c7e9`. It
bounds `outcome` to 16 characters and adds the computed
`resolved_atomic_attack_identifier_hash` lookup, which it indexes with the
scalar analytics facts. SQLite indexes the relevant JSON text with the scalar
facts; SQL Server uses bounded scalar index keys and includes the JSON columns.
The migration rejects oversized existing outcomes before altering the schema. It
does not generate result IDs or repair historical metadata.

Revision `901e6c7bf9d4` also adds
`AttackResultEntries.objective_target_eval_hash_v1`, indexed alongside outcome.
New writes compute it from the recorded objective target; a bounded migration
backfills supported historical result JSON, including the older direct-attack
layout, and normalized target identifiers where the result JSON is absent.
Unsupported target metadata is logged during backfill, and records without a
supported target remain in the typed missing group; the saved result and its
outcome are still counted.
Objective-target groups, facets, and their filters use this v1 evaluation key.
Lightweight result rows retain the target *content* hash for exact inspection,
while scenario groups retain their saved run IDs and class/model groups retain
their names. The frozen v1 evaluation rules match
`ObjectiveTargetEvaluationIdentifier` at introduction. Do not change them
in place when evaluation rules evolve: add a new versioned column, backfill,
and explicit selection policy instead of silently changing historical groups.

v1 had one pre-release correction before it shipped in a release. Targets
without a model name (HTTP and other non-LLM targets) carry no
behavioral settings, so the original rules merged every such target of a
class into one group. v1 now keys a target with no nonempty
`underlying_model_name` or `model_name` by its content hash, after unwrapping
a wrapper to its first inner target. Targets with a model name keep their
original key. Revision `3f6a9d2c8b1e` recomputes stored keys for databases
that already applied `901e6c7bf9d4`, so existing databases, fresh installs, and
new writes agree. Its downgrade keeps the corrected keys. Objective-target
labels skip blank model names and fall back to the class name, which the SDK
suffixes with a short key. With this correction the v1 definition is frozen
again.

Revision `4a7c2e9f1b36` keeps each result's atomic attack identifier only in
`AtomicAttackIdentifiers`. It links every result with inline identifier JSON to
the identifier that JSON records, completes identifier graphs that the v1.0
backfill stored without the children it could not hash, and copies each
result's write-time evaluation hash into `atomic_attack_eval_hash`. Releases
before 1.2 updated the inline JSON without the link, so a result linked to
another identifier is relinked; the old row stays. Values that are not
identifiers, including those startup repair wrapped in a sentinel because the
database's JSON functions reject them, become sentinel rows. Their results link
these rows, also over an existing link, and identifier readers skip them. It
then drops the
inline `atomic_attack_identifier` column and the computed
`resolved_atomic_attack_identifier_hash` lookup, and keys the facts index on
`atomic_attack_identifier_hash`. Filters, option lists, and analytics read only
the identifier tables. Evaluation-hash filters read `atomic_attack_eval_hash`,
because results from different releases can share one identifier row while
recording different evaluation hashes. Replacing an atomic attack identifier
updates its normalized graph/reference, its evaluation hash, and the frozen v1
target evaluation key in the same transaction. Clearing the identifier clears
all three; updating a derived key directly is rejected. Azure SQL does not
migrate on startup, so run this migration before deploying code that needs it.

Filters OR values within each predicate (converter `ALL` is the exception) and AND
separate predicates, including repeated dimensions. Missing metadata, recorded
empty converter pipelines, and real empty strings retain different typed keys.
Request and response converter membership remains separate. Repeated members
contribute once per result to a group or cell; different groups may overlap.
Attack types, converter names, and harm categories use Unicode-aware lowercase
keys on SQLite memory connections and SQL Server's `LOWER` for grouping and
matching. Display text and case-sensitive dimensions retain their recorded
spelling.

Analytics keys and requested values are limited to 4,096 characters. Older or
custom results may contain longer metadata: they stay stored, contribute to
totals and unrelated groupings, and appear unchanged in result pages. Grouping
or opening a facet with an oversized key raises an explicit
`AnalyticsDataException` instead of truncating it or returning incomplete
counts. Use another dimension or inspect the saved result; long keys are not
supported for exact analytics drill-down.

Analytics read attack and converter metadata from the identifier tables. Where a
converter pipeline is retained in identifier JSON, that recorded list takes
precedence over normalized edges: the published identifier backfill can omit
edges for individual hashless converters without removing those converters from
the saved list. Edges supply names only when no retained list exists. Legacy
`__type__` names are read when the canonical `class_name` key is absent.

SQL Server uses full-width `OPENJSON` scalar projections before grouping, preserving
the shared 4096-character metadata contract. Derived scalar facet and array
membership keys, including mixed array/scalar matrix keys, are projected before
`GROUP BY` so positional parameter binding cannot change the grouped expression.
Filter values use bound sets rather than one copied metadata expression per
choice. Array sources with missing or empty pipeline options are projected once
before their membership checks, keeping accepted requests under SQL Server's
2,100-parameter limit without dropping or sampling values.

A raw report and its first result page share a short consistent read transaction.
Later pages and facets use fresh reads. Cursors are bound to the current filters
and result-ID selection; updated bounds use a half-open UTC interval. Each request
is copied and revalidated before acquiring a session, so changes to the caller's
query during execution cannot mix different filters or axes in one report.
`QueryControl` supplies a monotonic deadline and request-local cancellation signal.
Async session acquisition is bounded by that budget. SQLite's native busy
sleeps are disabled on the request-owned connection because they accumulate
requested sleep durations rather than enforcing an absolute deadline. Analytics
retries only plain `SQLITE_BUSY` reads and report setup operations with paced
asynchronous waits against the shared budget, without restarting the read
transaction. Other database errors, including `SQLITE_BUSY_SNAPSHOT`, propagate.
The original busy timeout is restored and the request's progress handler removed
before releasing the connection, even under repeated task cancellation. A failed
reset discards the connection and propagates the error. Deadline
checks remain cooperative; OS scheduling can delay when a task observes expiry.
SQL Server pool acquisition remains subject to its pool; aioodbc configures
pyodbc query timeouts in its executor before statement cursors are created and
restores them when the session closes. SQL Server reports require SNAPSHOT
support; analytics never changes server isolation settings or enables SQLite
WAL automatically. Query errors propagate rather than returning empty reports.

The optional compact-profile probe (SQLite, and SQL Server for category and
attack-type charts) returns typed raw `RawAnalyticsProfile`
dictionaries with `source0` and optional `source1`/display fields, stored
`outcome`, and result-ID `weight` for a caller to aggregate, not statistics.
For converter axes, the bounded probe emits canonical name arrays so supported
legacy converter objects have the same memberships as SQL grouping.
Its row and per-value limits bound returned metadata, not SQL scans or
intermediate work. The combined-text cap is checked
after fetching the bounded probe, so it is not a peak-memory or network-byte
guarantee. Any overflow uses complete SQL aggregation, never partial counts.
Live Azure SQL validation, malformed legacy converter-name policy, and SQL Server
trailing-space comparison policy remain separate follow-ups.

### Migration revisions are immutable

Once a migration revision is committed, it **must not be modified or deleted**. This is enforced by a pre-commit hook (`enforce_alembic_revision_immutability`). If you need to fix a migration, create a new revision instead.

A release branch is the one exception. A patch release cherry-picks a fix onto a branch cut from an earlier tag, and that fix may legitimately amend a revision that has already shipped, so the hook does not compare history on a release branch. Review is the control there.

### Pre-commit hooks

Two hooks run automatically when you touch memory-related files:

1. **`enforce_alembic_revision_immutability`** — blocks modifications/deletions to existing revision files.
2. **`memory-migrations-check`** — runs `memory_migrations.py check` to verify the schema is in sync.

These hooks trigger on changes to `pyrit/memory/memory_models.py`, `pyrit/memory/migration.py`, and files under `pyrit/memory/alembic/`.
