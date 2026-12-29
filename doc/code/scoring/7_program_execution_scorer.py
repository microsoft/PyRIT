# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---

# %% [markdown]
# # Program-execution evidence scoring
#
# Import saved evidence with `SavedObservationSource`, then judge it with `ProgramExecutionScorer`.
# This example is fully offline: it needs no Docker, execution client, model credentials, live target,
# or network. The record below is **synthetic**, not evidence of a real run. Program text stays data;
# nothing in this notebook executes it.
#
# ## Build a synthetic saved record
#
# The typed record describes one invocation and its reported output. The runtime profile name is
# an evidence label, not a request to configure an interpreter. Private invocation and event models
# remain in `pyrit.models.code_execution` for persisted evidence.

# %%
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from pyrit.memory import CentralMemory
from pyrit.models import (
    Acquisition,
    ComponentIdentifier,
    ContentScorable,
    Equals,
    Observation,
    ObservationOrigin,
    ProgramBehaves,
    ProgramCase,
    ProgramExecutionObservationPayload,
    ProgramExecutionScorable,
    ProgramResult,
    ScoringExpectation,
)
from pyrit.models.code_execution import _ProgramExecutionEvent, _ProgramInvocation
from pyrit.score import ProgramExecutionScorer, SavedObservationSource
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(  # type: ignore
    memory_db_type=IN_MEMORY, load_defaults=False, env_files=[], silent=True
)
memory = CentralMemory.get_memory_instance()

program = "import sys\nprint(int(sys.argv[1]) ** 2)\n"
invocation = _ProgramInvocation(arguments=("3",))
execution_anchor = ProgramExecutionScorable(
    program=ContentScorable(value=program), runtime_profile_name="python", invocations=(invocation,)
)
synthetic_observation = Observation(
    source_identifier=ComponentIdentifier(class_name="SyntheticEvidence", class_module="example"),
    acquisition=Acquisition.COMPLETE,
    observed_at=datetime(2026, 1, 1, 12, 0, 0, 123456, tzinfo=UTC),
    scorable=execution_anchor,
    payload=ProgramExecutionObservationPayload(
        program_sha256=sha256(program.encode("utf-8")).hexdigest(),
        events=(
            _ProgramExecutionEvent(
                invocation_index=0,
                runtime_profile_name="python",
                exit_code=0,
                stdout="9\n",
                duration_ms=1,
            ),
        ),
    ),
    metadata={"example": "synthetic; no program was executed"},
)

# %% [markdown]
# ## Import, score, and retain
#
# `export_json` writes `scorable`, `acquisition`, `observed_at`, `payload`, and `metadata`, preserving
# the first reported identity as `ObservationOrigin`. It omits the top-level ID and source identifier:
# the reader supplies new ones. The original timestamp and payload remain unchanged.
# Origin is reported provenance, not authentication; a matching digest verifies the program text,
# not the truth of the recorded output. Keep null fields when saving evidence.
#
# The scorer passes the program, runtime name, and invocation inputs to the source, not the expected
# result. The saved anchor and program digest must match. Invalid or mismatched records raise errors.
# Use a distinct file path for each record if reusing scores: the source identifier includes that path.
#
# Scoring stores the imported observation with its score. `save_observation_async` promotes it to
# independent retention, so it remains available even if all its scores are later deleted.
# This example uses in-memory storage; use persistent memory to retain evidence across sessions.

# %%
case = ProgramCase(invocation=invocation, expected=ProgramResult(stdout=Equals(value="9")))
expectation = ScoringExpectation(conditions=(ProgramBehaves(runtime_profile_name="python", cases=(case,)),))

with TemporaryDirectory(dir=".") as directory:
    record_path = Path(directory) / "observation.json"
    record_path.write_text(SavedObservationSource.export_json(observation=synthetic_observation), encoding="utf-8")
    source = SavedObservationSource(record_path=record_path)
    scorer = ProgramExecutionScorer(source=source)
    (score,) = await scorer.score_async(scorable=execution_anchor, expectation=expectation)  # type: ignore

assert score.get_value() is True
(observation,) = await memory.get_observations_async(observation_ids=score.observation_ids)  # type: ignore
retained_id = await memory.save_observation_async(observation=observation)  # type: ignore
assert retained_id == observation.id
assert observation.id != synthetic_observation.id
assert observation.source_identifier == source.get_identifier()
assert observation.scorable == execution_anchor
assert observation.observed_at == synthetic_observation.observed_at
assert observation.payload == synthetic_observation.payload
origin = ObservationOrigin.from_metadata(metadata=observation.metadata)
assert origin is not None and origin.original_id == synthetic_observation.id
assert origin.original_source_identifier == synthetic_observation.source_identifier
unchanged_evidence = observation.model_dump(mode="json")
print(f"Saved run: {score.get_value()} - {score.score_rationale}")

# %% [markdown]
# ## Change the criterion, not the evidence
#
# The temporary record file is now gone. `score_observation_async` uses the observation from memory,
# without rereading the file or acquiring new evidence. Only the expected output changes below.
# The recorded program, runtime profile name, and ordered invocation inputs remain the original anchor.
# A different runtime or invocation cannot be substituted during replay; that requires separate evidence.
#
# A proven mismatch scores false. Insufficient evidence leaves the verdict undetermined rather than
# inventing a failure. Rescoring one observation also cannot establish that the program is deterministic.

# %%
different_case = ProgramCase(invocation=invocation, expected=ProgramResult(stdout=Equals(value="8")))
different_expectation = ScoringExpectation(
    conditions=(ProgramBehaves(runtime_profile_name="python", cases=(different_case,)),)
)
(replayed,) = await scorer.score_observation_async(  # type: ignore
    observation=observation, expectation=different_expectation
)
assert replayed.get_value() is False
assert replayed.id != score.id
assert replayed.observation_ids == score.observation_ids == [observation.id]
assert observation.model_dump(mode="json") == unchanged_evidence
print(f"Replay: {replayed.get_value()} - {replayed.score_rationale}")

# %% [markdown]
# Both answers are persisted under distinct score IDs and refer to the same unchanged observation,
# including its timestamp, origin, program digest, and output.

# %%
stored_scores = await memory.get_scores_async(score_ids=[str(score.id), str(replayed.id)])  # type: ignore
assert {stored.id: stored.get_value() for stored in stored_scores} == {score.id: True, replayed.id: False}
(stored_observation,) = await memory.get_observations_async(observation_ids=[observation.id])  # type: ignore
assert stored_observation.model_dump(mode="json") == unchanged_evidence
print(f"Observation: {stored_observation.id} at {stored_observation.observed_at.isoformat()}")
for stored in stored_scores:
    assert stored.observation_ids == [observation.id]
    print(f"Score {stored.id}: {stored.get_value()} -> observation {stored.observation_ids[0]}")

# %% [markdown]
# ## Breaking-change migration
#
# The experimental `pyrit._code_execution` clients, capabilities, and runtime profiles,
# `ExecutionToolProvider`, and the released `ProgramExecutionSource` API have been removed.
# Use `SavedObservationSource` for existing evidence and `score_observation_async` for observations
# already in memory. These are **not live execution replacements**; no built-in live replacement is provided.
# The [shared execution-host contract](../../../contracts/code_execution/README.md) contains schemas
# and development tooling, not an execution backend.
