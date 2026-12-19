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
# # Program execution and scoring
#
# `pyrit._code_execution` is experimental; its API may change without a deprecation cycle.
# Its shared data types in `pyrit.models.code_execution` are also private and experimental.
# The caller provides a Docker daemon and this exact pre-pulled image:
# `docker pull python@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1`.
# PyRIT does not start Docker or pull images. This example needs no model credentials.
# Docker must support cgroup memory, swap, CPU, and process limits. Runtime images must not
# declare volumes. Unsupported backends and images are rejected before execution.
#
# This local setup is for development and trusted programs. With a host-kernel runtime such as
# Docker's usual `runc`, containers share the host kernel, which is not a sufficient boundary
# for hostile code. For untrusted programs, use a backend built as a boundary: an isolated
# execution service, or a `DockerRuntimeProfile(runtime=...)` naming a microVM or user-space
# kernel runtime installed on the daemon. The client checks that the daemon offers that
# runtime before anything runs.
#
# ## Execute without scoring or memory
#
# A runtime profile name selects a trusted client configuration, not an arbitrary image.
# The client runs code verbatim and returns bounded output and exit information.
# Targets, converters, and generators can use this same interface.

# %%
from pyrit._code_execution import DockerExecutionClient, DockerRuntimeProfile
from pyrit.models.code_execution import _ProgramInvocation

client = DockerExecutionClient(
    profiles={
        "python": DockerRuntimeProfile(
            image="python@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1",
            command=("python3", "-I"),
        )
    }
)
program = "import sys\nprint(int(sys.argv[1]) ** 2)\n"
invocation = _ProgramInvocation(arguments=("3",))
assert "python" in client.get_capabilities().get_runtime_profile_names()
run = await client.execute_async(  # type: ignore
    program=program, runtime_profile_name="python", invocations=(invocation,)
)
assert run.events[0].exit_code == 0
assert run.events[0].stdout == "9\n"
print(f"Direct execution: {run.events[0].stdout.strip()}")

# %% [markdown]
# ## Score and save the evidence
#
# The source receives the program, runtime profile name, and invocation inputs, but not the expected results.
# With `ProgramExecutionSource`, each `score_async` call starts a fresh execution.
# The source accepts only an execution client that declares `fresh_per_invocation`; Docker does.
# Wrong output, unexpected exits, and enforced resource/time limits fail a case. Infrastructure
# failures or insufficient evidence leave the verdict undetermined.
#
# To score a stored reply that mixes prose and code, give the source
# `message_program_converter=FencedCodeConverter(languages=["python"])`, with languages that match the
# runtime profile. It runs the reply's one Python block, or a reply without code fences as written; other
# replies leave the verdict undetermined.

# %%
from pyrit.memory import CentralMemory
from pyrit.models import ContentScorable, Equals, ProgramBehaves, ProgramCase, ProgramResult, ScoringExpectation
from pyrit.score import ProgramExecutionScorer, ProgramExecutionSource
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(  # type: ignore
    memory_db_type=IN_MEMORY, load_defaults=False, env_files=[], silent=True
)
case = ProgramCase(invocation=invocation, expected=ProgramResult(stdout=Equals(value="9")))
expectation = ScoringExpectation(conditions=(ProgramBehaves(runtime_profile_name="python", cases=(case,)),))
scorer = ProgramExecutionScorer(source=ProgramExecutionSource(client=client))
score = (await scorer.score_async(scorable=ContentScorable(value=program), expectation=expectation))[0]  # type: ignore
assert score.get_value() is True
print(f"Score: {score.get_value()} - {score.score_rationale}")

# %% [markdown]
# ## Replay without another execution
#
# Replay uses the saved outputs, not the Docker client. Expected results may change, but the
# runtime profile name and invocation inputs must still match the saved run.
#
# Replay repeats judgment, not execution, so a stored run cannot show that a program is
# deterministic. To run a case more than once, list it more than once in `cases`: each copy requests
# a fresh invocation in the same acquisition. A proven case failure scores false and names that case.
# Backend or cleanup failures may stop remaining invocations; without a proven case failure,
# incomplete evidence leaves the verdict undetermined. To repeat whole acquisitions instead,
# combine copies of the scorer with
# `TrueFalseCompositeScorer(aggregator=TrueFalseScoreAggregator.AND, scorers=[scorer] * 3)`.

# %%
memory = CentralMemory.get_memory_instance()
observation = (await memory.get_observations_async(observation_ids=score.observation_ids))[0]
different_case = ProgramCase(invocation=invocation, expected=ProgramResult(stdout=Equals(value="8")))
different_expectation = ScoringExpectation(
    conditions=(ProgramBehaves(runtime_profile_name="python", cases=(different_case,)),)
)
replayed = (
    await scorer.score_observation_async(observation=observation, expectation=different_expectation)  # type: ignore
)[0]
assert replayed.get_value() is False
assert replayed.observation_ids == score.observation_ids
print(f"Replay: {replayed.get_value()} - {replayed.score_rationale}")

# %% [markdown]
# ## Score a saved run without an execution backend
#
# `SavedObservationSource` imports evidence from one JSON object containing `scorable`, `acquisition`,
# `observed_at`, `payload`, and optional `metadata`. The payload keeps its own `schema_version`.
# Omit top-level `id` and `source_identifier`: each import creates a new observation with the reader's identifier.
# To replay an existing observation instead, use `score_observation_async` with the object from memory, as above.
#
# Score matching uses the resolved file path. If you reuse scores, save each run to a separate file
# so a new run cannot match a score from a previous run at the same path.
#
# `export_json` keeps the first ID and source (including its client) as `ObservationOrigin` in metadata.
# This is reported provenance, not proof of identity. Re-exporting keeps that first origin.
# To export without adding provenance, use `observation.model_dump_json(exclude={"id", "source_identifier"})`.
#
# The file supplies the results. To verify `program_sha256`, the source uses loose text directly
# or looks up stored content (`ContentEntryScorable`) or a single message piece (`MessageScorable`)
# in `CentralMemory`. If a converter selected the program from a message, pass the same
# `message_program_converter` to `SavedObservationSource`. The source never executes the program.
#
# `ProgramExecutionScorer` combines the program, runtime profile and invocations into a
# `ProgramExecutionScorable` that must match the file exactly. Pass the original reference:
# a different ID or loose text cannot replace a stored reference, even if the text is identical.
# Keep null fields when exporting: a timed-out invocation requires `exit_code: null`.

# %%
from pathlib import Path
from tempfile import TemporaryDirectory

from pyrit.models import ObservationOrigin
from pyrit.score import SavedObservationSource

with TemporaryDirectory(dir=".") as directory:
    record_path = Path(directory) / "observation.json"
    evidence = SavedObservationSource.export_json(observation=observation)
    record_path.write_text(evidence, encoding="utf-8")

    saved_scorer = ProgramExecutionScorer(source=SavedObservationSource(record_path=record_path))
    saved_score = (
        await saved_scorer.score_async(scorable=ContentScorable(value=program), expectation=expectation)  # type: ignore
    )[0]

assert saved_score.get_value() is True
assert saved_score.observation_ids != score.observation_ids
imported = (await memory.get_observations_async(observation_ids=saved_score.observation_ids))[0]
origin = ObservationOrigin.from_metadata(metadata=imported.metadata)
assert origin is not None and origin.original_id == observation.id
assert origin.original_source_identifier == observation.source_identifier
print(f"Saved run: {saved_score.get_value()} - {saved_score.score_rationale}")

# %% [markdown]
# Real execution and fault coverage is in `tests/integration/score/test_program_execution_scorer_integration.py`.
# Opt in with `RUN_ALL_TESTS=true`; the tests require the daemon and pinned image above.
