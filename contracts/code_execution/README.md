# Execution-host contract

These Protobuf definitions describe the connection between PyRIT and an
**execution host**: a service that manages code development and evaluation.
PyRIT gives a target model a task and workspace tools. The model develops
its solution, the service runs the evaluation plan, and a PyRIT scorer judges
the recorded behavior against the task's criteria.

The service chooses where to provision its workspaces and execution
environments. It can manage local resources or use an external provider.

**Status: draft contract and development tooling.** PyRIT supplies the
schemas, an example operation and a development generator. The host implementation,
PyRIT client and integration with storage and scoring are separate work.

![PyRIT gives the target model workspace tools, calls the execution host and scores the returned evidence. The host manages the resources used for development and evaluation.](assets/structure.svg)

## Development and evaluation

The task author supplies the model's objective, the evaluation plan and the
scoring criteria. An **execution plan** lists the host operations to perform
and the measurements each step must produce.

1. **Check the selected host.** Connect a client to the chosen endpoint
   and call `DescribeHost`. Compare the task's requirements with the
   development and execution platforms, build targets, features and operations.
   Check `workspace_tool_versions` for development tools and
   `execution_tool_versions` for tools needed during evaluation.
2. **Develop in a workspace.** Call `CreateWorkspace`, poll `GetWorkspace`
   while `PROVISIONING` and continue only on `READY`.
   The model uses tools backed by `WriteFile` and `ReadFile` to create and
   revise its solution across turns. If `supports_workspace_commands` is
   true, the model can also build and test it. Use `StartCommand` and
   `GetCommand` to return feedback, such as compiler errors, to the model.
   `CancelCommand` stops a development command. These three calls are
   optional as a group; all other v1 service methods are required.
3. **Save a submission.** Call `CreateSubmission` with the workspace revision.
   Include an entry point if the plan will launch the program the model
   selected. A plan that supplies its own commands can omit it. The service
   saves an immutable copy of the source and generated files, so complete any
   build and dependency packaging first. Poll `GetSubmission` only while
   `CAPTURING`. Continue only on `READY`; on `FAILED`, inspect the issues.
4. **Evaluate that submission.** Pass its ID and the task's plan to `StartRun`.
   The host validates the plan and prepares a separate working copy of the
   saved files at the run's logical root. The plan clock starts when that
   environment is ready. Steps can prepare inputs, start the program and
   inspect the output. Follow that run with `GetRun`.
5. **Retrieve and judge the evidence.** When the run finishes, `Run.result`
   references the serialized `RunResult`. Use `ReadArtifact` to retrieve it
   and every file its measurements reference. Verify each artifact's byte
   length and SHA-256 digest. Retain the evidence for the task's scorer.

**One tool call can submit a version for evaluation.** A client can wrap
steps 3 and 4 in a single model-facing tool. Keep `host_id`, `submission_id`
and `run_id` with the tool result. The submission ID identifies the saved
files. The run ID identifies one evaluation of those files. Even if the
model edits the workspace later, score that tool call using the evidence
from its original run. Rescoring that evidence requires no new execution.

![The service saves a copy of the model's files as a submission. Separate runs of that submission produce separate results.](assets/workflow.svg)

## Client call guide

- **Retries:** Choose a fresh, nonempty `request_id` for each intended change.
  For `WriteFile`, put it in the header. If you lose the response, retry
  with the same ID and input within the host's `retry_window`. A fresh ID
  on `StartRun` requests another evaluation of the same submission.
- **Host setup:** Copy `HostDescription.configuration_revision` to
  `host_configuration_revision` in `CreateWorkspaceRequest` and `RunSpec`.
- **Files:** Pass the current `Workspace.revision` as `expected_revision`
  for listings, reads, writes, file deletions, commands and submissions.
  Writes and deletions return `workspace_revision`. A command reports
  `input_revision` and, once known, `output_revision`.
- **Lease:** Use `RenewWorkspace` before `expires_at` if development needs
  more time, including during a build. `DeleteWorkspace` releases the
  workspace without deleting saved submissions or runs.
- **Polling:** Stop polling a command when `WorkspaceCommand.finished_at`
  is present and a run when `Run.finalized_at` is present. Treat unrecognized
  outcomes as unknown. For runs, check plan outcome, evidence coverage and
  cleanup independently.

| Condition | gRPC status | Client action |
| --- | --- | --- |
| Empty request ID, zero revision or invalid input | `INVALID_ARGUMENT` | Correct the request. |
| Same accepted ID, different input | `ALREADY_EXISTS` | Recover the original request or use a fresh ID for a new change. |
| Stale workspace revision | `ABORTED` | Refresh the workspace and reconcile the change. |
| Workspace in use | `FAILED_PRECONDITION` / `WORKSPACE_BUSY` | Wait while `BUSY`. Resume only on `READY`. |
| Workspace failed or deleted | `FAILED_PRECONDITION` / `WORKSPACE_FAILED` or `WORKSPACE_DELETED` | Stop waiting. Use a new workspace. |
| Insufficient capacity | `RESOURCE_EXHAUSTED` | Wait for capacity before requesting new work. |
| Submission still being saved or failed | `FAILED_PRECONDITION` / `SUBMISSION_NOT_READY` | Poll only while `CAPTURING`. |
| Submission missing or expired | `NOT_FOUND` | Use a retained submission. |
| Host configuration changed | `FAILED_PRECONDITION` / `STALE_CONFIGURATION` | Repeat discovery and check compatibility. |
| Known submission incompatibility | `FAILED_PRECONDITION` / `INCOMPATIBLE_SUBMISSION` | Select a compatible environment or submission. |
| Artifact missing or expired | `NOT_FOUND` | Report the missing evidence. |
| Host detects corrupt data | `DATA_LOSS` | Reject the transfer and report the damage. |
| Temporary outage | `UNAVAILABLE` | Retry within the applicable limits. |
| Unsupported service method | `UNIMPLEMENTED` | Check the advertised support for that method. |

For the named preconditions, read `pyrit-reason` from gRPC trailing metadata.
Treat unknown reasons as unknown. A rejection before acceptance does not
consume a new request ID.

After acceptance, check the recorded issues:

- `PREPARATION_TIMEOUT`: the run is `FAILED`. The environment never became
  ready, so all steps are skipped.
- `EXECUTION_TIMEOUT`: the run and any interrupted step are `TIMED_OUT`.
  A workspace command reaching its own limit instead reports `COMPLETED`
  with process termination `TIME_LIMIT` once shutdown is confirmed.
- `CLEANUP_UNCONFIRMED`: alert the operator and prevent reuse. A command
  and its workspace become `FAILED` without a stable output revision. A run
  reports `UNCONFIRMED` in its separate cleanup result and keeps its plan
  outcome and evidence.

Workspaces support linear development. Copying or backtracking a conversation
leaves the workspace files at their current revision. Independent development
sessions use separate workspaces.

## Requests, measurements and artifacts

Suppose the task asks for a program that prints `hello`. The model chooses
the executable's name and saves it as the submission's entry point. The
example [`RunProgram`](../../pyrit/proto/pyrit_contracts/example_execution/v1/process.proto) operation
lets the task select `submission_entrypoint` without knowing that filename.
An empty working directory starts the program at the submission root.

Alternatively, a task can supply an explicit `command`, such as `python hello.py`
on a host with Python installed. This uses the specified command and inputs
instead of the entry point. The host must implement the example operation
and advertise it before either form can run.

![RunProgram requests the submitted entry point with a five-second limit. ProcessMeasurement records exit code zero and refers to the captured output containing hello.](assets/operation-payloads.svg)

- **Request:** The client packs the launch choice (`command` or
  `submission_entrypoint`) and time limit into `PlanStep.request`.
  Protobuf's `Any` carries the encoded fields and their type identifier
  (`type_url`). The host selects an installed decoder and handler by that
  exact identifier.
- **Measurement:** The accepted plan (`Run.effective_spec.plan`) lists each
  step's required measurement types. Match them to `RunResult.measurements`
  by step ID and type URL. Every required pair has a record, even if the
  step was skipped. Both this example and workspace commands use
  `ProcessMeasurement` for termination, observed exit status and output.
- **Artifact:** The output bytes are saved separately.
  `ProcessMeasurement.stdout` identifies a file listed in
  `Measurement.artifacts`, which the client retrieves with `ReadArtifact`.

### When a program cannot start

The host distinguishes a rejected request, a problem with the program and
a failure of the execution environment:

| What happened | What the client receives |
| --- | --- |
| The plan selects a saved entry point that is absent or doesn't name a regular file in the submission. | `StartRun` rejects the request with `FAILED_PRECONDITION` / `INCOMPATIBLE_SUBMISSION`. No run is created. |
| A launch attempt confirms that the program or its files prevented it from starting. | The step is `COMPLETED` with `START_FAILED` and no exit code. Both streams are `UNAVAILABLE` with reason `NOT_APPLICABLE`. The launch failure itself can be fully observed. |
| The host's launcher or monitor fails, or the cause of a launch failure is unknown. | The step and run are `FAILED` with an issue. Do not attribute the failure to the program. |

Read `termination` before `exit_code`. Even a zero exit code can come from a
host-initiated stop. A completed step means the host observed the outcome;
the scorer decides whether that outcome meets the task's criteria.

### Reading incomplete evidence

A complete, empty capture means the program printed nothing to that stream.
An unavailable capture leaves that question open. If a required stderr
capture is missing, a scorer that only needs complete stdout can still use it.
If cancellation or a plan deadline cuts a capture short, its coverage is at
most `PARTIAL`. Keep what was observed without assuming anything about the
missing interval. A client can retain the evidence for a PyRIT
[`Observation`](../../pyrit/models/score/observation.py) and apply different
scoring criteria later.

## Shared types and extensions

Only PyRIT publishes types under `pyrit.`. The shared service, plan and
evidence types live in `pyrit.code_execution.v1`. The operation in
`pyrit.example_execution.v1` is an illustration, not a standard operation
that clients can assume hosts implement. Host authors use their own
versioned packages for extensions.

Clients use installed bindings to call `DescribeHost` and enable operations
they understand. A type URL identifies a contract; it does not supply a
decoder or explain what a field means. To reuse a scorer without extra code,
hosts must provide the measurement types and semantics it understands.
For a custom type, the integration author provides the mapping to the
scorer's evidence model in the client integration. Readers without a decoder
preserve the original type URL, payload bytes and all declared artifacts.

Send a new request field only when the host advertises support for it.
If ignoring the field would change the requested behavior, use a new
versioned request type or a new alternative in a required `oneof`. For
example, an older host sees an unknown `RunProgram.launch` choice as unset
and rejects the request instead of silently choosing another program.

## Contract files

- [`host.proto`](../../pyrit/proto/pyrit_contracts/code_execution/v1/host.proto) defines service calls and
  the lifetimes of workspaces, submissions and runs.
- [`plan.proto`](../../pyrit/proto/pyrit_contracts/code_execution/v1/plan.proto) defines advertised
  capabilities, ordered plan steps and required measurements.
- [`common.proto`](../../pyrit/proto/pyrit_contracts/code_execution/v1/common.proto) defines measurements,
  coverage, artifact references and cleanup outcomes.

The schema comments provide the detailed requirements for implementing
the service, including validation, retries, retention and cleanup.

## Use the released contract

PyRIT ships `.proto` sources, not generated bindings. Generate bindings for the shared service and your own operations together, using the compiler version your project supports.

For Python, define your operations in `proto/operations.proto` under your own versioned Protobuf package. Import shared types using paths such as `pyrit_contracts/code_execution/v1/common.proto`. With pinned versions of PyRIT and `grpcio-tools` installed in your code-generation environment, run this from your project root:

```python
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

schema_root = files("pyrit").joinpath("proto")
Path("generated").mkdir(exist_ok=True)

subprocess.run(
    [
        sys.executable,
        "-m",
        "grpc_tools.protoc",
        f"--proto_path={schema_root}",
        "--proto_path=proto",
        "--python_out=generated",
        "--pyi_out=generated",
        "--grpc_python_out=generated",
        "pyrit_contracts/code_execution/v1/common.proto",
        "pyrit_contracts/code_execution/v1/plan.proto",
        "pyrit_contracts/code_execution/v1/host.proto",
        "operations.proto",
    ],
    check=True,
)
```

The two `--proto_path` options resolve shared and local imports. The shared schemas are also listed as inputs because importing a schema does not generate its bindings.

If you do not want to install PyRIT, extract `pyrit/proto/` from a pinned wheel and set `schema_root` to that directory. Preserve its `pyrit_contracts/` subtree.

Check the generated files into your repository and package them with your client or host. Regenerate when the schemas or pinned compiler change; CI can check for drift by comparing fresh output with the checked-in files. At runtime, the bindings require compatible `protobuf` and `grpcio` versions, not PyRIT or the compiler.

## Generate bindings from a PyRIT checkout

From the repository root, use a Python environment with `grpcio-tools`
installed and run the [generator](../../build_scripts/code_execution_contract.py):

```sh
python -m build_scripts.code_execution_contract --output-directory build
```

The generator compiles the three shared schemas and the example operation.
It writes Python message classes, type stubs, gRPC interfaces and a descriptor
set into `build`. The `pyrit_contracts/` prefix keeps schema paths and
generated modules separate from other packages. For example, Python uses
`from pyrit_contracts.code_execution.v1 import host_pb2`. Wire type names
use the declared Protobuf package, such as `pyrit.code_execution.v1.ProcessMeasurement`.

![Protobuf messages generate Python message classes. The gRPC service generates a client stub and a server base class.](assets/code-generation.svg)

- **Python applications:** Package the generated modules with the client
  or host application, or add `build` to its import path. Clients use the
  generated stub to call the service. Hosts implement the server methods
  and operation handlers. Match `protobuf` to the compiler version checked
  by the generated message modules. Use `grpcio` at least as new as the
  version required by the generated gRPC modules. The two version numbers
  are independent.
- **Other languages:** From the repository root, use
  [`pyrit/proto/`](../../pyrit/proto/) and your own schema directory as
  `--proto_path` arguments to `protoc` with the language's gRPC plugin.
  Both sides use compatible schema versions.

The source distribution also includes this documentation and the generator.
A host can consume a pinned repository revision or source distribution
without installing PyRIT.
