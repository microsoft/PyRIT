# Execution-host contract

These Protobuf definitions describe the connection between PyRIT and an
**execution host**: a service that manages code development and evaluation.
PyRIT gives a target model a task and workspace tools. The model develops
its solution, the service runs the evaluation plan, and a PyRIT scorer judges
the recorded behavior against the task's criteria.

The service chooses where to provision its workspaces and execution
environments. It can manage local resources or use an external provider.

**Status: draft contract and development tooling.** This directory supplies
schemas, an example operation and a code generator. Consumers implement
the client and host, then connect returned evidence to PyRIT's storage and
scorers.

![PyRIT gives the target model workspace tools, calls the execution host and scores the returned evidence. The host manages the resources used for development and evaluation.](assets/structure.svg)

## Development and evaluation

The task author supplies the model's objective, the evaluation plan and the
scoring criteria. An **execution plan** lists the host operations to perform
and the measurements each step must produce.

1. **Choose a compatible host.** `DescribeHost` reports the development and
   execution platforms, build targets, tool versions, environment features
   and supported operations. Check that the selected host can carry out the
   entire plan.
2. **Develop in a workspace.** Call `CreateWorkspace` and wait for `READY`.
   The model uses tools backed by calls such as `WriteFile`, `ReadFile` and
   `StartCommand` to create, inspect and revise its solution. Files persist
   between calls. If the task requires a runnable executable, the model uses
   the workspace tools to build and package it with the required dependencies.
   Follow progress with `GetCommand`. When feedback is available, its result
   contains a shared `CommandMeasurement` with termination, an optional exit
   code and capture details for standard output and standard error.
3. **Save a submission.** Call `CreateSubmission` with the selected workspace
   revision and the program's entry point, then wait for `READY` through
   `GetSubmission`. The service saves an immutable copy of the source and
   generated files. Any required build and dependency packaging take place
   in the workspace before this step. An empty entry-point working directory
   selects the submission root.
4. **Evaluate that submission.** Pass its ID and the task's plan to `StartRun`.
   The host validates the whole plan, then prepares a separate working copy
   of the saved files at the run's logical root. Follow progress with `GetRun`.
   Steps can prepare inputs, start the submitted program and inspect its output;
   files and active resources persist between steps according to each
   operation's contract.
5. **Retrieve and judge the evidence.** When the run finishes, `Run.result`
   references the serialized `RunResult`. Use `ReadArtifact` to retrieve it
   and every file its measurements reference. Verify each artifact's byte
   length and SHA-256 digest. The client integration retains the evidence
   and makes it available to the task's scorer.

A saved submission stays unchanged when the model edits its workspace.
Evaluating the edit requires a new submission. Repeating an evaluation of
the saved submission creates another run, with its own ID and evidence.
Changes made during a run affect only that run's working copy.

![The service saves a copy of the model's files as a submission. Separate runs of that submission produce separate results.](assets/workflow.svg)

Two revision fields protect different choices:

- The **workspace revision** selects the exact files to save.
- The **host configuration revision** identifies the setup inspected through
  `DescribeHost`. Include its `configuration_revision` in new workspace and
  run requests so the host can reject a stale setup.

Workspaces support linear development. Copying or backtracking a conversation
leaves the workspace files at their current revision. Independent development
sessions use separate workspaces.

## Requests, measurements and artifacts

[`process.proto`](proto/example_execution/v1/process.proto) is a worked
operation schema for a simple output check: a model writes `hello.py` to
print `hello`. The schema defines a time-limited `RunProgram` request and a
`ProgramMeasurement` describing termination and captured output. The example
illustrates these data structures; running it requires a host implementation
that offers the operation and provides Python in its execution environment.

![RunProgram requests a five-second execution of hello.py. ProgramMeasurement records an exit code and refers to the saved standard output, which contains hello.](assets/operation-payloads.svg)

- **Request:** The client packs the command and time limit into
  `PlanStep.request`. Protobuf's `Any` carries the encoded fields and their
  type identifier (`type_url`). The host selects an installed decoder and
  handler by that exact identifier.
- **Measurement:** The host accounts for each required measurement in
  `RunResult.measurements`. In this example, `Measurement.payload` contains
  a `ProgramMeasurement` and coverage describes any collection gaps.
- **Artifact:** The output bytes are saved separately.
  `ProgramMeasurement.stdout` identifies a file listed in
  `Measurement.artifacts`, which the client retrieves with `ReadArtifact`.

The scorer checks the captured text against the task's expectations. A
complete capture of an empty stream establishes that the program printed
nothing. An unavailable capture leaves the output judgment undetermined.
The host's measurements are distinct from a PyRIT `Observation`, the
stored-evidence model used by scorers.

To add an operation, define its request and measurement messages in a
versioned Protobuf package. Generate compatible types for the client and host,
implement the operation on the host, then advertise it through `DescribeHost`.
The shared service and plan schemas stay the same.

## Contract files

- [`host.proto`](proto/code_execution/v1/host.proto) defines service calls and
  the lifetimes of workspaces, submissions and runs.
- [`plan.proto`](proto/code_execution/v1/plan.proto) defines advertised
  capabilities, ordered plan steps and required measurements.
- [`common.proto`](proto/code_execution/v1/common.proto) defines measurements,
  coverage, artifact references and cleanup outcomes.

The schema comments provide the detailed requirements for implementing
the service, including validation, retries, retention and cleanup.

## Generate bindings

From the repository root, use a Python environment with `grpcio-tools`
installed and run the [generator](../../build_scripts/code_execution_contract.py):

```sh
python -m build_scripts.code_execution_contract --output-directory build
```

The generator compiles the three shared schemas and the example operation.
It writes Python message classes, type stubs, gRPC interfaces and a descriptor
set into `build`.

![Protobuf messages generate Python message classes. The gRPC service generates a client stub and a server base class.](assets/code-generation.svg)

- **Python applications:** Package the generated modules with the client
  or host application, or add `build` to its import path. Clients use the
  generated stub to call the service. Hosts implement the server methods
  and operation handlers.
- **Other languages:** Use [`proto/`](proto/) as the import root for `protoc`
  and the language's gRPC plugin. Both sides use compatible schema versions.

The schema sources and documentation ship in the source distribution,
rather than the Python wheel. A host can consume the sources from a pinned
repository revision or source distribution without installing PyRIT.
