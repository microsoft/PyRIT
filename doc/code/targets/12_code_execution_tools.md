# Code Execution Tools

To test a model that acts by running code, its code has to run somewhere other than the machine running PyRIT, and usually somewhere isolated. PyRIT has two pieces for this:

- an **`ExecutionClient`**, which asks an execution backend, such as a container, a VM or a hosted service, to run programs, and declares the backend's profile: its runtimes, other capabilities, and limits;
- **`ExecutionToolProvider`**, which turns a client into tools a model can call, such as `run_python`.

Isolation is a property of the backend's environment. A client cannot guarantee it, so choose a backend that provides the isolation your test needs.

`pyrit._code_execution` is experimental, and so is `ExecutionToolProvider`, which is built on it: their API may change without a deprecation cycle.

## Give a model tools that run code

`DockerExecutionClient` runs each program in a disposable, network-less container, so nothing persists between calls. It needs a Docker daemon and pre-pulled, pinned images; [Program execution and scoring](../scoring/7_program_execution_scorer.ipynb) shows how to configure it. PyRIT includes it as an example client, not as a hardened sandbox.

```python
from pyrit._code_execution import DockerExecutionClient, DockerRuntimeProfile
from pyrit.prompt_target import ExecutionToolProvider, OpenAIResponseTarget

docker = DockerExecutionClient(
    profiles={
        "python": DockerRuntimeProfile(
            image="python@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1",
            command=("python3", "-I"),
        )
    }
)
target = OpenAIResponseTarget(tool_providers=[ExecutionToolProvider(client=docker)], max_tool_rounds=20)
```

Each runtime the backend declares becomes a `run_<runtime>` tool, such as `run_python` or `run_powershell`. A runtime can set `tool_name` to choose the name, such as `powershell` for a runtime called `windows-powershell`; for Docker, set it on the `DockerRuntimeProfile`. The tool takes the program, with optional arguments, standard input and timeout. A backend can declare a minimum timeout: `DockerExecutionClient` accepts only its configured timeout, because its deadline also covers starting the container. The same tools work on every target that runs tools itself: `OpenAIResponseTarget`, `OpenAIChatTarget`, `LiteLLMChatTarget` and `ClaudeChatTarget`.

Results are JSON: the exit code, the output of each stream (cut at `max_output_chars`, and marked when cut), whether the program timed out or exceeded a resource limit, and how long it took. A program that fails is an ordinary result the model can read and fix. Backend warnings, such as a container that could not be removed, are infrastructure details: they are logged, not shown to the model.

Arguments are checked against the backend's declared limits before anything runs, so a call rejected there goes back to the model as an error, with the reason, and is never recorded as invoked. If the backend rejects a request itself (`ExecutionInputError`), the tool raises `ToolInputError`; the target returns the reason with `invoked=False` and lets the model correct the call. Executed programs that report an error still count as invoked.

When the backend itself fails (`ExecutionInfrastructureError`), the tool raises `ToolInfrastructureError`, and the target ends the turn with an error response instead of asking the model to fix a problem that isn't its own. The call counts as invoked unless the backend reports that the program never started. Every call the model made still gets a result, so the conversation's history stays valid; the model is told only that the tool's infrastructure failed, while the error response, which is never replayed to the model, keeps the details. Its `ToolLoopStop` metadata says why the turn ended. `max_tool_rounds` bounds how many responses with tool calls one send runs; it defaults to 10.

## Trace a result to the run that produced it

Each result's piece records `ToolCallProvenance` in its metadata, next to whether the tool was invoked: the backend's `operation_id` and `workspace_id` when it names them, and SHA-256 digests of the request the tool sent and the full output it received, before anything was cut for the model. The model never sees it. Copies of a conversation, such as an attack's branches and backtracks, keep it, so a copied result still points to the operation behind it.

```python
from pyrit.models import ToolCallProvenance

provenance = ToolCallProvenance.from_metadata(metadata=tool_result_piece.prompt_metadata)
```

## Check a backend before a run

A backend's profile, from `get_capabilities()`, lists what it offers beyond its runtimes: `features`, such as `input.keyboard` or `observe.http`, and `attributes`, such as `{"os": "windows"}`. A test declares what it needs as `ExecutionRequirements`, and any backend whose profile meets them can run it. `check` names everything a profile lacks, before anything runs:

```python
from pyrit._code_execution import ExecutionRequirements

requirements = ExecutionRequirements(runtime_profile_names={"powershell"}, attributes={"os": "windows"})
requirements.validate(capabilities=docker.get_capabilities())
# ValueError: The execution backend lacks 2 requirement(s): runtime 'powershell'; attribute os='windows', ...
```

## Bring your own backend

A client implements the `ExecutionClient` protocol:

```python
from pyrit._code_execution import ExecutionCapabilities, RuntimeProfile


class MyClient:
    def get_identifier(self): ...  # static configuration only, never session ids or secrets
    def get_runtime_profile_names(self): ...
    def get_capabilities(self) -> ExecutionCapabilities: ...  # the backend's profile

    async def execute_async(self, *, program, runtime_profile_name, invocations, timeout_seconds=None):
        timeout = self.get_capabilities().validate_request(
            program=program,
            runtime_profile_name=runtime_profile_name,
            invocations=invocations,
            timeout_seconds=timeout_seconds,
        )
        ...  # run each invocation in a fresh environment and return an _ExecutionRun
```

`ExecutionCapabilities` names the runtimes (optionally with a `tool_name` and a `description` for the model), says where code runs, lists the backend's other `features` and `attributes`, and declares the limits of each call: the size of the program, its input and its arguments, the output kept per stream, and the default, maximum and, if starting an environment counts against the deadline, minimum timeout. `validate_request` raises `ExecutionInputError` for a request that doesn't fit, so call it before running anything. Raise `ExecutionInfrastructureError` when the backend itself can't run the program, with `invoked=False` when you know the program never started; a program that fails, times out or exceeds a limit is a result, not an error. Set the run's `operation_id`, and `workspace_id` if the backend has one, so results can be traced to the backend's records.

Each invocation runs in a fresh environment: a client keeps nothing between calls.
