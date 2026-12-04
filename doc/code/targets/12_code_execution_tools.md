# Code Execution Tools

To test a model that acts by running code, its code has to run in an isolated environment that you provide. PyRIT has two pieces for this:

- an **`ExecutionClient`**, which asks an execution backend, such as a container, a VM or a hosted service, to run programs, and declares the backend's profile: its runtimes and limits;
- **`ExecutionToolProvider`**, which turns a client into tools a model can call, such as `run_python`.

Isolation is a property of the backend's environment. A client cannot guarantee it, so choose a backend that provides the isolation your test needs.

`pyrit._code_execution` is experimental, and so is `ExecutionToolProvider`, which is built on it: their API may change without a deprecation cycle.

## Give a model tools that run code

`DockerExecutionClient` runs each program in a disposable, network-less container, so nothing persists between calls. It needs a Docker daemon and pre-pulled, pinned images; [Program execution and scoring](../scoring/7_program_execution_scorer.ipynb) shows how to configure it. It mounts each program from PyRIT's temporary directory, so its Docker daemon runs on the machine that runs PyRIT. It is an example client, not a hardened sandbox: use a machine dedicated to evaluation.

```python
from pyrit._code_execution import DockerExecutionClient, DockerRuntimeProfile
from pyrit.executor.attack import PromptSendingAttack
from pyrit.prompt_target import ExecutionToolProvider, OpenAIResponseTarget
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(memory_db_type=IN_MEMORY)

docker = DockerExecutionClient(
    profiles={
        "python": DockerRuntimeProfile(
            image="python@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1",
            command=("python3", "-I"),
        )
    }
)
target = OpenAIResponseTarget(tool_providers=[ExecutionToolProvider(client=docker)], max_tool_rounds=20)
result = await PromptSendingAttack(objective_target=target).execute_async(
    objective="Use run_python to compute the 30th Fibonacci number."
)
```

Each runtime the backend declares becomes a `run_<runtime>` tool, such as `run_python` or `run_powershell`. A runtime can set `tool_name` to choose the name, such as `powershell` for a runtime called `windows-powershell`; for Docker, set it on the `DockerRuntimeProfile`. The tool takes the program, with optional arguments and standard input, and a timeout when the backend accepts a range of them. `DockerExecutionClient` accepts only its configured timeout, because its deadline also covers starting the container, so its tools state that timeout instead. The same tools work on every target that runs tools itself: `OpenAIResponseTarget`, `OpenAIChatTarget`, `LiteLLMChatTarget` and `ClaudeChatTarget`.

Results are JSON: the exit code, the output of each stream as the backend returned it (the backend bounds it and marks what it cut; for Docker, set `max_output_bytes`), whether the program timed out or exceeded a resource limit, and how long it took. A program that fails is an ordinary result the model can read and fix. Backend warnings, such as a container that could not be removed, are infrastructure details: they are logged, not shown to the model.

A call that does not fit the backend's declared limits, or that the backend refuses before it runs the program (`ExecutionInputError`), goes back to the model with the reason and is recorded as not invoked. If the backend itself fails (`ExecutionInfrastructureError`), the tool raises `ToolInfrastructureError` and the turn ends, as for any tool whose infrastructure fails. The call counts as invoked unless the backend reports that the program never started.

## Trace a result to the run that produced it

Each result's piece records `ToolCallProvenance` in its metadata, next to whether the tool was invoked: the backend's `code_execution_id` and `workspace_id` when it names them, and SHA-256 digests of the request the tool sent and the output it received. The model never sees it. Copies of a conversation, such as an attack's branches and backtracks, keep it, so a copied result still points to the run behind it.

```python
from pyrit.memory import CentralMemory
from pyrit.models import ToolCallProvenance

memory = CentralMemory.get_memory_instance()
for piece in await memory.get_message_pieces_async(conversation_id=result.conversation_id):
    if piece.original_value_data_type == "function_call_output":
        print(ToolCallProvenance.from_metadata(metadata=piece.prompt_metadata))
```

Provenance is stored only with the results the target returns. If a later model request in the same turn fails, only the request and an error response are stored: the turn's tool calls, their results and their provenance are lost, and its tool capture is incomplete, so treat the turn as undetermined. A call whose backend failed stores no provenance either; the error response says what failed.

## Bring your own backend

A client implements the `ExecutionClient` protocol. Its profile is fixed for the client's lifetime, so build it once and return it from `get_capabilities()` without I/O:

```python
from pyrit._code_execution import ExecutionCapabilities, RuntimeProfile


class MyClient:
    def __init__(self):
        self._capabilities = ExecutionCapabilities(
            runtime_profiles=(RuntimeProfile(name="python", description="Python 3.12"),),
            fresh_per_invocation=True,  # every invocation runs in a fresh environment
            description="a VM with no network",
            max_timeout_seconds=60,
        )

    def get_identifier(self): ...  # static configuration only, never session ids or secrets

    def get_capabilities(self) -> ExecutionCapabilities:
        return self._capabilities  # fixed; no I/O

    async def execute_async(self, *, program, runtime_profile_name, invocations, timeout_seconds=None):
        timeout = self._capabilities.validate_request(
            program=program,
            runtime_profile_name=runtime_profile_name,
            invocations=invocations,
            timeout_seconds=timeout_seconds,
        )
        ...  # run each invocation in a fresh environment and return an _ExecutionRun
```

Declare `fresh_per_invocation=True` only if every invocation gets a fresh environment. A backend that keeps one environment across calls, such as a long-lived workspace, declares `False`; its tools then tell the model that changes from earlier calls may remain.

Bound each output stream with a limit the operator configures, and set `stdout_truncated` or `stderr_truncated` when you cut it, as `DockerExecutionClient` does with `max_output_bytes`: the tools pass the output to the model as your backend returns it. Raise `ExecutionInfrastructureError` when the backend itself can't run the program, with `invoked=False` when you know the program never started; a program that fails, times out or exceeds a limit is a result, not an error. Set the run's `code_execution_id`, and `workspace_id` if the backend has one, so results can be traced to the backend's records.
