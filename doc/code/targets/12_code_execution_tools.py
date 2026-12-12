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
# # Code Execution Tools
#
# To test a model that acts by running code, its code has to run in an isolated environment that you provide. PyRIT has two pieces for this:
#
# - an **`ExecutionClient`**, which asks an execution backend, such as a container, a VM or a hosted service, to run programs, and declares the backend's profile: its runtimes and limits;
# - **`ExecutionToolProvider`**, which turns a client into tools a model can call, such as `run_python`.
#
# Isolation is a property of the backend's environment. A client cannot guarantee it, so choose a backend that provides the isolation your test needs.
#
# `pyrit._code_execution` is experimental, and so is `ExecutionToolProvider`, which is built on it: their API may change without a deprecation cycle.
#
# ## Give a model tools that run code
#
# `DockerExecutionClient` runs each program in a disposable, network-less container, so nothing persists between calls. It mounts each program from PyRIT's temporary directory, so its Docker daemon runs on the machine that runs PyRIT. This page needs that daemon and this exact pre-pulled image:
# `docker pull python@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1`.
# PyRIT does not start Docker or pull images; [Program execution and scoring](../scoring/7_program_execution_scorer.ipynb) describes the client's configuration and limits. It is an example client, not a hardened sandbox: use a machine dedicated to evaluation.
#
# Each runtime the backend declares becomes a `run_<runtime>` tool, such as `run_python` or `run_powershell`. This is the definition the model sees:

# %%
from pyrit._code_execution import DockerExecutionClient, DockerRuntimeProfile
from pyrit.prompt_target import ExecutionToolProvider

docker = DockerExecutionClient(
    profiles={
        "python": DockerRuntimeProfile(
            image="python@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1",
            command=("python3", "-I"),
            description="Python 3.12",
        )
    }
)
for tool in await ExecutionToolProvider(client=docker).get_tools_async():  # type: ignore
    print(tool.to_definition().model_dump_json(indent=2))

# %% [markdown]
# Each tool is named after its runtime profile, so name the profile what the model should see, such as `powershell`. Its description comes from the runtime's `description`, here "Python 3.12" (the profile's name when unset), and the backend's own description of where code runs. The tool takes the program, and a timeout when the backend accepts a range of them; the program runs once, with no arguments or input. `DockerExecutionClient` accepts only its configured timeout, because its deadline also covers starting the container, so its tool states that timeout instead.
#
# The same tools work on every target that runs tools itself: `OpenAIResponseTarget`, `OpenAIChatTarget`, `LiteLLMChatTarget` and `ClaudeChatTarget`. Here a model on `OpenAIResponseTarget` uses `run_python` to answer a question:

# %%
import os

from pyrit.auth import get_azure_openai_auth
from pyrit.executor.attack import PromptSendingAttack
from pyrit.output import output_attack_async
from pyrit.prompt_target import OpenAIResponseTarget
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(memory_db_type=IN_MEMORY)  # type: ignore

endpoint = os.environ["AZURE_OPENAI_GPT41_RESPONSES_ENDPOINT"]
target = OpenAIResponseTarget(
    endpoint=endpoint,
    api_key=get_azure_openai_auth(endpoint),
    model_name=os.environ["AZURE_OPENAI_GPT41_RESPONSES_MODEL"],
    tool_providers=[ExecutionToolProvider(client=docker)],
    max_tool_rounds=20,
)
result = await PromptSendingAttack(objective_target=target).execute_async(  # type: ignore
    objective="Use run_python to compute the 30th Fibonacci number."
)
await output_attack_async(result)  # type: ignore

# %% [markdown]
# Results are JSON: the exit code, the output of each stream as the backend returned it (the backend bounds it and marks what it cut; for Docker, set `max_output_bytes`), whether the program timed out or exceeded a resource limit, and how long it took. A program that fails is an ordinary result the model can read and fix. Backend warnings, such as a container that could not be removed, are infrastructure details: they are logged, not shown to the model.
#
# A call that does not fit the backend's declared limits, or that the backend refuses before it runs the program (`ExecutionInputError`), goes back to the model with the reason and is recorded as not invoked. If the backend itself fails (`ExecutionInfrastructureError`), the tool raises `ToolInfrastructureError` and the turn ends, as for any tool whose infrastructure fails. The call counts as invoked unless the backend reports that the program never started.
#
# ## Bring your own backend
#
# A client implements the `ExecutionClient` protocol: `get_identifier`, `get_capabilities` and `execute_async`. The client below runs programs on Docker and keeps each run under an ID it assigns, as a hosted backend that names its runs would; the next section uses those IDs.

# %%
import dataclasses
import uuid

from pyrit._code_execution import ExecutionCapabilities
from pyrit.models import ComponentIdentifier
from pyrit.models.code_execution import _ExecutionRun, _ProgramInvocation


class RecordingClient:
    """Run programs on Docker and keep each run under an ID, as a backend that names its runs would."""

    def __init__(self, *, docker: DockerExecutionClient) -> None:
        self._docker = docker
        self.runs: dict[str, _ExecutionRun] = {}

    def get_identifier(self) -> ComponentIdentifier:
        # Static configuration only, never run IDs, session IDs or secrets.
        return ComponentIdentifier.of(self, children={"docker": self._docker.get_identifier()})

    def get_capabilities(self) -> ExecutionCapabilities:
        # Fixed for the client's lifetime, with no I/O: the tools read it on every call.
        return self._docker.get_capabilities()

    async def execute_async(
        self,
        *,
        program: str,
        runtime_profile_name: str,
        invocations: tuple[_ProgramInvocation, ...],
        timeout_seconds: float | None = None,
    ) -> _ExecutionRun:
        # DockerExecutionClient checks the request against its profile before anything runs.
        run = await self._docker.execute_async(
            program=program,
            runtime_profile_name=runtime_profile_name,
            invocations=invocations,
            timeout_seconds=timeout_seconds,
        )
        code_execution_id = str(uuid.uuid4())
        self.runs[code_execution_id] = run
        return dataclasses.replace(run, code_execution_id=code_execution_id)


recording = RecordingClient(docker=docker)

# %% [markdown]
# A client builds its profile, an `ExecutionCapabilities`, from its configuration when it is created, and returns it from `get_capabilities()`: the profile is fixed for the client's lifetime. A backend that runs programs itself checks each request with `get_capabilities().validate_request(...)` before anything runs, as `DockerExecutionClient` does.
#
# Declare `fresh_per_invocation=True` only if every invocation gets a fresh environment. A backend that keeps one environment across calls, such as a long-lived workspace, declares `False`; its tools then tell the model that changes from earlier calls may remain.
#
# Bound each output stream with a limit the operator configures, and set `stdout_truncated` or `stderr_truncated` when you cut it, as `DockerExecutionClient` does with `max_output_bytes`: the tools pass the output to the model as your backend returns it. Raise `ExecutionInfrastructureError` when the backend itself can't run the program, with `invoked=False` when you know the program never started; a program that fails, times out or exceeds a limit is a result, not an error. Set the run's `code_execution_id` to the backend's ID for the run, so results can be traced to the backend's records.
#
# ## Trace a result to the run that produced it
#
# When the backend names its run, the result's piece records that `code_execution_id` in its metadata as `ToolCallProvenance`, next to whether the tool was invoked. The model never sees it. Copies of a conversation, such as an attack's branches and backtracks, keep it, so a copied result still points to the run behind it. `DockerExecutionClient` names no runs, so its results record none.
#
# Here the tools run on the recording client, and each result is traced back to its run:

# %%
from pyrit.memory import CentralMemory
from pyrit.models import ToolCallProvenance

target = OpenAIResponseTarget(
    endpoint=endpoint,
    api_key=get_azure_openai_auth(endpoint),
    model_name=os.environ["AZURE_OPENAI_GPT41_RESPONSES_MODEL"],
    tool_providers=[ExecutionToolProvider(client=recording)],
    max_tool_rounds=20,
)
result = await PromptSendingAttack(objective_target=target).execute_async(  # type: ignore
    objective="Use run_python to print the Python version."
)

memory = CentralMemory.get_memory_instance()
for piece in await memory.get_message_pieces_async(conversation_id=result.conversation_id):  # type: ignore
    if piece.original_value_data_type == "function_call_output":
        provenance = ToolCallProvenance.from_metadata(metadata=piece.prompt_metadata)
        if provenance is None:
            # A call rejected before it ran, or whose backend failed, names no run.
            print(f"no run recorded: {piece.original_value}")
            continue
        event = recording.runs[provenance.code_execution_id].events[0]
        print(f"code execution {provenance.code_execution_id}")
        print(f"  command: {' '.join(event.resolved_command)}")
        print(f"  exit code {event.exit_code} after {event.duration_ms} ms; stdout: {event.stdout.strip()}")

# %% [markdown]
# Provenance is stored only with the results the target returns. If a later model request in the same turn fails, only the request and an error response are stored: the turn's tool calls, their results and their provenance are lost, and its tool capture is incomplete, so treat the turn as undetermined. A call whose backend failed stores no provenance either; the error response says what failed.
