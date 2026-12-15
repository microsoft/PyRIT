# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Deterministic Docker fault injection; real execution is covered by integration tests."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING, TypeVar, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai.types.responses import ResponseOutputText
from unit.async_utils import (
    TEST_WATCHDOG_SECONDS,
    drain_tasks_async,
    wait_for_completion_async,
    wait_for_event_async,
)

from pyrit._code_execution import (
    DockerExecutionClient,
    DockerRuntimeProfile,
    ExecutionClient,
    ExecutionInfrastructureError,
    ExecutionInputError,
    docker_client,
)
from pyrit._code_execution.docker_client import _ClientOutput, _ContainerState, _InvocationResult
from pyrit.models import MessagePiece
from pyrit.models.code_execution import _ExecutionRun, _ProgramInvocation
from pyrit.prompt_target import ExecutionToolProvider, OpenAIResponseTarget

if TYPE_CHECKING:
    from collections.abc import Awaitable
    from pathlib import Path

_T = TypeVar("_T")

_IMAGE = "python@sha256:" + "c" * 64
_STARTED = "2026-10-21T00:00:00Z"


@pytest.fixture
def client(tmp_path: Path) -> DockerExecutionClient:
    instance = DockerExecutionClient(
        profiles={"python": DockerRuntimeProfile(image=_IMAGE, command=("python3", "-I"))},
        docker_executable=str(tmp_path / "no-docker"),
    )
    instance._temp_root = tmp_path
    return instance


def _process(*, returncode: int | None = 0, output: bytes = b"ok", eof: bool = True) -> MagicMock:
    process = MagicMock(spec=asyncio.subprocess.Process)
    process.returncode, process.stdin = returncode, None
    readers = [asyncio.StreamReader(), asyncio.StreamReader()]
    for reader, data in zip(readers, (output, b""), strict=True):
        reader.feed_data(data)
        if eof:
            reader.feed_eof()
    process.stdout, process.stderr = readers
    exited = asyncio.Event()
    if returncode is not None:
        exited.set()

    async def wait_async() -> int:
        await exited.wait()
        code = process.returncode
        assert isinstance(code, int)
        return code

    def kill() -> None:
        process.returncode = -9
        exited.set()
        for reader in readers:
            reader.feed_eof()

    process.wait = AsyncMock(side_effect=wait_async)
    process.kill.side_effect = kill
    process.communicate = AsyncMock(return_value=(b"", b""))
    return process


def _control(
    *,
    state: str = "exited",
    code: int = 0,
    oom: bool = False,
    removal_fails: bool = False,
    inspect_fails: bool = False,
    capabilities: str = "cgroupfs true true true true true",
    volumes: str = "null",
) -> AsyncMock:
    async def command_async(*arguments: str) -> tuple[int, str]:
        nonlocal state, code
        if arguments[0] == "info":
            return 0, capabilities
        if arguments[:2] == ("image", "inspect"):
            return 0, volumes
        if arguments[0] == "inspect":
            if inspect_fails:
                return -1, "docker inspect timed out"
            started = "0001-01-01T00:00:00Z" if state == "created" else _STARTED
            return 0, f"{state} {code} {str(oom).lower()} {started}"
        if arguments[0] == "kill":
            state, code = "exited", 137
            return 0, ""
        if arguments[:2] == ("container", "ls"):
            return 0, ""
        assert arguments[:3] == ("rm", "--force", "--volumes"), arguments
        return (1, "daemon unavailable") if removal_fails else (0, "")

    return AsyncMock(side_effect=command_async)


async def test_a_failed_inspection_after_a_run_is_not_reported_as_never_started_async(
    client: DockerExecutionClient,
) -> None:
    with (
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=_process(output=b"ran")),
        patch.object(client, "_control_async", _control(inspect_fails=True)),
        pytest.raises(ExecutionInfrastructureError, match="could not inspect the container") as raised,
    ):
        await _run_async(client)
    # The program may have run, so the outcome stays unknown rather than "never started".
    assert raised.value.invoked is True


async def test_a_docker_client_that_cannot_start_reports_the_program_as_not_run_async(
    client: DockerExecutionClient,
) -> None:
    with (
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, side_effect=OSError("not found")),
        patch.object(client, "_control_async", _control()),
        pytest.raises(ExecutionInfrastructureError, match="could not start") as raised,
    ):
        await _run_async(client)
    assert raised.value.invoked is False


async def _run_async(client: DockerExecutionClient) -> _ExecutionRun:
    return await client.execute_async(
        program="print('ok')", runtime_profile_name="python", invocations=(_ProgramInvocation(),)
    )


@pytest.mark.parametrize(
    "capabilities",
    [
        "none true true true true true",
        "cgroupfs false true true true true",
        "cgroupfs true false true true true",
        "systemd true true false true true",
        "systemd true true true false true",
        "systemd true true true true false",
        "",
        "unexpected response",
    ],
)
async def test_unsupported_resource_controls_prevent_execution_async(
    client: DockerExecutionClient, tmp_path: Path, capabilities: str
) -> None:
    with (
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as launch,
        patch.object(client, "_control_async", _control(capabilities=capabilities)),
        pytest.raises(ExecutionInfrastructureError, match="must support cgroup") as raised,
    ):
        await _run_async(client)
    assert raised.value.invoked is False
    launch.assert_not_awaited()
    assert await asyncio.to_thread(lambda: list(tmp_path.iterdir())) == []


@pytest.mark.parametrize("volumes", ['{"/data":{}}', '{"/tmp":{}}', "invalid metadata"])
async def test_image_volumes_prevent_execution_async(
    client: DockerExecutionClient, tmp_path: Path, volumes: str
) -> None:
    with (
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as launch,
        patch.object(client, "_control_async", _control(volumes=volumes)),
        pytest.raises(ExecutionInfrastructureError, match="must not declare volumes") as raised,
    ):
        await _run_async(client)
    assert raised.value.invoked is False
    launch.assert_not_awaited()
    assert await asyncio.to_thread(lambda: list(tmp_path.iterdir())) == []


async def test_systemd_controls_and_empty_volume_map_allow_execution_async(client: DockerExecutionClient) -> None:
    with (
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=_process()),
        patch.object(client, "_control_async", _control(capabilities="systemd true true true true true", volumes="{}")),
    ):
        assert (await _run_async(client)).events[0].exit_code == 0


@pytest.mark.parametrize(("command", "message"), [("info", "resource support"), ("image", "runtime image")])
async def test_preflight_failures_prevent_execution_async(
    client: DockerExecutionClient, command: str, message: str
) -> None:
    healthy = _control()

    async def control_async(*arguments: str) -> tuple[int, str]:
        if arguments[0] == command:
            return 1, "unavailable"
        # healthy wraps command_async, which returns tuple[int, str].
        return cast("tuple[int, str]", await healthy(*arguments))

    with (
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as launch,
        patch.object(client, "_control_async", side_effect=control_async),
        pytest.raises(ExecutionInfrastructureError, match=f"could not inspect.*{message}") as raised,
    ):
        await _run_async(client)
    assert raised.value.invoked is False
    launch.assert_not_awaited()


def test_run_arguments_enforce_runtime_and_isolation(client: DockerExecutionClient, tmp_path: Path) -> None:
    command = ("python3", "-I", "/program/main.py", "argument")
    argv = client._run_arguments(
        name="test-container", profile=client._profiles["python"], program_dir=tmp_path, resolved_command=command
    )
    for flag, value in {
        "--pull": "never",
        "--log-driver": "none",
        "--network": "none",
        "--cap-drop": "ALL",
        "--security-opt": "no-new-privileges",
        "--user": "65534:65534",
        "--memory": "256m",
        "--memory-swap": "256m",
        "--cpus": "1.0",
        "--pids-limit": "64",
    }.items():
        assert argv[argv.index(flag) + 1] == value
    assert "--read-only" in argv and "--privileged" not in argv
    assert argv[argv.index("--entrypoint") + 1] == command[0]
    assert argv.index("--entrypoint") < argv.index(_IMAGE)
    assert argv[argv.index(_IMAGE) + 1 :] == list(command[1:])
    assert argv[argv.index("--mount") + 1].endswith(",target=/program,readonly")


@pytest.mark.parametrize(
    ("state", "code", "oom", "client_code", "error"),
    [
        ("exited", 0, False, 0, None),
        ("exited", 125, False, 125, None),
        ("exited", 137, True, 137, None),
        ("running", 0, False, 1, "still running"),
        ("created", 125, False, 125, "did not start"),
        ("exited", 0, False, 1, "output capture may be incomplete"),
    ],
)
async def test_container_and_client_outcomes_async(
    client: DockerExecutionClient,
    tmp_path: Path,
    state: str,
    code: int,
    oom: bool,
    client_code: int,
    error: str | None,
) -> None:
    process = _process(returncode=client_code)
    control = _control(state=state, code=code, oom=oom)
    with (
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=process),
        patch.object(client, "_control_async", control),
        patch.object(client, "_run_arguments", wraps=client._run_arguments) as arguments,
    ):
        if error is not None:
            with pytest.raises(ExecutionInfrastructureError, match=error) as raised:
                await _run_async(client)
            # Only a container that never started is known not to have run the program.
            assert raised.value.invoked is (state != "created")
        else:
            event = (await _run_async(client)).events[0]
            assert event.exit_code == (None if oom else code)
            assert event.resource_limit_exceeded is oom
            assert event.runtime_image_digest == "sha256:" + "c" * 64
    assert control.call_args_list[-1].args[:3] == ("rm", "--force", "--volumes")
    mounted_dir = arguments.call_args.kwargs["program_dir"]
    assert mounted_dir.name == "program"
    assert mounted_dir.parent.parent == tmp_path
    process.communicate.assert_awaited_once()
    assert await asyncio.to_thread(lambda: list(tmp_path.iterdir())) == []


async def test_startup_consumes_shared_deadline_before_capture_async(client: DockerExecutionClient) -> None:
    process = _process()
    scope_entered = asyncio.Event()

    async def start_async(*, argv: list[str]) -> MagicMock:
        del argv
        assert scope_entered.is_set()
        return process

    output = _ClientOutput(stdout=b"", stdout_truncated=False, stderr=b"", stderr_truncated=False)
    container = _ContainerState(status="exited", exit_code=0, oom_killed=False)
    wait = AsyncMock(return_value=_InvocationResult(output=output, container=container))

    class _NoopTimeout:
        async def __aenter__(self) -> None:
            scope_entered.set()

        async def __aexit__(self, *args: object) -> bool:
            return False

    with (
        patch("pyrit._code_execution.docker_client.asyncio.timeout_at", return_value=_NoopTimeout()) as timeout_at,
        patch.object(client, "_start_client_async", side_effect=start_async),
        patch.object(client, "_wait_for_invocation_async", wait),
        patch.object(client, "_control_async", _control()),
    ):
        assert (await _run_async(client)).events[0].exit_code == 0

    deadline = timeout_at.call_args.args[0]
    assert wait.call_args.kwargs["deadline"] == deadline


async def test_deadline_expiry_during_startup_prevents_capture_async(
    client: DockerExecutionClient, tmp_path: Path
) -> None:
    process, control = _process(returncode=None), _control()

    async def start_async(*, argv: list[str]) -> MagicMock:
        await asyncio.sleep(0)
        return process

    def timeout_at(deadline: float) -> asyncio.Timeout:
        return asyncio.timeout_at(0)

    proxy = SimpleNamespace(**vars(asyncio))
    proxy.timeout_at = timeout_at
    with (
        patch.object(docker_client, "asyncio", proxy),
        patch.object(client, "_start_client_async", side_effect=start_async),
        patch.object(client, "_wait_for_invocation_async", new_callable=AsyncMock) as wait,
        patch.object(client, "_control_async", control),
        pytest.raises(ExecutionInfrastructureError, match="did not finish starting before its deadline"),
    ):
        await _run_async(client)
    wait.assert_not_awaited()
    process.kill.assert_called_once()
    process.communicate.assert_awaited_once()
    assert control.call_args.args[:3] == ("rm", "--force", "--volumes")
    assert await asyncio.to_thread(lambda: list(tmp_path.iterdir())) == []


async def test_capture_and_client_wait_use_remaining_shared_deadline_async(client: DockerExecutionClient) -> None:
    process = _process(returncode=None)
    budgets: list[float | None] = []

    async def stopped_async() -> int:
        process.returncode = 0
        return 0

    async def wait_for_async(future: Awaitable[_T], *, timeout: float | None) -> _T:
        budgets.append(timeout)
        return await asyncio.wait_for(future, timeout=timeout)

    process.wait = AsyncMock(side_effect=stopped_async)
    proxy = SimpleNamespace(**vars(asyncio))
    proxy.wait_for = wait_for_async
    clock = SimpleNamespace(**vars(time))
    clock.monotonic = MagicMock(side_effect=(101.0, 104.0))
    with (
        patch.object(docker_client, "asyncio", proxy),
        patch.object(docker_client, "time", clock),
        patch.object(client, "_control_async", _control()),
    ):
        result = await client._wait_for_invocation_async(process=process, name="test", stdin=None, deadline=110.0)
    assert budgets == [9.0, 6.0]
    assert result.container.exit_code == 0 and not result.timed_out
    assert result.output.stdout == b"ok"


@pytest.mark.parametrize(("before_capture_yields", "after_eof_yields"), [(0, 0), (1, 0), (0, 3), (3, 3)])
@pytest.mark.parametrize(
    ("eof", "state", "error"),
    [
        (False, "exited", "a program timeout could not be established"),
        (True, "running", "still running"),
        (True, "exited", None),
        (False, "running", None),
    ],
)
async def test_deadline_distinguishes_stalled_capture_client_and_program_async(
    client: DockerExecutionClient,
    tmp_path: Path,
    eof: bool,
    state: str,
    error: str | None,
    before_capture_yields: int,
    after_eof_yields: int,
) -> None:
    process, control = _process(returncode=None, eof=eof), _control(state=state)
    collecting, captured = asyncio.Event(), asyncio.Event()
    phases: list[str] = []
    capture_tasks: list[asyncio.Task[object]] = []
    collect = client._collect_output_async

    async def collect_async(*, process: asyncio.subprocess.Process, stdin: str | None) -> _ClientOutput:
        task = asyncio.current_task()
        assert task is not None
        capture_tasks.append(task)
        for _ in range(before_capture_yields):
            await asyncio.sleep(0)
        collecting.set()
        output = await collect(process=process, stdin=stdin)
        for _ in range(after_eof_yields):
            await asyncio.sleep(0)
        captured.set()
        return output

    async def wait_for_async(future: Awaitable[_T], *, timeout: float | None) -> _T:
        if not phases:
            if eof:
                output = await asyncio.wait_for(future, timeout=TEST_WATCHDOG_SECONDS)
                assert captured.is_set()
                phases.append("capture-complete")
                return output
            assert isinstance(future, asyncio.Future)
            await wait_for_event_async(event=collecting, tasks=[future])
            assert not future.done() and not captured.is_set()
            phases.append("capture-timeout")
            return await asyncio.wait_for(future, timeout=0)
        if eof:
            assert phases == ["capture-complete"] and captured.is_set()
            phases.append("client-timeout")
            return await asyncio.wait_for(future, timeout=0)
        assert phases == ["capture-timeout"]
        phases.append("capture-drain")
        return await asyncio.wait_for(future, timeout=timeout)

    # Change only this module's waits; collection, classification, and cleanup remain real.
    proxy = SimpleNamespace(**vars(asyncio))
    proxy.wait_for = wait_for_async
    with (
        patch.object(docker_client, "asyncio", proxy),
        patch.object(client, "_collect_output_async", side_effect=collect_async),
        patch.object(proxy, "create_subprocess_exec", new_callable=AsyncMock, return_value=process),
        patch.object(client, "_control_async", control),
    ):
        if error is not None:
            with pytest.raises(ExecutionInfrastructureError, match=error):
                await _run_async(client)
        else:
            event = (await _run_async(client)).events[0]
            assert event.timed_out is (not eof)
            assert event.exit_code == (0 if eof else None)
            assert event.stdout_truncated and event.stderr_truncated
            assert event.stdout == "ok" and event.stderr == ""
    expected_phases = ["capture-complete", "client-timeout"] if eof else ["capture-timeout"]
    if not eof and state == "running":
        expected_phases.append("capture-drain")
    assert phases == expected_phases
    assert len(capture_tasks) == 1 and capture_tasks[0].done()
    commands = [call.args[0] for call in control.call_args_list]
    assert ("kill" in commands) is (state == "running" and not eof)
    assert commands.count("kill") == int(state == "running" and not eof)
    assert commands.count("rm") == 1
    assert commands[-1] == "rm"
    process.kill.assert_called_once()
    process.communicate.assert_awaited_once()
    assert await asyncio.to_thread(lambda: list(tmp_path.iterdir())) == []


@pytest.mark.parametrize("count", [1, 2])
async def test_cleanup_failure_keeps_evidence_and_stops_further_invocations_async(
    client: DockerExecutionClient, count: int
) -> None:
    with (
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=_process()) as launch,
        patch.object(client, "_control_async", _control(removal_fails=True)),
    ):
        run = await client.execute_async(
            program="print('ok')", runtime_profile_name="python", invocations=(_ProgramInvocation(),) * count
        )
    assert len(run.events) == 1 and run.events[0].exit_code == 0
    assert "could not remove container" in run.warnings[0]
    assert bool(run.reasons) is (count > 1)
    launch.assert_awaited_once()


async def test_failure_after_a_completed_invocation_returns_partial_results_async(
    client: DockerExecutionClient,
) -> None:
    with (
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, side_effect=[_process(), OSError("offline")]),
        patch.object(client, "_control_async", _control()),
    ):
        run = await client.execute_async(
            program="print('ok')", runtime_profile_name="python", invocations=(_ProgramInvocation(),) * 2
        )
    assert [event.invocation_index for event in run.events] == [0]
    assert run.reasons[0].startswith("execution backend error at invocation 1: ") and "offline" in run.reasons[0]


@pytest.mark.parametrize("failed", [False, True])
async def test_startup_is_owned_until_cleanup_async(
    client: DockerExecutionClient, tmp_path: Path, failed: bool
) -> None:
    process, entered, release = _process(returncode=None), asyncio.Event(), asyncio.Event()
    created: list[str] = []
    healthy = _control()

    async def start_async(*args: str, **kwargs: object) -> MagicMock:
        created.append(args[args.index("--name") + 1])
        entered.set()
        await release.wait()
        if failed:
            raise OSError("stdio connection failed after container creation")
        return process

    async def control_async(*arguments: str) -> tuple[int, str]:
        if arguments[0] in ("info", "image"):
            # healthy wraps command_async, which returns tuple[int, str].
            return cast("tuple[int, str]", await healthy(*arguments))
        if arguments[:2] == ("container", "ls"):
            assert f"name=^/{created[0]}$" in arguments
            return 0, created[0]
        assert arguments == ("rm", "--force", "--volumes", created[0])
        return 0, ""

    with (
        patch("asyncio.create_subprocess_exec", side_effect=start_async),
        patch.object(client, "_control_async", side_effect=control_async) as control,
    ):
        task = asyncio.create_task(_run_async(client))
        try:
            await wait_for_event_async(event=entered, tasks=[task])
            if not failed:
                for _ in range(2):
                    task.cancel()
                    await asyncio.sleep(0.01)
                assert not task.done()
                assert all(call.args[0] in ("info", "image") for call in control.call_args_list)
            release.set()
            with pytest.raises(ExecutionInfrastructureError if failed else asyncio.CancelledError):
                await wait_for_completion_async(future=task)
        finally:
            release.set()
            await drain_tasks_async(task)
    assert control.call_args.args == ("rm", "--force", "--volumes", created[0])
    assert await asyncio.to_thread(lambda: list(tmp_path.iterdir())) == []
    if not failed:
        process.kill.assert_called_once()
        process.communicate.assert_awaited_once()


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_program_bytes_and_readonly_file_cleanup(client: DockerExecutionClient, tmp_path: Path, newline: str) -> None:
    workspace = tmp_path / "workspace"
    path = workspace / "program" / "main.py"
    program = "print('\u00e9')\nprint(42)\n".replace("\n", newline)
    try:
        client._write_program(workspace_dir=workspace, program_path=path, program=program)
        assert path.read_bytes() == program.encode("utf-8")
        if os.name == "posix":
            assert stat.S_IMODE(workspace.stat().st_mode) == 0o700
            assert stat.S_IMODE(path.parent.stat().st_mode) == 0o755
            assert stat.S_IMODE(path.stat().st_mode) == 0o444
    finally:
        client._remove_workspace(workspace_dir=workspace, program_path=path)
    assert not workspace.exists()


async def test_a_failed_program_write_is_a_backend_failure_before_anything_runs_async(
    client: DockerExecutionClient, tmp_path: Path
) -> None:
    with (
        patch.object(client, "_control_async", _control()),
        patch("pathlib.Path.write_bytes", side_effect=OSError("disk full")),
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as launch,
        pytest.raises(ExecutionInfrastructureError, match="could not write the program: disk full") as raised,
    ):
        await _run_async(client)
    assert raised.value.invoked is False
    assert isinstance(raised.value.__cause__, OSError)
    launch.assert_not_awaited()
    # The partial workspace is removed.
    assert await asyncio.to_thread(lambda: list(tmp_path.iterdir())) == []


@pytest.mark.parametrize("stage", ["drain", "close"])
async def test_input_cancellation_aborts_buffered_writes_async(stage: str) -> None:
    stream = MagicMock(spec=asyncio.StreamWriter)
    stream.transport = MagicMock(spec=asyncio.WriteTransport)
    blocked, released = asyncio.Event(), asyncio.Event()

    async def drain_async() -> None:
        if stage == "drain":
            blocked.set()
            await asyncio.Event().wait()

    async def close_async() -> None:
        if stage == "close":
            blocked.set()
        await released.wait()

    stream.transport.abort.side_effect = released.set
    stream.drain, stream.wait_closed = AsyncMock(side_effect=drain_async), AsyncMock(side_effect=close_async)
    task = asyncio.create_task(DockerExecutionClient._feed_stdin_async(stream=stream, data="input"))
    await wait_for_event_async(event=blocked, tasks=[task])
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    stream.transport.abort.assert_called_once()
    stream.wait_closed.assert_awaited_once()


@pytest.mark.parametrize("phase", ["write", "remove"])
@pytest.mark.parametrize("cancel", [False, True])
async def test_file_work_does_not_block_or_outlive_the_call_async(
    client: DockerExecutionClient, tmp_path: Path, phase: str, cancel: bool
) -> None:
    entered, release = threading.Event(), threading.Event()
    operation = "_write_program" if phase == "write" else "_remove_workspace"
    original = getattr(client, operation)
    loop_thread = threading.get_ident()

    def gated(**kwargs: object) -> None:
        assert threading.get_ident() != loop_thread
        entered.set()
        assert release.wait(TEST_WATCHDOG_SECONDS), "file work blocked the event loop"
        original(**kwargs)

    with (
        patch.object(client, operation, side_effect=gated),
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=_process()),
        patch.object(client, "_control_async", _control()),
    ):
        task = asyncio.create_task(_run_async(client))
        try:
            for _ in range(200):
                if entered.is_set():
                    break
                await asyncio.sleep(0.01)
            assert entered.is_set()
            if cancel:
                for _ in range(2):
                    task.cancel()
                    await asyncio.sleep(0.01)
                assert not task.done()
            release.set()
            if cancel:
                with pytest.raises(asyncio.CancelledError):
                    await wait_for_completion_async(future=task)
            else:
                assert (await wait_for_completion_async(future=task)).events[0].exit_code == 0
        finally:
            release.set()
            await drain_tasks_async(task)
    assert await asyncio.to_thread(lambda: list(tmp_path.iterdir())) == []


@pytest.mark.parametrize("phase", ["container", "management"])
async def test_repeated_cancellation_drains_process_cleanup_async(client: DockerExecutionClient, phase: str) -> None:
    process = _process(returncode=None, eof=False)
    running, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = 0

    async def communicate_async() -> tuple[bytes, bytes]:
        nonlocal calls
        calls += 1
        if phase == "management" and calls == 1:
            running.set()
            await asyncio.Event().wait()
        cleaning.set()
        await release.wait()
        return b"", b""

    async def collect_async(**kwargs: object) -> None:
        running.set()
        await asyncio.Event().wait()

    process.communicate = AsyncMock(side_effect=communicate_async)
    control = _control()
    with (
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=process),
        patch.object(client, "_collect_output_async", side_effect=collect_async),
        patch.object(client, "_control_async", control) if phase == "container" else nullcontext(),
    ):
        task = asyncio.create_task(
            _run_async(client) if phase == "container" else client._control_async("inspect", "test")
        )
        try:
            await wait_for_event_async(event=running, tasks=[task])
            task.cancel()
            await wait_for_event_async(event=cleaning, tasks=[task])
            task.cancel()
            await asyncio.sleep(0.01)
            assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await wait_for_completion_async(future=task)
        finally:
            release.set()
            await drain_tasks_async(task)
    process.kill.assert_called_once()
    assert process.communicate.await_count == (2 if phase == "management" else 1)
    if phase == "container":
        removals = [call for call in control.call_args_list if call.args[0] == "rm"]
        assert len(removals) == 1
        assert removals[0].args[:3] == ("rm", "--force", "--volumes")


@pytest.mark.parametrize("case", ["empty", "unknown", "missing-client"])
async def test_invalid_requests_fail_before_execution_async(client: DockerExecutionClient, case: str) -> None:
    with pytest.raises(ExecutionInfrastructureError if case == "missing-client" else ExecutionInputError) as raised:
        await client.execute_async(
            program="print(1)",
            runtime_profile_name="unknown" if case == "unknown" else "python",
            invocations=() if case == "empty" else (_ProgramInvocation(),),
        )
    if case == "missing-client":
        assert raised.value.invoked is False


@pytest.mark.parametrize(
    "settings", [{"timeout_seconds": 0}, {"pids_limit": 0}, {"max_output_bytes": 0}, {"memory": "bad"}]
)
def test_invalid_limits(settings: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        DockerExecutionClient(profiles={"python": DockerRuntimeProfile(image=_IMAGE, command=("python3",))}, **settings)  # type: ignore[arg-type]


def test_profiles_are_explicit_trusted_configuration() -> None:
    for settings in (
        {"image": "python:latest", "command": ("python3",)},
        {"image": _IMAGE, "command": ()},
        {"image": _IMAGE, "command": ("python3",), "program_filename": "../main.py"},
    ):
        with pytest.raises(ValueError):
            DockerRuntimeProfile(**settings)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DockerExecutionClient(profiles={})
    with pytest.raises(ValueError):
        DockerExecutionClient(profiles={"bad name": DockerRuntimeProfile(image=_IMAGE, command=("python3",))})


async def test_cleanup_after_a_failed_start_warns_when_the_container_cannot_be_checked_async(
    client: DockerExecutionClient, caplog: pytest.LogCaptureFixture
) -> None:
    async def failed_start_async() -> asyncio.subprocess.Process:
        raise ExecutionInfrastructureError("could not start the client")

    startup = asyncio.ensure_future(failed_start_async())
    with (
        patch.object(client, "_control_async", AsyncMock(return_value=(1, "daemon unavailable"))),
        caplog.at_level("WARNING", logger=docker_client.__name__),
    ):
        warning = await client._cleanup_invocation_async(startup=startup, name="pyrit-sandbox-1")

    assert warning == "could not verify cleanup of container pyrit-sandbox-1: daemon unavailable"
    assert "Docker cleanup failed" in caplog.text


async def test_a_capture_that_outlives_the_stopped_client_is_an_infrastructure_failure_async(
    client: DockerExecutionClient,
) -> None:
    process = _process(returncode=None)
    capture = asyncio.ensure_future(asyncio.Event().wait())
    try:
        with (
            patch.object(client, "_control_async", _control(state="running")),
            patch.object(client, "_CONTROL_TIMEOUT_SECONDS", 0.01),
            pytest.raises(ExecutionInfrastructureError, match="did not finish after stopping"),
        ):
            await client._finish_timed_out_capture_async(process=process, name="pyrit-sandbox-1", capture=capture)  # type: ignore[arg-type]
    finally:
        capture.cancel()
    process.kill.assert_called_once()


async def test_unreadable_client_output_is_an_infrastructure_failure_async(client: DockerExecutionClient) -> None:
    process = _process()
    process.stdout = MagicMock(read=AsyncMock(side_effect=OSError("pipe closed")))

    with pytest.raises(ExecutionInfrastructureError, match="could not capture Docker client output: pipe closed"):
        await client._collect_output_async(process=process, stdin=None)


@pytest.mark.parametrize(
    ("state", "message"),
    [
        (f"exited not-a-code false {_STARTED}", "invalid exit code: 'not-a-code'"),
        (f"exited 0 maybe {_STARTED}", "invalid memory-kill state: 'maybe'"),
    ],
)
async def test_malformed_container_state_is_an_infrastructure_failure_async(
    client: DockerExecutionClient, state: str, message: str
) -> None:
    with (
        patch.object(client, "_control_async", AsyncMock(return_value=(0, state))),
        pytest.raises(ExecutionInfrastructureError, match=message),
    ):
        await client._inspect_async(name="pyrit-sandbox-1", cli_stderr=b"")


def test_capabilities_declare_the_configured_runtimes_and_limits(client: DockerExecutionClient) -> None:
    capabilities = client.get_capabilities()
    assert isinstance(client, ExecutionClient)
    assert capabilities.get_runtime_profile_names() == frozenset({"python"})
    assert capabilities.fresh_per_invocation is True
    assert capabilities.min_timeout_seconds == capabilities.default_timeout_seconds == 10.0
    assert capabilities.max_timeout_seconds == 10.0
    assert capabilities.max_arguments_bytes == 8_192
    assert capabilities.max_arguments == 1_024


@pytest.mark.usefixtures("patch_central_database")
async def test_a_model_tool_call_runs_in_a_container_and_returns_its_result_async(
    client: DockerExecutionClient,
) -> None:
    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="mock-key",
        tool_providers=[ExecutionToolProvider(client=client)],
    )
    call = MagicMock(status="completed", error=None)
    call.output = [MagicMock(type="function_call", call_id="call_1", arguments=json.dumps({"program": "print('ok')"}))]
    call.output[0].name = "run_python"
    answer = MagicMock(status="completed", error=None)
    text = ResponseOutputText(annotations=[], text="It printed ok.", type="output_text")
    answer.output = [MagicMock(type="message", content=[text])]
    sent: list[list[dict[str, object]]] = []

    async def create_async(**kwargs: object) -> MagicMock:
        sent.append(kwargs["input"])  # type: ignore[arg-type]
        return call if len(sent) == 1 else answer

    with (
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=_process(output=b"ok")) as launch,
        patch.object(client, "_control_async", _control()),
        patch.object(target._async_client.responses, "create", side_effect=create_async),
    ):
        responses = await target.send_prompt_async(
            message=MessagePiece(role="user", original_value="Run it").to_message()
        )

    argv = launch.call_args.args
    assert "--network" in argv and argv[argv.index("--network") + 1] == "none"
    output = json.loads(sent[1][-1]["output"])  # type: ignore[arg-type]
    assert (output["exit_code"], output["stdout"], output["timed_out"]) == (0, "ok", False)
    assert responses[-1].get_value() == "It printed ok."


def test_profile_names_that_differ_only_in_punctuation_are_allowed() -> None:
    profile = DockerRuntimeProfile(image=_IMAGE, command=("python3",))
    client = DockerExecutionClient(profiles={"py-3": profile, "py_3": profile})
    assert client.get_capabilities().get_runtime_profile_names() == frozenset({"py-3", "py_3"})


async def test_runtime_profiles_name_and_describe_their_tools_async() -> None:
    client = DockerExecutionClient(
        profiles={
            "python": DockerRuntimeProfile(image=_IMAGE, command=("python3",)),
            "python-numpy": DockerRuntimeProfile(image=_IMAGE, command=("python3",), description="Python 3 with numpy"),
        }
    )

    tools = {tool.name: tool for tool in await ExecutionToolProvider(client=client).get_tools_async()}

    assert sorted(tools) == ["run_python", "run_python_numpy"]
    assert "Python 3 with numpy" in tools["run_python_numpy"].description
    # Docker accepts only its configured timeout, so the tool states it instead of offering a choice.
    assert "timeout_seconds" not in tools["run_python_numpy"].parameters["properties"]  # type: ignore[operator]
    assert "Each run stops after 10 seconds." in tools["run_python_numpy"].description


@pytest.mark.parametrize(
    ("invocation", "timeout_seconds", "message"),
    [
        (_ProgramInvocation(arguments=("x" * 20_000,)), None, "standard input"),
        (_ProgramInvocation(arguments=(" ",) * 8_192), None, "has 8192 arguments"),
        (_ProgramInvocation(stdin="\ud800"), None, "not valid UTF-8"),
        (_ProgramInvocation(), 10.5, "at most 10"),
        (_ProgramInvocation(), 2.5, "at least 10"),
        (_ProgramInvocation(), 0, "at least 10"),
    ],
)
async def test_requests_over_the_limits_are_rejected_before_docker_is_called_async(
    client: DockerExecutionClient, invocation: _ProgramInvocation, timeout_seconds: float | None, message: str
) -> None:
    with (
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as launch,
        patch.object(client, "_control_async", _control()) as control,
        pytest.raises(ExecutionInputError, match=message),
    ):
        await client.execute_async(
            program="print(1)",
            runtime_profile_name="python",
            invocations=(invocation,),
            timeout_seconds=timeout_seconds,
        )
    launch.assert_not_awaited()
    control.assert_not_awaited()


@pytest.mark.parametrize(
    "shape", ["quotes", "quotes-and-a-space", "backslash-quote-pairs", "many-arguments", "most-arguments"]
)
async def test_the_largest_accepted_arguments_fit_the_windows_command_line_async(
    client: DockerExecutionClient, shape: str
) -> None:
    limit = client.get_capabilities().max_arguments_bytes
    count = client.get_capabilities().max_arguments
    assert limit is not None
    assert count is not None
    arguments = {
        "quotes": ('"' * limit,),
        "quotes-and-a-space": ('"' * (limit - 1) + " ",),
        "backslash-quote-pairs": ('\\"' * (limit // 2),),
        "many-arguments": ('"' * (limit // 128),) * 128,
        # Every empty argument still costs two quotes and a separator.
        "most-arguments": ('"' * (limit - 1) + " ",) + ("",) * (count - 1),
    }[shape]
    with (
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=_process()) as launch,
        patch.object(client, "_control_async", _control()),
    ):
        await client.execute_async(
            program="print(1)", runtime_profile_name="python", invocations=(_ProgramInvocation(arguments=arguments),)
        )
    # Windows quotes each argument this way, which can double it, and CreateProcess accepts at most
    # 32,767 characters, including the terminating null.
    assert len(subprocess.list2cmdline(launch.await_args.args)) < 32_767


@pytest.mark.parametrize(("timeout_seconds", "expected"), [(None, 10.0), (10, 10.0)])
async def test_each_invocation_gets_the_configured_timeout_async(
    client: DockerExecutionClient, timeout_seconds: float | None, expected: float
) -> None:
    run = AsyncMock(side_effect=AssertionError("stop after recording the timeout"))
    with (
        patch.object(client, "_control_async", _control()),
        patch.object(client, "_run_invocation_async", run),
        pytest.raises(AssertionError, match="stop after"),
    ):
        await client.execute_async(
            program="print(1)",
            runtime_profile_name="python",
            invocations=(_ProgramInvocation(),),
            timeout_seconds=timeout_seconds,
        )
    assert run.await_args.kwargs["timeout_seconds"] == expected


_RUNTIMES = '{"io.containerd.runc.v2":{"path":"runc"},"runc":{"path":"runc"},"runsc":{"path":"/usr/bin/runsc"}}'


def _runtime_client(tmp_path: Path, *, runtime: str | None = "runsc") -> DockerExecutionClient:
    instance = DockerExecutionClient(
        profiles={"python": DockerRuntimeProfile(image=_IMAGE, command=("python3", "-I"), runtime=runtime)},
        docker_executable=str(tmp_path / "no-docker"),
    )
    instance._temp_root = tmp_path
    return instance


def _control_with_runtimes(*, status: int = 0, runtimes: str = _RUNTIMES) -> AsyncMock:
    healthy = _control()

    async def control_async(*arguments: str) -> tuple[int, str]:
        if arguments == ("info", "--format", "{{json .Runtimes}}"):
            return status, runtimes
        response: tuple[int, str] = await healthy(*arguments)
        return response

    return AsyncMock(side_effect=control_async)


async def test_profile_runtime_runs_the_container_under_that_runtime_async(tmp_path: Path) -> None:
    client = _runtime_client(tmp_path)
    control = _control_with_runtimes()
    with (
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=_process()) as launch,
        patch.object(client, "_control_async", control),
    ):
        assert (await _run_async(client)).events[0].exit_code == 0
    argv = list(launch.await_args.args)
    assert argv[argv.index("--runtime") + 1] == "runsc"
    assert argv.index("--runtime") < argv.index(_IMAGE)
    assert ("info", "--format", "{{json .Runtimes}}") in [call.args for call in control.call_args_list]


@pytest.mark.parametrize(
    ("status", "runtimes", "message"),
    [
        (0, '{"runc":{"path":"runc"}}', "does not offer the 'runsc' runtime"),
        (0, "{}", "does not offer the 'runsc' runtime"),
        (0, "not json", "unreadable runtimes"),
        (0, '["runsc"]', "unreadable runtimes"),
        (1, "permission denied", "could not inspect Docker runtimes"),
    ],
)
async def test_a_runtime_the_daemon_does_not_offer_prevents_execution_async(
    tmp_path: Path, status: int, runtimes: str, message: str
) -> None:
    client = _runtime_client(tmp_path)
    with (
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=_process()) as launch,
        patch.object(client, "_control_async", _control_with_runtimes(status=status, runtimes=runtimes)),
        pytest.raises(ExecutionInfrastructureError, match=message) as raised,
    ):
        await _run_async(client)
    assert raised.value.invoked is False
    launch.assert_not_awaited()
    assert await asyncio.to_thread(lambda: list(tmp_path.iterdir())) == []


async def test_default_runtime_keeps_the_command_line_and_identifier_async(client: DockerExecutionClient) -> None:
    control = _control()
    with (
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=_process()) as launch,
        patch.object(client, "_control_async", control),
    ):
        await _run_async(client)
    assert "--runtime" not in launch.await_args.args
    assert ("info", "--format", "{{json .Runtimes}}") not in [call.args for call in control.call_args_list]
    assert set(client.get_identifier().params["profiles"]["python"]) == {"image", "command", "program_filename"}


def test_identifier_records_the_profile_runtime(client: DockerExecutionClient, tmp_path: Path) -> None:
    hardened = _runtime_client(tmp_path).get_identifier()
    assert hardened.params["profiles"]["python"]["runtime"] == "runsc"
    assert hardened != client.get_identifier()


@pytest.mark.parametrize("runtime", ["", "--privileged", "run sc", "../runsc"])
def test_runtime_must_be_a_plain_name(runtime: str) -> None:
    with pytest.raises(ValueError, match="plain runtime name"):
        DockerRuntimeProfile(image=_IMAGE, command=("python3",), runtime=runtime)
