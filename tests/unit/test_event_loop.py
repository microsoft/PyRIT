# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Regression coverage for Windows event-loop wakeup channels, which must not take TCP ports."""

import asyncio
import gc
import socket
import sys
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import asynccontextmanager
from unittest.mock import patch

import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route
from starlette.testclient import TestClient

from unit.async_utils import TEST_WATCHDOG_SECONDS, wait_for_completion_async

if sys.platform == "win32":
    import _winapi
    import msvcrt
    from asyncio import windows_utils

pytestmark = [
    pytest.mark.skipif(sys.platform != "win32", reason="Only Windows uses TCP for the loop's private wakeup channel"),
    pytest.mark.timeout(TEST_WATCHDOG_SECONDS, method="thread"),
]

# More one-byte wakeups than the kernel buffers for a pipe or a loopback socket pair.
_UNREAD_WAKEUPS = 70_000


@pytest.fixture
def port_calls() -> Generator[list[str], None, None]:
    """Record each socket call that makes Windows allocate a TCP port."""
    calls: list[str] = []

    def record(name: str) -> Callable[[socket.socket, tuple[str, int]], None]:
        method = getattr(socket.socket, name)

        def recorded(self: socket.socket, address: tuple[str, int]) -> None:
            calls.append(name)
            method(self, address)

        return recorded

    with (
        patch.object(socket.socket, "bind", record("bind")),
        patch.object(socket.socket, "connect", record("connect")),
    ):
        yield calls


async def _running_loop_async() -> asyncio.AbstractEventLoop:
    return asyncio.get_running_loop()


def _asyncio_run() -> asyncio.AbstractEventLoop:
    return asyncio.run(_running_loop_async())


def _proactor_constructor() -> asyncio.AbstractEventLoop:
    with asyncio.Runner(loop_factory=asyncio.ProactorEventLoop) as runner:
        return runner.get_loop()


def _test_client_request() -> asyncio.AbstractEventLoop:
    loops: list[asyncio.AbstractEventLoop] = []

    async def endpoint_async(request: Request) -> Response:
        loops.append(asyncio.get_running_loop())
        return Response()

    # Without a context manager, each request runs in its own portal loop.
    TestClient(Starlette(routes=[Route("/", endpoint_async)])).get("/")
    return loops[0]


def _assert_private_pipe(loop: asyncio.AbstractEventLoop) -> None:
    assert isinstance(loop, asyncio.ProactorEventLoop)
    assert not loop.is_closed()
    assert not isinstance(loop._ssock, socket.socket)
    assert not isinstance(loop._csock, socket.socket)


@pytest.fixture
async def fixture_loop_async() -> asyncio.AbstractEventLoop:
    return asyncio.get_running_loop()


def test_fixture_only_runner_loop_uses_private_pipe(fixture_loop_async: asyncio.AbstractEventLoop) -> None:
    _assert_private_pipe(fixture_loop_async)


async def test_coroutine_runner_loop_uses_private_pipe_async(fixture_loop_async: asyncio.AbstractEventLoop) -> None:
    loop = asyncio.get_running_loop()
    assert loop is fixture_loop_async
    _assert_private_pipe(loop)


@pytest.mark.parametrize("open_loop", [_asyncio_run, _proactor_constructor, _test_client_request])
def test_proactor_loops_take_no_tcp_ports(
    open_loop: Callable[[], asyncio.AbstractEventLoop], port_calls: list[str]
) -> None:
    assert isinstance(open_loop(), asyncio.ProactorEventLoop)
    assert port_calls == []


def test_port_calls_records_native_tcp_wakeup_pair(port_calls: list[str]) -> None:
    # Selector loops keep their TCP pair, so they show that the recorder detects one.
    asyncio.SelectorEventLoop().close()
    assert port_calls == ["bind", "connect"]


def test_unread_wakeups_do_not_block_the_sender() -> None:
    ran = 0

    def count() -> None:
        nonlocal ran
        ran += 1

    loop = asyncio.new_event_loop()
    try:
        # The loop is not running, so nothing drains its wakeup channel. A blocked send trips the module timeout.
        for _ in range(_UNREAD_WAKEUPS):
            loop.call_soon_threadsafe(count)
        assert loop.run_until_complete(asyncio.to_thread(lambda: "awake")) == "awake"
        assert ran == _UNREAD_WAKEUPS
    finally:
        loop.close()


def test_wakeup_that_races_with_close_is_ignored() -> None:
    loop = asyncio.new_event_loop()
    try:
        loop._csock.close()
        loop.call_soon_threadsafe(lambda: None)
    finally:
        loop.close()


def test_failed_pipe_setup_raises_and_cleans_up() -> None:
    handles: list[int] = []
    closed: list[int] = []
    destructor_errors: list[str] = []
    create_pipe = windows_utils.pipe
    close_handle = _winapi.CloseHandle

    def record_pipe(*, overlapped: tuple[bool, bool]) -> tuple[int, int]:
        handles.extend(create_pipe(overlapped=overlapped))
        return handles[0], handles[1]

    def record_close(handle: int) -> None:
        close_handle(handle)
        closed.append(handle)

    def fail_setup(handle: int, flags: int) -> int:
        raise OSError("setup failed")

    # Collect other tests' garbage first, so the hook sees only this loop's destructor.
    gc.collect()
    with patch.object(sys, "unraisablehook", lambda args: destructor_errors.append(repr(args.exc_value))):
        with (
            patch.object(windows_utils, "pipe", record_pipe),
            patch.object(msvcrt, "open_osfhandle", fail_setup),
            patch.object(_winapi, "CloseHandle", record_close),
            # PipeHandle.close holds its own reference to CloseHandle.
            patch.dict(windows_utils.PipeHandle.close.__kwdefaults__, CloseHandle=record_close),
            pytest.raises(OSError, match="setup failed"),
        ):
            asyncio.new_event_loop()
        gc.collect()

    assert destructor_errors == []
    assert len(handles) == 2
    # Check the calls, not the handles: another thread may already have a new handle with the same number.
    assert set(handles) <= set(closed)


async def test_event_loop_keeps_thread_wakeup_and_cancellation_async() -> None:
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    await asyncio.wait_for(
        asyncio.to_thread(loop.call_soon_threadsafe, future.set_result, "awake"), timeout=TEST_WATCHDOG_SECONDS
    )
    assert await wait_for_completion_async(future=future) == "awake"

    started = asyncio.Event()

    async def wait_async() -> None:
        started.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(wait_async())
    try:
        await asyncio.wait_for(started.wait(), timeout=TEST_WATCHDOG_SECONDS)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await wait_for_completion_async(future=task)
    finally:
        if not task.done():
            task.cancel()
            await wait_for_completion_async(future=asyncio.gather(task, return_exceptions=True))


@asynccontextmanager
async def _child_process_async() -> AsyncGenerator[asyncio.subprocess.Process]:
    process = await asyncio.wait_for(
        asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import sys; print('ready', flush=True); sys.stdin.buffer.read(); print('done')",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        ),
        timeout=TEST_WATCHDOG_SECONDS,
    )
    try:
        yield process
    finally:
        if process.returncode is None:
            process.kill()
        await asyncio.wait_for(process.communicate(), timeout=TEST_WATCHDOG_SECONDS)


async def test_event_loop_keeps_subprocess_support_async() -> None:
    async with _child_process_async() as process:
        stdout, _ = await asyncio.wait_for(process.communicate(input=b"finish"), timeout=TEST_WATCHDOG_SECONDS)
    assert process.returncode == 0
    assert stdout.splitlines() == [b"ready", b"done"]


@pytest.mark.parametrize("cancelled", [False, True])
async def test_subprocess_is_reaped_on_timeout_or_cancellation_async(*, cancelled: bool) -> None:
    ready = asyncio.Event()
    processes: list[asyncio.subprocess.Process] = []

    async def run_async() -> None:
        async with _child_process_async() as process:
            processes.append(process)
            assert process.stdout is not None
            assert (await process.stdout.readline()).strip() == b"ready"
            ready.set()
            async with asyncio.timeout(None) as deadline:
                if not cancelled:
                    deadline.reschedule(asyncio.get_running_loop().time())
                await process.wait()

    task = asyncio.create_task(run_async())
    try:
        if cancelled:
            await asyncio.wait_for(ready.wait(), timeout=TEST_WATCHDOG_SECONDS)
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancelled else TimeoutError):
            await wait_for_completion_async(future=task)
        assert len(processes) == 1
        assert processes[0].returncode is not None
    finally:
        if not task.done():
            task.cancel()
            await wait_for_completion_async(future=asyncio.gather(task, return_exceptions=True))


async def test_event_loop_rejects_close_while_running_async() -> None:
    loop = asyncio.get_running_loop()
    with pytest.raises(RuntimeError, match="Cannot close a running event loop"):
        loop.close()
    assert not loop.is_closed()
