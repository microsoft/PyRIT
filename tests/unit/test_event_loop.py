# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Regression coverage for Windows event-loop socket exhaustion."""

import asyncio
import socket
import struct
import subprocess
import sys
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from unittest.mock import patch

import anyio.from_thread
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from unit.async_utils import TEST_WATCHDOG_SECONDS, wait_for_completion_async

pytestmark = [
    pytest.mark.skipif(sys.platform != "win32", reason="Windows uses TCP for the loop's private socket pair"),
    pytest.mark.timeout(TEST_WATCHDOG_SECONDS, method="thread"),
]

_ABORTIVE_LINGER = struct.pack("HH", 1, 0)
_LOOPS_PER_SOURCE = 64

Endpoints = set[tuple[str, str]]


def _wakeup_endpoints(loop: asyncio.AbstractEventLoop) -> Endpoints:
    endpoints: Endpoints = set()
    for wakeup_socket in (loop._ssock, loop._csock):
        local_host, local_port = wakeup_socket.getsockname()
        peer_host, peer_port = wakeup_socket.getpeername()
        endpoints.add((f"{local_host}:{local_port}", f"{peer_host}:{peer_port}"))
    return endpoints


def _assert_wakeup_linger(loop: asyncio.AbstractEventLoop) -> None:
    for wakeup_socket in (loop._ssock, loop._csock):
        assert wakeup_socket.getsockopt(socket.SOL_SOCKET, socket.SO_LINGER, 4) == _ABORTIVE_LINGER


async def _running_loop_endpoints_async() -> Endpoints:
    return _wakeup_endpoints(asyncio.get_running_loop())


def _closed_loop_source(factory: Callable[[], asyncio.AbstractEventLoop]) -> Callable[[], Endpoints]:
    def run() -> Endpoints:
        loop = factory()
        try:
            return _wakeup_endpoints(loop)
        finally:
            loop.close()

    return run


def _asyncio_run() -> Endpoints:
    return asyncio.run(_running_loop_endpoints_async())


def _anyio_blocking_portal() -> Endpoints:
    with anyio.from_thread.start_blocking_portal() as portal:
        return portal.call(_running_loop_endpoints_async)


def _test_client_request() -> Endpoints:
    async def endpoints_async(request: Request) -> JSONResponse:
        return JSONResponse(sorted(await _running_loop_endpoints_async()))

    # Without a context manager, each request runs in its own portal loop.
    response = TestClient(Starlette(routes=[Route("/", endpoints_async)])).get("/")
    return {(local, peer) for local, peer in response.json()}


@pytest.fixture
async def fixture_loop_async() -> asyncio.AbstractEventLoop:
    return asyncio.get_running_loop()


def test_fixture_only_runner_loop_uses_abortive_wakeup_close(fixture_loop_async: asyncio.AbstractEventLoop) -> None:
    assert isinstance(fixture_loop_async, asyncio.ProactorEventLoop)
    assert not fixture_loop_async.is_closed()
    _assert_wakeup_linger(fixture_loop_async)


async def test_coroutine_runner_loop_uses_abortive_wakeup_close_async(
    fixture_loop_async: asyncio.AbstractEventLoop,
) -> None:
    loop = asyncio.get_running_loop()
    assert isinstance(loop, asyncio.ProactorEventLoop)
    assert loop is fixture_loop_async
    _assert_wakeup_linger(loop)


@pytest.mark.parametrize(
    "open_loop",
    [
        pytest.param(_asyncio_run, id="asyncio_run"),
        pytest.param(_closed_loop_source(asyncio.new_event_loop), id="new_event_loop"),
        pytest.param(_closed_loop_source(lambda: asyncio.ProactorEventLoop()), id="proactor_constructor"),
        pytest.param(_closed_loop_source(asyncio.SelectorEventLoop), id="selector_constructor"),
        pytest.param(_anyio_blocking_portal, id="anyio_blocking_portal"),
        pytest.param(_test_client_request, id="test_client_request"),
    ],
)
def test_event_loops_release_wakeup_ports_without_time_wait(open_loop: Callable[[], Endpoints]) -> None:
    endpoints: Endpoints = set()
    for _ in range(_LOOPS_PER_SOURCE):
        endpoints |= open_loop()
    assert len(endpoints) == 2 * _LOOPS_PER_SOURCE

    connections = subprocess.run(
        ["netstat", "-an", "-p", "tcp"], check=True, capture_output=True, text=True, timeout=30
    ).stdout.splitlines()
    remaining = []
    for line in connections:
        fields = line.split()
        if fields and fields[0] == "TCP" and (fields[1], fields[2]) in endpoints:
            remaining.append(fields)
    assert remaining == [], f"{len(remaining)} wakeup connections remain from {_LOOPS_PER_SOURCE} loops"


def test_application_socket_close_is_unchanged() -> None:
    with socket.socket() as application_socket:
        original_linger = application_socket.getsockopt(socket.SOL_SOCKET, socket.SO_LINGER, 4)
        loop = asyncio.new_event_loop()
        wakeup_sockets = (loop._ssock, loop._csock)
        loop.close()
        assert application_socket.getsockopt(socket.SOL_SOCKET, socket.SO_LINGER, 4) == original_linger
    assert original_linger != _ABORTIVE_LINGER
    assert all(wakeup_socket.fileno() == -1 for wakeup_socket in wakeup_sockets)


def test_loop_creation_fails_and_releases_wakeup_sockets_when_linger_configuration_fails() -> None:
    created: list[socket.socket] = []
    socketpair = socket.socketpair

    def record_socketpair() -> tuple[socket.socket, socket.socket]:
        pair = socketpair()
        created.extend(pair)
        return pair

    with (
        patch.object(socket, "socketpair", side_effect=record_socketpair),
        patch.object(socket.socket, "setsockopt", side_effect=OSError("linger failed")),
        pytest.raises(OSError, match="linger failed"),
    ):
        asyncio.new_event_loop()
    assert len(created) == 2
    assert all(wakeup_socket.fileno() == -1 for wakeup_socket in created)


def test_only_wakeup_sockets_use_windows_linger_layout() -> None:
    calls: list[tuple[object, ...]] = []
    setsockopt = socket.socket.setsockopt

    def record_setsockopt(self: socket.socket, *args: object) -> None:
        calls.append((self, *args))
        setsockopt(self, *args)

    with patch.object(socket.socket, "setsockopt", record_setsockopt):
        loop = asyncio.new_event_loop()
    try:
        assert calls == [
            (wakeup_socket, socket.SOL_SOCKET, socket.SO_LINGER, _ABORTIVE_LINGER)
            for wakeup_socket in (loop._ssock, loop._csock)
        ]
    finally:
        loop.close()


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
