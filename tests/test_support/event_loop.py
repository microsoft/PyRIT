# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Give Windows Proactor event loops a wakeup channel that takes no TCP ports.

asyncio connects each loop's private wakeup pair over loopback TCP, so creating a loop fails when Windows
cannot bind or connect a socket. A named pipe does the same job without a port.

This replaces ``BaseProactorEventLoop._make_self_pipe``, which has the same body in CPython 3.11 to 3.15. The
replacement sets ``_ssock`` and ``_csock`` and increments ``_internal_fds``, as asyncio does. asyncio then reads
``_ssock`` through ``IocpProactor.recv``, which uses ``ReadFile`` for anything that is not a socket. The pipe comes
from ``asyncio.windows_utils`` and ``_winapi``, which are private too. If the pipe cannot be created, the replacement
closes ``_proactor`` and calls ``BaseEventLoop.close``.

Before supporting Python 3.16, compare these members with 3.15 again. Delete this module once every supported
Python creates Proactor wakeup channels without TCP.
"""

import _winapi
import io
import msvcrt
import os
import sys
from asyncio import base_events, proactor_events, windows_utils
from collections.abc import Generator
from contextlib import contextmanager
from functools import partial
from typing import Any
from unittest.mock import patch

assert sys.platform == "win32"

_PIPE_NOWAIT = 1


class _WakeupWriter(io.FileIO):
    """
    The write end of a wakeup pipe, with the ``send`` method that asyncio calls.

    Its ``fileno`` is a C runtime descriptor, which ``signal.set_wakeup_fd`` needs for Ctrl+C.
    """

    def send(self, data: bytes) -> None:
        try:
            self.write(data)
        except ValueError as error:
            # A thread can wake the loop while it closes, and asyncio ignores only OSError from that wakeup.
            raise OSError("The wakeup pipe is closed.") from error


def _open_wakeup_pipe() -> tuple[windows_utils.PipeHandle, _WakeupWriter]:
    read_handle, write_handle = windows_utils.pipe(overlapped=(True, False))
    reader = windows_utils.PipeHandle(read_handle)
    close_writer = partial(_winapi.CloseHandle, write_handle)
    try:
        # A full pipe already guarantees a wakeup, so another write must fail instead of blocking its thread.
        _winapi.SetNamedPipeHandleState(write_handle, _PIPE_NOWAIT, None, None)
        descriptor = msvcrt.open_osfhandle(write_handle, os.O_WRONLY)
        # The descriptor now owns the handle.
        close_writer = partial(os.close, descriptor)
        return reader, _WakeupWriter(descriptor, "wb")
    except BaseException:
        close_writer()
        reader.close()
        raise


def _make_self_pipe(loop: Any) -> None:
    try:
        loop._ssock, loop._csock = _open_wakeup_pipe()
    except BaseException:
        # The loop's own close() needs the missing pipe, so its destructor would fail. Close the other parts here.
        loop._proactor.close()
        base_events.BaseEventLoop.close(loop)
        raise
    loop._internal_fds += 1


@contextmanager
def private_wakeup_pipes() -> Generator[None, None, None]:
    """
    Make every Proactor event loop created in this context use its own named pipe for wakeups.

    There is no fallback to TCP: a loop whose pipe cannot be created fails with the original error.
    Selector event loops and application sockets are unchanged.
    """
    with patch.object(proactor_events.BaseProactorEventLoop, "_make_self_pipe", _make_self_pipe):
        yield
