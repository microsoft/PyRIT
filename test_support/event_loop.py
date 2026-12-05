# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Release Windows event-loop wakeup ports without TCP TIME_WAIT accumulation."""

import socket
import struct
from asyncio import proactor_events, selector_events
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

_ABORTIVE_LINGER = struct.pack("HH", 1, 0)


def _with_abortive_wakeup_sockets(make_self_pipe: Callable[[Any], None]) -> Callable[[Any], None]:
    def make_abortive_self_pipe(loop: Any) -> None:
        make_self_pipe(loop)
        try:
            for wakeup_socket in (loop._ssock, loop._csock):
                wakeup_socket.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, _ABORTIVE_LINGER)
        except BaseException:
            loop.close()
            raise

    return make_abortive_self_pipe


@contextmanager
def abortive_wakeup_sockets() -> Generator[None, None, None]:
    """
    Make every event loop created in this context close its private wakeup socket pair abortively.

    Windows loops connect this pair over loopback TCP, so normal closure leaves one TIME_WAIT entry per loop.
    Linger is set when the pair is created, so loops that are never closed explicitly are covered too.
    Application sockets keep their normal close.
    """
    with ExitStack() as stack:
        for loop_base in (proactor_events.BaseProactorEventLoop, selector_events.BaseSelectorEventLoop):
            make_self_pipe = _with_abortive_wakeup_sockets(vars(loop_base)["_make_self_pipe"])
            stack.enter_context(patch.object(loop_base, "_make_self_pipe", make_self_pipe))
        yield
