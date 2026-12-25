# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Share a monotonic budget between an analytics worker and its database operation.

The requesting task may signal cancellation from another thread. The worker
observes that signal at safe checkpoints or through SQLite's progress callback;
this object does not terminate a thread or release a connection on its behalf.
"""

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Self

from pyrit.exceptions.analytics_exception import AnalyticsTimeoutException


@dataclass
class QueryControl:
    """
    A request-local absolute deadline and thread-safe cancellation signal.

    Attributes:
        deadline (float): Absolute ``time.monotonic()`` time, not a wall-clock
            timestamp or a per-statement timeout. All phases share this budget.
        cancel_event (threading.Event): Independent signal for this operation.
            Cancellation and deadline expiry deliberately use the same exception.
    """

    deadline: float
    cancel_event: threading.Event = field(default_factory=threading.Event)

    @classmethod
    def from_timeout(
        cls,
        *,
        timeout_seconds: float,
        cancel_event: threading.Event | None = None,
    ) -> Self:
        """
        Create a QueryControl whose deadline is ``timeout_seconds`` from now.

        Args:
            timeout_seconds (float): Non-negative finite timeout budget in seconds.
            cancel_event (threading.Event | None): Optional shared cancellation event.

        Returns:
            Self: A QueryControl with ``deadline`` set to ``time.monotonic() + timeout_seconds``.

        Raises:
            ValueError: If ``timeout_seconds`` is a bool, not finite, or negative.
        """
        if isinstance(timeout_seconds, bool) or not math.isfinite(timeout_seconds) or timeout_seconds < 0:
            raise ValueError(f"timeout_seconds must be a finite non-negative number, got {timeout_seconds!r}.")
        return cls(
            deadline=time.monotonic() + timeout_seconds,
            cancel_event=cancel_event if cancel_event is not None else threading.Event(),
        )

    @property
    def cancelled(self) -> bool:
        """Whether explicit cancellation has been signaled."""
        return self.cancel_event.is_set()

    @property
    def remaining(self) -> float:
        """The nonnegative deadline budget in seconds, independent of the cancellation flag."""
        return max(0.0, self.deadline - time.monotonic())

    @property
    def expired(self) -> bool:
        """Whether cancellation or the execution deadline has been reached."""
        return self.cancel_event.is_set() or self.remaining <= 0

    def cancel(self) -> None:
        """Signal cancellation without interrupting another query or returning this worker's resources early."""
        self.cancel_event.set()

    def check(self) -> None:
        """
        Stop an expired operation before it acquires or uses database resources.

        Call after CPU-only work as well, so an over-budget result is not reported
        as successful merely because its last database statement finished in time.

        Raises:
            AnalyticsTimeoutException: If the operation was cancelled or expired.
        """
        if self.expired:
            raise AnalyticsTimeoutException
