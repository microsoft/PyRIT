# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import threading
import time

import pytest

from pyrit.exceptions.analytics_exception import AnalyticsTimeoutException
from pyrit.memory.query_control import QueryControl


def test_from_timeout_sets_future_deadline_and_shares_cancel_event() -> None:
    shared_event = threading.Event()
    before = time.monotonic()
    control = QueryControl.from_timeout(timeout_seconds=5.0, cancel_event=shared_event)
    after = time.monotonic()

    assert before + 5.0 <= control.deadline <= after + 5.0
    assert control.cancel_event is shared_event
    assert control.cancelled is False
    assert control.expired is False
    assert control.remaining > 0.0
    control.check()


def test_from_timeout_zero_is_immediately_expired() -> None:
    control = QueryControl.from_timeout(timeout_seconds=0)
    assert control.remaining == 0.0
    assert control.cancelled is False
    assert control.expired is True
    with pytest.raises(AnalyticsTimeoutException):
        control.check()


@pytest.mark.parametrize("bad_timeout", [-0.1, -1, True, False, float("nan"), float("inf"), float("-inf")])
def test_from_timeout_rejects_invalid_values(bad_timeout: float) -> None:
    with pytest.raises(ValueError, match="timeout_seconds must be a finite non-negative number"):
        QueryControl.from_timeout(timeout_seconds=bad_timeout)


def test_cancel_sets_cancelled_and_expired_and_raises_on_check() -> None:
    control = QueryControl.from_timeout(timeout_seconds=60.0)
    assert control.cancelled is False
    assert control.expired is False

    control.cancel()
    assert control.cancelled is True
    assert control.expired is True
    with pytest.raises(AnalyticsTimeoutException):
        control.check()
