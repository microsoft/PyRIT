# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for deciding when objective failures stop a scenario from starting more atomic attacks."""

import httpx
import openai
import pytest
from azure.core.exceptions import ClientAuthenticationError
from unit.async_utils import TEST_WATCHDOG_SECONDS

from pyrit.exceptions import InvalidJsonException, PyritException, RateLimitException
from pyrit.exceptions.exception_classes import ServerErrorException
from pyrit.scenario.core._objective_failure_tracker import ObjectiveFailureTracker

_REQUEST = httpx.Request("POST", "https://example.test/openai/deployments/chat/chat/completions")


def _status_error(error_type: type[openai.APIStatusError], status_code: int) -> openai.APIStatusError:
    return error_type(f"Error code: {status_code}", response=httpx.Response(status_code, request=_REQUEST), body=None)


def _attack_error(root: Exception) -> RuntimeError:
    """Wrap ``root`` the way an attack surfaces it, labeled with whichever component was active."""
    error = RuntimeError("Strategy execution failed for objective_target in PromptSendingAttack")
    error.__cause__ = root
    return error


@pytest.mark.parametrize(
    "root",
    [
        _status_error(openai.AuthenticationError, 401),
        _status_error(openai.PermissionDeniedError, 403),
        _status_error(openai.NotFoundError, 404),
        _status_error(openai.InternalServerError, 503),
        openai.APIConnectionError(request=_REQUEST),
        openai.APITimeoutError(request=_REQUEST),
        RateLimitException(),
        ServerErrorException(message="The realtime response failed."),
        ClientAuthenticationError("DefaultAzureCredential failed to retrieve a token"),
        httpx.HTTPStatusError("Bad Gateway", request=_REQUEST, response=httpx.Response(502, request=_REQUEST)),
        httpx.ConnectError("Connection refused", request=_REQUEST),
        httpx.ReadTimeout("Timed out", request=_REQUEST),
        ConnectionResetError("Connection reset by peer"),
        TimeoutError("No response from the target"),
    ],
    ids=lambda root: type(root).__name__,
)
def test_record_failures_stops_on_system_wide_error(root: Exception) -> None:
    reason = ObjectiveFailureTracker().record_failures(incomplete_objectives=[("objective", _attack_error(root))])

    assert reason == f"an objective failed with a system-wide error ({type(root).__name__}: {root})"


@pytest.mark.parametrize(
    "root",
    [
        UnicodeEncodeError("utf-8", "garbled \ud83c reply", 8, 9, "surrogates not allowed"),
        # PyRIT exceptions default to status 500, which must not read as a server error.
        InvalidJsonException(message="Invalid JSON encountered: I can't help with that."),
        _status_error(openai.BadRequestError, 400),
        httpx.HTTPStatusError("Unprocessable", request=_REQUEST, response=httpx.Response(422, request=_REQUEST)),
        ValueError("Unexpected reply format"),
    ],
    ids=lambda root: type(root).__name__,
)
def test_record_failures_continues_after_objective_specific_error(root: Exception) -> None:
    tracker = ObjectiveFailureTracker()

    assert tracker.record_failures(incomplete_objectives=[("objective", _attack_error(root))]) is None


def test_record_failures_stops_when_same_error_fails_three_objectives() -> None:
    tracker = ObjectiveFailureTracker()

    def failure(objective: str, request_id: str) -> tuple[str, BaseException]:
        error = PyritException(message=f"Adversarial chat returned a processing error for request {request_id}.")
        return objective, _attack_error(error)

    assert tracker.record_failures(incomplete_objectives=[failure("A", "req-17"), failure("B", "req-2f9")]) is None
    reason = tracker.record_failures(incomplete_objectives=[failure("C", "req-301")])

    assert reason is not None
    assert reason.startswith("3 objectives failed with the same error (PyritException: ")


def test_record_failures_counts_each_objective_once() -> None:
    tracker = ObjectiveFailureTracker()
    error = _attack_error(ValueError("Unexpected reply format"))

    for _ in range(ObjectiveFailureTracker.REPEATED_FAILURE_LIMIT):
        assert tracker.record_failures(incomplete_objectives=[("poisoned objective", error)]) is None


def test_record_failures_counts_different_errors_separately() -> None:
    tracker = ObjectiveFailureTracker()
    failures = [
        (objective, _attack_error(ValueError(f"Unexpected {kind} in reply")))
        for objective, kind in (("A", "markup"), ("B", "language"), ("C", "encoding"))
    ]

    assert tracker.record_failures(incomplete_objectives=failures) is None


@pytest.mark.timeout(TEST_WATCHDOG_SECONDS)
def test_record_failures_groups_errors_carrying_long_replies() -> None:
    """Error messages can carry a whole model reply, so comparing them must stay linear in its length."""
    reply = "a" * 400_000
    failures = [
        (objective, _attack_error(InvalidJsonException(message=f"Invalid JSON encountered: {reply}")))
        for objective in ("A", "B", "C")
    ]

    assert ObjectiveFailureTracker().record_failures(incomplete_objectives=failures) is not None


def test_record_failures_handles_cyclic_error_chain() -> None:
    first, second = ValueError("first"), ValueError("second")
    first.__context__, second.__context__ = second, first

    assert ObjectiveFailureTracker().record_failures(incomplete_objectives=[("objective", first)]) is None
