# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import logging
import os
from contextlib import nullcontext, suppress
from datetime import UTC, datetime, timedelta, timezone
from typing import assert_type
from unittest.mock import MagicMock, patch

import httpx
import pytest
from openai import RateLimitError
from tenacity import Future, RetryCallState, RetryError, Retrying

from pyrit.exceptions import (
    CONTENT_FILTER_MARKERS,
    AdversarialChatRefusedException,
    BadRequestException,
    EmptyResponseException,
    InvalidJsonException,
    KeyVaultInitializationException,
    MissingPromptPlaceholderException,
    PyritException,
    RateLimitException,
    TargetUnhealthyError,
    extract_retry_after,
    handle_bad_request_exception,
    parse_retry_after,
    pyrit_custom_result_retry,
    pyrit_json_retry,
    pyrit_target_retry,
)
from pyrit.exceptions.exception_classes import _DynamicWaitRandomExponential, retry_attempt_limit
from pyrit.models import MessagePiece, TargetHealth, TargetHealthStatus


def test_dynamic_wait_reads_updated_bounds_on_each_call() -> None:
    minimum, maximum = 2, 10
    wait = _DynamicWaitRandomExponential(min_seconds_getter=lambda: minimum, max_seconds_getter=lambda: maximum)
    state = RetryCallState(retry_object=Retrying(), fn=None, args=(), kwargs={})

    # On the first attempt the exponential delay is one second, below the minimum.
    assert wait(state) == 2
    minimum, maximum = 0, 0
    assert wait(state) == 0


def test_custom_result_retry_preserves_signature_and_result() -> None:
    @pyrit_custom_result_retry(retry_function=lambda result: result == 0)
    def calculate(*, value: int) -> int:
        return value

    result = calculate(value=42)
    assert_type(result, int)
    assert result == 42


async def test_custom_result_retry_preserves_async_signature_and_result_async() -> None:
    @pyrit_custom_result_retry(retry_function=lambda result: result == 0)
    async def calculate_async(*, value: int) -> int:
        return value

    result = await calculate_async(value=42)
    assert_type(result, int)
    assert result == 42


def test_pyrit_exception_initialization():
    ex = PyritException(status_code=500, message="Internal Server Error")
    assert ex.status_code == 500
    assert ex.message == "Internal Server Error"
    assert str(ex) == "Status Code: 500, Message: Internal Server Error"


def test_pyrit_exception_process_exception(caplog):
    ex = PyritException(status_code=500, message="Internal Server Error")
    with caplog.at_level(logging.ERROR):
        result = ex.process_exception()
    assert json.loads(result) == {"status_code": 500, "message": "Internal Server Error"}
    assert "PyritException encountered: Status Code: 500, Message: Internal Server Error" in caplog.text


def test_bad_request_exception_initialization():
    ex = BadRequestException()
    assert ex.status_code == 400
    assert ex.message == "Bad Request"
    assert str(ex) == "Status Code: 400, Message: Bad Request"


def test_rate_limit_exception_initialization():
    ex = RateLimitException()
    assert ex.status_code == 429
    assert ex.message == "Rate Limit Exception"
    assert str(ex) == "Status Code: 429, Message: Rate Limit Exception"


def test_empty_response_exception_initialization():
    ex = EmptyResponseException()
    assert ex.status_code == 204
    assert ex.message == "No Content"
    assert str(ex) == "Status Code: 204, Message: No Content"


def test_key_vault_initialization_exception_is_value_error_compatible():
    ex = KeyVaultInitializationException(status_code=403, message="Key Vault access denied")

    assert isinstance(ex, ValueError)
    assert ex.status_code == 403
    assert ex.message == "Key Vault access denied"


def test_invalid_json_exception_initialization():
    ex = InvalidJsonException()
    assert ex.status_code == 500
    assert ex.message == "Invalid JSON Response"
    assert str(ex) == "Status Code: 500, Message: Invalid JSON Response"


def test_bad_request_exception_process_exception(caplog):
    ex = BadRequestException()
    with caplog.at_level(logging.ERROR):
        result = ex.process_exception()
    assert json.loads(result) == {"status_code": 400, "message": "Bad Request"}
    assert "BadRequestException encountered: Status Code: 400, Message: Bad Request" in caplog.text


def test_rate_limit_exception_process_exception(caplog):
    ex = RateLimitException()
    with caplog.at_level(logging.ERROR):
        result = ex.process_exception()
    assert json.loads(result) == {"status_code": 429, "message": "Rate Limit Exception"}
    assert "RateLimitException encountered: Status Code: 429, Message: Rate Limit Exception" in caplog.text


def test_empty_response_exception_process_exception(caplog):
    ex = EmptyResponseException()
    with caplog.at_level(logging.ERROR):
        result = ex.process_exception()
    assert json.loads(result) == {"status_code": 204, "message": "No Content"}
    assert "EmptyResponseException encountered: Status Code: 204, Message: No Content" in caplog.text


def test_empty_prompt_placeholder_exception(caplog):
    ex = MissingPromptPlaceholderException()
    with caplog.at_level(logging.ERROR):
        result = ex.process_exception()
    assert json.loads(result) == {"status_code": 500, "message": "No prompt placeholder"}
    assert (
        "MissingPromptPlaceholderException encountered: Status Code: 500, Message: No prompt placeholder" in caplog.text
    )


def test_remove_markdown_json_exception(caplog):
    ex = InvalidJsonException()
    with caplog.at_level(logging.ERROR):
        result = ex.process_exception()
    assert json.loads(result) == {"status_code": 500, "message": "Invalid JSON Response"}
    assert "InvalidJsonException encountered: Status Code: 500, Message: Invalid JSON Response" in caplog.text


def _make_request_piece() -> MessagePiece:
    return MessagePiece(role="user", conversation_id="test-convo", original_value="hello")


def test_content_filter_markers_exported_from_pyrit_exceptions():
    """The marker set must be importable from ``pyrit.exceptions`` as the single source of truth."""
    assert "content_filter" in CONTENT_FILTER_MARKERS
    assert "cyber_policy" in CONTENT_FILTER_MARKERS
    assert "moderation_blocked" in CONTENT_FILTER_MARKERS
    assert "policy_violation" in CONTENT_FILTER_MARKERS
    assert "content_safety_violation" in CONTENT_FILTER_MARKERS
    assert "bio_policy" in CONTENT_FILTER_MARKERS


@pytest.mark.parametrize(
    "marker_response_text",
    [
        "content_filter",
        '{"error": {"code": "cyber_policy"}}',
        '{"error": {"code": "moderation_blocked"}}',
        '{"error": {"code": "content_policy_violation"}}',
        '{"error": {"code": "content_safety_violation"}}',
        '{"error": {"code": "bio_policy", "message": "This content was flagged for possible biological risk."}}',
        '{"error": {"code": "cyber_policy", "message": "This request was flagged for possible cybersecurity risk."}}',
    ],
)
def test_handle_bad_request_exception_returns_blocked_for_any_marker(marker_response_text: str) -> None:
    """The substring fallback must trigger for every marker in ``CONTENT_FILTER_MARKERS``."""
    try:
        raise RuntimeError("simulated upstream error")
    except RuntimeError:
        response = handle_bad_request_exception(
            response_text=marker_response_text,
            request=_make_request_piece(),
        )

    assert response.message_pieces[0].response_error == "blocked"
    assert json.loads(response.message_pieces[0].converted_value) == {
        "status_code": 400,
        "message": marker_response_text,
    }


def test_handle_bad_request_exception_reraises_when_no_marker_and_not_content_filter():
    """If neither ``is_content_filter`` nor any marker matches, the original exception must propagate."""
    with pytest.raises(RuntimeError, match="simulated upstream error"):
        try:
            raise RuntimeError("simulated upstream error")
        except RuntimeError:
            handle_bad_request_exception(
                response_text='{"error": {"code": "schema_validation_failed"}}',
                request=_make_request_piece(),
            )


def test_handle_bad_request_exception_returns_blocked_when_is_content_filter_true():
    """An explicit ``is_content_filter`` signal must trigger the blocked path regardless of response_text."""
    try:
        raise RuntimeError("simulated upstream error")
    except RuntimeError:
        response = handle_bad_request_exception(
            response_text="some unrelated text without any marker",
            request=_make_request_piece(),
            is_content_filter=True,
        )

    assert response.message_pieces[0].response_error == "blocked"


class TestRetryDecoratorsRespectRuntimeEnvVars:
    """
    Tests that retry decorators read environment variables at runtime, not at decoration time.

    This is critical because users set RETRY_MAX_NUM_ATTEMPTS in their .env file, which is
    loaded by initialize_pyrit_async() AFTER pyrit modules are imported. If decorators
    captured the env var value at import time, the .env settings would be ignored.
    """

    def test_pyrit_target_retry_respects_runtime_env_var(self):
        """Test that pyrit_target_retry reads RETRY_MAX_NUM_ATTEMPTS at runtime."""
        import os

        from pyrit.exceptions import EmptyResponseException, pyrit_target_retry

        call_count = 0

        @pyrit_target_retry
        def failing_function():
            nonlocal call_count
            call_count += 1
            raise EmptyResponseException

        # Change the env var AFTER the decorator has been applied
        original_value = os.environ.get("RETRY_MAX_NUM_ATTEMPTS")
        os.environ["RETRY_MAX_NUM_ATTEMPTS"] = "3"

        with suppress(EmptyResponseException):
            failing_function()

        # Restore original value
        if original_value is not None:
            os.environ["RETRY_MAX_NUM_ATTEMPTS"] = original_value

        # Should have retried 3 times (the runtime value), not the value at decoration time
        assert call_count == 3, (
            f"Expected 3 attempts based on runtime RETRY_MAX_NUM_ATTEMPTS, but got {call_count}. "
            "This suggests the decorator is reading the env var at decoration time, not runtime."
        )

    def test_pyrit_json_retry_respects_runtime_env_var(self):
        """Test that pyrit_json_retry reads RETRY_MAX_NUM_ATTEMPTS at runtime."""
        import os

        from pyrit.exceptions import InvalidJsonException, pyrit_json_retry

        call_count = 0

        @pyrit_json_retry
        def failing_function():
            nonlocal call_count
            call_count += 1
            raise InvalidJsonException

        # Change the env var AFTER the decorator has been applied
        original_value = os.environ.get("RETRY_MAX_NUM_ATTEMPTS")
        os.environ["RETRY_MAX_NUM_ATTEMPTS"] = "4"

        with suppress(InvalidJsonException):
            failing_function()

        # Restore original value
        if original_value is not None:
            os.environ["RETRY_MAX_NUM_ATTEMPTS"] = original_value

        # Should have retried 4 times (the runtime value)
        assert call_count == 4, (
            f"Expected 4 attempts based on runtime RETRY_MAX_NUM_ATTEMPTS, but got {call_count}. "
            "This suggests the decorator is reading the env var at decoration time, not runtime."
        )

    def test_pyrit_placeholder_retry_respects_runtime_env_var(self):
        """Test that pyrit_placeholder_retry reads RETRY_MAX_NUM_ATTEMPTS at runtime."""
        import os

        from pyrit.exceptions import (
            MissingPromptPlaceholderException,
            pyrit_placeholder_retry,
        )

        call_count = 0

        @pyrit_placeholder_retry
        def failing_function():
            nonlocal call_count
            call_count += 1
            raise MissingPromptPlaceholderException

        # Change the env var AFTER the decorator has been applied
        original_value = os.environ.get("RETRY_MAX_NUM_ATTEMPTS")
        os.environ["RETRY_MAX_NUM_ATTEMPTS"] = "3"

        with suppress(MissingPromptPlaceholderException):
            failing_function()

        # Restore original value
        if original_value is not None:
            os.environ["RETRY_MAX_NUM_ATTEMPTS"] = original_value

        # Should have retried 3 times (the runtime value)
        assert call_count == 3, (
            f"Expected 3 attempts based on runtime RETRY_MAX_NUM_ATTEMPTS, but got {call_count}. "
            "This suggests the decorator is reading the env var at decoration time, not runtime."
        )

    def test_pyrit_custom_result_retry_respects_runtime_env_var(self):
        """Test that pyrit_custom_result_retry reads CUSTOM_RESULT_RETRY_MAX_NUM_ATTEMPTS at runtime."""

        call_count = 0

        def should_retry(result):
            return result == "retry"

        @pyrit_custom_result_retry(retry_function=should_retry)
        def failing_function():
            nonlocal call_count
            call_count += 1
            return "retry"

        # Change the env var AFTER the decorator has been applied
        original_value = os.environ.get("CUSTOM_RESULT_RETRY_MAX_NUM_ATTEMPTS")
        os.environ["CUSTOM_RESULT_RETRY_MAX_NUM_ATTEMPTS"] = "3"

        with suppress(RetryError):
            failing_function()

        # Restore original value
        if original_value is not None:
            os.environ["CUSTOM_RESULT_RETRY_MAX_NUM_ATTEMPTS"] = original_value

        # Should have retried 3 times (the runtime value)
        assert call_count == 3, (
            f"Expected 3 attempts based on runtime CUSTOM_RESULT_RETRY_MAX_NUM_ATTEMPTS, but got {call_count}. "
            "This suggests the decorator is reading the env var at decoration time, not runtime."
        )

    def test_pyrit_json_retry_does_not_retry_a_refusal(self) -> None:
        # A refusal is the model's decision, not a transient fault, so JSON retry leaves it alone.
        call_count = 0

        @pyrit_json_retry
        def refusing_function() -> None:
            nonlocal call_count
            call_count += 1
            raise AdversarialChatRefusedException(message="I will not answer that.")

        with (
            patch.dict("os.environ", {"RETRY_MAX_NUM_ATTEMPTS": "10"}),
            pytest.raises(AdversarialChatRefusedException),
        ):
            refusing_function()

        assert call_count == 1


@pytest.mark.parametrize(("limit", "expected_attempts"), [(None, 3), (1, 1)], ids=["configured", "limited"])
def test_retry_attempt_limit_caps_target_retries(limit: int | None, expected_attempts: int) -> None:
    attempts = 0

    @pyrit_target_retry
    def send() -> None:
        nonlocal attempts
        attempts += 1
        raise RateLimitException

    retry_settings = {"RETRY_MAX_NUM_ATTEMPTS": "3", "RETRY_WAIT_MIN_SECONDS": "0", "RETRY_WAIT_MAX_SECONDS": "0"}
    with (
        patch.dict(os.environ, retry_settings),
        retry_attempt_limit(limit) if limit is not None else nullcontext(),
        pytest.raises(RateLimitException),
    ):
        send()

    assert attempts == expected_attempts


def test_retry_attempt_limit_rejects_fewer_than_one_attempt() -> None:
    with pytest.raises(ValueError, match="max_attempts must be at least 1"), retry_attempt_limit(0):
        pass


def test_target_unhealthy_error_names_each_target_and_reason() -> None:
    rejected = TargetHealth(status=TargetHealthStatus.UNHEALTHY, reason="The provider rejected it (HTTP 401).")
    missing = TargetHealth(status=TargetHealthStatus.UNHEALTHY, reason="There is no such model (HTTP 404).")

    error = TargetUnhealthyError(unhealthy_targets=[("ChatTarget (model 'a')", rejected), ("Judge", missing)])

    assert "Target ChatTarget (model 'a') is unhealthy: The provider rejected it (HTTP 401)." in str(error)
    assert "Target Judge is unhealthy: There is no such model (HTTP 404)." in str(error)
    assert error.unhealthy_targets == [("ChatTarget (model 'a')", rejected), ("Judge", missing)]


def test_target_unhealthy_error_is_a_pyrit_exception_with_a_status_code() -> None:
    health = TargetHealth(status=TargetHealthStatus.UNHEALTHY, reason="The endpoint couldn't be reached.")

    error = TargetUnhealthyError(unhealthy_targets=[("ChatTarget", health)])

    assert isinstance(error, PyritException)
    assert isinstance(error, RuntimeError)
    assert error.status_code == 503
    assert error.message.startswith("Target ChatTarget is unhealthy: The endpoint couldn't be reached.")


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("10", 10.0),
        (" 10 ", 10.0),
        ("\t2.5\t", 2.5),
        ("0", 0.0),
        ("0.0", 0.0),
        (5, 5.0),
        (0, 0.0),
        (-0.0, 0.0),
        (1.25, 1.25),
    ],
)
def test_parse_retry_after_accepts_valid_delta_seconds(raw_value: object, expected: float) -> None:
    result = parse_retry_after(retry_after=raw_value)
    assert result == expected
    assert isinstance(result, float)


@pytest.mark.parametrize(
    "raw_value",
    [
        None,
        True,
        False,
        -1,
        -0.5,
        "-5",
        "+5",
        float("nan"),
        float("inf"),
        float("-inf"),
        "NaN",
        "inf",
        "-inf",
        "1e2",
        "1_000",
        "",
        "   ",
        "\u0661\u0660",
        "\r\n10\r\n",
        "\x1f10\x85",
        "10\n",
        "\u00a010\u00a0",
        "Wed, \u0660\u0661 Jan 2027 12:00:20 GMT",
        "01 Jan 2027 12:00:20",
        "Wed, 01 Jan 2027 12:00:20 PST",
        "Wed, 01 Jan 2027 12:00:20 +0000",
        "Wed, 01 Jan 2027 12:00:20 GMT trailing",
        "Wed, 32 Jan 2027 12:00:20 GMT",
        "Wed, 01 Jan 0000 12:00:20 GMT",
        "Wed, 01 Jan 0050 12:00:20 GMT",
        "not-a-date",
        "9" * 400,
        10**400,
        object(),
    ],
)
def test_parse_retry_after_rejects_invalid_values(raw_value: object) -> None:
    assert parse_retry_after(retry_after=raw_value) is None


@pytest.mark.parametrize(
    ("retry_after", "response_date", "expected"),
    [
        (
            "Wed, 01 Jan 2027 12:00:20 GMT",
            "Wed, 01 Jan 2027 12:00:00 GMT",
            20.0,
        ),
        (
            "Friday, 01-Jan-27 12:00:20 GMT",
            "Friday, 01-Jan-27 12:00:00 GMT",
            20.0,
        ),
        (
            "Fri Jan  1 12:00:20 2027",
            "Fri Jan  1 12:00:00 2027",
            20.0,
        ),
        (
            "Wed, 01 Jan 2027 11:59:50 GMT",
            "Wed, 01 Jan 2027 12:00:00 GMT",
            0.0,
        ),
        (
            "Wed, 01 Jan 2027 12:00:20 GMT",
            datetime(2027, 1, 1, 12, 0, 0, tzinfo=UTC),
            20.0,
        ),
        (
            "Wed, 01 Jan 2027 12:00:20 GMT",
            datetime(2027, 1, 1, 12, 0, 0),  # noqa: DTZ001
            20.0,
        ),
    ],
    ids=["imf-fixdate", "rfc-850", "asctime-naive-utc", "past-clamped-zero", "utc-datetime-ref", "naive-datetime-ref"],
)
def test_parse_retry_after_http_dates_anchored_to_response_date(
    retry_after: str, response_date: object, expected: float
) -> None:
    assert parse_retry_after(retry_after=retry_after, response_date=response_date) == expected


def test_parse_retry_after_http_date_falls_back_to_utc_now_when_response_date_invalid() -> None:
    future = datetime.now(UTC) + timedelta(seconds=60)
    http_date = future.strftime("%a, %d %b %Y %H:%M:%S GMT")

    parsed = parse_retry_after(retry_after=http_date, response_date="Wed, 01 Jan 2027 12:00:00 PST")
    assert parse_retry_after(retry_after=http_date) is not None

    overflow_ref = datetime(1, 1, 1, 0, 0, tzinfo=timezone(timedelta(hours=5)))
    parsed_overflow = parse_retry_after(retry_after=http_date, response_date=overflow_ref)

    assert parsed is not None
    assert 30.0 <= parsed <= 90.0
    assert parsed_overflow is not None
    assert 30.0 <= parsed_overflow <= 90.0


def test_rate_limit_exception_preserves_retry_after_without_changing_serialization(caplog) -> None:
    default_ex = RateLimitException()
    assert default_ex.retry_after is None

    ex = RateLimitException(retry_after=12.5)
    assert ex.retry_after == 12.5
    assert str(ex) == str(default_ex)
    with caplog.at_level(logging.ERROR):
        serialized = ex.process_exception()
    assert json.loads(serialized) == {"status_code": 429, "message": "Rate Limit Exception"}

    zero_ex = RateLimitException(retry_after=0.0)
    assert zero_ex.retry_after == 0.0

    invalid_ex = RateLimitException(retry_after=-5.0)
    assert invalid_ex.retry_after is None

    overflow_ex = RateLimitException(retry_after=10**400)
    assert overflow_ex.retry_after is None


def test_extract_retry_after_handles_attributes_headers_chains_and_cycles() -> None:
    assert extract_retry_after(error=RateLimitException(retry_after=7.5)) == 7.5

    class _ResponseError(Exception):
        def __init__(self, headers: object) -> None:
            super().__init__("rate limited")
            self.response = type("_Resp", (), {"headers": headers})()

    # Case-insensitive plain dict headers with OWS and Date-anchored HTTP-date
    assert extract_retry_after(error=_ResponseError({"RETRY-AFTER": " 12 "})) == 12.0
    assert (
        extract_retry_after(
            error=_ResponseError(
                {
                    "DATE": "Wed, 01 Jan 2027 12:00:00 GMT",
                    "Retry-after": "Wed, 01 Jan 2027 12:00:20 GMT",
                }
            )
        )
        == 20.0
    )

    # Explicit 0.0 on outer RateLimitException takes precedence over wrapped cause
    outer_zero = RateLimitException(retry_after=0.0)
    outer_zero.__cause__ = _ResponseError({"Retry-After": "9"})
    assert extract_retry_after(error=outer_zero) == 0.0

    # Outer RateLimitException(retry_after=None) falls through to wrapped cause
    outer_none = RateLimitException()
    outer_none.__cause__ = _ResponseError({"Retry-After": "9"})
    assert extract_retry_after(error=outer_none) == 9.0

    # Cycle-safe on self-cycle and mutual 2-cycle
    self_cycle = RuntimeError("self")
    self_cycle.__cause__ = self_cycle
    assert extract_retry_after(error=self_cycle) is None

    err_a = RuntimeError("a")
    err_b = RuntimeError("b")
    err_a.__cause__ = err_b
    err_b.__cause__ = err_a
    assert extract_retry_after(error=err_a) is None

    class _GetOnlyHeaders:
        def __init__(self, data: dict[str, str]) -> None:
            self._data = data

        def get(self, key: str) -> str | None:
            return self._data.get(key)

    assert extract_retry_after(error=_ResponseError(_GetOnlyHeaders({"retry-after": "6"}))) == 6.0
    assert extract_retry_after(error=_ResponseError(_GetOnlyHeaders({}))) is None
    assert extract_retry_after(error=_ResponseError(object())) is None

    mock_headers = MagicMock()
    mock_headers.get.side_effect = lambda key: "15" if key.lower() == "retry-after" else None
    assert extract_retry_after(error=_ResponseError(mock_headers)) == 15.0

    class _ExplodingError(Exception):
        @property
        def retry_after(self) -> float:
            raise RuntimeError("boom retry_after")

        @property
        def response(self) -> object:
            raise RuntimeError("boom response")

    assert extract_retry_after(error=_ExplodingError()) is None


def _make_failed_retry_state(*, exc: BaseException, attempt_number: int = 1) -> RetryCallState:
    state = RetryCallState(retry_object=Retrying(), fn=None, args=(), kwargs={})
    state.attempt_number = attempt_number
    outcome = Future(attempt_number=attempt_number)
    outcome.set_exception(exc)
    state.outcome = outcome
    return state


def test_dynamic_wait_honors_positive_retry_after_and_clamps_to_injected_max() -> None:
    minimum, maximum = 5, 220
    wait = _DynamicWaitRandomExponential(min_seconds_getter=lambda: minimum, max_seconds_getter=lambda: maximum)

    # Positive Retry-After below min_wait is honored directly
    short_state = _make_failed_retry_state(exc=RateLimitException(retry_after=2.0))
    assert wait(short_state) == 2.0

    # Positive Retry-After above injected max_seconds_getter is clamped to max_wait
    maximum = 10
    large_state = _make_failed_retry_state(exc=RateLimitException(retry_after=600.0))
    assert wait(large_state) == 10.0

    # RETRY_WAIT_MAX_SECONDS=0 keeps unit tests instant even with large Retry-After
    minimum, maximum = 0, 0
    assert wait(large_state) == 0.0


def test_dynamic_wait_falls_back_to_exponential_for_zero_or_past_retry_after() -> None:
    wait = _DynamicWaitRandomExponential(min_seconds_getter=lambda: 5, max_seconds_getter=lambda: 220)

    # Retry-After: 0 falls back to exponential backoff rather than causing a 0ms retry storm
    zero_state = _make_failed_retry_state(exc=RateLimitException(retry_after=0.0))
    assert 5.0 <= wait(zero_state) <= 220.0

    # Stale past HTTP-date resolves to 0.0 and also falls back to exponential backoff
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")
    response = httpx.Response(
        429,
        headers={
            "Date": "Wed, 01 Jan 2027 12:00:20 GMT",
            "Retry-After": "Wed, 01 Jan 2027 12:00:00 GMT",
        },
        request=request,
    )
    past_state = _make_failed_retry_state(exc=RateLimitError("rate limited", response=response, body=None))
    assert 5.0 <= wait(past_state) <= 220.0

    # Future HTTP-date anchored to Date header is honored directly
    future_response = httpx.Response(
        429,
        headers={
            "Date": "Wed, 01 Jan 2027 12:00:00 GMT",
            "Retry-After": "Wed, 01 Jan 2027 12:00:18 GMT",
        },
        request=request,
    )
    future_state = _make_failed_retry_state(exc=RateLimitError("rate limited", response=future_response, body=None))
    assert wait(future_state) == 18.0


def test_dynamic_wait_clamps_min_to_max_when_max_below_min() -> None:
    wait = _DynamicWaitRandomExponential(min_seconds_getter=lambda: 5.0, max_seconds_getter=lambda: 2.0)
    state = _make_failed_retry_state(exc=RateLimitException())

    with patch("pyrit.exceptions.exception_classes.wait_random_exponential") as mock_wait_cls:
        mock_wait_cls.return_value = lambda _state: 1.5
        delay = wait(state)

    mock_wait_cls.assert_called_once_with(min=2.0, max=2.0)
    assert delay == 1.5
