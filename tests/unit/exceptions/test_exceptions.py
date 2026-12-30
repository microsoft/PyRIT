# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import logging
import os
from contextlib import nullcontext, suppress
from typing import assert_type
from unittest.mock import patch

import pytest
from tenacity import RetryCallState, RetryError, Retrying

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
    handle_bad_request_exception,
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
