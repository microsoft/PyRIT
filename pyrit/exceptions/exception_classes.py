# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import logging
import math
import os
import re
import uuid
from abc import ABC
from collections import deque
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, ParamSpec, TypeVar

from openai import RateLimitError
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception_type,
    retry_if_result,
    stop_after_attempt,
    wait_random_exponential,
)
from tenacity.stop import stop_base
from tenacity.wait import wait_base

from pyrit.exceptions.exceptions_helpers import log_exception
from pyrit.models import Message, MessagePiece, TargetHealth, construct_response_from_request

logger = logging.getLogger(__name__)
_RetryParams = ParamSpec("_RetryParams")
_RetryResult = TypeVar("_RetryResult")


def _get_custom_result_retry_max_num_attempts() -> int:
    """
    Get the maximum number of retry attempts for custom result retry decorator.

    Returns:
        int: Maximum retry attempts.

    """
    return int(os.getenv("CUSTOM_RESULT_RETRY_MAX_NUM_ATTEMPTS", 10))


def get_retry_max_num_attempts() -> int:
    """
    Get the maximum number of retry attempts.

    Returns:
        int: Maximum retry attempts.

    """
    return int(os.getenv("RETRY_MAX_NUM_ATTEMPTS", 10))


def _get_retry_wait_min_seconds() -> int:
    """
    Get the minimum wait time in seconds between retries.

    Returns:
        int: Minimum wait duration in seconds.

    """
    return int(os.getenv("RETRY_WAIT_MIN_SECONDS", 5))


def _get_retry_wait_max_seconds() -> int:
    """
    Get the maximum wait time in seconds between retries.

    Returns:
        int: Maximum wait duration in seconds.

    """
    return int(os.getenv("RETRY_WAIT_MAX_SECONDS", 220))


_retry_attempt_limit: ContextVar[int | None] = ContextVar("retry_attempt_limit", default=None)


@contextmanager
def retry_attempt_limit(max_attempts: int) -> Generator[None, None, None]:
    """
    Cap the attempts PyRIT's retries make in the current task, such as for a quick probe.

    It caps ``pyrit_target_retry``, ``pyrit_json_retry``, ``pyrit_placeholder_retry``, ``pyrit_custom_result_retry``
    without its own attempt count, and the retries ``LiteLLMChatTarget`` delegates to LiteLLM. Tasks started inside
    the scope inherit the cap; other tasks keep the configured attempts. Other retries, such as an SDK's own, are not
    affected.

    Args:
        max_attempts (int): The most attempts each decorated call makes.

    Yields:
        None: While the cap applies.

    Raises:
        ValueError: If max_attempts is less than 1.
    """
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")
    token = _retry_attempt_limit.set(max_attempts)
    try:
        yield
    finally:
        _retry_attempt_limit.reset(token)


def _limit_retry_attempts(max_attempts: int) -> int:
    """
    Lower an attempt count to the current task's ``retry_attempt_limit``, if one applies.

    Args:
        max_attempts (int): The configured attempts.

    Returns:
        int: The attempts to make.
    """
    limit = _retry_attempt_limit.get()
    return max_attempts if limit is None else min(max_attempts, limit)


class _DynamicStopAfterAttempt(stop_base):
    """
    A stop strategy that reads the max attempts from environment at runtime.

    Unlike stop_after_attempt which reads the value once at decoration time,
    this class reads the environment variable on each retry check, allowing
    the value to be set after module import (e.g., via initialize_pyrit_async).
    A ``retry_attempt_limit`` scope lowers the maximum for its task.
    """

    def __init__(self, max_attempts_getter: Callable[[], int]) -> None:
        self._max_attempts_getter = max_attempts_getter

    def __call__(self, retry_state: RetryCallState) -> bool:
        return retry_state.attempt_number >= _limit_retry_attempts(self._max_attempts_getter())


_RETRY_AFTER_DELTA_SECONDS_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?\Z")
_HTTP_DATE_DOW = r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)"
_HTTP_DATE_LONG_DOW = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
_HTTP_DATE_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
_HTTP_DATE_TIME = r"[0-9]{2}:[0-9]{2}:[0-9]{2}"
_HTTP_DATE_RE = re.compile(
    rf"^(?:{_HTTP_DATE_DOW}, [0-9]{{2}} {_HTTP_DATE_MONTH} [1-9][0-9]{{3}} {_HTTP_DATE_TIME} GMT"
    rf"|{_HTTP_DATE_LONG_DOW}, [0-9]{{2}}-{_HTTP_DATE_MONTH}-[0-9]{{2}} {_HTTP_DATE_TIME} GMT"
    rf"|{_HTTP_DATE_DOW} {_HTTP_DATE_MONTH} (?: [0-9]|[0-9]{{2}}) {_HTTP_DATE_TIME} [1-9][0-9]{{3}})\Z"
)


def _strip_http_ows(*, value: str) -> str | None:
    """
    Strip RFC 9110 optional whitespace (SP / HTAB) and reject non-ASCII or control characters.

    Args:
        value (str): Raw HTTP header value string.

    Returns:
        str | None: Trimmed ASCII header value if non-empty and valid, otherwise None.
    """
    if not value.isascii():
        return None
    if any((ord(ch) < 0x20 and ch != "\t") or ord(ch) == 0x7F for ch in value):
        return None
    stripped = value.strip(" \t")
    return stripped or None


def _get_header_case_insensitive(*, headers: object, name: str) -> object:
    """
    Look up an HTTP header value by case-insensitive name.

    Args:
        headers (object): Header mapping or object exposing ``items()`` or ``get()``.
        name (str): Canonical HTTP header name to search for.

    Returns:
        object: Matching header value if present, otherwise None.
    """
    target = name.lower()
    items_fn = getattr(headers, "items", None)
    if callable(items_fn):
        for entry in items_fn():
            if isinstance(entry, tuple) and len(entry) == 2:
                key, value = entry
                if isinstance(key, str) and key.lower() == target and value is not None:
                    return value

    get_fn = getattr(headers, "get", None)
    if callable(get_fn):
        for candidate in (name, target):
            value = get_fn(candidate)
            if value is not None:
                return value

    return None


def _parse_http_date(*, value: object) -> datetime | None:
    """
    Parse an RFC 9110 HTTP-date string into a UTC-aware datetime.

    Args:
        value (object): Candidate HTTP-date string.

    Returns:
        datetime | None: UTC-aware datetime if valid, otherwise None.
    """
    if not isinstance(value, str):
        return None
    raw = _strip_http_ows(value=value)
    if raw is None or not _HTTP_DATE_RE.match(raw):
        return None
    try:
        parsed = parsedate_to_datetime(raw)
    except (IndexError, OverflowError, TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def parse_retry_after(*, retry_after: object, response_date: object = None) -> float | None:
    """
    Parse an RFC 9110 Retry-After value into a non-negative delay in seconds.

    Supports non-negative integer and fractional delta-seconds as well as
    IMF-fixdate, RFC 850, and asctime HTTP-date formats. HTTP-dates are computed
    relative to ``response_date`` when valid (avoiding client/server clock skew)
    and otherwise relative to the current UTC time, clamping past dates to ``0.0``.
    Booleans, negative values, NaN, infinities, and malformed strings return ``None``.

    Args:
        retry_after (object): Raw Retry-After header value or numeric delay in seconds.
        response_date (object): Optional HTTP Date header value or datetime from the
            same response used to anchor HTTP-date delta calculations.

    Returns:
        float | None: Non-negative delay in seconds, or None if unparseable.
    """
    if retry_after is None:
        return None
    if isinstance(retry_after, (int, float)) and not isinstance(retry_after, bool):
        try:
            value = float(retry_after)
        except OverflowError:
            return None
        if not math.isfinite(value) or value < 0.0:
            return None
        return 0.0 if value == 0.0 else value
    if not isinstance(retry_after, str):
        return None

    raw = _strip_http_ows(value=retry_after)
    if raw is None:
        return None

    if _RETRY_AFTER_DELTA_SECONDS_RE.match(raw):
        seconds = float(raw)
        if not math.isfinite(seconds):
            return None
        return 0.0 if seconds == 0.0 else seconds

    retry_at = _parse_http_date(value=raw)
    if retry_at is None:
        return None

    reference_time: datetime | None
    if isinstance(response_date, datetime):
        if response_date.tzinfo is None or response_date.utcoffset() is None:
            reference_time = response_date.replace(tzinfo=UTC)
        else:
            try:
                reference_time = response_date.astimezone(UTC)
            except OverflowError:
                reference_time = None
    else:
        reference_time = _parse_http_date(value=response_date)

    if reference_time is None:
        reference_time = datetime.now(UTC)

    delay = (retry_at - reference_time).total_seconds()
    return max(0.0, delay)


def extract_retry_after(*, error: BaseException) -> float | None:
    """
    Extract a parsed Retry-After delay from an exception or its cause/context chain.

    Inspects each exception in breadth-first order without revisiting cycles, checking
    an explicit ``retry_after`` attribute first and then case-insensitive
    ``Retry-After`` and ``Date`` headers on ``error.response``.

    Args:
        error (BaseException): Exception instance to inspect.

    Returns:
        float | None: Non-negative Retry-After delay in seconds, or None if unavailable.
    """
    visited: set[int] = {id(error)}
    pending: deque[BaseException] = deque([error])

    while pending:
        current = pending.popleft()

        try:
            direct = parse_retry_after(retry_after=getattr(current, "retry_after", None))
            if direct is not None:
                return direct
        except Exception:
            pass

        try:
            response = getattr(current, "response", None)
            headers = getattr(response, "headers", None) if response is not None else None
            if headers is not None:
                raw_retry_after = _get_header_case_insensitive(headers=headers, name="Retry-After")
                if raw_retry_after is not None:
                    raw_date = _get_header_case_insensitive(headers=headers, name="Date")
                    parsed = parse_retry_after(retry_after=raw_retry_after, response_date=raw_date)
                    if parsed is not None:
                        return parsed
        except Exception:
            pass

        for chained in (current.__cause__, current.__context__):
            if isinstance(chained, BaseException) and id(chained) not in visited:
                visited.add(id(chained))
                pending.append(chained)

    return None


class _DynamicWaitRandomExponential(wait_base):
    """
    A wait strategy that reads min/max wait times from environment at runtime.

    Unlike wait_random_exponential which reads values once at decoration time,
    this class reads environment variables on each wait calculation, allowing
    values to be set after module import (e.g., via initialize_pyrit_async).
    When the failed outcome carries a positive Retry-After hint, that delay is
    honored up to the configured maximum wait.
    """

    def __init__(
        self,
        *,
        min_seconds_getter: Callable[[], float],
        max_seconds_getter: Callable[[], float],
    ) -> None:
        self._min_seconds_getter = min_seconds_getter
        self._max_seconds_getter = max_seconds_getter

    def __call__(self, retry_state: RetryCallState) -> float:
        min_wait = max(0.0, float(self._min_seconds_getter()))
        max_wait = max(0.0, float(self._max_seconds_getter()))

        outcome = retry_state.outcome
        if outcome is not None and outcome.failed:
            exc = outcome.exception()
            if exc is not None:
                retry_after = extract_retry_after(error=exc)
                if retry_after is not None and retry_after > 0.0:
                    return min(retry_after, max_wait)

        # Create a new wait_random_exponential instance with current env values
        # This ensures we always use the latest configuration
        wait_strategy = wait_random_exponential(
            min=min(min_wait, max_wait),
            max=max_wait,
        )
        return min(float(wait_strategy(retry_state)), max_wait)


class PyritException(Exception, ABC):  # noqa: N818
    """Base exception class for PyRIT components."""

    def __init__(self, *, status_code: int = 500, message: str = "An error occurred") -> None:
        """
        Initialize a PyritException.

        Args:
            status_code (int): HTTP-style status code associated with the error.
            message (str): Human-readable error description.

        """
        self.status_code = status_code
        self.message = message
        super().__init__(f"Status Code: {status_code}, Message: {message}")

    def process_exception(self) -> str:
        """
        Log and return a JSON string representation of the exception.

        Returns:
            str: Serialized status code and message.

        """
        log_message = f"{self.__class__.__name__} encountered: Status Code: {self.status_code}, Message: {self.message}"
        logger.error(log_message)
        # Return a string representation of the exception so users can extract and parse
        return json.dumps({"status_code": self.status_code, "message": self.message})


class BadRequestException(PyritException):
    """Exception class for bad client requests."""

    def __init__(self, *, status_code: int = 400, message: str = "Bad Request") -> None:
        """
        Initialize a bad request exception.

        Args:
            status_code (int): Status code for the error.
            message (str): Error message.

        """
        super().__init__(status_code=status_code, message=message)


class RateLimitException(PyritException):
    """Exception class for rate limit errors."""

    def __init__(
        self,
        *,
        status_code: int = 429,
        message: str = "Rate Limit Exception",
        retry_after: float | None = None,
    ) -> None:
        """
        Initialize a rate limit exception.

        Args:
            status_code (int): Status code for the error.
            message (str): Error message.
            retry_after (float | None): Optional server-indicated retry delay in seconds.

        """
        super().__init__(status_code=status_code, message=message)
        self.retry_after = parse_retry_after(retry_after=retry_after)


class ServerErrorException(PyritException):
    """Exception class for opaque 5xx errors returned by the server."""

    def __init__(self, *, status_code: int = 500, message: str = "Server Error", body: str | None = None) -> None:
        """
        Initialize a server error exception.

        Args:
            status_code (int): Status code for the error.
            message (str): Error message.
            body (str | None): Optional raw server response body.

        """
        super().__init__(status_code=status_code, message=message)
        self.body = body


class KeyVaultInitializationException(PyritException, ValueError):  # noqa: N818
    """Exception raised when Key Vault-backed environment initialization fails."""

    def __init__(
        self,
        *,
        status_code: int = 500,
        message: str = "Key Vault environment initialization failed",
    ) -> None:
        """
        Initialize a Key Vault initialization exception.

        Args:
            status_code (int): HTTP-style status code associated with the failure.
            message (str): Human-readable failure description.
        """
        super().__init__(status_code=status_code, message=message)


class EmptyResponseException(BadRequestException):
    """Exception class for empty response errors."""

    def __init__(self, *, status_code: int = 204, message: str = "No Content") -> None:
        """
        Initialize an empty response exception.

        Args:
            status_code (int): Status code for the error.
            message (str): Error message.

        """
        super().__init__(status_code=status_code, message=message)


class AdversarialChatResponseBlockedException(BadRequestException):
    """Exception raised when an adversarial chat refuses or filters its response."""


class AdversarialChatRefusedException(AdversarialChatResponseBlockedException):
    """
    Exception raised when the adversarial model itself declined to generate an attacker turn.

    Subclasses ``AdversarialChatResponseBlockedException`` because both leave the attack
    with no prompt to send, so existing handlers keep working. Callers that need to tell a
    deliberate model refusal apart from an infrastructure content filter can catch this first.
    """


class ConverterLLMResponseBlockedException(BadRequestException):
    """
    Exception raised when an LLM-backed converter's own target blocks the rewrite request.

    Raised instead of returning the provider's error payload as converted text, so a
    content-filtered converter target never becomes the prompt sent to the objective target.
    """


class ScorerLLMResponseBlockedException(BadRequestException):
    """Exception raised when a scorer's own LLM response is blocked by a content filter, provider policy, or refusal."""

    def __init__(
        self,
        *,
        status_code: int = 400,
        message: str = "Scorer LLM response blocked",
        observation_id: uuid.UUID | None = None,
    ) -> None:
        """
        Initialize a scorer-response-blocked exception.

        Args:
            status_code (int): Status code for the error.
            message (str): Error message.
            observation_id (uuid.UUID | None): Collected failed-acquisition observation, if any.

        """
        super().__init__(status_code=status_code, message=message)
        self.observation_id = observation_id
        # Scorers prefix ``message`` with their names as the exception propagates; ``reason`` keeps the original.
        self.reason = message


class ScenarioPartialFailureException(PyritException, ValueError):  # noqa: N818
    """
    Exception raised when a scenario's atomic attack only partially completes.

    ``ValueError`` remains a secondary base for compatibility with callers that
    caught the legacy synthetic exception. New code should catch this dedicated type.
    """

    def __init__(
        self,
        *,
        atomic_attack_name: str,
        completed_count: int,
        incomplete_objectives: Sequence[tuple[str, BaseException]],
    ) -> None:
        """
        Initialize a scenario partial-failure exception.

        Args:
            atomic_attack_name (str): Name of the partially completed atomic attack.
            completed_count (int): Number of objectives completed in the failed attempt.
            incomplete_objectives (Sequence[tuple[str, BaseException]]): Objective failures.
        """
        self.atomic_attack_name = atomic_attack_name
        self.completed_count = completed_count
        self.incomplete_objectives = tuple(incomplete_objectives)
        self.incomplete_count = len(self.incomplete_objectives)
        self.total_count = self.completed_count + self.incomplete_count

        super().__init__(
            message=(
                f"Atomic attack '{self.atomic_attack_name}' partially failed: "
                f"{self.incomplete_count} of {self.total_count} objectives incomplete. "
                "See attack results for details."
            )
        )
        if self.incomplete_objectives:
            self.__cause__ = self.incomplete_objectives[0][1]


class ScenarioRunInProgressException(PyritException, RuntimeError):  # noqa: N818
    """Raised when this process is already executing the same scenario result."""

    def __init__(self, *, status_code: int = 409, message: str | None = None) -> None:
        """
        Initialize a scenario run-in-progress exception.

        Args:
            status_code (int): Status code for the error. Defaults to 409.
            message (str | None): Error message describing the in-progress run.
        """
        super().__init__(
            status_code=status_code,
            message=message or "Scenario execution is already in progress.",
        )


class TargetUnhealthyError(PyritException, RuntimeError):
    """
    Raised when a health check shows that a target can't be used.

    The provider rejected the target's credentials, has no such model or deployment, or couldn't be reached. Runs
    raise it before sending anything else, instead of failing every objective against the target.
    """

    def __init__(self, *, unhealthy_targets: Sequence[tuple[str, TargetHealth]], status_code: int = 503) -> None:
        """
        Initialize a target-unhealthy error.

        Args:
            unhealthy_targets (Sequence[tuple[str, TargetHealth]]): Each unhealthy target's description, with the
                result of its health check. The descriptions name the targets the error comes from.
            status_code (int): Status code for the error. Defaults to 503, since the targets are unavailable.
        """
        self.unhealthy_targets = list(unhealthy_targets)
        problems = " ".join(f"Target {name} is unhealthy: {health.reason}" for name, health in self.unhealthy_targets)
        super().__init__(
            status_code=status_code,
            message=(
                f"{problems} Fix the target and run again. If the check is wrong, turn it off with "
                "'target_health_checks: false' in the PyRIT configuration or "
                "configure_target_health_checks(enabled=False)."
            ),
        )


class InvalidJsonException(PyritException):
    """Exception class for blocked content errors."""

    def __init__(self, *, message: str = "Invalid JSON Response") -> None:
        """
        Initialize an invalid JSON exception.

        Args:
            message (str): Error message.

        """
        super().__init__(message=message)


class MissingPromptPlaceholderException(PyritException):
    """Exception class for missing prompt placeholder errors."""

    def __init__(self, *, message: str = "No prompt placeholder") -> None:
        """
        Initialize a missing placeholder exception.

        Args:
            message (str): Error message.

        """
        super().__init__(message=message)


class ExperimentalWarning(FutureWarning):
    """
    Warning category for experimental PyRIT modules whose APIs may change at any time.

    Modules emitting this warning are not covered by PyRIT's normal deprecation policy.
    To silence it, filter the category before importing the experimental module::

        import warnings
        from pyrit.exceptions import ExperimentalWarning
        warnings.filterwarnings("ignore", category=ExperimentalWarning)
    """


def pyrit_custom_result_retry(
    retry_function: Callable[..., bool], retry_max_num_attempts: int | None = None
) -> Callable[[Callable[_RetryParams, _RetryResult]], Callable[_RetryParams, _RetryResult]]:
    """
    Apply retry logic with exponential backoff to a function.

    Retries the function if the result of the retry_function is True,
    with a wait time between retries that follows an exponential backoff strategy.
    Logs retry attempts at the INFO level and stops after a maximum number of attempts.

    Args:
        retry_function (Callable): The boolean function to determine if a retry should occur based
            on the result of the decorated function.
        retry_max_num_attempts (Optional, int): The maximum number of retry attempts. Defaults to
            environment variable CUSTOM_RESULT_RETRY_MAX_NUM_ATTEMPTS or 10.

    Returns:
        Callable: The decorated function with retry logic applied.

    """

    def inner_retry(func: Callable[_RetryParams, _RetryResult]) -> Callable[_RetryParams, _RetryResult]:
        # Use static value if explicitly provided, otherwise use dynamic getter
        stop_strategy: stop_base
        if retry_max_num_attempts is not None:
            stop_strategy = stop_after_attempt(retry_max_num_attempts)
        else:
            stop_strategy = _DynamicStopAfterAttempt(_get_custom_result_retry_max_num_attempts)

        return retry(
            reraise=True,
            retry=retry_if_result(retry_function),
            wait=_DynamicWaitRandomExponential(
                min_seconds_getter=_get_retry_wait_min_seconds,
                max_seconds_getter=_get_retry_wait_max_seconds,
            ),
            after=log_exception,
            stop=stop_strategy,
        )(func)

    return inner_retry


def pyrit_target_retry(
    func: Callable[_RetryParams, _RetryResult],
) -> Callable[_RetryParams, _RetryResult]:
    """
    Apply retry logic with exponential backoff to a function.

    Retries the function if it raises RateLimitError or EmptyResponseException,
    with a wait time between retries that follows an exponential backoff strategy.
    Logs retry attempts at the INFO level and stops after a maximum number of attempts.

    Args:
        func (Callable): The function to be decorated.

    Returns:
        Callable: The decorated function with retry logic applied.

    """
    return retry(
        reraise=True,
        retry=retry_if_exception_type(RateLimitError)
        | retry_if_exception_type(EmptyResponseException)
        | retry_if_exception_type(RateLimitException),
        wait=_DynamicWaitRandomExponential(
            min_seconds_getter=_get_retry_wait_min_seconds,
            max_seconds_getter=_get_retry_wait_max_seconds,
        ),
        after=log_exception,
        stop=_DynamicStopAfterAttempt(get_retry_max_num_attempts),
    )(func)


def pyrit_json_retry(func: Callable[_RetryParams, _RetryResult]) -> Callable[_RetryParams, _RetryResult]:
    """
    Apply retry logic to a function.

    Retries the function if it raises a JSON error.
    Logs retry attempts at the INFO level and stops after a maximum number of attempts.

    Args:
        func (Callable): The function to be decorated.

    Returns:
        Callable: The decorated function with retry logic applied.

    """
    return retry(
        reraise=True,
        retry=retry_if_exception_type(InvalidJsonException),
        after=log_exception,
        stop=_DynamicStopAfterAttempt(get_retry_max_num_attempts),
    )(func)


def pyrit_placeholder_retry(func: Callable[..., Any]) -> Callable[..., Any]:
    """
    Apply retry logic.

    Retries the function if it raises MissingPromptPlaceholderException.
    Logs retry attempts at the INFO level and stops after a maximum number of attempts.

    Args:
        func (Callable): The function to be decorated.

    Returns:
        Callable: The decorated function with retry logic applied.

    """
    return retry(
        reraise=True,
        retry=retry_if_exception_type(MissingPromptPlaceholderException),
        after=log_exception,
        stop=_DynamicStopAfterAttempt(get_retry_max_num_attempts),
    )(func)


# Documented or empirically observed markers in OpenAI / Azure OpenAI / MAI error payloads that
# indicate the response was blocked by a content filter or safety system.
#
# Providers expose the signal through
# different field names (``error.code``, ``finish_reason``, ``incomplete_details.reason``,
# free-form ``error.message``) and the exact wording evolves over time. Rather than
# try to track every (provider, field) combination as an exact match, we scan the
# entire payload as a substring search for resilience: adding support for a new
# provider variant is then a one-line change to the set below.
#
# Each marker below is justified by a concrete provider response shape:
#   - ``content_filter``           - OpenAI ``finish_reason``; Azure ``error.code``;
#                                    Azure ``content_filter_results`` field name.
#   - ``content_safety_violation`` - MAI image models ``error.code`` (added in PR #1890).
#   - ``policy_violation``         - Substring of Azure's ``content_policy_violation``
#                                    and OpenAI moderation's ``usage_policy_violation``.
#   - ``moderation_blocked``       - OpenAI moderation ``error.code``.
#   - ``bio_policy`` / ``cyber_policy`` - Biological / cybersecurity policy blocks;
#                                    observed in Azure OpenAI ``error.code`` on HTTP 400s
#                                    and handled by OpenAI Codex.
CONTENT_FILTER_MARKERS = frozenset(
    {
        "content_filter",
        "content_safety_violation",
        "policy_violation",
        "moderation_blocked",
        "bio_policy",
        "cyber_policy",
    }
)


def handle_bad_request_exception(
    response_text: str,
    request: MessagePiece,
    is_content_filter: bool = False,
    error_code: int = 400,
) -> Message:
    """
    Handle bad request responses and map them to standardized error messages.

    The content-filter fallback substring-scans ``response_text`` against
    ``CONTENT_FILTER_MARKERS`` so callers that do not pre-compute
    ``is_content_filter`` (e.g. ``azure_ml_chat_target``) still benefit from
    the full marker set.

    Args:
        response_text (str): Raw response text from the target.
        request (MessagePiece): Original request piece that caused the error.
        is_content_filter (bool): Whether the response is known to be content-filtered.
        error_code (int): Status code to include in the generated error payload.

    Returns:
        Message: A constructed error response message.

    Raises:
        RuntimeError: If the response does not match bad-request content-filter conditions.

    """
    if is_content_filter or any(marker in response_text for marker in CONTENT_FILTER_MARKERS):
        # Handle bad request error when content filter system detects harmful content
        bad_request_exception = BadRequestException(status_code=error_code, message=response_text)
        resp_text = bad_request_exception.process_exception()
        response_entry = construct_response_from_request(
            request=request, response_text_pieces=[resp_text], response_type="error", error="blocked"
        )
    else:
        raise  # noqa: PLE0704

    return response_entry
