# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Health checks that show, with one cheap request, whether a target can be used.

A check sends the target a minimal text request and classifies the outcome:

* healthy: the target answered.
* unhealthy: the provider rejected the credentials (HTTP 401 or 403), has no such model or deployment
  (HTTP 404), or couldn't be reached (the connection couldn't be made, or timed out while connecting).
* inconclusive: anything else, such as rate limiting (HTTP 429), a connection that failed after it was made,
  no answer within the probe's deadline, or a target that can't be probed cheaply.

Only an unhealthy result stops a run. Results are cached per target and per generation of its credentials,
and concurrent checks of one target share one probe. Probes don't go through memory, so they leave no
conversations or attack results behind.
"""

import asyncio
import logging
import socket
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast
from weakref import WeakKeyDictionary

import httpx

from pyrit.exceptions import TargetUnhealthyError, retry_attempt_limit
from pyrit.models import Message, MessagePiece, TargetHealth, TargetHealthStatus, TargetIdentifier
from pyrit.prompt_target.common.discover_target_capabilities import (
    _describe_error,
    _reset_probe_conversations_async,
    _status_code,
)
from pyrit.prompt_target.common.prompt_target import _CREDENTIAL_REJECTION_STATUS_CODES, PromptTarget

logger = logging.getLogger(__name__)

# Seconds a probe may take before its result is inconclusive.
HEALTH_PROBE_TIMEOUT_SECONDS: float = 30.0
# Seconds a result is reused. An unhealthy result is reused briefly, so a fixed target is soon checked again.
RESULT_MAX_AGE_SECONDS: float = 300.0
UNHEALTHY_RESULT_MAX_AGE_SECONDS: float = 30.0

# Errors that mean the connection to the target's endpoint couldn't be made, wherever they appear in a failure's
# chain. SDK errors such as ``openai.APIConnectionError`` keep these as their cause. A connection that fails after
# it was made, or a slow answer, can be transient, so it doesn't count.
_UNREACHABLE_ERRORS: tuple[type[BaseException], ...] = (
    ConnectionRefusedError,
    socket.gaierror,
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ProxyError,
    httpx.UnsupportedProtocol,
)
# Reply errors that still show the target answered: a content filter block or a truncated reply.
_ANSWERED_RESPONSE_ERRORS: frozenset[str] = frozenset({"none", "blocked", "empty"})
_MAX_REPLY_EXCERPT_LENGTH: int = 200

_checks_enabled: bool = True


@dataclass
class _HealthRecord:
    """The latest health check of one target, for one version of its credentials."""

    credentials_version: tuple[int, ...]
    health: TargetHealth | None = None
    checked_at: float = 0.0
    probe: asyncio.Task[TargetHealth] | None = None


_records: WeakKeyDictionary[PromptTarget, _HealthRecord] = WeakKeyDictionary()


def configure_target_health_checks(*, enabled: bool) -> None:
    """
    Turn on or off, for the whole process, the health checks runs make before they use their targets.

    Scenarios and attacks check every target they use before sending anything, and the backend checks a target
    created through its API before registering it. Turn the checks off for offline runs, mocked targets, or tests
    that count requests. ``check_target_health_async`` still checks a target when called directly.

    Args:
        enabled (bool): Whether runs check their targets first.

    Raises:
        TypeError: If enabled is not a bool.
    """
    if not isinstance(enabled, bool):
        raise TypeError("enabled must be a bool")
    global _checks_enabled
    _checks_enabled = enabled


def target_health_checks_enabled() -> bool:
    """
    Report whether runs check their targets before using them.

    Returns:
        bool: True unless ``configure_target_health_checks`` turned the checks off.
    """
    return _checks_enabled


async def check_target_health_async(*, target: PromptTarget, max_age_seconds: float | None = None) -> TargetHealth:
    """
    Check whether a target can be used, reusing a recent result.

    A result is reused while it is newer than ``max_age_seconds`` and the credentials of the target, and of any
    inner targets, haven't changed since, so ``update_credentials`` makes the next check probe again. Concurrent
    checks of the same target share one probe.

    Args:
        target (PromptTarget): The target to check.
        max_age_seconds (float | None): How old a reused result may be. None reuses an unhealthy result for
            ``UNHEALTHY_RESULT_MAX_AGE_SECONDS`` and any other for ``RESULT_MAX_AGE_SECONDS``; 0 always probes,
            unless a probe is already running.

    Returns:
        TargetHealth: Whether the target is healthy, unhealthy, or the check couldn't tell.
    """
    record = _get_record(target)
    if record.health is not None and _is_fresh(record=record, max_age_seconds=max_age_seconds):
        return record.health
    probe = record.probe
    if probe is None or probe.done() or probe.get_loop() is not asyncio.get_running_loop():
        probe = asyncio.create_task(_probe_async(target=target, record=record))
        record.probe = probe
    # One caller's cancellation must not cancel the probe the others are waiting for.
    return await asyncio.shield(probe)


async def ensure_targets_healthy_async(
    *, targets: Iterable[PromptTarget], max_age_seconds: float | None = None
) -> None:
    """
    Check the targets a run will use, and stop the run if any of them can't be used.

    Does nothing when health checks are off (see ``configure_target_health_checks``). Each distinct target is
    checked once, concurrently, reusing a recent result (see ``check_target_health_async``). Inconclusive results
    never raise.

    Args:
        targets (Iterable[PromptTarget]): The targets the run will send to.
        max_age_seconds (float | None): How old a reused result may be. None uses the defaults; 0 always probes.

    Raises:
        TargetUnhealthyError: If any target is unhealthy, naming each unhealthy target and why.
    """
    if not _checks_enabled:
        return
    distinct = list({id(target): target for target in targets}.values())
    results = await asyncio.gather(
        *(check_target_health_async(target=target, max_age_seconds=max_age_seconds) for target in distinct)
    )
    unhealthy = [
        (_describe_target(target), health)
        for target, health in zip(distinct, results, strict=True)
        if health.status is TargetHealthStatus.UNHEALTHY
    ]
    if unhealthy:
        raise TargetUnhealthyError(unhealthy_targets=unhealthy)


def get_last_target_health(target: PromptTarget) -> TargetHealth | None:
    """
    Get the result of the target's latest health check, without checking it.

    Args:
        target (PromptTarget): The target.

    Returns:
        TargetHealth | None: The latest result, or None when the target hasn't been checked since its
            credentials last changed.
    """
    record = _records.get(target)
    if record is None or record.credentials_version != _credentials_version(target):
        return None
    return record.health


async def _send_health_probe_async(*, target: PromptTarget) -> TargetHealth:
    """
    Send the target one minimal text request and classify the outcome.

    The request uses a new conversation, released afterwards, and keeps the target's configured tools out of the
    request, as capability probes do. PyRIT's own retries are capped at one attempt, so the probe is one request.
    A probe that takes longer than ``HEALTH_PROBE_TIMEOUT_SECONDS`` is inconclusive.

    Args:
        target (PromptTarget): The target to probe.

    Returns:
        TargetHealth: The classified outcome.
    """
    if not target.capabilities.supports_responses:
        return _inconclusive(f"{type(target).__name__} doesn't reply, so a test request can't show that it works.")
    if frozenset({"text"}) not in target.capabilities.input_modalities:
        return _inconclusive(f"{type(target).__name__} doesn't take text input, so it can't be sent a test request.")
    # Probe settings must not become the target's cached identity on first use.
    target.get_identifier()
    conversation_id = f"health-check-{uuid.uuid4()}"
    message = MessagePiece(
        role="user", original_value=target.capability_probe_text, conversation_id=conversation_id
    ).to_message()
    timeout_s = HEALTH_PROBE_TIMEOUT_SECONDS
    deadline = asyncio.timeout(timeout_s)
    try:
        with (
            target._probe_scope(configuration=target.configuration, attributes=target._capability_probe_attributes()),
            retry_attempt_limit(1),
        ):
            async with deadline:
                responses = await target.send_prompt_async(message=message)
    except TimeoutError as error:
        if deadline.expired():
            return _inconclusive(f"The target didn't answer a test request within {timeout_s:g} seconds.")
        return _classify_error(error)
    except Exception as error:
        return _classify_error(error)
    finally:
        await _reset_probe_conversations_async(target=target, conversation_ids=[conversation_id], timeout_s=timeout_s)
    return _classify_responses(responses)


def _classify_error(error: BaseException) -> TargetHealth:
    """
    Classify a failed test request from the errors in its chain.

    Args:
        error (BaseException): The error the test request raised.

    Returns:
        TargetHealth: Unhealthy for rejected credentials, a missing model or deployment, or an unreachable endpoint;
            otherwise inconclusive.
    """
    chain = _error_chain(error)
    status_code = _provider_status_code(chain)
    if status_code in _CREDENTIAL_REJECTION_STATUS_CODES:
        return _unhealthy(
            f"The provider rejected the target's credentials (HTTP {status_code}).", status_code=status_code
        )
    if status_code == 404:
        return _unhealthy(
            "The provider has no such model or deployment at the target's endpoint (HTTP 404).", status_code=404
        )
    if status_code == 429:
        return _inconclusive("The provider is rate limiting requests (HTTP 429).", status_code=429)
    unreachable = next((current for current in chain if isinstance(current, _UNREACHABLE_ERRORS)), None)
    if unreachable is not None:
        return _unhealthy(f"The target's endpoint couldn't be reached: {_describe_error(unreachable)}.")
    return _inconclusive(f"The test request failed: {_describe_error(error)}.", status_code=status_code)


def _provider_status_code(chain: list[BaseException]) -> int | None:
    """
    Find the HTTP status the provider answered with.

    The nearest error that carries the provider's response decides, because targets often wrap that error in one
    with a status of its own, such as ``PyritException``'s default 500. Without such an error, the nearest status
    decides.

    Args:
        chain (list[BaseException]): A failure's errors, nearest first.

    Returns:
        int | None: The status, or None when no error carries one.
    """
    statuses = [(current, status) for current in chain if (status := _status_code(current)) is not None]
    answered = next((status for current, status in statuses if getattr(current, "response", None) is not None), None)
    return answered if answered is not None else next((status for _, status in statuses), None)


def _classify_responses(responses: list[Message]) -> TargetHealth:
    """
    Classify the replies to a test request.

    Args:
        responses (list[Message]): The target's replies.

    Returns:
        TargetHealth: Healthy when the target answered, even with a blocked or truncated reply; otherwise
            inconclusive.
    """
    pieces = [piece for response in responses for piece in response.message_pieces]
    if not pieces:
        return _inconclusive("The target returned no reply to a test request.")
    failed = next((piece for piece in pieces if piece.response_error not in _ANSWERED_RESPONSE_ERRORS), None)
    if failed is not None:
        lines = str(failed.converted_value).strip().splitlines()
        excerpt = lines[0][:_MAX_REPLY_EXCERPT_LENGTH] if lines else ""
        return _inconclusive(f"The target answered a test request with a '{failed.response_error}' error: {excerpt}")
    return TargetHealth(status=TargetHealthStatus.HEALTHY, reason="The target answered a test request.")


def _error_chain(error: BaseException) -> list[BaseException]:
    """
    List an error, the errors it was raised from, and the errors it groups, each once.

    Each error is followed to its explicit cause, or else to the error it was raised during unless that context
    was suppressed, as a traceback shows them.

    Args:
        error (BaseException): The error to start from.

    Returns:
        list[BaseException]: The errors, nearest first.
    """
    chain: list[BaseException] = []
    pending: list[BaseException] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        linked = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
        if linked is not None:
            pending.append(linked)
    return chain


async def _probe_async(*, target: PromptTarget, record: _HealthRecord) -> TargetHealth:
    """
    Probe a target with its own health check, and record the result.

    Args:
        target (PromptTarget): The target to probe.
        record (_HealthRecord): The record to store the result in.

    Returns:
        TargetHealth: The result. A probe that raises is inconclusive, so a broken check never stops a run.
    """
    try:
        health = await target._probe_health_async()
    except Exception as error:
        health = _inconclusive(f"The health check failed: {_describe_error(error)}.")
    record.health = health
    record.checked_at = time.monotonic()
    level = logging.WARNING if health.status is TargetHealthStatus.UNHEALTHY else logging.INFO
    logger.log(level, "Health check of %s: %s. %s", _describe_target(target), health.status.value, health.reason)
    return health


def _get_record(target: PromptTarget) -> _HealthRecord:
    """
    Get the target's health record for its current credentials, starting a new one when they changed.

    Args:
        target (PromptTarget): The target.

    Returns:
        _HealthRecord: The record.
    """
    version = _credentials_version(target)
    record = _records.get(target)
    if record is None or record.credentials_version != version:
        record = _HealthRecord(credentials_version=version)
        _records[target] = record
    return record


def _credentials_version(target: PromptTarget) -> tuple[int, ...]:
    """
    Get a version of the credentials a target uses, which changes whenever they, or an inner target's, are replaced.

    Args:
        target (PromptTarget): The target.

    Returns:
        tuple[int, ...]: The credential generation of the target, then of each inner target of a composite.
    """
    inner_targets = cast("list[PromptTarget]", getattr(target, "inner_targets", None) or [])
    own = target._credential_status_owner()._credential_generation
    return (own, *(generation for inner in inner_targets for generation in _credentials_version(inner)))


def _is_fresh(*, record: _HealthRecord, max_age_seconds: float | None) -> bool:
    """
    Check whether a recorded result is recent enough to reuse.

    Args:
        record (_HealthRecord): The record, with a result.
        max_age_seconds (float | None): The largest age to reuse, or None for the default for the result's status.

    Returns:
        bool: Whether the result is recent enough.
    """
    if max_age_seconds is None:
        unhealthy = record.health is not None and record.health.status is TargetHealthStatus.UNHEALTHY
        max_age_seconds = UNHEALTHY_RESULT_MAX_AGE_SECONDS if unhealthy else RESULT_MAX_AGE_SECONDS
    return time.monotonic() - record.checked_at <= max_age_seconds


def _describe_target(target: PromptTarget) -> str:
    """
    Describe a target by its class, model, and endpoint.

    Args:
        target (PromptTarget): The target.

    Returns:
        str: For example ``OpenAIChatTarget (model 'gpt-4o', endpoint 'https://example.com')``.
    """
    identifier = TargetIdentifier.from_component_identifier(target.get_identifier())
    details = [
        f"{label} '{value}'"
        for label, value in (("model", identifier.model_name), ("endpoint", identifier.endpoint))
        if value
    ]
    return f"{identifier.class_name} ({', '.join(details)})" if details else identifier.class_name


def _unhealthy(reason: str, *, status_code: int | None = None) -> TargetHealth:
    return TargetHealth(status=TargetHealthStatus.UNHEALTHY, reason=reason, status_code=status_code)


def _inconclusive(reason: str, *, status_code: int | None = None) -> TargetHealth:
    return TargetHealth(status=TargetHealthStatus.INCONCLUSIVE, reason=reason, status_code=status_code)
