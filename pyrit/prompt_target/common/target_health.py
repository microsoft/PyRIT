# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Health checks that show, with one cheap request, whether a target can be used.

A target's health is state on the target (``PromptTarget.health``). Every request through it records the target
healthy when it answers, and unhealthy when the provider rejects the credentials. A check reuses that health while
it's recent enough, and otherwise sends the target a minimal text request and classifies the outcome:

* healthy: the target answered.
* unhealthy: the provider rejected the credentials (HTTP 401 or 403), has no such model or deployment
  (HTTP 404), or couldn't be reached (the connection couldn't be made, or timed out while connecting).
* inconclusive: anything else, such as rate limiting (HTTP 429), a connection that failed after it was made,
  no answer within the probe's deadline, or a target that can't be probed cheaply.

Only an unhealthy target stops a run. Concurrent checks of one target share one probe. Probes don't go through
memory, so they leave no conversations or attack results behind.
"""

import asyncio
import logging
import socket
import uuid
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime

import httpx
import httpx2

from pyrit.exceptions import TargetUnhealthyError
from pyrit.exceptions.exception_classes import retry_attempt_limit
from pyrit.models import (
    Message,
    MessagePiece,
    TargetHealth,
    TargetHealthProblem,
    TargetHealthSource,
    TargetHealthStatus,
    TargetIdentifier,
)
from pyrit.prompt_target.common.discover_target_capabilities import (
    _describe_error,
    _redact_secrets,
    _reset_probe_conversations_async,
    _status_code,
)
from pyrit.prompt_target.common.prompt_target import (
    _ANSWERED_RESPONSE_ERRORS,
    _CREDENTIAL_REJECTION_STATUS_CODES,
    PromptTarget,
    _health_events,
)

logger = logging.getLogger(__name__)

# Seconds a probe may take before its result is inconclusive.
HEALTH_PROBE_TIMEOUT_SECONDS: float = 30.0
# Seconds recorded health is reused. Unhealthy health is reused briefly, so a fixed target is soon checked again.
RESULT_MAX_AGE_SECONDS: float = 300.0
UNHEALTHY_RESULT_MAX_AGE_SECONDS: float = 30.0

# Errors that mean the connection to the target's endpoint couldn't be made, wherever they appear in a failure's
# chain. SDK errors keep these as their cause: ``openai.APIConnectionError`` an ``httpx2`` error (the OpenAI SDK sends
# through httpx2), and LiteLLM's errors an ``httpx`` or socket error. A connection that fails after it was made, or a
# slow answer, can be transient, so it doesn't count.
_UNREACHABLE_ERRORS: tuple[type[BaseException], ...] = (
    ConnectionRefusedError,
    socket.gaierror,
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ProxyError,
    httpx.UnsupportedProtocol,
    httpx2.ConnectError,
    httpx2.ConnectTimeout,
    httpx2.ProxyError,
    httpx2.UnsupportedProtocol,
)
_MAX_REPLY_EXCERPT_LENGTH: int = 200

_checks_enabled: bool = True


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
    Check whether a target can be used, reusing its recorded health while it's recent enough.

    The target's health (``PromptTarget.health``) is recorded by every request through it, and by every check that
    sends a test request. When it's unknown or older than ``max_age_seconds``, the check sends one if the target's
    class takes test requests, and concurrent checks of the same target share it; a round robin checks each inner
    target this way. A target whose class isn't sent test requests answers with what was recorded, as a run judges
    it after a failed attempt: unhealthy health however old, and other health until a request through the target
    fails after it. So does a round robin, whose health combines its inner targets'. Changing the target's
    credentials forgets its health.

    Args:
        target (PromptTarget): The target to check.
        max_age_seconds (float | None): How old reused health may be. None reuses unhealthy health for
            ``UNHEALTHY_RESULT_MAX_AGE_SECONDS`` and any other for ``RESULT_MAX_AGE_SECONDS``; 0 always probes,
            unless a probe is already running.

    Returns:
        TargetHealth: Whether the target is healthy, unhealthy, or the check couldn't tell.
    """
    health = await target._check_health_async(max_age_seconds=max_age_seconds)
    recorded = target.health
    # A target that isn't sent test requests is known only through what was recorded, which outweighs a check that
    # sent nothing. A probe-capable target's failed check stays the answer, rather than older health.
    if (
        health.source is None
        and not target._SUPPORTS_HEALTH_PROBE
        and recorded is not None
        and _recorded_health_stands(target=target, health=recorded)
    ):
        return recorded
    return health


def health_checkpoint() -> int:
    """
    Mark this point in a run, so a later check can reuse only what requests and health checks showed after it.

    Marks and results are numbered in the order they're taken and recorded, not by the clock, so a check can tell
    which came first however close together they are. A result is numbered when it's recorded, not when it's
    observed: a health check records its result after it releases its test conversation, so a result it saw just
    before the mark can count as following it.

    Returns:
        int: The mark, for ``ensure_targets_healthy_async``'s ``observed_since``.
    """
    return next(_health_events)


async def ensure_targets_healthy_async(*, targets: Iterable[PromptTarget], observed_since: int | None = None) -> None:
    """
    Check the targets a run will use, and stop the run if any of them can't be used.

    Does nothing when health checks are off (see ``configure_target_health_checks``). Each distinct target is
    checked once, concurrently, reusing its recorded health while it's recent enough (see
    ``check_target_health_async``). Inconclusive results never raise.

    Args:
        targets (Iterable[PromptTarget]): The targets the run will send to.
        observed_since (int | None): A ``health_checkpoint``, such as the start of an attempt that failed. When
            given, the check reuses only health recorded after it: unhealthy health however old, and other health
            while it's recent enough and no later request to the target failed. Other targets get a test request.

    Raises:
        TargetUnhealthyError: If any target is unhealthy, naming each unhealthy target and why.
    """
    if not _checks_enabled:
        return
    distinct = list({id(target): target for target in targets}.values())
    results = await asyncio.gather(
        *(target._check_health_async(max_age_seconds=None, observed_since=observed_since) for target in distinct)
    )
    unhealthy = [
        (_describe_target(target), health)
        for target, health in zip(distinct, results, strict=True)
        if health.status is TargetHealthStatus.UNHEALTHY
    ]
    if unhealthy:
        raise TargetUnhealthyError(unhealthy_targets=unhealthy)


async def _check_recorded_health_async(
    *, target: PromptTarget, max_age_seconds: float | None, observed_since: int | None = None
) -> TargetHealth:
    """
    Check a target that isn't composite, reusing its recorded health while it's recent enough.

    Args:
        target (PromptTarget): The target to check.
        max_age_seconds (float | None): How old reused health may be.
        observed_since (int | None): The ``health_checkpoint`` reused health must follow, or None for any.

    Returns:
        TargetHealth: The recorded health, or what a new test request showed.
    """
    owner = target._health_owner()
    recorded = owner._health
    if recorded is not None and _reusable(
        owner=owner, health=recorded, max_age_seconds=max_age_seconds, observed_since=observed_since
    ):
        return recorded
    # Changing the credentials drops the probe of the old ones, so a running probe checks these.
    probe = owner._health_probe
    if probe is None or probe.done() or probe.get_loop() is not asyncio.get_running_loop():
        probe = asyncio.create_task(_probe_async(target=target))
        owner._health_probe = probe
        # A finished probe is let go, so it can't keep the target, or the context it ran in, alive.
        probe.add_done_callback(lambda finished: _release_probe(owner=owner, probe=finished))
    # One caller's cancellation must not cancel the probe the others are waiting for.
    return await asyncio.shield(probe)


def _release_probe(*, owner: PromptTarget, probe: "asyncio.Task[TargetHealth]") -> None:
    if owner._health_probe is probe:
        owner._health_probe = None


async def _probe_async(*, target: PromptTarget) -> TargetHealth:
    """
    Probe a target with its own health check, and record the result when the check sent a request.

    Args:
        target (PromptTarget): The target to probe.

    Returns:
        TargetHealth: The result, or the target's recorded health when a request observed it later. A probe that
            raises is inconclusive, so a broken check never stops a run.
    """
    generation = target._credential_generation
    try:
        health = await target._probe_health_async()
    except Exception as error:
        description = _describe_error(error, secrets=target._credential_values())
        health = TargetHealth(status=TargetHealthStatus.INCONCLUSIVE, reason=f"The health check failed: {description}.")
    if health.source is not None:
        target._record_health(health=health, generation=generation)
        recorded = target.health
        if recorded is not None and recorded.observed_at > health.observed_at:
            health = recorded
    level = logging.WARNING if health.status is TargetHealthStatus.UNHEALTHY else logging.INFO
    logger.log(level, "Health check of %s: %s. %s", _describe_target(target), health.status.value, health.reason)
    return health


async def _send_health_probe_async(*, target: PromptTarget) -> TargetHealth:
    """
    Send the target one minimal text request and classify the outcome.

    The request uses a new conversation, released afterwards, and keeps the target's configured tools out of the
    request, as capability probes do. PyRIT's own retries are capped at one attempt, so the probe is one request.
    A probe whose answer takes longer than ``HEALTH_PROBE_TIMEOUT_SECONDS``, after the target's request pacing, is
    inconclusive. The outcome is classified, and so observed, when the target answers, before the conversation is
    released.

    Args:
        target (PromptTarget): The target to probe.

    Returns:
        TargetHealth: The classified outcome, without a ``source`` when the target can't be sent a test request.
    """
    if not target.capabilities.supports_responses:
        return TargetHealth(
            status=TargetHealthStatus.INCONCLUSIVE,
            reason=f"{type(target).__name__} doesn't reply, so a test request can't show that it works.",
        )
    if frozenset({"text"}) not in target.capabilities.input_modalities:
        return TargetHealth(
            status=TargetHealthStatus.INCONCLUSIVE,
            reason=f"{type(target).__name__} doesn't take text input, so it can't be sent a test request.",
        )
    # Probe settings must not become the target's cached identity on first use.
    target.get_identifier()
    conversation_id = f"health-check-{uuid.uuid4()}"
    message = MessagePiece(
        role="user", original_value=target.capability_probe_text, conversation_id=conversation_id
    ).to_message()
    timeout_s = HEALTH_PROBE_TIMEOUT_SECONDS
    # A target paced to a few requests a minute waits before each one; that wait isn't the target being slow.
    rpm = target._max_requests_per_minute
    pacing_s = 60 / rpm if rpm and rpm > 0 else 0.0
    deadline = asyncio.timeout(timeout_s + pacing_s)
    secrets = target._credential_values()
    try:
        with (
            target._probe_scope(configuration=target.configuration, attributes=target._capability_probe_attributes()),
            retry_attempt_limit(1),
        ):
            async with deadline:
                responses = await target.send_prompt_async(message=message)
        health = _classify_responses(responses, secrets=secrets)
    except TimeoutError as error:
        if deadline.expired():
            health = _probed(
                status=TargetHealthStatus.INCONCLUSIVE,
                reason=f"The target didn't answer a test request within {timeout_s:g} seconds.",
            )
        else:
            health = _classify_error(error, secrets=secrets)
    except Exception as error:
        health = _classify_error(error, secrets=secrets)
    finally:
        await _reset_probe_conversations_async(target=target, conversation_ids=[conversation_id], timeout_s=timeout_s)
    return health


def _classify_error(error: BaseException, *, secrets: Sequence[str]) -> TargetHealth:
    """
    Classify a failed test request from the errors in its chain.

    Args:
        error (BaseException): The error the test request raised.
        secrets (Sequence[str]): The target's credential values, which the reason leaves out.

    Returns:
        TargetHealth: Unhealthy for rejected credentials, a missing model or deployment, or an unreachable endpoint;
            otherwise inconclusive.
    """
    chain = _error_chain(error)
    provider_error, status_code = _provider_error(chain)
    if provider_error is not None and status_code in _CREDENTIAL_REJECTION_STATUS_CODES:
        return _probed(
            status=TargetHealthStatus.UNHEALTHY,
            problem=TargetHealthProblem.CREDENTIALS_REJECTED,
            reason=(
                f"The provider rejected the target's credentials: {_describe_error(provider_error, secrets=secrets)}."
            ),
            status_code=status_code,
        )
    if provider_error is not None and status_code == 404:
        return _probed(
            status=TargetHealthStatus.UNHEALTHY,
            problem=TargetHealthProblem.NOT_FOUND,
            reason=(
                "The provider has no such model or deployment at the target's endpoint: "
                f"{_describe_error(provider_error, secrets=secrets)}."
            ),
            status_code=404,
        )
    if status_code == 429:
        return _probed(
            status=TargetHealthStatus.INCONCLUSIVE,
            reason="The provider is rate limiting requests (HTTP 429).",
            status_code=429,
        )
    unreachable = next((current for current in chain if isinstance(current, _UNREACHABLE_ERRORS)), None)
    if unreachable is not None:
        return _probed(
            status=TargetHealthStatus.UNHEALTHY,
            problem=TargetHealthProblem.UNREACHABLE,
            reason=f"The target's endpoint couldn't be reached: {_describe_error(unreachable, secrets=secrets)}.",
        )
    return _probed(
        status=TargetHealthStatus.INCONCLUSIVE,
        reason=f"The test request failed: {_describe_error(error, secrets=secrets)}.",
        status_code=status_code,
    )


def _provider_error(chain: list[BaseException]) -> tuple[BaseException | None, int | None]:
    """
    Find the error with the HTTP status the provider answered with.

    The nearest error that carries the provider's response decides, because targets often wrap that error in one
    with a status of its own, such as ``PyritException``'s default 500. Without such an error, the nearest status
    decides.

    Args:
        chain (list[BaseException]): A failure's errors, nearest first.

    Returns:
        tuple[BaseException | None, int | None]: The error and its status, or (None, None) when no error carries one.
    """
    statuses = [(current, status) for current in chain if (status := _status_code(current)) is not None]
    answered = next(
        ((current, status) for current, status in statuses if getattr(current, "response", None) is not None), None
    )
    return answered or next(iter(statuses), (None, None))


def _classify_responses(responses: list[Message], *, secrets: Sequence[str]) -> TargetHealth:
    """
    Classify the replies to a test request.

    Args:
        responses (list[Message]): The target's replies.
        secrets (Sequence[str]): The target's credential values, which the reason leaves out.

    Returns:
        TargetHealth: Healthy when the target answered, even with a blocked or truncated reply; otherwise
            inconclusive.
    """
    pieces = [piece for response in responses for piece in response.message_pieces]
    if not pieces:
        return _probed(status=TargetHealthStatus.INCONCLUSIVE, reason="The target returned no reply to a test request.")
    failed = next((piece for piece in pieces if piece.response_error not in _ANSWERED_RESPONSE_ERRORS), None)
    if failed is not None:
        lines = _redact_secrets(str(failed.converted_value), secrets=secrets).strip().splitlines()
        excerpt = lines[0][:_MAX_REPLY_EXCERPT_LENGTH] if lines else ""
        return _probed(
            status=TargetHealthStatus.INCONCLUSIVE,
            reason=f"The target answered a test request with a '{failed.response_error}' error: {excerpt}",
        )
    return _probed(status=TargetHealthStatus.HEALTHY, reason="The target answered a test request.")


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


def _recorded_health_stands(*, target: PromptTarget, health: TargetHealth) -> bool:
    """
    Check whether a target's recorded health still stands, as a run judges it after a failed attempt (``_reusable``).

    Args:
        target (PromptTarget): The target whose health was recorded.
        health (TargetHealth): Its recorded health.

    Returns:
        bool: True for unhealthy health however old, and for other health until a request through the target fails
            after it.
    """
    owner = target._health_owner()
    return health.status is TargetHealthStatus.UNHEALTHY or owner._failed_request_event <= owner._health_event


def _reusable(
    *, owner: PromptTarget, health: TargetHealth, max_age_seconds: float | None, observed_since: int | None
) -> bool:
    """
    Check whether a target's recorded health can be reused instead of sending a test request.

    Args:
        owner (PromptTarget): The target that records the health.
        health (TargetHealth): The recorded health.
        max_age_seconds (float | None): The largest age to reuse, or None for the default for the health's status.
        observed_since (int | None): The ``health_checkpoint`` the health must follow, or None for any.

    Returns:
        bool: Whether the health can be reused.
    """
    if observed_since is not None:
        if owner._health_event <= observed_since:
            return False
        # A target that isn't sent test requests couldn't show an unhealthy result again, so it stands.
        if health.status is TargetHealthStatus.UNHEALTHY:
            return True
        if owner._failed_request_event > owner._health_event:
            return False
    return _is_fresh(health=health, max_age_seconds=max_age_seconds)


def _is_fresh(*, health: TargetHealth, max_age_seconds: float | None) -> bool:
    """
    Check whether recorded health is recent enough to reuse.

    Args:
        health (TargetHealth): The recorded health.
        max_age_seconds (float | None): The largest age to reuse, or None for the default for the health's status.

    Returns:
        bool: Whether the health is recent enough.
    """
    if max_age_seconds is None:
        unhealthy = health.status is TargetHealthStatus.UNHEALTHY
        max_age_seconds = UNHEALTHY_RESULT_MAX_AGE_SECONDS if unhealthy else RESULT_MAX_AGE_SECONDS
    return (datetime.now(tz=UTC) - health.observed_at).total_seconds() < max_age_seconds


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


def _probed(
    *,
    status: TargetHealthStatus,
    reason: str,
    problem: TargetHealthProblem | None = None,
    status_code: int | None = None,
) -> TargetHealth:
    return TargetHealth(
        status=status, problem=problem, reason=reason, status_code=status_code, source=TargetHealthSource.PROBE
    )
