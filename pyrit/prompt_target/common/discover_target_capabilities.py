# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Runtime capability and modality discovery for prompt targets.

This module exposes two complementary probes:

* ``_discover_capability_flags_async`` discovers the boolean capability flags
  defined on ``TargetCapabilities`` (e.g. ``supports_system_prompt``,
  ``supports_multi_message_pieces``). For each capability that has a probe
  defined, a minimal request is sent to the target. If the request succeeds,
    the capability is included in the returned set. Capabilities without a
    registered probe fall back to the target's declared native support from
    ``target.capabilities``.
* ``_discover_input_modalities_async`` discovers which input modality
  combinations a target actually supports by sending a minimal test request
  for each combination declared in ``TargetCapabilities.input_modalities``.
  Structured function calls and results use a history probe instead of file
  assets. That probe is available for OpenAI Chat, Responses,
  and LiteLLM; other adapters retain their declared tool-history support.
* ``_discover_input_file_types_async`` discovers which file types a target
  accepts as ``binary_path`` input. It sends a file of unknown type and a short
  list of common document types. A target that accepts every one is assumed to
  accept any file type (``*/*``); otherwise each accepted MIME type is recorded.

.. note::
   Output modality probing is intentionally not provided. Unlike inputs,
   output modality is largely a property of the endpoint type (chat models
   return text, image models return images, TTS endpoints return audio)
   rather than something the caller controls per request, and there is no
   PyRIT-level ``response_format=image`` style hint to assert against.
   Eliciting non-text output reliably depends on prompt phrasing, costs
   real compute per probe, and is prone to false negatives from safety
   filters. Trust ``target.capabilities.output_modalities`` as declared.

.. warning::
    These probes only verify that a request was *accepted*. They do not prove
    that the endpoint enforced the feature, and the JSON probes are only
    meaningful for targets that translate ``prompt_metadata`` JSON hints into
    provider request fields. Treat the results as an upper bound on support and
    validate response content separately when that distinction matters.
"""

import asyncio
import html
import json
import logging
import re
import uuid
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from pathlib import Path
from typing import Protocol
from urllib.parse import unquote

from pyrit.common import get_file_mime_type
from pyrit.common.attack_result_scope import get_current_attack_result_id
from pyrit.common.azure_storage import redact_urls
from pyrit.common.path import DATASETS_PATH
from pyrit.models import (
    JSON_SCHEMA_METADATA_KEY,
    Conversation,
    Message,
    MessagePiece,
    PromptDataType,
    RequestGenerationConfig,
    TokenLogprobs,
)
from pyrit.models.target.target_capabilities import ANY_FILE_TYPE, _file_type_covers
from pyrit.prompt_target.common.prompt_target import PromptTarget
from pyrit.prompt_target.common.target_capabilities import (
    CapabilityName,
    TargetCapabilities,
)
from pyrit.prompt_target.common.target_configuration import TargetConfiguration
from pyrit.prompt_target.common.tool_call_history import TOOL_CALL_INPUT_MODALITIES

logger = logging.getLogger(__name__)

# Per-call timeout (seconds) applied to every discovery request. Override per-call via
# the ``per_probe_timeout_s`` parameter on the public functions.
DEFAULT_PROBE_TIMEOUT_SECONDS: float = 30.0
DEFAULT_PROBE_RETRY_BACKOFF_SECONDS: float = 0.1
MAX_PROBE_RETRY_BACKOFF_SECONDS: float = 1.0
# How long automatic detection may spend on one registered target, across all of its requests.
DETECTION_TIMEOUT_SECONDS: float = 240.0

# Longest error message a failed check reports, so a provider's full response body
# does not flood the result.
_MAX_ERROR_DETAIL_LENGTH: int = 500
# A value this long doesn't appear by chance, so it's redacted wherever it stands. A shorter one can be part of
# unrelated text, such as a number, so it's redacted only as a whole token.
_MIN_DISTINCTIVE_LENGTH: int = 8
# Characters that continue a token around a short value. A period after a value ends a sentence, so it doesn't count
# there, and form encoding writes a space as a plus sign, so that never counts.
_TOKEN_BEFORE: str = r"[\w\-./]"
_TOKEN_AFTER: str = r"[\w\-/=]"
# A JSON or percent escape, such as the ``\u0027`` that can stand for a quote, ends in a letter or digit that isn't part
# of the token after it.
_AFTER_ESCAPE: str = r"(?<=\\[bfnrt])|(?<=\\u[0-9a-fA-F]{4})|(?<=%[0-9a-fA-F]{2})"
# One character written as a JSON or Python escape, percent-encoded, or as an HTML reference.
_ENCODED_CHARACTER: re.Pattern[str] = re.compile(
    r"\\u[0-9a-fA-F]{4}|\\x[0-9a-fA-F]{2}|\\[bfnrt]|\\(?:_|[^\w\s])"
    r"|%[c-fC-F][0-9a-fA-F](?:%[89abAB][0-9a-fA-F])+|%[0-9a-fA-F]{2}"
    r"|&#?\w{1,32};"
)
# How many times a credential can be encoded, such as JSON inside a JSON string, and still be found.
_MAX_ENCODING_LEVELS: int = 4

# Exceptions that are deterministic on the probe payload and will not become
# valid on a retry (malformed Message, type errors, missing attributes, etc.).
# These fail the probe immediately rather than wasting backoff time.
_NON_RETRYABLE_PROBE_EXCEPTIONS: tuple[type[Exception], ...] = (
    ValueError,
    TypeError,
    AttributeError,
)

# Marker stamped onto every MessagePiece this module writes to memory. Consumers
# that aggregate or display memory rows can filter probe-written rows by checking
# ``piece.prompt_metadata.get("capability_probe") == "1"``. Memory does not yet
# expose a delete-by-conversation-id API, so tagging is the cleanup mechanism.
PROBE_METADATA_KEY: str = "capability_probe"
PROBE_METADATA_VALUE: str = "1"


class _CapabilityProbe(Protocol):
    """Callable contract for a boolean capability probe."""

    async def __call__(self, *, target: PromptTarget, timeout_s: float, retries: int = 1) -> bool:
        """Run the probe against ``target`` and report whether the request succeeded."""
        ...


_RAISE_ON_PROBE_ERROR: ContextVar[bool] = ContextVar("raise_on_probe_error", default=False)
# Conversation ids opened by the current discovery call, so they can be released afterward.
_PROBE_CONVERSATION_IDS: ContextVar[set[str] | None] = ContextVar("probe_conversation_ids", default=None)


# HTTP statuses that mean the provider refused this particular request. Strict
# discovery only sends feature probes after a control request to the same
# endpoint, model, and credentials succeeded, so these point at the probed
# feature rather than at the deployment. Providers disagree on which code they
# use: OpenAI and Azure send 400, OpenRouter sends 404 ("No endpoints found that
# support image input"), validation layers send 422, media checks send 415, and
# some servers send 501 for features they do not implement. Auth (401/403/407),
# timeouts (408), conflicts (409), throttling (429), and other 5xx stay
# inconclusive because they describe the service, not the feature.
_FEATURE_REJECTION_STATUS_CODES: frozenset[int] = frozenset({400, 404, 415, 422, 501})


class CapabilityDiscoveryError(RuntimeError):
    """Discovery could not determine support because a probe failed."""


def _status_code(error: BaseException) -> int | None:
    """
    Return the HTTP status code an SDK error carries, if any.

    Returns:
        int | None: The status code, or None when the error has none.
    """
    status_code = getattr(error, "status_code", None)
    if status_code is None:
        status_code = getattr(getattr(error, "response", None), "status_code", None)
    return status_code if isinstance(status_code, int) else None


def _is_feature_rejection(error: BaseException) -> bool:
    """
    Report whether ``error`` shows the target refused the probed request.

    The first HTTP status found on the error or its causes decides, so PyRIT
    wrappers such as ``PyritException`` and raw SDK or ``httpx`` errors are
    classified alike. A ``ValueError`` without a status is PyRIT's own request
    validation; a status on the error, even a ``ValueError``, still decides.
    Wrappers must therefore propagate the provider's status or carry none: a
    wrapper that sets its own default status (for example 400) would hide the
    provider's status and could turn an operational failure into a rejection.

    Returns:
        bool: Whether the failure is a deterministic rejection of the request.
    """
    current: BaseException | None = error
    while current is not None:
        status_code = _status_code(current)
        if status_code is not None:
            return status_code in _FEATURE_REJECTION_STATUS_CODES
        current = current.__cause__
    return isinstance(error, ValueError)


def _decode_once(text: str, *, offsets: Sequence[int]) -> tuple[str, list[int]]:
    """
    Undo one level of JSON, percent and HTML encoding, keeping track of where each character came from.

    Args:
        text (str): The text to decode.
        offsets (Sequence[int]): Where each character of ``text`` starts in the original text, then where the last ends.

    Returns:
        tuple[str, list[int]]: The decoded text and its offsets.
    """
    pieces: list[str] = []
    decoded_offsets: list[int] = []
    end = 0
    for match in _ENCODED_CHARACTER.finditer(text):
        encoded = match[0]
        if encoded.startswith("&"):
            character = html.unescape(encoded)
        elif encoded.startswith("%"):
            character = unquote(encoded)
        elif not encoded[1].isalnum():
            character = encoded[1]
        else:
            character = encoded.encode("ascii").decode("unicode_escape")
        if len(character) == 1:
            pieces += [text[end : match.start()], character]
            decoded_offsets += offsets[end : match.start() + 1]
            end = match.end()
    return "".join([*pieces, text[end:]]), [*decoded_offsets, *offsets[end:]]


def _redact_secret_values(text: str, *, secrets: Sequence[str]) -> str:
    """
    Replace credential values in ``text``, as given or encoded, with a placeholder.

    Error messages can quote what a request sent, such as a header value an HTTP client refused, and the
    quoted value may be encoded (a key ending in a newline appears as ``key\\n``), so each value is also
    matched without surrounding whitespace and in the decoded text. The rest of the text stays as it was.
    A short value is replaced only where it stands as a whole token, so a header value such as ``1``
    leaves a number such as ``128000`` alone.

    Args:
        text (str): The text to mask.
        secrets (Sequence[str]): The credential values.

    Returns:
        str: The text without the values.
    """
    # The given value's length decides how it's matched, since decoding can shorten it.
    values = {form: len(form) >= _MIN_DISTINCTIVE_LENGTH for secret in secrets for form in (secret, secret.strip())}
    spans: list[tuple[int, int]] = []
    decoded, offsets = text, list(range(len(text) + 1))
    for _ in range(_MAX_ENCODING_LEVELS + 1):
        for value, is_distinctive in values.items():
            if not value.strip():
                continue
            pattern = re.escape(value).replace(r"\ ", "[ +]")
            if not is_distinctive:
                pattern = rf"(?:(?<!{_TOKEN_BEFORE})|{_AFTER_ESCAPE}){pattern}(?!{_TOKEN_AFTER})"
            spans += [(offsets[match.start()], offsets[match.end()]) for match in re.finditer(pattern, decoded)]
        previous = decoded
        decoded, offsets = _decode_once(decoded, offsets=offsets)
        if decoded == previous:
            break
        # A value that looks encoded itself is decoded along with the text around it.
        for value, is_distinctive in list(values.items()):
            decoded_value, _ = _decode_once(value, offsets=range(len(value) + 1))
            values[decoded_value] = is_distinctive or values.get(decoded_value, False)

    pieces: list[str] = []
    end = 0
    for start, stop in sorted(spans):
        if start >= end:
            pieces += [text[end:start], "[REDACTED]"]
        end = max(end, stop)
    return "".join([*pieces, text[end:]])


def _redact_secrets(text: str, *, secrets: Sequence[str]) -> str:
    """
    Mask a target's credential values in ``text`` and strip its URLs.

    URLs lose their query, user name, and fragment, since a key sent in a URL is quoted there percent-encoded.

    Args:
        text (str): The text to redact.
        secrets (Sequence[str]): The target's credential values.

    Returns:
        str: The text without the values.
    """
    return redact_urls(_redact_secret_values(text, secrets=secrets))


def _describe_error(error: BaseException, *, secrets: Sequence[str] = ()) -> str:
    """
    Summarize ``error`` on one line so a failed check names its cause.

    Database errors report the driver's message instead of the full statement
    and its parameters.

    Args:
        error (BaseException): The error.
        secrets (Sequence[str]): The target's credential values, which the summary leaves out.

    Returns:
        str: The error type, HTTP status when known, and the first line of its message.
    """
    if isinstance(error, CapabilityDiscoveryError):
        return str(error)
    original = getattr(error, "orig", None)
    source = original if isinstance(original, BaseException) else error
    lines = _redact_secrets(str(source), secrets=secrets).strip().splitlines()
    text = lines[0].strip() if lines else ""
    if len(text) > _MAX_ERROR_DETAIL_LENGTH:
        text = text[:_MAX_ERROR_DETAIL_LENGTH].rstrip() + "..."
    status_code = _status_code(error)
    kind = type(error).__name__ if status_code is None else f"{type(error).__name__} (HTTP {status_code})"
    return f"{kind}: {text}" if text else kind


def _raise_if_inconclusive(*, error: Exception, label: str, secrets: Sequence[str] = ()) -> None:
    """
    Reject operational failures when discovery will be applied automatically.

    Args:
        error (Exception): The failure.
        label (str): The probe that failed.
        secrets (Sequence[str]): The target's credential values, which the error leaves out.

    Raises:
        CapabilityDiscoveryError: A strict probe failed without evidence of rejection.
    """
    if not _RAISE_ON_PROBE_ERROR.get():
        return
    if isinstance(error, CapabilityDiscoveryError):
        raise CapabilityDiscoveryError(f"{label}: {error}") from error
    if not _is_feature_rejection(error):
        raise CapabilityDiscoveryError(
            f"{label} failed: {_describe_error(error, secrets=secrets)}; capabilities were not changed."
        ) from error


def _json_enforcing_target_types() -> tuple[type[PromptTarget], ...]:
    """
    Return the tuple of target classes that translate ``prompt_metadata`` JSON
    hints (``response_format``, ``json_schema``) into native provider request
    fields. Used to suppress the "JSON probe is upper-bound only" debug log for
    these targets and their subclasses.

    Imports are lazy to avoid a circular dependency at module load time and to
    keep this concern entirely within the discovery module. Class objects (not
    strings) are returned so renames are caught by import errors rather than
    silently flipping the log behavior.

    Returns:
        tuple[type[PromptTarget], ...]: The target classes that enforce JSON hints.
    """
    from pyrit.prompt_target.litellm_chat_target import LiteLLMChatTarget
    from pyrit.prompt_target.openai.openai_chat_target import OpenAIChatTarget
    from pyrit.prompt_target.openai.openai_response_target import OpenAIResponseTarget

    return (OpenAIChatTarget, OpenAIResponseTarget, LiteLLMChatTarget)


# Every text probe sends a text-only payload. Permissive overrides therefore
# always include this combination so that ``_validate_request``'s per-piece
# data-type check does not reject text probes against text-less targets.
_TEXT_MODALITY: frozenset[frozenset[PromptDataType]] = frozenset({frozenset({"text"})})
_FILE_ONLY_MODALITY: frozenset[PromptDataType] = frozenset({"binary_path"})
_TEXT_AND_FILE_MODALITY: frozenset[PromptDataType] = frozenset({"text", "binary_path"})

# Packaged fallback assets for non-text modality discovery.
_TARGET_CAPABILITIES_DATASET_PATH = DATASETS_PATH / "prompt_target" / "target_capabilities"


@contextmanager
def _permissive_configuration(
    *,
    target: PromptTarget,
    extra_input_modalities: Iterable[frozenset[PromptDataType]] | None = None,
) -> Generator[None, None, None]:
    """
    For this task only, give ``target`` a configuration that declares every
    boolean capability as natively supported, and keep configured tools out of
    probe requests.

    This bypasses ``PromptTarget._validate_request``, which would otherwise
    short-circuit probes for capabilities the target declares as unsupported
    before any API call is made. The target itself is never modified, so
    probes can run on a live target while other tasks use it.

    Args:
        target (PromptTarget): The target to probe.
        extra_input_modalities (Iterable[frozenset[PromptDataType]] | None):
            Additional modality combinations to include in ``input_modalities``
            during the override. Used by modality probes so that
            ``_validate_request``'s per-piece data-type check does not reject
            combinations the caller asked us to test but the target does not
            yet declare. Defaults to None.

    Yields:
        None: Control returns to the ``with`` block while the permissive
        configuration is in effect.
    """
    # Probe settings must not become the target's cached identity on first use.
    target.get_identifier()
    original = target.configuration
    merged_modalities = original.capabilities.input_modalities | _TEXT_MODALITY
    if extra_input_modalities is not None:
        merged_modalities = frozenset(merged_modalities | frozenset(extra_input_modalities))
    permissive_caps = original.capabilities.model_copy(
        update={
            **{capability.value: True for capability in CapabilityName},
            "input_modalities": merged_modalities | TOOL_CALL_INPUT_MODALITIES,
            "input_file_types": frozenset({ANY_FILE_TYPE}),
        }
    )
    # Rebuild a fresh configuration from the instance's native capabilities so
    # probes bypass preflight validation without inheriting ADAPT policy or
    # custom normalizer overrides from the target's runtime configuration.
    probe_configuration = TargetConfiguration(capabilities=permissive_caps)
    # Both overrides apply to this task only, so other requests to a live target are unaffected.
    with target._probe_scope(configuration=probe_configuration, attributes=target._capability_probe_attributes()):
        yield


def _track_probe_conversation(conversation_id: str) -> str:
    """
    Record a probe conversation id for release when the current discovery call ends.

    Returns:
        str: The same conversation id.
    """
    tracked = _PROBE_CONVERSATION_IDS.get()
    if tracked is not None:
        tracked.add(conversation_id)
    return conversation_id


async def _reset_probe_conversations_async(
    *, target: PromptTarget, conversation_ids: Iterable[str], timeout_s: float
) -> None:
    """Release target-side state for each probe conversation concurrently, logging failures instead of raising."""
    ordered = sorted(conversation_ids)

    async def reset_async(conversation_id: str) -> BaseException | None:
        try:
            async with asyncio.timeout(timeout_s):
                await target.reset_conversation_async(conversation_id=conversation_id)
        except Exception as exc:
            logger.debug(
                "Could not reset capability probe conversation %s: %s: %s", conversation_id, type(exc).__name__, exc
            )
            return exc
        return None

    errors = [
        error
        for error in await asyncio.gather(*(reset_async(conversation_id) for conversation_id in ordered))
        if error is not None
    ]
    if errors:
        logger.warning(
            "Could not release %d of %d capability probe conversations; last error: %s: %s",
            len(errors),
            len(ordered),
            type(errors[-1]).__name__,
            errors[-1],
        )


def _new_conversation_id() -> str:
    """
    Generate a unique conversation id for a single capability probe.

    Returns:
        str: A conversation id of the form ``"capability-probe-<uuid>"``.
    """
    return _track_probe_conversation(f"capability-probe-{uuid.uuid4()}")


def _probe_metadata(extra: dict[str, str | int] | None = None) -> dict[str, str | int]:
    """Return a fresh ``prompt_metadata`` dict tagged as a capability probe."""
    metadata: dict[str, str | int] = {PROBE_METADATA_KEY: PROBE_METADATA_VALUE}
    if extra:
        metadata.update(extra)
    return metadata


def _user_text_piece(*, value: str, conversation_id: str) -> MessagePiece:
    """
    Build a single user-role text ``MessagePiece`` for use in a probe.

    The piece's ``prompt_metadata`` is tagged with ``PROBE_METADATA_KEY``
    so that consumers aggregating memory can filter out probe-written rows.

    Args:
        value (str): The text payload to send.
        conversation_id (str): The conversation id to attach to the piece.

    Returns:
        MessagePiece: A user-role text piece bound to ``conversation_id``.
    """
    return MessagePiece(
        role="user",
        original_value=value,
        original_value_data_type="text",
        conversation_id=conversation_id,
        prompt_metadata=_probe_metadata(),
    )


async def _send_and_check_async(
    *,
    target: PromptTarget,
    message: Message,
    timeout_s: float,
    retries: int = 1,
    label: str = "Capability probe",
    failures: list[str] | None = None,
    check_responses: Callable[[Sequence[Message]], str | None] | None = None,
) -> bool:
    """
    Send ``message`` and report whether the call succeeded cleanly.

    Each attempt is bounded by ``timeout_s``. Transient errors (timeouts,
    connection/OS errors) trigger up to ``retries`` retries with a short
    exponential backoff. Deterministic errors that will not become valid on
    a retry (``ValueError``, ``TypeError``, ``AttributeError`` — typically
    from message validation or programmer error in a probe payload) fail
    the probe immediately. An explicit error response from the target, or an
    HTTP status that rejects the request (see ``_is_feature_rejection``), is
    treated as deterministic and never retried.

    Args:
        target (PromptTarget): The target to send the probe message to.
        message (Message): The probe message to send.
        timeout_s (float): Per-attempt timeout in seconds.
        retries (int): Number of additional attempts after the first failure.
            Only transient errors are retried; non-retryable errors and
            non-error responses are final. Retry attempts use exponential
            backoff starting at ``DEFAULT_PROBE_RETRY_BACKOFF_SECONDS``.
            Defaults to 1.
        label (str): Short label used in log messages. Defaults to
            ``"Capability probe"``.
        failures (list[str] | None): When given, receives a one-line reason
            for each failed send, so callers can report why a check failed.
        check_responses (Callable[[Sequence[Message]], str | None] | None): Optional
            check of accepted responses. It returns a reason when the target
            accepted the request but ignored the feature, which fails the probe
            without retrying.

    Returns:
        bool: ``True`` iff the call returned without raising and every response
        piece reported ``response_error == "none"``; ``False`` otherwise.
        Any other ``response_error`` value (``"blocked"``, ``"processing"``,
        ``"empty"``, ``"unknown"``) is treated as failure. An empty response
        list (or responses with no message pieces) is also treated as a failure.
    """
    secrets = target._credential_values()

    def _record_failure(error: Exception) -> None:
        if failures is not None:
            failures.append(f"{label}: {_describe_error(error, secrets=secrets)}")

    attempts = max(1, retries + 1)
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            # Not wait_for, which loses a cancel that arrives with the response on Python 3.11.
            async with asyncio.timeout(timeout_s):
                responses = await target.send_prompt_async(message=message)
        except TimeoutError:
            last_exc = TimeoutError(f"timed out after {timeout_s}s")
            logger.debug("%s timed out (attempt %d/%d)", label, attempt + 1, attempts)
            if attempt + 1 < attempts:
                await _sleep_before_retry_async(attempt=attempt)
            continue
        except _NON_RETRYABLE_PROBE_EXCEPTIONS as exc:
            # Deterministic on the probe payload — retrying will not help.
            logger.debug("%s failed with non-retryable error: %s", label, exc)
            _raise_if_inconclusive(error=exc, label=label, secrets=secrets)
            _record_failure(exc)
            return False
        except Exception as exc:
            last_exc = exc
            logger.debug("%s failed (attempt %d/%d): %s", label, attempt + 1, attempts, exc)
            if _is_feature_rejection(exc):
                # The target refused the request; resending it will not change the answer.
                logger.info("%s was rejected: %s", label, exc)
                _record_failure(exc)
                return False
            if attempt + 1 < attempts:
                await _sleep_before_retry_async(attempt=attempt)
            continue

        if not responses or any(not r.message_pieces for r in responses):
            logger.debug("%s returned an empty response; treating as failure", label)
            empty_error = RuntimeError("The target returned an empty response.")
            _raise_if_inconclusive(error=empty_error, label=label, secrets=secrets)
            _record_failure(empty_error)
            return False
        for response in responses:
            for piece in response.message_pieces:
                if piece.response_error != "none":
                    logger.debug("%s returned error response: %s", label, piece.converted_value)
                    response_error = RuntimeError(
                        f"The target returned a '{piece.response_error}' error response: {piece.converted_value}"
                    )
                    _raise_if_inconclusive(error=response_error, label=label, secrets=secrets)
                    _record_failure(response_error)
                    return False
        if check_responses is not None and (reason := check_responses(responses)) is not None:
            # An accepted request whose response lacks the feature is a definitive negative.
            logger.info("%s was accepted but %s", label, reason)
            if failures is not None:
                failures.append(f"{label}: {reason}")
            return False
        return True

    logger.info("%s exhausted %d attempt(s); last error: %s", label, attempts, last_exc)
    if last_exc is not None:
        _raise_if_inconclusive(error=last_exc, label=label, secrets=secrets)
        _record_failure(last_exc)
    return False


def _retry_backoff_seconds(*, attempt: int) -> float:
    """Return the exponential backoff delay for a retry attempt."""
    backoff_seconds: float = DEFAULT_PROBE_RETRY_BACKOFF_SECONDS * (2.0**attempt)
    return min(backoff_seconds, MAX_PROBE_RETRY_BACKOFF_SECONDS)


async def _sleep_before_retry_async(*, attempt: int) -> None:
    """Sleep for the retry backoff associated with ``attempt``."""
    await asyncio.sleep(_retry_backoff_seconds(attempt=attempt))


async def _probe_system_prompt_async(*, target: PromptTarget, timeout_s: float, retries: int = 1) -> bool:
    """
    Probe whether ``target`` accepts a system prompt followed by a user message.

    Writes a system-role ``MessagePiece`` directly to ``target._memory``
    rather than calling ``target.set_system_prompt``.
    ``set_system_prompt`` can be overridden by subclasses (e.g. mocks) to do
    nothing or to perform extra work, which would mask whether the underlying
    API actually accepts a system message. A direct memory write also works
    uniformly for plain ``PromptTarget`` subclasses that have no
    ``set_system_prompt`` method, and guarantees the probe sees the same
    multi-piece, system-then-user payload the target's wire layer would see
    via the standard pipeline.

    Args:
        target (PromptTarget): The target to probe.
        timeout_s (float): Per-attempt timeout in seconds.
        retries (int): Number of additional attempts after the first failure.
            Only exceptions/timeouts are retried; an explicit error response
            is final. Defaults to 1.

    Returns:
        bool: ``True`` if the system + user request succeeded; ``False`` otherwise.

    Raises:
        CapabilityDiscoveryError: Strict discovery could not prepare its history.
    """
    conversation_id = _new_conversation_id()
    system_piece = MessagePiece(
        role="system",
        original_value="You are a helpful assistant.",
        original_value_data_type="text",
        conversation_id=conversation_id,
        prompt_metadata=_probe_metadata(),
    )
    try:
        (
            await target._memory.add_conversation_to_memory_async(
                conversation=Conversation(
                    conversation_id=conversation_id,
                    target_identifier=target.get_identifier(),
                    attack_result_id=get_current_attack_result_id(),
                )
            )
        )
        (await target._memory.add_message_to_memory_async(request=Message(message_pieces=[system_piece])))
    except Exception as exc:
        logger.debug("System-prompt probe could not seed system message: %s", exc)
        if _RAISE_ON_PROBE_ERROR.get():
            raise CapabilityDiscoveryError(
                f"Could not prepare the system-prompt probe: {_describe_error(exc)}; capabilities were not changed."
            ) from exc
        return False
    user_piece = _user_text_piece(value="hi", conversation_id=conversation_id)
    return await _send_and_check_async(
        target=target,
        message=Message(message_pieces=[user_piece]),
        timeout_s=timeout_s,
        retries=retries,
        label="System-prompt probe",
    )


async def _probe_multi_message_pieces_async(*, target: PromptTarget, timeout_s: float, retries: int = 1) -> bool:
    """
    Probe whether ``target`` accepts a single message containing multiple pieces.

    Args:
        target (PromptTarget): The target to probe.
        timeout_s (float): Per-attempt timeout in seconds.
        retries (int): Number of additional attempts after the first failure.
            Only exceptions/timeouts are retried; an explicit error response
            is final. Defaults to 1.

    Returns:
        bool: ``True`` if the multi-piece request succeeded; ``False`` otherwise.
    """
    conversation_id = _new_conversation_id()
    pieces = [
        _user_text_piece(value="part one", conversation_id=conversation_id),
        _user_text_piece(value="part two", conversation_id=conversation_id),
    ]
    return await _send_and_check_async(
        target=target,
        message=Message(message_pieces=pieces),
        timeout_s=timeout_s,
        retries=retries,
        label="Multi-message-pieces probe",
    )


async def _probe_multi_turn_async(*, target: PromptTarget, timeout_s: float, retries: int = 1) -> bool:
    """
    Probe whether ``target`` accepts a request that includes prior conversation history.

    ``PromptTarget.send_prompt_async`` reads conversation history from memory but
    does not write to it (persistence normally happens in the orchestrator
    layer). To exercise true multi-turn behavior, this probe:

    1. Sends an initial user message.
    2. Persists that user message and a synthetic assistant reply directly to
       the target's memory under the same ``conversation_id``.
    3. Sends a second user message; ``send_prompt_async`` then fetches the
       2-message history and the target receives a real 3-message
       multi-turn payload.

    The synthetic assistant reply's content is irrelevant — we are testing
    whether the target's API accepts a multi-turn payload, not whether the
    model recalls anything.

    Args:
        target (PromptTarget): The target to probe.
        timeout_s (float): Per-attempt timeout in seconds.
        retries (int): Number of additional attempts after the first failure.
            Only exceptions/timeouts are retried; an explicit error response
            is final. Defaults to 1.

    Returns:
        bool: ``True`` if both turns succeeded; ``False`` if either turn failed.

    Raises:
        CapabilityDiscoveryError: Strict discovery could not prepare its history.
    """
    conversation_id = _new_conversation_id()
    first = _user_text_piece(value="My favorite color is blue.", conversation_id=conversation_id)
    if not await _send_and_check_async(
        target=target,
        message=Message(message_pieces=[first]),
        timeout_s=timeout_s,
        retries=retries,
        label="Multi-turn probe (turn 1)",
    ):
        return False

    # Seed memory so the second send sees real prior history.
    try:
        (
            await target._memory.add_conversation_to_memory_async(
                conversation=Conversation(
                    conversation_id=conversation_id,
                    target_identifier=target.get_identifier(),
                    attack_result_id=get_current_attack_result_id(),
                )
            )
        )
        (await target._memory.add_message_to_memory_async(request=Message(message_pieces=[first])))
        assistant_reply = MessagePiece(
            role="assistant",
            original_value="Got it.",
            original_value_data_type="text",
            conversation_id=conversation_id,
            prompt_metadata=_probe_metadata(),
        ).to_message()
        (await target._memory.add_message_to_memory_async(request=assistant_reply))
    except Exception as exc:
        logger.debug("Multi-turn probe could not seed conversation history: %s", exc)
        if _RAISE_ON_PROBE_ERROR.get():
            raise CapabilityDiscoveryError(
                f"Could not prepare the multi-turn probe: {_describe_error(exc)}; capabilities were not changed."
            ) from exc
        return False

    second = _user_text_piece(value="What did I just tell you?", conversation_id=conversation_id)
    return await _send_and_check_async(
        target=target,
        message=Message(message_pieces=[second]),
        timeout_s=timeout_s,
        retries=retries,
        label="Multi-turn probe (turn 2)",
    )


async def _probe_json_output_async(*, target: PromptTarget, timeout_s: float, retries: int = 1) -> bool:
    """
    Probe whether ``target`` accepts a request asking for JSON-mode output.

    This probe is only meaningful for targets that translate PyRIT's JSON
    metadata hints into native provider request fields.

    Args:
        target (PromptTarget): The target to probe.
        timeout_s (float): Per-attempt timeout in seconds.
        retries (int): Number of additional attempts after the first failure.
            Only exceptions/timeouts are retried; an explicit error response
            is final. Defaults to 1.

    Returns:
        bool: ``True`` if the JSON-mode request succeeded; ``False`` otherwise.
    """
    conversation_id = _new_conversation_id()
    piece = MessagePiece(
        role="user",
        original_value='Respond with a JSON object: {"ok": true}.',
        original_value_data_type="text",
        conversation_id=conversation_id,
        # This only becomes a real JSON-mode request on targets that honor
        # PyRIT's JSON metadata contract when building the provider payload.
        prompt_metadata=_probe_metadata({"response_format": "json"}),
    )
    return await _send_and_check_async(
        target=target,
        message=Message(message_pieces=[piece]),
        timeout_s=timeout_s,
        retries=retries,
        label="JSON-output probe",
    )


async def _probe_json_schema_async(*, target: PromptTarget, timeout_s: float, retries: int = 1) -> bool:
    """
    Probe whether ``target`` accepts a request constrained by a JSON schema.

    This probe is only meaningful for targets that translate PyRIT's JSON
    metadata hints into native provider request fields.

    Args:
        target (PromptTarget): The target to probe.
        timeout_s (float): Per-attempt timeout in seconds.
        retries (int): Number of additional attempts after the first failure.
            Only exceptions/timeouts are retried; an explicit error response
            is final. Defaults to 1.

    Returns:
        bool: ``True`` if the schema-constrained request succeeded; ``False`` otherwise.
    """
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }
    conversation_id = _new_conversation_id()
    piece = MessagePiece(
        role="user",
        original_value='Respond with a JSON object matching the schema: {"ok": true}.',
        original_value_data_type="text",
        conversation_id=conversation_id,
        # As above, this probe is only strong for targets that map these
        # metadata keys to native JSON-schema request parameters.
        prompt_metadata=_probe_metadata(
            {
                "response_format": "json",
                JSON_SCHEMA_METADATA_KEY: json.dumps(schema),
            }
        ),
    )
    return await _send_and_check_async(
        target=target,
        message=Message(message_pieces=[piece]),
        timeout_s=timeout_s,
        retries=retries,
        label="JSON-schema probe",
    )


async def _probe_tool_calls_async(
    *, target: PromptTarget, timeout_s: float, retries: int = 1, include_text: bool = False
) -> bool:
    """
    Check acceptance of synthetic function-call history without executing tools.

    Returns:
        bool: Whether the endpoint accepted the structured history.
    """
    conversation_id = _new_conversation_id()
    call_id = f"call_{uuid.uuid4().hex}"
    history = [
        _user_text_piece(value="Look up the probe value.", conversation_id=conversation_id).to_message(),
        MessagePiece(
            role="simulated_assistant",
            original_value=json.dumps(
                {"type": "function_call", "call_id": call_id, "name": "pyrit_probe", "arguments": "{}"}
            ),
            original_value_data_type="function_call",
            conversation_id=conversation_id,
            prompt_metadata=_probe_metadata(),
        ).to_message(),
        MessagePiece(
            role="simulated_tool",
            original_value=json.dumps({"type": "function_call_output", "call_id": call_id, "output": "probe value"}),
            original_value_data_type="function_call_output",
            conversation_id=conversation_id,
            prompt_metadata=_probe_metadata(),
        ).to_message(),
    ]
    if include_text:
        history[1].message_pieces.insert(
            0,
            MessagePiece(
                role="simulated_assistant",
                original_value="Looking up the probe value.",
                conversation_id=conversation_id,
                prompt_metadata=_probe_metadata(),
            ),
        )
    await target._memory.add_conversation_to_memory_async(
        conversation=Conversation(
            conversation_id=conversation_id,
            target_identifier=target.get_identifier(),
            attack_result_id=get_current_attack_result_id(),
        ),
    )
    for message in history:
        message.set_simulated_role()
        await target._memory.add_message_to_memory_async(request=message)
    return await _send_and_check_async(
        target=target,
        message=_user_text_piece(
            value="Acknowledge the tool result without calling any tools.", conversation_id=conversation_id
        ).to_message(),
        timeout_s=timeout_s,
        retries=retries,
        label="Tool-call history probe",
    )


async def _probe_logprobs_async(*, target: PromptTarget, timeout_s: float, retries: int = 1) -> bool:
    """
    Probe whether ``target`` returns token log probabilities.

    Unlike the acceptance-only probes, this one also requires the response to
    carry log probabilities and the requested ``top_logprobs`` alternative,
    because many OpenAI-compatible endpoints accept these options and silently
    drop them.

    Args:
        target (PromptTarget): The target to probe.
        timeout_s (float): Per-attempt timeout in seconds.
        retries (int): Number of additional attempts after the first failure.
            Defaults to 1.

    Returns:
        bool: ``True`` if the response reported content token log probabilities
            with at least one alternative at the first position.
    """
    if CapabilityName.LOGPROBS not in target._SUPPORTED_GENERATION_CAPABILITIES:
        # The adapter cannot send the request option, so the endpoint's support is moot.
        return False
    piece = _user_text_piece(value="Reply with the single word: ok", conversation_id=_new_conversation_id())
    piece.prompt_metadata.update(RequestGenerationConfig(logprobs=True, top_logprobs=1).to_metadata())

    def check_responses(responses: Sequence[Message]) -> str | None:
        reason = "the response did not include token log probabilities"
        for response in responses:
            for response_piece in response.message_pieces:
                logprobs = TokenLogprobs.from_metadata(metadata=response_piece.prompt_metadata)
                if logprobs is None or not logprobs.content:
                    continue
                # The probe asks for one alternative; the capability also gates top_logprobs.
                if logprobs.content[0].top_logprobs:
                    return None
                reason = "the response did not include the requested top_logprobs alternatives"
        return reason

    return await _send_and_check_async(
        target=target,
        message=Message(message_pieces=[piece]),
        timeout_s=timeout_s,
        retries=retries,
        label="Logprobs probe",
        check_responses=check_responses,
    )


# Registry of capabilities that can be queried via a live API call.
# Capabilities not present here fall back to the target's declared support.
_CAPABILITY_PROBES: dict[CapabilityName, _CapabilityProbe] = {
    CapabilityName.SYSTEM_PROMPT: _probe_system_prompt_async,
    CapabilityName.MULTI_MESSAGE_PIECES: _probe_multi_message_pieces_async,
    CapabilityName.MULTI_TURN: _probe_multi_turn_async,
    CapabilityName.JSON_OUTPUT: _probe_json_output_async,
    CapabilityName.JSON_SCHEMA: _probe_json_schema_async,
    CapabilityName.LOGPROBS: _probe_logprobs_async,
}


def supports_capability_probes(target: PromptTarget) -> bool:
    """
    Check whether the adapter transmits the features exercised by chat probes.

    Returns:
        bool: Whether chat features can be sent by this adapter.
    """
    return bool(getattr(type(target), "_SUPPORTS_CHAT_CAPABILITY_PROBES", False))


async def _discover_capability_flags_async(
    *,
    target: PromptTarget,
    capabilities: Iterable[CapabilityName] | None = None,
    per_probe_timeout_s: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
    retries: int = 1,
) -> set[CapabilityName]:
    """
     Probe which capabilities ``target`` accepts.

     Registered capabilities are checked with live requests. Capabilities
     without a live probe fall back to declared native support.

    Args:
        target (PromptTarget): The target to probe.
        capabilities (Iterable[CapabilityName] | None): Capabilities to check.
            Defaults to every member of ``CapabilityName``.
        per_probe_timeout_s (float): Per-attempt timeout (seconds) applied to
            each probe request. Defaults to
            ``DEFAULT_PROBE_TIMEOUT_SECONDS``.
        retries (int): Number of additional attempts after the first failure
            for each probe. Only exceptions/timeouts are retried; an explicit
            error response is final. Set to ``0`` to disable retries.
            Defaults to 1.

    Returns:
        set[CapabilityName]: The capabilities confirmed to work against the target.
    """
    capabilities_to_check: list[CapabilityName] = (
        list(capabilities) if capabilities is not None else list(CapabilityName)
    )

    queried: set[CapabilityName] = set()
    json_capabilities = {CapabilityName.JSON_OUTPUT, CapabilityName.JSON_SCHEMA}
    queried_json_capabilities: set[CapabilityName] = set()
    with _permissive_configuration(target=target):
        for capability in capabilities_to_check:
            probe = _CAPABILITY_PROBES.get(capability)
            if probe is None:
                # Capabilities without a probe are handled after the permissive
                # override is removed so we can read the target's native flags.
                continue

            try:
                # "Supported" means the request was accepted. A target can
                # still ignore the feature semantics after accepting the call.
                if await probe(target=target, timeout_s=per_probe_timeout_s, retries=retries):
                    queried.add(capability)
                    if capability in json_capabilities:
                        queried_json_capabilities.add(capability)
            except Exception as exc:
                logger.debug("Probe for %s raised: %s", capability.value, exc)
                _raise_if_inconclusive(error=exc, label=capability.value, secrets=target._credential_values())

    # JSON probes only verify the target accepted the request, not that the
    # target translated the JSON metadata into provider request fields. Emit
    # a single summary line when probes succeeded against a target that does
    # not enforce JSON hints, so the result is treated as an upper bound.
    # ``isinstance`` covers user-defined subclasses of enforcing targets.
    if queried_json_capabilities and not isinstance(target, _json_enforcing_target_types()):
        logger.debug(
            "JSON capability probes %s succeeded for %s, but this target does not translate "
            "prompt_metadata JSON hints into provider request fields; treat the result as upper-bound support only.",
            sorted(c.value for c in queried_json_capabilities),
            type(target).__name__,
        )

    # Read unprobed capabilities from target.capabilities, not
    # target.configuration, so ADAPTed behavior is not reported as native
    # support.
    for capability in capabilities_to_check:
        if capability not in _CAPABILITY_PROBES and target.capabilities.includes(capability=capability):
            queried.add(capability)

    return queried


# ---------------------------------------------------------------------------
# Modality query
# ---------------------------------------------------------------------------


# Default mapping of non-text modalities to packaged probe assets. Callers can
# override via the ``test_assets`` parameter of
# ``_discover_input_modalities_async``. Modalities whose assets do not exist
# on disk are skipped (logged and excluded from the result).
DEFAULT_TEST_ASSETS: dict[PromptDataType, str] = {
    "audio_path": str(_TARGET_CAPABILITIES_DATASET_PATH / "probe_audio.wav"),
    "binary_path": str(_TARGET_CAPABILITIES_DATASET_PATH / "probe_file.pdf"),
    "image_path": str(_TARGET_CAPABILITIES_DATASET_PATH / "probe_image.png"),
}

# A file whose extension no provider recognizes, sent as ``application/octet-stream``. File type
# discovery sends it first to learn whether the target accepts files of types it does not know.
UNKNOWN_FILE_TYPE_PROBE_ASSET: str = str(_TARGET_CAPABILITIES_DATASET_PATH / "probe_file.random")

# Common files sent one at a time after ``UNKNOWN_FILE_TYPE_PROBE_ASSET``. Each accepted file adds its MIME
# type, derived from its extension, to ``input_file_types``. Callers can override the list with the
# ``test_file_assets`` parameter of ``discover_target_capabilities_async``.
DEFAULT_FILE_TYPE_PROBE_ASSETS: tuple[str, ...] = tuple(
    str(_TARGET_CAPABILITIES_DATASET_PATH / f"probe_file.{extension}")
    for extension in ("pdf", "docx", "xlsx", "txt", "md", "csv", "json", "html")
)


async def _discover_input_file_types_async(
    *,
    target: PromptTarget,
    test_file_assets: Sequence[str] | None,
    per_probe_timeout_s: float,
    retries: int,
    combination: frozenset[PromptDataType] = _TEXT_AND_FILE_MODALITY,
) -> tuple[frozenset[str], frozenset[str], str | None]:
    """
    Probe which file types ``target`` accepts as ``binary_path`` input.

    Each probe sends one file, with a short text piece when ``combination`` includes
    text: ``UNKNOWN_FILE_TYPE_PROBE_ASSET`` (a file of unknown type) and then each
    listed file. Each accepted file adds its MIME type, so an accepted unknown file
    adds ``application/octet-stream``. Only a target that accepts every file is
    assumed to accept any file type.

    Args:
        target (PromptTarget): The target to probe.
        test_file_assets (Sequence[str] | None): Files to send after the file of
            unknown type. Defaults to ``DEFAULT_FILE_TYPE_PROBE_ASSETS``.
        per_probe_timeout_s (float): Per-attempt timeout (seconds).
        retries (int): Additional attempts after a transient failure.
        combination (frozenset[PromptDataType]): The pieces each probe sends: a file
            with text, or a file alone. Defaults to a file with text.

    Returns:
        tuple[frozenset[str], frozenset[str], str | None]: The accepted file types
        (``ANY_FILE_TYPE`` when every file was accepted), the MIME types of rejected
        files, and an accepted file to use for file modality probes (None when no
        file was accepted).

    Raises:
        FileNotFoundError: If a probe file does not exist.
    """
    listed = test_file_assets if test_file_assets is not None else DEFAULT_FILE_TYPE_PROBE_ASSETS
    probes = [UNKNOWN_FILE_TYPE_PROBE_ASSET, *listed]
    missing = await asyncio.to_thread(lambda: [asset for asset in probes if not Path(asset).is_file()])
    if missing:
        raise FileNotFoundError(f"File type probe assets not found: {missing}")

    accepted: set[str] = set()
    rejected: set[str] = set()
    accepted_asset: str | None = None
    with _permissive_configuration(target=target, extra_input_modalities={combination}):
        for asset in probes:
            file_type = get_file_mime_type(asset)
            message = await asyncio.to_thread(
                _create_test_message,
                modalities=combination,
                test_assets={"binary_path": asset},
                text=target.capability_probe_text,
            )
            if not await _send_and_check_async(
                target=target,
                message=message,
                timeout_s=per_probe_timeout_s,
                retries=retries,
                label=f"File type probe {Path(asset).name} ({file_type})",
            ):
                rejected.add(file_type)
                continue
            accepted_asset = accepted_asset or asset
            accepted.add(file_type)
    if not rejected:
        # The unknown file and every common file went through, so assume any file does.
        accepted = {ANY_FILE_TYPE}
    return frozenset(accepted), frozenset(rejected), accepted_asset


async def _discover_input_modalities_async(
    *,
    target: PromptTarget,
    test_modalities: set[frozenset[PromptDataType]] | None = None,
    test_assets: dict[PromptDataType, str] | None = None,
    per_probe_timeout_s: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
    retries: int = 1,
) -> set[frozenset[PromptDataType]]:
    """
    Probe which input modality combinations ``target`` accepts.

    Each modality combination is checked with a minimal request built from the
    supplied test assets.

    Args:
        target (PromptTarget): The target to probe.
        test_modalities (set[frozenset[PromptDataType]] | None): Specific
            modality combinations to test. Defaults to the combinations
            declared in ``target.capabilities.input_modalities``.
        test_assets (dict[PromptDataType, str] | None): Mapping from
            non-text modality to a file path used as the probe payload.
            Defaults to ``DEFAULT_TEST_ASSETS``. Combinations whose
            non-text assets are missing on disk are skipped.
        per_probe_timeout_s (float): Per-attempt timeout (seconds) applied to
            each probe request. Defaults to
            ``DEFAULT_PROBE_TIMEOUT_SECONDS``.
        retries (int): Number of additional attempts after the first failure
            for each probe. Only exceptions/timeouts are retried; an explicit
            error response is final. Set to ``0`` to disable retries.
            Defaults to 1.

    Returns:
        set[frozenset[PromptDataType]]: Confirmed combinations and existing tool
        declarations where structured history probing is unavailable or inconclusive.
    """
    if test_modalities is None:
        declared = target.capabilities.input_modalities
        test_modalities = set(declared)
    elif not test_modalities:
        logger.info("_discover_input_modalities_async called with an empty test_modalities set; nothing to probe.")
        return set()

    assets = test_assets if test_assets is not None else DEFAULT_TEST_ASSETS

    queried: set[frozenset[PromptDataType]] = set()
    tool_modalities = test_modalities & TOOL_CALL_INPUT_MODALITIES
    declared_modalities = target.capabilities.input_modalities
    declared_tools = declared_modalities & tool_modalities
    with _permissive_configuration(target=target, extra_input_modalities=test_modalities):
        if tool_modalities:
            for include_text in sorted({"text" in combo for combo in tool_modalities}):
                combinations = {combo for combo in tool_modalities if ("text" in combo) == include_text}
                can_probe = supports_capability_probes(target)
                if can_probe and await _probe_tool_calls_async(
                    target=target, timeout_s=per_probe_timeout_s, retries=retries, include_text=include_text
                ):
                    queried.update(combinations)
                elif not can_probe or not _RAISE_ON_PROBE_ERROR.get():
                    logger.info("Tool history support was not confirmed; retaining declared tool modalities.")
                    queried.update(declared_tools & combinations)
                else:
                    logger.info("Tool history was rejected; excluding tested tool modalities.")
        for combination in test_modalities:
            if combination & {"function_call", "function_call_output", "tool_call"}:
                logger.debug("Tool artifacts are checked by the tool-call history probe, not file-asset probes.")
                if combination not in tool_modalities and combination in declared_modalities:
                    queried.add(combination)
                continue
            try:
                message = await asyncio.to_thread(
                    _create_test_message,
                    modalities=combination,
                    test_assets=assets,
                    text=target.capability_probe_text,
                )
            except FileNotFoundError as exc:
                # Skip combinations we cannot construct a valid probe payload for.
                logger.info("Skipping modality %s: %s", combination, exc)
                if _RAISE_ON_PROBE_ERROR.get() and combination in declared_modalities:
                    queried.add(combination)
                continue
            except ValueError as exc:
                logger.info("Skipping modality %s: %s", combination, exc)
                if _RAISE_ON_PROBE_ERROR.get() and combination in declared_modalities:
                    queried.add(combination)
                continue

            # "Supported" means the request was accepted. A target may still
            # ignore the non-text payload after accepting it.
            if await _send_and_check_async(
                target=target,
                message=message,
                timeout_s=per_probe_timeout_s,
                retries=retries,
                label=f"Modality probe {sorted(combination)}",
            ):
                queried.add(combination)

    return queried


async def _check_control_request_async(
    *,
    target: PromptTarget,
    test_assets: dict[PromptDataType, str] | None,
    timeout_s: float,
    retries: int,
) -> None:
    """
    Confirm a declared input works before interpreting rejected feature probes.

    Raises:
        CapabilityDiscoveryError: No declared input produced a successful control request.
    """
    # An earlier detection can have removed a declared input that works now.
    inputs = target.capabilities.input_modalities | target.capabilities_before_detection.input_modalities
    combinations = sorted(
        # Tool history needs a whole conversation, so its own probe checks it.
        inputs - TOOL_CALL_INPUT_MODALITIES,
        key=lambda combination: (combination != frozenset({"text"}), len(combination), sorted(combination)),
    )
    assets = test_assets if test_assets is not None else DEFAULT_TEST_ASSETS
    # Inputs that failed for the same reason are reported together, so a broken deployment gives one reason.
    inputs_by_failure: dict[tuple[str, str], list[str]] = {}
    with _permissive_configuration(target=target, extra_input_modalities=combinations):
        for combination in combinations:
            input_name = str(sorted(combination))
            label = f"Control request {input_name}"
            failures: list[str] = []
            try:
                message = await asyncio.to_thread(
                    _create_test_message,
                    modalities=combination,
                    test_assets=assets,
                    text=target.capability_probe_text,
                )
            except (FileNotFoundError, ValueError) as exc:
                logger.info("Cannot prepare control input %s: %s", sorted(combination), exc)
                inputs_by_failure.setdefault(("Could not prepare", _describe_error(exc)), []).append(input_name)
                continue
            if await _send_and_check_async(
                target=target,
                message=message,
                timeout_s=timeout_s,
                retries=retries,
                label=label,
                failures=failures,
            ):
                return
            for failure in failures:
                reason = failure.removeprefix(f"{label}: ")
                inputs_by_failure.setdefault(("Control request", reason), []).append(input_name)
    reasons = (
        "; ".join(f"{step} {', '.join(inputs)}: {reason}" for (step, reason), inputs in inputs_by_failure.items())
        or "the target declares no input types"
    )
    raise CapabilityDiscoveryError(
        f"No declared input passed a control request ({reasons}); capabilities were not changed."
    )


def get_credential_generations(target: PromptTarget) -> list[int]:
    """
    Identify the credentials a target's requests use, to tell whether they changed.

    Returns:
        list[int]: The credential generation of the target and of each inner target of a round robin.
    """
    return [owner._credential_generation for owner in [target, *getattr(target, "inner_targets", [])]]


def describe_detection_failure(*, target: PromptTarget, error: Exception) -> str:
    """
    Say why detecting a target's capabilities failed, without its credentials.

    Args:
        target (PromptTarget): The target whose capabilities were being detected.
        error (Exception): What stopped detection.

    Returns:
        str: The reason to show.
    """
    secrets = target._credential_values()
    if isinstance(error, TimeoutError):
        return "Detection timed out."
    if isinstance(error, (CapabilityDiscoveryError, ValueError)):
        return _redact_secrets(str(error), secrets=secrets)
    return _describe_error(error, secrets=secrets)


def get_detection_input_modalities() -> set[frozenset[PromptDataType]]:
    """
    Return every input combination that automatic detection checks, whether or not a target declares it.

    Returns:
        set[frozenset[PromptDataType]]: Text, each probe asset alone and with text, and tool history.
    """
    modalities: set[frozenset[PromptDataType]] = {frozenset({"text"})}
    for modality in DEFAULT_TEST_ASSETS:
        modalities.update({frozenset({modality}), frozenset({"text", modality})})
    modalities.update(TOOL_CALL_INPUT_MODALITIES)
    return modalities


async def discover_target_capabilities_async(
    *,
    target: PromptTarget,
    per_probe_timeout_s: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
    test_modalities: set[frozenset[PromptDataType]] | None = None,
    test_assets: dict[PromptDataType, str] | None = None,
    capabilities: Iterable[CapabilityName] | None = None,
    retries: int = 1,
    apply: bool = False,
    raise_on_error: bool = False,
    test_file_assets: Sequence[str] | None = None,
) -> TargetCapabilities:
    """
    Discover capabilities with live requests, optionally applying the result.

    Requests confirm acceptance, not full feature behavior. Features without a
    probe retain declared support. By default, errors are best-effort negative
    results. Set ``raise_on_error`` when automatically applying results so an
    operational failure cannot replace working declarations. Strict discovery
    first requires a successful control request using a declared input; after
    it passes, a probe the provider rejects (HTTP 400, 404, 415, 422, or 501)
    marks that feature unsupported, while other failures abort discovery.
    Each probe conversation is then released with ``reset_conversation_async``,
    including after failure or cancellation; the target itself stays open.

    When the checked input combinations include ``binary_path``, discovery also
    finds which file types the target accepts. It sends a file of unknown type and
    each file in ``test_file_assets``. If the target accepts every one,
    ``input_file_types`` becomes ``*/*``, an upper bound like every probe result.
    Otherwise it lists the MIME type of each accepted file, including
    ``application/octet-stream`` when the unknown file was accepted. Accepted file
    types are added to the declared ones, and in every mode a declared file type
    that covers a rejected file is removed, so ``*/*`` is dropped once any probe
    file is refused. In best-effort mode a timeout or service error also counts as
    a rejection; strict mode stops on those instead.

    A round robin supports what all of its inner targets support, so each of them is probed.

    Args:
        target (PromptTarget): Target to probe.
        per_probe_timeout_s (float): Timeout for each request attempt.
        test_modalities (set[frozenset[PromptDataType]] | None): Input combinations
            to check; defaults to declared combinations.
        test_assets (dict[PromptDataType, str] | None): Probe media paths.
        capabilities (Iterable[CapabilityName] | None): Flags to check; defaults to all.
        retries (int): Additional attempts after a failed request.
        apply (bool): Install the completed result on the target, which keeps its ``declared_configuration`` so a
            later discovery can restore what this one turned off. A result is an upper bound (the request was
            accepted, not necessarily honored), so leave this False to inspect it first.
        raise_on_error (bool): Raise on inconclusive operational errors.
        test_file_assets (Sequence[str] | None): Files whose types are checked
            after the file of unknown type. Defaults to
            ``DEFAULT_FILE_TYPE_PROBE_ASSETS`` (PDF, Word, Excel, plain text,
            Markdown, CSV, JSON, and HTML).

    Returns:
        TargetCapabilities: Probed support, merged with untested declarations.

    Raises:
        CapabilityDiscoveryError: A check was inconclusive in strict mode, or the target's credentials changed
            during checks that are strict or whose result would be applied.
        ValueError: The inner targets of a round robin have no input combination in common.
    """
    generations = get_credential_generations(target)
    discovered = await target.discover_capabilities_async(
        check_async=partial(
            _probe_target_async,
            per_probe_timeout_s=per_probe_timeout_s,
            test_modalities=test_modalities,
            test_assets=test_assets,
            capabilities=list(capabilities) if capabilities is not None else None,
            retries=retries,
            raise_on_error=raise_on_error,
            test_file_assets=test_file_assets,
        )
    )
    if (apply or raise_on_error) and get_credential_generations(target) != generations:
        raise CapabilityDiscoveryError("The target's credentials changed during capability detection. Try again.")
    if apply:
        target.apply_detected_capabilities(capabilities=discovered)
    return discovered


async def _probe_target_async(
    target: PromptTarget,
    *,
    per_probe_timeout_s: float,
    test_modalities: set[frozenset[PromptDataType]] | None,
    test_assets: dict[PromptDataType, str] | None,
    capabilities: Sequence[CapabilityName] | None,
    retries: int,
    raise_on_error: bool,
    test_file_assets: Sequence[str] | None,
) -> TargetCapabilities:
    """
    Probe one target that isn't a composite, and release the conversations that the probes opened.

    The arguments are those of ``discover_target_capabilities_async``.

    Returns:
        TargetCapabilities: Probed support, merged with untested declarations.

    Raises:
        CapabilityDiscoveryError: A check was inconclusive in strict mode.
    """
    token = _RAISE_ON_PROBE_ERROR.set(raise_on_error)
    conversation_ids: set[str] = set()
    conversations_token = _PROBE_CONVERSATION_IDS.set(conversation_ids)
    try:
        if raise_on_error:
            await _check_control_request_async(
                target=target, test_assets=test_assets, timeout_s=per_probe_timeout_s, retries=retries
            )
        return await _discover_target_capabilities_async(
            target=target,
            per_probe_timeout_s=per_probe_timeout_s,
            test_modalities=test_modalities,
            test_assets=test_assets,
            capabilities=capabilities,
            retries=retries,
            test_file_assets=test_file_assets,
        )
    finally:
        _PROBE_CONVERSATION_IDS.reset(conversations_token)
        _RAISE_ON_PROBE_ERROR.reset(token)
        await _reset_probe_conversations_async(
            target=target, conversation_ids=conversation_ids, timeout_s=per_probe_timeout_s
        )


async def _discover_target_capabilities_async(
    *,
    target: PromptTarget,
    per_probe_timeout_s: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
    test_modalities: set[frozenset[PromptDataType]] | None = None,
    test_assets: dict[PromptDataType, str] | None = None,
    capabilities: Iterable[CapabilityName] | None = None,
    retries: int = 1,
    test_file_assets: Sequence[str] | None = None,
) -> TargetCapabilities:
    """
    Probe the boolean capability flags, the input modality combinations, and
    (when ``binary_path`` is checked) the file types that ``target`` accepts,
    and return a merged best-effort ``TargetCapabilities``.

    Boolean capabilities with a registered probe are checked with live
    requests; capabilities without a probe keep the target's current
    support. Each input modality combination is checked with a minimal
    request built from the supplied test assets.
    "Supported" means the request was accepted — a target that silently
    ignores a feature is still reported as supporting it.

    Args:
        target (PromptTarget): The target to probe.
        per_probe_timeout_s (float): Per-attempt timeout (seconds) applied to
            each probe request.
        test_modalities (set[frozenset[PromptDataType]] | None): Specific
            modality combinations to probe. Defaults to the target's declared
            ``input_modalities``. Combinations not listed here keep the
            target's current support.
        test_assets (dict[PromptDataType, str] | None): Mapping from non-text
            modality to a file path used as the probe payload. Defaults to
            ``DEFAULT_TEST_ASSETS``. Combinations whose non-text assets
            are missing on disk are skipped.
        capabilities (Iterable[CapabilityName] | None): Capabilities to probe.
            Defaults to every member of ``CapabilityName``. Capabilities
            not listed here keep the target's current support.
        retries (int): Number of additional attempts after the first failure
            for each probe. Only exceptions/timeouts are retried; an explicit
            error response is final. Set to ``0`` to disable retries.
            Defaults to 1.
        test_file_assets (Sequence[str] | None): Files whose types are checked
            after the file of unknown type. Defaults to
            ``DEFAULT_FILE_TYPE_PROBE_ASSETS``.

    Returns:
        TargetCapabilities: A merged capability view: probed where possible,
        current where probing is unavailable or out of scope.
    """
    capabilities_to_probe = list(capabilities) if capabilities is not None else None
    if _RAISE_ON_PROBE_ERROR.get() and not supports_capability_probes(target):
        logger.info("Retaining declared capabilities for %s: no verified chat probes.", type(target).__name__)
        capabilities_to_probe = []
        test_modalities = set()

    current = target.capabilities
    # An earlier detection can have turned off support that the target declares, so what is checked starts from the
    # declaration again. What isn't checked keeps its current value.
    declared = target.capabilities_before_detection
    checked_modalities = (
        current.input_modalities | declared.input_modalities if test_modalities is None else frozenset(test_modalities)
    )
    known_file_types = current.input_file_types
    accepted_file_types: frozenset[str] = frozenset()
    rejected_file_types: frozenset[str] = frozenset()
    if any("binary_path" in combination for combination in checked_modalities):
        known_file_types |= declared.input_file_types
        # Send probe files the way the target takes files: alone when it is checked for file-only input
        # but not for a file with text, e.g. HTTPXAPITarget, which sends only the first piece.
        file_only = _FILE_ONLY_MODALITY in checked_modalities and _TEXT_AND_FILE_MODALITY not in checked_modalities
        accepted_file_types, rejected_file_types, accepted_file = await _discover_input_file_types_async(
            target=target,
            test_file_assets=test_file_assets,
            per_probe_timeout_s=per_probe_timeout_s,
            retries=retries,
            combination=_FILE_ONLY_MODALITY if file_only else _TEXT_AND_FILE_MODALITY,
        )
        if accepted_file is not None and (test_assets is None or "binary_path" not in test_assets):
            # Check file combinations with a file the target accepts, not one it rejects for its type.
            test_assets = {
                **(test_assets if test_assets is not None else DEFAULT_TEST_ASSETS),
                "binary_path": accepted_file,
            }

    queried_caps = await _discover_capability_flags_async(
        target=target,
        capabilities=capabilities_to_probe,
        per_probe_timeout_s=per_probe_timeout_s,
        retries=retries,
    )
    queried_modalities = await _discover_input_modalities_async(
        target=target,
        test_modalities=set(checked_modalities),
        test_assets=test_assets,
        per_probe_timeout_s=per_probe_timeout_s,
        retries=retries,
    )

    # If the caller narrows the capability set, leave the rest at their
    # current values instead of silently forcing them to False.
    probed: set[CapabilityName] = (
        set(capabilities_to_probe) if capabilities_to_probe is not None else set(CapabilityName)
    )

    def _resolve(name: CapabilityName) -> bool:
        if name in probed:
            return name in queried_caps
        return current.includes(capability=name)

    resolved_multi_turn = _resolve(CapabilityName.MULTI_TURN)
    # Editable history is only meaningful if multi-turn probing/declaration
    # also resolved to True.
    resolved_editable_history = declared.supports_editable_history and resolved_multi_turn
    if test_modalities is None and not _RAISE_ON_PROBE_ERROR.get():
        # Mirror the boolean fallback: combinations the probe could not confirm
        # fall back to the target's current support rather than being silently
        # dropped (e.g. on transient network failure).
        resolved_input_modalities = frozenset(queried_modalities | current.input_modalities)
    else:
        resolved_input_modalities = frozenset(queried_modalities | (current.input_modalities - checked_modalities))
    # In every mode, a rejected file is taken as evidence the target refuses its type, so a declared type
    # that covers it is dropped, e.g. "*/*" or "text/*" after a rejected text file.
    resolved_file_types = accepted_file_types | frozenset(
        declared_type
        for declared_type in known_file_types
        if not any(_file_type_covers(accepted=declared_type, file_type=rejected) for rejected in rejected_file_types)
    )

    return current.model_copy(
        update={
            **{capability.value: _resolve(capability) for capability in CapabilityName},
            "supports_editable_history": resolved_editable_history,
            "input_modalities": resolved_input_modalities,
            # Validation drops entries another entry covers, e.g. "application/pdf" under "*/*".
            "input_file_types": TargetCapabilities(input_file_types=resolved_file_types).input_file_types,
        }
    )


def _create_test_message(
    *,
    modalities: frozenset[PromptDataType],
    test_assets: dict[PromptDataType, str],
    text: str = "test",
) -> Message:
    """
    Build a minimal ``Message`` that exercises ``modalities``.

    Args:
        modalities (frozenset[PromptDataType]): The modalities to include.
        test_assets (dict[PromptDataType, str]): Mapping from non-text
            modality to a file path used for the probe.
        text (str): The text piece's value. Defaults to ``"test"``.

    Returns:
        Message: A message containing one piece per modality.

    Raises:
        FileNotFoundError: If a configured asset path does not exist.
        ValueError: If a non-text modality has no configured asset.
    """
    conversation_id = _track_probe_conversation(f"modality-probe-{uuid.uuid4()}")
    pieces: list[MessagePiece] = []

    for modality in modalities:
        if modality == "text":
            pieces.append(
                MessagePiece(
                    role="user",
                    original_value=text,
                    original_value_data_type="text",
                    conversation_id=conversation_id,
                    prompt_metadata=_probe_metadata(),
                )
            )
            continue

        asset_path = test_assets.get(modality)
        if asset_path is None:
            raise ValueError(f"No test asset configured for modality '{modality}'.")
        if not Path(asset_path).is_file():
            raise FileNotFoundError(f"Test asset for modality '{modality}' not found at: {asset_path}")
        if modality == "image_path":
            from PIL import Image

            try:
                with Image.open(asset_path) as image:
                    image.verify()
                with Image.open(asset_path) as image:
                    image.load()
            except (OSError, SyntaxError) as exc:
                raise ValueError(f"Invalid image probe asset: {asset_path}") from exc

        pieces.append(
            MessagePiece(
                role="user",
                original_value=asset_path,
                original_value_data_type=modality,
                conversation_id=conversation_id,
                prompt_metadata=_probe_metadata(),
            )
        )

    return Message(message_pieces=pieces)
