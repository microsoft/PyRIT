# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from functools import wraps
from typing import Any, ParamSpec, TypeVar

from pyrit.exceptions import PyritException
from pyrit.models import (
    TOKEN_USAGE_METADATA_PREFIX,
    Message,
    MessagePiece,
    ReasoningContentMetadata,
    TokenUsage,
    construct_response_from_request,
)

logger = logging.getLogger(__name__)

_P = ParamSpec("_P")
_T = TypeVar("_T")


def _get_rate_limit_lock(target: Any) -> asyncio.Lock:
    """Return the target's pacing lock, rebuilding it when the event loop changes."""
    loop = asyncio.get_running_loop()
    target_vars = vars(getattr(target, "_rate_limit_source", target))
    lock = target_vars.get("_rate_limit_lock")
    if lock is None or target_vars.get("_rate_limit_lock_loop") is not loop:
        lock = asyncio.Lock()
        target_vars["_rate_limit_lock"] = lock
        target_vars["_rate_limit_lock_loop"] = loop
    assert isinstance(lock, asyncio.Lock)
    return lock


def validate_temperature(temperature: float | None) -> None:
    """
    Validate that temperature parameter is within valid range.

    Args:
        temperature: The temperature value to validate (0-2 inclusive).

    Raises:
        PyritException: If temperature is NaN or not between 0 and 2 (inclusive).
    """
    if temperature is not None and not 0 <= temperature <= 2:
        raise PyritException(message="temperature must be between 0 and 2 (inclusive).")


def validate_top_p(top_p: float | None) -> None:
    """
    Validate that top_p parameter is within valid range.

    Args:
        top_p: The top_p value to validate (0-1 inclusive).

    Raises:
        PyritException: If top_p is NaN or not between 0 and 1 (inclusive).
    """
    if top_p is not None and not 0 <= top_p <= 1:
        raise PyritException(message="top_p must be between 0 and 1 (inclusive).")


def validate_presence_penalty(presence_penalty: float | None) -> None:
    """
    Validate an optional presence penalty is finite and within [-2, 2].

    Args:
        presence_penalty (float | None): The presence penalty to validate, or None to leave it unset.

    Raises:
        PyritException: If the value is non-finite or outside [-2, 2].
    """
    if presence_penalty is not None and not -2 <= presence_penalty <= 2:
        raise PyritException(message="presence_penalty must be between -2 and 2 (inclusive).")


def validate_frequency_penalty(frequency_penalty: float | None) -> None:
    """
    Validate an optional frequency penalty is finite and within [-2, 2].

    Args:
        frequency_penalty (float | None): The frequency penalty to validate, or None to leave it unset.

    Raises:
        PyritException: If the value is non-finite or outside [-2, 2].
    """
    if frequency_penalty is not None and not -2 <= frequency_penalty <= 2:
        raise PyritException(message="frequency_penalty must be between -2 and 2 (inclusive).")


def without_tool_settings(extra_body_parameters: Mapping[str, Any] | None) -> dict[str, Any]:
    """
    Copy passthrough request parameters without their tool settings.

    Tool declarations and tool-calling options, including the legacy ``functions`` and ``function_call``,
    are removed at the top level and in a nested ``extra_body``, which the request applies last.

    Args:
        extra_body_parameters (Mapping[str, Any] | None): The passthrough request parameters.

    Returns:
        dict[str, Any]: A copy without tool settings. The input is not modified.
    """
    tool_settings = {"tools", "tool_choice", "parallel_tool_calls", "functions", "function_call"}
    parameters = {key: value for key, value in (extra_body_parameters or {}).items() if key not in tool_settings}
    nested = parameters.get("extra_body")
    if isinstance(nested, Mapping):
        parameters["extra_body"] = {key: value for key, value in nested.items() if key not in tool_settings}
    return parameters


#: Lower-case HTTP header names that always carry credentials.
CREDENTIAL_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api-key",
        "ocp-apim-subscription-key",
        "cookie",
        "set-cookie",
    }
)

#: Word tokens identifying credential-bearing query parameter and header names.
CREDENTIAL_NAME_TOKENS: frozenset[str] = frozenset(
    {
        "key",
        "keys",
        "token",
        "tokens",
        "secret",
        "secrets",
        "password",
        "passwords",
        "passwd",
        "passphrase",
        "pwd",
        "auth",
        "authentication",
        "authorization",
        "credential",
        "credentials",
        "sig",
        "signature",
        "signatures",
        "jwt",
        "assertion",
        "assertions",
        "bearer",
        "apikey",
        "oauth",
    }
)

#: Lower-case credential terms matched anywhere in a header word, for names such as ``accesstokenvalue``
#: whose camelCase boundaries were lost. Single terms such as ``token`` would also match ``tokenizer``.
_CREDENTIAL_HEADER_COMPOUNDS: frozenset[str] = frozenset(
    {
        "accesskey",
        "accesstoken",
        "apikey",
        "authtoken",
        "clientsecret",
        "refreshtoken",
        "secretkey",
        "securitytoken",
        "sessiontoken",
        "subscriptionkey",
    }
)

_SENSITIVE_QUERY_TOKEN_SPLIT = re.compile(r"[^a-zA-Z0-9]+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_CREDENTIAL_HEADER_WORD_SPLIT = re.compile(r"[^a-z0-9]+")


def is_sensitive_query_param(*, key: str) -> bool:
    """
    Return whether a query parameter name likely carries a credential.

    Matches credential terms by word rather than arbitrary substring so unrelated names
    such as ``design`` or ``author`` are kept while compound names like ``api_key``,
    ``client_secret``, and ``accessToken`` are flagged. A word that ends in a credential term
    counts too, since names such as ``authtoken`` have no boundary.

    Args:
        key (str): The query parameter name.

    Returns:
        bool: True if the parameter name denotes a credential.
    """
    words = _SENSITIVE_QUERY_TOKEN_SPLIT.split(key)
    if any(word.lower().endswith(tuple(CREDENTIAL_NAME_TOKENS)) for word in words):
        return True
    return key.lower() in {"code", "pass"}


def is_credential_header(*, name: str) -> bool:
    """
    Return whether an HTTP header name likely carries a credential.

    Every name that is sensitive as a query parameter is also a credential header. Header names are
    often lower-cased (for example by HTTP/2 or ``httpx.Headers``), removing camelCase boundaries in
    names such as ``clientsecret`` or ``accesstokenvalue``, so words that end in a credential token or
    contain a known compound are also matched.

    Args:
        name (str): The HTTP header name.

    Returns:
        bool: True if the header name denotes a credential.
    """
    normalized = name.lower()
    if normalized in CREDENTIAL_HEADERS or is_sensitive_query_param(key=name):
        return True
    return any(
        word.endswith(tuple(CREDENTIAL_NAME_TOKENS)) or any(term in word for term in _CREDENTIAL_HEADER_COMPOUNDS)
        for word in _CREDENTIAL_HEADER_WORD_SPLIT.split(normalized)
    )


#: Credential-bearing passthrough key names, lowercased with ``-`` normalized to ``_``.
PASSTHROUGH_CREDENTIAL_KEYS: frozenset[str] = frozenset(
    {
        "access_token",
        "api_key",
        "authorization",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "azure_ad_token",
        "client_secret",
        "cookie",
        "ocp_apim_subscription_key",
        "proxy_authorization",
        "refresh_token",
        "set_cookie",
        "vertex_credentials",
        "x_amz_security_token",
        "x_api_key",
    }
)


def without_credentials(value: Any) -> Any:
    """
    Copy passthrough request parameters without credentials, at any depth.

    Identifiers are persisted and returned through the API, so secrets supplied through
    ``extra_body_parameters`` (for example an ``Authorization`` entry in ``extra_headers``) must not
    reach them. The request itself still uses the original parameters.

    Args:
        value (Any): The passthrough parameters, or any value nested inside them.

    Returns:
        Any: A copy without entries whose key is in ``PASSTHROUGH_CREDENTIAL_KEYS``, and without
            credential-named ``extra_headers``, ``headers``, and ``extra_query`` entries. Names declared in
            a JSON Schema ``properties`` mapping (for example an ``authorization`` tool parameter) are kept
            so differing schemas still distinguish identifiers.
    """
    if isinstance(value, list | tuple):
        return [without_credentials(item) for item in value]
    if not isinstance(value, Mapping):
        return value
    copied: dict[Any, Any] = {}
    for key, item in value.items():
        if isinstance(key, str) and key.lower().replace("-", "_") in PASSTHROUGH_CREDENTIAL_KEYS:
            continue
        if key in ("extra_headers", "headers") and isinstance(item, Mapping):
            item = {name: v for name, v in item.items() if not is_credential_header(name=str(name))}
        elif key == "extra_query" and isinstance(item, Mapping):
            item = {name: v for name, v in item.items() if not is_sensitive_query_param(key=str(name))}
        if key == "properties" and isinstance(item, Mapping):
            copied[key] = {name: without_credentials(schema) for name, schema in item.items()}
        else:
            copied[key] = without_credentials(item)
    return copied


def nested_tools(extra_body_parameters: Mapping[str, Any] | None) -> list[Mapping[str, Any]] | None:
    """
    Read the tools a nested ``extra_body`` declares.

    The request applies a nested ``extra_body`` last, so these tools replace every other tool it would
    send, including configured ones.

    Args:
        extra_body_parameters (Mapping[str, Any] | None): The passthrough request parameters.

    Returns:
        list[Mapping[str, Any]] | None: The nested tools, or None when the nested body sets no tools.
    """
    nested = (extra_body_parameters or {}).get("extra_body")
    if isinstance(nested, Mapping) and "tools" in nested:
        return list(nested["tools"] or [])
    return None


def advertises_function_tools(extra_body_parameters: Mapping[str, Any] | None, *, has_configured_tools: bool) -> bool:
    """
    Whether a request advertises function tools, without contacting any tool provider.

    Args:
        extra_body_parameters (Mapping[str, Any] | None): The passthrough request parameters.
        has_configured_tools (bool): Whether the target has configured tools or tool providers.

    Returns:
        bool: True for configured tools or a function tool declared in ``extra_body_parameters["tools"]``.
            Tools a nested ``extra_body`` declares replace these.
    """
    replacing = nested_tools(extra_body_parameters)
    if replacing is not None:
        return any(tool.get("type") == "function" for tool in replacing)
    declared = (extra_body_parameters or {}).get("tools") or []
    return has_configured_tools or any(tool.get("type") == "function" for tool in declared)


def limit_requests_per_minute(
    func: Callable[_P, Awaitable[_T]],
) -> Callable[_P, Coroutine[Any, Any, _T]]:
    """
    Enforce a target's request rate by serializing the delay before each request.

    The per-target lock prevents concurrent callers from serving the same delay
    simultaneously. It is released before the request starts so slow provider calls
    can still overlap.

    Apply it directly to the provider-call method. When combined with a retry
    decorator, this decorator must be innermost so every attempt is paced.

    Args:
        func (Callable): The function to be decorated.

    Returns:
        Callable: The decorated function with serialized request pacing.
    """

    @wraps(func)
    async def set_max_rpm_async(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        self = args[0]
        rpm = getattr(self, "_max_requests_per_minute", None)
        if rpm and rpm > 0:
            async with _get_rate_limit_lock(self):
                await asyncio.sleep(60 / rpm)

        return await func(*args, **kwargs)

    return set_max_rpm_async


def build_empty_truncated_response(*, request: MessagePiece) -> Message:
    """
    Build a graceful empty response for a token-limit-truncated model response.

    A response truncated at the token limit (Chat Completions ``finish_reason == "length"`` or the
    Responses API ``status == "incomplete"`` with ``reason == "max_output_tokens"``) may legitimately
    contain no visible content. Callers gate this on their own truncation check (for example a
    target's ``_is_truncated_response``); returning an empty ``error="empty"`` text response lets the
    run continue instead of raising.

    Args:
        request (MessagePiece): The originating request piece.

    Returns:
        Message: An empty text response marked with ``error="empty"``.
    """
    return construct_response_from_request(
        request=request,
        response_text_pieces=[""],
        response_type="text",
        error="empty",
    )


#: ``prompt_metadata`` keys that record why a provider stopped generating. Every API shape names this
#: differently, so the union is reserved rather than any single key: a target that captures response
#: metadata clears all of them and writes back only what its own provider reported. A path that never
#: reaches a provider response, such as the one that handles an HTTP 400, captures nothing and so
#: clears nothing.
RESERVED_RESPONSE_METADATA_KEYS: frozenset[str] = frozenset({"finish_reason", "status", "incomplete_reason"})


def set_response_metadata(
    *,
    pieces: list[MessagePiece],
    finish_reason: Any = None,
    status: Any = None,
    incomplete_reason: Any = None,
) -> None:
    """
    Record provider-reported, response-level metadata on the first response piece.

    ``prompt_metadata`` is caller-controlled, and ``construct_response_from_request`` merges the
    request's entries into every response piece, so a caller-supplied value could otherwise be
    mistaken for the provider's. ``RESERVED_RESPONSE_METADATA_KEYS`` are therefore reserved for the
    provider: all of them are cleared from every piece first, then the reported ones are set on the
    first piece. Clearing the whole set in one pass — rather than one key per call — is what makes
    the reservation hold, since a target only writes the subset its own API reports. Response-level
    metadata lives on the first piece, matching where ``capture_token_usage`` writes token counts.

    There is one keyword parameter per reserved key so the two cannot drift apart: a key the
    clearing loop does not know about is a type error rather than a value that is silently
    persisted. ``prompt_metadata`` is persisted as JSON, so anything that is not a non-empty
    string — including a missing field read off a loosely-typed response object — is treated as
    "not reported" and leaves that key unset.

    Args:
        pieces (list[MessagePiece]): The constructed response pieces.
        finish_reason (Any): The stop reason a Chat Completions or Completions response reported.
        status (Any): The status a Responses API response reported.
        incomplete_reason (Any): The incomplete detail a Responses API response reported.
    """
    if not pieces:
        return

    values = {"finish_reason": finish_reason, "status": status, "incomplete_reason": incomplete_reason}

    for piece in pieces:
        for reserved_key in RESERVED_RESPONSE_METADATA_KEYS:
            piece.prompt_metadata.pop(reserved_key, None)

    for key, value in values.items():
        if isinstance(value, str) and value:
            pieces[0].prompt_metadata[key] = value


def set_token_usage_metadata(*, pieces: list[MessagePiece], usage: TokenUsage | None) -> None:
    """
    Record the provider's token counts on the first response piece.

    The whole ``token_usage_`` prefix is reserved for the provider for the same reason
    ``RESERVED_RESPONSE_METADATA_KEYS`` are, with one extra consequence: the public
    ``TokenUsage.from_metadata`` would read a caller-supplied count back as if the API had reported
    it. Clearing the prefix is what makes "no usage reported" distinguishable from "the caller
    guessed", which matters most on the paths that carry no usage at all, such as a content-filtered
    response.

    Args:
        pieces (list[MessagePiece]): The constructed response pieces.
        usage (TokenUsage | None): The provider's parsed counts, or None when the response reported
            no usage. Either way the stale keys are cleared first; only reported counts are written.
    """
    if not pieces:
        return

    for piece in pieces:
        for key in [k for k in piece.prompt_metadata if k.startswith(TOKEN_USAGE_METADATA_PREFIX)]:
            del piece.prompt_metadata[key]

    if usage is not None:
        pieces[0].prompt_metadata.update(usage.to_metadata())


def set_reasoning_metadata(*, pieces: list[MessagePiece], reasoning: str | None) -> None:
    """
    Record the model's reasoning text on the first response piece.

    Read the stored text with ``ReasoningContentMetadata.from_metadata``. Keeping it in metadata
    rather than a piece leaves outbound history unchanged. Response pieces inherit the request's
    metadata, so reasoning is cleared from every piece first.

    Args:
        pieces (list[MessagePiece]): The constructed response pieces.
        reasoning (str | None): The reasoning text, or None or an empty string when there is none.
    """
    if not pieces:
        return

    for piece in pieces:
        ReasoningContentMetadata.clear_metadata(metadata=piece.prompt_metadata)

    if reasoning:
        pieces[0].prompt_metadata.update(ReasoningContentMetadata(content=reasoning).to_metadata())


def warn_truncated_response(*, signal: str, limit_parameter: str) -> None:
    """
    Log the shared warning for a response cut off at the output-token limit.

    Every API shape signals truncation differently but the advice is identical, so the wording
    lives here to keep targets from drifting apart.

    Args:
        signal (str): How the API reported the truncation, quoted into the message (for example
            ``"finish_reason='length'"``).
        limit_parameter (str): The request parameter to raise (for example ``"max_output_tokens"``).
    """
    logger.warning(
        f"The response was truncated because it reached the token limit ({signal}). Reasoning models "
        f"consume tokens on hidden reasoning in addition to the visible answer, so a low "
        f"{limit_parameter} can truncate or empty the response. Increase {limit_parameter} if you "
        "expected complete content."
    )
