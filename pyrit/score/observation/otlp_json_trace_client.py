# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Retrieve OTLP/JSON traces by ID from a remote HTTP trace backend."""

from __future__ import annotations

import base64
import binascii
import json
import logging
import math
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit, urlunsplit

import httpx

from pyrit.common.net_utility import get_httpx_client
from pyrit.models import ComponentIdentifier, TraceCoverage, TraceQueryResult, TraceSpan, TraceSpanStatus
from pyrit.score.observation.trace_client import (
    TRACE_MANIFEST_SPAN_COUNT_ATTRIBUTE,
    TRACE_MANIFEST_SPAN_IDS_DIGEST_ATTRIBUTE,
    TraceAcquisitionError,
    trace_manifest_span_ids_digest,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping

    from pydantic import JsonValue

    from pyrit.models import TraceQuery

logger = logging.getLogger(__name__)

_TRACE_ID_PLACEHOLDER = "{trace_id}"
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
# OTLP timestamps are unsigned 64-bit nanoseconds; anything larger is not a timestamp.
_MAX_NANOS = 2**64 - 1
_STATUS_CODES = {
    0: TraceSpanStatus.UNSET,
    1: TraceSpanStatus.OK,
    2: TraceSpanStatus.ERROR,
    "STATUS_CODE_UNSET": TraceSpanStatus.UNSET,
    "STATUS_CODE_OK": TraceSpanStatus.OK,
    "STATUS_CODE_ERROR": TraceSpanStatus.ERROR,
}


class OtlpJsonTraceClient:
    """
    Fetch each requested trace by ID from an HTTP endpoint that returns OTLP/JSON.

    ``url_template`` names the trace-by-ID endpoint with a ``{trace_id}`` placeholder, such as
    ``http://tempo:3200/api/traces/{trace_id}``. The response holds spans under
    ``resourceSpans`` (or the older ``batches`` key), at the top level or inside a ``result``
    or ``trace`` object, with hex or base64 span identities.

    A remote backend cannot say when every span of a trace has arrived, so by default coverage is
    never complete: an observed tool call stands, and an absent one stays undetermined. With
    ``completion_manifest``, the application's own statement can complete it: a trace whose spans
    are exactly those its ``TraceManifestProcessor`` manifests counted is complete. Setting it
    asserts that the manifested subtrees hold all scoring-relevant work, as that processor
    describes; work the backend never returns cannot be detected. A trace the
    backend does not have is unavailable. A failed request, an error status, or a response that
    cannot be read raises ``TraceAcquisitionError`` when no trace was retrieved, and otherwise
    leaves coverage incomplete. A response is read incrementally and abandoned once it exceeds
    ``max_response_bytes``, so a misbehaving backend cannot exhaust memory.
    """

    def __init__(
        self,
        *,
        url_template: str,
        headers: Mapping[str, str] | None = None,
        timeout_seconds: float = 10,
        max_response_bytes: int = 50_000_000,
        http_client: httpx.AsyncClient | None = None,
        completion_manifest: bool = False,
    ) -> None:
        """
        Initialize a client for one trace-by-ID endpoint.

        Args:
            url_template (str): An http(s) URL with one ``{trace_id}`` placeholder.
            headers (Mapping[str, str] | None): Request headers, such as credentials. They are
                sent with every request and never recorded in the identifier.
            timeout_seconds (float): The timeout for each request.
            max_response_bytes (int): The most bytes to read of one trace's response; a larger
                response marks that trace unreadable, like a malformed one.
            http_client (httpx.AsyncClient | None): A caller-owned client to send requests
                through. Without one, each query opens and closes its own client.
            completion_manifest (bool): Trust the manifests a ``TraceManifestProcessor`` in the
                instrumented application emits. A retrieved trace is complete only when every span
                in it is counted by exactly one manifest, or is an ancestor of a counted subtree,
                and every manifest's count and span ID digest match the spans returned. A retrieved
                trace without a manifest is incomplete. Setting this asserts that all
                scoring-relevant work runs inside the manifested local subtrees, none starts after
                a subtree's spans have all ended, no downstream service does any, and sampling is
                off or consistently ``ParentBased``. Manifest spans are not returned. Defaults to
                False, which never reports complete coverage.

        Raises:
            ValueError: If the template, timeout, or response size limit is invalid.
        """
        parsed = urlsplit(url_template)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or url_template.count(_TRACE_ID_PLACEHOLDER) != 1
        ):
            raise ValueError("url_template must be an http(s) URL with one {trace_id} placeholder.")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("url_template must not contain credentials; pass them in headers.")
        try:
            _ = parsed.port
        except ValueError as error:
            # httpx would reject this URL only at the first request; fail at configuration time instead.
            raise ValueError("url_template must have a valid port.") from error
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if max_response_bytes < 1:
            raise ValueError("max_response_bytes must be positive.")
        if not isinstance(completion_manifest, bool):
            raise ValueError("completion_manifest must be a bool.")
        self._url_template = url_template
        self._headers = dict(headers or {})
        self._timeout_seconds = timeout_seconds
        self._max_response_bytes = max_response_bytes
        self._http_client = http_client
        self._completion_manifest = completion_manifest

    def get_identifier(self) -> ComponentIdentifier:
        """Return the endpoint without its query, fragment, or headers, which may hold credentials."""
        parsed = urlsplit(self._url_template)
        endpoint = urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))
        params: dict[str, Any] = {
            "endpoint": endpoint,
            "format": "otlp_json",
            "timeout_seconds": self._timeout_seconds,
            "max_response_bytes": self._max_response_bytes,
        }
        if self._completion_manifest:
            # Only when set, so clients that do not trust manifests keep their stored identity.
            params["completion_manifest"] = True
        return ComponentIdentifier.of(self, params=params)

    async def get_spans_async(self, *, query: TraceQuery) -> TraceQueryResult:
        """
        Fetch every trace in the query's scope and report its coverage.

        Coverage is incomplete unless ``completion_manifest`` is set and every requested trace
        was retrieved and is accounted for by its manifests.

        Returns:
            TraceQueryResult: The retrieved spans, or an unavailable result when the backend has
                none of the traces.

        Raises:
            TraceAcquisitionError: If no trace was retrieved and at least one request failed.
        """
        spans: dict[tuple[str, str], TraceSpan] = {}
        reasons: list[str] = []
        retrieved: list[str] = []
        failed = 0
        async with self._open_client_async() as client:
            for trace_id in query.scope.trace_ids:
                reason = await self._fetch_trace_async(client=client, trace_id=trace_id, spans=spans)
                if reason is None:
                    retrieved.append(trace_id)
                    continue
                reasons.append(reason)
                if reason != "trace_not_found":
                    failed += 1
        if not retrieved:
            if failed:
                raise TraceAcquisitionError("No requested trace could be retrieved from the trace backend.")
            return TraceQueryResult(available=False, coverage=TraceCoverage(reasons=("trace_not_found",)))
        ordered = sorted(spans.values(), key=lambda span: (span.start_time, span.trace_id, span.span_id))
        if self._completion_manifest:
            for trace_id in retrieved:
                # A retrieved trace without spans has no manifest either, so it is not complete.
                trace_spans = [span for span in ordered if span.trace_id == trace_id]
                if (reason := _check_manifests(trace_spans)) is not None:
                    reasons.append(reason)
            ordered = [span for span in ordered if TRACE_MANIFEST_SPAN_COUNT_ATTRIBUTE not in span.attributes]
        if len(ordered) > query.limit:
            reasons.append("query_limit_exceeded")
        if not self._completion_manifest:
            reasons.append("remote_completion_unknown")
        reasons = list(dict.fromkeys(reasons))
        return TraceQueryResult(
            spans=tuple(ordered[: query.limit]),
            coverage=TraceCoverage(complete=not reasons, reasons=tuple(reasons)),
        )

    @asynccontextmanager
    async def _open_client_async(self) -> AsyncGenerator[httpx.AsyncClient, None]:
        if self._http_client is not None:
            yield self._http_client
            return
        async with get_httpx_client(use_async=True, timeout=self._timeout_seconds) as client:
            yield client

    async def _fetch_trace_async(
        self, *, client: httpx.AsyncClient, trace_id: str, spans: dict[tuple[str, str], TraceSpan]
    ) -> str | None:
        """
        Add one trace's spans; a trace is added whole or not at all.

        Returns:
            str | None: None when the trace was retrieved, otherwise why it was not.
        """
        url = self._url_template.replace(_TRACE_ID_PLACEHOLDER, trace_id)
        body = bytearray()
        try:
            async with client.stream("GET", url, headers=self._headers, timeout=self._timeout_seconds) as response:
                if response.status_code == 404:
                    return "trace_not_found"
                if not response.is_success:
                    logger.warning("Trace backend returned HTTP %d.", response.status_code)
                    return "trace_query_failed"
                async for chunk in response.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > self._max_response_bytes:
                        logger.warning("Trace backend response exceeded %d bytes.", self._max_response_bytes)
                        return "trace_response_invalid"
        except httpx.HTTPError as error:
            logger.warning("Trace request failed (%s).", type(error).__name__)
            return "trace_query_failed"
        try:
            trace_spans = _parse_trace_document(json.loads(bytes(body)), trace_id=trace_id)
        except (ValueError, TypeError) as error:
            # The error text can echo span fields, such as tool arguments, so only its type is logged.
            logger.warning("Trace backend response could not be read (%s).", type(error).__name__)
            return "trace_response_invalid"
        spans.update(trace_spans)
        return None


def _check_manifests(spans: list[TraceSpan]) -> str | None:
    """
    Check one retrieved trace against the manifests in it.

    Each manifest counts the subtree under its parent span. The trace is accounted for when every
    manifest's count and ``trace_manifest_span_ids_digest`` match the finished spans returned under
    that parent, and every other span is an ancestor of a counted subtree, such as the caller's own
    request span.

    Returns:
        str | None: None when the manifests account for every span, otherwise why not.
    """
    manifests = [span for span in spans if TRACE_MANIFEST_SPAN_COUNT_ATTRIBUTE in span.attributes]
    if not manifests:
        return "completion_manifest_missing"
    regular = {span.span_id: span for span in spans if TRACE_MANIFEST_SPAN_COUNT_ATTRIBUTE not in span.attributes}
    children: dict[str, list[str]] = {}
    for span in regular.values():
        if span.parent_span_id is not None:
            children.setdefault(span.parent_span_id, []).append(span.span_id)
    roots = [manifest.parent_span_id for manifest in manifests]
    if any(root is None for root in roots):
        return "completion_manifest_invalid"
    if len(set(roots)) != len(roots) or any(root not in regular for root in roots):
        # A second manifest for one subtree, or a manifest whose subtree is missing, accounts for nothing.
        return "completion_manifest_mismatch"
    counted: set[str] = set()
    for manifest in manifests:
        count = manifest.attributes[TRACE_MANIFEST_SPAN_COUNT_ATTRIBUTE]
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            return "completion_manifest_invalid"
        digest = manifest.attributes.get(TRACE_MANIFEST_SPAN_IDS_DIGEST_ATTRIBUTE)
        if not isinstance(digest, str):
            # Without the digest, a lost span and an uncounted one could cancel out in the count.
            return "completion_manifest_invalid"
        root = cast("str", manifest.parent_span_id)
        # Another process's subtree, entered through a propagated context, carries its own manifest.
        subtree = [root]
        index = 0
        while index < len(subtree):
            subtree += [child for child in children.get(subtree[index], ()) if child not in roots]
            index += 1
        if (
            len(subtree) != count
            or trace_manifest_span_ids_digest(span_ids=subtree) != digest
            or any(regular[span_id].end_time is None for span_id in subtree)
        ):
            return "completion_manifest_mismatch"
        counted.update(subtree)
    ancestors: set[str] = set()
    for root in roots:
        parent = regular[cast("str", root)].parent_span_id
        while parent is not None and parent in regular and parent not in ancestors:
            ancestors.add(parent)
            parent = regular[parent].parent_span_id
    if any(span_id not in counted and span_id not in ancestors for span_id in regular):
        return "completion_manifest_mismatch"
    return None


def _parse_trace_document(document: Any, *, trace_id: str) -> dict[tuple[str, str], TraceSpan]:
    """
    Convert one OTLP/JSON trace document into spans of the requested trace.

    Returns:
        dict[tuple[str, str], TraceSpan]: The spans, keyed by trace and span identity.

    Raises:
        ValueError: If the document is not OTLP/JSON, names another trace, or repeats a
            span identity with different evidence.
        TypeError: If a field has the wrong JSON type.
    """
    if not isinstance(document, dict):
        raise ValueError("The trace document must be a JSON object.")
    for wrapper in ("result", "trace"):
        if isinstance(document.get(wrapper), dict):
            document = document[wrapper]
            break
    resource_spans = document.get("resourceSpans", document.get("batches"))
    if not isinstance(resource_spans, list):
        raise ValueError("The trace document has no resourceSpans.")
    spans: dict[tuple[str, str], TraceSpan] = {}
    for resource in resource_spans:
        for scope in _list(resource, key="scopeSpans"):
            for raw in _list(scope, key="spans"):
                span = _parse_span(raw)
                if span.trace_id != trace_id:
                    raise ValueError("The trace document contains a span of another trace.")
                key = (span.trace_id, span.span_id)
                if spans.setdefault(key, span) != span:
                    raise ValueError("The trace document repeats a span identity with different evidence.")
    return spans


def _list(container: Any, *, key: str) -> list[Any]:
    if not isinstance(container, dict):
        raise TypeError(f"Expected a JSON object holding {key}.")
    value = container.get(key, [])
    if not isinstance(value, list):
        raise TypeError(f"{key} must be a JSON array.")
    return value


def _parse_span(raw: Any) -> TraceSpan:
    if not isinstance(raw, dict):
        raise TypeError("A span must be a JSON object.")
    parent = raw.get("parentSpanId") or None
    if parent is not None:
        parent = _hex_id(parent, size=8)
        # W3C and OTel treat an all-zero identity as absent; some converters emit it for root spans.
        if int(parent, 16) == 0:
            parent = None
    start_nanos = _nanos(raw.get("startTimeUnixNano"))
    end_nanos = _nanos(raw.get("endTimeUnixNano", 0))
    # Compare in nanoseconds: truncating both to microseconds can hide an end just before the start.
    if end_nanos and end_nanos < start_nanos:
        raise ValueError("A span ends before it starts.")
    status = raw.get("status") or {}
    if not isinstance(status, dict):
        raise TypeError("A span status must be a JSON object.")
    code = status.get("code", 0)
    # The explicit types keep a bool or float from matching an integer key, as 1.0 == 1.
    if isinstance(code, bool) or not isinstance(code, (int, str)) or code not in _STATUS_CODES:
        raise ValueError("A span has an unknown status code.")
    attributes = raw.get("attributes", [])
    if not isinstance(attributes, list):
        raise TypeError("Span attributes must be a JSON array.")
    return TraceSpan(
        trace_id=_hex_id(raw.get("traceId"), size=16),
        span_id=_hex_id(raw.get("spanId"), size=8),
        parent_span_id=parent,
        start_time=_timestamp(start_nanos),
        end_time=_timestamp(end_nanos) if end_nanos else None,
        attributes=_key_values(attributes),
        status=_STATUS_CODES[code],
    )


def _hex_id(value: Any, *, size: int) -> str:
    """
    Normalize an OTLP/JSON identity, which is hex by specification and base64 in some backends.

    Returns:
        str: The lowercase hex identity.

    Raises:
        ValueError: If the value is neither encoding of an identity of this size.
    """
    if not isinstance(value, str):
        raise ValueError("A span identity must be a string.")
    if len(value) == size * 2:
        try:
            return bytes.fromhex(value).hex()
        except ValueError:
            pass
    try:
        decoded = base64.b64decode(value, validate=True)
    except binascii.Error as error:
        raise ValueError("A span identity is neither hex nor base64.") from error
    if len(decoded) != size:
        raise ValueError("A span identity has the wrong length.")
    return decoded.hex()


def _nanos(value: Any) -> int:
    # OTLP/JSON encodes 64-bit integers as decimal strings; some encoders emit numbers.
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError("A span timestamp must be an integer or a decimal string.")
    nanos = int(value)
    if nanos < 0:
        raise ValueError("A span timestamp must not be negative.")
    if nanos > _MAX_NANOS:
        raise ValueError("A span timestamp exceeds the OTLP unsigned 64-bit range.")
    return nanos


def _timestamp(nanos: int) -> datetime:
    """
    Convert Unix nanoseconds exactly, truncating to the microseconds a datetime holds.

    Returns:
        datetime: The UTC timestamp.

    Raises:
        ValueError: If the timestamp is zero, which OTLP uses for an unset time.
    """
    if not nanos:
        raise ValueError("A span start time must be set.")
    return _EPOCH + timedelta(microseconds=nanos // 1000)


def _key_values(items: list[Any]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("key"), str):
            raise TypeError("An attribute must be a JSON object with a string key.")
        result[item["key"]] = _any_value(item.get("value"))
    return result


def _any_value(value: Any) -> JsonValue:
    """
    Convert an OTLP AnyValue, representing bytes as integer arrays like the local exporter.

    Returns:
        JsonValue: The attribute value.

    Raises:
        ValueError: If the value has no supported OTLP type.
    """
    if value is None or value == {}:
        return None
    if not isinstance(value, dict) or len(value) != 1:
        raise ValueError("An attribute value must hold exactly one OTLP value type.")
    ((kind, item),) = value.items()
    if kind == "stringValue" and isinstance(item, str):
        return item
    if kind == "boolValue" and isinstance(item, bool):
        return item
    if kind == "intValue":
        return _signed_int(item)
    if kind == "doubleValue" and isinstance(item, (int, float, str)) and not isinstance(item, bool):
        return float(item)
    if kind == "bytesValue" and isinstance(item, str):
        return list(base64.b64decode(item, validate=True))
    if kind == "arrayValue":
        return [_any_value(entry) for entry in _list(item, key="values")]
    if kind == "kvlistValue":
        return dict(_key_values(_list(item, key="values")))
    raise ValueError(f"Unsupported OTLP attribute value type: {kind}.")


def _signed_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError("An integer attribute must be an integer or a decimal string.")
    return int(value)
