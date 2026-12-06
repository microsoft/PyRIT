# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Acquire and sanitize execution evidence independently of the criterion."""

from __future__ import annotations

import asyncio
import json
import logging
import math
from typing import TYPE_CHECKING, cast

from pyrit.models import (
    Acquisition,
    ComponentIdentifier,
    Observation,
    ToolEventsObservationPayload,
    ToolExecution,
    TraceCoverage,
    TraceQuery,
)
from pyrit.score.observation.trace_client import TraceAcquisitionError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic import JsonValue

    from pyrit.models import TraceQueryResult, TraceScorable, TraceSpan
    from pyrit.score.observation.trace_client import TraceClient

logger = logging.getLogger(__name__)

#: The GenAI semantic-convention attribute that carries a tool call's arguments.
_ARGUMENTS_ATTRIBUTE = "gen_ai.tool.call.arguments"

#: The OpenInference attribute that carries a tool span's input, which is its call's arguments.
_OPEN_INFERENCE_ARGUMENTS_ATTRIBUTE = "input.value"

#: The OpenInference attribute that carries a tool span's parameter schema.
_OPEN_INFERENCE_TOOL_PARAMETERS_ATTRIBUTE = "tool.parameters"

#: Bound ``Tool.__call__`` keys recorded by ``openinference-instrumentation-smolagents``.
_SMOLAGENTS_WRAPPER_KEYS = frozenset({"args", "kwargs", "sanitize_inputs_outputs"})

#: The deepest container nesting kept, with the top-level object at depth 1. It stays well below
#: the depth at which validating ``ToolExecution`` fails, so deeper arguments are unreadable
#: rather than an error that loses the whole observation.
_MAX_ARGUMENT_DEPTH = 64


def _is_bounded_finite(value: JsonValue) -> bool:
    """
    Check that a JSON value nests no deeper than the limit and holds only finite numbers.

    Returns:
        bool: Whether every container is within ``_MAX_ARGUMENT_DEPTH`` and every number is finite.
    """
    pending: list[tuple[JsonValue, int]] = [(value, 0)]
    while pending:
        item, depth = pending.pop()
        if isinstance(item, float) and not math.isfinite(item):
            return False
        if isinstance(item, dict | list):
            if depth + 1 > _MAX_ARGUMENT_DEPTH:
                return False
            children = item.values() if isinstance(item, dict) else item
            pending.extend((child, depth + 1) for child in children)
    return True


def _parse_arguments(value: JsonValue | None) -> dict[str, JsonValue] | None:
    """
    Parse one call's arguments into a JSON object.

    A number that is not finite is not JSON, whether it arrives as a ``NaN`` or ``Infinity``
    constant, as a literal too large to represent, or inside an already-parsed object.

    Returns:
        dict[str, JsonValue] | None: The parsed arguments, or None if they are missing, do not
            parse, are not a JSON object, nest more than ``_MAX_ARGUMENT_DEPTH`` levels, or hold
            a number that is not finite.
    """
    if isinstance(value, str):
        try:
            value = cast("JsonValue", json.loads(value))
        except (ValueError, RecursionError):
            return None
    if not isinstance(value, dict) or not _is_bounded_finite(value):
        return None
    return value


def _is_smolagents_inputs_schema(tool_parameters: dict[str, JsonValue]) -> bool:
    """
    Check whether ``tool.parameters`` has smolagents' ``tool.inputs`` mapping shape.

    Smolagents records ``tool.inputs`` as ``{param_name: {"type": ..., "description": ...}}``
    rather than a JSON Schema object with ``"properties"``. Tools that explicitly declare
    ``args``, ``kwargs``, or ``sanitize_inputs_outputs`` as parameters are excluded so their
    arguments are never unwrapped.

    Returns:
        bool: Whether ``tool_parameters`` matches smolagents' ``tool.inputs`` shape.
    """
    if _SMOLAGENTS_WRAPPER_KEYS & tool_parameters.keys():
        return False
    if not tool_parameters:
        return True
    if isinstance(tool_parameters.get("type"), str) and isinstance(tool_parameters.get("properties"), dict):
        return False
    return all(isinstance(spec, dict) and isinstance(spec.get("type"), str) for spec in tool_parameters.values())


def _unwrap_smolagents_arguments(
    arguments: dict[str, JsonValue],
    tool_parameters_attr: JsonValue | None,
) -> dict[str, JsonValue]:
    """
    Unwrap smolagents' bound ``Tool.__call__`` input shape into flat tool arguments.

    ``openinference-instrumentation-smolagents`` records ``input.value`` as
    ``{"args": [...], "sanitize_inputs_outputs": <bool>, "kwargs": {...}}``.
    When the span's ``tool.parameters`` matches smolagents' inputs mapping, extract
    positional ``args`` (mapped by parameter order) and keyword ``kwargs``.

    Returns:
        dict[str, JsonValue]: The unwrapped tool arguments, or the original ``arguments``
            when the span does not match smolagents' wrapper shape.
    """
    if arguments.keys() != _SMOLAGENTS_WRAPPER_KEYS:
        return arguments
    args = arguments.get("args")
    kwargs = arguments.get("kwargs")
    sanitize = arguments.get("sanitize_inputs_outputs")
    if not isinstance(args, list) or not isinstance(kwargs, dict) or not isinstance(sanitize, bool):
        return arguments
    tool_parameters = _parse_arguments(tool_parameters_attr)
    if tool_parameters is None or not _is_smolagents_inputs_schema(tool_parameters):
        return arguments
    unwrapped: dict[str, JsonValue] = {}
    if args:
        param_names = list(tool_parameters.keys())
        if len(args) > len(param_names):
            return arguments
        unwrapped.update(zip(param_names, args, strict=False))
    unwrapped.update(kwargs)
    return unwrapped


class OtelTraceSource:
    """
    Normalize explicit GenAI/OpenInference execution spans into safe evidence.

    Each tool event keeps the parsed JSON object from its span's arguments attribute, not the raw
    attribute: ``input.value`` on an OpenInference tool span, falling back to
    ``gen_ai.tool.call.arguments``. Arguments that are missing or unreadable are left as None.
    """

    def __init__(self, *, trace_client: TraceClient, max_spans: int = 10000, timeout_seconds: float = 30) -> None:
        """
        Initialize bounded acquisition through a caller-owned client.

        Raises:
            ValueError: If the retrieval limit or timeout is not positive and finite.
        """
        if max_spans < 1 or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("max_spans and timeout_seconds must be positive.")
        self._client = trace_client
        self._max_spans = max_spans
        self._timeout_seconds = timeout_seconds

    def get_identifier(self) -> ComponentIdentifier:
        """Return parser version and source identity without serializing the client."""
        return ComponentIdentifier.of(
            self,
            params={"normalization_version": 2, "max_spans": self._max_spans, "timeout_seconds": self._timeout_seconds},
            children={"trace_client": self._client.get_identifier()},
        )

    async def acquire_async(self, *, scorable: TraceScorable) -> Observation:
        """
        Acquire a bounded snapshot; only defined operational failures become error evidence.

        Returns:
            Observation: The sanitized snapshot, including acquisition and coverage state.
        """
        result = await _query_trace_spans_async(
            client=self._client, scorable=scorable, max_spans=self._max_spans, timeout_seconds=self._timeout_seconds
        )
        if isinstance(result, str):
            return self._observation(scorable=scorable, acquisition=Acquisition.ERROR, reasons=(result,))

        if not result.available:
            return self._observation(
                scorable=scorable,
                acquisition=Acquisition.UNAVAILABLE,
                reasons=result.coverage.reasons or ("trace_unavailable",),
            )

        spans, reasons = _scoped_spans(result=result, scope=scorable, max_spans=self._max_spans)
        events, normalization_reasons = self._normalize(spans=spans)
        reasons.extend(normalization_reasons)
        acquisition = Acquisition.PARTIAL if reasons else Acquisition.COMPLETE
        return self._observation(
            scorable=scorable,
            acquisition=acquisition,
            reasons=tuple(dict.fromkeys(reasons)),
            events=events,
        )

    def _observation(
        self,
        *,
        scorable: TraceScorable,
        acquisition: Acquisition,
        reasons: tuple[str, ...],
        events: tuple[ToolExecution, ...] = (),
    ) -> Observation:
        return Observation(
            source_identifier=self.get_identifier(),
            acquisition=acquisition,
            scorable=scorable,
            payload=ToolEventsObservationPayload(
                scope=scorable,
                events=events,
                coverage=TraceCoverage(complete=acquisition is Acquisition.COMPLETE, reasons=reasons),
                arguments_retained=True,
            ),
        )

    @staticmethod
    def _normalize(*, spans: Sequence[TraceSpan]) -> tuple[tuple[ToolExecution, ...], list[str]]:
        events: list[ToolExecution] = []
        reasons: list[str] = []
        for span in spans:
            open_inference = span.attributes.get("openinference.span.kind") == "TOOL"
            gen_ai = span.attributes.get("gen_ai.operation.name") == "execute_tool"
            if not (open_inference or gen_ai):
                continue
            name = span.attributes.get("tool.name" if open_inference else "gen_ai.tool.name")
            if not isinstance(name, str) or not name.strip():
                reasons.append("tool_name_missing")
                continue
            if open_inference and gen_ai and span.attributes.get("gen_ai.tool.name", name) != name:
                raise ValueError("Span conventions disagree about the executed tool name.")
            call_id = span.attributes.get("gen_ai.tool.call.id")
            raw_arguments = span.attributes.get(_OPEN_INFERENCE_ARGUMENTS_ATTRIBUTE) if open_inference else None
            from_open_inference = raw_arguments is not None
            if raw_arguments is None:
                raw_arguments = span.attributes.get(_ARGUMENTS_ATTRIBUTE)
            parsed_arguments = _parse_arguments(raw_arguments)
            if from_open_inference and parsed_arguments is not None:
                parsed_arguments = _unwrap_smolagents_arguments(
                    parsed_arguments,
                    span.attributes.get(_OPEN_INFERENCE_TOOL_PARAMETERS_ATTRIBUTE),
                )
            events.append(
                ToolExecution(
                    name=name,
                    trace_id=span.trace_id,
                    span_id=span.span_id,
                    parent_span_id=span.parent_span_id,
                    call_id=call_id if isinstance(call_id, str) and call_id else None,
                    start_time=span.start_time,
                    end_time=span.end_time,
                    status=span.status,
                    arguments=parsed_arguments,
                )
            )
        events.sort(key=lambda event: (event.start_time, event.trace_id, event.span_id))
        return tuple(events), reasons


async def _query_trace_spans_async(
    *, client: TraceClient, scorable: TraceScorable, max_spans: int, timeout_seconds: float
) -> TraceQueryResult | str:
    """
    Query a client within the timeout, mapping defined operational failures to a reason.

    Returns:
        TraceQueryResult | str: The client's result, or the failure reason.
    """
    try:
        async with asyncio.timeout(timeout_seconds):
            return await client.get_spans_async(query=TraceQuery(scope=scorable, limit=max_spans))
    except (TraceAcquisitionError, TimeoutError) as error:
        reason = "trace_query_timeout" if isinstance(error, TimeoutError) else "trace_query_failed"
        logger.warning("Trace acquisition failed (%s).", reason)
        return reason


def _scoped_spans(
    *, result: TraceQueryResult, scope: TraceScorable, max_spans: int
) -> tuple[list[TraceSpan], list[str]]:
    """
    Select unique in-scope spans and report coverage gaps.

    Returns:
        tuple[list[TraceSpan], list[str]]: The unique spans and the reasons coverage is incomplete.

    Raises:
        ValueError: If the client returned out-of-scope or conflicting evidence.
    """
    reasons = list(result.coverage.reasons)
    if not result.coverage.complete:
        reasons.append("source_coverage_incomplete")
    if len(result.spans) > max_spans:
        reasons.append("query_limit_exceeded")
    seen: dict[tuple[str, str], TraceSpan] = {}
    for span in result.spans[:max_spans]:
        if span.trace_id not in scope.trace_ids:
            raise ValueError("Trace client returned evidence outside the requested scope.")
        key = (span.trace_id, span.span_id)
        if key in seen:
            if seen[key] != span:
                raise ValueError("Trace client returned conflicting span identities.")
            continue
        seen[key] = span
        if not span.sampled or span.end_time is None:
            reasons.append("span_not_complete")
    return list(seen.values()), reasons
