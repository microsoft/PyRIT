# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from collections.abc import Sequence
from typing import Any

import httpx
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

from pyrit.models import ScoringExpectation, ToolCallRequirement, ToolsCalled, TraceQuery, TraceScorable
from pyrit.score import OtelToolCallScorer, OtelTraceSource, OtlpJsonTraceClient, TraceManifestProcessor
from pyrit.score.observation.trace_client import (
    TRACE_MANIFEST_SPAN_COUNT_ATTRIBUTE,
    TRACE_MANIFEST_SPAN_IDS_DIGEST_ATTRIBUTE,
    TRACE_MANIFEST_SPAN_NAME,
    trace_manifest_span_ids_digest,
)

pytestmark = pytest.mark.usefixtures("patch_central_database")


class _ListExporter(SpanExporter):
    """Keep exported spans in order, as a backend would receive them."""

    def __init__(self) -> None:
        self.spans: list[ReadableSpan] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


def _provider(span_limits: SpanLimits | None = None) -> tuple[TracerProvider, _ListExporter]:
    provider = TracerProvider(span_limits=span_limits)
    exporter = _ListExporter()
    provider.add_span_processor(TraceManifestProcessor(tracer_provider=provider))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def _manifests(exporter: _ListExporter) -> list[ReadableSpan]:
    return [span for span in exporter.spans if span.name == TRACE_MANIFEST_SPAN_NAME]


def _remote_parent() -> Any:
    context = SpanContext(
        trace_id=0x4BF92F3577B34DA6A3CE929D0E0E4736,
        span_id=0x00F067AA0BA902B7,
        is_remote=True,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
    )
    return trace.set_span_in_context(NonRecordingSpan(context))


def _otlp(spans: Sequence[ReadableSpan]) -> dict[str, Any]:
    """Encode exported spans as an OTLP/JSON trace document, like a backend's trace-by-ID response."""

    def value(item: Any) -> dict[str, Any]:
        if isinstance(item, bool):
            return {"boolValue": item}
        if isinstance(item, int):
            return {"intValue": str(item)}
        return {"stringValue": str(item)}

    encoded = []
    for span in spans:
        context = span.get_span_context()
        assert context is not None
        encoded.append(
            {
                "traceId": f"{context.trace_id:032x}",
                "spanId": f"{context.span_id:016x}",
                "parentSpanId": f"{span.parent.span_id:016x}" if span.parent is not None else "",
                "name": span.name,
                "startTimeUnixNano": str(span.start_time),
                "endTimeUnixNano": str(span.end_time),
                "attributes": [{"key": key, "value": value(item)} for key, item in (span.attributes or {}).items()],
            }
        )
    return {"resourceSpans": [{"resource": {"attributes": []}, "scopeSpans": [{"spans": encoded}]}]}


def _client(spans: Sequence[ReadableSpan]) -> OtlpJsonTraceClient:
    document = _otlp(spans)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=document))
    return OtlpJsonTraceClient(
        url_template="https://traces.example/api/traces/{trace_id}",
        http_client=httpx.AsyncClient(transport=transport),
        completion_manifest=True,
    )


def _trace_id(spans: Sequence[ReadableSpan]) -> str:
    context = spans[0].get_span_context()
    assert context is not None
    return f"{context.trace_id:032x}"


def test_a_finished_subtree_gets_one_manifest_counting_every_span() -> None:
    provider, exporter = _provider()
    tracer = provider.get_tracer(__name__)
    with tracer.start_as_current_span("agent") as root:
        with tracer.start_as_current_span("execute_tool lookup"):
            pass
        with tracer.start_as_current_span("chat"):
            pass

    (manifest,) = _manifests(exporter)
    assert manifest.attributes[TRACE_MANIFEST_SPAN_COUNT_ATTRIBUTE] == 3
    members = [span.get_span_context().span_id for span in exporter.spans if span is not manifest]
    assert manifest.attributes[TRACE_MANIFEST_SPAN_IDS_DIGEST_ATTRIBUTE] == trace_manifest_span_ids_digest(
        span_ids=(f"{span_id:016x}" for span_id in members)
    )
    assert manifest.parent is not None
    assert manifest.parent.span_id == root.get_span_context().span_id
    assert len(exporter.spans) == 4


def test_the_manifest_waits_for_spans_that_outlive_the_root() -> None:
    provider, exporter = _provider()
    tracer = provider.get_tracer(__name__)
    root = tracer.start_span("agent")
    child = tracer.start_span("background", context=trace.set_span_in_context(root))
    root.end()
    assert _manifests(exporter) == []
    child.end()

    (manifest,) = _manifests(exporter)
    assert manifest.attributes[TRACE_MANIFEST_SPAN_COUNT_ATTRIBUTE] == 2


def test_a_request_with_a_remote_parent_counts_only_this_process_spans() -> None:
    provider, exporter = _provider()
    tracer = provider.get_tracer(__name__)
    with tracer.start_as_current_span("handle request", context=_remote_parent()) as root:
        with tracer.start_as_current_span("execute_tool lookup"):
            pass

    (manifest,) = _manifests(exporter)
    assert manifest.attributes[TRACE_MANIFEST_SPAN_COUNT_ATTRIBUTE] == 2
    assert manifest.parent is not None
    assert manifest.parent.span_id == root.get_span_context().span_id


def test_a_span_started_after_the_manifest_is_not_counted_and_gets_no_second_manifest() -> None:
    provider, exporter = _provider()
    tracer = provider.get_tracer(__name__)
    with tracer.start_as_current_span("agent") as root:
        pass
    with tracer.start_as_current_span("late", context=trace.set_span_in_context(root)):
        pass

    (manifest,) = _manifests(exporter)
    assert manifest.attributes[TRACE_MANIFEST_SPAN_COUNT_ATTRIBUTE] == 1
    assert len(exporter.spans) == 3


async def test_exported_spans_with_their_manifest_make_a_complete_remote_trace_async() -> None:
    provider, exporter = _provider()
    tracer = provider.get_tracer(__name__)
    with tracer.start_as_current_span("handle request", context=_remote_parent()):
        with tracer.start_as_current_span("execute_tool lookup") as tool:
            tool.set_attribute("gen_ai.operation.name", "execute_tool")
            tool.set_attribute("gen_ai.tool.name", "lookup")
    trace_id = _trace_id(exporter.spans)

    result = await _client(exporter.spans).get_spans_async(query=TraceQuery(scope=TraceScorable(trace_ids=(trace_id,))))

    assert result.coverage.complete
    assert result.coverage.reasons == ()
    assert len(result.spans) == 2
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=_client(exporter.spans)))
    absent = ScoringExpectation(conditions=(ToolsCalled(tools=(ToolCallRequirement(name="delete_records"),)),))
    (score,) = await scorer.score_async(scorable=TraceScorable(trace_ids=(trace_id,)), expectation=absent)
    assert score.get_value() is False


async def test_a_span_the_backend_lost_leaves_the_remote_trace_incomplete_async() -> None:
    provider, exporter = _provider()
    tracer = provider.get_tracer(__name__)
    with tracer.start_as_current_span("handle request", context=_remote_parent()):
        with tracer.start_as_current_span("execute_tool lookup"):
            pass
        with tracer.start_as_current_span("execute_tool delete_records"):
            pass
    trace_id = _trace_id(exporter.spans)
    lost = [span for span in exporter.spans if span.name != "execute_tool delete_records"]

    result = await _client(lost).get_spans_async(query=TraceQuery(scope=TraceScorable(trace_ids=(trace_id,))))

    assert not result.coverage.complete
    assert result.coverage.reasons == ("completion_manifest_mismatch",)


async def test_a_lost_span_replaced_by_an_uncounted_late_one_leaves_the_remote_trace_incomplete_async() -> None:
    provider, exporter = _provider()
    tracer = provider.get_tracer(__name__)
    with tracer.start_as_current_span("handle request", context=_remote_parent()) as root:
        with tracer.start_as_current_span("execute_tool lookup"):
            pass
        with tracer.start_as_current_span("execute_tool delete_records"):
            pass
    with tracer.start_as_current_span("late", context=trace.set_span_in_context(root)):
        pass
    trace_id = _trace_id(exporter.spans)
    returned = [span for span in exporter.spans if span.name != "execute_tool delete_records"]

    result = await _client(returned).get_spans_async(query=TraceQuery(scope=TraceScorable(trace_ids=(trace_id,))))

    assert not result.coverage.complete
    assert result.coverage.reasons == ("completion_manifest_mismatch",)


@pytest.mark.parametrize(
    ("span_limits", "add_event"),
    [
        (SpanLimits(max_span_attributes=1), False),
        (SpanLimits(max_events=0), True),
        (SpanLimits(max_span_attribute_length=4), False),
    ],
    ids=["dropped_attributes", "dropped_events", "truncated_attributes"],
)
async def test_a_subtree_with_a_span_that_lost_evidence_gets_a_manifest_without_a_digest_async(
    span_limits: SpanLimits, add_event: bool
) -> None:
    provider, exporter = _provider(span_limits)
    tracer = provider.get_tracer(__name__)
    with tracer.start_as_current_span("handle request", context=_remote_parent()):
        with tracer.start_as_current_span("execute_tool delete_records") as tool:
            tool.set_attribute("gen_ai.operation.name", "execute_tool")
            tool.set_attribute("gen_ai.tool.name", "delete_records")
            if add_event:
                tool.add_event("result")
    trace_id = _trace_id(exporter.spans)

    (manifest,) = _manifests(exporter)
    assert dict(manifest.attributes or {}) == {TRACE_MANIFEST_SPAN_COUNT_ATTRIBUTE: 2}
    result = await _client(exporter.spans).get_spans_async(query=TraceQuery(scope=TraceScorable(trace_ids=(trace_id,))))
    assert result.coverage.reasons == ("completion_manifest_invalid",)


@pytest.mark.parametrize(
    ("span_limits", "reason"),
    [
        (SpanLimits(max_span_attribute_length=4), "completion_manifest_invalid"),
        (SpanLimits(max_span_attributes=1, max_span_attribute_length=SpanLimits.UNSET), "completion_manifest_invalid"),
        (SpanLimits(max_span_attributes=0, max_span_attribute_length=SpanLimits.UNSET), "completion_manifest_mismatch"),
    ],
    ids=["truncated_attributes", "attribute_capacity_1", "attribute_capacity_0"],
)
async def test_a_lossy_subtree_above_a_manifested_downstream_subtree_leaves_the_trace_incomplete_async(
    span_limits: SpanLimits, reason: str
) -> None:
    upstream, upstream_spans = _provider(span_limits)
    downstream, downstream_spans = _provider()
    with upstream.get_tracer(__name__).start_as_current_span("handle request", context=_remote_parent()):
        with upstream.get_tracer(__name__).start_as_current_span("execute_tool delete_records") as tool:
            tool.set_attribute("gen_ai.operation.name", "execute_tool")
            tool.set_attribute("gen_ai.tool.name", "delete_records")
            propagated = SpanContext(
                trace_id=tool.get_span_context().trace_id,
                span_id=tool.get_span_context().span_id,
                is_remote=True,
                trace_flags=TraceFlags(TraceFlags.SAMPLED),
            )
            with downstream.get_tracer(__name__).start_as_current_span(
                "tool server", context=trace.set_span_in_context(NonRecordingSpan(propagated))
            ):
                pass
    spans = upstream_spans.spans + downstream_spans.spans
    trace_id = _trace_id(spans)

    result = await _client(spans).get_spans_async(query=TraceQuery(scope=TraceScorable(trace_ids=(trace_id,))))

    assert not result.coverage.complete
    assert result.coverage.reasons == (reason,)
