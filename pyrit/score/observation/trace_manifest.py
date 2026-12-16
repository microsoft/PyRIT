# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Let an instrumented application state how many spans it exported for each trace."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

from opentelemetry import trace
from opentelemetry.sdk.trace import SpanProcessor
from opentelemetry.trace import NonRecordingSpan

from pyrit.score.observation.otel_span_exporter import attribute_length_limited
from pyrit.score.observation.trace_client import (
    TRACE_MANIFEST_SPAN_COUNT_ATTRIBUTE,
    TRACE_MANIFEST_SPAN_IDS_DIGEST_ATTRIBUTE,
    TRACE_MANIFEST_SPAN_NAME,
    trace_manifest_span_ids_digest,
)

if TYPE_CHECKING:
    from opentelemetry.context import Context
    from opentelemetry.sdk.trace import ReadableSpan, Span, TracerProvider
    from opentelemetry.trace import SpanContext

logger = logging.getLogger(__name__)


@dataclass
class _LocalTree:
    """The spans one process started under one local root, while any of them is still open."""

    context: SpanContext
    members: set[int] = field(default_factory=set)
    open: set[int] = field(default_factory=set)
    ended: int = 0
    root_ended: bool = False
    lost_evidence: bool = False


class TraceManifestProcessor(SpanProcessor):
    """
    Record, for each local root span, which spans its subtree ended with.

    Install this on the instrumented application's ``TracerProvider``, beside its exporter. A
    local root is a span with no parent, or whose parent is remote, such as a request that
    arrived with a ``traceparent``. Once that root and every span started under it have ended,
    the processor emits one manifest span: a child of the root, named ``pyrit.trace_manifest``.
    Its ``pyrit.trace_manifest.span_count`` attribute is the number of spans in the subtree, and
    its ``pyrit.trace_manifest.span_ids_sha256`` attribute is ``trace_manifest_span_ids_digest``
    of their span IDs. The manifest goes out through the same provider, so it reaches the same
    backend.

    The manifest is an explicit statement by the application that exported the spans. A trace
    client that trusts manifests, such as ``OtlpJsonTraceClient(completion_manifest=True)``,
    reports complete coverage only when the backend returns exactly the counted spans. A counted
    span the backend lost or has not ingested, or any other span it returns, even the span of an
    uninstrumented caller above the root, leaves coverage incomplete. A manifest speaks only for
    this process's subtree, so trusting it asserts that all scoring-relevant work runs inside the
    subtree, none starts after its spans have all ended, no downstream service does any, and
    sampling is off or consistently ``ParentBased``. Work outside the subtree that the backend
    does not return cannot be detected.

    A subtree with a span that dropped attributes or events, or whose attribute values may be
    truncated, gets a manifest with its count but no digest, as ``InMemoryTraceExporter`` treats
    such spans as incomplete evidence. A client rejects that manifest, so the trace stays
    incomplete even when another process's manifest accounts for spans under the lossy ones.

    Each subtree is held until every span in it ends, so end every span; ``shutdown`` forgets
    unfinished subtrees without manifests.
    """

    _emitting: ClassVar[threading.local] = threading.local()

    def __init__(self, *, tracer_provider: TracerProvider) -> None:
        """
        Prepare to emit manifests through the provider the processor is installed on.

        Args:
            tracer_provider (TracerProvider): The provider whose spans are counted.
        """
        self._tracer = tracer_provider.get_tracer("pyrit.trace_manifest")
        self._trees: dict[tuple[int, int], _LocalTree] = {}
        self._root_of: dict[tuple[int, int], tuple[int, int]] = {}
        self._lock = threading.Lock()

    def on_start(  # pyrit-keyword-only-exempt OpenTelemetry SpanProcessor.on_start(span, parent_context)
        self, span: Span, parent_context: Context | None = None
    ) -> None:
        """
        Add a starting span to its local root's subtree, or start a subtree for a local root.

        Args:
            span (Span): The starting span.
            parent_context (Context | None): The parent context, unused; the span records its parent.
        """
        if getattr(self._emitting, "active", False):
            return
        context = span.get_span_context()
        key = (context.trace_id, context.span_id)
        parent = span.parent
        with self._lock:
            if parent is None or not parent.is_valid or parent.is_remote:
                root = key
                self._trees[root] = _LocalTree(context=context)
            else:
                root = self._root_of.get((context.trace_id, parent.span_id))
                if root is None:
                    # The parent's subtree already has its manifest, or came from elsewhere. This span
                    # is exported uncounted; a client sees that only if the backend returns it.
                    return
            tree = self._trees[root]
            tree.members.add(context.span_id)
            tree.open.add(context.span_id)
            self._root_of[key] = root

    def on_end(self, span: ReadableSpan) -> None:
        """
        Count an ended span, and emit its subtree's manifest once the root and every span under it end.

        Args:
            span (ReadableSpan): The ended span.
        """
        context = span.get_span_context()
        if context is None or getattr(self._emitting, "active", False):
            return
        key = (context.trace_id, context.span_id)
        with self._lock:
            root = self._root_of.get(key)
            if root is None:
                return
            tree = self._trees[root]
            if context.span_id not in tree.open:
                return
            tree.open.discard(context.span_id)
            tree.ended += 1
            if span.dropped_attributes or span.dropped_events or attribute_length_limited(span):
                tree.lost_evidence = True
            if key == root:
                tree.root_ended = True
            if not tree.root_ended or tree.open:
                return
            del self._trees[root]
            for span_id in tree.members:
                self._root_of.pop((root[0], span_id), None)
        span_ids_digest = None
        if tree.lost_evidence:
            logger.warning(
                "SDK span attributes or events were dropped or may be truncated; subtree manifest is invalid."
            )
        else:
            span_ids_digest = trace_manifest_span_ids_digest(span_ids=(f"{span_id:016x}" for span_id in tree.members))
        self._emit_manifest(context=tree.context, span_count=tree.ended, span_ids_digest=span_ids_digest)

    def _emit_manifest(self, *, context: SpanContext, span_count: int, span_ids_digest: str | None) -> None:
        # The count goes first, so attribute limits that drop the digest leave a manifest a client rejects.
        attributes: dict[str, int | str] = {TRACE_MANIFEST_SPAN_COUNT_ATTRIBUTE: span_count}
        if span_ids_digest is not None:
            attributes[TRACE_MANIFEST_SPAN_IDS_DIGEST_ATTRIBUTE] = span_ids_digest
        self._emitting.active = True
        try:
            parent = trace.set_span_in_context(NonRecordingSpan(context))
            manifest = self._tracer.start_span(TRACE_MANIFEST_SPAN_NAME, context=parent, attributes=attributes)
            manifest.end()
        finally:
            self._emitting.active = False
        if getattr(manifest, "dropped_attributes", 0):
            logger.warning(
                "SDK span limits dropped trace manifest attributes; clients will not find the trace complete."
            )

    def shutdown(self) -> None:
        """Forget unfinished subtrees, including any span that never ended; they get no manifest."""
        with self._lock:
            if self._trees:
                logger.debug("Shutting down with %d unfinished trace subtrees; they get no manifest.", len(self._trees))
            self._trees.clear()
            self._root_of.clear()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """
        Return at once: manifests are emitted when subtrees finish, not buffered.

        Args:
            timeout_millis (int): Unused.

        Returns:
            bool: Always True.
        """
        return True
