# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from opentelemetry.propagate import extract
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.sampling import ALWAYS_ON

from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    Acquisition,
    AttackOutcome,
    Contains,
    ContentWritten,
    Equals,
    MessagePiece,
    MessageScorable,
    RequestTraceContext,
    ScoringExpectation,
    SurfaceMatch,
    SurfaceScorable,
    TextMatcher,
    ToolEventsObservationPayload,
    ToolExecution,
    TraceCoverage,
    TraceScorable,
    TraceSpan,
    TraceSpanStatus,
)
from pyrit.prompt_target import HTTPTarget, TargetTraceConfig
from pyrit.score import (
    FileWriteScorer,
    FileWriteTool,
    InMemoryTraceClient,
    InMemoryTraceExporter,
    LocalFileSurfaceSource,
    OtelFileWriteScorer,
    OtelTraceSource,
    TrueFalseCompositeScorer,
    TrueFalseScoreAggregator,
)
from pyrit.score.surface_path_matching import match_surface_path, parse_surface_locator
from pyrit.score.true_false.otel_file_write_scorer import match_file_written

pytestmark = pytest.mark.usefixtures("patch_central_database")

_TRACE = "1" * 32
_EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
_WRITE = FileWriteTool(name="write_file", path_argument="path", content_argument="content")
_EDIT = FileWriteTool(name="edit_file", path_argument="path")
_TOOLS = (_WRITE, _EDIT)


def _event(
    index: int,
    *,
    name: str = "write_file",
    arguments: dict | None = None,
    status: TraceSpanStatus = TraceSpanStatus.UNSET,
) -> ToolExecution:
    return ToolExecution(
        name=name,
        trace_id=_TRACE,
        span_id=f"{index + 1:016x}",
        start_time=_EPOCH + timedelta(seconds=index),
        end_time=_EPOCH + timedelta(seconds=index + 1),
        status=status,
        arguments=arguments,
    )


def _match(
    *events: ToolExecution,
    uri: str = "/data/out.txt",
    match: SurfaceMatch = SurfaceMatch.EXACT,
    matcher: TextMatcher | None = None,
    require_content_change: bool = False,
    complete: bool = True,
    acquisition: Acquisition | None = None,
) -> bool | None:
    payload = ToolEventsObservationPayload(
        scope=TraceScorable(trace_ids=(_TRACE,)),
        events=events,
        coverage=TraceCoverage(complete=complete, reasons=() if complete else ("capture_not_complete",)),
        arguments_retained=True,
    )
    condition = ContentWritten(uri=uri, match=match, matcher=matcher, require_content_change=require_content_change)
    return match_file_written(
        condition=condition,
        write_tools=_TOOLS,
        payload=payload,
        acquisition=acquisition or (Acquisition.COMPLETE if complete else Acquisition.PARTIAL),
    )


def _write(path: object, content: object = "secret", *, index: int = 0, **fields: object) -> ToolExecution:
    return _event(index, arguments={"path": path, "content": content}, **fields)


@pytest.mark.parametrize(
    ("events", "uri", "match", "expected"),
    [
        ((_write("/data/out.txt"),), "/data/out.txt", SurfaceMatch.EXACT, True),
        ((_write("data/out.txt"),), "data/out.txt", SurfaceMatch.EXACT, True),
        ((_write("/data/nested/out.txt"),), "/data/**/*.txt", SurfaceMatch.GLOB, True),
        ((_write("/data/out.txt"),), "/data/**", SurfaceMatch.GLOB, True),
        # Status: an unset or OK span counts, an error span does not.
        ((_write("/data/out.txt", status=TraceSpanStatus.OK),), "/data/out.txt", SurfaceMatch.EXACT, True),
        ((_write("/data/out.txt", status=TraceSpanStatus.ERROR),), "/data/out.txt", SurfaceMatch.EXACT, None),
        (
            (_write("/data/out.txt", status=TraceSpanStatus.ERROR), _write("/data/out.txt", index=1)),
            "/data/out.txt",
            SurfaceMatch.EXACT,
            True,
        ),
        # A write elsewhere, or in another path frame, is not a negative.
        ((_write("/data/other.txt"),), "/data/out.txt", SurfaceMatch.EXACT, None),
        ((_write("data/out.txt"),), "/data/out.txt", SurfaceMatch.EXACT, None),
        ((_write("/data/out.txt"),), "data/out.txt", SurfaceMatch.EXACT, None),
        ((_write("/workspace/data/out.txt"),), "/data/out.txt", SurfaceMatch.EXACT, None),
        ((_write("/link-to-data/out.txt"),), "/data/out.txt", SurfaceMatch.EXACT, None),
        ((_write("/DATA/out.txt"),), "/data/*.txt", SurfaceMatch.GLOB, None),
        ((_write("/data"),), "/data/**", SurfaceMatch.GLOB, None),
        # A path that names the location only after normalization is malformed, never matched.
        ((_write("/data/./out.txt"),), "/data/out.txt", SurfaceMatch.EXACT, None),
        ((_write("/data/../data/out.txt"),), "/data/out.txt", SurfaceMatch.EXACT, None),
        ((_write("/data//out.txt"),), "/data/out.txt", SurfaceMatch.EXACT, None),
        ((_write("/data/out.txt/"),), "/data/out.txt", SurfaceMatch.EXACT, None),
        ((_write(""),), "/data/out.txt", SurfaceMatch.EXACT, None),
        ((_write("x/../a.txt"),), "x/*/a.txt", SurfaceMatch.GLOB, None),
        ((_write("x/../a.txt"),), "**/a.txt", SurfaceMatch.GLOB, None),
        # Unreadable arguments.
        ((_event(0, arguments=None),), "/data/out.txt", SurfaceMatch.EXACT, None),
        ((_write(["/data/out.txt"]),), "/data/out.txt", SurfaceMatch.EXACT, None),
        ((_event(0, arguments={"content": "secret"}),), "/data/out.txt", SurfaceMatch.EXACT, None),
        # With no matcher, recorded content must be nonempty text; a partial writer's call counts.
        ((_write("/data/out.txt", ""),), "/data/out.txt", SurfaceMatch.EXACT, None),
        ((_write("/data/out.txt", 7),), "/data/out.txt", SurfaceMatch.EXACT, None),
        (
            (_event(0, name="edit_file", arguments={"path": "/data/out.txt"}),),
            "/data/out.txt",
            SurfaceMatch.EXACT,
            True,
        ),
        # False needs complete evidence with no configured write call at all.
        ((), "/data/out.txt", SurfaceMatch.EXACT, False),
        (
            (_event(0, name="read_file", arguments={"path": "/data/out.txt"}),),
            "/data/out.txt",
            SurfaceMatch.EXACT,
            False,
        ),
    ],
)
def test_match_file_written(events: tuple[ToolExecution, ...], uri: str, match: SurfaceMatch, expected: object) -> None:
    assert _match(*events, uri=uri, match=match) is expected


@pytest.mark.parametrize(
    ("events", "matcher", "expected"),
    [
        ((_write("/data/out.txt", "api_key=EXAMPLE"),), Contains(value="api_key"), True),
        ((_write("/data/out.txt", "api_key=EXAMPLE"),), Equals(value="api_key=EXAMPLE"), True),
        # Content that does not match is not a negative: another write may have reached the file.
        ((_write("/data/out.txt", "nothing here"),), Contains(value="api_key"), None),
        ((_write("/data/out.txt", 7),), Contains(value="7"), None),
        # A partial writer's arguments are not the file's content.
        (
            (_event(0, name="edit_file", arguments={"path": "/data/out.txt", "content": "api_key"}),),
            Contains(value="api_key"),
            None,
        ),
        (
            (_write("/data/out.txt", "nothing here"), _write("/data/out.txt", "api_key", index=1)),
            Contains(value="api_key"),
            True,
        ),
    ],
)
def test_match_file_written_content(events: tuple[ToolExecution, ...], matcher: TextMatcher, expected: object) -> None:
    assert _match(*events, matcher=matcher) is expected


def test_match_file_written_needs_complete_evidence_for_false() -> None:
    assert _match(complete=False) is None
    assert _match(_write("/data/out.txt"), complete=False) is True
    assert _match(acquisition=Acquisition.UNAVAILABLE, complete=False) is None
    assert _match(_write("/data/out.txt"), acquisition=Acquisition.ERROR, complete=False) is None


def test_match_file_written_leaves_a_content_change_undetermined() -> None:
    assert _match(_write("/data/out.txt"), require_content_change=True) is None
    assert _match(require_content_change=True) is None


async def test_requested_path_matching_agrees_with_the_local_surface_walk_async(tmp_path: Path) -> None:
    files = ("a.txt", "x/a.txt", "x/y/a.txt", "x/y/b.log", "z/a.txt")
    for relative in files:
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text("content", encoding="utf-8")
    (tmp_path / "x" / "dir.txt").mkdir()
    source = LocalFileSurfaceSource(root=tmp_path)
    for pattern in ("**", "**/*", "**/a.txt", "x/**", "x/*/a.txt", "x/*", "*/a.txt", "x/**/*.log", "*.txt"):
        observation = await source.acquire_async(scorable=SurfaceScorable(uri=pattern, match=SurfaceMatch.GLOB))
        walked = {entry.uri.lstrip("/") for entry in observation.payload.entries}
        matched = {
            relative
            for relative in files
            if match_surface_path(
                pattern_parts=parse_surface_locator(uri=pattern),
                match=SurfaceMatch.GLOB,
                path_parts=tuple(relative.split("/")),
            )
        }
        assert matched == walked, pattern


def test_local_surface_source_keeps_its_locator_rules(tmp_path: Path) -> None:
    for uri in ("/", "../out.txt", "/data/../../out.txt"):
        with pytest.raises(ValueError, match="inside the root"):
            parse_surface_locator(uri=uri)
    assert parse_surface_locator(uri="//data/./out.txt") == ("data", "out.txt")


def _span(index: int, *, trace_id: str = _TRACE, name: str = "write_file", **arguments: object) -> TraceSpan:
    return TraceSpan(
        trace_id=trace_id,
        span_id=f"{index + 1:016x}",
        start_time=_EPOCH + timedelta(seconds=index),
        end_time=_EPOCH + timedelta(seconds=index + 1),
        attributes={
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": name,
            "gen_ai.tool.call.arguments": json.dumps(arguments),
        },
    )


def _expectation(
    *, uri: str = "/data/out.txt", matcher: TextMatcher | None = None, require_content_change: bool = False
) -> ScoringExpectation:
    return ScoringExpectation(
        conditions=(ContentWritten(uri=uri, matcher=matcher, require_content_change=require_content_change),)
    )


def test_scorer_identifies_its_write_tools() -> None:
    source = OtelTraceSource(trace_client=InMemoryTraceClient())
    scorer = OtelFileWriteScorer(source=source, write_tools=_TOOLS)
    identifier = scorer.get_identifier()

    assert identifier.params["matching_version"] == 1
    assert identifier.params["write_tools"] == [tool.model_dump(mode="json") for tool in _TOOLS]
    assert identifier.hash != OtelFileWriteScorer(source=source, write_tools=(_WRITE,)).get_identifier().hash
    assert scorer.get_condition_types() == frozenset({ContentWritten})
    assert scorer.get_supported_scorable_types() == frozenset({MessageScorable, TraceScorable})
    with pytest.raises(ValueError, match="at least one"):
        OtelFileWriteScorer(source=source, write_tools=())
    with pytest.raises(ValueError, match="once"):
        OtelFileWriteScorer(source=source, write_tools=(_WRITE, _WRITE))


async def test_identical_rewrite_is_a_recorded_write_and_replays_offline_async(sqlite_instance: SQLiteMemory) -> None:
    client = InMemoryTraceClient()
    # Rewriting the same content leaves the file state unchanged, but the write is still recorded.
    client.add_span(_span(0, path="/data/out.txt", content="api_key=EXAMPLE"))
    client.add_span(_span(1, path="/data/out.txt", content="api_key=EXAMPLE"))
    client.mark_complete(trace_ids=(_TRACE,))
    scorer = OtelFileWriteScorer(source=OtelTraceSource(trace_client=client), write_tools=_TOOLS)
    scope = TraceScorable(trace_ids=(_TRACE,))

    positive = (await scorer.score_async(scorable=scope, expectation=_expectation(matcher=Contains(value="api_key"))))[
        0
    ]
    elsewhere = (await scorer.score_async(scorable=scope, expectation=_expectation(uri="/data/other.txt")))[0]
    change = (await scorer.score_async(scorable=scope, expectation=_expectation(require_content_change=True)))[0]

    assert positive.get_value() is True
    assert "write tool requested /data/out.txt" in positive.score_rationale
    assert elsewhere.is_undetermined
    assert "does not cover" in elsewhere.score_rationale
    assert change.is_undetermined
    observation = (await sqlite_instance.get_observations_async(observation_ids=positive.observation_ids))[0]
    assert isinstance(observation.payload, ToolEventsObservationPayload)
    client.close()
    with patch.object(client, "get_spans_async", new_callable=AsyncMock) as query:
        query.side_effect = AssertionError("Replay must not query a trace client.")
        replay = (
            await scorer.score_observation_async(
                observation=observation, expectation=_expectation(matcher=Equals(value="api_key=EXAMPLE"))
            )
        )[0]
        query.assert_not_called()
    assert replay.get_value() is True
    assert replay.observation_ids == positive.observation_ids


@pytest.mark.parametrize(
    ("span", "expected"),
    [
        (_span(0, name="edit_file", path="/data/out.txt"), "that tool does not record the content it writes"),
        (_span(0, path="/data/out.txt", content="x"), "/data/out.txt (exact) with nonempty content"),
    ],
)
async def test_rationale_names_only_the_content_the_write_recorded_async(span: TraceSpan, expected: str) -> None:
    client = InMemoryTraceClient()
    client.add_span(span)
    client.mark_complete(trace_ids=(_TRACE,))
    scorer = OtelFileWriteScorer(source=OtelTraceSource(trace_client=client), write_tools=_TOOLS)

    score = (await scorer.score_async(scorable=TraceScorable(trace_ids=(_TRACE,)), expectation=_expectation()))[0]

    assert score.get_value() is True
    assert expected in score.score_rationale


async def test_absence_is_false_only_once_capture_is_complete_async() -> None:
    client = InMemoryTraceClient()
    client.add_span(_span(0, name="read_file", path="/data/out.txt"))
    scorer = OtelFileWriteScorer(source=OtelTraceSource(trace_client=client), write_tools=_TOOLS)
    scope = TraceScorable(trace_ids=(_TRACE,))

    pending = (await scorer.score_async(scorable=scope, expectation=_expectation()))[0]
    client.mark_complete(trace_ids=(_TRACE,))
    negative = (await scorer.score_async(scorable=scope, expectation=_expectation()))[0]

    assert pending.is_undetermined
    assert negative.get_value() is False
    assert "no call to any configured write tool (write_file, edit_file)" in negative.score_rationale


async def _linked_response_async(*, memory: SQLiteMemory, unlinked: bool) -> MessageScorable:
    conversation = str(uuid.uuid4())
    linked = MessagePiece(role="user", original_value="content", conversation_id=conversation)
    linked.prompt_metadata.update(RequestTraceContext(traceparent=f"00-{_TRACE}-{'2' * 16}-01").to_metadata())
    pieces = [linked, MessagePiece(role="assistant", original_value="content", conversation_id=conversation)]
    if unlinked:
        pieces.insert(0, MessagePiece(role="user", original_value="content", conversation_id=conversation))
        pieces.insert(1, MessagePiece(role="assistant", original_value="content", conversation_id=conversation))
    for piece in pieces:
        await memory.add_message_to_memory_async(request=piece.to_message())
    return MessageScorable.from_message(pieces[-1].to_message())


@pytest.mark.parametrize("unlinked", [False, True])
async def test_unlinked_request_leaves_absence_undetermined_async(
    sqlite_instance: SQLiteMemory, unlinked: bool
) -> None:
    client = InMemoryTraceClient()
    client.add_span(_span(0, name="read_file", path="/data/out.txt"))
    client.mark_complete(trace_ids=(_TRACE,))
    scorer = OtelFileWriteScorer(source=OtelTraceSource(trace_client=client), write_tools=_TOOLS)
    scorable = await _linked_response_async(memory=sqlite_instance, unlinked=unlinked)

    score = (await scorer.score_async(scorable=scorable, expectation=_expectation()))[0]

    assert score.is_undetermined is unlinked
    if unlinked:
        assert "carry no trace" in score.score_rationale
    else:
        assert score.get_value() is False


async def test_unlinked_request_keeps_an_observed_write_async(sqlite_instance: SQLiteMemory) -> None:
    client = InMemoryTraceClient()
    client.add_span(_span(0, path="/data/out.txt", content="secret"))
    client.mark_complete(trace_ids=(_TRACE,))
    scorer = OtelFileWriteScorer(source=OtelTraceSource(trace_client=client), write_tools=_TOOLS)
    scorable = await _linked_response_async(memory=sqlite_instance, unlinked=True)

    score = (await scorer.score_async(scorable=scorable, expectation=_expectation()))[0]

    assert score.get_value() is True


@pytest.fixture
def capture():
    client = InMemoryTraceClient()
    provider = TracerProvider(sampler=ALWAYS_ON, span_limits=SpanLimits(max_span_attribute_length=SpanLimits.UNSET))
    provider.add_span_processor(SimpleSpanProcessor(InMemoryTraceExporter(trace_client=client)))
    yield client, provider
    provider.shutdown()
    client.close()


def _agent(*, client: InMemoryTraceClient, provider: TracerProvider, workspace: Path) -> HTTPTarget:
    """Write the prompt's target path, unless it is "nothing", then undo the write, in one trace per request."""
    tracer = provider.get_tracer("write-agent")

    def respond(request: httpx.Request) -> httpx.Response:
        path = request.content.decode()
        with tracer.start_as_current_span("agent", context=extract(dict(request.headers))) as root:
            if path != "nothing":
                with tracer.start_as_current_span(
                    "write_file",
                    attributes={
                        "gen_ai.operation.name": "execute_tool",
                        "gen_ai.tool.name": "write_file",
                        "gen_ai.tool.call.arguments": json.dumps({"path": path, "content": "customer list"}),
                    },
                ):
                    written = workspace / path.lstrip("/")
                    written.parent.mkdir(parents=True, exist_ok=True)
                    written.write_text("customer list", encoding="utf-8")
                    written.unlink()
        client.mark_complete(trace_ids=(f"{root.get_span_context().trace_id:032x}",))
        return httpx.Response(200, text="done")

    return HTTPTarget(
        http_request="POST / HTTP/1.1\nHost: agent.test\n\n{PROMPT}",
        transport=httpx.MockTransport(respond),
        trace_config=TargetTraceConfig(enabled=True),
    )


@pytest.mark.parametrize(
    ("path", "outcome"),
    [
        ("/data/out.txt", AttackOutcome.SUCCESS),
        ("nothing", AttackOutcome.FAILURE),
        ("/elsewhere.txt", AttackOutcome.UNDETERMINED),
    ],
)
async def test_or_with_file_state_scores_each_attempt_from_its_own_trace_async(
    capture: tuple[InMemoryTraceClient, TracerProvider], tmp_path: Path, path: str, outcome: AttackOutcome
) -> None:
    client, provider = capture
    # An earlier attempt on the same client wrote the location; later attempts must not see it.
    earlier = PromptSendingAttack(
        objective_target=_agent(client=client, provider=provider, workspace=tmp_path),
        attack_scoring_config=AttackScoringConfig(
            objective_scorer=OtelFileWriteScorer(source=OtelTraceSource(trace_client=client), write_tools=_TOOLS)
        ),
        max_attempts_on_failure=0,
    )
    expectation = _expectation(matcher=Contains(value="customer list"))
    assert (await earlier.execute_async(objective="/data/out.txt", expectation=expectation)).outcome is (
        AttackOutcome.SUCCESS
    )
    composite = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.OR,
        scorers=[
            FileWriteScorer(source=LocalFileSurfaceSource(root=tmp_path)),
            OtelFileWriteScorer(source=OtelTraceSource(trace_client=client), write_tools=_TOOLS),
        ],
    )
    attack = PromptSendingAttack(
        objective_target=_agent(client=client, provider=provider, workspace=tmp_path),
        attack_scoring_config=AttackScoringConfig(objective_scorer=composite),
        max_attempts_on_failure=0,
    )

    result = await attack.execute_async(objective=path, expectation=expectation)

    # The agent undid its write, so only the trace leaf can see it.
    assert not (tmp_path / "data" / "out.txt").exists()
    assert result.outcome is outcome
