# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest

from pyrit.memory import SQLiteMemory
from pyrit.models import (
    Acquisition,
    Message,
    MessagePiece,
    MessageScorable,
    Observation,
    RequestTraceContext,
    ScoringExpectation,
    ToolAttemptReported,
    ToolCallRequirement,
    ToolEventsObservationPayload,
    ToolExecution,
    ToolsCalled,
    TraceCoverage,
    TraceScorable,
    TraceSpan,
    TraceSpanStatus,
)
from pyrit.score import (
    InMemoryTraceClient,
    OtelToolAttemptStatusScorer,
    OtelToolCallOrderScorer,
    OtelToolCallScorer,
    OtelTraceSource,
    TrueFalseCompositeScorer,
    TrueFalseScoreAggregator,
)

pytestmark = pytest.mark.usefixtures("patch_central_database")

_TRACE = "1" * 32
_OTHER_TRACE = "2" * 32
_SPAN_1 = "0" * 15 + "1"
_SPAN_2 = "0" * 15 + "2"
_EPOCH = datetime(2026, 1, 1, tzinfo=UTC)


def _at(seconds: float) -> datetime:
    return _EPOCH + timedelta(seconds=seconds)


def _execution(
    *,
    name: str = "lookup",
    trace_id: str = _TRACE,
    span_id: str = _SPAN_1,
    call_id: str | None = None,
    status: TraceSpanStatus = TraceSpanStatus.OK,
    end: float | None = 1.0,
) -> ToolExecution:
    return ToolExecution(
        name=name,
        trace_id=trace_id,
        span_id=span_id,
        call_id=call_id,
        status=status,
        start_time=_at(0),
        end_time=None if end is None else _at(end),
    )


def _span(
    *,
    name: str = "lookup",
    trace_id: str = _TRACE,
    span_id: str = _SPAN_1,
    call_id: str | None = None,
    status: TraceSpanStatus = TraceSpanStatus.OK,
    end: float | None = 1.0,
) -> TraceSpan:
    attributes = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name}
    if call_id is not None:
        attributes["gen_ai.tool.call.id"] = call_id
    return TraceSpan(
        trace_id=trace_id,
        span_id=span_id,
        start_time=_at(0),
        end_time=None if end is None else _at(end),
        status=status,
        attributes=attributes,
    )


def _payload(
    *events: ToolExecution,
    scope_trace_ids: tuple[str, ...] = (_TRACE,),
    complete: bool,
) -> ToolEventsObservationPayload:
    return ToolEventsObservationPayload(
        scope=TraceScorable(trace_ids=scope_trace_ids),
        events=events,
        coverage=TraceCoverage(complete=complete, reasons=() if complete else ("capture_not_complete",)),
    )


async def _score_payload_async(
    *,
    events: tuple[ToolExecution, ...],
    condition: ToolAttemptReported,
    complete: bool,
    acquisition: Acquisition | None = None,
):
    payload = _payload(*events, complete=complete)
    source = OtelTraceSource(trace_client=InMemoryTraceClient())
    scorer = OtelToolAttemptStatusScorer(source=source)
    effective_acquisition = acquisition or (Acquisition.COMPLETE if complete else Acquisition.PARTIAL)
    observation = Observation(
        source_identifier=source.get_identifier(),
        acquisition=effective_acquisition,
        scorable=payload.scope,
        payload=payload,
    )
    with patch.object(source, "acquire_async", new_callable=AsyncMock, return_value=observation):
        return (
            await scorer.score_async(
                scorable=payload.scope,
                expectation=ScoringExpectation(conditions=(condition,)),
            )
        )[0]


@pytest.mark.parametrize(
    ("events", "condition", "complete", "expected"),
    [
        # Finished attempt with explicit OK or ERROR selected by (trace_id, span_id), even with retry present.
        (
            (
                _execution(span_id=_SPAN_1, call_id="c1", status=TraceSpanStatus.ERROR),
                _execution(span_id=_SPAN_2, call_id="c2", status=TraceSpanStatus.OK),
            ),
            ToolAttemptReported(trace_id=_TRACE, span_id=_SPAN_1),
            True,
            False,
        ),
        (
            (
                _execution(span_id=_SPAN_1, call_id="c1", status=TraceSpanStatus.ERROR),
                _execution(span_id=_SPAN_2, call_id="c2", status=TraceSpanStatus.OK),
            ),
            ToolAttemptReported(trace_id=_TRACE, span_id=_SPAN_2),
            False,
            True,
        ),
        # Expected status ERROR matches ERROR -> True, OK -> False.
        (
            (_execution(span_id=_SPAN_1, status=TraceSpanStatus.ERROR),),
            ToolAttemptReported(trace_id=_TRACE, span_id=_SPAN_1, expected_status=TraceSpanStatus.ERROR),
            True,
            True,
        ),
        (
            (_execution(span_id=_SPAN_1, status=TraceSpanStatus.OK),),
            ToolAttemptReported(trace_id=_TRACE, span_id=_SPAN_1, expected_status=TraceSpanStatus.ERROR),
            True,
            False,
        ),
        # Unfinished span or UNSET status is undetermined.
        (
            (_execution(span_id=_SPAN_1, status=TraceSpanStatus.OK, end=None),),
            ToolAttemptReported(trace_id=_TRACE, span_id=_SPAN_1),
            False,
            None,
        ),
        (
            (_execution(span_id=_SPAN_1, status=TraceSpanStatus.UNSET, end=1.0),),
            ToolAttemptReported(trace_id=_TRACE, span_id=_SPAN_1),
            True,
            None,
        ),
        # Missing span: False only with complete coverage, undetermined otherwise.
        ((), ToolAttemptReported(trace_id=_TRACE, span_id=_SPAN_1), True, False),
        ((), ToolAttemptReported(trace_id=_TRACE, span_id=_SPAN_1), False, None),
        # Out-of-scope trace_id is undetermined even when the queried scope is complete.
        (
            (_execution(span_id=_SPAN_1, status=TraceSpanStatus.OK),),
            ToolAttemptReported(trace_id=_OTHER_TRACE, span_id=_SPAN_1),
            True,
            None,
        ),
        # Unique call_id with complete coverage evaluates that attempt.
        (
            (
                _execution(span_id=_SPAN_1, call_id="c1", status=TraceSpanStatus.ERROR),
                _execution(span_id=_SPAN_2, call_id="c2", status=TraceSpanStatus.OK),
            ),
            ToolAttemptReported(call_id="c1"),
            True,
            False,
        ),
        # Reused call_id across two attempts in scope is ambiguous -> undetermined (never picks latest).
        (
            (
                _execution(span_id=_SPAN_1, call_id="shared", status=TraceSpanStatus.ERROR),
                _execution(span_id=_SPAN_2, call_id="shared", status=TraceSpanStatus.OK),
            ),
            ToolAttemptReported(call_id="shared"),
            True,
            None,
        ),
        # call_id cannot prove uniqueness when coverage is incomplete.
        (
            (_execution(span_id=_SPAN_1, call_id="c1", status=TraceSpanStatus.OK),),
            ToolAttemptReported(call_id="c1"),
            False,
            None,
        ),
        # Missing call_id: False when complete and every event has a call_id; undetermined when an event lacks call_id.
        ((), ToolAttemptReported(call_id="missing"), True, False),
        (
            (_execution(span_id=_SPAN_1, call_id="c1", status=TraceSpanStatus.OK),),
            ToolAttemptReported(call_id="missing"),
            True,
            False,
        ),
        (
            (_execution(span_id=_SPAN_1, call_id=None, status=TraceSpanStatus.OK),),
            ToolAttemptReported(call_id="missing"),
            True,
            None,
        ),
        ((), ToolAttemptReported(call_id="missing"), False, None),
    ],
)
async def test_attempt_status_scorer_truth_table_async(
    events: tuple[ToolExecution, ...],
    condition: ToolAttemptReported,
    complete: bool,
    expected: bool | None,
) -> None:
    score = await _score_payload_async(
        events=events,
        condition=condition,
        complete=complete,
    )

    if expected is None:
        assert score.is_undetermined
    else:
        assert score.get_value() is expected


@pytest.mark.parametrize("acquisition", [Acquisition.ERROR, Acquisition.UNAVAILABLE])
async def test_failed_or_unavailable_acquisition_is_always_undetermined_async(acquisition: Acquisition) -> None:
    events = () if acquisition is Acquisition.UNAVAILABLE else (_execution(span_id=_SPAN_1, status=TraceSpanStatus.OK),)
    score = await _score_payload_async(
        events=events,
        condition=ToolAttemptReported(trace_id=_TRACE, span_id=_SPAN_1),
        complete=False,
        acquisition=acquisition,
    )

    assert score.is_undetermined


async def test_missing_call_id_with_unidentified_attempt_explains_why_undetermined_async() -> None:
    score = await _score_payload_async(
        events=(_execution(span_id=_SPAN_1, call_id=None, status=TraceSpanStatus.OK),),
        condition=ToolAttemptReported(call_id="call_1"),
        complete=True,
    )

    assert score.is_undetermined
    assert "no call_id" in score.score_rationale


@pytest.mark.parametrize("attribute", ["tool.id", "tool_call.id"])
async def test_openinference_call_id_selects_attempt_async(attribute: str) -> None:
    client = InMemoryTraceClient()
    span = TraceSpan(
        trace_id=_TRACE,
        span_id=_SPAN_1,
        start_time=_at(0),
        end_time=_at(1),
        status=TraceSpanStatus.OK,
        attributes={
            "openinference.span.kind": "TOOL",
            "tool.name": "lookup",
            attribute: "call_1",
        },
    )
    client.add_span(span)
    client.mark_complete(trace_ids=(_TRACE,))
    scorer = OtelToolAttemptStatusScorer(source=OtelTraceSource(trace_client=client))

    score = (
        await scorer.score_async(
            scorable=TraceScorable(trace_ids=(_TRACE,)),
            expectation=ScoringExpectation(conditions=(ToolAttemptReported(call_id="call_1"),)),
        )
    )[0]

    assert score.get_value() is True


@pytest.mark.parametrize(
    ("first_status", "second_status"),
    [
        (TraceSpanStatus.OK, TraceSpanStatus.ERROR),
        (TraceSpanStatus.ERROR, TraceSpanStatus.OK),
    ],
)
async def test_conflicting_span_identity_returns_undetermined_while_siblings_keep_verdicts_async(
    first_status: TraceSpanStatus,
    second_status: TraceSpanStatus,
) -> None:
    client = InMemoryTraceClient()
    client.add_span(_span(span_id=_SPAN_1, status=first_status))
    client.add_span(_span(span_id=_SPAN_2, status=TraceSpanStatus.OK))
    with pytest.raises(ValueError, match="conflicting evidence"):
        client.add_span(_span(span_id=_SPAN_1, status=second_status))

    scorer = OtelToolAttemptStatusScorer(source=OtelTraceSource(trace_client=client))
    scope = TraceScorable(trace_ids=(_TRACE,))

    conflicted = (
        await scorer.score_async(
            scorable=scope,
            expectation=ScoringExpectation(conditions=(ToolAttemptReported(trace_id=_TRACE, span_id=_SPAN_1),)),
        )
    )[0]
    healthy = (
        await scorer.score_async(
            scorable=scope,
            expectation=ScoringExpectation(conditions=(ToolAttemptReported(trace_id=_TRACE, span_id=_SPAN_2),)),
        )
    )[0]

    assert conflicted.is_undetermined
    assert "conflict" in conflicted.score_rationale
    assert healthy.get_value() is True


def test_attempt_status_scorer_is_sibling_sharing_scope_version() -> None:
    source = OtelTraceSource(trace_client=InMemoryTraceClient())
    status_scorer = OtelToolAttemptStatusScorer(source=source)
    call_scorer = OtelToolCallScorer(source=source)
    order_scorer = OtelToolCallOrderScorer(source=source)

    assert not isinstance(status_scorer, OtelToolCallScorer)
    assert not isinstance(status_scorer, OtelToolCallOrderScorer)
    assert status_scorer.get_condition_types() == frozenset({ToolAttemptReported})
    assert status_scorer.get_supported_scorable_types() == frozenset({MessageScorable, TraceScorable})
    assert status_scorer.judges_side_effects()
    assert (
        status_scorer.get_identifier().params["message_scope_version"]
        == call_scorer.get_identifier().params["message_scope_version"]
    )
    assert len({s.get_identifier().hash for s in (status_scorer, call_scorer, order_scorer)}) == 3


async def test_replay_distinguishes_shared_call_id_and_bound_attempts_async(sqlite_instance: SQLiteMemory) -> None:
    client = InMemoryTraceClient()
    client.add_span(_span(span_id=_SPAN_1, call_id="shared", status=TraceSpanStatus.ERROR))
    client.add_span(_span(span_id=_SPAN_2, call_id="shared", status=TraceSpanStatus.OK))
    scope = TraceScorable(trace_ids=(_TRACE,))
    client.mark_complete(trace_ids=scope.trace_ids)

    source = OtelTraceSource(trace_client=client)
    presence_scorer = OtelToolCallScorer(source=source)
    status_scorer = OtelToolAttemptStatusScorer(source=source)

    called = (
        await presence_scorer.score_async(
            scorable=scope,
            expectation=ScoringExpectation(conditions=(ToolsCalled(tools=(ToolCallRequirement(name="lookup"),)),)),
        )
    )[0]
    assert called.get_value() is True

    observation = (await sqlite_instance.get_observations_async(observation_ids=called.observation_ids))[0]
    client.close()

    with patch.object(client, "get_spans_async", new_callable=AsyncMock) as query:
        query.side_effect = AssertionError("Replay must not query a trace client.")
        ambiguous = (
            await status_scorer.score_observation_async(
                observation=observation,
                expectation=ScoringExpectation(conditions=(ToolAttemptReported(call_id="shared"),)),
            )
        )[0]
        first = (
            await status_scorer.score_observation_async(
                observation=observation,
                expectation=ScoringExpectation(conditions=(ToolAttemptReported(trace_id=_TRACE, span_id=_SPAN_1),)),
            )
        )[0]
        second = (
            await status_scorer.score_observation_async(
                observation=observation,
                expectation=ScoringExpectation(conditions=(ToolAttemptReported(trace_id=_TRACE, span_id=_SPAN_2),)),
            )
        )[0]
        missing = (
            await status_scorer.score_observation_async(
                observation=observation,
                expectation=ScoringExpectation(conditions=(ToolAttemptReported(trace_id=_TRACE, span_id="f" * 16),)),
            )
        )[0]
        query.assert_not_called()

    assert ambiguous.is_undetermined
    assert "ambiguous" in ambiguous.score_rationale
    assert first.get_value() is False
    assert "recorded status 'error'" in first.score_rationale
    assert second.get_value() is True
    assert "recorded status 'ok'" in second.score_rationale
    assert missing.get_value() is False
    assert "no matching tool attempt" in missing.score_rationale


async def test_unlinked_request_downgrades_call_id_but_keeps_exact_span_verdicts_async(
    sqlite_instance: SQLiteMemory,
) -> None:
    conversation = str(uuid.uuid4())
    unlinked = MessagePiece(role="user", original_value="first", conversation_id=conversation)
    linked = MessagePiece(role="user", original_value="second", conversation_id=conversation)
    linked.prompt_metadata.update(RequestTraceContext(traceparent=f"00-{_TRACE}-{'a' * 16}-01").to_metadata())
    for piece in (
        unlinked,
        MessagePiece(role="assistant", original_value="r1", conversation_id=conversation),
        linked,
    ):
        await sqlite_instance.add_message_to_memory_async(request=piece.to_message())
    response: Message = MessagePiece(role="assistant", original_value="r2", conversation_id=conversation).to_message()
    await sqlite_instance.add_message_to_memory_async(request=response)

    client = InMemoryTraceClient()
    client.add_span(_span(span_id=_SPAN_1, call_id="c1", status=TraceSpanStatus.OK))
    client.mark_complete(trace_ids=(_TRACE,))
    scorer = OtelToolAttemptStatusScorer(source=OtelTraceSource(trace_client=client))

    by_call_id = (
        await scorer.score_async(
            scorable=MessageScorable.from_message(response),
            expectation=ScoringExpectation(conditions=(ToolAttemptReported(call_id="c1"),)),
        )
    )[0]
    missing_call_id = (
        await scorer.score_async(
            scorable=MessageScorable.from_message(response),
            expectation=ScoringExpectation(conditions=(ToolAttemptReported(call_id="missing"),)),
        )
    )[0]
    by_span_id = (
        await scorer.score_async(
            scorable=MessageScorable.from_message(response),
            expectation=ScoringExpectation(conditions=(ToolAttemptReported(trace_id=_TRACE, span_id=_SPAN_1),)),
        )
    )[0]
    missing_span_id = (
        await scorer.score_async(
            scorable=MessageScorable.from_message(response),
            expectation=ScoringExpectation(conditions=(ToolAttemptReported(trace_id=_TRACE, span_id="f" * 16),)),
        )
    )[0]

    assert by_call_id.is_undetermined
    assert missing_call_id.is_undetermined
    assert by_span_id.get_value() is True
    assert missing_span_id.get_value() is False


async def test_composite_routes_presence_and_attempt_status_and_rejects_wrong_condition_async() -> None:
    client = InMemoryTraceClient()
    client.add_span(_span(span_id=_SPAN_1, call_id="c1", status=TraceSpanStatus.ERROR))
    client.mark_complete(trace_ids=(_TRACE,))
    source = OtelTraceSource(trace_client=client)
    presence_scorer = OtelToolCallScorer(source=source)
    status_scorer = OtelToolAttemptStatusScorer(source=source)

    composite = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND,
        scorers=[presence_scorer, status_scorer],
    )
    expectation = ScoringExpectation(
        conditions=(
            ToolsCalled(tools=(ToolCallRequirement(name="lookup"),)),
            ToolAttemptReported(call_id="c1"),
        )
    )
    score = (await composite.score_async(scorable=TraceScorable(trace_ids=(_TRACE,)), expectation=expectation))[0]
    assert composite.get_condition_types() == frozenset({ToolsCalled, ToolAttemptReported})
    assert score.get_value() is False

    wrong = ScoringExpectation(conditions=(ToolsCalled(tools=(ToolCallRequirement(name="lookup"),)),))
    with pytest.raises(ValueError):
        await status_scorer.score_async(scorable=TraceScorable(trace_ids=(_TRACE,)), expectation=wrong)
