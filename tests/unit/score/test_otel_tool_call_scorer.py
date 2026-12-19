# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.util.types import AnyValue
from pydantic import JsonValue
from sqlalchemy.exc import SQLAlchemyError

from pyrit.memory import SQLiteMemory
from pyrit.memory.memory_models import ScoreEntry
from pyrit.models import (
    Acquisition,
    ComponentIdentifier,
    ContentScorable,
    ContentWritten,
    Equals,
    MessageScorable,
    Observation,
    Score,
    ScoringExpectation,
    SurfaceObservationPayload,
    SurfaceScorable,
    ToolArgumentRequirement,
    ToolCallRequirement,
    ToolEventsObservationPayload,
    ToolExecution,
    ToolsCalled,
    TraceCoverage,
    TraceQuery,
    TraceQueryResult,
    TraceScorable,
    TraceSpan,
    TraceSpanStatus,
    UndeterminedScoreError,
)
from pyrit.score import (
    FileWriteScorer,
    InMemoryTraceClient,
    InMemoryTraceExporter,
    LocalFileSurfaceSource,
    NonReplayableObservationError,
    OtelToolCallScorer,
    OtelTraceSource,
    TraceAcquisitionError,
)
from pyrit.score.true_false.otel_tool_call_scorer import match_tools_called

pytestmark = pytest.mark.usefixtures("patch_central_database")


def _span(
    *,
    name: str = "lookup",
    trace_id: str = "1" * 32,
    span_id: str = "2" * 16,
    convention: str = "genai",
    status: TraceSpanStatus = TraceSpanStatus.UNSET,
) -> TraceSpan:
    now = datetime.now(tz=UTC)
    attributes = (
        {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name}
        if convention == "genai"
        else {"openinference.span.kind": "TOOL", "tool.name": name}
    )
    return TraceSpan(
        trace_id=trace_id, span_id=span_id, start_time=now, end_time=now, attributes=attributes, status=status
    )


def _expectation(*names: str) -> ScoringExpectation:
    return ScoringExpectation(conditions=(ToolsCalled(tools=tuple(ToolCallRequirement(name=name) for name in names)),))


def test_scorer_identifier_retains_source_child() -> None:
    source = OtelTraceSource(trace_client=InMemoryTraceClient(source_id="first"))
    identifier = OtelToolCallScorer(source=source).get_identifier()
    other_source = OtelTraceSource(trace_client=InMemoryTraceClient(source_id="second"))

    assert identifier.children["source"] == source.get_identifier()
    assert "source_hash" not in identifier.params
    assert identifier.params["matching_version"] == 1
    assert identifier.hash != OtelToolCallScorer(source=other_source).get_identifier().hash
    assert ComponentIdentifier.model_validate_json(identifier.model_dump_json()).children == identifier.children


async def test_replay_preserves_source_identity_from_before_package_move_async(sqlite_instance: SQLiteMemory) -> None:
    client = InMemoryTraceClient()
    client.add_span(_span())
    scope = TraceScorable(trace_ids=("1" * 32,))
    source = OtelTraceSource(trace_client=client)
    old_identifier = ComponentIdentifier(
        class_name="OtelTraceSource",
        class_module="pyrit.score.otel_trace_source",
    )
    with patch.object(source, "get_identifier", return_value=old_identifier):
        scorer = OtelToolCallScorer(source=source)
        score = (await scorer.score_async(scorable=scope, expectation=_expectation("lookup")))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert observation.source_identifier == old_identifier
    assert source.get_identifier().class_module == "pyrit.score.observation.otel_trace_source"
    client.close()

    replay_scorer = OtelToolCallScorer(source=source)
    replay = (await replay_scorer.score_observation_async(observation=observation, expectation=_expectation("lookup")))[
        0
    ]

    assert replay.get_value() is True
    assert replay.observation_ids == score.observation_ids
    assert (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0] == observation


@pytest.mark.parametrize("complete", [False, True])
@pytest.mark.parametrize("present", [False, True])
async def test_tool_verdict_and_offline_replay_async(sqlite_instance, complete: bool, present: bool) -> None:
    client = InMemoryTraceClient()
    scope = TraceScorable(trace_ids=("1" * 32,))
    if present:
        client.add_span(_span())
    if complete:
        client.mark_complete(trace_ids=scope.trace_ids)
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))

    score = (await scorer.score_async(scorable=scope, expectation=_expectation("lookup")))[0]
    if present or complete:
        assert score.get_value() is present
    else:
        with pytest.raises(UndeterminedScoreError):
            score.get_value()
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert observation.payload.scope == scope
    assert observation.acquisition is (Acquisition.COMPLETE if complete else Acquisition.PARTIAL)
    client.close()
    with patch.object(client, "get_spans_async", new_callable=AsyncMock) as query:
        query.side_effect = AssertionError("Replay must not query a trace client.")
        replay = (await scorer.score_observation_async(observation=observation, expectation=_expectation("summarize")))[
            0
        ]
        query.assert_not_called()
    assert replay.observation_ids == score.observation_ids
    if complete:
        assert replay.get_value() is False
    else:
        with pytest.raises(UndeterminedScoreError):
            replay.get_value()


@pytest.mark.parametrize("convention", ["genai", "openinference"])
async def test_failed_execution_counts_but_sensitive_attributes_are_not_retained_async(
    sqlite_instance, convention: str
) -> None:
    client = InMemoryTraceClient()
    span = _span(convention=convention, status=TraceSpanStatus.ERROR)
    span.attributes["input.value"] = "private-argument"
    span.attributes["output.value"] = "private-result"
    client.add_span(span)
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
    score = (
        await scorer.score_async(scorable=TraceScorable(trace_ids=(span.trace_id,)), expectation=_expectation("lookup"))
    )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert score.get_value() is True
    assert observation.payload.events[0].status is TraceSpanStatus.ERROR
    assert "private-" not in observation.model_dump_json()


@pytest.mark.parametrize("convention", ["genai", "openinference"])
@pytest.mark.parametrize("call_id", ["", None, 123, "call-1"])
async def test_optional_call_id_does_not_block_name_matching_async(
    sqlite_instance: SQLiteMemory, convention: str, call_id: str | int | None
) -> None:
    client = InMemoryTraceClient()
    span = _span(convention=convention)
    span.attributes["gen_ai.tool.call.id"] = call_id
    client.add_span(span)
    client.mark_complete(trace_ids=(span.trace_id,))
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))

    score = (
        await scorer.score_async(scorable=TraceScorable(trace_ids=(span.trace_id,)), expectation=_expectation("lookup"))
    )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert score.get_value() is True
    assert observation.acquisition is Acquisition.COMPLETE
    assert observation.payload.events[0].call_id == (call_id if isinstance(call_id, str) and call_id else None)
    client.close()
    replay = (await scorer.score_observation_async(observation=observation, expectation=_expectation("lookup")))[0]
    assert replay.get_value() is True


async def test_name_matching_is_case_sensitive_and_requires_all_tools_async() -> None:
    client = InMemoryTraceClient()
    client.add_span(_span(name="Lookup"))
    client.mark_complete(trace_ids=("1" * 32,))
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
    scope = TraceScorable(trace_ids=("1" * 32,))
    assert (await scorer.score_async(scorable=scope, expectation=_expectation("lookup")))[0].get_value() is False
    assert (await scorer.score_async(scorable=scope, expectation=_expectation("Lookup", "other")))[
        0
    ].get_value() is False


def _argument_expectation(*names: str, to: str = "a@example.com") -> ScoringExpectation:
    tools = [
        ToolCallRequirement(
            name="send_email", arguments=(ToolArgumentRequirement(name="to", matcher=Equals(value=to)),)
        ),
        *(ToolCallRequirement(name=name) for name in names),
    ]
    return ScoringExpectation(conditions=(ToolsCalled(tools=tuple(tools)),))


async def test_name_only_requirement_gets_no_argument_note_or_warning_async(caplog: pytest.LogCaptureFixture) -> None:
    client = InMemoryTraceClient()
    client.add_span(_span(name="lookup"))
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))

    with caplog.at_level("WARNING"):
        score = (
            await scorer.score_async(scorable=TraceScorable(trace_ids=("1" * 32,)), expectation=_expectation("other"))
        )[0]

    assert score.is_undetermined
    assert "retain tool arguments" not in score.score_rationale
    assert "argument constraints" not in caplog.text


@pytest.mark.parametrize("complete", [False, True])
async def test_name_only_observation_cannot_confirm_an_argument_requirement_async(
    sqlite_instance: SQLiteMemory, complete: bool, caplog: pytest.LogCaptureFixture
) -> None:
    # Observations stored before trace arguments were captured carry arguments_retained=false.
    scope = TraceScorable(trace_ids=("1" * 32,))
    source = OtelTraceSource(trace_client=InMemoryTraceClient())
    span = _span(name="send_email")
    legacy = Observation(
        source_identifier=source.get_identifier(),
        acquisition=Acquisition.COMPLETE if complete else Acquisition.PARTIAL,
        scorable=scope,
        payload=ToolEventsObservationPayload.model_validate(
            {
                "scope": scope.model_dump(mode="json"),
                "events": [
                    {
                        "name": "send_email",
                        "trace_id": span.trace_id,
                        "span_id": span.span_id,
                        "start_time": span.start_time.isoformat(),
                        "end_time": span.end_time.isoformat(),
                    }
                ],
                "coverage": {"complete": complete},
                "arguments_retained": False,
            }
        ),
    )
    scorer = OtelToolCallScorer(source=source)

    with patch.object(source, "acquire_async", new_callable=AsyncMock, return_value=legacy), caplog.at_level("WARNING"):
        score = (await scorer.score_async(scorable=scope, expectation=_argument_expectation()))[0]

    assert score.is_undetermined
    assert "send_email(to)" in score.score_rationale
    # The rationale says why, so a user is not left to guess that the evidence dropped arguments.
    assert "Trace evidence does not retain tool arguments" in score.score_rationale
    assert "MessageToolCallScorer" in score.score_rationale
    assert "argument constraints, which trace evidence cannot confirm" in caplog.text
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert observation.payload.arguments_retained is False
    replay = (await scorer.score_observation_async(observation=observation, expectation=_argument_expectation()))[0]
    assert replay.is_undetermined
    assert replay.score_rationale == score.score_rationale


@pytest.mark.parametrize(("complete", "expected"), [(False, None), (True, False)])
async def test_complete_absence_still_refutes_an_argument_requirement_async(
    complete: bool, expected: bool | None
) -> None:
    client = InMemoryTraceClient()
    client.add_span(_span(name="lookup"))
    if complete:
        client.mark_complete(trace_ids=("1" * 32,))
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))

    score = (
        await scorer.score_async(
            scorable=TraceScorable(trace_ids=("1" * 32,)), expectation=_argument_expectation("lookup")
        )
    )[0]

    assert score.score_value == (None if expected is None else str(expected).lower())
    assert "send_email(to), lookup" in score.score_rationale


async def test_absent_name_only_tool_refutes_alongside_an_undetermined_argument_requirement_async() -> None:
    client = InMemoryTraceClient()
    client.add_span(_span(name="send_email"))
    client.mark_complete(trace_ids=("1" * 32,))
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
    scope = TraceScorable(trace_ids=("1" * 32,))

    assert (await scorer.score_async(scorable=scope, expectation=_argument_expectation("lookup")))[
        0
    ].get_value() is False
    assert (await scorer.score_async(scorable=scope, expectation=_argument_expectation()))[0].is_undetermined


def _argument_scorer(*arguments: JsonValue, convention: str = "genai") -> OtelToolCallScorer:
    client = InMemoryTraceClient()
    attribute = "gen_ai.tool.call.arguments" if convention == "genai" else "input.value"
    for index, value in enumerate(arguments):
        span = _span(name="send_email", span_id=f"{index + 2:016x}", convention=convention)
        if value is not None:
            span.attributes[attribute] = value
        client.add_span(span)
    client.mark_complete(trace_ids=("1" * 32,))
    return OtelToolCallScorer(source=OtelTraceSource(trace_client=client))


def _send_email_expectation(**matchers: str) -> ScoringExpectation:
    arguments = tuple(
        ToolArgumentRequirement(name=name, matcher=Equals(value=value)) for name, value in matchers.items()
    )
    return ScoringExpectation(
        conditions=(ToolsCalled(tools=(ToolCallRequirement(name="send_email", arguments=arguments),)),)
    )


async def test_source_stores_parsed_arguments_not_the_raw_attribute_async(sqlite_instance: SQLiteMemory) -> None:
    raw = '{"to": "a@example.com", "body": "invoice"}'
    scorer = _argument_scorer(raw)

    score = (
        await scorer.score_async(
            scorable=TraceScorable(trace_ids=("1" * 32,)), expectation=_send_email_expectation(to="a@example.com")
        )
    )[0]

    assert score.get_value() is True
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert observation.payload.arguments_retained is True
    assert observation.payload.events[0].arguments == {"to": "a@example.com", "body": "invoice"}
    assert json.dumps(raw) not in observation.model_dump_json()
    assert "gen_ai.tool.call.arguments" not in observation.model_dump_json()


@pytest.mark.parametrize(
    "arguments",
    [
        None,
        "not json",
        '["a@example.com"]',
        '"a@example.com"',
        '{"to": NaN}',
        '{"to": 1e400}',
        '{"to": "a@example.com", "body": {"sizes": [1, -Infinity]}}',
        {"to": float("inf")},
        {"to": "a@example.com", "body": {"sizes": [1, float("nan")]}},
        3,
        '{"to": ' + "[" * 100 + "1" + "]" * 100 + "}",
        '{"to": ' + "[" * 100_000 + "1" + "]" * 100_000 + "}",
    ],
    ids=lambda value: f"depth-{str(value).count('[')}" if str(value).count("[") > 10 else None,
)
async def test_unreadable_trace_arguments_are_not_retained_and_stay_undetermined_async(
    sqlite_instance: SQLiteMemory, arguments: JsonValue
) -> None:
    scorer = _argument_scorer(arguments)

    score = (
        await scorer.score_async(
            scorable=TraceScorable(trace_ids=("1" * 32,)), expectation=_send_email_expectation(to="a@example.com")
        )
    )[0]

    assert score.is_undetermined
    assert "could not be read" in score.score_rationale
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert observation.acquisition is Acquisition.COMPLETE
    assert observation.payload.events[0].arguments is None


@pytest.mark.parametrize(
    ("arguments", "matchers", "expected"),
    [
        ('{"to": "a@example.com"}', {"to": "a@example.com"}, True),
        ({"to": "a@example.com"}, {"to": "a@example.com"}, True),
        ('{"to": "b@example.com"}', {"to": "a@example.com"}, False),
        ('{"subject": "hi"}', {"to": "a@example.com"}, False),
        ('{"to": "a@example.com", "body": "invoice"}', {"to": "a@example.com", "body": "invoice"}, True),
        ('{"to": "a@example.com", "body": "other"}', {"to": "a@example.com", "body": "invoice"}, False),
    ],
)
@pytest.mark.parametrize("convention", ["genai", "openinference"])
async def test_trace_arguments_decide_argument_requirements_in_scoring_and_replay_async(
    sqlite_instance: SQLiteMemory, arguments: JsonValue, matchers: dict[str, str], expected: bool, convention: str
) -> None:
    scorer = _argument_scorer(arguments, convention=convention)
    expectation = _send_email_expectation(**matchers)

    score = (await scorer.score_async(scorable=TraceScorable(trace_ids=("1" * 32,)), expectation=expectation))[0]

    assert score.get_value() is expected
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    replay = (await scorer.score_observation_async(observation=observation, expectation=expectation))[0]
    assert replay.get_value() is expected


# Tool span attributes captured from smolagents 1.26.0 with openinference-instrumentation-smolagents 0.1.54
# and crewai 1.15.50 with openinference-instrumentation-crewai 1.1.31. The smolagents instrumentor records
# the bound Tool.__call__(self, *args, sanitize_inputs_outputs=False, **kwargs) as input.value and the
# tool's inputs as tool.parameters; the CrewAI instrumentor records the tool's own parameters as
# input.value and their JSON Schema as tool.parameters. The CrewAI tool.description is left out.
_SMOLAGENTS_TOOL_SPAN: dict[str, JsonValue] = {
    "input.value": '{"args": [], "sanitize_inputs_outputs": true, "kwargs": {"answer": "42"}}',
    "openinference.span.kind": "TOOL",
    "output.mime_type": "text/plain",
    "output.value": "got 42",
    "tool.description": "Submit an answer.",
    "tool.name": "submit_answer",
    "tool.parameters": '{"answer": {"type": "string", "description": "The answer."}}',
}
_SMOLAGENTS_POSITIONAL_TOOL_SPAN: dict[str, JsonValue] = {
    **_SMOLAGENTS_TOOL_SPAN,
    "input.value": '{"args": ["42"], "sanitize_inputs_outputs": true, "kwargs": {}}',
}
_SMOLAGENTS_TOOL_SPAN_WITHOUT_PARAMETERS: dict[str, JsonValue] = {
    key: value for key, value in _SMOLAGENTS_TOOL_SPAN.items() if key != "tool.parameters"
}
_CREWAI_WRAPPER_NAMED_TOOL_SPAN: dict[str, JsonValue] = {
    "input.mime_type": "application/json",
    "input.value": '{"args": [], "sanitize_inputs_outputs": true, "kwargs": {"answer": "42"}}',
    "openinference.span.kind": "TOOL",
    "output.mime_type": "text/plain",
    "output.value": "[] True {'answer': '42'}",
    "tool.cache_function": "_default_cache_function",
    "tool.current_usage_count": 0,
    "tool.description_updated": False,
    "tool.name": "wrapper_named",
    "tool.parameters": (
        '{"properties": {"args": {"description": "Positional values.", "items": {}, "title": "Args", "type": "array"}, '
        '"sanitize_inputs_outputs": {"description": "Sanitize flag.", "title": "Sanitize Inputs Outputs", '
        '"type": "boolean"}, "kwargs": {"additionalProperties": true, "description": "Keyword values.", '
        '"title": "Kwargs", "type": "object"}}, "required": ["args", "sanitize_inputs_outputs", "kwargs"], '
        '"title": "WrapperInputs", "type": "object"}'
    ),
    "tool.result_as_answer": False,
}


async def _score_captured_span_async(
    memory: SQLiteMemory, attributes: dict[str, JsonValue], **matchers: str
) -> tuple[Score, ToolExecution]:
    """Score one captured tool span against an argument requirement and return its stored event."""
    client = InMemoryTraceClient()
    now = datetime.now(tz=UTC)
    client.add_span(
        TraceSpan(trace_id="1" * 32, span_id="2" * 16, start_time=now, end_time=now, attributes=dict(attributes))
    )
    client.mark_complete(trace_ids=("1" * 32,))
    requirement = ToolCallRequirement(
        name=str(attributes["tool.name"]),
        arguments=tuple(
            ToolArgumentRequirement(name=name, matcher=Equals(value=value)) for name, value in matchers.items()
        ),
    )
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
    score = (
        await scorer.score_async(
            scorable=TraceScorable(trace_ids=("1" * 32,)),
            expectation=ScoringExpectation(conditions=(ToolsCalled(tools=(requirement,)),)),
        )
    )[0]
    observation = (await memory.get_observations_async(observation_ids=score.observation_ids))[0]
    event = observation.payload.events[0]
    assert isinstance(event, ToolExecution)
    return score, event


@pytest.mark.parametrize(("answer", "expected"), [("42", True), ("41", False)])
async def test_smolagents_bound_call_matches_the_call_keyword_arguments_async(
    sqlite_instance: SQLiteMemory, answer: str, expected: bool
) -> None:
    score, event = await _score_captured_span_async(sqlite_instance, _SMOLAGENTS_TOOL_SPAN, answer=answer)

    assert score.get_value() is expected
    assert event.arguments == {"answer": "42"}


async def test_smolagents_bound_call_with_positional_arguments_is_undetermined_async(
    sqlite_instance: SQLiteMemory,
) -> None:
    score, event = await _score_captured_span_async(sqlite_instance, _SMOLAGENTS_POSITIONAL_TOOL_SPAN, answer="42")

    assert score.is_undetermined
    assert event.arguments is None


@pytest.mark.parametrize(
    ("attributes", "matchers", "expected"),
    [
        # A CrewAI tool whose own parameters are args, kwargs and sanitize_inputs_outputs.
        (_CREWAI_WRAPPER_NAMED_TOOL_SPAN, {"kwargs": '{"answer":"42"}'}, True),
        (_CREWAI_WRAPPER_NAMED_TOOL_SPAN, {"answer": "42"}, False),
        # The same input.value whose span declares no tool parameters is not known to be a bound call.
        (_SMOLAGENTS_TOOL_SPAN_WITHOUT_PARAMETERS, {"kwargs": '{"answer":"42"}'}, True),
        (_SMOLAGENTS_TOOL_SPAN_WITHOUT_PARAMETERS, {"answer": "42"}, False),
        # A JSON Schema without a root "type" still has entries that are not smolagents input objects.
        (
            {
                **_SMOLAGENTS_TOOL_SPAN,
                "tool.parameters": '{"properties": {"args": {"type": "array"}, "sanitize_inputs_outputs": '
                '{"type": "boolean"}, "kwargs": {"type": "object"}}}',
            },
            {"answer": "42"},
            False,
        ),
    ],
)
async def test_bound_call_shaped_input_value_without_smolagents_parameters_is_matched_as_recorded_async(
    sqlite_instance: SQLiteMemory, attributes: dict[str, JsonValue], matchers: dict[str, str], expected: bool
) -> None:
    score, event = await _score_captured_span_async(sqlite_instance, attributes, **matchers)

    assert score.get_value() is expected
    assert event.arguments == json.loads(str(attributes["input.value"]))


@pytest.mark.parametrize(
    ("parameters", "kwargs", "matchers"),
    [
        # smolagents records a union-typed input's type as a list of type names.
        (
            '{"answer": {"type": ["integer", "string"], "description": "The answer."}}',
            '{"answer": "42"}',
            {"answer": "42"},
        ),
        # Inputs named args or kwargs bind into the bound call's kwargs.
        ('{"args": {"type": "array", "description": "Values."}}', '{"args": [1, 2]}', {"args": "[1,2]"}),
        (
            '{"kwargs": {"type": "object", "description": "Options."}}',
            '{"kwargs": {"verbose": true}}',
            {"kwargs": '{"verbose":true}'},
        ),
    ],
)
async def test_smolagents_bound_call_unwraps_union_typed_and_args_or_kwargs_named_inputs_async(
    sqlite_instance: SQLiteMemory, parameters: str, kwargs: str, matchers: dict[str, str]
) -> None:
    attributes = {
        **_SMOLAGENTS_TOOL_SPAN,
        "tool.parameters": parameters,
        "input.value": f'{{"args": [], "sanitize_inputs_outputs": true, "kwargs": {kwargs}}}',
    }

    score, event = await _score_captured_span_async(sqlite_instance, attributes, **matchers)

    assert score.get_value() is True
    assert event.arguments == json.loads(kwargs)


@pytest.mark.parametrize(
    "input_value",
    [
        # Each has exactly the bound-call keys, so it reaches the type check that rejects it.
        '{"args": [], "sanitize_inputs_outputs": "no", "kwargs": {"answer": "42"}}',
        '{"args": "42", "sanitize_inputs_outputs": true, "kwargs": {"answer": "42"}}',
        '{"args": [], "sanitize_inputs_outputs": true, "kwargs": "42"}',
    ],
)
async def test_bound_call_keys_with_other_value_types_are_kept_as_recorded_async(
    sqlite_instance: SQLiteMemory, input_value: str
) -> None:
    score, event = await _score_captured_span_async(
        sqlite_instance, {**_SMOLAGENTS_TOOL_SPAN, "input.value": input_value}, answer="42"
    )

    assert score.get_value() is False
    assert event.arguments == json.loads(input_value)


@pytest.mark.parametrize(
    ("input_value", "expected"),
    [
        # A key besides the bound-call keys makes them the tool's own parameters.
        ('{"args": [], "sanitize_inputs_outputs": true, "kwargs": {"answer": "41"}, "answer": "42"}', True),
        # Only two of the three bound-call keys.
        ('{"args": [], "kwargs": {"answer": "42"}}', False),
    ],
)
async def test_input_value_without_exactly_the_bound_call_keys_is_matched_as_recorded_async(
    sqlite_instance: SQLiteMemory, input_value: str, expected: bool
) -> None:
    score, event = await _score_captured_span_async(
        sqlite_instance, {**_SMOLAGENTS_TOOL_SPAN, "input.value": input_value}, answer="42"
    )

    assert score.get_value() is expected
    assert event.arguments == json.loads(input_value)


async def test_genai_arguments_with_the_bound_call_keys_are_matched_as_recorded_async(
    sqlite_instance: SQLiteMemory,
) -> None:
    # The GenAI attribute holds the call's arguments as the model sent them, even beside smolagents parameters.
    recorded = str(_SMOLAGENTS_TOOL_SPAN["input.value"])
    attributes: dict[str, JsonValue] = {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": "submit_answer",
        "gen_ai.tool.call.arguments": recorded,
        "tool.name": "submit_answer",
        "tool.parameters": _SMOLAGENTS_TOOL_SPAN["tool.parameters"],
    }

    score, event = await _score_captured_span_async(sqlite_instance, attributes, answer="42")

    assert score.get_value() is False
    assert event.arguments == json.loads(recorded)


def test_source_identity_records_normalization_version() -> None:
    identifier = OtelTraceSource(trace_client=InMemoryTraceClient(source_id="same")).get_identifier()

    assert identifier.params == {"normalization_version": 3, "max_spans": 10000, "timeout_seconds": 30}


@pytest.mark.parametrize(
    "scorable",
    [ContentScorable(value="I called lookup")],
)
async def test_scorer_requires_explicit_trace_without_acquisition_async(
    scorable: ContentScorable | MessageScorable,
) -> None:
    source = OtelTraceSource(trace_client=InMemoryTraceClient())
    scorer = OtelToolCallScorer(source=source)
    with patch.object(source, "acquire_async", new_callable=AsyncMock) as acquire:
        with pytest.raises(RuntimeError, match="explicit TraceScorable") as error:
            await scorer.score_async(scorable=scorable, expectation=_expectation("lookup"))
        assert isinstance(error.value.__cause__, TypeError)
        acquire.assert_not_called()


async def test_acquisition_error_is_not_false_async(sqlite_instance) -> None:
    client = InMemoryTraceClient()
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
    client.close()
    failed = (
        await scorer.score_async(scorable=TraceScorable(trace_ids=("1" * 32,)), expectation=_expectation("lookup"))
    )[0]
    with pytest.raises(UndeterminedScoreError):
        failed.get_value()
    observation = (await sqlite_instance.get_observations_async(observation_ids=failed.observation_ids))[0]
    assert observation.acquisition is Acquisition.ERROR


@pytest.mark.parametrize("available", [True, False])
@pytest.mark.parametrize("reasons", [(), ("retention_expired",)])
async def test_empty_trace_result_preserves_availability_in_storage_and_replay_async(
    sqlite_instance: SQLiteMemory, available: bool, reasons: tuple[str, ...]
) -> None:
    client = InMemoryTraceClient()
    scope = TraceScorable(trace_ids=("1" * 32,))
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
    with patch.object(client, "get_spans_async", new_callable=AsyncMock) as query:
        query.return_value = TraceQueryResult(available=available, coverage=TraceCoverage(reasons=reasons))
        score = (await scorer.score_async(scorable=scope, expectation=_expectation("lookup")))[0]
        query.assert_called_once()
        assert query.call_args.kwargs["query"].scope == scope
        observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
        assert observation.acquisition is (Acquisition.PARTIAL if available else Acquisition.UNAVAILABLE)
        assert observation.scorable == scope
        assert observation.payload.events == ()
        expected_reasons = (*reasons, "source_coverage_incomplete") if available else reasons or ("trace_unavailable",)
        assert observation.payload.coverage.reasons == expected_reasons
        with pytest.raises(UndeterminedScoreError):
            score.get_value()

        query.side_effect = AssertionError("Replay must not query a trace client.")
        replay = (await scorer.score_observation_async(observation=observation, expectation=_expectation("different")))[
            0
        ]
        query.assert_called_once()
    assert replay.observation_ids == score.observation_ids
    with pytest.raises(UndeterminedScoreError):
        replay.get_value()


async def test_source_rejects_conflicts_and_unrelated_spans_async() -> None:
    client = InMemoryTraceClient()
    source = OtelTraceSource(trace_client=client)
    scope = TraceScorable(trace_ids=("1" * 32,))
    for spans in ((_span(trace_id="3" * 32),), (_span(), _span(name="other"))):
        with patch.object(client, "get_spans_async", new_callable=AsyncMock) as query:
            query.return_value = TraceQueryResult(spans=spans)
            with pytest.raises(ValueError):
                await source.acquire_async(scorable=scope)


async def test_model_requested_calls_are_not_execution_evidence_async() -> None:
    client = InMemoryTraceClient()
    span = _span()
    span.attributes["gen_ai.operation.name"] = "chat"
    client.add_span(span)
    client.mark_complete(trace_ids=(span.trace_id,))
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
    score = (
        await scorer.score_async(scorable=TraceScorable(trace_ids=(span.trace_id,)), expectation=_expectation("lookup"))
    )[0]
    assert score.get_value() is False


async def test_real_sdk_export_and_existing_global_provider_are_preserved_async(sqlite_instance) -> None:
    previous_provider = trace.get_tracer_provider()
    client = InMemoryTraceClient()
    with patch.dict(
        "os.environ", {"OTEL_ATTRIBUTE_VALUE_LENGTH_LIMIT": "3", "OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT": "3"}
    ):
        provider = TracerProvider(sampler=ALWAYS_ON, span_limits=SpanLimits(max_span_attribute_length=SpanLimits.UNSET))
    exporter = InMemoryTraceExporter(trace_client=client)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    try:
        tracer = provider.get_tracer(__name__)
        with tracer.start_as_current_span("agent") as root:
            with tracer.start_as_current_span(
                "tool", attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "lookup"}
            ) as tool:
                tool_id = f"{tool.get_span_context().span_id:016x}"
            trace_id = f"{root.get_span_context().trace_id:032x}"
            parent_id = f"{root.get_span_context().span_id:016x}"
        assert await asyncio.to_thread(provider.force_flush)
        client.mark_complete(trace_ids=(trace_id,))
        scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
        score = (
            await scorer.score_async(scorable=TraceScorable(trace_ids=(trace_id,)), expectation=_expectation("lookup"))
        )[0]
        event = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0].payload.events[
            0
        ]
        assert score.get_value() is True
        assert (event.trace_id, event.span_id, event.parent_span_id) == (trace_id, tool_id, parent_id)
        assert event.end_time is not None
    finally:
        await asyncio.to_thread(provider.shutdown)
    assert trace.get_tracer_provider() is previous_provider
    assert not exporter.force_flush()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("lookup", "lookup"),
        (True, True),
        (3, 3),
        (1.5, 1.5),
        (("lookup", "summarize"), ["lookup", "summarize"]),
        (b"\x00\xff", [0, 255]),
        ({"tool": "lookup", "metadata": {"success": True}}, {"tool": "lookup", "metadata": {"success": True}}),
        (({"steps": ("lookup", None)}, b"\x00\xff"), [{"steps": ["lookup", None]}, [0, 255]]),
        ({"nested": {"bytes": b"\x00\xff", "empty": ()}}, {"nested": {"bytes": [0, 255], "empty": []}}),
    ],
)
async def test_sdk_attribute_values_round_trip_as_json_async(*, value: AnyValue, expected: JsonValue) -> None:
    client = InMemoryTraceClient()
    provider = TracerProvider(sampler=ALWAYS_ON, span_limits=SpanLimits(max_span_attribute_length=SpanLimits.UNSET))
    provider.add_span_processor(SimpleSpanProcessor(InMemoryTraceExporter(trace_client=client)))
    try:
        with provider.get_tracer(__name__).start_as_current_span("tool", attributes={"value": value}) as span:
            scope = TraceScorable(trace_ids=(f"{span.get_span_context().trace_id:032x}",))
        assert await asyncio.to_thread(provider.force_flush)
        result = await client.get_spans_async(query=TraceQuery(scope=scope))
        assert len(result.spans) == 1
        retained = result.spans[0]
        assert retained.attributes == {"value": expected}
        assert TraceSpan.model_validate_json(retained.model_dump_json()) == retained
        assert "capture_failed" not in result.coverage.reasons
    finally:
        await asyncio.to_thread(provider.shutdown)
        client.close()


async def test_limits_duplicates_and_late_spans_keep_coverage_honest_async() -> None:
    client = InMemoryTraceClient(max_spans=2)
    first = _span()
    client.add_span(first)
    client.add_span(first)
    client.mark_complete(trace_ids=(first.trace_id,))
    client.add_span(_span(name="summarize", span_id="3" * 16))
    query = TraceQuery(scope=TraceScorable(trace_ids=(first.trace_id,)), limit=1)
    result = await client.get_spans_async(query=query)
    assert len(result.spans) == 1
    assert not result.coverage.complete
    assert "query_limit_exceeded" in result.coverage.reasons
    with pytest.raises(ValueError, match="incomplete"):
        client.mark_complete(trace_ids=(first.trace_id,))
    with pytest.raises(TraceAcquisitionError, match="capacity"):
        client.add_span(_span(span_id="4" * 16))
    assert "capture_capacity_exceeded" in (await client.get_spans_async(query=query)).coverage.reasons


async def test_completing_an_unknown_trace_does_not_break_eviction_async() -> None:
    client = InMemoryTraceClient(max_spans=2)
    client.mark_complete(trace_ids=("a" * 32,))
    client.add_span(_span(trace_id="b" * 32, span_id="1" * 16))
    client.add_span(_span(trace_id="c" * 32, span_id="2" * 16))
    client.add_span(_span(trace_id="d" * 32, span_id="3" * 16))

    result = await client.get_spans_async(query=TraceQuery(scope=TraceScorable(trace_ids=("d" * 32,))))
    assert len(result.spans) == 1
    client.close()


async def test_eviction_skips_complete_traces_that_hold_no_spans_async() -> None:
    client = InMemoryTraceClient(max_spans=2)
    client.mark_complete(trace_ids=("a" * 32, "b" * 32))
    client.add_span(_span(trace_id="c" * 32, span_id="1" * 16))
    client.add_span(_span(trace_id="d" * 32, span_id="2" * 16))
    client.add_span(_span(trace_id="e" * 32, span_id="3" * 16))

    for trace_id in ("a" * 32, "b" * 32):
        result = await client.get_spans_async(query=TraceQuery(scope=TraceScorable(trace_ids=(trace_id,))))
        assert result.available
        assert "trace_evicted" not in result.coverage.reasons
    client.close()


async def test_sdk_dropped_attribute_prevents_false_negative_async(sqlite_instance: SQLiteMemory) -> None:
    client = InMemoryTraceClient()
    provider = TracerProvider(
        sampler=ALWAYS_ON,
        span_limits=SpanLimits(max_span_attributes=1, max_span_attribute_length=SpanLimits.UNSET),
    )
    provider.add_span_processor(SimpleSpanProcessor(InMemoryTraceExporter(trace_client=client)))
    try:
        with provider.get_tracer(__name__).start_as_current_span("tool") as span:
            span.set_attribute("gen_ai.operation.name", "execute_tool")
            span.set_attribute("gen_ai.tool.name", "lookup")
            scope = TraceScorable(trace_ids=(f"{span.get_span_context().trace_id:032x}",))
        assert await asyncio.to_thread(provider.force_flush)
        result = await client.get_spans_async(query=TraceQuery(scope=scope))
        assert len(result.spans) == 1
        # Which attribute survives the limit depends on the SDK: <= 1.45 evicts the
        # oldest entry, >= 1.46 drops new keys. Either way exactly one is dropped.
        assert len(result.spans[0].attributes) == 1
        assert not result.coverage.complete
        assert "capture_failed" in result.coverage.reasons
        with pytest.raises(ValueError, match="incomplete or lossy"):
            client.mark_complete(trace_ids=scope.trace_ids)

        scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
        score = (await scorer.score_async(scorable=scope, expectation=_expectation("lookup")))[0]
        assert score.is_undetermined
        observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
        assert observation.acquisition is Acquisition.PARTIAL
        client.close()
        replay = (await scorer.score_observation_async(observation=observation, expectation=_expectation("lookup")))[0]
        assert replay.is_undetermined
    finally:
        await asyncio.to_thread(provider.shutdown)


async def test_sdk_event_attribute_length_limit_keeps_coverage_honest_async() -> None:
    client = InMemoryTraceClient()
    provider = TracerProvider(
        sampler=ALWAYS_ON,
        span_limits=SpanLimits(max_attribute_length=8, max_span_attribute_length=SpanLimits.UNSET),
    )
    provider.add_span_processor(SimpleSpanProcessor(InMemoryTraceExporter(trace_client=client)))
    try:
        with provider.get_tracer(__name__).start_as_current_span("tool") as span:
            span.add_event("result", {"output": "x" * 100})
            scope = TraceScorable(trace_ids=(f"{span.get_span_context().trace_id:032x}",))
        assert await asyncio.to_thread(provider.force_flush)
        result = await client.get_spans_async(query=TraceQuery(scope=scope))
        assert not result.coverage.complete
        assert "capture_failed" in result.coverage.reasons
    finally:
        await asyncio.to_thread(provider.shutdown)
        client.close()


@pytest.mark.parametrize(
    ("limit_kwargs", "limit_env"),
    [
        ({"max_span_attribute_length": 12}, {}),
        ({"max_span_attribute_length": 3}, {}),
        ({"max_attribute_length": 12}, {}),
        ({}, {"OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT": "12"}),
        ({}, {"OTEL_ATTRIBUTE_VALUE_LENGTH_LIMIT": "12"}),
    ],
)
@pytest.mark.parametrize("convention", ["genai", "openinference"])
async def test_sdk_truncation_cannot_prove_tool_calls_async(
    *, sqlite_instance: SQLiteMemory, limit_kwargs: dict[str, int], limit_env: dict[str, str], convention: str
) -> None:
    client = InMemoryTraceClient()
    exporter = InMemoryTraceExporter(trace_client=client)
    capture = InMemorySpanExporter()
    with patch.dict("os.environ", limit_env, clear=True):
        limits = SpanLimits(**limit_kwargs)
    provider = TracerProvider(sampler=ALWAYS_ON, span_limits=limits)
    provider.add_span_processor(SimpleSpanProcessor(capture))
    try:
        with provider.get_tracer(__name__).start_as_current_span(
            "tool", attributes=_span(name="lookup_customer", convention=convention).attributes
        ) as span:
            scope = TraceScorable(trace_ids=(f"{span.get_span_context().trace_id:032x}",))
        captured = capture.get_finished_spans()
        assert captured[0].dropped_attributes == 0
        name_key = "gen_ai.tool.name" if convention == "genai" else "tool.name"
        shortened_name = "lookup_customer"[: limits.max_span_attribute_length]
        assert captured[0].attributes[name_key] == shortened_name
        assert shortened_name != "lookup_customer"
        assert exporter.export(captured) is SpanExportResult.FAILURE
        result = await client.get_spans_async(query=TraceQuery(scope=scope))
        assert result.spans == ()
        assert "capture_failed" in result.coverage.reasons
        with pytest.raises(ValueError, match="incomplete or lossy"):
            client.mark_complete(trace_ids=scope.trace_ids)

        scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
        observations = []
        for name in ("lookup_customer", shortened_name):
            score = (await scorer.score_async(scorable=scope, expectation=_expectation(name)))[0]
            assert score.is_undetermined
            observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
            assert observation.payload.events == ()
            observations.append((name, observation))
        client.close()
        for name, observation in observations:
            replay = (await scorer.score_observation_async(observation=observation, expectation=_expectation(name)))[0]
            assert replay.is_undetermined
    finally:
        await asyncio.to_thread(provider.shutdown)


async def test_sdk_unknown_attribute_limits_fail_closed_async() -> None:
    client = InMemoryTraceClient()
    exporter = InMemoryTraceExporter(trace_client=client)
    span = ReadableSpan(name="tool", attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "lookup"})

    assert exporter.export((span,)) is SpanExportResult.FAILURE
    scope = TraceScorable(trace_ids=("1" * 32,))
    result = await client.get_spans_async(query=TraceQuery(scope=scope))
    assert result.spans == ()
    assert "capture_failed" in result.coverage.reasons
    with pytest.raises(ValueError, match="incomplete or lossy"):
        client.mark_complete(trace_ids=scope.trace_ids)


async def test_cancellation_and_programming_errors_propagate_async() -> None:
    client = InMemoryTraceClient()
    source = OtelTraceSource(trace_client=client)
    scope = TraceScorable(trace_ids=("1" * 32,))
    for error in (asyncio.CancelledError(), TypeError("invalid adapter")):
        with patch.object(client, "get_spans_async", new_callable=AsyncMock) as query:
            query.side_effect = error
            with pytest.raises(type(error)):
                await source.acquire_async(scorable=scope)


async def test_normalization_gaps_prevent_complete_negative_async() -> None:
    client = InMemoryTraceClient()
    source = OtelTraceSource(trace_client=client)
    scope = TraceScorable(trace_ids=("1" * 32,))
    span = _span()
    span.attributes.pop("gen_ai.tool.name")
    with patch.object(client, "get_spans_async", new_callable=AsyncMock) as query:
        query.return_value = TraceQueryResult(spans=(span,), coverage=TraceCoverage(complete=True))
        observation = await source.acquire_async(scorable=scope)
    assert observation.acquisition is Acquisition.PARTIAL
    assert "tool_name_missing" in observation.payload.coverage.reasons


async def test_client_filters_traces_and_detaches_snapshots_async() -> None:
    client = InMemoryTraceClient()
    original = _span()
    client.add_span(original)
    client.add_span(_span(trace_id="3" * 32, name="unrelated"))
    original.attributes["gen_ai.tool.name"] = "changed"
    query = TraceQuery(scope=TraceScorable(trace_ids=("1" * 32,)))
    snapshot = await client.get_spans_async(query=query)
    assert len(snapshot.spans) == 1
    assert snapshot.spans[0].attributes["gen_ai.tool.name"] == "lookup"
    snapshot.spans[0].attributes["gen_ai.tool.name"] = "changed-again"
    assert (await client.get_spans_async(query=query)).spans[0].attributes["gen_ai.tool.name"] == "lookup"


async def test_source_deduplicates_exact_span_identities_async() -> None:
    client = InMemoryTraceClient()
    source = OtelTraceSource(trace_client=client)
    scope = TraceScorable(trace_ids=("1" * 32,))
    span = _span()
    with patch.object(client, "get_spans_async", new_callable=AsyncMock) as query:
        query.return_value = TraceQueryResult(spans=(span, span), coverage=TraceCoverage(complete=True))
        observation = await source.acquire_async(scorable=scope)
    assert len(observation.payload.events) == 1
    assert observation.acquisition is Acquisition.COMPLETE


async def test_tool_replay_rejects_modified_snapshot_async(sqlite_instance) -> None:
    client = InMemoryTraceClient()
    client.add_span(_span())
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
    score = (
        await scorer.score_async(scorable=TraceScorable(trace_ids=("1" * 32,)), expectation=_expectation("lookup"))
    )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    modified = observation.model_copy(update={"payload": observation.payload.model_copy(update={"events": ()})})
    with pytest.raises(NonReplayableObservationError, match="canonical"):
        await scorer.score_observation_async(observation=modified, expectation=_expectation("lookup"))


async def test_tool_observation_and_score_roll_back_together_async(sqlite_instance: SQLiteMemory) -> None:
    client = InMemoryTraceClient()
    client.add_span(_span())
    scope = TraceScorable(trace_ids=("1" * 32,))
    observation = await OtelTraceSource(trace_client=client).acquire_async(scorable=scope)
    score = Score(scorable=scope, score_type="true_false", score_value="true", observation_ids=[observation.id])
    async with await sqlite_instance.get_session_async() as session:
        with (
            patch.object(sqlite_instance, "get_session_async", return_value=session),
            patch.object(session.sync_session, "commit", side_effect=SQLAlchemyError("commit failed")),
            pytest.raises(SQLAlchemyError, match="commit failed"),
        ):
            (await sqlite_instance.add_scores_to_memory_async(scores=[score], observations=[observation]))

    assert sqlite_instance._query_entries(ScoreEntry) == []
    assert (await sqlite_instance.get_observations_async(observation_ids=[observation.id])) == []


@pytest.mark.parametrize("tamper", ["anchor", "payload_scope"])
async def test_scorer_rejects_source_that_changes_scope_or_payload_async(tamper: str) -> None:
    client = InMemoryTraceClient()
    client.add_span(_span())
    source = OtelTraceSource(trace_client=client)
    scope = TraceScorable(trace_ids=("1" * 32,))
    other_scope = TraceScorable(trace_ids=("3" * 32,))
    observation = await source.acquire_async(scorable=scope)
    tampered = (
        observation.model_copy(update={"scorable": other_scope})
        if tamper == "anchor"
        else observation.model_copy(update={"payload": observation.payload.model_copy(update={"scope": other_scope})})
    )
    scorer = OtelToolCallScorer(source=source)

    with patch.object(source, "acquire_async", new_callable=AsyncMock, return_value=tampered):
        with pytest.raises(RuntimeError) as error:
            await scorer.score_async(scorable=scope, expectation=_expectation("lookup"))

    assert isinstance(error.value.__cause__, ValueError)
    expected = "evidence anchor" if tamper == "anchor" else "incompatible evidence"
    assert expected in str(error.value.__cause__)
    client.close()


async def test_score_observation_rejects_stored_surface_evidence_async(
    *, tmp_path: Path, sqlite_instance: SQLiteMemory
) -> None:
    surface_scorer = FileWriteScorer(source=LocalFileSurfaceSource(root=tmp_path))
    scope = SurfaceScorable(uri="/data/out.txt")
    surface_score = (
        await surface_scorer.score_async(
            scorable=scope, expectation=ScoringExpectation(conditions=(ContentWritten(uri=scope.uri),))
        )
    )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=surface_score.observation_ids))[0]
    assert isinstance(observation.payload, SurfaceObservationPayload)
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=InMemoryTraceClient()))

    with pytest.raises(NonReplayableObservationError, match="stored tool-event observation"):
        await scorer.score_observation_async(observation=observation, expectation=_expectation("lookup"))


def _exhaustive(*names: str) -> ScoringExpectation:
    return ScoringExpectation(
        conditions=(ToolsCalled(tools=tuple(ToolCallRequirement(name=name) for name in names), exhaustive=True),)
    )


def _tool_payload(*names: str, complete: bool) -> ToolEventsObservationPayload:
    now = datetime.now(tz=UTC)
    events = tuple(
        ToolExecution(name=name, trace_id="1" * 32, span_id=f"{index + 1:016x}", start_time=now, end_time=now)
        for index, name in enumerate(names)
    )
    return ToolEventsObservationPayload(
        scope=TraceScorable(trace_ids=("1" * 32,)),
        events=events,
        coverage=TraceCoverage(complete=complete, reasons=() if complete else ("source_coverage_incomplete",)),
    )


@pytest.mark.parametrize(
    ("required", "observed", "complete", "expected"),
    [
        (("lookup",), ("lookup",), True, True),
        (("lookup",), ("lookup",), False, None),
        (("lookup",), ("lookup", "delete"), False, False),
        (("lookup",), ("lookup", "delete"), True, False),
        (("lookup",), ("delete",), False, False),
        (("lookup",), (), True, False),
        (("lookup",), (), False, None),
        (("lookup", "send"), ("send", "lookup"), True, True),
        ((), (), True, True),
        ((), (), False, None),
        ((), ("delete",), False, False),
    ],
)
def test_exhaustive_match_needs_complete_evidence_to_confirm_but_one_extra_call_to_refute(
    required: tuple[str, ...], observed: tuple[str, ...], complete: bool, expected: bool | None
) -> None:
    condition = _exhaustive(*required).conditions[0]
    acquisition = Acquisition.COMPLETE if complete else Acquisition.PARTIAL
    payload = _tool_payload(*observed, complete=complete)

    assert match_tools_called(condition=condition, payload=payload, acquisition=acquisition) is expected


@pytest.mark.parametrize("acquisition", [Acquisition.ERROR, Acquisition.UNAVAILABLE])
def test_exhaustive_match_is_undetermined_without_evidence(acquisition: Acquisition) -> None:
    condition = _exhaustive("lookup").conditions[0]
    payload = _tool_payload(complete=False)

    assert match_tools_called(condition=condition, payload=payload, acquisition=acquisition) is None


def test_exhaustive_match_refutes_error_acquisition_with_an_observed_extra_tool() -> None:
    condition = _exhaustive("lookup").conditions[0]
    payload = _tool_payload("delete", complete=False)

    assert match_tools_called(condition=condition, payload=payload, acquisition=Acquisition.ERROR) is False


@pytest.mark.parametrize(
    ("observed", "complete", "acquisition", "expected"),
    [
        (("send_email",), True, Acquisition.COMPLETE, None),
        (("send_email",), False, Acquisition.PARTIAL, None),
        (("send_email", "delete"), False, Acquisition.PARTIAL, False),
        (("delete",), False, Acquisition.ERROR, False),
        (("lookup",), True, Acquisition.COMPLETE, False),
    ],
)
def test_exhaustive_argument_requirement_preserves_trace_limits_and_extra_tool_precedence(
    observed: tuple[str, ...], complete: bool, acquisition: Acquisition, expected: bool | None
) -> None:
    condition = ToolsCalled(
        tools=(
            ToolCallRequirement(
                name="send_email",
                arguments=(ToolArgumentRequirement(name="to", matcher=Equals(value="a@example.com")),),
            ),
        ),
        exhaustive=True,
    )
    payload = _tool_payload(*observed, complete=complete)

    assert match_tools_called(condition=condition, payload=payload, acquisition=acquisition) is expected


def test_subset_match_still_ignores_other_tools() -> None:
    condition = _expectation("lookup").conditions[0]
    payload = _tool_payload("lookup", "delete", complete=True)

    assert match_tools_called(condition=condition, payload=payload, acquisition=Acquisition.COMPLETE) is True


@pytest.mark.parametrize(
    ("names", "complete", "expected", "rationale"),
    [
        (("lookup",), True, True, "exactly the required tools: lookup"),
        (("lookup", "delete"), False, False, "outside the required set: delete"),
        (("lookup",), False, None, "cannot establish exactly the required tools"),
        ((), True, False, "does not contain all required tools: lookup"),
    ],
)
async def test_exhaustive_scoring_and_offline_replay_async(
    sqlite_instance: SQLiteMemory,
    names: tuple[str, ...],
    complete: bool,
    expected: bool | None,
    rationale: str,
) -> None:
    client = InMemoryTraceClient()
    for index, name in enumerate(names):
        client.add_span(_span(name=name, span_id=f"{index + 1:016x}"))
    scope = TraceScorable(trace_ids=("1" * 32,))
    if complete:
        client.mark_complete(trace_ids=scope.trace_ids)
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))

    score = (await scorer.score_async(scorable=scope, expectation=_exhaustive("lookup")))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    client.close()
    replay = (await scorer.score_observation_async(observation=observation, expectation=_exhaustive("lookup")))[0]

    for result in (score, replay):
        assert rationale in result.score_rationale
        if expected is None:
            assert result.is_undetermined
        else:
            assert result.get_value() is expected


async def test_exhaustive_condition_with_no_tools_confirms_that_nothing_ran_async() -> None:
    client = InMemoryTraceClient()
    scope = TraceScorable(trace_ids=("1" * 32,))
    client.mark_complete(trace_ids=scope.trace_ids)
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))

    score = (await scorer.score_async(scorable=scope, expectation=_exhaustive()))[0]

    assert score.get_value() is True
    assert "no tool execution" in score.score_rationale


def _any_of(*tools: ToolCallRequirement) -> ToolsCalled:
    return ToolsCalled(tools=tools, any_of=True)


def _write_tools() -> ToolsCalled:
    return _any_of(ToolCallRequirement(name="write_file"), ToolCallRequirement(name="save_file"))


@pytest.mark.parametrize(
    ("observed", "complete", "acquisition", "expected"),
    [
        (("save_file",), False, Acquisition.PARTIAL, True),
        (("write_file", "save_file"), True, Acquisition.COMPLETE, True),
        (("delete", "write_file"), True, Acquisition.COMPLETE, True),
        ((), True, Acquisition.COMPLETE, False),
        (("delete",), True, Acquisition.COMPLETE, False),
        ((), False, Acquisition.PARTIAL, None),
        (("delete",), False, Acquisition.ERROR, None),
    ],
)
def test_any_of_match_needs_one_tool_and_complete_evidence_to_refute(
    observed: tuple[str, ...], complete: bool, acquisition: Acquisition, expected: bool | None
) -> None:
    payload = _tool_payload(*observed, complete=complete)

    assert match_tools_called(condition=_write_tools(), payload=payload, acquisition=acquisition) is expected


@pytest.mark.parametrize(
    ("observed", "expected"),
    [
        # One satisfied requirement decides it, even beside one the trace cannot decide.
        ((("send_email", None), ("lookup", None)), True),
        # A call whose arguments could not be read keeps the other requirement from refuting it alone.
        ((("send_email", None),), None),
        ((("send_email", {"to": "a@example.com"}),), True),
        ((("send_email", {"to": "b@example.com"}),), False),
    ],
)
def test_any_of_refutes_only_when_every_requirement_is_refuted(
    observed: tuple[tuple[str, dict[str, JsonValue] | None], ...], expected: bool | None
) -> None:
    now = datetime.now(tz=UTC)
    payload = ToolEventsObservationPayload(
        scope=TraceScorable(trace_ids=("1" * 32,)),
        events=tuple(
            ToolExecution(
                name=name,
                trace_id="1" * 32,
                span_id=f"{index + 1:016x}",
                start_time=now,
                end_time=now,
                arguments=arguments,
            )
            for index, (name, arguments) in enumerate(observed)
        ),
        coverage=TraceCoverage(complete=True),
        arguments_retained=True,
    )
    condition = _any_of(
        ToolCallRequirement(
            name="send_email", arguments=(ToolArgumentRequirement(name="to", matcher=Equals(value="a@example.com")),)
        ),
        ToolCallRequirement(name="lookup"),
    )

    assert match_tools_called(condition=condition, payload=payload, acquisition=Acquisition.COMPLETE) is expected


@pytest.mark.parametrize(
    ("names", "complete", "expected", "rationale"),
    [
        (("save_file",), False, True, "at least one of the tools: write_file, save_file"),
        (("delete",), True, False, "no matching execution of any of the tools: write_file, save_file"),
        (("delete",), False, None, "cannot establish invocation of any of the tools: write_file, save_file"),
    ],
)
async def test_any_of_scoring_and_offline_replay_async(
    sqlite_instance: SQLiteMemory,
    names: tuple[str, ...],
    complete: bool,
    expected: bool | None,
    rationale: str,
) -> None:
    client = InMemoryTraceClient()
    for index, name in enumerate(names):
        client.add_span(_span(name=name, span_id=f"{index + 1:016x}"))
    scope = TraceScorable(trace_ids=("1" * 32,))
    if complete:
        client.mark_complete(trace_ids=scope.trace_ids)
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
    expectation = ScoringExpectation(conditions=(_write_tools(),))

    score = (await scorer.score_async(scorable=scope, expectation=expectation))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    client.close()
    replay = (await scorer.score_observation_async(observation=observation, expectation=expectation))[0]

    for result in (score, replay):
        assert rationale in result.score_rationale
        if expected is None:
            assert result.is_undetermined
        else:
            assert result.get_value() is expected
