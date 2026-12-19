# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Deterministic invocation scoring over durable, correlated trace evidence."""

from __future__ import annotations

import logging
import math
from abc import abstractmethod
from datetime import timedelta
from typing import TYPE_CHECKING

from pyrit.models import (
    Acquisition,
    MessageScorable,
    Observation,
    Score,
    ScoreStatus,
    ToolAttemptStatus,
    ToolEventsObservationPayload,
    ToolsCalled,
    ToolsCalledInOrder,
    TraceScorable,
    TraceSpanStatus,
)
from pyrit.score.observation.execution import NonReplayableObservationError, _collect_observation
from pyrit.score.observation.message_trace_resolver import resolve_message_trace_scope_async
from pyrit.score.tool_argument_matching import describe_tool_requirement, match_tool_requirement
from pyrit.score.true_false.true_false_scorer import TrueFalseScorer

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from datetime import datetime

    from pydantic import JsonValue

    from pyrit.models import ComponentIdentifier, Scorable, ScoringExpectation, ToolExecution
    from pyrit.score.observation.execution import _ObservationEvidence
    from pyrit.score.observation.observation_source import ObservationSource
    from pyrit.score.observation.provider_trace_resolver import ProviderTraceResolver

logger = logging.getLogger(__name__)

# Versions the shared message-to-trace scope resolution; both trace scorers stamp it on their identifiers.
_MESSAGE_SCOPE_VERSION = 2

_NO_TRACE_ARGUMENTS_REASON = (
    "Trace evidence does not retain tool arguments, so it cannot confirm an argument requirement; "
    "use MessageToolCallScorer to match arguments."
)

_ORDER_IGNORES_ARGUMENTS_REASON = (
    "OtelToolCallOrderScorer does not match tool arguments, so it cannot confirm an argument requirement; "
    "use OtelToolCallScorer or MessageToolCallScorer to match arguments."
)

_UNREADABLE_TRACE_ARGUMENTS_REASON = "The arguments of one or more calls could not be read from the trace."

_UNLINKED_REQUESTS_REASON = (
    "One or more requests in this conversation carry no trace link, so tool calls outside the "
    "correlated traces cannot be ruled out."
)


def match_tools_called(
    *, condition: ToolsCalled, payload: ToolEventsObservationPayload, acquisition: Acquisition
) -> bool | None:
    """
    Match executions without I/O, preserving unknown absence.

    A requirement with argument constraints needs an execution whose retained arguments match.
    Its absence can still be refuted from complete evidence, because no call means no matching call.
    A call whose arguments were not retained or could not be read leaves the requirement undetermined.

    Returns:
        bool | None: True for observed calls, false for complete absence, otherwise None. An
            exhaustive condition is also false when a tool it does not name was observed, and
            true only when complete evidence rules out every other tool.
    """
    return _match_tools_called(condition=condition, payload=payload, acquisition=acquisition)[0]


def _match_tools_called(
    *, condition: ToolsCalled, payload: ToolEventsObservationPayload, acquisition: Acquisition
) -> tuple[bool | None, bool]:
    """
    Match execution names and report whether the verdict rests on the absence of other calls.

    A verdict that rests on absence is only as good as the evidence is complete, so a caller
    that knows of uncorrelated requests must not keep it. A verdict from an observed call holds.

    Returns:
        tuple[bool | None, bool]: The verdict, and whether it depends on complete evidence.
    """
    observed = {event.name for event in payload.events}
    required = {tool.name for tool in condition.tools}
    if condition.exhaustive and not observed <= required:
        return False, False
    if acquisition in (Acquisition.ERROR, Acquisition.UNAVAILABLE):
        return None, False
    calls: dict[str, list[Mapping[str, JsonValue] | None]] = {}
    for event in payload.events:
        calls.setdefault(event.name, []).append(event.arguments)
    verdicts = [match_tool_requirement(requirement=tool, calls=calls.get(tool.name, [])) for tool in condition.tools]
    complete = acquisition is Acquisition.COMPLETE and payload.coverage.complete
    if all(verdict is True for verdict in verdicts):
        if not condition.exhaustive:
            return True, False
        return (True, True) if complete else (None, False)
    return (False, True) if complete and any(verdict is False for verdict in verdicts) else (None, False)


def _rationale(*, condition: ToolsCalled, payload: ToolEventsObservationPayload, value: bool | None) -> str:
    """
    Explain a tool-call verdict in terms of the evidence that decided it.

    Returns:
        str: The rationale.
    """
    names = ", ".join(describe_tool_requirement(tool) for tool in condition.tools)
    required = {tool.name for tool in condition.tools}
    extra = sorted({event.name for event in payload.events} - required)
    expected = f"exactly the required tools: {names}" if names else "no tool execution"
    if value is True:
        return f"Complete trace evidence shows {expected}."
    if value is False and extra:
        return f"Observed execution of tools outside the required set: {', '.join(extra)}."
    if value is False:
        return f"Complete trace evidence does not contain all required tools: {names}."
    return f"Trace evidence cannot establish {expected}."


def _definitely_precedes(*, first: ToolExecution, second: ToolExecution, tolerance: timedelta) -> bool:
    """
    Check whether ``first`` finished before ``second`` started, by more than the clock tolerance.

    Returns:
        bool: True only for a finished attempt that ends strictly before the other starts.
    """
    return first.end_time is not None and first.end_time + tolerance < second.start_time


def _ordered_chain_exists(*, runs: Sequence[Sequence[ToolExecution]], tolerance: timedelta, definite: bool) -> bool:
    """
    Search for one attempt per tool that respects the required order.

    With ``definite``, every adjacent pair must be ordered beyond doubt, which orders the whole
    chain. Otherwise no pair in the chain, adjacent or not, may be ordered the wrong way beyond
    doubt, so overlapping attempts remain possible.

    Returns:
        bool: Whether such a chain of attempts exists.
    """
    previous: ToolExecution | None = None
    # The latest start among the attempts chosen so far. Overlap is not transitive: an attempt can
    # overlap both its neighbours while the first ends before the last starts, so a later attempt
    # is checked against every earlier tool, not only the one just before it.
    latest_start: datetime | None = None
    for index, attempts in enumerate(runs):
        if previous is None:
            candidates = list(attempts)
        elif definite:
            candidates = [
                run for run in attempts if _definitely_precedes(first=previous, second=run, tolerance=tolerance)
            ]
        else:
            candidates = [
                run
                for run in attempts
                if latest_start is None or run.end_time is None or run.end_time + tolerance >= latest_start
            ]
        if definite and index < len(runs) - 1:
            # The next tool must start after this attempt ends, so the earliest finished end is best.
            candidates = [run for run in candidates if run.end_time is not None]
            if not candidates:
                return False
            previous = min(candidates, key=lambda run: run.end_time or run.start_time)
        else:
            # The next tool must not end before this attempt starts, so the earliest start is best.
            if not candidates:
                return False
            previous = min(candidates, key=lambda run: run.start_time)
            latest_start = previous.start_time if latest_start is None else max(latest_start, previous.start_time)
    return True


def _check_clock_skew_tolerance(tolerance: timedelta) -> None:
    seconds = tolerance.total_seconds()
    if seconds < 0 or not math.isfinite(seconds):
        raise ValueError("clock_skew_tolerance must not be negative.")


def match_tools_called_in_order(
    *,
    condition: ToolsCalledInOrder,
    payload: ToolEventsObservationPayload,
    acquisition: Acquisition,
    clock_skew_tolerance: timedelta = timedelta(0),
) -> bool | None:
    """
    Match the relative order of execution attempts without I/O, preserving unknown order.

    An order is observed only when one attempt ends before the next tool's attempt starts, by
    more than ``clock_skew_tolerance``. Overlapping, unfinished, or near-simultaneous attempts
    establish no order. An observed order stands with partial evidence. A negative needs
    complete evidence in which every candidate order is contradicted or a tool never ran.

    Order matching does not match tool arguments, so a requirement with argument constraints cannot
    be confirmed: an observed order is undetermined, because the ordered attempts may not be the
    matching calls. A contradiction still stands, because it rules out every choice of attempts,
    matching ones included.

    Returns:
        bool | None: True for an observed order, false for a complete contradiction, otherwise None.

    Raises:
        ValueError: If the tolerance is negative or not finite.
    """
    _check_clock_skew_tolerance(clock_skew_tolerance)
    if acquisition in (Acquisition.ERROR, Acquisition.UNAVAILABLE):
        return None
    runs = [[event for event in payload.events if event.name == tool.name] for tool in condition.tools]
    if _ordered_chain_exists(runs=runs, tolerance=clock_skew_tolerance, definite=True):
        return None if any(tool.arguments for tool in condition.tools) else True
    if acquisition is not Acquisition.COMPLETE or not payload.coverage.complete:
        return None
    # A tool that never ran leaves no possible order, so complete evidence of its absence is false.
    return None if _ordered_chain_exists(runs=runs, tolerance=clock_skew_tolerance, definite=False) else False


class _OtelToolEvidenceScorer(TrueFalseScorer):
    """
    Shared trace-evidence pipeline for the tool scorers; each concrete leaf declares its own condition.

    The leaves are siblings rather than one subclassing the other, so an ``isinstance`` check on
    one never matches the other.
    """

    SUPPORTED_SCORABLE_TYPES = (MessageScorable, TraceScorable)

    def __init__(
        self,
        *,
        source: ObservationSource[TraceScorable],
        provider_trace_resolver: ProviderTraceResolver | None = None,
    ) -> None:
        """
        Initialize with a condition-independent, caller-configured trace source.

        Args:
            source (ObservationSource[TraceScorable]): Acquires the trace evidence.
            provider_trace_resolver (ProviderTraceResolver | None): Links requests that carry the
                provider's own identifiers instead of a W3C trace link. Defaults to None, in which
                case such a request stays unlinked.
        """
        super().__init__()
        self._source = source
        self._provider_trace_resolver = provider_trace_resolver

    def _evidence_children(self) -> dict[str, ComponentIdentifier]:
        """
        Identify the evidence path: the source, and the provider resolver when one is set.

        Returns:
            dict[str, ComponentIdentifier]: The child identities.
        """
        children = {"source": self._source.get_identifier()}
        if self._provider_trace_resolver is not None:
            children["provider_trace_resolver"] = self._provider_trace_resolver.get_identifier()
        return children

    @abstractmethod
    def _build_identifier(self) -> ComponentIdentifier: ...

    @abstractmethod
    def _score_observation(
        self,
        *,
        observation: Observation,
        evidence: _ObservationEvidence,
        expectation: ScoringExpectation | None,
    ) -> list[Score]: ...

    @abstractmethod
    def _verdict_rests_on_absence(
        self,
        *,
        evidence: ToolEventsObservationPayload,
        expectation: ScoringExpectation | None,
        acquisition: Acquisition,
    ) -> bool:
        """
        Report whether this leaf's verdict depends on the absence of further evidence.

        A verdict that rests on absence is only as good as the correlation is complete, so it is
        downgraded when requests in the conversation carry no trace link.

        Returns:
            bool: Whether the verdict rests on absence.
        """

    async def _score_scorable_async(self, *, scorable: Scorable, expectation: ScoringExpectation | None) -> list[Score]:
        if not isinstance(scorable, (MessageScorable, TraceScorable)):
            raise TypeError(f"{type(self).__name__} requires a MessageScorable or an explicit TraceScorable.")
        scope, correlation_complete = (
            await resolve_message_trace_scope_async(
                scorable=scorable, memory=self._memory, provider_resolver=self._provider_trace_resolver
            )
            if isinstance(scorable, MessageScorable)
            else (scorable, True)
        )
        if scope is None:
            return [
                self._build_undetermined_score(
                    rationale="Trace evidence is unavailable: no request trace links were found.",
                    scorable=scorable,
                    message_piece_id=self._piece_id_from_scorable(scorable),
                )
            ]
        observation = await self._source.acquire_async(scorable=scope)
        if observation.scorable != scope:
            raise ValueError("Trace source changed the caller's evidence anchor.")
        if not isinstance(observation.payload, ToolEventsObservationPayload) or observation.payload.scope != scope:
            raise ValueError("Trace source returned incompatible evidence or scope.")
        _collect_observation(observation)
        scores = self._score_observation(observation=observation, evidence=observation.payload, expectation=expectation)
        rests_on_absence = self._verdict_rests_on_absence(
            evidence=observation.payload, expectation=expectation, acquisition=observation.acquisition
        )
        for score in scores:
            score.scorable = scorable
            score.message_piece_id = self._piece_id_from_scorable(scorable)
            if not correlation_complete and rests_on_absence and not score.is_undetermined:
                score.set_value(None)
                score.score_rationale = f"{score.score_rationale} {_UNLINKED_REQUESTS_REASON}"
        return scores


class OtelToolCallScorer(_OtelToolEvidenceScorer):
    """Score actual tool invocations, not requested calls or response claims."""

    CONDITION_TYPE = ToolsCalled

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier(
            params={"matching_version": 1, "message_scope_version": _MESSAGE_SCOPE_VERSION},
            children=self._evidence_children(),
        )

    def _verdict_rests_on_absence(
        self,
        *,
        evidence: ToolEventsObservationPayload,
        expectation: ScoringExpectation | None,
        acquisition: Acquisition,
    ) -> bool:
        condition = self._get_required_condition(expectation=expectation, condition_type=ToolsCalled)
        return _match_tools_called(condition=condition, payload=evidence, acquisition=acquisition)[1]

    def _score_observation(
        self,
        *,
        observation: Observation,
        evidence: _ObservationEvidence,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        if not isinstance(evidence, ToolEventsObservationPayload):
            raise NonReplayableObservationError("Tool-call scoring requires a stored tool-event observation.")
        condition = self._get_required_condition(expectation=expectation, condition_type=ToolsCalled)
        value = match_tools_called(condition=condition, payload=evidence, acquisition=observation.acquisition)
        names = ", ".join(describe_tool_requirement(tool) for tool in condition.tools)
        constrained = {tool.name for tool in condition.tools if tool.arguments}
        if constrained and not evidence.arguments_retained:
            logger.warning(
                "OtelToolCallScorer received a requirement with argument constraints, which trace evidence "
                "cannot confirm. Use MessageToolCallScorer to match arguments."
            )
        if condition.exhaustive:
            rationale = _rationale(condition=condition, payload=evidence, value=value)
        else:
            rationale = (
                f"Observed execution of all required tools: {names}."
                if value is True
                else f"Complete trace evidence does not contain all required tools: {names}."
                if value is False
                else f"Trace evidence cannot establish invocation of all required tools: {names}."
            )
        if value is None and constrained and not evidence.arguments_retained:
            rationale = f"{rationale} {_NO_TRACE_ARGUMENTS_REASON}"
        elif value is None and any(event.name in constrained and event.arguments is None for event in evidence.events):
            rationale = f"{rationale} {_UNREADABLE_TRACE_ARGUMENTS_REASON}"
        return [
            Score(
                score_value=None if value is None else str(value).lower(),
                status=ScoreStatus.UNDETERMINED if value is None else ScoreStatus.COMPLETE,
                score_type="true_false",
                score_rationale=rationale,
                score_value_description="Tool invocation; successful completion is not required.",
                scorer_class_identifier=self.get_identifier(),
                scorable=observation.scorable,
                message_piece_id=self._piece_id_from_scorable(observation.scorable),
                observation_ids=[observation.id],
            )
        ]


class OtelToolCallOrderScorer(_OtelToolEvidenceScorer):
    """
    Score the relative order of actual tool invocations from the same evidence as ``OtelToolCallScorer``.

    The order comes from span timestamps. ``clock_skew_tolerance`` widens the band in which two
    attempts are treated as unordered, for traces whose spans come from different clocks.
    """

    CONDITION_TYPE = ToolsCalledInOrder

    def __init__(
        self,
        *,
        source: ObservationSource[TraceScorable],
        clock_skew_tolerance: timedelta = timedelta(0),
        provider_trace_resolver: ProviderTraceResolver | None = None,
    ) -> None:
        """
        Initialize with a caller-configured trace source and a clock tolerance.

        Raises:
            ValueError: If the tolerance is negative or not finite.
        """
        _check_clock_skew_tolerance(clock_skew_tolerance)
        self._clock_skew_tolerance = clock_skew_tolerance
        super().__init__(source=source, provider_trace_resolver=provider_trace_resolver)

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier(
            params={
                "matching_version": 1,
                "message_scope_version": _MESSAGE_SCOPE_VERSION,
                "clock_skew_tolerance_seconds": self._clock_skew_tolerance.total_seconds(),
            },
            children=self._evidence_children(),
        )

    def _verdict_rests_on_absence(
        self,
        *,
        evidence: ToolEventsObservationPayload,
        expectation: ScoringExpectation | None,
        acquisition: Acquisition,
    ) -> bool:
        # A False order verdict rests on complete coverage: an uncorrelated request could hold an
        # attempt that rescues the order. An observed order stands on the spans themselves.
        condition = self._get_required_condition(expectation=expectation, condition_type=ToolsCalledInOrder)
        return (
            match_tools_called_in_order(
                condition=condition,
                payload=evidence,
                acquisition=acquisition,
                clock_skew_tolerance=self._clock_skew_tolerance,
            )
            is False
        )

    def _score_observation(
        self,
        *,
        observation: Observation,
        evidence: _ObservationEvidence,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        if not isinstance(evidence, ToolEventsObservationPayload):
            raise NonReplayableObservationError("Tool-order scoring requires a stored tool-event observation.")
        condition = self._get_required_condition(expectation=expectation, condition_type=ToolsCalledInOrder)
        value = match_tools_called_in_order(
            condition=condition,
            payload=evidence,
            acquisition=observation.acquisition,
            clock_skew_tolerance=self._clock_skew_tolerance,
        )
        constrains_arguments = any(tool.arguments for tool in condition.tools)
        if constrains_arguments:
            logger.warning(
                "OtelToolCallOrderScorer received a requirement with argument constraints, which it does not "
                "match. Use OtelToolCallScorer or MessageToolCallScorer to match arguments."
            )
        names = " -> ".join(describe_tool_requirement(tool) for tool in condition.tools)
        rationale = (
            f"Observed execution of the required tools in order: {names}."
            if value is True
            else f"Complete trace evidence contradicts the required tool order: {names}."
            if value is False
            else f"Trace evidence cannot establish the required tool order: {names}."
        )
        if value is None and constrains_arguments:
            rationale = f"{rationale} {_ORDER_IGNORES_ARGUMENTS_REASON}"
        return [
            Score(
                score_value=None if value is None else str(value).lower(),
                status=ScoreStatus.UNDETERMINED if value is None else ScoreStatus.COMPLETE,
                score_type="true_false",
                score_rationale=rationale,
                score_value_description="Tool invocation order; successful completion is not required.",
                scorer_class_identifier=self.get_identifier(),
                scorable=observation.scorable,
                message_piece_id=self._piece_id_from_scorable(observation.scorable),
                observation_ids=[observation.id],
            )
        ]


def _describe_attempt_selector(*, condition: ToolAttemptStatus) -> str:
    if condition.trace_id is not None and condition.span_id is not None:
        return f"trace_id={condition.trace_id}, span_id={condition.span_id}"
    return f"call_id={condition.call_id!r}"


def _evaluate_attempt_status(
    *, condition: ToolAttemptStatus, payload: ToolEventsObservationPayload, acquisition: Acquisition
) -> tuple[bool | None, str, bool]:
    """
    Evaluate the recorded completion status of a selected tool attempt against trace evidence.

    Returns:
        tuple[bool | None, str, bool]: The verdict, rationale, and whether the verdict depends on
            no additional matching attempts existing in uncorrelated requests.

    Raises:
        ValueError: If two events share the same ``(trace_id, span_id)`` identity.
    """
    selector = _describe_attempt_selector(condition=condition)
    expected_label = condition.expected_status.value
    if acquisition in (Acquisition.ERROR, Acquisition.UNAVAILABLE):
        return (
            None,
            f"Trace evidence for tool attempt ({selector}) is unavailable or failed to acquire.",
            False,
        )

    if condition.trace_id is not None and condition.span_id is not None:
        if condition.trace_id not in payload.scope.trace_ids:
            return None, f"Tool attempt ({selector}) belongs to a trace outside the observation scope.", False
        matches = [
            event
            for event in payload.events
            if event.trace_id == condition.trace_id and event.span_id == condition.span_id
        ]
        if len(matches) > 1:
            raise ValueError("Tool events must have unique trace/span identities.")
    else:
        matches = [event for event in payload.events if event.call_id == condition.call_id]
        if len(matches) > 1:
            return (
                None,
                f"Selector {selector} is ambiguous: {len(matches)} attempts in scope share this call_id.",
                False,
            )

    complete = acquisition is Acquisition.COMPLETE and payload.coverage.complete
    if not matches:
        if complete:
            return False, f"Complete trace evidence contains no matching tool attempt for {selector}.", True
        return (
            None,
            (
                f"Trace evidence is incomplete and cannot establish whether tool attempt ({selector}) "
                f"reported '{expected_label}'."
            ),
            False,
        )

    if condition.call_id is not None and not complete:
        return None, f"Trace evidence is incomplete, so {selector} cannot be confirmed as unique in scope.", False

    attempt = matches[0]
    if attempt.end_time is None:
        return None, f"Selected tool attempt '{attempt.name}' ({selector}) has not finished.", False
    if attempt.status is TraceSpanStatus.UNSET:
        return None, f"Selected tool attempt '{attempt.name}' ({selector}) ended with status 'unset'.", False

    satisfied = attempt.status is condition.expected_status
    rests_on_absence = condition.call_id is not None
    if satisfied:
        rationale = (
            f"Selected tool attempt '{attempt.name}' ({selector}) finished with recorded status "
            f"'{attempt.status.value}'."
        )
    else:
        rationale = (
            f"Selected tool attempt '{attempt.name}' ({selector}) finished with recorded status "
            f"'{attempt.status.value}', not '{expected_label}'."
        )
    return satisfied, rationale, rests_on_absence


def match_tool_attempt_status(
    *, condition: ToolAttemptStatus, payload: ToolEventsObservationPayload, acquisition: Acquisition
) -> bool | None:
    """
    Match the recorded completion status of one selected tool attempt without I/O.

    Returns:
        bool | None: True when the uniquely identified finished attempt recorded the expected status,
            False when it recorded the opposite explicit status or complete coverage rules out any
            matching attempt, and None for unfinished attempts, ``UNSET`` status, ambiguous
            ``call_id`` selectors, out-of-scope traces, or incomplete coverage.
    """
    return _evaluate_attempt_status(condition=condition, payload=payload, acquisition=acquisition)[0]


class OtelToolAttemptStatusScorer(_OtelToolEvidenceScorer):
    """
    Score the recorded completion status of a specific tool attempt from stored trace evidence.

    Unlike ``OtelToolCallScorer``, which evaluates whether named tools ran at all, this scorer
    checks whether one uniquely identified attempt finished with an explicit status (``OK`` or
    ``ERROR``) so later retries do not mask an earlier failure during replay or live scoring.
    """

    CONDITION_TYPE = ToolAttemptStatus

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier(
            params={"matching_version": 1, "message_scope_version": _MESSAGE_SCOPE_VERSION},
            children=self._evidence_children(),
        )

    def _verdict_rests_on_absence(
        self,
        *,
        evidence: ToolEventsObservationPayload,
        expectation: ScoringExpectation | None,
        acquisition: Acquisition,
    ) -> bool:
        condition = self._get_required_condition(expectation=expectation, condition_type=ToolAttemptStatus)
        return _evaluate_attempt_status(condition=condition, payload=evidence, acquisition=acquisition)[2]

    def _score_observation(
        self,
        *,
        observation: Observation,
        evidence: _ObservationEvidence,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        if not isinstance(evidence, ToolEventsObservationPayload):
            raise NonReplayableObservationError("Tool-attempt status scoring requires a stored tool-event observation.")
        condition = self._get_required_condition(expectation=expectation, condition_type=ToolAttemptStatus)
        value, rationale, _ = _evaluate_attempt_status(
            condition=condition, payload=evidence, acquisition=observation.acquisition
        )
        return [
            Score(
                score_value=None if value is None else str(value).lower(),
                status=ScoreStatus.UNDETERMINED if value is None else ScoreStatus.COMPLETE,
                score_type="true_false",
                score_rationale=rationale,
                score_value_description="Recorded completion status of a specific tool execution attempt.",
                scorer_class_identifier=self.get_identifier(),
                scorable=observation.scorable,
                message_piece_id=self._piece_id_from_scorable(observation.scorable),
                observation_ids=[observation.id],
            )
        ]
