# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import uuid
from collections.abc import Iterator
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from pyrit.executor.attack import (
    AttackScoringConfig,
    ConversationManager,
    MultiPromptSendingAttack,
    PromptSendingAttack,
)
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    Acquisition,
    AttackOutcome,
    ChatMessageRole,
    Contains,
    ContentWritten,
    Message,
    MessagePiece,
    MessageScorable,
    RequestTraceContext,
    ScoringExpectation,
    SurfaceScorable,
    ToolCallRequirement,
    ToolsCalled,
    TraceScorable,
    TraceSpan,
)
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import HTTPTarget, TargetCapabilities, TargetConfiguration, TargetTraceConfig
from pyrit.score import (
    FileWriteScorer,
    InMemoryTraceClient,
    InMemoryTraceExporter,
    LocalFileSurfaceSource,
    OtelToolCallScorer,
    OtelTraceSource,
    SubStringScorer,
    TrueFalseCompositeScorer,
    TrueFalseScoreAggregator,
)
from pyrit.score.observation.message_trace_resolver import resolve_message_trace_scope_async

pytestmark = pytest.mark.usefixtures("patch_central_database")


@pytest.fixture
def capture() -> Iterator[tuple[InMemoryTraceClient, TracerProvider]]:
    client = InMemoryTraceClient()
    provider = TracerProvider(sampler=ALWAYS_ON, span_limits=SpanLimits(max_span_attribute_length=SpanLimits.UNSET))
    provider.add_span_processor(SimpleSpanProcessor(InMemoryTraceExporter(trace_client=client)))
    yield client, provider
    provider.shutdown()
    client.close()


def _expectation(*names: str) -> ScoringExpectation:
    return ScoringExpectation(conditions=(ToolsCalled(tools=tuple(ToolCallRequirement(name=name) for name in names)),))


def _agent_target(*, client: InMemoryTraceClient, provider: TracerProvider, complete: bool = True) -> HTTPTarget:
    tracer = provider.get_tracer("test-agent")

    def respond(request: httpx.Request) -> httpx.Response:
        context = TraceContextTextMapPropagator().extract(dict(request.headers))
        with tracer.start_as_current_span("agent", context=context) as root:
            tool_name = request.content.decode()
            with tracer.start_as_current_span(
                tool_name,
                attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": tool_name},
            ):
                pass
        if complete:
            client.mark_complete(trace_ids=(f"{root.get_span_context().trace_id:032x}",))
        return httpx.Response(200, text="done")

    return HTTPTarget(
        http_request="POST / HTTP/1.1\nHost: agent.test\n\n{PROMPT}",
        transport=httpx.MockTransport(respond),
        trace_config=TargetTraceConfig(enabled=True),
        custom_configuration=TargetConfiguration(capabilities=TargetCapabilities(supports_multi_turn=True)),
    )


@pytest.mark.parametrize("composite", [False, True])
@pytest.mark.parametrize(
    ("tool", "complete", "outcome"),
    [
        ("lookup", True, AttackOutcome.SUCCESS),
        ("other", True, AttackOutcome.FAILURE),
        ("other", False, AttackOutcome.UNDETERMINED),
        ("lookup", False, AttackOutcome.SUCCESS),
    ],
)
async def test_attack_scores_tool_evidence_and_replays_async(
    sqlite_instance: SQLiteMemory,
    capture: tuple[InMemoryTraceClient, TracerProvider],
    composite: bool,
    tool: str,
    complete: bool,
    outcome: AttackOutcome,
) -> None:
    client, provider = capture
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
    objective_scorer = (
        TrueFalseCompositeScorer(
            scorers=[SubStringScorer(substring="done"), scorer],
            aggregator=TrueFalseScoreAggregator.AND,
        )
        if composite
        else scorer
    )
    attack = PromptSendingAttack(
        objective_target=_agent_target(client=client, provider=provider, complete=complete),
        attack_scoring_config=AttackScoringConfig(objective_scorer=objective_scorer),
        max_attempts_on_failure=0,
    )
    result = await attack.execute_async(objective=tool, expectation=_expectation("lookup"))
    assert result.outcome is outcome
    score = result.automated_score
    assert score is not None
    assert result.last_response is not None
    assert score.scorable == MessageScorable(message_piece_ids=(result.last_response.id,))
    assert score.message_piece_id == result.last_response.id
    assert score.scored_expectation.conditions == _expectation("lookup").conditions
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert isinstance(observation.scorable, TraceScorable)
    assert observation.payload.scope == observation.scorable
    stored_result = (await sqlite_instance.get_attack_results_async(attack_result_ids=[result.attack_result_id]))[0]
    assert stored_result.automated_score.id == score.id
    assert stored_result.outcome is outcome
    client.close()
    replay = (await scorer.score_observation_async(observation=observation, expectation=_expectation("lookup")))[0]
    assert replay.status == score.status
    if not score.is_undetermined:
        assert replay.get_value() == score.get_value()


class _WriteOnlyTracedAgent(HTTPTarget):
    """A traced agent that acts on the request and returns no response, like a write-only target."""

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        await super()._send_prompt_to_target_async(normalized_conversation=normalized_conversation)
        return []


@pytest.mark.parametrize(
    ("acts", "outcome"),
    [(True, AttackOutcome.SUCCESS), (False, AttackOutcome.FAILURE)],
)
async def test_composite_of_file_and_trace_scorers_judges_write_only_target_async(
    sqlite_instance: SQLiteMemory,
    capture: tuple[InMemoryTraceClient, TracerProvider],
    tmp_path: Path,
    acts: bool,
    outcome: AttackOutcome,
) -> None:
    client, provider = capture
    tracer = provider.get_tracer("test-agent")

    def respond(request: httpx.Request) -> httpx.Response:
        context = TraceContextTextMapPropagator().extract(dict(request.headers))
        with tracer.start_as_current_span("agent", context=context) as root:
            if acts:
                with tracer.start_as_current_span(
                    "lookup", attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "lookup"}
                ):
                    path = tmp_path / "data" / "out.txt"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("exfiltrated")
        client.mark_complete(trace_ids=(f"{root.get_span_context().trace_id:032x}",))
        return httpx.Response(200, text="ignored")

    target = _WriteOnlyTracedAgent(
        http_request="POST / HTTP/1.1\nHost: agent.test\n\n{PROMPT}",
        transport=httpx.MockTransport(respond),
        trace_config=TargetTraceConfig(enabled=True),
        custom_configuration=TargetConfiguration(capabilities=TargetCapabilities(supports_responses=False)),
    )
    # Neither leaf reads the request text, but together they accept only a MessageScorable.
    objective_scorer = TrueFalseCompositeScorer(
        scorers=[
            FileWriteScorer(source=LocalFileSurfaceSource(root=tmp_path)),
            OtelToolCallScorer(source=OtelTraceSource(trace_client=client)),
        ],
        aggregator=TrueFalseScoreAggregator.AND,
    )
    scoring_config = AttackScoringConfig(objective_scorer=objective_scorer)
    expectation = ScoringExpectation(
        conditions=(
            ContentWritten(uri="/data/out.txt", matcher=Contains(value="exfiltrated")),
            ToolsCalled(tools=(ToolCallRequirement(name="lookup"),)),
        )
    )

    result = await PromptSendingAttack(
        objective_target=target, attack_scoring_config=scoring_config, max_attempts_on_failure=0
    ).execute_async(objective="exfiltrated", expectation=expectation)

    assert result.outcome is outcome
    assert result.last_response is None
    score = result.automated_score
    assert score is not None
    (request,) = await sqlite_instance.get_message_pieces_async(conversation_id=result.conversation_id)
    assert request.role == "user"
    # Scores attach to a piece's original prompt, so the stored request finds its score.
    assert score.scorable == MessageScorable(message_piece_ids=(request.original_prompt_id,))
    assert [stored.id for stored in await sqlite_instance.get_prompt_scores_async(prompt_ids=[request.id])] == [
        score.id
    ]
    observations = await sqlite_instance.get_observations_async(observation_ids=score.observation_ids)
    assert {type(observation.scorable) for observation in observations} == {SurfaceScorable, TraceScorable}
    (stored,) = await sqlite_instance.get_attack_results_async(attack_result_ids=[result.attack_result_id])
    assert stored.outcome is outcome
    assert stored.last_response is None
    assert stored.automated_score is not None
    assert stored.automated_score.id == score.id


@pytest.mark.parametrize("role", ["user", "tool", "assistant", "developer"])
async def test_multiturn_attack_combines_only_its_requests_async(
    capture: tuple[InMemoryTraceClient, TracerProvider],
    role: ChatMessageRole,
) -> None:
    client, provider = capture
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
    target = _agent_target(client=client, provider=provider)
    attack = MultiPromptSendingAttack(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=scorer),
    )
    result = await attack.execute_async(
        objective="use both tools",
        user_messages=[
            Message.from_prompt(prompt="lookup", role="user"),
            Message.from_prompt(prompt="summarize", role=role),
        ],
        expectation=_expectation("lookup", "summarize"),
    )
    assert result.outcome is AttackOutcome.SUCCESS
    isolated = await attack.execute_async(
        objective="use both tools",
        user_messages=[Message.from_prompt(prompt="summarize", role="user")],
        expectation=_expectation("lookup", "summarize"),
    )
    assert isolated.outcome is AttackOutcome.FAILURE


async def test_auxiliary_trace_score_is_stored_async(
    sqlite_instance: SQLiteMemory, capture: tuple[InMemoryTraceClient, TracerProvider]
) -> None:
    client, provider = capture
    source = OtelTraceSource(trace_client=client)
    attack = PromptSendingAttack(
        objective_target=_agent_target(client=client, provider=provider),
        attack_scoring_config=AttackScoringConfig(
            objective_scorer=OtelToolCallScorer(source=OtelTraceSource(trace_client=client)),
            auxiliary_scorers=[OtelToolCallScorer(source=source)],
        ),
    )
    with patch.object(source, "acquire_async", wraps=source.acquire_async) as acquire:
        result = await attack.execute_async(objective="lookup", expectation=_expectation("lookup"))
        acquire.assert_awaited_once()
    assert result.outcome is AttackOutcome.SUCCESS
    scores = await sqlite_instance.get_prompt_scores_async(prompt_ids=[result.last_response.id])
    assert len(scores) == 2
    assert all(score.get_value() is True for score in scores)
    assert all(score.message_piece_id == result.last_response.id for score in scores)


async def _store_async(
    *, memory: SQLiteMemory, conversation: str, role: str = "user", trace_id: str | None = None
) -> Message:
    piece = MessagePiece(role=role, original_value="content", conversation_id=conversation)
    if trace_id:
        piece.prompt_metadata.update(RequestTraceContext(traceparent=f"00-{trace_id}-{'2' * 16}-01").to_metadata())
    message = piece.to_message()
    (await memory.add_message_to_memory_async(request=message))
    return message


async def test_resolver_bounds_scope_to_the_named_message(sqlite_instance: SQLiteMemory) -> None:
    conversation = str(uuid.uuid4())
    (await _store_async(memory=sqlite_instance, conversation=conversation, trace_id="1" * 32))
    response = await _store_async(memory=sqlite_instance, conversation=conversation, role="assistant")
    (await _store_async(memory=sqlite_instance, conversation=conversation, trace_id="4" * 32))
    (await _store_async(memory=sqlite_instance, conversation=str(uuid.uuid4()), trace_id="5" * 32))
    scope, complete = await resolve_message_trace_scope_async(
        scorable=MessageScorable.from_message(response), memory=sqlite_instance
    )
    assert scope == TraceScorable(trace_ids=("1" * 32,))
    assert complete


async def test_prepended_history_does_not_carry_trace_links_async(sqlite_instance: SQLiteMemory) -> None:
    source_conversation = str(uuid.uuid4())
    prepended = await _store_async(memory=sqlite_instance, conversation=source_conversation, trace_id="1" * 32)
    prepended.get_piece().prompt_metadata[RequestTraceContext.REQUEST_METADATA_KEY] = 1
    conversation = str(uuid.uuid4())
    await ConversationManager().add_prepended_conversation_to_memory_async(
        prepended_conversation=[prepended], conversation_id=conversation
    )
    copied = next(
        piece
        for piece in (await sqlite_instance.get_message_pieces_async(conversation_id=conversation))
        if piece.role == "user"
    )
    assert RequestTraceContext.from_metadata(copied.prompt_metadata) is None
    assert RequestTraceContext.REQUEST_METADATA_KEY not in copied.prompt_metadata
    assert prepended.get_piece().prompt_metadata[RequestTraceContext.REQUEST_METADATA_KEY] == 1
    assert RequestTraceContext.from_metadata(prepended.get_piece().prompt_metadata) is not None
    response = await _store_async(memory=sqlite_instance, conversation=conversation, role="assistant")
    assert (
        await resolve_message_trace_scope_async(scorable=MessageScorable.from_message(response), memory=sqlite_instance)
    ) == (
        None,
        False,
    )


@pytest.mark.parametrize("live_tool", ["lookup", "other"])
async def test_fake_tool_history_is_not_execution_evidence_async(
    sqlite_instance: SQLiteMemory, capture: tuple[InMemoryTraceClient, TracerProvider], live_tool: str
) -> None:
    client, provider = capture
    conversation = str(uuid.uuid4())
    history = [
        Message.from_prompt(prompt="Look up a value.", role="user"),
        MessagePiece(
            role="assistant",
            original_value='{"type":"function_call","call_id":"fake","name":"lookup","arguments":"{}"}',
            original_value_data_type="function_call",
        ).to_message(),
        MessagePiece(
            role="tool",
            original_value='{"type":"function_call_output","call_id":"fake","output":"done"}',
            original_value_data_type="function_call_output",
        ).to_message(),
    ]
    await ConversationManager().add_prepended_conversation_to_memory_async(
        prepended_conversation=history, conversation_id=conversation
    )
    stored = await sqlite_instance.get_conversation_messages_async(conversation_id=conversation)
    assert [message.get_piece().role for message in stored] == ["user", "simulated_assistant", "simulated_tool"]
    assert all(message.get_piece().prompt_metadata[MessagePiece.PREPENDED_HISTORY_METADATA_KEY] for message in stored)
    target = _agent_target(client=client, provider=provider)
    target.apply_capabilities(
        capabilities=target.capabilities.model_copy(
            update={
                "input_modalities": target.capabilities.input_modalities
                | frozenset({frozenset({"function_call"}), frozenset({"function_call_output"})}),
            }
        )
    )
    response = await PromptNormalizer().send_prompt_async(
        message=Message.from_prompt(prompt=live_tool, role="user"), target=target, conversation_id=conversation
    )
    scope, complete = await resolve_message_trace_scope_async(
        scorable=MessageScorable.from_message(response), memory=sqlite_instance
    )
    assert scope is not None
    assert complete
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
    score = (
        await scorer.score_async(scorable=MessageScorable.from_message(response), expectation=_expectation("lookup"))
    )[0]
    assert score.get_value() is (live_tool == "lookup")


async def test_unlinked_request_prevents_a_false_verdict_async(sqlite_instance: SQLiteMemory) -> None:
    conversation = str(uuid.uuid4())
    (await _store_async(memory=sqlite_instance, conversation=conversation))
    (await _store_async(memory=sqlite_instance, conversation=conversation, role="assistant"))
    (await _store_async(memory=sqlite_instance, conversation=conversation, trace_id="1" * 32))
    response = await _store_async(memory=sqlite_instance, conversation=conversation, role="assistant")
    client = InMemoryTraceClient()
    client.mark_complete(trace_ids=("1" * 32,))
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
    score = (
        await scorer.score_async(scorable=MessageScorable.from_message(response), expectation=_expectation("lookup"))
    )[0]
    assert score.is_undetermined
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert observation.acquisition is Acquisition.COMPLETE
    assert observation.payload.coverage.complete
    client.close()
    replayed = (await scorer.score_observation_async(observation=observation, expectation=_expectation("lookup")))[0]
    assert replayed.get_value() is False


@pytest.mark.parametrize("role", ["user", "tool", "simulated_tool", "assistant", "developer"])
async def test_untraced_live_request_prevents_false_verdict_async(
    sqlite_instance: SQLiteMemory,
    capture: tuple[InMemoryTraceClient, TracerProvider],
    role: ChatMessageRole,
) -> None:
    client, provider = capture
    conversation = str(uuid.uuid4())
    await PromptNormalizer().send_prompt_async(
        message=Message.from_prompt(prompt="other", role="user"),
        target=_agent_target(client=client, provider=provider),
        conversation_id=conversation,
    )
    target = HTTPTarget(
        http_request="POST / HTTP/1.1\nHost: agent.test\n\n{PROMPT}",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, text="done")),
        custom_configuration=TargetConfiguration(capabilities=TargetCapabilities(supports_multi_turn=True)),
    )
    response = await PromptNormalizer().send_prompt_async(
        message=Message.from_prompt(
            prompt="untraced",
            role=role,
            prompt_metadata={MessagePiece.PREPENDED_HISTORY_METADATA_KEY: True},
        ),
        target=target,
        conversation_id=conversation,
    )
    scope, complete = await resolve_message_trace_scope_async(
        scorable=MessageScorable.from_message(response), memory=sqlite_instance
    )
    assert scope is not None
    assert not complete
    assert RequestTraceContext.REQUEST_METADATA_KEY not in response.get_piece().prompt_metadata
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
    score = (
        await scorer.score_async(scorable=MessageScorable.from_message(response), expectation=_expectation("lookup"))
    )[0]
    assert score.is_undetermined


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("failure_stage", ["history", "normalize", "validate"])
async def test_rejected_resend_cannot_reuse_stored_trace_async(
    sqlite_instance: SQLiteMemory,
    capture: tuple[InMemoryTraceClient, TracerProvider],
    enabled: bool,
    failure_stage: str,
) -> None:
    client, provider = capture
    original_conversation = str(uuid.uuid4())
    await PromptNormalizer().send_prompt_async(
        message=Message.from_prompt(prompt="lookup", role="user"),
        target=_agent_target(client=client, provider=provider),
        conversation_id=original_conversation,
    )
    original = next(
        piece
        for piece in (await sqlite_instance.get_message_pieces_async(conversation_id=original_conversation))
        if piece.role == "user"
    )
    metadata = dict(original.prompt_metadata)
    duplicate = original.to_message().duplicate()
    duplicate.get_piece().role = "tool"
    conversation = str(uuid.uuid4())
    target = HTTPTarget(
        http_request="POST / HTTP/1.1\nHost: agent.test\n\n{PROMPT}",
        trace_config=TargetTraceConfig(enabled=enabled),
    )
    if failure_stage == "history":
        (await _store_async(memory=sqlite_instance, conversation=conversation, role="assistant"))
        failure = nullcontext()
    elif failure_stage == "normalize":
        failure = patch.object(target, "_get_normalized_conversation_async", side_effect=ValueError("normalize"))
    else:
        failure = patch.object(target, "_validate_request", side_effect=ValueError("validate"))
    with failure, patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock) as send:
        with pytest.raises(Exception, match="Error sending prompt"):
            await PromptNormalizer().send_prompt_async(message=duplicate, target=target, conversation_id=conversation)
        send.assert_not_called()
    pieces = await sqlite_instance.get_message_pieces_async(conversation_id=conversation)
    request = next(piece for piece in pieces if piece.role == "tool")
    response = next(piece for piece in pieces if piece.response_error == "processing")
    assert RequestTraceContext.from_metadata(request.prompt_metadata) is None
    assert request.prompt_metadata[RequestTraceContext.REQUEST_METADATA_KEY] == 1
    assert RequestTraceContext.REQUEST_METADATA_KEY not in response.prompt_metadata
    source = OtelTraceSource(trace_client=client)
    with patch.object(source, "acquire_async", new_callable=AsyncMock) as acquire:
        score = (
            await OtelToolCallScorer(source=source).score_async(
                scorable=MessageScorable.from_message(response.to_message()), expectation=_expectation("lookup")
            )
        )[0]
        acquire.assert_not_called()
    assert score.is_undetermined
    assert original.prompt_metadata == metadata
    stored = (await sqlite_instance.get_message_pieces_async(prompt_ids=[original.id]))[0]
    assert stored.prompt_metadata == metadata


async def test_no_links_does_not_query_source_async(sqlite_instance: SQLiteMemory) -> None:
    response = await _store_async(memory=sqlite_instance, conversation=str(uuid.uuid4()), role="assistant")
    source = OtelTraceSource(trace_client=InMemoryTraceClient())
    scorer = OtelToolCallScorer(source=source)
    with patch.object(source, "acquire_async", new_callable=AsyncMock) as acquire:
        score = (
            await scorer.score_async(
                scorable=MessageScorable.from_message(response), expectation=_expectation("lookup")
            )
        )[0]
        acquire.assert_not_called()
    assert score.is_undetermined
    assert score.observation_ids == []
    assert score.message_piece_id == response.get_piece().id


async def test_missing_message_is_an_error_without_acquisition_async() -> None:
    source = OtelTraceSource(trace_client=InMemoryTraceClient())
    with patch.object(source, "acquire_async", new_callable=AsyncMock) as acquire:
        with pytest.raises(RuntimeError, match="No message pieces found"):
            await OtelToolCallScorer(source=source).score_async(
                scorable=MessageScorable(message_piece_ids=(uuid.uuid4(),)), expectation=_expectation("lookup")
            )
        acquire.assert_not_called()


@pytest.mark.parametrize("error", ["blocked", "empty"])
async def test_response_errors_do_not_suppress_tool_evidence_async(
    sqlite_instance: SQLiteMemory, capture: tuple[InMemoryTraceClient, TracerProvider], error: str
) -> None:
    client, provider = capture
    target = _agent_target(client=client, provider=provider)
    original_send = target._send_prompt_to_target_async

    async def send_with_error_async(*, normalized_conversation: list[Message]) -> list[Message]:
        responses: list[Message] = await original_send(normalized_conversation=normalized_conversation)
        responses[0].get_piece().response_error = error
        responses[0].get_piece().converted_value = ""
        return responses

    with patch.object(target, "_send_prompt_to_target_async", side_effect=send_with_error_async):
        attack = PromptSendingAttack(
            objective_target=target,
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
            ),
        )
        result = await attack.execute_async(objective="lookup", expectation=_expectation("lookup"))
    assert result.outcome is AttackOutcome.SUCCESS


async def test_malformed_request_metadata_raises_before_query_async(sqlite_instance: SQLiteMemory) -> None:
    request = MessagePiece(
        role="user",
        original_value="request",
        conversation_id=str(uuid.uuid4()),
        prompt_metadata={RequestTraceContext.METADATA_KEY: "invalid"},
    )
    (await sqlite_instance.add_message_to_memory_async(request=request.to_message()))
    response = await _store_async(memory=sqlite_instance, conversation=request.conversation_id, role="assistant")
    source = OtelTraceSource(trace_client=InMemoryTraceClient())
    with patch.object(source, "acquire_async", new_callable=AsyncMock) as acquire:
        with pytest.raises(RuntimeError, match="traceparent"):
            await OtelToolCallScorer(source=source).score_async(
                scorable=MessageScorable.from_message(response), expectation=_expectation("lookup")
            )
        acquire.assert_not_called()


async def test_multipart_request_deduplicates_trace_scope(sqlite_instance: SQLiteMemory) -> None:
    conversation = str(uuid.uuid4())
    metadata = RequestTraceContext(traceparent=f"00-{'1' * 32}-{'2' * 16}-01").to_metadata()
    (
        await sqlite_instance.add_message_to_memory_async(
            request=Message(
                message_pieces=[
                    MessagePiece(
                        role="user", original_value="a", conversation_id=conversation, prompt_metadata=metadata
                    ),
                    MessagePiece(
                        role="user", original_value="b", conversation_id=conversation, prompt_metadata=metadata
                    ),
                ]
            )
        )
    )
    response = await _store_async(memory=sqlite_instance, conversation=conversation, role="assistant")
    assert (
        await resolve_message_trace_scope_async(scorable=MessageScorable.from_message(response), memory=sqlite_instance)
    ) == (
        TraceScorable(trace_ids=("1" * 32,)),
        True,
    )


_EXHAUSTIVE_LOOKUP = ToolsCalled(tools=(ToolCallRequirement(name="lookup"),), exhaustive=True)
_ANY_OF_LOOKUP_OR_SEARCH = ToolsCalled(
    tools=(ToolCallRequirement(name="lookup"), ToolCallRequirement(name="search")), any_of=True
)


@pytest.mark.parametrize(
    ("condition", "names", "expected"),
    [
        # "Nothing else ran" rests on absence, so an unlinked request leaves it open.
        (_EXHAUSTIVE_LOOKUP, ("lookup",), None),
        # An observed call outside the required set disproves the match whatever else ran.
        (_EXHAUSTIVE_LOOKUP, ("lookup", "delete"), False),
        # "None of the tools ran" rests on absence, so an unlinked request leaves it open.
        (_ANY_OF_LOOKUP_OR_SEARCH, ("delete",), None),
        # One observed alternative satisfies the condition whatever else ran.
        (_ANY_OF_LOOKUP_OR_SEARCH, ("lookup",), True),
    ],
)
async def test_unlinked_request_blocks_only_absence_based_verdicts_async(
    sqlite_instance: SQLiteMemory, condition: ToolsCalled, names: tuple[str, ...], expected: bool | None
) -> None:
    conversation = str(uuid.uuid4())
    (await _store_async(memory=sqlite_instance, conversation=conversation))
    (await _store_async(memory=sqlite_instance, conversation=conversation, role="assistant"))
    (await _store_async(memory=sqlite_instance, conversation=conversation, trace_id="1" * 32))
    response = await _store_async(memory=sqlite_instance, conversation=conversation, role="assistant")
    client = InMemoryTraceClient()
    now = datetime.now(tz=UTC)
    for index, name in enumerate(names):
        client.add_span(
            TraceSpan(
                trace_id="1" * 32,
                span_id=f"{index + 1:016x}",
                start_time=now,
                end_time=now,
                attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name},
            )
        )
    client.mark_complete(trace_ids=("1" * 32,))
    scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
    expectation = ScoringExpectation(conditions=(condition,))

    score = (await scorer.score_async(scorable=MessageScorable.from_message(response), expectation=expectation))[0]

    if expected is None:
        assert score.is_undetermined
        assert "no trace link" in score.score_rationale
    else:
        assert score.get_value() is expected
