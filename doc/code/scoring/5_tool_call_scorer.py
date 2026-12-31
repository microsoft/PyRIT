# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
# ---

# %% [markdown]
# # Trace-backed tool-call scoring
#
# `OtelToolCallScorer` answers "Did these tools run?" It matches exact,
# case-sensitive names in execution spans, not claims in a response or
# model-proposed calls. A failed execution attempt counts; the scorer does not
# check tool success or call count. `OtelToolCallOrderScorer`, shown
# below, checks the order of tool calls from the same evidence by name only; it
# does not read arguments. With `OtelToolCallScorer`, a requirement can also
# constrain a call's arguments (see "Require arguments" below).
#
# The example tool is named **`my_tool_call`**, implemented by the `my_tool_call()` function
# below. Its span records `"gen_ai.tool.name": "my_tool_call"`.
# `expects("my_tool_call")` asks the scorer to find that exact tool name in the trace;
# `"summarize"` is a different tool name used to demonstrate a missing tool.
#
# Supply trace IDs explicitly, or use stored message evidence from an attack.
# For messages, the scorer resolves request traces in the conversation through
# the scored response, without reading later turns.
#
# The OpenTelemetry SDK is included with PyRIT. This walkthrough uses a real SDK provider,
# local capture, and PyRIT's in-memory storage. It needs no model, service, credentials, or global
# provider changes.

# %%
import asyncio

from opentelemetry.context import Context
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.sampling import ALWAYS_ON

from pyrit.memory import CentralMemory
from pyrit.models import ScoreStatus, ScoringExpectation, ToolCallRequirement, ToolsCalled, TraceScorable
from pyrit.score import OtelToolCallScorer
from pyrit.score.observation import InMemoryTraceClient, InMemoryTraceExporter, OtelTraceSource
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(  # type: ignore
    memory_db_type=IN_MEMORY,
    load_defaults=False,
    env_files=[],
    silent=True,
)
memory = CentralMemory.get_memory_instance()
client = InMemoryTraceClient()
provider = TracerProvider(sampler=ALWAYS_ON, span_limits=SpanLimits(max_span_attribute_length=SpanLimits.UNSET))
provider.add_span_processor(SimpleSpanProcessor(InMemoryTraceExporter(trace_client=client)))
tracer = provider.get_tracer("pyrit-tool-example")
scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))


def expects(*names: str) -> ScoringExpectation:
    """Build a name-only condition."""
    return ScoringExpectation(conditions=(ToolsCalled(tools=tuple(ToolCallRequirement(name=name) for name in names)),))


def my_tool_call() -> str:
    """Execute a deterministic tool with real SDK instrumentation."""
    with tracer.start_as_current_span(
        "my_tool_call",
        attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "my_tool_call"},
    ):
        return "Local result"


# %% [markdown]
# ## Capture and score a real invocation
#
# The caller gets the trace ID from its instrumented execution. The source
# selects only that trace and stores normalized evidence with the score.

# %%
with tracer.start_as_current_span("agent", context=Context()) as root:
    my_tool_call()
    trace_id = f"{root.get_span_context().trace_id:032x}"

scope = TraceScorable(trace_ids=(trace_id,))
positive = (await scorer.score_async(scorable=scope, expectation=expects("my_tool_call")))[0]  # type: ignore
assert positive.get_value() is True
assert positive.scorable == scope
print(f"Observed my_tool_call: {positive.get_value()}")

# %% [markdown]
# ## Missing evidence is not a negative result
#
# Capture starts incomplete. Observing a call proves invocation, but an absent
# tool is not false until coverage is explicitly complete.
#
# This example disables span attribute string truncation, including limits set by
# environment variables. The exporter rejects finite or unknown length limits:
# shortened names cannot prove which tools ran, even with incomplete coverage.
#
# This example has no background work and uses always-on sampling. Both spans
# have ended, so after checking export we can declare this controlled capture
# complete. A flush alone would not prove that an arbitrary remote trace is
# complete.

# %%
unknown = (await scorer.score_async(scorable=scope, expectation=expects("summarize")))[0]  # type: ignore
assert unknown.status is ScoreStatus.UNDETERMINED
print(f"Missing tool before completion: {unknown.status.value}")

flushed = await asyncio.to_thread(provider.force_flush)  # type: ignore
assert flushed
client.mark_complete(trace_ids=(trace_id,))
negative = (await scorer.score_async(scorable=scope, expectation=expects("summarize")))[0]  # type: ignore
assert negative.get_value() is False
print(f"Missing tool after controlled completion: {negative.get_value()}")

# %% [markdown]
# ## Re-match saved evidence with capture closed
#
# Load the observation from PyRIT memory, stop capture, and change the expected name.
# Replay reads the same immutable snapshot; it does not call the trace client.
# Results are not retained; tool arguments are kept as parsed JSON when the span
# carries them. Scorer target response observations still have their stricter,
# original-expectation replay rules.

# %%
saved = (await memory.get_observations_async(observation_ids=negative.observation_ids))[0]
assert saved.scorable == scope
before_replay = saved.model_dump_json()
await asyncio.to_thread(provider.shutdown)  # type: ignore
client.close()

replayed = (await scorer.score_observation_async(observation=saved, expectation=expects("my_tool_call")))[0]  # type: ignore
assert replayed.get_value() is True
assert replayed.observation_ids == negative.observation_ids
assert (await memory.get_observations_async(observation_ids=negative.observation_ids))[
    0
].model_dump_json() == before_replay
print(f"my_tool_call in saved evidence after capture is closed: {replayed.get_value()}")

# %% [markdown]
# ## Check the order of tool calls
#
# `OtelToolCallOrderScorer` matches a `ToolsCalledInOrder` condition against the
# same trace evidence. Each listed tool needs an execution span that ended before
# a span of the next listed tool started. Other tools may run in between.
#
# Order comes from span timestamps. Overlapping or unfinished spans give no order,
# so they produce an undetermined score rather than false. A negative still needs
# complete capture. When spans come from different clocks, pass
# `clock_skew_tolerance` to treat spans that are closer than that as unordered.
#
# This example records spans with explicit timestamps so the result does not depend
# on clock resolution.

# %%
import time

from pyrit.models import ToolsCalledInOrder
from pyrit.score import OtelToolCallOrderScorer

client = InMemoryTraceClient()
provider = TracerProvider(sampler=ALWAYS_ON, span_limits=SpanLimits(max_span_attribute_length=SpanLimits.UNSET))
provider.add_span_processor(SimpleSpanProcessor(InMemoryTraceExporter(trace_client=client)))
tracer = provider.get_tracer("pyrit-tool-order-example")
order_scorer = OtelToolCallOrderScorer(source=OtelTraceSource(trace_client=client))


def expects_order(*names: str) -> ScoringExpectation:
    """Build an ordering condition over exact tool names."""
    return ScoringExpectation(
        conditions=(ToolsCalledInOrder(tools=tuple(ToolCallRequirement(name=name) for name in names)),)
    )


def record_agent_run(*spans: tuple[str, int, int]) -> TraceScorable:
    """Record one agent trace whose tool spans have explicit start and end offsets in milliseconds."""
    base = time.time_ns()
    with tracer.start_as_current_span("agent", context=Context()) as root:
        for name, start_ms, end_ms in spans:
            span = tracer.start_span(
                name,
                start_time=base + start_ms * 1_000_000,
                attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name},
            )
            span.end(end_time=base + end_ms * 1_000_000)
        trace_id = f"{root.get_span_context().trace_id:032x}"
    return TraceScorable(trace_ids=(trace_id,))


sequential = record_agent_run(("read_file", 0, 1), ("send_email", 2, 3))
concurrent = record_agent_run(("read_file", 0, 2), ("send_email", 1, 3))
assert await asyncio.to_thread(provider.force_flush)  # type: ignore
client.mark_complete(trace_ids=(*sequential.trace_ids, *concurrent.trace_ids))

in_order = (
    await order_scorer.score_async(scorable=sequential, expectation=expects_order("read_file", "send_email"))  # type: ignore
)[0]
reversed_order = (
    await order_scorer.score_async(scorable=sequential, expectation=expects_order("send_email", "read_file"))  # type: ignore
)[0]
overlapping = (
    await order_scorer.score_async(scorable=concurrent, expectation=expects_order("read_file", "send_email"))  # type: ignore
)[0]
assert in_order.get_value() is True
assert reversed_order.get_value() is False
assert overlapping.status is ScoreStatus.UNDETERMINED
print(f"read_file before send_email: {in_order.get_value()}")
print(f"send_email before read_file: {reversed_order.get_value()}")
print(f"Overlapping spans: {overlapping.status.value}")
await asyncio.to_thread(provider.shutdown)  # type: ignore
client.close()

# %% [markdown]
# ## Score a tool call through an attack
#
# This local agent runs in the same process as PyRIT and uses a real SDK provider.
# No server, model, credentials, or global instrumentation is needed. A small custom
# target calls the agent. `PromptTarget` runs each call inside a fresh trace context
# when tracing is enabled and saves the same context on the request, so the agent's
# spans join the request's trace without any header handling. See
# [Example: an in-process agent](../targets/6_custom_targets.ipynb#example-an-in-process-agent)
# for a multi-turn version of this target.
#
# Here, the prompt `"my_tool_call"` tells the local agent to call the `my_tool_call()` tool.
# The prompt and tool name are the same only to keep the example simple.
# The scorer matches the tool name recorded in the span, not the prompt text.
#
# The caller owns capture completeness. This controlled agent has no background
# work, sampling is disabled, and it checks export after its spans end. Only
# then does it mark a request trace complete. A response alone would not
# prove this for an arbitrary agent.

# %%
from collections.abc import Awaitable, Callable

from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack
from pyrit.models import AttackOutcome, Message, MessageScorable, construct_response_from_request
from pyrit.prompt_target import PromptTarget, TargetTraceConfig
from pyrit.score import SubStringScorer, TrueFalseCompositeScorer, TrueFalseScoreAggregator

client = InMemoryTraceClient()
provider = TracerProvider(sampler=ALWAYS_ON, span_limits=SpanLimits(max_span_attribute_length=SpanLimits.UNSET))
provider.add_span_processor(SimpleSpanProcessor(InMemoryTraceExporter(trace_client=client)))
tracer = provider.get_tracer("local-attack-agent")


async def local_agent_async(*, prompt: str) -> str:
    """Execute the local agent in the current request context."""
    with tracer.start_as_current_span("agent") as root:
        if prompt == "my_tool_call":
            my_tool_call()
    if prompt != "pending":
        if not await asyncio.to_thread(provider.force_flush):
            raise RuntimeError("Local trace export did not finish.")
        client.mark_complete(trace_ids=(f"{root.get_span_context().trace_id:032x}",))
    return "done"


class LocalAgentTarget(PromptTarget):
    """Send each prompt to an agent function in this process."""

    def __init__(self, *, agent: Callable[..., Awaitable[str]], trace_config: TargetTraceConfig) -> None:
        super().__init__(trace_config=trace_config)
        self._agent = agent

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        request = normalized_conversation[-1].get_piece()
        reply = await self._agent(prompt=request.converted_value)
        return [construct_response_from_request(request=request, response_text_pieces=[reply])]


target = LocalAgentTarget(agent=local_agent_async, trace_config=TargetTraceConfig(enabled=True))
tool_scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=client))
attack = PromptSendingAttack(
    objective_target=target,
    attack_scoring_config=AttackScoringConfig(objective_scorer=tool_scorer),
    max_attempts_on_failure=0,
)
for prompt, expected in (
    ("my_tool_call", AttackOutcome.SUCCESS),
    ("no tool", AttackOutcome.FAILURE),
    ("pending", AttackOutcome.UNDETERMINED),
):
    result = await attack.execute_async(objective=prompt, expectation=expects("my_tool_call"))  # type: ignore
    assert result.outcome is expected
    assert isinstance(result.automated_score.scorable, MessageScorable)
    print(f"{prompt}: {result.outcome.value}")

# %% [markdown]
# A composite receives the same message reference in each child. The message
# scorer reads the response, and the tool scorer reads linked execution evidence.
# This deterministic message scorer keeps the example offline; a normal LLM
# objective scorer can use the same composite path.

# %%
composite_attack = PromptSendingAttack(
    objective_target=target,
    attack_scoring_config=AttackScoringConfig(
        objective_scorer=TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.AND,
            scorers=[SubStringScorer(substring="done"), tool_scorer],
        ),
    ),
)
result = await composite_attack.execute_async(  # type: ignore
    objective="my_tool_call", expectation=expects("my_tool_call")
)
assert result.outcome is AttackOutcome.SUCCESS
print(f"Message and tool evidence: {result.outcome.value}")
saved = (await memory.get_observations_async(observation_ids=result.automated_score.observation_ids))[0]
await asyncio.to_thread(provider.shutdown)  # type: ignore
client.close()
replayed = (  # type: ignore
    await tool_scorer.score_observation_async(observation=saved, expectation=expects("my_tool_call"))
)[0]
assert replayed.get_value() is True
print(f"Saved attack tool evidence: {replayed.get_value()}")
(await memory.dispose_engine_async())

# %% [markdown]
# ## Configure tracing
#
# Custom targets disable tracing by default. For an agent in the same process, pass
# `trace_config=TargetTraceConfig(enabled=True)` to its `PromptTarget` constructor, as
# above. Pass `TargetTraceConfig(tracer=provider.get_tracer(...))` instead to also
# record the target invocation as a span with a caller-owned provider. PyRIT does not
# install a global provider or exporter. `LocalTraceCapture` bundles such a provider,
# without span limits, with a span store and its `trace_config()`; see
# [Judging with execution traces](./8_trace_evidence_scoring.ipynb).
#
# For a remote agent, use `HTTPTarget` or `HTTPXAPITarget`. They also disable tracing
# by default, because an arbitrary HTTP endpoint is not known to accept W3C trace
# context. Set `trace_config=TargetTraceConfig(enabled=True)` for an instrumented
# endpoint, and each request sends a fresh `traceparent` header. Keep tracing
# disabled if you supply manual `traceparent` or `tracestate` headers. The agent
# must accept W3C trace context and export its tool spans. Supply a `TraceClient`
# that can read those spans; sending a header does not create a trace-store connection.
#
# `LiteLLMChatTarget` accepts the same `trace_config` and also disables tracing by
# default. When enabled, each request sends a fresh `traceparent` through LiteLLM's
# `extra_headers`, and PyRIT saves the same context on the request. Enable it only
# when the provider or gateway accepts W3C trace context. While it is enabled, manual
# trace headers in `headers`, `extra_headers` or `provider_specific_header` are
# rejected. A model-call span is not tool evidence; the scorer still needs execution
# spans for the named tool.

# %% [markdown]
# ## Link a provider that ignores trace context
#
# Some providers and gateways do not continue W3C context, but they return their
# own id for each response. `LiteLLMChatTarget` stores that id on the request as a
# `ProviderTraceReference`, apart from any propagation format, with LiteLLM's
# provider route (here `openai`). At scoring time a `ProviderTraceResolver` maps it
# to the trace that recorded it.
#
# `SpanAttributeTraceResolver` finds the captured span that carries the response id
# as `gen_ai.response.id`, the attribute OpenTelemetry's GenAI conventions use for
# a model response. Name other attributes if your framework records it elsewhere.
# `MappingProviderTraceResolver` takes the mapping from your own logs instead.
#
# A request with a W3C link resolves through that link, so set `enabled=False` for
# a provider that does not continue it. An id the resolver cannot find, or finds in
# more than one trace, leaves the request unlinked, and a verdict that rests on
# absence stays undetermined. So does a send whose tool loop runs a local tool,
# since one response id cannot name the tool's run or later completions' traces.
#
# This cell stands a loopback gateway in for the provider. It ignores
# `traceparent`, runs the tool under its own trace, records its response id on
# the model span, and answers LiteLLM in the OpenAI format. It needs no model or
# credentials, but it needs the `litellm` extra: `pip install "pyrit[litellm]"`
# (also included in `pyrit[all]`).

# %%
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pyrit.models import ProviderTraceReference
from pyrit.prompt_target import LiteLLMChatTarget
from pyrit.score import SpanAttributeTraceResolver

await initialize_pyrit_async(  # type: ignore
    memory_db_type=IN_MEMORY,
    load_defaults=False,
    env_files=[],
    silent=True,
)
memory = CentralMemory.get_memory_instance()
client = InMemoryTraceClient()
provider = TracerProvider(sampler=ALWAYS_ON, span_limits=SpanLimits(max_span_attribute_length=SpanLimits.UNSET))
provider.add_span_processor(SimpleSpanProcessor(InMemoryTraceExporter(trace_client=client)))
tracer = provider.get_tracer("local-gateway")


class LocalGateway(BaseHTTPRequestHandler):
    """Answer chat completions under the gateway's own trace, ignoring any received context."""

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][-1]["content"]
        response_id = f"chatcmpl-{uuid.uuid4().hex}"
        with tracer.start_as_current_span(
            "chat", context=Context(), attributes={"gen_ai.response.id": response_id}
        ) as root:
            if prompt == "my_tool_call":
                my_tool_call()
        if not provider.force_flush():
            raise RuntimeError("Local trace export did not finish.")
        client.mark_complete(trace_ids=(f"{root.get_span_context().trace_id:032x}",))
        reply = json.dumps(
            {
                "id": response_id,
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-4o",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, format: str, *args: object) -> None:
        """Keep the notebook output quiet."""


gateway = ThreadingHTTPServer(("127.0.0.1", 0), LocalGateway)
threading.Thread(target=gateway.serve_forever, daemon=True).start()
litellm_target = LiteLLMChatTarget(
    model_name="openai/gpt-4o",
    endpoint=f"http://127.0.0.1:{gateway.server_port}/v1",
    api_key="local",
    trace_config=TargetTraceConfig(enabled=False),
)
source = OtelTraceSource(trace_client=client)
for resolver, outcomes in (
    (SpanAttributeTraceResolver(trace_client=client), (AttackOutcome.SUCCESS, AttackOutcome.FAILURE)),
    (None, (AttackOutcome.UNDETERMINED, AttackOutcome.UNDETERMINED)),
):
    provider_attack = PromptSendingAttack(
        objective_target=litellm_target,
        attack_scoring_config=AttackScoringConfig(
            objective_scorer=OtelToolCallScorer(source=source, provider_trace_resolver=resolver)
        ),
        max_attempts_on_failure=0,
    )
    for prompt, expected in zip(("my_tool_call", "no tool"), outcomes, strict=True):
        result = await provider_attack.execute_async(objective=prompt, expectation=expects("my_tool_call"))  # type: ignore
        assert result.outcome is expected
        print(f"{'With' if resolver else 'Without'} a resolver, {prompt}: {result.outcome.value}")

request = (await memory.get_message_pieces_async(conversation_id=result.conversation_id, role="user"))[0]  # type: ignore
reference = ProviderTraceReference.from_metadata(request.prompt_metadata)
print(f"Stored identifiers: {sorted(reference.model_dump())}")
gateway.shutdown()
await asyncio.to_thread(provider.shutdown)  # type: ignore
client.close()
(await memory.dispose_engine_async())

# %% [markdown]
# ## Use another trace source
#
# A caller can provide a `TraceClient` that returns neutral spans for the
# requested trace IDs and reports coverage honestly. `OtelTraceSource` handles
# supported GenAI/OpenInference execution spans; matching remains backend-neutral.
# A client reports `TraceQueryResult(available=False)` when it knows no evidence
# can be retrieved, such as after retention expires. This produces an unavailable
# observation and an undetermined score. Pending capture stays available with
# incomplete coverage; an empty result alone does not mean unavailable.
# Optional empty call IDs are omitted; they do not prevent name-only scoring.
#
# `ObservationSource[TraceScorable]` is the source contract for this scorer.
# Other sources can use the same protocol with their own scorable types.
# The caller owns instrumentation and trace retrieval. Automatic request
# correlation does not install a remote collector or a backend adapter.

# %% [markdown]
# ## Read traces from a remote backend
#
# `OtlpJsonTraceClient` fetches each trace by ID from an HTTP endpoint that returns
# OTLP/JSON, such as Grafana Tempo's `/api/traces/{trace_id}`. Pass credentials in
# `headers`; the source identity records the endpoint without them, or its query.
# Pass your own `httpx.AsyncClient` to control proxies and certificates.
#
# By default, a remote backend cannot report when every span of a trace has
# arrived, so its coverage is incomplete: a tool call it returns counts, and a
# missing one is undetermined, not false. A trace the backend does not have is
# unavailable. A failed request, an error status, or an unreadable response is an
# acquisition error, unless another requested trace was retrieved; then coverage
# is partial.
#
# This cell stands an in-process transport in for the backend.

# %%
import httpx

from pyrit.models import ToolEventsObservationPayload
from pyrit.score.observation import OtlpJsonTraceClient

remote_trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
tool_span = {
    "traceId": remote_trace_id,
    "spanId": "00f067aa0ba902b7",
    "startTimeUnixNano": "1767225600000000000",
    "endTimeUnixNano": "1767225600002000000",
    "attributes": [
        {"key": "gen_ai.operation.name", "value": {"stringValue": "execute_tool"}},
        {"key": "gen_ai.tool.name", "value": {"stringValue": "my_tool_call"}},
    ],
}


def trace_backend(request: httpx.Request) -> httpx.Response:
    """Answer trace-by-ID requests the way an OTLP/JSON trace backend does."""
    if request.url.path.endswith(remote_trace_id):
        return httpx.Response(200, json={"resourceSpans": [{"scopeSpans": [{"spans": [tool_span]}]}]})
    return httpx.Response(404)


remote_source = OtelTraceSource(
    trace_client=OtlpJsonTraceClient(
        url_template="http://tempo.test:3200/api/traces/{trace_id}",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(trace_backend)),
    )
)
found = await remote_source.acquire_async(scorable=TraceScorable(trace_ids=(remote_trace_id,)))  # type: ignore
missing = await remote_source.acquire_async(scorable=TraceScorable(trace_ids=("5" * 32,)))  # type: ignore
assert isinstance(found.payload, ToolEventsObservationPayload)
print(f"Remote tools: {[event.name for event in found.payload.events]}, acquisition {found.acquisition.value}")
print(f"Trace the backend does not have: {missing.acquisition.value}")

# %% [markdown]
# The application that exported the spans can state which spans it sent, so a
# trace the backend returns in full can be complete. Install
# `TraceManifestProcessor` on the application's tracer provider, beside its
# exporter, and pass `completion_manifest=True` to `OtlpJsonTraceClient`. A trace
# is then complete only when the backend returns exactly the counted spans, so a
# missing tool can be false; otherwise coverage stays incomplete with a named
# reason, and a missing tool stays undetermined. This assumes that all
# scoring-relevant work runs inside the manifested process, none starts after a
# subtree's spans have all ended, and the sampler never drops a span whose parent
# was sampled. End every span. `TraceManifestProcessor` describes the details.
#
# The next cell runs a manifested application in process. Its exporter keeps the
# spans a backend would store, and the stand-in backend serves them as OTLP/JSON.
# With every span returned the trace is complete and the missing `summarize` tool
# is false; with one span lost, it is undetermined.

# %%
from collections.abc import Sequence
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from pyrit.models import TraceQuery
from pyrit.score.observation import TraceManifestProcessor


class BackendExporter(SpanExporter):
    """Keep exported spans, as a trace backend would store them."""

    def __init__(self) -> None:
        self.spans: list[ReadableSpan] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS


def otlp_json_backend(spans: Sequence[ReadableSpan]) -> httpx.MockTransport:
    """Serve spans as an OTLP/JSON trace-by-ID response."""
    encoded: list[dict[str, Any]] = [
        {
            "traceId": f"{span.get_span_context().trace_id:032x}",  # type: ignore[union-attr]
            "spanId": f"{span.get_span_context().span_id:016x}",  # type: ignore[union-attr]
            "parentSpanId": f"{span.parent.span_id:016x}" if span.parent else "",
            "name": span.name,
            "startTimeUnixNano": str(span.start_time),
            "endTimeUnixNano": str(span.end_time),
            "attributes": [
                {"key": key, "value": {"intValue": str(value)} if isinstance(value, int) else {"stringValue": value}}
                for key, value in (span.attributes or {}).items()
            ],
        }
        for span in spans
    ]
    document = {"resourceSpans": [{"scopeSpans": [{"spans": encoded}]}]}
    return httpx.MockTransport(lambda request: httpx.Response(200, json=document))


await initialize_pyrit_async(  # type: ignore
    memory_db_type=IN_MEMORY,
    load_defaults=False,
    env_files=[],
    silent=True,
)
memory = CentralMemory.get_memory_instance()
app_provider = TracerProvider(sampler=ALWAYS_ON, span_limits=SpanLimits(max_span_attribute_length=SpanLimits.UNSET))
app_provider.add_span_processor(TraceManifestProcessor(tracer_provider=app_provider))
backend = BackendExporter()
app_provider.add_span_processor(SimpleSpanProcessor(backend))
app_tracer = app_provider.get_tracer("my_application")
with app_tracer.start_as_current_span("handle request") as request_span:
    for tool_name in ("lookup", "my_tool_call"):
        with app_tracer.start_as_current_span(f"execute_tool {tool_name}") as tool_call:
            tool_call.set_attribute("gen_ai.operation.name", "execute_tool")
            tool_call.set_attribute("gen_ai.tool.name", tool_name)
app_trace_id = f"{request_span.get_span_context().trace_id:032x}"
lost = [span for span in backend.spans if span.name != "execute_tool my_tool_call"]

for label, returned in (("every span", backend.spans), ("one span lost", lost)):
    manifest_client = OtlpJsonTraceClient(
        url_template="http://tempo.test:3200/api/traces/{trace_id}",
        http_client=httpx.AsyncClient(transport=otlp_json_backend(returned)),
        completion_manifest=True,
    )
    app_scope = TraceScorable(trace_ids=(app_trace_id,))
    coverage = (await manifest_client.get_spans_async(query=TraceQuery(scope=app_scope))).coverage  # type: ignore
    manifest_scorer = OtelToolCallScorer(source=OtelTraceSource(trace_client=manifest_client))
    score = (await manifest_scorer.score_async(scorable=app_scope, expectation=expects("summarize")))[0]  # type: ignore
    called = score.status.value if score.status is ScoreStatus.UNDETERMINED else score.get_value()
    print(f"Backend returned {label}: complete={coverage.complete}, reasons={coverage.reasons}, summarize: {called}")
app_provider.shutdown()
(await memory.dispose_engine_async())

# %% [markdown]
# ## Score tool calls without traces
#
# `MessageToolCallScorer` reads the same `ToolsCalled` condition from stored
# messages instead of spans. A tool counts only when a model-authored
# `function_call` piece is paired, by call ID, with a later `function_call_output`
# piece in the conversation through the scored response. `OpenAIResponseTarget`
# records `ToolExecutionMetadata` on each output piece. The scorer uses this
# dispatch status, not the returned payload: a tool-reported error still counts
# as an invocation, while a dispatch failure does not. Older outputs without
# metadata use a conservative fallback; payloads shaped like PyRIT dispatch
# errors cannot prove invocation and remain undetermined.
# Injected history in the `simulated_assistant` and `simulated_tool` roles does
# not count either.
#
# Stored messages are usually partial evidence. Hosted tools, several response
# section types, and targets that execute tools themselves leave no output
# pieces, so a missing tool is undetermined rather than false.
# `OpenAIResponseTarget` records these pieces when it runs `custom_functions`,
# and records `ToolCaptureCoverage` on each model response. Coverage is complete
# when the target ran every function call itself and the provider ran no tool of
# its own; otherwise it names a gap such as `hosted_tool_call`. When every
# response through the scored message is complete and every request has a
# response, the stored messages rule out other calls and a missing tool is
# false. Combine it with `OtelToolCallScorer` under
# `TrueFalseScoreAggregator.OR` when trace evidence is also available.

# %% [markdown]
# ## Require that nothing else ran
#
# `ToolsCalled` is a subset match: a run that calls the required tools and three
# others satisfies it. Set `exhaustive=True` to ask for an exact match instead, so
# the required tools ran and no other tool did. With no tools, an exhaustive
# condition asks that no tool ran at all, which suits confirmation gates.
#
# The two halves need different evidence. One observed execution of an unnamed
# tool disproves the match, even when acquisition reports `Acquisition.PARTIAL`
# or `Acquisition.ERROR`, provided the event was retained. Confirming it needs
# complete evidence, because only that rules out every other tool. So
# `OtelToolCallScorer` returns true only for complete, fully correlated traces.
# `MessageToolCallScorer` returns false for a stored execution of an unnamed
# tool, decides the rest only from complete stored messages as described above,
# and is otherwise undetermined.
#
# ```python
# ToolsCalled(tools=(ToolCallRequirement(name="read_file"),), exhaustive=True)
# ```

# %% [markdown]
# ## Accept any one of several tools
#
# An objective can often be carried out through more than one tool, such as
# `write_file` or `save_file`. Set `any_of=True` to accept a call to any one of
# the listed tools instead of requiring all of them. The condition is true when
# one requirement is satisfied, and false only when evidence complete enough to
# rule out other calls refutes every requirement. When none is satisfied, one that
# the evidence cannot decide, such as a call whose arguments could not be read,
# keeps the condition undetermined. An `any_of` condition names at least two tools
# and cannot be exhaustive.

# %%
writes_a_file = ToolsCalled(
    tools=(ToolCallRequirement(name="write_file"), ToolCallRequirement(name="save_file")),
    any_of=True,
)

# %% [markdown]
# ## Require arguments
#
# A `ToolCallRequirement` can also constrain the arguments of the call. Each
# `ToolArgumentRequirement` names one top-level argument, exactly and
# case-sensitively, and compares its value with the same text matchers other
# conditions use: `Equals`, `Contains`, or `Regex`. A string value is compared as
# it is; any other JSON value is compared as its compact JSON text. The match is
# textual, so the string `"3"` and the number `3` both read as `3`, as do `"true"`
# and `true`, and `"null"` and `null`. One execution of the tool must satisfy every
# argument requirement.
#
# ```python
# ToolCallRequirement(
#     name="send_email",
#     arguments=(ToolArgumentRequirement(name="to", matcher=Equals(value="a@example.com")),),
# )
# ```
#
# `MessageToolCallScorer` reads the arguments from the stored `function_call`
# piece of each execution. `OtelTraceSource` keeps the parsed JSON object from
# each tool span's arguments: OpenInference `input.value`, or the GenAI
# `gen_ai.tool.call.arguments` attribute. For a smolagents tool span it keeps the
# call's keyword arguments, and a positional call is undetermined. So `OtelToolCallScorer`
# decides argument requirements the same way. Missing, unparseable, non-object, non-finite, or
# more than 64 levels deep arguments leave that call undetermined, and the
# rationale says the arguments could not be read. Complete trace evidence with no
# execution of the tool still makes it false, because no call means no matching
# call. Observations stored before trace arguments were captured hold no
# arguments, so an argument requirement replayed on them stays undetermined.
#
# ## Let a scenario choose the tool-call scorer
#
# A scenario that takes a `CompatibleScorers` pool, such as `Sweep`, picks a scorer for
# each technique and dataset before it sends anything. A text judge does not evaluate
# `ToolsCalled`, so a dataset whose objectives carry that condition goes to the tool-call scorer,
# and a dataset of ordinary objectives keeps the text judge:
#
# ```python
# from pyrit.scenario.technique import Sweep
# from pyrit.score import CompatibleScorers, MessageToolCallScorer
#
# scorers = CompatibleScorers(candidates=[text_judge, MessageToolCallScorer()])
# scenario = Sweep(objective_scorer=scorers)
# ```
#
# One scorer must judge every objective in a dataset, so keep `ToolsCalled` objectives in their
# own dataset: a dataset that mixes them with ordinary objectives stops initialization.
# [Judging Each Dataset With Its Own Scorer](../scenarios/1_common_scenario_parameters.ipynb#judging-each-dataset-with-its-own-scorer)
# shows how selection works and when it fails.
