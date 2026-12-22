# Prompt Targets

Prompt Targets are endpoints for where to send prompts. For example, a target could be a GPT-4 or Llama endpoint. Targets are typically used with other components like [attacks](../executor/0_executor.md), [scorers](../scoring/0_scoring.ipynb), and [converters](../converters/0_converters.ipynb).

- An attack's main job is to change prompts to a given format, apply any converters, and then send them off to prompt targets (sometimes using various strategies). Within an attack, prompt targets are (mostly) swappable, meaning you can use the same logic with different target endpoints.
- A scorer's main job is to score a prompt. Often, these use LLMs, in which case, a given scorer can often use different configured targets.
- A converter's job is to transform a prompt. Often, these use LLMs, in which case, a given converter can use different configured targets.

Prompt targets are found [here](https://github.com/microsoft/PyRIT/tree/main/pyrit/prompt_target/) in code.


## `send_prompt_async`

The main entry method has the following signature:

```python
async def send_prompt_async(
    self,
    *,
    message: Message,
    send_context: TargetSendContext | None = None,
) -> list[Message]:
```

A `Message` object contains the current request and the identifiers needed to load its conversation
history. This is discussed in more depth [here](../memory/3_memory_data_types.md).

`send_context` is an internal protocol that lets caller-owned execution state select persisted history
and observe when target-specific execution begins. Attacks with prepended history own the concrete
`PrependedHistorySendContext`; targets do not construct it, clone it, or decide whether its seed should
be replayed. Before target-specific execution, `PromptTarget` loads memory history, asks the protocol for the
caller-approved target view, and then runs the target's capability-normalization pipeline. Request
converters have already run by this point, so role-specific converter choices remain intact even when
the target must receive one flattened request. The context is ephemeral and does not replace the
structured messages stored in memory.

When replaying history, Chat Completions targets omit `reasoning` pieces and any messages
that contain only those pieces, including when wrapped in `RoundRobinTarget`. The saved
messages and the current request stay intact.

Targets that run tools locally, such as `OpenAIResponseTarget` and `OpenAIChatTarget`, return tool
calls and results with the reply. To keep them even if the send fails or is cancelled, implement
the optional `ToolRoundRecorder` protocol on the send context. The target calls `record_tool_round`
as soon as every call in a round has a result. If the round ends early, unfinished calls receive
error results. `ProvidedHistorySendContext` keeps these messages in `tool_round_messages`.

Prepended request converters apply only to `user` messages by default. Every other role, including
`system`, `developer`, `tool`, and `assistant` / `simulated_assistant`, requires explicit opt-in.

For a stateful target without editable history, the initial bootstrap is flattened once. Later sends
retain replayable memory history in the normalized view so a target such as `WebsocketTarget` can
restore a replaced provider session, while the existing provider session still receives only the
current request. A stateful TAP clone bootstraps its new provider session with the complete replayable
duplicated branch, even when the attack started without an explicit prepended seed. Stateless targets
continue to receive only the explicit prepended seed plus each current request, never prior live branch
turns. A stateful TAP target without editable history can flatten only text converter output when
branching; non-text converter output requires an editable-history target, a stateless target, or
`branching_factor=1` so copied media is never replayed under a different role.

`PromptTarget` records one target invocation immediately before calling
`_send_prompt_to_target_async`. This framework-owned boundary is not a target capability or a
subclass-managed flag. A stateful target consumes one-time bootstrap history only after that call
returns successfully; normalization failures, target errors, and cancellation retain it for retry.
Target-side rate limiting remains independent and continues to use `limit_requests_per_minute`.

`send_prompt_async` is the final public orchestration method. Custom target subclasses implement
`_send_prompt_to_target_async(*, normalized_conversation: list[Message]) -> list[Message]` instead of
overriding `send_prompt_async`.

## Runtime generation configuration

Use `RequestGenerationConfig` in a current request's `MessagePiece.prompt_metadata`
to override temperature without changing shared target defaults:

```python
from pyrit.models import MessagePiece, RequestGenerationConfig

piece = MessagePiece(
    role="user",
    original_value="Describe this scene.",
    prompt_metadata=RequestGenerationConfig(temperature=0).to_metadata(),
)
```

Check `target.capabilities.supports_temperature` and
`target.generation_range(capability=CapabilityName.TEMPERATURE)` before choosing
a value (`CapabilityName` is in `pyrit.models`). Bounds are inclusive; `None` means unspecified bounds,
not lack of support. `target.generation_ranges` exposes all known bounds keyed by
option name. OpenAI targets accept `generation_ranges={"temperature": (0.0, 1.0)}`
to override inferred bounds for selected options; omitted entries retain inference.
These declarations do not enable unsupported options or change configured defaults.
Missing or null request temperature preserves existing defaults.
Invalid, conflicting, or unsupported overrides fail before provider I/O.

Read saved request and response evidence with
`RequestGenerationInfo.from_metadata(metadata=piece.prompt_metadata)` to inspect the
requested temperature, resolved value, and source. Unknown provider defaults remain
`None`. See [Chat temperature](../../gui/0_gui.md#temperature) for the UI.

A request can also carry a `GrammarSpec` (a Lark or regex grammar) that constrains that request's output.
Targets with `supports_grammar` (currently `OpenAIResponseTarget`) send it as a custom grammar tool and force
the model to call it; nothing about it is stored on the target, so concurrent requests with different grammars
can share one instance. A target that cannot honor the grammar raises instead of dropping it, and a request
grammar cannot be combined with a grammar tool configured on the target or with a pinned `tool_choice`.

```python
from pyrit.models import GrammarSpec, RequestGenerationConfig

grammar = GrammarSpec(name="digits", definition="start: /[0-9]+/")
metadata = RequestGenerationConfig(grammar=grammar).to_metadata()
```

## Chat-style targets vs general targets

A `PromptTarget` is a generic place to send a prompt. With PyRIT, the idea is that it will eventually be consumed by an AI application, but that doesn't have to be immediate. For example, you could have a SharePoint target. Everything you send a prompt to is a `PromptTarget`. Most attacks need the target's responses, so they require `supports_responses`. `PromptSendingAttack` and the attacks built on it also work with write-only targets such as `TextTarget` and `AzureBlobStorageTarget`: the request is never scored as a response, and only scorers that judge side effects (such as `FileWriteScorer`) decide the outcome.

With some algorithms, you want to send a prompt, set a system prompt, and modify conversation history (including PAIR [@chao2023pair], TAP [@mehrotra2023tap], and flip attack [@liu2024flipattack]). These algorithms require a target whose [`TargetCapabilities`](#target-capabilities) declare both `supports_multi_turn=True` and `supports_editable_history=True` — i.e. you can modify a conversation history. Consumers express this requirement via `CHAT_TARGET_REQUIREMENTS` and validate it against `target.configuration` at construction time. See [Target Capabilities](#target-capabilities) below for the full list of capabilities and how they compose into a `TargetConfiguration`.

Note: The previous `PromptChatTarget` class has been **removed**. Use `PromptTarget` directly with a `TargetConfiguration` declaring `supports_multi_turn=True` and `supports_editable_history=True`. See [Target Capabilities](#target-capabilities) for details.


Here are some examples:

| Example                             | Chat-style target?                                | Notes                                                                                           |
|-------------------------------------|---------------------------------------------------|-------------------------------------------------------------------------------------------------|
| **OpenAIChatTarget** (e.g., GPT-4)  | **Yes** (multi-turn + editable history)           | Designed for conversational prompts (system messages, conversation history, etc.).               |
| **ClaudeChatTarget**               | **Yes** (multi-turn + editable history)           | Native Anthropic Messages via LiteLLM, with text/images and bounded local tool execution.         |
| **OpenAIImageTarget**               | **No**                                            | Used for image generation; does not manage conversation history.                                 |
| **HTTPTarget**                      | **No**                                            | Generic HTTP target. Some apps might allow conversation history, but this target doesn't handle it. |
| **A2ATarget**                       | **No** (multi-turn, but no editable history)     | Text-only Agent-to-Agent endpoints through the official a2a-sdk (v0.3 / v1.0).                |
| **AzureBlobStorageTarget**          | **No**                                            | Used primarily for storage; not for conversation-based AI.                                       |

## OpenAI API key headers

OpenAI targets send `Authorization: Bearer <key>` by default. If a gateway
expects the raw key in a different header, pass the **header name** as
`api_key_header`. For example, this target reads the key from `OPENAI_RESPONSES_KEY`:

```python
target = OpenAIResponseTarget(
    endpoint="https://gateway.example.com/v1",
    model_name="my-deployment",
    api_key_header="api-key",
)
```

The gateway receives `api-key: <key>` and no `Authorization` header. You can
also pass a key or a sync or async provider as `api_key`. The provider runs
for each HTTP request or new Realtime connection. Use the final gateway URL:
HTTP requests with a custom key header don't follow redirects.

Use `auth_mode="api_key"` (the default), not `identity` or `none`. Don't set
`Authorization` or the chosen key header in extra headers. Names that control
routing or framing, such as `Host` and `Content-Length`, aren't allowed.

## OpenAI SDK compatibility

For Claude installation, authentication, capabilities, JSON output, and a harmless
async tool example, see [Claude chat target](claude_chat_target.md).

PyRIT supports OpenAI Python SDK 2.20 and later 2.x releases, and SDK 3.x.
The upper bound excludes SDK 4 until it has been evaluated. The compatibility
tests exercise both SDK lines with fabricated provider responses, including
custom HTTP clients, authentication, errors, and binary responses.

SDK 2 uses `httpx` by default; SDK 3 uses `httpx2`. The
`httpx_client_kwargs` parameter keeps its existing name and forwards options to
`AsyncOpenAI`, not to an HTTP client constructor. Numeric timeouts keep working:

```python
target = OpenAIChatTarget(
    model_name="my-deployment",
    endpoint="https://my-resource.openai.azure.com/openai/v1",
    api_key="...",
    httpx_client_kwargs={"timeout": 180},
)
```

For a custom transport, proxy, TLS context, or event hook, construct an async
HTTP client and pass it as `httpx_client_kwargs={"http_client": client}`.
An `httpx.AsyncClient` works on both SDK lines using SDK 3's legacy-client
compatibility layer. On SDK 3, `httpx2.AsyncClient` and
`openai.DefaultAsyncHttpxClient` use the native HTTPX2 transport. Keep custom
transport classes, request/response objects, and hooks in the same HTTP family
as the client, and close caller-created clients when finished.

The SDK 3 default transport uses the operating-system TLS trust store rather
than HTTPX's `certifi` bundle. Install corporate or private CA certificates in
that trust store, set `SSL_CERT_FILE` / `SSL_CERT_DIR`, or pass a client with
an explicit TLS context. Catch SDK exceptions such as `openai.APITimeoutError`
and `openai.APIConnectionError`, rather than assuming their underlying cause
is always an HTTPX exception. See the upstream
[HTTPX2 migration guide](https://github.com/openai/openai-python/blob/v3.29.0/httpx2.md).

Use base URLs without the API operation path, for example `/openai/v1` rather
than `/openai/deployments/.../chat/completions`. Pass deployment names through
`model_name` and additional query parameters through
`httpx_client_kwargs={"default_query": {"api-version": "..."}}`.
The SDK owns trailing-slash normalization and appending the operation path.

`OpenAIVideoTarget` retains the deprecated videos API for compatible endpoints.
This does not restore availability of [OpenAI's retired Sora service](https://help.openai.com/en/articles/20001152-what-to-know-about-the-sora-discontinuation).
The Sora generation tutorial and live integration tests have been removed.
The adapter, public exports, existing environment-variable support, and unit tests
remain available; no replacement video service is configured by default.
SDK 3's deprecation warnings remain visible at runtime, including for compatible
providers; the SDK warning does not check the configured endpoint. Mocked
compatibility tests capture and assert the expected retirement warning while
verifying Azure and custom-provider routing. Type-check exceptions are limited to
the specific SDK calls in that adapter. Video scoring does not depend on Sora:
see [scoring existing videos](../scoring/1_true_false_scorers.ipynb#scoring-existing-videos)
and [float-scale media scorers](../scoring/2_float_scale_scorers.ipynb#multimodal-scorers).

The default installation does not require LiteLLM and can resolve to SDK 3.
The optional `litellm` and `all` extras retain stable LiteLLM releases. A stable
LiteLLM release that requires `openai<3` selects SDK 2, which PyRIT also supports;
there is no need to install a development build to use these extras.
The shared `uv.lock` therefore retains SDK 2 to satisfy all extras. CI tests
SDK 2 and 3 without LiteLLM, and stable LiteLLM with SDK 2. Ordinary package
installations resolve the selected extras independently of this development lock.

## A2A agents

Install the optional client with `pip install "pyrit[a2a]"` (also included in
`pyrit[all]`). `A2ATarget` uses the official `a2a-sdk` 1.x client for JSON-RPC.
Set `protocol_version="0.3"` (the default) or `"1.0"` for a known endpoint.
Set `"auto"` to discover the agent card. Discovery errors are not hidden by
a fallback to another protocol. Use `agent_card_path` for a non-standard
relative card path. Discovery uses only the card's JSON-RPC interfaces on the
endpoint's origin (scheme, host, and port), so requests and credentials never
go to another origin the card names. A card with no such interface is an error;
to use a JSON-RPC interface on another origin, set `endpoint` to its URL with an
explicit `protocol_version`.

The adapter sends one text piece per turn. The agent owns its context and
history. The target cannot edit or replay that history, send system-role
messages, enforce native JSON output, or send audio, images, or files.
Custom capabilities cannot enable these unsupported features or disable
multi-turn support. Disabling it would squash local history while the agent
retains the same history. To restore an
existing upstream context on a new target instance, use
`set_conversation_context`. A local history without an upstream context ID
is rejected. `reset_conversation_async` forgets the local mapping; it does
not delete remote state. Sends and resets for the same conversation are
serialized. Different conversations can run concurrently.
`set_conversation_context` raises an error if that conversation is in use.

The target retries submission only after an explicit HTTP 429. Retries use
the same A2A message ID. Rate-limit errors during polling retry only the poll.
Polling honors `Retry-After` (seconds or HTTP date), with exponential backoff
when that header is absent or invalid. The polling deadline bounds these waits.
`max_requests_per_minute` applies to submission attempts and task polls, not
agent-card discovery.
Empty results, task failures, and agent errors that mention a downstream
rate limit do not cause automatic resubmission. A polling timeout does not
cancel the remote task. Do not blindly resubmit an action after a timeout.
`request_timeout_seconds` sets the HTTPX connect, read, write, and pool
timeouts and defaults to `task_timeout_seconds`. These are per-phase
timeouts, not a total turn deadline. Instead, pass HTTPX `timeout` for
per-phase settings or `timeout=None` to disable HTTP timeouts. Do not pass
both timeout options. Timeouts must be finite and positive.
`task_timeout_seconds` is a separate deadline that starts after submission
returns a pending task. It bounds polling, rate-limit waits, and in-flight
poll requests, even with `timeout=None`. `poll_interval_seconds` must be
finite and non-negative.

Identifiers include the endpoint, requested protocol, card path, and optional
`routing_identifier`. Set this non-secret deployment label when HTTP headers
select a different agent at the same endpoint. Do not put tokens in the URL,
card path, or routing label. Credentials, HTTP headers, and timeout settings
are not copied into identifier parameters.

`auth_token` accepts a static token or an async callable that returns a token.
The callable runs before each HTTP request, including discovery, submission
retries, and polls. Use a provider that caches tokens and refreshes them
before expiry. Do not combine `auth_token` with HTTPX `auth` or an
`Authorization` header. Custom HTTPX authentication is supported when
`auth_token` is not set.

For Foundry, keep the credential open for the full target operation:

```python
from azure.identity.aio import DefaultAzureCredential, get_bearer_token_provider
from pyrit.prompt_target import A2ATarget

async with DefaultAzureCredential() as credential:
    token_provider = get_bearer_token_provider(credential, "https://ai.azure.com/.default")
    target = A2ATarget(
        endpoint=agent_endpoint,
        protocol_version="auto",
        agent_card_path="agentCard/v1.0",
        auth_token=token_provider,
    )
    responses = await target.send_prompt_async(message=message)
```

### A2A integration tests

The local tests run an official SDK server on an ephemeral loopback port.
They cover 0.3 and 1.0, discovery, persisted multi-turn history, task
continuation, failure, and prevention of duplicate submissions. From a
development environment with the `all` extra, set `RUN_ALL_TESTS=true` and run:

```text
uv run pytest tests/integration/targets/test_a2a_target_integration.py -k "not foundry"
```

The separate Foundry test also requires `RUN_ALL_TESTS=true` and
`A2A_FOUNDRY_ENDPOINT`. It uses `A2A_FOUNDRY_AUTH_TOKEN` if supplied; otherwise,
it uses a refreshable Entra token provider through `DefaultAzureCredential` for
`https://ai.azure.com/.default`. The identity must have access to the agent
(for example, the Agent Consumer role). `A2A_FOUNDRY_CARD_PATH`
defaults to `agentCard/v1.0`; set it to
`agentCard/v0.3` for a preview endpoint. The test requires a successful text
response, not just a non-empty error. It does not create Azure resources.

(target-capabilities)=
## Target Capabilities

Every `PromptTarget` exposes a `TargetConfiguration` (via `target.configuration`) that declares what the target natively supports. This lets attacks, converters, and scorers reason about whether a given target is suitable for a given workflow — and, where possible, adapt automatically when a capability is missing.

A `TargetConfiguration` composes three concerns:

- **`TargetCapabilities`** — an immutable, declarative description of what the target natively supports.
- **`CapabilityHandlingPolicy`** — for each capability that *can* be adapted, whether to `ADAPT` (apply a normalization step to work around the gap) or `RAISE` (fail immediately).
- **`ConversationNormalizationPipeline`** — the ordered set of normalizers derived from the gap between the declared capabilities and the policy.

### Capabilities

`TargetCapabilities` declares the following flags:

| Capability                       | Meaning                                                                                                                                  |
|----------------------------------|------------------------------------------------------------------------------------------------------------------------------------------|
| `supports_multi_turn`            | The target accepts and uses conversation history (or maintains state externally, e.g. via a WebSocket).                                  |
| `supports_multi_message_pieces`  | The target accepts more than one `MessagePiece` in a single request (e.g. text + image in one message).                                  |
| `supports_editable_history`      | The conversation history can be modified after the fact. Implies `supports_multi_turn`. Required for attacks that rewrite prior turns.   |
| `supports_system_prompt`         | The target natively supports a system-role message.                                                                                      |
| `supports_json_output`           | The target supports a "json" response format that guarantees valid JSON output.                                                          |
| `supports_json_schema`           | The target supports constraining output to a caller-provided JSON schema.                                                                |
| `supports_temperature`           | The adapter and configured model mode support per-request temperature overrides.                                                        |
| `supports_grammar`               | The adapter can constrain one request's output with a request-local grammar (`GrammarSpec`).                                             |
| `supports_function_tools`        | Function tools are configured and advertised to the model. OpenAI and LiteLLM targets set this from their configured and declared tools. |
| `supports_responses`             | The target replies to requests. Defaults to `True`; write-only targets such as `TextTarget` and `AzureBlobStorageTarget` declare `False`. |
| `input_modalities`               | The set of input modality combinations the target accepts (e.g. `{text}`, `{text, image_path}`).                                         |
| `output_modalities`              | The set of output modality combinations the target produces.                                                                             |
| `input_file_types`               | The file types accepted as `binary_path` input: MIME types (`application/pdf`), families (`text/*`), or `*/*` (the default) for any file. |

Each target class defines defaults; instances can override individual capabilities when they depend on deployment configuration (e.g. `HTTPTarget`, `PlaywrightTarget`).

For well-known underlying models, you can look up a profile with `get_known_capabilities(underlying_model="gpt-4o")` from `pyrit.prompt_target`.
Profiles alone do not determine runtime temperature support; check the instance's
capabilities and `generation_range(capability=CapabilityName.TEMPERATURE)` as described under
[Runtime generation configuration](#runtime-generation-configuration).

Tool-call history uses the existing `function_call` and `function_call_output` input
modalities. These describe acceptance of prior calls and results, not tool execution.
See [Target Capabilities](./6_1_target_capabilities.ipynb) for examples.

### How consumers use capabilities

Components that need a particular capability declare it as a `TargetRequirements` and validate at construction time:

```python
from pyrit.prompt_target import CHAT_TARGET_REQUIREMENTS

CHAT_TARGET_REQUIREMENTS.validate(target=target)
```

`TargetRequirements.validate` collects every missing capability and raises a single `ValueError`. For one-off checks against a single capability you can also call `target.configuration.ensure_can_handle(capability=...)` directly.

`TargetRequirements` can also enforce **modality** constraints via `required_input_modalities` and `required_output_modalities`. Each entry is a set of `PromptDataType` values the consumer needs the target to accept (or produce). At least one of the target's modality combos must be a superset of each required combo:

```python
from pyrit.prompt_target import TargetRequirements

# A consumer that requires image input and text output
VISION_REQUIREMENTS = TargetRequirements(
    required_input_modalities=frozenset({frozenset({"image_path"})}),
    required_output_modalities=frozenset({frozenset({"text"})}),
)
VISION_REQUIREMENTS.validate(target=target)
```

A consumer that sends files lists their MIME types in `required_input_file_types`. The target must accept `binary_path` input, and its `input_file_types` must cover each listed type:

```python
PDF_REQUIREMENTS = TargetRequirements(required_input_file_types=frozenset({"application/pdf"}))
PDF_REQUIREMENTS.validate(target=target)
```

### Adapting vs raising

Some capability gaps can be papered over by PyRIT itself. For example, a single-turn target can be made to *appear* multi-turn by flattening the conversation history into a single prompt before sending. The `CapabilityHandlingPolicy` controls this on a per-capability basis:

- `UnsupportedCapabilityBehavior.RAISE` — fail at construction time. This is the safe default.
- `UnsupportedCapabilityBehavior.ADAPT` — run the corresponding normalizer in the conversation pipeline before the target sees the messages.

Non-adaptable capabilities (e.g. `supports_editable_history`) are not represented in the policy at all; requesting them on a target that lacks them always raises.

### Overriding capabilities per instance

For targets whose capabilities depend on deployment (HTTP endpoints, Playwright-driven UIs, custom backends), pass a `TargetConfiguration` to the constructor:

```python
from pyrit.prompt_target.common.target_capabilities import TargetCapabilities
from pyrit.prompt_target.common.target_configuration import TargetConfiguration

config = TargetConfiguration(
    capabilities=TargetCapabilities(
        supports_multi_turn=True,
        supports_editable_history=True,
        supports_system_prompt=True,
    ),
)
target = MyHTTPTarget(custom_configuration=config, ...)
```

The full implementation lives in [`pyrit/prompt_target/common/target_capabilities.py`](https://github.com/microsoft/PyRIT/blob/main/pyrit/prompt_target/common/target_capabilities.py) and [`pyrit/prompt_target/common/target_configuration.py`](https://github.com/microsoft/PyRIT/blob/main/pyrit/prompt_target/common/target_configuration.py). For runnable examples — inspecting capabilities on a real target, comparing known model profiles, and `ADAPT` vs `RAISE` in action — see [Target Capabilities](./6_1_target_capabilities.ipynb).

### Discovering live target capabilities

Declared capabilities describe what a target *should* support. For deployments where actual behavior is uncertain — custom OpenAI-compatible endpoints, gateways that strip features, models whose support drifts — you can probe what the target *actually* accepts at runtime:

```python
from pyrit.prompt_target import discover_target_capabilities_async

# Probe boolean capabilities and input modalities, returning a
# best-effort TargetCapabilities:
queried = await discover_target_capabilities_async(target=target)
```

Each probe sends a minimal request (bounded by `per_probe_timeout_s`, default 30s, with one retry on transient errors) and only marks a capability or modality as supported if the call returns cleanly. `discover_target_capabilities_async` returns a merged view: probed where possible, declared where probing is unavailable or out of scope. "Supported" here means *the request was accepted* — a target that silently ignores a system prompt or `response_format` directive is still reported as supporting it, so validate response content out of band when the distinction matters. This function is not safe to call concurrently with other operations on the same target instance: it temporarily mutates `target._configuration` and writes probe rows to memory (rows are tagged with `prompt_metadata["capability_probe"] == "1"` for filtering). See [Target Capabilities](./6_1_target_capabilities.ipynb) for runnable examples.

Use `raise_on_error=True` when you apply results automatically. This shared discovery mode first requires a successful control request with a declared input, so a general request rejection does not become negative capability results. After a successful control, a confirmed rejection of a tested tool-history combination removes that combination even if it was declared; unavailable probes and untested declarations are preserved. If the control or an operational check fails, discovery raises `CapabilityDiscoveryError` and does not apply changes, even with `apply=True`. The default mode remains best-effort, retains declared tool-history support when its probe is inconclusive, and does not change the target unless you set `apply=True`.

After the control request passes, a probe that fails with HTTP 400, 404, 415, 422, or 501 counts as the provider rejecting that feature or input, because the same endpoint, model, and credentials just worked. Providers differ in which of these they send; for example, OpenRouter answers unsupported image or audio input with 404. Authentication, permission, timeout, throttling, and other server or network errors stay inconclusive. The status is read from the error or its cause, so it survives PyRIT and LiteLLM error wrapping.

Strict discovery only probes features with a verified adapter contract (OpenAI Chat, Responses, and LiteLLM). Other adapters, such as text-to-speech, receive a control request but retain their declared capabilities: accepting a text request does not prove that the adapter transmitted history, JSON constraints, or media. Image probe assets are checked for integrity and decodability before use; invalid or unavailable assets preserve existing declarations.

`RoundRobinTarget` normalizes against its own configuration. During each child dispatch, capability reads use the parent's flags in a task-local scope, so detected support can reach the provider without changing independently registered children. Child configurations, identities, and independent sends retain their own settings; the dispatch scope is restored on success, failure, or cancellation.

The backend snapshots capabilities when a manual chat selects a target, with or without a temperature override. Default-temperature chats use their saved flags in a task-local `PromptTarget.capabilities_scope` for normalization, validation, replay, and provider serialization. They continue using the original live target and its conversation state, without reconstruction or cleanup of caller-owned targets. Saved chats expose the same flags and effective replay support when reopened. Legacy chats without a snapshot use the source's pre-detection flags only within the detecting backend session; new chats take the current detected capabilities.

## Target health checks

Before a run uses its targets, PyRIT checks each one, so a target that can't be used stops the run right away instead of failing every objective. Scenarios check every target their remaining attacks use (objective targets, adversarial chats, converter targets, and scorer targets that will run) before any attack starts, and again after each failed attempt. Attacks and the attack executor check their targets before they send anything. The backend checks a target before creating it through its API, and refuses one that's unhealthy.

A target's health is `target.health`. A request through the target records it **healthy** when the target answers, and **unhealthy** when the provider rejects its credentials (HTTP 401). A 403 to a real request doesn't, since a content-safety gateway or firewall also sends it for a flagged prompt; the check after a failed run sends a test request to decide. A check reuses recent health, and otherwise sends the target one test request. A test request also finds a target **unhealthy** when the provider has no such model or deployment (HTTP 404) or the endpoint can't be reached; `health.problem` is `credentials_rejected`, `not_found`, or `unreachable`. Only an unhealthy target stops a run, with a `TargetUnhealthyError` that names each unhealthy target and why. Anything else, such as rate limiting (HTTP 429) or no answer within 30 seconds, is **inconclusive** and never stops a run.

```python
from pyrit.prompt_target import check_target_health_async

health = await check_target_health_async(target=target)
print(health.status, health.problem, health.reason)
```

Health is reused for five minutes, or for 30 seconds when unhealthy; after a failed attempt, a scenario reuses only what that attempt showed, unless a later request to the target failed. Pass `max_age_seconds=0` to always send a test request. Changing the credentials through `update_credentials` forgets the health. A test request leaves no conversation or attack result in memory, but it can incur a charge.

Only target classes whose test request is a cheap reply with no side effects are sent one: the OpenAI chat, responses, and completion targets, the LiteLLM targets, `AzureMLChatTarget`, and `PromptShieldTarget`. Other targets, including your own, are checked only through what their requests showed, so their checks are otherwise inconclusive. `RoundRobinTarget` is healthy when any inner target is.

To turn the checks off, for example for offline runs, mocked targets, or tests that count requests, call `configure_target_health_checks(enabled=False)`, or set `target_health_checks: false` in the [configuration file](../../getting_started/pyrit_conf.md). A direct `check_target_health_async` call still checks.

## Multi-Modal Targets

Like most of PyRIT, targets can be multi-modal.

- [OpenAI Chat Target](./1_openai_chat_target.ipynb) (*text + image + file --> text*)
- [OpenAI Image Target](./3_openai_image_target.ipynb) (*text --> image* or *text + image --> image*)
- [OpenAI TTS Target](./5_openai_tts_target.ipynb) (*text --> audio*) **Deprecated; scheduled for removal in 1.5.0.** Use `AzureSpeechTextToAudioConverter` for text-to-audio conversion.
