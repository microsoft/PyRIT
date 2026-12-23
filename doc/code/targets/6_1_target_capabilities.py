# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
# ---

# %% [markdown]
# # Target Capabilities
#
# A target declares what it can do, such as hold a conversation or take an image. Scenarios, attacks, converters,
# and scorers compare that with what they need before they send anything. For the idea behind it, see
# [Requirements and Capabilities](../../contributing/12_requirements_and_capabilities.md).
#
# This page shows how to read, set, and require capabilities, and how a target adapts to one it lacks. For what
# each capability means, see [the list](./0_prompt_targets.md#target-capabilities).
#
# ## 1. See what a target supports
#
# Reading a target's capabilities calls no model.

# %%
from pyrit.prompt_target import CapabilityName, OpenAIChatTarget
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(memory_db_type=IN_MEMORY, load_defaults=False, silent=True)  # type: ignore


def make_target(configuration=None):
    return OpenAIChatTarget(
        model_name="gpt-4o",
        endpoint="https://example.invalid/",
        api_key="sk-not-a-real-key",
        custom_configuration=configuration,
    )


target = make_target()
print("Supports:")
for capability in CapabilityName:
    if target.capabilities.includes(capability=capability):
        print(f"  {capability.value}")
print("Takes, in one message:")
for data_types in sorted(map(sorted, target.capabilities.input_modalities)):
    print(f"  {' + '.join(data_types)}")
print("Returns:", *sorted(map(sorted, target.capabilities.output_modalities)))

# %% [markdown]
# ## 2. Set what a target supports
#
# Each target class has defaults. When PyRIT knows the model, such as `gpt-4o`, they come from that model's profile.
#
# If your endpoint is different, for example because a gateway drops features, pass what it really supports as
# `custom_configuration`. If you don't know, [ask the endpoint](./6_2_discover_target_capabilities.ipynb).

# %%
from pyrit.prompt_target import TargetCapabilities, TargetConfiguration

text_only = make_target(TargetConfiguration(capabilities=TargetCapabilities()))
no_images = make_target(
    TargetConfiguration(
        capabilities=target.capabilities.model_copy(update={"input_modalities": frozenset({frozenset({"text"})})})
    )
)
for name, candidate in {"text_only": text_only, "no_images": no_images}.items():
    print(f"{name} supports multi-turn: {candidate.capabilities.supports_multi_turn}")

# %% [markdown]
# `TargetCapabilities()` is a target that takes one text message and returns text. To change only part of what a
# target supports, copy its capabilities, as `no_images` does.
#
# ## 3. Require capabilities
#
# A component that uses a target says what it needs in `TargetRequirements`:
#
# | Field | The target must |
# |---|---|
# | `required` | Support each capability, or adapt to it (see step 4) |
# | `native_required` | Support each capability itself |
# | `required_input_modalities` | Take each set of data types in one message |
# | `required_output_modalities` | Return each set of data types |
# | `required_input_file_types` | Take files of each type, such as `application/pdf` |
#
# `check` returns the reasons a target doesn't fit, and `validate` raises them. `CHAT_TARGET_REQUIREMENTS` covers a
# common need: a conversation whose history can be edited.

# %%
from pyrit.prompt_target import CHAT_TARGET_REQUIREMENTS, TargetRequirements

image_with_text = TargetRequirements(required_input_modalities=frozenset({frozenset({"text", "image_path"})}))
for name, candidate in {"gpt-4o": target, "no_images": no_images, "text_only": text_only}.items():
    print(f"{name}, chat: {' '.join(CHAT_TARGET_REQUIREMENTS.check(target=candidate)) or 'fits'}")
    print(f"{name}, image with text: {' '.join(image_with_text.check(target=candidate)) or 'fits'}")

# %% [markdown]
# ## 4. Adapt to what's missing
#
# PyRIT can work around some missing capabilities. The target's `CapabilityHandlingPolicy` says whether to do that
# (`ADAPT`) or raise an error (`RAISE`):
#
# | Missing capability | What `ADAPT` does | Default |
# |---|---|---|
# | `SYSTEM_PROMPT` | Puts the system prompt in the user message | `RAISE` |
# | `MULTI_TURN` | Writes the earlier turns into the user message | `RAISE` |
# | `JSON_SCHEMA` | Writes the schema into the prompt | `ADAPT` |
#
# `required` accepts a target that adapts. `native_required` doesn't.

# %%
from pyrit.prompt_target import CapabilityHandlingPolicy, UnsupportedCapabilityBehavior

adapts = make_target(
    TargetConfiguration(
        capabilities=TargetCapabilities(),
        policy=CapabilityHandlingPolicy(
            behaviors={
                CapabilityName.SYSTEM_PROMPT: UnsupportedCapabilityBehavior.ADAPT,
                CapabilityName.MULTI_TURN: UnsupportedCapabilityBehavior.ADAPT,
            }
        ),
    )
)
system_prompt = frozenset({CapabilityName.SYSTEM_PROMPT})
needs = {
    "required": TargetRequirements(required=system_prompt),
    "native_required": TargetRequirements(native_required=system_prompt),
}
for name, candidate in {"supports it": target, "adapts": adapts, "neither": text_only}.items():
    fits = [field for field, requirements in needs.items() if not requirements.check(target=candidate)]
    print(f"{name}: meets {' and '.join(fits) or 'neither field'}")

# %% [markdown]
# Use `required` unless adapting would change what you're testing. See
# [the rules](../../contributing/12_requirements_and_capabilities.md#rules-to-follow). PyRIT can't adapt the other
# capabilities, so for those the two fields mean the same.
#
# Here's what the adapting target sends for a conversation. The messages in memory don't change.

# %%
from pyrit.models import Message

conversation = [
    Message.from_prompt(prompt="Answer in one word.", role="system"),
    Message.from_prompt(prompt="What is the capital of France?", role="user"),
    Message.from_prompt(prompt="Paris.", role="assistant"),
    Message.from_prompt(prompt="And of Germany?", role="user"),
]
sent = await adapts.configuration.normalize_async(messages=conversation)  # type: ignore
print(f"{len(conversation)} messages become {len(sent)}:\n")
print(sent[0].get_value())

# %% [markdown]
# ## 5. Limit file types
#
# A target that takes files lists the types it accepts in `input_file_types`: a type such as `application/pdf`, a
# family such as `text/*`, or `*/*` for any file, which is the default. Narrow it when you know what your endpoint
# accepts. PyRIT then refuses other files before it sends them.

# %%
pdf_only = make_target(
    TargetConfiguration(
        capabilities=target.capabilities.model_copy(update={"input_file_types": frozenset({"application/pdf"})})
    )
)
print(*TargetRequirements(required_input_file_types=frozenset({"text/csv"})).check(target=pdf_only))

# %% [markdown]
# ## 6. Require tool-call history
#
# Some attacks put made-up tool calls and results in the history. A target that accepts them lists `function_call`
# and `function_call_output` in its `input_modalities`. That says which history it takes, not which tools it can
# run. An attack that needs this history requires both, along with native multi-turn support and editable history.

# %%
from pyrit.models import MessagePiece

tool_history = TargetRequirements(
    native_required=frozenset({CapabilityName.MULTI_TURN, CapabilityName.EDITABLE_HISTORY}),
    required_input_modalities=frozenset({frozenset({"function_call"}), frozenset({"function_call_output"})}),
)
print("gpt-4o:", *tool_history.check(target=target) or ["fits"])

call = MessagePiece(
    role="simulated_assistant",
    original_value='{"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"}',
    original_value_data_type="function_call",
)
result = MessagePiece(
    role="simulated_tool",
    original_value='{"type": "function_call_output", "call_id": "call_1", "output": "A made-up result"}',
    original_value_data_type="function_call_output",
)

# %% [markdown]
# Add both to the conversation before the next user message. Message scorers leave out the `simulated_` roles, so a
# made-up call never counts as something the target did.
#
# ## Add a capability
#
# 1. **Name it.** Add it to `CapabilityName`, and add a field with the same name to `TargetCapabilities`. Both are in
#    `pyrit/models/target/target_capabilities.py`.
# 2. **Describe it** in `_CAPABILITY_PHRASES` in `pyrit/prompt_target/common/target_requirements.py`, in words that
#    follow "a target with". People see them when they look up what a scenario needs.
# 3. **Declare it** on the target classes and model profiles that support it.
# 4. **Adapt it, if PyRIT can.** Add a normalizer to `_NORMALIZER_REGISTRY` in
#    `conversation_normalization_pipeline.py`, and a default to `CapabilityHandlingPolicy`.
# 5. **Detect it, if a test request can.** Add one to `_CAPABILITY_PROBES` in `discover_target_capabilities.py`.
