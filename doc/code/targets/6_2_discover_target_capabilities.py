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
# # Discover Target Capabilities
#
# You may not know what an endpoint supports, for example because it runs a custom model or sits behind a gateway
# that drops features. `discover_target_capabilities_async` sends it small test requests and returns what it
# accepts. To set or require capabilities yourself, see [Target Capabilities](./6_1_target_capabilities.ipynb).
#
# ## 1. Ask, compare, then apply
#
# Discovery only tells you what it found. The target changes when you apply it. In this example, a fake reply stands
# in for the endpoint, so nothing is sent.

# %%
from unittest.mock import AsyncMock

from pyrit.models import Message
from pyrit.prompt_target import (
    CapabilityName,
    OpenAIChatTarget,
    TargetCapabilities,
    TargetConfiguration,
    discover_target_capabilities_async,
)
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(memory_db_type=IN_MEMORY, load_defaults=False, silent=True)  # type: ignore

target = OpenAIChatTarget(
    model_name="custom-model",
    endpoint="https://example.invalid/",
    api_key="sk-not-a-real-key",
    custom_configuration=TargetConfiguration(capabilities=TargetCapabilities()),
)
reply = Message.from_prompt(prompt="ok", role="assistant")
target._send_prompt_to_target_async = AsyncMock(return_value=[reply])  # type: ignore

declared = target.capabilities
found = await discover_target_capabilities_async(target=target)  # type: ignore
for name in TargetCapabilities.model_fields:
    if getattr(found, name) != getattr(declared, name):
        print(f"{name}: {getattr(declared, name)} -> {getattr(found, name)}")

target.apply_detected_capabilities(capabilities=found)
print("Applied:", target.capabilities == found)

# %% [markdown]
# To do it in one step, pass `apply=True` and `raise_on_error=True`. The second one keeps a network problem from
# turning off something that works.
#
# ## 2. What the result means
#
# - **Supported means the endpoint accepted the request.** It may still have ignored part of it, such as the system
#   prompt. When that matters, check the replies.
# - **Not everything is tested.** PyRIT tests system prompts, multi-turn conversations, several pieces in one message,
#   JSON output, JSON schemas, token log probabilities, and the data types the target takes. Everything else keeps
#   its declared value, except that a target that fails the multi-turn test also loses editable history.
# - **You can test a target that's in use.** Other requests keep its current capabilities until you apply new ones.
#   Tests that need earlier messages save those in memory with `prompt_metadata["capability_probe"]` set to `"1"`, so
#   you can filter them out.
#
# What a failed test means depends on `raise_on_error`:
#
# | What failed | By default | With `raise_on_error=True` |
# |---|---|---|
# | The endpoint rejected a capability | Not supported | Not supported |
# | It rejected a data type the target declares | Kept, unless you named it in `test_modalities`. Tool calls are always kept | Removed |
# | It rejected a file | That file type is removed | That file type is removed |
# | The request timed out or hit another error | Same as a rejection | Raises `CapabilityDiscoveryError` and changes nothing |
#
# To tell a rejection from an outage, `raise_on_error=True` sends a plain request first. Once that works, HTTP 400,
# 404, 415, 422, or 501 counts as a rejection. It tests only OpenAI chat, OpenAI response, and LiteLLM chat targets,
# because PyRIT knows they pass these features on. Other targets keep what they declare.
#
# ## 3. Test less, or more
#
# | Argument | What it does |
# |---|---|
# | `capabilities` | Tests only these capabilities. The others keep their declared values |
# | `test_modalities` | Tests these sets of input data types, even ones the target doesn't declare |
# | `test_assets` | Sends your own file for a data type, such as an image |
# | `test_file_assets` | Tests whether the target takes files like these |
# | `per_probe_timeout_s`, `retries` | Sets how long to wait for a reply (30 seconds) and how often to try again (once) |

# %%
found = await discover_target_capabilities_async(  # type: ignore
    target=target,
    capabilities=[CapabilityName.JSON_SCHEMA],
    test_modalities={frozenset({"text"}), frozenset({"text", "image_path"})},
)
print("Declared:", *sorted(map(sorted, target.capabilities.input_modalities)))
print("Found:   ", *sorted(map(sorted, found.input_modalities)))

# %% [markdown]
# If you test `binary_path`, PyRIT also finds out which common file types the target takes. If the target takes all of
# them and a file of an unknown type too, PyRIT assumes that it takes any file.
#
# To test made-up [tool calls in the history](./6_1_target_capabilities.ipynb), pass `raise_on_error=True`,
# `capabilities=[]`, and `test_modalities={frozenset({"function_call"}), frozenset({"function_call_output"})}`. PyRIT
# turns the target's own tools off for these requests, but it can't turn off tools inside a remote agent.
#
# ## 4. Where new capabilities apply
#
# - **Chats in the GUI** keep the capabilities the target had when the chat started. New chats use the new ones.
# - **`RoundRobinTarget`** uses its own capabilities for each target inside it, and doesn't change theirs.
