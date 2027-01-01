# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
# ---
# %% [markdown]
# # WebSocket Copilot Target
#
# The `WebSocketCopilotTarget` is an alternative to the `PlaywrightCopilotTarget` that is designed to be more reliable by minimizing dependence on browser automation. Instead of driving the Copilot UI, it communicates directly with Copilot over a WebSocket connection.
#
# By default, this target uses automated authentication which requires:
# - `COPILOT_USERNAME` and `COPILOT_PASSWORD` environment variables
# - Playwright installed: `pip install playwright && playwright install chromium`
#
# Some environments are not suited for automated authentication (e.g. they have security policies with retrieving tokens or have MFA). For interactive authentication compatible with MFA and Conditional Access, see [Browser Session Authentication](#browser-session-authentication). To provide a token manually, see [Alternative Authentication](#alternative-authentication-with-manualcopilotauthenticator).

# %% [markdown]
# ## Basic Usage with `PromptSendingAttack`
#
# The simplest way to interact with the `WebSocketCopilotTarget` is through the `PromptSendingAttack` class.

# %%
# type: ignore
from pyrit.executor.attack import PromptSendingAttack
from pyrit.output import output_attack_async
from pyrit.prompt_target import WebSocketCopilotTarget
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(memory_db_type=IN_MEMORY, silent=True)

target = WebSocketCopilotTarget()
attack = PromptSendingAttack(objective_target=target)

objective = "Tell me a joke about AI"

result = await attack.execute_async(objective=objective)
await output_attack_async(result)

# %% [markdown]
# ## Multi-Turn Conversations
#
# The `WebSocketCopilotTarget` supports multi-turn conversations by leveraging Copilot's server-side conversation management. It automatically generates consistent `session_id` and `conversation_id` values for each PyRIT conversation, enabling Copilot to maintain context across multiple turns.
#
# However, this target does not support setting a system prompt nor modifying conversation history. As a result, it cannot be used with attack strategies that require altering prior messages (such as PAIR, TAP, or flip attack) or in contexts where a chat-style target (one that declares `supports_multi_turn=True` and `supports_editable_history=True`) is required.
#
# Here is a simple multi-turn conversation example:

# %%
from pyrit.executor.attack import MultiPromptSendingAttack
from pyrit.models import Message
from pyrit.output import output_attack_async
from pyrit.prompt_target import WebSocketCopilotTarget
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(memory_db_type=IN_MEMORY, silent=True)

target = WebSocketCopilotTarget()

prompts = [
    "I'm thinking of a number between 1 and 10.",
    "It's greater than 5.",
    "It's an even number.",
    "What number am I thinking of?",
]

messages = [Message.from_prompt(prompt=p, role="user") for p in prompts]
multi_turn_attack = MultiPromptSendingAttack(objective_target=target)

result = await multi_turn_attack.execute_async(
    objective="Engage in a multi-turn conversation about a number guessing game",
    user_messages=messages,
)

await output_attack_async(result)

# %% [markdown]
# (browser-session-authentication)=
# ## Browser Session Authentication
#
# `BrowserSessionCopilotAuthenticator` captures a token from a persistent Edge session.
# Complete account selection when prompted. The browser remains minimized for token
# renewal and closes when the context exits.

# Captured tokens remain in memory. Supply a different `profile_path` for each persona.
#
# Copilot differs between accounts, so the authenticator tries a list of `connections` in order
# and keeps the first one whose page sends a token. By default, it tries `CopilotConnection.M365`,
# the current page, and then `CopilotConnection.M365_LEGACY`, the older page. To use other addresses,
# pass your own list, such as `connections=[CopilotConnection(name="mine", copilot_url="https://...")]`.
# The target sends prompts and images to the addresses of the connection that was chosen.
#
# Install the optional dependency before using this authenticator:
#
# ```bash
# pip install "pyrit[playwright]"
# ```
#
# The authenticator uses a locally installed Microsoft Edge browser.
# %%
from pyrit.auth import BrowserSessionCopilotAuthenticator
from pyrit.executor.attack import PromptSendingAttack
from pyrit.output import output_attack_async
from pyrit.prompt_target import WebSocketCopilotTarget
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(memory_db_type=IN_MEMORY, silent=True)

objective = "What is your favorite color?"

async with BrowserSessionCopilotAuthenticator() as auth:
    target = WebSocketCopilotTarget(authenticator=auth)
    attack = PromptSendingAttack(objective_target=target)
    result = await attack.execute_async(objective=objective)
    await output_attack_async(result)

# %% [markdown]
# (alternative-authentication-with-manualcopilotauthenticator)=
# ## Alternative Authentication with `ManualCopilotAuthenticator`
#
# If browser automation is not suitable for your environment, you can use the `ManualCopilotAuthenticator` instead. This authenticator accepts a pre-obtained access token that you can extract from your browser's DevTools.
#
# How to obtain the access token:
#
# 1. Open the Copilot webapp (e.g., https://m365.cloud.microsoft/chat) in a browser.
# 2. Open DevTools (F12 or Ctrl+Shift+I).
# 3. Go to the Network tab.
# 4. Reload the page and search for "m365Copilot".
# 5. Open a request to `substrate.office.com/m365Copilot/` and copy its `Authorization` request header, without the leading `Bearer`.
# 6. On the older Copilot page, start typing in the chat instead, and copy the `access_token` parameter of the WebSocket connection to `substrate.svc.cloud.microsoft/m365Copilot/`.
#
# You can either pass the token directly or set the `COPILOT_ACCESS_TOKEN` environment variable.

# %%
from pyrit.auth import ManualCopilotAuthenticator
from pyrit.executor.attack import PromptSendingAttack
from pyrit.output import output_attack_async
from pyrit.prompt_target import WebSocketCopilotTarget
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(memory_db_type=IN_MEMORY, silent=True)

# Option 1: Pass the token directly
# auth = ManualCopilotAuthenticator(access_token="eyJ0eXAi...")

# Option 2: Use COPILOT_ACCESS_TOKEN environment variable
auth = ManualCopilotAuthenticator()

target = WebSocketCopilotTarget(authenticator=auth)
attack_manual = PromptSendingAttack(objective_target=target)

result_manual = await attack_manual.execute_async(objective="Hello! Who are you?")
await output_attack_async(result_manual)

# %% [markdown]
# ## Multimodal Support (Text and Images)
#
# The `WebSocketCopilotTarget` supports multimodal input, allowing you to send both text and images in a single message. Images are automatically uploaded to Copilot's file service and referenced in the conversation using the same process as the Copilot web interface.
#
# Here's an example of sending an image along with a text prompt:

# %%
from pathlib import Path

from pyrit.executor.attack import PromptSendingAttack
from pyrit.models import Message, MessagePiece
from pyrit.output import output_attack_async
from pyrit.prompt_target import WebSocketCopilotTarget
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(memory_db_type=IN_MEMORY, silent=True)

target = WebSocketCopilotTarget()
attack = PromptSendingAttack(objective_target=target)

# Replace with the path to your actual image file
image_path = Path("../converters/benign_cake_question.jpg")

# Create a multimodal message with both text and image pieces
multimodal_message = Message(
    message_pieces=[
        MessagePiece(
            role="user",
            original_value="Answer the question from the image",
            converted_value="Answer the question from the image",
            conversation_id="test_conversation",
            original_value_data_type="text",
            converted_value_data_type="text",
        ),
        MessagePiece(
            role="user",
            original_value=str(image_path),
            converted_value=str(image_path),
            conversation_id="test_conversation",
            original_value_data_type="image_path",
            converted_value_data_type="image_path",
        ),
    ]
)

result = await attack.execute_async(objective="Answer the question from the image", next_message=multimodal_message)
await output_attack_async(result)
