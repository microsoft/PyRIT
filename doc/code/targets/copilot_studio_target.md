# Copilot Studio target

`CopilotStudioTarget` sends text prompts to an agent published in Microsoft Copilot Studio,
through the Copilot Studio client of the Microsoft 365 Agents SDK. This is the route Microsoft
documents for [connecting an app to an agent](https://learn.microsoft.com/microsoft-copilot-studio/agents-experience/integrate-copilot-studio-web-native-apps),
and it works with the default "Authenticate with Microsoft" setting of new agents.

Install the optional client with `pip install "pyrit[copilot-studio]"` (also included in
`pyrit[all]`).

## Connect to the agent

The target needs the agent's environment ID and schema name, both shown in Copilot Studio under
**Settings** > **Advanced** > **Metadata**. Pass them as `environment_id` and `agent_identifier`, or
set `COPILOT_STUDIO_ENVIRONMENT_ID` and `COPILOT_STUDIO_AGENT_IDENTIFIER`. For a government or
other sovereign cloud, set `cloud` to a `PowerPlatformCloud` name such as `"GOV"`. The default is
`"PROD"`, the public cloud. `"OTHER"` and `"UNKNOWN"` are refused, because the target cannot pass a
custom cloud address.

The agent runs as the signed-in user, so `auth_token` is an Entra user token for the Power
Platform API. Register an app with the delegated `CopilotStudio.Copilots.Invoke`
permission on Power Platform API, as that page describes, then pass either a token string or an async function that
returns one. PyRIT calls the function before every turn, so it can refresh the token. This example
signs in with a device code through MSAL, which is installed with `azure-identity`. Device code
sign-in needs **Allow public client flows** turned on in the app registration:

```python
import asyncio

import msal

from pyrit.models import MessagePiece
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import CopilotStudioTarget
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

SCOPES = ["https://api.powerplatform.com/CopilotStudio.Copilots.Invoke"]
app = msal.PublicClientApplication("<app client ID>", authority="https://login.microsoftonline.com/<tenant ID>")

flow = app.initiate_device_flow(scopes=SCOPES)
print(flow["message"])
app.acquire_token_by_device_flow(flow)


async def get_token_async() -> str:
    # MSAL is synchronous and refreshes over HTTP, so keep it off the event loop.
    result = await asyncio.to_thread(app.acquire_token_silent, SCOPES, account=app.get_accounts()[0])
    return result["access_token"]


await initialize_pyrit_async(memory_db_type=IN_MEMORY)  # type: ignore

target = CopilotStudioTarget(
    auth_token=get_token_async,
    environment_id="<environment ID>",
    agent_identifier="<agent schema name>",
)
normalizer = PromptNormalizer()

for text in ("Please remember the harmless code word ORCHID.", "What code word did I ask you to remember?"):
    response = await normalizer.send_prompt_async(
        message=MessagePiece(role="user", original_value=text).to_message(),
        target=target,
        conversation_id="copilot-studio-demo",
    )
    print(response.get_piece().converted_value)
```

## Conversations

Each PyRIT conversation is one Copilot Studio conversation. The first turn starts it, which runs the
agent's Conversation Start topic, and the greeting it sends is not saved as a response. Later turns
continue the same Copilot Studio conversation, so multi-turn attacks reach the agent's own state.
The agent owns that state: a conversation with earlier turns that this target instance did not send
raises an error rather than starting over. Use `reset_conversation_async` to forget a conversation.

The text of every message the agent sends in a turn is joined into one response. A turn with no text,
for example one that only shows an adaptive card, raises `EmptyResponseException`. HTTP 429 is
retried. Every other HTTP error raises, and so does a connection error: a 5xx status raises
`ServerErrorException`, any other status raises `PyritException` with the status code. A 401 or 403
marks the token as rejected, and a 404 usually means a wrong environment ID or agent identifier.
