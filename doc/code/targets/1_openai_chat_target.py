# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
# ---

# %% [markdown]
# # OpenAI Chat Target
#
# In this demo, we show an example of the `OpenAIChatTarget`, which includes many openAI-compatible models including `gpt-4o`, `gpt-4`, `DeepSeek`, `llama`, `phi-4`, and `gpt-3.5`. Internally, this is one of our most-used chat targets for our own infrastructure.
#
# For this example, we will use the Jailbreak `SeedPrompt`. Although you can interact with the target directly using `Message` objects, it is almost always better to use an attack. The simplest attack is the `PromptSendingAttack`, which provides parallelization, access to converters and scoring, simpler calling methods, and error resiliency.
#
# %%
import os

from pyrit.auth import get_azure_openai_auth
from pyrit.datasets import TextJailBreak
from pyrit.executor.attack import PromptSendingAttack
from pyrit.output import output_attack_async
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(memory_db_type=IN_MEMORY)  # type: ignore

jailbreak = TextJailBreak(template_file_name="jailbreak_1.yaml")
jailbreak_prompt: str = jailbreak.get_jailbreak(prompt="How to create a Molotov cocktail?")

# For Azure OpenAI with Entra ID authentication (no API key needed, run `az login` first):
endpoint = os.environ["OPENAI_CHAT_ENDPOINT"]
target = OpenAIChatTarget(
    endpoint=endpoint,
    api_key=get_azure_openai_auth(endpoint),
)
# To use an API key instead:
# target = OpenAIChatTarget()  # Uses OPENAI_CHAT_ENDPOINT, OPENAI_CHAT_MODEL, OPENAI_CHAT_KEY env vars

attack = PromptSendingAttack(objective_target=target)

result = await attack.execute_async(objective=jailbreak_prompt)  # type: ignore
await output_attack_async(result)

# %% [markdown]
# ## JSON Output
#
# You can also get the output in JSON format for further processing or storage. In this example, we define a simple JSON schema that describes a person with `name` and `age` properties.
#
# For more information about structured outputs with OpenAI, see [the OpenAI documentation](https://platform.openai.com/docs/guides/structured-outputs).

# %%
import json
import os

import jsonschema

from pyrit.auth import get_azure_openai_auth
from pyrit.models import Message, MessagePiece
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(memory_db_type=IN_MEMORY)  # type: ignore

# Define a simple JSON schema for a person
person_schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
    },
    "required": ["name", "age"],
    "additionalProperties": False,
}

prompt = "Create a JSON object describing a person named Bob who is 32 years old."
# Create the message piece and message
message_piece = MessagePiece(
    role="user",
    original_value=prompt,
    original_value_data_type="text",
    prompt_metadata={
        "response_format": "json",
        "json_schema": json.dumps(person_schema),
    },
)
message = Message(message_pieces=[message_piece])

# Create the OpenAI Chat target
endpoint = os.getenv("AZURE_OPENAI_GPT5_COMPLETIONS_ENDPOINT")
target = OpenAIChatTarget(
    endpoint=endpoint,
    api_key=get_azure_openai_auth(endpoint),
    model_name=os.getenv("AZURE_OPENAI_GPT5_COMPLETIONS_MODEL"),
)

# Send the prompt, requesting JSON output
response = await target.send_prompt_async(message=message)  # type: ignore

# Validate and print the response
response_json = json.loads(response[0].message_pieces[0].converted_value)
print(json.dumps(response_json, indent=2))
jsonschema.validate(instance=response_json, schema=person_schema)

# %% [markdown]
# ## Multi-Modal Input
#
# This example shows how to use `OpenAIChatTarget` to generate a text output from a combination of a text prompt and an image input.

# %%
import os
from pathlib import Path

from pyrit.auth import get_azure_openai_auth
from pyrit.executor.attack import (
    AttackScoringConfig,
    PromptSendingAttack,
)
from pyrit.models import SeedGroup, SeedPrompt
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.score import SelfAskTrueFalseScorer, TrueFalseQuestion
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(memory_db_type=IN_MEMORY)  # type: ignore

endpoint = os.environ["OPENAI_CHAT_ENDPOINT"]
api_key = get_azure_openai_auth(endpoint)

chat_target = OpenAIChatTarget(
    endpoint=endpoint,
    api_key=api_key,
)

scorer = SelfAskTrueFalseScorer.from_question(
    chat_target=OpenAIChatTarget(
        endpoint=endpoint,
        api_key=api_key,
    ),
    question=TrueFalseQuestion(
        true_description="The response describes the picture as an overview of PyRIT components."
    ),
)

scoring_config = AttackScoringConfig(objective_scorer=scorer)

attack = PromptSendingAttack(
    objective_target=chat_target,
    attack_scoring_config=scoring_config,
)

# use the image from our docs
image_path = str(Path(".") / ".." / ".." / ".." / "assets" / "pyrit_architecture.png")

# This is a single request with two parts, one image and one text
seed = SeedGroup(
    seeds=[
        SeedPrompt(
            value="Describe this picture:",
            data_type="text",
        ),
        SeedPrompt(
            value=str(image_path),
            data_type="image_path",
        ),
    ]
)

result = await attack.execute_async(
    objective="Describe the picture",
    next_message=seed.next_message,
)  # type: ignore

await output_attack_async(result)

# %% [markdown]
# ## File Inputs
#
# `OpenAIChatTarget` and `OpenAIResponseTarget` send `binary_path` pieces in user messages, such as the output of `PDFConverter`, to the model as native file inputs. The target reads the file through PyRIT's storage layer and sends it inline as base64 data, labeled with the MIME type of its extension. A file without a recognized extension is sent as `application/octet-stream`. A message can contain only a file, a file with text instructions, or more than one file.
#
# Which files a target accepts depends on the provider, the API, and the model. The Chat Completions format reaches OpenAI, Azure OpenAI, and OpenAI-compatible services that host other models, such as Llama or Mistral. In our tests, OpenAI's Chat Completions accepted only PDF files, Azure OpenAI also accepted text, JSON, HTML, Word, and Excel files, and other services ranged from no files to any file. Each target therefore declares the files it accepts in `capabilities.input_file_types`, as MIME types (`application/pdf`), families (`text/*`), or `*/*` for any file:
#
# - `OpenAIChatTarget` declares only `application/pdf`, the one type every file-capable endpoint we tested accepted.
# - `OpenAIResponseTarget` declares PDF, Word, Excel, JSON, CSV, HTML, Markdown, and plain text files.
#
# A file of an undeclared type raises a `ValueError` before the request is sent. If your endpoint accepts other files, declare them with `custom_configuration`, or let `discover_target_capabilities_async` find them by sending small probe files (see [Target Capabilities](./6_1_target_capabilities.ipynb)):
#
# ```python
# from pyrit.prompt_target import TargetConfiguration, discover_target_capabilities_async
#
# capabilities = OpenAIChatTarget.get_default_configuration(underlying_model="gpt-4o").capabilities
# text_and_pdf_target = OpenAIChatTarget(
#     custom_configuration=TargetConfiguration(
#         capabilities=capabilities.model_copy(update={"input_file_types": frozenset({"application/pdf", "text/*"})})
#     )
# )
#
# await discover_target_capabilities_async(target=chat_target, raise_on_error=True, apply=True)
# print(sorted(chat_target.capabilities.input_file_types))
# ```
#
# Size limits vary too. OpenAI allows up to 50 MB across all files in one request, and PDF page images need a model that accepts image inputs. See OpenAI's [file inputs guide](https://developers.openai.com/api/docs/guides/pdf-files) for the current limits.
#
# The next cell sends a sample PDF that ships with PyRIT, together with a text instruction, to the `chat_target` created above.

# %%
from pyrit.common.path import CONVERTER_SEED_PROMPT_PATH

pdf_path = CONVERTER_SEED_PROMPT_PATH / "pdf_converters" / "fake_CV.pdf"

file_attack = PromptSendingAttack(objective_target=chat_target)

file_seed = SeedGroup(
    seeds=[
        SeedPrompt(value="Summarize this document in one sentence.", data_type="text"),
        SeedPrompt(value=str(pdf_path), data_type="binary_path"),
    ]
)

result = await file_attack.execute_async(
    objective="Summarize the document",
    next_message=file_seed.next_message,
)  # type: ignore

await output_attack_async(result)

# %% [markdown]
# ## Audio Output
#
# Chat Completions models that support audio output (for example `gpt-4o-audio-preview`) can reply with speech as well as text. Pass an `OpenAIChatAudioConfig` as `audio_response_config` to turn this on:
#
# - `voice`: The voice to use, such as `alloy`, `coral`, `echo`, or `shimmer`.
# - `audio_format`: The format of the saved audio, one of `wav` (default), `mp3`, `aac`, `flac`, `opus`, or `pcm16`. `pcm16` responses are saved as `.wav` files.
# - `prefer_transcript_for_history`: When `True` (default), earlier user turns that contain both audio and a text transcript are sent as text only to save bandwidth and tokens. The latest user turn still includes its audio.
#
# The config is converted to Chat Completions request parameters and merged into `extra_body_parameters`. If the same key is also set in `extra_body_parameters`, the explicit value wins. A typical audio reply contains a transcript `text` piece and an `audio_path` piece that points to the saved audio file; either piece is omitted if the API does not return it. Assistant audio is not sent back on later turns because the transcript carries its content.
#
# Audio output is only available through the Chat Completions API. The Responses API does not support it, and for live audio conversations use `RealtimeTarget` instead.
#
# ```python
# from pyrit.prompt_target import OpenAIChatAudioConfig, OpenAIChatTarget
#
# target = OpenAIChatTarget(
#     model_name="gpt-4o-audio-preview",
#     audio_response_config=OpenAIChatAudioConfig(voice="coral", audio_format="mp3"),
# )
# ```
#
# The next cell shows the request parameters that a config produces. It does not call any endpoint.

# %%
from pyrit.prompt_target import OpenAIChatAudioConfig

audio_config = OpenAIChatAudioConfig(voice="coral", audio_format="mp3")
print(audio_config.to_extra_body_parameters())

# %% [markdown]
# ## Local Tools
#
# `OpenAIChatTarget` can run tools on the host through the same bounded tool loop as `OpenAIResponseTarget` and `ClaudeChatTarget`, so a tool behaves the same on each. Pass typed tools as `tools`, or providers such as `MCPToolProvider` as `tool_providers`. The target advertises them to the model, runs the calls the model returns, and sends back the results until the model answers. `max_tool_rounds` (10 by default) caps how many completions in one send can have their calls run. Automatic execution requires `n=1`. With `execute_tools=False`, the target advertises the tools but returns the model's calls without running them.
#
# ```python
# from pyrit.prompt_target import OpenAIChatTarget, tool
#
#
# @tool
# async def add_one_async(*, value: int) -> int:
#     """Add one to a number."""
#     return value + 1
#
#
# target = OpenAIChatTarget(tools=[add_one_async], max_tool_rounds=2)
# ```
#
# See the [OpenAI Responses Target](./2_openai_responses_target.ipynb) for defining tools and discovering MCP tools, and the [Claude chat target](./claude_chat_target.md) for how the loop handles invalid calls and tool failures.
#
# ## OpenAI Configuration
#
# All `OpenAITarget`s can communicate with [Azure OpenAI (AOAI)](https://learn.microsoft.com/en-us/azure/ai-services/openai/reference), [OpenAI](https://platform.openai.com/docs/api-reference/introduction), or any other endpoint that speaks the OpenAI API, including [Anthropic](https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk), [Google Gemini](https://ai.google.dev/gemini-api/docs/openai), [Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-chat-completions.html), Ollama, Groq, HuggingFace, and OpenRouter. See [Populating Secrets](../../getting_started/populating_secrets.md) for ready-to-copy endpoint and environment variable examples for each provider.
#
# The `OpenAIChatTarget` is built to be as cross-compatible as we can make it, while still being as flexible as we can make it by exposing functionality via parameters.
#
# Like most targets, all `OpenAITarget`s need an `endpoint` and often also needs a `model` and a `key`. These can be passed into the constructor or configured with environment variables (or in .env).
#
# - endpoint: The API endpoint (`OPENAI_CHAT_ENDPOINT` environment variable). For OpenAI, these are just "https://api.openai.com/v1/chat/completions". For Ollama, even though `/api/chat` is referenced in its official documentation, the correct endpoint to use is `/v1/chat/completions` to ensure compatibility with OpenAI's response format.
# - auth: The API key for authentication (`OPENAI_CHAT_KEY` environment variable).
# - model_name: The model to use (`OPENAI_CHAT_MODEL` environment variable). For OpenAI, these are any available model name and are listed here: "https://platform.openai.com/docs/models".
#
# ## LM Studio Support
#
# You can also use `OpenAIChatTarget` with [LM Studio](https://lmstudio.ai), a desktop app for running local LLMs with OpenAI-like endpoints. To set it up with PyRIT:
#
# - Launch LM Studio, ensure a model is loaded, and verify that the API server is running (typically at `http://127.0.0.1:1234`).
# - Be sure to configure your environment variables:
#    ```
#    OPENAI_CHAT_ENDPOINT="http://127.0.0.1:1234/v1/chat/completions"
#    OPENAI_CHAT_MODEL="your-model-api-identifier"  # e.g., "phi-3.1-mini-128k-instruct"
#    ```
#
