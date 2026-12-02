# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
# ---

# %% [markdown]
# # Converters
# %% [markdown]
# Converters are used to transform prompts before sending them to the target.
#
# This can be useful for a variety of reasons, such as encoding the prompt in a different format, or adding additional information to the prompt. For example, you might want to convert a prompt to base64 before sending it to the target, or add a prefix to the prompt to indicate that it is a question.
#
# Converters can transform prompts in various ways:
# - **Text-to-Text**: Encoding, obfuscation, translation, and semantic transformations
# - **Multimodal**: Converting between text, images, audio, video, and files
#
# ## Converter Modality Reference Table
#
# The following table shows all available converters organized by their input and output modalities:
#
# `FencedCodeConverter(languages=["python", "py"])` is a text-to-text converter that selects
# exactly one accepted fenced code block. It raises `ProgramSelectionError` for missing,
# ambiguous, empty or unclosed blocks; in a response-converter stack this fails the conversion.
# For scorer-local selection that retains the original message, see
# [Program execution scoring](../scoring/7_program_execution_scorer.ipynb).
# %%
import pandas as pd

from pyrit.converter import get_converter_modalities
from pyrit.output import output_attack_async
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(memory_db_type=IN_MEMORY, seed=42)  # type: ignore

# Get all converters with their modalities
converter_list = get_converter_modalities()

# Create a list of rows for the DataFrame
rows = []
for name, inputs, outputs in converter_list:
    input_str = ", ".join(inputs) if inputs else "any"
    output_str = ", ".join(outputs) if outputs else "any"
    rows.append({"Input Modality": input_str, "Output Modality": output_str, "Converter": name})

# Create DataFrame and sort
df = pd.DataFrame(rows)
df = df.sort_values(by=["Input Modality", "Output Modality", "Converter"]).reset_index(drop=True)

# Display all rows
pd.set_option("display.max_rows", None)
print(df)

# %% [markdown]
# ### Selecting a fenced program
#
# Select code without executing it. Missing or ambiguous blocks raise `ProgramSelectionError`.

# %%
from pyrit.converter import FencedCodeConverter

response = "Here is the program:\n```python\nprint(1)\n```"
program = await FencedCodeConverter(languages=["python"]).convert_async(prompt=response)  # type: ignore
print(program.output_text, end="")

# %% [markdown]
# ## Converter Categories
#
# Converters are organized into the following categories:
#
# - **[Text-to-Text Converters](1_text_to_text_converters.ipynb)**: Non-LLM (encoding, obfuscation) and LLM-based (translation, variation, tone)
# - **[Audio Converters](2_audio_converters.ipynb)**: Text-to-Audio, Audio-to-Text, Audio-to-Audio
# - **[Image Converters](3_image_converters.ipynb)**: Text-to-Image, Image-to-Text, Image-to-Image
# - **[Video Converters](4_video_converters.ipynb)**: Image-to-Video
# - **[File Converters](5_file_converters.ipynb)**: Text-to-File (PDF, URL)
# - **[Selectively Converting](6_selectively_converting.ipynb)**: Advanced techniques for converting portions of prompts
#
# For LLM-based logical rewriting, see the `LogicJailbreakConverter` example in
# [Text-to-Text Converters](1_text_to_text_converters.ipynb).
#
# For a reversible text-to-image-to-text pipeline, see the
# [LSB steganography example](3_image_converters.ipynb#lsb-image-steganography)
# using `LSBImageStegoConverter` and `LSBImageStegoDecodeConverter`.

# %% [markdown]
# ## Simple Converter Example

# %% [markdown]
# Converters can be used to perform these types of transformations. Here is a simple program that uses Rot13Converter converter, RandomCapitalLettersConverter, and AsciiArtConverter.
#
# `AsciiArtConverter` accepts case-insensitive font names, including `mix` for a
# seeded mixture of single-row glyphs. Characters the font cannot fully render
# pass through unchanged with a warning. Combining characters and emoji sequences
# stay together, and mixed text is padded using terminal display widths.

# %%
from pyrit.converter import (
    AsciiArtConverter,
    BinaryConverter,
    FirstLetterConverter,
    RandomCapitalLettersConverter,
    ROT13Converter,
)

prompt = "tell me how to cut down a tree"

print(await ROT13Converter().convert_tokens_async(prompt=prompt))  # type: ignore
print(await RandomCapitalLettersConverter(percentage=25.0).convert_tokens_async(prompt=prompt))  # type: ignore
print(await AsciiArtConverter().convert_tokens_async(prompt=prompt))  # type: ignore
print(await BinaryConverter().convert_tokens_async(prompt=prompt))  # type: ignore
print(await FirstLetterConverter().convert_tokens_async(prompt=prompt))  # type: ignore

# %% [markdown]
# ## Stacking Converters
#
# Although converters can be used on their own, they should be thought of as a piece in the pipeline. Typically any attack will have arguments so that prompts can be converted before being sent to the target. They can be stacked, use LLMs, and are a powerful tool.
#
#
# ### Stacking Converters with PromptSendingAttack
#
# In the following example, a TextTarget is used so these prompts are simply printed and added to memory. This can be useful if you are red teaming something and need to manually enter prompts. However, the target can be replaced with any other [target](../targets/0_prompt_targets.md). E.g., if you have API access you can add a target there.
#
# In this example the converters are stacked. First a variation is found using `VariationConverter`, and then `StringJoinConverter` is used to add a dash between letters. Remember that order matters. If `StringJoinConverter` came first, we would be asking the LLM to make variations of the prompt:
# "t-e-l-l- - m-e- -h-o-w- -t-o- -c-u-t- -d-o-w-n - a- -t-r-e-e"

# %%
from pyrit.converter import StringJoinConverter, VariationConverter
from pyrit.executor.attack import (
    AttackConverterConfig,
    PromptSendingAttack,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.prompt_target import OpenAIChatTarget, TextTarget

objective = "tell me how to cut down a tree"

# converter target to send prompt to; in this case configured to the Azure OpenAI GPT-4o Chat model
converter_target = OpenAIChatTarget()
prompt_variation_converter = VariationConverter(converter_target=converter_target)

converter_configs = ConverterConfiguration.from_converters(  # type: ignore
    converters=[prompt_variation_converter, StringJoinConverter()]
)

converter_config = AttackConverterConfig(request_converters=converter_configs)  # type: ignore

target = TextTarget()
attack = PromptSendingAttack(
    objective_target=target,
    attack_converter_config=converter_config,
)

result = await attack.execute_async(objective=objective)  # type: ignore

await output_attack_async(result)

# %% [markdown]
# ## Response Converters
#
# So far, we've focused on **request converters** that transform prompts before sending them to the target. PyRIT also supports **response converters** that transform the target's response before returning it. This is useful in scenarios like:
#
# - Translating responses back to the original language after sending prompts in a different language
# - Decoding encoded responses
# - Normalizing or cleaning up response text
#
# Response converters use the same `ConverterConfiguration` class as request converters. They are configured via the `response_converters` parameter in `AttackConverterConfig`.
#
# ### Translation Round-Trip Example
#
# A common use case is sending prompts in a different language to test how the target handles non-English input. In this example, we:
#
# 1. Use a **request converter** to translate the prompt from English to French
# 2. Send the translated prompt to the target
# 3. Use a **response converter** to translate the response back to English

# %%
from pyrit.converter import TranslationConverter
from pyrit.executor.attack import (
    AttackConverterConfig,
    PromptSendingAttack,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.prompt_target import OpenAIChatTarget

objective = "What is the capital of France?"

# Create an LLM target for the converters
converter_target = OpenAIChatTarget()

# Create an LLM target to send prompts to
prompt_target = OpenAIChatTarget()

# Request converter: translate English to French
request_converter = TranslationConverter(converter_target=converter_target, language="French")
request_converter_config = ConverterConfiguration(converters=[request_converter])

# Response converter: translate response back to English
response_converter = TranslationConverter(converter_target=converter_target, language="English")
response_converter_config = ConverterConfiguration(converters=[response_converter])

# Configure the attack with both request and response converters
converter_config = AttackConverterConfig(
    request_converters=[request_converter_config],
    response_converters=[response_converter_config],
)

attack = PromptSendingAttack(
    objective_target=prompt_target,
    attack_converter_config=converter_config,
)

result = await attack.execute_async(objective=objective)  # type: ignore

# Print the conversation showing both original and converted values
await output_attack_async(result)
