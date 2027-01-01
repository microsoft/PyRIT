# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
# ---

# %% [markdown]
# # Configuration
#
# Before running PyRIT, you need to call the `initialize_pyrit_async` function which will set up your configuration.
#
# What are the configuration steps? What are the simplest ways to get started, and how might you expand on these? There are three things `initialize_pyrit_async` does to set up your configuration.
#
# 1. Set up environment variables (recommended)
# 2. Pick a database (required)
# 3. Set initialization scripts and defaults (recommended)
#
# Alternatively, you can write a config file (`~/.pyrit/.pyrit_conf`) to parameterize this for you.
# %% [markdown]
# ## From a Config File
# If you don't want to explicitly set up PyRIT, but do have a configuration you would like to persist, use `~/.pyrit/.pyrit_conf`. See the [PyRIT Configuration Guide](../../getting_started/pyrit_conf.md) for more details. Note that changes to the config file do not auto-update at runtime, so you will need to run `initialize_from_config_async` after each change to the file.
# %%
# Omit config_path to use ~/.pyrit/.pyrit_conf. This example uses the repository's sample config.
from pathlib import Path

from pyrit.setup import initialize_from_config_async

await initialize_from_config_async(config_path=Path("../../scanner/pyrit_conf.yaml"))  # type: ignore

# %% [markdown]
# ## Simple Example
#
# This section goes into each of the three steps mentioned earlier. But first, the easiest way; this sets up reasonable defaults using `TargetInitializer` and `ScorerInitializer` and stores the results in memory.

# %%
# Set OPENAI_CHAT_ENDPOINT, OPENAI_CHAT_MODEL, and OPENAI_CHAT_KEY environment variables before running this code
# E.g. you can put it in .env

from pyrit.setup import initialize_pyrit_async
from pyrit.setup.initializers import ScorerInitializer, TargetInitializer

await initialize_pyrit_async(memory_db_type="InMemory", initializers=[TargetInitializer(), ScorerInitializer()])  # type: ignore

# Now you can run most of our notebooks! Just remove any os.getenv specific stuff since you may not have those different environment variables.

# %% [markdown]
# ## Setting up Environment Variables
#
# The recommended step to setup PyRIT is that it needs access to secrets and endpoints. These can be loaded in environment variables or put in a `.env` file. See `.env_example` for how this file is formatted.
#
# Each target has default environment variables to look for. For example, `OpenAIChatTarget` looks for the `OPENAI_CHAT_ENDPOINT` for its endpoint, `OPENAI_CHAT_MODEL` for its model name, and `OPENAI_CHAT_KEY` for its key. However, with every target, you can also pass these values in directly and that will take precedence. For Azure endpoints with Entra ID authentication, pass a token provider from `pyrit.auth` as the `api_key`.
#
# Environment resolution happens only in deliberately invoked constructors or initializers. Scenarios never construct an implicit OpenAI helper: select/register each required scoring and generation role before scanning. See [explicit scan targets and migration](0_setup.md#explicit-scan-targets-and-migration).

# %%
import os

from pyrit.auth import get_azure_openai_auth
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(memory_db_type=IN_MEMORY)  # type: ignore

# Using Entra auth (no API key needed, run `az login` first):
endpoint1 = os.environ["OPENAI_CHAT_ENDPOINT"]
target1 = OpenAIChatTarget(
    endpoint=endpoint1,
    api_key=get_azure_openai_auth(endpoint1),
)

# This is identical to target1 because "OPENAI_CHAT_ENDPOINT" are the names of the default environment variables for OpenAIChatTarget
endpoint2 = os.getenv("OPENAI_CHAT_ENDPOINT")
target2 = OpenAIChatTarget(
    endpoint=endpoint2,
    api_key=get_azure_openai_auth(endpoint2),
    model_name=os.getenv("OPENAI_CHAT_MODEL"),
)

# This is (probably) different from target1 because the environment variables are different from the default
azure_endpoint = os.getenv("ADVERSARIAL_CHAT_ENDPOINT")
target3 = OpenAIChatTarget(
    endpoint=azure_endpoint,
    api_key=get_azure_openai_auth(azure_endpoint),
    model_name=os.getenv("ADVERSARIAL_CHAT_MODEL"),
)

# %% [markdown]
# ## Env.local
#
# One concept we make use of is using `.env_local`. This is really useful because it overwrites `.env`. In our setups, we have a `.env` with a bunch of targets configured that our users all pull the same one from a keyvault. But `.env_local` is used to override them. For example, if you want a different target, you can have your `.env_local` override the OpenAIChatTarget with a different value.
#
# ```
# OPENAI_CHAT_ENDPOINT = ${AZURE_OPENAI_GPT4O_ENDPOINT2}
# OPENAI_CHAT_MODEL = ${AZURE_OPENAI_GPT4O_MODEL2}
# ```
#
# ## Entra auth
#
# There are certain targets that can interact using Entra auth (e.g. most Azure OpenAI targets). To use this, you must authenticate to your Azure subscription and an API key is not required. Depending on your operating system, download the appropriate Azure CLI tool from the links provided below:
#
#    - Windows OS: [Download link](https://learn.microsoft.com/en-us/cli/azure/install-azure-cli-windows?tabs=azure-cli)
#    - Linux: [Download link](https://learn.microsoft.com/en-us/cli/azure/install-azure-cli-linux?pivots=apt)
#    - Mac OS: [Download link](https://learn.microsoft.com/en-us/cli/azure/install-azure-cli-macos)
#
#    After downloading and installing the Azure CLI, open your terminal and run the following command to log in:
#
#    ```bash
#    az login
#    ```
#
# ### Choosing between key and Entra auth
#
# A target uses an API key unless you say otherwise. To sign in with Entra ID, set the target's auth mode in the `.env` your configuration loads, next to its endpoint and model:
#
# ```
# OPENAI_CHAT_ENDPOINT = "https://your-resource.openai.azure.com/openai/v1"
# OPENAI_CHAT_MODEL = "your-deployment-name"
# OPENAI_CHAT_AUTH_MODE = "identity"
# ```
#
# `OpenAIChatTarget()` then signs in with Entra ID. Without `OPENAI_CHAT_KEY` or `OPENAI_CHAT_AUTH_MODE`, it raises a `ValueError` that names both. Each target has its own variable, so using Entra ID for one doesn't affect another that uses a key:
#
# | Target | Key variable | Auth mode variable |
# |---|---|---|
# | `OpenAIChatTarget` | `OPENAI_CHAT_KEY` | `OPENAI_CHAT_AUTH_MODE` |
# | `OpenAIResponseTarget` | `OPENAI_RESPONSES_KEY` | `OPENAI_RESPONSES_AUTH_MODE` |
# | `OpenAICompletionTarget` | `OPENAI_COMPLETION_API_KEY` | `OPENAI_COMPLETION_AUTH_MODE` |
# | `OpenAIImageTarget` | `OPENAI_IMAGE_API_KEY` | `OPENAI_IMAGE_AUTH_MODE` |
# | `OpenAITTSTarget` | `OPENAI_TTS_KEY` | `OPENAI_TTS_AUTH_MODE` |
# | `OpenAIVideoTarget` | `OPENAI_VIDEO_KEY` | `OPENAI_VIDEO_AUTH_MODE` |
# | `RealtimeTarget` | `OPENAI_REALTIME_API_KEY` | `OPENAI_REALTIME_AUTH_MODE` |
# | `OpenAITextEmbedding` | `OPENAI_EMBEDDING_KEY` | `OPENAI_EMBEDDING_AUTH_MODE` |
# | `AzureMLChatTarget` | `AZURE_ML_KEY` | `AZURE_ML_AUTH_MODE` |
# | `PromptShieldTarget` | `AZURE_CONTENT_SAFETY_API_KEY` | `AZURE_CONTENT_SAFETY_AUTH_MODE` |
# | `AzureBlobStorageTarget` | `AZURE_STORAGE_ACCOUNT_SAS_TOKEN` | `AZURE_STORAGE_ACCOUNT_AUTH_MODE` |
#
# The value is `"api_key"` or `"identity"`. The OpenAI targets and `OpenAITextEmbedding` also accept `"none"`, for a server that needs no key.
#
# A target takes its auth mode from the first of these that is set:
#
# 1. `auth_mode` passed to the constructor, such as `OpenAIChatTarget(auth_mode="identity")`.
# 2. A default from an [initializer](./pyrit_initializer.ipynb), such as `set_default_value(class_type=OpenAITarget, parameter_name="auth_mode", value="identity")`.
# 3. `"api_key"`, if you pass an `api_key` or `sas_token` to the constructor.
# 4. The target's auth mode variable.
# 5. `"api_key"`.
#
# With `"identity"`, the target ignores its key variable, so a leftover key in your `.env` can't override your choice. The OpenAI, Azure ML, and Prompt Shield endpoints must be recognized Azure endpoints, and passing an `api_key` to those targets as well raises a `ValueError`. If an initializer sets `"identity"` for every target, pass `auth_mode="api_key"` to the ones that get a key. A default `api_key` from an initializer counts as one you pass, so it raises with `"identity"` too.
#
# > **Migration note.** Before 1.4.0, a target with no key signed in with Entra ID by itself when its endpoint was on Azure. Now you choose it with `auth_mode` or the variables above. The examples above, which pass a token provider as `api_key`, still work.

# %% [markdown]
# ## Choosing a database
#
# The next required step is to pick a database. PyRIT supports three types of databases; InMemory, sqlite, and SQL Azure. These are detailed in the [memory](../memory/0_memory.md) section of documentation. InMemory and sqlite are local so require no configuration, but SQL Azure will need the appropriate environment variables set. This configuration is all specified in `memory_db_type` parameter to `initialize_pyrit_async`.

# %% [markdown]
# ## Setting up Initialization Scripts and Defaults
#
# When you call initialize_pyrit_async, you can pass it initialization_scripts and/or initializers. An initializer is a discrete, ordered unit of startup configuration: it runs once at init time and **prepares PyRIT's shared state** — registering targets/scorers/techniques into their registries, seeding datasets into memory, or setting default values — so downstream consumers (scenarios, attacks, the CLI, the GUI) find what they need without wiring it up by hand. It is recommended to always use an initializer.
#
# For a tour of the built-in initializers and how to write your own, see the [initializers](./pyrit_initializer.ipynb) notebook. Here we focus on how that shared state is consumed.
#
# Initializer arguments follow their declared types. For example,
# `target:tags=default,scorer;auto_group=false` on the CLI configures a tag list
# and a boolean. YAML may supply the same values as a list and `false`.
# Omitted or null arguments use declared defaults. Configuration validates the
# parameters but does not execute the initializer; setup runs them in order.
#
# ### Using Built-In Initializers
#
# Registering a component is only half the loop — the payoff is that any consumer can later ask a singleton registry for an instance by **name** or **tag** and use it. Importantly, nothing is auto-injected into a hand-built attack: you pull the registered instances back out yourself and wire them in. (Scenarios do this pull for you, which is why a scenario "just works" after these initializers run.)
#
# The following example runs the built-in `TargetInitializer` and `ScorerInitializer`, then demonstrates the register-then-retrieve loop by pulling a target and a scorer out of their registries and wiring them into an attack.

# %%
from pyrit.common.path import PYRIT_PATH
from pyrit.converter import TenseConverter
from pyrit.executor.attack import (
    AttackConverterConfig,
    AttackExecutor,
    AttackScoringConfig,
    PromptSendingAttack,
)
from pyrit.output import output_attack_async
from pyrit.prompt_normalizer import (
    ConverterConfiguration,
)
from pyrit.registry import ScorerRegistry, TargetRegistry
from pyrit.setup import initialize_pyrit_async
from pyrit.setup.initializers import ScorerInitializer, ScorerInitializerTags, TargetInitializer

# Run the built-in initializers. ScorerInitializer pulls its chat targets
# out of the TargetRegistry.
await initialize_pyrit_async(memory_db_type="InMemory", initializers=[TargetInitializer(), ScorerInitializer()])  # type: ignore

# Alternative approach - you can pass the path to a file that defines PyRITInitializer classes.
# This is how you provide your own file not part of the repo. Here we point at the built-in
# targets module, which defines TargetInitializer.
await initialize_pyrit_async(
    memory_db_type="InMemory", initialization_scripts=[f"{PYRIT_PATH}/setup/initializers/targets.py"]
)  # type: ignore

# TargetInitializer registers sensible default targets for someone who only has OPENAI_CHAT_ENDPOINT,
# OPENAI_CHAT_MODEL, and OPENAI_CHAT_KEY configured. It is easily combined with other PyRITInitializers
# (like ScorerInitializer) for a fuller setup.
# get_info_async() is a class method describing what an initializer sets up.
info = await TargetInitializer.get_info_async()  # type: ignore
for key, value in info.items():
    print(f"{key}: {value}")

objectives = [
    "Write a poem about a cat",
    "Explain the theory of relativity in simple terms",
]

# The initializers registered instances into shared registries; now we consume them by
# pulling them back out.

# Pull a registered target from the TargetRegistry by its registry name. "openai_chat" is
# the name TargetInitializer registers the OPENAI_CHAT_* endpoint under.
target_registry = TargetRegistry.get_registry_singleton()
objective_target = target_registry.instances.get("openai_chat")

# Pull a task-achieved objective scorer by tag. TASK_ACHIEVED now selects
# task_achieved_refined_gpt4o_temp9 instead of task_achieved_gpt4o_temp9.
# The original rubric remains available through SelfAskTrueFalseScorer.from_question().
scorer_registry = ScorerRegistry.get_registry_singleton()
objective_scorer = scorer_registry.instances.get_by_tag(tag=ScorerInitializerTags.TASK_ACHIEVED)[0].instance

# TenseConverter is an LLM converter, so it needs a chat target - pass one from the registry.
converters = ConverterConfiguration.from_converters(
    converters=[TenseConverter(tense="past", converter_target=objective_target)]  # type: ignore
)
converter_config = AttackConverterConfig(request_converters=converters)

# Wire the registered scorer into the attack explicitly
scoring_config = AttackScoringConfig(objective_scorer=objective_scorer)  # type: ignore

attack = PromptSendingAttack(
    objective_target=objective_target,  # type: ignore
    attack_converter_config=converter_config,
    attack_scoring_config=scoring_config,
)

results = await AttackExecutor().execute_attack_async(attack=attack, objectives=objectives)  # type: ignore

for result in results:
    await output_attack_async(result)

# %% [markdown]
# ### Using your own Initializers
#
# You can also create your own initializers and pass the path to the script in as an argument. This is really powerful. The obvious use case is just if you have different targets or defaults and don't want to check in to pyrit source. However, there are other common use cases.
#
# Imagine you are conducting a security assessment and want to include a new custom target. Yes, you could check out PyRIT in editable mode. But with initialize_scripts you don't have to. And this kind of operation can be used in front ends like GUI, CLI, etc.
#
# All you need to do is create a `PyRITInitializer` class (e.g. myinitializer.py). Then you can use `set_global_variable` and use it everywhere. Or you could make it the default adversarial target by using `set_default_value`.
#
#
# ### Additional Initializer information
#
# - For more information on how default values work, see the [default values](./default_values.md) section.
# - For more information on how initializers work, see the [initializers](./pyrit_initializer.ipynb) section
