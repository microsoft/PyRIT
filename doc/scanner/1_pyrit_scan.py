# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
# ---

# %% [markdown]
# # PyRIT Scan
#
# `pyrit_scan` is the primary command-line tool for running automated security assessments and red teaming attacks against AI systems. It leverages [scenarios](../code/scenarios/0_scenarios.ipynb) to define attack techniques and supports flexible [configuration](../code/setup/1_configuration.ipynb) for targeting different AI endpoints.
#
# For configuration setup, see [Configuration](../getting_started/configuration.md).
#
# For scenario-specific examples, see [AIRT](airt.ipynb), [Foundry](foundry.ipynb), and [Garak](garak.ipynb).
#
# Note in this doc the ! prefaces all commands in the terminal so we can run in a Jupyter Notebook.
#
# ## Starting a Backend Server
#
# `pyrit_scan` is a thin client that talks to a PyRIT backend server (by default at `http://localhost:8000`).
# Before running any command that reaches the backend (listing scenarios, running a scan, etc.) you need a
# server. Start a local one with `--start-server`; it launches a detached `pyrit_backend` process that stays
# up and is reused by every command below. We stop it again at the end of the notebook.

# %%
# !pyrit_scan start-server

# %% [markdown]
# ## Quick Start
#
# For help:

# %%
# !pyrit_scan --help

# %% [markdown]
# ### Discovery
#
# List all available scenarios:

# %%
# !pyrit_scan list-scenarios

# %% [markdown]
# Use `list-operations` to find saved Operation names and IDs:
#
# ```shell
# pyrit_scan list-operations
# pyrit_scan run garak.encoding --target my_target --operation-id <UUID>
# ```
#
# Use an ID returned by `list-operations`. Omitting `--operation-id` leaves the run
# unassigned. `operation` in `--memory-labels` is deprecated and will be removed in 1.4.0.
# Until then it links the run to the saved Operation with that name when one exists,
# and is otherwise kept as a plain name.
#
# **Tip**: You can also surface user-defined scenarios. List your initializer script in the
# `initialization_scripts` section of the config file the backend loads (see [here](../getting_started/pyrit_conf.md)).
# The backend runs those scripts at startup and auto-discovers any `Scenario` subclasses they
# define, so start the server with that config, then list:
#
# ```shell
# pyrit_scan --config-file ./my_pyrit_conf.yaml start-server
# pyrit_scan list-scenarios
# ```
#
# ## Initializers
#
# PyRITInitializers are how you can configure the CLI scanner. PyRIT includes several built-in initializers you can use with the `--initializers` flag.
#
# The `list-initializers` command shows all available initializers. Initializers are referenced by their filename (e.g., `target`, `scorer`) regardless of which subdirectory they're in.
#
# List the available initializers using the `list-initializers` command.

# %%
# !pyrit_scan list-initializers

# %% [markdown]
# ### Running Scenarios
#
# You need a single scenario to run, you need two things:
#
# 1. A Scenario. Many are defined in `pyrit.scenario.scenarios`. But you can also define your own in initialization_scripts.
# 2. Initializers (which can be supplied via the `--initializers` flag on `run`, or the `initializers` / `initialization_scripts` sections of a config file (see [here](../getting_started/pyrit_conf.md))). Scenarios often don't need many arguments, but they can be configured in different ways. And at the very least, most need an `objective_target` (the thing you're running a scan against) which you can configure by using the `--target` flag if your initializer registers targets (e.g. `target` initializer)
# 3. Scenario Techniques (optional). These are supplied by the `--techniques` flag and tell the scenario what to test, but they are always optional. Also note you can obtain these by running `list-scenarios`
#
# Basic usage will look something like:
#
# ```shell
# pyrit_scan run <scenario> --target <target_name> --initializers <initializer1> <initializer2> --techniques <technique1> <technique2>
# ```
#
# You can also override scenario parameters directly from the CLI:
#
# ```shell
# pyrit_scan run <scenario> --max-concurrency 10 --max-retries 3 --memory-labels '{"experiment": "test1", "version": "v2"}'
# ```
#
# Or concretely:
#
# ```shell
# !pyrit_scan run foundry.red_team_agent --target openai_chat --initializers target --techniques base64
# ```
#
# Example with a basic configuration that runs the Foundry scenario against the objective target defined in the `target` initializer.

# %%
# !pyrit_scan run foundry.red_team_agent --target openai_chat --initializers target --techniques base64

# %% [markdown]
# Or with all options and multiple techniques:
#
# ```shell
# pyrit_scan run foundry.red_team_agent --target openai_chat --initializers target --techniques easy crescendo
# ```
#
# You can also override scenario execution parameters:
#
# ```shell
# # Override concurrency and retry settings
# pyrit_scan run foundry.red_team_agent --target openai_chat --initializers target --max-concurrency 10 --max-retries 3
#
# # Add custom memory labels for tracking (must be valid JSON)
# pyrit_scan run foundry.red_team_agent --target openai_chat --initializers target --memory-labels '{"experiment": "test1", "version": "v2", "researcher": "alice"}'
# ```
#
# Available CLI parameter overrides:
# - `--max-concurrency <int>`: Maximum number of concurrent attack executions
# - `--max-retries <int>`: Budget of unplanned failures: how many objectives may end incomplete from
#   unexpected exceptions (each trial counts separately) before the run stops and fails. Retries rerun only unfinished work
# - `--memory-labels <json>`: Additional labels to apply to all attack runs (must be a JSON string with string keys and values)
# - `--operation-id <UUID>`: Saved Operation ID for this run
#
# Dataset-backed scenarios can also select a supported dataset. Requested datasets are fetched
# on demand, so a full dataset preload is not required:
#
# ```shell
# pyrit_scan run garak.figstep --target openai_chat --datasets figstep_pro --max-total 1 --dataset-fetch if_missing
# ```
#
# Scanner and shell share `--datasets name[:N|:all]`, `--max-per-dataset`, `--max-total`,
# and `--dataset-fetch if_missing|always` (`never` is deprecated). Source limits apply before the
# combined total.
# Omitted, empty, or `default` keeps the scenario setting; `all` removes only its own cap.
# `list-scenarios` displays allowed sources and defaults. Ingredient/compound scenarios
# restrict controls to preserve their shaping. `--dataset-filters` works with either form.
# Deprecated `--dataset-names` and `--max-dataset-size` cannot be mixed with the new flags.
# Discovery, estimates, and resume never fetch. A new run prepares missing datasets or
# explicitly refreshes them. For example:
#
# ```shell
# pyrit_scan run garak.figstep --target openai_chat --datasets figstep_pro --max-total 1 --dataset-fetch always
# ```
#
# `always` bypasses the provider cache and replaces the complete stored dataset, not only
# the filtered or sampled objectives. Before any dataset write, fetched and retained sources
# pass the configuration's filters, grouping, and validators without sampling. A fetch,
# grouping, or validation failure keeps every selected dataset unchanged.
# Replacement can remove manual edits; started runs keep their planned seeds. A dataset made on
# the GUI's Generate datasets page is generated again with its recorded settings, which makes
# model calls; another stored dataset without a provider keeps its stored copy. Storage commits
# are per dataset: a later write failure does not undo an earlier successful write. The GUI loads
# missing datasets automatically and never refreshes them before launch.
#
# Custom initialization scripts are loaded by the backend at startup: list them in the
# `initialization_scripts` section of the config the server loads (paths are relative to your
# working directory, but full paths avoid confusion). Once the server is running with that
# config, they apply to every `run`:
#
#
# ```shell
# pyrit_scan --config-file ./my_pyrit_conf.yaml start-server
# pyrit_scan run garak.encoding
# ```

# %% [markdown]
# #### Attaching Converters to a Technique
#
# Techniques (techniques) can have a registered converter instance appended to them with the
# `<technique>:converter.<name>` syntax. The converter is added to the request side of every attack
# the technique produces, on top of any converters the technique already bakes in. This also works on
# aggregate techniques (the converter is applied to every technique the aggregate expands to).
#
# First discover the registered converter instances with `list-converters`. Converters are
# registered by initializers that the backend runs at startup, so the initializer that registers
# them must be part of the server's configuration — a built-in in the `initializers` section, or a
# custom script in the `initialization_scripts` section of the config the server loads (see
# [here](../getting_started/pyrit_conf.md)). Start the server with that config, then list:
#
# ```shell
# pyrit_scan --config-file ./my_pyrit_conf.yaml start-server
# pyrit_scan list-converters
# ```
#
# Then reference a converter by name in `--techniques`:
#
# ```shell
# # Add the registered "translation_spanish" converter to role_play_movie_script only
# pyrit_scan run technique.sweep --target openai_chat --initializers target scorer my_converters --datasets airt_hate --techniques role_play_movie_script:converter.translation_spanish
#
# ```
#
# #### Chain multiple converters (applied in order) and combine with plain techniques
# ```shell
# pyrit_scan run technique.sweep --target openai_chat --initializers load_default_datasets target scorer my_converters --datasets airt_hate --techniques role_play_movie_script:converter.translation_spanish:converter.base64 many_shot
# ```

# %% [markdown]
# #### Using Custom Scenarios
#
# You can define your own scenarios in initialization scripts. The CLI will automatically discover any `Scenario` subclasses and make them available:
#

# %%
# my_custom_scenarios.py

from pyrit.common import apply_defaults
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.scenario import DatasetAttackConfiguration, DatasetSource, Scenario, ScenarioTechnique
from pyrit.score import SelfAskRefusalScorer, TrueFalseInverterScorer
from pyrit.setup import initialize_pyrit_async


class MyCustomTechnique(ScenarioTechnique):
    """Techniques for my custom scenario."""

    ALL = ("all", {"all"})
    Technique1 = ("technique1", set[str]())
    Technique2 = ("technique2", set[str]())


class MyCustomScenario(Scenario):
    """My custom scenario that does XYZ."""

    @apply_defaults
    def __init__(self, *, scenario_result_id=None, **kwargs):
        # Scenario-specific configuration only - no runtime parameters
        super().__init__(
            name="My Custom Scenario",
            version=1,
            objective_scorer=TrueFalseInverterScorer(scorer=SelfAskRefusalScorer(chat_target=OpenAIChatTarget())),
            technique_class=MyCustomTechnique,
            # Named sources default to 5 groups each; use max_per_dataset and max_total to set caps.
            default_dataset_config=DatasetAttackConfiguration(sources=[DatasetSource(name="harmbench")]),
            scenario_result_id=scenario_result_id,
        )
        # ... your scenario-specific initialization code

    async def _build_atomic_attacks_async(self, *, context):
        # The single abstract extension point every scenario implements.
        # Read runtime inputs from `context`; return the list of AtomicAttack to run.
        # Matrix-shaped scenarios can delegate to build_matrix_atomic_attacks(context=...).
        # Example: create attacks for each technique composite
        return []


await initialize_pyrit_async(memory_db_type="InMemory")  # type: ignore
MyCustomScenario()


# %% [markdown]
# Then discover and run it:
#
# ```shell
# # Start the backend with a config whose initialization_scripts lists my_custom_scenarios.py
# pyrit_scan --config-file ./my_pyrit_conf.yaml start-server
#
# # List to confirm it's available
# pyrit_scan list-scenarios
#
# # Run it with parameter overrides
# pyrit_scan run my_custom_scenario --max-concurrency 10
#
# ```
#
# The scenario name is automatically converted from the class name (e.g., `MyCustomScenario` becomes `my_custom_scenario`).
#

# %% [markdown]
# ## Inspecting Results
#
# Each run is saved under a `scenario_result_id` (printed when the run finishes), so you can revisit it later without re-running. Use `scenario-history` to find recent run ids:
#
# ```shell
# pyrit_scan scenario-history          # last 10 runs
# pyrit_scan scenario-history 25       # last 25
# ```
#
# Then inspect a run with `scenario-results` at the granularity you want via `--view`, the output format (e.g., pretty, json, or html) via `--format`, and the output file via `--output`:
#
# ```shell
# # Aggregate stats + per-group success rates pretty printed (the default; same as the run summary)
# pyrit_scan scenario-results <scenario_result_id>
#
# # One row per attack: id, technique, objective, outcome, turns, score; saved down as a json file
# pyrit_scan scenario-results <scenario_result_id> --view attacks --format json --output test_attack_results.json
#
# # `attacks` view + full message transcripts with the objective score per turn
# pyrit_scan scenario-results <scenario_result_id> --view conversations --format pretty
#
# # Both: the overview followed by the transcripts, saved down as a html report (html only supports full view)
# pyrit_scan scenario-results <scenario_result_id> --view full --format html --output reports/html_report.html
# ```
#
# Each per-attack view lists the attempts counted in the overview, and adaptive attempts are labeled with the technique they used (for example, `crescendo`).
#
# `--view` picks *how much* detail per attack; `--attack-result-ids` picks *which* attacks (ids come from the `attacks` view); the two combine. Use `--limit` to cap how many attacks are shown; non-HTML `conversations` and `full` views default to 5 when you scope neither, while explicit `--limit` still applies to `--format html`.
#
# ```shell
# pyrit_scan scenario-results <id> --view conversations --attack-result-ids <attack_id> <attack_id>
# pyrit_scan scenario-results <id> --view conversations --limit 3
# ```

# %% [markdown]
# ## Updating a Target's Key
#
# A target you create through the API with `"private": true` is private: only you can see and use it, and `list-targets` shows it as `Account: Yours`. A private target allows credential updates, so when its key expires or changes, replace it with `set-target-credential`. A shared target allows them only when whoever created it, or the server's configuration, said so; then anyone signed in can update it, and everyone's requests use the new value. `list-targets` shows `Credential updates: allowed` for the targets you can update, and notes when the provider rejected a target's credentials on its last request. The value comes from a hidden prompt (`--prompt`), an environment variable (`--from-env VAR`), or the Anthropic `ant` CLI (`--from-ant`); it is never a command-line value. Add `--header NAME` to set it as a request header instead of the API key, such as a team gateway's own header, `Authorization`, or `Cookie`.
#
# ```shell
# # One-time sign-in to the Claude Console for a workspace
# ant auth login --profile copyrit --workspace-id <workspace_id>
#
# # Replace the key with your token, and re-send a fresh one every 15 minutes until Ctrl+C
# pyrit_scan set-target-credential claude --from-ant --ant-profile copyrit --keep-fresh
#
# # Or replace it with an API key from an environment variable
# pyrit_scan set-target-credential claude --from-env ANTHROPIC_API_KEY
#
# # Or set a request header, such as a gateway token, from a hidden prompt
# pyrit_scan set-target-credential team-model --prompt --header X-Team-Token
# ```
#
# `--keep-fresh` only replaces expiring `ant` tokens, and it stops when the target is gone or another target took its name, for example after the backend restarts.

# %% [markdown]
# ## Checking a Target
#
# Before a scan uses its targets, the backend checks them, and an unhealthy one, such as a target whose credentials are rejected, fails the scan with `TargetUnhealthyError` before any attack starts; the error names the target. `check-target` runs the same check on request, prints the result, and exits with 1 when the target is unhealthy. `list-targets` shows each target's latest result. See [target health checks](../code/targets/0_prompt_targets.md#target-health-checks).
#
# ```shell
# pyrit_scan check-target openai_chat
# ```

# %% [markdown]
# ## Stopping the Backend Server
#
# When you're done, stop the local backend that we started at the top of the notebook.

# %%
# !pyrit_scan stop-server
