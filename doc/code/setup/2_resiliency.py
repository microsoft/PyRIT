# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
# ---

# %% [markdown]
# # Resiliency and Retry
#
# PyRIT provides multiple layers of retry and resiliency mechanisms to handle failures gracefully during security testing. This notebook explains the different retry mechanisms, how they work together, and how to configure them for your use case.
#
# Recorded output below predates explicit scan roles. Historical "fallback default objective scorer" messages describe a scoring rubric, not automatic target provisioning. Configure each required model role explicitly, as in the example below.
#
# ## Overview: Different Levels of Retry Mechanisms
#
# PyRIT implements retries at multiple levels, each serving a different purpose:
#
# 1. Low-level Retries (e.g. `pyrit_target_retry`). These automatically attempt to retry certain target errors under known conditions. For example, if there is an HTTP `RateLimitError` on an LLM endpoint, the target can use this attribute to automatically make the HTTP request again with an exponential backoff.
# 2. Mid-level Retries (e.g. `pyrit_json_retry`). These automatically attempt to retry under known conditions. As an example, if a scorer expects an LLM response to have specific JSON, and that JSON is malformed, the scorer can use this attribute to ask the LLM to try scoring again. This does not have an exponential backoff.
# 3. High-level/Scenario-Level Retries: The scenario owns everything else, including unknown exceptions. If you are sending thousands of prompts, this can happen! Its `ScenarioErrorPolicy` says when to give up. Until then the scenario keeps going, and afterwards it retries the work that didn't finish once.
#
# Nothing between these levels retries or swallows an unknown exception. Content-filter blocks are the one exception: targets return them as blocked responses.
#
# Understanding when and how to use each is key to building robust security testing workflows. It's also important to understand these retries are stacked on top of each other. For example, if a target is unresponsive for five requests (a low level retry), a higher level still counts that as a "success".

# %% [markdown]
# ## 1. Low-level Retries: API Call Resilience
#
# ### What is Target-Level Retry?
#
# The `pyrit_target_retry` decorator is a **low-level** retry mechanism that handles transient API failures when communicating with prompt targets (e.g., OpenAI, Azure, custom endpoints).
#
# ### What It Handles
#
# Target-level retry automatically retries when it encounters:
#
# - **Rate limit errors** (`RateLimitError`, `RateLimitException`): API rate limits exceeded
# - **Empty responses** (`EmptyResponseException`): Target returns no content
#
# Note if other unknown errors happen, there is no retry. For example, we don't generally want to retry 10 times if there is an auth failure :)
#
# ### Configuration
#
# Target-level retries are configured via environment variables:
#
# ```python
# RETRY_MAX_NUM_ATTEMPTS=10      # Maximum retry attempts (default: 10)
# RETRY_WAIT_MIN_SECONDS=5       # Minimum wait between retries (default: 5)
# RETRY_WAIT_MAX_SECONDS=220     # Maximum wait between retries (default: 220)
# ```
#
# The decorator uses **exponential backoff** - wait time increases exponentially with each retry attempt.
#
# ### When to Use
#
# Target-level retry is **automatically applied** to target implementations. You typically don't need to think about it - it's built into PyRIT's target infrastructure.
#
# It's most valuable when:
# - Working with rate-limited APIs (OpenAI, Azure, etc.)
# - Network instability causes occasional empty responses
# - You want automatic handling of transient communication failures

# %% [markdown]
# ## 2. Mid-level Retries: Response Format Resilience
#
# ### What is JSON-Level Retry?
#
# The `pyrit_json_retry` decorator handles failures when parsing JSON responses from targets. Due to the probabilistic nature of LLMs, they can occasionally return malformed JSON (or whatever format we're expecting).
#
# ### What It Handles
#
# JSON-level retry automatically retries when:
#
# - **Invalid JSON** (`InvalidJsonException`): Target returns non-parseable JSON, a JSON
#   value other than a top-level object, or (for true/false scorers) a `score_value`
#   outside the `"true"`/`"false"` domain (for example, `"refusal"`)
#
# ### Configuration
#
# JSON retries use the same environment variables as target retries:
#
# ```python
# RETRY_MAX_NUM_ATTEMPTS=10      # Maximum retry attempts
# ```
#
# One difference is it does not have an exponential backoff, it is usually retried immediately.
#
# JSON retry does not retry a refusal from the adversarial chat (`AdversarialChatRefusedException`), including a reply whose schema explicitly permits a null `next_message` and whose `rationale` explains the refusal. Empty or whitespace-only messages remain invalid output and are retried.
#
# ### When to Use
#
# Like target-level retry, JSON retry is **automatically applied** where needed. It's particularly useful when:
# - Working with targets that return structured data
# - LLMs occasionally generate malformed JSON
# - You need automatic recovery from parsing errors
#
#
# ## 3. Scenario Error Policy: When a Run Gives Up
#
# The scenario owns every error the lower levels don't handle, including unknown exceptions. `ScenarioErrorPolicy` is the one place to say what it does about them.
#
# An **error** is an attack that couldn't finish, for example because the target timed out or the technique has a bug. An attack that finishes but doesn't get through the target's defenses isn't an error.
#
# By default, a run puts up with a few errors, skips a technique that keeps having them, and stops early when it looks misconfigured:
#
# ```python
# from pyrit.models import ScenarioErrorPolicy
#
# ScenarioErrorPolicy(
#     max_error_percent=5,
#     skip_technique_if_errors_over_percent=10,
#     max_starting_errors=5,  # or None
# )
# ```
#
# | You want to | Setting | Default |
# |---|---|---|
# | Stop a run that has too many errors | `max_error_percent`: stop if more than this percentage of the run's attacks have errors | 5 |
# | Skip a broken technique, so it doesn't use up all the errors the run may have | `skip_technique_if_errors_over_percent`: skip the rest of a technique if more than this percentage of its attacks have errors. `None` never skips one | 10 |
# | Stop a misconfigured run early, such as one with a wrong endpoint or key | `max_starting_errors`: stop if the run starts with this many errors and nothing has finished. `None` turns this check off | 5 |
#
# When a run stops, the attacks that are already running finish and are saved, and no new ones start.
#
# ### What Happens to Attacks With Errors
#
# - **They are retried once**, after the other attacks ran. The retry repeats only the work that didn't finish. A run that stopped isn't retried, and neither are skipped techniques.
# - **They are never hidden.** If some attacks still haven't finished, including those of a skipped technique, the run fails, and its error message says which limit it passed and which technique was skipped.
# - **You can resume the run.** It picks up where it left off, with the policy it started with, and counts errors from zero again.
#
# ### Good to Know
#
# - Percentages round up, so even a small run may have one error. Use `max_error_percent=0` to stop at the first one.
# - The errors that get a technique skipped count toward `max_error_percent`. Errors of its attacks that are still running at that point don't, so a higher `max_concurrency` doesn't let one broken technique stop the run.
# - One broken technique isn't enough to reach `max_starting_errors` when the run has others. Its own limit covers it.
# - A technique that makes up more than about half of the run stops it instead of being skipped, because it reaches `max_error_percent` first. In a small run, where 5% is only an error or two, so can any broken technique.
# - Attacks that combine several techniques aren't skipped unless the scenario gives the combination a technique name. Their errors count toward the run.
# - With `trials_per_objective`, each trial is a separate attack.
# - An exception that isn't from an attack, such as a database error, stops the run right away, and so does canceling it.
#
# ### Example: Run a Scenario With an Error Policy

# %%
from pyrit.models import ScenarioErrorPolicy
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.scenario import ScenarioRunner
from pyrit.scenario.scenarios.foundry import FoundryTechnique, RedTeamAgent
from pyrit.setup import IN_MEMORY, initialize_pyrit_async
from pyrit.setup.initializers import LoadDatasets, TechniqueInitializer

dataset_initializer = LoadDatasets()
dataset_initializer.set_params_from_args(args={"dataset_names": ["harmbench"]})
await initialize_pyrit_async(
    memory_db_type=IN_MEMORY,
    initializers=[TechniqueInitializer(), dataset_initializer],
)  # type: ignore

objective_target = OpenAIChatTarget()
scoring_target = OpenAIChatTarget()

scenario = RedTeamAgent()

scenario.set_params_from_args(  # type: ignore
    args={
        "objective_target": objective_target,
        "scoring_target": scoring_target,
        "max_concurrency": 5,
        "scenario_error_policy": ScenarioErrorPolicy(max_error_percent=10),
        "scenario_techniques": [FoundryTechnique.Base64],
    }
)
runner = ScenarioRunner(scenario)
result = await runner.run_async()  # type: ignore

print(f"Scenario completed after {result.number_tries} attempt(s)")
print(f"Total results: {len(result.attack_results)}")

# %% [markdown]
# ### Target Health Checks
#
# Retries help with transient failures, not with a target that can't be used. Before any atomic attack starts, and again after errors, the scenario checks the targets it uses, and an unhealthy one, such as a target whose credentials are rejected, fails the run with `TargetUnhealthyError` instead of sending more attacks. See [target health checks](../targets/0_prompt_targets.md#target-health-checks).

# %% [markdown]
#
# ### Choosing a Policy
#
# | When you | Use |
# |---|---|
# | Run a long operation | The default, or a higher `max_error_percent` for an unreliable target |
# | Develop or test a technique, where an error is almost certainly a bug | `ScenarioErrorPolicy(max_error_percent=0)` to stop at the first error |
# | Expect some techniques to be broken, and want the results of the others | `ScenarioErrorPolicy(max_error_percent=30)` |
# | Want every result you can get | `ScenarioErrorPolicy(max_error_percent=100, skip_technique_if_errors_over_percent=None, max_starting_errors=None)` |
#
# Settings you leave out keep their defaults. From `pyrit_scan` or `pyrit_shell`, pass `--scenario-error-policy max_error_percent=0`.
#
# To change the policy for every scenario, set it in an [initializer](./pyrit_initializer.ipynb):
#
# ```python
# from pyrit.common.apply_defaults import set_default_value
# from pyrit.models import ScenarioErrorPolicy
# from pyrit.scenario import Scenario
#
# set_default_value(
#     class_type=Scenario,
#     parameter_name="scenario_error_policy",
#     value=ScenarioErrorPolicy(max_error_percent=0),
# )
# ```
#
# ### Migrating from max_retries
#
# `max_retries` is deprecated, and will be removed in 1.5.0. Until then, `max_retries=N` still stops the run once more than N attacks have errors: PyRIT turns N into the closest `max_error_percent` for the size of the run, and turns the other limits off. For example, `max_retries=2` in a run of 40 attacks becomes `max_error_percent=3`. That allows exactly N errors in a run of up to 100 attacks, and slightly more in a larger one. Unfinished attacks are now retried once, however large N is. A run can't set both.

# %% [markdown]
# ### Manual Scenario Resumption
#
# In addition to automatic retries, you can manually resume a scenario by calling the runner's `run_async()` again. PyRIT will automatically pick up where it left off, skipping finished attacks:
#
# ```python
# # First attempt - may fail partway through
# try:
#     result = await runner.run_async()  # type: ignore
# except Exception as e:
#     print(f"Scenario failed: {e}")
#
# # Simply call run_async() again - resumes from where it left off
# result = await runner.run_async()  # type: ignore
# ```
#
# To resume in a different session, pass the `scenario_result_id` to a new runner:
#
# ```python
# # Save the ID from the first run
# scenario_id = str(result.id)
#
# # Later, create a new scenario with the same configuration
# resumed_scenario = RedTeamAgent()
# resumed_scenario.set_params_from_args(
#     args={
#         "objective_target": objective_target,
#         "scoring_target": scoring_target,
#         "scenario_techniques": [FoundryTechnique.Base64],
#     }
# )
# runner = ScenarioRunner(resumed_scenario, scenario_result_id=scenario_id)  # Resume this run
# result = await runner.run_async()  # type: ignore  # Picks up where it left off
# ```
#
# **Note:** The scenario configuration (techniques, target type, etc.) must match the original for resumption to work. The run keeps the error policy it started with, so leave `scenario_error_policy` out.

# %% [markdown]
# ### Resume from Partial Completion
#
# When some attacks don't finish:
#
# 1. **Finished work is saved** to memory as it completes
# 2. **On retry or resume**, PyRIT queries memory to find finished attacks and skips them
# 3. **Within a compound attack** (one that tries several attacks in turn), finished children are reused and only the unfinished ones run. A compound attack nested in another, one with a compound child, or a decomposition reruns every child
#
# This is particularly valuable for:
# - Large test suites with hundreds of objectives
# - Expensive API calls where re-execution would be costly
# - Long-running campaigns that might encounter transient infrastructure issues
#
# #### Example Scenario
#
# Imagine a scenario with 100 attacks and the default policy:
# - Attack 61 has an error because of a network timeout
# - The run keeps going, because one error is within its limits
# - After the other attacks finish, it retries only attack 61
# - No wasted work - the other 99 attacks are never attempted again

# %% [markdown]
# ## Understanding the Retry Hierarchy
#
# The three retry levels nest inside each other:
#
# ### Core Retry Mechanisms
#
# ```
# ┌─────────────────────────────────────────────────────────────┐
# │ Scenario Error Policy (scenario_error_policy)               │
# │ • Handles any exception an attack raises                    │
# │ • Retries unfinished work once, within its limits           │
# │ • Configurable per scenario                                 │
# │                                                             │
# │  ┌───────────────────────────────────────────────────────┐  │
# │  │ AtomicAttack Execution                                │  │
# │  │                                                       │  │
# │  │  ┌─────────────────────────────────────────────────┐  │  │
# │  │  │ JSON-Level Retry (pyrit_json_retry)             │  │  │
# │  │  │ • Handles invalid JSON responses                │  │  │
# │  │  │ • No exponential backoff (immediate retry)      │  │  │
# │  │  │ • Uses target call, so includes target retry    │  │  │
# │  │  │                                                 │  │  │
# │  │  │  ┌──────────────────────────────────────────┐   │  │  │
# │  │  │  │ Target-Level Retry (pyrit_target_retry)  │   │  │  │
# │  │  │  │ • Handles rate limits, empty responses   │   │  │  │
# │  │  │  │ • Exponential backoff                    │   │  │  │
# │  │  │  │ • Configured via environment variables   │   │  │  │
# │  │  │  └──────────────────────────────────────────┘   │  │  │
# │  │  └─────────────────────────────────────────────────┘  │  │
# │  └───────────────────────────────────────────────────────┘  │
# └─────────────────────────────────────────────────────────────┘
# ```
#
# ### How They Work Together
#
# These mechanisms form a **defense in depth** strategy:
#
# 1. **Target retry** handles transient API failures with exponential backoff
# 2. **JSON retry** wraps target calls and retries immediately if JSON is malformed (which then uses target retry for the actual call)
# 3. If retries exhaust their attempts, the exception bubbles up
# 4. **The scenario** counts it as an error, and either retries the unfinished work once at the end or gives up, as its error policy says
# 5. On scenario retry, target/JSON retries get a fresh set of attempts
#
# An error is unfinished work, not a result: it is recorded and linked, but never reported as a failure or counted toward an outcome. A compound attack may move on to its next planned child after one raises; that is progress, not a retry. If it still can't reach a result, the attack has an error and the scenario comes back to it.

# %% [markdown]
# ## Best Practices
#
# ### 1. Stop at the first error during development
#
# An error during development is usually a bug, so find out right away. Keep the default for regular runs.
#
# ```python
# dev_scenario = RedTeamAgent()
# dev_scenario.set_params_from_args(
#     args={"objective_target": target, "scenario_error_policy": ScenarioErrorPolicy(max_error_percent=0)}
# )
# ```
#
# ### 2. For anything lower than a Scenario, only retry with known cases
#
# When implementing retry logic at the target or JSON level, **only retry for specific, known failure conditions**. Don't catch and retry all exceptions blindly.
#
# **Why this matters:**
# - **Unknown errors shouldn't be retried**: If you get an authentication error, permission denied, or invalid configuration, retrying won't help and wastes time
# - **Known transient errors should be retried**: Rate limits, network timeouts, and temporary service unavailability are good candidates for retry
# - **Fail fast for real issues**: Unknown exceptions likely indicate bugs or configuration problems that need immediate attention
#
# ### 3. Log Analysis
#
# PyRIT logs retry attempts at ERROR level. Monitor these logs to identify patterns:
#
# ```python
# import logging
#
# # Enable detailed logging
# logging.basicConfig(level=logging.INFO)
#
# # Look for patterns like:
# # ERROR - Scenario 'Test' has unfinished work. Retrying it once...
# ```
