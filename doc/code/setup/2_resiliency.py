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
# 3. High-level/Scenario-Level Retries: The scenario owns everything else, including unknown exceptions. If you are sending thousands of prompts, this can happen! `max_retries` sets how many unplanned failures a run absorbs, and the scenario retries only the work that didn't finish. By default, a failed attack doesn't stop the scenario's other attacks (`error_policy`).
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
# ## 3. Scenario-Level Retries: High-Level Workflow Resiliency
#
# ### What is Scenario-Level Retry?
#
# Scenario-level retry is the **highest-level** retry mechanism in PyRIT. The scenario owns every failure the lower levels don't handle, including unknown exceptions. The `max_retries` parameter is the run's **budget of unplanned failures**: each objective that ends incomplete because of an unexpected exception or a returned `ERROR` result uses one retry. Each trial counts separately: with `trials_per_objective=2`, an objective that errors in both trials uses two.
#
# But also note, if you rerun the same scenario manually, that follows the same logic and is always an option.
#
# ### Key Features
#
# - **Keeps going past failures**: An incomplete objective doesn't stop the run. The scenario keeps starting its other atomic attacks, then comes back to the unfinished work.
# - **Never repeats finished work**: A retry reruns only incomplete objectives and, within a compound attack (one that tries several attacks in turn), only the children that didn't finish, with the exceptions below.
# - **Broad exception handling**: Catches any exception during scenario execution (network issues, target failures, scoring errors, etc.)
# - **Stops early for a broken target**: No new atomic attack starts while the failures look like a broken target, as described under [Choosing an error policy](#choosing-an-error-policy).
# - **Gives up when the budget runs out**: Once the unplanned failures exceed `max_retries`, the run fails without another pass. Everything already stored stays resumable.
# - **Progress tracking**: The `number_tries` field in `ScenarioResult` counts the execution passes started for the run, across retries and resumes
#
# ### How It Works
#
# When you call `ScenarioRunner(scenario).run_async()`, PyRIT:
#
# 1. **First pass**: Runs the atomic attacks. An objective that raises an unexpected exception or returns an `ERROR` result ends incomplete and uses one retry; the other atomic attacks still run.
# 2. **Next pass**: If the pass finished with incomplete objectives, PyRIT queries memory for finished work and runs a new pass with only the incomplete objectives.
# 3. **Inside a compound attack**: Only the children that didn't finish run again; the stored results of the others are reused. A compound attack nested in another, one with a compound child, or a decomposition reruns every child.
# 4. **Repeat or give up**: Passes continue until every objective completes, the unplanned failures exceed `max_retries`, or several atomic attacks fail in a retry and none gets a result. In the last two cases, the run fails.
#
# An exception that an atomic attack raises itself also stops the pass and uses one retry, and cancellation stops the run right away.
#
# ### Example: Basic Scenario with Retries

# %%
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

# Create a scenario with retry configuration
scenario = RedTeamAgent()

scenario.set_params_from_args(  # type: ignore
    args={
        "objective_target": objective_target,
        "scoring_target": scoring_target,
        "max_concurrency": 5,
        "max_retries": 3,
        "scenario_techniques": [FoundryTechnique.Base64],
    }
)
runner = ScenarioRunner(scenario)
# Execute with automatic retry after exceptions
result = await runner.run_async()  # type: ignore

print(f"Scenario completed after {result.number_tries} attempt(s)")
print(f"Total results: {len(result.attack_results)}")

# %% [markdown]
# ### Target Health Checks
#
# Retries help with transient failures, not with a target that can't be used. Before any atomic attack starts, and again after each failed attempt, the scenario checks the targets it uses, and an unhealthy one, such as a target whose credentials are rejected, fails the run with `TargetUnhealthyError` instead of spending its retries. See [target health checks](../targets/0_prompt_targets.md#target-health-checks).

# %% [markdown]
#
# ### Configuring max_retries
#
# The `max_retries` parameter is the number of **unplanned failures** a run absorbs:
#
# - `max_retries=0` (default): No retries - an incomplete objective fails the run once the pass ends
# - `max_retries=1`: One objective may end incomplete; the scenario finishes its pass and reruns that objective. A second failure fails the run
# - `max_retries=3`: Up to three failures are retried, whether three different objectives or the same objective failing in three passes
#
# Each retry reruns only unfinished work, so a larger budget costs only the work that actually failed.
#
# ### Choosing an error policy
#
# `error_policy` says what a failed atomic attack does to the rest of the run:
#
# - `continue` (default): The other atomic attacks still run, so an error in one technique, dataset, or objective doesn't cost you the rest of the scan.
# - `fail_fast`: No new atomic attack starts once the unplanned failures exceed `max_retries`, which is the first failure when it's 0. Use it for debugging and end-to-end tests.
#
# With `continue`, two patterns still stop a run early, because more attacks would most likely fail too:
#
# - **The target looks broken.** Since the last verdict, at least five atomic attacks failed, and they cover five techniques, five datasets, and five objectives, or all that are left if there are fewer. When a pass ends there, another one starts while the budget lasts.
# - **A retry changes nothing.** Several atomic attacks fail in a retry, and none gets a verdict.
#
# The run then raises `ScenarioNoProgressException`, which says why.
#
# PyRIT goes by where the failures land, not by what the errors say, because a broken technique and a broken target can raise the same error. A broken technique fails with every dataset, and a broken dataset fails with every technique. Only a broken target fails with all of them. So up to four broken techniques, datasets, or objectives never keep the others from running. Once only their attacks are left, the pass ends after a few more failures. A compound attack that fails counts for every technique it tries, even one that couldn't be prepared. To find out soon, the attack that covers most of what is still missing goes next after a failure. The attacks already running finish before the scenario decides, because failures come back sooner than verdicts.
#
# With either policy, a run with incomplete objectives ends `FAILED`, their errors stay in its results, and resuming it reruns only the unfinished work.
#
# ```python
# scenario.set_params_from_args(args={"objective_target": target, "error_policy": "fail_fast"})
# ```
#
# On the command line, pass `--error-policy fail_fast`.
#
# ### When to Use Scenario-Level Retries
#
# Use scenario-level retries when:
#
# - ✅ Running long-duration test campaigns that might encounter transient exceptions
# - ✅ Testing against unreliable targets or networks
# - ✅ You want to ensure comprehensive test coverage despite intermittent issues
# - ✅ You need workflow-level resilience (e.g., partial completion + retry)
#
# Don't use scenario-level retries when:
#
# - ❌ You want immediate failure feedback for debugging (use `max_retries=0` with `error_policy="fail_fast"`)
# - ❌ Testing configurations where retries would mask real issues
# - ❌ Cost-sensitive environments (retries consume additional API calls)

# %% [markdown]
# ### Manual Scenario Resumption
#
# In addition to automatic retries, you can manually resume a scenario by calling the runner's `run_async()` again. PyRIT will automatically pick up where it left off, skipping completed objectives:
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
# **Note:** The scenario configuration (techniques, target type, etc.) must match the original for resumption to work.

# %% [markdown]
# ### Resume from Partial Completion
#
# One of the most powerful features of scenario-level retry is **resumption**. When objectives end incomplete:
#
# 1. **Finished work is saved** to memory as it completes
# 2. **On retry or resume**, PyRIT queries memory to find finished objectives and skips them
# 3. **Within a compound attack**, finished children are reused and only the unfinished ones run (see the exceptions under How It Works)
#
# This is particularly valuable for:
# - Large test suites with hundreds of objectives
# - Expensive API calls where re-execution would be costly
# - Long-running campaigns that might encounter transient infrastructure issues
#
# #### Example Scenario
#
# Imagine a scenario with 100 objectives and `max_retries=3`:
# - The first pass runs all 100 objectives; objective 61 ends incomplete because of a network timeout
# - The pass keeps going, because one failed objective doesn't stop the others
# - The next pass reruns only objective 61
# - No wasted work - the other 99 objectives are never attempted again

# %% [markdown]
# ## Understanding the Retry Hierarchy
#
# The three retry levels nest inside each other:
#
# ### Core Retry Mechanisms
#
# ```
# ┌─────────────────────────────────────────────────────────────┐
# │ Scenario-Level Retry (max_retries)                          │
# │ • Handles ANY exception in the entire workflow              │
# │ • Reruns only unfinished work                               │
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
# 4. **Scenario retry** catches it, counts the objective as incomplete, and later reruns only the unfinished work
# 5. On scenario retry, target/JSON retries get a fresh set of attempts
#
# An error is unfinished work, not a result: it is recorded and linked, but never reported as a failure or counted toward an outcome. A compound attack may move on to its next planned child after one raises; that is progress, not a retry. If its policy is still unmet, the objective is incomplete and the scenario comes back to it.

# %% [markdown]
# ## Best Practices
#
# ### 1. Start Conservative for Scenario retries
#
# For scenarios, begin with `max_retries=0` and `error_policy="fail_fast"` during development to catch issues quickly.
#
# ```python
# # Development: fail fast
# dev_scenario = RedTeamAgent()
# dev_scenario.set_params_from_args(
#     args={"objective_target": target, "max_retries": 0, "error_policy": "fail_fast"}  # Stop at the first failure
# )
#
# # Production: resilient execution
# prod_scenario = RedTeamAgent()
# prod_scenario.set_params_from_args(
#     args={"objective_target": target, "max_retries": 3}  # Absorb up to three unplanned failures
# )
# ```
#
# At the scenario level, remember you are retrying any exception and all low-level retries have already happened. This can be useful since unknown transient exceptions can happen. However, be cautious with this.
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
# # ERROR - Scenario 'Test' failed on attempt 1 ... Retrying unfinished work... (2 retries remaining)
# ```
