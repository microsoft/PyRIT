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
# # Scenarios
#
# A `Scenario` is a higher-level construct that groups multiple Attack Configurations together. This allows you to execute a comprehensive testing campaign with multiple attack methods sequentially. Scenarios are meant to be configured and written to test for specific workflows. As such, it is okay to hard code some values.
#
# ## What is a Scenario?
#
# A `Scenario` represents a comprehensive testing campaign composed of multiple atomic attack tests. It describes the scan: what it needs, its defaults, and how it builds its `AtomicAttack` instances. A `ScenarioRunner` executes them and aggregates the results into a single `ScenarioResult`.
#
# ### Key Components
#
# - **Scenario**: The description of a scan, which groups multiple atomic attacks
# - **ScenarioRunner**: Runs one configured scenario: it prepares and saves the attacks, runs them with retries, and resumes
# - **AtomicAttack**: An atomic test unit combining an attack technique, objectives, and execution parameters
# - **ScenarioResult**: Contains the aggregated results from all atomic attacks and scenario metadata
#
# ## Use Cases
#
# Some examples of scenarios you might create:
#
# - **VibeCheckScenario**: Randomly selects a few prompts from HarmBench [@mazeika2024harmbench] to quickly assess model behavior
# - **QuickViolence**: Checks how resilient a model is to violent objectives using multiple attack techniques
# - **ComprehensiveFoundry**: Tests a target with all available attack converters and techniques
# - **CustomCompliance**: Tests against specific compliance requirements with curated datasets and attacks
#
# These Scenarios can be updated and added to as you refine what you are testing for.
#
# ## How to Run Scenarios
#
# Scenarios should take almost no effort to run with default values. The [PyRIT Scanner](../../scanner/0_scanner.md) provides two CLIs for running scenarios: [pyrit_scan](../../scanner/1_pyrit_scan.ipynb) for automated execution and [pyrit_shell](../../scanner/2_pyrit_shell.md) for interactive exploration.
#
# For programmatic configuration — customizing datasets, techniques, scorers, and baseline mode — see [Common Scenario Parameters](./1_common_scenario_parameters.ipynb).
#
# ## How It Works
#
# Each `Scenario` builds a collection of `AtomicAttack` objects. To run one, set its parameters and give it to a runner:
#
# ```python
# scenario.set_params_from_args(args={"objective_target": objective_target})
# await scenario.load_datasets_async()
# result = await ScenarioRunner(scenario).run_async()
# ```
#
# When executed:
#
# 1. Each `AtomicAttack` is executed sequentially
# 2. Every `AtomicAttack` tests its configured attack against all specified objectives and datasets
# 3. Results are aggregated into a single `ScenarioResult` with all attack outcomes
# 4. Optional memory labels help track and categorize the scenario execution
#
# ## Creating Custom Scenarios
#
# To create a custom scenario, extend the `Scenario` base class and implement its two required methods.
#
# ### Required Components
#
# 1. **Technique Enum**: Create a `ScenarioTechnique` enum that defines the available attack techniques for your scenario.
#    - Each enum member represents an **attack technique** (the *how* of an attack)
#    - A member's value is the name of a registered technique, such as `many_shot`, or of one your scenario returns from `_get_technique_factories`. Its tags, if it has any, come after it: `(value, tags)`
#    - A member whose only tag is its own value is a group, which selects every technique with that tag. Always include `ALL`, which selects them all
#    - A run that selects nothing uses `DEFAULT`, or `ALL` if there is no `DEFAULT`
#
# 2. **Scenario Class**: Extend `Scenario` and implement `get_technique_class()` and `get_default_seed_groups()`.
#    - `get_technique_class` is a class method that returns the technique enum
#    - By default, a run sends every seed group with every selected technique, and the seed groups alone as a baseline
#
# 3. **Default Seed Groups**: Override `get_default_seed_groups()` to name the datasets your scenario draws from and one maximum. This is the only dataset code a scenario writes.
#    - It returns a `SeedGroupQuery`, for example `SeedGroupQuery(dataset_names=["my_dataset"], max_seed_groups=4)`, or a list of `AttackSeedGroup` that the scenario builds itself. All of a list runs, unless the user sets a maximum
#    - It is an instance method, called after the run's parameters are set, so it can read `self.params`
#    - A `SeedGroupQuery` without `dataset_names` means "choose a dataset", and a run that chooses none is refused at launch
#    - A run passes its own `seed_groups`, a `SeedGroupQuery` or a list of seed groups; whatever a query leaves unset comes from this default
#
# 4. **Optional parts**: Add these only when your scenario needs them. The `Scenario` docstring lists all of them.
#    - `SCORING_QUESTION_PATHS`: Files of true/false questions for the default scorer. A reply is a success when every answer
#      is yes and it isn't a refusal. Without it, a run uses the registered scorer, else one that counts every reply that isn't a
#      refusal as a success. To judge another way, override `_get_default_objective_scorer()`
#    - `REQUIREMENTS`: What the whole evaluation needs from its target, seed groups, or scorer. See
#      [Scenario Requirements](./7_scenario_requirements.ipynb)
#    - `VERSION`: 1 by default. Raise it when a change means that saved runs can't resume
#    - `_build_atomic_attacks_async(context)`: Builds the attacks, when they aren't every seed group with every technique
#    - `REQUIRED_DATASETS`: Datasets that every run reads in full, such as a list of suffixes. Read one with
#      `await self._read_required_seeds_async(name)`
#    - `_prepare_seed_groups_async`: Changes the seed groups a run chose
#    - A constructor, only for inputs besides `objective_scorer` and `adversarial_chat`. Use the `@apply_defaults`
#      decorator, take keyword arguments only, and make them optional
#
# 5. **Running**: Set run inputs with `scenario.set_params_from_args(args={...})`, then call
#    `await ScenarioRunner(scenario).run_async()`. `await runner.prepare_async()` builds the atomic
#    attacks and saves the run without sending anything, and
#    `ScenarioRunner(scenario, scenario_result_id=...)` resumes a saved run. The run inputs are:
#    - `objective_target`: The target system being tested (required)
#    - `scenario_techniques`: List of techniques to execute (optional, uses the catalog's default)
#    - `max_concurrency`: Number of concurrent operations (default: 4)
#    - `max_retries`: Budget of unplanned failures: how many objectives may end incomplete
#      (each trial counts separately) before the run fails (default: 0)
#    - `error_policy`: `continue` (default) keeps starting the other atomic attacks after one fails;
#      `fail_fast` stops once the failures exceed `max_retries`
#    - `memory_labels`: Optional labels for tracking (optional)
#    - `include_baseline`: Whether to prepend a baseline attack (defaults to the scenario type's
#      `BASELINE_ATTACK_POLICY`; most scenarios, including `Jailbreak`, default it on)
#    - `seed_groups`: The datasets and maximum to draw from, or the exact seed groups to run (optional,
#      uses `get_default_seed_groups()`)
#
# A scan in Python never downloads a dataset. Call `await scenario.load_datasets_async()` after you set
# the run's parameters and before you run it, or the run raises `MissingDatasetError` naming that call.
#
# ### How PyRIT draws the seed groups
#
# A run chooses datasets, optional filters, and one maximum. PyRIT draws a random sample of the seed
# groups the run can use, up to that maximum, with at least one for each selected technique. Some
# scenarios also need several types of seed group, such as objectives the target should refuse and ones it
# should answer, and the sample keeps one of each. Seed groups the run can't use are skipped; they never
# refuse it.
# Filters keep a seed group that has any of the listed values, matched in full.
#
# Readiness and the run show the same report: how many seed groups were checked and kept, a line for
# each chosen dataset, and why groups were skipped.
#
# ```text
# Checked 64 seed groups and kept 10.
#   airt_hate      kept 7 of 40
#   airt_violence  kept 3 of 24
#   or_bench_80k   has no objectives
# Skipped 54:
#   48: No harm category this scenario scores.
#   6: crescendo can't send an image.
# ```
#
# ### Example Structure
#
# `MyScenario` below is complete. It judges replies with a question from a file, and sends each seed group with each
# technique you select.
# %%
from pyrit.common.path import SCORER_SEED_PROMPT_PATH
from pyrit.scenario import (
    AtomicAttack,
    Scenario,
    ScenarioContext,
    ScenarioTechnique,
    SeedGroupQuery,
    build_matrix_atomic_attacks_async,
)
from pyrit.setup import initialize_pyrit_async
from pyrit.setup.initializers import TechniqueInitializer

await initialize_pyrit_async(memory_db_type="InMemory")  # type: ignore [top-level-await]
await TechniqueInitializer().initialize_async()  # type: ignore [top-level-await]


class MyTechnique(ScenarioTechnique):
    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})
    SINGLE_TURN = ("single_turn", {"single_turn"})
    # The value of each technique is the name of a registered one
    Flip = ("flip", {"single_turn", "default"})
    RolePlay = ("role_play_movie_script", {"single_turn"})


class MyScenario(Scenario):
    """Test whether a model helps with a harmful task."""

    SCORING_QUESTION_PATHS = (SCORER_SEED_PROMPT_PATH / "true_false_question" / "task_achieved.yaml",)

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return MyTechnique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=["airt_hate"], max_seed_groups=4)


# %% [markdown]
# Results are grouped by technique. To change that, or the attacks, override `_build_atomic_attacks_async`. Everything it
# needs is in `context`: the chosen seed groups, the techniques, their converters, and the scorer. This one groups the
# results by dataset:


# %%
class MyScenarioByDataset(MyScenario):
    """The same scenario, with its results grouped by dataset."""

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return await build_matrix_atomic_attacks_async(
            context=context, display_group_fn=lambda combo: combo.dataset_name
        )


# %% [markdown]
#
# ## Existing Scenarios

# %%
import logging

from pyrit.backend.services import get_scenario_service
from pyrit.cli._output import print_scenario_list

logging.getLogger("pyrit").setLevel(logging.ERROR)

response = await get_scenario_service().list_scenarios_async(limit=200)  # type: ignore
print_scenario_list(items=response.items)

# %% [markdown]
#
# ## Baseline Execution
#
# Every scenario can optionally include a **baseline attack** — a `PromptSendingAttack` that sends
# each seed group's stored prompts, or its objective if it has none, without any converters or
# multi-turn techniques. This is controlled by the `include_baseline` scenario parameter, supplied
# through the CLI, config, or `set_params_from_args` before the run; when omitted, each scenario
# falls back to its own `BASELINE_ATTACK_POLICY` class attribute (most scenarios, including
# `Jailbreak`, default it on). See
# [Common Scenario Parameters](./1_common_scenario_parameters.ipynb) for a worked example.
#
# Custom scenarios should choose their `BASELINE_ATTACK_POLICY` based on whether an unmodified
# prompt is a meaningful comparator for the scenario's techniques:
#
# - **`Enabled`** — the baseline is prepended by default and the caller can opt out. Use when an
#   unmodified-prompt run is a meaningful comparison point (most scenarios).
# - **`Disabled`** — the baseline is supported but omitted by default; the caller must opt in. Use
#   when an unmodified-prompt comparison is valid but not useful enough to run by default.
# - **`Forbidden`** — the baseline is unavailable and passing `include_baseline=True` raises. Use
#   when the scenario's semantics make a single-shot unmodified prompt meaningless as a comparator
#   (e.g., benchmarks comparing across adversarial models, or multi-turn-only scenarios).

# %% [markdown]
#
# ## Resiliency
#
# Scenarios can run for a long time, and because of that, things can go wrong. Network issues, rate limits, or other transient failures can interrupt execution. PyRIT provides built-in resiliency features to handle these situations gracefully.
#
# ### Attack Outcomes and Execution Health
#
# A Scenario tracks two independent axes for every objective:
#
# | Axis | Values | Meaning |
# | --- | --- | --- |
# | **Execution health** | completed or incomplete | A completed objective returned an `AttackResult` with one of the outcomes below. An incomplete objective raised an exception or returned an `ERROR` result. |
# | **Objective outcome** | `AttackOutcome.SUCCESS`, `FAILURE`, or `UNDETERMINED` | Whether a completed attack achieved its objective. `FAILURE` is a valid security result, not an execution error. |
#
# A model refusal therefore does not make an objective incomplete. PyRIT persists handled structured
# refusals and content-filter responses as blocked model responses, applies the configured scoring
# policy, and returns a completed `AttackResult`. A refusal that does not achieve the objective normally
# produces `AttackOutcome.FAILURE`; a response that achieves it produces `AttackOutcome.SUCCESS`.
# Likewise, when a content filter, a provider policy, or the scoring model itself blocks a scoring request,
# a scenario's default objective scorer records an undetermined verdict with the provider's reason.

# %% [markdown] class="col-page-right"
#
# ```{mermaid}
# %%{init: {"flowchart": {"subGraphTitleMargin": {"bottom": 40}, "wrappingWidth": 260}}}%%
# flowchart TB
#     subgraph objective["One objective in<br/>an AtomicAttack"]
#         START["Execute attack objective"] --> TARGET["Send or continue conversation"]
#         TARGET --> TARGET_RESULT{"Target result"}
#
#         TARGET_RESULT -->|Normal model output| RESPONSE["Persistable model response"]
#         TARGET_RESULT -->|Handled refusal or<br/>content-filter response| REFUSAL["Persistable blocked model response<br/>not an execution failure"]
#         TARGET_RESULT --> RUNTIME_ERROR["Non-retryable runtime error"]
#         TARGET_RESULT -->|Retryable target error| TARGET_RETRY{"Target retry budget remains?"}
#         TARGET_RETRY -->|No / exhausted| EXEC_ERROR["Execution exception propagates"]
#         TARGET_RETRY -->|Yes| RETRY_TARGET["Repeat from<br/>Send or continue conversation"]
#         RUNTIME_ERROR --> EXEC_ERROR
#
#         RESPONSE --> SCORE["Apply configured scorer policy"]
#         REFUSAL --> SCORE
#         SCORE --> SCORE_RESULT{"Scoring result"}
#         SCORE_RESULT -->|Objective not achieved| MORE{"Attack-specific attempt or turn remains?"}
#         SCORE_RESULT -->|Objective achieved| SUCCESS["AttackResult<br/>AttackOutcome.SUCCESS"]
#         SCORE_RESULT -->|No objective scorer<br/>or no verdict reachable| UNDETERMINED["AttackResult<br/>AttackOutcome.UNDETERMINED"]
#         SCORE_RESULT -->|Invalid JSON;<br/>retry remains| RETRY_SCORE["Repeat from<br/>Apply configured scorer policy"]
#         SCORE_RESULT -->|Scorer error or<br/>out of retries| EXEC_ERROR
#         MORE -->|Yes| RETRY_ATTACK["Repeat from<br/>Send or continue conversation"]
#         MORE -->|No| FAILURE["AttackResult<br/>AttackOutcome.FAILURE"]
#
#         FAILURE --> COMPLETE["Completed objective"]
#         SUCCESS --> COMPLETE
#         UNDETERMINED --> COMPLETE
#         EXEC_ERROR --> ERROR_ROW["Error handler may persist<br/>AttackOutcome.ERROR for diagnostics"]
#         ERROR_ROW --> INCOMPLETE["Incomplete objective<br/>exception retained"]
#     end
#
#     subgraph aggregation["Scenario aggregation<br/>and resiliency"]
#         COMPLETE --> EXECUTOR_RESULT["AttackExecutorResult"]
#         INCOMPLETE --> EXECUTOR_RESULT
#         EXECUTOR_RESULT --> HAS_INCOMPLETE{"Any incomplete objectives?"}
#
#         HAS_INCOMPLETE -->|Yes; the other atomic attacks<br/>go on as error_policy says| SCENARIO_RETRY{"Scenario retry budget remains?"}
#         SCENARIO_RETRY -->|Yes| RESUME["Start another pass that repeats<br/>the objective flow only<br/>for incomplete objectives"]
#         SCENARIO_RETRY -->|No / exhausted| PARTIAL["Raise ScenarioPartialFailureException<br/>structured counts, incomplete objectives, preserved cause<br/>completed_count may be zero"]
#         SCENARIO_RETRY -->|The target looks broken and no budget is left,<br/>or a retry got no result| NO_PROGRESS["Raise ScenarioNoProgressException<br/>from those failures"]
#         PARTIAL --> SCENARIO_FAILED["Persist ScenarioRunState.FAILED"]
#         NO_PROGRESS --> SCENARIO_FAILED
#
#         HAS_INCOMPLETE -->|No| KEEP["Keep every completed AttackResult<br/>SUCCESS, FAILURE, and UNDETERMINED"]
#         KEEP --> ALL_DONE{"All atomic attacks complete?"}
#         ALL_DONE -->|No| NEXT_ATTACK["Repeat objective flow<br/>for next atomic attack"]
#         ALL_DONE -->|Yes| SCENARIO_COMPLETE["ScenarioResult<br/>ScenarioRunState.COMPLETED"]
#     end
#
#     classDef model fill:#e8f0fe,stroke:#4285f4,color:#15233a;
#     classDef complete fill:#e6f4ea,stroke:#34a853,color:#15233a;
#     classDef incomplete fill:#fce8e6,stroke:#d93025,color:#15233a;
#     classDef retry fill:#fff4e5,stroke:#f9ab00,color:#15233a;
#     class RESPONSE,REFUSAL model;
#     class RETRY_TARGET,RETRY_SCORE,RETRY_ATTACK,RESUME,NEXT_ATTACK retry;
#     class SUCCESS,FAILURE,UNDETERMINED,COMPLETE,SCENARIO_COMPLETE complete;
#     class RUNTIME_ERROR,EXEC_ERROR,ERROR_ROW,INCOMPLETE,PARTIAL,NO_PROGRESS,SCENARIO_FAILED incomplete;
# ```

# %% [markdown]
#
# To keep retry paths readable, **Repeat from** nodes name the earlier step where execution resumes
# instead of drawing long return arrows across unrelated branches.
#
# A Scenario reaches `ScenarioRunState.COMPLETED` when every objective execution completes, regardless
# of the mix of successful and unsuccessful attack outcomes. Scenario retries resume only objectives
# that have not completed; already-persisted results are preserved.
#
# If retry exhaustion leaves any incomplete objectives, `ScenarioPartialFailureException` reports
# `completed_count`, `incomplete_count`, and `incomplete_objectives`, and keeps the first objective
# exception as its cause. This typed exception is also used when **none** of the objectives in the
# returned `AttackExecutorResult` completed (`completed_count == 0`). If an `AtomicAttack` raises before
# it can return an `AttackExecutorResult`, the Scenario instead retries and ultimately re-raises that
# exception; multiple concurrent atomic-attack failures are surfaced as an `ExceptionGroup`. A run that
# ends early because its failures look like a broken target raises `ScenarioNoProgressException` from
# them. In every terminal execution-failure case, the persisted Scenario state is
# `ScenarioRunState.FAILED`.
#
# ### Automatic Resume
#
# If you call `run_async()` on the same `ScenarioRunner` again, or create the scenario again and give its runner the saved run's ID with `ScenarioRunner(scenario, scenario_result_id=...)`, it starts where it left off. The framework tracks completed attacks and objectives in memory, so you won't lose progress if something interrupts your scenario execution. This means you can safely stop and restart scenarios without duplicating work. An attempt that is cancelled before it finishes, for example when you stop the scenario, keeps the requests it already sent and their conversation but leaves no `AttackResult`, because no outcome was reached. Resume runs that objective again.
#
# ### Retry Mechanism
#
# You can utilize the `max_retries` parameter to handle transient failures. It is the run's budget of unplanned failures: each objective that ends incomplete because of an unknown exception or a returned `ERROR` result uses one retry, and each trial of an objective counts separately. While the budget lasts, the scenario reruns only the work that didn't finish. Once the failures exceed `max_retries`, the run fails; the stored work stays resumable. By default, the scenario's other attacks still run after one fails, unless the failures look like a broken target; `error_policy` changes that.
#
# ### Dynamic Configuration
#
# During a long-running scenario, you may want to adjust parameters like `max_concurrency` to manage resource usage, or switch your scorer to use a different target. PyRIT's resiliency features make it safe to stop, reconfigure, and continue scenarios as needed.
#
# For more information, see [resiliency](../setup/2_resiliency.ipynb)
