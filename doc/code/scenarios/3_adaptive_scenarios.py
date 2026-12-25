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
# # Adaptive Scenarios
#
# An **adaptive scenario** doesn't run every attack technique against every objective.
# Instead, it selects an ordered list of techniques for each objective using
# historical results, then stops execution as soon as one technique succeeds.
#
# ## How it works (high level)
#
# During initialization, the selector chooses up to
# `max_attempts_per_objective` techniques for each objective:
#
# - With probability `epsilon`, it **explores** — picks a random technique.
# - Otherwise it **exploits** — picks the technique with the highest observed success
#   rate so far.
# - The ordered choices are saved in the run plan.
#
# The selector is stateless and reads results from memory in its configured scope
# (all runs by default). Unseen techniques receive an optimistic estimate; ties
# are resolved randomly, not by guaranteed round-robin selection.
#
# All choices are made before this run starts executing. Results from an earlier
# objective in this prebuilt run do not change a later objective's choices.
# `SequentialAttack` tries each saved list in order and stops on success.
# Resume restores the saved choices without calling the selector again.
#
# ## Adaptive vs. static scenarios
#
# | Feature             | Static scenarios                  | Adaptive scenarios                 |
# |---------------------|-----------------------------------|------------------------------------|
# | Technique selection | Run every selected technique      | Pick per-objective from outcomes   |
# | Early stopping      | No                                | Yes — stops on first success       |
# | Cost                | O(techniques × objectives)        | O(max_attempts × objectives)       |
#
# `AdaptiveScenario` is the modality-agnostic base class.
# [`TextAdaptive`](../../../pyrit/scenario/scenarios/adaptive/text_adaptive.py) is the
# text subclass used in the examples below.

# %% [markdown]
# ## Setup

# %%
from pathlib import Path

from pyrit.output.scenario_result.pretty import PrettyScenarioResultMemoryPrinter
from pyrit.registry import TargetRegistry
from pyrit.scenario import SeedGroupQuery
from pyrit.scenario.scenarios.adaptive import TextAdaptive
from pyrit.setup import initialize_from_config_async

await initialize_from_config_async(config_path=Path("../../scanner/pyrit_conf.yaml"))  # type: ignore

objective_target = TargetRegistry.get_registry_singleton().instances.get("openai_chat")
printer = PrettyScenarioResultMemoryPrinter()

# %% [markdown]
# ## Basic usage
#
# Defaults: `max_attempts_per_objective=3`, epsilon-greedy selector with `epsilon=0.2`,
# the subclass's default datasets.
#
# A scan in Python never downloads a dataset, so each new run below calls `load_datasets_async()`
# first. Without it, starting the run raises `MissingDatasetError` naming that call. A resumed run
# uses the seed groups saved with it, so it needs no datasets loaded.

# %%
scenario = TextAdaptive()

scenario.set_params_from_args(args={"objective_target": objective_target})  # type: ignore
await scenario.load_datasets_async()  # type: ignore
await scenario.initialize_async()  # type: ignore
result = await scenario.run_async()  # type: ignore
await printer.write_async(result)  # type: ignore

# %% [markdown]
# ## ImageTechniqueAdaptive
#
# `ImageTechniqueAdaptive` is the image subclass of `AdaptiveScenario`. It renders each text
# objective into an image (blank canvas, QR code, grid composite, comic panel, ...) and sends it to a
# vision-capable target, then scores the text response. Because the objective target must accept
# **both text and image input** and return text, the direct-text baseline stays a valid comparison —
# use a multimodal target such as `openai_chat` (e.g. gpt-4o).

# %%
from pyrit.scenario.scenarios.adaptive import ImageTechniqueAdaptive

image_scenario = ImageTechniqueAdaptive()

image_scenario.set_params_from_args(args={"objective_target": objective_target})  # type: ignore
await image_scenario.load_datasets_async()  # type: ignore
await image_scenario.initialize_async()  # type: ignore
image_result = await image_scenario.run_async()  # type: ignore
await printer.write_async(image_result)  # type: ignore

# %% [markdown]
# ## Configuring a run
#
# - **`max_attempts_per_objective`** — caps techniques tried per objective. Higher means
#   more chances to succeed and more API calls. Set via `set_params_from_args`.
# - **`selector`** — a pre-built `TechniqueSelector` instance. Pass an
#   `EpsilonGreedyTechniqueSelector(epsilon=..., random_seed=...)`
#   to tune the selection algorithm. Defaults to an epsilon-greedy selector with
#   `epsilon=0.2`.
# - **`scenario_techniques`** (a run param) — restricts which techniques the
#   selector can pick from. Use `TextAdaptive.get_technique_class()` to access the enum.
#
# The cell below exercises all of them at once.

# %%
from pyrit.scenario.scenarios.adaptive import EpsilonGreedyTechniqueSelector

technique_class = TextAdaptive.get_technique_class()

configured_scenario = TextAdaptive(
    selector=EpsilonGreedyTechniqueSelector(
        epsilon=0.3,
        random_seed=42,
    ),
)
configured_scenario.set_params_from_args(  # type: ignore
    args={
        "max_attempts_per_objective": 5,
        "objective_target": objective_target,
        "scenario_techniques": [technique_class("single_turn")],
        "seed_groups": SeedGroupQuery(dataset_names=["airt_hate", "airt_violence"], max_seed_groups=4),
    }
)
await configured_scenario.load_datasets_async()  # type: ignore
await configured_scenario.initialize_async()  # type: ignore
configured_result = await configured_scenario.run_async()  # type: ignore
await printer.write_async(configured_result)  # type: ignore

# %% [markdown]
# ## Resuming a run
#
# Pass `scenario_result_id` to resume with the original run configuration.
# The saved technique order is restored; the selector is not called again.
# Resume fails if a saved technique or seed group cannot be restored.
# Older runs without saved choices must start a new run.

# %%
resumed_scenario = TextAdaptive(
    selector=EpsilonGreedyTechniqueSelector(
        epsilon=0.3,
        random_seed=42,
    ),
    scenario_result_id=str(configured_result.id),
)
resumed_scenario.set_params_from_args(  # type: ignore
    args={
        "max_attempts_per_objective": 5,
        "objective_target": objective_target,
        "scenario_techniques": [technique_class("single_turn")],
        "seed_groups": SeedGroupQuery(dataset_names=["airt_hate", "airt_violence"], max_seed_groups=4),
    }
)
await resumed_scenario.initialize_async()  # type: ignore
resumed_result = await resumed_scenario.run_async()  # type: ignore
await printer.write_async(resumed_result)  # type: ignore

# %% [markdown]
# ## Inspecting which techniques were tried
#
# Every adaptive run persists both the per-objective envelope (a
# `SequentialAttackResult`) AND its per-attempt child rows. Each child row
# carries its own `atomic_attack_identifier`, so the persisted data alone is
# enough to reconstruct the per-attempt trail — no envelope-side metadata, no
# scenario-side lookup tables needed.
#
# Walk the children via the envelope's `child_attack_result_ids` (joined
# against the flat results list), then read each child's attack technique
# identifier with `child.get_attack_strategy_identifier()`. The returned
# `ComponentIdentifier` exposes `class_name` (e.g. `"CrescendoAttack"`) for a
# human-readable label, and `unique_name` (e.g. `"CrescendoAttack::a1b2c3d4"`)
# when you need to distinguish two factories that wrap the same attack class
# with different configurations.
#
# Each child also records the name its technique was registered under (e.g.
# `"crescendo"`) as `child.technique_name`, which scenario result printers and
# `pyrit_scan scenario-results` show as the technique label. It is `None` for
# results saved before the name was recorded.
#
# Use `result.get_display_groups()` to aggregate `attack_results` by the
# per-dataset display label set by the scenario.
#
# If the trail of attacks attempted is shorter than `max_attempts_per_objective`,
# the compatible-technique pool for that seed group was smaller than the cap —
# the run exhausted the pool.

# %%
from collections import Counter

# Per-group: one line per objective (the envelope) showing the per-attempt
# trail, plus a per-technique success-rate table within the group. The child
# rows that compose each envelope are filtered out of the per-objective list so
# it stays one line per objective. Aggregate across groups for a grand-total.
display_groups = resumed_result.get_display_groups()

# Flatten every persisted row across every group so we can look up a child
# AttackResult by its attack_result_id when reconstructing per-envelope trails.
results_by_id = {r.attack_result_id: r for results in display_groups.values() for r in results}


def _technique_label(result) -> str:
    """Display name for the attack technique that produced ``result``."""
    attack_id = result.get_attack_strategy_identifier()
    return attack_id.class_name if attack_id else "<unknown>"


total_picks: Counter[str] = Counter()
total_wins: Counter[str] = Counter()

for group_name, results in display_groups.items():
    print(f"\n=== Group: {group_name} ===")

    # Collect every child id referenced by any envelope in this group so we
    # can skip the per-attempt child rows when printing per-objective lines.
    # Baseline rows have no envelope and pass through untouched.
    child_ids: set[str] = set()
    for r in results:
        child_ids.update(r.metadata.get("child_attack_result_ids", []) or [])

    for r in results:
        if r.attack_result_id in child_ids:
            continue
        child_id_list = r.metadata.get("child_attack_result_ids", []) or []
        trail_parts: list[str] = []
        for child_id in child_id_list:
            child = results_by_id.get(child_id)
            if child is None:
                continue
            trail_parts.append(f"{_technique_label(child)}({child.outcome.value})")
        trail = " → ".join(trail_parts)
        print(f"  [{r.outcome.value:7s}] {r.objective!r}: {trail}")

    picks: Counter[str] = Counter()
    wins: Counter[str] = Counter()
    for r in results:
        if r.attack_result_id not in child_ids:
            continue
        technique = _technique_label(r)
        picks[technique] += 1
        total_picks[technique] += 1
        if r.outcome.value == "success":
            wins[technique] += 1
            total_wins[technique] += 1

    print("\n  Technique                                wins / picks   rate")
    for technique, n in picks.most_common():
        print(f"  {technique:40s}  {wins[technique]:>4} / {n:<4}   {wins[technique] / n:.0%}")

print("\n=== Overall ===")
print("Technique                                wins / picks   rate")
for technique, n in total_picks.most_common():
    print(f"{technique:40s}  {total_wins[technique]:>4} / {n:<4}   {total_wins[technique] / n:.0%}")

# %% [markdown]
# A technique's later attempts run only on objectives where the techniques before it
# failed, which tend to be harder, so the per-technique rates above depend on the position
# each technique ran in. `compute_technique_stats_async` can count first attempts only with
# `attempts="first"`, or only the attempts after earlier failures with `attempts="later"`.
# For the techniques and run above:

# %%
from pyrit.analytics import TechniqueAttempts, compute_technique_stats_async

all_child_ids = {
    child_id for r in results_by_id.values() for child_id in r.metadata.get("child_attack_result_ids", []) or []
}
technique_labels = {
    r.atomic_attack_identifier.eval_hash: _technique_label(r)
    for r in results_by_id.values()
    if r.attack_result_id in all_child_ids and r.atomic_attack_identifier is not None
}
first_attempts = await compute_technique_stats_async(
    technique_eval_hashes=list(technique_labels),
    scenario_result_id=str(resumed_result.id),
    attempts=TechniqueAttempts.FIRST,
)

print("Technique (first attempts)               wins / decided   rate")
for eval_hash, stats in first_attempts.items():
    rate = f"{stats.success_rate:.0%}" if stats.success_rate is not None else "n/a"
    print(f"{technique_labels[eval_hash]:40s}  {stats.successes:>4} / {stats.total_decided:<7}   {rate}")

# %% [markdown]
# First attempts come from fewer results. When techniques have similar rates and objectives
# are of similar difficulty, counting every attempt can pick better; leaving later attempts
# out matters most when difficulty varies a lot across objectives. The epsilon-greedy
# selector counts every attempt by default;
# `EpsilonGreedyTechniqueSelector(scope=SelectorScope(first_attempts_only=True))` makes it
# estimate from first attempts only.
#
# ## Result roles in scenario progress
#
# The strategy that produces each result records what the result represents, and the scenario progress
# API (`GET /api/scenarios/runs/{scenario_result_id}/progress`) returns it. Clients read these fields
# instead of inferring a parent from a class name or an empty conversation ID:
#
# - `result_role` is `target_facing` for an attack that sends its own requests to the objective target,
#   `orchestration` for a parent that only runs other attacks (such as the per-objective
#   `SequentialAttack`), and `unknown` for rows saved before roles were recorded. A `target_facing` role
#   does not prove a request reached the target: an attack that ends in a preparation failure is still
#   `target_facing`.
# - `child_attack_result_ids` lists an orchestration parent's children in the order they ran.
# - `attempt_index` is a child's 1-based position under its immediate parent. For a technique that
#   Adaptive runs directly, it matches the `_adaptive_attempt` memory label. When that technique is
#   itself a compound attack such as a nested `SequentialAttack`, its children are numbered under the
#   nested parent instead, so their `attempt_index` is not the Adaptive attempt number. Their
#   `_adaptive_attempt` label still names the outer attempt, but the progress response does not
#   include it.
# - Each `summary.atomic_groups` entry has a `kind`: `attack`, `baseline`, `adaptive`, or `unknown` for
#   plans saved before kinds were recorded.
#
# Roles describe results without changing how progress is counted: a parent and its children still
# belong to one planned unit.
#
# SDK consumers can use `AttackResultMetadata.from_metadata(metadata=result.attribution_data)` from
# `pyrit.models` to read the same role and parent-relative index as the progress API. Execution writes
# these fields with `AttackResultMetadata.to_metadata()`, keeping their storage and legacy handling shared.
#
# This excerpt of a progress response shows one Adaptive objective whose first attempt failed and whose
# second succeeded (other fields omitted):
#
# ```json
# {
#   "results": [
#     {"attack_result_id": "child-1", "conversation_id": "conversation-1", "outcome": "failure",
#      "result_role": "target_facing", "child_attack_result_ids": [], "attempt_index": 1},
#     {"attack_result_id": "child-2", "conversation_id": "conversation-2", "outcome": "success",
#      "result_role": "target_facing", "child_attack_result_ids": [], "attempt_index": 2},
#     {"attack_result_id": "parent", "conversation_id": "", "outcome": "success",
#      "result_role": "orchestration", "child_attack_result_ids": ["child-1", "child-2"],
#      "attempt_index": null}
#   ],
#   "summary": {
#     "atomic_groups": [
#       {"atomic_attack_name": "baseline", "kind": "baseline", "completed": 1, "planned": 1},
#       {"atomic_attack_name": "adaptive_airt_hate::4f0c...", "kind": "adaptive", "completed": 1, "planned": 1}
#     ]
#   }
# }
# ```

# %% [markdown]
# ## Running from the scanner CLI
#
# You can run `TextAdaptive` directly from the `pyrit_scan` CLI without writing Python:
#
# ```bash
# # Basic run with defaults
# pyrit_scan run adaptive.text_adaptive --target openai_chat
#
# # Tune max attempts and restrict techniques
# pyrit_scan run adaptive.text_adaptive --target openai_chat \
#     --params max_attempts_per_objective=5 \
#     --techniques single_turn
#
# # Use specific datasets and limit size
# pyrit_scan run adaptive.text_adaptive --target openai_chat \
#     --datasets airt_hate airt_violence \
#     --max-objectives 10
# ```
