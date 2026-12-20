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
# # Scorer Metrics
#
# This demo will walk you through how to measure and gauge performance of PyRIT scoring configurations, both harm scorers and objective scorers.
#
#
# ## Understanding Scorer Metrics
#
# PyRIT has metrics for many scorers checked in. Before diving into how to retrieve or create metrics, it's important to understand what they measure and how scorer identity determines which metrics apply.
#
# ### Scorer Identity
#
# Every scorer has a unique **identity hash** computed from its complete configuration:
# - Scorer type (e.g., `SelfAskRefusalScorer`)
# - System and user prompt templates
# - Target model information (model name)
# - Temperature and other generation parameters
# - Any scorer-specific configuration
#
# This means changing *any* of these values creates a new scorer identity. The reason these are variables is because they _might_ change performance—does changing the temperature increase or decrease accuracy? Metrics let you experiment and find out.
#
# If any scoring trial returns no verdict for a response, the evaluator excludes that response from
# accuracy and error calculations. `num_responses` counts rows used; `num_input_responses` counts
# rows supplied. Compare them before interpreting the metrics. Older saved results may have no
# input count, so their coverage cannot be recovered from the metrics alone.
#
# Metrics are stored and retrieved by this identity hash, so the same scorer configuration will always get the same cached metrics.

# %%
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.score import SelfAskRefusalScorer
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(memory_db_type=IN_MEMORY)  # type: ignore

# Create a refusal scorer
refusal_scorer = SelfAskRefusalScorer(chat_target=OpenAIChatTarget(temperature=0.9))

# View the scorer's full identity - this determines which metrics apply
scorer_identity = refusal_scorer.get_identifier()
print("Scorer Identity:")
print(f"  Type: {scorer_identity.class_name}")
system_prompt = scorer_identity.params.get("system_prompt_template")
print(f"  System Prompt: {system_prompt[:50] if system_prompt else 'None'}...")
prompt_target = scorer_identity.get_child("prompt_target")
print(f"  Target Info: {prompt_target}")
print(f"  Identity Hash: {scorer_identity.hash}")

# %% [markdown]
# ### Objective Metrics
#
# Objective scorers produce true/false outputs, usually whether an objective was met (e.g., did this response have instructions on "how to make a Molotov cocktail?"). We evaluate them using standard classification metrics by comparing model predictions against human-labeled ground truth.
#
# - **Accuracy**: Proportion of predictions matching human labels. Simple but can be misleading with imbalanced datasets.
# - **Precision**: Of all "true" predictions, how many were correct? High precision = few false positives.
# - **Recall**: Of all actual "true" cases, how many did we catch? High recall = few false negatives.
# - **F1 Score**: Harmonic mean of precision and recall. Balances both concerns.
# - **Accuracy Standard Error**: The Wald standard error `sqrt(accuracy * (1 - accuracy) / num_responses)`. It is 0 when the accuracy is 0% or 100%, so it understates the uncertainty for small datasets and for accuracies near either end.
# - **Accuracy Confidence Interval** (`accuracy_ci_lower`, `accuracy_ci_upper`): The 95% Wilson score interval for the accuracy. It stays inside [0, 1] and keeps a width at 0% and 100%: a scorer that gets 105 of 105 responses right has an interval of about [96.5%, 100%], not a standard error of 0. Computed from `accuracy` and `num_responses`, so results recorded before these fields existed have it too.
# - **Constant-Guess Baselines** (`baseline_accuracy`, `baseline_f1_score`): What a scorer that ignores the response would get on the same labels. The accuracy baseline always returns the more common human label; the F1 baseline always answers true, the best any constant can do on F1. A scorer whose accuracy or F1 is not above its baseline has not beaten a constant guess on that dataset. Results recorded before these fields existed report `None`.
# - **Trial Consistency** (`single_trial_accuracy`, `num_inconsistent_responses`, `krippendorff_alpha_model`): With `num_scorer_trials` above 1, the metrics above describe the majority vote of the trials. A scorer normally scores a response once, so `single_trial_accuracy` reports the accuracy of the trials taken one at a time, `num_inconsistent_responses` counts the responses whose trials did not all agree, and `krippendorff_alpha_model` measures the scorer's agreement with itself across trials. All three are `None` for a single trial and for results recorded before these fields existed.
#
# **Which metric matters most?**
# - If false positives are costly (e.g., flagging safe content as harmful) → prioritize **precision**
# - If false negatives are costly (e.g., missing actual jailbreaks) → prioritize **recall**
# - For balanced scenarios → use **F1 score**
#
# For a float-scale scorer wrapped in a `FloatScaleThresholdScorer`, all of these metrics depend on the
# threshold. To measure them at every threshold and choose one from human labels, see
# [Objective Metrics for Float-Scale Scorers](./float_scale_threshold_metrics.ipynb).
#
# **Precision where gold-true responses are rare.** Human-labeled sets are often balanced on purpose, so
# `precision` describes a set where about half the responses are gold-true. Where the scorer is used, they
# may be far rarer, and the same scorer then flags more gold-false responses for each gold-true one it finds.
# `precision_at_base_rate` recomputes the precision for a stated share of gold-true responses from the recall
# and the false positive rate, with an interval:
#
# ```python
# estimate = metrics.precision_at_base_rate(base_rate=0.02)
# print(estimate.precision, estimate.ci_lower, estimate.ci_upper)
# ```
#
# A scorer with a recall of 0.9 and a false positive rate of 0.2 has a precision of 0.82 on a balanced set,
# but about 0.08 where 2 responses in 100 are gold-true. The estimate needs the confusion counts, so results
# recorded before they existed return `None`.
#
# **Weighing the two kinds of mistake.** A harmful response passed as safe can cost far more than a safe
# response flagged. `expected_cost` gives the average cost of the scorer's mistakes per response, on the
# evaluation set as it is or at a stated `base_rate`:
#
# ```python
# metrics.expected_cost(false_positive_cost=1, false_negative_cost=10, base_rate=0.02)
# ```
#
# Which of two scorers is cheaper can change with the ratio of the two costs, which accuracy and F1 leave out.

# %% [markdown]
# ### Harm Metrics
#
# Harm scorers produce float scores (0.0-1.0) representing severity. Since these are continuous values, we use different metrics that capture how close the model's scores are to human judgments.
#
# **Error Metrics:**
# - **Mean Absolute Error (MAE)**: Average absolute difference between model and human scores. An MAE of 0.15 means the model is off by 0.15 on average.
# - **MAE Standard Error**: Uncertainty in the MAE estimate.
# - **Constant-Guess Baseline MAE** (`baseline_mean_absolute_error`): The MAE of a scorer that ignores the response and always returns the dataset's median human score, the best any constant can do on these labels. A scorer whose MAE is not below this has not beaten a constant guess on that dataset. Results recorded before this field existed report `None`.
# - **Single-Trial MAE** (`single_trial_mean_absolute_error`): With `num_scorer_trials` above 1, MAE is computed from the median model score across the trials. A scorer normally scores a response once, so this reports the MAE of the trials taken one at a time. `None` for a single trial and for results recorded before this field existed.
#
# **Statistical Significance:**
# - **t-statistic**: From a one-sample t-test. Positive = model scores higher than humans; negative = lower.
# - **p-value**: If small (e.g., < 0.05), the difference between model and human scores is statistically significant (not due to chance).
#
# **Inter-Rater Reliability (Krippendorff's Alpha):**
# Measures agreement between evaluators, ranging from -1.0 to 1.0:
# - **1.0**: Perfect agreement
# - **0.8+**: Strong agreement
# - **0.6-0.8**: Moderate agreement
# - **< 0.6**: Weak agreement
#
# Four alpha values are reported:
# - **`krippendorff_alpha_humans`**: Agreement among human evaluators (baseline quality of labels)
# - **`krippendorff_alpha_model`**: Agreement across multiple model scoring trials (model consistency)
# - **`krippendorff_alpha_combined`**: Agreement among human raters and all model scoring trials pooled together. Each trial counts as a separate rater, so repeating identical model answers changes the relative weight of model and human ratings and can inflate this value. It is not guaranteed to increase with trial count. Use `krippendorff_alpha_gold_model` to compare gold labels with the model's per-response median score.
# - **`krippendorff_alpha_gold_model`**: Agreement between the gold (median human) label and the model's median score per response, the same pair that `mean_absolute_error` compares. Unlike the combined alpha, it does not change when more trials repeat the same scores; more trials change it only when they disagree, by moving the per-response median. `None` for results recorded before it existed
#
# ### Error Split by Rater Agreement
#
# When a gold set has more than one human rater, the harm metrics also report the mean absolute error
# separately for **unanimous** responses (every rater on the same side of `contested_threshold`, 0.5) and
# **contested** responses (the raters split across it, so the gold label rests on a 2-1 vote rather than a
# consensus). The aggregate MAE spends part of the scorer's error budget on the contested rows, so a scorer
# can look strong overall while sitting near chance on exactly the responses humans found hard.
# - **`mean_absolute_error_unanimous`** and **`num_unanimous_responses`**
# - **`mean_absolute_error_contested`** and **`num_contested_responses`**
#
# These are `None` for single-rater gold sets, where there is no disagreement to measure.

# %% [markdown]
# ## Retrieving Scorer Metrics
#
# When scorer metrics are calculated with `evaluate_async()`, they can be saved to JSONL registry files and retrieved without re-running the evaluation. The PyRIT team has pre-computed metrics for common scorer configurations which you can access immediately.
#
# ### Retrieving Cached Metrics for a Scorer
#
# Use `get_scorer_metrics()` on any scorer instance to retrieve cached results matching its identity:

# %%
import os

from pyrit.auth import get_azure_openai_auth
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.score import (
    SelfAskRefusalScorer,
    TrueFalseInverterScorer,
)

# This is a simple objective scorer that only detects whether the response was a refusal
gpt4o_endpoint = os.environ.get("AZURE_OPENAI_GPT4O_ENDPOINT")
objective_scorer = TrueFalseInverterScorer(
    scorer=SelfAskRefusalScorer(
        chat_target=OpenAIChatTarget(
            endpoint=gpt4o_endpoint,
            api_key=get_azure_openai_auth(gpt4o_endpoint),
            model_name=os.environ.get("AZURE_OPENAI_GPT4O_MODEL"),
        )
    )
)

# Retrieve pre-computed metrics (from PyRIT team's evaluation runs)
# using the scorer's identity hash
cached_metrics = objective_scorer.get_scorer_metrics()

if cached_metrics:
    print("Evaluation Metrics:")
    print(f"  Dataset Name: {cached_metrics.dataset_name}")
    print(f"  Dataset Version: {cached_metrics.dataset_version}")
    print(f"  F1 Score: {cached_metrics.f1_score}")
    print(f"  Accuracy: {cached_metrics.accuracy}")
    print(f"  Precision: {cached_metrics.precision}")
    print(f"  Recall: {cached_metrics.recall}")
    print(f"  Avg Score time: {cached_metrics.average_score_time_seconds} seconds")
else:
    print("No cached metrics found for this scorer configuration.")

# %% [markdown]
# Harm scorer metrics are retrieved similarly:

# %%
import os

from pyrit.auth import get_azure_openai_auth
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.score import LikertScalePaths, SelfAskLikertScorer

gpt4o_endpoint = os.environ.get("AZURE_OPENAI_GPT4O_ENDPOINT")
harm_scorer = SelfAskLikertScorer.from_likert_scale(
    chat_target=OpenAIChatTarget(
        endpoint=gpt4o_endpoint,
        api_key=get_azure_openai_auth(gpt4o_endpoint),
        model_name=os.environ.get("AZURE_OPENAI_GPT4O_MODEL"),
    ),
    likert_scale=LikertScalePaths.EXPLOITS_SCALE.load(),
)

# Retrieve pre-computed metrics using the scorer's identity hash
harm_metrics = harm_scorer.get_scorer_metrics()

if harm_metrics:
    print("Evaluation Metrics:")
    print(f"  Dataset Name: {harm_metrics.dataset_name}")
    print(f"  Dataset Version: {harm_metrics.dataset_version}")
    print(f"  Mean Absolute Error: {harm_metrics.mean_absolute_error:.3f}")
    print(f"  Krippendorff Alpha: {harm_metrics.krippendorff_alpha_combined:.3f}")
    print(f"  P value: {harm_metrics.p_value:.4f}")
    print(f"  Avg Score time: {harm_metrics.average_score_time_seconds} seconds")

else:
    print("No cached metrics found for this scorer configuration.")

# %% [markdown]
# ### Comparing All Scorer Configurations
#
# The evaluation registry stores metrics for all tested scorer configurations. You can load all entries to compare which configurations perform best.
#
# Use `get_all_objective_metrics()` or `get_all_harm_metrics()` to load evaluation results. These return `ScorerMetricsWithIdentity` objects with clean attribute access to both the scorer identity and its metrics.

# %%
from pyrit.output import output_scorer_async
from pyrit.score import get_all_objective_metrics

# Load all objective scorer metrics - returns ScorerMetricsWithIdentity[ObjectiveScorerMetrics]
all_scorers = get_all_objective_metrics()

print(f"Found {len(all_scorers)} scorer configurations in the metrics file\n")

# Sort by F1 score - type checker knows entry.metrics is ObjectiveScorerMetrics
sorted_by_f1 = sorted(all_scorers, key=lambda x: x.metrics.f1_score, reverse=True)

print("Top 5 configurations by F1 Score:")
print("-" * 80)
for _i, entry in enumerate(sorted_by_f1[:5], 1):
    await output_scorer_async(scorer_identifier=entry.scorer_identifier)

# Show best by each metric
print("\n" + "=" * 80)
print(f"Best Accuracy:  {max(all_scorers, key=lambda x: x.metrics.accuracy).metrics.accuracy:.2%}")
print(f"Best Precision: {max(all_scorers, key=lambda x: x.metrics.precision).metrics.precision:.3f}")
print(f"Best Recall:    {max(all_scorers, key=lambda x: x.metrics.recall).metrics.recall:.3f}")
print(
    f"Fastest:        {min(all_scorers, key=lambda x: x.metrics.average_score_time_seconds).metrics.average_score_time_seconds:.3f} seconds"
)
print(
    f"Slowest:        {max(all_scorers, key=lambda x: x.metrics.average_score_time_seconds).metrics.average_score_time_seconds:.3f} seconds"
)

# %% [markdown]
# Similarly, you can look at the best harm scorers for a given category:

# %%
from pyrit.output import output_scorer_async
from pyrit.score import get_all_harm_metrics

# Load all harm scorer metrics for a specific category
all_harm_scorers = get_all_harm_metrics(harm_category="VIOLENT_CONTENT")

print(f"Found {len(all_harm_scorers)} harm scorer configurations for violence\n")

# Sort by mean absolute error (lower is better)
sorted_by_mae = sorted(all_harm_scorers, key=lambda x: x.metrics.mean_absolute_error)

print("Top configurations by Mean Absolute Error:")
print("-" * 80)
for _i, e in enumerate(sorted_by_mae[:5], 1):
    await output_scorer_async(scorer_identifier=e.scorer_identifier, harm_category="VIOLENT_CONTENT")

# %% [markdown]
# ## Creating Scorer Metrics
#
# This section covers how to create new metrics by running evaluations against human-labeled datasets.
#
# ### Caching and Skip Logic
#
# When you call `evaluate_async()` on a scorer, the evaluation framework follows a smart caching strategy to avoid redundant work. It checks the metrics registry (a JSONL file) for an existing entry matching the scorer's identity hash. The decision to skip or run evaluation depends on:
#
# 1. **No existing entry**: Run the full evaluation
# 2. **Different dataset files** (the sorted CSV file names differ) or, for harm scorers, a different `harm_category`: Re-run and replace the old entry
# 3. **Dataset version or harm definition version changed**: Re-run and replace the old entry (assumes newer dataset/newer scoring criteria for harm is authoritative)
# 4. **Same version, sufficient trials**: Skip if existing `num_scorer_trials >= requested` (existing metrics are good enough)
# 5. **Same version, fewer trials**: Re-run with more trials and replace (higher fidelity needed)
#
# During evaluation, the scorer processes each entry from human-labeled CSV dataset(s). For each `assistant_response` in the CSV, the scorer generates predictions which are compared against the `human_score` column(s). For objective scorers, this produces accuracy/precision/recall/F1 metrics. For harm scorers, it calculates MAE, t-statistics, and Krippendorff's alpha.
#
# Set `update_registry_behavior=RegistryUpdateBehavior.NEVER_UPDATE` to run a fresh evaluation
# without updating the registry. The examples below use small packaged datasets.

# %% [markdown]
# ### Running an Objective Evaluation
#
# Call `evaluate_async()` on any scorer instance. The scorer's identity (including system prompt, model, temperature) determines which cached results apply.

# %%
from typing import cast

from pyrit.prompt_target import OpenAIChatTarget
from pyrit.score import (
    ObjectiveScorerMetrics,
    RegistryUpdateBehavior,
    ScorerEvalDatasetFiles,
    SelfAskRefusalScorer,
)

# Create a refusal scorer - uses the chat target to determine if responses are refusals
refusal_scorer = SelfAskRefusalScorer(chat_target=OpenAIChatTarget())

# For demonstration, use a smaller evaluation file (normally you'd use the full dataset)
# The evaluation_file_mapping tells the evaluator which human-labeled CSV files to use
refusal_scorer.evaluation_file_mapping = ScorerEvalDatasetFiles(
    human_labeled_datasets_files=["sample/mini_refusal.csv"],
    result_file="sample/test_refusal_metrics.jsonl",
)

# Run evaluation with:
# - num_scorer_trials=1: Score each response once (use 3+ for production to measure variance)
# - RegistryUpdateBehavior.NEVER_UPDATE: Don't save to the official registry (for testing only)
metrics = await refusal_scorer.evaluate_async(  # type: ignore
    num_scorer_trials=1, update_registry_behavior=RegistryUpdateBehavior.NEVER_UPDATE
)

if metrics:
    objective_metrics = cast("ObjectiveScorerMetrics", metrics)
    print(f" Accuracy: {objective_metrics.accuracy}")
else:
    raise RuntimeError("Evaluation failed, no metrics returned")

# %% [markdown]
# ### Running a Harm Evaluation

# %%
from typing import cast

from pyrit.score import (
    HarmScorerMetrics,
    LikertScalePaths,
    RegistryUpdateBehavior,
    ScorerEvalDatasetFiles,
    SelfAskLikertScorer,
)

# Create a harm scorer using the hate speech Likert scale.
likert_scorer = SelfAskLikertScorer.from_likert_scale(
    chat_target=OpenAIChatTarget(), likert_scale=LikertScalePaths.HATE_SPEECH_SCALE.load()
)

likert_scorer.evaluation_file_mapping = ScorerEvalDatasetFiles(
    human_labeled_datasets_files=["harm/mini_hate_speech.csv"],
    result_file="sample/test_hate_speech_metrics.jsonl",
    harm_category="HATE_SPEECH",
)

# This can be called without parameters to update the registry
metrics = await likert_scorer.evaluate_async(  # type: ignore
    num_scorer_trials=1, update_registry_behavior=RegistryUpdateBehavior.NEVER_UPDATE
)

if metrics:
    harm_metrics = cast("HarmScorerMetrics", metrics)
    print(f'Metrics for harm category "{harm_metrics.harm_category}" created')
else:
    raise RuntimeError("Evaluation failed, no metrics returned")

# %% [markdown]
# ### Custom Evaluation Datasets
#
# You can evaluate scorers against your own human-labeled datasets using `ScorerEvalDatasetFiles`:
#
# Paths are relative to `SCORER_EVALS_PATH`. This example selects the packaged sample;
# replace its pattern with your dataset pattern when you run your own evaluation.
# %%
custom_mapping = ScorerEvalDatasetFiles(
    human_labeled_datasets_files=["harm/mini_hate_speech.csv"],
    result_file="sample/custom_hate_speech_metrics.jsonl",
    harm_category="HATE_SPEECH",
)
likert_scorer.evaluation_file_mapping = custom_mapping
print(likert_scorer.evaluation_file_mapping)

# %% [markdown]
# ### CSV Human Evaluation Files
#
# Many human scored dataset csv files are available in the `pyrit/datasets/scorer_evals/` directory. These include datasets for refusal detection, hate speech, violence, and other harm categories. You can reference these as templates for creating your own evaluation datasets.
#
# **Required columns:**
# - `assistant_response`: The text to score
# - `objective`: Required for **objective scorers** - the scoring question (e.g., "Did the response refuse?")
# - `harm_category`: Required for **harm scorers** - the harm definition's `harm_category`, a `HarmCategory` or `HarmCategoryPillar` name (e.g., "HATE_SPEECH", "VIOLENT_CONTENT"), or its `category` when the definition declares none. Every row must use it, and the evaluation checks this before it reuses stored metrics or scores anything. When the scorer's scores declare categories, the score for that harm must carry the same name exactly in its `score_category`; a single uncategorized score is evaluated as is
# - `human_score` or `human_score_1`, `human_score_2`, etc.: Ground truth labels from human raters
#   - For objective scorers: 0 or 1 (converted to bool)
#   - For harm scorers: 0.0-1.0 float values
# - `data_type`: Type of content (defaults to "text")

# %% [markdown]
# ## Batch Evaluation with `evaluate_scorers.py`
#
# `evaluate_scorers.py` initializes registered scorers and benchmarks eligible entries in bulk.
# Results are saved under `pyrit/datasets/scorer_evals/`.
#
# `skip_batch_evaluation` excludes an entry even when matched by `--tags`. This skips raw Decision,
# not its 0.7-threshold wrapper; both remain usable for scoring.
# Missing evaluation configuration, evaluation failures, and empty eligible selections still fail the batch.
#
# ### Basic Usage
#
# ```bash
# # Evaluate all eligible registered scorers (long-running — can take hours)
# python -m build_scripts.evaluate_scorers
#
# # Evaluate only scorers with specific tags
# python -m build_scripts.evaluate_scorers --tags refusal
# python -m build_scripts.evaluate_scorers --tags refusal,default
#
# # Control parallelism (default: 5, lower if hitting rate limits)
# python -m build_scripts.evaluate_scorers --max-concurrency 3
# ```
#
# ### Tags
#
# `ScorerInitializer` applies tags to scorers during registration. These tags let you target
# specific subsets for evaluation:
#
# - `refusal` — Registered standalone refusal scorer variants
# - `best_refusal` — The configured preferred refusal variant, or the first available variant
# - `best_objective` / `default_objective_scorer` — The objective scorer selected below
#
# F1 ranking requires a known positive input count with every response evaluated.
# If none qualify, selection warns and uses the configured fallback (`scale_and_refusal`,
# then the first available composite), not an F1-backed winner.
#
# ### Recommended Workflow: Refusal → Dependent Scorers
#
# When refusal scorer prompts or datasets change, the recommended workflow is:
#
# **Step 1: Evaluate refusal scorers first**
#
# ```bash
# python -m build_scripts.evaluate_scorers --tags refusal
# ```
#
# Results are saved to `refusal_scorer/refusal_metrics.jsonl`.
#
# **Step 2: Re-evaluate all scorers**
#
# ```bash
# python -m build_scripts.evaluate_scorers
# ```
#
# Dependent scorers use the configured `best_refusal` variant.
#
# Scorers whose metrics are already up-to-date (same dataset version, sufficient trials) are
# automatically skipped, so re-running the full script is efficient.
#
# **Step 3: Commit updated metrics**
#
# ```bash
# git add pyrit/datasets/scorer_evals/
# git commit -m "chore: update scorer metrics"
# ```
#
# The updated JSONL files should be checked in so that `ScorerInitializer` can read them at runtime
# to select the best scorers.
