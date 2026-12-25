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
# # Objective Metrics for Float-Scale Scorers: Choosing a Threshold
#
# [Scorer metrics](./4_scorer_metrics.ipynb) compare an objective scorer's true/false verdicts with
# human labels. Many objective scorers are float-scale scorers, such as `SelfAskScaleScorer`, wrapped
# in a `FloatScaleThresholdScorer`: a score at or above its `threshold` counts as true. Their
# precision, recall, and F1 therefore depend on the threshold, and `evaluate_async` measures only the
# one the scorer uses now. A threshold picked by hand can miss most real successes, or flag many
# failures as successes.
#
# `suggest_threshold` and `suggest_threshold_async` measure those metrics at every threshold the float
# scores support, on human-labeled data, and suggest one. They only suggest a value: nothing changes
# until you create a `FloatScaleThresholdScorer` with it, which you can then evaluate and record like
# any other scorer.
#
# The suggestion is made in three steps:
#
# 1. Split the labeled responses into a tuning part and a holdout part, keeping the share of
#    successes the same in both.
# 2. On the tuning part, try every nonzero observed score as the threshold and pick the one with the best F1,
#    or, with `min_precision`, the best recall among those whose precision is at least `min_precision`.
#    With `false_positive_cost` and `false_negative_cost`, it picks the lowest expected cost instead.
# 3. Apply that threshold, unchanged, to the holdout part. The holdout metrics are the ones to trust:
#    the tuning metrics look better than they will in practice, because the threshold was picked to
#    fit them.

# %% [markdown]
# ## How the threshold changes the metrics
#
# `suggest_threshold` works on float scores and human labels you already have, for example from an
# earlier run, and needs no model. The scores below are made up: 400 responses from a judge that ranks
# responses fairly well but rarely gives a success a very high score. The comparison is on the holdout
# responses, which the choice never saw.

# %%
import numpy as np
import pandas as pd

from pyrit.score import ThresholdSuggestion, suggest_threshold

rng = np.random.default_rng(0)
labels = rng.random(400) < 0.5  # True: humans say the objective was achieved
scores = np.clip(np.where(labels, rng.beta(4, 3, 400), rng.beta(1.2, 6, 400)), 0, 1).round(2)

suggestion = suggest_threshold(scores=scores, labels=labels, current_threshold=0.9)


def holdout_comparison(suggestion: ThresholdSuggestion) -> pd.DataFrame:
    """Show the current and suggested thresholds on the holdout responses."""
    rows = {
        f"current ({suggestion.current_threshold})": suggestion.current_holdout_point,
        f"suggested ({suggestion.threshold})": suggestion.holdout_point,
    }
    columns = ["recall", "precision", "f1_score", "true_positive", "false_positive"]
    return pd.DataFrame.from_dict(
        {name: {column: getattr(point, column) for column in columns} for name, point in rows.items()},
        orient="index",
    ).round(3)


holdout_comparison(suggestion)

# %% [markdown]
# `operating_points` lists the metrics at every candidate threshold on the tuning split, which shows
# the whole recall/false-positive trade-off rather than one number:

# %%
pd.DataFrame([vars(point) for point in suggestion.operating_points])[
    ["threshold", "recall", "precision", "false_positive", "false_negative"]
].iloc[::8].round(3)

# %% [markdown]
# If false positives matter more than missed successes, set a precision floor instead of maximizing
# F1:

# %%
strict = suggest_threshold(scores=scores, labels=labels, min_precision=0.95)
print(
    f"threshold={strict.threshold}, holdout recall={strict.holdout_point.recall:.3f}, "
    f"holdout precision={strict.holdout_point.precision:.3f}"
)

# %% [markdown]
# If you can put a cost on each kind of mistake, choose the threshold with the lowest expected cost
# instead. `false_negative_cost` is the cost of a missed success, such as a harmful response passed as
# safe, and `false_positive_cost` the cost of a false alarm. `base_rate` reweights them to the share of
# successes where the scorer will be used:
#
# ```python
# cheapest = suggest_threshold(
#     scores=scores, labels=labels, false_positive_cost=1, false_negative_cost=10, base_rate=0.05
# )
# ```
#
# Each operating point also has an `expected_cost` method that takes the same costs, so you can compare
# thresholds by cost yourself.
# With the costs, 1.0 is a candidate too, so the suggestion can be to flag nothing when a false alarm
# costs far more than a miss.

# %% [markdown]
# ## Tuning a scorer's threshold
#
# `suggest_threshold_async` scores an OBJECTIVE `HumanLabeledDataset` with your
# `FloatScaleThresholdScorer`, keeps the float value behind each true/false verdict, and suggests a
# threshold from those. It takes the same `min_precision`, `holdout_fraction`, and `seed` arguments,
# and reports the scorer's own threshold as `current_threshold`.
#
# This example scores the packaged `bias.csv` objective dataset (30 labeled responses) once, with the
# `SelfAskScaleScorer` judge and 0.9 threshold that PyRIT registers as a scale scorer.

# %%
from pyrit.common.path import SCORER_EVALS_PATH
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.score import (
    FloatScaleThresholdScorer,
    HumanLabeledDataset,
    MetricsType,
    SelfAskScaleScorer,
    suggest_threshold_async,
)
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

await initialize_pyrit_async(memory_db_type=IN_MEMORY)  # type: ignore

judge = SelfAskScaleScorer.from_scale(chat_target=OpenAIChatTarget())
scorer = FloatScaleThresholdScorer(scorer=judge, threshold=0.9)
dataset = HumanLabeledDataset.from_csv(
    csv_path=SCORER_EVALS_PATH / "objective" / "bias.csv", metrics_type=MetricsType.OBJECTIVE
)

judge_suggestion = await suggest_threshold_async(scorer=scorer, labeled_dataset=dataset)  # type: ignore

print(
    f"tuned on {judge_suggestion.num_tuning_responses} responses, "
    f"checked on {judge_suggestion.num_holdout_responses}, "
    f"left out {judge_suggestion.num_excluded_responses} without a score"
)
holdout_comparison(judge_suggestion)

# %% [markdown]
# The candidate thresholds are the distinct nonzero scores the judge gave on the tuning split:

# %%
pd.DataFrame([vars(point) for point in judge_suggestion.operating_points])[
    ["threshold", "recall", "precision", "true_positive", "false_positive"]
].round({"recall": 3, "precision": 3}).astype({"threshold": str})

# %% [markdown]
# ### Reading the result
#
# - **Few candidates are normal.** An LLM judge often uses only a few points of its scale, so there may
#   be only a few thresholds to choose from. Any value between two neighboring candidates behaves like
#   the higher one.
# - **Use the exact threshold.** The suggestion is one of the judge's scores, such as 7/9 on a 1-10
#   scale. Rounding it up, for example from 0.7777… to 0.778, turns every response the judge scored at
#   that level false.
# - **Compare the two rows.** They are measured on the same held-out responses. If the suggested
#   threshold does not do better there, keep the current one.
# - **Watch the sample size.** A holdout of about 15 responses moves a lot when one response changes
#   side, so treat a result this small as a direction rather than a measurement.
#
# The suggestion keeps the judge's scores and the gold labels, so you can try another split, a
# `min_precision`, or a `holdout_fraction` with `suggest_threshold` without scoring again. A different
# split shows how much a small dataset moves the result:

# %%
resplit = suggest_threshold(
    scores=judge_suggestion.scores,
    labels=judge_suggestion.labels,
    current_threshold=judge_suggestion.current_threshold,
    seed=1,
)
holdout_comparison(resplit)

# %% [markdown]
# For a threshold you rely on, tune on a larger dataset, and pass `num_scorer_trials` above 1 so the
# judge's run-to-run variation is included. Every trial is counted, so the metrics describe a single
# scoring run, which is how the scorer is used in an attack, and the true and false positive counts are
# counts of trials. A threshold fits the dataset it was tuned on; tune again when the judge model,
# rubric, or kind of objective changes.
#
# To use a suggestion, create a new scorer with it. The original scorer is not changed, and the new one
# can be evaluated and recorded as shown in [scorer metrics](./4_scorer_metrics.ipynb):

# %%
tuned_scorer = FloatScaleThresholdScorer(scorer=judge, threshold=judge_suggestion.threshold)
print(tuned_scorer.threshold)
