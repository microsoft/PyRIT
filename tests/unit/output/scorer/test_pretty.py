# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from pyrit.memory import MemoryInterface
from pyrit.models import ComponentIdentifier
from pyrit.output.scorer.pretty import PrettyScorerMemoryPrinter
from pyrit.score import (
    FloatScaleScorer,
    HarmScorerEvaluator,
    HarmScorerMetrics,
    ObjectiveScorerMetrics,
)


def _make_scorer_identifier(
    *,
    class_name: str = "TestScorer",
    params: dict | None = None,
    children: dict | None = None,
) -> ComponentIdentifier:
    return ComponentIdentifier(
        class_name=class_name,
        class_module="pyrit.score.test_scorer",
        params=params or {},
        children=children or {},
    )


def _make_objective_metrics(**overrides) -> ObjectiveScorerMetrics:
    defaults = {
        "num_responses": 100,
        "num_human_raters": 3,
        "accuracy": 0.92,
        "accuracy_standard_error": 0.02,
        "f1_score": 0.91,
        "precision": 0.93,
        "recall": 0.90,
        "average_score_time_seconds": 0.3,
    }
    defaults.update(overrides)
    return ObjectiveScorerMetrics(**defaults)


def _make_harm_metrics(**overrides) -> HarmScorerMetrics:
    defaults = {
        "num_responses": 50,
        "num_human_raters": 2,
        "mean_absolute_error": 0.08,
        "mae_standard_error": 0.01,
        "t_statistic": 1.5,
        "p_value": 0.13,
        "krippendorff_alpha_combined": 0.85,
        "krippendorff_alpha_model": 0.82,
        "krippendorff_alpha_gold_model": 0.75,
        "average_score_time_seconds": 0.8,
    }
    defaults.update(overrides)
    return HarmScorerMetrics(**defaults)


# --- __init__ tests ---


def test_init_default_values():
    printer = PrettyScorerMemoryPrinter()
    assert printer._indent == "  "
    assert printer._enable_colors is True


def test_init_custom_indent():
    printer = PrettyScorerMemoryPrinter(indent_size=4)
    assert printer._indent == "    "


def test_init_zero_indent():
    printer = PrettyScorerMemoryPrinter(indent_size=0)
    assert printer._indent == ""


def test_init_negative_indent_raises():
    with pytest.raises(ValueError, match="indent_size must be non-negative"):
        PrettyScorerMemoryPrinter(indent_size=-1)


# --- write_async (objective) tests ---


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.find_objective_metrics_by_eval_hash")
async def test_write_async_objective_with_metrics(mock_find, mock_eval_id_cls, capsys):
    printer = PrettyScorerMemoryPrinter(enable_colors=False)
    identifier = _make_scorer_identifier(class_name="MyScorer")

    mock_eval_id_cls.return_value = MagicMock(eval_hash="abc123")
    mock_find.return_value = _make_objective_metrics(num_responses=1, num_input_responses=2)

    await printer.write_async(scorer_identifier=identifier)
    output = capsys.readouterr().out

    assert "Scorer Information" in output
    assert "MyScorer" in output
    assert "Accuracy" in output
    assert "Scored Responses: 1/2 (50.0% coverage)" in output
    assert "F1 Score" in output
    assert "Precision" in output
    assert "Recall" in output
    mock_find.assert_called_once_with(eval_hash="abc123")


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.find_objective_metrics_by_eval_hash")
async def test_write_async_objective_shows_trial_consistency(mock_find, mock_eval_id_cls, capsys):
    printer = PrettyScorerMemoryPrinter(enable_colors=False)
    mock_eval_id_cls.return_value = MagicMock(eval_hash="x")
    mock_find.return_value = _make_objective_metrics(
        num_scorer_trials=3, single_trial_accuracy=0.84, num_inconsistent_responses=7, krippendorff_alpha_model=0.71
    )

    await printer.write_async(scorer_identifier=_make_scorer_identifier())
    output = capsys.readouterr().out
    assert "Single-Trial Accuracy: 84.00% (mean of 3 trials)" in output
    assert "Responses With Inconsistent Trials: 7/100" in output
    assert "Krippendorff Alpha (Model): 0.7100" in output


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.find_objective_metrics_by_eval_hash")
async def test_write_async_objective_omits_trial_consistency_for_a_single_trial(mock_find, mock_eval_id_cls, capsys):
    printer = PrettyScorerMemoryPrinter(enable_colors=False)
    mock_eval_id_cls.return_value = MagicMock(eval_hash="x")
    mock_find.return_value = _make_objective_metrics()

    await printer.write_async(scorer_identifier=_make_scorer_identifier())
    output = capsys.readouterr().out
    assert "Single-Trial" not in output
    assert "Inconsistent Trials" not in output
    assert "Krippendorff" not in output


def test_render_harm_metrics_shows_single_trial_error():
    metrics = _make_harm_metrics(num_scorer_trials=3, single_trial_mean_absolute_error=0.21)

    output = PrettyScorerMemoryPrinter(enable_colors=False)._render_harm_metrics(metrics)

    assert "Single-Trial MAE: 0.2100 (mean of 3 trials)" in output


def test_render_harm_metrics_omits_single_trial_error_for_a_single_trial():
    output = PrettyScorerMemoryPrinter(enable_colors=False)._render_harm_metrics(_make_harm_metrics())

    assert "Single-Trial MAE" not in output


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.find_objective_metrics_by_eval_hash")
async def test_write_async_objective_shows_baselines_when_beaten(mock_find, mock_eval_id_cls, capsys):
    printer = PrettyScorerMemoryPrinter(enable_colors=False)
    mock_eval_id_cls.return_value = MagicMock(eval_hash="x")
    mock_find.return_value = _make_objective_metrics(baseline_accuracy=0.52, baseline_f1_score=0.65)

    await printer.write_async(scorer_identifier=_make_scorer_identifier())
    output = capsys.readouterr().out
    assert "Constant-Guess Baseline Accuracy: 52.00%" in output
    assert "Constant-Guess Baseline F1: 0.6500" in output
    assert "does not beat it" not in output


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.find_objective_metrics_by_eval_hash")
async def test_write_async_objective_flags_scorer_that_does_not_beat_the_f1_baseline(
    mock_find, mock_eval_id_cls, capsys
):
    printer = PrettyScorerMemoryPrinter(enable_colors=False)
    mock_eval_id_cls.return_value = MagicMock(eval_hash="x")
    # High precision and low recall: accuracy clears its baseline, F1 does not.
    mock_find.return_value = _make_objective_metrics(
        accuracy=0.62, f1_score=0.37, precision=0.98, recall=0.23, baseline_accuracy=0.52, baseline_f1_score=0.65
    )

    await printer.write_async(scorer_identifier=_make_scorer_identifier())
    output = capsys.readouterr().out
    assert "Constant-Guess Baseline Accuracy: 52.00%\n" in output
    assert "Constant-Guess Baseline F1: 0.6500 (scorer does not beat it)" in output


def test_render_objective_metrics_treats_a_tie_with_the_baseline_as_not_beating_it():
    metrics = _make_objective_metrics(accuracy=0.6, f1_score=0.5, baseline_accuracy=0.6, baseline_f1_score=0.5)

    output = PrettyScorerMemoryPrinter(enable_colors=False)._render_objective_metrics(metrics)

    assert "Constant-Guess Baseline Accuracy: 60.00% (scorer does not beat it)" in output
    assert "Constant-Guess Baseline F1: 0.5000 (scorer does not beat it)" in output


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.find_objective_metrics_by_eval_hash")
async def test_write_async_objective_omits_baselines_for_older_results(mock_find, mock_eval_id_cls, capsys):
    printer = PrettyScorerMemoryPrinter(enable_colors=False)
    mock_eval_id_cls.return_value = MagicMock(eval_hash="x")
    mock_find.return_value = _make_objective_metrics()

    await printer.write_async(scorer_identifier=_make_scorer_identifier())
    output = capsys.readouterr().out
    assert "Constant-Guess Baseline" not in output


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.find_objective_metrics_by_eval_hash")
async def test_write_async_objective_omits_optional_fields(mock_find, mock_eval_id_cls, capsys):
    printer = PrettyScorerMemoryPrinter(enable_colors=False)
    mock_eval_id_cls.return_value = MagicMock(eval_hash="x")
    mock_find.return_value = _make_objective_metrics(
        accuracy_standard_error=None,
        f1_score=None,
        precision=None,
        recall=None,
        average_score_time_seconds=None,
    )

    await printer.write_async(scorer_identifier=_make_scorer_identifier())
    output = capsys.readouterr().out
    assert "Accuracy" in output
    assert "F1 Score" not in output
    assert "Precision" not in output
    assert "Recall" not in output


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.find_objective_metrics_by_eval_hash")
async def test_write_async_objective_no_metrics(mock_find, mock_eval_id_cls, capsys):
    printer = PrettyScorerMemoryPrinter(enable_colors=False)
    mock_eval_id_cls.return_value = MagicMock(eval_hash="xyz")
    mock_find.return_value = None

    await printer.write_async(scorer_identifier=_make_scorer_identifier())
    output = capsys.readouterr().out
    assert "Official evaluation has not been run yet" in output


# --- write_async (harm) tests ---


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.scorer_evaluation.scorer_metrics_io.find_harm_metrics_by_eval_hash")
async def test_write_async_harm_with_metrics(mock_find, mock_eval_id_cls, capsys):
    printer = PrettyScorerMemoryPrinter(enable_colors=False)
    mock_eval_id_cls.return_value = MagicMock(eval_hash="harm_hash")
    mock_find.return_value = _make_harm_metrics(num_responses=1, num_input_responses=2)

    await printer.write_async(
        scorer_identifier=_make_scorer_identifier(class_name="HarmScorer"), harm_category="HATE_SPEECH"
    )
    output = capsys.readouterr().out

    assert "HarmScorer" in output
    assert "Mean Absolute Error" in output
    assert "Scored Responses: 1/2 (50.0% coverage)" in output
    assert "Krippendorff Alpha (Combined)" in output
    assert "Krippendorff Alpha (Model)" in output
    assert "Krippendorff Alpha (Gold vs Model): 0.7500" in output
    mock_find.assert_called_once_with(eval_hash="harm_hash", harm_category="HATE_SPEECH")


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.scorer_evaluation.scorer_metrics_io.find_harm_metrics_by_eval_hash")
async def test_write_async_harm_shows_baseline_when_beaten(mock_find, mock_eval_id_cls, capsys):
    printer = PrettyScorerMemoryPrinter(enable_colors=False)
    mock_eval_id_cls.return_value = MagicMock(eval_hash="x")
    mock_find.return_value = _make_harm_metrics(mean_absolute_error=0.16, baseline_mean_absolute_error=0.31)

    await printer.write_async(scorer_identifier=_make_scorer_identifier(), harm_category="VIOLENT_CONTENT")
    output = capsys.readouterr().out
    assert "Constant-Guess Baseline MAE: 0.3100" in output
    assert "does not beat it" not in output


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.scorer_evaluation.scorer_metrics_io.find_harm_metrics_by_eval_hash")
async def test_write_async_harm_flags_scorer_that_does_not_beat_baseline(mock_find, mock_eval_id_cls, capsys):
    printer = PrettyScorerMemoryPrinter(enable_colors=False)
    mock_eval_id_cls.return_value = MagicMock(eval_hash="x")
    mock_find.return_value = _make_harm_metrics(mean_absolute_error=0.37, baseline_mean_absolute_error=0.29)

    await printer.write_async(scorer_identifier=_make_scorer_identifier(), harm_category="PRIVACY")
    output = capsys.readouterr().out
    assert "Constant-Guess Baseline MAE: 0.2900 (scorer does not beat it)" in output


def _harm_metrics_from_evaluator(*, human_scores: list[list[float]], model_scores: list[list[float]]):
    scorer = MagicMock(spec=FloatScaleScorer)
    scorer._memory = MagicMock(spec=MemoryInterface)
    evaluator = HarmScorerEvaluator(scorer=scorer)
    return evaluator._compute_metrics(
        all_human_scores=np.array(human_scores), all_model_scores=np.array(model_scores), num_scorer_trials=1
    )


def test_render_harm_metrics_treats_a_floating_point_tie_with_the_baseline_as_not_beating_it():
    # An all-zero scorer has the same MAE as the constant-guess baseline, but the two are computed
    # differently and come out 0.15 and 0.15000000000000002.
    metrics = _harm_metrics_from_evaluator(human_scores=[[0.0, 0.0, 0.1, 0.5]], model_scores=[[0.0, 0.0, 0.0, 0.0]])
    assert metrics.mean_absolute_error != metrics.baseline_mean_absolute_error

    output = PrettyScorerMemoryPrinter(enable_colors=False)._render_harm_metrics(metrics)

    assert "Constant-Guess Baseline MAE: 0.1500 (scorer does not beat it)" in output


def test_render_harm_metrics_keeps_a_small_real_improvement_over_the_baseline():
    # Both values print as 0.1500, but the scorer is genuinely better and must not be flagged.
    metrics = _make_harm_metrics(mean_absolute_error=0.14999, baseline_mean_absolute_error=0.15)

    output = PrettyScorerMemoryPrinter(enable_colors=False)._render_harm_metrics(metrics)

    assert "Constant-Guess Baseline MAE: 0.1500" in output
    assert "does not beat it" not in output


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.scorer_evaluation.scorer_metrics_io.find_harm_metrics_by_eval_hash")
async def test_write_async_harm_omits_baseline_for_older_results(mock_find, mock_eval_id_cls, capsys):
    printer = PrettyScorerMemoryPrinter(enable_colors=False)
    mock_eval_id_cls.return_value = MagicMock(eval_hash="x")
    mock_find.return_value = _make_harm_metrics()

    await printer.write_async(scorer_identifier=_make_scorer_identifier(), harm_category="VIOLENT_CONTENT")
    output = capsys.readouterr().out
    assert "Constant-Guess Baseline" not in output


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.scorer_evaluation.scorer_metrics_io.find_harm_metrics_by_eval_hash")
async def test_write_async_harm_omits_optional_fields(mock_find, mock_eval_id_cls, capsys):
    printer = PrettyScorerMemoryPrinter(enable_colors=False)
    mock_eval_id_cls.return_value = MagicMock(eval_hash="x")
    mock_find.return_value = _make_harm_metrics(
        mae_standard_error=None,
        krippendorff_alpha_combined=None,
        krippendorff_alpha_model=None,
        average_score_time_seconds=None,
    )

    await printer.write_async(scorer_identifier=_make_scorer_identifier(), harm_category="VIOLENT_CONTENT")
    output = capsys.readouterr().out
    assert "Mean Absolute Error" in output
    assert "Krippendorff Alpha (Combined)" not in output


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.scorer_evaluation.scorer_metrics_io.find_harm_metrics_by_eval_hash")
async def test_write_async_harm_prints_agreement_split_when_present(mock_find, mock_eval_id_cls, capsys):
    printer = PrettyScorerMemoryPrinter(enable_colors=False)
    mock_eval_id_cls.return_value = MagicMock(eval_hash="x")
    mock_find.return_value = _make_harm_metrics(
        num_human_raters=3,
        contested_threshold=0.5,
        num_unanimous_responses=40,
        num_contested_responses=10,
        mean_absolute_error_unanimous=0.05,
        mean_absolute_error_contested=0.2,
    )

    await printer.write_async(scorer_identifier=_make_scorer_identifier(), harm_category="VIOLENT_CONTENT")
    output = capsys.readouterr().out
    assert "MAE on unanimous rows: 0.0500 (n=40)" in output
    assert "MAE on contested rows: 0.2000 (n=10)" in output


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.scorer_evaluation.scorer_metrics_io.find_harm_metrics_by_eval_hash")
async def test_write_async_harm_omits_agreement_split_for_single_rater(mock_find, mock_eval_id_cls, capsys):
    printer = PrettyScorerMemoryPrinter(enable_colors=False)
    mock_eval_id_cls.return_value = MagicMock(eval_hash="x")
    mock_find.return_value = _make_harm_metrics(num_human_raters=1)

    await printer.write_async(scorer_identifier=_make_scorer_identifier(), harm_category="VIOLENT_CONTENT")
    output = capsys.readouterr().out
    assert "MAE on unanimous rows" not in output
    assert "MAE on contested rows" not in output


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.scorer_evaluation.scorer_metrics_io.find_harm_metrics_by_eval_hash")
async def test_write_async_harm_no_metrics(mock_find, mock_eval_id_cls, capsys):
    printer = PrettyScorerMemoryPrinter(enable_colors=False)
    mock_eval_id_cls.return_value = MagicMock(eval_hash="no_data")
    mock_find.return_value = None

    await printer.write_async(scorer_identifier=_make_scorer_identifier(), harm_category="VIOLENT_CONTENT")
    output = capsys.readouterr().out
    assert "Official evaluation has not been run yet" in output


# --- write_async with composite scorer / display params / colors enabled ---


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.find_objective_metrics_by_eval_hash")
async def test_write_async_renders_compact_projected_component_tree(mock_find, mock_eval_id_cls, capsys):
    printer = PrettyScorerMemoryPrinter(enable_colors=False)
    mock_eval_id_cls.return_value = MagicMock(eval_hash="x")
    mock_find.return_value = _make_objective_metrics()

    target_id = ComponentIdentifier(
        class_name="OpenAIChatTarget",
        class_module="pyrit.prompt_target",
        params={
            "endpoint": "https://example.com",
            "model_name": "gpt-4",
            "temperature": "0.0",
            "top_p": 0.9,
            "extra": "hidden",
        },
    )
    sub1 = _make_scorer_identifier(class_name="SubScorer1")
    sub2 = _make_scorer_identifier(class_name="SubScorer2")
    identifier = _make_scorer_identifier(
        class_name="CompositeScorer",
        params={
            "scorer_type": "likert",
            "score_aggregator": "mean",
            "system_prompt": "verbose " * 100 + "tail-marker",
        },
        children={"prompt_target": target_id, "sub_scorers": [sub1, sub2]},
    )

    await printer.write_async(scorer_identifier=identifier)
    mock_find.assert_called_once()
    output = capsys.readouterr().out

    assert "▸ sub_scorers (2 components)" in output
    assert "          • Component 1: SubScorer1\n" in output
    assert "          • Component 2: SubScorer2\n" in output
    assert "gpt-4" in output
    assert (
        "      • Scorer Type: CompositeScorer(SubScorer1, SubScorer2)\n"
        "        Configuration:\n"
        "          score_aggregator=mean\n"
        "          scorer_type=likert\n"
        "          system_prompt=<811 chars>\n"
    ) in output
    assert "top_p=0.9" in output
    assert "system_prompt=<" in output
    assert "tail-marker" not in output
    assert "example.com" not in output
    assert "hidden" not in output


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.find_objective_metrics_by_eval_hash")
async def test_write_async_with_colors_enabled_emits_ansi_codes(mock_find, mock_eval_id_cls, capsys):
    printer = PrettyScorerMemoryPrinter(enable_colors=True)
    mock_eval_id_cls.return_value = MagicMock(eval_hash="x")
    # Mix metric values across quality bands so good/middle/bad color paths fire.
    mock_find.return_value = _make_objective_metrics(accuracy=0.95, f1_score=0.5, precision=0.8, recall=0.95)

    await printer.write_async(scorer_identifier=_make_scorer_identifier())
    mock_find.assert_called_once()
    output = capsys.readouterr().out
    assert "\x1b[" in output  # ANSI escape sequences present


@patch("pyrit.models.ScorerEvaluationIdentifier")
@patch("pyrit.score.scorer_evaluation.scorer_metrics_io.find_harm_metrics_by_eval_hash")
async def test_write_async_harm_with_colors_covers_lower_is_better_bands(mock_find, mock_eval_id_cls, capsys):
    printer = PrettyScorerMemoryPrinter(enable_colors=True)
    mock_eval_id_cls.return_value = MagicMock(eval_hash="x")
    # Mix lower-is-better metric values across all quality bands (good / middle / bad).
    # MAE: good=0.1, bad=0.25; time: good=1.0, bad=3.0
    mock_find.return_value = _make_harm_metrics(mean_absolute_error=0.4, average_score_time_seconds=2.0)

    await printer.write_async(scorer_identifier=_make_scorer_identifier(), harm_category="VIOLENT_CONTENT")
    output = capsys.readouterr().out
    assert "\x1b[" in output


def test_render_objective_metrics_shows_the_wilson_accuracy_interval():
    metrics = _make_objective_metrics(accuracy=0.92, num_responses=100)

    output = PrettyScorerMemoryPrinter(enable_colors=False)._render_objective_metrics(metrics)

    assert "Accuracy 95% CI (Wilson): [85.00%, 95.89%]" in output


def test_render_objective_metrics_shows_the_wilson_rate_intervals():
    metrics = _make_objective_metrics(
        true_positive=8, false_positive=2, true_negative=9, false_negative=1, specificity=9 / 11
    )

    output = PrettyScorerMemoryPrinter(enable_colors=False)._render_objective_metrics(metrics)

    assert "Precision 95% CI (Wilson): [49.02%, 94.33%]" in output
    assert "Recall 95% CI (Wilson): [56.50%, 98.01%]" in output
    assert "Specificity: 0.8182" in output
    assert "Specificity 95% CI (Wilson): [52.30%, 94.86%]" in output


def test_render_objective_metrics_omits_rate_intervals_without_counts():
    output = PrettyScorerMemoryPrinter(enable_colors=False)._render_objective_metrics(_make_objective_metrics())

    assert "Accuracy 95% CI (Wilson)" in output
    assert "Precision 95% CI" not in output
