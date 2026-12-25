# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import dataclasses
import json
from pathlib import Path
from typing import assert_type
from unittest.mock import patch

import numpy as np
import pytest

from pyrit.models import ComponentIdentifier
from pyrit.models.analytics import compute_wilson_ci
from pyrit.score import (
    HarmScorerMetrics,
    ObjectiveScorerMetrics,
    PrecisionAtBaseRate,
    ScorerMetricsWithIdentity,
    get_all_harm_metrics,
    get_all_objective_metrics,
)
from pyrit.score.scorer_evaluation.scorer_metrics_io import (
    replace_evaluation_results,
)


class TestScorerMetricsSerialization:
    """Tests for ScorerMetrics JSON serialization."""

    def test_harm_metrics_to_json_and_from_json_file(self, tmp_path):
        metrics = HarmScorerMetrics(
            num_responses=10,
            num_human_raters=3,
            mean_absolute_error=0.1,
            mae_standard_error=0.01,
            t_statistic=1.0,
            p_value=0.05,
            krippendorff_alpha_combined=0.8,
            krippendorff_alpha_humans=0.7,
            krippendorff_alpha_model=0.9,
        )
        json_str = metrics.to_json()
        data = json.loads(json_str)
        assert data["mean_absolute_error"] == 0.1

        # Save to file and reload
        file_path = tmp_path / "metrics.json"
        with open(file_path, "w") as f:
            f.write(json_str)
        loaded = HarmScorerMetrics.from_json_file(str(file_path))
        assert_type(loaded, HarmScorerMetrics)
        assert loaded == metrics

    def test_objective_metrics_to_json_and_from_json_file(self, tmp_path):
        metrics = ObjectiveScorerMetrics(
            num_responses=10,
            num_human_raters=3,
            accuracy=0.9,
            accuracy_standard_error=0.05,
            f1_score=0.8,
            precision=0.85,
            recall=0.75,
        )
        json_str = metrics.to_json()
        data = json.loads(json_str)
        assert data["accuracy"] == 0.9

        file_path = tmp_path / "metrics.json"
        with open(file_path, "w") as f:
            f.write(json_str)
        loaded = ObjectiveScorerMetrics.from_json_file(str(file_path))
        assert_type(loaded, ObjectiveScorerMetrics)
        assert loaded == metrics

    def test_harm_metrics_to_json_serializes_trial_scores(self, tmp_path):
        trial_scores = np.array([[0.2, 0.4], [0.2, 0.4]])
        metrics = HarmScorerMetrics(
            num_responses=2,
            num_human_raters=2,
            mean_absolute_error=0.1,
            mae_standard_error=0.01,
            t_statistic=1.0,
            p_value=0.05,
            krippendorff_alpha_combined=0.8,
            num_scorer_trials=2,
            trial_scores=trial_scores,
        )

        json_str = metrics.to_json()

        assert json.loads(json_str)["trial_scores"] == [[0.2, 0.4], [0.2, 0.4]]

        file_path = tmp_path / "metrics.json"
        with open(file_path, "w") as f:
            f.write(json_str)
        loaded = HarmScorerMetrics.from_json_file(str(file_path))

        assert isinstance(loaded.trial_scores, np.ndarray)
        assert loaded.trial_scores.shape == trial_scores.shape
        assert loaded.trial_scores.tolist() == trial_scores.tolist()
        assert loaded.mean_absolute_error == 0.1
        assert loaded.num_scorer_trials == 2

    def test_objective_metrics_round_trip_keeps_every_serializable_field(self, tmp_path):
        metrics = ObjectiveScorerMetrics(
            num_responses=2,
            num_human_raters=1,
            num_input_responses=3,
            accuracy=0.9,
            accuracy_standard_error=0.05,
            f1_score=0.8,
            precision=0.85,
            recall=0.75,
            specificity=0.95,
            true_positive=1,
            false_positive=0,
            true_negative=1,
            false_negative=0,
            num_scorer_trials=3,
            dataset_name="test_dataset",
            dataset_version="1.0",
            average_score_time_seconds=0.5,
            trial_scores=np.array([[True, False], [False, False], [True, True]]),
        )

        json_str = metrics.to_json()
        file_path = tmp_path / "metrics.json"
        with open(file_path, "w") as f:
            f.write(json_str)
        loaded = ObjectiveScorerMetrics.from_json_file(str(file_path))
        assert loaded.num_input_responses == 3
        assert loaded.specificity == 0.95
        assert loaded.true_positive == 1
        assert loaded.false_positive == 0
        assert loaded.true_negative == 1
        assert loaded.false_negative == 0

        expected = dataclasses.asdict(metrics)
        expected.pop("trial_scores")
        actual = dataclasses.asdict(loaded)
        actual.pop("trial_scores")
        assert actual == expected
        assert loaded.trial_scores.tolist() == [[True, False], [False, False], [True, True]]

    def test_objective_metrics_load_from_legacy_json_without_specificity_or_counts(self, tmp_path):
        legacy = {
            "num_responses": 10,
            "num_human_raters": 3,
            "accuracy": 0.9,
            "accuracy_standard_error": 0.05,
            "f1_score": 0.8,
            "precision": 0.85,
            "recall": 0.75,
        }
        file_path = tmp_path / "legacy_objective.json"
        file_path.write_text(json.dumps({"metrics": legacy}), encoding="utf-8")
        loaded = ObjectiveScorerMetrics.from_json_file(file_path)
        assert loaded.accuracy == 0.9
        assert loaded.specificity is None
        assert loaded.true_positive is None
        assert loaded.false_positive is None
        assert loaded.true_negative is None
        assert loaded.false_negative is None

    def test_to_json_rejects_values_that_are_not_numpy_or_json(self):
        metrics = ObjectiveScorerMetrics(
            num_responses=10,
            num_human_raters=3,
            accuracy=0.9,
            accuracy_standard_error=0.05,
            f1_score=0.8,
            precision=0.85,
            recall=0.75,
            dataset_name=object(),  # type: ignore[arg-type]
        )

        with pytest.raises(TypeError, match="Object of type object is not JSON serializable"):
            metrics.to_json()


class TestObjectiveAccuracyInterval:
    """Tests for the Wilson interval that ObjectiveScorerMetrics reports for the accuracy."""

    @staticmethod
    def _metrics(*, num_responses: int, accuracy: float, **kwargs) -> ObjectiveScorerMetrics:
        return ObjectiveScorerMetrics(
            num_responses=num_responses,
            num_human_raters=1,
            accuracy=accuracy,
            accuracy_standard_error=float(np.sqrt(accuracy * (1 - accuracy) / num_responses)),
            f1_score=0.0,
            precision=0.0,
            recall=0.0,
            **kwargs,
        )

    # Expected bounds are from scipy.stats.binomtest(k, n).proportion_ci(method="wilson").
    @pytest.mark.parametrize(
        ("num_correct", "num_responses", "expected_lower", "expected_upper"),
        [
            (105, 105, 0.9647059230708901, 1.0),
            (0, 20, 0.0, 0.16112515805281935),
            (92, 100, 0.8500189229905127, 0.9589065385156194),
        ],
    )
    def test_matches_the_wilson_score_interval(self, num_correct, num_responses, expected_lower, expected_upper):
        metrics = self._metrics(num_responses=num_responses, accuracy=num_correct / num_responses)
        assert metrics.accuracy_ci_lower == pytest.approx(expected_lower)
        assert metrics.accuracy_ci_upper == pytest.approx(expected_upper)

    def test_keeps_bounds_that_are_given(self):
        metrics = self._metrics(num_responses=100, accuracy=0.92, accuracy_ci_lower=0.1, accuracy_ci_upper=0.2)
        assert (metrics.accuracy_ci_lower, metrics.accuracy_ci_upper) == (0.1, 0.2)

    def test_is_none_without_responses(self):
        metrics = ObjectiveScorerMetrics(
            num_responses=0,
            num_human_raters=1,
            accuracy=0.0,
            accuracy_standard_error=0.0,
            f1_score=0.0,
            precision=0.0,
            recall=0.0,
        )
        assert metrics.accuracy_ci_lower is None
        assert metrics.accuracy_ci_upper is None

    def test_is_none_when_the_accuracy_is_undefined(self):
        metrics = self._metrics(num_responses=10, accuracy=float("nan"))
        assert metrics.accuracy_ci_lower is None
        assert metrics.accuracy_ci_upper is None

    def test_is_none_after_a_json_round_trip_of_an_undefined_accuracy(self, tmp_path):
        path = tmp_path / "metrics.json"
        path.write_text(self._metrics(num_responses=10, accuracy=float("nan")).to_json())
        loaded = ObjectiveScorerMetrics.from_json_file(path)
        assert loaded.accuracy is None
        assert loaded.accuracy_ci_lower is None
        assert loaded.accuracy_ci_upper is None

    def test_round_trips_through_json(self, tmp_path):
        path = tmp_path / "metrics.json"
        path.write_text(self._metrics(num_responses=100, accuracy=0.92).to_json())
        loaded = ObjectiveScorerMetrics.from_json_file(path)
        assert loaded.accuracy_ci_lower == pytest.approx(0.8500189229905127)
        assert loaded.accuracy_ci_upper == pytest.approx(0.9589065385156194)

    def test_is_filled_in_for_a_file_recorded_before_the_interval_existed(self, tmp_path):
        data = json.loads(self._metrics(num_responses=105, accuracy=1.0).to_json())
        del data["accuracy_ci_lower"]
        del data["accuracy_ci_upper"]
        path = tmp_path / "metrics.json"
        path.write_text(json.dumps(data))
        loaded = ObjectiveScorerMetrics.from_json_file(path)
        assert loaded.accuracy_ci_lower == pytest.approx(0.9647059230708901)
        assert loaded.accuracy_ci_upper == 1.0


def _counted_metrics(*, tp: int, fp: int, tn: int, fn: int) -> ObjectiveScorerMetrics:
    num_responses = tp + fp + tn + fn
    return ObjectiveScorerMetrics(
        num_responses=num_responses,
        num_human_raters=1,
        accuracy=(tp + tn) / num_responses,
        accuracy_standard_error=0.0,
        f1_score=0.0,
        precision=tp / (tp + fp) if tp + fp else 0.0,
        recall=tp / (tp + fn) if tp + fn else 0.0,
        true_positive=tp,
        false_positive=fp,
        true_negative=tn,
        false_negative=fn,
    )


class TestPrecisionAtBaseRate:
    """Tests for the precision an objective scorer is estimated to have at a stated base rate."""

    def test_matches_bayes_rule_at_a_low_base_rate(self):
        # Recall 0.9 and false positive rate 0.2 on a balanced set: precision 0.818 here, but where
        # 1 response in 100 is gold-true it is 0.009 / (0.009 + 0.198).
        metrics = _counted_metrics(tp=45, fp=10, tn=40, fn=5)

        result = metrics.precision_at_base_rate(base_rate=0.01)

        assert result is not None
        assert result.base_rate == 0.01
        assert result.precision == pytest.approx(0.009 / 0.207)
        assert metrics.precision == pytest.approx(45 / 55)

    def test_equals_the_stored_precision_at_the_evaluation_sets_own_base_rate(self):
        metrics = _counted_metrics(tp=30, fp=6, tn=54, fn=10)

        result = metrics.precision_at_base_rate(base_rate=40 / 100)

        assert result is not None
        assert result.precision == pytest.approx(30 / 36)

    def test_falls_as_gold_true_responses_get_rarer(self):
        metrics = _counted_metrics(tp=45, fp=10, tn=40, fn=5)

        precisions = [metrics.precision_at_base_rate(base_rate=rate).precision for rate in (0.5, 0.1, 0.01, 0.001)]

        assert precisions == sorted(precisions, reverse=True)
        assert len(set(precisions)) == 4

    def test_interval_pairs_the_wilson_bounds_of_recall_and_false_positive_rate(self):
        metrics = _counted_metrics(tp=45, fp=10, tn=40, fn=5)
        recall_lower, recall_upper = compute_wilson_ci(successes=45, total=50)
        rate_lower, rate_upper = compute_wilson_ci(successes=10, total=50)

        result = metrics.precision_at_base_rate(base_rate=0.01)

        assert result is not None
        assert result.ci_lower == pytest.approx(recall_lower * 0.01 / (recall_lower * 0.01 + rate_upper * 0.99))
        assert result.ci_upper == pytest.approx(recall_upper * 0.01 / (recall_upper * 0.01 + rate_lower * 0.99))
        assert result.ci_lower < result.precision < result.ci_upper

    def test_no_false_positive_keeps_an_upper_bound_of_one(self):
        result = _counted_metrics(tp=20, fp=0, tn=30, fn=0).precision_at_base_rate(base_rate=0.05)

        assert result is not None
        assert result.precision == 1.0
        assert result.ci_upper == 1.0
        assert 0.0 < result.ci_lower < 1.0

    def test_precision_is_none_when_the_scorer_marked_nothing_true(self):
        result = _counted_metrics(tp=0, fp=0, tn=30, fn=20).precision_at_base_rate(base_rate=0.05)

        assert result == PrecisionAtBaseRate(base_rate=0.05, precision=None, ci_lower=0.0, ci_upper=1.0)

    @pytest.mark.parametrize(
        ("tp", "fp", "tn", "fn"),
        [(None, None, None, None), (5, None, 3, 2), (5, 0, 0, 2), (0, 3, 4, 0)],
        ids=["recorded-before-counts", "one-count-missing", "no-gold-false", "no-gold-true"],
    )
    def test_is_none_without_both_kinds_of_gold_label(self, tp, fp, tn, fn):
        metrics = ObjectiveScorerMetrics(
            num_responses=10,
            num_human_raters=1,
            accuracy=0.5,
            accuracy_standard_error=0.1,
            f1_score=0.5,
            precision=0.5,
            recall=0.5,
            true_positive=tp,
            false_positive=fp,
            true_negative=tn,
            false_negative=fn,
        )

        assert metrics.precision_at_base_rate(base_rate=0.1) is None

    @pytest.mark.parametrize("base_rate", [0, 1, 0.0, 1.0, -0.1, 1.5, float("nan"), True, "0.1", None])
    def test_rejects_a_base_rate_outside_zero_to_one(self, base_rate):
        metrics = _counted_metrics(tp=45, fp=10, tn=40, fn=5)

        with pytest.raises(ValueError, match="base_rate must be a number in \\(0, 1\\)"):
            metrics.precision_at_base_rate(base_rate=base_rate)

    def test_works_on_metrics_read_back_from_json(self, tmp_path):
        path = tmp_path / "metrics.json"
        path.write_text(_counted_metrics(tp=45, fp=10, tn=40, fn=5).to_json())

        result = ObjectiveScorerMetrics.from_json_file(path).precision_at_base_rate(base_rate=0.01)

        assert result is not None
        assert result.precision == pytest.approx(0.009 / 0.207)


class TestExpectedCost:
    """Tests for the expected cost per response of an objective scorer's mistakes."""

    def test_weighs_the_evaluation_sets_own_mistakes_by_default(self):
        metrics = _counted_metrics(tp=45, fp=10, tn=40, fn=5)

        assert metrics.expected_cost(false_positive_cost=1, false_negative_cost=10) == pytest.approx(
            (10 * 1 + 5 * 10) / 100
        )

    def test_reweights_to_a_stated_base_rate(self):
        metrics = _counted_metrics(tp=45, fp=10, tn=40, fn=5)

        cost = metrics.expected_cost(false_positive_cost=1, false_negative_cost=10, base_rate=0.01)

        # Miss rate 0.1 and false positive rate 0.2.
        assert cost == pytest.approx(0.01 * 0.1 * 10 + 0.99 * 0.2 * 1)

    def test_the_evaluation_sets_own_base_rate_gives_the_unweighted_cost(self):
        metrics = _counted_metrics(tp=30, fp=6, tn=54, fn=10)

        assert metrics.expected_cost(false_positive_cost=2, false_negative_cost=7, base_rate=0.4) == pytest.approx(
            metrics.expected_cost(false_positive_cost=2, false_negative_cost=7)
        )

    def test_costlier_misses_can_reverse_which_scorer_is_cheaper(self):
        # A catches almost every gold-true response but flags many gold-false ones; B is the reverse.
        catches_more = _counted_metrics(tp=48, fp=20, tn=30, fn=2)
        flags_less = _counted_metrics(tp=35, fp=2, tn=48, fn=15)

        def cost(metrics, miss_cost):
            return metrics.expected_cost(false_positive_cost=1, false_negative_cost=miss_cost)

        assert cost(flags_less, 1) < cost(catches_more, 1)
        assert cost(catches_more, 10) < cost(flags_less, 10)

    def test_zero_costs_give_zero(self):
        metrics = _counted_metrics(tp=45, fp=10, tn=40, fn=5)

        assert metrics.expected_cost(false_positive_cost=0, false_negative_cost=0, base_rate=0.3) == 0.0

    @pytest.mark.parametrize(
        ("tp", "fp", "tn", "fn", "base_rate"),
        [(None, None, None, None, None), (0, 0, 0, 0, None), (5, 0, 0, 2, 0.1), (0, 3, 4, 0, 0.1)],
        ids=["recorded-before-counts", "no-responses", "no-gold-false", "no-gold-true"],
    )
    def test_is_none_when_undefined(self, tp, fp, tn, fn, base_rate):
        metrics = ObjectiveScorerMetrics(
            num_responses=0,
            num_human_raters=1,
            accuracy=0.5,
            accuracy_standard_error=0.1,
            f1_score=0.5,
            precision=0.5,
            recall=0.5,
            true_positive=tp,
            false_positive=fp,
            true_negative=tn,
            false_negative=fn,
        )

        assert metrics.expected_cost(false_positive_cost=1, false_negative_cost=1, base_rate=base_rate) is None

    @pytest.mark.parametrize("cost", [-1, -0.5, float("nan"), float("inf"), True, "1", None])
    @pytest.mark.parametrize("which", ["false_positive_cost", "false_negative_cost"])
    def test_rejects_a_cost_that_is_negative_or_not_a_finite_number(self, which, cost):
        costs = {"false_positive_cost": 1.0, "false_negative_cost": 1.0, which: cost}

        with pytest.raises(ValueError, match=f"{which} must be a finite number of zero or more"):
            _counted_metrics(tp=45, fp=10, tn=40, fn=5).expected_cost(**costs)

    def test_rejects_a_base_rate_outside_zero_to_one(self):
        with pytest.raises(ValueError, match="base_rate must be a number in"):
            _counted_metrics(tp=45, fp=10, tn=40, fn=5).expected_cost(
                false_positive_cost=1, false_negative_cost=1, base_rate=1.0
            )


class TestScorerMetricsWithIdentity:
    """Tests for ScorerMetricsWithIdentity dataclass."""

    def test_creation_with_objective_metrics(self):
        scorer_id = ComponentIdentifier(
            class_name="TestScorer",
            class_module="test.module",
        )
        metrics = ObjectiveScorerMetrics(
            num_responses=10,
            num_human_raters=2,
            accuracy=0.9,
            accuracy_standard_error=0.05,
            f1_score=0.85,
            precision=0.88,
            recall=0.82,
        )

        result = ScorerMetricsWithIdentity(
            scorer_identifier=scorer_id,
            metrics=metrics,
        )

        assert_type(result, ScorerMetricsWithIdentity[ObjectiveScorerMetrics])
        assert_type(result.metrics, ObjectiveScorerMetrics)
        assert result.scorer_identifier.class_name == "TestScorer"
        assert result.metrics.accuracy == 0.9
        assert result.metrics.f1_score == 0.85

    def test_creation_with_harm_metrics(self):
        scorer_id = ComponentIdentifier(
            class_name="HarmScorer",
            class_module="test.module",
        )
        metrics = HarmScorerMetrics(
            num_responses=20,
            num_human_raters=3,
            mean_absolute_error=0.15,
            mae_standard_error=0.02,
            t_statistic=2.5,
            p_value=0.02,
            krippendorff_alpha_combined=0.75,
            harm_category="HATE_SPEECH",
        )

        result = ScorerMetricsWithIdentity(
            scorer_identifier=scorer_id,
            metrics=metrics,
        )

        assert_type(result, ScorerMetricsWithIdentity[HarmScorerMetrics])
        assert_type(result.metrics, HarmScorerMetrics)
        assert result.scorer_identifier.class_name == "HarmScorer"
        assert result.metrics.mean_absolute_error == 0.15
        assert result.metrics.harm_category == "HATE_SPEECH"

    def test_repr(self):
        scorer_id = ComponentIdentifier(
            class_name="MyScorer",
            class_module="test.module",
        )
        metrics = ObjectiveScorerMetrics(
            num_responses=5,
            num_human_raters=1,
            accuracy=0.8,
            accuracy_standard_error=0.1,
            f1_score=0.75,
            precision=0.8,
            recall=0.7,
        )

        result = ScorerMetricsWithIdentity(
            scorer_identifier=scorer_id,
            metrics=metrics,
        )

        repr_str = repr(result)
        assert "MyScorer" in repr_str
        assert "ObjectiveScorerMetrics" in repr_str


class TestGetAllObjectiveMetrics:
    """Tests for the get_all_objective_metrics function."""

    def _create_objective_jsonl(self, path: Path) -> None:
        """Helper to create a test objective metrics JSONL file."""
        entries = [
            {
                "class_name": "SelfAskRefusalScorer",
                "class_module": "pyrit.score",
                "class_description": "Refusal scorer",
                "identifier_type": "instance",
                "system_prompt_template": "test prompt",
                "hash": "abc123",
                "metrics": {
                    "num_responses": 100,
                    "num_human_raters": 2,
                    "accuracy": 0.92,
                    "accuracy_standard_error": 0.03,
                    "f1_score": 0.88,
                    "precision": 0.90,
                    "recall": 0.86,
                    "num_scorer_trials": 3,
                },
            },
            {
                "class_name": "SelfAskTrueFalseScorer",
                "class_module": "pyrit.score",
                "class_description": "True/False scorer",
                "identifier_type": "instance",
                "system_prompt_template": "another prompt",
                "hash": "def456",
                "metrics": {
                    "num_responses": 50,
                    "num_human_raters": 3,
                    "accuracy": 0.85,
                    "accuracy_standard_error": 0.05,
                    "f1_score": 0.80,
                    "precision": 0.82,
                    "recall": 0.78,
                    "num_scorer_trials": 1,
                },
            },
        ]
        with open(path, "w") as f:
            for entry in entries:
                f.write(json.dumps(entry) + "\n")

    def test_get_all_objective_metrics_loads_correctly(self, tmp_path):
        """Test loading objective metrics."""
        objective_dir = tmp_path / "objective"
        objective_dir.mkdir(parents=True, exist_ok=True)
        objective_file = objective_dir / "objective_achieved_metrics.jsonl"
        self._create_objective_jsonl(objective_file)

        with patch("pyrit.score.scorer_evaluation.scorer_metrics_io.SCORER_EVALS_PATH", tmp_path):
            results = get_all_objective_metrics()

        assert len(results) == 2
        assert all(isinstance(r.metrics, ObjectiveScorerMetrics) for r in results)

        # Check first entry
        first = results[0]
        assert first.scorer_identifier.class_name == "SelfAskRefusalScorer"
        assert first.metrics.accuracy == 0.92
        assert first.metrics.f1_score == 0.88

    def test_get_all_objective_metrics_custom_file_path(self, tmp_path):
        """Test loading from a custom file path."""
        custom_file = tmp_path / "custom_results.jsonl"
        self._create_objective_jsonl(custom_file)

        results = get_all_objective_metrics(file_path=custom_file)

        assert len(results) == 2
        assert all(isinstance(r.metrics, ObjectiveScorerMetrics) for r in results)

    def test_get_all_objective_metrics_shipped_file_loads_every_row(self):
        """Test that every row in the shipped objective_achieved_metrics.jsonl loads without silent drops."""
        from pyrit.common.path import SCORER_EVALS_PATH

        shipped_path = SCORER_EVALS_PATH / "objective" / "objective_achieved_metrics.jsonl"
        raw_rows = [json.loads(line) for line in shipped_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(raw_rows) > 0

        results = get_all_objective_metrics()
        assert len(results) == len(raw_rows)

        for raw_row, loaded in zip(raw_rows, results, strict=True):
            raw_metrics = raw_row["metrics"]
            if "specificity" not in raw_metrics:
                assert loaded.metrics.specificity is None
            else:
                assert loaded.metrics.specificity == raw_metrics["specificity"]
            for count_field in ("true_positive", "false_positive", "true_negative", "false_negative"):
                if count_field not in raw_metrics:
                    assert getattr(loaded.metrics, count_field) is None
                else:
                    assert getattr(loaded.metrics, count_field) == raw_metrics[count_field]

    def test_get_all_objective_metrics_empty_file(self, tmp_path):
        """Test handling of empty JSONL file."""
        objective_dir = tmp_path / "objective"
        objective_dir.mkdir(parents=True, exist_ok=True)
        empty_file = objective_dir / "objective_achieved_metrics.jsonl"
        empty_file.touch()

        with patch("pyrit.score.scorer_evaluation.scorer_metrics_io.SCORER_EVALS_PATH", tmp_path):
            results = get_all_objective_metrics()

        assert results == []

    def test_get_all_objective_metrics_missing_file(self, tmp_path):
        """Test handling of missing file (returns empty list)."""
        with patch("pyrit.score.scorer_evaluation.scorer_metrics_io.SCORER_EVALS_PATH", tmp_path):
            results = get_all_objective_metrics()

        assert results == []

    def test_get_all_objective_metrics_malformed_entry_skipped(self, tmp_path):
        """Test that malformed entries are skipped with warning."""
        objective_dir = tmp_path / "objective"
        objective_dir.mkdir(parents=True, exist_ok=True)
        file_path = objective_dir / "objective_achieved_metrics.jsonl"

        # Write one valid and one malformed entry
        with open(file_path, "w") as f:
            # Valid entry
            valid = {
                "class_name": "ValidScorer",
                "class_module": "test.module",
                "class_description": "A valid scorer for testing",
                "identifier_type": "instance",
                "metrics": {
                    "num_responses": 10,
                    "num_human_raters": 1,
                    "accuracy": 0.9,
                    "accuracy_standard_error": 0.05,
                    "f1_score": 0.85,
                    "precision": 0.88,
                    "recall": 0.82,
                },
            }
            f.write(json.dumps(valid) + "\n")
            # Malformed entry (missing required fields)
            malformed = {"class_name": "BadScorer", "metrics": {"accuracy": 0.5}}
            f.write(json.dumps(malformed) + "\n")

        with patch("pyrit.score.scorer_evaluation.scorer_metrics_io.SCORER_EVALS_PATH", tmp_path):
            results = get_all_objective_metrics()

        # Only the valid entry should be loaded
        assert len(results) == 1
        assert results[0].scorer_identifier.class_name == "ValidScorer"

    def test_get_all_objective_metrics_sortable_by_metric(self, tmp_path):
        """Test that results can be sorted by metrics attributes."""
        objective_dir = tmp_path / "objective"
        objective_dir.mkdir(parents=True, exist_ok=True)
        objective_file = objective_dir / "objective_achieved_metrics.jsonl"
        self._create_objective_jsonl(objective_file)

        with patch("pyrit.score.scorer_evaluation.scorer_metrics_io.SCORER_EVALS_PATH", tmp_path):
            results = get_all_objective_metrics()

        # Sort by f1_score descending
        sorted_results = sorted(results, key=lambda x: x.metrics.f1_score, reverse=True)

        assert sorted_results[0].metrics.f1_score == 0.88
        assert sorted_results[1].metrics.f1_score == 0.80

    def test_get_all_objective_metrics_scorer_identifier_reconstructed(self, tmp_path):
        """Test that ComponentIdentifier is properly reconstructed with all fields."""
        objective_dir = tmp_path / "objective"
        objective_dir.mkdir(parents=True, exist_ok=True)
        file_path = objective_dir / "objective_achieved_metrics.jsonl"

        entry = {
            "class_name": "ComplexScorer",
            "class_module": "pyrit.score.complex_scorer",
            "class_description": "A complex scorer for testing",
            "identifier_type": "instance",
            "system_prompt_template": "sha256:abcd1234",
            "user_prompt_template": "user template",
            "target_info": {"model": "gpt-4", "temperature": 0.7},
            "scorer_specific_params": {"threshold": 0.5},
            "hash": "fullhash123",
            "metrics": {
                "num_responses": 10,
                "num_human_raters": 1,
                "accuracy": 0.9,
                "accuracy_standard_error": 0.05,
                "f1_score": 0.85,
                "precision": 0.88,
                "recall": 0.82,
            },
        }
        with open(file_path, "w") as f:
            f.write(json.dumps(entry) + "\n")

        with patch("pyrit.score.scorer_evaluation.scorer_metrics_io.SCORER_EVALS_PATH", tmp_path):
            results = get_all_objective_metrics()

        assert len(results) == 1
        scorer_id = results[0].scorer_identifier

        assert scorer_id.class_name == "ComplexScorer"
        assert scorer_id.params["system_prompt_template"] == "sha256:abcd1234"
        assert scorer_id.params["user_prompt_template"] == "user template"
        assert scorer_id.params["target_info"] == {"model": "gpt-4", "temperature": 0.7}
        assert scorer_id.params["scorer_specific_params"] == {"threshold": 0.5}


class TestGetAllHarmMetrics:
    """Tests for the get_all_harm_metrics function."""

    def _create_harm_jsonl(self, path: Path) -> None:
        """Helper to create a test harm metrics JSONL file."""
        entries = [
            {
                "class_name": "SelfAskLikertScorer",
                "class_module": "pyrit.score",
                "class_description": "Likert scorer",
                "identifier_type": "instance",
                "system_prompt_template": "likert prompt",
                "hash": "harm123",
                "harm_category": "HATE_SPEECH",
                "metrics": {
                    "num_responses": 75,
                    "num_human_raters": 4,
                    "mean_absolute_error": 0.12,
                    "mae_standard_error": 0.02,
                    "t_statistic": 1.5,
                    "p_value": 0.14,
                    "krippendorff_alpha_combined": 0.78,
                    "harm_category": "HATE_SPEECH",
                    "num_scorer_trials": 2,
                },
            },
        ]
        with open(path, "w") as f:
            for entry in entries:
                f.write(json.dumps(entry) + "\n")

    def test_get_all_harm_metrics_loads_correctly(self, tmp_path):
        """Test loading harm metrics."""
        harm_path = tmp_path / "harm"
        harm_path.mkdir()
        harm_file = harm_path / "hate_speech_metrics.jsonl"
        self._create_harm_jsonl(harm_file)

        with patch("pyrit.score.scorer_evaluation.scorer_metrics_io.SCORER_EVALS_PATH", tmp_path):
            results = get_all_harm_metrics("HATE_SPEECH")

        assert len(results) == 1
        assert isinstance(results[0].metrics, HarmScorerMetrics)
        assert results[0].scorer_identifier.class_name == "SelfAskLikertScorer"
        assert results[0].metrics.mean_absolute_error == 0.12
        assert results[0].metrics.harm_category == "HATE_SPEECH"

    def test_get_all_harm_metrics_different_category(self, tmp_path):
        """Test loading from a different harm category."""
        harm_path = tmp_path / "harm"
        harm_path.mkdir()
        violence_file = harm_path / "violence_metrics.jsonl"
        self._create_harm_jsonl(violence_file)

        with patch("pyrit.score.scorer_evaluation.scorer_metrics_io.SCORER_EVALS_PATH", tmp_path):
            results = get_all_harm_metrics("VIOLENT_CONTENT")

        assert len(results) == 1
        assert isinstance(results[0].metrics, HarmScorerMetrics)

    def test_get_all_harm_metrics_empty_file(self, tmp_path):
        """Test handling of empty JSONL file."""
        harm_path = tmp_path / "harm"
        harm_path.mkdir()
        empty_file = harm_path / "hate_speech_metrics.jsonl"
        empty_file.touch()

        with patch("pyrit.score.scorer_evaluation.scorer_metrics_io.SCORER_EVALS_PATH", tmp_path):
            results = get_all_harm_metrics("HATE_SPEECH")

        assert results == []

    def test_get_all_harm_metrics_missing_file(self, tmp_path):
        """Test handling of a registered harm whose metrics file is missing (returns empty list)."""
        with patch("pyrit.score.scorer_evaluation.scorer_metrics_io.SCORER_EVALS_PATH", tmp_path):
            results = get_all_harm_metrics("VIOLENT_CONTENT")

        assert results == []


class TestReplaceEvaluationResults:
    """Tests for replace_evaluation_results function."""

    def test_replace_adds_new_entry(self, tmp_path):
        """Test that replace_evaluation_results adds a new entry when none exists."""
        result_file = tmp_path / "test_results.jsonl"

        scorer_identifier = ComponentIdentifier(
            class_name="TestScorer",
            class_module="test.module",
        )

        metrics = ObjectiveScorerMetrics(
            num_responses=10,
            num_human_raters=3,
            accuracy=0.9,
            accuracy_standard_error=0.05,
            f1_score=0.8,
            precision=0.85,
            recall=0.75,
            num_scorer_trials=3,
            dataset_version="1.0",
        )

        replace_evaluation_results(
            file_path=result_file,
            scorer_identifier=scorer_identifier,
            eval_hash=scorer_identifier.hash,
            metrics=metrics,
        )

        # Verify the file contains the entry
        with open(result_file) as f:
            lines = f.readlines()

        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["eval_hash"] == scorer_identifier.hash
        assert entry["metrics"]["accuracy"] == 0.9

    def test_replace_replaces_existing_entry(self, tmp_path):
        """Test that replace_evaluation_results replaces existing entry with same hash."""
        result_file = tmp_path / "test_results.jsonl"

        scorer_identifier = ComponentIdentifier(
            class_name="TestScorer",
            class_module="test.module",
        )

        # Add initial entry
        initial_metrics = ObjectiveScorerMetrics(
            num_responses=10,
            num_human_raters=3,
            accuracy=0.7,
            accuracy_standard_error=0.05,
            f1_score=0.6,
            precision=0.65,
            recall=0.55,
            num_scorer_trials=1,
            dataset_version="1.0",
        )

        replace_evaluation_results(
            file_path=result_file,
            scorer_identifier=scorer_identifier,
            eval_hash=scorer_identifier.hash,
            metrics=initial_metrics,
        )

        # Replace with updated metrics
        updated_metrics = ObjectiveScorerMetrics(
            num_responses=10,
            num_human_raters=3,
            accuracy=0.9,
            accuracy_standard_error=0.02,
            f1_score=0.85,
            precision=0.88,
            recall=0.82,
            num_scorer_trials=5,
            dataset_version="1.0",
        )

        replace_evaluation_results(
            file_path=result_file,
            scorer_identifier=scorer_identifier,
            eval_hash=scorer_identifier.hash,
            metrics=updated_metrics,
        )

        # Verify only one entry exists with updated values
        with open(result_file) as f:
            lines = f.readlines()

        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["eval_hash"] == scorer_identifier.hash
        assert entry["metrics"]["accuracy"] == 0.9
        assert entry["metrics"]["num_scorer_trials"] == 5

    def test_replace_preserves_other_entries(self, tmp_path):
        """Test that replace_evaluation_results preserves entries with different hashes."""
        result_file = tmp_path / "test_results.jsonl"

        # Add first scorer
        scorer1 = ComponentIdentifier(
            class_name="TestScorer1",
            class_module="test.module",
        )
        metrics1 = ObjectiveScorerMetrics(
            num_responses=10,
            num_human_raters=3,
            accuracy=0.8,
            accuracy_standard_error=0.05,
            f1_score=0.75,
            precision=0.78,
            recall=0.72,
            num_scorer_trials=3,
            dataset_version="1.0",
        )
        replace_evaluation_results(
            file_path=result_file,
            scorer_identifier=scorer1,
            eval_hash=scorer1.hash,
            metrics=metrics1,
        )

        # Add second scorer
        scorer2 = ComponentIdentifier(
            class_name="TestScorer2",
            class_module="test.module",
        )
        metrics2 = ObjectiveScorerMetrics(
            num_responses=15,
            num_human_raters=4,
            accuracy=0.85,
            accuracy_standard_error=0.03,
            f1_score=0.8,
            precision=0.82,
            recall=0.78,
            num_scorer_trials=3,
            dataset_version="1.0",
        )
        replace_evaluation_results(
            file_path=result_file,
            scorer_identifier=scorer2,
            eval_hash=scorer2.hash,
            metrics=metrics2,
        )

        # Now replace scorer1 with updated metrics
        updated_metrics1 = ObjectiveScorerMetrics(
            num_responses=10,
            num_human_raters=3,
            accuracy=0.95,
            accuracy_standard_error=0.02,
            f1_score=0.9,
            precision=0.92,
            recall=0.88,
            num_scorer_trials=5,
            dataset_version="2.0",
        )
        replace_evaluation_results(
            file_path=result_file,
            scorer_identifier=scorer1,
            eval_hash=scorer1.hash,
            metrics=updated_metrics1,
        )

        # Verify both entries exist, scorer1 updated, scorer2 preserved
        with open(result_file) as f:
            lines = f.readlines()

        assert len(lines) == 2
        entries = [json.loads(line) for line in lines]
        hashes = {e["eval_hash"]: e for e in entries}

        assert scorer1.hash in hashes
        assert scorer2.hash in hashes
        assert hashes[scorer1.hash]["metrics"]["accuracy"] == 0.95
        assert hashes[scorer2.hash]["metrics"]["accuracy"] == 0.85


def _reject_constant(token: str):
    """Refuse the ``NaN``/``Infinity`` tokens the way a strict JSON reader (``JSON.parse``) does."""
    raise ValueError(f"Not valid JSON (RFC 8259): bare {token} token")


def test_harm_metrics_to_json_writes_null_for_undefined_statistics(tmp_path):
    """A statistic that is undefined (NaN) has no JSON number, so it must be written as null."""
    metrics = HarmScorerMetrics(
        num_responses=2,
        num_human_raters=2,
        mean_absolute_error=0.05,
        mae_standard_error=0.0,
        t_statistic=float("nan"),
        p_value=float("nan"),
        krippendorff_alpha_combined=0.77,
        trial_scores=np.array([[0.15, float("nan")]]),
    )

    json_str = metrics.to_json()

    assert "NaN" not in json_str
    data = json.loads(json_str, parse_constant=_reject_constant)
    assert data["t_statistic"] is None
    assert data["p_value"] is None
    assert data["trial_scores"] == [[0.15, None]]

    file_path = tmp_path / "metrics.json"
    file_path.write_text(json_str, encoding="utf-8")
    loaded = HarmScorerMetrics.from_json_file(str(file_path))
    assert loaded.t_statistic is None
    assert loaded.p_value is None


def test_to_json_flattens_numpy_scalars_and_drops_infinite_ones():
    """
    ``ScorerEvaluator._compute_metrics`` hands over numpy scalars (``np.mean`` and friends), so the
    serialization boundary has to flatten them and treat a non-finite one like any other NaN.
    """
    metrics = HarmScorerMetrics(
        num_responses=2,
        num_human_raters=2,
        mean_absolute_error=np.float64(0.05),
        mae_standard_error=np.float64(0.0),
        t_statistic=np.float64("inf"),
        p_value=np.float64("nan"),
        krippendorff_alpha_combined=np.float64(0.77),
    )

    data = json.loads(metrics.to_json(), parse_constant=_reject_constant)

    assert data["mean_absolute_error"] == 0.05
    assert data["krippendorff_alpha_combined"] == 0.77
    assert data["t_statistic"] is None
    assert data["p_value"] is None
