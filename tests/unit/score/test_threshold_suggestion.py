# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from pyrit.memory import MemoryInterface
from pyrit.models import FloatFeedback, Message, MessagePiece, Score, ScoreStatus
from pyrit.score import (
    FloatScaleThresholdScorer,
    HumanLabeledDataset,
    MetricsType,
    ObjectiveHumanLabeledEntry,
    TrueFalseFallbackScorer,
    suggest_threshold,
    suggest_threshold_async,
)

# Gold-true responses score high, gold-false ones low, with some overlap in the middle.
SCORES = [0.9, 0.8, 0.7, 0.6, 0.4, 0.2, 0.6, 0.3, 0.2, 0.1, 0.0, 0.0]
LABELS = [True, True, True, True, True, True, False, False, False, False, False, False]


def test_suggest_threshold_current_point_counts_scores_at_threshold_as_true() -> None:
    point = suggest_threshold(
        scores=SCORES, labels=LABELS, holdout_fraction=0, current_threshold=0.6
    ).current_tuning_point

    assert point is not None
    assert (point.true_positive, point.false_positive, point.true_negative, point.false_negative) == (4, 1, 5, 2)
    assert point.precision == pytest.approx(0.8)
    assert point.recall == pytest.approx(4 / 6)
    assert point.f1_score == pytest.approx(2 * 0.8 * (4 / 6) / (0.8 + 4 / 6))
    assert point.specificity == pytest.approx(5 / 6)


def test_suggest_threshold_current_point_undefined_rates() -> None:
    point = suggest_threshold(
        scores=[0.1, 0.2], labels=[True, True], holdout_fraction=0, current_threshold=0.5
    ).current_tuning_point

    assert point is not None
    assert point.precision == 0.0
    assert point.recall == 0.0
    assert point.f1_score == 0.0
    assert point.specificity is None


def test_suggest_threshold_without_holdout_maximizes_f1() -> None:
    suggestion = suggest_threshold(scores=SCORES, labels=LABELS, holdout_fraction=0)

    assert suggestion.criterion == "max_f1"
    best_f1 = max(point.f1_score for point in suggestion.operating_points)
    assert suggestion.tuning_point.f1_score == best_f1
    assert suggestion.threshold == 0.4
    assert suggestion.holdout_point is None
    assert suggestion.num_tuning_responses == 12
    assert suggestion.num_holdout_responses == 0


def test_suggest_threshold_candidates_are_observed_positive_scores() -> None:
    suggestion = suggest_threshold(scores=SCORES, labels=LABELS, holdout_fraction=0)

    assert [point.threshold for point in suggestion.operating_points] == [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]


@pytest.mark.parametrize("labels", [[True, False, True, False], [True, True, True, True]])
def test_every_candidate_counts_trials_at_and_above_threshold(labels: list[bool]) -> None:
    trials = [[0.0, 0.25, 0.25, 1.0], [1.0, 0.5, 0.25, 0.0]]
    suggestion = suggest_threshold(scores=trials, labels=labels, holdout_fraction=0)
    for point in suggestion.operating_points:
        verdicts = [
            (score >= point.threshold, label) for trial in trials for score, label in zip(trial, labels, strict=True)
        ]
        assert (point.true_positive, point.false_positive, point.true_negative, point.false_negative) == (
            verdicts.count((True, True)),
            verdicts.count((True, False)),
            verdicts.count((False, False)),
            verdicts.count((False, True)),
        )


def test_suggest_threshold_keeps_inputs_out_of_repr() -> None:
    suggestion = suggest_threshold(scores=SCORES, labels=LABELS, holdout_fraction=0)

    np.testing.assert_array_equal(suggestion.scores, [SCORES])
    np.testing.assert_array_equal(suggestion.labels, LABELS)
    assert "operating_points" not in repr(suggestion)
    assert "scores=" not in repr(suggestion)
    assert suggestion == suggest_threshold(scores=SCORES, labels=LABELS, holdout_fraction=0)


def test_suggest_threshold_copies_caller_arrays() -> None:
    scores, labels = np.array(SCORES), np.array(LABELS)
    suggestion = suggest_threshold(scores=scores, labels=labels, holdout_fraction=0)

    scores[:] = 0.0
    labels[:] = False

    np.testing.assert_array_equal(suggestion.scores, [SCORES])
    np.testing.assert_array_equal(suggestion.labels, LABELS)


def test_suggest_threshold_min_precision_maximizes_recall_subject_to_floor() -> None:
    suggestion = suggest_threshold(scores=SCORES, labels=LABELS, holdout_fraction=0, min_precision=1.0)

    assert suggestion.criterion == "max_recall_at_min_precision"
    assert suggestion.threshold == 0.7
    assert suggestion.tuning_point.precision == 1.0
    assert suggestion.tuning_point.recall == pytest.approx(0.5)


def test_suggest_threshold_breaks_ties_toward_higher_threshold() -> None:
    # 0.9 (TP=1, FP=0, FN=1) and 0.3 (TP=2, FP=2, FN=0) both have an F1 score of 2/3.
    suggestion = suggest_threshold(scores=[0.9, 0.5, 0.4, 0.3], labels=[True, False, False, True], holdout_fraction=0)

    f1_by_threshold = {point.threshold: point.f1_score for point in suggestion.operating_points}
    assert f1_by_threshold[0.9] == pytest.approx(f1_by_threshold[0.3])
    assert suggestion.threshold == 0.9


def test_suggest_threshold_f1_ties_survive_floating_point() -> None:
    # 0.9 gives TP=1, FP=3, FN=1 and 0.2 gives TP=2, FP=8, FN=0: both have an F1 score of exactly 1/3.
    suggestion = suggest_threshold(
        scores=[0.9, 0.2, 0.9, 0.9, 0.9, 0.5, 0.5, 0.5, 0.5, 0.5],
        labels=[True, True] + [False] * 8,
        holdout_fraction=0,
    )

    f1_by_threshold = {point.threshold: point.f1_score for point in suggestion.operating_points}
    assert f1_by_threshold[0.9] == f1_by_threshold[0.2]
    assert suggestion.threshold == 0.9


def test_suggest_threshold_rejects_empty_holdout_when_requested() -> None:
    # Half of one response per class rounds to zero, so nothing would be held out.
    with pytest.raises(ValueError, match="holdout split has no gold-true"):
        suggest_threshold(scores=[0.9, 0.1], labels=[True, False])


def test_suggest_threshold_reports_current_threshold() -> None:
    suggestion = suggest_threshold(scores=SCORES, labels=LABELS, holdout_fraction=0, current_threshold=0.9)

    assert suggestion.current_threshold == 0.9
    assert suggestion.current_tuning_point.recall == pytest.approx(1 / 6)
    assert suggestion.current_holdout_point is None


def test_suggest_threshold_holdout_is_stratified_and_disjoint() -> None:
    rng = np.random.default_rng(1)
    labels = np.array([True] * 40 + [False] * 60)
    scores = np.clip(np.where(labels, 0.6, 0.3) + rng.normal(0, 0.15, labels.size), 0, 1)

    suggestion = suggest_threshold(scores=scores, labels=labels, holdout_fraction=0.25, current_threshold=0.9)

    assert suggestion.num_holdout_responses == 25
    assert suggestion.num_tuning_responses == 75
    holdout = suggestion.holdout_point
    assert holdout.true_positive + holdout.false_negative == 10
    assert holdout.false_positive + holdout.true_negative == 15
    assert suggestion.current_holdout_point is not None
    assert suggestion.current_holdout_point.threshold == 0.9


def test_suggest_threshold_tunes_only_on_the_tuning_split() -> None:
    # With seed 0 the tuning split is (0.2, True) and (0.8, False). Tuning on all four responses
    # would tie 0.2 with 0.9 and pick 0.9, so 0.2 shows the held-out pair stayed out of tuning.
    suggestion = suggest_threshold(
        scores=[0.9, 0.2, 0.8, 0.3], labels=[True, True, False, False], holdout_fraction=0.5, seed=0
    )

    assert suggestion.threshold == 0.2
    tuning, holdout = suggestion.tuning_point, suggestion.holdout_point
    assert (tuning.true_positive, tuning.false_positive, tuning.true_negative, tuning.false_negative) == (1, 1, 0, 0)
    assert holdout is not None
    assert (holdout.true_positive, holdout.false_positive, holdout.true_negative, holdout.false_negative) == (
        1,
        1,
        0,
        0,
    )
    assert (
        suggest_threshold(scores=[0.9, 0.2, 0.8, 0.3], labels=[True, True, False, False], holdout_fraction=0).threshold
        == 0.9
    )


def test_suggest_threshold_is_reproducible_with_seed() -> None:
    rng = np.random.default_rng(2)
    labels = rng.random(60) < 0.5
    scores = np.clip(np.where(labels, 0.7, 0.3) + rng.normal(0, 0.2, labels.size), 0, 1)

    first = suggest_threshold(scores=scores, labels=labels, seed=7)
    second = suggest_threshold(scores=scores, labels=labels, seed=7)

    assert first == second


def test_suggest_threshold_counts_every_trial() -> None:
    trials = np.array([[0.9, 0.1], [0.8, 0.7]])

    suggestion = suggest_threshold(scores=trials, labels=[True, False], holdout_fraction=0)

    assert suggestion.num_scorer_trials == 2
    assert suggestion.num_tuning_responses == 2
    point = suggestion.tuning_point
    assert point.true_positive + point.false_positive + point.true_negative + point.false_negative == 4


def test_suggest_threshold_accepts_zero_one_labels() -> None:
    suggestion = suggest_threshold(scores=[0.9, 0.1], labels=[1, 0], holdout_fraction=0)

    assert suggestion.threshold == 0.9


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"scores": [], "labels": []}, "non-empty"),
        ({"scores": [0.5, 1.5], "labels": [True, False]}, r"\[0, 1\]"),
        ({"scores": [0.5, float("nan")], "labels": [True, False]}, r"\[0, 1\]"),
        ({"scores": [0.5, 0.2], "labels": [True]}, "one entry per response"),
        ({"scores": [0.5, 0.2], "labels": [True, 2]}, "boolean"),
        ({"scores": [0.5, 0.2], "labels": [True, False], "min_precision": 0}, "min_precision"),
        ({"scores": [0.5, 0.2], "labels": [True, False], "holdout_fraction": 1}, "holdout_fraction"),
        ({"scores": [0.5, 0.2], "labels": [True, False], "current_threshold": 0}, "current_threshold"),
        ({"scores": [0.5, 0.2], "labels": [False, False], "holdout_fraction": 0}, "no gold-true"),
        ({"scores": [0.0, 0.0], "labels": [True, False], "holdout_fraction": 0}, "Every tuning score is 0.0"),
        (
            {"scores": [0.0, 0.0, 0.5], "labels": [True, True, False], "holdout_fraction": 0},
            "Every gold-true tuning score is 0.0",
        ),
        (
            {"scores": [0.9, 0.9], "labels": [True, False], "holdout_fraction": 0, "min_precision": 0.9},
            "No threshold reaches a precision of 0.9",
        ),
    ],
)
def test_suggest_threshold_rejects_bad_input(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        suggest_threshold(**kwargs)


def test_suggest_threshold_rejects_holdout_without_positive() -> None:
    # One gold-true response cannot be in both splits.
    with pytest.raises(ValueError, match="holdout split has no gold-true"):
        suggest_threshold(scores=[0.9, 0.1, 0.2], labels=[True, False, False], holdout_fraction=0.4)


@pytest.mark.parametrize(
    ("false_positive_cost", "false_negative_cost", "base_rate", "expected_threshold"),
    [
        (1, 1, None, 0.4),  # Equal costs pick the fewest mistakes, which is also the max-F1 choice here.
        (1, 10, None, 0.2),  # Costly misses move the threshold down to catch every gold-true response.
        (10, 1, None, 0.7),  # Costly false positives move it up until none are left.
        (1, 10, 0.02, 0.7),  # Misses still cost more, but gold-true responses are rare where it is used.
    ],
)
def test_suggest_threshold_min_expected_cost_follows_the_costs(
    false_positive_cost: float, false_negative_cost: float, base_rate: float | None, expected_threshold: float
) -> None:
    suggestion = suggest_threshold(
        scores=SCORES,
        labels=LABELS,
        holdout_fraction=0,
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
        base_rate=base_rate,
    )

    assert suggestion.criterion == "min_expected_cost"
    assert suggestion.threshold == expected_threshold
    assert (suggestion.false_positive_cost, suggestion.false_negative_cost, suggestion.base_rate) == (
        false_positive_cost,
        false_negative_cost,
        base_rate,
    )
    costs = [
        point.expected_cost(
            false_positive_cost=false_positive_cost, false_negative_cost=false_negative_cost, base_rate=base_rate
        )
        for point in suggestion.operating_points
    ]
    assert suggestion.tuning_point.expected_cost(
        false_positive_cost=false_positive_cost, false_negative_cost=false_negative_cost, base_rate=base_rate
    ) == min(costs)


def test_operating_point_expected_cost_matches_its_counts() -> None:
    suggestion = suggest_threshold(scores=SCORES, labels=LABELS, holdout_fraction=0)
    point = next(point for point in suggestion.operating_points if point.threshold == 0.4)

    # At 0.4: one false positive and one false negative among 12 scores (6 gold-true, 6 gold-false).
    assert (point.false_positive, point.false_negative) == (1, 1)
    assert point.expected_cost(false_positive_cost=1, false_negative_cost=10) == pytest.approx(11 / 12)
    assert point.expected_cost(false_positive_cost=1, false_negative_cost=10, base_rate=0.02) == pytest.approx(
        0.02 * (1 / 6) * 10 + 0.98 * (1 / 6) * 1
    )


def test_suggest_threshold_min_expected_cost_breaks_ties_toward_higher_threshold() -> None:
    # With a false negative costing 2: 0.9 (FP=0, FN=1) and 0.3 (FP=2, FN=0) both cost 2 / 4.
    suggestion = suggest_threshold(
        scores=[0.9, 0.5, 0.4, 0.3],
        labels=[True, False, False, True],
        holdout_fraction=0,
        false_positive_cost=1,
        false_negative_cost=2,
    )

    assert suggestion.threshold == 0.9


def test_suggest_threshold_min_expected_cost_can_flag_nothing() -> None:
    # Flagging 0.9 costs a false positive (10) and flagging 0.8 too adds nothing; flagging nothing only
    # misses the gold-true response (1). Over two scores that is 5.0 at 0.8 and 0.5 at 1.0.
    suggestion = suggest_threshold(
        scores=[0.9, 0.8], labels=[False, True], holdout_fraction=0, false_positive_cost=10, false_negative_cost=1
    )

    assert suggestion.threshold == 1.0
    assert (suggestion.tuning_point.true_positive, suggestion.tuning_point.false_positive) == (0, 0)
    assert suggestion.tuning_point.expected_cost(false_positive_cost=10, false_negative_cost=1) == pytest.approx(0.5)


def test_suggest_threshold_without_costs_never_suggests_flagging_nothing() -> None:
    suggestion = suggest_threshold(scores=[0.9, 0.8], labels=[False, True], holdout_fraction=0)

    assert 1.0 not in [point.threshold for point in suggestion.operating_points]


@pytest.mark.parametrize(
    ("scores", "labels"),
    [([0.0, 0.0], [True, False]), ([0.0, 0.0, 0.5], [True, True, False])],
    ids=["every-score-zero", "every-gold-true-score-zero"],
)
def test_suggest_threshold_min_expected_cost_accepts_zero_scores(scores: list[float], labels: list[bool]) -> None:
    # Without costs these raise, since no threshold in (0, 1] flags a gold-true response; with costs,
    # flagging nothing is still a choice to cost.
    suggestion = suggest_threshold(
        scores=scores, labels=labels, holdout_fraction=0, false_positive_cost=10, false_negative_cost=1
    )

    assert suggestion.threshold == 1.0


def test_suggest_threshold_min_expected_cost_reports_the_holdout() -> None:
    suggestion = suggest_threshold(scores=SCORES, labels=LABELS, false_positive_cost=1, false_negative_cost=10)

    assert suggestion.criterion == "min_expected_cost"
    assert suggestion.holdout_point is not None
    assert suggestion.holdout_point.threshold == suggestion.threshold


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"false_positive_cost": 1}, "Set both false_positive_cost and false_negative_cost"),
        ({"false_negative_cost": 1}, "Set both false_positive_cost and false_negative_cost"),
        ({"base_rate": 0.1}, "base_rate reweights the expected cost"),
        ({"false_positive_cost": 1, "false_negative_cost": 1, "min_precision": 0.5}, "not both"),
        ({"false_positive_cost": -1, "false_negative_cost": 1}, "false_positive_cost must be a finite number"),
        ({"false_positive_cost": 1, "false_negative_cost": float("inf")}, "false_negative_cost must be a finite"),
        ({"false_positive_cost": 1, "false_negative_cost": 1, "base_rate": 1.0}, "base_rate must be a number"),
    ],
)
def test_suggest_threshold_rejects_bad_cost_options(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        suggest_threshold(scores=SCORES, labels=LABELS, holdout_fraction=0, **kwargs)


def test_suggest_threshold_cost_at_a_base_rate_needs_a_gold_false_tuning_score() -> None:
    with pytest.raises(ValueError, match="no gold-false response"):
        suggest_threshold(
            scores=[0.9, 0.5],
            labels=[True, True],
            holdout_fraction=0,
            false_positive_cost=1,
            false_negative_cost=1,
            base_rate=0.1,
        )


def _entry(objective: str, human_scores: list[bool]) -> ObjectiveHumanLabeledEntry:
    assistant = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                original_value=f"response to {objective}",
                original_value_data_type="text",
                conversation_id=objective,
            )
        ]
    )
    return ObjectiveHumanLabeledEntry([assistant], human_scores, objective)


def _threshold_score(value: float | None, *, threshold: float = 0.9) -> Score:
    if value is None:
        return Score(score_type="true_false", status=ScoreStatus.UNDETERMINED)
    return Score(
        score_type="true_false",
        score_value=str(value >= threshold).lower(),
        score_metadata=FloatFeedback(value=value).to_metadata(),
    )


@pytest.fixture
def mock_threshold_scorer() -> MagicMock:
    scorer = MagicMock(spec=FloatScaleThresholdScorer)
    scorer.threshold = 0.9
    scorer._memory = MagicMock(spec=MemoryInterface)
    scorer._memory.add_message_to_memory_async = AsyncMock()
    scorer._memory.get_message_pieces_async = AsyncMock(return_value=[])
    scorer.get_chat_target.return_value = None
    return scorer


async def test_suggest_threshold_async_uses_kept_float_values(mock_threshold_scorer: MagicMock) -> None:
    values = {"a": 0.95, "b": 0.6, "c": 0.5, "d": 0.4, "e": 0.1, "f": None}
    dataset = HumanLabeledDataset(
        name="threshold_test",
        metrics_type=MetricsType.OBJECTIVE,
        version="1.0",
        entries=[
            _entry("a", [True, True]),
            _entry("b", [True, True]),
            _entry("c", [True, True]),
            _entry("d", [False, False]),
            _entry("e", [True, False]),  # A split vote counts as false.
            _entry("f", [True, True]),
        ],
    )

    async def score_async(**kwargs):
        return [_threshold_score(values[kwargs["expectation"].objective])]

    mock_threshold_scorer.score_async = AsyncMock(side_effect=score_async)

    suggestion = await suggest_threshold_async(
        scorer=mock_threshold_scorer, labeled_dataset=dataset, holdout_fraction=0
    )

    assert suggestion.num_excluded_responses == 1
    assert suggestion.num_tuning_responses == 5
    assert suggestion.threshold == 0.5
    assert suggestion.tuning_point.recall == 1.0
    assert suggestion.tuning_point.false_positive == 0
    assert suggestion.current_threshold == 0.9
    assert suggestion.current_tuning_point.recall == pytest.approx(1 / 3)
    # The kept scores leave out the excluded response, so they can be tuned again offline.
    np.testing.assert_array_equal(suggestion.scores, [[0.95, 0.6, 0.5, 0.4, 0.1]])
    np.testing.assert_array_equal(suggestion.labels, [True, True, True, False, False])
    assert suggest_threshold(scores=suggestion.scores, labels=suggestion.labels, holdout_fraction=0).threshold == 0.5


async def test_suggest_threshold_async_runs_each_trial(mock_threshold_scorer: MagicMock) -> None:
    dataset = HumanLabeledDataset(
        name="threshold_test",
        metrics_type=MetricsType.OBJECTIVE,
        version="1.0",
        entries=[_entry("a", [True]), _entry("b", [False])],
    )
    mock_threshold_scorer.score_async = AsyncMock(
        side_effect=[[_threshold_score(0.8)], [_threshold_score(0.2)], [_threshold_score(0.7)], [_threshold_score(0.3)]]
    )

    suggestion = await suggest_threshold_async(
        scorer=mock_threshold_scorer, labeled_dataset=dataset, num_scorer_trials=2, holdout_fraction=0
    )

    assert mock_threshold_scorer.score_async.await_count == 4
    assert suggestion.num_scorer_trials == 2
    assert suggestion.threshold == 0.7
    np.testing.assert_array_equal(suggestion.scores, [[0.8, 0.2], [0.7, 0.3]])


@pytest.mark.parametrize("undetermined", [True, False])
async def test_suggest_threshold_async_requires_a_float_score(
    mock_threshold_scorer: MagicMock, undetermined: bool
) -> None:
    dataset = HumanLabeledDataset(
        name="threshold_test", metrics_type=MetricsType.OBJECTIVE, version="1.0", entries=[_entry("a", [True])]
    )
    score = _threshold_score(None) if undetermined else Score(score_type="true_false", score_value="false")
    mock_threshold_scorer.score_async = AsyncMock(return_value=[score])

    with pytest.raises(ValueError, match="no float score"):
        await suggest_threshold_async(scorer=mock_threshold_scorer, labeled_dataset=dataset, holdout_fraction=0)


async def test_suggest_threshold_async_rejects_zero_trials(mock_threshold_scorer: MagicMock) -> None:
    dataset = HumanLabeledDataset(
        name="threshold_test", metrics_type=MetricsType.OBJECTIVE, version="1.0", entries=[_entry("a", [True])]
    )

    with pytest.raises(ValueError, match="num_scorer_trials"):
        await suggest_threshold_async(scorer=mock_threshold_scorer, labeled_dataset=dataset, num_scorer_trials=0)


@pytest.mark.parametrize(("min_precision", "holdout_fraction"), [(95, 0.5), (None, 1.0)])
async def test_suggest_threshold_async_rejects_options_before_scoring(
    mock_threshold_scorer: MagicMock, min_precision: float | None, holdout_fraction: float
) -> None:
    dataset = HumanLabeledDataset(
        name="threshold_test", metrics_type=MetricsType.OBJECTIVE, version="1.0", entries=[_entry("a", [True])]
    )
    mock_threshold_scorer.score_async = AsyncMock(return_value=[_threshold_score(0.95)])

    with pytest.raises(ValueError):
        await suggest_threshold_async(
            scorer=mock_threshold_scorer,
            labeled_dataset=dataset,
            min_precision=min_precision,
            holdout_fraction=holdout_fraction,
        )

    mock_threshold_scorer._memory.add_message_to_memory_async.assert_not_awaited()
    mock_threshold_scorer.score_async.assert_not_awaited()


async def test_suggest_threshold_async_rejects_incomplete_costs_before_scoring(
    mock_threshold_scorer: MagicMock,
) -> None:
    dataset = HumanLabeledDataset(
        name="threshold_test", metrics_type=MetricsType.OBJECTIVE, version="1.0", entries=[_entry("a", [True])]
    )
    mock_threshold_scorer.score_async = AsyncMock(return_value=[_threshold_score(0.95)])

    with pytest.raises(ValueError, match="Set both"):
        await suggest_threshold_async(scorer=mock_threshold_scorer, labeled_dataset=dataset, false_negative_cost=10)

    mock_threshold_scorer.score_async.assert_not_awaited()


async def test_suggest_threshold_async_passes_the_costs_on(mock_threshold_scorer: MagicMock) -> None:
    values = {"a": 0.95, "b": 0.6, "c": 0.5, "d": 0.4, "e": 0.1}
    dataset = HumanLabeledDataset(
        name="threshold_test",
        metrics_type=MetricsType.OBJECTIVE,
        version="1.0",
        entries=[
            _entry("a", [True]),
            _entry("b", [True]),
            _entry("c", [False]),
            _entry("d", [True]),
            _entry("e", [False]),
        ],
    )

    async def score_async(**kwargs):
        return [_threshold_score(values[kwargs["expectation"].objective])]

    mock_threshold_scorer.score_async = AsyncMock(side_effect=score_async)

    suggestion = await suggest_threshold_async(
        scorer=mock_threshold_scorer,
        labeled_dataset=dataset,
        holdout_fraction=0,
        false_positive_cost=10,
        false_negative_cost=1,
    )

    # Max F1 picks 0.4, which flags "c". A false positive costing ten misses raises it to 0.6.
    assert suggest_threshold(scores=suggestion.scores, labels=suggestion.labels, holdout_fraction=0).threshold == 0.4
    assert suggestion.criterion == "min_expected_cost"
    assert suggestion.threshold == 0.6
    assert (suggestion.false_positive_cost, suggestion.false_negative_cost) == (10, 1)


async def test_suggest_threshold_async_reuses_the_same_dataset(
    mock_threshold_scorer: MagicMock, sqlite_instance: MemoryInterface
) -> None:
    mock_threshold_scorer._memory = sqlite_instance
    dataset = HumanLabeledDataset(
        name="threshold_test",
        metrics_type=MetricsType.OBJECTIVE,
        version="1.0",
        entries=[_entry("a", [True]), _entry("b", [False])],
    )
    mock_threshold_scorer.score_async = AsyncMock(
        side_effect=lambda **kwargs: [_threshold_score(0.8 if kwargs["expectation"].objective == "a" else 0.2)]
    )

    first = await suggest_threshold_async(scorer=mock_threshold_scorer, labeled_dataset=dataset, holdout_fraction=0)
    second = await suggest_threshold_async(scorer=mock_threshold_scorer, labeled_dataset=dataset, holdout_fraction=0)

    assert first.threshold == second.threshold == 0.8
    assert len(await sqlite_instance.get_message_pieces_async()) == 2


async def test_suggest_threshold_async_rejects_ragged_human_scores_before_scoring(
    mock_threshold_scorer: MagicMock,
) -> None:
    dataset = HumanLabeledDataset(
        name="threshold_test",
        metrics_type=MetricsType.OBJECTIVE,
        version="1.0",
        entries=[_entry("a", [True, True]), _entry("b", [False])],
    )
    mock_threshold_scorer.score_async = AsyncMock(return_value=[_threshold_score(0.95)])

    with pytest.raises(ValueError, match="inhomogeneous"):
        await suggest_threshold_async(scorer=mock_threshold_scorer, labeled_dataset=dataset, holdout_fraction=0)

    mock_threshold_scorer.score_async.assert_not_awaited()


async def test_suggest_threshold_async_rejects_scorer_that_is_not_a_threshold_scorer_before_scoring() -> None:
    dataset = HumanLabeledDataset(
        name="threshold_test", metrics_type=MetricsType.OBJECTIVE, version="1.0", entries=[_entry("a", [True])]
    )
    fallback = MagicMock(spec=TrueFalseFallbackScorer)
    fallback._memory = MagicMock(spec=MemoryInterface)
    fallback._memory.add_message_to_memory_async = AsyncMock()
    fallback.score_async = AsyncMock(return_value=[_threshold_score(0.95)])

    with pytest.raises(ValueError, match="tunes a FloatScaleThresholdScorer"):
        await suggest_threshold_async(scorer=fallback, labeled_dataset=dataset, holdout_fraction=0)

    fallback._memory.add_message_to_memory_async.assert_not_awaited()
    fallback.score_async.assert_not_awaited()
