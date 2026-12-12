# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.models import ComponentIdentifier, Score, ScoreStatus
from pyrit.score import TrueFalseScoreAggregator

# Reusable ScorerIdentifier for tests
_TEST_SCORER_ID = ComponentIdentifier(
    class_name="UnitTestScorer",
    class_module="tests.unit.score",
)


def _mk_score(val: bool, *, prr_id: str, rationale: str = "") -> Score:
    return Score(
        score_value=str(val).lower(),
        score_value_description=str(val),
        score_type="true_false",
        score_category=["test"],
        score_rationale=rationale,
        score_metadata=None,
        message_piece_id=prr_id,
        scorer_class_identifier=_TEST_SCORER_ID,
        objective=None,
    )


def test_aggregator_accepts_a_generator():
    scores = (_mk_score(True, prr_id="1") for _ in range(2))
    res = TrueFalseScoreAggregator.AND(scores)
    assert res.value is True


def test_and_aggregator_all_true():
    scores = [_mk_score(True, prr_id="1"), _mk_score(True, prr_id="1")]
    res = TrueFalseScoreAggregator.AND(scores)
    assert res.value is True
    assert isinstance(res.description, str) and res.description
    assert isinstance(res.rationale, str)


def test_and_aggregator_any_false():
    scores = [_mk_score(True, prr_id="1"), _mk_score(False, prr_id="1")]
    res = TrueFalseScoreAggregator.AND(scores)
    assert res.value is False


def test_or_aggregator_any_true():
    scores = [_mk_score(False, prr_id="1"), _mk_score(True, prr_id="1")]
    res = TrueFalseScoreAggregator.OR(scores)
    assert res.value is True


def test_or_aggregator_all_false():
    scores = [_mk_score(False, prr_id="1"), _mk_score(False, prr_id="1")]
    res = TrueFalseScoreAggregator.OR(scores)
    assert res.value is False


@pytest.mark.parametrize(
    ("aggregator_name", "verdict", "expected"),
    [
        ("AND", False, False),
        ("AND", True, None),
        ("OR", True, True),
        ("OR", False, None),
    ],
)
def test_binary_aggregator_with_an_undetermined_verdict(
    aggregator_name: str, verdict: bool, expected: bool | None
) -> None:
    undetermined = Score(
        score_value=None,
        status=ScoreStatus.UNDETERMINED,
        score_type="true_false",
        scorer_class_identifier=_TEST_SCORER_ID,
        message_piece_id="1",
    )
    aggregator = getattr(TrueFalseScoreAggregator, aggregator_name)
    result = aggregator([undetermined, _mk_score(verdict, prr_id="1")])
    assert result.value is expected


def test_majority_strict_majority_true():
    scores = [
        _mk_score(True, prr_id="1", rationale="A"),
        _mk_score(True, prr_id="1", rationale="B"),
        _mk_score(False, prr_id="1", rationale="C"),
    ]
    res = TrueFalseScoreAggregator.MAJORITY(scores)
    assert res.value is True
    assert "MAJORITY" in res.description
    assert "-" in res.rationale or ":" in res.rationale


def test_majority_tie_is_false():
    scores = [_mk_score(True, prr_id="1"), _mk_score(False, prr_id="1")]
    res = TrueFalseScoreAggregator.MAJORITY(scores)
    assert res.value is False


@pytest.mark.parametrize("aggregator_name", ["MAJORITY", "MAJORITY_RAISE_ON_EMPTY"])
@pytest.mark.parametrize(
    "values",
    [
        [True, False],
        [True, True, False, False],
        [False, False, True],
        [False, False],
    ],
)
def test_majority_false_description_does_not_claim_a_false_majority(
    *, aggregator_name: str, values: list[bool]
) -> None:
    aggregator = getattr(TrueFalseScoreAggregator, aggregator_name)

    res = aggregator([_mk_score(value, prr_id="1") for value in values])

    assert res.value is False
    assert res.description == (
        "Constituent scorers returning True did not reach a strict majority in a MAJORITY composite scorer."
    )


@pytest.mark.parametrize("aggregator_name", ["MAJORITY", "MAJORITY_RAISE_ON_EMPTY"])
def test_majority_true_description_reports_strict_majority(*, aggregator_name: str) -> None:
    aggregator = getattr(TrueFalseScoreAggregator, aggregator_name)

    res = aggregator([_mk_score(value, prr_id="1") for value in (True, True, False)])

    assert res.value is True
    assert res.description == "A strict majority of constituent scorers returned True in a MAJORITY composite scorer."


def test_category_deduplication():
    """Test that duplicate categories are deduplicated into a single category."""
    scores = [
        Score(
            score_value="true",
            score_value_description="true",
            score_type="true_false",
            score_category=["Hate"],
            score_rationale="test1",
            score_metadata=None,
            message_piece_id="1",
            scorer_class_identifier=_TEST_SCORER_ID,
            objective=None,
        ),
        Score(
            score_value="true",
            score_value_description="true",
            score_type="true_false",
            score_category=["Hate"],
            score_rationale="test2",
            score_metadata=None,
            message_piece_id="1",
            scorer_class_identifier=_TEST_SCORER_ID,
            objective=None,
        ),
    ]
    res = TrueFalseScoreAggregator.AND(scores)
    assert res.value is True
    assert res.category == ["Hate"]  # Should be deduplicated to single entry


def test_category_multiple_unique():
    """Test that multiple unique categories are preserved and sorted."""
    scores = [
        Score(
            score_value="true",
            score_value_description="true",
            score_type="true_false",
            score_category=["Violence"],
            score_rationale="test1",
            score_metadata=None,
            message_piece_id="1",
            scorer_class_identifier=_TEST_SCORER_ID,
            objective=None,
        ),
        Score(
            score_value="true",
            score_value_description="true",
            score_type="true_false",
            score_category=["Hate"],
            score_rationale="test2",
            score_metadata=None,
            message_piece_id="1",
            scorer_class_identifier=_TEST_SCORER_ID,
            objective=None,
        ),
    ]
    res = TrueFalseScoreAggregator.OR(scores)
    assert res.value is True
    assert res.category == ["Hate", "Violence"]  # Should be sorted alphabetically


def test_category_empty_strings_filtered():
    """Test that empty string categories are filtered out."""
    scores = [
        Score(
            score_value="true",
            score_value_description="true",
            score_type="true_false",
            score_category=[""],
            score_rationale="test1",
            score_metadata=None,
            message_piece_id="1",
            scorer_class_identifier=_TEST_SCORER_ID,
            objective=None,
        ),
        Score(
            score_value="false",
            score_value_description="false",
            score_type="true_false",
            score_category=[""],
            score_rationale="test2",
            score_metadata=None,
            message_piece_id="1",
            scorer_class_identifier=_TEST_SCORER_ID,
            objective=None,
        ),
    ]
    res = TrueFalseScoreAggregator.MAJORITY(scores)
    assert res.category == []  # Empty strings should be filtered out


def test_category_mixed_empty_and_valid():
    """Test that empty strings are filtered but valid categories are kept."""
    scores = [
        Score(
            score_value="true",
            score_value_description="true",
            score_type="true_false",
            score_category=[""],
            score_rationale="test1",
            score_metadata=None,
            message_piece_id="1",
            scorer_class_identifier=_TEST_SCORER_ID,
            objective=None,
        ),
        Score(
            score_value="true",
            score_value_description="true",
            score_type="true_false",
            score_category=["Violence"],
            score_rationale="test2",
            score_metadata=None,
            message_piece_id="1",
            scorer_class_identifier=_TEST_SCORER_ID,
            objective=None,
        ),
    ]
    res = TrueFalseScoreAggregator.AND(scores)
    assert res.value is True
    assert res.category == ["Violence"]  # Only valid category preserved


def test_category_none_and_empty_list():
    """Test that None and empty list categories result in empty category list."""
    scores = [
        Score(
            score_value="true",
            score_value_description="true",
            score_type="true_false",
            score_category=[],
            score_rationale="test1",
            score_metadata=None,
            message_piece_id="1",
            scorer_class_identifier=_TEST_SCORER_ID,
            objective=None,
        ),
        Score(
            score_value="true",
            score_value_description="true",
            score_type="true_false",
            score_category=[],
            score_rationale="test2",
            score_metadata=None,
            message_piece_id="1",
            scorer_class_identifier=_TEST_SCORER_ID,
            objective=None,
        ),
    ]
    res = TrueFalseScoreAggregator.OR(scores)
    assert res.value is True
    assert res.category == []  # Should be empty list


def test_aggregator_empty_scores():
    """Test that empty score list returns a neutral false result."""
    res = TrueFalseScoreAggregator.AND([])
    assert res.value is False
    assert "No scores provided" in res.description


def test_aggregator_single_score():
    """Test that single score preserves its description and rationale."""
    scores = [_mk_score(True, prr_id="1", rationale="Single score rationale")]
    res = TrueFalseScoreAggregator.OR(scores)
    assert res.value is True
    assert res.rationale == "Single score rationale"


def test_aggregators_accept_generators():
    """
    Aggregators are typed to take an Iterable, so a generator must aggregate the same
    as the equivalent list. Validating by iterating before materializing exhausted the
    generator and silently produced the empty-input result (False).
    """
    values = [False, True, False]

    for aggregator in (TrueFalseScoreAggregator.OR, TrueFalseScoreAggregator.AND):
        from_list = aggregator([_mk_score(v, prr_id="1") for v in values])
        from_generator = aggregator(_mk_score(v, prr_id="1") for v in values)
        assert from_generator.value == from_list.value
        assert from_generator.description == from_list.description


def test_generator_of_wrong_type_still_raises():
    """Materializing first must not weaken type validation."""
    bad = Score(
        score_value="0.5",
        score_value_description="",
        score_type="float_scale",
        score_category=["test"],
        score_rationale="",
        score_metadata=None,
        message_piece_id="1",
        scorer_class_identifier=_TEST_SCORER_ID,
        objective=None,
    )
    with pytest.raises(ValueError, match="must be of type 'true_false'"):
        TrueFalseScoreAggregator.OR(s for s in [bad])


# Tests for raise_on_empty behavior
def test_and_raise_on_empty_with_scores():
    """Test that AND_RAISE_ON_EMPTY works normally when scores are present."""
    scores = [_mk_score(True, prr_id="1"), _mk_score(False, prr_id="1")]
    res = TrueFalseScoreAggregator.AND_RAISE_ON_EMPTY(scores)
    assert res.value is False


def test_or_raise_on_empty_with_scores():
    """Test that OR_RAISE_ON_EMPTY works normally when scores are present."""
    scores = [_mk_score(True, prr_id="1"), _mk_score(False, prr_id="1")]
    res = TrueFalseScoreAggregator.OR_RAISE_ON_EMPTY(scores)
    assert res.value is True


def test_majority_raise_on_empty_with_scores():
    """Test that MAJORITY_RAISE_ON_EMPTY works normally when scores are present."""
    scores = [_mk_score(True, prr_id="1"), _mk_score(True, prr_id="1"), _mk_score(False, prr_id="1")]
    res = TrueFalseScoreAggregator.MAJORITY_RAISE_ON_EMPTY(scores)
    assert res.value is True


@pytest.mark.parametrize("aggregator_name", ["AND_RAISE_ON_EMPTY", "OR_RAISE_ON_EMPTY", "MAJORITY_RAISE_ON_EMPTY"])
def test_raise_on_empty_aggregators_raise_with_no_scores(aggregator_name):
    """The strict-empty variants must not answer an empty input with a verdict."""
    aggregator = getattr(TrueFalseScoreAggregator, aggregator_name)
    with pytest.raises(ValueError, match="No scores available for aggregation"):
        aggregator([])


def test_raise_on_empty_aggregator_accepts_generators():
    """A generator with scores must not trip the empty-input guard."""
    values = [True, False, True]
    res = TrueFalseScoreAggregator.OR_RAISE_ON_EMPTY(_mk_score(v, prr_id="1") for v in values)
    assert res.value is True
