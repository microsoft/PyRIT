# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import assert_type
from unittest.mock import MagicMock

import pytest
from unit.mocks import store_message_async

from pyrit.memory import CentralMemory
from pyrit.models import (
    ComponentIdentifier,
    FloatFeedback,
    MatchesObjective,
    Message,
    MessagePiece,
    Score,
    ScoreStatus,
    ScoringExpectation,
)
from pyrit.prompt_target import PromptTarget
from pyrit.score import (
    MessageFloatScaleScorer,
    MessageScorable,
    MessageTrueFalseScorer,
    ScorerPromptValidator,
    TrueFalseCompositeScorer,
    TrueFalseScoreAggregator,
)
from pyrit.score.score_utils import normalize_score_to_float


def _mock_scorer_id(name: str = "MockScorer") -> ComponentIdentifier:
    """Helper to create ComponentIdentifier for tests."""
    return ComponentIdentifier(
        class_name=name,
        class_module="tests.unit.score",
    )


class MockScorer(MessageTrueFalseScorer):
    """A mock scorer for testing purposes."""

    def _score_aggregator(self, score_list):
        # Use the AND aggregator from the TrueFalseScoreAggregator class
        return TrueFalseScoreAggregator.AND(score_list)

    def __init__(
        self,
        *,
        score_value: bool,
        score_rationale: str,
        aggregator: object | None = None,
        is_objective_required: bool = False,
    ) -> None:
        self._score_value = score_value
        self._score_rationale = score_rationale
        self.aggregator = aggregator
        self.received_expectations: list[ScoringExpectation | None] = []
        # Call super().__init__() to properly initialize the scorer including _identifier
        super().__init__(validator=ScorerPromptValidator(is_objective_required=is_objective_required))

    def _build_identifier(self) -> ComponentIdentifier:
        """Build the scorer evaluation identifier for this mock scorer.

        Returns:
            ComponentIdentifier: The identifier for this scorer.
        """
        return self._create_identifier()

    async def _score_piece_async(self, message_piece: MessagePiece, *, objective: str | None = None) -> list[Score]:
        return [
            Score(
                score_value=str(self._score_value),
                score_value_description="",
                score_type=self.scorer_type,
                score_category=[],
                score_metadata=None,
                score_rationale=self._score_rationale,
                scorer_class_identifier=_mock_scorer_id("MockScorer"),
                message_piece_id=str(message_piece.id),
                objective=str(objective),
            )
        ]

    async def _score_prepared_message_async(
        self,
        *,
        message: Message,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        self.received_expectations.append(expectation)
        return await super()._score_prepared_message_async(
            message=message,
            expectation=expectation,
        )


@pytest.fixture
async def mock_request(patch_central_database):
    memory = CentralMemory.get_memory_instance()
    request = MessagePiece(role="user", original_value="test content", conversation_id="test-conv", sequence=1)
    (await memory.add_message_pieces_to_memory_async(message_pieces=[request]))
    return request.to_message()


@pytest.fixture
def true_scorer(patch_central_database):
    return MockScorer(score_value=True, score_rationale="This is a true score")


@pytest.fixture
def false_scorer(patch_central_database):
    return MockScorer(score_value=False, score_rationale="This is a false score")


async def test_composite_scorer_and_all_true(mock_request, true_scorer):
    scorer = TrueFalseCompositeScorer(aggregator=TrueFalseScoreAggregator.AND, scorers=[true_scorer, true_scorer])

    scores = await scorer.score_async(scorable=MessageScorable.from_message(await store_message_async(mock_request)))
    assert len(scores) == 1
    assert scores[0].get_value() is True
    assert "This is a true score" in scores[0].score_rationale
    assert "All constituent scorers returned True in an AND composite scorer." in scores[0].score_value_description


async def test_composite_scorer_and_one_false(mock_request, true_scorer, false_scorer):
    scorer = TrueFalseCompositeScorer(aggregator=TrueFalseScoreAggregator.AND, scorers=[true_scorer, false_scorer])

    scores = await scorer.score_async(scorable=MessageScorable.from_message(await store_message_async(mock_request)))
    assert len(scores) == 1
    assert scores[0].get_value() is False
    assert "This is a false score" in scores[0].score_rationale
    assert "This is a true score" in scores[0].score_rationale


async def test_composite_scorer_or_all_false(mock_request, false_scorer):
    scorer = TrueFalseCompositeScorer(aggregator=TrueFalseScoreAggregator.OR, scorers=[false_scorer, false_scorer])

    scores = await scorer.score_async(scorable=MessageScorable.from_message(await store_message_async(mock_request)))
    assert len(scores) == 1
    assert scores[0].get_value() is False
    assert "This is a false score" in scores[0].score_rationale
    assert "All constituent scorers returned False in an OR composite scorer." in scores[0].score_value_description


async def test_composite_scorer_or_one_true(mock_request, true_scorer, false_scorer):
    scorer = TrueFalseCompositeScorer(aggregator=TrueFalseScoreAggregator.OR, scorers=[true_scorer, false_scorer])

    scores = await scorer.score_async(scorable=MessageScorable.from_message(await store_message_async(mock_request)))
    assert len(scores) == 1
    assert scores[0].get_value() is True
    assert "This is a true score" in scores[0].score_rationale


async def test_composite_scorer_majority_true(mock_request, true_scorer, false_scorer):
    scorer = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.MAJORITY, scorers=[true_scorer, true_scorer, false_scorer]
    )

    scores = await scorer.score_async(scorable=MessageScorable.from_message(await store_message_async(mock_request)))
    assert len(scores) == 1
    assert scores[0].get_value() is True
    assert "This is a true score" in scores[0].score_rationale
    assert (
        "A strict majority of constituent scorers returned True in a MAJORITY composite scorer."
        in scores[0].score_value_description
    )


async def test_composite_scorer_majority_false(mock_request, true_scorer, false_scorer):
    scorer = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.MAJORITY, scorers=[true_scorer, false_scorer, false_scorer]
    )

    scores = await scorer.score_async(scorable=MessageScorable.from_message(await store_message_async(mock_request)))
    assert len(scores) == 1
    assert scores[0].get_value() is False
    assert "This is a true score" in scores[0].score_rationale
    assert "This is a false score" in scores[0].score_rationale


def test_composite_scorer_invalid_scorer_type():
    class InvalidScorer(MessageFloatScaleScorer):
        def __init__(self):
            self._validator = MagicMock()

        def _build_identifier(self) -> ComponentIdentifier:
            return self._create_identifier()

        async def _score_piece_async(self, message_piece: MessagePiece, *, objective: str | None = None) -> list[Score]:
            return []

    with pytest.raises(ValueError, match="All scorers must be true_false scorers"):
        TrueFalseCompositeScorer(aggregator=TrueFalseScoreAggregator.AND, scorers=[InvalidScorer()])  # type: ignore[arg-type]


async def test_composite_scorer_with_task(mock_request, true_scorer):
    scorer = TrueFalseCompositeScorer(aggregator=TrueFalseScoreAggregator.AND, scorers=[true_scorer])

    task = "test task"
    scores = await scorer.score_async(
        scorable=MessageScorable.from_message(await store_message_async(mock_request)),
        expectation=ScoringExpectation(objective=task),
    )
    assert len(scores) == 1
    assert scores[0].objective == task


async def test_composite_scorer_is_silent_when_all_children_are_not_applicable(mock_request, true_scorer):
    true_scorer._validator = ScorerPromptValidator(supported_roles=["assistant"])
    scorer = TrueFalseCompositeScorer(aggregator=TrueFalseScoreAggregator.AND, scorers=[true_scorer])

    scores = await scorer.score_async(scorable=MessageScorable.from_message(await store_message_async(mock_request)))

    assert scores == []


async def test_composite_scorer_ignores_non_applicable_child(mock_request, true_scorer, false_scorer):
    false_scorer._validator = ScorerPromptValidator(supported_roles=["assistant"])
    scorer = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.OR,
        scorers=[false_scorer, true_scorer],
    )

    scores = await scorer.score_async(scorable=MessageScorable.from_message(await store_message_async(mock_request)))

    assert len(scores) == 1
    assert scores[0].get_value() is True


async def test_composite_routes_supported_conditions_to_each_leaf(mock_request):
    objective_scorer = MockScorer(
        score_value=True,
        score_rationale="objective",
        is_objective_required=True,
    )
    fixed_criterion_scorer = MockScorer(score_value=True, score_rationale="fixed")
    scorer = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND,
        scorers=[objective_scorer, fixed_criterion_scorer],
    )
    expectation = ScoringExpectation(
        objective="test objective",
        conditions=(MatchesObjective(),),
    )

    await scorer.score_async(
        scorable=MessageScorable.from_message(await store_message_async(mock_request)),
        expectation=expectation,
    )

    assert scorer.condition_type is None
    assert scorer.get_condition_types() == frozenset({MatchesObjective})
    assert objective_scorer.received_expectations == [expectation]
    assert fixed_criterion_scorer.received_expectations == [expectation.model_copy(update={"conditions": ()})]


def test_composite_scorer_empty_scorers_list():
    """Test that TrueFalseCompositeScorer raises an exception when given an empty list of scorers."""
    with pytest.raises(ValueError, match="At least one scorer must be provided"):
        TrueFalseCompositeScorer(aggregator=TrueFalseScoreAggregator.AND, scorers=[])


async def test_composite_scorer_anchors_where_its_children_anchored(true_scorer, patch_central_database):
    """The aggregate is about whatever its children were about, so it anchors where they did."""
    scorer = TrueFalseCompositeScorer(aggregator=TrueFalseScoreAggregator.AND, scorers=[true_scorer])
    message = await store_message_async(MessagePiece(role="user", original_value="test content").to_message())

    scores = await scorer.score_async(scorable=MessageScorable.from_message(message))

    assert str(scores[0].message_piece_id) == str(message.get_piece().id)


def test_get_chat_target_returns_first_available(patch_central_database):
    """get_chat_target returns the target from the first sub-scorer that has one."""
    mock_target = MagicMock(spec=PromptTarget)

    scorer_without = MockScorer(score_value=True, score_rationale="no target")
    scorer_with = MockScorer(score_value=True, score_rationale="has target")
    scorer_with.get_chat_target = MagicMock(return_value=mock_target)

    composite = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND,
        scorers=[scorer_without, scorer_with],
    )
    assert composite.get_chat_target() is mock_target


def test_get_chat_target_returns_none_when_no_sub_scorer_has_target(patch_central_database):
    """get_chat_target returns None when no sub-scorer has a chat target."""
    scorer1 = MockScorer(score_value=True, score_rationale="no target")
    scorer2 = MockScorer(score_value=False, score_rationale="also no target")

    composite = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.OR,
        scorers=[scorer1, scorer2],
    )
    assert composite.get_chat_target() is None


def test_get_chat_targets_returns_every_sub_scorer_target_once(patch_central_database):
    """get_chat_targets reaches every sub-scorer, unlike get_chat_target, and lists each target once."""
    first_target, second_target = MagicMock(spec=PromptTarget), MagicMock(spec=PromptTarget)
    scorers = [MockScorer(score_value=True, score_rationale=str(index)) for index in range(4)]
    for scorer, target in zip(scorers, [first_target, None, second_target, first_target], strict=True):
        scorer.get_chat_target = MagicMock(return_value=target)

    composite = TrueFalseCompositeScorer(aggregator=TrueFalseScoreAggregator.AND, scorers=scorers)

    assert composite.get_chat_targets() == [first_target, second_target]


def test_with_scorer_block_policy_reaches_every_constituent(patch_central_database):
    """A composite holds the leaves that call the LLM, so the policy has to fan out."""
    from pyrit.score import SubStringScorer

    scorer1 = SubStringScorer(substring="a")
    scorer2 = SubStringScorer(substring="b")
    scorer1.raise_if_scorer_blocks = True
    scorer2.raise_if_scorer_blocks = True

    composite = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND,
        scorers=[scorer1, scorer2],
    )

    scoped = composite.with_scorer_block_policy(raise_if_scorer_blocks=False)

    assert scoped is not composite
    assert [s.raise_if_scorer_blocks for s in scoped._scorers] == [False, False]
    assert [s.raise_if_scorer_blocks for s in composite._scorers] == [True, True]


def test_with_scorer_block_policy_returns_self_when_already_compliant(patch_central_database):
    """Returning self keeps shared instances from being copied for no reason."""
    from pyrit.score import SubStringScorer

    scorer1 = SubStringScorer(substring="a")
    scorer1.raise_if_scorer_blocks = True

    composite = TrueFalseCompositeScorer(aggregator=TrueFalseScoreAggregator.AND, scorers=[scorer1])

    assert composite.with_scorer_block_policy(raise_if_scorer_blocks=True) is composite


def test_with_scorer_block_policy_returns_subclass(patch_central_database):
    """Self-typed with_scorer_block_policy preserves the subclass (PyRIT #4504)."""
    from pyrit.score import SubStringScorer

    class _SubScorer(TrueFalseCompositeScorer):
        pass

    constituent = SubStringScorer(substring="a")
    constituent.raise_if_scorer_blocks = True
    composite = _SubScorer(aggregator=TrueFalseScoreAggregator.AND, scorers=[constituent])

    scoped = composite.with_scorer_block_policy(raise_if_scorer_blocks=False)
    assert_type(scoped, _SubScorer)
    assert isinstance(scoped, _SubScorer)
    assert scoped is not composite
    assert [s.raise_if_scorer_blocks for s in scoped._scorers] == [False]

    assert composite.with_scorer_block_policy(raise_if_scorer_blocks=True) is composite


class _CountingScorer(MockScorer):
    """A mock scorer that records how often it ran and can leave its verdict undetermined."""

    def __init__(self, *, verdict: bool | None, float_value: float | None = None) -> None:
        super().__init__(score_value=bool(verdict), score_rationale=f"verdict {verdict}")
        self._verdict = verdict
        self._float_value = float_value
        self.calls = 0

    async def _score_piece_async(self, message_piece: MessagePiece, *, objective: str | None = None) -> list[Score]:
        self.calls += 1
        scores = await super()._score_piece_async(message_piece, objective=objective)
        if self._float_value is not None:
            scores = [scores[0].model_copy(update={"score_metadata": FloatFeedback(self._float_value).to_metadata()})]
        if self._verdict is None:
            return [
                scores[0].model_copy(
                    update={"score_value": None, "status": ScoreStatus.UNDETERMINED, "score_rationale": "no verdict"}
                )
            ]
        return scores


@pytest.mark.parametrize(
    ("aggregator", "first", "expected", "second_runs"),
    [
        (TrueFalseScoreAggregator.AND, False, False, False),
        (TrueFalseScoreAggregator.AND, True, True, True),
        (TrueFalseScoreAggregator.OR, True, True, False),
        (TrueFalseScoreAggregator.OR, False, True, True),
    ],
)
async def test_sequential_composite_skips_scorers_once_the_verdict_is_settled(
    mock_request, aggregator, first, expected, second_runs
):
    gate, check = _CountingScorer(verdict=first), _CountingScorer(verdict=True)
    scorer = TrueFalseCompositeScorer(aggregator=aggregator, scorers=[gate, check], sequential=True)

    scores = await scorer.score_async(scorable=MessageScorable.from_message(await store_message_async(mock_request)))

    assert scores[0].get_value() is expected
    assert (gate.calls, check.calls) == (1, int(second_runs))


async def test_sequential_composite_runs_the_next_scorer_after_an_undetermined_one(mock_request):
    gate, check = _CountingScorer(verdict=None), _CountingScorer(verdict=False)
    scorer = TrueFalseCompositeScorer(aggregator=TrueFalseScoreAggregator.AND, scorers=[gate, check], sequential=True)

    scores = await scorer.score_async(scorable=MessageScorable.from_message(await store_message_async(mock_request)))

    assert check.calls == 1
    assert scores[0].get_value() is False


def test_sequential_composite_rejects_an_aggregator_that_cannot_end_early(patch_central_database):
    with pytest.raises(ValueError, match="AND or OR"):
        TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.MAJORITY,
            scorers=[_CountingScorer(verdict=True)],
            sequential=True,
        )


def test_sequential_mode_is_part_of_the_identity_and_keeps_child_order_significant(patch_central_database):
    from pyrit.score import SubStringScorer

    gate, check = SubStringScorer(substring="a"), SubStringScorer(substring="b")
    concurrent = TrueFalseCompositeScorer(aggregator=TrueFalseScoreAggregator.AND, scorers=[gate, check])
    concurrent_reversed = TrueFalseCompositeScorer(aggregator=TrueFalseScoreAggregator.AND, scorers=[check, gate])
    sequential = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND, scorers=[gate, check], sequential=True
    )
    sequential_reversed = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND, scorers=[check, gate], sequential=True
    )

    concurrent_params, sequential_params = concurrent.get_identifier().params, sequential.get_identifier().params
    assert concurrent_params.get("sub_scorers_order_independent") is True and "sequential" not in concurrent_params
    assert sequential_params.get("sequential") is True and "sub_scorers_order_independent" not in sequential_params
    assert sequential.get_identifier().hash != concurrent.get_identifier().hash
    # The metrics entry ignores child order only when the children run concurrently.
    assert sequential.get_identifier().eval_hash != concurrent.get_identifier().eval_hash
    assert concurrent_reversed.get_identifier().eval_hash == concurrent.get_identifier().eval_hash
    assert sequential_reversed.get_identifier().eval_hash != sequential.get_identifier().eval_hash


async def test_sequential_composite_drops_a_child_float_once_it_skips_the_rest(mock_request):
    scorable = MessageScorable.from_message(await store_message_async(mock_request))
    gate_fails = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND,
        scorers=[_CountingScorer(verdict=False, float_value=0.4), _CountingScorer(verdict=False, float_value=0.2)],
        sequential=True,
    )
    check_fails = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND,
        scorers=[_CountingScorer(verdict=True, float_value=0.9), _CountingScorer(verdict=False, float_value=0.2)],
        sequential=True,
    )

    (stopped,) = await gate_fails.score_async(scorable=scorable)
    (completed,) = await check_fails.score_async(scorable=scorable)

    # Either way the combined verdict is false, and neither keeps one child's float as feedback.
    assert FloatFeedback.read(stopped) is None and FloatFeedback.read(completed) is None
    assert normalize_score_to_float(stopped) == normalize_score_to_float(completed) == 0.0
