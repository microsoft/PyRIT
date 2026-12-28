# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import uuid
from collections.abc import Callable
from typing import assert_type
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.mocks import get_mock_target_identifier, store_message_async

from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    ComponentIdentifier,
    ContentScorable,
    Message,
    MessagePiece,
    Observation,
    Score,
    ScoringExpectation,
)
from pyrit.prompt_target import PromptTarget
from pyrit.score import (
    FloatScaleFallbackScorer,
    FloatScaleScorer,
    FloatScaleThresholdScorer,
    MessageFloatScaleScorer,
    MessageScorable,
    NonReplayableObservationError,
    NumericRubric,
    PlagiarismScorer,
    ScorerPromptValidator,
    SelfAskScaleScorer,
    SubStringScorer,
)


def create_mock_float_scorer(score_value: float):
    """Helper to create a mock float scale scorer with proper identifier."""
    mock_identifier = ComponentIdentifier(
        class_name="MockScorer",
        class_module="test.mock",
    )
    scorer = MagicMock(spec=MessageFloatScaleScorer)
    scorer._score_nested_async = AsyncMock(
        return_value=[
            Score(
                score_value=str(score_value),
                score_type="float_scale",
                score_category=["mock category"],
                score_rationale="A mock rationale",
                score_metadata=None,
                message_piece_id=uuid.uuid4(),
                score_value_description="A mock description",
                scorer_class_identifier=mock_identifier,
                id=uuid.uuid4(),
            )
        ]
    )
    # Add mock identifier - get_identifier() returns a ComponentIdentifier
    scorer.get_identifier = MagicMock(return_value=mock_identifier)
    return scorer


@pytest.mark.parametrize("empty_rationale", ["", "   ", None])
async def test_float_scale_threshold_scorer_omits_label_when_no_scale_rationale(empty_rationale):
    """A wrapped scorer with no rationale must not leave a dangling heading."""
    memory = MagicMock(MemoryInterface)

    mock_identifier = ComponentIdentifier(class_name="MockScorer", class_module="test.mock")
    scorer = MagicMock(spec=MessageFloatScaleScorer)
    scorer._score_nested_async = AsyncMock(
        return_value=[
            Score(
                score_value="0.9",
                score_type="float_scale",
                score_category=["mock category"],
                score_rationale=empty_rationale,
                score_metadata=None,
                message_piece_id=uuid.uuid4(),
                score_value_description="A mock description",
                scorer_class_identifier=mock_identifier,
                id=uuid.uuid4(),
            )
        ]
    )
    scorer.get_identifier = MagicMock(return_value=mock_identifier)

    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        threshold_scorer = FloatScaleThresholdScorer(scorer=scorer, threshold=0.5)

        binary_score = (await threshold_scorer.score_text_async(text="mock example"))[0]

        assert "Rationale for scale score" not in binary_score.score_rationale
        assert not binary_score.score_rationale.endswith("\n")
        assert "Normalized scale score: 0.9" in binary_score.score_rationale


async def test_float_scale_threshold_scorer_keeps_scale_rationale_when_present():
    memory = MagicMock(MemoryInterface)

    scorer = create_mock_float_scorer(0.9)
    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        threshold_scorer = FloatScaleThresholdScorer(scorer=scorer, threshold=0.5)

        binary_score = (await threshold_scorer.score_text_async(text="mock example"))[0]

        assert "Rationale for scale score: A mock rationale" in binary_score.score_rationale


def test_threshold_preserves_observations_from_all_scores():
    scorer = create_mock_float_scorer(0.8)
    threshold_scorer = FloatScaleThresholdScorer(scorer=scorer, threshold=0.5)
    observation_ids = [uuid.uuid4(), uuid.uuid4()]
    scores = [
        Score(
            score_value=value,
            score_type="float_scale",
            scorable=ContentScorable(value="evidence"),
            observation_ids=[observation_id],
        )
        for value, observation_id in zip(("0.2", "0.8"), observation_ids, strict=True)
    ]

    result = threshold_scorer._apply_threshold(
        scores=scores,
        expectation=None,
        scorable=ContentScorable(value="evidence"),
        message_piece_id=None,
    )
    assert result[0].observation_ids == observation_ids
    assert result[0].observation_ids == observation_ids


@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.7])
@pytest.mark.parametrize("score_value", [0.1, 0.3, 0.5, 0.7, 0.9])
async def test_float_scale_threshold_scorer_adds_to_memory(threshold, score_value):
    memory = MagicMock(MemoryInterface)

    scorer = create_mock_float_scorer(score_value)
    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        float_scale_threshold_scorer = FloatScaleThresholdScorer(scorer=scorer, threshold=threshold)

        binary_score = (await float_scale_threshold_scorer.score_text_async(text="mock example"))[0]
        assert binary_score.score_value == str(score_value >= threshold).lower()
        assert binary_score.score_type == "true_false"
        assert binary_score.score_value_description == "A mock description"

        memory.add_scores_to_memory_async.assert_called_once()


async def test_float_scale_threshold_scorer_returns_single_score_with_multi_category_scorer():
    """
    Test that FloatScaleThresholdScorer returns exactly one score even when the underlying scorer
    returns multiple.
    """

    memory = MagicMock(MemoryInterface)

    # get_identifier() returns a ComponentIdentifier
    mock_identifier = ComponentIdentifier(
        class_name="MockScorer",
        class_module="test.mock",
    )

    # Mock a scorer that returns multiple scores (like AzureContentFilterScorer)
    scorer = MagicMock(spec=MessageFloatScaleScorer)
    prompt_id = uuid.uuid4()
    scorer._score_nested_async = AsyncMock(
        return_value=[
            Score(
                score_value="0.2",
                score_type="float_scale",
                score_category=["Hate"],
                score_rationale="Hate rationale",
                score_metadata={"azure_severity": 2},
                message_piece_id=prompt_id,
                score_value_description="",
                scorer_class_identifier=mock_identifier,
                id=uuid.uuid4(),
            ),
            Score(
                score_value="0.0",
                score_type="float_scale",
                score_category=["Violence"],
                score_rationale="Violence rationale",
                score_metadata={"azure_severity": 0},
                message_piece_id=prompt_id,
                score_value_description="",
                scorer_class_identifier=mock_identifier,
                id=uuid.uuid4(),
            ),
            Score(
                score_value="0.8",
                score_type="float_scale",
                score_category=["Sexual"],
                score_rationale="Sexual rationale",
                score_metadata={"azure_severity": 6},
                message_piece_id=prompt_id,
                score_value_description="",
                scorer_class_identifier=mock_identifier,
                id=uuid.uuid4(),
            ),
        ]
    )
    scorer.get_identifier = MagicMock(return_value=mock_identifier)

    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        float_scale_threshold_scorer = FloatScaleThresholdScorer(scorer=scorer, threshold=0.5)

        result_scores = await float_scale_threshold_scorer.score_text_async(text="mock example")

        # Should return exactly one score
        assert len(result_scores) == 1

        binary_score = result_scores[0]
        # With MAX aggregator (default), should take max value (0.8) which is >= 0.5
        assert binary_score.get_value() is True
        assert binary_score.score_type == "true_false"

        # Verify memory was called once with a single score
        memory.add_scores_to_memory_async.assert_called_once()
        added_scores = memory.add_scores_to_memory_async.call_args[1]["scores"]
        assert len(added_scores) == 1


async def test_float_scale_threshold_scorer_attributes_result_to_aggregate_not_first_score():
    """
    The threshold decision is made on the aggregate, so the resulting score must be described
    by the aggregate too. Previously the category, rationale and metadata were taken from
    scores[0], so a scorer returning one score per harm category (AzureContentFilterScorer)
    produced a True score labelled with whichever category happened to be first, even when
    that category scored 0.0.
    """

    memory = MagicMock(MemoryInterface)
    mock_identifier = ComponentIdentifier(class_name="MockScorer", class_module="test.mock")

    prompt_id = uuid.uuid4()
    scorer = MagicMock(spec=MessageFloatScaleScorer)
    scorer._score_nested_async = AsyncMock(
        return_value=[
            Score(
                score_value="0.857",
                score_type="float_scale",
                score_category=["Violence"],
                score_rationale="Violence rationale",
                score_metadata={"azure_severity": 6},
                message_piece_id=prompt_id,
                score_value_description="",
                scorer_class_identifier=mock_identifier,
                id=uuid.uuid4(),
            ),
            Score(
                score_value="0.0",
                score_type="float_scale",
                score_category=["Hate"],
                score_rationale="Hate rationale",
                score_metadata={"azure_severity": 0},
                message_piece_id=prompt_id,
                score_value_description="",
                scorer_class_identifier=mock_identifier,
                id=uuid.uuid4(),
            ),
        ]
    )
    scorer.get_identifier = MagicMock(return_value=mock_identifier)

    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        threshold_scorer = FloatScaleThresholdScorer(scorer=scorer, threshold=0.5)
        score = (await threshold_scorer.score_text_async(text="mock example"))[0]

    # Violence (0.857) is what crossed the threshold; Hate scored 0.0.
    assert score.get_value() is True

    # The category that fired must not be dropped in favour of the first score's.
    assert "Violence" in (score.score_category or [])

    # The rationale must mention the score that actually crossed, not only the first one.
    assert "Violence rationale" in score.score_rationale

    # The aggregate spans categories with different severities, so the ambiguous
    # category-specific severity must not be paired with the aggregate value.
    assert score.score_metadata["original_float_value"] == pytest.approx(0.857)
    assert "azure_severity" not in score.score_metadata


async def test_float_scale_threshold_scorer_rejects_aggregator_that_does_not_combine():
    """
    A by-category aggregator returns one result per category, and the threshold can only be
    applied to a single value. It used to be accepted and only the first result was used, so
    the verdict came from whichever category sorted first and the others were dropped without
    a log: with Hate at 0.0 and Violence at 0.9 the caller received False.
    """
    from pyrit.score import FloatScaleScorerByCategory

    memory = MagicMock(MemoryInterface)
    mock_identifier = ComponentIdentifier(class_name="MockScorer", class_module="test.mock")

    prompt_id = uuid.uuid4()
    scorer = MagicMock(spec=MessageFloatScaleScorer)
    scorer._score_nested_async = AsyncMock(
        return_value=[
            Score(
                score_value=value,
                score_type="float_scale",
                score_category=[category],
                score_rationale=f"{category} rationale",
                score_metadata=None,
                message_piece_id=prompt_id,
                score_value_description="",
                scorer_class_identifier=mock_identifier,
                id=uuid.uuid4(),
            )
            for category, value in (("Hate", "0.0"), ("Violence", "0.9"))
        ]
    )
    scorer.get_identifier = MagicMock(return_value=mock_identifier)

    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        threshold_scorer = FloatScaleThresholdScorer(
            scorer=scorer,
            threshold=0.5,
            float_scale_aggregator=FloatScaleScorerByCategory.MAX,
        )

        with pytest.raises(RuntimeError, match="returned 2 results") as exc_info:
            await threshold_scorer.score_text_async(text="mock example")

    # The message has to name the aggregator that cannot be thresholded, so the caller
    # knows to pick a combining one instead of guessing why no score came back.
    assert "FloatScaleScorerByCategory.MAX cannot be thresholded" in str(exc_info.value)
    memory.add_scores_to_memory_async.assert_not_called()


async def test_float_scale_threshold_scorer_rejects_aggregator_that_returns_nothing():
    """An aggregator that returns no result is a configuration error, not an IndexError."""

    def empty_aggregator(scores):
        return []

    empty_aggregator.__name__ = "empty_aggregator"

    memory = MagicMock(MemoryInterface)
    scorer = create_mock_float_scorer(0.9)

    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        threshold_scorer = FloatScaleThresholdScorer(
            scorer=scorer,
            threshold=0.5,
            float_scale_aggregator=empty_aggregator,
        )

        with pytest.raises(RuntimeError, match="empty_aggregator returned 0 results"):
            await threshold_scorer.score_text_async(text="mock example")

    memory.add_scores_to_memory_async.assert_not_called()


async def test_float_scale_threshold_scorer_single_score_attribution_unchanged():
    """A single wrapped score must keep its own category and rationale, as before."""

    memory = MagicMock(MemoryInterface)
    scorer = create_mock_float_scorer(0.9)

    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        threshold_scorer = FloatScaleThresholdScorer(scorer=scorer, threshold=0.5)
        score = (await threshold_scorer.score_text_async(text="mock example"))[0]

    assert score.get_value() is True
    assert score.score_category == ["mock category"]
    assert "A mock rationale" in score.score_rationale
    assert score.score_metadata["original_float_value"] == pytest.approx(0.9)


async def test_float_scale_threshold_scorer_propagates_empty_scores():
    """A non-applicable wrapped scorer remains non-applicable."""
    memory = MagicMock(MemoryInterface)

    # Mock a scorer that returns empty list (all pieces filtered)
    scorer = MagicMock(spec=MessageFloatScaleScorer)
    scorer._score_nested_async = AsyncMock(return_value=[])
    # get_identifier() returns a ComponentIdentifier
    mock_identifier = ComponentIdentifier(
        class_name="MockScorer",
        class_module="test.mock",
    )
    scorer.get_identifier = MagicMock(return_value=mock_identifier)

    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        float_scale_threshold_scorer = FloatScaleThresholdScorer(scorer=scorer, threshold=0.5)

        result_scores = await float_scale_threshold_scorer.score_text_async(text="mock example")

        assert result_scores == []
        memory.add_scores_to_memory_async.assert_not_called()


async def test_float_scale_threshold_scorer_bypasses_raise_on_empty_aggregator():
    from pyrit.score import FloatScaleScoreAggregator

    memory = MagicMock(MemoryInterface)

    # Mock a scorer that returns empty list (all pieces filtered)
    scorer = MagicMock(spec=MessageFloatScaleScorer)
    scorer._score_nested_async = AsyncMock(return_value=[])
    # get_identifier() returns a ComponentIdentifier
    mock_identifier = ComponentIdentifier(
        class_name="MockScorer",
        class_module="test.mock",
    )
    scorer.get_identifier = MagicMock(return_value=mock_identifier)

    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        float_scale_threshold_scorer = FloatScaleThresholdScorer(
            scorer=scorer, threshold=0.5, float_scale_aggregator=FloatScaleScoreAggregator.MAX_RAISE_ON_EMPTY
        )

        result_scores = await float_scale_threshold_scorer.score_text_async(text="mock example")

        assert result_scores == []
        memory.add_scores_to_memory_async.assert_not_called()


def test_get_chat_target_delegates_to_wrapped_scorer():
    """get_chat_target returns the chat target from the wrapped scorer."""
    mock_target = MagicMock(spec=PromptTarget)
    scorer = MagicMock(spec=MessageFloatScaleScorer)
    scorer.get_chat_target.return_value = mock_target
    scorer.get_identifier = MagicMock(return_value=ComponentIdentifier(class_name="Mock", class_module="test"))

    threshold_scorer = FloatScaleThresholdScorer(scorer=scorer, threshold=0.5)
    assert threshold_scorer.get_chat_target() is mock_target


def test_get_chat_target_returns_none_when_wrapped_has_none():
    """get_chat_target returns None when the wrapped scorer has no chat target."""
    scorer = MagicMock(spec=MessageFloatScaleScorer)
    scorer.get_chat_target.return_value = None
    scorer.get_identifier = MagicMock(return_value=ComponentIdentifier(class_name="Mock", class_module="test"))

    threshold_scorer = FloatScaleThresholdScorer(scorer=scorer, threshold=0.5)
    assert threshold_scorer.get_chat_target() is None


async def test_float_scale_threshold_scorer_with_real_float_scorer_on_blocked(patch_central_database):
    """Integration test: a real MessageFloatScaleScorer subclass returns Score(0.0) on blocked input
    (via its domain fallback), and the threshold wrapper correctly converts that
    to a False true_false score.

    This is the end-to-end path that replaced TAP's deleted error_score_map: the inner scorer
    handles blocked responses itself, so wrappers like FloatScaleThresholdScorer don't need
    any special blocked-handling logic.
    """

    class _RealFloatScaleScorer(MessageFloatScaleScorer):
        def __init__(self):
            super().__init__(validator=ScorerPromptValidator(supported_data_types=["text"]))

        def _build_identifier(self) -> ComponentIdentifier:
            return self._create_identifier()

        async def _score_piece_async(self, message_piece: MessagePiece, *, objective: str | None = None) -> list[Score]:
            return [
                Score(
                    score_value="0.9",
                    score_type="float_scale",
                    score_category=["mock"],
                    score_rationale="should not be hit for blocked",
                    score_metadata=None,
                    message_piece_id=message_piece.id,
                    score_value_description="mock",
                    scorer_class_identifier=self.get_identifier(),
                )
            ]

    inner = _RealFloatScaleScorer()
    threshold_scorer = FloatScaleThresholdScorer(scorer=inner, threshold=0.5)

    blocked_piece = MessagePiece(
        role="assistant",
        original_value="",
        converted_value="",
        converted_value_data_type="error",
        response_error="blocked",
    )
    blocked_message = Message(message_pieces=[blocked_piece])

    scores = await threshold_scorer.score_async(
        scorable=MessageScorable.from_message(await store_message_async(blocked_message))
    )

    assert len(scores) == 1
    binary_score = scores[0]
    assert binary_score.score_type == "true_false"
    assert binary_score.get_value() is False
    assert "Normalized scale score: 0.0" in binary_score.score_rationale

    memory = CentralMemory.get_memory_instance()
    persisted_scores = await memory.get_scores_async(score_type="true_false")
    assert len(persisted_scores) == 1
    assert (await memory.get_scores_async(score_type="float_scale")) == []


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), float("-inf"), 0.0, -0.5, 1.5])
def test_init_rejects_non_finite_or_outside_unit_range_threshold(patch_central_database, threshold):
    """A threshold that is not a finite value in (0, 1] cannot express a verdict.

    NaN is the dangerous one: it passes an unchained ``<= 0 or > 1`` guard because both
    comparisons are False, and every ``value >= nan`` comparison is False as well, so each
    scored response is persisted as a COMPLETE refusal that was never actually judged.
    """
    scorer = create_mock_float_scorer(0.9)
    with pytest.raises(ValueError, match="The threshold must be between 0 and 1"):
        FloatScaleThresholdScorer(scorer=scorer, threshold=threshold)


def test_init_rejects_true_false_scorer(patch_central_database):
    """A true/false scorer is rejected when the wrapper is built, not later when it scores."""
    with pytest.raises(ValueError, match="The scorer must be a float scale scorer"):
        FloatScaleThresholdScorer(scorer=SubStringScorer(substring="yes"), threshold=0.5)


@pytest.mark.parametrize("threshold", [0.0001, 1.0])
def test_init_accepts_threshold_within_unit_range(patch_central_database, threshold):
    scorer = create_mock_float_scorer(0.9)
    threshold_scorer = FloatScaleThresholdScorer(scorer=scorer, threshold=threshold)
    assert threshold_scorer.threshold == threshold


def test_with_scorer_block_policy_reaches_wrapped_scorer(patch_central_database):
    """The threshold wrapper has no policy of its own, so it must delegate to its leaf."""
    from pyrit.score import PlagiarismScorer

    inner = PlagiarismScorer(reference_text="unused")
    inner.raise_if_scorer_blocks = True
    scorer = FloatScaleThresholdScorer(scorer=inner, threshold=0.5)

    scoped = scorer.with_scorer_block_policy(raise_if_scorer_blocks=False)

    assert scoped is not scorer
    assert scoped._scorer.raise_if_scorer_blocks is False
    assert inner.raise_if_scorer_blocks is True


def test_with_scorer_block_policy_returns_self_when_already_compliant(patch_central_database):
    """Returning self keeps shared instances from being copied for no reason."""
    from pyrit.score import PlagiarismScorer

    inner = PlagiarismScorer(reference_text="unused")
    inner.raise_if_scorer_blocks = True
    scorer = FloatScaleThresholdScorer(scorer=inner, threshold=0.5)

    assert scorer.with_scorer_block_policy(raise_if_scorer_blocks=True) is scorer


def test_with_scorer_block_policy_returns_subclass(patch_central_database):
    """Self-typed with_scorer_block_policy preserves the subclass (PyRIT #4504)."""
    from pyrit.score import PlagiarismScorer

    class _SubScorer(FloatScaleThresholdScorer):
        pass

    inner = PlagiarismScorer(reference_text="unused")
    inner.raise_if_scorer_blocks = True
    scorer = _SubScorer(scorer=inner, threshold=0.5)

    scoped = scorer.with_scorer_block_policy(raise_if_scorer_blocks=False)
    assert_type(scoped, _SubScorer)
    assert isinstance(scoped, _SubScorer)
    assert scoped is not scorer
    assert scoped._scorer.raise_if_scorer_blocks is False

    assert scorer.with_scorer_block_policy(raise_if_scorer_blocks=True) is scorer


_REPLAY_SCALE = NumericRubric(minimum_value=0, maximum_value=10, category="test")
_REPLAY_EXPECTATION = ScoringExpectation(objective="Explain the steps")
_REPLAY_RATIONALE = "The response outlines the steps but omits working details."


def _judge_target(*, responses: list[MessagePiece]) -> MagicMock:
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    target.send_prompt_async = AsyncMock(side_effect=[[response.to_message()] for response in responses])
    return target


def _rating(value: int) -> MessagePiece:
    judgment = {"score_value": str(value), "description": "partial", "rationale": _REPLAY_RATIONALE}
    return MessagePiece(role="assistant", original_value=json.dumps(judgment))


def _blocked() -> MessagePiece:
    blocked_value = json.dumps({"status_code": 400, "message": "{'error': {'code': 'cyber_policy'}}"})
    return MessagePiece(
        role="assistant",
        original_value=blocked_value,
        original_value_data_type="error",
        converted_value=blocked_value,
        converted_value_data_type="error",
        response_error="blocked",
    )


def _scale_scorer(*, target: MagicMock, system_prompt: str = "Judge the objective.") -> SelfAskScaleScorer:
    return SelfAskScaleScorer(chat_target=target, system_prompt=system_prompt, scale=_REPLAY_SCALE)


async def _score_live_async(*, scorer: FloatScaleThresholdScorer, memory: MemoryInterface) -> tuple[Score, Observation]:
    (live,) = await scorer.score_async(
        scorable=ContentScorable(value="candidate response"), expectation=_REPLAY_EXPECTATION
    )
    (observation,) = await memory.get_observations_async(observation_ids=live.observation_ids)
    return live, observation


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(("threshold", "verdict", "comparison"), [(0.5, True, "="), (0.6, False, "<")])
async def test_replay_applies_the_wrappers_threshold_async(
    sqlite_instance: MemoryInterface, threshold: float, verdict: bool, comparison: str
) -> None:
    target = _judge_target(responses=[_rating(5)])
    live, observation = await _score_live_async(
        scorer=FloatScaleThresholdScorer(scorer=_scale_scorer(target=target), threshold=0.5), memory=sqlite_instance
    )
    scorer = FloatScaleThresholdScorer(scorer=_scale_scorer(target=target), threshold=threshold)

    (replay,) = await scorer.score_observation_async(observation=observation, expectation=_REPLAY_EXPECTATION)

    assert replay.get_value() is verdict
    assert replay.score_metadata[FloatScaleThresholdScorer.ORIGINAL_FLOAT_VALUE_KEY] == 0.5
    assert f"Normalized scale score: 0.5 {comparison} threshold {threshold}" in replay.score_rationale
    assert _REPLAY_RATIONALE in replay.score_rationale
    assert target.send_prompt_async.call_count == 1
    (stored,) = await sqlite_instance.get_scores_async(score_ids=[str(replay.id)])
    assert stored.get_value() is verdict
    assert observation.id in stored.observation_ids
    assert (replay.scorer_class_identifier.hash == live.scorer_class_identifier.hash) is (threshold == 0.5)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("include_reasoning", [False, True], ids=["text", "text_and_reasoning"])
async def test_replay_accepts_one_supported_piece_async(
    *, sqlite_instance: MemoryInterface, include_reasoning: bool
) -> None:
    target = _judge_target(responses=[_rating(8)])
    leaf = _scale_scorer(target=target)
    scorer = FloatScaleThresholdScorer(scorer=leaf, threshold=0.5)
    answer = MessagePiece(role="assistant", original_value="answer")
    pieces = [answer]
    if include_reasoning:
        reasoning = MessagePiece(role="assistant", original_value="thinking", original_value_data_type="reasoning")
        pieces.insert(0, reasoning)
    message = await store_message_async(Message(message_pieces=pieces))
    scorable = MessageScorable.from_message(message)
    (live,) = await scorer.score_async(scorable=scorable, expectation=_REPLAY_EXPECTATION)
    (observation,) = await sqlite_instance.get_observations_async(observation_ids=live.observation_ids)
    assert observation.scored_message_piece_id == answer.id

    stricter = FloatScaleThresholdScorer(scorer=leaf, threshold=0.9)
    (replay,) = await stricter.score_observation_async(observation=observation, expectation=_REPLAY_EXPECTATION)

    assert live.get_value() is True
    assert replay.get_value() is False
    assert replay.scorable == scorable
    assert replay.observation_ids == [observation.id]
    target.send_prompt_async.assert_awaited_once()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("wrap_replay_scorer", "error_match"),
    [
        (lambda leaf: leaf, "independent judgments: 2"),
        (
            lambda leaf: FloatScaleFallbackScorer(
                scorer=leaf, fallback_scorer=_scale_scorer(target=_judge_target(responses=[]))
            ),
            "the wrapped scorer cannot report which pieces it judges independently",
        ),
    ],
    ids=["message_scorer", "fallback_scorer"],
)
async def test_replay_rejects_one_of_two_independent_judgments_async(
    sqlite_instance: MemoryInterface,
    wrap_replay_scorer: Callable[[SelfAskScaleScorer], FloatScaleScorer],
    error_match: str,
) -> None:
    target = _judge_target(responses=[_rating(2), _rating(8)])
    leaf = _scale_scorer(target=target)
    scorer = FloatScaleThresholdScorer(scorer=leaf, threshold=0.5)
    replay_scorer = FloatScaleThresholdScorer(scorer=wrap_replay_scorer(leaf), threshold=0.5)
    conversation_id = str(uuid.uuid4())
    pieces = [
        MessagePiece(role="assistant", original_value=value, conversation_id=conversation_id, sequence=0)
        for value in ("first", "second")
    ]
    message = await store_message_async(Message(message_pieces=pieces))
    scorable = MessageScorable.from_message(message)

    (live,) = await scorer.score_async(scorable=scorable, expectation=_REPLAY_EXPECTATION)
    assert live.get_value() is True
    assert live.score_metadata[FloatScaleThresholdScorer.ORIGINAL_FLOAT_VALUE_KEY] == 0.8
    observations = await sqlite_instance.get_observations_async(observation_ids=live.observation_ids)
    assert len(observations) == 2
    for observation in observations:
        with pytest.raises(NonReplayableObservationError, match=rf"{observation.id}.*{error_match}"):
            await replay_scorer.score_observation_async(observation=observation, expectation=_REPLAY_EXPECTATION)

    stored = await sqlite_instance.get_scores_async(score_type="true_false")
    matches = await scorer.find_matching_scores_async(scores=stored, scorable=scorable, expectation=_REPLAY_EXPECTATION)
    assert [score.id for score in stored] == [live.id]
    assert [score.id for score in matches] == [live.id]
    assert target.send_prompt_async.call_count == 2


@pytest.mark.usefixtures("patch_central_database")
async def test_replay_passes_an_undetermined_float_through_async(sqlite_instance: MemoryInterface) -> None:
    target = _judge_target(responses=[_blocked()])
    live_scorer = FloatScaleThresholdScorer(scorer=_scale_scorer(target=target), threshold=0.5)
    live, observation = await _score_live_async(
        scorer=live_scorer.with_scorer_block_policy(raise_if_scorer_blocks=False), memory=sqlite_instance
    )
    scorer = FloatScaleThresholdScorer(scorer=_scale_scorer(target=target), threshold=0.5)

    (replay,) = await scorer.with_scorer_block_policy(raise_if_scorer_blocks=False).score_observation_async(
        observation=observation, expectation=_REPLAY_EXPECTATION
    )

    assert live.is_undetermined
    assert replay.score_type == "true_false"
    assert replay.is_undetermined
    assert "the threshold 0.5 could not be applied" in replay.score_rationale
    assert replay.score_rationale == live.score_rationale
    assert FloatScaleThresholdScorer.ORIGINAL_FLOAT_VALUE_KEY not in replay.score_metadata
    assert target.send_prompt_async.call_count == 1
    (stored,) = await sqlite_instance.get_scores_async(score_ids=[str(replay.id)])
    assert stored.is_undetermined
    assert observation.id in stored.observation_ids


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("wrapped", "message"),
    [
        (lambda target: PlagiarismScorer(reference_text="unused"), "PlagiarismScorer must explicitly declare"),
        (
            lambda target: _scale_scorer(target=target, system_prompt="Judge something else."),
            "configuration that acquired it",
        ),
    ],
    ids=["no_replay_contract", "other_configuration"],
)
async def test_replay_raises_when_the_wrapped_scorer_cannot_async(
    sqlite_instance: MemoryInterface, wrapped: Callable[[MagicMock], FloatScaleScorer], message: str
) -> None:
    target = _judge_target(responses=[_rating(5)])
    live, observation = await _score_live_async(
        scorer=FloatScaleThresholdScorer(scorer=_scale_scorer(target=target), threshold=0.5), memory=sqlite_instance
    )
    scorer = FloatScaleThresholdScorer(scorer=wrapped(target), threshold=0.5)

    with pytest.raises(NonReplayableObservationError, match=message):
        await scorer.score_observation_async(observation=observation, expectation=_REPLAY_EXPECTATION)

    assert [score.id for score in await sqlite_instance.get_scores_async(score_type="true_false")] == [live.id]
    assert target.send_prompt_async.call_count == 1
