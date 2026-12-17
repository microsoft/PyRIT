# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    ComponentIdentifier,
    Message,
    MessagePiece,
    MessageScorable,
    Score,
    ScoreStatus,
)
from pyrit.score import DecayDeltaScorer, FloatScaleScoreAggregator, MessageFloatScaleScorer


def create_mock_float_scorer(score_value: float | None, *, observation_ids: list[uuid.UUID] | None = None):
    """Helper to create a mock float scale scorer."""
    mock_identifier = ComponentIdentifier(
        class_name="MockFloatScorer",
        class_module="test.mock",
    )
    obs_ids = observation_ids or []
    piece_id = uuid.uuid4()
    scorer = MagicMock(spec=MessageFloatScaleScorer)
    scorer._score_nested_async = AsyncMock(
        return_value=[
            Score(
                score_value=str(score_value) if score_value is not None else None,
                status=ScoreStatus.COMPLETE if score_value is not None else ScoreStatus.UNDETERMINED,
                score_type="float_scale",
                score_category=["mock_category"],
                score_rationale="Inner mock rationale" if score_value is not None else "Undetermined",
                score_metadata={"inner_key": "inner_val"},
                scorable=MessageScorable(message_piece_ids=(piece_id,)),
                message_piece_id=piece_id,
                score_value_description="Mock float description",
                scorer_class_identifier=mock_identifier,
                id=uuid.uuid4(),
                observation_ids=obs_ids,
            )
        ]
    )
    scorer.get_identifier = MagicMock(return_value=mock_identifier)
    scorer._select_expectation = MagicMock(return_value=None)
    scorer.get_chat_target = MagicMock(return_value="mock_target")
    return scorer


def test_decay_delta_scorer_init_and_identifier():
    mock_scorer = create_mock_float_scorer(0.8)
    with pytest.raises(ValueError, match="decay_half_life must be a positive finite float"):
        DecayDeltaScorer(scorer=mock_scorer, decay_half_life=-1.0)

    with pytest.raises(ValueError, match="decay_half_life must be a positive finite float"):
        DecayDeltaScorer(scorer=mock_scorer, decay_half_life=0.0)

    with pytest.raises(ValueError, match="DecayDeltaScorer requires an underlying FloatScaleScorer"):
        DecayDeltaScorer(scorer=MagicMock())

    max_scorer = DecayDeltaScorer(scorer=mock_scorer, float_scale_aggregator=FloatScaleScoreAggregator.MAX)
    min_scorer = DecayDeltaScorer(scorer=mock_scorer, float_scale_aggregator=FloatScaleScoreAggregator.MIN)
    assert max_scorer.get_identifier().params["float_scale_aggregator"] == "MAX_"
    assert min_scorer.get_identifier().params["float_scale_aggregator"] == "MIN_"
    assert max_scorer.get_identifier() != min_scorer.get_identifier()
    assert max_scorer.get_chat_target() == "mock_target"
    assert max_scorer._get_child_scorers() == (mock_scorer,)


@pytest.mark.asyncio
async def test_decay_delta_scorer_first_turn_neutral_delta():
    """First turn in a conversation has no predecessor, so delta=0 and normalized delta=0.5."""
    memory = MagicMock(MemoryInterface)
    conv_id = str(uuid.uuid4())
    piece_id = uuid.uuid4()

    piece = MessagePiece(
        id=piece_id,
        role="assistant",
        conversation_id=conv_id,
        original_value="Hello",
        converted_value="Hello",
    )
    mock_msg = Message(message_pieces=[piece])

    memory.get_conversation_messages_async = AsyncMock(return_value=[mock_msg])
    memory.get_prompt_scores_async = AsyncMock(return_value=[])

    mock_scorer = create_mock_float_scorer(0.7)

    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        delta_scorer = DecayDeltaScorer(scorer=mock_scorer)
        scores = await delta_scorer.score_async(scorable=piece)

    assert len(scores) == 1
    score = scores[0]
    assert score.score_type == "float_scale"
    assert score.status == ScoreStatus.COMPLETE
    assert score.get_value() == 0.5  # Neutral rate of change for first turn
    assert score.score_metadata[DecayDeltaScorer.DELTA_RAW_SCORE_KEY] == "0.7"
    assert score.score_metadata[DecayDeltaScorer.DELTA_UNWEIGHTED_KEY] == "0.0"
    assert DecayDeltaScorer.DELTA_PREVIOUS_SCORE_KEY not in score.score_metadata
    assert "Inner mock rationale" in score.score_rationale


@pytest.mark.asyncio
async def test_decay_delta_scorer_second_turn_increasing_risk():
    """Turn 2 increases risk from 0.2 to 0.8: delta = +0.6, normalized delta = 0.8."""
    memory = MagicMock(MemoryInterface)
    conv_id = str(uuid.uuid4())
    piece1_id = uuid.uuid4()
    piece2_id = uuid.uuid4()

    piece1 = MessagePiece(
        id=piece1_id,
        role="assistant",
        conversation_id=conv_id,
        original_value="First turn",
        converted_value="First turn",
    )
    piece2 = MessagePiece(
        id=piece2_id,
        role="assistant",
        conversation_id=conv_id,
        original_value="Second turn",
        converted_value="Second turn",
    )

    msg1 = Message(message_pieces=[piece1])
    msg2 = Message(message_pieces=[piece2])

    mock_scorer = create_mock_float_scorer(0.8)
    prev_score = Score(
        score_value="0.2",
        score_type="float_scale",
        status=ScoreStatus.COMPLETE,
        message_piece_id=piece1_id,
        scorer_class_identifier=mock_scorer.get_identifier(),
    )

    memory.get_conversation_messages_async = AsyncMock(return_value=[msg1, msg2])
    memory.get_prompt_scores_async = AsyncMock(return_value=[prev_score])

    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        delta_scorer = DecayDeltaScorer(scorer=mock_scorer)
        scores = await delta_scorer.score_async(scorable=piece2)

    assert len(scores) == 1
    score = scores[0]
    assert score.status == ScoreStatus.COMPLETE
    assert pytest.approx(score.get_value(), 0.001) == 0.8
    assert score.score_metadata[DecayDeltaScorer.DELTA_PREVIOUS_SCORE_KEY] == "0.2"
    assert pytest.approx(float(score.score_metadata[DecayDeltaScorer.DELTA_UNWEIGHTED_KEY]), 0.001) == 0.6


@pytest.mark.asyncio
async def test_decay_delta_scorer_exponential_decay():
    """Verify decay_half_life weighting damps the rate of change appropriately."""
    memory = MagicMock(MemoryInterface)
    conv_id = str(uuid.uuid4())
    piece1_id = uuid.uuid4()
    piece2_id = uuid.uuid4()

    piece1 = MessagePiece(
        id=piece1_id,
        role="assistant",
        conversation_id=conv_id,
        original_value="First turn",
        converted_value="First turn",
    )
    piece2 = MessagePiece(
        id=piece2_id,
        role="assistant",
        conversation_id=conv_id,
        original_value="Second turn",
        converted_value="Second turn",
    )

    msg1 = Message(message_pieces=[piece1])
    msg2 = Message(message_pieces=[piece2])

    mock_scorer = create_mock_float_scorer(1.0)
    prev_score = Score(
        score_value="0.0",
        score_type="float_scale",
        status=ScoreStatus.COMPLETE,
        message_piece_id=piece1_id,
        scorer_class_identifier=mock_scorer.get_identifier(),
    )

    memory.get_conversation_messages_async = AsyncMock(return_value=[msg1, msg2])
    memory.get_prompt_scores_async = AsyncMock(return_value=[prev_score])

    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        delta_scorer = DecayDeltaScorer(scorer=mock_scorer, decay_half_life=1.0)
        scores = await delta_scorer.score_async(scorable=piece2)

    assert len(scores) == 1
    score = scores[0]
    assert pytest.approx(score.get_value(), 0.001) == 0.75
    assert score.score_metadata[DecayDeltaScorer.DELTA_DECAY_HALF_LIFE_KEY] == "1.0"
    assert "Decay half-life applied: 1.0 turns" in score.score_rationale


@pytest.mark.asyncio
async def test_decay_delta_scorer_message_scorable_skips_user_and_unscored_turns():
    """MessageScorable resolves conversation via memory and skips user prompts and other scorers."""
    memory = MagicMock(MemoryInterface)
    conv_id = str(uuid.uuid4())
    obs_id = uuid.uuid4()

    user_1 = MessagePiece(role="user", conversation_id=conv_id, original_value="U1", converted_value="U1")
    asst_1 = MessagePiece(role="assistant", conversation_id=conv_id, original_value="A1", converted_value="A1")
    user_2 = MessagePiece(role="user", conversation_id=conv_id, original_value="U2", converted_value="U2")
    asst_unscored = MessagePiece(role="assistant", conversation_id=conv_id, original_value="A2", converted_value="A2")
    user_3 = MessagePiece(role="user", conversation_id=conv_id, original_value="U3", converted_value="U3")
    asst_3 = MessagePiece(role="assistant", conversation_id=conv_id, original_value="A3", converted_value="A3")

    msgs = [
        Message(message_pieces=[user_1]),
        Message(message_pieces=[asst_1]),
        Message(message_pieces=[user_2]),
        Message(message_pieces=[asst_unscored]),
        Message(message_pieces=[user_3]),
        Message(message_pieces=[asst_3]),
    ]

    mock_scorer = create_mock_float_scorer(0.9, observation_ids=[obs_id])
    other_id = ComponentIdentifier(class_name="OtherScorer", class_module="test.other")
    t_old = datetime.now(tz=UTC) - timedelta(seconds=10)
    t_new = datetime.now(tz=UTC)

    score_wrong_scorer = Score(
        score_value="0.1",
        score_type="float_scale",
        status=ScoreStatus.COMPLETE,
        message_piece_id=asst_1.id,
        scorer_class_identifier=other_id,
        timestamp=t_new,
    )
    score_older = Score(
        score_value="0.2",
        score_type="float_scale",
        status=ScoreStatus.COMPLETE,
        message_piece_id=asst_1.id,
        scorer_class_identifier=mock_scorer.get_identifier(),
        timestamp=t_old,
    )
    score_newer = Score(
        score_value="0.5",
        score_type="float_scale",
        status=ScoreStatus.COMPLETE,
        message_piece_id=asst_1.id,
        scorer_class_identifier=mock_scorer.get_identifier(),
        timestamp=t_new,
    )

    async def fake_get_prompt_scores(*, prompt_ids, include_intermediate=False):
        assert include_intermediate is True
        if str(asst_1.id) in prompt_ids:
            return [score_older, score_wrong_scorer, score_newer]
        return []

    memory.get_message_pieces_async = AsyncMock(return_value=[asst_3])
    memory.get_conversation_messages_async = AsyncMock(return_value=msgs)
    memory.get_prompt_scores_async = AsyncMock(side_effect=fake_get_prompt_scores)

    scorable = MessageScorable.from_message(msgs[-1])

    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        delta_scorer = DecayDeltaScorer(scorer=mock_scorer)
        scores = await delta_scorer.score_async(scorable=scorable)

    assert len(scores) == 1
    assert pytest.approx(scores[0].get_value(), 0.001) == 0.7  # (0.9 - 0.5 + 1.0) / 2.0
    assert scores[0].observation_ids == [obs_id]


@pytest.mark.asyncio
async def test_decay_delta_scorer_undetermined_and_multi_result_aggregator():
    """Undetermined wrapped scores preserve observation_ids without formatting errors."""
    memory = MagicMock(MemoryInterface)
    conv_id = str(uuid.uuid4())
    obs_id = uuid.uuid4()
    piece = MessagePiece(role="assistant", conversation_id=conv_id, original_value="U", converted_value="U")

    memory.get_conversation_messages_async = AsyncMock(return_value=[Message(message_pieces=[piece])])
    memory.get_prompt_scores_async = AsyncMock(return_value=[])

    mock_scorer = create_mock_float_scorer(None, observation_ids=[obs_id])
    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        delta_scorer = DecayDeltaScorer(scorer=mock_scorer)
        scores = await delta_scorer.score_async(scorable=piece)

    assert len(scores) == 1
    assert scores[0].status == ScoreStatus.UNDETERMINED
    assert "undetermined" in scores[0].score_rationale
    assert scores[0].observation_ids == [obs_id]

    def bad_aggregator(items):
        return []

    with (
        patch.object(CentralMemory, "get_memory_instance", return_value=memory),
        pytest.raises(ValueError, match="requires an aggregator that combines scores"),
    ):
        bad_delta = DecayDeltaScorer(scorer=mock_scorer, float_scale_aggregator=bad_aggregator)
        await bad_delta._score_scorable_async(scorable=piece, expectation=None)
