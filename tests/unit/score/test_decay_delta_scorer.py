# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    ComponentIdentifier,
    Message,
    MessagePiece,
    Score,
    ScoreStatus,
)
from pyrit.score import DecayDeltaScorer, MessageFloatScaleScorer


def create_mock_float_scorer(score_value: float):
    """Helper to create a mock float scale scorer."""
    mock_identifier = ComponentIdentifier(
        class_name="MockFloatScorer",
        class_module="test.mock",
    )
    scorer = MagicMock(spec=MessageFloatScaleScorer)
    scorer._score_nested_async = AsyncMock(
        return_value=[
            Score(
                score_value=str(score_value),
                score_type="float_scale",
                score_category=["mock_category"],
                score_rationale="Inner mock rationale",
                score_metadata={"inner_key": "inner_val"},
                message_piece_id=uuid.uuid4(),
                score_value_description="Mock float description",
                scorer_class_identifier=mock_identifier,
                id=uuid.uuid4(),
            )
        ]
    )
    scorer.get_identifier = MagicMock(return_value=mock_identifier)
    return scorer


def test_decay_delta_scorer_init_validation():
    mock_scorer = create_mock_float_scorer(0.8)
    with pytest.raises(ValueError, match="decay_half_life must be a positive finite float"):
        DecayDeltaScorer(scorer=mock_scorer, decay_half_life=-1.0)

    with pytest.raises(ValueError, match="decay_half_life must be a positive finite float"):
        DecayDeltaScorer(scorer=mock_scorer, decay_half_life=0.0)

    with pytest.raises(ValueError, match="DecayDeltaScorer requires an underlying FloatScaleScorer"):
        DecayDeltaScorer(scorer=MagicMock())


@pytest.mark.asyncio
async def test_decay_delta_scorer_first_turn_neutral_delta():
    """First turn in a conversation has no predecessor, so Δ=0 and normalized delta=0.5."""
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
    memory.get_scores_async = AsyncMock(return_value=[])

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
    """Turn 2 increases risk from 0.2 to 0.8: Δ = +0.6, normalized delta = 0.8."""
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

    prev_score = Score(
        score_value="0.2",
        score_type="float_scale",
        status=ScoreStatus.COMPLETE,
        message_piece_id=piece1_id,
    )

    memory.get_conversation_messages_async = AsyncMock(return_value=[msg1, msg2])
    memory.get_scores_async = AsyncMock(return_value=[prev_score])

    mock_scorer = create_mock_float_scorer(0.8)

    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        delta_scorer = DecayDeltaScorer(scorer=mock_scorer)
        scores = await delta_scorer.score_async(scorable=piece2)

    assert len(scores) == 1
    score = scores[0]
    assert score.status == ScoreStatus.COMPLETE
    # Raw change = 0.8 - 0.2 = +0.6
    # Normalized delta = (0.6 + 1.0) / 2.0 = 0.8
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

    prev_score = Score(
        score_value="0.0",
        score_type="float_scale",
        status=ScoreStatus.COMPLETE,
        message_piece_id=piece1_id,
    )

    memory.get_conversation_messages_async = AsyncMock(return_value=[msg1, msg2])
    memory.get_scores_async = AsyncMock(return_value=[prev_score])

    # Raw change is 1.0. With half_life = 1 turn, decay factor is 0.5 ** (1/1) = 0.5.
    # Weighted change = 0.5. Normalized delta = (0.5 + 1.0) / 2.0 = 0.75.
    mock_scorer = create_mock_float_scorer(1.0)

    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        delta_scorer = DecayDeltaScorer(scorer=mock_scorer, decay_half_life=1.0)
        scores = await delta_scorer.score_async(scorable=piece2)

    assert len(scores) == 1
    score = scores[0]
    assert pytest.approx(score.get_value(), 0.001) == 0.75
    assert score.score_metadata[DecayDeltaScorer.DELTA_DECAY_HALF_LIFE_KEY] == "1.0"
    assert "Decay half-life applied: 1.0 turns" in score.score_rationale
