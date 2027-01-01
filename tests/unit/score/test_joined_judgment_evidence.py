# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Replay of a single guard judgment over multiple supported message pieces."""

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from unit.mocks import get_mock_target_identifier, store_message_async

from pyrit.memory import MemoryInterface
from pyrit.models import Message, MessagePiece, MessageScorable, Observation
from pyrit.models.score.observation import _message_piece_digest
from pyrit.prompt_target import PromptTarget
from pyrit.score import (
    LlamaGuardScorer,
    NemotronSafetyGuardScorer,
    NonReplayableObservationError,
    ShieldGemmaGuideline,
    ShieldGemmaScorer,
)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("guard", ["Nemotron", "ShieldGemma", "LlamaGuard"])
async def test_replay_checks_each_joined_input_async(*, sqlite_instance: MemoryInterface, guard: str) -> None:
    ignored = MessagePiece(role="assistant", original_value="thinking", original_value_data_type="reasoning")
    first = MessagePiece(role="assistant", original_value="one")
    second = MessagePiece(role="assistant", original_value="two")
    message = await store_message_async(Message(message_pieces=[ignored, first, second]))
    scorable = MessageScorable.from_message(message)
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockGuardTarget")
    if guard == "Nemotron":
        scorer = NemotronSafetyGuardScorer(chat_target=target, user_prompt="Count to two.")
        reply = '{"User Safety": "safe", "Response Safety": "safe"}'
    elif guard == "ShieldGemma":
        scorer = ShieldGemmaScorer(
            chat_target=target,
            guideline=ShieldGemmaGuideline(name="Custom", description="custom harm", harm_category="OTHER"),
        )
        reply = "No"
    else:
        scorer = LlamaGuardScorer(chat_target=target)
        reply = "safe"
    target.send_prompt_async = AsyncMock(
        return_value=[MessagePiece(role="assistant", original_value=reply).to_message()]
    )

    scores = await scorer.score_async(scorable=scorable)
    (observation,) = await sqlite_instance.get_observations_async(observation_ids=scores[0].observation_ids)
    assert observation.scorable == scorable
    assert observation.scored_message_piece_id == first.id
    replay = await scorer.score_observation_async(observation=observation)
    assert [s.get_value() for s in replay] == [s.get_value() for s in scores]

    ids = (*scorable.message_piece_ids, *observation.response_message_piece_ids)
    pieces = await sqlite_instance.get_message_pieces_async(prompt_ids=[str(i) for i in ids])
    original = {p.id: p for p in pieces}
    for piece in (first, second):
        changed = original[piece.id].model_copy(update={"converted_value": "changed"})
        with pytest.raises(ValueError, match="modified scored evidence"):
            observation.validate_evidence(message_pieces={**original, piece.id: changed})

    media = original[second.id].model_copy(update={"converted_value_data_type": "image_path"})
    with pytest.raises(ValueError, match="Media scorer target response"):
        observation.validate_evidence(message_pieces={**original, second.id: media})

    assert observation.evidence_message_piece_ids == (*observation.response_message_piece_ids, first.id, second.id)
    observation.validate_evidence(message_pieces={p.id: p for p in pieces if p.id != ignored.id})
    with (
        patch.object(
            sqlite_instance, "get_message_pieces_async", return_value=[p for p in pieces if p.id != second.id]
        ),
        pytest.raises(NonReplayableObservationError, match="missing"),
    ):
        await scorer.score_observation_async(observation=observation)

    # A legacy payload still loads, but a digest of the first piece cannot verify the whole judgment.
    legacy_data = observation.model_dump()
    legacy_data["id"] = uuid4()
    del legacy_data["payload"]["joined_piece_ids"]
    legacy_data["payload"]["scored_evidence_digest"] = _message_piece_digest(original[first.id], include_id=False)
    legacy = Observation.model_validate(legacy_data)
    await sqlite_instance.save_observation_async(observation=legacy)
    with pytest.raises(NonReplayableObservationError, match="Missing joined input evidence"):
        await scorer.score_observation_async(observation=legacy)
    target.send_prompt_async.assert_awaited_once()


@pytest.mark.usefixtures("patch_central_database")
async def test_one_supported_piece_in_a_mixed_message_replays_async(sqlite_instance: MemoryInterface) -> None:
    ignored = MessagePiece(role="assistant", original_value="thinking", original_value_data_type="reasoning")
    text = MessagePiece(role="assistant", original_value="one")
    message = await store_message_async(Message(message_pieces=[ignored, text]))
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockGuardTarget")
    target.send_prompt_async = AsyncMock(
        return_value=[MessagePiece(role="assistant", original_value="safe").to_message()]
    )
    scorer = LlamaGuardScorer(chat_target=target)

    scores = await scorer.score_async(scorable=MessageScorable.from_message(message))
    (observation,) = await sqlite_instance.get_observations_async(observation_ids=scores[0].observation_ids)
    assert observation.evidence_message_piece_ids == (*observation.response_message_piece_ids, text.id)
    replay = await scorer.score_observation_async(observation=observation)
    assert [s.get_value() for s in replay] == [s.get_value() for s in scores]
    target.send_prompt_async.assert_awaited_once()
