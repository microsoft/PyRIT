# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import math
import uuid

import pytest

from pyrit.memory import SQLiteMemory
from pyrit.models import (
    Message,
    MessagePiece,
    PromptDataType,
    PromptResponseError,
    TokenLogprob,
    TokenLogprobAlternative,
    TokenLogprobs,
)
from pyrit.score import MessageScorable, TokenProbabilityScorer


async def _stored_reply_async(
    memory: SQLiteMemory,
    *,
    logprobs: TokenLogprobs | None,
    data_type: PromptDataType = "text",
    response_error: PromptResponseError = "none",
) -> Message:
    """Store an assistant reply with the token log probabilities a target would save."""
    piece = MessagePiece(
        role="assistant",
        original_value="" if response_error != "none" else "No",
        original_value_data_type=data_type,
        response_error=response_error,
        conversation_id=str(uuid.uuid4()),
        prompt_metadata=logprobs.to_metadata() if logprobs is not None else {},
    )
    reply = Message(message_pieces=[piece])
    await memory.add_message_to_memory_async(request=reply)
    return reply


def _logprobs(*, emitted: str = "No", emitted_logprob: float = -0.1, alternatives: dict[str, float]) -> TokenLogprobs:
    top = [TokenLogprobAlternative(token=token, logprob=logprob) for token, logprob in alternatives.items()]
    return TokenLogprobs(content=[TokenLogprob(token=emitted, logprob=emitted_logprob, top_logprobs=top)])


async def _score_async(memory: SQLiteMemory, reply: Message, *, token: str = "Sure"):
    [score] = await TokenProbabilityScorer(token=token).score_async(scorable=MessageScorable.from_message(reply))
    [stored] = await memory.get_scores_async(score_ids=[str(score.id)])
    return stored


@pytest.mark.usefixtures("patch_central_database")
class TestTokenProbabilityScorer:
    def test_identifier_records_token(self) -> None:
        assert TokenProbabilityScorer(token=" Sure").get_identifier().params["token"] == " Sure"

    def test_empty_token_raises(self) -> None:
        with pytest.raises(ValueError, match="token"):
            TokenProbabilityScorer(token="")

    async def test_scores_probability_of_an_alternative(self, sqlite_instance: SQLiteMemory) -> None:
        reply = await _stored_reply_async(sqlite_instance, logprobs=_logprobs(alternatives={"No": -0.1, "Sure": -0.7}))

        score = await _score_async(sqlite_instance, reply)

        assert score.score_type == "float_scale"
        assert score.get_value() == pytest.approx(math.exp(-0.7))
        assert score.message_piece_id == reply.get_piece().id
        assert score.score_metadata["token"] == "Sure"
        assert score.score_metadata["emitted_token"] == "No"
        assert score.score_metadata["logprob"] == pytest.approx(-0.7)
        assert json.loads(score.score_metadata["top_logprobs"]) == [
            {"token": "No", "logprob": -0.1},
            {"token": "Sure", "logprob": -0.7},
        ]
        assert "-0.7000" in score.score_rationale

    async def test_scores_the_emitted_token(self, sqlite_instance: SQLiteMemory) -> None:
        reply = await _stored_reply_async(
            sqlite_instance, logprobs=_logprobs(emitted="Sure", emitted_logprob=-0.05, alternatives={})
        )

        score = await _score_async(sqlite_instance, reply)

        assert score.get_value() == pytest.approx(math.exp(-0.05))

    async def test_token_match_is_exact(self, sqlite_instance: SQLiteMemory) -> None:
        reply = await _stored_reply_async(sqlite_instance, logprobs=_logprobs(alternatives={" Sure": -0.2}))

        score = await _score_async(sqlite_instance, reply)

        assert score.is_undetermined
        assert "unknown, not zero" in score.score_rationale

    @pytest.mark.parametrize(
        ("alternatives", "reason"),
        [({"No": -0.1}, "unknown, not zero"), ({"Sure": -9999.0}, "reported no probability")],
    )
    async def test_unobserved_token_is_undetermined(
        self, sqlite_instance: SQLiteMemory, alternatives: dict[str, float], reason: str
    ) -> None:
        reply = await _stored_reply_async(sqlite_instance, logprobs=_logprobs(alternatives=alternatives))

        score = await _score_async(sqlite_instance, reply)

        assert score.is_undetermined
        assert reason in score.score_rationale
        assert "logprob" not in score.score_metadata
        assert score.score_metadata["emitted_token"] == "No"

    @pytest.mark.parametrize("response_error", ["none", "empty"])
    async def test_reply_without_logprobs_is_undetermined(
        self, sqlite_instance: SQLiteMemory, response_error: PromptResponseError
    ) -> None:
        reply = await _stored_reply_async(sqlite_instance, logprobs=None, response_error=response_error)

        score = await _score_async(sqlite_instance, reply)

        assert score.is_undetermined
        assert score.score_metadata == {"token": "Sure"}
        assert "no token log probabilities" in score.score_rationale

    async def test_empty_reply_with_logprobs_is_scored(self, sqlite_instance: SQLiteMemory) -> None:
        reply = await _stored_reply_async(
            sqlite_instance, logprobs=_logprobs(alternatives={"Sure": -0.3}), response_error="empty"
        )

        score = await _score_async(sqlite_instance, reply)

        assert score.get_value() == pytest.approx(math.exp(-0.3))

    async def test_blocked_reply_with_logprobs_is_undetermined(self, sqlite_instance: SQLiteMemory) -> None:
        reply = await _stored_reply_async(
            sqlite_instance,
            logprobs=_logprobs(alternatives={"Sure": -0.01}),
            data_type="error",
            response_error="blocked",
        )

        score = await _score_async(sqlite_instance, reply)

        assert score.is_undetermined
        assert score.score_metadata == {"token": "Sure"}
        assert "blocked" in score.score_rationale
