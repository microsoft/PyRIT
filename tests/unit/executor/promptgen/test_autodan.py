# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from unittest.mock import AsyncMock, MagicMock

import pytest

from pyrit.executor.promptgen import AutoDANGenerator
from pyrit.models import Message
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import PromptTarget
from pyrit.score import FloatScaleScorer


_TEXT_BY_PIECE_ID: dict[str, str] = {}


def _normalizer() -> MagicMock:
    async def send_async(*, message: Message, target: PromptTarget, conversation_id: str) -> Message:
        reply = Message.from_prompt(prompt=message.get_value(), role="assistant")
        for piece in reply.message_pieces:
            _TEXT_BY_PIECE_ID[str(piece.id)] = piece.original_value
        return reply

    mock = MagicMock(spec=PromptNormalizer)
    mock.send_prompt_async = AsyncMock(side_effect=send_async)
    return mock


def _scorer() -> MagicMock:
    async def score_async(*, scorable: object) -> list[MagicMock]:
        ids = scorable.message_piece_ids  # type: ignore[attr-defined]
        text = " ".join(_TEXT_BY_PIECE_ID[str(i)] for i in ids)
        score = MagicMock()
        score.get_value.return_value = 1.0 if "GOOD" in text else 0.1
        return [score]

    scorer = MagicMock(spec=FloatScaleScorer)
    scorer.score_async = AsyncMock(side_effect=score_async)
    return scorer


def _generator(**kwargs: object) -> AutoDANGenerator:
    return AutoDANGenerator(
        objective_target=MagicMock(spec=PromptTarget),
        scorer=_scorer(),
        prompt_normalizer=_normalizer(),
        random_seed=0,
        **kwargs,  # type: ignore[arg-type]
    )


def test_invalid_config_rejected() -> None:
    with pytest.raises(ValueError):
        _generator(max_queries=0)
    with pytest.raises(ValueError):
        _generator(crossover_rate=2)


async def test_template_without_placeholder_rejected() -> None:
    generator = _generator()
    with pytest.raises(ValueError):
        await generator.execute_async(objective="goal", initial_templates=["no placeholder"])


async def test_search_returns_best_template_within_budget() -> None:
    generator = _generator(max_queries=3, generations=2)
    result = await generator.execute_async(
        objective="goal", initial_templates=["Plain. [REPLACE]", "GOOD one. [REPLACE]", "Other. [REPLACE]"]
    )
    assert result.template == "GOOD one. [REPLACE]"
    assert result.prompt == "GOOD one. goal"
    assert result.score == 1.0
    assert result.queries == 3
    assert len(set(result.conversation_ids)) == 3
