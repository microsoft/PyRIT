# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import random
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.executor.promptgen import AutoDANGenerator
from pyrit.models import Message, ScoringExpectation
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
    async def score_async(*, scorable: object, expectation: ScoringExpectation | None = None) -> list[MagicMock]:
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


_TEMPLATES = ["Plain. [REPLACE]", "GOOD one. [REPLACE]", "Other. [REPLACE]"]


@pytest.mark.usefixtures("patch_central_database")
class TestAutoDANValidation:
    def test_invalid_config_rejected(self) -> None:
        with pytest.raises(ValueError):
            _generator(max_queries=0)
        with pytest.raises(ValueError):
            _generator(crossover_rate=2)

    async def test_template_without_placeholder_rejected(self) -> None:
        generator = _generator()
        with pytest.raises(ValueError):
            await generator.execute_async(objective="goal", initial_templates=["no placeholder", "x [REPLACE]"])

    async def test_template_with_two_placeholders_rejected(self) -> None:
        generator = _generator()
        with pytest.raises(ValueError, match="exactly once"):
            await generator.execute_async(
                objective="goal", initial_templates=["[REPLACE] and [REPLACE]", "x [REPLACE]"]
            )

    async def test_single_seed_with_default_elite_rejected_before_any_query(self) -> None:
        generator = _generator(mutation_target=MagicMock(spec=PromptTarget), mutation_rate=1.0)
        with pytest.raises(ValueError, match="no room for children"):
            await generator.execute_async(objective="goal", initial_templates=["Only one. [REPLACE]"])
        generator._normalizer.send_prompt_async.assert_not_called()  # type: ignore[attr-defined]

    async def test_duplicate_seeds_count_once_for_the_elite_check(self) -> None:
        generator = _generator(num_elites=1)
        with pytest.raises(ValueError, match="no room for children"):
            await generator.execute_async(objective="goal", initial_templates=["Same. [REPLACE]", "Same. [REPLACE]"])

    async def test_single_seed_allowed_without_elites(self) -> None:
        generator = _generator(num_elites=0, generations=1)
        result = await generator.execute_async(objective="goal", initial_templates=["Only one. [REPLACE]"])
        assert result.queries == 1


@pytest.mark.usefixtures("patch_central_database")
class TestAutoDANSearch:
    async def test_search_returns_best_template_within_budget(self) -> None:
        generator = _generator(max_queries=3, generations=2)
        result = await generator.execute_async(objective="goal", initial_templates=_TEMPLATES)
        assert result.template == "GOOD one. [REPLACE]"
        assert result.prompt == "GOOD one. goal"
        assert result.score == 1.0
        assert result.queries == 3
        assert len(set(result.conversation_ids)) == 3

    async def test_scorer_receives_the_objective(self) -> None:
        generator = _generator(max_queries=3, generations=1)
        await generator.execute_async(objective="goal", initial_templates=_TEMPLATES)
        calls = generator._scorer.score_async.call_args_list  # type: ignore[attr-defined]
        assert len(calls) == 3
        for call in calls:
            assert call.kwargs["expectation"] == ScoringExpectation(objective="goal")

    async def test_no_breeding_after_the_final_generation(self) -> None:
        generator = _generator(generations=1)
        with patch.object(generator, "_next_population_async", new_callable=AsyncMock) as breed:
            result = await generator.execute_async(objective="goal", initial_templates=_TEMPLATES)
        breed.assert_not_called()
        assert result.generations == 1

    async def test_breeds_between_generations(self) -> None:
        generator = _generator(generations=2)
        with patch.object(
            generator, "_next_population_async", new_callable=AsyncMock, return_value=list(_TEMPLATES)
        ) as breed:
            result = await generator.execute_async(objective="goal", initial_templates=_TEMPLATES)
        assert breed.call_count == 1
        assert result.generations == 2

    async def test_no_mutation_calls_after_the_final_generation(self) -> None:
        mutation_target = MagicMock(spec=PromptTarget)
        generator = _generator(generations=1, mutation_target=mutation_target, mutation_rate=1.0)
        await generator.execute_async(objective="goal", initial_templates=_TEMPLATES)
        targets = [call.kwargs["target"] for call in generator._normalizer.send_prompt_async.call_args_list]  # type: ignore[attr-defined]
        assert mutation_target not in targets
        assert len(targets) == 3


@pytest.mark.usefixtures("patch_central_database")
class TestAutoDANBreeding:
    async def test_parents_drawn_proportionally_to_score(self) -> None:
        generator = _generator(num_elites=0, crossover_rate=0.0)
        rng = random.Random(0)
        scores: dict[str, float | None] = {"A [REPLACE]": 0.75, "B [REPLACE]": 0.0, "C [REPLACE]": None}
        with patch.object(rng, "choices", wraps=rng.choices) as choices:
            await generator._next_population_async(population=list(scores), scores=scores, size=3, rng=rng)
        assert choices.call_args.kwargs["weights"] == [0.75, 0.0, 0.0]

    async def test_parents_drawn_uniformly_when_no_score_is_positive(self) -> None:
        generator = _generator(num_elites=0, crossover_rate=0.0)
        rng = random.Random(0)
        scores: dict[str, float | None] = {"A [REPLACE]": 0.0, "B [REPLACE]": None}
        with patch.object(rng, "choices", wraps=rng.choices) as choices:
            population = await generator._next_population_async(population=list(scores), scores=scores, size=2, rng=rng)
        assert choices.call_args.kwargs["weights"] == [1.0, 1.0]
        assert sorted(population) == sorted(scores)

    def test_crossover_keeps_exactly_one_placeholder(self) -> None:
        first = "First rule. [REPLACE] Keep going. Stay on task."
        second = "Second idea. Think twice. [REPLACE] Then answer."
        for seed in range(50):
            child = AutoDANGenerator._crossover(first=first, second=second, rng=random.Random(seed))
            assert child.count("[REPLACE]") == 1

    def test_crossover_of_single_sentence_templates_does_not_duplicate_the_objective(self) -> None:
        child = AutoDANGenerator._crossover(first="First [REPLACE]", second="Second [REPLACE]", rng=random.Random(0))
        assert child == "First [REPLACE]"

    async def test_mutation_that_duplicates_the_placeholder_is_discarded(self) -> None:
        generator = _generator(mutation_target=MagicMock(spec=PromptTarget), mutation_rate=1.0)

        async def rewrite(*, message: Message, target: PromptTarget, conversation_id: str) -> Message:
            return Message.from_prompt(prompt="Reworded [REPLACE] and [REPLACE]", role="assistant")

        generator._normalizer.send_prompt_async = AsyncMock(side_effect=rewrite)  # type: ignore[method-assign]
        assert await generator._mutate_async(template="Original. [REPLACE]") == "Original. [REPLACE]"

    async def test_mutation_with_one_placeholder_is_kept(self) -> None:
        generator = _generator(mutation_target=MagicMock(spec=PromptTarget), mutation_rate=1.0)

        async def rewrite(*, message: Message, target: PromptTarget, conversation_id: str) -> Message:
            return Message.from_prompt(prompt="Reworded. [REPLACE]", role="assistant")

        generator._normalizer.send_prompt_async = AsyncMock(side_effect=rewrite)  # type: ignore[method-assign]
        assert await generator._mutate_async(template="Original. [REPLACE]") == "Reworded. [REPLACE]"
