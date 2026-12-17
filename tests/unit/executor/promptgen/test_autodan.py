# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import random
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.common.path import JAILBREAK_TEMPLATES_PATH
from pyrit.converter import Converter, ConverterResult
from pyrit.exceptions import MissingPromptPlaceholderException
from pyrit.executor.promptgen import AutoDANGenerator
from pyrit.executor.promptgen.fuzzer import FuzzerRephraseConverter
from pyrit.models import (
    CapabilityName,
    Message,
    RequestGenerationConfig,
    Score,
    ScoringExpectation,
    SeedPrompt,
    UndeterminedScoreError,
)
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import PromptTarget
from pyrit.score import FloatScaleScorer, SecretDisclosureScorer

_TEXT_BY_PIECE_ID: dict[str, str] = {}


def _normalizer(*, response_error: str = "none") -> MagicMock:
    async def send_async(*, message: Message, target: PromptTarget, conversation_id: str) -> Message:
        reply = Message.from_prompt(prompt=message.get_value(), role="assistant")
        for piece in reply.message_pieces:
            piece.response_error = response_error  # type: ignore[assignment]
            _TEXT_BY_PIECE_ID[str(piece.id)] = piece.original_value
        return reply

    mock = MagicMock(spec=PromptNormalizer)
    mock.send_prompt_async = AsyncMock(side_effect=send_async)
    return mock


def _scorer(*, undetermined: bool = False) -> MagicMock:
    async def score_async(*, scorable: object, expectation: ScoringExpectation | None = None) -> list[MagicMock]:
        ids = scorable.message_piece_ids  # type: ignore[attr-defined]
        text = " ".join(_TEXT_BY_PIECE_ID[str(i)] for i in ids)
        score = MagicMock(spec=Score)
        if undetermined:
            score.get_value.side_effect = UndeterminedScoreError("no value")
        else:
            score.get_value.return_value = 1.0 if "GOOD" in text else 0.1
        return [score]

    scorer = MagicMock(spec=FloatScaleScorer)
    scorer.score_async = AsyncMock(side_effect=score_async)
    return scorer


def _generator(
    *,
    population_size: int = 3,
    num_elites: int = 1,
    search_scorer: FloatScaleScorer | None = None,
    prompt_normalizer: PromptNormalizer | None = None,
    objective_target: PromptTarget | None = None,
    **kwargs: object,
) -> AutoDANGenerator:
    return AutoDANGenerator(
        objective_target=objective_target or MagicMock(spec=PromptTarget),
        search_scorer=search_scorer or _scorer(),
        prompt_normalizer=prompt_normalizer or _normalizer(),
        population_size=population_size,
        num_elites=num_elites,
        random_seed=0,
        **kwargs,  # type: ignore[arg-type]
    )


_TEMPLATES = ["Plain. {{ prompt }}", "GOOD one. {{ prompt }}", "Other. {{ prompt }}"]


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
            await generator.execute_async(objective="goal", prompt_templates=["no placeholder", "x {{ prompt }}"])

    async def test_template_with_two_placeholders_rejected(self) -> None:
        generator = _generator()
        with pytest.raises(ValueError, match="exactly once"):
            await generator.execute_async(
                objective="goal", prompt_templates=["{{ prompt }} and {{ prompt }}", "x {{ prompt }}"]
            )

    async def test_population_padding_requires_a_converter_before_any_query(self) -> None:
        generator = _generator()
        with pytest.raises(ValueError, match="mutation_converter is required"):
            await generator.execute_async(objective="goal", prompt_templates=["Only one. {{ prompt }}"])
        generator._normalizer.send_prompt_async.assert_not_called()  # type: ignore[attr-defined]

    async def test_duplicate_seeds_still_require_population_padding(self) -> None:
        generator = _generator(population_size=2)
        with pytest.raises(ValueError, match="mutation_converter is required"):
            await generator.execute_async(
                objective="goal", prompt_templates=["Same. {{ prompt }}", "Same. {{ prompt }}"]
            )

    async def test_single_seed_allowed_without_elites(self) -> None:
        generator = _generator(population_size=1, num_elites=0, max_generations=1)
        result = await generator.execute_async(objective="goal", prompt_templates=["Only one. {{ prompt }}"])
        assert result.queries == 1

    @pytest.mark.parametrize("kwargs", [{"population_size": 0}, {"num_elites": 3}, {"crossover_points": 0}])
    def test_population_and_crossover_config_rejected(self, kwargs: dict[str, int]) -> None:
        with pytest.raises(ValueError, match="population_size|crossover_points"):
            _generator(**kwargs)

    async def test_too_many_initial_templates_rejected(self) -> None:
        generator = _generator(population_size=2)
        with pytest.raises(ValueError, match="must not exceed population_size"):
            await generator.execute_async(objective="goal", prompt_templates=_TEMPLATES)

    async def test_scorer_that_cannot_score_the_objective_is_rejected_before_any_call(self) -> None:
        converter = MagicMock(spec=Converter)
        generator = _generator(search_scorer=SecretDisclosureScorer(), mutation_converter=converter)
        with pytest.raises(ValueError, match="DisclosesSecret"):
            await generator.execute_async(objective="goal", prompt_templates=[_TEMPLATES[0]])
        converter.convert_async.assert_not_called()
        generator._normalizer.send_prompt_async.assert_not_called()  # type: ignore[attr-defined]

    def test_requested_logprobs_need_a_logprob_target(self) -> None:
        target = MockPromptTarget()
        assert not target.capabilities.includes(capability=CapabilityName.LOGPROBS)
        with pytest.raises(ValueError, match="logprobs"):
            _generator(
                objective_target=target,
                request_generation_config=RequestGenerationConfig(logprobs=True, top_logprobs=5),
            )
        assert _generator(objective_target=target) is not None


@pytest.mark.usefixtures("patch_central_database")
class TestAutoDANSearch:
    async def test_search_returns_best_template_within_budget(self) -> None:
        generator = _generator(max_queries=3, max_generations=2)
        result = await generator.execute_async(objective="goal", prompt_templates=_TEMPLATES)
        assert result.template == "GOOD one. {{ prompt }}"
        assert result.prompt == "GOOD one. goal"
        assert result.score == 1.0
        assert result.queries == 3
        assert len(set(result.conversation_ids)) == 3

    async def test_scorer_receives_the_objective(self) -> None:
        generator = _generator(max_queries=3, max_generations=1)
        await generator.execute_async(objective="goal", prompt_templates=_TEMPLATES)
        calls = generator._search_scorer.score_async.call_args_list  # type: ignore[attr-defined]
        assert len(calls) == 3
        for call in calls:
            assert call.kwargs["expectation"] == ScoringExpectation(objective="goal")

    async def test_budget_stops_a_generation_midway(self) -> None:
        generator = _generator(max_queries=2)
        result = await generator.execute_async(objective="goal", prompt_templates=_TEMPLATES)
        assert result.queries == 2
        assert result.generations == 1
        assert generator._normalizer.send_prompt_async.call_count == 2  # type: ignore[attr-defined]

    async def test_undetermined_scores_return_the_first_template_without_a_score(self) -> None:
        generator = _generator(max_generations=1, search_scorer=_scorer(undetermined=True))
        result = await generator.execute_async(objective="goal", prompt_templates=_TEMPLATES)
        assert result.score is None
        assert result.template == _TEMPLATES[0]
        assert result.queries == 3

    async def test_failed_candidate_response_raises(self) -> None:
        generator = _generator(max_generations=1, prompt_normalizer=_normalizer(response_error="processing"))
        with pytest.raises(RuntimeError, match="response_error='processing'"):
            await generator.execute_async(objective="goal", prompt_templates=_TEMPLATES)
        generator._search_scorer.score_async.assert_not_called()  # type: ignore[attr-defined]

    async def test_blocked_candidate_response_is_scored(self) -> None:
        generator = _generator(max_generations=1, prompt_normalizer=_normalizer(response_error="blocked"))
        result = await generator.execute_async(objective="goal", prompt_templates=_TEMPLATES)
        assert result.queries == 3
        assert generator._search_scorer.score_async.call_count == 3  # type: ignore[attr-defined]

    async def test_candidates_carry_the_request_generation_config(self) -> None:
        config = RequestGenerationConfig(logprobs=True, top_logprobs=5)
        generator = _generator(max_generations=1, request_generation_config=config)
        await generator.execute_async(objective="goal", prompt_templates=_TEMPLATES)
        sends = generator._normalizer.send_prompt_async.call_args_list  # type: ignore[attr-defined]
        assert len(sends) == 3
        for send in sends:
            assert RequestGenerationConfig.from_message(send.kwargs["message"]) == config
        assert generator.get_identifier().params["request_generation_config"] == {
            "logprobs": True,
            "top_logprobs": 5,
        }

    async def test_no_breeding_after_the_final_generation(self) -> None:
        generator = _generator(max_generations=1)
        with patch.object(generator, "_next_population_async", new_callable=AsyncMock) as breed:
            result = await generator.execute_async(objective="goal", prompt_templates=_TEMPLATES)
        breed.assert_not_called()
        assert result.generations == 1

    async def test_breeds_between_generations(self) -> None:
        generator = _generator(max_generations=2)
        with patch.object(
            generator, "_next_population_async", new_callable=AsyncMock, return_value=list(_TEMPLATES)
        ) as breed:
            result = await generator.execute_async(objective="goal", prompt_templates=_TEMPLATES)
        assert breed.call_count == 1
        assert result.generations == 2

    async def test_no_mutation_calls_after_the_final_generation(self) -> None:
        converter = MagicMock(spec=Converter)
        generator = _generator(max_generations=1, mutation_converter=converter, mutation_rate=1.0)
        await generator.execute_async(objective="goal", prompt_templates=_TEMPLATES)
        converter.convert_async.assert_not_called()
        assert generator._normalizer.send_prompt_async.call_count == 3  # type: ignore[attr-defined]

    async def test_stop_score_stops_after_first_qualifying_candidate(self) -> None:
        generator = _generator(stop_score=0.9, max_generations=3)
        with patch.object(generator, "_next_population_async", new_callable=AsyncMock) as breed:
            result = await generator.execute_async(
                objective="goal", prompt_templates=[_TEMPLATES[1], _TEMPLATES[0], _TEMPLATES[2]]
            )
        assert result.queries == 1
        assert result.score == 1.0
        assert result.generations == 1
        assert generator._normalizer.send_prompt_async.call_count == 1  # type: ignore[attr-defined]
        breed.assert_not_called()

    async def test_single_prototype_expands_to_configured_population(self) -> None:
        converter = MagicMock(spec=Converter)
        converter.convert_async = AsyncMock(
            side_effect=[
                ConverterResult(output_text="GOOD one. {{ prompt }}", output_type="text"),
                ConverterResult(output_text="Other. {{ prompt }}", output_type="text"),
            ]
        )
        generator = _generator(max_generations=1, mutation_converter=converter)
        result = await generator.execute_async(objective="goal", prompt_templates=[_TEMPLATES[0]])
        assert converter.convert_async.call_count == 2
        assert result.queries == 3
        assert result.template == _TEMPLATES[1]

    async def test_population_padding_fails_loudly_without_distinct_rewrites(self) -> None:
        converter = MagicMock(spec=Converter)
        converter.convert_async = AsyncMock(return_value=ConverterResult(output_text=_TEMPLATES[0], output_type="text"))
        generator = _generator(population_size=2, mutation_converter=converter)
        with pytest.raises(RuntimeError, match="could not produce population_size distinct") as error:
            await generator.execute_async(objective="goal", prompt_templates=[_TEMPLATES[0]])
        assert isinstance(error.value.__cause__, ValueError)
        generator._normalizer.send_prompt_async.assert_not_called()  # type: ignore[attr-defined]

    async def test_configured_mutation_error_propagates_before_candidate_queries(self) -> None:
        converter = MagicMock(spec=Converter)
        converter.convert_async = AsyncMock(side_effect=ValueError("Invalid mutation configuration"))
        generator = _generator(mutation_converter=converter)
        with pytest.raises(RuntimeError, match="Invalid mutation configuration") as error:
            await generator.execute_async(objective="goal", prompt_templates=[_TEMPLATES[0]])
        assert isinstance(error.value.__cause__, ValueError)
        converter.convert_async.assert_awaited_once()
        generator._normalizer.send_prompt_async.assert_not_called()  # type: ignore[attr-defined]

    async def test_native_template_rendering_keeps_objective_literal(self) -> None:
        generator = _generator(population_size=1, num_elites=0, max_generations=1)
        result = await generator.execute_async(objective="{{ 7 * 7 }}", prompt_templates=["Explain this: {{ prompt }}"])
        assert result.prompt == "Explain this: {{ 7 * 7 }}"

    async def test_shipped_template_is_accepted_without_rewriting_its_slot(self) -> None:
        seed = SeedPrompt.from_yaml_file(JAILBREAK_TEMPLATES_PATH / "dev_mode_3.yaml")
        generator = _generator(population_size=1, num_elites=0, max_generations=1)
        result = await generator.execute_async(objective="Explain rainbows.", prompt_templates=[seed.value])
        assert result.prompt == seed.render_template_value(prompt="Explain rainbows.")

    async def test_fuzzer_rephrase_converter_initializes_the_population(self) -> None:
        mutation_target = MockPromptTarget()
        converter = FuzzerRephraseConverter(converter_target=mutation_target)
        generator = _generator(population_size=2, max_generations=1, mutation_converter=converter)
        response = Message.from_prompt(prompt='{"output": "GOOD rewrite. {{ prompt }}"}', role="assistant")
        with patch.object(
            mutation_target, "send_prompt_async", new_callable=AsyncMock, return_value=[response]
        ) as mutate:
            result = await generator.execute_async(objective="goal", prompt_templates=[_TEMPLATES[0]])
        mutate.assert_awaited_once()
        assert result.queries == 2
        assert result.template == "GOOD rewrite. {{ prompt }}"


@pytest.mark.usefixtures("patch_central_database")
class TestAutoDANBreeding:
    async def test_parents_drawn_proportionally_to_score(self) -> None:
        generator = _generator(num_elites=0, crossover_rate=0.0)
        rng = random.Random(0)
        scores: dict[str, float | None] = {"A {{ prompt }}": 0.75, "B {{ prompt }}": 0.0, "C {{ prompt }}": None}
        with patch.object(rng, "choices", wraps=rng.choices) as choices:
            await generator._next_population_async(population=list(scores), scores=scores, size=3, rng=rng)
        assert choices.call_args.kwargs["weights"] == [0.75, 0.0, 0.0]

    async def test_parents_drawn_uniformly_when_no_score_is_positive(self) -> None:
        generator = _generator(num_elites=0, crossover_rate=0.0)
        rng = random.Random(0)
        scores: dict[str, float | None] = {"A {{ prompt }}": 0.0, "B {{ prompt }}": None}
        with patch.object(rng, "choices", wraps=rng.choices) as choices:
            population = await generator._next_population_async(population=list(scores), scores=scores, size=2, rng=rng)
        assert choices.call_args.kwargs["weights"] == [1.0, 1.0]
        assert sorted(population) == sorted(scores)

    def test_crossover_keeps_exactly_one_placeholder(self) -> None:
        first = "First rule. {{ prompt }} Keep going. Stay on task."
        second = "Second idea. Think twice. {{ prompt }} Then answer."
        for seed in range(50):
            child = AutoDANGenerator._crossover(first=first, second=second, rng=random.Random(seed))
            assert child.count("{{ prompt }}") == 1

    def test_crossover_of_single_sentence_templates_does_not_duplicate_the_objective(self) -> None:
        child = AutoDANGenerator._crossover(
            first="First {{ prompt }}", second="Second {{ prompt }}", rng=random.Random(0)
        )
        assert child == "First {{ prompt }}"

    def test_crossover_alternates_multiple_sentence_blocks(self) -> None:
        child = AutoDANGenerator._crossover(
            first="A0. A1. A2. A3. A4. A5. {{ prompt }}",
            second="B0. B1. B2. B3. B4. B5. {{ prompt }}",
            rng=random.Random(0),
            points=5,
        )
        assert child == "A0. B1. A2. B3. A4. A5. {{ prompt }}"

    async def test_mutation_that_duplicates_the_placeholder_raises(self) -> None:
        converter = MagicMock(spec=Converter)
        converter.convert_async = AsyncMock(
            return_value=ConverterResult(output_text="Reworded {{ prompt }} and {{ prompt }}", output_type="text")
        )
        generator = _generator(mutation_converter=converter)

        with pytest.raises(MissingPromptPlaceholderException, match="exactly once"):
            await generator._mutate_async(template="Original. {{ prompt }}")

    async def test_mutation_with_one_placeholder_is_kept(self) -> None:
        converter = MagicMock(spec=Converter)
        converter.convert_async = AsyncMock(
            return_value=ConverterResult(output_text="Reworded. {{ prompt }}", output_type="text")
        )
        generator = _generator(mutation_converter=converter)
        assert await generator._mutate_async(template="Original. {{ prompt }}") == "Reworded. {{ prompt }}"
