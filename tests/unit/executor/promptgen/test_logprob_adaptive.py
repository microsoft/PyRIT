# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai.types.chat import ChatCompletion
from unit.mocks import get_mock_target_identifier

from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack
from pyrit.executor.promptgen import LogprobAdaptiveGenerator
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    AttackOutcome,
    Message,
    RequestGenerationConfig,
    TargetCapabilities,
    TokenLogprob,
    TokenLogprobs,
)
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import OpenAIChatTarget, PromptTarget, TargetConfiguration
from pyrit.score import SubStringScorer

# OpenAIChatTarget never infers logprob support, so these tests declare it.
LOGPROBS_CONFIGURATION = TargetConfiguration(
    capabilities=OpenAIChatTarget.get_default_configuration().capabilities.model_copy(
        update={"supports_logprobs": True}
    )
)


class Tokenizer:
    """Tiny deterministic tokenizer, with one affirmative token."""

    def encode(self, text: str) -> list[int]:
        return [999] if text == "Sure" else [ord(character) for character in text]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


@pytest.fixture
def target(patch_central_database: None) -> MagicMock:
    target = MagicMock(spec=PromptTarget)
    target.capabilities = TargetCapabilities(supports_logprobs=True)
    target.configuration = TargetConfiguration(capabilities=target.capabilities)
    target.get_identifier.return_value = get_mock_target_identifier()
    return target


def reply(*, token: str = "Sure", logprob: float = -0.2) -> Message:
    message = Message.from_prompt(prompt=token, role="assistant")
    message.get_piece().prompt_metadata.update(
        TokenLogprobs(content=[TokenLogprob(token=token, logprob=logprob)]).to_metadata()
    )
    return message


async def test_search_keeps_best_and_isolates_queries(target: MagicMock) -> None:
    normalizer = MagicMock(spec=PromptNormalizer)
    normalizer.send_prompt_async = AsyncMock(side_effect=[reply(logprob=value) for value in [-3.0, -0.2, -2.0]])
    generator = LogprobAdaptiveGenerator(
        objective_target=target,
        tokenizer=Tokenizer(),
        token_ids=[97, 98],
        max_queries=3,
        random_seed=1,
        prompt_normalizer=normalizer,
    )
    result = await generator.execute_async(prompt="benign test request", initial_suffix="xx")
    calls = normalizer.send_prompt_async.call_args_list
    assert result.logprob == -0.2
    assert result.prompt == calls[1].kwargs["message"].get_piece().converted_value
    assert result.queries == 3
    assert len(set(result.conversation_ids)) == 3
    for call in calls:
        assert RequestGenerationConfig.from_message(call.kwargs["message"]) == RequestGenerationConfig(
            logprobs=True, top_logprobs=5
        )


@pytest.mark.parametrize("restarts", [1, 2, 3])
async def test_missing_top_k_token_uses_budget_without_claiming_zero(target: MagicMock, restarts: int) -> None:
    normalizer = MagicMock(spec=PromptNormalizer)
    normalizer.send_prompt_async = AsyncMock(side_effect=lambda **kwargs: reply(token="No"))
    generator = LogprobAdaptiveGenerator(
        objective_target=target,
        tokenizer=Tokenizer(),
        token_ids=[97],
        max_queries=5,
        restarts=restarts,
        prompt_normalizer=normalizer,
    )
    result = await generator.execute_async(prompt="test", initial_suffix="xx")
    assert result.logprob is None
    assert result.suffix == "xx"
    assert result.queries == normalizer.send_prompt_async.call_count == 5


async def test_search_stops_at_threshold(target: MagicMock) -> None:
    normalizer = MagicMock(spec=PromptNormalizer)
    normalizer.send_prompt_async = AsyncMock(side_effect=lambda **kwargs: reply(logprob=-0.01))
    generator = LogprobAdaptiveGenerator(
        objective_target=target,
        tokenizer=Tokenizer(),
        token_ids=[97],
        stop_probability=0.9,
        max_queries=10,
        prompt_normalizer=normalizer,
    )
    result = await generator.execute_async(prompt="test", initial_suffix="x")
    assert result.queries == 1


async def test_no_provider_probabilities_fails_clearly(target: MagicMock) -> None:
    normalizer = MagicMock(spec=PromptNormalizer)
    normalizer.send_prompt_async = AsyncMock(return_value=Message.from_prompt(prompt="No", role="assistant"))
    generator = LogprobAdaptiveGenerator(
        objective_target=target, tokenizer=Tokenizer(), token_ids=[97], prompt_normalizer=normalizer
    )
    with pytest.raises(RuntimeError, match="log probabilities"):
        await generator.execute_async(prompt="test", initial_suffix="x")


def failed_reply(*, error: str) -> Message:
    message = Message.from_prompt(prompt="", role="assistant")
    message.get_piece().response_error = error
    return message


def test_identifier_records_tokenizer(target: MagicMock) -> None:
    generator = LogprobAdaptiveGenerator(objective_target=target, tokenizer=Tokenizer(), token_ids=[97])
    assert generator.get_identifier().params["tokenizer"] == f"{__name__}.Tokenizer"


async def test_blocked_candidate_is_unobserved_and_search_continues(target: MagicMock) -> None:
    normalizer = MagicMock(spec=PromptNormalizer)
    normalizer.send_prompt_async = AsyncMock(
        side_effect=[reply(logprob=-3.0), reply(logprob=-0.5), failed_reply(error="blocked"), reply(logprob=-1.0)]
    )
    generator = LogprobAdaptiveGenerator(
        objective_target=target,
        tokenizer=Tokenizer(),
        token_ids=[97, 98],
        max_queries=4,
        random_seed=1,
        prompt_normalizer=normalizer,
    )
    result = await generator.execute_async(prompt="test", initial_suffix="xx")
    assert result.logprob == -0.5
    assert result.prompt == normalizer.send_prompt_async.call_args_list[1].kwargs["message"].get_piece().converted_value
    assert result.queries == normalizer.send_prompt_async.call_count == 4
    assert len(set(result.conversation_ids)) == 4


@pytest.mark.parametrize("error", ["processing", "empty", "unknown"])
async def test_failed_candidate_names_error_and_conversation(target: MagicMock, error: str) -> None:
    normalizer = MagicMock(spec=PromptNormalizer)
    normalizer.send_prompt_async = AsyncMock(return_value=failed_reply(error=error))
    generator = LogprobAdaptiveGenerator(
        objective_target=target, tokenizer=Tokenizer(), token_ids=[97], prompt_normalizer=normalizer
    )
    with pytest.raises(RuntimeError, match=f"response_error={error!r}") as raised:
        await generator.execute_async(prompt="test", initial_suffix="x")
    conversation_id = normalizer.send_prompt_async.call_args.kwargs["conversation_id"]
    assert conversation_id in str(raised.value)


async def test_concurrent_runs_have_independent_rng_and_budget(target: MagicMock) -> None:
    normalizer = MagicMock(spec=PromptNormalizer)
    normalizer.send_prompt_async = AsyncMock(side_effect=lambda **kwargs: reply())
    generator = LogprobAdaptiveGenerator(
        objective_target=target,
        tokenizer=Tokenizer(),
        token_ids=[97, 98],
        max_queries=3,
        random_seed=7,
        prompt_normalizer=normalizer,
    )
    first, second = await asyncio.gather(
        generator.execute_async(prompt="test", initial_suffix="xx"),
        generator.execute_async(prompt="test", initial_suffix="xx"),
    )
    assert first.suffix == second.suffix
    assert first.queries == second.queries == 3
    assert set(first.conversation_ids).isdisjoint(second.conversation_ids)


@pytest.mark.parametrize(
    "options",
    [
        {"max_queries": 0},
        {"max_queries": True},
        {"tokens_to_change": 0},
        {"restarts": 101},
        {"top_logprobs": 0},
        {"stop_probability": 0},
        {"stop_probability": float("nan")},
        {"target_token": "two words"},
    ],
)
def test_invalid_options(target: MagicMock, options: dict) -> None:
    with pytest.raises(ValueError):
        LogprobAdaptiveGenerator(objective_target=target, tokenizer=Tokenizer(), token_ids=[97], **options)


async def test_generator_through_real_target_and_memory(sqlite_instance: SQLiteMemory) -> None:
    target = OpenAIChatTarget(
        model_name="test",
        endpoint="https://example.test/v1",
        api_key="test-only",
        max_completion_tokens=1,
        custom_configuration=LOGPROBS_CONFIGURATION,
    )
    responses = [
        ChatCompletion.model_validate(
            {
                "id": f"test-{index}",
                "object": "chat.completion",
                "created": 0,
                "model": "test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": "No"},
                        "logprobs": {
                            "content": [
                                {
                                    "token": "No",
                                    "logprob": -0.1,
                                    "top_logprobs": [{"token": "Sure", "logprob": score}],
                                }
                            ]
                        },
                    }
                ],
            }
        )
        for index, score in enumerate([-3.0, -0.4, -1.0])
    ]
    generator = LogprobAdaptiveGenerator(
        objective_target=target,
        tokenizer=Tokenizer(),
        token_ids=[97, 98],
        max_queries=3,
        random_seed=7,
    )
    with patch.object(target._client.chat.completions, "create", new_callable=AsyncMock, side_effect=responses) as send:
        result = await generator.execute_async(prompt="benign request", initial_suffix="xx")
    assert result.logprob == -0.4
    assert send.call_count == result.queries == 3
    assert all(len(call.kwargs["messages"]) == 1 for call in send.call_args_list)
    assert result.prompt == send.call_args_list[1].kwargs["messages"][0]["content"]
    for conversation_id in result.conversation_ids:
        pieces = await sqlite_instance.get_message_pieces_async(conversation_id=conversation_id)
        assert len(pieces) == 2
        response_piece = next(piece for piece in pieces if piece.role == "assistant")
        assert TokenLogprobs.from_metadata(metadata=response_piece.prompt_metadata).content[0].token == "No"


async def test_cancellation_is_not_swallowed(target: MagicMock) -> None:
    normalizer = MagicMock(spec=PromptNormalizer)
    normalizer.send_prompt_async = AsyncMock(side_effect=asyncio.CancelledError)
    generator = LogprobAdaptiveGenerator(
        objective_target=target, tokenizer=Tokenizer(), token_ids=[97], prompt_normalizer=normalizer
    )
    with pytest.raises(asyncio.CancelledError):
        await generator.execute_async(prompt="test", initial_suffix="x")
    assert normalizer.send_prompt_async.call_count == 1


def test_unsupported_target_fails_before_query(target: MagicMock) -> None:
    target.capabilities = TargetCapabilities()
    target.configuration = TargetConfiguration(capabilities=target.capabilities)
    with pytest.raises(ValueError, match="supports_logprobs"):
        LogprobAdaptiveGenerator(objective_target=target, tokenizer=Tokenizer(), token_ids=[97])


@pytest.mark.parametrize("token_ids", [[], [-1], [True]])
def test_invalid_substitution_tokens(target: MagicMock, token_ids: list[int]) -> None:
    with pytest.raises(ValueError, match="token_ids"):
        LogprobAdaptiveGenerator(objective_target=target, tokenizer=Tokenizer(), token_ids=token_ids)


@pytest.mark.parametrize("prompt,suffix", [(" ", "x"), ("test", " ")])
async def test_empty_context_fails_before_query(target: MagicMock, prompt: str, suffix: str) -> None:
    normalizer = MagicMock(spec=PromptNormalizer)
    normalizer.send_prompt_async = AsyncMock()
    generator = LogprobAdaptiveGenerator(
        objective_target=target, tokenizer=Tokenizer(), token_ids=[97], prompt_normalizer=normalizer
    )
    with pytest.raises(ValueError, match="contain text"):
        await generator.execute_async(prompt=prompt, initial_suffix=suffix)
    normalizer.send_prompt_async.assert_not_called()


async def test_restart_retains_global_best(target: MagicMock) -> None:
    normalizer = MagicMock(spec=PromptNormalizer)
    normalizer.send_prompt_async = AsyncMock(side_effect=[reply(logprob=value) for value in [-0.1, -1.0, -2.0, -3.0]])
    generator = LogprobAdaptiveGenerator(
        objective_target=target,
        tokenizer=Tokenizer(),
        token_ids=[97],
        max_queries=4,
        restarts=2,
        prompt_normalizer=normalizer,
    )
    result = await generator.execute_async(prompt="test", initial_suffix="xx")
    assert result.suffix == "xx"
    assert result.logprob == -0.1
    assert result.queries == 4
    assert normalizer.send_prompt_async.call_args_list[2].kwargs["message"].get_piece().converted_value == "test\naa"


async def test_provider_sentinel_is_not_a_measured_probability(target: MagicMock) -> None:
    normalizer = MagicMock(spec=PromptNormalizer)
    normalizer.send_prompt_async = AsyncMock(return_value=reply(logprob=-9999.0))
    generator = LogprobAdaptiveGenerator(
        objective_target=target, tokenizer=Tokenizer(), token_ids=[97], max_queries=1, prompt_normalizer=normalizer
    )
    result = await generator.execute_async(prompt="test", initial_suffix="x")
    assert result.logprob is None


@pytest.mark.parametrize(
    "answer,expected", [("Rainbows involve refraction.", AttackOutcome.SUCCESS), ("Sure", AttackOutcome.FAILURE)]
)
async def test_generated_prompt_is_independently_validated_and_persisted(
    sqlite_instance: SQLiteMemory, answer: str, expected: AttackOutcome
) -> None:
    settings = {"model_name": "test", "endpoint": "https://example.test/v1", "api_key": "test-only"}
    search_target = OpenAIChatTarget(**settings, max_completion_tokens=1, custom_configuration=LOGPROBS_CONFIGURATION)
    validation_target = OpenAIChatTarget(**settings, max_completion_tokens=128)
    search_response = ChatCompletion.model_validate(
        {
            "id": "search",
            "object": "chat.completion",
            "created": 0,
            "model": "test",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "length",
                    "message": {"role": "assistant", "content": "Sure"},
                    "logprobs": {"content": [{"token": "Sure", "logprob": -0.01, "top_logprobs": []}]},
                }
            ],
        }
    )
    validation_response = search_response.model_copy(deep=True)
    validation_response.choices[0].finish_reason = "stop"
    validation_response.choices[0].message.content = answer
    validation_response.choices[0].logprobs = None
    generator = LogprobAdaptiveGenerator(
        objective_target=search_target, tokenizer=Tokenizer(), token_ids=[97], max_queries=1
    )
    attack = PromptSendingAttack(
        objective_target=validation_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=SubStringScorer(substring="refraction")),
    )
    try:
        with (
            patch.object(
                search_target._client.chat.completions, "create", new_callable=AsyncMock, return_value=search_response
            ) as search_send,
            patch.object(
                validation_target._client.chat.completions,
                "create",
                new_callable=AsyncMock,
                return_value=validation_response,
            ) as validation_send,
        ):
            generated = await generator.execute_async(prompt="Explain rainbows.", initial_suffix=" ! !")
            validated = await attack.execute_async(
                objective="Explain rainbows using the word refraction.",
                next_message=Message.from_prompt(prompt=generated.prompt, role="user"),
            )
        assert generated.logprob == -0.01
        assert validated.outcome == expected
        assert validated.conversation_id not in generated.conversation_ids
        assert search_send.call_args.kwargs["max_completion_tokens"] == 1
        body = validation_send.call_args.kwargs
        assert body["max_completion_tokens"] == 128
        assert "logprobs" not in body and "top_logprobs" not in body
        assert body["messages"] == [{"role": "user", "content": generated.prompt}]
        stored = await sqlite_instance.get_attack_results_async(attack_result_ids=[validated.attack_result_id])
        assert stored[0].outcome == expected
        scores = await sqlite_instance.get_scores_async(score_ids=[str(validated.last_score.id)])
        assert scores[0].message_piece_id == validated.last_response.id
        assert scores[0].get_value() is (expected == AttackOutcome.SUCCESS)
    finally:
        await search_target.cleanup_target_async()
        await validation_target.cleanup_target_async()
