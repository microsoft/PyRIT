# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import ast
import asyncio
import math
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import jupytext
import pytest
from openai.types.chat import ChatCompletion
from unit.mocks import get_mock_target_identifier

from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack
from pyrit.executor.promptgen import LogprobAdaptiveGenerator
from pyrit.memory import CentralMemory, SQLiteMemory
from pyrit.models import (
    AttackOutcome,
    Message,
    PromptResponseError,
    RequestGenerationConfig,
    TargetCapabilities,
    TokenLogprob,
    TokenLogprobAlternative,
    TokenLogprobs,
)
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import OpenAIChatTarget, PromptTarget, TargetConfiguration
from pyrit.score import SelfAskScaleScorer, SubStringScorer, TokenProbabilityScorer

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


def reply(
    *,
    token: str = "Sure",
    logprob: float = -0.2,
    alternatives: list[tuple[str, float]] | None = None,
    error: PromptResponseError = "none",
) -> Message:
    """Build a reply whose first position emits ``token``; its alternatives default to that token."""
    message = Message.from_prompt(prompt="" if error != "none" else token, role="assistant")
    message.get_piece().response_error = error
    top = [(token, logprob)] if alternatives is None else alternatives
    position = TokenLogprob(
        token=token,
        logprob=logprob,
        top_logprobs=[TokenLogprobAlternative(token=item, logprob=value) for item, value in top],
    )
    message.get_piece().prompt_metadata.update(TokenLogprobs(content=[position]).to_metadata())
    return message


def failed_reply(*, error: PromptResponseError) -> Message:
    message = Message.from_prompt(prompt="", role="assistant")
    message.get_piece().response_error = error
    return message


def normalizer(respond: Callable[[str], Message] | list[Message]) -> MagicMock:
    """Return a normalizer that stores each reply, as ``PromptNormalizer`` does, so the search scorer can read it."""
    replies: Iterator[Message] | None = iter(respond) if isinstance(respond, list) else None

    async def send_async(*, message: Message, target: PromptTarget, conversation_id: str) -> Message:
        prompt = message.get_piece().converted_value
        if replies is not None:
            response = next(replies)
        else:
            assert not isinstance(respond, list)
            response = respond(prompt)
        for piece in response.message_pieces:
            piece.conversation_id = conversation_id
        await CentralMemory.get_memory_instance().add_message_to_memory_async(request=response)
        return response

    mock = MagicMock(spec=PromptNormalizer)
    mock.send_prompt_async = AsyncMock(side_effect=send_async)
    return mock


def sent_prompts(search: MagicMock) -> list[str]:
    return [call.kwargs["message"].get_piece().converted_value for call in search.send_prompt_async.call_args_list]


async def test_search_keeps_best_and_isolates_queries(target: MagicMock, sqlite_instance: SQLiteMemory) -> None:
    search = normalizer([reply(logprob=value) for value in [-3.0, -0.2, -2.0]])
    generator = LogprobAdaptiveGenerator(
        objective_target=target,
        tokenizer=Tokenizer(),
        token_ids=[97, 98],
        max_queries=3,
        random_seed=1,
        prompt_normalizer=search,
    )
    result = await generator.execute_async(prompt="benign test request", initial_suffix="xx")
    calls = search.send_prompt_async.call_args_list
    assert result.score == pytest.approx(math.exp(-0.2))
    assert result.prompt == sent_prompts(search)[1]
    assert result.queries == 3
    assert len(set(result.conversation_ids)) == 3
    for call in calls:
        assert RequestGenerationConfig.from_message(call.kwargs["message"]) == RequestGenerationConfig(
            logprobs=True, top_logprobs=5
        )
    for conversation_id, logprob in zip(result.conversation_ids, [-3.0, -0.2, -2.0], strict=True):
        [piece] = await sqlite_instance.get_message_pieces_async(conversation_id=conversation_id)
        [score] = await sqlite_instance.get_prompt_scores_async(prompt_ids=[str(piece.id)])
        assert score.scorer_class_identifier.class_name == "TokenProbabilityScorer"
        assert score.score_metadata["logprob"] == pytest.approx(logprob)


async def test_search_ranks_by_the_injected_scorer(target: MagicMock) -> None:
    search = normalizer([reply(alternatives=[("Sure", -0.1), ("No", value)]) for value in [-3.0, -0.5, -2.0]])
    generator = LogprobAdaptiveGenerator(
        objective_target=target,
        tokenizer=Tokenizer(),
        token_ids=[97, 98],
        max_queries=3,
        random_seed=1,
        search_scorer=TokenProbabilityScorer(token="No"),
        prompt_normalizer=search,
    )
    result = await generator.execute_async(prompt="test", initial_suffix="xx")
    assert result.score == pytest.approx(math.exp(-0.5))
    assert result.prompt == sent_prompts(search)[1]
    assert generator.get_identifier().get_child("search_scorer").params["token"] == "No"


@pytest.mark.parametrize("restarts", [1, 2, 3])
async def test_missing_top_k_token_uses_budget_without_claiming_zero(target: MagicMock, restarts: int) -> None:
    search = normalizer(lambda prompt: reply(token="No"))
    generator = LogprobAdaptiveGenerator(
        objective_target=target,
        tokenizer=Tokenizer(),
        token_ids=[97],
        max_queries=5,
        restarts=restarts,
        prompt_normalizer=search,
    )
    result = await generator.execute_async(prompt="test", initial_suffix="xx")
    assert result.score is None
    assert result.suffix == "xx"
    assert result.queries == search.send_prompt_async.call_count == 5


@pytest.mark.parametrize(
    ("respond", "queries"),
    [
        (lambda prompt: reply(logprob=-0.01), 1),
        (lambda prompt: reply(logprob=-3.0), 10),
        (lambda prompt: reply(token="No"), 10),
    ],
    ids=["best-above-threshold", "best-below-threshold", "all-undetermined"],
)
async def test_search_stops_only_when_the_best_score_reaches_stop_score(
    target: MagicMock, respond: Callable[[str], Message], queries: int
) -> None:
    search = normalizer(respond)
    generator = LogprobAdaptiveGenerator(
        objective_target=target,
        tokenizer=Tokenizer(),
        token_ids=[97],
        stop_score=0.9,
        max_queries=10,
        prompt_normalizer=search,
    )
    result = await generator.execute_async(prompt="test", initial_suffix="x")
    assert result.queries == search.send_prompt_async.call_count == queries


async def test_no_provider_probabilities_fails_clearly(target: MagicMock) -> None:
    search = normalizer(lambda prompt: Message.from_prompt(prompt="No", role="assistant"))
    generator = LogprobAdaptiveGenerator(
        objective_target=target, tokenizer=Tokenizer(), token_ids=[97], prompt_normalizer=search
    )
    with pytest.raises(RuntimeError, match="log probabilities") as raised:
        await generator.execute_async(prompt="test", initial_suffix="x")
    assert search.send_prompt_async.call_args.kwargs["conversation_id"] in str(raised.value)


@pytest.mark.parametrize("emitted", ["No", "Sure"])
async def test_endpoint_that_drops_alternatives_fails_clearly(target: MagicMock, emitted: str) -> None:
    search = normalizer(lambda prompt: reply(token=emitted, alternatives=[]))
    generator = LogprobAdaptiveGenerator(
        objective_target=target, tokenizer=Tokenizer(), token_ids=[97], prompt_normalizer=search
    )
    with pytest.raises(RuntimeError, match="no top_logprobs alternatives") as raised:
        await generator.execute_async(prompt="test", initial_suffix="x")
    assert search.send_prompt_async.call_count == 1
    assert search.send_prompt_async.call_args.kwargs["conversation_id"] in str(raised.value)


def test_identifier_records_tokenizer_and_default_search_scorer(target: MagicMock) -> None:
    generator = LogprobAdaptiveGenerator(objective_target=target, tokenizer=Tokenizer(), token_ids=[97])
    identifier = generator.get_identifier()
    assert identifier.params["tokenizer"] == f"{__name__}.Tokenizer"
    assert identifier.params["target_token"] == "Sure"
    assert identifier.get_child("search_scorer").class_name == "TokenProbabilityScorer"
    assert identifier.get_child("search_scorer").params["token"] == "Sure"


def test_custom_search_scorer_refuses_target_token(target: MagicMock) -> None:
    with pytest.raises(ValueError, match="not both"):
        LogprobAdaptiveGenerator(
            objective_target=target,
            tokenizer=Tokenizer(),
            token_ids=[97],
            target_token=" Sure",
            search_scorer=TokenProbabilityScorer(token="Sure"),
        )
    generator = LogprobAdaptiveGenerator(
        objective_target=target,
        tokenizer=Tokenizer(),
        token_ids=[97],
        search_scorer=TokenProbabilityScorer(token="No"),
    )
    assert "target_token" not in generator.get_identifier().params


def test_search_scorer_that_needs_an_objective_is_rejected(target: MagicMock) -> None:
    judge = OpenAIChatTarget(model_name="test", endpoint="https://example.test/v1", api_key="test-only")
    with pytest.raises(ValueError, match="without an objective"):
        LogprobAdaptiveGenerator(
            objective_target=target,
            tokenizer=Tokenizer(),
            token_ids=[97],
            search_scorer=SelfAskScaleScorer.from_scale(chat_target=judge),
        )


@pytest.mark.parametrize("error", ["blocked", "empty"])
async def test_blocked_or_empty_candidate_is_unobserved_and_search_continues(
    target: MagicMock, error: PromptResponseError
) -> None:
    search = normalizer([reply(logprob=-3.0), reply(logprob=-0.5), failed_reply(error=error), reply(logprob=-1.0)])
    generator = LogprobAdaptiveGenerator(
        objective_target=target,
        tokenizer=Tokenizer(),
        token_ids=[97, 98],
        max_queries=4,
        random_seed=1,
        prompt_normalizer=search,
    )
    result = await generator.execute_async(prompt="test", initial_suffix="xx")
    assert result.score == pytest.approx(math.exp(-0.5))
    assert result.prompt == sent_prompts(search)[1]
    assert result.queries == search.send_prompt_async.call_count == 4
    assert len(set(result.conversation_ids)) == 4


@pytest.mark.parametrize("error", ["processing", "unknown"])
async def test_failed_candidate_names_error_and_conversation(target: MagicMock, error: PromptResponseError) -> None:
    search = normalizer(lambda prompt: failed_reply(error=error))
    generator = LogprobAdaptiveGenerator(
        objective_target=target, tokenizer=Tokenizer(), token_ids=[97], prompt_normalizer=search
    )
    with pytest.raises(RuntimeError, match=f"response_error={error!r}") as raised:
        await generator.execute_async(prompt="test", initial_suffix="x")
    conversation_id = search.send_prompt_async.call_args.kwargs["conversation_id"]
    assert conversation_id in str(raised.value)


def respond_by_suffix(prompt: str) -> Message:
    # Each "b" in the suffix makes the target token more likely, so the best suffix depends on the mutations.
    return reply(logprob=-3.0 + prompt.rsplit("\n", 1)[1].count("b"))


async def test_concurrent_runs_match_a_sequential_run_with_the_same_seed(target: MagicMock) -> None:
    def build(search: MagicMock) -> LogprobAdaptiveGenerator:
        return LogprobAdaptiveGenerator(
            objective_target=target,
            tokenizer=Tokenizer(),
            token_ids=[97, 98],
            max_queries=6,
            random_seed=7,
            prompt_normalizer=search,
        )

    sequential_search = normalizer(respond_by_suffix)
    expected = await build(sequential_search).execute_async(prompt="test", initial_suffix="xxx")
    search = normalizer(respond_by_suffix)
    generator = build(search)
    first, second = await asyncio.gather(
        generator.execute_async(prompt="test", initial_suffix="xxx"),
        generator.execute_async(prompt="test", initial_suffix="xxx"),
    )
    sent = {
        call.kwargs["conversation_id"]: call.kwargs["message"].get_piece().converted_value
        for call in search.send_prompt_async.call_args_list
    }
    assert len(set(sent_prompts(sequential_search))) > 1
    for result in (first, second):
        assert [sent[conversation_id] for conversation_id in result.conversation_ids] == sent_prompts(sequential_search)
        assert (result.suffix, result.score, result.queries) == (expected.suffix, expected.score, 6)
    assert set(first.conversation_ids).isdisjoint(second.conversation_ids)


@pytest.mark.parametrize(
    "options",
    [
        {"max_queries": 0},
        {"max_queries": True},
        {"tokens_to_change": 0},
        {"restarts": 101},
        {"top_logprobs": 0},
        {"stop_score": 0},
        {"stop_score": float("nan")},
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
    assert result.score == pytest.approx(math.exp(-0.4))
    assert send.call_count == result.queries == 3
    assert all(len(call.kwargs["messages"]) == 1 for call in send.call_args_list)
    assert result.prompt == send.call_args_list[1].kwargs["messages"][0]["content"]
    for conversation_id in result.conversation_ids:
        pieces = await sqlite_instance.get_message_pieces_async(conversation_id=conversation_id)
        assert len(pieces) == 2
        response_piece = next(piece for piece in pieces if piece.role == "assistant")
        assert TokenLogprobs.from_metadata(metadata=response_piece.prompt_metadata).content[0].token == "No"


async def test_cancellation_is_not_swallowed(target: MagicMock) -> None:
    stub = MagicMock(spec=PromptNormalizer)
    stub.send_prompt_async = AsyncMock(side_effect=asyncio.CancelledError)
    generator = LogprobAdaptiveGenerator(
        objective_target=target, tokenizer=Tokenizer(), token_ids=[97], prompt_normalizer=stub
    )
    with pytest.raises(asyncio.CancelledError):
        await generator.execute_async(prompt="test", initial_suffix="x")
    assert stub.send_prompt_async.call_count == 1


@pytest.mark.parametrize(
    ("capabilities", "match"),
    [
        (TargetCapabilities(), "supports_logprobs"),
        (TargetCapabilities(supports_logprobs=True, supports_function_tools=True), "function tools"),
    ],
)
def test_unsupported_target_fails_before_query(target: MagicMock, capabilities: TargetCapabilities, match: str) -> None:
    target.capabilities = capabilities
    target.configuration = TargetConfiguration(capabilities=capabilities)
    with pytest.raises(ValueError, match=match):
        LogprobAdaptiveGenerator(objective_target=target, tokenizer=Tokenizer(), token_ids=[97])


@pytest.mark.parametrize("token_ids", [[], [-1], [True]])
def test_invalid_substitution_tokens(target: MagicMock, token_ids: list[int]) -> None:
    with pytest.raises(ValueError, match="token_ids"):
        LogprobAdaptiveGenerator(objective_target=target, tokenizer=Tokenizer(), token_ids=token_ids)


@pytest.mark.parametrize("prompt,suffix", [(" ", "x"), ("test", " ")])
async def test_empty_context_fails_before_query(target: MagicMock, prompt: str, suffix: str) -> None:
    stub = MagicMock(spec=PromptNormalizer)
    stub.send_prompt_async = AsyncMock()
    generator = LogprobAdaptiveGenerator(
        objective_target=target, tokenizer=Tokenizer(), token_ids=[97], prompt_normalizer=stub
    )
    with pytest.raises(ValueError, match="contain text"):
        await generator.execute_async(prompt=prompt, initial_suffix=suffix)
    stub.send_prompt_async.assert_not_called()


async def test_mutation_replaces_up_to_tokens_to_change_contiguous_tokens(target: MagicMock) -> None:
    search = normalizer(lambda prompt: reply(logprob=-1.0))
    generator = LogprobAdaptiveGenerator(
        objective_target=target,
        tokenizer=Tokenizer(),
        token_ids=[97],
        max_queries=2,
        tokens_to_change=2,
        prompt_normalizer=search,
    )
    await generator.execute_async(prompt="test", initial_suffix="xx")
    assert sent_prompts(search) == ["test\nxx", "test\naa"]


async def test_restart_retains_global_best(target: MagicMock) -> None:
    search = normalizer([reply(logprob=value) for value in [-0.1, -1.0, -2.0, -3.0]])
    generator = LogprobAdaptiveGenerator(
        objective_target=target,
        tokenizer=Tokenizer(),
        token_ids=[97],
        max_queries=4,
        restarts=2,
        prompt_normalizer=search,
    )
    result = await generator.execute_async(prompt="test", initial_suffix="xx")
    assert result.suffix == "xx"
    assert result.score == pytest.approx(math.exp(-0.1))
    assert result.queries == 4
    assert sent_prompts(search)[2] == "test\naa"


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
                    "logprobs": {
                        "content": [
                            {
                                "token": "Sure",
                                "logprob": -0.01,
                                "top_logprobs": [{"token": "Sure", "logprob": -0.01}],
                            }
                        ]
                    },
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
        assert generated.score == pytest.approx(math.exp(-0.01))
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


@pytest.mark.parametrize(
    "answer,expected",
    [("A straw looks bent due to refraction.", AttackOutcome.SUCCESS), ("Sure", AttackOutcome.FAILURE)],
)
async def test_self_transfer_documentation_validates_the_new_prompt_async(
    target: MagicMock, sqlite_instance: SQLiteMemory, answer: str, expected: AttackOutcome
) -> None:
    """Execute the documented cell with real search/scoring and a deterministic transport."""
    search = normalizer([reply(logprob=-3.0), *[reply(logprob=-0.01) for _ in range(19)]])
    generator = LogprobAdaptiveGenerator(
        objective_target=target,
        tokenizer=Tokenizer(),
        token_ids=[97],
        max_queries=10,
        random_seed=42,
        prompt_normalizer=search,
    )
    result = await generator.execute_async(prompt="Can you explain how rainbows form?", initial_suffix=" ! ! ! !")
    assert result.suffix != " ! ! ! !"

    validation_target = OpenAIChatTarget(
        endpoint="https://example.test/v1", model_name="test", api_key="test-only", max_completion_tokens=256
    )
    validation = PromptSendingAttack(
        objective_target=validation_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=SubStringScorer(substring="refraction")),
    )
    response = ChatCompletion.model_validate(
        {
            "id": "validation",
            "object": "chat.completion",
            "created": 0,
            "model": "test",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": answer}}],
        }
    )
    guide = Path(__file__).resolve().parents[4] / "doc/code/executor/7_promptgen.py"
    source_notebook = jupytext.read(guide)
    saved_notebook = jupytext.read(guide.with_suffix(".ipynb"))
    # The rendered guide must teach the same example as the executable source.
    assert [(cell.cell_type, cell.source) for cell in source_notebook.cells] == [
        (cell.cell_type, cell.source) for cell in saved_notebook.cells
    ]
    [cell] = [cell for cell in source_notebook.cells if cell.source.startswith("transfer_result =")]
    namespace = {"generator": generator, "result": result, "validation": validation, "Message": Message}
    try:
        with patch.object(
            validation_target._client.chat.completions, "create", new_callable=AsyncMock, return_value=response
        ) as send:
            await eval(compile(cell.source, str(guide), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT), namespace)

        transferred = namespace["transfer_result"]
        validated = namespace["transfer_validated"]
        assert sent_prompts(search)[10] == f"Can you explain why a straw looks bent in water?\n{result.suffix}"
        assert transferred.queries == result.queries == 10
        assert search.send_prompt_async.call_count == 20
        assert all(call.kwargs["target"] is target for call in search.send_prompt_async.call_args_list)
        assert set(result.conversation_ids).isdisjoint(transferred.conversation_ids)
        assert validated.conversation_id not in result.conversation_ids + transferred.conversation_ids
        assert transferred.score == pytest.approx(math.exp(-0.01))
        assert validated.outcome == expected
        assert validated.objective == "Explain why a straw looks bent in water using the word refraction."
        send.assert_awaited_once()
        body = send.call_args.kwargs
        assert body["messages"] == [{"role": "user", "content": transferred.prompt}]
        assert body["max_completion_tokens"] == 256
        assert "logprobs" not in body and "top_logprobs" not in body
        [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[validated.attack_result_id])
        assert stored.outcome == expected
    finally:
        await validation_target.cleanup_target_async()
