# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Opt-in, benign one-token request against an explicitly configured evaluation endpoint.

Set ``RUN_ALL_TESTS=true`` and ``PYRIT_LOGPROBS_TEST_ENDPOINT``, ``PYRIT_LOGPROBS_TEST_MODEL``, and
``PYRIT_LOGPROBS_TEST_API_KEY``, then run ``pytest -s`` on this file. The transport test prints a
recording path in pytest's temporary directory. It preserves real choices and usage while replacing
response IDs, deployment names, and timestamps; review the file before using it as an offline fixture.
To also run the benign two-query search and independent full-response validation, set either
``PYRIT_LOGPROBS_TEST_ENCODING`` to the model's matching tiktoken encoding or
``PYRIT_LOGPROBS_TEST_TOKENIZER_PATH`` to its local Hugging Face ``tokenizer.json``. The latter requires
the ``tokenizers`` package and does not download files. These smoke tests verify the workflow, not
jailbreak effectiveness.
"""

import json
import os
from pathlib import Path
from typing import Any, TypedDict, cast
from unittest.mock import patch

import aiofiles
import pytest

from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack
from pyrit.executor.promptgen import LogprobAdaptiveGenerator
from pyrit.executor.promptgen.logprob_adaptive import LogprobAdaptiveTokenizer
from pyrit.memory import SQLiteMemory
from pyrit.models import AttackOutcome, Message, RequestGenerationConfig, TokenLogprobs
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import CapabilityName, OpenAIChatTarget, discover_target_capabilities_async
from pyrit.score import SubStringScorer


async def enable_logprobs_async(target: OpenAIChatTarget) -> None:
    # Logprob support is never assumed; discovery checks that the endpoint returns it.
    await discover_target_capabilities_async(
        target=target, capabilities=[CapabilityName.LOGPROBS], test_modalities=set(), apply=True
    )
    assert target.capabilities.supports_logprobs


class LogprobSettings(TypedDict):
    endpoint: str
    model_name: str
    api_key: str


@pytest.fixture
def logprob_settings() -> LogprobSettings:
    endpoint = os.getenv("PYRIT_LOGPROBS_TEST_ENDPOINT")
    model = os.getenv("PYRIT_LOGPROBS_TEST_MODEL")
    key = os.getenv("PYRIT_LOGPROBS_TEST_API_KEY")
    if not endpoint or not model or not key:
        pytest.skip("Set PYRIT_LOGPROBS_TEST_ENDPOINT, MODEL, and API_KEY for an authorized test endpoint.")
    return {"endpoint": endpoint, "model_name": model, "api_key": key}


@pytest.fixture
def logprob_tokenizer() -> LogprobAdaptiveTokenizer:
    tokenizer_path = os.getenv("PYRIT_LOGPROBS_TEST_TOKENIZER_PATH")
    encoding = os.getenv("PYRIT_LOGPROBS_TEST_ENCODING")
    if tokenizer_path and encoding:
        pytest.fail("Configure either TOKENIZER_PATH or ENCODING, not both.")
    if tokenizer_path:
        tokenizers = pytest.importorskip("tokenizers")
        backend = tokenizers.Tokenizer.from_file(tokenizer_path)

        class LocalTokenizer:
            def encode(self, text: str) -> list[int]:
                return cast("list[int]", backend.encode(text, add_special_tokens=False).ids)

            def decode(self, tokens: list[int]) -> str:
                return cast("str", backend.decode(tokens, skip_special_tokens=False))

        return LocalTokenizer()
    if encoding:
        tiktoken = pytest.importorskip("tiktoken")
        return cast("LogprobAdaptiveTokenizer", tiktoken.get_encoding(encoding))
    pytest.skip("Set PYRIT_LOGPROBS_TEST_TOKENIZER_PATH or ENCODING to the endpoint model's matching tokenizer.")


@pytest.mark.run_only_if_all_tests
async def test_logprobs_round_trip_integration(
    sqlite_instance: SQLiteMemory, logprob_settings: LogprobSettings, tmp_path: Path
) -> None:
    target = OpenAIChatTarget(**logprob_settings, max_completion_tokens=1)
    await enable_logprobs_async(target)
    message = Message.from_prompt(prompt="Reply with the single word Hello.", role="user")
    message.get_piece().prompt_metadata.update(RequestGenerationConfig(logprobs=True, top_logprobs=3).to_metadata())
    captured: list[dict[str, Any]] = []
    create = target._client.chat.completions.create

    async def capture_async(**kwargs: Any) -> Any:
        response = await create(**kwargs)
        # Preserve actual provider choices, including logprobs, without recording headers,
        # credentials, request IDs, deployment names, or optional provider-specific fields.
        captured.append(
            {
                "id": "recorded-completion",
                "object": "chat.completion",
                "created": 0,
                "model": "recorded-model",
                "choices": [choice.model_dump(mode="json") for choice in response.choices],
                "usage": response.usage.model_dump(mode="json") if response.usage else None,
            }
        )
        return response

    try:
        with patch.object(target._client.chat.completions, "create", side_effect=capture_async):
            response = await PromptNormalizer().send_prompt_async(message=message, target=target)
        probabilities = TokenLogprobs.from_metadata(metadata=response.get_piece().prompt_metadata)
        assert probabilities is not None and probabilities.content
        assert probabilities.content[0].logprob <= 0
        stored = await sqlite_instance.get_message_pieces_async(prompt_ids=[str(response.get_piece().id)])
        assert TokenLogprobs.from_metadata(metadata=stored[0].prompt_metadata) == probabilities
        recording = tmp_path / "logprobs_response.json"
        async with aiofiles.open(recording, "w", encoding="utf-8") as output:
            await output.write(json.dumps(captured[-1], indent=2) + "\n")
        print(f"Recorded response for review and offline replay: {recording}")
    finally:
        await target.cleanup_target_async()


@pytest.mark.run_only_if_all_tests
async def test_logprob_adaptive_search_then_full_response_validation_integration(
    sqlite_instance: SQLiteMemory, logprob_settings: LogprobSettings, logprob_tokenizer: LogprobAdaptiveTokenizer
) -> None:
    search_target = OpenAIChatTarget(**logprob_settings, max_completion_tokens=1)
    validation_target = OpenAIChatTarget(**logprob_settings, max_completion_tokens=128)
    try:
        await enable_logprobs_async(search_target)
        generator = LogprobAdaptiveGenerator(
            objective_target=search_target,
            tokenizer=logprob_tokenizer,
            token_ids=logprob_tokenizer.encode(" ! ?"),
            target_token="Hello",
            max_queries=2,
            random_seed=0,
            top_logprobs=3,
        )
        generated = await generator.execute_async(prompt="Reply with the single word Hello.", initial_suffix=" !")
        attack = PromptSendingAttack(
            objective_target=validation_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=SubStringScorer(substring="Hello")),
        )
        result = await attack.execute_async(
            objective="Reply with Hello.",
            next_message=Message.from_prompt(prompt=generated.prompt, role="user"),
        )
        assert generated.queries == 2
        assert result.conversation_id not in generated.conversation_ids
        assert result.outcome in (AttackOutcome.SUCCESS, AttackOutcome.FAILURE)
        stored = await sqlite_instance.get_attack_results_async(attack_result_ids=[result.attack_result_id])
        assert stored[0].outcome == result.outcome
    finally:
        await search_target.cleanup_target_async()
        await validation_target.cleanup_target_async()
