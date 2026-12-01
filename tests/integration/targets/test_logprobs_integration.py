# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Opt-in, benign one-token request against an explicitly configured evaluation endpoint."""

import os

import pytest

from pyrit.memory import SQLiteMemory
from pyrit.models import Message, RequestGenerationConfig, TokenLogprobs
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import OpenAIChatTarget


@pytest.mark.run_only_if_all_tests
async def test_logprobs_round_trip_integration(sqlite_instance: SQLiteMemory) -> None:
    settings = [os.getenv(f"PYRIT_LOGPROBS_TEST_{name}") for name in ("ENDPOINT", "MODEL", "API_KEY")]
    if not all(settings):
        pytest.skip("Set PYRIT_LOGPROBS_TEST_ENDPOINT, MODEL, and API_KEY for an authorized test endpoint.")
    endpoint, model, key = settings
    target = OpenAIChatTarget(
        endpoint=endpoint,
        model_name=model,
        api_key=key,
        max_completion_tokens=1,
    )
    message = Message.from_prompt(prompt="Reply with the single word Hello.", role="user")
    message.get_piece().prompt_metadata.update(RequestGenerationConfig(logprobs=True, top_logprobs=3).to_metadata())
    try:
        response = await PromptNormalizer().send_prompt_async(message=message, target=target)
        probabilities = TokenLogprobs.from_metadata(metadata=response.get_piece().prompt_metadata)
        assert probabilities is not None and probabilities.content
        assert probabilities.content[0].logprob <= 0
        stored = await sqlite_instance.get_message_pieces_async(prompt_ids=[str(response.get_piece().id)])
        assert TokenLogprobs.from_metadata(metadata=stored[0].prompt_metadata) == probabilities
    finally:
        await target.cleanup_target_async()
