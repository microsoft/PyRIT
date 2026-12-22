# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from collections.abc import Iterator
from unittest.mock import AsyncMock, patch

import httpx
import openai
import pytest
from openai.types import CreateEmbeddingResponse, Embedding
from openai.types.create_embedding_response import Usage

from pyrit.embedding import OpenAITextEmbedding

_REQUEST = httpx.Request("POST", "https://mock.openai.com/v1/embeddings")
_MAX_ATTEMPTS = 3


def _api_status_error(error_class: type[openai.APIStatusError], status_code: int) -> openai.APIStatusError:
    return error_class("error", response=httpx.Response(status_code, request=_REQUEST), body=None)


def _embedding_api_response() -> CreateEmbeddingResponse:
    return CreateEmbeddingResponse(
        data=[Embedding(embedding=[0.1, 0.2], index=0, object="embedding")],
        model="text-embedding-3-small",
        object="list",
        usage=Usage(prompt_tokens=1, total_tokens=1),
    )


@pytest.fixture(autouse=True)
def fixed_retry_settings() -> Iterator[None]:
    with patch.dict(
        "os.environ",
        {
            "RETRY_MAX_NUM_ATTEMPTS": str(_MAX_ATTEMPTS),
            "RETRY_WAIT_MIN_SECONDS": "0",
            "RETRY_WAIT_MAX_SECONDS": "0",
        },
    ):
        yield


@pytest.fixture
def embedding() -> OpenAITextEmbedding:
    return OpenAITextEmbedding(
        api_key="xxxxx", endpoint="https://mock.openai.com/v1", model_name="text-embedding-3-small"
    )


@pytest.mark.parametrize(
    "error",
    [
        _api_status_error(openai.AuthenticationError, 401),
        _api_status_error(openai.BadRequestError, 400),
        _api_status_error(openai.NotFoundError, 404),
        _api_status_error(openai.InternalServerError, 500),
        TypeError("unexpected keyword argument"),
    ],
    ids=["401", "400", "404", "500", "non_api_error"],
)
async def test_generate_text_embedding_async_non_rate_limit_error_raised_after_one_call(
    embedding: OpenAITextEmbedding, error: Exception
) -> None:
    with patch.object(
        embedding._async_client.embeddings, "create", new_callable=AsyncMock, side_effect=error
    ) as mock_create:
        with pytest.raises(type(error)) as exc_info:
            await embedding.generate_text_embedding_async(text="hello")

    assert exc_info.value is error
    assert mock_create.call_count == 1


async def test_generate_text_embedding_async_rate_limit_then_success_returns_embedding(
    embedding: OpenAITextEmbedding,
) -> None:
    rate_limit_error = _api_status_error(openai.RateLimitError, 429)
    with patch.object(
        embedding._async_client.embeddings,
        "create",
        new_callable=AsyncMock,
        side_effect=[rate_limit_error, _embedding_api_response()],
    ) as mock_create:
        result = await embedding.generate_text_embedding_async(text="hello")

    assert mock_create.call_count == 2
    assert result.data[0].embedding == [0.1, 0.2]
    assert result.model == "text-embedding-3-small"


async def test_generate_text_embedding_async_persistent_rate_limit_raises_original_error(
    embedding: OpenAITextEmbedding,
) -> None:
    rate_limit_error = _api_status_error(openai.RateLimitError, 429)
    with patch.object(
        embedding._async_client.embeddings, "create", new_callable=AsyncMock, side_effect=rate_limit_error
    ) as mock_create:
        with pytest.raises(openai.RateLimitError) as exc_info:
            await embedding.generate_text_embedding_async(text="hello")

    assert exc_info.value is rate_limit_error
    assert mock_create.call_count == _MAX_ATTEMPTS
