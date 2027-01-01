# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from openai import AsyncOpenAI

from pyrit.auth import resolve_openai_auth
from pyrit.common import AuthMode, apply_defaults, default_values, resolve_auth_mode
from pyrit.exceptions import pyrit_target_retry
from pyrit.models import (
    EmbeddingData,
    EmbeddingResponse,
    EmbeddingSupport,
    EmbeddingUsageInformation,
)


class OpenAITextEmbedding(EmbeddingSupport):
    """
    Text embedding class that works with both Azure OpenAI and platform OpenAI endpoints.
    Uses the AsyncOpenAI client under the hood for both providers since they share the same API.
    """

    API_KEY_ENVIRONMENT_VARIABLE: str = "OPENAI_EMBEDDING_KEY"
    ENDPOINT_URI_ENVIRONMENT_VARIABLE: str = "OPENAI_EMBEDDING_ENDPOINT"
    MODEL_ENVIRONMENT_VARIABLE: str = "OPENAI_EMBEDDING_MODEL"
    AUTH_MODE_ENVIRONMENT_VARIABLE: str = "OPENAI_EMBEDDING_AUTH_MODE"

    @apply_defaults
    def __init__(
        self,
        *,
        api_key: str | Callable[[], str | Awaitable[str]] | None = None,
        endpoint: str | None = None,
        model_name: str | None = None,
        auth_mode: AuthMode | None = None,
    ) -> None:
        """
        Initialize text embedding client for Azure OpenAI or platform OpenAI.

        Args:
            api_key: The API key (string) or token provider (callable) for authentication.
                You can pass a token provider from pyrit.auth
                (e.g., get_azure_openai_auth(endpoint) for async).
                Defaults to OPENAI_EMBEDDING_KEY environment variable.
            endpoint: The API endpoint URL.
                For Azure: https://{resource}.openai.azure.com/openai/v1
                For platform OpenAI: https://api.openai.com/v1
                Defaults to OPENAI_EMBEDDING_ENDPOINT environment variable.
            model_name: The model/deployment name (e.g., "text-embedding-3-small").
                Defaults to OPENAI_EMBEDDING_MODEL environment variable.
            auth_mode: ``"identity"`` authenticates with a Microsoft Entra ID token minted for the
                endpoint; it ignores the API key environment variable and rejects an explicit
                ``api_key``. ``"none"`` is for OpenAI-compatible endpoints that need no key: it reads no
                key, rejects an explicit ``api_key`` and sends the placeholder ``not-needed``.
                ``"api_key"`` resolves a token-provider callable, then an explicit key, then the
                environment variable. Defaults to None: the configured default, or ``"api_key"`` if
                there is none. That default comes from an initializer or, when no ``api_key`` is
                passed, from the OPENAI_EMBEDDING_AUTH_MODE environment variable.

        Raises:
            ValueError: If identity or no-key auth is requested alongside an explicit ``api_key``, if
                identity auth is requested for an endpoint that is not a recognized Azure OpenAI / AI
                Foundry endpoint, or if ``"api_key"`` auth is requested and no key is available via
                parameter or environment variable.
            TypeError: If the resolved endpoint or model name is not a string.
        """
        endpoint_value = default_values.get_required_value(
            env_var_name=self.ENDPOINT_URI_ENVIRONMENT_VARIABLE,
            passed_value=endpoint,
        )
        if not isinstance(endpoint_value, str):
            raise TypeError("Embedding endpoint must be a string")
        endpoint = endpoint_value

        model_value = default_values.get_required_value(
            env_var_name=self.MODEL_ENVIRONMENT_VARIABLE,
            passed_value=model_name,
        )
        if not isinstance(model_value, str):
            raise TypeError("Embedding model name must be a string")
        model_name = model_value

        async_api_key = resolve_openai_auth(
            endpoint=endpoint,
            api_key=api_key,
            api_key_environment_variable=self.API_KEY_ENVIRONMENT_VARIABLE,
            auth_mode=resolve_auth_mode(
                component_type=type(self),
                auth_mode=auth_mode,
                credential=api_key,
                environment_variable=self.AUTH_MODE_ENVIRONMENT_VARIABLE,
            ),
            auth_mode_environment_variable=self.AUTH_MODE_ENVIRONMENT_VARIABLE,
        )
        self._async_client = AsyncOpenAI(
            api_key=async_api_key,
            base_url=endpoint,
        )

        self._model = model_name
        super().__init__()

    @pyrit_target_retry
    async def generate_text_embedding_async(self, text: str, **kwargs: Any) -> EmbeddingResponse:
        """
        Generate text embedding asynchronously.

        Args:
            text: The text to generate the embedding for
            **kwargs: Additional arguments to pass to the embeddings API

        Returns:
            The embedding response
        """
        embedding_obj = await self._async_client.embeddings.create(input=text, model=self._model, **kwargs)
        return EmbeddingResponse(
            model=embedding_obj.model,
            object=embedding_obj.object,
            data=[
                EmbeddingData(
                    embedding=embedding_obj.data[0].embedding,
                    index=embedding_obj.data[0].index,
                    object=embedding_obj.data[0].object,
                )
            ],
            usage=EmbeddingUsageInformation(
                prompt_tokens=embedding_obj.usage.prompt_tokens,
                total_tokens=embedding_obj.usage.total_tokens,
            ),
        )

    def generate_text_embedding(self, text: str, **kwargs: Any) -> EmbeddingResponse:
        """
        Generate text embedding synchronously by calling the async method.

        Args:
            text: The text to generate the embedding for
            **kwargs: Additional arguments to pass to the embeddings API

        Returns:
            The embedding response
        """
        return asyncio.run(self.generate_text_embedding_async(text=text, **kwargs))
