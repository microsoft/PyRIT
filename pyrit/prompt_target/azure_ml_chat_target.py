# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
from collections.abc import Awaitable, Callable, Mapping
from types import MappingProxyType
from typing import Any, ClassVar, cast

from httpx import HTTPStatusError

from pyrit.auth import (
    ensure_async_token_provider,
    get_azure_async_token_provider,
    is_azure_ml_endpoint,
)
from pyrit.common import default_values, net_utility, print_deprecation_message
from pyrit.exceptions import (
    EmptyResponseException,
    RateLimitException,
    extract_retry_after,
    handle_bad_request_exception,
    pyrit_target_retry,
)
from pyrit.message_normalizer import ChatMessageNormalizer
from pyrit.models import (
    ComponentIdentifier,
    Message,
    construct_response_from_request,
)
from pyrit.prompt_target.common.prompt_target import AuthMode, PromptTarget
from pyrit.prompt_target.common.target_capabilities import TargetCapabilities
from pyrit.prompt_target.common.target_configuration import TargetConfiguration
from pyrit.prompt_target.common.utils import limit_requests_per_minute, validate_temperature, validate_top_p

logger = logging.getLogger(__name__)


class AzureMLChatTarget(PromptTarget):
    """
    A prompt target for Azure Machine Learning chat endpoints.

    This class works with most chat completion Instruct models deployed on Azure AI Machine Learning
    Studio endpoints (including but not limited to: mistralai-Mixtral-8x7B-Instruct-v01,
    mistralai-Mistral-7B-Instruct-v01, Phi-3.5-MoE-instruct, Phi-3-mini-4k-instruct,
    Llama-3.2-3B-Instruct, and Meta-Llama-3.1-8B-Instruct).

    Please create or adjust environment variables (endpoint and key) as needed for the model you are using.
    """

    endpoint_uri_environment_variable: str = "AZURE_ML_MANAGED_ENDPOINT"
    api_key_environment_variable: str = "AZURE_ML_KEY"

    # AML managed online endpoints can authenticate with a Microsoft Entra ID
    # token scoped to AML, so this target supports both auth modes.
    supported_auth_modes: ClassVar[tuple[AuthMode, ...]] = ("api_key", "identity")
    server_fallback_parameters: ClassVar[Mapping[str, str | None]] = MappingProxyType({"api_key": None})
    destination_parameters: ClassVar[Mapping[str, bool]] = MappingProxyType({"endpoint": True})
    environment_backed_parameters: ClassVar[frozenset[str]] = frozenset({"endpoint"})

    # Entra ID token scope for Azure Machine Learning managed online endpoints.
    _AZURE_ML_SCOPE: ClassVar[str] = "https://ml.azure.com/.default"

    # A health check's test request is one short completion.
    _SUPPORTS_HEALTH_PROBE: ClassVar[bool] = True
    _DEFAULT_CONFIGURATION: TargetConfiguration = TargetConfiguration(
        capabilities=TargetCapabilities(
            supports_multi_message_pieces=True,
            supports_editable_history=True,
            supports_prefill=True,
            supports_multi_turn=True,
            supports_system_prompt=True,
        )
    )

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        api_key: str | Callable[[], str | Awaitable[str]] | None = None,
        auth_mode: AuthMode = "api_key",
        model_name: str = "",
        max_new_tokens: int = 400,
        temperature: float = 1.0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        max_requests_per_minute: int | None = None,
        custom_configuration: TargetConfiguration | None = None,
        **param_kwargs: Any,
    ) -> None:
        """
        Initialize an instance of the AzureMLChatTarget class.

        Args:
            endpoint (str | None): The endpoint URL for the deployed Azure ML model.
                Defaults to the value of the AZURE_ML_MANAGED_ENDPOINT environment variable.
            api_key (str | Callable[[], str | Awaitable[str]] | None): The API key for accessing
                the Azure ML endpoint, or a callable that returns a bearer token (sync or async).
                Pass a token provider (e.g. ``get_azure_async_token_provider("https://ml.azure.com/.default")``)
                to authenticate with Microsoft Entra ID against an AML managed online endpoint.
                Synchronous providers are automatically wrapped via ``ensure_async_token_provider``.
                Defaults to the value of the ``AZURE_ML_KEY`` environment variable.
            auth_mode (AuthMode): Explicitly selects how to authenticate. ``"identity"`` mints a
                Microsoft Entra ID token for the endpoint and ignores ``api_key`` and the
                ``AZURE_ML_KEY`` environment variable entirely; it requires a recognized AML managed
                online endpoint. Defaults to ``"api_key"``, which resolves the key as described above.
            model_name (str): The name of the model being used (e.g., "Llama-3.2-3B-Instruct").
                Used for identification purposes. Defaults to empty string.
            max_new_tokens (int): The maximum number of tokens to generate in the response.
                Defaults to 400.
            temperature (float): The temperature for generating diverse responses. 1.0 is most random,
                0.0 is least random. Defaults to 1.0.
            top_p (float): The top-p value for generating diverse responses. It represents
                the cumulative probability of the top tokens to keep. Defaults to 1.0.
            repetition_penalty (float): The repetition penalty for generating diverse responses.
                1.0 means no penalty with a greater value (up to 2.0) meaning more penalty for repeating tokens.
                Defaults to 1.2.
            max_requests_per_minute (int | None): Number of requests the target can handle per
                minute before hitting a rate limit. The number of requests sent to the target
                will be capped at the value provided.
            custom_configuration (TargetConfiguration | None): Override the default configuration for this target
                instance. Useful for targets whose capabilities depend on deployment configuration.
            **param_kwargs: Additional parameters to pass to the model for generating responses. Example
                parameters can be found here: https://huggingface.co/docs/api-inference/tasks/text-generation.
                Note that the link above may not be comprehensive, and specific acceptable parameters may be
                model-dependent. If a model does not accept a certain parameter that is passed in, it will be skipped
                without throwing an error.

        Raises:
            ValueError: If ``auth_mode`` is not one of ``supported_auth_modes``.
        """
        self._validate_auth_mode(auth_mode)
        endpoint_value = default_values.get_required_value(
            env_var_name=self.endpoint_uri_environment_variable, passed_value=endpoint
        )

        PromptTarget.__init__(
            self,
            max_requests_per_minute=max_requests_per_minute,
            endpoint=endpoint_value,
            model_name=model_name,
            custom_configuration=custom_configuration,
        )

        self._initialize_vars(endpoint=endpoint, api_key=api_key, auth_mode=auth_mode)

        validate_temperature(temperature)
        validate_top_p(top_p)

        self._max_new_tokens = max_new_tokens
        self._temperature = temperature
        self._top_p = top_p
        self._repetition_penalty = repetition_penalty
        self._extra_parameters = param_kwargs

    @classmethod
    def get_auth_mode_parameters(cls, *, auth_mode: AuthMode) -> dict[str, object]:
        """
        Preserve explicit authentication intent through target construction.

        Args:
            auth_mode (AuthMode): Authentication mode selected by the caller.

        Returns:
            dict[str, object]: Constructor parameters that enforce the mode.
        """
        return {"auth_mode": auth_mode}

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the identifier with Azure ML-specific parameters.

        Returns:
            ComponentIdentifier: The identifier for this target instance.
        """
        return self._create_identifier(
            params={
                "temperature": self._temperature,
                "top_p": self._top_p,
                "max_new_tokens": self._max_new_tokens,
                "repetition_penalty": self._repetition_penalty,
                "extra_parameters": self._extra_parameters or None,
            },
        )

    def _initialize_vars(
        self,
        *,
        endpoint: str | None = None,
        api_key: str | Callable[[], str | Awaitable[str]] | None = None,
        auth_mode: AuthMode = "api_key",
    ) -> None:
        """
        Set the endpoint and key for accessing the Azure ML model. Use this function to manually
        pass in your own endpoint uri and api key. Defaults to the values in the .env file for the variables
        stored in self.endpoint_uri_environment_variable and self.api_key_environment_variable (which default to
        "AZURE_ML_MANAGED_ENDPOINT" and "AZURE_ML_KEY" respectively). It is recommended to set these variables
        in the .env file and call _set_env_configuration_vars rather than passing the uri and key directly to
        this function or the target constructor.

        If ``api_key`` is a callable, it is treated as an Entra ID token provider.
        The callable is stored on ``self._api_key_provider`` and resolved per-request
        inside ``_get_headers_async``. Synchronous providers are wrapped via
        ``ensure_async_token_provider``.

        Args:
            endpoint (str | None): The endpoint uri for the deployed Azure ML model.
            api_key (str | Callable[[], str | Awaitable[str]] | None):
                The API key for accessing the Azure ML endpoint, or a callable
                which returns a bearer token, or None to fall back to the
                ``AZURE_ML_KEY`` env variable.
            auth_mode (AuthMode): ``"identity"`` mints a Microsoft Entra ID token for the endpoint;
                it ignores the ``AZURE_ML_KEY`` environment variable and rejects an explicit
                ``api_key``. ``"api_key"`` (the default) resolves a token-provider callable, then an
                explicit key, then the environment variable, and finally falls back to Entra ID on a
                recognized AML managed online endpoint. That last fallback is deprecated and is
                removed in 1.4.0, after which identity auth must be requested explicitly.

        Raises:
            ValueError: If identity auth is requested alongside an explicit ``api_key``, if identity
                auth is requested for an endpoint that is not a recognized Azure ML managed online
                endpoint, or if ``"api_key"`` auth is requested and no key is available for an
                endpoint that is not a recognized Azure ML managed online endpoint.
        """
        self._endpoint = default_values.get_required_value(
            env_var_name=self.endpoint_uri_environment_variable, passed_value=endpoint
        )
        self._api_key_provider: Callable[[], Awaitable[str]] | None

        # Identity is an explicit caller choice, so it must never be silently downgraded to a key
        # that merely happens to be present in the environment.
        if auth_mode == "identity":
            if api_key is not None:
                raise ValueError(
                    'auth_mode="identity" cannot be combined with an explicit api_key, because identity auth '
                    "mints its own Microsoft Entra ID token and would silently ignore the key or token provider "
                    "you supplied. Omit api_key to authenticate with an ambient Azure identity, or pass "
                    'auth_mode="api_key" to authenticate with the key or token provider you supplied.'
                )
            if not is_azure_ml_endpoint(self._endpoint):
                raise ValueError(
                    "Identity-based authentication requires a recognized Azure ML managed online endpoint "
                    f"(*.inference.ml.azure.com), but got '{self._endpoint}'. Pass auth_mode=\"api_key\" for "
                    "this endpoint, supplying either a key or your own token provider callable as api_key."
                )
            self._api_key_provider = self._build_azure_ml_token_provider()
            self._api_key = ""
            return

        if callable(api_key):
            normalized = ensure_async_token_provider(api_key)
            provider = cast("Callable[[], Awaitable[str]]", normalized)
            self._api_key_provider = provider
            self._api_key = ""
            return

        api_key_value = default_values.get_non_required_value(
            env_var_name=self.api_key_environment_variable, passed_value=api_key
        )
        if api_key_value:
            self._api_key_provider = None
            self._api_key = api_key_value
            return

        # Keyless configurations against a recognized AML endpoint predate explicit auth modes, so the
        # implicit Entra fallback stays until 1.4.0 rather than breaking them at the next minor release.
        if is_azure_ml_endpoint(self._endpoint):
            print_deprecation_message(
                old_item=(
                    "Falling back to Microsoft Entra ID authentication in AzureMLChatTarget when no API key "
                    "is configured"
                ),
                new_item='AzureMLChatTarget(auth_mode="identity")',
                removed_in="1.4.0",
            )
            self._api_key_provider = self._build_azure_ml_token_provider()
            self._api_key = ""
            return

        raise ValueError(
            f"No API key available for endpoint '{self._endpoint}'. Set the "
            f"{self.api_key_environment_variable} environment variable, pass api_key (a key or a token "
            'provider callable), or pass auth_mode="identity" to authenticate with Microsoft Entra ID on a '
            "recognized Azure ML managed online endpoint (*.inference.ml.azure.com)."
        )

    def _build_azure_ml_token_provider(self) -> Callable[[], Awaitable[str]]:
        """
        Build an async Entra ID token provider scoped to Azure Machine Learning.

        Returns:
            Callable[[], Awaitable[str]]: An async-compatible bearer token provider.
        """
        normalized = ensure_async_token_provider(get_azure_async_token_provider(self._AZURE_ML_SCOPE))
        return cast("Callable[[], Awaitable[str]]", normalized)

    @pyrit_target_retry
    @limit_requests_per_minute
    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        """
        Asynchronously send a message to the Azure ML chat target.

        Args:
            normalized_conversation (list[Message]): The full conversation
                (history + current message) after running the normalization
                pipeline. The current message is the last element.

        Returns:
            list[Message]: A list containing the response from the prompt target.

        Raises:
            EmptyResponseException: If the response from the chat is empty.
            RateLimitException: If the target rate limit is exceeded.
            HTTPStatusError: For any other HTTP errors during the process.
        """
        message = normalized_conversation[-1]
        request = message.message_pieces[0]

        logger.info(f"Sending the following prompt to the prompt target: {request}")

        try:
            resp_text = await self._complete_chat_async(
                messages=normalized_conversation,
            )

            if not resp_text:
                raise EmptyResponseException(message="The chat returned an empty response.")

            response_entry = construct_response_from_request(request=request, response_text_pieces=[resp_text])
        except HTTPStatusError as hse:
            if hse.response.status_code == 400:
                # Handle Bad Request
                response_entry = handle_bad_request_exception(response_text=hse.response.text, request=request)
            elif hse.response.status_code == 429:
                raise RateLimitException(retry_after=extract_retry_after(error=hse)) from hse
            else:
                raise hse

        logger.info("Received the following response from the prompt target" + f"{response_entry.get_value()}")
        return [response_entry]

    async def _complete_chat_async(
        self,
        messages: list[Message],
    ) -> str:
        """
        Completes a chat interaction by generating a response to the given input prompt.

        This is a synchronous wrapper for the asynchronous _generate_and_extract_response method.

        Args:
            messages (list[Message]): The message objects containing the role and content.

        Returns:
            str: The generated response message.

        Raises:
            EmptyResponseException: If the response from the chat is empty.
            Exception: For any other errors during the process.
        """
        headers = await self._get_headers_async()
        payload = await self._construct_http_body_async(messages)

        response = await net_utility.make_request_and_raise_if_error_async(
            endpoint_uri=self._endpoint, method="POST", request_body=payload, headers=headers
        )

        try:
            return str(response.json()["output"])
        except Exception as e:
            if response.json() == {}:
                raise EmptyResponseException(message="The chat returned an empty response.") from e
            raise type(e)(
                f"Exception obtaining response from the target. Returned response: {response.json()}. "
                f"Exception: {str(e)}"
            ) from e

    async def _construct_http_body_async(
        self,
        messages: list[Message],
    ) -> dict[str, Any]:
        """
        Construct the HTTP request body for the AML online endpoint.

        Args:
            messages: List of chat messages to include in the request body.

        Returns:
            dict: The constructed HTTP request body.
        """
        wire_format = ChatMessageNormalizer()
        messages_dict = await wire_format.normalize_to_dicts_async(messages)

        # Parameters include additional ones passed in through **kwargs. Those not accepted by the model will
        # be ignored. We only include commonly supported parameters here - model-specific parameters like
        # stop sequences should be passed via **param_kwargs since different models use different EOS tokens.
        return {
            "input_data": {
                "input_string": messages_dict,
                "parameters": {
                    "max_new_tokens": self._max_new_tokens,
                    "temperature": self._temperature,
                    "top_p": self._top_p,
                    "repetition_penalty": self._repetition_penalty,
                }
                | self._extra_parameters,
            }
        }

    def _credential_values(self) -> tuple[str, ...]:
        """
        Get the API key this target sends.

        Returns:
            tuple[str, ...]: The key, or none when a token provider supplies the tokens.
        """
        return (self._api_key,) if self._api_key else ()

    async def _get_headers_async(self) -> dict[str, str]:
        """
        Headers for accessing the AML inference endpoint.

        Resolves the bearer token from the configured Entra ID token provider when one
        is set; otherwise uses the static API key supplied at construction.

        Returns:
            headers(dict): contains bearer token (static key or freshly-acquired Entra
            token) and content-type: JSON.
        """
        if self._api_key_provider is None:
            token = self._api_key
        else:
            token = await self._api_key_provider()
        return {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + token,
        }

    def _validate_request(self, *, normalized_conversation: list[Message]) -> None:
        pass
