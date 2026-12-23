# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import inspect
import logging
import math
import re
import time
from typing import TYPE_CHECKING, Any, Self, cast
from urllib.parse import urlparse

import jwt
import msal
from azure.core.credentials import AccessToken
from azure.identity import (
    AzureCliCredential,
    DefaultAzureCredential,
    InteractiveBrowserCredential,
    ManagedIdentityCredential,
    get_bearer_token_provider,
)
from azure.identity.aio import DefaultAzureCredential as AsyncDefaultAzureCredential
from azure.identity.aio import (
    get_bearer_token_provider as get_async_bearer_token_provider,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import azure.cognitiveservices.speech as speechsdk

from pyrit.auth.auth_config import REFRESH_TOKEN_BEFORE_MSEC
from pyrit.auth.authenticator import Authenticator

logger = logging.getLogger(__name__)

_TOKEN_PROVIDER_MAX_CACHE_SECONDS = 3600

# Recognised Azure OpenAI / AI Foundry hostname suffixes. Used for strict
# endpoint validation before an Entra ID bearer token is minted, so a token is
# only ever issued for a known Microsoft-operated endpoint (a substring check
# such as ``"azure" in endpoint`` is not sufficient — anyone can host a domain
# that merely contains "azure").
_AZURE_OPENAI_HOSTNAME_SUFFIXES = (
    ".openai.azure.com",
    ".ai.azure.com",
    ".services.ai.azure.com",
    ".cognitiveservices.azure.com",
)

_AZURE_AI_SCOPE = "https://ai.azure.com/.default"
# Azure Speech rejects the Azure AI audience, so it keeps the Cognitive Services scope.
_COGNITIVE_SERVICES_SCOPE = "https://cognitiveservices.azure.com/.default"

# Recognised Azure Machine Learning managed online endpoint hostname suffixes.
_AZURE_ML_HOSTNAME_SUFFIXES = (".inference.ml.azure.com",)


def is_azure_openai_endpoint(endpoint: str | None) -> bool:
    """
    Return True if ``endpoint`` resolves to a known Azure OpenAI / AI Foundry host.

    Uses a strict hostname-suffix check (not a substring search) so an Entra ID
    token is only minted for a Microsoft-operated endpoint.

    Args:
        endpoint (str | None): The endpoint URL to validate.

    Returns:
        bool: True if the endpoint's hostname ends with a recognised Azure suffix.
    """
    hostname = (urlparse(endpoint or "").hostname or "").lower()
    return any(hostname.endswith(suffix) for suffix in _AZURE_OPENAI_HOSTNAME_SUFFIXES)


def is_azure_ml_endpoint(endpoint: str | None) -> bool:
    """
    Return True if ``endpoint`` resolves to a known AML managed online host.

    Uses a strict hostname-suffix check (not a substring search).

    Args:
        endpoint (str | None): The endpoint URL to validate.

    Returns:
        bool: True if the endpoint's hostname ends with a recognised AML suffix.
    """
    hostname = (urlparse(endpoint or "").hostname or "").lower()
    return any(hostname.endswith(suffix) for suffix in _AZURE_ML_HOSTNAME_SUFFIXES)


def _get_token_expiry(token: str) -> int:
    """
    Get the time until which an Azure SDK client may reuse a token from a token provider.

    The token is decoded without signature verification because the result only controls caching.

    Args:
        token (str): The token returned by the provider.

    Returns:
        int: The token's JWT ``exp`` claim, at most one hour from now. One hour from now if the token has no
            finite numeric ``exp`` claim or is not a JWT.
    """
    latest = int(time.time()) + _TOKEN_PROVIDER_MAX_CACHE_SECONDS
    try:
        expires_on = jwt.decode(token, options={"verify_signature": False}).get("exp")
    except jwt.PyJWTError:
        return latest
    if isinstance(expires_on, bool) or not isinstance(expires_on, (int, float)):
        return latest
    if isinstance(expires_on, float) and not math.isfinite(expires_on):
        return latest
    return int(min(latest, expires_on))


async def resolve_token_async(*, token_provider: Callable[[], str | Awaitable[str]]) -> str:
    """
    Call a token provider and await the result if it is awaitable.

    Supports both synchronous providers returning a token string and asynchronous
    providers (or synchronous providers returning an awaitable).

    Args:
        token_provider (Callable[[], str | Awaitable[str]]): A callable that returns a token
            string or an awaitable resolving to a token string.

    Returns:
        str: The resolved token.
    """
    token = token_provider()
    if inspect.isawaitable(token):
        token = await token
    return cast("str", token)


class TokenProviderCredential:
    """
    Wrapper to convert a token provider callable into an Azure TokenCredential.

    This class bridges the gap between token provider functions (like those returned by
    get_azure_token_provider) and Azure SDK clients that require a TokenCredential object.
    """

    def __init__(self, token_provider: Callable[[], str | Callable[..., Any]]) -> None:
        """
        Initialize TokenProviderCredential.

        Args:
            token_provider: A callable that returns either a token string or an awaitable that returns a token string.
        """
        self._token_provider = token_provider

    def get_token(self, *scopes: str, **kwargs: Any) -> AccessToken:
        """
        Get an access token.

        Args:
            scopes: Token scopes (ignored as the scope is already configured in the token provider).
            kwargs: Additional arguments (ignored).

        Returns:
            AccessToken: The access token with expiration time.
        """
        token = str(self._token_provider())
        return AccessToken(token, _get_token_expiry(token))


class AsyncTokenProviderCredential:
    """
    Async wrapper to convert a token provider callable into an Azure AsyncTokenCredential.

    This class bridges the gap between token provider functions (sync or async) and Azure SDK
    async clients that require an AsyncTokenCredential object (with async def get_token).
    """

    def __init__(self, token_provider: Callable[[], str | Awaitable[str]]) -> None:
        """
        Initialize AsyncTokenProviderCredential.

        Args:
            token_provider: A callable that returns a token string (sync) or an awaitable that
                returns a token string (async). Both are supported transparently.
        """
        self._token_provider = token_provider

    async def get_token(self, *scopes: str, **kwargs: Any) -> AccessToken:  # pyrit-async-suffix-exempt
        """
        Get an access token asynchronously.

        Args:
            scopes: Token scopes (ignored as the scope is already configured in the token provider).
            kwargs: Additional arguments (ignored).

        Returns:
            AccessToken: The access token with expiration time.
        """
        token = str(await resolve_token_async(token_provider=self._token_provider))
        return AccessToken(token, _get_token_expiry(token))

    async def close(self) -> None:  # pyrit-async-suffix-exempt
        """No-op close for protocol compliance. The callable provider does not hold resources."""

    async def __aenter__(self) -> Self:
        """
        Enter the async context manager.

        Returns:
            AsyncTokenProviderCredential: This credential instance.
        """
        return self

    async def __aexit__(self, *args: Any) -> None:
        """Exit the async context manager."""
        await self.close()


def ensure_async_token_provider(
    api_key: str | Callable[[], str | Awaitable[str]] | None,
) -> str | Callable[[], Awaitable[str]] | None:
    """
    Ensure the api_key is either a string or an async callable.

    If a synchronous callable token provider is provided, it's automatically wrapped
    in an async function to make it compatible with async Azure SDK clients.

    Args:
        api_key: Either a string API key or a callable that returns a token (sync or async).

    Returns:
        Either a string API key or an async callable that returns a token.
    """
    if api_key is None or isinstance(api_key, str) or not callable(api_key):
        return api_key

    # Check if the callable is already async
    if inspect.iscoroutinefunction(api_key):
        return api_key

    # Wrap synchronous token provider in async function
    logger.debug(
        "Detected synchronous token provider."
        " Automatically wrapping in async function for compatibility with async client."
    )

    async def async_token_provider() -> str:  # pyrit-async-suffix-exempt
        """
        Async wrapper for synchronous token provider.

        Returns:
            str: The token string from the synchronous provider.
        """
        result = api_key()
        if isinstance(result, str):
            return result
        return await result

    return async_token_provider


class AsyncAzureAuth:
    """Own an async Azure credential for one event loop."""

    def __init__(self, token_scope: str) -> None:
        """Configure the scope without retrieving a token."""
        self._token_scope = token_scope
        self._credential = AsyncDefaultAzureCredential()

    async def get_access_token_async(self) -> AccessToken:
        """
        Retrieve or refresh the credential's cached token.

        Returns:
            AccessToken: The token for the configured scope.
        """
        return await self._credential.get_token(self._token_scope)

    async def close_async(self) -> None:
        """Close the credential before its event loop stops."""
        await self._credential.close()


class AzureAuth(Authenticator):
    """
    Azure CLI Authentication.
    """

    access_token: AccessToken
    _token_scope: str

    def __init__(self, token_scope: str, tenant_id: str = "") -> None:
        """
        Initialize Azure authentication.

        Args:
            token_scope (str): The token scope for authentication.
            tenant_id (str, optional): The tenant ID to request the token for. If empty, the credential
                chain uses its default tenant. Defaults to "".
        """
        self._tenant_id = tenant_id
        self._token_scope = token_scope
        self._set_default_token()

    def _set_default_token(self) -> None:
        """
        Set up default Azure credentials and retrieve access token.
        """
        self.azure_creds = DefaultAzureCredential()
        # DefaultAzureCredential rejects a tenant_id constructor argument, but get_token accepts one
        # and forwards it to each credential in the chain.
        token_kwargs = {"tenant_id": self._tenant_id} if self._tenant_id else {}
        self.access_token = self.azure_creds.get_token(self._token_scope, **token_kwargs)
        self.token = self.access_token.token

    def refresh_token(self) -> str:
        """
        Refresh the access token if it is expired.

        Returns:
            str: A token
        """
        curr_epoch_time_in_ms = int(time.time()) * 1_000
        access_token_epoch_expiration_time_in_ms = int(self.access_token.expires_on) * 1_000
        # Adjust the expiration time to be before the actual expiration time so that user can use the token
        # for a while before it expires. This improves user experience. The token is refreshed REFRESH_TOKEN_BEFORE_MSEC
        # before it expires.
        token_expires_on_in_ms = access_token_epoch_expiration_time_in_ms - REFRESH_TOKEN_BEFORE_MSEC
        if token_expires_on_in_ms <= curr_epoch_time_in_ms:
            # Token is expired, generate a new one
            self._set_default_token()
        return self.token

    def get_token(self) -> str:
        """
        Get the current token.

        Returns:
            str: current token
        """
        return self.token


def get_access_token_from_azure_cli(*, scope: str, tenant_id: str = "") -> str:
    """
    Get access token from Azure CLI.

    Args:
        scope (str): The scope to request.
        tenant_id (str, optional): The tenant ID. Defaults to "".

    Returns:
        str: The access token.
    """
    try:
        credential = AzureCliCredential(tenant_id=tenant_id)
        token = credential.get_token(scope)
        return cast("str", token.token)
    except Exception as e:
        logger.error(f"Failed to obtain token for '{scope}' with tenant ID '{tenant_id}': {e}")
        raise


def get_access_token_from_azure_msi(*, client_id: str, scope: str) -> str:
    """
    Connect to an AOAI endpoint via managed identity credential attached to an Azure resource.
    For proper setup and configuration of MSI
    https://learn.microsoft.com/en-us/entra/identity/managed-identities-azure-resources/overview.

    Args:
        client_id (str): The client ID of the service
        scope (str): The scope to request

    Returns:
        str: Authentication token
    """
    try:
        credential = ManagedIdentityCredential(client_id=client_id)
        token = credential.get_token(scope)
        return cast("str", token.token)
    except Exception as e:
        logger.error(f"Failed to obtain token for '{scope}' with client ID '{client_id}': {e}")
        raise


def get_access_token_from_msa_public_client(*, client_id: str, scope: str) -> str:
    """
    Use MSA account to connect to an AOAI endpoint via interactive login. A browser window
    will open and ask for login credentials.

    Args:
        client_id (str): The client ID of the service
        scope (str): The scope to request

    Returns:
        str: Authentication token
    """
    try:
        app = msal.PublicClientApplication(client_id)
        result = app.acquire_token_interactive(scopes=[scope])
        return cast("str", result["access_token"])
    except Exception as e:
        logger.error(f"Failed to obtain token for '{scope}' with client ID '{client_id}': {e}")
        raise


def get_access_token_from_interactive_login(scope: str) -> str:
    """
    Connect to an OpenAI endpoint with an interactive login from Azure. A browser window will
    open and ask for login credentials.  The token will be scoped for Azure Cognitive services.

    Args:
        scope (str): The scope to request

    Returns:
        str: Authentication token
    """
    try:
        token_provider = get_bearer_token_provider(InteractiveBrowserCredential(), scope)
        return str(token_provider())
    except Exception as e:
        logger.error(f"Failed to obtain token for '{scope}': {e}")
        raise


def get_azure_token_provider(scope: str) -> Callable[[], str]:
    """
    Get a synchronous Azure token provider using DefaultAzureCredential.

    Returns a callable that returns a bearer token string. The callable handles
    automatic token refresh.

    Args:
        scope (str): The Azure token scope (e.g., ``https://cognitiveservices.azure.com/.default``).

    Returns:
        Callable[[], str]: A token provider function that returns bearer tokens.

    Example:
        >>> token_provider = get_azure_token_provider('https://cognitiveservices.azure.com/.default')
        >>> token = token_provider()  # Get current token
    """
    try:
        return get_bearer_token_provider(DefaultAzureCredential(), scope)
    except Exception as e:
        logger.error(f"Failed to obtain token provider for '{scope}': {e}")
        raise


def get_azure_async_token_provider(scope: str) -> Callable[[], Awaitable[str]]:
    """
    Get an asynchronous Azure token provider using AsyncDefaultAzureCredential.

    Returns an async callable suitable for use with async clients like OpenAI's AsyncOpenAI.
    The callable handles automatic token refresh.

    Args:
        scope (str): The Azure token scope (e.g., ``https://cognitiveservices.azure.com/.default``).

    Returns:
        Async callable that returns bearer tokens.

    Example:
        >>> token_provider = get_azure_async_token_provider('https://cognitiveservices.azure.com/.default')
        >>> token = await token_provider()  # Get current token (in async context)
    """
    try:
        return get_async_bearer_token_provider(AsyncDefaultAzureCredential(), scope)
    except Exception as e:
        logger.error(f"Failed to obtain async token provider for '{scope}': {e}")
        raise


def get_default_azure_scope(endpoint: str) -> str:
    """
    Determine the Azure token scope for an Azure AI endpoint.

    The Azure AI audience is accepted by Azure OpenAI (``*.openai.azure.com``), AI Foundry resource and
    project endpoints (``*.services.ai.azure.com``), and Azure AI Content Safety. AI Foundry project
    endpoints (``/api/projects/...``) accept only this audience.

    Args:
        endpoint (str): The Azure endpoint URL. The same scope applies to every supported endpoint.

    Returns:
        str: The token scope ``https://ai.azure.com/.default``.
    """
    return _AZURE_AI_SCOPE


def get_azure_openai_auth(endpoint: str) -> Callable[[], Awaitable[str]]:
    """
    Get an async Azure token provider for OpenAI endpoints.

    Automatically determines the correct scope based on the endpoint URL and returns
    an async token provider suitable for use with AsyncOpenAI clients.

    Args:
        endpoint (str): The Azure OpenAI endpoint URL.

    Returns:
        Async callable that returns bearer tokens.

    Example:
        >>> from pyrit.prompt_target import OpenAIChatTarget
        >>> target = OpenAIChatTarget(
        ...     endpoint='https://myresource.openai.azure.com',
        ...     api_key=get_azure_openai_auth('https://myresource.openai.azure.com')
        ... )
    """
    scope = get_default_azure_scope(endpoint)
    return get_azure_async_token_provider(scope)


def validate_speech_region_shape(region: str) -> str:
    """
    Check that a value has the shape of an Azure region name, such as ``eastus``.

    The Speech SDK builds the service's host name from the region, so only letters and digits are accepted.
    This checks the form of the name only, not whether a region by that name exists.

    Args:
        region (str): The region to check.

    Returns:
        str: The region without surrounding whitespace.

    Raises:
        ValueError: If the region contains anything other than letters and digits.
    """
    stripped = region.strip()
    if not re.fullmatch(r"[A-Za-z0-9]+", stripped):
        raise ValueError(
            "azure_speech_region must be an Azure region name such as 'eastus', using only letters and digits."
        )
    return stripped


def get_speech_config(resource_id: str | None, key: str | None, region: str) -> speechsdk.SpeechConfig:
    """
    Get the speech config using key/region pair (for key auth scenarios) or resource_id/region pair
    (for Entra auth scenarios).

    Args:
        resource_id (str | None): The resource ID to get the token for.
        key (str | None): The Azure Speech key
        region (str): The region to get the token for.

    Returns:
        speechsdk.SpeechConfig: The speech config based on passed in args

    Raises:
        ModuleNotFoundError: If azure.cognitiveservices.speech is not installed.
        ValueError: If neither key/region nor resource_id/region is provided.
    """
    try:
        # Runtime import; the TYPE_CHECKING binding at module top is for type annotations only.
        import azure.cognitiveservices.speech as speechsdk
    except ModuleNotFoundError as e:
        logger.error(
            "Could not import azure.cognitiveservices.speech. "
            "You may need to install it via 'pip install pyrit[speech]'"
        )
        raise e

    if key and region:
        return speechsdk.SpeechConfig(
            subscription=key,
            region=region,
        )
    if resource_id and region:
        return get_speech_config_from_default_azure_credential(
            resource_id=resource_id,
            region=region,
        )
    raise ValueError("Insufficient information provided for Azure Speech service.")


async def get_speech_config_async(
    *,
    token_provider: Callable[[], str | Awaitable[str]] | None,
    resource_id: str | None,
    key: str | None,
    region: str,
) -> speechsdk.SpeechConfig:
    """
    Get the speech config, resolving a callable token provider if one is provided.

    This is the async counterpart to ``get_speech_config``. When a callable
    ``token_provider`` is supplied, it is invoked (and awaited if async) to obtain
    a token, which is then used with the ``aad#{resource_id}#{token}`` auth format.
    Otherwise, it delegates to the synchronous ``get_speech_config``.

    Args:
        token_provider (Callable | None): An optional sync or async callable that returns a token string.
        resource_id (str | None): The resource ID for Entra ID auth.
        key (str | None): The Azure Speech API key.
        region (str): The Azure region.

    Returns:
        speechsdk.SpeechConfig: The speech config based on passed in args.

    Raises:
        ModuleNotFoundError: If azure.cognitiveservices.speech is not installed.
        ValueError: If neither key/region nor resource_id/region is provided and no token_provider is given.
    """
    if token_provider:
        try:
            # Runtime import; the TYPE_CHECKING binding at module top is for type annotations only.
            import azure.cognitiveservices.speech as speechsdk
        except ModuleNotFoundError as e:
            logger.error(
                "Could not import azure.cognitiveservices.speech. "
                "You may need to install it via 'pip install pyrit[speech]'"
            )
            raise e

        token = await resolve_token_async(token_provider=token_provider)
        auth_token = f"aad#{resource_id}#{token}"
        return speechsdk.SpeechConfig(auth_token=auth_token, region=region)

    return get_speech_config(resource_id=resource_id, key=key, region=region)


def get_speech_config_from_default_azure_credential(resource_id: str, region: str) -> speechsdk.SpeechConfig:
    """
    Get the speech config for the given resource ID and region.

    Args:
        resource_id (str): The resource ID to get the token for.
        region (str): The region to get the token for.

    Returns:
        The speech config for the given resource ID and region.

    Raises:
        ModuleNotFoundError: If azure.cognitiveservices.speech is not installed.
    """
    try:
        # Runtime import; the TYPE_CHECKING binding at module top is for type annotations only.
        import azure.cognitiveservices.speech as speechsdk
    except ModuleNotFoundError as e:
        logger.error(
            "Could not import azure.cognitiveservices.speech. "
            "You may need to install it via 'pip install pyrit[speech]'"
        )
        raise e

    try:
        azure_auth = AzureAuth(token_scope=_COGNITIVE_SERVICES_SCOPE)
        token = azure_auth.get_token()
        authorization_token = "aad#" + resource_id + "#" + token
        return speechsdk.SpeechConfig(
            auth_token=authorization_token,
            region=region,
        )
    except Exception as e:
        logger.error(f"Failed to get speech config for resource ID '{resource_id}' and region '{region}': {e}")
        raise
