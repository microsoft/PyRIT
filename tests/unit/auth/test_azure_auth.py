# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import pytest
from azure.core.credentials import AccessToken
from azure.core.pipeline import PipelineContext, PipelineRequest
from azure.core.pipeline.policies import AsyncBearerTokenCredentialPolicy
from azure.core.rest import HttpRequest

from pyrit.auth import (
    AsyncTokenProviderCredential,
    AzureAuth,
    TokenProviderCredential,
    ensure_async_token_provider,
    get_azure_token_provider,
    get_default_azure_scope,
    is_azure_ml_endpoint,
    is_azure_openai_endpoint,
    resolve_token_async,
)
from pyrit.auth.azure_auth import (
    get_speech_config,
    get_speech_config_from_default_azure_credential,
    validate_speech_region_shape,
)

curr_epoch_time = int(time.time())
mock_token = "fake token"
_TOKEN_TIME = 1_700_000_000


@pytest.mark.parametrize("returns_awaitable", [False, True])
async def test_ensure_async_token_provider_preserves_string_and_awaitable_results(returns_awaitable):
    async def token_async() -> str:
        return mock_token

    def provider():
        return token_async() if returns_awaitable else mock_token

    wrapped = ensure_async_token_provider(provider)
    assert callable(wrapped)
    assert await wrapped() == mock_token


async def test_resolve_token_async_with_sync_provider():
    def provider() -> str:
        return mock_token

    assert await resolve_token_async(token_provider=provider) == mock_token


async def test_resolve_token_async_with_async_provider():
    async def provider() -> str:
        return mock_token

    assert await resolve_token_async(token_provider=provider) == mock_token


async def test_resolve_token_async_with_sync_provider_returning_awaitable():
    async def token_async() -> str:
        return mock_token

    def provider():
        return token_async()

    assert await resolve_token_async(token_provider=provider) == mock_token


def is_speechsdk_installed():
    try:
        import azure.cognitiveservices.speech  # type: ignore[ty:import-not-found]  # noqa: F401

        return True
    except ModuleNotFoundError:
        return False


def test_get_token_on_init() -> None:
    with patch("azure.identity.DefaultAzureCredential.get_token", return_value=AccessToken(mock_token, _TOKEN_TIME)):
        test_instance = AzureAuth(token_scope="https://mocked_endpoint.azure.com")
        assert test_instance.token == mock_token


def test_get_token_forwards_tenant_id() -> None:
    with patch(
        "azure.identity.DefaultAzureCredential.get_token", return_value=AccessToken(mock_token, _TOKEN_TIME)
    ) as mock_get_token:
        AzureAuth(token_scope="https://mocked_endpoint.azure.com", tenant_id="my-tenant")
        mock_get_token.assert_called_once_with("https://mocked_endpoint.azure.com", tenant_id="my-tenant")


def test_get_token_omits_tenant_id_when_not_set() -> None:
    with patch(
        "azure.identity.DefaultAzureCredential.get_token", return_value=AccessToken(mock_token, _TOKEN_TIME)
    ) as mock_get_token:
        AzureAuth(token_scope="https://mocked_endpoint.azure.com")
        mock_get_token.assert_called_once_with("https://mocked_endpoint.azure.com")


@pytest.mark.parametrize("elapsed_seconds", [0, 301])
def test_refresh_no_expiration(elapsed_seconds: int) -> None:
    with (
        patch(
            "azure.identity.DefaultAzureCredential.get_token",
            return_value=AccessToken(mock_token, _TOKEN_TIME + 3600),
        ) as mock_get_token,
        patch("pyrit.auth.azure_auth.time.time", return_value=_TOKEN_TIME + elapsed_seconds),
    ):
        test_instance = AzureAuth(token_scope="https://mocked_endpoint.azure.com")
        token = test_instance.refresh_token()
        assert token == mock_token
        mock_get_token.assert_called_once()


def test_refresh_expiration() -> None:
    with (
        patch(
            "azure.identity.DefaultAzureCredential.get_token",
            side_effect=[AccessToken("expired", _TOKEN_TIME), AccessToken(mock_token, _TOKEN_TIME + 3600)],
        ) as mock_get_token,
        patch("pyrit.auth.azure_auth.time.time", return_value=_TOKEN_TIME),
    ):
        test_instance = AzureAuth(token_scope="https://mocked_endpoint.azure.com")
        token = test_instance.refresh_token()
        assert token == mock_token
        assert mock_get_token.call_count == 2


def test_get_azure_token_provider_get_token():
    with (
        patch("azure.identity.DefaultAzureCredential.get_token") as mock_default_cred,
        patch(
            "builtins.hasattr",
            side_effect=lambda obj, attr: False if attr == "get_token_info" else getattr(obj, attr, None) is not None,
        ),
    ):
        mock_default_cred.return_value = MagicMock(token=mock_token, expires_on=curr_epoch_time)
        token_provider = get_azure_token_provider(scope="https://mocked_endpoint.azure.com")
        assert token_provider() == mock_token


def test_get_azure_token_provider_get_token_info():
    with (
        patch("azure.identity.DefaultAzureCredential.get_token_info") as mock_default_cred,
        patch(
            "builtins.hasattr",
            side_effect=lambda obj, attr: True if attr == "get_token_info" else getattr(obj, attr, None) is not None,
        ),
    ):
        mock_default_cred.return_value = MagicMock(token=mock_token, expires_on=curr_epoch_time)
        token_provider = get_azure_token_provider(scope="https://mocked_endpoint.azure.com")
        assert token_provider() == mock_token


@pytest.mark.skipif(not is_speechsdk_installed(), reason="Azure Speech SDK is not installed.")
@patch("azure.cognitiveservices.speech.SpeechConfig")
@patch("pyrit.auth.azure_auth.AzureAuth")
def test_get_speech_config_from_default_azure_credential(mock_azure_auth_class: Any, mock_speech_config: Any) -> None:
    """Test get_speech_config_from_default_azure_credential creates proper SpeechConfig."""
    # Mock AzureAuth instance
    mock_azure_auth_instance = MagicMock()
    mock_azure_auth_instance.get_token.return_value = "test_token"
    mock_azure_auth_class.return_value = mock_azure_auth_instance

    # Mock SpeechConfig
    mock_config = MagicMock()
    mock_speech_config.return_value = mock_config

    # Call the function
    result = get_speech_config_from_default_azure_credential(resource_id="test_resource_id", region="test_region")

    # Verify AzureAuth was created with correct scope
    mock_azure_auth_class.assert_called_once_with(token_scope="https://cognitiveservices.azure.com/.default")

    # Verify get_token was called
    mock_azure_auth_instance.get_token.assert_called_once()

    # Verify SpeechConfig was created with auth_token and region
    expected_auth_token = "aad#test_resource_id#test_token"
    mock_speech_config.assert_called_once_with(auth_token=expected_auth_token, region="test_region")

    assert result == mock_config


@pytest.mark.skipif(not is_speechsdk_installed(), reason="Azure Speech SDK is not installed.")
@patch("azure.cognitiveservices.speech.SpeechConfig")
def test_get_speech_config_with_key_and_region(mock_speech_config: Any) -> None:
    """Test get_speech_config with key and region uses SpeechConfig directly."""
    mock_config = MagicMock()
    mock_speech_config.return_value = mock_config

    result = get_speech_config(resource_id=None, key="test_key", region="test_region")

    mock_speech_config.assert_called_once_with(subscription="test_key", region="test_region")
    assert result == mock_config


@pytest.mark.skipif(not is_speechsdk_installed(), reason="Azure Speech SDK is not installed.")
@patch("pyrit.auth.azure_auth.get_speech_config_from_default_azure_credential")
def test_get_speech_config_with_resource_id_and_region(mock_get_speech_config_from_cred: Any) -> None:
    """Test get_speech_config with resource_id and region uses credential auth."""
    mock_config = MagicMock()
    mock_get_speech_config_from_cred.return_value = mock_config

    result = get_speech_config(resource_id="test_resource_id", key=None, region="test_region")

    mock_get_speech_config_from_cred.assert_called_once_with(resource_id="test_resource_id", region="test_region")
    assert result == mock_config


@pytest.mark.skipif(not is_speechsdk_installed(), reason="Azure Speech SDK is not installed.")
def test_get_speech_config_insufficient_info_raises_error() -> None:
    """Test get_speech_config raises ValueError with insufficient information."""
    with pytest.raises(ValueError, match="Insufficient information provided for Azure Speech service"):
        get_speech_config(resource_id=None, key=None, region="test_region")


@pytest.mark.parametrize(
    ("region", "expected"),
    [("eastus", "eastus"), ("EastUS", "EastUS"), ("usgovvirginia", "usgovvirginia"), (" westus2\n", "westus2")],
)
def test_validate_speech_region_shape_accepts_region_names(region: str, expected: str) -> None:
    assert validate_speech_region_shape(region) == expected


@pytest.mark.parametrize(
    "region",
    ["example.com#", "example.com/x?", "user@example.com", "eastus.example.com", "east us", "east-us", "east_us", ""],
)
def test_validate_speech_region_shape_rejects_anything_else(region: str) -> None:
    with pytest.raises(ValueError, match="azure_speech_region must be an Azure region name"):
        validate_speech_region_shape(region)


def test_get_access_token_from_interactive_login_returns_token():
    from pyrit.auth.azure_auth import get_access_token_from_interactive_login

    with (
        patch("pyrit.auth.azure_auth.InteractiveBrowserCredential") as mock_cred_cls,
        patch("pyrit.auth.azure_auth.get_bearer_token_provider") as mock_provider_fn,
    ):
        mock_provider_fn.return_value = MagicMock(return_value="test_token_123")
        result = get_access_token_from_interactive_login(scope="https://cognitiveservices.azure.com/.default")

    assert result == "test_token_123"
    mock_cred_cls.assert_called_once()
    mock_provider_fn.assert_called_once()


def test_get_access_token_from_interactive_login_propagates_exception():
    from pyrit.auth.azure_auth import get_access_token_from_interactive_login

    with (
        patch("pyrit.auth.azure_auth.InteractiveBrowserCredential"),
        patch("pyrit.auth.azure_auth.get_bearer_token_provider", side_effect=ValueError("auth failed")),
    ):
        with pytest.raises(ValueError, match="auth failed"):
            get_access_token_from_interactive_login(scope="https://test.scope")


class TestIsAzureOpenAIEndpoint:
    """Strict hostname-suffix validation for Azure OpenAI / AI Foundry endpoints."""

    @pytest.mark.parametrize(
        "endpoint",
        [
            "https://my-resource.openai.azure.com",
            "https://my-resource.openai.azure.com/openai/deployments/gpt-4o",
            "https://my-resource.openai.azure.com:443/openai/v1?api-version=1",
            "https://my-project.ai.azure.com",
            "https://my-project.services.ai.azure.com",
            "https://my-resource.cognitiveservices.azure.com",
            "https://MY-RESOURCE.OpenAI.Azure.Com",  # case-insensitive
            "wss://my-resource.openai.azure.com/openai/v1",
            "WSS://my-resource.openai.azure.com:443/openai/v1",
        ],
    )
    def test_recognises_valid_endpoints(self, endpoint: str) -> None:
        assert is_azure_openai_endpoint(endpoint) is True

    @pytest.mark.parametrize(
        "endpoint",
        [
            None,
            "",
            "not a url",
            "https://openai.com",
            "https://api.openai.com/v1",
            "https://my-resource.notazure.com",
            "http://my-resource.openai.azure.com",
            "ws://my-resource.openai.azure.com",
            "wss://user:password@my-resource.openai.azure.com",
            "wss://my-resource.openai.azure.com:8443",
            "wss://openai.azure.com.attacker.com",
            "//my-resource.openai.azure.com",
            "https://user:password@my-resource.openai.azure.com",
            "https://my-resource.openai.azure.com:8443",
            "https://my-resource.openai.azure.com:",
            "https://my-resource.openai.azure.com:bad",
            "https://[my-resource.openai.azure.com",
            "https://.openai.azure.com",
            "https://my-resource..openai.azure.com",
            "https://my-resource\t.openai.azure.com",
            "https://-my-resource.openai.azure.com",
            # Suffix-injection / spoofing: the real suffix is only a substring, not the host suffix.
            "https://evil.openai.azure.com.attacker.com",
            "https://openai.azure.com.attacker.com",
            "https://myopenai.azure.com",  # ".azure.com" without a recognised leading label
        ],
    )
    def test_rejects_invalid_or_spoofed_endpoints(self, endpoint: str | None) -> None:
        assert is_azure_openai_endpoint(endpoint) is False

    def test_does_not_match_azure_ml_endpoint(self) -> None:
        assert is_azure_openai_endpoint("https://my-endpoint.inference.ml.azure.com") is False


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://my-resource.services.ai.azure.com/api/projects/my-project/openai/v1",
        "https://my-resource.openai.azure.com/openai/v1",
        "https://my-resource.cognitiveservices.azure.com",
    ],
)
def test_get_default_azure_scope_uses_azure_ai_audience(endpoint: str) -> None:
    assert get_default_azure_scope(endpoint) == "https://ai.azure.com/.default"


class TestIsAzureMLEndpoint:
    """Strict hostname-suffix validation for Azure ML managed online endpoints."""

    @pytest.mark.parametrize(
        "endpoint",
        [
            "https://my-endpoint.inference.ml.azure.com",
            "https://my-endpoint.inference.ml.azure.com/score",
            "https://my-endpoint.region.inference.ml.azure.com:443/score",
            "https://MY-ENDPOINT.Inference.ML.Azure.Com",  # case-insensitive
        ],
    )
    def test_recognises_valid_endpoints(self, endpoint: str) -> None:
        assert is_azure_ml_endpoint(endpoint) is True

    @pytest.mark.parametrize(
        "endpoint",
        [
            None,
            "",
            "https://my-resource.openai.azure.com",
            "https://my-endpoint.inference.ml.azure.com.attacker.com",  # suffix injection
            "https://myinference.ml.azure.com",
            "http://my-endpoint.inference.ml.azure.com",
            "wss://my-endpoint.inference.ml.azure.com",
            "https://@my-endpoint.inference.ml.azure.com",
            "https://my-endpoint.inference.ml.azure.com:8443",
            "https://my-endpoint.inference.ml.azure.com:65536",
            "https://my-endpoint..inference.ml.azure.com",
        ],
    )
    def test_rejects_invalid_or_spoofed_endpoints(self, endpoint: str | None) -> None:
        assert is_azure_ml_endpoint(endpoint) is False


def _jwt_token(**claims: Any) -> str:
    return jwt.encode(claims, "k" * 32, algorithm="HS256")


async def _get_expires_on_async(*, token: str, use_async: bool) -> int:
    with patch("pyrit.auth.azure_auth.time.time", return_value=_TOKEN_TIME):
        if use_async:
            access_token = await AsyncTokenProviderCredential(lambda: token).get_token("scope")
        else:
            access_token = TokenProviderCredential(lambda: token).get_token("scope")
    assert access_token.token == token
    return access_token.expires_on


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "exp_offset, expected_offset",
    [(600, 600), (-10, -10), (86400, 3600), (10**400, 3600)],
    ids=["jwt_exp", "past_exp", "long_exp_capped", "huge_int_exp_capped"],
)
async def test_token_provider_credential_expires_on_follows_jwt_exp(
    use_async: bool, exp_offset: int, expected_offset: int
) -> None:
    token = _jwt_token(exp=_TOKEN_TIME + exp_offset)

    expires_on = await _get_expires_on_async(token=token, use_async=use_async)

    assert expires_on == _TOKEN_TIME + expected_offset


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "token",
    [
        "opaque-token",
        "not.a.jwt",
        _jwt_token(sub="user"),
        _jwt_token(exp="soon"),
        _jwt_token(exp=True),
        _jwt_token(exp=float("-inf")),
    ],
    ids=["opaque", "undecodable", "no_exp", "non_numeric_exp", "boolean_exp", "non_finite_exp"],
)
async def test_token_provider_credential_without_usable_exp_expires_in_one_hour(use_async: bool, token: str) -> None:
    expires_on = await _get_expires_on_async(token=token, use_async=use_async)

    assert expires_on == _TOKEN_TIME + 3600


@pytest.mark.parametrize(
    "second_request_offset, expected_provider_calls",
    [(60, 1), (600, 2)],
    ids=["token_still_valid", "token_expired"],
)
async def test_async_token_provider_credential_refreshes_only_when_token_expires(
    second_request_offset: int, expected_provider_calls: int
) -> None:
    provider = AsyncMock(side_effect=[_jwt_token(exp=_TOKEN_TIME + 600), _jwt_token(exp=_TOKEN_TIME + 4200)])
    policy = AsyncBearerTokenCredentialPolicy(AsyncTokenProviderCredential(provider), "scope")

    for offset in (0, second_request_offset):
        request = PipelineRequest(HttpRequest("GET", "https://mock.azure.com/"), PipelineContext(None))
        with patch("time.time", return_value=_TOKEN_TIME + offset):
            await policy.on_request(request)

    assert provider.call_count == expected_provider_calls
