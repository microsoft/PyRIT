# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import os
from unittest.mock import patch

import pytest

from pyrit.auth import resolve_openai_auth
from pyrit.common import AuthMode

AZURE_ENDPOINT = "https://my-resource.openai.azure.com/openai/v1"
NON_AZURE_ENDPOINT = "https://api.openai.com/v1"
API_KEY_ENV_VAR = "OPENAI_CHAT_API_KEY"


@pytest.fixture
def minted_provider():
    async def _provider() -> str:
        return "entra-token"

    with patch("pyrit.auth.openai_auth.get_azure_openai_auth", return_value=_provider) as mock_auth:
        yield _provider, mock_auth


def test_identity_ignores_env_var_api_key(minted_provider):
    """An explicit identity choice must not be downgraded to a key sitting in the environment."""
    provider, mock_auth = minted_provider
    with patch.dict(os.environ, {API_KEY_ENV_VAR: "sk-SECRET-FROM-DOTENV"}):
        resolved = resolve_openai_auth(
            endpoint=AZURE_ENDPOINT,
            api_key=None,
            api_key_environment_variable=API_KEY_ENV_VAR,
            auth_mode="identity",
        )

    assert resolved is provider
    mock_auth.assert_called_once_with(AZURE_ENDPOINT)


@pytest.mark.parametrize(
    "explicit_key",
    ["sk-explicit", lambda: "caller-supplied-token"],
    ids=["key_string", "token_provider"],
)
def test_identity_with_explicit_api_key_raises(minted_provider, explicit_key):
    """Identity plus an explicit credential is contradictory. Silently dropping a caller's token
    provider would authenticate as a different principal than the one they supplied."""
    _, mock_auth = minted_provider
    with pytest.raises(ValueError, match="cannot be combined with an explicit api_key"):
        resolve_openai_auth(
            endpoint=AZURE_ENDPOINT,
            api_key=explicit_key,
            api_key_environment_variable=API_KEY_ENV_VAR,
            auth_mode="identity",
        )

    mock_auth.assert_not_called()


def test_identity_raises_for_non_azure_endpoint():
    with pytest.raises(ValueError, match="Identity-based authentication requires a recognized Azure"):
        resolve_openai_auth(
            endpoint=NON_AZURE_ENDPOINT,
            api_key=None,
            api_key_environment_variable=API_KEY_ENV_VAR,
            auth_mode="identity",
        )


@pytest.mark.parametrize("auth_mode", ["api_key", "identity"])
def test_nonstandard_port_never_uses_entra(auth_mode: AuthMode) -> None:
    with (
        patch.dict(os.environ, {API_KEY_ENV_VAR: ""}),
        patch("pyrit.auth.openai_auth.get_azure_openai_auth") as mock_auth,
        pytest.raises(ValueError, match="recognized Azure OpenAI"),
    ):
        resolve_openai_auth(
            endpoint="https://my-resource.openai.azure.com:8443",
            api_key=None,
            api_key_environment_variable=API_KEY_ENV_VAR,
            auth_mode=auth_mode,
        )

    mock_auth.assert_not_called()


def test_default_auth_mode_uses_env_var():
    with patch.dict(os.environ, {API_KEY_ENV_VAR: "sk-from-env"}):
        resolved = resolve_openai_auth(
            endpoint=AZURE_ENDPOINT,
            api_key=None,
            api_key_environment_variable=API_KEY_ENV_VAR,
        )

    assert resolved == "sk-from-env"


@pytest.mark.parametrize("endpoint", [AZURE_ENDPOINT, "https://my-resource.openai.azure.com:8443"])
def test_api_key_mode_prefers_explicit_key_over_env_var(endpoint: str) -> None:
    with patch.dict(os.environ, {API_KEY_ENV_VAR: "sk-from-env"}):
        resolved = resolve_openai_auth(
            endpoint=endpoint,
            api_key="sk-explicit",
            api_key_environment_variable=API_KEY_ENV_VAR,
            auth_mode="api_key",
        )

    assert resolved == "sk-explicit"


def test_api_key_mode_wraps_callable_before_reading_env_var():
    def sync_provider() -> str:
        return "callable-token"

    with patch.dict(os.environ, {API_KEY_ENV_VAR: "sk-from-env"}):
        resolved = resolve_openai_auth(
            endpoint=AZURE_ENDPOINT,
            api_key=sync_provider,
            api_key_environment_variable=API_KEY_ENV_VAR,
        )

    assert callable(resolved)
    assert resolved is not sync_provider


@pytest.mark.parametrize("endpoint", [AZURE_ENDPOINT, NON_AZURE_ENDPOINT])
def test_api_key_mode_without_a_key_raises_and_names_identity(endpoint: str, minted_provider):
    """A missing key never signs in with Entra ID on its own. The error says how to ask for it."""
    _, mock_auth = minted_provider
    with patch.dict(os.environ, {API_KEY_ENV_VAR: ""}):
        with pytest.raises(ValueError, match="No API key available") as exc_info:
            resolve_openai_auth(
                endpoint=endpoint,
                api_key=None,
                api_key_environment_variable=API_KEY_ENV_VAR,
            )

    mock_auth.assert_not_called()
    message = str(exc_info.value)
    assert 'auth_mode="identity"' in message
    assert API_KEY_ENV_VAR in message


def test_none_reads_no_key_and_mints_no_token(minted_provider):
    """A no-key endpoint must receive neither the server's key nor an Entra token, even on an Azure host."""
    _, mock_auth = minted_provider
    with patch.dict(os.environ, {API_KEY_ENV_VAR: "sk-SECRET-FROM-DOTENV"}):
        resolved = resolve_openai_auth(
            endpoint=AZURE_ENDPOINT,
            api_key=None,
            api_key_environment_variable=API_KEY_ENV_VAR,
            auth_mode="none",
        )

    assert resolved == "not-needed"
    mock_auth.assert_not_called()


@pytest.mark.parametrize(
    "explicit_key",
    ["sk-explicit", "", lambda: "caller-supplied-token"],
    ids=["key_string", "empty_string", "token_provider"],
)
def test_none_with_explicit_api_key_raises(explicit_key):
    with pytest.raises(ValueError, match='auth_mode="none" cannot be combined with an explicit api_key'):
        resolve_openai_auth(
            endpoint=NON_AZURE_ENDPOINT,
            api_key=explicit_key,
            api_key_environment_variable=API_KEY_ENV_VAR,
            auth_mode="none",
        )
