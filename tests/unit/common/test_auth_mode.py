# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import os
from collections.abc import Generator
from unittest.mock import patch

import pytest

from pyrit.common import reset_default_values, resolve_auth_mode, set_default_value
from pyrit.embedding import OpenAITextEmbedding
from pyrit.memory.memory_embedding import default_memory_embedding_factory
from pyrit.models import EmbeddingSupport
from pyrit.prompt_target import (
    AzureBlobStorageTarget,
    AzureMLChatTarget,
    OpenAIChatTarget,
    OpenAICompletionTarget,
    OpenAIImageTarget,
    OpenAIResponseTarget,
    OpenAITarget,
    OpenAITTSTarget,
    OpenAIVideoTarget,
    PromptShieldTarget,
    PromptTarget,
    RealtimeTarget,
)

VARIABLE = "TEST_AUTH_MODE"
OPENAI = "https://test.openai.azure.com/openai/v1"

# Component, the arguments it needs besides its credential, its key variable, and its auth mode variable.
COMPONENTS: list[tuple[type[PromptTarget] | type[EmbeddingSupport], dict[str, str], str, str]] = [
    (OpenAIChatTarget, {"endpoint": OPENAI, "model_name": "m"}, "OPENAI_CHAT_KEY", "OPENAI_CHAT_AUTH_MODE"),
    (
        OpenAIResponseTarget,
        {"endpoint": OPENAI, "model_name": "m"},
        "OPENAI_RESPONSES_KEY",
        "OPENAI_RESPONSES_AUTH_MODE",
    ),
    (
        OpenAICompletionTarget,
        {"endpoint": OPENAI, "model_name": "m"},
        "OPENAI_COMPLETION_API_KEY",
        "OPENAI_COMPLETION_AUTH_MODE",
    ),
    (OpenAIImageTarget, {"endpoint": OPENAI, "model_name": "m"}, "OPENAI_IMAGE_API_KEY", "OPENAI_IMAGE_AUTH_MODE"),
    (OpenAITTSTarget, {"endpoint": OPENAI, "model_name": "m"}, "OPENAI_TTS_KEY", "OPENAI_TTS_AUTH_MODE"),
    (OpenAIVideoTarget, {"endpoint": OPENAI, "model_name": "m"}, "OPENAI_VIDEO_KEY", "OPENAI_VIDEO_AUTH_MODE"),
    (RealtimeTarget, {"endpoint": OPENAI, "model_name": "m"}, "OPENAI_REALTIME_API_KEY", "OPENAI_REALTIME_AUTH_MODE"),
    (
        OpenAITextEmbedding,
        {"endpoint": OPENAI, "model_name": "m"},
        "OPENAI_EMBEDDING_KEY",
        "OPENAI_EMBEDDING_AUTH_MODE",
    ),
    (AzureMLChatTarget, {"endpoint": "https://a.b.inference.ml.azure.com/score"}, "AZURE_ML_KEY", "AZURE_ML_AUTH_MODE"),
    (
        PromptShieldTarget,
        {"endpoint": "https://test.cognitiveservices.azure.com"},
        "AZURE_CONTENT_SAFETY_API_KEY",
        "AZURE_CONTENT_SAFETY_AUTH_MODE",
    ),
    (
        AzureBlobStorageTarget,
        {"container_url": "https://test.blob.core.windows.net/box"},
        "AZURE_STORAGE_ACCOUNT_SAS_TOKEN",
        "AZURE_STORAGE_ACCOUNT_AUTH_MODE",
    ),
]
COMPONENT_IDS = [component.__name__ for component, *_ in COMPONENTS]


@pytest.fixture(autouse=True)
def clean_configuration(patch_central_database) -> Generator[None, None, None]:
    reset_default_values()
    with patch.dict(os.environ, {}, clear=True):
        yield
    reset_default_values()


@pytest.fixture
def minted() -> Generator[None, None, None]:
    """Make every Entra ID sign-in return a provider without reaching Azure."""

    async def provider() -> str:
        return "minted"

    with (
        patch("pyrit.auth.openai_auth.get_azure_openai_auth", return_value=provider),
        patch("pyrit.prompt_target.azure_ml_chat_target.get_azure_async_token_provider", return_value=provider),
        patch("pyrit.prompt_target.prompt_shield_target.get_azure_token_provider", return_value=provider),
    ):
        yield


@pytest.mark.parametrize(
    ("auth_mode", "credential", "configured", "expected"),
    [
        ("identity", None, "api_key", "identity"),
        ("api_key", None, "identity", "api_key"),
        ("identity", "key", None, "identity"),
        (None, "key", "identity", "api_key"),
        (None, None, "identity", "identity"),
        (None, "", "identity", "identity"),
        (None, None, "none", "none"),
        (None, None, "", "api_key"),
        (None, None, None, "api_key"),
    ],
)
def test_resolve_auth_mode_order(auth_mode, credential, configured, expected) -> None:
    if configured is not None:
        os.environ[VARIABLE] = configured

    resolved = resolve_auth_mode(
        component_type=OpenAIChatTarget,
        auth_mode=auth_mode,
        credential=credential,
        environment_variable=VARIABLE,
    )

    assert resolved == expected


def test_resolve_auth_mode_without_a_variable_uses_api_key() -> None:
    assert (
        resolve_auth_mode(component_type=OpenAIChatTarget, auth_mode=None, credential=None, environment_variable=None)
        == "api_key"
    )


def test_resolve_auth_mode_names_the_variable_but_not_its_value() -> None:
    os.environ[VARIABLE] = "sk-pasted-secret"

    with pytest.raises(ValueError, match="TEST_AUTH_MODE must be one of: api_key, identity, none") as error:
        resolve_auth_mode(
            component_type=OpenAIChatTarget, auth_mode=None, credential=None, environment_variable=VARIABLE
        )

    assert "sk-pasted-secret" not in str(error.value)


@pytest.mark.parametrize("component", [OpenAIChatTarget, OpenAITextEmbedding])
def test_an_unknown_auth_mode_raises_instead_of_using_the_key(component) -> None:
    os.environ.update(OPENAI_CHAT_KEY="key", OPENAI_EMBEDDING_KEY="key")

    with pytest.raises(ValueError, match="does not support auth_mode='entra'"):
        component(endpoint=OPENAI, model_name="m", auth_mode="entra")


@pytest.mark.parametrize(("component", "arguments", "key_variable", "mode_variable"), COMPONENTS, ids=COMPONENT_IDS)
def test_without_a_key_or_an_auth_mode_the_error_names_both_variables(
    component, arguments, key_variable, mode_variable
) -> None:
    with pytest.raises(ValueError) as error:
        component(**arguments)

    assert key_variable in str(error.value)
    assert f'{mode_variable}="identity"' in str(error.value)


@pytest.mark.usefixtures("minted")
@pytest.mark.parametrize(("component", "arguments", "key_variable", "mode_variable"), COMPONENTS, ids=COMPONENT_IDS)
def test_identity_from_the_environment_ignores_the_key_variable(
    component, arguments, key_variable, mode_variable
) -> None:
    os.environ.update({key_variable: "stale-key", mode_variable: "identity"})

    built = component(**arguments)

    if isinstance(built, PromptTarget):
        credentials = {getattr(built, name, None) for name in ("_api_key", "_sas_token")}
        assert "stale-key" not in credentials
    else:
        assert built._async_client.api_key != "stale-key"


@pytest.mark.parametrize(("component", "arguments", "key_variable", "mode_variable"), COMPONENTS, ids=COMPONENT_IDS)
def test_an_explicit_credential_beats_identity_from_the_environment(
    component, arguments, key_variable, mode_variable
) -> None:
    os.environ[mode_variable] = "identity"
    credential = "sas_token" if component is AzureBlobStorageTarget else "api_key"

    built = component(**arguments, **{credential: "caller-key"})

    held = built._async_client.api_key if component is OpenAITextEmbedding else getattr(built, f"_{credential}")
    assert held == "caller-key"


@pytest.mark.usefixtures("minted")
@pytest.mark.parametrize(("component", "arguments", "key_variable", "mode_variable"), COMPONENTS, ids=COMPONENT_IDS)
def test_an_initializer_default_comes_before_the_environment(component, arguments, key_variable, mode_variable) -> None:
    os.environ.update({key_variable: "key", mode_variable: "identity"})
    set_default_value(class_type=component, parameter_name="auth_mode", value="api_key")

    built = component(**arguments)

    held = {getattr(built, name, None) for name in ("_api_key", "_sas_token")}
    assert "key" in held or built._async_client.api_key == "key"


@pytest.mark.usefixtures("minted")
def test_one_default_on_the_base_class_covers_every_openai_target() -> None:
    set_default_value(class_type=OpenAITarget, parameter_name="auth_mode", value="identity")

    for component in (OpenAIChatTarget, OpenAIResponseTarget, RealtimeTarget):
        assert component(endpoint=OPENAI, model_name="m")._auth_mode == "identity"


def test_no_key_mode_from_the_environment_does_not_send_the_configured_headers() -> None:
    os.environ.update(OPENAI_CHAT_AUTH_MODE="none", OPENAI_ADDITIONAL_REQUEST_HEADERS='{"X-Secret": "server"}')

    target = OpenAIChatTarget(endpoint="http://localhost:11434/v1", model_name="m")

    assert target._headers == {}


@pytest.mark.usefixtures("minted")
def test_the_auth_mode_does_not_change_the_identifier() -> None:
    with_key = OpenAIChatTarget(endpoint=OPENAI, model_name="m", api_key="key")
    os.environ["OPENAI_CHAT_AUTH_MODE"] = "identity"
    with_identity = OpenAIChatTarget(endpoint=OPENAI, model_name="m")

    assert with_identity.get_identifier().hash == with_key.get_identifier().hash


def test_enable_embedding_without_credentials_says_what_is_missing() -> None:
    os.environ.update(OPENAI_EMBEDDING_ENDPOINT=OPENAI, OPENAI_EMBEDDING_MODEL="m")

    with pytest.raises(ValueError, match="OPENAI_EMBEDDING_KEY.*OPENAI_EMBEDDING_AUTH_MODE"):
        default_memory_embedding_factory()
