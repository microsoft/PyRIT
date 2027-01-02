# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import os
import uuid
from collections.abc import MutableSequence
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from httpx import HTTPStatusError
from openai import RateLimitError
from unit.mocks import get_sample_conversations

from pyrit.exceptions import EmptyResponseException, RateLimitException
from pyrit.memory import MemoryInterface
from pyrit.models import Message, MessagePiece, flatten_to_message_pieces
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import AzureMLChatTarget


@pytest.fixture
def sample_conversations() -> MutableSequence[MessagePiece]:
    conversations = get_sample_conversations()
    return flatten_to_message_pieces(conversations)


@pytest.fixture
def aml_online_chat(patch_central_database) -> AzureMLChatTarget:
    return AzureMLChatTarget(
        endpoint="http://aml-test-endpoint.com",
        api_key="valid_api_key",
        extra_param1="sample",
        extra_param2=1.0,
    )


def test_initialization_with_required_parameters(
    aml_online_chat: AzureMLChatTarget,
):
    assert aml_online_chat._endpoint == "http://aml-test-endpoint.com"
    assert aml_online_chat._api_key == "valid_api_key"


def test_initialization_with_extra_model_parameters(aml_online_chat: AzureMLChatTarget):
    assert aml_online_chat._extra_parameters == {"extra_param1": "sample", "extra_param2": 1.0}


def test_get_identifier_distinguishes_extra_model_parameters(patch_central_database):
    def build(**kwargs) -> AzureMLChatTarget:
        return AzureMLChatTarget(endpoint="http://aml-test-endpoint.com", api_key="valid_api_key", **kwargs)

    llama = build(stop=["<|eot_id|>"])
    mistral = build(stop=["</s>"])

    assert llama.get_identifier().params["extra_parameters"] == {"stop": ["<|eot_id|>"]}
    assert llama.get_identifier().hash != mistral.get_identifier().hash
    assert build(stop=["</s>"]).get_identifier().hash == mistral.get_identifier().hash
    assert build().get_identifier().params.get("extra_parameters") is None


def test_initialization_with_no_key_raises():
    os.environ[AzureMLChatTarget.api_key_environment_variable] = ""
    with pytest.raises(ValueError):
        AzureMLChatTarget(endpoint="http://aml-test-endpoint.com")


def test_initialization_with_no_api_raises():
    os.environ[AzureMLChatTarget.endpoint_uri_environment_variable] = ""
    with pytest.raises(ValueError):
        AzureMLChatTarget(api_key="xxxxx")


def test_no_key_recognized_aml_endpoint_falls_back_with_deprecation_warning(patch_central_database):
    """Keyless AML configurations predate explicit auth modes, so they keep working until 1.4.0."""
    with (
        patch.dict(os.environ, {AzureMLChatTarget.api_key_environment_variable: ""}),
        patch(
            "pyrit.prompt_target.azure_ml_chat_target.get_azure_async_token_provider",
        ) as mock_provider,
    ):
        with pytest.warns(DeprecationWarning, match="1.4.0"):
            target = AzureMLChatTarget(endpoint="https://my-aml.region.inference.ml.azure.com/score")

    mock_provider.assert_called_once()
    assert target._api_key == ""


def test_identity_auth_mode_ignores_env_key(patch_central_database):
    """An explicit identity choice must not be downgraded to the AZURE_ML_KEY env var."""

    async def _provider() -> str:
        return "aml-entra-token"

    with (
        patch.dict(os.environ, {AzureMLChatTarget.api_key_environment_variable: "key-from-dotenv"}),
        patch(
            "pyrit.prompt_target.azure_ml_chat_target.get_azure_async_token_provider",
            return_value=_provider,
        ),
    ):
        target = AzureMLChatTarget(
            endpoint="https://my-aml.region.inference.ml.azure.com/score",
            auth_mode="identity",
        )

    assert target._api_key_provider is _provider
    assert target._api_key == ""


@pytest.mark.parametrize(
    "explicit_key",
    ["key-passed-anyway", lambda: "caller-supplied-token"],
    ids=["key_string", "token_provider"],
)
def test_identity_auth_mode_with_explicit_key_raises(patch_central_database, explicit_key):
    """A caller's own credential must not be silently replaced by a default Entra token."""
    with patch(
        "pyrit.prompt_target.azure_ml_chat_target.get_azure_async_token_provider",
    ) as mock_provider:
        with pytest.raises(ValueError, match="cannot be combined with an explicit api_key"):
            AzureMLChatTarget(
                endpoint="https://my-aml.region.inference.ml.azure.com/score",
                api_key=explicit_key,
                auth_mode="identity",
            )

    mock_provider.assert_not_called()


def test_identity_auth_mode_non_aml_endpoint_raises(patch_central_database):
    with pytest.raises(ValueError, match="Identity-based authentication requires a recognized Azure ML"):
        AzureMLChatTarget(endpoint="http://aml-test-endpoint.com", auth_mode="identity")


def test_no_key_non_aml_endpoint_raises(patch_central_database):
    """With no key and an endpoint that is not a recognized AML host, the target
    refuses to mint a bearer token."""
    with patch.dict(os.environ, {AzureMLChatTarget.api_key_environment_variable: ""}):
        with pytest.raises(ValueError, match="recognized Azure ML"):
            AzureMLChatTarget(endpoint="https://example.com/score")


async def test_complete_chat_async(aml_online_chat: AzureMLChatTarget):
    messages = [
        Message(message_pieces=[MessagePiece(role="user", conversation_id="123", original_value="user content")]),
    ]

    with patch("pyrit.common.net_utility.make_request_and_raise_if_error_async") as mock:
        mock_response = MagicMock()
        mock_response.json.return_value = {"output": "extracted response"}
        mock.return_value = mock_response
        response = await aml_online_chat._complete_chat_async(messages)
        assert response == "extracted response"
        mock.assert_called_once()


# Test that ChatMessageNormalizer (the default) passes messages through correctly
async def test_complete_chat_async_with_default_normalizer(
    aml_online_chat: AzureMLChatTarget,
):
    messages = [
        Message(message_pieces=[MessagePiece(role="system", conversation_id="123", original_value="system content")]),
        Message(message_pieces=[MessagePiece(role="user", conversation_id="123", original_value="user content")]),
    ]

    with patch("pyrit.common.net_utility.make_request_and_raise_if_error_async", new_callable=AsyncMock) as mock:
        mock_response = MagicMock()
        mock_response.json.return_value = {"output": "extracted response"}
        mock.return_value = mock_response
        response = await aml_online_chat._complete_chat_async(messages)
        assert response == "extracted response"

        args, kwargs = mock.call_args
        body = kwargs["request_body"]

        assert body
        assert len(body["input_data"]["input_string"]) == 2
        assert body["input_data"]["input_string"][0]["role"] == "system"


async def test_complete_chat_async_bad_json_response(aml_online_chat: AzureMLChatTarget):
    messages = [
        Message(message_pieces=[MessagePiece(role="user", conversation_id="123", original_value="user content")]),
    ]

    with patch("pyrit.common.net_utility.make_request_and_raise_if_error_async", new_callable=AsyncMock) as mock:
        mock_response = MagicMock()
        mock_response.json.return_value = {"bad response"}
        mock.return_value = mock_response
        with pytest.raises(TypeError):
            await aml_online_chat._complete_chat_async(messages)


async def test_send_after_content_filtered_turn_replays_it_as_text_async(*, aml_online_chat: AzureMLChatTarget) -> None:
    request = httpx.Request("POST", "https://example.com/score")
    filtered = HTTPStatusError(
        "400",
        request=request,
        response=httpx.Response(
            400, request=request, json={"error": {"code": "content_filter", "message": "ResponsibleAIPolicyViolation"}}
        ),
    )
    answered = httpx.Response(200, request=request, json={"output": "second answer"})
    normalizer = PromptNormalizer()
    conversation_id = str(uuid.uuid4())

    with patch(
        "pyrit.common.net_utility.make_request_and_raise_if_error_async",
        new_callable=AsyncMock,
        side_effect=[filtered, answered],
    ) as mock:
        first = await normalizer.send_prompt_async(
            message=Message(
                message_pieces=[
                    MessagePiece(role="user", original_value="gets filtered", conversation_id=conversation_id)
                ]
            ),
            target=aml_online_chat,
            conversation_id=conversation_id,
        )
        second = await normalizer.send_prompt_async(
            message=Message(
                message_pieces=[MessagePiece(role="user", original_value="follow-up", conversation_id=conversation_id)]
            ),
            target=aml_online_chat,
            conversation_id=conversation_id,
        )

    assert first.get_piece().response_error == "blocked"
    assert second.get_piece().converted_value == "second answer"
    sent = mock.call_args_list[1].kwargs["request_body"]["input_data"]["input_string"]
    assert [message["role"] for message in sent] == ["user", "assistant", "user"]
    assert sent[1]["content"] == first.get_piece().converted_value


async def test_send_prompt_async_bad_request_error_adds_to_memory(aml_online_chat: AzureMLChatTarget):
    mock_memory = MagicMock(spec=MemoryInterface)
    mock_memory.get_conversation_messages_async = AsyncMock(return_value=[])
    mock_memory.add_message_to_memory_async = AsyncMock()

    aml_online_chat._memory = mock_memory

    response = MagicMock()
    response.status_code = 400
    response.text = "Bad Request"
    mock_complete_chat_async = AsyncMock(
        side_effect=HTTPStatusError(message="Bad Request", request=MagicMock(), response=response)
    )
    aml_online_chat._complete_chat_async = mock_complete_chat_async
    message = Message(message_pieces=[MessagePiece(role="user", conversation_id="123", original_value="Hello")])

    with pytest.raises(HTTPStatusError) as bre:
        await aml_online_chat.send_prompt_async(message=message)
        aml_online_chat._memory.get_conversation_messages_async.assert_called_once_with(conversation_id="123")
        aml_online_chat._memory.add_message_to_memory_async.assert_called_once_with(request=message)

    assert str(bre.value) == "Bad Request"


async def test_send_prompt_async_rate_limit_exception_adds_to_memory(aml_online_chat: AzureMLChatTarget):
    mock_memory = MagicMock(spec=MemoryInterface)
    mock_memory.get_conversation_messages_async = AsyncMock(return_value=[])
    mock_memory.add_message_to_memory_async = AsyncMock()

    aml_online_chat._memory = mock_memory

    response = MagicMock()
    response.status_code = 429
    mock_complete_chat_async = AsyncMock(
        side_effect=HTTPStatusError(message="Rate Limit Reached", request=MagicMock(), response=response)
    )
    aml_online_chat._complete_chat_async = mock_complete_chat_async
    message = Message(message_pieces=[MessagePiece(role="user", conversation_id="123", original_value="Hello")])

    with pytest.raises(RateLimitException) as rle:
        await aml_online_chat.send_prompt_async(message=message)
        aml_online_chat._memory.get_conversation_messages_async.assert_called_once_with(conversation_id="123")
        aml_online_chat._memory.add_message_to_memory_async.assert_called_once_with(request=message)

    assert str(rle.value) == "Status Code: 429, Message: Rate Limit Exception"


async def test_send_prompt_async_rate_limit_exception_retries(aml_online_chat: AzureMLChatTarget):
    response = MagicMock()
    response.status_code = 429
    mock_complete_chat_async = AsyncMock(
        side_effect=RateLimitError("Rate Limit Reached", response=response, body="Rate limit reached")
    )
    aml_online_chat._complete_chat_async = mock_complete_chat_async
    message = Message(message_pieces=[MessagePiece(role="user", conversation_id="12345", original_value="Hello")])

    with pytest.raises(RateLimitError):
        await aml_online_chat.send_prompt_async(message=message)
        # RETRY_MAX_NUM_ATTEMPTS is set to 2 in conftest.py
        assert mock_complete_chat_async.call_count == 2


async def test_send_prompt_async_empty_response_retries(aml_online_chat: AzureMLChatTarget):
    response = MagicMock()
    response.status_code = 429
    mock_complete_chat_async = AsyncMock()
    mock_complete_chat_async.return_value = None

    aml_online_chat._complete_chat_async = mock_complete_chat_async
    message = Message(message_pieces=[MessagePiece(role="user", conversation_id="12345", original_value="Hello")])

    with pytest.raises(EmptyResponseException):
        await aml_online_chat.send_prompt_async(message=message)
        # RETRY_MAX_NUM_ATTEMPTS is set to 2 in conftest.py
        assert mock_complete_chat_async.call_count == 2


def test_invalid_temperature_too_low_raises(patch_central_database):
    with pytest.raises(Exception, match="temperature must be between 0 and 2"):
        AzureMLChatTarget(
            endpoint="http://aml-test-endpoint.com",
            api_key="valid_api_key",
            temperature=-0.1,
        )


def test_invalid_temperature_too_high_raises(patch_central_database):
    with pytest.raises(Exception, match="temperature must be between 0 and 2"):
        AzureMLChatTarget(
            endpoint="http://aml-test-endpoint.com",
            api_key="valid_api_key",
            temperature=2.1,
        )


def test_invalid_top_p_too_low_raises(patch_central_database):
    with pytest.raises(Exception, match="top_p must be between 0 and 1"):
        AzureMLChatTarget(
            endpoint="http://aml-test-endpoint.com",
            api_key="valid_api_key",
            top_p=-0.1,
        )


def test_invalid_top_p_too_high_raises(patch_central_database):
    with pytest.raises(Exception, match="top_p must be between 0 and 1"):
        AzureMLChatTarget(
            endpoint="http://aml-test-endpoint.com",
            api_key="valid_api_key",
            top_p=1.1,
        )


def test_valid_temperature_and_top_p(patch_central_database):
    # Should not raise any exceptions
    target = AzureMLChatTarget(
        endpoint="http://aml-test-endpoint.com",
        api_key="valid_api_key",
        temperature=1.5,
        top_p=0.9,
    )
    assert target._temperature == 1.5
    assert target._top_p == 0.9


def test_initialization_with_async_token_provider_stores_provider(patch_central_database):
    """A callable api_key is stored as the token provider and _api_key is cleared."""

    async def async_provider() -> str:
        return "entra-token"

    target = AzureMLChatTarget(
        endpoint="http://aml-test-endpoint.com",
        api_key=async_provider,
    )

    assert target._api_key_provider is async_provider
    assert target._api_key == ""


def test_initialization_with_sync_token_provider_is_wrapped(patch_central_database):
    """A sync token provider is wrapped so it can be awaited in the async send path."""

    def sync_provider() -> str:
        return "entra-token"

    target = AzureMLChatTarget(
        endpoint="http://aml-test-endpoint.com",
        api_key=sync_provider,
    )

    # ensure_async_token_provider wraps it, so it's not the same callable but is still callable.
    assert target._api_key_provider is not None
    assert target._api_key_provider is not sync_provider
    assert callable(target._api_key_provider)
    assert target._api_key == ""


def test_initialization_with_callable_ignores_env_var(patch_central_database):
    """When a callable api_key is provided, AZURE_ML_KEY must not leak through."""

    async def async_provider() -> str:
        return "entra-token"

    with patch.dict(os.environ, {AzureMLChatTarget.api_key_environment_variable: "env-key"}):
        target = AzureMLChatTarget(
            endpoint="http://aml-test-endpoint.com",
            api_key=async_provider,
        )

    assert target._api_key_provider is async_provider
    assert target._api_key == ""


async def test_get_headers_async_resolves_token_from_provider(patch_central_database):
    """_get_headers_async awaits the configured provider and builds a Bearer header."""

    async def async_provider() -> str:
        return "fresh-entra-token"

    target = AzureMLChatTarget(
        endpoint="http://aml-test-endpoint.com",
        api_key=async_provider,
    )

    headers = await target._get_headers_async()

    assert headers == {
        "Content-Type": "application/json",
        "Authorization": "Bearer fresh-entra-token",
    }


async def test_get_headers_async_falls_back_to_static_key(patch_central_database):
    """With a static api_key, _get_headers_async returns Bearer-<key> headers."""
    target = AzureMLChatTarget(
        endpoint="http://aml-test-endpoint.com",
        api_key="static-key",
    )

    headers = await target._get_headers_async()

    assert headers == {
        "Content-Type": "application/json",
        "Authorization": "Bearer static-key",
    }


async def test_complete_chat_async_uses_token_provider_per_request(patch_central_database):
    """Each send re-acquires the token from the provider (auto-refresh)."""
    token_provider = AsyncMock(side_effect=["token-1", "token-2"])

    target = AzureMLChatTarget(
        endpoint="http://aml-test-endpoint.com",
        api_key=token_provider,
    )

    messages = [
        Message(message_pieces=[MessagePiece(role="user", conversation_id="abc", original_value="hi")]),
    ]

    with patch("pyrit.common.net_utility.make_request_and_raise_if_error_async", new_callable=AsyncMock) as mock:
        mock_response = MagicMock()
        mock_response.json.return_value = {"output": "ok"}
        mock.return_value = mock_response

        await target._complete_chat_async(messages)
        await target._complete_chat_async(messages)

        assert token_provider.await_count == 2
        headers_first = mock.call_args_list[0].kwargs["headers"]
        headers_second = mock.call_args_list[1].kwargs["headers"]
        assert headers_first["Authorization"] == "Bearer token-1"
        assert headers_second["Authorization"] == "Bearer token-2"


@pytest.mark.parametrize(
    ("headers", "expected_retry_after"),
    [
        ({"Retry-After": "15"}, 15.0),
        (
            {
                "Date": "Wed, 01 Jan 2027 12:00:00 GMT",
                "Retry-After": "Wed, 01 Jan 2027 12:00:25 GMT",
            },
            25.0,
        ),
        ({}, None),
    ],
    ids=["delta-seconds", "http-date-with-date-header", "absent"],
)
async def test_send_prompt_to_target_propagates_retry_after_on_429_async(
    aml_online_chat: AzureMLChatTarget,
    headers: dict[str, str],
    expected_retry_after: float | None,
) -> None:
    request = httpx.Request("POST", "http://aml-test-endpoint.com")
    response = httpx.Response(429, headers=headers, request=request)
    aml_online_chat._complete_chat_async = AsyncMock(
        side_effect=HTTPStatusError(message="Rate Limit Reached", request=request, response=response)
    )
    message = Message(message_pieces=[MessagePiece(role="user", conversation_id="123", original_value="Hello")])

    retry_settings = {"RETRY_MAX_NUM_ATTEMPTS": "1", "RETRY_WAIT_MIN_SECONDS": "0", "RETRY_WAIT_MAX_SECONDS": "0"}
    with patch.dict(os.environ, retry_settings), pytest.raises(RateLimitException) as exc_info:
        await aml_online_chat._send_prompt_to_target_async(normalized_conversation=[message])

    assert exc_info.value.retry_after == expected_retry_after
    assert isinstance(exc_info.value.__cause__, HTTPStatusError)
