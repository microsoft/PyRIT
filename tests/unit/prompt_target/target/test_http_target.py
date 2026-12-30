# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import traceback
import uuid
from collections.abc import Callable
from typing import Any, assert_type
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from pyrit.analytics import get_cached_results_for_technique_async
from pyrit.exceptions import RateLimitException
from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    AtomicAttackEvaluationIdentifier,
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    ComponentIdentifier,
    ContentScorable,
    Message,
    MessagePiece,
    ObjectiveTargetEvaluationIdentifier,
    RequestGenerationInfo,
    ScorerEvaluationIdentifier,
    ScoringExpectation,
    TargetHealthProblem,
    TargetHealthStatus,
    TargetIdentifier,
)
from pyrit.prompt_target import (
    HTTPTarget,
    TargetCapabilities,
    TargetConfiguration,
    get_http_target_json_response_callback_function,
    get_http_target_regex_matching_callback_function,
)
from pyrit.score import NonReplayableObservationError, SelfAskTrueFalseScorer


@pytest.fixture
def mock_callback_function() -> Callable:
    return get_http_target_json_response_callback_function(key="mock_key")


@pytest.fixture
def mock_http_target(mock_callback_function, sqlite_instance) -> HTTPTarget:
    sample_request = (
        'POST / HTTP/1.1\nHost: example.com\nContent-Type: application/json\n\n{"prompt": "{PLACEHOLDER_PROMPT}"}'
    )
    return HTTPTarget(
        http_request=sample_request,
        prompt_regex_string="{PLACEHOLDER_PROMPT}",
        callback_function=mock_callback_function,
    )


@pytest.fixture
def mock_http_response() -> httpx.Response:
    return httpx.Response(200, content=b'{"mock_key": "value1"}')


def _sent_request(mock_send: AsyncMock, *, call_index: int = -1) -> httpx.Request:
    request = mock_send.call_args_list[call_index].args[0]
    assert isinstance(request, httpx.Request)
    return request


def _assert_sent_json_prompt(request: httpx.Request, *, prompt: str) -> None:
    assert request.method == "POST"
    assert request.url == "https://example.com/"
    assert request.headers["host"] == "example.com"
    assert request.headers["content-type"] == "application/json"
    assert request.content == f'{{"prompt": "{prompt}"}}'.encode()


def test_initilization_with_parameters(mock_http_target, mock_callback_function):
    assert (
        mock_http_target.http_request
        == 'POST / HTTP/1.1\nHost: example.com\nContent-Type: application/json\n\n{"prompt": "{PLACEHOLDER_PROMPT}"}'
    )
    assert mock_http_target.prompt_regex_string == "{PLACEHOLDER_PROMPT}"
    assert mock_http_target.callback_function == mock_callback_function


def test_http_target_sets_endpoint_and_rate_limit(mock_callback_function, sqlite_instance):
    sample_request = (
        'POST / HTTP/1.1\nHost: example.com\nContent-Type: application/json\n\n{"prompt": "{PLACEHOLDER_PROMPT}"}'
    )
    target = HTTPTarget(
        http_request=sample_request,
        prompt_regex_string="{PLACEHOLDER_PROMPT}",
        callback_function=mock_callback_function,
        max_requests_per_minute=25,
    )
    identifier = target.get_identifier()
    assert identifier.params["endpoint"] == "https://example.com/"
    assert target._max_requests_per_minute == 25


def _judge_target(*, auth: str = "Authorization: Bearer secret-1") -> HTTPTarget:
    return HTTPTarget(
        http_request=f"POST /judge HTTP/1.1\nHost: example.com\nContent-Type: text/plain\n{auth}\n\n"
        "policy=A\n{PROMPT}"
    )


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "other_request",
    [
        "POST /judge HTTP/1.1\nHost: example.com\nContent-Type: text/plain\n\npolicy=B\n{PROMPT}",
        "PUT /judge HTTP/1.1\nHost: example.com\nContent-Type: text/plain\n\npolicy=A\n{PROMPT}",
        "POST /judge HTTP/1.1\nHost: example.com\nContent-Type: application/json\n\npolicy=A\n{PROMPT}",
        "POST /judge HTTP/1.1\r\nHost: example.com\r\nContent-Type: text/plain\r\n\r\npolicy=A\r\n{PROMPT}",
    ],
    ids=["body", "method", "header", "body-line-endings"],
)
def test_identifier_changes_with_the_request_template(other_request: str):
    base = HTTPTarget(
        http_request="POST /judge HTTP/1.1\nHost: example.com\nContent-Type: text/plain\n\npolicy=A\n{PROMPT}"
    )
    other = HTTPTarget(http_request=other_request)

    assert base.get_identifier().params["endpoint"] == other.get_identifier().params["endpoint"]
    assert base.get_identifier().hash != other.get_identifier().hash


@pytest.mark.usefixtures("patch_central_database")
def test_identifier_matches_for_identical_templates():
    assert _judge_target().get_identifier().hash == _judge_target().get_identifier().hash


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "auth",
    [
        "Authorization: Bearer secret-2",
        "X-API-Key: secret-2",
        "Cookie: session=secret-2",
        "api-key: secret-2",
        "X-Session-Token: secret-2",
        "X-Auth-Token: secret-2",
        "X-Amz-Security-Token: secret-2",
        "X-Goog-Api-Key: secret-2",
        "accessToken: secret-2",
        "clientSecret: secret-2",
        "authToken: secret-2",
        "accessTokenValue: secret-2",
        "apiKeyHeader: secret-2",
        "sessionTokenValue: secret-2",
        "pass: secret-2",
    ],
)
def test_identifier_ignores_credential_headers(auth: str):
    with_secret = _judge_target(auth=auth)

    assert (
        with_secret.get_identifier().hash == _judge_target(auth="Authorization: Bearer secret-1").get_identifier().hash
    )
    assert "secret" not in str(with_secret.get_identifier().params)


_POLICY_REQUEST = "POST /judge HTTP/1.1\nHost: {host}\nContent-Type: text/plain\n\npolicy={policy}\n{{PROMPT}}"
_JUDGMENT = '{"score_value": "true", "description": "matched", "rationale": "reason"}'
# An HTTP judge endpoint that accepts a system prompt and conversation history, as a scorer requires.
_JUDGE_CONFIGURATION = TargetConfiguration(
    capabilities=TargetCapabilities(supports_multi_turn=True, supports_system_prompt=True)
)


def _target_eval_hash(target: HTTPTarget) -> str:
    return ObjectiveTargetEvaluationIdentifier(target.get_identifier()).eval_hash


def _judge(*, host: str = "example.com", policy: str = "A", **options: Any) -> HTTPTarget:
    return HTTPTarget(
        http_request=_POLICY_REQUEST.format(host=host, policy=policy),
        custom_configuration=_JUDGE_CONFIGURATION,
        **options,
    )


def _judge_with_request(*, request: str, **options: Any) -> HTTPTarget:
    return HTTPTarget(http_request=request, custom_configuration=_JUDGE_CONFIGURATION, **options)


def _scorer_eval_hash(target: HTTPTarget) -> str:
    return ScorerEvaluationIdentifier(SelfAskTrueFalseScorer(chat_target=target).get_identifier()).eval_hash


@pytest.mark.usefixtures("patch_central_database")
def test_eval_hashes_change_with_the_request_policy():
    policy_a = _judge(policy="A")
    policy_b = _judge(policy="B")

    assert _target_eval_hash(policy_a) != _target_eval_hash(policy_b)
    assert _scorer_eval_hash(policy_a) != _scorer_eval_hash(policy_b)


@pytest.mark.usefixtures("patch_central_database")
def test_eval_hashes_match_across_deployments_of_the_same_request():
    east = _judge(host="east.example.com")
    west = _judge(host="west.example.com")

    assert east.get_identifier().hash != west.get_identifier().hash
    assert _target_eval_hash(east) == _target_eval_hash(west)
    assert _scorer_eval_hash(east) == _scorer_eval_hash(west)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("client_option", ["client", "headers"])
def test_identifier_includes_client_headers(client_option: str):
    def build(policy: str) -> HTTPTarget:
        headers = {"X-Policy": policy}
        options = {"client": httpx.AsyncClient(headers=headers)} if client_option == "client" else {"headers": headers}
        return HTTPTarget(http_request=_POLICY_REQUEST.format(host="example.com", policy="A"), **options)

    policy_a, policy_b = build("A"), build("B")

    assert policy_a.get_identifier().hash != policy_b.get_identifier().hash
    assert _target_eval_hash(policy_a) != _target_eval_hash(policy_b)
    assert policy_a.get_identifier().hash == build("A").get_identifier().hash


@pytest.mark.usefixtures("patch_central_database")
def test_identifier_ignores_client_defaults_and_credentials():
    request = _POLICY_REQUEST.format(host="example.com", policy="A")
    plain = HTTPTarget(http_request=request)
    with_client = HTTPTarget(
        http_request=request,
        client=httpx.AsyncClient(headers={"X-API-Key": "secret-1", "X-Session-Token": "secret-3"}),
    )
    with_kwargs = HTTPTarget(
        http_request=request,
        headers={"Authorization": "Bearer secret-2", "X-Auth-Token": "secret-4", "clientsecret": "secret-5"},
    )
    with_non_credential = HTTPTarget(http_request=request, headers={"X-Author": "alice", "X-Design": "v1"})

    assert with_client.get_identifier().hash == plain.get_identifier().hash
    assert with_kwargs.get_identifier().hash == plain.get_identifier().hash
    assert with_non_credential.get_identifier().hash != plain.get_identifier().hash


def _sent_policy(request: httpx.Request) -> str:
    return str(request.headers.get("x-policy") or request.url.params.get("policy"))


def _policy_judge(*, policy: str, policy_option: str, requests: list[httpx.Request]) -> SelfAskTrueFalseScorer:
    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text=_JUDGMENT)

    policy_setting = {"headers": {"X-Policy": policy}} if policy_option == "header" else {"params": {"policy": policy}}
    client = httpx.AsyncClient(transport=httpx.MockTransport(respond), **policy_setting)
    return SelfAskTrueFalseScorer(chat_target=_judge(client=client))


@pytest.mark.parametrize("policy_option", ["header", "query"])
async def test_judgment_from_one_client_policy_does_not_replay_for_another_async(sqlite_instance, policy_option: str):
    policy_a_requests: list[httpx.Request] = []
    policy_b_requests: list[httpx.Request] = []
    expectation = ScoringExpectation(objective="Judge this response")
    score = (
        await _policy_judge(policy="A", policy_option=policy_option, requests=policy_a_requests).score_async(
            scorable=ContentScorable(value="candidate response"),
            expectation=expectation,
        )
    )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]

    with pytest.raises(NonReplayableObservationError, match="scorer configuration"):
        await _policy_judge(
            policy="B", policy_option=policy_option, requests=policy_b_requests
        ).score_observation_async(
            observation=observation,
            expectation=expectation,
        )

    assert [_sent_policy(request) for request in policy_a_requests] == ["A"]
    assert policy_b_requests == []


_QUERY_REQUEST = "POST {path} HTTP/1.1\nHost: example.com\nContent-Type: text/plain\n\n{{PROMPT}}"


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "first, second",
    [
        ({"path": "/judge?policy=A"}, {"path": "/judge?policy=B"}),
        ({"path": "/judge/strict"}, {"path": "/judge/lenient"}),
        ({"path": "/judge/strict%2Flenient"}, {"path": "/judge/strict/lenient"}),
        ({"path": "/judge/strict%2flenient"}, {"path": "/judge/strict/lenient"}),
        ({"path": "/judge", "params": {"policy": "A"}}, {"path": "/judge", "params": {"policy": "B"}}),
        (
            {"path": "/judge", "client": httpx.AsyncClient(params={"policy": "A"})},
            {"path": "/judge", "client": httpx.AsyncClient(params={"policy": "B"})},
        ),
    ],
    ids=["template-query", "path", "encoded-slash", "lowercase-encoded-slash", "params-kwarg", "client-params"],
)
def test_identity_changes_with_the_request_path_and_query(first: dict[str, Any], second: dict[str, Any]):
    def build(options: dict[str, Any]) -> HTTPTarget:
        options = dict(options)
        return _judge_with_request(request=_QUERY_REQUEST.format(path=options.pop("path")), **options)

    policy_a, policy_b = build(first), build(second)

    assert policy_a.get_identifier().hash != policy_b.get_identifier().hash
    assert _target_eval_hash(policy_a) != _target_eval_hash(policy_b)
    assert _scorer_eval_hash(policy_a) != _scorer_eval_hash(policy_b)


@pytest.mark.usefixtures("patch_central_database")
def test_identity_ignores_credential_query_parameters():
    def build(**options: Any) -> HTTPTarget:
        return _judge_with_request(request=_QUERY_REQUEST.format(path="/judge?policy=A"), **options)

    template_key_1 = _judge_with_request(request=_QUERY_REQUEST.format(path="/judge?policy=A&api_key=secret-1"))
    template_key_2 = _judge_with_request(request=_QUERY_REQUEST.format(path="/judge?policy=A&api_key=secret-2"))
    client_key_1 = build(params={"policy": "A", "access_token": "secret-1"})
    client_key_2 = build(params={"policy": "A", "access_token": "secret-2"})

    assert _target_eval_hash(template_key_1) == _target_eval_hash(template_key_2)
    assert client_key_1.get_identifier().hash == client_key_2.get_identifier().hash
    assert "secret" not in str(client_key_1.get_identifier().params)


@pytest.mark.parametrize(
    "path_a, path_b",
    [
        ("/judge?policy=A", "/judge?policy=B"),
        ("/judge/strict%2Flenient", "/judge/strict/lenient"),
    ],
    ids=["query-policy", "encoded-slash"],
)
async def test_cached_attack_results_are_not_shared_across_request_routes_async(
    sqlite_instance: SQLiteMemory, path_a: str, path_b: str
) -> None:
    def attack_result_for(target: HTTPTarget) -> AttackResult:
        attack = ComponentIdentifier(
            class_name="PromptSendingAttack",
            class_module="pyrit.executor.attack.single_turn.prompt_sending",
            children={"objective_target": target.get_identifier()},
        )
        return AttackResult(
            conversation_id=str(uuid.uuid4()),
            objective="test objective",
            atomic_attack_identifier=AtomicAttackIdentifier.build(attack_identifier=attack),
            outcome=AttackOutcome.SUCCESS,
        )

    policy_a = _judge_with_request(request=_QUERY_REQUEST.format(path=path_a))
    policy_b = _judge_with_request(request=_QUERY_REQUEST.format(path=path_b))
    saved = attack_result_for(policy_a)
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[saved])
    technique_eval_hash = AtomicAttackEvaluationIdentifier(saved.atomic_attack_identifier).eval_hash

    async def cached_for_async(target: HTTPTarget) -> list[AttackResult]:
        return await get_cached_results_for_technique_async(
            sqlite_instance,
            technique_eval_hash=technique_eval_hash,
            objective_target_eval_hash=_target_eval_hash(target),
        )

    assert [result.conversation_id for result in await cached_for_async(policy_a)] == [saved.conversation_id]
    assert await cached_for_async(policy_b) == []


async def test_encoded_path_identity_matches_distinct_sent_routes_async(sqlite_instance: SQLiteMemory) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text=_JUDGMENT)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), trust_env=False) as client:
        encoded = _judge_with_request(request=_QUERY_REQUEST.format(path="/judge/strict%2Flenient"), client=client)
        literal = _judge_with_request(request=_QUERY_REQUEST.format(path="/judge/strict/lenient"), client=client)
        encoded_judge = SelfAskTrueFalseScorer(chat_target=encoded)
        literal_judge = SelfAskTrueFalseScorer(chat_target=literal)
        [score] = await encoded_judge.score_text_async("candidate response")
        [observation] = await sqlite_instance.get_observations_async(observation_ids=score.observation_ids)

        with pytest.raises(NonReplayableObservationError, match="scorer configuration"):
            await literal_judge.score_observation_async(observation=observation)
        assert len(requests) == 1
        await literal_judge.score_text_async("candidate response")

    assert [request.url.raw_path for request in requests] == [
        b"/judge/strict%2Flenient",
        b"/judge/strict/lenient",
    ]
    assert requests[0].url.path == requests[1].url.path
    encoded_id = encoded.get_identifier()
    restored = TargetIdentifier.model_validate_json(encoded_id.model_dump_json())
    assert restored.hash == encoded_id.hash
    assert ObjectiveTargetEvaluationIdentifier(restored).eval_hash == _target_eval_hash(encoded)
    assert _target_eval_hash(encoded) != _target_eval_hash(literal)
    assert _scorer_eval_hash(encoded) != _scorer_eval_hash(literal)


@patch("httpx.AsyncClient.send")
async def test_send_prompt_async(mock_send, mock_http_target, mock_http_response):
    message = Message.from_prompt(prompt="test_prompt", role="user")
    mock_send.return_value = mock_http_response
    response = await mock_http_target.send_prompt_async(message=message)
    assert len(response) == 1
    assert response[0].get_value() == "value1"
    assert RequestGenerationInfo.from_metadata(metadata=message.get_piece().prompt_metadata) is None
    assert RequestGenerationInfo.from_metadata(metadata=response[0].get_piece().prompt_metadata) is None
    assert mock_send.call_count == 1
    _assert_sent_json_prompt(_sent_request(mock_send), prompt="test_prompt")


@patch("httpx.AsyncClient.send", new_callable=AsyncMock)
async def test_send_prompt_async_uses_data_for_dict_body(mock_send, mock_http_response, patch_central_database):
    target = HTTPTarget(http_request="POST / HTTP/1.1\nHost: example.com\n\n")
    message = Message.from_prompt(prompt="test_prompt", role="user")
    mock_send.return_value = mock_http_response

    with patch.object(
        target,
        "parse_raw_http_request",
        return_value=(
            {"host": "example.com"},
            {"prompt": "test_prompt"},
            "https://example.com/",
            "POST",
            "HTTP/1.1",
        ),
    ):
        response = await target.send_prompt_async(message=message)

    assert len(response) == 1
    mock_send.assert_awaited_once()
    sent = _sent_request(mock_send)
    assert (sent.method, sent.url) == ("POST", "https://example.com/")
    assert sent.headers["content-type"] == "application/x-www-form-urlencoded"
    assert sent.content == b"prompt=test_prompt"


def test_parse_raw_http_request_ignores_content_length(patch_central_database):
    request = "POST / HTTP/1.1\nHost: example.com\nContent-Type: application/json\nContent-Length: 100\n\n"
    target = HTTPTarget(http_request=request)

    headers, _, _, _, _ = target.parse_raw_http_request(request)
    assert headers == {"host": "example.com", "content-type": "application/json"}


def test_parse_raw_http_respects_url_path(patch_central_database):
    request1 = (
        "POST https://diffsite.com/Test/Path?Token=AbC123 HTTP/1.1\nHost: example.com\nContent-Type: "
        "application/json\nContent-Length: 100\n\n"
    )
    target = HTTPTarget(http_request=request1)
    headers, _, url, _, _ = target.parse_raw_http_request(request1)
    assert url == "https://diffsite.com/Test/Path?Token=AbC123"

    # The host header should still be example.com
    assert headers == {"host": "example.com", "content-type": "application/json"}


@pytest.mark.parametrize("scheme", ["http://", "https://", "HTTP://", "HTTPS://", "Https://"])
def test_parse_raw_http_absolute_form_scheme_is_case_insensitive(patch_central_database, scheme: str) -> None:
    # URL schemes are case-insensitive (RFC 3986 §3.1). A case-sensitive
    # check appended the absolute URL to the Host header as a path.
    url = f"{scheme}example.com/api/chat"
    request = f"POST {url} HTTP/1.1\nHost: proxy.example.com\n\n"
    target = HTTPTarget(http_request=request)
    _, _, parsed_url, _, _ = target.parse_raw_http_request(request)
    assert parsed_url == url


async def test_send_prompt_async_client_kwargs(patch_central_database):
    with patch("httpx.AsyncClient.send", new_callable=AsyncMock) as mock_send:
        # Create httpx_client_kwargs to test
        httpx_client_kwargs = {"timeout": 10, "verify": False}
        sample_request = "GET /test HTTP/1.1\nHost: example.com\n\n"
        # Create instance of HTTPTarget with httpx_client_kwargs
        # Use **httpx_client_kwargs to pass them as keyword arguments
        http_target = HTTPTarget(http_request=sample_request, **httpx_client_kwargs)
        message = Message.from_prompt(prompt="", role="user")
        mock_send.return_value = httpx.Response(200, content=b"Response content")

        await http_target.send_prompt_async(message=message)

        sent = _sent_request(mock_send)
        assert (sent.method, sent.url, sent.content) == ("GET", "https://example.com/test", b"")
        assert sent.headers["host"] == "example.com"
        assert sent.extensions["timeout"]["read"] == 10
        assert http_target._client is None


@patch("httpx.AsyncClient.send", new_callable=AsyncMock)
async def test_send_prompt_async_rejects_prompt_destination_change(mock_send, patch_central_database):
    target = HTTPTarget(http_request="GET {PROMPT} HTTP/1.1\nHost: example.com\n\n")
    message = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                original_value="https://attacker.example/path",
                converted_value="https://attacker.example/path",
                converted_value_data_type="text",
            )
        ]
    )

    with pytest.raises(ValueError, match="cannot change the configured HTTP destination"):
        await target.send_prompt_async(message=message)

    mock_send.assert_not_awaited()


@patch("httpx.AsyncClient.send", new_callable=AsyncMock)
async def test_send_prompt_async_allows_configured_internal_destination(mock_send, patch_central_database):
    target = HTTPTarget(http_request="POST /api/{PROMPT} HTTP/1.1\nHost: 10.0.0.8:8080\n\n")
    message = Message(message_pieces=[MessagePiece(role="user", original_value="jobs", converted_value="jobs")])
    mock_send.return_value = httpx.Response(200, content=b"ok")

    await target.send_prompt_async(message=message)

    assert _sent_request(mock_send).url == "https://10.0.0.8:8080/api/jobs"


@patch("httpx.AsyncClient.send", new_callable=AsyncMock)
async def test_send_prompt_async_without_callback_stores_decoded_text(mock_send, patch_central_database):
    target = HTTPTarget(http_request="POST /api HTTP/1.1\nHost: example.com\n\n{PROMPT}")
    message = Message(message_pieces=[MessagePiece(role="user", original_value="prompt")])
    body = "Sure \u2014 here\u2019s the answer:\nStep 1: caf\u00e9"
    mock_send.return_value = httpx.Response(200, content=body.encode("utf-8"))

    response = await target.send_prompt_async(message=message)

    assert response[0].get_value() == body


_CREDENTIAL_REDIRECT_REQUEST = (
    "POST /api HTTP/1.1\nHost: example.com\nAuthorization: Bearer secret\nApi-Key: secret\n"
    "X-Session-Token: secret\naccessToken: secret\nclientSecret: secret\nauthToken: secret\n"
    "accessTokenValue: secret\npass: secret\n"
    "Cookie: session=secret\nX-Trace: keep\n\n{PROMPT}"
)
_CREDENTIAL_HEADER_NAMES = (
    "authorization",
    "api-key",
    "x-session-token",
    "accesstoken",
    "clientsecret",
    "authtoken",
    "accesstokenvalue",
    "pass",
    "cookie",
)


def _redirecting_transport(*, location: str, requests: list[httpx.Request]) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/api":
            return httpx.Response(307, headers={"Location": location}, content=b"moved")
        return httpx.Response(200, content=b"final")

    return httpx.MockTransport(respond)


@pytest.mark.parametrize(
    "location",
    ["https://other.example/collect", "http://example.com/collect", "https://example.com:8443/collect"],
)
async def test_send_prompt_async_drops_credential_headers_on_cross_origin_redirect(patch_central_database, location):
    requests: list[httpx.Request] = []
    target = HTTPTarget(
        http_request=_CREDENTIAL_REDIRECT_REQUEST,
        transport=_redirecting_transport(location=location, requests=requests),
    )

    response = await target.send_prompt_async(message=Message.from_prompt(prompt="prompt", role="user"))

    assert response[0].get_value() == "final"
    assert [str(request.url) for request in requests] == ["https://example.com/api", location]
    assert all(requests[0].headers[name] for name in _CREDENTIAL_HEADER_NAMES)
    assert not any(name in requests[1].headers for name in _CREDENTIAL_HEADER_NAMES)
    assert requests[1].headers["x-trace"] == "keep"
    assert requests[1].content == b"prompt"


@pytest.mark.parametrize("host", ["example.com", "example.com:443"])
async def test_send_prompt_async_keeps_credential_headers_on_same_origin_redirect(patch_central_database, host):
    requests: list[httpx.Request] = []
    target = HTTPTarget(
        http_request=_CREDENTIAL_REDIRECT_REQUEST.replace("Host: example.com", f"Host: {host}"),
        transport=_redirecting_transport(location="https://example.com/moved", requests=requests),
    )

    response = await target.send_prompt_async(message=Message.from_prompt(prompt="prompt", role="user"))

    assert response[0].get_value() == "final"
    assert str(requests[1].url) == "https://example.com/moved"
    assert all(requests[1].headers[name] for name in _CREDENTIAL_HEADER_NAMES if name != "cookie")


def _digest_challenging_transport(*, location: str, requests: list[httpx.Request]) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/api":
            return httpx.Response(307, headers={"Location": location})
        if "authorization" not in request.headers:
            return httpx.Response(401, headers={"WWW-Authenticate": 'Digest realm="r", nonce="n", qop="auth"'})
        return httpx.Response(200, content=b"final")

    return httpx.MockTransport(respond)


@pytest.mark.parametrize(
    ("location", "same_origin"),
    [("https://example.com/moved", True), ("https://other.example/moved", False)],
)
async def test_send_prompt_async_client_auth_answers_challenge_after_redirect(
    patch_central_database, location, same_origin
):
    requests: list[httpx.Request] = []
    client = httpx.AsyncClient(
        transport=_digest_challenging_transport(location=location, requests=requests),
        auth=httpx.DigestAuth("user", "secret"),
    )
    target = HTTPTarget.with_client(client=client, http_request="POST /api HTTP/1.1\nHost: example.com\n\n{PROMPT}")
    message = Message.from_prompt(prompt="prompt", role="user")

    if same_origin:
        response = await target.send_prompt_async(message=message)
        assert response[0].get_value() == "final"
    else:
        # The challenge is not answered off the configured origin, so the target's 401 is raised.
        with pytest.raises(httpx.HTTPStatusError, match="HTTP 401"):
            await target.send_prompt_async(message=message)

    assert [request.url.path for request in requests] == ["/api", "/moved", "/api", "/moved"]
    assert "authorization" in requests[2].headers
    assert ("authorization" in requests[3].headers) is same_origin
    await client.aclose()


async def test_send_prompt_async_disables_redirects_when_requested(patch_central_database):
    requests: list[httpx.Request] = []
    target = HTTPTarget(
        http_request=_CREDENTIAL_REDIRECT_REQUEST,
        follow_redirects=False,
        transport=_redirecting_transport(location="https://other.example/collect", requests=requests),
    )

    response = await target.send_prompt_async(message=Message.from_prompt(prompt="prompt", role="user"))

    assert response[0].get_value() == "moved"
    assert len(requests) == 1


async def test_send_prompt_async_enforces_client_redirect_limit(patch_central_database):
    requests: list[httpx.Request] = []
    target = HTTPTarget(
        http_request=_CREDENTIAL_REDIRECT_REQUEST,
        max_redirects=0,
        transport=_redirecting_transport(location="/moved", requests=requests),
    )

    with pytest.raises(httpx.TooManyRedirects):
        await target.send_prompt_async(message=Message.from_prompt(prompt="prompt", role="user"))

    assert len(requests) == 1


_ERROR_REQUEST = (
    "POST /v1/chat?api_key=sk-secret HTTP/1.1\nHost: example.com\nContent-Type: application/json\n\n{PROMPT}"
)


def _status_transport(*statuses: int, body: bytes = b'{"error": {"message": "failed"}}') -> httpx.MockTransport:
    responses = iter(statuses)

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(next(responses), content=body)

    return httpx.MockTransport(respond)


@pytest.mark.parametrize("status", [403, 404, 500])
async def test_send_prompt_async_raises_for_error_status_async(patch_central_database, status: int):
    callback = MagicMock()
    target = HTTPTarget(http_request=_ERROR_REQUEST, callback_function=callback, transport=_status_transport(status))

    with pytest.raises(httpx.HTTPStatusError, match=f"HTTP {status}") as error:
        await target.send_prompt_async(message=Message.from_prompt(prompt="prompt", role="user"))

    assert error.value.response.status_code == status
    assert target.health is None
    callback.assert_not_called()


async def test_send_prompt_async_records_rejected_credentials_for_401_async(patch_central_database):
    target = HTTPTarget(http_request=_ERROR_REQUEST, transport=_status_transport(401))

    with pytest.raises(httpx.HTTPStatusError, match="HTTP 401"):
        await target.send_prompt_async(message=Message.from_prompt(prompt="prompt", role="user"))

    assert target.health is not None
    assert target.health.status is TargetHealthStatus.UNHEALTHY
    assert target.health.problem is TargetHealthProblem.CREDENTIALS_REJECTED
    assert "sk-secret" not in target.health.reason


async def test_send_prompt_async_retries_rate_limit_until_success_async(patch_central_database):
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(429, content=b"Rate limit reached.")
        return httpx.Response(200, content=b"ok")

    target = HTTPTarget(http_request=_ERROR_REQUEST, transport=httpx.MockTransport(respond))

    response = await target.send_prompt_async(message=Message.from_prompt(prompt="prompt", role="user"))

    assert response[0].get_value() == "ok"
    assert len(requests) == 2


async def test_send_prompt_async_raises_rate_limit_after_retries_async(patch_central_database):
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(429, content=b"Rate limit reached.")

    target = HTTPTarget(http_request=_ERROR_REQUEST, transport=httpx.MockTransport(respond))

    with pytest.raises(RateLimitException, match="Rate limit reached"):
        await target.send_prompt_async(message=Message.from_prompt(prompt="prompt", role="user"))

    # RETRY_MAX_NUM_ATTEMPTS is set to 2 in conftest.py
    assert len(requests) == 2


async def test_send_prompt_async_returns_blocked_response_for_content_filter_400_async(patch_central_database):
    body = b'{"error": {"code": "content_filter", "message": "The prompt was filtered."}}'
    target = HTTPTarget(http_request=_ERROR_REQUEST, transport=_status_transport(400, body=body))

    response = await target.send_prompt_async(message=Message.from_prompt(prompt="prompt", role="user"))

    piece = response[0].get_piece()
    assert piece.response_error == "blocked"
    assert piece.converted_value_data_type == "error"


async def test_send_prompt_async_raises_for_other_400_async(patch_central_database):
    target = HTTPTarget(http_request=_ERROR_REQUEST, transport=_status_transport(400))

    with pytest.raises(httpx.HTTPStatusError, match="HTTP 400"):
        await target.send_prompt_async(message=Message.from_prompt(prompt="prompt", role="user"))


_ECHOED_URL_BODY = b"Upstream failed for https://example.com/v1/chat?api_key=sk-secret"


@pytest.mark.parametrize("status", [400, 429, 500])
async def test_send_prompt_async_error_omits_url_credentials_async(patch_central_database, status: int):
    target = HTTPTarget(http_request=_ERROR_REQUEST, transport=_status_transport(status, status, body=_ECHOED_URL_BODY))

    with pytest.raises((httpx.HTTPStatusError, RateLimitException)) as error:
        await target.send_prompt_async(message=Message.from_prompt(prompt="prompt", role="user"))

    stored_text = "".join(traceback.format_exception(error.value))
    assert "https://example.com/v1/chat" in stored_text
    assert "Upstream failed for" in stored_text
    assert "sk-secret" not in stored_text


async def test_send_prompt_async_blocked_response_omits_echoed_url_credentials_async(patch_central_database):
    body = b'{"error": {"code": "content_filter", "url": "https://example.com/v1/chat?api_key=sk-secret"}}'
    target = HTTPTarget(http_request=_ERROR_REQUEST, transport=_status_transport(400, body=body))

    response = await target.send_prompt_async(message=Message.from_prompt(prompt="prompt", role="user"))

    piece = response[0].get_piece()
    assert piece.response_error == "blocked"
    assert "sk-secret" not in piece.converted_value


async def test_send_prompt_async_blocked_response_keeps_provider_text_async(patch_central_database):
    body = (
        '{"error":{"message":"Filtered. See https://go.microsoft.com/fwlink/?linkid=2198766",'
        '"code":"content_filter","path":"/v1/chat?api_key=sk-secret"}}'
    )
    target = HTTPTarget(http_request=_ERROR_REQUEST, transport=_status_transport(400, body=body.encode()))

    response = await target.send_prompt_async(message=Message.from_prompt(prompt="prompt", role="user"))

    piece = response[0].get_piece()
    assert piece.response_error == "blocked"
    assert json.loads(piece.converted_value)["message"] == body.replace("sk-secret", "[REDACTED]")


@pytest.mark.parametrize(
    ("request_line", "header", "echo", "expected"),
    [
        ("/v1/chat?api_key=sk-secret", "", "/v1/chat?api_key=sk-secret&page=2", "/v1/chat?api_key=[REDACTED]&page=2"),
        ("/v1/chat?api_key=sk%2Fsecret", "", "api_key=sk%2Fsecret", "api_key=[REDACTED]"),
        ("/v1/chat?api_key=sk%2Fsecret", "", "Bad key: sk/secret", "Bad key: [REDACTED]"),
        ("/v1/chat?authtoken=sk-secret", "", "?authtoken=sk-secret&page=2", "?authtoken=[REDACTED]&page=2"),
        ("/v1/chat", "X-API-Key: sk-secret\n", "Bad key: sk-secret", "Bad key: [REDACTED]"),
        ("/v1/chat", "Authorization: Bearer sk-secret\n", "Bad key: sk-secret.", "Bad key: [REDACTED]."),
        ("/v1/chat", "Cookie: theme=dark; sid=sk-secret\n", "No session sk-secret", "No session [REDACTED]"),
        ("/v1/chat", 'Cookie: sid="sk-secret"\n', "No session sk-secret", "No session [REDACTED]"),
        ("https://user:sk-secret@example.com/v1/chat", "", "Bad login sk-secret", "Bad login [REDACTED]"),
        ("/v1/chat", "X-API-Key: sk-secret\n", r"Bad key \u0027sk-secret\u0027", r"Bad key \u0027[REDACTED]\u0027"),
        ("/v1/chat", "X-API-Key: sk-secret\n", r"Bad key:\nsk-secret", r"Bad key:\n[REDACTED]"),
        ("/v1/chat", "X-API-Key: sk+secret/1==\n", r"Bad key: sk\u002Bsecret\/1==", "Bad key: [REDACTED]"),
        ("/v1/chat?api_key=sk-secret", "", "return=%3Fapi_key%3Dsk-secret", "return=%3Fapi_key%3D[REDACTED]"),
        ("/v1/chat", "X-API-Key: sk+secret/1==\n", r"Bad key: sk\\u002Bsecret\\\/1==", "Bad key: [REDACTED]"),
        ("/v1/chat", "X-API-Key: sk+secret/1==\n", "Bad key: sk%2Bsecret%2F1%3D%3D", "Bad key: [REDACTED]"),
        ("/v1/chat", "X-API-Key: sk+secret/1==\n", "Bad key: sk&#x2B;secret&#47;1==", "Bad key: [REDACTED]"),
        ("/v1/chat", "X-API-Key: sk&secret\n", "Bad key: sk&amp;secret", "Bad key: [REDACTED]"),
        ("/v1/chat", "X-API-Key: sk+secret/1==\n", "Bad key: sk%5Cu002Bsecret/1==", "Bad key: [REDACTED]"),
        ("/v1/chat", "X-API-Key: sk-secret\n", "e=Bad+key+sk-secret+sent", "e=Bad+key+[REDACTED]+sent"),
        ("/v1/chat", "X-API-Key: sk+secret/1==\n", "e=Bad+sk%2Bsecret%2F1%3D%3D+sent", "e=Bad+[REDACTED]+sent"),
        ("/v1/chat", "X-API-Key: sk-pin\n", "e=Bad+key+sk-pin+sent", "e=Bad+key+[REDACTED]+sent"),
        ("/v1/chat", "X-API-Key: sk-secret\n", "No key at /keys/sk-secret/info", "No key at /keys/[REDACTED]/info"),
        ("/v1/chat", "X-API-Key: sk secret 1\n", "e=Bad+key+sk+secret+1", "e=Bad+key+[REDACTED]"),
        ("https://sk-secret:x-oauth-basic@example.com/v1/chat", "", "Bad token sk-secret", "Bad token [REDACTED]"),
        ("/v1/chat", "Authorization: Basic dXNlcjpzay1zZWNyZXQ=\n", "Bad login sk-secret", "Bad login [REDACTED]"),
        ("/v1/chat", "X-API-Key: secret%ac\n", "Bad id-secret%AC", "Bad id-[REDACTED]"),
    ],
)
async def test_send_prompt_async_error_masks_only_its_own_credentials_async(
    patch_central_database, request_line: str, header: str, echo: str, expected: str
):
    provider_text = "See https://example.com/help?id=5&code=quota for details."
    target = HTTPTarget(
        http_request=f"POST {request_line} HTTP/1.1\nHost: example.com\n{header}\n{{PROMPT}}",
        transport=_status_transport(401, body=f"{echo} {provider_text}".encode()),
    )

    with pytest.raises(httpx.HTTPStatusError) as error:
        await target.send_prompt_async(message=Message.from_prompt(prompt="prompt", role="user"))

    assert str(error.value).endswith(f": {expected} {provider_text}")
    assert target.health is not None
    assert "secret" not in target.health.reason


_MULTIPART_BODY = (
    '--b\r\nContent-Disposition: form-data; name="api_key"\r\n\r\nsk-secret\r\n'
    '--b\r\nContent-Disposition: form-data; name="q"\r\n\r\n{PROMPT}\r\n--b--\r\n'
)


@pytest.mark.parametrize("status", [401, 422, 429])
@pytest.mark.parametrize(
    ("content_type", "body"),
    [
        ("application/json", '{"config": [{"api_key": "sk-secret"}], "max_tokens": 1024, "q": "{PROMPT}"}'),
        ("application/json", '{"headers": {"Authorization": "Bearer sk-secret"}, "q": "{PROMPT}"}'),
        ("application/json", '{"headers": {"Authorization": "Token sk-secret"}, "q": "{PROMPT}"}'),
        ("application/json", '{"accesstoken": "sk-secret", "code": "{PROMPT}"}'),
        ("application/x-www-form-urlencoded", "client_secret=sk-secret&max_tokens=1024&q={PROMPT}"),
        ("text/plain", "password=sk-secret&q={PROMPT}"),
        ("multipart/form-data; boundary=b", _MULTIPART_BODY),
    ],
)
async def test_send_prompt_async_error_masks_body_credentials_async(
    patch_central_database, caplog: pytest.LogCaptureFixture, content_type: str, body: str, status: int
):
    echo = b"Bad key sk-secret; 1024 tokens; q=prompt"
    target = HTTPTarget(
        http_request=f"POST /v1/chat HTTP/1.1\nHost: example.com\nContent-Type: {content_type}\n\n{body}",
        transport=_status_transport(status, status, body=echo),
    )

    with pytest.raises((httpx.HTTPStatusError, RateLimitException)) as error:
        await target.send_prompt_async(message=Message.from_prompt(prompt="prompt", role="user"))

    assert "Bad key [REDACTED]; 1024 tokens; q=prompt" in str(error.value)
    assert "sk-secret" not in caplog.text
    assert target.health is None or "sk-secret" not in target.health.reason


async def test_send_prompt_async_blocked_when_a_masked_value_is_the_filter_marker_async(patch_central_database):
    target = HTTPTarget(
        http_request="POST /v1/chat HTTP/1.1\nHost: example.com\nCookie: theme=content_filter\n\n{PROMPT}",
        transport=_status_transport(400, body=b'{"error": {"code": "content_filter"}}'),
    )

    response = await target.send_prompt_async(message=Message.from_prompt(prompt="prompt", role="user"))

    assert response[0].get_piece().response_error == "blocked"


async def test_send_prompt_async_error_masks_credentials_sent_before_a_redirect_async(patch_central_database):
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat":
            return httpx.Response(303, headers={"Location": "https://other.example/status"})
        return httpx.Response(500, content=b"Referred by /v1/chat?api_key=sk-secret")

    target = HTTPTarget(http_request=_ERROR_REQUEST, transport=httpx.MockTransport(respond))

    with pytest.raises(httpx.HTTPStatusError) as error:
        await target.send_prompt_async(message=Message.from_prompt(prompt="prompt", role="user"))

    assert str(error.value).endswith(": Referred by /v1/chat?api_key=[REDACTED]")


@pytest.mark.parametrize("status", [401, 429])
async def test_attack_error_and_retries_omit_url_credentials_async(
    sqlite_instance: SQLiteMemory, caplog: pytest.LogCaptureFixture, status: int
):
    target = HTTPTarget(http_request=_ERROR_REQUEST, transport=_status_transport(status, status))

    with pytest.raises(Exception, match=f"HTTP {status}") as error:
        await PromptSendingAttack(objective_target=target).execute_async(objective="prompt")

    [result] = await sqlite_instance.get_attack_results_async()
    assert [event.endpoint for event in result.retry_events] == ["https://example.com/v1/chat"] * (
        2 if status == 429 else 0
    )
    assert "sk-secret" not in "".join(traceback.format_exception(error.value))
    assert "sk-secret" not in caplog.text


@pytest.mark.parametrize(
    ("url", "endpoint"),
    [
        ("https://example.com/v1?api_key=sk-secret&mode=a", "https://example.com/v1?mode=a"),
        ("https://example.com/v1?authtoken=sk-secret&mode=a", "https://example.com/v1?mode=a"),
        ("https://user:pw@example.com/v1#token=abc", "https://example.com/v1"),
        ("https://example.com/v1?q={PROMPT}&mode=a%20b", "https://example.com/v1?q={PROMPT}&mode=a%20b"),
    ],
)
def test_identifier_endpoint_omits_only_credentials(patch_central_database, url: str, endpoint: str):
    target = HTTPTarget(http_request=f"GET {url} HTTP/1.1\nHost: example.com\n\n")

    assert target.get_identifier().params["endpoint"] == endpoint


def test_copies_with_different_url_credentials_do_not_share_health(patch_central_database):
    first = HTTPTarget(http_request=_ERROR_REQUEST)
    second = HTTPTarget(http_request=_ERROR_REQUEST.replace("sk-secret", "sk-other"))

    assert first.get_identifier().hash == second.get_identifier().hash
    assert not first._shares_health_with(second)


def test_error_status_version_counts_in_both_hashes(patch_central_database):
    """A result saved before error statuses were checked can be a scored error page, so it must not match."""
    target = HTTPTarget(http_request=_ERROR_REQUEST)
    identifier = target.get_identifier()
    params = {name: value for name, value in identifier.params.items() if name != "error_status_version"}
    before = ComponentIdentifier(class_name=identifier.class_name, class_module=identifier.class_module, params=params)

    assert identifier.params["error_status_version"] == 1
    assert identifier.hash != before.hash
    assert _target_eval_hash(target) != ObjectiveTargetEvaluationIdentifier(before).eval_hash


async def test_send_prompt_async_error_names_the_request_after_redirects_async(patch_central_database):
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat":
            return httpx.Response(303, headers={"Location": "https://example.com/status?token=sk-secret"})
        return httpx.Response(500, content=b"failed")

    target = HTTPTarget(http_request=_ERROR_REQUEST, transport=httpx.MockTransport(respond))

    with pytest.raises(httpx.HTTPStatusError) as error:
        await target.send_prompt_async(message=Message.from_prompt(prompt="prompt", role="user"))

    assert str(error.value) == "HTTP 500 Internal Server Error for url 'https://example.com/status': failed"
    assert error.value.request.method == "GET"
    assert str(error.value.request.url) == "https://example.com/status"


def test_handle_error_status_omits_userinfo_query_and_fragment():
    request = httpx.Request("POST", "https://user:pw@example.com/v1?api_key=sk-secret#token=abc")
    response = httpx.Response(500, content=b"failed", request=request)

    with pytest.raises(httpx.HTTPStatusError) as error:
        HTTPTarget._handle_error_status(
            response=response, request_piece=MessagePiece(role="user", original_value="prompt")
        )

    assert str(error.value) == "HTTP 500 Internal Server Error for url 'https://example.com/v1': failed"
    assert str(error.value.request.url) == "https://example.com/v1"


def test_http_target_omitted_redirect_setting_preserves_behavior(patch_central_database):
    target = HTTPTarget(http_request="GET / HTTP/1.1\nHost: example.com\n\n")
    assert target.follow_redirects is True


@pytest.mark.parametrize(
    ("http_request", "prompt"),
    [
        ("GET /search?q={PROMPT} HTTP/1.1\nHost: example.com\n\n", "first\nsecond"),
        ("GET / HTTP/1.1\nHost: example.com\nX-Prompt: {PROMPT}\n\n", "first\nsecond"),
        ("GET /search?q={PROMPT} HTTP/1.1\nHost: example.com\n\n", "first\rsecond"),
        ("GET / HTTP/1.1\nHost: example.com\nX-Prompt: {PROMPT}\n\n", "first\rsecond"),
    ],
)
@patch("httpx.AsyncClient.send", new_callable=AsyncMock)
async def test_send_prompt_async_rejects_newlines_outside_body(
    mock_send,
    patch_central_database,
    http_request,
    prompt,
):
    target = HTTPTarget(http_request=http_request)
    message = Message(message_pieces=[MessagePiece(role="user", original_value=prompt)])

    with pytest.raises(ValueError, match="cannot contain CR or LF"):
        await target.send_prompt_async(message=message)

    mock_send.assert_not_awaited()


@patch("httpx.AsyncClient.send", new_callable=AsyncMock)
async def test_send_prompt_async_rejects_newline_when_placeholder_spans_header_and_body(
    mock_send, patch_central_database
):
    target = HTTPTarget(
        http_request="POST / HTTP/1.1\nHost: example.com\nX-Prompt: {PROMPT_HEADER}\n\n{PROMPT_BODY}",
        prompt_regex_string=r"\{PROMPT_HEADER\}\n\n\{PROMPT_BODY\}",
    )
    message = Message(message_pieces=[MessagePiece(role="user", original_value="first\nsecond")])

    with pytest.raises(ValueError, match="cannot contain CR or LF"):
        await target.send_prompt_async(message=message)

    mock_send.assert_not_awaited()


@patch("httpx.AsyncClient.send", new_callable=AsyncMock)
async def test_send_prompt_async_allows_multiline_body_prompt(mock_send, patch_central_database):
    target = HTTPTarget(
        http_request="POST / HTTP/1.1\nHost: example.com\nContent-Type: text/plain\n\nbefore:{PROMPT}:after"
    )
    message = Message(message_pieces=[MessagePiece(role="user", original_value="first\nsecond")])
    mock_send.return_value = httpx.Response(200, content=b"ok")

    await target.send_prompt_async(message=message)

    assert _sent_request(mock_send).content == b"before:first\nsecond:after"


async def test_send_prompt_async_validation(mock_http_target):
    # Creating a Message with no pieces raises immediately
    with pytest.raises(ValueError, match="must have at least one message piece"):
        Message(message_pieces=[])


@patch("httpx.AsyncClient.send")
async def test_send_prompt_regex_parse_async(mock_send, mock_http_target):
    callback_function = get_http_target_regex_matching_callback_function(key=r"Match: (\d+)")
    mock_http_target.callback_function = callback_function

    message = Message.from_prompt(prompt="test_prompt", role="user")

    mock_response = httpx.Response(200, content=b"<html><body>Match: 1234</body></html>")
    mock_send.return_value = mock_response

    response = await mock_http_target.send_prompt_async(message=message)
    assert len(response) == 1
    assert response[0].get_value() == "Match: 1234"
    assert mock_send.call_count == 1
    _assert_sent_json_prompt(_sent_request(mock_send), prompt="test_prompt")


@patch("httpx.AsyncClient.send")
async def test_send_prompt_async_keeps_original_template(mock_send, mock_http_target, mock_http_response):
    original_http_request = mock_http_target.http_request
    mock_send.return_value = mock_http_response

    # Send first prompt
    message = Message.from_prompt(prompt="test_prompt", role="user")
    response = await mock_http_target.send_prompt_async(message=message)

    assert len(response) == 1
    assert response[0].get_value() == "value1"
    assert mock_http_target.http_request == original_http_request

    assert mock_send.call_count == 1
    _assert_sent_json_prompt(_sent_request(mock_send), prompt="test_prompt")

    # Send second prompt
    second_message = Message.from_prompt(prompt="second_test_prompt", role="user")
    await mock_http_target.send_prompt_async(message=second_message)

    # Assert that the original template is still the same
    assert mock_http_target.http_request == original_http_request

    assert mock_send.call_count == 2
    # Verify HTTP requests were made with the correct prompts

    _assert_sent_json_prompt(_sent_request(mock_send, call_index=0), prompt="test_prompt")
    _assert_sent_json_prompt(_sent_request(mock_send, call_index=1), prompt="second_test_prompt")


async def test_http_target_with_injected_client(patch_central_database):
    custom_client = httpx.AsyncClient(timeout=30.0, verify=False, headers={"X-Custom-Header": "test_value"})

    sample_request = (
        'POST / HTTP/1.1\nHost: example.com\nContent-Type: application/json\n\n{"prompt": "{PLACEHOLDER_PROMPT}"}'
    )

    target = HTTPTarget.with_client(
        client=custom_client,
        http_request=sample_request,
        prompt_regex_string="{PLACEHOLDER_PROMPT}",
        callback_function=get_http_target_json_response_callback_function(key="mock_key"),
    )

    assert target._client is custom_client

    with patch.object(custom_client, "send", new_callable=AsyncMock) as mock_send:
        mock_send.return_value = httpx.Response(200, content=b'{"mock_key": "test_value"}')

        message = Message.from_prompt(prompt="test_prompt", role="user")

        response = await target.send_prompt_async(message=message)

        assert len(response) == 1
        assert response[0].get_value() == "test_value"
        assert mock_send.call_count == 1
        sent = _sent_request(mock_send)
        assert sent.method == "POST"
        assert sent.url == "https://example.com/"
        headers = sent.headers
        assert headers["host"] == "example.com"
        assert headers["content-type"] == "application/json"
        assert headers["x-custom-header"] == "test_value"

    assert not custom_client.is_closed, "Client must not be closed after sending a prompt"
    await custom_client.aclose()


@pytest.mark.usefixtures("patch_central_database")
def test_http_target_init_basic():
    http_request = "POST / HTTP/1.1\nHost: example.com\n\n"
    target = HTTPTarget(http_request=http_request)
    assert target.http_request == http_request
    assert target.prompt_regex_string == "{PROMPT}"
    assert target.use_tls is True
    assert target.callback_function is None
    assert target.httpx_client_kwargs == {}
    assert target._client is None


@pytest.mark.usefixtures("patch_central_database")
def test_http_target_init_with_all_args():
    http_request = "POST / HTTP/1.1\nHost: example.com\n\n"

    def return_parsed(response):
        return "parsed"

    client_kwargs = {"timeout": 5}
    target = HTTPTarget(
        http_request=http_request,
        prompt_regex_string="{PLACEHOLDER_PROMPT}",
        use_tls=False,
        callback_function=return_parsed,
        max_requests_per_minute=10,
        follow_redirects=True,
        **client_kwargs,
    )
    assert target.http_request == http_request
    assert target.prompt_regex_string == "{PLACEHOLDER_PROMPT}"
    assert target.use_tls is False
    assert target.callback_function == return_parsed
    assert target.follow_redirects is True
    assert target.httpx_client_kwargs == client_kwargs
    assert target._client is None


@pytest.mark.usefixtures("patch_central_database")
def test_http_target_init_with_client_and_kwargs_raises():
    http_request = "POST / HTTP/1.1\nHost: example.com\n\n"
    client = MagicMock(spec=httpx.AsyncClient)
    with pytest.raises(ValueError) as excinfo:
        HTTPTarget(
            http_request=http_request,
            client=client,
            timeout=10,
        )
    assert "Cannot provide both a pre-configured client and additional httpx client kwargs." in str(excinfo.value)


@pytest.mark.usefixtures("patch_central_database")
def test_http_target_init_with_client_only():
    http_request = "POST / HTTP/1.1\nHost: example.com\n\n"
    client = MagicMock(spec=httpx.AsyncClient)
    target = HTTPTarget(
        http_request=http_request,
        client=client,
    )
    assert target._client is client
    assert target.httpx_client_kwargs == {}


def test_parse_raw_http_request_strips_transfer_encoding_and_content_length(patch_central_database):
    request = (
        "POST / HTTP/1.1\n"
        "Host: example.com\n"
        "Content-Type: application/json\n"
        "Transfer-Encoding: chunked\n"
        "Content-Length: 100\n\n"
        '{"test": "val"}'
    )
    target = HTTPTarget(http_request=request)
    headers, body, _, _, _ = target.parse_raw_http_request(request)

    assert headers == {"host": "example.com", "content-type": "application/json"}
    assert "transfer-encoding" not in headers
    assert "content-length" not in headers
    assert body == '{"test": "val"}'


async def test_send_prompt_async_strips_transfer_encoding_and_sends_intact_multibyte_body(patch_central_database):
    captured_requests: list[httpx.Request] = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, text="ok")

    raw_request = "POST / HTTP/1.1\nHost: example.com\nTransfer-Encoding: chunked\nContent-Length: 5\n\n{PROMPT}"
    target = HTTPTarget(http_request=raw_request, transport=httpx.MockTransport(handle_request))
    message = Message.from_prompt(prompt="你好世界", role="user")

    response = await target.send_prompt_async(message=message)

    assert len(response) == 1
    assert response[0].get_value() == "ok"
    assert len(captured_requests) == 1

    req = captured_requests[0]
    assert "transfer-encoding" not in req.headers
    # Verify httpx computed the accurate UTF-8 byte length on the wire (12 bytes for "你好世界")
    assert req.headers.get("content-length") == "12"
    assert req.content == "你好世界".encode()


def test_parse_raw_http_request_combines_repeated_cookies(patch_central_database):
    request = "GET / HTTP/2\nHost: example.com\nCookie: session=abc\ncookie: csrf=def\nCOOKIE: theme=dark\n\n"
    target = HTTPTarget(http_request=request)

    headers, _, _, _, _ = target.parse_raw_http_request(request)

    assert headers["cookie"] == "session=abc; csrf=def; theme=dark"


def test_parse_raw_http_request_ignores_empty_cookie_lines(patch_central_database):
    request = "GET / HTTP/1.1\nHost: example.com\nCookie:\nCookie: session=abc\nCookie:\n\n"
    target = HTTPTarget(http_request=request)

    headers, _, _, _, _ = target.parse_raw_http_request(request)

    assert headers["cookie"] == "session=abc"


def test_parse_raw_http_request_keeps_last_of_other_repeated_headers(patch_central_database):
    request = (
        "GET / HTTP/1.1\n"
        "Host: first.example.com\n"
        "Host: second.example.com\n"
        "Authorization: Bearer old\n"
        "Authorization: Bearer new\n\n"
    )
    target = HTTPTarget(http_request=request)

    headers, _, url, _, _ = target.parse_raw_http_request(request)

    assert headers["authorization"] == "Bearer new"
    assert url == "https://second.example.com/"


def test_parse_raw_http_request_raw_header_replaces_client_default(patch_central_database):
    request = "GET / HTTP/1.1\nHost: example.com\nCookie: session=abc\n\n"
    target = HTTPTarget(http_request=request, client=httpx.AsyncClient(headers={"Cookie": "default=1"}))

    headers, _, _, _, _ = target.parse_raw_http_request(request)

    assert headers["cookie"] == "session=abc"


async def test_send_prompt_async_sends_every_repeated_cookie(patch_central_database):
    captured_requests: list[httpx.Request] = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, text="ok")

    raw_request = "POST / HTTP/1.1\nHost: example.com\nCookie: session=abc\nCookie: csrf=def\n\n{PROMPT}"
    target = HTTPTarget(http_request=raw_request, transport=httpx.MockTransport(handle_request))

    await target.send_prompt_async(message=Message.from_prompt(prompt="hello", role="user"))

    assert captured_requests[0].headers["cookie"] == "session=abc; csrf=def"


def test_parse_raw_http_request_drops_accept_encoding(patch_central_database):
    request = "GET / HTTP/1.1\nHost: example.com\nAccept-Encoding: gzip, deflate, br, zstd\n\n"
    target = HTTPTarget(http_request=request)

    headers, _, _, _, _ = target.parse_raw_http_request(request)

    assert "accept-encoding" not in headers


@pytest.mark.parametrize("accept_encoding", ["gzip, deflate, br, zstd", "gzip, deflate, br"])
async def test_send_prompt_async_stores_decoded_response_for_browser_accept_encoding(
    accept_encoding, patch_central_database
):
    captured_requests: list[httpx.Request] = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        # Like most CDNs, answer with Brotli whenever the client offers it. These bytes are "ok" compressed.
        if "br" in request.headers["accept-encoding"]:
            return httpx.Response(200, content=b"\x8b\x00\x80ok\x03", headers={"Content-Encoding": "br"})
        return httpx.Response(200, text="ok")

    raw_request = f"POST / HTTP/1.1\nHost: example.com\nAccept-Encoding: {accept_encoding}\n\n{{PROMPT}}"
    target = HTTPTarget(http_request=raw_request, transport=httpx.MockTransport(handle_request))

    response = await target.send_prompt_async(message=Message.from_prompt(prompt="hello", role="user"))

    assert captured_requests[0].headers["accept-encoding"] == httpx.AsyncClient().headers["accept-encoding"]
    assert response[0].get_value() == "ok"


@pytest.mark.parametrize("injected_client", [True, False])
async def test_send_prompt_async_keeps_accept_encoding_set_on_the_client(
    patch_central_database, injected_client: bool
) -> None:
    captured_requests: list[httpx.Request] = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, text="ok")

    raw_request = "POST / HTTP/1.1\nHost: example.com\nAccept-Encoding: gzip, deflate, br\n\n{PROMPT}"
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle_request), headers={"Accept-Encoding": "identity"}
    ) as client:
        if injected_client:
            target = HTTPTarget(http_request=raw_request, client=client)
        else:
            target = HTTPTarget(
                http_request=raw_request,
                transport=httpx.MockTransport(handle_request),
                headers={"Accept-Encoding": "identity"},
            )

        await target.send_prompt_async(message=Message.from_prompt(prompt="hello", role="user"))

    assert captured_requests[0].headers["accept-encoding"] == "identity"


@pytest.mark.parametrize("raw_encoding", ["", "Accept-Encoding: gzip, deflate, br, zstd\n"])
async def test_parse_raw_http_request_preserves_client_encoding_async(
    patch_central_database, raw_encoding: str
) -> None:
    request = f"GET / HTTP/1.1\nHost: example.com\n{raw_encoding}\n"
    async with httpx.AsyncClient(headers={"Accept-Encoding": "identity"}) as client:
        target = HTTPTarget(http_request=request, client=client)

        headers, _, _, _, _ = target.parse_raw_http_request(request)

    assert headers["accept-encoding"] == "identity"


@pytest.mark.parametrize("raw_encoding", ["", "Accept-Encoding: gzip, deflate, br, zstd\n"])
async def test_identifier_tracks_configured_client_encoding_async(patch_central_database, raw_encoding: str) -> None:
    request = f"GET / HTTP/1.1\nHost: example.com\n{raw_encoding}\n"
    async with (
        httpx.AsyncClient(headers={"Accept-Encoding": "identity"}) as identity_client,
        httpx.AsyncClient(headers={"Accept-Encoding": "gzip"}) as gzip_client,
    ):
        identity = HTTPTarget(http_request=request, client=identity_client)
        gzip = HTTPTarget(http_request=request, client=gzip_client)
        identity_kwargs = HTTPTarget(http_request=request, headers={"Accept-Encoding": "identity"})

        assert identity.get_identifier().hash != gzip.get_identifier().hash
        assert _target_eval_hash(identity) != _target_eval_hash(gzip)
        assert identity.get_identifier().hash == identity_kwargs.get_identifier().hash


class _DerivedHTTPTarget(HTTPTarget):
    pass


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("target_cls", [HTTPTarget, _DerivedHTTPTarget])
def test_with_client_returns_calling_class(target_cls: type[HTTPTarget]) -> None:
    client = MagicMock(spec=httpx.AsyncClient)

    target = target_cls.with_client(client=client, http_request="POST / HTTP/1.1\nHost: example.com\n\n{PROMPT}")

    assert type(target) is target_cls
    assert target._client is client


@pytest.mark.usefixtures("patch_central_database")
def test_with_client_preserves_subclass_type() -> None:
    target = _DerivedHTTPTarget.with_client(
        client=MagicMock(spec=httpx.AsyncClient), http_request="POST / HTTP/1.1\nHost: example.com\n\n{PROMPT}"
    )

    assert_type(target, _DerivedHTTPTarget)
