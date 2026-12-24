# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the Entra ID auth middleware."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qsl, urlsplit

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request
from starlette.responses import JSONResponse

from pyrit.auth import get_caller_principal
from pyrit.backend.authentication_policy import AuthenticationPolicy
from pyrit.backend.mcp_server import MCPEndpoint
from pyrit.backend.middleware.auth import (
    AuthenticatedUser,
    AuthenticationError,
    EntraAuthMiddleware,
    caller_principal,
    require_admin,
)
from pyrit.backend.services.media_url_signing import build_signed_media_url


def _make_middleware() -> EntraAuthMiddleware:
    return EntraAuthMiddleware(MagicMock())


def _entra_policy(
    *, allowed_group_ids: tuple[str, ...] = ("allowed-group",), admin_group_id: str = ""
) -> AuthenticationPolicy:
    return AuthenticationPolicy(
        mode="entra",
        tenant_id="test-tenant",
        client_id="test-client",
        allowed_group_ids=allowed_group_ids,
        admin_group_id=admin_group_id,
    )


def _request_with_policy(policy: AuthenticationPolicy) -> Request:
    app = FastAPI()
    app.state.authentication_policy = policy
    return Request(
        {
            "type": "http",
            "app": app,
            "path": "/api/targets",
            "root_path": "",
            "method": "GET",
            "headers": [(b"host", b"localhost")],
        }
    )


def _response(*, status_code: int, data: dict[str, object]) -> MagicMock:
    response = MagicMock(spec=httpx.Response)
    response.status_code = status_code
    response.json.return_value = data
    return response


def _client_context(client: AsyncMock) -> MagicMock:
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=client)
    context.__aexit__ = AsyncMock(return_value=False)
    return context


def test_require_admin_rejects_anonymous_request_by_default() -> None:
    request = _request_with_policy(AuthenticationPolicy(mode="local"))
    request.state.user = None

    with pytest.raises(HTTPException) as error:
        require_admin(request)

    assert error.value.status_code == 403


def test_require_admin_allows_explicit_local_development_override() -> None:
    request = _request_with_policy(AuthenticationPolicy(mode="local", allow_unauthenticated_admin=True))
    request.state.user = None

    require_admin(request)


async def test_authenticate_with_graph_resolves_groups_when_restricted() -> None:
    middleware = _make_middleware()
    policy = _entra_policy(allowed_group_ids=("group-1",))
    client = AsyncMock(spec=httpx.AsyncClient)
    client.get.return_value = _response(
        status_code=200,
        data={
            "id": "user-1",
            "displayName": "Test User",
            "mail": None,
            "userPrincipalName": "test@example.com",
        },
    )
    client.post.return_value = _response(status_code=200, data={"value": ["group-1"]})

    with patch("pyrit.backend.middleware.auth.httpx.AsyncClient", return_value=_client_context(client)):
        result = await middleware._authenticate_with_graph_async(token="graph-token", policy=policy)

    assert isinstance(result, AuthenticatedUser)
    assert result.email == "test@example.com"
    assert result.groups == ["group-1"]
    assert client.post.call_args.args[0] == EntraAuthMiddleware._GRAPH_CHECK_MEMBER_GROUPS_URL
    assert client.post.call_args.kwargs["json"] == {"groupIds": ["group-1"]}


async def test_authenticate_with_graph_marks_admin_membership() -> None:
    middleware = _make_middleware()
    policy = _entra_policy(admin_group_id="admin-group")
    client = AsyncMock(spec=httpx.AsyncClient)
    client.get.return_value = _response(
        status_code=200,
        data={"id": "admin-1", "displayName": "Admin User", "mail": "admin@example.com"},
    )
    client.post.return_value = _response(status_code=200, data={"value": ["admin-group"]})

    with patch("pyrit.backend.middleware.auth.httpx.AsyncClient", return_value=_client_context(client)):
        result = await middleware._authenticate_with_graph_async(token="graph-token", policy=policy)

    assert result.is_admin is True
    assert middleware._is_authorized(result, policy=policy) is True
    assert client.post.call_args.kwargs["json"] == {"groupIds": ["admin-group", "allowed-group"]}


@pytest.mark.parametrize(
    "graph_status, expected_status",
    [(401, 401), (403, 403), (429, 503), (500, 503)],
)
async def test_authenticate_with_graph_maps_profile_errors(graph_status: int, expected_status: int) -> None:
    middleware = _make_middleware()
    client = AsyncMock(spec=httpx.AsyncClient)
    client.get.return_value = _response(status_code=graph_status, data={})

    with patch("pyrit.backend.middleware.auth.httpx.AsyncClient", return_value=_client_context(client)):
        with pytest.raises(AuthenticationError) as error:
            await middleware._authenticate_with_graph_async(token="graph-token", policy=_entra_policy())

    assert error.value.status_code == expected_status


async def test_authenticate_with_graph_returns_service_unavailable_on_network_error() -> None:
    middleware = _make_middleware()
    client = AsyncMock(spec=httpx.AsyncClient)
    client.get.side_effect = httpx.ConnectError("Graph unavailable")

    with patch("pyrit.backend.middleware.auth.httpx.AsyncClient", return_value=_client_context(client)):
        with pytest.raises(AuthenticationError) as error:
            await middleware._authenticate_with_graph_async(token="graph-token", policy=_entra_policy())

    assert error.value.status_code == 503


async def test_authenticate_with_graph_rejects_non_object_profile() -> None:
    middleware = _make_middleware()
    client = AsyncMock(spec=httpx.AsyncClient)
    client.get.return_value = _response(status_code=200, data={})
    client.get.return_value.json.return_value = []

    with patch("pyrit.backend.middleware.auth.httpx.AsyncClient", return_value=_client_context(client)):
        with pytest.raises(AuthenticationError) as error:
            await middleware._authenticate_with_graph_async(token="graph-token", policy=_entra_policy())

    assert error.value.status_code == 503


async def test_check_group_memberships_batches_allowed_group_ids() -> None:
    allowed_group_ids = [f"group-{index:02}" for index in range(21)]
    middleware = _make_middleware()
    policy = _entra_policy(allowed_group_ids=tuple(reversed(allowed_group_ids)))
    client = AsyncMock(spec=httpx.AsyncClient)
    client.post.side_effect = [
        _response(status_code=200, data={"value": ["group-00"]}),
        _response(status_code=200, data={"value": ["group-20"]}),
    ]

    result = await middleware._check_group_memberships_async(client=client, token="graph-token", policy=policy)

    assert result == ["group-00", "group-20"]
    assert client.post.await_count == 2
    assert client.post.await_args_list[0].kwargs["json"] == {"groupIds": allowed_group_ids[:20]}
    assert client.post.await_args_list[1].kwargs["json"] == {"groupIds": allowed_group_ids[20:]}


@pytest.mark.parametrize("graph_status, expected_status", [(401, 401), (403, 403), (429, 503)])
async def test_check_group_memberships_maps_graph_errors(graph_status: int, expected_status: int) -> None:
    middleware = _make_middleware()
    client = AsyncMock(spec=httpx.AsyncClient)
    client.post.return_value = _response(status_code=graph_status, data={})

    with pytest.raises(AuthenticationError) as error:
        await middleware._check_group_memberships_async(
            client=client,
            token="graph-token",
            policy=_entra_policy(),
        )

    assert error.value.status_code == expected_status


async def test_authenticate_with_graph_rejects_non_object_membership_data() -> None:
    middleware = _make_middleware()
    client = AsyncMock(spec=httpx.AsyncClient)
    client.get.return_value = _response(
        status_code=200,
        data={"id": "user-1", "displayName": "Test User", "mail": "test@example.com"},
    )
    client.post.return_value = _response(status_code=200, data={})
    client.post.return_value.json.return_value = []

    with patch("pyrit.backend.middleware.auth.httpx.AsyncClient", return_value=_client_context(client)):
        with pytest.raises(AuthenticationError) as error:
            await middleware._authenticate_with_graph_async(token="graph-token", policy=_entra_policy())

    assert error.value.status_code == 503


async def test_authenticate_request_denies_and_does_not_cache_unauthorized_user() -> None:
    middleware = _make_middleware()
    policy = _entra_policy()
    request = MagicMock()
    request.headers = {"Authorization": "Bearer graph-token"}
    user = AuthenticatedUser(oid="user-1", name="Test User", email="test@example.com", groups=["other-group"])

    with patch.object(
        middleware,
        "_authenticate_with_graph_async",
        new_callable=AsyncMock,
        return_value=user,
    ) as authenticate:
        with pytest.raises(AuthenticationError) as first_error:
            await middleware._authenticate_request_async(request, policy=policy)
        with pytest.raises(AuthenticationError):
            await middleware._authenticate_request_async(request, policy=policy)

    assert first_error.value.status_code == 403
    assert first_error.value.detail == "You are not authorized to access this application"
    assert authenticate.await_count == 2


async def test_authenticate_request_caches_successful_authorization() -> None:
    middleware = _make_middleware()
    policy = _entra_policy(admin_group_id="admin-group")
    request = MagicMock()
    request.headers = {"Authorization": "bearer graph-token"}
    user = AuthenticatedUser(
        oid="user-1",
        name="Test User",
        email="test@example.com",
        groups=["allowed-group", "admin-group"],
        is_admin=True,
    )

    with patch.object(
        middleware,
        "_authenticate_with_graph_async",
        new_callable=AsyncMock,
        return_value=user,
    ) as authenticate:
        first_result = await middleware._authenticate_request_async(request, policy=policy)
        second_result = await middleware._authenticate_request_async(request, policy=policy)

    assert first_result == user
    assert second_result == user
    assert second_result.is_admin is True
    authenticate.assert_awaited_once_with(token="graph-token", policy=policy)


def test_auth_cache_expires_and_evicts_oldest_entry() -> None:
    middleware = _make_middleware()
    user = AuthenticatedUser(oid="user-1", name="Test User", email="test@example.com", groups=["allowed-group"])

    with (
        patch.object(EntraAuthMiddleware, "_AUTH_CACHE_MAX_ENTRIES", 2),
        patch("pyrit.backend.middleware.auth.monotonic", return_value=100.0),
    ):
        middleware._cache_user(cache_key="first", user=user)
        middleware._cache_user(cache_key="second", user=user)
        middleware._cache_user(cache_key="third", user=user)
    assert list(middleware._auth_cache) == ["second", "third"]

    with patch("pyrit.backend.middleware.auth.monotonic", return_value=161.0):
        result = middleware._get_cached_user(cache_key="second")

    assert result is None
    assert list(middleware._auth_cache) == ["third"]


@pytest.mark.parametrize(
    "authorization",
    ["", "Bearer", "Bearer ", "Basic token", "Bearer token extra"],
)
async def test_authenticate_request_rejects_malformed_authorization_header(authorization: str) -> None:
    middleware = _make_middleware()
    request = MagicMock()
    request.headers = {"Authorization": authorization}

    with pytest.raises(AuthenticationError) as error:
        await middleware._authenticate_request_async(request, policy=_entra_policy())

    assert error.value.status_code == 401


async def test_dispatch_maps_authentication_error_to_json_response() -> None:
    middleware = _make_middleware()
    request = _request_with_policy(_entra_policy())
    error = AuthenticationError(status_code=401, detail="Invalid or expired token")

    with patch.object(middleware, "_authenticate_request_async", new_callable=AsyncMock, side_effect=error):
        response = await middleware.dispatch(request, AsyncMock())

    assert isinstance(response, JSONResponse)
    assert response.status_code == 401
    assert json.loads(response.body) == {"detail": "Invalid or expired token"}


def test_caller_principal_uses_tenant_and_object_id_only() -> None:
    request = _request_with_policy(_entra_policy())
    request.state.user = AuthenticatedUser(oid="user-oid", name="Same Name", email="same@example.com", groups=[])

    assert caller_principal(request) == "entra:test-tenant:user-oid"


@pytest.mark.parametrize("user", [None, AuthenticatedUser(oid="", name="No ID", email="", groups=[])])
def test_caller_principal_requires_verified_entra_user(user: AuthenticatedUser | None) -> None:
    request = _request_with_policy(_entra_policy())
    request.state.user = user

    assert caller_principal(request) is None


def test_caller_principal_is_shared_in_local_mode() -> None:
    assert caller_principal(_request_with_policy(AuthenticationPolicy(mode="local"))) == "local"


async def test_dispatch_scopes_downstream_work_to_the_authenticated_caller() -> None:
    middleware = _make_middleware()
    request = _request_with_policy(_entra_policy())
    user = AuthenticatedUser(oid="user-oid", name="User", email="user@example.com", groups=["allowed-group"])
    seen: list[str | None] = []

    async def call_next_async(_: Request) -> JSONResponse:
        seen.append(get_caller_principal())
        return JSONResponse({})

    with patch.object(middleware, "_authenticate_request_async", new_callable=AsyncMock, return_value=user):
        await middleware.dispatch(request, call_next_async)

    assert seen == ["entra:test-tenant:user-oid"]
    assert get_caller_principal() is None


async def test_dispatch_scopes_local_mode_to_the_local_caller() -> None:
    middleware = _make_middleware()
    request = _request_with_policy(AuthenticationPolicy(mode="local"))
    seen: list[str | None] = []

    async def call_next_async(_: Request) -> JSONResponse:
        seen.append(get_caller_principal())
        return JSONResponse({})

    await middleware.dispatch(request, call_next_async)

    assert seen == ["local"]
    assert get_caller_principal() is None


@pytest.mark.parametrize(
    ("policy", "expected"),
    [(AuthenticationPolicy(mode="local"), "local"), (_entra_policy(), "entra:test-tenant:user-oid")],
)
def test_middleware_scopes_routes_and_the_tasks_they_start(policy: AuthenticationPolicy, expected: str) -> None:
    app = FastAPI()
    app.state.authentication_policy = policy
    app.add_middleware(EntraAuthMiddleware)

    async def read_principal_async() -> str | None:
        return get_caller_principal()

    @app.get("/api/principal")
    async def principal_async() -> dict[str, str | None]:
        return {"route": get_caller_principal(), "task": await asyncio.create_task(read_principal_async())}

    user = AuthenticatedUser(oid="user-oid", name="User", email="user@example.com", groups=["allowed-group"])
    with patch.object(EntraAuthMiddleware, "_authenticate_request_async", new_callable=AsyncMock, return_value=user):
        response = TestClient(app, base_url="http://localhost").get(
            "/api/principal", headers={"Authorization": "Bearer token"}
        )

    assert response.json() == {"route": expected, "task": expected}


def _local_app(*, cors_origins: frozenset[str] = frozenset()) -> FastAPI:
    app = FastAPI()
    app.state.authentication_policy = AuthenticationPolicy(mode="local")
    app.state.cors_origins = cors_origins
    app.add_middleware(EntraAuthMiddleware)

    @app.get("/api/targets")
    async def targets_async() -> dict[str, str]:
        return {}

    return app


@pytest.mark.parametrize(
    "host", ["localhost", "localhost:8000", "LOCALHOST:8000", "127.0.0.1:8000", "[::1]:8000", "pyrit.example:8443"]
)
def test_local_mode_allows_loopback_and_configured_hosts(host: str) -> None:
    app = _local_app(cors_origins=frozenset({"https://pyrit.example:8443", "http://[bad", "*"}))

    response = TestClient(app).get("/api/targets", headers={"Host": host})

    assert response.status_code == 200


@pytest.mark.parametrize(
    "host",
    [
        "rebind.attacker.test:8000",
        "127.0.0.1.attacker.test",
        "localhost.attacker.test",
        "attacker.test@localhost",
        "localhost:abc",
        "localhost:65536",
        "[::1]:",
        "[bad",
        "",
    ],
)
def test_local_mode_rejects_other_hosts(host: str) -> None:
    response = TestClient(_local_app(cors_origins=frozenset({"*"}))).get("/api/targets", headers={"Host": host})

    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid host header"}


async def test_local_mode_rejects_duplicate_host_headers() -> None:
    request = _request_with_policy(AuthenticationPolicy(mode="local"))
    request.scope["headers"] = [(b"host", b"localhost"), (b"host", b"localhost")]
    call_next_async = AsyncMock()

    response = await _make_middleware().dispatch(request, call_next_async)

    assert response.status_code == 400
    call_next_async.assert_not_called()


def test_entra_mode_does_not_check_host() -> None:
    user = AuthenticatedUser(oid="user-oid", name="User", email="user@example.com", groups=["allowed-group"])
    with patch.object(EntraAuthMiddleware, "_authenticate_request_async", new_callable=AsyncMock, return_value=user):
        response = TestClient(_mcp_app(), base_url="http://pyrit.example").get(
            "/api/targets", headers={"Authorization": "Bearer token"}
        )

    assert response.status_code == 200


MCP_CHALLENGE = (
    'Bearer resource_metadata="http://localhost:8000/.well-known/oauth-protected-resource/api/mcp", '
    'scope="https://graph.microsoft.com/User.Read"'
)


def _mcp_app(*, cors_origins: frozenset[str] = frozenset()) -> FastAPI:
    app = FastAPI()
    app.state.authentication_policy = _entra_policy()
    app.state.cors_origins = cors_origins
    app.add_middleware(EntraAuthMiddleware)

    @app.post(MCPEndpoint.PATH)
    async def mcp_async() -> dict[str, str]:
        return {}

    @app.get("/api/targets")
    async def targets_async() -> dict[str, str]:
        return {}

    return app


@pytest.mark.parametrize(
    ("authorization", "detail", "challenge"),
    [
        (None, "Missing or invalid Authorization header", MCP_CHALLENGE),
        ("Basic dXNlcg==", "Missing or invalid Authorization header", MCP_CHALLENGE),
        ("Bearer expired-token", "Invalid or expired token", MCP_CHALLENGE + ', error="invalid_token"'),
    ],
)
def test_mcp_401_tells_the_client_where_to_sign_in(authorization: str | None, detail: str, challenge: str) -> None:
    headers = {"Authorization": authorization} if authorization else {}
    rejected = AuthenticationError(status_code=401, detail="Invalid or expired token")

    with patch.object(
        EntraAuthMiddleware, "_authenticate_with_graph_async", new_callable=AsyncMock, side_effect=rejected
    ):
        response = TestClient(_mcp_app(), base_url="http://localhost:8000").post(MCPEndpoint.PATH, headers=headers)

    assert response.status_code == 401
    assert response.json() == {"detail": detail}
    assert response.headers["www-authenticate"] == challenge


def test_mcp_challenge_names_a_listed_forwarded_origin() -> None:
    app = _mcp_app(cors_origins=frozenset({"https://fd.example"}))

    response = TestClient(app, base_url="http://aca.example").post(
        MCPEndpoint.PATH, headers={"X-Forwarded-Proto": "https", "X-Forwarded-Host": "fd.example"}
    )

    assert response.headers["www-authenticate"] == (
        'Bearer resource_metadata="https://fd.example/.well-known/oauth-protected-resource/api/mcp", '
        'scope="https://graph.microsoft.com/User.Read"'
    )


def test_other_api_401s_and_mcp_403s_carry_no_sign_in_challenge() -> None:
    client = TestClient(_mcp_app())
    denied = AuthenticationError(status_code=403, detail="You are not authorized to access this application")

    unauthenticated = client.get("/api/targets")
    with patch.object(EntraAuthMiddleware, "_authenticate_request_async", new_callable=AsyncMock, side_effect=denied):
        forbidden = client.post(MCPEndpoint.PATH, headers={"Authorization": "Bearer token"})

    assert unauthenticated.status_code == 401
    assert forbidden.status_code == 403
    assert "www-authenticate" not in unauthenticated.headers
    assert "www-authenticate" not in forbidden.headers


MEDIA_PATH = "C:\\results\\prompt-memory-entries\\images\\a b+c.png"


def _media_app() -> FastAPI:
    app = FastAPI()
    app.state.authentication_policy = _entra_policy()
    app.add_middleware(EntraAuthMiddleware)

    @app.get("/api/media")
    async def media_async(path: str) -> dict[str, str]:
        return {"path": path}

    return app


def _signed_media_params() -> dict[str, str]:
    return dict(parse_qsl(urlsplit(build_signed_media_url(MEDIA_PATH)).query))


def test_media_requires_authentication_without_a_signature() -> None:
    response = TestClient(_media_app()).get("/api/media", params={"path": MEDIA_PATH})

    assert response.status_code == 401


def test_media_accepts_a_signed_url_without_a_token() -> None:
    with patch.object(EntraAuthMiddleware, "_authenticate_request_async", new_callable=AsyncMock) as authenticate:
        response = TestClient(_media_app()).get(build_signed_media_url(MEDIA_PATH))

    assert response.status_code == 200
    assert response.json() == {"path": MEDIA_PATH}
    authenticate.assert_not_awaited()


@pytest.mark.parametrize(
    "change",
    [
        {"path": "C:\\results\\prompt-memory-entries\\images\\other.png"},
        {"signature": "0" * 64},
        {"signature": "\u00e9"},
        {"expires": "9999999999"},
        {"expires": "\u00b2"},
    ],
)
def test_media_rejects_a_signature_for_another_request(change: dict[str, str]) -> None:
    response = TestClient(_media_app()).get("/api/media", params={**_signed_media_params(), **change})

    assert response.status_code == 401


def test_media_rejects_an_expired_signature() -> None:
    params = _signed_media_params()

    with patch("time.time", return_value=int(params["expires"]) + 1):
        response = TestClient(_media_app()).get("/api/media", params=params)

    assert response.status_code == 401
