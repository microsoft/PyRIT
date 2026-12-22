# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Microsoft Graph-backed authentication middleware for FastAPI.

The frontend acquires a delegated Graph access token using PKCE. This middleware
forwards that opaque token only to trusted Microsoft Graph endpoints to retrieve
the current user's identity and group memberships, then applies local group-based
authorization.
"""

import logging
import re
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from time import monotonic
from typing import Any, ClassVar
from urllib.parse import urlsplit

import httpx
from fastapi import HTTPException, status
from starlette._utils import get_route_path
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from pyrit.auth import caller_principal_scope
from pyrit.backend.authentication_policy import GRAPH_SCOPES, AuthenticationPolicy
from pyrit.backend.services.media_url_signing import MEDIA_ENDPOINT_PATH, has_valid_media_signature

logger = logging.getLogger(__name__)

# Local mode serves one loopback user, so every request acts for the same caller.
_LOCAL_CALLER_PRINCIPAL = "local"
_LOOPBACK_AUTHORITY = re.compile(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::(?P<port>\d{1,5}))?")

# MCPEndpoint.PATH, repeated so that importing this middleware doesn't load the MCP SDK.
_MCP_PATH = "/api/mcp"
# RFC 9728: a resource's metadata is at this well-known path followed by the resource's own path.
MCP_RESOURCE_METADATA_PATH = f"/.well-known/oauth-protected-resource{_MCP_PATH}"


class AuthenticationError(Exception):
    """Expected authentication or authorization failure."""

    def __init__(self, *, status_code: int, detail: str) -> None:
        """Initialize an authentication failure with its HTTP representation."""
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass
class AuthenticatedUser:
    """User identity returned by Microsoft Graph."""

    oid: str
    name: str
    email: str
    groups: list[str]
    is_admin: bool = False


def get_authentication_policy(request: Request) -> AuthenticationPolicy:
    """Return the validated process-start authentication policy."""
    state = getattr(request.scope.get("app"), "state", None)
    policy = getattr(state, "authentication_policy", None)
    if not isinstance(policy, AuthenticationPolicy):
        raise RuntimeError("Authentication policy was not initialized during application startup.")
    return policy


def _public_origin(request: Request) -> str:
    """
    Return the origin the caller connected to.

    MCP clients use sign-in metadata only when it names exactly the URL they connected to. Behind
    Azure Container Apps or Front Door, requests arrive over HTTP with an internal host, so the
    forwarded scheme and host are used when they form an origin listed in ``PYRIT_CORS_ORIGINS``.

    Returns:
        str: The scheme and host, such as ``https://pyrit.example.com``.
    """
    base_url = request.base_url
    scheme = request.headers.get("X-Forwarded-Proto", base_url.scheme).split(",")[0].strip()
    host = request.headers.get("X-Forwarded-Host", base_url.netloc).split(",")[0].strip()
    forwarded_origin = f"{scheme}://{host}"
    if forwarded_origin in getattr(request.app.state, "cors_origins", ()):
        return forwarded_origin
    return f"{base_url.scheme}://{base_url.netloc}"


def _is_local_mode_host_allowed(request: Request) -> bool:
    """
    Return whether a local-mode request names this server by a loopback or configured host.

    Local mode has no authentication, so a web page whose own host name resolves to the loopback
    address (DNS rebinding) must not be able to call it. Browsers send that page's name as ``Host``.

    Returns:
        bool: Whether the ``Host`` header is a loopback name or the host of an origin in ``PYRIT_CORS_ORIGINS``.
    """
    hosts = request.headers.getlist("host")
    if len(hosts) != 1:
        return False
    host = hosts[0].casefold()
    loopback = _LOOPBACK_AUTHORITY.fullmatch(host)
    if loopback and (loopback["port"] is None or int(loopback["port"]) <= 65535):
        return True
    return host in _configured_hosts(getattr(request.app.state, "cors_origins", ()))


def _configured_hosts(origins: Iterable[str]) -> set[str]:
    hosts = set()
    for origin in origins:
        try:
            netloc = urlsplit(origin).netloc.casefold()
        except ValueError:
            continue
        if netloc:
            hosts.add(netloc)
    return hosts


def get_mcp_resource_url(request: Request) -> str:
    """
    Return the MCP endpoint's URL as the caller reached it.

    Args:
        request (Request): A request to the MCP endpoint or to its sign-in metadata.

    Returns:
        str: The MCP endpoint's URL.
    """
    return _public_origin(request) + _MCP_PATH


def _mcp_challenge(request: Request) -> str:
    """
    Return the ``WWW-Authenticate`` value that tells an MCP client where to sign in.

    Returns:
        str: A Bearer challenge naming the MCP endpoint's metadata and the scopes to request.
    """
    metadata_url = _public_origin(request) + MCP_RESOURCE_METADATA_PATH
    challenge = f'Bearer resource_metadata="{metadata_url}", scope="{" ".join(GRAPH_SCOPES)}"'
    auth_parts = request.headers.get("Authorization", "").split()
    if len(auth_parts) == 2 and auth_parts[0].casefold() == "bearer":
        challenge += ', error="invalid_token"'
    return challenge


def has_admin_access(request: Request) -> bool:
    """
    Return whether the caller is an administrator.

    Local mode grants anonymous administrator access only when the immutable
    process-start policy explicitly enables it.

    Returns:
        bool: Whether the caller has administrator access.
    """
    user = getattr(request.state, "user", None)
    if isinstance(user, AuthenticatedUser):
        return user.is_admin
    if user is None:
        policy = get_authentication_policy(request)
        return policy.mode == "local" and policy.allow_unauthenticated_admin
    return False


def require_admin(request: Request) -> None:
    """Require an administrator when authentication is enabled."""
    if not has_admin_access(request):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator access is required",
        )


def current_user_name(request: Request) -> str | None:
    """
    Return a display name for the signed-in user, or None when nobody is identified.

    Authentication is optional in PyRIT, so most deployments have no identity to
    report and callers must treat the result as unknown rather than anonymous.

    Args:
        request (Request): The request whose authenticated user to read.

    Returns:
        str | None: The user's display name, their email when no name is set, or None.
    """
    user = getattr(request.state, "user", None)
    if not isinstance(user, AuthenticatedUser):
        return None
    return user.name or user.email or None


def caller_principal(request: Request) -> str | None:
    """
    Return the stable key of the caller, which owns the private registry entries they create.

    The key comes only from the server-validated identity: the configured tenant and the
    user's Microsoft Entra object ID. Local mode has one caller. Display names, email
    addresses, and request fields are never used.

    Args:
        request (Request): The request whose caller to identify.

    Returns:
        str | None: The caller principal, or None when the request has no verified caller.
    """
    policy = get_authentication_policy(request)
    if policy.mode == "local":
        return _LOCAL_CALLER_PRINCIPAL
    user = getattr(request.state, "user", None)
    if not isinstance(user, AuthenticatedUser) or not user.oid:
        return None
    return f"entra:{policy.tenant_id}:{user.oid}"


def current_user_alias(request: Request) -> str | None:
    """
    Return the signed-in user's alias, the lowercased part of their email before the ``@``.

    Routes use it as the operator, ignoring any operator the request body names.

    Args:
        request (Request): The request whose authenticated user to read.

    Returns:
        str | None: The alias, or None when nobody is signed in.
    """
    user: object = getattr(request.state, "user", None)
    if not isinstance(user, AuthenticatedUser):
        return None
    return user.email.split("@", 1)[0].lower()


class EntraAuthMiddleware(BaseHTTPMiddleware):
    """Authenticate API requests through Microsoft Graph."""

    # Paths that bypass authentication
    _PUBLIC_PATHS: ClassVar[set[str]] = {
        "/api/health",
        "/api/auth/config",
    }

    _GRAPH_ME_URL: ClassVar[str] = "https://graph.microsoft.com/v1.0/me?$select=id,displayName,mail,userPrincipalName"
    _GRAPH_CHECK_MEMBER_GROUPS_URL: ClassVar[str] = "https://graph.microsoft.com/v1.0/me/checkMemberGroups"
    _GRAPH_TIMEOUT_SECONDS: ClassVar[float] = 10.0
    _GRAPH_MAX_GROUP_IDS_PER_REQUEST: ClassVar[int] = 20
    _AUTH_CACHE_TTL_SECONDS: ClassVar[float] = 60.0
    _AUTH_CACHE_MAX_ENTRIES: ClassVar[int] = 256

    def __init__(self, app: ASGIApp) -> None:
        """Initialize the middleware cache; policy is supplied by application startup."""
        super().__init__(app)
        self._auth_cache: OrderedDict[str, tuple[float, AuthenticatedUser]] = OrderedDict()

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        """
        Validate the Bearer token and attach user info to request.state.

        Args:
            request: The incoming HTTP request.
            call_next: The next middleware / route handler.

        Returns:
            Response with 401 if auth fails, otherwise the normal response.
        """
        # Skip auth for public paths and static files
        path = get_route_path(request.scope)
        policy = get_authentication_policy(request)
        if policy.mode == "local" and not _is_local_mode_host_allowed(request):
            return JSONResponse(status_code=400, content={"detail": "Invalid host header"})
        if policy.mode == "local" or path in self._PUBLIC_PATHS or not path.startswith("/api"):
            with caller_principal_scope(_LOCAL_CALLER_PRINCIPAL if policy.mode == "local" else None):
                return await call_next(request)
        # Browsers load media without the bearer token, so a signed media URL authenticates itself.
        if path == MEDIA_ENDPOINT_PATH and has_valid_media_signature(request.query_params):
            with caller_principal_scope(None):
                return await call_next(request)

        try:
            user = await self._authenticate_request_async(request, policy=policy)
        except AuthenticationError as error:
            headers = None
            if error.status_code == 401 and path == _MCP_PATH:
                headers = {"WWW-Authenticate": _mcp_challenge(request)}
            return JSONResponse(status_code=error.status_code, content={"detail": error.detail}, headers=headers)

        request.state.user = user
        # Work admitted by this request, including background tasks it starts, acts for this caller.
        with caller_principal_scope(caller_principal(request)):
            return await call_next(request)

    async def _authenticate_request_async(self, request: Request, *, policy: AuthenticationPolicy) -> AuthenticatedUser:
        """
        Extract, validate, and authorize the Bearer token from the request.

        Returns:
            AuthenticatedUser: The authenticated and authorized user.

        Raises:
            AuthenticationError: If authentication or authorization fails.
        """
        auth_header = request.headers.get("Authorization", "")
        auth_parts = auth_header.split()
        if len(auth_parts) != 2 or auth_parts[0].casefold() != "bearer" or not auth_parts[1]:
            raise AuthenticationError(
                status_code=401,
                detail="Missing or invalid Authorization header",
            )

        token = auth_parts[1]
        cache_key = sha256(token.encode("utf-8")).hexdigest()
        cached_user = self._get_cached_user(cache_key=cache_key)
        if cached_user is not None:
            return cached_user

        user = await self._authenticate_with_graph_async(token=token, policy=policy)

        # Authorize the user based on group membership
        if not self._is_authorized(user, policy=policy):
            logger.warning(
                "User %s (%s) denied — groups=%s, allowed_groups=%s",
                user.email,
                user.oid,
                user.groups,
                policy.allowed_group_ids,
            )
            raise AuthenticationError(
                status_code=403,
                detail="You are not authorized to access this application",
            )

        self._cache_user(cache_key=cache_key, user=user)
        return user

    def _get_cached_user(self, *, cache_key: str) -> AuthenticatedUser | None:
        cached = self._auth_cache.get(cache_key)
        if cached is None:
            return None

        expires_at, user = cached
        if expires_at <= monotonic():
            del self._auth_cache[cache_key]
            return None

        self._auth_cache.move_to_end(cache_key)
        return AuthenticatedUser(
            oid=user.oid,
            name=user.name,
            email=user.email,
            groups=list(user.groups),
            is_admin=user.is_admin,
        )

    def _cache_user(self, *, cache_key: str, user: AuthenticatedUser) -> None:
        cached_user = AuthenticatedUser(
            oid=user.oid,
            name=user.name,
            email=user.email,
            groups=list(user.groups),
            is_admin=user.is_admin,
        )
        self._auth_cache[cache_key] = (monotonic() + self._AUTH_CACHE_TTL_SECONDS, cached_user)
        self._auth_cache.move_to_end(cache_key)
        while len(self._auth_cache) > self._AUTH_CACHE_MAX_ENTRIES:
            self._auth_cache.popitem(last=False)

    async def _authenticate_with_graph_async(self, *, token: str, policy: AuthenticationPolicy) -> AuthenticatedUser:
        """
        Authenticate a delegated access token and retrieve the current user.

        Args:
            token (str): The opaque Microsoft Graph access token.
            policy: Validated process-start authentication policy.

        Returns:
            AuthenticatedUser: The user returned by Graph.

        Raises:
            AuthenticationError: If Graph rejects the token or cannot authenticate the user.
        """
        try:
            async with httpx.AsyncClient() as client:
                profile_response = await client.get(
                    self._GRAPH_ME_URL,
                    headers={"Authorization": f"Bearer {token}"},
                    timeout=self._GRAPH_TIMEOUT_SECONDS,
                )
                if profile_response.status_code != 200:
                    raise self._graph_error(
                        status_code=profile_response.status_code,
                        operation="user profile lookup",
                    )

                profile = profile_response.json()
                if not isinstance(profile, dict):
                    raise ValueError("Microsoft Graph returned invalid user profile data")
                user = self._user_from_graph_profile(profile)
                if user is None:
                    logger.warning("Microsoft Graph returned an invalid user profile")
                    raise self._graph_unavailable_error()

                groups = await self._check_group_memberships_async(client=client, token=token, policy=policy)
                user.groups = groups
                user.is_admin = policy.admin_group_id in groups

                return user
        except (httpx.RequestError, ValueError) as error:
            logger.warning("Microsoft Graph authentication failed: %s", type(error).__name__)
            raise self._graph_unavailable_error() from error

    def _is_authorized(self, user: AuthenticatedUser, *, policy: AuthenticationPolicy) -> bool:
        """
        Check if the user is authorized via group membership.

        Returns:
            True if the user's groups intersect with the allowed group IDs, False otherwise.
        """
        authorized_group_ids = set(policy.allowed_group_ids) | {policy.admin_group_id}
        authorized_group_ids.discard("")
        return bool(authorized_group_ids & set(user.groups))

    async def _check_group_memberships_async(
        self, *, client: httpx.AsyncClient, token: str, policy: AuthenticationPolicy
    ) -> list[str]:
        """
        Check which allowed groups contain the current user through Graph.

        Args:
            client (httpx.AsyncClient): The asynchronous Graph HTTP client.
            token (str): The opaque Graph access token.
            policy: Validated process-start authentication policy.

        Returns:
            list[str]: The allowed group IDs containing the current user.

        Raises:
            AuthenticationError: If Graph rejects or cannot complete the lookup.
        """
        matched_group_ids: list[str] = []
        allowed_group_ids = set(policy.allowed_group_ids) | {policy.admin_group_id}
        allowed_group_ids.discard("")
        sorted_group_ids = sorted(allowed_group_ids)
        for offset in range(0, len(sorted_group_ids), self._GRAPH_MAX_GROUP_IDS_PER_REQUEST):
            group_ids = sorted_group_ids[offset : offset + self._GRAPH_MAX_GROUP_IDS_PER_REQUEST]
            response = await client.post(
                self._GRAPH_CHECK_MEMBER_GROUPS_URL,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                json={"groupIds": group_ids},
                timeout=self._GRAPH_TIMEOUT_SECONDS,
            )
            if response.status_code != 200:
                raise self._graph_error(
                    status_code=response.status_code,
                    operation="group membership check",
                )

            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("Microsoft Graph returned invalid group membership data")
            values = data.get("value")
            if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
                raise ValueError("Microsoft Graph returned invalid group membership data")
            matched_group_ids.extend(values)

        logger.debug("Group membership check matched %d allowed groups", len(matched_group_ids))
        return matched_group_ids

    def _user_from_graph_profile(self, profile: dict[str, Any]) -> AuthenticatedUser | None:
        """
        Convert a Microsoft Graph profile into an authenticated user.

        Args:
            profile (dict[str, Any]): The response from the Graph ``/me`` endpoint.

        Returns:
            AuthenticatedUser | None: The authenticated user, or None for invalid data.
        """
        oid = profile.get("id")
        if not isinstance(oid, str) or not oid:
            return None

        display_name = profile.get("displayName")
        mail = profile.get("mail")
        principal_name = profile.get("userPrincipalName")
        return AuthenticatedUser(
            oid=oid,
            name=display_name if isinstance(display_name, str) else "",
            email=mail if isinstance(mail, str) and mail else principal_name if isinstance(principal_name, str) else "",
            groups=[],
        )

    def _graph_error(self, *, status_code: int, operation: str) -> AuthenticationError:
        """
        Map a Microsoft Graph failure to an authentication error.

        Returns:
            AuthenticationError: The mapped authentication or service availability error.
        """
        logger.warning("Microsoft Graph %s returned status %d", operation, status_code)
        if status_code == 401:
            return AuthenticationError(status_code=401, detail="Invalid or expired token")
        if status_code == 403:
            return AuthenticationError(
                status_code=403,
                detail="Required Microsoft Graph permission has not been granted",
            )
        return self._graph_unavailable_error()

    def _graph_unavailable_error(self) -> AuthenticationError:
        """
        Build an error for an unavailable or malformed Graph service.

        Returns:
            AuthenticationError: A service unavailable error.
        """
        return AuthenticationError(
            status_code=503,
            detail="Microsoft Graph is temporarily unavailable",
        )
