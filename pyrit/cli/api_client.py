# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Async REST client for the PyRIT backend API.

Returns typed ``pyrit.models`` objects (canonical wire-data types defined in
``pyrit.models.catalog`` plus ``ScenarioResult``). Heavy imports — ``httpx``
and ``pyrit.models`` — are deferred to method bodies so that importing this
module does not trigger the CLI parse-time import-guard ban on either.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Self
from urllib.parse import urlparse

if TYPE_CHECKING:
    from pyrit.cli._auth import AuthMode, TokenProvider
    from pyrit.models import (
        Operation,
        ScenarioResult,
        ScenarioRunListItem,
    )
    from pyrit.models.catalog import (
        RegisteredInitializer,
        RegisteredScenario,
        RunScenarioRequest,
        ScenarioRunSummary,
        TargetInstance,
    )

_logger = logging.getLogger(__name__)


class ServerNotAvailableError(Exception):
    """Raised when the CLI cannot reach the PyRIT backend server."""


class CompatibilityError(Exception):
    """Raised when client and backend cannot safely operate in strict lockstep."""

    def __init__(self, message: str, *, expected: object = None, actual: object = None) -> None:
        """Initialize an actionable compatibility failure with the reported identities."""
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"{message} Expected: {expected!r}; actual: {actual!r}. "
            "Install client and backend from the same PyRIT build, then reconnect. "
            "No request was automatically replayed; check scenario history before retrying a run."
        )


class PyRITApiClient:
    """
    Lightweight async REST client for the PyRIT backend.

    No heavy pyrit imports.

    Use as an async context manager::

        async with PyRITApiClient(base_url="http://localhost:8000") as client:
            scenarios = await client.list_scenarios_async()
    """

    def __init__(
        self,
        *,
        base_url: str,
        request_timeout: float | None = None,
        auth_mode: AuthMode = "none",
        interactive: bool | None = None,
    ) -> None:
        """
        Initialize the API client.

        Args:
            base_url (str): Base URL of the PyRIT backend (e.g., ``"http://localhost:8000"``).
            request_timeout (float | None): Read timeout in seconds applied to every
                non-polling request (catalog, results, cancel, start, etc.). Polling
                the live scenario-run endpoint and checking a target's health always
                use ``read=None`` regardless of this value, because the server may
                legitimately take many seconds to respond while a scenario is
                executing or a test request waits out the target's request pacing.
                Defaults to ``60.0``.
            auth_mode: Authentication behavior for protected remote backends.
            interactive: Optional terminal-interactivity override.
        """
        self._base_url = base_url.rstrip("/")
        self._request_timeout = request_timeout if request_timeout is not None else 60.0
        self._auth_mode = auth_mode
        self._interactive = interactive
        self._client: Any = None  # httpx.AsyncClient (typed Any to avoid top-level import)
        self._token_provider: TokenProvider | None = None
        self._compatibility_id: str | None = None
        self._compatibility_error: CompatibilityError | None = None

    async def __aenter__(self) -> Self:
        """
        Open the underlying ``httpx.AsyncClient``.

        Returns:
            PyRITApiClient: ``self``, with the HTTP client opened.

        Raises:
            CliAuthenticationError: If authentication discovery or login fails.
            CompatibilityError: If the installed stamp or backend identity is invalid or mismatched.
            httpx.HTTPError: If authentication discovery or the version request fails.
        """
        import httpx

        from pyrit._compatibility import get_compatibility_id

        try:
            if self._compatibility_error is not None:
                raise self._compatibility_error
            try:
                self._compatibility_id = await asyncio.to_thread(get_compatibility_id)
            except ValueError as exc:
                self._compatibility_error = CompatibilityError(f"Invalid installed PyRIT compatibility stamp: {exc}")
                raise self._compatibility_error from exc
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=self._request_timeout,
                event_hooks={
                    "request": [self._prepare_request_async],
                    "response": [self._check_compatibility_response_async],
                },
            )
            if self._auth_mode != "none":
                await self._configure_authentication_async()
            await self._verify_compatibility_async()
        except BaseException:
            await self.close_async()
            raise
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Close the underlying HTTP client."""
        await self.close_async()

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    async def health_check_async(self) -> bool:
        """
        Probe the server health endpoint.

        Returns:
            bool: ``True`` if the server returned a healthy response.

        Raises:
            CompatibilityError: If the client is blocked by a compatibility failure.
        """
        import httpx

        try:
            client = self._get_client()
            resp = await client.get("/api/health")
            if resp.status_code != 200:
                return False
            payload = resp.json()
            return bool(payload.get("status") == "healthy" and payload.get("service") == "pyrit-backend")
        except CompatibilityError:
            raise
        except httpx.ConnectError:
            return False
        except Exception:
            _logger.debug("Health check failed", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # Scenarios
    # ------------------------------------------------------------------

    async def list_scenarios_async(self, *, limit: int | None = None) -> list[RegisteredScenario]:
        """
        List all available scenarios.

        Args:
            limit (int | None): Maximum number of scenarios to return. None returns all scenarios.

        Returns:
            list[RegisteredScenario]: Scenarios in catalog order.
        """
        from pyrit.models.catalog import RegisteredScenario

        items = await self._get_catalog_items_async(path="/api/scenarios/catalog", limit=limit)
        return [RegisteredScenario.model_validate(item) for item in items]

    async def get_scenario_async(self, *, scenario_name: str) -> RegisteredScenario | None:
        """
        Get metadata for a single scenario.

        Returns:
            RegisteredScenario | None: The scenario, or ``None`` if 404.

        Raises:
            httpx.HTTPStatusError: For non-404 HTTP error responses.
        """
        import httpx

        from pyrit.models.catalog import RegisteredScenario

        try:
            payload = await self._get_json_async(path=f"/api/scenarios/catalog/{scenario_name}")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return None
            raise
        return RegisteredScenario.model_validate(payload)

    # ------------------------------------------------------------------
    # Initializers
    # ------------------------------------------------------------------

    async def list_initializers_async(self, *, limit: int | None = None) -> list[RegisteredInitializer]:
        """
        List all available initializers.

        Args:
            limit (int | None): Maximum number of initializers to return. None returns all initializers.

        Returns:
            list[RegisteredInitializer]: Initializers in catalog order.
        """
        from pyrit.models.catalog import RegisteredInitializer

        items = await self._get_catalog_items_async(path="/api/initializers", limit=limit)
        return [RegisteredInitializer.model_validate(item) for item in items]

    async def register_initializer_async(self, *, name: str, script_content: str) -> RegisteredInitializer:
        """
        Register a custom initializer by uploading Python source code.

        Args:
            name: Registry name for the initializer.
            script_content: Python source code containing a ``PyRITInitializer`` subclass.

        Returns:
            RegisteredInitializer: The newly registered initializer.

        Raises:
            ServerNotAvailableError: If custom initializers are disabled (403).
        """
        from pyrit.models.catalog import RegisteredInitializer

        client = self._get_client()
        resp = await client.post(
            "/api/initializers",
            json={"name": name, "script_content": script_content},
        )
        if resp.status_code == 403:
            detail = self._response_detail(resp) or "Custom initializer operations are disabled on the server."
            raise ServerNotAvailableError(detail)
        self._raise_for_status(resp)
        return RegisteredInitializer.model_validate(resp.json())

    # ------------------------------------------------------------------
    # Targets
    # ------------------------------------------------------------------

    async def list_targets_async(self, *, limit: int | None = None) -> list[TargetInstance]:
        """
        List all available targets.

        Args:
            limit (int | None): Maximum number of targets to return. None returns all targets.

        Returns:
            list[TargetInstance]: Registered targets in catalog order.
        """
        from pyrit.models.catalog import TargetInstance

        items = await self._get_catalog_items_async(path="/api/targets", limit=limit)
        return [TargetInstance.model_validate(item) for item in items]

    async def get_target_async(self, *, target_registry_name: str) -> TargetInstance | None:
        """
        Get one registered target.

        Returns:
            TargetInstance | None: The target as seen by this caller, or ``None`` if it is not registered.

        Raises:
            httpx.HTTPStatusError: For non-404 HTTP error responses.
        """
        from pyrit.models.catalog import TargetInstance

        resp = await self._send_async(method="GET", path=self._target_path(target_registry_name))
        if resp.status_code == 404:
            return None
        self._raise_for_status(resp)
        return TargetInstance.model_validate(resp.json())

    async def check_target_health_async(self, *, target_registry_name: str) -> TargetInstance | None:
        """
        Check now whether a registered target can be used.

        When the check sends a test request, the server first waits out the target's request pacing, a minute for a
        target paced to one request a minute, and gives up on the answer after its own deadline. So, like polling a
        scenario run, this uses ``read=None`` rather than the configured read timeout.

        Returns:
            TargetInstance | None: The target with the check's result in ``health``, or ``None`` if it is not
                registered.

        Raises:
            httpx.HTTPStatusError: For non-404 HTTP error responses.
        """
        from pyrit.models.catalog import TargetInstance

        resp = await self._send_async(
            method="POST",
            path=f"{self._target_path(target_registry_name)}/check-health",
            timeout=self._without_read_timeout(),
        )
        if resp.status_code == 404:
            return None
        self._raise_for_status(resp)
        return TargetInstance.model_validate(resp.json())

    async def set_target_credential_async(
        self,
        *,
        target_registry_name: str,
        credential: str,
        header: str | None = None,
        expected_private: bool | None = None,
    ) -> TargetInstance:
        """
        Replace the API key, or one request header, of a target that allows credential updates.

        Args:
            target_registry_name: The registry name of the target.
            credential: The new API key, access token, or header value. It is sent only in the request body.
            header: The request header to set, or None to set the API key. Defaults to None.
            expected_private: Whether the target is expected to be private; the server refuses the update
                with 409 when it isn't. None skips the check. Defaults to None.

        Returns:
            TargetInstance: The updated target.
        """
        from pyrit.models.catalog import TargetInstance

        self._require_secure_credential_transport()
        body: dict[str, Any] = {"headers": {header: credential}} if header else {"api_key": credential}
        if expected_private is not None:
            body["private"] = expected_private
        resp = await self._send_async(
            method="PUT",
            path=f"{self._target_path(target_registry_name)}/credentials",
            json=body,
        )
        self._raise_for_status(resp)
        return TargetInstance.model_validate(resp.json())

    # ------------------------------------------------------------------
    # Datasets
    # ------------------------------------------------------------------

    async def list_operations_async(self) -> list[Operation]:
        """
        Read the saved Operation directory without registering or resolving names.

        Returns:
            Saved Operations in directory order.
        """
        from pyrit.models import Operation

        payload = await self._get_json_async(path="/api/operations")
        # The list endpoint returns OperationListItem records, which add ``finding_counts`` to Operation.
        return [
            Operation.model_validate({key: value for key, value in item.items() if key != "finding_counts"})
            for item in payload["items"]
        ]

    async def list_datasets_async(self) -> dict[str, Any]:
        """
        List all available datasets.

        Returns:
            dict: ``DatasetListResponse`` payload.
        """
        return await self._get_json_async(path="/api/datasets")

    # ------------------------------------------------------------------
    # Converters
    # ------------------------------------------------------------------

    async def list_converters_async(self) -> dict[str, Any]:
        """
        List all registered converter instances.

        Returns:
            dict: ``ConverterInstanceListResponse`` payload.
        """
        return await self._get_json_async(path="/api/converters")

    # ------------------------------------------------------------------
    # Scenario runs
    # ------------------------------------------------------------------

    async def start_scenario_run_async(self, *, request: RunScenarioRequest) -> ScenarioRunSummary:
        """
        Start a new scenario run.

        Args:
            request: Typed run request describing the scenario, initializers, and overrides.

        Returns:
            ScenarioRunSummary: The newly-created scenario run.
        """
        from pyrit.models.catalog import ScenarioRunSummary

        client = self._get_client()
        payload = request.model_dump(mode="json", exclude_none=True)
        if isinstance(request.seed_groups, list):
            # Sent whole: a seed group stored without a dataset name needs its explicit null dataset_name.
            payload["seed_groups"] = [entry.model_dump(mode="json") for entry in request.seed_groups]
        if request.scenario_error_policy is not None:
            # Sent whole: a null setting turns its limit off, and leaving it out would restore the default.
            payload["scenario_error_policy"] = request.scenario_error_policy.model_dump(mode="json")
        resp = await client.post("/api/scenarios/runs", json=payload)
        self._raise_for_status(resp)
        return ScenarioRunSummary.model_validate(resp.json())

    async def get_scenario_run_async(self, *, scenario_result_id: str) -> ScenarioRunSummary:
        """
        Get the current status of a scenario run.

        This is the endpoint the CLI polls while waiting for a run to finish.
        It uses ``read=None`` (wait indefinitely for a response) so a server
        busy executing a long-running scenario doesn't trip the client's
        default read timeout. Other endpoints, except checking a target's
        health, keep the configured timeout.

        Returns:
            ScenarioRunSummary: The current state of the scenario run.

        Raises:
            ServerNotAvailableError: If the server cannot be reached.
        """
        from pyrit.models.catalog import ScenarioRunSummary

        resp = await self._send_async(
            method="GET", path=f"/api/scenarios/runs/{scenario_result_id}", timeout=self._without_read_timeout()
        )
        self._raise_for_status(resp)
        return ScenarioRunSummary.model_validate(resp.json())

    async def get_scenario_run_results_async(self, *, scenario_result_id: str) -> ScenarioResult:
        """
        Get detailed results for a completed scenario run.

        Returns:
            ScenarioResult: The full scenario result deserialized from the server payload.
        """
        from pyrit.models import ScenarioResult

        payload = await self._get_json_async(path=f"/api/scenarios/runs/{scenario_result_id}/results")
        return ScenarioResult.model_validate(payload)

    async def cancel_scenario_run_async(self, *, scenario_result_id: str) -> ScenarioRunSummary:
        """
        Cancel a running scenario.

        Returns:
            ScenarioRunSummary: Updated summary reflecting the cancellation request.
        """
        from pyrit.models.catalog import ScenarioRunSummary

        client = self._get_client()
        resp = await client.post(f"/api/scenarios/runs/{scenario_result_id}/cancel")
        self._raise_for_status(resp)
        return ScenarioRunSummary.model_validate(resp.json())

    async def list_scenario_runs_async(self, *, limit: int = 100) -> list[ScenarioRunListItem]:
        """
        List tracked scenario runs.

        Returns:
            list[ScenarioRunListItem]: All tracked scenario runs.

        Raises:
            ValueError: If the requested limit is invalid or a paginated response has no cursor.
        """
        from pyrit.models import ScenarioRunListItem

        if limit < 1:
            raise ValueError("Scenario history limit must be positive.")

        runs: list[ScenarioRunListItem] = []
        cursor: str | None = None
        while len(runs) < limit:
            params: dict[str, int | str] = {"limit": min(100, limit - len(runs))}
            if cursor is not None:
                params["cursor"] = cursor
            payload = await self._get_json_async(path="/api/scenarios/runs", params=params)
            runs.extend(ScenarioRunListItem.model_validate(item) for item in payload.get("items", []))
            pagination = payload.get("pagination", {})
            if not pagination.get("has_more"):
                break
            next_cursor = pagination.get("next_cursor")
            if not isinstance(next_cursor, str) or not next_cursor:
                raise ValueError("Scenario history response is missing its next-page cursor.")
            cursor = next_cursor
        return runs[:limit]

    # ------------------------------------------------------------------
    # Attacks / conversations
    # ------------------------------------------------------------------

    async def get_attack_async(self, *, attack_result_id: str) -> dict[str, Any] | None:
        """
        Get one attack result's summary, including its metadata and step links.

        Returns the raw ``AttackSummary`` payload so the thin client stays decoupled from
        ``pyrit.backend.models``; ``pyrit.cli._sources`` hydrates the domain fields it needs.

        Args:
            attack_result_id (str): The attack result to read.

        Returns:
            dict[str, Any] | None: The ``AttackSummary`` payload, or ``None`` if the attack isn't stored.

        Raises:
            httpx.HTTPStatusError: For non-404 HTTP error responses.
        """
        resp = await self._send_async(method="GET", path=f"/api/attacks/{attack_result_id}")
        if resp.status_code == 404:
            return None
        self._raise_for_status(resp)
        return resp.json()

    async def get_conversation_messages_async(
        self,
        *,
        attack_result_id: str,
        conversation_id: str,
    ) -> dict[str, Any]:
        """
        Get all messages for one conversation belonging to an attack result.

        Returns the raw ``ConversationMessagesResponse`` payload (rather than a
        typed backend view model) so the thin client stays decoupled from
        ``pyrit.backend.models``; ``pyrit.cli._results`` maps it into its own
        view payload.

        Args:
            attack_result_id (str): The attack result whose conversation to read.
            conversation_id (str): The conversation whose messages to return.

        Returns:
            dict[str, Any]: The ``ConversationMessagesResponse`` payload
                (``conversation_id`` plus an ordered ``messages`` list).
        """
        return await self._get_json_async(
            path=f"/api/attacks/{attack_result_id}/messages",
            params={"conversation_id": conversation_id},
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def close_async(self) -> None:
        """Close the underlying HTTP client."""
        client = self._client
        token_provider = self._token_provider
        self._client = None
        self._token_provider = None

        try:
            if client is not None:
                await client.aclose()
        finally:
            if token_provider is not None:
                await token_provider.close_async()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _verify_compatibility_async(self) -> None:
        """Require a valid backend identity matching the installed packaged stamp."""
        from pyrit._compatibility import is_valid_compatibility_id

        response = await self._get_client().get("/api/version")
        self._raise_for_status(response)
        try:
            payload = response.json()
        except ValueError as exc:
            self._compatibility_error = CompatibilityError("Invalid JSON from /api/version.")
            raise self._compatibility_error from exc
        actual = payload.get("compatibility_id") if isinstance(payload, dict) else None
        if not is_valid_compatibility_id(actual) or actual != self._compatibility_id:
            self._compatibility_error = CompatibilityError(
                "PyRIT client/backend compatibility check failed.", expected=self._compatibility_id, actual=actual
            )
            raise self._compatibility_error

    async def _prepare_request_async(self, request: Any) -> None:
        """Block a failed client and stamp every outgoing request before authentication."""
        from pyrit._compatibility import COMPATIBILITY_HEADER

        if self._compatibility_error is not None:
            raise self._compatibility_error
        request.headers[COMPATIBILITY_HEADER] = self._compatibility_id
        await self._add_authorization_header_async(request)
        if self._compatibility_error is not None:
            raise self._compatibility_error

    async def _check_compatibility_response_async(self, response: Any) -> None:
        """Latch stable compatibility problem responses, including failures during polling."""
        from pyrit._compatibility import INVALID_COMPATIBILITY_TYPE, MISMATCH_COMPATIBILITY_TYPE

        problem_types = {400: INVALID_COMPATIBILITY_TYPE, 409: MISMATCH_COMPATIBILITY_TYPE}
        if response.status_code not in problem_types:
            return
        await response.aread()
        try:
            payload = response.json()
        except ValueError:
            return
        if not isinstance(payload, dict) or payload.get("type") != problem_types[response.status_code]:
            return
        self._compatibility_error = CompatibilityError(
            "The backend rejected this client's PyRIT compatibility identity; further requests are blocked.",
            expected=payload.get("expected"),
            actual=payload.get("actual"),
        )
        raise self._compatibility_error

    async def _configure_authentication_async(self) -> None:
        """
        Discover backend authentication requirements and select a credential.

        Raises:
            CliAuthenticationError: If the server contract or selected credential is invalid.
            httpx.HTTPError: If the discovery request fails.
        """
        from pyrit.cli._auth import BackendAuthConfig, CliAuthenticationError, create_token_provider_async

        client = self._get_client()
        response = await client.get("/api/auth/config")
        if response.status_code == 404:
            return
        self._raise_for_status(response)
        try:
            payload = response.json()
        except ValueError as exc:
            raise CliAuthenticationError("The server returned invalid JSON from /api/auth/config.") from exc

        auth_config = BackendAuthConfig.from_payload(payload)
        if auth_config.enabled and not self._uses_secure_auth_transport():
            raise CliAuthenticationError(
                "Refusing to send an Entra access token over a non-HTTPS connection. Use HTTPS for remote backends."
            )
        self._token_provider = await create_token_provider_async(
            auth_config=auth_config,
            auth_mode=self._auth_mode,
            interactive=self._interactive,
        )

    def _uses_secure_auth_transport(self) -> bool:
        """Return whether the server URL protects bearer tokens in transit."""
        parsed = urlparse(self._base_url)
        if parsed.scheme == "https":
            return True
        return parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}

    def _require_secure_credential_transport(self) -> None:
        """
        Refuse to send a target credential where it is not protected in transit.

        Raises:
            CliAuthenticationError: If the backend is neither HTTPS nor on this machine.
        """
        from pyrit.cli._auth import CliAuthenticationError

        if not self._uses_secure_auth_transport():
            raise CliAuthenticationError(
                "Refusing to send a target credential over a non-HTTPS connection. Use HTTPS for remote backends."
            )

    @staticmethod
    def _target_path(target_registry_name: str) -> str:
        """
        Build the URL path of one target.

        Returns:
            str: The target path with its name URL-encoded.
        """
        from urllib.parse import quote

        return f"/api/targets/{quote(target_registry_name, safe='')}"

    @staticmethod
    def _without_read_timeout() -> Any:
        """
        Build the timeout for a request whose answer can legitimately take minutes, which waits for it.

        Returns:
            Any: An ``httpx.Timeout`` without a read timeout.
        """
        import httpx

        return httpx.Timeout(connect=10.0, read=None, write=30.0, pool=10.0)

    async def _send_async(
        self, *, method: str, path: str, json: dict[str, Any] | None = None, timeout: Any = None
    ) -> Any:
        """
        Send a request, mapping connection failures to ``ServerNotAvailableError``.

        Args:
            method (str): The HTTP method.
            path (str): The request path.
            json (dict[str, Any] | None): The JSON body, if any.
            timeout (Any): An ``httpx.Timeout`` for this request, such as ``_without_read_timeout()``, or None for
                the client's configured timeout.

        Returns:
            Any: The ``httpx.Response``.

        Raises:
            ServerNotAvailableError: On connection failure.
        """
        import httpx

        try:
            return await self._get_client().request(
                method, path, json=json, timeout=httpx.USE_CLIENT_DEFAULT if timeout is None else timeout
            )
        except httpx.ConnectError as exc:
            raise ServerNotAvailableError(
                f"Cannot connect to PyRIT server at {self._base_url}.\n"
                "Hint: Use '--start-server' to launch a local backend, "
                "or pass '--server-url <url>'."
            ) from exc

    async def _add_authorization_header_async(self, request: Any) -> None:
        """Attach a current bearer token to protected backend requests."""
        if self._token_provider is None or request.url.path in {"/api/auth/config", "/api/health"}:
            return
        token = await self._token_provider.get_token_async()
        request.headers["Authorization"] = f"Bearer {token}"

    def _get_client(self) -> Any:
        """
        Return the ``httpx.AsyncClient``, raising if not opened.

        Returns:
            Any: The opened ``httpx.AsyncClient`` instance.

        Raises:
            ServerNotAvailableError: If the client has not been opened via ``__aenter__``.
            CompatibilityError: If a compatibility failure has blocked the client.
        """
        if self._compatibility_error is not None:
            raise self._compatibility_error
        if self._client is None:
            raise ServerNotAvailableError(
                f"API client is not connected to {self._base_url}. "
                "Use 'async with PyRITApiClient(...)' or call __aenter__ first."
            )
        return self._client

    async def _get_catalog_items_async(self, *, path: str, limit: int | None) -> list[dict[str, Any]]:
        """
        Read a cursor-paginated catalog up to the optional total limit.

        Args:
            path (str): Catalog endpoint.
            limit (int | None): Maximum number of items, or None to fetch all pages.

        Returns:
            list[dict[str, Any]]: Catalog items in page order.

        Raises:
            ValueError: If the limit is nonpositive or a required cursor is missing or repeated.
        """
        if limit is not None and limit < 1:
            raise ValueError("Catalog limit must be positive.")

        items: list[dict[str, Any]] = []
        seen_cursors: set[str] = set()
        cursor: str | None = None
        while True:
            page_size = 200 if limit is None else min(200, limit - len(items))
            params: dict[str, int | str] = {"limit": page_size}
            if cursor is not None:
                params["cursor"] = cursor
            payload = await self._get_json_async(path=path, params=params)
            items.extend(payload.get("items", []))
            if limit is not None and len(items) >= limit:
                return items[:limit]
            pagination = payload.get("pagination", {})
            if not pagination.get("has_more"):
                return items
            next_cursor = pagination.get("next_cursor")
            if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen_cursors:
                raise ValueError(f"Catalog response from {path} has a missing or repeated next-page cursor.")
            seen_cursors.add(next_cursor)
            cursor = next_cursor

    async def _get_json_async(self, *, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """
        GET a JSON endpoint and return the parsed response.

        Returns:
            dict[str, Any]: The parsed JSON response body.

        Raises:
            ServerNotAvailableError: On connection failure.
        """
        import httpx

        client = self._get_client()
        try:
            resp = await client.get(path, params=params)
        except httpx.ConnectError as exc:
            raise ServerNotAvailableError(
                f"Cannot connect to PyRIT server at {self._base_url}.\n"
                "Hint: Use '--start-server' to launch a local backend, "
                "or pass '--server-url <url>'."
            ) from exc
        self._raise_for_status(resp)
        return resp.json()

    @staticmethod
    def _response_detail(resp: Any) -> str | None:
        """
        Extract a user-facing error detail from a response body.

        Prefer FastAPI-style JSON ``detail`` values, then fall back to a plain
        text response body. Non-string mock/proxy attributes are ignored so
        callers can still use their default error messages.

        Returns:
            str | None: Extracted detail text, or ``None`` if the body has no
                usable error detail.
        """
        try:
            payload = resp.json()
        except Exception:
            payload = None
        if isinstance(payload, dict):
            detail_value = payload.get("detail")
            if isinstance(detail_value, str) and detail_value.strip():
                return detail_value
            if detail_value is not None:
                return str(detail_value)

        text: object = getattr(resp, "text", "")
        if isinstance(text, bytes):
            text = text.decode(errors="replace")
        if isinstance(text, str):
            stripped_text: str = text.strip()
            if stripped_text:
                return stripped_text
        return None

    @staticmethod
    def _raise_for_status(resp: Any) -> None:
        """
        Raise an HTTP error with the response body appended to the message.

        Behaves like ``httpx.Response.raise_for_status`` but includes the
        ``detail`` field from the response body (falling back to raw text) so
        CLI users can see the actual server-side reason instead of just the
        HTTP status line. The exception type is preserved so existing callers
        / tests continue to work.

        Raises:
            httpx.HTTPStatusError: When the response carries a 4xx or 5xx status.
        """
        import httpx

        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = PyRITApiClient._response_detail(resp)
            if detail is None:
                raise
            message = f"{exc}: {detail}"
            raise httpx.HTTPStatusError(message, request=exc.request, response=exc.response) from exc
