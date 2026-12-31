# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
import sys
import threading
import time
from collections.abc import Callable, Coroutine, Sequence
from concurrent.futures import Future
from contextlib import AsyncExitStack
from dataclasses import replace
from itertools import groupby
from operator import attrgetter
from pathlib import Path
from types import TracebackType
from typing import Any, Self, TypeVar
from urllib.parse import urlparse

import jwt

from pyrit.auth.authenticator import Authenticator
from pyrit.auth.copilot_connection import CopilotConnection, resolve_copilot_connections
from pyrit.common.path import CONFIGURATION_DIRECTORY_PATH

logger = logging.getLogger(__name__)

T = TypeVar("T")


class BrowserSessionCopilotAuthenticator(Authenticator):
    """
    Acquire Microsoft Copilot access token from a browser session.

    ``connections`` lists the kinds of Copilot to look for. The first one whose page sends a token is kept for the
    life of the authenticator. The list falls back only while getting that first token, not when Copilot later
    refuses a connection or gives an unwanted reply.
    """

    DEFAULT_TOKEN_CAPTURE_TIMEOUT_SECONDS = 60
    DEFAULT_EXPIRY_BUFFER_SECONDS = 300
    DEFAULT_WEBSOCKET_BASE_URL = CopilotConnection.M365_LEGACY.token_base_url
    DEFAULT_BROWSER_CHANNEL = "msedge"
    DEFAULT_COPILOT_URL = CopilotConnection.M365.copilot_url

    def __init__(
        self,
        *,
        profile_path: Path | None = None,
        token_capture_timeout_seconds: int = DEFAULT_TOKEN_CAPTURE_TIMEOUT_SECONDS,
        expiry_buffer_seconds: int = DEFAULT_EXPIRY_BUFFER_SECONDS,
        websocket_base_url: str | None = None,
        browser_channel: str = DEFAULT_BROWSER_CHANNEL,
        headless: bool = False,
        copilot_url: str | None = None,
        connections: Sequence[CopilotConnection] | None = None,
    ) -> None:
        """
        Initialize the authenticator with a persistent browser profile.

        Args:
            profile_path (Path | None): Path to the persistent browser profile. If None, a default path is used.
            token_capture_timeout_seconds (int): Timeout in seconds for capturing the token from each page address.
                Must be a positive integer.
            expiry_buffer_seconds (int): Buffer time in seconds before token expiry. Must be a positive integer.
            websocket_base_url (str | None): Valid wss URL prefix for token capture on the older Copilot page. The
                path is matched case-insensitively at a slash boundary. Changes ``M365_LEGACY`` in the default
                connections. Defaults to ``wss://substrate.svc.cloud.microsoft/m365Copilot``, covering both ChatHub
                and StreamHub connections.
            browser_channel (str): Browser channel to use for the session. Defaults to "msedge".
            headless (bool): Whether to run the browser in headless mode. Defaults to False.
            copilot_url (str | None): URL for the Copilot chat interface. Must be a valid HTTPS URL. Changes every
                default connection. Defaults to ``https://m365.cloud.microsoft/chat``.
            connections (Sequence[CopilotConnection] | None): Copilot connections to try, in order. Neighbors with
                the same ``copilot_url`` share one page load. Defaults to ``CopilotConnection.M365``, then
                ``CopilotConnection.M365_LEGACY``.

        Raises:
            ValueError: If token_capture_timeout_seconds or expiry_buffer_seconds is not a positive integer.
            ValueError: If websocket_base_url is not a valid wss URL with a path.
            ValueError: If connections is empty, or is combined with websocket_base_url or copilot_url.
        """
        self._access_token: str | None = None
        self._token_fetch_lock = asyncio.Lock()
        self._claims: dict[str, Any] = {}
        if token_capture_timeout_seconds <= 0:
            raise ValueError("token_capture_timeout_seconds must be a positive integer.")
        if expiry_buffer_seconds <= 0:
            raise ValueError("expiry_buffer_seconds must be a positive integer.")

        self._connections = self._resolve_connections(
            connections=connections, websocket_base_url=websocket_base_url, copilot_url=copilot_url
        )
        self._chosen_connection: CopilotConnection | None = None

        self._profile_path = profile_path or (CONFIGURATION_DIRECTORY_PATH / "copilot_browser_profiles" / "default")
        self._token_capture_timeout_seconds = token_capture_timeout_seconds
        self._expiry_buffer_seconds = expiry_buffer_seconds
        self._browser_channel = browser_channel
        self._headless = headless
        self._browser_resources: AsyncExitStack | None = None
        self._browser_context: Any | None = None
        self._page: Any | None = None
        self._browser_loop: asyncio.AbstractEventLoop | None = None
        self._browser_thread: threading.Thread | None = None
        self._browser_loop_started = threading.Event()
        self._browser_loop_start_error: Exception | None = None

    @staticmethod
    def _resolve_connections(
        *,
        connections: Sequence[CopilotConnection] | None,
        websocket_base_url: str | None,
        copilot_url: str | None,
    ) -> tuple[CopilotConnection, ...]:
        """
        Get the connections to try, with the single settings applied to the default ones.

        Returns:
            tuple[CopilotConnection, ...]: The connections to try, in order.

        Raises:
            ValueError: If the arguments are invalid or cannot be combined.
        """
        if connections is not None and (websocket_base_url is not None or copilot_url is not None):
            raise ValueError("Set websocket_base_url and copilot_url on the connections instead of passing both.")

        resolved = resolve_copilot_connections(connections)
        if websocket_base_url is not None:
            parsed_url = urlparse(websocket_base_url)
            if parsed_url.scheme != "wss" or not parsed_url.hostname or not parsed_url.path.strip("/"):
                raise ValueError("websocket_base_url must be a valid wss URL with a path.")
            legacy = CopilotConnection.M365_LEGACY
            resolved = tuple(replace(c, token_base_url=websocket_base_url) if c is legacy else c for c in resolved)
        if copilot_url is not None:
            resolved = tuple(replace(c, copilot_url=copilot_url) for c in resolved)
        return resolved

    @property
    def connections(self) -> tuple[CopilotConnection, ...]:
        """Copilot connections to try, in order."""
        return self._connections

    @property
    def connection(self) -> CopilotConnection:
        """The connection that the token was captured for, or the first one to try before that."""
        return self._chosen_connection or self._connections[0]

    @property
    def profile_path(self) -> Path:
        """Persistent browser profile path."""
        return self._profile_path

    async def __aenter__(self) -> Self:
        """
        Enter the asynchronous context manager.

        Returns:
            The authenticator instance itself.
        """
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Exit the asynchronous context manager, closing the browser context and releasing resources."""
        await self.close_async()

    async def get_token_async(self) -> str:
        """
        Return the current token, capturing a new one if necessary.

        Returns:
            The current access token as a string.

        Raises:
            ValueError: If captured token claims are missing, invalid, or within the expiry buffer.
        """
        current_token = self._access_token
        if current_token is not None and self._has_fresh_token():
            return current_token

        async with self._token_fetch_lock:
            current_token = self._access_token
            if current_token is not None and self._has_fresh_token():
                return current_token

            return await self._capture_and_store_token_async()

    async def refresh_token_async(self) -> str:
        """
        Force a refresh of the current token, capturing a new one.

        Returns:
            The newly captured access token as a string.
        """
        async with self._token_fetch_lock:
            return await self._capture_and_store_token_async()

    async def close_async(self) -> None:
        """Discard authentication state and finish cleanup even if cancelled while waiting for token operations."""
        await self._await_completion_async(
            completion=asyncio.create_task(self._close_and_stop_browser_async()),
        )

    async def _close_and_stop_browser_async(self) -> None:
        """Wait for active token operations, then discard state and close the browser."""
        async with self._token_fetch_lock:
            self._access_token = None
            self._claims = {}
            browser_loop = self._browser_loop
            try:
                if browser_loop is not None and browser_loop.is_running():
                    await self._run_on_browser_thread_async(operation=self._close_browser_resources_async)
                else:
                    await self._close_browser_resources_async()
            finally:
                await self._stop_browser_thread_async()

    async def get_claims_async(self) -> dict[str, Any]:
        """Return the claims extracted from the current token."""
        return dict(self._claims)

    def _has_fresh_token(self) -> bool:
        """Return whether the current token is outside of the expiry buffer."""
        if self._access_token is None:
            return False

        expires_at: object = self._claims.get("exp")
        if not isinstance(expires_at, (int, float)):
            return False

        return expires_at - time.time() > self._expiry_buffer_seconds

    async def _capture_access_token_async(self) -> str:
        """
        Capture a token on the authenticator-owned browser event loop.

        Returns:
            The captured access token as a string.
        """
        return await self._run_on_browser_thread_async(
            operation=self._capture_access_token_on_browser_loop_async,
        )

    async def _run_on_browser_thread_async(
        self,
        *,
        operation: Callable[[], Coroutine[Any, Any, T]],
    ) -> T:
        """
        Run a browser operation on the retained browser event loop.

        Args:
            operation: An asynchronous callable representing the browser operation to run.

        Returns:
            The result of the browser operation.

        Raises:
            RuntimeError: If the browser event loop failed to start.
        """
        await self._ensure_browser_thread_started_async()

        browser_loop = self._browser_loop
        if browser_loop is None:
            raise RuntimeError("Browser event loop failed to start.")

        completion: Future[T] = Future()
        operation_task: asyncio.Task[T] | None = None

        async def invoke_operation_async() -> T:
            return await operation()

        def complete_operation(task: asyncio.Task[T]) -> None:
            try:
                completion.set_result(task.result())
            except BaseException as error:
                completion.set_exception(error)

        def start_operation() -> None:
            nonlocal operation_task
            coroutine = invoke_operation_async()
            try:
                operation_task = browser_loop.create_task(coroutine)
            except BaseException as error:
                coroutine.close()
                completion.set_exception(error)
            else:
                # A finally block inside the coroutine cannot acknowledge cancellation before its first step.
                operation_task.add_done_callback(complete_operation)

        def cancel_operation() -> None:
            if operation_task is not None and not operation_task.done():
                operation_task.cancel()

        def request_cancellation() -> None:
            browser_loop.call_soon_threadsafe(cancel_operation)

        browser_loop.call_soon_threadsafe(start_operation)
        return await self._await_completion_async(
            completion=asyncio.wrap_future(completion),
            cancel=request_cancellation,
        )

    @staticmethod
    async def _await_completion_async(
        *,
        completion: asyncio.Future[T],
        cancel: Callable[[], None] | None = None,
    ) -> T:
        """
        Retain ownership until actual completion, including after repeated cancellation.

        Returns:
            The completed operation's result.

        Raises:
            asyncio.CancelledError: After draining, preserving the original cancellation and any cleanup failure.
        """
        try:
            return await asyncio.shield(completion)
        except asyncio.CancelledError as cancellation:
            if cancel is not None:
                cancel()
            while not completion.done():
                try:
                    await asyncio.shield(completion)
                except asyncio.CancelledError:
                    continue
                except BaseException:
                    break
            try:
                completion.result()
            except asyncio.CancelledError:
                pass
            except BaseException as error:
                raise cancellation from error
            raise cancellation

    async def _ensure_browser_thread_started_async(self) -> None:
        """
        Start the retained browser event-loop thread when needed.

        Raises:
            RuntimeError: If the browser event loop failed to start.
        """
        thread = self._browser_thread
        if thread is not None and thread.is_alive():
            return

        self._browser_loop_started.clear()
        self._browser_loop_start_error = None
        thread = threading.Thread(
            target=self._run_browser_event_loop,
            name="pyrit-copilot-browser",
            daemon=True,
        )
        self._browser_thread = thread
        thread.start()

        await self._await_completion_async(
            completion=asyncio.create_task(asyncio.to_thread(self._browser_loop_started.wait)),
        )

        if self._browser_loop_start_error is not None:
            raise RuntimeError("Browser event loop failed to start.") from self._browser_loop_start_error

    def _run_browser_event_loop(self) -> None:
        """Run the browser event loop on its dedicated thread."""
        try:
            loop = asyncio.ProactorEventLoop() if sys.platform == "win32" else asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._browser_loop = loop
            loop.call_soon(self._browser_loop_started.set)
            loop.run_forever()
            loop.close()
        except Exception as error:
            self._browser_loop_start_error = error
        finally:
            self._browser_loop_started.set()
            self._browser_loop = None

    async def _stop_browser_thread_async(self) -> None:
        """Stop and join the retained browser thread."""
        loop = self._browser_loop
        thread = self._browser_thread

        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(loop.stop)

        try:
            if thread is not None and thread.is_alive():
                await self._await_completion_async(completion=asyncio.create_task(asyncio.to_thread(thread.join)))
        finally:
            self._browser_loop = None
            self._browser_thread = None

    async def _capture_access_token_on_browser_loop_async(self) -> str:
        """
        Capture a Copilot access token from a persistent Edge session.

        Returns:
            The captured access token as a string.

        Raises:
            TimeoutError: If no connection's page sends a token in time.
        """
        candidates = (self._chosen_connection,) if self._chosen_connection else self._connections
        on_page: list[CopilotConnection] = []
        tokens: dict[CopilotConnection, str] = {}
        token_captured = asyncio.Event()
        page = await self._ensure_browser_session_async()

        def capture(*, url: str, authorization: str = "") -> None:
            for candidate in on_page:
                if token := candidate.read_token(url=url, authorization=authorization):
                    tokens[candidate] = token
                    token_captured.set()

        def handle_request(request: Any) -> None:
            capture(url=str(request.url), authorization=request.headers.get("authorization", ""))

        def handle_websocket(websocket: Any) -> None:
            capture(url=str(websocket.url))

        page.on("request", handle_request)
        page.on("websocket", handle_websocket)

        try:
            # Only neighbors share a page load, so a later connection never goes ahead of one on another page
            for copilot_url, neighbors in groupby(candidates, key=attrgetter("copilot_url")):
                on_page[:] = neighbors
                await page.goto(copilot_url)
                if await self._wait_for_token_async(token_captured=token_captured):
                    break
            else:
                raise TimeoutError(
                    "Timed out waiting for access token capture. Complete sign-in in the opened browser and try again. "
                    "No token was sent for these connections: "
                    + ", ".join(f"{candidate.name} (from {candidate.token_base_url})" for candidate in candidates)
                )

            connection = next(candidate for candidate in candidates if candidate in tokens)
            access_token = tokens[connection]
            if self._chosen_connection is None:
                logger.info(f"Using the {connection.name} Copilot connection.")
                self._chosen_connection = connection

            if not self._headless:
                await self._minimize_browser_window_async(page=page)

            return access_token
        except BaseException:
            await self._close_browser_resources_async()
            raise
        finally:
            page.remove_listener("websocket", handle_websocket)
            page.remove_listener("request", handle_request)

    async def _capture_and_store_token_async(self) -> str:
        """
        Capture, validate and store a new Copilot access token.

        Returns:
            The newly captured access token as a string.

        Raises:
            ValueError: If captured token claims are missing, invalid, or within the expiry buffer.
        """
        captured_token = await self._capture_access_token_async()
        claims = jwt.decode(
            captured_token,
            algorithms=["RS256"],
            options={"verify_signature": False},
        )

        required_claims = {"tid", "oid", "exp"}
        missing_claims = required_claims - claims.keys()
        if missing_claims:
            raise ValueError(f"Missing required claim: {', '.join(missing_claims)}")

        tenant_id = claims["tid"]
        object_id = claims["oid"]
        expires_at = claims["exp"]

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("Captured Copilot token has an invalid tid claim.")

        if not isinstance(object_id, str) or not object_id.strip():
            raise ValueError("Captured Copilot token has an invalid oid claim.")

        if isinstance(expires_at, bool) or not isinstance(expires_at, (int, float)):
            raise ValueError("Captured Copilot token has an invalid exp claim.")

        if expires_at - time.time() <= self._expiry_buffer_seconds:
            raise ValueError("Captured Copilot token is within the expiry buffer.")

        self._claims = claims
        self._access_token = captured_token

        return captured_token

    async def _wait_for_token_async(self, *, token_captured: asyncio.Event) -> bool:
        """
        Wait for the open page to send a token.

        Args:
            token_captured: The event that is set when a token is captured.

        Returns:
            Whether a token was captured before the timeout.
        """
        try:
            await asyncio.wait_for(token_captured.wait(), timeout=self._token_capture_timeout_seconds)
        except TimeoutError:
            return False
        return True

    @staticmethod
    def _create_playwright_context_manager() -> Any:
        """
        Create Playwright's asynchronous context manager.

        Returns:
            An instance of Playwright's asynchronous context manager.

        Raises:
            RuntimeError: If Playwright is not installed.
        """
        try:
            from playwright.async_api import async_playwright  # type: ignore[ty:import-not-found]
        except ImportError:
            raise RuntimeError(
                "Playwright is required for browser-session authentication. "
                "Install the PyRIT playwright extra and run 'playwright install msedge'."
            ) from None

        return async_playwright()

    async def _ensure_browser_session_async(self) -> Any:
        """
        Ensure that the browser session is initialized and return the page instance.

        Returns:
            The initialized page instance.
        """
        if self._page is not None:
            return self._page

        resources = AsyncExitStack()
        try:
            playwright = await resources.enter_async_context(self._create_playwright_context_manager())
            browser_context = await playwright.chromium.launch_persistent_context(
                user_data_dir=str(self._profile_path),
                channel=self._browser_channel,
                headless=self._headless,
            )
            resources.push_async_callback(browser_context.close)

            pages = browser_context.pages
            page = pages[0] if pages else await browser_context.new_page()
        except BaseException:
            await self._await_completion_async(completion=asyncio.create_task(resources.aclose()))
            raise

        self._browser_resources = resources
        self._browser_context = browser_context
        self._page = page
        return page

    async def _minimize_browser_window_async(self, *, page: Any) -> None:
        """
        Minimize the browser window using the Chrome DevTools Protocol (CDP).

        Args:
            page: The page instance representing the browser tab.

        Raises:
            RuntimeError: If minimizing the browser window fails.
        """
        cdp_session = await page.context.new_cdp_session(page)

        try:
            window_info = await cdp_session.send("Browser.getWindowForTarget")
            window_id = window_info["windowId"]

            if not isinstance(window_id, int):
                raise RuntimeError("Edge did not return a valid browser window ID.")

            await cdp_session.send(
                "Browser.setWindowBounds",
                {"windowId": window_id, "bounds": {"windowState": "minimized"}},
            )
        finally:
            await cdp_session.detach()

    async def _close_browser_resources_async(self) -> None:
        """Close browser resources on their owning event loop."""
        resources = self._browser_resources

        self._browser_resources = None
        self._browser_context = None
        self._page = None

        if resources is not None:
            await self._await_completion_async(completion=asyncio.create_task(resources.aclose()))
