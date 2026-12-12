# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""ASGI-level admission that retains server work after a client disconnect."""

import asyncio
from typing import TYPE_CHECKING, cast

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

if TYPE_CHECKING:
    from pyrit.backend.services.runtime_lifecycle import RuntimeLifecycle


class RuntimeAdmissionMiddleware:
    """Guard all runtime routes and serialize management writes against apply."""

    def __init__(self, app: ASGIApp) -> None:
        """Wrap the downstream application."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Admit and retain requests until server-side work finishes."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        # Only the app lifespan sets runtime_lifecycle, always to a RuntimeLifecycle; it is unset before startup.
        runtime = cast("RuntimeLifecycle | None", getattr(scope["app"].state, "runtime_lifecycle", None))
        path = scope["path"]
        if (
            runtime is None
            or not path.startswith("/api/")
            or path
            in (
                "/api/health",
                "/api/runtime",
                "/api/version",
                "/api/auth/config",
                "/api/auth/access",
            )
            or path.startswith("/api/auth/")
        ):
            await self.app(scope, receive, send)
            return
        saved_entries = path.startswith("/api/saved-entries/")
        management = path == "/api/config" or path.startswith(("/api/config/", "/api/initializers")) or saved_entries
        apply_route = path.startswith("/api/config/runtime")
        changes = scope["method"] not in ("GET", "HEAD", "OPTIONS")
        applying = runtime.apply_task is not None and not runtime.apply_task.done()
        # Saved-entry writes take turns on the saved-entry lock, so they neither hold nor wait for the edit lock.
        write = management and changes and not apply_route and not saved_entries
        if (
            runtime.is_stopping
            or (write and (runtime.edit_lock.locked() or applying))
            or (saved_entries and changes and applying)
            or (path.startswith("/api/initializers") and runtime.edit_lock.locked())
            or (path.startswith("/api/initializers") and runtime.state == "initializing")
            # Only a configuration that loaded names where saved entries are stored.
            or (saved_entries and runtime.state not in ("ready", "failed"))
            or (not management and runtime.state != "ready")
        ):
            await JSONResponse(
                {"detail": "PyRIT runtime is unavailable; inspect runtime status or repair configuration."},
                status_code=503,
            )(scope, receive, send)
            return
        if apply_route:
            await self.app(scope, receive, send)
            return

        async def execute_async() -> None:
            try:
                if write:
                    async with runtime.edit_lock:
                        await self.app(scope, receive, send)
                else:
                    await self.app(scope, receive, send)
            finally:
                runtime.operations.discard(task)
                runtime.management_operations.discard(task)

        task = asyncio.create_task(execute_async())
        task.add_done_callback(lambda completed: completed.exception() if not completed.cancelled() else None)
        if management:
            runtime.management_operations.add(task)
        else:
            runtime.operations.add(task)
        # Strong ownership plus shield ensures sends/threads finish even when an HTTP task is cancelled.
        await asyncio.shield(task)
