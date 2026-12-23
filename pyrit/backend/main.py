# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
FastAPI application entry point for PyRIT backend.
"""

import asyncio
import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response
from starlette.routing import Route
from starlette.types import Scope

import pyrit
from pyrit import _compatibility
from pyrit.backend.authentication_policy import resolve_authentication_policy
from pyrit.backend.mcp_server import MCPEndpoint
from pyrit.backend.middleware import RequestIdMiddleware, SecurityHeadersMiddleware, register_error_handlers
from pyrit.backend.middleware.auth import EntraAuthMiddleware
from pyrit.backend.middleware.compatibility import CompatibilityAPI, CompatibilityMiddleware
from pyrit.backend.middleware.request_size import RequestSizeLimitMiddleware
from pyrit.backend.middleware.runtime import RuntimeAdmissionMiddleware
from pyrit.backend.rest_tools import RestToolset
from pyrit.backend.routes import (
    agent,
    analytics,
    attacks,
    auth,
    configuration,
    converters,
    datasets,
    finding_publishers,
    health,
    initializers,
    labels,
    media,
    message_sends,
    operations,
    prompt_generations,
    saved_entries,
    scenario_presets,
    scenario_suites,
    scenarios,
    scorers,
    scores,
    targets,
    techniques,
    version,
)
from pyrit.backend.services.configuration_file_service import ConfigurationFileService
from pyrit.backend.services.runtime_lifecycle import RuntimeLifecycle
from pyrit.backend.services.staged_media import staged_media_store

# Check for development mode from environment variable
DEV_MODE = os.getenv("PYRIT_DEV_MODE", "false").lower() == "true"

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Initialize PyRIT on startup using the config file, then yield.

    Config resolution order:
    1. Built-in defaults
    2. ``~/.pyrit/.pyrit_conf`` when present
    3. ``PYRIT_CONFIG_FILE`` local path or Azure Blob URI when set
    """
    app.state.compatibility_id = await asyncio.to_thread(_compatibility.get_compatibility_id)
    app.state.authentication_policy = resolve_authentication_policy()
    if app.state.authentication_policy.enabled and not app.state.authentication_policy.admin_group_id:
        logger.warning("ENTRA_ADMIN_GROUP_ID is not set; authenticated users cannot access administrator routes.")
    logger.info("Incoming-request authentication mode: %s", app.state.authentication_policy.mode)
    configuration_file_service = ConfigurationFileService(config_file_value=os.getenv("PYRIT_CONFIG_FILE"))
    app.state.configuration_file_service = configuration_file_service
    runtime = RuntimeLifecycle(app=app, source=configuration_file_service)
    app.state.runtime_lifecycle = runtime
    await runtime.startup_async()

    # Mount the bundled frontend (or print a dev/missing-frontend notice).
    # Done here rather than at module load so test imports of `pyrit.backend.main`
    # don't emit noise and don't perform filesystem side effects.
    app.state.frontend_available = setup_frontend()

    upload_cleanup = asyncio.create_task(staged_media_store.run_cleanup_async())
    try:
        async with mcp_endpoint.run_async():
            yield
    finally:
        upload_cleanup.cancel()
        with suppress(asyncio.CancelledError):
            await upload_cleanup
        await runtime.shutdown_async()


app = CompatibilityAPI(
    title="PyRIT API",
    description="Python Risk Identification Tool for LLMs - REST API",
    version=pyrit.__version__,
    lifespan=lifespan,
    docs_url="/docs" if DEV_MODE else None,
    redoc_url="/redoc" if DEV_MODE else None,
    openapi_url="/openapi.json" if DEV_MODE else None,
)

# Register RFC 7807 error handlers
register_error_handlers(app)

# Innermost so route handlers read the body directly through its size check; a BaseHTTPMiddleware
# between them would turn the 413 raised while streaming into a body-parsing error.
app.add_middleware(RequestSizeLimitMiddleware)
app.add_middleware(RuntimeAdmissionMiddleware)

# Microsoft Graph-backed authentication (PKCE — no client secrets needed).
# The immutable process-start policy is validated by the application lifespan.
app.add_middleware(EntraAuthMiddleware)
app.add_middleware(CompatibilityMiddleware)


# Configure CORS
_default_origins = "http://localhost:3000,http://localhost:5173"
_cors_origins = [o.strip() for o in os.getenv("PYRIT_CORS_ORIGINS", _default_origins).split(",") if o.strip()]
# The public origins also tell MCP sign-in metadata which forwarded host names to trust.
app.state.cors_origins = frozenset(_cors_origins)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "X-Request-ID",
        _compatibility.COMPATIBILITY_HEADER,
        *MCPEndpoint.CORS_HEADERS,
    ],
)
app.add_middleware(RequestIdMiddleware)
app.add_middleware(SecurityHeadersMiddleware, dev_mode=DEV_MODE)


# Include API routes
app.include_router(agent.router, prefix="/api", tags=["agent"])
app.include_router(analytics.router, prefix="/api", tags=["analytics"])
app.include_router(attacks.router, prefix="/api", tags=["attacks"])
app.include_router(message_sends.router, prefix="/api", tags=["attacks"])
app.include_router(configuration.router, prefix="/api", tags=["config"])
app.include_router(targets.router, prefix="/api", tags=["targets"])
app.include_router(scorers.router, prefix="/api", tags=["scorers"])
app.include_router(converters.router, prefix="/api", tags=["converters"])
app.include_router(techniques.router, prefix="/api", tags=["techniques"])
app.include_router(datasets.router, prefix="/api", tags=["datasets"])
app.include_router(operations.router, prefix="/api", tags=["operations"])
app.include_router(finding_publishers.router, prefix="/api", tags=["finding-publishers"])
app.include_router(prompt_generations.router, prefix="/api", tags=["prompt-generations"])
app.include_router(scenarios.router, prefix="/api", tags=["scenarios"])
app.include_router(scenario_presets.router, prefix="/api", tags=["scenario-presets"])
app.include_router(scenario_suites.router, prefix="/api", tags=["scenario-suites"])
app.include_router(initializers.router, prefix="/api", tags=["initializers"])
app.include_router(labels.router, prefix="/api", tags=["labels"])
app.include_router(health.router, prefix="/api", tags=["health"])
app.include_router(saved_entries.router, prefix="/api", tags=["saved-entries"])
app.include_router(auth.router, prefix="/api", tags=["auth"])
app.include_router(auth.well_known_router)
app.include_router(media.router, prefix="/api", tags=["media"])
app.include_router(scores.router, prefix="/api", tags=["scores"])
app.include_router(version.router, tags=["version"])

# External MCP clients call REST operations as tools here. A route rather than a mount, so the
# path needs no trailing slash and is matched before the bundled frontend's catch-all mount.
mcp_endpoint = MCPEndpoint(toolset=RestToolset(app=app), allowed_origins=_cors_origins)
app.router.routes.append(Route(MCPEndpoint.PATH, endpoint=mcp_endpoint, name="mcp"))


class SPAStaticFiles(StaticFiles):
    """Serve index.html for unmatched non-API paths so client-side routes survive a refresh."""

    async def get_response(self, path: str, scope: Scope) -> Response:  # pyrit-async-suffix-exempt
        """Return the static file for ``path``, falling back to index.html for unmatched non-API paths."""
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            # ``path`` arrives OS-normalized (backslashes on Windows), so compare
            # against a forward-slash form to reliably detect the /api namespace.
            normalized = path.replace(os.sep, "/")
            if exc.status_code == 404 and not (normalized == "api" or normalized.startswith("api/")):
                return await super().get_response("index.html", scope)
            raise


_BUILD_FRONTEND = "python -m build_scripts.prepare_package"


async def _missing_frontend_async(request: Request) -> PlainTextResponse:
    """
    Explain how to build the GUI in a source checkout.

    Returns:
        A plain-text page with the build command.
    """
    return PlainTextResponse(
        f"PyRIT frontend not found. Run {_BUILD_FRONTEND} from the repository root and restart PyRIT."
    )


def _print_startup_notice(message: str) -> None:
    """
    Print a startup notice, degrading to ASCII when stdout cannot encode it.

    Spawned multi-worker processes on Windows can get a strict cp1252 stdout,
    where printing emoji raises UnicodeEncodeError and aborts the lifespan.
    """
    try:
        print(message, flush=True)
    except UnicodeEncodeError:
        print(message.encode("ascii", "replace").decode("ascii"), flush=True)


def setup_frontend() -> bool:
    """
    Configure the root route.

    Returns:
        True when the backend serves the bundled GUI.
    """
    frontend_path = Path(__file__).parent / "frontend"

    if DEV_MODE:
        # Development mode: frontend served separately by Vite
        _print_startup_notice("🔧 Running in DEVELOPMENT mode - frontend should be running on port 3000")
    elif (frontend_path / "index.html").is_file():
        # Production mode: serve bundled frontend
        _print_startup_notice(f"✅ Serving frontend from {frontend_path}")
        app.mount("/", SPAStaticFiles(directory=str(frontend_path), html=True), name="frontend")
        return True
    else:
        # Production mode but no frontend found - warn but don't exit
        # This allows API-only usage
        _print_startup_notice("⚠️ WARNING: Frontend not found!")
        _print_startup_notice(f"   Expected location: {frontend_path}")
        _print_startup_notice("   The frontend must be built and included in the package.")
        _print_startup_notice(f"   Run: {_BUILD_FRONTEND}")
        _print_startup_notice("   API endpoints will still work but the UI won't be available.")

        if not any(getattr(route, "name", None) == "missing_frontend" for route in app.routes):
            app.router.routes.append(Route("/", endpoint=_missing_frontend_async, name="missing_frontend"))
    return False
