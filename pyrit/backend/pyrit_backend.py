# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
PyRIT Backend CLI - Thin wrapper around uvicorn for the PyRIT backend server.

All initialization (config loading, memory setup, initializer execution) is
handled by the FastAPI lifespan in ``pyrit.backend.main``.  This CLI simply
parses host/port/config-file/log-level/reload and starts uvicorn.

The config file source is forwarded to the app via the ``PYRIT_CONFIG_FILE``
environment variable.
"""

import logging
import os
import socket
import sys
from argparse import ArgumentParser, Namespace, RawDescriptionHelpFormatter

import uvicorn
from uvicorn.supervisors import ChangeReload

from pyrit.common.cli_helpers import CONFIG_FILE_HELP, validate_log_level_argparse

_BACKEND_CONFIG_FILE_HELP = CONFIG_FILE_HELP.replace(
    "Path to a YAML configuration file.",
    "Local path or Azure Blob URI for a YAML configuration file.",
)


def parse_args(*, args: list[str] | None = None) -> Namespace:
    """
    Parse command-line arguments for the PyRIT backend server.

    Returns:
        Namespace: Parsed command-line arguments.
    """
    parser = ArgumentParser(
        prog="pyrit_backend",
        description="""PyRIT Backend - Run the PyRIT backend API server

All configuration (database, initializers, env-files, etc.) is read from
the config file (~/.pyrit/.pyrit_conf by default, or --config-file).

Examples:
  # Start a loopback-only backend for local development
  pyrit_backend --auth-mode local

  # Start with a custom config file
  pyrit_backend --auth-mode local --config-file ./my_config.yaml

  # Start an authenticated shared backend
  pyrit_backend --auth-mode entra --host 0.0.0.0

  # Start with auto-reload for local development
  pyrit_backend --auth-mode local --reload
""",
        formatter_class=RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--auth-mode",
        choices=("local", "entra"),
        help=(
            "Incoming-request authentication mode. 'local' deliberately disables Entra authentication "
            "for loopback-only development; 'entra' requires complete ENTRA_* settings. "
            "If omitted, startup requires complete Entra configuration."
        ),
    )

    parser.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="Host to bind the server to (default: localhost)",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind the server to (default: 8000)",
    )

    parser.add_argument(
        "--config-file",
        type=str,
        help=_BACKEND_CONFIG_FILE_HELP,
    )

    parser.add_argument(
        "--log-level",
        type=validate_log_level_argparse,
        default="WARNING",
        help="Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL) (default: WARNING)",
    )

    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development (watches for file changes)",
    )

    return parser.parse_args(args)


class PyRITServer(uvicorn.Server):
    """Announce the URL only after both the runtime and the listener are ready."""

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:  # pyrit-async-suffix-exempt
        """Wait for Uvicorn to bind before printing a usable local URL."""
        await super().startup(sockets=sockets)
        from pyrit.backend.main import app

        if not self.started or app.state.runtime_lifecycle.reported_state != "ready":
            return

        host = self.config.host
        if host in ("0.0.0.0", "::"):
            host = "localhost"
        elif ":" in host:
            host = f"[{host}]"
        port = self.config.port or self.servers[0].sockets[0].getsockname()[1]
        service = "GUI" if app.state.frontend_available else "backend"
        print(f"PyRIT {service} ready at http://{host}:{port}", flush=True)


def _run_server(*, host: str, port: int, log_level: str, reload: bool) -> None:
    """Run the backend with uvicorn."""
    config = uvicorn.Config("pyrit.backend.main:app", host=host, port=port, log_level=log_level, reload=reload)
    server = PyRITServer(config)
    if config.should_reload:
        ChangeReload(config, target=server.run, sockets=[config.bind_socket()]).run()
    elif config.workers > 1:
        # Keep Uvicorn's process manager when WEB_CONCURRENCY is set.
        uvicorn.run(config.app, host=host, port=port, log_level=log_level)
    else:
        server.run()
        if not server.started:
            raise SystemExit(uvicorn.config.STARTUP_FAILURE)


def main(*, args: list[str] | None = None) -> int:
    """
    Start the PyRIT backend server.

    Returns:
        int: Exit code (0 for success, 1 for error).
    """
    sys.stdout.reconfigure(errors="replace")  # type: ignore[ty:missing-union-attribute]
    sys.stderr.reconfigure(errors="replace")  # type: ignore[ty:missing-union-attribute]

    try:
        parsed_args = parse_args(args=args)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 1

    # Forward config file to the FastAPI lifespan via env var
    if parsed_args.config_file is not None:
        os.environ["PYRIT_CONFIG_FILE"] = str(parsed_args.config_file)
    if parsed_args.auth_mode is not None:
        os.environ["PYRIT_AUTH_MODE"] = parsed_args.auth_mode

    if parsed_args.host not in ("localhost", "127.0.0.1", "::1"):
        if parsed_args.auth_mode == "local":
            print(
                "ERROR: PYRIT_AUTH_MODE=local may only be used with a loopback host (localhost, 127.0.0.1, or ::1).",
                file=sys.stderr,
            )
            return 1
        if os.getenv("PYRIT_AUTH_MODE", "").strip().casefold() == "local":
            print(
                f"WARNING: Binding local-mode pyrit_backend to {parsed_args.host}:{parsed_args.port}; "
                "the launcher must enforce loopback-only publication or equivalent network isolation.",
                file=sys.stderr,
            )
        else:
            print(
                f"WARNING: Binding pyrit_backend to {parsed_args.host}:{parsed_args.port} exposes the API "
                "on a non-loopback interface. Configure complete Entra authentication before sharing it.",
                file=sys.stderr,
            )

    try:
        _run_server(
            host=parsed_args.host,
            port=parsed_args.port,
            log_level=logging.getLevelName(parsed_args.log_level).lower()
            if isinstance(parsed_args.log_level, int)
            else parsed_args.log_level.lower(),
            reload=parsed_args.reload,
        )
        return 0
    except KeyboardInterrupt:
        print("\n🛑 Backend stopped")
        return 0
    except Exception as e:
        print(f"\nError: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
