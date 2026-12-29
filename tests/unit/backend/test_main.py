# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Tests for the FastAPI application entry point (main.py).

Covers the lifespan manager and setup_frontend function.
"""

import asyncio
import logging
import os
import threading
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from starlette.datastructures import State
from starlette.exceptions import HTTPException as StarletteHTTPException
from uvicorn import Config, Server
from uvicorn.lifespan.on import LifespanOn

from pyrit.backend.authentication_policy import AuthenticationConfigurationError
from pyrit.backend.main import SPAStaticFiles, app, lifespan, setup_frontend
from pyrit.backend.models import CreateConverterRequest
from pyrit.backend.services import ConverterService, ScenarioRunService, get_converter_service
from pyrit.backend.services.manual_send_scheduler import get_manual_send_scheduler
from pyrit.backend.services.message_send_service import get_message_send_service
from pyrit.backend.services.scorer_service import get_scorer_service
from pyrit.backend.services.service_lifecycle import close_services_async
from pyrit.backend.services.staged_media import staged_media_store
from pyrit.memory import AzureSQLMemory, SQLiteMemory
from pyrit.setup import ConfigurationLoader
from unit.async_utils import TEST_WATCHDOG_SECONDS


@pytest.fixture(autouse=True)
def isolated_staged_media(tmp_path: Path) -> Iterator[None]:
    with patch.object(staged_media_store, "_directory", tmp_path / "uploads"):
        yield


async def test_health_responds_while_database_operation_is_pending(sqlite_instance: SQLiteMemory) -> None:
    started = threading.Event()
    release = threading.Event()

    def wait_in_database() -> int:
        started.set()
        if not release.wait(timeout=TEST_WATCHDOG_SECONDS):
            raise RuntimeError("Database wait was not released")
        return 1

    async with await sqlite_instance.get_session_async() as session:
        connection = await session.connection()
        await connection.run_sync(
            lambda sync_connection: sync_connection.connection.run_async(
                lambda driver: driver.create_function("wait_in_database", 0, wait_in_database)
            )
        )
        query = asyncio.create_task(session.execute(text("SELECT wait_in_database()")))
        try:
            assert await asyncio.to_thread(started.wait, TEST_WATCHDOG_SECONDS)
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                response = await asyncio.wait_for(client.get("/api/health"), timeout=TEST_WATCHDOG_SECONDS)
            assert response.status_code == 200
            assert response.json()["status"] == "healthy"
            assert not query.done()
        finally:
            release.set()
            await query


@pytest.fixture
def mock_scenario_run_lifecycle():
    """Mock scenario scheduling lifecycle hooks."""
    service = MagicMock(
        reconcile_interrupted_runs_async=AsyncMock(return_value=0),
        has_active_work=MagicMock(return_value=False),
        shutdown_async=AsyncMock(),
    )
    with (
        patch("pyrit.backend.services.runtime_lifecycle.get_scenario_run_service", return_value=service),
        patch("pyrit.backend.services.runtime_lifecycle.peek_scenario_run_service", return_value=service),
    ):
        yield service


@pytest.mark.usefixtures("patch_central_database")
class TestLifespan:
    """Tests for the application lifespan context manager."""

    async def test_cancelled_manual_shutdown_still_closes_converter_and_clears_caches_async(
        self, *, patch_central_database: MagicMock
    ) -> None:
        service = get_message_send_service()
        converter = get_converter_service()
        get_scorer_service()
        with (
            patch.object(service, "shutdown_async", side_effect=asyncio.CancelledError),
            patch.object(converter, "close_async", wraps=converter.close_async) as close,
            pytest.raises(asyncio.CancelledError),
        ):
            await close_services_async()
        close.assert_awaited_once()
        assert get_message_send_service.cache_info().currsize == 0
        assert get_manual_send_scheduler.cache_info().currsize == 0
        assert get_converter_service.cache_info().currsize == 0
        assert get_scorer_service.cache_info().currsize == 0

    @pytest.mark.parametrize("scenario_failure", [False, True])
    async def test_manual_sends_stop_before_converter_cleanup_and_caches_reset_async(
        self, *, patch_central_database: MagicMock, mock_scenario_run_lifecycle: MagicMock, scenario_failure: bool
    ) -> None:
        fake_config = ConfigurationLoader()
        order: list[str] = []
        service = get_message_send_service()
        scheduler = get_manual_send_scheduler()
        converter = get_converter_service()
        close = converter.close_async

        async def shutdown_async() -> None:
            assert scheduler._closing
            order.append("sends")

        async def close_async() -> None:
            order.append("converters")
            await close()

        if scenario_failure:
            mock_scenario_run_lifecycle.shutdown_async.side_effect = RuntimeError("scenario shutdown failed")
        with (
            patch.object(ConfigurationLoader, "load_with_overrides", return_value=fake_config),
            patch.object(ConfigurationLoader, "initialize_pyrit_async", new=AsyncMock()),
            patch("pyrit.backend.main.setup_frontend"),
            patch.object(service, "shutdown_async", side_effect=shutdown_async),
            patch.object(converter, "close_async", side_effect=close_async),
            pytest.raises(RuntimeError, match="scenario shutdown failed") if scenario_failure else nullcontext(),
        ):
            async with lifespan(app):
                assert get_message_send_service() is service
        assert order == ["sends", "converters"]
        assert get_message_send_service.cache_info().currsize == 0
        assert get_manual_send_scheduler.cache_info().currsize == 0
        assert get_converter_service.cache_info().currsize == 0

    @pytest.fixture(autouse=True)
    def isolated_lifespan_state(self) -> Iterator[None]:
        with (
            patch.object(app, "state", State()),
            patch.dict(os.environ, {"PYRIT_AUTH_MODE": "local"}, clear=False),
        ):
            yield

    @pytest.mark.parametrize("fail_during_lifespan", [False, True])
    async def test_lifespan_cleans_converter_uploads(
        self, fail_during_lifespan: bool, mock_scenario_run_lifecycle
    ) -> None:
        fake_config = ConfigurationLoader()
        created_resources: tuple[ConverterService, Path] | None = None
        with (
            patch.object(ConfigurationLoader, "load_with_overrides", return_value=fake_config),
            patch.object(ConfigurationLoader, "initialize_pyrit_async", new=AsyncMock()),
            patch("pyrit.backend.main.setup_frontend"),
            pytest.raises(RuntimeError, match="application failed") if fail_during_lifespan else nullcontext(),
        ):
            async with lifespan(app):
                service = get_converter_service()
                await service.create_converter_async(
                    request=CreateConverterRequest(
                        name="lifespan-upload",
                        type="PDFConverter",
                        params={"existing_pdf": "data:application/pdf;base64,JVBERi0xLjQK"},
                    )
                )
                entry = service._registry.instances.get_entry("lifespan-upload")
                assert entry is not None
                owned_path = Path(entry.metadata["owned_artifact_paths"][0])
                created_resources = (service, owned_path)
                assert owned_path.read_bytes() == b"%PDF-1.4\n"
                if fail_during_lifespan:
                    raise RuntimeError("application failed")

        assert created_resources is not None
        service, owned_path = created_resources
        assert not owned_path.exists()
        assert not service._upload_path.exists()
        assert service._registry.instances.get("lifespan-upload") is None
        assert get_converter_service.cache_info().currsize == 0

    async def test_lifespan_restarts_with_fresh_upload_directory(self, mock_scenario_run_lifecycle) -> None:
        fake_config = ConfigurationLoader()
        paths: list[Path] = []
        with (
            patch.object(ConfigurationLoader, "load_with_overrides", return_value=fake_config),
            patch.object(ConfigurationLoader, "initialize_pyrit_async", new=AsyncMock()),
            patch("pyrit.backend.main.setup_frontend"),
        ):
            for _ in range(2):
                async with lifespan(app):
                    path = get_converter_service()._upload_path
                    assert path.is_dir()
                    paths.append(path)
                assert not path.exists()
        assert paths[0] != paths[1]

    async def test_lifespan_yields(self, compatibility_id: str, mock_scenario_run_lifecycle) -> None:
        """Test that lifespan delegates to ConfigurationLoader and yields."""
        fake_config = ConfigurationLoader()
        event_loop_thread_id = threading.get_ident()

        def read_stamp() -> str:
            assert threading.get_ident() != event_loop_thread_id
            return compatibility_id

        with (
            patch("pyrit._compatibility.get_compatibility_id", side_effect=read_stamp) as stamp_reader,
            patch.object(ConfigurationLoader, "load_with_overrides", return_value=fake_config),
            patch.object(ConfigurationLoader, "initialize_pyrit_async", new=AsyncMock()) as init_mock,
            patch("pyrit.backend.main.setup_frontend"),
        ):
            async with lifespan(app):
                pass

            stamp_reader.assert_called_once()
            init_mock.assert_awaited_once_with(raise_on_initializer_error=True)
            assert app.state.compatibility_id == compatibility_id
            assert app.state.default_labels == {}
            assert app.state.max_concurrent_scenario_runs == fake_config.max_concurrent_scenario_runs
            assert app.state.allow_custom_initializers is False
            mock_scenario_run_lifecycle.reconcile_interrupted_runs_async.assert_awaited_once()
            mock_scenario_run_lifecycle.shutdown_async.assert_awaited_once()

    async def test_lifespan_rejects_absent_authentication_configuration(self) -> None:
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("pyrit.backend.main.ConfigurationFileService") as configuration,
            patch("pyrit.backend.main.setup_frontend") as frontend,
            pytest.raises(AuthenticationConfigurationError, match="Authentication configuration is absent"),
        ):
            async with lifespan(FastAPI()):
                pytest.fail("Startup accepted absent authentication configuration")

        configuration.assert_not_called()
        frontend.assert_not_called()

    async def test_uvicorn_exits_before_listening_without_authentication_configuration(self) -> None:
        test_app = FastAPI(lifespan=lifespan, middleware=app.user_middleware)
        server = Server(Config(test_app, host="0.0.0.0", port=8765, lifespan="auto", log_config=None))
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("pyrit.backend.main.ConfigurationFileService") as configuration,
            patch("pyrit.backend.main.setup_frontend") as frontend,
            patch.object(
                asyncio.get_running_loop(),
                "create_server",
                new_callable=AsyncMock,
                side_effect=AssertionError("Invalid auth configuration must not open a listener"),
            ) as create_listener,
            patch.object(server, "main_loop", new_callable=AsyncMock) as serve_requests,
        ):
            with pytest.raises(SystemExit) as exc_info:
                await server.serve()

        assert exc_info.value.code == 3
        assert isinstance(server.lifespan, LifespanOn)
        assert server.lifespan.startup_failed
        assert server.lifespan.should_exit
        assert not server.started
        configuration.assert_not_called()
        frontend.assert_not_called()
        create_listener.assert_not_awaited()
        serve_requests.assert_not_awaited()

    async def test_lifespan_warns_when_custom_initializers_allowed(self, mock_scenario_run_lifecycle) -> None:
        """Test that lifespan logs a warning when allow_custom_initializers is enabled."""
        fake_config = ConfigurationLoader(allow_custom_initializers=True)
        with (
            patch.object(ConfigurationLoader, "load_with_overrides", return_value=fake_config),
            patch.object(ConfigurationLoader, "initialize_pyrit_async", new=AsyncMock()),
            patch("pyrit.backend.main.setup_frontend"),
            patch.object(logging.getLogger("pyrit.backend.services.runtime_lifecycle"), "warning") as mock_warning,
        ):
            async with lifespan(app):
                pass

            mock_warning.assert_called_once()

    async def test_lifespan_shared_memory_reconciliation_is_non_destructive(self) -> None:
        shared_memory = MagicMock(spec=AzureSQLMemory)
        fake_config = ConfigurationLoader()
        with patch(
            "pyrit.backend.services.scenario_run_service.CentralMemory.get_memory_instance",
            return_value=shared_memory,
        ):
            service = ScenarioRunService()

        with (
            patch.object(ConfigurationLoader, "load_with_overrides", return_value=fake_config),
            patch.object(ConfigurationLoader, "initialize_pyrit_async", new=AsyncMock()),
            patch("pyrit.backend.services.runtime_lifecycle.get_scenario_run_service", return_value=service),
            patch("pyrit.backend.services.runtime_lifecycle.peek_scenario_run_service", return_value=service),
            patch("pyrit.backend.main.setup_frontend"),
        ):
            async with lifespan(app):
                pass

        shared_memory.get_scenario_run_state_page_async.assert_not_awaited()
        shared_memory.update_scenario_run_state_async.assert_not_awaited()

    async def test_lifespan_exposes_default_operator_and_operation_proposal(self, mock_scenario_run_lifecycle) -> None:
        """Test that the operator is a default label and the operation is a separate, uncreated proposal."""
        fake_config = ConfigurationLoader(operator="alice", operation="op-42")
        with (
            patch.object(ConfigurationLoader, "load_with_overrides", return_value=fake_config),
            patch.object(ConfigurationLoader, "initialize_pyrit_async", new=AsyncMock()),
            patch("pyrit.backend.main.setup_frontend"),
        ):
            async with lifespan(app):
                pass

            assert app.state.default_labels == {"operator": "alice"}
            assert app.state.default_operation == "op-42"

    async def test_lifespan_exposes_configured_initializers(self, mock_scenario_run_lifecycle) -> None:
        """Test that the active config initializer sequence is exposed to API routes."""
        fake_config = ConfigurationLoader(
            initializers=[
                {"name": "target", "args": {"tags": ["default"]}},
                "scorer",
            ]
        )
        with (
            patch.object(ConfigurationLoader, "load_with_overrides", return_value=fake_config),
            patch.object(ConfigurationLoader, "initialize_pyrit_async", new=AsyncMock()),
            patch("pyrit.backend.main.setup_frontend"),
        ):
            async with lifespan(app):
                pass

        assert [item.initializer_name for item in app.state.configured_initializers] == ["target", "scorer"]
        assert app.state.configured_initializers[0].parameters == {"tags": ["default"]}
        assert [item.order_index for item in app.state.configured_initializers] == [0, 1]

    async def test_lifespan_loads_explicit_config_as_override(self, mock_scenario_run_lifecycle) -> None:
        """Test that PYRIT_CONFIG_FILE overlays the default configuration."""
        fake_config = ConfigurationLoader()
        with (
            patch.dict(os.environ, {"PYRIT_CONFIG_FILE": "/tmp/foo.yaml"}, clear=False),
            patch.object(ConfigurationLoader, "load_with_overrides", return_value=fake_config) as load_mock,
            patch.object(ConfigurationLoader, "initialize_pyrit_async", new=AsyncMock()),
            patch("pyrit.backend.main.setup_frontend"),
        ):
            async with lifespan(app):
                pass

            assert str(load_mock.call_args.kwargs["config_file"]).endswith("foo.yaml")

    async def test_lifespan_configures_custom_initializer_source_from_config(self, mock_scenario_run_lifecycle) -> None:
        """Test that YAML config determines the custom script source."""
        fake_config = ConfigurationLoader(custom_initializers_source="C:/yaml/initializers")
        registry = MagicMock()
        with (
            patch.object(ConfigurationLoader, "load_with_overrides", return_value=fake_config),
            patch.object(ConfigurationLoader, "initialize_pyrit_async", new=AsyncMock()),
            patch(
                "pyrit.backend.services.runtime_lifecycle.InitializerRegistry.get_registry_singleton",
                return_value=registry,
            ),
            patch("pyrit.backend.main.setup_frontend"),
        ):
            async with lifespan(app):
                pass

        registry.configure_custom_scripts_source.assert_called_once_with("C:/yaml/initializers")
        registry.register_stored_initializers.assert_not_called()

    async def test_lifespan_registers_stored_initializers_when_enabled(self, mock_scenario_run_lifecycle) -> None:
        """Test that enabled custom initializers are registered before configured initialization."""
        fake_config = ConfigurationLoader(allow_custom_initializers=True)
        call_order: list[str] = []
        registry = MagicMock()
        registry.register_stored_initializers.side_effect = lambda **kwargs: call_order.append("custom")

        async def initialize_async(*, raise_on_initializer_error: bool) -> None:
            assert raise_on_initializer_error is True
            call_order.append("configured")

        with (
            patch.object(ConfigurationLoader, "load_with_overrides", return_value=fake_config),
            patch.object(ConfigurationLoader, "initialize_pyrit_async", new=AsyncMock(side_effect=initialize_async)),
            patch(
                "pyrit.backend.services.runtime_lifecycle.InitializerRegistry.get_registry_singleton",
                return_value=registry,
            ),
            patch("pyrit.backend.main.setup_frontend"),
        ):
            async with lifespan(app):
                pass

        registry.register_stored_initializers.assert_called_once_with(strict=True)
        assert call_order == ["custom", "configured"]

    async def test_lifespan_downloads_blob_config_to_temporary_file(self, mock_scenario_run_lifecycle) -> None:
        """Test that an Azure Blob config URI is materialized and removed after loading."""
        fake_config = ConfigurationLoader()
        config_content = b"operator: blob-user\n"
        loaded_path: Path | None = None

        def load_config(
            *, config_file: Path, env_akv_ref: list[str] | None = None, strict: bool = False
        ) -> ConfigurationLoader:
            nonlocal loaded_path
            assert env_akv_ref is None
            loaded_path = config_file
            assert config_file.suffix == ".yaml"
            assert config_file.read_bytes() == config_content
            return fake_config

        with (
            patch.dict(
                os.environ,
                {"PYRIT_CONFIG_FILE": "https://account.blob.core.windows.net/config/config.yaml"},
                clear=False,
            ),
            patch(
                "pyrit.backend.services.configuration_file_service._download_blob_config_async",
                new=AsyncMock(return_value=config_content),
            ),
            patch.object(ConfigurationLoader, "load_with_overrides", side_effect=load_config),
            patch.object(ConfigurationLoader, "initialize_pyrit_async", new=AsyncMock()),
            patch("pyrit.backend.main.setup_frontend"),
        ):
            async with lifespan(app):
                pass

        assert loaded_path is not None
        assert not loaded_path.exists()


class TestSetupFrontend:
    """Tests for the setup_frontend function."""

    def test_dev_mode_does_not_mount_static(self) -> None:
        """Test that DEV_MODE skips static file serving."""
        with (
            patch("pyrit.backend.main.DEV_MODE", True),
            patch("builtins.print") as mock_print,
        ):
            setup_frontend()

            mock_print.assert_called_once()
            assert "DEVELOPMENT" in mock_print.call_args[0][0]

    def test_frontend_exists_mounts_static(self, tmp_path: Path) -> None:
        """Test that setup_frontend mounts StaticFiles when frontend exists."""
        mock_frontend_path = MagicMock()
        mock_frontend_path.__truediv__.return_value.is_file.return_value = True
        mock_frontend_path.__str__ = lambda self: str(tmp_path)

        with (
            patch("pyrit.backend.main.DEV_MODE", False),
            patch("pyrit.backend.main.Path") as mock_path_cls,
            patch.object(app, "mount") as mount,
            patch("builtins.print"),
        ):
            mock_path_instance = MagicMock()
            mock_path_instance.parent.__truediv__ = MagicMock(return_value=mock_frontend_path)
            mock_path_cls.return_value = mock_path_instance

            setup_frontend()

        mount.assert_called_once()
        assert mount.call_args.args[0] == "/"
        static_files = mount.call_args.args[1]
        assert isinstance(static_files, SPAStaticFiles)
        assert static_files.directory == str(tmp_path)
        assert static_files.html
        assert mount.call_args.kwargs == {"name": "frontend"}

    def test_frontend_missing_warns_but_continues(self) -> None:
        """Test that setup_frontend warns but does not exit when frontend is missing."""
        mock_frontend_path = MagicMock()
        mock_frontend_path.__truediv__.return_value.is_file.return_value = False
        mock_frontend_path.__str__ = lambda self: "/nonexistent/frontend"

        api = FastAPI()
        with (
            patch("pyrit.backend.main.app", api),
            patch("pyrit.backend.main.DEV_MODE", False),
            patch("pyrit.backend.main.Path") as mock_path_cls,
            patch("builtins.print") as mock_print,
        ):
            mock_path_instance = MagicMock()
            mock_path_instance.parent.__truediv__ = MagicMock(return_value=mock_frontend_path)
            mock_path_cls.return_value = mock_path_instance

            setup_frontend()  # Should NOT raise

            # Verify warning was printed
            printed = " ".join(str(c) for c in mock_print.call_args_list)
            assert "warning" in printed.lower()

        with TestClient(api) as client:
            response = client.get("/")
            assert response.status_code == 200
            assert "python -m build_scripts.prepare_package" in response.text
            assert client.get("/api/unknown").status_code == 404
            assert client.get("/unknown").status_code == 404

    def test_startup_notice_falls_back_to_ascii_when_stdout_rejects_emoji(self) -> None:
        """Multi-worker children on Windows can get a strict cp1252 stdout; emoji must not abort startup."""
        from pyrit.backend.main import _print_startup_notice

        printed: list[str] = []

        def strict_cp1252_print(message: str, flush: bool = False) -> None:
            printed.append(message)
            message.encode("cp1252")

        with patch("builtins.print", side_effect=strict_cp1252_print):
            _print_startup_notice("⚠️ WARNING: Frontend not found!")

        assert printed == ["⚠️ WARNING: Frontend not found!", "?? WARNING: Frontend not found!"]


@pytest.fixture
def spa_client(tmp_path: Path) -> TestClient:
    """Build a TestClient whose root is an SPAStaticFiles mount over a fake frontend build."""
    (tmp_path / "index.html").write_text("<!doctype html><title>spa-index</title>")
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    (assets_dir / "app.js").write_text("console.log('real asset')")

    test_app = FastAPI()

    @test_app.get("/api/real")
    def _real() -> dict[str, bool]:
        return {"ok": True}

    test_app.mount("/", SPAStaticFiles(directory=str(tmp_path), html=True), name="frontend")
    return TestClient(test_app)


class TestSPAStaticFiles:
    """Tests for the SPA fallback that serves index.html on unmatched non-API paths."""

    def test_root_serves_index(self, spa_client: TestClient) -> None:
        """Test that the root path serves index.html."""
        resp = spa_client.get("/")
        assert resp.status_code == 200
        assert "spa-index" in resp.text

    def test_serves_real_asset(self, spa_client: TestClient) -> None:
        """Test that an existing static asset is served directly, not the fallback."""
        resp = spa_client.get("/assets/app.js")
        assert resp.status_code == 200
        assert "real asset" in resp.text

    def test_unknown_spa_path_serves_index(self, spa_client: TestClient) -> None:
        """Test that a deep client-side route falls back to index.html with a 200."""
        resp = spa_client.get("/attacks/ar-99")
        assert resp.status_code == 200
        assert "spa-index" in resp.text

    def test_nested_unknown_spa_path_serves_index(self, spa_client: TestClient) -> None:
        """Test that a multi-segment client-side route also falls back to index.html."""
        resp = spa_client.get("/attacks/ar-99/conversations/c-1")
        assert resp.status_code == 200
        assert "spa-index" in resp.text

    def test_unknown_api_path_still_404(self, spa_client: TestClient) -> None:
        """Test that an unknown /api path stays a real 404 instead of being masked by index.html."""
        resp = spa_client.get("/api/bogus")
        assert resp.status_code == 404
        assert "spa-index" not in resp.text

    def test_api_prefixed_client_route_serves_index(self, spa_client: TestClient) -> None:
        """Test that a client route merely starting with "api" (e.g. /apikeys) still falls back to index.html."""
        resp = spa_client.get("/apikeys")
        assert resp.status_code == 200
        assert "spa-index" in resp.text

    async def test_windows_backslash_api_path_still_404(self, tmp_path: Path) -> None:
        """Test that a backslash-normalized /api path (as Starlette produces on Windows) stays a real 404.

        On Windows ``StaticFiles`` hands ``get_response`` an ``os.sep``-joined path
        ("api\\bogus"), so the ``/api`` guard must normalize separators before matching.
        ``os.sep`` is patched so the Windows branch is exercised on any platform.
        """
        (tmp_path / "index.html").write_text("<!doctype html><title>spa-index</title>")
        spa = SPAStaticFiles(directory=str(tmp_path), html=True)
        scope = {"type": "http", "method": "GET"}

        with patch("pyrit.backend.main.os.sep", "\\"):
            with pytest.raises(StarletteHTTPException) as exc_info:
                await spa.get_response("api\\bogus", scope)

        assert exc_info.value.status_code == 404
