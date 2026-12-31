# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Admission and fail-fast runtime replacement invariants."""

import asyncio
import json
import logging
import os
from collections.abc import Callable, Generator
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Thread, current_thread
from unittest.mock import AsyncMock, MagicMock, call, patch

import httpx
import pytest
from fastapi import FastAPI
from starlette.requests import Request

import pyrit.backend.services.runtime_lifecycle as lifecycle_module
from pyrit.auth import caller_principal_scope, get_caller_principal
from pyrit.backend.authentication_policy import AuthenticationPolicy
from pyrit.backend.middleware.auth import require_admin
from pyrit.backend.middleware.runtime import RuntimeAdmissionMiddleware
from pyrit.backend.routes import configuration, health, saved_entries, targets
from pyrit.backend.services import ScenarioRunService, get_converter_service, get_target_service
from pyrit.backend.services.configuration_file_service import ConfigurationFileService
from pyrit.backend.services.manual_send_scheduler import get_manual_send_scheduler
from pyrit.backend.services.prompt_generation_service import PromptGenerationService
from pyrit.backend.services.runtime_lifecycle import RuntimeLifecycle
from pyrit.backend.services.scenario_run_service import _PreparedRun
from pyrit.backend.services.scorer_service import get_scorer_service
from pyrit.backend.services.service_lifecycle import close_services_async
from pyrit.backend.services.technique_service import get_technique_service
from pyrit.converter import Base64Converter
from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import ScenarioRunState
from pyrit.models.catalog import (
    ComponentRecipe,
    RegistryEntryOrigin,
    RegistryRecipeKind,
    RunScenarioRequest,
    SavedEntryRef,
    ServerCredential,
)
from pyrit.prompt_target import OpenAIChatTarget, TargetCapabilities, TextTarget
from pyrit.registry import (
    AttackTechniqueRegistry,
    ConverterRegistry,
    InitializerRegistry,
    ScorerRegistry,
    TargetRegistry,
)
from pyrit.registry.instance_registry import (
    CONFIGURATION_ENTRY_METADATA_KEY,
    registry_entry_origin,
)
from pyrit.registry.registry_recipe_restore import RegistryRecipeRestorer, SavedRecipes
from pyrit.registry.registry_recipe_storage import RegistryRecipeStorage
from pyrit.scenario import AttackTechniqueFactory, ScenarioRunner
from pyrit.score import SubStringScorer
from pyrit.setup import ConfigurationLoader, background_initializers
from pyrit.setup.initialization import _execute_initializers_async, reset_setup_registries
from pyrit.setup.pyrit_initializer import PyRITInitializer
from unit.async_utils import (
    TEST_WATCHDOG_SECONDS,
    settle_tasks_async,
    wait_for_completion_async,
    wait_for_event_async,
)
from unit.mocks import MockPromptTarget, make_scenario_result

_RESTORED_REGISTRIES = (TargetRegistry, ConverterRegistry, ScorerRegistry, AttackTechniqueRegistry)


@pytest.fixture(autouse=True)
def fresh_registries() -> Generator[None, None, None]:
    """Start each test from the registries a new process has, as a real startup or apply does."""
    for registry in _RESTORED_REGISTRIES:
        registry.reset_registry_singleton()
    yield
    for registry in _RESTORED_REGISTRIES:
        registry.reset_registry_singleton()


@pytest.fixture
def runtime(tmp_path: Path) -> Generator[RuntimeLifecycle, None, None]:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "memory_db_type: in_memory\nenable_live_reinitialization: true\n",
        encoding="utf-8",
    )
    source = ConfigurationFileService(config_file_value=str(config_path))
    app = FastAPI()
    app.state.authentication_policy = AuthenticationPolicy(mode="local")
    with patch.dict(os.environ, {}, clear=True):
        service = RuntimeLifecycle(app=app, source=source)
    assert service.topology_supported
    service.state = "ready"
    service.generation = "original"
    app.state.runtime_lifecycle = service
    app.state.configuration_file_service = source
    app.add_middleware(RuntimeAdmissionMiddleware)
    app.include_router(configuration.router, prefix="/api")
    app.include_router(health.router, prefix="/api")
    app.dependency_overrides[require_admin] = lambda: None
    config = ConfigurationLoader(
        memory_db_type="in_memory",
        env_files=[],
        enable_live_reinitialization=True,
    )
    prepared = MagicMock()
    with (
        patch.object(service, "_load_async", AsyncMock(return_value=config)),
        patch.object(service, "_management_async", AsyncMock()),
        patch.object(config, "preflight_reinitialization_async", AsyncMock(return_value=prepared)),
        patch.object(config, "apply_prepared_reinitialization_async", AsyncMock()),
        patch.object(lifecycle_module, "validate_reinitialization_memory"),
        patch.object(lifecycle_module, "resolve_environment_async", AsyncMock(return_value={"NEW_VALUE": "new"})),
        patch.object(lifecycle_module, "close_services_async", AsyncMock()),
        patch.object(lifecycle_module, "peek_scenario_run_service", return_value=None),
        patch.object(lifecycle_module, "outstanding_estimates", return_value=0),
        patch.object(CentralMemory, "_memory_instance", None),
    ):
        yield service


async def apply_async(runtime: RuntimeLifecycle) -> None:
    _, version = await runtime.source.read_with_version_async()
    result = runtime.begin_apply(version=version)
    assert result.outcome == "accepted"
    assert runtime.apply_task is not None
    await runtime.apply_task


async def test_live_apply_runs_as_the_server_not_the_requesting_admin_async(*, runtime: RuntimeLifecycle) -> None:
    seen: list[str | None] = []

    async def apply_async(*, version: str) -> None:
        seen.append(get_caller_principal())

    _, version = await runtime.source.read_with_version_async()
    with patch.object(runtime, "_apply_async", side_effect=apply_async), caller_principal_scope("admin"):
        assert runtime.begin_apply(version=version).outcome == "accepted"
        assert runtime.apply_task is not None
        await runtime.apply_task

    assert seen == [None]


@pytest.mark.parametrize("state", ["initializing", "ready", "failed", "restart-required", None])
async def test_runtime_readiness_reports_state_async(*, runtime: RuntimeLifecycle, state: str | None) -> None:
    if state is None:
        del runtime.app.state.runtime_lifecycle
    else:
        runtime.state = state
        assert runtime.status().state == state
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
        response = await client.get("/api/runtime")
    assert response.status_code == 200
    assert response.json() == {
        "ready": state == "ready",
        "state": state if state is not None else "failed",
        "generation": "original" if state is not None else "",
        "restore_failures": 0,
    }


@pytest.mark.parametrize("state", ["initializing", "ready", "failed", "restart-required", "stopping", None])
async def test_health_reports_readiness_and_revision_without_changing_liveness_async(
    *, runtime: RuntimeLifecycle, state: str | None
) -> None:
    if state is None:
        del runtime.app.state.runtime_lifecycle
    else:
        runtime.state = state
    revision = "copyrit-test--new"
    with patch.dict(os.environ, {"CONTAINER_APP_REVISION": revision}):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
            response = await client.get("/api/health")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    data = response.json()
    assert datetime.fromisoformat(data["timestamp"]).tzinfo == UTC
    assert data == {
        "status": "healthy",
        "timestamp": data["timestamp"],
        "service": "pyrit-backend",
        "ready": state == "ready",
        "state": state if state is not None else "failed",
        "revision": revision,
    }


async def test_health_does_not_invent_a_revision_async(runtime: RuntimeLifecycle) -> None:
    with patch.dict(os.environ, {}, clear=True):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
            response = await client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["revision"] is None


async def test_failed_startup_keeps_liveness_and_configuration_recovery_async(runtime: RuntimeLifecycle) -> None:
    with patch.object(runtime, "_load_async", AsyncMock(side_effect=ValueError("private startup error"))):
        await runtime.startup_async()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
        response = await client.get("/api/health")
        saved_configuration = await client.get("/api/config")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["ready"] is False
    assert response.json()["state"] == "restart-required"
    assert "private startup error" not in response.text
    assert saved_configuration.status_code == 200


async def test_management_configures_scenario_suite_storage_source_async(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("memory_db_type: in_memory\n", encoding="utf-8")
    source = ConfigurationFileService(config_file_value=str(config_path))
    lifecycle = RuntimeLifecycle(app=FastAPI(), source=source)
    suite_source = str(tmp_path / "scenario_suites")
    config = ConfigurationLoader(
        memory_db_type="in_memory",
        env_files=[],
        scenario_suites_source=suite_source,
    )
    initializer_registry = MagicMock()
    preset_registry = MagicMock()
    suite_registry = MagicMock()

    with (
        patch.object(lifecycle_module.InitializerRegistry, "get_registry_singleton", return_value=initializer_registry),
        patch.object(lifecycle_module.ScenarioPresetRegistry, "get_registry_singleton", return_value=preset_registry),
        patch.object(lifecycle_module.ScenarioSuiteRegistry, "get_registry_singleton", return_value=suite_registry),
    ):
        await lifecycle._management_async(config)

    suite_registry.configure_source.assert_called_once_with(suite_source)
    suite_registry.scan_stored_suites.assert_called_once_with()


@pytest.mark.parametrize(
    "failures", [(), ("scenarios",), ("services",), ("memory",), ("scenarios", "services", "memory")]
)
@pytest.mark.parametrize("cancelled", [False, True])
async def test_shutdown_disposes_memory_after_services_even_on_failure(
    *, runtime: RuntimeLifecycle, failures: tuple[str, ...], cancelled: bool
) -> None:
    memory = MagicMock(spec=MemoryInterface)
    scenario_service = MagicMock(spec=ScenarioRunService)
    order = MagicMock()
    with (
        patch.object(CentralMemory, "_memory_instance", memory),
        patch.object(lifecycle_module, "peek_scenario_run_service", return_value=scenario_service),
        patch.object(lifecycle_module, "close_services_async", new_callable=AsyncMock) as close_services,
    ):
        order.attach_mock(scenario_service.shutdown_async, "scenarios")
        order.attach_mock(close_services, "services")
        order.attach_mock(memory.dispose_engine_async, "memory")
        errors = tuple(asyncio.CancelledError(name) if cancelled else RuntimeError(name) for name in failures)
        for name, error in zip(failures, errors, strict=True):
            if name in {"scenarios", "memory"}:
                error.add_note(f"Existing {name} note.")
            getattr(order, name).side_effect = error
        if len(errors) == 1:
            with pytest.raises(type(errors[0])) as single_error:
                await runtime.shutdown_async()
            assert single_error.value is errors[0]
        elif errors:
            with pytest.raises(BaseExceptionGroup) as caught:
                await runtime.shutdown_async()
            assert caught.value.exceptions == errors
        else:
            await runtime.shutdown_async()

    assert order.mock_calls == [call.scenarios(), call.services(), call.memory()]
    expected_notes = {
        "scenarios": "Runtime shutdown phase: scenario service shutdown.",
        "memory": "Runtime shutdown phase: memory disposal.",
    }
    for name, error in zip(failures, errors, strict=True):
        expected = [f"Existing {name} note.", expected_notes[name]] if name in expected_notes else None
        assert getattr(error, "__notes__", None) == expected


@pytest.mark.parametrize("scenario_fails", [False, True])
async def test_shutdown_mixed_close_group_still_disposes_memory_and_reports_errors_async(
    *, runtime: RuntimeLifecycle, scenario_fails: bool
) -> None:
    memory = MagicMock(spec=MemoryInterface)
    scenario_service = MagicMock(spec=ScenarioRunService)
    scenario_error = RuntimeError("scenario shutdown failed")
    if scenario_fails:
        scenario_service.shutdown_async.side_effect = scenario_error
    close_error = BaseExceptionGroup(
        "Backend service closure failed.", [asyncio.CancelledError("cached close"), RuntimeError("analytics close")]
    )
    with (
        patch.object(CentralMemory, "_memory_instance", memory),
        patch.object(lifecycle_module, "peek_scenario_run_service", return_value=scenario_service),
        patch.object(lifecycle_module, "close_services_async", AsyncMock(side_effect=close_error)),
        pytest.raises(BaseExceptionGroup) as caught,
    ):
        await runtime.shutdown_async()

    if scenario_fails:
        assert caught.value.exceptions == (scenario_error, close_error)
    else:
        assert caught.value is close_error
    memory.dispose_engine_async.assert_awaited_once()


async def test_apply_mixed_close_group_requires_restart_and_propagates_cancellation_async(
    runtime: RuntimeLifecycle,
) -> None:
    close_error = BaseExceptionGroup(
        "Backend service closure failed.", [asyncio.CancelledError("cached close"), RuntimeError("analytics close")]
    )
    with (
        patch.object(lifecycle_module, "close_services_async", AsyncMock(side_effect=close_error)),
        pytest.raises(BaseExceptionGroup) as caught,
    ):
        await apply_async(runtime)

    assert caught.value is close_error
    assert runtime.state == "restart-required"
    assert runtime.outcome == "restart-required"
    config = await runtime._load_async()
    config.apply_prepared_reinitialization_async.assert_not_awaited()


async def test_apply_close_group_without_cancellation_requires_restart_without_raising_async(
    runtime: RuntimeLifecycle,
) -> None:
    close_error = ExceptionGroup(
        "Backend service closure failed.", [RuntimeError("cached close"), RuntimeError("analytics close")]
    )
    with patch.object(lifecycle_module, "close_services_async", AsyncMock(side_effect=close_error)):
        await apply_async(runtime)

    assert runtime.state == "restart-required"
    assert runtime.outcome == "restart-required"


async def test_shutdown_repeated_failure_preserves_original_error_async(runtime: RuntimeLifecycle) -> None:
    failure = RuntimeError("service shutdown failed")
    lifecycle_module.close_services_async.side_effect = failure

    for _ in range(2):
        with pytest.raises(RuntimeError, match="service shutdown failed") as caught:
            await runtime.shutdown_async()
        assert caught.value is failure
        assert runtime.is_stopping
        lifecycle_module.close_services_async.assert_awaited_once()


async def test_success_preflights_then_replaces_idle_runtime(runtime: RuntimeLifecycle) -> None:
    await apply_async(runtime)
    assert runtime.state == "ready"
    assert runtime.generation != "original"
    config = await runtime._load_async()
    config.preflight_reinitialization_async.assert_awaited_once_with(environment_values={"NEW_VALUE": "new"})
    lifecycle_module.close_services_async.assert_awaited_once()
    config.apply_prepared_reinitialization_async.assert_awaited_once()
    assert runtime.version == (await runtime.source.read_with_version_async())[1]


async def test_startup_publishes_default_operation_without_creating_it_async(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("memory_db_type: in_memory\noperation: ' op_trash_panda '\n", encoding="utf-8")
    source = ConfigurationFileService(config_file_value=str(config_path))
    app = FastAPI()
    lifecycle = RuntimeLifecycle(app=app, source=source)
    config = ConfigurationLoader(
        memory_db_type="in_memory", env_files=[], operator="roakey", operation=" op_trash_panda "
    )
    memory = MagicMock(spec=MemoryInterface)

    with (
        patch.object(lifecycle, "_load_async", AsyncMock(return_value=config)),
        patch.object(lifecycle, "_management_async", AsyncMock()),
        patch.object(config, "initialize_pyrit_async", AsyncMock()),
        patch.object(lifecycle_module, "get_scenario_run_service", return_value=MagicMock(spec=ScenarioRunService)),
        patch.object(CentralMemory, "_memory_instance", memory),
    ):
        await lifecycle.startup_async()

    assert lifecycle.state == "ready"
    assert app.state.default_operation == "op_trash_panda"
    assert app.state.default_labels == {"operator": "roakey"}
    memory.add_operation_async.assert_not_called()


async def test_live_apply_publishes_default_operation_without_creating_it_async(runtime: RuntimeLifecycle) -> None:
    config = await runtime._load_async()
    config.operation = "configured_operation"
    memory = MagicMock(spec=MemoryInterface)

    with patch.object(CentralMemory, "_memory_instance", memory):
        await apply_async(runtime)

    assert runtime.app.state.default_operation == "configured_operation"
    assert "operation" not in runtime.app.state.default_labels
    memory.add_operation_async.assert_not_called()


async def test_saved_opt_in_is_required(runtime: RuntimeLifecycle) -> None:
    config = await runtime._load_async()
    config.enable_live_reinitialization = False
    await apply_async(runtime)
    assert runtime.outcome == "unsupported"
    assert runtime.state == "ready"
    config.preflight_reinitialization_async.assert_not_awaited()
    lifecycle_module.close_services_async.assert_not_awaited()


async def test_stale_version_and_invalid_preflight_do_not_mutate(runtime: RuntimeLifecycle) -> None:
    runtime.begin_apply(version="old")
    assert runtime.apply_task is not None
    await runtime.apply_task
    assert runtime.outcome == "version-conflict"
    with patch.object(runtime, "_load_async", AsyncMock(side_effect=ValueError("secret"))):
        await apply_async(runtime)
    assert runtime.outcome == "invalid-configuration"
    assert runtime.state == "ready"
    assert "secret" not in runtime.message
    lifecycle_module.close_services_async.assert_not_awaited()


async def test_active_work_rejects_apply_without_stopping_or_mutating(runtime: RuntimeLifecycle) -> None:
    service = MagicMock()
    service.has_active_work.return_value = True
    with patch.object(lifecycle_module, "peek_scenario_run_service", return_value=service):
        await apply_async(runtime)
    assert runtime.outcome == "busy"
    assert runtime.state == "ready"
    lifecycle_module.close_services_async.assert_not_awaited()
    assert not hasattr(service, "request_stop") or not service.request_stop.called


async def test_active_suite_submission_rejects_apply_without_mutating(runtime: RuntimeLifecycle) -> None:
    """Test process-local suite coordination participates in the idle barrier."""
    service = MagicMock()
    service.has_active_work.return_value = True
    with patch.object(lifecycle_module, "peek_scenario_suite_execution_service", return_value=service):
        await apply_async(runtime)

    assert runtime.outcome == "busy"
    assert runtime.state == "ready"
    lifecycle_module.close_services_async.assert_not_awaited()


async def test_active_prompt_generation_rejects_apply_without_mutating(runtime: RuntimeLifecycle) -> None:
    service = MagicMock(spec=PromptGenerationService)
    service.has_active_work.return_value = True
    with patch.object(lifecycle_module, "peek_prompt_generation_service", return_value=service):
        await apply_async(runtime)

    assert runtime.outcome == "busy"
    assert runtime.state == "ready"
    lifecycle_module.close_services_async.assert_not_awaited()


async def test_active_agent_turn_rejects_apply_without_mutating(runtime: RuntimeLifecycle) -> None:
    with patch.object(lifecycle_module, "has_active_agent_turns", return_value=True):
        await apply_async(runtime)

    assert runtime.outcome == "busy"
    assert runtime.state == "ready"
    lifecycle_module.close_services_async.assert_not_awaited()


@pytest.mark.parametrize("count", [1, 3])
async def test_admitted_manual_send_blocks_reinitialization_without_an_http_request_async(
    runtime: RuntimeLifecycle,
    count: int,
) -> None:
    get_manual_send_scheduler.cache_clear()
    try:
        scheduler = get_manual_send_scheduler()
        with ExitStack() as reservations:
            source = reservations.enter_context(ExitStack())
            source.enter_context(scheduler.reserve(conversation_id="accepted-send"))
            for index in range(count - 1):
                reservations.enter_context(scheduler.reserve(conversation_id=f"copy-{index}"))
            assert not runtime.operations
            await apply_async(runtime)
            assert runtime.outcome == "busy"
            assert runtime.generation == "original"
            lifecycle_module.close_services_async.assert_not_awaited()
            if count > 1:
                source.close()
                await apply_async(runtime)
                assert runtime.outcome == "busy"
                assert runtime.generation == "original"
        await apply_async(runtime)
        assert runtime.generation != "original"
    finally:
        get_manual_send_scheduler.cache_clear()


async def test_second_idle_check_closes_admission_race(runtime: RuntimeLifecycle) -> None:
    with patch.object(runtime, "_has_active_work", side_effect=[False, True]):
        await apply_async(runtime)
    assert runtime.outcome == "busy"
    assert runtime.state == "ready"
    lifecycle_module.close_services_async.assert_not_awaited()


async def test_mutation_failure_requires_restart_and_cannot_retry(runtime: RuntimeLifecycle) -> None:
    config = await runtime._load_async()
    config.apply_prepared_reinitialization_async.side_effect = ValueError("credential=secret")
    await apply_async(runtime)
    assert runtime.state == "restart-required"
    assert runtime.outcome == "restart-required"
    assert "secret" not in runtime.message
    _, version = await runtime.source.read_with_version_async()
    assert runtime.begin_apply(version=version).outcome == "restart-required"


async def test_apply_survives_client_and_concurrent_apply_is_busy(runtime: RuntimeLifecycle) -> None:
    entered, release = asyncio.Event(), asyncio.Event()
    config = await runtime._load_async()

    async def initialize_async(**kwargs: object) -> None:
        entered.set()
        await release.wait()

    config.apply_prepared_reinitialization_async.side_effect = initialize_async
    _, version = await runtime.source.read_with_version_async()
    runtime.begin_apply(version=version)
    await entered.wait()
    assert runtime.begin_apply(version=version).outcome == "busy"
    assert runtime.state == "initializing"
    release.set()
    assert runtime.apply_task is not None
    await runtime.apply_task
    assert runtime.state == "ready"


async def test_disconnected_send_remains_owned_and_blocks_apply(runtime: RuntimeLifecycle) -> None:
    entered, release, persisted = asyncio.Event(), asyncio.Event(), asyncio.Event()

    @runtime.app.post("/api/attacks/id/messages")
    async def send_async() -> dict[str, bool]:
        entered.set()
        await release.wait()
        persisted.set()
        return {"stored": True}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
        request = asyncio.create_task(client.post("/api/attacks/id/messages"))
        await entered.wait()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert len(runtime.operations) == 1
        await apply_async(runtime)
        assert runtime.outcome == "busy"
        assert runtime.state == "ready"
        release.set()
        await persisted.wait()
        await asyncio.gather(*runtime.operations)
        await apply_async(runtime)
        assert runtime.state == "ready"


async def test_background_estimates_reject_apply(runtime: RuntimeLifecycle) -> None:
    with patch.object(lifecycle_module, "outstanding_estimates", return_value=2):
        await apply_async(runtime)
    assert runtime.state == "ready"
    assert runtime.outcome == "busy"
    lifecycle_module.close_services_async.assert_not_awaited()


async def test_http_disconnect_retains_scenario_launch_async(runtime: RuntimeLifecycle) -> None:
    """HTTP cancellation leaves the middleware-owned service waiter alive."""
    memory = MagicMock(spec=MemoryInterface)
    record = make_scenario_result(attack_results={}, scenario_run_state=ScenarioRunState.CREATED)
    memory.get_scenario_results_async.return_value = [record]
    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        service = ScenarioRunService()
    runner = MagicMock(spec=ScenarioRunner)
    runner.scenario_result_id = str(record.id)
    runner.active_atomic_group_ids = set()
    entered, release, executed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def prepare_async(*, request: RunScenarioRequest) -> _PreparedRun:
        entered.set()
        await release.wait()
        return _PreparedRun(runner=runner)

    async def run_async() -> None:
        executed.set()
        record.scenario_run_state = ScenarioRunState.COMPLETED

    runner.run_async = AsyncMock(side_effect=run_async)

    @runtime.app.post("/api/scenarios/runs")
    async def launch_async(request: RunScenarioRequest) -> dict[str, str]:
        result = await service.start_run_async(request=request)
        return {"scenario_result_id": result.scenario_result_id}

    with (
        patch.object(service, "_prepare_run_async", side_effect=prepare_async),
        patch.object(lifecycle_module, "peek_scenario_run_service", return_value=service),
    ):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
            request = asyncio.create_task(
                client.post("/api/scenarios/runs", json={"scenario_name": "test", "target_name": "test"})
            )
            try:
                await wait_for_event_async(event=entered, tasks=[request])
                request.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await wait_for_completion_async(future=request)
                assert runtime.operations
                assert service.has_active_work()
                assert not service._abandoned_prepare_tasks
                await apply_async(runtime)
                assert runtime.outcome == "busy"
                release.set()
                await asyncio.wait_for(asyncio.gather(*runtime.operations), TEST_WATCHDOG_SECONDS)
                await asyncio.wait_for(executed.wait(), TEST_WATCHDOG_SECONDS)
                runner.run_async.assert_awaited_once()
                assert not service._abandoned_prepare_tasks
            finally:
                release.set()
                await settle_tasks_async(request, *runtime.operations)
                await asyncio.wait_for(service.shutdown_async(), TEST_WATCHDOG_SECONDS)


@pytest.mark.parametrize("phase", ["preparation", "cleanup"])
@pytest.mark.parametrize("cleanup_fails", [False, True])
@pytest.mark.parametrize("cancel_shutdown", [False, True])
async def test_runtime_retains_abandoned_preparation_until_memory_shutdown_async(
    *, runtime: RuntimeLifecycle, phase: str, cleanup_fails: bool, cancel_shutdown: bool
) -> None:
    memory = MagicMock(spec=MemoryInterface)
    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        service = ScenarioRunService()
    runner = MagicMock(spec=ScenarioRunner)
    runner.scenario_result_id = "abandoned"
    entered, release, cleanup_entered, cleanup_release, stopped = (asyncio.Event() for _ in range(5))
    order: list[str] = []
    original_stop = service.stop_admission

    def stop() -> None:
        original_stop()
        stopped.set()

    async def prepare_async(*, request: RunScenarioRequest) -> _PreparedRun:
        entered.set()
        await release.wait()
        order.append("prepared")
        return _PreparedRun(runner=runner)

    async def cleanup_async(**kwargs: object) -> bool:
        assert kwargs["expected_states"] == {
            ScenarioRunState.CREATED,
            ScenarioRunState.IN_PROGRESS,
            ScenarioRunState.QUEUED,
        }
        cleanup_entered.set()
        await cleanup_release.wait()
        order.append("cleaned")
        if cleanup_fails:
            raise RuntimeError("cleanup persistence failed")
        return True

    async def dispose_async() -> None:
        assert not service.has_active_work()
        order.append("memory-closed")

    memory.try_update_scenario_run_state_async.side_effect = cleanup_async
    memory.dispose_engine_async.side_effect = dispose_async
    with (
        patch.object(service, "_prepare_run_async", side_effect=prepare_async) as prepare,
        patch.object(service, "stop_admission", side_effect=stop),
        patch.object(lifecycle_module, "peek_scenario_run_service", return_value=service),
        patch.object(CentralMemory, "_memory_instance", memory),
        patch.object(CentralMemory, "get_memory_instance", return_value=memory),
    ):
        start = asyncio.create_task(
            service.start_run_async(request=RunScenarioRequest(scenario_name="test", target_name="test"))
        )
        shutdown: asyncio.Task[None] | None = None
        try:
            await wait_for_event_async(event=entered, tasks=[start])
            await apply_async(runtime)
            assert runtime.outcome == "busy"
            start.cancel()
            with pytest.raises(asyncio.CancelledError):
                await wait_for_completion_async(future=start)
            if phase == "cleanup":
                release.set()
                await asyncio.wait_for(cleanup_entered.wait(), TEST_WATCHDOG_SECONDS)
            await apply_async(runtime)
            assert runtime.outcome == "busy"
            lifecycle_module.close_services_async.assert_not_awaited()
            shutdown = asyncio.create_task(runtime.shutdown_async())
            await wait_for_event_async(event=stopped, tasks=[shutdown])
            assert service._stopping
            assert not shutdown.done()
            memory.dispose_engine_async.assert_not_awaited()
            with pytest.raises(RuntimeError, match="scheduling is stopping"):
                await service.start_run_async(request=RunScenarioRequest(scenario_name="test", target_name="test"))
            prepare.assert_awaited_once()
            if cancel_shutdown:
                shutdown.cancel()
                barrier = asyncio.Event()
                asyncio.get_running_loop().call_soon(barrier.set)
                await asyncio.wait_for(barrier.wait(), TEST_WATCHDOG_SECONDS)
                assert not shutdown.done()
                assert all(task.cancelling() == 0 for task in service._preparations)
            release.set()
            await asyncio.wait_for(cleanup_entered.wait(), TEST_WATCHDOG_SECONDS)
            assert not shutdown.done()
            memory.dispose_engine_async.assert_not_awaited()
            cleanup_release.set()
            if cleanup_fails:
                with pytest.raises(ExceptionGroup, match="shutdown transitions") as error:
                    await wait_for_completion_async(future=shutdown)
                assert str(error.value.exceptions[0]) == "cleanup persistence failed"
            elif cancel_shutdown:
                with pytest.raises(asyncio.CancelledError):
                    await wait_for_completion_async(future=shutdown)
            else:
                await wait_for_completion_async(future=shutdown)
            assert order == ["prepared", "cleaned", "memory-closed"]
            runner.run_async.assert_not_called()
        finally:
            release.set()
            cleanup_release.set()
            await settle_tasks_async(start, *([shutdown] if shutdown else []))


async def test_apply_denies_writes_but_allows_repair_reads(runtime: RuntimeLifecycle) -> None:
    async with runtime.edit_lock:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
            assert (await client.put("/api/config", json={})).status_code == 503
            assert (await client.get("/api/config")).status_code == 200
            assert runtime.begin_apply(version="v").outcome == "busy"


async def test_non_admin_apply_and_status_remain_denied(runtime: RuntimeLifecycle) -> None:
    runtime.app.dependency_overrides.clear()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
        assert (await client.get("/api/config/runtime")).status_code == 403
        assert (await client.post("/api/config/runtime/apply", json={"version": "v"})).status_code == 403


@pytest.mark.parametrize(
    "worker_setting",
    ["WEB_CONCURRENCY", "UVICORN_WORKERS", "PYRIT_API_WORKERS", "PYRIT_REPLICAS"],
)
def test_multiple_workers_disable_apply(worker_setting: str) -> None:
    with patch.dict(os.environ, {worker_setting: "2"}, clear=True):
        service = RuntimeLifecycle(app=FastAPI(), source=ConfigurationFileService(config_file_value=None))
    assert not service.topology_supported


async def test_management_publishes_target_upload_directory(tmp_path: Path) -> None:
    app = FastAPI()
    with patch.dict(os.environ, {}, clear=True):
        service = RuntimeLifecycle(app=app, source=ConfigurationFileService(config_file_value=None))
    config = ConfigurationLoader(
        memory_db_type="in_memory",
        env_files=[],
        target_upload_directory=str(tmp_path),
        registry_recipes_source=str(tmp_path / "recipes"),
        server_credentials=[{"name": "contoso", "env_var": "CONTOSO_KEY", "endpoint": "https://api.contoso.com/v1"}],
    )

    await service._management_async(config)

    assert app.state.target_upload_directory == str(tmp_path)
    assert app.state.registry_recipes_source == str(tmp_path / "recipes")
    assert app.state.server_credentials == [
        ServerCredential(name="contoso", env_var="CONTOSO_KEY", endpoint="https://api.contoso.com/v1")
    ]


async def test_invalid_cold_configuration_requires_restart_but_retains_raw_repair(tmp_path: Path) -> None:
    path = tmp_path / "broken.yaml"
    path.write_text("broken: [", encoding="utf-8")
    source = ConfigurationFileService(config_file_value=str(path))
    app = FastAPI()
    service = RuntimeLifecycle(app=app, source=source)
    await service.startup_async()
    assert service.state == "restart-required"
    assert not app.state.allow_custom_initializers
    assert app.state.target_upload_directory is None
    assert app.state.registry_recipes_source is None
    assert app.state.server_credentials == []
    assert app.state.environment_file_service is None
    content, version = await source.read_with_version_async()
    assert content == "broken: ["
    await source.update_async("memory_db_type: in_memory\n", expected_version=version)
    assert "in_memory" in await source.read_async()


def test_authorization_policy_does_not_change_with_environment(runtime: RuntimeLifecycle) -> None:
    runtime.app.state.authentication_policy = AuthenticationPolicy(mode="local")
    request = Request({"type": "http", "app": runtime.app})
    with patch.dict(os.environ, {"PYRIT_ALLOW_UNAUTHENTICATED_ADMIN": "true"}):
        with pytest.raises(Exception) as error:
            require_admin(request)
    assert error.value.status_code == 403


@pytest.mark.parametrize("path", ["/api/attacks/id/messages", "/api/config/audit-write"])
@pytest.mark.parametrize("cancel_shutdown", [False, True])
@pytest.mark.parametrize("child_fails", [False, True])
async def test_shutdown_drains_disconnected_requests_before_closing_async(
    *, runtime: RuntimeLifecycle, path: str, cancel_shutdown: bool, child_fails: bool
) -> None:
    entered, shutdown_entered = asyncio.Event(), asyncio.Event()
    release = Event()
    events: list[str] = []
    failure = ValueError("retained request failed")

    @runtime.app.post(path)
    async def retained_write_async() -> dict[str, bool]:
        entered.set()
        assert await asyncio.to_thread(release.wait, TEST_WATCHDOG_SECONDS)
        events.append("request-settled")
        if child_fails:
            raise failure
        return {"stored": True}

    async def close_async() -> None:
        assert not runtime.operations and not runtime.management_operations
        events.append("resources-closed")

    async def shutdown_async() -> None:
        shutdown_entered.set()
        await runtime.shutdown_async()

    lifecycle_module.close_services_async.side_effect = close_async
    children: list[asyncio.Task[None]] = []
    shutdown: asyncio.Task[None] | None = None
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
        request = asyncio.create_task(client.post(path))
        try:
            await asyncio.wait_for(entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            children = list(runtime.operations | runtime.management_operations)
            assert len(children) == 1
            shutdown = asyncio.create_task(shutdown_async())
            await asyncio.wait_for(shutdown_entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
            lifecycle_module.close_services_async.assert_not_awaited()
            assert not shutdown.done()
            assert runtime.state == "ready"
            assert runtime.status().state == "stopping"
            readiness = await client.get("/api/runtime")
            assert readiness.status_code == 200
            assert readiness.json() == {
                "ready": False,
                "state": "stopping",
                "generation": "original",
                "restore_failures": 0,
            }
            liveness = await client.get("/api/health")
            assert liveness.status_code == 200
            assert liveness.json()["status"] == "healthy"
            assert (await client.post(path)).status_code == 503
            assert (await client.get("/api/config")).status_code == 503
            assert runtime.begin_apply(version="ignored").outcome == "stopping"
            assert runtime.apply_task is None
            if cancel_shutdown:
                for _ in range(2):
                    shutdown.cancel()
                    barrier = asyncio.Event()
                    asyncio.get_running_loop().call_soon(barrier.set)
                    await asyncio.wait_for(barrier.wait(), timeout=TEST_WATCHDOG_SECONDS)
                    assert not shutdown.done()
                    assert children[0].cancelling() == 0
                    lifecycle_module.close_services_async.assert_not_awaited()
            release.set()
            if child_fails:
                with pytest.raises(ValueError, match="retained request failed") as error:
                    await asyncio.wait_for(shutdown, timeout=TEST_WATCHDOG_SECONDS)
                assert error.value is failure
            elif cancel_shutdown:
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(shutdown, timeout=TEST_WATCHDOG_SECONDS)
            else:
                await asyncio.wait_for(shutdown, timeout=TEST_WATCHDOG_SECONDS)
            assert events == ["request-settled", "resources-closed"]
            assert all(task.done() for task in children)
            assert not runtime.operations and not runtime.management_operations
            lifecycle_module.close_services_async.assert_awaited_once()
            if not child_fails:
                await runtime.shutdown_async()
                lifecycle_module.close_services_async.assert_awaited_once()
        finally:
            release.set()
            await settle_tasks_async(request, *children, *([shutdown] if shutdown else []))


async def test_shutdown_preserves_request_and_close_failures_async(runtime: RuntimeLifecycle) -> None:
    entered, release, shutdown_entered = asyncio.Event(), asyncio.Event(), asyncio.Event()
    request_error, close_error = ValueError("request cause"), RuntimeError("close cause")

    @runtime.app.post("/api/attacks/id/messages")
    async def failed_write_async() -> None:
        entered.set()
        await release.wait()
        raise request_error

    async def shutdown_async() -> None:
        shutdown_entered.set()
        await runtime.shutdown_async()

    lifecycle_module.close_services_async.side_effect = close_error
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
        request = asyncio.create_task(client.post("/api/attacks/id/messages"))
        shutdown: asyncio.Task[None] | None = None
        children: list[asyncio.Task[None]] = []
        try:
            await wait_for_event_async(event=entered, tasks=[request])
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            children = list(runtime.operations)
            shutdown = asyncio.create_task(shutdown_async())
            await wait_for_event_async(event=shutdown_entered, tasks=[shutdown])
            release.set()
            with pytest.raises(BaseExceptionGroup) as error:
                await wait_for_completion_async(future=shutdown)
            assert error.value.exceptions == (request_error, close_error)
            lifecycle_module.close_services_async.assert_awaited_once()
        finally:
            release.set()
            await settle_tasks_async(request, *children, *([shutdown] if shutdown else []))


async def test_shutdown_drains_sibling_after_request_failure_async(runtime: RuntimeLifecycle) -> None:
    entered = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]
    shutdown_entered, failed = asyncio.Event(), asyncio.Event()
    failure = ValueError("first request failed")

    @runtime.app.post("/api/attacks/id/messages/{index}")
    async def write_async(index: int) -> None:
        entered[index].set()
        await release[index].wait()
        if index == 0:
            raise failure

    async def shutdown_async() -> None:
        shutdown_entered.set()
        await runtime.shutdown_async()

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
        requests = [asyncio.create_task(client.post(f"/api/attacks/id/messages/{index}")) for index in range(2)]
        shutdown: asyncio.Task[None] | None = None
        children: list[asyncio.Task[None]] = []
        try:
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered)), timeout=TEST_WATCHDOG_SECONDS)
            children = list(runtime.operations)
            assert len(children) == 2
            for task in children:
                task.add_done_callback(lambda _: failed.set())
            for request in requests:
                request.cancel()
            await asyncio.gather(*requests, return_exceptions=True)
            shutdown = asyncio.create_task(shutdown_async())
            await wait_for_event_async(event=shutdown_entered, tasks=[shutdown])
            release[0].set()
            await asyncio.wait_for(failed.wait(), timeout=TEST_WATCHDOG_SECONDS)
            assert not shutdown.done()
            assert len(runtime.operations) == 1
            lifecycle_module.close_services_async.assert_not_awaited()
            release[1].set()
            with pytest.raises(ValueError, match="first request failed") as error:
                await wait_for_completion_async(future=shutdown)
            assert error.value is failure
            assert all(task.done() for task in children)
            lifecycle_module.close_services_async.assert_awaited_once()
        finally:
            for event in release:
                event.set()
            await settle_tasks_async(*requests, *children, *([shutdown] if shutdown else []))


async def test_shutdown_keeps_admission_closed_while_accepted_apply_finishes_async(runtime: RuntimeLifecycle) -> None:
    entered, release, shutdown_entered = asyncio.Event(), asyncio.Event(), asyncio.Event()
    request_entered, release_request = asyncio.Event(), asyncio.Event()
    config = await runtime._load_async()

    @runtime.app.get("/api/config/draining")
    async def retained_read_async() -> None:
        request_entered.set()
        await release_request.wait()

    async def initialize_async(**kwargs: object) -> None:
        entered.set()
        await release.wait()

    async def shutdown_async() -> None:
        shutdown_entered.set()
        await runtime.shutdown_async()

    config.apply_prepared_reinitialization_async.side_effect = initialize_async
    _, version = await runtime.source.read_with_version_async()
    runtime.begin_apply(version=version)
    shutdown: asyncio.Task[None] | None = None
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
        request = asyncio.create_task(client.get("/api/config/draining"))
        try:
            await asyncio.wait_for(entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
            await wait_for_event_async(event=request_entered, tasks=[request])
            shutdown = asyncio.create_task(shutdown_async())
            await wait_for_event_async(event=shutdown_entered, tasks=[shutdown])
            assert runtime.state == "initializing"
            assert runtime.status().state == "stopping"
            assert runtime.begin_apply(version=version).outcome == "stopping"
            assert (await client.post("/api/config/runtime/apply", json={"version": version})).status_code == 503
            lifecycle_module.close_services_async.assert_awaited_once()
            release.set()
            assert runtime.apply_task is not None
            await wait_for_completion_async(future=runtime.apply_task)
            assert runtime.state == "ready"
            assert runtime.generation != "original"
            assert not shutdown.done()
            assert runtime.status().state == "stopping"
            readiness = await client.get("/api/runtime")
            assert readiness.status_code == 200
            assert readiness.json() == {
                "ready": False,
                "state": "stopping",
                "generation": runtime.generation,
                "restore_failures": 0,
            }
            assert (await client.get("/api/config")).status_code == 503
            release_request.set()
            await wait_for_completion_async(future=shutdown)
            assert runtime.status().state == "stopping"
            assert lifecycle_module.close_services_async.await_count == 2
        finally:
            release.set()
            release_request.set()
            await asyncio.gather(
                request,
                *([runtime.apply_task] if runtime.apply_task else []),
                *([shutdown] if shutdown else []),
                return_exceptions=True,
            )


async def test_shutdown_cancellation_before_entry_and_during_close_async(runtime: RuntimeLifecycle) -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    async def close_async() -> None:
        entered.set()
        await release.wait()

    lifecycle_module.close_services_async.side_effect = close_async
    cancelled = asyncio.create_task(runtime.shutdown_async())
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    assert not runtime.is_stopping
    shutdown = asyncio.create_task(runtime.shutdown_async())
    try:
        await wait_for_event_async(event=entered, tasks=[shutdown])
        for _ in range(2):
            shutdown.cancel()
            barrier = asyncio.Event()
            asyncio.get_running_loop().call_soon(barrier.set)
            await asyncio.wait_for(barrier.wait(), timeout=TEST_WATCHDOG_SECONDS)
            assert not shutdown.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await wait_for_completion_async(future=shutdown)
        await runtime.shutdown_async()
        lifecycle_module.close_services_async.assert_awaited_once()
    finally:
        release.set()
        await settle_tasks_async(shutdown)


def _save_recipe(root: Path, *, kind: str, name: str, document: dict[str, object]) -> Path:
    folder = root / kind
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


async def _start_with_recipes_async(
    runtime: RuntimeLifecycle,
    *,
    recipes: Path,
    initialize: Callable[..., object] | None = None,
    server_credentials: list[ServerCredential] | None = None,
) -> None:
    config = await runtime._load_async()
    config.registry_recipes_source = str(recipes)
    config.server_credentials = server_credentials or []
    with (
        patch.object(config, "initialize_pyrit_async", AsyncMock(side_effect=initialize)),
        patch.object(lifecycle_module, "get_scenario_run_service", return_value=MagicMock(spec=ScenarioRunService)),
    ):
        await runtime.startup_async()


@pytest.fixture
def startup_chat() -> Generator[OpenAIChatTarget, None, None]:
    TargetRegistry.reset_registry_singleton()
    ConverterRegistry.reset_registry_singleton()
    yield OpenAIChatTarget(
        endpoint="https://startup.openai.azure.com/openai/v1", model_name="gpt-4o", auth_mode="identity"
    )
    TargetRegistry.reset_registry_singleton()
    ConverterRegistry.reset_registry_singleton()


def _save_converter_using_startup_chat(recipes: Path) -> None:
    _save_recipe(
        recipes,
        kind="converters",
        name="formal",
        document={
            "class_module": "pyrit.converter.tone_converter",
            "class_name": "ToneConverter",
            "params": {"converter_target": "startup_chat", "tone": "formal"},
        },
    )


@pytest.mark.usefixtures("patch_central_database")
async def test_startup_restores_an_entry_that_uses_a_startup_target_async(
    runtime: RuntimeLifecycle, tmp_path: Path, startup_chat: OpenAIChatTarget
) -> None:
    recipes = tmp_path / "recipes"
    _save_converter_using_startup_chat(recipes)
    targets = TargetRegistry.get_registry_singleton()

    await _start_with_recipes_async(
        runtime, recipes=recipes, initialize=lambda **_: targets.instances.register(startup_chat, name="startup_chat")
    )

    assert (runtime.state, runtime.outcome) == ("ready", "success")
    converter = ConverterRegistry.get_registry_singleton().instances.get("formal")
    assert converter is not None
    assert converter._converter_target is startup_chat


async def _finish_background_initializers_async() -> None:
    jobs = background_initializers.get_initializer_jobs()
    for key in jobs.active_keys():
        await jobs.wait_async(key)


async def test_closing_services_stops_background_initializers_async() -> None:
    started, stopped = asyncio.Event(), asyncio.Event()

    class SlowInitializer(PyRITInitializer):
        async def initialize_async(self) -> None:
            try:
                started.set()
                await asyncio.Event().wait()
            finally:
                stopped.set()

    background_initializers.start_background_initializers([SlowInitializer()])
    await started.wait()

    await close_services_async()

    assert stopped.is_set()
    assert not background_initializers.get_initializer_jobs().has_active_work()


async def _detect_target_capabilities_async(*others: PyRITInitializer, background: bool) -> None:
    """Run the detection initializer as setup does, listed after ``others``."""
    # Setup gets initializers from the registry, which loads their files as separate modules.
    initializer = InitializerRegistry.get_registry_singleton().create_instance("detect_target_capabilities")
    initializer.background = background
    await _execute_initializers_async(initializers=[*others, initializer], raise_on_initializer_error=True)


@pytest.fixture
def contoso_credentials(monkeypatch: pytest.MonkeyPatch) -> list[ServerCredential]:
    monkeypatch.setenv("CONTOSO_TEST_KEY", "listed-key")
    return [ServerCredential(name="contoso", env_var="CONTOSO_TEST_KEY", endpoint="https://api.contoso.com/v1")]


def _save_chat_target(recipes: Path) -> None:
    document = {
        "class_module": OpenAIChatTarget.__module__,
        "class_name": "OpenAIChatTarget",
        "params": {"endpoint": "https://api.contoso.com/v1", "model_name": "gpt-4o", "headers": "{}"},
        "server_credential": "contoso",
    }
    _save_recipe(recipes, kind="targets", name="saved_chat", document=document)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("background", [True, False])
@pytest.mark.parametrize("restores", [True, False])
async def test_startup_detects_capabilities_only_after_saved_targets_are_restored_async(
    runtime: RuntimeLifecycle,
    tmp_path: Path,
    startup_chat: OpenAIChatTarget,
    contoso_credentials: list[ServerCredential],
    restores: bool,
    background: bool,
) -> None:
    recipes = tmp_path / "recipes"
    _save_chat_target(recipes)
    if not restores:
        _save_converter_using_startup_chat(recipes)
    targets = TargetRegistry.get_registry_singleton()
    runtime.state = "starting"
    states: list[str] = []

    async def initialize_async(**_: object) -> None:
        await _detect_target_capabilities_async(background=background)
        if restores:
            targets.instances.register(startup_chat, name="startup_chat")

    async def discover_async(**_: object) -> TargetCapabilities:
        states.append(runtime.state)
        return startup_chat.capabilities

    discover = AsyncMock(side_effect=discover_async)
    with patch("pyrit.prompt_target.discover_target_capabilities_async", discover):
        await _start_with_recipes_async(
            runtime, recipes=recipes, initialize=initialize_async, server_credentials=contoso_credentials
        )
        assert runtime.state == ("ready" if restores else "failed"), runtime.message
        await _finish_background_initializers_async()

    checked = [call.kwargs["target"] for call in discover.await_args_list]
    assert checked == ([targets.instances.get("saved_chat"), startup_chat] if restores else [])
    # Startup is ready before it detects in the background, and only after a detection it waits for.
    assert set(states) == ({"ready" if background else "starting"} if restores else set())


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("background", [True, False])
async def test_apply_detects_the_new_registrys_targets_async(
    runtime: RuntimeLifecycle,
    tmp_path: Path,
    startup_chat: OpenAIChatTarget,
    contoso_credentials: list[ServerCredential],
    background: bool,
) -> None:
    async def reinitialize_async(**_: object) -> None:
        reset_setup_registries()
        await _detect_target_capabilities_async(background=background)
        TargetRegistry.get_registry_singleton().instances.register(startup_chat, name="startup_chat")

    recipes = tmp_path / "recipes"
    await _start_with_recipes_async(runtime, recipes=recipes, server_credentials=contoso_credentials)
    _save_chat_target(recipes)
    config = await runtime._load_async()
    config.apply_prepared_reinitialization_async.side_effect = reinitialize_async
    lifecycle_module.close_services_async.side_effect = _forget_registry_services_async
    states: list[str] = []

    async def discover_async(**_: object) -> TargetCapabilities:
        states.append(runtime.state)
        return startup_chat.capabilities

    discover = AsyncMock(side_effect=discover_async)
    with patch("pyrit.prompt_target.discover_target_capabilities_async", discover):
        await apply_async(runtime)
        assert (runtime.state, runtime.outcome) == ("ready", "success"), runtime.message
        await _finish_background_initializers_async()

    saved_chat = TargetRegistry.get_registry_singleton().instances.get("saved_chat")
    assert [call.kwargs["target"] for call in discover.await_args_list] == [saved_chat, startup_chat]
    # Like startup, an apply is ready before it detects in the background, and only after a detection it waits for.
    assert states == ["ready" if background else "initializing"] * 2


@pytest.mark.usefixtures("patch_central_database")
async def test_shutdown_stops_the_detection_that_an_apply_waits_for_async(
    runtime: RuntimeLifecycle, startup_chat: OpenAIChatTarget
) -> None:
    checking = asyncio.Event()

    async def reinitialize_async(**_: object) -> None:
        reset_setup_registries()
        await _detect_target_capabilities_async(background=False)
        TargetRegistry.get_registry_singleton().instances.register(startup_chat, name="startup_chat")

    async def discover_async(**_: object) -> TargetCapabilities:
        checking.set()
        await asyncio.Event().wait()
        return startup_chat.capabilities

    config = await runtime._load_async()
    config.apply_prepared_reinitialization_async.side_effect = reinitialize_async
    _, version = await runtime.source.read_with_version_async()
    with patch("pyrit.prompt_target.discover_target_capabilities_async", discover_async):
        runtime.begin_apply(version=version)
        assert runtime.apply_task is not None
        await wait_for_event_async(event=checking, tasks=[runtime.apply_task])
        shutdown = asyncio.create_task(runtime.shutdown_async())
        try:
            await wait_for_completion_async(future=shutdown)
        finally:
            runtime.apply_task.cancel()
            await settle_tasks_async(runtime.apply_task, shutdown)

    assert runtime.outcome == "success"
    # A detection that nothing stopped runs into its time limit and records that.
    assert startup_chat.capability_detection_error is None


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("attribute", "background"),
    [(None, True), (None, False), ("runs_last", True), ("runs_last", False), ("background", True)],
)
async def test_apply_starts_no_detection_once_shutdown_has_begun_async(
    runtime: RuntimeLifecycle, startup_chat: OpenAIChatTarget, attribute: str | None, background: bool
) -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    class SlowInitializer(PyRITInitializer):
        """Is still running, or checking its settings, when the shutdown begins."""

        async def initialize_async(self) -> None:
            entered.set()
            await release.wait()

        async def check_configuration_async(self) -> None:
            await self.initialize_async()

    slow = SlowInitializer()
    if attribute is not None:
        setattr(slow, attribute, True)

    async def reinitialize_async(**_: object) -> None:
        reset_setup_registries()
        TargetRegistry.get_registry_singleton().instances.register(startup_chat, name="startup_chat")
        await _detect_target_capabilities_async(slow, background=background)

    config = await runtime._load_async()
    config.apply_prepared_reinitialization_async.side_effect = reinitialize_async
    _, version = await runtime.source.read_with_version_async()
    discover = AsyncMock(return_value=startup_chat.capabilities)
    with patch("pyrit.prompt_target.discover_target_capabilities_async", discover):
        runtime.begin_apply(version=version)
        assert runtime.apply_task is not None
        await wait_for_event_async(event=entered, tasks=[runtime.apply_task])
        shutdown = asyncio.create_task(runtime.shutdown_async())
        await asyncio.sleep(0)
        assert runtime.is_stopping
        release.set()
        await wait_for_completion_async(future=shutdown)

    discover.assert_not_awaited()
    assert runtime.outcome == "success"


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("applies", [False, True])
async def test_targets_registered_by_an_initializer_that_runs_last_come_from_the_configuration_async(
    runtime: RuntimeLifecycle, tmp_path: Path, applies: bool
) -> None:
    class RegisterLast(PyRITInitializer):
        """Register a target after the other initializers."""

        runs_last = True

        async def initialize_async(self) -> None:
            TargetRegistry.get_registry_singleton().instances.register(TextTarget(), name="registered_last")

    async def initialize_async(**_: object) -> None:
        await _execute_initializers_async(initializers=[RegisterLast()], raise_on_initializer_error=True)

    if applies:
        config = await runtime._load_async()
        config.apply_prepared_reinitialization_async.side_effect = initialize_async
        await apply_async(runtime)
    else:
        await _start_with_recipes_async(runtime, recipes=tmp_path / "recipes", initialize=initialize_async)

    entry = TargetRegistry.get_registry_singleton().instances.get_entry("registered_last")
    assert entry is not None
    assert registry_entry_origin(entry.metadata) is RegistryEntryOrigin.CONFIGURATION


def test_configured_initializers_say_whether_they_run_in_the_background(runtime: RuntimeLifecycle) -> None:
    waits = {"name": "load_datasets", "background": False}
    runtime._publish(ConfigurationLoader(initializers=["target", "detect_target_capabilities", waits]))

    configured = runtime.app.state.configured_initializers
    assert [(item.initializer_name, item.background) for item in configured] == [
        ("target", False),
        ("detect_target_capabilities", True),
        ("load_datasets", False),
    ]


@pytest.mark.usefixtures("patch_central_database")
async def test_startup_marks_the_targets_its_scripts_register_but_not_saved_ones_async(
    runtime: RuntimeLifecycle, tmp_path: Path, startup_chat: OpenAIChatTarget
) -> None:
    recipes = tmp_path / "recipes"
    text_target = {"class_module": TextTarget.__module__, "class_name": "TextTarget", "params": {}}
    _save_recipe(recipes, kind="targets", name="saved_text", document=text_target)
    targets = TargetRegistry.get_registry_singleton()

    await _start_with_recipes_async(
        runtime, recipes=recipes, initialize=lambda **_: targets.instances.register(startup_chat, name="startup_chat")
    )

    assert (runtime.state, runtime.outcome) == ("ready", "success")
    startup_entry, saved_entry = targets.instances.get_entry("startup_chat"), targets.instances.get_entry("saved_text")
    assert startup_entry is not None and saved_entry is not None
    assert CONFIGURATION_ENTRY_METADATA_KEY in startup_entry.metadata
    assert CONFIGURATION_ENTRY_METADATA_KEY not in saved_entry.metadata


@pytest.mark.usefixtures("patch_central_database", "startup_chat")
async def test_startup_restores_a_target_that_names_a_server_credential_async(
    runtime: RuntimeLifecycle, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONTOSO_TEST_KEY", "listed-key")
    credentials = [ServerCredential(name="contoso", env_var="CONTOSO_TEST_KEY", endpoint="https://api.contoso.com/v1")]
    recipes = tmp_path / "recipes"
    _save_recipe(
        recipes,
        kind="targets",
        name="contoso_chat",
        document={
            "class_module": OpenAIChatTarget.__module__,
            "class_name": "OpenAIChatTarget",
            "params": {"endpoint": "https://api.contoso.com/v1", "model_name": "gpt-4o", "headers": "{}"},
            "server_credential": "contoso",
        },
    )

    await _start_with_recipes_async(runtime, recipes=recipes, server_credentials=credentials)

    assert (runtime.state, runtime.outcome) == ("ready", "success")
    restored = TargetRegistry.get_registry_singleton().instances.get("contoso_chat")
    assert restored is not None
    assert restored._api_key == "listed-key"  # type: ignore[attr-defined]


@pytest.mark.usefixtures("patch_central_database", "startup_chat")
async def test_startup_marks_the_converters_and_scorers_its_scripts_register_but_not_saved_ones_async(
    runtime: RuntimeLifecycle, tmp_path: Path
) -> None:
    ScorerRegistry.reset_registry_singleton()
    recipes = tmp_path / "recipes"
    base64 = {"class_module": Base64Converter.__module__, "class_name": "Base64Converter", "params": {}}
    leak = {"class_module": SubStringScorer.__module__, "class_name": "SubStringScorer", "params": {"substring": "x"}}
    _save_recipe(recipes, kind="converters", name="saved_base64", document=base64)
    _save_recipe(recipes, kind="scorers", name="saved_leak", document=leak)
    converters = ConverterRegistry.get_registry_singleton().instances
    scorers = ScorerRegistry.get_registry_singleton().instances

    def register_startup_entries(**_: object) -> None:
        converters.register(Base64Converter(), name="startup_base64")
        scorers.register(SubStringScorer(substring="y"), name="startup_leak")

    try:
        await _start_with_recipes_async(runtime, recipes=recipes, initialize=register_startup_entries)

        assert (runtime.state, runtime.outcome) == ("ready", "success")
        entries = {
            name: instances.get_entry(name)
            for instances, name in (
                (converters, "startup_base64"),
                (converters, "saved_base64"),
                (scorers, "startup_leak"),
                (scorers, "saved_leak"),
            )
        }
        assert {name: registry_entry_origin(entry.metadata) for name, entry in entries.items() if entry} == {
            "startup_base64": RegistryEntryOrigin.CONFIGURATION,
            "saved_base64": RegistryEntryOrigin.SAVED,
            "startup_leak": RegistryEntryOrigin.CONFIGURATION,
            "saved_leak": RegistryEntryOrigin.SAVED,
        }
        assert all(
            CONFIGURATION_ENTRY_METADATA_KEY not in entry.metadata
            for name, entry in entries.items()
            if entry and name.startswith("saved_")
        )
    finally:
        ScorerRegistry.reset_registry_singleton()


@pytest.mark.usefixtures("patch_central_database", "startup_chat")
async def test_startup_marks_the_techniques_its_scripts_register_and_restores_saved_ones_with_their_owner_async(
    runtime: RuntimeLifecycle, tmp_path: Path
) -> None:
    AttackTechniqueRegistry.reset_registry_singleton()
    recipes = tmp_path / "recipes"
    owner = {"oid": "00000000-0000-0000-0000-000000000001", "name": "Ada"}
    _save_recipe(
        recipes, kind="techniques", name="saved_send", document={"type": "PromptSendingAttack", "owner": owner}
    )
    techniques = AttackTechniqueRegistry.get_registry_singleton().instances

    def register_startup_technique(**_: object) -> None:
        techniques.register_runtime(AttackTechniqueFactory(name="startup_send", attack_class=PromptSendingAttack))

    try:
        await _start_with_recipes_async(runtime, recipes=recipes, initialize=register_startup_technique)

        assert (runtime.state, runtime.outcome) == ("ready", "success")
        startup, saved = techniques.get_entry("startup_send"), techniques.get_entry("saved_send")
        assert startup is not None and saved is not None
        assert (registry_entry_origin(startup.metadata), registry_entry_origin(saved.metadata)) == (
            RegistryEntryOrigin.CONFIGURATION,
            RegistryEntryOrigin.SAVED,
        )
    finally:
        AttackTechniqueRegistry.reset_registry_singleton()


class _LoopBoundTarget(MockPromptTarget):
    """A target whose constructor needs the running event loop, as HuggingFaceChatTarget's does."""

    def __init__(self) -> None:
        super().__init__()
        self.loop = asyncio.get_running_loop()


@pytest.mark.usefixtures("patch_central_database", "startup_chat")
async def test_startup_builds_restored_entries_on_the_runtime_loop_async(
    runtime: RuntimeLifecycle, tmp_path: Path
) -> None:
    TargetRegistry.get_registry_singleton().register_class(_LoopBoundTarget)
    recipes = tmp_path / "recipes"
    _save_recipe(
        recipes,
        kind="targets",
        name="loop_bound",
        document={"class_module": _LoopBoundTarget.__module__, "class_name": "_LoopBoundTarget", "params": {}},
    )

    await _start_with_recipes_async(runtime, recipes=recipes)

    assert (runtime.state, runtime.outcome) == ("ready", "success")
    target = TargetRegistry.get_registry_singleton().instances.get("loop_bound")
    assert isinstance(target, _LoopBoundTarget)
    assert target.loop is asyncio.get_running_loop()


@pytest.mark.usefixtures("patch_central_database")
async def test_startup_reads_saved_entries_off_the_runtime_loop_async(
    runtime: RuntimeLifecycle, tmp_path: Path
) -> None:
    read = RegistryRecipeRestorer.read
    read_threads: list[Thread] = []

    def read_noting_thread(restorer: RegistryRecipeRestorer) -> SavedRecipes:
        read_threads.append(current_thread())
        return read(restorer)

    with patch.object(RegistryRecipeRestorer, "read", read_noting_thread):
        await _start_with_recipes_async(runtime, recipes=tmp_path / "recipes")

    assert (runtime.state, runtime.outcome) == ("ready", "success")
    assert len(read_threads) == 1
    assert read_threads[0] is not current_thread()


async def _forget_registry_services_async() -> None:
    """Stand in for close_services_async, which drops services bound to the registries an apply replaces."""
    for factory in (get_target_service, get_converter_service, get_scorer_service, get_technique_service):
        factory.cache_clear()


@pytest.mark.usefixtures("patch_central_database")
async def test_apply_after_a_startup_restore_restores_the_same_entries_async(
    runtime: RuntimeLifecycle, tmp_path: Path, startup_chat: OpenAIChatTarget
) -> None:
    recipes = tmp_path / "recipes"
    _save_converter_using_startup_chat(recipes)
    _save_recipe(
        recipes,
        kind="scorers",
        name="refusal",
        document={
            "class_module": "pyrit.score.true_false.self_ask_refusal_scorer",
            "class_name": "SelfAskRefusalScorer",
            "params": {"chat_target": "startup_chat"},
        },
    )

    def register_startup_chat(**_: object) -> None:
        TargetRegistry.get_registry_singleton().instances.register(startup_chat, name="startup_chat")

    def reinitialize(**_: object) -> None:
        reset_setup_registries()
        register_startup_chat()

    await _start_with_recipes_async(runtime, recipes=recipes, initialize=register_startup_chat)
    assert runtime.restore_failures == []
    config = await runtime._load_async()
    config.apply_prepared_reinitialization_async.side_effect = reinitialize
    lifecycle_module.close_services_async.side_effect = _forget_registry_services_async

    await apply_async(runtime)

    assert (runtime.state, runtime.outcome) == ("ready", "success")
    assert runtime.restore_failures == []
    converter = ConverterRegistry.get_registry_singleton().instances.get("formal")
    assert converter is not None
    assert converter._converter_target is startup_chat
    assert ScorerRegistry.get_registry_singleton().instances.get("refusal") is not None
    startup_entry = TargetRegistry.get_registry_singleton().instances.get_entry("startup_chat")
    assert startup_entry is not None
    assert CONFIGURATION_ENTRY_METADATA_KEY in startup_entry.metadata


class _UnreachableTarget(MockPromptTarget):
    """A target whose constructor fails with a URL that carries a SAS token."""

    def __init__(self) -> None:
        raise ValueError("can't reach https://contoso.blob.core.windows.net/c?sv=2024&sig=SYNTHETIC-SAS")


@pytest.mark.usefixtures("patch_central_database")
async def test_startup_logs_each_failure_once_without_url_credentials_async(
    runtime: RuntimeLifecycle, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    TargetRegistry.get_registry_singleton().register_class(_UnreachableTarget)
    recipes = tmp_path / "recipes"
    _save_recipe(
        recipes,
        kind="targets",
        name="unreachable",
        document={"class_module": _UnreachableTarget.__module__, "class_name": "_UnreachableTarget", "params": {}},
    )
    _save_recipe(recipes, kind="targets", name="broken", document={"class_module": "nowhere", "class_name": "Nope"})

    with caplog.at_level(logging.WARNING):
        await _start_with_recipes_async(runtime, recipes=recipes)

    assert (runtime.state, runtime.outcome) == ("failed", "restore-failed")
    for name in ("unreachable", "broken"):
        assert len([record for record in caplog.records if f"target '{name}' (" in record.getMessage()]) == 1
    assert "can't reach https://contoso.blob.core.windows.net/c" in caplog.text
    assert "sig=" not in caplog.text
    assert "SYNTHETIC-SAS" not in caplog.text


async def test_startup_says_when_a_saved_folder_couldnt_be_read_async(
    runtime: RuntimeLifecycle, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    recipes = tmp_path / "recipes"
    recipes.mkdir()
    (recipes / "targets").write_text("a file where the folder should be")

    with caplog.at_level(logging.WARNING, logger="pyrit.backend.services.runtime_lifecycle"):
        await _start_with_recipes_async(runtime, recipes=recipes)

    assert (runtime.state, runtime.outcome) == ("failed", "restore-failed")
    assert runtime.message == (
        "The saved targets couldn't be read, so no saved entries were restored. Check that the backend can read "
        "registry_recipes_source, then apply the configuration or restart the backend."
    )
    assert runtime.message in caplog.text
    assert "Fix or delete" not in caplog.text


async def test_the_runtime_message_counts_the_failures_left_as_their_files_are_deleted_async(
    runtime: RuntimeLifecycle, tmp_path: Path
) -> None:
    recipes = tmp_path / "recipes"
    for name in ("broken", "ghost"):
        _save_recipe(recipes, kind="targets", name=name, document={"class_module": "nowhere", "class_name": "Nope"})
    await _start_with_recipes_async(runtime, recipes=recipes)
    assert runtime.message.startswith("2 saved registry entries couldn't be restored.")

    runtime.forget_restore_failure(SavedEntryRef(kind=RegistryRecipeKind.TARGETS, name="broken"))
    assert runtime.message.startswith("1 saved registry entry couldn't be restored.")
    runtime.forget_restore_failure(SavedEntryRef(kind=RegistryRecipeKind.TARGETS, name="ghost"))

    assert runtime.message == (
        "The saved registry entries that couldn't be restored were deleted. Apply the configuration or restart the "
        "backend to finish recovering."
    )
    assert (runtime.state, runtime.outcome) == ("failed", "restore-failed")


async def test_the_runtime_message_keeps_saying_a_folder_couldnt_be_read_as_named_failures_are_deleted_async(
    runtime: RuntimeLifecycle, tmp_path: Path
) -> None:
    recipes = tmp_path / "recipes"
    recipes.mkdir()
    (recipes / "targets").write_text("a file where the folder should be")
    # Restore doesn't plan while a folder can't be read, so only a file that can't be read is listed beside it.
    (recipes / "converters").mkdir()
    (recipes / "converters" / "ghost.json").write_text("not json", encoding="utf-8")
    await _start_with_recipes_async(runtime, recipes=recipes)
    unread = (
        "The saved targets couldn't be read, so no saved entries were restored. Check that the backend can read "
        "registry_recipes_source, then apply the configuration or restart the backend."
    )
    assert runtime.message == unread
    assert {(failure.kind, failure.name) for failure in runtime.restore_failures} == {
        (RegistryRecipeKind.TARGETS, None),
        (RegistryRecipeKind.CONVERTERS, "ghost"),
    }

    # Only the folder is left, and it isn't an entry whose file can be deleted.
    runtime.forget_restore_failure(SavedEntryRef(kind=RegistryRecipeKind.CONVERTERS, name="ghost"))

    assert runtime.message == unread


async def test_startup_with_an_unrestorable_entry_is_not_ready_async(
    runtime: RuntimeLifecycle, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    recipes = tmp_path / "recipes"
    _save_recipe(recipes, kind="targets", name="broken", document={"class_module": "nowhere", "class_name": "Nope"})

    with caplog.at_level(logging.WARNING, logger="pyrit.backend.services.runtime_lifecycle"):
        await _start_with_recipes_async(runtime, recipes=recipes)

    assert (runtime.state, runtime.outcome) == ("failed", "restore-failed")
    assert runtime.message.startswith("1 saved registry entry couldn't be restored. Fix or delete the files")
    assert runtime.message in caplog.text
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
        health = await client.get("/api/health")
        status = await client.get("/api/config/runtime")
    assert health.json()["ready"] is False
    assert status.json()["version"] == runtime.version
    assert runtime.version is not None
    (failure,) = status.json()["restore_failures"]
    assert (failure["kind"], failure["name"], failure["reason"]) == ("targets", "broken", "unknown_class")
    assert failure["version"]


async def test_status_reports_a_recipe_whose_text_is_not_valid_unicode_async(
    runtime: RuntimeLifecycle, tmp_path: Path
) -> None:
    recipes = tmp_path / "recipes"
    _save_recipe(
        recipes,
        kind="targets",
        name="pool",
        document={
            "class_module": "pyrit.prompt_target.round_robin_target",
            "class_name": "RoundRobinTarget",
            "params": {"targets": ["missing\udcff"]},
        },
    )

    await _start_with_recipes_async(runtime, recipes=recipes)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
        status = await client.get("/api/config/runtime")
    assert status.status_code == 200
    (failure,) = status.json()["restore_failures"]
    assert (failure["name"], failure["reason"]) == ("pool", "invalid_recipe")


async def test_status_lists_a_file_name_that_is_not_valid_text_async(runtime: RuntimeLifecycle, tmp_path: Path) -> None:
    folder = tmp_path / "recipes" / "converters"
    folder.mkdir(parents=True)
    try:
        (folder / os.fsdecode(b"bad\xffname.json")).write_text("{}")
    except (OSError, UnicodeError):
        pytest.skip("This file system only allows UTF-8 file names")

    await _start_with_recipes_async(runtime, recipes=tmp_path / "recipes")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
        status = await client.get("/api/config/runtime")
    assert status.status_code == 200
    assert [item["file_name"] for item in status.json()["restore_ignored"]] == ["bad\\udcffname.json"]


async def test_everyone_sees_how_many_entries_failed_and_administrators_see_why_async(
    runtime: RuntimeLifecycle, tmp_path: Path
) -> None:
    recipes = tmp_path / "recipes"
    _save_recipe(
        recipes,
        kind="targets",
        name="pool",
        document={
            "class_module": "pyrit.prompt_target.round_robin_target",
            "class_name": "RoundRobinTarget",
            "params": {"targets": ["missing"]},
        },
    )

    await _start_with_recipes_async(runtime, recipes=recipes)

    assert runtime.state == "failed"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
        readiness = await client.get("/api/runtime")
        health = await client.get("/api/health")
        status = await client.get("/api/config/runtime")
    assert readiness.json()["restore_failures"] == 1
    assert "restore_failures" not in health.json()
    (failure,) = status.json()["restore_failures"]
    assert (failure["kind"], failure["name"], failure["reason"]) == ("targets", "pool", "missing_dependency")
    assert failure["dependency"] == {"kind": "targets", "name": "missing"}


async def test_startup_lists_ignored_files_without_blocking_readiness_async(
    runtime: RuntimeLifecycle, tmp_path: Path
) -> None:
    recipes = tmp_path / "recipes"
    _save_recipe(recipes, kind="converters", name="Not-A-Name", document={})

    await _start_with_recipes_async(runtime, recipes=recipes)

    assert runtime.state == "ready"
    status = runtime.status()
    assert status.restore_failures == []
    assert [(item.kind, item.file_name) for item in status.restore_ignored] == [("converters", "Not-A-Name.json")]


async def test_fixing_the_file_and_restarting_reaches_ready_async(runtime: RuntimeLifecycle, tmp_path: Path) -> None:
    recipes = tmp_path / "recipes"
    broken = _save_recipe(recipes, kind="scorers", name="broken", document={"schema_version": 99})
    await _start_with_recipes_async(runtime, recipes=recipes)
    assert runtime.status().restore_failures[0].reason == "newer_schema_version"

    broken.unlink()
    await _start_with_recipes_async(runtime, recipes=recipes)

    assert (runtime.state, runtime.outcome) == ("ready", "success")
    assert runtime.status().restore_failures == []


async def test_apply_with_an_unrestorable_entry_keeps_the_new_version_async(
    runtime: RuntimeLifecycle, tmp_path: Path
) -> None:
    recipes = tmp_path / "recipes"
    _save_recipe(recipes, kind="techniques", name="broken", document={"type": "NoSuchAttack"})
    config = await runtime._load_async()
    config.registry_recipes_source = str(recipes)

    await apply_async(runtime)

    _, current_version = await runtime.source.read_with_version_async()
    assert (runtime.state, runtime.outcome) == ("failed", "restore-failed")
    assert runtime.version == current_version
    assert runtime.status().restore_failures[0].reason == "unknown_class"
    config.apply_prepared_reinitialization_async.assert_awaited_once()


@pytest.mark.usefixtures("patch_central_database")
async def test_apply_from_failed_restores_again_once_the_file_is_fixed_async(
    runtime: RuntimeLifecycle, tmp_path: Path, startup_chat: OpenAIChatTarget
) -> None:
    recipes = tmp_path / "recipes"
    _save_converter_using_startup_chat(recipes)
    broken = _save_recipe(
        recipes, kind="targets", name="broken", document={"class_module": "nowhere", "class_name": "Nope"}
    )

    def register_startup_chat(**_: object) -> None:
        TargetRegistry.get_registry_singleton().instances.register(startup_chat, name="startup_chat")

    def reinitialize(**_: object) -> None:
        reset_setup_registries()
        register_startup_chat()

    await _start_with_recipes_async(runtime, recipes=recipes, initialize=register_startup_chat)
    assert (runtime.state, runtime.outcome) == ("failed", "restore-failed")
    assert runtime.message.endswith("then apply the configuration or restart the backend.")
    broken.unlink()
    config = await runtime._load_async()
    config.apply_prepared_reinitialization_async.side_effect = reinitialize
    lifecycle_module.close_services_async.side_effect = _forget_registry_services_async

    await apply_async(runtime)

    assert (runtime.state, runtime.outcome) == ("ready", "success")
    assert runtime.restore_failures == []
    assert ConverterRegistry.get_registry_singleton().instances.get("formal") is not None


async def test_apply_from_failed_without_live_apply_says_to_restart_async(
    runtime: RuntimeLifecycle, tmp_path: Path
) -> None:
    recipes = tmp_path / "recipes"
    _save_recipe(recipes, kind="targets", name="broken", document={"class_module": "nowhere", "class_name": "Nope"})
    config = await runtime._load_async()
    config.enable_live_reinitialization = False

    await _start_with_recipes_async(runtime, recipes=recipes)
    assert (runtime.state, runtime.outcome) == ("failed", "restore-failed")
    assert runtime.message.endswith("named in the server log or GET /api/config/runtime, then restart the backend.")

    await apply_async(runtime)

    assert (runtime.state, runtime.outcome) == ("failed", "unsupported")
    assert runtime.message == "Live apply is off. Restart the backend to restore the saved entries again."
    config.preflight_reinitialization_async.assert_not_awaited()
    lifecycle_module.close_services_async.assert_not_awaited()


@pytest.mark.parametrize("failing_step", ["close_services", "apply", "management"])
async def test_a_failure_after_replacement_begins_drops_the_previous_restore_report_async(
    runtime: RuntimeLifecycle, tmp_path: Path, failing_step: str
) -> None:
    recipes = tmp_path / "recipes"
    _save_recipe(recipes, kind="targets", name="broken", document={"class_module": "nowhere", "class_name": "Nope"})
    _save_recipe(recipes, kind="converters", name="Not-A-Name", document={})
    await _start_with_recipes_async(runtime, recipes=recipes)
    assert runtime.restore_failures
    assert runtime.restore_ignored
    config = await runtime._load_async()
    failure = RuntimeError("replacement failed")
    if failing_step == "close_services":
        lifecycle_module.close_services_async.side_effect = failure
    elif failing_step == "apply":
        config.apply_prepared_reinitialization_async.side_effect = failure
    else:
        runtime._management_async.side_effect = failure  # type: ignore[attr-defined]

    await apply_async(runtime)

    assert (runtime.state, runtime.outcome) == ("restart-required", "restart-required")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
        status = (await client.get("/api/config/runtime")).json()
    assert (status["restore_failures"], status["restore_ignored"]) == ([], [])


async def test_a_failure_before_replacement_keeps_the_restore_report_async(
    runtime: RuntimeLifecycle, tmp_path: Path
) -> None:
    recipes = tmp_path / "recipes"
    _save_recipe(recipes, kind="targets", name="broken", document={"class_module": "nowhere", "class_name": "Nope"})
    await _start_with_recipes_async(runtime, recipes=recipes)
    config = await runtime._load_async()
    config.preflight_reinitialization_async.side_effect = ValueError("bad configuration")

    await apply_async(runtime)

    assert (runtime.state, runtime.outcome) == ("failed", "invalid-configuration")
    assert [failure.name for failure in runtime.status().restore_failures] == ["broken"]


async def test_restore_cancellation_propagates_from_startup_async(runtime: RuntimeLifecycle, tmp_path: Path) -> None:
    runtime.state = "initializing"

    with patch.object(RegistryRecipeRestorer, "read", side_effect=asyncio.CancelledError):
        with pytest.raises(asyncio.CancelledError):
            await _start_with_recipes_async(runtime, recipes=tmp_path / "recipes")

    assert runtime.state == "initializing"


@pytest.mark.usefixtures("patch_central_database")
async def test_a_target_save_in_flight_makes_apply_busy_async(runtime: RuntimeLifecycle, tmp_path: Path) -> None:
    TargetRegistry.reset_registry_singleton()
    writing, finish_writing = Event(), Event()
    save_recipe = RegistryRecipeStorage.save_recipe

    def save_recipe_slowly(
        storage: RegistryRecipeStorage, *, name: str, recipe: ComponentRecipe, expected_version: str | None
    ) -> str:
        writing.set()
        finish_writing.wait(TEST_WATCHDOG_SECONDS)
        return save_recipe(storage, name=name, recipe=recipe, expected_version=expected_version)

    runtime.app.include_router(targets.router, prefix="/api")
    runtime.app.state.registry_recipes_source = str(tmp_path / "recipes")
    body = {"name": "saved_text", "type": "TextTarget", "params": {}, "persist": True}
    try:
        with patch.object(RegistryRecipeStorage, "save_recipe", save_recipe_slowly):
            transport = httpx.ASGITransport(app=runtime.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                save = asyncio.create_task(client.post("/api/targets", json=body))
                assert await asyncio.to_thread(writing.wait, TEST_WATCHDOG_SECONDS)
                await apply_async(runtime)
                assert (runtime.outcome, runtime.state, runtime.generation) == ("busy", "ready", "original")
                finish_writing.set()
                response = await save

        assert response.status_code == 201
        assert (tmp_path / "recipes" / "targets" / "saved_text.json").exists()
        lifecycle_module.close_services_async.assert_not_awaited()
    finally:
        finish_writing.set()
        TargetRegistry.reset_registry_singleton()


_RESTORABLE_TARGET = {
    "class_module": "pyrit.prompt_target.openai.openai_chat_target",
    "class_name": "OpenAIChatTarget",
    "auth_mode": "identity",
    "params": {"endpoint": "https://contoso.openai.azure.com/openai/v1", "model_name": "gpt-4o", "headers": "{}"},
}
_BROKEN_TARGET = {"class_module": "nowhere", "class_name": "Nope"}


@pytest.mark.usefixtures("patch_central_database")
async def test_fixing_the_file_and_applying_restores_the_entry_async(runtime: RuntimeLifecycle, tmp_path: Path) -> None:
    recipes = tmp_path / "recipes"
    _save_recipe(recipes, kind="targets", name="ghost", document=_BROKEN_TARGET)
    await _start_with_recipes_async(runtime, recipes=recipes)
    assert [failure.name for failure in runtime.status().restore_failures] == ["ghost"]
    _save_recipe(recipes, kind="targets", name="ghost", document=_RESTORABLE_TARGET)
    config = await runtime._load_async()
    config.apply_prepared_reinitialization_async.side_effect = lambda **_: TargetRegistry.reset_registry_singleton()
    lifecycle_module.close_services_async.side_effect = _forget_registry_services_async

    await apply_async(runtime)

    assert (runtime.state, runtime.outcome) == ("ready", "success")
    assert runtime.status().restore_failures == []
    assert isinstance(TargetRegistry.get_registry_singleton().instances.get("ghost"), OpenAIChatTarget)


@pytest.mark.usefixtures("patch_central_database", "startup_chat")
async def test_an_edit_that_fixes_an_entry_that_couldnt_be_restored_comes_back_on_apply_async(
    runtime: RuntimeLifecycle, tmp_path: Path
) -> None:
    # The cached service holds the registry it was made with, so it's made again with this test's.
    get_target_service.cache_clear()
    recipes = tmp_path / "recipes"
    unreachable = {"endpoint": "https://api.example.test/v1"}
    _save_recipe(
        recipes,
        kind="targets",
        name="ghost",
        document={**_RESTORABLE_TARGET, "params": {**_RESTORABLE_TARGET["params"], **unreachable}},
    )
    await _start_with_recipes_async(runtime, recipes=recipes)
    assert runtime.state == "failed"
    # The fixture skips the management setup that names the storage source.
    runtime.app.state.registry_recipes_source = str(recipes)
    # Only an administrator sees the entries that failed to restore, so only one fixes them.
    runtime.app.state.authentication_policy = AuthenticationPolicy(mode="local", allow_unauthenticated_admin=True)
    runtime.app.include_router(saved_entries.router, prefix="/api")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
        details = (await client.get("/api/saved-entries/targets/ghost")).json()
        edit = await client.put(
            "/api/saved-entries/targets/ghost",
            json={
                "expected_version": details["version"],
                "recipe": {**details["recipe"], "params": _RESTORABLE_TARGET["params"]},
            },
        )
    get_target_service.cache_clear()

    assert (edit.status_code, edit.json()["running"]) == (200, False)
    assert runtime.state == "failed"
    assert [failure.name for failure in runtime.status().restore_failures] == ["ghost"]
    assert TargetRegistry.get_registry_singleton().instances.get("ghost") is None

    config = await runtime._load_async()
    config.apply_prepared_reinitialization_async.side_effect = lambda **_: TargetRegistry.reset_registry_singleton()
    lifecycle_module.close_services_async.side_effect = _forget_registry_services_async
    await apply_async(runtime)

    assert (runtime.state, runtime.outcome) == ("ready", "success")
    assert runtime.status().restore_failures == []
    assert isinstance(TargetRegistry.get_registry_singleton().instances.get("ghost"), OpenAIChatTarget)


async def test_readiness_counts_restore_failures_without_their_details_async(
    runtime: RuntimeLifecycle, tmp_path: Path
) -> None:
    recipes = tmp_path / "recipes"
    _save_recipe(recipes, kind="targets", name="ghost", document=_BROKEN_TARGET)
    await _start_with_recipes_async(runtime, recipes=recipes)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
        readiness = await client.get("/api/runtime")

    assert readiness.json() == {
        "ready": False,
        "state": "failed",
        "generation": runtime.generation,
        "restore_failures": 1,
    }


async def test_administrators_see_the_failures_while_other_routes_wait_for_ready_async(
    runtime: RuntimeLifecycle, tmp_path: Path
) -> None:
    recipes = tmp_path / "recipes"
    _save_recipe(recipes, kind="targets", name="ghost", document=_BROKEN_TARGET)
    await _start_with_recipes_async(runtime, recipes=recipes)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
        status = await client.get("/api/config/runtime")
        targets = await client.get("/api/targets")

    assert runtime.state == "failed"
    assert status.status_code == 200
    assert [failure["name"] for failure in status.json()["restore_failures"]] == ["ghost"]
    assert targets.status_code == 503


def test_runtime_status_and_apply_publish_the_same_response_contract():
    app = FastAPI()
    app.include_router(configuration.router, prefix="/api")
    schema = app.openapi()
    for path, method, code in (("/api/config/runtime", "get", "200"), ("/api/config/runtime/apply", "post", "202")):
        response = schema["paths"][path][method]["responses"][code]["content"]["application/json"]["schema"]
        model = schema["components"]["schemas"][response["$ref"].split("/")[-1]]
        assert set(model["required"]) == {
            "state",
            "generation",
            "version",
            "outcome",
            "message",
            "enabled",
            "applying",
            "restore_failures",
            "restore_ignored",
        }
        assert model["properties"]["restore_failures"]["items"]["$ref"].endswith("/RestoreFailure")
        assert model["properties"]["restore_ignored"]["items"]["$ref"].endswith("/IgnoredRecipeFile")


async def test_apply_reports_unsupported_topology_without_changing_runtime_status_async(
    runtime: RuntimeLifecycle,
) -> None:
    runtime.topology_supported = False
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.app), base_url="http://test") as client:
        before = (await client.get("/api/config/runtime")).json()
        response = await client.post("/api/config/runtime/apply", json={"version": "v"})
        after = (await client.get("/api/config/runtime")).json()

    assert response.status_code == 202
    assert response.json() == {
        **before,
        "outcome": "unsupported",
        "message": "Reinitialization requires one backend worker and one replica.",
    }
    assert response.json()["enabled"] is False
    assert after == before
    assert runtime.apply_task is None
