# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Single-process admission and fail-fast runtime replacement."""

import asyncio
import logging
import os
import uuid
from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING

from fastapi import FastAPI

from pyrit.auth import caller_principal_context
from pyrit.backend.models.configuration import RuntimeStatusResponse
from pyrit.backend.models.initializers import ConfiguredInitializerSetting
from pyrit.backend.services.analytics_service import get_analytics_service
from pyrit.backend.services.configuration_file_service import ConfigurationFileService
from pyrit.backend.services.environment_file_service import EnvironmentFileService
from pyrit.backend.services.prompt_generation_service import peek_prompt_generation_service
from pyrit.backend.services.saved_entry_restore import build_saved_entry_async
from pyrit.backend.services.scenario_run_service import get_scenario_run_service, peek_scenario_run_service
from pyrit.backend.services.scenario_suite_execution_service import peek_scenario_suite_execution_service
from pyrit.backend.services.service_lifecycle import (
    close_services_async,
    has_active_agent_turns,
    has_active_analytics_work,
    has_active_manual_sends,
    outstanding_estimates,
)
from pyrit.common.path import CONFIGURATION_DIRECTORY_PATH
from pyrit.memory import CentralMemory
from pyrit.models.catalog import RegistryEntryOrigin
from pyrit.registry import InitializerRegistry, ScenarioPresetRegistry, ScenarioSuiteRegistry
from pyrit.registry.instance_registry import registration_origin
from pyrit.registry.registry_recipe_restore import RegistryRecipeRestorer
from pyrit.setup import ConfigurationLoader
from pyrit.setup.background_initializers import hold_last_initializers, stop_background_work_async
from pyrit.setup.environment_loading import resolve_environment_async
from pyrit.setup.initialization import validate_reinitialization_memory

if TYPE_CHECKING:
    from pyrit.models.catalog import IgnoredRecipeFile, RestoreFailure, SavedEntryRef

logger = logging.getLogger(__name__)


class RuntimeLifecycle:
    """Own runtime readiness, admission, preflight, and idle replacement."""

    def __init__(self, *, app: FastAPI, source: ConfigurationFileService) -> None:
        """Bind lifecycle state to one app and its immutable configuration source."""
        self.app = app
        self.source = source
        self.edit_lock = asyncio.Lock()
        self.state = "initializing"
        self.generation = ""
        self.version: str | None = None
        self.outcome = "starting"
        self.message = ""
        self.restore_failures: list[RestoreFailure] = []
        # What recovers from a failed restore, which the message names while failures are deleted.
        self._restore_next_step = "restart the backend"
        self.restore_ignored: list[IgnoredRecipeFile] = []
        self.operations: set[asyncio.Task[None]] = set()
        self.management_operations: set[asyncio.Task[None]] = set()
        self.apply_task: asyncio.Task[None] | None = None
        self._shutdown_task: asyncio.Task[None] | None = None
        self.topology_supported = all(
            os.getenv(key, "1") == "1"
            for key in ("WEB_CONCURRENCY", "UVICORN_WORKERS", "PYRIT_API_WORKERS", "PYRIT_REPLICAS")
        )

    @property
    def is_stopping(self) -> bool:
        """Whether admission is closed even if an accepted apply is still finishing."""
        return self._shutdown_task is not None

    @property
    def reported_state(self) -> str:
        """Externally visible state, including admission closure before cleanup finishes."""
        return "stopping" if self.is_stopping else self.state

    def status(self, *, outcome: str | None = None, message: str | None = None) -> RuntimeStatusResponse:
        """
        Snapshot readiness and restoration details.

        Args:
            outcome: Admission outcome for the requesting caller, if different from the runtime outcome.
            message: Caller-specific explanation for the admission outcome.

        Returns:
            RuntimeStatusResponse: Runtime state at the time of the request.
        """
        return RuntimeStatusResponse(
            state=self.reported_state,
            generation=self.generation,
            version=self.version,
            outcome=self.outcome if outcome is None else outcome,
            message=self.message if message is None else message,
            enabled=self.topology_supported,
            applying=self.apply_task is not None and not self.apply_task.done(),
            restore_failures=self.restore_failures,
            restore_ignored=self.restore_ignored,
        )

    async def _load_async(self) -> ConfigurationLoader:
        async with self.source.resolve_async() as file:
            return await asyncio.to_thread(ConfigurationLoader.load_with_overrides, config_file=file, strict=True)

    async def _management_async(self, config: ConfigurationLoader) -> None:
        resolved = config.resolve_env_files()
        read_only = {}
        if os.getenv("PYRIT_ENV_CONTENTS"):
            read_only[CONFIGURATION_DIRECTORY_PATH / ".env"] = (
                "Materialized from the deployment secret; update that secret instead."
            )
        self.app.state.environment_file_service = EnvironmentFileService(
            resolved_env_files=list(resolved) if resolved is not None else None,
            env_akv_ref=config.env_akv_ref,
            env_akv_strict=config.env_akv_strict,
            read_only_file_sources=read_only,
        )
        self.app.state.allow_custom_initializers = config.allow_custom_initializers
        self.app.state.target_upload_directory = config.target_upload_directory
        self.app.state.registry_recipes_source = config.registry_recipes_source
        self.app.state.server_credentials = list(config.server_credentials)
        registry = await asyncio.to_thread(InitializerRegistry.get_registry_singleton)
        registry.configure_custom_scripts_source(config.custom_initializers_source)
        preset_registry = ScenarioPresetRegistry.get_registry_singleton()
        # Constructing either storage creates its default directory when no source is
        # configured, and each scan reads every stored document, so both stay off the event loop.
        await asyncio.to_thread(preset_registry.configure_source, config.scenario_presets_source)
        await asyncio.to_thread(preset_registry.scan_stored_presets)
        suite_registry = ScenarioSuiteRegistry.get_registry_singleton()
        await asyncio.to_thread(suite_registry.configure_source, config.scenario_suites_source)
        await asyncio.to_thread(suite_registry.scan_stored_suites)

    def _publish(self, config: ConfigurationLoader) -> None:
        registry = InitializerRegistry.get_registry_singleton()
        self.app.state.configured_initializers = [
            ConfiguredInitializerSetting(
                initializer_name=item.name,
                parameters=item.args,
                background=registry.get_class(item.name).background if item.background is None else item.background,
                order_index=index,
            )
            for index, item in enumerate(config.initializer_configs)
        ]
        self.app.state.default_labels = {"operator": config.operator} if config.operator else {}
        # A proposal shown to users, never created or resolved to a saved Operation.
        self.app.state.default_operation = (config.operation or "").strip() or None
        self.app.state.max_concurrent_scenario_runs = config.max_concurrent_scenario_runs
        self.generation = str(uuid.uuid4())
        self.state, self.outcome, self.message = "ready", "success", "PyRIT is ready."

    async def _restore_saved_entries_async(self, config: ConfigurationLoader) -> bool:
        """
        Rebuild saved registry entries after the startup scripts have registered theirs.

        A failure keeps the runtime not ready, since a scan that would have used a missing entry
        could quietly fall back to a different one. Fixing or deleting the stored file, then applying
        or restarting, recovers.

        Args:
            config (ConfigurationLoader): The loaded configuration naming the storage source.

        Returns:
            bool: Whether every saved entry was restored.
        """
        restorer = RegistryRecipeRestorer(
            source=config.registry_recipes_source, server_credentials=config.server_credentials
        )
        # Reading can wait on storage, so it runs in a worker thread. Entries are built on this loop, through
        # the API's create for each kind, because a constructor such as HuggingFaceChatTarget's starts a task
        # on it; the target's create_async does its slow setup, such as importing torch, in a worker thread first.
        saved = await asyncio.to_thread(restorer.read)
        build_async = partial(
            build_saved_entry_async,
            upload_directory=config.target_upload_directory,
            server_credentials=config.server_credentials,
        )
        report = await restorer.restore_async(saved=saved, build_async=build_async)
        self.restore_failures, self.restore_ignored = report.failures, report.ignored
        if not report.failures:
            return True
        self.state, self.outcome = "failed", "restore-failed"
        self._restore_next_step = (
            "apply the configuration or restart the backend"
            if config.enable_live_reinitialization and self.topology_supported
            else "restart the backend"
        )
        unread = sorted({failure.kind.value for failure in report.failures if failure.name is None})
        if unread:
            self.message = (
                f"The saved {' and '.join(unread)} couldn't be read, so no saved entries were restored. "
                f"Check that the backend can read registry_recipes_source, then {self._restore_next_step}."
            )
        else:
            self.message = self._restore_failed_message()
        logger.error("PyRIT isn't ready: %s", self.message)
        return False

    async def _run_last_initializers_async(self, held: Sequence[Callable[[], Awaitable[None]]]) -> None:
        """
        Run the initializers that setup held until the saved entries were restored.

        Args:
            held (Sequence[Callable[[], Awaitable[None]]]): What ``hold_last_initializers`` yielded.
        """
        with registration_origin(RegistryEntryOrigin.CONFIGURATION):
            for run_async in held:
                # A shutdown waits for an apply, so don't start checking every target for it.
                if self.is_stopping:
                    return
                await run_async()

    async def startup_async(self) -> None:
        """Keep management alive even when parsing or initialization fails."""
        self.app.state.allow_custom_initializers = False
        self.app.state.target_upload_directory = None
        self.app.state.registry_recipes_source = None
        self.app.state.server_credentials = []
        self.app.state.environment_file_service = None
        self.app.state.configured_initializers = []
        self.app.state.default_labels = {}
        self.app.state.default_operation = None
        try:
            config = await self._load_async()
            await self._management_async(config)
            registry = InitializerRegistry.get_registry_singleton()
            if config.allow_custom_initializers:
                logger.warning("Custom initializer registration is ENABLED (allow_custom_initializers: true).")
                await asyncio.to_thread(registry.register_stored_initializers, strict=True)
            # Entries the startup scripts register are marked as configuration, so they can be told apart
            # from entries that are gone after a restart, such as ones a scan's launch scripts register.
            with hold_last_initializers() as held:
                with registration_origin(RegistryEntryOrigin.CONFIGURATION):
                    await config.initialize_pyrit_async(raise_on_initializer_error=True)
                await get_scenario_run_service().reconcile_interrupted_runs_async()
                _, self.version = await self.source.read_with_version_async()
                if await self._restore_saved_entries_async(config):
                    await self._run_last_initializers_async(held)
                    self._publish(config)
        except Exception:
            self.state, self.outcome = "restart-required", "initialization-failed"
            self.message = "PyRIT setup failed. Repair saved configuration, then restart the backend."
            logger.exception("PyRIT startup failed; configuration recovery remains available.")

    def begin_apply(self, *, version: str) -> RuntimeStatusResponse:
        """
        Start a retained operation independent of a client connection.

        Returns:
            RuntimeStatusResponse: Accepted operation or admission rejection.
        """
        if self.is_stopping:
            return self.status(outcome="stopping")
        if not self.topology_supported:
            return self.status(
                outcome="unsupported", message="Reinitialization requires one backend worker and one replica."
            )
        if self.state == "restart-required":
            return self.status(outcome="restart-required")
        if (self.apply_task and not self.apply_task.done()) or self.edit_lock.locked() or self.management_operations:
            return self.status(outcome="busy")
        # Setup code runs as the server, like startup: it sees only shared entries and owns none.
        self.apply_task = asyncio.create_task(
            self._apply_async(version=version), context=caller_principal_context(None)
        )
        self.outcome, self.message = "validating", "Validating saved sources."
        return self.status(outcome="accepted")

    async def _apply_async(self, *, version: str) -> None:
        async with self.edit_lock:
            mutated = False
            previous_state = self.state
            try:
                _, current_version = await self.source.read_with_version_async()
                if current_version != version:
                    self.outcome, self.message = "version-conflict", "Configuration changed; reload the saved file."
                    return
                config = await self._load_async()
                if not config.enable_live_reinitialization:
                    self.outcome = "unsupported"
                    self.message = (
                        "Live apply is off. Restart the backend to restore the saved entries again."
                        if previous_state == "failed"
                        else "Set enable_live_reinitialization: true in the saved configuration to use live apply."
                    )
                    return
                # Type compatibility is checked before contacting environment sources.
                validate_reinitialization_memory(
                    memory_db_type=config._MEMORY_DB_TYPE_MAP[config.memory_db_type], environment={}
                )
                values = await resolve_environment_async(
                    env_files=config.resolve_env_files(),
                    env_akv_ref=config.env_akv_ref,
                    env_akv_strict=config.env_akv_strict,
                    silent=True,
                )
                validate_reinitialization_memory(
                    memory_db_type=config._MEMORY_DB_TYPE_MAP[config.memory_db_type], environment=values
                )
                prepared = await config.preflight_reinitialization_async(environment_values=values)
                _, checked_version = await self.source.read_with_version_async()
                if checked_version != current_version:
                    self.outcome, self.message = "version-conflict", "Configuration changed during validation."
                    return
                if self._has_active_work():
                    self.outcome = "busy"
                    self.message = "Wait for active work to finish or cancel it with its existing controls, then retry."
                    return

                # Changing state closes runtime admission. Recheck after the barrier so
                # work admitted immediately before it cannot overlap replacement.
                self.state, self.outcome, self.message = "initializing", "initializing", "Applying saved sources."
                if self._has_active_work():
                    self.state = previous_state
                    self.outcome = "busy"
                    self.message = "New work was admitted before apply started. Wait for it to finish, then retry."
                    return

                mutated = True
                # The restore report describes the runtime being replaced.
                self.restore_failures, self.restore_ignored = [], []
                await close_services_async()
                with hold_last_initializers() as held:
                    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
                        await config.apply_prepared_reinitialization_async(prepared=prepared)
                    await self._management_async(config)
                    self.version = current_version
                    if await self._restore_saved_entries_async(config):
                        await self._run_last_initializers_async(held)
                        self._publish(config)
            except (Exception, asyncio.CancelledError, BaseExceptionGroup) as error:
                logger.exception(
                    "PyRIT live apply failed phase=%s generation=%s",
                    "mutation" if mutated else "preflight",
                    self.generation,
                )
                self.outcome = "restart-required" if mutated else "invalid-configuration"
                if mutated:
                    self.state = "restart-required"
                else:
                    self.state = previous_state
                self.message = (
                    "Live initialization failed after replacement began. Restart the backend."
                    if mutated
                    else "Configuration or memory settings are invalid. Memory changes require a restart."
                )
                # Only non-Exception errors can carry cancellation, including mixed exception groups.
                if not isinstance(error, Exception):
                    raise
            finally:
                logger.info("PyRIT apply outcome=%s generation=%s", self.outcome, self.generation)

    def forget_restore_failure(self, ref: "SavedEntryRef") -> None:
        """
        Stop listing a saved entry whose file was deleted among the ones that couldn't be restored.

        Args:
            ref (SavedEntryRef): The deleted entry.
        """
        self.restore_failures = [
            failure for failure in self.restore_failures if (failure.kind, failure.name) != (ref.kind, ref.name)
        ]
        if self.outcome == "restore-failed" and all(failure.name is not None for failure in self.restore_failures):
            self.message = self._restore_failed_message()

    def _restore_failed_message(self) -> str:
        """
        Say how many saved entries couldn't be restored and what recovers, or that they're all deleted.

        Returns:
            str: The runtime message.
        """
        count = len(self.restore_failures)
        if not count:
            return (
                "The saved registry entries that couldn't be restored were deleted. "
                f"{self._restore_next_step.capitalize()} to finish recovering."
            )
        return (
            f"{count} saved registry {'entry' if count == 1 else 'entries'} couldn't be restored. Fix or delete the "
            f"files named in the server log or GET /api/config/runtime, then {self._restore_next_step}."
        )

    def _has_active_work(self) -> bool:
        """Return whether any admitted or background runtime operation remains."""
        service = peek_scenario_run_service()
        suite_execution_service = peek_scenario_suite_execution_service()
        generation_service = peek_prompt_generation_service()
        return bool(
            (service and service.has_active_work())
            or (suite_execution_service and suite_execution_service.has_active_work())
            or (generation_service and generation_service.has_active_work())
            or self.operations
            or outstanding_estimates()
            or has_active_manual_sends()
            or has_active_analytics_work()
            or has_active_agent_turns()
        )

    async def shutdown_async(self) -> None:
        """Drain admitted work before closure, deferring caller cancellation until cleanup finishes."""
        if self._shutdown_task is None:
            self._shutdown_task = asyncio.create_task(self._shutdown_runtime_async())
        cancellation: asyncio.CancelledError | None = None
        while not self._shutdown_task.done():
            try:
                await asyncio.shield(self._shutdown_task)
            except asyncio.CancelledError as error:
                cancellation = error
        self._shutdown_task.result()
        if cancellation is not None:
            raise cancellation

    async def _shutdown_runtime_async(self) -> None:
        """Finish retained requests without cancelling their offloaded writes."""
        service = peek_scenario_run_service()
        suite_execution_service = peek_scenario_suite_execution_service()
        generation_service = peek_prompt_generation_service()
        if suite_execution_service:
            suite_execution_service.stop_admission()
        if service:
            service.stop_admission()
        if generation_service:
            generation_service.stop_admission()
        errors: list[BaseException] = []
        try:
            # Before the apply, which can be waiting for detection to check every target.
            await stop_background_work_async()
        except (Exception, asyncio.CancelledError) as error:
            error.add_note("Runtime shutdown phase: background work.")
            errors.append(error)
        pending = self.operations | self.management_operations
        if self.apply_task is not None:
            pending.add(self.apply_task)
        results = await asyncio.gather(*pending, return_exceptions=True)
        errors.extend(result for result in results if isinstance(result, BaseException))
        self.state = "stopping"
        try:
            suite_execution_service = peek_scenario_suite_execution_service()
            if suite_execution_service:
                await suite_execution_service.shutdown_async()
        except (Exception, asyncio.CancelledError) as error:
            error.add_note("Runtime shutdown phase: scenario suite execution shutdown.")
            errors.append(error)
        try:
            service = peek_scenario_run_service()
            if service:
                await service.shutdown_async()
        except (Exception, asyncio.CancelledError) as error:
            error.add_note("Runtime shutdown phase: scenario service shutdown.")
            errors.append(error)
        try:
            await close_services_async()
        except (Exception, asyncio.CancelledError, BaseExceptionGroup) as error:
            errors.append(error)
        try:
            if get_analytics_service.cache_info().currsize:
                raise RuntimeError("Analytics closure did not finish; memory was not disposed.")
            if CentralMemory._memory_instance is not None:
                await CentralMemory.get_memory_instance().dispose_engine_async()
        except (Exception, asyncio.CancelledError) as error:
            error.add_note("Runtime shutdown phase: memory disposal.")
            errors.append(error)
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise BaseExceptionGroup("Runtime shutdown failed after draining admitted work.", errors)
