# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Explicit lifecycle for backend-owned cached services."""

import asyncio

from pyrit.backend.services.agent_service import get_agent_service
from pyrit.backend.services.analytics_service import close_analytics_service_async, get_analytics_service
from pyrit.backend.services.attack_service import get_attack_service
from pyrit.backend.services.converter_service import get_converter_service
from pyrit.backend.services.dataset_service import get_dataset_service
from pyrit.backend.services.initializer_service import get_initializer_service
from pyrit.backend.services.manual_send_scheduler import get_manual_send_scheduler
from pyrit.backend.services.message_send_service import get_message_send_service
from pyrit.backend.services.prompt_generation_service import reset_prompt_generation_service_async
from pyrit.backend.services.scenario_run_service import reset_scenario_run_service_async
from pyrit.backend.services.scenario_service import get_scenario_service
from pyrit.backend.services.scenario_suite_execution_service import (
    reset_scenario_suite_execution_service_async,
)
from pyrit.backend.services.scorer_service import get_scorer_service
from pyrit.backend.services.target_service import get_target_service
from pyrit.backend.services.technique_service import get_technique_service
from pyrit.registry import TargetRegistry
from pyrit.setup.background_initializers import stop_background_initializers_async


def outstanding_estimates() -> int:
    """Return outstanding work without constructing unused services."""
    return get_scenario_service().outstanding_estimates() if get_scenario_service.cache_info().currsize else 0


def has_active_manual_sends() -> bool:
    """Return whether accepted sends remain, even after their HTTP requests have finished."""
    return bool(get_manual_send_scheduler.cache_info().currsize and get_manual_send_scheduler().has_active_work())


def has_active_analytics_work() -> bool:
    """Return whether analytics still owns work, including cleanup after an HTTP timeout."""
    return bool(get_analytics_service.cache_info().currsize and get_analytics_service().has_active_work)


def has_active_agent_turns() -> bool:
    """Return whether an agent turn is still running, even after its HTTP request has finished."""
    return bool(get_agent_service.cache_info().currsize and get_agent_service().has_active_work())


async def close_services_async() -> None:
    """Close existing resources, then invalidate cached registry and memory references."""
    errors: list[BaseException] = []
    for operation_name, close in (
        # First, while the memory and registries they use are still open.
        ("background initializers", stop_background_initializers_async),
        ("capability detection", _stop_capability_detection_async),
        ("cached backend services", _close_cached_services_async),
        ("analytics service", close_analytics_service_async),
    ):
        try:
            await close()
        except (Exception, asyncio.CancelledError) as error:
            error.add_note(f"Failed to close {operation_name}.")
            errors.append(error)
    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise BaseExceptionGroup("Backend service closure failed.", errors)


async def _stop_capability_detection_async() -> None:
    await TargetRegistry.get_registry_singleton().stop_capability_detection_async()


async def _close_cached_services_async() -> None:
    if get_manual_send_scheduler.cache_info().currsize:
        get_manual_send_scheduler().stop_admission()
    try:
        try:
            if get_message_send_service.cache_info().currsize:
                await get_message_send_service().shutdown_async()
        finally:
            # Turns are saved as interrupted while memory is still open.
            if get_agent_service.cache_info().currsize:
                await get_agent_service().shutdown_async()
    finally:
        try:
            if get_scenario_service.cache_info().currsize:
                await get_scenario_service().close_async()
            if get_converter_service.cache_info().currsize:
                await get_converter_service().close_async()
            await reset_scenario_suite_execution_service_async()
            await reset_scenario_run_service_async()
            await reset_prompt_generation_service_async()
        finally:
            for factory in (
                get_agent_service,
                get_attack_service,
                get_converter_service,
                get_dataset_service,
                get_initializer_service,
                get_manual_send_scheduler,
                get_message_send_service,
                get_scenario_service,
                get_scorer_service,
                get_target_service,
                get_technique_service,
            ):
                factory.cache_clear()
