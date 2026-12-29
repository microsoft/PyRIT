# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Detect what every registered target supports, in the background.

The registry loads initializer files as separate modules, so the state the backend and the
``detect_target_capabilities`` initializer share lives here.
"""

import asyncio
import logging
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar

from pyrit.prompt_target import (
    PromptTarget,
    RoundRobinTarget,
    TargetConfiguration,
    discover_target_capabilities_async,
)
from pyrit.prompt_target.common.discover_target_capabilities import (
    DETECTION_TIMEOUT_SECONDS,
    exclusive_detection_async,
    get_detection_input_modalities,
    record_detection_failure,
    supports_capability_probes,
)
from pyrit.registry import TargetRegistry, is_private_entry

logger = logging.getLogger(__name__)

_start_signal: ContextVar[asyncio.Event | None] = ContextVar("capability_detection_start_signal", default=None)
# Keeps the running detection referenced, so it isn't garbage collected, and limits it to one per process.
_detection: asyncio.Task[None] | None = None


@contextmanager
def defer_capability_detection() -> Generator[Callable[[], None], None, None]:
    """
    Hold detection started inside this block until the yielded function is called.

    Waiting covers targets that later initializers register and, on the backend, the saved targets it restores
    after the initializers run.

    Inside another such block, that block decides when detection starts.

    Yields:
        Callable[[], None]: Starts the held detection. If it's never called, nothing is sent.
    """
    if _start_signal.get() is not None:
        yield lambda: None
        return
    signal = asyncio.Event()
    token = _start_signal.set(signal)
    try:
        yield signal.set
    finally:
        _start_signal.reset(token)


def start_capability_detection() -> asyncio.Task[None]:
    """
    Start detecting every registered target in the background, replacing a detection that is still running.

    Returns:
        asyncio.Task[None]: The running detection.
    """
    global _detection
    if _detection is not None and not _detection.done():
        _detection.cancel()
    _detection = asyncio.create_task(
        _detect_all_async(registry=TargetRegistry.get_registry_singleton(), start_signal=_start_signal.get())
    )
    return _detection


async def _detect_all_async(*, registry: TargetRegistry, start_signal: asyncio.Event | None) -> None:
    """
    Detect each registered target once, then combine the results of each round robin's inner targets.

    Args:
        registry (TargetRegistry): The registry whose targets are checked. Detection stops when
            reinitialization replaces it.
        start_signal (asyncio.Event | None): Set when detection may start, or None to start now.
    """
    if start_signal is not None:
        await start_signal.wait()
    starting = {target: target.configuration for target in _get_target_names(registry)}
    to_check = [target for target in starting if supports_capability_probes(target)]
    logger.info(f"Detecting the capabilities of {len(to_check)} targets in the background")
    detected: set[PromptTarget] = set()
    for target in to_check:
        if TargetRegistry.get_registry_singleton() is not registry:
            logger.info("Capability detection stopped because PyRIT was reinitialized.")
            return
        name = _get_target_names(registry).get(target)
        # A target can be deleted while it waits its turn.
        if name is not None and await _detect_async(target=target, name=name, starting=starting[target]):
            detected.add(target)

    names = _get_target_names(registry)
    for round_robin in [target for target in names if isinstance(target, RoundRobinTarget)]:
        async with exclusive_detection_async(targets=[round_robin]):
            if round_robin.configuration is not starting.get(round_robin, round_robin.configuration):
                # A user's detection of the round robin is newer than its inner targets' results.
                continue
            _combine_inner_results(round_robin=round_robin, names=names, detected=detected)
    logger.info(f"Detected the capabilities of {len(detected)} of {len(to_check)} targets")


def _get_target_names(registry: TargetRegistry) -> dict[PromptTarget, str]:
    """
    Name each registered target and each inner target of a round robin once, skipping private entries.

    Returns:
        dict[PromptTarget, str]: What to call each target.
    """
    names: dict[PromptTarget, str] = {}
    for entry in registry.instances.get_all_instances():
        if not is_private_entry(entry):
            names.setdefault(entry.instance, entry.name)
    for round_robin in [target for target in names if isinstance(target, RoundRobinTarget)]:
        for index, inner in enumerate(round_robin.inner_targets, start=1):
            names.setdefault(inner, f"{names[round_robin]} (inner target {index})")
    return names


async def _detect_async(*, target: PromptTarget, name: str, starting: TargetConfiguration) -> bool:
    """
    Check one target and apply what it supports, or record why that failed.

    Args:
        target (PromptTarget): The target to check.
        name (str): What to call it in the log.
        starting (TargetConfiguration): Its configuration when this detection of every target started.

    Returns:
        bool: Whether the target now has detected capabilities.
    """
    async with exclusive_detection_async(targets=[target]):
        if target.configuration is not starting:
            # A user's detection already checked it since then.
            return True
        try:
            with record_detection_failure(target=target):
                async with asyncio.timeout(DETECTION_TIMEOUT_SECONDS):
                    capabilities = await discover_target_capabilities_async(
                        target=target, test_modalities=get_detection_input_modalities(), raise_on_error=True
                    )
        except Exception:
            _log_failure(target=target, name=name)
            return False
        if target.configuration is not starting:
            # Keep a change made during the checks, since the result doesn't include it.
            return True
        target.apply_detected_capabilities(capabilities=capabilities)
        return True


def _combine_inner_results(
    *, round_robin: RoundRobinTarget, names: dict[PromptTarget, str], detected: set[PromptTarget]
) -> None:
    """
    Apply what every inner target supports to the round robin, without sending requests again.

    Args:
        round_robin (RoundRobinTarget): The round robin to update.
        names (dict[PromptTarget, str]): What to call each target.
        detected (set[PromptTarget]): The targets whose detection finished.
    """
    checkable = [inner for inner in round_robin.inner_targets if supports_capability_probes(inner)]
    if not checkable:
        return
    if any(inner not in detected for inner in checkable):
        # The round robin reports its inner targets' errors.
        return
    try:
        with record_detection_failure(target=round_robin):
            capabilities = round_robin.aggregate_capabilities(
                child_capabilities=[inner.capabilities for inner in round_robin.inner_targets]
            )
    except ValueError:
        _log_failure(target=round_robin, name=names[round_robin])
        return
    round_robin.apply_detected_capabilities(capabilities=capabilities)


def _log_failure(*, target: PromptTarget, name: str) -> None:
    reason = target.capability_detection_error or "Its credentials changed during detection."
    logger.warning(f"Kept the capabilities of target '{name}': {reason}")
