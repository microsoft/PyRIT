# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Target registry for PyRIT.

A single registry for ``PromptTarget`` that both:

- **builds** targets from a type name plus arguments — discovering target classes,
  deriving their ``Parameter`` contract from the constructor enriched by
  ``TargetIdentifier``'s build markers, and constructing instances via the shared
  resolver (so a multi-target such as ``RoundRobinTarget`` can be built by passing
  a list of ``targets`` registry names), and
- **holds** pre-configured target instances registered via initializers or the
  backend.

It is a ``Registry``: the registry's own surface (``get_class``,
``get_class_names``, ``get_all_registered_class_metadata``, ``create_instance``)
is the buildable class catalog. Pre-configured instances live under the
``instances`` property (``register``, ``get``, ``get_all_instances``,
``get_names``), a ``DefaultInstanceRegistry``.
"""

from __future__ import annotations

import asyncio
import logging
import traceback
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, cast

from pyrit.common.apply_defaults import keep_unset
from pyrit.common.background_jobs import BackgroundJobs, JobEnding
from pyrit.models import TargetIdentifier
from pyrit.registry.instance_registry import is_private_entry
from pyrit.registry.registry import InstanceHoldingRegistry
from pyrit.registry.registry_metadata import RegistryMetadata
from pyrit.registry.resolution import resolve_constructor_args

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import ModuleType

    from pyrit.common.background_jobs import JobResult, JobState
    from pyrit.models import TargetCapabilities
    from pyrit.prompt_target import PromptTarget
    from pyrit.registry.instance_registry import RegistryEntry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TargetMetadata(RegistryMetadata):
    """
    Metadata describing a registered ``PromptTarget`` class.

    Carries the derived ``parameters`` build contract (the same list the resolver
    consumes to build an instance) and, via ``class_attributes`` on the base, the
    target's declarative auth facts. ``supported_auth_modes`` is projected from
    those rather than stored, so the entry can never drift from the class. Use
    ``TargetRegistry.get_class()`` to get the actual class or ``create_instance()``
    to build a configured instance.
    """

    @property
    def supported_auth_modes(self) -> tuple[str, ...]:
        """Auth modes this target type accepts (e.g. ``"api_key"``, ``"identity"``)."""
        # TargetIdentifier projects this from PromptTarget's typed supported_auth_modes class attribute.
        auth_modes = cast("tuple[str, ...] | None", self.class_attributes.get("supported_auth_modes"))
        return tuple(auth_modes or ())


@dataclass(eq=False, kw_only=True)
class _CapabilityDetection:
    """
    One target's detection, queued or running.

    Attributes:
        name: The name the target was queued under.
        queued_first: The detections that a round robin's inner targets already have ahead of this one.
        before: What the target looked like when its checks started, to tell whether it changed since.
        error: Why detection failed.
        failed_inner: The inner target whose check failed, if that is what stopped a round robin's detection.
    """

    name: str
    queued_first: Mapping[PromptTarget, _CapabilityDetection]
    before: tuple[object, ...] | None = None
    error: Exception | None = None
    failed_inner: PromptTarget | None = None


class TargetRegistry(InstanceHoldingRegistry["PromptTarget", TargetMetadata]):
    """
    Registry that discovers, builds, and holds ``PromptTarget`` instances.

    Discovers all concrete ``PromptTarget`` subclasses exported from
    ``pyrit.prompt_target`` (keyed by their exact class name, e.g.
    ``"OpenAIChatTarget"``) for the buildable catalog. Pre-configured instances
    registered via initializers or the backend are held under the ``instances``
    property.

    Building a multi-target resolves its arguments through the shared resolver, so
    a ``RoundRobinTarget`` can be constructed by passing a list of ``targets`` that
    name targets already held under ``instances``.
    """

    def __init__(self, *, lazy_discovery: bool = True) -> None:
        """
        Initialize the registry and its typed ``instances`` container.

        Args:
            lazy_discovery (bool): If True, class discovery is deferred until first
                access. If False, discovery runs immediately.
        """
        super().__init__(
            lazy_discovery=lazy_discovery,
            reserved_instance_names={"types"},
        )
        self._detections = self._create_detection_jobs()

    def _base_type(self) -> type[PromptTarget]:
        """Return the ``PromptTarget`` base class, imported lazily."""
        from pyrit.prompt_target import PromptTarget

        return PromptTarget

    def _discovery_package(self) -> ModuleType:
        """Return the ``pyrit.prompt_target`` package scanned for target classes."""
        from pyrit import prompt_target

        return prompt_target

    def _identifier_type(self) -> type[TargetIdentifier]:
        """Return ``TargetIdentifier`` so its ``Param.*`` markers drive derivation."""
        return TargetIdentifier

    def _metadata_class(self) -> type[TargetMetadata]:
        """Return ``TargetMetadata``; the base populates it from the common fields."""
        return TargetMetadata

    def get_credential_parameter_names(self, name: str) -> frozenset[str]:
        """
        Return the names of a target class's credential parameters.

        A target's credentials are the parameters its class marks ``sensitive``, such as ``api_key``,
        ``sas_token``, or ``github_token``.

        Args:
            name (str): The catalog name of the target class.

        Returns:
            frozenset[str]: The credential parameter names, or none for an unknown class.
        """
        metadata = self.get_registered_class_metadata(name)
        return (
            frozenset(parameter.name for parameter in metadata.parameters if parameter.sensitive)
            if metadata
            else frozenset()
        )

    async def create_instance_async(
        self,
        *,
        name: str,
        params: Mapping[str, object],
        external_input: bool = False,
        allowed_path_params: frozenset[str] = frozenset(),
    ) -> PromptTarget:
        """
        Build a target through its ``create_async``, so slow setup it needs runs off the calling event loop.

        The arguments are resolved as ``create_instance`` resolves them or, with ``external_input``, as
        ``create_instance_from_external_input`` does, so the target gets the values its constructor will.

        External input can choose where the target sends requests, and a default can hold a credential from this
        server. So connection settings the input leaves out never come from a default registered with
        ``set_default_value``.

        Args:
            name (str): The catalog name to build.
            params (Mapping[str, object]): The constructor arguments.
            external_input (bool): Whether ``params`` come from an external caller such as a REST request.
                Defaults to False.
            allowed_path_params (frozenset[str]): External parameters that can name a server file or folder but
                that the caller has made safe. Defaults to none.

        Returns:
            PromptTarget: The new target, not registered.

        Raises:
            KeyError: If the name is not registered.
            ValueError: If an argument can't be resolved or coerced for the target's constructor.
        """
        cls = self.get_class(name)
        resolved = resolve_constructor_args(
            cls=cls,
            raw_args=dict(params),
            identifier_type=self._identifier_type(),
            external_input=external_input,
            seam_base_type=self._seam_base_type(),
            allowed_path_params=allowed_path_params,
        )
        if not external_input:
            return await cls.create_async(**resolved)
        connection_settings = cls.COPY_LOCKED_PARAMETER_NAMES | cls.server_fallback_parameters.keys()
        with keep_unset(class_type=cls, parameter_names=connection_settings):
            return await cls.create_async(**resolved)

    def start_capability_detection(self, *, name: str) -> RegistryEntry[PromptTarget]:
        """
        Queue the detection of what a registered target supports, and return without waiting for it.

        Detection sends the target test requests and applies the result. Targets are checked one at a time, in the
        order they were queued, and one that is already queued or being checked isn't queued again. If detection
        fails, the target keeps its capabilities and says why in ``capability_detection_error``.

        A round robin gets what all of its inner targets support; the inner targets themselves don't change. It uses
        the results of inner targets that were queued before it, so queue it last.

        Args:
            name (str): The registered name of the target.

        Returns:
            RegistryEntry[PromptTarget]: The entry of the target.

        Raises:
            LookupError: If no target has that name.
            ValueError: If this type of composite target can't be checked.
        """
        entry = self.instances.get_entry(name)
        if entry is None:
            raise LookupError(f"Target '{name}' is not registered.")
        self._queue_detection(name=name, target=entry.instance)
        return entry

    def get_capability_detection_state(self, target: PromptTarget) -> JobState | None:
        """
        Look up whether a target is waiting for detection or being checked.

        Returns:
            JobState | None: The state, or None when no detection is queued.
        """
        return self._detections.get_state(target)

    async def detect_capabilities_async(self, *, name: str) -> RegistryEntry[PromptTarget]:
        """
        Detect what a registered target supports, and wait for the result.

        This queues the target like ``start_capability_detection``, or waits for the detection it already has.
        Cancelling the caller doesn't stop the detection.

        Args:
            name (str): The registered name of the target.

        Returns:
            RegistryEntry[PromptTarget]: The entry of the updated target.

        Raises:
            LookupError: If no target has that name.
            ValueError: If this type of composite target can't be checked.
            Exception: What stopped the detection, such as a ``CapabilityDiscoveryError`` if a check was inconclusive.
        """
        entry = self.instances.get_entry(name)
        if entry is None:
            raise LookupError(f"Target '{name}' is not registered.")
        detection = self._queue_detection(name=name, target=entry.instance)
        await self._detections.wait_async(entry.instance)
        if detection.error is not None:
            raise detection.error
        return entry

    async def detect_all_capabilities_async(self) -> None:
        """
        Detect the capabilities of every registered target, and wait until all are checked. Failures are logged.

        Private targets and targets without capability checks are skipped. Round robins come last and use the
        results of their inner targets.
        """
        from pyrit.prompt_target import RoundRobinTarget
        from pyrit.prompt_target.common.discover_target_capabilities import supports_capability_probes

        names: dict[PromptTarget, str] = {}
        for entry in self.instances.get_all_instances():
            if not is_private_entry(entry):
                names.setdefault(entry.instance, entry.name)
        detections: dict[PromptTarget, _CapabilityDetection] = {}
        for target in sorted(names, key=lambda target: isinstance(target, RoundRobinTarget)):
            sources = target.inner_targets if isinstance(target, RoundRobinTarget) else [target]
            if any(supports_capability_probes(source) for source in sources):
                detections[target] = self._queue_detection(name=names[target], target=target)
        for target in detections:
            await self._detections.wait_async(target)
        failed = sum(detection.error is not None for detection in detections.values())
        logger.info(f"Detected the capabilities of {len(detections) - failed} targets; {failed} failed")

    async def stop_capability_detection_async(self) -> None:
        """Stop the detections that are queued or running, and wait until they have stopped."""
        detections, self._detections = self._detections, self._create_detection_jobs()
        await detections.shutdown_async()

    @staticmethod
    def _create_detection_jobs() -> BackgroundJobs[PromptTarget, _CapabilityDetection]:
        # One at a time, so a target is never checked twice at once and a round robin comes after its inner targets.
        return BackgroundJobs(name="Capability detections", max_running=1)

    def _queue_detection(self, *, name: str, target: PromptTarget) -> _CapabilityDetection:
        from pyrit.prompt_target import RoundRobinTarget

        queued = self._detections.get(target)
        if queued is not None:
            return queued
        inner_targets = getattr(target, "inner_targets", None) or []
        if inner_targets and not isinstance(target, RoundRobinTarget):
            raise ValueError("Capability detection is not supported for this composite target type.")
        detection = _CapabilityDetection(
            name=name,
            queued_first={
                inner: ahead for inner in inner_targets if (ahead := self._detections.get(inner)) is not None
            },
        )
        with self._detections.reserve(target):
            self._detections.start(
                key=target,
                job=detection,
                run=partial(self._check_target_async, target=target, detection=detection),
                finish=partial(self._finish_detection_async, target=target, detection=detection),
            )
        return detection

    async def _check_target_async(self, *, target: PromptTarget, detection: _CapabilityDetection) -> TargetCapabilities:
        """
        Find out what a target supports, by sending it or its inner targets test requests.

        Returns:
            TargetCapabilities: What the target supports.

        Raises:
            LookupError: If the target isn't registered anymore.
            CapabilityDiscoveryError: If a check was inconclusive.
            ValueError: If a target can't be checked.
            TimeoutError: If the checks took too long.
        """
        from pyrit.prompt_target.common.discover_target_capabilities import DETECTION_TIMEOUT_SECONDS

        if not self._is_registered(target):
            raise LookupError("The target isn't registered anymore.")
        detection.before = self._describe_for_changes(target)

        async def check_async(checked: PromptTarget) -> TargetCapabilities:
            if checked is target:
                return await self._discover_async(target)
            try:
                return await self._check_inner_target_async(inner=checked, detection=detection)
            except Exception:
                detection.failed_inner = checked
                raise

        async with asyncio.timeout(DETECTION_TIMEOUT_SECONDS):
            return await target.discover_capabilities_async(check_async=check_async)

    async def _check_inner_target_async(
        self, *, inner: PromptTarget, detection: _CapabilityDetection
    ) -> TargetCapabilities:
        """
        Use the result an inner target got while this detection waited, or check it and record a failure on it.

        Returns:
            TargetCapabilities: What the inner target supports.

        Raises:
            CapabilityDiscoveryError: If its own detection failed, or a check was inconclusive.
            ValueError: If it can't be checked.
        """
        from pyrit.prompt_target.common.discover_target_capabilities import (
            CapabilityDiscoveryError,
            describe_detection_failure,
            get_credential_generations,
        )

        own = detection.queued_first.get(inner)
        if own is not None:
            # Not the inner target's recorded error, because new credentials clear that.
            if own.error is not None:
                raise CapabilityDiscoveryError(describe_detection_failure(target=inner, error=own.error))
            return inner.capabilities
        generations = get_credential_generations(inner)
        try:
            capabilities = await self._discover_async(inner)
        except Exception as error:
            if get_credential_generations(inner) == generations:
                inner.record_capability_detection_error(reason=describe_detection_failure(target=inner, error=error))
            raise
        inner.record_capability_detection_error(reason=None)
        return capabilities

    @staticmethod
    async def _discover_async(target: PromptTarget) -> TargetCapabilities:
        from pyrit.prompt_target import discover_target_capabilities_async
        from pyrit.prompt_target.common.discover_target_capabilities import get_detection_input_modalities

        return await discover_target_capabilities_async(
            target=target, test_modalities=get_detection_input_modalities(), raise_on_error=True
        )

    async def _finish_detection_async(
        self, result: JobResult[TargetCapabilities], *, target: PromptTarget, detection: _CapabilityDetection
    ) -> None:
        """Apply what the checks found, or record why there is no result, unless the target changed meanwhile."""
        from pyrit.prompt_target.common.discover_target_capabilities import (
            CapabilityDiscoveryError,
            describe_detection_failure,
        )

        if result.ending in (JobEnding.STOPPED, JobEnding.INTERRUPTED):
            detection.error = CapabilityDiscoveryError("Capability detection was stopped before it finished.")
            logger.info(f"Stopped detecting the capabilities of target '{detection.name}'")
            return
        changed = detection.before is not None and detection.before != self._describe_for_changes(target)
        if changed:
            detection.error = FileExistsError(
                "The target changed during capability detection, so the result wasn't used. Detect it again."
            )
            reason = str(detection.error)
        elif result.error is not None:
            detection.error = result.error
            reason = describe_detection_failure(target=target, error=result.error)
            # Only where each error came from, because its own text can hold the target's credentials.
            error: BaseException | None = result.error
            while error is not None:
                frames = "".join(traceback.format_tb(error.__traceback__)).rstrip()
                logger.debug(f"{type(error).__name__} while detecting target '{detection.name}':\n{frames}")
                error = error.__cause__
        else:
            target.apply_detected_capabilities(capabilities=cast("TargetCapabilities", result.value))
            return
        inner = detection.failed_inner
        # A round robin shows what its inner target recorded, so it's gone once that target works again.
        shown = inner is not None and inner.capability_detection_error is not None
        target.record_capability_detection_error(reason=None if shown else reason)
        logger.warning(
            f"Kept the capabilities of target '{detection.name}': {target.capability_detection_error or reason}"
        )

    def _is_registered(self, target: PromptTarget) -> bool:
        """
        Check whether a target is still registered, under any name.

        Returns:
            bool: True while an entry holds this instance.
        """
        return any(entry.instance is target for entry in self.instances.get_all_instances())

    def _describe_for_changes(self, target: PromptTarget) -> tuple[object, ...]:
        """
        Describe everything a detection result depends on.

        Returns:
            tuple[object, ...]: Equal to an earlier description only if none of it changed.
        """
        from pyrit.prompt_target.common.discover_target_capabilities import get_credential_generations

        involved = [target, *getattr(target, "inner_targets", [])]
        return (
            self._is_registered(target),
            involved,
            [member.configuration for member in involved],
            get_credential_generations(target),
        )
