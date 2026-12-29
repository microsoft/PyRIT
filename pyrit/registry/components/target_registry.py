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
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from pyrit.models import TargetIdentifier
from pyrit.registry.instance_registry import is_private_entry
from pyrit.registry.registry import InstanceHoldingRegistry
from pyrit.registry.registry_metadata import RegistryMetadata
from pyrit.registry.resolution import resolve_constructor_args

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping
    from types import ModuleType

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
        return await cls.create_async(**resolved)

    async def detect_capabilities_async(self, *, name: str) -> RegistryEntry[PromptTarget]:
        """
        Detect what a registered target supports by sending it test requests, and apply the result.

        A round robin gets what all of its inner targets support; the inner targets themselves don't change.
        Detections of the same target take turns, and one that waited for another reuses its result. If
        detection fails, the target keeps its capabilities and records why in ``capability_detection_error``.

        Args:
            name (str): The registered name of the target.

        Returns:
            RegistryEntry[PromptTarget]: The entry of the updated target.

        Raises:
            LookupError: If no target has that name.
            ValueError: If this type of composite target can't be checked.
            FileExistsError: If the target changed during detection, or another detection of it didn't finish in time.
            CapabilityDiscoveryError: If a check was inconclusive.
            TimeoutError: If detection took too long.
        """
        target = self.instances.get(name)
        if target is None:
            raise LookupError(f"Target '{name}' is not registered.")
        return await self._detect_capabilities_async(name=name, target=target)

    async def detect_all_capabilities_async(self) -> None:
        """
        Detect the capabilities of every registered target, one at a time, logging the ones that fail.

        Private targets and targets without capability checks are skipped. Round robins come last and reuse the
        results of their inner targets. A target whose configuration changes before its turn, such as one a user
        just checked, isn't checked again.
        """
        from pyrit.prompt_target import RoundRobinTarget
        from pyrit.prompt_target.common.discover_target_capabilities import supports_capability_probes

        names: dict[PromptTarget, str] = {}
        for entry in self.instances.get_all_instances():
            if not is_private_entry(entry):
                names.setdefault(entry.instance, entry.name)
        starting = {target: target.configuration for target in names}
        # Inner targets without checks keep what they declare.
        known: set[PromptTarget] = set()
        failed: set[PromptTarget] = set()
        for target in sorted(names, key=lambda target: isinstance(target, RoundRobinTarget)):
            sources = target.inner_targets if isinstance(target, RoundRobinTarget) else [target]
            if (
                not any(supports_capability_probes(source) for source in sources)
                or self.instances.get(names[target]) is not target
            ):
                continue
            if not failed.isdisjoint(sources):
                # The round robin reports its inner target's error.
                continue
            known.update(source for source in sources if not supports_capability_probes(source))
            try:
                if target.configuration is starting[target]:
                    await self._detect_capabilities_async(name=names[target], target=target, known=known)
                known.add(target)
            except Exception:
                failed.add(target)
                reason = target.capability_detection_error or "It changed during detection."
                logger.warning(f"Kept the capabilities of target '{names[target]}': {reason}")
        logger.info(f"Detected target capabilities; {len(failed)} targets failed")

    async def _detect_capabilities_async(
        self, *, name: str, target: PromptTarget, known: Collection[PromptTarget] = ()
    ) -> RegistryEntry[PromptTarget]:
        """
        Detect one target's capabilities once no other detection uses it or its inner targets.

        Args:
            name (str): The registered name of the target.
            target (PromptTarget): The target registered under that name.
            known (Collection[PromptTarget]): Inner targets whose current capabilities are used without checking.

        Returns:
            RegistryEntry[PromptTarget]: The entry of the updated target.

        Raises:
            ValueError: If this type of composite target can't be checked.
            FileExistsError: If the target changed during detection, or another detection of it didn't finish in time.
            TimeoutError: If detection took too long.
        """
        from pyrit.prompt_target import RoundRobinTarget
        from pyrit.prompt_target.common.discover_target_capabilities import (
            DETECTION_TIMEOUT_SECONDS,
            exclusive_detection_async,
            record_detection_failure,
        )

        if getattr(target, "inner_targets", None) and not isinstance(target, RoundRobinTarget):
            raise ValueError("Capability detection is not supported for this composite target type.")
        sources = list(target.inner_targets) if isinstance(target, RoundRobinTarget) else [target]
        involved = [target, *sources]
        before_waiting = {source: source.configuration for source in involved}
        identity = target.get_identifier().hash
        waiting = True
        with record_detection_failure(target=target):
            try:
                async with asyncio.timeout(DETECTION_TIMEOUT_SECONDS), exclusive_detection_async(targets=involved):
                    waiting = False
                    capabilities: TargetCapabilities | None = None
                    if target.configuration is before_waiting[target]:
                        checked = {source for source in sources if source.configuration is not before_waiting[source]}
                        capabilities = await self._check_sources_async(
                            target=target, sources=sources, known=checked.union(known)
                        )
                    entry = self.instances.get_entry(name)
                    if entry is None or entry.instance is not target or target.get_identifier().hash != identity:
                        raise FileExistsError(
                            "The target changed during capability detection. Refresh the target registry."
                        )
                    if capabilities is not None:
                        target.apply_detected_capabilities(capabilities=capabilities)
                    return entry
            except TimeoutError as error:
                if waiting:
                    raise FileExistsError(
                        "Another capability detection of this target is still running. Try again later."
                    ) from error
                raise

    @staticmethod
    async def _check_sources_async(
        *, target: PromptTarget, sources: list[PromptTarget], known: Collection[PromptTarget]
    ) -> TargetCapabilities:
        """
        Send test requests to the target, or to each inner target of a round robin that isn't known.

        Returns:
            TargetCapabilities: What the target supports.

        Raises:
            FileExistsError: If the target, an inner target, or their credentials changed meanwhile.
            CapabilityDiscoveryError: If a check was inconclusive.
            ValueError: If a target can't be checked.
        """
        from pyrit.prompt_target import RoundRobinTarget, discover_target_capabilities_async
        from pyrit.prompt_target.common.discover_target_capabilities import (
            CapabilityDiscoveryError,
            get_credential_generations,
            get_detection_input_modalities,
            record_detection_failure,
        )

        configurations = [source.configuration for source in [target, *sources]]
        generations = get_credential_generations(target)
        results: list[TargetCapabilities] = []
        for index, source in enumerate(sources, start=1):
            if source in known:
                results.append(source.capabilities)
                continue
            try:
                with record_detection_failure(target=source):
                    results.append(
                        await discover_target_capabilities_async(
                            target=source, test_modalities=get_detection_input_modalities(), raise_on_error=True
                        )
                    )
            except (CapabilityDiscoveryError, ValueError) as error:
                if not isinstance(target, RoundRobinTarget):
                    raise
                error_type = CapabilityDiscoveryError if isinstance(error, CapabilityDiscoveryError) else ValueError
                raise error_type(f"Child {index} ({type(source).__name__}): {error}") from error
        if (
            any(
                source.configuration is not configuration
                for source, configuration in zip([target, *sources], configurations, strict=True)
            )
            or get_credential_generations(target) != generations
            or (isinstance(target, RoundRobinTarget) and target.inner_targets != sources)
        ):
            raise FileExistsError("The target changed during capability detection. Refresh the target registry.")
        return (
            target.aggregate_capabilities(child_capabilities=results)
            if isinstance(target, RoundRobinTarget)
            else results[0]
        )
