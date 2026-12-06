# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Finding publisher registry for PyRIT.

Holds the ``FindingPublisher`` instances a deployment offers, by name. CoPyRIT shows **Publish findings** only when
one is registered. Publishers are configured in code, such as an initializer, so the registry has no buildable class
catalog.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pyrit.registry.registry import InstanceHoldingRegistry
from pyrit.registry.registry_metadata import RegistryMetadata

if TYPE_CHECKING:
    from pyrit.output import FindingPublisher


@dataclass(frozen=True)
class FindingPublisherMetadata(RegistryMetadata):
    """Metadata describing a ``FindingPublisher`` class. The registry catalogs none."""


class FindingPublisherRegistry(InstanceHoldingRegistry["FindingPublisher", FindingPublisherMetadata]):
    """
    Registry that holds configured ``FindingPublisher`` instances under ``instances``.

    Register a publisher from an initializer with ``instances.register(publisher, name=...)``. A publisher needs
    configuration that no form can supply, such as a field map, so the class catalog stays empty.
    """

    def _base_type(self) -> type[FindingPublisher]:
        """Return ``FindingPublisher``, imported lazily, which ``instances.register`` checks against."""
        from pyrit.output import FindingPublisher

        return FindingPublisher

    def _discover(self) -> None:
        """Register no classes, so no publisher constructor is offered for building from user input."""

    def _metadata_class(self) -> type[FindingPublisherMetadata]:
        """Return ``FindingPublisherMetadata``."""
        return FindingPublisherMetadata
