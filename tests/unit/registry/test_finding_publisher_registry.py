# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from collections.abc import Iterator

import pytest

from pyrit.models import ComponentIdentifier, FindingPublishDestination, FindingPublishedItem, FindingPublisherInfo
from pyrit.output import AzureDevOpsFindingPublisher, FindingPublisher
from pyrit.registry import FindingPublisherRegistry
from pyrit.setup.initialization import reset_setup_registries


class _Publisher(FindingPublisher):
    def __init__(self, *, label: str = "Folder") -> None:
        self._label = label

    @property
    def info(self) -> FindingPublisherInfo:
        return FindingPublisherInfo(destination_label=self._label, destination_hint="Name a folder.")

    def _build_identifier(self) -> ComponentIdentifier:
        return ComponentIdentifier.of(self, params={"label": self._label})

    async def _open_destination_async(
        self, *, destination: str, deadline: float | None
    ) -> tuple[FindingPublishDestination, object]:
        raise NotImplementedError

    async def _create_item_async(self, **kwargs: object) -> FindingPublishedItem:  # type: ignore[override]
        raise NotImplementedError


@pytest.fixture
def registry() -> Iterator[FindingPublisherRegistry]:
    FindingPublisherRegistry.reset_registry_singleton()
    yield FindingPublisherRegistry.get_registry_singleton()
    FindingPublisherRegistry.reset_registry_singleton()


def test_register_holds_a_publisher_by_name(registry: FindingPublisherRegistry) -> None:
    publisher = _Publisher()

    registry.instances.register(publisher, name="folder")

    assert registry.instances.get("folder") is publisher
    assert registry.instances.get_names() == ["folder"]


def test_register_replaces_a_publisher_only_when_asked(registry: FindingPublisherRegistry) -> None:
    registry.instances.register(_Publisher(), name="folder")
    replacement = _Publisher(label="Parent")

    with pytest.raises(ValueError, match="folder"):
        registry.instances.register(replacement, name="folder")
    registry.instances.register(replacement, name="folder", replace=True)

    assert registry.instances.get("folder") is replacement


def test_register_rejects_anything_but_a_publisher(registry: FindingPublisherRegistry) -> None:
    with pytest.raises(TypeError, match="FindingPublisher"):
        registry.instances.register(object(), name="folder")  # type: ignore[arg-type]


def test_registry_offers_no_publisher_classes_to_build(registry: FindingPublisherRegistry) -> None:
    # Loading the adapter must not put its constructor in the catalog: no form can supply its field map.
    assert AzureDevOpsFindingPublisher.__name__ not in registry.get_class_names()
    assert registry.get_class_names() == []
    assert registry.get_all_registered_class_metadata() == []


def test_reset_setup_registries_drops_registered_publishers(registry: FindingPublisherRegistry) -> None:
    registry.instances.register(_Publisher(), name="folder")

    reset_setup_registries()

    assert FindingPublisherRegistry.get_registry_singleton() is not registry
    assert FindingPublisherRegistry.get_registry_singleton().instances.get_names() == []
