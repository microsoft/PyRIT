# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from collections.abc import Iterator

import pytest

from pyrit.output import WorkItemField, WorkItemFieldKind, WorkItemFieldMap
from pyrit.registry import WorkItemPublisherRegistry
from pyrit.setup.initialization import reset_setup_registries
from unit.output.work_item_publisher.github_issues import BODY, FakeGitHub, GitHubIssuesPublisher

FIELD_MAP = WorkItemFieldMap(fields={}, body=WorkItemField(BODY, WorkItemFieldKind.RICH_TEXT))


def _publisher() -> GitHubIssuesPublisher:
    return GitHubIssuesPublisher(transport=FakeGitHub(repositories=["contoso/findings"]), field_map=FIELD_MAP)


@pytest.fixture
def registry() -> Iterator[WorkItemPublisherRegistry]:
    WorkItemPublisherRegistry.reset_registry_singleton()
    yield WorkItemPublisherRegistry.get_registry_singleton()
    WorkItemPublisherRegistry.reset_registry_singleton()


def test_register_holds_a_publisher_by_name(registry: WorkItemPublisherRegistry) -> None:
    publisher = _publisher()

    registry.instances.register(publisher, name="github")

    assert registry.instances.get("github") is publisher
    assert registry.instances.get_names() == ["github"]


def test_register_replaces_a_publisher_only_when_asked(registry: WorkItemPublisherRegistry) -> None:
    registry.instances.register(_publisher(), name="github")
    replacement = _publisher()

    with pytest.raises(ValueError, match="github"):
        registry.instances.register(replacement, name="github")
    registry.instances.register(replacement, name="github", replace=True)

    assert registry.instances.get("github") is replacement


def test_register_rejects_anything_but_a_publisher(registry: WorkItemPublisherRegistry) -> None:
    with pytest.raises(TypeError, match="WorkItemPublisher"):
        registry.instances.register(object(), name="github")  # type: ignore[arg-type]


def test_registry_offers_no_publisher_classes_to_build(registry: WorkItemPublisherRegistry) -> None:
    # A loaded concrete publisher stays out of the catalog: no form can supply its field map.
    assert GitHubIssuesPublisher.__name__ not in registry.get_class_names()
    assert registry.get_class_names() == []
    assert registry.get_all_registered_class_metadata() == []


def test_reset_setup_registries_drops_registered_publishers(registry: WorkItemPublisherRegistry) -> None:
    registry.instances.register(_publisher(), name="github")

    reset_setup_registries()

    assert WorkItemPublisherRegistry.get_registry_singleton() is not registry
    assert WorkItemPublisherRegistry.get_registry_singleton().instances.get_names() == []
