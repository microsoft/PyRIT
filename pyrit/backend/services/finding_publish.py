# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Check and publish an operation's selected findings with a registered work-item publisher."""

import logging
import os
from collections.abc import Awaitable
from functools import partial
from time import monotonic
from typing import Any, TypeVar
from uuid import UUID

from pydantic import AnyHttpUrl, TypeAdapter

from pyrit.backend.models.finding_publishers import (
    FindingPublishPreviewRequest,
    FindingPublishRequest,
    WorkItemPublisherListItem,
    WorkItemPublisherListResponse,
)
from pyrit.backend.models.operations import require_origin
from pyrit.backend.services.finding_export import conversation_link
from pyrit.models import FindingFields, WorkItemPublishPreview, WorkItemPublishRequester, WorkItemPublishResult
from pyrit.output import FindingSelection, WorkItemPublisher, WorkItemPublishError, build_finding_selection_async
from pyrit.registry import WorkItemPublisherRegistry
from pyrit.setup.finding_fields import get_active_finding_fields

T = TypeVar("T")

logger = logging.getLogger(__name__)

# The most findings one Check or Publish takes, counting sub-findings, so a publish fits in its time budget.
MAX_PUBLISH_FINDINGS = 100
# Each request's time budget from admission, within the 240 seconds that Front Door and ACA allow a request.
PUBLISH_BUDGET_SECONDS = 210
# The deployment's public origin, which evidence links written into other systems open.
PUBLIC_ORIGIN_VARIABLE = "PYRIT_PUBLIC_ORIGIN"

_ORIGIN_ADAPTER = TypeAdapter(AnyHttpUrl)


class WorkItemPublisherNotFoundError(LookupError):
    """Raised when no work-item publisher is registered under the requested name."""


class PublicOriginUnavailableError(RuntimeError):
    """Raised when ``PYRIT_PUBLIC_ORIGIN`` is unset or not an origin, so evidence links can't be built."""

    def __init__(self) -> None:
        """Initialize the error with what an administrator must do."""
        super().__init__(
            "Publishing needs the deployment's public address. Ask an administrator to set "
            f"{PUBLIC_ORIGIN_VARIABLE} to the deployment's origin, such as https://pyrit.example.com."
        )


def read_public_origin() -> AnyHttpUrl | None:
    """
    Read the deployment's public origin from ``PYRIT_PUBLIC_ORIGIN``.

    The origin comes from the deployment's settings, never from a request, because other people open the links
    built from it. A value that isn't an origin is logged and ignored, so only publishing fails.

    Returns:
        AnyHttpUrl | None: The origin, or None when it is unset or invalid.
    """
    value = os.getenv(PUBLIC_ORIGIN_VARIABLE, "").strip()
    if not value:
        return None
    try:
        return require_origin(_ORIGIN_ADAPTER.validate_python(value))
    except ValueError:  # Includes pydantic's ValidationError, whose message holds the value.
        logger.warning(
            "%s is not an origin, so publishing findings is unavailable. An origin is an http or https scheme and a "
            "host, with an optional port and no path, query, fragment or credentials, such as https://pyrit.example.com.",
            PUBLIC_ORIGIN_VARIABLE,
        )
        return None


def list_work_item_publishers() -> WorkItemPublisherListResponse:
    """
    List the registered work-item publishers by name, with how each presents itself.

    Returns:
        WorkItemPublisherListResponse: The publishers, sorted by name; empty when publishing isn't offered.
    """
    entries = WorkItemPublisherRegistry.get_registry_singleton().instances.get_all_instances()
    return WorkItemPublisherListResponse(
        items=[WorkItemPublisherListItem(name=entry.name, info=entry.instance.info) for entry in entries]
    )


async def preview_finding_publish_async(
    *, operation_id: UUID, request: FindingPublishPreviewRequest, public_origin: AnyHttpUrl | None
) -> WorkItemPublishPreview:
    """
    Show where each selected finding would go, without writing anything.

    Args:
        operation_id (UUID): The operation the findings belong to.
        request (FindingPublishPreviewRequest): The findings, the publisher and the destination.
        public_origin (AnyHttpUrl | None): The deployment's public origin, or None when it isn't configured.

    Returns:
        WorkItemPublishPreview: The destination, the planned and skipped findings, the problems and the plan digest.

    Raises:
        WorkItemPublisherNotFoundError: If no publisher has the requested name.
        PublicOriginUnavailableError: If the deployment has no public origin.
        FindingSelectionNotFoundError: If the operation or a selected finding is missing.
        FindingSelectionTooLargeError: If the selection has more than ``MAX_PUBLISH_FINDINGS`` findings.
        WorkItemPublishError: If the publisher fails; an error it doesn't classify is raised as this.
    """
    deadline = monotonic() + PUBLISH_BUDGET_SECONDS
    publisher = _require_publisher(request.publisher_name)
    # A preview links nothing, but checking now saves the user from a Publish that can't run.
    _require_public_origin(public_origin)
    fields = get_active_finding_fields()
    selection = await _gather_async(operation_id=operation_id, request=request, fields=fields)
    return await _call_publisher_async(
        publisher.preview_async(selection=selection, fields=fields, destination=request.destination, deadline=deadline)
    )


async def publish_findings_async(
    *,
    operation_id: UUID,
    request: FindingPublishRequest,
    requested_by: WorkItemPublishRequester | None,
    public_origin: AnyHttpUrl | None,
) -> WorkItemPublishResult:
    """
    Create an item for each finding that the Check with ``request.plan_digest`` planned, and report every outcome.

    Args:
        operation_id (UUID): The operation the findings belong to.
        request (FindingPublishRequest): The findings, the publisher, the destination and the Check's plan digest.
        requested_by (WorkItemPublishRequester | None): The signed-in user, or None when sign-in is off.
        public_origin (AnyHttpUrl | None): The deployment's public origin, or None when it isn't configured.

    Returns:
        WorkItemPublishResult: The run ID and every finding's outcome.

    Raises:
        WorkItemPublisherNotFoundError: If no publisher has the requested name.
        PublicOriginUnavailableError: If the deployment has no public origin.
        FindingSelectionNotFoundError: If the operation or a selected finding is missing.
        FindingSelectionTooLargeError: If the selection has more than ``MAX_PUBLISH_FINDINGS`` findings.
        WorkItemPublishError: If the publisher fails; an error it doesn't classify is raised as this.
    """
    deadline = monotonic() + PUBLISH_BUDGET_SECONDS
    publisher = _require_publisher(request.publisher_name)
    link_for = partial(conversation_link, dashboard_origin=_require_public_origin(public_origin))
    fields = get_active_finding_fields()
    selection = await _gather_async(operation_id=operation_id, request=request, fields=fields)
    return await _call_publisher_async(
        publisher.publish_async(
            selection=selection,
            fields=fields,
            destination=request.destination,
            link_for=link_for,
            requested_by=requested_by,
            expected_plan_digest=request.plan_digest,
            deadline=deadline,
        )
    )


async def _call_publisher_async(call: Awaitable[T]) -> T:
    """
    Await a publisher's call, raising any error the publisher doesn't classify as a ``WorkItemPublishError``.

    The route answers that error with a generic 500, because its message can hold tracker data or finding values. Errors
    from reading the findings are raised before this call, so they reach the app's own handlers, as for an export.

    Returns:
        T: What the publisher returned.

    Raises:
        WorkItemPublishError: If the publisher fails, raised from the publisher's error when it isn't one already.
    """
    try:
        return await call
    except WorkItemPublishError:
        raise
    except Exception as exc:
        raise WorkItemPublishError(f"The work-item publisher raised {type(exc).__name__}.") from exc


def _require_publisher(name: str) -> WorkItemPublisher[Any]:
    publisher = WorkItemPublisherRegistry.get_registry_singleton().instances.get(name)
    if publisher is None:
        raise WorkItemPublisherNotFoundError(f"Work-item publisher '{name}' not found.")
    return publisher


def _require_public_origin(public_origin: AnyHttpUrl | None) -> AnyHttpUrl:
    if public_origin is None:
        raise PublicOriginUnavailableError
    return public_origin


async def _gather_async(
    *, operation_id: UUID, request: FindingPublishPreviewRequest, fields: FindingFields
) -> FindingSelection:
    return await build_finding_selection_async(
        operation_id=operation_id, finding_ids=request.finding_ids, fields=fields, max_findings=MAX_PUBLISH_FINDINGS
    )
