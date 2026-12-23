# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Requests and listings for publishing an operation's findings to a work-item tracker."""

from pydantic import BaseModel, ConfigDict, Field

from pyrit.backend.models.operations import FindingSelectionRequest
from pyrit.models import WorkItemPublisherInfo

# Long enough for any work item URL a user pastes.
MAX_PUBLISH_TEXT_LENGTH = 2_048


class WorkItemPublisherListItem(BaseModel):
    """A registered work-item publisher, and how the dialog presents it."""

    model_config = ConfigDict(extra="forbid")

    name: str
    info: WorkItemPublisherInfo


class WorkItemPublisherListResponse(BaseModel):
    """The registered work-item publishers, sorted by name. An empty list means publishing isn't offered."""

    model_config = ConfigDict(extra="forbid")

    items: list[WorkItemPublisherListItem]


class FindingPublishPreviewRequest(FindingSelectionRequest):
    """The findings to check, the publisher to check them with, and the destination to put them under."""

    publisher_name: str = Field(
        min_length=1, max_length=MAX_PUBLISH_TEXT_LENGTH, description="A registered work-item publisher's name"
    )
    destination: str = Field(
        min_length=1,
        max_length=MAX_PUBLISH_TEXT_LENGTH,
        description="Where new items go, as the user wrote it, such as an existing work item's ID or URL",
    )


class FindingPublishRequest(FindingPublishPreviewRequest):
    """The findings to publish, with the plan digest of the Check that showed where they go."""

    plan_digest: str = Field(
        pattern=r"^[0-9a-f]{64}$", description="The plan digest from the Check of the same findings and destination"
    )
