# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Requests and listings for publishing an operation's findings to another system."""

from pydantic import BaseModel, ConfigDict, Field

from pyrit.backend.models.operations import FindingSelectionRequest
from pyrit.models import FindingPublisherInfo

# Long enough for any work item URL a user pastes.
MAX_PUBLISH_TEXT_LENGTH = 2_048


class FindingPublisherListItem(BaseModel):
    """A registered finding publisher, and how to ask for its destination."""

    model_config = ConfigDict(extra="forbid")

    name: str
    info: FindingPublisherInfo


class FindingPublisherListResponse(BaseModel):
    """The registered finding publishers, sorted by name. An empty list means publishing isn't offered."""

    model_config = ConfigDict(extra="forbid")

    items: list[FindingPublisherListItem]


class FindingPublishPreviewRequest(FindingSelectionRequest):
    """The findings to check, the publisher to check them with, and the destination to put them under."""

    publisher_name: str = Field(
        min_length=1, max_length=MAX_PUBLISH_TEXT_LENGTH, description="A registered finding publisher's name"
    )
    destination: str = Field(
        min_length=1,
        max_length=MAX_PUBLISH_TEXT_LENGTH,
        description="The existing item that new items go under, as the user wrote it",
    )


class FindingPublishRequest(FindingPublishPreviewRequest):
    """The findings to publish, with the plan digest of the Check that showed where they go."""

    plan_digest: str = Field(
        pattern=r"^[0-9a-f]{64}$", description="The plan digest from the preview of the same request"
    )
