# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What a work-item publisher shows before it publishes, and what it reports after."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class _WorkItemPublicationModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class WorkItemPublisherInfo(_WorkItemPublicationModel):
    """
    How a surface presents a publisher: the tracker's name, and the destination input's label and the hint under it.

    ``display_name`` names the tracker as users know it, such as "Azure DevOps", and ``destination_label`` names what
    they paste, such as "Operation work item".
    """

    display_name: str = Field(min_length=1)
    destination_label: str = Field(min_length=1)
    destination_hint: str = Field(min_length=1)


class WorkItemPublishDestination(_WorkItemPublicationModel):
    """
    Where new items go, as the publisher understands it, such as an existing work item or a repository.

    ``id`` is the destination's ID in its own system, and ``location`` names where new items are created, such as an
    organization and project.
    """

    id: str
    title: str
    url: str
    location: str


class WorkItemPublishRequester(_WorkItemPublicationModel):
    """The person a publish is for. Either part may be unknown."""

    name: str | None = None
    email: str | None = None


class WorkItemPublishReference(_WorkItemPublicationModel):
    """A finding, by its ID and title."""

    finding_id: UUID
    title: str


class WorkItemPublishPreviewItem(WorkItemPublishReference):
    """
    A finding that a publish would create an item for.

    ``parent_finding_id`` is the planned finding whose new item this one goes under; None means the top level of the
    destination. ``part_of`` is the parent's title when the finding has a parent but doesn't go under its new item.
    """

    parent_finding_id: UUID | None = None
    part_of: str | None = None


class WorkItemPublishedItem(WorkItemPublishReference):
    """
    An item a publish created.

    ``parent_external_id`` is the new item of the parent finding that it went under, or None when it went to the top
    level of the destination.
    """

    external_id: str
    url: str
    parent_external_id: str | None = None


class WorkItemPublishSkip(WorkItemPublishReference):
    """A selected finding that a publish leaves out, and why."""

    reason: str


class WorkItemPublishProblem(WorkItemPublishReference):
    """A planned finding that can't be published until it is fixed."""

    message: str


class WorkItemPublishFailure(WorkItemPublishReference):
    """The finding whose item failed, which stopped the run. ``outcome_unknown`` means the item might exist anyway."""

    message: str
    outcome_unknown: bool


class WorkItemPublishPreview(_WorkItemPublicationModel):
    """
    Where every selected finding would go, without writing anything.

    ``planned`` lists parents before their children. Publishing sends ``plan_digest`` back, which fixes which findings
    go where: the destination, each planned finding's parent and the skipped findings. It doesn't cover their
    content, so a finding edited after this preview publishes with its edits.
    """

    destination: WorkItemPublishDestination
    planned: tuple[WorkItemPublishPreviewItem, ...]
    skipped: tuple[WorkItemPublishSkip, ...]
    problems: tuple[WorkItemPublishProblem, ...]
    plan_digest: str


class WorkItemPublishResult(_WorkItemPublicationModel):
    """
    Every outcome of one publish run.

    Read in order, ``created``, ``failure`` and ``not_attempted`` list each planned finding exactly once, in plan
    order. At most one of ``failure`` and ``stopped_reason`` is set; every planned finding after that point is in
    ``not_attempted``. ``run_id`` is recorded in each created item.
    """

    run_id: str
    destination: WorkItemPublishDestination
    created: tuple[WorkItemPublishedItem, ...]
    skipped: tuple[WorkItemPublishSkip, ...]
    failure: WorkItemPublishFailure | None = None
    stopped_reason: str | None = None
    not_attempted: tuple[WorkItemPublishReference, ...] = ()
