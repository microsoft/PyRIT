# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What a finding publisher shows before it publishes, and what it reports after."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict


class _FindingPublicationModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FindingPublisherInfo(_FindingPublicationModel):
    """How a surface asks for a publisher's destination: the input's label and the hint under it."""

    destination_label: str
    destination_hint: str


class FindingPublishDestination(_FindingPublicationModel):
    """
    The existing item that new items go under.

    ``location`` names where new items are created, such as an organization and project.
    """

    id: str
    title: str
    url: str
    location: str


class FindingPublishRequester(_FindingPublicationModel):
    """The person a publish is for. Either part may be unknown."""

    name: str | None = None
    email: str | None = None


class FindingPublishReference(_FindingPublicationModel):
    """A finding, by its ID and title."""

    finding_id: UUID
    title: str


class FindingPublishPreviewItem(FindingPublishReference):
    """
    A finding that a publish would create an item for.

    ``parent_finding_id`` is the planned finding whose new item this one goes under; None means the destination.
    ``part_of`` is the parent's title when the finding has a parent but doesn't go under its new item.
    """

    parent_finding_id: UUID | None = None
    part_of: str | None = None


class FindingPublishedItem(FindingPublishReference):
    """An item a publish created, and the existing or new item it went under."""

    external_id: str
    url: str
    parent_external_id: str


class FindingPublishSkip(FindingPublishReference):
    """A selected finding that a publish leaves out, and why."""

    reason: str


class FindingPublishProblem(FindingPublishReference):
    """A planned finding that can't be published until it is fixed."""

    message: str


class FindingPublishFailure(FindingPublishReference):
    """The finding whose item failed, which stopped the run. ``outcome_unknown`` means the item might exist anyway."""

    message: str
    outcome_unknown: bool


class FindingPublishPreview(_FindingPublicationModel):
    """
    Where every selected finding would go, without writing anything.

    ``planned`` lists parents before their children. Publishing sends ``plan_digest`` back, so a publish creates
    only what this preview showed.
    """

    destination: FindingPublishDestination
    planned: tuple[FindingPublishPreviewItem, ...]
    skipped: tuple[FindingPublishSkip, ...]
    problems: tuple[FindingPublishProblem, ...]
    plan_digest: str


class FindingPublishResult(_FindingPublicationModel):
    """
    Every outcome of one publish run.

    Read in order, ``created``, ``failure`` and ``not_attempted`` list each planned finding exactly once, in plan
    order. At most one of ``failure`` and ``stopped_reason`` is set; every planned finding after that point is in
    ``not_attempted``. ``run_id`` is recorded in each created item.
    """

    run_id: str
    destination: FindingPublishDestination
    created: tuple[FindingPublishedItem, ...]
    skipped: tuple[FindingPublishSkip, ...]
    failure: FindingPublishFailure | None = None
    stopped_reason: str | None = None
    not_attempted: tuple[FindingPublishReference, ...] = ()
