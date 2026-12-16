# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
A GitHub Issues publisher over an offline fake of GitHub's REST API.

It is the contract's second publisher: if a tracker with sub-issues, a Markdown body, labels and no existing parent
item fits ``WorkItemPublisher`` with only its hooks, the contract isn't shaped around Azure DevOps.
"""

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from pyrit.models import (
    ComponentIdentifier,
    FindingFields,
    WorkItemPublishDestination,
    WorkItemPublishedItem,
    WorkItemPublisherInfo,
    WorkItemPublishRequester,
)
from pyrit.output import (
    WorkItemContent,
    WorkItemFieldKind,
    WorkItemFieldMap,
    WorkItemPublishCreateError,
    WorkItemPublishDestinationError,
    WorkItemPublisher,
    WorkItemPublisherUnavailableError,
    WorkItemPublishPlanItem,
)
from pyrit.output.finding_report.format import TextFindingReportFormat
from pyrit.output.finding_report.markdown import MarkdownFindingReportFormat

LABELS = "labels"
BODY = "body"
_REPOSITORY = re.compile(r"([A-Za-z0-9-]+)/([A-Za-z0-9._-]+)")


class FakeGitHubError(Exception):
    """A request that GitHub answered with an error status, or never answered (status None)."""

    def __init__(self, status: int | None) -> None:
        super().__init__(f"GitHub answered {status}." if status else "GitHub didn't answer.")
        self.status = status


@dataclass
class FakeIssue:
    """An issue as the fake stores it."""

    id: int
    number: int
    title: str
    body: str
    labels: list[str]
    html_url: str
    comments: list[str] = field(default_factory=list)
    sub_issues: list[int] = field(default_factory=list)
    parent: int | None = None


class FakeGitHub:
    """
    An offline stand-in for the parts of GitHub's REST API that publishing uses.

    ``GET /repos/{owner}/{repo}``, ``POST .../issues``, ``POST .../issues/{number}/comments`` and
    ``POST .../issues/{number}/sub_issues``, which takes the child's ID rather than its number, as GitHub's does.
    ``failures`` answers the n-th request (counting from 1) with an error status instead.
    """

    def __init__(self, *, repositories: Collection[str], failures: Mapping[int, int | None] | None = None) -> None:
        self.repositories = set(repositories)
        self.issues: dict[str, dict[int, FakeIssue]] = {name: {} for name in self.repositories}
        self.requests: list[tuple[str, str]] = []
        self._failures = dict(failures or {})
        self._next_id = 9000

    async def request_async(self, method: str, path: str, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self.requests.append((method, path))
        if len(self.requests) in self._failures:
            raise FakeGitHubError(self._failures[len(self.requests)])
        parts = path.strip("/").split("/")
        name = "/".join(parts[1:3])
        if parts[0] != "repos" or name not in self.repositories:
            raise FakeGitHubError(404)
        issues = self.issues[name]
        if method == "GET" and len(parts) == 3:
            return {"full_name": name, "html_url": f"https://github.com/{name}"}
        assert body is not None
        if method == "POST" and parts[3:] == ["issues"]:
            self._next_id += 1
            number = len(issues) + 1
            issues[number] = FakeIssue(
                id=self._next_id,
                number=number,
                title=body["title"],
                body=body.get("body", ""),
                labels=list(body.get("labels", [])),
                html_url=f"https://github.com/{name}/issues/{number}",
            )
            return {"id": self._next_id, "number": number, "html_url": issues[number].html_url}
        issue = issues[int(parts[4])]
        if parts[5] == "comments":
            issue.comments.append(body["body"])
        else:
            child = next(candidate for candidate in issues.values() if candidate.id == body["sub_issue_id"])
            issue.sub_issues.append(child.number)
            child.parent = issue.number
        return {}


@dataclass(frozen=True)
class GitHubRepository:
    """The repository a publish creates issues in, as ``_open_destination_async`` read it."""

    full_name: str


class GitHubIssuesPublisher(WorkItemPublisher[GitHubRepository]):
    """
    Publishes findings as GitHub issues, nesting sub-findings as sub-issues.

    Labels are the only native field: map choice keys to ``labels`` as ``CHOICE`` to label with the option key, or as
    ``TEXT`` to label with the display text. Everything else goes into the issue's Markdown body. Each issue's first
    comment notes the requester, the run ID and the finding ID.
    """

    _ITEM_FORMAT = MarkdownFindingReportFormat()

    def __init__(self, *, transport: FakeGitHub, field_map: WorkItemFieldMap, nest_sub_findings: bool = True) -> None:
        super().__init__(field_map=field_map)
        self._transport = transport
        self._nest_sub_findings = nest_sub_findings

    @property
    def info(self) -> WorkItemPublisherInfo:
        return WorkItemPublisherInfo(
            display_name="GitHub Issues",
            destination_label="Repository",
            destination_hint="Paste owner/repo or its URL.",
        )

    @property
    def item_format(self) -> TextFindingReportFormat:
        return self._ITEM_FORMAT

    @property
    def nest_sub_findings(self) -> bool:
        return self._nest_sub_findings

    def _destination_field_errors(self, *, fields: FindingFields) -> list[str]:
        errors = []
        for key, target in sorted(self.field_map.fields.items()):
            if target.name != LABELS:
                errors.append(f"GitHub issues have no field '{target.name}'; map '{key}' to labels or the body.")
            elif target.kind == WorkItemFieldKind.RICH_TEXT:
                errors.append(f"Labels take plain text, so '{key}' can't go to them as rich_text.")
        if self.field_map.body.name != BODY:
            errors.append("Set the field map's body to the issue's 'body'.")
        return errors

    def _build_identifier(self) -> ComponentIdentifier:
        return ComponentIdentifier.of(
            self,
            params={"field_map": self.field_map.identifier_params, "nest_sub_findings": self._nest_sub_findings},
        )

    async def _open_destination_async(
        self, *, destination: str, deadline: float | None
    ) -> tuple[WorkItemPublishDestination, GitHubRepository]:
        text = destination.strip()
        if text.startswith("https://"):
            parts = urlsplit(text)
            text = parts.path.strip("/") if parts.hostname == "github.com" else ""
        if not _REPOSITORY.fullmatch(text):
            raise WorkItemPublishDestinationError("Paste owner/repo, or a link to the repository on github.com.")
        try:
            body = await self._transport.request_async("GET", f"/repos/{text}")
        except FakeGitHubError as exc:
            if exc.status == 404:
                raise WorkItemPublishDestinationError(f"Repository {text} doesn't exist, or isn't visible.") from exc
            raise WorkItemPublisherUnavailableError("GitHub couldn't be reached.") from exc
        name = body["full_name"]
        destination_info = WorkItemPublishDestination(id=name, title=name, url=body["html_url"], location="GitHub")
        return destination_info, GitHubRepository(full_name=name)

    async def _create_item_async(
        self,
        *,
        item: WorkItemPublishPlanItem,
        content: WorkItemContent,
        parent_external_id: str | None,
        context: GitHubRepository,
        run_id: str,
        requested_by: WorkItemPublishRequester | None,
        deadline: float | None,
    ) -> WorkItemPublishedItem:
        issues = f"/repos/{context.full_name}/issues"
        labels = [value.value for value in content.values]
        try:
            created = await self._transport.request_async(
                "POST", issues, {"title": item.entry.title, "body": content.body, "labels": labels}
            )
        except FakeGitHubError as exc:
            known = exc.status is not None and exc.status < 500
            raise WorkItemPublishCreateError("GitHub didn't create the issue.", outcome_unknown=not known) from exc
        number = created["number"]
        requester = (requested_by.name or requested_by.email) if requested_by else None
        note = f"Published from PyRIT by {requester or 'a PyRIT user'}. Run {run_id}, finding {item.finding.id}."
        try:
            if parent_external_id is not None:
                await self._transport.request_async(
                    "POST", f"{issues}/{parent_external_id}/sub_issues", {"sub_issue_id": created["id"]}
                )
            await self._transport.request_async(
                "POST", f"{issues}/{number}/comments", {"body": self.item_format.render_value(note)}
            )
        except FakeGitHubError as exc:
            raise WorkItemPublishCreateError(
                f"Issue #{number} was created, but isn't complete. Check it before publishing again.",
                outcome_unknown=True,
            ) from exc
        return WorkItemPublishedItem(
            finding_id=item.finding.id,
            title=item.entry.title,
            external_id=str(number),
            url=created["html_url"],
            parent_external_id=parent_external_id,
        )
