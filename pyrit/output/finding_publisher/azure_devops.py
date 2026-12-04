# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Publish findings as Azure DevOps work items under an existing work item."""

import asyncio
import html
import json
import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from time import monotonic
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from pyrit.common.net_utility import get_httpx_client
from pyrit.models import (
    ComponentIdentifier,
    FindingField,
    FindingFields,
    FindingFieldType,
    FindingPublishDestination,
    FindingPublishedItem,
    FindingPublisherInfo,
    FindingPublishProblem,
    FindingPublishRequester,
)
from pyrit.models.finding_fields import FindingFieldOption
from pyrit.output.finding_publisher.base import FindingPublisher
from pyrit.output.finding_publisher.errors import (
    FindingPublishCreateError,
    FindingPublishDeadlineError,
    FindingPublishDestinationError,
    FindingPublisherConfigurationError,
    FindingPublisherUnavailableError,
)
from pyrit.output.finding_publisher.plan import FindingPublishPlan, FindingPublishPlanItem
from pyrit.output.finding_report.report import (
    DETAIL_SEPARATOR,
    PATH_STEP_SEPARATOR,
    STEP_NOT_DEMONSTRATED,
    UNAVAILABLE_EVIDENCE,
    FindingReportEvidence,
    FindingReportField,
    FindingReportPath,
    plain_text,
)

logger = logging.getLogger(__name__)

_TITLE = "System.Title"
_DESCRIPTION = "System.Description"
_AREA_PATH = "System.AreaPath"
_ITERATION_PATH = "System.IterationPath"
_ASSIGNED_TO = "System.AssignedTo"
_HISTORY = "System.History"
_SET_BY_PUBLISHER = (_TITLE, _AREA_PATH, _ITERATION_PATH, _ASSIGNED_TO, _HISTORY)
_PARENT_LINK = "System.LinkTypes.Hierarchy-Reverse"
_MAX_WORK_ITEM_ID = 2_147_483_647
_ORGANIZATION = r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
_DEV_AZURE_URL = re.compile(rf"https://dev\.azure\.com/(?P<org>{_ORGANIZATION})/?", re.IGNORECASE)
_VISUAL_STUDIO_URL = re.compile(rf"https://(?P<org>{_ORGANIZATION})\.visualstudio\.com/?", re.IGNORECASE)
_WORK_ITEM_PATH = re.compile(r"/_workitems/edit/([0-9]{1,10})(?:/|$)", re.IGNORECASE)
_SERVICE_CODE = re.compile(r"^(?:TF|VS)[0-9]+")
_RATE_LIMIT_HEADERS = (
    "Retry-After",
    "X-RateLimit-Resource",
    "X-RateLimit-Delay",
    "X-RateLimit-Limit",
    "X-RateLimit-Remaining",
    "X-RateLimit-Reset",
)

_TOKEN_MESSAGE = (
    "Couldn't get a valid Azure DevOps token from the token provider. Make sure the Azure credential it uses can "
    "sign in."
)
_UNREACHABLE_MESSAGE = "Couldn't reach Azure DevOps. Try again in a few minutes."
_STATUS_MESSAGES = {
    401: (
        "Azure DevOps didn't accept the publishing identity (HTTP 401). Ask an administrator to check that it "
        "belongs to the organization."
    ),
    403: (
        "The publishing identity isn't allowed to do this in Azure DevOps (HTTP 403). Ask an administrator to check "
        "its permissions on the project's area."
    ),
    429: "Azure DevOps is throttling the publishing identity (HTTP 429). Try again in a few minutes.",
}


class AzureDevOpsFieldKind(StrEnum):
    """How a finding value is written to an Azure DevOps field."""

    HTML = "html"
    """Escaped HTML, keeping line breaks."""
    TEXT = "text"
    """One line, sent as written."""
    CHOICE = "choice"
    """An option key, sent as written, so each key must equal an Azure DevOps value."""


@dataclass(frozen=True)
class AzureDevOpsField:
    """An Azure DevOps field that a finding value is written to, such as ``Custom.FindingSeverity``."""

    reference_name: str
    kind: AzureDevOpsFieldKind


@dataclass(frozen=True)
class _DestinationContext:
    area_path: str
    iteration_path: str


class _FailureKind(StrEnum):
    TOKEN = "token"
    UNREACHABLE = "unreachable"
    NO_ANSWER = "no_answer"
    REJECTED = "rejected"


class _RequestFailedError(Exception):
    """A request that failed, classified by whether Azure DevOps could have acted on it."""

    def __init__(
        self,
        *,
        kind: _FailureKind,
        detail: str = "",
        status: int | None = None,
        service_message: str = "",
        diagnostics: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(kind.value)
        self.kind = kind
        self.detail = detail
        self.status = status
        self.service_message = service_message
        self.diagnostics: Mapping[str, str] = dict(diagnostics or {})


class AzureDevOpsFindingPublisher(FindingPublisher):
    """
    Publishes findings as Azure DevOps work items under an existing work item, through REST API 7.1.

    Each finding becomes a work item of ``work_item_type``, linked as a child of the destination or of its parent
    finding's new work item. Its Area and Iteration are copied from the destination, it is assigned to the requester,
    and its History notes the requester, the run ID and the finding ID. ``bypassRules`` is never set, so the project's
    rules apply. Titles and single-line values are never shortened; a value Azure DevOps can't hold is a problem.

    The constructor does no I/O. Requests use the publishing identity's Azure DevOps token, by default from
    ``DefaultAzureCredential``, and each request has at most ``REQUEST_TIMEOUT_SECONDS``.
    """

    API_VERSION: str = "7.1"
    AZURE_DEVOPS_SCOPE: str = "499b84ac-1321-427f-aa17-267ca6975798/.default"
    REQUEST_TIMEOUT_SECONDS: float = 30.0
    MAX_SINGLE_LINE_LENGTH: int = 255

    def __init__(
        self,
        *,
        organization_url: str,
        project: str,
        work_item_type: str,
        destination_work_item_types: Collection[str],
        field_map: Mapping[str, AzureDevOpsField],
        evidence_field: str,
        unmapped_keys: Collection[str] = (),
        fixed_fields: Mapping[str, str | bool] | None = None,
        nest_sub_findings: bool = True,
        destination_label: str = "Parent work item",
        destination_hint: str = "Paste the parent work item's ID or URL.",
        token_provider: Callable[[], Awaitable[str]] | None = None,
    ) -> None:
        """
        Configure the publisher without contacting Azure DevOps.

        Args:
            organization_url (str): ``https://dev.azure.com/{organization}`` or
                ``https://{organization}.visualstudio.com``.
            project (str): The project that new work items, and the destination, belong to.
            work_item_type (str): The type of the new work items.
            destination_work_item_types (Collection[str]): The types a destination work item may have.
            field_map (Mapping[str, AzureDevOpsField]): The Azure DevOps field for each finding field or level key,
                including ``severity``.
            evidence_field (str): The field that holds the evidence references, after any mapped evidence text.
            unmapped_keys (Collection[str]): Finding field and level keys that are deliberately not published.
                Defaults to none.
            fixed_fields (Mapping[str, str | bool] | None): Values written to every new work item, by field
                reference name. Defaults to None.
            nest_sub_findings (bool): Whether a sub-finding goes under its parent finding's new work item when both
                are published in one run. Otherwise every finding goes under the destination. Defaults to True.
            destination_label (str): The label of the destination input. Defaults to "Parent work item".
            destination_hint (str): The hint under the destination input. Defaults to
                "Paste the parent work item's ID or URL.".
            token_provider (Callable[[], Awaitable[str]] | None): Returns an Azure DevOps access token. Defaults to
                None, which uses ``get_azure_async_token_provider`` with ``AZURE_DEVOPS_SCOPE`` on the first request.

        Raises:
            ValueError: If ``organization_url`` has another form, or a required value is empty.
            TypeError: If ``destination_work_item_types`` or ``unmapped_keys`` is a single string.
        """
        self._organization_url, self._organization = _parse_organization_url(organization_url)
        self._project = _require_text(name="project", value=project)
        self._work_item_type = _require_text(name="work_item_type", value=work_item_type)
        self._evidence_field = _require_text(name="evidence_field", value=evidence_field)
        self._destination_types = tuple(
            _require_text(name="destination_work_item_types", value=value)
            for value in _require_collection(name="destination_work_item_types", value=destination_work_item_types)
        )
        if not self._destination_types:
            raise ValueError("destination_work_item_types needs at least one work item type.")
        self._unmapped_keys = frozenset(_require_collection(name="unmapped_keys", value=unmapped_keys))
        self._field_map: dict[str, AzureDevOpsField] = dict(field_map)
        self._fixed_fields: dict[str, str | bool] = dict(fixed_fields or {})
        self._nest_sub_findings = nest_sub_findings
        self._info = FindingPublisherInfo(destination_label=destination_label, destination_hint=destination_hint)
        self._token_provider = token_provider

    @property
    def info(self) -> FindingPublisherInfo:
        """The destination input's label and hint."""
        return self._info

    @property
    def nest_sub_findings(self) -> bool:
        """Whether a sub-finding goes under its parent finding's new work item when both are published."""
        return self._nest_sub_findings

    def check_fields(self, *, fields: FindingFields) -> None:
        """
        Check that every finding field has one deliberate mapping that Azure DevOps can hold.

        Args:
            fields (FindingFields): The active finding fields.

        Raises:
            FindingPublisherConfigurationError: Listing every key or field that breaks a rule.
        """
        errors = [*self._coverage_errors(fields), *self._target_errors(), *self._kind_errors(fields)]
        if errors:
            raise FindingPublisherConfigurationError(
                "The Azure DevOps publisher can't publish these finding fields. " + " ".join(errors)
            )

    def _check_plan(self, *, plan: FindingPublishPlan, fields: FindingFields) -> list[FindingPublishProblem]:
        """
        Report titles and single-line values that Azure DevOps can't hold as written.

        Args:
            plan (FindingPublishPlan): The planned findings.
            fields (FindingFields): The active finding fields.

        Returns:
            list[FindingPublishProblem]: A problem for each value that has a line break or is too long.
        """
        labels = _field_labels(fields)
        problems = []
        for item in plan.items:
            finding = item.finding
            for label, noun, value in self._single_line_values(item=item, labels=labels):
                message = self._single_line_problem(label=label, noun=noun, value=value)
                if message is not None:
                    problems.append(FindingPublishProblem(finding_id=finding.id, title=finding.title, message=message))
        return problems

    async def _open_destination_async(
        self, *, destination: str, deadline: float | None
    ) -> tuple[FindingPublishDestination, object]:
        """
        Parse the destination's ID or URL, then read the work item and check its project and type.

        Args:
            destination (str): A work item ID, or a work item URL in the configured organization.
            deadline (float | None): The ``time.monotonic()`` value by which the call must finish, or None.

        Returns:
            tuple[FindingPublishDestination, object]: The destination, and its Area and Iteration to copy.

        Raises:
            FindingPublishDestinationError: If the destination is invalid, missing, not visible, in another project
                or of another type.
            FindingPublisherUnavailableError: If Azure DevOps can't be used.
            FindingPublishDeadlineError: If too little time is left to send the request.
        """
        work_item_id = self._parse_destination(destination)
        try:
            body = await self._request_async(
                method="GET", url=f"{self._organization_url}/_apis/wit/workitems/{work_item_id}", deadline=deadline
            )
        except _RequestFailedError as failure:
            raise self._destination_failure(failure=failure, work_item_id=work_item_id) from failure
        return self._read_destination(work_item_id=work_item_id, body=body)

    async def _create_item_async(
        self,
        *,
        item: FindingPublishPlanItem,
        parent_external_id: str,
        context: object,
        run_id: str,
        requested_by: FindingPublishRequester | None,
        deadline: float | None,
    ) -> FindingPublishedItem:
        """
        Create one work item under its parent with a JSON Patch document.

        Args:
            item (FindingPublishPlanItem): The planned finding.
            parent_external_id (str): The parent work item's ID.
            context (object): The destination's Area and Iteration.
            run_id (str): The run's ID, written to the History.
            requested_by (FindingPublishRequester | None): The person the work item is assigned to, or None.
            deadline (float | None): The ``time.monotonic()`` value by which the call must finish, or None.

        Returns:
            FindingPublishedItem: The new work item.

        Raises:
            FindingPublishDeadlineError: Before sending, if too little time is left.
            FindingPublishCreateError: If the work item wasn't created, or might have been.
            TypeError: If ``context`` didn't come from ``_open_destination_async``.
        """
        if not isinstance(context, _DestinationContext):
            raise TypeError("The context must come from _open_destination_async.")
        document = self._work_item_document(
            item=item, parent_external_id=parent_external_id, context=context, run_id=run_id, requested_by=requested_by
        )
        url = (
            f"{self._organization_url}/{quote(self._project, safe='')}/_apis/wit/workitems/"
            f"${quote(self._work_item_type, safe='')}"
        )
        try:
            body = await self._request_async(
                method="POST", url=url, deadline=deadline, document=document, run_id=run_id
            )
        except _RequestFailedError as failure:
            raise self._create_failure(failure=failure, requested_by=requested_by) from failure
        external_id, html_url = _created_work_item(body)
        return FindingPublishedItem(
            finding_id=item.finding.id,
            title=item.finding.title,
            external_id=external_id,
            url=html_url,
            parent_external_id=parent_external_id,
        )

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Record every setting that shapes the work items, without labels or credentials.

        Returns:
            ComponentIdentifier: The publisher's identity.
        """
        return ComponentIdentifier.of(
            self,
            params={
                "organization_url": self._organization_url,
                "project": self._project,
                "work_item_type": self._work_item_type,
                "destination_work_item_types": sorted(self._destination_types),
                "field_map": {
                    key: {"reference_name": target.reference_name, "kind": target.kind.value}
                    for key, target in sorted(self._field_map.items())
                },
                "unmapped_keys": sorted(self._unmapped_keys),
                "fixed_fields": dict(sorted(self._fixed_fields.items())),
                "evidence_field": self._evidence_field,
                "nest_sub_findings": self._nest_sub_findings,
            },
        )

    # Configuration checks

    def _coverage_errors(self, fields: FindingFields) -> Iterator[str]:
        keys = fields.field_keys | {"severity"}
        mapped = set(self._field_map)
        for key in sorted(keys - mapped - self._unmapped_keys):
            yield f"Map '{key}' in field_map, or list it in unmapped_keys."
        for key in sorted(mapped & self._unmapped_keys):
            yield f"'{key}' is in both field_map and unmapped_keys."
        for key in sorted((mapped | self._unmapped_keys) - keys):
            yield f"'{key}' in field_map or unmapped_keys isn't a finding field or level."

    def _target_errors(self) -> Iterator[str]:
        targets = Counter(target.reference_name.casefold() for target in self._field_map.values())
        for name, count in sorted(targets.items()):
            if count > 1:
                yield f"Only one key can map to '{name}'."
        written = [*(target.reference_name for target in self._field_map.values()), *self._fixed_fields]
        for name in written:
            if _is_one_of(name, names=_SET_BY_PUBLISHER):
                yield f"'{name}' is set by the publisher, so no key or fixed field can target it."
        for name in self._fixed_fields:
            if _is_one_of(name, names=(_DESCRIPTION, self._evidence_field, *targets)):
                yield f"Fixed field '{name}' is also written from the findings."
        if _is_one_of(self._evidence_field, names=(_DESCRIPTION, *_SET_BY_PUBLISHER)):
            yield f"evidence_field can't be '{self._evidence_field}'."

    def _kind_errors(self, fields: FindingFields) -> Iterator[str]:
        sources = dict(_field_sources(fields))
        for key, target in sorted(self._field_map.items()):
            if key not in sources:
                continue
            field, depth = sources[key]
            takes_html = _is_one_of(target.reference_name, names=(_DESCRIPTION, self._evidence_field))
            if takes_html and target.kind != AzureDevOpsFieldKind.HTML:
                yield f"'{key}' maps to '{target.reference_name}', which takes kind html."
                continue
            yield from self._kind_error(key=key, kind=target.kind, field=field, depth=depth)

    def _kind_error(self, *, key: str, kind: AzureDevOpsFieldKind, field: FindingField, depth: int) -> Iterator[str]:
        if kind == AzureDevOpsFieldKind.CHOICE and field.type == FindingFieldType.CHOICE and not field.allow_other:
            for option in _options_at(options=field.options, depth=depth):
                if self._single_line_problem(label="", noun="", value=option.key) is not None:
                    yield f"Option key {option.key!r} of '{key}' must be one line of at most 255 characters."
            return
        accepted = {
            AzureDevOpsFieldKind.TEXT: (FindingFieldType.TEXT, FindingFieldType.NUMBER),
            AzureDevOpsFieldKind.HTML: (FindingFieldType.MULTILINE, FindingFieldType.TEXT),
        }
        if depth == 0 and field.type in accepted.get(kind, ()):
            return
        source = f"a level of {field.type} field '{field.key}'" if depth else f"a {field.type} field"
        if field.allow_other:
            source += " that takes Other text"
        yield f"'{key}' is {source}, which kind {kind} can't publish; list it in unmapped_keys instead."

    # Plan checks

    def _single_line_values(
        self, *, item: FindingPublishPlanItem, labels: Mapping[str, str]
    ) -> Iterator[tuple[str, str, str]]:
        yield "Title", "titles", item.finding.title
        for key, target in self._field_map.items():
            value = _stored_value(item=item, key=key)
            if target.kind == AzureDevOpsFieldKind.TEXT and value:
                yield labels.get(key, key), "single-line fields", value

    def _single_line_problem(self, *, label: str, noun: str, value: str) -> str | None:
        if any(unicodedata.category(character) in ("Cc", "Cs") or character in "\u2028\u2029" for character in value):
            return f"{label} contains a line break or tab. Azure DevOps {noun} hold one line."
        length = len(value.encode("utf-16-le", "surrogatepass")) // 2
        if length > self.MAX_SINGLE_LINE_LENGTH:
            return (
                f"{label} is {length} characters long, as Azure DevOps counts them; emoji and some symbols count as "
                f"two. Azure DevOps accepts at most {self.MAX_SINGLE_LINE_LENGTH}."
            )
        return None

    # Destination

    def _parse_destination(self, destination: str) -> int:
        text = destination.strip()
        # At most ten digits, the length of the largest ID, so a huge number can't reach int().
        work_item_id = text if re.fullmatch(r"[0-9]{1,10}", text) else self._work_item_id_from_url(text)
        if work_item_id is None or not 1 <= int(work_item_id) <= _MAX_WORK_ITEM_ID:
            raise FindingPublishDestinationError(
                f"Paste a work item ID, or a link from {self._organization_url}, such as "
                f"{self._organization_url}/{quote(self._project)}/_workitems/edit/12345."
            )
        return int(work_item_id)

    def _work_item_id_from_url(self, text: str) -> str | None:
        try:
            parts = urlsplit(text)
            port = parts.port
        except ValueError:
            return None
        host = (parts.hostname or "").casefold()
        if parts.scheme.casefold() != "https" or parts.username is not None or port is not None:
            return None
        path = parts.path
        organization = self._organization.casefold()
        if host == "dev.azure.com":
            first, _, path = path.lstrip("/").partition("/")
            if first.casefold() != organization:
                return None
            path = "/" + path
        elif host != f"{organization}.visualstudio.com":
            return None
        match = _WORK_ITEM_PATH.search(path)
        return str(match.group(1)) if match else None

    def _read_destination(
        self, *, work_item_id: int, body: Mapping[str, Any]
    ) -> tuple[FindingPublishDestination, _DestinationContext]:
        fields = body.get("fields")
        html_url = _nested_text(body, "_links", "html", "href")
        if not isinstance(fields, Mapping) or not html_url:
            raise FindingPublisherUnavailableError(_no_answer_message("unreadable response"))
        project = _text(fields.get("System.TeamProject"))
        if project.casefold() != self._project.casefold():
            raise FindingPublishDestinationError(f"Work item {work_item_id} isn't in the {self._project} project.")
        work_item_type = _text(fields.get("System.WorkItemType"))
        if not _is_one_of(work_item_type, names=self._destination_types):
            raise FindingPublishDestinationError(
                f"Work item {work_item_id} is of type {work_item_type or 'unknown'}. Paste a work item of type "
                f"{' or '.join(self._destination_types)}."
            )
        destination = FindingPublishDestination(
            id=str(work_item_id),
            title=_text(fields.get(_TITLE)),
            url=html_url,
            location=f"{self._organization} / {project}",
        )
        context = _DestinationContext(
            area_path=_text(fields.get(_AREA_PATH)), iteration_path=_text(fields.get(_ITERATION_PATH))
        )
        return destination, context

    def _destination_failure(self, *, failure: _RequestFailedError, work_item_id: int) -> Exception:
        if failure.status == 404:
            return FindingPublishDestinationError(
                f"Work item {work_item_id} doesn't exist, or the publishing identity can't see it.",
                diagnostics=failure.diagnostics,
            )
        return FindingPublisherUnavailableError(_failure_message(failure), diagnostics=failure.diagnostics)

    # Work items

    def _work_item_document(
        self,
        *,
        item: FindingPublishPlanItem,
        parent_external_id: str,
        context: _DestinationContext,
        run_id: str,
        requested_by: FindingPublishRequester | None,
    ) -> list[dict[str, Any]]:
        email = _non_blank(requested_by.email) if requested_by else None
        values: dict[str, str | bool] = {
            _TITLE: item.finding.title,
            **self._mapped_values(item),
            _DESCRIPTION: self._description_html(item),
            self._evidence_field: _join_with_rule(
                main=self._mapped_html(item=item, reference_name=self._evidence_field),
                appendix=_evidence_html(item.entry.evidence),
            ),
            **self._fixed_fields,
            _AREA_PATH: context.area_path,
            _ITERATION_PATH: context.iteration_path,
            _ASSIGNED_TO: email or "",
            _HISTORY: _html(_history_note(run_id=run_id, finding_id=str(item.finding.id), requested_by=requested_by)),
        }
        document: list[dict[str, Any]] = [
            {"op": "add", "path": f"/fields/{name}", "value": value} for name, value in values.items() if value != ""
        ]
        parent_url = f"{self._organization_url}/_apis/wit/workItems/{parent_external_id}"
        document.append({"op": "add", "path": "/relations/-", "value": {"rel": _PARENT_LINK, "url": parent_url}})
        return document

    def _mapped_values(self, item: FindingPublishPlanItem) -> dict[str, str]:
        values = {}
        for key, target in self._field_map.items():
            value = _stored_value(item=item, key=key)
            if not value or _is_one_of(target.reference_name, names=(_DESCRIPTION, self._evidence_field)):
                continue
            values[target.reference_name] = _html(value) if target.kind == AzureDevOpsFieldKind.HTML else value
        return values

    def _mapped_html(self, *, item: FindingPublishPlanItem, reference_name: str) -> str:
        for key, target in self._field_map.items():
            if _is_one_of(target.reference_name, names=(reference_name,)):
                return _html(_stored_value(item=item, key=key))
        return ""

    def _description_html(self, item: FindingPublishPlanItem) -> str:
        appendix = ""
        if item.part_of:
            appendix += f"<p><b>Part of:</b> {_html(item.part_of)}</p>"
        if item.entry.paths:
            appendix += _paths_html(item.entry.paths)
        if item.retired:
            retired = "".join(f"<li>{_html(key)}: {_html(value)}</li>" for key, value in item.retired)
            appendix += f"<p><b>Retired fields</b></p><ul>{retired}</ul>"
        return _join_with_rule(main=self._mapped_html(item=item, reference_name=_DESCRIPTION), appendix=appendix)

    def _create_failure(
        self, *, failure: _RequestFailedError, requested_by: FindingPublishRequester | None
    ) -> FindingPublishCreateError:
        if failure.kind == _FailureKind.NO_ANSWER:
            message = (
                f"Couldn't get an answer from Azure DevOps ({failure.detail}). This work item might exist anyway. "
                "Look for it in Azure DevOps before publishing this finding again."
            )
            return FindingPublishCreateError(message, outcome_unknown=True, diagnostics=failure.diagnostics)
        email = _non_blank(requested_by.email) if requested_by else None
        if failure.status == 400 and email and re.search(r"assigned\s?to", failure.service_message, re.IGNORECASE):
            message = (
                f"Azure DevOps couldn't assign the work item to {email} (HTTP 400). Ask the organization's "
                "administrators to add you, or ask a member to publish."
            )
        else:
            message = _failure_message(failure)
        return FindingPublishCreateError(message, outcome_unknown=False, diagnostics=failure.diagnostics)

    # Requests

    async def _request_async(
        self,
        *,
        method: str,
        url: str,
        deadline: float | None,
        document: list[dict[str, Any]] | None = None,
        run_id: str | None = None,
    ) -> Mapping[str, Any]:
        """
        Send one request with a fresh client, within the request timeout and only if it fits the deadline.

        Returns:
            Mapping[str, Any]: The JSON object of a 2xx response.

        Raises:
            FindingPublishDeadlineError: Before getting a token, if less than a full request timeout is left.
            _RequestFailedError: If the request failed, classified by whether it could have reached Azure DevOps.
        """
        if deadline is not None and deadline - monotonic() < self.REQUEST_TIMEOUT_SECONDS:
            raise FindingPublishDeadlineError("Too little time is left to send another request to Azure DevOps.")
        sent = False
        try:
            async with asyncio.timeout(self.REQUEST_TIMEOUT_SECONDS):
                token = await self._get_token_async()
                sent = True
                response = await self._send_async(method=method, url=url, token=token, document=document)
        except TimeoutError as exc:
            if not sent:
                logger.warning("Getting an Azure DevOps token for the publishing identity timed out.")
                raise _RequestFailedError(kind=_FailureKind.TOKEN) from exc
            raise _RequestFailedError(kind=_FailureKind.NO_ANSWER, detail="timed out") from exc
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise _RequestFailedError(kind=_FailureKind.UNREACHABLE, diagnostics=_error_type(exc)) from exc
        except httpx.TimeoutException as exc:
            raise _RequestFailedError(
                kind=_FailureKind.NO_ANSWER, detail="timed out", diagnostics=_error_type(exc)
            ) from exc
        except httpx.RequestError as exc:
            raise _RequestFailedError(
                kind=_FailureKind.NO_ANSWER, detail="no response", diagnostics=_error_type(exc)
            ) from exc
        _warn_if_slowed(method=method, response=response, run_id=run_id)
        return _read_response(response)

    async def _get_token_async(self) -> str:
        try:
            if self._token_provider is None:
                from pyrit.auth import get_azure_async_token_provider

                self._token_provider = get_azure_async_token_provider(self.AZURE_DEVOPS_SCOPE)
            token = await self._token_provider()
        except Exception as exc:
            logger.warning("Couldn't get an Azure DevOps token for the publishing identity.", exc_info=True)
            raise _RequestFailedError(kind=_FailureKind.TOKEN) from exc
        if not isinstance(token, str) or not token:
            logger.warning("The Azure DevOps token provider returned no token.")
            raise _RequestFailedError(kind=_FailureKind.TOKEN)
        # A token that isn't a valid header value would fail inside httpx, whose error can quote the header.
        if not token.isascii() or not token.isprintable() or token != token.strip():
            logger.warning("The Azure DevOps token provider returned a token that can't be sent in a header.")
            raise _RequestFailedError(kind=_FailureKind.TOKEN)
        return token

    async def _send_async(
        self, *, method: str, url: str, token: str, document: list[dict[str, Any]] | None
    ) -> httpx.Response:
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        content = None
        if document is not None:
            headers["Content-Type"] = "application/json-patch+json"
            content = json.dumps(document)
        async with get_httpx_client(use_async=True, timeout=self.REQUEST_TIMEOUT_SECONDS) as client:
            return await client.request(
                method, url, params={"api-version": self.API_VERSION}, headers=headers, content=content
            )


def _parse_organization_url(organization_url: str) -> tuple[str, str]:
    url = organization_url.strip()
    for pattern in (_DEV_AZURE_URL, _VISUAL_STUDIO_URL):
        match = pattern.fullmatch(url)
        if match:
            return url.rstrip("/"), str(match.group("org"))
    raise ValueError(
        "organization_url must be https://dev.azure.com/{organization} or https://{organization}.visualstudio.com, "
        f"not {organization_url!r}."
    )


def _require_text(*, name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must not be empty.")
    return value


def _require_collection(*, name: str, value: Collection[str]) -> Collection[str]:
    if isinstance(value, str):
        raise TypeError(f"{name} takes a collection of strings, not a single string.")
    return value


def _is_one_of(name: str, *, names: Collection[str]) -> bool:
    folded = name.casefold()
    return any(folded == other.casefold() for other in names)


def _field_sources(fields: FindingFields) -> Iterator[tuple[str, tuple[FindingField, int]]]:
    """
    Pair each finding field and level key with its field and its depth: 0 for the field, then 1 for each level.

    Yields:
        tuple[str, tuple[FindingField, int]]: Each key with its field and depth.
    """
    for field in [fields.severity, *fields.fields]:
        yield field.key, (field, 0)
        for depth, (level_key, _) in enumerate(field.levels, start=1):
            yield level_key, (field, depth)


def _field_labels(fields: FindingFields) -> dict[str, str]:
    labels = {}
    for field in [fields.severity, *fields.fields]:
        labels[field.key] = field.label
        labels.update(field.levels)
    return labels


def _options_at(*, options: list[FindingFieldOption], depth: int) -> Iterator[FindingFieldOption]:
    level = options
    for _ in range(depth):
        level = [child for option in level for child in option.children]
    return iter(level)


def _stored_value(*, item: FindingPublishPlanItem, key: str) -> str:
    finding = item.finding
    value = str(finding.severity) if key == "severity" else finding.field_values.get(key, "")
    return value if value.strip() else ""


def _non_blank(value: str | None) -> str | None:
    return value.strip() if value and value.strip() else None


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _nested_text(body: Mapping[str, Any], *keys: str) -> str:
    value: object = body
    for key in keys:
        value = value.get(key) if isinstance(value, Mapping) else None
    return _text(value)


def _html(value: str) -> str:
    """
    Escape authored text for an HTML field, keeping its line breaks.

    Returns:
        str: The text with control characters marked, HTML escaped and line breaks as ``<br>``.
    """
    return html.escape(plain_text(value)).replace("\n", "<br>")


def _join_with_rule(*, main: str, appendix: str) -> str:
    return f"{main}<hr>{appendix}" if main and appendix else main or appendix


def _paths_html(paths: tuple[FindingReportPath, ...]) -> str:
    items = []
    for path in paths:
        steps = PATH_STEP_SEPARATOR.join(
            _html(step.title) if step.demonstrated else f"{_html(step.title)} ({STEP_NOT_DEMONSTRATED})"
            for step in path.steps
        )
        text = f"<b>{_html(path.name)}</b> ({path.status.capitalize()})"
        if path.description:
            text += f"<br>{_html(path.description)}"
        if steps:
            text += f"<br>Steps: {steps}"
        items.append(f"<li>{text}</li>")
    return f"<p><b>Attack paths</b></p><ul>{''.join(items)}</ul>"


def _evidence_html(evidence: tuple[FindingReportEvidence, ...]) -> str:
    if not evidence:
        return ""
    items = []
    for reference in evidence:
        title = _html(reference.title)
        link = _safe_link(reference.link_url)
        lines = [f'<a href="{link}">{title}</a>' if link else f"<b>{title}</b>"]
        if reference.summary:
            lines.append(DETAIL_SEPARATOR.join(_labelled_html(field) for field in reference.summary))
        lines.extend(_labelled_html(field) for field in reference.details)
        if reference.unavailable:
            lines.append(UNAVAILABLE_EVIDENCE)
        items.append(f"<li>{'<br>'.join(lines)}</li>")
    return f"<ul>{''.join(items)}</ul>"


def _labelled_html(field: FindingReportField) -> str:
    return f"{_html(field.label)}: {_html(field.value)}"


def _safe_link(url: str | None) -> str | None:
    """
    Accept only an absolute ``http`` or ``https`` link without whitespace or control characters.

    Returns:
        str | None: The link escaped for an ``href`` attribute, or None to show the title without a link.
    """
    if not url or any(character.isspace() or unicodedata.category(character) in ("Cc", "Cs") for character in url):
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.scheme.casefold() not in ("http", "https") or not parts.netloc:
        return None
    return html.escape(url, quote=True)


def _history_note(*, run_id: str, finding_id: str, requested_by: FindingPublishRequester | None) -> str:
    name = _non_blank(requested_by.name) if requested_by else None
    email = _non_blank(requested_by.email) if requested_by else None
    who = f"{name} ({email})" if name and email else name or email or "an unknown requester"
    return f"Published from PyRIT by {who}. Run {run_id}, finding {finding_id}."


def _created_work_item(body: Mapping[str, Any]) -> tuple[str, str]:
    work_item_id = body.get("id")
    html_url = _nested_text(body, "_links", "html", "href")
    valid_id = isinstance(work_item_id, int) and not isinstance(work_item_id, bool)
    if not valid_id or not 1 <= work_item_id <= _MAX_WORK_ITEM_ID or not html_url:
        raise FindingPublishCreateError(
            "Couldn't get an answer from Azure DevOps (unreadable response). This work item might exist anyway. "
            "Look for it in Azure DevOps before publishing this finding again.",
            outcome_unknown=True,
        )
    return str(work_item_id), html_url


def _read_response(response: httpx.Response) -> Mapping[str, Any]:
    status = response.status_code
    body = _json_object(response)
    if 200 <= status < 300:
        if body is None:
            raise _RequestFailedError(
                kind=_FailureKind.NO_ANSWER,
                detail="unreadable response",
                status=status,
                diagnostics=_diagnostics(response),
            )
        return body
    message = _text((body or {}).get("message")).strip()
    kind = _FailureKind.REJECTED if 400 <= status < 500 else _FailureKind.NO_ANSWER
    raise _RequestFailedError(
        kind=kind, detail=f"HTTP {status}", status=status, service_message=message, diagnostics=_diagnostics(response)
    )


def _json_object(response: httpx.Response) -> Mapping[str, Any] | None:
    try:
        body = response.json()
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


def _diagnostics(response: httpx.Response) -> dict[str, str]:
    """
    Collect what helps an administrator read a failure: never the service's message text, which can quote values.

    Returns:
        dict[str, str]: The HTTP status, the service's type key and TF or VS code, and the rate-limit headers.
    """
    diagnostics = {"HTTP": str(response.status_code)}
    body = _json_object(response) or {}
    type_key = _text(body.get("typeKey"))
    if type_key:
        diagnostics["typeKey"] = type_key
    code = _SERVICE_CODE.match(_text(body.get("message")))
    if code:
        diagnostics["code"] = code.group(0)
    diagnostics.update({name: response.headers[name] for name in _RATE_LIMIT_HEADERS if name in response.headers})
    return diagnostics


def _error_type(exc: httpx.RequestError) -> dict[str, str]:
    """
    Name a transport error by its type only: its message can quote the request, including its headers.

    Returns:
        dict[str, str]: The error's class name, such as ``RemoteProtocolError``.
    """
    return {"error": type(exc).__name__}


def _warn_if_slowed(*, method: str, response: httpx.Response, run_id: str | None) -> None:
    delay = response.headers.get("X-RateLimit-Delay")
    if "Retry-After" not in response.headers and not _is_nonzero(delay):
        return
    headers = ", ".join(f"{name} {response.headers[name]}" for name in _RATE_LIMIT_HEADERS if name in response.headers)
    run = f", run {run_id}" if run_id else ""
    logger.warning(
        "Azure DevOps is slowing the publishing identity: %s HTTP %s, %s%s.", method, response.status_code, headers, run
    )


def _is_nonzero(value: str | None) -> bool:
    if value is None:
        return False
    try:
        return float(value) != 0
    except ValueError:
        return True


def _failure_message(failure: _RequestFailedError) -> str:
    if failure.kind == _FailureKind.TOKEN:
        return _TOKEN_MESSAGE
    if failure.kind == _FailureKind.UNREACHABLE:
        return _UNREACHABLE_MESSAGE
    if failure.kind == _FailureKind.NO_ANSWER:
        return _no_answer_message(failure.detail)
    if failure.status in _STATUS_MESSAGES:
        return _STATUS_MESSAGES[failure.status]
    if failure.service_message:
        return f"Azure DevOps rejected the request (HTTP {failure.status}): {failure.service_message}"
    return f"Azure DevOps rejected the request (HTTP {failure.status})."


def _no_answer_message(detail: str) -> str:
    return f"Couldn't get an answer from Azure DevOps ({detail}). Try again in a few minutes."
