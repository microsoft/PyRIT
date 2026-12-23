# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Publish findings as Azure DevOps work items under an existing work item."""

import asyncio
import json
import logging
import re
import socket
import ssl
import unicodedata
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from time import monotonic
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from pyrit.auth import get_azure_async_token_provider, resolve_token_async
from pyrit.common.net_utility import get_httpx_client
from pyrit.models import (
    ComponentIdentifier,
    FindingFields,
    FindingFieldType,
    WorkItemPublishDestination,
    WorkItemPublishedItem,
    WorkItemPublisherInfo,
    WorkItemPublishProblem,
    WorkItemPublishRequester,
)
from pyrit.output.finding_report.format import TextFindingReportFormat
from pyrit.output.finding_report.html import HtmlFindingReportFormat
from pyrit.output.work_item_publisher.base import WorkItemPublisher, _non_blank
from pyrit.output.work_item_publisher.errors import (
    WorkItemPublishCreateError,
    WorkItemPublishDeadlineError,
    WorkItemPublishDestinationError,
    WorkItemPublisherUnavailableError,
)
from pyrit.output.work_item_publisher.mapping import (
    WorkItemContent,
    WorkItemFieldKind,
    WorkItemFieldMap,
    _field_sources,
    _options_at,
)
from pyrit.output.work_item_publisher.plan import WorkItemPublishPlan, WorkItemPublishPlanItem

logger = logging.getLogger(__name__)

_TITLE = "System.Title"
_AREA_PATH = "System.AreaPath"
_ITERATION_PATH = "System.IterationPath"
_ASSIGNED_TO = "System.AssignedTo"
_HISTORY = "System.History"
_SET_BY_PUBLISHER = (_TITLE, _AREA_PATH, _ITERATION_PATH, _ASSIGNED_TO, _HISTORY)
# The HTML fields of the Basic, Agile, Scrum and CMMI processes, from Microsoft Learn's work item field references
# and, for CMMI's change request and review fields, the CMMI process template. Every other field in a built-in
# namespace holds plain values. Other fields, such as Custom ones, are trusted to be what the field map declares,
# because their types can only be read from the service.
_HTML_FIELDS = (
    "System.Description",
    "Microsoft.VSTS.Common.AcceptanceCriteria",
    "Microsoft.VSTS.Common.Resolution",
    "Microsoft.VSTS.TCM.ReproSteps",
    "Microsoft.VSTS.TCM.SystemInfo",
    "Microsoft.VSTS.TCM.Steps",
    "Microsoft.VSTS.TCM.Parameters",
    "Microsoft.VSTS.TCM.LocalDataSource",
    "Microsoft.VSTS.CMMI.Symptom",
    "Microsoft.VSTS.CMMI.ProposedFix",
    "Microsoft.VSTS.CMMI.Analysis",
    "Microsoft.VSTS.CMMI.CorrectiveActionActualResolution",
    "Microsoft.VSTS.CMMI.CorrectiveActionPlan",
    "Microsoft.VSTS.CMMI.ContingencyPlan",
    "Microsoft.VSTS.CMMI.MitigationPlan",
    "Microsoft.VSTS.CMMI.MitigationTriggers",
    "Microsoft.VSTS.CMMI.ImpactAssessmentHtml",
    "Microsoft.VSTS.CMMI.Justification",
    "Microsoft.VSTS.CMMI.ImpactOnArchitecture",
    "Microsoft.VSTS.CMMI.ImpactOnDevelopment",
    "Microsoft.VSTS.CMMI.ImpactOnTechnicalPublications",
    "Microsoft.VSTS.CMMI.ImpactOnTest",
    "Microsoft.VSTS.CMMI.ImpactOnUserExperience",
    "Microsoft.VSTS.CMMI.Minutes",
    "Microsoft.VSTS.CMMI.Comments",
    "Microsoft.Feedback.ApplicationLaunchInstructions",
)
_BUILT_IN_NAMESPACES = (
    "System.",
    "Microsoft.VSTS.",
    "Microsoft.CodeReview.",
    "Microsoft.Feedback.",
    "Microsoft.Common.",
)
_PARENT_LINK = "System.LinkTypes.Hierarchy-Reverse"
_MAX_WORK_ITEM_ID = 2_147_483_647
_ORGANIZATION = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,48}[A-Za-z0-9])?")
_WORK_ITEM_ID = re.compile(r"[0-9]{1,10}")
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
# A connect failure's message, by its cause, so the advice fits a lasting setup problem as well as a passing one.
_UNREACHABLE_MESSAGES = {
    "tls": (
        "Couldn't reach Azure DevOps: the secure connection (TLS) failed. Check this machine's proxy settings and that "
        "it trusts the certificate it receives."
    ),
    "dns": (
        "Couldn't reach Azure DevOps: its address couldn't be looked up. Check this machine's DNS and proxy settings."
    ),
    "timeout": "Couldn't reach Azure DevOps in time. Try again in a few minutes.",
    "connect": "Couldn't reach Azure DevOps. Check this machine's network and proxy settings, then try again.",
}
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


@dataclass(frozen=True)
class _ParentWorkItem:
    """The work item that new items go under, as ``_open_destination_async`` read it."""

    id: int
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


class AzureDevOpsWorkItemPublisher(WorkItemPublisher[_ParentWorkItem]):
    """
    Publishes findings as Azure DevOps work items under an existing work item, through REST API 7.1.

    The destination is an existing work item of one of ``destination_work_item_types``, given by its ID or its link.
    Each finding becomes a work item of ``work_item_type``, linked as a child of the destination, and a sub-finding's
    body names its parent finding in a "Part of" note. With ``nest_sub_findings``, a sub-finding instead goes under its
    parent finding's new work item. Its Area and Iteration are copied from the destination, it is assigned to the
    requester, and its History notes the requester, the run ID and the finding ID. ``bypassRules`` is never set, so
    the project's rules apply. Titles and ``TEXT`` values are never shortened; a value Azure DevOps can't hold is a
    problem to fix before publishing.

    The field map's body takes the rest of each finding as HTML, so it must be an HTML field such as
    ``System.Description``, as must every ``RICH_TEXT`` field, and a ``TEXT`` or ``CHOICE`` value, written as is,
    must not go to an HTML field. ``check_fields`` knows the types of the Basic, Agile, Scrum and CMMI processes'
    fields (``System.*``, ``Microsoft.VSTS.*`` and the other ``Microsoft.*`` namespaces they use). It trusts the kind
    the field map declares for every other field, such as a ``Custom.*`` one, because only Azure DevOps knows its type:
    declare a custom HTML field ``RICH_TEXT``.

    The constructor does no I/O. Requests use the publishing identity's Azure DevOps token, by default from
    ``get_azure_async_token_provider``, and each request, including getting a token from an asynchronous provider,
    takes at most ``REQUEST_TIMEOUT_SECONDS``. A request starts only while that much time is left before the caller's
    deadline, so it ends by then; with less left, ``WorkItemPublishDeadlineError`` is raised before getting a token,
    and nothing is sent. Connecting, and then the TLS handshake, each take at most
    ``CONNECT_TIMEOUT_SECONDS`` of that time, so a connection that stalls after a prompt token is reported as
    unreachable, not as a request that might have arrived. A request that might create an item is never retried.
    """

    API_VERSION: str = "7.1"
    AZURE_DEVOPS_SCOPE: str = "499b84ac-1321-427f-aa17-267ca6975798/.default"
    REQUEST_TIMEOUT_SECONDS: float = 30.0
    # httpx gives the TCP connection and then the TLS handshake this limit each. Twice it stays below
    # REQUEST_TIMEOUT_SECONDS, so unless getting the token took more than the difference, a connection that stalls
    # fails as unreachable, which proves nothing was sent, before the request's limit ends it as a request that Azure
    # DevOps might have received.
    CONNECT_TIMEOUT_SECONDS: float = 10.0
    MAX_SINGLE_LINE_LENGTH: int = 255

    _ITEM_FORMAT = HtmlFindingReportFormat()

    def __init__(
        self,
        *,
        organization: str,
        project: str,
        work_item_type: str,
        destination_work_item_types: Collection[str],
        field_map: WorkItemFieldMap,
        fixed_fields: Mapping[str, str | bool] | None = None,
        nest_sub_findings: bool = False,
        token_provider: Callable[[], str | Awaitable[str]] | None = None,
    ) -> None:
        """
        Configure the publisher without contacting Azure DevOps.

        Args:
            organization (str): The organization's name, such as ``contoso`` for ``https://dev.azure.com/contoso``.
            project (str): The project that new work items, and the destination, belong to.
            work_item_type (str): The type of the new work items.
            destination_work_item_types (Collection[str]): The types a destination work item may have.
            field_map (WorkItemFieldMap): The Azure DevOps field for each finding field and level key, including
                ``severity``, by reference name, and the HTML field that takes the rest of each finding as its body.
            fixed_fields (Mapping[str, str | bool] | None): Values written to every new work item, by field reference
                name. Defaults to None.
            nest_sub_findings (bool): Whether a sub-finding goes under its parent finding's new work item when both
                are published in one run. Otherwise every finding goes under the destination with a "Part of" note.
                Every new work item has the one ``work_item_type``, so nesting links items of the same type: Azure
                DevOps backlogs can't reorder them, and sprint backlogs and taskboards show only the child. Turn it on
                only for a type that isn't on a team's backlog. Defaults to False.
            token_provider (Callable[[], str | Awaitable[str]] | None): Returns an Azure DevOps access token,
                asynchronously or not, through ``pyrit.auth.resolve_token_async``. A synchronous provider runs on the
                event loop, so one that blocks, as a credential waiting for an interactive sign-in does, stalls the
                loop until it returns, and neither ``REQUEST_TIMEOUT_SECONDS`` nor the caller's deadline can stop it;
                a token it returns after ``REQUEST_TIMEOUT_SECONDS`` is reported as a token failure, and the request
                isn't sent. Prefer an asynchronous provider.
                Defaults to None, which creates ``get_azure_async_token_provider`` with ``AZURE_DEVOPS_SCOPE`` on the
                first request.

        Raises:
            ValueError: If ``organization`` isn't an organization's name, or a required value is empty or blank.
            TypeError: If ``destination_work_item_types`` is a single string.
        """
        super().__init__(field_map=field_map)
        self._organization = _parse_organization(organization)
        self._organization_url = f"https://dev.azure.com/{self._organization}"
        self._project = _require_text(name="project", value=project)
        self._work_item_type = _require_text(name="work_item_type", value=work_item_type)
        self._destination_types = _require_types(destination_work_item_types)
        self._fixed_fields: dict[str, str | bool] = dict(fixed_fields or {})
        for name in self._fixed_fields:
            _require_text(name="A fixed field's name", value=name)
        self._nest_sub_findings = nest_sub_findings
        self._token_provider = token_provider

    @property
    def info(self) -> WorkItemPublisherInfo:
        """Azure DevOps, asking for the existing work item that new work items go under, by its ID or link."""
        types = " or ".join(self._destination_types)
        return WorkItemPublisherInfo(
            display_name="Azure DevOps",
            destination_label="Parent work item",
            destination_hint=(
                f"Paste the ID or link of the {types} work item to publish under, "
                f"in {self._organization_url}/{self._project}."
            ),
        )

    @property
    def item_format(self) -> TextFindingReportFormat:
        """HTML, which Azure DevOps rich-text fields take."""
        return self._ITEM_FORMAT

    @property
    def nest_sub_findings(self) -> bool:
        """Whether a sub-finding goes under its parent finding's new work item when both are published."""
        return self._nest_sub_findings

    def _destination_field_errors(self, *, fields: FindingFields) -> list[str]:
        """
        List the field map's and fixed fields' breaks of Azure DevOps's rules.

        Field names are reference names without surrounding spaces, each field is written from one source, the
        publisher's own fields aren't targeted, rich text goes only to HTML fields, and every option key that a
        ``CHOICE`` field sends fits in a single-line Azure DevOps value.

        Args:
            fields (FindingFields): The active finding fields.

        Returns:
            list[str]: One sentence per problem, or none.
        """
        return [*self._name_errors(), *self._target_errors(), *self._html_errors(), *self._choice_errors(fields)]

    def _check_plan(
        self, *, plan: WorkItemPublishPlan, contents: tuple[WorkItemContent, ...], fields: FindingFields
    ) -> list[WorkItemPublishProblem]:
        """
        Report titles and ``TEXT`` values that Azure DevOps can't hold as a create would write them.

        Args:
            plan (WorkItemPublishPlan): The planned findings.
            contents (tuple[WorkItemContent, ...]): What each planned finding's work item would hold, in plan order.
            fields (FindingFields): The active finding fields.

        Returns:
            list[WorkItemPublishProblem]: A problem for each value that has a line break or is too long.
        """
        problems = []
        for item, content in zip(plan.items, contents, strict=True):
            problems.extend(
                WorkItemPublishProblem(finding_id=item.finding.id, title=item.finding.title, message=message)
                for message in self._single_line_problems(item=item, content=content)
            )
        return problems

    async def _open_destination_async(
        self, *, destination: str, deadline: float | None
    ) -> tuple[WorkItemPublishDestination, _ParentWorkItem]:
        """
        Parse the destination's ID or link, then read the work item and check its project and type.

        Args:
            destination (str): A work item ID, or a work item link in the configured organization.
            deadline (float | None): The ``time.monotonic()`` value by which the call must finish, or None.

        Returns:
            tuple[WorkItemPublishDestination, _ParentWorkItem]: The destination, and the work item with
                its Area and Iteration to copy.

        Raises:
            WorkItemPublishDestinationError: If the destination is invalid, missing, not visible, in another project
                or of another type.
            WorkItemPublisherUnavailableError: If the token, the connection or the response failed, or Azure DevOps
                rejected the publishing identity.
            WorkItemPublishDeadlineError: If less than ``REQUEST_TIMEOUT_SECONDS`` is left before the deadline.
        """
        work_item_id = self._parse_destination(destination)
        try:
            body = await self._request_async(
                method="GET", url=f"{self._organization_url}/_apis/wit/workitems/{work_item_id}", deadline=deadline
            )
        except _RequestFailedError as failure:
            if failure.status == 404:
                raise WorkItemPublishDestinationError(
                    f"Work item {work_item_id} doesn't exist, or the publishing identity can't see it.",
                    diagnostics=failure.diagnostics,
                ) from failure
            raise WorkItemPublisherUnavailableError(
                _failure_message(failure), diagnostics=failure.diagnostics
            ) from failure
        return self._read_destination(work_item_id=work_item_id, body=body)

    async def _create_item_async(
        self,
        *,
        item: WorkItemPublishPlanItem,
        content: WorkItemContent,
        parent_external_id: str | None,
        context: _ParentWorkItem,
        run_id: str,
        requested_by: WorkItemPublishRequester | None,
        deadline: float | None,
    ) -> WorkItemPublishedItem:
        """
        Create one work item under its parent with a JSON Patch document.

        Args:
            item (WorkItemPublishPlanItem): The planned finding.
            content (WorkItemContent): The finished field values and body, in HTML.
            parent_external_id (str | None): The parent finding's new work item, or None for the destination.
            context (_ParentWorkItem): The destination, with the Area and Iteration to copy.
            run_id (str): The run's ID, written to the History.
            requested_by (WorkItemPublishRequester | None): The person the work item is assigned to, or None.
            deadline (float | None): The ``time.monotonic()`` value by which the call must finish, or None.

        Returns:
            WorkItemPublishedItem: The new work item.

        Raises:
            WorkItemPublishDeadlineError: Before sending, if less than ``REQUEST_TIMEOUT_SECONDS`` is left.
            WorkItemPublishCreateError: If the work item wasn't created, or might have been.
        """
        parent_id = str(context.id) if parent_external_id is None else parent_external_id
        document = self._work_item_document(
            item=item, content=content, parent_id=parent_id, context=context, run_id=run_id, requested_by=requested_by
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
            error = _create_failure(failure=failure, requested_by=requested_by)
            raise error from failure
        external_id, html_url = _created_work_item(body)
        return WorkItemPublishedItem(
            finding_id=item.finding.id,
            title=item.entry.title,
            external_id=external_id,
            url=html_url,
            parent_external_id=parent_external_id,
        )

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Record every setting that shapes the work items, without credentials.

        Returns:
            ComponentIdentifier: The publisher's identity.
        """
        return ComponentIdentifier.of(
            self,
            params={
                "organization": self._organization,
                "project": self._project,
                "work_item_type": self._work_item_type,
                "destination_work_item_types": sorted(self._destination_types),
                "field_map": self.field_map.identifier_params,
                "fixed_fields": dict(sorted(self._fixed_fields.items())),
                "nest_sub_findings": self._nest_sub_findings,
            },
        )

    # Configuration checks

    def _name_errors(self) -> Iterator[str]:
        # A name with surrounding spaces isn't a reference name, and it would dodge the field type checks below.
        names = [*(target.name for target in self.field_map.fields.values()), self.field_map.body.name]
        for name in sorted({*names, *self._fixed_fields}):
            if name != name.strip():
                yield f"Field name {name!r} has surrounding spaces; write the Azure DevOps reference name exactly."

    def _target_errors(self) -> Iterator[str]:
        mapped = sorted(self.field_map.fields.items())
        body = self.field_map.body.name
        counts = Counter(target.name.casefold() for _, target in mapped)
        for name in sorted({target.name for _, target in mapped if counts[target.name.casefold()] > 1}):
            yield f"Only one key can map to '{name}', because an Azure DevOps field holds one value."
        # Reference names ignore case, so two fixed fields that differ only by case set one field twice.
        fixed_counts = Counter(name.casefold() for name in self._fixed_fields)
        for name in sorted(name for name in self._fixed_fields if fixed_counts[name.casefold()] > 1):
            yield f"Only one fixed field can set '{name}', because an Azure DevOps field holds one value."
        for key, target in mapped:
            if _is_one_of(target.name, names=(body,)):
                yield f"'{key}' maps to '{target.name}', which is the body."
        for name in [*(target.name for _, target in mapped), body, *self._fixed_fields]:
            if _is_one_of(name, names=_SET_BY_PUBLISHER):
                yield f"'{name}' is set by the publisher, so neither the field map nor a fixed field can target it."
        for name in self._fixed_fields:
            if _is_one_of(name, names=(body, *(target.name for _, target in mapped))):
                yield f"Fixed field '{name}' is also written from the findings."

    def _html_errors(self) -> Iterator[str]:
        body = self.field_map.body.name
        if _is_plain_built_in_field(body):
            yield f"The body '{body}' isn't an HTML field. Set it to an HTML field, such as System.Description."
        for key, target in sorted(self.field_map.fields.items()):
            if target.kind != WorkItemFieldKind.RICH_TEXT and _is_one_of(target.name, names=_HTML_FIELDS):
                yield f"'{key}' maps to '{target.name}', an HTML field, so its kind must be rich_text."
            elif target.kind == WorkItemFieldKind.RICH_TEXT and _is_plain_built_in_field(target.name):
                yield f"'{key}' is rich_text, but '{target.name}' isn't an HTML field; map it as text or choice."

    def _choice_errors(self, fields: FindingFields) -> Iterator[str]:
        sources = {key: (finding_field, depth) for key, finding_field, depth in _field_sources(fields)}
        for key, target in sorted(self.field_map.fields.items()):
            if target.kind != WorkItemFieldKind.CHOICE or key not in sources:
                continue
            finding_field, depth = sources[key]
            if finding_field.type != FindingFieldType.CHOICE:
                continue
            for option in _options_at(options=finding_field.options, depth=depth):
                if self._single_line_problem(label="", noun="", value=option.key) is not None:
                    yield (
                        f"Option key {option.key!r} of '{key}' must be one line of at most "
                        f"{self.MAX_SINGLE_LINE_LENGTH} characters, as Azure DevOps counts them."
                    )

    # Plan checks

    def _single_line_problems(self, *, item: WorkItemPublishPlanItem, content: WorkItemContent) -> Iterator[str]:
        """
        Check the title and each ``TEXT`` value exactly as the create would send them.

        Yields:
            str: A message for each value that has a line break or is too long.
        """
        entry = item.entry
        labels = {field.key: field.label for field in (entry.severity, *entry.fields) if field.key is not None}
        values = [("Title", "titles", entry.title)]
        values.extend(
            (labels.get(value.key, value.key), "single-line fields", value.value)
            for value in content.values
            if value.field.kind == WorkItemFieldKind.TEXT
        )
        for label, noun, value in values:
            message = self._single_line_problem(label=label, noun=noun, value=value)
            if message is not None:
                yield message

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
        work_item_id = text if _WORK_ITEM_ID.fullmatch(text) else self._work_item_id_from_url(text)
        if work_item_id is None or not 1 <= int(work_item_id) <= _MAX_WORK_ITEM_ID:
            raise WorkItemPublishDestinationError(
                f"Paste a work item ID, or a link from {self._organization_url}, such as "
                f"{self._organization_url}/{quote(self._project)}/_workitems/edit/12345."
            )
        return int(work_item_id)

    def _work_item_id_from_url(self, text: str) -> str | None:
        """
        Read a work item ID from a link in the configured organization, without fetching it.

        Returns:
            str | None: The ID's digits, or None if the text isn't such a link.
        """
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
    ) -> tuple[WorkItemPublishDestination, _ParentWorkItem]:
        """
        Check the destination's project and type, and keep what new work items copy from it.

        Returns:
            tuple[WorkItemPublishDestination, _ParentWorkItem]: The destination and the work item.

        Raises:
            WorkItemPublisherUnavailableError: If the response doesn't describe a work item.
            WorkItemPublishDestinationError: If the work item is in another project or of another type.
        """
        fields = body.get("fields")
        html_url = _nested_text(body, "_links", "html", "href")
        if not isinstance(fields, Mapping) or not html_url:
            raise WorkItemPublisherUnavailableError(_no_answer_message("unreadable response"))
        project = _text(fields.get("System.TeamProject"))
        # The message doesn't name the other project, so a preview can't reveal projects the operator can't see.
        if project.casefold() != self._project.casefold():
            raise WorkItemPublishDestinationError(f"Work item {work_item_id} isn't in the {self._project} project.")
        work_item_type = _text(fields.get("System.WorkItemType"))
        if not _is_one_of(work_item_type, names=self._destination_types):
            raise WorkItemPublishDestinationError(
                f"Work item {work_item_id} is of type {work_item_type or 'unknown'}. Paste a work item of type "
                f"{' or '.join(self._destination_types)}."
            )
        destination = WorkItemPublishDestination(
            id=str(work_item_id),
            title=_text(fields.get(_TITLE)),
            url=html_url,
            location=f"{self._organization} / {project}",
        )
        parent = _ParentWorkItem(
            id=work_item_id,
            area_path=_text(fields.get(_AREA_PATH)),
            iteration_path=_text(fields.get(_ITERATION_PATH)),
        )
        return destination, parent

    # Work items

    def _work_item_document(
        self,
        *,
        item: WorkItemPublishPlanItem,
        content: WorkItemContent,
        parent_id: str,
        context: _ParentWorkItem,
        run_id: str,
        requested_by: WorkItemPublishRequester | None,
    ) -> list[dict[str, Any]]:
        """
        Build the JSON Patch document that creates one work item, leaving out empty values.

        Returns:
            list[dict[str, Any]]: One ``add`` per field, then the link to the parent.
        """
        email = _non_blank(requested_by.email) if requested_by else None
        values: dict[str, str | bool] = {
            _TITLE: item.entry.title,
            **{value.field.name: value.value for value in content.values},
            self.field_map.body.name: content.body,
            **self._fixed_fields,
            _AREA_PATH: context.area_path,
            _ITERATION_PATH: context.iteration_path,
            _ASSIGNED_TO: email or "",
            _HISTORY: self._publish_note(item=item, run_id=run_id, requested_by=requested_by),
        }
        document: list[dict[str, Any]] = [
            {"op": "add", "path": f"/fields/{name}", "value": value} for name, value in values.items() if value != ""
        ]
        parent_url = f"{self._organization_url}/_apis/wit/workItems/{parent_id}"
        document.append({"op": "add", "path": "/relations/-", "value": {"rel": _PARENT_LINK, "url": parent_url}})
        return document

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
            WorkItemPublishDeadlineError: Before getting a token, if less than a full request timeout is left.
            _RequestFailedError: If the request failed, classified by whether it could have reached Azure DevOps.
        """
        if deadline is not None and deadline - monotonic() < self.REQUEST_TIMEOUT_SECONDS:
            raise WorkItemPublishDeadlineError("Too little time is left to send another request to Azure DevOps.")
        sent = False
        # A transport error's text can quote the request, including its headers, so the failure is raised outside
        # the handler and keeps only error types, never the error itself in its chain.
        failure: _RequestFailedError
        try:
            async with asyncio.timeout(self.REQUEST_TIMEOUT_SECONDS) as limit:
                token = await self._get_token_async()
                # A synchronous provider runs on the event loop, where the time limit can't stop it, so a token that
                # comes after the limit is a token timeout, and nothing is sent.
                ends_at = limit.when()
                if ends_at is not None and asyncio.get_running_loop().time() >= ends_at:
                    logger.warning("Getting an Azure DevOps token for the publishing identity timed out.")
                    raise _RequestFailedError(kind=_FailureKind.TOKEN)
                sent = True
                response = await self._send_async(method=method, url=url, token=token, document=document)
        except TimeoutError:
            if not sent:
                logger.warning("Getting an Azure DevOps token for the publishing identity timed out.")
                failure = _RequestFailedError(kind=_FailureKind.TOKEN)
            else:
                failure = _RequestFailedError(kind=_FailureKind.NO_ANSWER, detail="timed out")
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ProxyError) as exc:
            # Each request opens its own connection and writes nothing to Azure DevOps before it connects. A proxy
            # error means the proxy refused the tunnel to Azure DevOps, so nothing reached it either.
            failure = _connect_failure(exc)
        except httpx.TimeoutException as exc:
            failure = _RequestFailedError(kind=_FailureKind.NO_ANSWER, detail="timed out", diagnostics=_error_type(exc))
        except httpx.RequestError as exc:
            failure = _RequestFailedError(
                kind=_FailureKind.NO_ANSWER, detail="no response", diagnostics=_error_type(exc)
            )
        else:
            _warn_if_slowed(method=method, response=response, run_id=run_id)
            return _read_response(response)
        raise failure

    async def _get_token_async(self) -> str:
        """
        Get a token through ``resolve_token_async``, creating the default token provider on the first request.

        Returns:
            str: A token that can be sent in a header.

        Raises:
            _RequestFailedError: If the provider fails or returns something that isn't a usable token.
        """
        token: object = None
        error_type = ""
        try:
            if self._token_provider is None:
                self._token_provider = get_azure_async_token_provider(self.AZURE_DEVOPS_SCOPE)
            token = await resolve_token_async(token_provider=self._token_provider)
        except Exception as exc:
            # A credential's message can name the account or tenant, so, as for a transport error, only its type is
            # logged and kept, and the failure is raised outside this handler, never with the error in its chain.
            error_type = type(exc).__name__
        if error_type:
            logger.warning("Couldn't get an Azure DevOps token for the publishing identity (%s).", error_type)
            raise _RequestFailedError(kind=_FailureKind.TOKEN, diagnostics={"error": error_type})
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
        timeout = httpx.Timeout(self.REQUEST_TIMEOUT_SECONDS, connect=self.CONNECT_TIMEOUT_SECONDS)
        async with get_httpx_client(use_async=True, timeout=timeout) as client:
            return await client.request(
                method, url, params={"api-version": self.API_VERSION}, headers=headers, content=content
            )


def _parse_organization(organization: str) -> str:
    name = organization.strip()
    if not _ORGANIZATION.fullmatch(name):
        raise ValueError(
            "organization must be the organization's name, such as 'contoso' for https://dev.azure.com/contoso, "
            f"not {organization!r}."
        )
    return name


def _require_text(*, name: str, value: str) -> str:
    """
    Check that a setting has text, and drop its surrounding spaces.

    Returns:
        str: The value without surrounding spaces.

    Raises:
        ValueError: If the value isn't a string, or is empty or blank.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must not be empty.")
    return value.strip()


def _require_types(value: Collection[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        raise TypeError("destination_work_item_types takes a collection of strings, not a single string.")
    types = tuple(_require_text(name="destination_work_item_types", value=name) for name in value)
    if not types:
        raise ValueError("destination_work_item_types needs at least one work item type.")
    return types


def _is_one_of(name: str, *, names: Collection[str]) -> bool:
    folded = name.casefold()
    return any(folded == other.casefold() for other in names)


def _is_plain_built_in_field(name: str) -> bool:
    folded = name.casefold()
    built_in = any(folded.startswith(namespace.casefold()) for namespace in _BUILT_IN_NAMESPACES)
    return built_in and not _is_one_of(name, names=_HTML_FIELDS)


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _nested_text(body: Mapping[str, Any], *keys: str) -> str:
    value: object = body
    for key in keys:
        value = value.get(key) if isinstance(value, Mapping) else None
    return _text(value)


def _create_failure(
    *, failure: _RequestFailedError, requested_by: WorkItemPublishRequester | None
) -> WorkItemPublishCreateError:
    """
    Classify a failed create: unknown unless nothing was sent or Azure DevOps answered that it created nothing.

    Returns:
        WorkItemPublishCreateError: The failure, with its outcome and diagnostics.
    """
    if failure.kind == _FailureKind.NO_ANSWER:
        message = (
            f"Couldn't get an answer from Azure DevOps ({failure.detail}). This work item might exist anyway. "
            "Look for it in Azure DevOps before publishing this finding again."
        )
        return WorkItemPublishCreateError(message, outcome_unknown=True, diagnostics=failure.diagnostics)
    email = _non_blank(requested_by.email) if requested_by else None
    if failure.status == 400 and email and re.search(r"assigned\s?to", failure.service_message, re.IGNORECASE):
        message = _with_service_message(
            f"Azure DevOps couldn't assign the work item to {email} (HTTP 400). Ask the organization's "
            "administrators to add you, or ask a member to publish.",
            failure=failure,
        )
    else:
        message = _failure_message(failure)
    return WorkItemPublishCreateError(message, outcome_unknown=False, diagnostics=failure.diagnostics)


def _created_work_item(body: Mapping[str, Any]) -> tuple[str, str]:
    """
    Read the new work item's ID and link.

    Returns:
        tuple[str, str]: The work item's ID and its web link.

    Raises:
        WorkItemPublishCreateError: With an unknown outcome, if the 2xx response doesn't name a work item.
    """
    work_item_id = body.get("id")
    html_url = _nested_text(body, "_links", "html", "href")
    valid_id = isinstance(work_item_id, int) and not isinstance(work_item_id, bool)
    if not valid_id or not 1 <= work_item_id <= _MAX_WORK_ITEM_ID or not html_url:
        raise WorkItemPublishCreateError(
            "Couldn't get an answer from Azure DevOps (unreadable response). This work item might exist anyway. "
            "Look for it in Azure DevOps before publishing this finding again.",
            outcome_unknown=True,
        )
    return str(work_item_id), html_url


def _read_response(response: httpx.Response) -> Mapping[str, Any]:
    """
    Return a 2xx response's JSON object.

    Returns:
        Mapping[str, Any]: The response's JSON object.

    Raises:
        _RequestFailedError: Rejected for a 4xx, which proves nothing was done, and no answer for anything else.
    """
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


def _connect_failure(exc: httpx.RequestError) -> _RequestFailedError:
    """
    Classify a failure to connect by its cause: TLS, the address lookup, a timeout, or anything else.

    Like every transport error, it keeps no text. Its diagnostics add the cause's type, such as
    ``SSLCertVerificationError`` or ``gaierror``, and for TLS, OpenSSL's reason code, such as
    ``CERTIFICATE_VERIFY_FAILED``.

    Returns:
        _RequestFailedError: An unreachable failure whose detail selects its message.
    """
    diagnostics = _error_type(exc)
    cause = _socket_error(exc)
    if cause is not None:
        diagnostics["cause"] = type(cause).__name__
    if isinstance(exc, httpx.ConnectTimeout):
        category = "timeout"
    elif isinstance(cause, ssl.SSLError):
        category = "tls"
        # OpenSSL sets the reason code; an SSLError raised from Python code has none.
        reason = getattr(cause, "reason", None)
        if isinstance(reason, str) and reason:
            diagnostics["reason"] = reason
    elif isinstance(cause, socket.gaierror):
        category = "dns"
    else:
        category = "connect"
    return _RequestFailedError(kind=_FailureKind.UNREACHABLE, detail=category, diagnostics=diagnostics)


def _socket_error(exc: BaseException) -> OSError | None:
    """
    Find the socket or TLS error that httpx and httpcore wrap in a connect error.

    Returns:
        OSError | None: The deepest ``OSError`` in the error's chain, such as ``ssl.SSLCertVerificationError``,
            ``socket.gaierror`` or ``ConnectionRefusedError``, or None if the chain has none.
    """
    found = None
    seen: set[int] = set()
    current = exc.__cause__ or exc.__context__
    while current is not None and id(current) not in seen:
        if isinstance(current, OSError):
            found = current
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return found


def _warn_if_slowed(*, method: str, response: httpx.Response, run_id: str | None) -> None:
    """Log the rate-limit headers when Azure DevOps says it is slowing, or will slow, the publishing identity."""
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
        return _UNREACHABLE_MESSAGES.get(failure.detail, _UNREACHABLE_MESSAGES["connect"])
    if failure.kind == _FailureKind.NO_ANSWER:
        return _no_answer_message(failure.detail)
    if failure.status in _STATUS_MESSAGES:
        return _with_service_message(_STATUS_MESSAGES[failure.status], failure=failure)
    if failure.service_message:
        return f"Azure DevOps rejected the request (HTTP {failure.status}): {failure.service_message}"
    return f"Azure DevOps rejected the request (HTTP {failure.status})."


def _with_service_message(advice: str, *, failure: _RequestFailedError) -> str:
    """
    Add Azure DevOps's own explanation, when it sent one, after the fixed advice for a rejected request.

    The result goes only to the requester, never to a log, because the service's text can quote values.

    Returns:
        str: The advice, then what Azure DevOps said.
    """
    if not failure.service_message:
        return advice
    return f"{advice} Azure DevOps said: {failure.service_message}"


def _no_answer_message(detail: str) -> str:
    return f"Couldn't get an answer from Azure DevOps ({detail}). Try again in a few minutes."
