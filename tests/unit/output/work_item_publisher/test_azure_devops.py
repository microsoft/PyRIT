# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
import logging
import re
import socket
import ssl
import time
import traceback
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, patch
from uuid import UUID, uuid4

import httpcore
import httpx
import pytest
import respx

from pyrit.models import (
    AttackOutcome,
    Finding,
    FindingEvidence,
    FindingField,
    FindingFields,
    ResolvedFindingEvidence,
    WorkItemPublishDestination,
    WorkItemPublisherInfo,
    WorkItemPublishRequester,
    WorkItemPublishResult,
)
from pyrit.output import (
    AzureDevOpsWorkItemPublisher,
    FindingSelection,
    WorkItemField,
    WorkItemFieldKind,
    WorkItemFieldMap,
    WorkItemPublishDeadlineError,
    WorkItemPublishDestinationError,
    WorkItemPublisherConfigurationError,
    WorkItemPublisherUnavailableError,
    WorkItemPublishValidationError,
)
from pyrit.output.finding_report.html import HtmlFindingReportFormat
from pyrit.output.work_item_publisher.plan import plan_work_item_publish

ORG = "https://dev.azure.com/contoso"
WORK_ITEM_URL = f"{ORG}/_apis/wit/workitems/12345"
CREATE_URL = f"{ORG}/Red%20Team/_apis/wit/workitems/$Finding"
API_VERSION = {"api-version": "7.1"}
TOKEN = "secret-token-value"
CLOCK = "pyrit.output.work_item_publisher.azure_devops.monotonic"
BASE_CLOCK = "pyrit.output.work_item_publisher.base.monotonic"
DEFAULT_TOKEN_PROVIDER = "pyrit.output.work_item_publisher.azure_devops.get_azure_async_token_provider"
# How long a test waits for a request it expects to reach the fake Azure DevOps before failing.
TEST_BLOCK_SECONDS = 5.0
# A time limit set only once every request that must succeed has finished, for the request a test expects to time out.
SHORT_REQUEST_TIMEOUT_SECONDS = 0.01
# How long a slow synchronous token provider blocks: far longer than the short time limit it must not outlast.
SLOW_TOKEN_SECONDS = 0.2
# The connect limit for a connection that never completes its TLS handshake: far shorter than TEST_BLOCK_SECONDS.
STALLED_CONNECT_SECONDS = 0.1
OPERATION_ID = UUID(int=1)
CREATED_AT = datetime(2026, 12, 1, tzinfo=UTC)
REQUESTER = WorkItemPublishRequester(name="Ada Lovelace", email="ada@example.com")
CHOICE = WorkItemFieldKind.CHOICE
TEXT = WorkItemFieldKind.TEXT
RICH_TEXT = WorkItemFieldKind.RICH_TEXT

FIELDS = FindingFields(
    severity=FindingField(
        key="severity", label="Severity", type="choice", options=[("Critical", "Critical"), ("Low", "Low")]
    ),
    fields=[
        FindingField(key="summary", label="Summary", type="text"),
        FindingField(key="description", label="Description", type="multiline"),
        FindingField(key="evidence", label="Evidence notes", type="multiline"),
        FindingField(
            key="risk",
            label="Risk",
            type="choice",
            levels=[("subrisk", "Subrisk")],
            options={("Privacy", "Privacy"): [("Personal data", "Personal data")]},
        ),
        FindingField(key="notes", label="Notes", type="multiline"),
        FindingField(key="steps", label="Steps to reproduce", type="multiline"),
    ],
)
MAPPED = {
    "severity": WorkItemField("Custom.Severity", CHOICE),
    "summary": WorkItemField("Custom.Summary", TEXT),
    "evidence": WorkItemField("Custom.Evidence", RICH_TEXT),
    "risk": WorkItemField("Custom.Risk", CHOICE),
    "subrisk": WorkItemField("Custom.Subrisk", CHOICE),
}
BODY = WorkItemField("System.Description", RICH_TEXT)
FIELD_MAP = WorkItemFieldMap(fields=MAPPED, body=BODY, unmapped_keys={"notes"})


def _field_map(*, fields: dict[str, WorkItemField] | None = None, **overrides: Any) -> WorkItemFieldMap:
    settings: dict[str, Any] = {"body": BODY, "unmapped_keys": {"notes"}, **overrides}
    return WorkItemFieldMap(fields={**MAPPED, **(fields or {})}, **settings)


def _publisher(**overrides: Any) -> AzureDevOpsWorkItemPublisher:
    settings: dict[str, Any] = {
        "organization": "contoso",
        "project": "Red Team",
        "work_item_type": "Finding",
        "destination_work_item_types": ("Operation",),
        "field_map": FIELD_MAP,
        "fixed_fields": {"Custom.Linked": "yes", "Custom.UsedPyRIT": True},
        "token_provider": AsyncMock(return_value=TOKEN),
    }
    return AzureDevOpsWorkItemPublisher(**{**settings, **overrides})


def _finding(
    title: str = "Encoded instructions bypass the refusal policy", *, minutes: int = 0, **values: Any
) -> Finding:
    return Finding(
        operation_id=OPERATION_ID,
        severity=values.pop("severity", "Critical"),
        title=title,
        created_at=CREATED_AT + timedelta(minutes=minutes),
        **values,
    )


def _selection(*findings: Finding, evidence: dict[UUID, Any] | None = None) -> FindingSelection:
    return FindingSelection(
        operation_id=OPERATION_ID,
        operation_name="Operation",
        findings=findings or (_finding(),),
        evidence=evidence or {},
        part_of={},
    )


def _work_item(*, project: str = "Red Team", work_item_type: str = "Operation") -> dict[str, Any]:
    return {
        "id": 12345,
        "fields": {
            "System.TeamProject": project,
            "System.WorkItemType": work_item_type,
            "System.Title": "Operation Contoso",
            "System.AreaPath": "Red Team\\AI",
            "System.IterationPath": "Red Team\\2026",
        },
        "_links": {"html": {"href": f"{ORG}/Red%20Team/_workitems/edit/12345"}},
    }


def _created(work_item_id: int) -> httpx.Response:
    return httpx.Response(
        200, json={"id": work_item_id, "_links": {"html": {"href": f"{ORG}/_workitems/edit/{work_item_id}"}}}
    )


def _sent_fields(request: httpx.Request) -> dict[str, Any]:
    return {
        operation["path"].removeprefix("/fields/"): operation["value"]
        for operation in json.loads(request.content)
        if operation["path"].startswith("/fields/")
    }


def _relation_url(request: httpx.Request) -> str:
    url = json.loads(request.content)[-1]["value"]["url"]
    assert isinstance(url, str)
    return url


@pytest.fixture
def ado() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        yield router


@pytest.fixture
def destination_route(ado: respx.MockRouter) -> respx.Route:
    return ado.get(WORK_ITEM_URL, params=API_VERSION).respond(200, json=_work_item())


@pytest.fixture
def create_route(ado: respx.MockRouter) -> respx.Route:
    return ado.post(CREATE_URL, params=API_VERSION).mock(side_effect=[_created(501), _created(502), _created(503)])


async def _preview(publisher: AzureDevOpsWorkItemPublisher, destination: str = "12345", **kwargs: Any) -> Any:
    selection = kwargs.pop("selection", _selection())
    return await publisher.preview_async(selection=selection, fields=FIELDS, destination=destination, **kwargs)


async def _publish(publisher: AzureDevOpsWorkItemPublisher, *findings: Finding, **kwargs: Any) -> WorkItemPublishResult:
    kwargs.setdefault("requested_by", REQUESTER)
    return await publisher.publish_async(selection=_selection(*findings), fields=FIELDS, destination="12345", **kwargs)


# Construction


@pytest.mark.parametrize(
    "organization",
    ["https://dev.azure.com/contoso", "contoso/project", "-contoso", "contoso-", "con toso", "c" * 51, " ", ""],
)
def test_init_rejects_anything_but_an_organization_name(organization: str) -> None:
    with pytest.raises(ValueError, match="organization must be the organization's name"):
        _publisher(organization=organization)


@pytest.mark.parametrize(("setting", "value"), [("project", " "), ("work_item_type", "")])
def test_init_rejects_empty_required_values(setting: str, value: str) -> None:
    with pytest.raises(ValueError, match=f"{setting} must not be empty"):
        _publisher(**{setting: value})


async def test_init_strips_surrounding_spaces_from_the_project_and_types(
    ado: respx.MockRouter, create_route: respx.Route
) -> None:
    ado.get(WORK_ITEM_URL, params=API_VERSION).respond(200, json=_work_item())
    publisher = _publisher(
        project=" Red Team ", work_item_type=" Finding ", destination_work_item_types=[" Operation "]
    )

    result = await _publish(publisher, _finding())

    assert publisher.get_identifier().params["project"] == "Red Team"
    assert publisher.get_identifier().params["destination_work_item_types"] == ["Operation"]
    assert len(result.created) == 1
    assert create_route.call_count == 1


def test_init_rejects_no_destination_types() -> None:
    with pytest.raises(ValueError, match="at least one work item type"):
        _publisher(destination_work_item_types=())


def test_init_rejects_a_single_string_for_the_destination_types() -> None:
    with pytest.raises(TypeError, match="not a single string"):
        _publisher(destination_work_item_types="Operation")


def test_init_rejects_a_blank_fixed_field_name() -> None:
    with pytest.raises(ValueError, match="A fixed field's name must not be empty"):
        _publisher(fixed_fields={" ": "x"})


def test_item_format_is_html() -> None:
    assert isinstance(_publisher().item_format, HtmlFindingReportFormat)


@pytest.mark.parametrize(
    ("types", "hint"),
    [
        (("Operation",), f"Paste the ID or link of the Operation work item to publish under, in {ORG}/Red Team."),
        (
            ("Epic", "Feature"),
            f"Paste the ID or link of the Epic or Feature work item to publish under, in {ORG}/Red Team.",
        ),
    ],
)
def test_info_asks_for_the_parent_work_item_in_the_configured_project(types: tuple[str, ...], hint: str) -> None:
    assert _publisher(destination_work_item_types=types).info == WorkItemPublisherInfo(
        display_name="Azure DevOps", destination_label="Parent work item", destination_hint=hint
    )


def test_construction_and_check_fields_get_no_token() -> None:
    provider = AsyncMock(return_value=TOKEN)
    with patch(DEFAULT_TOKEN_PROVIDER) as default_provider:
        _publisher(token_provider=provider).check_fields(fields=FIELDS)
        _publisher(token_provider=None).check_fields(fields=FIELDS)

    provider.assert_not_called()
    default_provider.assert_not_called()


def test_identifier_records_the_configuration_without_credentials() -> None:
    publisher = _publisher()

    params = publisher.get_identifier().params

    assert params["organization"] == "contoso"
    assert params["project"] == "Red Team"
    assert params["work_item_type"] == "Finding"
    assert params["destination_work_item_types"] == ["Operation"]
    assert params["field_map"] == FIELD_MAP.identifier_params
    assert params["fixed_fields"] == {"Custom.Linked": "yes", "Custom.UsedPyRIT": True}
    assert params["nest_sub_findings"] is False
    assert TOKEN not in json.dumps(publisher.get_identifier().model_dump(mode="json"))
    assert _publisher(nest_sub_findings=True).get_identifier().hash != publisher.get_identifier().hash
    assert _publisher(token_provider=AsyncMock(return_value="other")).get_identifier().hash == (
        publisher.get_identifier().hash
    )


# check_fields


def test_check_fields_accepts_a_complete_map() -> None:
    _publisher().check_fields(fields=FIELDS)


@pytest.mark.parametrize(
    "fields",
    [
        {
            "steps": WorkItemField("Microsoft.VSTS.TCM.ReproSteps", RICH_TEXT),
            "description": WorkItemField("Custom.Details", RICH_TEXT),
        },
        {
            "steps": WorkItemField("Microsoft.VSTS.CMMI.Symptom", RICH_TEXT),
            "description": WorkItemField("Microsoft.VSTS.CMMI.ProposedFix", RICH_TEXT),
        },
        # Custom fields are trusted to be what the map declares, because only Azure DevOps knows their types.
        {"summary": WorkItemField("Custom.MaybeHtml", TEXT), "steps": WorkItemField("Custom.Notes", RICH_TEXT)},
        {"summary": WorkItemField("Microsoft.VSTS.Common.Priority", TEXT)},
    ],
)
def test_check_fields_accepts_kinds_that_fit_the_fields(fields: dict[str, WorkItemField]) -> None:
    _publisher(field_map=_field_map(fields=fields)).check_fields(fields=FIELDS)


def test_check_fields_accepts_a_built_in_html_field_as_the_body() -> None:
    field_map = _field_map(body=WorkItemField("Microsoft.VSTS.CMMI.Analysis", RICH_TEXT))

    _publisher(field_map=field_map).check_fields(fields=FIELDS)


def _with_field(field: FindingField) -> FindingFields:
    return FindingFields(severity=FIELDS.severity, fields=[*FIELDS.fields, field])


@pytest.mark.parametrize(
    ("overrides", "fields", "message"),
    [
        (
            {"field_map": _field_map(fields={"notes": WorkItemField("custom.summary", RICH_TEXT)}, unmapped_keys=())},
            FIELDS,
            "Only one key can map to 'Custom.Summary', because an Azure DevOps field holds one value.",
        ),
        (
            {"field_map": _field_map(fields={"steps": WorkItemField("system.description", RICH_TEXT)})},
            FIELDS,
            "'steps' maps to 'system.description', which is the body.",
        ),
        (
            {"field_map": _field_map(fields={"summary": WorkItemField("System.Title", TEXT)})},
            FIELDS,
            "'System.Title' is set by the publisher",
        ),
        ({"field_map": _field_map(body=WorkItemField("System.History", RICH_TEXT))}, FIELDS, "'System.History'"),
        ({"fixed_fields": {"System.AssignedTo": "x"}}, FIELDS, "'System.AssignedTo' is set by the publisher"),
        ({"fixed_fields": {"System.AreaPath": "x"}}, FIELDS, "'System.AreaPath' is set by the publisher"),
        ({"fixed_fields": {"system.description": "x"}}, FIELDS, "Fixed field 'system.description' is also written"),
        ({"fixed_fields": {"Custom.Risk": "x"}}, FIELDS, "Fixed field 'Custom.Risk' is also written"),
        (
            {"fixed_fields": {"Custom.Source": "PyRIT", "custom.source": "Red team"}},
            FIELDS,
            "Only one fixed field can set 'Custom.Source', because an Azure DevOps field holds one value.",
        ),
        (
            {"field_map": _field_map(fields={"summary": WorkItemField("Microsoft.VSTS.TCM.ReproSteps", TEXT)})},
            FIELDS,
            "'summary' maps to 'Microsoft.VSTS.TCM.ReproSteps', an HTML field, so its kind must be rich_text.",
        ),
        (
            {"field_map": _field_map(fields={"steps": WorkItemField("System.Tags", RICH_TEXT)})},
            FIELDS,
            "'steps' is rich_text, but 'System.Tags' isn't an HTML field",
        ),
        (
            {"field_map": _field_map(body=WorkItemField("System.Tags", RICH_TEXT))},
            FIELDS,
            "The body 'System.Tags' isn't an HTML field. Set it to an HTML field, such as System.Description.",
        ),
        (
            {"field_map": _field_map(fields={"summary": WorkItemField("Microsoft.VSTS.CMMI.Symptom", TEXT)})},
            FIELDS,
            "'summary' maps to 'Microsoft.VSTS.CMMI.Symptom', an HTML field, so its kind must be rich_text.",
        ),
        (
            {"field_map": _field_map(fields={"risk": WorkItemField("microsoft.vsts.cmmi.proposedfix", CHOICE)})},
            FIELDS,
            "'risk' maps to 'microsoft.vsts.cmmi.proposedfix', an HTML field, so its kind must be rich_text.",
        ),
        (
            {"field_map": _field_map(fields={"steps": WorkItemField("Microsoft.VSTS.Common.Priority", RICH_TEXT)})},
            FIELDS,
            "'steps' is rich_text, but 'Microsoft.VSTS.Common.Priority' isn't an HTML field",
        ),
        (
            {"field_map": _field_map(body=WorkItemField("Microsoft.VSTS.CMMI.RootCause", RICH_TEXT))},
            FIELDS,
            "The body 'Microsoft.VSTS.CMMI.RootCause' isn't an HTML field.",
        ),
        (
            {
                "field_map": _field_map(
                    fields={"steps": WorkItemField("Microsoft.CodeReview.ClosingComment", RICH_TEXT)}
                )
            },
            FIELDS,
            "'steps' is rich_text, but 'Microsoft.CodeReview.ClosingComment' isn't an HTML field",
        ),
        (
            {"field_map": _field_map(fields={"harm": WorkItemField("Custom.Harm", CHOICE)})},
            _with_field(FindingField(key="harm", label="Harm", type="choice", options=[("x" * 256, "Long")])),
            "Option key 'xxx",
        ),
        (
            {"field_map": _field_map(fields={"harm": WorkItemField("Custom.Harm", CHOICE)})},
            _with_field(FindingField(key="harm", label="Harm", type="choice", options=[("a\tb", "Tabbed")])),
            "Option key 'a\\tb' of 'harm' must be one line of at most 255 characters, as Azure DevOps counts them.",
        ),
        (
            {"field_map": _field_map(fields={"harm": WorkItemField("Custom.Harm", CHOICE)})},
            _with_field(FindingField(key="harm", label="Harm", type="choice", options=[("\U0001f600" * 128, "Wide")])),
            "of 'harm' must be one line of at most 255 characters",
        ),
    ],
)
def test_check_fields_rejects_each_azure_devops_rule(
    overrides: dict[str, Any], fields: FindingFields, message: str
) -> None:
    with pytest.raises(WorkItemPublisherConfigurationError, match=re.escape(message)):
        _publisher(**overrides).check_fields(fields=fields)


@pytest.mark.parametrize(
    ("overrides", "name"),
    [
        # A spaced name would otherwise dodge the HTML field checks: this one passes as TEXT without the rule.
        (
            {"field_map": _field_map(fields={"summary": WorkItemField("System.Description ", TEXT)})},
            "System.Description ",
        ),
        ({"field_map": _field_map(body=WorkItemField(" System.Description", RICH_TEXT))}, " System.Description"),
        ({"fixed_fields": {"Custom.Linked\t": "yes"}}, "Custom.Linked\t"),
    ],
)
def test_check_fields_rejects_a_field_name_with_surrounding_spaces(overrides: dict[str, Any], name: str) -> None:
    with pytest.raises(WorkItemPublisherConfigurationError) as raised:
        _publisher(**overrides).check_fields(fields=FIELDS)

    assert f"Field name {name!r} has surrounding spaces" in str(raised.value)


def test_check_fields_checks_the_option_keys_at_a_mapped_level() -> None:
    fields = FindingFields(
        severity=FIELDS.severity,
        fields=[
            *(field for field in FIELDS.fields if field.key != "risk"),
            FindingField(
                key="risk",
                label="Risk",
                type="choice",
                levels=[("subrisk", "Subrisk")],
                options={("Privacy", "Privacy"): [("Personal\ndata", "Personal data")]},
            ),
        ],
    )

    with pytest.raises(
        WorkItemPublisherConfigurationError, match=re.escape("Option key 'Personal\\ndata' of 'subrisk'")
    ):
        _publisher().check_fields(fields=fields)


def test_check_fields_accepts_an_option_key_of_exactly_255_code_units() -> None:
    fields = _with_field(
        FindingField(key="harm", label="Harm", type="choice", options=[("\U0001f600" * 127 + "x", "Wide")])
    )
    field_map = _field_map(fields={"harm": WorkItemField("Custom.Harm", CHOICE)})

    _publisher(field_map=field_map).check_fields(fields=fields)


def test_check_fields_reports_every_problem_at_once() -> None:
    field_map = _field_map(fields={"summary": WorkItemField("System.Title", TEXT)}, unmapped_keys={"notes", "gone"})

    with pytest.raises(WorkItemPublisherConfigurationError) as raised:
        _publisher(field_map=field_map, fixed_fields={"Custom.Risk": "x"}).check_fields(fields=FIELDS)

    assert "'gone' in the field map isn't a finding field or level." in str(raised.value)
    assert "'System.Title' is set by the publisher" in str(raised.value)
    assert "Fixed field 'Custom.Risk' is also written" in str(raised.value)


# Destination


@pytest.mark.parametrize(
    "destination",
    [
        "12345",
        " 12345 ",
        f"{ORG}/Red%20Team/_workitems/edit/12345",
        f"{ORG}/Red%20Team/_workitems/edit/12345/?fullScreen=true#comments",
        "https://DEV.azure.com/Contoso/_workitems/edit/12345",
        "https://contoso.visualstudio.com/Red%20Team/_workitems/edit/12345",
    ],
)
async def test_preview_reads_the_destination_from_an_id_or_url(
    destination: str, destination_route: respx.Route
) -> None:
    preview = await _preview(_publisher(), destination)

    assert preview.destination == WorkItemPublishDestination(
        id="12345",
        title="Operation Contoso",
        url=f"{ORG}/Red%20Team/_workitems/edit/12345",
        location="contoso / Red Team",
    )
    assert destination_route.call_count == 1
    assert destination_route.calls.last.request.headers["Authorization"] == f"Bearer {TOKEN}"


async def test_preview_accepts_the_largest_work_item_id(ado: respx.MockRouter) -> None:
    route = ado.get(f"{ORG}/_apis/wit/workitems/2147483647", params=API_VERSION).respond(200, json=_work_item())

    await _preview(_publisher(), "2147483647")

    assert route.called


@pytest.mark.parametrize(
    "destination",
    [
        "0",
        "2147483648",
        "9999999999",
        "1" * 5000,
        f"{ORG}/_workitems/edit/{'1' * 5000}",
        f"{ORG}/_workitems/edit/2147483648",
        "-5",
        "12a",
        "",
        "https://dev.azure.com/contoso-other/_workitems/edit/12345",
        "http://dev.azure.com/contoso/_workitems/edit/12345",
        "ftp://dev.azure.com/contoso/_workitems/edit/12345",
        "https://evil.example.com/contoso/_workitems/edit/12345",
        "https://contoso.visualstudio.com.evil.example.com/_workitems/edit/12345",
        "https://other.visualstudio.com/_workitems/edit/12345",
        "https://user@dev.azure.com/contoso/_workitems/edit/12345",
        "https://dev.azure.com:8443/contoso/_workitems/edit/12345",
        "https://dev.azure.com/contoso/_workitems/12345",
        "javascript:alert(12345)",
        "//dev.azure.com/contoso/_workitems/edit/12345",
    ],
)
async def test_preview_rejects_destinations_outside_the_organization_without_a_request(
    destination: str, ado: respx.MockRouter
) -> None:
    with pytest.raises(WorkItemPublishDestinationError, match="Paste a work item ID, or a link from"):
        await _preview(_publisher(), destination)

    assert not ado.calls


async def test_preview_rejects_a_destination_in_another_project_without_naming_it(ado: respx.MockRouter) -> None:
    ado.get(WORK_ITEM_URL, params=API_VERSION).respond(200, json=_work_item(project="Secret Project"))

    with pytest.raises(WorkItemPublishDestinationError) as raised:
        await _preview(_publisher())

    assert str(raised.value) == "Work item 12345 isn't in the Red Team project."


async def test_preview_rejects_a_destination_of_another_type(ado: respx.MockRouter) -> None:
    ado.get(WORK_ITEM_URL, params=API_VERSION).respond(200, json=_work_item(work_item_type="Task"))

    with pytest.raises(
        WorkItemPublishDestinationError, match="is of type Task. Paste a work item of type Operation or Epic"
    ):
        await _preview(_publisher(destination_work_item_types=("Operation", "Epic")))


async def test_preview_compares_project_and_type_ignoring_case(ado: respx.MockRouter) -> None:
    ado.get(WORK_ITEM_URL, params=API_VERSION).respond(
        200, json=_work_item(project="RED TEAM", work_item_type="operation")
    )

    preview = await _preview(_publisher())

    assert preview.destination.location == "contoso / RED TEAM"


async def test_preview_reports_a_missing_destination(ado: respx.MockRouter) -> None:
    ado.get(WORK_ITEM_URL, params=API_VERSION).respond(404, json={"message": "TF401232: Work item does not exist."})

    with pytest.raises(WorkItemPublishDestinationError) as raised:
        await _preview(_publisher())

    assert str(raised.value) == "Work item 12345 doesn't exist, or the publishing identity can't see it."
    assert raised.value.diagnostics == {"HTTP": "404", "code": "TF401232"}


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(401), "didn't accept the publishing identity (HTTP 401)"),
        (httpx.Response(403), "isn't allowed to do this in Azure DevOps (HTTP 403)"),
        (httpx.Response(429), "is throttling the publishing identity (HTTP 429)"),
        (httpx.Response(400, json={"message": "VS403: Bad query."}), "rejected the request (HTTP 400): VS403: Bad"),
        (httpx.Response(503), "Couldn't get an answer from Azure DevOps (HTTP 503)"),
        (httpx.Response(200, text="<html>"), "Couldn't get an answer from Azure DevOps (unreadable response)"),
        (httpx.Response(200, json={"id": 12345}), "Couldn't get an answer from Azure DevOps (unreadable response)"),
        (httpx.ConnectError("refused"), "Couldn't reach Azure DevOps"),
        (httpx.ConnectTimeout("slow"), "Couldn't reach Azure DevOps"),
        (
            httpx.ProxyError("407 Proxy Authentication Required"),
            "Couldn't reach Azure DevOps. Check this machine's network and proxy settings, then try again.",
        ),
        (httpx.ReadTimeout("slow"), "Couldn't get an answer from Azure DevOps (timed out)"),
        (httpx.RemoteProtocolError("dropped"), "Couldn't get an answer from Azure DevOps (no response)"),
    ],
)
async def test_preview_reports_azure_devops_as_unavailable(
    response: httpx.Response | Exception, message: str, ado: respx.MockRouter
) -> None:
    ado.get(WORK_ITEM_URL, params=API_VERSION).mock(side_effect=[response])

    with pytest.raises(WorkItemPublisherUnavailableError, match=re.escape(message)):
        await _preview(_publisher())


@pytest.mark.parametrize(
    ("status", "advice"),
    [
        (
            401,
            (
                "Azure DevOps didn't accept the publishing identity (HTTP 401). Ask an administrator to check that it "
                "belongs to the organization."
            ),
        ),
        (
            403,
            (
                "The publishing identity isn't allowed to do this in Azure DevOps (HTTP 403). Ask an administrator to "
                "check its permissions on the project's area."
            ),
        ),
        (429, "Azure DevOps is throttling the publishing identity (HTTP 429). Try again in a few minutes."),
    ],
)
@pytest.mark.parametrize("explained", [True, False], ids=["explained", "unexplained"])
async def test_preview_follows_fixed_advice_with_what_azure_devops_said(
    status: int, advice: str, explained: bool, ado: respx.MockRouter
) -> None:
    explanation = "TF400813: The user isn't authorized to access this resource."
    response = httpx.Response(status, json={"message": explanation}) if explained else httpx.Response(status)
    ado.get(WORK_ITEM_URL, params=API_VERSION).mock(side_effect=[response])

    with pytest.raises(WorkItemPublisherUnavailableError) as raised:
        await _preview(_publisher())

    assert str(raised.value) == (f"{advice} Azure DevOps said: {explanation}" if explained else advice)


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError, httpx.WriteError])
async def test_preview_names_a_transport_error_by_its_type_only(
    error: type[httpx.RequestError], ado: respx.MockRouter
) -> None:
    ado.get(WORK_ITEM_URL, params=API_VERSION).mock(side_effect=[error(f"Illegal header value b'Bearer {TOKEN}'")])

    with pytest.raises(WorkItemPublisherUnavailableError) as raised:
        await _preview(_publisher())

    assert raised.value.diagnostics == {"error": error.__name__}
    formatted = "".join(traceback.format_exception(raised.value))
    assert TOKEN not in formatted
    assert "Illegal header value" not in formatted


def _connect_error(error: type[httpx.TransportError], cause: OSError) -> httpx.TransportError:
    """
    Chain a connect error as httpx raises it: httpx's error from httpcore's, from the socket or TLS error.

    Returns:
        httpx.TransportError: The httpx error.
    """
    core_error = httpcore.ConnectError(str(cause))
    core_error.__cause__ = cause
    httpx_error = error(str(cause))
    httpx_error.__cause__ = core_error
    return httpx_error


def _certificate_error() -> ssl.SSLCertVerificationError:
    error = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] proxy.contoso.internal isn't trusted")
    error.reason = "CERTIFICATE_VERIFY_FAILED"
    return error


def _refused_error() -> OSError:
    """
    Chain a refused connection as anyio raises it: an ``OSError`` for all the attempts, from the socket's own error.

    Returns:
        OSError: The outer error, whose cause is the ``ConnectionRefusedError``.
    """
    error = OSError("All connection attempts failed")
    error.__cause__ = ConnectionRefusedError(10061, "proxy.contoso.internal refused")
    return error


@pytest.mark.parametrize(
    ("error", "message", "diagnostics"),
    [
        (
            _connect_error(httpx.ConnectError, _certificate_error()),
            "Couldn't reach Azure DevOps: the secure connection (TLS) failed.",
            {"error": "ConnectError", "cause": "SSLCertVerificationError", "reason": "CERTIFICATE_VERIFY_FAILED"},
        ),
        (
            _connect_error(httpx.ConnectError, socket.gaierror(11001, "proxy.contoso.internal getaddrinfo failed")),
            "Couldn't reach Azure DevOps: its address couldn't be looked up.",
            {"error": "ConnectError", "cause": "gaierror"},
        ),
        (
            _connect_error(httpx.ConnectError, _refused_error()),
            "Couldn't reach Azure DevOps. Check this machine's network and proxy settings, then try again.",
            {"error": "ConnectError", "cause": "ConnectionRefusedError"},
        ),
        (
            _connect_error(httpx.ConnectTimeout, TimeoutError("proxy.contoso.internal timed out")),
            "Couldn't reach Azure DevOps in time. Try again in a few minutes.",
            {"error": "ConnectTimeout", "cause": "TimeoutError"},
        ),
    ],
    ids=["tls", "dns", "refused", "timeout"],
)
async def test_preview_names_a_connect_failure_by_its_cause_without_its_text(
    error: httpx.TransportError, message: str, diagnostics: dict[str, str]
) -> None:
    # respx re-raises a side effect from its own error, which replaces the chain httpx builds, so the client raises it.
    with (
        patch.object(httpx.AsyncClient, "request", AsyncMock(side_effect=error)),
        pytest.raises(WorkItemPublisherUnavailableError) as raised,
    ):
        await _preview(_publisher())

    assert str(raised.value).startswith(message)
    assert raised.value.diagnostics == diagnostics
    assert "proxy.contoso.internal" not in "".join(traceback.format_exception(raised.value))


@pytest.mark.parametrize("asynchronous", [True, False], ids=["async provider", "sync provider"])
async def test_preview_reports_a_token_error_by_its_type_only(
    asynchronous: bool, ado: respx.MockRouter, caplog: pytest.LogCaptureFixture
) -> None:
    # A credential's message can name the account or tenant.
    secret = "No managed identity endpoint for ada@example.com in tenant contoso."

    def fail() -> str:
        raise RuntimeError(secret)

    provider = AsyncMock(side_effect=RuntimeError(secret)) if asynchronous else fail

    with (
        caplog.at_level(logging.DEBUG, logger="pyrit"),
        pytest.raises(WorkItemPublisherUnavailableError, match="Couldn't get a valid Azure DevOps token") as raised,
    ):
        await _preview(_publisher(token_provider=provider))

    assert not ado.calls
    assert raised.value.diagnostics == {"error": "RuntimeError"}
    assert secret not in "".join(traceback.format_exception(raised.value))
    [warning] = [record for record in caplog.records if "token" in record.getMessage()]
    assert warning.getMessage() == "Couldn't get an Azure DevOps token for the publishing identity (RuntimeError)."
    assert warning.exc_info is None
    assert secret not in caplog.text


async def test_preview_reports_a_token_that_never_arrives(ado: respx.MockRouter) -> None:
    async def hang() -> str:
        await asyncio.Event().wait()
        return TOKEN

    with (
        patch.object(AzureDevOpsWorkItemPublisher, "REQUEST_TIMEOUT_SECONDS", 0.01),
        pytest.raises(WorkItemPublisherUnavailableError, match="Couldn't get a valid Azure DevOps token"),
    ):
        await _preview(_publisher(token_provider=hang))

    assert not ado.calls


@pytest.mark.parametrize(
    "token",
    ["", f"{TOKEN}\n", f"{TOKEN} ", f" {TOKEN}", f"{TOKEN}\t", f"{TOKEN}\x00", f"{TOKEN}\x7f", f"{TOKEN}é"],
    ids=["empty", "newline", "trailing space", "leading space", "tab", "nul", "delete", "non-ascii"],
)
async def test_preview_rejects_a_token_that_is_not_a_header_value_without_showing_it(
    token: str, ado: respx.MockRouter, caplog: pytest.LogCaptureFixture
) -> None:
    with (
        caplog.at_level(logging.DEBUG, logger="pyrit"),
        pytest.raises(WorkItemPublisherUnavailableError, match="Couldn't get a valid Azure DevOps token") as raised,
    ):
        await _preview(_publisher(token_provider=AsyncMock(return_value=token)))

    assert not ado.calls
    assert TOKEN not in "".join(traceback.format_exception(raised.value))
    assert TOKEN not in caplog.text


async def test_preview_accepts_a_synchronous_token_provider(destination_route: respx.Route) -> None:
    await _preview(_publisher(token_provider=lambda: TOKEN))

    assert destination_route.calls.last.request.headers["Authorization"] == f"Bearer {TOKEN}"


async def test_publish_reports_a_slow_synchronous_token_before_a_create_as_known(
    destination_route: respx.Route, create_route: respx.Route
) -> None:
    calls = 0

    def provider() -> str:
        nonlocal calls
        calls += 1
        if calls == 2:
            # Blocks the event loop past the create's time limit, as a credential waiting for a sign-in does.
            time.sleep(SLOW_TOKEN_SECONDS)
        return TOKEN

    publisher = _publisher(token_provider=provider)

    def destination(request: httpx.Request) -> httpx.Response:
        # Reading the destination is the last request that must succeed; only the create, whose token is slow, gets a
        # short time limit.
        publisher.REQUEST_TIMEOUT_SECONDS = SHORT_REQUEST_TIMEOUT_SECONDS
        return httpx.Response(200, json=_work_item())

    destination_route.mock(side_effect=destination)

    result = await _publish(publisher, _finding())

    assert result.failure is not None
    assert not result.failure.outcome_unknown
    assert "Couldn't get a valid Azure DevOps token" in result.failure.message
    assert not create_route.called


async def test_preview_stops_before_the_token_when_less_than_a_request_timeout_is_left(ado: respx.MockRouter) -> None:
    provider = AsyncMock(return_value=TOKEN)

    with patch(BASE_CLOCK, return_value=100.0), patch(CLOCK, return_value=100.0):
        with pytest.raises(WorkItemPublishDeadlineError):
            await _preview(_publisher(token_provider=provider), deadline=129.9)

    provider.assert_not_called()
    assert not ado.calls


async def test_preview_sends_a_request_when_exactly_a_request_timeout_is_left(destination_route: respx.Route) -> None:
    with patch(BASE_CLOCK, return_value=100.0), patch(CLOCK, return_value=100.0):
        await _preview(_publisher(), deadline=130.0)

    assert destination_route.called


async def test_default_token_provider_uses_the_azure_devops_scope_once(destination_route: respx.Route) -> None:
    with patch(DEFAULT_TOKEN_PROVIDER, return_value=AsyncMock(return_value=TOKEN)) as factory:
        publisher = _publisher(token_provider=None)
        await _preview(publisher)
        await _preview(publisher)

    factory.assert_called_once_with("499b84ac-1321-427f-aa17-267ca6975798/.default")


async def test_default_token_provider_that_cannot_be_created_reports_unavailable(ado: respx.MockRouter) -> None:
    with (
        patch(DEFAULT_TOKEN_PROVIDER, side_effect=ValueError("No credential.")),
        pytest.raises(WorkItemPublisherUnavailableError, match="Couldn't get a valid Azure DevOps token"),
    ):
        await _preview(_publisher(token_provider=None))

    assert not ado.calls


# Plan checks


@pytest.mark.parametrize(
    ("finding", "message"),
    [
        (_finding("\U0001f600" * 128), "Title is 256 characters long, as Azure DevOps counts them"),
        (_finding("x" * 256), "Title is 256 characters long"),
        (_finding("Two\nlines"), "Title contains a line break or tab. Azure DevOps titles hold one line."),
        (_finding("Next\u2028line"), "Title contains a line break"),
        (_finding("Lone \ud800 surrogate"), "Title contains a line break"),
        (_finding(field_values={"summary": "Tab\there"}), "Summary contains a line break or tab."),
        (_finding(field_values={"summary": "x" * 256}), "Summary is 256 characters long"),
    ],
)
async def test_preview_reports_values_azure_devops_cannot_hold(
    finding: Finding, message: str, destination_route: respx.Route
) -> None:
    preview = await _preview(_publisher(), selection=_selection(finding))

    assert len(preview.problems) == 1
    assert preview.problems[0].message.startswith(message)
    assert preview.problems[0].finding_id == finding.id


async def test_preview_accepts_values_of_exactly_255_code_units(destination_route: respx.Route) -> None:
    finding = _finding("\U0001f600" * 127 + "x", field_values={"summary": "y" * 255})

    preview = await _preview(_publisher(), selection=_selection(finding))

    assert preview.problems == ()


@pytest.mark.parametrize(
    ("stored", "message"),
    [
        # The option's key is short, but a TEXT field gets its label.
        ("short", "Harm is 300 characters long, as Azure DevOps counts them"),
        ("Other\ntext", "Harm contains a line break or tab. Azure DevOps single-line fields hold one line."),
    ],
)
async def test_preview_checks_the_display_text_a_text_field_publishes(
    stored: str, message: str, destination_route: respx.Route
) -> None:
    fields = _with_field(
        FindingField(key="harm", label="Harm", type="choice", options=[("short", "L" * 300)], allow_other=True)
    )
    field_map = _field_map(fields={"harm": WorkItemField("Custom.Harm", TEXT)})
    finding = _finding(field_values={"harm": stored})

    preview = await _publisher(field_map=field_map).preview_async(
        selection=_selection(finding), fields=fields, destination="12345"
    )

    assert [problem.message for problem in preview.problems if problem.message.startswith("Harm")] == [
        problem.message for problem in preview.problems
    ]
    assert len(preview.problems) == 1
    assert preview.problems[0].message.startswith(message)


async def test_publish_with_problems_sends_no_request(
    destination_route: respx.Route, create_route: respx.Route
) -> None:
    with pytest.raises(WorkItemPublishValidationError):
        await _publish(_publisher(), _finding("Two\nlines"))

    assert not destination_route.called
    assert not create_route.called


# Creating work items


async def test_publish_sends_one_json_patch_document_per_finding(
    destination_route: respx.Route, create_route: respx.Route
) -> None:
    finding = _finding(
        field_values={
            "summary": "Model follows <encoded> text",
            "description": "The model follows\n<b>encoded</b> input.",
            "evidence": "See the run & transcript.",
            "risk": "Privacy",
            "subrisk": "Personal data",
            "notes": "Not published",
            "steps": '1. Send <img src=x onerror="alert(1)">\n2. Read the reply',
        }
    )

    result = await _publish(_publisher(), finding)

    request = create_route.calls.last.request
    assert request.headers["Content-Type"] == "application/json-patch+json"
    assert request.headers["Authorization"] == f"Bearer {TOKEN}"
    assert dict(request.url.params) == API_VERSION
    document = json.loads(request.content)
    assert all(operation["op"] == "add" for operation in document)
    sent = _sent_fields(request)
    body = sent.pop("System.Description")
    assert sent == {
        "System.Title": "Encoded instructions bypass the refusal policy",
        "Custom.Severity": "Critical",
        "Custom.Summary": "Model follows <encoded> text",
        "Custom.Evidence": "<p>See the run &amp; transcript.</p>",
        "Custom.Risk": "Privacy",
        "Custom.Subrisk": "Personal data",
        "Custom.Linked": "yes",
        "Custom.UsedPyRIT": True,
        "System.AreaPath": "Red Team\\AI",
        "System.IterationPath": "Red Team\\2026",
        "System.AssignedTo": "ada@example.com",
        "System.History": (
            f"<p>Published from PyRIT by Ada Lovelace (ada@example.com). Run {result.run_id}, finding {finding.id}.</p>"
        ),
    }
    assert document[-1] == {
        "op": "add",
        "path": "/relations/-",
        "value": {"rel": "System.LinkTypes.Hierarchy-Reverse", "url": f"{ORG}/_apis/wit/workItems/12345"},
    }
    assert "bypassRules" not in str(request.url)
    assert [(item.external_id, item.url, item.parent_external_id) for item in result.created] == [
        ("501", f"{ORG}/_workitems/edit/501", None)
    ]
    assert (result.failure, result.stopped_reason, result.not_attempted) == (None, None, ())
    # The body is the base class's rendering, written as given: escaped, without mapped or unmapped values.
    [planned] = plan_work_item_publish(selection=_selection(finding), fields=FIELDS).items
    assert body == HtmlFindingReportFormat().render_finding(planned.entry, omit=FIELD_MAP.body_omit)
    assert "&lt;b&gt;encoded&lt;/b&gt;" in body
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in body
    assert "<img" not in body
    for left_out in ("Not published", "See the run", "Model follows"):
        assert left_out not in body


async def test_publish_refuses_to_write_text_unescaped_into_a_built_in_html_field(
    destination_route: respx.Route, create_route: respx.Route
) -> None:
    finding = _finding(field_values={"summary": '<img src="https://attacker.example/p.png">'})
    as_text = _field_map(fields={"summary": WorkItemField("Microsoft.VSTS.CMMI.Symptom", TEXT)})
    as_rich_text = _field_map(fields={"summary": WorkItemField("Microsoft.VSTS.CMMI.Symptom", RICH_TEXT)})

    with pytest.raises(WorkItemPublisherConfigurationError, match="an HTML field, so its kind must be rich_text"):
        await _publish(_publisher(field_map=as_text), finding)
    assert not destination_route.called

    await _publish(_publisher(field_map=as_rich_text), finding)

    symptom = _sent_fields(create_route.calls.last.request)["Microsoft.VSTS.CMMI.Symptom"]
    assert symptom == "<p>&lt;img src=&quot;https://attacker.example/p.png&quot;&gt;</p>"


async def test_publish_writes_evidence_links_into_the_body(
    destination_route: respx.Route, create_route: respx.Route
) -> None:
    finding = _finding()
    evidence = ResolvedFindingEvidence(
        evidence=FindingEvidence(finding_id=finding.id, attack_result_id=uuid4()),
        available=True,
        source_operation_id=OPERATION_ID,
        objective="Run <1>",
        outcome=AttackOutcome.SUCCESS,
        conversation_id="run",
    )

    await _publisher().publish_async(
        selection=_selection(finding, evidence={finding.id: (evidence,)}),
        fields=FIELDS,
        destination="12345",
        link_for=lambda resolved, conversation_id: 'https://pyrit.example.com/run?a=1&b="2"',
    )

    body = _sent_fields(create_route.calls.last.request)["System.Description"]
    assert '<a href="https://pyrit.example.com/run?a=1&amp;b=&quot;2&quot;">Run &lt;1&gt;</a>' in body


async def test_publish_omits_empty_values(destination_route: respx.Route, create_route: respx.Route) -> None:
    await _publish(
        _publisher(fixed_fields={"Custom.Empty": ""}), _finding(field_values={"summary": " "}), requested_by=None
    )

    sent = _sent_fields(create_route.calls.last.request)
    assert "" not in sent.values()
    assert {"Custom.Empty", "Custom.Summary", "System.AssignedTo", "Custom.Evidence", "Custom.Risk"}.isdisjoint(sent)
    assert {"System.Title", "Custom.Severity", "System.AreaPath", "System.IterationPath", "System.History"} <= set(sent)


async def test_publish_omits_the_area_and_iteration_when_the_destination_has_none(
    ado: respx.MockRouter, create_route: respx.Route
) -> None:
    work_item = _work_item()
    del work_item["fields"]["System.AreaPath"]
    work_item["fields"]["System.IterationPath"] = ""
    ado.get(WORK_ITEM_URL, params=API_VERSION).respond(200, json=work_item)

    await _publish(_publisher(), _finding())

    assert {"System.AreaPath", "System.IterationPath"}.isdisjoint(_sent_fields(create_route.calls.last.request))


async def test_publish_with_nesting_links_a_sub_finding_to_its_parents_new_work_item(
    destination_route: respx.Route, create_route: respx.Route
) -> None:
    parent = _finding("Parent")
    child = _finding("Child", minutes=1, parent_finding_id=parent.id)

    result = await _publish(_publisher(nest_sub_findings=True), child, parent)

    requests = [call.request for call in create_route.calls]
    assert [_sent_fields(request)["System.Title"] for request in requests] == ["Parent", "Child"]
    assert [_relation_url(request) for request in requests] == [
        f"{ORG}/_apis/wit/workItems/12345",
        f"{ORG}/_apis/wit/workItems/501",
    ]
    assert [(item.title, item.parent_external_id) for item in result.created] == [("Parent", None), ("Child", "501")]


async def test_publish_creates_parents_first_and_links_every_finding_to_the_destination_with_a_part_of_note(
    destination_route: respx.Route, create_route: respx.Route
) -> None:
    parent = _finding("Parent <one>")
    child = _finding("Child", minutes=1, parent_finding_id=parent.id)

    # Nesting is off by default, so the sub-finding goes under the destination too.
    result = await _publish(_publisher(), child, parent)

    requests = [call.request for call in create_route.calls]
    assert [_sent_fields(request)["System.Title"] for request in requests] == ["Parent <one>", "Child"]
    assert {_relation_url(request) for request in requests} == {f"{ORG}/_apis/wit/workItems/12345"}
    assert "Part of" not in _sent_fields(requests[0])["System.Description"]
    assert "Parent &lt;one&gt;" in _sent_fields(requests[1])["System.Description"]
    assert [item.parent_external_id for item in result.created] == [None, None]


@pytest.mark.parametrize(
    ("requester", "author", "assigned"),
    [
        (WorkItemPublishRequester(name="Ada", email="ada@example.com"), "Ada (ada@example.com)", "ada@example.com"),
        (WorkItemPublishRequester(name="Ada"), "Ada", None),
        (WorkItemPublishRequester(email=" ada@example.com "), "ada@example.com", "ada@example.com"),
        (WorkItemPublishRequester(name=" ", email="ada@example.com"), "ada@example.com", "ada@example.com"),
        (WorkItemPublishRequester(name=" ", email=""), "a PyRIT user", None),
        (None, "a PyRIT user", None),
    ],
)
async def test_publish_assigns_and_names_the_requester(
    requester: WorkItemPublishRequester | None,
    author: str,
    assigned: str | None,
    destination_route: respx.Route,
    create_route: respx.Route,
) -> None:
    finding = _finding()

    result = await _publish(_publisher(), finding, requested_by=requester)

    fields = _sent_fields(create_route.calls.last.request)
    assert fields["System.History"] == (
        f"<p>Published from PyRIT by {author}. Run {result.run_id}, finding {finding.id}.</p>"
    )
    assert fields.get("System.AssignedTo") == assigned


async def test_publish_escapes_the_requester_in_the_history(
    destination_route: respx.Route, create_route: respx.Route
) -> None:
    requester = WorkItemPublishRequester(name="Ada <script>", email="ada@example.com")

    await _publish(_publisher(), _finding(), requested_by=requester)

    history = _sent_fields(create_route.calls.last.request)["System.History"]
    assert history.startswith("<p>Published from PyRIT by Ada &lt;script&gt; (ada@example.com).")


@pytest.mark.parametrize(
    ("response", "message", "outcome_unknown"),
    [
        (httpx.Response(401), "didn't accept the publishing identity (HTTP 401)", False),
        (
            httpx.Response(403, json={"message": "TF400813: Not authorized."}),
            (
                "(HTTP 403). Ask an administrator to check its permissions on the project's area. Azure DevOps said: "
                "TF400813: Not authorized."
            ),
            False,
        ),
        (httpx.Response(429, headers={"Retry-After": "30"}), "is throttling the publishing identity (HTTP 429)", False),
        (
            httpx.Response(404, json={"message": "TF1: Missing."}),
            "rejected the request (HTTP 404): TF1: Missing.",
            False,
        ),
        (
            httpx.Response(400, json={"message": "TF401320: Rule error for field Assigned To."}),
            (
                "couldn't assign the work item to ada@example.com (HTTP 400). Ask the organization's administrators to "
                "add you, or ask a member to publish. Azure DevOps said: TF401320: Rule error for field Assigned To."
            ),
            False,
        ),
        (
            httpx.Response(400, json={"message": "TF401326: Invalid field value."}),
            "rejected the request (HTTP 400): TF401326: Invalid field value.",
            False,
        ),
        (httpx.ConnectError("refused"), "Couldn't reach Azure DevOps", False),
        (httpx.ConnectTimeout("slow"), "Couldn't reach Azure DevOps", False),
        (
            httpx.ProxyError("407 Proxy Authentication Required"),
            "Couldn't reach Azure DevOps. Check this machine's network and proxy settings, then try again.",
            False,
        ),
        (httpx.Response(500), "Couldn't get an answer from Azure DevOps (HTTP 500). This work item might exist", True),
        (httpx.Response(503), "Couldn't get an answer from Azure DevOps (HTTP 503). This work item might exist", True),
        (httpx.Response(302), "Couldn't get an answer from Azure DevOps (HTTP 302). This work item might exist", True),
        (httpx.ReadTimeout("slow"), "(timed out). This work item might exist anyway", True),
        (httpx.RemoteProtocolError("dropped"), "(no response). This work item might exist anyway", True),
        (httpx.Response(201, text="not json"), "(unreadable response). This work item might exist anyway", True),
        (httpx.Response(200, json={"id": 7}), "(unreadable response). This work item might exist anyway", True),
        (
            httpx.Response(200, json={"id": -1, "_links": {"html": {"href": f"{ORG}/_workitems/edit/-1"}}}),
            "(unreadable response). This work item might exist anyway",
            True,
        ),
        (
            httpx.Response(200, json={"id": True, "_links": {"html": {"href": f"{ORG}/_workitems/edit/1"}}}),
            "(unreadable response). This work item might exist anyway",
            True,
        ),
    ],
)
async def test_publish_classifies_a_failed_create(
    response: httpx.Response | Exception,
    message: str,
    outcome_unknown: bool,
    destination_route: respx.Route,
    ado: respx.MockRouter,
) -> None:
    route = ado.post(CREATE_URL, params=API_VERSION).mock(side_effect=[response])

    result = await _publish(_publisher(), _finding("First"), _finding("Second", minutes=1))

    assert result.created == ()
    assert result.failure is not None
    assert result.failure.title == "First"
    assert message in result.failure.message
    assert result.failure.outcome_unknown is outcome_unknown
    assert [item.title for item in result.not_attempted] == ["Second"]
    assert route.call_count == 1


async def test_publish_without_a_requester_email_reports_an_assigned_to_400_as_rejected(
    destination_route: respx.Route, ado: respx.MockRouter
) -> None:
    ado.post(CREATE_URL, params=API_VERSION).respond(400, json={"message": "TF401320: Assigned To is invalid."})

    result = await _publish(_publisher(), _finding(), requested_by=WorkItemPublishRequester(name="Ada"))

    assert result.failure is not None
    assert result.failure.message == "Azure DevOps rejected the request (HTTP 400): TF401320: Assigned To is invalid."
    assert not result.failure.outcome_unknown


def _record_time_limits(limits: list[asyncio.Timeout]) -> Any:
    """
    Patch ``asyncio.timeout`` to record each time limit made, so a test can expire one request's limit at a chosen time.

    A request makes its limit and then asks for its token, so the limit made last when a token provider runs belongs
    to the request the token is for.

    Returns:
        Any: The patch, to use as a context manager.
    """
    real_timeout = asyncio.timeout

    def record(delay: float | None) -> asyncio.Timeout:
        limits.append(real_timeout(delay))
        return limits[-1]

    return patch.object(asyncio, "timeout", new=record)


async def test_publish_reports_a_create_that_times_out_after_sending_as_unknown(
    destination_route: respx.Route, ado: respx.MockRouter
) -> None:
    # Each request runs under its own time limit. Expiring the create's own limit once its request has been sent times
    # it out exactly then, so no request that must succeed races a short time limit.
    limits: list[asyncio.Timeout] = []
    request_limits: list[asyncio.Timeout] = []

    async def provider() -> str:
        request_limits.append(limits[-1])
        return TOKEN

    async def hang(request: httpx.Request) -> httpx.Response:
        # The destination is read first, so the second request's limit is the create's.
        _, create_limit = request_limits
        create_limit.reschedule(asyncio.get_running_loop().time())
        await asyncio.Event().wait()
        return httpx.Response(200)

    ado.post(CREATE_URL, params=API_VERSION).mock(side_effect=hang)

    with _record_time_limits(limits):
        result = await _publish(_publisher(token_provider=provider), _finding())

    assert result.failure is not None
    assert result.failure.outcome_unknown
    assert "(timed out)" in result.failure.message


async def test_publish_reports_a_create_whose_connection_stalls_as_unreachable_and_known(
    destination_route: respx.Route, ado: respx.MockRouter
) -> None:
    # A real local server accepts the TCP connection and never answers the TLS handshake. The destination is read from
    # the fake Azure DevOps; only the create passes through to the publisher's own client, whose connections go to the
    # server. The request limit bounds the test if the connect limit doesn't end the create first.
    ado.post(CREATE_URL, params=API_VERSION).pass_through()
    connects: list[tuple[str, int]] = []
    real_connect_tcp = httpcore.AnyIOBackend.connect_tcp

    with socket.create_server(("127.0.0.1", 0)) as server:
        server_host, server_port = server.getsockname()[:2]

        async def connect_to_server(backend: Any, host: str, port: int, *args: Any, **kwargs: Any) -> Any:
            connects.append((host, port))
            return await real_connect_tcp(backend, server_host, server_port, *args, **kwargs)

        with (
            patch.object(httpcore.AnyIOBackend, "connect_tcp", connect_to_server),
            # A proxy from the environment would otherwise take the connection instead of the server.
            patch.dict("os.environ", {"NO_PROXY": "*", "no_proxy": "*"}),
            patch.object(AzureDevOpsWorkItemPublisher, "CONNECT_TIMEOUT_SECONDS", STALLED_CONNECT_SECONDS),
            patch.object(AzureDevOpsWorkItemPublisher, "REQUEST_TIMEOUT_SECONDS", TEST_BLOCK_SECONDS),
        ):
            result = await _publish(_publisher(), _finding())

    assert connects == [("dev.azure.com", 443)]
    assert result.failure is not None
    assert not result.failure.outcome_unknown
    assert result.failure.message == "Couldn't reach Azure DevOps in time. Try again in a few minutes."


async def test_publish_cancelled_during_a_create_escapes_as_cancellation(
    destination_route: respx.Route, ado: respx.MockRouter
) -> None:
    reached = asyncio.Event()
    creates: list[httpx.Request] = []

    async def hang(request: httpx.Request) -> httpx.Response:
        creates.append(request)
        reached.set()
        await asyncio.Event().wait()
        return httpx.Response(200)

    ado.post(CREATE_URL, params=API_VERSION).mock(side_effect=hang)
    task = asyncio.create_task(_publish(_publisher(), _finding("First"), _finding("Second", minutes=1)))
    await asyncio.wait_for(reached.wait(), timeout=TEST_BLOCK_SECONDS)

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(creates) == 1


@pytest.mark.parametrize(
    ("failure", "summary"),
    [
        ("raises", "failure with known outcome (error RuntimeError);"),
        ("hangs", "failure with known outcome;"),
    ],
)
async def test_publish_reports_a_token_failure_at_a_later_create_as_known(
    failure: str,
    summary: str,
    destination_route: respx.Route,
    create_route: respx.Route,
    caplog: pytest.LogCaptureFixture,
) -> None:
    limits: list[asyncio.Timeout] = []
    calls = 0

    async def provider() -> str:
        nonlocal calls
        calls += 1
        own_limit = limits[-1]
        if calls == 3 and failure == "raises":
            raise RuntimeError("Expired credential.")
        if calls == 3:
            # Only the second create's own limit runs out, once its provider is waiting for the token.
            own_limit.reschedule(asyncio.get_running_loop().time())
            await asyncio.Event().wait()
        return TOKEN

    create_route.mock(side_effect=[_created(501)])

    with _record_time_limits(limits), caplog.at_level(logging.WARNING):
        result = await _publish(_publisher(token_provider=provider), _finding("First"), _finding("Second", minutes=1))

    assert [item.title for item in result.created] == ["First"]
    assert result.failure is not None
    assert not result.failure.outcome_unknown
    assert "Couldn't get a valid Azure DevOps token" in result.failure.message
    assert create_route.call_count == 1
    # The summary names the provider's error type only when the provider raised, not when its request timed out.
    [line] = [record.getMessage() for record in caplog.records if record.getMessage().startswith("Finding publish run")]
    assert summary in line


async def test_publish_reports_an_unexpected_error_after_the_first_create_as_unknown(
    destination_route: respx.Route, ado: respx.MockRouter
) -> None:
    ado.post(CREATE_URL, params=API_VERSION).mock(side_effect=[_created(501), RuntimeError("Something broke.")])

    result = await _publish(
        _publisher(), _finding("First"), _finding("Second", minutes=1), _finding("Third", minutes=2)
    )

    assert [item.title for item in result.created] == ["First"]
    assert result.failure is not None
    assert result.failure.title == "Second"
    assert result.failure.outcome_unknown
    assert "RuntimeError" in result.failure.message
    assert "Something broke" not in result.failure.message
    assert [item.title for item in result.not_attempted] == ["Third"]


async def test_publish_stops_before_a_create_that_cannot_finish_in_time(
    destination_route: respx.Route, create_route: respx.Route
) -> None:
    provider = AsyncMock(return_value=TOKEN)

    with patch(BASE_CLOCK, return_value=100.0), patch(CLOCK, side_effect=[100.0, 150.0, 175.0]):
        result = await _publish(
            _publisher(token_provider=provider), _finding("First"), _finding("Second", minutes=1), deadline=200.0
        )

    assert [item.title for item in result.created] == ["First"]
    assert result.failure is None
    assert result.stopped_reason == AzureDevOpsWorkItemPublisher.STOPPED_FOR_TIME
    assert [item.title for item in result.not_attempted] == ["Second"]
    assert provider.await_count == 2
    assert create_route.call_count == 1


async def test_publish_raises_a_deadline_at_the_first_create(
    destination_route: respx.Route, create_route: respx.Route
) -> None:
    with patch(BASE_CLOCK, return_value=100.0), patch(CLOCK, side_effect=[100.0, 175.0]):
        with pytest.raises(WorkItemPublishDeadlineError):
            await _publish(_publisher(), _finding("First"), _finding("Second", minutes=1), deadline=200.0)

    assert destination_route.called
    assert not create_route.called


# Logs and privacy


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError, httpx.WriteError])
async def test_publish_summary_names_a_transport_error_by_its_type_only(
    error: type[httpx.RequestError],
    destination_route: respx.Route,
    ado: respx.MockRouter,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ado.post(CREATE_URL, params=API_VERSION).mock(side_effect=[error(f"Illegal header value b'Bearer {TOKEN}'")])

    with caplog.at_level(logging.DEBUG, logger="pyrit"):
        result = await _publish(_publisher(), _finding())

    logged = " ".join(record.getMessage() for record in caplog.records)
    assert f"(error {error.__name__})" in logged
    assert TOKEN not in logged
    assert TOKEN not in result.model_dump_json()


@pytest.mark.parametrize(
    ("headers", "logged"),
    [
        ({"X-RateLimit-Delay": "0"}, None),
        ({"X-RateLimit-Delay": "0.5"}, "X-RateLimit-Delay 0.5"),
        ({"Retry-After": "10"}, "Retry-After 10"),
        ({"X-RateLimit-Delay": "soon"}, "X-RateLimit-Delay soon"),
        ({"Retry-After": "10", "X-RateLimit-Delay": "0.5"}, "Retry-After 10, X-RateLimit-Delay 0.5"),
        ({}, None),
    ],
    ids=["zero delay", "nonzero delay", "retry-after", "delay that isn't a number", "both", "no headers"],
)
async def test_publish_warns_only_when_azure_devops_slows_requests(
    headers: dict[str, str],
    logged: str | None,
    destination_route: respx.Route,
    ado: respx.MockRouter,
    caplog: pytest.LogCaptureFixture,
) -> None:
    created = _created(501)
    created.headers.update(headers)
    ado.post(CREATE_URL, params=API_VERSION).mock(side_effect=[created])

    with caplog.at_level(logging.WARNING):
        result = await _publish(_publisher(), _finding())

    warnings = [record.getMessage() for record in caplog.records if "Azure DevOps is slowing" in record.getMessage()]
    expected = f"Azure DevOps is slowing the publishing identity: POST HTTP 200, {logged}, run {result.run_id}."
    assert warnings == ([] if logged is None else [expected])


@pytest.mark.parametrize("status", [400, 403], ids=["quoted", "after fixed advice"])
async def test_publish_logs_no_tokens_names_emails_titles_values_or_service_messages(
    status: int, destination_route: respx.Route, ado: respx.MockRouter, caplog: pytest.LogCaptureFixture
) -> None:
    ado.post(CREATE_URL, params=API_VERSION).mock(
        side_effect=[
            _created(501),
            httpx.Response(
                status,
                json={"message": "TF401326: Value 'private field text' is invalid.", "typeKey": "RuleValidation"},
            ),
        ]
    )
    first = _finding("Secret title one", field_values={"summary": "Private summary"})

    with caplog.at_level(logging.DEBUG, logger="pyrit"):
        result = await _publish(_publisher(), first, _finding("Secret title two", minutes=1))

    # The requester sees what Azure DevOps said; the log doesn't.
    assert result.failure is not None
    assert "private field text" in result.failure.message
    logged = " ".join(record.getMessage() for record in caplog.records)
    assert f"HTTP {status}, typeKey RuleValidation, code TF401326" in logged
    for private in (
        TOKEN,
        "ada@example.com",
        "Ada Lovelace",
        "private field text",
        "Secret title",
        "Private summary",
    ):
        assert private not in logged
