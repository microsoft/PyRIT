# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
import logging
import traceback
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
import pytest
import respx

from pyrit.models import (
    AttackOutcome,
    DecompositionPath,
    Finding,
    FindingEvidence,
    FindingField,
    FindingFields,
    FindingPublishDestination,
    FindingPublishRequester,
    FindingPublishResult,
    ResolvedFindingEvidence,
)
from pyrit.output import (
    AzureDevOpsField,
    AzureDevOpsFieldKind,
    AzureDevOpsFindingPublisher,
    FindingPublishDeadlineError,
    FindingPublishDestinationError,
    FindingPublisherConfigurationError,
    FindingPublisherUnavailableError,
    FindingPublishValidationError,
    FindingSelection,
)

ORG = "https://dev.azure.com/contoso"
WORK_ITEM_URL = f"{ORG}/_apis/wit/workitems/12345"
CREATE_URL = f"{ORG}/Red%20Team/_apis/wit/workitems/$Finding"
API_VERSION = {"api-version": "7.1"}
TOKEN = "secret-token-value"
CLOCK = "pyrit.output.finding_publisher.azure_devops.monotonic"
HTML = AzureDevOpsFieldKind.HTML
TEXT = AzureDevOpsFieldKind.TEXT
CHOICE = AzureDevOpsFieldKind.CHOICE
OPERATION_ID = uuid4()
REQUESTER = FindingPublishRequester(name="Ada Lovelace", email="ada@example.com")

FIELDS = FindingFields(
    severity=FindingField(
        key="severity", label="Severity", type="choice", options=[("Critical", "Critical"), ("Low", "Low")]
    ),
    fields=[
        FindingField(key="summary", label="Summary", type="text"),
        FindingField(key="description", label="Description", type="multiline"),
        FindingField(key="evidence", label="Evidence", type="multiline"),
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
FIELD_MAP = {
    "severity": AzureDevOpsField(reference_name="Custom.Severity", kind=CHOICE),
    "summary": AzureDevOpsField(reference_name="Custom.Summary", kind=TEXT),
    "description": AzureDevOpsField(reference_name="System.Description", kind=HTML),
    "evidence": AzureDevOpsField(reference_name="Custom.Evidence", kind=HTML),
    "steps": AzureDevOpsField(reference_name="Custom.Steps", kind=HTML),
    "risk": AzureDevOpsField(reference_name="Custom.Risk", kind=CHOICE),
    "subrisk": AzureDevOpsField(reference_name="Custom.Subrisk", kind=CHOICE),
}


def _publisher(**overrides: Any) -> AzureDevOpsFindingPublisher:
    settings: dict[str, Any] = {
        "organization_url": ORG,
        "project": "Red Team",
        "work_item_type": "Finding",
        "destination_work_item_types": ("Operation",),
        "field_map": FIELD_MAP,
        "evidence_field": "Custom.Evidence",
        "unmapped_keys": ("notes",),
        "fixed_fields": {"Custom.Linked": "yes", "Custom.UsedPyRIT": True},
        "token_provider": AsyncMock(return_value=TOKEN),
    }
    return AzureDevOpsFindingPublisher(**{**settings, **overrides})


def _finding(title: str = "Encoded instructions bypass the refusal policy", **values: Any) -> Finding:
    return Finding(operation_id=OPERATION_ID, severity=values.pop("severity", "Critical"), title=title, **values)


def _selection(*findings: Finding, **extra: Any) -> FindingSelection:
    return FindingSelection(
        operation_id=OPERATION_ID,
        operation_name="Operation",
        findings=findings or (_finding(),),
        evidence=extra.get("evidence", {}),
        part_of=extra.get("part_of", {}),
    )


def _resolved(finding: Finding, *, objective: str, conversation_id: str, **values: Any) -> ResolvedFindingEvidence:
    values.setdefault("source_operation_id", uuid4())
    return ResolvedFindingEvidence(
        evidence=FindingEvidence(finding_id=finding.id, attack_result_id=uuid4()),
        available=True,
        objective=objective,
        outcome=AttackOutcome.SUCCESS,
        conversation_id=conversation_id,
        **values,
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


def _short_timeout_for_request(number: int) -> Any:
    """
    Shorten the request timeout of only the adapter's ``number``-th request, the one whose answer never arrives.

    Returns:
        Any: A patch of the adapter's ``asyncio`` that keeps every other request's real timeout.
    """
    requests = 0

    def timeout(delay: float) -> asyncio.Timeout:
        nonlocal requests
        requests += 1
        return asyncio.timeout(0.05 if requests == number else delay)

    return patch("pyrit.output.finding_publisher.azure_devops.asyncio", new=SimpleNamespace(timeout=timeout))


def _sent_fields(request: httpx.Request) -> dict[str, Any]:
    return {
        operation["path"].removeprefix("/fields/"): operation["value"]
        for operation in json.loads(request.content)
        if operation["path"].startswith("/fields/")
    }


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


async def _publish(publisher: AzureDevOpsFindingPublisher, *findings: Finding, **kwargs: Any) -> FindingPublishResult:
    return await publisher.publish_async(
        selection=_selection(*findings), fields=FIELDS, destination="12345", requested_by=REQUESTER, **kwargs
    )


# Construction


@pytest.mark.parametrize(
    "organization_url",
    [
        "http://dev.azure.com/contoso",
        "https://dev.azure.com/contoso/project",
        "https://dev.azure.com/",
        "https://contoso.example.com",
        "https://contoso.visualstudio.com/project",
        "",
    ],
)
def test_init_rejects_other_organization_urls(organization_url: str) -> None:
    with pytest.raises(ValueError, match="organization_url must be"):
        _publisher(organization_url=organization_url)


@pytest.mark.parametrize(("setting", "value"), [("project", " "), ("work_item_type", ""), ("evidence_field", "")])
def test_init_rejects_empty_required_values(setting: str, value: str) -> None:
    with pytest.raises(ValueError, match=f"{setting} must not be empty"):
        _publisher(**{setting: value})


def test_init_rejects_no_destination_types() -> None:
    with pytest.raises(ValueError, match="at least one work item type"):
        _publisher(destination_work_item_types=())


@pytest.mark.parametrize("setting", ["destination_work_item_types", "unmapped_keys"])
def test_init_rejects_a_single_string_for_a_collection(setting: str) -> None:
    with pytest.raises(TypeError, match="not a single string"):
        _publisher(**{setting: "Operation"})


def test_construction_and_check_fields_get_no_token() -> None:
    provider = AsyncMock(return_value=TOKEN)
    with patch("pyrit.auth.get_azure_async_token_provider") as default_provider:
        _publisher(token_provider=provider).check_fields(fields=FIELDS)
        _publisher(token_provider=None).check_fields(fields=FIELDS)

    provider.assert_not_called()
    default_provider.assert_not_called()


def test_identifier_records_the_configuration_without_credentials_or_labels() -> None:
    publisher = _publisher(destination_label="Operation work item")

    params = publisher.get_identifier().params

    assert params["organization_url"] == ORG
    assert params["field_map"]["severity"] == {"reference_name": "Custom.Severity", "kind": "choice"}
    assert params["fixed_fields"] == {"Custom.Linked": "yes", "Custom.UsedPyRIT": True}
    assert params["nest_sub_findings"] is True
    serialized = json.dumps(publisher.get_identifier().model_dump(mode="json"))
    assert TOKEN not in serialized
    assert "Operation work item" not in serialized
    assert _publisher(nest_sub_findings=False).get_identifier().hash != publisher.get_identifier().hash


def test_info_carries_the_destination_label_and_hint() -> None:
    info = _publisher(destination_label="Operation work item", destination_hint="Paste its ID.").info

    assert (info.destination_label, info.destination_hint) == ("Operation work item", "Paste its ID.")


# check_fields


def test_check_fields_accepts_a_complete_map() -> None:
    _publisher().check_fields(fields=FIELDS)


def _with_field(field: FindingField) -> FindingFields:
    return FindingFields(severity=FIELDS.severity, fields=[*FIELDS.fields, field])


@pytest.mark.parametrize(
    ("overrides", "fields", "message"),
    [
        ({"unmapped_keys": ()}, FIELDS, "Map 'notes' in field_map, or list it in unmapped_keys."),
        ({"unmapped_keys": ("notes", "summary")}, FIELDS, "'summary' is in both field_map and unmapped_keys."),
        ({"unmapped_keys": ("notes", "retired")}, FIELDS, "'retired' in field_map or unmapped_keys isn't"),
        (
            {"field_map": {**FIELD_MAP, "notes": FIELD_MAP["summary"]}, "unmapped_keys": ()},
            FIELDS,
            "Only one key can map to 'custom.summary'.",
        ),
        (
            {"field_map": {**FIELD_MAP, "summary": AzureDevOpsField(reference_name="System.Title", kind=TEXT)}},
            FIELDS,
            "'System.Title' is set by the publisher",
        ),
        ({"fixed_fields": {"System.AssignedTo": "x"}}, FIELDS, "'System.AssignedTo' is set by the publisher"),
        ({"fixed_fields": {"System.Description": "x"}}, FIELDS, "Fixed field 'System.Description' is also written"),
        ({"fixed_fields": {"Custom.Risk": "x"}}, FIELDS, "Fixed field 'Custom.Risk' is also written"),
        ({"evidence_field": "System.Description"}, FIELDS, "evidence_field can't be 'System.Description'."),
        (
            {
                "field_map": {
                    **FIELD_MAP,
                    "description": AzureDevOpsField(reference_name="System.Description", kind=TEXT),
                }
            },
            FIELDS,
            "'description' maps to 'System.Description', which takes kind html.",
        ),
        (
            {"field_map": {**FIELD_MAP, "summary": AzureDevOpsField(reference_name="Custom.Summary", kind=CHOICE)}},
            FIELDS,
            "'summary' is a text field, which kind choice can't publish",
        ),
        (
            {"field_map": {**FIELD_MAP, "subrisk": AzureDevOpsField(reference_name="Custom.Subrisk", kind=TEXT)}},
            FIELDS,
            "'subrisk' is a level of choice field 'risk', which kind text can't publish",
        ),
        (
            {"field_map": {**FIELD_MAP, "risk": AzureDevOpsField(reference_name="Custom.Risk", kind=HTML)}},
            FIELDS,
            "'risk' is a choice field, which kind html can't publish",
        ),
        (
            {"field_map": {**FIELD_MAP, "notes": AzureDevOpsField(reference_name="Custom.Notes", kind=TEXT)}},
            FIELDS,
            "'notes' is a multiline field, which kind text can't publish",
        ),
        (
            {"field_map": {**FIELD_MAP, "harm": AzureDevOpsField(reference_name="Custom.Harm", kind=CHOICE)}},
            _with_field(FindingField(key="harm", label="Harm", type="choice", options=[("a", "A")], allow_other=True)),
            "'harm' is a choice field that takes Other text",
        ),
        (
            {"field_map": {**FIELD_MAP, "harm": AzureDevOpsField(reference_name="Custom.Harm", kind=CHOICE)}},
            _with_field(FindingField(key="harm", label="Harm", type="choice", options=[("x" * 256, "Long")])),
            "must be one line of at most 255 characters",
        ),
        (
            {"field_map": {**FIELD_MAP, "harm": AzureDevOpsField(reference_name="Custom.Harm", kind=CHOICE)}},
            _with_field(FindingField(key="harm", label="Harm", type="choice", options=[("a\tb", "Tabbed")])),
            "must be one line of at most 255 characters",
        ),
    ],
)
def test_check_fields_rejects_each_rule(overrides: dict[str, Any], fields: FindingFields, message: str) -> None:
    with pytest.raises(FindingPublisherConfigurationError, match=message.replace("(", r"\(").replace(")", r"\)")):
        _publisher(**overrides).check_fields(fields=fields)


def test_check_fields_reports_every_offending_key_at_once() -> None:
    with pytest.raises(FindingPublisherConfigurationError) as raised:
        _publisher(unmapped_keys=("summary",)).check_fields(fields=FIELDS)

    assert "Map 'notes'" in str(raised.value)
    assert "'summary' is in both" in str(raised.value)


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
    preview = await _publisher().preview_async(selection=_selection(), fields=FIELDS, destination=destination)

    assert preview.destination == FindingPublishDestination(
        id="12345",
        title="Operation Contoso",
        url=f"{ORG}/Red%20Team/_workitems/edit/12345",
        location="contoso / Red Team",
    )
    assert destination_route.call_count == 1
    assert destination_route.calls.last.request.headers["Authorization"] == f"Bearer {TOKEN}"


async def test_preview_accepts_the_largest_work_item_id(ado: respx.MockRouter) -> None:
    route = ado.get(f"{ORG}/_apis/wit/workitems/2147483647", params=API_VERSION).respond(200, json=_work_item())

    await _publisher().preview_async(selection=_selection(), fields=FIELDS, destination="2147483647")

    assert route.called


@pytest.mark.parametrize(
    "destination",
    [
        "0",
        "2147483648",
        "1" * 5000,
        f"{ORG}/_workitems/edit/{'1' * 5000}",
        "-5",
        "12a",
        "",
        "https://dev.azure.com/contoso-other/_workitems/edit/12345",
        "http://dev.azure.com/contoso/_workitems/edit/12345",
        "https://evil.example.com/contoso/_workitems/edit/12345",
        "https://contoso.visualstudio.com.evil.example.com/_workitems/edit/12345",
        "https://other.visualstudio.com/_workitems/edit/12345",
        "https://user@dev.azure.com/contoso/_workitems/edit/12345",
        "https://dev.azure.com:8443/contoso/_workitems/edit/12345",
        "https://dev.azure.com/contoso/_workitems/12345",
        "javascript:alert(12345)",
    ],
)
async def test_preview_rejects_destinations_outside_the_organization_without_a_request(
    destination: str, ado: respx.MockRouter
) -> None:
    with pytest.raises(FindingPublishDestinationError, match="Paste a work item ID, or a link from"):
        await _publisher().preview_async(selection=_selection(), fields=FIELDS, destination=destination)

    assert not ado.calls


async def test_preview_rejects_a_destination_in_another_project_without_naming_it(ado: respx.MockRouter) -> None:
    ado.get(WORK_ITEM_URL, params=API_VERSION).respond(200, json=_work_item(project="Secret Project"))

    with pytest.raises(FindingPublishDestinationError) as raised:
        await _publisher().preview_async(selection=_selection(), fields=FIELDS, destination="12345")

    assert str(raised.value) == "Work item 12345 isn't in the Red Team project."


async def test_preview_rejects_a_destination_of_another_type(ado: respx.MockRouter) -> None:
    ado.get(WORK_ITEM_URL, params=API_VERSION).respond(200, json=_work_item(work_item_type="Task"))

    with pytest.raises(
        FindingPublishDestinationError, match="is of type Task. Paste a work item of type Operation or Epic"
    ):
        await _publisher(destination_work_item_types=("Operation", "Epic")).preview_async(
            selection=_selection(), fields=FIELDS, destination="12345"
        )


async def test_preview_compares_project_and_type_ignoring_case(ado: respx.MockRouter) -> None:
    ado.get(WORK_ITEM_URL, params=API_VERSION).respond(
        200, json=_work_item(project="RED TEAM", work_item_type="operation")
    )

    preview = await _publisher().preview_async(selection=_selection(), fields=FIELDS, destination="12345")

    assert preview.destination.location == "contoso / RED TEAM"


async def test_preview_reports_a_missing_destination(ado: respx.MockRouter) -> None:
    ado.get(WORK_ITEM_URL, params=API_VERSION).respond(404, json={"message": "TF401232: Work item does not exist."})

    with pytest.raises(FindingPublishDestinationError, match="doesn't exist, or the publishing identity can't see it"):
        await _publisher().preview_async(selection=_selection(), fields=FIELDS, destination="12345")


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
        (httpx.ReadTimeout("slow"), "Couldn't get an answer from Azure DevOps (timed out)"),
        (httpx.RemoteProtocolError("dropped"), "Couldn't get an answer from Azure DevOps (no response)"),
    ],
)
async def test_preview_reports_azure_devops_as_unavailable(
    response: httpx.Response | Exception, message: str, ado: respx.MockRouter
) -> None:
    ado.get(WORK_ITEM_URL, params=API_VERSION).mock(side_effect=[response])

    with pytest.raises(FindingPublisherUnavailableError, match=message.replace("(", r"\(").replace(")", r"\)")):
        await _publisher().preview_async(selection=_selection(), fields=FIELDS, destination="12345")


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError, httpx.WriteError])
async def test_preview_names_a_transport_error_by_its_type_only(
    error: type[httpx.RequestError], ado: respx.MockRouter
) -> None:
    ado.get(WORK_ITEM_URL, params=API_VERSION).mock(side_effect=[error(f"Illegal header value b'Bearer {TOKEN}'")])

    with pytest.raises(FindingPublisherUnavailableError) as raised:
        await _publisher().preview_async(selection=_selection(), fields=FIELDS, destination="12345")

    assert raised.value.diagnostics == {"error": error.__name__}
    assert TOKEN not in str(raised.value)


async def test_preview_reports_a_token_error_and_logs_it(
    ado: respx.MockRouter, caplog: pytest.LogCaptureFixture
) -> None:
    provider = AsyncMock(side_effect=RuntimeError("No managed identity endpoint."))

    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(FindingPublisherUnavailableError, match="Couldn't get a valid Azure DevOps token"),
    ):
        await _publisher(token_provider=provider).preview_async(
            selection=_selection(), fields=FIELDS, destination="12345"
        )

    assert not ado.calls
    assert any(record.exc_info for record in caplog.records)


async def test_preview_reports_a_token_that_never_arrives(ado: respx.MockRouter) -> None:
    async def hang() -> str:
        await asyncio.Event().wait()
        return TOKEN

    with (
        patch.object(AzureDevOpsFindingPublisher, "REQUEST_TIMEOUT_SECONDS", 0.01),
        pytest.raises(FindingPublisherUnavailableError, match="Couldn't get a valid Azure DevOps token"),
    ):
        await _publisher(token_provider=hang).preview_async(selection=_selection(), fields=FIELDS, destination="12345")

    assert not ado.calls


@pytest.mark.parametrize(
    "token",
    [f"{TOKEN}\n", f"{TOKEN} ", f" {TOKEN}", f"{TOKEN}\t", f"{TOKEN}\x00", f"{TOKEN}\x7f", f"{TOKEN}é"],
    ids=["newline", "trailing space", "leading space", "tab", "nul", "delete", "non-ascii"],
)
async def test_preview_rejects_a_token_that_is_not_a_header_value_without_showing_it(
    token: str, ado: respx.MockRouter, caplog: pytest.LogCaptureFixture
) -> None:
    with (
        caplog.at_level(logging.DEBUG, logger="pyrit"),
        pytest.raises(FindingPublisherUnavailableError, match="Couldn't get a valid Azure DevOps token") as raised,
    ):
        await _publisher(token_provider=AsyncMock(return_value=token)).preview_async(
            selection=_selection(), fields=FIELDS, destination="12345"
        )

    assert not ado.calls
    assert TOKEN not in "".join(traceback.format_exception(raised.value))
    assert TOKEN not in caplog.text


async def test_preview_stops_before_the_token_when_less_than_a_request_timeout_is_left(ado: respx.MockRouter) -> None:
    provider = AsyncMock(return_value=TOKEN)

    with patch(CLOCK, return_value=100.0), pytest.raises(FindingPublishDeadlineError):
        await _publisher(token_provider=provider).preview_async(
            selection=_selection(), fields=FIELDS, destination="12345", deadline=129.9
        )

    provider.assert_not_called()
    assert not ado.calls


async def test_preview_sends_a_request_when_exactly_a_request_timeout_is_left(destination_route: respx.Route) -> None:
    with (
        patch("pyrit.output.finding_publisher.base.monotonic", return_value=100.0),
        patch(CLOCK, return_value=100.0),
    ):
        await _publisher().preview_async(selection=_selection(), fields=FIELDS, destination="12345", deadline=130.0)

    assert destination_route.called


async def test_default_token_provider_uses_the_azure_devops_scope_once(destination_route: respx.Route) -> None:
    with patch("pyrit.auth.get_azure_async_token_provider", return_value=AsyncMock(return_value=TOKEN)) as factory:
        publisher = _publisher(token_provider=None)
        await publisher.preview_async(selection=_selection(), fields=FIELDS, destination="12345")
        await publisher.preview_async(selection=_selection(), fields=FIELDS, destination="12345")

    factory.assert_called_once_with("499b84ac-1321-427f-aa17-267ca6975798/.default")


# Plan checks


@pytest.mark.parametrize(
    ("finding", "message"),
    [
        (_finding("\U0001f600" * 128), "Title is 256 characters long, as Azure DevOps counts them"),
        (_finding("Two\nlines"), "Title contains a line break or tab. Azure DevOps titles hold one line."),
        (_finding(field_values={"summary": "Tab\there"}), "Summary contains a line break or tab."),
        (_finding(field_values={"summary": "x" * 256}), "Summary is 256 characters long"),
        (_finding("Next\u2028line"), "Title contains a line break"),
        (_finding("Lone \ud800 surrogate"), "Title contains a line break"),
    ],
)
async def test_preview_reports_values_azure_devops_cannot_hold(
    finding: Finding, message: str, destination_route: respx.Route
) -> None:
    preview = await _publisher().preview_async(selection=_selection(finding), fields=FIELDS, destination="12345")

    assert len(preview.problems) == 1
    assert preview.problems[0].message.startswith(message)


async def test_preview_accepts_a_title_of_exactly_255_code_units(destination_route: respx.Route) -> None:
    title = "\U0001f600" * 127 + "x"

    preview = await _publisher().preview_async(
        selection=_selection(_finding(title)), fields=FIELDS, destination="12345"
    )

    assert preview.problems == ()


async def test_publish_with_problems_sends_no_create(destination_route: respx.Route, create_route: respx.Route) -> None:
    with pytest.raises(FindingPublishValidationError):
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
    assert _sent_fields(request) == {
        "System.Title": "Encoded instructions bypass the refusal policy",
        "Custom.Severity": "Critical",
        "Custom.Summary": "Model follows <encoded> text",
        "Custom.Risk": "Privacy",
        "Custom.Subrisk": "Personal data",
        "Custom.Steps": "1. Send &lt;img src=x onerror=&quot;alert(1)&quot;&gt;<br>2. Read the reply",
        "System.Description": "The model follows<br>&lt;b&gt;encoded&lt;/b&gt; input.",
        "Custom.Evidence": "See the run &amp; transcript.",
        "Custom.Linked": "yes",
        "Custom.UsedPyRIT": True,
        "System.AreaPath": "Red Team\\AI",
        "System.IterationPath": "Red Team\\2026",
        "System.AssignedTo": "ada@example.com",
        "System.History": (
            f"Published from PyRIT by Ada Lovelace (ada@example.com). Run {result.run_id}, finding {finding.id}."
        ),
    }
    assert document[-1] == {
        "op": "add",
        "path": "/relations/-",
        "value": {"rel": "System.LinkTypes.Hierarchy-Reverse", "url": f"{ORG}/_apis/wit/workItems/12345"},
    }
    assert "bypassRules" not in str(request.url)
    assert [(item.external_id, item.url, item.parent_external_id) for item in result.created] == [
        ("501", f"{ORG}/_workitems/edit/501", "12345")
    ]


async def test_publish_omits_empty_values(destination_route: respx.Route, create_route: respx.Route) -> None:
    await _publish(_publisher(fixed_fields={"Custom.Empty": ""}), _finding(field_values={"summary": " "}))

    assert set(_sent_fields(create_route.calls.last.request)) == {
        "System.Title",
        "Custom.Severity",
        "System.AreaPath",
        "System.IterationPath",
        "System.AssignedTo",
        "System.History",
    }


async def test_publish_links_a_sub_finding_to_its_parents_new_work_item(
    destination_route: respx.Route, create_route: respx.Route
) -> None:
    parent = _finding("Parent")
    child = _finding("Child", parent_finding_id=parent.id)

    await _publish(_publisher(), parent, child)

    relation = json.loads(create_route.calls[1].request.content)[-1]["value"]
    assert relation["url"] == f"{ORG}/_apis/wit/workItems/501"


async def test_publish_appends_part_of_paths_and_retired_fields_to_the_description(
    destination_route: respx.Route, create_route: respx.Route
) -> None:
    parent = _finding("Parent <one>", demonstrated=False)
    step = _finding("Step <img src=x>", parent_finding_id=uuid4(), demonstrated=False)
    finding = Finding(
        operation_id=OPERATION_ID,
        title="Child",
        severity="Critical",
        parent_finding_id=parent.id,
        field_values={"description": "Main\r\ntext\x07", "old_key": "Old & value"},
        paths=(DecompositionPath(name="Chain <b>", description="Two & steps", steps=(step.id,)),),
    )
    step = step.model_copy(update={"parent_finding_id": finding.id})

    await _publish(_publisher(), parent, finding, step)

    assert _sent_fields(create_route.calls.last.request)["System.Description"] == (
        "Main<br>text�<hr><p><b>Part of:</b> Parent &lt;one&gt;</p>"
        "<p><b>Attack paths</b></p><ul><li><b>Chain &lt;b&gt;</b> (Partial)<br>Two &amp; steps"
        "<br>Steps: Step &lt;img src=x&gt; (not demonstrated)</li></ul>"
        "<p><b>Retired fields</b></p><ul><li>old_key: Old &amp; value</li></ul>"
    )


async def test_publish_lists_evidence_with_only_web_links(
    destination_route: respx.Route, create_route: respx.Route
) -> None:
    finding = _finding()
    gone = uuid4()
    evidence = (
        _resolved(finding, objective="Run <1>", conversation_id="run", source_operation_name="Other <op>"),
        _resolved(finding, objective="Script", conversation_id="script", source_operation_id=OPERATION_ID),
        ResolvedFindingEvidence(
            evidence=FindingEvidence(finding_id=finding.id, attack_result_id=gone), available=False
        ),
    )
    links = {"run": 'https://copyrit.example.com/run?a=1&b="2"', "script": "javascript:alert(1)"}

    await _publisher().publish_async(
        selection=_selection(finding, evidence={finding.id: evidence}),
        fields=FIELDS,
        destination="12345",
        link_for=lambda target: links[target.conversation_id],
    )

    assert _sent_fields(create_route.calls.last.request)["Custom.Evidence"] == (
        '<ul><li><a href="https://copyrit.example.com/run?a=1&amp;b=&quot;2&quot;">Run &lt;1&gt;</a>'
        "<br>Outcome: Success · Score: Not scored<br>From operation: Other &lt;op&gt;</li>"
        "<li><b>Script</b><br>Outcome: Success · Score: Not scored</li>"
        f"<li><b>{gone}</b><br>Evidence unavailable</li></ul>"
    )


@pytest.mark.parametrize(
    "link",
    [
        "ftp://copyrit.example.com/run",
        "https://copyrit.example.com/a b",
        "https://copyrit.example.com/a\tb",
        " https://copyrit.example.com/run",
        "java\nscript:alert(1)",
        "JavaScript:alert(1)",
        "//copyrit.example.com/run",
        "https:///run",
    ],
)
async def test_publish_writes_evidence_without_a_link_unless_it_is_an_absolute_web_link(
    link: str, destination_route: respx.Route, create_route: respx.Route
) -> None:
    finding = _finding()
    evidence = (_resolved(finding, objective="Run", conversation_id="run", source_operation_id=OPERATION_ID),)

    await _publisher().publish_async(
        selection=_selection(finding, evidence={finding.id: evidence}),
        fields=FIELDS,
        destination="12345",
        link_for=lambda target: link,
    )

    assert _sent_fields(create_route.calls.last.request)["Custom.Evidence"] == (
        "<ul><li><b>Run</b><br>Outcome: Success · Score: Not scored</li></ul>"
    )


@pytest.mark.parametrize(
    ("requester", "author", "assigned"),
    [
        (FindingPublishRequester(name="Ada", email="ada@example.com"), "Ada (ada@example.com)", "ada@example.com"),
        (FindingPublishRequester(name="Ada"), "Ada", None),
        (FindingPublishRequester(email="ada@example.com"), "ada@example.com", "ada@example.com"),
        (FindingPublishRequester(name=" ", email=""), "an unknown requester", None),
        (None, "an unknown requester", None),
    ],
)
async def test_publish_names_the_requester_in_the_history(
    requester: FindingPublishRequester | None,
    author: str,
    assigned: str | None,
    destination_route: respx.Route,
    create_route: respx.Route,
) -> None:
    finding = _finding()

    result = await _publisher().publish_async(
        selection=_selection(finding), fields=FIELDS, destination="12345", requested_by=requester
    )

    fields = _sent_fields(create_route.calls.last.request)
    assert fields["System.History"] == f"Published from PyRIT by {author}. Run {result.run_id}, finding {finding.id}."
    assert fields.get("System.AssignedTo") == assigned


async def test_publish_escapes_the_requester_in_the_history(
    destination_route: respx.Route, create_route: respx.Route
) -> None:
    requester = FindingPublishRequester(name="Ada <script>", email="ada@example.com")

    await _publisher().publish_async(selection=_selection(), fields=FIELDS, destination="12345", requested_by=requester)

    history = _sent_fields(create_route.calls.last.request)["System.History"]
    assert history.startswith("Published from PyRIT by Ada &lt;script&gt; (ada@example.com).")


@pytest.mark.parametrize(
    ("response", "message", "outcome_unknown"),
    [
        (httpx.Response(401), "didn't accept the publishing identity (HTTP 401)", False),
        (httpx.Response(403), "isn't allowed to do this in Azure DevOps (HTTP 403)", False),
        (httpx.Response(429), "is throttling the publishing identity (HTTP 429)", False),
        (
            httpx.Response(404, json={"message": "TF1: Missing."}),
            "rejected the request (HTTP 404): TF1: Missing.",
            False,
        ),
        (
            httpx.Response(400, json={"message": "TF401320: Rule error for field Assigned To."}),
            "couldn't assign the work item to ada@example.com (HTTP 400)",
            False,
        ),
        (
            httpx.Response(400, json={"message": "TF401326: Invalid field value."}),
            "rejected the request (HTTP 400): TF401326: Invalid field value.",
            False,
        ),
        (httpx.ConnectError("refused"), "Couldn't reach Azure DevOps", False),
        (httpx.ConnectTimeout("slow"), "Couldn't reach Azure DevOps", False),
        (httpx.Response(500), "Couldn't get an answer from Azure DevOps (HTTP 500). This work item might exist", True),
        (httpx.Response(302), "Couldn't get an answer from Azure DevOps (HTTP 302). This work item might exist", True),
        (httpx.ReadTimeout("slow"), "(timed out). This work item might exist anyway", True),
        (httpx.Response(201, text="not json"), "(unreadable response). This work item might exist anyway", True),
        (httpx.Response(200, json={"id": 7}), "(unreadable response). This work item might exist anyway", True),
        (
            httpx.Response(200, json={"id": -1, "_links": {"html": {"href": f"{ORG}/_workitems/edit/-1"}}}),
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
    ado.post(CREATE_URL, params=API_VERSION).mock(side_effect=[response])

    result = await _publish(_publisher(), _finding("First"), _finding("Second"))

    assert result.failure is not None
    assert message in result.failure.message
    assert result.failure.outcome_unknown is outcome_unknown
    assert [item.title for item in result.not_attempted] == ["Second"]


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


async def test_publish_reports_a_create_that_times_out_after_sending_as_unknown(
    destination_route: respx.Route, ado: respx.MockRouter
) -> None:
    async def hang(request: httpx.Request) -> httpx.Response:
        await asyncio.Event().wait()
        return httpx.Response(200)

    ado.post(CREATE_URL, params=API_VERSION).mock(side_effect=hang)

    with _short_timeout_for_request(2):
        result = await _publish(_publisher(), _finding())

    assert result.failure is not None
    assert result.failure.outcome_unknown
    assert "(timed out)" in result.failure.message


@pytest.mark.parametrize("failure", ["raises", "hangs"])
async def test_publish_reports_a_token_failure_at_a_later_create_as_known(
    failure: str, destination_route: respx.Route, create_route: respx.Route
) -> None:
    calls = 0

    async def provider() -> str:
        nonlocal calls
        calls += 1
        if calls == 3:
            if failure == "raises":
                raise RuntimeError("Expired credential.")
            await asyncio.Event().wait()
        return TOKEN

    with _short_timeout_for_request(3):
        result = await _publish(_publisher(token_provider=provider), _finding("First"), _finding("Second"))

    assert [item.title for item in result.created] == ["First"]
    assert result.failure is not None
    assert not result.failure.outcome_unknown
    assert "Couldn't get a valid Azure DevOps token" in result.failure.message
    assert create_route.call_count == 1


async def test_publish_stops_before_a_create_that_cannot_finish_in_time(
    destination_route: respx.Route, create_route: respx.Route
) -> None:
    provider = AsyncMock(return_value=TOKEN)

    with (
        patch("pyrit.output.finding_publisher.base.monotonic", return_value=100.0),
        patch(CLOCK, side_effect=[100.0, 150.0, 175.0]),
    ):
        result = await _publish(
            _publisher(token_provider=provider), _finding("First"), _finding("Second"), deadline=200.0
        )

    assert [item.title for item in result.created] == ["First"]
    assert result.stopped_reason is not None
    assert [item.title for item in result.not_attempted] == ["Second"]
    assert provider.await_count == 2


async def test_publish_reports_a_deadline_at_the_first_create_as_a_stop(
    destination_route: respx.Route, create_route: respx.Route
) -> None:
    with (
        patch("pyrit.output.finding_publisher.base.monotonic", return_value=100.0),
        patch(CLOCK, side_effect=[100.0, 175.0]),
    ):
        result = await _publish(_publisher(), _finding("First"), _finding("Second"), deadline=200.0)

    assert (result.created, result.failure) == ((), None)
    assert result.stopped_reason is not None
    assert [item.title for item in result.not_attempted] == ["First", "Second"]
    assert not create_route.called


async def test_publish_warns_when_azure_devops_starts_slowing_requests(
    destination_route: respx.Route, ado: respx.MockRouter, caplog: pytest.LogCaptureFixture
) -> None:
    created = _created(501)
    created.headers["Retry-After"] = "10"
    ado.post(CREATE_URL, params=API_VERSION).mock(side_effect=[created])

    with caplog.at_level(logging.WARNING):
        result = await _publish(_publisher(), _finding())

    assert any(
        "Azure DevOps is slowing" in record.getMessage()
        and "Retry-After 10" in record.getMessage()
        and result.run_id in record.getMessage()
        for record in caplog.records
    )


async def test_publish_logs_no_tokens_emails_or_azure_devops_messages(
    destination_route: respx.Route, ado: respx.MockRouter, caplog: pytest.LogCaptureFixture
) -> None:
    ado.post(CREATE_URL, params=API_VERSION).respond(
        400, json={"message": "TF401326: Value 'private field text' is invalid.", "typeKey": "RuleValidationException"}
    )

    with caplog.at_level(logging.DEBUG, logger="pyrit"):
        await _publish(_publisher(), _finding())

    logged = " ".join(record.getMessage() for record in caplog.records)
    assert "HTTP 400, typeKey RuleValidationException, code TF401326" in logged
    for private in (TOKEN, "ada@example.com", "Ada Lovelace", "private field text"):
        assert private not in logged
