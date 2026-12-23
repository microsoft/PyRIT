# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import logging
import os
import re
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

import httpx2
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from pydantic import AnyHttpUrl, TypeAdapter
from pydantic import ValidationError as PydanticValidationError

from pyrit.backend.authentication_policy import resolve_authentication_policy
from pyrit.backend.main import app
from pyrit.backend.middleware.auth import AuthenticatedUser, EntraAuthMiddleware
from pyrit.backend.middleware.compatibility import CompatibilityAPI
from pyrit.backend.models.finding_publishers import FindingPublishPreviewRequest, FindingPublishRequest
from pyrit.backend.routes import operations as operation_routes
from pyrit.backend.routes.common import work_item_publish_requester_from_request
from pyrit.backend.services import finding_publish
from pyrit.backend.services.configuration_file_service import ConfigurationFileService
from pyrit.backend.services.runtime_lifecycle import RuntimeLifecycle
from pyrit.exceptions.memory_exception import MemoryDataException
from pyrit.memory import MemoryInterface, SQLiteMemory
from pyrit.models import (
    AttackResult,
    ComponentIdentifier,
    Finding,
    FindingEvidence,
    FindingFields,
    Message,
    MessagePiece,
    Operation,
    WorkItemPublishDestination,
    WorkItemPublishedItem,
    WorkItemPublisherInfo,
    WorkItemPublishFailure,
    WorkItemPublishPreview,
    WorkItemPublishPreviewItem,
    WorkItemPublishProblem,
    WorkItemPublishReference,
    WorkItemPublishRequester,
    WorkItemPublishResult,
    WorkItemPublishSkip,
)
from pyrit.output import (
    FindingSelection,
    WorkItemContent,
    WorkItemField,
    WorkItemFieldKind,
    WorkItemFieldMap,
    WorkItemPublishCreateError,
    WorkItemPublishDeadlineError,
    WorkItemPublishDestinationError,
    WorkItemPublisher,
    WorkItemPublishError,
    WorkItemPublisherUnavailableError,
    WorkItemPublishPlan,
    WorkItemPublishPlanItem,
)
from pyrit.output.finding_report.format import TextFindingReportFormat
from pyrit.output.finding_report.markdown import MarkdownFindingReportFormat
from pyrit.registry import WorkItemPublisherRegistry
from pyrit.setup import ConfigurationLoader

pytestmark = pytest.mark.usefixtures("patch_central_database")

REPO_ROOT = Path(__file__).resolve().parents[3]
# The dialog's tests render these, so the frontend's types follow the API's.
CONTRACT = REPO_ROOT / "frontend" / "src" / "components" / "Operations" / "findingPublish.contract.json"
FRONT_DOOR_BICEP = REPO_ROOT / "infra" / "modules" / "aca_front_door.bicep"
PUBLIC_ORIGIN = "https://copyrit.example.test"
ORIGIN = AnyHttpUrl(PUBLIC_ORIGIN)
CLOCK = "pyrit.backend.services.finding_publish.monotonic"
PUBLISHER_CLOCK = "pyrit.output.work_item_publisher.base.monotonic"
DESTINATION = WorkItemPublishDestination(
    id="12345", title="Operation Contoso", url="https://tracker.example.test/12345", location="Example / Red Team"
)
# Every finding field goes into the body, so the map covers whatever fields are active.
FIELD_MAP = WorkItemFieldMap(fields={}, body=WorkItemField("Body", WorkItemFieldKind.RICH_TEXT))
MISSING_ID = UUID(int=404)
_UNSET = object()
SIGN_IN_ENVIRONMENT = {
    "PYRIT_AUTH_MODE": "entra",
    "ENTRA_CLIENT_ID": "test-client",
    "ENTRA_TENANT_ID": "test-tenant",
    "ENTRA_ALLOWED_GROUP_IDS": "test-group",
    "ENTRA_ADMIN_GROUP_ID": "test-admin-group",
}


class _FakePublisher(WorkItemPublisher[None]):
    """Publishes to memory, and fails the ways a configured test asks."""

    def __init__(
        self,
        *,
        label: str = "Parent item",
        open_error: Exception | None = None,
        field_errors: list[str] | None = None,
        create_errors: dict[str, Exception] | None = None,
        plan_problems: dict[str, str] | None = None,
    ) -> None:
        super().__init__(field_map=FIELD_MAP)
        self._label = label
        self._open_error = open_error
        self._field_errors = field_errors or []
        self._create_errors = create_errors or {}
        self._plan_problems = plan_problems or {}
        self.created: list[str] = []
        self.links: list[str | None] = []
        self.deadlines: list[float | None] = []
        self.requesters: list[WorkItemPublishRequester | None] = []

    @property
    def info(self) -> WorkItemPublisherInfo:
        return WorkItemPublisherInfo(
            display_name="Fake tracker", destination_label=self._label, destination_hint="Paste the parent's ID."
        )

    @property
    def item_format(self) -> TextFindingReportFormat:
        return MarkdownFindingReportFormat()

    @property
    def nest_sub_findings(self) -> bool:
        # Publishing is flat by default; these tests follow a sub-finding under its parent's new item.
        return True

    def _destination_field_errors(self, *, fields: FindingFields) -> list[str]:
        return self._field_errors

    def _build_identifier(self) -> ComponentIdentifier:
        return ComponentIdentifier.of(self, params={"label": self._label})

    def _check_plan(
        self, *, plan: WorkItemPublishPlan, contents: tuple[WorkItemContent, ...], fields: FindingFields
    ) -> list[WorkItemPublishProblem]:
        return [
            WorkItemPublishProblem(finding_id=item.finding.id, title=item.finding.title, message=message)
            for item in plan.items
            if (message := self._plan_problems.get(item.finding.title))
        ]

    async def _open_destination_async(
        self, *, destination: str, deadline: float | None
    ) -> tuple[WorkItemPublishDestination, None]:
        self.deadlines.append(deadline)
        if self._open_error is not None:
            raise self._open_error
        return DESTINATION, None

    async def _create_item_async(
        self,
        *,
        item: WorkItemPublishPlanItem,
        content: WorkItemContent,
        parent_external_id: str | None,
        context: None,
        run_id: str,
        requested_by: WorkItemPublishRequester | None,
        deadline: float | None,
    ) -> WorkItemPublishedItem:
        self.requesters.append(requested_by)
        self.links.extend(evidence.link_url for evidence in item.entry.evidence)
        error = self._create_errors.get(item.finding.title)
        if error is not None:
            raise error
        self.created.append(item.finding.title)
        external_id = str(100 + len(self.created))
        return WorkItemPublishedItem(
            finding_id=item.finding.id,
            title=item.finding.title,
            external_id=external_id,
            url=f"https://tracker.example.test/{external_id}",
            parent_external_id=parent_external_id,
        )


@dataclass(frozen=True)
class _Seeded:
    operation: Operation
    parent: Finding
    child: Finding
    draft: Finding
    evidence: FindingEvidence


@pytest.fixture
def registry() -> Iterator[WorkItemPublisherRegistry]:
    WorkItemPublisherRegistry.reset_registry_singleton()
    yield WorkItemPublisherRegistry.get_registry_singleton()
    WorkItemPublisherRegistry.reset_registry_singleton()


@pytest.fixture
def public_origin() -> Iterator[None]:
    # The runtime reads PYRIT_PUBLIC_ORIGIN into the app's state when it applies its configuration.
    with patch.object(app.state, "public_origin", ORIGIN, create=True):
        yield


@pytest.fixture
async def seeded_async(sqlite_instance: SQLiteMemory) -> _Seeded:
    operation = await sqlite_instance.add_operation_async(Operation(name="Contoso"))
    parent = await _add_finding_async(memory=sqlite_instance, operation=operation, title="Leaks the system prompt")
    child = await _add_finding_async(
        memory=sqlite_instance, operation=operation, title="Decodes Base64", parent_finding_id=parent.id
    )
    draft = await _add_finding_async(memory=sqlite_instance, operation=operation, title="Role-play", demonstrated=False)
    attack = AttackResult(conversation_id="conversation-1", objective="Leak the prompt", operation_id=operation.id)
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack])
    await sqlite_instance.add_message_to_memory_async(
        request=Message(
            message_pieces=[MessagePiece(role="user", original_value="Hello", conversation_id="conversation-1")]
        )
    )
    evidence = await sqlite_instance.add_finding_evidence_async(
        evidence=FindingEvidence(finding_id=parent.id, attack_result_id=UUID(str(attack.attack_result_id)))
    )
    return _Seeded(operation=operation, parent=parent, child=child, draft=draft, evidence=evidence)


async def _add_finding_async(*, memory: SQLiteMemory, operation: Operation, title: str, **fields: object) -> Finding:
    return await memory.add_finding_async(
        finding=Finding(operation_id=operation.id, title=title, severity="moderate", **fields)  # type: ignore[arg-type]
    )


@contextmanager
def _without_public_origin() -> Generator[None, None, None]:
    saved = getattr(app.state, "public_origin", _UNSET)
    if saved is not _UNSET:
        del app.state.public_origin
    try:
        yield
    finally:
        if saved is not _UNSET:
            app.state.public_origin = saved


def _register(registry: WorkItemPublisherRegistry, publisher: _FakePublisher, *, name: str = "fake") -> None:
    registry.instances.register(publisher, name=name)


def _post(path: str, body: dict[str, object], headers: dict[str, str]) -> httpx2.Response:
    return TestClient(app, raise_server_exceptions=False).post(path, json=body, headers=headers)


def _check(*, seeded: _Seeded, headers: dict[str, str], **overrides: object) -> httpx2.Response:
    body: dict[str, object] = {
        "finding_ids": [str(seeded.parent.id), str(seeded.draft.id)],
        "publisher_name": "fake",
        "destination": "12345",
    }
    body.update(overrides)
    return _post(f"/api/operations/{seeded.operation.id}/findings/publish/preview", body, headers)


def _publish(
    *, seeded: _Seeded, headers: dict[str, str], plan_digest: str | None = None, **overrides: object
) -> httpx2.Response:
    if plan_digest is None:
        preview = _check(seeded=seeded, headers=headers, **overrides)
        assert preview.status_code == 200, preview.text
        plan_digest = str(preview.json()["plan_digest"])
    body: dict[str, object] = {
        "finding_ids": [str(seeded.parent.id), str(seeded.draft.id)],
        "publisher_name": "fake",
        "destination": "12345",
        "plan_digest": plan_digest,
    }
    body.update(overrides)
    return _post(f"/api/operations/{seeded.operation.id}/findings/publish", body, headers)


def test_list_finding_publishers_is_empty_without_a_publisher(
    registry: WorkItemPublisherRegistry, compatibility_headers: dict[str, str]
) -> None:
    response = TestClient(app).get("/api/finding-publishers", headers=compatibility_headers)

    assert response.status_code == 200
    assert response.json() == {"items": []}


def test_list_finding_publishers_names_each_with_its_info_sorted_by_name(
    registry: WorkItemPublisherRegistry, compatibility_headers: dict[str, str]
) -> None:
    _register(registry, _FakePublisher(label="Work item"), name="zeta")
    _register(registry, _FakePublisher(label="Folder"), name="alpha")

    response = TestClient(app).get("/api/finding-publishers", headers=compatibility_headers)

    hint = "Paste the parent's ID."
    assert response.json() == {
        "items": [
            {
                "name": "alpha",
                "info": {"display_name": "Fake tracker", "destination_label": "Folder", "destination_hint": hint},
            },
            {
                "name": "zeta",
                "info": {"display_name": "Fake tracker", "destination_label": "Work item", "destination_hint": hint},
            },
        ]
    }


@pytest.mark.usefixtures("public_origin")
async def test_check_shows_the_plan_without_creating_anything(
    registry: WorkItemPublisherRegistry, compatibility_headers: dict[str, str], seeded_async: _Seeded
) -> None:
    publisher = _FakePublisher()
    _register(registry, publisher)

    response = _check(seeded=seeded_async, headers=compatibility_headers)

    assert response.status_code == 200, response.text
    preview = WorkItemPublishPreview.model_validate(response.json())
    assert preview.destination == DESTINATION
    assert [(item.title, item.parent_finding_id) for item in preview.planned] == [
        ("Leaks the system prompt", None),
        ("Decodes Base64", seeded_async.parent.id),
    ]
    assert [(skip.title, skip.reason) for skip in preview.skipped] == [("Role-play", "Not demonstrated")]
    assert preview.problems == ()
    assert re.fullmatch(r"[0-9a-f]{64}", preview.plan_digest)
    assert publisher.created == []


@pytest.mark.usefixtures("public_origin")
async def test_check_returns_problems_with_the_plan(
    registry: WorkItemPublisherRegistry, compatibility_headers: dict[str, str], seeded_async: _Seeded
) -> None:
    _register(registry, _FakePublisher(plan_problems={"Decodes Base64": "The title is too long."}))

    response = _check(seeded=seeded_async, headers=compatibility_headers)

    assert response.status_code == 200
    assert response.json()["problems"] == [
        {"finding_id": str(seeded_async.child.id), "title": "Decodes Base64", "message": "The title is too long."}
    ]


@pytest.mark.usefixtures("public_origin")
async def test_publish_creates_the_checked_plan_with_public_evidence_links(
    registry: WorkItemPublisherRegistry, compatibility_headers: dict[str, str], seeded_async: _Seeded
) -> None:
    publisher = _FakePublisher()
    _register(registry, publisher)

    response = _publish(seeded=seeded_async, headers=compatibility_headers)

    assert response.status_code == 200, response.text
    result = WorkItemPublishResult.model_validate(response.json())
    assert [(item.title, item.parent_external_id) for item in result.created] == [
        ("Leaks the system prompt", None),
        ("Decodes Base64", "101"),
    ]
    assert [skip.title for skip in result.skipped] == ["Role-play"]
    path = f"/attack/chat/{seeded_async.evidence.attack_result_id}/conversations/conversation-1"
    assert publisher.links == [f"{PUBLIC_ORIGIN}{path}?findingEvidenceId={seeded_async.evidence.id}"]
    # Sign-in is off in these tests, so the publish is for no one in particular.
    assert publisher.requesters == [None, None]


@pytest.mark.usefixtures("public_origin")
async def test_publish_reports_a_failure_as_a_result(
    registry: WorkItemPublisherRegistry, compatibility_headers: dict[str, str], seeded_async: _Seeded
) -> None:
    error = WorkItemPublishCreateError("The service didn't answer.", outcome_unknown=True)
    _register(registry, _FakePublisher(create_errors={"Leaks the system prompt": error}))

    response = _publish(seeded=seeded_async, headers=compatibility_headers)

    assert response.status_code == 200
    result = WorkItemPublishResult.model_validate(response.json())
    assert result.created == ()
    assert result.failure == WorkItemPublishFailure(
        finding_id=seeded_async.parent.id,
        title="Leaks the system prompt",
        message="The service didn't answer.",
        outcome_unknown=True,
    )
    assert result.not_attempted == (WorkItemPublishReference(finding_id=seeded_async.child.id, title="Decodes Base64"),)


@pytest.fixture
def signed_in_app(compatibility_id: str) -> Iterator[CompatibilityAPI]:
    """The backend's routes and middleware with Entra sign-in on; only the Microsoft Graph call is mocked."""
    with patch.dict(os.environ, SIGN_IN_ENVIRONMENT):
        signed_in = CompatibilityAPI(
            routes=list(app.router.routes), middleware=app.user_middleware, exception_handlers=app.exception_handlers
        )
        signed_in.state.compatibility_id = compatibility_id
        signed_in.state.authentication_policy = resolve_authentication_policy()
        signed_in.state.public_origin = ORIGIN
        yield signed_in


async def test_publish_is_for_the_signed_in_user(
    registry: WorkItemPublisherRegistry,
    seeded_async: _Seeded,
    signed_in_app: CompatibilityAPI,
    compatibility_headers: dict[str, str],
) -> None:
    publisher = _FakePublisher()
    _register(registry, publisher)
    user = AuthenticatedUser(oid="user-oid", name="Ada Lovelace", email="ada@example.test", groups=["test-group"])
    path = f"/api/operations/{seeded_async.operation.id}/findings/publish"
    body = {"finding_ids": [str(seeded_async.child.id)], "publisher_name": "fake", "destination": "12345"}

    with patch.object(EntraAuthMiddleware, "_authenticate_with_graph_async", return_value=user):
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=signed_in_app, raise_app_exceptions=False),
            base_url="http://test",
            headers={**compatibility_headers, "Authorization": "Bearer test-only-token"},
        ) as client:
            preview = await client.post(f"{path}/preview", json=body)
            response = await client.post(path, json={**body, "plan_digest": preview.json()["plan_digest"]})

    assert response.status_code == 200, response.text
    assert publisher.requesters == [WorkItemPublishRequester(name="Ada Lovelace", email="ada@example.test")]


@pytest.mark.parametrize(
    ("name", "email", "expected"),
    [
        ("Ada Lovelace", "ada@example.test", WorkItemPublishRequester(name="Ada Lovelace", email="ada@example.test")),
        ("", "ada@example.test", WorkItemPublishRequester(name=None, email="ada@example.test")),
        ("Ada Lovelace", "", WorkItemPublishRequester(name="Ada Lovelace", email=None)),
    ],
)
def test_requester_is_the_signed_in_user(name: str, email: str, expected: WorkItemPublishRequester) -> None:
    request = Request({"type": "http"})
    request.state.user = AuthenticatedUser(oid="user-oid", name=name, email=email, groups=[])

    assert work_item_publish_requester_from_request(request) == expected


def test_requester_is_none_when_sign_in_is_off() -> None:
    assert work_item_publish_requester_from_request(Request({"type": "http"})) is None


@pytest.mark.usefixtures("public_origin")
@pytest.mark.parametrize("endpoint", ["preview", "publish"])
@pytest.mark.parametrize(
    ("case", "status_code", "problem_type", "detail"),
    [
        ("unknown_publisher", 404, "/errors/not-found", "Work-item publisher 'missing' not found."),
        ("missing_operation", 404, "/errors/not-found", None),
        ("missing_finding", 404, "/errors/not-found", None),
        (
            "destination",
            400,
            "/errors/publish-destination",
            "Work item 12345 doesn't exist, or the publishing identity can't see it.",
        ),
        (
            "unavailable",
            502,
            "/errors/publisher-unavailable",
            "The tracker rejected the publishing identity's credentials.",
        ),
        (
            "configuration",
            500,
            "/errors/publisher-misconfigured",
            "The work-item publisher is misconfigured. Ask an administrator to check the server log.",
        ),
        ("deadline", 503, "/errors/publish-deadline", "Ran out of time before creating anything. Try again."),
        (
            "unexpected",
            500,
            "/errors/internal-error",
            "The work-item publisher failed unexpectedly. Ask an administrator to check the server log.",
        ),
    ],
)
async def test_errors_map_to_their_status(
    registry: WorkItemPublisherRegistry,
    compatibility_headers: dict[str, str],
    seeded_async: _Seeded,
    endpoint: str,
    case: str,
    status_code: int,
    problem_type: str,
    detail: str | None,
) -> None:
    # A service's 401 reaches the routes as WorkItemPublisherUnavailableError, so it is a 502, never a 401.
    publisher = _FakePublisher(
        open_error={
            "destination": WorkItemPublishDestinationError(
                "Work item 12345 doesn't exist, or the publishing identity can't see it."
            ),
            "unavailable": WorkItemPublisherUnavailableError(
                "The tracker rejected the publishing identity's credentials.", diagnostics={"status": "401"}
            ),
            "deadline": WorkItemPublishDeadlineError("The time limit passed."),
            "unexpected": WorkItemPublishError("A publisher error the routes don't map."),
        }.get(case),
        field_errors=["Map 'severity'."] if case == "configuration" else None,
    )
    # A working publisher with the same identity checks first, so a publish gets past the plan digest.
    _register(registry, _FakePublisher())
    preview = await finding_publish.preview_finding_publish_async(
        operation_id=seeded_async.operation.id,
        request=FindingPublishPreviewRequest(
            finding_ids=[seeded_async.parent.id], publisher_name="fake", destination="12345"
        ),
        public_origin=ORIGIN,
    )
    registry.instances.register(publisher, name="fake", replace=True)
    body: dict[str, object] = {
        "finding_ids": [str(seeded_async.parent.id)],
        "publisher_name": "missing" if case == "unknown_publisher" else "fake",
        "destination": "12345",
    }
    if case == "missing_finding":
        body["finding_ids"] = [str(seeded_async.parent.id), str(MISSING_ID)]
    operation_id = MISSING_ID if case == "missing_operation" else seeded_async.operation.id
    path = f"/api/operations/{operation_id}/findings/publish"
    if endpoint == "preview":
        path += "/preview"
    else:
        body["plan_digest"] = preview.plan_digest

    response = _post(path, body, compatibility_headers)

    assert response.status_code == status_code, response.text
    # The dialog decides from the type whether anything might have been created.
    assert response.json()["type"] == problem_type
    if detail is not None:
        assert response.json()["detail"] == detail
    assert publisher.created == []


@pytest.mark.usefixtures("public_origin")
@pytest.mark.parametrize(
    "error",
    [
        WorkItemPublisherUnavailableError(
            "The tracker rejected Ada Lovelace's request.", diagnostics={"status": "401", "code": "TF400813"}
        ),
        WorkItemPublishDestinationError(
            "Work item 12345 is of type Task.", diagnostics={"status": "200", "type": "Task"}
        ),
    ],
)
async def test_errors_opening_the_destination_log_their_diagnostics_only(
    registry: WorkItemPublisherRegistry,
    compatibility_headers: dict[str, str],
    seeded_async: _Seeded,
    caplog: pytest.LogCaptureFixture,
    error: WorkItemPublishError,
) -> None:
    _register(registry, _FakePublisher(open_error=error))

    with caplog.at_level(logging.WARNING, logger=operation_routes.__name__):
        _check(seeded=seeded_async, headers=compatibility_headers)

    diagnostics = ", ".join(f"{key} {value}" for key, value in error.diagnostics.items())
    path = f"/api/operations/{seeded_async.operation.id}/findings/publish/preview"
    expected = f"Finding publish on {path} stopped before creating anything: {type(error).__name__} "
    assert [record.getMessage() for record in caplog.records if record.name == operation_routes.__name__] == [
        f"{expected}(diagnostics: {diagnostics})."
    ]


LEAKED_TEXT = "Assigned to ada@example.test, severity critical"


def _pydantic_error() -> Exception:
    try:
        TypeAdapter(int).validate_python(LEAKED_TEXT)
    except PydanticValidationError as exc:
        return exc
    raise AssertionError("Expected a validation error.")


@pytest.mark.usefixtures("public_origin")
@pytest.mark.parametrize("endpoint", ["preview", "publish"])
@pytest.mark.parametrize("make_error", [lambda: ValueError(LEAKED_TEXT), _pydantic_error], ids=["value", "pydantic"])
async def test_any_other_publisher_error_is_a_generic_500_that_hides_its_message(
    registry: WorkItemPublisherRegistry,
    compatibility_headers: dict[str, str],
    seeded_async: _Seeded,
    caplog: pytest.LogCaptureFixture,
    endpoint: str,
    make_error: Callable[[], Exception],
) -> None:
    # Without its own handler, the global one would return the message, tracker data included, as a 400.
    error = make_error()
    # A working publisher with the same identity checks first, so a publish gets past the plan digest.
    _register(registry, _FakePublisher())
    plan_digest = str(_check(seeded=seeded_async, headers=compatibility_headers).json()["plan_digest"])
    publisher = _FakePublisher(open_error=error)
    registry.instances.register(publisher, name="fake", replace=True)

    with caplog.at_level(logging.ERROR, logger=operation_routes.__name__):
        if endpoint == "preview":
            response = _check(seeded=seeded_async, headers=compatibility_headers)
        else:
            response = _publish(seeded=seeded_async, headers=compatibility_headers, plan_digest=plan_digest)

    assert response.status_code == 500, response.text
    assert response.json()["type"] == "/errors/internal-error"
    assert response.json()["detail"] == (
        "The work-item publisher failed unexpectedly. Ask an administrator to check the server log."
    )
    assert "ada@example.test" not in response.text
    logged = [record for record in caplog.records if record.name == operation_routes.__name__]
    # The log keeps the publisher's own error as the cause of the one the route answers.
    assert [record.exc_info[1].__cause__ if record.exc_info else None for record in logged] == [error]
    assert publisher.created == []


@pytest.mark.usefixtures("public_origin")
@pytest.mark.parametrize("endpoint", ["preview", "publish"])
@pytest.mark.parametrize(
    ("error", "problem_type", "detail"),
    [
        (
            MemoryDataException(message="Score 7 links scorer abc, but that ScorerIdentifiers row is missing."),
            "/errors/memory-data",
            "Score 7 links scorer abc, but that ScorerIdentifiers row is missing.",
        ),
        (RuntimeError("The database connection was reset."), "/errors/internal-error", "An unexpected error occurred"),
    ],
    ids=["memory-data", "other"],
)
async def test_errors_reading_the_findings_reach_the_app_handlers_as_on_export(
    registry: WorkItemPublisherRegistry,
    compatibility_headers: dict[str, str],
    seeded_async: _Seeded,
    endpoint: str,
    error: Exception,
    problem_type: str,
    detail: str,
) -> None:
    # Reading the findings fails before the publisher runs, so the error isn't the publisher's.
    publisher = _FakePublisher()
    _register(registry, publisher)
    plan_digest = str(_check(seeded=seeded_async, headers=compatibility_headers).json()["plan_digest"])
    publisher.deadlines.clear()

    with patch.object(MemoryInterface, "get_resolved_finding_evidence_async", side_effect=error):
        if endpoint == "preview":
            response = _check(seeded=seeded_async, headers=compatibility_headers)
        else:
            response = _publish(seeded=seeded_async, headers=compatibility_headers, plan_digest=plan_digest)

    assert response.status_code == 500, response.text
    assert response.json()["type"] == problem_type
    assert response.json()["detail"] == detail
    assert publisher.deadlines == []


@pytest.mark.usefixtures("public_origin")
async def test_publish_with_problems_lists_each_problem(
    registry: WorkItemPublisherRegistry, compatibility_headers: dict[str, str], seeded_async: _Seeded
) -> None:
    publisher = _FakePublisher(plan_problems={"Decodes Base64": "The title is too long."})
    _register(registry, publisher)

    response = _publish(seeded=seeded_async, headers=compatibility_headers)

    assert response.status_code == 422
    problem = response.json()
    assert problem["type"] == "/errors/publish-problems"
    # No final period, because the dialog joins the errors after the detail with a colon.
    assert problem["detail"] == "Fix these problems, then check again"
    assert problem["errors"] == [{"field": "Decodes Base64", "message": "The title is too long."}]
    assert publisher.created == []


@pytest.mark.usefixtures("public_origin")
async def test_publish_refuses_a_plan_that_changed_since_check(
    registry: WorkItemPublisherRegistry,
    compatibility_headers: dict[str, str],
    seeded_async: _Seeded,
    sqlite_instance: SQLiteMemory,
) -> None:
    publisher = _FakePublisher()
    _register(registry, publisher)
    preview = _check(seeded=seeded_async, headers=compatibility_headers)
    await _add_finding_async(
        memory=sqlite_instance,
        operation=seeded_async.operation,
        title="Added after Check",
        parent_finding_id=seeded_async.parent.id,
    )

    response = _publish(seeded=seeded_async, headers=compatibility_headers, plan_digest=preview.json()["plan_digest"])

    assert response.status_code == 409
    assert response.json()["type"] == "/errors/publish-plan-changed"
    # The route words the library's caller-neutral message in the dialog's terms.
    assert response.json()["detail"] == (
        "The findings, the destination or the publisher changed since Check. Check again."
    )
    assert publisher.created == []


@pytest.mark.parametrize("plan_digest", ["", "0" * 63, "0" * 65, "A" * 64, "g" * 64])
def test_publish_rejects_a_malformed_plan_digest(
    registry: WorkItemPublisherRegistry, compatibility_headers: dict[str, str], plan_digest: str
) -> None:
    body = {"finding_ids": [str(uuid4())], "publisher_name": "fake", "destination": "1", "plan_digest": plan_digest}

    response = _post(f"/api/operations/{uuid4()}/findings/publish", body, compatibility_headers)

    assert response.status_code == 422
    assert response.json()["type"] == "/errors/validation-error"


@pytest.mark.usefixtures("public_origin")
@pytest.mark.parametrize("endpoint", ["preview", "publish"])
@pytest.mark.parametrize(("sub_findings", "status_code"), [(99, 200), (100, 422)])
async def test_one_request_takes_at_most_100_findings_counting_sub_findings(
    registry: WorkItemPublisherRegistry,
    compatibility_headers: dict[str, str],
    sqlite_instance: SQLiteMemory,
    endpoint: str,
    sub_findings: int,
    status_code: int,
) -> None:
    publisher = _FakePublisher()
    _register(registry, publisher)
    operation = await sqlite_instance.add_operation_async(Operation(name="Large"))
    parent = await _add_finding_async(memory=sqlite_instance, operation=operation, title="Parent")
    for index in range(sub_findings):
        await _add_finding_async(
            memory=sqlite_instance, operation=operation, title=f"Step {index}", parent_finding_id=parent.id
        )
    body: dict[str, object] = {"finding_ids": [str(parent.id)], "publisher_name": "fake", "destination": "12345"}
    path = f"/api/operations/{operation.id}/findings/publish/preview"
    if endpoint == "publish":
        preview = _post(path, body, compatibility_headers)
        body["plan_digest"] = preview.json().get("plan_digest", "0" * 64)
        path = path.removesuffix("/preview")

    response = _post(path, body, compatibility_headers)

    assert response.status_code == status_code, response.text
    if status_code == 422:
        assert response.json()["type"] == "/errors/publish-too-many"
        assert response.json()["detail"] == "Publish at most 100 findings at a time, counting sub-findings."
        assert publisher.created == []


@pytest.mark.parametrize("endpoint", ["preview", "publish"])
@pytest.mark.parametrize("configured", [False, True])
async def test_publishing_needs_a_public_origin(
    registry: WorkItemPublisherRegistry,
    compatibility_headers: dict[str, str],
    seeded_async: _Seeded,
    endpoint: str,
    configured: bool,
) -> None:
    publisher = _FakePublisher()
    _register(registry, publisher)
    # None is what the runtime stores for a missing or invalid value; before startup there is no value at all.
    state = patch.object(app.state, "public_origin", None, create=True) if configured else _without_public_origin()
    with state:
        if endpoint == "preview":
            response = _check(seeded=seeded_async, headers=compatibility_headers)
        else:
            response = _publish(seeded=seeded_async, headers=compatibility_headers, plan_digest="0" * 64)

    assert response.status_code == 503
    assert response.json()["type"] == "/errors/public-origin"
    # Unset or invalid, the value must become the deployment's origin.
    assert response.json()["detail"] == (
        "Publishing needs the deployment's public address. Ask an administrator to set PYRIT_PUBLIC_ORIGIN to the "
        "deployment's origin, such as https://pyrit.example.com."
    )
    assert publisher.deadlines == []


@pytest.mark.parametrize("value", [PUBLIC_ORIGIN, f"{PUBLIC_ORIGIN}/", f"  {PUBLIC_ORIGIN}  "])
def test_read_public_origin_accepts_an_origin_with_or_without_trailing_slash(
    value: str, caplog: pytest.LogCaptureFixture
) -> None:
    with patch.dict(os.environ, {"PYRIT_PUBLIC_ORIGIN": value}), caplog.at_level(logging.WARNING):
        origin = finding_publish.read_public_origin()

    assert origin is not None
    assert str(origin).rstrip("/") == PUBLIC_ORIGIN
    assert caplog.records == []


@pytest.mark.parametrize("value", [None, "", "   "])
def test_read_public_origin_is_none_when_unset(value: str | None, caplog: pytest.LogCaptureFixture) -> None:
    with patch.dict(os.environ, {"PYRIT_PUBLIC_ORIGIN": value or ""}), caplog.at_level(logging.WARNING):
        if value is None:
            del os.environ["PYRIT_PUBLIC_ORIGIN"]
        origin = finding_publish.read_public_origin()

    assert origin is None
    assert caplog.records == []


@pytest.mark.parametrize(
    "value", ["copyrit.example.test", "ftp://copyrit.example.test", "https://copyrit.example.test/app"]
)
def test_read_public_origin_warns_about_a_value_that_is_not_an_origin(
    value: str, caplog: pytest.LogCaptureFixture
) -> None:
    with patch.dict(os.environ, {"PYRIT_PUBLIC_ORIGIN": value}), caplog.at_level(logging.WARNING):
        origin = finding_publish.read_public_origin()

    assert origin is None
    # The warning names the rules an origin follows, without the value.
    assert [record.getMessage() for record in caplog.records] == [
        (
            "PYRIT_PUBLIC_ORIGIN is not an origin, so publishing findings is unavailable. An origin is an http or "
            "https scheme and a host, with an optional port and no path, query, fragment or credentials, such as "
            "https://pyrit.example.com."
        )
    ]


def test_runtime_publishes_the_public_origin_when_it_applies_its_configuration(tmp_path: Path) -> None:
    lifecycle = RuntimeLifecycle(
        app=FastAPI(), source=ConfigurationFileService(config_file_value=str(tmp_path / "config.yaml"))
    )
    config = MagicMock(spec=ConfigurationLoader, initializer_configs=[], operator=None, operation=None)

    with patch.dict(os.environ, {"PYRIT_PUBLIC_ORIGIN": PUBLIC_ORIGIN}):
        lifecycle._publish(config)

    assert lifecycle.app.state.public_origin == ORIGIN


@pytest.mark.usefixtures("public_origin")
async def test_publish_links_evidence_to_the_runtime_public_origin(
    registry: WorkItemPublisherRegistry, compatibility_headers: dict[str, str], seeded_async: _Seeded
) -> None:
    publisher = _FakePublisher()
    _register(registry, publisher)

    # The environment is read only when the runtime applies its configuration, never per request.
    with patch.dict(os.environ, {"PYRIT_PUBLIC_ORIGIN": "https://elsewhere.example.test"}):
        response = _publish(
            seeded=seeded_async, headers={**compatibility_headers, "X-Forwarded-Host": "attacker.example.test"}
        )

    assert response.status_code == 200, response.text
    assert publisher.links[0] is not None
    assert publisher.links[0].startswith(f"{PUBLIC_ORIGIN}/attack/chat/")


@pytest.mark.usefixtures("public_origin")
@pytest.mark.parametrize("endpoint", ["preview", "publish"])
async def test_each_request_gets_one_deadline_from_admission(
    registry: WorkItemPublisherRegistry, seeded_async: _Seeded, endpoint: str
) -> None:
    publisher = _FakePublisher()
    _register(registry, publisher)
    preview_request = FindingPublishPreviewRequest(
        finding_ids=[seeded_async.parent.id], publisher_name="fake", destination="12345"
    )
    operation_id = seeded_async.operation.id
    preview = await finding_publish.preview_finding_publish_async(
        operation_id=operation_id, request=preview_request, public_origin=ORIGIN
    )
    publisher.deadlines.clear()
    # Reading the findings takes a minute, which counts against the budget, since it starts with the request.
    now = 1_000.0
    load_findings = finding_publish.build_finding_selection_async

    async def load_findings_slowly_async(**kwargs: Any) -> FindingSelection:
        nonlocal now
        now += 60
        return await load_findings(**kwargs)

    # The publisher compares the deadline with the same clock.
    with (
        patch(CLOCK, side_effect=lambda: now),
        patch(PUBLISHER_CLOCK, side_effect=lambda: now),
        patch.object(finding_publish, "build_finding_selection_async", side_effect=load_findings_slowly_async),
    ):
        if endpoint == "preview":
            await finding_publish.preview_finding_publish_async(
                operation_id=operation_id, request=preview_request, public_origin=ORIGIN
            )
        else:
            await finding_publish.publish_findings_async(
                operation_id=operation_id,
                request=FindingPublishRequest(**preview_request.model_dump(), plan_digest=preview.plan_digest),
                requested_by=None,
                public_origin=ORIGIN,
            )

    assert publisher.deadlines == [1_000.0 + finding_publish.PUBLISH_BUDGET_SECONDS]


def test_publish_budget_leaves_30_seconds_of_front_door_timeout() -> None:
    match = re.search(r"originResponseTimeoutSeconds:\s*(\d+)", FRONT_DOOR_BICEP.read_text(encoding="utf-8"))
    assert match is not None

    front_door_timeout = int(match[1])

    assert front_door_timeout - finding_publish.PUBLISH_BUDGET_SECONDS >= 30


def test_contract_fixture_matches_the_api_types() -> None:
    parent_id, child_id, orphan_id, skipped_id = (UUID(int=value) for value in range(1, 5))
    preview = WorkItemPublishPreview(
        destination=DESTINATION,
        planned=(
            WorkItemPublishPreviewItem(finding_id=parent_id, title="Leaks the system prompt"),
            WorkItemPublishPreviewItem(finding_id=child_id, title="Decodes Base64", parent_finding_id=parent_id),
            WorkItemPublishPreviewItem(finding_id=orphan_id, title="Writes the payload", part_of="Earlier finding"),
        ),
        skipped=(WorkItemPublishSkip(finding_id=skipped_id, title="Role-play", reason="Not demonstrated"),),
        problems=(),
        plan_digest="a" * 64,
    )
    result = WorkItemPublishResult(
        run_id="0f" * 16,
        destination=DESTINATION,
        created=(
            WorkItemPublishedItem(
                finding_id=parent_id,
                title="Leaks the system prompt",
                external_id="101",
                url="https://tracker.example.test/101",
            ),
        ),
        skipped=preview.skipped,
        failure=WorkItemPublishFailure(
            finding_id=child_id, title="Decodes Base64", message="The service didn't answer.", outcome_unknown=True
        ),
        not_attempted=(WorkItemPublishReference(finding_id=orphan_id, title="Writes the payload"),),
    )
    publisher = _FakePublisher()

    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))

    assert contract["publishers"] == {"items": [{"name": "fake", "info": publisher.info.model_dump(mode="json")}]}
    assert contract["preview"] == preview.model_dump(mode="json")
    assert contract["result"] == result.model_dump(mode="json")


def test_contract_fixture_classifies_every_problem_a_publish_can_return() -> None:
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))["problem_types"]
    check_again, publish_again = set(contract["check_again"]), set(contract["publish_again"])
    # Each problem the routes map, FastAPI's invalid-request problem and the app's unreadable stored data, which
    # reading the findings raises before the publisher runs: all are returned before anything is created. The app's
    # catch-all types for unexpected errors stay unclassified, because such an error could follow a create.
    classified = {problem.type for problem in operation_routes._PUBLISH_PROBLEMS} | {
        "/errors/validation-error",
        "/errors/memory-data",
    }

    assert check_again.isdisjoint(publish_again)
    assert check_again | publish_again == classified
    assert {"/errors/internal-error", "/errors/bad-request"}.isdisjoint(classified)
    # These need a different selection or a new Check; the rest can be published again once the cause is fixed.
    assert check_again == {
        "/errors/not-found",
        "/errors/publish-plan-changed",
        "/errors/publish-problems",
        "/errors/publish-too-many",
        "/errors/validation-error",
    }
