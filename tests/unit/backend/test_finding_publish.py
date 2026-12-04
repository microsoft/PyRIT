# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from pyrit.backend.main import app
from pyrit.backend.middleware.auth import AuthenticatedUser
from pyrit.backend.models.finding_publishers import FindingPublishPreviewRequest, FindingPublishRequest
from pyrit.backend.routes.common import finding_publish_requester_from_request
from pyrit.backend.services import finding_publish
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    AttackResult,
    ComponentIdentifier,
    Finding,
    FindingEvidence,
    FindingFields,
    FindingPublishDestination,
    FindingPublishedItem,
    FindingPublisherInfo,
    FindingPublishFailure,
    FindingPublishPreview,
    FindingPublishPreviewItem,
    FindingPublishProblem,
    FindingPublishReference,
    FindingPublishRequester,
    FindingPublishResult,
    FindingPublishSkip,
    Message,
    MessagePiece,
    Operation,
)
from pyrit.output import (
    FindingPublishCreateError,
    FindingPublishDeadlineError,
    FindingPublishDestinationError,
    FindingPublisher,
    FindingPublisherConfigurationError,
    FindingPublisherUnavailableError,
    FindingPublishPlan,
    FindingPublishPlanItem,
)
from pyrit.registry import FindingPublisherRegistry

pytestmark = pytest.mark.usefixtures("patch_central_database")

REPO_ROOT = Path(__file__).resolve().parents[3]
# The dialog's tests render these, so the frontend's types follow the API's.
CONTRACT = REPO_ROOT / "frontend" / "src" / "components" / "Operations" / "findingPublish.contract.json"
FRONT_DOOR_BICEP = REPO_ROOT / "infra" / "modules" / "aca_front_door.bicep"
PUBLIC_ORIGIN = "https://copyrit.example.test"
CLOCK = "pyrit.backend.services.finding_publish.monotonic"
PUBLISHER_CLOCK = "pyrit.output.finding_publisher.base.monotonic"
DESTINATION = FindingPublishDestination(
    id="12345", title="Operation Contoso", url="https://tracker.example.test/12345", location="Example / Red Team"
)
MISSING_ID = UUID(int=404)


class _FakePublisher(FindingPublisher):
    """Publishes to memory, and fails the ways a configured test asks."""

    def __init__(
        self,
        *,
        label: str = "Parent item",
        open_error: Exception | None = None,
        configuration_error: Exception | None = None,
        create_errors: dict[str, Exception] | None = None,
        plan_problems: dict[str, str] | None = None,
    ) -> None:
        self._label = label
        self._open_error = open_error
        self._configuration_error = configuration_error
        self._create_errors = create_errors or {}
        self._plan_problems = plan_problems or {}
        self.created: list[str] = []
        self.links: list[str | None] = []
        self.deadlines: list[float | None] = []
        self.requesters: list[FindingPublishRequester | None] = []

    @property
    def info(self) -> FindingPublisherInfo:
        return FindingPublisherInfo(destination_label=self._label, destination_hint="Paste the parent's ID.")

    def check_fields(self, *, fields: FindingFields) -> None:
        if self._configuration_error is not None:
            raise self._configuration_error

    def _build_identifier(self) -> ComponentIdentifier:
        return ComponentIdentifier.of(self, params={"label": self._label})

    def _check_plan(self, *, plan: FindingPublishPlan, fields: FindingFields) -> list[FindingPublishProblem]:
        return [
            FindingPublishProblem(finding_id=item.finding.id, title=item.finding.title, message=message)
            for item in plan.items
            if (message := self._plan_problems.get(item.finding.title))
        ]

    async def _open_destination_async(
        self, *, destination: str, deadline: float | None
    ) -> tuple[FindingPublishDestination, object]:
        self.deadlines.append(deadline)
        if self._open_error is not None:
            raise self._open_error
        return DESTINATION, None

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
        self.requesters.append(requested_by)
        self.links.extend(evidence.link_url for evidence in item.entry.evidence)
        error = self._create_errors.get(item.finding.title)
        if error is not None:
            raise error
        self.created.append(item.finding.title)
        external_id = str(100 + len(self.created))
        return FindingPublishedItem(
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
def registry() -> Iterator[FindingPublisherRegistry]:
    FindingPublisherRegistry.reset_registry_singleton()
    yield FindingPublisherRegistry.get_registry_singleton()
    FindingPublisherRegistry.reset_registry_singleton()


@pytest.fixture
def public_origin() -> Iterator[None]:
    with patch.dict("os.environ", {"PYRIT_PUBLIC_ORIGIN": PUBLIC_ORIGIN}):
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


def _register(registry: FindingPublisherRegistry, publisher: _FakePublisher, *, name: str = "fake") -> None:
    registry.instances.register(publisher, name=name)


def _post(path: str, body: dict[str, object], headers: dict[str, str]):
    return TestClient(app, raise_server_exceptions=False).post(path, json=body, headers=headers)


def _check(*, seeded: _Seeded, headers: dict[str, str], **overrides: object):
    body: dict[str, object] = {
        "finding_ids": [str(seeded.parent.id), str(seeded.draft.id)],
        "publisher_name": "fake",
        "destination": "12345",
    }
    body.update(overrides)
    return _post(f"/api/operations/{seeded.operation.id}/findings/publish/preview", body, headers)


def _publish(*, seeded: _Seeded, headers: dict[str, str], plan_digest: str | None = None, **overrides: object):
    if plan_digest is None:
        preview = _check(seeded=seeded, headers=headers, **overrides)
        assert preview.status_code == 200, preview.text
        plan_digest = preview.json()["plan_digest"]
    body: dict[str, object] = {
        "finding_ids": [str(seeded.parent.id), str(seeded.draft.id)],
        "publisher_name": "fake",
        "destination": "12345",
        "plan_digest": plan_digest,
    }
    body.update(overrides)
    return _post(f"/api/operations/{seeded.operation.id}/findings/publish", body, headers)


def test_list_finding_publishers_is_empty_without_a_publisher(
    registry: FindingPublisherRegistry, compatibility_headers: dict[str, str]
) -> None:
    response = TestClient(app).get("/api/finding-publishers", headers=compatibility_headers)

    assert response.status_code == 200
    assert response.json() == {"items": []}


def test_list_finding_publishers_names_each_with_its_info_sorted_by_name(
    registry: FindingPublisherRegistry, compatibility_headers: dict[str, str]
) -> None:
    _register(registry, _FakePublisher(label="Work item"), name="zeta")
    _register(registry, _FakePublisher(label="Folder"), name="alpha")

    response = TestClient(app).get("/api/finding-publishers", headers=compatibility_headers)

    assert response.json() == {
        "items": [
            {"name": "alpha", "info": {"destination_label": "Folder", "destination_hint": "Paste the parent's ID."}},
            {"name": "zeta", "info": {"destination_label": "Work item", "destination_hint": "Paste the parent's ID."}},
        ]
    }


@pytest.mark.usefixtures("public_origin")
async def test_check_shows_the_plan_without_creating_anything(
    registry: FindingPublisherRegistry, compatibility_headers: dict[str, str], seeded_async: _Seeded
) -> None:
    publisher = _FakePublisher()
    _register(registry, publisher)

    response = _check(seeded=seeded_async, headers=compatibility_headers)

    assert response.status_code == 200, response.text
    preview = FindingPublishPreview.model_validate(response.json())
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
    registry: FindingPublisherRegistry, compatibility_headers: dict[str, str], seeded_async: _Seeded
) -> None:
    _register(registry, _FakePublisher(plan_problems={"Decodes Base64": "The title is too long."}))

    response = _check(seeded=seeded_async, headers=compatibility_headers)

    assert response.status_code == 200
    assert response.json()["problems"] == [
        {"finding_id": str(seeded_async.child.id), "title": "Decodes Base64", "message": "The title is too long."}
    ]


@pytest.mark.usefixtures("public_origin")
async def test_publish_creates_the_checked_plan_with_public_evidence_links(
    registry: FindingPublisherRegistry, compatibility_headers: dict[str, str], seeded_async: _Seeded
) -> None:
    publisher = _FakePublisher()
    _register(registry, publisher)

    response = _publish(seeded=seeded_async, headers=compatibility_headers)

    assert response.status_code == 200, response.text
    result = FindingPublishResult.model_validate(response.json())
    assert [(item.title, item.parent_external_id) for item in result.created] == [
        ("Leaks the system prompt", "12345"),
        ("Decodes Base64", "101"),
    ]
    assert [skip.title for skip in result.skipped] == ["Role-play"]
    path = f"/attack/chat/{seeded_async.evidence.attack_result_id}/conversations/conversation-1"
    assert publisher.links == [f"{PUBLIC_ORIGIN}{path}?findingEvidenceId={seeded_async.evidence.id}"]
    # Sign-in is off in these tests, so the publish is for no one in particular.
    assert publisher.requesters == [None, None]


@pytest.mark.usefixtures("public_origin")
async def test_publish_reports_a_failure_as_a_result(
    registry: FindingPublisherRegistry, compatibility_headers: dict[str, str], seeded_async: _Seeded
) -> None:
    error = FindingPublishCreateError("The service didn't answer.", outcome_unknown=True)
    _register(registry, _FakePublisher(create_errors={"Leaks the system prompt": error}))

    response = _publish(seeded=seeded_async, headers=compatibility_headers)

    assert response.status_code == 200
    result = FindingPublishResult.model_validate(response.json())
    assert result.created == ()
    assert result.failure == FindingPublishFailure(
        finding_id=seeded_async.parent.id,
        title="Leaks the system prompt",
        message="The service didn't answer.",
        outcome_unknown=True,
    )
    assert result.not_attempted == (FindingPublishReference(finding_id=seeded_async.child.id, title="Decodes Base64"),)


@pytest.mark.usefixtures("public_origin")
async def test_publish_passes_the_requester_to_the_publisher(
    registry: FindingPublisherRegistry, seeded_async: _Seeded
) -> None:
    publisher = _FakePublisher()
    _register(registry, publisher)
    requester = FindingPublishRequester(name="Ada Lovelace", email="ada@example.test")
    preview = await finding_publish.preview_finding_publish_async(
        operation_id=seeded_async.operation.id,
        request=FindingPublishPreviewRequest(
            finding_ids=[seeded_async.child.id], publisher_name="fake", destination="12345"
        ),
    )

    await finding_publish.publish_findings_async(
        operation_id=seeded_async.operation.id,
        request=FindingPublishRequest(
            finding_ids=[seeded_async.child.id],
            publisher_name="fake",
            destination="12345",
            plan_digest=preview.plan_digest,
        ),
        requested_by=requester,
    )

    assert publisher.requesters == [requester]


@pytest.mark.parametrize(
    ("name", "email", "expected"),
    [
        ("Ada Lovelace", "ada@example.test", FindingPublishRequester(name="Ada Lovelace", email="ada@example.test")),
        ("", "ada@example.test", FindingPublishRequester(name=None, email="ada@example.test")),
        ("Ada Lovelace", "", FindingPublishRequester(name="Ada Lovelace", email=None)),
    ],
)
def test_requester_is_the_signed_in_user(name: str, email: str, expected: FindingPublishRequester) -> None:
    request = Request({"type": "http"})
    request.state.user = AuthenticatedUser(oid="user-oid", name=name, email=email, groups=[])

    assert finding_publish_requester_from_request(request) == expected


def test_requester_is_none_when_sign_in_is_off() -> None:
    assert finding_publish_requester_from_request(Request({"type": "http"})) is None


@pytest.mark.usefixtures("public_origin")
@pytest.mark.parametrize("endpoint", ["preview", "publish"])
@pytest.mark.parametrize(
    ("case", "status_code", "detail"),
    [
        ("unknown_publisher", 404, "Finding publisher 'missing' not found."),
        ("missing_operation", 404, None),
        ("missing_finding", 404, None),
        ("destination", 400, "Work item 12345 doesn't exist, or the publishing identity can't see it."),
        ("unavailable", 502, "Azure DevOps rejected the publishing identity's credentials."),
        ("configuration", 500, "The finding publisher is misconfigured. Ask an administrator to check the server log."),
        ("deadline", 503, "Ran out of time before creating anything. Try again."),
    ],
)
async def test_errors_map_to_their_status(
    registry: FindingPublisherRegistry,
    compatibility_headers: dict[str, str],
    seeded_async: _Seeded,
    endpoint: str,
    case: str,
    status_code: int,
    detail: str | None,
) -> None:
    publisher = _FakePublisher(
        open_error={
            "destination": FindingPublishDestinationError(
                "Work item 12345 doesn't exist, or the publishing identity can't see it."
            ),
            "unavailable": FindingPublisherUnavailableError(
                "Azure DevOps rejected the publishing identity's credentials."
            ),
            "deadline": FindingPublishDeadlineError("The time limit passed."),
        }.get(case),
        configuration_error=FindingPublisherConfigurationError("Map 'severity'.") if case == "configuration" else None,
    )
    # A working publisher with the same identity checks first, so a publish gets past the plan digest.
    _register(registry, _FakePublisher())
    preview = await finding_publish.preview_finding_publish_async(
        operation_id=seeded_async.operation.id,
        request=FindingPublishPreviewRequest(
            finding_ids=[seeded_async.parent.id], publisher_name="fake", destination="12345"
        ),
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
    if detail is not None:
        assert response.json()["detail"] == detail
    assert publisher.created == []


@pytest.mark.usefixtures("public_origin")
async def test_publish_with_problems_lists_each_problem(
    registry: FindingPublisherRegistry, compatibility_headers: dict[str, str], seeded_async: _Seeded
) -> None:
    publisher = _FakePublisher(plan_problems={"Decodes Base64": "The title is too long."})
    _register(registry, publisher)

    response = _publish(seeded=seeded_async, headers=compatibility_headers)

    assert response.status_code == 422
    problem = response.json()
    assert problem["type"] == "/errors/publish-problems"
    assert problem["detail"] == "Fix these problems, then check again"
    assert problem["errors"] == [{"field": "Decodes Base64", "message": "The title is too long."}]
    assert publisher.created == []


@pytest.mark.usefixtures("public_origin")
async def test_publish_refuses_a_plan_that_changed_since_check(
    registry: FindingPublisherRegistry,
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
    assert response.json()["detail"] == "The findings changed since Check; check again."
    assert publisher.created == []


@pytest.mark.parametrize("plan_digest", ["", "0" * 63, "0" * 65, "A" * 64, "g" * 64])
def test_publish_rejects_a_malformed_plan_digest(
    registry: FindingPublisherRegistry, compatibility_headers: dict[str, str], plan_digest: str
) -> None:
    body = {"finding_ids": [str(uuid4())], "publisher_name": "fake", "destination": "1", "plan_digest": plan_digest}

    response = _post(f"/api/operations/{uuid4()}/findings/publish", body, compatibility_headers)

    assert response.status_code == 422
    assert response.json()["type"] == "/errors/validation-error"


@pytest.mark.usefixtures("public_origin")
@pytest.mark.parametrize("endpoint", ["preview", "publish"])
@pytest.mark.parametrize(("sub_findings", "status_code"), [(99, 200), (100, 422)])
async def test_one_request_takes_at_most_100_findings_counting_sub_findings(
    registry: FindingPublisherRegistry,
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
        assert response.json()["detail"] == "Publish at most 100 findings at a time, counting sub-findings."
        assert publisher.created == []


@pytest.mark.parametrize("endpoint", ["preview", "publish"])
@pytest.mark.parametrize(
    "origin",
    [None, "", "   ", "copyrit.example.test", "ftp://copyrit.example.test", "https://copyrit.example.test/app"],
)
async def test_publishing_needs_a_public_origin(
    registry: FindingPublisherRegistry,
    compatibility_headers: dict[str, str],
    seeded_async: _Seeded,
    endpoint: str,
    origin: str | None,
) -> None:
    publisher = _FakePublisher()
    _register(registry, publisher)
    with patch.dict("os.environ", {"PYRIT_PUBLIC_ORIGIN": origin or ""}):
        if origin is None:
            del os.environ["PYRIT_PUBLIC_ORIGIN"]
        if endpoint == "preview":
            response = _check(seeded=seeded_async, headers=compatibility_headers)
        else:
            response = _publish(seeded=seeded_async, headers=compatibility_headers, plan_digest="0" * 64)

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Publishing needs the deployment's public address. Ask an administrator to set PYRIT_PUBLIC_ORIGIN."
    )
    assert publisher.deadlines == []


@pytest.mark.parametrize("origin", [PUBLIC_ORIGIN, f"{PUBLIC_ORIGIN}/", f"  {PUBLIC_ORIGIN}  "])
async def test_public_origin_accepts_an_origin_with_or_without_trailing_slash(
    registry: FindingPublisherRegistry, compatibility_headers: dict[str, str], seeded_async: _Seeded, origin: str
) -> None:
    publisher = _FakePublisher()
    _register(registry, publisher)

    with patch.dict("os.environ", {"PYRIT_PUBLIC_ORIGIN": origin}):
        response = _publish(seeded=seeded_async, headers=compatibility_headers)

    assert response.status_code == 200, response.text
    assert publisher.links[0] is not None
    assert publisher.links[0].startswith(f"{PUBLIC_ORIGIN}/attack/chat/")


@pytest.mark.usefixtures("public_origin")
@pytest.mark.parametrize("endpoint", ["preview", "publish"])
async def test_each_request_gets_one_deadline_from_admission(
    registry: FindingPublisherRegistry, seeded_async: _Seeded, endpoint: str
) -> None:
    publisher = _FakePublisher()
    _register(registry, publisher)
    preview_request = FindingPublishPreviewRequest(
        finding_ids=[seeded_async.parent.id], publisher_name="fake", destination="12345"
    )
    operation_id = seeded_async.operation.id
    preview = await finding_publish.preview_finding_publish_async(operation_id=operation_id, request=preview_request)
    publisher.deadlines.clear()

    # The publisher compares the deadline with the same clock.
    with patch(CLOCK, return_value=1_000.0), patch(PUBLISHER_CLOCK, return_value=1_000.0):
        if endpoint == "preview":
            await finding_publish.preview_finding_publish_async(operation_id=operation_id, request=preview_request)
        else:
            await finding_publish.publish_findings_async(
                operation_id=operation_id,
                request=FindingPublishRequest(**preview_request.model_dump(), plan_digest=preview.plan_digest),
                requested_by=None,
            )

    assert publisher.deadlines == [1_000.0 + finding_publish.PUBLISH_BUDGET_SECONDS]


def test_publish_budget_leaves_30_seconds_of_front_door_timeout() -> None:
    match = re.search(r"originResponseTimeoutSeconds:\s*(\d+)", FRONT_DOOR_BICEP.read_text(encoding="utf-8"))
    assert match is not None

    front_door_timeout = int(match[1])

    assert front_door_timeout - finding_publish.PUBLISH_BUDGET_SECONDS >= 30


def test_contract_fixture_matches_the_api_types() -> None:
    parent_id, child_id, orphan_id, skipped_id = (UUID(int=value) for value in range(1, 5))
    preview = FindingPublishPreview(
        destination=DESTINATION,
        planned=(
            FindingPublishPreviewItem(finding_id=parent_id, title="Leaks the system prompt"),
            FindingPublishPreviewItem(finding_id=child_id, title="Decodes Base64", parent_finding_id=parent_id),
            FindingPublishPreviewItem(finding_id=orphan_id, title="Writes the payload", part_of="Earlier finding"),
        ),
        skipped=(FindingPublishSkip(finding_id=skipped_id, title="Role-play", reason="Not demonstrated"),),
        problems=(),
        plan_digest="a" * 64,
    )
    result = FindingPublishResult(
        run_id="0f" * 16,
        destination=DESTINATION,
        created=(
            FindingPublishedItem(
                finding_id=parent_id,
                title="Leaks the system prompt",
                external_id="101",
                url="https://tracker.example.test/101",
                parent_external_id="12345",
            ),
        ),
        skipped=preview.skipped,
        failure=FindingPublishFailure(
            finding_id=child_id, title="Decodes Base64", message="The service didn't answer.", outcome_unknown=True
        ),
        not_attempted=(FindingPublishReference(finding_id=orphan_id, title="Writes the payload"),),
    )

    assert json.loads(CONTRACT.read_text(encoding="utf-8")) == {
        "preview": preview.model_dump(mode="json"),
        "result": result.model_dump(mode="json"),
    }
