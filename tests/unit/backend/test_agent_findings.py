# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from pyrit.backend.main import app
from pyrit.backend.models.operations import FindingUpdateRequest
from pyrit.backend.rest_tools import RestToolset
from pyrit.backend.services.agent_findings import (
    FINDING_OPERATIONS,
    finding_receipt,
    finding_tool_parameters,
    prepare_finding_async,
    reviewed_finding_arguments,
)
from pyrit.backend.services.operation_service import (
    FindingEvidenceNotFoundError,
    FindingNotFoundError,
    OperationNotFoundError,
    OperationService,
    StaleFindingError,
)
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    DEFAULT_FINDING_FIELDS,
    AttackOutcome,
    AttackResult,
    CoPyRITFindingProposal,
    CoPyRITFindingValues,
    Finding,
    FindingField,
    FindingFields,
    FindingValuesError,
    MessagePiece,
    Operation,
)
from pyrit.setup.finding_fields import get_active_finding_fields, reset_active_finding_fields, set_active_finding_fields
from unit.backend.mocks import read_finding_async

pytestmark = pytest.mark.usefixtures("patch_central_database")

CREATE, UPDATE, ATTACH = "create_operation_finding", "update_operation_finding", "attach_finding_evidence"
STALE_FINDING = "/errors/stale-finding"

Prepared = tuple[dict[str, Any], CoPyRITFindingProposal]


@pytest.fixture
def toolset() -> Iterator[RestToolset]:
    """The finding REST operations, called in-process as an owner's approval sends them."""
    with patch.object(RestToolset, "OPERATIONS", dict.fromkeys(FINDING_OPERATIONS, False)):
        yield RestToolset(app=app)


@pytest.fixture
async def evidence_async(sqlite_instance: SQLiteMemory) -> UUID:
    """A saved attack that a scorer judged successful, with a saved message."""
    attack = AttackResult(conversation_id="evidence", objective="Evidence", outcome=AttackOutcome.SUCCESS)
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack])
    await sqlite_instance.add_message_to_memory_async(
        request=MessagePiece(role="user", original_value="Hi", conversation_id="evidence").to_message()
    )
    return UUID(attack.attack_result_id)


@pytest.fixture(name="new_draft")
async def create_draft_async(
    *, sqlite_instance: SQLiteMemory, reset_finding_fields: None, evidence_async: UUID
) -> Prepared:
    surface = FindingField(key="surface", label="Surface", type="choice", options=[("chat", "Chat")], default="chat")
    fields = FindingFields(
        severity=DEFAULT_FINDING_FIELDS.severity.model_copy(update={"default": "low"}),
        fields=[surface, FindingField(key="steps", label="Steps", type="multiline")],
    )
    set_active_finding_fields(finding_fields=fields, source="test")
    operation = await sqlite_instance.add_operation_async(Operation(name="Exact Operation"))
    body = {"title": "Leak", "field_values": {"steps": "1. Ask"}, "attack_result_id": str(evidence_async)}
    return await prepare_finding_async(
        operation=CREATE, arguments={"operation_id": str(operation.id), "body": body}, proposal_id=uuid4()
    )


@pytest.fixture(name="step")
async def sub_finding_async(*, sqlite_instance: SQLiteMemory, retired_value_finding_async: Finding) -> Finding:
    """A demonstrated sub-finding with a ``description`` value that Contoso's fields don't use."""
    parent = retired_value_finding_async
    return await sqlite_instance.add_finding_async(
        finding=Finding(
            operation_id=parent.operation_id,
            parent_finding_id=parent.id,
            title="Step",
            severity="sev2",
            field_values=parent.field_values,
        )
    )


@pytest.fixture
def edit_arguments(step: Finding) -> dict[str, Any]:
    return {
        "operation_id": str(step.operation_id),
        "finding_id": str(step.id),
        "body": {"field_values": {"steps": "2. Click"}},
    }


@pytest.fixture
def attach_arguments(*, retired_value_finding_async: Finding, evidence_async: UUID) -> dict[str, Any]:
    finding = retired_value_finding_async
    return {
        "operation_id": str(finding.operation_id),
        "finding_id": str(finding.id),
        "body": {"attack_result_id": str(evidence_async)},
    }


async def _send_async(*, toolset: RestToolset, operation: str, arguments: dict[str, Any]) -> tuple[Any, bool]:
    text, failed = await toolset.call_async(name=operation, arguments=arguments, authorization=None)
    return json.loads(text), failed


async def _edit_elsewhere_async(finding: Finding) -> Finding:
    return await OperationService().update_finding_async(
        operation_id=finding.operation_id,
        finding_id=finding.id,
        request=FindingUpdateRequest(
            expected_version=finding.version,
            parent_finding_id=finding.parent_finding_id,
            title="Other editor",
            severity=finding.severity,
            field_values={"steps": "1. Open"},
            demonstrated=False,
        ),
    )


async def _evidence_ids_async(*, memory: SQLiteMemory, finding_id: UUID) -> list[UUID]:
    evidence = await memory.get_finding_evidence_async(finding_id=finding_id, limit=10, offset=0)
    return [item.attack_result_id for item in evidence]


async def test_create_uses_configured_defaults_and_saves_reviewed_values_only_once_async(
    *, sqlite_instance: SQLiteMemory, toolset: RestToolset, new_draft: Prepared, evidence_async: UUID
) -> None:
    arguments, proposal = new_draft
    assert proposal.operation_name == "Exact Operation"
    assert proposal.values == CoPyRITFindingValues(
        title="Leak", severity="low", field_values={"surface": "chat", "steps": "1. Ask"}, demonstrated=False
    )
    assert reviewed_finding_arguments(proposal=proposal, arguments=arguments, values=None) == arguments
    assert await sqlite_instance.get_findings_async(operation_id=proposal.operation_id) == []

    reviewed = proposal.values.model_copy(update={"title": "Confirmed leak", "demonstrated": True})
    approved = reviewed_finding_arguments(proposal=proposal, arguments=arguments, values=reviewed)
    first, failed = await _send_async(toolset=toolset, operation=CREATE, arguments=approved)
    again, _ = await _send_async(toolset=toolset, operation=CREATE, arguments=approved)
    assert not failed
    assert first == again
    (finding,) = await sqlite_instance.get_findings_async(operation_id=proposal.operation_id)
    assert finding.id == UUID(first["id"]) == UUID(proposal.id)
    assert CoPyRITFindingValues.model_validate(finding, from_attributes=True) == reviewed
    assert await _evidence_ids_async(memory=sqlite_instance, finding_id=finding.id) == [evidence_async]


@pytest.mark.parametrize("changes", [{"title": " "}, {"field_values": {"unknown": "Value"}}])
async def test_reviewed_values_are_checked_before_sending_async(
    *, new_draft: Prepared, changes: dict[str, object]
) -> None:
    arguments, proposal = new_draft
    with pytest.raises(FindingValuesError):
        reviewed_finding_arguments(
            proposal=proposal, arguments=arguments, values=proposal.values.model_copy(update=changes)
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"operation_id": str(uuid4())},
        {"finding_id": str(uuid4())},
        {"body": {"id": str(uuid4())}},
        {"body": {"parent_finding_id": str(uuid4())}},
        {"body": {"attack_result_id": None}},
    ],
)
async def test_reviewed_values_never_change_where_a_proposal_saves_async(
    *, new_draft: Prepared, changes: dict[str, Any]
) -> None:
    arguments, proposal = new_draft
    tampered = {**arguments, **changes, "body": {**arguments["body"], **changes.get("body", {})}}
    with pytest.raises(ValueError):
        reviewed_finding_arguments(proposal=proposal, arguments=tampered, values=proposal.values)


async def test_update_preserves_parent_and_retired_values_through_review_async(
    *, sqlite_instance: SQLiteMemory, toolset: RestToolset, step: Finding, edit_arguments: dict[str, Any]
) -> None:
    arguments, proposal = await prepare_finding_async(operation=UPDATE, arguments=edit_arguments, proposal_id=uuid4())
    previous = CoPyRITFindingValues(title="Step", severity="sev2", field_values=step.field_values, demonstrated=True)
    assert (proposal.expected_version, proposal.previous) == (step.version, previous)
    assert proposal.values == previous.model_copy(
        update={"field_values": {"steps": "2. Click", "description": "Old text"}}
    )
    assert await read_finding_async(memory=sqlite_instance, finding=step) == step
    stale = {**arguments, "body": {**arguments["body"], "expected_version": step.version + 1}}
    with pytest.raises(ValueError):
        reviewed_finding_arguments(proposal=proposal, arguments=stale, values=None)

    reviewed = proposal.values.model_copy(
        update={"title": "Edited step", "field_values": {"steps": "3. Submit"}, "demonstrated": False}
    )
    approved = reviewed_finding_arguments(proposal=proposal, arguments=arguments, values=reviewed)
    _, failed = await _send_async(toolset=toolset, operation=UPDATE, arguments=approved)
    stored = await read_finding_async(memory=sqlite_instance, finding=step)
    assert not failed
    assert (stored.parent_finding_id, stored.version) == (step.parent_finding_id, step.version + 1)
    assert CoPyRITFindingValues.model_validate(stored, from_attributes=True) == reviewed.model_copy(
        update={"field_values": {"steps": "3. Submit", "description": "Old text"}}
    )


async def test_prepare_update_rejects_a_stale_expected_version_async(
    *, step: Finding, edit_arguments: dict[str, Any]
) -> None:
    stale = {**edit_arguments, "body": {**edit_arguments["body"], "expected_version": step.version + 1}}
    with pytest.raises(StaleFindingError):
        await prepare_finding_async(operation=UPDATE, arguments=stale, proposal_id=uuid4())


async def test_revision_preserves_cleared_defaults_and_evidence_async(new_draft: Prepared) -> None:
    _, draft = new_draft
    _, cleared = await prepare_finding_async(
        operation=CREATE, arguments={"body": {"field_values": {"surface": ""}}}, proposal_id=uuid4(), original=draft
    )
    arguments, revised = await prepare_finding_async(
        operation=CREATE, arguments={"body": {"title": "Exported dates"}}, proposal_id=uuid4(), original=cleared
    )
    assert revised.values == cleared.values.model_copy(update={"title": "Exported dates"})
    assert "surface" not in revised.values.field_values
    assert revised.attack_result_id == draft.attack_result_id
    assert arguments["body"]["id"] == revised.id


async def test_revision_removes_evidence_set_to_null_async(new_draft: Prepared) -> None:
    _, draft = new_draft
    arguments, revised = await prepare_finding_async(
        operation=CREATE, arguments={"body": {"attack_result_id": None}}, proposal_id=uuid4(), original=draft
    )
    assert draft.attack_result_id is not None
    assert revised.attack_result_id is None
    assert "attack_result_id" not in arguments["body"]


@pytest.fixture
def steps_removed(new_draft: Prepared) -> Prepared:
    """The new draft after its Steps field was removed from the configured fields."""
    fields = get_active_finding_fields()
    kept = [field for field in fields.fields if field.key != "steps"]
    reset_active_finding_fields()
    set_active_finding_fields(finding_fields=FindingFields(severity=fields.severity, fields=kept), source="test")
    return new_draft


async def test_save_leaves_out_a_field_removed_since_the_proposal_async(
    *, toolset: RestToolset, steps_removed: Prepared
) -> None:
    arguments, draft = steps_removed
    approved = reviewed_finding_arguments(proposal=draft, arguments=arguments, values=draft.values)
    saved, failed = await _send_async(toolset=toolset, operation=CREATE, arguments=approved)
    assert not failed
    assert saved["field_values"] == {"surface": "chat"}


async def test_revision_leaves_out_a_field_removed_since_the_proposal_async(steps_removed: Prepared) -> None:
    _, draft = steps_removed
    _, revised = await prepare_finding_async(
        operation=CREATE, arguments={"body": {"title": "Exported dates"}}, proposal_id=uuid4(), original=draft
    )
    assert revised.values == draft.values.model_copy(
        update={"title": "Exported dates", "field_values": {"surface": "chat"}}
    )


async def test_revision_rebases_only_proposed_edits_after_a_stale_save_async(
    *, sqlite_instance: SQLiteMemory, toolset: RestToolset, step: Finding, edit_arguments: dict[str, Any]
) -> None:
    arguments, draft = await prepare_finding_async(operation=UPDATE, arguments=edit_arguments, proposal_id=uuid4())
    saved = await _edit_elsewhere_async(step)
    approved = reviewed_finding_arguments(proposal=draft, arguments=arguments, values=None)
    refused, failed = await _send_async(toolset=toolset, operation=UPDATE, arguments=approved)
    assert failed
    assert (refused["status"], refused["error"]["type"]) == (409, STALE_FINDING)

    _, revised = await prepare_finding_async(
        operation=UPDATE, arguments={"body": {"severity": "sev1"}}, proposal_id=uuid4(), original=draft
    )
    assert revised.expected_version == saved.version
    assert revised.previous == CoPyRITFindingValues.model_validate(saved, from_attributes=True)
    assert revised.values == CoPyRITFindingValues(
        title="Other editor",
        severity="sev1",
        field_values={"steps": "2. Click", "description": "Old text"},
        demonstrated=False,
    )
    assert await read_finding_async(memory=sqlite_instance, finding=step) == saved


@pytest.mark.parametrize(
    ("operation", "arguments"),
    [
        (UPDATE, {"operation_id": str(uuid4()), "body": {"title": "Moved"}}),
        (UPDATE, {"finding_id": str(uuid4()), "body": {"title": "Moved"}}),
        (UPDATE, {"body": {"field_values": {"steps": "2. Click"}}}),
        (CREATE, {"body": {"title": "Another kind"}}),
    ],
    ids=["another operation", "another finding", "no change", "another kind"],
)
async def test_revision_keeps_its_destination_and_must_change_something_async(
    *, edit_arguments: dict[str, Any], operation: str, arguments: dict[str, Any]
) -> None:
    _, draft = await prepare_finding_async(operation=UPDATE, arguments=edit_arguments, proposal_id=uuid4())
    with pytest.raises(ValueError):
        await prepare_finding_async(operation=operation, arguments=arguments, proposal_id=uuid4(), original=draft)


@pytest.mark.parametrize("key", ["description", "severity", "unknown"])
async def test_prepare_update_rejects_values_outside_the_configured_fields_async(
    *, edit_arguments: dict[str, Any], key: str
) -> None:
    with pytest.raises(FindingValuesError):
        await prepare_finding_async(
            operation=UPDATE, arguments={**edit_arguments, "body": {"field_values": {key: "New"}}}, proposal_id=uuid4()
        )


async def test_attach_links_evidence_without_editing_the_saved_finding_async(
    *,
    sqlite_instance: SQLiteMemory,
    toolset: RestToolset,
    retired_value_finding_async: Finding,
    attach_arguments: dict[str, Any],
    evidence_async: UUID,
) -> None:
    finding = retired_value_finding_async
    arguments, proposal = await prepare_finding_async(operation=ATTACH, arguments=attach_arguments, proposal_id=uuid4())
    assert proposal.values == CoPyRITFindingValues.model_validate(finding, from_attributes=True)
    assert (proposal.expected_version, proposal.previous) == (finding.version, None)
    with pytest.raises(FindingValuesError):
        reviewed_finding_arguments(proposal=proposal, arguments=arguments, values=proposal.values)
    assert await _evidence_ids_async(memory=sqlite_instance, finding_id=finding.id) == []

    approved = reviewed_finding_arguments(proposal=proposal, arguments=arguments, values=None)
    linked, failed = await _send_async(toolset=toolset, operation=ATTACH, arguments=approved)
    assert not failed
    assert linked["created"] is True
    assert finding_receipt(operation=ATTACH, arguments=approved, response=linked) == {"finding_id": str(finding.id)}
    assert await _evidence_ids_async(memory=sqlite_instance, finding_id=finding.id) == [evidence_async]
    assert await read_finding_async(memory=sqlite_instance, finding=finding) == finding


@pytest.mark.parametrize("during_check", [False, True], ids=["before approval", "during evidence validation"])
async def test_evidence_approval_refuses_a_changed_finding_async(
    *,
    sqlite_instance: SQLiteMemory,
    toolset: RestToolset,
    retired_value_finding_async: Finding,
    attach_arguments: dict[str, Any],
    during_check: bool,
) -> None:
    finding = retired_value_finding_async
    arguments, proposal = await prepare_finding_async(operation=ATTACH, arguments=attach_arguments, proposal_id=uuid4())
    approved = reviewed_finding_arguments(proposal=proposal, arguments=arguments, values=None)
    check_source = OperationService.require_evidence_source_async

    async def check_source_async(*, attack_result_id: UUID) -> None:
        await check_source(attack_result_id=attack_result_id)
        if during_check:
            await _edit_elsewhere_async(finding)

    if not during_check:
        await _edit_elsewhere_async(finding)
    with patch.object(OperationService, "require_evidence_source_async", side_effect=check_source_async):
        refused, failed = await _send_async(toolset=toolset, operation=ATTACH, arguments=approved)
    assert failed
    assert (refused["status"], refused["error"]["type"]) == (409, STALE_FINDING)
    assert await _evidence_ids_async(memory=sqlite_instance, finding_id=finding.id) == []


@pytest.mark.parametrize(
    ("missing", "error"),
    [
        ("operation_id", OperationNotFoundError),
        ("finding_id", FindingNotFoundError),
        ("attack_result_id", FindingEvidenceNotFoundError),
    ],
)
async def test_prepare_rejects_records_that_do_not_exist_async(
    *, attach_arguments: dict[str, Any], missing: str, error: type[Exception]
) -> None:
    changed = {missing: str(uuid4())}
    arguments = {**attach_arguments, "body": changed} if missing == "attack_result_id" else attach_arguments | changed
    with pytest.raises(error):
        await prepare_finding_async(operation=ATTACH, arguments=arguments, proposal_id=uuid4())


@pytest.mark.parametrize(
    ("operation", "arguments"),
    [
        (CREATE, {"body": {"title": "Leak", "demonstrated": True}}),
        (CREATE, {"body": {"title": "Leak", "parent_finding_id": str(uuid4())}}),
        (CREATE, {"body": {"title": "Leak", "id": str(uuid4())}}),
        (CREATE, {"body": {"title": "Leak", "expected_version": 1}}),
        (CREATE, {"finding_id": str(uuid4()), "body": {"title": "Leak"}}),
        (CREATE, {"operation_id": None, "body": {"title": "Leak"}}),
        (CREATE, {"body": {"title": "Leak"}, "response_fields": ["id"]}),
        (CREATE, {"body": {}}),
        (UPDATE, {"body": {"title": "Leak"}}),
        (UPDATE, {"finding_id": str(uuid4()), "body": {}}),
        (UPDATE, {"finding_id": str(uuid4()), "body": {"title": "Leak", "attack_result_id": str(uuid4())}}),
        (UPDATE, {"finding_id": str(uuid4()), "body": {"title": "Leak", "expected_version": "1"}}),
        (ATTACH, {"finding_id": str(uuid4()), "body": {}}),
        (ATTACH, {"finding_id": str(uuid4()), "body": {"attack_result_id": str(uuid4()), "title": "Leak"}}),
        ("delete_operation_finding", {"finding_id": str(uuid4()), "body": {}}),
    ],
)
async def test_prepare_rejects_arguments_its_operation_does_not_take_async(
    *, operation: str, arguments: dict[str, Any]
) -> None:
    with pytest.raises(ValueError):
        await prepare_finding_async(
            operation=operation, arguments={"operation_id": str(uuid4()), **arguments}, proposal_id=uuid4()
        )


def test_tool_parameters_offer_only_what_the_agent_may_set(toolset: RestToolset) -> None:
    schemas = {operation.name: finding_tool_parameters(operation) for operation in toolset.operations}

    assert {name: list(schema["properties"]) for name, schema in schemas.items()} == {
        CREATE: ["operation_id", "body"],
        UPDATE: ["operation_id", "finding_id", "body"],
        ATTACH: ["operation_id", "finding_id", "body"],
    }
    assert {name: set(schema["properties"]["body"]["properties"]) for name, schema in schemas.items()} == {
        CREATE: {"title", "severity", "field_values", "attack_result_id"},
        UPDATE: {"title", "severity", "field_values", "expected_version"},
        ATTACH: {"attack_result_id", "expected_version"},
    }
    assert "$ref" not in json.dumps(schemas)


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "not-a-uuid"},
        {"kind": "create", "previous": None},
        {"attack_result_id": str(uuid4())},
        {"kind": "attach", "previous": None},
    ],
)
async def test_finding_proposal_rejects_a_shape_its_kind_does_not_allow_async(
    *, edit_arguments: dict[str, Any], changes: dict[str, object]
) -> None:
    _, draft = await prepare_finding_async(operation=UPDATE, arguments=edit_arguments, proposal_id=uuid4())
    with pytest.raises(ValidationError):
        CoPyRITFindingProposal.model_validate({**draft.model_dump(mode="json"), **changes})
