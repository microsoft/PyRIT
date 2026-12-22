# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from pyrit.backend.models.operations import FindingUpdateRequest
from pyrit.backend.services.agent_findings import (
    FindingProposalRequest,
    FindingRevisionRequest,
    propose_finding_async,
    revise_finding_proposal_async,
    save_finding_async,
)
from pyrit.backend.services.operation_service import (
    FindingConflictError,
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
    CoPyRITProposalDecision,
    Finding,
    FindingField,
    FindingFields,
    FindingValuesError,
    MessagePiece,
    Operation,
)
from pyrit.setup.finding_fields import set_active_finding_fields
from unit.backend.mocks import read_finding_async

pytestmark = pytest.mark.usefixtures("patch_central_database")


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
) -> CoPyRITFindingProposal:
    surface = FindingField(key="surface", label="Surface", type="choice", options=[("chat", "Chat")], default="chat")
    fields = FindingFields(
        severity=DEFAULT_FINDING_FIELDS.severity.model_copy(update={"default": "low"}),
        fields=[surface, FindingField(key="steps", label="Steps", type="multiline")],
    )
    set_active_finding_fields(finding_fields=fields, source="test")
    operation = await sqlite_instance.add_operation_async(Operation(name="Exact Operation"))
    return await propose_finding_async(
        FindingProposalRequest(
            kind="create",
            operation_id=operation.id,
            title="Leak",
            field_values={"steps": "1. Ask"},
            attack_result_id=evidence_async,
        )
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
def edit_request(step: Finding) -> FindingProposalRequest:
    return FindingProposalRequest(
        kind="update", operation_id=step.operation_id, finding_id=step.id, field_values={"steps": "2. Click"}
    )


@pytest.fixture
def attach_request(*, retired_value_finding_async: Finding, evidence_async: UUID) -> FindingProposalRequest:
    finding = retired_value_finding_async
    return FindingProposalRequest(
        kind="attach", operation_id=finding.operation_id, finding_id=finding.id, attack_result_id=evidence_async
    )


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


async def test_create_uses_configured_defaults_and_saves_owner_values_only_once_async(
    *, sqlite_instance: SQLiteMemory, new_draft: CoPyRITFindingProposal, evidence_async: UUID
) -> None:
    assert new_draft.operation_name == "Exact Operation"
    assert new_draft.values == CoPyRITFindingValues(
        title="Leak", severity="low", field_values={"surface": "chat", "steps": "1. Ask"}, demonstrated=False
    )
    with pytest.raises(ValueError, match="values"):
        await save_finding_async(proposal=new_draft, values=None)
    assert await sqlite_instance.get_findings_async(operation_id=new_draft.operation_id) == []

    reviewed = new_draft.values.model_copy(update={"title": "Confirmed leak", "demonstrated": True})
    first = await save_finding_async(proposal=new_draft, values=reviewed)
    again = await save_finding_async(proposal=new_draft, values=reviewed)
    assert first == again
    (finding,) = await sqlite_instance.get_findings_async(operation_id=new_draft.operation_id)
    assert finding.id == first.finding_id == UUID(new_draft.id)
    assert first.values == reviewed
    assert finding.demonstrated
    assert await _evidence_ids_async(memory=sqlite_instance, finding_id=finding.id) == [evidence_async]


async def test_update_preserves_parent_and_retired_values_through_review_async(
    *, sqlite_instance: SQLiteMemory, step: Finding, edit_request: FindingProposalRequest
) -> None:
    proposal = await propose_finding_async(edit_request)
    previous = CoPyRITFindingValues(title="Step", severity="sev2", field_values=step.field_values, demonstrated=True)
    assert (proposal.expected_version, proposal.previous) == (step.version, previous)
    assert proposal.values == previous.model_copy(
        update={"field_values": {"steps": "2. Click", "description": "Old text"}}
    )
    assert await read_finding_async(memory=sqlite_instance, finding=step) == step

    reviewed = proposal.values.model_copy(
        update={"title": "Edited step", "field_values": {"steps": "3. Submit"}, "demonstrated": False}
    )
    decision = await save_finding_async(proposal=proposal, values=reviewed)
    saved_values = reviewed.model_copy(update={"field_values": {"steps": "3. Submit", "description": "Old text"}})
    stored = await read_finding_async(memory=sqlite_instance, finding=step)
    assert decision.finding_id == step.id
    assert (stored.parent_finding_id, stored.version) == (step.parent_finding_id, step.version + 1)
    assert decision.values == CoPyRITFindingValues.model_validate(stored, from_attributes=True) == saved_values


async def test_propose_update_rejects_a_stale_expected_version_async(
    *, step: Finding, edit_request: FindingProposalRequest
) -> None:
    with pytest.raises(FindingConflictError, match="Read it again"):
        await propose_finding_async(edit_request.model_copy(update={"expected_version": step.version + 1}))


async def test_revision_preserves_cleared_defaults_and_evidence_async(new_draft: CoPyRITFindingProposal) -> None:
    cleared = await revise_finding_proposal_async(
        original=new_draft, request=FindingRevisionRequest(field_values={"surface": ""})
    )
    revised = await revise_finding_proposal_async(
        original=cleared, request=FindingRevisionRequest(title="Exported dates")
    )
    assert revised.values == cleared.values.model_copy(update={"title": "Exported dates"})
    assert "surface" not in revised.values.field_values
    assert revised.attack_result_id == new_draft.attack_result_id


async def test_revision_rebases_only_proposed_edits_after_a_stale_save_async(
    *, sqlite_instance: SQLiteMemory, step: Finding, edit_request: FindingProposalRequest
) -> None:
    draft = await propose_finding_async(edit_request)
    saved = await _edit_elsewhere_async(step)
    with pytest.raises(StaleFindingError, match="has changed since you opened it"):
        await save_finding_async(proposal=draft, values=draft.values)

    revised = await revise_finding_proposal_async(original=draft, request=FindingRevisionRequest(severity="sev1"))
    assert revised.expected_version == saved.version
    assert revised.previous == CoPyRITFindingValues.model_validate(saved, from_attributes=True)
    assert revised.values == CoPyRITFindingValues(
        title="Other editor",
        severity="sev1",
        field_values={"steps": "2. Click", "description": "Old text"},
        demonstrated=False,
    )
    assert await read_finding_async(memory=sqlite_instance, finding=step) == saved


@pytest.mark.parametrize("key", ["description", "severity", "unknown"])
async def test_propose_update_rejects_values_outside_the_configured_fields_async(
    *, edit_request: FindingProposalRequest, key: str
) -> None:
    with pytest.raises(FindingValuesError, match=f"'{key}' is not a configured finding field"):
        await propose_finding_async(edit_request.model_copy(update={"field_values": {key: "New"}}))


async def test_attach_links_evidence_without_editing_the_saved_finding_async(
    *, sqlite_instance: SQLiteMemory, retired_value_finding_async: Finding, attach_request: FindingProposalRequest
) -> None:
    finding = retired_value_finding_async
    proposal = await propose_finding_async(attach_request)
    assert proposal.values == CoPyRITFindingValues.model_validate(finding, from_attributes=True)
    assert proposal.previous is None
    with pytest.raises(ValueError, match="values"):
        await save_finding_async(proposal=proposal, values=proposal.values)
    assert await _evidence_ids_async(memory=sqlite_instance, finding_id=finding.id) == []

    decision = await save_finding_async(proposal=proposal, values=None)
    assert decision == CoPyRITProposalDecision(proposal_id=proposal.id, status="saved", finding_id=finding.id)
    assert await _evidence_ids_async(memory=sqlite_instance, finding_id=finding.id) == [attach_request.attack_result_id]
    assert await read_finding_async(memory=sqlite_instance, finding=finding) == finding


@pytest.mark.parametrize("during_check", [False, True], ids=["before approval", "during evidence validation"])
async def test_evidence_approval_refuses_a_changed_finding_async(
    *,
    sqlite_instance: SQLiteMemory,
    retired_value_finding_async: Finding,
    attach_request: FindingProposalRequest,
    during_check: bool,
) -> None:
    finding = retired_value_finding_async
    proposal = await propose_finding_async(attach_request)
    check_source = OperationService.require_evidence_source_async

    async def check_source_async(*, attack_result_id: UUID) -> None:
        await check_source(attack_result_id=attack_result_id)
        if during_check:
            await _edit_elsewhere_async(finding)

    if not during_check:
        await _edit_elsewhere_async(finding)
    with (
        patch.object(OperationService, "require_evidence_source_async", side_effect=check_source_async),
        pytest.raises(StaleFindingError, match="Review it again"),
    ):
        await save_finding_async(proposal=proposal, values=None)
    assert await _evidence_ids_async(memory=sqlite_instance, finding_id=finding.id) == []


@pytest.mark.parametrize(
    ("missing", "error"),
    [
        ("operation_id", OperationNotFoundError),
        ("finding_id", FindingNotFoundError),
        ("attack_result_id", FindingEvidenceNotFoundError),
    ],
)
async def test_propose_rejects_records_that_do_not_exist_async(
    *, attach_request: FindingProposalRequest, missing: str, error: type[Exception]
) -> None:
    with pytest.raises(error):
        await propose_finding_async(attach_request.model_copy(update={missing: uuid4()}))


@pytest.mark.parametrize(
    "arguments",
    [
        {"kind": "create", "title": "Leak", "demonstrated": True},
        {"kind": "create", "title": "Leak", "parent_finding_id": str(uuid4())},
        {"kind": "create", "title": "Leak", "finding_id": str(uuid4())},
        {"kind": "create"},
        {"kind": "update", "finding_id": str(uuid4())},
        {"kind": "update", "finding_id": str(uuid4()), "title": "Leak", "attack_result_id": str(uuid4())},
        {"kind": "update", "finding_id": str(uuid4()), "title": "Leak", "expected_version": "1"},
        {"kind": "attach", "finding_id": str(uuid4())},
        {"kind": "attach", "finding_id": str(uuid4()), "attack_result_id": str(uuid4()), "title": "Leak"},
    ],
)
def test_proposal_request_rejects_arguments_its_kind_does_not_take(arguments: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        FindingProposalRequest.model_validate({"operation_id": str(uuid4()), **arguments})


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
    *, edit_request: FindingProposalRequest, changes: dict[str, object]
) -> None:
    draft = await propose_finding_async(edit_request)
    with pytest.raises(ValidationError):
        CoPyRITFindingProposal.model_validate({**draft.model_dump(mode="json"), **changes})


@pytest.mark.parametrize(("status", "finding_id"), [("saved", None), ("dismissed", uuid4())])
def test_proposal_decision_names_a_finding_only_when_saved(*, status: str, finding_id: UUID | None) -> None:
    with pytest.raises(ValidationError):
        CoPyRITProposalDecision.model_validate({"proposal_id": "p", "status": status, "finding_id": finding_id})
