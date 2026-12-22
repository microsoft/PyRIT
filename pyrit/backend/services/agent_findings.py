# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Draft findings without writing to Operations. Only an owner's approval saves the reviewed values."""

from typing import ClassVar, Literal, Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pyrit.backend.models.common import MAX_ITEMS, IdentifierStr, TextStr
from pyrit.backend.models.operations import FindingCreateRequest, FindingEvidenceCreateRequest, FindingUpdateRequest
from pyrit.backend.services.operation_service import FindingConflictError, OperationService
from pyrit.models import (
    CoPyRITFindingProposal,
    CoPyRITFindingValues,
    CoPyRITProposalDecision,
    Finding,
    FindingCreate,
    FindingValuesError,
)
from pyrit.setup.finding_fields import get_active_finding_fields


class FindingProposalRequest(BaseModel):
    """
    Draft a finding record for the operator to review; nothing is saved until they do. ``create`` drafts a new
    top-level finding, ``update`` changes only the given values of a saved finding, and ``attach`` links a saved
    attack result to a saved finding as evidence. Field values use the configured field keys; an empty value clears
    a field. Only the operator marks a finding demonstrated.
    """

    model_config = ConfigDict(extra="forbid")

    _VALUE_ARGUMENTS: ClassVar[frozenset[str]] = frozenset({"title", "severity", "field_values"})
    # Required and forbidden arguments, respectively.
    _KIND_ARGUMENTS: ClassVar[dict[str, tuple[frozenset[str], frozenset[str]]]] = {
        "create": (frozenset({"title"}), frozenset({"finding_id", "expected_version"})),
        "update": (frozenset({"finding_id"}), frozenset({"attack_result_id"})),
        "attach": (frozenset({"finding_id", "attack_result_id"}), _VALUE_ARGUMENTS | {"expected_version"}),
    }

    kind: Literal["create", "update", "attach"]
    operation_id: UUID = Field(..., description="The operation that holds the finding")
    finding_id: UUID | None = Field(None, description="For update and attach, the saved finding")
    expected_version: int | None = Field(
        None, ge=1, strict=True, description="For update, the finding's version when read; a stale one is refused"
    )
    title: TextStr | None = None
    severity: TextStr | None = Field(None, description="A severity option key; create defaults to the configured one")
    field_values: dict[IdentifierStr, TextStr] | None = Field(
        None, max_length=MAX_ITEMS, description="Values by configured field key; create starts from field defaults"
    )
    attack_result_id: UUID | None = Field(
        None, description="A saved attack result to link as evidence: optional for create, required for attach"
    )

    @model_validator(mode="after")
    def _check_kind(self) -> Self:
        required, forbidden = self._KIND_ARGUMENTS[self.kind]
        given = {name for name in type(self).model_fields if getattr(self, name) is not None}
        if missing := sorted(required - given):
            raise ValueError(f"A {self.kind} proposal needs {', '.join(missing)}.")
        if extra := sorted(forbidden & given):
            raise ValueError(f"A {self.kind} proposal can't set {', '.join(extra)}.")
        if self.kind == "update" and given.isdisjoint(self._VALUE_ARGUMENTS):
            raise ValueError("An update proposal needs a title, severity, or field values to change.")
        return self


class FindingRevisionRequest(BaseModel):
    """Changes to one pending draft. Omitted values carry forward. An empty field value clears that field."""

    model_config = ConfigDict(extra="forbid")

    proposal_id: UUID | None = Field(None, description="The draft's proposal ID, required when several are pending")
    title: TextStr | None = None
    severity: TextStr | None = Field(None, description="The configured severity key")
    field_values: dict[IdentifierStr, TextStr] = Field(default_factory=dict, max_length=MAX_ITEMS)
    attack_result_id: UUID | None = Field(None, description="Replacement evidence for a new finding or evidence link")


async def revise_finding_proposal_async(
    *, original: CoPyRITFindingProposal, request: FindingRevisionRequest
) -> CoPyRITFindingProposal:
    """
    Draft a replacement without changing the original's destination or saving a finding.

    Returns:
        CoPyRITFindingProposal: A validated replacement linked to the selected proposal.

    Raises:
        ValueError: If the draft is unavailable, unchanged, or the requested change is invalid.
    """
    if not original.pending or (request.proposal_id is not None and str(request.proposal_id) != original.id):
        raise ValueError("That proposal is not pending in this conversation. Ask which draft to revise.")

    if original.kind == "attach":
        if request.title is not None or request.severity is not None or request.field_values:
            raise ValueError("An evidence attachment can only change the evidence reference.")
        draft = FindingProposalRequest(
            kind="attach",
            operation_id=original.operation_id,
            finding_id=original.finding_id,
            attack_result_id=request.attack_result_id or original.attack_result_id,
        )
    else:
        draft = _revised_values(original=original, changes=request)
    replacement = await propose_finding_async(draft)
    if (
        replacement.values == original.values
        and replacement.attack_result_id == original.attack_result_id
        and replacement.expected_version == original.expected_version
    ):
        raise ValueError("The requested values are already in the draft. No replacement was created.")
    return replacement.model_copy(update={"revises_proposal_id": UUID(original.id)})


def _revised_values(*, original: CoPyRITFindingProposal, changes: FindingRevisionRequest) -> FindingProposalRequest:
    # Carry only the draft's edits over a fresh read of a saved finding. Replaying the entire
    # old snapshot would silently revert unrelated edits by another operator.
    values, before = original.values, original.previous
    previous = before.field_values if before else _field_defaults()
    edits = {
        key: values.field_values.get(key, "")
        for key in previous | values.field_values
        if previous.get(key) != values.field_values.get(key)
    }
    title = values.title if before is None or values.title != before.title else None
    severity = values.severity if before is None or values.severity != before.severity else None
    return FindingProposalRequest(
        kind=original.kind,
        operation_id=original.operation_id,
        finding_id=original.finding_id,
        title=changes.title if changes.title is not None else title,
        severity=changes.severity if changes.severity is not None else severity,
        field_values={**edits, **changes.field_values},
        attack_result_id=changes.attack_result_id or original.attack_result_id,
    )


async def propose_finding_async(request: FindingProposalRequest) -> CoPyRITFindingProposal:
    """
    Validate a draft against the current operation, finding fields and evidence without saving it.

    Args:
        request (FindingProposalRequest): The agent's arguments.

    Returns:
        CoPyRITFindingProposal: The draft and, for an edit, the values it would replace.

    Raises:
        LookupError: If the operation, finding or evidence is missing.
        ValueError: If the version is stale or a field is invalid.
    """
    service = OperationService()
    operation = await service.get_async(request.operation_id)
    configured = get_active_finding_fields().field_keys
    for key in request.field_values or {}:
        if key not in configured:
            raise FindingValuesError(f"{key!r} is not a configured finding field.")
    stored = None
    if request.finding_id is not None:
        stored = await service.require_finding_async(operation_id=operation.id, finding_id=request.finding_id)
    if request.attack_result_id is not None:
        await service.require_evidence_source_async(attack_result_id=request.attack_result_id)
    previous = None
    if stored is None:
        draft = _draft_create(request)
    elif request.kind == "update":
        draft = _draft_update(request=request, stored=stored)
        previous = CoPyRITFindingValues.model_validate(stored, from_attributes=True)
    else:
        draft = stored
    return CoPyRITFindingProposal(
        id=str(uuid4()),
        kind=request.kind,
        operation_id=operation.id,
        operation_name=operation.name,
        finding_id=request.finding_id,
        expected_version=stored.version if stored else None,
        attack_result_id=request.attack_result_id,
        values=CoPyRITFindingValues.model_validate(draft, from_attributes=True),
        previous=previous,
    )


async def save_finding_async(
    *, proposal: CoPyRITFindingProposal, values: CoPyRITFindingValues | None
) -> CoPyRITProposalDecision:
    """
    Save the owner's reviewed values. Reuse the proposal ID so retrying a create cannot duplicate it.

    Args:
        proposal (CoPyRITFindingProposal): The recorded proposal.
        values (CoPyRITFindingValues | None): The owner's reviewed values for a create or update; None for attach.

    Returns:
        CoPyRITProposalDecision: The finding ID and any values saved.

    Raises:
        LookupError: If the operation, finding or evidence is missing.
        ValueError: If the values are invalid or the proposal conflicts with the saved finding.
    """
    service = OperationService()
    operation_id, finding_id = proposal.operation_id, proposal.finding_id
    if proposal.kind == "attach":
        if values is not None:
            raise ValueError("An attach proposal only links evidence, so it saves no values.")
        assert finding_id is not None and proposal.attack_result_id is not None
        await service.attach_finding_evidence_async(
            operation_id=operation_id,
            finding_id=finding_id,
            expected_version=proposal.expected_version,
            request=FindingEvidenceCreateRequest(attack_result_id=proposal.attack_result_id),
        )
        return CoPyRITProposalDecision(proposal_id=proposal.id, status="saved", finding_id=finding_id)
    if values is None:
        raise ValueError(f"Saving a {proposal.kind} proposal needs the owner's reviewed values.")
    if proposal.kind == "create":
        create = FindingCreateRequest(
            id=UUID(proposal.id), attack_result_id=proposal.attack_result_id, **values.model_dump()
        )
        saved = await service.create_finding_async(operation_id=operation_id, request=create)
    else:
        assert finding_id is not None and proposal.expected_version is not None
        stored = await service.require_finding_async(operation_id=operation_id, finding_id=finding_id)
        edit = FindingUpdateRequest(
            expected_version=proposal.expected_version,
            parent_finding_id=stored.parent_finding_id,
            **values.model_dump(),
        )
        saved = await service.update_finding_async(operation_id=operation_id, finding_id=finding_id, request=edit)
    return CoPyRITProposalDecision(
        proposal_id=proposal.id,
        status="saved",
        finding_id=saved.id,
        values=CoPyRITFindingValues.model_validate(saved, from_attributes=True),
    )


def _field_defaults() -> dict[str, str]:
    return {field.key: field.default for field in get_active_finding_fields().fields if field.default is not None}


def _draft_create(request: FindingProposalRequest) -> FindingCreate:
    fields = get_active_finding_fields()
    severity = request.severity if request.severity is not None else fields.severity.default
    if severity is None:
        raise FindingValuesError(f"{fields.severity.label} is required.")
    draft = FindingCreateRequest(
        title=request.title or "",
        severity=severity,
        field_values={**_field_defaults(), **(request.field_values or {})},
        demonstrated=False,
    )
    fields.check_values(severity=draft.severity, field_values=draft.field_values)
    return draft


def _draft_update(*, request: FindingProposalRequest, stored: Finding) -> FindingCreate:
    if request.expected_version not in (None, stored.version):
        raise FindingConflictError(
            f"Finding '{stored.id}' is at version {stored.version}, not {request.expected_version}. "
            "Read it again before proposing changes."
        )
    edit = FindingUpdateRequest(
        expected_version=stored.version,
        title=request.title if request.title is not None else stored.title,
        severity=request.severity if request.severity is not None else stored.severity,
        field_values={**stored.field_values, **(request.field_values or {})},
        parent_finding_id=stored.parent_finding_id,
        demonstrated=stored.demonstrated,
    )
    return get_active_finding_fields().apply_edit(stored=stored, edit=edit)
