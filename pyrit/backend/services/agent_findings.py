# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Prepare the agent's calls to the finding REST operations for the owner to review. Preparing reads Operations but
never writes to them; only the owner's approval sends the prepared arguments to the REST operation.
"""

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pyrit.backend.models.common import MAX_ITEMS, IdentifierStr, TextStr
from pyrit.backend.models.operations import (
    FindingCreateRequest,
    FindingEvidenceAttachResponse,
    FindingEvidenceCreateRequest,
    FindingUpdateRequest,
)
from pyrit.backend.rest_tools import RestOperation
from pyrit.backend.services.operation_service import OperationService, StaleFindingError
from pyrit.models import CoPyRITFindingProposal, CoPyRITFindingValues, Finding, FindingCreate, FindingValuesError
from pyrit.setup.finding_fields import get_active_finding_fields

FindingKind = Literal["create", "update", "attach"]

# The REST operations the agent can propose a finding change with, and the kind of change each makes.
FINDING_OPERATIONS: dict[str, FindingKind] = {
    "create_operation_finding": "create",
    "update_operation_finding": "update",
    "attach_finding_evidence": "attach",
}

# The body fields the agent may set. The server sets IDs, versions, parents and demonstrated itself.
_AGENT_FIELDS: dict[FindingKind, tuple[str, ...]] = {
    "create": ("title", "severity", "field_values", "attack_result_id"),
    "update": ("title", "severity", "field_values", "expected_version"),
    "attach": ("attack_result_id", "expected_version"),
}

# A new proposal sets at least one of these; a revision carries the rest forward.
_NEW_PROPOSAL_NEEDS: dict[FindingKind, tuple[str, ...]] = {
    "create": ("title",),
    "update": ("title", "severity", "field_values"),
    "attach": ("attack_result_id",),
}

_BODY_GUIDES: dict[FindingKind, str] = {
    "create": (
        "A new top-level finding, which needs a title. severity is a severity option key and defaults to the "
        "configured one. field_values use the configured field keys and start from their defaults. "
        "attack_result_id optionally links a saved attack result as evidence; in a revision, null removes it."
    ),
    "update": (
        "Only the values to change in the saved finding: omitted values stay as saved, and an empty field value "
        "clears that field. expected_version, if given, must be the version you read."
    ),
    "attach": (
        "The saved attack result to link to the saved finding as evidence. expected_version, if given, must be "
        "the version you read."
    ),
}

_PROPOSAL_GUIDE = (
    " Nothing is saved until the owner approves, and only the owner marks a finding demonstrated. To revise a "
    "pending proposal, pass only the changes; it keeps its operation_id and finding_id."
)


class _AgentFindingBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: TextStr | None = None
    severity: TextStr | None = None
    field_values: dict[IdentifierStr, TextStr] | None = Field(None, max_length=MAX_ITEMS)
    attack_result_id: UUID | None = None
    expected_version: int | None = Field(None, ge=1, strict=True)


class _AgentFindingArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation_id: UUID | None = None
    finding_id: UUID | None = None
    body: _AgentFindingBody


def finding_tool_parameters(operation: RestOperation) -> dict[str, Any]:
    """
    Describe what the agent may propose with a finding operation: its path parameters and the body fields the agent
    may set, taken from the operation's own schema. Every value is optional, so a revision can pass only its
    changes; ``prepare_finding_async`` checks what a new proposal needs.

    Args:
        operation (RestOperation): A finding operation named in ``FINDING_OPERATIONS``.

    Returns:
        dict[str, Any]: The JSON schema of the arguments.
    """
    kind = FINDING_OPERATIONS[operation.name]
    properties = operation.input_schema["properties"]
    body = properties["body"]
    body = operation.input_schema.get("$defs", {}).get(body.get("$ref", "").removeprefix("#/$defs/"), body)
    return {
        "type": "object",
        "properties": {
            **{name: properties[name] for name in operation.path_parameters},
            "body": {
                "type": "object",
                "description": _BODY_GUIDES[kind] + _PROPOSAL_GUIDE,
                "properties": {name: body["properties"][name] for name in _AGENT_FIELDS[kind]},
                "additionalProperties": False,
            },
        },
        "required": ["body"],
        "additionalProperties": False,
    }


async def prepare_finding_async(
    *,
    operation: str,
    arguments: dict[str, Any],
    proposal_id: UUID,
    original: CoPyRITFindingProposal | None = None,
) -> tuple[dict[str, Any], CoPyRITFindingProposal]:
    """
    Check the agent's call to a finding operation against the saved records, without saving anything.

    A revision applies the agent's changes to the proposal it replaces. Omitted IDs and values carry forward, and the
    original's own edits are applied to the finding as it is now, so changes saved since are not reverted.

    Args:
        operation (str): The REST operation, named in ``FINDING_OPERATIONS``.
        arguments (dict[str, Any]): The agent's path parameters and ``body``.
        proposal_id (UUID): The new proposal's ID, which a new finding also gets.
        original (CoPyRITFindingProposal | None): The pending proposal this one replaces, if any.

    Returns:
        tuple[dict[str, Any], CoPyRITFindingProposal]: The REST arguments to send if the owner approves, and the
            proposal the owner reviews.

    Raises:
        LookupError: If the operation, finding or evidence is missing.
        ValueError: If the arguments are invalid, the version is stale, or a revision moves its proposal or changes
            nothing.
    """
    kind = FINDING_OPERATIONS.get(operation)
    if kind is None:
        raise ValueError(f"'{operation}' is not a finding operation.")
    if original is not None and original.kind != kind:
        raise ValueError(f"A revision of a {original.kind} proposal must use the same operation.")
    draft = _AgentFindingArguments.model_validate(arguments)
    operation_id, finding_id = _check_draft(kind=kind, draft=draft, original=original)
    service = OperationService()
    record = await service.get_async(operation_id)
    stored = None
    if finding_id is not None:
        stored = await service.require_finding_async(operation_id=operation_id, finding_id=finding_id)
        _check_version(stored=stored, expected_version=draft.body.expected_version)
    # An explicit null removes the evidence a revision would otherwise carry forward.
    attack_result_id = (
        draft.body.attack_result_id
        if "attack_result_id" in draft.body.model_fields_set or original is None
        else original.attack_result_id
    )
    if attack_result_id is not None:
        await service.require_evidence_source_async(attack_result_id=attack_result_id)
    proposal = CoPyRITFindingProposal(
        id=str(proposal_id),
        kind=kind,
        operation_id=record.id,
        operation_name=record.name,
        finding_id=finding_id,
        expected_version=stored.version if stored else None,
        attack_result_id=attack_result_id,
        values=_proposed_values(kind=kind, body=draft.body, stored=stored, original=original),
        previous=CoPyRITFindingValues.model_validate(stored, from_attributes=True) if kind == "update" else None,
    )
    if original is not None and _change(proposal) == _change(original):
        raise ValueError("The requested values are already in the proposal. No replacement was created.")
    prepared = _rest_arguments(
        proposal=proposal, values=proposal.values, parent_finding_id=stored.parent_finding_id if stored else None
    )
    return _checked(proposal=proposal, arguments=prepared), proposal


def reviewed_finding_arguments(
    *, proposal: CoPyRITFindingProposal, arguments: dict[str, Any], values: CoPyRITFindingValues | None
) -> dict[str, Any]:
    """
    Apply the owner's reviewed values to the arguments prepared for a proposal, and check them without saving.

    Only the title, severity, field values and demonstrated come from the owner. The operation, finding, version,
    evidence and parent stay as prepared. An evidence link takes no values. The values of fields the proposal set that
    are no longer configured are left out.

    Args:
        proposal (CoPyRITFindingProposal): The proposal the owner reviewed.
        arguments (dict[str, Any]): The REST arguments ``prepare_finding_async`` returned with it.
        values (CoPyRITFindingValues | None): The owner's values for a create or update, or None to approve the
            proposal as drafted.

    Returns:
        dict[str, Any]: The REST arguments to send.

    Raises:
        FindingValuesError: If the values are invalid, or given for an evidence link.
        ValueError: If the arguments weren't prepared for this proposal.
    """
    if values is not None and proposal.kind == "attach":
        raise FindingValuesError("An evidence link has no values to review.")
    body = arguments.get("body")
    parent_finding_id = body.get("parent_finding_id") if proposal.kind == "update" and isinstance(body, dict) else None
    prepared = _rest_arguments(proposal=proposal, values=proposal.values, parent_finding_id=parent_finding_id)
    if arguments != prepared:
        raise ValueError("These arguments weren't prepared for this proposal.")
    if proposal.kind != "attach":
        reviewed = values if values is not None else proposal.values
        removed = _removed_fields(proposal)
        field_values = {key: value for key, value in reviewed.field_values.items() if key not in removed}
        reviewed = reviewed.model_copy(update={"field_values": field_values})
        prepared = _rest_arguments(proposal=proposal, values=reviewed, parent_finding_id=parent_finding_id)
    return _checked(proposal=proposal, arguments=prepared)


def finding_receipt(*, operation: str, arguments: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    """
    Confirm the response names the reviewed record without sharing the entire REST response with other readers.

    Returns:
        dict[str, Any]: The finding ID and, for a create or update, the saved values.

    Raises:
        ValueError: If the response does not confirm the approved change.
    """
    if FINDING_OPERATIONS[operation] == "attach":
        evidence = FindingEvidenceAttachResponse.model_validate(response).item
        if (
            str(evidence.finding_id) != arguments["finding_id"]
            or str(evidence.attack_result_id) != arguments["body"]["attack_result_id"]
        ):
            raise ValueError("The response did not confirm the reviewed evidence link.")
        return {"finding_id": str(evidence.finding_id)}
    finding_id = arguments.get("finding_id") or arguments["body"]["id"]
    if response.get("id") != finding_id or response.get("operation_id") != arguments["operation_id"]:
        raise ValueError("The response did not confirm the reviewed finding.")
    saved = CoPyRITFindingValues.model_validate(
        {key: response[key] for key in CoPyRITFindingValues.model_fields if key in response}
    )
    return {"finding_id": finding_id, "values": saved.model_dump(mode="json")}


def _check_draft(
    *, kind: FindingKind, draft: _AgentFindingArguments, original: CoPyRITFindingProposal | None
) -> tuple[UUID, UUID | None]:
    """
    Check what the agent set before reading any records.

    Returns:
        tuple[UUID, UUID | None]: The operation and the saved finding, if any, that the proposal changes.
    """
    body = draft.body
    unexpected = [name for name, value in body if value is not None and name not in _AGENT_FIELDS[kind]]
    if kind == "create" and draft.finding_id is not None:
        unexpected.append("finding_id")
    if unexpected:
        raise ValueError(f"A {kind} proposal can't set {', '.join(unexpected)}.")
    configured = get_active_finding_fields().field_keys
    for key in body.field_values or {}:
        if key not in configured:
            raise FindingValuesError(f"{key!r} is not a configured finding field.")
    if original is not None:
        scope = (original.operation_id, original.finding_id)
        if (draft.operation_id or scope[0], draft.finding_id or scope[1]) != scope:
            raise ValueError("A revision can't move its proposal to another operation or finding.")
        return scope
    if draft.operation_id is None or (kind != "create" and draft.finding_id is None):
        needed = "operation_id" if kind == "create" else "operation_id and finding_id"
        raise ValueError(f"A new {kind} proposal needs {needed}.")
    if all(getattr(body, name) is None for name in _NEW_PROPOSAL_NEEDS[kind]):
        raise ValueError(f"A new {kind} proposal needs {' or '.join(_NEW_PROPOSAL_NEEDS[kind])}.")
    return draft.operation_id, draft.finding_id


def _check_version(*, stored: Finding, expected_version: int | None) -> None:
    if expected_version not in (None, stored.version):
        raise StaleFindingError(
            f"Finding '{stored.id}' is at version {stored.version}, not {expected_version}. "
            "Read it again before proposing changes."
        )


def _proposed_values(
    *, kind: FindingKind, body: _AgentFindingBody, stored: Finding | None, original: CoPyRITFindingProposal | None
) -> CoPyRITFindingValues:
    """
    Draft the values: the agent's changes over the saved finding or the field defaults, after a revised proposal's
    own edits. An evidence link shows its finding's values.

    Returns:
        CoPyRITFindingValues: The values the owner reviews.
    """
    if kind == "attach":
        return CoPyRITFindingValues.model_validate(stored, from_attributes=True)
    fields = get_active_finding_fields()
    defaults = _field_defaults()
    title, severity, field_values = (
        (stored.title, stored.severity, stored.field_values) if stored else (None, fields.severity.default, defaults)
    )
    if original is not None:
        # Carry only the original's edits over the current finding. Replaying the entire old snapshot would
        # silently revert unrelated edits by another operator.
        values, before = original.values, original.previous
        unchanged = before.field_values if before else defaults
        removed = _removed_fields(original)
        field_values = field_values | {
            key: values.field_values.get(key, "")
            for key in unchanged | values.field_values
            if unchanged.get(key) != values.field_values.get(key) and key not in removed
        }
        title = values.title if before is None or values.title != before.title else title
        severity = values.severity if before is None or values.severity != before.severity else severity
    severity = body.severity if body.severity is not None else severity
    if severity is None:
        raise FindingValuesError(f"{fields.severity.label} is required.")
    drafted = FindingCreate(
        title=body.title if body.title is not None else title or "",
        severity=severity,
        field_values=field_values | (body.field_values or {}),
        demonstrated=stored.demonstrated if stored else False,
    )
    return CoPyRITFindingValues.model_validate(drafted, from_attributes=True)


def _removed_fields(proposal: CoPyRITFindingProposal) -> set[str]:
    """
    Name the fields the proposal set that are no longer configured, unless the saved finding has the same value.

    Returns:
        set[str]: Their keys.
    """
    known = get_active_finding_fields().field_keys
    saved = proposal.previous.field_values if proposal.previous else {}
    return {key for key, value in proposal.values.field_values.items() if key not in known and saved.get(key) != value}


def _change(proposal: CoPyRITFindingProposal) -> tuple[object, ...]:
    return proposal.values, proposal.attack_result_id, proposal.expected_version


def _rest_arguments(
    *, proposal: CoPyRITFindingProposal, values: CoPyRITFindingValues, parent_finding_id: UUID | str | None
) -> dict[str, Any]:
    """
    Build a proposal's REST arguments with these values, checked as the request body is.

    Returns:
        dict[str, Any]: The path parameters and JSON body.

    Raises:
        FindingValuesError: If the request body is invalid.
    """
    path = {"operation_id": str(proposal.operation_id)}
    if proposal.finding_id is not None:
        path["finding_id"] = str(proposal.finding_id)
    model: type[BaseModel]
    body: dict[str, Any]
    if proposal.kind == "attach":
        model = FindingEvidenceCreateRequest
        body = {"attack_result_id": proposal.attack_result_id, "expected_version": proposal.expected_version}
    elif proposal.kind == "create":
        model = FindingCreateRequest
        body = {"id": proposal.id, "attack_result_id": proposal.attack_result_id, **values.model_dump()}
    else:
        model = FindingUpdateRequest
        body = {
            "expected_version": proposal.expected_version,
            "parent_finding_id": parent_finding_id,
            **values.model_dump(),
        }
    try:
        request = model.model_validate(body)
    except ValidationError as error:
        raise FindingValuesError(str(error)) from error
    return {**path, "body": request.model_dump(mode="json", exclude_none=True)}


def _checked(*, proposal: CoPyRITFindingProposal, arguments: dict[str, Any]) -> dict[str, Any]:
    """
    Check a create or update against the active finding fields, as the REST operation does.

    Returns:
        dict[str, Any]: The unchanged arguments.
    """
    if proposal.kind != "attach":
        body, previous = arguments["body"], proposal.previous
        get_active_finding_fields().check_values(
            severity=body["severity"],
            field_values=body["field_values"],
            previous_severity=previous.severity if previous else None,
            previous_values=previous.field_values if previous else None,
        )
    return arguments


def _field_defaults() -> dict[str, str]:
    return {field.key: field.default for field in get_active_finding_fields().fields if field.default is not None}
