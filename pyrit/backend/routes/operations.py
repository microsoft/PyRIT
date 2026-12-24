# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from collections.abc import Awaitable
from typing import Annotated, TypeVar
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse

from pyrit.backend.models import ProblemDetail
from pyrit.backend.models.common import STALE_FINDING_PROBLEM_TYPE
from pyrit.backend.models.operations import (
    FindingCreateRequest,
    FindingEvidenceAttachResponse,
    FindingEvidenceCreateRequest,
    FindingEvidenceListResponse,
    FindingExportRequest,
    FindingListItem,
    FindingListResponse,
    FindingOptionsResponse,
    FindingPathsUpdateRequest,
    FindingResponse,
    FindingUpdateRequest,
    OperationCreateRequest,
    OperationDetail,
    OperationListResponse,
    OperationSummaryListResponse,
    OperationUpdateRequest,
)
from pyrit.backend.services.finding_export import export_findings_async
from pyrit.backend.services.operation_service import (
    DuplicateOperationError,
    FindingConflictError,
    FindingEvidenceNotFoundError,
    FindingNotFoundError,
    OperationNotFoundError,
    OperationService,
    StaleFindingError,
)
from pyrit.common import print_deprecation_message
from pyrit.memory.memory_interface import OperationInUseError
from pyrit.models import Finding, FindingFields, FindingValuesError, Operation
from pyrit.models.harm_category import HarmCategory
from pyrit.output import FindingSelectionNotFoundError, FindingSelectionTooLargeError
from pyrit.setup.finding_fields import get_active_finding_fields

T = TypeVar("T")

router = APIRouter(prefix="/operations", tags=["operations"])


@router.post("", response_model=Operation, status_code=status.HTTP_201_CREATED)
async def create_operation_async(request: OperationCreateRequest) -> Operation:
    """
    Create an operation. Names must be unique, ignoring case and surrounding whitespace.

    Returns:
        Operation: The saved operation.

    Raises:
        HTTPException: 409 with the existing operation when the name is taken.
    """
    try:
        return await OperationService().create_async(request)
    except DuplicateOperationError as exc:
        raise _name_conflict(exc) from exc


@router.get("", response_model=OperationListResponse)
async def list_operations_async() -> OperationListResponse:
    """
    List all operations.

    Returns:
        OperationListResponse: Operations in name order.
    """
    return OperationListResponse(items=await OperationService().list_async())


@router.get("/summaries", response_model=OperationSummaryListResponse)
async def list_operation_summaries_async() -> OperationSummaryListResponse:
    """
    List all operations with the attacks and scenario runs of each. List operations instead to read only their names.

    Returns:
        OperationSummaryListResponse: Operations in name order.
    """
    return OperationSummaryListResponse(items=await OperationService().list_summaries_async())


@router.get("/finding-fields", response_model=FindingFields)
async def get_finding_fields_async() -> FindingFields:
    """
    Read the finding fields this deployment uses. To show or edit an operation's findings, read that operation's
    finding fields instead.

    Returns:
        FindingFields: The severity slot and the fields shown after it.
    """
    return get_active_finding_fields()


# TODO(PyRIT 1.5): Remove this route.
@router.get("/finding-options", response_model=FindingOptionsResponse, deprecated=True)
async def get_finding_options_async() -> FindingOptionsResponse:
    """
    List the harm categories a finding could use in PyRIT 1.2. Read an operation's finding fields instead.

    Returns:
        FindingOptionsResponse: Selectable categories, including Other.
    """
    print_deprecation_message(
        old_item="GET /operations/finding-options",
        new_item="GET /operations/{operation_id}/finding-fields",
        removed_in="1.5.0",
    )
    return FindingOptionsResponse(harm_types=list(HarmCategory))


@router.get("/{operation_id}/finding-fields", response_model=FindingFields)
async def get_operation_finding_fields_async(operation_id: UUID) -> FindingFields:
    """
    Read the finding fields that label and check an operation's findings.

    Returns:
        FindingFields: The severity slot and the fields shown after it.
    """
    await _require_operation_async(OperationService().get_async(operation_id))
    return get_active_finding_fields()


@router.get("/{operation_id}", response_model=OperationDetail)
async def get_operation_async(operation_id: UUID) -> OperationDetail:
    """
    Read one operation with the counts of findings, attacks, and scenario runs that refer to it by ID.

    Returns:
        OperationDetail: The requested operation and its usage.
    """
    return await _require_operation_async(OperationService().get_detail_async(operation_id))


@router.patch("/{operation_id}", response_model=Operation)
async def update_operation_async(*, operation_id: UUID, request: OperationUpdateRequest) -> Operation:
    """
    Rename an operation or replace its description. Omitted fields are unchanged and the last save wins.

    Returns:
        Operation: The updated operation.

    Raises:
        HTTPException: 409 with the existing operation when another operation has the name.
    """
    try:
        return await _require_operation_async(
            OperationService().update_async(operation_id=operation_id, request=request)
        )
    except DuplicateOperationError as exc:
        raise _name_conflict(exc) from exc


@router.delete("/{operation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_operation_async(operation_id: UUID) -> Response:
    """
    Permanently remove an operation that no findings, attacks, or scenario runs refer to by ID.

    Returns:
        Response: An empty success response.

    Raises:
        HTTPException: 409 with the usage counts when the operation is in use.
    """
    try:
        await _require_operation_async(OperationService().delete_async(operation_id))
    except OperationInUseError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail={"message": str(exc), "usage": exc.usage.model_dump()}
        ) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{operation_id}/findings", response_model=FindingResponse, status_code=status.HTTP_201_CREATED)
async def create_operation_finding_async(*, operation_id: UUID, request: FindingCreateRequest) -> Finding:
    """
    Record a finding in an operation, optionally under a parent and with a saved attack result as evidence.

    Retrying with the same ID and content returns the saved finding, as long as it still fits the active finding fields.

    Returns:
        Finding: The saved finding.

    Raises:
        HTTPException: 404 when the parent is not in the operation, 409 when the ID already belongs to a different
            finding, and 422 when the values do not fit the active finding fields.
    """
    try:
        return await _require_operation_async(
            OperationService().create_finding_async(operation_id=operation_id, request=request)
        )
    except FindingConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except FindingValuesError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc


@router.get("/{operation_id}/findings", response_model=FindingListResponse)
async def list_operation_findings_async(
    *,
    operation_id: UUID,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    title: str | None = Query(None, max_length=1000, description="Case-insensitive literal title substring"),
    title_pattern: str | None = Query(
        None, max_length=1000, description="Full case-insensitive LIKE pattern instead of title: % and _, / escaping"
    ),
    parent_finding_id: UUID | None = Query(
        None, description="Only the direct sub-findings of this finding, oldest first"
    ),
    top_level: bool = Query(False, description="Only findings without a parent finding"),
) -> FindingListResponse:
    """
    List one page of an operation's findings, by severity and then newest first.

    Without a filter, findings at every depth are listed. A parent's sub-findings are listed oldest first, the order
    a decomposition is usually written in.

    Returns:
        FindingListResponse: One page of findings.

    Raises:
        HTTPException: 422 when both a parent and the top level are requested.
    """
    if parent_finding_id is not None and top_level:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Filter by parent_finding_id or top_level, not both.",
        )
    return await _require_operation_async(
        OperationService().list_findings_async(
            operation_id=operation_id,
            limit=limit,
            offset=offset,
            title_query=title,
            title_pattern=title_pattern,
            parent_finding_id=parent_finding_id,
            top_level_only=top_level,
        )
    )


@router.post("/{operation_id}/findings/export", response_class=Response)
async def export_operation_findings_async(*, operation_id: UUID, request: FindingExportRequest) -> Response:
    """
    Download selected findings of an operation as one Word or Markdown document, in the dashboard's order.

    Each selected finding includes all of its sub-findings. Evidence appears as saved metadata and dashboard links,
    without transcripts.

    Returns:
        Response: The complete document as an attachment.

    Raises:
        HTTPException: 404 when the operation or a selected finding is missing, and 422 when the selection has more
            findings, with their sub-findings, than one export allows.
    """
    try:
        exported = await export_findings_async(operation_id=operation_id, request=request)
    except FindingSelectionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except FindingSelectionTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Select at most {exc.max_findings:,} findings to download at once, counting sub-findings.",
        ) from exc
    return Response(
        content=exported.content,
        media_type=exported.media_type,
        headers={"Content-Disposition": f'attachment; filename="{exported.filename}"'},
    )


@router.put("/{operation_id}/findings/{finding_id}", response_model=FindingResponse)
async def update_operation_finding_async(
    *, operation_id: UUID, finding_id: UUID, request: FindingUpdateRequest, http_request: Request
) -> Finding | JSONResponse:
    """
    Replace a finding's current field values in its operation, including its parent.

    A current field left out is cleared. Values of fields that are no longer configured are kept and can't
    change; list them in ``remove_retired_keys`` to delete them. A value listed in ``keep_retired_keys`` is kept
    even if its field is configured again. Values that haven't changed may use options that no longer exist.
    A finding moves with its sub-findings. Its paths are unchanged.

    Send the ``version`` returned when reading the finding as ``expected_version``. A successful edit increments
    it; a stale edit returns 409 with type ``/errors/stale-finding`` without changing the finding. Read the latest
    values and reconcile the draft before retrying.

    Returns:
        Finding | JSONResponse: The updated finding, or the stale-finding problem.

    Raises:
        HTTPException: 409 when the finding would move while its parent's paths use it, or under itself or one of
            its sub-findings; 422 when values do not fit the active finding fields.
    """
    try:
        return await _require_operation_async(
            OperationService().update_finding_async(operation_id=operation_id, finding_id=finding_id, request=request)
        )
    except FindingValuesError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except StaleFindingError as exc:
        return _stale_finding(exc=exc, request=http_request)
    except FindingConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.put("/{operation_id}/findings/{finding_id}/paths", response_model=FindingListItem)
async def replace_operation_finding_paths_async(
    *, operation_id: UUID, finding_id: UUID, request: FindingPathsUpdateRequest
) -> FindingListItem:
    """
    Replace a finding's ordered paths. Each path is an ordered chain of the finding's direct sub-findings.

    Returns:
        FindingListItem: The finding, with whether each path is complete: every step demonstrated.

    Raises:
        HTTPException: 409 when a step is not a direct sub-finding of the finding.
    """
    try:
        return await _require_operation_async(
            OperationService().replace_finding_paths_async(
                operation_id=operation_id, finding_id=finding_id, request=request
            )
        )
    except FindingConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.delete("/{operation_id}/findings/{finding_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_operation_finding_async(*, operation_id: UUID, finding_id: UUID) -> Response:
    """
    Permanently remove a finding from its operation, with all of its sub-findings and their evidence.

    Returns:
        Response: An empty success response.

    Raises:
        HTTPException: 409 when the finding is a step of its parent's paths.
    """
    try:
        await _require_operation_async(
            OperationService().delete_finding_async(operation_id=operation_id, finding_id=finding_id)
        )
    except FindingConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{operation_id}/findings/{finding_id}/evidence", response_model=FindingEvidenceAttachResponse)
async def attach_finding_evidence_async(
    *,
    operation_id: UUID,
    finding_id: UUID,
    request: FindingEvidenceCreateRequest,
    response: Response,
    http_request: Request,
) -> FindingEvidenceAttachResponse | JSONResponse:
    """
    Link a saved attack result to a finding, or return the existing link.

    With ``expected_version``, a finding that changed since it was read returns 409 with type
    ``/errors/stale-finding`` and nothing is linked.

    Returns:
        FindingEvidenceAttachResponse | JSONResponse: The evidence and whether it was newly linked, or the
            stale-finding problem.
    """
    try:
        result = await _require_operation_async(
            OperationService().attach_finding_evidence_async(
                operation_id=operation_id, finding_id=finding_id, request=request
            )
        )
    except StaleFindingError as exc:
        return _stale_finding(exc=exc, request=http_request)
    response.status_code = status.HTTP_201_CREATED if result.created else status.HTTP_200_OK
    return result


@router.get("/{operation_id}/findings/{finding_id}/evidence", response_model=FindingEvidenceListResponse)
async def list_finding_evidence_async(
    *,
    operation_id: UUID,
    finding_id: UUID,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> FindingEvidenceListResponse:
    """
    List one page of a finding's evidence, with whether each attack result is still available.

    Returns:
        FindingEvidenceListResponse: The page and the offset of the next one, if any.
    """
    return await _require_operation_async(
        OperationService().list_finding_evidence_async(
            operation_id=operation_id, finding_id=finding_id, limit=limit, offset=offset
        )
    )


@router.delete("/{operation_id}/findings/{finding_id}/evidence/{evidence_id}", status_code=status.HTTP_204_NO_CONTENT)
async def detach_finding_evidence_async(*, operation_id: UUID, finding_id: UUID, evidence_id: UUID) -> Response:
    """
    Unlink evidence from a finding. The attack result is kept.

    Returns:
        Response: An empty success response.
    """
    await _require_operation_async(
        OperationService().detach_finding_evidence_async(
            operation_id=operation_id, finding_id=finding_id, evidence_id=evidence_id
        )
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


async def _require_operation_async(pending: Awaitable[T]) -> T:
    try:
        return await pending
    except (OperationNotFoundError, FindingNotFoundError, FindingEvidenceNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


def _name_conflict(exc: DuplicateOperationError) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={"message": str(exc), "operation": exc.existing.model_dump(mode="json")},
    )


def _stale_finding(*, exc: StaleFindingError, request: Request) -> JSONResponse:
    problem = ProblemDetail(
        type=STALE_FINDING_PROBLEM_TYPE,
        title="Finding changed",
        status=status.HTTP_409_CONFLICT,
        detail=str(exc),
        instance=request.url.path,
    )
    return JSONResponse(
        status_code=problem.status, media_type="application/problem+json", content=problem.model_dump(exclude_none=True)
    )
