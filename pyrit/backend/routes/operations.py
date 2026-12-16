# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
from collections.abc import Awaitable
from dataclasses import dataclass
from http import HTTPStatus
from typing import Annotated, Any, TypeVar
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import AnyHttpUrl

from pyrit.backend.models import FieldError, ProblemDetail
from pyrit.backend.models.finding_publishers import FindingPublishPreviewRequest, FindingPublishRequest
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
    OperationUpdateRequest,
)
from pyrit.backend.routes.common import work_item_publish_requester_from_request
from pyrit.backend.services.finding_export import export_findings_async
from pyrit.backend.services.finding_publish import (
    MAX_PUBLISH_FINDINGS,
    PublicOriginUnavailableError,
    WorkItemPublisherNotFoundError,
    preview_finding_publish_async,
    publish_findings_async,
)
from pyrit.backend.services.operation_service import (
    DuplicateOperationError,
    FindingConflictError,
    FindingEvidenceNotFoundError,
    FindingNotFoundError,
    OperationNotFoundError,
    OperationService,
)
from pyrit.common import print_deprecation_message
from pyrit.memory.memory_interface import OperationInUseError
from pyrit.models import (
    Finding,
    FindingFields,
    FindingValuesError,
    Operation,
    WorkItemPublishPreview,
    WorkItemPublishResult,
)
from pyrit.models.harm_category import HarmCategory
from pyrit.output import (
    FindingSelectionNotFoundError,
    FindingSelectionTooLargeError,
    WorkItemPublishDeadlineError,
    WorkItemPublishDestinationError,
    WorkItemPublisherConfigurationError,
    WorkItemPublishError,
    WorkItemPublisherUnavailableError,
    WorkItemPublishPlanChangedError,
    WorkItemPublishValidationError,
)
from pyrit.setup.finding_fields import get_active_finding_fields

T = TypeVar("T")

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/operations", tags=["operations"])


@dataclass(frozen=True)
class _PublishProblem:
    """How a Check or Publish error becomes a problem response. A None ``message`` shows the error's own message."""

    error: type[Exception]
    status: int
    type: str
    message: str | None = None


_MISCONFIGURED = "The work-item publisher is misconfigured. Ask an administrator to check the server log."
_FAILED = "The work-item publisher failed unexpectedly. Ask an administrator to check the server log."
# The publisher's own 401 is a 502, never a 401, because the dashboard retries a 401 with a new token and would
# publish again.
_PUBLISH_PROBLEMS: tuple[_PublishProblem, ...] = (
    _PublishProblem(FindingSelectionNotFoundError, status.HTTP_404_NOT_FOUND, "/errors/not-found"),
    _PublishProblem(WorkItemPublisherNotFoundError, status.HTTP_404_NOT_FOUND, "/errors/not-found"),
    _PublishProblem(
        FindingSelectionTooLargeError,
        status.HTTP_422_UNPROCESSABLE_CONTENT,
        "/errors/publish-too-many",
        f"Publish at most {MAX_PUBLISH_FINDINGS:,} findings at a time, counting sub-findings.",
    ),
    _PublishProblem(
        WorkItemPublishValidationError,
        status.HTTP_422_UNPROCESSABLE_CONTENT,
        "/errors/publish-problems",
        # No final period: clients join the ``errors`` after it with a colon, as for request validation.
        "Fix these problems, then check again",
    ),
    # The library's message speaks of a preview; the dialog calls it Check.
    _PublishProblem(
        WorkItemPublishPlanChangedError,
        status.HTTP_409_CONFLICT,
        "/errors/publish-plan-changed",
        "The findings, the destination or the publisher changed since Check. Check again.",
    ),
    _PublishProblem(WorkItemPublishDestinationError, status.HTTP_400_BAD_REQUEST, "/errors/publish-destination"),
    _PublishProblem(WorkItemPublisherUnavailableError, status.HTTP_502_BAD_GATEWAY, "/errors/publisher-unavailable"),
    _PublishProblem(PublicOriginUnavailableError, status.HTTP_503_SERVICE_UNAVAILABLE, "/errors/public-origin"),
    _PublishProblem(
        WorkItemPublishDeadlineError,
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "/errors/publish-deadline",
        "Ran out of time before creating anything. Try again.",
    ),
    # Its own type, unlike the catch-all 500, because a publisher checks the fields before it creates anything.
    _PublishProblem(
        WorkItemPublisherConfigurationError,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "/errors/publisher-misconfigured",
        _MISCONFIGURED,
    ),
)
# Any other publisher error might follow a create, so it keeps the catch-all type, which isn't classified.
_UNCLASSIFIED_PUBLISH_PROBLEM = _PublishProblem(
    WorkItemPublishError, status.HTTP_500_INTERNAL_SERVER_ERROR, "/errors/internal-error", _FAILED
)
_PUBLISH_ERRORS: tuple[type[Exception], ...] = (*(problem.error for problem in _PUBLISH_PROBLEMS), WorkItemPublishError)
_PUBLISH_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    status.HTTP_400_BAD_REQUEST: {"model": ProblemDetail, "description": "The destination isn't one to publish to"},
    status.HTTP_404_NOT_FOUND: {"model": ProblemDetail, "description": "The operation, a finding, or the publisher"},
    status.HTTP_409_CONFLICT: {
        "model": ProblemDetail,
        "description": "The findings, destination or publisher changed since Check",
    },
    status.HTTP_422_UNPROCESSABLE_CONTENT: {
        "model": ProblemDetail,
        "description": "Too many findings, or, for a Publish, problems to fix",
    },
    status.HTTP_502_BAD_GATEWAY: {"model": ProblemDetail, "description": "The destination's service is unavailable"},
    status.HTTP_503_SERVICE_UNAVAILABLE: {
        "model": ProblemDetail,
        "description": "Out of time before creating anything, or no public origin is configured",
    },
}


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


@router.post(
    "/{operation_id}/findings/publish/preview",
    response_model=WorkItemPublishPreview,
    responses=_PUBLISH_ERROR_RESPONSES,
)
async def preview_operation_findings_publish_async(
    *, operation_id: UUID, body: FindingPublishPreviewRequest, request: Request
) -> WorkItemPublishPreview | JSONResponse:
    """
    Check where each selected finding would go in a work-item tracker, without writing anything.

    Each selected finding includes all of its sub-findings. Problems that would stop a publish are returned with the
    preview, not as an error.

    Returns:
        WorkItemPublishPreview | JSONResponse: The destination, the planned and skipped findings, the problems and
            the plan digest to publish with, or the problem response for an error.
    """
    try:
        return await preview_finding_publish_async(
            operation_id=operation_id, request=body, public_origin=_public_origin(request)
        )
    except _PUBLISH_ERRORS as exc:
        return _publish_problem(error=exc, request=request)
    except Exception as exc:
        # Anything else a publisher raises, such as a pydantic or other ValueError, would reach the global handler,
        # which returns its message, possibly holding tracker data or finding values, as a 400.
        return _publish_problem(error=exc, request=request)


@router.post(
    "/{operation_id}/findings/publish",
    response_model=WorkItemPublishResult,
    responses=_PUBLISH_ERROR_RESPONSES,
)
async def publish_operation_findings_async(
    *, operation_id: UUID, body: FindingPublishRequest, request: Request
) -> WorkItemPublishResult | JSONResponse:
    """
    Create an item in a work-item tracker for each finding that the Check with ``plan_digest`` planned.

    Once the first item is being created, every finding's outcome is in the result: created, skipped, failed (saying
    whether the item might exist anyway) or not attempted. Publishing again creates new items.

    Returns:
        WorkItemPublishResult | JSONResponse: Every finding's outcome, or the problem response for an error before
            anything was created.
    """
    try:
        return await publish_findings_async(
            operation_id=operation_id,
            request=body,
            requested_by=work_item_publish_requester_from_request(request),
            public_origin=_public_origin(request),
        )
    except _PUBLISH_ERRORS as exc:
        return _publish_problem(error=exc, request=request)
    except Exception as exc:
        # As for Check: an unmapped error gets the generic 500, never its own message.
        return _publish_problem(error=exc, request=request)


@router.put("/{operation_id}/findings/{finding_id}", response_model=FindingResponse)
async def update_operation_finding_async(
    *, operation_id: UUID, finding_id: UUID, request: FindingUpdateRequest
) -> Finding:
    """
    Replace a finding's current field values in its operation, including its parent.

    A current field left out is cleared. Values of fields that are no longer configured are kept and can't
    change; list them in ``remove_retired_keys`` to delete them. A value listed in ``keep_retired_keys`` is kept
    even if its field is configured again. Values that haven't changed may use options that no longer exist.
    A finding moves with its sub-findings. Its paths are unchanged.

    Send the ``version`` returned when reading the finding as ``expected_version``. A successful edit increments
    it; a stale edit returns 409 without changing the finding. Read the latest values and reconcile the draft
    before retrying.

    Returns:
        Finding: The updated finding.

    Raises:
        HTTPException: 409 for a stale version, or when the finding would move while its parent's paths use it,
            or under itself or one of its sub-findings; 422 when values do not fit the active finding fields.
    """
    try:
        return await _require_operation_async(
            OperationService().update_finding_async(operation_id=operation_id, finding_id=finding_id, request=request)
        )
    except FindingValuesError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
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
    *, operation_id: UUID, finding_id: UUID, request: FindingEvidenceCreateRequest, response: Response
) -> FindingEvidenceAttachResponse:
    """
    Link a saved attack result to a finding, or return the existing link.

    Returns:
        FindingEvidenceAttachResponse: The evidence and whether it was newly linked.
    """
    result = await _require_operation_async(
        OperationService().attach_finding_evidence_async(
            operation_id=operation_id, finding_id=finding_id, request=request
        )
    )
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


def _public_origin(request: Request) -> AnyHttpUrl | None:
    # The runtime reads PYRIT_PUBLIC_ORIGIN when it applies its configuration; it is unset before then.
    origin = getattr(request.app.state, "public_origin", None)
    return origin if isinstance(origin, AnyHttpUrl) else None


def _publish_problem(*, error: Exception, request: Request) -> JSONResponse:
    """
    Map a Check or Publish error to its problem response.

    Returns:
        JSONResponse: The problem, with one ``errors`` entry per problem for a Publish with problems.
    """
    problem = next((entry for entry in _PUBLISH_PROBLEMS if isinstance(error, entry.error)), None)
    if isinstance(error, (WorkItemPublishDestinationError, WorkItemPublisherUnavailableError)):
        # Diagnostics hold only what helps an administrator, such as the service's status and error code.
        diagnostics = ", ".join(f"{key} {value}" for key, value in error.diagnostics.items()) or "none"
        logger.warning(
            "Finding publish on %s stopped before creating anything: %s (diagnostics: %s).",
            request.url.path,
            type(error).__name__,
            diagnostics,
        )
    if problem is None or problem.status == status.HTTP_500_INTERNAL_SERVER_ERROR:
        # A configuration error, or any other publisher error: the details are for administrators.
        logger.error("Finding publish failed on %s: %s", request.url.path, type(error).__name__, exc_info=error)
    problem = problem or _UNCLASSIFIED_PUBLISH_PROBLEM
    errors = None
    if isinstance(error, WorkItemPublishValidationError):
        errors = [FieldError(field=item.title, message=item.message) for item in error.problems]
    detail = ProblemDetail(
        type=problem.type,
        title=HTTPStatus(problem.status).phrase,
        status=problem.status,
        detail=problem.message or str(error),
        instance=str(request.url.path),
        errors=errors,
    )
    return JSONResponse(status_code=problem.status, content=detail.model_dump(exclude_none=True))
