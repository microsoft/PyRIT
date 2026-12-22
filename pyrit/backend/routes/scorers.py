# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""REST endpoints for scorer types and named scorer instances."""

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse

from pyrit.backend.middleware.auth import has_admin_access
from pyrit.backend.models import (
    CreateScorerRequest,
    ProblemDetail,
    ScorerListResponse,
    ScorerTypeResponse,
)
from pyrit.backend.models.common import CursorStr, IdentifierStr, NotSaveableProblemDetail, SaveabilityResponse
from pyrit.backend.models.saved_entries import SavedEntryResponse, SavedEntryUpdateResponse, UpdateSavedEntryRequest
from pyrit.backend.models.scorers import (
    ScorerSaveabilityRequest,
    UnregisteredScorer,
)
from pyrit.backend.routes.common import (
    DELETE_ENTRY_RESPONSES,
    NOT_SAVEABLE_PROBLEM_TYPE,
    SAVED_RECIPE_RESPONSES,
    UPDATE_SAVED_ENTRY_RESPONSES,
    ExpectedHash,
    delete_refusals_as_http,
    not_saveable_response,
    read_saved_entry_async,
    saved_entry_owner_from_request,
    update_saved_entry_route_async,
)
from pyrit.backend.services.scorer_service import get_scorer_service
from pyrit.models.catalog import RegistryRecipeKind, ScorerInstance
from pyrit.registry import (
    NotSaveableError,
    SavedEntryConflictError,
    SavedEntryStorageError,
    delete_registry_entry_async,
)

router = APIRouter(prefix="/scorers", tags=["scorers"])


@router.get("/types", response_model=ScorerTypeResponse)
async def list_scorer_types() -> ScorerTypeResponse:  # pyrit-async-suffix-exempt
    """
    List scorer classes and their registry-derived parameters.

    Returns:
        ScorerTypeResponse: Registered scorer types.
    """
    return await get_scorer_service().list_scorer_types_async()


@router.get("", response_model=ScorerListResponse)
async def list_scorers(
    limit: int = Query(50, ge=1, le=200, description="Maximum items per page"),
    cursor: CursorStr | None = Query(None, description="Scorer registry name to start after"),
) -> ScorerListResponse:  # pyrit-async-suffix-exempt
    """
    List named scorer instances with pagination.

    Returns:
        ScorerListResponse: The requested page of scorer instances.
    """
    return await get_scorer_service().list_scorers_async(limit=limit, cursor=cursor)


@router.post(
    "/saveability",
    response_model=SaveabilityResponse,
    responses={
        400: {"model": ProblemDetail, "description": "Invalid scorer type or parameters"},
        403: {
            "model": ProblemDetail,
            "description": "Administrator access is required to create this scorer",
        },
    },
)
async def check_scorer_saveability(  # pyrit-async-suffix-exempt
    *,
    body: ScorerSaveabilityRequest,
    request: Request,
) -> SaveabilityResponse:
    """
    Say whether a scorer could be saved as asked, without building or saving it.

    Only the type and parameters are checked, by the checks saving runs before the scorer is built. The name isn't
    checked, and the scorer isn't built, so its constructor's own checks don't run: a null reason means the save
    checks pass, not that creating the scorer succeeds.

    Returns:
        SaveabilityResponse: Why the scorer can't be saved, or no reason when the save checks pass.
    """
    try:
        return await get_scorer_service().check_saveability_async(request=body, is_admin=has_admin_access(request))
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post(
    "",
    response_model=ScorerInstance | UnregisteredScorer,
    status_code=status.HTTP_201_CREATED,
    responses={
        400: {
            "model": NotSaveableProblemDetail,
            "description": (
                f"Invalid scorer type, parameters, or name, or (type {NOT_SAVEABLE_PROBLEM_TYPE}) a scorer that "
                "can't be saved as asked but can be created without saving it"
            ),
        },
        403: {
            "model": ProblemDetail,
            "description": "Administrator access is required to send the server's stored credentials to an "
            "endpoint the caller sets",
        },
        409: {"model": ProblemDetail, "description": "A scorer to save has the name of a registered or saved scorer"},
        503: {"model": ProblemDetail, "description": "Saved scorers can't be written right now"},
    },
)
async def create_scorer(
    *,
    body: CreateScorerRequest,
    request: Request,
) -> ScorerInstance | UnregisteredScorer | JSONResponse:  # pyrit-async-suffix-exempt
    """
    Construct a scorer through ScorerRegistry, with optional registration.

    Returns:
        ScorerInstance | UnregisteredScorer | JSONResponse: A named instance or an unregistered descriptor, or the
            problem response for a scorer that can't be saved as asked.
    """
    try:
        return await get_scorer_service().create_scorer_async(
            request=body,
            is_admin=has_admin_access(request),
            owner=saved_entry_owner_from_request(request) if body.persist else None,
            recipes_source=getattr(request.app.state, "registry_recipes_source", None),
        )
    except NotSaveableError as exc:
        return not_saveable_response(error=exc, request=request)
    except SavedEntryConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except SavedEntryStorageError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create scorer: {exc}",
        ) from exc


@router.get(
    "/{scorer_registry_name}",
    response_model=ScorerInstance,
    responses={404: {"model": ProblemDetail, "description": "Scorer not found"}},
)
async def get_scorer(scorer_registry_name: IdentifierStr) -> ScorerInstance:  # pyrit-async-suffix-exempt
    """
    Get a named scorer instance.

    Returns:
        ScorerInstance: The requested scorer.
    """
    scorer = await get_scorer_service().get_scorer_async(scorer_registry_name=scorer_registry_name)
    if scorer is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scorer '{scorer_registry_name}' not found",
        )
    return scorer


@router.delete("/{scorer_registry_name}", status_code=status.HTTP_204_NO_CONTENT, responses=DELETE_ENTRY_RESPONSES)
async def delete_scorer(  # pyrit-async-suffix-exempt
    *, scorer_registry_name: IdentifierStr, request: Request, expected_hash: ExpectedHash = None
) -> None:
    """
    Delete a scorer for everyone, with its saved file if it was saved.

    A startup scorer comes back when the configuration is applied again or the backend restarts.

    Raises:
        HTTPException: 404 if no scorer you can see has the name, 409 if it changed since it was read or a saved
            entry names it, or 503 if saved entries can't be read or written.
    """
    with delete_refusals_as_http():
        removed = await delete_registry_entry_async(
            kind=RegistryRecipeKind.SCORERS,
            name=scorer_registry_name,
            expected_hash=expected_hash,
            source=getattr(request.app.state, "registry_recipes_source", None),
        )
    if removed is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Scorer '{scorer_registry_name}' not found")


@router.get("/{scorer_registry_name}/recipe", response_model=SavedEntryResponse, responses=SAVED_RECIPE_RESPONSES)
async def get_saved_scorer_recipe(  # pyrit-async-suffix-exempt
    *, scorer_registry_name: IdentifierStr, request: Request
) -> SavedEntryResponse:
    """
    Get a saved scorer's recipe and its file version, to change it with PUT on the scorer.

    Returns:
        SavedEntryResponse: The file's version, problem, and recipe.

    Raises:
        HTTPException: 404 if no saved scorer you can see has the name, 503 if storage can't be read.
    """
    return await read_saved_entry_async(
        kind=RegistryRecipeKind.SCORERS, name=scorer_registry_name, request=request, running_only=True
    )


@router.put("/{scorer_registry_name}", response_model=SavedEntryUpdateResponse, responses=UPDATE_SAVED_ENTRY_RESPONSES)
async def update_saved_scorer(  # pyrit-async-suffix-exempt
    *, scorer_registry_name: IdentifierStr, body: UpdateSavedEntryRequest, request: Request
) -> SavedEntryUpdateResponse | JSONResponse:
    """
    Change a saved scorer: send the recipe its GET returned, changed, with its version.

    The scorer is rebuilt with your rights through the API that creates one, and replaces the running one. Its
    name, its class or attack type, and who saved it stay the same.

    Returns:
        SavedEntryUpdateResponse | JSONResponse: The recipe as written, or a not-saveable problem response.
    """
    return await update_saved_entry_route_async(
        kind=RegistryRecipeKind.SCORERS, name=scorer_registry_name, body=body, request=request, running_only=True
    )
