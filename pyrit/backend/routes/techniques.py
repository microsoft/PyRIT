# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Runtime technique catalog routes, guarded by shared authentication and admission."""

import asyncio

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse

from pyrit.backend.models import FieldError, ProblemDetail
from pyrit.backend.models.common import CursorStr, IdentifierStr, SaveabilityResponse
from pyrit.backend.models.techniques import (
    CreateTechniqueRequest,
    TechniqueConfiguration,
    TechniqueConflictResponse,
    TechniqueEditResponse,
    TechniqueInstance,
    TechniqueListResponse,
    TechniqueSaveabilityRequest,
    TechniqueTypeResponse,
)
from pyrit.backend.routes.common import (
    DELETE_ENTRY_RESPONSES,
    NOT_SAVEABLE_PROBLEM_TYPE,
    ExpectedHash,
    delete_refusals_as_http,
    not_saveable_response,
    saved_entry_owner_from_request,
)
from pyrit.backend.services.saved_entries import delete_entry_async
from pyrit.backend.services.technique_edit_service import TechniqueEditService
from pyrit.backend.services.technique_service import get_technique_service
from pyrit.models.catalog import RegistryRecipeKind
from pyrit.models.technique_edit import TechniqueOverride
from pyrit.registry import NotSaveableError, SavedEntryConflictError, SavedEntryStorageError

router = APIRouter(prefix="/techniques", tags=["techniques"])


@router.get("", response_model=TechniqueListResponse)
async def list_techniques_async(
    *,
    limit: int = Query(50, ge=1, le=200, description="Maximum items per page"),
    cursor: CursorStr | None = Query(None, description="Pagination cursor (technique registry name)"),
) -> TechniqueListResponse:
    """
    List factories from the active catalog with pagination.

    Returns:
        TechniqueListResponse: A page of registered factories.
    """
    return await get_technique_service().list_async(limit=limit, cursor=cursor)


@router.get("/types", response_model=TechniqueTypeResponse)
async def technique_types_async() -> TechniqueTypeResponse:
    """
    Get attack constructor metadata for basic technique creation.

    Returns:
        TechniqueTypeResponse: Declared construction inputs.
    """
    return await get_technique_service().types_async()


@router.post(
    "/saveability",
    response_model=SaveabilityResponse,
    responses={400: {"model": ProblemDetail, "description": "Unknown attack type or invalid attack parameters"}},
)
async def check_technique_saveability(  # pyrit-async-suffix-exempt
    *,
    body: TechniqueSaveabilityRequest,
) -> SaveabilityResponse:
    """
    Say whether a technique could be saved as asked, without building or saving it.

    Only the attack type, its parameters, and the entries the technique names are checked, by the checks saving runs
    before the technique is built. The name and tags aren't checked, and the technique isn't built: a null reason
    means the save checks pass, not that creating the technique succeeds.

    Returns:
        SaveabilityResponse: Why the technique can't be saved, or no reason when the save checks pass.
    """
    try:
        return await get_technique_service().check_saveability_async(request=body)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/{name}", response_model=TechniqueInstance, responses={404: {"model": ProblemDetail}})
async def get_technique_async(name: IdentifierStr) -> TechniqueInstance:
    """
    Get safe factory settings.

    Returns:
        TechniqueInstance: The named factory.
    """
    item = await get_technique_service().get_async(name)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Technique '{name}' was not found")
    return item


@router.delete("/{name}", status_code=status.HTTP_204_NO_CONTENT, responses=DELETE_ENTRY_RESPONSES)
async def delete_technique_async(*, name: IdentifierStr, request: Request, expected_hash: ExpectedHash = None) -> None:
    """
    Delete a technique for everyone, with its saved file if it was saved.

    A startup technique comes back when the configuration is applied again or the backend restarts.

    Raises:
        HTTPException: 404 if no technique you can see has the name, 409 if it changed or something uses it, or 503
            if saved entries can't be read or written.
    """
    with delete_refusals_as_http():
        removed = await delete_entry_async(
            kind=RegistryRecipeKind.TECHNIQUES,
            name=name,
            expected_hash=expected_hash,
            recipes_source=getattr(request.app.state, "registry_recipes_source", None),
            runtime=getattr(request.app.state, "runtime_lifecycle", None),
        )
    if removed is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Technique '{name}' not found")


@router.get("/{name}/configuration", response_model=TechniqueConfiguration)
async def technique_configuration_async(name: IdentifierStr) -> TechniqueConfiguration:
    """
    Load effective editable settings without constructing an attack.

    Returns:
        TechniqueConfiguration: Safe settings for the named source.
    """
    try:
        return await asyncio.to_thread(TechniqueEditService.configuration, name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{name}/edit", response_model=TechniqueEditResponse)
async def validate_technique_edit_async(name: IdentifierStr, request: TechniqueOverride) -> TechniqueEditResponse:
    """
    Validate a private edit; no factory is registered.

    Returns:
        TechniqueEditResponse: A validated run-local specification.
    """
    if name != request.source_name:
        raise HTTPException(status_code=400, detail="Source technique name does not match the edit")
    try:
        return await asyncio.to_thread(TechniqueEditService.validate, request)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "",
    response_model=TechniqueInstance,
    status_code=status.HTTP_201_CREATED,
    responses={
        400: {
            "model": ProblemDetail,
            "description": (
                f"Invalid technique, or (type {NOT_SAVEABLE_PROBLEM_TYPE}) a technique that can't be saved as asked "
                "but can be created without saving it"
            ),
        },
        409: {
            "model": TechniqueConflictResponse,
            "description": "A technique to save has the name or a tag of a registered technique",
        },
        503: {"model": ProblemDetail, "description": "Saved techniques can't be written right now"},
    },
)
async def create_technique_async(*, body: CreateTechniqueRequest, request: Request) -> TechniqueInstance | JSONResponse:
    """
    Create a runtime factory; execution inputs remain deferred.

    Returns:
        TechniqueInstance | JSONResponse: The admitted factory, or the problem response for a technique that can't
            be saved as asked or whose name or tag conflicts with a registered technique.
    """
    try:
        return await get_technique_service().create_async(
            request=body,
            owner=saved_entry_owner_from_request(request) if body.persist else None,
            recipes_source=getattr(request.app.state, "registry_recipes_source", None),
        )
    except NotSaveableError as exc:
        return not_saveable_response(error=exc, request=request)
    except SavedEntryConflictError as exc:
        # Says whether the name or a tag conflicts, so the editor can show it on that field.
        conflict = TechniqueConflictResponse(
            detail=str(exc),
            errors=[FieldError(field=f"body.{exc.field}", message=str(exc))] if exc.field is not None else None,
        )
        return JSONResponse(status_code=status.HTTP_409_CONFLICT, content=conflict.model_dump(exclude_none=True))
    except SavedEntryStorageError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
