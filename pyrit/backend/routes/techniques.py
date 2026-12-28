# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Runtime technique catalog routes, guarded by shared authentication and admission."""

import asyncio

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse

from pyrit.backend.models import FieldError, ProblemDetail
from pyrit.backend.models.common import CursorStr, IdentifierStr, SaveabilityResponse
from pyrit.backend.models.saved_entries import SavedEntryResponse, SavedEntryUpdateResponse, UpdateSavedEntryRequest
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
    SAVED_RECIPE_RESPONSES,
    UPDATE_SAVED_ENTRY_RESPONSES,
    ExpectedHash,
    delete_refusals_as_http,
    not_saveable_response,
    read_saved_entry_async,
    saved_entry_owner_from_request,
    update_saved_entry_route_async,
)
from pyrit.backend.services.technique_edit_service import TechniqueEditService
from pyrit.backend.services.technique_service import get_technique_service
from pyrit.models.catalog import RegistryRecipeKind
from pyrit.models.technique_edit import TechniqueOverride
from pyrit.registry import (
    NotSaveableError,
    SavedEntryConflictError,
    SavedEntryStorageError,
    delete_registry_entry_async,
)
from pyrit.scenario.attack_techniques.attack_technique_factory import TechniquePromptError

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
        HTTPException: 404 if no technique you can see has the name, 409 if it changed since it was read or a saved
            entry names it, or 503 if saved entries can't be read or written.
    """
    with delete_refusals_as_http():
        removed = await delete_registry_entry_async(
            kind=RegistryRecipeKind.TECHNIQUES,
            name=name,
            expected_hash=expected_hash,
            source=getattr(request.app.state, "registry_recipes_source", None),
        )
    if removed is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Technique '{name}' not found")


@router.get("/{name}/recipe", response_model=SavedEntryResponse, responses=SAVED_RECIPE_RESPONSES)
async def get_saved_technique_recipe_async(*, name: IdentifierStr, request: Request) -> SavedEntryResponse:
    """
    Get a saved technique's recipe and its file version, to change it with PUT on the technique.

    Returns:
        SavedEntryResponse: The file's version, problem, and recipe.

    Raises:
        HTTPException: 404 if no saved technique you can see has the name, 503 if storage can't be read.
    """
    return await read_saved_entry_async(
        kind=RegistryRecipeKind.TECHNIQUES, name=name, request=request, running_only=True
    )


@router.put("/{name}", response_model=SavedEntryUpdateResponse, responses=UPDATE_SAVED_ENTRY_RESPONSES)
async def update_saved_technique_async(
    *, name: IdentifierStr, body: UpdateSavedEntryRequest, request: Request
) -> SavedEntryUpdateResponse | JSONResponse:
    """
    Change a saved technique: send the recipe its GET returned, changed, with its version.

    The technique is rebuilt with your rights through the API that creates one, and replaces the running one. Its
    name, its class or attack type, and who saved it stay the same.

    Returns:
        SavedEntryUpdateResponse | JSONResponse: The recipe as written, or a not-saveable problem response.
    """
    return await update_saved_entry_route_async(
        kind=RegistryRecipeKind.TECHNIQUES, name=name, body=body, request=request, running_only=True
    )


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


@router.post("/{name}/edit", response_model=TechniqueEditResponse, responses={400: {"model": ProblemDetail}})
async def validate_technique_edit_async(
    name: IdentifierStr, request: TechniqueOverride, http_request: Request
) -> TechniqueEditResponse | JSONResponse:
    """
    Validate a private edit; no factory is registered.

    Returns:
        TechniqueEditResponse | JSONResponse: A validated run-local specification, or a problem naming the
            rejected prompt field.
    """
    if name != request.source_name:
        raise HTTPException(status_code=400, detail="Source technique name does not match the edit")
    try:
        return await asyncio.to_thread(TechniqueEditService.validate, request)
    except TechniquePromptError as exc:
        return _prompt_problem(exc, request=http_request, location="changes")
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _prompt_problem(error: TechniquePromptError, *, request: Request, location: str) -> JSONResponse:
    """
    Report a rejected adversarial prompt on its request field.

    Returns:
        JSONResponse: A 400 problem whose detail and field error both hold the short rejection reason.
    """
    problem = ProblemDetail(
        type="/errors/bad-request",
        title="Bad Request",
        status=status.HTTP_400_BAD_REQUEST,
        detail=error.reason,
        instance=str(request.url.path),
        errors=[FieldError(field=f"{location}.{error.field}", message=error.reason)],
    )
    return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content=problem.model_dump(exclude_none=True))


@router.post(
    "",
    response_model=TechniqueInstance,
    status_code=status.HTTP_201_CREATED,
    responses={
        400: {
            "model": ProblemDetail,
            "description": (
                f"Invalid technique, a rejected adversarial prompt named in errors[].field as body.<field>, or "
                f"(type {NOT_SAVEABLE_PROBLEM_TYPE}) a technique that can't be saved as asked but can be created "
                "without saving it"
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
        TechniqueInstance | JSONResponse: The admitted factory, or the problem response for a rejected adversarial
            prompt, a technique that can't be saved as asked, or one whose name or tag conflicts with a registered
            technique.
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
    except TechniquePromptError as exc:
        return _prompt_problem(exc, request=request, location="body")
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
