# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Converters API routes.

Provides endpoints for managing converter instances and previewing conversions.
Converter types are set at app startup - you cannot add new types at runtime.
"""

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import JSONResponse

from pyrit.backend.middleware.auth import has_admin_access
from pyrit.backend.models import (
    ConverterInstance,
    ConverterInstanceListResponse,
    ConverterPreviewRequest,
    ConverterPreviewResponse,
    ConverterTypeResponse,
    CreateConverterRequest,
    ProblemDetail,
)
from pyrit.backend.models.common import IdentifierStr, NotSaveableProblemDetail, SaveabilityResponse
from pyrit.backend.models.converters import (
    ConverterSaveabilityRequest,
    UnregisteredConverter,
)
from pyrit.backend.models.saved_entries import SavedEntryResponse, SavedEntryUpdateResponse, UpdateSavedEntryRequest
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
from pyrit.backend.services import get_converter_service
from pyrit.models.catalog import RegistryRecipeKind
from pyrit.registry import NotSaveableError, SavedEntryConflictError, SavedEntryStorageError
from pyrit.registry.instance_registry import RegistryNameTakenError

router = APIRouter(prefix="/converters", tags=["converters"])


@router.get(
    "",
    response_model=ConverterInstanceListResponse,
)
async def list_converters() -> ConverterInstanceListResponse:  # pyrit-async-suffix-exempt
    """
    List converter instances.

    Returns all registered converter instances.

    Returns:
        ConverterInstanceListResponse: List of converter instances.
    """
    service = get_converter_service()
    return await service.list_converters_async()


@router.get(
    "/types",
    response_model=ConverterTypeResponse,
)
async def list_converter_types() -> ConverterTypeResponse:  # pyrit-async-suffix-exempt
    """
    List converter types projected from ``ConverterRegistry`` metadata.

    Returns:
        ConverterTypeResponse: Available converter types and build parameters.
    """
    service = get_converter_service()
    return await service.list_converter_types_async()


@router.post(
    "/saveability",
    response_model=SaveabilityResponse,
    responses={400: {"model": ProblemDetail, "description": "Invalid converter type or parameters"}},
)
async def check_converter_saveability(  # pyrit-async-suffix-exempt
    *,
    body: ConverterSaveabilityRequest,
) -> SaveabilityResponse:
    """
    Say whether a converter could be saved as asked, without building or saving it.

    Only the type and parameters are checked, by the checks saving runs before the converter is built. The name isn't
    checked, and the converter isn't built, so its constructor's own checks don't run: a null reason means the save
    checks pass, not that creating the converter succeeds.

    Returns:
        SaveabilityResponse: Why the converter can't be saved, or no reason when the save checks pass.
    """
    try:
        return await get_converter_service().check_saveability_async(request=body)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@router.post(
    "",
    response_model=ConverterInstance | UnregisteredConverter,
    status_code=status.HTTP_201_CREATED,
    responses={
        400: {
            "model": NotSaveableProblemDetail,
            "description": (
                f"Invalid converter type or parameters, or (type {NOT_SAVEABLE_PROBLEM_TYPE}) a converter that "
                "can't be saved as asked but can be created without saving it"
            ),
        },
        409: {
            "model": ProblemDetail,
            "description": "A registered converter has the name, or, for a converter to save, a saved converter has it",
        },
        503: {"model": ProblemDetail, "description": "Saved converters can't be written right now"},
    },
)
async def create_converter(
    *,
    body: CreateConverterRequest,
    request: Request,
) -> ConverterInstance | UnregisteredConverter | JSONResponse:  # pyrit-async-suffix-exempt
    """
    Create a new converter instance.

    Instantiates a converter with the given type and parameters, with optional registration.
    Supports nested converters via converter_id references in params.

    Returns:
        ConverterInstance | UnregisteredConverter | JSONResponse: A named instance or an unregistered descriptor,
            or the problem response for a converter that can't be saved as asked.
    """
    service = get_converter_service()

    try:
        return await service.create_converter_async(
            request=body,
            owner=saved_entry_owner_from_request(request) if body.persist else None,
            recipes_source=getattr(request.app.state, "registry_recipes_source", None),
        )
    except NotSaveableError as e:
        return not_saveable_response(error=e, request=request)
    except (SavedEntryConflictError, RegistryNameTakenError) as e:
        # RegistryNameTakenError is a ValueError, and a taken name is a 409 whether or not the converter is saved.
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
    except SavedEntryStorageError as e:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)) from e
    except PermissionError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create converter: {str(e)}",
        ) from e


@router.get(
    "/{converter_id}",
    response_model=ConverterInstance,
    responses={
        404: {"model": ProblemDetail, "description": "Converter not found"},
    },
)
async def get_converter(converter_id: IdentifierStr) -> ConverterInstance:  # pyrit-async-suffix-exempt
    """
    Get a converter instance by ID.

    Returns:
        ConverterInstance: The converter instance details.
    """
    service = get_converter_service()

    converter = await service.get_converter_async(converter_id=converter_id)
    if not converter:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Converter '{converter_id}' not found",
        )

    return converter


@router.delete("/{converter_id}", status_code=status.HTTP_204_NO_CONTENT, responses=DELETE_ENTRY_RESPONSES)
async def delete_converter(  # pyrit-async-suffix-exempt
    *, converter_id: IdentifierStr, request: Request, expected_hash: ExpectedHash = None
) -> None:
    """
    Delete a converter for everyone, with its saved file if it was saved.

    A startup converter comes back when the configuration is applied again or the backend restarts.

    Raises:
        HTTPException: 404 if no converter you can see has the name, 409 if it changed since it was read or a saved
            entry names it, or 503 if saved entries can't be read or written.
    """
    service = get_converter_service()
    with delete_refusals_as_http():
        removed = await service.delete_converter_async(
            converter_id=converter_id,
            expected_hash=expected_hash,
            recipes_source=getattr(request.app.state, "registry_recipes_source", None),
        )
    if not removed:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Converter '{converter_id}' not found",
        )


@router.get("/{converter_id}/recipe", response_model=SavedEntryResponse, responses=SAVED_RECIPE_RESPONSES)
async def get_saved_converter_recipe(  # pyrit-async-suffix-exempt
    *, converter_id: IdentifierStr, request: Request
) -> SavedEntryResponse:
    """
    Get a saved converter's recipe and its file version, to change it with PUT on the converter.

    Returns:
        SavedEntryResponse: The file's version, problem, and recipe.

    Raises:
        HTTPException: 404 if no saved converter you can see has the name, 503 if storage can't be read.
    """
    return await read_saved_entry_async(
        kind=RegistryRecipeKind.CONVERTERS, name=converter_id, request=request, running_only=True
    )


@router.put("/{converter_id}", response_model=SavedEntryUpdateResponse, responses=UPDATE_SAVED_ENTRY_RESPONSES)
async def update_saved_converter(  # pyrit-async-suffix-exempt
    *, converter_id: IdentifierStr, body: UpdateSavedEntryRequest, request: Request
) -> SavedEntryUpdateResponse | JSONResponse:
    """
    Change a saved converter: send the recipe its GET returned, changed, with its version.

    The converter is rebuilt with your rights through the API that creates one, and replaces the running one. Its
    name, its class or attack type, and who saved it stay the same.

    Returns:
        SavedEntryUpdateResponse | JSONResponse: The recipe as written, or a not-saveable problem response.
    """
    return await update_saved_entry_route_async(
        kind=RegistryRecipeKind.CONVERTERS, name=converter_id, body=body, request=request, running_only=True
    )


@router.post(
    "/preview",
    response_model=ConverterPreviewResponse,
    responses={
        400: {"model": ProblemDetail, "description": "Invalid converter configuration"},
        403: {
            "model": ProblemDetail,
            "description": "Administrator access is required to preview a `url` input, which the server fetches",
        },
    },
)
async def preview_conversion(  # pyrit-async-suffix-exempt
    *, body: ConverterPreviewRequest, request: Request
) -> ConverterPreviewResponse:
    """
    Preview conversion through a converter pipeline.

    Applies converters to the input and returns step-by-step results.
    Can use either converter_ids (existing instances) or inline converters.

    Returns:
        ConverterPreviewResponse: Original, converted values, and conversion steps.

    Raises:
        PermissionError: When a non-administrator previews a ``url`` input, which converters
            download from the server.
        HTTPException: 400 for an invalid pipeline, or 500 when conversion fails.
    """
    if body.original_value_data_type == "url" and not has_admin_access(request):
        raise PermissionError(
            "Previewing a 'url' input makes this server fetch the URL and requires administrator access."
        )
    service = get_converter_service()

    try:
        return await service.preview_conversion_async(request=body)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Converter preview failed: {str(e)}",
        ) from e
