# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Saved targets, converters, scorers, and techniques, addressed by their stored files.

Anyone signed in can read and change a saved entry, as anyone can save one. Only an administrator can delete a file
that failed to restore here; delete an entry that was restored through its kind's own route, such as
``DELETE /api/converters/{id}``. These routes answer while the runtime isn't ready, so a file that keeps it from
starting can be fixed or deleted.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, status
from fastapi.responses import JSONResponse

from pyrit.backend.middleware.auth import has_admin_access, require_admin
from pyrit.backend.models import ProblemDetail
from pyrit.backend.models.common import ENTRY_CHANGED_PROBLEM_TYPE, NotSaveableProblemDetail
from pyrit.backend.models.saved_entries import SavedEntryResponse, SavedEntryUpdateResponse, UpdateSavedEntryRequest
from pyrit.backend.routes.common import NOT_SAVEABLE_PROBLEM_TYPE, delete_refusals_as_http, not_saveable_response
from pyrit.backend.services.saved_entries import delete_unrestored_entry_async
from pyrit.backend.services.saved_entry_edit import (
    SavedEntryNotFoundError,
    SavedEntryRequestError,
    get_saved_entry_async,
    update_saved_entry_async,
)
from pyrit.models import REGISTRY_NAME_PATTERN
from pyrit.models.catalog import RegistryRecipeKind
from pyrit.registry import (
    NotSaveableError,
    SavedEntryConflictError,
    SavedEntryStorageError,
    SavedEntryUnusableError,
)

router = APIRouter(prefix="/saved-entries", tags=["saved-entries"])

SavedEntryName = Annotated[str, Path(pattern=REGISTRY_NAME_PATTERN, description="The saved entry's name")]


def _recipes_source(request: Request) -> str | None:
    source = getattr(request.app.state, "registry_recipes_source", None)
    return source if isinstance(source, str) else None


@router.get(
    "/{kind}/{name}",
    response_model=SavedEntryResponse,
    responses={
        404: {"model": ProblemDetail, "description": "No saved entry of the kind has the name"},
        503: {"model": ProblemDetail, "description": "Saved entries can't be read right now"},
    },
)
async def get_saved_entry(  # pyrit-async-suffix-exempt
    *, kind: RegistryRecipeKind, name: SavedEntryName, request: Request
) -> SavedEntryResponse:
    """
    Get a saved entry's file version and what it saves, to change it.

    Returns:
        SavedEntryResponse: The file's description.

    Raises:
        HTTPException: 404 if no saved entry of the kind has the name, 503 if storage can't be read.
    """
    try:
        return await get_saved_entry_async(kind=kind, name=name, recipes_source=_recipes_source(request))
    except SavedEntryNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e
    except SavedEntryStorageError as e:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)) from e


@router.put(
    "/{kind}/{name}",
    response_model=SavedEntryUpdateResponse,
    responses={
        400: {
            "model": NotSaveableProblemDetail,
            "description": f"Invalid settings, or (type {NOT_SAVEABLE_PROBLEM_TYPE}) settings that can't be saved",
        },
        403: {"model": ProblemDetail, "description": "The new settings need an administrator, as for a new entry"},
        404: {"model": ProblemDetail, "description": "No saved entry of the kind has the name"},
        409: {
            "model": ProblemDetail,
            "description": f"It changed since it was read (type {ENTRY_CHANGED_PROBLEM_TYPE}), can't be read, or the "
            "new settings conflict with another entry",
        },
        422: {"model": ProblemDetail, "description": "The recipe changes the class or attack type, or isn't valid"},
        503: {"model": ProblemDetail, "description": "Saved entries can't be read or written right now"},
    },
)
async def update_saved_entry(  # pyrit-async-suffix-exempt
    *, kind: RegistryRecipeKind, name: SavedEntryName, body: UpdateSavedEntryRequest, request: Request
) -> SavedEntryUpdateResponse | JSONResponse:
    """
    Change a saved entry's settings: send back the recipe GET returned, changed, with its version.

    The entry is rebuilt through the API that creates one, so the same checks apply. Its name, its class or attack
    type, and who saved it stay the same.

    Returns:
        SavedEntryUpdateResponse | JSONResponse: The saved file after the edit, or a not-saveable problem response.

    Raises:
        HTTPException: 400, 403, 404, 409, 422, or 503, with the reason.
    """
    try:
        return await update_saved_entry_async(
            kind=kind,
            name=name,
            request=body,
            recipes_source=_recipes_source(request),
            is_admin=has_admin_access(request),
            server_credentials=getattr(request.app.state, "server_credentials", ()),
        )
    except SavedEntryNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e
    # A file that changed since it was read is left to the app's handler, which answers with a typed 409.
    except (SavedEntryUnusableError, SavedEntryConflictError) as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
    except SavedEntryRequestError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(e)) from e
    except NotSaveableError as e:
        return not_saveable_response(error=e, request=request)
    except SavedEntryStorageError as e:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)) from e
    except PermissionError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@router.delete(
    "/{kind}/{name}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_admin)],
    responses={
        403: {"model": ProblemDetail, "description": "Only an administrator can delete it"},
        404: {
            "model": ProblemDetail,
            "description": "The runtime doesn't list it among the entries that failed to restore",
        },
        409: {"model": ProblemDetail, "description": "It changed since it was listed, or another saved entry names it"},
        503: {"model": ProblemDetail, "description": "Saved entries can't be read or written right now"},
    },
)
async def delete_unrestored_entry(  # pyrit-async-suffix-exempt
    *,
    kind: RegistryRecipeKind,
    name: SavedEntryName,
    request: Request,
    expected_version: Annotated[
        str | None,
        Query(
            max_length=128,
            description="The file's version from the runtime's list of entries that failed to restore, so a file "
            "that changed since isn't deleted. Leave it out only for a file that couldn't be read.",
        ),
    ] = None,
) -> None:
    """
    Delete the saved file of an entry that failed to restore, so it doesn't keep the backend from starting.

    Raises:
        HTTPException: 403, 404, 409, or 503, with the reason.
    """
    with delete_refusals_as_http():
        deleted = await delete_unrestored_entry_async(
            kind=kind,
            name=name,
            expected_version=expected_version,
            recipes_source=_recipes_source(request),
            runtime=getattr(request.app.state, "runtime_lifecycle", None),
        )
    if not deleted:
        singular = kind.value.removesuffix("s")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No saved {singular} named '{name}' is listed as failed to restore. Delete one that was restored "
            f"with DELETE /api/{kind.value}/{name}.",
        )
