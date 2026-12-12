# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Saved targets, converters, scorers, and techniques that failed to restore, addressed by their stored files.

A saved file that couldn't be restored keeps the runtime from becoming ready, so an administrator reads, fixes, or
deletes it here, by the name the runtime lists in ``restore_failures``. These routes answer while the runtime isn't
ready, and only for listed names. Read, change, or delete an entry that was restored through its kind's own route,
such as ``GET /api/converters/{id}/recipe``, ``PUT /api/converters/{id}``, and ``DELETE /api/converters/{id}``.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, status
from fastapi.responses import JSONResponse

from pyrit.backend.middleware.auth import require_admin
from pyrit.backend.models import ProblemDetail
from pyrit.backend.models.saved_entries import SavedEntryResponse, SavedEntryUpdateResponse, UpdateSavedEntryRequest
from pyrit.backend.routes.common import (
    SAVED_RECIPE_RESPONSES,
    UPDATE_SAVED_ENTRY_RESPONSES,
    delete_refusals_as_http,
    read_saved_entry_async,
    saved_entries_source,
    update_saved_entry_route_async,
)
from pyrit.backend.services.saved_entries import delete_unrestored_entry_async
from pyrit.models import REGISTRY_NAME_PATTERN
from pyrit.models.catalog import RegistryRecipeKind

# Only administrators see the list of entries that failed to restore, so only they read, fix, or delete them here.
router = APIRouter(
    prefix="/saved-entries",
    tags=["saved-entries"],
    dependencies=[Depends(require_admin)],
    responses={403: {"model": ProblemDetail, "description": "Only an administrator can use these routes"}},
)

SavedEntryName = Annotated[str, Path(pattern=REGISTRY_NAME_PATTERN, description="The saved entry's name")]


def _refuse_unlisted(*, request: Request, kind: RegistryRecipeKind, name: str, use: str) -> None:
    """
    Refuse a name the runtime doesn't list as failed to restore.

    Raises:
        HTTPException: 404, pointing to the kind's own route.
    """
    runtime = getattr(request.app.state, "runtime_lifecycle", None)
    if runtime is not None and any(
        (failure.kind, failure.name) == (kind, name) for failure in runtime.restore_failures
    ):
        return
    singular = kind.value.removesuffix("s")
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"No saved {singular} named '{name}' is listed as failed to restore. {use} one that was restored "
        f"through /api/{kind.value}/{name}.",
    )


@router.get("/{kind}/{name}", response_model=SavedEntryResponse, responses=SAVED_RECIPE_RESPONSES)
async def get_saved_entry(  # pyrit-async-suffix-exempt
    *, kind: RegistryRecipeKind, name: SavedEntryName, request: Request
) -> SavedEntryResponse:
    """
    Get the file version, problem, and recipe of an entry that failed to restore, to fix it.

    Returns:
        SavedEntryResponse: The file's description.

    Raises:
        HTTPException: 404 if the runtime doesn't list it or no saved entry of the kind has the name, 503 if storage
            can't be read.
    """
    _refuse_unlisted(request=request, kind=kind, name=name, use="Read")
    return await read_saved_entry_async(kind=kind, name=name, request=request, running_only=False)


@router.put("/{kind}/{name}", response_model=SavedEntryUpdateResponse, responses=UPDATE_SAVED_ENTRY_RESPONSES)
async def update_saved_entry(  # pyrit-async-suffix-exempt
    *, kind: RegistryRecipeKind, name: SavedEntryName, body: UpdateSavedEntryRequest, request: Request
) -> SavedEntryUpdateResponse | JSONResponse:
    """
    Fix the file of an entry that failed to restore: send the recipe GET returned, changed, with its version.

    The entry is built through the API that creates one, so the same checks apply, then only saved; the next apply
    or restart restores it. Its name, its class or attack type, and who saved it stay the same.

    Returns:
        SavedEntryUpdateResponse | JSONResponse: The recipe as written, or a not-saveable problem response.
    """
    _refuse_unlisted(request=request, kind=kind, name=name, use="Change")
    return await update_saved_entry_route_async(kind=kind, name=name, body=body, request=request, running_only=False)


@router.delete(
    "/{kind}/{name}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={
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
            recipes_source=saved_entries_source(request),
            runtime=getattr(request.app.state, "runtime_lifecycle", None),
        )
    if not deleted:
        singular = kind.value.removesuffix("s")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No saved {singular} named '{name}' is listed as failed to restore. Delete one that was restored "
            f"with DELETE /api/{kind.value}/{name}.",
        )
