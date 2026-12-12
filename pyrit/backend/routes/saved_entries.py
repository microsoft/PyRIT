# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Saved files of targets, converters, scorers, and techniques that couldn't be restored.

These routes answer while the runtime isn't ready, so an administrator can delete a file that keeps it from starting.
Delete an entry that was restored through its kind's own route, such as ``DELETE /api/converters/{id}``.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, status

from pyrit.backend.middleware.auth import require_admin
from pyrit.backend.models import ProblemDetail
from pyrit.backend.routes.common import delete_refusals_as_http
from pyrit.backend.services.saved_entries import delete_unrestored_entry_async
from pyrit.models import REGISTRY_NAME_PATTERN
from pyrit.models.catalog import RegistryRecipeKind

router = APIRouter(prefix="/saved-entries", tags=["saved-entries"], dependencies=[Depends(require_admin)])

SavedEntryName = Annotated[str, Path(pattern=REGISTRY_NAME_PATTERN, description="The saved entry's name")]


@router.delete(
    "/{kind}/{name}",
    status_code=status.HTTP_204_NO_CONTENT,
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
    source = getattr(request.app.state, "registry_recipes_source", None)
    with delete_refusals_as_http():
        deleted = await delete_unrestored_entry_async(
            kind=kind,
            name=name,
            expected_version=expected_version,
            recipes_source=source if isinstance(source, str) else None,
            runtime=getattr(request.app.state, "runtime_lifecycle", None),
        )
    if not deleted:
        singular = kind.value.removesuffix("s")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No saved {singular} named '{name}' is listed as failed to restore. Delete one that was restored "
            f"with DELETE /api/{kind.value}/{name}.",
        )
