# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Shared route helpers."""

from collections.abc import Generator
from contextlib import contextmanager
from typing import Annotated, Any, cast

from fastapi import HTTPException, Query, Request, status
from fastapi.responses import JSONResponse

from pyrit.backend.middleware.auth import AuthenticatedUser, has_admin_access
from pyrit.backend.models import ProblemDetail
from pyrit.backend.models.common import (
    ENTRY_CHANGED_PROBLEM_TYPE,
    IDENTITY_CHANGE_PROBLEM_TYPE,
    NotSaveableProblemDetail,
    validate_label_filter,
)
from pyrit.backend.models.saved_entries import SavedEntryResponse, SavedEntryUpdateResponse, UpdateSavedEntryRequest
from pyrit.backend.services.saved_entry_edit import (
    SavedEntryNotFoundError,
    get_saved_entry_async,
    update_saved_entry_async,
)
from pyrit.backend.services.target_service import TargetIdentityChangeError
from pyrit.exceptions import TargetUnhealthyError
from pyrit.models.catalog import RegistryRecipeKind, SavedEntryOwner
from pyrit.registry import (
    NotSaveableError,
    RegistryEntryInUseError,
    SavedEntryConflictError,
    SavedEntryEditError,
    SavedEntryStorageError,
    SavedEntryUnusableError,
)

# Problem type for an entry that can't be saved as asked but can still be created without saving it.
NOT_SAVEABLE_PROBLEM_TYPE = "/errors/not-saveable"

ExpectedHash = Annotated[
    str | None,
    Query(
        min_length=1,
        max_length=128,
        description="The entry's identifier hash as you read it, so an entry that changed since isn't deleted",
    ),
]

DELETE_ENTRY_RESPONSES: dict[int | str, dict[str, Any]] = {
    404: {"model": ProblemDetail, "description": "No entry you can see has the name"},
    409: {
        "model": ProblemDetail,
        "description": f"It changed since it was read (type {ENTRY_CHANGED_PROBLEM_TYPE}), or another saved entry "
        "names it",
    },
    503: {"model": ProblemDetail, "description": "Saved entries can't be read or written right now"},
}


SAVED_RECIPE_RESPONSES: dict[int | str, dict[str, Any]] = {
    404: {"model": ProblemDetail, "description": "No saved entry of the kind has the name"},
    503: {"model": ProblemDetail, "description": "Saved entries can't be read right now"},
}

UPDATE_SAVED_ENTRY_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {
        "model": NotSaveableProblemDetail,
        "description": f"Invalid settings, a running target that a test request shows can't be used with the new "
        f"settings, or (type {NOT_SAVEABLE_PROBLEM_TYPE}) settings that can't be saved",
    },
    403: {"model": ProblemDetail, "description": "The new settings need an administrator, as for a new entry"},
    404: {"model": ProblemDetail, "description": "No saved entry of the kind has the name"},
    409: {
        "model": ProblemDetail,
        "description": f"It changed since it was read (type {ENTRY_CHANGED_PROBLEM_TYPE}), can't be read, isn't a "
        "saved entry, or the new settings conflict with another entry, make saved entries use each other in a loop, "
        "or can't be used by a saved entry that uses it",
    },
    422: {
        "model": ProblemDetail,
        "description": "The recipe isn't valid or isn't one of the kind, or changes the class or attack type, the "
        "converter a copy copies, or who saved the entry",
    },
    503: {"model": ProblemDetail, "description": "Saved entries can't be read or written right now"},
}


def saved_entries_source(request: Request) -> str | None:
    """
    Return where this server stores saved entries.

    Args:
        request: The incoming FastAPI request.

    Returns:
        str | None: The configured folder or container, or None for the default folder.
    """
    source = getattr(request.app.state, "registry_recipes_source", None)
    return source if isinstance(source, str) else None


async def read_saved_entry_async(
    *, kind: RegistryRecipeKind, name: str, request: Request, running_only: bool
) -> SavedEntryResponse:
    """
    Describe a saved entry's file for a route, as both the kind routes and the saved-entries routes do.

    Args:
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's name.
        request (Request): The incoming FastAPI request.
        running_only (bool): Whether only a running saved entry the caller can see counts, as on each kind's route.

    Returns:
        SavedEntryResponse: The file's version, problem, and recipe.

    Raises:
        HTTPException: 404 if no saved entry of the kind has the name, 503 if storage can't be read.
    """
    try:
        return await get_saved_entry_async(
            kind=kind, name=name, recipes_source=saved_entries_source(request), running_only=running_only
        )
    except SavedEntryNotFoundError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error
    except SavedEntryStorageError as error:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)) from error


async def update_saved_entry_route_async(
    *,
    kind: RegistryRecipeKind,
    name: str,
    body: UpdateSavedEntryRequest,
    request: Request,
    running_only: bool,
    require_same_identity: bool = False,
) -> SavedEntryUpdateResponse | JSONResponse:
    """
    Replace a saved entry's recipe for a route, as both the kind routes and the saved-entries routes do.

    The entry is rebuilt with the caller's rights, through the API that creates one. A file that changed since it was
    read is left to the app's handler, which answers with a typed 409.

    Args:
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's name.
        body (UpdateSavedEntryRequest): The version the caller read and the new recipe.
        request (Request): The incoming FastAPI request.
        running_only (bool): Whether only a running saved entry the caller can see counts, as on each kind's route.
        require_same_identity (bool): Whether to refuse settings that would change a running target's identity.
            Defaults to False.

    Returns:
        SavedEntryUpdateResponse | JSONResponse: The recipe as written, or a not-saveable or identity-change problem
            response.

    Raises:
        HTTPException: 400, 403, 404, 409, 422, or 503, with the reason.
    """
    try:
        return await update_saved_entry_async(
            kind=kind,
            name=name,
            request=body,
            recipes_source=saved_entries_source(request),
            is_admin=has_admin_access(request),
            server_credentials=getattr(request.app.state, "server_credentials", ()),
            upload_directory=cast("str | None", getattr(request.app.state, "target_upload_directory", None)),
            running_only=running_only,
            require_same_identity=require_same_identity,
        )
    except SavedEntryNotFoundError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error
    except TargetIdentityChangeError as error:
        problem = ProblemDetail(
            type=IDENTITY_CHANGE_PROBLEM_TYPE,
            title="Would change the identity",
            status=status.HTTP_409_CONFLICT,
            detail=str(error),
            instance=str(request.url.path),
        )
        return JSONResponse(status_code=status.HTTP_409_CONFLICT, content=problem.model_dump(exclude_none=True))
    except (SavedEntryUnusableError, SavedEntryConflictError) as error:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error
    except SavedEntryEditError as error:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(error)) from error
    except NotSaveableError as error:
        return not_saveable_response(error=error, request=request)
    except SavedEntryStorageError as error:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)) from error
    except TargetUnhealthyError as error:
        raise unhealthy_target_http_error(error=error, outcome="wasn't changed") from error
    except PermissionError as error:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error


def unhealthy_target_http_error(*, error: TargetUnhealthyError, outcome: str) -> HTTPException:
    """
    Build the 400 a route answers with when a test request shows that a target it would register can't be used.

    Args:
        error (TargetUnhealthyError): Why the target can't be used.
        outcome (str): What happened to the request, such as "wasn't created".

    Returns:
        HTTPException: A 400 with each reason, and how whoever runs the server turns the check off.
    """
    reasons = " ".join(health.reason for _, health in error.unhealthy_targets)
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=(
            f"The target {outcome}, because a test request shows it can't be used. {reasons} If the check is wrong, "
            "whoever runs the server can turn health checks off with 'target_health_checks: false' in its PyRIT "
            "configuration."
        ),
    )


@contextmanager
def delete_refusals_as_http() -> Generator[None, None, None]:
    """
    Turn a refused delete into the HTTP error the delete routes answer with.

    An entry that changed since it was read is left to the app's handler, which answers with a typed 409.

    Yields:
        None: While the delete runs.

    Raises:
        HTTPException: 409 if another saved entry names the entry, 503 if saved entries can't be read or written.
    """
    try:
        yield
    except RegistryEntryInUseError as error:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error
    except SavedEntryStorageError as error:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)) from error


def parse_label_query_params(label_params: list[str] | None) -> dict[str, list[str]] | None:
    """
    Parse repeated ``key:value`` label query parameters.

    Returns:
        dict[str, list[str]] | None: Labels grouped with OR-within-key semantics.

    Raises:
        ValueError: If a label filter has no ``:`` separator or a part is too long.
    """
    labels: dict[str, list[str]] = {}
    for param in label_params or []:
        key, _, value = validate_label_filter(param).partition(":")
        labels.setdefault(key.strip(), []).append(value.strip())
    return labels or None


def saved_entry_owner_from_request(request: Request) -> SavedEntryOwner | None:
    """
    Return the signed-in user to record on a saved entry.

    Args:
        request: The incoming FastAPI request.

    Returns:
        SavedEntryOwner | None: The user's object ID and name, or None when sign-in is off.
    """
    user = getattr(request.state, "user", None)
    if not isinstance(user, AuthenticatedUser):
        return None
    return SavedEntryOwner(oid=user.oid, name=user.name or user.email)


def not_saveable_response(*, error: NotSaveableError, request: Request) -> JSONResponse:
    """
    Build the problem response for an entry that can't be saved as asked.

    Args:
        error: Why the entry can't be saved.
        request: The incoming FastAPI request.

    Returns:
        JSONResponse: A 400 problem response of type ``NOT_SAVEABLE_PROBLEM_TYPE``, with the cause alone in
            ``not_saveable_reason``.
    """
    problem = NotSaveableProblemDetail(
        type=NOT_SAVEABLE_PROBLEM_TYPE,
        title="Can't be saved",
        status=status.HTTP_400_BAD_REQUEST,
        detail=str(error),
        not_saveable_reason=error.cause,
        instance=str(request.url.path),
    )
    return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content=problem.model_dump(exclude_none=True))
