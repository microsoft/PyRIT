# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Shared route helpers."""

from collections.abc import Generator
from contextlib import contextmanager
from typing import Annotated, Any

from fastapi import HTTPException, Query, Request, status
from fastapi.responses import JSONResponse

from pyrit.backend.middleware.auth import AuthenticatedUser
from pyrit.backend.models import ProblemDetail
from pyrit.backend.models.common import ENTRY_CHANGED_PROBLEM_TYPE, NotSaveableProblemDetail, validate_label_filter
from pyrit.models import WorkItemPublishRequester
from pyrit.models.catalog import SavedEntryOwner
from pyrit.registry import NotSaveableError, RegistryEntryInUseError, SavedEntryStorageError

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


def work_item_publish_requester_from_request(request: Request) -> WorkItemPublishRequester | None:
    """
    Return the signed-in user that a finding publish is for.

    Args:
        request: The incoming FastAPI request.

    Returns:
        WorkItemPublishRequester | None: The user's name and email, each None when Microsoft Graph gave none, or None
            when sign-in is off.
    """
    user = getattr(request.state, "user", None)
    if not isinstance(user, AuthenticatedUser):
        return None
    return WorkItemPublishRequester(name=user.name or None, email=user.email or None)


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
