# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Target API routes.

Provides endpoints for managing target instances.
Target types are set at app startup via initializers - you cannot add new types at runtime.
"""

from typing import cast

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse

from pyrit.backend.middleware.auth import has_admin_access
from pyrit.backend.models import (
    CreateTargetRequest,
    ProblemDetail,
    TargetListResponse,
    UpdateTargetCredentialsRequest,
)
from pyrit.backend.models.common import (
    IDENTITY_CHANGE_PROBLEM_TYPE,
    CursorStr,
    IdentifierStr,
    NotSaveableProblemDetail,
    SaveabilityResponse,
)
from pyrit.backend.models.saved_entries import SavedEntryResponse, SavedEntryUpdateResponse, UpdateSavedTargetRequest
from pyrit.backend.models.targets import (
    DetectTargetCapabilitiesRequest,
    TargetSaveabilityRequest,
    TargetTypeResponse,
    UnregisteredTarget,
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
    unhealthy_target_http_error,
    update_saved_entry_route_async,
)
from pyrit.backend.services import get_target_service
from pyrit.backend.services.target_service import CredentialUpdateConflictError
from pyrit.exceptions import TargetUnhealthyError
from pyrit.models.catalog import RegistryRecipeKind, TargetInstance
from pyrit.prompt_target.common.discover_target_capabilities import CapabilityDiscoveryError
from pyrit.registry import (
    NotSaveableError,
    SavedEntryConflictError,
    SavedEntryStorageError,
    delete_registry_entry_async,
)
from pyrit.registry.instance_registry import RegistryNameTakenError

router = APIRouter(prefix="/targets", tags=["targets"])


@router.post(
    "/{target_registry_name}/detect-capabilities",
    response_model=TargetInstance,
    responses={
        400: {"model": ProblemDetail, "description": "Target cannot be probed safely"},
        404: {"model": ProblemDetail, "description": "Target not found"},
        409: {"model": ProblemDetail, "description": "Target changed or detection is already running"},
        502: {"model": ProblemDetail, "description": "Capability detection was inconclusive"},
        504: {"model": ProblemDetail, "description": "Capability detection timed out"},
    },
)
async def detect_capabilities_async(
    target_registry_name: IdentifierStr, body: DetectTargetCapabilitiesRequest
) -> TargetInstance:
    """
    Run live checks and automatically update a registered target.

    Returns:
        TargetInstance: The updated live target.
    """
    try:
        return await get_target_service().detect_capabilities_async(
            target_registry_name=target_registry_name, expected_hash=body.expected_hash
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except CapabilityDiscoveryError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(
            status_code=504, detail="Capability detection timed out; capabilities were not changed."
        ) from exc


@router.post(
    "/{target_registry_name}/check-health",
    response_model=TargetInstance,
    responses={
        404: {"model": ProblemDetail, "description": "Target not found"},
    },
)
async def check_health_async(target_registry_name: IdentifierStr) -> TargetInstance:
    """
    Check now whether a registered target can be used, and return it with the result.

    The result is the target's ``health``: healthy when the target answered; unhealthy when the provider rejected
    its credentials, has no such model or deployment, or couldn't be reached; inconclusive otherwise. An unhealthy
    target is still returned with 200. A target whose class takes test requests is sent one, even when health checks
    are turned off for runs, and it can incur charges. A round robin is checked through its inner targets, each sent
    one when its class takes them. Any other target is checked through what its requests showed.

    Returns:
        TargetInstance: The target with the check's result in its health.
    """
    target = await get_target_service().check_health_async(target_registry_name=target_registry_name)
    if target is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Target '{target_registry_name}' not found")
    return target


def _target_upload_directory(request: Request) -> str | None:
    """
    Return the folder the server lets API-created targets upload files from.

    Args:
        request: The incoming FastAPI request.

    Returns:
        str | None: The configured folder, or None when the server configures none.
    """
    # RuntimeLifecycle sets this from the validated server config, always as str | None.
    return cast("str | None", getattr(request.app.state, "target_upload_directory", None))


@router.get(
    "",
    response_model=TargetListResponse,
    responses={
        500: {"model": ProblemDetail, "description": "Internal server error"},
    },
)
async def list_targets(  # pyrit-async-suffix-exempt
    limit: int = Query(50, ge=1, le=200, description="Maximum items per page"),
    cursor: CursorStr | None = Query(None, description="Pagination cursor (target_registry_name)"),
) -> TargetListResponse:
    """
    List target instances with pagination.

    Returns paginated target instances.

    Returns:
        TargetListResponse: Paginated list of target instances.
    """
    service = get_target_service()
    return await service.list_targets_async(limit=limit, cursor=cursor)


@router.get(
    "/types",
    response_model=TargetTypeResponse,
    responses={
        500: {"model": ProblemDetail, "description": "Internal server error"},
    },
)
async def list_target_types(request: Request) -> TargetTypeResponse:  # pyrit-async-suffix-exempt
    """
    List target types projected from ``TargetRegistry`` metadata.

    Returns:
        TargetTypeResponse: Available target types and build parameters.
    """
    service = get_target_service()
    return await service.list_target_types_async(
        upload_directory=_target_upload_directory(request),
        server_credentials=getattr(request.app.state, "server_credentials", ()),
    )


@router.post(
    "/saveability",
    response_model=SaveabilityResponse,
    responses={
        400: {"model": ProblemDetail, "description": "Invalid target type or parameters"},
        403: {
            "model": ProblemDetail,
            "description": "Administrator access is required to create this target",
        },
    },
)
async def check_target_saveability(  # pyrit-async-suffix-exempt
    *,
    body: TargetSaveabilityRequest,
    request: Request,
) -> SaveabilityResponse:
    """
    Say whether a target could be saved as asked, without building or saving it.

    Only the type, parameters, auth mode, and server credential are checked, by create's parameter, permission, and
    save checks. The name and registration options aren't checked, and the target isn't built, so its constructor's
    own checks don't run: a null reason means the save checks pass, not that creating the target succeeds.

    Returns:
        SaveabilityResponse: Why the target can't be saved, or no reason when the save checks pass.
    """
    try:
        return await get_target_service().check_saveability_async(
            request=body,
            upload_directory=_target_upload_directory(request),
            is_admin=has_admin_access(request),
            server_credentials=getattr(request.app.state, "server_credentials", ()),
        )
    except PermissionError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@router.post(
    "",
    response_model=TargetInstance | UnregisteredTarget,
    status_code=status.HTTP_201_CREATED,
    responses={
        400: {
            "model": NotSaveableProblemDetail,
            "description": (
                "Invalid target type or parameters, a target that a test request shows can't be used, or (type "
                f"{NOT_SAVEABLE_PROBLEM_TYPE}) a target that can't be saved as asked but can be created without "
                "saving it"
            ),
        },
        403: {
            "model": ProblemDetail,
            "description": "Administrator access is required to run model repository code or to use the "
            "server's stored credentials, or a private target was requested without a signed-in caller",
        },
        409: {
            "model": ProblemDetail,
            "description": "A registered target has the name, or, for a target to save, a saved target has it",
        },
        503: {"model": ProblemDetail, "description": "Saved targets can't be written right now"},
    },
)
async def create_target(
    *,
    body: CreateTargetRequest,
    request: Request,
) -> TargetInstance | UnregisteredTarget | JSONResponse:  # pyrit-async-suffix-exempt
    """
    Create a new target instance.

    Instantiates a target with the given type and parameters. Registration is
    optional; unregistered responses contain no reusable object handle.

    Note: Sensitive parameters (API keys, tokens) are filtered from the response. A
    target is shared unless ``private`` is true or it is built on the caller's private
    targets; supplying credentials doesn't make it private. A private target's credentials
    can be updated later by its creator, a shared target's only when
    ``allow_credential_updates`` is true. A target to register is first sent one test request,
    unless health checks are turned off. If the provider rejects its credentials, has no such
    model or deployment, or can't be reached, the request fails with 400 and nothing is
    registered or saved, since every request to the target would fail. Otherwise the response
    reports the result in ``health``.

    Returns:
        TargetInstance | UnregisteredTarget | JSONResponse: A named instance or an unregistered descriptor,
            or the problem response for a target that can't be saved as asked.
    """
    service = get_target_service()

    try:
        return await service.create_target_async(
            request=body,
            upload_directory=_target_upload_directory(request),
            is_admin=has_admin_access(request),
            owner=saved_entry_owner_from_request(request) if body.persist else None,
            recipes_source=getattr(request.app.state, "registry_recipes_source", None),
            server_credentials=getattr(request.app.state, "server_credentials", ()),
            check_health=True,
        )
    except NotSaveableError as e:
        return not_saveable_response(error=e, request=request)
    except (SavedEntryConflictError, RegistryNameTakenError) as e:
        # RegistryNameTakenError is a ValueError, and a taken name is a 409 whether or not the target is saved.
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
    except SavedEntryStorageError as e:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)) from e
    except TargetUnhealthyError as e:
        raise unhealthy_target_http_error(error=e, outcome="wasn't created") from e
    except PermissionError as e:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(e),
        ) from e
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create target: {str(e)}",
        ) from e


@router.get(
    "/{target_registry_name}",
    response_model=TargetInstance,
    responses={
        404: {"model": ProblemDetail, "description": "Target not found"},
    },
)
async def get_target(
    target_registry_name: IdentifierStr,
) -> TargetInstance:  # pyrit-async-suffix-exempt
    """
    Get a target instance by registry name.

    Returns:
        TargetInstance: The target instance details.
    """
    service = get_target_service()

    target = await service.get_target_async(target_registry_name=target_registry_name)
    if not target:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Target '{target_registry_name}' not found",
        )

    return target


@router.delete("/{target_registry_name}", status_code=status.HTTP_204_NO_CONTENT, responses=DELETE_ENTRY_RESPONSES)
async def delete_target(  # pyrit-async-suffix-exempt
    *, target_registry_name: IdentifierStr, request: Request, expected_hash: ExpectedHash = None
) -> None:
    """
    Delete a target for everyone, with its saved file if it was saved.

    A startup target comes back when the configuration is applied again or the backend restarts.

    Raises:
        HTTPException: 404 if no target you can see has the name, 409 if it changed since it was read or a saved
            entry names it, or 503 if saved entries can't be read or written.
    """
    with delete_refusals_as_http():
        removed = await delete_registry_entry_async(
            kind=RegistryRecipeKind.TARGETS,
            name=target_registry_name,
            expected_hash=expected_hash,
            source=getattr(request.app.state, "registry_recipes_source", None),
        )
    if removed is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Target '{target_registry_name}' not found")


@router.get("/{target_registry_name}/recipe", response_model=SavedEntryResponse, responses=SAVED_RECIPE_RESPONSES)
async def get_saved_target_recipe(  # pyrit-async-suffix-exempt
    *, target_registry_name: IdentifierStr, request: Request
) -> SavedEntryResponse:
    """
    Get a saved target's recipe and its file version, to change it with PUT on the target.

    Returns:
        SavedEntryResponse: The file's version, problem, and recipe.

    Raises:
        HTTPException: 404 if no saved target you can see has the name, 503 if storage can't be read.
    """
    return await read_saved_entry_async(
        kind=RegistryRecipeKind.TARGETS, name=target_registry_name, request=request, running_only=True
    )


@router.put(
    "/{target_registry_name}",
    response_model=SavedEntryUpdateResponse,
    responses={
        **UPDATE_SAVED_ENTRY_RESPONSES,
        409: {
            **UPDATE_SAVED_ENTRY_RESPONSES[409],
            "description": f"{UPDATE_SAVED_ENTRY_RESPONSES[409]['description']}; or, with require_same_identity, the "
            f"new settings would change the target's identity (type {IDENTITY_CHANGE_PROBLEM_TYPE})",
        },
    },
)
async def update_saved_target(  # pyrit-async-suffix-exempt
    *, target_registry_name: IdentifierStr, body: UpdateSavedTargetRequest, request: Request
) -> SavedEntryUpdateResponse | JSONResponse:
    """
    Change a saved target: send the recipe its GET returned, changed, with its version.

    The target is rebuilt with your rights through the API that creates one, and replaces the running one. As a new
    target is, it's first sent one test request, unless health checks are off, and one that can't be used is
    refused with 400, leaving the saved and running target as they were. Its name, its class or attack type, and who
    saved it stay the same. With ``require_same_identity``, settings that would change its identity, which existing
    chats are tied to, are refused with a typed 409 before any of that.

    Returns:
        SavedEntryUpdateResponse | JSONResponse: The recipe as written, or a not-saveable or identity-change problem
            response.
    """
    return await update_saved_entry_route_async(
        kind=RegistryRecipeKind.TARGETS,
        name=target_registry_name,
        body=body,
        request=request,
        running_only=True,
        require_same_identity=body.require_same_identity,
    )


@router.put(
    "/{target_registry_name}/credentials",
    response_model=TargetInstance,
    responses={
        400: {
            "model": ProblemDetail,
            "description": "A value can't be sent, or the change would alter how the target authenticates",
        },
        403: {
            "model": ProblemDetail,
            "description": "No signed-in caller, or the target is saved or doesn't allow credential updates",
        },
        404: {"model": ProblemDetail, "description": "Target not found"},
        409: {"model": ProblemDetail, "description": "The target isn't private or shared as the request expects"},
    },
)
async def update_target_credentials(
    *,
    target_registry_name: IdentifierStr,
    body: UpdateTargetCredentialsRequest,
) -> TargetInstance:  # pyrit-async-suffix-exempt
    """
    Replace a target's API key or request headers in place.

    Works on a target created with credential updates allowed: your private target (private
    targets allow them by default), or a shared target that allows them, which anyone signed in
    can update. Everything using the target sends the new values with its next request; the
    target's identity, configuration, and authentication mode don't change. Values are never
    returned.

    Returns:
        TargetInstance: The updated target.
    """
    try:
        target = await get_target_service().update_credentials_async(
            target_registry_name=target_registry_name, request=body
        )
    except PermissionError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e)) from e
    except CredentialUpdateConflictError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Target '{target_registry_name}' not found",
        )
    return target
