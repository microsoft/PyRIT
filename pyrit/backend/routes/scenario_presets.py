# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Scenario preset API routes.

Presets are data, not code, so unlike custom initializers they are not gated behind
an ``allow_`` switch. Reads are open and mutations require an admin, matching how
the rest of the API treats shared, server-side configuration.

Route structure:
    GET    /api/scenario-presets                  — list every stored preset
    GET    /api/scenario-presets/{name}           — get one preset and its version
    POST   /api/scenario-presets                  — create a preset that must not exist
    PUT    /api/scenario-presets/{name}           — replace a preset the caller has read
    DELETE /api/scenario-presets/{name}           — delete a preset, optionally only at a read version
    POST   /api/scenario-presets/{name}/resolve   — combine a preset with launch fields
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse

from pyrit.backend.middleware.auth import current_user_name, require_admin
from pyrit.backend.models import (
    ProblemDetail,
    ScenarioPresetInUseProblemDetail,
    ScenarioPresetListResponse,
    ScenarioPresetResponse,
    UpdateScenarioPresetRequest,
)
from pyrit.backend.models.common import IdentifierStr
from pyrit.backend.models.scenario_presets import SCENARIO_PRESET_IN_USE_PROBLEM_TYPE
from pyrit.backend.services import get_scenario_preset_service
from pyrit.models import ResolveScenarioPresetRequest, ScenarioPreset
from pyrit.models.catalog import RunScenarioRequest
from pyrit.registry import ScenarioPresetConflictError, ScenarioPresetInUseError, ScenarioPresetNameRegisteredError

router = APIRouter(prefix="/scenario-presets", tags=["scenario-presets"])


def _not_found(name: str) -> HTTPException:
    """
    Create a not-found response for a missing preset.

    Args:
        name: The requested preset name.

    Returns:
        HTTPException: A not-found response naming the preset.
    """
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Scenario preset '{name}' not found")


def _in_use_response(*, error: ScenarioPresetInUseError, request: Request) -> JSONResponse:
    """
    Build the problem response for a delete refused because scenario suites use the preset.

    Args:
        error: The refusal, naming the suites that use the preset or can't be read to check.
        request: The incoming FastAPI request.

    Returns:
        JSONResponse: A 409 problem response of type ``SCENARIO_PRESET_IN_USE_PROBLEM_TYPE`` that lists the
            suites, so a client can name them without re-reading the suites.
    """
    problem = ScenarioPresetInUseProblemDetail(
        type=SCENARIO_PRESET_IN_USE_PROBLEM_TYPE,
        title="Scenario preset in use",
        status=status.HTTP_409_CONFLICT,
        detail=str(error),
        instance=str(request.url.path),
        suite_names=error.suite_names,
        unreadable_suite_names=error.unreadable_suite_names,
    )
    return JSONResponse(status_code=status.HTTP_409_CONFLICT, content=problem.model_dump(exclude_none=True))


async def _load_preset_or_404_async(name: str) -> ScenarioPresetResponse:
    """
    Read one preset, translating storage failures into HTTP responses.

    Args:
        name: The preset name.

    Returns:
        ScenarioPresetResponse: The stored preset, its version, and its advisory issues.

    Raises:
        HTTPException: 404 if no preset is stored, 400 for an illegal name, 503 if storage fails.
    """
    try:
        preset = await get_scenario_preset_service().get_preset_async(name=name)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None

    if preset is None:
        raise _not_found(name)
    return preset


@router.get("", response_model=ScenarioPresetListResponse)
async def list_scenario_presets(  # pyrit-async-suffix-exempt
    include_estimates: bool = Query(False, description="Opt in to each preset's own run-size estimate"),
) -> ScenarioPresetListResponse:
    """
    List every readable preset from the configured storage source.

    Presets that cannot be parsed are skipped rather than failing the listing.

    Args:
        include_estimates: Whether to size each preset. This is off by default because sizing
            constructs every scenario. The scenario estimate endpoint can size the returned
            definitions without listing storage again.

    Returns:
        ScenarioPresetListResponse: The configured source and the stored presets.
    """
    return await get_scenario_preset_service().list_presets_async(include_estimates=include_estimates)


@router.get(
    "/{name}",
    response_model=ScenarioPresetResponse,
    responses={404: {"model": ProblemDetail, "description": "Preset not found"}},
)
async def get_scenario_preset(name: IdentifierStr) -> ScenarioPresetResponse:  # pyrit-async-suffix-exempt
    """
    Get one preset and the version required to update it.

    Args:
        name: The preset name.

    Returns:
        ScenarioPresetResponse: The stored preset, its version, and its advisory issues.
    """
    return await _load_preset_or_404_async(name)


@router.post(
    "",
    response_model=ScenarioPresetResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_admin)],
    responses={
        409: {
            "model": ProblemDetail,
            "description": "A preset is already stored under this name, or the name is registered in code",
        },
    },
)
async def create_scenario_preset(  # pyrit-async-suffix-exempt
    *,
    preset: ScenarioPreset,
    author: Annotated[str | None, Depends(current_user_name)],
) -> ScenarioPresetResponse:
    """
    Create a preset that must not already exist.

    References that do not resolve in this deployment are reported on the response
    rather than rejected, so a preset authored elsewhere can still be stored here.

    An author supplied in the body is kept, so importing a preset written elsewhere
    preserves who wrote it; otherwise the signed-in user is recorded.

    Args:
        preset: The preset to create.
        author: The signed-in user, or None when the deployment has no authentication.

    Returns:
        ScenarioPresetResponse: The persisted preset, its version, and its advisory issues.
    """
    if preset.author is None and author is not None:
        preset = preset.model_copy(update={"author": author})

    try:
        return await get_scenario_preset_service().save_preset_async(preset=preset, expected_version=None)
    except ScenarioPresetNameRegisteredError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Scenario preset '{preset.name}' is registered in code and cannot be stored",
        ) from exc
    except ScenarioPresetConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Scenario preset '{preset.name}' already exists",
        ) from exc


@router.put(
    "/{name}",
    response_model=ScenarioPresetResponse,
    dependencies=[Depends(require_admin)],
    responses={
        400: {"model": ProblemDetail, "description": "Body name does not match the path"},
        409: {
            "model": ProblemDetail,
            "description": "The preset changed after it was read, or the name is registered in code",
        },
    },
)
async def update_scenario_preset(  # pyrit-async-suffix-exempt
    name: IdentifierStr,
    *,
    body: UpdateScenarioPresetRequest,
) -> ScenarioPresetResponse:
    """
    Replace a preset the caller has read.

    The update fails if the stored document no longer matches ``expected_version``,
    so a concurrent edit is reported instead of being silently overwritten.
    An omitted or null author preserves the stored author.

    Args:
        name: The preset name from the path, which is authoritative.
        body: The replacement preset and the version it is replacing.

    Returns:
        ScenarioPresetResponse: The persisted preset, its new version, and its advisory issues.

    Raises:
        HTTPException: 400 if the body names a different preset, 409 if the stored version
            moved or the name is registered in code.
    """
    if body.preset.name != name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Preset name '{body.preset.name}' does not match path '{name}'",
        )

    try:
        service = get_scenario_preset_service()
        preset = body.preset
        if preset.author is None:
            stored = await service.get_preset_async(name=name)
            if stored is not None:
                preset = preset.model_copy(update={"author": stored.preset.author})
        return await service.save_preset_async(preset=preset, expected_version=body.expected_version)
    except ScenarioPresetNameRegisteredError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Scenario preset '{name}' is registered in code and cannot be stored",
        ) from exc
    except ScenarioPresetConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Scenario preset '{name}' changed since it was read; re-read it and retry",
        ) from exc


@router.delete(
    "/{name}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
    dependencies=[Depends(require_admin)],
    responses={
        404: {"model": ProblemDetail, "description": "Preset not found"},
        409: {
            "model": ScenarioPresetInUseProblemDetail,
            "description": (
                f"The preset changed after it was read, or (type {SCENARIO_PRESET_IN_USE_PROBLEM_TYPE}) scenario "
                "suites use it or can't be read to check, named in suite_names and unreadable_suite_names"
            ),
        },
    },
)
async def delete_scenario_preset(  # pyrit-async-suffix-exempt
    name: IdentifierStr,
    *,
    request: Request,
    expected_version: str | None = Query(None, description="Delete only if the stored preset still has this version"),
) -> JSONResponse | None:
    """
    Delete one stored preset that no scenario suite uses.

    When the caller supplies ``expected_version`` the stored version must still match,
    so a delete confirmed against a stale read is reported instead of discarding an
    edit the caller never saw. A preset a suite still names is not deleted, because
    that suite could no longer launch, and neither is one while a stored suite can't
    be read to check.

    Args:
        name: The preset name.
        request: The incoming FastAPI request.
        expected_version: The version the caller read, or None to delete unconditionally.

    Returns:
        JSONResponse | None: The in-use problem response when suites use the preset, otherwise nothing.

    Raises:
        HTTPException: 404 if no preset is stored, 409 if the stored version moved, 400 for an
            illegal name, 503 if storage fails.
    """
    try:
        deleted = await get_scenario_preset_service().delete_preset_async(name=name, expected_version=expected_version)
    except ScenarioPresetInUseError as exc:
        return _in_use_response(error=exc, request=request)
    except ScenarioPresetConflictError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Scenario preset '{name}' changed since it was read; re-read it and retry",
        ) from None
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None

    if not deleted:
        raise _not_found(name)
    return None


@router.post(
    "/{name}/resolve",
    response_model=RunScenarioRequest,
    responses={
        404: {"model": ProblemDetail, "description": "Preset not found"},
        409: {"model": ProblemDetail, "description": "The preset changed after it was read"},
    },
)
async def resolve_scenario_preset(  # pyrit-async-suffix-exempt
    name: IdentifierStr,
    *,
    body: ResolveScenarioPresetRequest,
) -> RunScenarioRequest:
    """
    Combine a stored preset with the launch-owned fields it omits.

    The result is an ordinary run request for the existing ``POST /scenarios/runs``
    endpoint. Resolving here rather than in each client keeps one implementation of
    the merge, so the distinction between "unset" and "set to the default" cannot
    drift between callers.

    When the caller supplies ``expected_version`` the stored version must still match,
    so an edit landing between the preview and the launch is reported rather than
    quietly running a configuration the operator never confirmed.

    The preset's objective scorer is bound here. The body's initializers are copied
    into the result but do not run, so they cannot register that scorer first.

    Args:
        name: The preset name.
        body: The target and execution fields for this launch.

    Returns:
        RunScenarioRequest: The request to post to the scenario run endpoint.

    Raises:
        HTTPException: 404 if no preset is stored, 409 if the stored version moved,
            400 for an illegal name or a preset scorer that cannot be bound, 503 if storage fails.
    """
    try:
        resolved = await get_scenario_preset_service().resolve_run_request_async(name=name, launch=body)
    except ScenarioPresetConflictError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Scenario preset '{name}' changed since it was read; re-read it and retry",
        ) from None
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None

    if resolved is None:
        raise _not_found(name)
    return resolved
