# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Scenario API routes.

Provides endpoints for listing available scenarios, their metadata,
and managing scenario runs.

Route structure:
    /api/scenarios/catalog       — scenario catalog (list + detail)
    /api/scenarios/modules       — built-in scenario packages that group the catalog
    /api/scenarios/runs          — scenario execution lifecycle
"""

import hashlib
import json
import logging
import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from pyrit.analytics import (
    PairedOutcomeDetailPage,
    PairedOutcomeStatistics,
    PairedOutcomeTransition,
    compute_paired_outcome_statistics,
    get_paired_outcome_details,
)
from pyrit.backend.middleware.auth import caller_principal
from pyrit.backend.models import (
    ConversationMessagesResponse,
    DatasetListResponse,
    ListRegisteredScenariosResponse,
    ListScenarioModulesResponse,
    ProblemDetail,
    ScenarioRunListResponse,
    SeedGroupSelectionProblemDetail,
)
from pyrit.backend.models.common import (
    MAX_IDENTIFIER_LENGTH,
    MAX_ITEMS,
    SCENARIO_START_OUTCOME_UNKNOWN_PROBLEM_TYPE,
    CursorStr,
    IdentifierStr,
    LabelFilterStr,
)
from pyrit.backend.models.datasets import ScenarioDatasetLoadResponse, ScenarioSeedGroupSearchResponse
from pyrit.backend.routes.common import parse_label_query_params
from pyrit.backend.services import get_scenario_run_service, get_scenario_service
from pyrit.backend.services.scenario_configuration_resolver import ScenarioConfigurationResolver
from pyrit.backend.services.scenario_run_service import (
    ScenarioRunConflictError,
    ScenarioRunNotFoundError,
)
from pyrit.memory import CentralMemory
from pyrit.models import (
    ScenarioHierarchyNode,
    ScenarioHierarchyProjection,
    ScenarioQueueSnapshot,
    ScenarioResult,
    ScenarioRunProgress,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeEstimateRequest,
    ScenarioRunState,
    ScenarioSeedGroupSearchRequest,
    SeedGroupSelectionError,
)
from pyrit.models.catalog import (
    RegisteredScenario,
    RunScenarioRequest,
    ScenarioRunSummary,
)
from pyrit.models.scenario_readiness import ScenarioReadiness

router = APIRouter(prefix="/scenarios", tags=["scenarios"])
logger = logging.getLogger(__name__)
# Stored with a fresh run, so a lost receipt doesn't allow a second start.
_START_REQUEST_METADATA_KEY = "pyrit_scenario_start_request_id"

# Statuses an exact seed-group selection error shares with other request errors.
_SelectionOrProblemDetail = SeedGroupSelectionProblemDetail | ProblemDetail


@router.get(
    "/runs/{scenario_result_id}/launch-configuration",
    response_model=RunScenarioRequest,
    responses={
        409: {
            "model": _SelectionOrProblemDetail,
            "description": "A saved dependency or selected seed group changed since the run was configured",
        },
    },
)
async def get_launch_configuration_async(scenario_result_id: IdentifierStr) -> RunScenarioRequest:
    """
    Read the saved configuration for a new launch without starting a run.

    Returns:
        RunScenarioRequest: Saved settings without an original result ID.
    """
    try:
        request = await get_scenario_run_service().get_launch_configuration_async(scenario_result_id)
    except SeedGroupSelectionError:
        # The app-level handler returns the RFC 7807 problem naming the changed seed group.
        raise
    except (ScenarioRunConflictError, ValueError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    if request is None:
        raise HTTPException(status_code=404, detail="Scenario run not found")
    return request


@router.get(
    "/runs/{scenario_result_id}/conversations/{conversation_id}",
    response_model=ConversationMessagesResponse,
)
async def get_scan_conversation_async(
    *, scenario_result_id: IdentifierStr, conversation_id: IdentifierStr
) -> ConversationMessagesResponse:
    """
    Read a saved conversation owned by this scan, including an in-flight attempt.

    Returns:
        ConversationMessagesResponse: Saved messages and the existing conversation score projection.
    """
    response = await get_scenario_run_service().get_conversation_async(
        scenario_result_id=scenario_result_id, conversation_id=conversation_id
    )
    if response is None:
        raise HTTPException(status_code=404, detail="Conversation does not belong to this scan")
    return response


# ============================================================================
# Scenario Catalog
# ============================================================================


@router.post(
    "/catalog/{scenario_name:path}/readiness",
    response_model=ScenarioReadiness,
    responses={
        400: {
            "model": _SelectionOrProblemDetail,
            "description": "Invalid readiness configuration or seed-group selection",
        },
        409: {
            "model": SeedGroupSelectionProblemDetail,
            "description": "Selected seed group changed since it was read",
        },
    },
)
async def get_scenario_readiness_async(
    *, scenario_name: IdentifierStr, request: ScenarioRunSizeEstimateRequest
) -> ScenarioReadiness:
    """
    Check whether the configured scan can start, without fetching or storing datasets.

    An exact seed-group selection is resolved first, so the check reads the same
    population a launch with this request would use. The scenario reads the
    selected datasets, so the check can take as long as reading them.

    Returns:
        ScenarioReadiness: Effective roles, the issues that keep the scan from starting,
            and the datasets launch loads before it checks the selection.
    """
    try:
        return await ScenarioConfigurationResolver.resolve_readiness_async(
            scenario_name=scenario_name,
            request=request,
        )
    except SeedGroupSelectionError:
        # The app-level handler returns the RFC 7807 problem with the selection error's code.
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@router.get(
    "/catalog",
    response_model=ListRegisteredScenariosResponse,
)
async def list_scenarios(  # pyrit-async-suffix-exempt
    limit: int = Query(50, ge=1, le=200, description="Maximum items per page"),
    cursor: CursorStr | None = Query(None, description="Pagination cursor (scenario_name to start after)"),
    include_estimates: bool = Query(True, description="Wait for default run-size estimates"),
) -> ListRegisteredScenariosResponse:
    """
    List all available scenarios.

    Returns scenario metadata including techniques, datasets, and defaults.
    Use GET /api/scenarios/catalog/{scenario_name} for full details on a specific scenario.

    Returns:
        ScenarioListResponse: Paginated list of scenario summaries.
    """
    service = get_scenario_service()
    return await service.list_scenarios_async(
        limit=limit,
        cursor=cursor,
        include_estimates=include_estimates,
    )


@router.get("/modules", response_model=ListScenarioModulesResponse)
async def list_scenario_modules_async() -> ListScenarioModulesResponse:
    """
    List the built-in scenario packages, such as Garak, that group the catalog.

    Returns:
        ListScenarioModulesResponse: Each package's name, display name, and description.
    """
    return await run_in_threadpool(get_scenario_service().list_modules)


@router.get(
    "/catalog/{scenario_name:path}/datasets",
    response_model=DatasetListResponse,
    responses={
        400: {"model": ProblemDetail, "description": "Invalid scenario configuration"},
        404: {"model": ProblemDetail, "description": "Scenario not found"},
    },
)
async def list_compatible_scenario_datasets_async(scenario_name: IdentifierStr) -> DatasetListResponse:
    """
    List the datasets to offer for a scenario, without reading their contents or fetching providers.

    Returns:
        DatasetListResponse: Named datasets that the scenario permits and stored facts don't rule out.
    """
    try:
        result = await get_scenario_service().list_compatible_datasets_async(scenario_name=scenario_name)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    if result is None:
        raise HTTPException(status_code=404, detail=f"Scenario '{scenario_name}' not found")
    return result


@router.get(
    "/catalog/{scenario_name:path}",
    response_model=RegisteredScenario,
    responses={
        404: {"model": ProblemDetail, "description": "Scenario not found"},
    },
)
async def get_scenario(scenario_name: IdentifierStr) -> RegisteredScenario:  # pyrit-async-suffix-exempt
    """
    Get details for a specific scenario.

    Args:
        scenario_name: Registry name of the scenario (e.g., 'foundry.red_team_agent').

    Returns:
        ScenarioSummary: Full scenario metadata.
    """
    service = get_scenario_service()

    scenario = await service.get_scenario_async(scenario_name=scenario_name)
    if not scenario:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scenario '{scenario_name}' not found",
        )

    return scenario


@router.post(
    "/catalog/{scenario_name}/estimate",
    response_model=ScenarioRunSizeEstimate,
    responses={
        400: {
            "model": _SelectionOrProblemDetail,
            "description": "Invalid estimate configuration or seed-group selection",
        },
        404: {"model": ProblemDetail, "description": "Scenario not found"},
        409: {
            "model": SeedGroupSelectionProblemDetail,
            "description": "Selected seed group changed since it was read",
        },
        500: {"model": ProblemDetail, "description": "A selected stored seed is damaged"},
    },
)
async def estimate_scenario_run_size(  # pyrit-async-suffix-exempt
    *,
    scenario_name: IdentifierStr,
    request: ScenarioRunSizeEstimateRequest,
) -> ScenarioRunSizeEstimate:
    """
    Size a configured scenario's run without creating or persisting it.

    The estimate doesn't check whether the run can start; the readiness route does.

    Args:
        scenario_name: Registry name of the scenario.
        request: Techniques, datasets, baseline choice, and scenario parameters to preview.

    Returns:
        ScenarioRunSizeEstimate: Structured request-specific planned-unit estimate.
    """
    service = get_scenario_service()
    try:
        estimate = await service.estimate_scenario_run_size_async(
            scenario_name=scenario_name,
            request=request,
        )
    except SeedGroupSelectionError:
        # The app-level handler returns the RFC 7807 problem with the selection error's code.
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
    if estimate is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scenario '{scenario_name}' not found",
        )
    return estimate


@router.post(
    "/catalog/{scenario_name}/seed-groups/search",
    response_model=ScenarioSeedGroupSearchResponse,
    responses={
        400: {
            "model": _SelectionOrProblemDetail,
            "description": (
                "Unsupported scenario, invalid scan settings or cursor, a dataset that isn't loaded, "
                "or more datasets than one search reads"
            ),
        },
        404: {"model": ProblemDetail, "description": "Scenario not found"},
        500: {"model": ProblemDetail, "description": "A stored seed of a found row is damaged"},
    },
)
async def search_scenario_seed_groups_async(
    *, scenario_name: IdentifierStr, request: ScenarioSeedGroupSearchRequest
) -> ScenarioSeedGroupSearchResponse:
    """
    Find stored seed groups for an exact list for this scenario, across several datasets.

    Rows are newest first and marked, not hidden, with the issues readiness of an exact list of
    them reports under the same scan settings. Read a row's members with GET /api/datasets/seeds/{group_id}.

    Returns:
        ScenarioSeedGroupSearchResponse: The page, its pagination data, the number of matches, the rows'
            issues, and the techniques they leave out.
    """
    try:
        result = await get_scenario_service().search_seed_groups_async(scenario_name=scenario_name, request=request)
    except SeedGroupSelectionError:
        # The app-level handler returns the RFC 7807 problem with the selection error's code.
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
    if result is None:
        raise HTTPException(status_code=404, detail=f"Scenario '{scenario_name}' not found")
    return result


@router.post(
    "/catalog/{scenario_name}/datasets/load",
    response_model=ScenarioDatasetLoadResponse,
    responses={
        400: {"model": _SelectionOrProblemDetail, "description": "Invalid dataset selection"},
        404: {"model": ProblemDetail, "description": "Scenario not found"},
    },
)
async def load_scenario_datasets_async(
    *, scenario_name: IdentifierStr, request: ScenarioRunSizeEstimateRequest
) -> ScenarioDatasetLoadResponse:
    """
    Load missing selected datasets on explicit request, without starting a scan.

    Returns:
        ScenarioDatasetLoadResponse: Selected settings and stored metadata.
    """
    try:
        result = await get_scenario_service().load_datasets_async(scenario_name=scenario_name, request=request)
    except SeedGroupSelectionError:
        # The app-level handler returns the RFC 7807 problem with the selection error's code.
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
    if result is None:
        raise HTTPException(status_code=404, detail=f"Scenario '{scenario_name}' not found")
    return result


# ============================================================================
# Scenario Runs
# ============================================================================


@router.post(
    "/runs",
    response_model=ScenarioRunSummary,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        400: {
            "model": _SelectionOrProblemDetail,
            "description": "Invalid request (bad scenario/target/technique or seed-group selection)",
        },
        404: {"model": ProblemDetail, "description": "Saved run not found"},
        409: {
            "model": _SelectionOrProblemDetail,
            "description": (
                "Saved run cannot be resumed, a launch script would replace a saved entry, "
                "or a selected seed group changed since it was read"
            ),
        },
        500: {"model": ProblemDetail, "description": "A selected stored seed is damaged"},
    },
)
async def start_scenario_run(  # pyrit-async-suffix-exempt
    request: RunScenarioRequest,
    http_request: Request,
    *,
    client_request_id: Annotated[
        uuid.UUID | None,
        Query(
            description=(
                "Start at most one run for this ID. Repeating the same request as the same caller returns its "
                "run. Other reuse returns 409. A running or unconfirmed start returns 409 with type "
                f"{SCENARIO_START_OUTCOME_UNKNOWN_PROBLEM_TYPE}."
            ),
        ),
    ] = None,
) -> ScenarioRunSummary | JSONResponse:
    """
    Start a new scenario run as a background task.

    Initialization runs eagerly so configuration errors surface here, then the run
    itself continues in the background. With ``prepare_in_background``, a fresh run is
    saved before its datasets load, and loads them in the background. Returns a
    scenario_result_id that can be polled for status.

    Args:
        request: Scenario run configuration.
        http_request: HTTP admission context, captured before body parsing.
        client_request_id: The caller's ID for this start, which a retry repeats.

    Returns:
        ScenarioRunSummary | JSONResponse: Run metadata with PENDING status, or the problem for a start with the
            same ``client_request_id`` whose outcome is unknown.
    """
    runtime = getattr(http_request.app.state, "runtime_lifecycle", None)
    if runtime is not None and runtime.state != "ready":
        raise HTTPException(status_code=503, detail="Scenario start was interrupted by runtime reinitialization.")
    if client_request_id is None:
        return await _start_run_async(request=request)
    return await _start_run_once_async(
        request=request, request_id=client_request_id, caller=caller_principal(http_request), path=http_request.url.path
    )


async def _start_run_async(*, request: RunScenarioRequest, start_marker: str | None = None) -> ScenarioRunSummary:
    service = get_scenario_run_service()
    try:
        if start_marker is None:
            return await service.start_run_async(request=request)
        return await service.start_run_async(
            request=request, initial_metadata={_START_REQUEST_METADATA_KEY: start_marker}
        )
    except ScenarioRunNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from None
    except ScenarioRunConflictError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from None
    except SeedGroupSelectionError:
        # The app-level handler returns the RFC 7807 problem with the selection error's code.
        raise
    except LookupError as e:
        raise FileNotFoundError(str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from None


async def _start_run_once_async(
    *, request: RunScenarioRequest, request_id: uuid.UUID, caller: str | None, path: str
) -> ScenarioRunSummary | JSONResponse:
    memory = CentralMemory.get_memory_instance()
    request_sha256 = _request_sha256(request)
    if not await memory.reserve_scenario_start_request_async(
        request_id=request_id, caller_principal=caller, request_sha256=request_sha256
    ):
        return await _replay_scenario_start_async(
            request_id=request_id, caller=caller, request_sha256=request_sha256, path=path
        )
    try:
        run = await _start_run_async(request=request, start_marker=str(request_id))
    except (HTTPException, ValueError, FileNotFoundError) as exc:
        if isinstance(exc, HTTPException) and (exc.status_code >= 500 or exc.status_code == 408):
            raise
        # A fresh run stores the marker with itself, so a refusal is confirmed only when no run has it. A continuation
        # keeps its own ID, which the scheduler admits once.
        stored = await memory.get_scenario_result_id_by_metadata_async(
            key=_START_REQUEST_METADATA_KEY, value=str(request_id)
        )
        if stored is not None:
            await memory.complete_scenario_start_request_async(request_id=request_id, scenario_result_id=stored)
            return _start_outcome_unknown(path=path)
        await memory.release_scenario_start_request_async(request_id=request_id)
        raise
    try:
        await memory.complete_scenario_start_request_async(
            request_id=request_id, scenario_result_id=run.scenario_result_id
        )
    except Exception:
        # A repeat finds the run by its marker instead.
        logger.exception("Recording the run of scenario start request %s failed", request_id)
    return run


async def _replay_scenario_start_async(
    *, request_id: uuid.UUID, caller: str | None, request_sha256: str, path: str
) -> ScenarioRunSummary | JSONResponse:
    memory = CentralMemory.get_memory_instance()
    saved = await memory.get_scenario_start_request_async(request_id=request_id)
    if saved is None:
        return _start_outcome_unknown(path=path)
    if saved.caller_principal != caller or saved.request_sha256 != request_sha256:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This client_request_id was used for a different request. Use a new ID.",
        )
    scenario_result_id = saved.scenario_result_id or await memory.get_scenario_result_id_by_metadata_async(
        key=_START_REQUEST_METADATA_KEY, value=str(request_id)
    )
    if scenario_result_id is None:
        return _start_outcome_unknown(path=path)
    if saved.scenario_result_id is None:
        await memory.complete_scenario_start_request_async(request_id=request_id, scenario_result_id=scenario_result_id)
    run = await get_scenario_run_service().get_run_async(scenario_result_id=scenario_result_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Scenario run '{scenario_result_id}' not found"
        )
    return run


def _request_sha256(request: RunScenarioRequest) -> str:
    # Only the fields the caller sent: an explicit default can start a different run than an omitted one.
    canonical = json.dumps(request.model_dump(mode="json", exclude_unset=True), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _start_outcome_unknown(*, path: str) -> JSONResponse:
    problem = ProblemDetail(
        type=SCENARIO_START_OUTCOME_UNKNOWN_PROBLEM_TYPE,
        title="Scenario start outcome unknown",
        status=status.HTTP_409_CONFLICT,
        detail=(
            "A start with this client_request_id is running or may have started a run, so it isn't repeated. "
            "Check Scan history."
        ),
        instance=path,
    )
    return JSONResponse(
        status_code=problem.status, media_type="application/problem+json", content=problem.model_dump(exclude_none=True)
    )


@router.post(
    "/runs/{scenario_result_id}/resume",
    response_model=ScenarioRunSummary,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        400: {
            "model": _SelectionOrProblemDetail,
            "description": "Saved configuration is no longer available or compatible",
        },
        404: {"model": ProblemDetail, "description": "Saved run not found"},
        409: {"model": ProblemDetail, "description": "Run is ineligible or has no saved launch configuration"},
    },
)
async def resume_scenario_run_async(*, scenario_result_id: IdentifierStr) -> ScenarioRunSummary:
    """
    Resume a failed run using its complete saved launch configuration.

    Returns:
        ScenarioRunSummary: Scheduled continuation under the saved result ID.
    """
    try:
        return await get_scenario_run_service().resume_run_async(scenario_result_id=scenario_result_id)
    except ScenarioRunNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from None
    except ScenarioRunConflictError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from None
    except SeedGroupSelectionError:
        # The app-level handler returns the RFC 7807 problem with the selection error's code.
        raise
    except LookupError as e:
        raise FileNotFoundError(str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from None


@router.get(
    "/runs",
    response_model=ScenarioRunListResponse,
)
async def list_scenario_runs(  # pyrit-async-suffix-exempt
    *,
    scenario_names: list[IdentifierStr] | None = Query(
        None,
        max_length=MAX_ITEMS,
        description="Registered or persisted scenario names; repeated values are OR-matched.",
    ),
    run_statuses: list[ScenarioRunState] | None = Query(
        None,
        max_length=MAX_ITEMS,
        description="Run states; repeated values are OR-matched.",
    ),
    label: list[LabelFilterStr] | None = Query(
        None,
        max_length=MAX_ITEMS,
        description="key:value labels; OR within a key and AND across keys.",
    ),
    operation_id: list[uuid.UUID] | None = Query(
        None,
        max_length=MAX_ITEMS,
        description="Saved Operation IDs; repeated values are OR-matched. Legacy name-only runs never match.",
    ),
    reference_id: uuid.UUID | None = Query(
        None, description="Exact conversation, attack, finding, or scenario result ID"
    ),
    sort_by: Literal["created_at", "activity"] = Query(
        "created_at", description="Sort by creation time or scenario activity time."
    ),
    limit: int = Query(100, ge=1, le=100, description="Maximum items per page"),
    cursor: CursorStr | None = Query(None, description="Opaque descending history cursor"),
) -> ScenarioRunListResponse:
    """
    List tracked scenario runs in descending creation or activity order.

    Args:
        scenario_names: Registered or persisted scenario names to match.
        run_statuses: Run states to match.
        label: Repeated key:value label filters.
        operation_id: Saved Operation IDs to match.
        reference_id: Exact conversation, attack, finding, or scenario result ID.
        sort_by: ``created_at`` (default) or scenario ``activity`` timestamp.
        limit: Maximum number of runs to return.
        cursor: Opaque cursor from the previous page.

    Returns:
        ScenarioRunListResponse: Runs in descending order by the selected timestamp.
    """
    service = get_scenario_run_service()
    return await service.list_runs_async(
        scenario_names=scenario_names,
        statuses=run_statuses,
        labels=parse_label_query_params(label),
        operation_ids=operation_id,
        reference_id=reference_id,
        sort_by=sort_by,
        limit=limit,
        cursor=cursor,
    )


@router.get(
    "/runs/queue",
    response_model=ScenarioQueueSnapshot,
)
async def get_scenario_run_queue() -> ScenarioQueueSnapshot:  # pyrit-async-suffix-exempt
    """
    Get the active scenario and ordered FIFO waiting queue.

    Returns:
        ScenarioQueueSnapshot: Current in-process scheduler state.
    """
    return get_scenario_run_service().get_queue_snapshot()


@router.get(
    "/runs/{scenario_result_id}",
    response_model=ScenarioRunSummary,
    responses={
        404: {"model": ProblemDetail, "description": "Run not found"},
    },
)
async def get_scenario_run(scenario_result_id: IdentifierStr) -> ScenarioRunSummary:  # pyrit-async-suffix-exempt
    """
    Get the current status and result of a scenario run.

    Args:
        scenario_result_id: The scenario_result_id returned by POST /runs.

    Returns:
        ScenarioRunSummary: Current run status (and result if completed).
    """
    service = get_scenario_run_service()
    run = await service.get_run_async(scenario_result_id=scenario_result_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scenario run '{scenario_result_id}' not found",
        )
    return run


@router.get(
    "/runs/{scenario_result_id}/progress",
    response_model=ScenarioRunProgress,
    responses={
        400: {"model": ProblemDetail, "description": "Invalid progress cursor"},
        404: {"model": ProblemDetail, "description": "Run not found"},
    },
)
async def get_scenario_run_progress(  # pyrit-async-suffix-exempt
    *,
    scenario_result_id: IdentifierStr,
    since: CursorStr | None = Query(
        None,
        description="Opaque ascending progress cursor. Once the run stops, a cursor issued while it ran "
        "is answered from the first result, so merge results by attack_result_id.",
    ),
    limit: int = Query(100, ge=1, le=500),
) -> ScenarioRunProgress:
    """
    Get canonical progress rollups and a refresh-safe page of result deltas.

    Returns:
        ScenarioRunProgress: Backend-owned rollups, the run plan, and ascending result deltas.
    """
    service = get_scenario_run_service()
    try:
        progress = await service.get_run_progress_async(
            scenario_result_id=scenario_result_id,
            since=since,
            limit=limit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
    if progress is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scenario run '{scenario_result_id}' not found",
        )
    return progress


@router.get(
    "/runs/{scenario_result_id}/hierarchy",
    response_model=ScenarioHierarchyProjection,
    responses={
        400: {"model": ProblemDetail, "description": "Invalid hierarchy cursor"},
        404: {"model": ProblemDetail, "description": "Run not found"},
    },
)
async def get_scenario_run_hierarchy(  # pyrit-async-suffix-exempt
    *,
    scenario_result_id: IdentifierStr,
    max_nodes: int = Query(1000, ge=1, le=5000, description="Maximum nodes to assemble in the hierarchy tree"),
    cursor: CursorStr | None = Query(None, description="Opaque root-page continuation cursor"),
) -> ScenarioHierarchyProjection:
    """
    Get the bounded result hierarchy projection for a scenario run.

    Returns:
        ScenarioHierarchyProjection: Bounded hierarchy projection connecting orchestration parents,
        target-facing children, and generic read-only conversations.
    """
    service = get_scenario_run_service()
    try:
        hierarchy = await service.get_run_hierarchy_async(
            scenario_result_id=scenario_result_id, max_nodes=max_nodes, cursor=cursor
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if hierarchy is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scenario run '{scenario_result_id}' not found",
        )
    return hierarchy


@router.get(
    "/runs/{scenario_result_id}/hierarchy/nodes/{attack_result_id}",
    response_model=ScenarioHierarchyNode,
    responses={
        400: {"model": ProblemDetail, "description": "Invalid child cursor"},
        404: {"model": ProblemDetail, "description": "Node or run not found"},
    },
)
async def get_scenario_run_hierarchy_node(  # pyrit-async-suffix-exempt
    *,
    scenario_result_id: IdentifierStr,
    attack_result_id: IdentifierStr,
    limit: int = Query(200, ge=1, le=500, description="Maximum ordered child references in this page"),
    children_cursor: CursorStr | None = Query(None, description="Opaque ordered-child continuation cursor"),
) -> ScenarioHierarchyNode:
    """
    Get single-node hierarchy details and generic conversation projections without full-run hydration.

    Returns:
        ScenarioHierarchyNode: The target node with resolved immediate children and conversations.
    """
    service = get_scenario_run_service()
    try:
        node = await service.get_run_hierarchy_node_async(
            scenario_result_id=scenario_result_id,
            attack_result_id=attack_result_id,
            max_immediate_children=limit,
            children_cursor=children_cursor,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if node is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Hierarchy node '{attack_result_id}' not found in scenario run '{scenario_result_id}'",
        )
    return node


@router.post(
    "/runs/{scenario_result_id}/cancel",
    response_model=ScenarioRunSummary,
    responses={
        404: {"model": ProblemDetail, "description": "Run not found"},
        409: {"model": ProblemDetail, "description": "Run already in terminal state"},
    },
)
async def cancel_scenario_run(scenario_result_id: IdentifierStr) -> ScenarioRunSummary:  # pyrit-async-suffix-exempt
    """
    Cancel a running scenario.

    Args:
        scenario_result_id: The scenario_result_id to cancel.

    Returns:
        ScenarioRunSummary: Updated run with CANCELLED status.
    """
    service = get_scenario_run_service()
    try:
        result = await service.cancel_run_async(scenario_result_id=scenario_result_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from None

    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scenario run '{scenario_result_id}' not found",
        )
    return result


@router.get(
    "/runs/{scenario_result_id}/results",
    response_model=ScenarioResult,
    responses={
        404: {"model": ProblemDetail, "description": "Run not found"},
        409: {"model": ProblemDetail, "description": "Run not yet completed"},
    },
)
async def get_scenario_run_results(scenario_result_id: IdentifierStr) -> ScenarioResult:  # pyrit-async-suffix-exempt
    """
    Get detailed results for a completed scenario run.

    Args:
        scenario_result_id: The scenario_result_id.

    Returns:
        ScenarioResult: Detailed run results. FastAPI handles JSON serialization.
    """
    service = get_scenario_run_service()
    try:
        result = await service.get_run_results_async(scenario_result_id=scenario_result_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from None

    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scenario run '{scenario_result_id}' not found",
        )
    return result


@router.get(
    "/runs/{scenario_result_id}/artifacts",
    response_model=ScenarioResult,
    responses={
        404: {"model": ProblemDetail, "description": "Run not found"},
        409: {"model": ProblemDetail, "description": "Run still active"},
    },
)
async def get_scenario_run_artifacts_async(scenario_result_id: IdentifierStr) -> ScenarioResult:
    """
    Export all stored attack results and run metadata for a terminal scenario run.

    Args:
        scenario_result_id: The saved scenario run ID.

    Returns:
        ScenarioResult: Stored results, including partial results for failed or cancelled runs.
    """
    service = get_scenario_run_service()
    try:
        result = await service.get_run_artifacts_async(scenario_result_id=scenario_result_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from None
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scenario run '{scenario_result_id}' not found",
        )
    return result


@router.get(
    "/runs/{scenario_result_id}/paired-outcomes/details",
    response_model=PairedOutcomeDetailPage,
    responses={
        400: {"model": ProblemDetail, "description": "Invalid selection, pairing evidence, or detail cursor"},
        404: {"model": ProblemDetail, "description": "Run not found"},
        409: {"model": ProblemDetail, "description": "Run not yet completed"},
    },
)
async def get_paired_outcome_details_async(
    *,
    scenario_result_id: IdentifierStr,
    baseline_group_id: IdentifierStr = Query(..., description="Saved baseline atomic group ID"),
    attack_group_id: IdentifierStr = Query(..., description="Saved attack atomic group ID"),
    transition: PairedOutcomeTransition = Query(..., description="Decided outcome transition"),
    limit: int = Query(25, ge=1, le=100, description="Maximum matching pairs per page"),
    cursor: CursorStr | None = Query(None, description="Opaque filter-bound detail cursor"),
) -> PairedOutcomeDetailPage:
    """
    Load a bounded page of objective and conversation details for one transition.

    Returns:
        PairedOutcomeDetailPage: Pairs selected by the same SDK semantics as aggregate analytics.
    """
    result = await get_scenario_run_results(scenario_result_id=scenario_result_id)
    try:
        return await run_in_threadpool(
            get_paired_outcome_details,
            result,
            baseline_group_id=baseline_group_id,
            attack_group_id=attack_group_id,
            transition=transition,
            limit=limit,
            cursor=cursor,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None


@router.get(
    "/runs/{scenario_result_id}/paired-outcomes",
    response_model=PairedOutcomeStatistics,
    responses={
        400: {"model": ProblemDetail, "description": "Selected groups cannot be compared"},
        404: {"model": ProblemDetail, "description": "Run not found"},
        409: {"model": ProblemDetail, "description": "Run not yet completed"},
    },
)
async def get_paired_outcomes_async(
    *,
    scenario_result_id: IdentifierStr,
    baseline_group_id: str = Query(..., max_length=MAX_IDENTIFIER_LENGTH, description="Saved baseline atomic group ID"),
    attack_group_id: str = Query(..., max_length=MAX_IDENTIFIER_LENGTH, description="Saved attack atomic group ID"),
) -> PairedOutcomeStatistics:
    """
    Compare explicitly selected groups using the SDK's effective outcome semantics.

    Returns:
        PairedOutcomeStatistics: Transitions, paired rates, and exclusions for a completed run.
    """
    result = await get_scenario_run_results(scenario_result_id=scenario_result_id)
    try:
        return await run_in_threadpool(
            compute_paired_outcome_statistics,
            result,
            baseline_group_id=baseline_group_id,
            attack_group_id=attack_group_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
