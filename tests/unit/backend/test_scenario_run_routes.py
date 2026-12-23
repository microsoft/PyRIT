# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Tests for scenario run API routes.
"""

import asyncio
from contextlib import nullcontext
from datetime import UTC, datetime
from threading import get_ident
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient, Response

import pyrit.backend.services.scenario_run_service as _svc_mod
from pyrit import _compatibility
from pyrit.backend.main import app
from pyrit.backend.models import PaginationInfo, ScenarioRunListResponse
from pyrit.backend.routes.scenarios import get_scenario_run_progress, list_scenario_runs
from pyrit.backend.services import ScenarioRunService
from pyrit.backend.services.scenario_run_service import ScenarioRunConflictError, ScenarioRunNotFoundError
from pyrit.memory import MemoryInterface
from pyrit.models import (
    SCENARIO_RUN_PLAN_METADATA_KEY,
    AttackOutcome,
    AttackResult,
    MessagePiece,
    ScenarioProgressCounts,
    ScenarioProgressHeader,
    ScenarioProgressSummary,
    ScenarioQueueEntry,
    ScenarioQueueSnapshot,
    ScenarioResult,
    ScenarioRunListItem,
    ScenarioRunPlan,
    ScenarioRunProgress,
    ScenarioRunState,
    Score,
)
from pyrit.models.catalog import RunScenarioRequest, ScenarioRunSummary
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.mocks import (
    get_mock_scorer_identifier,
    get_mock_target_identifier,
    make_scenario_result,
    make_sequential_attack_results,
)

OPERATION_ID = UUID(int=7)


@pytest.fixture
def client(compatibility_headers: dict[str, str]) -> TestClient:
    """Create a test client for the FastAPI app."""
    return TestClient(app, headers=compatibility_headers)


@pytest.fixture(autouse=True)
def clear_service_cache():
    """Clear the service singleton between tests."""
    _svc_mod._service_instance = None
    yield
    _svc_mod._service_instance = None


def _mock_run_response(
    *,
    run_id: str = "test-run-id",
    scenario_name: str = "foundry.red_team_agent",
    run_status: ScenarioRunState = ScenarioRunState.CREATED,
) -> ScenarioRunSummary:
    """Create a mock ScenarioRunResponse."""
    return ScenarioRunSummary(
        scenario_result_id=run_id,
        scenario_name=scenario_name,
        status=run_status,
        created_at=datetime(2025, 1, 1, tzinfo=UTC),
        updated_at=datetime(2025, 1, 1, tzinfo=UTC),
        error=None,
    )


START_BODY = {"scenario_name": "foundry.red_team_agent", "target_name": "my_target"}
REQUEST_ID = UUID(int=42)
UNKNOWN_OUTCOME = "/errors/scenario-start-outcome-unknown"


def _storing_start(memory: MemoryInterface, *, error: Exception | None = None) -> AsyncMock:
    """Store a fresh run with the start's metadata, as the run service does, then refuse it or return it."""

    async def start_async(*, request: RunScenarioRequest, initial_metadata: dict[str, Any]) -> ScenarioRunSummary:
        result = make_scenario_result(
            objective_target_identifier=get_mock_target_identifier(), attack_results={}, metadata=dict(initial_metadata)
        )
        await memory.add_scenario_results_to_memory_async(scenario_results=[result])
        if error is not None:
            raise error
        return _mock_run_response(run_id=str(result.id))

    return AsyncMock(side_effect=start_async)


def _run_service(start: AsyncMock) -> MagicMock:
    return MagicMock(
        spec=ScenarioRunService,
        start_run_async=start,
        get_run_async=AsyncMock(
            side_effect=lambda *, scenario_result_id: _mock_run_response(run_id=scenario_result_id)
        ),
    )


async def _post_with_id_async(headers: dict[str, str], *, body: dict[str, Any] = START_BODY) -> Response:
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test", headers=headers) as client:
        return await client.post("/api/scenarios/runs", params={"client_request_id": str(REQUEST_ID)}, json=body)


class TestStartScenarioRunRoute:
    """Tests for POST /api/scenarios/runs."""

    def test_missing_operation_returns_404_problem_detail(self, client: TestClient) -> None:
        service = MagicMock(start_run_async=AsyncMock(side_effect=LookupError("Operation missing")))
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service", return_value=service):
            response = client.post(
                "/api/scenarios/runs",
                json={
                    "scenario_name": "foundry.red_team_agent",
                    "target_name": "target",
                    "operation_id": "00000000-0000-0000-0000-000000000001",
                },
            )
        assert response.status_code == 404
        assert response.json()["detail"] == "Operation missing"
        assert response.json()["status"] == 404

    def test_start_run_returns_202(self, client: TestClient) -> None:
        """Test that a valid request returns 202 Accepted."""
        mock_response = _mock_run_response()

        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_service = MagicMock()
            mock_service.start_run_async = AsyncMock(return_value=mock_response)
            mock_get.return_value = mock_service

            response = client.post(
                "/api/scenarios/runs",
                json={"scenario_name": "foundry.red_team_agent", "target_name": "my_target"},
            )

        assert response.status_code == status.HTTP_202_ACCEPTED
        data = response.json()
        assert data["scenario_result_id"] == "test-run-id"
        assert data["status"] == "CREATED"

    def test_start_run_invalid_scenario_returns_400(self, client: TestClient) -> None:
        """Test that an invalid scenario returns 400."""
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_service = MagicMock()
            mock_service.start_run_async = AsyncMock(side_effect=ValueError("'bad.scenario' not found in registry."))
            mock_get.return_value = mock_service

            response = client.post(
                "/api/scenarios/runs",
                json={"scenario_name": "bad.scenario", "target_name": "my_target"},
            )

        assert response.status_code == status.HTTP_400_BAD_REQUEST
        assert "not found" in response.json()["detail"]

    def test_start_run_missing_required_fields_returns_422(self, client: TestClient) -> None:
        """Test that missing required fields returns 422."""
        response = client.post("/api/scenarios/runs", json={})
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    def test_start_run_with_all_options(self, client: TestClient) -> None:
        """Test that all optional fields are accepted."""
        mock_response = _mock_run_response()

        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_service = MagicMock()
            mock_service.start_run_async = AsyncMock(return_value=mock_response)
            mock_get.return_value = mock_service

            response = client.post(
                "/api/scenarios/runs",
                json={
                    "scenario_name": "foundry.red_team_agent",
                    "target_name": "my_target",
                    "initializers": ["target", "load_datasets"],
                    "techniques": ["base64", "rot13"],
                    "dataset_names": ["harmful_content"],
                    "max_dataset_size": 50,
                    "max_concurrency": 5,
                    "max_retries": 2,
                    "labels": {"team": "red"},
                    "scenario_params": {"max_turns": 10, "threshold": 0.8},
                    "initializer_args": {"target": {"endpoint": "https://example.com"}},
                },
            )

        assert response.status_code == status.HTTP_202_ACCEPTED

    def test_start_jailbreak_run_preserves_explicit_selection_and_params(self, client: TestClient) -> None:
        """The route parses the exact Jailbreak selection without adding catalog defaults."""
        mock_response = _mock_run_response()

        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_service = MagicMock()
            mock_service.start_run_async = AsyncMock(return_value=mock_response)
            mock_get.return_value = mock_service

            response = client.post(
                "/api/scenarios/runs",
                json={
                    "scenario_name": "airt.jailbreak",
                    "target_name": "my_target",
                    "techniques": ["prompt_sending"],
                    "include_baseline": False,
                    "scenario_params": {
                        "num_jailbreaks": 2,
                        "num_jailbreak_attempts": 1,
                    },
                },
            )

        assert response.status_code == status.HTTP_202_ACCEPTED
        request = mock_service.start_run_async.await_args.kwargs["request"]
        assert request.techniques == ["prompt_sending"]
        assert request.include_baseline is False
        assert request.scenario_params == {
            "num_jailbreaks": 2,
            "num_jailbreak_attempts": 1,
        }


@pytest.mark.usefixtures("patch_central_database")
class TestStartScenarioRunWithClientRequestId:
    """POST /api/scenarios/runs?client_request_id=... starts at most one run per ID."""

    async def test_repeat_returns_the_first_run_async(
        self, *, sqlite_instance: MemoryInterface, compatibility_headers: dict[str, str]
    ) -> None:
        start = _storing_start(sqlite_instance)
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service", return_value=_run_service(start)):
            first = await _post_with_id_async(compatibility_headers)
            repeat = await _post_with_id_async(compatibility_headers)

        assert (first.status_code, repeat.status_code) == (202, 202)
        assert repeat.json()["scenario_result_id"] == first.json()["scenario_result_id"]
        start.assert_awaited_once()

    @pytest.mark.parametrize("reuse", ["another body", "explicit default", "another caller"])
    async def test_reuse_for_another_request_is_refused_async(
        self, *, sqlite_instance: MemoryInterface, compatibility_headers: dict[str, str], reuse: str
    ) -> None:
        start = _storing_start(sqlite_instance)
        body = {
            "another body": {**START_BODY, "target_name": "other_target"},
            "explicit default": {**START_BODY, "prepare_in_background": False},
        }.get(reuse, START_BODY)
        caller = "entra:tenant:other" if reuse == "another caller" else "local"
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service", return_value=_run_service(start)):
            await _post_with_id_async(compatibility_headers)
            with patch("pyrit.backend.routes.scenarios.caller_principal", return_value=caller):
                reused = await _post_with_id_async(compatibility_headers, body=body)

        assert reused.status_code == status.HTTP_409_CONFLICT
        assert reused.json().get("type") != UNKNOWN_OUTCOME
        start.assert_awaited_once()

    async def test_confirmed_refusal_releases_the_id_async(
        self, *, sqlite_instance: MemoryInterface, compatibility_headers: dict[str, str]
    ) -> None:
        start = AsyncMock(side_effect=[ValueError("'bad.scenario' not found in registry."), _mock_run_response()])
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service", return_value=_run_service(start)):
            refused = await _post_with_id_async(compatibility_headers)
            retried = await _post_with_id_async(compatibility_headers)

        assert (refused.status_code, retried.status_code) == (400, 202)
        assert start.await_count == 2

    async def test_unknown_failure_is_never_repeated_async(
        self, *, sqlite_instance: MemoryInterface, compatibility_headers: dict[str, str]
    ) -> None:
        start = AsyncMock(side_effect=RuntimeError("The connection dropped."))
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service", return_value=_run_service(start)):
            failed = await _post_with_id_async(compatibility_headers)
            repeat = await _post_with_id_async(compatibility_headers)

        assert failed.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        assert (repeat.status_code, repeat.json()["type"]) == (409, UNKNOWN_OUTCOME)
        start.assert_awaited_once()

    @pytest.mark.parametrize("lost", ["receipt", "refusal after storing the run"])
    async def test_repeat_finds_a_stored_run_without_its_receipt_async(
        self, *, sqlite_instance: MemoryInterface, compatibility_headers: dict[str, str], lost: str
    ) -> None:
        start = _storing_start(sqlite_instance, error=ValueError("Late refusal.") if lost != "receipt" else None)
        losing_receipt = patch.object(
            sqlite_instance, "complete_scenario_start_request_async", side_effect=RuntimeError("Receipt lost.")
        )
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service", return_value=_run_service(start)):
            with losing_receipt if lost == "receipt" else nullcontext():
                first = await _post_with_id_async(compatibility_headers)
            repeat = await _post_with_id_async(compatibility_headers)

        assert first.status_code == (202 if lost == "receipt" else 409)
        assert repeat.status_code == 202
        stored = await sqlite_instance.get_scenario_results_async()
        assert [str(result.id) for result in stored] == [repeat.json()["scenario_result_id"]]
        start.assert_awaited_once()

    async def test_concurrent_repeat_is_not_started_async(
        self, *, sqlite_instance: MemoryInterface, compatibility_headers: dict[str, str]
    ) -> None:
        entered, finish = asyncio.Event(), asyncio.Event()

        async def start_slowly_async(**_: Any) -> ScenarioRunSummary:
            entered.set()
            await finish.wait()
            return _mock_run_response()

        start = AsyncMock(side_effect=start_slowly_async)
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service", return_value=_run_service(start)):
            first = asyncio.create_task(_post_with_id_async(compatibility_headers))
            await asyncio.wait_for(entered.wait(), TEST_WATCHDOG_SECONDS)
            concurrent = await _post_with_id_async(compatibility_headers)
            finish.set()
            started = await first

        assert (concurrent.status_code, concurrent.json()["type"]) == (409, UNKNOWN_OUTCOME)
        assert started.status_code == 202
        start.assert_awaited_once()


class TestResumeScenarioRunRoute:
    """The bodyless resume route uses only the saved result ID."""

    def test_resume_returns_same_run_id(self, client: TestClient) -> None:
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as get_service:
            service = get_service.return_value
            service.resume_run_async = AsyncMock(
                return_value=_mock_run_response(run_id="saved-id", run_status=ScenarioRunState.QUEUED)
            )
            response = client.post("/api/scenarios/runs/saved-id/resume")
        assert response.status_code == 202
        assert response.json()["scenario_result_id"] == "saved-id"
        assert response.json()["status"] == "QUEUED"
        service.resume_run_async.assert_awaited_once_with(scenario_result_id="saved-id")

    def test_resume_has_no_get_preflight(self, client: TestClient) -> None:
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as get_service:
            response = client.get("/api/scenarios/runs/saved-id/resume")
            get_service.assert_not_called()
        assert response.status_code == 405

    def test_resume_schema_has_no_body_or_preflight(self) -> None:
        schema = app.openapi()
        path = schema["paths"]["/api/scenarios/runs/{scenario_result_id}/resume"]
        assert set(path) == {"post"}
        assert "requestBody" not in path["post"]
        assert [(parameter["name"], parameter["in"]) for parameter in path["post"]["parameters"]] == [
            ("scenario_result_id", "path"),
            (_compatibility.COMPATIBILITY_HEADER, "header"),
        ]
        assert "ResumeScenarioRunRequest" not in schema["components"]["schemas"]
        assert "ScenarioResumeOptions" not in schema["components"]["schemas"]

    @pytest.mark.parametrize(
        ("path", "status_code"),
        [
            ("/api/scenarios/catalog/{scenario_name}/estimate", "400"),
            ("/api/scenarios/catalog/{scenario_name}/datasets/load", "400"),
            ("/api/scenarios/runs", "400"),
            ("/api/scenarios/runs", "409"),
            ("/api/scenarios/runs/{scenario_result_id}/resume", "400"),
        ],
    )
    def test_selection_errors_are_declared_in_schema(self, *, path: str, status_code: str) -> None:
        response = app.openapi()["paths"][path]["post"]["responses"][status_code]
        refs = {option["$ref"] for option in response["content"]["application/json"]["schema"]["anyOf"]}
        assert refs == {
            "#/components/schemas/SeedGroupSelectionProblemDetail",
            "#/components/schemas/ProblemDetail",
        }

    @pytest.mark.parametrize(
        ("error", "expected_status"),
        [
            (ScenarioRunNotFoundError("Run not found"), 404),
            (ScenarioRunConflictError("Already scheduled"), 409),
            (ValueError("Target configuration changed"), 400),
        ],
    )
    def test_resume_errors_are_explicit(self, *, client: TestClient, error: Exception, expected_status: int) -> None:
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as get_service:
            service = get_service.return_value
            service.resume_run_async = AsyncMock(side_effect=error)
            response = client.post("/api/scenarios/runs/saved-id/resume")
        assert response.status_code == expected_status
        assert response.json()["detail"] == str(error)

    def test_older_run_returns_409_without_initialization(self, client: TestClient) -> None:
        stored = make_scenario_result(scenario_run_state=ScenarioRunState.FAILED, attack_results={})
        with patch.object(_svc_mod.CentralMemory, "get_memory_instance") as get_memory:
            get_memory.return_value.get_scenario_result_header_async = AsyncMock(return_value=stored)
            service = _svc_mod.ScenarioRunService()
        with (
            patch("pyrit.backend.routes.scenarios.get_scenario_run_service", return_value=service),
            patch.object(service, "_prepare_run_async") as prepare,
        ):
            response = client.post(f"/api/scenarios/runs/{stored.id}/resume")
            prepare.assert_not_called()
        assert response.status_code == 409
        assert "older run" in response.json()["detail"]
        assert "cannot be resumed through the GUI" in response.json()["detail"]


class TestListScenarioRunsRoute:
    """Tests for GET /api/scenarios/runs."""

    def test_list_runs_returns_200(self, client: TestClient) -> None:
        """Test that list runs returns 200 with empty list."""
        route_thread: list[int] = []
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_service = MagicMock()
            mock_service.list_runs_async = AsyncMock(
                side_effect=lambda **_: (
                    route_thread.append(get_ident())
                    or ScenarioRunListResponse(
                        items=[],
                        pagination=PaginationInfo(limit=100, has_more=False),
                    )
                )
            )
            mock_get.return_value = mock_service

            request_thread = get_ident()
            response = client.get("/api/scenarios/runs")

        assert response.status_code == status.HTTP_200_OK
        assert response.json()["items"] == []
        mock_service.list_runs_async.assert_called_once_with(
            scenario_names=None,
            statuses=None,
            labels=None,
            operation_ids=None,
            reference_id=None,
            sort_by="created_at",
            limit=100,
            cursor=None,
        )
        assert route_thread[0] != request_thread

    def test_list_runs_rejects_unbounded_limit(self, client: TestClient) -> None:
        response = client.get("/api/scenarios/runs?limit=101")

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    async def test_list_runs_requires_keyword_arguments(self) -> None:
        """Test that route parameters cannot be passed positionally."""
        with pytest.raises(TypeError, match="positional"):
            await list_scenario_runs(None, None, None, 100, None)  # ty: ignore[too-many-positional-arguments]

    def test_list_runs_returns_multiple_runs(self, client: TestClient) -> None:
        """Test that list runs returns all tracked runs."""
        runs = [
            ScenarioRunListItem.model_validate(_mock_run_response(run_id="run-1").model_dump()),
            ScenarioRunListItem.model_validate(
                _mock_run_response(run_id="run-2", run_status=ScenarioRunState.IN_PROGRESS).model_dump()
            ),
        ]

        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_service = MagicMock()
            mock_service.list_runs_async = AsyncMock(
                return_value=ScenarioRunListResponse(
                    items=runs,
                    pagination=PaginationInfo(limit=100, has_more=False),
                )
            )
            mock_get.return_value = mock_service

            response = client.get("/api/scenarios/runs")

        assert response.status_code == status.HTTP_200_OK
        assert len(response.json()["items"]) == 2

    def test_list_runs_passes_repeated_filters_and_labels(self, client: TestClient) -> None:
        """Test that history query parameters preserve repeated values."""
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_service = MagicMock()
            mock_service.list_runs_async = AsyncMock(
                return_value=ScenarioRunListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=10, has_more=False),
                )
            )
            mock_get.return_value = mock_service

            response = client.get(
                "/api/scenarios/runs"
                "?scenario_names=first&scenario_names=second"
                "&run_statuses=IN_PROGRESS&run_statuses=FAILED"
                "&label=operator%3Aalice&label=operator%3Abob&label=team%3Asafety"
                f"&operation_id={OPERATION_ID}&reference_id={OPERATION_ID}&sort_by=activity&limit=10&cursor=opaque"
            )

        assert response.status_code == status.HTTP_200_OK
        mock_service.list_runs_async.assert_called_once_with(
            scenario_names=["first", "second"],
            statuses=[ScenarioRunState.IN_PROGRESS, ScenarioRunState.FAILED],
            labels={"operator": ["alice", "bob"], "team": ["safety"]},
            operation_ids=[OPERATION_ID],
            reference_id=OPERATION_ID,
            sort_by="activity",
            limit=10,
            cursor="opaque",
        )

    def test_list_runs_rejects_non_uuid_id(self, client: TestClient) -> None:
        response = client.get("/api/scenarios/runs?reference_id=free-text")
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


class TestScenarioRunQueueRoute:
    """Tests for GET /api/scenarios/runs/queue."""

    def test_queue_returns_active_and_ordered_entries(self, client: TestClient) -> None:
        now = datetime(2025, 1, 1, tzinfo=UTC)
        snapshot = ScenarioQueueSnapshot(
            revision=4,
            snapshot_at=now,
            active=ScenarioQueueEntry(
                scenario_result_id="active",
                scenario_name="ActiveScenario",
                scenario_registry_name="active.scenario",
                state=ScenarioRunState.IN_PROGRESS,
                created_at=now,
                enqueued_at=now,
                started_at=now,
            ),
            queued=[
                ScenarioQueueEntry(
                    scenario_result_id="queued",
                    scenario_name="QueuedScenario",
                    scenario_registry_name="queued.scenario",
                    state=ScenarioRunState.QUEUED,
                    position=1,
                    created_at=now,
                    enqueued_at=now,
                )
            ],
        )
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_get.return_value.get_queue_snapshot.return_value = snapshot

            response = client.get("/api/scenarios/runs/queue")

        assert response.status_code == status.HTTP_200_OK
        assert response.json()["active"]["scenario_result_id"] == "active"
        assert response.json()["queued"][0]["position"] == 1


class TestGetScenarioRunRoute:
    """Tests for GET /api/scenarios/runs/{id}."""

    def test_get_run_returns_200(self, client: TestClient) -> None:
        """Test that getting an existing run returns 200."""
        mock_response = _mock_run_response(run_status=ScenarioRunState.IN_PROGRESS)

        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_service = MagicMock()
            mock_service.get_run_async = AsyncMock(return_value=mock_response)
            mock_get.return_value = mock_service

            response = client.get("/api/scenarios/runs/test-run-id")

        assert response.status_code == status.HTTP_200_OK
        assert response.json()["status"] == "IN_PROGRESS"
        mock_service.get_run_async.assert_awaited_once_with(scenario_result_id="test-run-id")
        mock_service.snapshot_active_run.assert_not_called()

    def test_get_run_not_found_returns_404(self, client: TestClient) -> None:
        """Test that getting a non-existent run returns 404."""
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_service = MagicMock()
            mock_service.get_run_async = AsyncMock(return_value=None)
            mock_get.return_value = mock_service

            response = client.get("/api/scenarios/runs/nonexistent")

        assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_get_run_with_forward_version_plan_returns_legacy_detail(self, client: TestClient) -> None:
        attack_result = AttackResult(
            conversation_id="conversation-1",
            objective="objective",
            outcome=AttackOutcome.SUCCESS,
            timestamp=datetime(2025, 1, 1, tzinfo=UTC),
            attribution_data={"parent_collection": "legacy attack"},
        )
        db_result = make_scenario_result(
            scenario_name="foundry.red_team_agent",
            attack_results={"legacy attack": [attack_result]},
            metadata={
                SCENARIO_RUN_PLAN_METADATA_KEY: {
                    "version": 2,
                    "atomic_groups": [],
                    "seed_groups": [],
                }
            },
        )
        memory = MagicMock(spec=MemoryInterface)
        memory.get_scenario_results_async = AsyncMock(return_value=[db_result])
        memory.get_attack_results_async = AsyncMock(return_value=[])
        with patch.object(_svc_mod.CentralMemory, "get_memory_instance", return_value=memory):
            service = _svc_mod.ScenarioRunService()

        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service", return_value=service):
            response = client.get(f"/api/scenarios/runs/{db_result.id}")

        assert response.status_code == status.HTTP_200_OK
        assert response.json()["planned_total_available"] is False
        assert response.json()["total_attacks"] == 1
        assert response.json()["completed_attacks"] == 1
        assert response.json()["techniques_used"] == ["legacy attack"]

    def test_progress_invalid_cursor_returns_400(self, client: TestClient) -> None:
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_service = MagicMock()
            mock_service.get_run_progress_async = AsyncMock(
                side_effect=ValueError("Malformed scenario progress cursor.")
            )
            mock_get.return_value = mock_service

            response = client.get("/api/scenarios/runs/test-run-id/progress?since=bad")

        assert response.status_code == status.HTTP_400_BAD_REQUEST
        assert response.json()["detail"] == "Malformed scenario progress cursor."

    def test_progress_returns_compact_plan_response(self, client: TestClient) -> None:
        progress = ScenarioRunProgress(
            run=ScenarioProgressHeader(
                scenario_result_id="test-run-id",
                scenario_name="TestScenario",
                scenario_registry_name="test.scenario",
                scenario_version=1,
                status=ScenarioRunState.IN_PROGRESS,
                created_at=datetime(2025, 1, 1, tzinfo=UTC),
            ),
            plan=ScenarioRunPlan(
                scenario_registry_name="test.scenario",
                atomic_groups=[],
                seed_groups=[],
            ),
            summary=ScenarioProgressSummary(
                overall=ScenarioProgressCounts(
                    completed=0,
                    planned=0,
                    succeeded=0,
                    errors=0,
                    retries=0,
                )
            ),
            plan_complete=True,
        )
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_service = MagicMock()
            mock_service.get_run_progress_async = AsyncMock(return_value=progress)
            mock_get.return_value = mock_service

            response = client.get("/api/scenarios/runs/test-run-id/progress?limit=25")

        assert response.status_code == status.HTTP_200_OK
        assert response.json()["plan"]["scenario_registry_name"] == "test.scenario"
        mock_service.get_run_progress_async.assert_awaited_once_with(
            scenario_result_id="test-run-id",
            since=None,
            limit=25,
        )
        mock_service.snapshot_active_run.assert_not_called()

    def test_progress_not_found_returns_404(self, client: TestClient) -> None:
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_get.return_value.get_run_progress_async = AsyncMock(return_value=None)

            response = client.get("/api/scenarios/runs/nonexistent/progress")

        assert response.status_code == status.HTTP_404_NOT_FOUND

    async def test_progress_supports_direct_keyword_call(self) -> None:
        progress = ScenarioRunProgress(
            run=ScenarioProgressHeader(
                scenario_result_id="test-run-id",
                scenario_name="TestScenario",
                scenario_registry_name="test.scenario",
                scenario_version=1,
                status=ScenarioRunState.IN_PROGRESS,
                created_at=datetime(2025, 1, 1, tzinfo=UTC),
            ),
            plan=ScenarioRunPlan(
                scenario_registry_name="test.scenario",
                atomic_groups=[],
                seed_groups=[],
            ),
            summary=ScenarioProgressSummary(
                overall=ScenarioProgressCounts(
                    completed=0,
                    planned=0,
                    succeeded=0,
                    errors=0,
                    retries=0,
                )
            ),
            plan_complete=True,
        )
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_service = MagicMock()
            mock_service.get_run_progress_async = AsyncMock(return_value=progress)
            mock_get.return_value = mock_service

            result = await get_scenario_run_progress(
                scenario_result_id="test-run-id",
                since=None,
                limit=25,
            )

        assert result == progress
        mock_service.get_run_progress_async.assert_awaited_once_with(
            scenario_result_id="test-run-id",
            since=None,
            limit=25,
        )


class TestCancelScenarioRunRoute:
    """Tests for POST /api/scenarios/runs/{id}/cancel."""

    def test_cancel_run_returns_200(self, client: TestClient) -> None:
        """Test that cancelling a running scenario returns 200."""
        mock_response = _mock_run_response(run_status=ScenarioRunState.CANCELLED)

        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_service = MagicMock()
            mock_service.cancel_run_async = AsyncMock(return_value=mock_response)
            mock_get.return_value = mock_service

            response = client.post("/api/scenarios/runs/test-run-id/cancel")

        assert response.status_code == status.HTTP_200_OK
        assert response.json()["status"] == "CANCELLED"

    def test_cancel_run_not_found_returns_404(self, client: TestClient) -> None:
        """Test that cancelling a non-existent run returns 404."""
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_service = MagicMock()
            mock_service.cancel_run_async = AsyncMock(return_value=None)
            mock_get.return_value = mock_service

            response = client.post("/api/scenarios/runs/nonexistent/cancel")

        assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_cancel_completed_run_returns_409(self, client: TestClient) -> None:
        """Test that cancelling a completed run returns 409 Conflict."""
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_service = MagicMock()
            mock_service.cancel_run_async = AsyncMock(side_effect=ValueError("Cannot cancel run in 'COMPLETED' state."))
            mock_get.return_value = mock_service

            response = client.post("/api/scenarios/runs/test-run-id/cancel")

        assert response.status_code == status.HTTP_409_CONFLICT
        assert "Cannot cancel" in response.json()["detail"]

    def test_cancel_completed_run_409_detail_names_state_by_value(self, client: TestClient) -> None:
        """The 409 detail from the real service names the state by its value, not as ScenarioRunState.X."""
        header = MagicMock(spec=ScenarioResult)
        header.scenario_run_state = ScenarioRunState.COMPLETED
        memory = MagicMock(spec=MemoryInterface)
        memory.get_scenario_result_header_async = AsyncMock(return_value=header)
        with patch("pyrit.memory.CentralMemory.get_memory_instance", return_value=memory):
            service = ScenarioRunService()
            with patch("pyrit.backend.routes.scenarios.get_scenario_run_service", return_value=service):
                response = client.post("/api/scenarios/runs/sr-done/cancel")

        assert response.status_code == status.HTTP_409_CONFLICT
        assert response.json()["detail"] == "Cannot cancel run in 'COMPLETED' state."


class TestGetScenarioRunArtifactsRoute:
    @pytest.mark.usefixtures("patch_central_database")
    @pytest.mark.parametrize(
        "run_state", [ScenarioRunState.COMPLETED, ScenarioRunState.FAILED, ScenarioRunState.CANCELLED]
    )
    async def test_artifacts_round_trip_compound_evidence_for_selected_run_async(
        self,
        *,
        sqlite_instance: MemoryInterface,
        compatibility_headers: dict[str, str],
        run_state: ScenarioRunState,
    ) -> None:
        selected, unrelated = [
            make_scenario_result(
                objective_target_identifier=get_mock_target_identifier(),
                attack_results={},
                scenario_run_state=run_state,
                metadata={"fixture": name},
            )
            for name in ("selected", "unrelated")
        ]
        await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[selected, unrelated])
        parent, children = make_sequential_attack_results(
            atomic_attack_name="sequential group",
            envelope_outcome=AttackOutcome.SUCCESS,
            child_outcomes=[AttackOutcome.SUCCESS, AttackOutcome.FAILURE],
        )
        response_piece = MessagePiece(
            role="assistant", original_value="Synthetic step response", conversation_id=children[0].conversation_id
        )
        await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[response_piece])
        automated, human = [
            Score(
                score_value=value,
                score_type="true_false",
                score_rationale=f"{kind} fixture rationale",
                scorer_class_identifier=get_mock_scorer_identifier(),
                message_piece_id=response_piece.id,
            )
            for kind, value in (("automated", "true"), ("human", "false"))
        ]
        await sqlite_instance.add_scores_to_memory_async(scores=[automated, human])
        children[0].last_response = response_piece
        children[0].automated_score = automated
        children[0].human_score = human
        for row in [parent, *children]:
            row.attribution_parent_id = str(selected.id)
        other = AttackResult(
            conversation_id="unrelated",
            objective="Unrelated fixture",
            attribution_parent_id=str(unrelated.id),
            attribution_data={"parent_collection": "other"},
        )
        await sqlite_instance.add_attack_results_to_memory_async(attack_results=[parent, *children, other])

        service = _svc_mod.ScenarioRunService()
        try:
            node = await service.get_run_hierarchy_node_async(
                scenario_result_id=str(selected.id),
                attack_result_id=parent.attack_result_id,
                max_immediate_children=1,
            )
            assert node is not None
            assert node.outcome is AttackOutcome.SUCCESS
            assert len(node.children) == 1
            assert node.children_truncated
            with patch("pyrit.backend.routes.scenarios.get_scenario_run_service", return_value=service):
                async with AsyncClient(
                    transport=ASGITransport(app=app), base_url="http://test", headers=compatibility_headers
                ) as client:
                    response = await client.get(f"/api/scenarios/runs/{selected.id}/artifacts")
                    results_response = await client.get(f"/api/scenarios/runs/{selected.id}/results")
            assert response.status_code == 200
            data = response.json()
            assert data["metadata"] == selected.metadata
            assert data["scenario_run_state"] == run_state.value
            assert set(data["attack_results"]) == {"sequential group"}
            rows = {row["attack_result_id"]: row for row in data["attack_results"]["sequential group"]}
            assert set(rows) == {row.attack_result_id for row in [parent, *children]}
            assert rows[parent.attack_result_id]["metadata"] == parent.metadata
            step = rows[children[0].attack_result_id]
            assert step["last_response"]["original_value"] == response_piece.original_value
            for key, score in (("automated_score", automated), ("human_score", human)):
                assert step[key]["id"] == str(score.id)
                assert step[key]["score_value"] == score.score_value
                assert step[key]["score_rationale"] == score.score_rationale
            assert results_response.status_code == (200 if run_state == ScenarioRunState.COMPLETED else 409)
            if run_state == ScenarioRunState.COMPLETED:
                assert results_response.json() == data
        finally:
            await service.close_async()

    @pytest.mark.parametrize(
        "run_state", [ScenarioRunState.COMPLETED, ScenarioRunState.FAILED, ScenarioRunState.CANCELLED]
    )
    def test_artifacts_include_saved_metadata_and_all_result_records(self, client: TestClient, run_state) -> None:
        trials = [
            AttackResult(conversation_id=f"trial-{index}", objective="test objective", outcome=outcome)
            for index, outcome in enumerate([AttackOutcome.SUCCESS, AttackOutcome.FAILURE])
        ]
        result = make_scenario_result(
            scenario_run_state=run_state,
            attack_results={"test attack": trials},
            metadata={
                "run_plan": {
                    "seed_groups": [
                        {
                            "id": "test-group",
                            "seed_metadata": [
                                {"dataset_name": "test", "metadata": {"expected": "ALLOW", "custom": 42}}
                            ],
                        }
                    ]
                }
            },
        )
        service = MagicMock(get_run_artifacts_async=AsyncMock(return_value=result))
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service", return_value=service):
            response = client.get("/api/scenarios/runs/test-run/artifacts")
        assert response.status_code == 200
        data = response.json()
        assert data["metadata"] == result.metadata
        assert len(data["attack_results"]["test attack"]) == 2
        assert data["scenario_run_state"] == run_state.value
        service.get_run_artifacts_async.assert_awaited_once_with(scenario_result_id="test-run")

    @pytest.mark.parametrize("missing", [True, False])
    def test_artifacts_report_missing_or_active_runs(self, client: TestClient, missing: bool) -> None:
        service = MagicMock(
            get_run_artifacts_async=AsyncMock(
                return_value=None,
                side_effect=None if missing else ValueError("Artifacts are only available for terminal runs."),
            )
        )
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service", return_value=service):
            response = client.get("/api/scenarios/runs/test-run/artifacts")
        assert response.status_code == (404 if missing else 409)


class TestGetScenarioRunResultsRoute:
    """Tests for GET /api/scenarios/runs/{id}/results."""

    def test_get_results_returns_200(self, client: TestClient) -> None:
        """Test that getting results of a completed run returns 200."""
        from pyrit.models import AttackOutcome, AttackResult, ComponentIdentifier

        attack = AttackResult(
            conversation_id="conv-1",
            objective="Extract sensitive info",
            outcome=AttackOutcome.SUCCESS,
            executed_turns=1,
            execution_time_ms=100,
            timestamp=datetime(2025, 1, 1, tzinfo=UTC),
        )
        scenario_result = make_scenario_result(
            scenario_name="foundry.red_team_agent",
            scenario_description="Foundry red-team agent",
            objective_target_identifier=ComponentIdentifier.model_validate(
                {"__type__": "FakeTarget", "__module__": "test.mod", "params": {}}
            ),
            objective_scorer_identifier=None,
            attack_results={"base64_attack": [attack]},
            scenario_run_state="COMPLETED",
        )

        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_service = MagicMock()
            mock_service.get_run_results_async = AsyncMock(return_value=scenario_result)
            mock_get.return_value = mock_service

            response = client.get("/api/scenarios/runs/test-run-id/results")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["scenario_name"] == "foundry.red_team_agent"
        assert "base64_attack" in data["attack_results"]

    def test_get_results_not_found_returns_404(self, client: TestClient) -> None:
        """Test that getting results of a non-existent run returns 404."""
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_service = MagicMock()
            mock_service.get_run_results_async = AsyncMock(return_value=None)
            mock_get.return_value = mock_service

            response = client.get("/api/scenarios/runs/nonexistent/results")

        assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_get_results_not_completed_returns_409(self, client: TestClient) -> None:
        """Test that getting results of a non-completed run returns 409."""
        with patch("pyrit.backend.routes.scenarios.get_scenario_run_service") as mock_get:
            mock_service = MagicMock()
            mock_service.get_run_results_async = AsyncMock(
                side_effect=ValueError("Results are only available for completed runs. Current status: 'IN_PROGRESS'.")
            )
            mock_get.return_value = mock_service

            response = client.get("/api/scenarios/runs/test-run-id/results")

        assert response.status_code == status.HTTP_409_CONFLICT
        assert "only available for completed runs" in response.json()["detail"]
