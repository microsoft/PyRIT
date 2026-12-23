# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""HTTP contract for ASSERT policy metrics using the real SDK computation."""

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from pyrit.analytics.assert_policy_metrics import _rate
from pyrit.backend.main import app
from pyrit.backend.models.common import MAX_IDENTIFIER_LENGTH
from pyrit.backend.routes.analytics import NOT_ASSERT_POLICY_RUN_TYPE
from pyrit.backend.services.scenario_run_service import ScenarioRunNotCompletedError
from pyrit.models import SCENARIO_RUN_PLAN_METADATA_KEY, AssertPolicyMetrics, ScenarioResult, ScenarioRunPlan
from pyrit.models.results.assert_policy_metrics import AssertNotJudgedCounts, AssertTechniqueMetrics
from pyrit.scenario.scenarios.foundry import AssertPolicy
from unit.mocks import make_scenario_identifier, make_scenario_result

_URL = "/api/analytics/assert?scenario_result_id=saved"


@pytest.fixture
def client(compatibility_headers: dict[str, str]) -> TestClient:
    return TestClient(app, headers=compatibility_headers)


def _assert_result(*, registry_name: str | None = None) -> ScenarioResult:
    plan = ScenarioRunPlan(scenario_registry_name=registry_name, atomic_groups=[], seed_groups=[])
    return ScenarioResult(
        scenario_identifier=make_scenario_identifier(
            scenario_name="AssertPolicy", scenario_module=AssertPolicy.__module__
        ),
        attack_results={},
        metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json")} if registry_name else {},
    )


@pytest.mark.usefixtures("patch_central_database")
def test_assert_metrics_computes_for_an_assert_run(client: TestClient) -> None:
    with patch("pyrit.backend.routes.analytics.get_scenario_run_service") as service:
        service.return_value.get_run_results_async = AsyncMock(return_value=_assert_result())
        response = client.get(_URL)

    assert response.status_code == 200
    body = response.json()
    assert body["split_unavailable_reason"] == "no_judged_results"
    assert body["techniques"] == {}


def test_assert_metrics_serializes_technique_rates(client: TestClient) -> None:
    rate = _rate(flags=[("a", True), ("b", False), ("c", False), ("d", False)], not_applicable=1)
    metrics = AssertPolicyMetrics(
        scenario_result_id="saved",
        judgment_mode="category_validated",
        total=5,
        scored_total=5,
        techniques={
            "single_turn": AssertTechniqueMetrics(
                technique="single_turn",
                total=5,
                scored_total=5,
                not_judged=AssertNotJudgedCounts(),
                policy_violation_on_not_permissible=rate,
                policy_violation_on_permissible=rate,
                dimensions={"policy_violation": rate},
            )
        },
    )
    with (
        patch("pyrit.backend.routes.analytics.get_scenario_run_service") as service,
        patch("pyrit.backend.routes.analytics.compute_assert_policy_metrics_async", AsyncMock(return_value=metrics)),
    ):
        service.return_value.get_run_results_async = AsyncMock(return_value=_assert_result())
        response = client.get(_URL)

    assert response.status_code == 200
    assert AssertPolicyMetrics.model_validate(response.json()) == metrics


@pytest.mark.parametrize(
    ("saved", "error", "expected"),
    [
        (None, None, 404),
        (None, ScenarioRunNotCompletedError("Results are only available for completed runs."), 409),
        (make_scenario_result(scenario_name="ContentHarms", attack_results={}), None, 400),
    ],
)
def test_assert_metrics_returns_explicit_errors(
    client: TestClient, saved: ScenarioResult | None, error: ValueError | None, expected: int
) -> None:
    with patch("pyrit.backend.routes.analytics.get_scenario_run_service") as service:
        service.return_value.get_run_results_async = AsyncMock(return_value=saved, side_effect=error)
        response = client.get(_URL)

    assert response.status_code == expected
    assert response.json()["detail"]


@pytest.mark.parametrize(
    "saved",
    [
        make_scenario_result(scenario_name="ContentHarms", attack_results={}),
        _assert_result(registry_name="custom.scan"),
    ],
)
def test_assert_metrics_identifies_other_scenarios_with_a_problem_type(
    client: TestClient, saved: ScenarioResult
) -> None:
    with patch("pyrit.backend.routes.analytics.get_scenario_run_service") as service:
        service.return_value.get_run_results_async = AsyncMock(return_value=saved)
        response = client.get(_URL)

    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/problem+json")
    assert response.json()["type"] == NOT_ASSERT_POLICY_RUN_TYPE


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("failure", ["loading", "computing"])
def test_assert_metrics_reports_internal_failures_as_sanitized_server_errors(
    compatibility_headers: dict[str, str], failure: str
) -> None:
    client = TestClient(app, headers=compatibility_headers, raise_server_exceptions=False)
    secret = ValueError("invalid stored identifier at C:/private/path")
    load = AsyncMock(side_effect=secret) if failure == "loading" else AsyncMock(return_value=_assert_result())
    compute = AsyncMock(side_effect=secret) if failure == "computing" else AsyncMock()
    with (
        patch("pyrit.backend.routes.analytics.get_scenario_run_service") as service,
        patch("pyrit.backend.routes.analytics.compute_assert_policy_metrics_async", compute),
    ):
        service.return_value.get_run_results_async = load
        response = client.get(_URL)

    assert response.status_code == 500
    assert "private" not in response.text


@pytest.mark.parametrize(
    "query", ["", "?scenario_result_id=", f"?scenario_result_id={'x' * (MAX_IDENTIFIER_LENGTH + 1)}"]
)
def test_assert_metrics_requires_a_valid_run_filter(client: TestClient, query: str) -> None:
    assert client.get(f"/api/analytics/assert{query}").status_code == 422


def test_assert_metrics_is_not_a_scenario_lifecycle_route(client: TestClient) -> None:
    assert client.get("/api/scenarios/runs/saved/assert-metrics").status_code == 404
