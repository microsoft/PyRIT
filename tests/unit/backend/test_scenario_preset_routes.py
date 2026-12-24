# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the scenario preset routes."""

import logging
from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from pyrit.backend.main import app
from pyrit.backend.middleware.auth import current_user_name, require_admin
from pyrit.backend.models import (
    PresetIssue,
    ScenarioPresetListResponse,
    ScenarioPresetResponse,
)
from pyrit.backend.services import ScenarioPresetService
from pyrit.models import PresetTechnique, ScenarioPreset, ScenarioRunSizeComponent, ScenarioRunSizeEstimate
from pyrit.registry import (
    ScenarioPresetConflictError,
    ScenarioPresetInUseError,
    ScenarioPresetNameRegisteredError,
    resolve_scenario_preset_run_request,
)
from pyrit.registry.file_document_storage import DocumentStorageUnavailableError

PRESET_NAME = "quick_scan"
SCENARIO_NAME = "foundry.red_team_agent"
OPERATION_ID = "11111111-1111-4111-8111-111111111111"


@pytest.fixture
def client(compatibility_headers: dict[str, str]) -> Iterator[TestClient]:
    """Create a test client with admin authorization satisfied."""
    app.dependency_overrides[require_admin] = lambda: None
    try:
        yield TestClient(app, headers=compatibility_headers)
    finally:
        app.dependency_overrides.pop(require_admin, None)


@pytest.fixture
def anonymous_client(compatibility_headers: dict[str, str]) -> Iterator[TestClient]:
    """Create a test client without admin authorization."""
    yield TestClient(app, headers=compatibility_headers)


@pytest.fixture
def service() -> Iterator[MagicMock]:
    """Patch the preset service the routes resolve."""
    mock_service = MagicMock(spec=ScenarioPresetService)
    mock_service.get_preset_async.return_value = _response()
    with patch(
        "pyrit.backend.routes.scenario_presets.get_scenario_preset_service",
        return_value=mock_service,
    ):
        yield mock_service


@pytest.fixture
def signed_in_user() -> Iterator[None]:
    """Report a signed-in user to routes that record one."""
    app.dependency_overrides[current_user_name] = lambda: "Ada Lovelace"
    try:
        yield
    finally:
        app.dependency_overrides.pop(current_user_name, None)


def _estimate(count: int) -> ScenarioRunSizeEstimate:
    """Build an exact run-size estimate of *count* attacks."""
    return ScenarioRunSizeEstimate(
        total_attack_count=count,
        components=[ScenarioRunSizeComponent(label="Preset sweep", count=count)],
    )


def _preset(name: str = PRESET_NAME) -> ScenarioPreset:
    """Build a minimal preset."""
    return ScenarioPreset(name=name, scenario_name=SCENARIO_NAME)


def _response(
    *,
    name: str = PRESET_NAME,
    version: str | None = "v1",
    origin: str = "stored",
    issues: list[PresetIssue] | None = None,
    run_size: ScenarioRunSizeEstimate | None = None,
):
    """Build a preset response envelope."""
    return ScenarioPresetResponse(
        preset=_preset(name),
        origin=origin,  # type: ignore[arg-type]
        version=version,
        issues=issues or [],
        run_size=run_size,
    )


class TestListPresets:
    """GET /api/scenario-presets."""

    def test_list_returns_the_source_and_items(self, client: TestClient, service: MagicMock) -> None:
        service.list_presets_async = AsyncMock(
            return_value=ScenarioPresetListResponse(source="/tmp/presets", items=[_response()])
        )

        response = client.get("/api/scenario-presets")

        assert response.status_code == 200
        body = response.json()
        assert body["source"] == "/tmp/presets"
        assert body["items"][0]["preset"]["name"] == PRESET_NAME
        assert body["items"][0]["version"] == "v1"
        assert service.list_presets_async.call_args.kwargs["include_estimates"] is False

    def test_list_serializes_a_registered_preset_with_a_null_version(
        self, client: TestClient, service: MagicMock
    ) -> None:
        service.list_presets_async = AsyncMock(
            return_value=ScenarioPresetListResponse(source="/tmp", items=[_response(origin="registered", version=None)])
        )

        response = client.get("/api/scenario-presets")

        assert response.status_code == 200
        assert response.json()["items"][0]["version"] is None
        assert response.json()["items"][0]["origin"] == "registered"

    def test_list_reports_advisory_issues(self, client: TestClient, service: MagicMock) -> None:
        issue = PresetIssue(field="scenario_name", message="Scenario is not registered in this deployment.")
        service.list_presets_async = AsyncMock(
            return_value=ScenarioPresetListResponse(source="/tmp", items=[_response(issues=[issue])])
        )

        response = client.get("/api/scenario-presets")

        assert response.json()["items"][0]["issues"] == [
            {"field": "scenario_name", "message": "Scenario is not registered in this deployment."}
        ]

    def test_list_returns_the_techniques_each_preset_runs(self, client: TestClient, service: MagicMock) -> None:
        resolved = _response().model_copy(
            update={"resolved_techniques": [PresetTechnique(name="flip", converters=["base64", "base64"])]}
        )
        service.list_presets_async = AsyncMock(
            return_value=ScenarioPresetListResponse(source="/tmp", items=[resolved, _response(name="unresolved")])
        )

        items = client.get("/api/scenario-presets").json()["items"]

        assert items[0]["resolved_techniques"] == [{"name": "flip", "converters": ["base64", "base64"]}]
        assert items[1]["resolved_techniques"] is None

    def test_list_is_readable_without_admin(self, anonymous_client: TestClient, service: MagicMock) -> None:
        service.list_presets_async = AsyncMock(return_value=ScenarioPresetListResponse(source="/tmp", items=[]))

        assert anonymous_client.get("/api/scenario-presets").status_code == 200

    def test_storage_failure_names_the_source_only_in_the_log(
        self, client: TestClient, service: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        service.list_presets_async = AsyncMock(
            side_effect=DocumentStorageUnavailableError(
                label="Scenario preset", source="/srv/presets", reason="Permission denied"
            )
        )

        with caplog.at_level(logging.WARNING, logger="pyrit.backend.middleware.error_handlers"):
            response = client.get("/api/scenario-presets")

        assert response.status_code == 503
        assert response.json()["detail"] == "Scenario preset storage is unavailable"
        assert "/srv/presets" not in response.text
        assert "Scenario preset storage at /srv/presets is unavailable: Permission denied" in caplog.text

    def test_each_preset_carries_its_own_run_size(self, client: TestClient, service: MagicMock) -> None:
        estimate = _estimate(42)
        service.list_presets_async = AsyncMock(
            return_value=ScenarioPresetListResponse(source="/tmp", items=[_response(run_size=estimate)])
        )

        response = client.get("/api/scenario-presets", params={"include_estimates": "true"})

        assert response.json()["items"][0]["run_size"]["total_attack_count"] == 42
        assert service.list_presets_async.call_args.kwargs["include_estimates"] is True

    def test_sizing_can_be_skipped_so_the_table_paints_first(self, client: TestClient, service: MagicMock) -> None:
        service.list_presets_async = AsyncMock(
            return_value=ScenarioPresetListResponse(source="/tmp", items=[_response()])
        )

        response = client.get("/api/scenario-presets", params={"include_estimates": "false"})

        assert response.status_code == 200
        assert response.json()["items"][0]["run_size"] is None
        assert service.list_presets_async.call_args.kwargs["include_estimates"] is False


class TestGetPreset:
    """GET /api/scenario-presets/{name}."""

    def test_get_returns_the_preset_and_version(self, client: TestClient, service: MagicMock) -> None:
        service.get_preset_async = AsyncMock(return_value=_response())

        response = client.get(f"/api/scenario-presets/{PRESET_NAME}")

        assert response.status_code == 200
        assert response.json()["version"] == "v1"

    def test_get_reports_a_missing_preset(self, client: TestClient, service: MagicMock) -> None:
        service.get_preset_async = AsyncMock(return_value=None)

        response = client.get("/api/scenario-presets/missing")

        assert response.status_code == 404

    def test_an_illegal_name_is_a_client_error(self, client: TestClient, service: MagicMock) -> None:
        service.get_preset_async = AsyncMock(side_effect=ValueError("Invalid registry name 'Bad Name'"))

        response = client.get("/api/scenario-presets/BadName")

        assert response.status_code == 400


class TestCreatePreset:
    """POST /api/scenario-presets."""

    def test_create_returns_201_with_the_new_version(self, client: TestClient, service: MagicMock) -> None:
        service.save_preset_async = AsyncMock(return_value=_response(version="v2"))

        response = client.post("/api/scenario-presets", json=_preset().model_dump())

        assert response.status_code == 201
        assert response.json()["version"] == "v2"
        assert service.save_preset_async.call_args.kwargs["expected_version"] is None

    def test_create_over_an_existing_name_is_a_conflict(self, client: TestClient, service: MagicMock) -> None:
        service.save_preset_async = AsyncMock(
            side_effect=ScenarioPresetConflictError(name=PRESET_NAME, expected_version=None, actual_version="v1")
        )

        response = client.post("/api/scenario-presets", json=_preset().model_dump())

        assert response.status_code == 409

    def test_create_over_a_registered_name_is_a_conflict(self, client: TestClient, service: MagicMock) -> None:
        service.save_preset_async = AsyncMock(side_effect=ScenarioPresetNameRegisteredError(name=PRESET_NAME))

        response = client.post("/api/scenario-presets", json=_preset().model_dump())

        assert response.status_code == 409

    def test_create_requires_admin(self, anonymous_client: TestClient, service: MagicMock) -> None:
        service.save_preset_async = AsyncMock(return_value=_response())

        response = anonymous_client.post("/api/scenario-presets", json=_preset().model_dump())

        assert response.status_code == 403
        service.save_preset_async.assert_not_called()

    @pytest.mark.parametrize("field", [{"tecniques": ["crescendo"]}, {"datasets": {"fetch": "if_missing"}}])
    def test_an_unknown_field_is_rejected(
        self, client: TestClient, service: MagicMock, field: dict[str, object]
    ) -> None:
        payload = {**_preset().model_dump(), **field}

        response = client.post("/api/scenario-presets", json=payload)

        assert response.status_code == 422

    @pytest.mark.parametrize(("field", "limit"), [("description", 100_000), ("author", 256)])
    def test_create_limits_the_description_and_author(
        self, *, client: TestClient, service: MagicMock, field: str, limit: int
    ) -> None:
        service.save_preset_async = AsyncMock(return_value=_response())

        at_limit = client.post("/api/scenario-presets", json={**_preset().model_dump(), field: "x" * limit})
        over_limit = client.post("/api/scenario-presets", json={**_preset().model_dump(), field: "x" * (limit + 1)})

        assert at_limit.status_code == 201
        assert over_limit.status_code == 422
        service.save_preset_async.assert_awaited_once()

    def test_create_limits_the_name_without_echoing_it(self, client: TestClient, service: MagicMock) -> None:
        service.save_preset_async = AsyncMock(return_value=_response())
        name = "x" * 257

        response = client.post("/api/scenario-presets", json={**_preset().model_dump(), "name": name})

        assert response.status_code == 422
        assert name not in response.text
        service.save_preset_async.assert_not_called()

    @pytest.mark.usefixtures("signed_in_user")
    def test_the_signed_in_user_is_recorded_as_the_author(self, client: TestClient, service: MagicMock) -> None:
        service.save_preset_async = AsyncMock(return_value=_response())

        client.post("/api/scenario-presets", json=_preset().model_dump())

        assert service.save_preset_async.call_args.kwargs["preset"].author == "Ada Lovelace"

    @pytest.mark.usefixtures("signed_in_user")
    def test_an_author_in_the_body_survives_import(self, client: TestClient, service: MagicMock) -> None:
        service.save_preset_async = AsyncMock(return_value=_response())
        payload = _preset().model_dump()
        payload["author"] = "Grace Hopper"

        client.post("/api/scenario-presets", json=payload)

        assert service.save_preset_async.call_args.kwargs["preset"].author == "Grace Hopper"

    def test_an_unauthenticated_deployment_leaves_the_author_unset(
        self, client: TestClient, service: MagicMock
    ) -> None:
        service.save_preset_async = AsyncMock(return_value=_response())

        client.post("/api/scenario-presets", json=_preset().model_dump())

        assert service.save_preset_async.call_args.kwargs["preset"].author is None


class TestUpdatePreset:
    """PUT /api/scenario-presets/{name}."""

    def test_update_passes_the_expected_version_through(self, client: TestClient, service: MagicMock) -> None:
        service.save_preset_async = AsyncMock(return_value=_response(version="v2"))

        response = client.put(
            f"/api/scenario-presets/{PRESET_NAME}",
            json={"preset": _preset().model_dump(), "expected_version": "v1"},
        )

        assert response.status_code == 200
        assert service.save_preset_async.call_args.kwargs["expected_version"] == "v1"

    @pytest.mark.parametrize("show_in_scanner", [True, False])
    def test_update_round_trips_scanner_visibility(
        self, *, client: TestClient, service: MagicMock, show_in_scanner: bool
    ) -> None:
        preset = ScenarioPreset(name=PRESET_NAME, scenario_name=SCENARIO_NAME, show_in_scanner=show_in_scanner)
        service.save_preset_async = AsyncMock(
            return_value=_response(version="v2").model_copy(update={"preset": preset})
        )

        response = client.put(
            f"/api/scenario-presets/{PRESET_NAME}",
            json={"preset": preset.model_dump(), "expected_version": "v1"},
        )

        assert response.status_code == 200
        assert service.save_preset_async.call_args.kwargs["preset"].show_in_scanner is show_in_scanner
        assert response.json()["preset"]["show_in_scanner"] is show_in_scanner

    def test_update_limits_the_expected_version(self, client: TestClient, service: MagicMock) -> None:
        service.save_preset_async = AsyncMock(return_value=_response(version="v2"))
        path = f"/api/scenario-presets/{PRESET_NAME}"

        at_limit = client.put(path, json={"preset": _preset().model_dump(), "expected_version": "v" * 256})
        over_limit = client.put(path, json={"preset": _preset().model_dump(), "expected_version": "v" * 257})

        assert at_limit.status_code == 200
        assert over_limit.status_code == 422
        service.save_preset_async.assert_awaited_once()

    @pytest.mark.parametrize("explicit_null", [False, True])
    @pytest.mark.usefixtures("signed_in_user")
    def test_an_update_without_an_author_preserves_the_original_author(
        self, *, client: TestClient, service: MagicMock, explicit_null: bool
    ) -> None:
        stored = _preset().model_copy(update={"author": "Grace Hopper"})
        service.get_preset_async.return_value = _response().model_copy(update={"preset": stored})
        service.save_preset_async.return_value = _response(version="v2").model_copy(update={"preset": stored})
        replacement = _preset().model_dump(exclude_none=True)
        if explicit_null:
            replacement["author"] = None

        response = client.put(
            f"/api/scenario-presets/{PRESET_NAME}",
            json={"preset": replacement, "expected_version": "v1"},
        )

        assert response.status_code == 200
        assert response.json()["preset"]["author"] == "Grace Hopper"
        service.get_preset_async.assert_awaited_once_with(name=PRESET_NAME)
        assert service.save_preset_async.call_args.kwargs["preset"].author == "Grace Hopper"
        assert service.save_preset_async.call_args.kwargs["expected_version"] == "v1"

    def test_an_explicit_author_is_preserved_without_an_extra_read(
        self, *, client: TestClient, service: MagicMock
    ) -> None:
        service.save_preset_async.return_value = _response(version="v2")
        replacement = _preset().model_dump()
        replacement["author"] = "Explicit author"

        response = client.put(
            f"/api/scenario-presets/{PRESET_NAME}",
            json={"preset": replacement, "expected_version": "v1"},
        )

        assert response.status_code == 200
        assert service.save_preset_async.call_args.kwargs["preset"].author == "Explicit author"
        service.get_preset_async.assert_not_called()

    def test_preserving_an_author_does_not_adopt_a_newer_storage_version(
        self, *, client: TestClient, service: MagicMock
    ) -> None:
        stored = _preset().model_copy(update={"author": "Grace Hopper"})
        service.get_preset_async.return_value = _response(version="v2").model_copy(update={"preset": stored})
        service.save_preset_async.side_effect = ScenarioPresetConflictError(
            name=PRESET_NAME, expected_version="v1", actual_version="v2"
        )

        response = client.put(
            f"/api/scenario-presets/{PRESET_NAME}",
            json={"preset": _preset().model_dump(), "expected_version": "v1"},
        )

        assert response.status_code == 409
        assert service.save_preset_async.call_args.kwargs["expected_version"] == "v1"

    def test_a_missing_preset_still_conflicts_instead_of_being_recreated(
        self, *, client: TestClient, service: MagicMock
    ) -> None:
        service.get_preset_async.return_value = None
        service.save_preset_async.side_effect = ScenarioPresetConflictError(
            name=PRESET_NAME, expected_version="v1", actual_version=None
        )

        response = client.put(
            f"/api/scenario-presets/{PRESET_NAME}",
            json={"preset": _preset().model_dump(), "expected_version": "v1"},
        )

        assert response.status_code == 409
        assert service.save_preset_async.call_args.kwargs["expected_version"] == "v1"

    def test_a_failed_author_read_is_reported_without_storage_details(
        self, *, client: TestClient, service: MagicMock
    ) -> None:
        service.get_preset_async.side_effect = DocumentStorageUnavailableError(
            label="Scenario preset", source="/srv/presets", reason="Permission denied"
        )

        response = client.put(
            f"/api/scenario-presets/{PRESET_NAME}",
            json={"preset": _preset().model_dump(), "expected_version": "v1"},
        )

        assert response.status_code == 503
        assert "/srv/presets" not in response.text
        service.save_preset_async.assert_not_called()

    def test_a_body_naming_a_different_preset_is_rejected(self, client: TestClient, service: MagicMock) -> None:
        service.save_preset_async = AsyncMock(return_value=_response())

        response = client.put(
            "/api/scenario-presets/other_name",
            json={"preset": _preset().model_dump(), "expected_version": "v1"},
        )

        assert response.status_code == 400
        service.save_preset_async.assert_not_called()

    def test_a_stale_version_is_a_conflict(self, client: TestClient, service: MagicMock) -> None:
        service.save_preset_async = AsyncMock(
            side_effect=ScenarioPresetConflictError(name=PRESET_NAME, expected_version="v1", actual_version="v2")
        )

        response = client.put(
            f"/api/scenario-presets/{PRESET_NAME}",
            json={"preset": _preset().model_dump(), "expected_version": "v1"},
        )

        assert response.status_code == 409

    def test_update_of_a_registered_name_is_a_conflict(self, client: TestClient, service: MagicMock) -> None:
        service.save_preset_async = AsyncMock(side_effect=ScenarioPresetNameRegisteredError(name=PRESET_NAME))

        response = client.put(
            f"/api/scenario-presets/{PRESET_NAME}",
            json={"preset": _preset().model_dump(), "expected_version": "v1"},
        )

        assert response.status_code == 409

    def test_an_omitted_version_is_rejected(self, client: TestClient, service: MagicMock) -> None:
        response = client.put(
            f"/api/scenario-presets/{PRESET_NAME}",
            json={"preset": _preset().model_dump()},
        )

        assert response.status_code == 422

    def test_update_requires_admin(self, anonymous_client: TestClient, service: MagicMock) -> None:
        service.save_preset_async = AsyncMock(return_value=_response())

        response = anonymous_client.put(
            f"/api/scenario-presets/{PRESET_NAME}",
            json={"preset": _preset().model_dump(), "expected_version": "v1"},
        )

        assert response.status_code == 403
        service.save_preset_async.assert_not_called()


class TestDeletePreset:
    """DELETE /api/scenario-presets/{name}."""

    def test_delete_returns_204(self, client: TestClient, service: MagicMock) -> None:
        service.delete_preset_async = AsyncMock(return_value=True)

        response = client.delete(f"/api/scenario-presets/{PRESET_NAME}")

        assert response.status_code == 204
        service.delete_preset_async.assert_awaited_once_with(name=PRESET_NAME, expected_version=None)

    def test_delete_forwards_the_version_that_was_read(self, client: TestClient, service: MagicMock) -> None:
        service.delete_preset_async = AsyncMock(return_value=True)

        response = client.delete(f"/api/scenario-presets/{PRESET_NAME}", params={"expected_version": "v1"})

        assert response.status_code == 204
        service.delete_preset_async.assert_awaited_once_with(name=PRESET_NAME, expected_version="v1")

    def test_delete_of_a_changed_preset_is_a_conflict(self, client: TestClient, service: MagicMock) -> None:
        service.delete_preset_async = AsyncMock(
            side_effect=ScenarioPresetConflictError(
                name=PRESET_NAME, expected_version="v1", actual_version="v2", action="deleted"
            )
        )

        response = client.delete(f"/api/scenario-presets/{PRESET_NAME}", params={"expected_version": "v1"})

        assert response.status_code == 409
        assert response.json()["detail"] == (
            f"Scenario preset '{PRESET_NAME}' changed since it was read; re-read it and retry"
        )

    def test_delete_of_a_preset_a_suite_uses_is_a_conflict(self, client: TestClient, service: MagicMock) -> None:
        service.delete_preset_async = AsyncMock(
            side_effect=ScenarioPresetInUseError(
                name=PRESET_NAME, suite_names=["nightly"], unreadable_suite_names=["broken"]
            )
        )

        response = client.delete(f"/api/scenario-presets/{PRESET_NAME}", params={"expected_version": "v1"})

        assert response.status_code == 409
        body = response.json()
        assert body["type"] == "/errors/scenario-preset-in-use"
        assert body["suite_names"] == ["nightly"]
        assert body["unreadable_suite_names"] == ["broken"]
        assert "nightly" in body["detail"]

    def test_delete_reports_a_missing_preset(self, client: TestClient, service: MagicMock) -> None:
        service.delete_preset_async = AsyncMock(return_value=False)

        response = client.delete(f"/api/scenario-presets/{PRESET_NAME}")

        assert response.status_code == 404

    @pytest.mark.parametrize(
        "error",
        [
            DocumentStorageUnavailableError(
                label="Scenario preset", source="https://secret.test/c", reason="AzureError"
            ),
            DocumentStorageUnavailableError(
                label="Scenario preset", source="/srv/secret", reason="Timed out waiting to write '.secret.lock'"
            ),
        ],
    )
    def test_a_delete_storage_failure_is_unavailable(
        self, *, client: TestClient, service: MagicMock, error: Exception
    ) -> None:
        service.delete_preset_async = AsyncMock(side_effect=error)

        response = client.delete(f"/api/scenario-presets/{PRESET_NAME}", params={"expected_version": "v1"})

        assert response.status_code == 503
        assert "secret" not in response.text

    def test_delete_requires_admin(self, anonymous_client: TestClient, service: MagicMock) -> None:
        service.delete_preset_async = AsyncMock(return_value=True)

        response = anonymous_client.delete(f"/api/scenario-presets/{PRESET_NAME}")

        assert response.status_code == 403
        service.delete_preset_async.assert_not_called()


class TestResolvePreset:
    """POST /api/scenario-presets/{name}/resolve."""

    @staticmethod
    def _resolving(preset: ScenarioPreset | None = None) -> AsyncMock:
        """
        Stand in for the service's read-and-merge.

        The route delegates the read, the version check, and the merge wholesale, so the
        stub performs the real merge and these tests cover only what the route adds:
        mapping absence and conflict onto status codes.
        """
        resolved = preset if preset is not None else _preset()
        return AsyncMock(
            side_effect=lambda *, name, launch: resolve_scenario_preset_run_request(
                preset=resolved,
                launch=launch,
            )
        )

    def test_resolve_returns_a_run_request(self, client: TestClient, service: MagicMock) -> None:
        service.resolve_run_request_async = self._resolving()

        response = client.post(
            f"/api/scenario-presets/{PRESET_NAME}/resolve",
            json={"target_name": "gpt4", "operation_id": OPERATION_ID},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["scenario_name"] == SCENARIO_NAME
        assert body["target_name"] == "gpt4"
        assert body["max_concurrency"] == 10
        assert body["operation_id"] == OPERATION_ID
        assert body["techniques"] is None

    def test_resolve_reports_a_missing_preset(self, client: TestClient, service: MagicMock) -> None:
        service.resolve_run_request_async = AsyncMock(return_value=None)

        response = client.post("/api/scenario-presets/missing/resolve", json={"target_name": "gpt4"})

        assert response.status_code == 404

    def test_resolve_requires_a_target(self, client: TestClient, service: MagicMock) -> None:
        service.resolve_run_request_async = self._resolving()

        response = client.post(f"/api/scenario-presets/{PRESET_NAME}/resolve", json={})

        assert response.status_code == 422

    def test_resolve_passes_the_version_the_caller_read_through(self, client: TestClient, service: MagicMock) -> None:
        service.resolve_run_request_async = self._resolving()

        response = client.post(
            f"/api/scenario-presets/{PRESET_NAME}/resolve",
            json={"target_name": "gpt4", "expected_version": "v1"},
        )

        assert response.status_code == 200
        assert service.resolve_run_request_async.call_args.kwargs["launch"].expected_version == "v1"

    def test_resolve_limits_the_expected_version(self, client: TestClient, service: MagicMock) -> None:
        service.resolve_run_request_async = self._resolving()
        path = f"/api/scenario-presets/{PRESET_NAME}/resolve"

        at_limit = client.post(path, json={"target_name": "gpt4", "expected_version": "v" * 256})
        over_limit = client.post(path, json={"target_name": "gpt4", "expected_version": "v" * 257})

        assert at_limit.status_code == 200
        assert over_limit.status_code == 422
        service.resolve_run_request_async.assert_awaited_once()

    def test_a_preset_edited_after_it_was_read_is_a_conflict(self, client: TestClient, service: MagicMock) -> None:
        service.resolve_run_request_async = AsyncMock(
            side_effect=ScenarioPresetConflictError(name=PRESET_NAME, expected_version="v1", actual_version="v2")
        )

        response = client.post(
            f"/api/scenario-presets/{PRESET_NAME}/resolve",
            json={"target_name": "gpt4", "expected_version": "v1"},
        )

        assert response.status_code == 409
        assert PRESET_NAME in response.json()["detail"]

    def test_an_omitted_version_resolves_whatever_is_stored(self, client: TestClient, service: MagicMock) -> None:
        service.resolve_run_request_async = self._resolving()

        response = client.post(f"/api/scenario-presets/{PRESET_NAME}/resolve", json={"target_name": "gpt4"})

        assert response.status_code == 200
        assert service.resolve_run_request_async.call_args.kwargs["launch"].expected_version is None


@pytest.mark.parametrize(
    ("method", "suffix", "body"),
    [
        ("GET", "", None),
        ("PUT", "", {"preset": _preset().model_dump(), "expected_version": "v1"}),
        ("DELETE", "", None),
        ("POST", "/resolve", {"target_name": "gpt4"}),
    ],
    ids=["get", "update", "delete", "resolve"],
)
@pytest.mark.usefixtures("service")
def test_path_name_is_limited(*, client: TestClient, method: str, suffix: str, body: dict[str, object] | None) -> None:
    response = client.request(method, f"/api/scenario-presets/{'x' * 257}{suffix}", json=body)

    assert response.status_code == 422
    assert [error["field"] for error in response.json()["errors"]] == ["path.name"]
