# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from pyrit.backend.authentication_policy import AuthenticationPolicy
from pyrit.backend.main import app
from pyrit.backend.middleware.runtime import RuntimeAdmissionMiddleware
from pyrit.backend.routes import converters, saved_entries, targets
from pyrit.backend.services.configuration_file_service import ConfigurationFileService
from pyrit.backend.services.runtime_lifecycle import RuntimeLifecycle
from pyrit.models.catalog import RegistryEntryOrigin, RegistryRecipeKind
from pyrit.registry import RegistryEntryChangedError, RegistryEntryInUseError, SavedEntryStorageError

_ADMIN = AuthenticationPolicy(mode="local", allow_unauthenticated_admin=True)
_SIGNED_IN = AuthenticationPolicy(mode="local")
_UNRESTORED = "pyrit.backend.routes.saved_entries.delete_unrestored_entry_async"
_KIND_ROUTES = [
    ("targets", RegistryRecipeKind.TARGETS, "pyrit.backend.routes.targets.delete_entry_async"),
    ("scorers", RegistryRecipeKind.SCORERS, "pyrit.backend.routes.scorers.delete_entry_async"),
    ("techniques", RegistryRecipeKind.TECHNIQUES, "pyrit.backend.routes.techniques.delete_entry_async"),
]
_REFUSALS = [
    (RegistryEntryChangedError("It changed since it was read."), 409),
    (RegistryEntryInUseError("It is used by saved technique 'send'."), 409),
    (SavedEntryStorageError("Saved entries can't be read right now."), 503),
]


@pytest.fixture
def client(compatibility_headers: dict[str, str]) -> Iterator[TestClient]:
    with (
        patch.object(app.state, "registry_recipes_source", "/recipes", create=True),
        patch.object(app.state, "authentication_policy", _ADMIN),
    ):
        yield TestClient(app, headers=compatibility_headers)


def test_the_failure_route_deletes_a_listed_file_with_the_version_it_was_listed_with(client: TestClient) -> None:
    with patch(_UNRESTORED, AsyncMock(return_value=True)) as delete:
        response = client.delete("/api/saved-entries/converters/ghost?expected_version=v1")

    assert response.status_code == 204
    assert delete.call_args.kwargs["kind"] is RegistryRecipeKind.CONVERTERS
    assert (delete.call_args.kwargs["name"], delete.call_args.kwargs["expected_version"]) == ("ghost", "v1")
    assert delete.call_args.kwargs["recipes_source"] == "/recipes"


def test_the_failure_route_points_an_entry_that_restored_to_its_kind_route(client: TestClient) -> None:
    with patch(_UNRESTORED, AsyncMock(return_value=False)):
        response = client.delete("/api/saved-entries/converters/cat_replace?expected_version=v1")

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "No saved converter named 'cat_replace' is listed as failed to restore. Delete one that was restored with "
        "DELETE /api/converters/cat_replace."
    )


@pytest.mark.parametrize(("error", "status_code"), _REFUSALS)
def test_the_failure_route_says_why_it_didnt_delete(client: TestClient, error: Exception, status_code: int) -> None:
    with patch(_UNRESTORED, AsyncMock(side_effect=error)):
        response = client.delete("/api/saved-entries/converters/ghost?expected_version=v1")

    assert response.status_code == status_code
    assert response.json()["detail"] == str(error)


@pytest.mark.parametrize(
    "path", ["/api/saved-entries/converters/Cat-Replace", "/api/saved-entries/presets/cat_replace"]
)
def test_a_name_or_kind_that_cant_be_saved_is_refused(client: TestClient, path: str) -> None:
    with patch(_UNRESTORED, AsyncMock(return_value=True)) as delete:
        response = client.delete(path)

    assert response.status_code == 422
    delete.assert_not_awaited()


def test_only_an_administrator_can_delete_a_file_that_failed_to_restore(client: TestClient) -> None:
    with patch.object(app.state, "authentication_policy", _SIGNED_IN), patch(_UNRESTORED, AsyncMock()) as delete:
        response = client.delete("/api/saved-entries/converters/ghost?expected_version=v1")

    assert response.status_code == 403
    delete.assert_not_awaited()


@pytest.mark.parametrize(("path", "kind", "target"), _KIND_ROUTES)
def test_anyone_signed_in_deletes_an_entry_through_its_kind_route(
    client: TestClient, path: str, kind: RegistryRecipeKind, target: str
) -> None:
    with patch.object(app.state, "authentication_policy", _SIGNED_IN), patch(target, AsyncMock()) as delete:
        response = client.delete(f"/api/{path}/formal_tone?expected_hash=abc123")

    assert response.status_code == 204
    assert delete.call_args.kwargs["kind"] is kind
    assert (delete.call_args.kwargs["name"], delete.call_args.kwargs["expected_hash"]) == ("formal_tone", "abc123")
    assert delete.call_args.kwargs["recipes_source"] == "/recipes"


@pytest.mark.parametrize(("path", "kind", "target"), _KIND_ROUTES)
def test_a_kind_route_answers_404_for_a_name_nobody_can_see(
    client: TestClient, path: str, kind: RegistryRecipeKind, target: str
) -> None:
    with patch(target, AsyncMock(return_value=None)):
        response = client.delete(f"/api/{path}/missing")

    assert response.status_code == 404


@pytest.mark.parametrize(("error", "status_code"), _REFUSALS)
def test_a_kind_route_says_why_it_didnt_delete(client: TestClient, error: Exception, status_code: int) -> None:
    with patch("pyrit.backend.routes.targets.delete_entry_async", AsyncMock(side_effect=error)):
        response = client.delete("/api/targets/chat")

    assert response.status_code == status_code
    assert response.json()["detail"] == str(error)


def _app_in_state(state: str) -> FastAPI:
    runtime_app = FastAPI()
    runtime_app.state.authentication_policy = _ADMIN
    runtime = RuntimeLifecycle(app=runtime_app, source=ConfigurationFileService(config_file_value=None))
    runtime.state = state
    runtime_app.state.runtime_lifecycle = runtime
    runtime_app.add_middleware(RuntimeAdmissionMiddleware)
    for router in (saved_entries.router, converters.router, targets.router):
        runtime_app.include_router(router, prefix="/api")
    return runtime_app


async def test_only_a_file_that_failed_to_restore_can_be_deleted_while_the_runtime_isnt_ready() -> None:
    transport = httpx.ASGITransport(app=_app_in_state("failed"))
    with (
        patch(_UNRESTORED, AsyncMock(return_value=True)) as delete_unrestored,
        patch("pyrit.backend.routes.targets.delete_entry_async", AsyncMock()) as delete_target,
    ):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            deleted = await http.delete("/api/saved-entries/converters/ghost?expected_version=v1")
            target = await http.delete("/api/targets/chat")
            listed = await http.get("/api/converters")

    assert deleted.status_code == 204
    delete_unrestored.assert_awaited_once()
    assert (target.status_code, listed.status_code) == (503, 503)
    delete_target.assert_not_awaited()


async def test_deleting_a_file_that_failed_to_restore_waits_while_the_runtime_is_starting() -> None:
    transport = httpx.ASGITransport(app=_app_in_state("initializing"))
    with patch(_UNRESTORED, AsyncMock()) as delete:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            deleted = await http.delete("/api/saved-entries/converters/ghost?expected_version=v1")

    assert deleted.status_code == 503
    delete.assert_not_awaited()


async def test_a_lone_saved_entry_delete_doesnt_wait_for_itself() -> None:
    entry = MagicMock()

    async def delete_calling_the_wait_async(*, wait_until_unused_async: Any, **_: object) -> object:
        await wait_until_unused_async(entry)
        return entry

    transport = httpx.ASGITransport(app=_app_in_state("ready"))
    with (
        patch("pyrit.backend.services.saved_entries.delete_registry_entry_async", delete_calling_the_wait_async),
        patch("pyrit.backend.services.saved_entries.registry_entry_origin", return_value=RegistryEntryOrigin.SAVED),
        patch("pyrit.backend.services.saved_entries._registered_anywhere", return_value=True),
    ):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            # The delete request is admitted work too, so the wait must not count it.
            response = await http.delete("/api/targets/chat")

    assert response.status_code == 204
