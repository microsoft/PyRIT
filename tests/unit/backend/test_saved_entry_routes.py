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
from pyrit.backend.models.saved_entries import SavedEntryResponse, SavedEntryUpdateResponse
from pyrit.backend.routes import converters, saved_entries, targets
from pyrit.backend.services.configuration_file_service import ConfigurationFileService
from pyrit.backend.services.runtime_lifecycle import RuntimeLifecycle
from pyrit.backend.services.saved_entry_edit import SavedEntryNotFoundError, SavedEntryRequestError
from pyrit.models.catalog import RegistryEntryOrigin, RegistryRecipeKind, ServerCredential
from pyrit.registry import (
    NotSaveableError,
    RegistryEntryChangedError,
    RegistryEntryInUseError,
    SavedEntryConflictError,
    SavedEntryStorageError,
    SavedEntryUnusableError,
)

_ADMIN = AuthenticationPolicy(mode="local", allow_unauthenticated_admin=True)
_SIGNED_IN = AuthenticationPolicy(mode="local")
_UNRESTORED = "pyrit.backend.routes.saved_entries.delete_unrestored_entry_async"
_GET = "pyrit.backend.routes.saved_entries.get_saved_entry_async"
_UPDATE = "pyrit.backend.routes.saved_entries.update_saved_entry_async"
_ENTRY = SavedEntryResponse(kind=RegistryRecipeKind.CONVERTERS, name="cat_replace", version="v1")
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
        patch("pyrit.backend.services.saved_entries.registered_anywhere", return_value=True),
    ):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            # The delete request is admitted work too, so the wait must not count it.
            response = await http.delete("/api/targets/chat")

    assert response.status_code == 204


def test_get_describes_the_saved_file(client: TestClient) -> None:
    with patch(_GET, AsyncMock(return_value=_ENTRY)) as get:
        response = client.get("/api/saved-entries/converters/cat_replace")

    assert response.status_code == 200
    assert response.json() == {
        "kind": "converters",
        "name": "cat_replace",
        "version": "v1",
        "problem": None,
        "recipe": None,
    }
    assert get.call_args.kwargs["recipes_source"] == "/recipes"
    assert get.call_args.kwargs["kind"] is RegistryRecipeKind.CONVERTERS


@pytest.mark.parametrize(
    ("error", "status_code"),
    [(SavedEntryNotFoundError("No saved converter is named 'x'."), 404), (SavedEntryStorageError("down"), 503)],
)
def test_get_explains_why_it_found_nothing(client: TestClient, error: Exception, status_code: int) -> None:
    with patch(_GET, AsyncMock(side_effect=error)):
        response = client.get("/api/saved-entries/converters/cat_replace")

    assert response.status_code == status_code


def test_anyone_signed_in_reads_and_changes_a_saved_entry(client: TestClient) -> None:
    updated = SavedEntryUpdateResponse(**_ENTRY.model_dump(), running=True)
    with (
        patch.object(app.state, "authentication_policy", _SIGNED_IN),
        patch(_GET, AsyncMock(return_value=_ENTRY)),
        patch(_UPDATE, AsyncMock(return_value=updated)) as update,
    ):
        read = client.get("/api/saved-entries/converters/cat_replace")
        changed = client.put("/api/saved-entries/converters/cat_replace", json={"expected_version": "v1", "recipe": {}})

    assert (read.status_code, changed.status_code) == (200, 200)
    # Settings only an administrator can use are still refused, as for a new entry.
    assert update.call_args.kwargs["is_admin"] is False


def test_put_sends_the_changed_recipe_and_returns_the_saved_file(client: TestClient) -> None:
    updated = SavedEntryUpdateResponse(**_ENTRY.model_dump(), running=True, still_using_old=["temporary converter 'x'"])
    with patch(_UPDATE, AsyncMock(return_value=updated)) as update:
        response = client.put(
            "/api/saved-entries/converters/cat_replace",
            json={"expected_version": "v1", "recipe": {"params": {"pattern": "cat", "replace": "bird"}}},
        )

    assert response.status_code == 200
    assert (response.json()["running"], response.json()["still_using_old"]) == (True, ["temporary converter 'x'"])
    body = update.call_args.kwargs["request"]
    assert (body.expected_version, body.recipe) == ("v1", {"params": {"pattern": "cat", "replace": "bird"}})


def test_put_passes_the_server_credentials_users_can_pick(client: TestClient) -> None:
    credentials = [ServerCredential(name="contoso", env_var="CONTOSO_KEY", endpoint="https://api.contoso.com/v1")]
    updated = SavedEntryUpdateResponse(kind=RegistryRecipeKind.TARGETS, name="contoso_chat", version="v2", running=True)
    with (
        patch.object(app.state, "server_credentials", credentials, create=True),
        patch(_UPDATE, AsyncMock(return_value=updated)) as update,
    ):
        response = client.put(
            "/api/saved-entries/targets/contoso_chat",
            json={"expected_version": "v1", "recipe": {"server_credential": "contoso"}},
        )

    assert response.status_code == 200
    assert update.call_args.kwargs["server_credentials"] == credentials


@pytest.mark.parametrize(
    "body", [{"recipe": {}}, {"expected_version": "v1"}, {"expected_version": "v1", "recipe": {}, "x": 1}]
)
def test_put_needs_a_version_and_a_recipe(client: TestClient, body: dict[str, object]) -> None:
    with patch(_UPDATE, AsyncMock()) as update:
        response = client.put("/api/saved-entries/converters/cat_replace", json=body)

    assert response.status_code == 422
    update.assert_not_awaited()


@pytest.mark.parametrize(
    ("error", "status_code"),
    [
        (SavedEntryNotFoundError("No saved converter is named 'cat_replace'."), 404),
        (RegistryEntryChangedError("Saved converter 'cat_replace' changed since it was read."), 409),
        (SavedEntryUnusableError("Saved converter 'cat_replace' can't be read or isn't a valid entry."), 409),
        (SavedEntryRequestError("A saved converter's class can't change."), 422),
        (SavedEntryConflictError("Converter 'x' was deleted while this was being saved."), 409),
        (SavedEntryStorageError("Saved converters can't be written right now."), 503),
        (PermissionError("Only an administrator can set trust_remote_code."), 403),
        (ValueError("tone must be one of ..."), 400),
    ],
)
def test_put_explains_why_it_didnt_change_it(client: TestClient, error: Exception, status_code: int) -> None:
    with patch(_UPDATE, AsyncMock(side_effect=error)):
        response = client.put(
            "/api/saved-entries/converters/cat_replace", json={"expected_version": "v1", "recipe": {}}
        )

    assert response.status_code == status_code
    assert response.json()["detail"] == str(error)


def test_put_says_when_the_new_settings_cant_be_saved(client: TestClient) -> None:
    error = NotSaveableError("Uses temporary target 'launch_chat', which won't exist after a restart.")
    with patch(_UPDATE, AsyncMock(side_effect=error)):
        response = client.put(
            "/api/saved-entries/converters/cat_replace", json={"expected_version": "v1", "recipe": {}}
        )

    assert response.status_code == 400
    assert response.json()["type"] == "/errors/not-saveable"
    assert response.json()["detail"] == str(error)
