# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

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
from pyrit.backend.services.saved_entry_edit import SavedEntryNotFoundError
from pyrit.backend.services.target_service import TargetIdentityChangeError
from pyrit.converter import Base64Converter
from pyrit.exceptions import TargetUnhealthyError
from pyrit.models import TargetHealth, TargetHealthStatus
from pyrit.models.catalog import RegistryRecipeKind, RestoreFailure, RestoreFailureReason, ServerCredential
from pyrit.registry import (
    ConverterRegistry,
    NotSaveableError,
    RegistryEntryChangedError,
    RegistryEntryInUseError,
    SavedEntryConflictError,
    SavedEntryEditError,
    SavedEntryStorageError,
    SavedEntryUnusableError,
    TargetRegistry,
)
from pyrit.registry.instance_registry import SAVED_ENTRY_METADATA_KEY
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.mocks import MockPromptTarget

_ADMIN = AuthenticationPolicy(mode="local", allow_unauthenticated_admin=True)
_SIGNED_IN = AuthenticationPolicy(mode="local")
_UNRESTORED = "pyrit.backend.routes.saved_entries.delete_unrestored_entry_async"
_GET = "pyrit.backend.routes.common.get_saved_entry_async"
_UPDATE = "pyrit.backend.routes.common.update_saved_entry_async"
_RECIPE = {
    "class_module": "pyrit.converter.search_replace_converter",
    "class_name": "SearchReplaceConverter",
    "params": {"pattern": "cat", "replace": "bird"},
}
_EDIT_ROUTES = [
    (
        "targets",
        RegistryRecipeKind.TARGETS,
        {"class_module": "pyrit.prompt_target.text_target", "class_name": "TextTarget", "params": {}},
    ),
    ("converters", RegistryRecipeKind.CONVERTERS, _RECIPE),
    (
        "scorers",
        RegistryRecipeKind.SCORERS,
        {"class_module": "pyrit.score.true_false.substring_scorer", "class_name": "SubStringScorer", "params": {}},
    ),
    ("techniques", RegistryRecipeKind.TECHNIQUES, {"type": "PromptSendingAttack", "tags": ["patient"]}),
]
_KIND_ROUTES = [
    ("targets", RegistryRecipeKind.TARGETS, "pyrit.backend.routes.targets.delete_registry_entry_async"),
    ("scorers", RegistryRecipeKind.SCORERS, "pyrit.backend.routes.scorers.delete_registry_entry_async"),
    ("techniques", RegistryRecipeKind.TECHNIQUES, "pyrit.backend.routes.techniques.delete_registry_entry_async"),
]
# A changed entry gets a type the dialog offers to read it again by; the other refusals don't.
_REFUSALS = [
    (RegistryEntryChangedError("It changed since it was read."), 409, "/errors/entry-changed"),
    (RegistryEntryInUseError("It is used by saved technique 'send'."), 409, None),
    (SavedEntryStorageError("Saved entries can't be read right now."), 503, None),
]


@pytest.fixture
def client(compatibility_headers: dict[str, str]) -> Iterator[TestClient]:
    with (
        patch.object(app.state, "registry_recipes_source", "/recipes", create=True),
        patch.object(app.state, "authentication_policy", _ADMIN),
    ):
        yield TestClient(app, headers=compatibility_headers)


def test_the_failure_route_deletes_a_listed_file_with_the_version_it_was_listed_with(client: TestClient) -> None:
    with patch(_UNRESTORED, AsyncMock(return_value=None)) as delete:
        response = client.delete("/api/saved-entries/converters/ghost?expected_version=v1")

    assert response.status_code == 204
    assert delete.call_args.kwargs["kind"] is RegistryRecipeKind.CONVERTERS
    assert (delete.call_args.kwargs["name"], delete.call_args.kwargs["expected_version"]) == ("ghost", "v1")
    assert delete.call_args.kwargs["recipes_source"] == "/recipes"


@pytest.mark.parametrize(("error", "status_code", "problem_type"), _REFUSALS)
def test_the_failure_route_says_why_it_didnt_delete(
    client: TestClient, error: Exception, status_code: int, problem_type: str | None
) -> None:
    with patch(_UNRESTORED, AsyncMock(side_effect=error)):
        response = client.delete("/api/saved-entries/converters/ghost?expected_version=v1")

    assert response.status_code == status_code
    assert (response.json()["detail"], response.json().get("type")) == (str(error), problem_type)


@pytest.mark.parametrize(
    "path", ["/api/saved-entries/converters/Cat-Replace", "/api/saved-entries/presets/cat_replace"]
)
def test_a_name_or_kind_that_cant_be_saved_is_refused(client: TestClient, path: str) -> None:
    with patch(_UNRESTORED, AsyncMock(return_value=None)) as delete:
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
    assert delete.call_args.kwargs["source"] == "/recipes"


@pytest.mark.parametrize(("path", "kind", "target"), _KIND_ROUTES)
def test_a_kind_route_answers_404_for_a_name_nobody_can_see(
    client: TestClient, path: str, kind: RegistryRecipeKind, target: str
) -> None:
    with patch(target, AsyncMock(return_value=None)):
        response = client.delete(f"/api/{path}/missing")

    assert response.status_code == 404


@pytest.mark.parametrize(("path", "kind", "target"), _KIND_ROUTES)
@pytest.mark.parametrize(("error", "status_code", "problem_type"), _REFUSALS)
def test_a_kind_route_says_why_it_didnt_delete(
    client: TestClient,
    path: str,
    kind: RegistryRecipeKind,
    target: str,
    error: Exception,
    status_code: int,
    problem_type: str | None,
) -> None:
    with patch(target, AsyncMock(side_effect=error)):
        response = client.delete(f"/api/{path}/chat")

    assert response.status_code == status_code
    assert (response.json()["detail"], response.json().get("type")) == (str(error), problem_type)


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
        patch(_UNRESTORED, AsyncMock(return_value=None)) as delete_unrestored,
        patch("pyrit.backend.routes.targets.delete_registry_entry_async", AsyncMock()) as delete_target,
    ):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            deleted = await http.delete("/api/saved-entries/converters/ghost?expected_version=v1")
            target = await http.delete("/api/targets/chat")
            listed = await http.get("/api/converters")

    assert deleted.status_code == 204
    delete_unrestored.assert_awaited_once()
    assert (target.status_code, listed.status_code) == (503, 503)
    delete_target.assert_not_awaited()


def _app_listing(*names: str, state: str = "failed") -> FastAPI:
    """An app whose runtime lists the named converters as failed to restore."""
    runtime_app = _app_in_state(state)
    runtime_app.state.registry_recipes_source = "/recipes"
    runtime_app.state.runtime_lifecycle.restore_failures = [
        RestoreFailure(
            kind=RegistryRecipeKind.CONVERTERS, name=name, reason=RestoreFailureReason.BUILD_ERROR, message="x"
        )
        for name in names
    ]
    return runtime_app


@pytest.mark.parametrize(
    ("state", "applying", "read_status"),
    [("initializing", False, 503), ("restart-required", False, 503), ("failed", True, 200)],
)
async def test_the_failure_routes_wait_for_a_configuration_and_their_changes_wait_for_an_apply(
    state: str, applying: bool, read_status: int
) -> None:
    runtime_app = _app_listing("ghost", state=state)
    transport = httpx.ASGITransport(app=runtime_app)
    described = SavedEntryResponse(kind=RegistryRecipeKind.CONVERTERS, name="ghost", version="v1")
    with (
        # This test's own task stands in for an apply that hasn't finished, which the runtime still reports as failed
        # until its checks pass.
        patch.object(runtime_app.state.runtime_lifecycle, "apply_task", asyncio.current_task() if applying else None),
        patch(_GET, AsyncMock(return_value=described)) as get,
        patch(_UPDATE, AsyncMock()) as update,
        patch(_UNRESTORED, AsyncMock()) as delete,
    ):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            responses = [
                await http.get("/api/saved-entries/converters/ghost"),
                await http.put(
                    "/api/saved-entries/converters/ghost", json={"expected_version": "v1", "recipe": _RECIPE}
                ),
                await http.delete("/api/saved-entries/converters/ghost?expected_version=v1"),
            ]

    assert [response.status_code for response in responses] == [read_status, 503, 503]
    assert get.await_count == (1 if read_status == 200 else 0)
    update.assert_not_awaited()
    delete.assert_not_awaited()


async def test_the_failure_routes_read_fix_and_delete_only_a_file_listed_as_failed_to_restore() -> None:
    transport = httpx.ASGITransport(app=_app_listing("ghost"))
    described = SavedEntryResponse(kind=RegistryRecipeKind.CONVERTERS, name="ghost", version="v1")
    fixed = SavedEntryUpdateResponse(kind=RegistryRecipeKind.CONVERTERS, name="ghost", version="v2", running=False)
    body = {"expected_version": "v1", "recipe": _RECIPE}
    with patch(_GET, AsyncMock(return_value=described)) as get, patch(_UPDATE, AsyncMock(return_value=fixed)) as update:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            read = await http.get("/api/saved-entries/converters/ghost")
            changed = await http.put("/api/saved-entries/converters/ghost", json=body)
            unlisted = [
                await http.get("/api/saved-entries/converters/cat_replace"),
                await http.put("/api/saved-entries/converters/cat_replace", json=body),
                await http.delete("/api/saved-entries/converters/cat_replace?expected_version=v1"),
            ]

    assert (read.status_code, changed.status_code) == (200, 200)
    assert get.call_args.kwargs == {
        "kind": RegistryRecipeKind.CONVERTERS,
        "name": "ghost",
        "recipes_source": "/recipes",
        "running_only": False,
    }
    assert (update.call_args.kwargs["running_only"], update.call_args.kwargs["is_admin"]) == (False, True)
    assert [response.status_code for response in unlisted] == [404, 404, 404]
    assert {response.json()["detail"] for response in unlisted} == {
        (
            "No saved converter named 'cat_replace' is listed as failed to restore. Read, change, or delete one that "
            "was restored through /api/converters/cat_replace."
        )
    }
    assert (get.await_count, update.await_count) == (1, 1)


@pytest.mark.parametrize("method", ["GET", "PUT"])
def test_only_an_administrator_reads_or_fixes_a_file_that_failed_to_restore(client: TestClient, method: str) -> None:
    with (
        patch.object(app.state, "authentication_policy", _SIGNED_IN),
        patch(_GET, AsyncMock()) as get,
        patch(_UPDATE, AsyncMock()) as update,
    ):
        response = client.request(
            method,
            "/api/saved-entries/converters/ghost",
            json={"expected_version": "v1", "recipe": _RECIPE} if method == "PUT" else None,
        )

    assert response.status_code == 403
    get.assert_not_awaited()
    update.assert_not_awaited()


async def test_two_fixes_run_at_once_and_reinitializing_waits_for_them() -> None:
    runtime_app = _app_listing("ghost_a", "ghost_b")
    runtime = runtime_app.state.runtime_lifecycle
    one_running, both_running, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    running: list[str] = []

    async def fix_async(**kwargs: Any) -> SavedEntryUpdateResponse:
        running.append(kwargs["name"])
        one_running.set()
        if len(running) == 2:
            both_running.set()
        await release.wait()
        return SavedEntryUpdateResponse(kind=kwargs["kind"], name=kwargs["name"], version="v2", running=False)

    body = {"expected_version": "v1", "recipe": _RECIPE}
    transport = httpx.ASGITransport(app=runtime_app)
    with patch(_UPDATE, AsyncMock(side_effect=fix_async)):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            fixes = [
                asyncio.create_task(http.put(f"/api/saved-entries/converters/{name}", json=body))
                for name in ("ghost_a", "ghost_b")
            ]
            try:
                await asyncio.wait_for(one_running.wait(), TEST_WATCHDOG_SECONDS)
                # Fixes take turns on the saved entry lock only, so a running one doesn't hold the lock that
                # configuration writes take, and the other doesn't wait for it.
                edit_lock_held = runtime.edit_lock.locked()
                if not edit_lock_held:
                    await asyncio.wait_for(both_running.wait(), TEST_WATCHDOG_SECONDS)
                applying = runtime.begin_apply(version="v1")
            finally:
                release.set()
            responses = await asyncio.gather(*fixes)

    assert edit_lock_held is False
    assert [response.status_code for response in responses] == [200, 200]
    assert applying.outcome == "busy"


@pytest.mark.parametrize(("path", "kind", "recipe"), _EDIT_ROUTES)
def test_anyone_signed_in_reads_and_changes_a_saved_entry_through_its_kind_route(
    client: TestClient, path: str, kind: RegistryRecipeKind, recipe: dict[str, Any]
) -> None:
    described = SavedEntryResponse(kind=kind, name="chat", version="v1")
    changed = SavedEntryUpdateResponse(kind=kind, name="chat", version="v2", running=True)
    with (
        patch.object(app.state, "authentication_policy", _SIGNED_IN),
        patch(_GET, AsyncMock(return_value=described)) as get,
        patch(_UPDATE, AsyncMock(return_value=changed)) as update,
    ):
        read = client.get(f"/api/{path}/chat/recipe")
        edit = client.put(f"/api/{path}/chat", json={"expected_version": "v1", "recipe": recipe})

    assert (read.status_code, edit.status_code) == (200, 200)
    assert get.call_args.kwargs == {"kind": kind, "name": "chat", "recipes_source": "/recipes", "running_only": True}
    assert (update.call_args.kwargs["kind"], update.call_args.kwargs["name"]) == (kind, "chat")
    # Only a running saved entry is changed here, with the caller's own rights, as for a new entry.
    assert (update.call_args.kwargs["running_only"], update.call_args.kwargs["is_admin"]) == (True, False)
    assert update.call_args.kwargs["request"].recipe.model_dump(exclude_unset=True) == recipe
    assert edit.json()["version"] == "v2"


def test_get_describes_the_saved_file_without_who_saved_it(client: TestClient) -> None:
    described = SavedEntryResponse.model_validate(
        {
            "kind": "converters",
            "name": "cat_replace",
            "version": "v1",
            "recipe": {**_RECIPE, "owner": {"oid": "00000000-0000-0000-0000-000000000001", "name": "Ada"}},
        }
    )
    with patch(_GET, AsyncMock(return_value=described)):
        response = client.get("/api/converters/cat_replace/recipe")

    assert response.status_code == 200
    assert response.json() == {
        "kind": "converters",
        "name": "cat_replace",
        "version": "v1",
        "problem": None,
        "recipe": {**_RECIPE, "schema_version": 1},
    }


@pytest.mark.parametrize(
    ("error", "status_code"),
    [(SavedEntryNotFoundError("No saved converter is named 'x'."), 404), (SavedEntryStorageError("down"), 503)],
)
def test_get_explains_why_it_found_nothing(client: TestClient, error: Exception, status_code: int) -> None:
    with patch(_GET, AsyncMock(side_effect=error)):
        response = client.get("/api/converters/cat_replace/recipe")

    assert response.status_code == status_code
    assert response.json()["detail"] == str(error)


def test_put_passes_the_server_credentials_users_can_pick(client: TestClient) -> None:
    credentials = [ServerCredential(name="contoso", env_var="CONTOSO_KEY", endpoint="https://api.contoso.com/v1")]
    changed = SavedEntryUpdateResponse(kind=RegistryRecipeKind.TARGETS, name="contoso_chat", version="v2", running=True)
    recipe = {
        "class_module": "pyrit.prompt_target.openai.openai_chat_target",
        "class_name": "OpenAIChatTarget",
        "params": {"endpoint": "https://api.contoso.com/v1", "model_name": "gpt-4o"},
        "server_credential": "contoso",
    }
    with (
        patch.object(app.state, "server_credentials", credentials, create=True),
        patch(_UPDATE, AsyncMock(return_value=changed)) as update,
    ):
        response = client.put("/api/targets/contoso_chat", json={"expected_version": "v1", "recipe": recipe})

    assert response.status_code == 200
    assert update.call_args.kwargs["server_credentials"] == credentials


@pytest.mark.parametrize(
    "body",
    [
        {"recipe": _RECIPE},
        {"expected_version": "v1"},
        {"expected_version": "v1", "recipe": _RECIPE, "x": 1},
        {"expected_version": "v1", "recipe": {"params": {"pattern": "cat"}}},
        {"expected_version": "v1", "recipe": {**_RECIPE, "params": None}},
        {"expected_version": "v1", "recipe": {**_RECIPE, "name": "other_replace"}},
        {"expected_version": "v1", "recipe": {"type": "PromptSendingAttack", "persist": False}},
    ],
)
def test_put_needs_a_version_and_a_whole_recipe(client: TestClient, body: dict[str, Any]) -> None:
    with patch(_UPDATE, AsyncMock()) as update:
        response = client.put("/api/converters/cat_replace", json=body)

    assert response.status_code == 422
    update.assert_not_awaited()


@pytest.mark.parametrize(
    ("error", "status_code", "problem_type"),
    [
        (SavedEntryNotFoundError("No saved converter is named 'cat_replace'."), 404, None),
        (
            RegistryEntryChangedError("Saved converter 'cat_replace' changed since it was read."),
            409,
            "/errors/entry-changed",
        ),
        (
            SavedEntryUnusableError(
                name="cat_replace",
                failure=RestoreFailure(
                    kind=RegistryRecipeKind.CONVERTERS,
                    name="cat_replace",
                    reason=RestoreFailureReason.INVALID_RECIPE,
                    message="Not a JSON object.",
                ),
            ),
            409,
            None,
        ),
        (SavedEntryEditError("A saved converter's class can't change."), 422, None),
        (SavedEntryConflictError("Converter 'x' was deleted while this was being saved."), 409, None),
        (SavedEntryStorageError("Saved converters can't be written right now."), 503, None),
        (PermissionError("Only an administrator can set trust_remote_code."), 403, None),
        (ValueError("tone must be one of ..."), 400, None),
    ],
)
def test_put_explains_why_it_didnt_change_it(
    client: TestClient, error: Exception, status_code: int, problem_type: str | None
) -> None:
    with patch(_UPDATE, AsyncMock(side_effect=error)):
        response = client.put("/api/converters/cat_replace", json={"expected_version": "v1", "recipe": _RECIPE})

    assert response.status_code == status_code
    assert (response.json()["detail"], response.json().get("type")) == (str(error), problem_type)


def test_put_of_a_target_a_test_request_shows_cant_be_used_says_why_it_wasnt_changed(client: TestClient) -> None:
    error = TargetUnhealthyError(
        unhealthy_targets=[
            (
                "saved_chat",
                TargetHealth(status=TargetHealthStatus.UNHEALTHY, reason="The provider rejected its key (HTTP 401)."),
            )
        ]
    )
    recipe = {"class_module": "pyrit.prompt_target.text_target", "class_name": "TextTarget", "params": {}}
    with patch(_UPDATE, AsyncMock(side_effect=error)):
        response = client.put("/api/targets/saved_chat", json={"expected_version": "v1", "recipe": recipe})

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "The target wasn't changed, because a test request shows it can't be used. The provider rejected its key "
        "(HTTP 401). If the check is wrong, whoever runs the server can turn health checks off with "
        "'target_health_checks: false' in its PyRIT configuration."
    )


def test_put_of_a_target_says_when_the_new_settings_would_change_the_identity_it_must_keep(client: TestClient) -> None:
    error = TargetIdentityChangeError("These settings change the identity of saved target 'chat'.")
    body = {"expected_version": "v1", "recipe": _EDIT_ROUTES[0][2], "require_same_identity": True}
    with patch(_UPDATE, AsyncMock(side_effect=error)) as update:
        response = client.put("/api/targets/chat", json=body)
        converter = client.put("/api/converters/cat_replace", json={**body, "recipe": _RECIPE})

    assert response.status_code == 409
    assert (response.json()["type"], response.json()["detail"]) == ("/errors/identity-change", str(error))
    assert update.call_args.kwargs["require_same_identity"] is True
    # Only chats' targets are tied to an identity, so the other kinds don't take it.
    assert converter.status_code == 422
    update.assert_awaited_once()


def test_put_says_when_the_new_settings_cant_be_saved(client: TestClient) -> None:
    error = NotSaveableError("Uses temporary target 'launch_chat', which won't exist after a restart.")
    with patch(_UPDATE, AsyncMock(side_effect=error)):
        response = client.put("/api/converters/cat_replace", json={"expected_version": "v1", "recipe": _RECIPE})

    assert response.status_code == 400
    assert response.json()["type"] == "/errors/not-saveable"
    assert response.json()["detail"] == str(error)


@pytest.mark.usefixtures("patch_central_database")
def test_a_kind_route_never_shows_a_credential_a_saved_file_holds(client: TestClient, tmp_path: Path) -> None:
    path = tmp_path / "targets" / "saved_chat.json"
    path.parent.mkdir()
    path.write_text(
        json.dumps(
            {
                "class_module": "pyrit.prompt_target.openai.openai_chat_target",
                "class_name": "OpenAIChatTarget",
                "auth_mode": "api_key",
                "params": {"endpoint": "https://api.contoso.com/v1", "model_name": "gpt-4o", "api_key": "sk-secret"},
            }
        ),
        encoding="utf-8",
    )
    TargetRegistry.reset_registry_singleton()
    try:
        TargetRegistry.get_registry_singleton().instances.register(
            MockPromptTarget(), name="saved_chat", metadata={SAVED_ENTRY_METADATA_KEY: "targets"}
        )
        with (
            patch.object(app.state, "registry_recipes_source", str(tmp_path)),
            patch.object(app.state, "authentication_policy", _SIGNED_IN),
        ):
            response = client.get("/api/targets/saved_chat/recipe")
    finally:
        TargetRegistry.reset_registry_singleton()

    assert response.status_code == 200
    assert response.json() == {
        "kind": "targets",
        "name": "saved_chat",
        "version": hashlib.sha256(path.read_bytes()).hexdigest(),
        "problem": "unsupported_credential",
        "recipe": None,
    }
    assert "sk-secret" not in response.text


@pytest.mark.usefixtures("patch_central_database")
def test_a_kind_route_doesnt_read_or_change_an_entry_that_isnt_saved(client: TestClient) -> None:
    ConverterRegistry.reset_registry_singleton()
    try:
        ConverterRegistry.get_registry_singleton().instances.register(Base64Converter(), name="launch_base64")
        read = client.get("/api/converters/launch_base64/recipe")
        changed = client.put(
            "/api/converters/launch_base64",
            json={
                "expected_version": "v1",
                "recipe": {"class_module": "pyrit.converter.base64_converter", "class_name": "Base64Converter"},
            },
        )
    finally:
        ConverterRegistry.reset_registry_singleton()

    assert (read.status_code, changed.status_code) == (404, 409)
    assert read.json()["detail"] == "No saved converter is named 'launch_base64'."
    assert changed.json()["detail"] == (
        "Converter 'launch_base64' isn't a saved converter, so it can't be changed this way."
    )
