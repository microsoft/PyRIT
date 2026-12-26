# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import hashlib
import json
import logging
import threading
from collections.abc import AsyncGenerator, Iterator
from contextlib import asynccontextmanager, nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from pyrit.backend.models import CreateConverterRequest, CreateScorerRequest, CreateTargetRequest
from pyrit.backend.models.saved_entries import UpdateSavedEntryRequest
from pyrit.backend.models.techniques import CreateTechniqueRequest
from pyrit.backend.services import ConverterService, TargetService, get_converter_service, get_target_service
from pyrit.backend.services.component_lifecycle import release_component_async
from pyrit.backend.services.saved_entry_edit import (
    SavedEntryNotFoundError,
    get_saved_entry_async,
    update_saved_entry_async,
)
from pyrit.backend.services.saved_entry_restore import build_saved_entry_async, build_unregistered_entry_async
from pyrit.backend.services.scorer_service import ScorerService, get_scorer_service
from pyrit.backend.services.target_service import TargetIdentityChangeError
from pyrit.backend.services.technique_service import TechniqueService, get_technique_service
from pyrit.converter import SearchReplaceConverter, ToneConverter
from pyrit.exceptions import TargetUnhealthyError
from pyrit.executor.attack import PromptSendingAttack
from pyrit.models import TargetHealth, TargetHealthStatus
from pyrit.models.catalog import (
    ComponentRecipe,
    RegistryEntryOrigin,
    RegistryRecipeKind,
    RegistryRestoreReport,
    RestoreFailureReason,
    SavedEntryOwner,
    SavedEntryRef,
    ServerCredential,
    StoredRecipe,
)
from pyrit.models.catalog.registry_recipe import RECIPE_SCHEMA_VERSION
from pyrit.models.component_spec import SourceInstanceSpec
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.registry import (
    AttackTechniqueRegistry,
    ConverterRegistry,
    NotSaveableError,
    RegistryEntryChangedError,
    SavedEntryConflictError,
    SavedEntryEditError,
    SavedEntryStorageError,
    SavedEntryUnusableError,
    ScorerRegistry,
    TargetRegistry,
    hold_saved_entry_lock_async,
)
from pyrit.registry.file_document_storage import DocumentConflictError, DocumentStorageUnavailableError
from pyrit.registry.instance_registry import (
    RegistryNameTakenError,
    registration_origin,
    registry_entry_origin,
)
from pyrit.registry.registry_recipe_restore import RegistryRecipeRestorer
from pyrit.registry.registry_recipe_storage import RegistryRecipeStorage
from pyrit.scenario import AttackTechniqueFactory
from pyrit.setup.initializers.techniques import build_technique_factories
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.mocks import MockPromptTarget

ADA = SavedEntryOwner(oid="00000000-0000-0000-0000-000000000001", name="Ada")
BEN_OID = "00000000-0000-0000-0000-000000000002"
CONVERTERS, TARGETS = RegistryRecipeKind.CONVERTERS, RegistryRecipeKind.TARGETS
SCORERS, TECHNIQUES = RegistryRecipeKind.SCORERS, RegistryRecipeKind.TECHNIQUES
_CONTOSO = ServerCredential(name="contoso", env_var="CONTOSO_TEST_KEY", endpoint="https://api.contoso.com/v1")
_CONTOSO_EU = ServerCredential(
    name="contoso_eu", env_var="CONTOSO_EU_TEST_KEY", endpoint="https://eu.api.contoso.com/v1"
)
_SAVED_CHAT = {
    "schema_version": 1,
    "class_module": "pyrit.prompt_target.openai.openai_chat_target",
    "class_name": "OpenAIChatTarget",
    "auth_mode": "identity",
    "params": {"endpoint": "https://contoso.openai.azure.com/openai/v1", "model_name": "gpt-4o", "headers": "{}"},
    "owner": {"oid": ADA.oid, "name": "Ada"},
}
_SEARCH_REPLACE_RECIPE = {
    "class_module": "pyrit.converter.search_replace_converter",
    "class_name": "SearchReplaceConverter",
    "params": {"pattern": "cat", "replace": "dog"},
}

pytestmark = pytest.mark.usefixtures("patch_central_database")


@pytest.fixture(autouse=True)
def isolated_registries() -> Iterator[None]:
    # The cached services hold the registries they were made with, so they're made again with the new ones.
    caches = (get_target_service, get_converter_service, get_scorer_service, get_technique_service)
    registries = (TargetRegistry, ConverterRegistry, ScorerRegistry, AttackTechniqueRegistry)
    for registry in registries:
        registry.reset_registry_singleton()
    for cache in caches:
        cache.cache_clear()
    yield
    for registry in registries:
        registry.reset_registry_singleton()
    for cache in caches:
        cache.cache_clear()


def _file(root: Path, kind: RegistryRecipeKind, name: str) -> Path:
    return root / kind.value / f"{name}.json"


def _write(root: Path, kind: RegistryRecipeKind, name: str, document: dict[str, Any] | str) -> None:
    path = _file(root, kind, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document if isinstance(document, str) else json.dumps(document), encoding="utf-8")


def _saved_chat(**params: Any) -> dict[str, Any]:
    return {**_SAVED_CHAT, "params": {**_SAVED_CHAT["params"], **params}}


def _unavailable(root: Path) -> DocumentStorageUnavailableError:
    return DocumentStorageUnavailableError(label="registry recipes", source=str(root), reason="storage is down")


async def _restore(root: Path) -> RegistryRestoreReport:
    """Restore the saved entries through the API's create, as startup does."""
    for cache in (get_target_service, get_converter_service, get_scorer_service, get_technique_service):
        cache.cache_clear()
    build_async = partial(build_saved_entry_async, upload_directory=None)
    return await RegistryRecipeRestorer(source=str(root)).restore_async(build_async=build_async)


async def _save_replace(root: Path) -> None:
    await ConverterService().create_converter_async(
        request=CreateConverterRequest(
            name="cat_replace", type="SearchReplaceConverter", params={"pattern": "cat", "replace": "dog"}, persist=True
        ),
        owner=ADA,
        recipes_source=str(root),
    )


def _register_startup_replace() -> SearchReplaceConverter:
    startup = SearchReplaceConverter(pattern="cat", replace="dog")
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        ConverterRegistry.get_registry_singleton().instances.register(startup, name="startup_replace")
    return startup


async def _save_copy(root: Path) -> None:
    startup = _register_startup_replace()
    await ConverterService().create_converter_async(
        request=CreateConverterRequest(
            name="bird_replace",
            type="SearchReplaceConverter",
            persist=True,
            source=SourceInstanceSpec(
                source_name="startup_replace", source_hash=startup.get_identifier().hash, params={"replace": "bird"}
            ),
        ),
        owner=ADA,
        recipes_source=str(root),
    )


async def _save_listed_chat(root: Path) -> None:
    await TargetService().create_target_async(
        request=CreateTargetRequest(
            name="contoso_chat",
            type="OpenAIChatTarget",
            params={"endpoint": "https://api.contoso.com/v1", "model_name": "gpt-4o"},
            server_credential="contoso",
            persist=True,
        ),
        owner=ADA,
        recipes_source=str(root),
        server_credentials=[_CONTOSO],
    )


async def _save_scorer(root: Path, name: str, *, type_name: str, params: dict[str, Any]) -> None:
    await ScorerService().create_scorer_async(
        request=CreateScorerRequest(name=name, type=type_name, params=params, persist=True),
        owner=ADA,
        recipes_source=str(root),
    )


async def _read(root: Path, kind: RegistryRecipeKind, name: str, *, running_only: bool = False) -> Any:
    """Read a saved entry as the API answers, so its recipe can be sent back changed."""
    details = await get_saved_entry_async(kind=kind, name=name, recipes_source=str(root), running_only=running_only)
    return SimpleNamespace(**details.model_dump(mode="json"))


async def _edit(
    root: Path,
    kind: RegistryRecipeKind,
    name: str,
    *,
    version: str,
    recipe: dict[str, Any],
    is_admin: bool = True,
    server_credentials: tuple[ServerCredential, ...] = (),
    running_only: bool = True,
    require_same_identity: bool = False,
) -> Any:
    """Change a saved entry as the API does: a running one through its kind's route unless ``running_only`` is off."""
    edited = await update_saved_entry_async(
        kind=kind,
        name=name,
        request=UpdateSavedEntryRequest(expected_version=version, recipe=recipe),
        recipes_source=str(root),
        is_admin=is_admin,
        server_credentials=server_credentials,
        running_only=running_only,
        require_same_identity=require_same_identity,
    )
    return SimpleNamespace(**edited.model_dump(mode="json"))


async def test_anyone_signed_in_changes_a_saved_converter_and_a_restart_keeps_the_change(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    old = ConverterRegistry.get_registry_singleton().instances.get("cat_replace")
    details = await _read(tmp_path, CONVERTERS, "cat_replace", running_only=True)
    assert details.recipe == {
        "schema_version": 1,
        "class_module": "pyrit.converter.search_replace_converter",
        "class_name": "SearchReplaceConverter",
        "params": {"pattern": "cat", "replace": "dog"},
    }

    edited = await _edit(
        tmp_path,
        CONVERTERS,
        "cat_replace",
        version=details.version,
        recipe={**details.recipe, "params": {"pattern": "cat", "replace": "bird"}},
        is_admin=False,
    )

    content = _file(tmp_path, CONVERTERS, "cat_replace").read_bytes()
    assert json.loads(content) == {
        "schema_version": 1,
        "class_module": "pyrit.converter.search_replace_converter",
        "class_name": "SearchReplaceConverter",
        "params": {"pattern": "cat", "replace": "bird"},
        "owner": {"oid": ADA.oid, "name": "Ada"},
    }
    assert edited.version == hashlib.sha256(content).hexdigest()
    assert edited.running is True
    entry = ConverterRegistry.get_registry_singleton().instances.get_entry("cat_replace")
    assert entry is not None
    assert entry.instance is not old
    assert entry.instance.get_identifier().params["replace_list"] == ["bird"]
    assert registry_entry_origin(entry.metadata) is RegistryEntryOrigin.SAVED
    ConverterRegistry.reset_registry_singleton()
    assert (await _restore(tmp_path)).failures == []
    restored = ConverterRegistry.get_registry_singleton().instances.get("cat_replace")
    assert restored.get_identifier().params["replace_list"] == ["bird"]


async def test_anyone_signed_in_changes_a_saved_target_and_who_saved_it_stays_in_its_file(tmp_path: Path) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    assert (await _restore(tmp_path)).failures == []
    details = await _read(tmp_path, TARGETS, "saved_chat")

    await _edit(
        tmp_path,
        TARGETS,
        "saved_chat",
        version=details.version,
        recipe={**details.recipe, "params": {**details.recipe["params"], "model_name": "gpt-4o-mini"}},
    )

    saved = json.loads(_file(tmp_path, TARGETS, "saved_chat").read_text())
    assert saved["params"]["model_name"] == "gpt-4o-mini"
    assert saved["owner"] == {"oid": ADA.oid, "name": "Ada"}
    target = TargetRegistry.get_registry_singleton().instances.get("saved_chat")
    assert target._model_name == "gpt-4o-mini"  # type: ignore[attr-defined]


_CHECK_HEALTH = "pyrit.backend.services.target_service._check_new_target_health_async"


async def test_an_edit_of_a_running_target_sends_the_new_target_the_test_request_a_new_target_gets(
    tmp_path: Path,
) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    assert (await _restore(tmp_path)).failures == []
    details = await _read(tmp_path, TARGETS, "saved_chat", running_only=True)

    with patch(_CHECK_HEALTH, AsyncMock()) as check:
        await _edit(
            tmp_path,
            TARGETS,
            "saved_chat",
            version=details.version,
            recipe={**details.recipe, "params": {**details.recipe["params"], "model_name": "gpt-4o-mini"}},
        )

    [checked] = check.await_args.args
    assert checked._model_name == "gpt-4o-mini"
    assert TargetRegistry.get_registry_singleton().instances.get("saved_chat") is checked


async def test_an_edit_of_a_running_target_a_test_request_shows_cant_be_used_changes_nothing(tmp_path: Path) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    assert (await _restore(tmp_path)).failures == []
    instances = TargetRegistry.get_registry_singleton().instances
    old = instances.get("saved_chat")
    details = await _read(tmp_path, TARGETS, "saved_chat", running_only=True)
    before = _file(tmp_path, TARGETS, "saved_chat").read_bytes()
    unhealthy = TargetUnhealthyError(
        unhealthy_targets=[
            ("saved_chat", TargetHealth(status=TargetHealthStatus.UNHEALTHY, reason="No such model (HTTP 404)."))
        ]
    )

    release = AsyncMock(wraps=release_component_async)
    with (
        patch(_CHECK_HEALTH, AsyncMock(side_effect=unhealthy)),
        patch("pyrit.backend.services.target_service.release_component_async", release),
    ):
        with pytest.raises(TargetUnhealthyError) as refusal:
            await _edit(
                tmp_path,
                TARGETS,
                "saved_chat",
                version=details.version,
                recipe={**details.recipe, "params": {**details.recipe["params"], "model_name": "gpt-0"}},
            )

    assert refusal.value is unhealthy
    assert _file(tmp_path, TARGETS, "saved_chat").read_bytes() == before
    assert instances.get("saved_chat") is old
    release.assert_awaited_once()
    assert release.await_args.args[0]._model_name == "gpt-0"


@pytest.mark.parametrize(
    ("class_name", "module", "saved", "sent", "written"),
    [
        (
            "RandomCapitalLettersConverter",
            "random_capital_letters_converter",
            {"percentage": 80.0, "seed": 2**53},
            {"percentage": 80, "seed": 2**53 + 1},
            {"percentage": 80.0, "seed": 2**53 + 1},
        ),
        (
            "RandomCapitalLettersConverter",
            "random_capital_letters_converter",
            {"percentage": 80, "seed": 2**1100},
            {"percentage": 50, "seed": None},
            {"percentage": 50, "seed": 2**1100},
        ),
        (
            "RandomCapitalLettersConverter",
            "random_capital_letters_converter",
            {"percentage": 80, "seed": 7},
            {"percentage": 80, "seed": None},
            {"percentage": 80, "seed": None},
        ),
        (
            "ROT13Converter",
            "rot13_converter",
            {"word_selection_strategy": {"type": "random", "parameters": {"proportion": 0.5, "seed": 2**53 + 1}}},
            {"word_selection_strategy": {"type": "random", "parameters": {"proportion": 1, "seed": 2**53}}},
            {"word_selection_strategy": {"type": "random", "parameters": {"proportion": 1, "seed": 2**53 + 1}}},
        ),
        (
            "ROT13Converter",
            "rot13_converter",
            {"word_selection_strategy": {"type": "indices", "parameters": {"indices": [2**60, 4]}}},
            {"word_selection_strategy": {"type": "indices", "parameters": {"indices": [1152921504606847000, 5, 6]}}},
            {"word_selection_strategy": {"type": "indices", "parameters": {"indices": [2**60, 5, 6]}}},
        ),
    ],
    ids=[
        "whole_float_beside_an_exact_change",
        "seed_too_large_for_a_browser",
        "cleared_seed",
        "rounded_seed_in_a_structured_setting",
        "rounded_index_in_a_longer_list",
    ],
)
async def test_an_edit_keeps_a_number_a_browser_only_wrote_another_way(
    tmp_path: Path, class_name: str, module: str, saved: dict[str, Any], sent: dict[str, Any], written: dict[str, Any]
) -> None:
    _write(
        tmp_path,
        CONVERTERS,
        "numbers",
        {"class_module": f"pyrit.converter.{module}", "class_name": class_name, "params": saved},
    )
    assert (await _restore(tmp_path)).failures == []
    details = await _read(tmp_path, CONVERTERS, "numbers")

    edited = await _edit(
        tmp_path, CONVERTERS, "numbers", version=details.version, recipe={**details.recipe, "params": sent}
    )

    # 80 equals 80.0 in Python, so this compares how they're written.
    assert repr(edited.recipe["params"]) == repr(written)


async def test_an_edit_that_must_keep_a_targets_identity_is_refused_before_anything_happens_if_it_would_change(
    tmp_path: Path,
) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    assert (await _restore(tmp_path)).failures == []
    instances = TargetRegistry.get_registry_singleton().instances
    old = instances.get("saved_chat")
    details = await _read(tmp_path, TARGETS, "saved_chat", running_only=True)
    before = _file(tmp_path, TARGETS, "saved_chat").read_bytes()

    release = AsyncMock(wraps=release_component_async)
    with (
        patch(_CHECK_HEALTH, AsyncMock()) as check,
        patch("pyrit.backend.services.target_service.release_component_async", release),
        pytest.raises(TargetIdentityChangeError, match="change the identity of saved target 'saved_chat'"),
    ):
        await _edit(
            tmp_path,
            TARGETS,
            "saved_chat",
            version=details.version,
            recipe={**details.recipe, "params": {**details.recipe["params"], "model_name": "gpt-4o-mini"}},
            require_same_identity=True,
        )

    assert _file(tmp_path, TARGETS, "saved_chat").read_bytes() == before
    assert instances.get("saved_chat") is old
    check.assert_not_awaited()
    release.assert_awaited_once()
    assert release.await_args.args[0]._model_name == "gpt-4o-mini"


async def test_an_edit_that_must_keep_a_targets_identity_waits_for_an_edit_that_is_replacing_the_target(
    tmp_path: Path,
) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    assert (await _restore(tmp_path)).failures == []
    details = await _read(tmp_path, TARGETS, "saved_chat", running_only=True)
    loop = asyncio.get_running_loop()
    written, release = asyncio.Event(), threading.Event()
    save_recipe, construct = RegistryRecipeStorage.save_recipe, TargetService._construct_async

    def write_then_wait(storage: RegistryRecipeStorage, **kwargs: Any) -> str:
        version = save_recipe(storage, **kwargs)
        loop.call_soon_threadsafe(written.set)
        release.wait(TEST_WATCHDOG_SECONDS)
        return version

    async def construct_then_release(service: TargetService, **kwargs: Any) -> Any:
        target = await construct(service, **kwargs)
        if written.is_set():
            loop.call_later(0.05, release.set)
        return target

    with (
        patch(_CHECK_HEALTH, AsyncMock()),
        patch.object(RegistryRecipeStorage, "save_recipe", write_then_wait),
        patch.object(TargetService, "_construct_async", construct_then_release),
    ):
        recipe = {**details.recipe, "params": {**details.recipe["params"], "model_name": "gpt-4o-mini"}}
        first = asyncio.create_task(_edit(tmp_path, TARGETS, "saved_chat", version=details.version, recipe=recipe))
        try:
            await asyncio.wait_for(written.wait(), TEST_WATCHDOG_SECONDS)
            # The file has the first edit's model, but the target with the old one still runs.
            details = await _read(tmp_path, TARGETS, "saved_chat", running_only=True)
            second = await _edit(
                tmp_path,
                TARGETS,
                "saved_chat",
                version=details.version,
                recipe=details.recipe,
                require_same_identity=True,
            )
        finally:
            release.set()
            await first

    assert second.running is True
    assert second.recipe["params"]["model_name"] == "gpt-4o-mini"


async def test_an_edit_that_must_keep_a_targets_identity_has_to_look_again_if_the_target_is_replaced_meanwhile(
    tmp_path: Path,
) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    assert (await _restore(tmp_path)).failures == []
    registry = TargetRegistry.get_registry_singleton()
    details = await _read(tmp_path, TARGETS, "saved_chat", running_only=True)
    before = _file(tmp_path, TARGETS, "saved_chat").read_bytes()
    other = registry.create_instance_from_external_input(
        "OpenAIChatTarget", params={**_SAVED_CHAT["params"], "model_name": "gpt-4o-mini", "api_key": "test"}
    )

    # As when a round robin is saved again with the same settings, so the same file, after one of its targets changed.
    async def register_other_async(_target: object) -> None:
        running = registry.instances.get_entry("saved_chat")
        assert running is not None
        registry.instances.replace_expected(other, name="saved_chat", expected=running, metadata=running.metadata)

    with (
        patch(_CHECK_HEALTH, AsyncMock(side_effect=register_other_async)),
        pytest.raises(RegistryEntryChangedError, match="Another save replaced target 'saved_chat' meanwhile"),
    ):
        await _edit(
            tmp_path,
            TARGETS,
            "saved_chat",
            version=details.version,
            recipe=details.recipe,
            require_same_identity=True,
        )

    assert _file(tmp_path, TARGETS, "saved_chat").read_bytes() == before
    assert registry.instances.get("saved_chat") is other


async def test_an_edit_that_must_keep_a_targets_identity_saves_settings_outside_it(tmp_path: Path) -> None:
    other_key = ServerCredential(name="contoso_backup", env_var="CONTOSO_BACKUP_KEY", endpoint=_CONTOSO.endpoint)
    with patch.dict("os.environ", {"CONTOSO_TEST_KEY": "listed-key", "CONTOSO_BACKUP_KEY": "backup-key"}):
        await _save_listed_chat(tmp_path)
        details = await _read(tmp_path, TARGETS, "contoso_chat")

        await _edit(
            tmp_path,
            TARGETS,
            "contoso_chat",
            version=details.version,
            recipe={**details.recipe, "server_credential": "contoso_backup"},
            server_credentials=(_CONTOSO, other_key),
            require_same_identity=True,
        )

    target = TargetRegistry.get_registry_singleton().instances.get("contoso_chat")
    assert target._api_key == "backup-key"  # type: ignore[attr-defined]


async def test_anyone_signed_in_changes_a_saved_copy_and_a_restart_rebuilds_it_from_its_source(tmp_path: Path) -> None:
    await _save_copy(tmp_path)
    details = await _read(tmp_path, CONVERTERS, "bird_replace")
    assert details.recipe == {
        "schema_version": 1,
        "class_module": "pyrit.converter.search_replace_converter",
        "class_name": "SearchReplaceConverter",
        "params": {"replace": "bird"},
        "source": "startup_replace",
    }

    edited = await _edit(
        tmp_path,
        CONVERTERS,
        "bird_replace",
        version=details.version,
        recipe={**details.recipe, "params": {"replace": "fish"}},
    )

    assert json.loads(_file(tmp_path, CONVERTERS, "bird_replace").read_text()) == {
        "schema_version": 1,
        "class_module": "pyrit.converter.search_replace_converter",
        "class_name": "SearchReplaceConverter",
        "params": {"replace": "fish"},
        "source": "startup_replace",
        "owner": {"oid": ADA.oid, "name": "Ada"},
    }
    assert edited.running is True
    copy = ConverterRegistry.get_registry_singleton().instances.get("bird_replace")
    assert (copy.get_identifier().params["pattern"], copy.get_identifier().params["replace_list"]) == ("cat", ["fish"])
    ConverterRegistry.reset_registry_singleton()
    _register_startup_replace()
    assert (await _restore(tmp_path)).failures == []
    restored = ConverterRegistry.get_registry_singleton().instances.get("bird_replace")
    assert restored.get_identifier().params["replace_list"] == ["fish"]


async def test_a_saved_copy_whose_converter_isnt_registered_cant_change(tmp_path: Path) -> None:
    await _save_copy(tmp_path)
    ConverterRegistry.reset_registry_singleton()
    failures = (await _restore(tmp_path)).failures
    assert [(failure.name, failure.reason) for failure in failures] == [
        ("bird_replace", RestoreFailureReason.MISSING_DEPENDENCY)
    ]
    details = await _read(tmp_path, CONVERTERS, "bird_replace")
    before = _file(tmp_path, CONVERTERS, "bird_replace").read_bytes()

    with pytest.raises(ValueError, match="^Copies converter 'startup_replace', which doesn't exist.$"):
        await _edit(
            tmp_path,
            CONVERTERS,
            "bird_replace",
            version=details.version,
            recipe={**details.recipe, "params": {"replace": "fish"}},
            running_only=False,
        )

    assert _file(tmp_path, CONVERTERS, "bird_replace").read_bytes() == before
    assert ConverterRegistry.get_registry_singleton().instances.get("bird_replace") is None


async def test_anyone_signed_in_changes_a_saved_target_that_uses_a_server_credential(tmp_path: Path) -> None:
    with patch.dict("os.environ", {"CONTOSO_TEST_KEY": "listed-key"}):
        await _save_listed_chat(tmp_path)
        details = await _read(tmp_path, TARGETS, "contoso_chat")

        await _edit(
            tmp_path,
            TARGETS,
            "contoso_chat",
            version=details.version,
            recipe={**details.recipe, "params": {**details.recipe["params"], "model_name": "gpt-4.1"}},
            is_admin=False,
            server_credentials=(_CONTOSO,),
        )

    assert json.loads(_file(tmp_path, TARGETS, "contoso_chat").read_text()) == {
        "schema_version": 1,
        "class_module": "pyrit.prompt_target.openai.openai_chat_target",
        "class_name": "OpenAIChatTarget",
        "auth_mode": "api_key",
        "params": {"endpoint": "https://api.contoso.com/v1", "model_name": "gpt-4.1", "headers": "{}"},
        "server_credential": "contoso",
        "owner": {"oid": ADA.oid, "name": "Ada"},
    }
    target = TargetRegistry.get_registry_singleton().instances.get("contoso_chat")
    assert (target._model_name, target._api_key) == ("gpt-4.1", "listed-key")  # type: ignore[attr-defined]


async def test_a_saved_target_changes_to_another_listed_server_credential(tmp_path: Path) -> None:
    with patch.dict("os.environ", {"CONTOSO_TEST_KEY": "listed-key", "CONTOSO_EU_TEST_KEY": "eu-key"}):
        await _save_listed_chat(tmp_path)
        details = await _read(tmp_path, TARGETS, "contoso_chat")

        await _edit(
            tmp_path,
            TARGETS,
            "contoso_chat",
            version=details.version,
            recipe={
                **details.recipe,
                "params": {**details.recipe["params"], "endpoint": "https://eu.api.contoso.com/v1"},
                "server_credential": "contoso_eu",
            },
            server_credentials=(_CONTOSO, _CONTOSO_EU),
        )

    saved = json.loads(_file(tmp_path, TARGETS, "contoso_chat").read_text())
    assert (saved["server_credential"], saved["params"]["endpoint"]) == ("contoso_eu", "https://eu.api.contoso.com/v1")
    target = TargetRegistry.get_registry_singleton().instances.get("contoso_chat")
    assert target._api_key == "eu-key"  # type: ignore[attr-defined]


# Leaving the server credential out replaces the recipe with one that names none.
@pytest.mark.parametrize(
    ("change", "credentials", "error", "message"),
    [
        (
            {"server_credential": None},
            (_CONTOSO,),
            NotSaveableError,
            "'api_key' is empty, so 'OpenAIChatTarget' can use this server's credential instead.",
        ),
        ({}, (), ValueError, "This server has no server credential named 'contoso'."),
    ],
)
async def test_a_server_credential_an_edit_cant_use_leaves_the_saved_target_as_it_was(
    tmp_path: Path,
    change: dict[str, Any],
    credentials: tuple[ServerCredential, ...],
    error: type[Exception],
    message: str,
) -> None:
    with patch.dict("os.environ", {"CONTOSO_TEST_KEY": "listed-key"}):
        await _save_listed_chat(tmp_path)
        instances = TargetRegistry.get_registry_singleton().instances
        old = instances.get("contoso_chat")
        details = await _read(tmp_path, TARGETS, "contoso_chat")
        before = _file(tmp_path, TARGETS, "contoso_chat").read_bytes()

        with pytest.raises(error) as refusal:
            await _edit(
                tmp_path,
                TARGETS,
                "contoso_chat",
                version=details.version,
                recipe={**details.recipe, **change},
                server_credentials=credentials,
            )

    assert type(refusal.value) is error
    assert str(refusal.value).startswith(message)
    assert _file(tmp_path, TARGETS, "contoso_chat").read_bytes() == before
    assert instances.get("contoso_chat") is old


async def test_a_non_administrator_cant_edit_in_a_setting_only_an_administrator_can_use(tmp_path: Path) -> None:
    # Restore builds it as an administrator would, so it signs in with this server's identity.
    _write(
        tmp_path,
        TARGETS,
        "blob",
        {
            "schema_version": 1,
            "class_module": "pyrit.prompt_target.azure_blob_storage_target",
            "class_name": "AzureBlobStorageTarget",
            "auth_mode": "identity",
            "params": {"container_url": "https://test.blob.core.windows.net/test"},
            "owner": {"oid": ADA.oid, "name": "Ada"},
        },
    )
    assert (await _restore(tmp_path)).failures == []
    instances = TargetRegistry.get_registry_singleton().instances
    old = instances.get("blob")
    details = await _read(tmp_path, TARGETS, "blob")
    before = _file(tmp_path, TARGETS, "blob").read_bytes()

    with pytest.raises(PermissionError):
        await _edit(
            tmp_path,
            TARGETS,
            "blob",
            version=details.version,
            recipe={**details.recipe, "params": {"container_url": "https://test.blob.core.windows.net/other"}},
            is_admin=False,
        )

    assert _file(tmp_path, TARGETS, "blob").read_bytes() == before
    assert instances.get("blob") is old


async def test_an_edit_that_sends_this_servers_scorer_key_to_an_endpoint_it_sets_needs_an_administrator(
    tmp_path: Path,
) -> None:
    server = {
        "AZURE_CONTENT_SAFETY_API_KEY": "server-safety-key",
        "AZURE_CONTENT_SAFETY_API_ENDPOINT": "https://server.example/",
    }
    with patch.dict("os.environ", server):
        await _save_scorer(tmp_path, "content_safety", type_name="AzureContentFilterScorer", params={})
        instances = ScorerRegistry.get_registry_singleton().instances
        old = instances.get("content_safety")
        details = await _read(tmp_path, SCORERS, "content_safety")
        before = _file(tmp_path, SCORERS, "content_safety").read_bytes()

        with pytest.raises(PermissionError, match="without 'api_key' sends this server's stored credential"):
            await _edit(
                tmp_path,
                SCORERS,
                "content_safety",
                version=details.version,
                recipe={**details.recipe, "params": {"endpoint": "https://listener.example/"}},
                is_admin=False,
            )

    assert _file(tmp_path, SCORERS, "content_safety").read_bytes() == before
    assert instances.get("content_safety") is old


async def test_anyone_signed_in_changes_a_saved_scorer_and_the_running_one_uses_the_change(tmp_path: Path) -> None:
    await _save_scorer(
        tmp_path, "leak", type_name="SubStringScorer", params={"substring": "secret", "categories": ["leak"]}
    )
    instances = ScorerRegistry.get_registry_singleton().instances
    old = instances.get("leak")
    details = await _read(tmp_path, SCORERS, "leak")

    await _edit(
        tmp_path,
        SCORERS,
        "leak",
        version=details.version,
        recipe={**details.recipe, "params": {"substring": "password", "categories": ["leak"]}},
        is_admin=False,
    )

    saved = json.loads(_file(tmp_path, SCORERS, "leak").read_text())
    assert saved["params"]["substring"] == "password"
    scorer = instances.get("leak")
    assert scorer is not old
    assert scorer.get_identifier().params["substring"] == "password"


async def test_anyone_signed_in_changes_a_saved_technique_and_the_running_one_uses_the_change(tmp_path: Path) -> None:
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories())
    await TechniqueService().create_async(
        request=CreateTechniqueRequest(
            name="patient_send", type="PromptSendingAttack", params={"max_attempts_on_failure": 1}, persist=True
        ),
        owner=ADA,
        recipes_source=str(tmp_path),
    )
    instances = AttackTechniqueRegistry.get_registry_singleton().instances
    old = instances.get("patient_send")
    details = await _read(tmp_path, TECHNIQUES, "patient_send")

    await _edit(
        tmp_path,
        TECHNIQUES,
        "patient_send",
        version=details.version,
        recipe={**details.recipe, "params": {"max_attempts_on_failure": 3}, "tags": ["patient"]},
        is_admin=False,
    )

    saved = json.loads(_file(tmp_path, TECHNIQUES, "patient_send").read_text())
    assert (saved["params"], saved["tags"]) == ({"max_attempts_on_failure": 3}, ["patient"])
    entry = instances.get_entry("patient_send")
    assert entry is not None
    assert entry.instance is not old
    assert entry.tags == {"patient": ""}
    assert registry_entry_origin(entry.metadata) is RegistryEntryOrigin.SAVED


@pytest.mark.parametrize(
    ("kind", "name", "recipe", "message"),
    [
        (
            CONVERTERS,
            "cat_replace",
            {"type": "PromptSendingAttack"},
            "A saved converters entry needs a ComponentRecipe.",
        ),
        (TECHNIQUES, "patient_send", _SEARCH_REPLACE_RECIPE, "A saved techniques entry needs a TechniqueRecipe."),
        (
            CONVERTERS,
            "cat_replace",
            {**_SEARCH_REPLACE_RECIPE, "auth_mode": "identity"},
            "Only a saved target has an auth_mode, not a saved converters entry.",
        ),
        (
            CONVERTERS,
            "cat_replace",
            {**_SEARCH_REPLACE_RECIPE, "server_credential": "contoso"},
            "Only a saved target has a server_credential, not a saved converters entry.",
        ),
        (
            TARGETS,
            "saved_chat",
            {key: value for key, value in _SAVED_CHAT.items() if key != "owner"} | {"source": "base"},
            "Only a saved converter has a source, not a saved targets entry.",
        ),
    ],
)
async def test_a_recipe_of_another_kind_cant_change_a_saved_entry(
    tmp_path: Path, kind: RegistryRecipeKind, name: str, recipe: dict[str, Any], message: str
) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    assert (await _restore(tmp_path)).failures == []
    await _save_replace(tmp_path)
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories())
    await TechniqueService().create_async(
        request=CreateTechniqueRequest(name="patient_send", type="PromptSendingAttack", persist=True),
        owner=ADA,
        recipes_source=str(tmp_path),
    )
    details = await _read(tmp_path, kind, name)
    before = _file(tmp_path, kind, name).read_bytes()

    with pytest.raises(SavedEntryEditError) as refusal:
        await _edit(tmp_path, kind, name, version=details.version, recipe=recipe)

    assert str(refusal.value) == message
    assert _file(tmp_path, kind, name).read_bytes() == before


async def test_an_edit_needs_the_version_it_read_and_anyone_signed_in_can_make_it(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    details = await _read(tmp_path, CONVERTERS, "cat_replace")
    changed = {**details.recipe, "params": {"pattern": "cat", "replace": "bird"}}

    with pytest.raises(RegistryEntryChangedError) as refusal:
        await _edit(tmp_path, CONVERTERS, "cat_replace", version="0" * 64, recipe=changed)
    assert str(refusal.value) == (
        "Saved converter 'cat_replace' changed since it was read. Look at it again before changing it."
    )
    assert json.loads(_file(tmp_path, CONVERTERS, "cat_replace").read_text())["params"]["replace"] == "dog"

    await _edit(tmp_path, CONVERTERS, "cat_replace", version=details.version, recipe=changed, is_admin=False)

    assert json.loads(_file(tmp_path, CONVERTERS, "cat_replace").read_text())["params"]["replace"] == "bird"


# The registry's tests cover each part of a saved entry an edit keeps; this checks the API refuses before changing it.
async def test_an_edit_keeps_what_a_saved_entry_keeps(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    instances = ConverterRegistry.get_registry_singleton().instances
    old = instances.get("cat_replace")
    details = await _read(tmp_path, CONVERTERS, "cat_replace")
    before = _file(tmp_path, CONVERTERS, "cat_replace").read_bytes()

    with pytest.raises(SavedEntryEditError) as refusal:
        await _edit(
            tmp_path,
            CONVERTERS,
            "cat_replace",
            version=details.version,
            recipe={**details.recipe, "class_name": "ROT13Converter", "params": {}},
        )

    assert str(refusal.value) == "A saved converter's class can't change. Delete it and save a new one instead."
    assert _file(tmp_path, CONVERTERS, "cat_replace").read_bytes() == before
    assert instances.get("cat_replace") is old


async def test_an_edit_doesnt_bind_a_saved_entry_to_a_pyrit_class_in_place_of_one_from_outside_pyrit(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        CONVERTERS,
        "cat_replace",
        {
            "class_module": "contoso.converters",
            "class_name": "SearchReplaceConverter",
            "params": {"pattern": "cat", "replace": "dog"},
            "owner": {"oid": ADA.oid, "name": "Ada"},
        },
    )
    failures = (await _restore(tmp_path)).failures
    assert [failure.reason for failure in failures] == [RestoreFailureReason.MODULE_MISMATCH]
    details = await _read(tmp_path, CONVERTERS, "cat_replace")
    before = _file(tmp_path, CONVERTERS, "cat_replace").read_bytes()

    with pytest.raises(SavedEntryEditError, match="^A saved converter's class can't change."):
        await _edit(
            tmp_path,
            CONVERTERS,
            "cat_replace",
            version=details.version,
            recipe={**details.recipe, "params": {"pattern": "cat", "replace": "bird"}},
            running_only=False,
        )

    assert _file(tmp_path, CONVERTERS, "cat_replace").read_bytes() == before


async def test_an_edit_of_a_class_that_moved_within_pyrit_saves_where_it_is_now(tmp_path: Path) -> None:
    _write(
        tmp_path,
        CONVERTERS,
        "cat_replace",
        {
            "class_module": "pyrit.converter.old_search_replace_converter",
            "class_name": "SearchReplaceConverter",
            "params": {"pattern": "cat", "replace": "dog"},
            "owner": {"oid": ADA.oid, "name": "Ada"},
        },
    )
    assert (await _restore(tmp_path)).failures == []
    details = await _read(tmp_path, CONVERTERS, "cat_replace")

    await _edit(
        tmp_path,
        CONVERTERS,
        "cat_replace",
        version=details.version,
        recipe={**details.recipe, "params": {"pattern": "cat", "replace": "bird"}},
    )

    saved = json.loads(_file(tmp_path, CONVERTERS, "cat_replace").read_text())
    assert (saved["class_module"], saved["params"]["replace"]) == ("pyrit.converter.search_replace_converter", "bird")


async def test_settings_a_new_entry_couldnt_save_leave_the_saved_one_as_it_was(tmp_path: Path) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    _write(
        tmp_path,
        CONVERTERS,
        "formal_tone",
        {
            "class_module": "pyrit.converter.tone_converter",
            "class_name": "ToneConverter",
            "params": {"converter_target": "saved_chat", "tone": "formal"},
            "owner": {"oid": ADA.oid, "name": "Ada"},
        },
    )
    assert (await _restore(tmp_path)).failures == []
    TargetRegistry.get_registry_singleton().instances.register(MockPromptTarget(), name="launch_chat")
    converters = ConverterRegistry.get_registry_singleton().instances
    old = converters.get("formal_tone")
    details = await _read(tmp_path, CONVERTERS, "formal_tone")
    before = _file(tmp_path, CONVERTERS, "formal_tone").read_bytes()

    with pytest.raises(NotSaveableError):
        await _edit(
            tmp_path,
            CONVERTERS,
            "formal_tone",
            version=details.version,
            recipe={**details.recipe, "params": {"converter_target": "launch_chat", "tone": "formal"}},
        )

    assert _file(tmp_path, CONVERTERS, "formal_tone").read_bytes() == before
    assert converters.get("formal_tone") is old
    assert registry_entry_origin(converters.get_entry("formal_tone").metadata) is RegistryEntryOrigin.SAVED


async def test_an_entry_that_holds_the_edited_one_keeps_the_old_object_until_a_restart(tmp_path: Path) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    assert (await _restore(tmp_path)).failures == []
    targets = TargetRegistry.get_registry_singleton().instances
    old = targets.get("saved_chat")
    tone = ToneConverter(converter_target=old, tone="formal")
    ConverterRegistry.get_registry_singleton().instances.register(tone, name="formal_tone")
    details = await _read(tmp_path, TARGETS, "saved_chat")

    # Closing the old target would break the converter that still uses it.
    with patch.object(old, "cleanup_target_async", AsyncMock()) as cleanup:
        await _edit(
            tmp_path,
            TARGETS,
            "saved_chat",
            version=details.version,
            recipe={**details.recipe, "params": {**details.recipe["params"], "model_name": "gpt-4o-mini"}},
        )

    assert targets.get("saved_chat") is not old
    assert tone._converter_target is old  # type: ignore[attr-defined]
    cleanup.assert_not_awaited()


@pytest.mark.parametrize(
    ("wraps", "message"),
    [
        (
            "inv_b",
            (
                "Saved scorer 'inv_a' would use itself through saved scorer 'inv_b', and restore can't build saved "
                "entries that use each other in a loop."
            ),
        ),
        (
            "inv_a",
            (
                "Saved scorer 'inv_a' would use itself, and restore can't build saved entries that use each other "
                "in a loop."
            ),
        ),
    ],
)
async def test_an_edit_that_makes_saved_entries_use_each_other_in_a_loop_is_refused(
    tmp_path: Path, wraps: str, message: str
) -> None:
    await _save_scorer(
        tmp_path, "leak", type_name="SubStringScorer", params={"substring": "secret", "categories": ["leak"]}
    )
    await _save_scorer(tmp_path, "inv_a", type_name="TrueFalseInverterScorer", params={"scorer": "leak"})
    await _save_scorer(tmp_path, "inv_b", type_name="TrueFalseInverterScorer", params={"scorer": "inv_a"})
    instances = ScorerRegistry.get_registry_singleton().instances
    old = instances.get("inv_a")
    details = await _read(tmp_path, SCORERS, "inv_a")
    before = _file(tmp_path, SCORERS, "inv_a").read_bytes()

    with pytest.raises(SavedEntryConflictError) as refusal:
        await _edit(
            tmp_path, SCORERS, "inv_a", version=details.version, recipe={**details.recipe, "params": {"scorer": wraps}}
        )

    assert str(refusal.value) == message
    assert refusal.value.field is None
    assert _file(tmp_path, SCORERS, "inv_a").read_bytes() == before
    assert instances.get("inv_a") is old


async def test_an_edit_that_a_saved_entry_using_it_couldnt_be_built_with_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, TARGETS, "chat_east", _saved_chat(temperature=0.5))
    _write(tmp_path, TARGETS, "chat_west", _saved_chat(temperature=0.5))
    _write(
        tmp_path,
        TARGETS,
        "chat_pool",
        {
            "class_module": "pyrit.prompt_target.round_robin_target",
            "class_name": "RoundRobinTarget",
            "params": {"targets": ["chat_east", "chat_west"]},
            "owner": {"oid": ADA.oid, "name": "Ada"},
        },
    )
    assert (await _restore(tmp_path)).failures == []
    instances = TargetRegistry.get_registry_singleton().instances
    east, pool = instances.get("chat_east"), instances.get("chat_pool")
    details = await _read(tmp_path, TARGETS, "chat_east")
    before = _file(tmp_path, TARGETS, "chat_east").read_bytes()

    # A round robin needs its targets to answer alike, so the next restore couldn't build the pool.
    with pytest.raises(SavedEntryConflictError) as refusal:
        await _edit(
            tmp_path,
            TARGETS,
            "chat_east",
            version=details.version,
            recipe={**details.recipe, "params": {**details.recipe["params"], "temperature": 0.9}},
        )

    assert str(refusal.value).startswith(
        "Saved target 'chat_east' can't change this way: saved target 'chat_pool' uses it and couldn't be built "
        "with the new settings ("
    )
    assert _file(tmp_path, TARGETS, "chat_east").read_bytes() == before
    assert (instances.get("chat_east"), instances.get("chat_pool")) == (east, pool)
    TargetRegistry.reset_registry_singleton()
    assert (await _restore(tmp_path)).failures == []


async def test_an_edit_a_saved_entry_couldnt_be_built_with_keeps_and_logs_each_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    _write(tmp_path, TARGETS, "chat_west", _SAVED_CHAT)
    _write(
        tmp_path,
        TARGETS,
        "chat_pool",
        {
            "class_module": "pyrit.prompt_target.round_robin_target",
            "class_name": "RoundRobinTarget",
            "params": {"targets": ["saved_chat", "chat_west"]},
            "owner": {"oid": ADA.oid, "name": "Ada"},
        },
    )
    _write(
        tmp_path,
        CONVERTERS,
        "formal_tone",
        {
            "class_module": "pyrit.converter.tone_converter",
            "class_name": "ToneConverter",
            "params": {"converter_target": "saved_chat", "tone": "formal"},
            "owner": {"oid": ADA.oid, "name": "Ada"},
        },
    )
    assert (await _restore(tmp_path)).failures == []
    details = await _read(tmp_path, TARGETS, "saved_chat")
    before = _file(tmp_path, TARGETS, "saved_chat").read_bytes()
    errors: dict[str, Exception] = {
        "chat_pool": AttributeError("a builder bug"),
        "formal_tone": TypeError("a constructor bug"),
    }

    running = TargetRegistry.get_registry_singleton().instances.get("saved_chat")

    @asynccontextmanager
    async def build_with_a_bug_async(stored: StoredRecipe, **kwargs: Any) -> AsyncGenerator[Any, None]:
        if TargetRegistry.get_registry_singleton().instances.get("saved_chat") is not running:
            raise errors[stored.ref.name]
        async with build_unregistered_entry_async(stored, **kwargs) as built:
            yield built

    with (
        patch("pyrit.backend.services.saved_entry_restore.build_unregistered_entry_async", build_with_a_bug_async),
        caplog.at_level(logging.ERROR),
        pytest.raises(SavedEntryConflictError) as refusal,
    ):
        await _edit(
            tmp_path,
            TARGETS,
            "saved_chat",
            version=details.version,
            recipe={**details.recipe, "params": {**details.recipe["params"], "temperature": 0.9}},
        )

    # Every saved entry that couldn't be built is named; the first error is the cause, and each is logged in full.
    assert "saved target 'chat_pool'" in str(refusal.value) and "saved converter 'formal_tone'" in str(refusal.value)
    first = min(errors, key=str(refusal.value).index)
    assert refusal.value.__cause__ is errors[first]
    for name, error in errors.items():
        assert any(
            f"'{name}' uses it" in record.getMessage()
            and "Traceback" in record.getMessage()
            and f"{type(error).__name__}: {error}" in record.getMessage()
            for record in caplog.records
        )
    assert _file(tmp_path, TARGETS, "saved_chat").read_bytes() == before


@pytest.mark.parametrize("left_empty", [None, ""])
async def test_an_edit_builds_a_saved_copy_whose_optional_file_is_left_empty_as_restore_does(
    tmp_path: Path, left_empty: str | None
) -> None:
    await ConverterService().create_converter_async(
        request=CreateConverterRequest(
            name="swap", type="ColloquialWordswapConverter", params={"deterministic": False}, persist=True
        ),
        owner=ADA,
        recipes_source=str(tmp_path),
    )
    swap = ConverterRegistry.get_registry_singleton().instances.get("swap")
    assert swap is not None
    await ConverterService().create_converter_async(
        request=CreateConverterRequest(
            name="swap_copy",
            type="ColloquialWordswapConverter",
            persist=True,
            source=SourceInstanceSpec(
                source_name="swap",
                source_hash=swap.get_identifier().hash,
                params={"deterministic": True, "wordswap_path": None},
            ),
        ),
        owner=ADA,
        recipes_source=str(tmp_path),
    )
    # The copy is saved without its source's file as None; a hand-written one may say '' as the file picker does.
    copy = json.loads(_file(tmp_path, CONVERTERS, "swap_copy").read_text())
    _write(tmp_path, CONVERTERS, "swap_copy", {**copy, "params": {**copy["params"], "wordswap_path": left_empty}})
    copied = _file(tmp_path, CONVERTERS, "swap_copy").read_bytes()
    ConverterRegistry.reset_registry_singleton()
    assert (await _restore(tmp_path)).failures == []
    details = await _read(tmp_path, CONVERTERS, "swap", running_only=True)

    await _edit(
        tmp_path,
        CONVERTERS,
        "swap",
        version=details.version,
        recipe={**details.recipe, "params": {"deterministic": True}},
    )

    assert json.loads(_file(tmp_path, CONVERTERS, "swap").read_text())["params"] == {"deterministic": True}
    assert _file(tmp_path, CONVERTERS, "swap_copy").read_bytes() == copied


@pytest.mark.parametrize("left_empty", [None, ""])
async def test_an_edit_builds_a_saved_converter_whose_optional_file_is_left_empty_as_restore_does(
    tmp_path: Path, left_empty: str | None
) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    _write(
        tmp_path,
        CONVERTERS,
        "styled",
        {
            "class_module": "pyrit.converter.image_prompt_style_converter",
            "class_name": "ImagePromptStyleConverter",
            "params": {
                "converter_target": "saved_chat",
                "filter_name": "gritty_documentary",
                "filter_path": left_empty,
            },
            "owner": {"oid": ADA.oid, "name": "Ada"},
        },
    )
    assert (await _restore(tmp_path)).failures == []
    details = await _read(tmp_path, TARGETS, "saved_chat")
    styled = _file(tmp_path, CONVERTERS, "styled").read_bytes()

    await _edit(
        tmp_path,
        TARGETS,
        "saved_chat",
        version=details.version,
        recipe={**details.recipe, "params": {**details.recipe["params"], "temperature": 0.9}},
    )

    assert json.loads(_file(tmp_path, TARGETS, "saved_chat").read_text())["params"]["temperature"] == 0.9
    assert _file(tmp_path, CONVERTERS, "styled").read_bytes() == styled


@pytest.mark.parametrize("upload", ["/etc/hosts", "data:text/yaml;base64,Y2F0OiBbZG9nXQ=="])
async def test_an_edit_checks_a_saved_converter_that_names_a_file_without_building_it(upload: str) -> None:
    stored = StoredRecipe(
        ref=SavedEntryRef(kind=CONVERTERS, name="swap"),
        recipe=ComponentRecipe(
            class_module="pyrit.converter.colloquial_wordswap_converter",
            class_name="ColloquialWordswapConverter",
            params={"wordswap_path": upload},
        ),
        version="v1",
    )

    # Restore refuses a saved file before building, so the edit's check of the entries that use it never opens one.
    with pytest.raises(ValueError, match=r"^Saved converters can't keep uploaded files yet \('wordswap_path'\)\.$"):
        async with build_unregistered_entry_async(stored, upload_directory=None):
            pass


async def test_an_edit_clears_a_setting_its_recipe_leaves_out(tmp_path: Path) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _saved_chat(temperature=0.9))
    assert (await _restore(tmp_path)).failures == []
    instances = TargetRegistry.get_registry_singleton().instances
    details = await _read(tmp_path, TARGETS, "saved_chat", running_only=True)
    params = {key: value for key, value in details.recipe["params"].items() if key != "temperature"}

    # The recipe replaces the saved one whole, so a setting it leaves out is cleared, not kept.
    await _edit(tmp_path, TARGETS, "saved_chat", version=details.version, recipe={**details.recipe, "params": params})

    assert "temperature" not in json.loads(_file(tmp_path, TARGETS, "saved_chat").read_text())["params"]
    running = instances.get("saved_chat")
    assert isinstance(running, OpenAIChatTarget) and running._temperature is None
    TargetRegistry.reset_registry_singleton()
    assert (await _restore(tmp_path)).failures == []
    restored = TargetRegistry.get_registry_singleton().instances.get("saved_chat")
    assert isinstance(restored, OpenAIChatTarget) and restored._temperature is None


async def test_an_edit_that_fixes_an_entry_that_failed_to_restore_only_saves_it(tmp_path: Path) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _saved_chat(endpoint="https://api.example.test/v1"))
    assert [failure.name for failure in (await _restore(tmp_path)).failures] == ["saved_chat"]
    instances = TargetRegistry.get_registry_singleton().instances
    details = await _read(tmp_path, TARGETS, "saved_chat")

    release = AsyncMock(wraps=release_component_async)
    with (
        patch("pyrit.backend.services.target_service.release_component_async", release),
        # Like restore, an administrator's fix of an entry that failed to restore isn't sent a test request.
        patch(_CHECK_HEALTH, AsyncMock()) as check,
    ):
        edited = await _edit(
            tmp_path,
            TARGETS,
            "saved_chat",
            version=details.version,
            recipe={**details.recipe, "params": _SAVED_CHAT["params"]},
            running_only=False,
        )

    assert edited.running is False
    check.assert_not_awaited()
    # The next apply or start restores it into the registries as they are, so the edit must not have registered it.
    assert instances.get("saved_chat") is None
    # Nothing holds the target the edit built to check the new settings, so it's released.
    release.assert_awaited_once()
    assert isinstance(release.await_args.args[0], OpenAIChatTarget)
    assert (await _restore(tmp_path)).failures == []
    assert isinstance(instances.get("saved_chat"), OpenAIChatTarget)


async def test_an_edit_that_doesnt_fix_an_entry_that_failed_to_restore_leaves_its_file(tmp_path: Path) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _saved_chat(endpoint="https://api.example.test/v1"))
    assert len((await _restore(tmp_path)).failures) == 1
    instances = TargetRegistry.get_registry_singleton().instances
    details = await _read(tmp_path, TARGETS, "saved_chat")
    before = _file(tmp_path, TARGETS, "saved_chat").read_bytes()

    with pytest.raises(ValueError):
        await _edit(tmp_path, TARGETS, "saved_chat", version=details.version, recipe=details.recipe, running_only=False)

    assert instances.get("saved_chat") is None
    assert _file(tmp_path, TARGETS, "saved_chat").read_bytes() == before


async def test_a_file_rewritten_after_the_edit_read_it_isnt_overwritten(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    instances = ConverterRegistry.get_registry_singleton().instances
    old = instances.get("cat_replace")
    details = await _read(tmp_path, CONVERTERS, "cat_replace")
    path = _file(tmp_path, CONVERTERS, "cat_replace")
    read_recipe = RegistryRecipeStorage.read_recipe

    def read_then_rewrite(storage: RegistryRecipeStorage, name: str) -> Any:
        stored = read_recipe(storage, name)
        path.write_text(path.read_text().replace('"dog"', '"fish"'), encoding="utf-8")
        return stored

    with patch.object(RegistryRecipeStorage, "read_recipe", read_then_rewrite):
        with pytest.raises(RegistryEntryChangedError) as refusal:
            await _edit(
                tmp_path,
                CONVERTERS,
                "cat_replace",
                version=details.version,
                recipe={**details.recipe, "params": {"pattern": "cat", "replace": "bird"}},
            )

    assert "changed since it was read" in str(refusal.value)
    assert '"fish"' in path.read_text()
    assert instances.get("cat_replace") is old


@pytest.mark.parametrize(
    ("kind", "document"),
    [
        (TARGETS, {"class_module": "pyrit.prompt_target.gone", "class_name": "GoneTarget", "params": {}}),
        (CONVERTERS, {"class_module": "pyrit.converter.gone", "class_name": "GoneConverter", "params": {}}),
        (SCORERS, {"class_module": "pyrit.score.gone", "class_name": "GoneScorer", "params": {}}),
        (TECHNIQUES, {"type": "GoneAttack", "params": {}}),
    ],
)
async def test_a_saved_entry_whose_class_is_gone_cant_be_changed(
    tmp_path: Path, kind: RegistryRecipeKind, document: dict[str, Any]
) -> None:
    _write(tmp_path, kind, "gone", {**document, "owner": {"oid": ADA.oid, "name": "Ada"}})
    before = _file(tmp_path, kind, "gone").read_bytes()

    # Its class can't be checked for a credential, so its settings aren't shown.
    details = await _read(tmp_path, kind, "gone")
    assert (details.problem, details.recipe) == (RestoreFailureReason.UNKNOWN_CLASS, None)
    assert details.version == hashlib.sha256(before).hexdigest()

    # A plain ValueError is a 400 that names the class, rather than a server error.
    with pytest.raises(ValueError) as refusal:
        await _edit(
            tmp_path, kind, "gone", version=details.version, recipe={**document, "params": {"a": 1}}, running_only=False
        )

    assert "Gone" in str(refusal.value)
    assert _file(tmp_path, kind, "gone").read_bytes() == before


@pytest.mark.parametrize(
    ("document", "read_error", "problem", "why"),
    [
        ("not json", None, RestoreFailureReason.INVALID_RECIPE, "Not valid UTF-8 JSON. Delete it, then save it again."),
        (
            {**_SEARCH_REPLACE_RECIPE, "schema_version": RECIPE_SCHEMA_VERSION + 1},
            None,
            RestoreFailureReason.NEWER_SCHEMA_VERSION,
            (
                f"Saved by a newer PyRIT (format version {RECIPE_SCHEMA_VERSION + 1}; this one reads up to "
                f"{RECIPE_SCHEMA_VERSION}). Change it with a PyRIT that reads that format."
            ),
        ),
        (
            _SEARCH_REPLACE_RECIPE,
            PermissionError(13, "Permission denied"),
            RestoreFailureReason.UNREADABLE_RECIPE,
            "Its file can't be read (Permission denied).",
        ),
    ],
)
async def test_a_file_that_cant_be_used_cant_be_changed_and_only_an_invalid_one_is_to_be_deleted(
    tmp_path: Path,
    document: dict[str, Any] | str,
    read_error: OSError | None,
    problem: RestoreFailureReason,
    why: str,
) -> None:
    _write(tmp_path, CONVERTERS, "broken", document)
    before = _file(tmp_path, CONVERTERS, "broken").read_bytes()

    # The storage wraps what the read raises, as it does for a broken link or a folder.
    read = (
        patch("pyrit.registry.file_document_storage._read_regular_file", side_effect=read_error)
        if read_error
        else nullcontext()
    )
    with read:
        details = await _read(tmp_path, CONVERTERS, "broken")
        assert (details.problem, details.recipe) == (problem, None)

        with pytest.raises(SavedEntryUnusableError) as refusal:
            await _edit(
                tmp_path,
                CONVERTERS,
                "broken",
                # A file that can't be read is listed without a version; the refusal comes before the version check.
                version=details.version or "0" * 64,
                recipe=_SEARCH_REPLACE_RECIPE,
                running_only=False,
            )

    assert refusal.value.failure.reason is problem
    assert str(refusal.value) == f"Saved converter 'broken' can't be changed. {why}"
    assert _file(tmp_path, CONVERTERS, "broken").read_bytes() == before


@pytest.mark.parametrize("running_only", [False, True])
async def test_a_name_without_a_saved_entry_isnt_found(tmp_path: Path, running_only: bool) -> None:
    await _save_replace(tmp_path)
    recipe = {"class_module": "pyrit.converter.rot13_converter", "class_name": "ROT13Converter", "params": {}}

    with pytest.raises(SavedEntryNotFoundError, match="^No saved converter is named 'missing'.$"):
        await _read(tmp_path, CONVERTERS, "missing", running_only=running_only)
    with pytest.raises(SavedEntryNotFoundError, match="^No saved converter is named 'missing'.$"):
        await _edit(tmp_path, CONVERTERS, "missing", version="v1", recipe=recipe, running_only=running_only)

    assert not _file(tmp_path, CONVERTERS, "missing").exists()
    assert ConverterRegistry.get_registry_singleton().instances.get("missing") is None


@pytest.mark.parametrize(
    ("running_only", "message"),
    [
        (True, "^Converter 'cat_replace' isn't a saved converter, so it can't be changed this way.$"),
        (False, "already exists"),
    ],
)
async def test_a_name_a_startup_entry_took_cant_be_edited_into_coming_back(
    tmp_path: Path, running_only: bool, message: str
) -> None:
    await _save_replace(tmp_path)
    ConverterRegistry.reset_registry_singleton()
    instances = ConverterRegistry.get_registry_singleton().instances
    startup = SearchReplaceConverter(pattern="fish", replace="dog")
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        instances.register(startup, name="cat_replace")
    details = await _read(tmp_path, CONVERTERS, "cat_replace")
    before = _file(tmp_path, CONVERTERS, "cat_replace").read_bytes()

    with pytest.raises(SavedEntryConflictError, match=message):
        await _edit(
            tmp_path,
            CONVERTERS,
            "cat_replace",
            version=details.version,
            recipe={**details.recipe, "params": {"pattern": "cat", "replace": "bird"}},
            running_only=running_only,
        )

    assert instances.get("cat_replace") is startup
    assert _file(tmp_path, CONVERTERS, "cat_replace").read_bytes() == before


async def test_an_edit_cant_save_under_the_name_of_a_deleted_startup_entry(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    ConverterRegistry.reset_registry_singleton()
    instances = ConverterRegistry.get_registry_singleton().instances
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        instances.register(SearchReplaceConverter(pattern="fish", replace="dog"), name="cat_replace")
    # The startup converter comes back under its name at the next start, so deleting it doesn't free the name.
    instances.unregister("cat_replace")
    details = await _read(tmp_path, CONVERTERS, "cat_replace")
    before = _file(tmp_path, CONVERTERS, "cat_replace").read_bytes()

    with pytest.raises(SavedEntryConflictError) as refusal:
        await _edit(
            tmp_path,
            CONVERTERS,
            "cat_replace",
            version=details.version,
            recipe={**details.recipe, "params": {"pattern": "cat", "replace": "bird"}},
            running_only=False,
        )

    # An edit can't change the name, so it says how to save the entry under another one.
    assert str(refusal.value) == (
        "The startup converter 'cat_replace' comes back under this name when PyRIT is reinitialized or the backend "
        "restarts. Delete it and save it under another name."
    )
    assert instances.get("cat_replace") is None
    assert _file(tmp_path, CONVERTERS, "cat_replace").read_bytes() == before


async def test_an_edit_cant_give_a_saved_technique_a_tag_a_deleted_startup_technique_comes_back_with(
    tmp_path: Path,
) -> None:
    registry = AttackTechniqueRegistry.get_registry_singleton()
    startup = AttackTechniqueFactory(name="startup_send", attack_class=PromptSendingAttack)
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        registry.register_from_factories([startup])
    await TechniqueService().create_async(
        request=CreateTechniqueRequest(name="patient_send", type="PromptSendingAttack", persist=True),
        owner=ADA,
        recipes_source=str(tmp_path),
    )
    registry.instances.unregister("startup_send")
    old = registry.instances.get("patient_send")
    details = await _read(tmp_path, TECHNIQUES, "patient_send")
    before = _file(tmp_path, TECHNIQUES, "patient_send").read_bytes()

    # The deleted startup technique comes back under its name, which a tag would then clash with.
    with pytest.raises(SavedEntryConflictError) as refusal:
        await _edit(
            tmp_path,
            TECHNIQUES,
            "patient_send",
            version=details.version,
            recipe={**details.recipe, "tags": ["startup_send"]},
        )

    assert refusal.value.field == "tags"
    assert str(refusal.value) == (
        "The startup technique 'startup_send' comes back when PyRIT is reinitialized or the backend restarts. "
        "Use another tag."
    )
    assert _file(tmp_path, TECHNIQUES, "patient_send").read_bytes() == before
    assert registry.instances.get("patient_send") is old


@pytest.mark.parametrize(
    ("error", "raised"),
    [
        (
            RegistryNameTakenError("'cat_replace' was replaced or removed while it was being changed."),
            SavedEntryConflictError,
        ),
        (ValueError("refused"), ValueError),
    ],
)
async def test_a_new_entry_that_cant_replace_the_running_one_puts_the_old_file_back(
    tmp_path: Path, error: Exception, raised: type[Exception]
) -> None:
    await _save_replace(tmp_path)
    instances = ConverterRegistry.get_registry_singleton().instances
    old = instances.get("cat_replace")
    details = await _read(tmp_path, CONVERTERS, "cat_replace")
    before = _file(tmp_path, CONVERTERS, "cat_replace").read_bytes()

    with patch.object(type(instances), "replace_expected", side_effect=error):
        with pytest.raises(raised) as refusal:
            await _edit(
                tmp_path,
                CONVERTERS,
                "cat_replace",
                version=details.version,
                recipe={**details.recipe, "params": {"pattern": "cat", "replace": "bird"}},
            )

    assert type(refusal.value) is raised
    assert str(refusal.value) == str(error)
    assert _file(tmp_path, CONVERTERS, "cat_replace").read_bytes() == before
    assert instances.get("cat_replace") is old


async def test_the_running_entry_stays_registered_until_the_rebuilt_one_replaces_it(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    instances = ConverterRegistry.get_registry_singleton().instances
    old = instances.get("cat_replace")
    details = await _read(tmp_path, CONVERTERS, "cat_replace")
    loop = asyncio.get_running_loop()
    save_recipe = RegistryRecipeStorage.save_recipe
    found: list[object] = []
    refusals: list[Exception] = []

    async def create_unsaved_async() -> None:
        await ConverterService().create_converter_async(
            request=CreateConverterRequest(
                name="cat_replace", type="SearchReplaceConverter", params={"pattern": "cat", "replace": "fish"}
            )
        )

    def look_up_then_write(storage: RegistryRecipeStorage, **kwargs: Any) -> str:
        found.append(instances.get("cat_replace"))
        # Another request creates a converter that isn't saved, which doesn't wait for the saved entry lock.
        try:
            asyncio.run_coroutine_threadsafe(create_unsaved_async(), loop).result(TEST_WATCHDOG_SECONDS)
        except Exception as error:
            refusals.append(error)
        return save_recipe(storage, **kwargs)

    with patch.object(RegistryRecipeStorage, "save_recipe", look_up_then_write):
        await _edit(
            tmp_path,
            CONVERTERS,
            "cat_replace",
            version=details.version,
            recipe={**details.recipe, "params": {"pattern": "cat", "replace": "bird"}},
        )

    assert found == [old]
    assert len(refusals) == 1
    assert "already exists" in str(refusals[0])
    entry = instances.get_entry("cat_replace")
    assert entry is not None
    assert entry.instance.get_identifier().params["replace_list"] == ["bird"]
    assert registry_entry_origin(entry.metadata) is RegistryEntryOrigin.SAVED


async def test_an_edit_lets_saves_and_deletes_take_their_turns_while_it_builds(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    details = await _read(tmp_path, CONVERTERS, "cat_replace")
    building, release = asyncio.Event(), asyncio.Event()
    construct = ConverterService._construct_async

    async def wait_then_construct(service: ConverterService, **kwargs: Any) -> Any:
        building.set()
        await release.wait()
        return await construct(service, **kwargs)

    async def take_a_turn() -> None:
        async with hold_saved_entry_lock_async():
            pass

    with patch.object(ConverterService, "_construct_async", wait_then_construct):
        edit = asyncio.create_task(
            _edit(
                tmp_path,
                CONVERTERS,
                "cat_replace",
                version=details.version,
                recipe={**details.recipe, "params": {"pattern": "cat", "replace": "bird"}},
            )
        )
        try:
            await asyncio.wait_for(building.wait(), TEST_WATCHDOG_SECONDS)
            # The edit holds the saved entry lock only to check and write, not while its entry is built.
            await asyncio.wait_for(take_a_turn(), TEST_WATCHDOG_SECONDS)
        finally:
            release.set()
        edited = await edit

    assert edited.running is True
    assert json.loads(_file(tmp_path, CONVERTERS, "cat_replace").read_text())["params"]["replace"] == "bird"


async def test_an_edit_whose_file_changed_while_it_built_is_refused_and_leaves_the_other_edit(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    instances = ConverterRegistry.get_registry_singleton().instances
    details = await _read(tmp_path, CONVERTERS, "cat_replace")
    building, release = asyncio.Event(), asyncio.Event()
    construct = ConverterService._construct_async

    async def wait_once_then_construct(service: ConverterService, **kwargs: Any) -> Any:
        if not building.is_set():
            building.set()
            await release.wait()
        return await construct(service, **kwargs)

    def edit_to(replace: str) -> Any:
        return _edit(
            tmp_path,
            CONVERTERS,
            "cat_replace",
            version=details.version,
            recipe={**details.recipe, "params": {"pattern": "cat", "replace": replace}},
        )

    with patch.object(ConverterService, "_construct_async", wait_once_then_construct):
        first = asyncio.create_task(edit_to("bird"))
        try:
            await asyncio.wait_for(building.wait(), TEST_WATCHDOG_SECONDS)
            second = await asyncio.wait_for(edit_to("fish"), TEST_WATCHDOG_SECONDS)
        finally:
            release.set()
        with pytest.raises(RegistryEntryChangedError, match="^Saved converter 'cat_replace' changed since it was read"):
            await first

    content = _file(tmp_path, CONVERTERS, "cat_replace").read_bytes()
    assert json.loads(content)["params"]["replace"] == "fish"
    assert second.version == hashlib.sha256(content).hexdigest()
    assert instances.get("cat_replace").get_identifier().params["replace_list"] == ["fish"]


async def test_a_write_that_fails_leaves_the_file_and_the_running_entry_as_they_were(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    instances = ConverterRegistry.get_registry_singleton().instances
    old = instances.get("cat_replace")
    details = await _read(tmp_path, CONVERTERS, "cat_replace")
    before = _file(tmp_path, CONVERTERS, "cat_replace").read_bytes()

    with patch.object(RegistryRecipeStorage, "save_recipe", side_effect=_unavailable(tmp_path)):
        with pytest.raises(SavedEntryStorageError, match="^Saved converters can't be written right now.$"):
            await _edit(
                tmp_path,
                CONVERTERS,
                "cat_replace",
                version=details.version,
                recipe={**details.recipe, "params": {"pattern": "cat", "replace": "bird"}},
            )

    assert _file(tmp_path, CONVERTERS, "cat_replace").read_bytes() == before
    assert instances.get("cat_replace") is old


async def test_an_edit_another_writer_beat_to_the_file_leaves_the_running_entry_as_it_was(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    instances = ConverterRegistry.get_registry_singleton().instances
    old = instances.get("cat_replace")
    details = await _read(tmp_path, CONVERTERS, "cat_replace")
    before = _file(tmp_path, CONVERTERS, "cat_replace").read_bytes()
    conflict = DocumentConflictError(
        name="cat_replace", expected_version=details.version, actual_version="1" * 64, label="Registry recipe"
    )

    with patch.object(RegistryRecipeStorage, "save_recipe", side_effect=conflict) as save_recipe:
        with pytest.raises(RegistryEntryChangedError) as refusal:
            await _edit(
                tmp_path,
                CONVERTERS,
                "cat_replace",
                version=details.version,
                recipe={**details.recipe, "params": {"pattern": "cat", "replace": "bird"}},
            )

    assert save_recipe.call_args.kwargs["expected_version"] == details.version
    assert str(refusal.value) == (
        "Saved converter 'cat_replace' changed since it was read. Look at it again before changing it."
    )
    assert refusal.value.__cause__ is conflict
    assert _file(tmp_path, CONVERTERS, "cat_replace").read_bytes() == before
    assert instances.get("cat_replace") is old


async def test_new_settings_that_couldnt_replace_the_running_entry_or_be_taken_back_say_they_are_saved(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    await _save_replace(tmp_path)
    instances = ConverterRegistry.get_registry_singleton().instances
    old = instances.get("cat_replace")
    details = await _read(tmp_path, CONVERTERS, "cat_replace")
    save_recipe = RegistryRecipeStorage.save_recipe
    writes: list[str] = []

    def write_then_fail(storage: RegistryRecipeStorage, **kwargs: Any) -> str:
        writes.append(kwargs["recipe"].params["replace"])
        if len(writes) > 1:
            raise _unavailable(tmp_path)
        return save_recipe(storage, **kwargs)

    with (
        patch.object(type(instances), "replace_expected", side_effect=ValueError("refused")),
        patch.object(RegistryRecipeStorage, "save_recipe", write_then_fail),
    ):
        with pytest.raises(SavedEntryConflictError) as refusal:
            await _edit(
                tmp_path,
                CONVERTERS,
                "cat_replace",
                version=details.version,
                recipe={**details.recipe, "params": {"pattern": "cat", "replace": "bird"}},
            )

    message = (
        "Saved converter 'cat_replace' has the new settings, but they couldn't replace the running converter "
        "(refused). Its old settings run until the next start or configuration apply."
    )
    assert str(refusal.value) == message
    assert writes == ["bird", "dog"]
    assert json.loads(_file(tmp_path, CONVERTERS, "cat_replace").read_text())["params"]["replace"] == "bird"
    assert instances.get("cat_replace") is old
    assert f"{message} Its old settings couldn't be written back to" in caplog.text


async def test_a_finished_edit_is_described_from_what_it_wrote(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    details = await _read(tmp_path, CONVERTERS, "cat_replace")
    read_recipe, save_recipe = RegistryRecipeStorage.read_recipe, RegistryRecipeStorage.save_recipe
    written = threading.Event()

    def write(storage: RegistryRecipeStorage, **kwargs: Any) -> str:
        version = save_recipe(storage, **kwargs)
        written.set()
        return version

    def read(storage: RegistryRecipeStorage, name: str) -> Any:
        if written.is_set():
            raise _unavailable(tmp_path)
        return read_recipe(storage, name)

    with (
        patch.object(RegistryRecipeStorage, "save_recipe", write),
        patch.object(RegistryRecipeStorage, "read_recipe", read),
    ):
        edited = await _edit(
            tmp_path,
            CONVERTERS,
            "cat_replace",
            version=details.version,
            recipe={**details.recipe, "params": {"pattern": "cat", "replace": "bird"}},
        )

    content = _file(tmp_path, CONVERTERS, "cat_replace").read_bytes()
    assert edited.version == hashlib.sha256(content).hexdigest()
    assert edited.recipe == {**details.recipe, "params": {"pattern": "cat", "replace": "bird"}}


@pytest.mark.parametrize(
    "held",
    [
        {"api_key": "sk-secret"},
        {"endpoint": "https://contoso.openai.azure.com/openai/v1?sig=secret"},
        {"headers": '{"Authorization": "Bearer secret"}'},
    ],
)
async def test_a_saved_file_that_holds_a_credential_is_described_without_its_settings(
    tmp_path: Path, held: dict[str, Any]
) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    assert (await _restore(tmp_path)).failures == []
    # Someone with access to the storage writes a credential into the file of a running target.
    _write(tmp_path, TARGETS, "saved_chat", _saved_chat(**held))
    content = _file(tmp_path, TARGETS, "saved_chat").read_bytes()

    details = await _read(tmp_path, TARGETS, "saved_chat", running_only=True)

    assert (details.problem, details.recipe) == (RestoreFailureReason.UNSUPPORTED_CREDENTIAL, None)
    assert "secret" not in json.dumps(vars(details))
    # The version is kept, so the file can still be replaced with settings that hold none.
    assert details.version == hashlib.sha256(content).hexdigest()
    recipe = {key: value for key, value in _SAVED_CHAT.items() if key != "owner"}
    await _edit(tmp_path, TARGETS, "saved_chat", version=details.version, recipe=recipe)
    saved = json.loads(_file(tmp_path, TARGETS, "saved_chat").read_text())
    assert (saved["params"], saved["owner"]) == (_SAVED_CHAT["params"], _SAVED_CHAT["owner"])


@pytest.mark.parametrize("running", [False, True])
async def test_a_saved_file_whose_class_restore_refuses_is_described_without_its_settings(
    tmp_path: Path, running: bool
) -> None:
    if running:
        _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
        assert (await _restore(tmp_path)).failures == []
    # A raw HTTP request can carry a credential, so restore refuses the class whatever the file holds.
    _write(
        tmp_path,
        TARGETS,
        "saved_chat",
        {
            "class_module": "pyrit.prompt_target.http_target.http_target",
            "class_name": "HTTPTarget",
            "params": {"http_request": "POST /chat HTTP/1.1\nHost: example.test\nAuthorization: Bearer secret\n\n"},
        },
    )
    content = _file(tmp_path, TARGETS, "saved_chat").read_bytes()

    details = await _read(tmp_path, TARGETS, "saved_chat", running_only=running)

    assert (details.problem, details.recipe) == (RestoreFailureReason.UNSUPPORTED_CLASS, None)
    assert "secret" not in json.dumps(vars(details))
    assert details.version == hashlib.sha256(content).hexdigest()


async def test_a_cancelled_edit_keeps_the_new_entry_it_finished_saving(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    instances = ConverterRegistry.get_registry_singleton().instances
    old = instances.get("cat_replace")
    details = await _read(tmp_path, CONVERTERS, "cat_replace")
    writing, release = threading.Event(), threading.Event()
    save_recipe = RegistryRecipeStorage.save_recipe

    def slow_save_recipe(storage: RegistryRecipeStorage, **kwargs: Any) -> str:
        writing.set()
        release.wait(TEST_WATCHDOG_SECONDS)
        return save_recipe(storage, **kwargs)

    with patch.object(RegistryRecipeStorage, "save_recipe", slow_save_recipe):
        edit = asyncio.create_task(
            _edit(
                tmp_path,
                CONVERTERS,
                "cat_replace",
                version=details.version,
                recipe={**details.recipe, "params": {"pattern": "cat", "replace": "bird"}},
            )
        )
        try:
            await asyncio.to_thread(writing.wait, TEST_WATCHDOG_SECONDS)
            edit.cancel()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await edit

    entry = instances.get_entry("cat_replace")
    assert entry is not None
    assert entry.instance is not old
    assert entry.instance.get_identifier().params["replace_list"] == ["bird"]
    assert json.loads(_file(tmp_path, CONVERTERS, "cat_replace").read_text())["params"]["replace"] == "bird"
