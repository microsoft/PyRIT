# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
import threading
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import FastAPI

from pyrit.auth import caller_principal_scope
from pyrit.backend.authentication_policy import AuthenticationPolicy
from pyrit.backend.middleware.runtime import RuntimeAdmissionMiddleware
from pyrit.backend.models import CreateConverterRequest, CreateTargetRequest
from pyrit.backend.models.techniques import CreateTechniqueRequest
from pyrit.backend.routes import targets as target_routes
from pyrit.backend.services import ConverterService, TargetService, get_converter_service, get_target_service
from pyrit.backend.services.configuration_file_service import ConfigurationFileService
from pyrit.backend.services.runtime_lifecycle import RuntimeLifecycle
from pyrit.backend.services.saved_entries import UnlistedSavedEntryError, delete_unrestored_entry_async
from pyrit.backend.services.saved_entry_restore import build_saved_entry_async
from pyrit.backend.services.scorer_service import get_scorer_service
from pyrit.backend.services.technique_service import TechniqueService, get_technique_service
from pyrit.converter import SearchReplaceConverter, ToneConverter
from pyrit.executor.attack import PromptSendingAttack
from pyrit.models.catalog import (
    ComponentRecipe,
    RegistryEntryOrigin,
    RegistryRecipeKind,
    RegistryRestoreReport,
    RestoreFailure,
    RestoreFailureReason,
    SavedEntryOwner,
)
from pyrit.models.component_spec import SourceInstanceSpec
from pyrit.prompt_target import OpenAIChatTarget, TextTarget
from pyrit.registry import (
    AttackTechniqueRegistry,
    ConverterRegistry,
    RegistryEntryChangedError,
    RegistryEntryInUseError,
    SavedEntryConflictError,
    SavedEntryStorageError,
    ScorerRegistry,
    TargetRegistry,
    delete_registry_entry_async,
    owner_metadata,
)
from pyrit.registry.file_document_storage import DocumentConflictError, DocumentStorageUnavailableError
from pyrit.registry.instance_registry import registration_origin, registry_entry_origin
from pyrit.registry.registry_recipe_restore import RegistryRecipeRestorer
from pyrit.registry.registry_recipe_storage import RegistryRecipeStorage
from pyrit.scenario import AttackTechniqueFactory
from unit.async_utils import TEST_WATCHDOG_SECONDS

ADA = SavedEntryOwner(oid="00000000-0000-0000-0000-000000000001", name="Ada")
BEN_OID = "00000000-0000-0000-0000-000000000002"
CONVERTERS, TARGETS = RegistryRecipeKind.CONVERTERS, RegistryRecipeKind.TARGETS
_SAVED_CHAT = {
    "schema_version": 1,
    "class_module": "pyrit.prompt_target.openai.openai_chat_target",
    "class_name": "OpenAIChatTarget",
    "auth_mode": "identity",
    "params": {"endpoint": "https://contoso.openai.azure.com/openai/v1", "model_name": "gpt-4o", "headers": "{}"},
    "owner": {"oid": ADA.oid, "name": "Ada"},
}

_CHAT_PARAMS = {"endpoint": "https://contoso.openai.azure.com/openai/v1", "model_name": "gpt-4o", "api_key": "k"}

pytestmark = pytest.mark.usefixtures("patch_central_database")


@pytest.fixture(autouse=True)
def isolated_registries() -> Iterator[None]:
    registries = (TargetRegistry, ConverterRegistry, ScorerRegistry, AttackTechniqueRegistry)
    for registry in registries:
        registry.reset_registry_singleton()
    yield
    for registry in registries:
        registry.reset_registry_singleton()


def _write(root: Path, kind: RegistryRecipeKind, name: str, document: dict[str, Any] | str) -> Path:
    folder = root / kind.value
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    path.write_text(document if isinstance(document, str) else json.dumps(document), encoding="utf-8")
    return path


async def _restore_report(root: Path) -> RegistryRestoreReport:
    for factory in (get_target_service, get_converter_service, get_scorer_service, get_technique_service):
        factory.cache_clear()
    build_async = partial(build_saved_entry_async, upload_directory=None)
    return await RegistryRecipeRestorer(source=str(root)).restore_async(build_async=build_async)


async def _restore(root: Path) -> list[RestoreFailure]:
    return (await _restore_report(root)).failures


async def _save_replace(root: Path, name: str = "cat_replace") -> None:
    await ConverterService().create_converter_async(
        request=CreateConverterRequest(
            name=name, type="SearchReplaceConverter", params={"pattern": "cat", "replace": "dog"}, persist=True
        ),
        owner=ADA,
        recipes_source=str(root),
    )


def _file_version(root: Path, kind: RegistryRecipeKind, name: str) -> str | None:
    stored = RegistryRecipeStorage(kind=kind, source=str(root)).read_recipe(name)
    assert stored is not None
    return stored.version


def _hash(kind: RegistryRecipeKind, name: str) -> str:
    registries = {TARGETS: TargetRegistry, CONVERTERS: ConverterRegistry}
    return registries[kind].get_registry_singleton().instances.get(name).get_identifier().hash


async def _delete(root: Path, kind: RegistryRecipeKind, name: str, *, expected_hash: str | None = None) -> Any:
    return await delete_registry_entry_async(kind=kind, name=name, expected_hash=expected_hash, source=str(root))


def _runtime() -> RuntimeLifecycle:
    return RuntimeLifecycle(app=FastAPI(), source=ConfigurationFileService(config_file_value=None))


async def test_anyone_deletes_a_saved_converter_and_it_doesnt_come_back(tmp_path: Path) -> None:
    await _save_replace(tmp_path)

    removed = await _delete(tmp_path, CONVERTERS, "cat_replace", expected_hash=_hash(CONVERTERS, "cat_replace"))

    assert removed is not None
    assert removed.name == "cat_replace"
    assert not (tmp_path / "converters" / "cat_replace.json").exists()
    assert ConverterRegistry.get_registry_singleton().instances.get("cat_replace") is None
    ConverterRegistry.reset_registry_singleton()
    assert (await _restore_report(tmp_path)).restored == []


@pytest.mark.parametrize("origin", [RegistryEntryOrigin.CONFIGURATION, RegistryEntryOrigin.TEMPORARY])
async def test_a_startup_or_temporary_entry_is_only_unregistered(tmp_path: Path, origin: RegistryEntryOrigin) -> None:
    await _save_replace(tmp_path)
    instances = ConverterRegistry.get_registry_singleton().instances
    with registration_origin(origin):
        instances.register(SearchReplaceConverter(pattern="fish", replace="dog"), name="fish_replace")

    removed = await _delete(tmp_path, CONVERTERS, "fish_replace", expected_hash=_hash(CONVERTERS, "fish_replace"))

    assert removed is not None
    assert instances.get("fish_replace") is None
    assert instances.get("cat_replace") is not None
    assert (tmp_path / "converters" / "cat_replace.json").exists()


async def test_an_entry_that_changed_since_it_was_read_isnt_deleted(tmp_path: Path) -> None:
    await _save_replace(tmp_path)

    with pytest.raises(RegistryEntryChangedError) as refusal:
        await _delete(tmp_path, CONVERTERS, "cat_replace", expected_hash="0" * 64)

    assert str(refusal.value) == (
        "Converter 'cat_replace' changed since it was read. Look at it again before deleting it."
    )
    assert (tmp_path / "converters" / "cat_replace.json").exists()
    assert ConverterRegistry.get_registry_singleton().instances.get("cat_replace") is not None


async def test_only_an_entry_the_caller_can_see_is_deleted(tmp_path: Path) -> None:
    instances = ConverterRegistry.get_registry_singleton().instances
    instances.register(
        SearchReplaceConverter(pattern="cat", replace="dog"),
        name="bens_replace",
        metadata=owner_metadata(BEN_OID, private=True),
    )

    with caller_principal_scope(ADA.oid):
        assert await _delete(tmp_path, CONVERTERS, "bens_replace") is None
        assert await _delete(tmp_path, CONVERTERS, "never_registered") is None
    assert [entry.name for entry in instances.get_all_instances_of_every_owner()] == ["bens_replace"]
    with caller_principal_scope(BEN_OID):
        assert await _delete(tmp_path, CONVERTERS, "bens_replace") is not None
    assert instances.get_all_instances_of_every_owner() == []


async def test_a_startup_entry_that_took_a_saved_files_name_is_deleted_without_its_file(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    ConverterRegistry.reset_registry_singleton()
    instances = ConverterRegistry.get_registry_singleton().instances
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        instances.register(SearchReplaceConverter(pattern="fish", replace="dog"), name="cat_replace")
    assert [failure.reason for failure in await _restore(tmp_path)] == [RestoreFailureReason.NAME_CLASH]

    assert await _delete(tmp_path, CONVERTERS, "cat_replace") is not None

    assert instances.get("cat_replace") is None
    assert (tmp_path / "converters" / "cat_replace.json").exists()


async def test_deleting_a_saved_file_whose_name_a_startup_entry_took_keeps_that_entry(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    ConverterRegistry.reset_registry_singleton()
    instances = ConverterRegistry.get_registry_singleton().instances
    startup = SearchReplaceConverter(pattern="fish", replace="dog")
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        instances.register(startup, name="cat_replace")
    runtime = _runtime()
    runtime.restore_failures = await _restore(tmp_path)
    assert [failure.reason for failure in runtime.restore_failures] == [RestoreFailureReason.NAME_CLASH]

    await delete_unrestored_entry_async(
        kind=CONVERTERS,
        name="cat_replace",
        expected_version=runtime.restore_failures[0].version,
        recipes_source=str(tmp_path),
        runtime=runtime,
    )

    assert not (tmp_path / "converters" / "cat_replace.json").exists()
    assert instances.get("cat_replace") is startup
    assert runtime.restore_failures == []


async def test_an_entry_another_saved_entry_names_isnt_deleted(tmp_path: Path) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    tone = {
        "class_module": "pyrit.converter.tone_converter",
        "class_name": "ToneConverter",
        "params": {"converter_target": "saved_chat", "tone": "formal"},
    }
    _write(tmp_path, CONVERTERS, "formal_tone", tone)
    _write(
        tmp_path,
        RegistryRecipeKind.TECHNIQUES,
        "formal_send",
        {"type": "PromptSendingAttack", "request_converters": ["formal_tone"]},
    )
    assert await _restore(tmp_path) == []

    with pytest.raises(RegistryEntryInUseError) as target_refusal:
        await _delete(tmp_path, TARGETS, "saved_chat")
    with pytest.raises(RegistryEntryInUseError) as converter_refusal:
        await _delete(
            tmp_path,
            CONVERTERS,
            "formal_tone",
        )

    assert str(target_refusal.value) == (
        "Target 'saved_chat' is used by saved converter 'formal_tone'. Delete or change it first."
    )
    assert str(converter_refusal.value) == (
        "Converter 'formal_tone' is used by saved technique 'formal_send'. Delete or change it first."
    )
    assert TargetRegistry.get_registry_singleton().instances.get("saved_chat") is not None
    assert (tmp_path / "targets" / "saved_chat.json").exists()


async def test_an_entry_another_entry_holds_is_deleted_and_the_holder_keeps_it(tmp_path: Path) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    assert await _restore(tmp_path) == []
    targets = TargetRegistry.get_registry_singleton().instances
    target = targets.get("saved_chat")
    tone = ToneConverter(converter_target=target, tone="formal")
    ConverterRegistry.get_registry_singleton().instances.register(tone, name="formal_tone")

    assert await _delete(tmp_path, TARGETS, "saved_chat") is not None

    assert targets.get("saved_chat") is None
    assert not (tmp_path / "targets" / "saved_chat.json").exists()
    assert tone._converter_target is target  # type: ignore[attr-defined]


async def test_a_target_with_the_settings_of_one_a_startup_entry_holds_is_deleted(tmp_path: Path) -> None:
    targets = TargetRegistry.get_registry_singleton().instances
    startup = OpenAIChatTarget(**_CHAT_PARAMS)
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        targets.register(startup, name="default_chat")
        ConverterRegistry.get_registry_singleton().instances.register(
            ToneConverter(converter_target=startup, tone="formal"), name="default_tone"
        )
    mine = OpenAIChatTarget(**_CHAT_PARAMS)
    targets.register(mine, name="my_chat")
    # Same settings, so the same identifier hash, though nothing holds this one.
    assert mine.get_identifier().hash == startup.get_identifier().hash

    assert await _delete(tmp_path, TARGETS, "my_chat") is not None

    assert targets.get("my_chat") is None
    assert targets.get("default_chat") is startup


async def test_a_startup_entry_a_saved_entry_names_isnt_deleted(tmp_path: Path) -> None:
    targets = TargetRegistry.get_registry_singleton().instances
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        targets.register(OpenAIChatTarget(**_CHAT_PARAMS), name="startup_chat")
    _write(
        tmp_path,
        CONVERTERS,
        "formal_tone",
        {
            "class_module": "pyrit.converter.tone_converter",
            "class_name": "ToneConverter",
            "params": {"converter_target": "startup_chat", "tone": "formal"},
        },
    )

    with pytest.raises(RegistryEntryInUseError) as refusal:
        await _delete(tmp_path, TARGETS, "startup_chat")

    assert str(refusal.value) == (
        "Target 'startup_chat' is used by saved converter 'formal_tone'. Delete or change it first."
    )
    assert targets.get("startup_chat") is not None


async def test_a_file_rewritten_after_it_was_read_isnt_deleted(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    path = tmp_path / "converters" / "cat_replace.json"
    read_recipe = RegistryRecipeStorage.read_recipe

    def read_then_rewrite(storage: RegistryRecipeStorage, name: str) -> Any:
        stored = read_recipe(storage, name)
        path.write_text(path.read_text().replace('"dog"', '"bird"'), encoding="utf-8")
        return stored

    with patch.object(RegistryRecipeStorage, "read_recipe", read_then_rewrite):
        with pytest.raises(RegistryEntryChangedError) as refusal:
            await _delete(tmp_path, CONVERTERS, "cat_replace")

    assert "changed since it was read" in str(refusal.value)
    assert '"bird"' in path.read_text()
    assert ConverterRegistry.get_registry_singleton().instances.get("cat_replace") is not None


@pytest.mark.parametrize(
    ("origin", "deleted"), [(RegistryEntryOrigin.TEMPORARY, True), (RegistryEntryOrigin.CONFIGURATION, False)]
)
async def test_a_temporary_entry_is_deleted_without_reading_saved_entries(
    tmp_path: Path, origin: RegistryEntryOrigin, deleted: bool
) -> None:
    instances = ConverterRegistry.get_registry_singleton().instances
    with registration_origin(origin):
        instances.register(SearchReplaceConverter(pattern="fish", replace="dog"), name="fish_replace")
    unreadable = DocumentStorageUnavailableError(label="Saved converters", source=str(tmp_path), reason="Unreachable")

    # No saved recipe can name a Temporary entry, but one can name a startup entry.
    with patch.object(RegistryRecipeStorage, "list_recipes", side_effect=unreadable):
        if deleted:
            assert await _delete(tmp_path, CONVERTERS, "fish_replace") is not None
        else:
            with pytest.raises(SavedEntryStorageError):
                await _delete(tmp_path, CONVERTERS, "fish_replace")

    assert (instances.get("fish_replace") is None) is deleted


async def test_a_deleted_startup_entrys_name_cant_be_saved_until_the_registries_are_rebuilt(tmp_path: Path) -> None:
    instances = ConverterRegistry.get_registry_singleton().instances
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        instances.register(SearchReplaceConverter(pattern="fish", replace="dog"), name="cat_replace")
    await _delete(tmp_path, CONVERTERS, "cat_replace")

    # The startup converter takes the name back at the next rebuild, so a saved one would fail to restore then.
    with pytest.raises(SavedEntryConflictError) as refusal:
        await _save_replace(tmp_path)
    assert str(refusal.value) == (
        "The startup converter 'cat_replace' comes back under this name when PyRIT is reinitialized or the backend "
        "restarts. Use another name."
    )
    assert refusal.value.field == "name"
    assert not (tmp_path / "converters" / "cat_replace.json").exists()
    await ConverterService().create_converter_async(
        request=CreateConverterRequest(
            name="cat_replace", type="SearchReplaceConverter", params={"pattern": "cat", "replace": "bird"}
        )
    )
    assert instances.get("cat_replace") is not None

    ConverterRegistry.reset_registry_singleton()
    await _save_replace(tmp_path)
    assert (tmp_path / "converters" / "cat_replace.json").exists()


def _register_startup_technique() -> None:
    # Technique names and tags select case-insensitively, so the startup name is spelled differently from saved ones.
    factory = AttackTechniqueFactory(
        name="Startup_Send", attack_class=PromptSendingAttack, technique_tags=["team_alpha"]
    )
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories([factory])


async def _save_technique(root: Path, name: str, tags: list[str]) -> None:
    await TechniqueService().create_async(
        request=CreateTechniqueRequest(name=name, type="PromptSendingAttack", tags=tags, persist=True),
        owner=ADA,
        recipes_source=str(root),
    )


@pytest.mark.parametrize(
    ("name", "tags", "field", "message"),
    [
        (
            "startup_send",
            [],
            "name",
            (
                "The startup technique 'Startup_Send' comes back under this name when PyRIT is reinitialized or the "
                "backend restarts. Use another name."
            ),
        ),
        (
            "team_alpha",
            [],
            "name",
            (
                "The startup technique tag 'team_alpha' comes back when PyRIT is reinitialized or the backend "
                "restarts. "
                "Use another name."
            ),
        ),
        (
            "my_send",
            ["startup_send"],
            "tags",
            (
                "The startup technique 'Startup_Send' comes back when PyRIT is reinitialized or the backend restarts. "
                "Use another tag."
            ),
        ),
        (
            "my_send",
            ["Team_Alpha"],
            "tags",
            (
                "The startup technique tag 'team_alpha' comes back when PyRIT is reinitialized or the backend "
                "restarts. "
                "Use 'team_alpha' or another tag."
            ),
        ),
    ],
)
async def test_a_technique_cant_be_saved_with_a_name_or_tag_a_deleted_startup_technique_comes_back_with(
    tmp_path: Path, name: str, tags: list[str], field: str, message: str
) -> None:
    _register_startup_technique()
    await _delete(tmp_path, RegistryRecipeKind.TECHNIQUES, "Startup_Send")

    # Restore would refuse it as a name clash once the startup scripts register their technique again.
    with pytest.raises(SavedEntryConflictError) as refusal:
        await _save_technique(tmp_path, name, tags)

    assert (str(refusal.value), refusal.value.field) == (message, field)
    assert not (tmp_path / "techniques" / f"{name}.json").exists()
    assert AttackTechniqueRegistry.get_registry_singleton().instances.get(name) is None


async def test_a_technique_can_be_saved_with_a_deleted_startup_techniques_tag_spelled_the_same(tmp_path: Path) -> None:
    _register_startup_technique()
    await _delete(tmp_path, RegistryRecipeKind.TECHNIQUES, "Startup_Send")

    # A tag groups techniques, so a saved technique can share one.
    await _save_technique(tmp_path, "my_send", ["team_alpha"])

    AttackTechniqueRegistry.reset_registry_singleton()
    _register_startup_technique()
    assert await _restore(tmp_path) == []


async def test_a_startup_target_a_scan_replaced_keeps_its_name_from_being_saved(tmp_path: Path) -> None:
    instances = TargetRegistry.get_registry_singleton().instances
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        instances.register(TextTarget(), name="openai_chat")
    # A scan's initializers register as Temporary and replace what's there, as the target initializer does.
    with registration_origin(RegistryEntryOrigin.TEMPORARY):
        instances.register(TextTarget(), name="openai_chat", replace=True)
    await _delete(tmp_path, TARGETS, "openai_chat")

    with pytest.raises(SavedEntryConflictError) as refusal:
        await TargetService().create_target_async(
            request=CreateTargetRequest(name="openai_chat", type="TextTarget", params={}, persist=True),
            owner=ADA,
            recipes_source=str(tmp_path),
        )

    assert str(refusal.value) == (
        "The startup target 'openai_chat' comes back under this name when PyRIT is reinitialized or the backend "
        "restarts. Use another name."
    )
    assert not (tmp_path / "targets" / "openai_chat.json").exists()


@pytest.mark.parametrize("origin", [RegistryEntryOrigin.SAVED, RegistryEntryOrigin.TEMPORARY])
async def test_a_deleted_saved_or_temporary_entrys_name_can_be_saved_again(
    tmp_path: Path, origin: RegistryEntryOrigin
) -> None:
    if origin is RegistryEntryOrigin.SAVED:
        await _save_replace(tmp_path)
    else:
        ConverterRegistry.get_registry_singleton().instances.register(
            SearchReplaceConverter(pattern="fish", replace="dog"), name="cat_replace"
        )
    await _delete(tmp_path, CONVERTERS, "cat_replace")

    await _save_replace(tmp_path)

    assert (tmp_path / "converters" / "cat_replace.json").exists()


async def _delete_unrestored(root: Path, runtime: RuntimeLifecycle, name: str, *, version: str | None) -> None:
    await delete_unrestored_entry_async(
        kind=CONVERTERS, name=name, expected_version=version, recipes_source=str(root), runtime=runtime
    )


async def test_an_entry_that_failed_to_restore_is_deleted_and_no_longer_listed(tmp_path: Path) -> None:
    _write(
        tmp_path,
        CONVERTERS,
        "ghost",
        {"class_module": "nowhere", "class_name": "Nope", "owner": {"oid": ADA.oid, "name": "Ada"}},
    )
    runtime = _runtime()
    runtime.restore_failures = await _restore(tmp_path)
    assert [failure.name for failure in runtime.restore_failures] == ["ghost"]

    # Nothing registered can be using it, so work in progress doesn't stop the delete.
    with patch.object(runtime, "_has_active_work", return_value=True):
        await _delete_unrestored(tmp_path, runtime, "ghost", version=runtime.restore_failures[0].version)

    assert not (tmp_path / "converters" / "ghost.json").exists()
    assert runtime.restore_failures == []


async def test_a_file_the_runtime_doesnt_list_as_failed_isnt_deleted_as_one(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    runtime = _runtime()

    with pytest.raises(UnlistedSavedEntryError, match="No saved converter named 'cat_replace' is listed as failed"):
        await _delete_unrestored(
            tmp_path, runtime, "cat_replace", version=_file_version(tmp_path, CONVERTERS, "cat_replace")
        )

    assert (tmp_path / "converters" / "cat_replace.json").exists()
    assert ConverterRegistry.get_registry_singleton().instances.get("cat_replace") is not None


async def test_a_failed_file_that_changed_since_it_was_listed_isnt_deleted(tmp_path: Path) -> None:
    _write(tmp_path, CONVERTERS, "ghost", {"class_module": "nowhere", "class_name": "Nope"})
    runtime = _runtime()
    runtime.restore_failures = await _restore(tmp_path)

    # The version came from the runtime's list, which only an apply or a restart builds again.
    with pytest.raises(RegistryEntryChangedError, match="changed since PyRIT listed it. Reinitialize PyRIT or restart"):
        await _delete_unrestored(tmp_path, runtime, "ghost", version="0" * 64)

    assert (tmp_path / "converters" / "ghost.json").exists()
    assert [failure.name for failure in runtime.restore_failures] == ["ghost"]


async def test_a_listed_failure_whose_file_is_already_gone_is_deleted_as_asked(tmp_path: Path) -> None:
    path = _write(tmp_path, CONVERTERS, "ghost", {"class_module": "nowhere", "class_name": "Nope"})
    runtime = _runtime()
    runtime.restore_failures = await _restore(tmp_path)
    path.unlink()

    await _delete_unrestored(tmp_path, runtime, "ghost", version=runtime.restore_failures[0].version)

    assert runtime.restore_failures == []


@pytest.mark.parametrize(
    ("document", "read_error", "problem"),
    [
        ("not json", None, RestoreFailureReason.INVALID_RECIPE),
        (
            {"class_module": "m", "class_name": "C"},
            PermissionError(13, "Permission denied"),
            RestoreFailureReason.UNREADABLE_RECIPE,
        ),
    ],
)
async def test_a_failed_file_that_cant_be_used_is_deleted_with_the_version_it_was_listed_with(
    tmp_path: Path, document: dict[str, Any] | str, read_error: OSError | None, problem: RestoreFailureReason
) -> None:
    _write(tmp_path, CONVERTERS, "broken", document)
    runtime = _runtime()
    # The storage wraps what the read raises, as it does for a broken link or a folder.
    read = (
        patch("pyrit.registry.file_document_storage._read_regular_file", side_effect=read_error) if read_error else None
    )
    if read is not None:
        read.start()
    try:
        failure = RegistryRecipeStorage(kind=CONVERTERS, source=str(tmp_path)).read_recipe("broken")
        assert isinstance(failure, RestoreFailure)
        runtime.restore_failures = [failure]
        assert failure.reason is problem
        assert (failure.version is None) is (read_error is not None)

        await _delete_unrestored(tmp_path, runtime, "broken", version=failure.version)
    finally:
        if read is not None:
            read.stop()

    assert not (tmp_path / "converters" / "broken.json").exists()


@pytest.mark.parametrize(
    "error",
    [
        DocumentStorageUnavailableError(label="Converter", source="/srv/recipes", reason="No space left on device"),
        DocumentConflictError(name="cat_replace", expected_version="a", actual_version="b"),
    ],
)
async def test_an_entry_whose_file_cant_be_deleted_is_put_back(tmp_path: Path, error: Exception) -> None:
    await _save_replace(tmp_path)
    instances = ConverterRegistry.get_registry_singleton().instances
    entry = instances.get_entry("cat_replace")
    assert entry is not None

    with patch.object(RegistryRecipeStorage, "delete_recipe", side_effect=error):
        expected = RegistryEntryChangedError if isinstance(error, DocumentConflictError) else SavedEntryStorageError
        with pytest.raises(expected):
            await _delete(tmp_path, CONVERTERS, "cat_replace")

    restored = instances.get_entry("cat_replace")
    assert restored is not None
    assert restored.instance is entry.instance
    assert registry_entry_origin(restored.metadata) is RegistryEntryOrigin.SAVED
    assert (tmp_path / "converters" / "cat_replace.json").exists()


@pytest.mark.parametrize(
    "error",
    [
        DocumentStorageUnavailableError(label="Converter", source="/srv/recipes", reason="No space left on device"),
        DocumentConflictError(name="cat_replace", expected_version="a", actual_version="b"),
    ],
)
async def test_a_name_taken_while_the_file_couldnt_be_deleted_keeps_the_newcomer_and_the_error(
    tmp_path: Path, error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    await _save_replace(tmp_path)
    instances = ConverterRegistry.get_registry_singleton().instances
    newcomer = SearchReplaceConverter(pattern="cat", replace="bird")

    def take_the_name_then_fail(_storage: RegistryRecipeStorage, _name: str, **_: object) -> bool:
        # Creating a converter that isn't saved doesn't wait for the saved entry lock.
        instances.register(newcomer, name="cat_replace")
        raise error

    with patch.object(RegistryRecipeStorage, "delete_recipe", take_the_name_then_fail):
        expected = RegistryEntryChangedError if isinstance(error, DocumentConflictError) else SavedEntryStorageError
        with pytest.raises(expected):
            await _delete(tmp_path, CONVERTERS, "cat_replace")

    assert instances.get("cat_replace") is newcomer
    assert (tmp_path / "converters" / "cat_replace.json").exists()
    assert "comes back from its saved file at the next start" in caplog.text


async def test_a_saved_target_is_deleted_at_once_while_other_work_runs_and_isnt_closed(tmp_path: Path) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    assert await _restore(tmp_path) == []
    target = TargetRegistry.get_registry_singleton().instances.get("saved_chat")
    api = FastAPI()
    api.state.authentication_policy = AuthenticationPolicy(mode="local")
    api.state.registry_recipes_source = str(tmp_path)
    runtime = RuntimeLifecycle(app=api, source=ConfigurationFileService(config_file_value=None))
    runtime.state = "ready"
    api.state.runtime_lifecycle = runtime
    api.add_middleware(RuntimeAdmissionMiddleware)
    api.include_router(target_routes.router, prefix="/api")
    # Another user's request, such as a scan, is still running.
    finish = asyncio.Event()
    other = asyncio.create_task(finish.wait())
    runtime.operations.add(other)
    try:
        with patch.object(target, "cleanup_target_async", AsyncMock()) as cleanup:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as http:
                response = await http.delete("/api/targets/saved_chat")
    finally:
        finish.set()
        await other
        runtime.operations.discard(other)

    assert response.status_code == 204
    assert not (tmp_path / "targets" / "saved_chat.json").exists()
    # Work that resolved the target before it was deleted keeps using it.
    cleanup.assert_not_awaited()


async def test_a_delete_waits_for_a_save_in_progress_and_then_sees_it(tmp_path: Path) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    assert await _restore(tmp_path) == []
    writing, finish_writing = threading.Event(), threading.Event()
    save_recipe = RegistryRecipeStorage.save_recipe

    def save_recipe_slowly(
        storage: RegistryRecipeStorage, *, name: str, recipe: ComponentRecipe, expected_version: str | None
    ) -> str:
        writing.set()
        finish_writing.wait(TEST_WATCHDOG_SECONDS)
        return save_recipe(storage, name=name, recipe=recipe, expected_version=expected_version)

    request = CreateConverterRequest(
        name="formal_tone",
        type="ToneConverter",
        params={"converter_target": "saved_chat", "tone": "formal"},
        persist=True,
    )
    with patch.object(RegistryRecipeStorage, "save_recipe", save_recipe_slowly):
        save = asyncio.create_task(
            ConverterService().create_converter_async(request=request, recipes_source=str(tmp_path))
        )
        try:
            assert await asyncio.to_thread(writing.wait, TEST_WATCHDOG_SECONDS)
            delete = asyncio.create_task(_delete(tmp_path, TARGETS, "saved_chat"))
            await asyncio.sleep(0.05)
            assert not delete.done()
        finally:
            finish_writing.set()
        await save

    with pytest.raises(RegistryEntryInUseError) as refusal:
        await delete
    assert "saved converter 'formal_tone'" in str(refusal.value)
    assert (tmp_path / "targets" / "saved_chat.json").exists()


async def test_a_delete_waits_for_a_copy_being_saved_and_then_sees_it(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    copied = ConverterRegistry.get_registry_singleton().instances.get_entry("cat_replace")
    assert copied is not None
    writing, finish_writing = threading.Event(), threading.Event()
    save_recipe = RegistryRecipeStorage.save_recipe

    def save_recipe_slowly(
        storage: RegistryRecipeStorage, *, name: str, recipe: ComponentRecipe, expected_version: str | None
    ) -> str:
        writing.set()
        finish_writing.wait(TEST_WATCHDOG_SECONDS)
        return save_recipe(storage, name=name, recipe=recipe, expected_version=expected_version)

    request = CreateConverterRequest(
        name="bird_replace",
        type="SearchReplaceConverter",
        persist=True,
        source=SourceInstanceSpec(
            source_name="cat_replace", source_hash=copied.instance.get_identifier().hash, params={"replace": "bird"}
        ),
    )
    with patch.object(RegistryRecipeStorage, "save_recipe", save_recipe_slowly):
        save = asyncio.create_task(
            ConverterService().create_converter_async(request=request, owner=ADA, recipes_source=str(tmp_path))
        )
        try:
            assert await asyncio.to_thread(writing.wait, TEST_WATCHDOG_SECONDS)
            delete = asyncio.create_task(_delete(tmp_path, CONVERTERS, "cat_replace"))
            await asyncio.sleep(0.05)
            assert not delete.done()
        finally:
            finish_writing.set()
        await save

    with pytest.raises(RegistryEntryInUseError) as refusal:
        await delete
    assert "saved converter 'bird_replace'" in str(refusal.value)
    assert (tmp_path / "converters" / "cat_replace.json").exists()
