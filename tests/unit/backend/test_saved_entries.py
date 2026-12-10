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

import pytest
from fastapi import FastAPI

from pyrit.auth import caller_principal_scope
from pyrit.backend.models import CreateConverterRequest
from pyrit.backend.models.techniques import CreateTechniqueRequest
from pyrit.backend.services import ConverterService, get_converter_service, get_target_service
from pyrit.backend.services.configuration_file_service import ConfigurationFileService
from pyrit.backend.services.runtime_lifecycle import RuntimeLifecycle
from pyrit.backend.services.saved_entries import delete_entry_async, delete_unrestored_entry_async
from pyrit.backend.services.saved_entry_restore import build_saved_entry_async
from pyrit.backend.services.scorer_service import get_scorer_service
from pyrit.backend.services.technique_service import TechniqueService, get_technique_service
from pyrit.converter import SearchReplaceConverter, ToneConverter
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
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.registry import (
    AttackTechniqueRegistry,
    ConverterRegistry,
    RegistryEntryChangedError,
    RegistryEntryInUseError,
    SavedEntryStorageError,
    ScorerRegistry,
    TargetRegistry,
    owner_metadata,
)
from pyrit.registry.file_document_storage import DocumentConflictError, DocumentStorageUnavailableError
from pyrit.registry.instance_registry import registration_origin, registry_entry_origin
from pyrit.registry.registry_recipe_restore import RegistryRecipeRestorer
from pyrit.registry.registry_recipe_storage import RegistryRecipeStorage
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


async def _delete(
    root: Path,
    kind: RegistryRecipeKind,
    name: str,
    *,
    expected_hash: str | None = None,
    runtime: RuntimeLifecycle | None = None,
) -> Any:
    return await delete_entry_async(
        kind=kind, name=name, expected_hash=expected_hash, recipes_source=str(root), runtime=runtime
    )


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

    assert await delete_unrestored_entry_async(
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


async def test_an_entry_a_temporary_entry_holds_isnt_deleted(tmp_path: Path) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    assert await _restore(tmp_path) == []
    targets = TargetRegistry.get_registry_singleton().instances
    converters = ConverterRegistry.get_registry_singleton().instances
    converters.register(ToneConverter(converter_target=targets.get("saved_chat"), tone="formal"), name="formal_tone")

    with pytest.raises(RegistryEntryInUseError) as refusal:
        await _delete(tmp_path, TARGETS, "saved_chat")

    assert str(refusal.value) == (
        "Target 'saved_chat' is used by temporary converter 'formal_tone'. Delete or change it first. "
        "A temporary entry is gone after the backend restarts or is reinitialized."
    )
    assert targets.get("saved_chat") is not None


async def test_an_entry_another_users_private_entry_holds_isnt_deleted_and_isnt_named(tmp_path: Path) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    assert await _restore(tmp_path) == []
    targets = TargetRegistry.get_registry_singleton().instances
    ConverterRegistry.get_registry_singleton().instances.register(
        ToneConverter(converter_target=targets.get("saved_chat"), tone="formal"),
        name="bens_tone",
        metadata=owner_metadata(BEN_OID, private=True),
    )

    with caller_principal_scope(ADA.oid), pytest.raises(RegistryEntryInUseError) as refusal:
        await _delete(tmp_path, TARGETS, "saved_chat")

    assert "another user's private converter" in str(refusal.value)
    assert "bens_tone" not in str(refusal.value)
    assert targets.get("saved_chat") is not None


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


async def test_a_temporary_target_a_temporary_converter_holds_isnt_deleted(tmp_path: Path) -> None:
    targets = TargetRegistry.get_registry_singleton().instances
    target = OpenAIChatTarget(**_CHAT_PARAMS)
    targets.register(target, name="chat")
    ConverterRegistry.get_registry_singleton().instances.register(
        ToneConverter(converter_target=target, tone="formal"), name="formal_tone"
    )

    with pytest.raises(RegistryEntryInUseError) as refusal:
        await _delete(tmp_path, TARGETS, "chat")

    assert str(refusal.value).startswith("Target 'chat' is used by temporary converter 'formal_tone'.")
    assert targets.get("chat") is target


async def test_a_converter_a_temporary_technique_holds_isnt_deleted(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    await TechniqueService().create_async(
        request=CreateTechniqueRequest(
            name="replace_send", type="PromptSendingAttack", request_converters=["cat_replace"]
        )
    )

    with pytest.raises(RegistryEntryInUseError) as refusal:
        await _delete(tmp_path, CONVERTERS, "cat_replace")

    assert "temporary technique 'replace_send'" in str(refusal.value)


async def test_a_target_a_temporary_technique_holds_through_its_converter_isnt_deleted(tmp_path: Path) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    assert await _restore(tmp_path) == []
    converters = ConverterRegistry.get_registry_singleton().instances
    tone = ToneConverter(
        converter_target=TargetRegistry.get_registry_singleton().instances.get("saved_chat"), tone="formal"
    )
    converters.register(tone, name="formal_tone")
    await TechniqueService().create_async(
        request=CreateTechniqueRequest(
            name="formal_send", type="PromptSendingAttack", request_converters=["formal_tone"]
        )
    )
    # The converter is no longer registered, but the technique still holds it, and through it the target.
    converters.unregister("formal_tone")

    with pytest.raises(RegistryEntryInUseError) as refusal:
        await _delete(tmp_path, TARGETS, "saved_chat")

    assert "temporary technique 'formal_send'" in str(refusal.value)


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


async def test_a_running_entry_isnt_deleted_while_work_could_be_using_it(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    runtime = _runtime()

    with (
        patch.object(runtime, "_has_active_work", return_value=True),
        patch("pyrit.backend.services.saved_entries._IDLE_WAIT_SECONDS", 0.1),
    ):
        with pytest.raises(RegistryEntryInUseError) as refusal:
            await _delete(
                tmp_path,
                CONVERTERS,
                "cat_replace",
                runtime=runtime,
            )

    assert str(refusal.value) == (
        "Saved converter 'cat_replace' could be in use by a request, run, or send in progress. "
        "Try again when it finishes."
    )
    assert ConverterRegistry.get_registry_singleton().instances.get("cat_replace") is not None
    assert (tmp_path / "converters" / "cat_replace.json").exists()


async def test_a_delete_waits_for_requests_in_flight_to_finish(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    runtime = _runtime()

    with patch.object(runtime, "_has_active_work", side_effect=[True, True, False]) as active:
        await _delete(tmp_path, CONVERTERS, "cat_replace", runtime=runtime)

    assert active.call_count == 3
    assert not (tmp_path / "converters" / "cat_replace.json").exists()


async def test_a_temporary_entry_is_deleted_while_work_is_in_progress(tmp_path: Path) -> None:
    instances = ConverterRegistry.get_registry_singleton().instances
    instances.register(SearchReplaceConverter(pattern="cat", replace="dog"), name="cat_replace")
    runtime = _runtime()

    with patch.object(runtime, "_has_active_work", return_value=True):
        assert await _delete(tmp_path, CONVERTERS, "cat_replace", runtime=runtime) is not None

    assert instances.get("cat_replace") is None


async def test_an_entry_a_request_comes_to_hold_while_the_delete_waits_isnt_deleted(tmp_path: Path) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    assert await _restore(tmp_path) == []
    targets = TargetRegistry.get_registry_singleton().instances
    runtime = _runtime()
    busy = iter([True, False])

    def finish_a_request_that_registers_a_holder(**_: object) -> bool:
        still_busy = next(busy)
        if not still_busy:
            ConverterRegistry.get_registry_singleton().instances.register(
                ToneConverter(converter_target=targets.get("saved_chat"), tone="formal"), name="formal_tone"
            )
        return still_busy

    with patch.object(runtime, "_has_active_work", side_effect=finish_a_request_that_registers_a_holder):
        with pytest.raises(RegistryEntryInUseError) as refusal:
            await _delete(tmp_path, TARGETS, "saved_chat", runtime=runtime)

    assert "temporary converter 'formal_tone'" in str(refusal.value)
    assert targets.get("saved_chat") is not None
    assert (tmp_path / "targets" / "saved_chat.json").exists()


async def _delete_unrestored(root: Path, runtime: RuntimeLifecycle, name: str, *, version: str | None) -> bool:
    return await delete_unrestored_entry_async(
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
        assert await _delete_unrestored(tmp_path, runtime, "ghost", version=runtime.restore_failures[0].version)

    assert not (tmp_path / "converters" / "ghost.json").exists()
    assert runtime.restore_failures == []


async def test_a_file_the_runtime_doesnt_list_as_failed_isnt_deleted_as_one(tmp_path: Path) -> None:
    await _save_replace(tmp_path)
    runtime = _runtime()

    assert not await _delete_unrestored(
        tmp_path, runtime, "cat_replace", version=_file_version(tmp_path, CONVERTERS, "cat_replace")
    )

    assert (tmp_path / "converters" / "cat_replace.json").exists()
    assert ConverterRegistry.get_registry_singleton().instances.get("cat_replace") is not None


async def test_a_failed_file_that_changed_since_it_was_listed_isnt_deleted(tmp_path: Path) -> None:
    _write(tmp_path, CONVERTERS, "ghost", {"class_module": "nowhere", "class_name": "Nope"})
    runtime = _runtime()
    runtime.restore_failures = await _restore(tmp_path)

    with pytest.raises(RegistryEntryChangedError):
        await _delete_unrestored(tmp_path, runtime, "ghost", version="0" * 64)

    assert (tmp_path / "converters" / "ghost.json").exists()
    assert [failure.name for failure in runtime.restore_failures] == ["ghost"]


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

        assert await _delete_unrestored(tmp_path, runtime, "broken", version=failure.version)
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


@pytest.mark.parametrize("also_registered", [False, True])
async def test_a_deleted_entry_is_released_unless_it_is_still_registered(tmp_path: Path, also_registered: bool) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    assert await _restore(tmp_path) == []
    targets = TargetRegistry.get_registry_singleton().instances
    target = targets.get("saved_chat")
    if also_registered:
        targets.register(target, name="same_chat")

    with patch("pyrit.backend.services.saved_entries.release_component_async", AsyncMock()) as release:
        await _delete(tmp_path, TARGETS, "saved_chat")

    assert targets.get("saved_chat") is None
    if also_registered:
        release.assert_not_awaited()
    else:
        release.assert_awaited_once_with(target)


async def test_a_deleted_temporary_target_is_only_unregistered_so_work_holding_it_keeps_it(tmp_path: Path) -> None:
    targets = TargetRegistry.get_registry_singleton().instances
    targets.register(OpenAIChatTarget(**_CHAT_PARAMS), name="chat")

    with patch("pyrit.backend.services.saved_entries.release_component_async", AsyncMock()) as release:
        assert await _delete(tmp_path, TARGETS, "chat") is not None

    assert targets.get("chat") is None
    release.assert_not_awaited()


async def test_a_delete_waits_for_a_save_in_progress_and_then_sees_it(tmp_path: Path) -> None:
    _write(tmp_path, TARGETS, "saved_chat", _SAVED_CHAT)
    assert await _restore(tmp_path) == []
    writing, finish_writing = threading.Event(), threading.Event()
    create_recipe = RegistryRecipeStorage.create_recipe

    def create_recipe_slowly(storage: RegistryRecipeStorage, *, name: str, recipe: ComponentRecipe) -> str:
        writing.set()
        finish_writing.wait(TEST_WATCHDOG_SECONDS)
        return create_recipe(storage, name=name, recipe=recipe)

    request = CreateConverterRequest(
        name="formal_tone",
        type="ToneConverter",
        params={"converter_target": "saved_chat", "tone": "formal"},
        persist=True,
    )
    with patch.object(RegistryRecipeStorage, "create_recipe", create_recipe_slowly):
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
    create_recipe = RegistryRecipeStorage.create_recipe

    def create_recipe_slowly(storage: RegistryRecipeStorage, *, name: str, recipe: ComponentRecipe) -> str:
        writing.set()
        finish_writing.wait(TEST_WATCHDOG_SECONDS)
        return create_recipe(storage, name=name, recipe=recipe)

    request = CreateConverterRequest(
        name="bird_replace",
        type="SearchReplaceConverter",
        persist=True,
        source=SourceInstanceSpec(
            source_name="cat_replace", source_hash=copied.instance.get_identifier().hash, params={"replace": "bird"}
        ),
    )
    with patch.object(RegistryRecipeStorage, "create_recipe", create_recipe_slowly):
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
