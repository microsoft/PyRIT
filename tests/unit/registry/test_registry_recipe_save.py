# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import dataclasses
import json
import os
import re
import threading
from collections.abc import AsyncGenerator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from azure.core.exceptions import AzureError

from pyrit.converter import Base64Converter, ToneConverter
from pyrit.executor.attack import PromptSendingAttack
from pyrit.models import ComponentType, Parameter, RegistryReference
from pyrit.models.catalog import (
    ComponentRecipe,
    RegistryEntryOrigin,
    RegistryRecipeKind,
    SavedEntryOwner,
    StoredRecipe,
    TechniqueRecipe,
)
from pyrit.prompt_target import OpenAIChatTarget, PromptTarget, RoundRobinTarget, TextTarget
from pyrit.registry import (
    AttackRegistry,
    ConverterRegistry,
    NotSaveableError,
    SavedEntryConflictError,
    SavedEntryEditError,
    SavedEntryStorageError,
    ScorerRegistry,
    TargetRegistry,
    check_saved_technique_async,
    get_class_saveability,
    prepare_saved_copy_params_async,
    prepare_saved_params_async,
    register_saved_entry,
    save_then_register_async,
)
from pyrit.registry.instance_registry import (
    SAVED_ENTRY_METADATA_KEY,
    RegistryNameTakenError,
    registration_origin,
    registry_entry_origin,
)
from pyrit.registry.registry_recipe_save import _refuse_temporary_references
from pyrit.registry.registry_recipe_storage import RegistryRecipeStorage
from pyrit.score import SubStringScorer
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.mocks import MockPromptTarget

_AZURE_ENDPOINT = "https://contoso.openai.azure.com/openai/v1"
_TEXT_RECIPE = ComponentRecipe(class_module="pyrit.prompt_target.text_target", class_name="TextTarget")
_REGISTRIES = (TargetRegistry, ConverterRegistry, ScorerRegistry)


@pytest.fixture(autouse=True)
def isolated_registries() -> Iterator[None]:
    for registry in _REGISTRIES:
        registry.reset_registry_singleton()
    yield
    for registry in _REGISTRIES:
        registry.reset_registry_singleton()


@pytest.fixture
def startup_and_temporary_entries() -> None:
    targets = TargetRegistry.get_registry_singleton().instances
    converters = ConverterRegistry.get_registry_singleton().instances
    scorers = ScorerRegistry.get_registry_singleton().instances
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        targets.register(MockPromptTarget(), name="startup_chat")
        converters.register(Base64Converter(), name="startup_base64")
        scorers.register(SubStringScorer(substring="x", categories=["leak"]), name="startup_leak")
    targets.register(MockPromptTarget(), name="launch_chat")
    converters.register(Base64Converter(), name="launch_base64")
    scorers.register(SubStringScorer(substring="y", categories=["leak"]), name="launch_leak")


def _reference(name: str, component_type: ComponentType) -> Parameter:
    return Parameter(name=name, description=name, reference=RegistryReference(component_type=component_type))


async def _prepare_openai_async(*, params: dict[str, Any], auth_mode: str = "identity") -> dict[str, Any]:
    return await prepare_saved_params_async(
        registry=TargetRegistry.get_registry_singleton(),
        type_name="OpenAIChatTarget",
        cls=OpenAIChatTarget,
        params={"endpoint": _AZURE_ENDPOINT, "model_name": "gpt-4o", **params},
        auth_mode=auth_mode,
    )


async def _save_text_target_async(*, source: Path, register: MagicMock) -> None:
    await save_then_register_async(
        kind=RegistryRecipeKind.TARGETS,
        name="contoso_gpt4o",
        recipe=_TEXT_RECIPE,
        register=register,
        source=str(source),
    )


@pytest.mark.usefixtures("patch_central_database")
async def test_save_then_register_async_saves_a_target_built_from_prepared_params(tmp_path: Path) -> None:
    registry = TargetRegistry.get_registry_singleton()
    params = await _prepare_openai_async(params={})
    target = await registry.create_instance_async(name="OpenAIChatTarget", params={**params, "auth_mode": "identity"})
    recipe = ComponentRecipe(
        class_module=OpenAIChatTarget.__module__, class_name="OpenAIChatTarget", auth_mode="identity", params=params
    )

    await save_then_register_async(
        kind=RegistryRecipeKind.TARGETS,
        name="contoso_gpt4o",
        recipe=recipe,
        register=lambda metadata, _: registry.instances.register(target, name="contoso_gpt4o", metadata=metadata),
        source=str(tmp_path),
    )

    assert json.loads((tmp_path / "targets" / "contoso_gpt4o.json").read_text()) == {
        "schema_version": 1,
        "class_module": "pyrit.prompt_target.openai.openai_chat_target",
        "class_name": "OpenAIChatTarget",
        "auth_mode": "identity",
        "params": {"endpoint": _AZURE_ENDPOINT, "model_name": "gpt-4o", "headers": "{}"},
    }
    entry = registry.instances.get_entry("contoso_gpt4o")
    assert entry is not None
    assert entry.instance is target
    assert registry_entry_origin(entry.metadata) is RegistryEntryOrigin.SAVED


@pytest.mark.parametrize(
    ("auth_mode", "params", "message"),
    [
        ("api_key", {"api_key": "sk-typed-secret"}, "can't hold credentials"),
        ("api_key", {}, "'api_key' is empty"),
        ("identity", {"headers": '{"api-key": "sk-header-secret"}'}, "'headers' can carry a credential"),
        ("identity", {"endpoint": f"{_AZURE_ENDPOINT}?code=sk-url-secret"}, "can carry a credential in a URL"),
    ],
)
async def test_prepare_saved_params_async_refuses_a_target_that_would_hold_or_use_a_key(
    auth_mode: str, params: dict[str, Any], message: str
) -> None:
    with (
        patch.dict(os.environ, {"OPENAI_CHAT_KEY": "sk-server-key"}),
        pytest.raises(NotSaveableError, match=message) as refusal,
    ):
        await _prepare_openai_async(params=params, auth_mode=auth_mode)

    assert str(refusal.value).endswith("It can still be created without saving it.")
    assert "secret" not in str(refusal.value)
    assert "sk-server-key" not in str(refusal.value)


async def test_prepare_saved_params_async_refuses_a_setting_left_to_the_server_environment() -> None:
    with (
        patch.dict(os.environ, {"OPENAI_CHAT_MODEL": "gpt-4o"}),
        pytest.raises(NotSaveableError, match="'model_name' is empty") as refusal,
    ):
        await prepare_saved_params_async(
            registry=TargetRegistry.get_registry_singleton(),
            type_name="OpenAIChatTarget",
            cls=OpenAIChatTarget,
            params={"endpoint": _AZURE_ENDPOINT},
            auth_mode="identity",
        )

    assert str(refusal.value).endswith("It can still be created without saving it.")


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"httpx_client_kwargs": {"timeout": 5}}, "'httpx_client_kwargs' of 'OpenAIChatTarget' cannot be set"),
        ({"not_a_parameter": "x"}, "Unknown parameter 'not_a_parameter'"),
    ],
)
async def test_prepare_saved_params_async_refuses_a_parameter_restore_cant_pass(
    params: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message) as refusal:
        await _prepare_openai_async(params=params)

    assert not isinstance(refusal.value, NotSaveableError)
    assert str(refusal.value).startswith("Saved entries are rebuilt from what the API accepts.")


async def test_saving_refuses_a_class_for_the_reason_its_class_answer_gives() -> None:
    class LaunchScriptTextTarget(TextTarget):
        pass

    registry = TargetRegistry.get_registry_singleton()
    with registration_origin(RegistryEntryOrigin.TEMPORARY):
        registry.register_class(LaunchScriptTextTarget, name="launch_text")
    launch_reason = (
        "'launch_text' was added by a scan's launch script, so a saved entry of it couldn't be restored after a "
        "restart."
    )

    assert get_class_saveability(registry=registry, type_name="TextTarget") == (("api_key",), None)
    assert get_class_saveability(registry=registry, type_name="HTTPTarget") == (
        (),
        "Its raw HTTP request can carry credentials.",
    )
    assert get_class_saveability(registry=registry, type_name="launch_text") == ((), launch_reason)
    with pytest.raises(NotSaveableError) as refusal:
        await prepare_saved_params_async(
            registry=registry, type_name="launch_text", cls=LaunchScriptTextTarget, params={}
        )
    assert (refusal.value.cause, str(refusal.value)) == (
        launch_reason,
        f"{launch_reason} It can still be created without saving it.",
    )


@pytest.mark.usefixtures("patch_central_database")
async def test_prepare_saved_params_async_checks_a_class_without_cached_metadata_the_way_restore_does() -> None:
    registry = TargetRegistry.get_registry_singleton()
    registry.instances.register(MockPromptTarget(), name="temporary_member")
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        registry.instances.register(MockPromptTarget(), name="startup_member")

    with (
        patch.object(TargetRegistry, "get_registered_class_metadata", return_value=None),
        pytest.raises(NotSaveableError, match="Uses temporary target 'temporary_member'"),
    ):
        await prepare_saved_params_async(
            registry=registry,
            type_name="RoundRobinTarget",
            cls=RoundRobinTarget,
            params={"targets": ["startup_member", "temporary_member"]},
        )


@pytest.mark.parametrize(
    ("error", "raised"),
    [
        (RegistryNameTakenError("Instance 'contoso_gpt4o' already exists"), SavedEntryConflictError),
        (ValueError("Instance name 'contoso_gpt4o' is reserved"), ValueError),
        (RuntimeError("x"), RuntimeError),
    ],
)
async def test_save_then_register_async_deletes_the_recipe_when_registering_fails(
    tmp_path: Path, error: Exception, raised: type[Exception]
) -> None:
    with pytest.raises(raised) as refusal:
        await _save_text_target_async(source=tmp_path, register=MagicMock(side_effect=error))

    assert type(refusal.value) is raised
    assert not (tmp_path / "targets" / "contoso_gpt4o.json").exists()


@pytest.mark.parametrize(
    ("error", "reason", "cause"),
    [
        (PermissionError(13, "Permission denied", "/srv/recipes/targets/x.json"), "Permission denied", "/srv/recipes"),
        (OSError("disk full"), "OSError", "disk full"),
        (
            AzureError("unreachable https://contoso.blob.core.windows.net/recipes?sv=1&sig=sas-secret"),
            "AzureError",
            "unreachable",
        ),
    ],
)
async def test_save_then_register_async_reports_storage_failures_as_unavailable(
    tmp_path: Path, error: Exception, reason: str, cause: str
) -> None:
    register = MagicMock()

    with (
        patch.object(RegistryRecipeStorage, "_save_local_conditional", side_effect=error),
        patch("pyrit.registry.registry_recipe_save.logger") as log,
        pytest.raises(SavedEntryStorageError, match="Saved targets can't be written right now."),
    ):
        await _save_text_target_async(source=tmp_path, register=register)

    register.assert_not_called()
    message = log.error.call_args.args[0]
    assert f"'contoso_gpt4o' couldn't be written to {tmp_path / 'targets'} ({reason})" in message
    assert cause in message
    assert "sas-secret" not in message
    assert log.error.call_args.kwargs.get("exc_info") is None


async def test_save_then_register_async_reports_storage_trouble_when_a_failed_save_cant_be_undone(
    tmp_path: Path,
) -> None:
    with (
        patch.object(RegistryRecipeStorage, "delete_recipe", side_effect=OSError("disk gone")),
        patch("pyrit.registry.registry_recipe_save.logger") as log,
        pytest.raises(SavedEntryStorageError),
    ):
        await _save_text_target_async(source=tmp_path, register=MagicMock(side_effect=ValueError("taken")))

    assert (tmp_path / "targets" / "contoso_gpt4o.json").exists()
    message = log.error.call_args.args[0]
    assert "'contoso_gpt4o'" in message
    assert "couldn't be deleted (OSError)" in message
    assert "disk gone" in message


async def test_save_then_register_async_leaves_a_recipe_that_another_writer_replaced_when_registering_fails(
    tmp_path: Path,
) -> None:
    theirs = ComponentRecipe(class_module="pyrit.prompt_target.text_target", class_name="their_text_target")

    def register(_metadata: dict[str, Any], _replacing: None) -> None:
        (tmp_path / "targets" / "contoso_gpt4o.json").write_text(theirs.model_dump_json(), encoding="utf-8")
        raise RuntimeError("register failed")

    with pytest.raises(RuntimeError, match="register failed"):
        await _save_text_target_async(source=tmp_path, register=MagicMock(side_effect=register))

    assert json.loads((tmp_path / "targets" / "contoso_gpt4o.json").read_text())["class_name"] == "their_text_target"


@pytest.mark.parametrize("registering_fails", [False, True])
async def test_save_then_register_async_finishes_a_cancelled_save_before_passing_the_cancellation_on(
    tmp_path: Path, registering_fails: bool
) -> None:
    writing, release = threading.Event(), threading.Event()
    save_recipe = RegistryRecipeStorage.save_recipe

    def slow_save_recipe(
        storage: RegistryRecipeStorage, *, name: str, recipe: ComponentRecipe, expected_version: str | None
    ) -> str:
        writing.set()
        release.wait(TEST_WATCHDOG_SECONDS)
        return save_recipe(storage, name=name, recipe=recipe, expected_version=expected_version)

    register = MagicMock(side_effect=RuntimeError("register failed") if registering_fails else None)
    with patch.object(RegistryRecipeStorage, "save_recipe", slow_save_recipe):
        save = asyncio.create_task(_save_text_target_async(source=tmp_path, register=register))
        try:
            await asyncio.to_thread(writing.wait, TEST_WATCHDOG_SECONDS)
            for _ in range(2):
                save.cancel()
                await asyncio.sleep(0)
            assert not save.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError) as cancelled:
            await save

    register.assert_called_once()
    assert (tmp_path / "targets" / "contoso_gpt4o.json").exists() is not registering_fails
    assert isinstance(cancelled.value.__cause__, RuntimeError) is registering_fails


@pytest.mark.usefixtures("patch_central_database", "startup_and_temporary_entries")
@pytest.mark.parametrize(
    ("component_type", "value", "named"),
    [
        (ComponentType.TARGET, "launch_chat", "target 'launch_chat'"),
        (ComponentType.CONVERTER, "launch_base64", "converter 'launch_base64'"),
        (ComponentType.SCORER, ["startup_leak", "launch_leak"], "scorer 'launch_leak'"),
    ],
)
def test_refuse_temporary_references_refuses_an_entry_that_is_gone_after_a_restart(
    component_type: ComponentType, value: object, named: str
) -> None:
    with pytest.raises(NotSaveableError) as refusal:
        _refuse_temporary_references(parameters=[_reference("uses", component_type)], params={"uses": value})

    assert str(refusal.value) == (
        f"Uses temporary {named}, which won't exist after a restart. It can still be created without saving it."
    )


@pytest.mark.usefixtures("patch_central_database", "startup_and_temporary_entries")
@pytest.mark.parametrize(
    ("component_type", "value"),
    [
        (ComponentType.TARGET, "startup_chat"),
        (ComponentType.CONVERTER, ["startup_base64"]),
        (ComponentType.SCORER, "startup_leak"),
        (ComponentType.TARGET, "not_registered"),
        (ComponentType.TARGET, None),
        (ComponentType.TARGET, ""),
    ],
)
def test_refuse_temporary_references_accepts_entries_that_come_back_or_a_reference_left_unset(
    component_type: ComponentType, value: object
) -> None:
    _refuse_temporary_references(parameters=[_reference("uses", component_type)], params={"uses": value})


def test_refuse_temporary_references_refuses_a_kind_that_saved_entries_cant_use() -> None:
    with pytest.raises(NotSaveableError) as refusal:
        _refuse_temporary_references(
            parameters=[_reference("uses", ComponentType.SCENARIO)], params={"uses": "nightly"}
        )

    assert str(refusal.value) == (
        "Uses scenario 'nightly', which saved entries can't use yet. It can still be created without saving it."
    )


_TONE_RECIPE = ComponentRecipe(
    class_module="pyrit.converter.tone_converter",
    class_name="ToneConverter",
    params={"converter_target": "saved_chat", "tone": "formal"},
)


async def test_save_then_register_async_refuses_a_recipe_naming_an_entry_deleted_after_it_was_checked(
    tmp_path: Path,
) -> None:
    register = MagicMock()

    with pytest.raises(SavedEntryConflictError) as refusal:
        await save_then_register_async(
            kind=RegistryRecipeKind.CONVERTERS,
            name="formal_tone",
            recipe=_TONE_RECIPE,
            register=register,
            source=str(tmp_path),
        )

    assert str(refusal.value) == "Target 'saved_chat' was deleted while this was being saved, so it can't be saved now."
    assert refusal.value.field is None
    register.assert_not_called()
    assert not (tmp_path / "converters" / "formal_tone.json").exists()


@pytest.mark.usefixtures("patch_central_database")
async def test_save_then_register_async_refuses_a_recipe_naming_a_temporary_entry_that_took_a_deleted_ones_name(
    tmp_path: Path,
) -> None:
    TargetRegistry.get_registry_singleton().instances.register(MockPromptTarget(), name="saved_chat")

    with pytest.raises(SavedEntryConflictError):
        await save_then_register_async(
            kind=RegistryRecipeKind.CONVERTERS,
            name="formal_tone",
            recipe=_TONE_RECIPE,
            register=MagicMock(),
            source=str(tmp_path),
        )

    assert not (tmp_path / "converters" / "formal_tone.json").exists()


class _RegionAttack(PromptSendingAttack):
    """An attack that reads its region from this server's environment when it's left empty."""

    environment_backed_parameters = frozenset({"region"})

    def __init__(self, *, objective_target: PromptTarget, region: str | None = None) -> None:
        super().__init__(objective_target=objective_target)
        self.region = region


class _EndpointAttack(PromptSendingAttack):
    """An attack that sends requests to an address it's given."""

    destination_parameters = {"endpoint": True}

    def __init__(self, *, objective_target: PromptTarget, endpoint: str | None = None) -> None:
        super().__init__(objective_target=objective_target)
        self.endpoint = endpoint


@pytest.fixture
def attack_registry() -> Iterator[AttackRegistry]:
    AttackRegistry.reset_registry_singleton()
    yield AttackRegistry.get_registry_singleton()
    AttackRegistry.reset_registry_singleton()


def _add_attack_parameter(registry: AttackRegistry, monkeypatch: pytest.MonkeyPatch, parameter: Parameter) -> None:
    """Give PromptSendingAttack one more declared parameter, as restore and saving both read it."""
    registered = registry.get_registered_class_metadata

    def with_parameter(name: str) -> Any:
        metadata = registered(name)
        if name != "PromptSendingAttack" or metadata is None:
            return metadata
        return dataclasses.replace(metadata, parameters=(*metadata.parameters, parameter))

    monkeypatch.setattr(registry, "get_registered_class_metadata", with_parameter)


@pytest.mark.usefixtures("patch_central_database", "startup_and_temporary_entries")
@pytest.mark.parametrize(
    ("component_type", "name"),
    [
        (ComponentType.TARGET, "launch_chat"),
        (ComponentType.CONVERTER, "launch_base64"),
        (ComponentType.SCORER, "launch_leak"),
    ],
)
async def test_check_saved_technique_async_refuses_an_attack_parameter_naming_a_temporary_entry(
    attack_registry: AttackRegistry, monkeypatch: pytest.MonkeyPatch, component_type: ComponentType, name: str
) -> None:
    _add_attack_parameter(attack_registry, monkeypatch, _reference("uses", component_type))

    with pytest.raises(NotSaveableError) as refusal:
        await check_saved_technique_async(recipe=TechniqueRecipe(type="PromptSendingAttack", params={"uses": name}))

    assert refusal.value.cause == f"Uses temporary {component_type.value} '{name}', which won't exist after a restart."


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("component_type", [ComponentType.SCENARIO, ComponentType.SOURCE])
async def test_check_saved_technique_async_refuses_an_attack_parameter_naming_a_kind_saved_entries_cant_use(
    attack_registry: AttackRegistry, monkeypatch: pytest.MonkeyPatch, component_type: ComponentType
) -> None:
    _add_attack_parameter(attack_registry, monkeypatch, _reference("uses", component_type))

    with pytest.raises(NotSaveableError) as refusal:
        await check_saved_technique_async(recipe=TechniqueRecipe(type="PromptSendingAttack", params={"uses": "other"}))

    # A saved converter or scorer refuses the same reference, through the same check.
    assert refusal.value.cause == f"Uses {component_type.value} 'other', which saved entries can't use yet."


@pytest.mark.usefixtures("patch_central_database", "startup_and_temporary_entries")
async def test_check_saved_technique_async_accepts_entries_that_come_back_after_a_restart(
    attack_registry: AttackRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    _add_attack_parameter(attack_registry, monkeypatch, _reference("uses", ComponentType.SCORER))
    recipe = TechniqueRecipe(
        type="RedTeamingAttack",
        request_converters=["startup_base64"],
        adversarial_chat="startup_chat",
        params={"uses": "startup_leak"},
    )

    await check_saved_technique_async(recipe=recipe)
    await check_saved_technique_async(recipe=recipe.model_copy(update={"type": "PromptSendingAttack"}))


async def test_check_saved_technique_async_refuses_a_setting_left_to_this_servers_environment(
    attack_registry: AttackRegistry,
) -> None:
    attack_registry.register_class(_RegionAttack, name="region_attack")

    with pytest.raises(NotSaveableError) as refusal:
        await check_saved_technique_async(recipe=TechniqueRecipe(type="region_attack"))
    await check_saved_technique_async(recipe=TechniqueRecipe(type="region_attack", params={"region": "eastus"}))

    assert refusal.value.cause == (
        "'region' is empty, so '_RegionAttack' would read it from this server's environment. A saved entry sets it."
    )


@pytest.mark.parametrize(
    ("type_name", "params", "message"),
    [
        ("missing_attack", {}, "'missing_attack' is not a registered attack type."),
        ("endpoint_attack", {"endpoint": "contoso"}, "'endpoint' must be a full http(s) or ws(s) address"),
    ],
)
async def test_check_saved_technique_async_raises_value_error_for_a_technique_that_needs_fixing(
    attack_registry: AttackRegistry, type_name: str, params: dict[str, Any], message: str
) -> None:
    attack_registry.register_class(_EndpointAttack, name="endpoint_attack")

    with pytest.raises(ValueError, match=re.escape(message)) as error:
        await check_saved_technique_async(recipe=TechniqueRecipe(type=type_name, params=params))

    assert not isinstance(error.value, NotSaveableError)


async def test_prepare_saved_copy_params_async_refuses_a_change_restore_cant_pass() -> None:
    with pytest.raises(ValueError, match="Unknown parameter 'not_a_parameter'") as refusal:
        await prepare_saved_copy_params_async(
            registry=ConverterRegistry.get_registry_singleton(),
            type_name="ToneConverter",
            cls=ToneConverter,
            params={"not_a_parameter": "x"},
        )

    assert not isinstance(refusal.value, NotSaveableError)
    assert str(refusal.value).startswith("Saved entries are rebuilt from what the API accepts.")


async def test_prepare_saved_copy_params_async_refuses_a_credential_even_one_its_class_lets_copies_change() -> None:
    registry = MagicMock()
    registry.get_registered_class_metadata.return_value = SimpleNamespace(
        parameters=[
            Parameter(name="token", description="token", param_type=str, sensitive=True),
            Parameter(name="tone", description="tone", param_type=str),
        ]
    )

    with pytest.raises(NotSaveableError) as refusal:
        await prepare_saved_copy_params_async(
            registry=registry,
            type_name="ToneConverter",
            cls=ToneConverter,
            params={"token": "typed-key", "tone": "formal"},
        )

    assert str(refusal.value) == (
        "Saved entries can't hold credentials ('token'). It can still be created without saving it."
    )
    assert await prepare_saved_copy_params_async(
        registry=registry, type_name="ToneConverter", cls=ToneConverter, params={"tone": "formal"}
    ) == {"tone": "formal"}


@pytest.mark.parametrize(
    ("kind", "previous", "recipe", "message"),
    [
        (
            RegistryRecipeKind.TARGETS,
            _TEXT_RECIPE,
            ComponentRecipe(class_module="pyrit.prompt_target.round_robin_target", class_name="RoundRobinTarget"),
            "A saved target's class can't change.",
        ),
        (
            RegistryRecipeKind.TARGETS,
            ComponentRecipe(class_module="contoso.targets", class_name="TextTarget"),
            _TEXT_RECIPE,
            "A saved target's class can't change.",
        ),
        (
            RegistryRecipeKind.CONVERTERS,
            ComponentRecipe(
                class_module="pyrit.converter.base64_converter", class_name="Base64Converter", source="startup_base64"
            ),
            ComponentRecipe(class_module="pyrit.converter.base64_converter", class_name="Base64Converter"),
            "The converter a saved copy copies can't change.",
        ),
        (
            RegistryRecipeKind.TARGETS,
            _TEXT_RECIPE.model_copy(update={"owner": SavedEntryOwner(oid="ada", name="Ada")}),
            _TEXT_RECIPE.model_copy(update={"owner": SavedEntryOwner(oid="ben", name="Ben")}),
            "Who saved a saved target can't change.",
        ),
        (
            RegistryRecipeKind.TECHNIQUES,
            TechniqueRecipe(type="PromptSendingAttack"),
            TechniqueRecipe(type="RedTeamingAttack"),
            "A saved technique's attack type can't change.",
        ),
    ],
)
async def test_an_edit_refuses_a_recipe_that_changes_what_a_saved_entry_keeps(
    tmp_path: Path,
    kind: RegistryRecipeKind,
    previous: ComponentRecipe | TechniqueRecipe,
    recipe: ComponentRecipe | TechniqueRecipe,
    message: str,
) -> None:
    storage = RegistryRecipeStorage(kind=kind, source=str(tmp_path))
    version = storage.save_recipe(name="kept", recipe=previous, expected_version=None)
    register = MagicMock()

    with pytest.raises(SavedEntryEditError, match=f"^{re.escape(message)}"):
        await save_then_register_async(
            kind=kind,
            name="kept",
            recipe=recipe,
            register=register,
            source=str(tmp_path),
            expected_version=version,
            instance=MagicMock(),
            build_unregistered=MagicMock(),
        )

    register.assert_not_called()
    stored = storage.read_recipe("kept")
    assert isinstance(stored, StoredRecipe)
    assert stored.version == version


@pytest.mark.usefixtures("patch_central_database")
# A saved entry that already can't be built, such as one that failed to restore because another entry it names can't
# be used, has its own failure; the edit didn't cause it, so it doesn't refuse the edit.
@pytest.mark.parametrize("pool_tone_breaks", ["never", "with_the_edit", "already"])
async def test_an_edit_builds_the_saved_entries_that_use_it_with_its_new_object_first_and_refuses_what_it_breaks(
    tmp_path: Path, pool_tone_breaks: str
) -> None:
    targets = TargetRegistry.get_registry_singleton().instances
    converters = ConverterRegistry.get_registry_singleton().instances
    target_storage = RegistryRecipeStorage(kind=RegistryRecipeKind.TARGETS, source=str(tmp_path))
    version = target_storage.save_recipe(name="east", recipe=_TEXT_RECIPE, expected_version=None)
    target_storage.save_recipe(name="west", recipe=_TEXT_RECIPE, expected_version=None)
    target_storage.save_recipe(
        name="pool",
        recipe=ComponentRecipe(
            class_module="pyrit.prompt_target.round_robin_target",
            class_name="RoundRobinTarget",
            params={"targets": ["east", "west"]},
        ),
        expected_version=None,
    )
    RegistryRecipeStorage(kind=RegistryRecipeKind.CONVERTERS, source=str(tmp_path)).save_recipe(
        name="pool_tone",
        recipe=ComponentRecipe(
            class_module="pyrit.converter.tone_converter",
            class_name="ToneConverter",
            params={"converter_target": "pool", "tone": "formal"},
        ),
        expected_version=None,
    )
    old_east, old_pool = TextTarget(), MockPromptTarget()
    for name, target in (("east", old_east), ("west", TextTarget()), ("pool", old_pool)):
        targets.register(target, name=name, metadata={SAVED_ENTRY_METADATA_KEY: "targets"})
    converters.register(Base64Converter(), name="pool_tone", metadata={SAVED_ENTRY_METADATA_KEY: "converters"})
    new_east = TextTarget()
    built: dict[str, object] = {}
    seen: list[tuple[str, object, object]] = []
    released: list[str] = []

    @asynccontextmanager
    async def build_unregistered(stored: StoredRecipe) -> AsyncGenerator[object, None]:
        seen.append((stored.ref.name, targets.get("east"), targets.get("pool")))
        if stored.ref.name == "pool_tone" and (
            pool_tone_breaks == "already" or (pool_tone_breaks == "with_the_edit" and targets.get("east") is new_east)
        ):
            raise ValueError("the pool answers differently now")
        built[stored.ref.name] = (
            MockPromptTarget() if stored.ref.kind is RegistryRecipeKind.TARGETS else Base64Converter()
        )
        try:
            yield built[stored.ref.name]
        finally:
            released.append(stored.ref.name)

    refusal: SavedEntryConflictError | None = None
    try:
        await save_then_register_async(
            kind=RegistryRecipeKind.TARGETS,
            name="east",
            recipe=_TEXT_RECIPE,
            register=lambda metadata, replacing: register_saved_entry(
                instances=targets, instance=new_east, name="east", metadata=metadata, replacing=replacing
            ),
            source=str(tmp_path),
            expected_version=version,
            instance=new_east,
            build_unregistered=build_unregistered,
        )
    except SavedEntryConflictError as error:
        refusal = error

    # The pool is built against the edited target, and what uses the pool against the pool just built.
    assert seen[0] == ("pool", new_east, old_pool)
    assert seen[1][:2] == ("pool_tone", new_east)
    assert seen[1][2] is built["pool"]
    # What can't be built with the new settings is built again with the current ones.
    assert seen[2:] == ([] if pool_tone_breaks == "never" else [("pool_tone", old_east, old_pool)])
    assert released == (["pool"] if pool_tone_breaks == "already" else ["pool_tone", "pool"])
    assert targets.get("pool") is old_pool
    if pool_tone_breaks != "with_the_edit":
        assert refusal is None
        assert targets.get("east") is new_east
    else:
        assert str(refusal) == (
            "Saved target 'east' can't change this way: saved converter 'pool_tone' uses it and couldn't be built "
            "with the new settings (the pool answers differently now)."
        )
        assert targets.get("east") is old_east
        stored = target_storage.read_recipe("east")
        assert isinstance(stored, StoredRecipe)
        assert stored.version == version


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("missing", ["instance", "build_unregistered"])
async def test_an_edit_of_a_running_entry_needs_the_built_entry_and_the_builder_that_checks_what_uses_it(
    tmp_path: Path, missing: str
) -> None:
    storage = RegistryRecipeStorage(kind=RegistryRecipeKind.TARGETS, source=str(tmp_path))
    version = storage.save_recipe(name="east", recipe=_TEXT_RECIPE, expected_version=None)
    running = TextTarget()
    TargetRegistry.get_registry_singleton().instances.register(
        running, name="east", metadata={SAVED_ENTRY_METADATA_KEY: "targets"}
    )
    register = MagicMock()
    given: dict[str, Any] = {"instance": MagicMock(), "build_unregistered": MagicMock()}

    with pytest.raises(RuntimeError, match="^An edit of running saved target 'east' needs the built target and a"):
        await save_then_register_async(
            kind=RegistryRecipeKind.TARGETS,
            name="east",
            recipe=_TEXT_RECIPE,
            register=register,
            source=str(tmp_path),
            expected_version=version,
            **{**given, missing: None},
        )

    register.assert_not_called()
    stored = storage.read_recipe("east")
    assert isinstance(stored, StoredRecipe)
    assert stored.version == version
    assert TargetRegistry.get_registry_singleton().instances.get("east") is running
