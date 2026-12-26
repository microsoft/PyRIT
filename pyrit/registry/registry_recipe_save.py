# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Save registry entries, so ``RegistryRecipeRestorer`` rebuilds them at every start.

Saving takes three steps: ``prepare_saved_params_async`` turns off the values the entry would take from this
server and refuses what a saved entry can't hold, the caller builds the entry from the parameters it returns, and
``save_then_register_async`` writes the entry's recipe and registers the entry as saved. Targets, converters, and
scorers are saved the same way. A technique is checked with ``check_saved_technique_async`` instead of the first step,
since it builds its attack when it runs. Changing a saved entry is the same save with the version of the recipe it
read (``expected_version``), which ``read_saved_recipe_async`` reads and ``check_saved_entry_changeable_async`` checks
before the changed entry is built. Saving, changing, and deleting take turns through ``hold_saved_entry_lock_async``.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import traceback
import weakref
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from pyrit.common.apply_defaults import resolve_constructor_defaults
from pyrit.common.azure_storage import redact_urls
from pyrit.models import ComponentType
from pyrit.models.catalog import (
    ComponentRecipe,
    RegistryEntryOrigin,
    RegistryRecipeKind,
    RestoreFailure,
    RestoreFailureReason,
    SavedEntryRef,
    StoredRecipe,
    TechniqueRecipe,
)
from pyrit.registry.file_document_storage import DocumentConflictError, DocumentStorageUnavailableError
from pyrit.registry.instance_registry import (
    SAVED_ENTRY_METADATA_KEY,
    RegistryEntry,
    RegistryNameTakenError,
    registry_entry_origin,
    registry_lookup_overrides,
)
from pyrit.registry.registry_recipe_restore import RecipeRejectedError, RegistryRecipeRestorer
from pyrit.registry.registry_recipe_rules import (
    SavedEntryRefusedError,
    check_saveable_class,
    check_saved_copy_params,
    check_saved_entry_params,
    get_server_fallback_parameters,
    is_same_saved_class_module,
)
from pyrit.registry.registry_recipe_storage import RegistryRecipeStorage, safe_failure_text
from pyrit.registry.resolution import reject_non_external_params

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping, Sequence

    from pyrit.models import Parameter
    from pyrit.registry.instance_registry import InstanceRegistry, SupportsIdentifier
    from pyrit.registry.registry import InstanceHoldingRegistry, Registry

logger = logging.getLogger(__name__)

# One lock per event loop, since an asyncio.Lock belongs to the loop that first uses it.
_SAVED_ENTRY_LOCKS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = weakref.WeakKeyDictionary()
# The lock held, and the task holding it, so a save or delete inside that task's turn doesn't wait for it again. A
# task started meanwhile copies this value but isn't the holder, so it waits its turn.
_held_saved_entry_lock: ContextVar[tuple[asyncio.Lock, asyncio.Task[Any] | None] | None] = ContextVar(
    "_held_saved_entry_lock", default=None
)


@asynccontextmanager
async def hold_saved_entry_lock_async() -> AsyncGenerator[None, None]:
    """
    Hold the lock that saving, changing, and deleting saved entries take, so they take turns.

    ``save_then_register_async`` and ``delete_registry_entry_async`` take it themselves, so a delete can't miss a save
    that names the entry it deletes. Hold it around several of them to make them one turn; inside, they don't wait for
    it again.

    Yields:
        None: While the lock is held.
    """
    if _holds_saved_entry_lock():
        yield
        return
    lock = _saved_entry_lock()
    async with lock:
        token = _held_saved_entry_lock.set((lock, asyncio.current_task()))
        try:
            yield
        finally:
            _held_saved_entry_lock.reset(token)


def _saved_entry_lock() -> asyncio.Lock:
    """
    Return this event loop's saved entry lock.

    Returns:
        asyncio.Lock: The lock.
    """
    loop = asyncio.get_running_loop()
    lock = _SAVED_ENTRY_LOCKS.get(loop)
    if lock is None:
        lock = _SAVED_ENTRY_LOCKS[loop] = asyncio.Lock()
    return lock


def _holds_saved_entry_lock() -> bool:
    """
    Return whether the running task holds the saved entry lock.

    Returns:
        bool: Whether it does. A task started inside the lock doesn't hold it.
    """
    held = _held_saved_entry_lock.get()
    return held is not None and held[0] is _saved_entry_lock() and held[1] is asyncio.current_task()


class NotSaveableError(ValueError):
    """An entry can't be saved as asked, though it can still be created without saving it."""

    def __init__(self, cause: str) -> None:
        """
        Initialize the error with why the entry can't be saved.

        Args:
            cause (str): Why the entry can't be saved, in words safe to show users. The error's message adds that
                the entry can still be created without saving it.
        """
        super().__init__(f"{cause} It can still be created without saving it.")
        self.cause = cause


class SavedEntryConflictError(ValueError):
    """An entry can't be saved under a name, or a technique with a tag, that a registered or saved entry has."""

    def __init__(self, message: str, *, field: Literal["name", "tags"] | None = "name") -> None:
        """
        Initialize the error with what conflicts.

        Args:
            message (str): What conflicts, in words safe to show users.
            field (Literal["name", "tags"] | None): Whether the entry's name or, for a technique, one of its tags
                conflicts, or None when it's neither, such as an entry the recipe names that was deleted while it
                was being saved. Defaults to "name".
        """
        super().__init__(message)
        self.field = field


class SavedEntryStorageError(RuntimeError):
    """Saved entries can't be written right now."""


class RegistryEntryChangedError(Exception):
    """An entry, or the recipe it was saved in, changed since the caller read it."""


class SavedEntryEditError(ValueError):
    """An edit would change what a saved entry keeps: its class or attack type, what a copy copies, or who saved it."""


class SavedEntryUnusableError(Exception):
    """A saved recipe can't be read, isn't a valid entry, or was saved by a newer PyRIT, so it can't be changed."""

    def __init__(self, *, name: str, failure: RestoreFailure) -> None:
        """
        Say why a saved recipe can't be changed, and what to do about it.

        Only a file that isn't a valid entry is fixed by deleting it and saving it again: a newer PyRIT reads a file
        it saved, and a file that can't be read may only need its storage fixed.

        Args:
            name (str): The entry's name.
            failure (RestoreFailure): Why the recipe can't be used, as reading it reported.
        """
        self.failure = failure
        why = failure.message if failure.message.endswith(".") else f"{failure.message}."
        if failure.reason is RestoreFailureReason.UNREADABLE_RECIPE:
            why = f"Its file can't be read ({failure.message.removesuffix('.')})."
        elif failure.reason is RestoreFailureReason.INVALID_RECIPE:
            why = f"{why} Delete it, then save it again."
        elif failure.reason is RestoreFailureReason.NEWER_SCHEMA_VERSION:
            why = f"{why} Change it with a PyRIT that reads that format."
        super().__init__(f"Saved {failure.kind.value.removesuffix('s')} '{name}' can't be changed. {why}")


# Builds a saved entry as restore does, without registering it, and releases it on exit, so an edit checks the saved
# entries that name a running edited entry against its new settings.
SavedEntryBuilder = Callable[[StoredRecipe], AbstractAsyncContextManager["SupportsIdentifier"]]


@dataclass(frozen=True)
class SavedEntryWrite:
    """
    What a save wrote, and whether its entry runs.

    Attributes:
        stored (StoredRecipe): The recipe as written, with its new version.
        running (bool): Whether the entry runs with what was saved: a new entry is registered, and an edit replaces the
            running saved entry in one step. False for an edit of an entry that isn't running, such as one that failed
            to restore, which is only saved; the next apply or start restores it.
    """

    stored: StoredRecipe
    running: bool


def running_saved_entry(*, instances: InstanceRegistry[Any], name: str) -> RegistryEntry[Any] | None:
    """
    Return the running entry with a name if it was restored or saved from a recipe, which an edit replaces.

    Args:
        instances (InstanceRegistry[Any]): The registry to look in.
        name (str): The entry's name.

    Returns:
        RegistryEntry[Any] | None: The running saved entry the caller can see, or None if the name has no entry or
            its entry isn't a saved one.
    """
    entry = instances.get_entry(name)
    if entry is None or registry_entry_origin(entry.metadata) is not RegistryEntryOrigin.SAVED:
        return None
    return entry


def check_saved_name_available(
    *, instances: InstanceRegistry[Any], name: str, expected_version: str | None = None
) -> None:
    """
    Refuse a name another entry has, before a saved entry is built under it.

    An edit replaces the saved entry running under its name, which keeps the name until then, so it doesn't count.

    Args:
        instances (InstanceRegistry[Any]): The registry the entry would be registered in.
        name (str): The entry's name.
        expected_version (str | None): For an edit, the version of the saved recipe it replaces; None for a new
            entry. Defaults to None.

    Raises:
        SavedEntryConflictError: If an entry other than the saved one an edit replaces has the name.
    """
    if expected_version is not None and running_saved_entry(instances=instances, name=name) is not None:
        return
    try:
        instances.validate_name_available(name)
    except RegistryNameTakenError as error:
        raise SavedEntryConflictError(str(error), field=error.field) from error


def register_saved_entry(
    *,
    instances: InstanceRegistry[Any],
    instance: object,
    name: str,
    metadata: dict[str, Any],
    replacing: RegistryEntry[Any] | None = None,
) -> None:
    """
    Register a built saved entry, or for an edit, replace the running entry with it in one step.

    Args:
        instances (InstanceRegistry[Any]): The registry to register it in.
        instance (object): The built entry.
        name (str): The entry's name.
        metadata (dict[str, Any]): The entry's metadata.
        replacing (RegistryEntry[Any] | None): The running saved entry an edit replaces, as
            ``save_then_register_async`` gives it, or None to register a new entry. Defaults to None.
    """
    if replacing is not None:
        instances.replace_expected(instance, name=name, expected=replacing, metadata=metadata)
    else:
        instances.register(instance, name=name, metadata=metadata)


def get_class_saveability(*, registry: Registry[Any, Any], type_name: str) -> tuple[tuple[str, ...], str | None]:
    """
    Return the auth modes a saved entry of a registered class can use, or why none can.

    This is the class-level answer, before any of the entry's values are known; the values are checked when it's
    saved.

    Args:
        registry (Registry[Any, Any]): The registry the class is registered in.
        type_name (str): The name the class is registered under.

    Returns:
        tuple[tuple[str, ...], str | None]: The saveable auth modes and None, or no modes and why the class can't
            be saved.
    """
    if registry.is_temporary_class(type_name):
        return (), _launch_script_class_reason(type_name)
    try:
        return check_saveable_class(registry.get_class(type_name)), None
    except SavedEntryRefusedError as error:
        return (), str(error)


def _launch_script_class_reason(type_name: str) -> str:
    """
    Explain why an entry of a class that a scan's launch script added can't be saved.

    Args:
        type_name (str): The name the class is registered under.

    Returns:
        str: The reason.
    """
    return (
        f"'{type_name}' was added by a scan's launch script, so a saved entry of it couldn't be restored after a "
        "restart."
    )


async def prepare_saved_params_async(
    *,
    registry: InstanceHoldingRegistry[Any, Any],
    type_name: str,
    cls: type,
    params: Mapping[str, Any],
    auth_mode: str | None = None,
    listed_credential_parameter: str | None = None,
) -> dict[str, Any]:
    """
    Turn off the server values an entry to save would read, then refuse what it still can't hold.

    Args:
        registry (InstanceHoldingRegistry[Any, Any]): The registry the entry's class is registered in.
        type_name (str): The name the class is registered under.
        cls (type): The class the entry is built from.
        params (Mapping[str, Any]): The entry's constructor parameters.
        auth_mode (str | None): A target's auth mode from its create request, or None for converters and scorers.
        listed_credential_parameter (str | None): The credential parameter a server credential the user picked
            fills, which the recipe names instead of holding the key, or None.

    Returns:
        dict[str, Any]: The parameters to build and save the entry with.

    Raises:
        NotSaveableError: If the entry's class can't be saved or was added by a scan's launch script, or the entry
            would hold or use a credential, leaves a setting to this server's environment, or names a Temporary entry.
        ValueError: If an address the entry would use isn't a full http(s) or ws(s) address, or a parameter is one
            the API can't set, which restore can't pass either.
    """
    saved_params = dict(params)
    fallbacks = get_server_fallback_parameters(cls)
    for name, turned_off in fallbacks.items():
        if turned_off is not None and saved_params.get(name) in (None, ""):
            saved_params[name] = turned_off
    # Finding the class can run the registry's first, slow class discovery, so it stays off the event loop.
    parameters = await asyncio.to_thread(
        _check_saved_class_and_params,
        registry=registry,
        type_name=type_name,
        cls=cls,
        params=saved_params,
        auth_mode=auth_mode,
        listed_credential_parameter=listed_credential_parameter,
    )
    _name_default_references(cls=cls, parameters=parameters, params=saved_params)
    _refuse_values_restore_cant_pass(cls=cls, parameters=parameters, params=saved_params)
    _refuse_environment_values(cls=cls, params=saved_params)
    _refuse_temporary_references(parameters=parameters, params=saved_params)
    return saved_params


async def check_saved_technique_async(*, recipe: TechniqueRecipe) -> None:
    """
    Refuse a technique to save that restore couldn't bring back as it is.

    Restore checks the same things when it rebuilds the technique, and a saved component runs the same class and
    parameter checks. A technique builds its attack when it runs, from the configuration at that time, so nothing it
    would take from the defaults then is named in its recipe.

    Args:
        recipe (TechniqueRecipe): The technique's recipe, as it would be saved.

    Raises:
        NotSaveableError: If the attack type can't be saved or was added by a scan's launch script, an attack
            parameter holds or would use a credential or leaves a setting to this server's environment, or the
            technique uses a Temporary entry.
        ValueError: If the attack type isn't registered, or an address an attack parameter gives isn't a full
            http(s) or ws(s) address.
    """
    # Finding the attack class can run the registry's first, slow class discovery, so it stays off the event loop.
    await asyncio.to_thread(_check_saved_technique, recipe=recipe)


def _check_saved_technique(*, recipe: TechniqueRecipe) -> None:
    """
    Run ``check_saved_technique_async``'s checks.

    Raises:
        NotSaveableError: If restore couldn't bring the technique back as it is.
        ValueError: If the attack type isn't registered, or an attack parameter gives an invalid address.
    """
    from pyrit.registry.components.attack_registry import AttackRegistry

    attack_registry = AttackRegistry.get_registry_singleton()
    try:
        attack_class = attack_registry.get_class(recipe.type)
    except KeyError as error:
        raise ValueError(f"'{recipe.type}' is not a registered attack type.") from error
    parameters = _check_saved_class_and_params(
        registry=attack_registry, type_name=recipe.type, cls=attack_class, params=recipe.params
    )
    _refuse_environment_values(cls=attack_class, params=recipe.params)
    _refuse_temporary_entries(
        component_type=ComponentType.CONVERTER,
        names=[*(recipe.request_converters or []), *(recipe.response_converters or [])],
    )
    _refuse_temporary_entries(component_type=ComponentType.TARGET, names=[recipe.adversarial_chat])
    _refuse_temporary_references(parameters=parameters, params=recipe.params)


def _check_saved_class_and_params(
    *,
    registry: Registry[Any, Any],
    type_name: str,
    cls: type,
    params: Mapping[str, Any],
    auth_mode: str | None = None,
    listed_credential_parameter: str | None = None,
) -> Sequence[Parameter]:
    """
    Run the class and parameter checks restore runs on a saved entry, and return the class's parameters.

    A saved component and a saved technique both run these, so a change to them reaches both.

    Args:
        registry (Registry[Any, Any]): The registry the entry's class is registered in.
        type_name (str): The name the class is registered under.
        cls (type): The class the entry is built from.
        params (Mapping[str, Any]): The entry's constructor parameters.
        auth_mode (str | None): A target's auth mode from its create request, or None for other entries.
        listed_credential_parameter (str | None): The credential parameter a server credential the user picked
            fills, which the recipe names instead of holding the key, or None.

    Returns:
        Sequence[Parameter]: The class's constructor parameters, as restore reads them.

    Raises:
        NotSaveableError: If the class can't be saved or was added by a scan's launch script, or the entry would hold
            or use a credential.
        ValueError: If an address the entry would use isn't a full http(s) or ws(s) address.
    """
    _, class_reason = get_class_saveability(registry=registry, type_name=type_name)
    if class_reason is not None:
        raise NotSaveableError(class_reason)
    metadata = registry.get_registered_class_metadata(type_name)
    if metadata is None:
        # Restore falls back to the class itself the same way, so saving never checks less than restoring.
        metadata = registry.get_class_metadata(cls)
    try:
        check_saved_entry_params(
            cls=cls,
            parameters=metadata.parameters,
            params=params,
            auth_mode=auth_mode,
            listed_credential_parameter=listed_credential_parameter,
        )
    except SavedEntryRefusedError as error:
        # The address needs fixing; creating the entry without saving it wouldn't make it usable.
        if error.reason is RestoreFailureReason.INVALID_RECIPE:
            raise ValueError(str(error)) from error
        raise NotSaveableError(str(error)) from error
    return cast("Sequence[Parameter]", metadata.parameters)


async def prepare_saved_copy_params_async(
    *, registry: InstanceHoldingRegistry[Any, Any], type_name: str, cls: type, params: Mapping[str, Any]
) -> dict[str, Any]:
    """
    Refuse the changes a copy to save can't hold.

    A copy is rebuilt from the entry it copies, which keeps where requests go and how they sign in, so only the
    changes are checked: they can't hold a credential or name a Temporary entry. A reference the changes clear
    takes the configured default, so the recipe names that entry, as it does for an entry that isn't a copy.

    Args:
        registry (InstanceHoldingRegistry[Any, Any]): The registry the copy's class is registered in.
        type_name (str): The name the class is registered under.
        cls (type): The class the copy is built from.
        params (Mapping[str, Any]): The copy's changes.

    Returns:
        dict[str, Any]: The changes to build and save the copy with.

    Raises:
        NotSaveableError: If a change holds a credential, names a Temporary entry, or clears a reference whose
            default won't exist after a restart.
        ValueError: If a change is one the API can't set, which restore can't pass either.
    """
    saved_params = dict(params)
    metadata = await asyncio.to_thread(registry.get_registered_class_metadata, type_name)
    if metadata is None:
        # Restore falls back to the class itself the same way, so saving never checks less than restoring.
        metadata = await asyncio.to_thread(registry.get_class_metadata, cls)
    parameters = metadata.parameters
    try:
        check_saved_copy_params(parameters=parameters, params=saved_params)
    except SavedEntryRefusedError as error:
        raise NotSaveableError(str(error)) from error
    # A reference the changes leave out comes from the copied entry, so only the ones they clear take a default.
    changed = [parameter for parameter in parameters if parameter.name in saved_params]
    _name_default_references(cls=cls, parameters=changed, params=saved_params)
    _refuse_values_restore_cant_pass(cls=cls, parameters=parameters, params=saved_params)
    _refuse_temporary_references(parameters=parameters, params=saved_params)
    return saved_params


def copied_entry_name(*, registry: InstanceHoldingRegistry[Any, Any], kind: RegistryRecipeKind, source: object) -> str:
    """
    Name the registered entry a copy to save copies, preferring a name that comes back at every start.

    Args:
        registry (InstanceHoldingRegistry[Any, Any]): The registry that holds the copied entry.
        kind (RegistryRecipeKind): The kind of entry.
        source (object): The copied entry's object.

    Returns:
        str: The copied entry's registry name.

    Raises:
        NotSaveableError: If the copied entry is Temporary, so it won't exist after a restart.
        ValueError: If the copied entry is no longer registered.
    """
    singular = kind.value.removesuffix("s")
    entries = [entry for entry in registry.instances.get_all_instances() if entry.instance is source]
    if not entries:
        raise ValueError(f"The {singular} to copy is no longer registered")
    lasting = [entry for entry in entries if registry_entry_origin(entry.metadata) is not RegistryEntryOrigin.TEMPORARY]
    if not lasting:
        raise NotSaveableError(f"Copies temporary {singular} '{entries[0].name}', which won't exist after a restart.")
    return lasting[0].name


def _refuse_values_restore_cant_pass(*, cls: type, parameters: Sequence[Parameter], params: Mapping[str, Any]) -> None:
    """
    Refuse a parameter restore can't pass, since it builds a saved entry from its recipe as the API builds one.

    Raises:
        ValueError: If a parameter isn't declared, takes a Python object, names a server file or folder, or names an
            entry by anything but its name.
    """
    try:
        reject_non_external_params(
            params=params,
            declared=parameters,
            owner=cls.__name__,
            allowed_path_params=getattr(cls, "caller_path_parameters", frozenset()),
        )
    except ValueError as error:
        raise ValueError(f"Saved entries are rebuilt from what the API accepts. {error}") from error


def _refuse_environment_values(*, cls: type, params: Mapping[str, Any]) -> None:
    """
    Refuse an entry to save that leaves a required setting to this server's environment.

    Raises:
        NotSaveableError: If a setting the class reads from the environment when it's empty is empty.
    """
    for name in sorted(getattr(cls, "environment_backed_parameters", frozenset())):
        value = params.get(name)
        if value is None or (isinstance(value, str) and not value.strip()):
            raise NotSaveableError(
                f"'{name}' is empty, so '{cls.__name__}' would read it from this server's environment. A saved "
                "entry sets it."
            )


def _name_default_references(*, cls: type, parameters: Sequence[Parameter], params: dict[str, Any]) -> None:
    """
    Name the registered entry that a reference left unset takes from the configured defaults.

    A constructor that applies defaults fills an unset reference from them, and those can be set by code that
    doesn't run again at startup, so the recipe names the entry instead of relying on the default. As when the
    entry is built, a reference sent as null is null, while one left out or cleared starts from the constructor's
    own default.

    Raises:
        NotSaveableError: If a reference left unset takes a default that isn't a registered entry.
    """
    unset = [
        parameter
        for parameter in parameters
        if parameter.reference is not None and params.get(parameter.name) in (None, "")
    ]
    if not unset:
        return
    unset_names = {parameter.name for parameter in unset}
    signature = inspect.signature(cls.__init__)
    sent_as_null = {name: None for name in unset_names if name in params and params[name] is None}
    try:
        effective = resolve_constructor_defaults(
            class_type=cls,
            arguments=sent_as_null,
            excluded_parameters=set(signature.parameters) - unset_names,
        )
    except ValueError:
        # A required reference without a default; building the entry reports it.
        return
    for parameter in unset:
        value = effective.get(parameter.name)
        if value is None or parameter.reference is None:
            continue
        constructor_parameter = signature.parameters.get(parameter.name)
        if (
            parameter.name not in sent_as_null
            and constructor_parameter is not None
            and value is constructor_parameter.default
        ):
            # The constructor's own default comes back the same way at every start.
            continue
        component_type = parameter.reference.component_type
        names = [
            _registered_name(parameter_name=parameter.name, component_type=component_type, instance=item)
            for item in (value if isinstance(value, (list, tuple)) else [value])
        ]
        params[parameter.name] = names if isinstance(value, (list, tuple)) else names[0]


def _registered_name(*, parameter_name: str, component_type: ComponentType, instance: Any) -> str:
    """
    Name the registered entry that holds a default reference, preferring a name that comes back at every start.

    Returns:
        str: The entry's registry name.

    Raises:
        NotSaveableError: If no registered entry holds the instance.
    """
    registry = _referenced_registry(component_type)
    entries: list[RegistryEntry[Any]] = (
        [item for item in registry.instances.get_all_instances() if item.instance is instance]
        if registry is not None
        else []
    )
    if not entries:
        raise NotSaveableError(
            f"'{parameter_name}' is left to a default {component_type.value} that isn't registered, so it won't "
            "exist after a restart."
        )
    entry = next(
        (item for item in entries if registry_entry_origin(item.metadata) is not RegistryEntryOrigin.TEMPORARY),
        entries[0],
    )
    return entry.name


def _referenced_registry(component_type: ComponentType) -> InstanceHoldingRegistry[Any, Any] | None:
    """
    Return the registry whose entries a saved entry may name, or None for a kind saved entries can't use.

    Saved entries may use only the kinds that restore rebuilds.

    Returns:
        InstanceHoldingRegistry[Any, Any] | None: The registry, or None.
    """
    from pyrit.registry.components.converter_registry import ConverterRegistry
    from pyrit.registry.components.scorer_registry import ScorerRegistry
    from pyrit.registry.components.target_registry import TargetRegistry

    registries: dict[ComponentType, Any] = {
        ComponentType.TARGET: TargetRegistry,
        ComponentType.CONVERTER: ConverterRegistry,
        ComponentType.SCORER: ScorerRegistry,
    }
    registry = registries.get(component_type)
    return registry.get_registry_singleton() if registry is not None else None


def _refuse_temporary_references(*, parameters: Sequence[Parameter], params: Mapping[str, Any]) -> None:
    """
    Refuse an entry to save that uses a Temporary entry, which won't exist after a restart.

    Args:
        parameters (Sequence[Parameter]): The class's constructor parameters.
        params (Mapping[str, Any]): The entry's constructor parameters.

    Raises:
        NotSaveableError: If a parameter names a Temporary entry, or an entry of a kind saved entries can't use.
    """
    for parameter in parameters:
        if parameter.reference is None:
            continue
        value = params.get(parameter.name)
        _refuse_temporary_entries(
            component_type=parameter.reference.component_type,
            names=value if isinstance(value, list) else [value],
        )


def _refuse_temporary_entries(*, component_type: ComponentType, names: Sequence[Any]) -> None:
    """
    Refuse an entry to save that names a Temporary entry, which won't exist after a restart.

    Args:
        component_type (ComponentType): The kind of entry the names refer to.
        names (Sequence[Any]): The names the entry uses; values that aren't names are skipped.

    Raises:
        NotSaveableError: If a name is a Temporary entry, or an entry of a kind saved entries can't use.
    """
    for name in names:
        if not isinstance(name, str) or not name:
            continue
        registry = _referenced_registry(component_type)
        if registry is None:
            raise NotSaveableError(f"Uses {component_type.value} '{name}', which saved entries can't use yet.")
        entry = registry.instances.get_entry(name)
        if entry is not None and registry_entry_origin(entry.metadata) is RegistryEntryOrigin.TEMPORARY:
            raise NotSaveableError(
                f"Uses temporary {component_type.value} '{name}', which won't exist after a restart."
            )


async def save_then_register_async(
    *,
    kind: RegistryRecipeKind,
    name: str,
    recipe: ComponentRecipe | TechniqueRecipe,
    register: Callable[[dict[str, Any], RegistryEntry[Any] | None], object],
    source: str | None = None,
    expected_version: str | None = None,
    instance: SupportsIdentifier | None = None,
    build_unregistered: SavedEntryBuilder | None = None,
) -> SavedEntryWrite:
    """
    Save an entry's recipe, then register the entry as saved.

    Without ``expected_version``, the recipe is written only if no saved entry of the kind has the name, so of two
    saves under one name only one succeeds. If registering then fails, the recipe this save wrote is deleted again,
    unless another writer has replaced it since.

    With ``expected_version``, the save is an edit: the recipe overwrites the saved one only if it's still that version.
    The edit reads the saved recipe and the running saved entry, keeps who saved the entry when the recipe leaves that
    out, and checks that the recipe keeps what a saved entry can't change and doesn't make saved entries name each
    other in a loop, and for a running entry, that the saved entries that name it, directly or through others, can
    still be built with its new settings. Then it overwrites the recipe and replaces the running entry with the built
    one in one step, writing the old recipe back if that fails. An entry that isn't running, such as one that failed
    to restore, is only saved; the next apply or start restores it.

    Saving first checks that every entry the recipe names still comes back after a restart, since one may have been
    deleted after the entry was built. Saving takes ``hold_saved_entry_lock_async``, as deleting does, so a delete
    can't miss a save that names the entry it deletes; the entry is built before it, without the lock. A save that's
    cancelled finishes, or is undone, before the cancellation is passed on, so the saved recipes and the registry
    agree.

    Args:
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's name.
        recipe (ComponentRecipe | TechniqueRecipe): How restore rebuilds the entry.
        register (Callable[[dict[str, Any], RegistryEntry[Any] | None], object]): Registers the built entry with the
            metadata it's given, or replaces the running saved entry it's given with it, as ``register_saved_entry``
            does. An edit gives it exactly the running entry it read, and a new entry None.
        source (str | None): Local directory or Azure Blob URI holding the saved entries. Defaults to
            ``registry_recipes`` under the PyRIT configuration directory.
        expected_version (str | None): The version of the saved recipe an edit read, or None to save a new entry.
            Defaults to None.
        instance (SupportsIdentifier | None): The built entry, which an edit of a running entry checks the saved
            entries that name it against. Defaults to None.
        build_unregistered (SavedEntryBuilder | None): Builds a saved entry as restore does, without registering it,
            for that check. Defaults to None.

    Returns:
        SavedEntryWrite: The recipe as written, with its new version, and whether the entry runs with it.

    Raises:
        RuntimeError: If an edit would replace a running entry without the built entry or the builder that checks the
            saved entries that name it.
        RegistryEntryChangedError: If the recipe an edit replaces is gone or changed since it was read.
        SavedEntryUnusableError: If the recipe an edit replaces can't be read, isn't a valid entry, or was saved by a
            newer PyRIT.
        SavedEntryEditError: If an edit would change the entry's class or attack type, what a copy copies, or who
            saved it.
        SavedEntryConflictError: If a saved or registered entry of the kind already has the name, the name or a
            technique's tag clashes with an entry the startup scripts register, an entry the recipe names was
            deleted, an edit would make saved entries name each other in a loop or leave one that names the entry
            unable to be built, or an edited entry couldn't replace the running one.
        SavedEntryStorageError: If saved entries can't be read, or the recipe can't be written, or can't be deleted or
            put back after registering failed.
    """
    singular = kind.value.removesuffix("s")
    # The saved recipe an edit replaces, as read under the lock, and the running saved entry it replaces.
    current: StoredRecipe | None = None
    replacing: RegistryEntry[Any] | None = None
    async with hold_saved_entry_lock_async():
        if expected_version is not None:
            current = await _read_to_change_async(
                kind=kind, name=name, expected_version=expected_version, source=source
            )
            if current is None:
                raise RegistryEntryChangedError(_edit_changed_message(singular=singular, name=name))
            # A recipe that leaves out who saved the entry keeps who did.
            if recipe.owner is None:
                recipe = recipe.model_copy(update={"owner": current.recipe.owner})
            _refuse_unchangeable(kind=kind, recipe=recipe, previous=current.recipe)
            replacing = running_saved_entry(instances=_registry_for_kind(kind).instances, name=name)
        _refuse_startup_clash(kind=kind, name=name, recipe=recipe, editing=expected_version is not None)
        # Looking up the recipe's classes can wait on discovery, so it stays off the event loop.
        await asyncio.to_thread(_refuse_missing_references, kind=kind, recipe=recipe, source=source)
        if current is not None:
            saved = await _read_saved_recipes_async(source=source)
            await asyncio.to_thread(_refuse_reference_loop, kind=kind, name=name, recipe=recipe, saved=saved)
            if replacing is not None:
                if instance is None or build_unregistered is None:
                    raise RuntimeError(
                        f"An edit of running saved {singular} '{name}' needs the built {singular} and a builder for "
                        "the saved entries that name it, to check that they can still be built."
                    )
                await _refuse_unbuildable_dependents_async(
                    kind=kind,
                    name=name,
                    instance=instance,
                    entry=replacing,
                    saved=saved,
                    build_unregistered=build_unregistered,
                )
        transaction = (
            _save_then_register_async(kind=kind, name=name, recipe=recipe, register=register, source=source)
            if current is None
            else _replace_then_register_async(
                kind=kind,
                name=name,
                recipe=recipe,
                register=register,
                source=source,
                current=current,
                replacing=replacing,
            )
        )
        version = await _settle_async(asyncio.create_task(transaction))
    return SavedEntryWrite(
        stored=StoredRecipe(ref=SavedEntryRef(kind=kind, name=name), recipe=recipe, version=version),
        running=current is None or replacing is not None,
    )


async def read_saved_recipe_async(
    *, kind: RegistryRecipeKind, name: str, source: str | None = None, running_only: bool = False
) -> StoredRecipe | RestoreFailure | None:
    """
    Read a saved recipe, or why it can't be used.

    A recipe that holds a credential, whose class restore refuses, or whose class or attack type isn't registered so it
    can't be checked for one, comes back as a failure with its version, so its settings are never shown but the file
    can still be replaced.

    Args:
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's name.
        source (str | None): Local directory or Azure Blob URI holding the saved entries. Defaults to
            ``registry_recipes`` under the PyRIT configuration directory.
        running_only (bool): Whether to read only the recipe of a running saved entry the caller can see, as each
            kind's route does. Defaults to False.

    Returns:
        StoredRecipe | RestoreFailure | None: The recipe and its version, why it can't be used, or None if no saved
            recipe of the kind has the name, or with ``running_only``, no running saved entry the caller can see does.

    Raises:
        SavedEntryStorageError: If saved entries can't be read.
    """
    if running_only and running_saved_entry(instances=_registry_for_kind(kind).instances, name=name) is None:
        return None
    stored = await _read_async(storage=RegistryRecipeStorage(kind=kind, source=source), kind=kind, name=name)
    if not isinstance(stored, StoredRecipe):
        return stored
    try:
        # Finding the class can wait on discovery, so it stays off the event loop.
        await asyncio.to_thread(RegistryRecipeRestorer().check_held_credentials, kind=kind, recipe=stored.recipe)
    except (RecipeRejectedError, SavedEntryRefusedError) as error:
        return RestoreFailure(kind=kind, name=name, reason=error.reason, message=str(error), version=stored.version)
    return stored


async def check_saved_entry_changeable_async(
    *,
    kind: RegistryRecipeKind,
    name: str,
    expected_version: str,
    source: str | None = None,
    running_only: bool = False,
) -> StoredRecipe | None:
    """
    Check that a saved entry can be changed, before an edit builds its new settings, and return what it changes.

    This refuses what saving with ``expected_version`` would, as far as it can tell before the build, with the same
    check. Saving checks again under ``hold_saved_entry_lock_async``, which this doesn't hold, since building can be
    slow.

    Args:
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's name.
        expected_version (str): The recipe's version as the caller read it.
        source (str | None): Local directory or Azure Blob URI holding the saved entries. Defaults to
            ``registry_recipes`` under the PyRIT configuration directory.
        running_only (bool): Whether only a running saved entry the caller can see can be changed, as on each kind's
            route. Defaults to False.

    Returns:
        StoredRecipe | None: The saved recipe, or None if no saved recipe of the kind has the name, or with
            ``running_only``, no running saved entry the caller can see does.

    Raises:
        SavedEntryConflictError: With ``running_only``, if the running entry with the name isn't a saved one.
        SavedEntryUnusableError: If the saved recipe can't be read, isn't a valid entry, or was saved by a newer PyRIT.
        RegistryEntryChangedError: If the saved recipe isn't the version the caller read.
        SavedEntryStorageError: If saved entries can't be read.
    """
    if running_only:
        entry = _registry_for_kind(kind).instances.get_entry(name)
        if entry is None:
            return None
        if registry_entry_origin(entry.metadata) is not RegistryEntryOrigin.SAVED:
            singular = kind.value.removesuffix("s")
            raise SavedEntryConflictError(
                f"{singular.capitalize()} '{name}' isn't a saved {singular}, so it can't be changed this way.",
                field=None,
            )
    return await _read_to_change_async(kind=kind, name=name, expected_version=expected_version, source=source)


async def _read_to_change_async(
    *, kind: RegistryRecipeKind, name: str, expected_version: str, source: str | None
) -> StoredRecipe | None:
    """
    Read the saved recipe an edit replaces, refusing one that can't be changed.

    Returns:
        StoredRecipe | None: The recipe, or None if no saved recipe of the kind has the name.

    Raises:
        SavedEntryUnusableError: If the saved recipe can't be read, isn't a valid entry, or was saved by a newer PyRIT.
        RegistryEntryChangedError: If the saved recipe isn't the version the caller read.
        SavedEntryStorageError: If saved entries can't be read.
    """
    stored = await _read_async(storage=RegistryRecipeStorage(kind=kind, source=source), kind=kind, name=name)
    if stored is None:
        return None
    if isinstance(stored, RestoreFailure):
        raise SavedEntryUnusableError(name=name, failure=stored)
    if stored.version != expected_version:
        raise RegistryEntryChangedError(_edit_changed_message(singular=kind.value.removesuffix("s"), name=name))
    return stored


def _edit_changed_message(*, singular: str, name: str) -> str:
    return f"Saved {singular} '{name}' changed since it was read. Look at it again before changing it."


def _refuse_unchangeable(
    *, kind: RegistryRecipeKind, recipe: ComponentRecipe | TechniqueRecipe, previous: ComponentRecipe | TechniqueRecipe
) -> None:
    """
    Refuse an edit's recipe that changes what a saved entry keeps, as restore would rebuild it.

    A class can move within PyRIT and keep its saved entries, as restore allows, so then the module may change.

    Raises:
        SavedEntryEditError: If the class or attack type, the module outside PyRIT, the converter a copy copies, or
            who saved the entry would change.
    """
    singular = kind.value.removesuffix("s")
    if isinstance(recipe, TechniqueRecipe) or isinstance(previous, TechniqueRecipe):
        if not (isinstance(recipe, TechniqueRecipe) and isinstance(previous, TechniqueRecipe)) or (
            recipe.type != previous.type
        ):
            raise SavedEntryEditError(
                "A saved technique's attack type can't change. Delete it and save a new one instead."
            )
    else:
        if recipe.class_name != previous.class_name or not is_same_saved_class_module(
            saved=previous.class_module, registered=recipe.class_module
        ):
            raise SavedEntryEditError(f"A saved {singular}'s class can't change. Delete it and save a new one instead.")
        if recipe.source != previous.source:
            raise SavedEntryEditError(
                f"The {singular} a saved copy copies can't change. Delete it and save a new one instead."
            )
    if recipe.owner != previous.owner:
        raise SavedEntryEditError(f"Who saved a saved {singular} can't change.")


async def _read_saved_recipes_async(*, source: str | None) -> dict[SavedEntryRef, StoredRecipe]:
    """
    Read every saved recipe of every kind, for an edit to check against.

    Returns:
        dict[SavedEntryRef, StoredRecipe]: The recipes that can be read, by entry.

    Raises:
        SavedEntryStorageError: If storage can't be read.
    """

    def read() -> dict[SavedEntryRef, StoredRecipe]:
        recipes: dict[SavedEntryRef, StoredRecipe] = {}
        for kind in RegistryRecipeKind:
            for stored in RegistryRecipeStorage(kind=kind, source=source).list_recipes().recipes.values():
                recipes[stored.ref] = stored
        return recipes

    try:
        return await asyncio.to_thread(read)
    except DocumentStorageUnavailableError as error:
        logger.error("Saved entries couldn't be read to check an edit (%s).", error.reason)
        raise SavedEntryStorageError("Saved entries can't be read right now.") from error


async def _read_async(
    *, storage: RegistryRecipeStorage, kind: RegistryRecipeKind, name: str
) -> StoredRecipe | RestoreFailure | None:
    """
    Read one saved recipe off the event loop.

    Returns:
        StoredRecipe | RestoreFailure | None: The recipe, why its file can't be used, or None if no file has the name.

    Raises:
        SavedEntryStorageError: If storage can't be read.
    """
    try:
        return await asyncio.to_thread(storage.read_recipe, name)
    except DocumentStorageUnavailableError as error:
        logger.error(
            "Saved %s '%s' couldn't be read from %s (%s).",
            kind.value.removesuffix("s"),
            name,
            storage.display_source,
            error.reason,
        )
        raise SavedEntryStorageError(f"Saved {kind.value} can't be read right now.") from error


def _refuse_reference_loop(
    *,
    kind: RegistryRecipeKind,
    name: str,
    recipe: ComponentRecipe | TechniqueRecipe,
    saved: Mapping[SavedEntryRef, StoredRecipe],
) -> None:
    """
    Refuse an edit that makes saved entries name each other in a loop, which restore can't build.

    A new entry can't close a loop, since nothing names it yet, but an edit can.

    Raises:
        SavedEntryConflictError: If the entries the recipe names lead back to the edited entry.
    """
    restorer = RegistryRecipeRestorer()
    edited = SavedEntryRef(kind=kind, name=name)
    recipes = {ref: stored.recipe for ref, stored in saved.items()} | {edited: recipe}
    path: list[SavedEntryRef] = []
    visited: set[SavedEntryRef] = set()

    def leads_back(ref: SavedEntryRef) -> bool:
        if ref == edited:
            return True
        if ref in visited or ref not in recipes:
            return False
        visited.add(ref)
        path.append(ref)
        if any(leads_back(named) for named in restorer.recipe_references(kind=ref.kind, recipe=recipes[ref])):
            return True
        path.pop()
        return False

    singular = kind.value.removesuffix("s")
    for named in restorer.recipe_references(kind=kind, recipe=recipe):
        if leads_back(named):
            through = ", then ".join(f"saved {ref.kind.value.removesuffix('s')} '{ref.name}'" for ref in path)
            raise SavedEntryConflictError(
                f"Saved {singular} '{name}' would use itself"
                + (f" through {through}" if through else "")
                + ", and restore can't build saved entries that use each other in a loop.",
                field=None,
            )


def _saved_dependents(
    *, kind: RegistryRecipeKind, name: str, saved: Mapping[SavedEntryRef, StoredRecipe]
) -> list[StoredRecipe]:
    """
    List the saved entries that name an entry, directly or through others, each after the ones it names.

    Returns:
        list[StoredRecipe]: The saved entries in the order restore builds them.
    """
    restorer = RegistryRecipeRestorer()
    edited = SavedEntryRef(kind=kind, name=name)
    named = {
        ref: set(restorer.recipe_references(kind=ref.kind, recipe=stored.recipe))
        for ref, stored in saved.items()
        if ref != edited
    }
    dependents: set[SavedEntryRef] = set()
    reached = [edited]
    while reached:
        target = reached.pop()
        for ref, references in named.items():
            if target in references and ref not in dependents:
                dependents.add(ref)
                reached.append(ref)
    ordered: list[SavedEntryRef] = []
    remaining = set(dependents)
    while remaining:
        ready = sorted(
            (ref for ref in remaining if not named[ref] & remaining), key=lambda ref: (ref.kind.value, ref.name)
        )
        # Entries that name each other in a loop can't be restored either, so they're built as they are.
        ready = ready or sorted(remaining, key=lambda ref: (ref.kind.value, ref.name))
        ordered.extend(ready)
        remaining.difference_update(ready)
    return [saved[ref] for ref in ordered]


async def _refuse_unbuildable_dependents_async(
    *,
    kind: RegistryRecipeKind,
    name: str,
    instance: SupportsIdentifier,
    entry: RegistryEntry[Any],
    saved: Mapping[SavedEntryRef, StoredRecipe],
    build_unregistered: Callable[[StoredRecipe], AbstractAsyncContextManager[SupportsIdentifier]],
) -> None:
    """
    Refuse an edit that a saved entry naming the edited one couldn't be built with, as the next restore would.

    The saved entries that name the entry, directly or through others, are built in restore's order without being
    registered. Lookups in this check, and only in it, find the new entry and each newly built one, so the running
    entries are untouched whatever happens. One that can't be built with the new settings is built again with the
    current ones, and refuses the edit only if that build succeeds: one that already can't be built, such as one that
    failed to restore because another entry it names can't be used, has its own failure, which this edit didn't cause.

    Raises:
        SavedEntryConflictError: If a saved entry that names the edited one can't be built with its new settings, but
            can with its current ones.
    """
    dependents = await asyncio.to_thread(_saved_dependents, kind=kind, name=name, saved=saved)
    if not dependents:
        return
    overrides: dict[tuple[InstanceRegistry[Any], str], RegistryEntry[Any]] = {
        (_registry_for_kind(kind).instances, name): RegistryEntry(
            name=name, instance=instance, tags=entry.tags, metadata=dict(entry.metadata)
        )
    }
    refused: list[tuple[SavedEntryRef, BaseException]] = []
    async with AsyncExitStack() as built_entries:
        for stored in dependents:
            try:
                with registry_lookup_overrides(overrides):
                    built = await built_entries.enter_async_context(build_unregistered(stored))
            except Exception as error:
                if await _builds_async(stored=stored, build_unregistered=build_unregistered):
                    refused.append((stored.ref, error))
                continue
            overrides[(_registry_for_kind(stored.ref.kind).instances, stored.ref.name)] = RegistryEntry(
                name=stored.ref.name, instance=built, metadata={SAVED_ENTRY_METADATA_KEY: stored.ref.kind.value}
            )
    if refused:
        singular = kind.value.removesuffix("s")
        for ref, error in refused:
            _log_failure(
                summary=f"Saved {singular} '{name}' can't change this way: saved "
                f"{ref.kind.value.removesuffix('s')} '{ref.name}' uses it and couldn't be built with the new settings.",
                cause=error,
            )
        users = " and ".join(f"saved {ref.kind.value.removesuffix('s')} '{ref.name}'" for ref, _ in refused)
        reason = safe_failure_text(redact_urls(str(refused[0][1])).strip() or type(refused[0][1]).__name__)
        verb = "uses" if len(refused) == 1 else "use"
        raise SavedEntryConflictError(
            f"Saved {singular} '{name}' can't change this way: {users} {verb} it and couldn't "
            f"be built with the new settings ({reason}).",
            field=None,
        ) from refused[0][1]


async def _builds_async(
    *,
    stored: StoredRecipe,
    build_unregistered: Callable[[StoredRecipe], AbstractAsyncContextManager[SupportsIdentifier]],
) -> bool:
    """
    Return whether a saved entry can be built with the running entries, as they are before an edit.

    Returns:
        bool: Whether the build succeeded. What it built is released again.
    """
    try:
        async with build_unregistered(stored):
            return True
    except Exception:
        return False


def _refuse_startup_clash(
    *, kind: RegistryRecipeKind, name: str, recipe: ComponentRecipe | TechniqueRecipe, editing: bool = False
) -> None:
    """
    Refuse a name, or a technique tag, that clashes with what the startup scripts registered.

    The startup scripts register their entries again when the registries are rebuilt, before saved entries are
    restored, so a saved entry that clashes with one couldn't be restored then. That holds after the startup entry
    was deleted, or a scan replaced it with a Temporary one. An edit can't change the name, so for an edit a name
    that clashes is fixed by saving the entry anew.

    Raises:
        SavedEntryConflictError: If the name, or a technique's tag, clashes with a startup entry's name or tag.
    """
    tags = recipe.tags if isinstance(recipe, TechniqueRecipe) else ()
    clash = _registry_for_kind(kind).instances.startup_clash(name, tags=tags)
    if clash is None:
        return
    comes_back = "when PyRIT is reinitialized or the backend restarts"
    another_name = "Delete it and save it under another name." if editing else "Use another name."
    if clash.field == "name" and not clash.taken_is_tag:
        message = (
            f"The startup {kind.value.removesuffix('s')} '{clash.taken}' comes back under this name {comes_back}. "
            f"{another_name}"
        )
    elif clash.field == "name":
        message = f"The startup technique tag '{clash.taken}' comes back {comes_back}. {another_name}"
    elif not clash.taken_is_tag:
        message = f"The startup technique '{clash.taken}' comes back {comes_back}. Use another tag."
    else:
        message = (
            f"The startup technique tag '{clash.taken}' comes back {comes_back}. Use '{clash.taken}' or another tag."
        )
    raise SavedEntryConflictError(message, field=clash.field)


def _refuse_missing_references(
    *, kind: RegistryRecipeKind, recipe: ComponentRecipe | TechniqueRecipe, source: str | None
) -> None:
    """
    Refuse a recipe that names an entry which no longer comes back after a restart.

    Raises:
        SavedEntryConflictError: If a named entry isn't registered, or is Temporary.
    """
    for ref in RegistryRecipeRestorer(source=source).recipe_references(kind=kind, recipe=recipe):
        entry = _registry_for_kind(ref.kind).instances.get_entry(ref.name)
        if entry is None or registry_entry_origin(entry.metadata) is RegistryEntryOrigin.TEMPORARY:
            raise SavedEntryConflictError(
                f"{ref.kind.value.removesuffix('s').capitalize()} '{ref.name}' was deleted while this was being "
                "saved, so it can't be saved now.",
                field=None,
            )


def _registry_for_kind(kind: RegistryRecipeKind) -> InstanceHoldingRegistry[Any, Any]:
    """
    Return the registry that holds saved entries of a kind.

    Returns:
        InstanceHoldingRegistry[Any, Any]: The registry.
    """
    from pyrit.registry.components.attack_technique_registry import AttackTechniqueRegistry
    from pyrit.registry.components.converter_registry import ConverterRegistry
    from pyrit.registry.components.scorer_registry import ScorerRegistry
    from pyrit.registry.components.target_registry import TargetRegistry

    registries: dict[RegistryRecipeKind, Any] = {
        RegistryRecipeKind.TARGETS: TargetRegistry,
        RegistryRecipeKind.CONVERTERS: ConverterRegistry,
        RegistryRecipeKind.SCORERS: ScorerRegistry,
        RegistryRecipeKind.TECHNIQUES: AttackTechniqueRegistry,
    }
    return registries[kind].get_registry_singleton()


async def _settle_async(transaction: asyncio.Task[str]) -> str:
    """
    Wait for a save to finish, even if the caller is cancelled meanwhile, then pass the cancellation on.

    A cancelled wait doesn't stop a worker thread that's writing, so the save runs on, undoing itself if it
    fails, and the caller sees its cancellation only once the save is settled. ``asyncio.wait`` never cancels
    what it waits for, which shields the save.

    Returns:
        str: The version the save wrote.

    Raises:
        asyncio.CancelledError: If the caller was cancelled while the save ran, raised from the save's own error if
            it failed.
    """
    cancellation: asyncio.CancelledError | None = None
    while not transaction.done():
        try:
            await asyncio.wait([transaction])
        except asyncio.CancelledError as error:
            cancellation = error
    if cancellation is None:
        return transaction.result()
    raise cancellation from (None if transaction.cancelled() else transaction.exception())


async def _save_then_register_async(
    *,
    kind: RegistryRecipeKind,
    name: str,
    recipe: ComponentRecipe | TechniqueRecipe,
    register: Callable[[dict[str, Any], RegistryEntry[Any] | None], object],
    source: str | None,
) -> str:
    """
    Write a recipe under a free name, then register its entry, deleting the recipe again if registering fails.

    Returns:
        str: The version of the written recipe.

    Raises:
        SavedEntryConflictError: If a saved or registered entry of the kind already has the name.
        SavedEntryStorageError: If the recipe can't be written, or can't be deleted after registering failed.
    """
    singular = kind.value.removesuffix("s")
    storage = RegistryRecipeStorage(kind=kind, source=source)
    try:
        version = await asyncio.to_thread(storage.save_recipe, name=name, recipe=recipe, expected_version=None)
    except DocumentConflictError as error:
        raise SavedEntryConflictError(f"A saved {singular} named '{name}' already exists.") from error
    except DocumentStorageUnavailableError as error:
        _log_failure(
            summary=f"Saved {singular} '{name}' couldn't be written to {storage.display_source} ({error.reason}). "
            f"If the write reached storage anyway, the {singular} is restored at the next start.",
            cause=error,
        )
        raise SavedEntryStorageError(f"Saved {kind.value} can't be written right now.") from error
    try:
        register({SAVED_ENTRY_METADATA_KEY: kind.value}, None)
    except Exception as error:
        if not await _delete_recipe_async(storage=storage, singular=singular, name=name, version=version):
            raise SavedEntryStorageError(f"Saved {kind.value} can't be written right now.") from error
        if isinstance(error, RegistryNameTakenError):
            raise SavedEntryConflictError(str(error), field=error.field) from error
        raise
    return version


async def _replace_then_register_async(
    *,
    kind: RegistryRecipeKind,
    name: str,
    recipe: ComponentRecipe | TechniqueRecipe,
    register: Callable[[dict[str, Any], RegistryEntry[Any] | None], object],
    source: str | None,
    current: StoredRecipe,
    replacing: RegistryEntry[Any] | None,
) -> str:
    """
    Overwrite the recipe an edit read, then replace the running entry with the rebuilt one if it was running.

    The old recipe is written back if the rebuilt entry can't replace the running one, which keeps running.

    Returns:
        str: The version of the written recipe.

    Raises:
        RegistryEntryChangedError: If the recipe changed since it was read.
        SavedEntryConflictError: If the rebuilt entry couldn't replace the running one; when the old recipe can't be
            written back either, it says that the new settings are saved.
        SavedEntryStorageError: If the recipe can't be written.
    """
    singular = kind.value.removesuffix("s")
    storage = RegistryRecipeStorage(kind=kind, source=source)
    try:
        version = await asyncio.to_thread(
            storage.save_recipe, name=name, recipe=recipe, expected_version=current.version
        )
    except DocumentConflictError as error:
        raise RegistryEntryChangedError(_edit_changed_message(singular=singular, name=name)) from error
    except DocumentStorageUnavailableError as error:
        _log_failure(
            summary=f"Saved {singular} '{name}' couldn't be written to {storage.display_source} ({error.reason}).",
            cause=error,
        )
        raise SavedEntryStorageError(f"Saved {kind.value} can't be written right now.") from error
    if replacing is None:
        return version
    try:
        register({SAVED_ENTRY_METADATA_KEY: kind.value}, replacing)
    except Exception as error:
        try:
            await asyncio.to_thread(storage.save_recipe, name=name, recipe=current.recipe, expected_version=version)
        except (DocumentConflictError, DocumentStorageUnavailableError) as put_back_error:
            reason = safe_failure_text(redact_urls(str(error)).strip() or type(error).__name__)
            message = (
                f"Saved {singular} '{name}' has the new settings, but they couldn't replace the running {singular} "
                f"({reason}). Its old settings run until the next start or configuration apply."
            )
            _log_failure(
                summary=f"{message} Its old settings couldn't be written back to {storage.display_source}.",
                cause=put_back_error,
            )
            raise SavedEntryConflictError(message, field=None) from error
        if isinstance(error, RegistryNameTakenError):
            raise SavedEntryConflictError(str(error), field=error.field) from error
        raise
    return version


async def _delete_recipe_async(*, storage: RegistryRecipeStorage, singular: str, name: str, version: str) -> bool:
    """
    Delete a recipe whose entry couldn't be registered, unless another writer has replaced it since.

    Returns:
        bool: False if the recipe couldn't be deleted, which is logged for an operator to fix.
    """
    try:
        await asyncio.to_thread(storage.delete_recipe, name, expected_version=version)
    except DocumentConflictError:
        # The file holds what another writer saved since, so it isn't this save's recipe to delete.
        return True
    except Exception as error:
        reason = error.reason if isinstance(error, DocumentStorageUnavailableError) else type(error).__name__
        _log_failure(
            summary=f"Saved {singular} '{name}' couldn't be registered, and its saved recipe in "
            f"{storage.display_source} couldn't be deleted ({reason}). Delete it there, or the {singular} is "
            "restored at the next start.",
            cause=error,
        )
        return False
    return True


def _log_failure(*, summary: str, cause: BaseException) -> None:
    """Log a save failure as an error with the error behind it, URL credentials removed, as restore does."""
    logger.error(redact_urls(f"{summary}\n{''.join(traceback.format_exception(cause)).rstrip()}"))
