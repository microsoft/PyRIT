# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Delete registered targets, converters, scorers, and techniques, and the recipes they were saved in.

Deleting takes ``hold_saved_entry_lock_async``, as saving does, so a delete can't miss a save that names the entry it
deletes. An entry that a saved recipe names, or that another registered entry holds, isn't deleted.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from pyrit.models import ComponentIdentifier, Identifiable
from pyrit.models.catalog import RegistryEntryOrigin, RegistryRecipeKind, RestoreFailure, SavedEntryRef, StoredRecipe
from pyrit.registry.file_document_storage import DocumentConflictError, DocumentStorageUnavailableError
from pyrit.registry.instance_registry import is_visible_to_caller, registry_entry_origin
from pyrit.registry.registry_recipe_restore import RegistryRecipeRestorer
from pyrit.registry.registry_recipe_save import SavedEntryStorageError, _registry_for_kind, hold_saved_entry_lock_async
from pyrit.registry.registry_recipe_storage import RegistryRecipeStorage

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from pyrit.registry.instance_registry import RegistryEntry

logger = logging.getLogger(__name__)

# Deep enough for an attack's converter and scoring settings, which hold lists of configurations.
_MAX_SETTINGS_DEPTH = 8
_ORIGIN_WORDS = {
    RegistryEntryOrigin.SAVED: "saved",
    RegistryEntryOrigin.CONFIGURATION: "startup",
    RegistryEntryOrigin.TEMPORARY: "temporary",
}


class RegistryEntryInUseError(Exception):
    """An entry isn't deleted, since a saved recipe names it, another registered entry holds it, or work uses it."""


class RegistryEntryChangedError(Exception):
    """An entry, or the recipe it was saved in, changed since the caller read it."""


async def delete_registry_entry_async(
    *,
    kind: RegistryRecipeKind,
    name: str,
    expected_hash: str | None = None,
    source: str | None = None,
    wait_until_unused_async: Callable[[RegistryEntry[Any]], Awaitable[None]] | None = None,
) -> RegistryEntry[Any] | None:
    """
    Delete a registered entry, whatever its origin, and the recipe it was saved in if it was saved.

    A saved entry's recipe is deleted only if it's still the version read before the entry was removed; otherwise the
    entry is registered again. A startup or Temporary entry is only removed from the registry, so a startup entry comes
    back when the configuration is applied again or the backend restarts. Only an entry the caller can see is deleted.

    Args:
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's registry name.
        expected_hash (str | None): The identifier hash the caller read, so an entry that changed since isn't deleted,
            or None to delete whatever has the name. Defaults to None.
        source (str | None): Local directory or Azure Blob URI holding the saved entries. Defaults to
            ``registry_recipes`` under the PyRIT configuration directory.
        wait_until_unused_async (Callable[[RegistryEntry[Any]], Awaitable[None]] | None): Waits until work that could
            use the entry is done, or raises ``RegistryEntryInUseError``, before it's removed. Entries that hold it are
            checked again afterwards. Defaults to None.

    Returns:
        RegistryEntry[Any] | None: The removed entry, whose object the caller now owns, or None if no entry the caller
            can see has the name.

    Raises:
        RegistryEntryChangedError: If the entry isn't the one the caller read, or its saved recipe changed.
        RegistryEntryInUseError: If a saved recipe names the entry, a registered entry holds it, or
            ``wait_until_unused_async`` refuses.
        SavedEntryStorageError: If saved entries can't be read, or the recipe can't be deleted.
    """
    instances = _registry_for_kind(kind).instances
    async with hold_saved_entry_lock_async():
        entry = instances.get_entry(name)
        if entry is None:
            return None
        if expected_hash is not None and entry.instance.get_identifier().hash != expected_hash:
            raise RegistryEntryChangedError(_changed_message(kind=kind, name=name))
        await _refuse_named_async(kind=kind, name=name, source=source)
        _refuse_held(kind=kind, entry=entry)
        storage = RegistryRecipeStorage(kind=kind, source=source)
        stored = None
        if registry_entry_origin(entry.metadata) is RegistryEntryOrigin.SAVED:
            stored = await _read_async(storage=storage, kind=kind, name=name)
        if wait_until_unused_async is not None:
            await wait_until_unused_async(entry)
            # Work that finished during the wait may have registered an entry that holds this one.
            _refuse_held(kind=kind, entry=entry)
        if instances.unregister(name, expected_entry=entry) is None:
            raise RegistryEntryChangedError(_changed_message(kind=kind, name=name))
        if stored is not None:
            await _delete_or_put_back_async(storage=storage, kind=kind, name=name, entry=entry, version=stored.version)
        return entry


async def delete_saved_recipe_async(
    *, kind: RegistryRecipeKind, name: str, expected_version: str | None, source: str | None = None
) -> bool:
    """
    Delete a saved recipe without touching the registry, such as one whose entry couldn't be restored.

    Args:
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's name.
        expected_version (str | None): The recipe's version as read, or None for a file that couldn't be read.
        source (str | None): Local directory or Azure Blob URI holding the saved entries. Defaults to
            ``registry_recipes`` under the PyRIT configuration directory.

    Returns:
        bool: Whether a recipe had the name and was deleted.

    Raises:
        RegistryEntryChangedError: If the recipe isn't the version read.
        RegistryEntryInUseError: If another saved recipe names it.
        SavedEntryStorageError: If saved entries can't be read, or the recipe can't be deleted.
    """
    storage = RegistryRecipeStorage(kind=kind, source=source)
    async with hold_saved_entry_lock_async():
        stored = await _read_async(storage=storage, kind=kind, name=name)
        if stored is None:
            return False
        if stored.version != expected_version:
            raise RegistryEntryChangedError(_changed_message(kind=kind, name=name))
        await _refuse_named_async(kind=kind, name=name, source=source)
        await _delete_or_put_back_async(storage=storage, kind=kind, name=name, entry=None, version=stored.version)
        return True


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
            "Saved %s '%s' couldn't be read from %s (%s).", _singular(kind), name, storage.display_source, error.reason
        )
        raise SavedEntryStorageError(f"Saved {kind.value} can't be read right now.") from error


async def _delete_or_put_back_async(
    *,
    storage: RegistryRecipeStorage,
    kind: RegistryRecipeKind,
    name: str,
    entry: RegistryEntry[Any] | None,
    version: str | None,
) -> None:
    """
    Delete a recipe if it's still the version read, registering its removed entry again if it can't be deleted.

    Raises:
        RegistryEntryChangedError: If the recipe changed since it was read.
        SavedEntryStorageError: If the recipe can't be deleted.
    """
    try:
        await asyncio.to_thread(storage.delete_recipe, name, expected_version=version)
    except DocumentConflictError as error:
        _put_back(kind=kind, entry=entry)
        raise RegistryEntryChangedError(_changed_message(kind=kind, name=name)) from error
    except DocumentStorageUnavailableError as error:
        _put_back(kind=kind, entry=entry)
        logger.error(
            "Saved %s '%s' couldn't be deleted from %s (%s).",
            _singular(kind),
            name,
            storage.display_source,
            error.reason,
        )
        raise SavedEntryStorageError(f"Saved {kind.value} can't be deleted right now.") from error


async def _refuse_named_async(*, kind: RegistryRecipeKind, name: str, source: str | None) -> None:
    """
    Refuse to delete an entry that another saved recipe names, since restoring that recipe would read it.

    Raises:
        RegistryEntryInUseError: If another saved recipe names it.
        SavedEntryStorageError: If storage can't be read.
    """
    ref = SavedEntryRef(kind=kind, name=name)
    restorer = RegistryRecipeRestorer(source=source)

    def scan() -> list[str]:
        users = []
        for other_kind in RegistryRecipeKind:
            listing = RegistryRecipeStorage(kind=other_kind, source=source).list_recipes()
            for other_name, other in sorted(listing.recipes.items()):
                if (other_kind, other_name) == (kind, name):
                    continue
                if ref in restorer.recipe_references(kind=other_kind, recipe=other.recipe):
                    users.append(f"saved {_singular(other_kind)} '{other_name}'")
        return users

    try:
        users = await asyncio.to_thread(scan)
    except DocumentStorageUnavailableError as error:
        logger.error("Saved entries couldn't be read to check what uses '%s' (%s).", name, error.reason)
        raise SavedEntryStorageError("Saved entries can't be read right now.") from error
    if users:
        raise RegistryEntryInUseError(_in_use_message(kind=kind, name=name, users=users))


def _holders(*, kind: RegistryRecipeKind, entry: RegistryEntry[Any]) -> list[str]:
    """
    List the registered entries that hold this one, whatever their origin.

    An entry holds another when that one appears in its configuration, such as a converter's target or a
    technique's adversarial target. An entry with the same configuration counts too, since the two can't be told
    apart.

    Returns:
        list[str]: Each holder described as, for example, "temporary converter 'tone'".
    """
    if kind is RegistryRecipeKind.TECHNIQUES:
        return []
    held_hash = entry.instance.get_identifier().hash
    holders = []
    for other_kind in RegistryRecipeKind:
        # Another user's private entry holds it too, but its name isn't shown.
        for other in _registry_for_kind(other_kind).instances.get_all_instances_of_every_owner():
            if (other_kind, other.name) == (kind, entry.name):
                continue
            if held_hash in _held_hashes(other.instance):
                if is_visible_to_caller(other):
                    origin = _ORIGIN_WORDS[registry_entry_origin(other.metadata)]
                    holders.append(f"{origin} {_singular(other_kind)} '{other.name}'")
                else:
                    holders.append(f"another user's private {_singular(other_kind)}")
    return holders


def _refuse_held(*, kind: RegistryRecipeKind, entry: RegistryEntry[Any]) -> None:
    """
    Refuse to remove an entry that a registered entry holds.

    Raises:
        RegistryEntryInUseError: If a registered entry holds it.
    """
    holders = _holders(kind=kind, entry=entry)
    if holders:
        raise RegistryEntryInUseError(_in_use_message(kind=kind, name=entry.name, users=holders))


def _held_hashes(instance: object) -> set[str]:
    """
    Collect the identifier hashes of the components a registered entry holds.

    Returns:
        set[str]: The hashes of its children for a target, converter, or scorer, and of the components in its
            settings for a technique.
    """
    # A technique's identifier doesn't list the components it holds, so its settings are walked instead.
    get_settings = getattr(instance, "get_effective_settings", None)
    if callable(get_settings):
        return _hashes_in(get_settings(), depth=0)
    if isinstance(instance, Identifiable):
        return _child_hashes(instance.get_identifier())
    return set()


def _hashes_in(value: object, *, depth: int) -> set[str]:
    """
    Collect the identifier hashes of the components in a technique's settings.

    Returns:
        set[str]: The hashes of each component found and of its children.
    """
    if isinstance(value, Identifiable):
        identifier = value.get_identifier()
        return {identifier.hash, *_child_hashes(identifier)}
    if depth >= _MAX_SETTINGS_DEPTH:
        return set()
    if isinstance(value, Mapping):
        items: list[object] = list(value.values())
    elif isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        items = [getattr(value, field.name) for field in dataclasses.fields(value)]
    else:
        return set()
    hashes: set[str] = set()
    for item in items:
        hashes |= _hashes_in(item, depth=depth + 1)
    return hashes


def _child_hashes(identifier: ComponentIdentifier) -> set[str]:
    """
    Collect the hashes of every component below an identifier.

    Returns:
        set[str]: The descendants' hashes.
    """
    hashes: set[str] = set()
    for child in identifier.children.values():
        for item in child if isinstance(child, list) else [child]:
            hashes.add(item.hash)
            hashes |= _child_hashes(item)
    return hashes


def _put_back(*, kind: RegistryRecipeKind, entry: RegistryEntry[Any] | None) -> None:
    """Register an entry again after its recipe couldn't be deleted."""
    if entry is not None:
        _registry_for_kind(kind).instances.register(
            entry.instance, name=entry.name, tags=entry.tags, metadata=entry.metadata
        )


def _singular(kind: RegistryRecipeKind) -> str:
    return kind.value.removesuffix("s")


def _changed_message(*, kind: RegistryRecipeKind, name: str) -> str:
    return f"{_singular(kind).capitalize()} '{name}' changed since it was read. Look at it again before deleting it."


def _in_use_message(*, kind: RegistryRecipeKind, name: str, users: list[str]) -> str:
    them = "it" if len(users) == 1 else "them"
    message = f"{_singular(kind).capitalize()} '{name}' is used by {', '.join(users)}. Delete or change {them} first."
    if any(user.startswith("temporary ") for user in users):
        message += " A temporary entry is gone after the backend restarts or is reinitialized."
    return message
