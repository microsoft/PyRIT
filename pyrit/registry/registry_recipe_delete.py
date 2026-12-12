# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Delete registered targets, converters, scorers, and techniques, and the recipes they were saved in.

Deleting takes ``hold_saved_entry_lock_async``, as saving does, so a delete can't miss a save that names the entry it
deletes. An entry that another saved recipe names isn't deleted. Removing an entry only removes its name: work and
entries that already resolved its object keep using it.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from pyrit.models.catalog import RegistryEntryOrigin, RegistryRecipeKind, RestoreFailure, SavedEntryRef, StoredRecipe
from pyrit.registry.file_document_storage import DocumentConflictError, DocumentStorageUnavailableError
from pyrit.registry.instance_registry import registry_entry_origin
from pyrit.registry.registry_recipe_restore import RegistryRecipeRestorer
from pyrit.registry.registry_recipe_save import (
    SavedEntryStorageError,
    _log_failure,
    _registry_for_kind,
    hold_saved_entry_lock_async,
)
from pyrit.registry.registry_recipe_storage import RegistryRecipeStorage

if TYPE_CHECKING:
    from pyrit.registry.instance_registry import RegistryEntry

logger = logging.getLogger(__name__)


class RegistryEntryInUseError(Exception):
    """An entry isn't deleted, since another saved recipe names it."""


class RegistryEntryChangedError(Exception):
    """An entry, or the recipe it was saved in, changed since the caller read it."""


async def delete_registry_entry_async(
    *,
    kind: RegistryRecipeKind,
    name: str,
    expected_hash: str | None = None,
    source: str | None = None,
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

    Returns:
        RegistryEntry[Any] | None: The removed entry, or None if no entry the caller can see has the name. Work and
            entries that resolved its object before it was removed keep using it.

    Raises:
        RegistryEntryChangedError: If the entry isn't the one the caller read, or its saved recipe changed.
        RegistryEntryInUseError: If another saved recipe names the entry.
        SavedEntryStorageError: If saved entries can't be read, or the recipe can't be deleted.
    """
    instances = _registry_for_kind(kind).instances
    async with hold_saved_entry_lock_async():
        entry = instances.get_entry(name)
        if entry is None:
            return None
        if expected_hash is not None and entry.instance.get_identifier().hash != expected_hash:
            raise RegistryEntryChangedError(_changed_message(kind=kind, name=name))
        origin = registry_entry_origin(entry.metadata)
        # Saving refuses a recipe that names a Temporary entry, so no saved recipe can name one.
        if origin is not RegistryEntryOrigin.TEMPORARY:
            await _refuse_named_async(kind=kind, name=name, source=source)
        storage = RegistryRecipeStorage(kind=kind, source=source)
        stored = None
        if origin is RegistryEntryOrigin.SAVED:
            stored = await _read_async(storage=storage, kind=kind, name=name)
        if instances.unregister(name, expected_entry=entry) is None:
            raise RegistryEntryChangedError(_changed_message(kind=kind, name=name))
        if origin is RegistryEntryOrigin.CONFIGURATION:
            instances.reserve_for_startup_entry(name)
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


def _put_back(*, kind: RegistryRecipeKind, entry: RegistryEntry[Any] | None) -> None:
    """
    Register a removed saved entry again, after its recipe couldn't be deleted or replaced.

    Creating an entry that isn't saved doesn't take the saved entry lock, so another entry can take the name while
    storage is written. The caller still reports why the recipe wasn't deleted or replaced, and the saved entry comes
    back from its recipe at the next start or configuration apply.
    """
    if entry is None:
        return
    try:
        _registry_for_kind(kind).instances.register(
            entry.instance, name=entry.name, tags=entry.tags, metadata=entry.metadata
        )
    except Exception as error:
        _log_failure(
            summary=f"Saved {_singular(kind)} '{entry.name}' couldn't be registered again, so it comes back from its "
            "saved file at the next start or configuration apply.",
            cause=error,
        )


def _singular(kind: RegistryRecipeKind) -> str:
    return kind.value.removesuffix("s")


def _changed_message(*, kind: RegistryRecipeKind, name: str) -> str:
    return f"{_singular(kind).capitalize()} '{name}' changed since it was read. Look at it again before deleting it."


def _in_use_message(*, kind: RegistryRecipeKind, name: str, users: list[str]) -> str:
    them = "it" if len(users) == 1 else "them"
    return f"{_singular(kind).capitalize()} '{name}' is used by {', '.join(users)}. Delete or change {them} first."
