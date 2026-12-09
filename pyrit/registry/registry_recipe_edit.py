# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Change saved targets, converters, scorers, and techniques.

An edit holds ``hold_saved_entry_lock_async`` from reading a saved recipe until the rebuilt entry has replaced it, so
it takes turns with saving, other edits, and deleting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pyrit.models.catalog import RegistryEntryOrigin, RegistryRecipeKind, RestoreFailure, StoredRecipe
from pyrit.registry.instance_registry import registry_entry_origin
from pyrit.registry.registry_recipe_delete import RegistryEntryChangedError, _holders, _put_back, _read_async
from pyrit.registry.registry_recipe_save import SavedEntryReplacement, _registry_for_kind, hold_saved_entry_lock_async
from pyrit.registry.registry_recipe_storage import RegistryRecipeStorage

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from pyrit.registry.instance_registry import RegistryEntry


class SavedEntryUnusableError(Exception):
    """A saved recipe can't be read or isn't a valid entry, so it can't be changed."""


@dataclass(frozen=True)
class SavedEntryEdit:
    """
    What an edit of a saved entry replaced.

    Attributes:
        previous (RegistryEntry[Any] | None): The running entry the edit replaced, whose object the caller now owns,
            or None if the entry hadn't been restored.
        saved (StoredRecipe | RestoreFailure | None): The saved recipe after the edit.
        still_using_old (list[str]): Registered entries that hold the replaced object and keep it until the next
            apply or restart, each described as, for example, "temporary converter 'tone'".
    """

    previous: RegistryEntry[Any] | None
    saved: StoredRecipe | RestoreFailure | None
    still_using_old: list[str] = field(default_factory=list)


async def read_saved_recipe_async(
    *, kind: RegistryRecipeKind, name: str, source: str | None = None
) -> StoredRecipe | RestoreFailure | None:
    """
    Read a saved recipe, or why it can't be used.

    Args:
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's name.
        source (str | None): Local directory or Azure Blob URI holding the saved entries. Defaults to
            ``registry_recipes`` under the PyRIT configuration directory.

    Returns:
        StoredRecipe | RestoreFailure | None: The recipe and its version, why it can't be used, or None if no saved
            recipe of the kind has the name.

    Raises:
        SavedEntryStorageError: If saved entries can't be read.
    """
    return await _read_async(storage=RegistryRecipeStorage(kind=kind, source=source), kind=kind, name=name)


async def edit_saved_entry_async(
    *,
    kind: RegistryRecipeKind,
    name: str,
    expected_version: str,
    rebuild_async: Callable[[SavedEntryReplacement], Awaitable[None]],
    source: str | None = None,
) -> SavedEntryEdit | None:
    """
    Change a saved entry by rebuilding it, so its recipe and its running entry are replaced together.

    The running entry is removed while ``rebuild_async`` builds the changed one from the recipe it replaces and saves
    it through ``save_then_register_async`` with the ``SavedEntryReplacement`` it's given, and is registered again if
    that fails. An entry that hadn't been restored, such as one that failed to, is only saved, and the next apply or
    start restores it. Registered entries that hold the old entry keep it until the next apply or restart.

    Args:
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's name.
        expected_version (str): The recipe's version as the caller read it, so a recipe that changed since isn't
            overwritten.
        rebuild_async (Callable[[SavedEntryReplacement], Awaitable[None]]): Builds the changed entry from the
            replacement's ``previous`` recipe and saves it with ``replacing`` set to that replacement.
        source (str | None): Local directory or Azure Blob URI holding the saved entries. Defaults to
            ``registry_recipes`` under the PyRIT configuration directory.

    Returns:
        SavedEntryEdit | None: What the edit replaced, or None if no saved recipe of the kind has the name.

    Raises:
        RegistryEntryChangedError: If the recipe isn't the version the caller read.
        SavedEntryUnusableError: If the recipe can't be read or isn't a valid entry.
        SavedEntryStorageError: If saved entries can't be read.
    """
    singular = kind.value.removesuffix("s")
    storage = RegistryRecipeStorage(kind=kind, source=source)
    instances = _registry_for_kind(kind).instances
    async with hold_saved_entry_lock_async():
        stored = await _read_async(storage=storage, kind=kind, name=name)
        if stored is None:
            return None
        if not isinstance(stored, StoredRecipe):
            raise SavedEntryUnusableError(
                f"Saved {singular} '{name}' can't be read or isn't a valid entry, so it can't be changed. "
                "Delete it, then save it again."
            )
        if stored.version != expected_version:
            raise RegistryEntryChangedError(
                f"Saved {singular} '{name}' changed since it was read. Look at it again before changing it."
            )
        entry = instances.get_entry(name)
        if entry is not None and registry_entry_origin(entry.metadata) is not RegistryEntryOrigin.SAVED:
            entry = None
        if entry is not None:
            instances.unregister(name, expected_entry=entry)
        try:
            await rebuild_async(
                SavedEntryReplacement(version=stored.version, previous=stored.recipe, running=entry is not None)
            )
        except BaseException:
            # A cancelled edit finishes saving before it stops, so the rebuilt entry may hold the name by now.
            if instances.get_entry(name) is None:
                _put_back(kind=kind, entry=entry)
            raise
        # Listed after the rebuild, since a request that finished during it may have registered an entry that holds
        # the old one.
        holders = _holders(kind=kind, entry=entry) if entry is not None else []
        saved = await _read_async(storage=storage, kind=kind, name=name)
    return SavedEntryEdit(previous=entry, saved=saved, still_using_old=holders)
