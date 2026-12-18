# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Read saved targets, converters, scorers, and techniques, and check one can be changed.

A change is a save with the version of the recipe it read: ``save_then_register_async`` with ``expected_version``,
which checks the version again under the lock saving takes, after the changed entry is built.
"""

from __future__ import annotations

import asyncio

from pyrit.models.catalog import RegistryEntryOrigin, RegistryRecipeKind, RestoreFailure, StoredRecipe
from pyrit.registry.instance_registry import registry_entry_origin
from pyrit.registry.registry_recipe_restore import RecipeRejectedError, RegistryRecipeRestorer
from pyrit.registry.registry_recipe_rules import SavedEntryRefusedError
from pyrit.registry.registry_recipe_save import (
    RegistryEntryChangedError,
    SavedEntryConflictError,
    SavedEntryUnusableError,
    _edit_changed_message,
    _read_async,
    _registry_for_kind,
)
from pyrit.registry.registry_recipe_storage import RegistryRecipeStorage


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
    if running_only:
        entry = _registry_for_kind(kind).instances.get_entry(name)
        if entry is None or registry_entry_origin(entry.metadata) is not RegistryEntryOrigin.SAVED:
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
) -> bool:
    """
    Check that a saved entry can be changed, before an edit builds its new settings.

    This refuses what saving with ``expected_version`` would, as far as it can tell before the build. Saving checks
    again under ``hold_saved_entry_lock_async``, which this doesn't hold, since building can be slow.

    Args:
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's name.
        expected_version (str): The recipe's version as the caller read it.
        source (str | None): Local directory or Azure Blob URI holding the saved entries. Defaults to
            ``registry_recipes`` under the PyRIT configuration directory.
        running_only (bool): Whether only a running saved entry the caller can see can be changed, as on each kind's
            route. Defaults to False.

    Returns:
        bool: Whether a saved recipe of the kind has the name, or with ``running_only``, a running saved entry the
            caller can see does.

    Raises:
        SavedEntryConflictError: With ``running_only``, if the running entry with the name isn't a saved one.
        SavedEntryUnusableError: If the saved recipe can't be read, isn't a valid entry, or was saved by a newer PyRIT.
        RegistryEntryChangedError: If the saved recipe isn't the version the caller read.
        SavedEntryStorageError: If saved entries can't be read.
    """
    singular = kind.value.removesuffix("s")
    if running_only:
        entry = _registry_for_kind(kind).instances.get_entry(name)
        if entry is None:
            return False
        if registry_entry_origin(entry.metadata) is not RegistryEntryOrigin.SAVED:
            raise SavedEntryConflictError(
                f"{singular.capitalize()} '{name}' isn't a saved {singular}, so it can't be changed this way.",
                field=None,
            )
    stored = await _read_async(storage=RegistryRecipeStorage(kind=kind, source=source), kind=kind, name=name)
    if stored is None:
        return False
    if isinstance(stored, RestoreFailure):
        raise SavedEntryUnusableError(name=name, failure=stored)
    if stored.version != expected_version:
        raise RegistryEntryChangedError(_edit_changed_message(singular=singular, name=name))
    return True
