# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Change saved targets, converters, scorers, and techniques.

An edit holds ``hold_saved_entry_lock_async`` from reading a saved recipe until the rebuilt entry has replaced it, so
it takes turns with saving, other edits, and deleting.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pyrit.models.catalog import (
    RegistryEntryOrigin,
    RegistryRecipeKind,
    RestoreFailure,
    RestoreFailureReason,
    StoredRecipe,
)
from pyrit.registry.instance_registry import registry_entry_origin
from pyrit.registry.registry_recipe_delete import _read_async
from pyrit.registry.registry_recipe_restore import RecipeRejectedError, RegistryRecipeRestorer
from pyrit.registry.registry_recipe_rules import SavedEntryRefusedError
from pyrit.registry.registry_recipe_save import (
    RegistryEntryChangedError,
    SavedEntryConflictError,
    SavedEntryReplacement,
    _registry_for_kind,
    hold_saved_entry_lock_async,
)
from pyrit.registry.registry_recipe_storage import RegistryRecipeStorage

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from contextlib import AbstractAsyncContextManager

    from pyrit.registry.instance_registry import RegistryEntry, SupportsIdentifier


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


@dataclass(frozen=True)
class SavedEntryEdit:
    """
    What an edit of a saved entry replaced and wrote.

    Attributes:
        previous (RegistryEntry[Any] | None): The running entry the edit replaced, or None if the entry hadn't been
            restored. Work and entries that resolved its object before the edit keep using it until the next apply or
            restart.
        saved (StoredRecipe): The recipe the edit wrote, with its new version.
    """

    previous: RegistryEntry[Any] | None
    saved: StoredRecipe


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


async def edit_saved_entry_async(
    *,
    kind: RegistryRecipeKind,
    name: str,
    expected_version: str,
    rebuild_async: Callable[[SavedEntryReplacement], Awaitable[object]],
    source: str | None = None,
    running_only: bool = False,
    build_unregistered: Callable[[StoredRecipe], AbstractAsyncContextManager[SupportsIdentifier]] | None = None,
) -> SavedEntryEdit | None:
    """
    Change a saved entry by rebuilding it, so its recipe and its running entry are replaced together.

    ``rebuild_async`` builds the changed entry and saves it through ``save_then_register_async`` with the
    ``SavedEntryReplacement`` it's given. The running entry stays registered meanwhile, so lookups keep finding it,
    and the rebuilt one replaces it in one step once its recipe is written. An entry that isn't running, such as one
    that failed to restore, is only saved, and the next apply or start restores it. Work and entries that resolved
    the old entry keep it until the next apply or restart.

    Args:
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's name.
        expected_version (str): The recipe's version as the caller read it, so a recipe that changed since isn't
            overwritten.
        rebuild_async (Callable[[SavedEntryReplacement], Awaitable[object]]): Builds the changed entry and saves it
            with ``replacing`` set to the replacement it's given.
        source (str | None): Local directory or Azure Blob URI holding the saved entries. Defaults to
            ``registry_recipes`` under the PyRIT configuration directory.
        running_only (bool): Whether to change only a running saved entry, as each kind's route does, so a name
            with no running entry is treated as unknown. Defaults to False.
        build_unregistered (Callable[[StoredRecipe], AbstractAsyncContextManager[SupportsIdentifier]] | None): Builds
            a saved entry as restore does without registering it, so the saved entries that name a running edited one
            are checked against its new settings. Defaults to None, which skips that check.

    Returns:
        SavedEntryEdit | None: What the edit replaced and wrote, or None if no saved recipe of the kind has the name,
            or with ``running_only``, no entry the caller can see does.

    Raises:
        RegistryEntryChangedError: If the recipe isn't the version the caller read, or changed before it was replaced.
        SavedEntryUnusableError: If the recipe can't be read, isn't a valid entry, or was saved by a newer PyRIT.
        SavedEntryConflictError: With ``running_only``, if the entry with the name isn't a saved one.
        SavedEntryStorageError: If saved entries can't be read.
        RuntimeError: If ``rebuild_async`` returns without saving the changed entry.
    """
    singular = kind.value.removesuffix("s")
    storage = RegistryRecipeStorage(kind=kind, source=source)
    instances = _registry_for_kind(kind).instances
    async with hold_saved_entry_lock_async():
        entry = instances.get_entry(name)
        if entry is not None and registry_entry_origin(entry.metadata) is not RegistryEntryOrigin.SAVED:
            if running_only:
                raise SavedEntryConflictError(
                    f"{singular.capitalize()} '{name}' isn't a saved {singular}, so it can't be changed this way.",
                    field=None,
                )
            entry = None
        if running_only and entry is None:
            return None
        stored = await _read_async(storage=storage, kind=kind, name=name)
        if stored is None:
            return None
        if isinstance(stored, RestoreFailure):
            raise SavedEntryUnusableError(name=name, failure=stored)
        if stored.version != expected_version:
            raise RegistryEntryChangedError(
                f"Saved {singular} '{name}' changed since it was read. Look at it again before changing it."
            )
        replacing = SavedEntryReplacement(
            version=stored.version, previous=stored.recipe, entry=entry, build_unregistered=build_unregistered
        )
        await rebuild_async(replacing)
        if replacing.written is None:
            raise RuntimeError(f"Saved {singular} '{name}' was rebuilt without saving its recipe.")
    return SavedEntryEdit(previous=entry, saved=replacing.written)
