# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
API rules for deleting registry entries that the registry library leaves to the API.

The library deletes an entry and the recipe it was saved in. The API waits for work that could use a saved entry,
releases a deleted entry's resources, and deletes a saved file that couldn't be restored only while the runtime lists
it.
"""

from __future__ import annotations

import asyncio
from functools import partial
from typing import TYPE_CHECKING, Any

from pyrit.backend.services.component_lifecycle import release_component_async
from pyrit.models.catalog import RegistryEntryOrigin, RegistryRecipeKind, SavedEntryRef
from pyrit.registry import (
    AttackTechniqueRegistry,
    ConverterRegistry,
    RegistryEntryInUseError,
    ScorerRegistry,
    TargetRegistry,
    delete_registry_entry_async,
    delete_saved_recipe_async,
)
from pyrit.registry.instance_registry import registry_entry_origin

if TYPE_CHECKING:
    from pyrit.backend.services.runtime_lifecycle import RuntimeLifecycle
    from pyrit.registry import RegistryEntry

# Requests such as a list refresh finish quickly, so deleting a saved entry waits briefly for them before it's refused.
_IDLE_WAIT_SECONDS = 2.0
_IDLE_CHECK_SECONDS = 0.05


async def delete_entry_async(
    *,
    kind: RegistryRecipeKind,
    name: str,
    expected_hash: str | None,
    recipes_source: str | None,
    runtime: RuntimeLifecycle | None,
) -> RegistryEntry[Any] | None:
    """
    Delete a registered entry of any origin, and its saved file if it was saved.

    A saved entry is removed only once no request, run, or send could be using it, and its resources are released
    unless another name still holds the same object. Any other entry is only removed from the registry, so work that
    holds it keeps it.

    Args:
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's registry name.
        expected_hash (str | None): The identifier hash the caller read, or None to delete whatever has the name.
        recipes_source (str | None): Where saved entries are stored, or None for the default folder.
        runtime (RuntimeLifecycle | None): The runtime, to check that no work could be using a saved entry.

    Returns:
        RegistryEntry[Any] | None: The removed entry, or None if no entry the caller can see has the name.

    Raises:
        RegistryEntryChangedError: If the entry isn't the one the caller read, or its saved file changed.
        RegistryEntryInUseError: If a saved entry names it, a registered entry holds it, or work could be using it.
        SavedEntryStorageError: If saved entries can't be read or written.
    """
    entry = await delete_registry_entry_async(
        kind=kind,
        name=name,
        expected_hash=expected_hash,
        source=recipes_source,
        wait_until_unused_async=partial(_wait_until_idle_async, kind=kind, runtime=runtime),
    )
    # Only a saved entry waited for work in progress, so only its resources are released.
    if (
        entry is not None
        and registry_entry_origin(entry.metadata) is RegistryEntryOrigin.SAVED
        and not _registered_anywhere(entry.instance)
    ):
        await release_component_async(entry.instance)
    return entry


async def delete_unrestored_entry_async(
    *,
    kind: RegistryRecipeKind,
    name: str,
    expected_version: str | None,
    recipes_source: str | None,
    runtime: RuntimeLifecycle | None,
) -> bool:
    """
    Delete the saved file of an entry the runtime lists as failed to restore, and stop listing it.

    A registered entry with the same name, such as a startup entry the file clashed with, stays.

    Args:
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's name.
        expected_version (str | None): The file's version from the list, or None for a file that couldn't be read.
        recipes_source (str | None): Where saved entries are stored, or None for the default folder.
        runtime (RuntimeLifecycle | None): The runtime whose list of entries that failed to restore names it.

    Returns:
        bool: Whether the runtime listed the entry and its file was deleted.

    Raises:
        RegistryEntryChangedError: If the file isn't the version the list gave.
        RegistryEntryInUseError: If another saved entry names it.
        SavedEntryStorageError: If saved entries can't be read or written.
    """
    if runtime is None or not any((failure.kind, failure.name) == (kind, name) for failure in runtime.restore_failures):
        return False
    deleted = await delete_saved_recipe_async(
        kind=kind, name=name, expected_version=expected_version, source=recipes_source
    )
    runtime.forget_restore_failure(SavedEntryRef(kind=kind, name=name))
    return deleted


async def _wait_until_idle_async(
    entry: RegistryEntry[Any], *, kind: RegistryRecipeKind, runtime: RuntimeLifecycle | None
) -> None:
    """
    Wait briefly for requests in flight to finish before a saved entry is removed.

    Nothing is awaited after the last check, so the entry can be removed before any other request starts.

    Raises:
        RegistryEntryInUseError: If a run, send, estimate, or another request could still be using the saved entry.
    """
    if runtime is None or registry_entry_origin(entry.metadata) is not RegistryEntryOrigin.SAVED:
        return
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _IDLE_WAIT_SECONDS
    while runtime.has_active_work():
        if loop.time() >= deadline:
            raise RegistryEntryInUseError(
                f"Saved {kind.value.removesuffix('s')} '{entry.name}' could be in use by a request, run, or send in "
                "progress. Try again when it finishes."
            )
        await asyncio.sleep(_IDLE_CHECK_SECONDS)


def _registered_anywhere(instance: object) -> bool:
    """
    Return whether an object is still registered under some name, so its resources must stay open.

    Returns:
        bool: Whether any registry holds the same object.
    """
    registries = (TargetRegistry, ConverterRegistry, ScorerRegistry, AttackTechniqueRegistry)
    return any(
        other.instance is instance
        for registry in registries
        for other in registry.get_registry_singleton().instances.get_all_instances_of_every_owner()
    )
