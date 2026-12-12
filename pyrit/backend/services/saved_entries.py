# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Delete the saved file of an entry that couldn't be restored, which only the runtime's list of failures names.

Delete an entry that was restored through ``pyrit.registry.delete_registry_entry_async``, as each kind's route does.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyrit.models.catalog import RegistryRecipeKind, SavedEntryRef
from pyrit.registry import RegistryEntryChangedError, delete_saved_recipe_async

if TYPE_CHECKING:
    from pyrit.backend.services.runtime_lifecycle import RuntimeLifecycle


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
        bool: Whether the runtime listed the entry, so its file is deleted now or was already gone.

    Raises:
        RegistryEntryChangedError: If the file isn't the version the list gave, which only an apply or a restart lists
            again.
        RegistryEntryInUseError: If another saved entry names it.
        SavedEntryStorageError: If saved entries can't be read or written.
    """
    if runtime is None or not any((failure.kind, failure.name) == (kind, name) for failure in runtime.restore_failures):
        return False
    try:
        await delete_saved_recipe_async(kind=kind, name=name, expected_version=expected_version, source=recipes_source)
    except RegistryEntryChangedError as error:
        raise RegistryEntryChangedError(
            f"Saved {kind.value.removesuffix('s')} '{name}' changed since PyRIT listed it. Reinitialize PyRIT or "
            "restart the backend to list it again."
        ) from error
    runtime.forget_restore_failure(SavedEntryRef(kind=kind, name=name))
    return True
