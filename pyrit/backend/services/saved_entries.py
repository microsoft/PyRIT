# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Address the saved file of an entry that couldn't be restored, which only the runtime's list of failures names.

Reading, fixing, and deleting such a file all refuse a name the list doesn't have. Delete an entry that was restored
through ``pyrit.registry.delete_registry_entry_async``, as each kind's route does.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyrit.models.catalog import RegistryRecipeKind, SavedEntryRef
from pyrit.registry import RegistryEntryChangedError, delete_saved_recipe_async

if TYPE_CHECKING:
    from pyrit.backend.services.runtime_lifecycle import RuntimeLifecycle


class UnlistedSavedEntryError(LookupError):
    """The runtime doesn't list a saved entry as failed to restore, so only its kind's routes address it."""


def require_listed_restore_failure(
    *, runtime: RuntimeLifecycle | None, kind: RegistryRecipeKind, name: str
) -> RuntimeLifecycle:
    """
    Refuse an entry the runtime doesn't list as failed to restore, as reading, fixing, and deleting its file all do.

    Args:
        runtime (RuntimeLifecycle | None): The runtime whose list of entries that failed to restore should name it.
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's name.

    Returns:
        RuntimeLifecycle: The runtime that lists it.

    Raises:
        UnlistedSavedEntryError: If no runtime lists it.
    """
    if runtime is not None and any(
        (failure.kind, failure.name) == (kind, name) for failure in runtime.restore_failures
    ):
        return runtime
    raise UnlistedSavedEntryError(
        f"No saved {kind.value.removesuffix('s')} named '{name}' is listed as failed to restore. Read, change, or "
        f"delete one that was restored through /api/{kind.value}/{name}."
    )


async def delete_unrestored_entry_async(
    *,
    kind: RegistryRecipeKind,
    name: str,
    expected_version: str | None,
    recipes_source: str | None,
    runtime: RuntimeLifecycle | None,
) -> None:
    """
    Delete the saved file of an entry the runtime lists as failed to restore, and stop listing it.

    A registered entry with the same name, such as a startup entry the file clashed with, stays. A listed file that's
    already gone is deleted as asked.

    Args:
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's name.
        expected_version (str | None): The file's version from the list, or None for a file that couldn't be read.
        recipes_source (str | None): Where saved entries are stored, or None for the default folder.
        runtime (RuntimeLifecycle | None): The runtime whose list of entries that failed to restore names it.

    Raises:
        UnlistedSavedEntryError: If the runtime doesn't list it.
        RegistryEntryChangedError: If the file isn't the version the list gave, which only an apply or a restart lists
            again.
        RegistryEntryInUseError: If another saved entry names it.
        SavedEntryStorageError: If saved entries can't be read or written.
    """
    runtime = require_listed_restore_failure(runtime=runtime, kind=kind, name=name)
    try:
        await delete_saved_recipe_async(kind=kind, name=name, expected_version=expected_version, source=recipes_source)
    except RegistryEntryChangedError as error:
        raise RegistryEntryChangedError(
            f"Saved {kind.value.removesuffix('s')} '{name}' changed since PyRIT listed it. Reinitialize PyRIT or "
            "restart the backend to list it again."
        ) from error
    runtime.forget_restore_failure(SavedEntryRef(kind=kind, name=name))
