# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Read and change saved registry entries through the API that creates them.

An edit turns the changed recipe into the create request restore would build it from, so it passes every check a new
entry does and is built as the next restore builds it. The registry library replaces the saved recipe and the running
entry together, and work that resolved the old entry keeps it. A restored entry is read and changed through its
kind's route by anyone signed in, as anyone can save one; a file the runtime lists as failed to restore is read and
changed by an administrator through the saved-entries route, which only saves it.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from pyrit.backend.models.saved_entries import SavedEntryResponse, SavedEntryUpdateResponse, UpdateSavedEntryRequest
from pyrit.backend.services.saved_entry_restore import (
    build_unregistered_entry_async,
    create_entry_async,
    create_request,
)
from pyrit.models.catalog import RegistryRecipeKind, RestoreFailure, SavedEntryRef, StoredRecipe, TechniqueRecipe
from pyrit.registry import (
    SavedEntryEditError,
    SavedEntryReplacement,
    edit_saved_entry_async,
    read_saved_recipe_async,
)
from pyrit.registry.registry_recipe_restore import RecipeRejectedError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.models.catalog import ComponentRecipe, ServerCredential


class SavedEntryNotFoundError(LookupError):
    """No saved entry of the kind has the name."""


async def get_saved_entry_async(
    *, kind: RegistryRecipeKind, name: str, recipes_source: str | None, running_only: bool = False
) -> SavedEntryResponse:
    """
    Describe a saved entry's file: its version, why it can't be used if it can't, and what it saves.

    A file that holds a credential, or whose class can't be found so it can't be checked for one, is described only by
    its version and problem, so its settings are never shown.

    Args:
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's name.
        recipes_source (str | None): Where saved entries are stored, or None for the default folder.
        running_only (bool): Whether to describe only a running saved entry the caller can see, as each kind's route
            does. Defaults to False.

    Returns:
        SavedEntryResponse: The file's description.

    Raises:
        SavedEntryNotFoundError: If no saved entry of the kind has the name, or with ``running_only``, none that the
            caller can see is running.
        SavedEntryStorageError: If storage can't be read.
    """
    stored = await read_saved_recipe_async(kind=kind, name=name, source=recipes_source, running_only=running_only)
    if stored is None:
        raise SavedEntryNotFoundError(f"No saved {_singular(kind)} is named '{name}'.")
    return _describe(kind=kind, name=name, stored=stored)


async def update_saved_entry_async(
    *,
    kind: RegistryRecipeKind,
    name: str,
    request: UpdateSavedEntryRequest,
    recipes_source: str | None,
    is_admin: bool,
    server_credentials: Sequence[ServerCredential],
    upload_directory: str | None = None,
    running_only: bool = False,
) -> SavedEntryUpdateResponse:
    """
    Replace a saved entry's recipe, rebuilding the entry through the API that creates one.

    The recipe replaces the one the caller read; a recipe that leaves out who saved the entry keeps who did. The
    running entry stays registered until the rebuilt one replaces it, and work and entries that resolved the old entry
    keep it until the next apply or restart. An entry that isn't running, such as one that failed to restore, is only
    saved; the next apply or restart restores it. The name, the class or attack type, the converter a copy copies, and
    who saved it stay the same.

    Args:
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's name.
        request (UpdateSavedEntryRequest): The version the caller read and the new recipe.
        recipes_source (str | None): Where saved entries are stored, or None for the default folder.
        is_admin (bool): Whether the caller is an administrator, which some settings take, as for a new entry.
        server_credentials (Sequence[ServerCredential]): The server credentials an administrator lets targets use,
            as for a new target.
        upload_directory (str | None): The folder this server lets targets upload files from, or None. Defaults to
            None.
        running_only (bool): Whether to change only a running saved entry the caller can see, as each kind's route
            does. Defaults to False.

    Returns:
        SavedEntryUpdateResponse: The recipe as written, with its new version, and whether the entry was running.

    Raises:
        SavedEntryNotFoundError: If no saved entry of the kind has the name, or with ``running_only``, none that the
            caller can see is running.
        RegistryEntryChangedError: If the file changed since it was read, including while the edit replaced it.
        SavedEntryUnusableError: If the file can't be read, isn't a valid entry, or was saved by a newer PyRIT.
        SavedEntryEditError: If the recipe isn't one of the kind, or changes the class or attack type, the converter a
            copy copies, or who saved the entry.
        NotSaveableError: If the new settings can't be saved, as for a new entry.
        SavedEntryConflictError: If the new settings conflict with another entry, as for a new entry; with
            ``running_only``, the entry isn't saved; the entries the recipe names would lead back to it; or a saved
            entry that names it couldn't be built with them.
        SavedEntryStorageError: If storage can't be read or written.
        PermissionError: If the new settings need an administrator, as for a new entry.
        ValueError: If the new settings aren't valid, as for a new entry, or the converter a saved copy copies isn't
            registered.
    """
    if (kind is RegistryRecipeKind.TECHNIQUES) != isinstance(request.recipe, TechniqueRecipe):
        raise SavedEntryEditError(
            f"A saved {_singular(kind)}'s recipe needs "
            + ("a type." if kind is RegistryRecipeKind.TECHNIQUES else "a class_module and a class_name.")
        )
    edit = await edit_saved_entry_async(
        kind=kind,
        name=name,
        expected_version=request.expected_version,
        rebuild_async=partial(
            _rebuild_async,
            kind=kind,
            name=name,
            recipe=request.recipe,
            is_admin=is_admin,
            recipes_source=recipes_source,
            server_credentials=server_credentials,
            upload_directory=upload_directory,
        ),
        source=recipes_source,
        running_only=running_only,
        build_unregistered=partial(
            build_unregistered_entry_async, upload_directory=upload_directory, server_credentials=server_credentials
        ),
    )
    if edit is None:
        raise SavedEntryNotFoundError(f"No saved {_singular(kind)} is named '{name}'.")
    return SavedEntryUpdateResponse(
        **_describe(kind=kind, name=name, stored=edit.saved).model_dump(), running=edit.previous is not None
    )


def _describe(*, kind: RegistryRecipeKind, name: str, stored: StoredRecipe | RestoreFailure) -> SavedEntryResponse:
    """
    Describe a saved entry's file.

    Returns:
        SavedEntryResponse: Its version and problem, and what it saves when it can be used.
    """
    if isinstance(stored, RestoreFailure):
        return SavedEntryResponse(kind=kind, name=name, version=stored.version, problem=stored.reason)
    return SavedEntryResponse(kind=kind, name=name, version=stored.version, recipe=stored.recipe)


async def _rebuild_async(
    replacing: SavedEntryReplacement,
    *,
    kind: RegistryRecipeKind,
    name: str,
    recipe: ComponentRecipe | TechniqueRecipe,
    is_admin: bool,
    recipes_source: str | None,
    server_credentials: Sequence[ServerCredential],
    upload_directory: str | None,
) -> None:
    """
    Build an edited entry from its new recipe with restore's mapping and the caller's rights, and save it in place of
    the recipe it replaces, as ``edit_saved_entry_async`` asks.

    Raises:
        ValueError: If the recipe doesn't make a valid create request, such as a copy of a converter that isn't
            registered.
    """
    # A recipe that leaves out who saved the entry keeps who did; the library refuses a different one.
    if recipe.owner is None:
        recipe = recipe.model_copy(update={"owner": replacing.previous.owner})
    stored = StoredRecipe(ref=SavedEntryRef(kind=kind, name=name), recipe=recipe, version=replacing.version)
    try:
        request = create_request(stored, persist=True)
    except RecipeRejectedError as error:
        raise ValueError(str(error)) from error
    await create_entry_async(
        request,
        upload_directory=upload_directory,
        is_admin=is_admin,
        server_credentials=server_credentials,
        owner=recipe.owner,
        recipes_source=recipes_source,
        replacing=replacing,
    )


def _singular(kind: RegistryRecipeKind) -> str:
    return kind.value.removesuffix("s")
