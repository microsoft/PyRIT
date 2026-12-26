# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Read and change saved registry entries through the API that creates them.

An edit turns the changed recipe into the create request restore would build it from, so it passes every check a new
entry does and is built as the next restore builds it. It's saved with the version the caller read, and the registry
library replaces the saved recipe and the running entry together; work that resolved the old entry keeps it. A restored
entry is read and changed through its kind's route by anyone signed in, as anyone can save one; a file the runtime
lists as failed to restore is read and changed by an administrator through the saved-entries route, which only saves
it.
"""

from __future__ import annotations

from decimal import Decimal
from itertools import zip_longest
from math import isinf
from typing import TYPE_CHECKING

from pydantic import JsonValue, ValidationError

from pyrit.backend.models.saved_entries import SavedEntryResponse, SavedEntryUpdateResponse, UpdateSavedEntryRequest
from pyrit.backend.services.saved_entry_restore import create_request, save_entry_async
from pyrit.models.catalog import RegistryRecipeKind, RestoreFailure, SavedEntryRef, StoredRecipe
from pyrit.registry import SavedEntryEditError, check_saved_entry_changeable_async, read_saved_recipe_async
from pyrit.registry.registry_recipe_restore import RecipeRejectedError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.models.catalog import ServerCredential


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
    require_same_identity: bool = False,
) -> SavedEntryUpdateResponse:
    """
    Replace a saved entry's recipe, rebuilding the entry through the API that creates one.

    The recipe replaces the one the caller read; a recipe that leaves out who saved the entry keeps who did. The
    running entry stays registered until the rebuilt one replaces it, and work and entries that resolved the old entry
    keep it until the next apply or restart. An entry that isn't running, such as one that failed to restore, is only
    saved; the next apply or restart restores it. The name, the class or attack type, the converter a copy copies, and
    who saved it stay the same. With ``running_only``, a target is first sent one test request, as a new target is,
    since it replaces the running one; an entry that's only saved isn't, as restore doesn't check one.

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
        require_same_identity (bool): Whether to refuse settings that would change a running target's identity,
            before anything is saved or a test request is sent. Defaults to False.

    Returns:
        SavedEntryUpdateResponse: The recipe as written, with its new version, and whether the entry was running.

    Raises:
        SavedEntryNotFoundError: If no saved entry of the kind has the name, or with ``running_only``, none that the
            caller can see is running.
        RegistryEntryChangedError: If the file changed since it was read, including while the new settings were built.
        SavedEntryUnusableError: If the file can't be read, isn't a valid entry, or was saved by a newer PyRIT.
        SavedEntryEditError: If the recipe isn't one of the kind or has a field only another kind has, or changes the
            class or attack type, the converter a copy copies, or who saved the entry.
        NotSaveableError: If the new settings can't be saved, as for a new entry.
        SavedEntryConflictError: If the new settings conflict with another entry, as for a new entry; with
            ``running_only``, the entry isn't saved; the entries the recipe names would lead back to it; or a saved
            entry that names it couldn't be built with them.
        SavedEntryStorageError: If storage can't be read or written.
        TargetIdentityChangeError: With ``require_same_identity``, if the new settings would change the running
            target's identity.
        PermissionError: If the new settings need an administrator, as for a new entry.
        TargetUnhealthyError: With ``running_only``, if a test request shows the changed target can't be used. Nothing
            is saved or replaced.
        ValueError: If the new settings aren't valid, as for a new entry, or the converter a saved copy copies isn't
            registered.
    """
    try:
        changed = StoredRecipe(
            ref=SavedEntryRef(kind=kind, name=name), recipe=request.recipe, version=request.expected_version
        )
    except ValidationError as error:
        reason = str(error.errors()[0]["msg"]).removeprefix("Value error, ")
        raise SavedEntryEditError(f"{reason}.") from error
    saved = await check_saved_entry_changeable_async(
        kind=kind,
        name=name,
        expected_version=request.expected_version,
        source=recipes_source,
        running_only=running_only,
    )
    if saved is None:
        raise SavedEntryNotFoundError(f"No saved {_singular(kind)} is named '{name}'.")
    params = {
        key: _keep_saved_numbers(value, saved=saved.recipe.params.get(key))
        for key, value in changed.recipe.params.items()
    }
    changed = changed.model_copy(update={"recipe": changed.recipe.model_copy(update={"params": params})})
    try:
        entry_request = create_request(changed, persist=True)
    except RecipeRejectedError as error:
        raise ValueError(str(error)) from error
    written = await save_entry_async(
        entry_request,
        upload_directory=upload_directory,
        is_admin=is_admin,
        server_credentials=server_credentials,
        owner=request.recipe.owner,
        recipes_source=recipes_source,
        expected_version=request.expected_version,
        check_health=running_only,
        require_same_identity=require_same_identity,
    )
    return SavedEntryUpdateResponse(
        **_describe(kind=kind, name=name, stored=written.stored).model_dump(), running=written.running
    )


def _keep_saved_numbers(value: JsonValue, *, saved: JsonValue) -> JsonValue:
    """
    Keep the saved form of a number that a browser only wrote another way, also in a list or a structured setting.

    A browser holds every number as a double and writes its shortest decimal, so it sends 2.0 back as 2 and rounds a
    large whole number. Saving that would change a setting the user didn't, and 2 for 2.0 can give a target a different
    identity.

    Returns:
        JsonValue: The value, with the saved form of each number that is what a browser sends back for the saved one.
    """
    if isinstance(value, dict) and isinstance(saved, dict):
        return {key: _keep_saved_numbers(item, saved=saved.get(key)) for key, item in value.items()}
    if isinstance(value, list) and isinstance(saved, list):
        return [_keep_saved_numbers(item, saved=before) for item, before in zip_longest(value, saved[: len(value)])]
    if type(saved) in (int, float):  # a bool isn't a number here
        # From text, since float() refuses a whole number too large for a double. That one becomes infinity, which JSON
        # doesn't have, so a browser sends null for it.
        held = float(str(saved))
        if value is None:
            return saved if isinf(held) else None
        if type(value) in (int, float) and Decimal(str(value)) == Decimal(str(held)):
            return saved
    return value


def _describe(*, kind: RegistryRecipeKind, name: str, stored: StoredRecipe | RestoreFailure) -> SavedEntryResponse:
    """
    Describe a saved entry's file.

    Returns:
        SavedEntryResponse: Its version and problem, and what it saves when it can be used.
    """
    if isinstance(stored, RestoreFailure):
        return SavedEntryResponse(kind=kind, name=name, version=stored.version, problem=stored.reason)
    return SavedEntryResponse(kind=kind, name=name, version=stored.version, recipe=stored.recipe)


def _singular(kind: RegistryRecipeKind) -> str:
    return kind.value.removesuffix("s")
