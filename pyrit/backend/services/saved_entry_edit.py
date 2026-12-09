# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Read and change saved registry entries through the API that creates them.

An edit rebuilds the entry through the API's create path, so it passes every check a new entry does. The registry
library replaces the saved recipe and the running entry together; the API releases the old entry's resources once
nothing could be using it. Saved entries are shared, so anyone signed in can change one, as anyone can save one.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from pyrit.backend.models import CreateConverterRequest, CreateScorerRequest, CreateTargetRequest
from pyrit.backend.models.saved_entries import SavedEntryResponse, SavedEntryUpdateResponse, UpdateSavedEntryRequest
from pyrit.backend.models.techniques import CreateTechniqueRequest
from pyrit.backend.services import get_converter_service, get_target_service
from pyrit.backend.services.component_lifecycle import release_component_async
from pyrit.backend.services.saved_entries import registered_anywhere
from pyrit.backend.services.saved_entry_restore import saved_copy_source
from pyrit.backend.services.scorer_service import get_scorer_service
from pyrit.backend.services.technique_service import get_technique_service
from pyrit.models.catalog import (
    RegistryRecipeKind,
    RestoreFailure,
    StoredRecipe,
    TechniqueRecipe,
)
from pyrit.registry import SavedEntryReplacement, edit_saved_entry_async, read_saved_recipe_async
from pyrit.registry.registry_recipe_restore import RecipeRejectedError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.backend.services.runtime_lifecycle import RuntimeLifecycle
    from pyrit.models.catalog import ServerCredential


class SavedEntryNotFoundError(LookupError):
    """No saved entry of the kind has the name."""


class SavedEntryRequestError(ValueError):
    """An edit asks for a change a saved entry can't make, such as a different class."""


async def get_saved_entry_async(
    *, kind: RegistryRecipeKind, name: str, recipes_source: str | None
) -> SavedEntryResponse:
    """
    Describe a saved entry's file: its version, why it can't be used if it can't, and what it saves.

    Args:
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's name.
        recipes_source (str | None): Where saved entries are stored, or None for the default folder.

    Returns:
        SavedEntryResponse: The file's description.

    Raises:
        SavedEntryNotFoundError: If no saved entry of the kind has the name.
        SavedEntryStorageError: If storage can't be read.
    """
    stored = await read_saved_recipe_async(kind=kind, name=name, source=recipes_source)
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
    runtime: RuntimeLifecycle | None,
) -> SavedEntryUpdateResponse:
    """
    Change a saved entry's settings, rebuilding it through the API that creates one.

    The running entry is removed while it's rebuilt and put back if the edit fails. Registered entries that hold it
    keep the old object until the next apply or restart. An entry that hadn't been restored is only saved; the next
    apply or restart restores it. The name, the class or attack type, the converter a copy copies, and who saved it
    stay the same.

    Args:
        kind (RegistryRecipeKind): The kind of entry.
        name (str): The entry's name.
        request (UpdateSavedEntryRequest): The version the caller read and the changed recipe.
        recipes_source (str | None): Where saved entries are stored, or None for the default folder.
        is_admin (bool): Whether the caller is an administrator, which some settings take, as for a new entry.
        server_credentials (Sequence[ServerCredential]): The server credentials an administrator lets targets use,
            as for a new target.
        runtime (RuntimeLifecycle | None): The runtime, to keep the old entry's resources open while work could still
            be using it.

    Returns:
        SavedEntryUpdateResponse: The saved file after the edit, and what still holds the old entry.

    Raises:
        SavedEntryNotFoundError: If no saved entry of the kind has the name.
        RegistryEntryChangedError: If the file changed since it was read.
        SavedEntryUnusableError: If the file can't be read or isn't a valid entry.
        SavedEntryRequestError: If the recipe changes the class or attack type, or what a saved entry can't hold.
        NotSaveableError: If the new settings can't be saved, as for a new entry.
        SavedEntryConflictError: If the new settings conflict with another entry, as for a new entry.
        SavedEntryStorageError: If storage can't be read or written.
        PermissionError: If the new settings need an administrator, as for a new entry.
        ValueError: If the new settings aren't valid, as for a new entry, or the converter a saved copy copies isn't
            registered.
    """
    rebuild_async = partial(
        _rebuild_async,
        kind=kind,
        name=name,
        changed=request.recipe,
        is_admin=is_admin,
        recipes_source=recipes_source,
        server_credentials=server_credentials,
    )
    edit = await edit_saved_entry_async(
        kind=kind,
        name=name,
        expected_version=request.expected_version,
        rebuild_async=rebuild_async,
        source=recipes_source,
    )
    if edit is None or edit.saved is None:
        raise SavedEntryNotFoundError(f"No saved {_singular(kind)} is named '{name}'.")
    previous = edit.previous
    if (
        previous is not None
        and not edit.still_using_old
        and not registered_anywhere(previous.instance)
        and (runtime is None or not runtime.has_active_work())
    ):
        await release_component_async(previous.instance)
    return SavedEntryUpdateResponse(
        **_describe(kind=kind, name=name, stored=edit.saved).model_dump(),
        running=previous is not None,
        still_using_old=edit.still_using_old,
    )


def _describe(*, kind: RegistryRecipeKind, name: str, stored: StoredRecipe | RestoreFailure) -> SavedEntryResponse:
    """
    Describe a saved entry's file.

    Returns:
        SavedEntryResponse: Its version and problem, and what it saves when it can be used.
    """
    recipe = (
        stored.recipe.model_dump(mode="json", exclude_none=True, exclude={"owner"})
        if isinstance(stored, StoredRecipe)
        else None
    )
    return SavedEntryResponse(
        kind=kind,
        name=name,
        version=stored.version,
        problem=stored.reason if isinstance(stored, RestoreFailure) else None,
        recipe=recipe,
    )


async def _rebuild_async(
    replacing: SavedEntryReplacement,
    *,
    kind: RegistryRecipeKind,
    name: str,
    changed: dict[str, Any],
    is_admin: bool,
    recipes_source: str | None,
    server_credentials: Sequence[ServerCredential],
) -> None:
    """
    Build an edited entry from the recipe it replaces through the API that creates one, overwriting its recipe and
    registering it, as ``edit_saved_entry_async`` asks.

    Raises:
        SavedEntryRequestError: If the recipe changes the name, class, attack type, the converter a copy copies, or
            who saved the entry, or holds fields a saved entry of the kind doesn't have.
        ValueError: If the converter a saved copy copies isn't registered, so the copy can't be rebuilt.
    """
    singular = _singular(kind)
    stored = replacing.previous
    owner = stored.owner
    stored_owner = owner.model_dump(mode="json") if owner is not None else None
    if changed.get("owner", stored_owner) != stored_owner:
        raise SavedEntryRequestError(f"Who saved a saved {singular} can't change; leave out owner.")
    changes = {key: value for key, value in changed.items() if key not in ("schema_version", "owner")}
    try:
        if isinstance(stored, TechniqueRecipe):
            if changes.pop("type", stored.type) != stored.type:
                raise SavedEntryRequestError(
                    "A saved technique's attack type can't change. Delete it and save a new one instead."
                )
            if changes.pop("name", name) != name or changes.pop("persist", True) is not True:
                raise SavedEntryRequestError(
                    "A saved technique keeps its name and stays saved. Delete it and save a new one instead."
                )
            technique = CreateTechniqueRequest(name=name, type=stored.type, persist=True, **changes)
            await get_technique_service().create_async(
                request=technique, owner=owner, recipes_source=recipes_source, replacing=replacing
            )
            return
        for key in ("class_module", "class_name"):
            if changes.pop(key, getattr(stored, key)) != getattr(stored, key):
                raise SavedEntryRequestError(
                    f"A saved {singular}'s class can't change. Delete it and save a new one instead."
                )
        # A copy is rebuilt from the converter it copies, so that stays the same, as the class does.
        if kind is RegistryRecipeKind.CONVERTERS and changes.pop("source", stored.source) != stored.source:
            raise SavedEntryRequestError(
                "A saved converter's source can't change. Delete it and save a new one instead."
            )
        params = changes.pop("params", {})
        # A target's auth mode and server credential sit beside its params, as in the create request; one left out
        # stays as saved.
        auth_mode = changes.pop("auth_mode", stored.auth_mode) if kind is RegistryRecipeKind.TARGETS else None
        server_credential = (
            changes.pop("server_credential", stored.server_credential) if kind is RegistryRecipeKind.TARGETS else None
        )
        if changes:
            changeable = "params, auth_mode, and server_credential" if kind is RegistryRecipeKind.TARGETS else "params"
            raise SavedEntryRequestError(
                f"Only the {changeable} of a saved {singular} can change; leave out {sorted(changes)}."
            )
        if not isinstance(params, dict):
            raise SavedEntryRequestError(f"A saved {singular}'s params must be an object.")
        if kind is RegistryRecipeKind.TARGETS:
            target = CreateTargetRequest(
                name=name,
                type=stored.class_name,
                params=params,
                server_credential=server_credential,
                persist=True,
                **({"auth_mode": auth_mode} if auth_mode is not None else {}),
            )
            await get_target_service().create_target_async(
                request=target,
                is_admin=is_admin,
                owner=owner,
                recipes_source=recipes_source,
                server_credentials=server_credentials,
                replacing=replacing,
            )
        elif kind is RegistryRecipeKind.CONVERTERS:
            fields: dict[str, Any] = {"name": name, "type": stored.class_name, "params": params, "persist": True}
            if stored.source is not None:
                try:
                    source = saved_copy_source(name=stored.source, params=params)
                except RecipeRejectedError as error:
                    # A missing converter is refused as a new copy of it would be.
                    raise ValueError(str(error)) from error
                # A copy holds only its changes, so it's rebuilt from the converter it copies, as restore rebuilds it.
                fields |= {"params": {}, "source": source}
            await get_converter_service().create_converter_async(
                request=CreateConverterRequest.model_validate(fields),
                owner=owner,
                recipes_source=recipes_source,
                replacing=replacing,
            )
        else:
            scorer = CreateScorerRequest(name=name, type=stored.class_name, params=params, persist=True)
            await get_scorer_service().create_scorer_async(
                request=scorer, owner=owner, recipes_source=recipes_source, replacing=replacing
            )
    except ValidationError as error:
        raise SavedEntryRequestError(f"The changed recipe isn't valid for a saved {singular}: {error}") from error


def _singular(kind: RegistryRecipeKind) -> str:
    return kind.value.removesuffix("s")
