# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Build saved registry entries through the API's own create for each kind.

Restore and an edit both turn a saved recipe into its create request with ``create_request``, and an edit saves it
with ``save_entry_async``, so an edited entry is built as the next restore builds it.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from pydantic import ValidationError

from pyrit.auth import caller_principal_scope
from pyrit.backend.models import CreateConverterRequest, CreateScorerRequest, CreateTargetRequest
from pyrit.backend.models.techniques import CreateTechniqueRequest
from pyrit.backend.services.component_lifecycle import release_component_async
from pyrit.backend.services.converter_service import get_converter_service
from pyrit.backend.services.scorer_service import get_scorer_service
from pyrit.backend.services.target_service import get_target_service
from pyrit.backend.services.technique_service import get_technique_service
from pyrit.models.catalog import RegistryRecipeKind, RestoreFailureReason, TechniqueRecipe
from pyrit.registry import ConverterRegistry
from pyrit.registry.registry_recipe_restore import RecipeRejectedError

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from pyrit.models.catalog import SavedEntryOwner, ServerCredential, StoredRecipe
    from pyrit.registry import SavedEntryWrite
    from pyrit.registry.instance_registry import SupportsIdentifier

EntryRequest = CreateTargetRequest | CreateConverterRequest | CreateScorerRequest | CreateTechniqueRequest


async def build_saved_entry_async(
    stored: StoredRecipe, *, upload_directory: str | None, server_credentials: Sequence[ServerCredential] = ()
) -> None:
    """
    Build one saved entry with the create the API uses for its kind, and register it under its name.

    The entry passes the same checks a create request does. Restore runs as the server and can't tell who
    wrote a saved file, so an entry is built as an administrator would build it, for no caller: it sees
    only shared entries and has no owner. A target that uploads files gets this server's upload folder, as
    it does through the API, and a target that names a server credential gets its key from this server's
    list, as it does through the API.

    Args:
        stored (StoredRecipe): The checked recipe to build.
        upload_directory (str | None): The folder this server lets targets upload files from, or None.
        server_credentials (Sequence[ServerCredential]): The server credentials an administrator lets saved
            targets use. Defaults to none.

    Raises:
        RecipeRejectedError: If the recipe doesn't make a valid create request.
    """
    request = create_request(stored)
    with caller_principal_scope(None):
        if isinstance(request, CreateTechniqueRequest):
            await get_technique_service().create_async(request=request)
        elif isinstance(request, CreateTargetRequest):
            await get_target_service().create_target_async(
                request=request,
                upload_directory=upload_directory,
                is_admin=True,
                server_credentials=server_credentials,
            )
        elif isinstance(request, CreateConverterRequest):
            await get_converter_service().create_converter_async(request=request)
        else:
            await get_scorer_service().create_scorer_async(request=request)


async def save_entry_async(
    request: EntryRequest,
    *,
    upload_directory: str | None,
    is_admin: bool,
    server_credentials: Sequence[ServerCredential],
    owner: SavedEntryOwner | None,
    recipes_source: str | None,
    expected_version: str,
    check_health: bool = False,
    require_same_identity: bool = False,
) -> SavedEntryWrite:
    """
    Save an entry with the API's create for its kind in place of the saved one read at ``expected_version``.

    The saved entries that use a running entry are built as restore builds them, with this server's upload folder and
    server credentials, to check that they still can be.

    Args:
        request (EntryRequest): The create request with ``persist``, as ``create_request`` makes it from a recipe.
        upload_directory (str | None): The folder this server lets targets upload files from, or None.
        is_admin (bool): Whether the caller is an administrator, which some settings take.
        server_credentials (Sequence[ServerCredential]): The server credentials an administrator lets targets use.
        owner (SavedEntryOwner | None): Who saved the entry, or None to keep who did.
        recipes_source (str | None): Where saved entries are stored, or None for the default folder.
        expected_version (str): The version of the saved recipe it replaces, as the caller read it.
        check_health (bool): Whether a target is first sent one test request, as creating one is. Other kinds have no
            health check. Defaults to False.
        require_same_identity (bool): Whether to refuse to change a running target's identity. Only targets are
            checked, since chats are tied to a target's identity. Defaults to False.

    Returns:
        SavedEntryWrite: The recipe as written, with its new version, and whether the entry runs.
    """
    build_unregistered = partial(
        build_unregistered_entry_async, upload_directory=upload_directory, server_credentials=server_credentials
    )
    if isinstance(request, CreateTechniqueRequest):
        return await get_technique_service().save_technique_async(
            request=request,
            owner=owner,
            recipes_source=recipes_source,
            expected_version=expected_version,
            build_unregistered=build_unregistered,
        )
    if isinstance(request, CreateTargetRequest):
        return await get_target_service().save_target_async(
            request=request,
            upload_directory=upload_directory,
            is_admin=is_admin,
            owner=owner,
            recipes_source=recipes_source,
            server_credentials=server_credentials,
            expected_version=expected_version,
            build_unregistered=build_unregistered,
            check_health=check_health,
            require_same_identity=require_same_identity,
        )
    if isinstance(request, CreateConverterRequest):
        return await get_converter_service().save_converter_async(
            request=request,
            owner=owner,
            recipes_source=recipes_source,
            expected_version=expected_version,
            build_unregistered=build_unregistered,
        )
    return await get_scorer_service().save_scorer_async(
        request=request,
        is_admin=is_admin,
        owner=owner,
        recipes_source=recipes_source,
        expected_version=expected_version,
        build_unregistered=build_unregistered,
    )


@asynccontextmanager
async def build_unregistered_entry_async(
    stored: StoredRecipe, *, upload_directory: str | None, server_credentials: Sequence[ServerCredential] = ()
) -> AsyncGenerator[SupportsIdentifier, None]:
    """
    Build one saved entry as restore builds it, without registering it, and release it afterwards.

    An edit checks the saved entries that name the entry it changes this way, so the next restore can build them.

    Args:
        stored (StoredRecipe): The saved recipe to build.
        upload_directory (str | None): The folder this server lets targets upload files from, or None.
        server_credentials (Sequence[ServerCredential]): The server credentials an administrator lets saved
            targets use. Defaults to none.

    Yields:
        SupportsIdentifier: The built entry, which isn't registered.

    Raises:
        RecipeRejectedError: If the recipe doesn't make a valid create request.
    """
    request = create_request(stored)
    built: SupportsIdentifier
    with caller_principal_scope(None):
        if isinstance(request, CreateTechniqueRequest):
            built = await get_technique_service().build_technique_async(request=request)
        elif isinstance(request, CreateTargetRequest):
            built = await get_target_service().build_target_async(
                request=request, upload_directory=upload_directory, is_admin=True, server_credentials=server_credentials
            )
        elif isinstance(request, CreateConverterRequest):
            # The converter service types converters loosely; every converter has an identifier.
            built = cast("SupportsIdentifier", await get_converter_service().build_converter_async(request=request))
        else:
            built = await get_scorer_service().build_scorer_async(request=request)
    try:
        yield built
    finally:
        await release_component_async(built)


def create_request(stored: StoredRecipe, *, persist: bool = False) -> EntryRequest:
    """
    Turn a saved recipe back into the create request it was saved from.

    Args:
        stored (StoredRecipe): The saved recipe.
        persist (bool): Whether the request saves the entry, as an edit's does. Defaults to False, as restore's.

    Returns:
        EntryRequest: The request.

    Raises:
        RecipeRejectedError: If the recipe doesn't make a valid request, such as a technique with a reserved name.
    """
    recipe = stored.recipe
    fields: dict[str, Any] = {"name": stored.ref.name, "persist": persist}
    try:
        if isinstance(recipe, TechniqueRecipe):
            return CreateTechniqueRequest.model_validate(
                fields | recipe.model_dump(exclude_unset=True, exclude={"schema_version", "owner"})
            )
        fields |= {"type": recipe.class_name, "params": recipe.params}
        if stored.ref.kind is RegistryRecipeKind.TARGETS:
            if recipe.auth_mode is not None:
                fields["auth_mode"] = recipe.auth_mode
            if recipe.server_credential is not None:
                fields["server_credential"] = recipe.server_credential
            return CreateTargetRequest.model_validate(fields)
        if stored.ref.kind is RegistryRecipeKind.CONVERTERS:
            if recipe.source is not None:
                fields |= {"params": {}, "source": saved_copy_source(name=recipe.source, params=recipe.params)}
            return CreateConverterRequest.model_validate(fields)
        return CreateScorerRequest.model_validate(fields)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(map(str, issue['loc'])) or 'request'}: {issue['msg']}" for issue in error.errors()
        )
        raise RecipeRejectedError(
            reason=RestoreFailureReason.INVALID_RECIPE, message=f"Not a valid create request: {problems}"
        ) from error


def saved_copy_source(*, name: str, params: dict[str, Any]) -> dict[str, Any]:
    """
    Name the converter a saved copy is rebuilt from by the identity it has now, as a copy request does.

    Restoring and changing a saved copy both use this, so a changed copy is rebuilt as the next restore rebuilds it.

    Args:
        name (str): The converter the copy copies.
        params (dict[str, Any]): The copy's saved changes.

    Returns:
        dict[str, Any]: The request's ``source``, with the copy's saved changes as its overrides.

    Raises:
        RecipeRejectedError: If the copied converter isn't registered.
    """
    source = ConverterRegistry.get_registry_singleton().instances.get(name)
    if source is None:
        raise RecipeRejectedError(
            reason=RestoreFailureReason.MISSING_DEPENDENCY, message=f"Copies converter '{name}', which doesn't exist."
        )
    return {"source_name": name, "source_hash": source.get_identifier().hash, "params": params}
