# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Service for scorer class discovery and registered instances."""

import asyncio
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

from pyrit.backend.models import (
    CreateScorerRequest,
    PaginationInfo,
    ScorerListResponse,
    ScorerTypeEntry,
    ScorerTypeResponse,
)
from pyrit.backend.models.common import SaveabilityResponse
from pyrit.backend.models.scorers import ScorerSaveabilityRequest, UnregisteredScorer
from pyrit.models import ScorerEvaluationIdentifier, ScorerIdentifier, project_behavioral_identity
from pyrit.models.catalog import (
    ComponentRecipe,
    RegistryEntryOrigin,
    RegistryRecipeKind,
    SavedEntryOwner,
    ScorerInstance,
)
from pyrit.models.component_spec import RegisteredComponentReference
from pyrit.output.scorer.json import format_scorer_type, scorer_metrics_to_dict
from pyrit.registry import (
    NotSaveableError,
    SavedEntryBuilder,
    SavedEntryWrite,
    ScorerRegistry,
    check_saved_name_available,
    creator_metadata,
    prepare_saved_params_async,
    record_private_references,
    register_saved_entry,
    save_then_register_async,
)
from pyrit.registry.instance_registry import registry_entry_origin
from pyrit.registry.registry_recipe_rules import get_server_fallback_parameters, sets_destination
from pyrit.score import Scorer, TrueFalseScorer


class ScorerService:
    """Expose ScorerRegistry metadata and instances without duplicating construction logic."""

    def __init__(self) -> None:
        """Initialize the service with the scorer registry singleton."""
        self._registry = ScorerRegistry.get_registry_singleton()

    def _build_instance(self, *, name: str, scorer: Any, origin: RegistryEntryOrigin | None) -> ScorerInstance:
        from pyrit.backend.services.chat_scoring_service import ChatScoringService

        metadata = self._registry.get_registered_class_metadata(scorer.__class__.__name__)
        identifier = ScorerIdentifier.from_component_identifier(scorer.get_identifier())
        evaluation_identifier = project_behavioral_identity(identifier, identifier_type=ScorerIdentifier)
        return ScorerInstance(
            scorer_registry_name=name,
            identifier=identifier,
            display_type=format_scorer_type(identifier),
            scorable_types=sorted(
                kind.model_fields["scorable_type"].default for kind in scorer.get_supported_scorable_types()
            ),
            condition_types=sorted(kind.__name__ for kind in scorer.get_condition_types()),
            evaluation_identifier=evaluation_identifier.with_eval_hash(
                ScorerEvaluationIdentifier(identifier).eval_hash
            ),
            metrics=scorer_metrics_to_dict(scorer.get_scorer_metrics()),
            description=metadata.class_description or None if metadata else None,
            chat_scoring_disabled_reason=ChatScoringService.disabled_reason(scorer),
            origin=origin,
        )

    def resolve_registered_scorer(self, reference: RegisteredComponentReference) -> Scorer:
        """
        Resolve the exact configured instance without silently replacing its identity.

        Returns:
            The configured response scorer.

        Raises:
            ValueError: The selected scorer is missing, changed, or incompatible.
        """
        scorer = self._registry.instances.get(reference.registry_name)
        if scorer is None:
            raise ValueError("The selected chat scorer is no longer registered.")
        if scorer.get_identifier().hash != reference.identifier_hash:
            raise ValueError("The selected chat scorer configuration changed. Select it again.")
        return scorer

    def find_registered_scorer(self, identifier_hash: str) -> Scorer | None:
        """
        Find the exact recorded scorer even when its registry alias differs.

        Returns:
            An existing configured scorer, or None when no exact match is registered.
        """
        return next(
            (
                entry.instance
                for entry in self._registry.instances.get_all_instances()
                if entry.instance.get_identifier().hash == identifier_hash
            ),
            None,
        )

    async def list_scorer_types_async(self) -> ScorerTypeResponse:
        """
        List the scorer types external callers can build, without constructing scorers.

        Each entry lists only the parameters external callers may supply, each
        described in the form callers send it; types that need a Python object for a
        required parameter are left out. Parameters that name a file on the server,
        and types that require one, are left out too, so callers cannot choose a
        server file for a scorer to read.

        Returns:
            ScorerTypeResponse: Scorer type metadata for external callers.
        """

        def list_types() -> ScorerTypeResponse:
            items = [
                ScorerTypeEntry(
                    scorer_type=metadata.class_name,
                    parameters=[
                        parameter.for_external_catalog()
                        for parameter in metadata.parameters
                        if parameter.is_allowed_external_input()
                    ],
                    is_llm_based=metadata.is_llm_based,
                    supports_objective_scoring=issubclass(
                        self._registry.get_class(metadata.class_name), TrueFalseScorer
                    ),
                    description=metadata.class_description or None,
                )
                for metadata in self._registry.get_all_registered_class_metadata()
                if all(parameter.is_allowed_external_input() for parameter in metadata.parameters if parameter.required)
            ]
            return ScorerTypeResponse(items=items)

        return await asyncio.to_thread(list_types)

    async def list_scorers_async(self, *, limit: int = 50, cursor: str | None = None) -> ScorerListResponse:
        """
        List named scorer instances in stable registry-name order.

        Returns:
            ScorerListResponse: A page and its pagination metadata.

        Raises:
            ValueError: If the cursor does not name a registered scorer instance.
        """

        def list_instances() -> ScorerListResponse:
            entries = self._registry.instances.get_all_instances()
            start = next((index + 1 for index, entry in enumerate(entries) if entry.name == cursor), None)
            if cursor and start is None:
                # A cursor naming an entry that no longer exists must not silently
                # restart at the first page, which would serve duplicate rows.
                raise ValueError("The cursor is not valid for the scorer registry")
            start = start or 0
            page = entries[start : start + limit]
            has_more = len(entries) > start + limit
            return ScorerListResponse(
                items=[
                    self._build_instance(
                        name=entry.name, scorer=entry.instance, origin=registry_entry_origin(entry.metadata)
                    )
                    for entry in page
                ],
                pagination=PaginationInfo(
                    limit=limit,
                    has_more=has_more,
                    next_cursor=page[-1].name if page and has_more else None,
                    prev_cursor=cursor,
                ),
            )

        return await asyncio.to_thread(list_instances)

    async def get_scorer_async(self, *, scorer_registry_name: str) -> ScorerInstance | None:
        """
        Get one registered scorer by name.

        Returns:
            ScorerInstance | None: The matching scorer, if present.
        """

        def get_instance() -> ScorerInstance | None:
            entry = self._registry.instances.get_entry(scorer_registry_name)
            if entry is None:
                return None
            return self._build_instance(
                name=scorer_registry_name, scorer=entry.instance, origin=registry_entry_origin(entry.metadata)
            )

        return await asyncio.to_thread(get_instance)

    async def create_scorer_async(
        self,
        *,
        request: CreateScorerRequest,
        is_admin: bool = False,
        owner: SavedEntryOwner | None = None,
        recipes_source: str | None = None,
    ) -> ScorerInstance | UnregisteredScorer:
        """
        Build a scorer through the shared registry resolver, with optional registration.

        A parameter that names a file on the server is rejected before the scorer is
        built, so the server never reads a file a caller chose. A scorer that would send
        this server's credential to a destination the caller sets is built only for an
        administrator. With ``persist``, the scorer is saved so it is restored at every
        start; otherwise it is Temporary.

        Args:
            request: The create scorer request with type, params, and name.
            is_admin: Whether the caller may send this server's credentials to a destination they choose.
            owner: The signed-in user, recorded on a saved scorer, or None when sign-in is off.
            recipes_source: Where saved entries are stored, or None for the default folder.

        Returns:
            ScorerInstance | UnregisteredScorer: A named instance, or an unregistered
                descriptor when ``register`` is false.

        Raises:
            ValueError: If the scorer type is unknown, a parameter names a file on the
                server, or the registry or scorer rejects the parameters.
            PermissionError: If a non-administrator sets a destination and the scorer would send
                this server's credential there.
            NotSaveableError: If a scorer to save would hold or use a credential, or names a Temporary entry.
            SavedEntryConflictError: If a scorer to save has the name of a registered or saved scorer.
            SavedEntryStorageError: If a scorer to save can't be written to storage.
        """
        if request.persist and request.name is not None:
            scorer, _ = await self._save_scorer_async(
                name=request.name, request=request, is_admin=is_admin, owner=owner, recipes_source=recipes_source
            )
            return scorer

        def create() -> ScorerInstance | UnregisteredScorer:
            if request.type not in self._registry:
                raise ValueError(f"Scorer type '{request.type}' not found")
            _enforce_server_fallback_permission(
                scorer_type=request.type,
                scorer_cls=self._registry.get_class(request.type),
                params=request.params,
                is_admin=is_admin,
            )
            if not request.register_instance:
                if request.private:
                    raise ValueError("A private scorer must be registered; set register=true.")
                scorer = self._construct(scorer_type=request.type, params=request.params)
                return UnregisteredScorer(
                    identifier=ScorerIdentifier.from_component_identifier(scorer.get_identifier())
                )
            if request.name is None:
                raise ValueError("name is required when register=true")
            scorer = self._registry.create_named_instance(
                name=request.name,
                type_name=request.type,
                params=request.params,
                external_input=True,
                private=request.private,
            )
            return self._build_instance(name=request.name, scorer=scorer, origin=RegistryEntryOrigin.TEMPORARY)

        return await asyncio.to_thread(create)

    async def build_scorer_async(self, *, request: CreateScorerRequest) -> Scorer:
        """
        Build the scorer a create request describes, as creating it does, without naming or registering it.

        An edit builds the saved scorers that name the entry it changes this way, as restore builds them, to check
        that they still can be. The caller owns the scorer.

        Args:
            request (CreateScorerRequest): The scorer to build.

        Returns:
            Scorer: The built scorer.

        Raises:
            ValueError: If the scorer type is unknown, or the registry or scorer rejects the parameters.
        """

        def build() -> Scorer:
            if request.type not in self._registry:
                raise ValueError(f"Scorer type '{request.type}' not found")
            return self._construct(scorer_type=request.type, params=request.params)

        # Finding the class can run the registry's first, slow class discovery, so it stays off the event loop.
        return await asyncio.to_thread(build)

    def _construct(self, *, scorer_type: str, params: dict[str, Any]) -> Scorer:
        """
        Build a scorer from a caller's parameters without registering it.

        Building an unregistered scorer, saving and restoring one, and an edit's check of the saved scorers that name
        the entry it changes all build here, as ``create_named_instance`` builds a registered one, so they build alike.

        Returns:
            Scorer: The scorer, which isn't registered.

        Raises:
            ValueError: If the registry or the scorer rejects the parameters.
        """
        return self._registry.create_instance_from_external_input(scorer_type, params=params)

    async def check_saveability_async(
        self, *, request: ScorerSaveabilityRequest, is_admin: bool = False
    ) -> SaveabilityResponse:
        """
        Say whether a scorer could be saved as asked, without building or saving it.

        Only the type and parameters are checked, by the checks saving runs before the scorer is built. The name isn't
        checked, and the scorer isn't built, so its constructor's own checks don't run: no reason means the save checks
        pass, not that creating the scorer succeeds.

        Args:
            request (ScorerSaveabilityRequest): The scorer to check.
            is_admin (bool): Whether the caller may send this server's credentials to a destination they choose.
                Defaults to False.

        Returns:
            SaveabilityResponse: Why the scorer can't be saved, or no reason when the save checks pass.

        Raises:
            ValueError: If the scorer type is not found, or saving would refuse a parameter as invalid.
            PermissionError: If creating the scorer needs an administrator, saved or not.
        """
        try:
            await self._prepare_saved_params_async(scorer_type=request.type, params=request.params, is_admin=is_admin)
        except NotSaveableError as error:
            return SaveabilityResponse(not_saveable_reason=error.cause)
        return SaveabilityResponse()

    async def _prepare_saved_params_async(
        self, *, scorer_type: str, params: dict[str, Any], is_admin: bool
    ) -> tuple[type, dict[str, Any]]:
        """
        Run the checks saving a scorer runs before it's built, and return what to build and save it with.

        Saving and the saveability check both use this, so they can't disagree.

        Returns:
            tuple[type, dict[str, Any]]: The scorer class and the parameters to build and save it with.

        Raises:
            ValueError: If the scorer type is unknown, or saving would refuse a parameter as invalid.
            NotSaveableError: If the scorer can't be saved but can be created without saving it.
            PermissionError: If creating the scorer needs an administrator, saved or not.
        """

        def find_class() -> type:
            if scorer_type not in self._registry:
                raise ValueError(f"Scorer type '{scorer_type}' not found")
            return self._registry.get_class(scorer_type)

        # Finding the class can run the registry's first, slow class discovery, so it stays off the event loop.
        scorer_cls = await asyncio.to_thread(find_class)
        _enforce_server_fallback_permission(
            scorer_type=scorer_type, scorer_cls=scorer_cls, params=params, is_admin=is_admin
        )
        saved_params = await prepare_saved_params_async(
            registry=self._registry, type_name=scorer_type, cls=scorer_cls, params=params
        )
        return scorer_cls, saved_params

    async def save_scorer_async(
        self,
        *,
        request: CreateScorerRequest,
        is_admin: bool,
        owner: SavedEntryOwner | None,
        recipes_source: str | None,
        expected_version: str,
        build_unregistered: SavedEntryBuilder,
    ) -> SavedEntryWrite:
        """
        Build the scorer a create request with ``persist`` describes, as creating it does, and save it in place of the
        saved scorer read at ``expected_version``.

        Args:
            request (CreateScorerRequest): The scorer to save.
            is_admin (bool): Whether the caller may send this server's credentials to a destination they choose, as
                for a new scorer.
            owner (SavedEntryOwner | None): Who saved the scorer, or None to keep who did.
            recipes_source (str | None): Where saved entries are stored, or None for the default folder.
            expected_version (str): The version of the saved recipe it replaces, as the caller read it.
            build_unregistered (SavedEntryBuilder): Builds a saved entry as restore does, to check the saved
                entries that use the scorer.

        Returns:
            SavedEntryWrite: The recipe as written, and whether the scorer runs.

        Raises:
            ValueError: If the scorer type is unknown, or the registry or scorer rejects the parameters.
            PermissionError: If a non-administrator sets a destination and the scorer would send this server's
                credential there.
            NotSaveableError: If the scorer would hold or use a credential, or names a Temporary entry.
            SavedEntryConflictError: If an entry other than the saved scorer has the name, or the new settings
                conflict with another entry.
            SavedEntryStorageError: If saved entries can't be read or written.
        """
        assert request.name is not None  # a create request with persist has a name
        _, written = await self._save_scorer_async(
            name=request.name,
            request=request,
            is_admin=is_admin,
            owner=owner,
            recipes_source=recipes_source,
            expected_version=expected_version,
            build_unregistered=build_unregistered,
        )
        return written

    async def _save_scorer_async(
        self,
        *,
        name: str,
        request: CreateScorerRequest,
        is_admin: bool,
        owner: SavedEntryOwner | None,
        recipes_source: str | None,
        expected_version: str | None = None,
        build_unregistered: SavedEntryBuilder | None = None,
    ) -> tuple[ScorerInstance, SavedEntryWrite]:
        """
        Build the requested scorer, save its recipe, then register it as a saved entry, or for an edit, change it.

        The recipe names the class by the registry name the request used, which restore looks up.

        Returns:
            tuple[ScorerInstance, SavedEntryWrite]: The saved scorer, and what the save wrote.

        Raises:
            ValueError: If the scorer type is unknown, or the registry or scorer rejects the parameters.
            PermissionError: If a non-administrator sets a destination and the scorer would send this server's
                credential there.
            NotSaveableError: If the scorer would hold or use a credential, or names a Temporary entry.
            SavedEntryConflictError: If a saved or registered scorer already has the name.
            SavedEntryStorageError: If the recipe can't be written, or can't be deleted after registering failed.
        """
        scorer_cls, params = await self._prepare_saved_params_async(
            scorer_type=request.type, params=request.params, is_admin=is_admin
        )

        def build() -> tuple[Any, ScorerInstance, dict[str, Any]]:
            check_saved_name_available(instances=self._registry.instances, name=name, expected_version=expected_version)
            with record_private_references() as private_references:
                scorer = self._construct(scorer_type=request.type, params=params)
            creator = creator_metadata(
                name=name, requested_private=request.private, private_references=private_references
            )
            return scorer, self._build_instance(name=name, scorer=scorer, origin=RegistryEntryOrigin.SAVED), creator

        scorer, instance, creator = await asyncio.to_thread(build)
        written = await save_then_register_async(
            kind=RegistryRecipeKind.SCORERS,
            name=name,
            recipe=ComponentRecipe(
                class_module=scorer_cls.__module__, class_name=request.type, params=params, owner=owner
            ),
            source=recipes_source,
            register=lambda metadata, replacing: register_saved_entry(
                instances=self._registry.instances,
                instance=scorer,
                name=name,
                metadata={**creator, **metadata},
                replacing=replacing,
            ),
            expected_version=expected_version,
            instance=scorer,
            build_unregistered=build_unregistered,
        )
        return instance, written


def _enforce_server_fallback_permission(
    *, scorer_type: str, scorer_cls: type, params: Mapping[str, Any], is_admin: bool
) -> None:
    """
    Keep this server's credentials away from a destination a non-administrator sets.

    Args:
        scorer_type (str): The scorer type the request names.
        scorer_cls (type): The scorer class.
        params (Mapping[str, Any]): The requested constructor parameters.
        is_admin (bool): Whether the caller may send this server's credentials to a destination they choose.

    Raises:
        PermissionError: If a non-administrator sets one of the class's ``destination_parameters`` and leaves
            one of its ``server_fallback_parameters`` empty, so the scorer would read it from this server.
    """
    if is_admin or not sets_destination(cls=scorer_cls, params=params):
        return
    for name in get_server_fallback_parameters(scorer_cls):
        if not params.get(name):
            raise PermissionError(
                f"Creating '{scorer_type}' without '{name}' sends this server's stored credential to the "
                f"destination you choose and requires administrator access. Supply your own '{name}', or ask an "
                "administrator."
            )


@lru_cache(maxsize=1)
def get_scorer_service() -> ScorerService:
    """Return the cached scorer service."""
    return ScorerService()
