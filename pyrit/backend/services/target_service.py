# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Target service for managing target instances.

Handles creation and retrieval of target instances.
Uses TargetRegistry as the source of truth for instances.

Targets can be:
- Created via API request (instantiated from request params, then registered)
- Retrieved from registry (pre-registered at startup or created earlier)

A target is shared, or private to the caller who created it. The registry applies the access rule,
so every lookup here sees only the targets the caller in scope may use.
"""

import asyncio
import logging
import os
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from functools import lru_cache
from typing import Any
from weakref import WeakKeyDictionary

from pyrit.auth import clean_credential_value, get_caller_principal
from pyrit.backend.mappers import target_object_to_instance
from pyrit.backend.models import (
    CreateTargetRequest,
    PaginationInfo,
    TargetListResponse,
    UpdateTargetCredentialsRequest,
)
from pyrit.backend.models.common import SaveabilityResponse
from pyrit.backend.models.targets import (
    ServerCredentialChoice,
    TargetParametersRequest,
    TargetSaveabilityRequest,
    TargetTypeEntry,
    TargetTypeResponse,
    UnregisteredTarget,
)
from pyrit.backend.services.component_lifecycle import release_component_async
from pyrit.common import AUTH_MODES, REQUIRED_VALUE, AuthMode, default_values
from pyrit.models import Parameter, PromptDataType, TargetCapabilities, TargetIdentifier
from pyrit.models.catalog import (
    ComponentRecipe,
    RegistryEntryOrigin,
    RegistryRecipeKind,
    SavedEntryOwner,
    ServerCredential,
    TargetInstance,
)
from pyrit.models.component_spec import SourceInstanceSpec, TargetBinding
from pyrit.prompt_target import (
    GitHubCopilotTarget,
    PromptTarget,
    RoundRobinTarget,
    check_target_health_async,
    discover_target_capabilities_async,
    ensure_targets_healthy_async,
)
from pyrit.prompt_target.common.discover_target_capabilities import (
    DEFAULT_TEST_ASSETS,
    CapabilityDiscoveryError,
)
from pyrit.prompt_target.common.tool_call_history import TOOL_CALL_INPUT_MODALITIES
from pyrit.registry import (
    NotSaveableError,
    RegistryEntry,
    RegistryEntryChangedError,
    SavedEntryBuilder,
    SavedEntryWrite,
    TargetRegistry,
    allows_credential_updates,
    check_saved_name_available,
    creator_metadata,
    credential_update_metadata,
    get_class_saveability,
    hold_saved_entry_lock_async,
    is_private_entry,
    prepare_saved_params_async,
    record_private_references,
    register_saved_entry,
    running_saved_entry,
    save_then_register_async,
)
from pyrit.registry.instance_registry import (
    PRIVATE_METADATA_KEY,
    SAVED_ENTRY_METADATA_KEY,
    registry_entry_origin,
)
from pyrit.registry.registry_recipe_rules import SavedEntryRefusedError, resolve_listed_credential

logger = logging.getLogger(__name__)

# Constructor parameter through which a target accepts an explicit auth mode.
_AUTH_MODE_PARAM = "auth_mode"


class StaleTargetCursorError(ValueError):
    """The pagination cursor no longer names a registered target."""


class TargetIdentityChangeError(Exception):
    """An edit that has to keep a running target's identity would change it."""


class TargetService:
    """
    Service for managing target instances.

    Uses TargetRegistry as the sole source of truth for class discovery,
    parameter coercion, reference resolution, and construction. Endpoint
    validation remains owned by the target classes.
    """

    DETECTION_TIMEOUT_SECONDS: float = 240.0

    def __init__(self) -> None:
        """Initialize the target service."""
        self._registry = TargetRegistry.get_registry_singleton()
        self._detecting: set[str] = set()
        self._detecting_sources: set[int] = set()
        self._legacy_binding_capabilities: WeakKeyDictionary[PromptTarget, TargetCapabilities] = WeakKeyDictionary()

    def saved_capabilities(self, *, target: PromptTarget, metadata: dict[str, Any]) -> TargetCapabilities:
        """
        Resolve a manual chat's snapshot, or its source's pre-detection session fallback.

        Returns:
            TargetCapabilities: Saved capabilities without changing the registered target.
        """
        binding = TargetBinding.from_metadata(metadata)
        if binding is not None and binding.capabilities is not None:
            return binding.capabilities
        saved = metadata.get("target_capabilities")
        if saved is not None:
            return TargetCapabilities.model_validate(saved)
        return self._legacy_binding_capabilities.get(target, target.capabilities)

    @contextmanager
    def capabilities_scope(
        self, *, target: PromptTarget | None, metadata: dict[str, Any]
    ) -> Generator[None, None, None]:
        """
        Preserve a manual chat's configuration on its original, caller-owned target.

        Yields:
            None: A task-local scope; the live target is neither mutated nor released.
        """
        if target is None:
            yield
            return
        capabilities = self.saved_capabilities(target=target, metadata=metadata)
        with target.capabilities_scope(capabilities):
            yield

    async def detect_capabilities_async(self, *, target_registry_name: str, expected_hash: str) -> TargetInstance:
        """
        Probe a live target and apply a completed result to it.

        Round-robin detection probes each child independently and combines their
        results. Only the selected parent is updated; live children are not changed.

        Returns:
            TargetInstance: The updated live target.

        Raises:
            LookupError: The target is not registered.
            FileExistsError: Discovery is already running or the source changed.
            ValueError: The target cannot be probed safely.
            TimeoutError: Discovery exceeded its operation deadline.
        """
        target = self.get_target_object(target_registry_name=target_registry_name)
        if target is None:
            raise LookupError("Target not found")
        if target.get_identifier().hash != expected_hash:
            raise FileExistsError("The target changed. Refresh the target registry.")
        if getattr(target, "inner_targets", None) and not isinstance(target, RoundRobinTarget):
            raise ValueError("Capability detection is not supported for this composite target type.")
        sources = target.inner_targets if isinstance(target, RoundRobinTarget) else [target]
        snapshots = [(source, source.configuration) for source in [target, *sources]]
        source_ids = {id(source) for source, _ in snapshots}
        if target_registry_name in self._detecting or source_ids & self._detecting_sources:
            raise FileExistsError("Capability detection is already running for this target or one of its children.")
        self._detecting.add(target_registry_name)
        self._detecting_sources.update(source_ids)
        try:
            async with asyncio.timeout(self.DETECTION_TIMEOUT_SECONDS):
                results: list[TargetCapabilities] = []
                for index, source in enumerate(sources):
                    try:
                        results.append(await self._probe_capabilities_async(source))
                    except (CapabilityDiscoveryError, ValueError) as exc:
                        logger.warning(
                            "Capability detection failed for target %r (child %d, %s): %s",
                            target_registry_name,
                            index + 1,
                            type(source).__name__,
                            exc,
                            exc_info=exc,
                        )
                        if isinstance(target, RoundRobinTarget):
                            error_type = (
                                CapabilityDiscoveryError if isinstance(exc, CapabilityDiscoveryError) else ValueError
                            )
                            raise error_type(f"Child {index + 1} ({type(source).__name__}): {exc}") from exc
                        raise
                capabilities = (
                    target.aggregate_capabilities(child_capabilities=results)
                    if isinstance(target, RoundRobinTarget)
                    else results[0]
                )
                entry = self._registry.instances.get_entry(target_registry_name)
                if (
                    entry is None
                    or entry.instance is not target
                    or any(source.configuration is not configuration for source, configuration in snapshots)
                    or target.get_identifier().hash != expected_hash
                    or (isinstance(target, RoundRobinTarget) and target.inner_targets != sources)
                ):
                    raise FileExistsError(
                        "The target changed during capability detection. Refresh the target registry."
                    )
                self._legacy_binding_capabilities.setdefault(target, target.capabilities)
                target.apply_capabilities(capabilities=capabilities)
                return self._build_instance_from_entry(entry)
        finally:
            self._detecting.discard(target_registry_name)
            self._detecting_sources.difference_update(source_ids)

    async def _probe_capabilities_async(self, target: PromptTarget) -> TargetCapabilities:
        """
        Check one live target without changing it.

        Probes see their permissive settings only in their own task, so concurrent
        requests to the target are unaffected and any target type can be checked.

        Returns:
            TargetCapabilities: Completed capability results.
        """
        modalities: set[frozenset[PromptDataType]] = {frozenset({"text"})}
        for modality in DEFAULT_TEST_ASSETS:
            modalities.update({frozenset({modality}), frozenset({"text", modality})})
        modalities.update(TOOL_CALL_INPUT_MODALITIES)
        return await discover_target_capabilities_async(target=target, test_modalities=modalities, raise_on_error=True)

    def _build_instance_from_entry(
        self, entry: RegistryEntry[PromptTarget], *, origin: RegistryEntryOrigin | None = None
    ) -> TargetInstance:
        """
        Build a TargetInstance from a registry entry, reporting whether only its creator may use it.

        Args:
            entry: The registry entry.
            origin: Where the target comes from. Defaults to the origin recorded in the entry's metadata.

        Returns:
            TargetInstance with metadata derived from the entry.
        """
        return target_object_to_instance(
            entry.name,
            entry.instance,
            private=is_private_entry(entry),
            allow_credential_updates=allows_credential_updates(entry),
            origin=origin if origin is not None else registry_entry_origin(entry.metadata),
        )

    async def list_targets_async(
        self,
        *,
        limit: int = 50,
        cursor: str | None = None,
    ) -> TargetListResponse:
        """
        List all target instances with pagination.

        Args:
            limit: Maximum items to return.
            cursor: Pagination cursor (target_registry_name to start after).

        Returns:
            TargetListResponse containing paginated targets.

        Raises:
            ValueError: If the cursor does not name a registered target.
        """
        items = [self._build_instance_from_entry(entry) for entry in self._registry.instances.get_all_instances()]
        page, has_more = self._paginate(items=items, cursor=cursor, limit=limit)
        next_cursor = page[-1].target_registry_name if has_more and page else None
        return TargetListResponse(
            items=page,
            pagination=PaginationInfo(
                limit=limit,
                has_more=has_more,
                next_cursor=next_cursor,
                prev_cursor=cursor,
            ),
        )

    @staticmethod
    def _paginate(*, items: list[TargetInstance], cursor: str | None, limit: int) -> tuple[list[TargetInstance], bool]:
        """
        Apply cursor-based pagination.

        Returns:
            Tuple of (paginated items, has_more flag).

        Raises:
            ValueError: If the cursor does not name a registered target.
        """
        start_idx = 0
        if cursor:
            for i, item in enumerate(items):
                if item.target_registry_name == cursor:
                    start_idx = i + 1
                    break
            else:
                # A cursor naming an entry that no longer exists must not silently
                # restart at the first page, which would serve duplicate rows.
                raise StaleTargetCursorError("The cursor is not valid for the target registry")

        page = items[start_idx : start_idx + limit]
        has_more = len(items) > start_idx + limit
        return page, has_more

    async def get_target_async(self, *, target_registry_name: str) -> TargetInstance | None:
        """
        Get a target instance by registry name.

        Returns:
            TargetInstance if found, None otherwise.
        """
        entry = self._registry.instances.get_entry(target_registry_name)
        if entry is None:
            return None
        return self._build_instance_from_entry(entry)

    def get_target_object(self, *, target_registry_name: str) -> PromptTarget | None:
        """
        Get the actual target object for use in attacks.

        Returns:
            The PromptTarget object if found, None otherwise.
        """
        return self._registry.instances.get(target_registry_name)

    def get_target_object_by_identifier_hash(self, identifier_hash: str) -> PromptTarget | None:
        """
        Resolve a legacy saved target only when its registry identity is unambiguous.

        Returns:
            PromptTarget | None: The sole matching registry entry, or None when missing or ambiguous.
        """
        matches = [
            entry.instance
            for entry in self._registry.instances.get_all_instances()
            if entry.instance.get_identifier().hash == identifier_hash
        ]
        return matches[0] if len(matches) == 1 else None

    @staticmethod
    def _get_supported_auth_modes(auth_modes: tuple[str, ...]) -> list[AuthMode]:
        """
        Validate and narrow registry authentication modes for the type response.

        Args:
            auth_modes (tuple[str, ...]): Authentication modes declared by a target class.

        Returns:
            list[AuthMode]: Validated authentication modes.

        Raises:
            ValueError: If a target class declares an unsupported authentication mode.
        """
        supported_auth_modes: list[AuthMode] = []
        for auth_mode in auth_modes:
            if auth_mode not in AUTH_MODES:
                raise ValueError(f"Unsupported target authentication mode: {auth_mode!r}")
            supported_auth_modes.append(auth_mode)
        return supported_auth_modes

    @staticmethod
    def _allowed_path_params(*, target_cls: type[PromptTarget]) -> frozenset[str]:
        """
        Return the path parameters a target built from API input may receive.

        These are the path parameters callers may set, plus the upload folder of a
        target that uploads local files, which only the server sets.

        Args:
            target_cls (type[PromptTarget]): Target class being described or built.

        Returns:
            frozenset[str]: Path parameter names the target may receive.
        """
        upload_directory = target_cls.upload_directory_parameter
        if upload_directory is None:
            return target_cls.caller_path_parameters
        return target_cls.caller_path_parameters | {upload_directory}

    def _project_target_parameters(self, *, target_type: str, parameters: tuple[Parameter, ...]) -> list[Parameter]:
        """
        Project registry parameters into the API contract.

        Environment-backed values remain optional in Python constructors so targets
        can resolve them from dotenv configuration. The GUI must still collect them
        explicitly, so the API marks those values required without changing the
        target constructor signatures. The upload folder of a target that uploads
        local files is set by the server, so it is left out, and so are parameters
        that take Python objects and path parameters callers may not set.

        Args:
            target_type (str): Registered target class name.
            parameters (tuple[Parameter, ...]): Constructor parameters derived by the registry.

        Returns:
            list[Parameter]: Parameters projected for dynamic form generation.
        """
        target_cls = self._registry.get_class(target_type)
        projected: list[Parameter] = []
        for parameter in parameters:
            if parameter.name == target_cls.upload_directory_parameter or not parameter.is_allowed_external_input(
                allowed_path_params=target_cls.caller_path_parameters
            ):
                continue
            if parameter.name in target_cls.environment_backed_parameters:
                parameter = parameter.model_copy(update={"default": REQUIRED_VALUE})
            if parameter.name == target_cls.request_headers_parameter:
                # Mask the form field without treating the saved recipe's empty "{}" as a credential.
                parameter = parameter.model_copy(update={"sensitive": True})
            projected.append(parameter)
        return projected

    async def list_target_types_async(
        self, *, upload_directory: str | None = None, server_credentials: Sequence[ServerCredential] = ()
    ) -> TargetTypeResponse:
        """
        List all available target types from the target class registry.

        Returns every target that external callers can build, with the
        constructor parameters they may supply, each described in the form callers
        send it, the auth modes it supports, and the ones a saved target of it can use
        (or why none can), all projected from the registry's ``TargetMetadata`` and the
        target class; targets that need a Python object or a path callers may not
        set for a required parameter are left out, and so are targets that upload local
        files when the server has no upload folder. Deciding which entries to surface to a
        user is a presentation concern owned by the caller (e.g. the frontend),
        not this service.

        Args:
            upload_directory (str | None): Folder the server lets API-created targets upload files
                from, or None when the server configures none.
            server_credentials (Sequence[ServerCredential]): The server credentials an administrator lets
                users pick; each type that can use one lists them by name and endpoint. Defaults to none.

        Returns:
            TargetTypeResponse containing all available target classes.
        """
        metadata_items = await asyncio.to_thread(self._registry.get_all_registered_class_metadata)
        items: list[TargetTypeEntry] = []
        for metadata in metadata_items:
            if not (
                self._has_required_params(target_type=metadata.class_name, parameters=metadata.parameters)
                and self._has_upload_directory(target_type=metadata.class_name, upload_directory=upload_directory)
            ):
                continue
            saveable_auth_modes, not_saveable_reason = self._get_saveability(target_type=metadata.class_name)
            items.append(
                TargetTypeEntry(
                    target_type=metadata.class_name,
                    parameters=[
                        parameter.for_external_catalog()
                        for parameter in self._project_target_parameters(
                            target_type=metadata.class_name,
                            parameters=metadata.parameters,
                        )
                    ],
                    supported_auth_modes=self._get_supported_auth_modes(metadata.supported_auth_modes),
                    saveable_auth_modes=saveable_auth_modes,
                    not_saveable_reason=not_saveable_reason,
                    description=metadata.class_description or None,
                    server_credentials=[
                        ServerCredentialChoice(name=credential.name, endpoint=credential.endpoint)
                        for credential in server_credentials
                    ]
                    if self._registry.get_class(metadata.class_name).listed_credential_parameters
                    else [],
                )
            )
        return TargetTypeResponse(items=items)

    def _get_saveability(self, *, target_type: str) -> tuple[list[AuthMode], str | None]:
        """
        Return the auth modes a saved target of a type can use, and why it can't be saved when none can.

        Returns:
            tuple[list[AuthMode], str | None]: The saveable auth modes, and the reason when there are none.
        """
        auth_modes, reason = get_class_saveability(registry=self._registry, type_name=target_type)
        return self._get_supported_auth_modes(auth_modes), reason

    async def build_from_source_async(self, spec: SourceInstanceSpec) -> PromptTarget:
        """
        Rebuild a private target and verify its saved effective identity.

        Overrides may set the target's caller path parameters, as on create, but not
        the upload folder, which only the server sets.

        Returns:
            PromptTarget: The caller-owned target.
        """
        source = self._registry.resolve_source(name=spec.source_name, identifier_hash=spec.source_hash)
        target = self._registry.recreate_instance(
            source=source,
            params=spec.params,
            external_input=True,
            allowed_path_params=type(source).caller_path_parameters,
        )
        if spec.effective_hash:
            legacy_capabilities = self._legacy_binding_capabilities.get(source)
            if legacy_capabilities is not None:
                target.apply_capabilities(capabilities=legacy_capabilities)
            if target.get_identifier().hash != spec.effective_hash:
                await release_component_async(target)
                raise ValueError("The saved target configuration cannot be reconstructed")
        return target

    async def resolve_binding_async(self, binding: TargetBinding) -> PromptTarget:
        """
        Rebuild an attack-owned target without changing its saved capabilities.

        Returns:
            PromptTarget: The caller-owned target.
        """
        source = self._registry.resolve_source(name=binding.source_name, identifier_hash=binding.source_hash)
        capabilities = binding.capabilities or self._legacy_binding_capabilities.get(source, source.capabilities)
        target = await self.build_from_source_async(binding.to_spec())
        target.apply_capabilities(capabilities=capabilities)
        return target

    def _has_required_params(self, *, target_type: str, parameters: tuple[Parameter, ...]) -> bool:
        """
        Return whether a target type can receive every required parameter when built from API input.

        Args:
            target_type (str): Registered target class name.
            parameters (tuple[Parameter, ...]): Constructor parameters derived by the registry.

        Returns:
            bool: False when a required parameter needs a Python object or a path callers may not set.
        """
        allowed_path_params = self._allowed_path_params(target_cls=self._registry.get_class(target_type))
        return all(
            parameter.is_allowed_external_input(allowed_path_params=allowed_path_params)
            for parameter in parameters
            if parameter.required
        )

    def _has_upload_directory(self, *, target_type: str, upload_directory: str | None) -> bool:
        """
        Return whether a target type uploads no local files or the server gives it an upload folder.

        Args:
            target_type (str): Registered target class name.
            upload_directory (str | None): Folder the server configured for uploads, if any.

        Returns:
            bool: False when the type uploads local files and the server configures no folder.
        """
        return upload_directory is not None or self._registry.get_class(target_type).upload_directory_parameter is None

    @staticmethod
    def _apply_upload_directory(
        *,
        target_type: str,
        target_cls: type[PromptTarget],
        params: dict[str, Any],
        upload_directory: str | None,
    ) -> None:
        """
        Give a target that uploads local files the server's upload folder.

        Args:
            target_type (str): Registered target class name.
            target_cls (type[PromptTarget]): Target class being created.
            params (dict[str, Any]): Constructor parameters, updated in place.
            upload_directory (str | None): Folder the server configured for uploads, if any.

        Raises:
            ValueError: If the caller supplied the upload folder, or the server configures none.
        """
        parameter_name = target_cls.upload_directory_parameter
        if parameter_name is None:
            return
        if parameter_name in params:
            raise ValueError(
                f"Parameter '{parameter_name}' of '{target_type}' is set by the server and cannot be supplied."
            )
        if upload_directory is None:
            raise ValueError(
                f"Target type '{target_type}' uploads files from the server. Set target_upload_directory in the "
                "server configuration to create it through the API, or register it in Python or with an initializer."
            )
        params[parameter_name] = upload_directory

    async def create_target_async(
        self,
        *,
        request: CreateTargetRequest,
        upload_directory: str | None = None,
        is_admin: bool = False,
        owner: SavedEntryOwner | None = None,
        recipes_source: str | None = None,
        server_credentials: Sequence[ServerCredential] = (),
        check_health: bool = False,
    ) -> TargetInstance | UnregisteredTarget:
        """
        Create a new target instance from API request.

        Class discovery, strict parameter validation, scalar coercion, registry
        reference resolution, and construction are owned by the
        ``TargetRegistry``. Endpoint trust and identity token minting are owned
        by the target classes themselves. This service enforces the
        request-level contract: it rejects an ``auth_mode`` smuggled through
        ``params``, and for ``identity`` it confirms the target supports it and
        omits the api_key plus any registry-flagged identity-conflicting
        parameters so the target validates its own endpoint and authenticates
        itself. For ``none`` it likewise confirms support and omits the api_key.
        The request-level ``auth_mode`` is authoritative and is forwarded
        via ``get_auth_mode_parameters`` to targets that accept it, so the choice
        is explicit rather than inferred from a missing key. A target that uploads
        local files gets the server's upload folder, which callers cannot choose.
        GitHub Copilot requires an explicit or environment token rather than SDK
        login discovery in CoPyRIT. A target whose construction runs model
        repository code, or that would fall back to this server's own credentials
        through its ``server_credential_parameter`` (such as an ambient managed
        identity), is built only for an administrator. Any user can pick a server
        credential an administrator listed, whose key is only sent to its endpoint.
        For a non-administrator, a target sent to an endpoint they set doesn't take
        a key or headers from this server's environment: an empty key is refused and
        empty headers are turned off.
        A target is shared unless
        ``request.private`` is true, and one built on the caller's private targets
        (such as a composite) is always private. The response is built before the
        target is registered, so a failed request leaves no registered target.
        With ``persist``, the target is saved so it is restored at every start;
        otherwise it is Temporary. With ``check_health``, the target is first sent
        one test request, unless health checks are off, and one that can't be used
        is refused, since every request to it would fail; any other result is
        reported in the registered target's ``health``.

        Args:
            request: The create target request with type, params, and auth_mode.
            upload_directory: Folder the server lets API-created targets upload files from,
                or None when the server configures none.
            is_admin: Whether the caller may create a target that runs model repository code or falls back
                to this server's own credentials through ``server_credential_parameter``.
            owner: The signed-in user, recorded on a saved target, or None when sign-in is off.
            recipes_source: Where saved entries are stored, or None for the default folder.
            server_credentials: The server credentials an administrator lets users pick.
            check_health: Whether to health check a target before registering it. Restoring saved targets at
                startup leaves this off, so a start doesn't send requests to every saved target.

        Returns:
            TargetInstance with the new target's details.

        Raises:
            ValueError: If the target type is not registered, ``params`` carries an
                ``auth_mode`` that conflicts with the request-level choice, identity or
                no-key auth is requested but unsupported by the target type, or a target that
                uploads local files is requested with its upload folder or while
                the server configures none, a private target is requested without
                registering it, a target that isn't private would use the caller's private
                targets, the name is taken, or the server credential isn't listed or set, the endpoint
                isn't its endpoint, or the headers would change how its key is sent. Construction errors
                (unknown params, incompatible inner targets, unrecognized identity endpoints) are raised by
                the registry / target classes.
            PermissionError: If a non-administrator enables a target's model code execution, or
                creates a target that would fall back to this server's own credentials through
                ``server_credential_parameter`` or send them to an endpoint the caller sets, or a private
                target is requested without a signed-in caller.
            NotSaveableError: If a target to save would hold or use a credential, or uses a Temporary target.
            SavedEntryConflictError: If a target to save has the name of a registered or saved target.
            SavedEntryStorageError: If a target to save can't be written to storage.
            TargetUnhealthyError: With ``check_health``, if the provider rejects the target's credentials, has no
                such model or deployment, or can't be reached. Nothing is registered or saved.
        """
        target, _ = await self._create_target_async(
            request=request,
            upload_directory=upload_directory,
            is_admin=is_admin,
            owner=owner,
            recipes_source=recipes_source,
            server_credentials=server_credentials,
            check_health=check_health,
        )
        return target

    async def save_target_async(
        self,
        *,
        request: CreateTargetRequest,
        upload_directory: str | None,
        is_admin: bool,
        owner: SavedEntryOwner | None,
        recipes_source: str | None,
        server_credentials: Sequence[ServerCredential],
        expected_version: str,
        build_unregistered: SavedEntryBuilder,
        check_health: bool = False,
        require_same_identity: bool = False,
    ) -> SavedEntryWrite:
        """
        Build the target a create request with ``persist`` describes, as creating it does, and save it in place of the
        saved target read at ``expected_version``.

        Args:
            request (CreateTargetRequest): The target to save.
            upload_directory (str | None): Folder the server lets API-created targets upload files from, or None.
            is_admin (bool): Whether the caller is an administrator, which some settings take, as for a new target.
            owner (SavedEntryOwner | None): Who saved the target, or None to keep who did.
            recipes_source (str | None): Where saved entries are stored, or None for the default folder.
            server_credentials (Sequence[ServerCredential]): The server credentials an administrator lets users pick.
            expected_version (str): The version of the saved recipe it replaces, as the caller read it.
            build_unregistered (SavedEntryBuilder): Builds a saved entry as restore does, to check the saved
                entries that use the target.
            check_health (bool): Whether to first send the built target one test request, as creating a target does,
                because it replaces the running one. Defaults to False, for a target that's only saved.
            require_same_identity (bool): Whether to refuse settings that would change the running target's identity,
                before the test request. Defaults to False.

        Returns:
            SavedEntryWrite: The recipe as written, and whether the target runs.

        Raises:
            ValueError: If the new settings aren't valid, as for a new target.
            PermissionError: If the new settings need an administrator, as for a new target.
            NotSaveableError: If the target would hold or use a credential, or uses a Temporary target.
            SavedEntryConflictError: If an entry other than the saved target has the name, or the new settings
                conflict with another entry.
            SavedEntryStorageError: If saved entries can't be read or written.
            RegistryEntryChangedError: If the saved target changed since ``expected_version``, or with
                ``require_same_identity``, another save replaced the running one after its identity was compared.
            TargetIdentityChangeError: With ``require_same_identity``, if the new settings would change the running
                target's identity. Nothing is saved or replaced.
            TargetUnhealthyError: With ``check_health``, if a test request shows the target can't be used. Nothing is
                saved or replaced.
        """
        _, written = await self._create_target_async(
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
        assert written is not None  # a create request with persist saves the target
        return written

    async def _create_target_async(
        self,
        *,
        request: CreateTargetRequest,
        upload_directory: str | None,
        is_admin: bool,
        owner: SavedEntryOwner | None,
        recipes_source: str | None,
        server_credentials: Sequence[ServerCredential],
        expected_version: str | None = None,
        build_unregistered: SavedEntryBuilder | None = None,
        check_health: bool = False,
        require_same_identity: bool = False,
    ) -> tuple[TargetInstance | UnregisteredTarget, SavedEntryWrite | None]:
        """
        Create a target as ``create_target_async`` describes, or for an edit, save it in place of a saved one.

        Returns:
            tuple[TargetInstance | UnregisteredTarget, SavedEntryWrite | None]: The target, and what a save wrote, or
                None for a target that isn't saved.
        """
        if request.private and not request.register_instance:
            raise ValueError("A private target must be registered; set register=true.")
        if request.private and get_caller_principal() is None:
            raise PermissionError("A private target needs a signed-in caller to own it.")
        target_cls, params = await self._requested_params_async(
            request=request, source=request.source, upload_directory=upload_directory, is_admin=is_admin
        )
        listed = self._listed_credential(
            request=request, target_cls=target_cls, params=params, server_credentials=server_credentials
        )
        if request.persist:
            params = await prepare_saved_params_async(
                registry=self._registry,
                type_name=request.type,
                cls=target_cls,
                params=params,
                auth_mode=request.auth_mode,
                listed_credential_parameter=listed[0] if listed is not None else None,
            )
        target_registry_name = request.name
        if request.register_instance:
            assert target_registry_name is not None  # the request requires a name to register a target
            if request.persist:
                check_saved_name_available(
                    instances=self._registry.instances, name=target_registry_name, expected_version=expected_version
                )
            else:
                self._registry.instances.validate_name_available(target_registry_name)
        if (
            request.source
            and type(
                self._registry.resolve_source(
                    name=request.source.source_name, identifier_hash=request.source.source_hash
                )
            )
            is not target_cls
        ):
            raise ValueError("The source target type does not match the requested type")
        with record_private_references() as private_references:
            target_obj = (
                await self.build_from_source_async(request.source)
                if request.source
                else await self._construct_async(
                    target_type=request.type, target_cls=target_cls, params=params, listed=listed
                )
            )
        if not request.register_instance:
            try:
                unregistered = UnregisteredTarget(
                    identifier=TargetIdentifier.from_component_identifier(target_obj.get_identifier()),
                    capabilities=target_obj.capabilities,
                    generation_ranges=target_obj.generation_ranges,
                )
                return unregistered, None
            finally:
                await release_component_async(target_obj)
        assert target_registry_name is not None  # the request requires a name to register a target
        try:
            creator = creator_metadata(
                name=target_registry_name,
                requested_private=request.private,
                private_references=private_references,
            )
            # The test request goes out only once the request is otherwise valid, and before anything is saved or
            # registered. The target records the result, so the response reports it in ``health``.
            written = None
            if request.persist:
                compared = None
                if require_same_identity:
                    compared = await self._refuse_identity_change_async(name=target_registry_name, target=target_obj)
                if check_health:
                    await _check_new_target_health_async(target_obj)
                async with hold_saved_entry_lock_async():
                    running = running_saved_entry(instances=self._registry.instances, name=target_registry_name)
                    if require_same_identity and running is not compared:
                        raise RegistryEntryChangedError(
                            f"Another save replaced target '{target_registry_name}' meanwhile. Look at it again before "
                            "changing it."
                        )
                    target, written = await self._save_and_register_async(
                        name=target_registry_name,
                        type_name=request.type,
                        target_cls=target_cls,
                        target_obj=target_obj,
                        auth_mode=request.auth_mode,
                        params=params,
                        server_credential=request.server_credential,
                        owner=owner,
                        recipes_source=recipes_source,
                        creator=creator,
                        expected_version=expected_version,
                        build_unregistered=build_unregistered,
                    )
            else:
                allowed = self._credential_updates_allowed(
                    requested=request.allow_credential_updates,
                    target=target_obj,
                    private=bool(creator.get(PRIVATE_METADATA_KEY)),
                )
                metadata = {**creator, **credential_update_metadata(allowed=allowed)}
                if check_health:
                    await _check_new_target_health_async(target_obj)
                entry = RegistryEntry(name=target_registry_name, instance=target_obj, metadata=metadata)
                target = self._build_instance_from_entry(entry, origin=RegistryEntryOrigin.TEMPORARY)
                self._registry.instances.register(target_obj, name=target_registry_name, metadata=entry.metadata)
        except Exception:
            await release_component_async(target_obj)
            raise
        if written is not None and not written.running:
            # An edit of an entry that isn't running only rewrote its file, so nothing holds what was built to check it.
            await release_component_async(target_obj)
        return target, written

    async def _refuse_identity_change_async(self, *, name: str, target: PromptTarget) -> RegistryEntry[Any] | None:
        """
        Refuse to give a running saved target another identity, which chats that use it are tied to.

        It waits for its turn among saves, since another one may have written its file but not replaced the running
        target yet.

        Returns:
            RegistryEntry[Any] | None: The running target it compared with, or None if none runs.

        Raises:
            TargetIdentityChangeError: If the target built with the new settings has another identity.
        """
        async with hold_saved_entry_lock_async():
            running = running_saved_entry(instances=self._registry.instances, name=name)
        if running is not None and running.instance.get_identifier().hash != target.get_identifier().hash:
            raise TargetIdentityChangeError(
                f"These settings change the identity of saved target '{name}', so chats that use it would need a new "
                "attack."
            )
        return running

    async def build_target_async(
        self,
        *,
        request: CreateTargetRequest,
        upload_directory: str | None = None,
        is_admin: bool = False,
        server_credentials: Sequence[ServerCredential] = (),
    ) -> PromptTarget:
        """
        Build the target a create request describes, with the checks creating it runs, without naming or registering it.

        An edit builds the saved targets that name the entry it changes this way, as restore builds them, to check
        that they still can be. The caller owns the target and releases it.

        Args:
            request (CreateTargetRequest): The target to build.
            upload_directory (str | None): The folder this server lets targets upload files from, or None. Defaults
                to None.
            is_admin (bool): Whether to build it as an administrator, which some settings take. Defaults to False.
            server_credentials (Sequence[ServerCredential]): The server credentials an administrator lets targets
                use. Defaults to none.

        Returns:
            PromptTarget: The built target.

        Raises:
            ValueError: If creating the target would refuse its type, parameters, auth mode, or server credential.
            PermissionError: If creating the target needs administrator access.
        """
        target_cls, params = await self._requested_params_async(
            request=request, source=None, upload_directory=upload_directory, is_admin=is_admin
        )
        listed = self._listed_credential(
            request=request, target_cls=target_cls, params=params, server_credentials=server_credentials
        )
        return await self._construct_async(
            target_type=request.type, target_cls=target_cls, params=params, listed=listed
        )

    async def _construct_async(
        self,
        *,
        target_type: str,
        target_cls: type[PromptTarget],
        params: dict[str, Any],
        listed: tuple[str, str] | None,
    ) -> PromptTarget:
        """
        Build a target from checked parameters without registering it.

        Creating, saving, and restoring a target, and an edit's check of the saved targets that name the entry it
        changes, all build here, so they build alike. A listed server credential's key reaches only the target being
        built; a saved recipe names the credential instead.

        Returns:
            PromptTarget: The target, which the caller owns.

        Raises:
            ValueError: If the registry or the target rejects the parameters.
        """
        return await self._registry.create_instance_async(
            name=target_type,
            params={**params, listed[0]: listed[1]} if listed is not None else params,
            external_input=True,
            allowed_path_params=self._allowed_path_params(target_cls=target_cls),
        )

    async def check_health_async(self, *, target_registry_name: str) -> TargetInstance | None:
        """
        Check now whether a registered target can be used, and return it with the result.

        A target whose class takes test requests is sent its test request even when health checks are turned off
        for runs, since the caller asked for it, and concurrent checks of the same target share it.

        Args:
            target_registry_name: The registry name of the target.

        Returns:
            TargetInstance | None: The target with the check's result in ``health``, or None if the caller can't see
                a target by that name.
        """
        entry = self._registry.instances.get_entry(target_registry_name)
        if entry is None:
            return None
        # Not every check's result is recorded on the target, such as a failed probe's, so the result itself answers.
        health = await check_target_health_async(target=entry.instance, max_age_seconds=0)
        return self._build_instance_from_entry(entry).model_copy(update={"health": health})

    async def check_saveability_async(
        self,
        *,
        request: TargetSaveabilityRequest,
        upload_directory: str | None = None,
        is_admin: bool = False,
        server_credentials: Sequence[ServerCredential] = (),
    ) -> SaveabilityResponse:
        """
        Say whether a target could be saved as asked, without building or saving it.

        Only the type, parameters, auth mode, and server credential are checked, first as creating the target checks
        them before it's built, then by the library's save checks. The name and registration options aren't checked,
        and the target isn't built, so its constructor's own checks don't run: no reason means the save checks pass,
        not that creating the target succeeds.

        Args:
            request: The target to check.
            upload_directory: Folder the server lets API-created targets upload files from,
                or None when the server configures none.
            is_admin: Whether the caller may create a target that runs model repository code or falls back
                to this server's own credentials through ``server_credential_parameter``.
            server_credentials: The server credentials an administrator lets users pick.

        Returns:
            SaveabilityResponse: Why the target can't be saved, or no reason when the save checks pass.

        Raises:
            ValueError: If creating the target would refuse its type, parameters, auth mode, or server credential.
            PermissionError: If creating the target needs administrator access the caller doesn't have.
        """
        target_cls, params = await self._requested_params_async(
            request=request, source=None, upload_directory=upload_directory, is_admin=is_admin
        )
        listed = self._listed_credential(
            request=request, target_cls=target_cls, params=params, server_credentials=server_credentials
        )
        try:
            await prepare_saved_params_async(
                registry=self._registry,
                type_name=request.type,
                cls=target_cls,
                params=params,
                auth_mode=request.auth_mode,
                listed_credential_parameter=listed[0] if listed is not None else None,
            )
        except NotSaveableError as error:
            return SaveabilityResponse(not_saveable_reason=error.cause)
        return SaveabilityResponse()

    @staticmethod
    def _listed_credential(
        *,
        request: TargetParametersRequest,
        target_cls: type[PromptTarget],
        params: dict[str, Any],
        server_credentials: Sequence[ServerCredential],
    ) -> tuple[str, str] | None:
        """
        Find the server credential a request picked, as the parameter that takes it and its key.

        Returns:
            tuple[str, str] | None: The parameter and the key, or None when the request picked none.

        Raises:
            ValueError: If the credential isn't listed or set, or the endpoint isn't the credential's.
        """
        if request.server_credential is None:
            return None
        try:
            return resolve_listed_credential(
                cls=target_cls,
                params=params,
                name=request.server_credential,
                server_credentials=server_credentials,
            )
        except SavedEntryRefusedError as error:
            raise ValueError(str(error)) from error

    async def _requested_params_async(
        self,
        *,
        request: TargetParametersRequest,
        source: SourceInstanceSpec | None,
        upload_directory: str | None,
        is_admin: bool,
    ) -> tuple[type[PromptTarget], dict[str, Any]]:
        """
        Check a create request as creating it does before the target is built, and return what to build it with.

        Returns:
            tuple[type[PromptTarget], dict[str, Any]]: The target class and its constructor parameters.

        Raises:
            ValueError: If the type isn't registered, the auth mode conflicts or isn't supported, the upload folder
                is given or missing, a GitHub token or an explicit connection field is missing.
            PermissionError: If the target needs administrator access the caller doesn't have.
        """
        if request.type not in self._registry:
            raise ValueError(
                f"Target type '{request.type}' not found. Available types: {self._registry.get_class_names()}"
            )

        target_cls = self._registry.get_class(request.type)
        params: dict[str, Any] = dict(request.params)

        # auth_mode is also a constructor parameter, so the registry would otherwise accept it
        # inside params as a second, competing channel that bypasses the checks below.
        params_auth_mode = params.get(_AUTH_MODE_PARAM)
        if params_auth_mode is not None and params_auth_mode != request.auth_mode:
            raise ValueError(
                f"Conflicting authentication modes: request auth_mode is '{request.auth_mode}' but "
                f"params['{_AUTH_MODE_PARAM}'] is '{params_auth_mode}'. Set the request-level auth_mode only."
            )

        if request.auth_mode == "identity":
            if "identity" not in target_cls.supported_auth_modes:
                raise ValueError(f"Target type '{request.type}' does not support identity-based authentication.")
            # Omitting the key alone is ambiguous — every auth resolver reads the api-key env var
            # when no key is passed — so also state the choice explicitly where the target accepts it.
            params.pop("api_key", None)
            # Omit any other parameter the registry metadata marks as conflicting with
            # identity-based auth (e.g. AzureBlobStorageTarget's sas_token), so a caller
            # can't silently override the selected auth mode by also supplying it.
            metadata = await asyncio.to_thread(self._registry.get_registered_class_metadata, request.type)
            if metadata is not None:
                for parameter in metadata.parameters:
                    if parameter.identity_conflicting:
                        params.pop(parameter.name, None)

        if request.auth_mode == "none":
            if "none" not in target_cls.supported_auth_modes:
                raise ValueError(f"Target type '{request.type}' does not support no-key authentication.")
            params.pop("api_key", None)

        params.update(target_cls.get_auth_mode_parameters(auth_mode=request.auth_mode))
        self._clean_credentials(target_type=request.type, params=params)
        self._apply_upload_directory(
            target_type=request.type, target_cls=target_cls, params=params, upload_directory=upload_directory
        )

        if issubclass(target_cls, GitHubCopilotTarget):
            github_token = params.get("github_token")
            if github_token is None:
                github_token = default_values.get_non_required_value(
                    env_var_name=target_cls.GITHUB_TOKEN_ENVIRONMENT_VARIABLE
                )
            if not isinstance(github_token, str) or not github_token.strip():
                raise ValueError(
                    "GitHub Copilot requires a GitHub token in CoPyRIT. Enter GitHub Token or configure "
                    "GITHUB_TOKEN for this CoPyRIT instance through its environment or loaded .env/.env.local files."
                )

        permission_params = params
        if source is not None:
            source_target = self._registry.resolve_source(name=source.source_name, identifier_hash=source.source_hash)
            permission_params = {
                **self._registry.get_reconstruction_parameters(source_target),
                **source.params,
            }
        metadata = await asyncio.to_thread(self._registry.get_registered_class_metadata, request.type)
        if metadata is not None:
            missing: list[str] = []
            for parameter in self._project_target_parameters(target_type=request.type, parameters=metadata.parameters):
                value = permission_params.get(parameter.name)
                if parameter.required and (value is None or isinstance(value, str) and not value.strip()):
                    missing.append(parameter.name)
            if missing:
                raise ValueError(
                    f"Target type '{request.type}' requires explicit connection fields: {', '.join(missing)}. "
                    "Supply these fields explicitly, or select an environment-initialized registered target."
                )
        await self._enforce_code_execution_permission_async(
            target_type=request.type, params=permission_params, is_admin=is_admin
        )
        self._enforce_server_credential_permission(
            target_type=request.type, params=permission_params, is_admin=is_admin
        )
        # A copy keeps its source's endpoint and credentials, so only a new target can choose where they go.
        if source is None:
            self._enforce_server_fallback_permission(
                request=request, target_cls=target_cls, params=params, is_admin=is_admin
            )
        return target_cls, params

    async def update_credentials_async(
        self, *, target_registry_name: str, request: UpdateTargetCredentialsRequest
    ) -> TargetInstance | None:
        """
        Replace a target's API key or request headers in place.

        Only a target created with credential updates allowed can be updated: a private one by its owner (no
        one else can see it), and a shared one by anyone signed in. Saved targets can't be updated. The
        registered target keeps its name, identity, configuration, detected capabilities, and authentication
        mode; everything holding it, such as a round robin or a scorer, sends the new values with its next
        request. Whether the provider accepted the credentials becomes unknown until the next request. Values
        are never included in errors.

        Args:
            target_registry_name: The registry name of the target.
            request: The new API key and headers, and the visibility the caller expects.

        Returns:
            TargetInstance | None: The updated target, or None if the caller can't see a target by that name.

        Raises:
            ValueError: If a value is blank or can't be sent, a header controls how requests are sent, the target
                type can't update its credentials, or the change would alter how the target authenticates.
            PermissionError: If no caller is signed in, the target is saved, or it doesn't allow credential
                updates.
            CredentialUpdateConflictError: If the target's visibility isn't the one the request expects.
        """
        entry = self._registry.instances.get_entry(target_registry_name)
        if entry is None:
            return None
        if get_caller_principal() is None:
            raise PermissionError("Updating a target's credentials needs a signed-in caller.")
        if SAVED_ENTRY_METADATA_KEY in entry.metadata:
            raise PermissionError(f"Target '{target_registry_name}' is saved, so its credentials can't be updated.")
        if not allows_credential_updates(entry):
            raise PermissionError(
                f"Target '{target_registry_name}' doesn't allow credential updates. Ask whoever created it, or "
                "create your own target."
            )
        private = is_private_entry(entry)
        if request.private is not None and request.private != private:
            visibility = "private" if private else "shared"
            raise CredentialUpdateConflictError(
                f"Target '{target_registry_name}' is {visibility}, not the target you expected, so its credentials "
                "weren't changed."
            )
        entry.instance.update_credentials(api_key=request.api_key, headers=request.headers)
        return self._build_instance_from_entry(entry)

    @staticmethod
    def _credential_updates_allowed(*, requested: bool | None, target: PromptTarget, private: bool) -> bool:
        """
        Decide whether a new target's credentials can be updated through the API.

        Args:
            requested (bool | None): The request's choice, or None for the default.
            target (PromptTarget): The new target.
            private (bool): Whether the new target is private.

        Returns:
            bool: The request's choice, or by default whether the target is private and its type can update.

        Raises:
            ValueError: If the request allows updates for a target that can't make them.
        """
        if requested is None:
            return private and target.supports_credential_updates
        if requested and not target.supports_credential_updates:
            raise ValueError(
                f"This {type(target).__name__} can't update its credentials, so allow_credential_updates can't be true."
            )
        return requested

    def _clean_credentials(self, *, target_type: str, params: dict[str, Any]) -> None:
        """
        Strip surrounding whitespace from supplied credentials and refuse ones that can't be sent.

        A pasted key often ends with a newline, which can't go into an HTTP header; the HTTP library's error
        would quote the key into results everyone can read. Blank values are left for the target to handle.

        Args:
            target_type (str): Registered target class name.
            params (dict[str, Any]): Constructor parameters, updated in place.

        Raises:
            ValueError: If a credential contains a control character. The message names only the parameter.
        """
        for name in self._registry.get_credential_parameter_names(target_type):
            value = params.get(name)
            if isinstance(value, str) and value.strip():
                params[name] = clean_credential_value(value, name=name)

    async def _save_and_register_async(
        self,
        *,
        name: str,
        type_name: str,
        target_cls: type[PromptTarget],
        target_obj: PromptTarget,
        auth_mode: AuthMode,
        params: dict[str, Any],
        server_credential: str | None,
        owner: SavedEntryOwner | None,
        recipes_source: str | None,
        creator: Mapping[str, Any],
        expected_version: str | None = None,
        build_unregistered: SavedEntryBuilder | None = None,
    ) -> tuple[TargetInstance, SavedEntryWrite]:
        """
        Save the target's recipe through the registry library, then return the saved target and what was written.

        The recipe names the class by the registry name the request used, which restore looks up, and keeps the
        auth mode apart from the parameters, as the create request does. The registered entry also keeps the
        creator metadata from ``creator_metadata``.

        Returns:
            tuple[TargetInstance, SavedEntryWrite]: The saved target, and what the save wrote.

        Raises:
            SavedEntryConflictError: If a saved or registered target already has the name.
            SavedEntryStorageError: If the recipe can't be written, or can't be deleted after registering failed.
        """
        target = self._build_instance_from_entry(
            RegistryEntry(name=name, instance=target_obj, metadata=dict(creator)), origin=RegistryEntryOrigin.SAVED
        )
        auth_parameters = target_cls.get_auth_mode_parameters(auth_mode=auth_mode)
        written = await save_then_register_async(
            kind=RegistryRecipeKind.TARGETS,
            name=name,
            recipe=ComponentRecipe(
                class_module=target_cls.__module__,
                class_name=type_name,
                auth_mode=auth_mode,
                params={key: value for key, value in params.items() if key not in auth_parameters},
                server_credential=server_credential,
                owner=owner,
            ),
            register=lambda metadata, replacing: register_saved_entry(
                instances=self._registry.instances,
                instance=target_obj,
                name=name,
                metadata={**creator, **metadata},
                replacing=replacing,
            ),
            source=recipes_source,
            expected_version=expected_version,
            instance=target_obj,
            build_unregistered=build_unregistered,
        )
        return target, written

    async def _enforce_code_execution_permission_async(
        self, *, target_type: str, params: dict[str, Any], is_admin: bool
    ) -> None:
        """
        Require administrator access when a target's model-code-execution parameter resolves true.

        A target names the boolean parameter that runs model repository code through
        ``code_execution_parameter``. The supplied value is coerced through the registry (so the
        textual boolean forms the catalog accepts are honored) and written back, so the permission
        check and the constructor agree and a value the registry cannot interpret as a boolean is
        rejected before construction rather than reaching the loader as a truthy non-boolean.

        Args:
            target_type (str): Registered target class name.
            params (dict[str, Any]): Constructor parameters, updated in place with the coerced value.
            is_admin (bool): Whether the caller may enable model code execution.

        Raises:
            ValueError: If the parameter value cannot be coerced to a boolean, or the target names a
                model-code-execution parameter that the registry does not expose (so the check would
                otherwise be skipped silently).
            PermissionError: If the parameter resolves true and the caller is not an administrator.
        """
        parameter_name = self._registry.get_class(target_type).code_execution_parameter
        if parameter_name is None:
            return
        metadata = await asyncio.to_thread(self._registry.get_registered_class_metadata, target_type)
        parameter = next((p for p in (metadata.parameters if metadata else ()) if p.name == parameter_name), None)
        if parameter is None:
            raise ValueError(
                f"Target type '{target_type}' names '{parameter_name}' as its model-code-execution parameter, "
                "but the registry does not expose it, so the administrator requirement cannot be enforced."
            )
        if parameter_name in params:
            params[parameter_name] = parameter.coerce_value(params[parameter_name])
            enabled = bool(params[parameter_name])
        else:
            enabled = bool(parameter.default)
        if enabled and not is_admin:
            raise PermissionError(
                f"Creating '{target_type}' with '{parameter_name}' enabled runs model repository code and "
                "requires administrator access."
            )

    def _enforce_server_credential_permission(
        self, *, target_type: str, params: dict[str, Any], is_admin: bool
    ) -> None:
        """
        Require administrator access when a target would authenticate with the server's own credentials.

        A target names the parameter a caller supplies to authenticate with their own credential
        through ``server_credential_parameter`` (e.g. ``"sas_token"``). When the caller does not
        supply it, the target falls back to the server's stored credentials (an ambient managed
        identity or a server-configured token), so a non-administrator could otherwise point those
        credentials at a resource of their choice. The check runs after identity-mode normalization
        has removed any conflicting credential, so an identity-mode request is covered too.

        Args:
            target_type (str): Registered target class name.
            params (dict[str, Any]): Constructor parameters after auth-mode normalization.
            is_admin (bool): Whether the caller may use the server's stored credentials.

        Raises:
            PermissionError: If the caller supplied no credential and is not an administrator.
        """
        parameter_name = self._registry.get_class(target_type).server_credential_parameter
        if parameter_name is None:
            return
        if not params.get(parameter_name) and not is_admin:
            raise PermissionError(
                f"Creating '{target_type}' without '{parameter_name}' authenticates with this server's stored "
                f"credentials and requires administrator access. Create it with 'api_key' authentication and your "
                f"own '{parameter_name}', or ask an administrator."
            )

    @staticmethod
    def _enforce_server_fallback_permission(
        *,
        request: TargetParametersRequest,
        target_cls: type[PromptTarget],
        params: dict[str, Any],
        is_admin: bool,
    ) -> None:
        """
        Keep this server's credentials away from a destination a non-administrator chooses.

        A target sent to a destination the caller sets (``destination_parameters``) would otherwise take
        credentials from this server: an empty ``server_fallback_parameters`` value read from the environment,
        or headers its client reads from ``server_header_variables``. For a non-administrator, a fallback with
        a value that turns it off is set to that value, and any other is refused. A server credential an
        administrator listed is only sent to its endpoint, so the parameter it fills isn't a fallback.

        Args:
            request (TargetParametersRequest): The create request, for its type, auth mode, and server credential.
            target_cls (type[PromptTarget]): The target class.
            params (dict[str, Any]): Constructor parameters after auth-mode normalization, updated in place.
            is_admin (bool): Whether the caller may send this server's credentials to a destination they choose.

        Raises:
            PermissionError: If a non-administrator sets a destination and the target would send a credential
                from this server there.
        """
        if is_admin or not any(_has_value(params.get(name)) for name in target_cls.destination_parameters):
            return
        for variable in target_cls.server_header_variables:
            if os.environ.get(variable):
                raise PermissionError(
                    f"This server sets {variable}, which '{request.type}' sends with every request, so creating "
                    "it with a destination you choose requires administrator access."
                )
        if request.auth_mode == "none":
            return
        listed = target_cls.listed_credential_parameters
        provided = listed[0] if listed is not None and request.server_credential is not None else None
        for name, turned_off in target_cls.server_fallback_parameters.items():
            if name == provided or _has_value(params.get(name)):
                continue
            if turned_off is not None:
                params[name] = turned_off
            elif request.auth_mode != "identity":
                raise PermissionError(
                    f"Creating '{request.type}' without '{name}' sends this server's stored credential to the "
                    f"destination you choose and requires administrator access. Supply your own '{name}', pick a "
                    "server credential, or ask an administrator."
                )


def _has_value(value: object) -> bool:
    """
    Return whether a parameter value is set, as the credential resolvers read it.

    Returns:
        bool: True unless the value is falsy, such as None, ``False``, ``0``, or ``{}``, or a blank string.
    """
    return bool(value.strip()) if isinstance(value, str) else bool(value)


class CredentialUpdateConflictError(ValueError):
    """A credential update refused because the target isn't the one the caller expected."""


async def _check_new_target_health_async(target: PromptTarget) -> None:
    """
    Send a new target one test request, unless health checks are off, and refuse it if it can't be used.

    Raises:
        TargetUnhealthyError: If the provider rejects the target's credentials, has no such model or deployment, or
            can't be reached.
    """
    await ensure_targets_healthy_async(targets=[target])


@lru_cache(maxsize=1)
def get_target_service() -> TargetService:
    """
    Get the global target service instance.

    Returns:
        The singleton TargetService instance.
    """
    return TargetService()
