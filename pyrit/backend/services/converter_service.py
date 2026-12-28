# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Converter service for managing converter instances.

Handles creation, retrieval, and preview of converters.
Uses ConverterRegistry as the source of truth for instances.

Converters can be:
- Created via API request (instantiated from request params, then registered)
- Retrieved from registry (pre-registered at startup or created earlier)
"""

import asyncio
import base64
import binascii
import hashlib
import hmac
import mimetypes
import secrets
import uuid
from contextlib import suppress
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import aiofiles
import aiofiles.os

from pyrit.backend.mappers import converter_object_to_instance
from pyrit.backend.mappers.attack_mappers import resolve_client_media_url_async
from pyrit.backend.models import (
    ConverterInstance,
    ConverterInstanceListResponse,
    ConverterPreviewRequest,
    ConverterPreviewResponse,
    ConverterTypeEntry,
    ConverterTypeResponse,
    CreateConverterRequest,
    PreviewStep,
)
from pyrit.backend.models.common import SaveabilityResponse
from pyrit.backend.models.converters import (
    ConverterSaveabilityRequest,
    UnregisteredConverter,
)
from pyrit.backend.services.component_lifecycle import construct_component_async
from pyrit.backend.services.media_persistence import (
    persist_media_value_async,
    results_container_url,
    validate_blob_media_url,
)
from pyrit.common.azure_storage import is_azure_blob_uri
from pyrit.memory import data_serializer_factory
from pyrit.models import ConverterIdentifier, MessagePiece, Parameter, PromptDataType
from pyrit.models.catalog import (
    ComponentRecipe,
    RegistryEntryOrigin,
    RegistryRecipeKind,
    SavedEntryOwner,
)
from pyrit.models.component_spec import SourceInstanceSpec
from pyrit.prompt_normalizer import ConverterConfiguration, PromptNormalizer
from pyrit.registry import (
    ConverterRegistry,
    NotSaveableError,
    SavedEntryBuilder,
    SavedEntryWrite,
    check_saved_name_available,
    copied_entry_name,
    creator_metadata,
    delete_registry_entry_async,
    get_class_saveability,
    prepare_saved_copy_params_async,
    prepare_saved_params_async,
    record_private_references,
    register_saved_entry,
    save_then_register_async,
)
from pyrit.registry.instance_registry import registry_entry_origin
from pyrit.registry.registry import Reconstructable

_OWNED_ARTIFACT_PATHS_KEY = "owned_artifact_paths"
_DEFAULT_UPLOAD_EXTENSION = ".bin"


class ConverterService:
    """
    Service for managing converter instances.

    Uses ConverterRegistry as the sole source of truth.
    API metadata is derived from the converter objects.
    """

    def __init__(self) -> None:
        """Initialize the converter service."""
        self._registry = ConverterRegistry.get_registry_singleton()
        self._upload_directory = TemporaryDirectory(prefix="pyrit-registry-uploads-")
        self._upload_path = Path(self._upload_directory.name).resolve()
        self._artifact_lock = asyncio.Lock()
        self._provenance_key = secrets.token_bytes(32)

    def _build_instance_from_object(
        self, *, converter_id: str, converter_obj: Any, origin: RegistryEntryOrigin | None = None
    ) -> ConverterInstance:
        """
        Build a ConverterInstance from a registry object.

        Project identity and editable source settings without changing the converter.

        Returns:
            ConverterInstance with identity, catalog metadata, and source-specific defaults.
        """
        metadata = self._registry.get_registered_class_metadata(converter_obj.__class__.__name__)
        description = metadata.class_description or None if metadata else None
        result = converter_object_to_instance(
            converter_id=converter_id,
            converter_obj=converter_obj,
            is_llm_based=metadata.is_llm_based if metadata else False,
            description=description,
            origin=origin,
        )
        if isinstance(converter_obj, Reconstructable):
            try:
                inputs = self._registry.get_reconstruction_parameters(converter_obj)
                result.reconstructable = True
                from pyrit.registry.resolution import project_parameter_value

                for parameter in metadata.parameters if metadata else []:
                    if not parameter.is_external_input or parameter.sensitive or parameter.copy_locked:
                        continue
                    try:
                        value = project_parameter_value(
                            parameter=parameter, value=inputs.get(parameter.name, parameter.default)
                        )
                    except (ValueError, TypeError):
                        continue
                    result.parameters.append(parameter.for_external_catalog().model_copy(update={"default": value}))
            except ValueError as exc:
                result.reconstruction_error = str(exc)
        return result

    # ========================================================================
    # Public API Methods
    # ========================================================================

    async def close_async(self) -> None:
        """Remove this backend's temporary inputs after requests have stopped."""
        owned_entries = [
            entry
            for entry in self._registry.instances.get_all_instances_of_every_owner()
            if any(path.is_relative_to(self._upload_path) for path in self._get_owned_artifact_paths(entry.metadata))
        ]
        await asyncio.to_thread(self._upload_directory.cleanup)
        for entry in owned_entries:
            # Holding the entry removes it whoever owns it.
            self._registry.instances.unregister(entry.name, expected_entry=entry)

    async def list_converters_async(self) -> ConverterInstanceListResponse:
        """
        List all converter instances.

        Returns:
            ConverterInstanceListResponse containing all registered converters.
        """
        items = [
            self._build_instance_from_object(
                converter_id=entry.name, converter_obj=entry.instance, origin=registry_entry_origin(entry.metadata)
            )
            for entry in self._registry.instances.get_all_instances()
        ]
        return ConverterInstanceListResponse(items=items)

    async def list_converter_types_async(self) -> ConverterTypeResponse:
        """
        List all available converter types from the converter class registry.

        Returns every converter that external callers can build, with only the
        parameters they may supply, each described in the form callers send it;
        converters that need a Python object for a required parameter are left out.
        Each says why a converter of its type can't be saved, if it can't.
        Deciding which entries to surface to a user is a presentation concern owned
        by the caller (e.g. the frontend), not this service.

        Returns:
            ConverterTypeResponse containing all available converter classes.
        """
        items: list[ConverterTypeEntry] = [
            ConverterTypeEntry(
                converter_type=metadata.class_name,
                supported_input_types=list(metadata.supported_input_types),
                supported_output_types=list(metadata.supported_output_types),
                parameters=[
                    parameter.for_external_catalog() for parameter in metadata.parameters if parameter.is_external_input
                ],
                is_llm_based=metadata.is_llm_based,
                description=metadata.class_description or None,
                not_saveable_reason=self._get_not_saveable_reason(converter_type=metadata.class_name),
            )
            for metadata in self._registry.get_all_registered_class_metadata()
            if all(parameter.is_external_input for parameter in metadata.parameters if parameter.required)
        ]

        return ConverterTypeResponse(items=items)

    def _get_not_saveable_reason(self, *, converter_type: str) -> str | None:
        """
        Return why a converter of a type can't be saved, whatever its values, or None when it can be.

        Returns:
            str | None: The reason, or None when a converter of the type can be saved.
        """
        _, reason = get_class_saveability(registry=self._registry, type_name=converter_type)
        return reason or self._required_upload_refusal(converter_type=converter_type)

    async def get_converter_async(self, *, converter_id: str) -> ConverterInstance | None:
        """
        Get a converter instance by ID.

        Returns:
            ConverterInstance if found, None otherwise.
        """
        entry = self._registry.instances.get_entry(converter_id)
        if entry is None:
            return None
        return self._build_instance_from_object(
            converter_id=converter_id, converter_obj=entry.instance, origin=registry_entry_origin(entry.metadata)
        )

    def get_converter_object(self, *, converter_id: str) -> Any | None:
        """
        Get the actual converter object.

        Returns:
            The Converter object if found, None otherwise.
        """
        return self._registry.instances.get(converter_id)

    async def delete_converter_async(
        self,
        *,
        converter_id: str,
        expected_hash: str | None = None,
        recipes_source: str | None = None,
    ) -> bool:
        """
        Delete a converter of any origin, with its saved file if it was saved, and the uploaded files only it used.

        Args:
            converter_id (str): The converter's registry name.
            expected_hash (str | None): The identifier hash the caller read, or None to delete whatever has the name.
            recipes_source (str | None): Where saved entries are stored, or None for the default folder.

        Returns:
            bool: True when a converter was removed, otherwise False.

        Raises:
            RegistryEntryChangedError: If the converter isn't the one the caller read, or its saved file changed.
            RegistryEntryInUseError: If another saved entry names it.
            SavedEntryStorageError: If saved entries can't be read or written.
        """
        entry = await delete_registry_entry_async(
            kind=RegistryRecipeKind.CONVERTERS, name=converter_id, expected_hash=expected_hash, source=recipes_source
        )
        if entry is None:
            return False
        # The files go only once the converter is gone, so a refused delete keeps them. Other converters, including
        # other callers' private ones, can share them.
        async with self._artifact_lock:
            shared_paths = {
                path
                for other in self._registry.instances.get_all_instances_of_every_owner()
                for path in self._get_owned_artifact_paths(other.metadata)
            }
            await self._remove_owned_artifacts_async(
                paths=[path for path in self._get_owned_artifact_paths(entry.metadata) if path not in shared_paths]
            )
        return True

    async def create_converter_async(
        self,
        *,
        request: CreateConverterRequest,
        owner: SavedEntryOwner | None = None,
        recipes_source: str | None = None,
    ) -> ConverterInstance | UnregisteredConverter:
        """
        Create a new converter instance from API request.

        Instantiates the converter with the given type and params and builds the
        response before registering it, so a request that fails at any step leaves
        no registered converter and removes its uploaded files. A converter built from
        the caller's private target or converter is private to the caller too. With
        ``persist``, the converter is saved so it is restored at every start; otherwise
        it is Temporary.

        Args:
            request: The create converter request with type and params.
            owner: The signed-in user, recorded on a saved converter, or None when sign-in is off.
            recipes_source: Where saved entries are stored, or None for the default folder.

        Returns:
            ConverterInstance with the new converter's details.

        Raises:
            ValueError: If the converter type is not found or the registry name is
                unavailable.
            NotSaveableError: If a converter to save would hold a credential or use an uploaded file, or
                names a Temporary entry.
            SavedEntryConflictError: If a converter to save has the name of a registered or saved converter.
            SavedEntryStorageError: If a converter to save can't be written to storage.
        """
        if request.private and not request.register_instance:
            raise ValueError("A private converter must be registered; set register=true.")
        with record_private_references() as private_references:
            return await self._create_converter_recording_private_references_async(
                request=request, private_references=private_references, owner=owner, recipes_source=recipes_source
            )

    async def _create_converter_recording_private_references_async(
        self,
        *,
        request: CreateConverterRequest,
        private_references: dict[str, str],
        owner: SavedEntryOwner | None,
        recipes_source: str | None,
    ) -> ConverterInstance | UnregisteredConverter:
        """
        Create a converter while the private entries it uses are recorded in ``private_references``.

        Returns:
            ConverterInstance | UnregisteredConverter: The new converter's details.

        Raises:
            ValueError: If the converter type is not found or the registry name is unavailable.
        """
        if request.type not in self._registry:
            raise ValueError(f"Converter type '{request.type}' not found")
        if request.persist and request.name is not None:
            converter, _ = await self._save_converter_async(
                name=request.name,
                request=request,
                private_references=private_references,
                owner=owner,
                recipes_source=recipes_source,
            )
            return converter
        if request.register_instance:
            if request.name is None:
                raise ValueError("name is required when register=true")
            self._registry.instances.validate_name_available(request.name)
        source = (
            self._resolve_copy_source(converter_type=request.type, source_spec=request.source)
            if request.source
            else None
        )
        params, owned_paths = await self._persist_data_uri_params_async(
            converter_type=request.type,
            params=request.source.params if request.source else request.params,
        )
        try:
            # Uploads may have yielded to another request that took the name.
            if request.register_instance:
                if request.name is None:
                    raise ValueError("name is required when register=true")
                self._registry.instances.validate_name_available(request.name)
            converter_obj = await self._construct_async(
                converter_type=request.type, params=params, source=source, source_spec=request.source
            )
            if not request.register_instance:
                return UnregisteredConverter(
                    identifier=ConverterIdentifier.from_component_identifier(converter_obj.get_identifier())
                )
            if request.name is None:
                raise ValueError("name is required when register=true")
            converter = self._build_instance_from_object(
                converter_id=request.name, converter_obj=converter_obj, origin=RegistryEntryOrigin.TEMPORARY
            )
            # Do not inherit files while deletion is already removing them.
            async with self._artifact_lock:
                inherited_paths: list[Path] = []
                if request.source:
                    self._registry.resolve_source(
                        name=request.source.source_name, identifier_hash=request.source.source_hash
                    )
                    inherited_paths = [
                        path
                        for entry in self._registry.instances.get_all_instances()
                        if entry.instance is source
                        for path in self._get_owned_artifact_paths(entry.metadata)
                    ]
                creator = creator_metadata(
                    name=request.name, requested_private=request.private, private_references=private_references
                )
                self._registry.instances.register(
                    converter_obj,
                    name=request.name,
                    metadata={
                        _OWNED_ARTIFACT_PATHS_KEY: [str(path) for path in dict.fromkeys(owned_paths + inherited_paths)],
                        **creator,
                    },
                )
        except (Exception, asyncio.CancelledError):
            if request.register_instance:
                await self._remove_owned_artifacts_async(paths=owned_paths)
            raise
        finally:
            if not request.register_instance:
                await self._remove_owned_artifacts_async(paths=owned_paths)

        return converter

    async def build_converter_async(self, *, request: CreateConverterRequest) -> Any:
        """
        Build the converter a saved recipe's create request describes, as restore does, without registering it.

        A saved converter keeps no uploaded file, so an optional file left empty, as None or ``''``, means none, as
        restore builds it, and any other is refused. An edit builds the saved converters that name the entry it changes
        this way, to check that they still can be. The caller owns the converter.

        Args:
            request (CreateConverterRequest): The converter to build.

        Returns:
            Any: The built converter.

        Raises:
            ValueError: If the converter type is not found, a copy's converter isn't registered as named, a parameter
                is invalid, or the request holds an uploaded file.
        """
        if request.type not in self._registry:
            raise ValueError(f"Converter type '{request.type}' not found")
        source = (
            self._resolve_copy_source(converter_type=request.type, source_spec=request.source)
            if request.source
            else None
        )
        requested = request.source.params if request.source else request.params
        try:
            left_empty = self._refuse_saved_uploads(converter_type=request.type, params=requested)
        except NotSaveableError as error:
            # Only a saved recipe is built here, so the advice to create it without saving doesn't apply.
            raise ValueError(error.cause) from error
        return await self._construct_async(
            converter_type=request.type,
            params={name: None if name in left_empty else value for name, value in requested.items()},
            source=source,
            source_spec=request.source,
        )

    async def check_saveability_async(self, *, request: ConverterSaveabilityRequest) -> SaveabilityResponse:
        """
        Say whether a converter could be saved as asked, without building or saving it.

        Only the type and parameters are checked, by the checks saving runs before the converter is built. The name
        isn't checked, and the converter isn't built, so its constructor's own checks don't run: no reason means the
        save checks pass, not that creating the converter succeeds.

        Args:
            request (ConverterSaveabilityRequest): The converter to check.

        Returns:
            SaveabilityResponse: Why the converter can't be saved, or no reason when the save checks pass.

        Raises:
            ValueError: If the converter type is not found, or saving would refuse a parameter as invalid.
        """
        if request.type not in self._registry:
            raise ValueError(f"Converter type '{request.type}' not found")
        try:
            await self._prepare_saved_params_async(converter_type=request.type, params=request.params)
        except NotSaveableError as error:
            return SaveabilityResponse(not_saveable_reason=error.cause)
        return SaveabilityResponse()

    async def _prepare_saved_params_async(
        self, *, converter_type: str, params: dict[str, Any]
    ) -> tuple[type[Any], dict[str, Any]]:
        """
        Run the checks saving a converter runs before it's built, and return what to build and save it with.

        Saving and the saveability check both use this, so they can't disagree.

        Returns:
            tuple[type[Any], dict[str, Any]]: The converter class and the parameters to build and save it with.

        Raises:
            NotSaveableError: If the type needs an uploaded file, the converter would use one, or the library's save
                checks refuse its parameters.
            ValueError: If saving would refuse a parameter as invalid.
        """
        refusal = self._required_upload_refusal(converter_type=converter_type)
        if refusal is not None:
            raise NotSaveableError(refusal)
        # An optional file left empty means no file, so the converter is saved without it, as restore builds it.
        left_empty = self._refuse_saved_uploads(converter_type=converter_type, params=params)
        requested = {name: value for name, value in params.items() if name not in left_empty}
        converter_cls = self._registry.get_class(converter_type)
        saved_params = await prepare_saved_params_async(
            registry=self._registry, type_name=converter_type, cls=converter_cls, params=requested
        )
        return converter_cls, saved_params

    async def save_converter_async(
        self,
        *,
        request: CreateConverterRequest,
        owner: SavedEntryOwner | None,
        recipes_source: str | None,
        expected_version: str,
        build_unregistered: SavedEntryBuilder,
    ) -> SavedEntryWrite:
        """
        Build the converter a create request with ``persist`` describes, as creating it does, and save it in place of
        the saved converter read at ``expected_version``.

        Args:
            request (CreateConverterRequest): The converter to save.
            owner (SavedEntryOwner | None): Who saved the converter, or None to keep who did.
            recipes_source (str | None): Where saved entries are stored, or None for the default folder.
            expected_version (str): The version of the saved recipe it replaces, as the caller read it.
            build_unregistered (SavedEntryBuilder): Builds a saved entry as restore does, to check the saved
                entries that use the converter.

        Returns:
            SavedEntryWrite: The recipe as written, and whether the converter runs.

        Raises:
            ValueError: If the converter type is not found, the converter a copy copies changed, or a parameter is
                invalid.
            NotSaveableError: If the converter would hold a credential or use an uploaded file, or names a Temporary
                entry.
            SavedEntryConflictError: If an entry other than the saved converter has the name, or the new settings
                conflict with another entry.
            SavedEntryStorageError: If saved entries can't be read or written.
        """
        if request.type not in self._registry:
            raise ValueError(f"Converter type '{request.type}' not found")
        assert request.name is not None  # a create request with persist has a name
        with record_private_references() as private_references:
            _, written = await self._save_converter_async(
                name=request.name,
                request=request,
                private_references=private_references,
                owner=owner,
                recipes_source=recipes_source,
                expected_version=expected_version,
                build_unregistered=build_unregistered,
            )
        return written

    async def _save_converter_async(
        self,
        *,
        name: str,
        request: CreateConverterRequest,
        private_references: dict[str, str],
        owner: SavedEntryOwner | None,
        recipes_source: str | None,
        expected_version: str | None = None,
        build_unregistered: SavedEntryBuilder | None = None,
    ) -> tuple[ConverterInstance, SavedEntryWrite]:
        """
        Build the requested converter, save its recipe, then register it as a saved entry, or for an edit, change it.

        It is built as restore builds it, with no file parameters, and the recipe names the class by
        the registry name the request used, which restore looks up.

        Returns:
            tuple[ConverterInstance, SavedEntryWrite]: The saved converter, and what the save wrote.

        Raises:
            NotSaveableError: If the converter would hold a credential or use an uploaded file, or names a
                Temporary entry.
            SavedEntryConflictError: If a saved or registered converter already has the name.
            SavedEntryStorageError: If the recipe can't be written, or can't be deleted after registering failed.
        """
        if request.source is not None:
            return await self._save_converter_copy_async(
                name=name,
                request=request,
                source_spec=request.source,
                private_references=private_references,
                owner=owner,
                recipes_source=recipes_source,
                expected_version=expected_version,
                build_unregistered=build_unregistered,
            )
        converter_cls, params = await self._prepare_saved_params_async(
            converter_type=request.type, params=request.params
        )
        check_saved_name_available(instances=self._registry.instances, name=name, expected_version=expected_version)
        converter_obj = await self._construct_async(converter_type=request.type, params=params)
        converter = self._build_instance_from_object(
            converter_id=name, converter_obj=converter_obj, origin=RegistryEntryOrigin.SAVED
        )
        creator = creator_metadata(name=name, requested_private=request.private, private_references=private_references)
        written = await save_then_register_async(
            kind=RegistryRecipeKind.CONVERTERS,
            name=name,
            recipe=ComponentRecipe(
                class_module=converter_cls.__module__, class_name=request.type, params=params, owner=owner
            ),
            source=recipes_source,
            register=lambda metadata, replacing: register_saved_entry(
                instances=self._registry.instances,
                instance=converter_obj,
                name=name,
                metadata={**creator, **metadata},
                replacing=replacing,
            ),
            expected_version=expected_version,
            instance=converter_obj,
            build_unregistered=build_unregistered,
        )
        return converter, written

    async def _save_converter_copy_async(
        self,
        *,
        name: str,
        request: CreateConverterRequest,
        source_spec: SourceInstanceSpec,
        private_references: dict[str, str],
        owner: SavedEntryOwner | None,
        recipes_source: str | None,
        expected_version: str | None = None,
        build_unregistered: SavedEntryBuilder | None = None,
    ) -> tuple[ConverterInstance, SavedEntryWrite]:
        """
        Build a copy of a registered converter with the requested changes, save it, then register it as saved.

        The recipe names the copied converter and holds only the changes, so the copy is rebuilt from that converter
        at every start and keeps where it sends requests and how it signs in. An optional file the changes leave
        empty is saved as None, so the copy comes back without its source's file.

        Returns:
            tuple[ConverterInstance, SavedEntryWrite]: The saved copy, and what the save wrote.

        Raises:
            NotSaveableError: If the copied converter is Temporary, or a change holds a credential, names a Temporary
                entry, or is an uploaded file.
            SavedEntryConflictError: If a saved or registered converter already has the name.
            SavedEntryStorageError: If the recipe can't be written, or can't be deleted after registering failed.
            ValueError: If the copied converter changed, isn't the requested type, or the changes are invalid.
        """
        converter_cls = self._registry.get_class(request.type)
        # A copy can't change its source's connection settings even unsaved, so that refusal comes first: the
        # refusals below say the copy can still be created without saving it.
        source = self._resolve_copy_source(converter_type=request.type, source_spec=source_spec)
        left_empty = self._refuse_saved_uploads(converter_type=request.type, params=source_spec.params)
        changes = {name: None if name in left_empty else value for name, value in source_spec.params.items()}
        source_name = copied_entry_name(registry=self._registry, kind=RegistryRecipeKind.CONVERTERS, source=source)
        check_saved_name_available(instances=self._registry.instances, name=name, expected_version=expected_version)
        converter_obj = await self._construct_async(
            converter_type=request.type, params=changes, source=source, source_spec=source_spec
        )
        # The library refuses any file parameter a recipe sets, even an empty one, so the emptied ones skip its checks
        # and are saved as None, which names no file.
        params = await prepare_saved_copy_params_async(
            registry=self._registry,
            type_name=request.type,
            cls=converter_cls,
            params={name: value for name, value in changes.items() if name not in left_empty},
        )
        params |= dict.fromkeys(sorted(left_empty))
        converter = self._build_instance_from_object(
            converter_id=name, converter_obj=converter_obj, origin=RegistryEntryOrigin.SAVED
        )
        creator = creator_metadata(name=name, requested_private=request.private, private_references=private_references)
        written = await save_then_register_async(
            kind=RegistryRecipeKind.CONVERTERS,
            name=name,
            recipe=ComponentRecipe(
                class_module=converter_cls.__module__,
                class_name=request.type,
                params=params,
                source=source_name,
                owner=owner,
            ),
            source=recipes_source,
            register=lambda metadata, replacing: register_saved_entry(
                instances=self._registry.instances,
                instance=converter_obj,
                name=name,
                metadata={**creator, **metadata},
                replacing=replacing,
            ),
            expected_version=expected_version,
            instance=converter_obj,
            build_unregistered=build_unregistered,
        )
        return converter, written

    async def preview_conversion_async(self, *, request: ConverterPreviewRequest) -> ConverterPreviewResponse:
        """
        Preview conversion through a converter pipeline.

        For non-text data types (image_path, audio_path, etc.), persists base64 data
        to a temporary file so converters can operate on file paths. Marked text
        regions use the request's delimiter settings for every stage.

        Returns:
            ConverterPreviewResponse with step-by-step conversion results.
        """
        original_value = request.original_value
        data_type = request.original_value_data_type

        # For path-based data types, resolve references or persist base64/data URIs.
        if str(data_type).endswith("_path"):
            result = await persist_media_value_async(
                value=original_value,
                data_type=data_type,
                # Preview historically derives data-URI extensions from the
                # declared prompt type; attack ingestion additionally accepts
                # explicit/data-URI MIME metadata.
                use_data_uri_mime_type=False,
                require_valid_base64_after_path_error=True,
                serializer_factory=data_serializer_factory,
            )
            original_value = result.value

        converters: list[tuple[str, str, Any]] = []
        owned_paths: list[Path] = []
        specs = request.converter_specs or [None] * len(request.converter_ids)
        try:
            for converter_id, spec in zip(request.converter_ids, specs, strict=True):
                if spec is None:
                    converters.extend(self._gather_converters(converter_ids=[converter_id]))
                    continue
                if spec.source_name != converter_id:
                    raise ValueError("A converter specification must match its pipeline source")
                source = self._registry.resolve_source(name=spec.source_name, identifier_hash=spec.source_hash)
                converter_type = type(source).__name__
                params, paths = await self._persist_data_uri_params_async(
                    converter_type=converter_type, params=spec.params
                )
                owned_paths.extend(paths)
                obj = await self._construct_async(
                    converter_type=converter_type, params=params, source=source, source_spec=spec
                )
                converters.append((converter_id, type(obj).__name__, obj))
            steps, final_value, final_type = await self._apply_converters_async(
                converters=converters,
                initial_value=original_value,
                initial_type=data_type,
                start_token=request.start_token,
                end_token=request.end_token,
            )
            for step, spec, (_, _, obj) in zip(steps, specs, converters, strict=True):
                if spec is not None:
                    step.source = spec
                    step.identifier = ConverterIdentifier.from_component_identifier(obj.get_identifier())
                    step.provenance = self._sign_identifier(step.identifier)
        finally:
            await self._remove_owned_artifacts_async(paths=owned_paths)

        return ConverterPreviewResponse(
            original_value=request.original_value,
            original_value_data_type=request.original_value_data_type,
            converted_value=final_value,
            converted_value_data_type=final_type,
            converted_value_url=steps[-1].output_value_url
            if steps
            else await resolve_client_media_url_async(value=final_value, data_type=final_type),
            steps=steps,
        )

    def _sign_identifier(self, identifier: ConverterIdentifier) -> str:
        payload = identifier.model_dump_json().encode()
        signature = hmac.new(self._provenance_key, payload, hashlib.sha256).hexdigest()
        return f"{signature}.{base64.urlsafe_b64encode(payload).decode()}"

    def read_provenance(self, token: str) -> ConverterIdentifier:
        """
        Validate preview-issued evidence without retaining a converter object.

        Returns:
            ConverterIdentifier: The preview's actual component identity.
        """
        try:
            signature, encoded = token.split(".", 1)
            payload = base64.b64decode(encoded, altchars=b"-_", validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("Invalid converter provenance") from exc
        expected = hmac.new(self._provenance_key, payload, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected):
            raise ValueError("Converter provenance is invalid or belongs to an earlier runtime; convert again")
        return ConverterIdentifier.model_validate_json(payload)

    def get_converter_objects_for_ids(self, *, converter_ids: list[str]) -> list[Any]:
        """
        Get converter objects for a list of IDs.

        Returns:
            List of converter objects in the same order as the input IDs.
        """
        converters = []
        for conv_id in converter_ids:
            conv_obj = self.get_converter_object(converter_id=conv_id)
            if conv_obj is None:
                raise ValueError(f"Converter instance '{conv_id}' not found")
            converters.append(conv_obj)
        return converters

    # ========================================================================
    # Private Helper Methods
    # ========================================================================

    def _upload_params(self, *, converter_type: str) -> dict[str, Parameter]:
        """
        Return the converter's ``Path`` and ``Path | str`` parameters, which callers send as uploads.

        Args:
            converter_type (str): The registered converter class name.

        Returns:
            dict[str, Parameter]: The upload parameters by name.
        """
        metadata = self._registry.get_registered_class_metadata(converter_type)
        if metadata is None:
            return {}
        return {
            parameter.name: parameter
            for parameter in metadata.parameters
            if parameter.is_path or parameter.is_path_or_str
        }

    def _required_upload_refusal(self, *, converter_type: str) -> str | None:
        """
        Return why a converter type that needs an uploaded file can't be saved.

        Args:
            converter_type (str): The registered converter class name.

        Returns:
            str | None: The reason, or None when the type needs no uploaded file.
        """
        if any(parameter.required for parameter in self._upload_params(converter_type=converter_type).values()):
            return "It needs an uploaded file, which saved converters can't keep yet."
        return None

    def _resolve_copy_source(self, *, converter_type: str, source_spec: SourceInstanceSpec) -> Any:
        """
        Find the converter a copy is made from, and refuse a copy that can't be made, saved or not.

        Returns:
            Any: The registered converter to copy.

        Raises:
            ValueError: If the converter is no longer registered as shown, isn't the requested type, or a change sets
                a connection setting a copy keeps from its source.
        """
        source = self._registry.resolve_source(name=source_spec.source_name, identifier_hash=source_spec.source_hash)
        if type(source) is not self._registry.get_class(converter_type):
            raise ValueError("The source converter type does not match the requested type")
        self._registry.refuse_copy_locked_changes(source=source, params=source_spec.params)
        return source

    async def _construct_async(
        self,
        *,
        converter_type: str,
        params: dict[str, Any],
        source: Any = None,
        source_spec: SourceInstanceSpec | None = None,
    ) -> Any:
        """
        Build a converter, or with ``source_spec`` a copy of ``source`` with its changes, without registering it.

        Creating, saving, restoring, and previewing a converter, and an edit's check of the saved converters that name
        the entry it changes, all build here, so they build alike. Each upload parameter in ``params`` must already
        hold a stored upload, an accepted blob URL, or None, so all of them are allowed.

        Returns:
            Any: The converter, which isn't registered.

        Raises:
            ValueError: If a parameter is invalid, or a copy isn't the one the caller was shown.
        """
        upload_names = frozenset(self._upload_params(converter_type=converter_type))
        if source_spec is None:
            return await construct_component_async(
                self._registry.create_instance_from_external_input,
                converter_type,
                params=params,
                allowed_path_params=upload_names,
            )
        converter_obj = await construct_component_async(
            self._registry.recreate_instance,
            source=source,
            params=params,
            external_input=True,
            allowed_path_params=upload_names,
        )
        if source_spec.effective_hash and converter_obj.get_identifier().hash != source_spec.effective_hash:
            raise ValueError("Temporary converter configuration has changed")
        return converter_obj

    def _refuse_saved_uploads(self, *, converter_type: str, params: dict[str, Any]) -> frozenset[str]:
        """
        Refuse an uploaded file a saved converter would keep, and return the optional files left empty.

        Returns:
            frozenset[str]: The optional upload parameters ``params`` leaves empty, which mean no file.

        Raises:
            NotSaveableError: If ``params`` holds an uploaded file.
        """
        upload_params = self._upload_params(converter_type=converter_type)
        left_empty = self._optional_uploads_left_empty(upload_params=upload_params, params=params)
        uploads = [parameter for parameter in upload_params if parameter in params and parameter not in left_empty]
        if uploads:
            raise NotSaveableError(f"Saved converters can't keep uploaded files yet ('{uploads[0]}').")
        return left_empty

    @staticmethod
    def _optional_uploads_left_empty(*, upload_params: dict[str, Parameter], params: dict[str, Any]) -> frozenset[str]:
        """
        Return the optional upload parameters that ``params`` leaves empty, as None or ``''``, which means no file.

        Saving and the Temporary create both use this, so an empty optional file means the same on both. An empty
        required upload isn't included, so it's refused as before.

        Args:
            upload_params (dict[str, Parameter]): The converter's upload parameters by name.
            params (dict[str, Any]): The constructor parameters from the request.

        Returns:
            frozenset[str]: The names of the optional upload parameters left empty.
        """
        return frozenset(
            name
            for name, parameter in upload_params.items()
            if not parameter.required and name in params and params[name] in (None, "")
        )

    async def _persist_data_uri_params_async(
        self,
        *,
        converter_type: str,
        params: dict[str, Any],
    ) -> tuple[dict[str, Any], list[Path]]:
        """
        Persist uploaded ``Path`` parameter values to managed local storage.

        The frontend file picker sends file contents as data URIs
        (e.g. ``data:image/png;base64,...``). A constructor parameter typed as ``Path``
        is therefore an *upload*: the decoded file is written to a local working
        directory this service owns, and the client never names a server path. Every
        ``Path`` parameter is handled the same way, so a converter opts in simply by
        declaring the type; there is no per-converter or per-parameter table.
        ``Path | str`` parameters also accept Azure Blob URLs, which pass through
        unchanged; with Azure Blob results storage they must name a file in the
        results container's media subdirectories. Their data-URI uploads use the
        same local storage. An optional file left empty (None or ``''``) means no
        file, as when saving, and is passed as None.

        Inputs remain local until converter deletion or backend shutdown, even with
        Azure-backed memory. Converter outputs still use the configured result storage.

        The set of constructor parameters (and their types) is sourced from the
        registry's derived ``Parameter`` metadata rather than re-introspecting the
        constructor signature, so the registry stays the single source of truth.

        Args:
            converter_type (str): The registered converter class name.
            params (dict[str, Any]): The raw constructor params from the request.

        Returns:
            tuple[dict[str, Any], list[Path]]: Updated parameters and the explicit
                set of request-created files owned by the future registry entry.

        Raises:
            ValueError: If a ``Path`` value is not a valid data URI, or an Azure Blob URL
                is outside the results container's media subdirectories.
        """
        path_params = self._upload_params(converter_type=converter_type)
        # None, not a left-out key, so a copy doesn't keep its source's file.
        left_empty = self._optional_uploads_left_empty(upload_params=path_params, params=params)

        result = {name: None if name in left_empty else value for name, value in params.items()}
        owned_paths: list[Path] = []
        try:
            for name, value in result.items():
                if name not in path_params:
                    continue
                if value is None:
                    continue
                parameter = path_params[name]
                if not isinstance(value, str) or not value.lower().startswith("data:"):
                    if parameter.is_path_or_str and isinstance(value, str) and is_azure_blob_uri(value):
                        container_url = results_container_url()
                        if container_url is not None:
                            result[name] = validate_blob_media_url(url=value, container_url=container_url)
                        continue
                    alternative = " or supplied as an Azure Blob URL" if parameter.is_path_or_str else ""
                    raise ValueError(f"Path parameter '{name}' must be uploaded as a data URI{alternative}")

                content, extension = self._decode_data_uri(parameter_name=name, data_uri=value)
                file_path = self._upload_path / f"{uuid.uuid4().hex}{extension}"
                async with aiofiles.open(file_path, "xb") as file:
                    owned_paths.append(file_path)
                    await file.write(content)
                result[name] = file_path
        except (Exception, asyncio.CancelledError):
            await self._remove_owned_artifacts_async(paths=owned_paths)
            raise

        return result, owned_paths

    @staticmethod
    def _decode_data_uri(*, parameter_name: str, data_uri: str) -> tuple[bytes, str]:
        """
        Decode one base64 data URI into raw content and the extension to store it under.

        Uploaded content is stored verbatim, whatever its type. PyRIT operators are
        trusted and every file type is a legitimate payload: uploading an HTML file so
        an attack can push it to a blob target is a valid operation. The only thing the
        server decides here is the file *name*, which is generated, so a declared MIME
        type can never influence where the upload lands. Restrictions on rendering
        untrusted content belong to the media route that serves it back, not to storage.

        Returns:
            tuple[bytes, str]: The decoded content and its file extension.

        Raises:
            ValueError: If the value is not a base64 data URI or its payload is not
                valid base64.
        """
        header, separator, payload = data_uri.partition(",")
        if not separator or not payload or not header.lower().startswith("data:"):
            raise ValueError(f"Path parameter '{parameter_name}' must be a base64 data URI")
        media_type, *parameters = header[len("data:") :].split(";")
        if (
            not parameters
            or any(
                "=" not in param or not param.partition("=")[0].strip() or not param.partition("=")[2].strip()
                for param in parameters[:-1]
            )
            or parameters[-1].strip().lower() != "base64"
        ):
            raise ValueError(f"Path parameter '{parameter_name}' must be a base64 data URI")

        try:
            content = base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Path parameter '{parameter_name}' contains invalid base64 data") from exc

        media_type = media_type.strip().lower()
        extension = mimetypes.guess_extension(media_type) if media_type else None
        return content, extension or _DEFAULT_UPLOAD_EXTENSION

    @staticmethod
    def _get_owned_artifact_paths(metadata: dict[str, Any]) -> list[Path]:
        """
        Read explicit artifact ownership from registry-entry metadata.

        Returns:
            list[Path]: Paths explicitly owned by the registry entry.
        """
        raw_paths = metadata.get(_OWNED_ARTIFACT_PATHS_KEY, [])
        if not isinstance(raw_paths, list) or not all(isinstance(path, str) for path in raw_paths):
            raise ValueError("Registry entry has invalid owned artifact metadata")
        return [Path(path) for path in raw_paths]

    async def _remove_owned_artifacts_async(self, *, paths: list[Path]) -> None:
        """Remove explicitly owned files, limited to the managed upload directory."""
        for path in paths:
            resolved_path = await asyncio.to_thread(path.resolve)
            try:
                resolved_path.relative_to(self._upload_path)
            except ValueError as exc:
                raise ValueError(f"Owned artifact path is outside the managed upload directory: {path}") from exc
            with suppress(FileNotFoundError):
                await aiofiles.os.remove(resolved_path)

    def _gather_converters(self, *, converter_ids: list[str]) -> list[tuple[str, str, Any]]:
        """
        Gather converters to apply from IDs.

        Returns:
            List of tuples (converter_id, converter_type, converter_obj).
        """
        converters: list[tuple[str, str, Any]] = []
        for conv_id in converter_ids:
            conv_obj = self.get_converter_object(converter_id=conv_id)
            if conv_obj is None:
                raise ValueError(f"Converter instance '{conv_id}' not found")
            conv_type = conv_obj.__class__.__name__
            converters.append((conv_id, conv_type, conv_obj))
        return converters

    async def _apply_converters_async(
        self,
        *,
        converters: list[tuple[str, str, Any]],
        initial_value: str,
        initial_type: PromptDataType,
        start_token: str = "⟪",
        end_token: str = "⟫",
    ) -> tuple[list[PreviewStep], str, PromptDataType]:
        """
        Collect preview steps using the normalizer's conversion-only path.

        Returns:
            Tuple of (steps, final_value, final_type).
        """
        if not converters:
            return [], initial_value, initial_type

        piece = MessagePiece(
            role="user",
            original_value=initial_value,
            original_value_data_type=initial_type,
            not_in_memory=True,
        )
        message = piece.to_message()
        normalizer = PromptNormalizer(start_token=start_token, end_token=end_token)
        steps: list[PreviewStep] = []

        for conv_id, conv_type, conv_obj in converters:
            input_value, input_type = piece.converted_value, piece.converted_value_data_type
            await normalizer.convert_values_async(
                converter_configurations=[ConverterConfiguration(converters=[conv_obj])],
                message=message,
            )

            steps.append(
                PreviewStep(
                    converter_id=conv_id,
                    converter_type=conv_type,
                    input_value=input_value,
                    input_data_type=input_type,
                    output_value=piece.converted_value,
                    output_data_type=piece.converted_value_data_type,
                    output_value_url=await resolve_client_media_url_async(
                        value=piece.converted_value, data_type=piece.converted_value_data_type
                    ),
                )
            )

        return steps, piece.converted_value, piece.converted_value_data_type


# ============================================================================
# Singleton
# ============================================================================


@lru_cache(maxsize=1)
def get_converter_service() -> ConverterService:
    """
    Get the global converter service instance.

    Returns:
        The singleton ConverterService instance.
    """
    return ConverterService()
