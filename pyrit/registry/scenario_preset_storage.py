# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Storage backends for scenario presets."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from pyrit.models import ScenarioDatasetSettings, ScenarioPreset, StoredPreset
from pyrit.models.saved_dataset_settings import convert_saved_dataset_settings, has_saved_dataset_fields
from pyrit.registry.file_document_storage import DocumentConflictError, FileDocumentStorage

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path
    from typing import Any

    DatasetDefaultsLookup = Callable[[Mapping[str, Any]], ScenarioDatasetSettings]

logger = logging.getLogger(__name__)


def _no_dataset_defaults(_: Mapping[str, Any]) -> ScenarioDatasetSettings:
    return ScenarioDatasetSettings()


class ScenarioPresetConflictError(DocumentConflictError):
    """A stored preset changed after the caller read it."""

    def __init__(
        self, *, name: str, expected_version: str | None, actual_version: str | None, action: str = "saved"
    ) -> None:
        """Initialize the error with the versions that failed to match."""
        super().__init__(
            name=name,
            expected_version=expected_version,
            actual_version=actual_version,
            label="Scenario preset",
            action=action,
        )


class ScenarioPresetStorage(FileDocumentStorage):
    """
    Read and write scenario presets as JSON documents.

    Storage is read through on every call rather than cached: the same directory or blob
    container is routinely shared between a notebook, the API, and a second process, and
    a cache would serve edits those callers can no longer see.

    Writes are guarded by an optimistic-concurrency check. Enforcing that check without a
    window for a second writer to slip through is the shared storage layer's job, so this
    class only serializes, validates, and names documents.
    """

    def __init__(self, *, source: str | None = None) -> None:
        """
        Initialize storage from a local directory or Azure Blob source URI.

        Args:
            source (str | None): Local directory or Azure Blob source URI. Defaults to
                ``scenario_presets`` under the PyRIT configuration directory.

        Raises:
            ValueError: If the source has an unsupported URI scheme.
        """
        super().__init__(
            source=source or str(self._get_default_storage_dir()),
            extension=".json",
            source_label="Scenario preset",
        )

    @staticmethod
    def _get_default_storage_dir() -> Path:
        """
        Get the default directory for storing presets.

        Returns:
            Path: Path to ``~/.pyrit/scenario_presets/``, created if needed.
        """
        # Deferred: importing pyrit.common.path triggers pyrit __init__.py
        from pyrit.common.path import CONFIGURATION_DIRECTORY_PATH

        presets_dir = CONFIGURATION_DIRECTORY_PATH / "scenario_presets"
        presets_dir.mkdir(parents=True, exist_ok=True)
        return presets_dir

    def get_preset_source(self, name: str) -> str:
        """
        Get the credential-free location of one stored preset.

        Returns:
            str: Local file path or Azure Blob URI for the preset.

        Raises:
            ValueError: If *name* is not a legal preset name.
        """
        return self._get_document_source(name)

    def list_presets(
        self, *, dataset_defaults: DatasetDefaultsLookup = _no_dataset_defaults
    ) -> dict[str, StoredPreset]:
        """
        Read every stored preset, skipping any that cannot be parsed.

        A malformed, unreadable, or hand-edited file must not prevent the rest of the
        library from loading, so failures are logged and that preset is omitted.

        Args:
            dataset_defaults (Callable[[Mapping[str, Any]], ScenarioDatasetSettings]): Finds the default
                settings of a stored preset's scenario. Called only for a preset saved before ``seed_groups``.
                Without it, a limit for each default dataset is dropped, which is enough to check the file.

        Returns:
            dict[str, StoredPreset]: Stored presets keyed by name.
        """
        presets: dict[str, StoredPreset] = {}
        for name, content in self._list_documents().items():
            preset = self._parse_preset(name=name, content=content, dataset_defaults=dataset_defaults)
            if preset is not None:
                presets[preset.name] = StoredPreset(preset=preset, version=self._compute_version(content))
        return presets

    def load_preset(
        self, name: str, *, dataset_defaults: DatasetDefaultsLookup = _no_dataset_defaults
    ) -> StoredPreset | None:
        """
        Read one stored preset.

        Args:
            name (str): The preset name.
            dataset_defaults (Callable[[Mapping[str, Any]], ScenarioDatasetSettings]): As for ``list_presets``.

        Returns:
            StoredPreset | None: The preset and its version, or ``None`` if it is absent
            or malformed.

        Raises:
            ValueError: If *name* is not a legal preset name.
        """
        content = self._read_document_bytes(name)
        if content is None:
            return None
        preset = self._parse_preset(name=name, content=content, dataset_defaults=dataset_defaults)
        if preset is None:
            return None
        return StoredPreset(preset=preset, version=self._compute_version(content))

    def get_preset_version(self, name: str) -> str | None:
        """
        Read the version of one stored document without parsing it.

        Returns:
            str | None: The document version, or ``None`` if no document is stored.

        Raises:
            ValueError: If *name* is not a legal preset name.
        """
        content = self._read_document_bytes(name)
        return None if content is None else self._compute_version(content)

    def save_preset(self, *, preset: ScenarioPreset, expected_version: str | None) -> StoredPreset:
        """
        Persist one preset.

        A document that exists but cannot be parsed still has a version, so creating over
        a malformed file conflicts rather than silently discarding it.

        Args:
            preset (ScenarioPreset): The preset to persist.
            expected_version (str | None): ``None`` to create a preset that must not already
                exist, or the version returned when the edited preset was read.

        Returns:
            StoredPreset: The persisted preset and its new version.

        Raises:
            ScenarioPresetConflictError: If the stored version does not match *expected_version*.
            ValueError: If the preset name is not a legal preset name.
            TimeoutError: If a local write could not acquire the document lock.
        """
        content = self._serialize_preset(preset)
        version = self._save_document_conditional(name=preset.name, content=content, expected_version=expected_version)
        return StoredPreset(preset=preset, version=version)

    def delete_preset(self, name: str, *, expected_version: str | None = None) -> bool:
        """
        Delete one stored preset, reporting whether it was there to delete.

        Args:
            name (str): The preset name.
            expected_version (str | None): The version the caller read, or ``None`` to
                delete whatever is stored. Defaults to ``None``.

        Returns:
            bool: True if a document existed and was deleted, False if it was already gone.

        Raises:
            ScenarioPresetConflictError: If the stored version does not match *expected_version*.
            ValueError: If *name* is not a legal preset name.
            TimeoutError: If a local delete could not acquire the document lock.
        """
        return self._delete_document(name, expected_version=expected_version)

    def _conflict_error(
        self, *, name: str, expected_version: str | None, actual_version: str | None, action: str = "saved"
    ) -> ScenarioPresetConflictError:
        """
        Report a refused write or delete as a preset conflict.

        Returns:
            ScenarioPresetConflictError: The error describing the version mismatch.
        """
        return ScenarioPresetConflictError(
            name=name, expected_version=expected_version, actual_version=actual_version, action=action
        )

    @staticmethod
    def _serialize_preset(preset: ScenarioPreset) -> bytes:
        """
        Serialize a preset to stored JSON.

        Unset fields are omitted rather than written as ``null`` so a stored preset reads
        as the set of decisions its author actually made. The name is omitted too: it is
        the document key, so writing it would invite a hand-edit that looks like a rename
        but is not one. Scanner visibility is written only when the preset is hidden:
        builds that predate the flag reject unknown keys, and omitting the default keeps
        every listed preset readable by them.

        Returns:
            bytes: Encoded JSON document content.
        """
        exclude = {"name"}
        if preset.show_in_scanner:
            exclude.add("show_in_scanner")
        payload = preset.model_dump(mode="json", exclude_none=True, exclude=exclude)
        return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")

    @staticmethod
    def _parse_preset(*, name: str, content: bytes, dataset_defaults: DatasetDefaultsLookup) -> ScenarioPreset | None:
        """
        Parse one stored preset document.

        The document name is authoritative, overriding any ``name`` inside the payload.
        It is the storage key, so letting the payload disagree would make a load return a
        preset whose subsequent save wrote to a different file.

        Returns:
            ScenarioPreset | None: The parsed preset, or ``None`` if it is malformed.
        """
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            logger.warning(f"Skipping stored scenario preset '{name}': it is not valid UTF-8 text.")
            return None

        try:
            payload = json.loads(text)
        except ValueError:
            logger.exception(f"Skipping stored scenario preset '{name}': it is not valid JSON.")
            return None

        if not isinstance(payload, dict):
            logger.error(f"Skipping stored scenario preset '{name}': it is not a JSON object.")
            return None

        try:
            if has_saved_dataset_fields(payload):
                payload = convert_saved_dataset_settings(payload, defaults=dataset_defaults(payload))
            return ScenarioPreset.model_validate({**payload, "name": name})
        except Exception:
            logger.exception(f"Skipping stored scenario preset '{name}': it is not a valid preset.")
            return None
