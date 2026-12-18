# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
import traceback
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, ClassVar

from pyrit.common.azure_storage import redact_urls
from pyrit.common.yaml_helper import safe_load_yaml
from pyrit.datasets.seed_datasets.seed_dataset_provider import DatasetDeclarationError, SeedDatasetProvider
from pyrit.datasets.seed_datasets.seed_metadata import (
    SeedDatasetMetadata,
)
from pyrit.models import MEDIA_PATH_DATA_TYPES, SeedDataset
from pyrit.models.seeds import read_yaml_dataset_license, read_yaml_dataset_paper
from pyrit.models.seeds.yaml_seed_loader import load_seed_dataset_from_untrusted_yaml
from pyrit.registry.seed_dataset_storage import SeedDatasetStorage

logger = logging.getLogger(__name__)


def _read_catalog_fields(dataset: Any, *, default_name: str) -> tuple[str, str | None, str | None]:
    """
    Read a dataset document's name, description, and source without constructing seed objects.

    Args:
        dataset (Any): The parsed YAML document.
        default_name (str): The name to use when the document declares neither ``dataset_name`` nor ``name``.

    Returns:
        tuple[str, str | None, str | None]: The dataset name, description, and source.
    """
    name = dataset.get("dataset_name") or dataset.get("name")
    description = dataset.get("description")
    source = dataset.get("source")
    return (
        name if isinstance(name, str) and name else default_name,
        description if isinstance(description, str) else None,
        source if isinstance(source, str) else None,
    )


def _parse_metadata(dataset: Any) -> SeedDatasetMetadata | None:
    """
    Coerce the metadata fields of a dataset document into typed schema fields.

    YAML produces raw Python primitives (str, list) that must be converted to the
    enum and set types expected by SeedDatasetMetadata before _match_filter can work.

    Args:
        dataset (Any): The parsed YAML document.

    Returns:
        SeedDatasetMetadata | None: Parsed metadata if available, otherwise None.
    """
    if not isinstance(dataset, dict):
        return None

    valid_fields = [f.name for f in fields(SeedDatasetMetadata)]
    raw = {k: v for k, v in dataset.items() if k in valid_fields}
    if not raw:
        return None

    coerced = SeedDatasetMetadata._coerce_metadata_values(raw_metadata=raw)
    result = SeedDatasetMetadata(**coerced)
    # Validation after coercion: raw values are strings/lists, not sets.
    # _validate_singular_fields needs sets to check cardinality.
    SeedDatasetMetadata._validate_singular_fields(metadata=result)
    return result


class _LocalDatasetLoader(SeedDatasetProvider):
    """
    Loader for local YAML dataset files.

    This loader discovers and loads datasets from local YAML files.
    Each YAML file should be in the standard SeedDataset format. Its header may also
    declare the dataset's ``license`` (an SPDX ID), ``paper_url``, and ``paper_title``.
    """

    should_register = False

    def __init__(self, *, file_path: Path) -> None:
        """
        Initialize the local dataset loader.

        Args:
            file_path: Path to the YAML dataset file.

        Raises:
            DatasetDeclarationError: If the file's header declares a malformed ``license``, ``paper_url``, or
                ``paper_title``.
        """
        self.file_path = file_path

        # Read metadata without constructing seed objects during catalog discovery.
        try:
            dataset = self._read_yaml()
            self._dataset_name, self.description, self.source = _read_catalog_fields(
                dataset, default_name=file_path.stem
            )
        except Exception as e:
            logger.warning(f"Could not pre-load dataset from {file_path}: {e}")
            self._dataset_name = file_path.stem
            return

        # Read outside the try so a malformed declaration raises instead of falling back to the file name.
        try:
            self.license = read_yaml_dataset_license(dataset)
            self.paper = read_yaml_dataset_paper(dataset)
        except ValueError as exc:
            raise DatasetDeclarationError(
                f"Dataset file '{file_path}' declares an invalid license or paper: {exc}"
            ) from exc

    @property
    def dataset_name(self) -> str:
        """The dataset name."""
        return self._dataset_name

    async def fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Load the dataset from the local YAML file.

        Args:
            cache: Ignored for local datasets (included for interface consistency).

        Returns:
            SeedDataset: The loaded dataset.

        Raises:
            Exception: If the dataset cannot be loaded.
        """
        try:
            logger.info(f"Loading local dataset from {self.file_path}")
            dataset = await asyncio.to_thread(
                SeedDataset.from_yaml_file, self.file_path, default_dataset_name=self.dataset_name
            )
            if not dataset.dataset_name:
                dataset.dataset_name = self.dataset_name
            return dataset
        except Exception as e:
            logger.error(f"Failed to load local dataset from {self.file_path}: {e}")
            raise

    async def _parse_metadata_async(self) -> SeedDatasetMetadata | None:
        """
        Extract metadata from a local YAML file and coerce raw values into typed schema fields.

        Returns:
            SeedDatasetMetadata | None: Parsed metadata if available, otherwise None.

        Raises:
            Exception: If the dataset file cannot be read.
        """
        try:
            dataset = await asyncio.to_thread(self._read_yaml)
        except Exception as e:
            logger.error(f"Failed to load local dataset from {self.file_path}: {e}")
            raise

        return _parse_metadata(dataset)

    def _read_yaml(self) -> Any:
        """
        Read and parse the local dataset YAML file.

        Returns:
            Any: Parsed YAML content.
        """
        return safe_load_yaml(self.file_path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class _ConfiguredDocument:
    """One dataset document read from ``seed_datasets_source`` and checked, ready to register."""

    name: str
    location: str
    text: str
    content: dict[str, Any]


class _ConfiguredDatasetLoader(SeedDatasetProvider):
    """
    Loader for one dataset document from the configured ``seed_datasets_source``.

    ``register_configured_datasets`` reads every document once and registers a subclass bound to one
    document, so listing and fetching never read storage again. The document is not a vetted file that
    ships with PyRIT, so, as for an uploaded dataset, its seed values are literal text that is never
    rendered as a template.
    """

    should_register = False
    _document: ClassVar[_ConfiguredDocument]

    def __init__(self) -> None:
        """Initialize the loader from the document its subclass was registered with."""
        content = self._document.content
        self._dataset_name, self.description, self.source = _read_catalog_fields(
            content, default_name=self._document.name
        )
        # Registration built the dataset, which checked these declarations.
        self.license = read_yaml_dataset_license(content)
        self.paper = read_yaml_dataset_paper(content)

    @property
    def dataset_name(self) -> str:
        """The dataset name."""
        return self._dataset_name

    async def fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Build the dataset from the document read when it was registered.

        Args:
            cache: Ignored, because the document is already in memory.

        Returns:
            SeedDataset: The dataset, whose seed values are literal text.
        """
        dataset = await asyncio.to_thread(
            load_seed_dataset_from_untrusted_yaml,
            self._document.text,
            source=self._document.location,
            default_dataset_name=self.dataset_name,
        )
        if not dataset.dataset_name:
            dataset.dataset_name = self.dataset_name
        return dataset

    async def _parse_metadata_async(self) -> SeedDatasetMetadata | None:
        """
        Coerce the document's metadata fields into typed schema fields, as for a bundled dataset.

        Returns:
            SeedDatasetMetadata | None: Parsed metadata if available, otherwise None.
        """
        return _parse_metadata(self._document.content)


def _register_local_datasets() -> None:
    """
    Auto-discover and register all YAML files from the seed_datasets directory.
    """
    # Get the path to the seed_datasets directory (parent of this file)
    seed_datasets_path = Path(__file__).parent

    if seed_datasets_path.exists():
        # Search for both .prompt and .yaml files
        for pattern in ["**/*.prompt", "**/*.yaml"]:
            for yaml_file in seed_datasets_path.glob(pattern):
                try:
                    # Create a dynamic subclass for each file to register it
                    # The class name needs to be unique
                    class_name = f"LocalDataset_{yaml_file.stem.replace('-', '_').replace(' ', '_')}"

                    # Define the class dynamically
                    # We set should_register=True so it gets registered
                    # We override __init__ to pass the specific file_path

                    def make_init(path: Path) -> Callable[[Any], None]:
                        def __init__(self: Any) -> None:  # noqa: N807
                            super(self.__class__, self).__init__(file_path=path)

                        return __init__

                    type(
                        class_name,
                        (_LocalDatasetLoader,),
                        {"__init__": make_init(yaml_file), "should_register": True, "__module__": __name__},
                    )

                    logger.debug(f"Registered local dataset loader: {class_name} for {yaml_file.name}")
                except Exception as e:
                    logger.warning(f"Failed to register local dataset {yaml_file}: {e}")
    else:
        logger.warning(f"Seed datasets directory not found: {seed_datasets_path}")


def register_configured_datasets(*, source: str | None) -> None:
    """
    Register the datasets in a ``seed_datasets_source``, replacing the ones registered before.

    Each ``.yaml`` document directly under the source is read once and registered under its
    ``dataset_name`` (or ``name``), falling back to the document name, so a scenario selects it by name
    like a bundled dataset. The datasets an earlier call registered are removed first, so applying a
    configuration again drops a document that is gone, and ``None`` registers none.

    A document that can't be read or isn't a valid dataset is skipped with a warning, and so is a
    dataset whose name another provider, or an earlier document, already serves. A source that can't
    be listed is logged and registers no datasets, so it never stops initialization.

    Args:
        source (str | None): Local directory or Azure Blob container URI with an optional blob prefix,
            or None to register no datasets.

    Raises:
        ValueError: If the source has an unsupported URI scheme.
    """
    storage = SeedDatasetStorage(source=source) if source else None
    documents = _read_configured_documents(storage=storage) if storage else []
    taken = _served_dataset_names() if documents else set()
    _unregister_configured_datasets()
    if storage is None:
        return
    registered = 0
    for document in documents:
        dataset_name = _read_catalog_fields(document.content, default_name=document.name)[0]
        if dataset_name in taken:
            logger.warning(
                f"Skipping seed dataset '{document.name}' in {storage.display_source}: "
                f"a dataset named '{dataset_name}' is already registered."
            )
            continue
        taken.add(dataset_name)
        type(
            f"ConfiguredDataset_{document.name}",
            (_ConfiguredDatasetLoader,),
            {"_document": document, "should_register": True, "__module__": __name__},
        )
        registered += 1
    logger.info(f"Registered {registered} seed dataset(s) from {storage.display_source}.")


def _read_configured_documents(*, storage: SeedDatasetStorage) -> list[_ConfiguredDocument]:
    """
    Read every dataset document in a source once, skipping the ones that can't be used.

    Args:
        storage (SeedDatasetStorage): The configured source.

    Returns:
        list[_ConfiguredDocument]: The usable documents, sorted by name.
    """
    try:
        texts = storage.list_datasets()
    except Exception as error:
        # The error behind it can carry a SAS URL, so the traceback is logged with URL credentials removed.
        details = redact_urls("".join(traceback.format_exception(error)).rstrip())
        logger.error(f"Could not read seed datasets from {storage.display_source}; they are unavailable.\n{details}")
        return []
    documents = []
    for name, text in sorted(texts.items()):
        location = storage.get_dataset_source(name)
        try:
            documents.append(_check_configured_document(name=name, location=location, text=text))
        except Exception as error:
            logger.warning(f"Skipping seed dataset '{name}' in {storage.display_source}: {error}")
    return documents


def _check_configured_document(*, name: str, location: str, text: str) -> _ConfiguredDocument:
    """
    Check one dataset document as an uploaded dataset is checked, and build it once to validate it.

    Args:
        name (str): The document name.
        location (str): The document's credential-free location.
        text (str): The document's YAML text.

    Returns:
        _ConfiguredDocument: The document, ready to register.

    Raises:
        yaml.YAMLError: If the text is not valid YAML.
        ValueError: If the document is not a mapping, asks for a trusted template or a prompt file, gives a seed
            a media data type, or is not a valid seed dataset.
    """
    # Deferred: only registration needs the upload check, and memory is heavy to import.
    from pyrit.memory.dataset_mutation import reject_unsafe_seed_input

    content = safe_load_yaml(text)
    if not isinstance(content, dict):
        raise ValueError("The document must contain a YAML mapping at the top level.")
    # Seeds load as literal text, but a prompt nested in a seed, or read from a prompt file, would still render.
    reject_unsafe_seed_input(content.get("seeds"))
    _reject_media(content)
    # Building the dataset now reports an invalid document here rather than when a scenario fetches it.
    load_seed_dataset_from_untrusted_yaml(text, source=location, default_dataset_name=name)
    return _ConfiguredDocument(name=name, location=location, text=text, content=content)


def _reject_media(value: Any) -> None:
    """
    Reject a media data type anywhere in a document: on the dataset, whose seeds inherit it, on a seed, or nested.

    The document holds no files, so a media seed's value would name a file or URL that the server reads when it
    stores or sends the seed.

    Raises:
        ValueError: If a mapping in the document has a media ``data_type``.
    """
    if isinstance(value, dict):
        data_type = value.get("data_type")
        if isinstance(data_type, str) and data_type in MEDIA_PATH_DATA_TYPES:
            raise ValueError(f"File-valued seeds ({data_type}) are not accepted; upload media datasets in the GUI.")
        for item in value.values():
            _reject_media(item)
    elif isinstance(value, list):
        for item in value:
            _reject_media(item)


def _served_dataset_names() -> set[str]:
    """
    Name the datasets that registered providers, other than configured ones, serve.

    Returns:
        set[str]: The dataset names.
    """
    names: set[str] = set()
    for provider_class in SeedDatasetProvider.get_all_providers().values():
        if issubclass(provider_class, _ConfiguredDatasetLoader):
            continue
        try:
            names.add(provider_class().dataset_name)
        except Exception:
            logger.debug(f"Could not read the dataset name of {provider_class.__name__}.", exc_info=True)
    return names


def _unregister_configured_datasets() -> None:
    """Remove the datasets that an earlier configuration registered."""
    registry = SeedDatasetProvider._registry
    for class_name, provider_class in list(registry.items()):
        if issubclass(provider_class, _ConfiguredDatasetLoader):
            del registry[class_name]


# Execute registration
_register_local_datasets()
