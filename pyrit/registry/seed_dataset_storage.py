# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Read-only storage for seed dataset YAML documents."""

from __future__ import annotations

import logging

from pyrit.registry.file_document_storage import FileDocumentStorage

logger = logging.getLogger(__name__)


class SeedDatasetStorage(FileDocumentStorage):
    """Read seed dataset YAML documents from a directory or blob container."""

    def __init__(self, *, source: str) -> None:
        """
        Initialize storage from a local directory or Azure Blob source URI.

        Args:
            source (str): Local directory or Azure Blob container URI with an optional blob prefix.

        Raises:
            ValueError: If the source has an unsupported URI scheme.
        """
        super().__init__(source=source, extension=".yaml", source_label="Seed dataset")

    def get_dataset_source(self, name: str) -> str:
        """
        Get the credential-free location of one dataset document.

        Returns:
            str: Local file path or Azure Blob URI for the document.
        """
        return self._get_document_source(name)

    def list_datasets(self) -> dict[str, str]:
        """
        Read every dataset document as text, keyed by document name.

        A document that is not valid UTF-8 text is logged and skipped, so one unreadable
        file cannot hide the other datasets.

        Returns:
            dict[str, str]: Document text keyed by document name.

        Raises:
            DocumentStorageUnavailableError: If the folder or container can't be listed.
        """
        datasets: dict[str, str] = {}
        for name, content in self._list_documents().items():
            try:
                datasets[name] = content.decode("utf-8")
            except UnicodeDecodeError:
                logger.warning(f"Skipping seed dataset '{name}' in {self.display_source}: it is not valid UTF-8 text.")
        return datasets
