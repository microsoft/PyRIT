# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for seed dataset document storage."""

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from pyrit.registry.seed_dataset_storage import SeedDatasetStorage


def test_blob_storage_lists_direct_yaml_documents_under_its_prefix() -> None:
    """Test that only YAML blobs directly under the prefix are read, and their locations hide the SAS."""
    client = MagicMock()
    client.__enter__.return_value = client
    client.list_blobs.return_value = [
        SimpleNamespace(name="deployment/datasets/team_prompts.yaml"),
        SimpleNamespace(name="deployment/datasets/notes.yml"),
        SimpleNamespace(name="deployment/datasets/team_initializer.py"),
        SimpleNamespace(name="deployment/datasets/archive/old.yaml"),
    ]
    client.download_blob.return_value.readall.return_value = b"seeds:\n  - value: hello\n"
    storage = SeedDatasetStorage(source="https://account.blob.core.windows.net/copyrit/deployment/datasets?sig=secret")

    with patch("azure.storage.blob.ContainerClient.from_container_url", return_value=client):
        assert storage.list_datasets() == {"team_prompts": "seeds:\n  - value: hello\n"}

    client.list_blobs.assert_called_once_with(name_starts_with="deployment/datasets/")
    client.download_blob.assert_called_once_with("deployment/datasets/team_prompts.yaml")
    assert storage.get_dataset_source("team_prompts") == (
        "https://account.blob.core.windows.net/copyrit/deployment/datasets/team_prompts.yaml"
    )


def test_listing_skips_a_document_that_is_not_text(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Test that one undecodable file does not hide the other datasets."""
    (tmp_path / "good.yaml").write_bytes(b"seeds:\n  - value: hello\n")
    (tmp_path / "broken.yaml").write_bytes(b"\xff\xfe seeds")
    storage = SeedDatasetStorage(source=str(tmp_path))

    with caplog.at_level(logging.WARNING):
        assert storage.list_datasets() == {"good": "seeds:\n  - value: hello\n"}
    assert "'broken'" in caplog.text
