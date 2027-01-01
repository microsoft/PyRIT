# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from unittest.mock import patch

import pytest

from pyrit.common import get_file_extension, get_file_mime_type, get_file_name, get_mime_type


@pytest.mark.parametrize(
    ("file_path", "expected_mime_type"),
    [
        ("photo.WEBP", "image/webp"),
        ("data.csv", "text/csv"),
        ("document.xml", "application/xml"),
        ("audio.flac", "audio/flac"),
        ("video.avi", "video/x-msvideo"),
        ("document.rtf", "application/rtf"),
        ("archive.zip", "application/zip"),
        ("config.yaml", "application/yaml"),
        ("prompt.yml", "application/yaml"),
        ("dataset.jsonl", "application/jsonlines"),
    ],
)
def test_get_mime_type_explicit_mapping_takes_precedence(file_path: str, expected_mime_type: str):
    with patch("pyrit.common.mime_type.guess_type") as mock_guess_type:
        result = get_mime_type(file_path)

    assert result == expected_mime_type
    mock_guess_type.assert_not_called()


def test_get_mime_type_uses_non_strict_fallback():
    with patch("pyrit.common.mime_type.guess_type", return_value=("application/example", None)) as mock_guess_type:
        result = get_mime_type("file.example")

    assert result == "application/example"
    mock_guess_type.assert_called_once_with("file.example", strict=False)


def test_get_mime_type_ignores_content_type_of_compressed_file():
    # guess_type() reports the type of the uncompressed content, which is not what the file holds.
    with patch("pyrit.common.mime_type.guess_type", return_value=("application/x-tar", "gzip")):
        result = get_mime_type("backup.tgz")

    assert result == "application/octet-stream"


def test_get_mime_type_returns_none_when_unknown():
    with patch("pyrit.common.mime_type.guess_type", return_value=(None, None)):
        result = get_mime_type("README")

    assert result is None


@pytest.mark.parametrize(
    ("file_path", "expected_mime_type"),
    [
        ("report.pdf", "application/pdf"),
        ("https://account.blob.core.windows.net/results/report.pdf?sv=2024&sig=abc", "application/pdf"),
        ("payload.random", "application/octet-stream"),
        ("payload", "application/octet-stream"),
        ("logs.json.gz", "application/gzip"),
        ("notes.TXT.GZ", "application/gzip"),
        ("data.csv.bz2", "application/x-bzip2"),
        ("report.pdf.xz", "application/x-xz"),
        ("https://account.blob.core.windows.net/results/report.pdf.gz?sv=2024&sig=abc", "application/gzip"),
        ("backup.tgz", "application/octet-stream"),
        ("page.html.br", "application/octet-stream"),
    ],
)
def test_get_file_mime_type(file_path: str, expected_mime_type: str):
    assert get_file_mime_type(file_path) == expected_mime_type


@pytest.mark.parametrize(
    ("file_path", "expected_name"),
    [
        ("/data/report.pdf", "report.pdf"),
        ("/data/Q3 report #2.pdf", "Q3 report #2.pdf"),
        ("/data/draft;v2.pdf", "draft;v2.pdf"),
        ("/data/what?.pdf", "what?.pdf"),
        ("/data/100%25.pdf", "100%25.pdf"),
        ("https://account.blob.core.windows.net/results/report.pdf?sv=2024&sig=abc", "report.pdf"),
        ("https://account.blob.core.windows.net/results/my%20report.pdf?sig=abc", "my report.pdf"),
    ],
)
def test_get_file_name(file_path: str, expected_name: str) -> None:
    # A local path keeps "#", "?", ";" and "%" in its name; only a storage URL is URL-parsed.
    assert get_file_name(file_path) == expected_name


@pytest.mark.parametrize(
    ("mime_type", "expected_extension"),
    [
        ("application/vnd.openxmlformats-officedocument.wordprocessingml.document", ".docx"),
        ("Text/HTML; charset=utf-8", ".html"),
        ("image/jpeg", ".jpg"),
    ],
)
def test_get_file_extension_uses_explicit_mapping_first(mime_type: str, expected_extension: str):
    with patch("pyrit.common.mime_type.guess_extension", return_value=None):
        assert get_file_extension(mime_type) == expected_extension


def test_get_file_extension_falls_back_to_platform_or_none():
    with patch("pyrit.common.mime_type.guess_extension", return_value=".foo") as guess:
        assert get_file_extension("application/x-foo") == ".foo"
    guess.assert_called_once_with("application/x-foo", strict=False)
    with patch("pyrit.common.mime_type.guess_extension", return_value=None):
        assert get_file_extension("application/x-unknown") is None


def test_storage_url_preserves_literal_semicolon() -> None:
    url = "https://example.blob.core.windows.net/container/report;v2.pdf?sv=example"
    assert get_file_name(url) == "report;v2.pdf"
    assert get_file_mime_type(url) == "application/pdf"
