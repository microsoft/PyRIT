# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import base64
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import AsyncMock, patch

import pytest
from PIL import Image

from pyrit.memory.storage import (
    convert_local_file_to_data_url_async,
    convert_local_image_to_data_url_async,
)
from pyrit.memory.storage.data_url_converter import (
    OPENAI_VISION_SUPPORTED_IMAGE_FORMATS,
)


def test_supported_image_formats_match_openai_vision_formats():
    assert set(OPENAI_VISION_SUPPORTED_IMAGE_FORMATS) == {".jpg", ".jpeg", ".png", ".webp", ".gif"}


async def test_convert_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        await convert_local_image_to_data_url_async("nonexistent_image.jpg")


@pytest.mark.parametrize("suffix", [".bmp", ".tiff", ".tif", ".svg"])
async def test_convert_raises_for_unsupported_format(suffix: str):
    with NamedTemporaryFile(suffix=suffix, delete=False) as f:
        tmp = f.name
    try:
        with pytest.raises(ValueError, match="Unsupported image format"):
            await convert_local_image_to_data_url_async(tmp)
    finally:
        os.remove(tmp)


@pytest.mark.parametrize(
    ("suffix", "mime_type"),
    [
        (".jpg", "image/jpeg"),
        (".jpeg", "image/jpeg"),
        (".png", "image/png"),
        (".webp", "image/webp"),
    ],
)
async def test_convert_supported_format_returns_data_url(suffix: str, mime_type: str):
    with NamedTemporaryFile(suffix=suffix, delete=False) as f:
        tmp = f.name
    try:
        mock_serializer = AsyncMock()
        mock_serializer.read_data_base64_async = AsyncMock(return_value="AAAA")

        with patch("pyrit.memory.storage.data_url_converter.data_serializer_factory", return_value=mock_serializer):
            result = await convert_local_image_to_data_url_async(tmp)

        assert result == f"data:{mime_type};base64,AAAA"
    finally:
        os.remove(tmp)


async def test_convert_animated_gif_returns_data_url():
    with NamedTemporaryFile(suffix=".gif", delete=False) as f:
        tmp = f.name

    frames = [Image.new("RGB", (1, 1), color) for color in ("red", "blue")]
    frames[0].save(tmp, save_all=True, append_images=frames[1:], duration=100, loop=0)

    try:
        mock_serializer = AsyncMock()
        mock_serializer.read_data_base64_async = AsyncMock(return_value="AAAA")

        with patch("pyrit.memory.storage.data_url_converter.data_serializer_factory", return_value=mock_serializer):
            result = await convert_local_image_to_data_url_async(tmp)

        assert result == "data:image/gif;base64,AAAA"
    finally:
        os.remove(tmp)


@pytest.mark.parametrize(
    ("file_name", "mime_type"),
    [
        ("report.pdf", "application/pdf"),
        ("notes.txt", "text/plain"),
        ("data.csv", "text/csv"),
        ("brief.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    ],
)
async def test_convert_file_returns_data_url(tmp_path: Path, file_name: str, mime_type: str):
    file_path = tmp_path / file_name
    file_path.write_bytes(b"%PDF-1.4 sample")

    result = await convert_local_file_to_data_url_async(str(file_path))

    assert result == f"data:{mime_type};base64,{base64.b64encode(b'%PDF-1.4 sample').decode()}"


async def test_convert_file_raises_file_not_found(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        await convert_local_file_to_data_url_async(str(tmp_path / "missing.pdf"))


@pytest.mark.parametrize("file_name", ["payload.bin", "payload", "payload.random"])
async def test_convert_file_sends_unknown_type_as_octet_stream(tmp_path: Path, file_name: str):
    file_path = tmp_path / file_name
    file_path.write_bytes(b"data")

    result = await convert_local_file_to_data_url_async(str(file_path))

    assert result == f"data:application/octet-stream;base64,{base64.b64encode(b'data').decode()}"


@pytest.mark.parametrize("name", ["plot.PNG", "plot;v2.PNG", "plot%3Bv2.PNG", "plot%2EPNG"])
async def test_signed_image_uses_path_for_format_and_original_url_for_storage_async(name: str) -> None:
    url = f"https://example.blob.core.windows.net/images/{name}?sv=example&sig=demo"
    serializer = AsyncMock()
    serializer.read_data_base64_async.return_value = "AAAA"
    with patch("pyrit.memory.storage.data_url_converter.data_serializer_factory", return_value=serializer) as factory:
        assert await convert_local_image_to_data_url_async(url) == "data:image/png;base64,AAAA"
    assert factory.call_args.kwargs["value"] == url
    assert factory.call_args.kwargs["extension"] == ".PNG"


async def test_query_suffix_cannot_change_unsupported_image_format_async() -> None:
    url = "https://example.blob.core.windows.net/images/plot.bmp?download=plot.png"
    with patch("pyrit.memory.storage.data_url_converter.data_serializer_factory") as factory:
        with pytest.raises(ValueError, match=r"Unsupported image format: \.bmp"):
            await convert_local_image_to_data_url_async(url)
    factory.assert_not_called()
