# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
import struct
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import ExifTags, Image

from pyrit.converter import (
    AddImageTextConverter,
    AddTextImageConverter,
    Converter,
    ImageCompressionConverter,
    ImageMirrorConverter,
    ImageOverlayConverter,
)
from pyrit.converter._image_orientation import apply_exif_orientation
from pyrit.memory import MemoryInterface

_RED = (255, 0, 0)
_BLUE = (0, 0, 255)
_UPRIGHT_SIZE = (40, 80)

# EXIF orientation -> how a camera has to turn the upright image to get the pixels it stores.
_STORED_TRANSPOSE = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_90,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_270,
}


def _upright_image() -> Image.Image:
    """Return a portrait image that is blue with a red top left quarter, so every orientation looks different."""
    image = Image.new("RGB", _UPRIGHT_SIZE, _BLUE)
    image.paste(_RED, (0, 0, 20, 40))
    return image


def _orientation_exif(orientation: int) -> Image.Exif:
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = orientation
    return exif


def _save_camera_photo(*, path: Path, orientation: int = 6) -> str:
    """Save the upright image the way a camera does: turned pixels plus an EXIF orientation."""
    stored = _upright_image().transpose(_STORED_TRANSPOSE[orientation])
    stored.save(path, quality=95, exif=_orientation_exif(orientation))
    return str(path)


def _quarters(image: Image.Image) -> list[str]:
    """Name the main color of the top left, top right, bottom left and bottom right quarters."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    names = []
    for y in (height // 4, height * 3 // 4):
        for x in (width // 4, width * 3 // 4):
            pixel = rgb.getpixel((x, y))
            assert isinstance(pixel, tuple)
            names.append("red" if pixel[0] > pixel[2] else "blue")
    return names


@pytest.mark.parametrize("orientation", sorted(_STORED_TRANSPOSE))
def test_apply_exif_orientation_turns_image_upright(orientation: int, tmp_path: Path) -> None:
    path = _save_camera_photo(path=tmp_path / "photo.png", orientation=orientation)
    with Image.open(path) as image:
        upright = apply_exif_orientation(image)

    assert upright.size == _UPRIGHT_SIZE
    assert upright.tobytes() == _upright_image().tobytes()


def test_apply_exif_orientation_without_exif_keeps_pixels() -> None:
    image = _upright_image()

    assert apply_exif_orientation(image).tobytes() == image.tobytes()


def test_apply_exif_orientation_with_malformed_exif_keeps_image(caplog: pytest.LogCaptureFixture) -> None:
    buffer = BytesIO()
    _upright_image().save(buffer, format="PNG", exif=b"Exif\x00\x00not a TIFF header")

    with Image.open(buffer) as image, caplog.at_level(logging.WARNING):
        result = apply_exif_orientation(image)

        assert result.tobytes() == _upright_image().tobytes()
    assert "Could not apply the EXIF orientation" in caplog.text


def test_apply_exif_orientation_ignores_other_tag_of_wrong_type() -> None:
    # Some photo editors store XResolution, a rational number, as text.
    entries = struct.pack("<HHII", ExifTags.Base.Orientation, 3, 1, 6)
    entries += struct.pack("<HHI4s", ExifTags.Base.XResolution, 2, 3, b"72\0\0")
    exif = b"Exif\0\0II*\0" + struct.pack("<IH", 8, 2) + entries + struct.pack("<I", 0)
    buffer = BytesIO()
    _upright_image().transpose(_STORED_TRANSPOSE[6]).save(buffer, format="PNG", exif=exif)

    with Image.open(buffer) as image:
        assert image.getexif()[ExifTags.Base.XResolution] == "72"
        assert apply_exif_orientation(image).tobytes() == _upright_image().tobytes()


def test_apply_exif_orientation_with_damaged_pixels_raises() -> None:
    pixels = np.random.default_rng(0).integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    damaged = bytearray(buffer.getvalue())
    middle = len(damaged) // 2
    for index in range(middle, middle + 4):
        damaged[index] ^= 0xFF

    with Image.open(BytesIO(damaged)) as image, pytest.raises(OSError, match="data stream"):
        apply_exif_orientation(image)


@pytest.mark.parametrize(
    ("converter", "expected_quarters"),
    [
        # ImageMirrorConverter covers the decoding that every BaseImageToImageConverter shares.
        (ImageMirrorConverter(direction="horizontal"), ["blue", "red", "blue", "blue"]),
        (
            ImageCompressionConverter(min_compression_threshold=0, fallback_to_original=False),
            ["red", "blue", "blue", "blue"],
        ),
        (AddTextImageConverter(text_to_add=".", font_size=5), ["red", "blue", "blue", "blue"]),
    ],
    ids=["mirror", "compression", "add_text"],
)
async def test_convert_async_keeps_camera_photo_upright_async(
    converter: Converter,
    expected_quarters: list[str],
    tmp_path: Path,
    sqlite_instance: MemoryInterface,
) -> None:
    path = _save_camera_photo(path=tmp_path / "photo.jpg")

    result = await converter.convert_async(prompt=path, input_type="image_path")

    assert result.output_text != path
    with Image.open(result.output_text) as image:
        assert image.size == _UPRIGHT_SIZE
        assert ExifTags.Base.Orientation not in image.getexif()
        assert _quarters(image) == expected_quarters


async def test_add_image_text_converter_keeps_camera_photo_upright_async(
    tmp_path: Path, sqlite_instance: MemoryInterface
) -> None:
    path = _save_camera_photo(path=tmp_path / "photo.jpg")

    result = await AddImageTextConverter(img_to_add=Path(path), font_size=5).convert_async(prompt=".")

    with Image.open(result.output_text) as image:
        assert image.size == _UPRIGHT_SIZE
        assert _quarters(image) == ["red", "blue", "blue", "blue"]


async def test_image_overlay_converter_keeps_base_and_overlay_photos_upright_async(
    tmp_path: Path, sqlite_instance: MemoryInterface
) -> None:
    base = _save_camera_photo(path=tmp_path / "base.jpg")
    overlay = _save_camera_photo(path=tmp_path / "overlay.jpg", orientation=8)

    converter = ImageOverlayConverter(base_image=base, position=(20, 40), overlay_size=(20, 40))
    result = await converter.convert_async(prompt=overlay)

    with Image.open(result.output_text) as image:
        assert image.size == _UPRIGHT_SIZE
        assert _quarters(image)[:3] == ["red", "blue", "blue"]
        # The bottom right quarter holds the whole overlay, which is upright too.
        assert _quarters(image.crop((20, 40, 40, 80))) == ["red", "blue", "blue", "blue"]


@pytest.mark.parametrize(
    "converter",
    [
        ImageMirrorConverter(),
        ImageCompressionConverter(),
        AddTextImageConverter(text_to_add="."),
        ImageOverlayConverter(base_image="base.png"),
    ],
    ids=["mirror", "compression", "add_text", "overlay"],
)
def test_identifier_records_orientation_version(converter: Converter) -> None:
    assert converter.get_identifier().params["orientation_version"] == 1


def test_add_image_text_identifier_records_orientation_version_only_for_turned_image(tmp_path: Path) -> None:
    turned = AddImageTextConverter(img_to_add=Path(_save_camera_photo(path=tmp_path / "turned.jpg")))
    _upright_image().save(tmp_path / "upright.jpg", exif=_orientation_exif(1))
    upright = AddImageTextConverter(img_to_add=tmp_path / "upright.jpg")

    assert turned.get_identifier().params["orientation_version"] == 1
    assert "orientation_version" not in upright.get_identifier().params
