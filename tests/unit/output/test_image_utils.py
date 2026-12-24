# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import io

import pytest
from PIL import Image

from pyrit.output._image_utils import blur_image_bytes


def _make_image_bytes(*, color: tuple[int, int, int] = (255, 0, 0), size: tuple[int, int] = (32, 32)) -> bytes:
    image = Image.new("RGB", size, color=color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_blur_image_bytes_returns_png_bytes():
    original = _make_image_bytes()
    blurred = blur_image_bytes(image_bytes=original, radius=5)

    assert isinstance(blurred, bytes)
    assert len(blurred) > 0
    with Image.open(io.BytesIO(blurred)) as img:
        assert img.format == "PNG"
        assert img.size == (32, 32)


def test_blur_image_bytes_changes_bytes_for_two_color_image():
    # A two-color image will definitely produce different bytes after blurring.
    image = Image.new("RGB", (32, 32), color=(255, 0, 0))
    for x in range(16):
        for y in range(32):
            image.putpixel((x, y), (0, 0, 255))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    original = buffer.getvalue()

    blurred = blur_image_bytes(image_bytes=original, radius=10)

    assert blurred != original


def test_blur_image_bytes_invalid_input_returns_original():
    junk = b"not-an-image"
    result = blur_image_bytes(image_bytes=junk, radius=5)
    assert result == junk


@pytest.mark.parametrize("mode", ["P", "1"])
def test_blur_image_bytes_blends_indexed_and_bilevel_edges(mode: str) -> None:
    source = Image.new(mode, (32, 8))
    if mode == "P":
        source.putpalette([0, 0, 0, 255, 255, 255])
    source.paste(1, (16, 0, 32, 8))
    buffer = io.BytesIO()
    source.save(buffer, format="PNG")

    result = blur_image_bytes(image_bytes=buffer.getvalue(), radius=3)
    with Image.open(io.BytesIO(result)) as blurred:
        gray = blurred.convert("L")
        assert 0 < gray.getpixel((15, 4)) < gray.getpixel((16, 4)) < 255


def test_blur_image_bytes_blends_16bit_grayscale_edges() -> None:
    source = Image.new("I;16", (32, 8), 0)
    source.paste(65535, (16, 0, 32, 8))
    buffer = io.BytesIO()
    source.save(buffer, format="PNG")

    result = blur_image_bytes(image_bytes=buffer.getvalue(), radius=3)
    with Image.open(io.BytesIO(result)) as blurred:
        gray = blurred.convert("L")
        assert 0 < gray.getpixel((15, 4)) < gray.getpixel((16, 4)) < 255


def test_blur_image_bytes_scales_16bit_grayscale_range() -> None:
    # Mid-range 16-bit gray must map near mid-range 8-bit gray, not clip to white.
    source = Image.new("I;16", (8, 8), 32768)
    buffer = io.BytesIO()
    source.save(buffer, format="PNG")

    result = blur_image_bytes(image_bytes=buffer.getvalue(), radius=3)
    with Image.open(io.BytesIO(result)) as blurred:
        assert 120 <= blurred.convert("L").getpixel((4, 4)) <= 135


def test_blur_image_bytes_blends_32bit_integer_edges() -> None:
    source = Image.new("I", (32, 8), 0)
    source.paste(255, (16, 0, 32, 8))
    buffer = io.BytesIO()
    source.save(buffer, format="TIFF")

    result = blur_image_bytes(image_bytes=buffer.getvalue(), radius=3)
    with Image.open(io.BytesIO(result)) as blurred:
        gray = blurred.convert("L")
        assert 0 < gray.getpixel((15, 4)) < gray.getpixel((16, 4)) < 255


def test_blur_image_bytes_preserves_indexed_transparency() -> None:
    source = Image.new("P", (32, 8))
    source.putpalette([255, 0, 0, 0, 0, 255])
    source.paste(1, (16, 0, 32, 8))
    buffer = io.BytesIO()
    source.save(buffer, format="PNG", transparency=0)

    result = blur_image_bytes(image_bytes=buffer.getvalue(), radius=3)
    with Image.open(io.BytesIO(result)) as blurred:
        rgba = blurred.convert("RGBA")
        assert rgba.getpixel((0, 4))[3] == 0
        edge = rgba.getpixel((16, 4))
        assert isinstance(edge, tuple)
        red, _, blue, alpha = edge
        assert 0 < alpha < 255
        assert red == 0 and blue == 255
