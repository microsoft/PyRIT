# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import threading
from io import BytesIO
from unittest.mock import AsyncMock, patch

import pytest
from PIL import Image

from pyrit.converter import ImageColorSaturationConverter, ImageResizingConverter, ImageRotationConverter
from pyrit.converter.base_image_to_image_converter import BaseImageToImageConverter


def _png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (32, 32), color=(125, 125, 125)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.parametrize(
    "converter",
    [ImageColorSaturationConverter(), ImageResizingConverter(scale_factor=0.5), ImageRotationConverter(angle=90)],
    ids=["saturation", "resizing", "rotation"],
)
async def test_image_transformation_runs_off_the_event_loop_async(converter: BaseImageToImageConverter) -> None:
    loop_thread_id = threading.get_ident()
    transform_thread_ids: list[int] = []
    transform_image = converter._transform_image

    def recording_transform(image: Image.Image, original_format: str) -> tuple[BytesIO, str]:
        transform_thread_ids.append(threading.get_ident())
        return transform_image(image=image, original_format=original_format)

    with (
        patch("pyrit.converter.base_image_to_image_converter.data_serializer_factory") as mock_factory,
        patch.object(converter, "_transform_image", side_effect=recording_transform),
    ):
        mock_serializer = AsyncMock()
        mock_serializer.read_data_async.return_value = _png_bytes()
        mock_serializer.value = "converted.png"
        mock_factory.return_value = mock_serializer

        result = await converter.convert_async(prompt="input.png", input_type="image_path")

    assert result.output_text == "converted.png"
    mock_serializer.save_data_async.assert_awaited_once()
    assert len(transform_thread_ids) == 1
    assert transform_thread_ids[0] != loop_thread_id


def _gray16_image() -> Image.Image:
    """Mid-dark 16-bit gray: 25700 of 65535 is 100 of 255."""
    import numpy as np

    return Image.fromarray(np.full((64, 64), 25700, dtype=np.uint16))


def _pixel(buffer: BytesIO) -> object:
    buffer.seek(0)
    with Image.open(buffer) as image:
        image.load()
        return image.getpixel((image.width // 2, image.height // 2))


@pytest.mark.parametrize("output_format", ["PNG", "JPEG", "WEBP"])
def test_16bit_grayscale_blur_scales_instead_of_clipping_to_white(output_format: str) -> None:
    """Blur of a 16-bit gray image keeps its level (~100) in every output format."""
    from pyrit.converter import ImageBlurConverter

    converter = ImageBlurConverter(output_format=output_format)  # type: ignore[arg-type]
    buffer, _ = converter._transform_image(image=_gray16_image(), original_format="PNG")

    pixel = _pixel(buffer)
    assert isinstance(pixel, tuple)
    assert all(abs(channel - 100) <= 2 for channel in pixel[:3])


@pytest.mark.parametrize("output_format", ["JPEG", "WEBP"])
def test_16bit_grayscale_resize_to_8bit_format_scales(output_format: str) -> None:
    """Resizing 16-bit gray to JPEG/WEBP scales to ~100 instead of clipping to white."""
    converter = ImageResizingConverter(output_format=output_format, scale_factor=0.5)  # type: ignore[arg-type]
    buffer, _ = converter._transform_image(image=_gray16_image(), original_format="PNG")

    pixel = _pixel(buffer)
    channels = pixel[:3] if isinstance(pixel, tuple) else (pixel,)
    assert all(abs(channel - 100) <= 2 for channel in channels)


def test_16bit_grayscale_resize_to_png_keeps_depth() -> None:
    """PNG output preserves the original 16-bit value."""
    converter = ImageResizingConverter(output_format="PNG", scale_factor=0.5)
    buffer, _ = converter._transform_image(image=_gray16_image(), original_format="PNG")

    assert _pixel(buffer) == 25700


@pytest.mark.parametrize("output_format", ["JPEG", "WEBP"])
def test_16bit_grayscale_compression_to_8bit_format_scales(output_format: str) -> None:
    """Compression to JPEG/WEBP scales 16-bit gray instead of clipping it to white."""
    from pyrit.converter import ImageCompressionConverter

    converter = ImageCompressionConverter(output_format=output_format)  # type: ignore[arg-type]
    buffer, _ = converter._compress_image(image=_gray16_image(), original_format="PNG", original_size=10_000)

    pixel = _pixel(buffer)
    channels = pixel[:3] if isinstance(pixel, tuple) else (pixel,)
    assert all(abs(channel - 100) <= 2 for channel in channels)


def test_16bit_grayscale_overlay_and_text_and_lsb_carrier_scale(tmp_path) -> None:
    """Overlay base, add-text base, grid tile, and LSB carrier keep the gray level."""
    from pyrit.converter import AddImageTextConverter, GridCompositeConverter, ImageOverlayConverter
    from pyrit.converter.lsb_image_stego_converter import LSBImageStegoConverter

    gray_path = tmp_path / "gray16.png"
    _gray16_image().save(gray_path)
    small_path = tmp_path / "small.png"
    Image.new("RGB", (8, 8), (0, 0, 0)).save(small_path)

    overlay = ImageOverlayConverter(base_image=gray_path, position=(0, 0))
    result = overlay._composite_images(base=_gray16_image(), overlay=Image.new("RGB", (8, 8), (0, 0, 0)))
    assert result.getpixel((32, 32))[:3] == (100, 100, 100)

    text_converter = AddImageTextConverter(img_to_add=gray_path)
    rendered = text_converter._composite_overlay(
        image=_gray16_image(),
        overlay=Image.new("RGBA", (64, 64), (0, 0, 0, 0)),
        bounding_box=(0, 0, 64, 64),
    )
    assert rendered.getpixel((32, 32)) == (100, 100, 100)

    grid = GridCompositeConverter(innocuous_images=[str(small_path)] * 3, tile_size=(32, 32))
    assert grid._fit_tile(_gray16_image()).getpixel((16, 16)) == (100, 100, 100)

    lsb = LSBImageStegoConverter(carrier_image_path=gray_path)
    assert lsb._base_image is not None
    assert lsb._base_image.getpixel((32, 32))[:3] == (100, 100, 100)
