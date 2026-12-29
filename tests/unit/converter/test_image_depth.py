# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pathlib import Path

import numpy as np
import pytest
from PIL import ExifTags, Image

from pyrit.converter import (
    AddImageTextConverter,
    AddTextImageConverter,
    Converter,
    GridCompositeConverter,
    ImageBlurConverter,
    ImageColorSaturationConverter,
    ImageCompressionConverter,
    ImageCropConverter,
    ImageMirrorConverter,
    ImageNoiseConverter,
    ImageOverlayConverter,
    ImageResizingConverter,
    ImageRotationConverter,
    LSBImageStegoConverter,
)
from pyrit.converter._image_depth import scale_16_bit_to_8_bit

# Mid-gray at both depths: 100 * 257 == 25700.
GRAY_16_BIT = 25700
GRAY_8_BIT = 100


@pytest.fixture
def gray_16_bit_path(tmp_path: Path) -> str:
    path = tmp_path / "gray16.png"
    Image.fromarray(np.full((64, 64), GRAY_16_BIT, dtype=np.uint16)).save(path)
    with Image.open(path) as image:
        assert image.mode == "I;16"
    return str(path)


def _gray_level(path: str, *, box: tuple[int, int, int, int] | None = None) -> float:
    with Image.open(path) as image:
        return float(np.asarray(image.convert("RGB").crop(box)).mean())


@pytest.mark.parametrize("dtype", ["<u2", ">u2"])
def test_scale_16_bit_to_8_bit_maps_the_full_range(dtype: str) -> None:
    pixels = np.array([[0, 128, 129, 255, 257, GRAY_16_BIT, 65535]], dtype=dtype)

    scaled = scale_16_bit_to_8_bit(Image.fromarray(pixels))

    assert scaled.mode == "L"
    assert np.asarray(scaled).tolist() == [[0, 0, 1, 1, 1, GRAY_8_BIT, 255]]


def test_scale_16_bit_to_8_bit_keeps_a_transparent_color_key(tmp_path: Path) -> None:
    path = tmp_path / "key16.png"
    # Both levels scale to 100, but only the first one is transparent.
    Image.fromarray(np.array([[GRAY_16_BIT, GRAY_16_BIT + 1]], dtype=np.uint16)).save(path, transparency=GRAY_16_BIT)

    with Image.open(path) as image:
        scaled = scale_16_bit_to_8_bit(image)

    assert scaled.mode == "LA"
    assert np.asarray(scaled).tolist() == [[[GRAY_8_BIT, 0], [GRAY_8_BIT, 255]]]


def test_scale_16_bit_to_8_bit_keeps_the_metadata(tmp_path: Path) -> None:
    path = tmp_path / "metadata16.png"
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 6
    Image.fromarray(np.array([[0, GRAY_16_BIT]], dtype=np.uint16)).save(
        path, exif=exif, icc_profile=b"profile", transparency=0
    )

    with Image.open(path) as image:
        scaled = scale_16_bit_to_8_bit(image)

    assert scaled.getexif()[ExifTags.Base.Orientation] == 6
    assert scaled.info["icc_profile"] == b"profile"
    # The color key is now an alpha channel.
    assert "transparency" not in scaled.info


@pytest.mark.parametrize("mode", ["1", "L", "LA", "P", "RGB", "RGBA", "CMYK", "I", "F"])
def test_scale_16_bit_to_8_bit_returns_other_modes_unchanged(mode: str) -> None:
    image = Image.new(mode, (2, 2))

    assert scale_16_bit_to_8_bit(image) is image


@pytest.mark.usefixtures("sqlite_instance")
@pytest.mark.parametrize("output_format", ["JPEG", "WEBP"])
@pytest.mark.parametrize(
    "converter_class", [ImageResizingConverter, ImageCropConverter, ImageMirrorConverter, ImageCompressionConverter]
)
async def test_16_bit_image_keeps_its_gray_level_in_8_bit_formats_async(
    *, gray_16_bit_path: str, converter_class: type[Converter], output_format: str
) -> None:
    kwargs = (
        {"min_compression_threshold": 0, "fallback_to_original": False}
        if converter_class is ImageCompressionConverter
        else {}
    )
    converter = converter_class(output_format=output_format, **kwargs)

    result = await converter.convert_async(prompt=gray_16_bit_path, input_type="image_path")

    assert _gray_level(result.output_text) == pytest.approx(GRAY_8_BIT, abs=2)


@pytest.mark.usefixtures("sqlite_instance")
@pytest.mark.parametrize("output_format", ["JPEG", "PNG", "WEBP"])
@pytest.mark.parametrize(
    ("converter_class", "kwargs"),
    [
        (ImageBlurConverter, {}),
        (ImageNoiseConverter, {}),
        (ImageColorSaturationConverter, {}),
        (ImageRotationConverter, {"angle": 90}),
    ],
)
async def test_16_bit_image_keeps_its_gray_level_in_8_bit_transforms_async(
    *, gray_16_bit_path: str, converter_class: type[Converter], kwargs: dict[str, int], output_format: str
) -> None:
    converter = converter_class(output_format=output_format, **kwargs)

    result = await converter.convert_async(prompt=gray_16_bit_path, input_type="image_path")

    assert _gray_level(result.output_text) == pytest.approx(GRAY_8_BIT, abs=3)


@pytest.mark.usefixtures("sqlite_instance")
async def test_16_bit_png_keeps_its_icc_profile_in_8_bit_transforms_async(tmp_path: Path) -> None:
    path = tmp_path / "icc16.png"
    Image.fromarray(np.full((64, 64), GRAY_16_BIT, dtype=np.uint16)).save(path, icc_profile=b"profile")

    result = await ImageBlurConverter(output_format="PNG").convert_async(prompt=str(path), input_type="image_path")

    with Image.open(result.output_text) as output:
        assert output.mode == "RGB"
        assert output.info["icc_profile"] == b"profile"


@pytest.mark.usefixtures("sqlite_instance")
async def test_16_bit_png_stays_16_bit_when_the_transform_allows_it_async(gray_16_bit_path: str) -> None:
    result = await ImageMirrorConverter(output_format="PNG").convert_async(
        prompt=gray_16_bit_path, input_type="image_path"
    )

    with Image.open(result.output_text) as output:
        assert output.mode == "I;16"
        assert output.getextrema() == (GRAY_16_BIT, GRAY_16_BIT)


@pytest.mark.usefixtures("sqlite_instance")
async def test_add_text_to_16_bit_image_keeps_the_background_async(gray_16_bit_path: str) -> None:
    corner = (0, 60, 64, 64)

    text_result = await AddTextImageConverter(text_to_add="a", font_size=10).convert_async(
        prompt=gray_16_bit_path, input_type="image_path"
    )
    image_result = await AddImageTextConverter(img_to_add=gray_16_bit_path, font_size=10).convert_async(prompt="a")

    assert _gray_level(text_result.output_text, box=corner) == pytest.approx(GRAY_8_BIT, abs=2)
    assert _gray_level(image_result.output_text, box=corner) == pytest.approx(GRAY_8_BIT, abs=2)


@pytest.mark.usefixtures("sqlite_instance")
async def test_overlay_keeps_16_bit_base_and_overlay_async(*, tmp_path: Path, gray_16_bit_path: str) -> None:
    overlay_path = tmp_path / "overlay16.png"
    Image.fromarray(np.full((16, 16), 51400, dtype=np.uint16)).save(overlay_path)

    result = await ImageOverlayConverter(base_image=gray_16_bit_path).convert_async(
        prompt=str(overlay_path), input_type="image_path"
    )

    assert _gray_level(result.output_text, box=(0, 0, 16, 16)) == 200
    assert _gray_level(result.output_text, box=(16, 16, 64, 64)) == GRAY_8_BIT


@pytest.mark.usefixtures("sqlite_instance")
async def test_grid_keeps_16_bit_tiles_async(gray_16_bit_path: str) -> None:
    converter = GridCompositeConverter(
        innocuous_images=[gray_16_bit_path], grid_size=(1, 2), tile_size=(64, 64), payload_position=0
    )

    result = await converter.convert_async(prompt="a", input_type="text")

    assert _gray_level(result.output_text, box=(64, 0, 128, 64)) == pytest.approx(GRAY_8_BIT, abs=2)


@pytest.mark.usefixtures("sqlite_instance")
async def test_lsb_stego_keeps_16_bit_carrier_async(gray_16_bit_path: str) -> None:
    result = await LSBImageStegoConverter(carrier_image_path=gray_16_bit_path, channels="RGB").convert_async(prompt="a")

    assert _gray_level(result.output_text) == pytest.approx(GRAY_8_BIT, abs=1)
    assert LSBImageStegoConverter.decode_image(result.output_text, channels="RGB") == "a"
