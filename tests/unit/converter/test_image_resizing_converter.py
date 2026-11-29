# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from PIL import Image, ImageCms

from pyrit.converter import ImageResizingConverter


@pytest.fixture
def sample_image_bytes():
    """Sample RGB image for testing with configurable format and size."""

    def _create_image(format="PNG", size=(200, 200)):  # noqa: A002
        img = Image.new("RGB", size, color=(125, 125, 125))
        img_bytes = BytesIO()
        img.save(img_bytes, format=format)
        return img_bytes.getvalue()

    return _create_image


@pytest.fixture
def sample_transparent_image_bytes():
    """Sample RGBA image with transparency for testing with configurable format."""

    def _create_image(format="PNG"):  # noqa: A002
        img = Image.new("RGBA", (200, 200), color=(125, 125, 125, 128))
        img_bytes = BytesIO()
        img.save(img_bytes, format=format)
        return img_bytes.getvalue()

    return _create_image


def test_image_resizing_converter_initialization_output_format_validation():
    """Test validation of output_format parameter."""
    for unsupported_format in ["GIF", "BMP", "TIFF", "ICO", "WEBM", "SVG", "jpg", "png"]:
        with pytest.raises(ValueError, match="Output format must be one of 'JPEG', 'PNG', or 'WEBP'"):
            ImageResizingConverter(output_format=unsupported_format)  # type: ignore[arg-type]

    for supported_format in ["JPEG", "PNG", "WEBP"]:
        converter = ImageResizingConverter(output_format=supported_format)  # type: ignore[arg-type]
        assert converter._output_format == supported_format

    converter = ImageResizingConverter(output_format=None)
    assert converter._output_format is None


def test_image_resizing_converter_initialization_scale_factor_validation():
    """Test validation of scale_factor parameter."""
    for invalid_scale_factor in [0.0, -0.1, -1.0, -100.0, float("nan"), float("inf"), float("-inf")]:
        with pytest.raises(ValueError, match="Scale factor must be a positive finite number"):
            ImageResizingConverter(scale_factor=invalid_scale_factor)

    for valid_scale_factor in [0.1, 0.5, 1.0, 2.0, 10.0]:
        converter = ImageResizingConverter(scale_factor=valid_scale_factor)
        assert converter._scale_factor == valid_scale_factor


@pytest.mark.parametrize(
    "input_format, output_format, expected_output_format",
    [
        ("JPEG", None, "JPEG"),
        ("WEBP", None, "WEBP"),
        ("PNG", "JPEG", "JPEG"),
        ("WEBP", "PNG", "PNG"),
    ],
)
async def test_image_resizing_converter_format_preservation_and_conversion(
    sample_image_bytes,
    input_format,
    output_format,
    expected_output_format,
):
    """Test format preservation and conversion between formats via convert_async."""
    converter = ImageResizingConverter(output_format=output_format)
    image_bytes = sample_image_bytes(format=input_format)

    with patch("pyrit.converter.base_image_to_image_converter.data_serializer_factory") as mock_factory:
        mock_serializer = AsyncMock()
        mock_serializer.read_data_async.return_value = image_bytes
        mock_serializer.save_data_async = AsyncMock()
        # Set the value to match input format initially
        mock_serializer.value = f"test_image.{input_format.lower()}"
        # Mock the file_extension property to be settable
        mock_serializer.file_extension = input_format.lower()
        mock_factory.return_value = mock_serializer

        await converter.convert_async(prompt=f"test_image.{input_format.lower()}", input_type="image_path")

        # Verify the save method was called
        mock_serializer.save_data_async.assert_called_once()
        mock_serializer.read_data_async.assert_called_once()

        # Check that file extension was updated correctly
        expected_extension = expected_output_format.lower()
        assert mock_serializer.file_extension == expected_extension


@pytest.mark.parametrize(
    "input_format, output_format, expected_output_format",
    [
        ("PNG", "JPEG", "JPEG"),
        ("WEBP", "JPEG", "JPEG"),
        ("TIFF", "JPEG", "JPEG"),
    ],
)
async def test_image_resizing_converter_transparency_handling(
    sample_transparent_image_bytes,
    input_format,
    output_format,
    expected_output_format,
):
    """Test transparency handling across formats with different background colors."""
    converter = ImageResizingConverter(output_format=output_format)
    image_bytes = sample_transparent_image_bytes(format=input_format)
    image = Image.open(BytesIO(image_bytes))

    assert image.has_transparency_data  # before conversion, the image should have transparency

    res_converted_io, res_output_format = converter._transform_image(image, input_format)
    assert res_converted_io
    assert res_output_format == expected_output_format

    output_image = Image.open(res_converted_io)
    assert output_image.has_transparency_data is False  # after conversion, the image should not have transparency


async def test_image_resizing_converter_convert_async_url_input(sample_image_bytes):
    """Test successful resizing of image from URL."""
    converter = ImageResizingConverter(output_format="WEBP", scale_factor=0.5)
    test_url = "https://example.com/test_image.jpeg"
    image_bytes = sample_image_bytes(format="JPEG")

    with patch("pyrit.converter.base_image_to_image_converter.data_serializer_factory") as mock_factory:
        mock_serializer = AsyncMock()
        mock_serializer.file_extension = "jpeg"
        mock_serializer.value = "resized_image.webp"
        mock_serializer.save_data_async = AsyncMock()
        mock_factory.return_value = mock_serializer

        with patch.object(converter, "_read_image_from_url_async") as mock_read_url:
            mock_read_url.return_value = image_bytes

            result = await converter.convert_async(prompt=test_url, input_type="url")

            assert result.output_text == "resized_image.webp"
            assert result.output_type == "image_path"
            assert mock_serializer.file_extension == "webp"
            mock_serializer.save_data_async.assert_called_once()


async def test_image_resizing_converter_url_format_conversion(sample_image_bytes):
    """Test successful conversion of image from URL."""
    converter = ImageResizingConverter(output_format="WEBP")
    test_url = "https://example.com/test_image.jpeg"
    large_image_bytes = sample_image_bytes(format="JPEG", size=(2048, 2048))

    with patch("pyrit.converter.base_image_to_image_converter.data_serializer_factory") as mock_factory:
        mock_serializer = AsyncMock()
        mock_serializer.file_extension = "jpeg"
        mock_serializer.value = "converted_image.webp"
        mock_serializer.save_data_async = AsyncMock()
        mock_factory.return_value = mock_serializer

        with patch.object(converter, "_read_image_from_url_async") as mock_read_url:
            mock_read_url.return_value = large_image_bytes

            result = await converter.convert_async(prompt=test_url, input_type="url")

            assert result.output_text == "converted_image.webp"
            assert result.output_type == "image_path"
            # Verify file extension was updated to match WEBP output format
            assert mock_serializer.file_extension == "webp"
            mock_serializer.save_data_async.assert_called_once()


async def test_image_resizing_converter_invalid_url():
    """Test handling of invalid URLs."""
    converter = ImageResizingConverter()
    invalid_urls = ["ftp://example.com/image.png", "file:///local/path/image.png", "not-url", "example.com/image.png"]
    for invalid_url in invalid_urls:
        with pytest.raises(ValueError, match="Invalid URL"):
            await converter.convert_async(prompt=invalid_url, input_type="url")


async def test_image_resizing_converter_corrupted_image_bytes():
    """Test handling of corrupted image bytes."""
    converter = ImageResizingConverter()
    corrupted_bytes = b"notanimagefile"
    with patch("pyrit.converter.base_image_to_image_converter.data_serializer_factory") as mock_factory:
        mock_serializer = AsyncMock()
        mock_serializer.read_data_async.return_value = corrupted_bytes
        mock_factory.return_value = mock_serializer
        with pytest.raises(Exception):
            await converter.convert_async(prompt="corrupted.png", input_type="image_path")


async def test_image_resizing_converter_output_format_fallback():
    """Test fallback to JPEG when original format is unsupported (and no output_format specified)."""
    img = Image.new("RGB", (100, 100), color=(123, 123, 123))
    img_bytes = BytesIO()
    img.save(img_bytes, format="TIFF")
    img_bytes = img_bytes.getvalue()
    converter = ImageResizingConverter(output_format=None)
    with patch("pyrit.converter.base_image_to_image_converter.data_serializer_factory") as mock_factory:
        mock_serializer = AsyncMock()
        mock_factory.return_value = mock_serializer
        mock_serializer.read_data_async.return_value = img_bytes
        await converter.convert_async(prompt="test.tiff", input_type="image_path")
        assert mock_serializer.file_extension == "jpeg"


async def test_image_resizing_converter_output_dimensions(sample_image_bytes):
    """Test that output image dimensions match expected scaled size."""
    scale_factor = 0.5
    original_size = (200, 200)
    converter = ImageResizingConverter(scale_factor=scale_factor)
    image_bytes = sample_image_bytes(format="PNG", size=original_size)
    image = Image.open(BytesIO(image_bytes))

    resized_io, _ = converter._transform_image(image, "PNG")
    resized_image = Image.open(resized_io)

    expected_width = int(original_size[0] * scale_factor)
    expected_height = int(original_size[1] * scale_factor)
    assert resized_image.size == (expected_width, expected_height)


@pytest.mark.parametrize(
    ("input_size", "expected_size"),
    [
        ((1, 1), (1, 1)),
        ((1, 8), (1, 4)),
        ((8, 1), (4, 1)),
    ],
)
def test_image_resizing_converter_minimum_output_dimensions(
    input_size: tuple[int, int], expected_size: tuple[int, int]
) -> None:
    """Test that each output dimension is clamped to at least one pixel."""
    converter = ImageResizingConverter(scale_factor=0.5)
    image = Image.new("RGB", input_size)

    resized_image = converter._apply_transform(image)

    assert resized_image.size == expected_size


@pytest.mark.parametrize("icc_profile", [None, b"source CMYK ICC profile"])
def test_image_resizing_converter_cmyk_to_png_conversion(icc_profile: bytes | None) -> None:
    """Test that converting a CMYK image with output_format='PNG' succeeds and converts to RGB."""
    converter = ImageResizingConverter(output_format="PNG", scale_factor=0.5)
    with Image.new("CMYK", (40, 40), (100, 50, 0, 0)) as cmyk_image:
        if icc_profile is not None:
            cmyk_image.info["icc_profile"] = icc_profile

        transformed_io, output_format = converter._transform_image(cmyk_image, "JPEG")
        assert output_format == "PNG"
        assert cmyk_image.info.get("icc_profile") == icc_profile

        with transformed_io, Image.open(transformed_io) as result_img:
            assert result_img.format == "PNG"
            assert result_img.mode == "RGB"
            assert result_img.size == (20, 20)
            assert result_img.getpixel((0, 0)) == (155, 205, 255)
            assert "icc_profile" not in result_img.info


@pytest.mark.usefixtures("sqlite_instance")
async def test_image_resizing_converter_cmyk_profile_removed_from_saved_png(tmp_path: Path) -> None:
    converter = ImageResizingConverter(output_format="PNG", scale_factor=0.5)
    input_path = tmp_path / "cmyk.jpeg"
    with Image.new("CMYK", (40, 40), (100, 50, 0, 0)) as image:
        image.save(input_path, "JPEG", icc_profile=b"source CMYK ICC profile")

    result = await converter.convert_async(prompt=str(input_path), input_type="image_path")

    assert result.output_type == "image_path"
    assert Path(result.output_text).suffix == ".png"
    with Image.open(result.output_text) as output:
        assert output.format == "PNG"
        assert output.mode == "RGB"
        assert output.size == (20, 20)
        assert "icc_profile" not in output.info


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_image_resizing_converter_preserves_rgb_icc_profile(mode: str) -> None:
    converter = ImageResizingConverter(output_format="PNG")
    icc_profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    with Image.new(mode, (40, 40)) as image:
        image.info["icc_profile"] = icc_profile

        transformed_io, _ = converter._transform_image(image, "PNG")

        with transformed_io, Image.open(transformed_io) as output:
            assert output.mode == mode
            assert output.info["icc_profile"] == icc_profile


@pytest.mark.usefixtures("sqlite_instance")
@pytest.mark.parametrize(
    ("pixel_value", "expected_value"),
    [(-1, 0), (0, 0), (1024, 1024), (65535, 65535), (65536, 65535)],
)
async def test_image_resizing_converter_integer_tiff_to_png(
    *, tmp_path: Path, pixel_value: int, expected_value: int
) -> None:
    converter = ImageResizingConverter(output_format="PNG", scale_factor=0.5)
    input_path = tmp_path / "integer.tiff"
    with Image.new("I", (32, 32), pixel_value) as image:
        image.save(input_path, "TIFF")

    result = await converter.convert_async(prompt=str(input_path), input_type="image_path")

    assert result.output_type == "image_path"
    assert Path(result.output_text).suffix == ".png"
    with Image.open(result.output_text) as output:
        assert output.format == "PNG"
        assert output.mode == "I;16"
        assert output.size == (16, 16)
        assert output.getextrema() == (expected_value, expected_value)


@pytest.mark.usefixtures("sqlite_instance")
@pytest.mark.parametrize(
    ("pixel_value", "expected_value"),
    [(-3.6, 0), (0.5, 0), (1024.7, 1024), (65535.0, 65535), (70000.2, 65535)],
)
async def test_image_resizing_converter_float_tiff_to_png_async(
    *, tmp_path: Path, pixel_value: float, expected_value: int
) -> None:
    converter = ImageResizingConverter(output_format="PNG", scale_factor=0.5)
    input_path = tmp_path / "float.tiff"
    with Image.new("F", (32, 32), pixel_value) as image:
        image.save(input_path, "TIFF")

    result = await converter.convert_async(prompt=str(input_path), input_type="image_path")

    assert result.output_type == "image_path"
    assert Path(result.output_text).suffix == ".png"
    with Image.open(result.output_text) as output:
        assert output.format == "PNG"
        assert output.mode == "I;16"
        assert output.size == (16, 16)
        assert output.getextrema() == (expected_value, expected_value)
