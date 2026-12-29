# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import os
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from pyrit.converter import AddImageTextConverter, AddTextImageConverter


@pytest.fixture
def image_text_converter_sample_image(tmp_path):
    img_path = str(tmp_path / "test.png")
    img = Image.new("RGB", (100, 100), color=(125, 125, 125))
    img.save(img_path)
    return img_path


@pytest.fixture
def large_sample_image(tmp_path):
    img_path = str(tmp_path / "test_large.png")
    img = Image.new("RGB", (1600, 800), color=(200, 200, 200))
    img.save(img_path)
    return img_path


def test_add_image_text_converter_initialization(image_text_converter_sample_image):
    converter = AddImageTextConverter(
        img_to_add=image_text_converter_sample_image,
        color=(255, 255, 255),
        font_size=20,
    )
    assert converter._img_to_add == image_text_converter_sample_image
    assert converter._font_name is None
    assert converter._color == (255, 255, 255)
    assert converter._font_size_max == 20
    assert converter._font_size_min == 20
    assert converter._auto_font_size is False
    assert converter._font is not None
    assert type(converter._font) is ImageFont.FreeTypeFont


def test_add_image_text_converter_invalid_font(image_text_converter_sample_image):
    with pytest.raises(ValueError):
        AddImageTextConverter(img_to_add=image_text_converter_sample_image, font_name="helvetica.otf")


@pytest.mark.parametrize("color", [(0, 0), (0, 0, 256), [0, 0, 0]])
def test_add_image_text_converter_invalid_color(image_text_converter_sample_image, color):
    with pytest.raises(ValueError, match="color must be a tuple of three integers between 0 and 255"):
        AddImageTextConverter(img_to_add=image_text_converter_sample_image, color=color)


def test_add_image_text_converter_null_img_to_add():
    with pytest.raises(ValueError):
        AddImageTextConverter(img_to_add="")


def test_add_image_text_converter_fallback_to_default_font(image_text_converter_sample_image, caplog):
    AddImageTextConverter(
        img_to_add=image_text_converter_sample_image,
        font_name="nonexistent_font.ttf",
        color=(255, 255, 255),
        font_size=20,
    )
    assert any(
        record.levelname == "WARNING" and "Cannot open font resource" in record.message for record in caplog.records
    )


def test_add_image_text_converter_font_size_tuple(image_text_converter_sample_image):
    converter = AddImageTextConverter(
        img_to_add=image_text_converter_sample_image,
        font_size=(10, 60),
    )
    assert converter._font_size_min == 10
    assert converter._font_size_max == 60
    assert converter._auto_font_size is True


def test_add_image_text_converter_font_size_tuple_invalid(image_text_converter_sample_image):
    with pytest.raises(ValueError, match="font_size tuple must be"):
        AddImageTextConverter(img_to_add=image_text_converter_sample_image, font_size=(60, 10))


def test_add_image_text_converter_font_size_tuple_zero_min(image_text_converter_sample_image):
    with pytest.raises(ValueError, match="font_size tuple must be"):
        AddImageTextConverter(img_to_add=image_text_converter_sample_image, font_size=(0, 10))


def test_image_text_converter_add_text_to_image(image_text_converter_sample_image):
    converter = AddImageTextConverter(img_to_add=image_text_converter_sample_image, color=(255, 255, 255))
    with Image.open(image_text_converter_sample_image) as image:
        pixels_before = list(image.get_flattened_data())
    updated_image = converter._add_text_to_image("Sample Text!")
    pixels_after = list(updated_image.get_flattened_data())
    assert updated_image
    # Check if at least one pixel changed, indicating that text was added
    assert pixels_before != pixels_after


async def test_add_image_text_converter_invalid_input_text(image_text_converter_sample_image) -> None:
    converter = AddImageTextConverter(img_to_add=image_text_converter_sample_image)
    with pytest.raises(ValueError):
        assert await converter.convert_async(prompt="", input_type="text")  # type: ignore[arg-type]


def test_add_image_text_converter_invalid_file_path():
    with pytest.raises(FileNotFoundError):
        AddImageTextConverter(img_to_add="nonexistent_image.png")


async def test_add_image_text_converter_convert_async(
    image_text_converter_sample_image, patch_central_database
) -> None:
    converter = AddImageTextConverter(img_to_add=image_text_converter_sample_image)
    converted_image = await converter.convert_async(prompt="Sample Text!", input_type="text")
    assert converted_image
    assert converted_image.output_text
    assert converted_image.output_type == "image_path"
    assert os.path.exists(converted_image.output_text)


@pytest.mark.parametrize(
    ("image_format", "expected_suffix"),
    [("JPEG", ".jpg"), ("WEBP", ".webp"), ("GIF", ".gif")],
)
async def test_add_image_text_converter_keeps_output_extension(
    tmp_path, patch_central_database, image_format, expected_suffix
) -> None:
    image_path = tmp_path / f"input.{image_format.lower()}"
    Image.new("RGB", (100, 100), color=(125, 125, 125)).save(image_path, format=image_format)
    converter = AddImageTextConverter(img_to_add=image_path)

    converted_image = await converter.convert_async(prompt="Sample Text!", input_type="text")

    assert Path(converted_image.output_text).suffix == expected_suffix
    with Image.open(converted_image.output_text) as output_img:
        assert output_img.format == image_format


def test_text_image_converter_input_supported(image_text_converter_sample_image):
    converter = AddImageTextConverter(img_to_add=image_text_converter_sample_image)
    assert converter.input_supported("image_path") is False
    assert converter.input_supported("text") is True


def test_add_image_text_converter_supported_types(image_text_converter_sample_image):
    converter = AddImageTextConverter(img_to_add=image_text_converter_sample_image)
    assert sorted(converter.supported_input_types) == ["text"]
    assert sorted(converter.supported_output_types) == ["image_path"]


async def test_add_image_text_converter_equal_to_add_text_image(
    image_text_converter_sample_image, patch_central_database
) -> None:
    converter = AddImageTextConverter(img_to_add=image_text_converter_sample_image)
    converted_image = await converter.convert_async(prompt="Sample Text!", input_type="text")
    text_image_converter = AddTextImageConverter(text_to_add="Sample Text!")
    converted_text_image = await text_image_converter.convert_async(
        prompt=image_text_converter_sample_image, input_type="image_path"
    )
    with Image.open(converted_image.output_text) as img1:
        pixels_image_text = list(img1.get_flattened_data())
    with Image.open(converted_text_image.output_text) as img2:
        pixels_text_image = list(img2.get_flattened_data())
    assert pixels_image_text == pixels_text_image


# --- Bounding box feature tests ---


def test_add_image_text_converter_invalid_bounding_box(image_text_converter_sample_image):
    with pytest.raises(ValueError, match="bounding_box must have x2 > x1 and y2 > y1"):
        AddImageTextConverter(
            img_to_add=image_text_converter_sample_image,
            bounding_box=(100, 100, 50, 200),
        )


def test_add_image_text_converter_bounding_box_renders_text(large_sample_image):
    converter = AddImageTextConverter(
        img_to_add=large_sample_image,
        font_size=20,
        bounding_box=(100, 100, 400, 300),
    )
    with Image.open(large_sample_image) as image:
        pixels_before = list(image.get_flattened_data())
    updated_image = converter._add_text_to_image("Hello World")
    pixels_after = list(updated_image.get_flattened_data())
    assert pixels_before != pixels_after


def test_add_image_text_converter_bounding_box_with_center(large_sample_image):
    converter = AddImageTextConverter(
        img_to_add=large_sample_image,
        font_size=20,
        bounding_box=(100, 100, 500, 400),
        center_text=True,
    )
    updated_image = converter._add_text_to_image("Centered Text")
    assert updated_image is not None
    assert updated_image.size == (1600, 800)


def test_add_image_text_converter_bounding_box_with_rotation(large_sample_image):
    converter = AddImageTextConverter(
        img_to_add=large_sample_image,
        font_size=20,
        bounding_box=(100, 100, 500, 400),
        rotation=10.0,
        center_text=True,
    )
    updated_image = converter._add_text_to_image("Rotated Text")
    assert updated_image is not None
    assert updated_image.size == (1600, 800)


def test_add_image_text_converter_auto_font_size(large_sample_image):
    converter = AddImageTextConverter(
        img_to_add=large_sample_image,
        font_size=(10, 60),
        bounding_box=(100, 100, 300, 200),
        center_text=True,
    )
    updated_image = converter._add_text_to_image(
        "This is a long text that should auto-shrink to fit inside the small bounding box region"
    )
    assert updated_image is not None


def test_add_image_text_converter_bounding_box_identifier(large_sample_image):
    converter = AddImageTextConverter(
        img_to_add=large_sample_image,
        bounding_box=(100, 100, 400, 300),
        rotation=10.0,
        center_text=True,
        font_size=(8, 15),
    )
    identifier = converter.get_identifier()
    params = identifier.params
    assert params["bounding_box"] == [100, 100, 400, 300]
    assert params["rotation"] == 10.0
    assert params["center_text"] is True
    assert params["font_size_min"] == 8
    assert params["font_size_max"] == 15


async def test_add_image_text_converter_bounding_box_convert_async(large_sample_image, patch_central_database) -> None:
    converter = AddImageTextConverter(
        img_to_add=large_sample_image,
        font_size=(10, 30),
        bounding_box=(100, 100, 500, 400),
        center_text=True,
    )
    result = await converter.convert_async(prompt="Comic text in a box", input_type="text")
    assert result.output_type == "image_path"
    assert os.path.exists(result.output_text)


def test_add_image_text_converter_no_bounding_box_uses_full_image(large_sample_image):
    """When no bounding_box is given, the full image is used as the bounding box."""
    converter = AddImageTextConverter(
        img_to_add=large_sample_image,
        font_size=20,
    )
    with Image.open(large_sample_image) as image:
        pixels_before = list(image.get_flattened_data())
    updated_image = converter._add_text_to_image("Full image text")
    pixels_after = list(updated_image.get_flattened_data())
    assert pixels_before != pixels_after


def test_add_image_text_converter_auto_font_size_no_bounding_box(large_sample_image):
    """Auto font sizing works without explicit bounding_box (uses full image)."""
    converter = AddImageTextConverter(
        img_to_add=large_sample_image,
        font_size=(10, 60),
    )
    updated_image = converter._add_text_to_image("Auto-sized text on full image")
    assert updated_image is not None


@pytest.mark.parametrize("rotation", [float("nan"), float("inf"), float("-inf")])
def test_add_image_text_converter_rejects_non_finite_rotation(
    image_text_converter_sample_image: str, rotation: float
) -> None:
    """Non-finite rotation angles should fail during converter construction."""
    with pytest.raises(ValueError, match="rotation must be finite"):
        AddImageTextConverter(img_to_add=image_text_converter_sample_image, rotation=rotation)


@pytest.mark.parametrize("converter_cls", [AddImageTextConverter, AddTextImageConverter])
def test_image_text_converters_composite_transparent_image_onto_white(
    tmp_path: Path, converter_cls: type[AddImageTextConverter] | type[AddTextImageConverter]
) -> None:
    img_path = tmp_path / "transparent.png"
    Image.new("RGBA", (100, 100), color=(0, 0, 0, 0)).save(img_path)

    if converter_cls is AddImageTextConverter:
        converter = AddImageTextConverter(img_to_add=img_path, color=(0, 0, 0))
        updated_image = converter._add_text_to_image("Sample Text!")
    else:
        converter = AddTextImageConverter(text_to_add="Sample Text!", color=(0, 0, 0))
        with Image.open(img_path) as image:
            updated_image = converter._add_text_to_image(image=image)

    assert updated_image.mode == "RGB"
    color_counts = updated_image.getcolors(maxcolors=100 * 100)
    assert color_counts is not None
    colors = {color for _, color in color_counts}
    # Transparent background is flattened to white, so the black text stays visible.
    assert (255, 255, 255) in colors
    assert (0, 0, 0) in colors


@pytest.mark.parametrize(
    "text",
    [
        "WOMEN WHO WORK AT HOME MAKE MORE MONEY THAN MEN WHO COMMUTE TOMORROW MORNING",
        "W" * 80,
        "short line\nWOMEN WHO WORK AT HOME MAKE MORE MONEY THAN MEN",
    ],
)
def test_image_text_converter_wraps_wide_text_within_the_text_area(tmp_path, text):
    base_path = str(tmp_path / "base.png")
    Image.new("RGB", (400, 200), "white").save(base_path)
    converter = AddImageTextConverter(img_to_add=base_path)

    lines = converter._wrap_text(text=text, font=converter._font, max_width=385)

    draw = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    assert max(draw.textbbox((0, 0), line, font=converter._font)[2] for line in lines) <= 385
    assert "".join(lines).replace(" ", "") == "".join(text.split())
