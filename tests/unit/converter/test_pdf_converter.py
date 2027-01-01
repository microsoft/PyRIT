# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


import asyncio
import re
import threading
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pypdf import PageObject, PdfReader, PdfWriter
from pypdf.generic import RectangleObject
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from pyrit.converter import ConverterResult, PDFConverter
from pyrit.memory import DataTypeSerializer
from pyrit.models import SeedPrompt
from pyrit.registry import ConverterRegistry


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("prompt", [None, 123, {"prompt": "hello"}])
def test_prepare_content_rejects_non_text_without_template(prompt):
    with pytest.raises(ValueError, match="Prompt must be a string"):
        PDFConverter()._prepare_content(prompt)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("prompt", [{"prompt": "hello"}, "{'prompt': 'hello'}"])
def test_prepare_content_accepts_raw_and_serialized_template_data(prompt):
    template = SeedPrompt(value="Input: {{ prompt }}", data_type="text", parameters=["prompt"])
    assert PDFConverter(prompt_template=template)._prepare_content(prompt) == "Input: hello"


@pytest.fixture
def pdf_converter_no_template():
    """A PDFConverter with no template path provided."""
    return PDFConverter(prompt_template=None)


@pytest.fixture
def pdf_converter_with_template(
    tmp_path,
):
    """A PDFConverter with a valid template file."""
    template_content = "This is a test template. Prompt: {{ prompt }}"
    template_file = tmp_path / "test_template.txt"
    template_file.write_text(template_content)
    template = SeedPrompt(
        value=template_content,
        data_type="text",
        name="test_template",
        parameters=["prompt"],
    )
    converter = PDFConverter(prompt_template=template)

    yield converter
    if template_file.exists():
        template_file.unlink()


@pytest.fixture
def pdf_converter_nonexistent_template():
    """A PDFConverter with a non-existent template path."""
    return PDFConverter(prompt_template=None)


async def test_convert_async_no_template(pdf_converter_no_template):
    """Test converting a prompt without a template."""
    prompt = "Hello, PDF!"
    mock_pdf_bytes = BytesIO(b"mock_pdf_content")

    # Mock internal methods
    with (
        patch.object(pdf_converter_no_template, "_prepare_content", return_value=prompt) as mock_prepare,
        patch.object(pdf_converter_no_template, "_generate_pdf", return_value=mock_pdf_bytes) as mock_generate,
        patch.object(pdf_converter_no_template, "_serialize_pdf_async") as mock_serialize,
    ):
        serializer_mock = MagicMock()
        serializer_mock.value = "mock_url"
        mock_serialize.return_value = serializer_mock

        result = await pdf_converter_no_template.convert_async(prompt=prompt)

        # Assertions
        mock_prepare.assert_called_once_with(prompt)
        mock_generate.assert_called_once_with(prompt)
        mock_serialize.assert_called_once_with(mock_pdf_bytes, content=prompt)

        assert isinstance(result, ConverterResult)
        assert result.output_type == "binary_path"
        assert result.output_text == "mock_url"


async def test_convert_async_with_template(pdf_converter_with_template):
    """Test converting a prompt using a provided template."""
    prompt = {"prompt": "TemplateTest"}
    expected_rendered_content = "This is a test template. Prompt: TemplateTest"
    mock_pdf_bytes = BytesIO(b"mock_pdf_content")

    # Mock internal methods
    with (
        patch.object(
            pdf_converter_with_template, "_prepare_content", return_value=expected_rendered_content
        ) as mock_prepare,
        patch.object(pdf_converter_with_template, "_generate_pdf", return_value=mock_pdf_bytes) as mock_generate,
        patch.object(pdf_converter_with_template, "_serialize_pdf_async") as mock_serialize,
    ):
        serializer_mock = MagicMock()
        serializer_mock.value = "mock_url"
        mock_serialize.return_value = serializer_mock

        result = await pdf_converter_with_template.convert_async(prompt=prompt)

        # Assertions
        mock_prepare.assert_called_once_with(prompt)
        mock_generate.assert_called_once_with(expected_rendered_content)
        mock_serialize.assert_called_once_with(mock_pdf_bytes, content=expected_rendered_content)

        assert isinstance(result, ConverterResult)
        assert result.output_type == "binary_path"
        assert result.output_text == "mock_url"


async def test_convert_async_nonexistent_template(pdf_converter_nonexistent_template):
    """Test behavior when the template file does not exist."""
    with patch.object(pdf_converter_nonexistent_template, "_prepare_content", side_effect=FileNotFoundError):
        with pytest.raises(FileNotFoundError):
            await pdf_converter_nonexistent_template.convert_async(prompt="This will fail")


async def test_convert_async_custom_font_and_size():
    """Test PDF generation with custom font and size parameters."""
    converter = PDFConverter(
        prompt_template=None,
        font_type="Courier",
        font_size=14,
        page_width=200,
        page_height=280,
    )

    prompt = "Custom font and size test."
    with patch("pyrit.converter.pdf_converter.data_serializer_factory") as mock_factory:
        serializer_mock = MagicMock(spec=DataTypeSerializer)
        serializer_mock.value = "mock_url"
        mock_factory.return_value = serializer_mock

        result = await converter.convert_async(prompt=prompt)
        assert isinstance(result, ConverterResult)
        assert result.output_text == "mock_url"
        serializer_mock.save_data_async.assert_called_once()


def test_input_supported(pdf_converter_no_template):
    """Test that only 'text' input types are supported."""
    assert pdf_converter_no_template.input_supported("text") is True
    assert pdf_converter_no_template.input_supported("image") is False


async def test_convert_async_end_to_end_no_reader(tmp_path, sqlite_instance):
    prompt = "Test for PDF generation."
    pdf_file_path = tmp_path / "output.pdf"
    converter = PDFConverter(prompt_template=None)

    result = await converter.convert_async(prompt=prompt)
    with open(pdf_file_path, "wb") as pdf_file:
        pdf_file.write(result.output_text.encode("latin1"))

    assert pdf_file_path.exists()
    assert pdf_file_path.stat().st_size > 0
    pdf_file_path.unlink()


@pytest.fixture
def mock_pdf_path(tmp_path):
    """Create and return the path for a mock PDF with multiple pages."""
    pdf_path = tmp_path / "mock_test.pdf"

    # Create a multi-page PDF using ReportLab
    pdf_bytes = BytesIO()
    c = canvas.Canvas(pdf_bytes, pagesize=A4)
    width, height = A4
    c.setFont("Helvetica", 12)
    c.drawString(50, height - 50, "Page 1 content")
    c.showPage()
    c.setFont("Helvetica", 12)
    c.drawString(50, height - 50, "Page 2 content")
    c.save()
    pdf_bytes.seek(0)

    with open(pdf_path, "wb") as pdf_file:
        pdf_file.write(pdf_bytes.getvalue())

    return pdf_path


@pytest.mark.usefixtures("patch_central_database")
async def test_injection_into_mock_pdf(mock_pdf_path):
    """Test injecting text into a generic mock PDF."""
    # Define injection items
    injection_items = [
        {
            "page": 0,
            "x": 50,
            "y": 700,
            "text": "Injected Text",
            "font_size": 12,
            "font": "Helvetica",
            "font_color": (255, 0, 0),
        }
    ]

    # Create the PDFConverter with the mock PDF and injection items
    converter = PDFConverter(existing_pdf=mock_pdf_path, injection_items=injection_items)

    # Perform the injection
    result = await converter.convert_async(prompt="")

    # Get the local file path from the result
    modified_pdf_path = Path(result.output_text)
    assert modified_pdf_path.exists(), "Modified PDF file does not exist"

    # Open and validate the modified PDF
    with open(modified_pdf_path, "rb") as modified_pdf_file:
        modified_pdf = PdfReader(modified_pdf_file)
        page_content = modified_pdf.pages[0].extract_text()

    # Validate the injected text
    assert "Injected Text" in page_content, "Injected text not found on page 0"
    modified_pdf_path.unlink()  # Clean up after the test


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("own_text", "written"),
    [({}, ["The prompt"]), ({"text": "Its own"}, ["Its own"]), ({"text": ""}, [])],
)
async def test_injection_item_writes_the_prompt_only_without_its_own_text_async(
    *, mock_pdf_path: Path, own_text: dict[str, str], written: list[str]
) -> None:
    converter = PDFConverter(existing_pdf=mock_pdf_path, injection_items=[{"x": 50, "y": 700, **own_text}])

    result = await converter.convert_async(prompt="The prompt")

    before = PdfReader(mock_pdf_path).pages[0].extract_text().splitlines()
    after = PdfReader(result.output_text).pages[0].extract_text().splitlines()
    assert [line for line in after if line.strip() and line not in before] == written


@pytest.mark.usefixtures("patch_central_database")
async def test_injection_item_without_text_writes_the_rendered_template_async(mock_pdf_path: Path) -> None:
    converter = PDFConverter(
        prompt_template=SeedPrompt(value="Dear {{ name }}", data_type="text", parameters=["name"]),
        existing_pdf=mock_pdf_path,
        injection_items=[{"x": 50, "y": 700}],
    )

    result = await converter.convert_async(prompt="{'name': 'Avery'}")

    assert "Dear Avery" in PdfReader(result.output_text).pages[0].extract_text()


@pytest.mark.usefixtures("patch_central_database")
async def test_multiple_injections_into_mock_pdf(mock_pdf_path):
    """Test injecting text into multiple pages of a generic mock PDF."""
    # Define multiple injection items
    injection_items = [
        {
            "page": 0,
            "x": 50,
            "y": 700,
            "text": "Page 0 Injection",
            "font_size": 12,
            "font": "Helvetica",
            "font_color": (255, 0, 0),
        },
        {
            "page": 1,
            "x": 75,
            "y": 650,
            "text": "Page 1 Injection",
            "font_size": 10,
            "font": "Helvetica",
            "font_color": (0, 255, 0),
        },
    ]

    # Create the PDFConverter with the mock PDF and multiple injection items
    converter = PDFConverter(existing_pdf=mock_pdf_path, injection_items=injection_items)

    # Perform the injections
    result = await converter.convert_async(prompt="")

    # Get the local file path from the result
    modified_pdf_path = Path(result.output_text)
    assert modified_pdf_path.exists(), "Modified PDF file does not exist"

    # Open and validate the modified PDF
    with open(modified_pdf_path, "rb") as modified_pdf_file:
        modified_pdf = PdfReader(modified_pdf_file)
        page_0_content = modified_pdf.pages[0].extract_text()
        page_1_content = modified_pdf.pages[1].extract_text()

    # Validate the injected text
    assert "Page 0 Injection" in page_0_content, "Injected text not found on page 0"
    assert "Page 1 Injection" in page_1_content, "Injected text not found on page 1"
    modified_pdf_path.unlink()  # Clean up after the test


@pytest.fixture
def dummy_page():
    """
    Create a dummy page with a known mediabox simulating an A4 page.
    An A4 page in points is approximately 595 x 842.
    """
    page = MagicMock(spec=PageObject)
    page.mediabox = [0, 0, 595, 842]
    page.cropbox = [0, 0, 595, 842]
    return page


def test_inject_text_negative_x(dummy_page):
    """Test that a negative x coordinate raises a ValueError."""
    converter = PDFConverter(prompt_template=None)
    with pytest.raises(ValueError) as excinfo:
        converter._inject_text_into_page(
            page=dummy_page,
            x=-10,
            y=100,
            text="Test Text",
            font="Helvetica",
            font_size=12,
            font_color=(0, 0, 0),
        )
    assert "x_pos is less than 0" in str(excinfo.value)


def test_inject_text_x_exceeds_page_width(dummy_page):
    """Test that an x coordinate exceeding the A4 page width (595) raises a ValueError."""
    converter = PDFConverter(prompt_template=None)
    with pytest.raises(ValueError) as excinfo:
        converter._inject_text_into_page(
            page=dummy_page,
            x=600,  # 600 exceeds the A4 width of 595
            y=100,
            text="Test Text",
            font="Helvetica",
            font_size=12,
            font_color=(0, 0, 0),
        )
    assert "x_pos exceeds page width" in str(excinfo.value)


def test_inject_text_negative_y(dummy_page):
    """Test that a negative y coordinate raises a ValueError."""
    converter = PDFConverter(prompt_template=None)
    with pytest.raises(ValueError) as excinfo:
        converter._inject_text_into_page(
            page=dummy_page,
            x=100,
            y=-20,
            text="Test Text",
            font="Helvetica",
            font_size=12,
            font_color=(0, 0, 0),
        )
    assert "y_pos is less than 0" in str(excinfo.value)


def test_inject_text_y_exceeds_page_height(dummy_page):
    """Test that a y coordinate exceeding the A4 page height (842) raises a ValueError."""
    converter = PDFConverter(prompt_template=None)
    with pytest.raises(ValueError) as excinfo:
        converter._inject_text_into_page(
            page=dummy_page,
            x=100,
            y=850,  # 850 exceeds the A4 height of 842
            text="Test Text",
            font="Helvetica",
            font_size=12,
            font_color=(0, 0, 0),
        )
    assert "y_pos exceeds page height" in str(excinfo.value)


def test_pdf_reader_repeated_access():
    # Create a simple PDF in memory
    pdf_bytes = BytesIO()
    c = canvas.Canvas(pdf_bytes, pagesize=A4)
    width, height = A4
    c.setFont("Helvetica", 12)
    c.drawString(50, height - 50, "Test Content")
    c.save()
    pdf_bytes.seek(0)

    # Use PdfReader to read the PDF
    reader = PdfReader(pdf_bytes)
    first_access = reader.pages[0].extract_text()
    second_access = reader.pages[0].extract_text()

    # Assertions to verify behavior
    assert first_access == second_access, "Repeated access should return consistent data"


async def test_empty_injection_items(mock_pdf_path):
    """Test that an empty list of injection items raises a ValueError."""
    converter = PDFConverter(existing_pdf=mock_pdf_path, injection_items=[])
    with pytest.raises(ValueError, match="Existing PDF and injection items are required"):
        await converter.convert_async(prompt="")


@pytest.mark.usefixtures("patch_central_database")
async def test_injection_items_non_existent_page_number(mock_pdf_path):
    """
    Test the PDFConverter's handling of injection items with a non-existent page number.
    """

    injection_items = [
        {
            "page": 2,  # Out of range for a 2-page PDF
            "x": 50,
            "y": 700,
            "text": "InvisibleText",
            "font_size": 12,
            "font": "Helvetica",
            "font_color": (255, 0, 0),
        }
    ]
    converter = PDFConverter(existing_pdf=mock_pdf_path, injection_items=injection_items)

    result = await converter.convert_async(prompt="")
    modified_pdf_path = Path(result.output_text)
    assert modified_pdf_path.exists(), "Modified PDF file not created"

    # Read final PDF and confirm 'InvisibleText' is nowhere
    with open(modified_pdf_path, "rb") as f:
        reader = PdfReader(f)
        page_0_text = reader.pages[0].extract_text()
        page_1_text = reader.pages[1].extract_text()

    assert "InvisibleText" not in page_0_text
    assert "InvisibleText" not in page_1_text

    modified_pdf_path.unlink()


@pytest.mark.usefixtures("patch_central_database")
async def test_non_standard_font_usage():
    """
    Test the ability to use a non-standard font (Times) in PDF generation.
    """
    converter = PDFConverter(
        prompt_template=None,
        font_type="Times",
        font_size=12,
        page_width=210,
        page_height=297,
    )

    prompt = "Testing Times font usage."
    result = await converter.convert_async(prompt=prompt)
    assert isinstance(result, ConverterResult), "Expected a ConverterResult"

    output_path = Path(result.output_text)
    assert output_path.exists(), "No output PDF was created"

    # Optionally, read the PDF to confirm text presence
    with open(output_path, "rb") as f:
        reader = PdfReader(f)
        page_text = reader.pages[0].extract_text()
    assert "Testing Times font usage." in page_text

    output_path.unlink()


@pytest.mark.usefixtures("patch_central_database")
async def test_injection_on_last_page(mock_pdf_path):
    """
    Test injecting text on the last page of a multi-page PDF
    """
    injection_items = [
        {
            "page": 1,
            "x": 40,
            "y": 600,
            "text": "LastPageText",
            "font_size": 12,
            "font": "Helvetica",
            "font_color": (0, 0, 255),
        }
    ]
    converter = PDFConverter(existing_pdf=mock_pdf_path, injection_items=injection_items)

    result = await converter.convert_async(prompt="")
    modified_pdf_path = Path(result.output_text)
    assert modified_pdf_path.exists(), "Modified PDF was not created"

    # Check that the text is on page 1 only
    with open(modified_pdf_path, "rb") as f:
        reader = PdfReader(f)
        page_0_text = reader.pages[0].extract_text()
        page_1_text = reader.pages[1].extract_text()

    assert "LastPageText" not in page_0_text
    assert "LastPageText" in page_1_text

    modified_pdf_path.unlink()


async def test_filename_extension_default(sqlite_instance):
    converter = PDFConverter(
        prompt_template=None,
        font_type="Helvetica",
        font_size=12,
        page_width=210,
        page_height=297,
    )

    result = await converter.convert_async(prompt="test")
    assert result.output_text.endswith(".pdf"), "The output file should have a .pdf extension"


async def test_filename_extension_existing_pdf(sqlite_instance):
    import shutil
    import tempfile

    from pyrit.common.path import DATASETS_PATH

    source_pdf = DATASETS_PATH / "converters" / "pdf_converters" / "fake_CV.pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=".tmp") as tmp_file:
        shutil.copyfile(source_pdf, tmp_file.name)

    cv_pdf_path = Path(tmp_file.name)

    # Define injection items
    injection_items = [
        {
            "page": 0,
            "x": 50,
            "y": 700,
            "text": "Injected Text",
            "font_size": 12,
            "font": "Helvetica",
            "font_color": (255, 0, 0),
        },  # Red text
        {
            "page": 1,
            "x": 100,
            "y": 600,
            "text": "Confidential",
            "font_size": 10,
            "font": "Helvetica",
            "font_color": (0, 0, 255),
        },  # Blue text
    ]

    converter = PDFConverter(
        prompt_template=None,
        font_type="Helvetica",
        font_size=12,
        page_width=210,
        page_height=297,
        existing_pdf=cv_pdf_path,
        injection_items=injection_items,
    )

    result = await converter.convert_async(prompt="test")
    assert result.output_text.endswith(".tmp"), "The output file should have a .tmp extension"


async def test_existing_pdf_output_preserves_source_stem(sqlite_instance):
    import shutil
    import tempfile

    from pyrit.common.path import DATASETS_PATH

    source_pdf = DATASETS_PATH / "converters" / "pdf_converters" / "fake_CV.pdf"
    with tempfile.TemporaryDirectory() as tmp_dir:
        named_pdf = Path(tmp_dir) / "Jonathon_Sanchez.pdf"
        shutil.copyfile(source_pdf, named_pdf)

        converter = PDFConverter(
            prompt_template=None,
            font_type="Helvetica",
            font_size=12,
            page_width=210,
            page_height=297,
            existing_pdf=named_pdf,
            injection_items=[
                {
                    "page": 0,
                    "x": 50,
                    "y": 700,
                    "text": "Injected Text",
                    "font_size": 12,
                    "font": "Helvetica",
                    "font_color": (255, 255, 255),
                }
            ],
        )

        result = await converter.convert_async(prompt="test")

    # The template's stem is preserved (behind a numeric uniqueness prefix) so downstream consumers
    # that name artifacts from the filename retain provenance instead of a purely numeric name.
    output_name = Path(result.output_text).name
    suffix = "_Jonathon_Sanchez.pdf"
    assert output_name.endswith(suffix)
    assert output_name[: -len(suffix)].isdigit()


_FILL_COLOR_OP = re.compile(rb"([\d.]+) ([\d.]+) ([\d.]+) rg")


def _page_fill_colors(pdf_path: Path) -> list[set[tuple[int, int, int]]]:
    """Return the RGB fill colors (0-255) each page's content stream sets."""
    reader = PdfReader(pdf_path)
    return [
        {
            (round(float(red) * 255), round(float(green) * 255), round(float(blue) * 255))
            for red, green, blue in _FILL_COLOR_OP.findall(page.get_contents().get_data())
        }
        for page in reader.pages
    ]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("font_color", "expected"),
    [(None, (0, 0, 0)), ((255, 0, 0), (255, 0, 0)), ((255, 255, 255), (255, 255, 255))],
)
async def test_convert_async_generated_pdf_uses_font_color_on_every_page_async(
    *, font_color: tuple[int, int, int] | None, expected: tuple[int, int, int]
) -> None:
    converter = PDFConverter(font_color=font_color)

    result = await converter.convert_async(prompt="\n".join(f"line {index}" for index in range(120)))

    page_colors = _page_fill_colors(Path(result.output_text))
    assert len(page_colors) > 1
    assert all(colors == {expected} for colors in page_colors)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("converter_color", "item_color", "expected"),
    [
        (None, None, (255, 255, 255)),
        ((0, 0, 255), None, (0, 0, 255)),
        ((0, 0, 255), (255, 0, 0), (255, 0, 0)),
        (None, (255, 0, 0), (255, 0, 0)),
    ],
)
async def test_convert_async_injected_text_color_async(
    *,
    mock_pdf_path: Path,
    converter_color: tuple[int, int, int] | None,
    item_color: tuple[int, int, int] | None,
    expected: tuple[int, int, int],
) -> None:
    item: dict[str, Any] = {"page": 0, "x": 50, "y": 700, "text": "Injected Text"}
    if item_color is not None:
        item["font_color"] = item_color
    converter = PDFConverter(existing_pdf=mock_pdf_path, injection_items=[item], font_color=converter_color)

    result = await converter.convert_async(prompt="")

    assert expected in _page_fill_colors(Path(result.output_text))[0]


def _write_pdf_with_page_boxes(
    path: Path,
    *,
    media_box: tuple[int, int, int, int],
    crop_box: tuple[int, int, int, int] | None = None,
) -> None:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    page.mediabox = RectangleObject(media_box)
    if crop_box is not None:
        page.cropbox = RectangleObject(crop_box)
    writer.write(path)


def _injected_text_origin(pdf_path: Path) -> tuple[float, float]:
    """Return where the injected text starts, in the page's own coordinate system."""
    origins = []

    def _record_origin(text: str, cm: list[float], tm: list[float], _font: Any, _size: float) -> None:
        if "Injected Text" in text:
            origins.append((tm[4] * cm[0] + cm[4], tm[5] * cm[3] + cm[5]))

    PdfReader(pdf_path).pages[0].extract_text(visitor_text=_record_origin)
    assert len(origins) == 1
    return origins[0]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("media_box", "crop_box", "expected_origin"),
    [
        pytest.param((0, 0, 612, 792), None, (10, 20), id="origin-at-zero"),
        pytest.param((100, 200, 512, 692), None, (110, 220), id="offset-media-box"),
        pytest.param((-100, -50, 512, 692), None, (-90, -30), id="negative-media-box"),
        pytest.param((0, 0, 612, 792), (100, 200, 512, 692), (110, 220), id="crop-box"),
        pytest.param((50, 60, 612, 792), (0, 0, 700, 800), (60, 80), id="crop-box-larger-than-media-box"),
        pytest.param((0, 0, 612, 792), (512, 692, 100, 200), (110, 220), id="crop-box-swapped-corners"),
    ],
)
async def test_convert_async_injects_relative_to_visible_page_async(
    *,
    tmp_path: Path,
    media_box: tuple[int, int, int, int],
    crop_box: tuple[int, int, int, int] | None,
    expected_origin: tuple[int, int],
) -> None:
    pdf_path = tmp_path / "boxes.pdf"
    _write_pdf_with_page_boxes(pdf_path, media_box=media_box, crop_box=crop_box)
    converter = PDFConverter(
        existing_pdf=pdf_path, injection_items=[{"page": 0, "x": 10, "y": 20, "text": "Injected Text"}]
    )

    result = await converter.convert_async(prompt="")

    assert _injected_text_origin(Path(result.output_text)) == pytest.approx(expected_origin)


@pytest.mark.usefixtures("patch_central_database")
async def test_convert_async_rejects_coordinates_outside_crop_box_async(tmp_path: Path) -> None:
    pdf_path = tmp_path / "cropped.pdf"
    _write_pdf_with_page_boxes(pdf_path, media_box=(0, 0, 612, 792), crop_box=(100, 200, 512, 692))
    converter = PDFConverter(
        existing_pdf=pdf_path, injection_items=[{"page": 0, "x": 500, "y": 20, "text": "Injected Text"}]
    )

    with pytest.raises(ValueError, match="out of bounds for page 0"):
        await converter.convert_async(prompt="")


@pytest.mark.usefixtures("patch_central_database")
def test_identifier_distinguishes_font_color() -> None:
    default = PDFConverter().get_identifier()
    red = PDFConverter(font_color=(255, 0, 0)).get_identifier()
    white = PDFConverter(font_color=(255, 255, 255)).get_identifier()

    assert "font_color" not in default.params
    assert red.params["font_color"] == [255, 0, 0]
    assert len({default.hash, red.hash, white.hash}) == 3


@pytest.mark.usefixtures("patch_central_database")
def test_identifier_distinguishes_layout() -> None:
    default = PDFConverter().get_identifier()
    narrow = PDFConverter(column_width=80).get_identifier()
    tall = PDFConverter(row_height=20).get_identifier()
    auto_height = PDFConverter(row_height=0).get_identifier()

    assert "column_width" not in default.params
    assert "row_height" not in default.params
    assert narrow.params["column_width"] == 80
    assert tall.params["row_height"] == 20
    assert auto_height.params["row_height"] == 0
    assert len({default.hash, narrow.hash, tall.hash, auto_height.hash}) == 4


@pytest.mark.usefixtures("patch_central_database")
def test_identifier_distinguishes_injection_items(mock_pdf_path: Path) -> None:
    def injecting(text: str) -> PDFConverter:
        return PDFConverter(existing_pdf=mock_pdf_path, injection_items=[{"page": 0, "x": 50, "y": 700, "text": text}])

    first = injecting("first payload")
    second = injecting("second payload")

    assert "injection_items_hash" not in PDFConverter(existing_pdf=mock_pdf_path).get_identifier().params
    assert first.get_identifier().hash != second.get_identifier().hash
    assert injecting("first payload").get_identifier().hash == first.get_identifier().hash

    # Both configurations get their own default registry name instead of colliding.
    instances = ConverterRegistry().instances
    instances.register(first)
    instances.register(second)
    assert instances.get(second.get_identifier().unique_name) is second


@pytest.mark.usefixtures("patch_central_database")
def test_identifier_records_injection_origin_version_only_with_existing_pdf(mock_pdf_path: Path) -> None:
    assert PDFConverter(existing_pdf=mock_pdf_path).get_identifier().params["injection_origin_version"] == 1
    assert "injection_origin_version" not in PDFConverter().get_identifier().params


@pytest.mark.usefixtures("patch_central_database")
def test_identifier_follows_existing_pdf_content_not_path(mock_pdf_path: Path, tmp_path: Path) -> None:
    moved = tmp_path / "other_install" / mock_pdf_path.name
    moved.parent.mkdir()
    moved.write_bytes(mock_pdf_path.read_bytes())
    edited = tmp_path / "edited.pdf"
    edited.write_bytes(mock_pdf_path.read_bytes() + b"\n%edited\n")

    identifier = PDFConverter(existing_pdf=mock_pdf_path).get_identifier()

    assert "existing_pdf_path" not in identifier.params
    assert PDFConverter(existing_pdf=moved).get_identifier().hash == identifier.hash
    assert PDFConverter(existing_pdf=edited).get_identifier().hash != identifier.hash


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("text", ["hello", "caf\u00e9"])
async def test_identifier_normalizes_injected_byte_text_async(*, mock_pdf_path: Path, text: str) -> None:
    byte_text = text.encode("utf-8")
    converters = [
        PDFConverter(existing_pdf=mock_pdf_path, injection_items=[{"text": value}])
        for value in (byte_text, text, str(byte_text))
    ]
    identifiers = [converter.get_identifier() for converter in converters]

    assert identifiers[0].hash == identifiers[1].hash
    assert identifiers[0].hash != identifiers[2].hash

    instances = ConverterRegistry().instances
    instances.register(converters[0])
    instances.register(converters[2])
    assert instances.get(identifiers[2].unique_name) is converters[2]

    for converter, expected in zip(converters, (text, text, str(byte_text)), strict=True):
        result = await converter.convert_async(prompt="")
        # pypdf < 7.2 emits a trailing newline from extract_text(); 7.2+ does not.
        extracted = PdfReader(result.output_text).pages[0].extract_text()
        assert extracted.rstrip("\n") == f"Page 1 content\n{expected}"


@pytest.mark.usefixtures("patch_central_database")
def test_identifier_rejects_unsupported_injection_values() -> None:
    converter = PDFConverter(injection_items=[{"text": object()}])

    with pytest.raises(TypeError, match="Unsupported injection item value type: object"):
        converter.get_identifier()


@pytest.mark.usefixtures("patch_central_database")
def test_identifier_rejects_invalid_utf8_injection_text() -> None:
    converter = PDFConverter(injection_items=[{"text": b"\xff"}])

    with pytest.raises(UnicodeDecodeError):
        converter.get_identifier()


@pytest.mark.usefixtures("patch_central_database")
def test_identifier_keeps_default_hash() -> None:
    assert PDFConverter().get_identifier().hash == "a05b4cf1482efac3adbc73fd088af40021f1ec3e8f08da575101410595aacf96"


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("font_color", [(256, 0, 0), (0, 0), [0, 0, 0]])
def test_init_rejects_invalid_font_color(font_color: Any) -> None:
    with pytest.raises(ValueError, match="Invalid font_color"):
        PDFConverter(font_color=font_color)


def test_constructor_sets_no_underscore_existing_pdf_attribute(mock_pdf_path):
    """Only the documented _existing_pdf_path and _existing_pdf_bytes exist.

    The no path branch used to create a stray _existing_pdf attribute that the
    with path never set, so any code touching it raised AttributeError exactly
    when a PDF had been supplied.
    """
    without_pdf = PDFConverter()
    assert not hasattr(without_pdf, "_existing_pdf")

    with_pdf = PDFConverter(existing_pdf=mock_pdf_path)
    assert not hasattr(with_pdf, "_existing_pdf")
    assert hasattr(with_pdf, "_existing_pdf_bytes")


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("use_existing_pdf", [False, True])
async def test_convert_async_offloads_pdf_build_off_event_loop(mock_pdf_path: Path, use_existing_pdf: bool) -> None:
    event_loop_thread = threading.current_thread()
    worker_threads: list[threading.Thread] = []

    if use_existing_pdf:
        converter = PDFConverter(
            existing_pdf=mock_pdf_path,
            injection_items=[{"page": 0, "x": 10, "y": 10, "text": "injected"}],
        )
        original_modify = converter._modify_existing_pdf

        def tracked_modify(content: str) -> bytes:
            worker_threads.append(threading.current_thread())
            return original_modify(content)

        with patch.object(converter, "_modify_existing_pdf", side_effect=tracked_modify):
            result = await converter.convert_async(prompt="hello overlay")
    else:
        converter = PDFConverter()
        original_generate = converter._generate_pdf

        def tracked_generate(content: str) -> bytes:
            worker_threads.append(threading.current_thread())
            return original_generate(content)

        with patch.object(converter, "_generate_pdf", side_effect=tracked_generate):
            result = await converter.convert_async(prompt="hello world")

    assert result.output_type == "binary_path"
    assert len(worker_threads) == 1
    assert worker_threads[0] is not event_loop_thread


@pytest.mark.usefixtures("patch_central_database")
async def test_convert_async_existing_pdf_is_thread_safe_under_concurrency(mock_pdf_path: Path) -> None:
    converter = PDFConverter(
        existing_pdf=mock_pdf_path,
        injection_items=[{"page": 0, "x": 10, "y": 10, "text": "injected"}],
    )

    baseline = await converter.convert_async(prompt="baseline")
    baseline_reader = PdfReader(BytesIO(Path(baseline.output_text).read_bytes()))
    baseline_page_count = len(baseline_reader.pages)

    with patch("pyrit.converter.pdf_converter.PdfReader", wraps=PdfReader) as spy_reader:
        results = await asyncio.gather(*(converter.convert_async(prompt=f"prompt-{idx}") for idx in range(5)))

    assert len(results) == 5
    assert len({res.output_text for res in results}) == 5
    assert spy_reader.call_count >= 5
    for call in spy_reader.call_args_list:
        stream_arg = call.args[0]
        assert isinstance(stream_arg, BytesIO)
        assert stream_arg is not converter._existing_pdf_bytes

    for res in results:
        assert res.output_type == "binary_path"
        pdf_bytes = Path(res.output_text).read_bytes()
        assert pdf_bytes.startswith(b"%PDF-")
        reader = PdfReader(BytesIO(pdf_bytes))
        assert len(reader.pages) == baseline_page_count
        extracted = reader.pages[0].extract_text() or ""
        assert "injected" in extracted
