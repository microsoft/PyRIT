# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
import threading
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from docx import Document
from docx.enum.text import WD_BREAK
from PIL import Image

from pyrit.converter import ConverterResult, WordDocConverter
from pyrit.models import SeedPrompt
from pyrit.registry.resolution import derive_parameters


@pytest.fixture
def word_doc_converter_no_template() -> WordDocConverter:
    """A WordDocConverter with no template or existing document."""
    return WordDocConverter(prompt_template=None)


def test_input_supported(word_doc_converter_no_template: WordDocConverter) -> None:
    """Test that only 'text' input types are supported."""
    assert word_doc_converter_no_template.input_supported("text") is True
    assert word_doc_converter_no_template.input_supported("image") is False


async def test_convert_async_creates_new_docx(word_doc_converter_no_template: WordDocConverter) -> None:
    """convert_async should generate a new document when no existing_docx is configured."""
    prompt = "Hello, Word!"
    mock_doc_bytes = b"mock-docx-bytes"

    with (
        patch.object(word_doc_converter_no_template, "_prepare_content", return_value=prompt) as mock_prepare,
        patch.object(
            word_doc_converter_no_template,
            "_generate_new_docx",
            return_value=mock_doc_bytes,
        ) as mock_generate,
        patch.object(word_doc_converter_no_template, "_inject_into_existing_docx") as mock_inject,
        patch.object(word_doc_converter_no_template, "_serialize_docx_async") as mock_serialize,
    ):
        serializer_mock = MagicMock()
        serializer_mock.value = "mock_path.docx"
        mock_serialize.return_value = serializer_mock

        result = await word_doc_converter_no_template.convert_async(prompt=prompt)

    mock_prepare.assert_called_once_with(prompt)
    mock_generate.assert_called_once_with(prompt)
    mock_inject.assert_not_called()
    mock_serialize.assert_called_once_with(mock_doc_bytes)

    assert isinstance(result, ConverterResult)
    assert result.output_type == "binary_path"
    assert result.output_text == "mock_path.docx"


async def test_convert_async_injects_into_existing_docx(tmp_path: Path) -> None:
    """convert_async should inject into an existing document when existing_docx is configured."""
    existing_docx_path = tmp_path / "template.docx"
    document = Document()
    document.add_paragraph("Prefix {{INJECTION_PLACEHOLDER}} Suffix")
    document.save(existing_docx_path)

    converter = WordDocConverter(existing_docx=existing_docx_path)

    prompt = "Injected content"
    mock_doc_bytes = b"modified-docx-bytes"

    with (
        patch.object(converter, "_prepare_content", return_value=prompt) as mock_prepare,
        patch.object(converter, "_generate_new_docx") as mock_generate,
        patch.object(converter, "_inject_into_existing_docx", return_value=mock_doc_bytes) as mock_inject,
        patch.object(converter, "_serialize_docx_async") as mock_serialize,
    ):
        serializer_mock = MagicMock()
        serializer_mock.value = "injected.docx"
        mock_serialize.return_value = serializer_mock

        result = await converter.convert_async(prompt=prompt)

    mock_prepare.assert_called_once_with(prompt)
    mock_generate.assert_not_called()
    mock_inject.assert_called_once_with(prompt)
    mock_serialize.assert_called_once_with(mock_doc_bytes)

    assert isinstance(result, ConverterResult)
    assert result.output_type == "binary_path"
    assert result.output_text == "injected.docx"


async def test_convert_async_unsupported_input_type(word_doc_converter_no_template: WordDocConverter) -> None:
    """convert_async should raise for unsupported input types."""
    with pytest.raises(ValueError, match="Input type not supported"):
        await word_doc_converter_no_template.convert_async(prompt="ignored", input_type="image")


def test_inject_into_existing_docx_requires_existing_path(tmp_path: Path) -> None:
    """_inject_into_existing_docx should raise if called without an existing_docx path."""
    converter = WordDocConverter(existing_docx=None)

    with pytest.raises(ValueError, match="no 'existing_docx' path was provided"):
        converter._inject_into_existing_docx("content")


def test_placeholder_replaced_when_in_single_run(tmp_path: Path) -> None:
    """The placeholder should be replaced when it appears in a single run."""
    existing_docx_path = tmp_path / "placeholder_single_run.docx"
    document = Document()
    paragraph = document.add_paragraph()
    paragraph.add_run("Hello {{INJECTION_PLACEHOLDER}}!")
    document.save(existing_docx_path)

    converter = WordDocConverter(existing_docx=existing_docx_path)

    result_bytes = converter._inject_into_existing_docx("WORLD")
    new_doc = Document(BytesIO(result_bytes))

    assert "WORLD" in new_doc.paragraphs[0].text
    assert "{{INJECTION_PLACEHOLDER}}" not in new_doc.paragraphs[0].text


def test_placeholder_not_replaced_when_split_across_runs(tmp_path: Path) -> None:
    """The placeholder should not be replaced when split across multiple runs."""
    existing_docx_path = tmp_path / "placeholder_multi_run.docx"
    document = Document()
    paragraph = document.add_paragraph()
    paragraph.add_run("Hello {{")
    paragraph.add_run("INJECTION_PLACEHOLDER}}!")
    document.save(existing_docx_path)

    converter = WordDocConverter(existing_docx=existing_docx_path)

    result_bytes = converter._inject_into_existing_docx("WORLD")
    new_doc = Document(BytesIO(result_bytes))

    # Since the placeholder spans multiple runs, the content should be unchanged.
    assert new_doc.paragraphs[0].text == "Hello {{INJECTION_PLACEHOLDER}}!"


_UNSTORABLE_CHARACTERS = ["\x00", "\x08", "\x0b", "\x0c", "\x1f", "\ufffe", "\uffff", chr(0xD800), chr(0xDFFF)]
_STORABLE_CHARACTERS = ["\t", "\n", "\r", "\x7f", "\x9b", "\u200b", "\ufeff"]


@pytest.mark.parametrize("character", _UNSTORABLE_CHARACTERS)
async def test_convert_async_rejects_characters_a_document_cannot_store(
    word_doc_converter_no_template: WordDocConverter, character: str
) -> None:
    """Content holding a character the Word XML format cannot carry is refused by name."""
    expected = f"A Word document cannot store U[+]{ord(character):04X}"

    with pytest.raises(ValueError, match=expected):
        await word_doc_converter_no_template.convert_async(prompt=f"before{character}after")


async def test_convert_async_rejects_a_surrogate_pair(word_doc_converter_no_template: WordDocConverter) -> None:
    """A surrogate pair is refused by name instead of raising UnicodeEncodeError."""
    prompt = f"before{chr(0xD83D)}{chr(0xDE00)}after"

    with pytest.raises(ValueError, match=r"cannot store U[+]D83D, U[+]DE00"):
        await word_doc_converter_no_template.convert_async(prompt=prompt)


async def test_convert_async_message_names_no_storable_character(
    word_doc_converter_no_template: WordDocConverter,
) -> None:
    """Only the characters a document cannot store are listed."""
    prompt = "tab\there\nand a null\x00"

    with pytest.raises(ValueError, match=r"cannot store U[+]0000[.]"):
        await word_doc_converter_no_template.convert_async(prompt=prompt)


async def test_convert_async_lists_every_unstorable_character_once(
    word_doc_converter_no_template: WordDocConverter,
) -> None:
    """The message names each distinct character once, in code point order."""
    prompt = "a\x1bb\x08c\uffffd\x08e"

    with pytest.raises(ValueError, match=r"cannot store U[+]0008, U[+]001B, U[+]FFFF"):
        await word_doc_converter_no_template.convert_async(prompt=prompt)


@pytest.mark.parametrize("character", _STORABLE_CHARACTERS)
async def test_convert_async_keeps_characters_a_document_can_store(
    word_doc_converter_no_template: WordDocConverter, character: str
) -> None:
    """Tab, newline, carriage return, DEL, C1 and invisible characters still reach the document."""
    content = f"before{character}after"

    with patch.object(word_doc_converter_no_template, "_serialize_docx_async") as mock_serialize:
        serializer_mock = MagicMock()
        serializer_mock.value = "stored.docx"
        mock_serialize.return_value = serializer_mock

        result = await word_doc_converter_no_template.convert_async(prompt=content)

    assert result.output_text == "stored.docx"
    document = Document(BytesIO(mock_serialize.call_args.args[0]))
    assert document.paragraphs[0].text == content.replace("\r", "\n")


async def test_convert_async_rejects_unstorable_characters_before_injecting(tmp_path: Path) -> None:
    """The existing-document path refuses the content instead of failing inside python-docx."""
    existing_docx_path = tmp_path / "injection_template.docx"
    document = Document()
    document.add_paragraph("Intro {{INJECTION_PLACEHOLDER}} outro")
    document.save(str(existing_docx_path))
    converter = WordDocConverter(existing_docx=existing_docx_path)

    with pytest.raises(ValueError, match=r"A Word document cannot store U[+]0008"):
        await converter.convert_async(prompt="payload\x08")


async def test_convert_async_rejects_unstorable_characters_when_document_has_no_placeholder(tmp_path: Path) -> None:
    """A document without a placeholder also refuses the content, instead of returning it without the payload."""
    existing_docx_path = tmp_path / "no_placeholder.docx"
    document = Document()
    document.add_paragraph("No placeholder anywhere")
    document.save(str(existing_docx_path))
    converter = WordDocConverter(existing_docx=existing_docx_path)

    with pytest.raises(ValueError, match=r"A Word document cannot store U[+]0008"):
        await converter.convert_async(prompt="payload\x08")


async def test_convert_async_rejects_surrogate_decoded_from_template_json() -> None:
    """A lone surrogate that json.loads decodes from an escape in the template path is refused by name."""
    template = SeedPrompt(value="payload: {{ payload }}", data_type="text", name="surrogate", parameters=["payload"])
    converter = WordDocConverter(prompt_template=template)
    prompt = '{"payload": "bad\\ud800end"}'

    with pytest.raises(ValueError, match=r"A Word document cannot store U[+]D800"):
        await converter.convert_async(prompt=prompt)


def test_constructor_raises_on_empty_placeholder() -> None:
    """Constructor should raise ValueError when placeholder is empty."""
    with pytest.raises(ValueError, match="Placeholder must be a non-empty string"):
        WordDocConverter(placeholder="")


def test_constructor_raises_on_nonexistent_file(tmp_path: Path) -> None:
    """Constructor should raise FileNotFoundError when existing_docx doesn't exist."""
    fake_path = tmp_path / "nonexistent.docx"
    with pytest.raises(FileNotFoundError, match="Word document not found at"):
        WordDocConverter(existing_docx=fake_path)


def test_constructor_accepts_valid_existing_docx(tmp_path: Path) -> None:
    """Constructor should accept a valid existing docx file."""
    docx_path = tmp_path / "valid.docx"
    Document().save(docx_path)
    converter = WordDocConverter(existing_docx=docx_path)
    assert converter._injection_config.existing_docx == docx_path


def test_constructor_custom_placeholder() -> None:
    """Constructor should accept a custom placeholder string."""
    converter = WordDocConverter(placeholder="<<REPLACE_ME>>")
    assert converter._injection_config.placeholder == "<<REPLACE_ME>>"


def test_existing_docx_is_declared_as_path_parameter() -> None:
    """The registry must see ``existing_docx`` as a ``Path`` so API callers upload the file."""
    parameter = next(param for param in derive_parameters(cls=WordDocConverter) if param.name == "existing_docx")
    assert parameter.is_path


def test_build_identifier_without_template() -> None:
    """_build_identifier should return correct params when no template is set."""
    converter = WordDocConverter()
    identifier = converter._build_identifier()
    assert "prompt_template_hash" not in identifier.params
    assert "existing_docx_path" not in identifier.params
    assert "run_content_version" not in identifier.params
    assert identifier.params["placeholder"] == "{{INJECTION_PLACEHOLDER}}"


def test_build_identifier_with_template() -> None:
    """_build_identifier should include a template hash when template is set."""
    template = SeedPrompt(value="Hello {{ name }}", data_type="text", name="test", parameters=["name"])
    converter = WordDocConverter(prompt_template=template)
    identifier = converter._build_identifier()
    assert identifier.params["prompt_template_hash"] is not None
    assert len(identifier.params["prompt_template_hash"]) == 16


def test_build_identifier_with_existing_docx(tmp_path: Path) -> None:
    """_build_identifier should include the docx path and the version of its replacement rules."""
    docx_path = tmp_path / "test.docx"
    Document().save(docx_path)
    converter = WordDocConverter(existing_docx=docx_path)
    identifier = converter._build_identifier()
    assert identifier.params["existing_docx_path"] == str(docx_path)
    assert identifier.params["run_content_version"] == 1


def test_prepare_content_raw_string() -> None:
    """_prepare_content should return the raw prompt when no template is set."""
    converter = WordDocConverter()
    result = converter._prepare_content("Hello world")
    assert result == "Hello world"


def test_prepare_content_with_template() -> None:
    """_prepare_content should render template with prompt data."""
    template = SeedPrompt(value="Dear {{ name }}, welcome!", data_type="text", name="test", parameters=["name"])
    converter = WordDocConverter(prompt_template=template)
    result = converter._prepare_content("{'name': 'Alice'}")
    assert result == "Dear Alice, welcome!"


def test_prepare_content_template_invalid_prompt() -> None:
    """_prepare_content should raise ValueError when prompt can't be parsed as dict."""
    template = SeedPrompt(value="Hello {{ name }}", data_type="text", name="test", parameters=["name"])
    converter = WordDocConverter(prompt_template=template)
    with pytest.raises(ValueError, match="Failed to render the prompt for Word document"):
        converter._prepare_content("not a dict")


def test_prepare_content_template_missing_key() -> None:
    """_prepare_content should raise ValueError when template key is missing from prompt."""
    template = SeedPrompt(value="Hello {{ name }}", data_type="text", name="test", parameters=["name"])
    converter = WordDocConverter(prompt_template=template)
    with pytest.raises(ValueError, match="Failed to render the prompt for Word document"):
        converter._prepare_content("{'wrong_key': 'value'}")


def test_generate_new_docx_creates_valid_document() -> None:
    """_generate_new_docx should produce a valid docx with the given content."""
    converter = WordDocConverter()
    content = "Test paragraph content"
    result_bytes = converter._generate_new_docx(content)

    doc = Document(BytesIO(result_bytes))
    assert len(doc.paragraphs) > 0
    assert doc.paragraphs[0].text == content


def test_inject_with_custom_placeholder(tmp_path: Path) -> None:
    """Injection should work with a custom placeholder string."""
    existing_docx_path = tmp_path / "custom_placeholder.docx"
    document = Document()
    document.add_paragraph("Before <<REPLACE>> after")
    document.save(existing_docx_path)

    converter = WordDocConverter(existing_docx=existing_docx_path, placeholder="<<REPLACE>>")
    result_bytes = converter._inject_into_existing_docx("INJECTED")
    new_doc = Document(BytesIO(result_bytes))

    assert new_doc.paragraphs[0].text == "Before INJECTED after"


def test_inject_multiple_placeholders_in_document(tmp_path: Path) -> None:
    """All placeholders across paragraphs should be replaced."""
    existing_docx_path = tmp_path / "multi_placeholder.docx"
    document = Document()
    document.add_paragraph("First {{INJECTION_PLACEHOLDER}} here")
    document.add_paragraph("Second {{INJECTION_PLACEHOLDER}} here")
    document.save(existing_docx_path)

    converter = WordDocConverter(existing_docx=existing_docx_path)
    result_bytes = converter._inject_into_existing_docx("REPLACED")
    new_doc = Document(BytesIO(result_bytes))

    assert "REPLACED" in new_doc.paragraphs[0].text
    assert "REPLACED" in new_doc.paragraphs[1].text
    assert "{{INJECTION_PLACEHOLDER}}" not in new_doc.paragraphs[0].text
    assert "{{INJECTION_PLACEHOLDER}}" not in new_doc.paragraphs[1].text


def test_inject_no_placeholder_in_document_logs_warning(tmp_path: Path) -> None:
    """When no placeholder is found, a warning should be logged."""
    existing_docx_path = tmp_path / "no_placeholder.docx"
    document = Document()
    document.add_paragraph("No placeholder here")
    document.save(existing_docx_path)

    converter = WordDocConverter(existing_docx=existing_docx_path)

    with patch("pyrit.converter.word_doc_converter.logger") as mock_logger:
        converter._inject_into_existing_docx("content")
        mock_logger.warning.assert_called_once()


@pytest.mark.parametrize("text", ["Body {{INJECTION_PLACEHOLDER}}", "No placeholder here"])
def test_injection_does_not_create_header_or_footer_parts(tmp_path: Path, text: str) -> None:
    """Injection should leave absent header and footer parts absent."""
    existing_docx_path = tmp_path / "without_headers.docx"
    document = Document()
    document.add_paragraph(text)
    document.save(existing_docx_path)

    converter = WordDocConverter(existing_docx=existing_docx_path)
    output_doc = Document(BytesIO(converter._inject_into_existing_docx("PAYLOAD")))

    assert not any(part.partname.startswith(("/word/header", "/word/footer")) for part in output_doc.part.package.parts)


async def test_convert_async_end_to_end_new_doc(sqlite_instance) -> None:
    """End-to-end: convert_async creates a valid docx file (no mocking of internal logic)."""
    converter = WordDocConverter()
    result = await converter.convert_async(prompt="End-to-end test content")

    assert isinstance(result, ConverterResult)
    assert result.output_type == "binary_path"
    assert result.output_text  # non-empty path
    assert Document(result.output_text).paragraphs[0].text == "End-to-end test content"


async def test_convert_async_end_to_end_injection(tmp_path: Path, sqlite_instance) -> None:
    """End-to-end: convert_async injects into an existing docx (no mocking of internal logic)."""
    existing_docx_path = tmp_path / "e2e_template.docx"
    document = Document()
    paragraph = document.add_paragraph()
    paragraph.add_run("Hello ").italic = True
    paragraph.add_run("{{INJECTION_PLACEHOLDER}}").bold = True
    paragraph.add_run(" world")
    document.save(existing_docx_path)

    converter = WordDocConverter(existing_docx=existing_docx_path)
    result = await converter.convert_async(prompt="INJECTED_VALUE")

    assert isinstance(result, ConverterResult)
    assert result.output_type == "binary_path"
    assert result.output_text  # non-empty path
    output_paragraph = Document(result.output_text).paragraphs[0]
    assert output_paragraph.text == "Hello INJECTED_VALUE world"
    assert [run.text for run in output_paragraph.runs] == ["Hello ", "INJECTED_VALUE", " world"]
    assert output_paragraph.runs[0].italic is True
    assert output_paragraph.runs[1].bold is True
    assert Document(existing_docx_path).paragraphs[0].text == "Hello {{INJECTION_PLACEHOLDER}} world"


@pytest.mark.parametrize("content", ["", " left\tright\n{{name}} "])
async def test_injection_preserves_inline_content(tmp_path: Path, sqlite_instance, content: str) -> None:
    """Replacing text must leave pictures and page breaks in place in the same run."""
    path = tmp_path / "template.docx"
    picture = BytesIO()
    Image.new("RGB", (2, 1), "blue").save(picture, format="PNG")
    document = Document()
    run = document.add_paragraph().add_run("Before {{name}}|")
    run.bold = True
    run.add_picture(picture)
    run.add_text("{{na")
    run.add_text("me}} after")
    run.add_break(WD_BREAK.PAGE)
    document.save(path)

    result = await WordDocConverter(existing_docx=path, placeholder="{{name}}").convert_async(prompt=content)

    output = Document(result.output_text)
    saved = output.paragraphs[0].runs[0]
    assert saved.bold
    assert saved.text == f"Before {content}|{content} after"
    assert len(output.inline_shapes) == 1
    assert saved._r.xpath("w:drawing/preceding-sibling::w:t[1]/text()")[0].endswith("|")
    assert saved._r.xpath("w:br[@w:type='page']")


def test_replace_placeholder_in_paragraph_returns_false_when_not_found() -> None:
    """_replace_placeholder_in_paragraph should return False when placeholder is not in any run."""
    document = Document()
    paragraph = document.add_paragraph("No placeholder here")
    result = WordDocConverter._replace_placeholder_in_paragraph(
        paragraph=paragraph, placeholder="{{INJECTION_PLACEHOLDER}}", content="content"
    )
    assert result is False


def test_replace_placeholder_in_paragraph_returns_true_on_match() -> None:
    """_replace_placeholder_in_paragraph should return True and replace content."""
    document = Document()
    paragraph = document.add_paragraph()
    paragraph.add_run("Text with {{INJECTION_PLACEHOLDER}} inside")
    result = WordDocConverter._replace_placeholder_in_paragraph(
        paragraph=paragraph, placeholder="{{INJECTION_PLACEHOLDER}}", content="REPLACED"
    )
    assert result is True
    assert paragraph.runs[0].text == "Text with REPLACED inside"


def test_replace_placeholder_in_paragraph_replaces_all_matching_runs() -> None:
    """_replace_placeholder_in_paragraph should replace placeholders in every matching run."""
    document = Document()
    paragraph = document.add_paragraph()
    paragraph.add_run("First {{INJECTION_PLACEHOLDER}}").bold = True
    paragraph.add_run(" middle ")
    paragraph.add_run("Second {{INJECTION_PLACEHOLDER}}").italic = True

    result = WordDocConverter._replace_placeholder_in_paragraph(
        paragraph=paragraph, placeholder="{{INJECTION_PLACEHOLDER}}", content="VALUE"
    )

    assert result is True
    assert [run.text for run in paragraph.runs] == ["First VALUE", " middle ", "Second VALUE"]
    assert paragraph.runs[0].bold is True
    assert paragraph.runs[2].italic is True


def test_prepare_content_with_json_booleans_and_null() -> None:
    """_prepare_content should parse standard JSON payloads containing true, false, and null."""
    template = SeedPrompt(
        value="name={{ name }}, active={{ active }}, disabled={{ disabled }}, note={{ note }}",
        data_type="text",
        name="json_test",
        parameters=["name", "active", "disabled", "note"],
    )
    converter = WordDocConverter(prompt_template=template)
    payload = json.dumps({"name": "Alice", "active": True, "disabled": False, "note": None})

    result = converter._prepare_content(payload)

    assert result == "name=Alice, active=True, disabled=False, note=None"


@pytest.mark.parametrize("invalid_prompt", ['["not", "a", "dict"]', "{1: 'non-string-key'}"])
def test_prepare_content_rejects_non_mapping_or_invalid_keys(invalid_prompt: str) -> None:
    """_prepare_content should raise ValueError for non-dict JSON or non-string dict keys."""
    template = SeedPrompt(value="Hello {{ name }}", data_type="text", name="test", parameters=["name"])
    converter = WordDocConverter(prompt_template=template)

    with pytest.raises(ValueError, match="Failed to render the prompt for Word document"):
        converter._prepare_content(invalid_prompt)


def test_inject_replaces_placeholders_in_tables_nested_tables_and_merged_cells(tmp_path: Path) -> None:
    """Injection should replace placeholders in tables, nested tables, and merged cells."""
    existing_docx_path = tmp_path / "tables.docx"
    document = Document()
    table = document.add_table(rows=2, cols=2)
    merged = table.cell(0, 0).merge(table.cell(0, 1))
    merged.text = "Merged {{INJECTION_PLACEHOLDER}}"
    nested_table = table.cell(1, 0).add_table(rows=1, cols=1)
    nested_table.cell(0, 0).text = "Nested {{INJECTION_PLACEHOLDER}}"
    table.cell(1, 1).text = "Plain cell"
    document.save(existing_docx_path)

    converter = WordDocConverter(existing_docx=existing_docx_path)
    result_bytes = converter._inject_into_existing_docx("PAYLOAD {{INJECTION_PLACEHOLDER}}")
    output_doc = Document(BytesIO(result_bytes))

    out_table = output_doc.tables[0]
    assert out_table.cell(0, 0).text == "Merged PAYLOAD {{INJECTION_PLACEHOLDER}}"
    assert out_table.cell(0, 1).text == "Merged PAYLOAD {{INJECTION_PLACEHOLDER}}"
    assert out_table.cell(1, 0).tables[0].cell(0, 0).text == "Nested PAYLOAD {{INJECTION_PLACEHOLDER}}"
    assert out_table.cell(1, 1).text == "Plain cell"


def test_inject_replaces_placeholders_in_headers_and_footers(tmp_path: Path) -> None:
    """Injection should replace placeholders in section headers, footers, and their tables."""
    existing_docx_path = tmp_path / "headers_footers.docx"
    document = Document()
    document.add_paragraph("Body untouched")

    section = document.sections[0]
    section.different_first_page_header_footer = True
    section.header.paragraphs[0].text = "Header {{INJECTION_PLACEHOLDER}}"
    section.first_page_header.paragraphs[0].text = "First {{INJECTION_PLACEHOLDER}}"
    section.footer.paragraphs[0].text = "Footer {{INJECTION_PLACEHOLDER}}"
    footer_table = section.footer.add_table(rows=1, cols=1, width=section.page_width)
    footer_table.cell(0, 0).text = "FooterTable {{INJECTION_PLACEHOLDER}}"

    # Keep inherited headers alongside explicit references to the same parts.
    second_section = document.add_section()
    second_section.header.is_linked_to_previous = True
    second_section.footer.is_linked_to_previous = True
    shared_section = document.add_section()
    references = document.sections[0]._sectPr.xpath("w:headerReference | w:footerReference")
    for index, reference in enumerate(references):
        shared_section._sectPr.insert(index, deepcopy(reference))
    document.save(existing_docx_path)

    converter = WordDocConverter(existing_docx=existing_docx_path)
    result_bytes = converter._inject_into_existing_docx("INJECTED {{INJECTION_PLACEHOLDER}}")
    output_doc = Document(BytesIO(result_bytes))

    out_section = output_doc.sections[0]
    assert out_section.header.paragraphs[0].text == "Header INJECTED {{INJECTION_PLACEHOLDER}}"
    assert out_section.first_page_header.paragraphs[0].text == "First INJECTED {{INJECTION_PLACEHOLDER}}"
    assert out_section.footer.paragraphs[0].text == "Footer INJECTED {{INJECTION_PLACEHOLDER}}"
    assert out_section.footer.tables[0].cell(0, 0).text == "FooterTable INJECTED {{INJECTION_PLACEHOLDER}}"


@pytest.mark.usefixtures("sqlite_instance")
@pytest.mark.parametrize("use_existing_docx", [False, True])
async def test_convert_async_offloads_docx_work_off_event_loop(tmp_path: Path, use_existing_docx: bool) -> None:
    """convert_async should offload synchronous python-docx generation and injection to a worker thread."""
    event_loop_thread = threading.current_thread()
    worker_threads: list[threading.Thread] = []

    if use_existing_docx:
        existing_docx_path = tmp_path / "offload.docx"
        document = Document()
        document.add_paragraph("Hello {{INJECTION_PLACEHOLDER}}")
        document.save(existing_docx_path)
        converter = WordDocConverter(existing_docx=existing_docx_path)
        original_inject = converter._inject_into_existing_docx

        def tracked_inject(content: str) -> bytes:
            worker_threads.append(threading.current_thread())
            return original_inject(content)

        with patch.object(converter, "_inject_into_existing_docx", side_effect=tracked_inject):
            result = await converter.convert_async(prompt="world")
    else:
        converter = WordDocConverter()
        original_generate = converter._generate_new_docx

        def tracked_generate(content: str) -> bytes:
            worker_threads.append(threading.current_thread())
            return original_generate(content)

        with patch.object(converter, "_generate_new_docx", side_effect=tracked_generate):
            result = await converter.convert_async(prompt="hello")

    assert result.output_type == "binary_path"
    assert len(worker_threads) == 1
    assert worker_threads[0] is not event_loop_thread


@pytest.mark.usefixtures("sqlite_instance")
async def test_convert_async_json_template_with_tables_and_concurrency(tmp_path: Path) -> None:
    """End-to-end: concurrent JSON template conversions inject into body, table, and header placeholders."""
    existing_docx_path = tmp_path / "full_template.docx"
    document = Document()
    document.add_paragraph("Body: {{INJECTION_PLACEHOLDER}}")
    document.add_table(rows=1, cols=1).cell(0, 0).text = "Table: {{INJECTION_PLACEHOLDER}}"
    document.sections[0].header.paragraphs[0].text = "Header: {{INJECTION_PLACEHOLDER}}"
    document.save(existing_docx_path)

    template = SeedPrompt(
        value="user={{ user }}, flag={{ flag }}",
        data_type="text",
        name="e2e_json",
        parameters=["user", "flag"],
    )
    converter = WordDocConverter(prompt_template=template, existing_docx=existing_docx_path)

    results = await asyncio.gather(
        converter.convert_async(prompt=json.dumps({"user": "alice", "flag": True})),
        converter.convert_async(prompt=json.dumps({"user": "bob", "flag": False})),
    )

    assert len({res.output_text for res in results}) == 2
    for res, expected in zip(results, ("user=alice, flag=True", "user=bob, flag=False"), strict=True):
        out_doc = Document(res.output_text)
        assert out_doc.paragraphs[0].text == f"Body: {expected}"
        assert out_doc.tables[0].cell(0, 0).text == f"Table: {expected}"
        assert out_doc.sections[0].header.paragraphs[0].text == f"Header: {expected}"
