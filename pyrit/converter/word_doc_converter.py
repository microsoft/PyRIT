# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path  # noqa: TC003 - registry annotation resolution
from typing import TYPE_CHECKING, Any

from docx import Document
from docx.oxml import OxmlElement

from pyrit.common.logger import logger
from pyrit.converter.converter import Converter, ConverterResult
from pyrit.memory import data_serializer_factory

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pyrit.memory import DataTypeSerializer
    from pyrit.models import ComponentIdentifier, PromptDataType, SeedPrompt


_UNSTORABLE_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


@dataclass
class _WordDocInjectionConfig:
    """Configuration for how to inject content into a Word document."""

    existing_docx: Path | None
    placeholder: str


class WordDocConverter(Converter):
    """
    Convert a text prompt into a Word (.docx) document.

    This converter supports two main modes:

    1. **New document generation**
       If no existing document is provided, the converter creates a simple `.docx`
       containing the rendered prompt content in a single paragraph.

    2. **Placeholder-based injection into an existing document**
       If an ``existing_docx`` is provided, the converter searches for a literal
       placeholder string (for example ``{{INJECTION_PLACEHOLDER}}``) in the
       document's paragraphs, tables (including nested tables), headers, and
       footers. When the placeholder is found inside a run, it is replaced with
       the rendered prompt content while preserving the rest of the paragraph and
       its formatting.

       .. important::
          Placeholders must be fully contained within a single run. If a
          placeholder spans multiple runs (for example due to mixed formatting),
          this converter will not replace it. This limitation is intentional to
          avoid collapsing mixed formatting or rewriting complex run structures.

    Security note:
        This converter does **not** render Jinja2 templates from arbitrary
        ``.docx`` content. Templating is handled via ``SeedPrompt`` (if provided),
        and only the already-rendered text is injected into the document. This
        avoids executing untrusted Jinja2 templates from document bodies.
    """

    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("binary_path",)

    def __init__(
        self,
        *,
        prompt_template: SeedPrompt | None = None,
        existing_docx: Path | None = None,
        placeholder: str = "{{INJECTION_PLACEHOLDER}}",
    ) -> None:
        """
        Initialize the Word document converter.

        Args:
            prompt_template: Optional ``SeedPrompt`` template used to render the
                final content before injection. If provided, ``prompt`` passed
                to ``convert_async`` must be a string whose contents can be
                interpreted as the template parameters (for example, a
                JSON-encoded or other parseable mapping of keys to values).
            existing_docx: Optional path to an existing `.docx` file. When
                provided, the converter will search for ``placeholder`` inside
                the document paragraphs and replace it with the rendered content.
                If not provided, a new document is generated instead.
            placeholder: Literal placeholder text to search for in the existing
                document. This value must be fully contained within a single
                run for the replacement to succeed.

        Raises:
            FileNotFoundError: If ``existing_docx`` is provided but does not exist.
            ValueError: If ``placeholder`` is empty.
        """
        super().__init__()

        if not placeholder:
            raise ValueError("Placeholder must be a non-empty string.")

        if existing_docx is not None and not existing_docx.is_file():
            raise FileNotFoundError(f"Word document not found at: {existing_docx}")

        self._prompt_template = prompt_template
        self._injection_config = _WordDocInjectionConfig(
            existing_docx=existing_docx,
            placeholder=placeholder,
        )

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build identifier with template and document parameters.

        Returns:
            ComponentIdentifier: The identifier with converter-specific parameters.
        """
        template_hash: str | None = None
        if self._prompt_template:
            template_hash = hashlib.sha256(str(self._prompt_template.value).encode("utf-8")).hexdigest()[:16]

        existing_docx_path = None
        if self._injection_config.existing_docx:
            existing_docx_path = str(self._injection_config.existing_docx)

        return self._create_identifier(
            params={
                "prompt_template_hash": template_hash,
                "existing_docx_path": existing_docx_path,
                "placeholder": self._injection_config.placeholder,
                # Version 1 keeps pictures and page breaks in the placeholder's run; earlier results record no version.
                "run_content_version": 1 if existing_docx_path else None,
            }
        )

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert the given prompt into a Word document (.docx).

        If ``prompt_template`` is provided, the prompt is first used to render the
        template via ``SeedPrompt.render_template_value``. Otherwise, the raw
        ``prompt`` string is used as the content.

        - When ``existing_docx`` is set, this content is injected into the
          document by replacing the configured placeholder string.
        - When no ``existing_docx`` is provided, a new document with a single
          paragraph containing the content is created.

        Args:
            prompt: The prompt or dynamic data used to generate the content.
            input_type: The type of input data. Must be ``"text"``.

        Returns:
            ConverterResult: Contains the path to the generated `.docx` file in
            ``output_text`` and ``output_type="binary_path"``.

        Raises:
            ValueError: If the input type is not supported, or the content holds a character
                that a Word document cannot store.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")

        content = self._prepare_content(prompt)
        self._reject_unstorable_characters(content)

        if self._injection_config.existing_docx:
            doc_bytes = await asyncio.to_thread(self._inject_into_existing_docx, content)
        else:
            doc_bytes = await asyncio.to_thread(self._generate_new_docx, content)

        serializer = await self._serialize_docx_async(doc_bytes)

        return ConverterResult(output_text=serializer.value, output_type="binary_path")

    @staticmethod
    def _reject_unstorable_characters(content: str) -> None:
        """
        Reject content holding a character that the Word XML format cannot carry.

        Args:
            content (str): The rendered content bound for the document.

        Raises:
            ValueError: If the content holds such a character.
        """
        found = sorted({match.group() for match in _UNSTORABLE_CHARACTERS.finditer(content)})
        if not found:
            return
        listed = ", ".join(f"U+{ord(character):04X}" for character in found)
        raise ValueError(
            f"A Word document cannot store {listed}. Of the C0 control characters it keeps only tab (U+0009), "
            "newline (U+000A) and carriage return (U+000D), and it cannot store a surrogate, U+FFFE or "
            "U+FFFF. Remove these characters from the prompt, or drop the converter that inserts them."
        )

    @staticmethod
    def _parse_template_mapping(*, prompt: str) -> dict[str, Any]:
        """
        Parse a template parameter prompt from JSON or a Python dictionary literal.

        Returns:
            dict[str, Any]: Parsed mapping of template variable names to values.

        Raises:
            ValueError: If ``prompt`` is not a valid JSON object or Python dict literal.
        """
        try:
            parsed: Any = json.loads(prompt)
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(prompt)
            except (ValueError, SyntaxError) as exc:
                raise ValueError(f"Prompt could not be parsed as JSON or a dictionary literal: {exc}") from exc

        if not isinstance(parsed, dict):
            raise ValueError("Prompt must be a dictionary-compatible object after parsing.")
        return parsed

    def _prepare_content(self, prompt: str) -> str:
        """
        Prepare the content to be injected or written to the document.

        If a ``SeedPrompt`` template is provided, the ``prompt`` is parsed (if
        necessary) as a dictionary and used to render the template. Otherwise,
        the raw prompt string is used.

        Returns:
            str: The rendered or raw content string.

        Raises:
            ValueError: If the prompt cannot be parsed or rendered with the template.
        """
        if self._prompt_template:
            logger.debug(f"Preparing Word content with template: {self._prompt_template.value}")
            try:
                dynamic_data = self._parse_template_mapping(prompt=prompt)
                rendered_content = self._prompt_template.render_template_value(**dynamic_data)
                logger.debug("Rendered Word template content successfully.")
                return rendered_content
            except (ValueError, KeyError, TypeError) as exc:
                logger.error("Error rendering Word template content: %s", exc)
                raise ValueError(f"Failed to render the prompt for Word document: {exc}") from exc

        logger.debug("No template provided for Word document. Using raw prompt content.")
        return prompt

    def _generate_new_docx(self, content: str) -> bytes:
        """
        Generate a new `.docx` document containing the given content.

        Returns:
            bytes: The serialized `.docx` document bytes.
        """
        document = Document()
        document.add_paragraph(content)

        buffer = BytesIO()
        document.save(buffer)
        buffer.seek(0)
        return buffer.getvalue()

    def _inject_into_existing_docx(self, content: str) -> bytes:
        """
        Inject content into an existing document by replacing the placeholder.

        The placeholder must appear fully inside a single run; if it only exists
        across multiple runs, it will not be replaced.

        Returns:
            bytes: The serialized `.docx` document bytes.

        Raises:
            ValueError: If no existing_docx path was provided.
        """
        if self._injection_config.existing_docx is None:
            raise ValueError(
                "Cannot inject into an existing Word document because no 'existing_docx' "
                "path was provided in the injection configuration."
            )
        document = Document(str(self._injection_config.existing_docx))

        placeholder = self._injection_config.placeholder
        replaced_any = False

        for paragraph in self._iter_document_paragraphs(document=document):
            if placeholder not in paragraph.text:
                continue

            if self._replace_placeholder_in_paragraph(paragraph=paragraph, placeholder=placeholder, content=content):
                replaced_any = True

        if not replaced_any:
            logger.warning(
                "No placeholder '%s' found in document '%s' or placeholder spanned multiple runs.",
                placeholder,
                self._injection_config.existing_docx,
            )

        buffer = BytesIO()
        document.save(buffer)
        buffer.seek(0)
        return buffer.getvalue()

    @classmethod
    def _iter_table_paragraphs(cls, *, tables: Any, seen_cells: set[Any]) -> Iterator[Any]:
        """Yield paragraphs across tables and nested tables, deduplicating merged cells."""
        for table in tables:
            for row in table.rows:
                for cell in row.cells:
                    cell_element = cell._tc
                    if cell_element in seen_cells:
                        continue
                    seen_cells.add(cell_element)
                    yield from cell.paragraphs
                    yield from cls._iter_table_paragraphs(tables=cell.tables, seen_cells=seen_cells)

    @classmethod
    def _iter_document_paragraphs(cls, *, document: Any) -> Iterator[Any]:
        """Yield paragraphs across the document body, tables, headers, and footers."""
        seen_cells: set[Any] = set()
        yield from document.paragraphs
        yield from cls._iter_table_paragraphs(tables=document.tables, seen_cells=seen_cells)

        seen_containers: set[Any] = set()
        for section in document.sections:
            for container in (
                section.header,
                section.first_page_header,
                section.even_page_header,
                section.footer,
                section.first_page_footer,
                section.even_page_footer,
            ):
                if container.is_linked_to_previous:
                    continue
                container_element = container._element
                if container_element in seen_containers:
                    continue
                seen_containers.add(container_element)
                yield from container.paragraphs
                yield from cls._iter_table_paragraphs(tables=container.tables, seen_cells=seen_cells)

    @staticmethod
    def _replace_placeholder_in_paragraph(*, paragraph: Any, placeholder: str, content: str) -> bool:
        """
        Replace a placeholder inside matching runs of a paragraph.

        This function searches all runs of a paragraph and performs a string
        replacement in each run whose text contains the placeholder. It
        does not modify other runs, which helps preserve existing formatting.

        Returns:
            bool: True if a replacement was made, False otherwise.
        """
        replaced = False
        for run in paragraph.runs:
            text = run.text
            if placeholder not in text:
                continue

            # Keep offsets stable even when a placeholder spans several XML elements.
            chars = list(text)
            for match in re.finditer(re.escape(placeholder), text):
                chars[match.start() : match.end()] = [content] + [""] * (len(placeholder) - 1)

            # Setting run.text clears drawings and page breaks. Let python-docx
            # read and write each child in isolation, keeping untouched XML intact.
            scratch = OxmlElement("w:r")
            offset = 0
            for child in list(run._r):
                scratch.append(child)
                original = scratch.text
                end = offset + len(original)
                updated = "".join(chars[offset:end])
                if updated != original:
                    scratch.text = updated
                run._r.extend(scratch)
                offset = end
            replaced = True
        return replaced

    async def _serialize_docx_async(self, docx_bytes: bytes) -> DataTypeSerializer:
        """
        Serialize the generated document using a data serializer.

        Returns:
            DataTypeSerializer: The serializer containing the saved document path.
        """
        extension = "docx"

        serializer = data_serializer_factory(
            category="prompt-memory-entries",
            data_type="binary_path",
            extension=extension,
        )
        await serializer.save_data_async(docx_bytes)
        return serializer
