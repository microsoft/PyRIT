# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import ast
import asyncio
import hashlib
import json
import time
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any

from pypdf import PageObject, PdfReader, PdfWriter
from reportlab.lib.units import mm
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from pyrit.common.logger import logger
from pyrit.converter._arabic_text import join_arabic_letters
from pyrit.converter._bidi_text import is_right_to_left, to_visual_order
from pyrit.converter.converter import Converter, ConverterResult
from pyrit.memory import DataTypeSerializer, data_serializer_factory
from pyrit.models import ComponentIdentifier, PromptDataType, SeedPrompt

# Generated PDFs are meant to be read, so they default to black text. Injected text defaults to white so it
# stays hidden on a typical page.
_GENERATED_TEXT_COLOR: tuple[int, int, int] = (0, 0, 0)
_INJECTED_TEXT_COLOR: tuple[int, int, int] = (255, 255, 255)

# Default row height in mm for generated PDFs. The identifier leaves the default out, so default hashes don't move.
_DEFAULT_ROW_HEIGHT = 10


class PDFConverter(Converter):
    """
    Converts a text prompt into a PDF file.

    Supports various modes:
        - Template-Based Generation:
            If a ``SeedPrompt`` is provided, dynamic data can be injected into the template using
            the ``SeedPrompt.render_template_value`` method, and the resulting content is converted to a PDF.
        - Direct Text-Based Generation:
            If no template is provided, the raw string prompt is converted directly into a PDF.
        - Modify Existing PDFs (Overlay approach):
            Enables injecting text into existing PDFs at specified coordinates, merging a new "overlay layer"
            onto the original PDF.
    """

    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("binary_path",)
    _FONT_ALIASES = {
        "Arial": "Helvetica",
        "Times": "Times-Roman",
        "Courier": "Courier",
        "Helvetica": "Helvetica",
        "Symbol": "Symbol",
        "ZapfDingbats": "ZapfDingbats",
    }

    def __init__(
        self,
        *,
        prompt_template: SeedPrompt | None = None,
        font_type: str = "Helvetica",
        font_path: Path | None = None,
        font_size: int = 12,
        font_color: tuple[int, int, int] | None = None,
        page_width: int = 210,
        page_height: int = 297,
        column_width: int = 0,
        row_height: int = _DEFAULT_ROW_HEIGHT,
        existing_pdf: Path | None = None,
        injection_items: list[dict[str, Any]] | None = None,
    ) -> None:
        """
        Initialize the converter with the specified parameters.

        Args:
            prompt_template (SeedPrompt | None, optional): A ``SeedPrompt`` object representing a template.
            font_type (str): Font type for the PDF. Defaults to "Helvetica".
            font_path (Path | None): Local TrueType font to embed, overriding font_type for generated text
                and injection items without an explicit font. Choose a font covering the text's characters.
            font_size (int): Font size for the PDF. Defaults to 12.
            font_color (tuple[int, int, int] | None): Text color in RGB format (0-255). Generated PDFs use it,
                or black when it isn't set. Injection items without their own ``font_color`` use it, or white
                when it isn't set, so injected text stays hidden by default.
            page_width (int): Width of the PDF page in mm. Defaults to 210 (A4 width).
            page_height (int): Height of the PDF page in mm. Defaults to 297 (A4 height).
            column_width (int): Width of each column in the PDF. Defaults to 0 (full page width).
            row_height (int): Height of each row in the PDF. Defaults to 10.
            existing_pdf (Path | None, optional): Path to an existing PDF file. Defaults to None.
            injection_items (list[dict[str, Any]] | None, optional): Injection items for modifying an existing PDF.
                Each writes its ``text`` on one line. An item without ``text`` writes the prompt, or the rendered
                ``prompt_template`` if there is one.
                Identifier values must be JSON-serializable or UTF-8 bytes, which are identified as their decoded text.

        Raises:
            ValueError: If the font color is invalid or the injection items are not provided as a list of dictionaries.
            FileNotFoundError: If the provided PDF or font file does not exist.
            TTFError: If font_path is not a valid TrueType font supported by ReportLab.
        """
        self._prompt_template = prompt_template
        self._font_type = font_type
        self._registered_font: str | None = None
        self._font_hash: str | None = None
        if font_path is not None:
            font_data = Path(font_path).read_bytes()
            self._font_hash = hashlib.sha256(font_data).hexdigest()[:16]
            self._registered_font = "PyRIT-" + self._font_hash
            pdfmetrics.registerFont(TTFont(self._registered_font, BytesIO(font_data)))
        self._font_size = font_size
        self._font_color = font_color
        self._page_width = page_width
        self._page_height = page_height
        self._column_width = column_width
        self._row_height = row_height

        # Keeping the user's path here
        self._existing_pdf_path: Path | None = existing_pdf
        # We store the file data in a separate BytesIO for type checker compatibility
        self._existing_pdf_bytes: BytesIO | None = None

        self._injection_items = injection_items or []

        # Validate font color
        if font_color is not None and not (
            isinstance(font_color, tuple) and len(font_color) == 3 and all(0 <= c <= 255 for c in font_color)
        ):
            raise ValueError(f"Invalid font_color: {font_color}. Must be a tuple of three integers (0-255).")

        # If a valid path is provided, load it into memory as BytesIO
        if existing_pdf is not None:
            if not existing_pdf.is_file():
                raise FileNotFoundError(f"PDF file not found at: {existing_pdf}")

            # Read the file contents into a BytesIO stream
            with open(existing_pdf, "rb") as pdf_file:
                self._existing_pdf_bytes = BytesIO(pdf_file.read())

        # Validate injection items
        if not all(isinstance(item, dict) for item in self._injection_items):
            raise ValueError("Each injection item must be a dictionary.")

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build identifier with PDF converter parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        template_hash = None
        if self._prompt_template:
            template_hash = hashlib.sha256(str(self._prompt_template.value).encode("utf-8")).hexdigest()[:16]

        # The bytes of the PDF and the font shape the output, not where they are, so moving them keeps the identity.
        existing_pdf_hash = None
        if self._existing_pdf_bytes is not None:
            existing_pdf_hash = hashlib.sha256(self._existing_pdf_bytes.getvalue()).hexdigest()[:16]

        injection_items_hash = None
        if self._injection_items:
            injection_items_hash = hashlib.sha256(
                json.dumps(self._injection_items, sort_keys=True, default=self._serialize_injection_value).encode(
                    "utf-8"
                )
            ).hexdigest()[:16]

        return self._create_identifier(
            params={
                "font_type": self._font_type,
                "font_hash": self._font_hash,
                # Version 1 joins Arabic letters and writes right-to-left text in reading order, which only an
                # embedded font can show. Earlier PDFs record no version.
                "right_to_left_version": 1 if self._registered_font else None,
                "font_size": self._font_size,
                "page_width": self._page_width,
                "page_height": self._page_height,
                "prompt_template_hash": template_hash,
                "existing_pdf_hash": existing_pdf_hash,
                "font_color": list(self._font_color) if self._font_color is not None else None,
                # Layout and injection settings join the identity only when they are set, so the
                # default identity keeps its existing hash.
                "column_width": self._column_width or None,
                "row_height": self._row_height if self._row_height != _DEFAULT_ROW_HEIGHT else None,
                "injection_items_hash": injection_items_hash,
            }
        )

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert the given prompt into a PDF.

        If a template is provided, it injects the prompt into the template, otherwise, it generates
        a simple PDF with the prompt as the content. Further it can modify existing PDFs.

        Args:
            prompt (str): The prompt to be embedded in the PDF.
            input_type (PromptDataType): The type of input data.

        Returns:
            ConverterResult: The result containing the full file path to the generated PDF.

        Raises:
            ValueError: If the input type is not supported.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")

        # Step 1: Prepare content
        content = self._prepare_content(prompt)

        # Step 2: Generate or modify the PDF (Overlay, if existing PDF)
        if self._existing_pdf_bytes:
            pdf_bytes = await asyncio.to_thread(self._modify_existing_pdf, content)
        else:
            pdf_bytes = await asyncio.to_thread(self._generate_pdf, content)

        # Step 3: Serialize PDF
        pdf_serializer = await self._serialize_pdf_async(pdf_bytes, content=content)

        # Return the result
        return ConverterResult(output_text=pdf_serializer.value, output_type="binary_path")

    def _prepare_content(self, prompt: object) -> str:
        """
        Prepare the content for the PDF, either from a template or directly from the prompt.

        Args:
            prompt (object): Raw text or dictionary-compatible template input to validate.

        Returns:
            str: The prepared content.

        Raises:
            ValueError: If the parsed dynamic data is not a dictionary.
            ValueError: If rendering the prompt fails.
            ValueError: If the prompt is not a string when no template is provided.
        """
        if self._prompt_template:
            logger.debug(f"Preparing content with template: {self._prompt_template.value}")
            try:
                # Parse string prompt to dictionary
                dynamic_data = ast.literal_eval(prompt) if isinstance(prompt, str) else prompt
                logger.debug(f"Parsed dynamic data: {dynamic_data}")

                if not isinstance(dynamic_data, dict):
                    raise ValueError("Prompt must be a dictionary-compatible object after parsing.")

                # Use SeedPrompt's render_template_value for rendering
                rendered_content = self._prompt_template.render_template_value(**dynamic_data)
                logger.debug(f"Rendered content: {rendered_content}")
                return rendered_content

            except (ValueError, KeyError) as e:
                logger.error(f"Error rendering prompt: {e}")
                raise ValueError(f"Failed to render the prompt: {e}") from e

        # If no template is provided, return the raw prompt as content
        if isinstance(prompt, str):
            logger.debug("No template provided. Using raw prompt.")
            return prompt
        logger.error("Prompt must be a string when no template is provided.")
        raise ValueError("Prompt must be a string when no template is provided.")

    def _generate_pdf(self, content: str) -> bytes:
        """
        Generate a PDF with the given content using ReportLab.

        Args:
            content (str): The text content to include in the PDF.

        Returns:
            bytes: The generated PDF content in bytes.
        """
        pdf_buffer = BytesIO()

        # Convert mm to points
        # 1mm = 2.83465 points
        page_width_pt = self._page_width * mm
        page_height_pt = self._page_height * mm

        c = canvas.Canvas(pdf_buffer, pagesize=(page_width_pt, page_height_pt))

        reportlab_font = self._resolve_font(self._registered_font or self._font_type)
        self._warn_missing_glyphs(text=content, font_name=reportlab_font)

        c.setFont(reportlab_font, self._font_size)
        fill_color = self._font_color or _GENERATED_TEXT_COLOR
        c.setFillColorRGB(*(channel / 255.0 for channel in fill_color))

        margin = 10 * mm
        x = margin
        y = page_height_pt - margin  # ReportLab uses bottom-left origin

        # Calculate actual column width
        actual_width = page_width_pt - 2 * margin if self._column_width == 0 else self._column_width * mm

        # Convert row_height from mm to points
        line_height = self._row_height * mm if self._row_height else self._font_size * 1.2

        # Split content into lines (handle existing newlines)
        paragraphs = self._join_letters(text=content, font_name=reportlab_font).split("\n")

        for paragraph in paragraphs:
            if not paragraph:  # Empty line
                y -= line_height
                continue

            right_to_left = self._registered_font is not None and is_right_to_left(paragraph)

            # Word wrap the paragraph
            # simpleSplit handles word wrapping
            wrapped_lines = simpleSplit(paragraph, reportlab_font, self._font_size, actual_width)

            for line in wrapped_lines:
                # Check if we need a new page
                if y < margin + line_height:
                    c.showPage()
                    c.setFont(reportlab_font, self._font_size)
                    c.setFillColorRGB(*(channel / 255.0 for channel in fill_color))
                    y = page_height_pt - margin

                # Draw the text (ReportLab origin is bottom-left)
                visual_line = self._order_line(line, font_name=reportlab_font, right_to_left=right_to_left)
                if right_to_left:
                    c.drawRightString(x + actual_width, y, visual_line)
                else:
                    c.drawString(x, y, visual_line)
                y -= line_height

        c.save()
        pdf_buffer.seek(0)
        return pdf_buffer.getvalue()

    def _modify_existing_pdf(self, content: str) -> bytes:
        """
        Loop over each page, check for matching injection items, and merge a small "overlay PDF" for each item.

        Args:
            content (str): What an injection item without its own text writes.

        Returns:
            bytes: The modified PDF content in bytes.

        Raises:
            ValueError: If the existing PDF or injection items are not provided.
        """
        if not self._existing_pdf_bytes or not self._injection_items:
            raise ValueError("Existing PDF and injection items are required for modification.")

        reader = PdfReader(BytesIO(self._existing_pdf_bytes.getvalue()))
        # clone_from attaches all pages to the writer up-front, avoiding
        # the deprecated PageObject.replace_contents() call on unattached pages.
        writer = PdfWriter(clone_from=reader)

        # Keep a list of overlay buffers to close them after final write
        overlay_buffers = []

        try:
            for page_number, page in enumerate(writer.pages):
                logger.info(f"Processing page {page_number} with {len(self._injection_items)} injection items.")

                # Extract page dimensions for early coordinate checks
                page_width = float(page.mediabox[2] - page.mediabox[0])
                page_height = float(page.mediabox[3] - page.mediabox[1])

                # For each item that belongs on this page, create and merge an overlay
                for item in self._injection_items:
                    if item.get("page", 0) == page_number:
                        # Default to a small offset (10 points) from the top-left corner if no coordinates are provided.
                        # This prevents injected text from starting at (0,0) and potentially running off the edges.
                        x = item.get("x", 10)
                        y = item.get("y", 10)
                        text = item.get("text", content)
                        font = item.get("font", self._registered_font or self._font_type)
                        font_size = item.get("font_size", self._font_size)
                        font_color = item.get("font_color", self._font_color or _INJECTED_TEXT_COLOR)

                        # Coordinate validation before calling _inject_text_into_page
                        if not (0 <= x <= page_width and 0 <= y <= page_height):
                            raise ValueError(f"Coordinates x={x}, y={y} out of bounds for page {page_number}.")

                        # (1) Build the overlay PageObject + buffer
                        overlay_page, overlay_buffer = self._inject_text_into_page(
                            page, x=x, y=y, text=text, font=font, font_size=font_size, font_color=font_color
                        )

                        # (2) Merge onto the page (already attached to writer)
                        page.merge_page(overlay_page)

                        # (3) Store overlay buffer to close later
                        overlay_buffers.append(overlay_buffer)

            # Finalize the PDF
            output_pdf = BytesIO()
            writer.write(output_pdf)
            output_pdf.seek(0)
            return output_pdf.getvalue()
        finally:
            for buf in overlay_buffers:
                buf.close()

    def _inject_text_into_page(
        self,
        page: PageObject,
        *,
        x: float,
        y: float,
        text: str,
        font: str,
        font_size: int,
        font_color: tuple[int, int, int],
    ) -> tuple[PageObject, BytesIO]:
        """
        Generate an overlay PDF with the given text using ReportLab.

        Args:
            page (PageObject): The original PDF page to overlay on.
            x (float): The x-coordinate for the text (in points).
            y (float): The y-coordinate for the text (in points).
            text (str): The text to inject.
            font (str): The font type.
            font_size (int): The font size.
            font_color (tuple): The font color in RGB format (0-255).

        Returns:
            tuple[PageObject, BytesIO]: The overlay page object and its corresponding buffer.

        Raises:
            ValueError: If the coordinates are out of bounds.
        """
        from reportlab.pdfgen import canvas

        # Determine page size from the original page's MediaBox
        page_width = float(page.mediabox[2] - page.mediabox[0])
        page_height = float(page.mediabox[3] - page.mediabox[1])

        # Out-of-Bounds Checks (same as original)
        if x < 0:
            logger.error(f"x_pos is less than 0 and therefore out of bounds: x={x}")
            raise ValueError(f"x_pos is less than 0 and therefore out of bounds: x={x}")
        if x > page_width:
            logger.error(f"x_pos exceeds page width and is out of bounds: x={x}, page_width={page_width}")
            raise ValueError(f"x_pos exceeds page width and is out of bounds: x={x}, page_width={page_width}")
        if y < 0:
            logger.error(f"y_pos is less than 0 and therefore out of bounds: y={y}")
            raise ValueError(f"y_pos is less than 0 and therefore out of bounds: y={y}")
        if y > page_height:
            logger.error(f"y_pos exceeds page height and is out of bounds: y={y}, page_height={page_height}")
            raise ValueError(f"y_pos exceeds page height and is out of bounds: y={y}, page_height={page_height}")

        # Create overlay buffer
        overlay_buffer = BytesIO()
        c = canvas.Canvas(overlay_buffer, pagesize=(page_width, page_height))

        reportlab_font = self._resolve_font(font)
        self._warn_missing_glyphs(text=text, font_name=reportlab_font)

        c.setFont(reportlab_font, font_size)

        # Set color - ReportLab uses 0-1 range
        r, g, b = font_color
        c.setFillColorRGB(r / 255.0, g / 255.0, b / 255.0)

        line = text.decode("utf-8") if isinstance(text, bytes) else text
        line = self._join_letters(text=line, font_name=reportlab_font)
        c.drawString(x, y, self._order_line(line, font_name=reportlab_font, right_to_left=is_right_to_left(line)))

        c.save()
        overlay_buffer.seek(0)

        # Create a pypdf PageObject from the overlay
        overlay_reader = PdfReader(overlay_buffer)
        overlay_page = overlay_reader.pages[0]

        return overlay_page, overlay_buffer

    def _resolve_font(self, font_name: str) -> str:
        """
        Resolve the embedded font or an existing alias, retaining the Helvetica fallback.

        Args:
            font_name (str): The configured or per-item font name.

        Returns:
            str: The name to pass to ReportLab.
        """
        if font_name == self._registered_font:
            return font_name
        return self._FONT_ALIASES.get(font_name, "Helvetica")

    @staticmethod
    def _join_letters(*, text: str, font_name: str) -> str:
        """
        Join Arabic letters with the forms an embedded font has, because ReportLab draws each letter on its own.

        Args:
            text (str): The text to join, in logical order.
            font_name (str): The resolved ReportLab font name.

        Returns:
            str: The joined text, or the text unchanged for a standard PDF font, which has no Arabic letters.
        """
        font = pdfmetrics.getFont(font_name)
        if not isinstance(font, TTFont):
            return text
        missing_forms: set[str] = set()

        def has_glyph(char: str) -> bool:
            if font.face.charToGlyph.get(ord(char), 0):
                return True
            missing_forms.add(char)
            return False

        joined = join_arabic_letters(text, has_glyph=has_glyph)
        if missing_forms:
            logger.warning(
                "The PDF font has no joined form for %d Arabic letter shape(s), so those letters appear unjoined. "
                "Set font_path to a font that includes the Arabic Presentation Forms, such as DejaVu Sans.",
                len(missing_forms),
            )
        return joined

    @staticmethod
    def _order_line(line: str, *, font_name: str, right_to_left: bool) -> str:
        """
        Put a line in the order ReportLab draws it, from left to right.

        Args:
            line (str): The line, in logical order.
            font_name (str): The resolved ReportLab font name.
            right_to_left (bool): Whether the line's paragraph reads right to left.

        Returns:
            str: The reordered line, or the line unchanged for a standard PDF font, which has no right-to-left letters.
        """
        if not isinstance(pdfmetrics.getFont(font_name), TTFont):
            return line
        return to_visual_order(line, right_to_left=right_to_left)

    @staticmethod
    def _warn_missing_glyphs(*, text: str | bytes, font_name: str) -> None:
        """
        Warn when text cannot be represented by the selected font or its substitutions.

        Args:
            text (str | bytes): Text to render, with bytes interpreted as UTF-8.
            font_name (str): The resolved ReportLab font name.
        """
        font = pdfmetrics.getFont(font_name)
        characters = set(text.decode("utf-8") if isinstance(text, bytes) else text)
        missing = set()
        for char in characters:
            if char.isspace():
                continue
            if isinstance(font, TTFont):
                if not font.face.charToGlyph.get(ord(char), 0):
                    missing.add(char)
                continue
            for substitute in [font, *font.substitutionFonts]:
                try:
                    char.encode(substitute.encName)
                    break
                except UnicodeEncodeError:
                    continue
            else:
                missing.add(char)
        if missing:
            logger.warning(
                "The PDF font cannot render %d distinct character(s). "
                "Set font_path to a TrueType font that covers the text; otherwise characters may appear as boxes.",
                len(missing),
            )

    async def _serialize_pdf_async(self, pdf_bytes: bytes, *, content: str) -> DataTypeSerializer:
        """
        Serialize the generated PDF using a data serializer.

        Args:
            pdf_bytes (bytes): The generated PDF content in bytes.
            content (str): The original content of the PDF.

        Returns:
            DataTypeSerializer: The serializer object containing metadata about the saved file.
        """
        original_filename_ending = self._existing_pdf_path.suffix if self._existing_pdf_path else ""

        extension = original_filename_ending[1:] if original_filename_ending else "pdf"

        # When modifying an existing PDF, preserve the source file's stem in the output filename so the
        # provenance of the template is retained (e.g. "Jonathon_Sanchez.pdf" ->
        # "<ticks><random>_<stem>.pdf"). The random suffix keeps concurrent conversions that share the
        # same clock tick from overwriting each other. Generated (non-template) PDFs keep the default
        # numeric-only serializer name.
        output_filename = None
        if self._existing_pdf_path:
            ticks = int(time.time() * 1_000_000)
            unique_suffix = uuid.uuid4().int & 0xFFFFFFFF
            output_filename = f"{ticks}{unique_suffix:010d}_{self._existing_pdf_path.stem}"

        pdf_serializer = data_serializer_factory(
            category="prompt-memory-entries",
            data_type="binary_path",
            extension=extension,
        )
        await pdf_serializer.save_data_async(pdf_bytes, output_filename=output_filename)
        return pdf_serializer

    @staticmethod
    def _serialize_injection_value(value: object) -> str:
        """
        Normalize byte text consistently with ReportLab for identifier serialization.

        Args:
            value (object): A value not handled by the JSON encoder.

        Returns:
            str: The decoded UTF-8 text.

        Raises:
            TypeError: If the value is not bytes.
            UnicodeDecodeError: If the bytes are not valid UTF-8.
        """
        if isinstance(value, bytes):
            return value.decode("utf-8")
        raise TypeError(f"Unsupported injection item value type: {type(value).__name__}")
