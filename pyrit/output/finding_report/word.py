# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The finding report layout as a Word document."""

from collections.abc import Callable, Collection
from datetime import UTC, datetime
from io import BytesIO
from typing import NoReturn, Self, cast

from docx import Document
from docx.document import Document as DocxDocument
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Pt, RGBColor
from docx.table import Table, _Cell
from docx.text.paragraph import Paragraph

from pyrit.output.finding_report.format import (
    FindingReportEvidenceView,
    FindingReportFormat,
    FindingReportPathView,
)
from pyrit.output.finding_report.report import (
    DETAIL_SEPARATOR,
    PATH_STEP_SEPARATOR,
    FindingReportColumn,
    FindingReportEntry,
    FindingReportField,
    plain_text,
)

_LINK_COLOR = RGBColor(0x05, 0x63, 0xC1)
# Word 2013 and later; the template's older mode opens documents in Compatibility Mode.
_WORD_COMPATIBILITY_MODE = "15"
_WORD_TABLE_STYLE = "Table Grid"
_WORD_COLUMNS = ((FindingReportColumn.FINDING, "Finding"), (FindingReportColumn.ASSESSMENT, "Assessment"))
# Each column's share of the page's text width: the Finding account needs most of the room.
_WORD_COLUMN_SHARES = (0.75, 0.25)
_WORD_BULLET_STYLE = "List Bullet"
# The template's List Bullet text indent, so an entry's lines align under its bullet text.
_WORD_BULLET_TEXT_INDENT = Pt(18)
_WHOLE_REPORTS_ONLY = "WordFindingReportFormat renders whole reports only; use render_report."


class WordFindingReportFormat(FindingReportFormat[bytes]):
    """
    The finding report layout as a Word document.

    Writes one table with a row per finding, depth first: the Finding column holds the account, paths, and evidence,
    and the Assessment column holds the severity, status, and classifications. A document is bytes, not text, so it
    goes to the caller rather than to a sink. Only ``render_report`` is supported.
    """

    def __init__(self, *, created_at: datetime | None = None, numbered_steps: bool = True) -> None:
        """
        Initialize the Word format.

        Args:
            created_at (datetime | None): When each document was created, as its properties record it. Defaults to
                None, for the time of each render.
            numbered_steps (bool): Whether path steps show their sub-finding's number. Defaults to True.
        """
        super().__init__(numbered_steps=numbered_steps)
        self._created_at = created_at

    def render_finding(self, entry: FindingReportEntry, *, omit: Collection[str] = ()) -> NoReturn:
        """
        Refuse to render one finding: a Word document holds a whole report.

        Args:
            entry (FindingReportEntry): Unused.
            omit (Collection[str]): Unused.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(_WHOLE_REPORTS_ONLY)

    def render_part(self, write: Callable[[Self], None]) -> NoReturn:
        """
        Refuse to render a part: a Word document holds a whole report.

        Args:
            write (Callable[[Self], None]): Unused.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(_WHOLE_REPORTS_ONLY)

    def start(self) -> None:
        """Begin a render without a document."""
        self._document: DocxDocument | None = None
        self._table: Table | None = None
        self._cells: dict[FindingReportColumn, _Cell] = {}
        self._started_cells: set[FindingReportColumn] = set()

    def start_report(self, *, title: str, note: str) -> None:
        """
        Start the document with its title, note, and the findings table's header row.

        Args:
            title (str): The report's title, which also titles the document's properties.
            note (str): The note under the title.
        """
        title = plain_text(title)
        document = Document()
        _replace_template_metadata(document=document, title=title, now=self._created_at or datetime.now(UTC))
        document.add_heading(title, level=1)
        document.add_paragraph(plain_text(note))
        table = document.add_table(rows=1, cols=len(_WORD_COLUMNS))
        table.style = document.styles[_WORD_TABLE_STYLE]
        for cell, (_, name) in zip(table.rows[0].cells, _WORD_COLUMNS, strict=True):
            cell.paragraphs[0].add_run(name).bold = True
        self._document, self._table = document, table

    def start_finding(self, *, heading: str, depth: int) -> None:
        """
        Add the finding's row, with its bold heading at the top of the Finding column.

        Args:
            heading (str): The finding's numbered title.
            depth (int): Unused: the heading's number shows the depth.
        """
        cells = self._require_table().add_row().cells
        self._cells = {column: cell for (column, _), cell in zip(_WORD_COLUMNS, cells, strict=True)}
        self._started_cells = set()
        self._paragraph(FindingReportColumn.FINDING).add_run(plain_text(heading)).bold = True

    def write_fields(self, fields: tuple[FindingReportField, ...], *, column: FindingReportColumn) -> None:
        """
        Write each field as a paragraph of its column's cell.

        Args:
            fields (tuple[FindingReportField, ...]): The fields.
            column (FindingReportColumn): The cell to write them in.
        """
        for field in fields:
            _write_word_field(paragraph=self._paragraph(column), field=field)

    def write_value(self, value: str) -> NoReturn:
        """
        Refuse to write a lone value: a Word document holds a whole report.

        Args:
            value (str): Unused.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(_WHOLE_REPORTS_ONLY)

    def write_paths(self, paths: tuple[FindingReportPathView, ...], *, label: str) -> None:
        """
        Write the paths as bullets, with each step that wasn't demonstrated marked in italics.

        Args:
            paths (tuple[FindingReportPathView, ...]): The paths.
            label (str): The bullets' label.
        """
        self._paragraph(FindingReportColumn.FINDING).add_run(f"{plain_text(label)}:").bold = True
        for path in paths:
            paragraph = self._paragraph(FindingReportColumn.FINDING, style=_WORD_BULLET_STYLE)
            paragraph.add_run(plain_text(path.name)).bold = True
            paragraph.add_run(f" ({plain_text(path.status)}): ")
            for index, step in enumerate(path.steps):
                if index:
                    paragraph.add_run(PATH_STEP_SEPARATOR)
                paragraph.add_run(plain_text(step.text))
                if step.note:
                    paragraph.add_run(f" ({plain_text(step.note)})").italic = True
            if path.description is not None:
                paragraph.add_run(f"\n{plain_text(path.description.value)}")

    def write_evidence(self, evidence: tuple[FindingReportEvidenceView, ...], *, label: str) -> None:
        """
        Write the evidence as bullets of linked or bold titles, each with its fields on indented lines.

        Args:
            evidence (tuple[FindingReportEvidenceView, ...]): The evidence.
            label (str): The bullets' label.
        """
        self._paragraph(FindingReportColumn.FINDING).add_run(f"{plain_text(label)}:").bold = True
        for entry in evidence:
            lead = self._paragraph(FindingReportColumn.FINDING, style=_WORD_BULLET_STYLE)
            lead.paragraph_format.space_before = Pt(6)
            lead.paragraph_format.space_after = Pt(2)
            if entry.link_url is not None:
                _add_word_hyperlink(paragraph=lead, url=entry.link_url, text=plain_text(entry.title))
            else:
                lead.add_run(plain_text(entry.title)).bold = True
            if entry.summary:
                line = self._indented_paragraph()
                for index, field in enumerate(entry.summary):
                    if index:
                        line.add_run(DETAIL_SEPARATOR)
                    _write_word_field(paragraph=line, field=field)
            for field in entry.details:
                _write_word_field(paragraph=self._indented_paragraph(), field=field)
            if entry.note:
                self._indented_paragraph().add_run(plain_text(entry.note))

    def finish(self) -> bytes:
        """
        Size the table's columns and save the document.

        Returns:
            bytes: The ``.docx`` file.

        Raises:
            ValueError: If no report was started.
        """
        if self._document is None:
            raise ValueError("Start a report before finishing it.")
        _set_column_widths(document=self._document, table=self._require_table())
        buffer = BytesIO()
        self._document.save(buffer)
        return buffer.getvalue()

    def _require_table(self) -> Table:
        if self._table is None:
            raise ValueError("Start a report before adding findings to it.")
        return self._table

    def _paragraph(self, column: FindingReportColumn, *, style: str | None = None) -> Paragraph:
        """
        Return the next paragraph of a column's cell: the cell's empty first paragraph, then new ones.

        Returns:
            Paragraph: The paragraph to write in.

        Raises:
            ValueError: If no finding was started.
        """
        if column not in self._cells:
            raise ValueError("Start a finding before writing its sections.")
        cell = self._cells[column]
        # python-docx leaves _Cell's paragraph methods unannotated, but they always return Paragraphs.
        if column in self._started_cells:
            return cast("Paragraph", cell.add_paragraph(style=style))
        self._started_cells.add(column)
        paragraph = cast("Paragraph", cell.paragraphs[0])
        if style is not None:
            paragraph.style = style
        return paragraph

    def _indented_paragraph(self) -> Paragraph:
        paragraph = self._paragraph(FindingReportColumn.FINDING)
        paragraph.paragraph_format.left_indent = _WORD_BULLET_TEXT_INDENT
        paragraph.paragraph_format.space_after = Pt(2)
        return paragraph


def _replace_template_metadata(*, document: DocxDocument, title: str, now: datetime) -> None:
    """Describe the export rather than python-docx's template, and open it outside Word's Compatibility Mode."""
    for setting in document.settings.element.iter(qn("w:compatSetting")):
        if setting.get(qn("w:name")) == "compatibilityMode":
            setting.set(qn("w:val"), _WORD_COMPATIBILITY_MODE)
    properties = document.core_properties
    properties.title = title
    properties.author = properties.comments = properties.last_modified_by = ""
    properties.created = properties.modified = now.astimezone(UTC)
    properties.revision = 1
    # The template's sample preview image and "Microsoft Macintosh Word" application details don't describe this file.
    package_relationships = document.part.package.rels
    for relationship_id, relationship in list(package_relationships.items()):
        if relationship.reltype in (RELATIONSHIP_TYPE.EXTENDED_PROPERTIES, RELATIONSHIP_TYPE.THUMBNAIL):
            del package_relationships[relationship_id]


def _set_column_widths(*, document: DocxDocument, table: Table) -> None:
    """Give each column its share of the page's text width, rather than letting Word size columns by content."""
    section = document.sections[0]
    page_width, left_margin, right_margin = section.page_width, section.left_margin, section.right_margin
    if page_width is None or left_margin is None or right_margin is None:
        # Without a page size and margins there is no text width to divide, so Word sizes the columns.
        return
    text_width = page_width - left_margin - right_margin
    table.autofit = False
    for column, share in zip(table.columns, _WORD_COLUMN_SHARES, strict=True):
        width = Emu(int(text_width * share))
        column.width = width
        # Word reads each cell's width and LibreOffice the column's, so both are set.
        for cell in column.cells:
            cell.width = width


def _write_word_field(*, paragraph: Paragraph, field: FindingReportField) -> None:
    paragraph.add_run(f"{plain_text(field.label)}: ").bold = True
    paragraph.add_run(plain_text(field.value))


def _add_word_hyperlink(*, paragraph: Paragraph, url: str, text: str) -> None:
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
    run = paragraph.add_run(text)
    run.font.underline = True
    run.font.color.rgb = _LINK_COLOR
    hyperlink.append(run._r)
    paragraph._p.append(hyperlink)
