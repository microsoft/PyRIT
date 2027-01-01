# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import html
import re

from pyrit.common.text_helper import escape_control_characters

_BACKTICK_RUN = re.compile(r"`+")
_MD_SPECIAL_RE = re.compile(r"([\\`*_\[\]()#!|])")


def escape_markdown_text(text: str) -> str:
    """
    Escape untrusted text placed into Markdown prose.

    Notebook renderers display trusted Markdown output as unsanitized HTML and load Markdown images automatically,
    so target, dataset, and scorer text must not be able to inject tags or event handlers, or make the notebook
    request a remote image. Other Markdown syntax, such as emphasis and links, still renders.

    Args:
        text (str): The untrusted text.

    Returns:
        str: The text with ``&``, ``<``, and ``>`` replaced by HTML entities and image syntax shown literally.
    """
    return _escape_html(text).replace("![", "!\\[")


def escape_markdown_table_cell(text: str) -> str:
    """
    Escape untrusted text placed into a Markdown table cell.

    A raw pipe ends the cell and a line break ends the row, so line breaks collapse to spaces
    and every Markdown metacharacter, including the pipe and existing backslashes, is
    backslash-escaped. Terminal control characters are escaped because table output commonly
    goes to stdout. Unlike ``escape_markdown_text``, no Markdown syntax still renders.

    Notebooks read text between math delimiters, such as two dollar signs or ``\\(`` and ``\\)``, as a
    formula, even across table rows. Backslash-escaping a delimiter doesn't stop them, so each dollar
    sign and backslash gets its own element.

    Args:
        text (str): The untrusted text.

    Returns:
        str: The escaped single-line cell text with HTML characters replaced by entities.
    """
    normalized = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    safe_controls = escape_control_characters(normalized)
    safe_md = _MD_SPECIAL_RE.sub(r"\\\1", safe_controls)
    escaped = html.escape(safe_md, quote=True)
    # Each backslash in the text is a pair by now; a single one escapes the character after it.
    return escaped.replace("\\\\", "<span>&#92;</span>").replace("$", "<span>&#36;</span>")


def md_cell(value: object) -> str:
    """
    Render one table cell: None shows as an em dash, everything else is escaped.

    Returns:
        str: The escaped table cell text.
    """
    return escape_markdown_table_cell(str(value)) if value is not None else "—"


def fence_markdown_code(text: str, *, info: str = "") -> list[str]:
    """
    Wrap untrusted text in a fenced code block that the text cannot close.

    The text is HTML-escaped too, because an unclosed fence in earlier output can pair with a fence line in the
    text and leave the rest of it outside any code block.

    Args:
        text (str): The untrusted text to show.
        info (str): The fence's info string, such as a language name. Defaults to "".

    Returns:
        list[str]: The opening fence, the escaped text, and the closing fence.
    """
    fence = "`" * max(3, _longest_backtick_run(text) + 1)
    return [f"{fence}{info}", _escape_html(text), fence]


def markdown_code_span(text: str) -> str:
    """
    Wrap untrusted single-line text in a code span that the text cannot close.

    Args:
        text (str): The untrusted text to show.

    Returns:
        str: The HTML-escaped text inside a code span.
    """
    delimiter = "`" * (_longest_backtick_run(text) + 1)
    # A space keeps a leading or trailing backtick in the text from joining the delimiter.
    padding = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{delimiter}{padding}{_escape_html(text)}{padding}{delimiter}"


def _escape_html(text: str) -> str:
    return html.escape(text, quote=False)


def _longest_backtick_run(text: str) -> int:
    return max((len(run) for run in _BACKTICK_RUN.findall(text)), default=0)
