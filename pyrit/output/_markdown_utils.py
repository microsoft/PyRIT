# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import html
import re

_BACKTICK_RUN = re.compile(r"`+")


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
