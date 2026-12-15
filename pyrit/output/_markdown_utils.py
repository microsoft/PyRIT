# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import html
import re

_BACKTICK_RUN = re.compile(r"`+")


def escape_markdown_html(text: str) -> str:
    """
    Escape HTML in untrusted text placed into Markdown.

    Notebook renderers display trusted Markdown output as unsanitized HTML, so target, dataset, and scorer
    text must not be able to inject tags or event handlers.

    Args:
        text (str): The untrusted text.

    Returns:
        str: The text with ``&``, ``<``, and ``>`` replaced by HTML entities.
    """
    return html.escape(text, quote=False)


def fence_markdown_code(text: str, *, info: str = "") -> list[str]:
    """
    Wrap untrusted text in a fenced code block that the text cannot close.

    Args:
        text (str): The untrusted text to show verbatim.
        info (str): The fence's info string, such as a language name. Defaults to "".

    Returns:
        list[str]: The opening fence, the text, and the closing fence.
    """
    longest_run = max((len(run) for run in _BACKTICK_RUN.findall(text)), default=0)
    fence = "`" * max(3, longest_run + 1)
    return [f"{fence}{info}", text, fence]
