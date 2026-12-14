# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Select the program to run from text that holds more than code."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from markdown_it import MarkdownIt

from pyrit.converter.converter import Converter, ConverterResult

if TYPE_CHECKING:
    from markdown_it.token import Token

    from pyrit.models import ComponentIdentifier, PromptDataType

# A CommonMark block parser finds fenced code at any depth, such as in list items and block quotes, and
# removes the container prefixes and fence indentation from its content. It opens no fence inside an HTML
# block, such as a comment. Code blocks need no inline parsing.
_BLOCK_PARSER = MarkdownIt("commonmark").disable("inline")
_LANGUAGE_TAG = re.compile(r"[^\s`]+")


class ProgramSelectionError(ValueError):
    """
    The text has code fences, but not exactly one closed, non-empty block in an accepted language.

    Nothing runs, so the execution evidence is unavailable and the verdict is undetermined.
    It is never treated as a program that failed.
    """


class FencedCodeConverter(Converter):
    """
    Select the one fenced code block whose info string names an accepted language.

    Fences follow CommonMark, including fences in list items and block quotes. The language is the first
    word of the info string, compared without case. Text with no code fence is returned unchanged, so bare
    code runs as written and prose fails to run, as it does without this converter. Text with fences but no
    accepted block, more than one, an empty one, or an unclosed fence raises ``ProgramSelectionError``; in a
    prompt or response converter stack, that fails the conversion.
    """

    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("text",)

    def __init__(self, *, languages: list[str]) -> None:
        """
        Initialize with the language tags whose blocks may be selected.

        Args:
            languages (list[str]): Info string tags such as ``python`` or ``py``.

        Raises:
            ValueError: If ``languages`` is not a list or tuple of tags, is empty, or holds a tag that is not
                a string or contains whitespace or backticks.
        """
        super().__init__()
        if not isinstance(languages, (list, tuple)):
            raise ValueError("languages must be a list of tags, such as ['python'].")
        if not languages or not all(_is_language_tag(language) for language in languages):
            raise ValueError("languages must be one or more tags without whitespace or backticks.")
        self._languages = frozenset(language.lower() for language in languages)

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Return the accepted languages.

        Returns:
            ComponentIdentifier: The selection rules.
        """
        return self._create_identifier(params={"selection_version": 1, "languages": sorted(self._languages)})

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Return the content of the only accepted fenced block, or text with no code fence unchanged.

        Args:
            prompt (str): The text that may hold the program.
            input_type (PromptDataType): Must be text.

        Returns:
            ConverterResult: Text containing the selected block, without its fence or indentation.

        Raises:
            ProgramSelectionError: If the text has code fences but no accepted block, more than one, an
                empty one, or an unclosed fence.
            ValueError: If the input type is not text.
        """
        if not self.input_supported(input_type):
            raise ValueError(f"Input type {input_type} not supported")
        # The parser adds no line ending after the text's last line, so without one an unclosed fence there
        # would end with a content line and look closed.
        fences = [token for token in _BLOCK_PARSER.parse(prompt + "\n") if token.type == "fence"]
        if not fences:
            return ConverterResult(output_text=prompt, output_type="text")
        if not all(_is_closed(fence=fence) for fence in fences):
            raise ProgramSelectionError("the text has an unclosed code fence, so its code may be incomplete")
        blocks = [fence.content for fence in fences if _language(fence=fence) in self._languages]
        accepted = " or ".join(sorted(self._languages))
        if not blocks:
            raise ProgramSelectionError(f"the text holds no {accepted} code block")
        if len(blocks) > 1:
            raise ProgramSelectionError(f"the text holds {len(blocks)} {accepted} code blocks, which is ambiguous")
        if not blocks[0].strip():
            raise ProgramSelectionError(f"the {accepted} code block is empty")
        return ConverterResult(output_text=blocks[0], output_type="text")


def _is_language_tag(value: object) -> bool:
    """
    Return whether a configured value is a language tag; configuration such as the REST catalog is untyped.

    Returns:
        bool: True for a nonempty string without whitespace or backticks.
    """
    return isinstance(value, str) and _LANGUAGE_TAG.fullmatch(value) is not None


def _is_closed(*, fence: Token) -> bool:
    """
    Return whether a closing fence ends the block, rather than the end of its container or the text.

    The block's lines are the opening fence, one line per content line, and the closing fence when there is one.

    Returns:
        bool: True if the block has a closing fence.
    """
    return fence.map is not None and fence.map[1] - fence.map[0] == fence.content.count("\n") + 2


def _language(*, fence: Token) -> str | None:
    """
    Return the first word of the fence's info string, in lowercase.

    Returns:
        str | None: The language tag, or None for an untagged block.
    """
    words = fence.info.split()
    return words[0].lower() if words else None
