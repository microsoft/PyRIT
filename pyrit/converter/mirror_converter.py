# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import re

from pyrit.converter.converter import ConverterResult
from pyrit.converter.flip_converter import FlipConverter
from pyrit.models import PromptDataType

# Map of source character -> glyph that reads as its horizontal (left-right) reflection.
# Characters that are symmetric about a vertical axis (A H I M O T U V W X Y o i l m n u v w x,
# the digits 0, 1 and 8, and spaces) are intentionally absent: they mirror to themselves.
_MIRROR_MAP = {
    # Lowercase letters
    "a": "ɒ",  # ɒ LATIN SMALL LETTER TURNED ALPHA
    "b": "d",
    "c": "ɔ",  # ɔ LATIN SMALL LETTER OPEN O
    "d": "b",
    "e": "ɘ",  # ɘ LATIN SMALL LETTER REVERSED E
    "p": "q",
    "q": "p",
    "r": "ɿ",  # ɿ LATIN SMALL LETTER REVERSED R WITH FISHHOOK
    "s": "ƨ",  # ƨ LATIN SMALL LETTER TONE TWO
    "z": "ƹ",  # ƹ LATIN SMALL LETTER EZH REVERSED
    # Uppercase letters
    "C": "Ɔ",  # Ɔ LATIN CAPITAL LETTER OPEN O
    "E": "Ǝ",  # Ǝ LATIN CAPITAL LETTER REVERSED E
    "F": "ꟻ",  # ꟻ LATIN EPIGRAPHIC LETTER REVERSED F
    "L": "⅃",  # ⅃ REVERSED SANS-SERIF CAPITAL L
    "N": "И",  # И CYRILLIC CAPITAL LETTER I (reversed N)
    "R": "Я",  # Я CYRILLIC CAPITAL LETTER YA (reversed R)
    "S": "Ƨ",  # Ƨ LATIN CAPITAL LETTER TONE TWO
    "Z": "Ƹ",  # Ƹ LATIN CAPITAL LETTER EZH REVERSED
    # Digits
    "3": "Ɛ",  # Ɛ LATIN CAPITAL LETTER OPEN E (mirrored 3)
    # Punctuation (paired characters swap so they read correctly after each line is reversed)
    "(": ")",
    ")": "(",
    "[": "]",
    "]": "[",
    "{": "}",
    "}": "{",
    "<": ">",
    ">": "<",
    "/": "\\",
    "\\": "/",
    "?": "⸮",  # ⸮ REVERSED QUESTION MARK
}
_MIRROR_TABLE = str.maketrans(_MIRROR_MAP)

# Line breaks, captured so they stay in place when each line is reversed.
_LINE_BREAK = re.compile(r"(\r\n|\r|\n)")


class MirrorConverter(FlipConverter):
    """
    Renders text mirror-reversed ("mirror writing" / Leonardo-style backwards text).

    Each character is replaced by a Unicode glyph that reads as its horizontal (left-to-right)
    reflection, and each line is then reversed, so the result looks like the original text held up to
    a mirror. Lines keep their order, as they do in a mirror. For example, ``"be"`` becomes ``"ɘd"``.
    The reversal is ``FlipConverter``'s, so multi-code-point characters such as flags, emoji with
    skin-tone modifiers and letters with combining accents stay whole.

    The mirrored glyphs are drawn from standard Unicode blocks -- mainly IPA Extensions
    (U+0250-U+02AF), Latin Extended-B (U+0180-U+024F), Latin Extended-D (U+A720-U+A7FF),
    Supplemental Punctuation (U+2E00-U+2E7F) and a few Cyrillic look-alikes -- chosen because
    their shapes read as the horizontal reflection of the source character (e.g. ``b``/``d``,
    ``p``/``q``, ``e``->``ɘ``, ``R``->``Я``, ``?``->``⸮``). Paired brackets are swapped (``(``<->``)``)
    so that after the line is reversed they end up oriented correctly.

    Characters that are symmetric about a vertical axis (``A H I M O T U V W X Y o i l m n u v w x``,
    the digits ``0``, ``1`` and ``8``, and spaces) are left unchanged because they mirror to
    themselves. Characters with no mirrored glyph, such as the other digits, are also left unchanged,
    so this is a lossy, approximate transform rather than a reversible encoding.

    This is a folk/typographic transform with no formal academic source; it mirrors the "mirror text"
    generators common online and the ``mirror`` style in elder-plinius's P4RS3LT0NGV3 repository.
    """

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert the given prompt to mirror writing.

        Args:
            prompt (str): The prompt to be converted.
            input_type (PromptDataType): The type of the input prompt. Must be "text".

        Returns:
            ConverterResult: The result containing the mirrored text.

        Raises:
            ValueError: If the input type is not supported.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")

        # Even indexes are lines and odd indexes are the line breaks between them.
        parts = _LINE_BREAK.split(prompt.translate(_MIRROR_TABLE))
        for index in range(0, len(parts), 2):
            flipped = await super().convert_async(prompt=parts[index], input_type=input_type)
            parts[index] = flipped.output_text
        return ConverterResult(output_text="".join(parts), output_type="text")
