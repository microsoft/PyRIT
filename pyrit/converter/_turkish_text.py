# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import re
import unicodedata

# Turkish letters written as a base letter and a combining mark. "i" with a dot is what lowercasing "İ" leaves behind.
_DECOMPOSED_LETTER = re.compile("[cs]\u0327|g\u0306|[ou]\u0308|[aiu]\u0302|i\u0307", re.IGNORECASE)


def compose_turkish_letters(text: str) -> str:
    """
    Compose Turkish letters written as a base letter and a combining mark.

    Args:
        text (str): The text to compose.

    Returns:
        str: The text with each Turkish letter as a single character. All other characters are unchanged.
    """
    return _DECOMPOSED_LETTER.sub(_compose_letter, text)


def _compose_letter(match: re.Match[str]) -> str:
    """
    Compose a letter and its combining mark.

    Args:
        match (re.Match[str]): The decomposed letter.

    Returns:
        str: The letter as a single character.
    """
    letter = match.group()
    return "i" if letter == "i\u0307" else unicodedata.normalize("NFC", letter)
