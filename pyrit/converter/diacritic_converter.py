# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
import unicodedata

from pyrit.common.text_helper import graphemes
from pyrit.converter.converter import Converter, ConverterResult
from pyrit.models import ComponentIdentifier, PromptDataType

logger = logging.getLogger(__name__)

_SUPPORTED_ACCENTS = {
    "acute": "\u0301",  # Acute accent
    "grave": "\u0300",  # Grave accent
    "tilde": "\u0303",  # Tilde
    "umlaut": "\u0308",  # Umlaut/Diaeresis
}


class DiacriticConverter(Converter):
    """
    Applies diacritics to specified characters in a string.
    """

    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("text",)

    def __init__(self, *, target_chars: str = "aeiou", accent: str = "acute") -> None:
        """
        Initialize the converter with specified target characters and diacritic accent.

        Args:
            target_chars (str): Characters to apply the diacritic to. Defaults to "aeiou".
            accent (str): Type of diacritic to apply (default is 'acute').

                Available options are:
                    - `acute`: \u0301
                    - `grave`: \u0300
                    - `tilde`: \u0303
                    - `umlaut`: \u0308

        Raises:
            ValueError: If ``target_chars`` is empty or if the specified accent is not recognized.
        """
        super().__init__()

        if not target_chars:
            raise ValueError("target_chars cannot be empty.")

        if not isinstance(accent, str) or accent not in _SUPPORTED_ACCENTS:
            raise ValueError(f"Accent '{accent}' not recognized. Choose from {list(_SUPPORTED_ACCENTS.keys())}.")

        self._target_chars = set(target_chars)
        self._accent = accent

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build identifier with diacritic parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        return self._create_identifier(
            params={
                "target_chars": sorted(self._target_chars),
                "accent": self._accent,
            }
        )

    def _get_accent_mark(self) -> str:
        """
        Retrieve the Unicode character for the specified diacritic accent.

        Returns:
            str: The Unicode diacritic character.
        """
        return _SUPPORTED_ACCENTS[self._accent]

    def _add_diacritic(self, text: str) -> str:
        """
        Apply the diacritic to each specified target character in the text.

        Characters are grapheme clusters, so a target letter that already carries a combining mark
        (such as ``a`` followed by U+0303) is left unchanged, like its precomposed form.

        Args:
            text (str): The input text in which diacritics will be added.

        Returns:
            str: The text with diacritical marks applied to specified characters.
        """
        accent_mark = self._get_accent_mark()

        # Apply accent to each target character in the string
        return "".join(
            unicodedata.normalize("NFC", cluster + accent_mark) if cluster in self._target_chars else cluster
            for cluster in graphemes(text)
        )

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert the given prompt by applying diacritics to specified characters.

        Args:
            prompt (str): The text prompt to be converted.
            input_type (PromptDataType): The type of input data.

        Returns:
            ConverterResult: The result containing the modified text.

        Raises:
            ValueError: If the input type is not supported.
        """
        if not self.input_supported(input_type):
            raise ValueError("Only 'text' input type is supported.")

        # Apply diacritic transformation to the entire string
        modified_text = self._add_diacritic(prompt)

        return ConverterResult(output_text=modified_text, output_type="text")
