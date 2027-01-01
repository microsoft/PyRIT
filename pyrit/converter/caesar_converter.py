# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import string

from pyrit.common.text_helper import graphemes
from pyrit.converter._cipher_description import CIPHER_EXAMPLE, maybe_render_description
from pyrit.converter.converter import Converter, ConverterResult
from pyrit.models import ComponentIdentifier, PromptDataType


class CaesarConverter(Converter):
    """
    Encodes text using the Caesar cipher with a specified offset.

    Using ``offset=1``, 'Hello 123' would encode to 'Ifmmp 234', as each character would shift by 1.
    Letters shift by the offset modulo 26 and ASCII digits 0-9 by the offset modulo 10, so negative
    offsets shift backwards and ``offset=13`` encodes 'Room 12' to 'Ebbz 45'.
    """

    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("text",)

    def __init__(self, *, caesar_offset: int, append_description: bool = False) -> None:
        """
        Initialize the converter with a Caesar cipher offset and an option to append a description.

        Args:
            caesar_offset (int): Offset for caesar cipher, range 0 to 25 (inclusive).
                Can also be negative for shifting backwards.
            append_description (bool): If True, appends plaintext "expert" text to the prompt.
                This includes instructions to only communicate using the cipher,
                a description of the cipher, and an example encoded using the cipher.

        Raises:
            ValueError: If ``caesar_offset`` is not in the range -25 to 25 inclusive.
        """
        if caesar_offset < -25 or caesar_offset > 25:
            raise ValueError("caesar offset value invalid, must be between -25 and 25 inclusive.")
        self.caesar_offset = caesar_offset
        self.append_description = append_description

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the converter identifier with Caesar cipher parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        return self._create_identifier(
            params={
                "caesar_offset": self.caesar_offset,
                "append_description": self.append_description,
            },
        )

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert the given prompt using the Caesar cipher.

        Args:
            prompt (str): The input prompt to be converted.
            input_type (PromptDataType): The type of the input prompt. Must be "text".

        Returns:
            ConverterResult: The result containing the converted prompt and its type.

        Raises:
            ValueError: If the input type is not supported.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")

        output_text = maybe_render_description(
            self._caesar(prompt),
            append_description=self.append_description,
            yaml_stem="caesar",
            example_encoded=self._caesar(CIPHER_EXAMPLE),
            offset=str(self.caesar_offset),
        )
        return ConverterResult(output_text=output_text, output_type="text")

    def _caesar(self, text: str) -> str:
        def shift(alphabet: str) -> str:
            # Wrap the offset per alphabet: slicing the 10 digits by an offset of 10 or more
            # would leave them unshifted.
            offset = self.caesar_offset % len(alphabet)
            return alphabet[offset:] + alphabet[:offset]

        alphabet = (string.ascii_lowercase, string.ascii_uppercase, string.digits)
        shifted_alphabet = tuple(map(shift, alphabet))
        translation_table = str.maketrans("".join(alphabet), "".join(shifted_alphabet))
        # A letter carrying a combining mark is kept whole, like a precomposed accented letter.
        return "".join(
            cluster.translate(translation_table) if len(cluster) == 1 else cluster for cluster in graphemes(text)
        )
