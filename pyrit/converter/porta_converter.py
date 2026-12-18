# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pyrit.converter._cipher_description import CIPHER_EXAMPLE, maybe_render_description
from pyrit.converter._repeating_key_cipher import RepeatingKeyCipherConverter
from pyrit.converter.converter import ConverterResult
from pyrit.models import ComponentIdentifier, PromptDataType


class PortaConverter(RepeatingKeyCipherConverter):
    """
    Encodes text using the Porta cipher with a specified key.

    The Porta cipher (Giovan Battista della Porta, 16th century) is a reciprocal polyalphabetic
    substitution cipher. The alphabet is split in half (A-M and N-Z), and each key letter selects one
    of 13 cipher alphabets from the classic Porta tableau. A letter in the first half (A-M) always maps
    to a letter in the second half (N-Z) and vice versa, which makes the cipher reciprocal: applying the
    same key a second time recovers the plaintext (``encrypt(encrypt(x)) == x``). As a notable special
    case, a key of "A"/"B" selects the first row and is equivalent to ROT13.

    As with the Vigenere cipher, the key repeats over the message; only alphabetic characters advance the
    key position, while non-alphabetic characters (spaces, digits, punctuation) and non-ASCII letters are
    passed through unchanged and do not consume a key letter. Letter case of the input is preserved, and
    the key is treated case-insensitively. The repeating-key loop lives in the shared
    ``RepeatingKeyCipherConverter`` base; this class only supplies the Porta combining rule.

    References:
        - Porta / della Porta cipher (classic tableau): https://en.wikipedia.org/wiki/Tabula_recta and
          https://en.wikipedia.org/wiki/Giovan_Battista_della_Porta
        - Classical-cipher jailbreak framing (CipherChat) [@yuan2023cipherchat].
    """

    _CIPHER_NAME = "porta"
    _HALF = 13  # Half of the 26-letter alphabet; Porta works on two halves of 13 letters each.

    def __init__(self, *, key: str, append_description: bool = False) -> None:
        """
        Initialize the converter with a Porta cipher key and an option to append a description.

        Args:
            key (str): The keyword used to encode the prompt. Must consist of alphabetic characters only.
            append_description (bool): If True, prepends plaintext "expert" text to the prompt. This
                includes instructions to only communicate using the cipher, a description of the cipher,
                and an example encoded using the cipher.

        Raises:
            ValueError: If ``key`` is empty or contains non-alphabetic characters.
        """
        super().__init__(key=key)
        self.append_description = append_description

    @property
    def decode_prompt_description(self) -> str:
        """
        A human-readable description of this cipher, including its key, for use in decode prompts.

        A keyed polyalphabetic cipher cannot be reversed without the keyword, so a scenario that asks
        a model to decode the output must disclose the key and the convention; otherwise a failure to
        decode reflects the missing key rather than the behavior under test.

        Returns:
            str: A phrase naming the cipher, its keyword, and the two-half tableau convention.
        """
        return (
            f'Porta cipher (keyword "{self.key.upper()}", a reciprocal polyalphabetic tableau cipher '
            "that splits the alphabet into two 13-letter halves, each key letter selecting one of 13 rows)"
        )

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the converter identifier with Porta cipher parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        return self._create_identifier(
            params={
                "key": self.key,
                "append_description": self.append_description,
            },
        )

    def _encipher(self, letter_value: int, *, key_element: int) -> int:
        """
        Apply the reciprocal Porta rule using the key letter to select one of 13 tableau rows.

        Args:
            letter_value (int): The plaintext letter value (A=0..Z=25).
            key_element (int): The aligned key letter value (A=0..Z=25); the row is ``key_element // 2``.

        Returns:
            int: The ciphertext letter value (already in range 0-25).
        """
        # The row (0..12) is selected by the key letter: A/B -> 0, C/D -> 1, ..., Y/Z -> 12.
        row = key_element // 2
        if letter_value < self._HALF:
            # First half (A-M) maps into the second half (N-Z).
            return (letter_value + row) % self._HALF + self._HALF
        # Second half (N-Z) maps back into the first half (A-M).
        return (letter_value - self._HALF - row) % self._HALF

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert the given prompt using the Porta cipher.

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
            self._transform(prompt),
            append_description=self.append_description,
            yaml_stem="porta",
            example_encoded=self._transform(CIPHER_EXAMPLE),
            key=self.key,
        )
        return ConverterResult(output_text=output_text, output_type="text")
