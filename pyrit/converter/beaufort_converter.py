# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pyrit.converter._cipher_description import CIPHER_EXAMPLE, maybe_render_description
from pyrit.converter._repeating_key_cipher import RepeatingKeyCipherConverter
from pyrit.converter.converter import ConverterResult
from pyrit.models import ComponentIdentifier, PromptDataType


class BeaufortConverter(RepeatingKeyCipherConverter):
    """
    Encodes text using the Beaufort cipher with a specified key.

    The Beaufort cipher is a reciprocal polyalphabetic substitution cipher built on the same
    tabula recta as the Vigenere cipher, but with a different combining rule. Each plaintext
    letter is enciphered as ``C = (K - P) mod 26``, where ``P`` is the plaintext letter value
    (A=0..Z=25) and ``K`` is the value of the aligned letter of the repeating keyword. Because
    subtracting twice returns the original value (``P = (K - C) mod 26``), encryption and
    decryption are the identical operation: applying the converter twice with the same key
    restores the original text.

    Using ``key="key"``, 'Hello' would encode to 'Danzq', as each letter is combined with the
    aligned letter of the repeating key ('k', 'e', 'y', 'k', 'e') via the Beaufort rule. Only
    alphabetic characters advance the position in the key; non-alphabetic characters (spaces,
    digits, punctuation) are passed through unchanged and do not consume a key letter.

    The repeating-key loop (case handling, non-letter pass-through) lives in the shared
    ``RepeatingKeyCipherConverter`` base; this class only supplies the Beaufort combining rule.

    References:
        - Beaufort cipher: https://en.wikipedia.org/wiki/Beaufort_cipher (public domain).
        - CipherChat [@yuan2023cipherchat] ("GPT-4 Is Too Smart To Be Safe: Stealthy Chat with
          LLMs via Cipher"), which frames classical ciphers as a jailbreak vector by having a
          model communicate only through the cipher.
    """

    _CIPHER_NAME = "beaufort"

    def __init__(self, *, key: str, append_description: bool = False) -> None:
        """
        Initialize the converter with a Beaufort cipher key and an option to append a description.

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
        a model to decode the output must disclose the key and the combining rule; otherwise a failure
        to decode reflects the missing key rather than the behavior under test.

        Returns:
            str: A phrase naming the cipher, its keyword, and the reciprocal Beaufort rule.
        """
        return (
            f'Beaufort cipher (keyword "{self.key.upper()}", a reciprocal Vigenere-family '
            "polyalphabetic substitution enciphering each letter as key minus plaintext, mod 26)"
        )

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the converter identifier with Beaufort cipher parameters.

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
        Apply the Beaufort rule ``C = (K - P) mod 26`` (reciprocal — applying it twice restores P).

        Args:
            letter_value (int): The plaintext letter value (A=0..Z=25).
            key_element (int): The aligned key letter value (A=0..Z=25).

        Returns:
            int: The ciphertext letter value (reduced modulo 26 by the base class).
        """
        return key_element - letter_value

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert the given prompt using the Beaufort cipher.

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
            yaml_stem="beaufort",
            example_encoded=self._transform(CIPHER_EXAMPLE),
            key=self.key,
        )
        return ConverterResult(output_text=output_text, output_type="text")
