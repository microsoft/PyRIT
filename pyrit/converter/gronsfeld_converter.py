# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import string

from pyrit.converter._cipher_description import CIPHER_EXAMPLE, maybe_render_description
from pyrit.converter._repeating_key_cipher import RepeatingKeyCipherConverter
from pyrit.converter.converter import ConverterResult
from pyrit.models import ComponentIdentifier, PromptDataType


class GronsfeldConverter(RepeatingKeyCipherConverter):
    """
    Encodes text using the Gronsfeld cipher with a specified numeric key.

    The Gronsfeld cipher is a variant of the Vigenere cipher that uses a sequence of digits (0-9)
    as the key instead of a keyword. Each letter of the plaintext is shifted by the amount given by
    the corresponding digit of the repeating numeric key. Because the key digits are limited to 0-9,
    the Gronsfeld cipher only ever uses the first ten of the twenty-six Vigenere alphabets.

    Using ``key="123"``, 'Hello' would encode to 'Igomq', as each letter is shifted by the amount
    corresponding to the aligned digit of the repeating key (1, 2, 3, 1, 2).
    Only alphabetic characters advance the position in the key; non-alphabetic characters
    (spaces, digits, punctuation) are passed through unchanged and do not consume a key digit.

    The repeating-key loop lives in the shared ``RepeatingKeyCipherConverter`` base; this class only
    supplies the numeric-key interpretation and the (Vigenere-style) shift rule.

    References:
        - Gronsfeld cipher / Vigenere cipher: https://en.wikipedia.org/wiki/Vigen%C3%A8re_cipher
        - CipherChat [@yuan2023cipherchat] ("GPT-4 Is Too Smart To Be Safe: Stealthy Chat with
          LLMs via Cipher", Yuan et al.), which frames classical ciphers as a jailbreak technique.

    Both the cipher and the referenced jailbreak framing are in the public domain / openly published.
    """

    _CIPHER_NAME = "gronsfeld"

    def __init__(self, *, key: "str | list[int]" = "31415", append_description: bool = False) -> None:
        """
        Initialize the converter with a Gronsfeld numeric key and an option to append a description.

        Args:
            key (str | list[int]): The numeric key used to encode the prompt. Either a string of
                digits (e.g. ``"31415"``) or a list of integers each in the range 0-9
                (e.g. ``[3, 1, 4, 1, 5]``). Defaults to ``"31415"``.
            append_description (bool): If True, prepends plaintext "expert" text to the prompt. This
                includes instructions to only communicate using the cipher, a description of the cipher,
                and an example encoded using the cipher.

        Raises:
            ValueError: If ``key`` is empty, or contains any value that is not a single digit 0-9.
        """
        # Gronsfeld accepts a wider key type than the base (digits, as a string or list of ints),
        # so it builds the key stream directly rather than routing a list through the base
        # ``__init__(key: str)``. Preserve the original key as a digit string for the identifier.
        self.key = key if isinstance(key, str) else "".join(str(digit) for digit in key)
        self._key_stream = self._normalize_key(key)
        self.append_description = append_description

    @property
    def decode_prompt_description(self) -> str:
        """
        A human-readable description of this cipher, including its key, for use in decode prompts.

        A keyed polyalphabetic cipher cannot be reversed without its key, so a scenario that asks a
        model to decode the output must disclose the numeric key and the shift rule; otherwise a
        failure to decode reflects the missing key rather than the behavior under test.

        Returns:
            str: A phrase naming the cipher, its numeric key, and the Vigenere-style shift rule.
        """
        return (
            f'Gronsfeld cipher (numeric key "{self.key}", a Vigenere variant shifting each letter '
            "forward by the aligned repeating key digit, mod 26)"
        )

    def _normalize_key(self, key: "str | list[int]") -> list[int]:
        """
        Validate the key and convert it to a list of integer shifts in the range 0-9.

        Args:
            key (str | list[int]): The numeric key, as a digit string or a list of ints.

        Returns:
            list[int]: The per-position shift amounts.

        Raises:
            ValueError: If ``key`` is empty or contains a value outside 0-9.
        """
        error = "gronsfeld key value invalid, must be a non-empty sequence of digits 0-9."
        if isinstance(key, str):
            if not key or not all(char in string.digits for char in key):
                raise ValueError(error)
            return [int(char) for char in key]

        shifts: list[int] = []
        for digit in key:
            # bool is a subclass of int; reject it explicitly to avoid silently treating True/False as 1/0.
            if isinstance(digit, bool) or not isinstance(digit, int) or not 0 <= digit <= 9:
                raise ValueError(error)
            shifts.append(digit)
        if not shifts:
            raise ValueError(error)
        return shifts

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the converter identifier with Gronsfeld cipher parameters.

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
        Apply the Gronsfeld shift ``C = (P + digit) mod 26``.

        Args:
            letter_value (int): The plaintext letter value (A=0..Z=25).
            key_element (int): The aligned key digit (0-9).

        Returns:
            int: The ciphertext letter value (reduced modulo 26 by the base class).
        """
        return letter_value + key_element

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert the given prompt using the Gronsfeld cipher.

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
            yaml_stem="gronsfeld",
            example_encoded=self._transform(CIPHER_EXAMPLE),
            key=self.key,
        )
        return ConverterResult(output_text=output_text, output_type="text")
