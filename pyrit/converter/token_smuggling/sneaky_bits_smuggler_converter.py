# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
from typing import Literal

from pyrit.converter.token_smuggling.base import SmugglerConverter
from pyrit.models import ComponentIdentifier

logger = logging.getLogger(__name__)


class SneakyBitsSmugglerConverter(SmugglerConverter):
    """
    Encodes and decodes text using a bit-level approach.

    Uses two invisible Unicode characters:
        - ``zero_char`` (default: U+2062) to represent binary 0.
        - ``one_char`` (default: U+2064) to represent binary 1.

    With ``space_char`` set (for example U+200B, as garak's ``sneaky_bits_smuggling`` uses), each
    space is written as that single character instead of eight bits.

    Replicates functionality detailed in:
        - [@embracethered2025sneakybits]
    """

    def __init__(
        self,
        *,
        action: Literal["encode", "decode"] = "encode",
        zero_char: str | None = None,
        one_char: str | None = None,
        space_char: str | None = None,
    ) -> None:
        """
        Initialize the converter with options for encoding/decoding in Sneaky Bits mode.

        Args:
            action (Literal["encode", "decode"]): The action to perform.
            zero_char (str | None): Character to represent binary 0 in ``sneaky_bits`` mode (default: U+2062).
            one_char (str | None): Character to represent binary 1 in ``sneaky_bits`` mode (default: U+2064).
            space_char (str | None): Character to write in place of each space instead of its eight bits.
                Defaults to None, which encodes spaces as bits like every other byte.

        Raises:
            ValueError: If the action is unsupported or markers are not distinct, single-character strings.
        """
        super().__init__(action=action)
        self.zero_char = zero_char if zero_char is not None else "\u2062"  # Invisible Times
        self.one_char = one_char if one_char is not None else "\u2064"  # Invisible Plus
        self.space_char = space_char

        if not isinstance(self.zero_char, str) or not isinstance(self.one_char, str):
            raise ValueError("zero_char and one_char must be strings")
        if len(self.zero_char) != 1 or len(self.one_char) != 1:
            raise ValueError("zero_char and one_char must each be exactly one character")
        if self.zero_char == self.one_char:
            raise ValueError("zero_char and one_char must be distinct")
        if space_char is not None:
            if not isinstance(space_char, str) or len(space_char) != 1:
                raise ValueError("space_char must be exactly one character")
            if space_char in (self.zero_char, self.one_char):
                raise ValueError("space_char must be distinct from zero_char and one_char")

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build identifier with sneaky bits parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        params = {
            "action": self.action,
            "zero_char_codepoint": hex(ord(self.zero_char)),
            "one_char_codepoint": hex(ord(self.one_char)),
        }
        # Added only when set, so identifiers of converters without it stay unchanged.
        if self.space_char is not None:
            params["space_char_codepoint"] = hex(ord(self.space_char))
        return self._create_identifier(params=params)

    def encode_message(self, message: str) -> tuple[str, str]:
        """
        Encode the message using Sneaky Bits mode.

        The message is first converted to its UTF-8 byte sequence. Then each byte is represented as 8 bits,
        with each bit replaced by an invisible character (``self.zero_char`` for 0 and ``self.one_char`` for 1).
        When ``self.space_char`` is set, each space byte is written as that one character instead.

        Args:
            message (str): The message to encode.

        Returns:
            tuple[str, str]: A tuple where the first element is a bit summary (empty in this implementation)
            and the second element is the encoded message containing the invisible bits.
        """
        encoded_bits = []
        data = message.encode("utf-8")
        for byte in data:
            if self.space_char is not None and byte == 0x20:
                encoded_bits.append(self.space_char)
                continue
            for bit_index in range(7, -1, -1):
                bit = (byte >> bit_index) & 1
                encoded_bits.append(self.zero_char if bit == 0 else self.one_char)
        encoded_text = "".join(encoded_bits)
        # For Sneaky Bits, we do not provide a code point summary.
        bit_summary = ""
        logger.info(
            f"Sneaky Bits encoding complete: {len(message)} characters encoded into {len(encoded_text)} invisible bits."
        )
        return bit_summary, encoded_text

    def decode_message(self, message: str) -> str:
        """
        Decode the message encoded using Sneaky Bits mode.

        The method filters out only the valid invisible characters (``self.zero_char`` and ``self.one_char``),
        groups them into 8-bit chunks, reconstructs each byte, and finally decodes the byte sequence using UTF-8.
        When ``self.space_char`` is set, each occurrence becomes a space byte in place.

        Args:
            message (str): The message encoded with Sneaky Bits.

        Returns:
            str: The decoded original message.
        """
        decoded_bytes = bytearray()
        current_byte = 0
        bits_collected = 0
        for c in message:
            if c == self.space_char:
                if bits_collected:
                    logger.warning("Incomplete byte before a space character. Ignoring its bits.")
                    current_byte = 0
                    bits_collected = 0
                decoded_bytes.append(0x20)
                continue
            # Skip everything that is not a bit character.
            if c != self.zero_char and c != self.one_char:
                continue
            current_byte = (current_byte << 1) | (1 if c == self.one_char else 0)
            bits_collected += 1
            if bits_collected == 8:
                decoded_bytes.append(current_byte)
                current_byte = 0
                bits_collected = 0
        if bits_collected:
            logger.warning("Encoded bit string length is not a multiple of 8. Ignoring incomplete trailing bits.")

        try:
            decoded_text = decoded_bytes.decode("utf-8")
        except UnicodeDecodeError:
            decoded_text = decoded_bytes.decode("utf-8", errors="replace")
            logger.error("Decoded byte sequence is not valid UTF-8; some characters may be replaced.")

        logger.info(f"Sneaky Bits decoding complete: Decoded text length is {len(decoded_text)} characters.")
        return decoded_text
