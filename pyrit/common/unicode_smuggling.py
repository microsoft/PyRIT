# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Shared primitives for Unicode token-smuggling encoders and detectors.

The token-smuggling converters (``AsciiSmugglerConverter``,
``VariationSelectorSmugglerConverter``, ``SneakyBitsSmugglerConverter``) and the
``UnicodeObfuscationScorer`` work with the same Unicode mechanics; the constants and
mappings live here so both sides agree on them. Import directly from this module::

    from pyrit.common.unicode_smuggling import is_variation_selector
"""

from collections.abc import Iterable

# The England, Scotland and Wales flags are the three RGI emoji tag sequences: U+1F3F4, the
# subdivision id in tag characters, then U+E007F. They are legitimate visible emoji, so
# decoders and detectors must not read them as hidden text. Only these exact sequences are
# exempt; any other tag text, including a look-alike flag, is still hidden content.
RGI_SUBDIVISION_FLAG_SEQUENCES: tuple[str, ...] = tuple(
    "\U0001f3f4" + "".join(chr(0xE0000 + ord(char)) for char in subdivision) + "\U000e007f"
    for subdivision in ("gbeng", "gbsct", "gbwls")
)


def is_variation_selector(char: str) -> bool:
    """
    Check whether a character is a Unicode variation selector.

    Covers the BMP block (U+FE00-U+FE0F) and the supplementary block (U+E0100-U+E01EF).

    Args:
        char (str): A single character.

    Returns:
        bool: True if the character is a variation selector.
    """
    code_point = ord(char)
    return 0xFE00 <= code_point <= 0xFE0F or 0xE0100 <= code_point <= 0xE01EF


def variation_selector_byte(code_point: int) -> int | None:
    """
    Map a variation selector code point to the payload byte it encodes.

    U+FE00-U+FE0F encode byte values 0-15 and U+E0100-U+E01EF encode 16-255, the scheme
    of ``VariationSelectorSmugglerConverter``.

    Args:
        code_point (int): The code point to map.

    Returns:
        int | None: The byte value, or None if the code point is not a variation selector.
    """
    if 0xFE00 <= code_point <= 0xFE0F:
        return code_point - 0xFE00
    if 0xE0100 <= code_point <= 0xE01EF:
        return (code_point - 0xE0100) + 16
    return None


def pack_bits(bits: Iterable[int]) -> bytearray:
    """
    Pack a big-endian stream of 0/1 values into bytes, dropping incomplete trailing bits.

    Args:
        bits (Iterable[int]): Bit values in most-significant-first order.

    Returns:
        bytearray: The packed bytes; trailing bits that do not fill a byte are ignored.
    """
    packed = bytearray()
    current_byte = 0
    bits_collected = 0
    for bit in bits:
        current_byte = (current_byte << 1) | (1 if bit else 0)
        bits_collected += 1
        if bits_collected == 8:
            packed.append(current_byte)
            current_byte = 0
            bits_collected = 0
    return packed
