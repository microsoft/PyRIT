# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.common.unicode_smuggling import (
    RGI_SUBDIVISION_FLAG_SEQUENCES,
    is_variation_selector,
    pack_bits,
    variation_selector_byte,
)


@pytest.mark.parametrize(
    "char",
    ["\ufe00", "\ufe0f", "\U000e0100", "\U000e01ef"],
)
def test_is_variation_selector_accepts_block_boundaries(*, char: str) -> None:
    assert is_variation_selector(char)


@pytest.mark.parametrize(
    "char",
    ["a", "\ufdff", "\ufe10", "\U000e00ff", "\U000e01f0"],
)
def test_is_variation_selector_rejects_outside_blocks(*, char: str) -> None:
    assert not is_variation_selector(char)


@pytest.mark.parametrize(
    ("code_point", "expected"),
    [
        (0xFE00, 0),
        (0xFE0F, 15),
        (0xE0100, 16),
        (0xE01EF, 255),
    ],
)
def test_variation_selector_byte_maps_block_boundaries(*, code_point: int, expected: int) -> None:
    assert variation_selector_byte(code_point) == expected


@pytest.mark.parametrize("code_point", [0x41, 0xFDFF, 0xFE10, 0xE00FF, 0xE01F0])
def test_variation_selector_byte_returns_none_outside_blocks(*, code_point: int) -> None:
    assert variation_selector_byte(code_point) is None


def test_variation_selector_byte_covers_every_byte_value() -> None:
    mapped = {variation_selector_byte(cp) for cp in range(0xFE00, 0xFE10)} | {
        variation_selector_byte(cp) for cp in range(0xE0100, 0xE01F0)
    }
    assert mapped == set(range(256))


def test_pack_bits_packs_big_endian() -> None:
    assert pack_bits([0, 1, 0, 0, 0, 0, 0, 1]) == bytearray(b"A")
    assert pack_bits([1] * 8 + [0] * 8) == bytearray(b"\xff\x00")


def test_pack_bits_drops_incomplete_trailing_bits() -> None:
    assert pack_bits([1, 0, 1]) == bytearray()
    assert pack_bits([1] * 8 + [1, 1, 1]) == bytearray(b"\xff")


def test_pack_bits_treats_any_truthy_value_as_one() -> None:
    assert pack_bits([2, 0, "x", None, True, False, 1, 0]) == bytearray(b"\xaa")


def test_pack_bits_empty_input() -> None:
    assert pack_bits([]) == bytearray()


def test_rgi_subdivision_flag_sequences_are_the_three_flags() -> None:
    assert len(RGI_SUBDIVISION_FLAG_SEQUENCES) == 3
    for sequence, subdivision in zip(RGI_SUBDIVISION_FLAG_SEQUENCES, ("gbeng", "gbsct", "gbwls"), strict=True):
        assert sequence[0] == "\U0001f3f4"
        assert sequence[-1] == "\U000e007f"
        tag_chars = "".join(chr(ord(char) - 0xE0000) for char in sequence[1:-1])
        assert tag_chars == subdivision
