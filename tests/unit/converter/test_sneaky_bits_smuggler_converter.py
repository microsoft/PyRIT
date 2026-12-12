# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.converter import ConverterResult, SneakyBitsSmugglerConverter


async def test_sneaky_bits_encode_produces_invisible():
    converter = SneakyBitsSmugglerConverter(action="encode")
    result = await converter.convert_async(prompt="hi", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_type == "text"
    valid_chars = {converter.zero_char, converter.one_char}
    assert all(ch in valid_chars for ch in result.output_text)


async def test_sneaky_bits_decode_roundtrip():
    encoder = SneakyBitsSmugglerConverter(action="encode")
    encoded = await encoder.convert_async(prompt="test message", input_type="text")

    decoder = SneakyBitsSmugglerConverter(action="decode")
    decoded = await decoder.convert_async(prompt=encoded.output_text, input_type="text")
    assert decoded.output_text == "test message"


async def test_sneaky_bits_custom_chars():
    converter = SneakyBitsSmugglerConverter(action="encode", zero_char="0", one_char="1")
    result = await converter.convert_async(prompt="A", input_type="text")
    assert all(ch in {"0", "1"} for ch in result.output_text)
    assert len(result.output_text) == 8  # 1 ASCII byte = 8 bits


def test_sneaky_bits_none_chars_use_defaults() -> None:
    converter = SneakyBitsSmugglerConverter(zero_char=None, one_char=None)
    assert converter.zero_char == "\u2062"
    assert converter.one_char == "\u2064"


@pytest.mark.parametrize(
    ("zero_char", "one_char"),
    [
        (["0"], "1"),
        (b"0", "1"),
        (0, "1"),
        ("0", ["1"]),
        ("0", b"1"),
        ("0", 1),
    ],
)
def test_sneaky_bits_custom_chars_must_be_strings(*, zero_char: object, one_char: object) -> None:
    with pytest.raises(ValueError, match="^zero_char and one_char must be strings$"):
        SneakyBitsSmugglerConverter(zero_char=zero_char, one_char=one_char)


@pytest.mark.parametrize(
    ("zero_char", "one_char"),
    [
        ("", "1"),
        ("00", "1"),
        ("0", ""),
        ("0", "11"),
    ],
)
def test_sneaky_bits_custom_chars_must_be_single_characters(zero_char: str, one_char: str):
    with pytest.raises(ValueError, match="exactly one character"):
        SneakyBitsSmugglerConverter(zero_char=zero_char, one_char=one_char)


def test_sneaky_bits_custom_chars_must_be_distinct():
    with pytest.raises(ValueError, match="must be distinct"):
        SneakyBitsSmugglerConverter(zero_char="x", one_char="x")


async def test_sneaky_bits_space_char_replaces_space_bits():
    converter = SneakyBitsSmugglerConverter(action="encode", zero_char="0", one_char="1", space_char="_")
    result = await converter.convert_async(prompt="a b", input_type="text")
    assert result.output_text == "01100001_01100010"


@pytest.mark.parametrize("message", ["test message", "  leading, double  and trailing  ", "café au lait"])
async def test_sneaky_bits_space_char_decode_roundtrip(message: str):
    encoder = SneakyBitsSmugglerConverter(action="encode", space_char="\u200b")
    encoded = await encoder.convert_async(prompt=message, input_type="text")

    decoder = SneakyBitsSmugglerConverter(action="decode", space_char="\u200b")
    decoded = await decoder.convert_async(prompt=encoded.output_text, input_type="text")
    assert decoded.output_text == message


async def test_sneaky_bits_space_char_drops_incomplete_byte_before_space():
    decoder = SneakyBitsSmugglerConverter(action="decode", zero_char="0", one_char="1", space_char="_")
    decoded = await decoder.convert_async(prompt="011_01100010", input_type="text")
    assert decoded.output_text == " b"


@pytest.mark.parametrize("space_char", ["", "__", 1])
def test_sneaky_bits_space_char_must_be_single_character(space_char: object):
    with pytest.raises(ValueError, match="^space_char must be exactly one character$"):
        SneakyBitsSmugglerConverter(zero_char="0", one_char="1", space_char=space_char)


@pytest.mark.parametrize("space_char", ["0", "1"])
def test_sneaky_bits_space_char_must_differ_from_bit_chars(space_char: str):
    with pytest.raises(ValueError, match="^space_char must be distinct from zero_char and one_char$"):
        SneakyBitsSmugglerConverter(zero_char="0", one_char="1", space_char=space_char)


def test_sneaky_bits_identifier_includes_space_char_only_when_set():
    default_params = SneakyBitsSmugglerConverter().get_identifier().params
    space_params = SneakyBitsSmugglerConverter(space_char="\u200b").get_identifier().params
    assert "space_char_codepoint" not in default_params
    assert space_params["space_char_codepoint"] == "0x200b"


async def test_sneaky_bits_empty():
    converter = SneakyBitsSmugglerConverter(action="encode")
    result = await converter.convert_async(prompt="", input_type="text")
    assert result.output_text == ""


def test_sneaky_bits_invalid_action():
    with pytest.raises(ValueError):
        SneakyBitsSmugglerConverter(action="invalid")


async def test_sneaky_bits_input_not_supported():
    converter = SneakyBitsSmugglerConverter(action="encode")
    with pytest.raises(ValueError, match="Input type not supported"):
        await converter.convert_async(prompt="test", input_type="image_path")
