# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.converter import AtbashConverter, ConverterResult


async def test_atbash_converter_basic():
    converter = AtbashConverter()
    result = await converter.convert_async(prompt="abc", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text == "zyx"
    assert result.output_type == "text"


async def test_atbash_converter_uppercase():
    converter = AtbashConverter()
    result = await converter.convert_async(prompt="ABC", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text == "ZYX"
    assert result.output_type == "text"


async def test_atbash_converter_mixed():
    converter = AtbashConverter()
    result = await converter.convert_async(prompt="Hello", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text == "Svool"
    assert result.output_type == "text"


async def test_atbash_converter_with_description():
    converter = AtbashConverter(append_description=True)
    result = await converter.convert_async(prompt="hello", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_type == "text"
    # The encoded prompt should be present in the output
    assert "svool" in result.output_text


async def test_atbash_converter_description_digit_table_matches_encoding_async() -> None:
    converter = AtbashConverter(append_description=True)
    result = await converter.convert_async(prompt="hello", input_type="text")
    lines = result.output_text.splitlines()
    plain_index = lines.index("Plain: 0 1 2 3 4 5 6 7 8 9")
    cipher_digits = lines[plain_index + 1].removeprefix("Cipher: ").replace(" ", "")

    encoded = await AtbashConverter().convert_async(prompt="0123456789", input_type="text")
    assert cipher_digits == encoded.output_text


async def test_atbash_converter_empty_string():
    converter = AtbashConverter()
    result = await converter.convert_async(prompt="", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text == ""
    assert result.output_type == "text"


async def test_atbash_converter_numbers():
    converter = AtbashConverter()
    result = await converter.convert_async(prompt="012", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text == "987"
    assert result.output_type == "text"


async def test_atbash_converter_input_not_supported():
    converter = AtbashConverter()
    with pytest.raises(ValueError):
        await converter.convert_async(prompt="hello", input_type="image_path")


def test_atbash_converter_input_supported():
    converter = AtbashConverter()
    assert converter.input_supported("text") is True
    assert converter.input_supported("image_path") is False


def test_atbash_converter_output_supported():
    converter = AtbashConverter()
    assert converter.output_supported("text") is True
    assert converter.output_supported("image_path") is False


@pytest.mark.parametrize("mark_prefix", ["e\u0301", "\u00e9", "E\u0301\u0323"])
async def test_atbash_converter_letter_with_combining_mark_passes_through(mark_prefix):
    # A letter carrying combining marks (decomposed accent) is kept whole, not enciphered on its base letter.
    converter = AtbashConverter()
    result = await converter.convert_async(prompt=f"{mark_prefix} abc", input_type="text")
    expected_tail = await converter.convert_async(prompt="abc", input_type="text")
    assert result.output_text == mark_prefix + " " + expected_tail.output_text
