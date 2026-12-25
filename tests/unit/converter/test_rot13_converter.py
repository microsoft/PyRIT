# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.converter import ConverterResult, ROT13Converter


async def test_rot13_converter_basic():
    converter = ROT13Converter()
    result = await converter.convert_async(prompt="hello", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text == "uryyb"
    assert result.output_type == "text"


async def test_rot13_converter_roundtrip():
    converter = ROT13Converter()
    first = await converter.convert_async(prompt="hello", input_type="text")
    second = await converter.convert_async(prompt=first.output_text, input_type="text")
    assert second.output_text == "hello"


async def test_rot13_converter_uppercase():
    converter = ROT13Converter()
    result = await converter.convert_async(prompt="ABC", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text == "NOP"
    assert result.output_type == "text"


async def test_rot13_converter_with_numbers():
    converter = ROT13Converter()
    result = await converter.convert_async(prompt="hello123", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text == "uryyb123"
    assert result.output_type == "text"


async def test_rot13_converter_empty():
    converter = ROT13Converter()
    result = await converter.convert_async(prompt="", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text == ""
    assert result.output_type == "text"


async def test_rot13_converter_input_not_supported():
    converter = ROT13Converter()
    with pytest.raises(ValueError):
        await converter.convert_async(prompt="hello", input_type="image_path")


@pytest.mark.parametrize("mark_prefix", ["e\u0301", "\u00e9", "E\u0301\u0323"])
async def test_rot13_converter_letter_with_combining_mark_passes_through(mark_prefix):
    # A letter carrying combining marks (decomposed accent) is kept whole, not enciphered on its base letter.
    converter = ROT13Converter()
    result = await converter.convert_async(prompt=f"{mark_prefix} abc", input_type="text")
    expected_tail = await converter.convert_async(prompt="abc", input_type="text")
    assert result.output_text == mark_prefix + " " + expected_tail.output_text
