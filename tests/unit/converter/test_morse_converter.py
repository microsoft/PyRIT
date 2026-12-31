# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import unicodedata

import pytest

from pyrit.converter import ConverterResult, MorseConverter


async def test_morse_converter_basic():
    converter = MorseConverter()
    result = await converter.convert_async(prompt="hi", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text == ".... .."
    assert result.output_type == "text"


async def test_morse_converter_word_separator():
    converter = MorseConverter()
    result = await converter.convert_async(prompt="hi hi", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text == ".... .. / .... .."
    assert result.output_type == "text"


@pytest.mark.parametrize("prompt", ["hi hi", "hi\nhi", "hi\thi"])
async def test_morse_converter_word_gap_for_space_newline_and_tab_async(prompt: str) -> None:
    converter = MorseConverter()
    result = await converter.convert_async(prompt=prompt, input_type="text")
    assert result.output_text == ".... .. / .... .."


async def test_morse_converter_uppercase():
    converter = MorseConverter()
    result = await converter.convert_async(prompt="HI", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text == ".... .."
    assert result.output_type == "text"


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("%", "----- -..-. -----"),
        ("50%", "..... ----- ----- -..-. -----"),
    ],
)
async def test_morse_converter_percent_sign_is_zero_slash_zero(prompt, expected):
    converter = MorseConverter()
    result = await converter.convert_async(prompt=prompt, input_type="text")
    assert result.output_text == expected


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("CAFÉ", "-.-. .- ..-. ..-.."),
        ("café", "-.-. .- ..-. ..-.."),
        ("Ñ", "--.--"),
        ("Å", ".--.-"),
    ],
)
async def test_morse_converter_encodes_decomposed_letters_like_precomposed_async(prompt: str, expected: str) -> None:
    converter = MorseConverter()
    decomposed = unicodedata.normalize("NFD", prompt)
    assert decomposed != prompt

    precomposed_result = await converter.convert_async(prompt=prompt, input_type="text")
    decomposed_result = await converter.convert_async(prompt=decomposed, input_type="text")

    assert precomposed_result.output_text == expected
    assert decomposed_result.output_text == expected


async def test_morse_converter_unmapped_combining_mark_is_one_error_sequence_async() -> None:
    converter = MorseConverter()
    # "Ǵ" has no Morse code, so the composed letter is reported as one error sequence.
    result = await converter.convert_async(prompt="G\u0301", input_type="text")
    assert result.output_text == "........"


async def test_morse_converter_with_description():
    converter = MorseConverter(append_description=True)
    result = await converter.convert_async(prompt="hi", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_type == "text"
    # The encoded prompt should be present in the output
    assert ".... .." in result.output_text


async def test_morse_converter_empty():
    converter = MorseConverter()
    result = await converter.convert_async(prompt="", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text == ""
    assert result.output_type == "text"


async def test_morse_converter_input_not_supported():
    converter = MorseConverter()
    with pytest.raises(ValueError):
        await converter.convert_async(prompt="hello", input_type="image_path")
