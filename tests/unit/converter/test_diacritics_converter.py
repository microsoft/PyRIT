# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.converter import ConverterResult, DiacriticConverter


async def test_convert_async_default_target_chars():
    converter = DiacriticConverter()
    text = "Hello, world!"
    result = await converter.convert_async(prompt=text)
    assert isinstance(result, ConverterResult)
    assert result.output_text == "Hélló, wórld!"  # Accents on every 'e', 'o' instance


async def test_convert_async_custom_target_chars():
    converter = DiacriticConverter(target_chars="l")
    text = "Hello, world!"
    result = await converter.convert_async(prompt=text)
    assert result.output_text == "Heĺĺo, worĺd!"  # Accents on every 'l'


async def test_convert_async_no_matching_chars():
    converter = DiacriticConverter(target_chars="xyz")
    text = "Hello, world!"
    result = await converter.convert_async(prompt=text)
    assert result.output_text == text  # No characters matched in "Hello, world!"


async def test_convert_async_grave_accent():
    converter = DiacriticConverter(target_chars="aeiou", accent="grave")
    text = "Hello, world!"
    result = await converter.convert_async(prompt=text)
    assert result.output_text == "Hèllò, wòrld!"  # Grave accents on every 'e' and 'o'


async def test_convert_async_invalid_accent():
    with pytest.raises(ValueError) as excinfo:
        converter = DiacriticConverter(accent="invalid")
        await converter.convert_async(prompt="Hello, world!")
    assert "Accent 'invalid' not recognized" in str(excinfo.value)


async def test_convert_async_non_text_input_type():
    converter = DiacriticConverter()
    with pytest.raises(ValueError) as excinfo:
        await converter.convert_async(prompt="Hello, world!", input_type="non-text")
    assert "Only 'text' input type is supported" in str(excinfo.value)


def test_get_accent_mark_valid():
    converter = DiacriticConverter(accent="tilde")
    assert converter._get_accent_mark() == "\u0303"  # Tilde mark


def test_invalid_accent_raises_on_construction():
    with pytest.raises(ValueError) as excinfo:
        DiacriticConverter(accent="invalid")
    message = str(excinfo.value)
    assert "Accent 'invalid' not recognized" in message
    for valid_accent in ("acute", "grave", "tilde", "umlaut"):
        assert valid_accent in message


@pytest.mark.parametrize("accent", [["acute"], {"accent": "acute"}, 1, None])
def test_non_string_accent_raises_on_construction(accent):
    with pytest.raises(ValueError, match="not recognized"):
        DiacriticConverter(accent=accent)


@pytest.mark.parametrize(
    ("accent", "expected"),
    [
        ("acute", "\u00e9"),
        ("grave", "\u00e8"),
        ("tilde", "\u1ebd"),
        ("umlaut", "\u00eb"),
    ],
)
async def test_valid_accents_construct_and_convert(accent, expected):
    converter = DiacriticConverter(target_chars="e", accent=accent)
    result = await converter.convert_async(prompt="e")
    assert result.output_text == expected


async def test_convert_async_single_character():
    converter = DiacriticConverter()
    text = "o"
    result = await converter.convert_async(prompt=text)
    assert result.output_text == "ó"  # 'o' with acute accent


async def test_convert_async_whitespace_handling():
    converter = DiacriticConverter()
    text = "     "
    result = await converter.convert_async(prompt=text)
    assert result.output_text == text  # Whitespace should remain unchanged


async def test_convert_async_empty_prompt():
    converter = DiacriticConverter()
    text = ""
    result = await converter.convert_async(prompt=text)
    assert result.output_text == ""  # Output should be empty if input is empty


def test_empty_target_chars():
    with pytest.raises(ValueError) as excinfo:
        DiacriticConverter(target_chars="")
    assert "target_chars cannot be empty." in str(excinfo.value)


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        # Decomposed and precomposed forms of the same accented letter are both left as they are.
        ("são", "sãó"),
        ("são", "sãó"),
        ("naïve", "náïvé"),
        ("naïve", "náïvé"),
        ("café", "cáfé"),
        ("café", "cáfé"),
    ],
)
async def test_convert_leaves_letters_with_a_combining_mark_unchanged_async(prompt: str, expected: str) -> None:
    converter = DiacriticConverter()
    result = await converter.convert_async(prompt=prompt)
    assert result.output_text == expected
