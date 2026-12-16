# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.converter import RunicConverter


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("abc", "ᚨᛒᚲ"),
        # Runes have no case, so upper and lower case encode the same way.
        ("Hello", "ᚺᛖᛚᛚᛟ"),
        # Letters that share a rune encode identically.
        ("ckq vw xz iy", "ᚲᚲᚲ ᚹᚹ ᛉᛉ ᛁᛁ"),
        # Characters that are not letters pass through.
        ("a1, b!", "ᚨ1, ᛒ!"),
        ("", ""),
    ],
)
async def test_runic_converts(prompt, expected):
    result = await RunicConverter().convert_async(prompt=prompt)
    assert result.output_text == expected
    assert result.output_type == "text"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("cocaine", "kokaine"),
        ("javascript", "jawaskript"),
        ("Quiz XY", "Kuiz ZI"),
        # A letter with a combining mark is kept whole by the converter, so it is not read as a rune.
        ("cc\u0301 yv\u0301", "kc\u0301 iv\u0301"),
        # Letters with their own rune are unchanged.
        ("hello", "hello"),
    ],
)
def test_runic_to_ascii_equivalent_reads_each_rune_by_its_standard_letter(text, expected):
    assert RunicConverter.to_ascii_equivalent(text=text) == expected


async def test_runic_reading_encodes_like_the_original():
    # The standard reading must encode to the same runes, so it is a correct decode of the output.
    converter = RunicConverter()
    text = "Cocaine, javascript and xyz"
    original = await converter.convert_async(prompt=text)
    reading = await converter.convert_async(prompt=RunicConverter.to_ascii_equivalent(text=text))
    assert reading.output_text == original.output_text


async def test_runic_rejects_unsupported_input_type():
    with pytest.raises(ValueError):
        await RunicConverter().convert_async(prompt="hello", input_type="image_path")


@pytest.mark.parametrize("text", ["café", "café"])
async def test_runic_keeps_a_letter_with_a_combining_mark_whole(text):
    # Decomposed and precomposed accents give the same runes, with the accented letter kept as written.
    result = await RunicConverter().convert_async(prompt=text)
    assert result.output_text == "ᚲᚨᚠ" + text[3:]
