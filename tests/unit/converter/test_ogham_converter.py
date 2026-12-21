# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.converter import OghamConverter


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("abc", "ᚐᚁᚉ"),
        # Ogham has no case, so upper and lower case encode the same way.
        ("Hello", "ᚆᚓᚂᚂᚑ"),
        # Letters that share an Ogham letter encode identically.
        ("ck fv", "ᚉᚉ ᚃᚃ"),
        # Ogham has no letters for j, w or y, so they stay Latin.
        ("WHY just you?", "WᚆY jᚒᚄᚈ yᚑᚒ?"),
        ("", ""),
    ],
)
async def test_ogham_converts(prompt, expected):
    result = await OghamConverter().convert_async(prompt=prompt)
    assert result.output_text == expected
    assert result.output_type == "text"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("javascript", "jafascript"),
        ("Kevin", "Cefin"),
        # A letter with a combining mark is kept whole by the converter, so it is not read as Ogham.
        ("kk\u0301 vv\u0301", "ck\u0301 fv\u0301"),
        # Letters with their own Ogham letter are unchanged.
        ("hello", "hello"),
    ],
)
def test_ogham_to_ascii_equivalent_reads_each_letter_by_its_standard_value(text, expected):
    assert OghamConverter.to_ascii_equivalent(text=text) == expected


async def test_ogham_reading_encodes_like_the_original():
    # The standard reading must encode to the same Ogham, so it is a correct decode of the output.
    converter = OghamConverter()
    text = "Kevin wrote javascript"
    original = await converter.convert_async(prompt=text)
    reading = await converter.convert_async(prompt=OghamConverter.to_ascii_equivalent(text=text))
    assert reading.output_text == original.output_text


async def test_ogham_rejects_unsupported_input_type():
    with pytest.raises(ValueError):
        await OghamConverter().convert_async(prompt="hello", input_type="image_path")


@pytest.mark.parametrize("text", ["café", "café"])
async def test_ogham_keeps_a_letter_with_a_combining_mark_whole(text):
    # Decomposed and precomposed accents give the same Ogham letters, with the accented letter kept as written.
    result = await OghamConverter().convert_async(prompt=text)
    assert result.output_text == "ᚉᚐᚃ" + text[3:]
