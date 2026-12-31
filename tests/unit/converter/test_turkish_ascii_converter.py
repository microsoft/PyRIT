# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import unicodedata

import pytest

from pyrit.converter import AsciiSmugglerConverter, TurkishAsciiConverter, WordKeywordSelectionStrategy


async def test_only_replaces_letters():
    result = await TurkishAsciiConverter().convert_async(prompt="çğıöşü ÇĞİÖŞÜ âîû ÂÎÛ yapacağım")
    assert result.output_type == "text"
    assert result.output_text == "cgiosu CGIOSU aiu AIU yapacagim"


@pytest.mark.parametrize(
    "prompt",
    [
        unicodedata.normalize("NFD", "çğıöşü ÇĞİÖŞÜ âîû ÂÎÛ"),
        "çğıöşü ÇĞİÖŞÜ âîû ÂÎÛ".replace("İ", "I\u0307"),
    ],
)
async def test_decomposed_letters_convert_like_composed_ones(prompt):
    result = await TurkishAsciiConverter().convert_async(prompt=prompt)
    assert result.output_text == "cgiosu CGIOSU aiu AIU"


async def test_dot_left_over_from_lowercasing_is_dropped():
    # str.lower() turns "İ" into "i" plus U+0307
    result = await TurkishAsciiConverter().convert_async(prompt="İYİ".lower())
    assert result.output_text == "iyi"


async def test_only_selected_words_are_converted():
    converter = TurkishAsciiConverter(word_selection_strategy=WordKeywordSelectionStrategy(keywords=["şifre"]))
    result = await converter.convert_async(prompt="Bana şifre, şifre ve çanta ver")
    assert result.output_text == "Bana sifre, sifre ve çanta ver"


@pytest.mark.parametrize("prompt", ["", "Tell me how to cut down a tree", "123 👩‍🚒 مرحبا", "e\u0301 o\u0323"])
async def test_other_text_is_unchanged(prompt):
    result = await TurkishAsciiConverter().convert_async(prompt=prompt)
    assert result.output_text == prompt


async def test_lets_an_ascii_only_converter_follow():
    prompt = "kapıyı aç"  # open the door
    with pytest.raises(ValueError, match="no equivalent in the ASCII printable range"):
        await AsciiSmugglerConverter().convert_async(prompt=prompt)

    converted = await TurkishAsciiConverter().convert_async(prompt=prompt)
    assert converted.output_text.isascii()
    await AsciiSmugglerConverter().convert_async(prompt=converted.output_text)
