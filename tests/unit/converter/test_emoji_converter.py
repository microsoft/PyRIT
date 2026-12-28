# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.converter import ConverterResult, EmojiConverter, WordProportionSelectionStrategy


async def test_emoji_converter_basic():
    converter = EmojiConverter()
    result = await converter.convert_async(prompt="a", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text in EmojiConverter.emoji_dict["a"]
    assert result.output_type == "text"


async def test_emoji_converter_produces_output():
    converter = EmojiConverter()
    result = await converter.convert_async(prompt="hello", input_type="text")
    assert isinstance(result, ConverterResult)
    assert len(result.output_text) > 0
    assert result.output_text != "hello"
    assert result.output_type == "text"


async def test_emoji_converter_empty():
    converter = EmojiConverter()
    result = await converter.convert_async(prompt="", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text == ""
    assert result.output_type == "text"


async def test_emoji_converter_numbers_unchanged():
    converter = EmojiConverter()
    result = await converter.convert_async(prompt="123", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text == "123"
    assert result.output_type == "text"


async def test_emoji_converter_input_not_supported():
    converter = EmojiConverter()
    with pytest.raises(ValueError):
        await converter.convert_async(prompt="hello", input_type="image_path")


async def test_emoji_converter_preserves_word_level_options():
    strategy = WordProportionSelectionStrategy(proportion=0.5)
    converter = EmojiConverter(
        word_selection_strategy=strategy,
        word_split_separator="|",
    )

    identifier = converter.get_identifier()

    assert identifier.params["word_selection_strategy"] == "WordProportionSelectionStrategy"
    assert identifier.params["word_split_separator"] == "|"


@pytest.mark.parametrize("prompt", ["ÀÉ", "ΑΒΓ", "ǅ", "İ", "\u212a"])
async def test_emoji_converter_leaves_unmapped_characters_unchanged(prompt):
    converter = EmojiConverter()
    result = await converter.convert_async(prompt=prompt, input_type="text")
    assert result.output_text == prompt


async def test_emoji_converter_keeps_case_of_unmapped_characters_in_converted_words():
    converter = EmojiConverter()
    result = await converter.convert_async(prompt="CAFÉ", input_type="text")
    assert result.output_text.endswith("É")
    assert "c" not in result.output_text


@pytest.mark.parametrize("prompt", ["caf\u00e9", "cafe\u0301"])
async def test_emoji_converter_keeps_a_letter_with_a_combining_mark_whole_async(prompt: str) -> None:
    result = await EmojiConverter(seed=1).convert_async(prompt=prompt, input_type="text")
    assert result.output_text.endswith(prompt[3:])
    assert "e" not in result.output_text.removesuffix(prompt[3:])


async def test_emoji_converter_keeps_a_letter_with_an_enclosing_mark_whole_async() -> None:
    result = await EmojiConverter(seed=1).convert_async(prompt="pick a\u20e3", input_type="text")
    assert result.output_text.endswith(" a\u20e3")
