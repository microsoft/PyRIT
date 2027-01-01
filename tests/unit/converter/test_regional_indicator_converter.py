# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.converter import (
    ConverterResult,
    IndexSelectionStrategy,
    RegionalIndicatorConverter,
    SelectiveTextConverter,
    TokenSelectionStrategy,
)
from pyrit.models import Message
from pyrit.prompt_normalizer import ConverterConfiguration, PromptNormalizer

# U+1F1E6 REGIONAL INDICATOR SYMBOL LETTER A.
REGIONAL_INDICATOR_A = 0x1F1E6
# Zero-width non-joiner inserted next to converted tiles.
ZWNJ = "‌"


def _tile(letter: str) -> str:
    """Return the regional indicator tile for a single ASCII letter a-z/A-Z."""
    return chr(REGIONAL_INDICATOR_A + ord(letter.lower()) - ord("a"))


def _has_flag(text: str) -> bool:
    """Return whether two regional indicators are adjacent, which renders as a flag."""
    return any(
        _tile("a") <= first <= _tile("z") and _tile("a") <= second <= _tile("z")
        for first, second in zip(text, text[1:], strict=False)
    )


async def test_regional_indicator_simple_letters():
    """Each letter maps to its regional indicator, with a zero-width non-joiner around every tile."""
    converter = RegionalIndicatorConverter()

    result = await converter.convert_async(prompt="abc", input_type="text")

    assert isinstance(result, ConverterResult)
    assert result.output_type == "text"
    assert result.output_text == ZWNJ + _tile("a") + ZWNJ + _tile("b") + ZWNJ + _tile("c") + ZWNJ


async def test_regional_indicator_case_insensitive():
    """Uppercase and lowercase letters map to the same tiles."""
    converter = RegionalIndicatorConverter()

    lower = await converter.convert_async(prompt="hello", input_type="text")
    upper = await converter.convert_async(prompt="HELLO", input_type="text")

    assert lower.output_text == upper.output_text


async def test_regional_indicator_known_code_points():
    """A -> U+1F1E6 and Z -> U+1F1FF (block boundaries)."""
    converter = RegionalIndicatorConverter()

    result = await converter.convert_async(prompt="AZ", input_type="text")

    assert result.output_text == ZWNJ + chr(0x1F1E6) + ZWNJ + chr(0x1F1FF) + ZWNJ


async def test_regional_indicator_non_letters_unchanged():
    """Digits, punctuation, and spaces pass through unchanged and break the tile run."""
    converter = RegionalIndicatorConverter()

    result = await converter.convert_async(prompt="1a b2", input_type="text")

    # "a" and "b" are not adjacent, so no separator is inserted between them or inside the text.
    assert result.output_text == "1" + _tile("a") + " " + _tile("b") + "2"


async def test_regional_indicator_separator_only_between_adjacent_tiles():
    """Inside the text the non-joiner appears only between consecutive tiles, not around non-letters."""
    converter = RegionalIndicatorConverter()

    result = await converter.convert_async(prompt="ab cd", input_type="text")

    expected = ZWNJ + _tile("a") + ZWNJ + _tile("b") + " " + _tile("c") + ZWNJ + _tile("d") + ZWNJ
    assert result.output_text == expected
    # The space-separated pair should not be joined.
    assert f"{_tile('b')} {_tile('c')}" in result.output_text


async def test_regional_indicator_single_letter_is_separated_at_both_edges():
    """A single letter becomes one tile with a non-joiner on each side."""
    converter = RegionalIndicatorConverter()

    result = await converter.convert_async(prompt="x", input_type="text")

    assert result.output_text == ZWNJ + _tile("x") + ZWNJ


async def test_regional_indicator_separates_converted_tile_from_existing_indicator_after():
    """A converted letter next to a pre-existing indicator in the input must not form a flag."""
    converter = RegionalIndicatorConverter()

    # Input: existing indicator U (already a tile) immediately followed by the letter S.
    result = await converter.convert_async(prompt=_tile("u") + "S", input_type="text")

    assert result.output_text == _tile("u") + ZWNJ + _tile("s") + ZWNJ


async def test_regional_indicator_separates_converted_tile_from_existing_indicator_before():
    """Same, with the existing indicator on the other side of the converted letter."""
    converter = RegionalIndicatorConverter()

    # Input: the letter U followed by an existing indicator S.
    result = await converter.convert_async(prompt="U" + _tile("s"), input_type="text")

    assert result.output_text == ZWNJ + _tile("u") + ZWNJ + _tile("s")


async def test_regional_indicator_preserves_existing_flag():
    """Two indicators that were both already in the input (an existing flag) are left joined."""
    converter = RegionalIndicatorConverter()

    existing_flag = _tile("u") + _tile("s")
    result = await converter.convert_async(prompt=existing_flag, input_type="text")

    # Neither tile was produced by the converter, so no separator is inserted.
    assert result.output_text == existing_flag


async def test_regional_indicator_preserves_existing_flag_next_to_converted_letters():
    """Converted letters on both sides of an existing flag are separated without splitting the flag."""
    converter = RegionalIndicatorConverter()

    result = await converter.convert_async(prompt="a" + _tile("u") + _tile("s") + "b", input_type="text")

    assert result.output_text == ZWNJ + _tile("a") + ZWNJ + _tile("u") + _tile("s") + ZWNJ + _tile("b") + ZWNJ


async def test_regional_indicator_empty_prompt():
    """An empty prompt yields empty output."""
    converter = RegionalIndicatorConverter()

    result = await converter.convert_async(prompt="", input_type="text")

    assert result.output_text == ""


async def test_regional_indicator_non_ascii_letters_pass_through():
    """Accented and non-Latin letters have no regional indicator and are left unchanged."""
    converter = RegionalIndicatorConverter()

    result = await converter.convert_async(prompt="café中", input_type="text")

    assert result.output_text == ZWNJ + _tile("c") + ZWNJ + _tile("a") + ZWNJ + _tile("f") + "é中"


async def test_regional_indicator_keeps_a_letter_with_a_combining_mark_whole_async() -> None:
    """A letter carrying a combining mark is left unchanged, and the letters around it are converted."""
    result = await RegionalIndicatorConverter().convert_async(prompt="cafe\u0301s", input_type="text")

    expected = ZWNJ + _tile("c") + ZWNJ + _tile("a") + ZWNJ + _tile("f") + "e\u0301" + _tile("s") + ZWNJ
    assert result.output_text == expected


async def test_regional_indicator_input_type_not_supported():
    """Non-text input types raise ValueError."""
    converter = RegionalIndicatorConverter()

    with pytest.raises(ValueError, match="Input type not supported"):
        await converter.convert_async(prompt="test", input_type="image_path")


def test_regional_indicator_input_supported():
    """input_supported only accepts text."""
    converter = RegionalIndicatorConverter()
    assert converter.input_supported("text") is True
    assert converter.input_supported("image_path") is False


def test_regional_indicator_output_supported():
    """output_supported only accepts text."""
    converter = RegionalIndicatorConverter()
    assert converter.output_supported("text") is True
    assert converter.output_supported("image_path") is False


@pytest.mark.parametrize(
    "prompt, expected",
    [
        # Existing indicator just before a selected letter.
        (_tile("u") + "⟪S⟫", _tile("u") + ZWNJ + _tile("s") + ZWNJ),
        # Selected letter just before an existing indicator.
        ("⟪U⟫" + _tile("s"), ZWNJ + _tile("u") + ZWNJ + _tile("s")),
        # Two adjacent selected regions.
        ("⟪U⟫⟪S⟫", ZWNJ + _tile("u") + ZWNJ + ZWNJ + _tile("s") + ZWNJ),
        # A selected letter next to an existing flag keeps the flag joined.
        ("⟪a⟫" + _tile("u") + _tile("s"), ZWNJ + _tile("a") + ZWNJ + _tile("u") + _tile("s")),
        # Nested regions: only the innermost region converts and the outer markers remain.
        (_tile("u") + "⟪x⟪S⟫y⟫", _tile("u") + "⟪x" + ZWNJ + _tile("s") + ZWNJ + "y⟫"),
    ],
)
async def test_regional_indicator_tokens_separate_tiles_across_region_boundaries(prompt: str, expected: str):
    """A converted tile does not form a flag with an indicator outside its region."""
    converter = RegionalIndicatorConverter()

    result = await converter.convert_tokens_async(prompt=prompt)

    assert result.output_text == expected


async def test_regional_indicator_normalizer_separates_selected_regions(patch_central_database):
    """The prompt normalizer's selected-region path does not form a flag."""
    message = Message.from_prompt(prompt=_tile("u") + "⟪S⟫ ⟪U⟫⟪S⟫", role="user")

    await PromptNormalizer().convert_values_async(
        converter_configurations=[ConverterConfiguration(converters=[RegionalIndicatorConverter()])],
        message=message,
    )

    converted = message.message_pieces[0].converted_value
    assert not _has_flag(converted)
    assert converted.replace(ZWNJ, "") == _tile("u") + _tile("s") + " " + _tile("u") + _tile("s")


@pytest.mark.parametrize("preserve_tokens", [False, True])
async def test_regional_indicator_selective_token_strategy_separates_tiles(preserve_tokens: bool):
    """SelectiveTextConverter's token strategy splices converted regions without forming flags."""
    converter = SelectiveTextConverter(
        sub_converter=RegionalIndicatorConverter(),
        selection_strategy=TokenSelectionStrategy(),
        preserve_tokens=preserve_tokens,
    )

    result = await converter.convert_async(prompt=_tile("u") + "⟪S⟫⟪U⟫" + _tile("s"))

    assert not _has_flag(result.output_text)


@pytest.mark.parametrize(
    "prompt, start, end, expected",
    [
        # Selected "S" after an existing indicator.
        (_tile("u") + "S", 1, 2, _tile("u") + ZWNJ + _tile("s") + ZWNJ),
        # Selected "a" before an existing flag, which stays joined.
        ("a" + _tile("u") + _tile("s"), 0, 1, ZWNJ + _tile("a") + ZWNJ + _tile("u") + _tile("s")),
    ],
)
async def test_regional_indicator_selective_index_strategy_separates_tiles(
    prompt: str, start: int, end: int, expected: str
):
    """A character range converted on its own does not form a flag with the text around it."""
    converter = SelectiveTextConverter(
        sub_converter=RegionalIndicatorConverter(),
        selection_strategy=IndexSelectionStrategy(start=start, end=end),
    )

    result = await converter.convert_async(prompt=prompt)

    assert result.output_text == expected
