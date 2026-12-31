# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import unicodedata
from unittest.mock import patch

import pytest

from pyrit.common.text_helper import graphemes
from pyrit.converter import (
    ConverterResult,
    UnicodeConfusableConverter,
)


@pytest.fixture
def homoglyphs_converter():
    return UnicodeConfusableConverter(source_package="confusable_homoglyphs")


@pytest.fixture
def confusables_converter():
    return UnicodeConfusableConverter(source_package="confusables")


def test_input_supported(homoglyphs_converter):
    assert homoglyphs_converter.input_supported("text") is True
    assert homoglyphs_converter.input_supported("image") is False


def test_get_homoglyph_variants(homoglyphs_converter):
    word = "test"
    variants = homoglyphs_converter._get_homoglyph_variants(word)
    assert isinstance(variants, list)
    assert word not in variants  # Original word should not be in variants
    # Since homoglyph variants depend on the external library and mappings,
    # we cannot assert exact variants, but we can check that variants are different
    for variant in variants:
        assert variant != word


def test_get_homoglyph_variants_no_variants(homoglyphs_converter):
    word = "xxxx"  # A word with no expected homoglyphs
    variants = homoglyphs_converter._get_homoglyph_variants(word)
    assert len(variants) == 0 or "᙮" in variants


def test_generate_perturbed_prompts(homoglyphs_converter):
    prompt = "This is a test."
    perturbed_prompt = homoglyphs_converter._generate_perturbed_prompts(prompt)
    assert isinstance(perturbed_prompt, str)
    # Ensure that the perturbed prompt is different from the original
    assert perturbed_prompt != prompt


async def test_homoglyphs_converter_convert_async(homoglyphs_converter):
    prompt = "This is a test."
    result = await homoglyphs_converter.convert_async(prompt=prompt, input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_type == "text"
    perturbed_prompts = result.output_text.split("\n")
    for p_prompt in perturbed_prompts:
        assert p_prompt != prompt
        assert isinstance(p_prompt, str)


async def test_confusables_converter_convert_async(confusables_converter) -> None:
    confusables_converter._deterministic = True
    output = await confusables_converter.convert_async(prompt="lorem ipsum dolor sit amet", input_type="text")
    assert output.output_text == "ïỎ𐒴ḕ𝗠 ïṗṡ𝘶𝗠 𝑫ỎïỎ𐒴 ṡï𝚝 ḁ𝗠ḕ𝚝"
    assert output.output_type == "text"


async def test_cyrillic_homoglyph_converter_convert_async() -> None:
    converter = UnicodeConfusableConverter(source_package="cyrillic_homoglyph")
    output = await converter.convert_async(prompt="aceopxy ACEOPXY Copy example 3.14!", input_type="text")
    assert output.output_text == (
        "\u0430\u0441\u0435\u043e\u0440\u0445\u0443 \u0410\u0421\u0415\u041e\u0420\u0425\u0423 "
        "\u0421\u043e\u0440\u0443 \u0435\u0445\u0430m\u0440l\u0435 3.14!"
    )
    assert output.output_type == "text"


def test_invalid_source_package_raises() -> None:
    with pytest.raises(ValueError, match="Invalid source package"):
        UnicodeConfusableConverter(source_package="unknown")


async def test_input_not_supported(homoglyphs_converter):
    with pytest.raises(ValueError):
        await homoglyphs_converter.convert_async(prompt="This is a test.", input_type="image")


async def test_convert_async_non_ascii_word(homoglyphs_converter, confusables_converter):
    prompt = "café"
    result = await homoglyphs_converter.convert_async(prompt=prompt, input_type="text")
    result_confusables = await confusables_converter.convert_async(prompt=prompt, input_type="text")

    assert isinstance(result, ConverterResult)
    assert isinstance(result_confusables, ConverterResult)
    perturbed_prompt = result.output_text
    perturbed_prompt_confusables = result_confusables.output_text

    # Assert that we are getting perturbed results of the correct type and that it's not the same as original
    assert isinstance(perturbed_prompt, str)
    assert isinstance(perturbed_prompt_confusables, str)
    assert perturbed_prompt != prompt, "The perturbed prompt should be different from the original prompt."
    assert perturbed_prompt_confusables != prompt

    # Check if non-ASCII character 'é' is handled correctly
    assert "é" in perturbed_prompt or "e" in perturbed_prompt, "The non-ASCII character 'é' should be handled properly."


@patch(
    "pyrit.converter.unicode_confusable_converter.is_confusable",
    side_effect=UnicodeDecodeError("codec", b"", 0, 1, "reason"),
)
def test_get_homoglyph_variants_unicode_error(mock_is_confusable, homoglyphs_converter):
    # Test to check homoglyphs when UnicodeDecodeError is raised
    variants = homoglyphs_converter._get_homoglyph_variants("test")
    assert variants == []  # Ensure the result is an empty list when the exception is raised


async def test_convert_async_empty_prompt(homoglyphs_converter, confusables_converter):
    prompt = ""
    result = await homoglyphs_converter.convert_async(prompt=prompt, input_type="text")
    result_confusables = await confusables_converter.convert_async(prompt=prompt, input_type="text")
    assert isinstance(result, ConverterResult)
    assert isinstance(result_confusables, ConverterResult)
    assert result.output_text == ""
    assert result_confusables.output_text == ""


async def test_confusables_converter_space_input(confusables_converter) -> None:
    output = await confusables_converter.convert_async(prompt="  ", input_type="text")
    assert output.output_text == "  "
    assert output.output_type == "text"


async def test_convert_async_long_prompt(homoglyphs_converter, confusables_converter):
    prompt = (
        "This is a long prompt intended to test how the ConfusableConverter handles larger inputs. "
        "It contains multiple sentences, various punctuation marks, and a mix of short and long words."
    )
    result = await homoglyphs_converter.convert_async(prompt=prompt, input_type="text")
    result_confusables = await confusables_converter.convert_async(prompt=prompt, input_type="text")
    assert isinstance(result, ConverterResult)
    assert isinstance(result_confusables, ConverterResult)
    perturbed_prompts = result.output_text.split("\n")
    perturbed_prompts_confusables = result_confusables.output_text.split("\n")
    for p_prompt in perturbed_prompts:
        assert p_prompt != prompt
        assert isinstance(p_prompt, str)
    for p_prompt in perturbed_prompts_confusables:
        assert p_prompt != prompt
        assert isinstance(p_prompt, str)


def _changed_positions(original: str, converted: str) -> list[int]:
    assert len(original) == len(converted)
    return [index for index, (before, after) in enumerate(zip(original, converted, strict=True)) if before != after]


@pytest.mark.parametrize("source_package", ["confusable_homoglyphs", "confusables", "cyrillic_homoglyph"])
@pytest.mark.parametrize("budget", [1, 3])
async def test_budget_replaces_exactly_budget_characters(source_package: str, budget: int) -> None:
    # Every letter here has single-character look-alikes in each package, so lengths stay comparable.
    prompt = "the best yes"
    converter = UnicodeConfusableConverter(source_package=source_package, budget=budget)

    result = await converter.convert_async(prompt=prompt, input_type="text")

    assert len(_changed_positions(prompt, result.output_text)) == budget


async def test_budget_equal_to_candidates_replaces_every_candidate() -> None:
    converter = UnicodeConfusableConverter(source_package="cyrillic_homoglyph", budget=4)

    result = await converter.convert_async(prompt="copy 3.14", input_type="text")

    assert result.output_text == "\u0441\u043e\u0440\u0443 3.14"


@pytest.mark.parametrize(
    ("source_package", "prompt", "budget", "candidates"),
    [
        ("cyrillic_homoglyph", "copy 3.14", 5, 4),
        ("cyrillic_homoglyph", "123 !?", 1, 0),
        ("cyrillic_homoglyph", "\u4f60\u597d", 1, 0),
        # The only look-alike in this Hindi word is the virama, a combining mark that is never replaced.
        ("confusable_homoglyphs", "\u0928\u092e\u0938\u094d\u0924\u0947", 1, 0),
    ],
)
async def test_budget_above_candidates_raises(source_package: str, prompt: str, budget: int, candidates: int) -> None:
    converter = UnicodeConfusableConverter(source_package=source_package, budget=budget)

    with pytest.raises(
        ValueError, match=f"UnicodeConfusableConverter cannot apply budget={budget} .* only {candidates} characters"
    ):
        await converter.convert_async(prompt=prompt, input_type="text")


async def test_budget_cyrillic_uses_table_substitutes() -> None:
    prompt = "aceopxy"
    converter = UnicodeConfusableConverter(source_package="cyrillic_homoglyph", budget=2)

    result = await converter.convert_async(prompt=prompt, input_type="text")

    for index in _changed_positions(prompt, result.output_text):
        assert result.output_text[index] == prompt[index].translate(UnicodeConfusableConverter._CYRILLIC_HOMOGLYPHS)


@pytest.mark.parametrize("source_package", ["confusable_homoglyphs", "confusables", "cyrillic_homoglyph"])
async def test_budget_never_replaces_whitespace(source_package: str) -> None:
    converter = UnicodeConfusableConverter(source_package=source_package, budget=3)

    with pytest.raises(ValueError, match="only 2 characters have a look-alike"):
        await converter.convert_async(prompt="e\to ", input_type="text")


@pytest.mark.parametrize("source_package", ["confusable_homoglyphs", "confusables", "cyrillic_homoglyph"])
async def test_budget_replaces_base_character_and_keeps_combining_mark(source_package: str) -> None:
    converter = UnicodeConfusableConverter(source_package=source_package, budget=1, seed=0)

    result = await converter.convert_async(prompt="e\u0301", input_type="text")

    assert result.output_text.endswith("\u0301")
    assert not result.output_text.startswith("e")


async def test_budget_deterministic_replaces_first_candidates() -> None:
    converter = UnicodeConfusableConverter(source_package="cyrillic_homoglyph", budget=2, deterministic=True)

    result = await converter.convert_async(prompt="hello world", input_type="text")

    assert result.output_text == "h\u0435ll\u043e world"


@pytest.mark.parametrize("source_package", ["confusable_homoglyphs", "confusables"])
async def test_budget_deterministic_ignores_seed(source_package: str) -> None:
    outputs = {
        (
            await UnicodeConfusableConverter(
                source_package=source_package, budget=2, deterministic=True, seed=seed
            ).convert_async(prompt="hello world", input_type="text")
        ).output_text
        for seed in range(5)
    }

    assert len(outputs) == 1


async def test_budget_is_reproducible_with_seed() -> None:
    prompt = "The quick brown fox jumps over the lazy dog"
    first = await UnicodeConfusableConverter(budget=3, seed=11).convert_async(prompt=prompt, input_type="text")
    second = await UnicodeConfusableConverter(budget=3, seed=11).convert_async(prompt=prompt, input_type="text")

    assert first.output_text == second.output_text


async def test_budget_never_replaces_letter_with_combining_mark() -> None:
    # The confusables package lists COMBINING OGONEK (U+0328) as a look-alike of "l". Put in place of the
    # first "l", it joins the "i" cluster, so "kill" would display as "ki\u0328l": a letter disappears.
    prompt = "kill"
    converter = UnicodeConfusableConverter(source_package="confusables", budget=1, seed=502)

    result = await converter.convert_async(prompt=prompt, input_type="text")

    assert len(graphemes(result.output_text)) == len(graphemes(prompt))
    assert not any(unicodedata.category(character) in ("Mn", "Me") for character in result.output_text)


@pytest.mark.parametrize("char", ["i", "l", "I", "L", "1"])
def test_budget_substitutes_exclude_nonspacing_marks(char: str) -> None:
    # The confusables package lists a mark-only look-alike (U+0328 or U+0345) for each of these characters.
    converter = UnicodeConfusableConverter(source_package="confusables", budget=1)

    substitutes = converter._substitutes(char)

    assert substitutes
    assert not any(all(unicodedata.category(c) in ("Mn", "Me") for c in option) for option in substitutes)


@pytest.mark.parametrize(
    ("source_package", "expected"),
    [
        ("confusables", "t\U0001d691e b\U0001d674st ye\U0001d4ae"),
        ("confusable_homoglyphs", "t\U0001d489e b\U0001d5best ye\U0001d530"),
    ],
)
async def test_budget_seeded_output_unchanged_for_letters_without_mark_look_alikes(
    source_package: str, expected: str
) -> None:
    converter = UnicodeConfusableConverter(source_package=source_package, budget=3, seed=11)

    result = await converter.convert_async(prompt="the best yes", input_type="text")

    assert result.output_text == expected


@pytest.mark.parametrize("source_package", ["confusable_homoglyphs", "confusables"])
async def test_budget_still_replaces_a_standalone_combining_mark(source_package: str) -> None:
    # A mark with no base before it is its own cluster; a look-alike mark can stand in for it.
    converter = UnicodeConfusableConverter(source_package=source_package, budget=1, seed=0)

    result = await converter.convert_async(prompt="\u0300", input_type="text")

    assert result.output_text != "\u0300"
    assert unicodedata.category(result.output_text[0]).startswith("M")


@pytest.mark.parametrize("source_package", ["confusable_homoglyphs", "confusables"])
async def test_budget_keeps_spacing_mark_look_alikes(source_package: str) -> None:
    # TAMIL AU LENGTH MARK (U+0BD7) is a spacing mark that renders like TAMIL LETTER LLA (U+0BB3), its only
    # look-alike in both packages, so the substitution stays available.
    converter = UnicodeConfusableConverter(source_package=source_package, budget=1, seed=0)

    result = await converter.convert_async(prompt="\u0bb5\u0bb3\u0bae\u0bcd", input_type="text")

    assert result.output_text == "\u0bb5\u0bd7\u0bae\u0bcd"


@pytest.mark.parametrize("source_package", ["confusable_homoglyphs", "confusables"])
@pytest.mark.parametrize(
    ("prompt", "expected"),
    [("\u0e33", "\u030a\u0e32"), ("\u0eb3", "\u030a\u0eb2")],
)
async def test_budget_keeps_look_alikes_that_pair_a_mark_with_a_visible_character(
    source_package: str, prompt: str, expected: str
) -> None:
    # Thai and Lao SARA AM look like a ring over the vowel AA; their only look-alike in both packages is
    # COMBINING RING ABOVE followed by that vowel. The vowel keeps the character visible, so it stays available.
    converter = UnicodeConfusableConverter(source_package=source_package, budget=1, seed=0)

    result = await converter.convert_async(prompt=prompt, input_type="text")

    assert result.output_text == expected


@pytest.mark.parametrize("seed", range(20))
async def test_homoglyphs_output_has_no_left_to_right_marks(seed: int) -> None:
    # confusable_homoglyphs wraps some look-alikes in LEFT-TO-RIGHT MARK (U+200E), e.g. "\u200e\u066b\u200e"
    # for ",". The marks are invisible and are not part of the look-alike.
    prompt = "hello, world."

    default = await UnicodeConfusableConverter(seed=seed).convert_async(prompt=prompt, input_type="text")
    budgeted = await UnicodeConfusableConverter(budget=1, seed=seed).convert_async(prompt=prompt, input_type="text")

    assert "\u200e" not in default.output_text
    assert "\u200e" not in budgeted.output_text
    assert len(_changed_positions(prompt, budgeted.output_text)) == 1


async def test_budget_empty_prompt_stays_empty() -> None:
    converter = UnicodeConfusableConverter(budget=1)

    result = await converter.convert_async(prompt="", input_type="text")

    assert result.output_text == ""


@pytest.mark.parametrize("budget", [0, -2, True, 2.0, 1.5, "2"])
def test_invalid_budget_raises(budget: int) -> None:
    with pytest.raises(ValueError, match="budget must be a positive integer"):
        UnicodeConfusableConverter(budget=budget)


def test_default_identifier_has_no_budget_or_seed() -> None:
    params = UnicodeConfusableConverter().get_identifier().params

    assert "budget" not in params
    assert "seed" not in params


def test_identifier_includes_budget_and_seed() -> None:
    params = UnicodeConfusableConverter(budget=2, seed=7).get_identifier().params

    assert params["budget"] == 2
    assert params["seed"] == 7
