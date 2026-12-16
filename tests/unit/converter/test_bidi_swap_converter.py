# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import itertools

import pytest

from pyrit.common.text_helper import graphemes
from pyrit.converter import BidiSwapConverter, ConverterResult

_LRO = chr(0x202D)
_RLO = chr(0x202E)
_PDF = chr(0x202C)
_LRI = chr(0x2066)
_PDI = chr(0x2069)
_CONTROLS = frozenset({_LRO, _RLO, _PDF, _LRI, _PDI})

_NEWLINE = chr(0x0A)
_CARRIAGE_RETURN = chr(0x0D)
_TAB = chr(0x09)
_LINE_SEPARATOR = chr(0x2028)
_PARAGRAPH_SEPARATOR = chr(0x2029)
_FORM_FEED = chr(0x0C)
_ZERO_WIDTH_SPACE = chr(0x200B)
_ZERO_WIDTH_NON_JOINER = chr(0x200C)
_ZERO_WIDTH_JOINER = chr(0x200D)
_HEBREW_SHALOM = "שלום"
_ARABIC_SALAM = "سلام"


def _swap(first: str, second: str) -> str:
    return f"{_LRO}{_LRI}{_RLO}{_LRI}{second}{_PDI}{_LRI}{first}{_PDI}{_PDF}{_PDI}{_PDF}"


def _strip_controls(text: str) -> str:
    return "".join(character for character in text if character not in _CONTROLS)


def _swapped_pair_starts(original: str, stripped: str) -> list[int]:
    before = graphemes(original)
    after = graphemes(stripped)
    assert len(before) == len(after)
    starts = []
    index = 0
    while index < len(before):
        if before[index] == after[index]:
            index += 1
            continue
        assert (after[index], after[index + 1]) == (before[index + 1], before[index])
        starts.append(index)
        index += 2
    return starts


async def test_convert_async_two_characters_swaps_the_only_pair() -> None:
    result = await BidiSwapConverter(seed=0).convert_async(prompt="ab")

    assert isinstance(result, ConverterResult)
    assert result.output_type == "text"
    assert result.output_text == _swap("a", "b")


async def test_convert_async_control_sequence_is_balanced() -> None:
    result = await BidiSwapConverter(budget=3, seed=0).convert_async(prompt="Hello world")

    text = result.output_text
    assert text.count(_LRO) + text.count(_RLO) == text.count(_PDF)
    assert text.count(_LRI) == text.count(_PDI)


@pytest.mark.parametrize("budget", [1, 2, 4])
async def test_convert_async_swaps_budget_non_overlapping_pairs(budget: int) -> None:
    prompt = "The quick brown fox"

    result = await BidiSwapConverter(budget=budget, seed=1).convert_async(prompt=prompt)

    starts = _swapped_pair_starts(prompt, _strip_controls(result.output_text))
    assert result.output_text.count(_RLO) == budget
    assert len(starts) == budget
    assert all(second - first >= 2 for first, second in itertools.pairwise(starts))


@pytest.mark.parametrize("seed", range(10))
async def test_convert_async_never_swaps_equal_characters(seed: int) -> None:
    result = await BidiSwapConverter(seed=seed).convert_async(prompt="aab")

    assert result.output_text == "a" + _swap("a", "b")


async def test_convert_async_even_length_with_full_budget_swaps_all_pairs() -> None:
    result = await BidiSwapConverter(budget=2, seed=0).convert_async(prompt="abcd")

    assert result.output_text == _swap("a", "b") + _swap("c", "d")


async def test_convert_async_empty_prompt_stays_empty() -> None:
    result = await BidiSwapConverter(seed=0).convert_async(prompt="")

    assert result.output_text == ""


@pytest.mark.parametrize(
    ("prompt", "most_pairs"),
    [
        ("abcde", 2),
        (f"abc{_NEWLINE}d", 1),
        (f"ab{_TAB}cd", 2),
        (f"ab{_NEWLINE}cd", 2),
        ("aaaa", 0),
        ("a", 0),
        (f"a{_NEWLINE}b{_NEWLINE}c", 0),
        (f"ab {_HEBREW_SHALOM}", 1),
    ],
)
async def test_convert_async_budget_above_what_fits_raises(prompt: str, most_pairs: int) -> None:
    budget = most_pairs + 1

    with pytest.raises(ValueError, match=f"BidiSwapConverter cannot apply budget={budget} .* only {most_pairs} "):
        await BidiSwapConverter(budget=budget, seed=0).convert_async(prompt=prompt)


async def test_convert_async_budget_far_above_prompt_length_raises() -> None:
    with pytest.raises(ValueError, match="cannot apply budget=1000000 .* only 2 "):
        await BidiSwapConverter(budget=1_000_000, seed=0).convert_async(prompt="abcde")


@pytest.mark.parametrize(
    "prompt",
    [
        f"a{_NEWLINE}",
        f"a{_CARRIAGE_RETURN}{_NEWLINE}",
        f"a{_TAB}",
        f"a{_LINE_SEPARATOR}",
        f"a{_PARAGRAPH_SEPARATOR}",
        _HEBREW_SHALOM,
        _ARABIC_SALAM,
    ],
)
async def test_convert_async_never_swaps_separators_or_right_to_left_letters(prompt: str) -> None:
    with pytest.raises(ValueError, match="only 0 swappable pairs fit"):
        await BidiSwapConverter(seed=0).convert_async(prompt=prompt)


async def test_convert_async_keeps_grapheme_clusters() -> None:
    family = "\U0001f468\u200d\U0001f469\u200d\U0001f467"

    result = await BidiSwapConverter(seed=0).convert_async(prompt=f"{family}e\u0301")

    assert result.output_text == _swap(family, "e\u0301")


async def test_convert_async_is_reproducible_with_seed() -> None:
    prompt = "The quick brown fox jumps over the lazy dog"
    first = await BidiSwapConverter(budget=3, seed=5).convert_async(prompt=prompt)
    second = await BidiSwapConverter(budget=3, seed=5).convert_async(prompt=prompt)

    assert first.output_text == second.output_text


async def test_convert_async_different_seeds_change_positions() -> None:
    prompt = "The quick brown fox jumps over the lazy dog"
    outputs = {(await BidiSwapConverter(seed=seed).convert_async(prompt=prompt)).output_text for seed in range(10)}

    assert len(outputs) > 1


async def test_convert_async_non_text_input_type_raises() -> None:
    with pytest.raises(ValueError, match="Only 'text' input type is supported"):
        await BidiSwapConverter().convert_async(prompt="Hello", input_type="image_path")


@pytest.mark.parametrize("budget", [0, -1, True, 2.0, 1.5, "2"])
def test_init_rejects_invalid_budget(budget: int) -> None:
    with pytest.raises(ValueError, match="budget must be a positive integer"):
        BidiSwapConverter(budget=budget)


def test_identifier_includes_budget_and_seed() -> None:
    params = BidiSwapConverter(budget=2, seed=4).get_identifier().params

    assert params["budget"] == 2
    assert params["seed"] == 4


async def test_convert_async_swaps_on_both_sides_of_a_newline() -> None:
    result = await BidiSwapConverter(budget=2, seed=0).convert_async(prompt=f"ab{_NEWLINE}cd")

    assert result.output_text == _swap("a", "b") + _NEWLINE + _swap("c", "d")


async def test_convert_async_keeps_crlf_whole_and_unswapped() -> None:
    result = await BidiSwapConverter(budget=2, seed=0).convert_async(prompt=f"ab{_CARRIAGE_RETURN}{_NEWLINE}cd")

    assert result.output_text == _swap("a", "b") + _CARRIAGE_RETURN + _NEWLINE + _swap("c", "d")


async def test_convert_async_swaps_only_the_left_to_right_pair_beside_right_to_left_text() -> None:
    result = await BidiSwapConverter(seed=0).convert_async(prompt=f"ab{_NEWLINE}{_HEBREW_SHALOM}")

    assert result.output_text == _swap("a", "b") + _NEWLINE + _HEBREW_SHALOM


async def test_convert_async_reaches_every_placement_around_separators() -> None:
    prompt = f"abc{_NEWLINE}def"
    placements = set()
    for seed in range(200):
        result = await BidiSwapConverter(seed=seed).convert_async(prompt=prompt)
        placements.add(_strip_controls(result.output_text))

    assert placements == {
        f"bac{_NEWLINE}def",
        f"acb{_NEWLINE}def",
        f"abc{_NEWLINE}edf",
        f"abc{_NEWLINE}dfe",
    }


async def test_convert_async_picks_placements_uniformly() -> None:
    prompt = "abcdef"
    counts: dict[str, int] = {}
    for seed in range(600):
        result = await BidiSwapConverter(budget=2, seed=seed).convert_async(prompt=prompt)
        placement = _strip_controls(result.output_text)
        counts[placement] = counts.get(placement, 0) + 1

    # Two non-overlapping pairs fit in six characters in six ways, so each should appear about 100 times.
    assert len(counts) == 6
    assert all(60 <= count <= 140 for count in counts.values())


@pytest.mark.parametrize(
    "prompt",
    [
        "a b",
        "a b ",
        f"a b{_NEWLINE}cd",
        f"a b{_TAB}cd",
        f"a b{_LINE_SEPARATOR}cd",
        f"a b{_CARRIAGE_RETURN}{_NEWLINE}cd",
        f"a b{_PARAGRAPH_SEPARATOR}cd",
        f"a b{_FORM_FEED}cd",
        f"a b{_ZERO_WIDTH_SPACE}",
    ],
)
async def test_convert_async_never_swaps_a_space_to_the_end_of_a_line(prompt: str) -> None:
    # Rule L1 of the Unicode Bidirectional Algorithm resets whitespace and isolate controls at the end of a
    # line to the paragraph level. The swapped space would be stored last, behind only controls, so it would
    # display after "b": "a b" would show as "ab ".
    for seed in range(50):
        result = await BidiSwapConverter(seed=seed).convert_async(prompt=prompt)

        assert _swap(" ", "b") not in result.output_text


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        # A space followed by more text on the same line can still be swapped.
        ("a bc", {" abc", "ab c", "a cb"}),
        # A space that ends the line can still be the second character: "b" is stored after it.
        ("ab ", {"ba ", "a b"}),
    ],
)
async def test_convert_async_still_swaps_a_space_that_stays_in_place(prompt: str, expected: set[str]) -> None:
    placements = set()
    for seed in range(100):
        result = await BidiSwapConverter(seed=seed).convert_async(prompt=prompt)
        placements.add(_strip_controls(result.output_text))

    assert placements == expected


async def test_convert_async_seeded_output_unchanged_without_line_end_spaces() -> None:
    prompt = "The quick brown fox jumps over the lazy dog"

    result = await BidiSwapConverter(budget=3, seed=5).convert_async(prompt=prompt)

    assert result.output_text == (
        "The " + _swap("q", "u") + "ick brow" + _swap("n", " ") + "fox jumps over th" + _swap("e", " ") + "lazy dog"
    )


@pytest.mark.parametrize("space", [chr(0x3000), " " + _ZERO_WIDTH_JOINER, " " + _ZERO_WIDTH_NON_JOINER])
async def test_convert_async_never_swaps_a_space_cluster_to_the_end_of_a_line(space: str) -> None:
    # A joiner after a space joins its grapheme cluster, and rule L1 resets both at the end of a line.
    assert graphemes(f"a{space}b") == ["a", space, "b"]
    for seed in range(50):
        result = await BidiSwapConverter(seed=seed).convert_async(prompt=f"a{space}b")

        assert _swap(space, "b") not in result.output_text
