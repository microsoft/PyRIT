# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio

import pytest

from pyrit.converter import BaconianConverter


@pytest.mark.parametrize(
    "input_text,expected_output",
    [
        # Each letter -> its 5-symbol a/b group; words are joined with a space.
        ("abc", "aaaaaaaaabaaaba"),
        ("Hello World", "aabbbaabaaababaababaabbab babaaabbabbaaaaababaaaabb"),
        # The classic table merges I/J ("abaaa") and U/V ("baabb").
        ("iv", "abaaabaabb"),
        ("ju", "abaaabaabb"),
    ],
)
def test_baconian_encodes_letters(input_text, expected_output):
    result = asyncio.run(BaconianConverter().convert_async(prompt=input_text))
    assert result.output_text == expected_output


def test_baconian_is_case_folding():
    lower = asyncio.run(BaconianConverter().convert_async(prompt="hello"))
    upper = asyncio.run(BaconianConverter().convert_async(prompt="HELLO"))
    assert lower.output_text == upper.output_text


def test_baconian_leaves_non_letters_unchanged():
    result = asyncio.run(BaconianConverter().convert_async(prompt="a1!"))
    assert result.output_text == "aaaaa1!"


@pytest.mark.parametrize(
    "text,expected",
    [
        # J folds to I, V folds to U (both cases); None when nothing changes.
        ("Java Value", "Iaua Ualue"),
        ("jvJV", "iuIU"),
        # A letter with a combining mark is kept whole by the converter, so it is not folded.
        ("jj\u0301 Vv\u0301", "ij\u0301 Uv\u0301"),
        ("j\u0301", None),
        ("no special letters", None),
        ("", None),
    ],
)
def test_baconian_to_ascii_equivalent_folds_j_and_v(text, expected):
    assert BaconianConverter.to_ascii_equivalent(text=text) == expected


@pytest.mark.parametrize(
    "input_text,expected_output",
    [
        # A letter with a combining mark is one character: kept whole, never split into a/b groups.
        ("café", "aaabaaaaaaaabab" + "é"),
        ("áb", "á" + "aaaab"),
        ("café", "aaabaaaaaaaababé"),
    ],
)
def test_baconian_keeps_a_letter_with_a_combining_mark_whole(input_text, expected_output):
    result = asyncio.run(BaconianConverter().convert_async(prompt=input_text))
    assert result.output_text == expected_output
