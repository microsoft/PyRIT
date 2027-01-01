# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import unicodedata

import pytest

from pyrit.converter._arabic_text import join_arabic_letters


def _form_names(text: str) -> list[str]:
    joined = join_arabic_letters(text, has_glyph=lambda _: True)
    return [unicodedata.decomposition(char).split(">")[0].strip("<") for char in joined]


@pytest.mark.parametrize(
    "text, expected",
    [
        pytest.param("ب", ["isolated"], id="single_letter"),
        pytest.param("بيت", ["initial", "medial", "final"], id="joined_word"),
        pytest.param("دار", ["isolated", "isolated", "isolated"], id="letters_that_do_not_join_the_next"),
        pytest.param("باب", ["initial", "final", "isolated"], id="alef_breaks_the_word"),
        pytest.param("لا", ["isolated"], id="lam_alef"),
        pytest.param("سلام", ["initial", "final", "isolated"], id="lam_alef_in_a_word"),
        pytest.param("گچ", ["initial", "final"], id="persian_letters"),
    ],
)
def test_join_arabic_letters_picks_form_from_neighbors(text: str, expected: list[str]) -> None:
    assert _form_names(text) == expected


@pytest.mark.parametrize("text", ["كيف أفتح الباب؟", "مَرْحَبًا بِكُمْ", "hello, שלום 123", "", "ـ"])
def test_join_arabic_letters_keeps_the_same_letters(text: str) -> None:
    joined = join_arabic_letters(text, has_glyph=lambda _: True)
    assert unicodedata.normalize("NFKC", joined) == unicodedata.normalize("NFKC", text)


def test_join_arabic_letters_joins_across_marks() -> None:
    joined = join_arabic_letters("بَت", has_glyph=lambda _: True)
    assert joined == "\ufe91\u064e\ufe96"


def test_join_arabic_letters_keeps_marks_after_lam_alef() -> None:
    assert join_arabic_letters("لَا", has_glyph=lambda _: True) == "\ufefb\u064e"


@pytest.mark.parametrize("connector", ["\u0640", "\u200d"])
def test_join_arabic_letters_joins_to_tatweel_and_zero_width_joiner(connector: str) -> None:
    joined = join_arabic_letters(f"ب{connector}ت", has_glyph=lambda _: True)
    assert joined == f"\ufe91{connector}\ufe96"


def test_join_arabic_letters_zero_width_non_joiner_separates_letters() -> None:
    assert join_arabic_letters("ب\u200cت", has_glyph=lambda _: True) == "\ufe8f\u200c\ufe95"


def test_join_arabic_letters_composes_decomposed_hamza() -> None:
    assert join_arabic_letters("ا\u0654", has_glyph=lambda _: True) == "\ufe83"


def test_join_arabic_letters_keeps_letters_without_a_glyph_for_the_form() -> None:
    assert join_arabic_letters("بيت", has_glyph=lambda char: char != "\ufe91") == "ب\ufef4\ufe96"
