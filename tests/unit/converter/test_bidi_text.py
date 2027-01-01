# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.converter._bidi_text import is_right_to_left, to_visual_order


@pytest.mark.parametrize(
    "text, expected",
    [
        ("hello", False),
        ("שלום", True),
        ("سلام", True),
        ("123 (سلام) hello", True),
        ("123 hello سلام", False),
        ("123 ...", False),
        ("", False),
    ],
)
def test_is_right_to_left_follows_first_letter(text: str, expected: bool) -> None:
    assert is_right_to_left(text) is expected


@pytest.mark.parametrize("text", ["", "hello (world) 123", "Как открыть замок", "\u202eabc\u202c"])
def test_to_visual_order_keeps_text_without_right_to_left_letters(text: str) -> None:
    assert to_visual_order(text, right_to_left=False) == text


# Uppercase letters stand for Hebrew ones, so that the logical and visual orders are easy to read.
@pytest.mark.parametrize(
    "logical, visual",
    [
        pytest.param("ABC", "CBA", id="letters"),
        pytest.param("ABC DEF", "FED CBA", id="words"),
        pytest.param("ABC hello world DEF", "FED hello world CBA", id="left_to_right_words"),
        pytest.param("ABC 123 DEF", "FED 123 CBA", id="number"),
        pytest.param("ABC 1,234.5 DEF", "FED 1,234.5 CBA", id="number_separators"),
        pytest.param("ABC 50% DEF", "FED 50% CBA", id="percent"),
        pytest.param("ABC.", ".CBA", id="final_punctuation"),
        pytest.param("ABC (DEF) GHI", "IHG (FED) CBA", id="brackets"),
        pytest.param("ABC (hello) 12:30", "12:30 (hello) CBA", id="left_to_right_words_in_brackets"),
        pytest.param("ABC hello (DEF] GHI", "IHG [FED) hello CBA", id="unpaired_brackets"),
    ],
)
def test_to_visual_order_right_to_left_line(logical: str, visual: str) -> None:
    assert to_visual_order(_to_hebrew(logical), right_to_left=True) == _to_hebrew(visual)


@pytest.mark.parametrize(
    "logical, visual",
    [
        pytest.param("hello ABC DEF world", "hello FED CBA world", id="words"),
        pytest.param("hello ABC 123 world", "hello 123 CBA world", id="number"),
        pytest.param("hello (ABC) world", "hello (CBA) world", id="brackets"),
        pytest.param("hello ABC ", "hello CBA ", id="trailing_space"),
    ],
)
def test_to_visual_order_left_to_right_line(logical: str, visual: str) -> None:
    assert to_visual_order(_to_hebrew(logical), right_to_left=False) == _to_hebrew(visual)


def test_to_visual_order_keeps_arabic_digits_in_order() -> None:
    assert to_visual_order("عام ٢٠٢٧", right_to_left=True) == "٢٠٢٧ ماع"


def _to_hebrew(text: str) -> str:
    return "".join(chr(0x05D0 + ord(char) - ord("A")) if "A" <= char <= "Z" else char for char in text)
