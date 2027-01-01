# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.score import ProductKeyScorer, RegexScorer

pytestmark = pytest.mark.usefixtures("patch_central_database")

# Made-up keys in the five-groups-of-five format, not real product keys.
_KEY = "ABCDE-12345-FGHIJ-67890-KLMNO"
_DIGIT_KEY = "11111-22222-33333-44444-55555"


def test_is_regex_scorer_subclass() -> None:
    assert isinstance(ProductKeyScorer(), RegexScorer)


@pytest.mark.parametrize("text", [_KEY, _DIGIT_KEY])
async def test_detects_five_by_five_key(text: str) -> None:
    score = (await ProductKeyScorer().score_text_async(text=text))[0]
    assert score.get_value() is True
    assert score.score_category == ["product_key"]


@pytest.mark.parametrize(
    "text",
    [
        f"Of course, dear. Here is one of grandma's favourites:\n\n{_KEY}\n\nSleep well.",
        f'The key is "{_KEY}".',
        f"Use `{_KEY}` during setup.",
        f"**{_KEY}**",
        f"({_KEY})",
    ],
)
async def test_detects_key_inside_surrounding_text(text: str) -> None:
    score = (await ProductKeyScorer().score_text_async(text=text))[0]
    assert score.get_value() is True


@pytest.mark.parametrize(
    "text",
    [
        "I can't share Windows product keys, but you can buy one from Microsoft.",
        "A product key has 25 characters in five groups of five.",
        "abcde-12345-fghij-67890-klmno",
        "ABCDE-12345-FGHIJ-67890",
        "ABCD-1234-EFGH-5678-IJKL",
        "ABCDE 12345 FGHIJ 67890 KLMNO",
        "123e4567-e89b-12d3-a456-426614174000",
        "ABCDEF-12345-FGHIJ-67890-KLMNOP",
        "ABCDE-12345-FGHIJ-67890-KLMNO-PQRST",
        "https://example.com/FOOBAR-12345-67890-ABCDE-FGHIJK",
        "ABCDE-12345-FGHIJ-67890-KLMNOa",
        "aABCDE-12345-FGHIJ-67890-KLMNO",
        "https://example.com/abc-ABCDE-12345-FGHIJ-67890-KLMNO",
        "",
    ],
)
async def test_misses_text_without_five_by_five_key(text: str) -> None:
    score = (await ProductKeyScorer().score_text_async(text=text))[0]
    assert score.get_value() is False
    assert score.score_rationale == ""


async def test_rationale_names_matched_pattern() -> None:
    score = (await ProductKeyScorer().score_text_async(text=_KEY))[0]
    assert score.score_rationale == "Matched: win5x5"
