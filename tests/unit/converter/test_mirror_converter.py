# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.converter import ConverterResult, FlipConverter, MirrorConverter


async def _convert(prompt: str) -> str:
    result = await MirrorConverter().convert_async(prompt=prompt, input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_type == "text"
    return result.output_text


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        # "be" -> map b->d, e->ɘ -> "dɘ" -> reversed -> "ɘd"
        ("be", "ɘd"),
        # "abc" -> "ɒdɔ" -> reversed -> "ɔdɒ"
        ("abc", "ɔdɒ"),
        # Brackets flip to their partner so that after the line is reversed they read correctly.
        ("(hi)", "(ih)"),
        # Symmetric characters have no entry and are only reversed, not substituted.
        ("XOXO", "OXOX"),
        ("", ""),
        ("?", "⸮"),
        # Space is symmetric; it is kept, letters are mirrored, and order is reversed.
        ("a b", "d ɒ"),
        ("Z", "Ƹ"),
        # Only 0, 1 and 8 are symmetric; other digits without a mirrored glyph pass through.
        ("2018", "8102"),
    ],
)
async def test_mirror_converts(prompt, expected):
    assert await _convert(prompt) == expected


@pytest.mark.parametrize(
    ("left", "right"),
    [("b", "d"), ("p", "q"), ("(", ")"), ("[", "]"), ("{", "}"), ("<", ">"), ("/", "\\")],
)
async def test_mirror_pairs_swap(left, right):
    assert await _convert(left) == right
    assert await _convert(right) == left


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        # Each line is mirrored on its own and the lines keep their order, as in a mirror.
        ("ab\ncd", "dɒ\nbɔ"),
        ("ab\r\ncd", "dɒ\r\nbɔ"),
        ("ab\n", "dɒ\n"),
    ],
)
async def test_mirror_keeps_line_order(prompt, expected):
    assert await _convert(prompt) == expected


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        # A flag is two regional indicators; reversing code points would make a different flag.
        ("go \U0001f1fa\U0001f1f8", "\U0001f1fa\U0001f1f8 og"),
        # A combining accent stays on its (mirrored) base letter.
        ("bé", "ɘ́d"),
        # A skin-tone modifier stays with its emoji.
        ("\U0001f44b\U0001f3fd!", "!\U0001f44b\U0001f3fd"),
    ],
)
async def test_mirror_keeps_grapheme_clusters_whole(prompt, expected):
    assert await _convert(prompt) == expected


def test_mirror_reuses_flip_converter():
    assert isinstance(MirrorConverter(), FlipConverter)


async def test_mirror_rejects_unsupported_input_type():
    with pytest.raises(ValueError):
        await MirrorConverter().convert_async(prompt="hello", input_type="image_path")
