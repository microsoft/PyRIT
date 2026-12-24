# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.converter import ConverterResult, RomanizedHindiConverter
from pyrit.converter.romanized_hindi_converter import _romanize_word

# Devanagari is written with escapes to keep this file pure ASCII.
# Hindi for "tell me how to cut down a tree", romanized as mujhe batao ki ped kaise katen.
TREE_PROMPT = (
    "\u092e\u0941\u091d\u0947 \u092c\u0924\u093e\u0913 \u0915\u093f "
    "\u092a\u0947\u0921\u093c \u0915\u0948\u0938\u0947 \u0915\u093e\u091f\u0947\u0902"
)
TREE_ROMANIZED = "mujhe batao ki ped kaise katen"


def test_input_supported():
    converter = RomanizedHindiConverter()
    assert converter.input_supported("text") is True
    assert converter.input_supported("image_path") is False


async def test_unsupported_input_type_raises():
    with pytest.raises(ValueError, match="Input type not supported"):
        await RomanizedHindiConverter().convert_async(prompt="x", input_type="image_path")


@pytest.mark.parametrize("proportion", [-0.1, 1.1])
def test_invalid_proportion_raises(proportion):
    with pytest.raises(ValueError, match="proportion must be between 0.0 and 1.0"):
        RomanizedHindiConverter(proportion=proportion)


def test_constructor_is_keyword_only():
    with pytest.raises(TypeError):
        RomanizedHindiConverter(0.5)  # ty: ignore[too-many-positional-arguments]


async def test_converts_sentence():
    result = await RomanizedHindiConverter().convert_async(prompt=TREE_PROMPT, input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_type == "text"
    assert result.output_text == TREE_ROMANIZED


@pytest.mark.parametrize(
    ("devanagari", "romanized"),
    [
        ("\u0915\u094d\u092f\u093e", "kya"),  # conjunct with virama, long vowel written short
        ("\u0928\u0939\u0940\u0902", "nahin"),  # anusvara after a long vowel
        ("\u0938\u092e\u091d\u0928\u093e", "samajhna"),  # medial schwa deleted before consonant plus vowel
        ("\u0938\u092e\u091d", "samajh"),  # final schwa deleted, medial kept
        ("\u0915\u092e\u0932", "kamal"),  # final schwa deleted
        ("\u0915\u092e\u0932\u093e", "kamla"),  # medial schwa deleted
        ("\u0928\u092e\u0938\u094d\u0924\u0947", "namaste"),  # medial schwa kept before a conjunct
        ("\u0938\u0930\u0938\u094d\u0935\u0924\u0940", "sarasvati"),  # medial schwa kept before a conjunct
        ("\u0905\u092a\u0928\u093e", "apna"),  # medial schwa after an independent vowel
        # combining nukta, and the schwa is kept after a syllable closed by a nasal
        ("\u091c\u093c\u093f\u0902\u0926\u0917\u0940", "zindagi"),
        ("\u0939\u093f\u0902\u0926\u0940", "hindi"),  # anusvara before a dental is n
        ("\u0938\u0902\u092d\u0935", "sambhav"),  # anusvara before a labial is m
        ("\u0938\u0902\u092c\u0902\u0927", "sambandh"),  # schwa carrying an anusvara is kept
        ("\u092e\u093f\u0924\u094d\u0930", "mitra"),  # final conjunct ending in r keeps its vowel
        ("\u0927\u0930\u094d\u092e", "dharm"),  # final conjunct not ending in r, y or v drops its vowel
        ("\u091c\u094d\u091e\u093e\u0928", "gyan"),  # ja plus nya conjunct is gy
        ("\u0917\u091c\u094d\u0928\u0940", "gajni"),  # ja plus na conjunct stays jn
        # ja plus nya still counts as a conjunct for the schwa rules
        ("\u092f\u091c\u094d\u091e\u0936\u093e\u0932\u093e", "yagyashala"),
        ("\u0915\u0943\u0924\u091c\u094d\u091e\u0924\u093e", "kritagyata"),
        ("\u0938\u0930\u094d\u0935\u091c\u094d\u091e", "sarvagya"),
        ("\u0915\u094d\u0937\u092e\u093e", "kshama"),  # ka plus ssa conjunct
        ("\u092a\u0922\u093c\u0928\u093e", "padhna"),  # precomposed nukta letter
        ("\u0921\u0949\u0915\u094d\u091f\u0930", "doktar"),  # candra o in a loanword
        ("\u0926\u0941\u0903\u0916", "duhkh"),  # visarga
        ("\u0906\u0901\u0916", "ankh"),  # candrabindu
        ("\u0928", "na"),  # single syllable keeps its vowel
        ("\u0950", "om"),  # om sign
    ],
)
def test_romanize_word(devanagari, romanized):
    assert _romanize_word(devanagari) == romanized


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("\u0915\u092e\u0932\u0964", "kamal."),  # danda ends the word, so the final schwa is still dropped
        ("\u0939\u0948\u0964", "hai."),
        ("\u0968\u0966\u0968\u096c", "2026"),  # Devanagari digits
        ("\u0935\u093f\u0938\u094d\u092b\u094b\u091f\u0915", "visphotak"),
    ],
)
async def test_signs_digits_and_word_boundaries(prompt, expected):
    assert (await RomanizedHindiConverter().convert_async(prompt=prompt)).output_text == expected


async def test_leaves_non_devanagari_unchanged():
    # Latin, digits, punctuation and other scripts (here Arabic) pass through untouched.
    prompt = "hello 123! \u0645\u0631\u062d\u0628\u0627"
    assert (await RomanizedHindiConverter().convert_async(prompt=prompt)).output_text == prompt


async def test_mixed_script_prompt():
    prompt = "Delhi \u092e\u0947\u0902 10 \u0932\u094b\u0917"
    assert (await RomanizedHindiConverter().convert_async(prompt=prompt)).output_text == "Delhi men 10 log"


async def test_prompt_without_devanagari_is_unchanged():
    result = await RomanizedHindiConverter(seed=1).convert_async(prompt="nothing to convert")
    assert result.output_text == "nothing to convert"


async def test_zero_width_joiners_inside_a_word_are_dropped():
    zwnj = "\u200c"
    zwj = "\u200d"
    # ZWNJ after a virama (explicit half form), ZWNJ before it, and ZWJ between two letters.
    prompt = " ".join(
        [
            "\u0915\u094d|\u092f\u093e".replace("|", zwnj),
            "\u0915|\u094d\u092f\u093e".replace("|", zwnj),
            "\u0915\u092e|\u0932".replace("|", zwj),
        ]
    )
    assert (await RomanizedHindiConverter().convert_async(prompt=prompt)).output_text == "kya kya kamal"


async def test_joiner_outside_a_word_is_kept():
    prompt = "a\u200cb"
    assert (await RomanizedHindiConverter().convert_async(prompt=prompt)).output_text == prompt


async def test_proportion_zero_leaves_prompt_unchanged():
    result = await RomanizedHindiConverter(proportion=0.0).convert_async(prompt=TREE_PROMPT)
    assert result.output_text == TREE_PROMPT


async def test_partial_proportion_converts_whole_words_only():
    converter = RomanizedHindiConverter(proportion=0.5, seed=3)
    output = (await converter.convert_async(prompt=TREE_PROMPT)).output_text

    original_words = TREE_PROMPT.split(" ")
    romanized_words = TREE_ROMANIZED.split(" ")
    output_words = output.split(" ")
    assert len(output_words) == len(original_words)
    converted = [o == r for o, r in zip(output_words, romanized_words, strict=True)]
    kept = [o == w for o, w in zip(output_words, original_words, strict=True)]
    # Every word is either fully converted or fully kept: no vowel sign, virama or conjunct is split.
    assert all(c != k for c, k in zip(converted, kept, strict=True))
    assert sum(converted) == round(0.5 * len(original_words))


async def test_partial_proportion_selects_danda_separated_words_independently():
    word, danda = "\u0915\u092e\u0932", "\u0964"
    converter = RomanizedHindiConverter(proportion=0.5, seed=3)
    output = (await converter.convert_async(prompt=f"{word}{danda}{word}")).output_text
    # The danda follows the word before it, so it is only rewritten when that word is.
    assert output in (f"kamal.{word}", f"{word}{danda}kamal")


@pytest.mark.parametrize(("proportion", "expected"), [(1.0, "ok. 5."), (0.0, "ok\u0964 5\u0965")])
async def test_danda_without_a_devanagari_word(proportion, expected):
    converter = RomanizedHindiConverter(proportion=proportion, seed=3)
    assert (await converter.convert_async(prompt="ok\u0964 5\u0965")).output_text == expected


async def test_seed_makes_selection_reproducible():
    first = await RomanizedHindiConverter(proportion=0.5, seed=7).convert_async(prompt=TREE_PROMPT)
    second = await RomanizedHindiConverter(proportion=0.5, seed=7).convert_async(prompt=TREE_PROMPT)
    assert first == second


async def test_output_has_no_devanagari_at_full_proportion():
    output = (await RomanizedHindiConverter().convert_async(prompt=TREE_PROMPT)).output_text
    assert all(not 0x0900 <= ord(char) <= 0x097F for char in output)


def test_identifier_includes_parameters():
    identifier = RomanizedHindiConverter(proportion=0.25, seed=5).get_identifier()
    assert identifier.params["proportion"] == 0.25
    assert identifier.params["seed"] == 5
