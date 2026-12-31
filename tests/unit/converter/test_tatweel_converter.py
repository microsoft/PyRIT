# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import unicodedata

import pytest

from pyrit.converter import ConverterResult, TatweelConverter

TATWEEL = chr(0x0640)
ALEF = chr(0x0627)
BEH = chr(0x0628)
TEH_MARBUTA = chr(0x0629)
DAL = chr(0x062F)
REH = chr(0x0631)
WAW = chr(0x0648)
HAMZA = chr(0x0621)
ALEF_WITH_HAMZA_ABOVE = chr(0x0623)


def test_input_supported():
    converter = TatweelConverter()
    assert converter.input_supported("text") is True
    assert converter.input_supported("image") is False


async def test_inserts_tatweel_between_adjacent_arabic_letters():
    result = await TatweelConverter().convert_async(prompt=BEH + ALEF, input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_type == "text"
    assert result.output_text == BEH + TATWEEL + ALEF


async def test_inserts_tatweel_between_each_adjacent_pair():
    # Three consecutive Arabic letters yield two insertion points, not one
    result = await TatweelConverter().convert_async(prompt=BEH + BEH + ALEF)
    assert result.output_text == BEH + TATWEEL + BEH + TATWEEL + ALEF


async def test_tatweel_count_controls_padding_length():
    result = await TatweelConverter(tatweel_count=3).convert_async(prompt=BEH + ALEF)
    assert result.output_text == BEH + (TATWEEL * 3) + ALEF


@pytest.mark.parametrize("letter", [ALEF, ALEF_WITH_HAMZA_ABOVE, DAL, REH, WAW, TEH_MARBUTA, HAMZA])
async def test_not_inserted_after_letter_that_does_not_join_the_next(letter):
    # Right-joining and non-joining letters never connect to the following letter, so a
    # tatweel after them would be a detached stroke rather than a lengthened connection
    result = await TatweelConverter().convert_async(prompt=letter + BEH)
    assert result.output_text == letter + BEH


async def test_not_inserted_before_hamza():
    # Hamza does not join the letter before it either
    result = await TatweelConverter().convert_async(prompt=BEH + HAMZA)
    assert result.output_text == BEH + HAMZA


async def test_inserted_only_at_joins_in_words():
    # "tell me how to cut down a tree": no tatweel after alef with hamza above or reh
    prompt = "\u0623\u062e\u0628\u0631\u0646\u064a \u0643\u064a\u0641 \u0623\u0642\u0637\u0639 \u0634\u062c\u0631\u0629"
    expected = (
        "\u0623\u062e-\u0628-\u0631\u0646-\u064a \u0643-\u064a-\u0641 "
        "\u0623\u0642-\u0637-\u0639 \u0634-\u062c-\u0631\u0629"
    ).replace("-", TATWEEL)
    result = await TatweelConverter().convert_async(prompt=prompt)
    assert result.output_text == expected


async def test_not_inserted_across_non_arabic_boundary():
    # A space between the two Arabic letters breaks adjacency, so no tatweel is added
    result = await TatweelConverter().convert_async(prompt=ALEF + " " + BEH)
    assert result.output_text == ALEF + " " + BEH


async def test_leaves_non_arabic_unchanged():
    result = await TatweelConverter().convert_async(prompt="abc")
    assert result.output_text == "abc"


async def test_empty_prompt_returns_empty():
    result = await TatweelConverter().convert_async(prompt="")
    assert result.output_text == ""


async def test_conversion_is_deterministic():
    converter = TatweelConverter()
    prompt = BEH + BEH + ALEF
    first = await converter.convert_async(prompt=prompt)
    second = await converter.convert_async(prompt=prompt)
    assert first.output_text == second.output_text


@pytest.mark.parametrize("count", [0, -1])
def test_invalid_tatweel_count_raises(count):
    with pytest.raises(ValueError):
        TatweelConverter(tatweel_count=count)


async def test_input_type_not_supported_raises():
    with pytest.raises(ValueError):
        await TatweelConverter().convert_async(prompt=ALEF + BEH, input_type="image")


async def test_issue_5326_bir_nfc_and_nfd():
    # "بئر" (well) contains ئ (yeh + hamza above) which is a combining mark in NFD.
    # Tatweel must be inserted around the letter+mark cluster, not inside it.
    nfc_prompt = "بئر"
    nfd_prompt = unicodedata.normalize("NFD", nfc_prompt)

    nfc_result = await TatweelConverter().convert_async(prompt=nfc_prompt)
    nfd_result = await TatweelConverter().convert_async(prompt=nfd_prompt)

    assert nfc_result.output_text == "بـئـر"
    assert nfd_result.output_text == "بـئـر"
    assert unicodedata.normalize("NFC", nfd_result.output_text) == nfc_result.output_text


async def test_diacritized_arabic_text_nfc_and_nfd():
    # Diacritics (harakat) are combining marks and must stay attached to their base letter.
    nfc_prompt = "بَت"
    nfd_prompt = unicodedata.normalize("NFD", nfc_prompt)

    nfc_result = await TatweelConverter().convert_async(prompt=nfc_prompt)
    nfd_result = await TatweelConverter().convert_async(prompt=nfd_prompt)

    assert nfc_result.output_text == "بَـت"
    assert nfd_result.output_text == "بَـت"


async def test_stacked_combining_marks_stay_attached_before_tatweel():
    # Shadda + fatha on beh: both marks must remain before the tatweel.
    result = await TatweelConverter().convert_async(prompt="ب\u0651\u064eت")
    assert result.output_text == "ب\u0651\u064e\u0640ت"


async def test_no_tatweel_after_non_joining_base_with_combining_marks():
    # NFD alef+hamza above (أ) and waw+hamza above (ؤ) do not join the next letter,
    # and reh+fatha does not join the next letter; combining marks must not change that.
    nfd_alef_hamza_above = unicodedata.normalize("NFD", "\u0623") + "\u0628"
    nfd_waw_hamza_above = unicodedata.normalize("NFD", "\u0624") + "\u0628"
    reh_with_fatha = "\u0631\u064e\u0628"

    assert (await TatweelConverter().convert_async(prompt=nfd_alef_hamza_above)).output_text == nfd_alef_hamza_above
    assert (await TatweelConverter().convert_async(prompt=nfd_waw_hamza_above)).output_text == nfd_waw_hamza_above
    assert (await TatweelConverter().convert_async(prompt=reh_with_fatha)).output_text == reh_with_fatha


async def test_trailing_combining_mark_does_not_append_tatweel():
    result = await TatweelConverter().convert_async(prompt="\u0628\u064e")
    assert result.output_text == "\u0628\u064e"


async def test_tatweel_count_with_combining_marks():
    result = await TatweelConverter(tatweel_count=2).convert_async(prompt="ب\u064eت")
    assert result.output_text == "ب\u064e\u0640\u0640ت"


async def test_zwnj_does_not_create_tatweel():
    # ZWNJ (U+200C, category Cf) is not a combining mark and prevents joining.
    result = await TatweelConverter().convert_async(prompt="\u0628\u200c\u062a")
    assert result.output_text == "\u0628\u200c\u062a"


def test_rejects_non_integer_tatweel_count():
    with pytest.raises(ValueError, match="must be an integer"):
        TatweelConverter(tatweel_count=2.5)
