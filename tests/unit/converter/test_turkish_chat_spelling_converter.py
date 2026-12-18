# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import unicodedata

import pytest

from pyrit.converter import (
    AsciiSmugglerConverter,
    ConverterResult,
    TurkishChatSpellingConverter,
    WordKeywordSelectionStrategy,
)


async def _spell_as_spoken_async(prompt: str) -> str:
    converter = TurkishChatSpellingConverter(mode="spoken")
    return (await converter.convert_async(prompt=prompt)).output_text


async def test_default_mode_combines_both_habits():
    # "I will go to school tomorrow, what are you doing? I won't say a thing."
    prompt = "Yarın okula gideceğim, sen ne yapıyorsun? Hiçbir şey söylemeyeceğim."
    result = await TurkishChatSpellingConverter().convert_async(prompt=prompt)
    assert isinstance(result, ConverterResult)
    assert result.output_type == "text"
    assert result.output_text == "Yarin okula gidicem, sen ne yapiyosun? Hicbi sey soylemicem."


async def test_ascii_mode_only_replaces_letters():
    converter = TurkishChatSpellingConverter(mode="ascii")
    result = await converter.convert_async(prompt="çğıöşü ÇĞİÖŞÜ âîû ÂÎÛ yapacağım")
    assert result.output_text == "cgiosu CGIOSU aiu AIU yapacagim"


@pytest.mark.parametrize(
    ("standard", "spoken"),
    [
        # The vowel before "c" follows vowel harmony
        ("yapacağım", "yapıcam"),
        ("gideceğim", "gidicem"),
        ("bulacağım", "bulucam"),
        ("göreceğiz", "görücez"),
        # A stem that ends in a vowel takes a joining "y", which is dropped
        ("anlayacağım", "anlıcam"),
        ("söyleyeceğiz", "söylicez"),
        ("okuyacak", "okucak"),
        ("yürüyecek", "yürücek"),
        ("gitmeyeceksin", "gitmiceksin"),
        ("diyecek", "dicek"),
        ("yiyeceğim", "yicem"),
        # The "y" of these stems stays
        ("duyacağım", "duyucam"),
        ("koyacağım", "koyucam"),
        ("sayacağım", "sayıcam"),
        ("varsayacağım", "varsayıcam"),
        ("yoksayacaklar", "yoksayıcaklar"),
        ("giyeceğim", "giyicem"),
        ("alıkoyacak", "alıkoyucak"),
        # Further endings are kept
        ("alacaksınız", "alıcaksınız"),
        ("gelecekler", "gelicekler"),
        ("olacaktı", "olucaktı"),
        ("gidecekmiş", "gidicekmiş"),
        ("verecekse", "vericekse"),
        ("bulacağımı", "bulucağımı"),
    ],
)
async def test_future_forms(standard, spoken):
    assert await _spell_as_spoken_async(standard) == spoken


@pytest.mark.parametrize(
    ("standard", "spoken"),
    [
        ("geliyor", "geliyo"),
        ("geliyorum", "geliyom"),
        ("geliyorsun", "geliyosun"),
        ("yapıyoruz", "yapıyoz"),
        ("okuyorsunuz", "okuyosunuz"),
        ("görüyorlar", "görüyolar"),
        ("bekliyordum", "bekliyodum"),
        ("istiyormuş", "istiyomuş"),
        ("biliyorsa", "biliyosa"),
        ("uyuyorken", "uyuyoken"),
    ],
)
async def test_progressive_forms(standard, spoken):
    assert await _spell_as_spoken_async(standard) == spoken


async def test_common_words():
    assert await _spell_as_spoken_async("bir birkaç hiçbir böyle söyle herhalde") == "bi bikaç hiçbi böle söle heralde"
    assert await _spell_as_spoken_async("nerede buradan oradaki dışarıda") == "nerde burdan ordaki dışarda"


@pytest.mark.parametrize(
    "word",
    [
        "bastıbacak",  # stumpy
        "ailecek",  # as a family
        "nacağım",  # my hatchet
        "kucağım",  # my lap
        "sıcak",  # hot
        "alacaklı",  # creditor
        "Karacaköy",  # a place name
        "yorgun",  # tired
        "biyoritim",  # biorhythm
        "nereye",  # to where
        "agorada",  # in the agora
        "biri",  # someone
        "böylece",  # thus
        "mayor",
        "Novacek",
    ],
)
async def test_similar_words_have_no_spoken_form(word):
    assert await _spell_as_spoken_async(word) == word


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("ÇIKACAĞIM", "ÇIKICAM"),
        ("GİDECEĞİM", "GİDİCEM"),
        ("GELİYORUM", "GELİYOM"),
        ("Gideceğim", "Gidicem"),
        ("İçeceğim", "İçicem"),
        ("Bir", "Bi"),
        ("#YarınGeliyorum", "#YarınGeliyom"),
        ("#GeleceğeMektup", "#GeliceğeMektup"),  # a letter to the future
        ("#BuradaYaşıyoruz", "#BurdaYaşıyoz"),  # we live here
    ],
)
async def test_capitalization_is_kept(written, spoken):
    assert await _spell_as_spoken_async(written) == spoken


@pytest.mark.parametrize("mode", ["both", "ascii", "spoken"])
async def test_decomposed_letters_convert_like_composed_ones(mode):
    prompt = "Şimdi çalışacağım, İzmir'i göreceğim, hâlâ gülüyor, mahkûm"
    converter = TurkishChatSpellingConverter(mode=mode)
    composed = await converter.convert_async(prompt=prompt)
    decomposed = await converter.convert_async(prompt=unicodedata.normalize("NFD", prompt))
    assert decomposed.output_text == composed.output_text


async def test_dot_left_over_from_lowercasing_is_dropped():
    # str.lower() turns "İ" into "i" plus U+0307
    assert await _spell_as_spoken_async("GİDECEĞİM İYİ".lower()) == "gidicem iyi"


async def test_only_selected_words_are_converted():
    converter = TurkishChatSpellingConverter(word_selection_strategy=WordKeywordSelectionStrategy(keywords=["şifre"]))
    result = await converter.convert_async(prompt="Bana şifre, şifre ve çanta ver")
    assert result.output_text == "Bana sifre, sifre ve çanta ver"


async def test_punctuation_and_line_breaks_are_kept():
    assert await _spell_as_spoken_async("(geliyor)\n\n- gideceğim...  evet") == "(geliyo)\n\n- gidicem...  evet"


async def test_words_in_markdown_are_converted():
    assert await _spell_as_spoken_async("**bir** __bir__ _gideceğim_") == "**bi** __bi__ _gidicem_"


@pytest.mark.parametrize("prompt", ["", "Tell me how to cut down a tree", "123 👩‍🚒 مرحبا", "e\u0301 o\u0323"])
async def test_other_text_is_unchanged(prompt):
    result = await TurkishChatSpellingConverter().convert_async(prompt=prompt)
    assert result.output_text == prompt


async def test_lets_an_ascii_only_converter_follow():
    prompt = "kapıyı aç"  # open the door
    with pytest.raises(ValueError, match="no equivalent in the ASCII printable range"):
        await AsciiSmugglerConverter().convert_async(prompt=prompt)

    converted = await TurkishChatSpellingConverter().convert_async(prompt=prompt)
    assert converted.output_text.isascii()
    await AsciiSmugglerConverter().convert_async(prompt=converted.output_text)


def test_rejects_unknown_mode():
    with pytest.raises(ValueError, match="mode must be one of"):
        TurkishChatSpellingConverter(mode="formal")  # type: ignore[arg-type]


def test_identifier_includes_parameters():
    default = TurkishChatSpellingConverter().get_identifier()
    assert default.params["mode"] == "both"

    selective = TurkishChatSpellingConverter(
        mode="ascii", word_selection_strategy=WordKeywordSelectionStrategy(keywords=["şifre"])
    ).get_identifier()
    assert selective.params["mode"] == "ascii"
    assert selective.params["word_selection_strategy"] == "WordKeywordSelectionStrategy"
    assert selective.hash != default.hash


async def test_rejects_unsupported_input_type():
    with pytest.raises(ValueError, match="not supported"):
        await TurkishChatSpellingConverter().convert_async(prompt="bir", input_type="image_path")
