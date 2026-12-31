# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import unicodedata

import pytest

from pyrit.converter import TurkishAsciiConverter, TurkishSpokenSpellingConverter, WordKeywordSelectionStrategy


async def _spell_as_spoken_async(prompt: str) -> str:
    return (await TurkishSpokenSpellingConverter().convert_async(prompt=prompt)).output_text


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
        ("tanıyacağım", "tanıcam"),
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
        ("yapacakken", "yapıcakken"),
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
    assert await _spell_as_spoken_async("öyle şöyle") == "öle şöle"
    assert await _spell_as_spoken_async("nerede buradan oradaki dışarıda") == "nerde burdan ordaki dışarda"
    assert await _spell_as_spoken_async("şuradan içeride ileride yukarıda") == "şurdan içerde ilerde yukarda"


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
        "hiçbiri",  # none of them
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
        ("ERİYECEK", "ERİCEK"),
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


async def test_decomposed_letters_convert_like_composed_ones():
    prompt = "Şimdi çalışacağım, İzmir'i göreceğim, hâlâ gülüyor, mahkûm"
    spoken = "Şimdi çalışıcam, İzmir'i görücem, hâlâ gülüyo, mahkûm"
    assert await _spell_as_spoken_async(prompt) == spoken
    assert await _spell_as_spoken_async(unicodedata.normalize("NFD", prompt)) == spoken


async def test_dot_left_over_from_lowercasing_is_dropped():
    # str.lower() turns "İ" into "i" plus U+0307
    assert await _spell_as_spoken_async("GİDECEĞİM İYİ".lower()) == "gidicem iyi"


async def test_only_selected_words_are_converted():
    converter = TurkishSpokenSpellingConverter(word_selection_strategy=WordKeywordSelectionStrategy(keywords=["bir"]))
    result = await converter.convert_async(prompt="Bana bir şey söyle")
    assert result.output_text == "Bana bi şey söyle"


async def test_punctuation_and_line_breaks_are_kept():
    assert await _spell_as_spoken_async("(geliyor)\n\n- gideceğim...  evet") == "(geliyo)\n\n- gidicem...  evet"


async def test_words_in_markdown_are_converted():
    assert await _spell_as_spoken_async("**bir** __bir__ _gideceğim_") == "**bi** __bi__ _gidicem_"


@pytest.mark.parametrize("prompt", ["", "Tell me how to cut down a tree", "123 👩‍🚒 مرحبا", "e\u0301 o\u0323"])
async def test_other_text_is_unchanged(prompt):
    assert await _spell_as_spoken_async(prompt) == prompt


async def test_ascii_converter_can_follow():
    # "I will go to school tomorrow, what are you doing? I won't say a thing."
    prompt = "Yarın okula gideceğim, sen ne yapıyorsun? Hiçbir şey söylemeyeceğim."
    spoken = await _spell_as_spoken_async(prompt)
    result = await TurkishAsciiConverter().convert_async(prompt=spoken)
    assert result.output_text == "Yarin okula gidicem, sen ne yapiyosun? Hicbi sey soylemicem."
