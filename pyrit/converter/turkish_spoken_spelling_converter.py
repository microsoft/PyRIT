# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import re

from pyrit.converter._turkish_text import compose_turkish_letters
from pyrit.converter.word_level_converter import WordLevelConverter

# Every vowel with the high vowel that follows it under vowel harmony
_HIGH_VOWELS = dict(zip("aeıioöuü", "ıiıiuüuü", strict=True))

# The rules below are applied to a word as written, so it keeps its capitals. Ignoring case makes "ı" and "i" equal,
# which does no harm here. This one drops a letter from some very common words.
_SILENT_LETTER = re.compile(
    r"(?<=\Abi)r(?=\Z|kaç\Z)"  # "bir" (a, one) -> "bi", "birkaç" (a few) -> "bikaç"
    r"|(?<=\Ahiçbi)r\Z"  # "hiçbir" (no, none) -> "hiçbi"
    r"|(?<=\Aö)y(?=le\Z)"  # "öyle" (like that) -> "öle"
    r"|(?<=\A[bşs]ö)y(?=le\Z)"  # "böyle" (like this) -> "böle", "şöyle" (like so) -> "şöle", "söyle" (tell) -> "söle"
    r"|(?<=\Aher)h(?=alde\Z)",  # "herhalde" (probably) -> "heralde"
    re.IGNORECASE,
)
# "nerede" (where) -> "nerde", "buradan" (from here) -> "burdan", "dışarıdaki" (the one outside) -> "dışardaki"
_PLACE_WORD = re.compile(r"\A(?:nere|bura|ora|şura|içeri|dışarı|ileri|yukarı)(?=d[ae])", re.IGNORECASE)
# "geliyor" (is coming) -> "geliyo", "geliyorsun" -> "geliyosun", "geliyorum" -> "geliyom"
_PROGRESSIVE_R = re.compile(r"(?<=[ıiuü]yo)r(?:u(?=[mz]\Z)|(?=\Z|sun|lar|du|mu|sa|ken))", re.IGNORECASE)
# The ending in "yap-acak" (will do), "gel-eceğ-im" (I will come) and "bul-acağ-ı" (that he will find). No verb stem
# ends in "b" or "ail", which leaves out words with "bacak" (leg) and "ailecek" (as a family), and "k" is never before a
# vowel, which leaves out "Karacaköy".
_FUTURE_ENDING = re.compile(
    r"(?<!b)(?<!ail)([ae])(c\1)(?:ğ[ıi](?=[mz]\Z)|(?=ğ|k(?:\Z|s|l[ae]r|t[ıi]|m[ıi]ş|ken)))", re.IGNORECASE
)


class TurkishSpokenSpellingConverter(WordLevelConverter):
    """
    Spells Turkish words as they are pronounced, as people do in chat and on social media.

    Verb endings and some very common words change: "yapacağım" (I will do) becomes "yapıcam", "geliyorum"
    (I am coming) becomes "geliyom" and "bir" (a) becomes "bi". Turkish text normalization undoes this habit as
    accent normalization [@eryigit2017normalization]. The rules here are deterministic, use no language model, and
    leave a text that Turkish readers understand. The attack surface targeted is tokenizer and safety classifier
    handling of non-standard spelling, not the language itself. Words are not analyzed in context, so a noun that
    looks like a future form, such as "gelecek" (future), changes as well.

    To also type Turkish letters in ASCII, run ``TurkishAsciiConverter`` after this converter. In the other order
    many words stay as they are, because the rules here look for Turkish letters. If the second converter selects
    words by keyword or pattern, match the spelling that this converter leaves behind.
    """

    async def convert_word_async(self, word: str) -> str:
        """
        Spell a single word as it is pronounced.

        Args:
            word (str): The word to be converted.

        Returns:
            str: The converted word.
        """
        # A word is whatever stands between two spaces, so it can hold punctuation, Markdown and line breaks.
        return re.sub(r"[^\W_]+", _spell_as_spoken, compose_turkish_letters(word))


def _spell_as_spoken(match: re.Match[str]) -> str:
    """
    Spell a word as it is pronounced, keeping its capitalization.

    Args:
        match (re.Match[str]): The word as written.

    Returns:
        str: The spoken spelling, or the word as written if it has none.
    """
    word = _SILENT_LETTER.sub("", match.group())
    word = _PLACE_WORD.sub(lambda place: place.group()[:-1], word)
    word = _PROGRESSIVE_R.sub("", word)
    return _contract_future(word)


def _contract_future(word: str) -> str:
    """
    Shorten the ending of a future form, such as "yapacağım" (I will do) to "yapıcam".

    Args:
        word (str): The word as written.

    Returns:
        str: The shortened word, or the word itself if it is not a future form.
    """
    ending = _FUTURE_ENDING.search(word)
    if ending is None:
        return word

    # str.lower and str.upper do not know that Turkish pairs "I" with "ı" and "İ" with "i".
    stem = word[: ending.start()].replace("I", "ı").replace("İ", "i").lower()
    vowels = [char for char in stem if char in _HIGH_VOWELS]
    if not vowels:
        return word

    # In "söyle-y-ecek" (will tell) the "y" only joins a stem that ends in a vowel, and both are dropped. In "duy-acak"
    # (will hear) it belongs to the stem. That is so for every stem with one vowel but "di-" (say) and "yi-" (eat), and
    # for the longer stems "varsay-" (assume) and "yoksay-" (ignore).
    y_belongs_to_stem = stem in ("varsay", "yoksay") or (len(vowels) == 1 and stem not in ("diy", "yiy"))
    stem_end = ending.start()
    if re.search(r"[aeıiuü]y\Z", stem) and not y_belongs_to_stem:
        stem_end -= 2
    vowel = _HIGH_VOWELS[vowels[-1]]
    if ending[1].isupper():
        vowel = vowel.replace("i", "İ").upper()
    return f"{word[:stem_end]}{vowel}{ending[2]}{word[ending.end() :]}"
