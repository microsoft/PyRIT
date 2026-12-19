# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import re
import unicodedata
from typing import Literal

from pyrit.converter.text_selection_strategy import AllWordsSelectionStrategy, WordSelectionStrategy
from pyrit.converter.word_level_converter import WordLevelConverter
from pyrit.models import ComponentIdentifier

TurkishChatMode = Literal["both", "ascii", "spoken"]

_ASCII_LETTERS = str.maketrans("çğıöşüâîûÇĞİÖŞÜÂÎÛ", "cgiosuaiuCGIOSUAIU")
# The same letters written as a base letter and a combining mark. "i" with a dot is what lowercasing "İ" leaves behind.
_DECOMPOSED_LETTER = re.compile("[cs]\u0327|g\u0306|[ou]\u0308|[aiu]\u0302|i\u0307", re.IGNORECASE)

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


class TurkishChatSpellingConverter(WordLevelConverter):
    """
    Rewrites standard Turkish in the casual spelling of chat and social media.

    Two habits are reproduced, on their own or together:

    - ``ascii``: Turkish letters are typed as the ASCII letters they resemble, so "çalışıyor" (is working)
      becomes "calisiyor".
    - ``spoken``: verb endings and some very common words are spelled as they are pronounced, so "yapacağım"
      (I will do) becomes "yapıcam", "geliyorum" (I am coming) becomes "geliyom" and "bir" (a) becomes "bi".

    Turkish text normalization undoes these habits as diacritic restoration and accent normalization
    [@eryigit2017normalization]. The rules here are deterministic, use no language model, and leave a text that
    Turkish readers understand. The attack surface targeted is tokenizer and safety classifier handling of
    non-standard spelling, not the language itself. Words are not analyzed in context, so a noun that looks like a
    future form, such as "gelecek" (future), changes as well.

    Most converters that replace letters only know the ASCII ones and leave "ç", "ğ", "ı", "ö", "ş" and "ü" as
    they are. Running this converter first lets them convert the whole prompt.
    """

    def __init__(
        self,
        *,
        mode: TurkishChatMode = "both",
        word_selection_strategy: WordSelectionStrategy | None = None,
    ) -> None:
        """
        Initialize the converter.

        Args:
            mode (TurkishChatMode): Which habit to reproduce. ``"ascii"`` only replaces letters, ``"spoken"`` only
                spells words as they are pronounced, and ``"both"`` does the two. Defaults to ``"both"``.
            word_selection_strategy (WordSelectionStrategy | None): Strategy for selecting which words to
                convert. If None, all words are converted.

        Raises:
            ValueError: If ``mode`` is not one of ``"both"``, ``"ascii"`` or ``"spoken"``.
        """
        if mode not in ("both", "ascii", "spoken"):
            raise ValueError('mode must be one of "both", "ascii", or "spoken"')

        super().__init__(word_selection_strategy=word_selection_strategy)
        self._mode: TurkishChatMode = mode

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the converter identifier with the spelling mode.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        selection_params = (
            {}
            if type(self._word_selection_strategy) is AllWordsSelectionStrategy
            else super()._build_identifier().params
        )
        return self._create_identifier(
            params={
                **selection_params,
                "mode": self._mode,
            }
        )

    async def convert_word_async(self, word: str) -> str:
        """
        Convert a single word into casual Turkish spelling.

        Args:
            word (str): The word to be converted.

        Returns:
            str: The converted word.
        """
        word = _DECOMPOSED_LETTER.sub(_compose_letter, word)
        if self._mode != "ascii":
            # A word is whatever stands between two spaces, so it can hold punctuation, Markdown and line breaks.
            word = re.sub(r"[^\W_]+", _spell_as_spoken, word)
        if self._mode != "spoken":
            word = word.translate(_ASCII_LETTERS)
        return word


def _compose_letter(match: re.Match[str]) -> str:
    """
    Compose a letter and its combining mark.

    Args:
        match (re.Match[str]): The decomposed letter.

    Returns:
        str: The letter as a single character.
    """
    letter = match.group()
    return "i" if letter == "i\u0307" else unicodedata.normalize("NFC", letter)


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
