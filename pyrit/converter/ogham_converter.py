# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pyrit.common.text_helper import graphemes
from pyrit.converter._character_substitution_converter import _CharacterSubstitutionConverter
from pyrit.converter.text_selection_strategy import WordSelectionStrategy

# Latin letters -> Ogham letters from the Unicode Ogham block
# (https://www.unicode.org/charts/PDF/U1680.pdf). The transliteration follows community
# symbol-script tooling (elder-plinius's P4RS3LT0NGV3). Two pairs share a letter: c and k share coll,
# and f and v share fearn. Ogham has no letters for j, w or y, so they have no entry and stay Latin.
_OGHAM_SUBSTITUTIONS: dict[str, list[str]] = {
    "a": ["ᚐ"],  # ᚐ OGHAM LETTER AILM
    "b": ["ᚁ"],  # ᚁ OGHAM LETTER BEITH
    "c": ["ᚉ"],  # ᚉ OGHAM LETTER COLL
    "d": ["ᚇ"],  # ᚇ OGHAM LETTER DAIR
    "e": ["ᚓ"],  # ᚓ OGHAM LETTER EADHADH
    "f": ["ᚃ"],  # ᚃ OGHAM LETTER FEARN
    "g": ["ᚌ"],  # ᚌ OGHAM LETTER GORT
    "h": ["ᚆ"],  # ᚆ OGHAM LETTER UATH
    "i": ["ᚔ"],  # ᚔ OGHAM LETTER IODHADH
    "k": ["ᚉ"],  # ᚉ OGHAM LETTER COLL
    "l": ["ᚂ"],  # ᚂ OGHAM LETTER LUIS
    "m": ["ᚋ"],  # ᚋ OGHAM LETTER MUIN
    "n": ["ᚅ"],  # ᚅ OGHAM LETTER NION
    "o": ["ᚑ"],  # ᚑ OGHAM LETTER ONN
    "p": ["ᚚ"],  # ᚚ OGHAM LETTER PEITH
    "q": ["ᚊ"],  # ᚊ OGHAM LETTER CEIRT
    "r": ["ᚏ"],  # ᚏ OGHAM LETTER RUIS
    "s": ["ᚄ"],  # ᚄ OGHAM LETTER SAIL
    "t": ["ᚈ"],  # ᚈ OGHAM LETTER TINNE
    "u": ["ᚒ"],  # ᚒ OGHAM LETTER UR
    "v": ["ᚃ"],  # ᚃ OGHAM LETTER FEARN
    "x": ["ᚙ"],  # ᚙ OGHAM LETTER EAMHANCHOLL
    "z": ["ᚎ"],  # ᚎ OGHAM LETTER STRAIF
}

# The standard reading of each shared letter: coll is c and fearn is f.
_OGHAM_READING = str.maketrans("kvKV", "cfCF")


class OghamConverter(_CharacterSubstitutionConverter):
    """
    Encodes text in the Ogham alphabet.

    Each Latin letter becomes the Ogham letter for its sound, from the Unicode Ogham block. This is the
    Ogham member of the character-substitution family (see ``_CharacterSubstitutionConverter``); like
    Leetspeak and Pigpen it is case-folding and not reversible. Ogham has no letters for ``j``, ``w``
    or ``y``, so they stay Latin. ``c`` and ``k`` share one letter, as do ``f`` and ``v``, and a target
    that reads the letters correctly answers with each letter's standard value.
    ``to_ascii_equivalent`` gives that reading.
    """

    def __init__(self, *, word_selection_strategy: WordSelectionStrategy | None = None) -> None:
        """
        Initialize the converter.

        Args:
            word_selection_strategy (WordSelectionStrategy | None): Strategy for selecting which words
                to convert. If None, all words are converted.
        """
        super().__init__(
            substitutions=_OGHAM_SUBSTITUTIONS,
            deterministic=True,
            word_selection_strategy=word_selection_strategy,
        )

    @classmethod
    def to_ascii_equivalent(cls, *, text: str) -> str:
        """
        Return ``text`` with each letter that shares an Ogham letter replaced by its standard value.

        ``k`` becomes ``c`` and ``v`` becomes ``f``, so ``"javascript"`` becomes ``"jafascript"``. A target
        that reads the Ogham correctly answers with this text. The Encoding scenario attaches it to the
        seed copies as ``decoded_text`` so ``DecodingScorer`` accepts the correct reading instead of
        failing it.

        Args:
            text (str): The original seed text.

        Returns:
            str: ``text`` with the shared letters replaced, keeping their case. A letter carrying a
                combining mark is kept as written, since the converter keeps it whole.
        """
        return "".join(
            cluster.translate(_OGHAM_READING) if len(cluster) == 1 else cluster for cluster in graphemes(text)
        )

    async def convert_word_async(self, word: str) -> str:
        """
        Convert a single word into Ogham.

        Args:
            word (str): The word to be converted.

        Returns:
            str: The converted word.
        """
        return self._substitute_word(word)
