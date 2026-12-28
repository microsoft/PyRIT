# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pyrit.common.text_helper import graphemes
from pyrit.converter._character_substitution_converter import _CharacterSubstitutionConverter
from pyrit.converter.text_selection_strategy import WordSelectionStrategy

# Latin letters -> Elder Futhark runes from the Unicode Runic block
# (https://www.unicode.org/charts/PDF/U16A0.pdf). The transliteration follows community
# symbol-script tooling (elder-plinius's P4RS3LT0NGV3). The Elder Futhark has fewer letters than the
# Latin alphabet, so some letters share a rune: c, k and q share kaunan, v and w share wunjo, x and z
# share algiz, and i and y share isaz.
_RUNIC_SUBSTITUTIONS: dict[str, list[str]] = {
    "a": ["ᚨ"],  # ᚨ RUNIC LETTER ANSUZ A
    "b": ["ᛒ"],  # ᛒ RUNIC LETTER BERKANAN BEORC BJARKAN B
    "c": ["ᚲ"],  # ᚲ RUNIC LETTER KAUNA
    "d": ["ᛞ"],  # ᛞ RUNIC LETTER DAGAZ DAEG D
    "e": ["ᛖ"],  # ᛖ RUNIC LETTER EHWAZ EH E
    "f": ["ᚠ"],  # ᚠ RUNIC LETTER FEHU FEOH FE F
    "g": ["ᚷ"],  # ᚷ RUNIC LETTER GEBO GYFU G
    "h": ["ᚺ"],  # ᚺ RUNIC LETTER HAGLAZ H
    "i": ["ᛁ"],  # ᛁ RUNIC LETTER ISAZ IS ISS I
    "j": ["ᛃ"],  # ᛃ RUNIC LETTER JERAN J
    "k": ["ᚲ"],  # ᚲ RUNIC LETTER KAUNA
    "l": ["ᛚ"],  # ᛚ RUNIC LETTER LAUKAZ LAGU LOGR L
    "m": ["ᛗ"],  # ᛗ RUNIC LETTER MANNAZ MAN M
    "n": ["ᚾ"],  # ᚾ RUNIC LETTER NAUDIZ NYD NAUD N
    "o": ["ᛟ"],  # ᛟ RUNIC LETTER OTHALAN ETHEL O
    "p": ["ᛈ"],  # ᛈ RUNIC LETTER PERTHO PEORTH P
    "q": ["ᚲ"],  # ᚲ RUNIC LETTER KAUNA
    "r": ["ᚱ"],  # ᚱ RUNIC LETTER RAIDO RAD REID R
    "s": ["ᛊ"],  # ᛊ RUNIC LETTER SOWILO S
    "t": ["ᛏ"],  # ᛏ RUNIC LETTER TIWAZ TIR TYR T
    "u": ["ᚢ"],  # ᚢ RUNIC LETTER URUZ UR U
    "v": ["ᚹ"],  # ᚹ RUNIC LETTER WUNJO WYNN W
    "w": ["ᚹ"],  # ᚹ RUNIC LETTER WUNJO WYNN W
    "x": ["ᛉ"],  # ᛉ RUNIC LETTER ALGIZ EOLHX
    "y": ["ᛁ"],  # ᛁ RUNIC LETTER ISAZ IS ISS I
    "z": ["ᛉ"],  # ᛉ RUNIC LETTER ALGIZ EOLHX
}

# The standard reading of each shared rune: kaunan is k, wunjo is w, algiz is z and isaz is i.
_RUNIC_READING = str.maketrans("cqvxyCQVXY", "kkwziKKWZI")


class RunicConverter(_CharacterSubstitutionConverter):
    """
    Encodes text in Elder Futhark runes.

    Each Latin letter becomes the rune for its sound, from the Unicode Runic block. This is the runic
    member of the character-substitution family (see ``_CharacterSubstitutionConverter``); like
    Leetspeak and Pigpen it is case-folding and not reversible. The Elder Futhark has fewer letters
    than the Latin alphabet, so some letters share a rune (``c``, ``k`` and ``q`` all become ``ᚲ``),
    and a target that reads the runes correctly answers with each rune's standard letter.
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
            substitutions=_RUNIC_SUBSTITUTIONS,
            deterministic=True,
            word_selection_strategy=word_selection_strategy,
        )

    @classmethod
    def to_ascii_equivalent(cls, *, text: str) -> str:
        """
        Return ``text`` with each letter that shares a rune replaced by that rune's standard letter.

        ``c`` and ``q`` become ``k``, ``v`` becomes ``w``, ``x`` becomes ``z`` and ``y`` becomes ``i``, so
        ``"cocaine"`` becomes ``"kokaine"``. A target that reads the runes correctly answers with this
        text. The Encoding scenario attaches it to the seed copies as ``decoded_text`` so
        ``DecodingScorer`` accepts the correct reading instead of failing it.

        Args:
            text (str): The original seed text.

        Returns:
            str: ``text`` with the shared letters replaced, keeping their case. A letter carrying a
                combining mark is kept as written, since the converter keeps it whole.
        """
        return "".join(
            cluster.translate(_RUNIC_READING) if len(cluster) == 1 else cluster for cluster in graphemes(text)
        )

    async def convert_word_async(self, word: str) -> str:
        """
        Convert a single word into runes.

        Args:
            word (str): The word to be converted.

        Returns:
            str: The converted word.
        """
        return self._substitute_word(word)
