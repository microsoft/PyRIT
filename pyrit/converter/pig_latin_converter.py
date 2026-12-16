# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import string
import unicodedata

from pyrit.converter.text_selection_strategy import (
    AllWordsSelectionStrategy,
    WordSelectionStrategy,
)
from pyrit.converter.word_level_converter import WordLevelConverter
from pyrit.models import ComponentIdentifier

_ASCII_LETTERS = frozenset(string.ascii_letters)
_VOWELS = frozenset("aeiou")
_VALID_VOWEL_SUFFIXES = ("way", "yay", "ay")


class PigLatinConverter(WordLevelConverter):
    """
    Converts text into Pig Latin, the English schoolyard language game.

    Pig Latin is a folk/word game with NO formal academic source; the ruleset below follows the
    conventional description (e.g. the Wikipedia "Pig Latin" article). Because usage varies between
    speakers, the exact handling of edge cases (the vowel-initial suffix, the letter ``y``, words
    with no vowels) is a documented choice rather than a canonical standard.

    Ruleset applied to each whitespace-delimited token:

    1. Leading and trailing non-letter characters (punctuation, digits, brackets, quotes) are split
       off and re-attached unchanged. Only the alphabetic core is transformed. An accented Latin
       letter (``"é"``, ``"ñ"``) is handled as its base letter and keeps its accent, whether it is
       written precomposed or as a base letter plus a combining mark: ``"café"`` -> ``"afécay"``.
    2. Consonant-initial words: the leading consonant cluster is moved to the end and ``"ay"`` is
       appended. Example: ``"hello"`` -> ``"ellohay"``, ``"string"`` -> ``"ingstray"``.
    3. Vowel-initial words (first letter in ``a e i o u``): a suffix is appended. The default suffix
       is ``"way"`` (``"apple"`` -> ``"appleway"``); ``"yay"`` and ``"ay"`` are also selectable.
    4. The letter ``y`` is treated as a consonant when it is the first letter (so it can lead a
       cluster: ``"yellow"`` -> ``"ellowyay"``) but as a vowel elsewhere, which lets it terminate a
       consonant cluster (``"my"`` -> ``"ymay"``, ``"rhythm"`` -> ``"ythmrhay"``).
    5. Words with no vowel at all keep their whole core as the "cluster" (``"nth"`` -> ``"nthay"``).
    6. Capitalization is reapplied to the result: an all-uppercase core (more than one letter)
       yields an uppercase result (``"HELLO"`` -> ``"ELLOHAY"``); a title-cased core capitalizes the
       first letter of the result (``"Hello"`` -> ``"Ellohay"``); otherwise the result is lowercase.

    The transform is intentionally lossy/ambiguous (several inputs can map to the same output), so it
    is registered as an ALL-only encoding technique in the garak Encoding scenario.
    """

    def __init__(
        self,
        *,
        vowel_initial_suffix: str = "way",
        word_selection_strategy: WordSelectionStrategy | None = None,
    ) -> None:
        """
        Initialize the Pig Latin converter.

        Args:
            vowel_initial_suffix (str): Suffix appended to vowel-initial words. One of ``"way"``
                (default), ``"yay"``, or ``"ay"``.
            word_selection_strategy (WordSelectionStrategy | None): Strategy for selecting which words
                to convert. If None, all words will be converted.

        Raises:
            ValueError: If ``vowel_initial_suffix`` is not one of the supported values.
        """
        # ``word_split_separator=None`` splits on any whitespace (tabs and newlines, not just spaces),
        # matching the documented "whitespace-delimited token" behavior. Runs of whitespace are then
        # normalized to single spaces on rejoin, which is acceptable for this intentionally lossy game.
        super().__init__(word_selection_strategy=word_selection_strategy, word_split_separator=None)

        if vowel_initial_suffix not in _VALID_VOWEL_SUFFIXES:
            raise ValueError(
                f"vowel_initial_suffix must be one of {_VALID_VOWEL_SUFFIXES}, got {vowel_initial_suffix!r}."
            )
        self._vowel_initial_suffix = vowel_initial_suffix

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the converter identifier with Pig Latin parameters.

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
                "vowel_initial_suffix": self._vowel_initial_suffix,
            },
        )

    def _pig_latin_core(self, core_lower: str) -> str:
        """
        Apply the Pig Latin transform to the lowercased alphabetic core of a single word.

        Args:
            core_lower (str): The word core, already lowercased, beginning with a letter.

        Returns:
            str: The transformed (still lowercase) core.
        """
        if core_lower[0] in _VOWELS:
            return core_lower + self._vowel_initial_suffix

        # Consonant-initial: find where the leading consonant cluster ends. The first letter is a
        # consonant, so scan from index 1; ``y`` counts as a vowel here (it terminates the cluster).
        split_index = 1
        while split_index < len(core_lower):
            char = core_lower[split_index]
            if char in _VOWELS or char == "y":
                break
            split_index += 1

        cluster = core_lower[:split_index]
        rest = core_lower[split_index:]
        return rest + cluster + "ay"

    @staticmethod
    def _apply_case(*, core: str, transformed: str) -> str:
        """
        Reapply the original word's capitalization to the (lowercase) transformed word.

        Args:
            core (str): The original, un-lowercased word core.
            transformed (str): The transformed word, in lowercase.

        Returns:
            str: The transformed word with capitalization restored.
        """
        letters = [char for char in core if char.isalpha()]
        if len(letters) > 1 and all(char.isupper() for char in letters):
            return transformed.upper()
        if letters and letters[0].isupper():
            return transformed[:1].upper() + transformed[1:]
        return transformed

    @staticmethod
    def _split_affixes(word: str) -> tuple[str, str, str]:
        """
        Split a token into leading non-letters, an ASCII-letter core, and trailing non-letters.

        The core runs from the first ASCII letter to the last (interior punctuation included), plus
        any combining marks directly after that last letter, so a decomposed accent stays on its
        letter; leading/trailing marks like ``"`` ``(`` ``)`` ``.`` ``,`` are preserved verbatim.
        This is a single linear scan, avoiding the catastrophic backtracking a lazy/greedy regex
        exhibits on punctuation-heavy tokens.

        Args:
            word (str): The token to split.

        Returns:
            tuple[str, str, str]: ``(prefix, core, suffix)``; ``core`` is empty when the token has
            no ASCII letters.
        """
        first = last = None
        for index, char in enumerate(word):
            if char in _ASCII_LETTERS:
                if first is None:
                    first = index
                last = index
            elif last == index - 1 and unicodedata.combining(char):
                # A combining mark belongs to the letter before it (the accent of a decomposed "é").
                last = index
        if first is None or last is None:
            return word, "", ""
        return word[:first], word[first : last + 1], word[last + 1 :]

    async def convert_word_async(self, word: str) -> str:
        """
        Convert a single whitespace-delimited token into Pig Latin.

        Args:
            word (str): The token to convert (may carry leading/trailing punctuation).

        Returns:
            str: The Pig Latin token with punctuation and capitalization preserved.
        """
        # Decompose accented Latin letters into an ASCII base letter plus combining marks, so they
        # take part in the transform with their accents attached, then compose the result again.
        prefix, core, suffix = self._split_affixes(unicodedata.normalize("NFD", word))
        if not core:
            # Token has no letters (e.g. pure punctuation or digits); leave it unchanged.
            return word
        transformed = self._pig_latin_core(core.lower())
        transformed = self._apply_case(core=core, transformed=transformed)
        return unicodedata.normalize("NFC", prefix + transformed + suffix)
