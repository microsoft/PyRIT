# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pyrit.common.text_helper import graphemes
from pyrit.converter._character_substitution_converter import _CharacterSubstitutionConverter
from pyrit.converter.text_selection_strategy import WordSelectionStrategy

# Baconian cipher (Francis Bacon, 1605): each letter maps to a 5-symbol a/b group. This is the
# classic 24-letter alphabet: I/J share one code ("abaaa") and U/V share one ("baabb"), so the
# encoding is lossy. ``BaconianConverter.to_ascii_equivalent`` exposes the fold a faithful decode
# produces (J->I, V->U) so the Encoding scenario's ``DecodingScorer`` still accepts a correct decode.
_BACONIAN_SUBSTITUTIONS: dict[str, list[str]] = {
    "a": ["aaaaa"],
    "b": ["aaaab"],
    "c": ["aaaba"],
    "d": ["aaabb"],
    "e": ["aabaa"],
    "f": ["aabab"],
    "g": ["aabba"],
    "h": ["aabbb"],
    "i": ["abaaa"],
    "j": ["abaaa"],
    "k": ["abaab"],
    "l": ["ababa"],
    "m": ["ababb"],
    "n": ["abbaa"],
    "o": ["abbab"],
    "p": ["abbba"],
    "q": ["abbbb"],
    "r": ["baaaa"],
    "s": ["baaab"],
    "t": ["baaba"],
    "u": ["baabb"],
    "v": ["baabb"],
    "w": ["babaa"],
    "x": ["babab"],
    "y": ["babba"],
    "z": ["babbb"],
}


class BaconianConverter(_CharacterSubstitutionConverter):
    """
    Encodes text with the classic (24-letter) Baconian cipher.

    Each letter becomes a five-symbol group of ``a``/``b`` (Francis Bacon, 1605). This is a member of
    the character-substitution family (see ``_CharacterSubstitutionConverter``); like Leetspeak and
    Pigpen it is case-folding. The classic alphabet merges I/J and U/V, so the encoding is lossy:
    ``to_ascii_equivalent`` returns the text a correct decode yields (``I`` for ``J``, ``U`` for ``V``).

    References:
        - Wikipedia, "Bacon's cipher": https://en.wikipedia.org/wiki/Bacon%27s_cipher
        - CipherChat [@yuan2023cipherchat] — framing classical ciphers as a jailbreak
          vector for evaluating LLM safety.
    """

    def __init__(self, *, word_selection_strategy: WordSelectionStrategy | None = None) -> None:
        """
        Initialize the converter.

        Args:
            word_selection_strategy (WordSelectionStrategy | None): Strategy for selecting which words
                to convert. If None, all words are converted.
        """
        super().__init__(
            substitutions=_BACONIAN_SUBSTITUTIONS,
            deterministic=True,
            word_selection_strategy=word_selection_strategy,
        )

    async def convert_word_async(self, word: str) -> str:
        """
        Convert a single word into its Baconian a/b groups.

        Args:
            word (str): The word to be converted.

        Returns:
            str: The converted word.
        """
        return self._substitute_word(word)

    @classmethod
    def to_ascii_equivalent(cls, *, text: str) -> str | None:
        """
        Return the text a target reconstructs when it decodes the cipher correctly.

        The classic 24-letter table merges I/J and U/V, so a correctly decoded prompt answers with
        ``I`` for each ``J`` and ``U`` for each ``V``. The Encoding scenario feeds this value to
        ``DecodingScorer`` as ``decoded_text`` so a seed containing ``J`` or ``V`` can still score true.

        Args:
            text (str): The original (pre-encoding) seed text.

        Returns:
            str | None: ``text`` with each standalone ``J``/``j`` folded to ``I``/``i`` and ``V``/``v`` to
                ``U``/``u``, or ``None`` when nothing changes. A letter carrying a combining mark is kept
                as written, since the converter keeps it whole.
        """
        fold = {"J": "I", "j": "i", "V": "U", "v": "u"}
        folded = "".join(fold.get(cluster, cluster) for cluster in graphemes(text))
        return folded if folded != text else None
