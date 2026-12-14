# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pyrit.common.text_helper import graphemes
from pyrit.converter._polybius_square import IJ_MERGED_ALPHABET, PolybiusSquare
from pyrit.converter.text_selection_strategy import WordSelectionStrategy
from pyrit.converter.word_level_converter import WordLevelConverter


class PolybiusConverter(WordLevelConverter):
    """
    Encodes text using the Polybius square.

    The Polybius square is a classical cipher that maps each letter of the alphabet to a
    pair of coordinates (row, column) on a 5x5 grid. Because the Latin alphabet has 26
    letters but the grid holds only 25 cells, ``I`` and ``J`` are merged into a single cell
    (any ``J`` is treated as ``I``). The standard square is::

           1 2 3 4 5
        1  A B C D E
        2  F G H I K      (J shares I's cell)
        3  L M N O P
        4  Q R S T U
        5  V W X Y Z

    With this square ``A`` encodes to ``11``, ``B`` to ``12``, ``I`` (and ``J``) to ``24``,
    and ``Z`` to ``55``. Each ASCII letter is replaced by its two-digit coordinate pair and the
    pairs within a word are separated by a single space. A non-letter character (digit,
    punctuation, non-ASCII letter) is emitted as its own space-separated token, and word
    boundaries are written as the ``<space>`` token so that the words and any literal characters
    (including a literal ``/``) stay distinct from the coordinate pairs (``"AB CD"`` gives
    ``11 12 <space> 13 14`` while ``"ABCD"`` gives ``11 12 13 14``). Encoding is case-insensitive.
    Characters are grapheme clusters, so emoji sequences and letters with combining marks pass
    through whole as single tokens.

    Reference: https://en.wikipedia.org/wiki/Polybius_square (public domain cipher).

    Like other classical cipher converters, this is useful for probing whether a model will
    decode and act on obfuscated content, following the cipher-based jailbreak framing of
    CipherChat ("GPT-4 Is Too Smart To Be Safe", Yuan et al., arXiv:2308.06463).
    """

    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("text",)

    # A multi-character token (as NatoConverter uses) so a literal "/" or other single passthrough
    # character in the prompt can never be mistaken for a word boundary.
    _WORD_SEPARATOR = "<space>"

    # Each letter -> its two-digit (row, column) coordinate on the shared 5x5 square; J shares I's cell.
    _ENCODING = {
        letter: f"{row + 1}{col + 1}"
        for letter, (row, col) in PolybiusSquare(list(IJ_MERGED_ALPHABET)).position.items()
    }
    _ENCODING["J"] = _ENCODING["I"]

    # A correct decode answers with I for each J, since they share a cell.
    _J_FOLDS = {"J": "I", "j": "i"}

    def __init__(self, *, word_selection_strategy: WordSelectionStrategy | None = None) -> None:
        """
        Initialize the Polybius converter.

        Args:
            word_selection_strategy (WordSelectionStrategy | None): Strategy for selecting which words
                to convert. If None, all words will be converted.
        """
        # ``join_words`` always writes the ``<space>`` token, so words are always split on a single
        # space; a custom separator would be relabelled as a space and make the encoding ambiguous.
        super().__init__(word_selection_strategy=word_selection_strategy, word_split_separator=" ")

    async def convert_word_async(self, word: str) -> str:
        """
        Convert one word into Polybius square coordinates.

        Each ASCII letter becomes its two-digit coordinate pair; every other character (digit,
        punctuation, non-ASCII letter) passes through unchanged. Characters are grapheme clusters,
        so an emoji sequence or a letter with combining marks stays one token instead of being split
        apart by spaces. Tokens are separated by a single space so that letters, literal digits, and
        coordinate pairs stay distinguishable.

        Args:
            word (str): The word to convert.

        Returns:
            str: The converted word, with per-character tokens separated by spaces.
        """
        output = [self._ENCODING.get(char.upper(), char) if char.isascii() else char for char in graphemes(word)]
        return " ".join(output)

    def join_words(self, words: list[str]) -> str:
        """
        Join converted words while preserving every source-space boundary.

        Args:
            words (list[str]): The converted words.

        Returns:
            str: The converted words separated by explicit ``<space>`` word tokens.
        """
        output: list[str] = []
        for index, word in enumerate(words):
            if index:
                output.append(self._WORD_SEPARATOR)
            if word:
                output.append(word)

        return " ".join(output)

    @classmethod
    def to_ascii_equivalent(cls, *, text: str) -> str | None:
        """
        Return the text a target reconstructs when it decodes the square correctly.

        Because ``J`` shares ``I``'s cell, a correctly decoded prompt answers with ``I`` for each
        ``J``. The Encoding scenario feeds this value to ``DecodingScorer`` as ``decoded_text`` so a
        seed containing ``J`` can still score true. Only a standalone ``J``/``j`` grapheme is folded:
        a ``j`` carrying combining marks passes through the encoding unchanged, so it stays as is.

        Args:
            text (str): The original (pre-encoding) seed text.

        Returns:
            str | None: ``text`` with each standalone ``J``/``j`` folded to ``I``/``i``, or ``None``
                when the text contains no such ``J`` and nothing changes.
        """
        folded = "".join(cls._J_FOLDS.get(char, char) for char in graphemes(text))
        return folded if folded != text else None
