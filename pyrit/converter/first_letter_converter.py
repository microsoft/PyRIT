# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


from pyrit.common.text_helper import graphemes
from pyrit.converter.text_selection_strategy import WordSelectionStrategy
from pyrit.converter.word_level_converter import WordLevelConverter
from pyrit.models import ComponentIdentifier


class FirstLetterConverter(WordLevelConverter):
    """
    Replaces each word of the prompt with its first letter (or digit).
    Whitespace and words that do not contain any letter or digit are ignored.
    The letter or digit keeps what follows it in its grapheme cluster, so a letter carrying
    a combining mark (such as ``A`` + U+030A) keeps its mark.
    """

    def __init__(
        self,
        *,
        letter_separator: str = " ",
        word_selection_strategy: WordSelectionStrategy | None = None,
    ) -> None:
        """
        Initialize the converter with the specified letter separator and selection strategy.

        Args:
            letter_separator (str): The string used to join the first letters.
            word_selection_strategy (WordSelectionStrategy | None): Strategy for selecting which words to convert.
                If None, all words will be converted.
        """
        super().__init__(word_selection_strategy=word_selection_strategy, word_split_separator=None)
        self.letter_separator = letter_separator

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build identifier with first letter converter parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        params = dict(super()._build_identifier().params)
        if not params["word_selection_strategy_params"]:
            del params["word_selection_strategy_params"]
        params["letter_separator"] = self.letter_separator
        params["character_unit_version"] = 1
        return self._create_identifier(params=params)

    async def convert_word_async(self, word: str) -> str:
        """
        Convert a single word into the target format supported by the converter.

        Args:
            word (str): The word to be converted.

        Returns:
            str: The converted word.
        """
        for cluster in graphemes(word):
            start = next((index for index, char in enumerate(cluster) if char.isalnum()), None)
            if start is not None:
                # A Prepend character such as U+0600 clusters with the letter after it; like any other
                # non-alphanumeric character it is skipped, while the letter keeps its combining marks.
                return cluster[start:]
        return ""

    def join_words(self, words: list[str]) -> str:
        """
        Join the converted words using the specified letter separator.

        Args:
            words (list[str]): The list of converted words.

        Returns:
            str: The joined string of converted words.
        """
        cleaned_words = list(filter(None, words))
        return self.letter_separator.join(cleaned_words)
