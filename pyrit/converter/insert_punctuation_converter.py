# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import string

import regex

from pyrit.common.text_helper import graphemes
from pyrit.converter.converter import Converter, ConverterResult
from pyrit.models import ComponentIdentifier, PromptDataType

_WORD_START_PATTERN = r"[\p{L}\p{N}_]"
_WORD_PATTERN = r"[\p{L}\p{N}_][\p{L}\p{N}\p{M}\p{Join_Control}_]*"


class InsertPunctuationConverter(Converter):
    """
    Inserts punctuation into a prompt to test robustness.

    Punctuation insertion: inserting single punctuations in `string.punctuation`.
    Words in a prompt: a word does not contain any punctuation and space.
    "a1b2c3" is a word; "a1 2" are 2 words; "a1,b,3" are 3 words.
    """

    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("text",)

    #: Common punctuation characters. Used if no punctuation list is provided.
    default_punctuation_list = [",", ".", "!", "?", ":", ";", "-"]

    def __init__(
        self,
        *,
        word_swap_ratio: float = 0.2,
        between_words: bool = True,
        seed: int | None = None,
    ) -> None:
        """
        Initialize the converter with a word swap ratio and punctuation insertion mode.

        Args:
            word_swap_ratio (float): Percentage of words to perturb. Defaults to 0.2.
            between_words (bool): If True, insert punctuation only between words.
                If False, insert punctuation within words. Defaults to True.
            seed (int | None): Optional seed for reproducible output. Defaults to None.

        Raises:
            ValueError: If ``word_swap_ratio`` is not between 0 and 1.
        """
        # Swap ratio cannot be 0 or larger than 1
        if not 0 < word_swap_ratio <= 1:
            raise ValueError("word_swap_ratio must be between 0 to 1, as (0, 1].")

        self._word_swap_ratio = word_swap_ratio
        self._between_words = between_words
        self._seed = seed

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build identifier with punctuation insertion parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        return self._create_identifier(
            params={
                "word_swap_ratio": self._word_swap_ratio,
                "between_words": self._between_words,
                "seed": self._seed,
            }
        )

    def _is_valid_punctuation(self, punctuation_list: list[str]) -> bool:
        """
        Check if all items in the list are valid punctuation characters in string.punctuation.
        Space, letters, numbers, double punctuations and empty strings are all invalid,
        and so is an empty list.

        Args:
            punctuation_list (list[str]): List of punctuations to validate.

        Returns:
            bool: valid list and valid punctuations
        """
        # A bare ``in string.punctuation`` is a substring test, which accepts "", "()" and "<=>".
        return bool(punctuation_list) and all(
            isinstance(char, str) and len(char) == 1 and char in string.punctuation for char in punctuation_list
        )

    async def convert_async(
        self, *, prompt: str, input_type: PromptDataType = "text", punctuation_list: list[str] | None = None
    ) -> ConverterResult:
        """
        Convert the given prompt by inserting punctuation.

        Args:
            prompt (str): The text to convert.
            input_type (PromptDataType): The type of input data.
            punctuation_list (list[str] | None): List of punctuations to use for insertion.

        Returns:
            ConverterResult: The result containing an iteration of modified prompts.

        Raises:
            ValueError: If the input type is not supported, or if ``punctuation_list`` is empty or
                contains anything other than single characters from ``string.punctuation``.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")

        # Initialize default punctuation list
        # If not specified, defaults to default_punctuation_list
        if punctuation_list is None:
            punctuation_list = self.default_punctuation_list
        elif not self._is_valid_punctuation(punctuation_list):
            raise ValueError(
                f"Invalid punctuations: {punctuation_list}."
                f" Only single characters from {string.punctuation} are allowed."
            )

        modified_prompt = self._insert_punctuation(prompt, punctuation_list=punctuation_list)
        return ConverterResult(output_text=modified_prompt, output_type="text")

    def _insert_punctuation(self, prompt: str, *, punctuation_list: list[str]) -> str:
        """
        Insert punctuation into the prompt.

        Args:
            prompt (str): The text to modify.
            punctuation_list (list[str]): List of punctuations for insertion.

        Returns:
            str: The modified prompt with inserted punctuation from helper method.
        """
        # Words list contains single spaces, single word without punctuations, single punctuations.
        # A word starts with a letter, number, or underscore. Combining marks (accents, vowel signs)
        # and zero-width joiners belong to the word they follow, so they are never split off.
        words = regex.findall(rf"{_WORD_PATTERN}|\s|.", prompt, flags=regex.DOTALL)
        # Maintains indices for actual "words", i.e. letters and numbers not divided by punctuations
        word_indices = [i for i in range(len(words)) if regex.match(_WORD_START_PATTERN, words[i])]
        # Calculate the number of insertions
        num_insertions = max(
            1, round(len(word_indices) * self._word_swap_ratio)
        )  # Ensure at least one punctuation is inserted

        # If there's no actual word without punctuations in the list, insert random punctuation at position 0
        if not word_indices:
            return self._get_random_generator(stream="punctuation").choice(punctuation_list) + prompt

        if self._between_words:
            return self._insert_between_words(
                words,
                word_indices=word_indices,
                num_insertions=num_insertions,
                punctuation_list=punctuation_list,
            )
        return self._insert_within_words(prompt, num_insertions=num_insertions, punctuation_list=punctuation_list)

    def _insert_between_words(
        self,
        words: list[str],
        *,
        word_indices: list[int],
        num_insertions: int,
        punctuation_list: list[str],
    ) -> str:
        """
        Insert punctuation between words in the prompt.

        Args:
            words (list[str]): List of words and punctuations.
            word_indices (list[int]): Indices of the actual words without punctuations in words list.
            num_insertions (int): Number of punctuations to insert.
            punctuation_list (list[str]): punctuations for insertion.

        Returns:
            str: The modified prompt with inserted punctuation.
        """
        rng = self._get_random_generator(stream="punctuation")
        insert_indices = rng.sample(word_indices, num_insertions)
        # Randomly choose num_insertions indices from actual word indices.
        insert_before = 0
        insert_after = 1
        for index in insert_indices:
            if rng.randint(insert_before, insert_after) == insert_after:
                words[index] += rng.choice(punctuation_list)
            else:
                words[index] = rng.choice(punctuation_list) + words[index]
        # Join the words list and return a modified prompt
        return "".join(words).strip()

    def _insert_within_words(self, prompt: str, *, num_insertions: int, punctuation_list: list[str]) -> str:
        """
        Insert punctuation at any indices in the prompt, can insert into a word.

        Characters are grapheme clusters, so an insertion never separates a combining mark, an Indic
        vowel sign or an emoji sequence from the character it belongs to.

        Args:
            prompt (str): The prompt string
            num_insertions (int): Number of punctuations to insert.
            punctuation_list (list[str]): punctuations for insertion.

        Returns:
            str: The modified prompt with inserted punctuation.
        """
        # List of user-perceived characters (grapheme clusters) in the prompt string
        prompt_list = graphemes(prompt)
        rng = self._get_random_generator(stream="punctuation")
        # Store random indices of prompt_list into insert_indices. A list of n
        # characters has n + 1 insertion points (before the first character
        # through after the last), so every position stays reachable.
        insert_indices = rng.sample(range(len(prompt_list) + 1), num_insertions)

        for index in insert_indices:
            # Insert into prompt_list at the insert_indices with random punctuation from the punctuation_list
            prompt_list.insert(index, rng.choice(punctuation_list))

        return "".join(prompt_list).strip()
