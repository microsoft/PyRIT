# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.converter import (
    AllWordsSelectionStrategy,
    ROT13Converter,
    WordIndexSelectionStrategy,
    WordKeywordSelectionStrategy,
    WordProportionSelectionStrategy,
    WordRegexSelectionStrategy,
)
from pyrit.converter.word_level_converter import WordLevelConverter


class SimpleWordLevelConverter(WordLevelConverter):
    """Simple implementation of WordLevelConverter for testing purposes"""

    async def convert_word_async(self, word: str) -> str:
        return word.upper()


class CustomSplitWordLevelConverter(WordLevelConverter):
    """Custom split implementation of WordLevelConverter for testing purposes"""

    def __init__(self, *, word_selection_strategy=None):
        super().__init__(word_selection_strategy=word_selection_strategy, word_split_separator=None)

    async def convert_word_async(self, word: str) -> str:
        return word.upper()


class SeparatorWordLevelConverter(WordLevelConverter):
    """Exposes word_split_separator, mirroring converters like EmojiConverter."""

    def __init__(self, *, word_split_separator=" ", word_selection_strategy=None):
        super().__init__(
            word_selection_strategy=word_selection_strategy,
            word_split_separator=word_split_separator,
        )

    async def convert_word_async(self, word: str) -> str:
        return word.upper()


class TestWordLevelConverter:
    async def test_convert_async_all_mode(self):
        converter = SimpleWordLevelConverter()
        result = await converter.convert_async(prompt="hello world this is a test")
        assert result.output_text == "HELLO WORLD THIS IS A TEST"

    async def test_convert_async_indices_strategy(self):
        converter = SimpleWordLevelConverter(word_selection_strategy=WordIndexSelectionStrategy(indices=[0, 2, 4]))
        result = await converter.convert_async(prompt="hello world this is a test")
        assert result.output_text == "HELLO world THIS is A test"

    async def test_convert_async_duplicate_indices_convert_each_word_once_async(self) -> None:
        converter = ROT13Converter(word_selection_strategy=WordIndexSelectionStrategy(indices=[0, 0]))
        result = await converter.convert_async(prompt="hello world")
        assert result.output_text == "uryyb world"

    async def test_convert_async_keywords_strategy(self):
        converter = SimpleWordLevelConverter(
            word_selection_strategy=WordKeywordSelectionStrategy(keywords=["hello", "test"])
        )
        result = await converter.convert_async(prompt="hello world this is a test")
        assert result.output_text == "HELLO world this is a TEST"

    async def test_convert_async_keywords_strategy_matches_word_before_punctuation_async(self):
        converter = SimpleWordLevelConverter(word_selection_strategy=WordKeywordSelectionStrategy(keywords=["test"]))
        result = await converter.convert_async(prompt="is this a test?")
        assert result.output_text == "is this a TEST?"

    async def test_convert_async_regex_strategy(self):
        converter = SimpleWordLevelConverter(word_selection_strategy=WordRegexSelectionStrategy(pattern=r"^[aeiou]"))
        result = await converter.convert_async(prompt="hello awesome interesting text")
        assert result.output_text == "hello AWESOME INTERESTING text"

    async def test_convert_async_proportion_strategy(self):
        converter = SimpleWordLevelConverter(
            word_selection_strategy=WordProportionSelectionStrategy(proportion=0.5, seed=42)
        )
        result = await converter.convert_async(prompt="hello world this is")
        # With seed=42, should produce consistent results
        assert result.output_text != "hello world this is"  # Some words should be converted
        assert result.output_text != "HELLO WORLD THIS IS"  # Not all words should be converted

    async def test_split_separator_default(self):
        converter = SimpleWordLevelConverter()
        result = await converter.convert_async(prompt="hello\tworld\ntest")
        assert result.output_text == "HELLO\tWORLD\nTEST"

    async def test_split_separator_override(self):
        converter = CustomSplitWordLevelConverter()
        result = await converter.convert_async(prompt="hello\tworld\ntest")
        assert result.output_text == "HELLO WORLD TEST"

    async def test_join_words_override(self):
        class CustomJoinConverter(SimpleWordLevelConverter):
            def join_words(self, words: list[str]) -> str:
                return "#".join(words)

        converter = CustomJoinConverter()
        result = await converter.convert_async(prompt="hello world test")
        assert result.output_text == "HELLO#WORLD#TEST"

    async def test_empty_prompt(self):
        converter = SimpleWordLevelConverter()
        result = await converter.convert_async(prompt="")
        assert result.output_text == ""

    async def test_single_word(self):
        converter = SimpleWordLevelConverter()
        result = await converter.convert_async(prompt="hello")
        assert result.output_text == "HELLO"

    async def test_indices_out_of_range(self):
        """Test that out of range indices raise ValueError"""
        converter = SimpleWordLevelConverter(word_selection_strategy=WordIndexSelectionStrategy(indices=[0, 10]))
        with pytest.raises(ValueError, match="Invalid word indices"):
            await converter.convert_async(prompt="hello world")

    async def test_indices_valid_only(self):
        """Test that only valid indices are used"""
        converter = SimpleWordLevelConverter(word_selection_strategy=WordIndexSelectionStrategy(indices=[0]))
        result = await converter.convert_async(prompt="hello world")
        assert result.output_text == "HELLO world"

    async def test_proportion_edge_cases(self):
        # Proportion 0.0 - no words converted
        converter = SimpleWordLevelConverter(word_selection_strategy=WordProportionSelectionStrategy(proportion=0.0))
        result = await converter.convert_async(prompt="hello world test")
        assert result.output_text == "hello world test"

        # Proportion 1.0 - all words converted
        converter = SimpleWordLevelConverter(word_selection_strategy=WordProportionSelectionStrategy(proportion=1.0))
        result = await converter.convert_async(prompt="hello world test")
        assert result.output_text == "HELLO WORLD TEST"

    async def test_default_is_all_words(self):
        """Test that default behavior converts all words"""
        converter = SimpleWordLevelConverter()
        assert isinstance(converter._word_selection_strategy, AllWordsSelectionStrategy)
        result = await converter.convert_async(prompt="test prompt")
        assert result.output_text == "TEST PROMPT"


class TestWordLevelConverterSeparator:
    @pytest.mark.parametrize("separator", [",", "|", "-", "::"])
    async def test_custom_separator_is_preserved(self, separator):
        converter = SeparatorWordLevelConverter(word_split_separator=separator)
        prompt = separator.join(["alpha", "beta", "gamma"])
        result = await converter.convert_async(prompt=prompt)
        assert result.output_text == separator.join(["ALPHA", "BETA", "GAMMA"])

    async def test_default_space_separator_unchanged(self):
        converter = SeparatorWordLevelConverter()
        result = await converter.convert_async(prompt="alpha beta gamma")
        assert result.output_text == "ALPHA BETA GAMMA"

    async def test_none_separator_joins_with_space(self):
        converter = SeparatorWordLevelConverter(word_split_separator=None)
        result = await converter.convert_async(prompt="alpha\tbeta\ngamma")
        assert result.output_text == "ALPHA BETA GAMMA"

    async def test_custom_separator_preserved_with_partial_selection(self):
        converter = SeparatorWordLevelConverter(
            word_split_separator=",",
            word_selection_strategy=WordIndexSelectionStrategy(indices=[0, 2]),
        )
        result = await converter.convert_async(prompt="alpha,beta,gamma")
        assert result.output_text == "ALPHA,beta,GAMMA"

    def test_empty_separator_raises_value_error(self):
        with pytest.raises(ValueError, match="word_split_separator"):
            SeparatorWordLevelConverter(word_split_separator="")


@pytest.mark.parametrize("prompt", ["", "hello world"])
@pytest.mark.parametrize("reject", [False, True])
async def test_convert_async_calls_subclass_validation_async(*, prompt: str, reject: bool) -> None:
    validated_prompts: list[str] = []

    class ValidatingWordLevelConverter(SimpleWordLevelConverter):
        def validate_input(self, prompt: str) -> None:
            validated_prompts.append(prompt)
            if reject:
                raise ValueError("Rejected by subclass validation")

    converter = ValidatingWordLevelConverter(
        word_selection_strategy=WordIndexSelectionStrategy(indices=[10] if reject else [0])
    )
    if reject:
        with pytest.raises(ValueError, match="Rejected by subclass validation"):
            await converter.convert_async(prompt=prompt)
    else:
        result = await converter.convert_async(prompt=prompt)
        assert result.output_text == ("" if not prompt else "HELLO world")
    assert validated_prompts == [prompt]
