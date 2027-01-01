# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import codecs

from pyrit.common.text_helper import graphemes
from pyrit.converter.word_level_converter import WordLevelConverter


class ROT13Converter(WordLevelConverter):
    """
    Encodes prompts using the ROT13 cipher.
    """

    async def convert_word_async(self, word: str) -> str:
        """
        Convert a single word into the target format supported by the converter.

        Args:
            word (str): The word to be converted.

        Returns:
            str: The converted word.
        """
        # A letter carrying a combining mark is kept whole, like a precomposed accented letter.
        return "".join(codecs.encode(cluster, "rot13") if len(cluster) == 1 else cluster for cluster in graphemes(word))
