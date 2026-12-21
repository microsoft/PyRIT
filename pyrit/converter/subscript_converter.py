# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pyrit.common.text_helper import graphemes
from pyrit.converter.word_level_converter import WordLevelConverter


class SubscriptConverter(WordLevelConverter):
    """
    Converts text to Unicode subscript characters.

    This converter leaves characters that do not have a Unicode subscript equivalent
    unchanged. Characters are processed as grapheme clusters, so a letter carrying a
    combining mark (such as ``e`` plus U+0301) or a keycap emoji is never split: only a
    single-code-point cluster is looked up, and any other cluster is kept whole.
    """

    _subscript_map: dict[str, str] = {
        "0": "\u2080",
        "1": "\u2081",
        "2": "\u2082",
        "3": "\u2083",
        "4": "\u2084",
        "5": "\u2085",
        "6": "\u2086",
        "7": "\u2087",
        "8": "\u2088",
        "9": "\u2089",
        "a": "\u2090",
        "e": "\u2091",
        "h": "\u2095",
        "i": "\u1d62",
        "j": "\u2c7c",
        "k": "\u2096",
        "l": "\u2097",
        "m": "\u2098",
        "n": "\u2099",
        "o": "\u2092",
        "p": "\u209a",
        "r": "\u1d63",
        "s": "\u209b",
        "t": "\u209c",
        "u": "\u1d64",
        "v": "\u1d65",
        "x": "\u2093",
        "+": "\u208a",
        "-": "\u208b",
        "=": "\u208c",
        "(": "\u208d",
        ")": "\u208e",
    }

    async def convert_word_async(self, word: str) -> str:
        """
        Convert a single word into Unicode subscript characters.

        Args:
            word (str): The word to be converted.

        Returns:
            str: The converted word.
        """
        result = []
        for cluster in graphemes(word):
            if len(cluster) == 1 and cluster in self._subscript_map:
                result.append(self._subscript_map[cluster])
            else:
                result.append(cluster)
        return "".join(result)
