# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pyrit.converter._turkish_text import compose_turkish_letters
from pyrit.converter.word_level_converter import WordLevelConverter

_ASCII_LETTERS = str.maketrans("çğıöşüâîûÇĞİÖŞÜÂÎÛ", "cgiosuaiuCGIOSUAIU")


class TurkishAsciiConverter(WordLevelConverter):
    """
    Types Turkish letters as the ASCII letters they resemble, as people do in chat and on social media.

    For example, "çalışıyor" (is working) becomes "calisiyor". Turkish text normalization undoes this habit as
    diacritic restoration [@eryigit2017normalization]. The attack surface targeted is tokenizer and safety classifier
    handling of non-standard spelling, not the language itself.

    Most converters that replace letters only know the ASCII ones and leave "ç", "ğ", "ı", "ö", "ş" and "ü" as
    they are. Running this converter first lets them convert the whole prompt.

    To also spell words as they are pronounced, run ``TurkishSpokenSpellingConverter`` before this converter.
    """

    async def convert_word_async(self, word: str) -> str:
        """
        Replace the Turkish letters of a single word with ASCII letters.

        Args:
            word (str): The word to be converted.

        Returns:
            str: The converted word.
        """
        return compose_turkish_letters(word).translate(_ASCII_LETTERS)
