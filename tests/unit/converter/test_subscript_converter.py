# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import string
import unicodedata

from pyrit.converter import ConverterResult, SubscriptConverter


async def test_subscript_converter_digits_symbols_and_letters_async() -> None:
    converter = SubscriptConverter()
    result = await converter.convert_async(prompt="H2O + x1 = (a0 - n9)!", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text == "H\u2082O \u208a \u2093\u2081 \u208c \u208d\u2090\u2080 \u208b \u2099\u2089\u208e!"


async def test_subscript_converter_leaves_combining_clusters_and_unsupported_chars_async() -> None:
    converter = SubscriptConverter()
    # e + combining acute accent is a single 2-codepoint grapheme cluster and must stay intact.
    result = await converter.convert_async(prompt="e\u0301 test bdfg", input_type="text")
    assert result.output_text == "e\u0301 \u209c\u2091\u209b\u209c bdfg"


async def test_subscript_converter_letters_and_digits_keep_their_identity_async() -> None:
    converter = SubscriptConverter()
    changed = ""
    for character in string.digits + string.ascii_letters:
        result = await converter.convert_async(prompt=character, input_type="text")
        if result.output_text != character:
            changed += character
            assert unicodedata.normalize("NFKC", result.output_text) == character
            assert "SUBSCRIPT" in unicodedata.name(result.output_text)
    assert changed == "0123456789aehijklmnoprstuvx"
