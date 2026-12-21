# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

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


async def test_subscript_mapped_characters_match_unicode_names_async() -> None:
    converter = SubscriptConverter()
    for ch, expected in SubscriptConverter._subscript_map.items():
        result = await converter.convert_async(prompt=ch, input_type="text")
        assert result.output_text == expected
        assert "SUBSCRIPT" in unicodedata.name(expected)
