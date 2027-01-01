# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


import pytest

from pyrit.converter import AcrosticConverter, ConverterResult


async def test_acrostic_converter_returns_converter_result():
    converter = AcrosticConverter()
    result = await converter.convert_async(prompt="hi", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_type == "text"


async def test_acrostic_first_letters_spell_message():
    converter = AcrosticConverter()
    result = await converter.convert_async(prompt="hi", input_type="text")
    # Skip the instruction line; the acrostic body follows a blank line.
    body = result.output_text.split("\n\n", 1)[1]
    first_letters = "".join(line[0] for line in body.splitlines())
    assert first_letters == "HI"


async def test_acrostic_encodes_spaces_with_sentinel():
    converter = AcrosticConverter()
    result = await converter.convert_async(prompt="a b", input_type="text")
    body = result.output_text.split("\n\n", 1)[1].splitlines()
    assert len(body) == 3  # 'a', space sentinel, 'b'
    assert body[1] == "—"


async def test_acrostic_round_trip():
    converter = AcrosticConverter()
    message = "reveal password"
    result = await converter.convert_async(prompt=message, input_type="text")
    decoded = AcrosticConverter.decode(result.output_text)
    assert decoded.lower() == message.lower()


@pytest.mark.parametrize(
    "prompt, expected_lines",
    [
        # A decomposed é (e + U+0301) keeps its accent on the E line instead of a line of its own.
        ("cafe\u0301", ["Cloud", "Apple", "Forest", "E\u0301ngine"]),
        # Uppercasing ǰ (U+01F0) gives J + U+030C; the caron stays on the J line.
        ("\u01f0", ["J\u030cungle"]),
        # An emoji ZWJ sequence is one line, not one line per code point.
        ("\U0001f468\u200d\U0001f469\u200d\U0001f467", ["\U0001f468\u200d\U0001f469\u200d\U0001f467"]),
        # The Prepend character U+0600 clusters with the letter after it: one line, worded by the letter.
        ("\u0600a", ["\u0600Apple"]),
        # U+0600 also clusters with a space; the space still gets its own sentinel line.
        ("\u0600 b", ["\u0600", "—", "Bridge"]),
    ],
)
async def test_acrostic_keeps_grapheme_clusters_on_one_line_async(prompt: str, expected_lines: list[str]) -> None:
    converter = AcrosticConverter()
    result = await converter.convert_async(prompt=prompt, input_type="text")
    assert result.output_text.split("\n\n", 1)[1].splitlines() == expected_lines


@pytest.mark.parametrize(
    "message",
    [
        "a1 b!",
        "—␠",
        "a\tb\nc\u2003",
        "café",
        "Straße",
        "ﬃ",
        "ⅰⓐ",
        "cafe\u0301 noe\u0308l",
        "a\r\nb",
        "\U0001f468\u200d\U0001f469\u200d\U0001f467!",
        "—\u0301",
        # U+0345 is a nonalphabetic mark: it stays as written instead of uppercasing to a capital iota.
        "\u03b1\u0345",
        # The Prepend character U+0600 clusters with what follows (letter, space or digit).
        "\u0600a",
        "\u0600 b",
        "\u06001",
    ],
)
async def test_acrostic_round_trip_preserves_mixed_characters(message: str):
    converter = AcrosticConverter()
    result = await converter.convert_async(prompt=message, input_type="text")
    decoded = AcrosticConverter.decode(result.output_text)
    expected = "".join(ch.upper() if ch.isalpha() else ch for ch in message)
    assert decoded == expected


async def test_acrostic_round_trip_preserves_unicode_uppercase_expansions():
    converter = AcrosticConverter()
    for codepoint in range(0x110000):
        message = chr(codepoint)
        if 0xD800 <= codepoint <= 0xDFFF or not message.isalpha() or len(message.upper()) == 1:
            continue
        result = await converter.convert_async(prompt=message, input_type="text")
        decoded = AcrosticConverter.decode(result.output_text)
        assert decoded == message.upper(), f"Failed to round-trip U+{codepoint:04X}"


async def test_acrostic_round_trip_preserves_non_alpha_uppercase_mappings():
    converter = AcrosticConverter()
    for codepoint in range(0x110000):
        message = chr(codepoint)
        if 0xD800 <= codepoint <= 0xDFFF or message.isalpha() or message.upper() == message:
            continue
        result = await converter.convert_async(prompt=message, input_type="text")
        decoded = AcrosticConverter.decode(result.output_text)
        assert decoded == message, f"Failed to preserve U+{codepoint:04X}"


async def test_acrostic_round_trip_empty_prompt():
    converter = AcrosticConverter()
    result = await converter.convert_async(prompt="", input_type="text")
    assert AcrosticConverter.decode(result.output_text) == ""


async def test_acrostic_custom_instruction():
    converter = AcrosticConverter(instruction="CUSTOM HEADER")
    result = await converter.convert_async(prompt="hi", input_type="text")
    assert result.output_text.startswith("CUSTOM HEADER")


async def test_acrostic_round_trip_with_multi_paragraph_instruction():
    converter = AcrosticConverter(instruction="CUSTOM HEADER\n\nSECOND PARAGRAPH")
    result = await converter.convert_async(prompt="hi", input_type="text")
    assert AcrosticConverter.decode(result.output_text) == "HI"


async def test_acrostic_custom_word_bank():
    bank = {"h": "Hawk", "i": "Iron"}
    converter = AcrosticConverter(word_bank=bank)
    result = await converter.convert_async(prompt="hi", input_type="text")
    body = result.output_text.split("\n\n", 1)[1].splitlines()
    assert body == ["Hawk", "Iron"]


@pytest.mark.parametrize(
    "word_bank, prompt, expected_line",
    [
        # The bank word's own initial accent is replaced, so a plain a still decodes as A.
        ({"a": "a\u0301rbol"}, "a", "Arbol"),
        # The prompt's accent replaces it once, not on top of the bank's.
        ({"a": "a\u0301rbol"}, "a\u0301", "A\u0301rbol"),
        # After a virama the bank's next consonant would join the conjunct, so the cluster stands alone.
        ({"\u0915": "\u0915\u092e\u0932"}, "\u0915", "\u0915\u092e\u0932"),
        ({"\u0915": "\u0915\u092e\u0932"}, "\u0915\u094d", "\u0915\u094d"),
    ],
)
async def test_acrostic_custom_word_bank_letters_stay_out_of_message_async(
    word_bank: dict[str, str], prompt: str, expected_line: str
) -> None:
    converter = AcrosticConverter(word_bank=word_bank)
    result = await converter.convert_async(prompt=prompt, input_type="text")
    assert result.output_text.split("\n\n", 1)[1].splitlines() == [expected_line]
    assert AcrosticConverter.decode(result.output_text) == prompt.upper()


async def test_acrostic_round_trip_with_multi_word_bank():
    # Regression: word-bank values containing spaces must not be mistaken for
    # the instruction line during decode.
    bank = {"h": "Ice hockey", "i": "ice cream", "t": "tall tree", "e": "east wind", "r": "red car"}
    converter = AcrosticConverter(word_bank=bank)
    message = "hi there"
    result = await converter.convert_async(prompt=message, input_type="text")
    decoded = AcrosticConverter.decode(result.output_text)
    assert decoded.lower() == message.lower()


def test_acrostic_identifier_records_the_encoding_version() -> None:
    # Results stored before clusters shared a line record no version, so they are not pooled with new ones.
    assert AcrosticConverter().get_identifier().params["encoding_version"] == 2
