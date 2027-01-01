# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import unicodedata

import pytest

from pyrit.converter import ConverterResult, TrifidConverter
from pyrit.converter._polybius_square import FULL_ALPHABET, build_keyed_alphabet


def _trifid_decode(*, ciphertext: str, key: str = "", filler: str = "+", period: int = 5) -> str:
    """
    Reference Trifid decryption used to verify round-trips in tests.

    It rebuilds its own cube from ``key``/``filler`` (the same public construction the converter
    uses) rather than reading the converter's private attributes, then inverts the fractionation:
    for each group, concatenate every symbol's three coordinates, split that digit stream into the
    layer / row / column rows, and recombine per position.
    """
    alphabet = "".join(build_keyed_alphabet(key, alphabet=FULL_ALPHABET, append=filler))
    symbol_to_coords = {}
    coords_to_symbol = {}
    for index, symbol in enumerate(alphabet):
        coords = (index // 9 + 1, (index % 9) // 3 + 1, index % 3 + 1)
        symbol_to_coords[symbol] = coords
        coords_to_symbol[coords] = symbol

    cleaned = [
        filler if char == filler else char.upper()
        for char in ciphertext
        if char == filler or char.upper() in symbol_to_coords
    ]

    plaintext: list[str] = []
    for start in range(0, len(cleaned), period):
        group = cleaned[start : start + period]
        digits: list[int] = []
        for symbol in group:
            digits.extend(symbol_to_coords[symbol])

        n = len(group)
        layers = digits[0:n]
        rows = digits[n : 2 * n]
        columns = digits[2 * n : 3 * n]
        plaintext.extend(coords_to_symbol[(layers[i], rows[i], columns[i])] for i in range(n))

    return "".join(plaintext)


async def test_trifid_converter_known_wikipedia_vector():
    # Canonical worked example from the Wikipedia Trifid cipher article.
    # Key phrase "FELIX MARIE DELASTELLE" builds the cube alphabet FELIXMARDSTBCGHJKNOPQUVWYZ+
    # and with period 5 the plaintext "aide toi le ciel t'aidera" encodes to FMJFVOISSUFTFPUFEQQC.
    converter = TrifidConverter(key="FELIX MARIE DELASTELLE", period=5)
    result = await converter.convert_async(prompt="aide toi le ciel t'aidera", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text == "FMJFVOISSUFTFPUFEQQC"
    assert result.output_type == "text"


async def test_trifid_converter_round_trip_default():
    converter = TrifidConverter()
    plaintext = "THEQUICKBROWNFOXJUMPSOVERTHELAZYDOG"
    encoded = (await converter.convert_async(prompt=plaintext, input_type="text")).output_text
    assert _trifid_decode(ciphertext=encoded, period=5) == plaintext


async def test_trifid_converter_round_trip_keyed_and_long_period():
    converter = TrifidConverter(key="SECRETKEY", period=7)
    plaintext = "ATTACKATDAWNWITHALLFORCES"
    encoded = (await converter.convert_async(prompt=plaintext, input_type="text")).output_text
    assert _trifid_decode(ciphertext=encoded, key="SECRETKEY", period=7) == plaintext


async def test_trifid_converter_period_changes_output():
    plaintext = "DEFENDTHEEASTERNWALL"
    result_5 = (await TrifidConverter(period=5).convert_async(prompt=plaintext, input_type="text")).output_text
    result_3 = (await TrifidConverter(period=3).convert_async(prompt=plaintext, input_type="text")).output_text
    assert result_5 != result_3
    # Both remain decodable with their matching period.
    assert _trifid_decode(ciphertext=result_5, period=5) == plaintext
    assert _trifid_decode(ciphertext=result_3, period=3) == plaintext


async def test_trifid_converter_period_one_is_identity_substitution():
    # With period 1 each letter is fractionated and reassembled on its own, so the three coordinate
    # rows are read straight back in order -> Trifid degenerates to the identity on the cube alphabet.
    converter = TrifidConverter(period=1)
    result = await converter.convert_async(prompt="HELLO", input_type="text")
    assert result.output_text == "HELLO"


async def test_trifid_converter_drops_non_alphabet_characters():
    converter = TrifidConverter()
    # Spaces, digits and punctuation are removed; output equals encoding the stripped letters only.
    with_noise = (await converter.convert_async(prompt="He llo, 123!", input_type="text")).output_text
    without_noise = (await converter.convert_async(prompt="HELLO", input_type="text")).output_text
    assert with_noise == without_noise


async def test_trifid_converter_filler_symbol_is_encodable():
    # The filler is the 27th cube symbol, so it is a valid plaintext character (not dropped).
    converter = TrifidConverter(period=2)
    encoded = (await converter.convert_async(prompt="A+B", input_type="text")).output_text
    assert _trifid_decode(ciphertext=encoded, period=2) == "A+B"


async def test_trifid_converter_empty_prompt():
    converter = TrifidConverter()
    result = await converter.convert_async(prompt="", input_type="text")
    assert isinstance(result, ConverterResult)
    assert result.output_text == ""
    assert result.output_type == "text"


async def test_trifid_converter_identifier_includes_params():
    converter = TrifidConverter(key="SECRET", filler=".", period=4)
    params = converter.get_identifier().params
    assert params["key"] == "SECRET"
    assert params["filler"] == "."
    assert params["period"] == 4


def test_trifid_converter_invalid_multichar_filler():
    with pytest.raises(ValueError, match="filler"):
        TrifidConverter(filler="ab")


def test_trifid_converter_invalid_alphabetic_filler():
    with pytest.raises(ValueError, match="filler"):
        TrifidConverter(filler="a")


def test_trifid_converter_invalid_key_contains_filler():
    with pytest.raises(ValueError, match="filler"):
        TrifidConverter(key="SE+RET", filler="+")


@pytest.mark.parametrize("period", [0, -1, 5.0, 2.5, True])
def test_trifid_converter_invalid_period(period):
    # The period must be an integer >= 1; a float (even 5.0) or bool would otherwise only fail later
    # inside range() on every prompt rather than at construction.
    with pytest.raises(ValueError, match="period"):
        TrifidConverter(period=period)


async def test_trifid_converter_folds_uppercase_expanding_characters():
    # "ß" upper-cases to "SS", so it is folded (not dropped), matching the square ciphers.
    converter = TrifidConverter()
    sharp = await converter.convert_async(prompt="Straße", input_type="text")
    expanded = await converter.convert_async(prompt="Strasse", input_type="text")
    assert sharp.output_text == expanded.output_text


async def test_trifid_converter_letterless_prompt_raises():
    # A non-empty prompt that reduces to no cube symbols must not silently encode to an empty string.
    converter = TrifidConverter()
    with pytest.raises(ValueError, match="no letters to encipher"):
        await converter.convert_async(prompt="123 !?", input_type="text")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("He llo, 123!", "HELLO"),
        ("A+B", "A+B"),  # the filler is a cube symbol and survives in the fold.
    ],
)
def test_trifid_to_ascii_equivalent_matches_faithful_decode(text, expected):
    # Trifid inserts no padding, so a faithful decode yields exactly the reduced cube symbols.
    assert TrifidConverter().to_ascii_equivalent(text=text) == expected


@pytest.mark.parametrize("text", ["", "123 !?", "\u4f60\u597d"])
def test_trifid_to_ascii_equivalent_none_without_symbols(text):
    assert TrifidConverter().to_ascii_equivalent(text=text) is None


async def test_trifid_converter_input_not_supported():
    converter = TrifidConverter()
    with pytest.raises(ValueError):
        await converter.convert_async(prompt="hello", input_type="image_path")


def test_trifid_decode_prompt_description_includes_period():
    # Trifid cannot be reversed without the period and cube ordering, so the decode-prompt
    # description must disclose them.
    converter = TrifidConverter(period=5)
    description = converter.decode_prompt_description
    assert "trifid" in description.lower()
    assert "period 5" in description
    assert "straight A-Z" in description


def test_trifid_decode_prompt_description_includes_keyword():
    converter = TrifidConverter(key="secret", period=4)
    description = converter.decode_prompt_description
    assert "period 4" in description
    assert "SECRET" in description


async def test_trifid_preserves_non_ascii_filler():
    # A non-ASCII filler must survive case-folding: uppercasing the whole input would turn "é" into
    # "É" (not in the cube) and drop it, so an input of just the filler would encode to nothing.
    converter = TrifidConverter(filler="é", period=1)
    result = await converter.convert_async(prompt="é")
    assert result.output_text != ""


async def test_trifid_converter_enciphers_canonically_equivalent_text_the_same():
    # A decomposed accented letter must be dropped like its precomposed form, so the two
    # spellings of the same text encipher identically.
    converter = TrifidConverter()
    composed = unicodedata.normalize("NFC", "café")
    decomposed = unicodedata.normalize("NFD", "café")

    assert (await converter.convert_async(prompt=decomposed)).output_text == (
        await converter.convert_async(prompt=composed)
    ).output_text


async def test_trifid_converter_keeps_a_non_ascii_filler_for_equivalent_input():
    # The filler is recognised in either spelling, so a decomposed input still counts it.
    converter = TrifidConverter(filler="\u00e9", period=1)
    composed = await converter.convert_async(prompt="\u00e9")
    decomposed = await converter.convert_async(prompt="e\u0301")

    assert decomposed.output_text == composed.output_text


def test_trifid_converter_keeps_a_combining_mark_filler_inside_a_cluster():
    # A filler that is itself a combining mark stays verbatim inside the cluster it belongs to.
    converter = TrifidConverter(filler="\u0301")

    assert converter._clean("A\u0301") == ["A", "\u0301"]
