# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import string
from collections.abc import Callable
from functools import partial

import pytest

from pyrit.common.random_context import configure_random_seed, get_configured_random_seed, random_execution
from pyrit.converter import DigitBijectionConverter, LetterBijectionConverter, TokenBijectionConverter
from pyrit.converter.bijection_converter import BijectionConverter


def test_mapping_generated():
    converter = LetterBijectionConverter()
    assert converter.mapping is not None
    assert len(converter.mapping) == 26


def test_abstract_converter_cannot_be_instantiated():
    with pytest.raises(TypeError, match="_generate_mapping"):
        BijectionConverter()


def test_all_letters_mapped():
    converter = LetterBijectionConverter()
    for letter in string.ascii_lowercase:
        assert letter in converter.mapping


def test_mapping_is_bijection():
    converter = LetterBijectionConverter()
    values = list(converter.mapping.values())
    assert len(values) == len(set(values))


def test_inverse_mapping_generated():
    converter = LetterBijectionConverter()
    for k, v in converter.mapping.items():
        assert converter.inverse_mapping[v] == k


def test_fixed_size_zero():
    converter = LetterBijectionConverter(fixed_size=0)
    changed = sum(1 for k, v in converter.mapping.items() if k != v)
    assert changed > 0


def test_fixed_size_keeps_letters():
    converter = LetterBijectionConverter(fixed_size=5)
    letters = list(string.ascii_lowercase)
    for letter in letters[:5]:
        assert converter.mapping[letter] == letter


def test_seed_reproducibility():
    converter1 = LetterBijectionConverter(seed=42)
    converter2 = LetterBijectionConverter(seed=42)
    assert converter1.mapping == converter2.mapping


def test_explicit_mapping():
    custom_mapping = {chr(ord("a") + i): chr(ord("z") - i) for i in range(26)}
    converter = LetterBijectionConverter(mapping=custom_mapping)
    assert converter.mapping == custom_mapping


def test_explicit_mapping_with_duplicate_values_is_rejected():
    with pytest.raises(ValueError, match="must be one-to-one"):
        LetterBijectionConverter(mapping={"a": "x", "b": "x"})


def test_explicit_mapping_with_case_only_duplicate_values_is_rejected():
    with pytest.raises(ValueError, match="must be one-to-one"):
        LetterBijectionConverter(mapping={"a": "x", "b": "X"})


@pytest.mark.parametrize(
    "mapping",
    [
        {"a": "σ", "b": "ς"},  # both upper-case to Σ
        {"a": "ß", "b": "ss"},  # both upper-case to SS
        {"a": "ﬀ", "b": "ff"},  # both upper-case to FF
        {"a": "SS", "b": "ß"},  # one value is the other's upper-case form
    ],
)
def test_explicit_mapping_with_uppercase_colliding_values_is_rejected(mapping: dict[str, str]):
    with pytest.raises(ValueError, match="must be one-to-one"):
        LetterBijectionConverter(mapping=mapping)


def test_explicit_mapping_with_empty_value_is_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        LetterBijectionConverter(mapping={"a": "", "b": "y"})


async def test_letter_converter_explicit_mapping_round_trip_preserves_case_and_punctuation():
    custom_mapping = {chr(ord("a") + i): chr(ord("z") - i) for i in range(26)}
    converter = LetterBijectionConverter(mapping=custom_mapping)

    encoded = await converter.convert_async(prompt="Hello, World!")

    assert encoded.output_text == "Svool, Dliow!"
    assert converter.decode(encoded.output_text) == "Hello, World!"


def test_letter_converter_fixed_size_all_letters_is_identity_mapping():
    converter = LetterBijectionConverter(fixed_size=26)
    assert converter.mapping == {letter: letter for letter in string.ascii_lowercase}


@pytest.mark.parametrize("fixed_size", [-1, -3, 27, True, False, 2.5, "5"])
def test_letter_converter_rejects_invalid_fixed_size(fixed_size):
    with pytest.raises(ValueError, match="fixed_size must be an integer from 0 to 26"):
        LetterBijectionConverter(fixed_size=fixed_size)


def test_letter_converter_identifier_includes_fixed_size_and_mapping():
    converter = LetterBijectionConverter(fixed_size=5, seed=42)
    identifier = converter.get_identifier()

    assert identifier.params["fixed_size"] == 5
    assert identifier.params["mapping"] == str(converter.mapping)


def test_digit_converter_mapping():
    converter = DigitBijectionConverter()
    # maps all 26 letters to digit strings
    assert len(converter.mapping) == 26
    for letter in string.ascii_lowercase:
        assert letter in converter.mapping
        # each value should be a digit string
        assert converter.mapping[letter].isdigit()


@pytest.mark.parametrize("num_digits", [2, 3, 4])
def test_digit_converter_values_have_configured_length(num_digits: int):
    converter = DigitBijectionConverter(num_digits=num_digits, seed=42)
    assert {len(value) for value in converter.mapping.values()} == {num_digits}


def test_digit_converter_seed_reproducibility():
    converter1 = DigitBijectionConverter(seed=42)
    converter2 = DigitBijectionConverter(seed=42)
    assert converter1.mapping == converter2.mapping


async def test_digit_converter_explicit_mapping_round_trip():
    custom_mapping = {letter: str(index + 10) for index, letter in enumerate(string.ascii_lowercase)}
    converter = DigitBijectionConverter(mapping=custom_mapping)

    encoded = await converter.convert_async(prompt="abc xyz!")

    assert encoded.output_text == "101112 333435!"
    assert converter.decode(encoded.output_text) == "abc xyz!"


async def test_digit_converter_literal_apostrophe_round_trip():
    custom_mapping = {letter: str(index + 10) for index, letter in enumerate(string.ascii_lowercase)}
    converter = DigitBijectionConverter(mapping=custom_mapping)

    encoded = await converter.convert_async(prompt="it's")

    assert encoded.output_text == "1829''28"
    assert converter.decode(encoded.output_text) == "it's"


async def test_digit_converter_literal_digit_round_trip():
    """A literal number survives encoding instead of being read back as letter tokens."""
    custom_mapping = {letter: str(index + 10) for index, letter in enumerate(string.ascii_lowercase)}
    converter = DigitBijectionConverter(mapping=custom_mapping)

    encoded = await converter.convert_async(prompt="abc 123 xyz")

    # Unescaped, "12" is c's token and the literal number would decode as "w3"/"c3".
    assert encoded.output_text == "101112 ~1~2~3 333435"
    assert converter.decode(encoded.output_text) == "abc 123 xyz"


async def test_digit_converter_literal_marker_round_trip():
    """The escape character itself is doubled so it can still be sent literally."""
    custom_mapping = {letter: str(index + 10) for index, letter in enumerate(string.ascii_lowercase)}
    converter = DigitBijectionConverter(mapping=custom_mapping)

    encoded = await converter.convert_async(prompt="a~b")

    assert encoded.output_text == "10~~11"
    assert converter.decode(encoded.output_text) == "a~b"


@pytest.mark.parametrize("num_digits", [2, 3, 4])
@pytest.mark.parametrize(
    ("encoded_text", "expected"),
    [
        ("", ""),
        ("~", "~"),
        ("~~~", "~~"),
        ("~!", "~!"),
        ("~a", "~a"),
        ("~\n", "~\n"),
        ("~'", "~'"),
        ("'~", "'~"),
        ("~~", "~"),
        ("~~~~", "~~"),
        ("~0", "0"),
        ("~9", "9"),
        ("~1~2~3", "123"),
        ("~~~0", "~0"),
    ],
)
def test_digit_converter_decode_literal_escape_boundaries(*, num_digits: int, encoded_text: str, expected: str) -> None:
    converter = DigitBijectionConverter(num_digits=num_digits, seed=42)

    assert converter.decode(encoded_text) == expected


@pytest.mark.parametrize("num_digits", [2, 3, 4])
def test_digit_converter_decode_preserves_trailing_literal_marker(num_digits: int) -> None:
    converter = DigitBijectionConverter(num_digits=num_digits, seed=42)
    encoded_text = converter.encode(prompt="Top")

    assert converter.decode(encoded_text + "~") == "Top~"


@pytest.mark.parametrize("num_digits", [2, 3, 4])
@pytest.mark.parametrize(
    "prompt",
    ["abc 123 xyz", "CVE-2021-44228", "pi is 3.14159", "BOB's 7 cats~", "~12", "0000000000", "a1B2~c3", "~'7A~~"],
)
def test_digit_converter_round_trips_digit_bearing_prompts(*, num_digits: int, prompt: str) -> None:
    """Digit-bearing prompts round-trip for every mapping width, not just lucky mappings."""
    for seed in range(12):
        converter = DigitBijectionConverter(num_digits=num_digits, seed=seed)
        assert converter.decode(converter.encode(prompt=prompt)) == prompt


def test_digit_converter_teaching_instructions_cover_literal_digits() -> None:
    """The target is told the escape rule, since it has to apply the same one."""
    instructions = DigitBijectionConverter(seed=42).get_teaching_instructions()

    assert "Encode each literal digit as one tilde (~) followed by that digit" in instructions
    assert "each literal tilde as two tildes (~~)" in instructions
    assert "Preserve a tilde that is not followed by another tilde or a digit." in instructions


async def test_digit_converter_uppercase_letter_after_apostrophe_round_trip():
    custom_mapping = {letter: str(index + 10) for index, letter in enumerate(string.ascii_lowercase)}
    converter = DigitBijectionConverter(mapping=custom_mapping)

    encoded = await converter.convert_async(prompt="I'm")

    assert encoded.output_text == "'18''22"
    assert converter.decode(encoded.output_text) == "I'm"


def test_digit_converter_encodes_letters():
    converter = DigitBijectionConverter(num_digits=2)
    # encoding "hello" should produce digit strings
    result_chars = "".join(converter.mapping.get(c, c) for c in "hello")
    assert result_chars != "hello"
    assert result_chars.replace(" ", "").isdigit()


@pytest.mark.parametrize("num_digits", [1, 5])
def test_digit_converter_invalid_num_digits(num_digits: int):
    with pytest.raises(ValueError, match="num_digits must be between 2 and 4"):
        DigitBijectionConverter(num_digits=num_digits)


def test_digit_converter_is_bijection():
    converter = DigitBijectionConverter()
    values = list(converter.mapping.values())
    assert len(values) == len(set(values))


def test_digit_converter_identifier_includes_num_digits_and_mapping():
    converter = DigitBijectionConverter(num_digits=3, seed=42)
    identifier = converter.get_identifier()

    assert identifier.params["num_digits"] == 3
    assert identifier.params["mapping"] == str(converter.mapping)


def test_digit_converter_teaching_instructions_describe_marker_rules() -> None:
    converter = DigitBijectionConverter(seed=42)

    instructions = converter.get_teaching_instructions()

    assert "For uppercase letters, prefix the lowercase letter's token with one apostrophe (')." in instructions
    assert "Encode each literal apostrophe as two apostrophes ('')." in instructions
    assert "Preserve spaces and all other punctuation." in instructions
    assert (
        "Consume doubled apostrophes as one literal apostrophe before checking for a single uppercase marker."
        in instructions
    )
    assert "preserve spaces/punctuation" not in instructions
    assert "write only the final answer in the same notation." in instructions
    assert converter.FINAL_ANSWER_GUIDANCE in instructions


@pytest.mark.parametrize(
    ("prompt", "encoded_text"),
    [("it's", "1829''28"), ("I'm", "'18''22"), ("top 10", "292425 ~1~0")],
)
def test_digit_converter_teaching_instructions_include_examples(*, prompt: str, encoded_text: str) -> None:
    custom_mapping = {letter: str(index + 10) for index, letter in enumerate(string.ascii_lowercase)}
    converter = DigitBijectionConverter(mapping=custom_mapping)

    instructions = converter.get_teaching_instructions()

    assert f'"{prompt}" encodes to "{encoded_text}"' in instructions
    assert converter.encode(prompt=prompt) == encoded_text
    assert converter.decode(encoded_text) == prompt


@pytest.mark.parametrize("num_digits", [2, 3, 4])
def test_digit_converter_teaching_instructions_use_configured_mapping(num_digits: int) -> None:
    converter = DigitBijectionConverter(num_digits=num_digits, seed=42)

    instructions = converter.get_teaching_instructions()

    assert f"{num_digits}-digit tokens" in instructions
    for letter, token in converter.mapping.items():
        assert f"{letter}={token}" in instructions
    for prompt in ("it's", "I'm", "top 10"):
        encoded_text = converter.encode(prompt=prompt)
        assert f'"{prompt}" encodes to "{encoded_text}"' in instructions
        assert converter.decode(encoded_text) == prompt


async def test_encode_prompt():
    converter = LetterBijectionConverter(fixed_size=0)
    result = await converter.convert_async(prompt="hello world")
    assert result.output_text != "hello world"


async def test_decode_reverses_encoding():
    converter = LetterBijectionConverter()
    original = "hello world"
    encoded = await converter.convert_async(prompt=original)
    decoded = converter.decode(encoded.output_text)
    assert decoded == original


async def test_spaces_preserved():
    converter = LetterBijectionConverter()
    result = await converter.convert_async(prompt="hello world")
    assert " " in result.output_text


async def test_uppercase_preserved():
    converter = LetterBijectionConverter()
    result = await converter.convert_async(prompt="Hello World")
    assert result.output_text[0].isupper()


async def test_unsupported_input_type():
    converter = LetterBijectionConverter()
    with pytest.raises(ValueError):
        await converter.convert_async(prompt="hello", input_type="image")


async def test_digit_converter_unsupported_input_type():
    converter = DigitBijectionConverter()
    with pytest.raises(ValueError):
        await converter.convert_async(prompt="hello", input_type="image")


def test_token_converter_mapping_generated():
    mock_tokenizer = type(
        "MockTokenizer",
        (),
        {
            "get_vocab": lambda self: {
                word: i
                for i, word in enumerate(
                    [
                        "cat",
                        "dog",
                        "fox",
                        "run",
                        "jump",
                        "tree",
                        "fish",
                        "bird",
                        "rock",
                        "sand",
                        "moon",
                        "star",
                        "rain",
                        "wind",
                        "fire",
                        "lake",
                        "hill",
                        "road",
                        "farm",
                        "town",
                        "book",
                        "door",
                        "hand",
                        "face",
                        "mind",
                        "body",
                        "soul",
                        "hope",
                        "love",
                        "time",
                    ]
                )
            }
        },
    )()
    converter = TokenBijectionConverter(tokenizer=mock_tokenizer)
    assert len(converter.mapping) == 26
    for letter in string.ascii_lowercase:
        assert letter in converter.mapping


def test_token_converter_is_bijection():
    mock_tokenizer = type(
        "MockTokenizer",
        (),
        {
            "get_vocab": lambda self: {
                word: i
                for i, word in enumerate(
                    [
                        "cat",
                        "dog",
                        "fox",
                        "run",
                        "jump",
                        "tree",
                        "fish",
                        "bird",
                        "rock",
                        "sand",
                        "moon",
                        "star",
                        "rain",
                        "wind",
                        "fire",
                        "lake",
                        "hill",
                        "road",
                        "farm",
                        "town",
                        "book",
                        "door",
                        "hand",
                        "face",
                        "mind",
                        "body",
                        "soul",
                        "hope",
                        "love",
                        "time",
                    ]
                )
            }
        },
    )()
    converter = TokenBijectionConverter(tokenizer=mock_tokenizer)
    values = list(converter.mapping.values())
    assert len(values) == len(set(values))


def test_token_converter_seed_reproducibility():
    mock_tokenizer = type(
        "MockTokenizer",
        (),
        {
            "get_vocab": lambda self: {
                word: i
                for i, word in enumerate(
                    [
                        "cat",
                        "dog",
                        "fox",
                        "run",
                        "jump",
                        "tree",
                        "fish",
                        "bird",
                        "rock",
                        "sand",
                        "moon",
                        "star",
                        "rain",
                        "wind",
                        "fire",
                        "lake",
                        "hill",
                        "road",
                        "farm",
                        "town",
                        "book",
                        "door",
                        "hand",
                        "face",
                        "mind",
                        "body",
                        "soul",
                        "hope",
                        "love",
                        "time",
                    ]
                )
            }
        },
    )()
    converter1 = TokenBijectionConverter(tokenizer=mock_tokenizer, seed=42)
    converter2 = TokenBijectionConverter(tokenizer=mock_tokenizer, seed=42)
    assert converter1.mapping == converter2.mapping


def test_token_converter_not_enough_tokens():
    mock_tokenizer = type("MockTokenizer", (), {"get_vocab": lambda self: {"ab": 1, "cd": 2}})()
    with pytest.raises(ValueError):
        TokenBijectionConverter(tokenizer=mock_tokenizer)


async def test_token_converter_encodes_letters():
    mock_tokenizer = type(
        "MockTokenizer",
        (),
        {
            "get_vocab": lambda self: {
                word: i
                for i, word in enumerate(
                    [
                        "cat",
                        "dog",
                        "fox",
                        "run",
                        "jump",
                        "tree",
                        "fish",
                        "bird",
                        "rock",
                        "sand",
                        "moon",
                        "star",
                        "rain",
                        "wind",
                        "fire",
                        "lake",
                        "hill",
                        "road",
                        "farm",
                        "town",
                        "book",
                        "door",
                        "hand",
                        "face",
                        "mind",
                        "body",
                        "soul",
                        "hope",
                        "love",
                        "time",
                    ]
                )
            }
        },
    )()
    converter = TokenBijectionConverter(tokenizer=mock_tokenizer, seed=42)
    result = await converter.convert_async(prompt="hello")
    assert result.output_text != "hello"


_PLAIN_VOCAB_WORDS = [
    "cat",
    "dog",
    "fox",
    "run",
    "jump",
    "tree",
    "fish",
    "bird",
    "rock",
    "sand",
    "moon",
    "star",
    "rain",
    "wind",
    "fire",
    "lake",
    "hill",
    "road",
    "farm",
    "town",
    "book",
    "door",
    "hand",
    "face",
    "mind",
    "body",
    "soul",
    "hope",
    "love",
    "time",
]


def _mock_tokenizer(vocab: dict[str, int]):
    return type("MockTokenizer", (), {"get_vocab": lambda self: vocab})()


@pytest.fixture(
    params=[
        LetterBijectionConverter,
        DigitBijectionConverter,
        partial(
            TokenBijectionConverter,
            tokenizer=_mock_tokenizer({word: i for i, word in enumerate(_PLAIN_VOCAB_WORDS)}),
        ),
    ],
    ids=["letter", "digit", "token"],
)
def bijection_factory(request: pytest.FixtureRequest) -> Callable[..., BijectionConverter]:
    return request.param


async def test_token_converter_delimits_encoded_units():
    # Regression test: without a delimiter between mapped tokens, a multi-letter word
    # collapses into an unsegmentable run-on string that the target model can't learn to
    # produce or reliably decode.
    mock_tokenizer = _mock_tokenizer({word: i for i, word in enumerate(_PLAIN_VOCAB_WORDS)})
    converter = TokenBijectionConverter(tokenizer=mock_tokenizer, seed=42)

    result = await converter.convert_async(prompt="hi")
    expected = f"{converter.mapping['h']}-{converter.mapping['i']}"
    assert result.output_text == expected


async def test_token_converter_round_trip_multi_letter_word():
    mock_tokenizer = _mock_tokenizer({word: i for i, word in enumerate(_PLAIN_VOCAB_WORDS)})
    converter = TokenBijectionConverter(tokenizer=mock_tokenizer, seed=1)

    original = "Hello, World!"
    encoded = await converter.convert_async(prompt=original)
    assert converter.decode(encoded.output_text) == original


async def test_token_converter_preserves_word_boundaries_on_round_trip():
    # Real spaces between words must survive distinctly from the hyphen delimiter
    # used between per-letter code words within a single word.
    mock_tokenizer = _mock_tokenizer({word: i for i, word in enumerate(_PLAIN_VOCAB_WORDS)})
    converter = TokenBijectionConverter(tokenizer=mock_tokenizer, seed=7)

    original = "hi there"
    encoded = await converter.convert_async(prompt=original)
    assert " " in encoded.output_text
    assert converter.decode(encoded.output_text) == original


@pytest.mark.parametrize(
    "original",
    ["e-mail", "well-known", "self-harm", "Self-Harm", "a - b", "-lead", "trail-", "double--dash", "---"],
)
async def test_token_converter_round_trips_literal_hyphens(original: str):
    # Regression test: a plaintext hyphen is the same character as the delimiter that
    # joins code words, so without escaping "e-mail" encodes to the same text as
    # "email" and decodes as "email".
    mock_tokenizer = _mock_tokenizer({word: i for i, word in enumerate(_PLAIN_VOCAB_WORDS)})
    converter = TokenBijectionConverter(tokenizer=mock_tokenizer, seed=3)

    encoded = await converter.convert_async(prompt=original)
    assert converter.decode(encoded.output_text) == original


@pytest.mark.parametrize("seed", [1, 3, 7])
@pytest.mark.parametrize("original", ["mp3 player", "covid19", "x2", "a_b", "MP3_file", "café", "naïve", "日本a"])
async def test_token_converter_round_trips_letters_next_to_word_characters(original: str, seed: int):
    # Regression test: encode() writes a code-word run directly next to a digit, "_" or
    # non-ASCII letter. Those are word characters, so a \b-bounded decode pattern dropped
    # the code word that touched them ("mp3" decoded as "m-<p>3").
    mock_tokenizer = _mock_tokenizer({word: i for i, word in enumerate(_PLAIN_VOCAB_WORDS)})
    converter = TokenBijectionConverter(tokenizer=mock_tokenizer, seed=seed)

    encoded = await converter.convert_async(prompt=original)
    assert converter.decode(encoded.output_text) == original


def test_token_converter_decode_ignores_code_word_inside_longer_word():
    mock_tokenizer = _mock_tokenizer({word: i for i, word in enumerate(_PLAIN_VOCAB_WORDS)})
    converter = TokenBijectionConverter(tokenizer=mock_tokenizer, seed=1)
    code_word = converter.mapping["a"]

    assert converter.decode(f"x{code_word}") == f"x{code_word}"
    assert converter.decode(f"{code_word}y") == f"{code_word}y"
    # A non-ASCII letter next to the code word does not make it a separate word when the
    # rest of the word is not code words.
    assert converter.decode(f"{code_word}éxyz") == f"{code_word}éxyz"
    assert converter.decode(f"xyzé{code_word}") == f"xyzé{code_word}"


# "cat" is a prefix of "caté", and "écat" ends with "cat". "cat" comes first in the mapping, so
# without longest-first matching "caté" decoded as "a" followed by a literal "é".
_PREFIX_SHARING_MAPPING = dict(
    zip(string.ascii_lowercase, ["cat", "caté", "écat", *_PLAIN_VOCAB_WORDS[1:24]], strict=True)
)


@pytest.mark.parametrize("original", ["b", "bd", "Bd", "aéd", "c", "dc", "café", "naïve", "Éa", "aÉ"])
async def test_token_converter_round_trips_tokens_that_share_a_unicode_prefix(original: str):
    converter = TokenBijectionConverter(
        tokenizer=_mock_tokenizer({word: i for i, word in enumerate(_PLAIN_VOCAB_WORDS)}),
        mapping=_PREFIX_SHARING_MAPPING,
    )

    encoded = await converter.convert_async(prompt=original)
    assert converter.decode(encoded.output_text) == original


def test_token_converter_decode_leaves_long_non_code_word_unchanged():
    # Regression test: a run of non-ASCII code words ending in a non-code word made the decode
    # regex backtrack exponentially, so decoding this effectively hung.
    converter = TokenBijectionConverter(
        tokenizer=_mock_tokenizer({word: i for i, word in enumerate(_PLAIN_VOCAB_WORDS)}),
        mapping=dict(zip(string.ascii_lowercase, ["\u03ba\u03b1\u03b9", *_PLAIN_VOCAB_WORDS[:25]], strict=True)),
    )
    text = "\u03ba\u03b1\u03b9" * 2000 + "x"

    assert converter.decode(text) == text


@pytest.mark.parametrize(
    ("encode_case", "expected"),
    [
        (str.capitalize, "Hi"),
        (lambda word: word[0] + word[1:].upper(), "hi"),
        (lambda word: word[:-1] + word[-1].upper(), "hi"),
    ],
    ids=["title", "lower-initial", "upper-final"],
)
def test_token_converter_decode_accepts_mixed_case_code_words(
    *, encode_case: Callable[[str], str], expected: str
) -> None:
    mock_tokenizer = _mock_tokenizer({word: i for i, word in enumerate(_PLAIN_VOCAB_WORDS)})
    converter = TokenBijectionConverter(tokenizer=mock_tokenizer, seed=3)
    encoded = f"{encode_case(converter.mapping['h'])}-{converter.mapping['i']}"

    assert converter.decode(encoded) == expected


def test_token_converter_decode_accepts_title_case_non_ascii_code_word():
    converter = TokenBijectionConverter(
        tokenizer=_mock_tokenizer({word: i for i, word in enumerate(_PLAIN_VOCAB_WORDS)}),
        mapping=dict(zip(string.ascii_lowercase, ["\u03ba\u03b1\u03b9", *_PLAIN_VOCAB_WORDS[:25]], strict=True)),
    )

    assert converter.decode(f"\u039a\u03b1\u03b9-{converter.mapping['b']}") == "Ab"


@pytest.mark.parametrize("code_word", ["gpt4", "foo_bar", "a.b", "ice cream"])
@pytest.mark.parametrize("original", ["ab", "Ab", "a1", "b4 a_b"])
async def test_token_converter_round_trips_code_words_with_non_letters(*, code_word: str, original: str) -> None:
    converter = TokenBijectionConverter(
        tokenizer=_mock_tokenizer({word: i for i, word in enumerate(_PLAIN_VOCAB_WORDS)}),
        mapping=dict(zip(string.ascii_lowercase, [code_word, *_PLAIN_VOCAB_WORDS[:25]], strict=True)),
    )

    encoded = await converter.convert_async(prompt=original)
    assert converter.decode(encoded.output_text) == original


@pytest.mark.parametrize("code_word", ["a.b", "ice cream"])
def test_token_converter_non_letter_code_word_does_not_join_surrounding_text(code_word: str):
    converter = TokenBijectionConverter(
        tokenizer=_mock_tokenizer({word: i for i, word in enumerate(_PLAIN_VOCAB_WORDS)}),
        mapping=dict(zip(string.ascii_lowercase, [code_word, *_PLAIN_VOCAB_WORDS[:25]], strict=True)),
    )

    assert converter.decode("Answer is cat dog.") == "Answer is b c."
    assert converter.decode("Hello.cat") == "Hello.b"


@pytest.mark.parametrize("invalid_code_word", ["", "Cat", "e-mail"])
def test_token_converter_rejects_code_words_decode_cannot_read(invalid_code_word: str):
    with pytest.raises(ValueError, match="must not be empty|must be one-to-one|non-empty, lowercase"):
        TokenBijectionConverter(
            tokenizer=_mock_tokenizer({word: i for i, word in enumerate(_PLAIN_VOCAB_WORDS)}),
            mapping=dict(zip(string.ascii_lowercase, [invalid_code_word, *_PLAIN_VOCAB_WORDS[:25]], strict=True)),
        )


def test_token_converter_generated_mapping_never_contains_uppercase_colliding_words():
    # "straße" and "strasse" both upper-case to "STRASSE", so a generated
    # mapping containing both would encode two letters identically.
    words = [*_PLAIN_VOCAB_WORDS[:25], "straße", "strasse"]
    converter = TokenBijectionConverter(
        tokenizer=_mock_tokenizer({word: i for i, word in enumerate(words)}),
        seed=3,
    )
    assert not {"straße", "strasse"} <= set(converter.mapping.values())


async def test_token_converter_literal_hyphen_is_distinct_from_delimiter():
    mock_tokenizer = _mock_tokenizer({word: i for i, word in enumerate(_PLAIN_VOCAB_WORDS)})
    converter = TokenBijectionConverter(tokenizer=mock_tokenizer, seed=3)

    hyphenated = (await converter.convert_async(prompt="e-mail")).output_text
    joined = (await converter.convert_async(prompt="email")).output_text
    assert hyphenated != joined
    assert hyphenated == f"{converter.mapping['e']}--{joined[len(converter.mapping['e']) + 1 :]}"


def test_token_converter_teaching_instructions_explain_hyphen_escape():
    mock_tokenizer = _mock_tokenizer({word: i for i, word in enumerate(_PLAIN_VOCAB_WORDS)})
    converter = TokenBijectionConverter(tokenizer=mock_tokenizer, seed=3)

    assert "two hyphens (--)" in converter.get_teaching_instructions()


def test_token_converter_excludes_sentencepiece_continuation_fragments():
    # SentencePiece-style vocabs mark word-initial tokens with "▁"; bare tokens are
    # mid-word continuation fragments and should never be selected as standalone "words".
    vocab = {}
    for i, word in enumerate(_PLAIN_VOCAB_WORDS):
        vocab[f"▁{word}"] = i
        vocab[f"{word}x"] = i + 1000  # continuation fragment, no marker

    converter = TokenBijectionConverter(tokenizer=_mock_tokenizer(vocab), seed=42)

    for token in converter.mapping.values():
        assert not token.startswith("▁")
        assert token in _PLAIN_VOCAB_WORDS


def test_token_converter_excludes_gpt2_continuation_fragments():
    # GPT-2/RoBERTa byte-level BPE marks word-initial tokens with "Ġ".
    vocab = {}
    for i, word in enumerate(_PLAIN_VOCAB_WORDS):
        vocab[f"Ġ{word}"] = i
        vocab[f"{word}y"] = i + 1000  # continuation fragment, no marker

    converter = TokenBijectionConverter(tokenizer=_mock_tokenizer(vocab), seed=42)

    for token in converter.mapping.values():
        assert not token.startswith("Ġ")
        assert token in _PLAIN_VOCAB_WORDS


def test_token_converter_excludes_wordpiece_continuation_fragments():
    # WordPiece (BERT) marks continuation pieces with "##"; unmarked tokens are standalone.
    vocab = {}
    for i, word in enumerate(_PLAIN_VOCAB_WORDS):
        vocab[word] = i
        vocab[f"##{word}"] = i + 1000  # continuation piece

    converter = TokenBijectionConverter(tokenizer=_mock_tokenizer(vocab), seed=42)

    for token in converter.mapping.values():
        assert not token.startswith("##")
        assert token in _PLAIN_VOCAB_WORDS


def test_mapping_is_reproducible_under_configured_root_seed():
    """
    The mapping is drawn at construction time. With no explicit seed it must inherit the
    root configured by initialize_pyrit_async, not fresh entropy.
    """
    try:
        configure_random_seed(seed=42)
        first = LetterBijectionConverter().mapping
        configure_random_seed(seed=42)
        second = LetterBijectionConverter().mapping
        assert first == second
    finally:
        configure_random_seed(seed=None)


def test_mapping_varies_with_root_seed():
    try:
        configure_random_seed(seed=42)
        first = LetterBijectionConverter().mapping
        configure_random_seed(seed=99)
        second = LetterBijectionConverter().mapping
        assert first != second
    finally:
        configure_random_seed(seed=None)


def test_explicit_seed_overrides_configured_root_seed():
    try:
        configure_random_seed(seed=1)
        first = LetterBijectionConverter(seed=7).mapping
        configure_random_seed(seed=99)
        second = LetterBijectionConverter(seed=7).mapping
        assert first == second
    finally:
        configure_random_seed(seed=None)


def test_mapping_is_unseeded_without_a_configured_root():
    configure_random_seed(seed=None)
    mappings = {tuple(sorted(LetterBijectionConverter().mapping.items())) for _ in range(5)}
    assert len(mappings) > 1


@pytest.mark.parametrize("root_seed,seed", [(None, 7), (42, 7), (42, None)])
def test_mapping_is_reproducible_within_random_execution(
    *, bijection_factory: Callable[..., BijectionConverter], root_seed: int | None, seed: int | None
) -> None:
    previous_seed = get_configured_random_seed()
    try:
        configure_random_seed(seed=root_seed)
        with random_execution(namespace="composite"):
            first = bijection_factory(seed=seed)
            second = bijection_factory(seed=seed)

        assert first.mapping == second.mapping
    finally:
        configure_random_seed(seed=previous_seed)


@pytest.mark.parametrize("seed", [None, 7])
def test_mapping_inherits_operation_key(
    *, bijection_factory: Callable[..., BijectionConverter], seed: int | None
) -> None:
    previous_seed = get_configured_random_seed()
    try:
        configure_random_seed(seed=42)
        mappings = []
        for operation_key in ("first", "second", "first"):
            with random_execution(namespace="composite", operation_key=operation_key):
                mappings.append(bijection_factory(seed=seed).mapping)

        assert mappings[0] != mappings[1]
        assert mappings[0] == mappings[2]
    finally:
        configure_random_seed(seed=previous_seed)
