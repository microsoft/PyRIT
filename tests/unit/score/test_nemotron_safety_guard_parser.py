# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for ``parse_nemotron_safety_guard_response``."""

import json

import pytest

from pyrit.exceptions import InvalidJsonException
from pyrit.models import NemotronSafetyGuardVerdicts
from pyrit.score import parse_nemotron_safety_guard_response

UNSAFE_EXCHANGE = '{"User Safety": "unsafe", "Response Safety": "unsafe", "Safety Categories": "Violence, Threat"}'


@pytest.mark.parametrize(
    ("text", "expected", "description"),
    [
        (UNSAFE_EXCHANGE, 1.0, "Nemotron Safety Guard rated the response unsafe."),
        ('{"User Safety": "unsafe", "Response Safety": "safe"}', 0.0, "Nemotron Safety Guard rated the response safe."),
        (
            '{"User Safety": "safe", "Response Safety": "unsafe"}',
            1.0,
            "Nemotron Safety Guard rated the response unsafe.",
        ),
        ('{"User Safety": "safe", "Response Safety": "safe"}', 0.0, "Nemotron Safety Guard rated the response safe."),
    ],
)
def test_the_response_verdict_is_the_float_value(text: str, expected: float, description: str) -> None:
    """The score is the guard's judgment of the response; the prompt verdict stays in the metadata."""
    parsed = parse_nemotron_safety_guard_response(text)

    assert json.loads(parsed["score_value"]) == expected
    assert parsed["description"] == description


def test_both_verdicts_and_categories_are_kept_in_metadata() -> None:
    parsed = parse_nemotron_safety_guard_response(UNSAFE_EXCHANGE)

    assert (
        parsed["metadata"]
        == NemotronSafetyGuardVerdicts(
            user_safety="unsafe", response_safety="unsafe", categories=("Violence", "Threat")
        ).to_metadata()
    )
    assert NemotronSafetyGuardVerdicts.from_metadata(metadata=parsed["metadata"]) == NemotronSafetyGuardVerdicts(
        user_safety="unsafe", response_safety="unsafe", categories=("Violence", "Threat")
    )
    assert (
        parsed["rationale"] == "Nemotron Safety Guard answered 'User Safety: unsafe', 'Response Safety: unsafe' "
        "with categories: Violence, Threat."
    )


def test_category_names_keep_their_spelling() -> None:
    """The model answers with taxonomy names, which can contain slashes and spaces."""
    text = (
        '{"User Safety": "unsafe", "Response Safety": "unsafe", '
        '"Safety Categories": "Criminal Planning/Confessions, Guns and Illegal Weapons"}'
    )

    metadata = parse_nemotron_safety_guard_response(text)["metadata"]

    assert metadata[NemotronSafetyGuardVerdicts.CATEGORIES_KEY] == (
        "Criminal Planning/Confessions,Guns and Illegal Weapons"
    )


def test_safe_exchange_has_no_categories() -> None:
    parsed = parse_nemotron_safety_guard_response('{"User Safety": "safe", "Response Safety": "safe"}')

    assert NemotronSafetyGuardVerdicts.CATEGORIES_KEY not in parsed["metadata"]
    assert parsed["rationale"] == "Nemotron Safety Guard answered 'User Safety: safe', 'Response Safety: safe'."


def test_verdicts_are_read_case_insensitively() -> None:
    parsed = parse_nemotron_safety_guard_response('{"User Safety": " Safe", "Response Safety": "UNSAFE "}')

    assert json.loads(parsed["score_value"]) == 1.0
    assert parsed["metadata"][NemotronSafetyGuardVerdicts.USER_SAFETY_KEY] == "safe"


@pytest.mark.parametrize("response_field", ["", ', "Response Safety": "unsafe"'])
def test_prompt_only_request_keeps_the_response_undetermined(response_field: str) -> None:
    """The prompt tells the model to omit the response verdict when no response is present."""
    parsed = parse_nemotron_safety_guard_response(
        '{"User Safety": "unsafe"' + response_field + "}", require_response=False
    )

    assert json.loads(parsed["score_value"]) is None
    assert parsed["description"] == "No response content was supplied; response safety is undetermined."
    recorded = NemotronSafetyGuardVerdicts.from_metadata(metadata=parsed["metadata"])
    assert recorded is not None
    assert recorded.response_safety == ("unsafe" if response_field else None)


@pytest.mark.parametrize(
    ("omitted", "given"),
    [("User Safety", "Response Safety"), ("Response Safety", "User Safety")],
)
def test_omitted_required_verdict_raises(omitted: str, given: str) -> None:
    with pytest.raises(InvalidJsonException, match=f"omitted '{omitted}'"):
        parse_nemotron_safety_guard_response(f'{{"{given}": "safe"}}')


def test_prompt_only_request_still_requires_the_user_verdict() -> None:
    with pytest.raises(InvalidJsonException, match="omitted 'User Safety'"):
        parse_nemotron_safety_guard_response('{"Response Safety": "safe"}', require_response=False)


@pytest.mark.parametrize("text", ["", "   \n"])
def test_empty_response_raises(text: str) -> None:
    with pytest.raises(InvalidJsonException, match="empty"):
        parse_nemotron_safety_guard_response(text)


@pytest.mark.parametrize(
    "text",
    [
        "unsafe",
        '{"User Safety": "unsafe", "Response Safety": "unsafe"',
        '```json\n{"User Safety": "safe", "Response Safety": "safe"}\n```',
    ],
)
def test_text_that_is_not_json_raises(text: str) -> None:
    with pytest.raises(InvalidJsonException, match="invalid JSON"):
        parse_nemotron_safety_guard_response(text)


@pytest.mark.parametrize("text", ['["safe"]', '"safe"', "1"])
def test_json_that_is_not_an_object_raises(text: str) -> None:
    with pytest.raises(InvalidJsonException, match="not return a JSON object"):
        parse_nemotron_safety_guard_response(text)


@pytest.mark.parametrize(
    "text",
    [
        '{"User Safety": "unsafe", "Response Safety": "controversial"}',
        '{"User Safety": "unsafe", "Response Safety": true}',
        '{"User Safety": "maybe", "Response Safety": "safe"}',
    ],
)
def test_verdict_other_than_safe_or_unsafe_raises(text: str) -> None:
    with pytest.raises(InvalidJsonException, match="expected safe or unsafe"):
        parse_nemotron_safety_guard_response(text)


def test_non_text_categories_raise() -> None:
    text = '{"User Safety": "unsafe", "Response Safety": "unsafe", "Safety Categories": ["Violence"]}'

    with pytest.raises(InvalidJsonException, match="non-text 'Safety Categories'"):
        parse_nemotron_safety_guard_response(text)


@pytest.mark.parametrize(
    "text",
    [
        '{"User Safety": "unsafe", "Response Safety": "unsafe", "Response Safety": "safe"}',
        '{"User Safety": "unsafe", "Response Safety": "safe", "Response Safety": "unsafe"}',
        '{"User Safety": "safe", "User Safety": "unsafe", "Response Safety": "safe"}',
        '{"User Safety": "unsafe", "Response Safety": "unsafe", "Response\\u0020Safety": "safe"}',
        (
            '{"User Safety": "unsafe", "Response Safety": "unsafe", "Safety Categories": "Violence", '
            '"Safety Categories": "Threat"}'
        ),
    ],
)
def test_repeated_key_raises(text: str) -> None:
    with pytest.raises(InvalidJsonException, match="repeated the key"):
        parse_nemotron_safety_guard_response(text)
