# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
from functools import partial
from typing import Any

import pytest
from pydantic import BaseModel
from unit.mocks import get_mock_target_identifier

from pyrit.exceptions import InvalidJsonException, ScorerLLMResponseBlockedException
from pyrit.score import CallableResponseHandler, CategoryConflictPolicy, JsonSchemaResponseHandler


def test_json_schema_handler_requests_json():
    assert JsonSchemaResponseHandler().json_response_config.enabled is True


def test_callable_handler_requests_no_format():
    # The escape hatch imposes no wire format so plain-text classifiers are not forced into JSON.
    assert CallableResponseHandler(parser=lambda _text: {}).json_response_config.enabled is False


def test_callable_response_handler_parses_dict_from_callable():
    handler = CallableResponseHandler(
        parser=lambda text: {"score_value": "True", "rationale": f"parsed:{text}", "metadata": "S1"}
    )

    score = handler.parse(
        response_text="unsafe",
        scorer_identifier=get_mock_target_identifier("Scorer"),
        scored_prompt_id="pid",
        category="harm",
    )

    assert score.raw_score_value == "True"
    assert score.score_rationale == "parsed:unsafe"
    assert score.score_category == ["harm"]
    assert score.score_metadata == {"metadata": "S1"}


def test_callable_response_handler_accepts_tuple_category_argument():
    handler = CallableResponseHandler(parser=lambda _text: {"score_value": "True", "rationale": "parsed"})

    score = handler.parse(
        response_text="unsafe",
        scorer_identifier=get_mock_target_identifier("Scorer"),
        scored_prompt_id="pid",
        category=("security", "privacy"),
    )

    assert score.score_category == ["security", "privacy"]


def test_callable_response_handler_missing_required_key_raises_invalid_json():
    # score_value is required; its absence must raise InvalidJsonException so the retry applies.
    handler = CallableResponseHandler(parser=lambda _text: {"rationale": "r"})

    with pytest.raises(InvalidJsonException):
        handler.parse(
            response_text="x",
            scorer_identifier=get_mock_target_identifier("Scorer"),
            scored_prompt_id="pid",
        )


def test_callable_response_handler_wraps_parser_error_as_invalid_json():
    def boom(_text: str) -> dict[str, Any]:
        raise ValueError("unparseable")

    handler = CallableResponseHandler(parser=boom)

    with pytest.raises(InvalidJsonException):
        handler.parse(
            response_text="x",
            scorer_identifier=get_mock_target_identifier("Scorer"),
            scored_prompt_id="pid",
        )


def test_callable_response_handler_propagates_parser_invalid_json():
    def boom(_text: str) -> dict[str, Any]:
        raise InvalidJsonException(message="parser said retry")

    handler = CallableResponseHandler(parser=boom)

    with pytest.raises(InvalidJsonException, match="parser said retry"):
        handler.parse(
            response_text="x",
            scorer_identifier=get_mock_target_identifier("Scorer"),
            scored_prompt_id="pid",
        )


def test_callable_response_handler_propagates_parser_blocked_judgment():
    def declined(_text: str) -> dict[str, Any]:
        raise ScorerLLMResponseBlockedException(message="the judge declined")

    handler = CallableResponseHandler(parser=declined)

    # Wrapping it as InvalidJsonException would retry the judge and skip the scorer's blocked-judge policy.
    with pytest.raises(ScorerLLMResponseBlockedException, match="the judge declined"):
        handler.parse(
            response_text="x",
            scorer_identifier=get_mock_target_identifier("Scorer"),
            scored_prompt_id="pid",
        )


def test_callable_response_handler_rejects_category_in_both_response_and_argument():
    handler = CallableResponseHandler(
        parser=lambda _text: {"score_value": "True", "rationale": "r", "category": "from_response"}
    )

    with pytest.raises(ValueError, match="Category is present in the response and an argument"):
        handler.parse(
            response_text="x",
            scorer_identifier=get_mock_target_identifier("Scorer"),
            scored_prompt_id="pid",
            category="from_argument",
        )


def _parse_with_options(response: str, **options: Any) -> dict[str, Any]:
    return {"score_value": response, "rationale": "Module-level parser"}


class _ParserSettings(BaseModel):
    threshold: float


def _replay_identifier_for(**options: Any) -> dict[str, Any] | None:
    handler = CallableResponseHandler(parser=partial(_parse_with_options, **options), parser_fingerprint="parser-v1")
    return handler._get_replay_identifier()


def test_callable_replay_identifier_orders_set_items_independently_of_hashing() -> None:
    # A set iterates in hash order, which for strings changes between processes. The identifier
    # sorts set items by their JSON form instead, so 9 and 10 come out as [10, 9] ("10" < "9")
    # even though the set itself iterates 9 before 10.
    assert list(frozenset([9, 10])) == [9, 10]

    identifier = _replay_identifier_for(thresholds=frozenset([9, 10]))

    assert identifier is not None
    assert identifier["parser"]["keywords"]["thresholds"] == {"set_type": "frozenset", "items": [10, 9]}


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (CategoryConflictPolicy.PREFER_RESPONSE, CategoryConflictPolicy.REJECT_CONFLICT),
        (_ParserSettings(threshold=0.5), _ParserSettings(threshold=0.7)),
        ([1, 2], (1, 2)),
        (frozenset(["a"]), ["a"]),
    ],
    ids=["enum-member", "model-field", "list-vs-tuple", "set-vs-list"],
)
def test_callable_replay_identifier_distinguishes_parser_configuration(first: Any, second: Any) -> None:
    first_identifier = _replay_identifier_for(option=first)
    second_identifier = _replay_identifier_for(option=second)

    assert first_identifier is not None
    assert second_identifier is not None
    assert json.dumps(first_identifier, sort_keys=True) != json.dumps(second_identifier, sort_keys=True)


@pytest.mark.parametrize(
    "option",
    [object(), {1: "non-string key"}, {"nested": object()}, [1, object()], frozenset([object()])],
    ids=["object", "non-string-key", "nested-in-dict", "nested-in-list", "nested-in-set"],
)
def test_callable_replay_identifier_disables_replay_for_unstable_parser_options(option: Any) -> None:
    assert _replay_identifier_for(option=option) is None


def test_callable_replay_identifier_disables_replay_for_nested_function_parser() -> None:
    def nested_parser(response: str) -> dict[str, Any]:
        return {"score_value": response, "rationale": "Nested parser"}

    handler = CallableResponseHandler(parser=nested_parser, parser_fingerprint="parser-v1")

    assert handler._get_replay_identifier() is None
