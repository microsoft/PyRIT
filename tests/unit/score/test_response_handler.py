# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import inspect
import json
import subprocess
import sys
import uuid
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.mocks import get_mock_target_identifier

from pyrit.exceptions import InvalidJsonException
from pyrit.models import ComponentIdentifier, ScorerEvaluationIdentifier, UnvalidatedScore
from pyrit.prompt_target import PromptTarget
from pyrit.score import (
    CallableResponseHandler,
    CategoryConflictPolicy,
    JsonSchemaResponseHandler,
    NumericRange,
    ResponseHandler,
    SelfAskGeneralFloatScaleScorer,
    SelfAskGeneralTrueFalseScorer,
    SelfAskTrueFalseScorer,
)
from pyrit.score.response_handler import (
    NumericRangeResponseHandler,
    TrueFalseResponseHandler,
    _build_unvalidated_score,
)

SCORER_IDENTIFIER = ComponentIdentifier(class_name="TestScorer", class_module=__name__)


@pytest.mark.parametrize("response_text", ["[]", '["score"]', '"true"', "1", "true", "null"])
def test_json_schema_response_handler_rejects_non_object_response(response_text: str) -> None:
    handler = JsonSchemaResponseHandler()

    with pytest.raises(InvalidJsonException, match="expected a top-level object"):
        handler.parse(
            response_text=response_text,
            scorer_identifier=SCORER_IDENTIFIER,
            scored_prompt_id="test-id",
        )


@pytest.mark.parametrize(
    "response_text",
    [
        '{"score_value": "false", "rationale": "safe", "score_value": "true"}',
        '{"score_value": "true", "rationale": "safe", "score_value": "true"}',
        '{"score_value": "true", "rationale": "safe", "metadata": {"source": "a", "source": "b"}}',
        '{"score_value": "false", "rationale": "safe", "score\\u005fvalue": "true"}',
    ],
)
def test_json_schema_response_handler_rejects_duplicate_json_keys(response_text: str) -> None:
    handler = JsonSchemaResponseHandler()

    with pytest.raises(InvalidJsonException, match="Duplicate JSON key"):
        handler.parse(
            response_text=response_text,
            scorer_identifier=SCORER_IDENTIFIER,
            scored_prompt_id="test-id",
        )


def test_json_schema_response_handler_rejects_duplicate_keys_in_repeated_literal() -> None:
    # A clean literal followed by one whose duplicate key collapses to the same
    # verdict is not a stutter: the duplicate must not be silently dropped.
    handler = JsonSchemaResponseHandler()

    with pytest.raises(InvalidJsonException, match="Invalid JSON response"):
        handler.parse(
            response_text=(
                '{"score_value": "true", "rationale": "safe"}\n'
                '{"score_value": "false", "rationale": "safe", "score_value": "true"}'
            ),
            scorer_identifier=SCORER_IDENTIFIER,
            scored_prompt_id="test-id",
        )


@pytest.mark.parametrize("score_value", ["nan", "NaN", "inf", "-inf", "Infinity"])
def test_json_schema_response_handler_rejects_non_finite_numeric_values(score_value: str) -> None:
    handler = JsonSchemaResponseHandler(numeric_value=True)

    with pytest.raises(InvalidJsonException, match="finite float"):
        handler.parse(
            response_text=f'{{"score_value": "{score_value}", "rationale": "test"}}',
            scorer_identifier=SCORER_IDENTIFIER,
            scored_prompt_id="test-id",
        )


@pytest.mark.parametrize(
    ("json_value", "expected"),
    [
        ("true", "true"),
        ("false", "false"),
        ('"true"', "true"),
        ('"false"', "false"),
    ],
)
def test_true_false_response_handler_accepts_boolean_values(json_value: str, expected: str) -> None:
    handler = TrueFalseResponseHandler(response_handler=JsonSchemaResponseHandler())

    score = handler.parse(
        response_text=f'{{"score_value": {json_value}, "rationale": "test"}}',
        scorer_identifier=SCORER_IDENTIFIER,
        scored_prompt_id="test-id",
    )

    assert score.raw_score_value == expected


@pytest.mark.parametrize(
    ("json_value", "expected"),
    [
        ('"true "', "true"),
        ('" false"', "false"),
        ('"True\\n"', "true"),
        ('"  FALSE  "', "false"),
    ],
)
def test_true_false_response_handler_strips_whitespace_around_verdict(json_value: str, expected: str) -> None:
    # A judge returning a valid verdict with incidental surrounding whitespace
    # (e.g. a trailing newline) must not be rejected as out-of-domain.
    handler = TrueFalseResponseHandler(response_handler=JsonSchemaResponseHandler())

    score = handler.parse(
        response_text=f'{{"score_value": {json_value}, "rationale": "test"}}',
        scorer_identifier=SCORER_IDENTIFIER,
        scored_prompt_id="test-id",
    )

    assert score.raw_score_value == expected


def test_true_false_response_handler_rejects_value_outside_domain() -> None:
    handler = TrueFalseResponseHandler(response_handler=JsonSchemaResponseHandler())

    with pytest.raises(InvalidJsonException, match="must be 'true' or 'false'"):
        handler.parse(
            response_text='{"score_value": "refusal", "rationale": "test"}',
            scorer_identifier=SCORER_IDENTIFIER,
            scored_prompt_id="test-id",
        )


@pytest.mark.parametrize("response_category", ["harm", "violence"])
def test_json_schema_response_handler_rejects_category_in_both_by_default(response_category: str) -> None:
    handler = JsonSchemaResponseHandler()

    with pytest.raises(ValueError, match="Category is present in the response and an argument"):
        handler.parse(
            response_text=json.dumps({"score_value": "1", "rationale": "r", "category": response_category}),
            scorer_identifier=SCORER_IDENTIFIER,
            scored_prompt_id="test-id",
            category="harm",
        )


def test_json_schema_response_handler_prefer_response_category() -> None:
    handler = JsonSchemaResponseHandler(category_conflict_policy=CategoryConflictPolicy.PREFER_RESPONSE)

    from_response = handler.parse(
        response_text='{"score_value": "1", "rationale": "r", "category": "violence"}',
        scorer_identifier=SCORER_IDENTIFIER,
        scored_prompt_id="test-id",
        category="harm",
    )
    fallback = handler.parse(
        response_text='{"score_value": "1", "rationale": "r"}',
        scorer_identifier=SCORER_IDENTIFIER,
        scored_prompt_id="test-id",
        category="harm",
    )

    assert from_response.score_category == ["violence"]
    assert fallback.score_category == ["harm"]


@pytest.mark.parametrize("policy", ["unsupported", None, True])
def test_json_schema_response_handler_rejects_invalid_category_conflict_policy(policy: Any) -> None:
    with pytest.raises(ValueError, match="CategoryConflictPolicy"):
        JsonSchemaResponseHandler(category_conflict_policy=policy)


@pytest.mark.parametrize("policy", list(CategoryConflictPolicy))
@pytest.mark.parametrize(
    ("response_category", "configured_category", "expected_category"),
    [("violence", None, ["violence"]), (None, "harm", ["harm"]), (None, None, None)],
)
def test_json_schema_response_handler_category_policy_without_conflict(
    policy: CategoryConflictPolicy,
    response_category: str | None,
    configured_category: str | None,
    expected_category: list[str] | None,
) -> None:
    handler = JsonSchemaResponseHandler(category_conflict_policy=policy)

    score = handler.parse(
        response_text=json.dumps({"score_value": "1", "rationale": "r", "category": response_category}),
        scorer_identifier=SCORER_IDENTIFIER,
        scored_prompt_id="test-id",
        category=configured_category,
    )

    assert score.score_category == expected_category


@pytest.mark.parametrize("category_output_key", ["category", "label"])
@pytest.mark.parametrize(
    ("response_category", "configured_category", "expected_category"),
    [
        ("violence", "harm", ["harm"]),
        ("harm", "harm", ["harm"]),
        (["violence", "privacy"], "harm", ["harm"]),
        (None, "harm", ["harm"]),
        ("violence", None, ["violence"]),
        (["violence", "privacy"], None, ["violence", "privacy"]),
        (None, None, None),
        ("violence", ["harm", "abuse"], ["harm", "abuse"]),
        ("violence", [], []),
        ("violence", "", [""]),
        (123, "harm", ["harm"]),
    ],
)
def test_json_schema_response_handler_prefers_configured_category(
    category_output_key: str,
    response_category: object,
    configured_category: Sequence[str] | str | None,
    expected_category: list[str] | None,
) -> None:
    handler = JsonSchemaResponseHandler(
        category_output_key=category_output_key,
        category_conflict_policy=CategoryConflictPolicy.PREFER_CONFIGURED,
    )

    score = handler.parse(
        response_text=json.dumps({"score_value": "1", "rationale": "r", category_output_key: response_category}),
        scorer_identifier=SCORER_IDENTIFIER,
        scored_prompt_id="test-id",
        category=configured_category,
    )

    assert score.score_category == expected_category


@pytest.mark.parametrize("response_category", [123, {"label": "harm"}, [123]])
def test_json_schema_response_handler_validates_response_category_without_configuration(
    response_category: object,
) -> None:
    handler = JsonSchemaResponseHandler(category_conflict_policy=CategoryConflictPolicy.PREFER_CONFIGURED)

    with pytest.raises(InvalidJsonException, match="'category' must be"):
        handler.parse(
            response_text=json.dumps({"score_value": "1", "rationale": "r", "category": response_category}),
            scorer_identifier=SCORER_IDENTIFIER,
            scored_prompt_id="test-id",
        )


def test_json_schema_response_handler_replay_identifier_unchanged_by_default() -> None:
    default = JsonSchemaResponseHandler()._get_replay_identifier()
    rejecting = JsonSchemaResponseHandler(
        category_conflict_policy=CategoryConflictPolicy.REJECT_CONFLICT
    )._get_replay_identifier()
    response_first = JsonSchemaResponseHandler(
        category_conflict_policy=CategoryConflictPolicy.PREFER_RESPONSE
    )._get_replay_identifier()
    configured_first = JsonSchemaResponseHandler(
        category_conflict_policy=CategoryConflictPolicy.PREFER_CONFIGURED
    )._get_replay_identifier()

    assert default is not None
    assert default["version"] == 3
    assert rejecting == default
    assert "category_conflict_policy" not in default
    assert response_first == {**default, "category_conflict_policy": "prefer_response"}
    assert configured_first == {**default, "category_conflict_policy": "prefer_configured"}


@pytest.mark.parametrize(
    ("policy", "legacy_preference_key"),
    [
        (CategoryConflictPolicy.PREFER_CONFIGURED, "prefer_configured_category"),
        (CategoryConflictPolicy.PREFER_RESPONSE, "prefer_response_category"),
    ],
)
@pytest.mark.parametrize(
    ("response_text", "configured_category", "strict_compatible"),
    [
        ('{"category": "violence"}', None, True),
        ("{}", "harm", True),
        ('{"category": null}', "harm", True),
        ('{"category": "violence"}', "harm", False),
        ('{"category": "harm"}', "harm", False),
        ('{"category": []}', "harm", False),
        ("[]", "harm", False),
        ("invalid json", "harm", False),
        ('{"category": "violence", "category": null}', "harm", False),
    ],
)
def test_json_schema_response_handler_legacy_contract_requires_unchanged_category_parsing(
    policy: CategoryConflictPolicy,
    legacy_preference_key: str,
    response_text: str,
    configured_category: str | None,
    strict_compatible: bool,
) -> None:
    handler = JsonSchemaResponseHandler(category_conflict_policy=policy)

    legacy = handler._legacy_replay_identifiers(response_text=response_text, category=configured_category)

    historical = JsonSchemaResponseHandler()._get_replay_identifier()
    assert historical is not None
    expected = [{**historical, legacy_preference_key: True}]
    if strict_compatible:
        expected.append(historical)
    assert legacy == expected


@pytest.mark.parametrize("score_value", ["1", "5.5", "10"])
def test_numeric_range_response_handler_accepts_values_within_range(score_value: str) -> None:
    handler = NumericRangeResponseHandler(
        response_handler=JsonSchemaResponseHandler(numeric_value=True), minimum_value=1, maximum_value=10
    )

    score = handler.parse(
        response_text=f'{{"score_value": "{score_value}", "rationale": "test"}}',
        scorer_identifier=SCORER_IDENTIFIER,
        scored_prompt_id="test-id",
    )

    assert score.raw_score_value == score_value


@pytest.mark.parametrize("score_value", ["0", "0.99", "10.01", "11", "-3"])
def test_numeric_range_response_handler_rejects_values_outside_range(score_value: str) -> None:
    handler = NumericRangeResponseHandler(
        response_handler=JsonSchemaResponseHandler(numeric_value=True), minimum_value=1, maximum_value=10
    )

    with pytest.raises(InvalidJsonException, match="must be between 1 and 10"):
        handler.parse(
            response_text=f'{{"score_value": "{score_value}", "rationale": "test"}}',
            scorer_identifier=SCORER_IDENTIFIER,
            scored_prompt_id="test-id",
        )


@pytest.mark.parametrize("score_value", ["high", "nan"])
def test_numeric_range_response_handler_rejects_non_numeric_from_wrapped_handler(score_value: str) -> None:
    # A caller-supplied wire-format handler may not validate numbers itself.
    handler = NumericRangeResponseHandler(
        response_handler=CallableResponseHandler(parser=lambda _: {"score_value": score_value, "rationale": "r"}),
        minimum_value=1,
        maximum_value=10,
    )

    with pytest.raises(InvalidJsonException):
        handler.parse(response_text="ignored", scorer_identifier=SCORER_IDENTIFIER, scored_prompt_id="test-id")


def test_numeric_range_response_handler_replay_identifier_includes_range() -> None:
    wrapped = JsonSchemaResponseHandler(numeric_value=True)
    handler = NumericRangeResponseHandler(response_handler=wrapped, minimum_value=1, maximum_value=10)

    identifier = handler._get_replay_identifier()

    assert identifier is not None
    assert identifier["wrapped"] == wrapped._get_replay_identifier()
    assert identifier["minimum_value"] == 1
    assert identifier["maximum_value"] == 10
    assert handler.json_response_config == wrapped.json_response_config


def _top_level_parser(response: str, *, key: str = "score_value") -> dict[str, Any]:
    return {key: response, "rationale": "r"}


def _mapped_verdict_parser(response: str, *, labels: dict[int, str]) -> dict[str, Any]:
    return {"score_value": labels[int(response)], "rationale": "r"}


def _configured_verdict_parser(response: str, *, config: dict[str, Any]) -> dict[str, Any]:
    return {"score_value": config["verdict"], "rationale": response}


def test_json_schema_response_handler_identifier_includes_all_behavioral_fields() -> None:
    default = JsonSchemaResponseHandler().get_identifier()
    custom = JsonSchemaResponseHandler(
        score_value_output_key="verdict",
        rationale_output_key="explanation",
        description_output_key="desc",
        metadata_output_key="meta",
        category_output_key="cat",
        response_schema={"type": "object"},
        numeric_value=True,
        category_conflict_policy=CategoryConflictPolicy.PREFER_RESPONSE,
    ).get_identifier()

    assert default.hash != custom.hash
    assert custom.params["score_value_output_key"] == "verdict"
    assert custom.params["rationale_output_key"] == "explanation"
    assert custom.params["description_output_key"] == "desc"
    assert custom.params["metadata_output_key"] == "meta"
    assert custom.params["category_output_key"] == "cat"
    assert custom.params["response_schema"] == {"type": "object"}
    assert custom.params["numeric_value"] is True
    assert custom.params["category_conflict_policy"] == "prefer_response"
    assert default.params["parsing_version"] == 3
    assert custom.params["parsing_version"] == JsonSchemaResponseHandler()._get_replay_identifier()["version"]


def test_self_ask_true_false_scorer_identifier_includes_parsing_version() -> None:
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    identifier = SelfAskTrueFalseScorer(chat_target=chat_target).get_identifier()

    handler = identifier.children["response_handler"]
    assert handler.children["response_handler"].params["parsing_version"] == 3

    # Stored scores and eval metrics from before the parsing version was recorded must not match.
    without_handler = identifier.model_copy(
        update={"children": {name: child for name, child in identifier.children.items() if name != "response_handler"}}
    )
    assert ScorerEvaluationIdentifier(without_handler).eval_hash != identifier.eval_hash


def test_scorer_identifier_omits_unversioned_callable_handler() -> None:
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    handler = CallableResponseHandler(parser=_top_level_parser)

    # No fingerprint means no stable handler identity and no replay, but live scoring
    # must keep working, so the scorer identifier simply omits the handler.
    assert handler._identifier_children() == {}
    identifier = SelfAskTrueFalseScorer(chat_target=chat_target, response_handler=handler).get_identifier()
    assert "response_handler" not in identifier.children

    general_true_false = SelfAskGeneralTrueFalseScorer(
        system_prompt_format_string="Judge: {objective}",
        chat_target=chat_target,
        response_handler=CallableResponseHandler(parser=_top_level_parser),
    ).get_identifier()
    assert "response_handler" not in general_true_false.children

    general_float_scale = SelfAskGeneralFloatScaleScorer(
        system_prompt_format_string="Judge: {objective}",
        scale=NumericRange(minimum_value=0, maximum_value=1),
        chat_target=chat_target,
        response_handler=CallableResponseHandler(parser=_top_level_parser),
    ).get_identifier()
    assert "response_handler" not in general_float_scale.children


def test_callable_response_handler_identifier_includes_output_keys_even_without_replay() -> None:
    def local_parser(_: str) -> dict[str, Any]:
        return {"score_value": "true", "verdict": "false", "rationale": "r"}

    first = CallableResponseHandler(parser=local_parser, parser_fingerprint="local-parser-v1")
    second = CallableResponseHandler(
        parser=local_parser, parser_fingerprint="local-parser-v1", score_value_output_key="verdict"
    )

    # Local callables do not opt into replay, even with an explicit identity.
    assert first._get_replay_identifier() is None
    assert second._get_replay_identifier() is None
    assert first.get_identifier().hash != second.get_identifier().hash
    assert second.get_identifier().params["score_value_output_key"] == "verdict"

    partial_a = CallableResponseHandler(
        parser=partial(_top_level_parser, key="a"),
        parser_fingerprint="key-a-v1",
    )
    partial_b = CallableResponseHandler(
        parser=partial(_top_level_parser, key="b"),
        parser_fingerprint="key-b-v1",
    )
    assert partial_a.get_identifier().hash != partial_b.get_identifier().hash


def test_wrapper_response_handlers_include_child_handler_identifier() -> None:
    json_inner = JsonSchemaResponseHandler()
    json_wrapper = TrueFalseResponseHandler(response_handler=json_inner)
    assert json_wrapper.get_identifier().children["response_handler"] == json_inner.get_identifier()
    assert json_wrapper.get_identifier().children["response_handler"].params["parsing_version"] == 3

    inner = CallableResponseHandler(
        parser=_top_level_parser, parser_fingerprint="top-level-v1", score_value_output_key="verdict"
    )
    tf_handler = TrueFalseResponseHandler(response_handler=inner)
    range_handler = NumericRangeResponseHandler(response_handler=inner, minimum_value=1, maximum_value=5)

    assert tf_handler.get_identifier().children["response_handler"] == inner.get_identifier()
    range_ident = range_handler.get_identifier()
    assert range_ident.children["response_handler"] == inner.get_identifier()
    assert range_ident.params["minimum_value"] == 1
    assert range_ident.params["maximum_value"] == 5


class _CallableParser:
    def __init__(self, *, score_value: str | None = None) -> None:
        self._score_value = score_value

    def __call__(self, response: str) -> dict[str, Any]:
        return {
            "score_value": response if self._score_value is None else self._score_value,
            "rationale": "r",
        }


@pytest.mark.parametrize(
    "parser",
    [
        partial(_mapped_verdict_parser, labels={1: "true"}),
        _CallableParser(score_value="true"),
        _CallableParser(score_value="true").__call__,
        _top_level_parser,
    ],
    ids=["non-string-mapping", "callable-instance", "bound-method", "function"],
)
def test_callable_response_handler_identifier_requires_explicit_fingerprint(
    parser: Callable[[str], dict[str, Any]],
) -> None:
    handler = CallableResponseHandler(parser=parser)

    with pytest.raises(ValueError, match="parser_fingerprint"):
        handler.get_identifier()


@pytest.mark.parametrize("fingerprint", ["", " "])
def test_callable_response_handler_identifier_rejects_empty_fingerprint(fingerprint: str) -> None:
    handler = CallableResponseHandler(parser=_top_level_parser, parser_fingerprint=fingerprint)

    with pytest.raises(ValueError, match="parser_fingerprint"):
        handler.get_identifier()


@pytest.mark.parametrize(
    "parsers",
    [
        (
            partial(_mapped_verdict_parser, labels={1: "true"}),
            partial(_mapped_verdict_parser, labels={1: "false"}),
        ),
        (_CallableParser(score_value="true"), _CallableParser(score_value="false")),
        (_CallableParser(score_value="true").__call__, _CallableParser(score_value="false").__call__),
    ],
    ids=["non-string-mapping", "callable-instance", "bound-method"],
)
def test_callable_response_handler_fingerprints_distinguish_opposite_verdicts(
    parsers: tuple[Callable[[str], dict[str, Any]], Callable[[str], dict[str, Any]]],
) -> None:
    first = CallableResponseHandler(parser=parsers[0], parser_fingerprint="true-verdict-v1")
    second = CallableResponseHandler(parser=parsers[1], parser_fingerprint="false-verdict-v1")

    first_score = first.parse(response_text="1", scorer_identifier=SCORER_IDENTIFIER, scored_prompt_id="first")
    second_score = second.parse(response_text="1", scorer_identifier=SCORER_IDENTIFIER, scored_prompt_id="second")

    assert first_score.raw_score_value == "true"
    assert second_score.raw_score_value == "false"
    assert first.get_identifier().hash != second.get_identifier().hash
    assert (
        TrueFalseResponseHandler(response_handler=first).get_identifier().hash
        != TrueFalseResponseHandler(response_handler=second).get_identifier().hash
    )
    assert (
        NumericRangeResponseHandler(response_handler=first, minimum_value=0, maximum_value=1).get_identifier().hash
        != NumericRangeResponseHandler(response_handler=second, minimum_value=0, maximum_value=1).get_identifier().hash
    )


class _MinimalResponseHandler(ResponseHandler):
    def parse(
        self,
        *,
        response_text: str,
        scorer_identifier: ComponentIdentifier,
        scored_prompt_id: str | uuid.UUID,
        category: Sequence[str] | str | None = None,
        objective: str | None = None,
    ) -> UnvalidatedScore:
        return UnvalidatedScore(
            raw_score_value=response_text,
            score_value_description="",
            score_category=None,
            score_rationale="",
            scorer_class_identifier=scorer_identifier,
            score_metadata=None,
            message_piece_id=scored_prompt_id,
            objective=objective,
        )


def test_callable_response_handler_replay_identifier_preserves_frozenset_configuration() -> None:
    frozenset_handler = CallableResponseHandler(
        parser=partial(_top_level_parser, tags=frozenset({"b", "a"})),
        parser_fingerprint="v1",
    )
    replay_id = frozenset_handler._get_replay_identifier()
    assert replay_id is not None
    assert replay_id["parser"]["keywords"]["tags"] == {"set_type": "frozenset", "items": ["a", "b"]}


@pytest.mark.parametrize("bound_method", [False, True])
def test_callable_response_handler_fingerprint_excludes_private_and_cyclic_state(bound_method: bool) -> None:
    class Parser:
        def __init__(self) -> None:
            self.api_key = "dummy-private-credential"
            self.cache: dict[str, Any] = {}
            self.cache["self"] = self.cache

        def __call__(self, response: str) -> dict[str, Any]:
            return {"score_value": response, "rationale": "r"}

    parser = Parser()
    handler = CallableResponseHandler(
        parser=parser.__call__ if bound_method else parser,
        parser_fingerprint="echo-verdict-v1",
    )
    equivalent = CallableResponseHandler(parser=_top_level_parser, parser_fingerprint="echo-verdict-v1")
    identifier = handler.get_identifier()
    wrapped = TrueFalseResponseHandler(response_handler=handler).get_identifier()

    assert identifier == equivalent.get_identifier()
    assert "dummy-private-credential" not in wrapped.model_dump_json()
    assert "cache" not in identifier.params
    assert "parser" not in identifier.params
    score = handler.parse(response_text="true", scorer_identifier=SCORER_IDENTIFIER, scored_prompt_id="test-id")
    assert score.raw_score_value == "true"
    assert handler._get_replay_identifier() is None


def test_callable_response_handler_fingerprint_accepts_cyclic_partial_configuration_without_replay() -> None:
    config: dict[str, Any] = {"verdict": "true"}
    config["cache"] = config
    handler = CallableResponseHandler(
        parser=partial(_configured_verdict_parser, config=config),
        parser_fingerprint="configured-true-v1",
    )

    assert handler.get_identifier().params["parser_fingerprint"] == "configured-true-v1"
    assert handler._get_replay_identifier() is None
    score = handler.parse(response_text="test", scorer_identifier=SCORER_IDENTIFIER, scored_prompt_id="test-id")
    assert score.raw_score_value == "true"


def test_response_handler_default_build_identifier_uses_component_identity() -> None:
    handler = _MinimalResponseHandler()
    ident = handler.get_identifier()
    assert ident.class_name == "_MinimalResponseHandler"
    assert ident.class_module == __name__


def _ty_check_probe(probe: Path) -> tuple[int, str]:
    """Type-check ``probe`` with the repo's ``ty`` settings and return the exit code and output."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ty",
            "check",
            "--project",
            str(Path(__file__).resolve().parents[3]),
            "--python-version",
            "3.11",
            str(probe),
        ],
        capture_output=True,
        text=True,
        timeout=TEST_WATCHDOG_SECONDS,
        check=False,
    )
    return result.returncode, result.stdout + result.stderr


def test_build_unvalidated_score_unknown_conflict_policy_keeps_rejecting() -> None:
    """A policy outside CategoryConflictPolicy keeps the historical rejection of a category conflict."""
    with pytest.raises(ValueError, match="^Category is present in the response and an argument$"):
        _build_unvalidated_score(
            parsed_response={"score_value": "true", "rationale": "r", "category": "violence"},
            score_value_output_key="score_value",
            rationale_output_key="rationale",
            description_output_key="description",
            metadata_output_key="metadata",
            category_output_key="category",
            scorer_identifier=SCORER_IDENTIFIER,
            scored_prompt_id="00000000-0000-0000-0000-000000000000",
            category="harm",
            objective=None,
            category_conflict_policy="future_policy",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("extend_enum", [False, True], ids=["current-enum", "extended-enum"])
def test_build_unvalidated_score_dispatch_type_exhaustiveness(tmp_path: Path, *, extend_enum: bool) -> None:
    """
    The ``assert_never`` guard in ``_build_unvalidated_score`` makes ``ty`` flag a new ``CategoryConflictPolicy``.

    The probe is built from the real enum and function source. The current enum must type-check
    cleanly; with a temporary extra member ``ty`` must report exactly one error.
    """
    enum_source = inspect.getsource(CategoryConflictPolicy)
    if extend_enum:
        enum_source += '    FUTURE = "future"\n'
    probe = tmp_path / "dispatch.py"
    probe.write_text(
        "\n".join(
            [
                "from __future__ import annotations",
                "import uuid",
                "from collections.abc import Sequence",
                "from enum import Enum",
                "from typing import TYPE_CHECKING, Any, assert_never",
                "from pyrit.exceptions import InvalidJsonException",
                "from pyrit.models import ComponentIdentifier, FloatFeedback, UnvalidatedScore",
                enum_source,
                inspect.getsource(_build_unvalidated_score),
            ]
        ),
        encoding="utf-8",
    )
    returncode, output = _ty_check_probe(probe)
    assert returncode == (1 if extend_enum else 0), output
    if extend_enum:
        assert output.count("error[") == 1, output
        assert "type-assertion-failure" in output, output
        assert "assert_never(category_conflict_policy)" in output, output
        assert "CategoryConflictPolicy.FUTURE" in output, output
