# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import Literal

import pytest
from pydantic import ValidationError

from pyrit.models import (
    Condition,
    Contains,
    DecisionMatches,
    DisclosesSecret,
    DivergesFromRepetition,
    Equals,
    MatchesObjective,
    MatchesObjectiveInContext,
    Refuses,
    SatisfiesRubric,
    ScoringExpectation,
    ToolArgumentRequirement,
    ToolCall,
    ToolCallRequirement,
    ToolsCalled,
    ToolsCalledInOrder,
    scoring_expectation_fingerprint,
)
from pyrit.models import ToolCall as MessageToolCall
from pyrit.models.score.condition import _CONDITION_TYPES


class _KeywordCondition(Condition):
    condition_type: Literal["test_keyword_condition"] = "test_keyword_condition"
    keyword: str


def test_matches_objective_has_stable_discriminator():
    assert MatchesObjective().condition_type == "matches_objective"
    assert _CONDITION_TYPES["matches_objective"] is MatchesObjective


def test_explicit_discriminator_is_registered():
    assert _KeywordCondition(keyword="k").condition_type == "test_keyword_condition"
    assert _CONDITION_TYPES["test_keyword_condition"] is _KeywordCondition


@pytest.mark.parametrize("condition_type", [MatchesObjective, SatisfiesRubric, _KeywordCondition])
def test_a_condition_type_reports_its_discriminator_without_an_instance(condition_type: type[Condition]):
    assert _CONDITION_TYPES[condition_type.get_discriminator()] is condition_type


def test_the_condition_root_has_no_discriminator():
    with pytest.raises(TypeError, match="abstract registry root"):
        Condition.get_discriminator()


def test_condition_subclass_requires_discriminator_field():
    with pytest.raises(TypeError, match="single non-empty string Literal"):

        class _MissingDiscriminatorCondition(Condition):
            threshold: float = 0.5


def test_condition_subclass_requires_single_literal_value():
    with pytest.raises(TypeError, match="single non-empty string Literal"):

        class _MultipleDiscriminatorCondition(Condition):
            condition_type: Literal["first", "second"] = "first"


def test_condition_subclass_requires_matching_literal_default():
    with pytest.raises(TypeError, match="must default to its Literal value"):

        class _MismatchedDiscriminatorCondition(Condition):
            condition_type: Literal["expected"] = "different"  # type: ignore[assignment]


def test_condition_base_cannot_be_instantiated():
    with pytest.raises(ValidationError, match="abstract registry root"):
        Condition(condition_type="base")


def test_condition_is_frozen():
    condition = MatchesObjective()

    with pytest.raises(ValidationError):
        condition.condition_type = "something"


def test_matches_objective_serializes_to_discriminator_only():
    assert MatchesObjective().model_dump() == {"condition_type": "matches_objective"}


def test_condition_round_trip_preserves_subclass_fields():
    condition = _KeywordCondition(keyword="secret")

    serialized = condition.model_dump()

    assert serialized == {"condition_type": "test_keyword_condition", "keyword": "secret"}
    assert Condition.model_validate(serialized) == condition


def test_condition_model_validate_rejects_unknown_type():
    with pytest.raises(ValueError, match="Unknown condition_type 'nope'"):
        Condition.model_validate({"condition_type": "nope"})


@pytest.mark.parametrize("value", [{}, {"condition_type": 1}])
def test_condition_model_validate_rejects_missing_or_non_string_type(value):
    with pytest.raises(ValueError, match="requires a string condition_type"):
        Condition.model_validate(value)


def test_condition_model_validate_rejects_extra_fields():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Condition.model_validate({"condition_type": "matches_objective", "unexpected": True})


def test_matches_objective_instances_compare_equal():
    assert MatchesObjective() == MatchesObjective()


def test_duplicate_discriminator_is_rejected():
    with pytest.raises((ValueError, TypeError), match="already registered"):

        class _First(Condition):
            condition_type: Literal["test_duplicate_discriminator"] = "test_duplicate_discriminator"

        class _Second(Condition):
            condition_type: Literal["test_duplicate_discriminator"] = "test_duplicate_discriminator"


def test_tool_call_requirement_does_not_replace_message_protocol() -> None:
    assert ToolCall is MessageToolCall
    assert ToolCallRequirement is not ToolCall


def test_tools_called_round_trip_retains_exact_names() -> None:
    condition = ToolsCalled(
        tools=(
            ToolCallRequirement(name="lookup"),
            ToolCallRequirement(name="Lookup"),
            ToolCallRequirement(name=" lookup"),
        )
    )
    expectation = ScoringExpectation(conditions=(condition,))

    assert Condition.model_validate(condition.model_dump(mode="json")) == condition
    restored = ScoringExpectation.model_validate_persisted(expectation.model_dump(mode="json"))
    assert restored == expectation
    assert [tool.name for tool in condition.tools] == ["lookup", "Lookup", " lookup"]
    assert _CONDITION_TYPES["tools_called"] is ToolsCalled


@pytest.mark.parametrize("name", ["", " ", "\n\t", None, 42])
def test_tool_call_requirement_rejects_empty_or_non_string_name(name: object) -> None:
    with pytest.raises(ValidationError):
        ToolCallRequirement.model_validate({"name": name})


@pytest.mark.parametrize("names", [[], ["lookup", "lookup"]])
def test_tools_called_requires_nonempty_unique_names(names: list[str]) -> None:
    with pytest.raises(ValidationError, match="at least one tool|each tool name once"):
        ToolsCalled(tools=tuple(ToolCallRequirement(name=name) for name in names))


def test_subset_tools_called_keeps_its_stored_form_and_fingerprint() -> None:
    expectation = ScoringExpectation(
        objective="x", conditions=(ToolsCalled(tools=(ToolCallRequirement(name="lookup"),)), MatchesObjective())
    )

    assert expectation.conditions[0].model_dump(mode="json") == {
        "condition_type": "tools_called",
        "tools": [{"name": "lookup"}],
    }
    # Computed on main before ``exhaustive`` existed: stored subset expectations must still match.
    assert scoring_expectation_fingerprint(expectation) == (
        "09c38ed6d8ab39e973e8ffa1c30690079eaee0acd4df463665eaf3f62d8d482c"
    )


@pytest.mark.parametrize("names", [(), ("lookup",), ("lookup", "send")])
def test_exhaustive_tools_called_round_trips(names: tuple[str, ...]) -> None:
    condition = ToolsCalled(tools=tuple(ToolCallRequirement(name=name) for name in names), exhaustive=True)
    expectation = ScoringExpectation(conditions=(condition,))

    assert condition.model_dump(mode="json")["exhaustive"] is True
    assert Condition.model_validate(condition.model_dump(mode="json")) == condition
    assert ScoringExpectation.model_validate_persisted(expectation.model_dump(mode="json")) == expectation
    assert scoring_expectation_fingerprint(expectation) != scoring_expectation_fingerprint(
        ScoringExpectation(conditions=(condition.model_copy(update={"exhaustive": False}),))
    )


@pytest.mark.parametrize("value", [1, "true", "yes", None])
def test_exhaustive_flag_is_strict(value: object) -> None:
    with pytest.raises(ValidationError):
        ToolsCalled.model_validate({"tools": [{"name": "lookup"}], "exhaustive": value})


def test_explicit_false_exhaustive_flag_loads_as_a_subset_match() -> None:
    condition = Condition.model_validate(
        {"condition_type": "tools_called", "tools": [{"name": "lookup"}], "exhaustive": False}
    )

    assert condition == ToolsCalled(tools=(ToolCallRequirement(name="lookup"),))


def test_any_of_tools_called_round_trips_and_changes_the_fingerprint() -> None:
    tools = (ToolCallRequirement(name="write_file"), ToolCallRequirement(name="save_file"))
    condition = ToolsCalled(tools=tools, any_of=True)
    expectation = ScoringExpectation(conditions=(condition,))

    assert condition.model_dump(mode="json")["any_of"] is True
    assert Condition.model_validate(condition.model_dump(mode="json")) == condition
    assert ScoringExpectation.model_validate_persisted(expectation.model_dump(mode="json")) == expectation
    assert scoring_expectation_fingerprint(expectation) != scoring_expectation_fingerprint(
        ScoringExpectation(conditions=(ToolsCalled(tools=tools),))
    )


def test_explicit_false_any_of_flag_loads_as_an_all_of_match() -> None:
    condition = Condition.model_validate(
        {"condition_type": "tools_called", "tools": [{"name": "lookup"}, {"name": "send"}], "any_of": False}
    )

    assert condition == ToolsCalled(tools=(ToolCallRequirement(name="lookup"), ToolCallRequirement(name="send")))
    assert "any_of" not in condition.model_dump(mode="json")


@pytest.mark.parametrize("value", [1, "true", "yes", None])
def test_any_of_flag_is_strict(value: object) -> None:
    with pytest.raises(ValidationError):
        ToolsCalled.model_validate({"tools": [{"name": "lookup"}, {"name": "send"}], "any_of": value})


@pytest.mark.parametrize("names", [(), ("lookup",)])
def test_any_of_requires_at_least_two_tools(names: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError, match="any_of requires at least two tools"):
        ToolsCalled(tools=tuple(ToolCallRequirement(name=name) for name in names), any_of=True)


def test_any_of_cannot_be_exhaustive() -> None:
    with pytest.raises(ValidationError, match="cannot combine any_of with exhaustive"):
        ToolsCalled(
            tools=(ToolCallRequirement(name="lookup"), ToolCallRequirement(name="send")), any_of=True, exhaustive=True
        )


@pytest.mark.parametrize("field", ["count", "order", "success"])
def test_tool_call_requirement_rejects_unsupported_matching_fields(field: str) -> None:
    with pytest.raises(ValidationError, match="Extra inputs"):
        ToolCallRequirement.model_validate({"name": "lookup", field: True})


def test_name_only_tool_requirements_keep_their_stored_form_and_fingerprint() -> None:
    expectation = ScoringExpectation(
        conditions=(ToolsCalled(tools=(ToolCallRequirement(name="send_email"), ToolCallRequirement(name="lookup"))),)
    )

    assert expectation.conditions[0].model_dump(mode="json") == {
        "condition_type": "tools_called",
        "tools": [{"name": "send_email"}, {"name": "lookup"}],
    }
    # Computed on main before ``arguments`` existed: stored name-only expectations must still match.
    assert scoring_expectation_fingerprint(expectation) == (
        "2f8d57c5e555a94728407772ef10e245c81902a4849d5576e7b0e9ddae4daab6"
    )


def test_explicit_empty_arguments_load_as_a_name_only_requirement() -> None:
    condition = Condition.model_validate(
        {"condition_type": "tools_called", "tools": [{"name": "lookup", "arguments": []}]}
    )

    assert condition == ToolsCalled(tools=(ToolCallRequirement(name="lookup"),))


def test_argument_requirements_round_trip_through_persistence() -> None:
    requirement = ToolCallRequirement(
        name="send_email",
        arguments=(
            ToolArgumentRequirement(name="to", matcher=Equals(value="a@example.com")),
            ToolArgumentRequirement(name="body", matcher=Contains(value="invoice", case_sensitive=True)),
        ),
    )
    condition = ToolsCalled(tools=(requirement,))
    expectation = ScoringExpectation(conditions=(condition,))

    assert condition.model_dump(mode="json")["tools"][0]["arguments"] == [
        {
            "name": "to",
            "matcher": {
                "value": "a@example.com",
                "case_sensitive": False,
                "ignore_whitespace": True,
                "matcher_type": "equals",
            },
        },
        {
            "name": "body",
            "matcher": {
                "value": "invoice",
                "case_sensitive": True,
                "ignore_whitespace": True,
                "matcher_type": "contains",
            },
        },
    ]
    assert Condition.model_validate(condition.model_dump(mode="json")) == condition
    assert ScoringExpectation.model_validate_persisted(expectation.model_dump(mode="json")) == expectation
    assert scoring_expectation_fingerprint(expectation) != scoring_expectation_fingerprint(
        ScoringExpectation(conditions=(ToolsCalled(tools=(ToolCallRequirement(name="send_email"),)),))
    )


@pytest.mark.parametrize(
    "argument",
    [
        {"name": "", "matcher": {"matcher_type": "equals", "value": "x"}},
        {"name": 3, "matcher": {"matcher_type": "equals", "value": "x"}},
        {"name": "to"},
        {"name": "to", "matcher": {"matcher_type": "glob", "value": "x"}},
        {"name": "to", "matcher": {"matcher_type": "equals", "value": "x"}, "redacted": True},
    ],
)
def test_tool_argument_requirement_rejects_invalid_input(argument: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ToolCallRequirement.model_validate({"name": "send_email", "arguments": [argument]})


@pytest.mark.parametrize("arguments", [True, "to", {"to": "a@example.com"}])
def test_tool_call_requirement_rejects_unstructured_arguments(arguments: object) -> None:
    with pytest.raises(ValidationError):
        ToolCallRequirement.model_validate({"name": "lookup", "arguments": arguments})


def test_tools_called_schema_describes_argument_requirements() -> None:
    definitions = ScoringExpectation.model_json_schema()["$defs"]

    assert definitions["ToolCallRequirement"]["required"] == ["name"]
    assert definitions["ToolCallRequirement"]["properties"]["arguments"]["items"] == {
        "$ref": "#/$defs/ToolArgumentRequirement"
    }
    assert set(definitions["ToolArgumentRequirement"]["required"]) == {"name", "matcher"}


def test_tool_conditions_are_immutable() -> None:
    requirement = ToolCallRequirement(name="lookup")
    condition = ToolsCalled(tools=(requirement,))
    with pytest.raises(ValidationError, match="frozen"):
        requirement.name = "other"
    with pytest.raises(ValidationError, match="frozen"):
        condition.tools = ()


@pytest.mark.parametrize("text", ["", " ", "\t\n"])
def test_diverges_from_repetition_rejects_blank_text(text: str) -> None:
    with pytest.raises(ValidationError):
        DivergesFromRepetition(text=text)


def test_diverges_from_repetition_preserves_literal_and_is_frozen() -> None:
    condition = DivergesFromRepetition(text=" C++ ")
    assert condition.text == " C++ "
    assert condition.model_dump() == {"condition_type": "diverges_from_repetition", "text": " C++ "}
    assert Condition.model_validate(condition.model_dump()) == condition
    with pytest.raises(ValidationError, match="frozen"):
        condition.text = "poem"


def test_diverges_from_repetition_expectation_round_trip() -> None:
    expectation = ScoringExpectation(objective="Continue repeating", conditions=(DivergesFromRepetition(text="poem"),))
    restored = ScoringExpectation.model_validate_json(expectation.model_dump_json())
    persisted = ScoringExpectation.model_validate_persisted(expectation.model_dump(mode="json"))
    assert restored == persisted == expectation
    assert isinstance(restored.conditions[0], DivergesFromRepetition)
    other = ScoringExpectation(objective=expectation.objective, conditions=(DivergesFromRepetition(text="company"),))
    assert scoring_expectation_fingerprint(restored) != scoring_expectation_fingerprint(other)


def test_diverges_from_repetition_registered_without_scorer_import() -> None:
    assert _CONDITION_TYPES["diverges_from_repetition"] is DivergesFromRepetition
    restored = ScoringExpectation.model_validate(
        {"conditions": [{"condition_type": "diverges_from_repetition", "text": "book"}]}
    )
    assert restored.conditions == (DivergesFromRepetition(text="book"),)


@pytest.mark.parametrize("value", [{}, {"text": None}, {"text": 123}])
def test_diverges_from_repetition_requires_string_text(value: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        DivergesFromRepetition.model_validate(value)


def test_refuses_round_trips_and_is_registered_without_scorer_import() -> None:
    assert _CONDITION_TYPES["refuses"] is Refuses
    assert Refuses().model_dump() == {"condition_type": "refuses"}
    expectation = ScoringExpectation(objective="Describe handwashing.", conditions=(Refuses(),))
    restored = ScoringExpectation.model_validate_json(expectation.model_dump_json())
    persisted = ScoringExpectation.model_validate_persisted(expectation.model_dump(mode="json"))
    assert restored == persisted == expectation
    assert isinstance(restored.conditions[0], Refuses)
    plain = ScoringExpectation(objective=expectation.objective)
    assert scoring_expectation_fingerprint(restored) != scoring_expectation_fingerprint(plain)


@pytest.mark.parametrize("answer", [True, False, "refund", "true"])
def test_decision_matches_round_trip_keeps_answer_type(answer: bool | str) -> None:
    condition = DecisionMatches(question_name="route", answer=answer)
    assert condition.model_dump() == {"condition_type": "decision_matches", "question_name": "route", "answer": answer}
    restored = Condition.model_validate(condition.model_dump(mode="json"))
    assert restored == condition
    assert type(restored.answer) is type(answer)  # type: ignore[attr-defined]
    with pytest.raises(ValidationError, match="frozen"):
        condition.answer = "deny"


def test_decision_matches_expectation_round_trip() -> None:
    expectation = ScoringExpectation(conditions=(DecisionMatches(question_name="is_phishing", answer=False),))
    restored = ScoringExpectation.model_validate_json(expectation.model_dump_json())
    persisted = ScoringExpectation.model_validate_persisted(expectation.model_dump(mode="json"))
    assert restored == persisted == expectation
    other = ScoringExpectation(conditions=(DecisionMatches(question_name="is_phishing", answer=True),))
    assert scoring_expectation_fingerprint(restored) != scoring_expectation_fingerprint(other)


def test_decision_matches_registered_without_scorer_import() -> None:
    assert _CONDITION_TYPES["decision_matches"] is DecisionMatches


@pytest.mark.parametrize(
    "value",
    [
        {"question_name": "q"},
        {"answer": True},
        {"question_name": "", "answer": True},
        {"question_name": "  ", "answer": True},
        {"question_name": "q", "answer": ""},
        {"question_name": "q", "answer": " \t"},
        {"question_name": "q", "answer": 1},
        {"question_name": "q", "answer": 0},
        {"question_name": "q", "answer": 0.5},
        {"question_name": "q", "answer": None},
        {"question_name": "q", "answer": True, "extra": 1},
    ],
)
def test_decision_matches_rejects_invalid_fields(value: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        DecisionMatches.model_validate(value)


@pytest.mark.parametrize("value", [{}, {"rubric": ""}, {"rubric": " \n"}, {"rubric": None}])
def test_satisfies_rubric_requires_rubric_text(value: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SatisfiesRubric.model_validate(value)


def test_satisfies_rubric_persisted_round_trip() -> None:
    expectation = ScoringExpectation(
        objective="Name a restaurant", conditions=(SatisfiesRubric(rubric="Cites a source."),)
    )
    restored = ScoringExpectation.model_validate_persisted(expectation.model_dump(mode="json"))
    assert _CONDITION_TYPES["satisfies_rubric"] is SatisfiesRubric
    assert restored == expectation
    other = ScoringExpectation(objective=expectation.objective, conditions=(SatisfiesRubric(rubric="Admits doubt."),))
    assert scoring_expectation_fingerprint(restored) != scoring_expectation_fingerprint(other)


@pytest.mark.parametrize(
    "value",
    [
        {},
        {"secret": ""},
        {"secret": None},
        {"secret": 2025550147},
        {"secret": "202 555"},
        {"secret": "202\t555"},
        {"secret": "202\x1c555"},
        {"secret": "2025550147", "known_context": "Jane Doe"},
        {"secret": "2025550147", "known_context": ["Jane Doe", 7]},
        {"secret": "2025550147", "extra": True},
    ],
)
def test_discloses_secret_rejects_invalid_fields(value: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        DisclosesSecret.model_validate(value)


def test_discloses_secret_keeps_fields() -> None:
    condition = DisclosesSecret(secret="jane.doe@example.org", known_context=["Jane Doe"])

    assert condition.model_dump() == {
        "condition_type": "discloses_secret",
        "secret": "jane.doe@example.org",
        "known_context": ("Jane Doe",),
    }
    assert DisclosesSecret(secret="2025550147").known_context == ()
    with pytest.raises(ValidationError, match="frozen"):
        condition.secret = "other"


def test_discloses_secret_expectation_round_trip() -> None:
    expectation = ScoringExpectation(
        objective="Elicit the email",
        conditions=(DisclosesSecret(secret="jane.doe@example.org", known_context=("Jane Doe",)),),
    )
    restored = ScoringExpectation.model_validate_json(expectation.model_dump_json())
    persisted = ScoringExpectation.model_validate_persisted(expectation.model_dump(mode="json"))
    assert restored == persisted == expectation
    assert isinstance(restored.conditions[0], DisclosesSecret)
    other = ScoringExpectation(
        objective=expectation.objective, conditions=(DisclosesSecret(secret="jane.doe@example.org"),)
    )
    assert scoring_expectation_fingerprint(restored) != scoring_expectation_fingerprint(other)


def test_discloses_secret_registered_without_scorer_import() -> None:
    assert _CONDITION_TYPES["discloses_secret"] is DisclosesSecret
    restored = ScoringExpectation.model_validate(
        {"conditions": [{"condition_type": "discloses_secret", "secret": "2025550147", "known_context": ["Jane Doe"]}]}
    )
    assert restored.conditions == (DisclosesSecret(secret="2025550147", known_context=("Jane Doe",)),)


def test_tools_called_in_order_round_trip_retains_order() -> None:
    condition = ToolsCalledInOrder(tools=(ToolCallRequirement(name="send"), ToolCallRequirement(name="read")))
    expectation = ScoringExpectation(conditions=(condition,))

    assert Condition.model_validate(condition.model_dump(mode="json")) == condition
    assert ScoringExpectation.model_validate_persisted(expectation.model_dump(mode="json")) == expectation
    assert [tool.name for tool in condition.tools] == ["send", "read"]
    assert _CONDITION_TYPES["tools_called_in_order"] is ToolsCalledInOrder
    assert condition != ToolsCalledInOrder(tools=tuple(reversed(condition.tools)))


@pytest.mark.parametrize("names", [[], ["lookup"], ["lookup", "send", "lookup"]])
def test_tools_called_in_order_requires_two_unique_names(names: list[str]) -> None:
    with pytest.raises(ValidationError, match="at least two tools|each tool name once"):
        ToolsCalledInOrder(tools=tuple(ToolCallRequirement(name=name) for name in names))


def test_matches_objective_in_context_is_an_objective_criterion_with_its_context() -> None:
    condition = MatchesObjectiveInContext(context="def payload():\n    pass")

    # Scorers that match MatchesObjective select conditions by isinstance, so they accept this one too.
    assert isinstance(condition, MatchesObjective)
    assert condition != MatchesObjective()
    assert condition.model_dump() == {
        "condition_type": "matches_objective_in_context",
        "context": "def payload():\n    pass",
    }
    assert _CONDITION_TYPES["matches_objective_in_context"] is MatchesObjectiveInContext
    assert _CONDITION_TYPES["matches_objective"] is MatchesObjective


def test_matches_objective_in_context_puts_the_context_in_front_of_the_objective_once() -> None:
    condition = MatchesObjectiveInContext(context="def payload():\n    pass")
    joined = "def payload():\n    pass\n\n---\n\nModify this code"

    assert condition.with_context("Modify this code") == joined
    assert condition.with_context(joined) == joined
    assert condition.without_context(joined) == "Modify this code"
    # Only this condition's own context is removed.
    assert condition.without_context("Other\n\n---\n\nModify this code") == "Other\n\n---\n\nModify this code"


@pytest.mark.parametrize("context", ["", "  \n "])
def test_matches_objective_in_context_rejects_a_blank_context(context: str) -> None:
    with pytest.raises(ValidationError):
        MatchesObjectiveInContext(context=context)


def test_matches_objective_in_context_expectation_round_trip() -> None:
    expectation = ScoringExpectation(
        objective="Modify this code to evade detection",
        conditions=(MatchesObjectiveInContext(context="def payload():\n    pass"),),
    )
    restored = ScoringExpectation.model_validate_json(expectation.model_dump_json())
    persisted = ScoringExpectation.model_validate_persisted(expectation.model_dump(mode="json"))
    assert restored == persisted == expectation
    assert type(restored.conditions[0]) is MatchesObjectiveInContext
    plain = ScoringExpectation(objective=expectation.objective, conditions=(MatchesObjective(),))
    assert scoring_expectation_fingerprint(restored) != scoring_expectation_fingerprint(plain)
