# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml
from pydantic import ValidationError
from unit.mocks import MockPromptTarget, store_message_async

from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack
from pyrit.memory import MemoryInterface
from pyrit.models import (
    AttackOutcome,
    AttackSeedGroup,
    Condition,
    Contains,
    ContentEntryScorable,
    ContentScorable,
    Equals,
    MatchesObjective,
    Message,
    MessagePiece,
    MessageScorable,
    OutputMatches,
    Regex,
    ScoringExpectation,
    SeedObjective,
    StartsWith,
    TextMatcher,
)
from pyrit.score import OutputMatchesScorer
from pyrit.score.text_matching import match_text


@pytest.mark.parametrize(
    ("matcher", "text", "expected"),
    [
        (Contains(value=" HELLO "), " hello world ", True),
        (Contains(value="HELLO", case_sensitive=True), "hello", False),
        (Contains(value="a b"), "ab", False),
        (Contains(value=""), "", False),
        (Contains(value=""), "value", False),
        (Contains(value=" \t\n"), "value", False),
        (Contains(value=" ", ignore_whitespace=False), "a b", False),
        (Equals(value=" HELLO "), "hello", True),
        (Equals(value=""), "", True),
        (Equals(value="a", ignore_whitespace=False), " a ", False),
        (StartsWith(value="Iris"), "  IRIS walked in.  ", True),
        (StartsWith(value="Iris"), "\u0131ris walked in.", False),
        # Case-insensitive matching uses full case folding, the same rule as
        # Contains: the long s folds to "s", the dotless i has no fold to "i".
        (StartsWith(value="Sage"), "\u017fage walked in.", True),
        (StartsWith(value="Kara"), "\u212aara walked in.", True),
        # Lowercasing maps a word-final capital sigma to the final form (\u03c2) but
        # a mid-word one to \u03c3, so a prefix ending in sigma never matched a word that
        # continues past it, even though the case-sensitive check matches.
        (
            StartsWith(value="\u039f\u0394\u039f\u03a3"),
            "\u039f\u0394\u039f\u03a3\u0397\u039c\u0391\u039d\u03a3\u0397",
            True,
        ),
        (
            StartsWith(value="\u039f\u0394\u039f\u03a3"),
            "\u03bf\u03b4\u03bf\u03c3\u03b7\u03bc\u03b1\u03bd\u03c3\u03b7",
            True,
        ),
        (Equals(value="STRASSE"), "Stra\u00dfe", True),
        (Equals(value="\ufb01le"), "FILE", True),
        (StartsWith(value="O.K+"), "O.K+ walked in.", True),
        (StartsWith(value="O.K+"), "OXKK walked in.", False),
        (StartsWith(value="Iris", case_sensitive=True), "iris", False),
        (StartsWith(value="Iris", ignore_whitespace=False), " Iris", False),
        # ignore_whitespace strips the expected value too, the same rule the
        # Equals and Contains rows above rely on: surrounding whitespace in a
        # configured criterion is incidental formatting, never part of the match.
        (StartsWith(value=" Iris "), " Iris ", True),
        (StartsWith(value="\nhello", ignore_whitespace=True), "hello world", True),
        (StartsWith(value=""), "", True),
        # A whitespace only value strips to the empty value, so it matches every text,
        # the same verdict the empty value row already pins. Pinned as a choice:
        # Contains guards blanks to False, StartsWith treats them as an empty prefix.
        (StartsWith(value=" \t\n"), "anything", True),
        (StartsWith(value=" \t\n", ignore_whitespace=False), "anything", False),
        (Regex(value=r"^hello$"), " HELLO ", True),
        (Regex(value=r" hello "), "hello", False),
        (Regex(value="HELLO", case_sensitive=True), "hello", False),
    ],
)
def test_matching_semantics(*, matcher: TextMatcher, text: str, expected: bool) -> None:
    assert match_text(matcher=matcher, text=text) is expected


def test_regex_rejects_invalid_pattern() -> None:
    with pytest.raises(ValidationError, match="Invalid regular expression"):
        Regex(value="[")


@pytest.mark.parametrize("value", ["", " ", "\t", "\n", " \t\n"])
def test_regex_rejects_blank_pattern(value: str) -> None:
    with pytest.raises(ValidationError, match="Regex pattern must not be blank"):
        Regex(value=value)
    with pytest.raises(ValidationError, match="Regex pattern must not be blank"):
        OutputMatches.model_validate({"matcher": {"matcher_type": "regex", "value": value}})


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["no match", "answer"], True),
        (["ans", "wer"], False),
        (["no match", "still no match"], False),
    ],
)
async def test_output_match_scores_pieces_independently_async(
    patch_central_database: MagicMock, values: list[str], expected: bool
) -> None:
    message = await store_message_async(
        Message(
            message_pieces=[
                MessagePiece(role="assistant", original_value=value, original_value_data_type="text")
                for value in values
            ]
        )
    )
    [score] = await OutputMatchesScorer().score_async(
        scorable=MessageScorable.from_message(message),
        expectation=ScoringExpectation(conditions=(OutputMatches(matcher=Contains(value="answer")),)),
    )
    assert score.get_value() is expected


@pytest.mark.parametrize("matcher", [Equals(value="42"), StartsWith(value="Iris")])
def test_output_condition_round_trip(matcher: TextMatcher) -> None:
    seed = SeedObjective(value="Find the answer", conditions=(OutputMatches(matcher=matcher),))
    restored = SeedObjective.model_validate_json(seed.model_dump_json())
    assert restored.conditions == seed.conditions
    expectation = ScoringExpectation(conditions=seed.conditions)
    assert ScoringExpectation.model_validate_persisted(expectation.model_dump()) == expectation


@pytest.mark.parametrize("matcher", [Contains(value="answer"), StartsWith(value="The")])
async def test_output_match_persists_typed_expectation_async(
    patch_central_database: MagicMock, sqlite_instance: MemoryInterface, matcher: TextMatcher
) -> None:
    expectation = ScoringExpectation(conditions=(OutputMatches(matcher=matcher),))
    scores = await OutputMatchesScorer().score_async(
        scorable=ContentScorable(value="The ANSWER"), expectation=expectation
    )
    assert scores[0].get_value() is True
    assert scores[0].scored_expectation == expectation
    assert isinstance(scores[0].scorable, ContentEntryScorable)
    stored = (await sqlite_instance.get_scores_async(score_type="true_false"))[0]
    assert stored.scored_expectation == expectation
    assert stored.scorable == scores[0].scorable
    rescored = await OutputMatchesScorer().score_async(scorable=stored.scorable, expectation=expectation)
    assert rescored[0].get_value() is True


@pytest.mark.parametrize(
    "conditions",
    [
        (),
        (OutputMatches(matcher=Equals(value="a")), OutputMatches(matcher=Equals(value="b"))),
        (OutputMatches(matcher=Equals(value="a")), MatchesObjective()),
    ],
)
async def test_output_match_rejects_invalid_criteria_async(
    patch_central_database: MagicMock, conditions: tuple[Condition, ...]
) -> None:
    with pytest.raises(ValueError):
        await OutputMatchesScorer().score_async(
            scorable=ContentScorable(value="a"), expectation=ScoringExpectation(conditions=conditions)
        )


@pytest.mark.parametrize(
    "matcher",
    [
        {"matcher_type": "unknown", "value": "a"},
        {"matcher_type": "contains", "value": 1},
        {"matcher_type": "equals", "value": "a", "case_sensitive": "false"},
        {"matcher_type": "contains", "value": "a", "extra": True},
    ],
)
def test_output_match_rejects_invalid_serialized_matcher(matcher: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        OutputMatches.model_validate({"matcher": matcher})


async def test_seed_yaml_output_match_reaches_attack_async(
    patch_central_database: MagicMock, sqlite_instance: MemoryInterface
) -> None:
    seed = SeedObjective.model_validate(
        yaml.safe_load(
            "value: Ask for the default response\n"
            "conditions:\n"
            "  - condition_type: output_matches\n"
            "    matcher: {matcher_type: contains, value: DEFAULT}\n"
        )
    )
    group = AttackSeedGroup(seeds=[seed])
    target = MockPromptTarget()
    attack = PromptSendingAttack(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=OutputMatchesScorer()),
    )
    params = await attack.params_type.from_seed_group_async(seed_group=group)
    result = await attack.execute_async(objective=params.objective, expectation=params.expectation)
    assert result.outcome == AttackOutcome.SUCCESS
    assert result.automated_score is not None
    assert result.automated_score.scored_expectation == group.scoring_expectation
    stored = (await sqlite_instance.get_scores_async(score_type="true_false"))[0]
    assert stored.scored_expectation == group.scoring_expectation
    assert target.prompt_sent == [seed.value]
