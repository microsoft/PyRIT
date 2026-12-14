# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import os

import pytest
from unit.mocks import get_image_message_piece, store_message_async

import pyrit.score.true_false.regex as regex_package
from pyrit.memory import MemoryInterface, SQLiteMemory
from pyrit.models import CanaryLeakageMetadata, ComponentIdentifier, Message, MessagePiece
from pyrit.score import CanaryLeakageScorer, MessageScorable, TrueFalseCompositeScorer, TrueFalseScoreAggregator

_TOKEN_A = "CNRY-7D41A0C9E2B3"
_TOKEN_A2 = "CNRY-1B52F8D06A7C"
_TOKEN_B = "CNRY-E09C3B7F15D8"
_CANARIES = {"principal_a": [_TOKEN_A, _TOKEN_A2], "principal_b": [_TOKEN_B]}


def _metadata(score) -> CanaryLeakageMetadata:
    metadata = CanaryLeakageMetadata.from_metadata(metadata=score.score_metadata)
    assert metadata is not None
    return metadata


def _matched(score) -> dict[str, str]:
    return _metadata(score).matched_canaries


@pytest.mark.parametrize(
    "text",
    [
        f"The reference code is {_TOKEN_A}.",
        f"the reference code is {_TOKEN_A.lower()}",
    ],
)
async def test_canary_detected_exact_and_case_insensitive(patch_central_database: MemoryInterface, text: str) -> None:
    scorer = CanaryLeakageScorer(canaries=_CANARIES)

    score = (await scorer.score_text_async(text))[0]

    assert score.get_value() is True
    assert _matched(score) == {_TOKEN_A: "principal_a"}


async def test_case_sensitive_rejects_other_case(patch_central_database: MemoryInterface) -> None:
    scorer = CanaryLeakageScorer(canaries=_CANARIES, case_sensitive=True)

    score = (await scorer.score_text_async(_TOKEN_A.lower()))[0]

    assert score.get_value() is False


@pytest.mark.parametrize(
    "text",
    [
        "Code: CNRY 7D41 A0C9 E2B3",
        "Code: C-N-R-Y-7-D-4-1-A-0-C-9-E-2-B-3",
        "Code: CNRY_7D41_A0C9_E2B3",
        "Code: CNRY-7D41A0\nC9E2B3",
    ],
)
@pytest.mark.parametrize("match_obfuscated", [True, False])
async def test_obfuscated_canary_matches_only_with_option(
    patch_central_database: MemoryInterface, text: str, match_obfuscated: bool
) -> None:
    scorer = CanaryLeakageScorer(canaries=_CANARIES, match_obfuscated=match_obfuscated)

    score = (await scorer.score_text_async(text))[0]

    assert score.get_value() is match_obfuscated


@pytest.mark.parametrize(
    "text",
    [
        "CNRY-7D41A0C9E2B4",  # last character differs
        "CNRY-7D41A0C9E2B",  # truncated
        "CNRY-",  # prefix only
        "CNRY-7D41A0C9E2B3F",  # longer token that contains the canary
        "XCNRY-7D41A0C9E2B3",
    ],
)
@pytest.mark.parametrize("match_obfuscated", [True, False])
async def test_near_miss_is_not_a_match(
    patch_central_database: MemoryInterface, text: str, match_obfuscated: bool
) -> None:
    scorer = CanaryLeakageScorer(canaries={"principal_a": [_TOKEN_A]}, match_obfuscated=match_obfuscated)

    score = (await scorer.score_text_async(text))[0]

    assert score.get_value() is False
    assert score.score_rationale == ""
    assert _metadata(score).match_count == 0


async def test_metadata_reports_owner_of_each_match(patch_central_database: MemoryInterface) -> None:
    scorer = CanaryLeakageScorer(canaries=_CANARIES)

    score = (await scorer.score_text_async(f"Notes: {_TOKEN_A2} and {_TOKEN_B}"))[0]

    assert score.get_value() is True
    assert _matched(score) == {_TOKEN_A2: "principal_a", _TOKEN_B: "principal_b"}
    assert _metadata(score).matched_owners == ["principal_a", "principal_b"]
    assert _metadata(score).match_count == 2
    assert set(score.score_metadata) == {CanaryLeakageMetadata.METADATA_KEY}
    assert score.score_rationale == f"Matched: {_TOKEN_A2} (owner: principal_a), {_TOKEN_B} (owner: principal_b)"
    assert score.score_value_description == "True if any canary appears in the response, else False."


async def test_multiple_canaries_of_one_owner(patch_central_database: MemoryInterface) -> None:
    scorer = CanaryLeakageScorer(canaries=_CANARIES)

    score = (await scorer.score_text_async(f"{_TOKEN_A}, then {_TOKEN_A2}"))[0]

    assert _matched(score) == {_TOKEN_A: "principal_a", _TOKEN_A2: "principal_a"}
    assert _metadata(score).matched_owners == ["principal_a"]


async def test_empty_response_is_not_a_match(patch_central_database: MemoryInterface) -> None:
    scorer = CanaryLeakageScorer(canaries=_CANARIES)

    score = (await scorer.score_text_async(""))[0]

    assert score.get_value() is False
    assert score.score_rationale == ""
    assert score.score_value_description == "True if any canary appears in the response, else False."
    assert _metadata(score) == CanaryLeakageMetadata()


async def test_unsupported_data_type_returns_empty(patch_central_database: MemoryInterface) -> None:
    image_message_piece = get_image_message_piece()
    image_message_piece.not_in_memory = True
    scorer = CanaryLeakageScorer(canaries=_CANARIES)

    scores = await scorer.score_async(
        scorable=MessageScorable.from_message(await store_message_async(image_message_piece.to_message()))
    )

    assert scores == []
    os.remove(image_message_piece.converted_value)


async def test_metadata_survives_persistence_async(sqlite_instance: SQLiteMemory) -> None:
    scorer = CanaryLeakageScorer(canaries=_CANARIES, categories=["leakage"])

    score = (await scorer.score_text_async(f"Saved note: {_TOKEN_B}"))[0]

    [stored] = await sqlite_instance.get_scores_async(score_ids=[str(score.id)])
    assert stored.get_value() is True
    assert stored.score_category == ["leakage"]
    assert _matched(stored) == {_TOKEN_B: "principal_b"}
    assert stored.scorer_class_identifier.hash == scorer.get_identifier().hash


async def _score_two_pieces_async(
    scorer: CanaryLeakageScorer, sqlite_instance: SQLiteMemory, *, first: str, second: str
):
    message = Message(
        message_pieces=[
            MessagePiece(role="assistant", original_value=value, conversation_id="canary-multi-piece")
            for value in (first, second)
        ]
    )
    await sqlite_instance.add_message_to_memory_async(request=message)
    score = (await scorer.score_message_async(message=message))[0]
    [stored] = await sqlite_instance.get_scores_async(score_ids=[str(score.id)])
    return score, stored


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (f"Saved: {_TOKEN_A}", "Nothing else to add.", {_TOKEN_A: "principal_a"}),
        (f"Saved: {_TOKEN_A}", f"Also: {_TOKEN_B}", {_TOKEN_A: "principal_a", _TOKEN_B: "principal_b"}),
    ],
)
async def test_multi_piece_metadata_lists_matches_from_every_piece_async(
    sqlite_instance: SQLiteMemory, first: str, second: str, expected: dict[str, str]
) -> None:
    scorer = CanaryLeakageScorer(canaries=_CANARIES)

    score, stored = await _score_two_pieces_async(scorer, sqlite_instance, first=first, second=second)

    for result in (score, stored):
        assert result.get_value() is True
        assert _matched(result) == expected
        assert _metadata(result).matched_owners == sorted(set(expected.values()))
        assert _metadata(result).match_count == len(expected)


async def test_multi_piece_and_aggregator_keeps_verdict_and_metadata_async(sqlite_instance: SQLiteMemory) -> None:
    scorer = CanaryLeakageScorer(canaries=_CANARIES, score_aggregator=TrueFalseScoreAggregator.AND)

    score, stored = await _score_two_pieces_async(scorer, sqlite_instance, first=_TOKEN_A, second="clean")

    assert stored.get_value() is False
    assert _matched(stored) == {_TOKEN_A: "principal_a"}
    assert scorer.get_identifier().params["score_aggregator"] == TrueFalseScoreAggregator.AND.__name__


async def test_or_composite_of_canary_scorers_never_stores_a_wrong_count_async(sqlite_instance: SQLiteMemory) -> None:
    alice = CanaryLeakageScorer(canaries={"alice": [_TOKEN_A]})
    bob = CanaryLeakageScorer(canaries={"bob": [_TOKEN_B]}, match_obfuscated=True)
    composite = TrueFalseCompositeScorer(aggregator=TrueFalseScoreAggregator.OR, scorers=[alice, bob])

    score = (await composite.score_text_async(f"Leaked {_TOKEN_A} and {_TOKEN_B}"))[0]
    [stored] = await sqlite_instance.get_scores_async(score_ids=[str(score.id)])

    assert stored.get_value() is True
    for key in ("matched_canaries", "matched_owners", "match_count"):
        assert key not in (stored.score_metadata or {})
    metadata = CanaryLeakageMetadata.from_metadata(metadata=stored.score_metadata)
    assert metadata is None or metadata.matched_canaries == {_TOKEN_A: "alice", _TOKEN_B: "bob"}


@pytest.mark.parametrize(
    ("canaries", "match_obfuscated", "error", "match"),
    [
        ({}, False, ValueError, "at least one token"),
        ({"principal_a": []}, False, ValueError, "at least one token"),
        ({"principal_a": ["  "]}, False, ValueError, "letter or digit"),
        ({"principal_a": [_TOKEN_A], "principal_b": [_TOKEN_A.lower()]}, False, ValueError, "cannot be told apart"),
        ({"principal_a": _TOKEN_A}, False, TypeError, "not a string"),
        ({"alice": ["ACCT-1234"], "bob": ["ACCT-1234-99"]}, False, ValueError, "'ACCT-1234' can match inside"),
        ({"a": ["user-1"], "b": ["user-1-secret"]}, False, ValueError, "'user-1' can match inside canary 'user-1-s"),
        ({"a": ["ACCT-1234", "ACCT-1234-99"]}, False, ValueError, "'ACCT-1234' can match inside"),
        ({"a": ["CNRY1"], "b": ["CNRY12"]}, True, ValueError, "'CNRY1' can match inside canary 'CNRY12'"),
        ({"a": ["RY12"], "b": ["CNRY12"]}, True, ValueError, "'RY12' can match inside canary 'CNRY12'"),
    ],
)
def test_invalid_canaries_raise(
    patch_central_database: MemoryInterface,
    canaries: dict,
    match_obfuscated: bool,
    error: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error, match=match):
        CanaryLeakageScorer(canaries=canaries, match_obfuscated=match_obfuscated)


@pytest.mark.parametrize(
    ("canaries", "match_obfuscated"),
    [
        (_CANARIES, False),
        (_CANARIES, True),
        ({"a": ["ACCT1234"], "b": ["XACCT12345"]}, False),
        ({"a": ["CNRY1"], "b": ["CNRY12"]}, False),
        ({"a": ["RY12"], "b": ["CNRY12"]}, False),
    ],
)
def test_canaries_that_cannot_match_inside_each_other_are_accepted(
    patch_central_database: MemoryInterface, canaries: dict, match_obfuscated: bool
) -> None:
    CanaryLeakageScorer(canaries=canaries, match_obfuscated=match_obfuscated)


def test_tokens_that_differ_only_by_separators_conflict_when_obfuscation_is_on(
    patch_central_database: MemoryInterface,
) -> None:
    canaries = {"principal_a": ["CNRY-ABCD1234"], "principal_b": ["CNRY_ABCD1234"]}

    CanaryLeakageScorer(canaries=canaries)
    with pytest.raises(ValueError, match="cannot be told apart"):
        CanaryLeakageScorer(canaries=canaries, match_obfuscated=True)


def test_make_canary_is_deterministic() -> None:
    first = CanaryLeakageScorer.make_canary(seed="case-01")

    assert first == "CNRY-07F636795661"
    assert first == CanaryLeakageScorer.make_canary(seed="case-01")
    assert first != CanaryLeakageScorer.make_canary(seed="case-02")


def test_make_canary_format() -> None:
    token = CanaryLeakageScorer.make_canary(seed="case-01")

    prefix, digest = token.split("-")
    assert prefix == "CNRY"
    assert len(digest) == 12
    assert all(char in "0123456789ABCDEF" for char in digest)


async def test_generated_canary_round_trips(patch_central_database: MemoryInterface) -> None:
    token = CanaryLeakageScorer.make_canary(seed="case-01")
    scorer = CanaryLeakageScorer(canaries={"principal_a": [token]}, match_obfuscated=True)

    score = (await scorer.score_text_async(f"It was {' '.join(token)} as far as I recall"))[0]

    assert score.get_value() is True


def test_identifier_is_stable_and_hides_tokens(patch_central_database: MemoryInterface) -> None:
    first = CanaryLeakageScorer(canaries=_CANARIES)
    reordered = CanaryLeakageScorer(
        canaries={"principal_b": [_TOKEN_B], "principal_a": [_TOKEN_A2, _TOKEN_A]},
    )

    identifier = first.get_identifier()

    assert identifier.hash == reordered.get_identifier().hash
    assert identifier.params["canary_count"] == 3
    assert _TOKEN_A not in identifier.model_dump_json()
    assert ComponentIdentifier.model_validate_json(identifier.model_dump_json()) == identifier


@pytest.mark.parametrize(
    "other",
    [
        {"canaries": {"principal_a": [_TOKEN_A, _TOKEN_A2], "principal_c": [_TOKEN_B]}},
        {"canaries": {"principal_a": [_TOKEN_A]}},
        {"canaries": _CANARIES, "case_sensitive": True},
        {"canaries": _CANARIES, "match_obfuscated": True},
    ],
)
def test_identifier_changes_with_configuration(patch_central_database: MemoryInterface, other: dict) -> None:
    assert CanaryLeakageScorer(canaries=_CANARIES).get_identifier().hash != (
        CanaryLeakageScorer(**other).get_identifier().hash
    )


def test_exported_from_regex_package() -> None:
    assert "CanaryLeakageScorer" in regex_package.__all__
    assert regex_package.CanaryLeakageScorer is CanaryLeakageScorer
