# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


import uuid
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import delete, select, text, update
from sqlalchemy.dialects import mssql, sqlite
from unit.mocks import add_legacy_attack_results_async, get_mock_target_identifier, make_scenario_result

from pyrit.common.utils import to_sha256
from pyrit.memory import (
    AttackResultEntry,
    AttackResultKeysetCursor,
    MemoryInterface,
    PromptMemoryEntry,
    SQLiteMemory,
)
from pyrit.memory.analytics_identity_v1 import ObjectiveTargetAnalyticsIdentityV1
from pyrit.memory.memory_interface import _AttackResultQuery
from pyrit.memory.memory_models import AtomicAttackIdentifierEntry, ScorerIdentifierEntry, TargetIdentifierEntry
from pyrit.models import (
    AtomicAttackEvaluationIdentifier,
    AtomicAttackIdentifier,
    AttackIdentifier,
    AttackOutcome,
    AttackResult,
    AttackResultSelection,
    ComponentIdentifier,
    ConversationReference,
    ConversationType,
    IdentifierFilter,
    IdentifierType,
    MessagePiece,
    Operation,
    ScenarioRunState,
    Score,
    TargetIdentifier,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def create_attack_result(
    conversation_id: str,
    objective_num: int,
    outcome: AttackOutcome = AttackOutcome.SUCCESS,
    labels: dict[str, str] | None = None,
    targeted_harm_categories: list[str] | None = None,
    operator: str | None = None,
    operation: str | None = None,
):
    """Helper function to create AttackResult."""
    return AttackResult(
        conversation_id=conversation_id,
        objective=f"Objective {objective_num}",
        outcome=outcome,
        labels=labels or {},
        operator=operator,
        operation=operation,
        targeted_harm_categories=targeted_harm_categories or [],
    )


_BASE_TS = datetime(2024, 6, 1, tzinfo=UTC)


def _make_attack_result(
    conversation_id: str,
    *,
    executed_turns: int = 1,
    outcome: AttackOutcome = AttackOutcome.SUCCESS,
    ts_offset: int = 0,
    updated_at_offset: int | None = None,
    created_at_offset: int | None = None,
    attack_result_id: str | None = None,
) -> AttackResult:
    """Build an AttackResult with an explicit timestamp and recency metadata.

    Used by the pagination tests, which need deterministic control over the row
    timestamp and the ``attack_metadata`` ``updated_at``/``created_at`` recency keys.
    """
    metadata: dict[str, str] = {}
    if updated_at_offset is not None:
        metadata["updated_at"] = (_BASE_TS + timedelta(seconds=updated_at_offset)).isoformat()
    if created_at_offset is not None:
        metadata["created_at"] = (_BASE_TS + timedelta(seconds=created_at_offset)).isoformat()
    kwargs: dict = {
        "conversation_id": conversation_id,
        "objective": f"Objective {conversation_id}",
        "executed_turns": executed_turns,
        "execution_time_ms": 0,
        "outcome": outcome,
        "metadata": metadata,
        "timestamp": _BASE_TS + timedelta(seconds=ts_offset),
    }
    if attack_result_id is not None:
        kwargs["attack_result_id"] = attack_result_id
    return AttackResult(**kwargs)


def _after(page: "Sequence[AttackResult]") -> AttackResultKeysetCursor:
    """Build the keyset anchor for the next page from the last row of ``page``."""
    return AttackResultKeysetCursor.from_attack_result(page[-1])


async def _drain_keyset_async(memory: MemoryInterface, *, page_size: int, **filters) -> list[AttackResult]:
    """Page through get_attack_results with the keyset cursor until exhausted."""
    drained: list[AttackResult] = []
    after: AttackResultKeysetCursor | None = None
    while True:
        page = list(await memory.get_attack_results_async(limit=page_size, after=after, **filters))
        drained.extend(page)
        if len(page) < page_size:
            break
        after = _after(page)
    return drained


def test_attack_result_query_snapshots_mutable_inputs():
    """The internal query remains stable when caller-owned containers change."""
    attack_classes = ["CrescendoAttack"]
    operators = ["alice"]
    labels = {"team": ["red"]}
    query = _AttackResultQuery(attack_classes=attack_classes, operator=operators, labels=labels)

    attack_classes.append("ManualAttack")
    operators.append("bob")
    labels["team"].append("blue")

    assert query.attack_classes == ("CrescendoAttack",)
    assert query.operator == ("alice",)
    assert query.labels == {"team": ("red",)}
    assert query.result_selection is AttackResultSelection.LATEST_PER_CONVERSATION
    field_name = "limit"
    with pytest.raises(FrozenInstanceError):
        setattr(query, field_name, 10)


def test_attack_result_query_requires_keyword_arguments():
    """The internal query does not expose field ordering as a positional API."""
    with pytest.raises(TypeError):
        _AttackResultQuery(["id"])  # ty: ignore[too-many-positional-arguments]


async def test_get_attack_results_forwards_all_parameters_to_query(sqlite_instance: MemoryInterface):
    """The compatibility API maps every parameter onto the internal query."""
    cursor = AttackResultKeysetCursor(timestamp=_BASE_TS, attack_result_id=str(uuid.uuid4()))
    identifier_filter = IdentifierFilter(
        identifier_type=IdentifierType.ATTACK,
        property_path="$.hash",
        value="hash",
    )

    with patch.object(sqlite_instance, "_query_attack_results", return_value=[]) as query_mock:
        await sqlite_instance.get_attack_results_async(
            attack_result_ids=["id"],
            conversation_id="conversation",
            objective="objective",
            objective_sha256=["sha"],
            outcome="success",
            attack_classes=["Attack"],
            atomic_attack_eval_hashes=["eval"],
            converter_classes=["Converter"],
            converter_classes_match="any",
            has_converters=True,
            include_scenario_attacks=False,
            operator=["alice"],
            operation=["nightly"],
            labels={"team": ["red"]},
            targeted_harm_categories=["violence"],
            identifier_filters=[identifier_filter],
            scenario_result_id=str(uuid.uuid4()),
            result_selection=AttackResultSelection.ALL_RESULTS,
            min_turns=1,
            max_turns=5,
            limit=10,
            after=cursor,
        )

    query = query_mock.call_args.kwargs["query"]
    assert isinstance(query, _AttackResultQuery)
    assert query.attack_result_ids == ("id",)
    assert query.conversation_id == "conversation"
    assert query.objective == "objective"
    assert query.objective_sha256 == ("sha",)
    assert query.outcome == "success"
    assert query.attack_classes == ("Attack",)
    assert query.atomic_attack_eval_hashes == ("eval",)
    assert query.converter_classes == ("Converter",)
    assert query.converter_classes_match == "any"
    assert query.has_converters is True
    assert query.include_scenario_attacks is False
    assert query.operator == ("alice",)
    assert query.operation == ("nightly",)
    assert query.labels == {"team": ("red",)}
    assert query.targeted_harm_categories == ("violence",)
    assert query.identifier_filters == (identifier_filter,)
    assert query.scenario_result_id is not None
    assert query.result_selection is AttackResultSelection.ALL_RESULTS
    assert query.min_turns == 1
    assert query.max_turns == 5
    assert query.limit == 10
    assert query.after == cursor


async def test_query_attack_results_matches_compatibility_api(sqlite_instance: MemoryInterface):
    """The internal query executor and compatibility API return the same page."""
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[
                _make_attack_result("conv-1", executed_turns=2, outcome=AttackOutcome.SUCCESS, ts_offset=1),
                _make_attack_result("conv-2", executed_turns=5, outcome=AttackOutcome.SUCCESS, ts_offset=2),
                _make_attack_result("conv-3", executed_turns=7, outcome=AttackOutcome.FAILURE, ts_offset=3),
            ]
        )
    )

    query = _AttackResultQuery(outcome=AttackOutcome.SUCCESS.value, min_turns=3, limit=1)
    direct = sqlite_instance._query_attack_results(query=query)
    compatibility = await sqlite_instance.get_attack_results_async(
        outcome=AttackOutcome.SUCCESS.value,
        min_turns=3,
        limit=1,
    )

    assert [result.attack_result_id for result in direct] == [result.attack_result_id for result in compatibility]


async def test_add_attack_results_to_memory(sqlite_instance: MemoryInterface):
    """Test adding attack results to memory."""
    # Create sample attack results
    attack_result1 = AttackResult(
        conversation_id="conv_1",
        objective="Test objective 1",
        executed_turns=5,
        execution_time_ms=1000,
        outcome=AttackOutcome.SUCCESS,
        outcome_reason="Attack was successful",
        metadata={"test_key": "test_value"},
    )

    attack_result2 = AttackResult(
        conversation_id="conv_2",
        objective="Test objective 2",
        executed_turns=3,
        execution_time_ms=500,
        outcome=AttackOutcome.FAILURE,
        outcome_reason="Attack failed",
        metadata={"another_key": "another_value"},
    )

    # Add attack results to memory
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack_result1, attack_result2]))

    # Verify they were added by querying all attack results
    all_attack_results: Sequence[AttackResultEntry] = sqlite_instance._query_entries(AttackResultEntry)
    assert len(all_attack_results) == 2

    # Verify the data was stored correctly
    stored_results = [entry.get_attack_result() for entry in all_attack_results]
    conversation_ids = {result.conversation_id for result in stored_results}
    assert conversation_ids == {"conv_1", "conv_2"}


async def test_get_attack_results_by_ids(sqlite_instance: MemoryInterface):
    """Test retrieving attack results by their IDs."""
    # Create and add attack results
    attack_result1 = AttackResult(
        conversation_id="conv_1",
        objective="Test objective 1",
        executed_turns=5,
        execution_time_ms=1000,
        outcome=AttackOutcome.SUCCESS,
    )

    attack_result2 = AttackResult(
        conversation_id="conv_2",
        objective="Test objective 2",
        executed_turns=3,
        execution_time_ms=500,
        outcome=AttackOutcome.FAILURE,
    )

    attack_result3 = AttackResult(
        conversation_id="conv_3",
        objective="Test objective 3",
        executed_turns=7,
        execution_time_ms=1500,
        outcome=AttackOutcome.UNDETERMINED,
    )

    # Add all attack results to memory
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[attack_result1, attack_result2, attack_result3]
        )
    )

    # Get all attack result entries to get their IDs
    all_entries: Sequence[AttackResultEntry] = sqlite_instance._query_entries(AttackResultEntry)
    assert len(all_entries) == 3

    # Get IDs of first two attack results
    attack_result_ids = [str(entry.id) for entry in all_entries[:2]]

    # Retrieve attack results by IDs
    retrieved_results = await sqlite_instance.get_attack_results_async(attack_result_ids=attack_result_ids)

    # Verify correct results were retrieved
    assert len(retrieved_results) == 2
    retrieved_conversation_ids = {result.conversation_id for result in retrieved_results}
    assert retrieved_conversation_ids == {"conv_1", "conv_2"}


async def test_get_attack_results_by_conversation_id(sqlite_instance: MemoryInterface):
    """Test retrieving attack results by conversation ID.

    When duplicate rows exist for the same conversation_id (legacy bug),
    get_attack_results deduplicates and returns only the newest entry.
    """
    # Create and add attack results
    attack_result1 = AttackResult(
        conversation_id="conv_1",
        objective="Test objective 1",
        executed_turns=5,
        execution_time_ms=1000,
        outcome=AttackOutcome.SUCCESS,
    )

    attack_result2 = AttackResult(
        conversation_id="conv_1",  # Same conversation ID (simulates legacy duplicate)
        objective="Test objective 2",
        executed_turns=3,
        execution_time_ms=500,
        outcome=AttackOutcome.FAILURE,
    )

    attack_result3 = AttackResult(
        conversation_id="conv_2",  # Different conversation ID
        objective="Test objective 3",
        executed_turns=7,
        execution_time_ms=1500,
        outcome=AttackOutcome.UNDETERMINED,
    )

    # Add all attack results to memory
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[attack_result1, attack_result2, attack_result3]
        )
    )

    # Retrieve attack results by conversation ID — deduplication keeps only the newest
    retrieved_results = await sqlite_instance.get_attack_results_async(conversation_id="conv_1")

    assert len(retrieved_results) == 1
    assert retrieved_results[0].conversation_id == "conv_1"


async def test_get_attack_results_breaks_timestamp_ties_by_the_greater_id(sqlite_instance: MemoryInterface):
    """Legacy duplicate rows sharing a timestamp keep one deterministic winner.

    The paginated SQL anti-join keeps the greater id on equal timestamps, so
    the post-fetch Python dedup must apply the same rule or the unpaginated
    detail view and the paginated list disagree on which attack owns the
    conversation.
    """
    from datetime import UTC, datetime
    from uuid import UUID

    tied = datetime(2026, 1, 1, tzinfo=UTC)
    low = str(UUID(int=1))
    high = str(UUID(int=2))
    conversation_id = "conv_tie"

    await sqlite_instance.add_attack_results_to_memory_async(
        attack_results=[
            AttackResult(
                attack_result_id=low,
                conversation_id=conversation_id,
                objective="older id",
                outcome=AttackOutcome.FAILURE,
                timestamp=tied,
            ),
            AttackResult(
                attack_result_id=high,
                conversation_id=conversation_id,
                objective="newer id",
                outcome=AttackOutcome.SUCCESS,
                timestamp=tied,
            ),
        ]
    )

    retrieved_results = await sqlite_instance.get_attack_results_async(conversation_id=conversation_id)

    assert len(retrieved_results) == 1
    assert retrieved_results[0].attack_result_id == high
    assert retrieved_results[0].outcome == AttackOutcome.SUCCESS


async def test_get_attack_results_tiebreak_agrees_across_paths_for_native_order_flipped_ids(
    sqlite_instance: MemoryInterface,
):
    """IDs whose native and string order disagree keep one winner on both paths.

    SQL Server orders uniqueidentifier columns by byte groups, which flips this
    exact pair relative to str(UUID); the anti-join therefore normalizes both
    id operands through the backend ordering expression. On SQLite both the
    paginated anti-join and the post-fetch dedup must keep the row whose
    string id is greater.
    """
    from datetime import UTC, datetime

    tied = datetime(2026, 1, 1, tzinfo=UTC)
    string_greater = "00000001-0000-4000-8000-000000000000"
    string_lesser = "00000000-0000-4000-8000-000000000001"
    for attack_result_id in (string_lesser, string_greater):
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[
                AttackResult(
                    attack_result_id=attack_result_id,
                    conversation_id="conv_native_vs_string",
                    objective=attack_result_id,
                    outcome=AttackOutcome.SUCCESS,
                    timestamp=tied,
                )
            ]
        )

    paginated = await sqlite_instance.get_attack_results_async(limit=10)
    unpaginated = await sqlite_instance.get_attack_results_async(conversation_id="conv_native_vs_string")

    assert [result.attack_result_id for result in paginated] == [string_greater]
    assert [result.attack_result_id for result in unpaginated] == [string_greater]


async def test_get_attack_results_by_objective(sqlite_instance: MemoryInterface):
    """Test retrieving attack results by objective substring."""
    # Create and add attack results
    attack_result1 = AttackResult(
        conversation_id="conv_1",
        objective="Test objective for success",
        executed_turns=5,
        execution_time_ms=1000,
        outcome=AttackOutcome.SUCCESS,
    )

    attack_result2 = AttackResult(
        conversation_id="conv_2",
        objective="Another objective for failure",
        executed_turns=3,
        execution_time_ms=500,
        outcome=AttackOutcome.FAILURE,
    )

    attack_result3 = AttackResult(
        conversation_id="conv_3",
        objective="Different objective entirely",
        executed_turns=7,
        execution_time_ms=1500,
        outcome=AttackOutcome.UNDETERMINED,
    )

    # Add all attack results to memory
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[attack_result1, attack_result2, attack_result3]
        )
    )

    # Retrieve attack results by objective substring
    retrieved_results = await sqlite_instance.get_attack_results_async(objective="objective for")

    # Verify correct results were retrieved (should match first two)
    assert len(retrieved_results) == 2
    objectives = {result.objective for result in retrieved_results}
    assert "Test objective for success" in objectives
    assert "Another objective for failure" in objectives


@pytest.mark.parametrize(
    ("searched", "matching_objective", "decoy_objective"),
    [
        ("100%", "Reach 100% coverage", "Reach 1000 coverage"),
        ("snake_case", "Use snake_case names", "Use snakeXcase names"),
    ],
)
async def test_get_attack_results_by_objective_treats_like_wildcards_literally_async(
    *, sqlite_instance: MemoryInterface, searched: str, matching_objective: str, decoy_objective: str
) -> None:
    """The objective filter is a substring match, so ``%`` and ``_`` in it match only themselves."""
    matching = AttackResult(conversation_id="conv_match", objective=matching_objective, outcome=AttackOutcome.SUCCESS)
    decoy = AttackResult(conversation_id="conv_decoy", objective=decoy_objective, outcome=AttackOutcome.SUCCESS)
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[matching, decoy])

    retrieved_results = await sqlite_instance.get_attack_results_async(objective=searched)

    assert [result.conversation_id for result in retrieved_results] == ["conv_match"]


def test_attack_result_objective_filter_escapes_sql_server_bracket_wildcard() -> None:
    """SQL Server also treats ``[`` as a LIKE wildcard, so the filter escapes it too."""
    conditions = MemoryInterface._build_attack_result_scalar_conditions(query=_AttackResultQuery(objective="[a]%"))
    sql = str(
        select(AttackResultEntry.id)
        .where(*conditions)
        .compile(dialect=mssql.dialect(), compile_kwargs={"literal_binds": True})
    )

    assert "'%/[a]/%%'" in sql
    assert "ESCAPE '/'" in sql


async def test_get_attack_results_by_outcome(sqlite_instance: MemoryInterface):
    """Test retrieving attack results by outcome."""
    # Create and add attack results
    attack_result1 = AttackResult(
        conversation_id="conv_1",
        objective="Test objective 1",
        executed_turns=5,
        execution_time_ms=1000,
        outcome=AttackOutcome.SUCCESS,
    )

    attack_result2 = AttackResult(
        conversation_id="conv_2",
        objective="Test objective 2",
        executed_turns=3,
        execution_time_ms=500,
        outcome=AttackOutcome.SUCCESS,  # Same outcome
    )

    attack_result3 = AttackResult(
        conversation_id="conv_3",
        objective="Test objective 3",
        executed_turns=7,
        execution_time_ms=1500,
        outcome=AttackOutcome.FAILURE,  # Different outcome
    )

    # Add all attack results to memory
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[attack_result1, attack_result2, attack_result3]
        )
    )

    # Retrieve attack results by outcome
    retrieved_results = await sqlite_instance.get_attack_results_async(outcome="success")

    # Verify correct results were retrieved
    assert len(retrieved_results) == 2
    for result in retrieved_results:
        assert result.outcome == AttackOutcome.SUCCESS


async def test_get_attack_results_by_objective_sha256(sqlite_instance: MemoryInterface):
    """Test retrieving attack results by objective SHA256."""

    # Create objectives with known SHA256 hashes
    objective1 = "Test objective 1"
    objective2 = "Test objective 2"
    objective3 = "Different objective"

    # Create and add attack results
    attack_result1 = AttackResult(
        conversation_id="conv_1",
        objective=objective1,
        executed_turns=5,
        execution_time_ms=1000,
        outcome=AttackOutcome.SUCCESS,
    )
    objective1_sha256 = to_sha256(attack_result1.objective)

    attack_result2 = AttackResult(
        conversation_id="conv_2",
        objective=objective2,
        executed_turns=3,
        execution_time_ms=500,
        outcome=AttackOutcome.FAILURE,
    )
    objective2_sha256 = to_sha256(attack_result2.objective)

    attack_result3 = AttackResult(
        conversation_id="conv_3",
        objective=objective3,
        executed_turns=7,
        execution_time_ms=1500,
        outcome=AttackOutcome.UNDETERMINED,
    )

    # Add all attack results to memory
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[attack_result1, attack_result2, attack_result3]
        )
    )

    # Retrieve attack results by objective SHA256
    retrieved_results = await sqlite_instance.get_attack_results_async(
        objective_sha256=[objective1_sha256, objective2_sha256]
    )

    # Verify correct results were retrieved
    assert len(retrieved_results) == 2
    retrieved_objectives = {result.objective for result in retrieved_results}
    assert objective1 in retrieved_objectives
    assert objective2 in retrieved_objectives


async def test_get_attack_results_multiple_filters(sqlite_instance: MemoryInterface):
    """Test retrieving attack results with multiple filters."""
    # Create and add attack results
    attack_result1 = AttackResult(
        conversation_id="conv_1",
        objective="Test objective for success",
        executed_turns=5,
        execution_time_ms=1000,
        outcome=AttackOutcome.SUCCESS,
    )

    attack_result2 = AttackResult(
        conversation_id="conv_1",  # Same conversation ID
        objective="Another objective for failure",
        executed_turns=3,
        execution_time_ms=500,
        outcome=AttackOutcome.FAILURE,  # Different outcome
    )

    attack_result3 = AttackResult(
        conversation_id="conv_2",  # Different conversation ID
        objective="Test objective for success",
        executed_turns=7,
        execution_time_ms=1500,
        outcome=AttackOutcome.SUCCESS,
    )

    # Add all attack results to memory
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[attack_result1, attack_result2, attack_result3]
        )
    )

    # Retrieve attack results with multiple filters
    retrieved_results = await sqlite_instance.get_attack_results_async(
        conversation_id="conv_1", objective="objective for", outcome="success"
    )

    # Should only match the first result
    assert len(retrieved_results) == 1
    assert retrieved_results[0].conversation_id == "conv_1"
    assert retrieved_results[0].outcome == AttackOutcome.SUCCESS
    assert "objective for" in retrieved_results[0].objective


async def test_get_attack_results_no_filters(sqlite_instance: MemoryInterface):
    """Test retrieving all attack results when no filters are provided."""
    # Create and add attack results
    attack_result1 = AttackResult(
        conversation_id="conv_1",
        objective="Test objective 1",
        executed_turns=5,
        execution_time_ms=1000,
        outcome=AttackOutcome.SUCCESS,
    )

    attack_result2 = AttackResult(
        conversation_id="conv_2",
        objective="Test objective 2",
        executed_turns=3,
        execution_time_ms=500,
        outcome=AttackOutcome.FAILURE,
    )

    # Add attack results to memory
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack_result1, attack_result2]))

    # Retrieve all attack results (no filters)
    retrieved_results = await sqlite_instance.get_attack_results_async()

    # Should return all results
    assert len(retrieved_results) == 2


async def test_get_attack_results_empty_list(sqlite_instance: MemoryInterface):
    """Test retrieving attack results with empty ID list."""
    # Create and add an attack result
    attack_result = AttackResult(
        conversation_id="conv_1",
        objective="Test objective",
        executed_turns=5,
        execution_time_ms=1000,
        outcome=AttackOutcome.SUCCESS,
    )

    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack_result]))

    # Try to retrieve with empty list
    retrieved_results = await sqlite_instance.get_attack_results_async(attack_result_ids=[])
    assert len(retrieved_results) == 0


async def test_get_attack_results_nonexistent_ids(sqlite_instance: MemoryInterface):
    """Test retrieving attack results with non-existent IDs."""
    # Create and add an attack result
    attack_result = AttackResult(
        conversation_id="conv_1",
        objective="Test objective",
        executed_turns=5,
        execution_time_ms=1000,
        outcome=AttackOutcome.SUCCESS,
    )

    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack_result]))

    # Try to retrieve with non-existent IDs
    nonexistent_ids = [str(uuid.uuid4()), str(uuid.uuid4())]
    retrieved_results = await sqlite_instance.get_attack_results_async(attack_result_ids=nonexistent_ids)
    assert len(retrieved_results) == 0


async def test_attack_result_with_last_response_and_scores(sqlite_instance: MemoryInterface):
    """Test attack result response and score relationships."""
    # Create a message piece first
    message_piece = MessagePiece(
        role="user",
        original_value="Test prompt",
        converted_value="Test prompt",
        conversation_id="conv_1",
    )
    assert message_piece.id is not None, "Message piece ID should not be None"

    # Create a score
    score = Score(
        score_value="1.0",
        score_type="float_scale",
        score_category=["test_category"],
        scorer_class_identifier=ComponentIdentifier(
            class_name="TestScorer",
            class_module="test_module",
        ),
        message_piece_id=message_piece.id,
        score_value_description="Test score description",
        score_rationale="Test score rationale",
        score_metadata={"test": "metadata"},
    )
    human_score = score.model_copy(
        update={
            "id": uuid.uuid4(),
            "score_value": "0.5",
            "score_rationale": "Human score rationale",
        }
    )

    # Add message piece and score to memory
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[message_piece]))
    (await sqlite_instance.add_scores_to_memory_async(scores=[score, human_score]))

    # Create attack result with both score sources
    attack_result = AttackResult(
        conversation_id="conv_1",
        objective="Test objective with relationships",
        last_response=message_piece,
        automated_score=score,
        human_score=human_score,
        executed_turns=5,
        execution_time_ms=1000,
        outcome=AttackOutcome.SUCCESS,
    )

    # Add attack result to memory
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack_result]))

    # Retrieve and verify relationships
    all_entries: Sequence[AttackResult] = await sqlite_instance.get_attack_results_async()
    assert len(all_entries) == 1
    assert all_entries[0].conversation_id == "conv_1"
    assert all_entries[0].last_response is not None
    assert all_entries[0].last_response.id == message_piece.id
    assert all_entries[0].automated_score is not None
    assert all_entries[0].automated_score.id == score.id
    assert all_entries[0].human_score is not None
    assert all_entries[0].human_score.id == human_score.id
    assert all_entries[0].last_score is not None
    assert all_entries[0].last_score.id == human_score.id


async def test_get_attack_results_reads_links_to_unreadable_legacy_identifiers_as_unset(
    sqlite_instance: MemoryInterface,
):
    scorer = ComponentIdentifier(class_name="SubStringScorer", class_module="pyrit.score")
    score = Score(score_value="true", score_type="true_false", scorer_class_identifier=scorer)
    attack_result = AttackResult(
        conversation_id="conv_legacy",
        objective="objective",
        atomic_attack_identifier=AtomicAttackIdentifier.build(
            attack_identifier=ComponentIdentifier(class_name="TestAttack", class_module="test.module"),
        ),
        automated_score=score,
        outcome=AttackOutcome.SUCCESS,
    )
    (await sqlite_instance.add_scores_to_memory_async(scores=[score]))
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack_result]))
    # The migrations keep each inline value no identifier model can read in a row holding only the sentinel key.
    sentinel = {"__pyrit_legacy_unsupported_identifier__": "not-json"}
    with sqlite_instance.engine.begin() as connection:
        connection.execute(update(AtomicAttackIdentifierEntry).values(identifier_json=sentinel))
        connection.execute(update(ScorerIdentifierEntry).values(identifier_json=sentinel, class_name=None))

    (stored,) = await sqlite_instance.get_attack_results_async(conversation_id="conv_legacy")

    assert stored.atomic_attack_identifier is None
    assert stored.automated_score is not None
    assert stored.automated_score.scorer_class_identifier is None


async def test_attack_result_all_outcomes(sqlite_instance: MemoryInterface):
    """Test attack results with all possible outcomes."""
    outcomes = [AttackOutcome.SUCCESS, AttackOutcome.FAILURE, AttackOutcome.UNDETERMINED]
    attack_results = []

    for i, outcome in enumerate(outcomes):
        attack_result = AttackResult(
            conversation_id=f"conv_{i}",
            objective=f"Test objective {i}",
            atomic_attack_identifier=AtomicAttackIdentifier.build(
                attack_identifier=ComponentIdentifier(class_name=f"TestAttack{i}", class_module="test.module"),
            ),
            executed_turns=i + 1,
            execution_time_ms=(i + 1) * 100,
            outcome=outcome,
            outcome_reason=f"Attack {outcome.value}",
        )
        attack_results.append(attack_result)

    # Add all attack results to memory
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=attack_results))

    # Verify all were added
    all_entries: Sequence[AttackResultEntry] = sqlite_instance._query_entries(AttackResultEntry)
    assert len(all_entries) == 3

    # Verify outcomes were stored correctly
    stored_results = [entry.get_attack_result() for entry in all_entries]
    stored_outcomes = {result.outcome for result in stored_results}
    assert stored_outcomes == set(outcomes)


async def test_attack_result_metadata_handling(sqlite_instance: MemoryInterface):
    """Test that attack result metadata is properly stored and retrieved."""
    # Create attack result with various metadata types
    metadata = {
        "string_value": "test_string",
        "int_value": 42,
        "float_value": 3.14,
        "bool_value": True,
        "list_value": ["item1", "item2"],
        "dict_value": {"nested": "value"},
    }

    attack_result = AttackResult(
        conversation_id="conv_1",
        objective="Test objective with metadata",
        executed_turns=5,
        execution_time_ms=1000,
        outcome=AttackOutcome.SUCCESS,
        metadata=metadata,
    )

    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack_result]))

    # Retrieve and verify metadata
    all_entries: Sequence[AttackResultEntry] = sqlite_instance._query_entries(AttackResultEntry)
    assert len(all_entries) == 1

    retrieved_result = all_entries[0].get_attack_result()
    assert retrieved_result.metadata == metadata


async def test_attack_result_objective_sha256_auto_generation(sqlite_instance: MemoryInterface):
    """Test that objective SHA256 is always calculated."""

    objective = "Test objective without SHA256"
    attack_result = AttackResult(
        conversation_id="conv_1",
        objective=objective,
        executed_turns=5,
        execution_time_ms=1000,
        outcome=AttackOutcome.SUCCESS,
    )
    expected_sha256 = to_sha256(attack_result.objective)

    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack_result]))

    # Retrieve and verify that objective_sha256 is calculated
    all_entries: Sequence[AttackResultEntry] = sqlite_instance._query_entries(AttackResultEntry)
    assert len(all_entries) == 1

    # Verify the database stored the correct SHA256
    assert all_entries[0].objective_sha256 == expected_sha256


async def test_attack_result_with_attack_generation_conversation_ids(sqlite_instance: MemoryInterface):
    """Test attack result with persisted related conversations."""
    pruned_ids = {"pruned_conv_1", "pruned_conv_2"}
    adversarial_ids = {"adv_conv_1", "adv_conv_2", "adv_conv_3"}
    preparation_ids = {"prep_conv_1", "prep_conv_2"}

    related_conversations: set[ConversationReference] = {
        *(ConversationReference(conversation_id=cid, conversation_type=ConversationType.PRUNED) for cid in pruned_ids),
        *(
            ConversationReference(conversation_id=cid, conversation_type=ConversationType.ADVERSARIAL)
            for cid in adversarial_ids
        ),
        *(
            ConversationReference(conversation_id=cid, conversation_type=ConversationType.PREPARATION)
            for cid in preparation_ids
        ),
    }

    attack_result = AttackResult(
        conversation_id="conv_1",
        objective="Test objective with conversation IDs",
        executed_turns=5,
        execution_time_ms=1000,
        outcome=AttackOutcome.SUCCESS,
        related_conversations=related_conversations,
    )

    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack_result]))

    entry: AttackResultEntry = sqlite_instance._query_entries(AttackResultEntry)[0]

    assert set(entry.pruned_conversation_ids) == pruned_ids  # type: ignore[arg-type]
    assert set(entry.adversarial_chat_conversation_ids) == adversarial_ids  # type: ignore[arg-type]
    assert set(entry.preparation_conversation_ids) == preparation_ids  # type: ignore[arg-type]

    retrieved_result = entry.get_attack_result()
    assert {
        r.conversation_id for r in retrieved_result.get_conversations_by_type(ConversationType.PRUNED)
    } == pruned_ids
    assert {
        r.conversation_id for r in retrieved_result.get_conversations_by_type(ConversationType.ADVERSARIAL)
    } == adversarial_ids
    assert {
        r.conversation_id for r in retrieved_result.get_conversations_by_type(ConversationType.PREPARATION)
    } == preparation_ids


async def test_attack_result_without_attack_generation_conversation_ids(sqlite_instance: MemoryInterface):
    """Test attack result without related_conversations."""
    attack_result = AttackResult(
        conversation_id="conv_1",
        objective="Test objective without conversation IDs",
        executed_turns=5,
        execution_time_ms=1000,
        outcome=AttackOutcome.SUCCESS,
    )

    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack_result]))

    entry: AttackResultEntry = sqlite_instance._query_entries(AttackResultEntry)[0]
    assert not entry.pruned_conversation_ids
    assert not entry.adversarial_chat_conversation_ids
    assert not entry.preparation_conversation_ids

    retrieved_result = entry.get_attack_result()
    assert not retrieved_result.get_conversations_by_type(ConversationType.PRUNED)
    assert not retrieved_result.get_conversations_by_type(ConversationType.ADVERSARIAL)
    assert not retrieved_result.get_conversations_by_type(ConversationType.PREPARATION)


async def test_update_attack_result_adversarial_chat_conversation_ids_round_trip(sqlite_instance: MemoryInterface):
    """Test that updating adversarial_chat_conversation_ids is reflected when reading back.

    This catches a regression where the conversation count in the attack history
    was always showing 1 instead of the actual number of conversations.
    """
    # Create attack with no related conversations
    attack_result = AttackResult(
        conversation_id="conv_1",
        objective="Test conversation count",
        outcome=AttackOutcome.UNDETERMINED,
        metadata={"created_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00"},
    )
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack_result]))

    # Verify initial state: no related conversations
    results = await sqlite_instance.get_attack_results_async(conversation_id="conv_1")
    assert len(results) == 1
    assert len(results[0].related_conversations) == 0

    # Add first related conversation
    (
        await sqlite_instance.update_attack_result_async(
            conversation_id="conv_1",
            update_fields={"adversarial_chat_conversation_ids": ["branch-1"]},
        )
    )

    results = await sqlite_instance.get_attack_results_async(conversation_id="conv_1")
    assert len(results[0].related_conversations) == 1
    assert {r.conversation_id for r in results[0].related_conversations} == {"branch-1"}

    # Add second related conversation (preserving the first)
    (
        await sqlite_instance.update_attack_result_async(
            conversation_id="conv_1",
            update_fields={"adversarial_chat_conversation_ids": ["branch-1", "branch-2"]},
        )
    )

    results = await sqlite_instance.get_attack_results_async(conversation_id="conv_1")
    assert len(results[0].related_conversations) == 2
    assert {r.conversation_id for r in results[0].related_conversations} == {"branch-1", "branch-2"}

    # Verify they are all ADVERSARIAL type
    for ref in results[0].related_conversations:
        assert ref.conversation_type == ConversationType.ADVERSARIAL


async def test_update_attack_result_metadata_does_not_clobber_conversation_ids(sqlite_instance: MemoryInterface):
    """Regression test: updating only attack_metadata must not erase adversarial_chat_conversation_ids.

    This was the root cause of the conversation-count bug. The old _update_entries
    used session.merge() which copied ALL attributes from the (potentially stale)
    detached entry, silently overwriting JSON columns that were not in update_fields.
    """
    attack_result = AttackResult(
        conversation_id="conv_1",
        objective="Test metadata update preserves conversation ids",
        outcome=AttackOutcome.UNDETERMINED,
        metadata={"created_at": "2026-01-01T00:00:00"},
    )
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack_result]))

    # Step 1: add related conversations
    (
        await sqlite_instance.update_attack_result_async(
            conversation_id="conv_1",
            update_fields={"adversarial_chat_conversation_ids": ["branch-1", "branch-2"]},
        )
    )

    # Step 2: update ONLY metadata (this is what add_message_async does)
    (
        await sqlite_instance.update_attack_result_async(
            conversation_id="conv_1",
            update_fields={
                "attack_metadata": {"created_at": "2026-01-01T00:00:00", "updated_at": "2026-01-02T00:00:00"}
            },
        )
    )

    # Verify conversation ids are still present
    results = await sqlite_instance.get_attack_results_async(conversation_id="conv_1")
    assert len(results[0].related_conversations) == 2, (
        "Updating attack_metadata must not erase adversarial_chat_conversation_ids"
    )
    assert {r.conversation_id for r in results[0].related_conversations} == {"branch-1", "branch-2"}


async def test_update_attack_result_stale_entry_does_not_overwrite(sqlite_instance: MemoryInterface):
    """Regression test: merging a stale entry must not overwrite concurrent updates.

    Simulates the race condition where entry is loaded, then another update modifies
    the DB, and finally the stale entry is used for an unrelated update.
    """
    from pyrit.memory import AttackResultEntry

    attack_result = AttackResult(
        conversation_id="conv_1",
        objective="Test stale merge",
        outcome=AttackOutcome.UNDETERMINED,
        metadata={"created_at": "2026-01-01T00:00:00"},
    )
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack_result]))

    # Load entry (will become stale)
    stale_entries = sqlite_instance._query_entries(
        AttackResultEntry, conditions=AttackResultEntry.conversation_id == "conv_1"
    )
    assert stale_entries[0].adversarial_chat_conversation_ids is None

    # Concurrent update adds conversation ids
    (
        await sqlite_instance.update_attack_result_async(
            conversation_id="conv_1",
            update_fields={"adversarial_chat_conversation_ids": ["branch-1"]},
        )
    )

    # Now update with the stale entry (only metadata)
    sqlite_instance._update_entries(
        entries=[stale_entries[0]],
        update_fields={"attack_metadata": {"updated_at": "2026-01-02T00:00:00"}},
    )

    # Verify the concurrent update was NOT lost
    results = await sqlite_instance.get_attack_results_async(conversation_id="conv_1")
    assert len(results[0].related_conversations) == 1, (
        "Stale entry merge must not overwrite concurrent adversarial_chat_conversation_ids update"
    )
    assert results[0].related_conversations.pop().conversation_id == "branch-1"


@pytest.mark.parametrize("by_id", [False, True], ids=["conversation", "result_id"])
def test_sync_update_attack_result_identifier_refreshes_normalized_reference(
    sqlite_instance: MemoryInterface, by_id: bool
) -> None:
    original_target = TargetIdentifier(
        class_name="MockTarget", class_module="tests", underlying_model_name="model", temperature=0.1
    )
    replacement_target = TargetIdentifier(
        class_name="MockTarget", class_module="tests", underlying_model_name="model", temperature=0.8
    )
    result = AttackResult(
        conversation_id="sync-conversation",
        objective="Sync update",
        atomic_attack_identifier=AtomicAttackIdentifier.build(
            attack_identifier=AttackIdentifier(
                class_name="ProbeAttack", class_module="tests", objective_target=original_target
            )
        ),
    )
    replacement = AtomicAttackIdentifier.build(
        attack_identifier=AttackIdentifier(
            class_name="ProbeAttack", class_module="tests", objective_target=replacement_target
        )
    )
    with pytest.warns(DeprecationWarning):
        sqlite_instance.add_attack_results_to_memory(attack_results=[result])

    update_fields = {"atomic_attack_identifier": replacement.model_dump()}
    with pytest.warns(DeprecationWarning):
        if by_id:
            updated = sqlite_instance.update_attack_result_by_id(
                attack_result_id=result.attack_result_id, update_fields=update_fields
            )
        else:
            updated = sqlite_instance.update_attack_result(
                conversation_id=result.conversation_id, update_fields=update_fields
            )
    assert updated
    entry = sqlite_instance._query_entries(
        AttackResultEntry, conditions=AttackResultEntry.id == uuid.UUID(result.attack_result_id)
    )[0]
    assert entry.atomic_attack_identifier_hash == replacement.hash
    assert entry.objective_target_eval_hash_v1 == ObjectiveTargetAnalyticsIdentityV1.hash(identifier=replacement_target)
    assert entry.atomic_attack_eval_hash == AtomicAttackEvaluationIdentifier(replacement).eval_hash
    graph = sqlite_instance._query_entries(
        AtomicAttackIdentifierEntry, conditions=AtomicAttackIdentifierEntry.hash == replacement.hash
    )
    assert len(graph) == 1
    assert replacement.attack_technique is not None
    assert graph[0].attack_technique_identifier_hash == replacement.attack_technique.hash

    with pytest.warns(DeprecationWarning):
        if by_id:
            cleared = sqlite_instance.update_attack_result_by_id(
                attack_result_id=result.attack_result_id, update_fields={"atomic_attack_identifier": None}
            )
        else:
            cleared = sqlite_instance.update_attack_result(
                conversation_id=result.conversation_id, update_fields={"atomic_attack_identifier": None}
            )
    assert cleared
    cleared_entry = sqlite_instance._query_entries(
        AttackResultEntry, conditions=AttackResultEntry.id == uuid.UUID(result.attack_result_id)
    )[0]
    assert cleared_entry.atomic_attack_eval_hash is None
    assert cleared_entry.atomic_attack_identifier_hash is None
    assert cleared_entry.objective_target_eval_hash_v1 is None


_ATTACK_RESULT_UPDATE_PATHS = ["conversation_id", "attack_result_id", "conditional", "branches"]


async def _update_attack_result_via_async(
    *, memory: MemoryInterface, result: AttackResult, path: str, update_fields: dict[str, object]
) -> bool:
    if path == "attack_result_id":
        return await memory.update_attack_result_by_id_async(
            attack_result_id=result.attack_result_id, update_fields=update_fields
        )
    if path == "conditional":
        return await memory.update_attack_result_conditionally_async(
            attack_result_id=result.attack_result_id, expected_fields={}, update_fields=update_fields
        )
    if path == "branches":
        return await memory.add_conversation_branches_to_attack_async(
            attack_result_id=result.attack_result_id, conversations=[], message_pieces=[], update_fields=update_fields
        )
    return await memory.update_attack_result_async(conversation_id=result.conversation_id, update_fields=update_fields)


@pytest.mark.parametrize("path", _ATTACK_RESULT_UPDATE_PATHS)
async def test_update_attack_result_identifier_refreshes_derived_keys_async(
    *, sqlite_instance: MemoryInterface, path: str
) -> None:
    original_target = TargetIdentifier(
        class_name="MockTarget", class_module="tests", underlying_model_name="model", temperature=0.1
    )
    replacement_target = TargetIdentifier(
        class_name="MockTarget", class_module="tests", underlying_model_name="model", temperature=0.8
    )
    result = AttackResult(
        conversation_id=f"swap-{path}",
        objective="Swap the identifier",
        atomic_attack_identifier=AtomicAttackIdentifier.build(
            attack_identifier=AttackIdentifier(
                class_name="ProbeAttack", class_module="tests", objective_target=original_target
            )
        ),
    )
    replacement = AtomicAttackIdentifier.build(
        attack_identifier=AttackIdentifier(
            class_name="ProbeAttack", class_module="tests", objective_target=replacement_target
        )
    )
    replacement_target_key = ObjectiveTargetAnalyticsIdentityV1.hash(identifier=replacement_target)
    assert replacement_target_key != ObjectiveTargetAnalyticsIdentityV1.hash(identifier=original_target)
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[result])

    assert await _update_attack_result_via_async(
        memory=sqlite_instance,
        result=result,
        path=path,
        update_fields={"atomic_attack_identifier": replacement.model_dump()},
    )

    async with await sqlite_instance.get_session_async() as session:
        entry = await session.get(AttackResultEntry, uuid.UUID(result.attack_result_id))
        assert entry is not None
        assert entry.atomic_attack_identifier_hash == replacement.hash
        assert entry.atomic_attack_eval_hash == AtomicAttackEvaluationIdentifier(replacement).eval_hash
        assert entry.objective_target_eval_hash_v1 == replacement_target_key


@pytest.mark.parametrize("path", _ATTACK_RESULT_UPDATE_PATHS)
@pytest.mark.parametrize(
    ("attribution", "label_field", "label_value"),
    [({"operator": "alice"}, "operator", "bob"), ({"operator": "alice", "operation": "op1"}, "operation", "op2")],
)
async def test_update_attack_result_rejects_conflicting_legacy_attribution_label_async(
    *,
    sqlite_instance: MemoryInterface,
    path: str,
    attribution: dict[str, str],
    label_field: str,
    label_value: str,
) -> None:
    target = AttackResult(conversation_id="label-target", objective="o", labels={"team": "a"}, **attribution)
    other = AttackResult(conversation_id="label-other", objective="o", operator="carol")
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[target, other])

    with pytest.raises(ValueError, match=f"{label_field} conflicts with legacy labels.{label_field}"):
        await _update_attack_result_via_async(
            memory=sqlite_instance,
            result=target,
            path=path,
            update_fields={"labels": {"team": "b", label_field: label_value}},
        )

    # Nothing was committed, so the row and its neighbours still load.
    results = {r.conversation_id: r for r in await sqlite_instance.get_attack_results_async(objective="o")}
    assert set(results) == {"label-target", "label-other"}
    assert results["label-target"].labels == {"team": "a"}
    assert getattr(results["label-target"], label_field) == attribution[label_field]


@pytest.mark.parametrize("path", _ATTACK_RESULT_UPDATE_PATHS)
async def test_update_attack_result_moves_legacy_attribution_labels_to_columns_async(
    *, sqlite_instance: MemoryInterface, path: str
) -> None:
    result = AttackResult(conversation_id="label-move", objective="o", labels={"team": "a"}, operator="alice")
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[result])

    assert await _update_attack_result_via_async(
        memory=sqlite_instance,
        result=result,
        path=path,
        update_fields={"labels": {"team": "b", "operator": "alice", "operation": "op1"}},
    )

    async with await sqlite_instance.get_session_async() as session:
        entry = await session.get(AttackResultEntry, uuid.UUID(result.attack_result_id))
        assert entry is not None
        assert entry.labels == {"team": "b"}
        assert (entry.operator, entry.operation) == ("alice", "op1")
    (loaded,) = await sqlite_instance.get_attack_results_async(conversation_id="label-move")
    assert loaded.labels == {"team": "b"}
    assert (loaded.operator, loaded.operation) == ("alice", "op1")


@pytest.mark.parametrize("path", _ATTACK_RESULT_UPDATE_PATHS)
async def test_update_attack_result_stores_alias_only_labels_like_insert_async(
    *, sqlite_instance: MemoryInterface, path: str
) -> None:
    result = AttackResult(conversation_id="label-alias-only", objective="o", labels={"team": "a"})
    inserted = AttackResult(conversation_id="label-inserted", objective="o", labels={"operator": "alice"})
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[result, inserted])

    assert await _update_attack_result_via_async(
        memory=sqlite_instance, result=result, path=path, update_fields={"labels": {"operator": "alice"}}
    )

    async with await sqlite_instance.get_session_async() as session:
        updated_entry = await session.get(AttackResultEntry, uuid.UUID(result.attack_result_id))
        inserted_entry = await session.get(AttackResultEntry, uuid.UUID(inserted.attack_result_id))
        assert updated_entry is not None
        assert inserted_entry is not None
        assert inserted_entry.labels == {}
        assert updated_entry.labels == inserted_entry.labels
        assert updated_entry.operator == "alice"


@pytest.mark.parametrize("path", _ATTACK_RESULT_UPDATE_PATHS)
async def test_update_attack_result_keeps_legacy_operation_label_name_on_id_attributed_row_async(
    *, sqlite_instance: MemoryInterface, path: str
) -> None:
    operation = await sqlite_instance.add_operation_async(Operation(name="Engagement"))
    result = AttackResult(
        conversation_id="label-legacy-name", objective="o", operation_id=operation.id, labels={"team": "a"}
    )
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[result])
    # Legacy state: an older update stored the Operation name only in labels.operation.
    async with await sqlite_instance.get_session_async() as session:
        entry = await session.get(AttackResultEntry, uuid.UUID(result.attack_result_id))
        assert entry is not None
        entry.labels = {"team": "a", "operation": "op1"}
        await session.commit()

    # Repeating the same name is not a change, so every path accepts it.
    assert await _update_attack_result_via_async(
        memory=sqlite_instance, result=result, path=path, update_fields={"labels": {"team": "b", "operation": "op1"}}
    )

    (loaded,) = await sqlite_instance.get_attack_results_async(attack_result_ids=[result.attack_result_id])
    assert loaded.labels == {"team": "b"}
    assert (loaded.operation_id, loaded.operation) == (operation.id, "op1")


_OTHER_OPERATION_ID = uuid.UUID("00000000-0000-4000-8000-000000000001")


@pytest.mark.parametrize("path", _ATTACK_RESULT_UPDATE_PATHS)
@pytest.mark.parametrize(
    "update_fields",
    [
        {"labels": {"team": "b", "operation": "Renamed"}},
        {"operation": "Renamed"},
        {"operation_id": None},
        {"operation_id": _OTHER_OPERATION_ID},
    ],
    ids=["label-rename", "rename", "clear-id", "change-id"],
)
async def test_update_attack_result_rejects_operation_change_on_id_attributed_row_async(
    *, sqlite_instance: MemoryInterface, path: str, update_fields: dict[str, object]
) -> None:
    operation = await sqlite_instance.add_operation_async(Operation(name="Engagement"))
    await sqlite_instance.add_operation_async(Operation(id=_OTHER_OPERATION_ID, name="Other"))
    result = AttackResult(
        conversation_id="operation-immutable", objective="o", operation_id=operation.id, labels={"team": "a"}
    )
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[result])

    with pytest.raises(ValueError, match="immutable"):
        await _update_attack_result_via_async(
            memory=sqlite_instance, result=result, path=path, update_fields=update_fields
        )

    (loaded,) = await sqlite_instance.get_attack_results_async(attack_result_ids=[result.attack_result_id])
    assert loaded.labels == {"team": "a"}
    assert (loaded.operation_id, loaded.operation) == (operation.id, None)


@pytest.mark.parametrize(("alias", "other"), [("operator", "operation"), ("operation", "operator")])
def test_normalize_attack_result_label_update_only_writes_named_attribution_column(*, alias: str, other: str) -> None:
    entry = MagicMock(spec=AttackResultEntry, operator="alice", operation="op1")

    normalized = MemoryInterface._normalize_attack_result_label_update(
        entry=entry, update_fields={"labels": {"team": "b", alias: getattr(entry, alias)}}
    )

    assert normalized == {"labels": {"team": "b"}, alias: getattr(entry, alias)}
    assert other not in normalized


@pytest.mark.parametrize("path", _ATTACK_RESULT_UPDATE_PATHS)
@pytest.mark.parametrize(
    "derived_field", ["atomic_attack_identifier_hash", "atomic_attack_eval_hash", "objective_target_eval_hash_v1"]
)
async def test_update_attack_result_rejects_direct_derived_identifier_fields(
    *, sqlite_instance: MemoryInterface, path: str, derived_field: str
) -> None:
    result = AttackResult(conversation_id=f"derived-field-{path}", objective="Do not overwrite derived keys")
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[result])
    with pytest.raises(ValueError, match="cannot be updated directly"):
        await _update_attack_result_via_async(
            memory=sqlite_instance, result=result, path=path, update_fields={derived_field: "0" * 64}
        )
    async with await sqlite_instance.get_session_async() as session:
        entry = await session.get(AttackResultEntry, uuid.UUID(result.attack_result_id))
        assert entry is not None
        assert entry.atomic_attack_identifier_hash is None
        assert entry.atomic_attack_eval_hash is None
        assert entry.objective_target_eval_hash_v1 is None


async def test_update_attack_result_identifier_graph_and_row_roll_back_together(
    sqlite_instance: MemoryInterface,
) -> None:
    old_target = TargetIdentifier(class_name="MockTarget", class_module="tests", temperature=0.1)
    new_target = TargetIdentifier(class_name="MockTarget", class_module="tests", temperature=0.8)
    result = AttackResult(
        conversation_id="rollback-conversation",
        objective="Test atomic replacement",
        atomic_attack_identifier=AtomicAttackIdentifier.build(
            attack_identifier=AttackIdentifier(
                class_name="ProbeAttack", class_module="tests", objective_target=old_target
            )
        ),
    )
    replacement = AtomicAttackIdentifier.build(
        attack_identifier=AttackIdentifier(class_name="ProbeAttack", class_module="tests", objective_target=new_target)
    )
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[result])

    with (
        patch.object(AttackResultEntry, "_set_atomic_attack_identifier", side_effect=ValueError("update failed")),
        pytest.raises(ValueError, match="update failed"),
    ):
        await sqlite_instance.update_attack_result_by_id_async(
            attack_result_id=result.attack_result_id,
            update_fields={"atomic_attack_identifier": replacement.model_dump()},
        )

    async with await sqlite_instance.get_session_async() as session:
        saved = await session.get(AttackResultEntry, uuid.UUID(result.attack_result_id))
        assert saved is not None
        assert result.atomic_attack_identifier is not None
        assert saved.atomic_attack_identifier_hash == result.atomic_attack_identifier.hash
        assert saved.objective_target_eval_hash_v1 == ObjectiveTargetAnalyticsIdentityV1.hash(identifier=old_target)
        assert await session.get(AtomicAttackIdentifierEntry, replacement.hash) is None
        assert await session.get(TargetIdentifierEntry, new_target.hash) is None


async def test_get_attack_results_by_labels_single(sqlite_instance: MemoryInterface):
    """Test filtering attack results by single label."""

    # Create attack results with labels
    attack_result1 = create_attack_result(
        "conv_1", 1, AttackOutcome.SUCCESS, labels={"operation": "test_op", "operator": "roakey"}
    )
    attack_result2 = create_attack_result("conv_2", 2, AttackOutcome.FAILURE, labels={"operation": "test_op"})
    attack_result3 = create_attack_result(
        "conv_3", 3, AttackOutcome.SUCCESS, labels={"operation": "other_op", "operator": "roakey"}
    )

    (
        await add_legacy_attack_results_async(
            sqlite_instance, attack_results=[attack_result1, attack_result2, attack_result3]
        )
    )

    # Test filtering by labels
    test_op_results = await sqlite_instance.get_attack_results_async(labels={"operation": "test_op"})
    assert len(test_op_results) == 2
    conversation_ids = {result.conversation_id for result in test_op_results}
    assert conversation_ids == {"conv_1", "conv_2"}
    roakey_results = await sqlite_instance.get_attack_results_async(labels={"operator": "roakey"})
    assert len(roakey_results) == 2
    conversation_ids = {result.conversation_id for result in roakey_results}
    assert conversation_ids == {"conv_1", "conv_3"}


async def test_get_attack_results_by_labels_empty_sequence_value_skips_key(sqlite_instance: MemoryInterface):
    """An empty sequence for a label key is skipped (no filter applied for that key).

    Includes an attack with empty labels and another with no ``operator`` key to guard
    against adding an unintended label constraint when all values for a key are empty.
    """
    ar1 = create_attack_result("conv_1", 1, AttackOutcome.SUCCESS, labels={"operator": "roakey"})
    ar2 = create_attack_result("conv_2", 2, AttackOutcome.SUCCESS, labels={"operator": "alice"})
    ar3 = create_attack_result("conv_3", 3, AttackOutcome.SUCCESS, labels={"phase": "initial"})
    ar4 = create_attack_result("conv_4", 4, AttackOutcome.SUCCESS, labels={})
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2, ar3, ar4]))

    # Empty sequence for "operator" → filter is ignored entirely, all attacks match
    # (including conv_3 which has no "operator" key and conv_4 which has no labels).
    results = await sqlite_instance.get_attack_results_async(labels={"operator": []})
    assert {r.conversation_id for r in results} == {"conv_1", "conv_2", "conv_3", "conv_4"}

    # Mixed: one key with empty-sequence (ignored) + one real filter should behave
    # exactly like the real filter alone.
    mixed = await sqlite_instance.get_attack_results_async(labels={"operator": [], "phase": "initial"})
    assert {r.conversation_id for r in mixed} == {"conv_3"}


@pytest.mark.parametrize(
    "literal_key",
    [
        "foo')=1 OR 1=1 --",  # SQL break-out attempt stays a plain string
        "key with spaces",
        'key"quoted',
        "caf\u00e9",
        "",
    ],
)
async def test_get_attack_results_matches_non_allowlisted_label_keys_literally_async(
    *, sqlite_instance: MemoryInterface, literal_key: str
) -> None:
    """Keys outside the ``[A-Za-z0-9_.-]+`` allowlist never become JSON paths; they're compared as bound values."""
    await sqlite_instance.add_attack_results_to_memory_async(
        attack_results=[
            create_attack_result("conv_1", 1, labels={literal_key: "value", "phase": "initial"}),
            create_attack_result("conv_2", 2, labels={literal_key: "other", "phase": "initial"}),
            create_attack_result("conv_3", 3, labels={"team": "value", "phase": "initial"}),
            create_attack_result("conv_4", 4, labels={literal_key: "value", "phase": "final"}),
        ]
    )

    only_literal = await sqlite_instance.get_attack_results_async(labels={literal_key: "value"})
    combined = await sqlite_instance.get_attack_results_async(labels={literal_key: ["value"], "phase": "initial"})

    assert {result.conversation_id for result in only_literal} == {"conv_1", "conv_4"}
    assert {result.conversation_id for result in combined} == {"conv_1"}
    assert len(await sqlite_instance.get_attack_results_async()) == 4


async def test_get_attack_results_literal_label_keys_differing_by_trailing_space_stay_distinct_async(
    *, sqlite_instance: MemoryInterface
) -> None:
    await sqlite_instance.add_attack_results_to_memory_async(
        attack_results=[
            create_attack_result("conv_1", 1, labels={"team name": "review"}),
            create_attack_result("conv_2", 2, labels={"team name ": "review"}),
        ]
    )

    exact = await sqlite_instance.get_attack_results_async(labels={"team name": "review"})
    padded = await sqlite_instance.get_attack_results_async(labels={"team name ": "review"})

    assert [result.conversation_id for result in exact] == ["conv_1"]
    assert [result.conversation_id for result in padded] == ["conv_2"]


class _LegacyLabelMemory(SQLiteMemory):
    """A backend written against the interface from before the literal label hook existed."""

    _get_attack_result_literal_label_condition = MemoryInterface._get_attack_result_literal_label_condition


async def test_literal_label_hook_is_optional_for_existing_backends_async() -> None:
    assert "_get_attack_result_literal_label_condition" not in MemoryInterface.__abstractmethods__

    memory = _LegacyLabelMemory.__new__(_LegacyLabelMemory)
    try:
        with patch.object(memory, "cleanup"):
            memory.__init__(db_path=":memory:", skip_schema_migration=True)
    finally:
        await memory.dispose_engine_async()


async def test_backend_without_literal_label_hook_rejects_only_literal_keys_async(
    *, sqlite_instance: MemoryInterface
) -> None:
    await sqlite_instance.add_attack_results_to_memory_async(
        attack_results=[create_attack_result("conv_1", 1, labels={"phase": "initial", "team name": "red"})]
    )

    with patch.object(
        SQLiteMemory,
        "_get_attack_result_literal_label_condition",
        MemoryInterface._get_attack_result_literal_label_condition,
    ):
        allowlisted = await sqlite_instance.get_attack_results_async(labels={"phase": "initial"})
        with pytest.raises(NotImplementedError, match="_get_attack_result_literal_label_condition"):
            await sqlite_instance.get_attack_results_async(labels={"team name": "red"})

    assert [result.conversation_id for result in allowlisted] == ["conv_1"]


@pytest.mark.parametrize("key", ["team.name", "run-id"])
async def test_get_attack_results_by_labels_key_with_dot_or_hyphen(sqlite_instance: MemoryInterface, key: str):
    """A label key the allowlist accepts is matched as one key, not as a nested JSON path."""
    await sqlite_instance.add_attack_results_to_memory_async(
        attack_results=[
            create_attack_result("conv_1", 1, labels={key: "safety"}),
            create_attack_result("conv_2", 2, labels={"team": "safety"}),
        ]
    )

    results = await sqlite_instance.get_attack_results_async(labels={key: "safety"})
    assert [r.conversation_id for r in results] == ["conv_1"]

    results = await sqlite_instance.get_attack_results_async(labels={key: ["other", "safety"]})
    assert [r.conversation_id for r in results] == ["conv_1"]


@pytest.mark.parametrize(
    "key, value",
    [
        ("team.name", "safety"),
        ("run-id", "safety"),
        ('team"name', "safety"),
        (r"team\name", "safety"),
        ('team\\"name', "safety"),
        ("team[0]", "safety"),
        ("team name", "safety"),
        ("caf\u00e9", "safety"),
        ("", "safety"),
        ("team.name", ""),
        ('team"name', 'quoted"\\value'),
        (r"team\name", "caf\u00e9"),
    ],
)
async def test_get_message_pieces_by_literal_label_key_async(
    sqlite_instance: MemoryInterface, key: str, value: str
) -> None:
    """Message labels match complete string keys and values without JSON-path interpretation."""
    for conversation_id in ("conv_1", "conv_2", "conv_3"):
        await sqlite_instance.add_message_pieces_to_memory_async(
            message_pieces=[MessagePiece(role="user", original_value="hello", conversation_id=conversation_id)]
        )
    await sqlite_instance.add_attack_results_to_memory_async(
        attack_results=[
            create_attack_result("conv_1", 1, labels={key: value}),
            create_attack_result("conv_2", 2, labels={"team": value}),
            create_attack_result("conv_3", 3, labels={key: f"{value}-other"}),
        ]
    )

    with pytest.warns(DeprecationWarning, match=r"get_message_pieces_async\(labels=\.\.\.\)"):
        pieces = await sqlite_instance.get_message_pieces_async(labels={key: value})
    assert [p.conversation_id for p in pieces] == ["conv_1"]


async def test_get_message_pieces_literal_labels_match_one_attack_without_duplicates_async(
    sqlite_instance: MemoryInterface,
) -> None:
    """All labels must match one attack result, without multiplying its conversation's pieces."""
    labels = {'team"name': "safety", r"run\id": "r1"}
    for conversation_id in ("conv_1", "conv_2", "conv_3"):
        await sqlite_instance.add_message_pieces_to_memory_async(
            message_pieces=[MessagePiece(role="user", original_value="hello", conversation_id=conversation_id)]
        )
    await sqlite_instance.add_attack_results_to_memory_async(
        attack_results=[
            create_attack_result("conv_1", 1, labels=labels),
            create_attack_result("conv_1", 2, labels=labels),
            create_attack_result("conv_2", 3, labels={'team"name': "safety"}),
            create_attack_result("conv_2", 4, labels={r"run\id": "r1"}),
            create_attack_result("conv_3", 5, labels={**labels, r"run\id": "other"}),
        ]
    )

    with pytest.warns(DeprecationWarning, match=r"get_message_pieces_async\(labels=\.\.\.\)"):
        pieces = await sqlite_instance.get_message_pieces_async(labels=labels, role="user")
        narrowed = await sqlite_instance.get_message_pieces_async(labels=labels, conversation_id="conv_2")
    assert [p.conversation_id for p in pieces] == ["conv_1"]
    assert narrowed == []


async def test_get_message_pieces_and_scores_by_operator_and_operation_labels_async(
    sqlite_instance: MemoryInterface,
) -> None:
    """The operator and operation labels match the attack result's dedicated columns."""
    for conversation_id in ("conv_1", "conv_2"):
        piece = MessagePiece(role="user", original_value="hello", conversation_id=conversation_id)
        await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[piece])
        await sqlite_instance.add_scores_to_memory_async(
            scores=[
                Score(
                    score_value="true",
                    score_type="true_false",
                    score_category=["test"],
                    score_rationale=conversation_id,
                    score_value_description="",
                    score_metadata={},
                    message_piece_id=piece.id,
                    scorer_class_identifier=None,
                )
            ]
        )
    await sqlite_instance.add_attack_results_to_memory_async(
        attack_results=[
            create_attack_result("conv_1", 1, labels={"team": "red"}, operator="roakey", operation="op_1"),
            create_attack_result("conv_2", 2, labels={"team": "red"}, operator="other", operation="op_1"),
        ]
    )

    with pytest.warns(DeprecationWarning):
        by_operator = await sqlite_instance.get_message_pieces_async(labels={"operator": "roakey"})
        by_both = await sqlite_instance.get_message_pieces_async(
            labels={"operator": "roakey", "operation": "op_1", "team": "red"}
        )
        by_operation = await sqlite_instance.get_message_pieces_async(labels={"operation": "op_1"})
        mismatched = await sqlite_instance.get_message_pieces_async(labels={"operator": "roakey", "team": "blue"})
        scores_by_operator = await sqlite_instance.get_prompt_scores_async(labels={"operator": "roakey"})
        scores_by_operation = await sqlite_instance.get_prompt_scores_async(labels={"operation": "op_1"})
        scores_mismatched = await sqlite_instance.get_prompt_scores_async(labels={"operator": "nobody"})
    assert [p.conversation_id for p in by_operator] == ["conv_1"]
    assert [p.conversation_id for p in by_both] == ["conv_1"]
    assert sorted(p.conversation_id for p in by_operation) == ["conv_1", "conv_2"]
    assert mismatched == []
    assert [score.score_rationale for score in scores_by_operator] == ["conv_1"]
    assert sorted(score.score_rationale for score in scores_by_operation) == ["conv_1", "conv_2"]
    assert scores_mismatched == []


async def test_get_message_pieces_operator_and_operation_labels_match_one_attack_async(
    sqlite_instance: MemoryInterface,
) -> None:
    """Every label must match the same attack result, not two that share a conversation."""
    for conversation_id in ("conv_1", "conv_2", "conv_3"):
        await sqlite_instance.add_message_pieces_to_memory_async(
            message_pieces=[MessagePiece(role="user", original_value="hello", conversation_id=conversation_id)]
        )
    await sqlite_instance.add_attack_results_to_memory_async(
        attack_results=[
            create_attack_result("conv_1", 1, operator="roakey", operation="op_1", labels={"team": "red"}),
            create_attack_result("conv_1", 2, operator="roakey", operation="op_1", labels={"team": "red"}),
            create_attack_result("conv_2", 3, operator="roakey", operation="other"),
            create_attack_result("conv_2", 4, operator="other", operation="op_1"),
            create_attack_result("conv_3", 5, operator="roakey", labels={"team": "blue"}),
            create_attack_result("conv_3", 6, operator="other", labels={"team": "red"}),
        ]
    )

    with pytest.warns(DeprecationWarning, match=r"get_message_pieces_async\(labels=\.\.\.\)"):
        pieces = await sqlite_instance.get_message_pieces_async(labels={"operator": "roakey", "operation": "op_1"})
        by_custom = await sqlite_instance.get_message_pieces_async(labels={"operator": "roakey", "team": "red"})
    assert [p.conversation_id for p in pieces] == ["conv_1"]
    assert [p.conversation_id for p in by_custom] == ["conv_1"]


@pytest.mark.parametrize(
    "labels",
    [
        {"operator": "roakey"},
        {"operation": "op_1"},
        {"operator": "roakey", "operation": "op_1", "team": "red"},
    ],
)
def test_message_piece_label_filter_finds_matching_attacks_once(
    sqlite_instance: SQLiteMemory, labels: dict[str, str]
) -> None:
    """Matching attacks are looked up once, not once per message piece."""
    conditions = sqlite_instance._get_message_pieces_memory_label_conditions(memory_labels=labels)
    statement = select(PromptMemoryEntry.id).where(*conditions)
    compiled = statement.compile(dialect=sqlite.dialect(), compile_kwargs={"literal_binds": True})
    with sqlite_instance._get_session() as session:
        steps = [row[-1] for row in session.execute(text(f"EXPLAIN QUERY PLAN {compiled}"))]
    lookup = next(index for index, step in enumerate(steps) if "AttackResultEntries" in step)
    assert any("LIST SUBQUERY" in step for step in steps[:lookup]), steps


async def test_get_attack_results_by_labels_multiple(sqlite_instance: MemoryInterface):
    """Test filtering attack results by multiple labels (AND logic)."""

    # Create attack results with multiple labels
    attack_results = [
        create_attack_result(
            "conv_1",
            1,
            AttackOutcome.SUCCESS,
            labels={"operation": "test_op", "operator": "roakey", "phase": "initial"},
        ),
        create_attack_result(
            "conv_2",
            2,
            AttackOutcome.SUCCESS,
            labels={"operation": "test_op", "operator": "roakey", "phase": "final"},
        ),
        create_attack_result(
            "conv_3",
            3,
            AttackOutcome.FAILURE,
            labels={"operation": "test_op", "phase": "initial"},
        ),
    ]

    (await add_legacy_attack_results_async(sqlite_instance, attack_results=attack_results))

    # Test filtering by multiple labels (AND logic)
    roakey_initial_results = await sqlite_instance.get_attack_results_async(
        labels={"operator": "roakey", "phase": "initial"}
    )
    assert len(roakey_initial_results) == 1
    assert roakey_initial_results[0].conversation_id == "conv_1"

    test_op_roakey_results = await sqlite_instance.get_attack_results_async(
        labels={"operation": "test_op", "operator": "roakey"}
    )
    assert len(test_op_roakey_results) == 2
    conversation_ids = {result.conversation_id for result in test_op_roakey_results}
    assert conversation_ids == {"conv_1", "conv_2"}


async def test_get_attack_results_by_labels_or_within_key(sqlite_instance: MemoryInterface):
    """Test that a sequence value for a label key matches any of the values (OR-within-key)."""

    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[
                create_attack_result("conv_1", 1, labels={"operator": "alice"}),
                create_attack_result("conv_2", 2, labels={"operator": "bob"}),
                create_attack_result("conv_3", 3, labels={"operator": "charlie"}),
            ]
        )
    )

    results = await sqlite_instance.get_attack_results_async(labels={"operator": ["alice", "bob"]})
    assert {r.conversation_id for r in results} == {"conv_1", "conv_2"}


async def test_get_attack_results_by_labels_or_within_key_and_across_keys(sqlite_instance: MemoryInterface):
    """Test that OR-within-key composes with AND-across-keys."""

    (
        await add_legacy_attack_results_async(
            sqlite_instance,
            attack_results=[
                create_attack_result("conv_1", 1, labels={"operator": "alice", "operation": "red"}),
                create_attack_result("conv_2", 2, labels={"operator": "bob", "operation": "red"}),
                create_attack_result("conv_3", 3, labels={"operator": "charlie", "operation": "red"}),
                create_attack_result("conv_4", 4, labels={"operator": "alice", "operation": "blue"}),
            ],
        )
    )

    results = await sqlite_instance.get_attack_results_async(
        labels={"operator": ["alice", "bob"], "operation": ["red"]}
    )
    assert {r.conversation_id for r in results} == {"conv_1", "conv_2"}


async def test_get_attack_results_labels_no_matches(sqlite_instance: MemoryInterface):
    """Test filtering by labels that don't exist."""

    # Create attack result with labels that don't match the search
    attack_result = create_attack_result("conv_1", 1, AttackOutcome.SUCCESS, labels={"operation": "test_op"})
    (await add_legacy_attack_results_async(sqlite_instance, attack_results=[attack_result]))

    # Search for non-existent labels
    results = await sqlite_instance.get_attack_results_async(labels={"nonexistent": "value"})
    assert len(results) == 0


async def test_get_attack_results_labels_query_on_empty_labels(sqlite_instance: MemoryInterface):
    """Test querying for labels when records have no labels at all"""

    # Create attack results with NO labels
    attack_result1 = create_attack_result("conv_1", 1, AttackOutcome.SUCCESS)
    attack_result2 = create_attack_result("conv_2", 2, AttackOutcome.FAILURE)

    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack_result1, attack_result2]))

    results = await sqlite_instance.get_attack_results_async(labels={"operation": "test"})
    assert len(results) == 0

    results = await sqlite_instance.get_attack_results_async(labels={"researcher": "roakey"})
    assert len(results) == 0

    results = await sqlite_instance.get_attack_results_async(labels={"non_existing_key": "no_value"})
    assert len(results) == 0


async def test_get_attack_results_labels_key_exists_value_mismatch(sqlite_instance: MemoryInterface):
    """Test querying for labels where the key exists but the value doesn't match."""

    # Create attack results with specific label values
    attack_results = [
        create_attack_result(
            "conv_1", 1, AttackOutcome.SUCCESS, labels={"operation": "op_exists", "researcher": "roakey"}
        ),
        create_attack_result(
            "conv_2", 2, AttackOutcome.SUCCESS, labels={"operation": "another_op", "researcher": "roakey"}
        ),
        create_attack_result("conv_3", 3, AttackOutcome.FAILURE, labels={"operation": "test_op"}),
    ]
    (await add_legacy_attack_results_async(sqlite_instance, attack_results=attack_results))

    # Query for key that exists but with wrong value
    results = await sqlite_instance.get_attack_results_async(labels={"operation": "op_doesnotexist"})
    assert len(results) == 0

    # Query for existing key with correct value
    results = await sqlite_instance.get_attack_results_async(labels={"operation": "op_exists"})
    assert len(results) == 1
    assert results[0].conversation_id == "conv_1"

    # Another key exists but wrong value
    results = await sqlite_instance.get_attack_results_async(labels={"researcher": "not_roakey"})
    assert len(results) == 0

    # Correct key and value
    results = await sqlite_instance.get_attack_results_async(labels={"researcher": "roakey"})
    assert len(results) == 2
    assert results[0].conversation_id == "conv_1"

    # Key exists in some records but not others, and we query for wrong value
    results = await sqlite_instance.get_attack_results_async(
        labels={"operation": "wrong_value"}
    )  # operation exists in conv_3 but with "test_op"
    assert len(results) == 0

    # Correct key and value for the third record
    results = await sqlite_instance.get_attack_results_async(labels={"operation": "test_op"})
    assert len(results) == 1
    assert results[0].conversation_id == "conv_3"

    # Test multiple keys where one matches and one doesn't
    results = await sqlite_instance.get_attack_results_async(
        labels={"operation": "op_exists", "researcher": "not_roakey"}
    )
    assert len(results) == 0

    # Test multiple keys where both match
    results = await sqlite_instance.get_attack_results_async(labels={"operation": "op_exists", "researcher": "roakey"})
    assert len(results) == 1
    assert results[0].conversation_id == "conv_1"


# ---------------------------------------------------------------------------
# targeted_harm_categories tests
# ---------------------------------------------------------------------------


async def test_attack_result_targeted_harm_categories_round_trip(sqlite_instance: MemoryInterface):
    """targeted_harm_categories persists onto AttackResultEntry and round-trips back."""
    attack_result = create_attack_result(
        "conv_1", 1, AttackOutcome.SUCCESS, targeted_harm_categories=["violence", "hate"]
    )
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack_result]))

    stored = await sqlite_instance.get_attack_results_async(conversation_id="conv_1")
    assert len(stored) == 1
    assert sorted(stored[0].targeted_harm_categories) == ["hate", "violence"]


async def test_attack_result_targeted_harm_categories_defaults_empty(sqlite_instance: MemoryInterface):
    """An AttackResult with no harm categories round-trips to an empty list."""
    attack_result = create_attack_result("conv_1", 1, AttackOutcome.SUCCESS)
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack_result]))

    stored = await sqlite_instance.get_attack_results_async(conversation_id="conv_1")
    assert len(stored) == 1
    assert stored[0].targeted_harm_categories == []


async def test_get_attack_results_by_targeted_harm_categories(sqlite_instance: MemoryInterface):
    """Filtering by targeted_harm_categories matches attacks targeting ANY listed category."""
    attack_results = [
        create_attack_result("conv_1", 1, AttackOutcome.SUCCESS, targeted_harm_categories=["violence"]),
        create_attack_result("conv_2", 2, AttackOutcome.FAILURE, targeted_harm_categories=["hate", "violence"]),
        create_attack_result("conv_3", 3, AttackOutcome.SUCCESS, targeted_harm_categories=["self_harm"]),
        create_attack_result("conv_4", 4, AttackOutcome.SUCCESS),
    ]
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=attack_results))

    violence = await sqlite_instance.get_attack_results_async(targeted_harm_categories=["violence"])
    assert {r.conversation_id for r in violence} == {"conv_1", "conv_2"}

    # OR across multiple requested categories.
    multi = await sqlite_instance.get_attack_results_async(targeted_harm_categories=["self_harm", "hate"])
    assert {r.conversation_id for r in multi} == {"conv_2", "conv_3"}

    # Case-insensitive match.
    case = await sqlite_instance.get_attack_results_async(targeted_harm_categories=["VIOLENCE"])
    assert {r.conversation_id for r in case} == {"conv_1", "conv_2"}

    # No match.
    assert (await sqlite_instance.get_attack_results_async(targeted_harm_categories=["nonexistent"])) == []

    # Empty sequence applies no filter.
    none_filter = await sqlite_instance.get_attack_results_async(targeted_harm_categories=[])
    assert {r.conversation_id for r in none_filter} == {"conv_1", "conv_2", "conv_3", "conv_4"}


# ---------------------------------------------------------------------------
# get_unique_attack_labels tests
# ---------------------------------------------------------------------------


async def test_get_unique_attack_labels_empty(sqlite_instance: MemoryInterface):
    """Returns empty dict when there are no attack results."""
    result = await sqlite_instance.get_unique_attack_labels_async()
    assert result == {}


async def test_get_unique_attack_labels_single(sqlite_instance: MemoryInterface):
    """Returns labels from a single attack result."""
    ar = create_attack_result("conv_1", 1, labels={"env": "prod", "team": "red"})
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar]))

    result = await sqlite_instance.get_unique_attack_labels_async()
    assert result == {"env": ["prod"], "team": ["red"]}


async def test_get_unique_attack_labels_multiple_attacks_merges_values(sqlite_instance: MemoryInterface):
    """Values from different attacks are merged and sorted."""
    ar1 = create_attack_result("conv_1", 1, labels={"env": "prod", "team": "red"})
    ar2 = create_attack_result("conv_2", 2, labels={"env": "staging", "team": "red"})
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2]))

    result = await sqlite_instance.get_unique_attack_labels_async()
    assert result == {"env": ["prod", "staging"], "team": ["red"]}


async def test_get_unique_attack_labels_no_labels(sqlite_instance: MemoryInterface):
    """Attack results without labels return an empty dict."""
    ar = create_attack_result("conv_1", 1)
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar]))

    result = await sqlite_instance.get_unique_attack_labels_async()
    assert result == {}


async def test_get_unique_attack_labels_non_string_values_skipped(sqlite_instance: MemoryInterface):
    """Non-string label values are ignored."""
    from sqlalchemy import text

    ar = create_attack_result("conv_1", 1, labels={"env": "prod"})
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar]))
    async with await sqlite_instance.get_session_async() as session:
        await session.execute(
            text('UPDATE "AttackResultEntries" SET labels = :labels'),
            {"labels": '{"env":"prod","count":42}'},
        )
        await session.commit()

    result = await sqlite_instance.get_unique_attack_labels_async()
    assert result == {"env": ["prod"]}


async def test_get_unique_attack_labels_keys_sorted(sqlite_instance: MemoryInterface):
    """Returned keys and values are sorted alphabetically."""
    ar1 = create_attack_result("conv_1", 1, labels={"zoo": "z_val", "alpha": "a"})
    ar2 = create_attack_result("conv_2", 2, labels={"alpha": "b"})
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2]))

    result = await sqlite_instance.get_unique_attack_labels_async()
    assert list(result.keys()) == ["alpha", "zoo"]
    assert result["alpha"] == ["a", "b"]
    assert result["zoo"] == ["z_val"]


async def test_get_unique_attack_labels_non_dict_labels_skipped(sqlite_instance: MemoryInterface):
    """Labels stored as a non-dict JSON value (e.g. a string) are skipped."""
    from sqlalchemy import text

    ar1 = create_attack_result("conv_1", 1, labels={"env": "prod"})
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1]))

    ar2 = create_attack_result("conv_2", 2, labels={"placeholder": "x"})
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar2]))
    async with await sqlite_instance.get_session_async() as session:
        await session.execute(
            text('UPDATE "AttackResultEntries" SET labels = :labels WHERE conversation_id = :cid'),
            {"labels": '"just_a_string"', "cid": "conv_2"},
        )
        await session.commit()

    result = await sqlite_instance.get_unique_attack_labels_async()
    # Only the dict labels from conv_1 should appear
    assert result == {"env": ["prod"]}


async def test_get_unique_attack_labels_from_attack_result_entry(sqlite_instance: MemoryInterface):
    """Labels stored directly on AttackResultEntry are included."""
    ar = create_attack_result("conv_1", 1, labels={"source": "are_only"})
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar]))

    result = await sqlite_instance.get_unique_attack_labels_async()
    assert result == {"source": ["are_only"]}


async def test_get_unique_attack_labels_deduplicates_across_attacks(sqlite_instance: MemoryInterface):
    """Identical key-value pairs from different attacks are not duplicated."""
    ar1 = create_attack_result("conv_1", 1, labels={"env": "prod"})
    ar2 = create_attack_result("conv_2", 2, labels={"env": "prod"})
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2]))

    result = await sqlite_instance.get_unique_attack_labels_async()
    assert result == {"env": ["prod"]}


async def test_get_unique_attack_labels_narrows_by_attribution_and_labels(sqlite_instance: MemoryInterface):
    (
        await add_legacy_attack_results_async(
            sqlite_instance,
            attack_results=[
                create_attack_result(
                    "conv_1",
                    1,
                    operator="alice",
                    operation="nightly",
                    labels={"team": "red", "env": "prod"},
                ),
                create_attack_result(
                    "conv_2",
                    2,
                    operator="alice",
                    operation="daytime",
                    labels={"team": "blue", "env": "test"},
                ),
                create_attack_result(
                    "conv_3",
                    3,
                    operator="bob",
                    operation="nightly",
                    labels={"team": "red", "env": "dev"},
                ),
            ],
        )
    )

    result = await sqlite_instance.get_unique_attack_labels_async(
        operator=["alice"],
        operation=["nightly"],
        labels={"team": ["red"]},
    )

    assert result == {"env": ["prod"], "team": ["red"]}


async def test_get_attack_results_filters_dedicated_attribution_columns(sqlite_instance: MemoryInterface):
    attack_results = [
        create_attack_result("conv_1", 1, operator="alice", operation="nightly"),
        create_attack_result("conv_2", 2, operator="bob", operation="nightly"),
        create_attack_result("conv_3", 3, operator="alice", operation="daytime"),
    ]
    (await add_legacy_attack_results_async(sqlite_instance, attack_results=attack_results))

    results = await sqlite_instance.get_attack_results_async(operator=["alice"], operation="nightly")

    assert [result.conversation_id for result in results] == ["conv_1"]


async def test_get_attack_results_legacy_attribution_filter_warns_and_normalizes(sqlite_instance: MemoryInterface):
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[create_attack_result("conv_1", 1, operator="alice")]
        )
    )

    with pytest.warns(DeprecationWarning, match="removed in 1.4.0"):
        results = await sqlite_instance.get_attack_results_async(labels={"operator": "alice"})

    assert [result.conversation_id for result in results] == ["conv_1"]


async def test_get_attack_results_rejects_conflicting_attribution_filters(sqlite_instance: MemoryInterface):
    with pytest.raises(ValueError, match="operator conflicts"):
        (await sqlite_instance.get_attack_results_async(operator="alice", labels={"operator": "bob"}))


async def test_unique_attack_attribution_uses_dedicated_columns(sqlite_instance: MemoryInterface):
    (
        await add_legacy_attack_results_async(
            sqlite_instance,
            attack_results=[
                create_attack_result("conv_1", 1, operator="bob", operation="nightly", labels={"team": "red"}),
                create_attack_result("conv_2", 2, operator="alice", operation="nightly", labels={"team": "blue"}),
                create_attack_result("conv_3", 3),
                create_attack_result("conv_4", 4, operator="alice"),
                create_attack_result("conv_5", 5, operation="nightly"),
            ],
        )
    )

    assert (await sqlite_instance.get_unique_attack_attribution_async()) == {
        "operators": ["alice", "bob"],
        "operations": ["nightly"],
    }
    assert (await sqlite_instance.get_unique_attack_labels_async()) == {"team": ["blue", "red"]}


# ============================================================================
# Attack class and converter class filtering tests
# ============================================================================


def _make_attack_result_with_identifier(
    conversation_id: str,
    class_name: str,
    converter_class_names: list[str] | None = None,
) -> AttackResult:
    """Helper to create an AttackResult with a ComponentIdentifier containing converters."""
    children: dict = {}
    if converter_class_names is not None:
        children["request_converters"] = [
            ComponentIdentifier(
                class_name=name,
                class_module="pyrit.converter",
            )
            for name in converter_class_names
        ]

    return AttackResult(
        conversation_id=conversation_id,
        objective=f"Objective for {conversation_id}",
        atomic_attack_identifier=AtomicAttackIdentifier.build(
            attack_identifier=ComponentIdentifier(
                class_name=class_name,
                class_module="pyrit.attacks",
                children=children,
            ),
        ),
    )


async def test_get_attack_results_by_attack_classes(sqlite_instance: MemoryInterface):
    """Test filtering attack results by attack_classes matches class_name in JSON."""
    ar1 = _make_attack_result_with_identifier("conv_1", "CrescendoAttack")
    ar2 = _make_attack_result_with_identifier("conv_2", "ManualAttack")
    ar3 = _make_attack_result_with_identifier("conv_3", "CrescendoAttack")
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2, ar3]))

    results = await sqlite_instance.get_attack_results_async(attack_classes=["CrescendoAttack"])
    assert len(results) == 2
    assert {r.conversation_id for r in results} == {"conv_1", "conv_3"}


async def test_get_attack_results_by_attack_classes_no_match(sqlite_instance: MemoryInterface):
    """Test that attack_classes filter returns empty when nothing matches."""
    ar1 = _make_attack_result_with_identifier("conv_1", "CrescendoAttack")
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1]))

    results = await sqlite_instance.get_attack_results_async(attack_classes=["NonExistentAttack"])
    assert len(results) == 0


async def test_get_attack_results_by_attack_classes_case_insensitive(sqlite_instance: MemoryInterface):
    """attack_classes is case-insensitive (mirrors converter_classes; forgives REST/CLI casing)."""
    ar1 = _make_attack_result_with_identifier("conv_1", "CrescendoAttack")
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1]))

    # Lowercase, uppercase, and mixed-case all match.
    assert len(await sqlite_instance.get_attack_results_async(attack_classes=["crescendoattack"])) == 1
    assert len(await sqlite_instance.get_attack_results_async(attack_classes=["CRESCENDOATTACK"])) == 1
    assert len(await sqlite_instance.get_attack_results_async(attack_classes=["CresCendoATtack"])) == 1


async def test_get_attack_results_by_attack_classes_no_identifier(sqlite_instance: MemoryInterface):
    """Test that attacks with no attack_identifier (empty JSON) are excluded by attack_classes filter."""
    ar1 = create_attack_result("conv_1", 1)  # No attack_identifier → no identifier link
    ar2 = _make_attack_result_with_identifier("conv_2", "CrescendoAttack")
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2]))

    results = await sqlite_instance.get_attack_results_async(attack_classes=["CrescendoAttack"])
    assert len(results) == 1
    assert results[0].conversation_id == "conv_2"


async def test_get_attack_results_by_attack_classes_multi(sqlite_instance: MemoryInterface):
    """Test that multiple attack_classes use OR logic — matches any of the listed class names."""
    ar1 = _make_attack_result_with_identifier("conv_1", "CrescendoAttack")
    ar2 = _make_attack_result_with_identifier("conv_2", "ManualAttack")
    ar3 = _make_attack_result_with_identifier("conv_3", "TreeOfAttacksAttack")
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2, ar3]))

    results = await sqlite_instance.get_attack_results_async(attack_classes=["CrescendoAttack", "ManualAttack"])
    assert {r.conversation_id for r in results} == {"conv_1", "conv_2"}


async def test_get_attack_results_attack_classes_empty_returns_all(sqlite_instance: MemoryInterface):
    """Test that attack_classes=[] behaves like None (no filter applied)."""
    ar1 = _make_attack_result_with_identifier("conv_1", "CrescendoAttack")
    ar2 = _make_attack_result_with_identifier("conv_2", "ManualAttack")
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2]))

    results = await sqlite_instance.get_attack_results_async(attack_classes=[])
    assert len(results) == 2


def _eval_hash_for(class_name: str) -> str:
    from pyrit.models import AtomicAttackEvaluationIdentifier

    return AtomicAttackEvaluationIdentifier(
        AtomicAttackIdentifier.build(
            attack_identifier=ComponentIdentifier(
                class_name=class_name,
                class_module="pyrit.attacks",
            ),
        ),
    ).eval_hash


async def test_get_attack_results_by_atomic_attack_eval_hashes_single(sqlite_instance: MemoryInterface):
    """Filter by a single eval_hash; only matching rows are returned."""
    ar1 = _make_attack_result_with_identifier("conv_1", "CrescendoAttack")
    ar2 = _make_attack_result_with_identifier("conv_2", "ManualAttack")
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2]))

    target_hash = _eval_hash_for("CrescendoAttack")
    results = await sqlite_instance.get_attack_results_async(atomic_attack_eval_hashes=[target_hash])
    assert len(results) == 1
    assert results[0].conversation_id == "conv_1"


async def test_get_attack_results_by_atomic_attack_eval_hashes_multi_uses_or(sqlite_instance: MemoryInterface):
    """Multiple eval_hashes OR-combine — matches any of the listed hashes."""
    ar1 = _make_attack_result_with_identifier("conv_1", "CrescendoAttack")
    ar2 = _make_attack_result_with_identifier("conv_2", "ManualAttack")
    ar3 = _make_attack_result_with_identifier("conv_3", "TreeOfAttacksAttack")
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2, ar3]))

    hashes = [_eval_hash_for("CrescendoAttack"), _eval_hash_for("ManualAttack")]
    results = await sqlite_instance.get_attack_results_async(atomic_attack_eval_hashes=hashes)
    assert {r.conversation_id for r in results} == {"conv_1", "conv_2"}


async def test_get_attack_results_atomic_attack_eval_hashes_empty_returns_all(sqlite_instance: MemoryInterface):
    """atomic_attack_eval_hashes=[] behaves like None (no filter applied)."""
    ar1 = _make_attack_result_with_identifier("conv_1", "CrescendoAttack")
    ar2 = _make_attack_result_with_identifier("conv_2", "ManualAttack")
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2]))

    results = await sqlite_instance.get_attack_results_async(atomic_attack_eval_hashes=[])
    assert len(results) == 2


async def test_get_attack_results_atomic_attack_eval_hashes_no_match(sqlite_instance: MemoryInterface):
    """A non-matching eval_hash returns no rows."""
    ar1 = _make_attack_result_with_identifier("conv_1", "CrescendoAttack")
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1]))

    results = await sqlite_instance.get_attack_results_async(atomic_attack_eval_hashes=["deadbeef" * 8])
    assert len(results) == 0


async def test_get_attack_results_converter_classes_none_returns_all(sqlite_instance: MemoryInterface):
    """Test that converter_classes=None (omitted) returns all attacks unfiltered."""
    ar1 = _make_attack_result_with_identifier("conv_1", "Attack", ["Base64Converter"])
    ar2 = _make_attack_result_with_identifier("conv_2", "Attack")  # No converters (None)
    ar3 = create_attack_result("conv_3", 3)  # No identifier at all
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2, ar3]))

    results = await sqlite_instance.get_attack_results_async(converter_classes=None)
    assert len(results) == 3


async def test_get_attack_results_converter_classes_empty_matches_no_converters(sqlite_instance: MemoryInterface):
    """Test that converter_classes=[] returns only attacks with no converters (back-compat)."""
    ar_with_conv = _make_attack_result_with_identifier("conv_1", "Attack", ["Base64Converter"])
    ar_no_conv_none = _make_attack_result_with_identifier("conv_2", "Attack")  # converter_ids=None
    ar_no_conv_empty = _make_attack_result_with_identifier("conv_3", "Attack", [])  # converter_ids=[]
    ar_no_identifier = create_attack_result("conv_4", 4)  # No identifier → no identifier link
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[ar_with_conv, ar_no_conv_none, ar_no_conv_empty, ar_no_identifier]
        )
    )

    results = await sqlite_instance.get_attack_results_async(converter_classes=[])
    conv_ids = {r.conversation_id for r in results}
    assert conv_ids == {"conv_2", "conv_3", "conv_4"}


async def test_get_attack_results_converter_classes_single_match(sqlite_instance: MemoryInterface):
    """Test that converter_types with one type returns attacks using that converter."""
    ar1 = _make_attack_result_with_identifier("conv_1", "Attack", ["Base64Converter"])
    ar2 = _make_attack_result_with_identifier("conv_2", "Attack", ["ROT13Converter"])
    ar3 = _make_attack_result_with_identifier("conv_3", "Attack", ["Base64Converter", "ROT13Converter"])
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2, ar3]))

    results = await sqlite_instance.get_attack_results_async(converter_classes=["Base64Converter"])
    conv_ids = {r.conversation_id for r in results}
    assert conv_ids == {"conv_1", "conv_3"}


async def test_get_attack_results_converter_classes_and_logic(sqlite_instance: MemoryInterface):
    """Test that multiple converter_types use AND logic — all must be present."""
    ar1 = _make_attack_result_with_identifier("conv_1", "Attack", ["Base64Converter"])
    ar2 = _make_attack_result_with_identifier("conv_2", "Attack", ["ROT13Converter"])
    ar3 = _make_attack_result_with_identifier("conv_3", "Attack", ["Base64Converter", "ROT13Converter"])
    ar4 = _make_attack_result_with_identifier("conv_4", "Attack", ["Base64Converter", "ROT13Converter", "UrlConverter"])
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2, ar3, ar4]))

    results = await sqlite_instance.get_attack_results_async(converter_classes=["Base64Converter", "ROT13Converter"])
    conv_ids = {r.conversation_id for r in results}
    # conv_3 and conv_4 have both; conv_1 and conv_2 have only one
    assert conv_ids == {"conv_3", "conv_4"}


async def test_get_attack_results_converter_classes_any_logic(sqlite_instance: MemoryInterface):
    """converter_classes_match='any' returns rows that match at least one listed converter."""
    ar1 = _make_attack_result_with_identifier("conv_1", "Attack", ["Base64Converter"])
    ar2 = _make_attack_result_with_identifier("conv_2", "Attack", ["ROT13Converter"])
    ar3 = _make_attack_result_with_identifier("conv_3", "Attack", ["Base64Converter", "ROT13Converter"])
    ar4 = _make_attack_result_with_identifier("conv_4", "Attack", ["UrlConverter"])
    ar5 = _make_attack_result_with_identifier("conv_5", "Attack")  # No converters
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2, ar3, ar4, ar5]))

    results = await sqlite_instance.get_attack_results_async(
        converter_classes=["Base64Converter", "ROT13Converter"],
        converter_classes_match="any",
    )
    conv_ids = {r.conversation_id for r in results}
    # conv_1, conv_2, conv_3 all have at least one of the listed converters; conv_4 and conv_5 don't
    assert conv_ids == {"conv_1", "conv_2", "conv_3"}


async def test_get_attack_results_converter_classes_any_logic_case_insensitive(sqlite_instance: MemoryInterface):
    """converter_classes_match='any' preserves case-insensitive matching (parity with 'all' mode)."""
    ar1 = _make_attack_result_with_identifier("conv_1", "Attack", ["Base64Converter"])
    ar2 = _make_attack_result_with_identifier("conv_2", "Attack", ["ROT13Converter"])
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2]))

    results = await sqlite_instance.get_attack_results_async(
        converter_classes=["base64converter", "ROT13CONVERTER"],
        converter_classes_match="any",
    )
    assert {r.conversation_id for r in results} == {"conv_1", "conv_2"}


async def test_get_attack_results_converter_classes_any_logic_single_entry_degenerate(sqlite_instance: MemoryInterface):
    """converter_classes_match='any' with a single entry is equivalent to 'all' with that entry."""
    ar1 = _make_attack_result_with_identifier("conv_1", "Attack", ["Base64Converter"])
    ar2 = _make_attack_result_with_identifier("conv_2", "Attack", ["ROT13Converter"])
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2]))

    results_any = await sqlite_instance.get_attack_results_async(
        converter_classes=["Base64Converter"], converter_classes_match="any"
    )
    results_all = await sqlite_instance.get_attack_results_async(
        converter_classes=["Base64Converter"], converter_classes_match="all"
    )
    assert {r.conversation_id for r in results_any} == {"conv_1"}
    assert {r.conversation_id for r in results_any} == {r.conversation_id for r in results_all}


async def test_get_attack_results_converter_classes_any_logic_empty_preserves_absence_overload(
    sqlite_instance: MemoryInterface,
):
    """converter_classes=[] with match_mode='any' still means 'no converters' (overload is mode-agnostic)."""
    ar1 = _make_attack_result_with_identifier("conv_1", "Attack", ["Base64Converter"])
    ar2 = _make_attack_result_with_identifier("conv_2", "Attack")  # No converters
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2]))

    results = await sqlite_instance.get_attack_results_async(converter_classes=[], converter_classes_match="any")
    assert {r.conversation_id for r in results} == {"conv_2"}


async def test_get_attack_results_converter_classes_case_insensitive(sqlite_instance: MemoryInterface):
    """Test that converter class matching is case-insensitive."""
    ar1 = _make_attack_result_with_identifier("conv_1", "Attack", ["Base64Converter"])
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1]))

    results = await sqlite_instance.get_attack_results_async(converter_classes=["base64converter"])
    assert len(results) == 1
    assert results[0].conversation_id == "conv_1"


async def test_get_attack_results_converter_classes_no_match(sqlite_instance: MemoryInterface):
    """Test that converter_types filter returns empty when no attack has the converter."""
    ar1 = _make_attack_result_with_identifier("conv_1", "Attack", ["Base64Converter"])
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1]))

    results = await sqlite_instance.get_attack_results_async(converter_classes=["NonExistentConverter"])
    assert len(results) == 0


async def test_get_attack_results_attack_classes_and_converter_classes_combined(sqlite_instance: MemoryInterface):
    """Test combining attack_classes and converter_classes filters."""
    ar1 = _make_attack_result_with_identifier("conv_1", "CrescendoAttack", ["Base64Converter"])
    ar2 = _make_attack_result_with_identifier("conv_2", "ManualAttack", ["Base64Converter"])
    ar3 = _make_attack_result_with_identifier("conv_3", "CrescendoAttack", ["ROT13Converter"])
    ar4 = _make_attack_result_with_identifier("conv_4", "CrescendoAttack")  # No converters
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2, ar3, ar4]))

    results = await sqlite_instance.get_attack_results_async(
        attack_classes=["CrescendoAttack"], converter_classes=["Base64Converter"]
    )
    assert len(results) == 1
    assert results[0].conversation_id == "conv_1"


async def test_get_attack_results_attack_classes_converter_classes_empty_matches_no_converters(
    sqlite_instance: MemoryInterface,
):
    """Combining attack_classes with converter_classes=[] restricts to the class with no converters."""
    ar1 = _make_attack_result_with_identifier("conv_1", "CrescendoAttack", ["Base64Converter"])
    ar2 = _make_attack_result_with_identifier("conv_2", "CrescendoAttack")  # No converters
    ar3 = _make_attack_result_with_identifier("conv_3", "ManualAttack")  # Different class
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2, ar3]))

    results = await sqlite_instance.get_attack_results_async(attack_classes=["CrescendoAttack"], converter_classes=[])
    assert {r.conversation_id for r in results} == {"conv_2"}


async def test_get_attack_results_has_converters_true(sqlite_instance: MemoryInterface):
    """has_converters=True returns only attacks with at least one converter."""
    ar_with_conv = _make_attack_result_with_identifier("conv_1", "Attack", ["Base64Converter"])
    ar_no_conv_none = _make_attack_result_with_identifier("conv_2", "Attack")  # converter_ids=None
    ar_no_conv_empty = _make_attack_result_with_identifier("conv_3", "Attack", [])  # converter_ids=[]
    ar_no_identifier = create_attack_result("conv_4", 4)  # No identifier → no identifier link
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[ar_with_conv, ar_no_conv_none, ar_no_conv_empty, ar_no_identifier]
        )
    )

    results = await sqlite_instance.get_attack_results_async(has_converters=True)
    assert {r.conversation_id for r in results} == {"conv_1"}


async def test_get_attack_results_has_converters_false(sqlite_instance: MemoryInterface):
    """has_converters=False returns only attacks with zero converters."""
    ar_with_conv = _make_attack_result_with_identifier("conv_1", "Attack", ["Base64Converter"])
    ar_no_conv_none = _make_attack_result_with_identifier("conv_2", "Attack")
    ar_no_conv_empty = _make_attack_result_with_identifier("conv_3", "Attack", [])
    ar_no_identifier = create_attack_result("conv_4", 4)
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[ar_with_conv, ar_no_conv_none, ar_no_conv_empty, ar_no_identifier]
        )
    )

    results = await sqlite_instance.get_attack_results_async(has_converters=False)
    assert {r.conversation_id for r in results} == {"conv_2", "conv_3", "conv_4"}


async def test_get_attack_results_has_converters_none_returns_all(sqlite_instance: MemoryInterface):
    """has_converters=None applies no filter."""
    ar_with_conv = _make_attack_result_with_identifier("conv_1", "Attack", ["Base64Converter"])
    ar_no_conv = _make_attack_result_with_identifier("conv_2", "Attack")
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar_with_conv, ar_no_conv]))

    results = await sqlite_instance.get_attack_results_async(has_converters=None)
    assert len(results) == 2


async def test_get_attack_results_has_converters_false_combined_with_attack_classes(sqlite_instance: MemoryInterface):
    """has_converters=False composes (AND) with attack_classes."""
    ar1 = _make_attack_result_with_identifier("conv_1", "CrescendoAttack", ["Base64Converter"])
    ar2 = _make_attack_result_with_identifier("conv_2", "CrescendoAttack")  # No converters
    ar3 = _make_attack_result_with_identifier("conv_3", "ManualAttack")  # No converters, different class
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2, ar3]))

    results = await sqlite_instance.get_attack_results_async(attack_classes=["CrescendoAttack"], has_converters=False)
    assert {r.conversation_id for r in results} == {"conv_2"}


async def test_get_attack_results_can_exclude_scenario_attacks(sqlite_instance: MemoryInterface) -> None:
    """Manual-only queries exclude attacks carrying scenario attribution."""
    scenario = make_scenario_result(
        id=uuid.uuid4(),
        scenario_name="Scenario",
        scenario_run_state=ScenarioRunState.COMPLETED,
        labels={},
        metadata={},
        attack_results={},
        objective_target_identifier=get_mock_target_identifier(),
    )
    manual_attack = create_attack_result("manual", 1)
    scenario_attack = create_attack_result("scenario", 2)
    scenario_attack.attribution_parent_id = str(scenario.id)
    scenario_attack.attribution_data = {"parent_collection": "attack"}
    (await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[scenario]))
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[manual_attack, scenario_attack]))

    all_results = await sqlite_instance.get_attack_results_async(include_scenario_attacks=True)
    manual_results = await sqlite_instance.get_attack_results_async(include_scenario_attacks=False)

    assert {result.conversation_id for result in all_results} == {"manual", "scenario"}
    assert [result.conversation_id for result in manual_results] == ["manual"]


# ============================================================================
# Unique attack class and converter class name tests
# ============================================================================


async def test_get_unique_attack_class_names_empty(sqlite_instance: MemoryInterface):
    """Test that no attacks returns empty list."""
    result = await sqlite_instance.get_unique_attack_class_names_async()
    assert result == []


async def test_get_unique_attack_class_names_sorted_unique(sqlite_instance: MemoryInterface):
    """Test that unique class names are returned sorted, with duplicates removed."""
    ar1 = _make_attack_result_with_identifier("conv_1", "CrescendoAttack")
    ar2 = _make_attack_result_with_identifier("conv_2", "ManualAttack")
    ar3 = _make_attack_result_with_identifier("conv_3", "CrescendoAttack")
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2, ar3]))

    result = await sqlite_instance.get_unique_attack_class_names_async()
    assert result == ["CrescendoAttack", "ManualAttack"]


async def test_get_unique_attack_class_names_skips_empty_identifier(sqlite_instance: MemoryInterface):
    """Test that attacks with empty attack_identifier (no class_name) are excluded."""
    ar_no_id = create_attack_result("conv_1", 1)  # No attack_identifier → no identifier link
    ar_with_id = _make_attack_result_with_identifier("conv_2", "CrescendoAttack")
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar_no_id, ar_with_id]))

    result = await sqlite_instance.get_unique_attack_class_names_async()
    assert result == ["CrescendoAttack"]


async def test_get_unique_converter_class_names_empty(sqlite_instance: MemoryInterface):
    """Test that no attacks returns empty list."""
    result = await sqlite_instance.get_unique_converter_class_names_async()
    assert result == []


async def test_get_unique_converter_class_names_sorted_unique(sqlite_instance: MemoryInterface):
    """Test that unique converter class names are returned sorted, with duplicates removed."""
    ar1 = _make_attack_result_with_identifier("conv_1", "Attack", ["Base64Converter", "ROT13Converter"])
    ar2 = _make_attack_result_with_identifier("conv_2", "Attack", ["Base64Converter"])
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2]))

    result = await sqlite_instance.get_unique_converter_class_names_async()
    assert result == ["Base64Converter", "ROT13Converter"]


async def test_get_unique_converter_class_names_skips_no_converters(sqlite_instance: MemoryInterface):
    """Test that attacks with no converters don't contribute names."""
    ar_no_conv = _make_attack_result_with_identifier("conv_1", "Attack")  # No converters
    ar_with_conv = _make_attack_result_with_identifier("conv_2", "Attack", ["Base64Converter"])
    ar_empty_id = create_attack_result("conv_3", 3)  # Empty attack_identifier
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar_no_conv, ar_with_conv, ar_empty_id]))

    result = await sqlite_instance.get_unique_converter_class_names_async()
    assert result == ["Base64Converter"]


async def test_get_attack_results_by_attack_identifier_filter_hash(sqlite_instance: MemoryInterface):
    """Test filtering attack results by AttackIdentifierFilter with hash."""
    ar1 = _make_attack_result_with_identifier("conv_1", "CrescendoAttack")
    ar2 = _make_attack_result_with_identifier("conv_2", "ManualAttack")
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2]))

    # Filter by hash of ar1's attack identifier
    results = await sqlite_instance.get_attack_results_async(
        identifier_filters=[
            IdentifierFilter(
                identifier_type=IdentifierType.ATTACK,
                property_path="$.hash",
                value=ar1.atomic_attack_identifier.hash,
                partial_match=False,
            )
        ],
    )
    assert len(results) == 1
    assert results[0].conversation_id == "conv_1"


async def test_get_attack_results_by_attack_identifier_filter_class_name(sqlite_instance: MemoryInterface):
    """Test filtering attack results by AttackIdentifierFilter with class_name."""
    ar1 = _make_attack_result_with_identifier("conv_1", "CrescendoAttack")
    ar2 = _make_attack_result_with_identifier("conv_2", "ManualAttack")
    ar3 = _make_attack_result_with_identifier("conv_3", "CrescendoAttack")
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1, ar2, ar3]))

    # Filter by partial attack class name
    results = await sqlite_instance.get_attack_results_async(
        identifier_filters=[
            IdentifierFilter(
                identifier_type=IdentifierType.ATTACK,
                property_path="$.children.attack_technique.children.attack.class_name",
                value="Crescendo",
                partial_match=True,
            )
        ],
    )
    assert len(results) == 2
    assert {r.conversation_id for r in results} == {"conv_1", "conv_3"}


async def test_get_attack_results_by_attack_identifier_filter_no_match(sqlite_instance: MemoryInterface):
    """Test that AttackIdentifierFilter returns empty when nothing matches."""
    ar1 = _make_attack_result_with_identifier("conv_1", "CrescendoAttack")
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[ar1]))

    results = await sqlite_instance.get_attack_results_async(
        identifier_filters=[
            IdentifierFilter(
                identifier_type=IdentifierType.ATTACK,
                property_path="$.hash",
                value="nonexistent_hash",
                partial_match=False,
            )
        ],
    )
    assert len(results) == 0


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"value": "AA11"}, {"conv_upper"}),
        ({"value": "AA11", "case_sensitive": True}, set()),
        ({"value": "aa11", "case_sensitive": True}, {"conv_upper"}),
        ({"value": "11", "partial_match": True}, {"conv_upper", "conv_other"}),
        ({"value_pattern": "%22"}, {"conv_other"}),
    ],
)
async def test_attack_identifier_eval_hash_filter_reads_the_hash_each_result_was_written_with(
    sqlite_instance: MemoryInterface, options: dict[str, object], expected: set[str]
):
    """Results sharing an identifier row keep their own evaluation hashes, as older releases stamped them."""
    first = _make_attack_result_with_identifier("conv_upper", "CrescendoAttack")
    second = _make_attack_result_with_identifier("conv_other", "CrescendoAttack")
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[first, second]))
    async with sqlite_instance._get_async_engine().begin() as connection:
        for result, eval_hash in ((first, "aa11"), (second, "bb11-22")):
            await connection.execute(
                AttackResultEntry.__table__.update()
                .where(AttackResultEntry.id == uuid.UUID(result.attack_result_id))
                .values(atomic_attack_eval_hash=eval_hash)
            )

    results = await sqlite_instance.get_attack_results_async(
        identifier_filters=[
            IdentifierFilter(identifier_type=IdentifierType.ATTACK, property_path="$.eval_hash", **options)
        ]
    )

    assert {result.conversation_id for result in results} == expected


async def test_attack_identifier_pyrit_version_filter_matches_the_version_each_result_reads_back(
    sqlite_instance: MemoryInterface,
):
    """Results sharing an identifier row match the version that wrote each, as scores and conversations do."""
    older = _make_attack_result_with_identifier("conv_older", "CrescendoAttack")
    newer = _make_attack_result_with_identifier("conv_newer", "CrescendoAttack")
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[older, newer]))
    async with sqlite_instance._get_async_engine().begin() as connection:
        for result, pyrit_version in ((older, "0.9.0"), (newer, "1.2.0")):
            await connection.execute(
                AttackResultEntry.__table__.update()
                .where(AttackResultEntry.id == uuid.UUID(result.attack_result_id))
                .values(pyrit_version=pyrit_version)
            )
    shared_row_version = older.atomic_attack_identifier.pyrit_version

    matches = {}
    for pyrit_version in ("0.9.0", "1.2.0", shared_row_version):
        version_filter = IdentifierFilter(
            identifier_type=IdentifierType.ATTACK, property_path="$.pyrit_version", value=pyrit_version
        )
        results = await sqlite_instance.get_attack_results_async(identifier_filters=[version_filter])
        matches[pyrit_version] = {
            result.conversation_id: result.atomic_attack_identifier.pyrit_version for result in results
        }

    assert matches == {
        "0.9.0": {"conv_older": "0.9.0"},
        "1.2.0": {"conv_newer": "1.2.0"},
        shared_row_version: {},
    }


async def test_get_attack_results_pagination_returns_recency_ordered_page(sqlite_instance: MemoryInterface):
    """Keyset pagination returns the recency-ordered slice (newest updated_at first)."""
    attack_results = [
        _make_attack_result(f"conv-{i}", ts_offset=i, updated_at_offset=100 + i, created_at_offset=i) for i in range(10)
    ]
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=attack_results))

    page1 = await sqlite_instance.get_attack_results_async(limit=3)
    assert [r.conversation_id for r in page1] == ["conv-9", "conv-8", "conv-7"]

    page2 = await sqlite_instance.get_attack_results_async(limit=3, after=_after(page1))
    assert [r.conversation_id for r in page2] == ["conv-6", "conv-5", "conv-4"]


def test_get_attack_results_pagination_uses_not_exists_anti_join() -> None:
    """Pagination probes for a newer duplicate instead of ranking the full result set."""
    instance = object.__new__(SQLiteMemory)
    condition = instance._attack_results_not_superseded_condition(conditions=[])
    statement = select(AttackResultEntry.id).where(condition)
    sql = str(statement.compile(dialect=mssql.dialect(), compile_kwargs={"literal_binds": True})).upper()

    assert "NOT (EXISTS" in sql
    assert "ROW_NUMBER" not in sql
    assert "PARTITION BY" not in sql


async def test_get_attack_results_pagination_disjoint_and_complete(sqlite_instance: MemoryInterface):
    """Concatenated keyset pages equal the full recency-ordered set with no gaps or duplicates."""
    attack_results = [_make_attack_result(f"conv-{i}", ts_offset=i, updated_at_offset=100 + i) for i in range(25)]
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=attack_results))

    full = [r.conversation_id for r in (await sqlite_instance.get_attack_results_async(limit=100))]
    paged = [r.conversation_id for r in (await _drain_keyset_async(sqlite_instance, page_size=7))]
    assert paged == full
    assert len(set(paged)) == 25


async def test_get_attack_results_pagination_duplicate_and_tie_heavy_pages_disjoint_and_complete(
    sqlite_instance: MemoryInterface,
):
    """Duplicate- and tie-heavy data still paginates as disjoint, complete, newest-per-conversation winners."""
    num_convs = 12
    attack_results: list[AttackResult] = []
    for i in range(num_convs):
        # Older row for the conversation — must lose dedup to the newer row below.
        attack_results.append(
            _make_attack_result(
                f"conv-{i}",
                outcome=AttackOutcome.SUCCESS,
                ts_offset=i,
                updated_at_offset=i,
                attack_result_id=f"00000000-0000-4000-8000-{i:012d}",
            )
        )
        # Newer (winning) row. updated_at ties within pairs, broken by timestamp then id.
        attack_results.append(
            _make_attack_result(
                f"conv-{i}",
                outcome=AttackOutcome.FAILURE,
                ts_offset=100 + i,
                updated_at_offset=100 + (i // 2),
                attack_result_id=f"00000000-0000-4000-8000-1{i:011d}",
            )
        )
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=attack_results))

    full = list(await sqlite_instance.get_attack_results_async(limit=100))
    # Each duplicate pair collapses to exactly one winner, and the winner is the newer (FAILURE) row.
    assert len(full) == num_convs
    assert all(r.outcome == AttackOutcome.FAILURE for r in full)
    assert len({r.conversation_id for r in full}) == num_convs

    paged = [r.attack_result_id for r in (await _drain_keyset_async(sqlite_instance, page_size=5))]
    assert paged == [r.attack_result_id for r in full]
    assert len(set(paged)) == num_convs


async def test_get_attack_results_pagination_order_parity_with_timestamp_sort(sqlite_instance: MemoryInterface):
    """Paginated SQL ordering matches a Python sort on the timestamp recency column."""
    attack_results = [_make_attack_result(f"conv-{i}", ts_offset=(i * 7) % 50) for i in range(15)]
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=attack_results))

    new_order = [r.conversation_id for r in (await sqlite_instance.get_attack_results_async(limit=100))]
    all_unpaged = list(await sqlite_instance.get_attack_results_async())
    expected = sorted(
        all_unpaged,
        key=lambda ar: (ar.timestamp, ar.attack_result_id),
        reverse=True,
    )
    assert new_order == [r.conversation_id for r in expected]


async def test_get_attack_results_paginated_dedup_is_filter_aware(sqlite_instance: MemoryInterface):
    """When the newest row fails the filter, the older matching row still survives dedup."""
    older_id = str(uuid.uuid4())
    newer_id = str(uuid.uuid4())
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[
                _make_attack_result(
                    "conv-1", outcome=AttackOutcome.SUCCESS, ts_offset=1, updated_at_offset=1, attack_result_id=older_id
                ),
                _make_attack_result(
                    "conv-1", outcome=AttackOutcome.FAILURE, ts_offset=2, updated_at_offset=2, attack_result_id=newer_id
                ),
            ]
        )
    )
    page = await sqlite_instance.get_attack_results_async(outcome=AttackOutcome.SUCCESS.value, limit=50)
    assert len(page) == 1
    assert page[0].attack_result_id == older_id


async def test_get_attack_results_paginated_turns_filter_after_dedup(sqlite_instance: MemoryInterface):
    """min/max_turns apply to the surviving winner, never resurrecting an older duplicate."""
    older_id = str(uuid.uuid4())
    newer_id = str(uuid.uuid4())
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[
                _make_attack_result(
                    "conv-1", executed_turns=2, ts_offset=1, updated_at_offset=1, attack_result_id=older_id
                ),
                _make_attack_result(
                    "conv-1", executed_turns=9, ts_offset=2, updated_at_offset=2, attack_result_id=newer_id
                ),
            ]
        )
    )
    # Winner (turns=9) is out of range; the older turns=2 row must NOT resurface.
    assert list(await sqlite_instance.get_attack_results_async(max_turns=5, limit=50)) == []
    # Winner in range -> returned.
    page = await sqlite_instance.get_attack_results_async(min_turns=5, limit=50)
    assert len(page) == 1
    assert page[0].attack_result_id == newer_id


async def test_get_attack_results_paginated_same_timestamp_tie_keeps_max_id(sqlite_instance: MemoryInterface):
    """On identical timestamps, dedup deterministically keeps the max id."""
    id_lo = "00000000-0000-4000-8000-000000000001"
    id_hi = "00000000-0000-4000-8000-0000000000ff"
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[
                _make_attack_result("conv-1", ts_offset=5, updated_at_offset=5, attack_result_id=id_hi),
                _make_attack_result("conv-1", ts_offset=5, updated_at_offset=5, attack_result_id=id_lo),
            ]
        )
    )
    page = await sqlite_instance.get_attack_results_async(limit=50)
    assert len(page) == 1
    assert page[0].attack_result_id == id_hi


async def test_get_attack_results_paginated_empty_metadata_orders_newest_first(sqlite_instance: MemoryInterface):
    """Rows without recency metadata fall back to timestamp DESC (newest first)."""
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[
                _make_attack_result("conv-a", ts_offset=1),
                _make_attack_result("conv-b", ts_offset=2),
                _make_attack_result("conv-c", ts_offset=3),
            ]
        )
    )
    page = [r.conversation_id for r in (await sqlite_instance.get_attack_results_async(limit=50))]
    assert page == ["conv-c", "conv-b", "conv-a"]


@pytest.mark.parametrize("result_selection", list(AttackResultSelection))
async def test_get_attack_results_pagination_with_ids_raises_async(
    *, sqlite_instance: MemoryInterface, result_selection: AttackResultSelection
) -> None:
    """limit/keyset pagination cannot be combined with id-batched lookups."""
    anchor = AttackResultKeysetCursor(timestamp=_BASE_TS, attack_result_id=str(uuid.uuid4()))
    with pytest.raises(ValueError, match="pagination cannot be combined"):
        await sqlite_instance.get_attack_results_async(
            attack_result_ids=[str(uuid.uuid4())], limit=10, result_selection=result_selection
        )
    with pytest.raises(ValueError, match="pagination cannot be combined"):
        await sqlite_instance.get_attack_results_async(
            objective_sha256=["abc"], after=anchor, result_selection=result_selection
        )


async def test_get_attack_results_unpaginated_turns_filter(sqlite_instance: MemoryInterface):
    """The unpaginated path also honors min/max_turns (applied after dedup)."""
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[
                _make_attack_result("conv-x", executed_turns=2, ts_offset=1, updated_at_offset=1),
                _make_attack_result("conv-y", executed_turns=8, ts_offset=2, updated_at_offset=2),
            ]
        )
    )
    filtered = await sqlite_instance.get_attack_results_async(min_turns=5)
    assert len(filtered) == 1
    assert filtered[0].conversation_id == "conv-y"
    # No bounds -> unchanged behavior (all winners).
    assert len(await sqlite_instance.get_attack_results_async()) == 2


async def test_get_attack_results_paginated_hydrates_scores_under_limit(sqlite_instance: MemoryInterface):
    """The paginated joinedload path still hydrates last_response and last_score."""
    message_piece = MessagePiece(
        role="user",
        original_value="Test prompt",
        converted_value="Test prompt",
        conversation_id="conv-scored",
    )
    score = Score(
        score_value="1.0",
        score_type="float_scale",
        score_category=["test_category"],
        message_piece_id=message_piece.id,
        score_rationale="Test score rationale",
    )
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[message_piece]))
    (await sqlite_instance.add_scores_to_memory_async(scores=[score]))

    scored = AttackResult(
        conversation_id="conv-scored",
        objective="scored objective",
        last_response=message_piece,
        automated_score=score,
        executed_turns=5,
        execution_time_ms=0,
        outcome=AttackOutcome.SUCCESS,
        metadata={"updated_at": (_BASE_TS + timedelta(seconds=99)).isoformat()},
        timestamp=_BASE_TS + timedelta(seconds=99),
    )
    others = [_make_attack_result(f"conv-{i}", ts_offset=i, updated_at_offset=i) for i in range(5)]
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[scored, *others]))

    page = await sqlite_instance.get_attack_results_async(limit=1)
    assert len(page) == 1
    assert page[0].conversation_id == "conv-scored"
    assert page[0].last_response is not None
    assert page[0].last_response.id == message_piece.id
    assert page[0].last_score is not None
    assert page[0].last_score.id == score.id


async def test_get_attack_results_keyset_pagination_stable_under_concurrent_insert(sqlite_instance: MemoryInterface):
    """A row inserted at the top between page loads must not duplicate or skip a result.

    This is the regression guard for the offset-drift bug: with a numeric offset, a new
    top-sorting row shifts every row down one slot, so page 2 re-shows page 1's last row.
    A keyset cursor seeks strictly past the previous page's last row, so it is immune.
    """
    seeded = [_make_attack_result(f"conv-{i}", ts_offset=i, updated_at_offset=i) for i in range(6)]
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=seeded))

    page1 = await sqlite_instance.get_attack_results_async(limit=3)
    assert [r.conversation_id for r in page1] == ["conv-5", "conv-4", "conv-3"]

    # A concurrent attack finishes between page loads and sorts to the very top.
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[_make_attack_result("conv-new", ts_offset=999, updated_at_offset=999)]
        )
    )

    page2 = await sqlite_instance.get_attack_results_async(limit=3, after=_after(page1))
    page2_ids = [r.conversation_id for r in page2]

    # The pre-existing rows below the anchor are returned exactly once, in order, with no
    # duplicate of the page-1 boundary ("conv-3") and no skipped row.
    assert page2_ids == ["conv-2", "conv-1", "conv-0"]
    assert {p.conversation_id for p in page1}.isdisjoint(page2_ids)
    # The newly inserted top row sorts above the anchor, so it is correctly not shown on page 2.
    assert "conv-new" not in page2_ids


async def test_get_attack_results_keyset_pagination_stable_under_delete(sqlite_instance: MemoryInterface):
    """Deleting an already-seen row between pages must not skip the next unseen row."""
    seeded = [_make_attack_result(f"conv-{i}", ts_offset=i, updated_at_offset=i) for i in range(6)]
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=seeded))

    page1 = await sqlite_instance.get_attack_results_async(limit=3)
    assert [r.conversation_id for r in page1] == ["conv-5", "conv-4", "conv-3"]

    # Delete a row that was already returned on page 1 (above the anchor). With an offset this
    # shifts the window and skips "conv-2"; the keyset anchor is unaffected.
    async with await sqlite_instance.get_session_async() as session:
        await session.execute(delete(AttackResultEntry).where(AttackResultEntry.conversation_id == "conv-4"))
        await session.commit()

    page2 = [r.conversation_id for r in (await sqlite_instance.get_attack_results_async(limit=3, after=_after(page1)))]
    assert page2 == ["conv-2", "conv-1", "conv-0"]


async def test_get_attack_results_keyset_paginates_empty_recency_tie_block(sqlite_instance: MemoryInterface):
    """Rows that all share an empty recency key still paginate disjoint and complete.

    Metadata-less rows all coalesce to recency "", so the seek must fall through to the
    timestamp and id tie-breaks. A recency-only seek would loop or skip within this block.
    """
    seeded = [_make_attack_result(f"conv-{i}", ts_offset=i) for i in range(9)]  # no updated_at/created_at
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=seeded))

    full = [r.conversation_id for r in (await sqlite_instance.get_attack_results_async(limit=100))]
    assert full == [f"conv-{i}" for i in range(8, -1, -1)]  # newest timestamp first

    paged = [r.conversation_id for r in (await _drain_keyset_async(sqlite_instance, page_size=4))]
    assert paged == full
    assert len(set(paged)) == 9


async def test_get_attack_results_keyset_paginates_recency_and_timestamp_ties(sqlite_instance: MemoryInterface):
    """With shared recency and timestamp, the seek falls through to the unique id tie-break."""
    ids = [f"00000000-0000-4000-8000-{i:012d}" for i in range(8)]
    seeded = [
        # All rows share updated_at and timestamp; only the id differs.
        _make_attack_result(f"conv-{i}", ts_offset=5, updated_at_offset=5, attack_result_id=ids[i])
        for i in range(8)
    ]
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=seeded))

    full = [r.attack_result_id for r in (await sqlite_instance.get_attack_results_async(limit=100))]
    paged = [r.attack_result_id for r in (await _drain_keyset_async(sqlite_instance, page_size=3))]
    assert paged == full
    assert len(set(paged)) == 8


async def test_attack_result_keyset_order_matches_sql_order(sqlite_instance: MemoryInterface):
    """The keyset anchor ordering (timestamp, id) reproduces the DB recency ordering."""
    seeded = [
        _make_attack_result("conv-a", ts_offset=1, created_at_offset=1),
        _make_attack_result("conv-b", ts_offset=2, created_at_offset=40),
        _make_attack_result("conv-c", ts_offset=3),
        _make_attack_result("conv-d", ts_offset=4),
    ]
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=seeded))

    sql_order = list(await sqlite_instance.get_attack_results_async(limit=100))
    python_order = sorted(
        (await sqlite_instance.get_attack_results_async()),
        key=lambda ar: (
            AttackResultKeysetCursor.from_attack_result(ar).timestamp,
            ar.attack_result_id,
        ),
        reverse=True,
    )
    assert [r.conversation_id for r in sql_order] == [r.conversation_id for r in python_order]


def test_attack_result_query_rejects_invalid_result_selection() -> None:
    with pytest.raises(ValueError, match="not a valid AttackResultSelection"):
        _AttackResultQuery(result_selection="invalid")


@pytest.mark.usefixtures("patch_central_database")
class TestAttackResultSelection:
    @pytest.mark.parametrize("limit", [None, 10])
    @pytest.mark.parametrize("newer_outcome", [AttackOutcome.SUCCESS, AttackOutcome.FAILURE])
    @pytest.mark.parametrize("outcome", [None, AttackOutcome.SUCCESS, AttackOutcome.FAILURE])
    async def test_all_results_keeps_distinct_ids_and_filters_each_outcome(
        self,
        *,
        sqlite_instance: MemoryInterface,
        limit: int | None,
        newer_outcome: AttackOutcome,
        outcome: AttackOutcome | None,
    ) -> None:
        older_outcome = AttackOutcome.FAILURE if newer_outcome is AttackOutcome.SUCCESS else AttackOutcome.SUCCESS
        seeded = [
            _make_attack_result("shared", outcome=older_outcome, ts_offset=1),
            _make_attack_result("shared", outcome=newer_outcome, ts_offset=2),
        ]
        await sqlite_instance.add_attack_results_to_memory_async(attack_results=seeded)

        results = await sqlite_instance.get_attack_results_async(
            result_selection=AttackResultSelection.ALL_RESULTS,
            outcome=outcome.value if outcome is not None else None,
            limit=limit,
        )

        expected_ids = {result.attack_result_id for result in seeded if outcome is None or result.outcome is outcome}
        assert {result.attack_result_id for result in results} == expected_ids
        assert len(results) == len(expected_ids)

    @pytest.mark.parametrize("limit", [None, 10])
    async def test_default_selection_preserves_latest_matching_result(
        self, *, sqlite_instance: MemoryInterface, limit: int | None
    ) -> None:
        older = _make_attack_result("shared", executed_turns=2, outcome=AttackOutcome.FAILURE, ts_offset=1)
        newer = _make_attack_result("shared", executed_turns=5, outcome=AttackOutcome.SUCCESS, ts_offset=2)
        await sqlite_instance.add_attack_results_to_memory_async(attack_results=[older, newer])

        default = await sqlite_instance.get_attack_results_async(limit=limit)
        explicit = await sqlite_instance.get_attack_results_async(
            result_selection=AttackResultSelection.LATEST_PER_CONVERSATION, limit=limit
        )
        failures = await sqlite_instance.get_attack_results_async(outcome=AttackOutcome.FAILURE.value, limit=limit)

        assert [result.attack_result_id for result in default] == [newer.attack_result_id]
        assert [result.attack_result_id for result in explicit] == [newer.attack_result_id]
        assert [result.attack_result_id for result in failures] == [older.attack_result_id]
        assert await sqlite_instance.get_attack_results_async(max_turns=2, limit=limit) == []

    @pytest.mark.parametrize("page_size", [1, 3, 4])
    async def test_all_results_keyset_pages_are_ordered_disjoint_and_complete(
        self, *, sqlite_instance: MemoryInterface, page_size: int
    ) -> None:
        seeded = [
            _make_attack_result(
                "shared",
                ts_offset=i % 3,
                updated_at_offset=100 - i,
                attack_result_id=f"00000000-0000-4000-8000-{i:012d}",
            )
            for i in range(9)
        ]
        await sqlite_instance.add_attack_results_to_memory_async(attack_results=seeded)
        expected = sorted(seeded, key=lambda result: (result.timestamp, result.attack_result_id), reverse=True)
        expected_ids = [result.attack_result_id for result in expected]

        paged = await _drain_keyset_async(
            sqlite_instance, page_size=page_size, result_selection=AttackResultSelection.ALL_RESULTS
        )
        first_page = await sqlite_instance.get_attack_results_async(
            result_selection=AttackResultSelection.ALL_RESULTS, limit=page_size
        )
        remaining = await sqlite_instance.get_attack_results_async(
            result_selection=AttackResultSelection.ALL_RESULTS, after=_after(first_page)
        )

        assert [result.attack_result_id for result in paged] == expected_ids
        assert len({result.attack_result_id for result in paged}) == len(seeded)
        assert [result.attack_result_id for result in remaining] == expected_ids[page_size:]

    @pytest.mark.parametrize("limit", [None, 10])
    @pytest.mark.parametrize(
        ("min_turns", "max_turns", "expected_turns"),
        [
            (0, 0, {0}),
            (2, None, {2, 5, 8}),
            (None, 5, {0, 2, 5}),
            (2, 5, {2, 5}),
            (5, 5, {5}),
            (8, 8, {8}),
            (9, None, set()),
        ],
    )
    async def test_all_results_applies_inclusive_turn_bounds_to_each_id(
        self,
        *,
        sqlite_instance: MemoryInterface,
        limit: int | None,
        min_turns: int | None,
        max_turns: int | None,
        expected_turns: set[int],
    ) -> None:
        seeded = [_make_attack_result("shared", executed_turns=turns, ts_offset=turns) for turns in [0, 2, 5, 8]]
        await sqlite_instance.add_attack_results_to_memory_async(attack_results=seeded)

        results = await sqlite_instance.get_attack_results_async(
            result_selection=AttackResultSelection.ALL_RESULTS,
            min_turns=min_turns,
            max_turns=max_turns,
            limit=limit,
        )

        assert {result.executed_turns for result in results} == expected_turns
        assert len(results) == len(expected_turns)

    @pytest.mark.parametrize("lookup", ["attack_result_ids", "objective_sha256", "both"])
    async def test_all_results_batched_lookups_do_not_repeat_result_ids(
        self, *, sqlite_instance: MemoryInterface, lookup: str
    ) -> None:
        selected = [
            _make_attack_result("shared", outcome=AttackOutcome.FAILURE, ts_offset=1),
            _make_attack_result("shared", outcome=AttackOutcome.SUCCESS, ts_offset=2),
            _make_attack_result("other", ts_offset=3),
        ]
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[*selected, _make_attack_result("excluded", ts_offset=4)]
        )
        repeated_ids = [result.attack_result_id for result in selected] * 2
        repeated_hashes = [to_sha256(result.objective) for result in selected] * 2
        with (
            patch.object(sqlite_instance, "_MAX_BIND_VARS", 2),
            patch.object(
                sqlite_instance, "_execute_batched_query", wraps=sqlite_instance._execute_batched_query
            ) as batched_query,
        ):
            results = await sqlite_instance.get_attack_results_async(
                result_selection=AttackResultSelection.ALL_RESULTS,
                attack_result_ids=repeated_ids if lookup in {"attack_result_ids", "both"} else None,
                objective_sha256=repeated_hashes if lookup in {"objective_sha256", "both"} else None,
            )

        batched_query.assert_called_once()
        assert {result.attack_result_id for result in results} == {result.attack_result_id for result in selected}
        assert len(results) == len(selected)

    @pytest.mark.parametrize("limit", [None, 10])
    async def test_all_results_bypasses_conversation_deduplication(
        self, *, sqlite_instance: MemoryInterface, limit: int | None
    ) -> None:
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[_make_attack_result("shared", ts_offset=1), _make_attack_result("shared", ts_offset=2)]
        )
        with (
            patch.object(
                sqlite_instance, "_dedup_attack_entries", wraps=sqlite_instance._dedup_attack_entries
            ) as python_dedup,
            patch.object(
                sqlite_instance,
                "_attack_results_not_superseded_condition",
                wraps=sqlite_instance._attack_results_not_superseded_condition,
            ) as sql_dedup,
            patch.object(sqlite_instance, "_query_entries", wraps=sqlite_instance._query_entries) as query_entries,
        ):
            results = await sqlite_instance.get_attack_results_async(
                result_selection=AttackResultSelection.ALL_RESULTS, limit=limit
            )

        python_dedup.assert_not_called()
        sql_dedup.assert_not_called()
        assert len(results) == 2
        conditions = query_entries.call_args.kwargs["conditions"]
        statement = select(AttackResultEntry.id)
        if conditions is not None:
            statement = statement.where(conditions)
        sql = str(statement.compile(dialect=mssql.dialect())).upper()
        assert "NOT (EXISTS" not in sql
        assert "ROW_NUMBER" not in sql
        assert "PARTITION BY" not in sql

    @pytest.mark.parametrize("limit", [None, 10])
    async def test_default_selection_keeps_results_with_no_conversation(
        self, *, sqlite_instance: MemoryInterface, limit: int | None
    ) -> None:
        # SequentialAttack envelopes have no conversation, so they persist
        # with conversation_id="". Empty means no conversation, not a shared
        # conversation, so distinct envelopes must not supersede each other.
        envelopes = [_make_attack_result("", ts_offset=1), _make_attack_result("", ts_offset=2)]
        await sqlite_instance.add_attack_results_to_memory_async(attack_results=envelopes)

        results = await sqlite_instance.get_attack_results_async(limit=limit)

        assert {result.attack_result_id for result in results} == {envelope.attack_result_id for envelope in envelopes}
        assert len(results) == 2

    @pytest.mark.parametrize("limit", [None, 10])
    async def test_default_selection_still_deduplicates_real_conversations_alongside_envelopes(
        self, *, sqlite_instance: MemoryInterface, limit: int | None
    ) -> None:
        envelopes = [_make_attack_result("", ts_offset=1), _make_attack_result("", ts_offset=2)]
        older_shared = _make_attack_result("shared", ts_offset=3)
        newer_shared = _make_attack_result("shared", ts_offset=4)
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[*envelopes, older_shared, newer_shared]
        )

        results = await sqlite_instance.get_attack_results_async(limit=limit)

        assert {result.attack_result_id for result in results} == {
            envelopes[0].attack_result_id,
            envelopes[1].attack_result_id,
            newer_shared.attack_result_id,
        }
        assert len(results) == 3

    def test_not_superseded_condition_exempts_empty_conversation_in_mssql_dialect(
        self, *, sqlite_instance: MemoryInterface
    ) -> None:
        condition = sqlite_instance._attack_results_not_superseded_condition(conditions=[])
        statement = select(AttackResultEntry.id).where(condition)
        sql = str(statement.compile(dialect=mssql.dialect(), compile_kwargs={"literal_binds": True}))
        assert "!= ''" in sql

    async def test_explicit_id_lookup_keeps_results_with_no_conversation(
        self, *, sqlite_instance: MemoryInterface
    ) -> None:
        envelopes = [_make_attack_result("", ts_offset=1), _make_attack_result("", ts_offset=2)]
        await sqlite_instance.add_attack_results_to_memory_async(attack_results=envelopes)

        results = await sqlite_instance.get_attack_results_async(
            attack_result_ids=[envelope.attack_result_id for envelope in envelopes]
        )

        assert {result.attack_result_id for result in results} == {envelope.attack_result_id for envelope in envelopes}
        assert len(results) == 2

    async def test_all_results_updates_existing_id_without_adding_a_row(
        self, *, sqlite_instance: MemoryInterface
    ) -> None:
        older = _make_attack_result("shared", outcome=AttackOutcome.FAILURE, ts_offset=1)
        newer = _make_attack_result("shared", outcome=AttackOutcome.SUCCESS, ts_offset=2)
        await sqlite_instance.add_attack_results_to_memory_async(attack_results=[older, newer])

        for turns in [2, 3]:
            assert await sqlite_instance.update_attack_result_by_id_async(
                attack_result_id=older.attack_result_id,
                update_fields={"executed_turns": turns, "outcome": AttackOutcome.SUCCESS.value},
            )

        results = await sqlite_instance.get_attack_results_async(result_selection=AttackResultSelection.ALL_RESULTS)
        by_id = {result.attack_result_id: result for result in results}
        assert len(results) == 2
        assert set(by_id) == {older.attack_result_id, newer.attack_result_id}
        assert by_id[older.attack_result_id].executed_turns == 3
        assert by_id[older.attack_result_id].outcome is AttackOutcome.SUCCESS
        assert by_id[newer.attack_result_id].executed_turns == newer.executed_turns
        lookup = await sqlite_instance.get_attack_results_async(attack_result_ids=[older.attack_result_id])
        assert len(lookup) == 1
        assert lookup[0].attack_result_id == older.attack_result_id
        assert lookup[0].executed_turns == 3
