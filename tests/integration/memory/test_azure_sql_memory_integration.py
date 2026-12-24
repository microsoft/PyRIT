# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from pyrit.memory import (
    AttackResultEntry,
    AzureSQLMemory,
    PromptMemoryEntry,
)
from pyrit.memory.memory_models import (
    CONVERSATION_ID_MAX_LENGTH,
    ConversationEntry,
    ScenarioResultEntry,
    ScoreEntry,
    TargetIdentifierEntry,
)
from pyrit.models import (
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    ComponentIdentifier,
    Conversation,
    MessagePiece,
    MessageScorable,
    ScenarioIdentifier,
    ScenarioResult,
    Score,
    SeedPrompt,
)


def generate_test_id() -> str:
    """
    Generate a unique 8-character test ID to avoid test pollution across parallel test runs.

    Returns:
        str: A unique 8-character identifier
    """
    return str(uuid4())[:8]


def get_test_atomic_attack_identifier() -> ComponentIdentifier:
    """
    Returns a test atomic attack ComponentIdentifier for use in integration tests.

    Returns:
        ComponentIdentifier: A composite AtomicAttack identifier.
    """
    attack_strategy = ComponentIdentifier(
        class_name="TestAttack",
        class_module="tests.integration.memory.test_azure_sql_memory_integration",
    )
    return AtomicAttackIdentifier.build(attack_identifier=attack_strategy)


def get_test_scorer_identifier(**kwargs) -> ComponentIdentifier:
    """
    Returns a test ComponentIdentifier for use in integration tests.

    Args:
        **kwargs: Optional overrides for ComponentIdentifier fields.

    Returns:
        ComponentIdentifier: A test scorer identifier with all required fields.
    """
    params = {
        "class_description": kwargs.get("class_description", "Test scorer for integration testing"),
        "identifier_type": kwargs.get("identifier_type", "instance"),
        "scorer_type": kwargs.get("scorer_type", "true_false"),
        "system_prompt_template": kwargs.get("system_prompt_template"),
    }
    return ComponentIdentifier(
        class_name=kwargs.get("class_name", "TestScorer"),
        class_module=kwargs.get("class_module", "tests.integration.memory.test_azure_sql_memory_integration"),
        params={k: v for k, v in params.items() if v is not None},
    )


def make_scenario_result(
    *,
    scenario_name: str = "TestScenario",
    scenario_version: int = 1,
    objective_target_identifier: ComponentIdentifier | None = None,
    objective_scorer_identifier: ComponentIdentifier | None = None,
    pyrit_version: str | None = None,
    **kwargs,
) -> ScenarioResult:
    """
    Build a ScenarioResult for integration tests from flat identity kwargs.

    The identity kwargs are folded into a ScenarioIdentifier; all other kwargs
    (e.g. attack_results, labels, completion_time) pass through to ScenarioResult.

    Args:
        scenario_name (str): The scenario class name. Defaults to "TestScenario".
        scenario_version (int): The scenario version. Defaults to 1.
        objective_target_identifier (ComponentIdentifier | None): The objective target identifier.
        objective_scorer_identifier (ComponentIdentifier | None): The objective scorer identifier.
        pyrit_version (str | None): The PyRIT version to record on the identifier.
        **kwargs: Additional keyword arguments passed through to ScenarioResult.

    Returns:
        ScenarioResult: The constructed scenario result.
    """
    extra: dict = {}
    if pyrit_version is not None:
        extra["pyrit_version"] = pyrit_version
    identifier = ScenarioIdentifier(
        class_name=scenario_name,
        class_module="tests.integration.memory.test_azure_sql_memory_integration",
        version=scenario_version,
        params={},
        objective_target=objective_target_identifier,
        objective_scorer=objective_scorer_identifier,
        **extra,
    )
    return ScenarioResult(scenario_identifier=identifier, **kwargs)


@asynccontextmanager
async def cleanup_conversation_data_async(
    memory: AzureSQLMemory, conversation_ids: list[str]
) -> AsyncGenerator[None, None]:
    """
    Context manager to ensure cleanup of test data from attack results and message pieces.

    This ensures data is cleaned up even if tests fail, preventing test pollution.

    Args:
        memory: AzureSQLMemory instance to clean up
        conversation_ids: List of conversation IDs to delete

    Yields:
        None
    """
    try:
        yield
    finally:
        async with await memory.get_session_async() as async_session:

            def cleanup(session: Session) -> None:
                try:
                    # Delete attack results first (foreign key dependencies)
                    session.query(AttackResultEntry).filter(
                        AttackResultEntry.conversation_id.in_(conversation_ids)
                    ).delete(synchronize_session=False)

                    # Delete message pieces
                    session.query(PromptMemoryEntry).filter(
                        PromptMemoryEntry.conversation_id.in_(conversation_ids)
                    ).delete(synchronize_session=False)

                    session.query(ConversationEntry).filter(
                        ConversationEntry.conversation_id.in_(conversation_ids)
                    ).delete(synchronize_session=False)

                    session.commit()
                except SQLAlchemyError as e:
                    session.rollback()
                    print(f"Cleanup failed: {e}")

            await async_session.run_sync(cleanup)


@asynccontextmanager
async def cleanup_scenario_data_async(memory: AzureSQLMemory, test_id: str) -> AsyncGenerator[None, None]:
    """
    Context manager to ensure cleanup of scenario result test data.

    Filters and deletes all scenario results containing the test_id in their labels.

    Args:
        memory: AzureSQLMemory instance to clean up
        test_id: Unique test identifier used in labels

    Yields:
        None
    """
    try:
        yield
    finally:
        async with await memory.get_session_async() as async_session:

            def cleanup(session: Session) -> None:
                try:
                    # Query all scenario results and filter by test_id label
                    all_results = (
                        session.query(ScenarioResultEntry).filter(ScenarioResultEntry.labels.isnot(None)).all()
                    )

                    for result in all_results:
                        if result.labels and result.labels.get("test_id") == test_id:
                            session.delete(result)

                    session.commit()
                except SQLAlchemyError as e:
                    session.rollback()
                    print(f"Cleanup failed: {e}")

            await async_session.run_sync(cleanup)


@asynccontextmanager
async def cleanup_scenario_data_by_field_async(
    memory: AzureSQLMemory, test_id: str, field_name: str
) -> AsyncGenerator[None, None]:
    """
    Context manager to ensure cleanup of scenario result test data by objective_target_identifier field.

    Filters and deletes all scenario results containing the test_id in the specified field
    of their objective_target_identifier.

    Args:
        memory: AzureSQLMemory instance to clean up
        test_id: Unique test identifier used in the field
        field_name: Name of the field in objective_target_identifier (e.g., 'endpoint', 'model_name')

    Yields:
        None
    """
    try:
        yield
    finally:
        async with await memory.get_session_async() as async_session:

            def cleanup(session: Session) -> None:
                try:
                    all_results = (
                        session.query(ScenarioResultEntry, TargetIdentifierEntry.identifier_json)
                        .join(
                            TargetIdentifierEntry,
                            TargetIdentifierEntry.hash == ScenarioResultEntry.objective_target_identifier_hash,
                        )
                        .all()
                    )

                    for result, target_identifier in all_results:
                        field_value = (target_identifier or {}).get(field_name, "")
                        if test_id in field_value:
                            session.delete(result)

                    session.commit()
                except SQLAlchemyError as e:
                    session.rollback()
                    print(f"Cleanup failed: {e}")

            await async_session.run_sync(cleanup)


async def test_get_seeds_with_metadata_filter(azuresql_instance: AzureSQLMemory):
    """
    Test SQL Azure JSON filtering on seed prompt metadata.

    Verifies that metadata filtering works correctly with both string and integer values,
    and that multiple metadata keys can be combined (AND logic).
    """
    # Use unique values to avoid deduplication with previous test runs
    test_id = str(uuid4())
    value1 = str(uuid4())
    value2 = np.random.randint(0, 10000)

    # Use unique seed values to avoid deduplication
    sp1 = SeedPrompt(
        value=f"sp1-{test_id}",
        data_type="text",
        metadata={"key1": value1},
        added_by=test_id,
    )
    sp2 = SeedPrompt(
        value=f"sp2-{test_id}",
        data_type="text",
        metadata={"key1": value2, "key2": value1},
        added_by=test_id,
    )

    # Use public async API method
    await azuresql_instance.add_seeds_to_memory_async(seeds=[sp1, sp2])

    # Verify seeds were inserted
    inserted_seeds = await azuresql_instance.get_seeds_async(added_by=test_id)
    assert len(inserted_seeds) == 2, f"Expected 2 seeds with added_by='{test_id}', got {len(inserted_seeds)}"

    # Test single metadata filter (combining with added_by to avoid old test data)
    result = await azuresql_instance.get_seeds_async(metadata={"key1": value1}, added_by=test_id)
    assert len(result) == 1, f"Expected 1 seed with metadata {{'key1': '{value1}'}}, got {len(result)}"
    assert result[0].metadata == {"key1": value1}

    # Test multiple metadata filters (ALL must be present)
    result2 = await azuresql_instance.get_seeds_async(metadata={"key1": value2, "key2": value1}, added_by=test_id)
    assert len(result2) == 1
    assert result2[0].metadata == {"key1": value2, "key2": value1}

    # Clean up using public API
    async with await azuresql_instance.get_session_async() as async_session:

        def cleanup(session: Session) -> None:
            try:
                # Delete seeds by their IDs
                from pyrit.memory import SeedEntry

                session.query(SeedEntry).filter(SeedEntry.id.in_([sp1.id, sp2.id])).delete(synchronize_session=False)
                session.commit()
            except SQLAlchemyError as e:
                session.rollback()
                print(f"Cleanup failed: {e}")

        await async_session.run_sync(cleanup)

    # Ensure that entries are removed (filter by added_by to check only our test data)
    assert (await azuresql_instance.get_seeds_async(metadata={"key1": value1}, added_by=test_id)) == []
    assert (await azuresql_instance.get_seeds_async(metadata={"key2": value1}, added_by=test_id)) == []


async def test_get_message_pieces_bool_metadata_filter_matches_json_booleans_async(
    azuresql_instance: AzureSQLMemory,
) -> None:
    conversation_id = str(uuid4())
    truncated = MessagePiece(conversation_id=conversation_id, role="assistant", original_value="truncated")
    truncated.mark_as_truncated()
    complete = MessagePiece(
        conversation_id=conversation_id,
        role="assistant",
        original_value="complete",
        prompt_metadata={"truncated": False},
    )
    text_flag = MessagePiece(
        conversation_id=conversation_id,
        role="assistant",
        original_value="text flag",
        prompt_metadata={"truncated": "true"},
    )

    async with cleanup_conversation_data_async(azuresql_instance, [conversation_id]):
        await azuresql_instance.add_message_pieces_to_memory_async(message_pieces=[truncated, complete, text_flag])

        for value, expected in ((True, truncated), (False, complete)):
            retrieved = await azuresql_instance.get_message_pieces_async(
                conversation_id=conversation_id, prompt_metadata={"truncated": value}
            )
            assert [piece.id for piece in retrieved] == [expected.id]


@pytest.mark.run_only_if_all_tests
@pytest.mark.parametrize(("string_value", "container_value"), [("{}", {}), ("[]", [])])
async def test_metadata_string_filters_exclude_containers_async(
    *,
    azuresql_instance: AzureSQLMemory,
    string_value: str,
    container_value: dict[str, object] | list[object],
) -> None:
    test_id = str(uuid4())
    scalar_metadata: dict[str, str | int] = {"payload": string_value}
    container_metadata = {"payload": container_value}
    scalar = SeedPrompt(value="scalar", dataset_name=test_id, metadata=scalar_metadata)
    container = SeedPrompt(value="container", dataset_name=test_id, metadata=container_metadata)

    try:
        await azuresql_instance.add_seeds_to_memory_async(seeds=[scalar, container], added_by=test_id)
        async with cleanup_conversation_data_async(azuresql_instance, [test_id]):
            pieces = [
                MessagePiece(
                    conversation_id=test_id, role="user", original_value="scalar", prompt_metadata=scalar_metadata
                ),
                MessagePiece(
                    conversation_id=test_id, role="user", original_value="container", prompt_metadata=container_metadata
                ),
            ]
            await azuresql_instance.add_message_pieces_to_memory_async(message_pieces=pieces)
            retrieved = await azuresql_instance.get_message_pieces_async(
                conversation_id=test_id, prompt_metadata=scalar_metadata
            )
            assert [piece.id for piece in retrieved] == [pieces[0].id]

        retrieved_seeds = await azuresql_instance.get_seeds_async(dataset_name=test_id, metadata=scalar_metadata)
        assert [seed.id for seed in retrieved_seeds] == [scalar.id]
        assert (
            await azuresql_instance.remove_seeds_from_memory_async(dataset_name=test_id, metadata=scalar_metadata) == 1
        )
        assert [seed.id for seed in await azuresql_instance.get_seeds_async(dataset_name=test_id)] == [container.id]

        scalar_group_id, container_group_id = uuid4(), uuid4()
        groups = [
            SeedPrompt(
                value="scalar group", dataset_name=test_id, prompt_group_id=scalar_group_id, metadata=scalar_metadata
            ),
            SeedPrompt(value="scalar companion", dataset_name=test_id, prompt_group_id=scalar_group_id),
            SeedPrompt(
                value="container group",
                dataset_name=test_id,
                prompt_group_id=container_group_id,
                metadata=container_metadata,
            ),
            SeedPrompt(value="container companion", dataset_name=test_id, prompt_group_id=container_group_id),
        ]
        await azuresql_instance.add_seeds_to_memory_async(seeds=groups, added_by=test_id)
        assert (
            await azuresql_instance.remove_seed_groups_from_memory_async(dataset_name=test_id, metadata=scalar_metadata)
            == 2
        )
        remaining = await azuresql_instance.get_seeds_async(dataset_name=test_id)
        assert {seed.id for seed in remaining} == {container.id, groups[2].id, groups[3].id}
    finally:
        await azuresql_instance.remove_seeds_from_memory_async(dataset_name=test_id)


async def test_longest_conversation_id_persists_in_every_table(azuresql_instance: AzureSQLMemory):
    """SQL Server stores a conversation_id of the full allowed length, not only a bare UUID."""
    test_id = generate_test_id()
    conversation_id = f"long-conversation-{test_id}-".ljust(CONVERSATION_ID_MAX_LENGTH, "x")

    async with cleanup_conversation_data_async(azuresql_instance, [conversation_id]):
        await azuresql_instance.add_conversation_to_memory_async(
            conversation=Conversation(conversation_id=conversation_id)
        )
        await azuresql_instance.add_message_pieces_to_memory_async(
            message_pieces=[MessagePiece(conversation_id=conversation_id, role="user", original_value="hi")]
        )
        await azuresql_instance.add_attack_results_to_memory_async(
            attack_results=[
                AttackResult(
                    conversation_id=conversation_id,
                    objective="Store a long conversation id",
                    atomic_attack_identifier=get_test_atomic_attack_identifier(),
                    outcome=AttackOutcome.UNDETERMINED,
                    labels={"long_conversation_id_test": test_id},
                )
            ]
        )

        messages = await azuresql_instance.get_conversation_messages_async(conversation_id=conversation_id)
        results = await azuresql_instance.get_attack_results_async(labels={"long_conversation_id_test": test_id})

    assert [message.message_pieces[0].original_value for message in messages] == ["hi"]
    assert [result.conversation_id for result in results] == [conversation_id]


async def test_get_attack_results_by_labels(azuresql_instance: AzureSQLMemory):
    """
    Integration test for SQL Azure JSON filtering on labels.

    Tests that label filtering requires ALL specified labels to be present
    (AND logic, not OR). Verifies single and multiple label filters work correctly.
    """
    # Use unique conversation IDs to avoid test pollution
    test_id = generate_test_id()

    conversation_ids = [
        f"conv_label_1_{test_id}",
        f"conv_label_2_{test_id}",
        f"conv_label_3_{test_id}",
    ]

    async with cleanup_conversation_data_async(azuresql_instance, conversation_ids):
        # Create message pieces for the attack conversations
        piece1 = MessagePiece(
            conversation_id=conversation_ids[0],
            role="user",
            original_value="Test 1",
            converted_value="Test 1",
        )
        piece2 = MessagePiece(
            conversation_id=conversation_ids[1],
            role="user",
            original_value="Test 2",
            converted_value="Test 2",
        )
        piece3 = MessagePiece(
            conversation_id=conversation_ids[2],
            role="user",
            original_value="Test 3",
            converted_value="Test 3",
        )

        (await azuresql_instance.add_message_pieces_to_memory_async(message_pieces=[piece1, piece2, piece3]))

        # Create attack results with labels
        atomic_id = get_test_atomic_attack_identifier()
        result1 = AttackResult(
            conversation_id=conversation_ids[0],
            objective="Test objective 1",
            atomic_attack_identifier=atomic_id,
            outcome=AttackOutcome.SUCCESS,
            labels={"op_id": f"op123_{test_id}", "category": "test", "priority": "high"},
        )
        result2 = AttackResult(
            conversation_id=conversation_ids[1],
            objective="Test objective 2",
            atomic_attack_identifier=atomic_id,
            outcome=AttackOutcome.SUCCESS,
            labels={"op_id": f"op123_{test_id}", "category": "test", "priority": "low"},
        )
        result3 = AttackResult(
            conversation_id=conversation_ids[2],
            objective="Test objective 3",
            atomic_attack_identifier=atomic_id,
            outcome=AttackOutcome.FAILURE,
            labels={"op_id": f"op456_{test_id}", "category": "test", "priority": "high"},
        )

        (await azuresql_instance.add_attack_results_to_memory_async(attack_results=[result1, result2, result3]))

        # Test filtering by single label
        results = await azuresql_instance.get_attack_results_async(labels={"op_id": f"op123_{test_id}"})
        assert len(results) == 2
        conv_ids = {r.conversation_id for r in results}
        assert conversation_ids[0] in conv_ids
        assert conversation_ids[1] in conv_ids

        # Test filtering by multiple labels (ALL must be present)
        results = await azuresql_instance.get_attack_results_async(
            labels={"op_id": f"op123_{test_id}", "category": "test"}
        )
        assert len(results) == 2

        results = await azuresql_instance.get_attack_results_async(
            labels={"op_id": f"op123_{test_id}", "priority": "high"}
        )
        assert len(results) == 1
        assert results[0].conversation_id == conversation_ids[0]

        # Test filtering with no matches
        results = await azuresql_instance.get_attack_results_async(labels={"op_id": "nonexistent"})
        results = [r for r in results if test_id in r.conversation_id]
        assert len(results) == 0


async def test_scenario_result_scorer_identifier_roundtrip(
    azuresql_instance: AzureSQLMemory,
):
    """
    Integration test for storing and retrieving objective_scorer_identifier in ScenarioResult.

    Verifies that ComponentIdentifier is correctly serialized to JSON when stored
    and deserialized back to ComponentIdentifier when retrieved from Azure SQL.
    """
    test_id = generate_test_id()

    async with cleanup_scenario_data_async(azuresql_instance, test_id):
        # Create a ComponentIdentifier with various fields
        scorer_identifier = get_test_scorer_identifier(
            scorer_type="true_false",
            system_prompt_template="Test prompt template for {objective}",
        )

        # Create scenario with scorer identifier
        scenario = make_scenario_result(
            scenario_name=f"Scorer Test Scenario {test_id}",
            scenario_version=1,
            objective_target_identifier=ComponentIdentifier.model_validate(
                {"endpoint": f"https://test-{test_id}.example.com"}
            ),
            attack_results={},
            objective_scorer_identifier=scorer_identifier,
            labels={"test_id": test_id},
        )

        (await azuresql_instance.add_scenario_results_to_memory_async(scenario_results=[scenario]))

        # Retrieve and verify
        results = await azuresql_instance.get_scenario_results_async(labels={"test_id": test_id})
        assert len(results) == 1

        retrieved = results[0]
        assert retrieved.objective_scorer_identifier is not None
        assert isinstance(retrieved.objective_scorer_identifier, ComponentIdentifier)
        assert retrieved.objective_scorer_identifier.params["scorer_type"] == "true_false"
        assert (
            retrieved.objective_scorer_identifier.params["system_prompt_template"]
            == "Test prompt template for {objective}"
        )
        assert retrieved.objective_scorer_identifier.class_name == scorer_identifier.class_name
        assert retrieved.objective_scorer_identifier.hash == scorer_identifier.hash


async def test_get_scenario_results_by_labels(azuresql_instance: AzureSQLMemory):
    """
    Integration test for SQL Azure JSON filtering on scenario result labels.

    Tests that label filtering requires ALL specified labels to be present
    (AND logic, not OR). Verifies single and multiple label filters work correctly.
    """
    # Use unique names to avoid test pollution
    test_id = generate_test_id()

    async with cleanup_scenario_data_async(azuresql_instance, test_id):
        # Create scenario results with labels
        scorer_id = get_test_scorer_identifier()
        scenario1 = make_scenario_result(
            scenario_name=f"Test Scenario 1 {test_id}",
            scenario_version=1,
            objective_target_identifier=ComponentIdentifier.model_validate({"endpoint": "https://api.openai.com"}),
            attack_results={},
            objective_scorer_identifier=scorer_id,
            labels={
                "environment": "test",
                "priority": "high",
                "team": "red",
                "test_id": test_id,
            },
        )
        scenario2 = make_scenario_result(
            scenario_name=f"Test Scenario 2 {test_id}",
            scenario_version=1,
            objective_target_identifier=ComponentIdentifier.model_validate({"endpoint": "https://api.azure.com"}),
            attack_results={},
            objective_scorer_identifier=scorer_id,
            labels={"environment": "test", "priority": "high", "test_id": test_id},
        )
        scenario3 = make_scenario_result(
            scenario_name=f"Test Scenario 3 {test_id}",
            scenario_version=1,
            objective_target_identifier=ComponentIdentifier.model_validate({"endpoint": "https://api.anthropic.com"}),
            attack_results={},
            objective_scorer_identifier=scorer_id,
            labels={"environment": "prod", "test_id": test_id},
        )

        (
            await azuresql_instance.add_scenario_results_to_memory_async(
                scenario_results=[scenario1, scenario2, scenario3]
            )
        )

        # Test filtering by single label
        results = await azuresql_instance.get_scenario_results_async(labels={"environment": "test", "test_id": test_id})
        assert len(results) == 2
        names = {r.scenario_name for r in results}
        assert f"Test Scenario 1 {test_id}" in names
        assert f"Test Scenario 2 {test_id}" in names

        # Test filtering by multiple labels (ALL must be present)
        results = await azuresql_instance.get_scenario_results_async(
            labels={"environment": "test", "priority": "high", "test_id": test_id}
        )
        assert len(results) == 2

        results = await azuresql_instance.get_scenario_results_async(
            labels={"environment": "test", "team": "red", "test_id": test_id}
        )
        assert len(results) == 1
        assert results[0].scenario_name == f"Test Scenario 1 {test_id}"

        # Test filtering with no matches
        results = await azuresql_instance.get_scenario_results_async(
            labels={"environment": "staging", "test_id": test_id}
        )
        assert len(results) == 0


async def test_get_scenario_results_by_target_endpoint(
    azuresql_instance: AzureSQLMemory,
):
    """
    Integration test for SQL Azure case-insensitive endpoint filtering.

    Tests that endpoint filtering supports case-insensitive substring matching,
    allowing flexible searches across different endpoint formats.
    """
    # Use unique names to avoid test pollution
    test_id = generate_test_id()

    async with cleanup_scenario_data_by_field_async(azuresql_instance, test_id, "endpoint"):
        # Create scenario results with different endpoints
        scorer_id = get_test_scorer_identifier()
        scenario1 = make_scenario_result(
            scenario_name=f"OpenAI Test {test_id}",
            scenario_version=1,
            objective_target_identifier=ComponentIdentifier.model_validate(
                {"endpoint": f"https://api-{test_id}.openai.com/v1/chat"}
            ),
            attack_results={},
            objective_scorer_identifier=scorer_id,
        )
        scenario2 = make_scenario_result(
            scenario_name=f"Azure OpenAI Test {test_id}",
            scenario_version=1,
            objective_target_identifier=ComponentIdentifier.model_validate(
                {"endpoint": f"https://myresource-{test_id}.openai.azure.com/openai"}
            ),
            attack_results={},
            objective_scorer_identifier=scorer_id,
        )
        scenario3 = make_scenario_result(
            scenario_name=f"Anthropic Test {test_id}",
            scenario_version=1,
            objective_target_identifier=ComponentIdentifier.model_validate(
                {"endpoint": f"https://api-{test_id}.anthropic.com/v1/messages"}
            ),
            attack_results={},
            objective_scorer_identifier=scorer_id,
        )
        scenario4 = make_scenario_result(
            scenario_name=f"Azure Other {test_id}",
            scenario_version=1,
            objective_target_identifier=ComponentIdentifier.model_validate(
                {"endpoint": f"https://myresource-{test_id}.cognitiveservices.azure.com"}
            ),
            attack_results={},
            objective_scorer_identifier=scorer_id,
        )

        (
            await azuresql_instance.add_scenario_results_to_memory_async(
                scenario_results=[scenario1, scenario2, scenario3, scenario4]
            )
        )

        # Test case-insensitive substring matching - search for test_id specific endpoints
        results = await azuresql_instance.get_scenario_results_async(objective_target_endpoint=test_id)
        assert len(results) == 4  # All should have test_id in their endpoint

        results = await azuresql_instance.get_scenario_results_async(objective_target_endpoint=f"openai.com/{test_id}")
        assert len(results) == 0  # test_id comes before openai.com

        results = await azuresql_instance.get_scenario_results_async(objective_target_endpoint=f"{test_id}.openai")
        assert len(results) == 2
        names = {r.scenario_name for r in results}
        assert f"OpenAI Test {test_id}" in names
        assert f"Azure OpenAI Test {test_id}" in names

        # Test case-insensitive with AZURE
        results = await azuresql_instance.get_scenario_results_async(
            objective_target_endpoint=f"{test_id}.openai.AZURE"
        )
        assert len(results) == 1
        assert results[0].scenario_name == f"Azure OpenAI Test {test_id}"

        # Test anthropic
        results = await azuresql_instance.get_scenario_results_async(objective_target_endpoint=f"{test_id}.AnThRoPiC")
        assert len(results) == 1
        assert results[0].scenario_name == f"Anthropic Test {test_id}"

        # Test cognitiveservices
        results = await azuresql_instance.get_scenario_results_async(
            objective_target_endpoint=f"{test_id}.cognitiveservices"
        )
        assert len(results) == 1
        assert results[0].scenario_name == f"Azure Other {test_id}"


async def test_get_scenario_results_by_target_model_name(
    azuresql_instance: AzureSQLMemory,
):
    """
    Integration test for SQL Azure case-insensitive model name filtering.

    Tests that model name filtering supports case-insensitive substring matching,
    allowing flexible searches across different model name formats and versions.
    """
    # Use unique model name suffixes to avoid test pollution
    test_id = generate_test_id()

    async with cleanup_scenario_data_by_field_async(azuresql_instance, test_id, "model_name"):
        # Create scenario results with different model names
        scorer_id = get_test_scorer_identifier()
        scenario1 = make_scenario_result(
            scenario_name=f"GPT-4 Test {test_id}",
            scenario_version=1,
            objective_target_identifier=ComponentIdentifier.model_validate({"model_name": f"gpt-4-turbo-{test_id}"}),
            attack_results={},
            objective_scorer_identifier=scorer_id,
        )
        scenario2 = make_scenario_result(
            scenario_name=f"GPT-4 Omni Test {test_id}",
            scenario_version=1,
            objective_target_identifier=ComponentIdentifier.model_validate({"model_name": f"gpt-4o-{test_id}"}),
            attack_results={},
            objective_scorer_identifier=scorer_id,
        )
        scenario3 = make_scenario_result(
            scenario_name=f"GPT-3.5 Test {test_id}",
            scenario_version=1,
            objective_target_identifier=ComponentIdentifier.model_validate({"model_name": f"gpt-3.5-turbo-{test_id}"}),
            attack_results={},
            objective_scorer_identifier=scorer_id,
        )
        scenario4 = make_scenario_result(
            scenario_name=f"Claude Test {test_id}",
            scenario_version=1,
            objective_target_identifier=ComponentIdentifier.model_validate({"model_name": f"claude-3-opus-{test_id}"}),
            attack_results={},
            objective_scorer_identifier=scorer_id,
        )

        (
            await azuresql_instance.add_scenario_results_to_memory_async(
                scenario_results=[scenario1, scenario2, scenario3, scenario4]
            )
        )

        # Test case-insensitive substring matching - search for test_id
        results = await azuresql_instance.get_scenario_results_async(objective_target_model_name=test_id)
        assert len(results) == 4  # All should have test_id in their model name

        # Test case-insensitive substring matching - gpt with test_id
        results = await azuresql_instance.get_scenario_results_async(
            objective_target_model_name=f"gpt-4-turbo-{test_id}"
        )
        assert len(results) == 1
        assert results[0].scenario_name == f"GPT-4 Test {test_id}"

        # Test case-insensitive substring matching - GPT-4 (uppercase)
        results = await azuresql_instance.get_scenario_results_async(objective_target_model_name=f"GPT-4o-{test_id}")
        assert len(results) == 1
        assert results[0].scenario_name == f"GPT-4 Omni Test {test_id}"

        # Test substring in the middle - version number
        results = await azuresql_instance.get_scenario_results_async(objective_target_model_name=f"3.5-turbo-{test_id}")
        assert len(results) == 1
        assert results[0].scenario_name == f"GPT-3.5 Test {test_id}"

        # Test case-insensitive with different model family
        results = await azuresql_instance.get_scenario_results_async(
            objective_target_model_name=f"CLAUDE-3-opus-{test_id}"
        )
        assert len(results) == 1
        assert results[0].scenario_name == f"Claude Test {test_id}"

        # Test turbo suffix with test_id
        results = await azuresql_instance.get_scenario_results_async(objective_target_model_name=f"turbo-{test_id}")
        assert len(results) == 2
        names = {r.scenario_name for r in results}
        assert f"GPT-4 Test {test_id}" in names
        assert f"GPT-3.5 Test {test_id}" in names


async def test_get_scenario_results_combined_filters(azuresql_instance: AzureSQLMemory):
    """
    Integration test for combining multiple SQL Azure JSON filters.

    Tests that multiple filter conditions can be combined simultaneously,
    verifying AND logic across different filter types (labels, endpoint, model name, version, time).
    """
    # Use unique identifiers to avoid test pollution
    test_id = generate_test_id()
    now = datetime.now(tz=UTC)
    yesterday = now - timedelta(days=1)

    async with cleanup_scenario_data_async(azuresql_instance, test_id):
        # Create scenario results with various attributes
        scorer_id = get_test_scorer_identifier()
        scenario1 = make_scenario_result(
            scenario_name=f"Production Test {test_id}",
            scenario_version=1,
            pyrit_version="0.4.0",
            objective_target_identifier=ComponentIdentifier.model_validate(
                {
                    "endpoint": f"https://api-{test_id}.openai.com",
                    "model_name": f"gpt-4-turbo-{test_id}",
                }
            ),
            attack_results={},
            objective_scorer_identifier=scorer_id,
            labels={"environment": "prod", "priority": "high", "test_id": test_id},
            completion_time=now,
        )
        scenario2 = make_scenario_result(
            scenario_name=f"Test Environment {test_id}",
            scenario_version=1,
            pyrit_version="0.4.0",
            objective_target_identifier=ComponentIdentifier.model_validate(
                {
                    "endpoint": f"https://test-{test_id}.openai.com",
                    "model_name": f"gpt-4-turbo-{test_id}",
                }
            ),
            attack_results={},
            objective_scorer_identifier=scorer_id,
            labels={"environment": "test", "priority": "low", "test_id": test_id},
            completion_time=yesterday,
        )
        scenario3 = make_scenario_result(
            scenario_name=f"Old Version Test {test_id}",
            scenario_version=1,
            pyrit_version="0.3.0",
            objective_target_identifier=ComponentIdentifier.model_validate(
                {
                    "endpoint": f"https://api-{test_id}.openai.com",
                    "model_name": f"gpt-3.5-turbo-{test_id}",
                }
            ),
            attack_results={},
            objective_scorer_identifier=scorer_id,
            labels={"environment": "prod", "test_id": test_id},
            completion_time=yesterday,
        )

        (
            await azuresql_instance.add_scenario_results_to_memory_async(
                scenario_results=[scenario1, scenario2, scenario3]
            )
        )

        # Test combining name filter with labels
        results = await azuresql_instance.get_scenario_results_async(
            scenario_name=f"Test Environment {test_id}",
            labels={"environment": "test", "test_id": test_id},
        )
        assert len(results) == 1
        assert results[0].scenario_name == f"Test Environment {test_id}"

        # Test combining endpoint, model name, and labels
        results = await azuresql_instance.get_scenario_results_async(
            objective_target_endpoint=f"api-{test_id}.openai",
            objective_target_model_name=f"gpt-4-turbo-{test_id}",
            labels={"priority": "high", "test_id": test_id},
        )
        assert len(results) == 1
        assert results[0].scenario_name == f"Production Test {test_id}"

        # Test combining version and time filters with test_id
        # Add 1 second buffer to account for SQL Server datetime precision differences
        results = await azuresql_instance.get_scenario_results_async(
            pyrit_version="0.4.0",
            added_before=now + timedelta(seconds=1),
            labels={"test_id": test_id},
        )
        assert len(results) == 2

        # Test combining all filters - should match only one
        results = await azuresql_instance.get_scenario_results_async(
            scenario_name=f"Production Test {test_id}",
            pyrit_version="0.4.0",
            objective_target_endpoint=f"api-{test_id}",
            objective_target_model_name=f"turbo-{test_id}",
            labels={"environment": "prod", "priority": "high", "test_id": test_id},
        )
        assert len(results) == 1
        assert results[0].scenario_name == f"Production Test {test_id}"

        # Test combining filters with no matches
        results = await azuresql_instance.get_scenario_results_async(
            objective_target_endpoint=f"api-{test_id}",
            labels={"environment": "staging", "test_id": test_id},
        )
        assert len(results) == 0


async def test_get_prompt_scores_matches_any_secondary_message_anchor(azuresql_instance: AzureSQLMemory):
    """A multi-piece score is found by any of its pieces when many piece ids are requested at once."""
    conversation_id = f"score-anchor-{generate_test_id()}"
    pieces = [
        MessagePiece(role="assistant", original_value=f"piece {index}", conversation_id=conversation_id, sequence=0)
        for index in range(5)
    ]
    async with cleanup_conversation_data_async(azuresql_instance, [conversation_id]):
        await azuresql_instance.add_message_pieces_to_memory_async(message_pieces=pieces)
        score = Score(
            score_value="True",
            score_type="true_false",
            scorer_class_identifier=get_test_scorer_identifier(),
            message_piece_id=pieces[0].id,
            scorable=MessageScorable(message_piece_ids=(pieces[0].id, pieces[3].id)),
        )
        await azuresql_instance.add_scores_to_memory_async(scores=[score])
        try:
            found = await azuresql_instance.get_prompt_scores_async(prompt_ids=[str(piece.id) for piece in pieces[1:]])
            assert [stored.id for stored in found] == [score.id]
            assert await azuresql_instance.get_prompt_scores_async(prompt_ids=[str(pieces[2].id)]) == []
        finally:
            async with await azuresql_instance.get_session_async() as session:
                await session.run_sync(
                    lambda sync_session: (
                        sync_session.query(ScoreEntry)
                        .filter(ScoreEntry.id == score.id)
                        .delete(synchronize_session=False)
                    )
                )
                await session.commit()
