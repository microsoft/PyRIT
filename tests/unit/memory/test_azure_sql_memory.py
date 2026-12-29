# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import os
import re
import uuid
from collections.abc import AsyncGenerator, MutableSequence, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import inspect, or_, select, text
from sqlalchemy.dialects import mssql
from sqlalchemy.orm import Query, Session

from pyrit.common import Singleton
from pyrit.converter import Base64Converter
from pyrit.memory import (
    AttackResultEntry,
    AttackResultKeysetCursor,
    AzureSQLMemory,
    EmbeddingDataEntry,
    MemoryInterface,
    PromptMemoryEntry,
    set_message_piece_sha256_async,
)
from pyrit.memory.memory_interface import MessagePieceKeysetCursor, _AttackResultQuery
from pyrit.memory.memory_models import ScenarioResultEntry, UTCDateTime
from pyrit.models import Conversation, MessagePiece
from pyrit.prompt_target import TextTarget
from unit.mocks import get_azure_sql_memory_async, get_sample_conversation_entries

if TYPE_CHECKING:
    from pyrit.memory.memory_models import Base


@pytest.fixture
async def memory_interface(migrated_db_path: Path) -> AsyncGenerator[AzureSQLMemory, None]:
    async for memory in get_azure_sql_memory_async(database=migrated_db_path):
        yield memory


@pytest.fixture
def uninitialized_memory_interface() -> AzureSQLMemory:
    return object.__new__(AzureSQLMemory)


@pytest.fixture
def sample_conversation_entries() -> Sequence[PromptMemoryEntry]:
    return get_sample_conversation_entries()


async def test_insert_entry(memory_interface):
    message_piece = MessagePiece(
        id=uuid.uuid4(),
        conversation_id="123",
        role="user",
        original_value_data_type="text",
        original_value="Hello",
        converted_value="Hello",
    )
    await set_message_piece_sha256_async(message_piece)
    entry = PromptMemoryEntry(entry=message_piece)

    # Insert the entry
    memory_interface._insert_entry(entry)

    # Verify the entry was inserted
    async with await memory_interface.get_session_async() as session:
        inserted_entry = (await session.scalars(select(PromptMemoryEntry).filter_by(conversation_id="123"))).first()
        assert inserted_entry is not None
        assert inserted_entry.role == "user"
        assert inserted_entry.original_value == "Hello"


async def test_insert_entries_async(memory_interface: AzureSQLMemory):
    entries = [
        PromptMemoryEntry(
            entry=MessagePiece(
                conversation_id=str(i),
                role="user",
                original_value=f"Message {i}",
                converted_value=f"CMessage {i}",
            )
        )
        for i in range(5)
    ]

    # Now, get a new session to query the database and verify the entries were inserted
    memory_interface._insert_entries(entries=entries)
    async with await memory_interface.get_session_async() as session:
        inserted_entries = (
            await session.scalars(select(PromptMemoryEntry).order_by(PromptMemoryEntry.conversation_id))
        ).all()
        assert len(inserted_entries) == 5
        for i, entry in enumerate(inserted_entries):
            assert entry.conversation_id == str(i)
            assert entry.role == "user"
            assert entry.original_value == f"Message {i}"
            assert entry.converted_value == f"CMessage {i}"


async def test_insert_embedding_entry_async(memory_interface: AzureSQLMemory):
    # Create a ConversationData entry
    conversation_entry = PromptMemoryEntry(
        entry=MessagePiece(conversation_id="123", role="user", original_value="Hello", converted_value="abc")
    )

    # Insert the ConversationData entry using the _insert_entry method
    memory_interface._insert_entry(conversation_entry)

    # Re-query the ConversationData entry within a new session to ensure it's attached
    async with await memory_interface.get_session_async() as session:
        # Assuming uuid is the primary key and is set upon insertion
        reattached_conversation_entry = (
            await session.scalars(select(PromptMemoryEntry).filter_by(conversation_id="123"))
        ).one()
        uuid = reattached_conversation_entry.id

    # Now that we have the uuid, we can create and insert the EmbeddingData entry
    embedding_entry = EmbeddingDataEntry(id=uuid, embedding=[1, 2, 3], embedding_type_name="test_type")
    memory_interface._insert_entry(embedding_entry)

    # Verify the EmbeddingData entry was inserted correctly
    async with await memory_interface.get_session_async() as session:
        persisted_embedding_entry = (await session.scalars(select(EmbeddingDataEntry).filter_by(id=uuid))).first()
        assert persisted_embedding_entry is not None
        assert persisted_embedding_entry.embedding == [1, 2, 3]
        assert persisted_embedding_entry.embedding_type_name == "test_type"


@pytest.mark.parametrize(
    "prompt_metadata",
    [
        {"plain": "value", "plain ": "padded value"},
        {"": "empty key", " ": "space key"},
        {"café": "unicode key", "café ": "padded unicode key"},
    ],
)
def test_metadata_conditions_guard_literal_key_lengths(
    uninitialized_memory_interface: AzureSQLMemory, prompt_metadata: dict[str, str]
):
    condition = uninitialized_memory_interface._get_metadata_conditions(prompt_metadata=prompt_metadata)[0]
    compiled = condition.compile(dialect=mssql.dialect())
    sql = str(compiled)

    assert sql.count("DATALENGTH(") == 2 * len(prompt_metadata)
    for index, (key, value) in enumerate(prompt_metadata.items()):
        alias = f"metadata_{index}"
        assert f"[{alias}].[key] = :md_key_{index}" in sql
        assert f"DATALENGTH([{alias}].[key]) = DATALENGTH(CAST(:md_key_{index} AS NVARCHAR(MAX)))" in sql
        assert f"[{alias}].[value] = :md_value_{index}" in sql
        assert compiled.params[f"md_key_{index}"] == key
        assert compiled.params[f"md_value_{index}"] == value


@pytest.mark.parametrize(
    "metadata",
    [
        {"payload": "{}"},
        {"payload": "[]"},
        {"payload": "", "count": 7, "enabled": "true"},
        {'branch"."leaf': "{}", r"\u0061": "[]"},
        {"truncated": True, "kept": False, "count": 2, "note": "2"},
    ],
)
def test_metadata_conditions_only_match_scalar_json_types(
    *, uninitialized_memory_interface: AzureSQLMemory, metadata: dict[str, str | int]
) -> None:
    """Each filter value is compared only with the OPENJSON type of its own JSON kind.

    OPENJSON types are 1 for strings, 2 for numbers, and 3 for true or false, and
    every value is bound as its JSON text, so a bool filter such as the flag
    mark_as_truncated writes is compared with the lower case text "true" or "false".
    """
    conditions = [
        *uninitialized_memory_interface._get_message_pieces_prompt_metadata_conditions(prompt_metadata=metadata),
        uninitialized_memory_interface._get_seed_metadata_conditions(metadata=metadata),
    ]

    for condition in conditions:
        compiled = condition.compile(dialect=mssql.dialect(paramstyle="qmark"))
        sql = str(compiled)
        for index, (key, value) in enumerate(metadata.items()):
            expected_gate = {str: 1, int: 2, bool: 3}[type(value)]
            expected_value = ("true" if value else "false") if isinstance(value, bool) else str(value)
            assert f"[metadata_{index}].[type] = {expected_gate}" in sql
            assert f"[metadata_{index}].[value] = ?" in sql
            assert compiled.params[f"md_key_{index}"] == key
            assert compiled.params[f"md_value_{index}"] == expected_value
        assert compiled.positiontup == [
            param
            for index in range(len(metadata))
            for param in (f"md_key_{index}", f"md_key_{index}", f"md_value_{index}")
        ]


@pytest.mark.parametrize("value", ["{}", "[]"])
@pytest.mark.parametrize("remove_groups", [False, True])
def test_remove_seeds_metadata_only_matches_scalar_json_types(
    *, uninitialized_memory_interface: AzureSQLMemory, value: str, remove_groups: bool
) -> None:
    session = MagicMock(spec=Session)
    query = MagicMock(spec=Query)
    session.query.return_value = query
    query.filter.return_value = query
    query.delete.return_value = 1
    query.first.return_value = None

    with patch.object(uninitialized_memory_interface, "_get_session", return_value=session):
        if remove_groups:
            removed = uninitialized_memory_interface._execute_remove_seed_groups_from_memory(
                metadata={"payload": value}
            )
        else:
            removed = uninitialized_memory_interface._execute_remove_seeds_from_memory(metadata={"payload": value})

    assert removed == 1
    condition = query.filter.call_args_list[-1 if remove_groups else 0].args[0]
    compiled = condition.compile(dialect=mssql.dialect())
    assert "[metadata_0].[type] = 1" in str(compiled)
    assert compiled.params["md_key_0"] == "payload"
    assert compiled.params["md_value_0"] == value
    session.commit.assert_called_once()


def test_disable_embedding(memory_interface: AzureSQLMemory):
    memory_interface.disable_embedding()

    assert memory_interface.memory_embedding is None, (
        "disable_memory flag was passed, so memory embedding should be disabled."
    )


def test_default_enable_embedding(memory_interface: AzureSQLMemory):
    os.environ["OPENAI_EMBEDDING_KEY"] = "mock_key"
    os.environ["OPENAI_EMBEDDING_ENDPOINT"] = "embedding"
    os.environ["OPENAI_EMBEDDING_MODEL"] = "deployment"

    memory_interface.enable_embedding()

    assert memory_interface.memory_embedding is not None, (
        "Memory embedding should be enabled when set with environment variables."
    )


def test_default_embedding_raises(memory_interface: AzureSQLMemory):
    os.environ["OPENAI_EMBEDDING_KEY"] = ""
    os.environ["OPENAI_EMBEDDING_ENDPOINT"] = ""
    os.environ["OPENAI_EMBEDDING_MODEL"] = ""

    with pytest.raises(ValueError):
        memory_interface.enable_embedding()


async def test_reset_database_recreates_versioned_schema_async(memory_interface: AzureSQLMemory):
    with memory_interface.engine.begin() as connection:
        connection.execute(text('DROP TABLE "ScoreEntries"'))
        connection.execute(text("DROP TABLE pyrit_memory_alembic_version"))

    await memory_interface.reset_database_async()

    inspector = inspect(memory_interface.engine)
    table_names = set(inspector.get_table_names())

    assert {
        "AttackResultEntries",
        "EmbeddingData",
        "PromptMemoryEntries",
        "ScenarioResultEntries",
        "ScoreEntries",
        "SeedPromptEntries",
        "pyrit_memory_alembic_version",
    }.issubset(table_names)

    with memory_interface.engine.connect() as connection:
        version = connection.execute(text("SELECT version_num FROM pyrit_memory_alembic_version")).scalar_one()

    assert version


def test_query_entries(
    memory_interface: AzureSQLMemory, sample_conversation_entries: MutableSequence[PromptMemoryEntry]
):
    for i in range(3):
        sample_conversation_entries[i].conversation_id = str(i)
        sample_conversation_entries[i].original_value = f"Message {i}"
        sample_conversation_entries[i].converted_value = f"Message {i}"

    memory_interface._insert_entries(entries=sample_conversation_entries)

    # Query entries without conditions
    queried_entries: MutableSequence[Base] = memory_interface._query_entries(PromptMemoryEntry)
    assert len(queried_entries) == 3

    # Query entries with a condition
    filtered_entries: MutableSequence[PromptMemoryEntry] = memory_interface._query_entries(
        PromptMemoryEntry, conditions=PromptMemoryEntry.conversation_id == "1"
    )
    assert len(filtered_entries) == 1
    assert filtered_entries[0].conversation_id == "1"


async def test_get_all_memory(
    memory_interface: AzureSQLMemory, sample_conversation_entries: MutableSequence[PromptMemoryEntry]
):
    memory_interface._insert_entries(entries=sample_conversation_entries)

    # Fetch all entries
    all_entries = await memory_interface.get_message_pieces_async()
    assert len(all_entries) == 3


async def test_get_memories_with_json_properties(memory_interface: AzureSQLMemory):
    # Define a specific conversation_id
    specific_conversation_id = "test_conversation_id"

    converter_identifiers = [Base64Converter().get_identifier()]
    target = TextTarget()

    piece = MessagePiece(
        conversation_id=specific_conversation_id,
        role="user",
        sequence=1,
        original_value="Test content",
        converted_value="Test content",
        prompt_metadata={"normalizer_id": "id1"},
        converter_identifiers=converter_identifiers,
    )

    (
        await memory_interface.add_conversation_to_memory_async(
            conversation=Conversation(
                conversation_id=specific_conversation_id, target_identifier=target.get_identifier()
            )
        )
    )
    (await memory_interface.add_message_pieces_to_memory_async(message_pieces=[piece]))

    # Use the get_memories_with_conversation_id method to retrieve entries with the specific conversation_id
    retrieved_entries = await memory_interface.get_conversation_messages_async(conversation_id=specific_conversation_id)

    # Verify that the retrieved entry matches the inserted entry
    assert len(retrieved_entries) == 1
    retrieved_entry = retrieved_entries[0].message_pieces[0]
    assert retrieved_entry.conversation_id == specific_conversation_id
    assert retrieved_entry.api_role == "user"
    assert retrieved_entry.original_value == "Test content"
    # For timestamp, you might want to check if it's close to the current time instead of an exact match
    assert abs((retrieved_entry.timestamp - piece.timestamp).total_seconds()) < 10  # Assuming the test runs quickly

    converter_identifiers = retrieved_entry.converter_identifiers
    assert len(converter_identifiers) == 1
    assert converter_identifiers[0].class_name == "Base64Converter"

    # The target identifier is conversation-scoped and stored in the Conversations table.
    metadata = memory_interface._get_conversation(conversation_id=specific_conversation_id)
    assert metadata is not None
    assert metadata.target_identifier.class_name == "TextTarget"

    assert retrieved_entry.prompt_metadata["normalizer_id"] == "id1"


def test_get_memories_with_attack_id(memory_interface: AzureSQLMemory):
    # This test would require Azure SQL-specific JSON functions (ISJSON, JSON_VALUE)
    # which are not available in SQLite. Testing is covered in integration tests.
    # See test_azure_sql_memory_integration.py for actual Azure SQL testing.
    pytest.skip("Test requires Azure SQL-specific JSON functions; covered by integration tests")


def test_get_attack_result_label_condition_single_label(uninitialized_memory_interface: AzureSQLMemory):
    """Test that _get_attack_result_label_condition builds a valid condition for a single label."""
    condition = uninitialized_memory_interface._get_attack_result_label_condition(labels={"operation": "test_op"})
    compiled = str(condition.compile(compile_kwargs={"literal_binds": False}))
    assert "JSON_VALUE" in compiled
    assert "ISJSON" in compiled


def test_get_attack_result_label_condition_multiple_labels(uninitialized_memory_interface: AzureSQLMemory):
    """Test that _get_attack_result_label_condition builds a valid condition for multiple labels."""
    condition = uninitialized_memory_interface._get_attack_result_label_condition(
        labels={"operation": "test_op", "operator": "roakey"}
    )
    compiled = str(condition.compile(compile_kwargs={"literal_binds": False}))
    assert 'JSON_VALUE("AttackResultEntries".labels' in compiled
    assert 'JSON_VALUE("PromptMemoryEntries".labels' not in compiled


def test_get_message_pieces_memory_label_conditions_single_label(uninitialized_memory_interface: AzureSQLMemory):
    """Test that _get_message_pieces_memory_label_conditions builds a valid condition."""
    conditions = uninitialized_memory_interface._get_message_pieces_memory_label_conditions(
        memory_labels={"campaign": "test_op"}
    )
    assert len(conditions) == 1
    compiled = str(conditions[0].compile(compile_kwargs={"literal_binds": False}))
    assert "ISJSON" in compiled
    assert "JSON_VALUE" in compiled


def test_get_message_pieces_memory_label_conditions_uses_attack_result_labels(
    uninitialized_memory_interface: AzureSQLMemory,
):
    """Test that only AttackResultEntry labels are queried."""
    conditions = uninitialized_memory_interface._get_message_pieces_memory_label_conditions(
        memory_labels={"campaign": "test_op", "team": "red"}
    )
    compiled = str(conditions[0].compile(compile_kwargs={"literal_binds": False}))
    assert 'JSON_VALUE("AttackResultEntries".labels' in compiled
    assert 'JSON_VALUE("PromptMemoryEntries".labels' not in compiled


def test_get_message_pieces_memory_label_conditions_match_attribution_columns(
    uninitialized_memory_interface: AzureSQLMemory,
) -> None:
    """Operator and operation are stored in their own columns, so they are not looked up in the labels JSON."""
    conditions = uninitialized_memory_interface._get_message_pieces_memory_label_conditions(
        memory_labels={"operation": "test_op", "operator": "roakey"}
    )
    compiled = conditions[0].compile()
    assert "JSON_VALUE" not in str(compiled)
    assert '"AttackResultEntries".operation' in str(compiled)
    assert '"AttackResultEntries".operator' in str(compiled)
    assert sorted(compiled.params.values()) == [["roakey"], ["test_op"]]


def test_get_message_pieces_memory_label_conditions_bind_params(uninitialized_memory_interface: AzureSQLMemory):
    """Test that bind parameters are created for AttackResultEntry labels."""
    conditions = uninitialized_memory_interface._get_message_pieces_memory_label_conditions(
        memory_labels={"campaign": "test_op"}
    )
    params = conditions[0].compile().params
    assert params == {"are_label_path_0": '$."campaign"', "are_label_0_0": "test_op"}


@pytest.mark.parametrize("key", ["caf\u00e9", r"run\id", 'team"name', ""])
def test_get_message_pieces_memory_label_conditions_match_literal_keys_with_attribution(
    uninitialized_memory_interface: AzureSQLMemory, key: str
) -> None:
    """Keys that are unsafe in a JSON path are compared as bound names on the attack result the operator matches."""
    conditions = uninitialized_memory_interface._get_message_pieces_memory_label_conditions(
        memory_labels={"operator": "roakey", key: "red", "team": "blue"}
    )
    assert len(conditions) == 1
    compiled = conditions[0].compile()
    assert str(compiled).count('FROM "AttackResultEntries"') == 1
    assert compiled.params == {
        "operator_1": ["roakey"],
        "are_label_path_0": '$."team"',
        "are_label_0_0": "blue",
        "are_literal_key_0": key,
        "are_literal_0_0": "red",
    }


def test_label_conditions_bind_whole_keys_with_dot_or_hyphen(uninitialized_memory_interface: AzureSQLMemory):
    """Allowlisted keys with ``.`` or ``-`` build a query that looks up each whole key."""
    attack_condition = uninitialized_memory_interface._get_attack_result_label_condition(
        labels={"team.name": ["red", "blue"], "run-id": "r1"}
    )
    assert attack_condition.compile().params == {
        "are_label_path_0": '$."team.name"',
        "are_label_0_0": "red",
        "are_label_0_1": "blue",
        "are_label_path_1": '$."run-id"',
        "are_label_1_0": "r1",
    }

    piece_condition = uninitialized_memory_interface._get_message_pieces_memory_label_conditions(
        memory_labels={"team.name": "red", "run-id": "r1"}
    )[0]
    assert piece_condition.compile().params == {
        "are_label_path_0": '$."team.name"',
        "are_label_0_0": "red",
        "are_label_path_1": '$."run-id"',
        "are_label_1_0": "r1",
    }


async def test_update_entries_async(memory_interface: AzureSQLMemory):
    # Insert a test entry
    entry = PromptMemoryEntry(
        entry=MessagePiece(conversation_id="123", role="user", original_value="Hello", converted_value="Hello")
    )

    memory_interface._insert_entry(entry)

    # Fetch the entry to update and update its content
    entries_to_update: MutableSequence[Base] = memory_interface._query_entries(
        PromptMemoryEntry, conditions=PromptMemoryEntry.conversation_id == "123"
    )
    memory_interface._update_entries(entries=entries_to_update, update_fields={"original_value": "Updated Hello"})

    # Verify the entry was updated
    async with await memory_interface.get_session_async() as session:
        updated_entry = (await session.scalars(select(PromptMemoryEntry).filter_by(conversation_id="123"))).first()
        assert updated_entry.original_value == "Updated Hello"


def test_update_entries_empty_update_fields(memory_interface: AzureSQLMemory):
    # Insert a test entry
    entry = PromptMemoryEntry(
        entry=MessagePiece(conversation_id="123", role="user", original_value="Hello", converted_value="Hello")
    )

    memory_interface._insert_entry(entry)

    # Fetch the entry to update and update its content
    entries_to_update: MutableSequence[Base] = memory_interface._query_entries(
        PromptMemoryEntry, conditions=PromptMemoryEntry.conversation_id == "123"
    )
    with pytest.raises(ValueError):
        memory_interface._update_entries(entries=entries_to_update, update_fields={})


def test_update_entries_nonexistent_fields(memory_interface):
    # Insert a test entry
    entry = PromptMemoryEntry(
        entry=MessagePiece(conversation_id="123", role="user", original_value="Hello", converted_value="Hello")
    )

    memory_interface._insert_entry(entry)

    # Fetch the entry to update and update its content
    entries_to_update = memory_interface._query_entries(
        PromptMemoryEntry, conditions=PromptMemoryEntry.conversation_id == "123"
    )
    with pytest.raises(ValueError):
        memory_interface._update_entries(
            entries=entries_to_update, update_fields={"original_value": "Updated", "nonexistent_field": "Updated Hello"}
        )


async def test_update_prompt_entries_by_conversation_id(memory_interface: AzureSQLMemory, sample_conversation_entries):
    specific_conversation_id = "update_test_id"

    for entry in sample_conversation_entries:
        entry.conversation_id = specific_conversation_id

    memory_interface._insert_entries(entries=sample_conversation_entries)

    # Update the entry using the update_prompt_entries_by_conversation_id method
    update_result = await memory_interface.update_prompt_entries_by_conversation_id_async(
        conversation_id=specific_conversation_id, update_fields={"original_value": "Updated Hello", "role": "assistant"}
    )

    assert update_result is True

    # Verify the entry was updated
    async with await memory_interface.get_session_async() as session:
        updated_entries = (
            await session.scalars(select(PromptMemoryEntry).filter_by(conversation_id=specific_conversation_id))
        ).all()
        for entry in updated_entries:
            assert entry.original_value == "Updated Hello"
            assert entry.role == "assistant"


@pytest.mark.parametrize(
    "partial_match, expected_value",
    [
        (False, "testvalue"),
        (True, "%TestValue%"),
    ],
    ids=["exact_match", "partial_match"],
)
def test_get_condition_json_property_match_bind_params(
    memory_interface: AzureSQLMemory, partial_match: bool, expected_value: str
):
    condition = memory_interface._get_condition_json_property_match(
        json_column=PromptMemoryEntry.prompt_metadata,
        property_path="$.key",
        value="TestValue",
        partial_match=partial_match,
    )
    # Extract the compiled bind parameters (param names include a random uid suffix)
    params = condition.compile(dialect=mssql.dialect()).params
    if partial_match:
        assert "$.key" in params.values()
        assert expected_value in params.values()
        assert "ESCAPE '/'" in str(condition.compile(dialect=mssql.dialect()))
        return
    pp_params = {k: v for k, v in params.items() if k.startswith("pp_")}
    mv_params = {k: v for k, v in params.items() if k.startswith("mv_")}
    assert len(pp_params) == 1
    assert list(pp_params.values())[0] == "$.key"
    assert len(mv_params) == 1
    assert list(mv_params.values())[0] == expected_value


def test_literal_label_condition_binds_keys_and_values(uninitialized_memory_interface: AzureSQLMemory) -> None:
    """Non-allowlisted keys go through OPENJSON with the key bound, never into a JSON path."""
    condition = uninitialized_memory_interface._get_attack_result_literal_label_condition(
        labels={'team"name': ["red", "blue"], "x')=1 --": "r1", "empty": []}
    )
    compiled = str(condition.compile(compile_kwargs={"literal_binds": False}))

    assert 'OPENJSON("AttackResultEntries".labels)' in compiled
    assert "JSON_VALUE" not in compiled
    # SQL Server pads strings before comparing, so "team name " would equal "team name" without this.
    for key_param in ("are_literal_key_0", "are_literal_key_1"):
        assert f"DATALENGTH(label_entry.[key]) = DATALENGTH(CAST(:{key_param} AS NVARCHAR(MAX)))" in compiled
    assert 'team"name' not in compiled
    assert condition.compile().params == {
        "are_literal_key_0": 'team"name',
        "are_literal_0_0": "red",
        "are_literal_0_1": "blue",
        "are_literal_key_1": "x')=1 --",
        "are_literal_1_0": "r1",
    }


def test_attack_label_conditions_split_allowlisted_and_literal_keys(
    uninitialized_memory_interface: AzureSQLMemory,
) -> None:
    query = _AttackResultQuery(labels={"phase": "initial", "team name": "red"})

    conditions = uninitialized_memory_interface._build_attack_result_label_conditions(query=query)

    compiled = [str(condition.compile(compile_kwargs={"literal_binds": False})) for condition in conditions]
    assert len(compiled) == 2
    assert "JSON_VALUE" in compiled[0]
    assert "OPENJSON" in compiled[1]


def test_get_attack_result_label_condition_with_string_value(memory_interface: AzureSQLMemory):
    """String values produce a single-placeholder IN clause with the stringified value."""
    condition = memory_interface._get_attack_result_label_condition(labels={"operator": "roakey"})
    params = condition.compile().params
    assert params == {"are_label_path_0": '$."operator"', "are_label_0_0": "roakey"}


def test_get_attack_result_label_condition_with_sequence_value(memory_interface: AzureSQLMemory):
    """Sequence values produce one placeholder per element."""
    condition = memory_interface._get_attack_result_label_condition(labels={"operation": ["op_a", "op_b", "op_c"]})
    params = condition.compile().params
    assert params == {
        "are_label_path_0": '$."operation"',
        "are_label_0_0": "op_a",
        "are_label_0_1": "op_b",
        "are_label_0_2": "op_c",
    }


def test_get_attack_result_label_condition_skips_empty_sequence(memory_interface: AzureSQLMemory):
    """Empty sequence values are skipped (no filter applied for that key)."""
    condition = memory_interface._get_attack_result_label_condition(labels={"operator": "roakey", "operation": []})
    params = condition.compile().params
    # operator gets bind params; operation (empty) does not.
    assert params == {"are_label_path_0": '$."operator"', "are_label_0_0": "roakey"}


def test_get_attack_result_label_condition_empty_labels_dict(memory_interface: AzureSQLMemory):
    """An empty labels dict produces a condition with no label filters bound."""
    condition = memory_interface._get_attack_result_label_condition(labels={})
    params = condition.compile().params
    assert not any("label_" in k for k in params)


def test_get_conversation_stats_types_created_at_as_utc_datetime(
    uninitialized_memory_interface: AzureSQLMemory,
) -> None:
    """The raw aggregate is typed with UTCDateTime so its result processor reattaches UTC."""
    session = MagicMock()
    session.execute.return_value.fetchall.return_value = []

    with patch.object(uninitialized_memory_interface, "_get_session", return_value=session):
        uninitialized_memory_interface._execute_get_conversation_stats(conversation_ids=["conversation"])

    sql = session.execute.call_args.args[0]
    assert isinstance(sql.selected_columns.created_at.type, UTCDateTime)


def test_get_conversation_stats_orders_the_last_piece_canonically(
    uninitialized_memory_interface: AzureSQLMemory,
) -> None:
    """The last message lookup orders pieces the way the conversation page does.

    SQL Server UUID ordering differs from the SDK string comparison the page
    uses, so the lookup sorts ids through the same lowered collation, and the
    timestamp decides between pieces that share a sequence number.
    """
    session = MagicMock()
    session.execute.return_value.fetchall.return_value = []

    with patch.object(uninitialized_memory_interface, "_get_session", return_value=session):
        uninitialized_memory_interface._execute_get_conversation_stats(conversation_ids=["conversation"])

    sql = str(session.execute.call_args.args[0])
    assert "p2.sequence DESC" in sql
    assert "p2.timestamp DESC" in sql
    assert "LOWER(CAST(p2.id AS VARCHAR(36))) COLLATE Latin1_General_100_BIN2 DESC" in sql


def test_get_conversation_stats_uses_one_latest_row_apply(
    uninitialized_memory_interface: AzureSQLMemory,
) -> None:
    """The SQL Server query fetches preview and data type through one latest-row lookup."""
    session = MagicMock()
    session.execute.return_value.fetchall.return_value = []

    with patch.object(uninitialized_memory_interface, "_get_session", return_value=session):
        result = uninitialized_memory_interface._execute_get_conversation_stats(conversation_ids=["conversation"])

    sql = str(session.execute.call_args.args[0])
    assert result == {}
    assert sql.upper().count("SELECT TOP 1") == 1
    assert "OUTER APPLY" in sql.upper()
    assert "p2.converted_value_data_type AS last_data_type" in sql


def test_latest_per_conversation_tiebreak_orders_uuids_canonically(
    uninitialized_memory_interface: AzureSQLMemory,
) -> None:
    """The anti-join tiebreak normalizes both id operands for SQL Server.

    Native uniqueidentifier ordering differs from the SDK string comparison,
    so an unnormalized comparison would crown a different tie winner than the
    post-fetch Python dedup on the same rows.
    """
    condition = uninitialized_memory_interface._attack_results_not_superseded_condition(conditions=[])
    statement = select(AttackResultEntry.id).where(condition)
    sql = str(statement.compile(dialect=mssql.dialect())).upper()

    assert "LOWER(CAST(NEWER.ID AS VARCHAR(36)))" in sql
    assert "LOWER(CAST([ATTACKRESULTENTRIES].ID AS VARCHAR(36)))" in sql


def test_get_conversation_stats_chunks_within_bind_budget(
    uninitialized_memory_interface: AzureSQLMemory,
) -> None:
    """Conversation statistics query chunks parameters within _MAX_BIND_VARS and combines results."""
    session = MagicMock()
    session.execute.side_effect = lambda sql, params: MagicMock(
        fetchall=lambda: [(cid, 3, "preview", "text", "2026-10-16T12:00:00+00:00") for cid in params.values()]
    )

    max_vars = uninitialized_memory_interface._MAX_BIND_VARS
    assert max_vars == 2000

    # 1. At the limit: exactly 2,000 IDs -> 1 query, 2,000 parameters
    at_limit_ids = [f"conv_{i}" for i in range(max_vars)]
    with patch.object(uninitialized_memory_interface, "_get_session", return_value=session):
        stats_at_limit = uninitialized_memory_interface._execute_get_conversation_stats(conversation_ids=at_limit_ids)
    assert len(stats_at_limit) == max_vars
    assert session.execute.call_count == 1
    params_at_limit = session.execute.call_args[0][1]
    assert len(params_at_limit) == max_vars
    assert len(params_at_limit) <= 2100

    session.reset_mock()

    # 2. Above the limit: 2,101 IDs -> exactly 2 queries (2,000 and 101 parameters)
    above_limit_ids = [f"conv_{i}" for i in range(2101)]
    with patch.object(uninitialized_memory_interface, "_get_session", return_value=session):
        stats_above_limit = uninitialized_memory_interface._execute_get_conversation_stats(
            conversation_ids=above_limit_ids
        )
    assert len(stats_above_limit) == 2101
    assert session.execute.call_count == 2
    first_call_params = session.execute.call_args_list[0][0][1]
    second_call_params = session.execute.call_args_list[1][0][1]
    assert len(first_call_params) == 2000
    assert len(second_call_params) == 101
    assert len(first_call_params) <= max_vars
    assert len(second_call_params) <= max_vars


def test_scenario_history_conditions_bind_or_within_label_and_registry_values(
    memory_interface: AzureSQLMemory,
) -> None:
    """Scenario-history SQL Server conditions bind repeated values without interpolation."""
    label_condition = memory_interface._get_scenario_result_labels_condition(
        labels={"team.name": ["alice", "bob"], "operation": "nightly"}
    )
    registry_condition = memory_interface._get_scenario_registry_name_condition(
        scenario_names=["first.scenario", "second.scenario"]
    )

    assert label_condition.compile().params == {
        "scenario_label_path_0": '$."team.name"',
        "scenario_label_value_0_0": "alice",
        "scenario_label_value_0_1": "bob",
        "scenario_label_path_1": '$."operation"',
        "scenario_label_value_1_0": "nightly",
    }
    assert registry_condition.compile().params == {
        "scenario_registry_name_0": "first.scenario",
        "scenario_registry_name_1": "second.scenario",
    }
    assert " IN (" in str(label_condition)
    assert " AND " in str(label_condition)
    combined_statement = select(ScenarioResultEntry.id).where(
        or_(
            ScenarioResultEntry.scenario_name.in_(["first.scenario", "second.scenario"]),
            registry_condition,
        )
    )
    assert "scenario_registry_name_1" in combined_statement.compile().params


def test_scenario_history_reference_id_binds_pruned_conversation_fallback(
    memory_interface: AzureSQLMemory,
) -> None:
    reference_id = uuid.uuid4()
    session = MagicMock(spec=Session)
    session.execute.return_value.all.return_value = []
    with (
        patch.object(memory_interface, "_get_session", return_value=session),
        patch.object(memory_interface, "_uid", return_value="history_reference"),
    ):
        result = memory_interface._execute_get_scenario_run_history_page(reference_id=reference_id, limit=1)

    compiled = session.execute.call_args.args[0].compile(dialect=mssql.dialect())
    sql = " ".join(str(compiled).split())
    assert result == ([], {}, False)
    assert 'OPENJSON(JSON_QUERY("AttackResultEntries".pruned_conversation_ids, :pp_history_reference))' in sql
    assert compiled.params["pp_history_reference"] == "$"
    assert compiled.params["mv_history_reference_0"] == str(reference_id)
    assert str(reference_id) not in sql
    assert "[AttackResultEntries].attribution_parent_id = [ScenarioResultEntries].id" in sql
    assert "LOWER(value) = :mv_history_reference_0" in sql


def test_scenario_history_legacy_label_condition_binds_each_value(
    memory_interface: AzureSQLMemory,
) -> None:
    condition = memory_interface._get_scenario_result_label_condition(
        labels={"team.name": "alice", "operation": "nightly"}
    )

    assert condition.compile().params == {
        "scenario_label_path_0": '$."team.name"',
        "scenario_label_value_0": "alice",
        "scenario_label_path_1": '$."operation"',
        "scenario_label_value_1": "nightly",
    }
    assert " AND " in str(condition)


def test_scenario_history_started_at_uses_sql_server_json_value(
    memory_interface: AzureSQLMemory,
) -> None:
    expression = memory_interface._get_scenario_started_at_expression()

    compiled = select(expression).compile()
    assert "json_value" in str(compiled).lower()
    assert "$.started_at" in compiled.params.values()


async def test_scenario_reads_leave_out_metadata_that_sql_server_rejects(memory_interface: AzureSQLMemory) -> None:
    """A run without metadata is stored as the text null, which SQL Server's JSON functions reject."""
    history = MagicMock(spec=Session)
    history.execute.return_value.all.return_value = []
    with patch.object(memory_interface, "_get_session", return_value=history):
        memory_interface._execute_get_scenario_run_history_page(reference_id=uuid.uuid4(), limit=1)
    operation = AsyncMock()
    operation.__aenter__.return_value.execute.return_value = MagicMock(all=MagicMock(return_value=[]))
    with patch.object(memory_interface, "get_session_async", AsyncMock(return_value=operation)):
        assert await memory_interface.get_operation_scenarios_async(operation_id=uuid.uuid4()) == []
        await memory_interface.get_scenario_names_async(scenario_result_ids=[str(uuid.uuid4())])
    statements = [
        " ".join(str(call.args[0].compile(dialect=mssql.dialect(), compile_kwargs={"literal_binds": True})).split())
        for call in (history.execute.call_args, *operation.__aenter__.return_value.execute.call_args_list)
    ]

    assert len(statements) == 3
    for sql in statements:
        assert "scenario_metadata" in sql
        assert (
            re.sub(r"(?i)nullif\(\[ScenarioResultEntries\]\.\[?scenario_metadata\]?, N?'null'\)", "", sql).count(
                "scenario_metadata"
            )
            == 0
        ), sql
    # SQL Server can't group by an expression with bound values, so the query groups by a subquery's columns.
    assert "GROUP BY anon_1.scenario_name, anon_1.registry_name" in statements[1]


def test_scenario_history_seed_projection_defaults_to_empty_json(memory_interface: AzureSQLMemory) -> None:
    """The SQL Server seed projection returns an empty JSON array for runs without seed groups."""
    _, _, seed_projection = memory_interface._get_scenario_history_plan_expressions()

    assert "isnull" in str(seed_projection).lower()
    assert "'[]'" in str(seed_projection)
    assert "INCLUDE_NULL_VALUES" in str(seed_projection)


def test_scenario_progress_cursor_and_order_use_canonical_uuid_order(
    uninitialized_memory_interface: AzureSQLMemory,
) -> None:
    session = MagicMock()
    session.execute.return_value.all.return_value = []
    cursor = AttackResultKeysetCursor(
        timestamp=datetime(2026, 10, 7, tzinfo=UTC),
        attack_result_id="00000000-0000-4000-8000-ffffffffffff",
    )
    with patch.object(uninitialized_memory_interface, "_get_session", return_value=session):
        result = uninitialized_memory_interface._execute_get_scenario_attack_result_deltas(
            scenario_result_id=str(uuid.uuid4()), cursor=cursor, limit=1
        )

    sql = str(session.execute.call_args.args[0].compile(dialect=mssql.dialect())).upper()
    canonical_id = "LOWER(CAST([ATTACKRESULTENTRIES].ID AS VARCHAR(36))) COLLATE LATIN1_GENERAL_100_BIN2"
    assert result == ([], False)
    assert f"({canonical_id}) > (LOWER(CAST(" in sql
    assert f"{canonical_id} ASC" in sql
    assert "COLLATE LATIN1_GENERAL_100_BIN2)" in sql


@pytest.mark.parametrize(
    "case_sensitive, partial_match, expected_sql_fragment",
    [
        (False, False, "LOWER(JSON_VALUE("),
        (True, False, "JSON_VALUE("),
        (False, True, "LOWER((SELECT"),
    ],
    ids=["case_insensitive_exact", "case_sensitive_exact", "case_insensitive_partial"],
)
def test_get_condition_json_property_match_sql_text(
    memory_interface: AzureSQLMemory,
    case_sensitive: bool,
    partial_match: bool,
    expected_sql_fragment: str,
):
    condition = memory_interface._get_condition_json_property_match(
        json_column=PromptMemoryEntry.prompt_metadata,
        property_path="$.key",
        value="TestValue",
        partial_match=partial_match,
        case_sensitive=case_sensitive,
    )
    sql_text = str(condition.compile(dialect=mssql.dialect(), compile_kwargs={"literal_binds": False}))
    assert expected_sql_fragment in sql_text
    # When case_sensitive=False, LOWER must wrap the entire JSON_VALUE(...) call
    if not case_sensitive:
        assert "LOWER(JSON_VALUE)" not in sql_text.replace("LOWER(JSON_VALUE(", "")


def test_get_condition_json_array_match_all_mode_joins_with_and(memory_interface: AzureSQLMemory):
    """match_mode='all' (default) produces per-element EXISTS clauses joined by AND."""
    from pyrit.memory.memory_models import AtomicAttackIdentifierEntry

    condition = memory_interface._get_condition_json_array_match(
        json_column=AtomicAttackIdentifierEntry.identifier_json,
        property_path="$.children.attack_technique.children.attack.children.request_converters",
        array_element_path="$.class_name",
        array_to_match=["Base64Converter", "ROT13Converter"],
    )
    sql_text = str(condition.compile(compile_kwargs={"literal_binds": False}))
    # Two EXISTS clauses joined by AND inside the outer parens, wrapped by ISJSON AND (...)
    assert sql_text.count("EXISTS(SELECT 1 FROM OPENJSON") == 2
    assert " AND " in sql_text
    assert " OR " not in sql_text


def test_get_condition_json_array_match_any_mode_shreds_json_once(memory_interface: AzureSQLMemory):
    """match_mode='any' shreds the JSON array once and matches every value with one IN list.

    One EXISTS per value would re-parse each row's JSON once per value, which scales with the
    length of the id list (score anchors for a whole conversation).
    """
    from pyrit.memory.memory_models import AtomicAttackIdentifierEntry

    condition = memory_interface._get_condition_json_array_match(
        json_column=AtomicAttackIdentifierEntry.identifier_json,
        property_path="$.children.attack_technique.children.attack.children.request_converters",
        array_element_path="$.class_name",
        array_to_match=["Base64Converter", "ROT13Converter"],
        match_mode="any",
    )
    sql_text = str(condition.compile(compile_kwargs={"literal_binds": False}))
    assert sql_text.count("EXISTS(SELECT 1 FROM OPENJSON") == 1
    assert " IN (:mv_" in sql_text
    assert " OR " not in sql_text
    # The only "AND" is the outer ISJSON(...) = 1 AND (...) wrapper.
    assert sql_text.count(" AND ") == 1
    values = sorted(value for key, value in condition.compile().params.items() if key.startswith("mv_"))
    assert values == ["base64converter", "rot13converter"]


def test_get_condition_json_array_match_all_mode_requires_every_value(memory_interface: AzureSQLMemory):
    """match_mode='all' keeps one EXISTS per value, AND-joined inside the ISJSON wrapper."""
    from pyrit.memory.memory_models import AtomicAttackIdentifierEntry

    condition = memory_interface._get_condition_json_array_match(
        json_column=AtomicAttackIdentifierEntry.identifier_json,
        property_path="$.children.attack_technique.children.attack.children.request_converters",
        array_element_path="$.class_name",
        array_to_match=["Base64Converter", "ROT13Converter"],
        match_mode="all",
    )
    sql_text = str(condition.compile(compile_kwargs={"literal_binds": False}))
    assert sql_text.count("EXISTS(SELECT 1 FROM OPENJSON") == 2
    assert " IN (" not in sql_text
    assert sql_text.count(" AND ") == 2


def test_get_condition_json_array_match_any_mode_preserves_empty_absence_overload(
    memory_interface: AzureSQLMemory,
):
    """match_mode is ignored when array_to_match is empty — always returns the 'no converters' predicate."""
    import re

    from pyrit.memory.memory_models import AtomicAttackIdentifierEntry

    def _normalize(condition) -> str:
        # _uid() generates a random per-call suffix on param names; strip it for equality.
        return re.sub(r":pp_[0-9a-f]+", ":pp_X", str(condition.compile(compile_kwargs={"literal_binds": False})))

    condition_any = memory_interface._get_condition_json_array_match(
        json_column=AtomicAttackIdentifierEntry.identifier_json,
        property_path="$.children.attack_technique.children.attack.children.request_converters",
        array_element_path="$.class_name",
        array_to_match=[],
        match_mode="any",
    )
    condition_all = memory_interface._get_condition_json_array_match(
        json_column=AtomicAttackIdentifierEntry.identifier_json,
        property_path="$.children.attack_technique.children.attack.children.request_converters",
        array_element_path="$.class_name",
        array_to_match=[],
        match_mode="all",
    )
    # Both modes generate identical "IS NULL OR JSON_QUERY(...) = '[]'" absence predicates.
    assert _normalize(condition_any) == _normalize(condition_all)
    # Neither EXISTS nor OR should appear in the absence predicate.
    assert "EXISTS" not in _normalize(condition_any)


async def test_update_prompt_metadata_by_conversation_id(memory_interface: AzureSQLMemory):
    # Insert a test entry
    entry = PromptMemoryEntry(
        entry=MessagePiece(
            conversation_id="123",
            role="user",
            original_value="Hello",
            converted_value="Hello",
            prompt_metadata={"test": "test"},
        )
    )

    memory_interface._insert_entry(entry)

    # Update the metadata using the update_prompt_metadata_by_conversation_id method
    (
        await memory_interface.update_prompt_metadata_by_conversation_id_async(
            conversation_id="123", prompt_metadata={"updated": "updated"}
        )
    )

    # Verify the metadata was updated
    async with await memory_interface.get_session_async() as session:
        updated_entry = (await session.scalars(select(PromptMemoryEntry).filter_by(conversation_id="123"))).first()
        assert updated_entry.prompt_metadata == {"updated": "updated"}


def test_refresh_token_if_needed_initializes_deferred_token():
    obj = AzureSQLMemory.__new__(AzureSQLMemory)
    obj._auth_token_expiry = None
    with patch.object(obj, "_create_auth_token") as create_token:
        obj._refresh_token_if_needed()
    create_token.assert_called_once()


def test_provide_token_raises_when_auth_token_none():
    obj = AzureSQLMemory.__new__(AzureSQLMemory)
    obj._auth_token = None
    obj._auth_token_expiry = 9999999999.0
    obj.engine = MagicMock()

    captured_fn = None

    def fake_listens_for(*args, **kwargs):
        def decorator(fn):
            nonlocal captured_fn
            captured_fn = fn
            return fn

        return decorator

    with patch("pyrit.memory.azure_sql_memory.event.listens_for", side_effect=fake_listens_for):
        obj._enable_azure_authorization()

    assert captured_fn is not None
    with pytest.raises(RuntimeError, match="Azure auth token is not initialized"):
        captured_fn(None, None, ["some_connection_string"], {})


def _construct_memory_with_query_timeout(*, query_timeout_seconds: int | None, env_value: str) -> AzureSQLMemory:
    with (
        patch.object(Singleton, "_instances", {}),
        patch.object(AzureSQLMemory, "_create_engine"),
        patch.object(AzureSQLMemory, "_enable_azure_authorization"),
        patch.dict(os.environ, {AzureSQLMemory.AZURE_SQL_DB_QUERY_TIMEOUT_SECONDS: env_value}),
    ):
        return cast(
            "AzureSQLMemory",
            AzureSQLMemory(
                connection_string="Server=tcp:dev.database.windows.net;",
                results_container_url="https://test.blob.core.windows.net/test",
                results_sas_token="valid_sas_token",
                query_timeout_seconds=query_timeout_seconds,
                _defer_initialization=True,
            ),
        )


@pytest.mark.parametrize(
    ("query_timeout_seconds", "env_value", "expected"),
    [(None, "", 300), (None, "45", 45), (10, "45", 10), (0, "45", 0)],
)
def test_query_timeout_resolves_argument_then_environment_then_default(
    *, query_timeout_seconds: int | None, env_value: str, expected: int
) -> None:
    memory = _construct_memory_with_query_timeout(query_timeout_seconds=query_timeout_seconds, env_value=env_value)
    assert memory._query_timeout_seconds == expected


@pytest.mark.parametrize(("query_timeout_seconds", "env_value"), [(-1, ""), (None, "-5"), (None, "1.5"), (None, "x")])
def test_query_timeout_rejects_invalid_value(*, query_timeout_seconds: int | None, env_value: str) -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        _construct_memory_with_query_timeout(query_timeout_seconds=query_timeout_seconds, env_value=env_value)


@pytest.mark.parametrize(
    "container_url",
    [
        "https://test.blob.core.windows.net/test?sp=rwdl&sr=c&sig=fake",
        "https://test.blob.core.windows.net/test#sig=fake",
    ],
)
def test_init_rejects_results_container_url_with_query_or_fragment(container_url: str) -> None:
    with (
        patch.object(Singleton, "_instances", {}),
        patch.object(AzureSQLMemory, "_create_engine"),
        patch.object(AzureSQLMemory, "_enable_azure_authorization"),
        pytest.raises(ValueError, match="must not include a query string or fragment"),
    ):
        AzureSQLMemory(
            connection_string="Server=tcp:dev.database.windows.net;",
            results_container_url=container_url,
            _defer_initialization=True,
        )


@pytest.mark.parametrize(
    ("passed_value", "env_value", "expected"),
    [("passed_token", "env_token", "passed_token"), (None, "env_token", "env_token"), (None, "", None)],
)
def test_resolve_sas_token_prefers_argument_then_environment(
    *, passed_value: str | None, env_value: str, expected: str | None
) -> None:
    env_var_name = AzureSQLMemory.AZURE_STORAGE_ACCOUNT_DB_DATA_SAS_TOKEN
    with patch.dict(os.environ, {env_var_name: env_value}):
        assert AzureSQLMemory._resolve_sas_token(env_var_name=env_var_name, passed_value=passed_value) == expected


async def test_reset_database_raises_when_engine_none_async() -> None:
    obj = AzureSQLMemory.__new__(AzureSQLMemory)
    obj.engine = None
    with pytest.raises(RuntimeError, match="Engine is not initialized"):
        await obj.reset_database_async()


def test_init_prod_connection_runs_check_only_not_migration():
    """When connection matches prod, only check_schema_migrations runs — not run_schema_migrations."""
    prod_conn = "Server=tcp:prod.database.windows.net;Database=prod_db;"
    saved = Singleton._instances.copy()
    Singleton._instances.clear()
    try:
        with (
            patch("pyrit.memory.AzureSQLMemory._create_engine"),
            patch("pyrit.memory.AzureSQLMemory._create_auth_token"),
            patch("pyrit.memory.AzureSQLMemory._enable_azure_authorization"),
            patch.object(AzureSQLMemory, "_check_schema_migration") as mock_check,
            patch.object(AzureSQLMemory, "_run_schema_migration") as mock_migration,
            patch.dict(
                "os.environ",
                {
                    AzureSQLMemory.AZURE_STORAGE_ACCOUNT_DB_DATA_CONTAINER_URL: "https://test.blob.core.windows.net/test",
                    AzureSQLMemory.AZURE_STORAGE_ACCOUNT_DB_DATA_SAS_TOKEN: "valid_sas_token",
                    AzureSQLMemory.AZURE_SQL_DB_CONNECTION_STRING_PROD: prod_conn,
                },
            ),
        ):
            AzureSQLMemory(
                connection_string=prod_conn,
                results_container_url="https://test.blob.core.windows.net/test",
                results_sas_token="valid_sas_token",
                skip_schema_migration=False,
            )
            mock_check.assert_called_once()
            mock_migration.assert_not_called()
    finally:
        Singleton._instances.clear()
        Singleton._instances.update(saved)


@pytest.mark.parametrize("mismatch", [False, True])
def test_internal_deployment_checks_schema_without_upgrade(
    *, uninitialized_memory_interface: AzureSQLMemory, mismatch: bool
) -> None:
    from alembic.util.exc import CommandError

    uninitialized_memory_interface._skip_schema_migration = False
    with (
        patch.dict(os.environ, {"PYRIT_REQUIRE_CURRENT_SCHEMA": "true"}),
        patch.object(
            uninitialized_memory_interface,
            "_check_schema_migration",
            side_effect=CommandError("Schema mismatch") if mismatch else None,
        ) as check,
        patch.object(uninitialized_memory_interface, "_run_schema_migration") as upgrade,
    ):
        if mismatch:
            with pytest.raises(CommandError, match="Schema mismatch"):
                uninitialized_memory_interface._initialize_schema()
        else:
            uninitialized_memory_interface._initialize_schema()
        check.assert_called_once()
        upgrade.assert_not_called()


def test_init_prod_connection_warns_on_schema_mismatch():
    """When connection matches prod and schema doesn't match, startup succeeds with a warning (no raise)."""
    from alembic.util.exc import AutogenerateDiffsDetected

    prod_conn = "Server=tcp:prod.database.windows.net;Database=prod_db;"
    saved = Singleton._instances.copy()
    Singleton._instances.clear()
    try:
        with (
            patch("pyrit.memory.AzureSQLMemory._create_engine"),
            patch("pyrit.memory.AzureSQLMemory._create_auth_token"),
            patch("pyrit.memory.AzureSQLMemory._enable_azure_authorization"),
            patch.object(
                AzureSQLMemory,
                "_check_schema_migration",
                side_effect=AutogenerateDiffsDetected(
                    "diffs detected",
                    revision_context=MagicMock(),
                    diffs=[],
                ),
            ),
            patch.dict(
                "os.environ",
                {
                    AzureSQLMemory.AZURE_STORAGE_ACCOUNT_DB_DATA_CONTAINER_URL: "https://test.blob.core.windows.net/test",
                    AzureSQLMemory.AZURE_STORAGE_ACCOUNT_DB_DATA_SAS_TOKEN: "valid_sas_token",
                    AzureSQLMemory.AZURE_SQL_DB_CONNECTION_STRING_PROD: prod_conn,
                },
            ),
        ):
            # Should NOT raise — AzureSQLMemory catches AutogenerateDiffsDetected and warns
            AzureSQLMemory(
                connection_string=prod_conn,
                results_container_url="https://test.blob.core.windows.net/test",
                results_sas_token="valid_sas_token",
            )
    finally:
        Singleton._instances.clear()
        Singleton._instances.update(saved)


def test_init_allows_explicit_migration_when_connection_does_not_match_prod() -> None:
    """An explicit migration is allowed when the connection does not match production."""
    saved = Singleton._instances.copy()
    Singleton._instances.clear()
    try:
        with (
            patch("pyrit.memory.AzureSQLMemory._create_engine"),
            patch("pyrit.memory.AzureSQLMemory._create_auth_token"),
            patch("pyrit.memory.AzureSQLMemory._enable_azure_authorization"),
            patch.object(AzureSQLMemory, "_run_schema_migration") as mock_migration,
            patch.dict(
                "os.environ",
                {
                    AzureSQLMemory.AZURE_STORAGE_ACCOUNT_DB_DATA_CONTAINER_URL: "https://test.blob.core.windows.net/test",
                    AzureSQLMemory.AZURE_STORAGE_ACCOUNT_DB_DATA_SAS_TOKEN: "valid_sas_token",
                    AzureSQLMemory.AZURE_SQL_DB_CONNECTION_STRING_PROD: "Server=tcp:prod.database.windows.net;",
                },
            ),
        ):
            AzureSQLMemory(
                connection_string="Server=tcp:dev.database.windows.net;",
                results_container_url="https://test.blob.core.windows.net/test",
                results_sas_token="valid_sas_token",
                skip_schema_migration=False,
            )
            mock_migration.assert_called_once()
    finally:
        Singleton._instances.clear()
        Singleton._instances.update(saved)


def test_init_allows_explicit_migration_when_prod_env_var_not_set() -> None:
    """An explicit migration is allowed when no production connection is configured."""
    saved = Singleton._instances.copy()
    Singleton._instances.clear()
    try:
        with (
            patch("pyrit.memory.AzureSQLMemory._create_engine"),
            patch("pyrit.memory.AzureSQLMemory._create_auth_token"),
            patch("pyrit.memory.AzureSQLMemory._enable_azure_authorization"),
            patch.object(AzureSQLMemory, "_run_schema_migration") as mock_migration,
            patch.dict(
                "os.environ",
                {
                    AzureSQLMemory.AZURE_STORAGE_ACCOUNT_DB_DATA_CONTAINER_URL: "https://test.blob.core.windows.net/test",
                    AzureSQLMemory.AZURE_STORAGE_ACCOUNT_DB_DATA_SAS_TOKEN: "valid_sas_token",
                },
                clear=False,
            ),
        ):
            os.environ.pop(AzureSQLMemory.AZURE_SQL_DB_CONNECTION_STRING_PROD, None)
            AzureSQLMemory(
                connection_string="Server=tcp:dev.database.windows.net;",
                results_container_url="https://test.blob.core.windows.net/test",
                results_sas_token="valid_sas_token",
                skip_schema_migration=False,
            )
            mock_migration.assert_called_once()
    finally:
        Singleton._instances.clear()
        Singleton._instances.update(saved)


@pytest.mark.parametrize("defer_initialization", [False, True])
@pytest.mark.parametrize("prod_connection", ["", "Server=tcp:prod.database.windows.net;"])
async def test_init_checks_without_migrating_by_default_async(
    *, defer_initialization: bool, prod_connection: str
) -> None:
    with (
        patch.object(Singleton, "_instances", {}),
        patch.object(AzureSQLMemory, "_create_engine"),
        patch.object(AzureSQLMemory, "_create_auth_token"),
        patch.object(AzureSQLMemory, "_enable_azure_authorization"),
        patch.object(AzureSQLMemory, "_check_schema_migration") as check,
        patch.object(AzureSQLMemory, "_run_schema_migration") as migrate,
        patch.dict(
            os.environ,
            {
                AzureSQLMemory.AZURE_SQL_DB_CONNECTION_STRING_PROD: prod_connection,
                "PYRIT_REQUIRE_CURRENT_SCHEMA": "",
            },
        ),
    ):
        memory = cast(
            "AzureSQLMemory",
            AzureSQLMemory(
                connection_string="Server=tcp:dev.database.windows.net;",
                results_container_url="https://test.blob.core.windows.net/test",
                results_sas_token="valid_sas_token",
                _defer_initialization=defer_initialization,
            ),
        )
        if defer_initialization:
            check.assert_not_called()
            await memory.initialize_async()
        check.assert_called_once()
        migrate.assert_not_called()


def test_init_prod_with_skip_schema_migration_still_checks():
    """When skip_schema_migration=True on prod, the read-only check still runs but migration does not."""
    prod_conn = "Server=tcp:prod.database.windows.net;Database=prod_db;"
    saved = Singleton._instances.copy()
    Singleton._instances.clear()
    try:
        with (
            patch("pyrit.memory.AzureSQLMemory._create_engine"),
            patch("pyrit.memory.AzureSQLMemory._create_auth_token"),
            patch("pyrit.memory.AzureSQLMemory._enable_azure_authorization"),
            patch.object(AzureSQLMemory, "_check_schema_migration") as mock_check,
            patch.object(AzureSQLMemory, "_run_schema_migration") as mock_migration,
            patch.dict(
                "os.environ",
                {
                    AzureSQLMemory.AZURE_STORAGE_ACCOUNT_DB_DATA_CONTAINER_URL: "https://test.blob.core.windows.net/test",
                    AzureSQLMemory.AZURE_STORAGE_ACCOUNT_DB_DATA_SAS_TOKEN: "valid_sas_token",
                    AzureSQLMemory.AZURE_SQL_DB_CONNECTION_STRING_PROD: prod_conn,
                },
            ),
        ):
            AzureSQLMemory(
                connection_string=prod_conn,
                results_container_url="https://test.blob.core.windows.net/test",
                results_sas_token="valid_sas_token",
                skip_schema_migration=True,
            )
            mock_check.assert_called_once()
            mock_migration.assert_not_called()
    finally:
        Singleton._instances.clear()
        Singleton._instances.update(saved)


def test_scenario_attack_result_deltas_by_ids_statement_compiles_mssql(
    memory_interface: AzureSQLMemory,
) -> None:
    scenario_id = str(uuid.uuid4())
    child_ids = [str(uuid.uuid4()), str(uuid.uuid4())]

    stmt = memory_interface._build_scenario_attack_result_deltas_by_ids_statement(
        scenario_result_id=scenario_id,
        attack_result_ids=child_ids,
    )
    compiled = stmt.compile(dialect=mssql.dialect())
    compiled_str = str(compiled)

    assert "[AttackResultEntries].attribution_parent_id =" in compiled_str
    assert "[AttackResultEntries].id IN (" in compiled_str
    assert "LEFT OUTER JOIN ([ScoreEntries] LEFT OUTER JOIN [ScorerIdentifiers] ON" in compiled_str
    assert "[AttackResultEntries].executed_turns" in compiled_str
    assert "[AttackResultEntries].outcome_reason" in compiled_str


def test_scenario_attack_result_deltas_by_ids_chunks_over_2100_ids_mssql(
    memory_interface: AzureSQLMemory,
) -> None:
    scenario_id = str(uuid.uuid4())
    # Generate 2,500 distinct IDs - exceeds SQL Server 2,100 bind parameter limit
    large_id_count = 2500
    child_ids = [str(uuid.uuid4()) for _ in range(large_id_count)]

    # 1. Statement generator bounds parameters strictly to _MAX_BIND_VARS - 10
    stmt = memory_interface._build_scenario_attack_result_deltas_by_ids_statement(
        scenario_result_id=scenario_id,
        attack_result_ids=child_ids,
    )
    compiled = stmt.compile(dialect=mssql.dialect())
    # Total bind variables (child IDs + attribution_parent_id) must not exceed 2000
    assert len(compiled.params) <= 2000

    # 2. Execution chunks IDs in batches and executes each statement within limits
    session = MagicMock()
    session.execute.return_value.mappings.return_value.all.return_value = []
    with patch.object(memory_interface, "_get_session", return_value=session):
        deltas = memory_interface._execute_get_scenario_attack_result_deltas_by_ids(
            scenario_result_id=scenario_id,
            attack_result_ids=child_ids,
        )

    assert deltas == []
    # 2,500 IDs with chunk size 1990 requires exactly 2 batches
    assert session.execute.call_count == 2
    for call in session.execute.call_args_list:
        chunk_stmt = call.args[0]
        chunk_compiled = chunk_stmt.compile(dialect=mssql.dialect())
        assert len(chunk_compiled.params) <= 2000


def test_scenario_attack_result_deltas_by_ids_statement_type_hints() -> None:
    """Test that type annotations on _build_scenario_attack_result_deltas_by_ids_statement evaluate cleanly."""
    import typing

    from sqlalchemy.sql import Select

    hints = typing.get_type_hints(MemoryInterface._build_scenario_attack_result_deltas_by_ids_statement)
    assert hints.get("return") is Select


def test_hierarchy_roots_compile_native_array_matching_and_bounded_keysets_mssql(
    uninitialized_memory_interface: AzureSQLMemory,
) -> None:
    statement = uninitialized_memory_interface._build_scenario_root_deltas_statement(
        scenario_result_id=str(uuid.uuid4()),
        cursor=AttackResultKeysetCursor(timestamp=datetime(2026, 1, 1, tzinfo=UTC), attack_result_id=str(uuid.uuid4())),
        limit=5,
    )
    compiled = statement.compile(dialect=mssql.dialect())
    sql = str(compiled)
    assert "OPENJSON" in sql
    assert "OUTER APPLY" in sql
    assert "JSON_QUERY" in sql
    assert "NOT IN" in sql
    assert "IS NOT NULL" in sql
    assert "DATALENGTH" in sql
    assert "Latin1_General_100_BIN2" in sql
    assert "TOP" in sql
    assert "LOWER(CAST" in sql.upper()
    assert len(compiled.params) < 30


def test_message_piece_page_compiles_sequence_timestamp_uuid_order_mssql(
    uninitialized_memory_interface: AzureSQLMemory,
) -> None:
    statement = uninitialized_memory_interface._build_conversation_message_page_statement(
        conversation_id=str(uuid.uuid4()),
        cursor=MessagePieceKeysetCursor(
            sequence=-1, timestamp=datetime(2026, 1, 1, tzinfo=UTC), message_piece_id=str(uuid.uuid4())
        ),
        limit=3,
    )
    compiled = statement.compile(dialect=mssql.dialect())
    sql = str(compiled)
    assert "TOP" in sql
    assert "ORDER BY" in sql
    assert "sequence ASC" in sql
    assert "timestamp ASC" in sql
    assert "LOWER(CAST" in sql.upper()
    assert -1 in compiled.params.values()
    assert len(compiled.params) < 15


def test_get_metadata_conditions_binds_special_character_keys(
    uninitialized_memory_interface: AzureSQLMemory,
) -> None:
    """Metadata keys are bound literally instead of becoming JSON paths or bind names."""
    conditions = uninitialized_memory_interface._get_metadata_conditions(
        prompt_metadata={"a.b": "v1", "prompt-type": "v2"}
    )

    compiled = conditions[0].compile(dialect=mssql.dialect())
    sql = str(compiled)
    assert sql.count("FROM OPENJSON(prompt_metadata)") == 2
    assert "ISJSON(prompt_metadata) = 1" in sql
    assert "JSON_VALUE" not in sql
    assert compiled.params == {
        "md_key_0": "a.b",
        "md_value_0": "v1",
        "md_key_1": "prompt-type",
        "md_value_1": "v2",
    }


@pytest.mark.parametrize("key", ['a"."b', 'a"b', r"a\b", "", " ", "\u00e9 "])
@pytest.mark.parametrize("value", ["1", 1])
def test_metadata_conditions_match_literal_keys_in_all_wrappers(
    *, uninitialized_memory_interface: AzureSQLMemory, key: str, value: str | int
) -> None:
    metadata = {key: value, "selected": 1}
    expected_gates = [1 if isinstance(entry_value, str) else 2 for entry_value in metadata.values()]
    direct = uninitialized_memory_interface._get_metadata_conditions(prompt_metadata=metadata)[0]
    seed = uninitialized_memory_interface._get_seed_metadata_conditions(metadata=metadata)
    message = uninitialized_memory_interface._get_message_pieces_prompt_metadata_conditions(prompt_metadata=metadata)[0]

    for condition in (direct, seed, message):
        compiled = condition.compile(dialect=mssql.pyodbc.dialect(paramstyle="qmark"))
        sql = str(compiled)
        assert sql.count("FROM OPENJSON(prompt_metadata)") == 2
        assert "JSON_VALUE" not in sql
        for index in range(2):
            assert f"[metadata_{index}].[key] = ?" in sql
            assert f"DATALENGTH([metadata_{index}].[key]) = DATALENGTH(CAST(? AS NVARCHAR(MAX)))" in sql
            assert f"[metadata_{index}].[type] = {expected_gates[index]}" in sql
            assert f"[metadata_{index}].[value] = ?" in sql
        assert compiled.params == {
            "md_key_0": key,
            "md_value_0": str(value),
            "md_key_1": "selected",
            "md_value_1": "1",
        }
        assert compiled.positiontup == ["md_key_0", "md_key_0", "md_value_0", "md_key_1", "md_key_1", "md_value_1"]


POOL_VARIABLES = (AzureSQLMemory.POOL_SIZE_ENV, AzureSQLMemory.MAX_OVERFLOW_ENV, AzureSQLMemory.POOL_TIMEOUT_ENV)


@pytest.fixture
def no_pool_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in POOL_VARIABLES:
        monkeypatch.delenv(variable, raising=False)


def test_pool_settings_default_to_sqlalchemy_queue_pool(no_pool_overrides: None) -> None:
    assert AzureSQLMemory._pool_settings() == {"pool_size": 5, "max_overflow": 10, "pool_timeout": 30}


def test_pool_settings_read_environment_overrides(no_pool_overrides: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(AzureSQLMemory.POOL_SIZE_ENV, "5")
    monkeypatch.setenv(AzureSQLMemory.MAX_OVERFLOW_ENV, " 0 ")
    monkeypatch.setenv(AzureSQLMemory.POOL_TIMEOUT_ENV, "90")

    assert AzureSQLMemory._pool_settings() == {"pool_size": 5, "max_overflow": 0, "pool_timeout": 90}


@pytest.mark.parametrize(
    ("variable", "value", "message"),
    [
        (AzureSQLMemory.POOL_SIZE_ENV, "0", "at least 1"),
        (AzureSQLMemory.MAX_OVERFLOW_ENV, "-1", "at least 0"),
        (AzureSQLMemory.POOL_TIMEOUT_ENV, "soon", "must be an integer"),
    ],
)
def test_pool_settings_reject_invalid_overrides(
    no_pool_overrides: None, monkeypatch: pytest.MonkeyPatch, variable: str, value: str, message: str
) -> None:
    monkeypatch.setenv(variable, value)
    with pytest.raises(ValueError, match=message):
        AzureSQLMemory._pool_settings()


def test_sync_engine_is_created_with_the_pool_settings(
    uninitialized_memory_interface: AzureSQLMemory, no_pool_overrides: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(AzureSQLMemory.POOL_SIZE_ENV, "7")
    uninitialized_memory_interface._connection_string = "mssql+pyodbc:///?odbc_connect=DRIVER%3Dunit"
    uninitialized_memory_interface._engine_pool_settings = AzureSQLMemory._pool_settings()
    with patch("pyrit.memory.azure_sql_memory.create_engine") as create_engine:
        engine = uninitialized_memory_interface._create_engine(has_echo=False)

    assert engine is create_engine.return_value
    create_engine.assert_called_once_with(
        uninitialized_memory_interface._connection_string,
        pool_recycle=1800,
        pool_pre_ping=True,
        echo=False,
        pool_size=7,
        max_overflow=10,
        pool_timeout=30,
    )


async def test_async_engine_gets_pool_settings_and_one_sql_thread_per_connection_async(
    uninitialized_memory_interface: AzureSQLMemory, no_pool_overrides: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(AzureSQLMemory.POOL_SIZE_ENV, "5")
    monkeypatch.setenv(AzureSQLMemory.MAX_OVERFLOW_ENV, "3")
    uninitialized_memory_interface._connection_string = "mssql+pyodbc:///?odbc_connect=DRIVER%3Dunit"
    uninitialized_memory_interface._verbose = False
    uninitialized_memory_interface._async_auth = {}
    uninitialized_memory_interface._async_executors = {}
    uninitialized_memory_interface._engine_pool_settings = AzureSQLMemory._pool_settings()
    # Stub the driver so the test does not need a native ODBC library.
    with (
        patch.dict("sys.modules", {"aioodbc": MagicMock(), "pyodbc": None}),
        patch("pyrit.memory.azure_sql_memory.create_async_engine") as create_async_engine,
    ):
        engine = uninitialized_memory_interface._create_async_engine()

    executor = uninitialized_memory_interface._async_executors.pop(asyncio.get_running_loop())
    try:
        assert engine is create_async_engine.return_value
        assert create_async_engine.call_args.kwargs | {"async_creator": None} == {
            "async_creator": None,
            "pool_recycle": 1800,
            "pool_pre_ping": True,
            "echo": False,
            "pool_size": 5,
            "max_overflow": 3,
            "pool_timeout": 30,
        }
        # A thread for every connection the pool can hand out, so a lock holder can always commit.
        assert executor._max_workers == 8
        assert executor is not asyncio.get_running_loop()._default_executor
    finally:
        executor.shutdown(wait=False)
