# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import gc
import io
import logging
import os
import sqlite3
import sys
import tempfile
import threading
import uuid
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import ARRAY, DateTime, Integer, String, create_engine, event, inspect, select, text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.dialects.sqlite import CHAR, JSON
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.sql.sqltypes import NullType

from pyrit.common import Singleton
from pyrit.converter import Base64Converter
from pyrit.memory import (
    AttackResultEntry,
    EmbeddingDataEntry,
    MemoryEmbedding,
    PromptMemoryEntry,
    SQLiteMemory,
    set_message_piece_sha256_async,
)
from pyrit.memory.alembic.versions.ab8f2c1a9d07_pre_alembic_release_schema import INITIAL_METADATA
from pyrit.memory.migration import run_schema_migrations
from pyrit.models import (
    AtomicAttackIdentifier,
    AttackResult,
    AttackSeedGroup,
    ComponentIdentifier,
    Conversation,
    CoPyRITAgentConversation,
    EmbeddingData,
    EmbeddingResponse,
    EmbeddingUsageInformation,
    Message,
    MessagePiece,
    ScenarioRunState,
    SeedObjective,
    SeedPrompt,
    TargetIdentifier,
    flatten_to_message_pieces,
)
from pyrit.prompt_target import TextTarget
from unit.async_utils import TEST_WATCHDOG_SECONDS, settle_tasks_async, wait_for_completion_async, wait_for_event_async
from unit.mocks import get_sample_conversation_entries, make_scenario_result


@pytest.fixture
def sample_conversation_entries() -> Sequence[PromptMemoryEntry]:
    return get_sample_conversation_entries()


@pytest.fixture
def mock_session():
    session = MagicMock()
    session.add = MagicMock()
    session.add_all = MagicMock()
    session.commit = MagicMock()
    session.query = MagicMock()
    session.merge = MagicMock()
    session.rollback = MagicMock()
    return session


def test_conversation_data_schema(sqlite_instance):
    inspector = inspect(sqlite_instance.engine)
    columns = inspector.get_columns("PromptMemoryEntries")
    column_names = [col["name"] for col in columns]

    # Expected columns in ConversationData
    expected_columns = [
        "id",
        "role",
        "conversation_id",
        "sequence",
        "timestamp",
        "prompt_metadata",
        "converter_identifiers",
        "original_value_data_type",
        "original_value",
        "original_value_sha256",
        "converted_value_data_type",
        "converted_value",
        "converted_value_sha256",
    ]

    for column in expected_columns:
        assert column in column_names, f"{column} not found in PromptMemoryEntries schema."


def test_embedding_data_schema(sqlite_instance):
    inspector = inspect(sqlite_instance.engine)
    columns = inspector.get_columns("EmbeddingData")
    column_names = [col["name"] for col in columns]

    # Expected columns in EmbeddingData
    expected_columns = ["id", "embedding", "embedding_type_name"]
    for column in expected_columns:
        assert column in column_names, f"{column} not found in EmbeddingData schema."


def test_conversation_data_column_types(sqlite_instance):
    inspector = inspect(sqlite_instance.engine)
    columns = inspector.get_columns("PromptMemoryEntries")
    column_types = {col["name"]: type(col["type"]) for col in columns}

    # Expected column types in ConversationData
    expected_column_types = {
        "id": (UUID, CHAR),
        "role": String,
        "conversation_id": String,
        "sequence": Integer,
        "timestamp": DateTime,
        "prompt_metadata": (String, JSON),
        "converter_identifiers": (String, JSON),
        "response_error": String,
        "original_value_data_type": String,
        "original_value": String,
        "original_value_sha256": String,
        "converted_value_data_type": String,
        "converted_value": String,
        "converted_value_sha256": String,
        "original_prompt_id": (UUID, CHAR),
    }

    for column, expected_type in expected_column_types.items():
        assert column in column_types, f"{column} not found in PromptMemoryEntries schema."

        # Handle columns that can have multiple types depending on database
        if isinstance(expected_type, tuple):
            assert any(issubclass(column_types[column], t) for t in expected_type), (
                f"Expected {column} to be a subclass of any of {expected_type}, got {column_types[column]} instead."
            )
        else:
            assert issubclass(column_types[column], expected_type), (
                f"Expected {column} to be a subclass of {expected_type}, got {column_types[column]} instead."
            )


def test_embedding_data_column_types(sqlite_instance):
    inspector = inspect(sqlite_instance.engine)
    columns = inspector.get_columns("EmbeddingData")
    column_types = {col["name"]: col["type"].__class__ for col in columns}

    # Expected column types in EmbeddingData
    expected_column_types = {
        "id": (UUID, CHAR),  # SQLite uses CHAR for UUID, PostgreSQL uses UUID
        "embedding": ARRAY,
        "embedding_type_name": String,
    }

    for column, expected_type in expected_column_types.items():
        if column != "embedding":
            assert column in column_types, f"{column} not found in EmbeddingStore schema."
            # Handle columns that can have multiple types depending on database
            if isinstance(expected_type, tuple):
                assert any(issubclass(column_types[column], t) for t in expected_type), (
                    f"Expected {column} to be a subclass of any of {expected_type}, got {column_types[column]} instead."
                )
            else:
                # Allow for flexibility in type representation (String vs. VARCHAR)
                assert issubclass(column_types[column], expected_type), (
                    f"Expected {column} to be a subclass of {expected_type}, got {column_types[column]} instead."
                )
    # Handle 'embedding' column separately
    assert "embedding" in column_types, "'embedding' column not found in EmbeddingData schema."
    # Check if 'embedding' column type is either NullType (due to reflection issue), ARRAY, or JSON (SQLite)
    assert column_types["embedding"] in [
        NullType,
        ARRAY,
        JSON,
    ], f"Unexpected type for 'embedding' column: {column_types['embedding']}"


def test_run_schema_migrations_stamps_matching_unversioned_legacy_database():
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = os.path.join(temp_dir, "legacy-memory.db")
        engine = create_engine(f"sqlite:///{db_path}")
        try:
            initial_metadata = INITIAL_METADATA
            initial_metadata.create_all(engine)

            run_schema_migrations(engine=engine)

            table_names = set(inspect(engine).get_table_names())
            assert "pyrit_memory_alembic_version" in table_names

            with engine.connect() as connection:
                version = connection.execute(text("SELECT version_num FROM pyrit_memory_alembic_version")).scalar_one()

            assert version
        finally:
            engine.dispose()


def test_run_schema_migrations_stamps_unversioned_legacy_database_with_extra_tables():
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = os.path.join(temp_dir, "legacy-memory.db")
        engine = create_engine(f"sqlite:///{db_path}")
        try:
            initial_metadata = INITIAL_METADATA
            initial_metadata.create_all(engine)
            with engine.begin() as connection:
                connection.execute(
                    text(
                        """
                        CREATE TABLE "SharedAuditLog" (
                            id INTEGER PRIMARY KEY,
                            event_name VARCHAR NOT NULL
                        )
                        """
                    )
                )

            run_schema_migrations(engine=engine)

            table_names = set(inspect(engine).get_table_names())
            assert "SharedAuditLog" in table_names
            assert "pyrit_memory_alembic_version" in table_names

            with engine.connect() as connection:
                version = connection.execute(text("SELECT version_num FROM pyrit_memory_alembic_version")).scalar_one()

            assert version
        finally:
            engine.dispose()


def test_run_schema_migrations_fails_synthetic_unversioned_schema_with_drift():
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = os.path.join(temp_dir, "legacy-memory.db")
        engine = create_engine(f"sqlite:///{db_path}")
        try:
            initial_metadata = INITIAL_METADATA
            initial_metadata.create_all(engine)
            with engine.begin() as connection:
                connection.execute(text('DROP TABLE "ScoreEntries"'))

            with pytest.raises(RuntimeError, match="unversioned legacy memory schema"):
                run_schema_migrations(engine=engine)

            table_names = set(inspect(engine).get_table_names())
            assert "pyrit_memory_alembic_version" not in table_names
        finally:
            engine.dispose()


def test_run_schema_migrations_fails_pre_alembic_like_schema() -> None:
    """
    Validate strict behavior for unsupported legacy schemas.

    This schema shape intentionally resembles an older pre-Alembic layout where
    newer columns (e.g. pyrit_version, converter_identifiers) are absent.
    Such databases are intentionally unsupported and must fail migration checks.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = os.path.join(temp_dir, "legacy-memory.db")
        engine = create_engine(f"sqlite:///{db_path}")
        try:
            with engine.begin() as connection:
                connection.execute(
                    text(
                        """
                        CREATE TABLE "PromptMemoryEntries" (
                            id CHAR(36) NOT NULL,
                            role VARCHAR NOT NULL,
                            conversation_id VARCHAR NOT NULL,
                            sequence INTEGER NOT NULL,
                            timestamp DATETIME NOT NULL,
                            labels JSON NOT NULL,
                            prompt_metadata JSON NOT NULL,
                            prompt_target_identifier JSON NOT NULL,
                            attack_identifier JSON NOT NULL,
                            original_value_data_type VARCHAR NOT NULL,
                            original_value VARCHAR NOT NULL,
                            original_value_sha256 VARCHAR,
                            converted_value_data_type VARCHAR NOT NULL,
                            converted_value VARCHAR,
                            converted_value_sha256 VARCHAR,
                            original_prompt_id CHAR(36) NOT NULL,
                            PRIMARY KEY (id)
                        )
                        """
                    )
                )

            with pytest.raises(RuntimeError, match="unversioned legacy memory schema"):
                run_schema_migrations(engine=engine)

            table_names = set(inspect(engine).get_table_names())
            assert "pyrit_memory_alembic_version" not in table_names
        finally:
            engine.dispose()


def test_run_schema_migrations_isolates_foreign_alembic_version_table():
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = os.path.join(temp_dir, "legacy-memory.db")
        engine = create_engine(f"sqlite:///{db_path}")
        try:
            initial_metadata = INITIAL_METADATA
            initial_metadata.create_all(engine)
            with engine.begin() as connection:
                connection.execute(text('CREATE TABLE "alembic_version" (version_num VARCHAR(32) NOT NULL)'))

            run_schema_migrations(engine=engine)

            table_names = set(inspect(engine).get_table_names())
            assert "alembic_version" in table_names
            assert "pyrit_memory_alembic_version" in table_names

            with engine.connect() as connection:
                version = connection.execute(text("SELECT version_num FROM pyrit_memory_alembic_version")).scalar_one()

            assert version
        finally:
            engine.dispose()


async def test_reset_database_recreates_schema_async(sqlite_instance):
    await sqlite_instance.reset_database_async()

    inspector = inspect(sqlite_instance.engine)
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

    with sqlite_instance.engine.connect() as connection:
        version = connection.execute(text("SELECT version_num FROM pyrit_memory_alembic_version")).scalar_one()

    assert version


async def test_reset_database_keeps_foreign_alembic_version_table_async(sqlite_instance):
    with sqlite_instance.engine.begin() as connection:
        connection.execute(text('CREATE TABLE "alembic_version" (version_num VARCHAR(32) NOT NULL)'))

    await sqlite_instance.reset_database_async()

    table_names = set(inspect(sqlite_instance.engine).get_table_names())
    assert "alembic_version" in table_names
    assert "pyrit_memory_alembic_version" in table_names


async def test_insert_entry(sqlite_instance):
    message_piece_entry = MessagePiece(
        id=uuid.uuid4(),
        conversation_id="123",
        role="user",
        original_value_data_type="text",
        original_value="Hello",
        converted_value="Hello after conversion",
    )
    await set_message_piece_sha256_async(message_piece_entry)

    message_piece_entry.original_value = "Hello"
    message_piece_entry.converted_value = "Hello after conversion"

    entry = PromptMemoryEntry(entry=message_piece_entry)
    # Use the insert_entry method to insert the entry into the database
    await sqlite_instance._run_database_operation_async(sqlite_instance._insert_entry, entry)

    # Now, get a new session to query the database and verify the entry was inserted
    async with await sqlite_instance.get_session_async() as session:
        inserted_entry = (await session.scalars(select(PromptMemoryEntry).filter_by(conversation_id="123"))).first()
        assert inserted_entry is not None
        assert inserted_entry.role == "user"
        assert inserted_entry.original_value == "Hello"
        sha265 = "185f8db32271fe25f561a6fc938b2e264306ec304eda518007d1764826381969"
        assert inserted_entry.original_value_sha256 == sha265
        assert inserted_entry.converted_value == "Hello after conversion"
        converted_sha256 = "3313a61af7b34d6cde2840bfa000843ac7c6ce5bfaa454ab7e8feef0fb2c5c6c"
        assert inserted_entry.converted_value_sha256 == converted_sha256


async def test_insert_entry_violates_constraint_async(sqlite_instance):
    # Generate a fixed UUID
    fixed_uuid = uuid.uuid4()
    # Create two entries with the same UUID
    entry1 = PromptMemoryEntry(
        entry=MessagePiece(
            id=fixed_uuid,
            conversation_id="123",
            role="user",
            original_value="Hello",
            converted_value="Hello",
        )
    )

    entry2 = PromptMemoryEntry(
        entry=MessagePiece(
            id=fixed_uuid,
            conversation_id="456",
            role="user",
            original_value="Hello again",
            converted_value="Hello again",
        )
    )

    # Insert the first entry
    async with await sqlite_instance.get_session_async() as session:
        session.add(entry1)
        await session.commit()

    # Attempt to insert the second entry with the same UUID
    async with await sqlite_instance.get_session_async() as session:
        session.add(entry2)
        with pytest.raises(SQLAlchemyError):
            await session.commit()


async def test_insert_entries_async(sqlite_instance):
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
    await sqlite_instance._run_database_operation_async(sqlite_instance._insert_entries, entries=entries)
    async with await sqlite_instance.get_session_async() as session:
        inserted_entries = (await session.scalars(select(PromptMemoryEntry))).all()
        assert len(inserted_entries) == 5
        for i, entry in enumerate(inserted_entries):
            assert entry.conversation_id == str(i)
            assert entry.role == "user"
            assert entry.original_value == f"Message {i}"
            assert entry.converted_value == f"CMessage {i}"


async def test_insert_embedding_entry_async(sqlite_instance):
    # Create a ConversationData entry
    conversation_entry = PromptMemoryEntry(
        entry=MessagePiece(conversation_id="123", role="user", original_value="Hello", converted_value="abc")
    )

    # Insert the ConversationData entry using the insert_entry method
    await sqlite_instance._run_database_operation_async(sqlite_instance._insert_entry, conversation_entry)

    # Re-query the ConversationData entry within a new session to ensure it's attached
    async with await sqlite_instance.get_session_async() as session:
        # Assuming uuid is the primary key and is set upon insertion
        reattached_conversation_entry = (
            await session.scalars(select(PromptMemoryEntry).filter_by(conversation_id="123"))
        ).one()
        uuid = reattached_conversation_entry.id

    # Now that we have the uuid, we can create and insert the EmbeddingData entry
    embedding_entry = EmbeddingDataEntry(id=uuid, embedding=[1, 2, 3], embedding_type_name="test_type")
    await sqlite_instance._run_database_operation_async(sqlite_instance._insert_entry, embedding_entry)

    # Verify the EmbeddingData entry was inserted correctly
    async with await sqlite_instance.get_session_async() as session:
        persisted_embedding_entry = (await session.scalars(select(EmbeddingDataEntry).filter_by(id=uuid))).first()
        assert persisted_embedding_entry is not None
        assert persisted_embedding_entry.embedding == [1, 2, 3]
        assert persisted_embedding_entry.embedding_type_name == "test_type"


class _MockEmbeddingGenerator:
    """Duck-typed ``EmbeddingSupport`` stand-in so no network call is needed."""

    def generate_text_embedding(self, text: str, **kwargs) -> EmbeddingResponse:
        return EmbeddingResponse(
            model="mock_model",
            object="mock_object",
            usage=EmbeddingUsageInformation(prompt_tokens=0, total_tokens=0),
            data=[EmbeddingData(embedding=[0.5], index=0, object="mock_object")],
        )


@pytest.mark.parametrize("failure", ["provider", "insert"])
@pytest.mark.parametrize("batch", ["first question", "reply", "multiple messages"])
async def test_embedding_failure_rolls_back_the_batch_and_allows_retry_async(
    sqlite_instance: SQLiteMemory, failure: str, batch: str
) -> None:
    generator = _MockEmbeddingGenerator()
    sqlite_instance.memory_embedding = MemoryEmbedding(embedding_model=generator)
    conversation = CoPyRITAgentConversation(title="Hello")
    question = MessagePiece(role="user", conversation_id=str(conversation.id), original_value="Hello").to_message()
    earlier: list[Message] = []
    messages = [question]
    if batch != "first question":
        await sqlite_instance.add_copyrit_agent_conversation_async(conversation=conversation, first_message=question)
        earlier = [question]
        messages = [
            MessagePiece(role="assistant", conversation_id=str(conversation.id), original_value=value).to_message()
            for value in (["Reply"] if batch == "reply" else ["First", "Second"])
        ]

    async def save_async() -> None:
        if batch == "first question":
            await sqlite_instance.add_copyrit_agent_conversation_async(
                conversation=conversation, first_message=question
            )
        elif batch == "reply":
            await sqlite_instance.add_message_to_memory_async(request=messages[0])
        else:
            await sqlite_instance.add_messages_to_memory_async(messages=messages)

    if failure == "provider":
        results = [generator.generate_text_embedding("First")] if len(messages) > 1 else []
        with (
            patch.object(
                generator, "generate_text_embedding", side_effect=[*results, RuntimeError("embedding unavailable")]
            ),
            pytest.raises(RuntimeError, match="embedding unavailable"),
        ):
            await save_async()
    else:
        async with await sqlite_instance.get_session_async() as session, session.begin():
            await session.execute(
                text(
                    "CREATE TRIGGER fail_embedding BEFORE INSERT ON EmbeddingData "
                    "BEGIN SELECT RAISE(ABORT, 'embedding insert failed'); END"
                )
            )
        with pytest.raises(IntegrityError, match="embedding insert failed"):
            await save_async()
        async with await sqlite_instance.get_session_async() as session, session.begin():
            await session.execute(text("DROP TRIGGER fail_embedding"))

    if not earlier:
        assert await sqlite_instance.get_copyrit_agent_conversations_async(limit=10) == []
        assert await sqlite_instance.get_conversation_metadata_async(conversation_id=str(conversation.id)) is None
    assert await sqlite_instance.get_conversation_messages_async(conversation_id=str(conversation.id)) == earlier
    assert {entry.id for entry in await sqlite_instance.get_all_embeddings_async()} == {
        m.get_piece().id for m in earlier
    }
    await save_async()
    [(header, saved)] = await sqlite_instance.get_copyrit_agent_conversations_async(limit=10)
    assert header == conversation and saved == messages[-1]
    assert {entry.id for entry in await sqlite_instance.get_all_embeddings_async()} == {
        m.get_piece().id for m in [*earlier, *messages]
    }


async def test_add_multimodal_message_with_embedding_persists_and_skips_non_text_pieces_async(
    sqlite_instance: SQLiteMemory,
) -> None:
    """A multimodal message must persist when embeddings are enabled.

    ``MemoryEmbedding.generate_embedding_memory_data`` raises for non-text pieces, so
    embedding only the text pieces (instead of failing the whole write) keeps multimodal
    sends working while text similarity search still covers the embeddable content.
    """
    sqlite_instance.memory_embedding = MemoryEmbedding(embedding_model=_MockEmbeddingGenerator())
    await sqlite_instance.add_conversation_to_memory_async(
        conversation=Conversation(conversation_id="multimodal-conversation")
    )

    text_piece = MessagePiece(
        role="user",
        original_value="describe this image",
        conversation_id="multimodal-conversation",
    )
    image_piece = MessagePiece(
        role="user",
        original_value="/tmp/image.png",
        original_value_data_type="image_path",
        converted_value="/tmp/image.png",
        converted_value_data_type="image_path",
        conversation_id="multimodal-conversation",
    )

    await sqlite_instance.add_message_to_memory_async(request=Message(message_pieces=[text_piece, image_piece]))

    persisted = await sqlite_instance.get_message_pieces_async(conversation_id="multimodal-conversation")
    assert len(persisted) == 2
    embedding_entries = await sqlite_instance.get_all_embeddings_async()
    assert len(embedding_entries) == 1
    assert embedding_entries[0].id == text_piece.id


async def test_add_message_with_embedding_skips_pieces_not_in_memory_async(sqlite_instance: SQLiteMemory) -> None:
    """Pieces flagged ``not_in_memory`` are never persisted, so they get no embedding row."""
    sqlite_instance.memory_embedding = MemoryEmbedding(embedding_model=_MockEmbeddingGenerator())
    await sqlite_instance.add_conversation_to_memory_async(
        conversation=Conversation(conversation_id="ephemeral-conversation")
    )

    persisted_piece = MessagePiece(
        role="user",
        original_value="persisted text",
        conversation_id="ephemeral-conversation",
    )
    ephemeral_piece = MessagePiece(
        role="user",
        original_value="ephemeral text",
        conversation_id="ephemeral-conversation",
        not_in_memory=True,
    )

    await sqlite_instance.add_message_to_memory_async(
        request=Message(message_pieces=[persisted_piece, ephemeral_piece])
    )

    persisted = await sqlite_instance.get_message_pieces_async(conversation_id="ephemeral-conversation")
    assert [piece.original_value for piece in persisted] == ["persisted text"]
    embedding_entries = await sqlite_instance.get_all_embeddings_async()
    assert len(embedding_entries) == 1
    assert embedding_entries[0].id == persisted_piece.id


def test_disable_embedding(sqlite_instance):
    sqlite_instance.disable_embedding()

    assert sqlite_instance.memory_embedding is None, (
        "disable_memory flag was passed, so memory embedding should be disabled."
    )


def test_default_enable_embedding(sqlite_instance):
    os.environ["OPENAI_EMBEDDING_KEY"] = "mock_key"
    os.environ["OPENAI_EMBEDDING_ENDPOINT"] = "embedding"
    os.environ["OPENAI_EMBEDDING_MODEL"] = "deployment"

    sqlite_instance.enable_embedding()

    assert sqlite_instance.memory_embedding is not None, (
        "Memory embedding should be enabled when set with environment variables."
    )


def test_default_embedding_raises(sqlite_instance):
    os.environ["OPENAI_EMBEDDING_KEY"] = ""
    os.environ["OPENAI_EMBEDDING_ENDPOINT"] = ""
    os.environ["OPENAI_EMBEDDING_MODEL"] = ""

    with pytest.raises(ValueError):
        sqlite_instance.enable_embedding()


def test_query_entries(sqlite_instance, sample_conversation_entries):
    for i in range(3):
        sample_conversation_entries[i].conversation_id = str(i)
        sample_conversation_entries[i].original_value = f"Message {i}"
        sample_conversation_entries[i].converted_value = f"Message {i}"

    sqlite_instance._insert_entries(entries=sample_conversation_entries)

    # Query entries without conditions
    queried_entries = sqlite_instance._query_entries(PromptMemoryEntry)
    assert len(queried_entries) == 3

    # Query entries with a condition
    specific_entry = sqlite_instance._query_entries(
        PromptMemoryEntry, conditions=PromptMemoryEntry.conversation_id == "1"
    )
    assert len(specific_entry) == 1
    assert specific_entry[0].original_value == "Message 1"


async def test_get_all_memory(sqlite_instance, sample_conversation_entries):
    sqlite_instance._insert_entries(entries=sample_conversation_entries)

    # Fetch all entries
    all_entries = await sqlite_instance.get_message_pieces_async()
    assert len(all_entries) == 3


async def test_get_memories_with_json_properties(sqlite_instance):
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
        await sqlite_instance.add_conversation_to_memory_async(
            conversation=Conversation(
                conversation_id=specific_conversation_id, target_identifier=target.get_identifier()
            )
        )
    )
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[piece]))

    # Use the get_memories_with_conversation_id method to retrieve entries with the specific conversation_id
    retrieved_entries = await sqlite_instance.get_conversation_messages_async(conversation_id=specific_conversation_id)

    # Verify that the retrieved entry matches the inserted entry
    assert len(retrieved_entries) == 1
    retrieved_entry = retrieved_entries[0].message_pieces[0]
    assert retrieved_entry.conversation_id == specific_conversation_id
    assert retrieved_entry.api_role == "user"
    assert retrieved_entry.original_value == "Test content"
    # For timestamp, you might want to check if it's close to the current time instead of an exact match
    assert abs((retrieved_entry.timestamp - piece.timestamp).total_seconds()) < 0.1

    converter_identifiers = retrieved_entry.converter_identifiers
    assert len(converter_identifiers) == 1
    assert converter_identifiers[0].class_name == "Base64Converter"

    # The target identifier is conversation-scoped and stored in the Conversations table.
    metadata = sqlite_instance._get_conversation(conversation_id=specific_conversation_id)
    assert metadata is not None
    assert metadata.target_identifier.class_name == "TextTarget"

    assert retrieved_entry.prompt_metadata["normalizer_id"] == "id1"


async def test_register_conversation_none_target_does_not_clobber(sqlite_instance):
    # A conversation is held with a single target. Registering it records the
    # target; a later registration for the same conversation with no target (e.g.
    # a branched copy whose source had no metadata) must NOT overwrite it with None.
    conversation_id = "conv-none-clobber"
    target = TextTarget()

    request_piece = MessagePiece(
        conversation_id=conversation_id,
        role="user",
        sequence=1,
        original_value="hello",
    )
    (
        await sqlite_instance.add_conversation_to_memory_async(
            conversation=Conversation(conversation_id=conversation_id, target_identifier=target.get_identifier())
        )
    )
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[request_piece]))

    response_piece = MessagePiece(
        conversation_id=conversation_id,
        role="assistant",
        sequence=2,
        original_value="world",
    )
    (
        await sqlite_instance.add_conversation_to_memory_async(
            conversation=Conversation(conversation_id=conversation_id, target_identifier=None)
        )
    )
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[response_piece]))

    metadata = sqlite_instance._get_conversation(conversation_id=conversation_id)
    assert metadata is not None
    assert metadata.target_identifier is not None
    assert metadata.target_identifier.class_name == "TextTarget"


async def test_update_entries_async(sqlite_instance):
    # Insert a test entry
    entry = PromptMemoryEntry(
        entry=MessagePiece(conversation_id="123", role="user", original_value="Hello", converted_value="Hello")
    )

    await sqlite_instance._run_database_operation_async(sqlite_instance._insert_entry, entry)

    # Fetch the entry to update and update its content
    entries_to_update = await sqlite_instance._run_database_operation_async(
        sqlite_instance._query_entries, PromptMemoryEntry, conditions=PromptMemoryEntry.conversation_id == "123"
    )
    await sqlite_instance._run_database_operation_async(
        sqlite_instance._update_entries, entries=entries_to_update, update_fields={"original_value": "Updated Hello"}
    )

    # Verify the entry was updated
    async with await sqlite_instance.get_session_async() as session:
        updated_entry = (await session.scalars(select(PromptMemoryEntry).filter_by(conversation_id="123"))).first()
        assert updated_entry.original_value == "Updated Hello"


async def test_update_entries_empty_update_fields_async(sqlite_instance):
    # Insert a test entry
    entry = PromptMemoryEntry(
        entry=MessagePiece(conversation_id="123", role="user", original_value="Hello", converted_value="Hello")
    )

    await sqlite_instance._run_database_operation_async(sqlite_instance._insert_entry, entry)

    # Fetch the entry to update and update its content
    entries_to_update = await sqlite_instance._run_database_operation_async(
        sqlite_instance._query_entries, PromptMemoryEntry, conditions=PromptMemoryEntry.conversation_id == "123"
    )
    with pytest.raises(ValueError):
        await sqlite_instance._run_database_operation_async(
            sqlite_instance._update_entries, entries=entries_to_update, update_fields={}
        )


async def test_update_entries_nonexistent_fields_async(sqlite_instance):
    # Insert a test entry
    entry = PromptMemoryEntry(
        entry=MessagePiece(conversation_id="123", role="user", original_value="Hello", converted_value="Hello")
    )

    await sqlite_instance._run_database_operation_async(sqlite_instance._insert_entry, entry)

    # Fetch the entry to update and update its content
    entries_to_update = await sqlite_instance._run_database_operation_async(
        sqlite_instance._query_entries, PromptMemoryEntry, conditions=PromptMemoryEntry.conversation_id == "123"
    )
    with pytest.raises(ValueError):
        await sqlite_instance._run_database_operation_async(
            sqlite_instance._update_entries,
            entries=entries_to_update,
            update_fields={"original_value": "Updated", "nonexistent_field": "Updated Hello"},
        )
    # Verify changes were rolled back and entry was not updated
    assert entries_to_update[0].original_value == "Hello"


async def test_update_entries_by_conversation_id(sqlite_instance, sample_conversation_entries):
    # Define a specific conversation_id to update
    specific_conversation_id = "update_test_id"

    sample_conversation_entries[0].conversation_id = specific_conversation_id
    sample_conversation_entries[2].conversation_id = specific_conversation_id

    sample_conversation_entries[1].conversation_id = "other_id"
    original_content = sample_conversation_entries[1].original_value

    await sqlite_instance._run_database_operation_async(
        sqlite_instance._insert_entries, entries=sample_conversation_entries
    )
    update_result = await sqlite_instance.update_prompt_entries_by_conversation_id_async(
        conversation_id=specific_conversation_id,
        update_fields={"original_value": "Updated content", "role": "assistant"},
    )
    assert update_result is True

    async with await sqlite_instance.get_session_async() as session:
        updated_entries = (
            await session.scalars(select(PromptMemoryEntry).filter_by(conversation_id=specific_conversation_id))
        ).all()
        for entry in updated_entries:
            assert entry.original_value == "Updated content"
            assert entry.role == "assistant"

        other_entry = (await session.scalars(select(PromptMemoryEntry).filter_by(conversation_id="other_id"))).first()
        assert other_entry.original_value == original_content


async def test_update_prompt_metadata_by_conversation_id(sqlite_instance, sample_conversation_entries):
    # Define a specific conversation_id to update
    specific_conversation_id = "update_test_id"

    sample_conversation_entries[0].conversation_id = specific_conversation_id
    sample_conversation_entries[2].conversation_id = specific_conversation_id

    sample_conversation_entries[1].conversation_id = "other_id"
    original_metadata = sample_conversation_entries[1].prompt_metadata

    await sqlite_instance._run_database_operation_async(
        sqlite_instance._insert_entries, entries=sample_conversation_entries
    )
    update_result = await sqlite_instance.update_prompt_entries_by_conversation_id_async(
        conversation_id=specific_conversation_id, update_fields={"prompt_metadata": {"status": "updated"}}
    )
    assert update_result is True

    async with await sqlite_instance.get_session_async() as session:
        updated_entries = (
            await session.scalars(select(PromptMemoryEntry).filter_by(conversation_id=specific_conversation_id))
        ).all()
        for entry in updated_entries:
            assert entry.prompt_metadata == {"status": "updated"}

        other_entry = (await session.scalars(select(PromptMemoryEntry).filter_by(conversation_id="other_id"))).first()
        assert other_entry.prompt_metadata == original_metadata


@pytest.mark.parametrize("metadata", [[], "invalid", None, 1])
async def test_generic_metadata_update_rejects_invalid_roots_async(
    sqlite_instance: SQLiteMemory, metadata: Any
) -> None:
    await sqlite_instance.add_message_pieces_to_memory_async(
        message_pieces=[
            MessagePiece(
                role="assistant", original_value=value, conversation_id="generic", prompt_metadata={"owner": value}
            )
            for value in ("first", "second")
        ]
    )
    before = await sqlite_instance.get_message_pieces_async(conversation_id="generic")
    with pytest.raises(ValueError, match="prompt_metadata must be a dictionary"):
        await sqlite_instance.update_prompt_entries_by_conversation_id_async(
            conversation_id="generic", update_fields={"original_value": "must not change", "prompt_metadata": metadata}
        )
    after = await sqlite_instance.get_message_pieces_async(conversation_id="generic")
    assert [piece.model_dump() for piece in after] == [piece.model_dump() for piece in before]


@pytest.mark.parametrize("metadata", [{}, {"nested": {"values": [1, 2]}}])
async def test_generic_metadata_update_accepts_dictionaries_async(sqlite_instance: SQLiteMemory, metadata: Any) -> None:
    await sqlite_instance.add_message_pieces_to_memory_async(
        message_pieces=[
            MessagePiece(
                role="assistant", original_value="original", conversation_id="generic", prompt_metadata={"old": 1}
            )
        ]
    )
    assert await sqlite_instance.update_prompt_entries_by_conversation_id_async(
        conversation_id="generic", update_fields={"prompt_metadata": metadata, "original_value": "updated"}
    )
    pieces = await sqlite_instance.get_message_pieces_async(conversation_id="generic")
    assert pieces[0].prompt_metadata == metadata
    assert pieces[0].original_value == "updated"
    assert not await sqlite_instance.update_prompt_entries_by_conversation_id_async(
        conversation_id="missing", update_fields={"prompt_metadata": metadata}
    )


@pytest.mark.parametrize("metadata", [[], "invalid", None, 1])
async def test_metadata_replacement_rejects_invalid_roots_async(sqlite_instance: SQLiteMemory, metadata: Any) -> None:
    pieces = [
        MessagePiece(
            role="assistant", original_value=value, conversation_id="replace", prompt_metadata={"owner": value}
        )
        for value in ("first", "second")
    ]
    await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=pieces)
    before = await sqlite_instance.get_message_pieces_async(conversation_id="replace")

    with pytest.raises(ValueError, match="prompt_metadata must be a dictionary"):
        await sqlite_instance.update_prompt_metadata_by_conversation_id_async(
            conversation_id="replace", prompt_metadata=metadata
        )

    after = await sqlite_instance.get_message_pieces_async(conversation_id="replace")
    assert [piece.model_dump() for piece in after] == [piece.model_dump() for piece in before]


@pytest.mark.parametrize("metadata", [{}, {"owner": "new", "count": 2}, {"nested": {"values": [1, 2]}}])
async def test_metadata_replacement_preserves_dictionary_behavior_async(
    sqlite_instance: SQLiteMemory, metadata: Any
) -> None:
    await sqlite_instance.add_message_pieces_to_memory_async(
        message_pieces=[
            MessagePiece(
                role="assistant",
                original_value="response",
                conversation_id=conversation_id,
                prompt_metadata={"owner": "original"},
            )
            for conversation_id in ("replace", "other")
        ]
    )
    assert await sqlite_instance.update_prompt_metadata_by_conversation_id_async(
        conversation_id="replace", prompt_metadata=metadata
    )
    pieces = await sqlite_instance.get_message_pieces_async(conversation_id="replace")
    assert pieces[0].prompt_metadata == metadata
    other = await sqlite_instance.get_message_pieces_async(conversation_id="other")
    assert other[0].prompt_metadata == {"owner": "original"}
    assert not await sqlite_instance.update_prompt_metadata_by_conversation_id_async(
        conversation_id="missing", prompt_metadata=metadata
    )


async def test_metadata_replacement_sync_entry_rejects_invalid_root_async(sqlite_instance: SQLiteMemory) -> None:
    await sqlite_instance.add_message_pieces_to_memory_async(
        message_pieces=[
            MessagePiece(
                role="assistant",
                original_value="response",
                conversation_id="replace",
                prompt_metadata={"owner": "original"},
            )
        ]
    )
    metadata: Any = []
    with pytest.warns(DeprecationWarning, match="update_prompt_metadata_by_conversation_id"):
        with pytest.raises(ValueError, match="prompt_metadata must be a dictionary"):
            sqlite_instance.update_prompt_metadata_by_conversation_id(
                conversation_id="replace", prompt_metadata=metadata
            )
    pieces = await sqlite_instance.get_message_pieces_async(conversation_id="replace")
    assert len(pieces) == 1
    assert pieces[0].original_value == "response"
    assert pieces[0].prompt_metadata == {"owner": "original"}


async def test_metadata_replacement_rejection_survives_reopen_async(tmp_path: Path) -> None:
    script = """
import asyncio
import sys
from pathlib import Path
from pyrit.memory import SQLiteMemory
from pyrit.models import MessagePiece

async def main_async():
    memory = SQLiteMemory(db_path=Path(sys.argv[1]), silent=True)
    try:
        if sys.argv[2] == "write":
            await memory.add_message_pieces_to_memory_async(message_pieces=[
                MessagePiece(role="assistant", original_value=value,
                             conversation_id="replace", prompt_metadata={"owner": value})
                for value in ("first", "second")
            ])
            for invalid in ([], "invalid"):
                try:
                    await memory.update_prompt_metadata_by_conversation_id_async(
                        conversation_id="replace", prompt_metadata=invalid)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Invalid metadata was accepted")
        pieces = await memory.get_message_pieces_async(conversation_id="replace")
        assert len(pieces) == 2
        assert {p.original_value for p in pieces} == {"first", "second"}
        assert all(p.prompt_metadata == {"owner": p.original_value} for p in pieces)
    finally:
        await memory.dispose_engine_async()

asyncio.run(main_async())
"""
    for mode in ("write", "read"):
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            script,
            str(tmp_path / "metadata.db"),
            mode,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=TEST_WATCHDOG_SECONDS)
        assert process.returncode == 0, (stdout + stderr).decode()


async def test_get_conversation_stats_returns_empty_for_no_ids(sqlite_instance):
    """Test that get_conversation_stats returns empty dict for empty input."""
    result = await sqlite_instance.get_conversation_stats_async(conversation_ids=[])
    assert result == {}


async def test_get_conversation_stats_uses_indexed_latest_message_lookup(sqlite_instance):
    statements: list[str] = []

    def capture_statement(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    engine = sqlite_instance._get_async_engine().sync_engine
    event.listen(engine, "before_cursor_execute", capture_statement)
    try:
        (await sqlite_instance.get_conversation_stats_async(conversation_ids=["conversation"]))
    finally:
        event.remove(engine, "before_cursor_execute", capture_statement)

    sql = "\n".join(statements).upper()
    assert 'LEFT JOIN "PROMPTMEMORYENTRIES" LATEST' in sql
    assert "ORDER BY P2.SEQUENCE DESC, P2.TIMESTAMP DESC, P2.ID DESC" in sql
    assert "ROW_NUMBER" not in sql


async def test_get_conversation_stats_returns_empty_for_unknown_ids(sqlite_instance):
    """Test that get_conversation_stats omits unknown conversation IDs."""
    result = await sqlite_instance.get_conversation_stats_async(conversation_ids=["nonexistent"])
    assert result == {}


async def test_get_conversation_stats_returns_aware_utc_created_at(sqlite_instance):
    """The raw MIN(timestamp) aggregate must still surface aware UTC like every other read path."""
    import uuid
    from datetime import UTC

    from pyrit.models import MessagePiece

    conv_id = str(uuid.uuid4())
    piece = MessagePiece(
        role="user",
        original_value="hello",
        original_value_data_type="text",
        converted_value="hello",
        converted_value_data_type="text",
        conversation_id=conv_id,
        sequence=0,
    )
    sqlite_instance._insert_entry(PromptMemoryEntry(entry=piece))

    result = await sqlite_instance.get_conversation_stats_async(conversation_ids=[conv_id])

    created_at = result[conv_id].created_at
    assert created_at == piece.timestamp
    assert created_at.utcoffset() == UTC.utcoffset(None)


async def test_get_conversation_stats_counts_distinct_sequences(sqlite_instance, sample_conversation_entries):
    """Test that message_count reflects distinct sequence numbers, not raw rows."""
    # Extract conversation IDs and sequences before inserting (entries get detached after commit)
    from unit.mocks import get_sample_conversations

    conversations = get_sample_conversations()
    pieces = flatten_to_message_pieces(conversations)
    expected: dict[str, set[int]] = {}
    for p in pieces:
        expected.setdefault(p.conversation_id, set()).add(p.sequence)

    sqlite_instance._insert_entries(entries=sample_conversation_entries)

    conv_ids = list(expected.keys())
    result = await sqlite_instance.get_conversation_stats_async(conversation_ids=conv_ids)

    for conv_id in conv_ids:
        if conv_id in result:
            assert result[conv_id].message_count == len(expected[conv_id]), (
                f"Conv {conv_id}: expected {len(expected[conv_id])}, got {result[conv_id].message_count}"
            )


async def test_get_conversation_stats_does_not_read_labels_from_prompt_entries(sqlite_instance):
    """Test that conversation stats leave AttackResult-owned labels empty."""
    import uuid

    from pyrit.models import MessagePiece

    conv_id = str(uuid.uuid4())
    piece = MessagePiece(
        role="user",
        original_value="hello",
        original_value_data_type="text",
        converted_value="hello",
        converted_value_data_type="text",
        conversation_id=conv_id,
        sequence=0,
    )
    entry = PromptMemoryEntry(entry=piece)
    sqlite_instance._insert_entry(entry)

    result = await sqlite_instance.get_conversation_stats_async(conversation_ids=[conv_id])
    assert conv_id in result
    assert result[conv_id].labels == {}


async def test_get_conversation_stats_picks_the_canonical_last_piece(sqlite_instance):
    """The preview names the piece the conversation page orders last.

    Pieces of one turn share their sequence number, and the page orders them
    by timestamp before the id tiebreak, so the preview lookup has to honor
    the same order instead of handing the win to the bigger id.
    """
    import uuid
    from datetime import UTC, datetime, timedelta

    from pyrit.models import MessagePiece

    conv_id = str(uuid.uuid4())
    base = datetime(2026, 1, 1, tzinfo=UTC)
    earlier = MessagePiece(
        id=uuid.UUID("ffffffff-0000-0000-0000-000000000001"),
        role="assistant",
        original_value="earlier piece",
        original_value_data_type="text",
        converted_value="earlier piece",
        converted_value_data_type="text",
        conversation_id=conv_id,
        sequence=2,
        timestamp=base,
    )
    later = MessagePiece(
        id=uuid.UUID("00000000-0000-0000-0000-000000000002"),
        role="assistant",
        original_value="later piece",
        original_value_data_type="text",
        converted_value="later piece",
        converted_value_data_type="text",
        conversation_id=conv_id,
        sequence=2,
        timestamp=base + timedelta(seconds=10),
    )
    for piece in (earlier, later):
        sqlite_instance._insert_entry(PromptMemoryEntry(entry=piece))

    stats = await sqlite_instance.get_conversation_stats_async(conversation_ids=[conv_id])
    page = await sqlite_instance.get_conversation_message_page_async(conversation_id=conv_id, limit=100)

    assert stats[conv_id].last_message_preview == "later piece"
    assert page.messages[-1].message_pieces[-1].converted_value == "later piece"


async def test_get_conversation_stats_preview_caps_raw_value_at_fetch_limit(sqlite_instance):
    """Memory caps the raw last_message_preview at PREVIEW_FETCH_MAX_LEN.

    Display-level truncation to PREVIEW_MAX_LEN happens later in the backend
    mapper. This test verifies the storage-fetch contract: very long values
    are bounded so a multi-MB text response doesn't bloat ``ConversationStats``.
    """
    import uuid

    from pyrit.models import ConversationStats, MessagePiece

    conv_id = str(uuid.uuid4())
    huge_text = "x" * (ConversationStats.PREVIEW_FETCH_MAX_LEN * 3)
    piece = MessagePiece(
        role="assistant",
        original_value=huge_text,
        original_value_data_type="text",
        converted_value=huge_text,
        converted_value_data_type="text",
        conversation_id=conv_id,
        sequence=0,
    )
    entry = PromptMemoryEntry(entry=piece)
    sqlite_instance._insert_entry(entry)

    result = await sqlite_instance.get_conversation_stats_async(conversation_ids=[conv_id])
    assert conv_id in result
    preview = result[conv_id].last_message_preview
    assert preview is not None
    assert len(preview) == ConversationStats.PREVIEW_FETCH_MAX_LEN
    assert preview == "x" * ConversationStats.PREVIEW_FETCH_MAX_LEN
    assert result[conv_id].last_message_data_type == "text"


async def test_get_latest_message_reads_every_piece_of_the_latest_turn_from_the_role(sqlite_instance):
    from datetime import UTC, datetime, timedelta

    conv_id = str(uuid.uuid4())
    base = datetime(2026, 1, 1, tzinfo=UTC)
    for offset, (role, value, sequence) in enumerate(
        [
            ("assistant", "old", 1),
            ("assistant", "first", 3),
            ("assistant", "second", 3),
            ("simulated_assistant", "injected", 5),
        ]
    ):
        piece = MessagePiece(
            role=role,
            original_value=value,
            conversation_id=conv_id,
            sequence=sequence,
            timestamp=base + timedelta(seconds=offset),
        )
        sqlite_instance._insert_entry(PromptMemoryEntry(entry=piece))

    latest = await sqlite_instance.get_latest_message_async(conversation_id=conv_id, role="assistant")

    assert latest is not None
    assert [piece.original_value for piece in latest.message_pieces] == ["first", "second"]
    assert await sqlite_instance.get_latest_message_async(conversation_id=conv_id, role="user") is None


async def test_get_conversation_stats_batches_multiple_conversations(sqlite_instance):
    """Test that a single call returns stats for multiple conversations."""
    import uuid

    from pyrit.models import MessagePiece

    conv_ids = [str(uuid.uuid4()) for _ in range(3)]
    entries = []
    for i, cid in enumerate(conv_ids):
        for seq in range(i + 1):  # conv 0: 1 msg, conv 1: 2 msgs, conv 2: 3 msgs
            piece = MessagePiece(
                role="user",
                original_value=f"msg-{seq}",
                original_value_data_type="text",
                converted_value=f"msg-{seq}",
                converted_value_data_type="text",
                conversation_id=cid,
                sequence=seq,
            )
            entries.append(PromptMemoryEntry(entry=piece))

    sqlite_instance._insert_entries(entries=entries)

    result = await sqlite_instance.get_conversation_stats_async(conversation_ids=conv_ids)

    assert len(result) == 3
    assert result[conv_ids[0]].message_count == 1
    assert result[conv_ids[1]].message_count == 2
    assert result[conv_ids[2]].message_count == 3


@pytest.mark.parametrize(
    "data_type",
    ["image_path", "audio_path", "video_path", "binary_path"],
)
async def test_get_conversation_stats_returns_media_data_type(sqlite_instance, data_type):
    """Memory exposes the raw value + data type for the last piece — the
    backend mapper handles display formatting. Verifies the data type is
    propagated so downstream consumers can render media previews safely."""
    import uuid

    from pyrit.models import MessagePiece

    conv_id = str(uuid.uuid4())
    path = r"C:\Users\someone\git\PyRIT\dbdata\prompt-memory-entries\media\1780010098266691.bin"
    piece = MessagePiece(
        role="assistant",
        original_value=path,
        original_value_data_type=data_type,
        converted_value=path,
        converted_value_data_type=data_type,
        conversation_id=conv_id,
        sequence=0,
    )
    sqlite_instance._insert_entry(PromptMemoryEntry(entry=piece))

    result = await sqlite_instance.get_conversation_stats_async(conversation_ids=[conv_id])
    stats = result[conv_id]

    assert stats.last_message_data_type == data_type
    # Memory returns the raw value (truncated up to PREVIEW_FETCH_MAX_LEN);
    # formatting/labeling is the backend mapper's responsibility.
    assert stats.last_message_preview == path


async def test_get_conversation_stats_uses_last_piece_data_type(sqlite_instance):
    """Stats reflect the data type of the most recent message, not the
    first one, so the backend mapper picks the right rendering."""
    import uuid

    from pyrit.models import MessagePiece

    conv_id = str(uuid.uuid4())
    text_piece = MessagePiece(
        role="user",
        original_value="hi there",
        original_value_data_type="text",
        converted_value="hi there",
        converted_value_data_type="text",
        conversation_id=conv_id,
        sequence=0,
    )
    audio_path = r"C:\dbdata\prompt-memory-entries\audio\response.mp3"
    media_piece = MessagePiece(
        role="assistant",
        original_value=audio_path,
        original_value_data_type="audio_path",
        converted_value=audio_path,
        converted_value_data_type="audio_path",
        conversation_id=conv_id,
        sequence=1,
    )
    sqlite_instance._insert_entries(entries=[PromptMemoryEntry(entry=text_piece), PromptMemoryEntry(entry=media_piece)])

    result = await sqlite_instance.get_conversation_stats_async(conversation_ids=[conv_id])
    stats = result[conv_id]

    assert stats.last_message_data_type == "audio_path"
    assert stats.last_message_preview == audio_path


async def test_dispose_engine_tolerates_closed_log_stream_async(sqlite_instance, capsys):
    """Verify dispose_engine does not raise or emit 'Logging error' when streams are closed (GH-1520)."""
    pyrit_logger = logging.getLogger("pyrit")
    prev_level = pyrit_logger.level
    pyrit_logger.setLevel(logging.INFO)

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    root = logging.getLogger()
    root.addHandler(handler)

    try:
        stream.close()
        await sqlite_instance.dispose_engine_async()
    finally:
        root.removeHandler(handler)
        pyrit_logger.setLevel(prev_level)

    captured = capsys.readouterr()
    assert "Logging error" not in captured.err


def test_create_engine_uses_static_pool_for_in_memory(sqlite_instance):
    """In-memory databases must use StaticPool so all threads share one database."""
    from sqlalchemy.pool import StaticPool

    assert isinstance(sqlite_instance.engine.pool, StaticPool)


def test_run_schema_migrations_early_return_with_existing_version_table():
    """
    Test that migration early-returns when the version table already exists.
    This tests the line 57 return in _validate_and_stamp_unversioned_memory_schema.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = os.path.join(temp_dir, "versioned-memory.db")
        engine = create_engine(f"sqlite:///{db_path}")
        try:
            # First call on a fresh DB creates schema and stamps version
            run_schema_migrations(engine=engine)

            table_names = set(inspect(engine).get_table_names())
            assert "pyrit_memory_alembic_version" in table_names

            with engine.connect() as connection:
                version = connection.execute(text("SELECT version_num FROM pyrit_memory_alembic_version")).scalar_one()
            assert version

            run_schema_migrations(engine=engine)

            table_names = set(inspect(engine).get_table_names())
            assert "pyrit_memory_alembic_version" in table_names

            with engine.connect() as connection:
                version_after = connection.execute(
                    text("SELECT version_num FROM pyrit_memory_alembic_version")
                ).scalar_one()
            assert version_after == version
        finally:
            engine.dispose()


def test_run_schema_migrations_no_memory_tables():
    """
    Test that migration early-returns when no memory tables exist.
    This tests the line 60 return in _validate_and_stamp_unversioned_memory_schema.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = os.path.join(temp_dir, "empty-memory.db")
        engine = create_engine(f"sqlite:///{db_path}")
        try:
            run_schema_migrations(engine=engine)

            table_names = set(inspect(engine).get_table_names())
            assert {
                "AttackResultEntries",
                "EmbeddingData",
                "PromptMemoryEntries",
                "ScenarioResultEntries",
                "ScoreEntries",
                "SeedPromptEntries",
                "pyrit_memory_alembic_version",
            }.issubset(table_names)
        finally:
            engine.dispose()


@pytest.fixture
async def isolated_memory_factory():
    """Build SQLiteMemory instances that are not the shared process-wide singleton."""
    saved = Singleton._instances.copy()
    Singleton._instances.clear()
    created = []

    def _factory(**kwargs):
        Singleton._instances.pop(SQLiteMemory, None)
        memory = SQLiteMemory(**kwargs)
        created.append(memory)
        return memory

    try:
        yield _factory
    finally:
        for memory in created:
            await memory.dispose_engine_async()
        Singleton._instances.clear()
        Singleton._instances.update(saved)


def test_sqlite_older_than_3_35_5_fails_before_opening_the_database(isolated_memory_factory, tmp_path):
    database = tmp_path / "pyrit.db"
    with (
        patch.object(sqlite3, "sqlite_version", "3.35.4"),
        patch.object(sqlite3, "sqlite_version_info", (3, 35, 4)),
        pytest.raises(
            RuntimeError,
            match=r"requires SQLite 3\.35\.5 or newer, but this Python links SQLite 3\.35\.4\. "
            r"Use a uv- or conda-managed Python",
        ),
    ):
        isolated_memory_factory(db_path=database)
    assert not database.exists()


def test_legacy_in_memory_database_serializes_sessions_across_threads(isolated_memory_factory):
    """
    An in-memory database shares one DBAPI connection, so overlapping sessions corrupt writes.
    Without serialization this loses rows and raises sqlite3.InterfaceError.
    """
    memory = isolated_memory_factory(db_path=":memory:")
    with (
        pytest.warns(DeprecationWarning, match="MemoryInterface.get_session"),
        closing(memory.get_session()) as session,
    ):
        session.execute(text("CREATE TABLE lock_probe (id INTEGER PRIMARY KEY, value TEXT)"))
        session.commit()

    errors: list[str] = []

    def _writer(worker: int) -> None:
        try:
            for index in range(30):
                with closing(memory._get_sync_session()) as session:
                    session.execute(
                        text("INSERT INTO lock_probe (value) VALUES (:value)"),
                        {"value": f"{worker}-{index}"},
                    )
                    session.commit()
        except Exception as exc:  # pragma: no cover - only runs when serialization breaks
            errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=_writer, args=(worker,)) for worker in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not any(thread.is_alive() for thread in threads), "session lock deadlocked"
    assert errors == []
    with closing(memory._get_sync_session()) as session:
        assert session.execute(text("SELECT COUNT(*) FROM lock_probe")).scalar() == 120


def test_legacy_in_memory_database_allows_nested_sessions_on_one_thread(isolated_memory_factory):
    """The sync driver's lock is re-entrant for nested sessions on one thread."""
    memory = isolated_memory_factory(db_path=":memory:")
    with closing(memory._get_sync_session()) as outer:
        with closing(memory._get_sync_session()) as inner:
            assert inner.execute(text("SELECT 1")).scalar() == 1
        assert outer.execute(text("SELECT 1")).scalar() == 1


def test_legacy_in_memory_session_close_is_idempotent(isolated_memory_factory):
    """A double close must not free the sync driver's lock for another thread."""
    memory = isolated_memory_factory(db_path=":memory:")
    session = memory._get_sync_session()
    session.close()
    session.close()

    assert not memory._connection_lock._is_owned()
    with closing(memory._get_sync_session()) as session:
        assert session.execute(text("SELECT 1")).scalar() == 1


def test_legacy_in_memory_session_discarded_without_close_frees_the_lock(isolated_memory_factory):
    """A discarded sync driver session must not stall other threads."""
    memory = isolated_memory_factory(db_path=":memory:")

    def _leak_a_session() -> None:
        memory._get_sync_session()

    _leak_a_session()
    gc.collect()

    assert not memory._connection_lock._is_owned()
    with closing(memory._get_sync_session()) as session:
        assert session.execute(text("SELECT 1")).scalar() == 1


async def test_file_backed_database_is_not_serialized_async(isolated_memory_factory):
    """File-backed databases get a connection per checkout, so they must not pay for the lock."""
    with tempfile.TemporaryDirectory() as temp_dir:
        memory = isolated_memory_factory(db_path=os.path.join(temp_dir, "locking.db"))
        assert memory._connection_lock is None
        # Windows cannot remove the temp directory while the engine still holds the file open.
        await memory.dispose_engine_async()


async def test_file_backed_sessions_use_30_second_busy_timeout_async(
    isolated_memory_factory: Callable[..., SQLiteMemory], tmp_path: Path
) -> None:
    memory = isolated_memory_factory(db_path=tmp_path / "busy-timeout.db", skip_schema_migration=True)

    with closing(memory._get_sync_session()) as session:
        assert session.execute(text("PRAGMA busy_timeout")).scalar_one() == 30_000
    async with await memory.get_session_async() as session:
        assert (await session.execute(text("PRAGMA busy_timeout"))).scalar_one() == 30_000


async def test_file_backed_scenario_writes_wait_for_another_connections_lock_async(
    isolated_memory_factory: Callable[..., SQLiteMemory], tmp_path: Path
) -> None:
    """Concurrent scenario writes wait in SQLite's busy handler rather than failing with ``database is locked``."""
    database = tmp_path / "contention.db"
    memory = isolated_memory_factory(db_path=database, _defer_initialization=True)
    await memory.initialize_async()
    scenario_target = TargetIdentifier(class_name="ScenarioTarget", class_module="tests.unit.memory")
    existing = make_scenario_result(objective_target_identifier=scenario_target, attack_results={})
    await memory.add_scenario_results_to_memory_async(scenario_results=[existing])
    inserted = make_scenario_result(objective_target_identifier=scenario_target, attack_results={})
    conversation = Conversation(
        conversation_id=str(uuid.uuid4()),
        target_identifier=TargetIdentifier(class_name="ContendedTarget", class_module="tests.unit.memory"),
    )
    loop = asyncio.get_running_loop()
    writing_connections: set[int] = set()
    all_writers_waiting = asyncio.Event()

    def record_write(connection_key: int) -> None:
        writing_connections.add(connection_key)
        if len(writing_connections) == 3:
            all_writers_waiting.set()

    def install_trace(*, dbapi_connection: Any, connection_record: Any, **kwargs: Any) -> None:
        connection_key = id(connection_record)

        def trace_statement(statement: str) -> None:
            if statement.startswith(("BEGIN IMMEDIATE", "INSERT", "UPDATE")):
                loop.call_soon_threadsafe(record_write, connection_key)

        dbapi_connection.run_async(lambda driver: driver.set_trace_callback(trace_statement))

    engine = memory._get_async_engine().sync_engine
    writers: list[asyncio.Task[None]] = []
    with closing(sqlite3.connect(database, isolation_level=None)) as holder:
        holder.execute("BEGIN IMMEDIATE")
        event.listen(engine, "checkout", install_trace, named=True)
        try:
            writers = [
                asyncio.create_task(memory.add_scenario_results_to_memory_async(scenario_results=[inserted])),
                asyncio.create_task(memory.add_conversation_to_memory_async(conversation=conversation)),
                asyncio.create_task(
                    memory.update_scenario_run_state_async(
                        scenario_result_id=str(existing.id), scenario_run_state=ScenarioRunState.COMPLETED
                    )
                ),
            ]
            await wait_for_event_async(event=all_writers_waiting, tasks=writers)
            assert not any(writer.done() for writer in writers)
            holder.execute("ROLLBACK")
            await wait_for_completion_async(future=asyncio.gather(*writers))
        finally:
            event.remove(engine, "checkout", install_trace)
            if holder.in_transaction:
                holder.execute("ROLLBACK")
            await settle_tasks_async(*writers)

    [updated] = await memory.get_scenario_results_async(scenario_result_ids=[str(existing.id)])
    assert updated.scenario_run_state == ScenarioRunState.COMPLETED
    stored_results = await memory.get_scenario_results_async(scenario_result_ids=[str(inserted.id)])
    assert [result.id for result in stored_results] == [inserted.id]
    stored_conversation = await memory.get_conversation_metadata_async(conversation_id=conversation.conversation_id)
    assert stored_conversation is not None
    assert stored_conversation.target_identifier == conversation.target_identifier


async def test_seed_list_substring_filters_after_reopening_database_async(
    isolated_memory_factory: Callable[..., SQLiteMemory], tmp_path: Path
) -> None:
    database = tmp_path / "seeds.db"
    memory = isolated_memory_factory(db_path=database, silent=True)
    try:
        await memory.add_seeds_to_memory_async(
            seeds=[
                SeedPrompt(value="match", authors=["\u00e9"], data_type="text"),
                SeedPrompt(value="literal", authors=[r"\u00e9"], data_type="text"),
            ],
            added_by="test",
        )
        async with await memory.get_session_async() as session:
            rows = (await session.execute(text("SELECT value, authors FROM SeedPromptEntries"))).all()
        assert dict(rows) == {"match": '["\\u00e9"]', "literal": '["\\\\u00e9"]'}
    finally:
        await memory.dispose_engine_async()

    reopened = isolated_memory_factory(db_path=database, skip_schema_migration=True)
    try:
        result = await reopened.get_seeds_async(authors=["\u00e9"])
        assert [seed.value for seed in result] == ["match"]
        assert await reopened.remove_seeds_from_memory_async(authors=["\u00e9"], exact=False) == 1
        assert [seed.value for seed in await reopened.get_seeds_async()] == ["literal"]
    finally:
        await reopened.dispose_engine_async()


async def test_get_message_pieces_filters_on_integer_prompt_metadata_async(sqlite_instance: SQLiteMemory) -> None:
    """An integer prompt_metadata value must be queryable.

    ``get_message_pieces_async`` types the filter as ``dict[str, str | int]`` and the
    targets store an int in that column on every request
    (``pyrit_target_request`` is set to 1), so filtering on one has to work.
    SQLite's JSON_EXTRACT keeps the JSON type of the stored value and never
    compares an integer against a text bind parameter, so stringifying the
    filter value cannot match. The seed path in the same module already leaves
    the value alone for this reason.
    """
    matching = MessagePiece(
        conversation_id=str(uuid.uuid4()),
        role="assistant",
        original_value="sent",
        prompt_metadata={"pyrit_target_request": 1},
    )
    other = MessagePiece(
        conversation_id=str(uuid.uuid4()),
        role="assistant",
        original_value="not sent",
        prompt_metadata={"pyrit_target_request": 0},
    )
    await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[matching, other])

    retrieved = await sqlite_instance.get_message_pieces_async(prompt_metadata={"pyrit_target_request": 1})

    assert len(retrieved) == 1
    assert retrieved[0].original_value == "sent"


async def test_prompt_metadata_bool_filter_matches_the_written_flag(sqlite_instance: SQLiteMemory):
    """Filtering on the truncated flag MessagePiece.mark_as_truncated writes returns only flagged pieces."""
    truncated = MessagePiece(
        conversation_id=str(uuid.uuid4()),
        role="assistant",
        original_value="cut off",
    )
    truncated.mark_as_truncated()
    plain = MessagePiece(
        conversation_id=str(uuid.uuid4()),
        role="assistant",
        original_value="complete",
    )
    await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[truncated, plain])

    retrieved = await sqlite_instance.get_message_pieces_async(prompt_metadata={"truncated": True})

    assert [piece.original_value for piece in retrieved] == ["cut off"]
    assert await sqlite_instance.get_message_pieces_async(prompt_metadata={"truncated": False}) == []


_METADATA_KIND_VALUES = {
    "json-true": True,
    "json-false": False,
    "json-int-1": 1,
    "json-int-0": 0,
    "json-real-1": 1.0,
    "json-str-1": "1",
}

_METADATA_KIND_CASES = [
    (True, ["json-true"]),
    (False, ["json-false"]),
    (1, ["json-int-1"]),
    (0, ["json-int-0"]),
    ("1", ["json-str-1"]),
]


@pytest.mark.parametrize("filter_value, expected", _METADATA_KIND_CASES)
async def test_prompt_metadata_filter_matches_only_its_own_json_kind_async(
    *, sqlite_instance: SQLiteMemory, filter_value: str | int, expected: list[str]
) -> None:
    # json_each() reports JSON true as 1 and false as 0, so the value alone can't tell a bool from a number.
    await sqlite_instance.add_message_pieces_to_memory_async(
        message_pieces=[
            MessagePiece(
                conversation_id=str(uuid.uuid4()), role="user", original_value=name, prompt_metadata={"flag": value}
            )
            for name, value in _METADATA_KIND_VALUES.items()
        ]
    )

    retrieved = await sqlite_instance.get_message_pieces_async(prompt_metadata={"flag": filter_value})

    assert [piece.original_value for piece in retrieved] == expected


@pytest.mark.parametrize("filter_value, expected", _METADATA_KIND_CASES)
async def test_seed_metadata_filter_matches_only_its_own_json_kind_async(
    *, sqlite_instance: SQLiteMemory, filter_value: str | int, expected: list[str]
) -> None:
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            SeedPrompt(value=name, data_type="text", metadata={"flag": value})
            for name, value in _METADATA_KIND_VALUES.items()
        ],
        added_by="test",
    )

    retrieved = await sqlite_instance.get_seeds_async(metadata={"flag": filter_value})

    assert [seed.value for seed in retrieved] == expected


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"property_path": "$.label", "value": "éthique"}, 1),
        ({"property_path": "$.label", "value": "ÉTHIQUE"}, 1),
        ({"property_path": "$.label", "value": "éth", "partial_match": True}, 1),
        ({"property_path": "$.label", "value": "éthique", "case_sensitive": True}, 0),
        ({"property_path": "$.label", "value": "ethique"}, 0),
        ({"property_path": "$.items", "array_element_path": "$.name", "array_to_match": ["ÜBERWACHUNG", "fraud"]}, 1),
        ({"property_path": "$.items", "array_element_path": "$.name", "array_to_match": ["überwachung", "missing"]}, 0),
    ],
)
async def test_json_match_conditions_fold_non_ascii_case_async(
    sqlite_instance: SQLiteMemory, kwargs: dict[str, object], expected: int
) -> None:
    piece = MessagePiece(
        conversation_id=str(uuid.uuid4()),
        role="assistant",
        original_value="stored",
        prompt_metadata={"label": "ÉTHIQUE", "items": [{"name": "Überwachung"}, {"name": "Fraud"}]},
    )
    await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[piece])

    match = (
        sqlite_instance._get_condition_json_array_match
        if "array_to_match" in kwargs
        else sqlite_instance._get_condition_json_property_match
    )
    condition = match(json_column=PromptMemoryEntry.prompt_metadata, **kwargs)
    async with await sqlite_instance.get_session_async() as session:
        rows = (await session.execute(select(PromptMemoryEntry.id).where(condition))).all()
    assert len(rows) == expected


async def test_seed_metadata_filter_accepts_keys_with_special_characters(
    sqlite_instance: SQLiteMemory,
) -> None:
    """Metadata filter keys with dots or hyphens stay one literal key (#3179)."""
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            SeedPrompt(value="dotted", data_type="text", dataset_name="t", metadata={"a.b": "v1"}),
            SeedPrompt(value="nested", data_type="text", dataset_name="t", metadata={"a": {"b": "v1"}}),
            SeedPrompt(value="hyphen", data_type="text", dataset_name="t", metadata={"prompt-type": "v2"}),
        ],
        added_by="test",
    )

    dotted = await sqlite_instance.get_seeds_async(metadata={"a.b": "v1"})
    assert [seed.value for seed in dotted] == ["dotted"]

    hyphen = await sqlite_instance.get_seeds_async(metadata={"prompt-type": "v2"})
    assert [seed.value for seed in hyphen] == ["hyphen"]


async def test_message_piece_metadata_filter_accepts_keys_with_special_characters(
    sqlite_instance: SQLiteMemory,
) -> None:
    """Prompt metadata filters on message pieces match literal dotted keys (#3179)."""
    dotted = MessagePiece(
        conversation_id=str(uuid.uuid4()),
        role="assistant",
        original_value="dotted",
        prompt_metadata={"request.id": "r1"},
    )
    nested = MessagePiece(
        conversation_id=str(uuid.uuid4()),
        role="assistant",
        original_value="nested",
        prompt_metadata={"request": {"id": "r1"}},
    )
    await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[dotted, nested])

    retrieved = await sqlite_instance.get_message_pieces_async(prompt_metadata={"request.id": "r1"})

    assert len(retrieved) == 1
    assert retrieved[0].original_value == "dotted"


@pytest.mark.parametrize("key", ['a"."b', 'a"b', r"a\b", "a.b", "prompt-type", "two words", "", " ", "\u00e9 "])
@pytest.mark.parametrize("value", ["1", 1])
@pytest.mark.parametrize("remove_groups", [False, True])
async def test_metadata_filters_match_literal_keys_after_reopening_async(
    *,
    isolated_memory_factory: Callable[..., SQLiteMemory],
    tmp_path: Path,
    key: str,
    value: str | int,
    remove_groups: bool,
) -> None:
    database = tmp_path / "metadata.db"
    memory = isolated_memory_factory(db_path=database, silent=True)
    group_id = uuid.uuid4()
    metadata = {key: value, "selected": 1}
    seeds = [
        SeedPrompt(
            value="literal", data_type="text", metadata=metadata, prompt_group_id=group_id, sequence=0, role="user"
        ),
        SeedPrompt(value="companion", data_type="text", prompt_group_id=group_id, sequence=1, role="assistant"),
        SeedPrompt(value="nested", data_type="text", metadata={"a": {"b": value}, "selected": 1}),
        SeedPrompt(value="wrong-value", data_type="text", metadata={key: 1 if value == "1" else "1", "selected": 1}),
        SeedPrompt(value="wrong-flag", data_type="text", metadata={key: value, "selected": 0}),
        SeedPrompt(value="trailing-space", data_type="text", metadata={f"{key} ": value, "selected": 1}),
        SeedPrompt(value="other", data_type="text", metadata={"other": value, "selected": 1}),
    ]
    pieces = [
        MessagePiece(
            conversation_id=str(uuid.uuid4()),
            role="assistant",
            original_value=seed.value,
            prompt_metadata=seed.metadata or {},
        )
        for seed in seeds
    ]
    try:
        await memory.add_seeds_to_memory_async(seeds=seeds, added_by="test")
        await memory.add_message_pieces_to_memory_async(message_pieces=pieces)
    finally:
        await memory.dispose_engine_async()

    reopened = isolated_memory_factory(db_path=database, skip_schema_migration=True)
    try:
        matching_seeds = await reopened.get_seeds_async(metadata=metadata)
        assert [seed.value for seed in matching_seeds] == ["literal"]
        matching_pieces = await reopened.get_message_pieces_async(prompt_metadata=metadata)
        assert [piece.original_value for piece in matching_pieces] == ["literal"]
        matching_groups = await reopened.get_seed_groups_async(metadata=metadata)
        assert len(matching_groups) == 1
        assert sorted(seed.value for seed in matching_groups[0].seeds) == ["companion", "literal"]

        if remove_groups:
            assert await reopened.remove_seed_groups_from_memory_async(metadata=metadata) == 2
        else:
            assert await reopened.remove_seeds_from_memory_async(metadata=metadata) == 1
        expected_remaining = {"nested", "wrong-value", "wrong-flag", "trailing-space", "other"}
        if not remove_groups:
            expected_remaining.add("companion")
        assert {seed.value for seed in await reopened.get_seeds_async()} == expected_remaining
        assert [
            piece.original_value for piece in await reopened.get_message_pieces_async(prompt_metadata=metadata)
        ] == ["literal"]
    finally:
        await reopened.dispose_engine_async()


async def test_attempt_seed_key_lists_seed_hashes_in_seed_order(sqlite_instance: SQLiteMemory) -> None:
    seed_group = AttackSeedGroup(
        seeds=[SeedObjective(value="objective"), *(SeedPrompt(value=f"prompt {index}") for index in range(4))]
    )
    identifier = AtomicAttackIdentifier.build(
        attack_identifier=ComponentIdentifier(class_name="TestAttack", class_module="tests"), seed_group=seed_group
    )
    expected = [seed.hash for seed in identifier.seed_identifiers]
    # Seeds whose hashes sort differently from their positions show the key follows position.
    assert expected != sorted(expected)
    result = AttackResult(conversation_id="conversation", objective="objective", atomic_attack_identifier=identifier)
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[result])

    seed_key = sqlite_instance._get_scenario_attempt_unit_expressions()[3]
    with closing(sqlite_instance._get_session()) as session:
        key = session.execute(select(seed_key).select_from(AttackResultEntry)).scalar_one()

    assert key == ",".join(expected)
