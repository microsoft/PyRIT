# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Conversations keep their target identifier only in TargetIdentifiers."""

import uuid
from unittest.mock import patch

import pytest
from sqlalchemy import event, inspect, text
from sqlalchemy.engine import Engine

import pyrit
from pyrit.exceptions.memory_exception import MemoryDataException
from pyrit.memory import MemoryInterface
from pyrit.models import (
    ComponentIdentifier,
    Conversation,
    IdentifierFilter,
    IdentifierType,
    MessagePiece,
    TargetIdentifier,
)


def _target(model_name: str = "gpt-4o", *, pyrit_version: str = pyrit.__version__) -> ComponentIdentifier:
    return ComponentIdentifier(
        class_name="OpenAIChatTarget",
        class_module="pyrit.prompt_target",
        params={"endpoint": "https://example.invalid/openai/v1", "model_name": model_name},
        pyrit_version=pyrit_version,
    )


async def _register(
    memory: MemoryInterface, target: ComponentIdentifier | None, *, attack_result_id: str | None = None
) -> str:
    """Register a conversation with one message and return its ID."""
    conversation_id = str(uuid.uuid4())
    await memory.add_conversation_to_memory_async(
        conversation=Conversation(
            conversation_id=conversation_id, target_identifier=target, attack_result_id=attack_result_id
        )
    )
    await memory.add_message_pieces_to_memory_async(
        message_pieces=[MessagePiece(role="user", original_value="hello", conversation_id=conversation_id)]
    )
    return conversation_id


async def _filtered_conversation_ids(memory: MemoryInterface, *identifier_filters: IdentifierFilter) -> set[str | None]:
    pieces = await memory.get_message_pieces_async(identifier_filters=list(identifier_filters))
    return {piece.conversation_id for piece in pieces}


def _target_filter(property_path: str, value: str, **options) -> IdentifierFilter:
    return IdentifierFilter(identifier_type=IdentifierType.TARGET, property_path=property_path, value=value, **options)


async def test_conversation_rows_store_the_link_instead_of_the_identifier(sqlite_instance: MemoryInterface):
    target = _target()

    conversation_id = await _register(sqlite_instance, target)

    with sqlite_instance.engine.connect() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("Conversations")}
        link = connection.execute(
            text('SELECT target_identifier_hash FROM "Conversations" WHERE conversation_id = :id'),
            {"id": conversation_id},
        ).scalar_one()
    assert "target_identifier" not in columns
    assert link == target.hash
    stored = await sqlite_instance.get_conversation_metadata_async(conversation_id=conversation_id)
    assert stored.target_identifier == target
    assert stored.target_identifier.model_dump() == target.model_dump()


async def test_conversation_links_the_typed_target_row_it_stores(sqlite_instance: MemoryInterface):
    # The typed projection coerces temperature 0 to 0.0, so it hashes differently from this identifier.
    target = ComponentIdentifier(
        class_name="OpenAIChatTarget",
        class_module="pyrit.prompt_target",
        params={"model_name": "gpt-4o", "temperature": 0},
    )
    stored_target = TargetIdentifier.from_component_identifier(target)
    assert stored_target.hash != target.hash

    conversation_id = await _register(sqlite_instance, target)
    await sqlite_instance.add_conversation_to_memory_async(
        conversation=Conversation(conversation_id=conversation_id, target_identifier=target)
    )
    copy_id = await sqlite_instance.duplicate_conversation_async(conversation_id=conversation_id)

    with sqlite_instance.engine.connect() as connection:
        links = connection.execute(text('SELECT target_identifier_hash FROM "Conversations"')).scalars().all()
        rows = connection.execute(text('SELECT hash FROM "TargetIdentifiers"')).scalars().all()
    assert links == [stored_target.hash, stored_target.hash]
    assert rows == [stored_target.hash]
    for stored_id in (conversation_id, copy_id):
        stored = await sqlite_instance.get_conversation_metadata_async(conversation_id=stored_id)
        assert stored.target_identifier == stored_target
        assert stored.target_identifier.params["temperature"] == 0


async def test_conversation_without_target_reads_back_without_identifier(sqlite_instance: MemoryInterface):
    conversation_id = await _register(sqlite_instance, None)

    stored = await sqlite_instance.get_conversation_metadata_async(conversation_id=conversation_id)

    assert stored.target_identifier is None


async def test_attack_result_conversations_load_targets_in_one_query(sqlite_instance: MemoryInterface):
    attack_result_id = str(uuid.uuid4())
    for model_name in ("a", "b", "c"):
        for _ in range(4):
            await _register(sqlite_instance, _target(model_name), attack_result_id=attack_result_id)
    identifier_queries: list[str] = []

    def record(conn, cursor, statement, parameters, context, executemany):
        if 'FROM "TargetIdentifiers"' in statement:
            identifier_queries.append(statement)

    event.listen(Engine, "before_cursor_execute", record)
    try:
        stored = await sqlite_instance.get_attack_result_conversations_async(attack_result_id=attack_result_id)
    finally:
        event.remove(Engine, "before_cursor_execute", record)

    assert len(stored) == 12
    assert {conversation.target_identifier.params["model_name"] for conversation in stored} == {"a", "b", "c"}
    assert len(identifier_queries) == 1


async def test_reregistering_the_same_target_reads_no_identifier_row(sqlite_instance: MemoryInterface):
    target = _target()
    conversation_id = await _register(sqlite_instance, target)
    identifier_queries: list[str] = []

    def record(conn, cursor, statement, parameters, context, executemany):
        if 'FROM "TargetIdentifiers"' in statement:
            identifier_queries.append(statement)

    event.listen(Engine, "before_cursor_execute", record)
    try:
        await sqlite_instance.add_conversation_to_memory_async(
            conversation=Conversation(conversation_id=conversation_id, target_identifier=target)
        )
    finally:
        event.remove(Engine, "before_cursor_execute", record)

    assert identifier_queries == []


async def test_reregistering_compares_the_stored_identifier_when_links_differ(sqlite_instance: MemoryInterface):
    # A row linked under a hash other than the identifier's own, as legacy rows can be, still holds an equal target.
    target = _target()
    conversation_id = await _register(sqlite_instance, None)
    linked_hash = "f" * 64
    with sqlite_instance.engine.begin() as connection:
        connection.execute(
            text(
                'INSERT INTO "TargetIdentifiers" (hash, class_name, class_module, identifier_json, pyrit_version) '
                "VALUES (:hash, 'OpenAIChatTarget', 'pyrit.prompt_target', :json, :version)"
            ),
            {"hash": linked_hash, "json": target.model_dump_json(), "version": pyrit.__version__},
        )
        connection.execute(
            text('UPDATE "Conversations" SET target_identifier_hash = :hash WHERE conversation_id = :id'),
            {"hash": linked_hash, "id": conversation_id},
        )

    await sqlite_instance.add_conversation_to_memory_async(
        conversation=Conversation(conversation_id=conversation_id, target_identifier=target)
    )
    with pytest.raises(ValueError, match="already registered with a different target"):
        await sqlite_instance.add_conversation_to_memory_async(
            conversation=Conversation(conversation_id=conversation_id, target_identifier=_target("phi-4"))
        )


async def test_conversation_read_fails_when_linked_identifier_row_is_missing(sqlite_instance: MemoryInterface):
    conversation_id = await _register(sqlite_instance, _target())
    with sqlite_instance.engine.begin() as connection:
        connection.execute(text('DELETE FROM "TargetIdentifiers"'))

    with pytest.raises(MemoryDataException, match="TargetIdentifiers row is missing"):
        await sqlite_instance.get_conversation_metadata_async(conversation_id=conversation_id)


async def test_target_filters_match_through_identifier_rows(sqlite_instance: MemoryInterface):
    gpt = await _register(sqlite_instance, _target("gpt-4o"))
    await _register(sqlite_instance, _target("phi-4"))
    await _register(sqlite_instance, None)

    matched = await _filtered_conversation_ids(
        sqlite_instance,
        _target_filter("$.model_name", "GPT-4O"),
        _target_filter("$.class_name", "chat", partial_match=True),
    )

    assert matched == {gpt}


async def test_pyrit_version_filter_matches_the_version_that_wrote_each_conversation(
    sqlite_instance: MemoryInterface,
):
    # Both conversations share one identifier row, which the older writer created with its own version.
    with patch.object(pyrit, "__version__", "1.0.0"):
        older = await _register(sqlite_instance, _target(pyrit_version="1.0.0"))
        await _register(sqlite_instance, None)
    newer = await _register(sqlite_instance, _target())

    older_matches = await _filtered_conversation_ids(sqlite_instance, _target_filter("$.pyrit_version", "1.0.0"))
    newer_matches = await _filtered_conversation_ids(
        sqlite_instance, _target_filter("$.pyrit_version", pyrit.__version__)
    )

    assert older_matches == {older}
    assert newer_matches == {newer}


async def test_pyrit_version_filter_rejects_array_element_path(sqlite_instance: MemoryInterface):
    with pytest.raises(ValueError, match="not an array"):
        await sqlite_instance.get_message_pieces_async(
            identifier_filters=[_target_filter("$.pyrit_version", "1.0.0", array_element_path="$.value")]
        )
