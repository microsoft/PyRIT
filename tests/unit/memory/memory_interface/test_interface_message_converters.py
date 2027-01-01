# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Message pieces keep the converters they applied only in ConverterIdentifiers."""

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
    ConverterIdentifier,
    IdentifierFilter,
    IdentifierType,
    MessagePiece,
    TargetIdentifier,
)


def _converter(class_name: str = "Base64Converter", **options) -> ConverterIdentifier:
    return ConverterIdentifier(
        class_name=class_name,
        class_module="pyrit.prompt_converter",
        supported_input_types=["text"],
        supported_output_types=["text"],
        **options,
    )


async def _add_piece(memory: MemoryInterface, *converters: ComponentIdentifier) -> MessagePiece:
    piece = MessagePiece(
        role="user", original_value="hello", conversation_id=str(uuid.uuid4()), converter_identifiers=list(converters)
    )
    await memory.add_message_pieces_to_memory_async(message_pieces=[piece])
    return piece


async def _read_converters(memory: MemoryInterface, piece: MessagePiece) -> list[ComponentIdentifier]:
    (stored,) = await memory.get_message_pieces_async(prompt_ids=[piece.id])
    return stored.converter_identifiers


async def _filtered_piece_ids(memory: MemoryInterface, *identifier_filters: IdentifierFilter) -> set[uuid.UUID]:
    pieces = await memory.get_message_pieces_async(identifier_filters=list(identifier_filters))
    return {piece.id for piece in pieces}


def _converter_filter(element_path: str, value: str) -> IdentifierFilter:
    return IdentifierFilter(
        identifier_type=IdentifierType.CONVERTER, property_path="$", array_element_path=element_path, value=value
    )


async def test_pieces_link_their_converters_in_order_instead_of_storing_them(sqlite_instance: MemoryInterface):
    base64, rot13 = _converter(), _converter("ROT13Converter")

    piece = await _add_piece(sqlite_instance, base64, rot13, base64)

    with sqlite_instance.engine.connect() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("PromptMemoryEntries")}
        links = connection.execute(
            text('SELECT position, converter_identifier_hash FROM "PromptConverterIdentifiers" ORDER BY position')
        ).all()
    assert "converter_identifiers" not in columns
    assert [tuple(link) for link in links] == [(0, base64.hash), (1, rot13.hash), (2, base64.hash)]
    stored = await _read_converters(sqlite_instance, piece)
    assert [converter.model_dump() for converter in stored] == [
        converter.model_dump() for converter in (base64, rot13, base64)
    ]


async def test_converter_children_read_back_from_the_linked_row(sqlite_instance: MemoryInterface):
    target = TargetIdentifier(class_name="OpenAIChatTarget", class_module="pyrit.prompt_target", model_name="gpt-4o")
    converter = _converter("TranslationConverter", converter_target=target, sub_converter=_converter())

    piece = await _add_piece(sqlite_instance, converter)

    (stored,) = await _read_converters(sqlite_instance, piece)
    assert stored.model_dump() == converter.model_dump()


@pytest.mark.parametrize(
    "converter",
    [
        # Legacy shape: the nested target sits at the top level, and the typed projection moves it to children.
        ComponentIdentifier.model_validate(
            {
                "class_name": "TranslationConverter",
                "class_module": "pyrit.prompt_converter",
                "language": "fr",
                "converter_target": {"class_name": "OpenAIChatTarget", "class_module": "pyrit.prompt_target"},
            }
        ),
        # The typed projection coerces the target's temperature 0 to 0.0.
        ComponentIdentifier(
            class_name="TranslationConverter",
            class_module="pyrit.prompt_converter",
            params={"language": "fr"},
            children={
                "converter_target": ComponentIdentifier(
                    class_name="OpenAIChatTarget", class_module="pyrit.prompt_target", params={"temperature": 0}
                )
            },
        ),
    ],
    ids=["legacy-shape", "temperature-0-target"],
)
async def test_pieces_link_the_typed_converter_row_they_store(
    sqlite_instance: MemoryInterface, converter: ComponentIdentifier
):
    stored_converter = ConverterIdentifier.from_component_identifier(converter)
    assert stored_converter.hash != converter.hash

    piece = await _add_piece(sqlite_instance, converter)

    with sqlite_instance.engine.connect() as connection:
        link = connection.execute(
            text('SELECT converter_identifier_hash FROM "PromptConverterIdentifiers"')
        ).scalar_one()
    assert link == stored_converter.hash
    (stored,) = await _read_converters(sqlite_instance, piece)
    assert stored == stored_converter


async def test_pieces_without_converters_read_back_an_empty_list(sqlite_instance: MemoryInterface):
    piece = await _add_piece(sqlite_instance)

    assert await _read_converters(sqlite_instance, piece) == []


async def test_reading_a_page_of_pieces_loads_their_converters_in_one_batch(sqlite_instance: MemoryInterface):
    for index in range(12):
        await _add_piece(
            sqlite_instance, _converter(f"Converter{index % 3}"), _converter("Composite", sub_converter=_converter())
        )
    converter_queries: list[str] = []

    def record(conn, cursor, statement, parameters, context, executemany):
        if "ConverterIdentifiers" in statement:
            converter_queries.append(statement)

    event.listen(Engine, "before_cursor_execute", record)
    try:
        pieces = await sqlite_instance.get_message_pieces_async()
    finally:
        event.remove(Engine, "before_cursor_execute", record)

    assert len(pieces) == 12
    assert {piece.converter_identifiers[0].class_name for piece in pieces} == {"Converter0", "Converter1", "Converter2"}
    # One query reads every link, and one reads the distinct identifier rows they name.
    assert len(converter_queries) == 2


async def test_piece_read_fails_when_a_linked_converter_row_is_missing(sqlite_instance: MemoryInterface):
    piece = await _add_piece(sqlite_instance, _converter())
    with sqlite_instance.engine.begin() as connection:
        connection.execute(text('DELETE FROM "ConverterIdentifiers"'))

    with pytest.raises(MemoryDataException, match="ConverterIdentifiers row is missing"):
        await _read_converters(sqlite_instance, piece)


@pytest.mark.parametrize("document", [None, "{}"], ids=["null", "empty"])
async def test_piece_read_fails_when_a_linked_converter_row_has_no_identifier_json(
    sqlite_instance: MemoryInterface, document: str | None
):
    base64, rot13 = _converter(), _converter("ROT13Converter")
    piece = await _add_piece(sqlite_instance, base64, rot13)
    with sqlite_instance.engine.begin() as connection:
        connection.execute(
            text('UPDATE "ConverterIdentifiers" SET identifier_json = :document WHERE hash = :hash'),
            {"document": document, "hash": base64.hash},
        )

    # Dropping the converter would report a piece that applied only ROT13Converter.
    with pytest.raises(MemoryDataException, match="at position 0, but that ConverterIdentifiers row has no identifier"):
        await _read_converters(sqlite_instance, piece)


async def test_converters_read_back_with_the_version_that_wrote_each_piece(sqlite_instance: MemoryInterface):
    # Both pieces link one identifier row, which the older writer created with its own version.
    with patch.object(pyrit, "__version__", "1.0.0"):
        older = await _add_piece(sqlite_instance, _converter(pyrit_version="1.0.0"))
    newer = await _add_piece(sqlite_instance, _converter())

    assert [converter.pyrit_version for converter in await _read_converters(sqlite_instance, older)] == ["1.0.0"]
    assert [converter.pyrit_version for converter in await _read_converters(sqlite_instance, newer)] == [
        pyrit.__version__
    ]


async def test_converter_filters_match_pieces_that_applied_a_matching_converter(sqlite_instance: MemoryInterface):
    base64, rot13 = _converter(), _converter("ROT13Converter")
    only_base64 = await _add_piece(sqlite_instance, base64)
    both = await _add_piece(sqlite_instance, rot13, base64)
    only_rot13 = await _add_piece(sqlite_instance, rot13, rot13)
    await _add_piece(sqlite_instance)

    assert await _filtered_piece_ids(sqlite_instance, _converter_filter("$.class_name", "base64converter")) == {
        only_base64.id,
        both.id,
    }
    assert await _filtered_piece_ids(sqlite_instance, _converter_filter("$.hash", rot13.hash)) == {
        both.id,
        only_rot13.id,
    }
    assert await _filtered_piece_ids(
        sqlite_instance,
        _converter_filter("$.class_name", "Base64Converter"),
        _converter_filter("$.class_name", "ROT13Converter"),
    ) == {both.id}


async def test_converter_filters_match_converter_children(sqlite_instance: MemoryInterface):
    target = TargetIdentifier(class_name="OpenAIChatTarget", class_module="pyrit.prompt_target", model_name="gpt-4o")
    translated = await _add_piece(sqlite_instance, _converter("TranslationConverter", converter_target=target))
    await _add_piece(sqlite_instance, _converter())

    matched = await _filtered_piece_ids(
        sqlite_instance, _converter_filter("$.children.converter_target.model_name", "gpt-4o")
    )

    assert matched == {translated.id}


async def test_converter_pyrit_version_filter_matches_the_version_that_wrote_each_piece(
    sqlite_instance: MemoryInterface,
):
    with patch.object(pyrit, "__version__", "1.0.0"):
        older = await _add_piece(sqlite_instance, _converter(pyrit_version="1.0.0"))
        await _add_piece(sqlite_instance)
    newer = await _add_piece(sqlite_instance, _converter())
    await _add_piece(sqlite_instance)

    older_matches = await _filtered_piece_ids(sqlite_instance, _converter_filter("$.pyrit_version", "1.0.0"))
    newer_matches = await _filtered_piece_ids(sqlite_instance, _converter_filter("$.pyrit_version", pyrit.__version__))

    assert older_matches == {older.id}
    assert newer_matches == {newer.id}


async def test_converter_eval_hash_filter_matches_no_piece(sqlite_instance: MemoryInterface):
    # Converters carry no eval hash, so as with the inline lists, no piece matches one.
    converter = _converter()
    await _add_piece(sqlite_instance, converter)

    assert await _filtered_piece_ids(sqlite_instance, _converter_filter("$.eval_hash", converter.hash)) == set()


@pytest.mark.parametrize(
    ("property_path", "array_element_path"),
    [("$.class_name", None), ("$[0]", "$.class_name")],
)
async def test_converter_filters_must_address_each_converter(
    sqlite_instance: MemoryInterface, property_path: str, array_element_path: str | None
):
    identifier_filter = IdentifierFilter(
        identifier_type=IdentifierType.CONVERTER,
        property_path=property_path,
        array_element_path=array_element_path,
        value="Base64Converter",
    )

    with pytest.raises(ValueError, match="property_path='\\$'"):
        await sqlite_instance.get_message_pieces_async(identifier_filters=[identifier_filter])
