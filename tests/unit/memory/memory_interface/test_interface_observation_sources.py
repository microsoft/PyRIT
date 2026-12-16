# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Observations keep their source identifier only in ObservationSourceIdentifiers."""

from unittest.mock import patch

import pytest
from sqlalchemy import event, inspect, text
from sqlalchemy.engine import Engine

import pyrit
from pyrit.exceptions.memory_exception import MemoryDataException
from pyrit.memory import MemoryInterface
from pyrit.models import (
    Acquisition,
    ComponentIdentifier,
    Observation,
    Score,
    ToolEventsObservationPayload,
    TraceCoverage,
    TraceScorable,
)

_SCOPE = TraceScorable(trace_ids=("1" * 32,))
_CONVERTER = ComponentIdentifier(
    class_name="FencedCodeConverter",
    class_module="pyrit.converter",
    params={"languages": ["py"], "supported_input_types": ["text"], "supported_output_types": ["text"]},
)


def _trace_source(max_spans: int = 100) -> ComponentIdentifier:
    return ComponentIdentifier(
        class_name="OtelTraceSource",
        class_module="pyrit.score.observation.otel_trace_source",
        params={"max_spans": max_spans},
        children={
            "trace_client": ComponentIdentifier(
                class_name="InMemoryTraceClient", class_module="pyrit.score.observation"
            )
        },
    )


def _program_source(converter: ComponentIdentifier = _CONVERTER) -> ComponentIdentifier:
    return ComponentIdentifier(
        class_name="ProgramExecutionSource",
        class_module="pyrit.score.observation.program_execution_source",
        params={"acquisition_version": 3},
        children={
            "client": ComponentIdentifier(class_name="DockerExecutionClient", class_module="pyrit._code_execution"),
            "message_program_converter": converter,
        },
    )


def _observation(source: ComponentIdentifier) -> Observation:
    return Observation(
        source_identifier=source,
        acquisition=Acquisition.UNAVAILABLE,
        scorable=_SCOPE,
        payload=ToolEventsObservationPayload(scope=_SCOPE, coverage=TraceCoverage(reasons=("no spans",))),
    )


async def _store(memory: MemoryInterface, *observations: Observation) -> None:
    score = Score(
        score_value="true",
        score_type="true_false",
        scorable=_SCOPE,
        observation_ids=[observation.id for observation in observations],
    )
    await memory.add_scores_to_memory_async(scores=[score], observations=list(observations))


async def test_observation_rows_store_the_link_instead_of_the_identifier(sqlite_instance: MemoryInterface):
    source = _trace_source()
    observation = _observation(source)

    await _store(sqlite_instance, observation)

    with sqlite_instance.engine.connect() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("ObservationEntries")}
        link = connection.execute(text('SELECT source_identifier_hash FROM "ObservationEntries"')).scalar_one()
    assert "source_identifier" not in columns
    assert link == source.hash
    (stored,) = await sqlite_instance.get_observations_async(observation_ids=[observation.id])
    assert stored.source_identifier == source
    assert stored.source_identifier.model_dump() == source.model_dump()


@pytest.mark.parametrize("temperature", [None, 0], ids=["no-target", "temperature-0-target"])
async def test_program_source_is_stored_as_it_is_with_its_converter(
    sqlite_instance: MemoryInterface, temperature: int | None
):
    converter = _CONVERTER
    if temperature is not None:
        # A typed projection would coerce this to 0.0 and hash differently from the source it stores.
        target = ComponentIdentifier(
            class_name="OpenAIChatTarget", class_module="pyrit.prompt_target", params={"temperature": temperature}
        )
        converter = ComponentIdentifier(
            class_name="LLMGenericTextConverter", class_module="pyrit.converter", children={"converter_target": target}
        )
    source = _program_source(converter)
    observation = _observation(source)

    await _store(sqlite_instance, observation)

    with sqlite_instance.engine.connect() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("ObservationSourceIdentifiers")}
        source_hash = connection.execute(text('SELECT hash FROM "ObservationSourceIdentifiers"')).scalar_one()
        converter_rows = connection.execute(text('SELECT COUNT(*) FROM "ConverterIdentifiers"')).scalar_one()
    assert columns == {"hash", "class_name", "class_module", "identifier_json", "pyrit_version"}
    assert source_hash == source.hash
    assert converter_rows == 0
    (stored,) = await sqlite_instance.get_observations_async(observation_ids=[observation.id])
    assert stored.source_identifier == source
    assert stored.source_identifier.model_dump() == source.model_dump()


async def test_get_observations_loads_source_identifiers_in_one_query(sqlite_instance: MemoryInterface):
    observations = [_observation(_trace_source(max_spans)) for max_spans in (1, 2, 3) for _ in range(4)]
    await _store(sqlite_instance, *observations)
    identifier_queries: list[str] = []

    def record(conn, cursor, statement, parameters, context, executemany):
        if 'FROM "ObservationSourceIdentifiers"' in statement:
            identifier_queries.append(statement)

    event.listen(Engine, "before_cursor_execute", record)
    try:
        stored = await sqlite_instance.get_observations_async(
            observation_ids=[observation.id for observation in observations]
        )
    finally:
        event.remove(Engine, "before_cursor_execute", record)

    assert len(stored) == 12
    assert {observation.source_identifier.params["max_spans"] for observation in stored} == {1, 2, 3}
    assert len(identifier_queries) == 1


async def test_get_observations_fails_when_linked_source_row_is_missing(sqlite_instance: MemoryInterface):
    observation = _observation(_trace_source())
    await _store(sqlite_instance, observation)
    with sqlite_instance.engine.begin() as connection:
        connection.execute(text('DELETE FROM "ObservationSourceIdentifiers"'))

    with pytest.raises(MemoryDataException, match="ObservationSourceIdentifiers row is missing"):
        await sqlite_instance.get_observations_async(observation_ids=[observation.id])


async def test_observations_sharing_a_source_read_the_version_that_wrote_each(sqlite_instance: MemoryInterface):
    # Replaying a judgment compares the version its source identifier reads back with, which is
    # stamped per observation; the shared identifier row keeps only its first writer's.
    source = _trace_source()
    older = _observation(source)
    with patch.object(pyrit, "__version__", "1.0.0"):
        await _store(sqlite_instance, older)
    current = _observation(source)
    await _store(sqlite_instance, current)

    stored = await sqlite_instance.get_observations_async(observation_ids=[older.id, current.id])

    with sqlite_instance.engine.connect() as connection:
        identifier_rows = connection.execute(text('SELECT COUNT(*) FROM "ObservationSourceIdentifiers"')).scalar_one()
    assert identifier_rows == 1
    assert [observation.source_identifier.pyrit_version for observation in stored] == ["1.0.0", pyrit.__version__]
    # The source's children report the same version as the source.
    assert [observation.source_identifier.children["trace_client"].pyrit_version for observation in stored] == [
        "1.0.0",
        pyrit.__version__,
    ]


async def test_observations_sharing_a_source_read_its_first_eval_hash(sqlite_instance: MemoryInterface):
    # No reader or filter compares an observation source's eval hash, so it is not stamped per
    # observation: a judging scorer's later eval hash reads back as the one stored first.
    first = _observation(_trace_source().with_eval_hash("a" * 64))
    later = _observation(_trace_source().with_eval_hash("b" * 64))
    await _store(sqlite_instance, first)
    await _store(sqlite_instance, later)

    stored = await sqlite_instance.get_observations_async(observation_ids=[first.id, later.id])

    assert [observation.source_identifier for observation in stored] == [first.source_identifier] * 2
    assert [observation.source_identifier.eval_hash for observation in stored] == ["a" * 64] * 2
