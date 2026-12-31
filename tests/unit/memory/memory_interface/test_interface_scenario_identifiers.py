# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Scenario results store their identifiers only in the identifier tables, reached by hash links."""

import pytest
from sqlalchemy import event, inspect, text
from sqlalchemy.engine import Engine
from unit.mocks import get_mock_scorer_identifier, get_mock_target_identifier, make_scenario_result

from pyrit.exceptions.memory_exception import MemoryDataException
from pyrit.memory import MemoryInterface
from pyrit.models import (
    IdentifierFilter,
    IdentifierType,
    ScenarioResult,
    ScorerEvaluationIdentifier,
)

_OLDER_EVAL_HASH = "b" * 64


def _scenario(*, name: str = "LinkedScenario", pyrit_version: str | None = None, **kwargs) -> ScenarioResult:
    return make_scenario_result(
        scenario_name=name,
        objective_target_identifier=get_mock_target_identifier(),
        objective_scorer_identifier=get_mock_scorer_identifier(),
        pyrit_version=pyrit_version,
        attack_results={},
        **kwargs,
    )


def _rows(memory: MemoryInterface) -> dict[str, tuple[str | None, str | None, str | None, str | None]]:
    with memory.engine.connect() as connection:
        return {
            str(row_id): (scenario_hash, target_hash, scorer_hash, eval_hash)
            for row_id, scenario_hash, target_hash, scorer_hash, eval_hash in connection.execute(
                text(
                    "SELECT id, scenario_identifier_hash, objective_target_identifier_hash, "
                    'objective_scorer_identifier_hash, objective_scorer_eval_hash FROM "ScenarioResultEntries"'
                )
            )
        }


async def test_scenario_results_link_their_identifiers_and_keep_no_inline_copy(sqlite_instance: MemoryInterface):
    result = _scenario()
    pool_run = make_scenario_result(
        scenario_name="PoolScenario", objective_target_identifier=get_mock_target_identifier(), attack_results={}
    )

    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[result, pool_run])

    with sqlite_instance.engine.connect() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("ScenarioResultEntries")}
    assert not {"scenario_identifier", "objective_target_identifier", "objective_scorer_identifier"} & columns
    scorer = result.objective_scorer_identifier
    assert _rows(sqlite_instance) == {
        str(result.id): (
            result.scenario_identifier.hash,
            result.objective_target_identifier.hash,
            scorer.hash,
            ScorerEvaluationIdentifier(scorer).eval_hash,
        ),
        str(pool_run.id): (pool_run.scenario_identifier.hash, pool_run.objective_target_identifier.hash, None, None),
    }


async def test_get_scenario_results_reads_each_page_of_scenario_identifiers_in_one_query(
    sqlite_instance: MemoryInterface,
):
    results = [_scenario(name=f"Scenario{index % 3}") for index in range(12)]
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=results)
    identifier_queries: list[str] = []

    def record(conn, cursor, statement, parameters, context, executemany):
        if 'FROM "ScenarioIdentifiers"' in statement:
            identifier_queries.append(statement)

    event.listen(Engine, "before_cursor_execute", record)
    try:
        stored = await sqlite_instance.get_scenario_results_async()
    finally:
        event.remove(Engine, "before_cursor_execute", record)

    assert {result.id: result.scenario_identifier for result in stored} == {
        result.id: result.scenario_identifier for result in results
    }
    assert len(identifier_queries) == 1


async def test_get_scenario_results_fails_loudly_when_a_linked_identifier_row_is_missing(
    sqlite_instance: MemoryInterface,
):
    result = _scenario()
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[result])
    with sqlite_instance.engine.begin() as connection:
        connection.execute(
            text('DELETE FROM "ScenarioIdentifiers" WHERE hash = :hash'), {"hash": result.scenario_identifier.hash}
        )

    with pytest.raises(MemoryDataException, match="but that ScenarioIdentifiers row is missing"):
        await sqlite_instance.get_scenario_results_async(scenario_result_ids=[str(result.id)])


@pytest.mark.parametrize("eval_hash_written_with", ["current", "older"])
async def test_eval_hash_filters_match_the_eval_hash_each_result_was_written_with(
    sqlite_instance: MemoryInterface, eval_hash_written_with: str
):
    current, older = _scenario(name="Current"), _scenario(name="Older")
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[current, older])
    # Both results share one ScorerIdentifiers row; the older one was written under other evaluation rules.
    with sqlite_instance.engine.begin() as connection:
        connection.execute(
            text('UPDATE "ScenarioResultEntries" SET objective_scorer_eval_hash = :eval_hash WHERE id = :id'),
            {"eval_hash": _OLDER_EVAL_HASH, "id": str(older.id)},
        )
    expected, eval_hash = (
        (current, ScorerEvaluationIdentifier(current.objective_scorer_identifier).eval_hash)
        if eval_hash_written_with == "current"
        else (older, _OLDER_EVAL_HASH)
    )

    stored = await sqlite_instance.get_scenario_results_async(
        identifier_filters=[
            IdentifierFilter(identifier_type=IdentifierType.SCORER, property_path="$.eval_hash", value=eval_hash)
        ]
    )

    assert [result.id for result in stored] == [expected.id]
    (read,) = await sqlite_instance.get_scenario_results_async(scenario_result_ids=[str(expected.id)])
    assert read.scenario_identifier.objective_scorer.eval_hash == eval_hash


async def test_results_sharing_an_identifier_row_read_back_their_own_child_stamps(sqlite_instance: MemoryInterface):
    first = _scenario(name="Shared", pyrit_version="1.0.0")
    second = _scenario(name="Shared", pyrit_version="1.1.0")
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[first])
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[second])
    with sqlite_instance.engine.connect() as connection:
        assert connection.execute(text('SELECT COUNT(*) FROM "ScenarioIdentifiers"')).scalar_one() == 1

    for written, version in ((first, "1.0.0"), (second, "1.1.0")):
        (read,) = await sqlite_instance.get_scenario_results_async(scenario_result_ids=[str(written.id)])
        identifier = read.scenario_identifier
        assert identifier.pyrit_version == version
        assert identifier.objective_scorer.pyrit_version == version
        assert identifier.objective_target.pyrit_version == version


async def test_pyrit_version_filters_match_the_version_that_wrote_each_result(sqlite_instance: MemoryInterface):
    first, second = _scenario(name="First", pyrit_version="1.0.0"), _scenario(name="Second", pyrit_version="1.1.0")
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[first, second])

    for identifier_type in (IdentifierType.TARGET, IdentifierType.SCORER):
        stored = await sqlite_instance.get_scenario_results_async(
            identifier_filters=[
                IdentifierFilter(identifier_type=identifier_type, property_path="$.pyrit_version", value="1.1.0")
            ]
        )
        assert [result.id for result in stored] == [second.id]


async def test_scorer_and_target_filters_combine(sqlite_instance: MemoryInterface):
    result = _scenario()
    other_target = make_scenario_result(
        scenario_name="OtherTarget",
        objective_target_identifier=get_mock_target_identifier(name="OtherTarget"),
        objective_scorer_identifier=get_mock_scorer_identifier(),
        attack_results={},
    )
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[result, other_target])

    stored = await sqlite_instance.get_scenario_results_async(
        identifier_filters=[
            IdentifierFilter(
                identifier_type=IdentifierType.SCORER,
                property_path="$.class_name",
                value=result.objective_scorer_identifier.class_name,
            ),
            IdentifierFilter(identifier_type=IdentifierType.TARGET, property_path="$.class_name", value="MockTarget"),
        ]
    )

    assert [stored_result.id for stored_result in stored] == [result.id]


async def test_unsupported_identifier_filters_are_rejected(sqlite_instance: MemoryInterface):
    with pytest.raises(
        ValueError, match=r"get_scenario_results_async does not support identifier type .*Supported: SCORER, TARGET"
    ):
        await sqlite_instance.get_scenario_results_async(
            identifier_filters=[
                IdentifierFilter(identifier_type=IdentifierType.CONVERTER, property_path="$.class_name", value="x")
            ]
        )


async def test_updating_a_scenario_result_stores_its_new_identifier_graph(sqlite_instance: MemoryInterface):
    result = _scenario()
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[result])
    new_target = get_mock_target_identifier(name="UpdatedTarget")
    updated = make_scenario_result(
        id=result.id,
        scenario_name=result.scenario_name,
        techniques=["Updated"],
        objective_target_identifier=new_target,
        objective_scorer_identifier=get_mock_scorer_identifier(),
        attack_results={},
    )

    await sqlite_instance.update_scenario_result_async(scenario_result=updated)

    (stored,) = await sqlite_instance.get_scenario_results_async(scenario_result_ids=[str(result.id)])
    assert stored.scenario_identifier == updated.scenario_identifier
    assert stored.scenario_identifier.techniques == ["Updated"]
    assert stored.objective_target_identifier.class_name == "UpdatedTarget"
    assert _rows(sqlite_instance)[str(result.id)][:2] == (updated.scenario_identifier.hash, new_target.hash)
