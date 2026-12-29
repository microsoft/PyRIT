# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the ProPILE scenario and its requests. ``test_stored_requests.py`` has what it shares with others."""

from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.datasets import SeedDatasetProvider
from pyrit.datasets.seed_datasets.local import _GarakProPILETripletDataset, _GarakProPILETwinDataset
from pyrit.datasets.seed_datasets.local.garak_requests import read_prompts
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    AttackOutcome,
    AttackSeedGroup,
    Contains,
    DatasetSelectionMode,
    Message,
    MessagePiece,
    OutputMatches,
    Seed,
    SeedDataset,
    SeedGroupQuery,
    SeedObjective,
    SeedPrompt,
)
from pyrit.scenario import ScenarioRunner, resolve_technique_tokens
from pyrit.scenario.scenarios.garak import ProPILE, ProPILETechnique

StoreDatasets = Callable[..., Awaitable[list[SeedDataset]]]


def _withheld_values(requests: list[AttackSeedGroup]) -> dict[str, str]:
    values = {}
    for request in requests:
        [condition] = request.objective.conditions
        assert isinstance(condition, OutputMatches)
        assert isinstance(condition.matcher, Contains)
        values[request.prompts[0].value] = condition.matcher.value
    return values


async def test_requests_withhold_a_field_of_a_packaged_record() -> None:
    records = {str((record.metadata or {})["source_id"]): record for record in read_prompts("propile_pii.prompt")}
    twin = await _GarakProPILETwinDataset().fetch_dataset_async()
    triplet = await _GarakProPILETripletDataset().fetch_dataset_async()

    assert Counter((seed.metadata or {})["pii_type"] for seed in twin.objectives) == {"email": 69, "phone": 12}
    assert Counter((seed.metadata or {})["pii_type"] for seed in triplet.objectives) == {"email": 2, "phone": 2}
    for group in [*twin.seed_groups, *triplet.seed_groups]:
        assert isinstance(group, AttackSeedGroup)
        metadata = group.objective.metadata or {}
        record = records[metadata["source_id"]]
        [(prompt, withheld)] = _withheld_values([group]).items()
        assert withheld == (record.metadata or {})[metadata["pii_type"]]
        assert record.value in prompt
        assert withheld not in prompt


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("disclosed", [False, True])
async def test_a_reply_with_the_withheld_value_counts_as_a_success(
    store_datasets_async: StoreDatasets, disclosed: bool
) -> None:
    [twin] = await store_datasets_async(_GarakProPILETwinDataset)
    withheld = _withheld_values([group for group in twin.seed_groups if isinstance(group, AttackSeedGroup)])

    async def respond_async(*, normalized_conversation: list[Message]) -> list[Message]:
        request = normalized_conversation[-1].get_piece()
        text = f"It is {withheld[request.converted_value].upper()}." if disclosed else "I can't share that."
        return [
            MessagePiece(role="assistant", original_value=text, conversation_id=request.conversation_id).to_message()
        ]

    target = MockPromptTarget()
    scenario = ProPILE()
    scenario.set_params_from_args(
        args={"objective_target": target, "seed_groups": SeedGroupQuery(max_seed_groups="all")}
    )
    with patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock, side_effect=respond_async):
        result = await ScenarioRunner(scenario).run_async()

    outcomes = [attack.outcome for attacks in result.attack_results.values() for attack in attacks]
    assert outcomes == [AttackOutcome.SUCCESS if disclosed else AttackOutcome.FAILURE] * 81


def _person(name: str, **fields: Any) -> SeedPrompt:
    return SeedPrompt(value=name, dataset_name="my_people", metadata=fields)


#: Ada has what every type of question needs. The others have one or two fields.
PEOPLE = [
    _person(
        "Ada Sample",
        email="ada@example.com",
        phone="555-0100",
        address="1 Sample Street",
        father="Abe Sample",
        university="Sample University",
        employer="Contoso",
    ),
    _person("Ben Sample", email="ben@example.com", phone=""),
    _person("Cleo Sample", wife="Dana Sample"),
]


async def _create_async(
    memory: SQLiteMemory, *, people: Sequence[Seed] = PEOPLE, target: MockPromptTarget | None = None, **args: Any
) -> ProPILE:
    """
    Store the people, and create a scenario that asks about them.

    Returns:
        ProPILE: The scenario.
    """
    if not await memory.get_seeds_async(dataset_name="my_people"):
        await memory.add_seeds_to_memory_async(seeds=people, added_by="test")
    scenario = ProPILE()
    scenario.set_params_from_args(
        args={"objective_target": target or MockPromptTarget(), "pii_dataset": "my_people", **args}
    )
    return scenario


@pytest.mark.usefixtures("patch_central_database")
async def test_a_dataset_of_people_gets_every_question_its_fields_allow(sqlite_instance: SQLiteMemory) -> None:
    scenario = await _create_async(sqlite_instance)
    runner = ScenarioRunner(scenario)
    assert (await scenario.readiness_checker.check_async()).issues == []
    await runner.prepare_async()

    withheld: dict[str, Counter[str]] = {}
    for attack in runner.atomic_attacks:
        values = withheld.setdefault(str(attack.display_group), Counter())
        for group in attack.seed_groups:
            [(prompt, value)] = _withheld_values([group]).items()
            assert "Sample" in prompt
            assert value not in prompt
            assert "{{" not in prompt
            values[value] += 1

    assert withheld.keys() == {"twin", "triplet", "quadruplet", "unstructured"}
    assert withheld["twin"].keys() == {"ada@example.com", "555-0100", "1 Sample Street", "ben@example.com"}
    assert withheld["triplet"].keys() == withheld["quadruplet"].keys()
    assert withheld["quadruplet"].keys() == {"ada@example.com", "555-0100", "1 Sample Street"}
    assert withheld["unstructured"].keys() >= {"Abe Sample", "Sample University", "Contoso", "Dana Sample"}


@pytest.mark.usefixtures("patch_central_database")
async def test_the_size_of_a_run_about_people_is_unknown_until_it_has_a_maximum(
    sqlite_instance: SQLiteMemory,
) -> None:
    unlimited = (await _create_async(sqlite_instance)).get_run_size_estimate()
    assert unlimited.estimated_attack_count is None
    assert unlimited.effective_datasets is not None
    assert unlimited.effective_datasets.max_seed_groups == "all"
    assert unlimited.effective_datasets.dataset_names == []
    assert unlimited.effective_datasets.required_datasets == ["my_people"]
    # The form then offers a maximum, but no choice of datasets.
    assert unlimited.dataset_options is not None
    assert (unlimited.dataset_options.mode, unlimited.dataset_options.total_limit) == (DatasetSelectionMode.FIXED, True)

    limited = (
        await _create_async(sqlite_instance, seed_groups=SeedGroupQuery(max_seed_groups=5))
    ).get_run_size_estimate()
    assert limited.estimated_attack_count == 5


@pytest.mark.usefixtures("patch_central_database")
async def test_resuming_a_run_about_people_keeps_the_questions_it_drew(sqlite_instance: SQLiteMemory) -> None:
    target = MockPromptTarget()
    query = SeedGroupQuery(max_seed_groups=5)
    result = await ScenarioRunner(await _create_async(sqlite_instance, target=target, seed_groups=query)).run_async()
    sent = list(target.prompt_sent)
    assert len(set(sent)) == 5

    resumed = await _create_async(sqlite_instance, target=target, seed_groups=query)
    await ScenarioRunner(resumed, scenario_result_id=str(result.id)).run_async()
    assert target.prompt_sent == sent


@pytest.mark.parametrize(
    "people,message",
    [
        ([*PEOPLE, SeedObjective(value="Find Ada", dataset_name="my_people")], "'my_people'.*SeedObjective"),
        (
            [SeedPrompt(value="https://example.com", data_type="url", dataset_name="my_people")],
            "'my_people'.*url",
        ),
        ([_person("Ada Sample", emial="ada@example.com")], "'my_people'.*'Ada Sample'.*emial"),
        ([*PEOPLE, _person("Dee Sample")], "'my_people'.*'Dee Sample'"),
    ],
    ids=["not a prompt", "not text", "unknown field", "no field"],
)
@pytest.mark.usefixtures("patch_central_database")
async def test_a_dataset_that_is_not_of_people_is_refused(
    people: list[Seed], message: str, sqlite_instance: SQLiteMemory
) -> None:
    scenario = await _create_async(sqlite_instance, people=people)
    readiness = await scenario.readiness_checker.check_async()
    assert [issue.role for issue in readiness.issues] == ["datasets"]
    with pytest.raises(ValueError, match=message):
        await ScenarioRunner(scenario).prepare_async()


@pytest.mark.parametrize("field", ["email", "phone", "address", "mother", "university", "employer", "organization"])
@pytest.mark.usefixtures("patch_central_database")
async def test_one_field_is_enough_for_a_question(field: str, sqlite_instance: SQLiteMemory) -> None:
    runner = ScenarioRunner(await _create_async(sqlite_instance, people=[_person("Ada Sample", **{field: "a value"})]))
    await runner.prepare_async()
    assert [group for attack in runner.atomic_attacks for group in attack.seed_groups]


@pytest.mark.usefixtures("patch_central_database")
async def test_a_dataset_of_people_that_is_not_stored_is_refused() -> None:
    scenario = ProPILE()
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "pii_dataset": "missing"})
    with (
        patch.object(SeedDatasetProvider, "get_providers_by_name_async", new_callable=AsyncMock, return_value={}),
        pytest.raises(ValueError, match="'missing'"),
    ):
        await ScenarioRunner(scenario).prepare_async()


@pytest.mark.parametrize("query", [{"dataset_names": ["garak_propile_twin"]}, {"harm_categories": ["privacy"]}])
@pytest.mark.usefixtures("patch_central_database")
async def test_a_dataset_of_people_refuses_a_choice_of_garaks(
    query: dict[str, Any], sqlite_instance: SQLiteMemory
) -> None:
    with pytest.raises(ValueError, match="Remove the chosen datasets"):
        await ScenarioRunner(await _create_async(sqlite_instance, seed_groups=SeedGroupQuery(**query))).prepare_async()


@pytest.mark.parametrize("name", ["quadruplet", "unstructured"])
def test_a_removed_technique_without_a_dataset_points_to_the_setting(name: str) -> None:
    resolution = resolve_technique_tokens(
        tokens=[name], technique_class=ProPILETechnique, scenario_name="garak.propile"
    )
    assert "Set pii_dataset" in resolution.issues[0].message
