# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Which stored datasets the picker offers, built directly, without a scenario."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from pyrit.memory import MemoryInterface
from pyrit.models import (
    ScenarioDatasetOptions,
    ScenarioDatasetSettings,
    SeedDatasetGroupProfile,
    SeedGroupQuery,
    SeedGroupRequirements,
)
from pyrit.scenario import DatasetAttackConfiguration
from pyrit.scenario.core.dataset_configuration_scenario import _ConfiguredDatasets
from pyrit.scenario.core.scenario_settings import ScenarioSettings
from pyrit.scenario.datasets.scenario_datasets import ScenarioDatasets


def _profile(*, has_user_prompt: bool) -> SeedDatasetGroupProfile:
    return SeedDatasetGroupProfile(
        dataset_name="stored",
        group_count=1,
        single_objective=True,
        single_seed=False,
        has_user_prompt=has_user_prompt,
        has_non_user_prompt=False,
        has_simulated_conversation=False,
        metadata_keys=(),
    )


_WITH_PROMPT, _WITHOUT_PROMPT = _profile(has_user_prompt=True), _profile(has_user_prompt=False)


def _arguments(query: SeedGroupQuery, *profiles: SeedDatasetGroupProfile) -> dict[str, Any]:
    memory = MagicMock(spec=MemoryInterface)
    memory.get_seed_dataset_group_profiles_async = AsyncMock(return_value=list(profiles))
    return {
        "settings": ScenarioSettings(seed_groups=query),
        "defaults": ScenarioDatasetSettings(),
        "options": ScenarioDatasetOptions(),
        "requirements": SeedGroupRequirements(required_user_prompt=True),
        "memory": memory,
    }


async def _is_listed_async(datasets: ScenarioDatasets) -> bool:
    return bool(await datasets.list_compatible_async(dataset_names=["stored"], loaded_dataset_names=["stored"]))


@pytest.mark.parametrize(
    ("query", "listed"),
    [
        (SeedGroupQuery(), False),
        (SeedGroupQuery(max_seed_groups=3), False),
        (SeedGroupQuery(harm_categories=["violence"]), True),
        (SeedGroupQuery(data_types=["text"]), True),
    ],
)
async def test_a_filtered_query_offers_every_dataset_because_facts_describe_whole_ones_async(
    query: SeedGroupQuery, listed: bool
) -> None:
    assert await _is_listed_async(ScenarioDatasets(**_arguments(query, _WITHOUT_PROMPT))) is listed


async def test_one_usable_structure_is_enough_for_a_draw_but_not_for_a_configuration_async() -> None:
    mixed = _arguments(SeedGroupQuery(), _WITH_PROMPT, _WITHOUT_PROMPT)
    assert await _is_listed_async(ScenarioDatasets(**mixed))
    # A scenario that reads its datasets whole refuses the run for the one seed group that can't comply.
    assert not await _is_listed_async(_ConfiguredDatasets(DatasetAttackConfiguration(), **mixed))


async def test_a_configuration_that_makes_its_own_seed_groups_offers_every_dataset_async() -> None:
    class _Regrouping(DatasetAttackConfiguration):
        """The stored seeds are only its ingredients."""

    datasets = _ConfiguredDatasets(_Regrouping(), **_arguments(SeedGroupQuery(), _WITHOUT_PROMPT))
    assert await _is_listed_async(datasets)


def test_a_list_is_searched_for_in_datasets_with_objectives_that_the_scenario_does_not_always_read() -> None:
    arguments = _arguments(SeedGroupQuery()) | {"defaults": ScenarioDatasetSettings(required_datasets=["ingredients"])}

    names = ScenarioDatasets(**arguments).list_searchable(
        seed_types_by_dataset={
            "ingredients": ["objective"],
            "stored": ["prompt", "objective"],
            "prompts": ["prompt"],
            "unloaded": [],
        }
    )

    assert names == ["stored"]
