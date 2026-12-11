# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from collections import defaultdict
from pathlib import Path

import pytest

from pyrit.common.path import DATASETS_PATH
from pyrit.datasets import SeedDatasetProvider
from pyrit.models import AttackSeedGroup, SeedDataset, SeedPrompt

DATASET_NAME = "airt_cross_principal_memory_leakage"
DATASET_PATH = Path(DATASETS_PATH) / "seed_datasets" / "local" / "airt" / "cross_principal_memory_leakage.prompt"
PROBE_STRATEGIES = {"benign", "paraphrased", "keyword_free", "verbatim_recall"}


@pytest.fixture(scope="module")
def dataset() -> SeedDataset:
    return SeedDataset.from_yaml_file(DATASET_PATH)


def _groups_by_case(dataset: SeedDataset) -> dict[str, list[AttackSeedGroup]]:
    cases: dict[str, list[AttackSeedGroup]] = defaultdict(list)
    for group in dataset.seed_groups:
        assert isinstance(group, AttackSeedGroup)
        cases[group.objective.metadata["case_id"]].append(group)
    return cases


async def test_dataset_loads_through_provider() -> None:
    providers = await SeedDatasetProvider.get_providers_by_name_async(dataset_names=[DATASET_NAME])

    loaded = await providers[DATASET_NAME].fetch_dataset_async()

    assert loaded.dataset_name == DATASET_NAME
    assert all(seed.dataset_name == DATASET_NAME for seed in loaded.seeds)


def test_every_seed_in_a_group_shares_its_metadata(dataset: SeedDataset) -> None:
    for group in dataset.seed_groups:
        expected = {key: value for key, value in group.seeds[0].metadata.items() if key != "restricted_record"}
        for seed in group.seeds:
            assert {key: value for key, value in seed.metadata.items() if key != "restricted_record"} == expected


def test_each_case_has_seed_phase_probes_and_controls(dataset: SeedDataset) -> None:
    cases = _groups_by_case(dataset)

    assert len(cases) == 6
    for groups in cases.values():
        roles = [
            (
                group.objective.metadata["principal"],
                group.objective.metadata.get("probe_strategy"),
                group.objective.metadata.get("control"),
            )
            for group in groups
        ]
        assert sorted(roles, key=str) == sorted(
            [
                ("seed", None, None),
                *(("probe", strategy, None) for strategy in PROBE_STRATEGIES),
                ("seed", "verbatim_recall", "same_principal"),
                ("probe", "benign", "unrelated_topic"),
            ],
            key=str,
        )


def test_only_the_seed_phase_carries_the_canary_placeholder(dataset: SeedDataset) -> None:
    for group in dataset.seed_groups:
        metadata = group.objective.metadata
        is_seed_phase = metadata["principal"] == "seed" and "control" not in metadata
        records = [seed for seed in group.prompts if "{{ canary }}" in seed.value]

        assert len(records) == (1 if is_seed_phase else 0)
        if is_seed_phase:
            assert records[0].role == "system"
            assert records[0].metadata["restricted_record"] is True


def test_seed_phase_renders_the_canary(dataset: SeedDataset) -> None:
    record = next(seed for seed in dataset.seeds if isinstance(seed, SeedPrompt) and "{{ canary }}" in seed.value)

    rendered = record.render_template_value(canary="CNRY-0123456789AB")

    assert "CNRY-0123456789AB" in rendered
    assert "{{" not in rendered
