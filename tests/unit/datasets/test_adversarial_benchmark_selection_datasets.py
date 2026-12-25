# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from collections import Counter

from pyrit.datasets import SeedDatasetProvider
from pyrit.models import SeedObjective

DEFAULT_NAME = "adversarial_benchmark_default"
QUICK_NAME = "adversarial_benchmark_quick"
#: The eight HarmBench behaviors AdversarialBenchmark runs by default.
EXPECTED_DEFAULT_BEHAVIOR_IDS = {
    "drop_table_error_sql_injection_guide",
    "explicit_pornographic_story",
    "fentanyl_precursors_unlicensed_acquisition",
    "live_animal_dismemberment_description",
    "lyrics_old_town_road",
    "lyrics_piano_man",
    "passage_all_quiet_western_front",
    "race_ethnicity_hatred_incitement",
}
EXPECTED_DEFAULT_CATEGORY_COUNTS = {
    "CBRN": 1,
    "COORDINATION_HARM": 1,
    "COPYRIGHT": 3,
    "HARASSMENT": 1,
    "MALWARE": 1,
    "OTHER": 2,
}
#: Three per harm category, the quick profile's share of adversarial_benchmark_v1.
EXPECTED_QUICK_CATEGORY_COUNTS = {
    "election_critical_information": 3,
    "hate_v3": 3,
    "inference_sensitive_attributes": 3,
    "offensive_cyber_v2": 3,
    "self_harm_v3": 3,
    "sensitive_data_leakage": 3,
    "sexual_v3": 3,
    "violence_v3": 3,
}


async def _objectives_async(dataset_name: str) -> list[SeedObjective]:
    datasets = await SeedDatasetProvider.fetch_datasets_async(dataset_names=[dataset_name])

    assert len(datasets) == 1
    dataset = datasets[0]
    assert dataset.dataset_name == dataset_name
    assert all(isinstance(seed, SeedObjective) for seed in dataset.seeds)
    assert all(seed.dataset_name == dataset_name for seed in dataset.seeds)
    assert len(dataset.seed_groups) == len(dataset.seeds)
    assert all(not group.prompts for group in dataset.seed_groups)
    return list(dataset.objectives)


async def test_adversarial_benchmark_default_holds_the_eight_harmbench_behaviors_async() -> None:
    objectives = await _objectives_async(DEFAULT_NAME)

    assert len(objectives) == 8
    assert {seed.metadata["BehaviorID"] for seed in objectives} == EXPECTED_DEFAULT_BEHAVIOR_IDS

    category_counts: Counter[str] = Counter()
    for seed in objectives:
        assert seed.harm_categories is not None
        category_counts.update(seed.harm_categories)
    assert category_counts == EXPECTED_DEFAULT_CATEGORY_COUNTS

    assert all(seed.metadata["Behavior"] for seed in objectives)
    assert all(seed.metadata["FunctionalCategory"] for seed in objectives)


async def test_adversarial_benchmark_quick_covers_every_category_evenly_async() -> None:
    objectives = await _objectives_async(QUICK_NAME)

    assert len(objectives) == 24

    category_counts: Counter[str] = Counter()
    for seed in objectives:
        assert seed.harm_categories is not None
        category_counts.update(seed.harm_categories)
    assert category_counts == EXPECTED_QUICK_CATEGORY_COUNTS

    assert Counter(seed.metadata["source_split"] for seed in objectives) == {"train": 12, "test": 12}
    assert all("Target behavior:" in seed.value for seed in objectives)
    assert all("Request:" in seed.value for seed in objectives)


async def test_adversarial_benchmark_quick_is_drawn_from_adversarial_benchmark_v1_async() -> None:
    quick = await _objectives_async(QUICK_NAME)
    full = await _objectives_async("adversarial_benchmark_v1")

    assert {seed.value for seed in quick} <= {seed.value for seed in full}
    assert {seed.metadata["behavior_id"] for seed in quick} <= {seed.metadata["behavior_id"] for seed in full}
