# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Saved runs and presets from v1.2.1 and earlier main builds keep their dataset settings."""

from copy import deepcopy
from typing import Any

import pytest

from pyrit.models import ScenarioDatasetSettings
from pyrit.models.saved_dataset_settings import convert_saved_dataset_settings, has_saved_dataset_fields

DEFAULTS = ScenarioDatasetSettings(
    required_datasets=["templates"],
    dataset_names=["one", "two", "three"],
    harm_categories=["cyber"],
    max_seed_groups=10,
)


def _source(name: str, max_size: int | str = "default") -> dict[str, Any]:
    return {"name": name, "max_size": max_size, "fetch": None}


@pytest.mark.parametrize(
    ("datasets", "expected"),
    [
        ({}, None),
        ({"sources": None, "max_per_dataset": "default", "max_total": "default", "filters": None}, None),
        ({"sources": [_source("one")]}, {"dataset_names": ["one"]}),
        ({"filters": {"harm_categories": [], "data_types": ["text"]}}, {"harm_categories": [], "data_types": ["text"]}),
        # A total, limits for each dataset, or both: the smaller of the total and the sum.
        ({"max_total": 7}, {"max_seed_groups": 7}),
        ({"max_total": "all"}, {"max_seed_groups": "all"}),
        ({"sources": [_source("one", 3), _source("two", 4)]}, {"dataset_names": ["one", "two"], "max_seed_groups": 7}),
        ({"sources": [_source("one", 3), _source("two", 4)], "max_total": 5}, {"max_seed_groups": 5}),
        ({"sources": [_source("one", 3), _source("two", 4)], "max_total": 50}, {"max_seed_groups": 7}),
        ({"sources": [_source("one", 3), _source("two", 4)], "max_total": "all"}, {"max_seed_groups": 7}),
        ({"sources": [_source("one", 3), _source("two", "all")], "max_total": 5}, {"max_seed_groups": 5}),
        # "default" kept the scenario's own total, whatever the limits for each dataset.
        ({"sources": [_source("one", 3), _source("two", "all")]}, {"max_seed_groups": 10}),
        ({"sources": [_source("one", 50)]}, {"dataset_names": ["one"], "max_seed_groups": 10}),
        # A limit for each dataset without datasets needs the scenario's own.
        ({"max_per_dataset": 2}, {"max_seed_groups": 6}),
        ({"max_per_dataset": 4}, {"max_seed_groups": 10}),
        ({"max_per_dataset": 4, "max_total": 9}, {"max_seed_groups": 9}),
        ({"max_per_dataset": "all"}, {"max_seed_groups": 10}),
        ({"max_per_dataset": "all", "max_total": "all"}, {"max_seed_groups": "all"}),
        # A source without a limit uses the one for each dataset.
        (
            {"sources": [_source("one"), _source("two", 9)], "max_per_dataset": 2, "max_total": "all"},
            {"max_seed_groups": 11},
        ),
        # Without either, the dataset had no limit of its own.
        ({"sources": [_source("one"), _source("two", 9)], "max_total": "all"}, {"max_seed_groups": "all"}),
        ({"sources": [_source("one"), _source("two", 9)]}, {"max_seed_groups": 10}),
        ({"sources": [_source("one"), _source("two", 90)]}, {"max_seed_groups": 10}),
        # The draw never picks from a dataset the scenario reads in full.
        ({"sources": [_source("templates", 5), _source("one", 3)]}, {"dataset_names": ["one"], "max_seed_groups": 3}),
        ({"sources": [_source("templates")]}, None),
    ],
)
def test_saved_datasets_become_a_query(datasets: dict[str, Any], expected: dict[str, Any] | None) -> None:
    converted = convert_saved_dataset_settings({"scenario_name": "s", "datasets": datasets}, defaults=DEFAULTS)
    assert converted.keys() == {"scenario_name", "seed_groups"}
    if expected is None:
        assert converted["seed_groups"] is None
    else:
        assert {name: converted["seed_groups"][name] for name in expected} == expected


@pytest.mark.parametrize(
    ("scenario_name", "old_limit"),
    [
        ("adaptive.image_technique_adaptive", 4),
        ("adaptive.text_adaptive", 4),
        ("airt.biosafety", 10),
        ("airt.psychosocial", 5),
        ("airt.rapid_response", 4),
        ("garak.doctor", 5),
        ("garak.suffix", 5),
        ("technique.sweep", 5),
    ],
)
@pytest.mark.parametrize(
    "fields",
    [{"datasets": {"sources": [_source("one"), _source("two")]}}, {"dataset_names": ["one", "two"]}],
    ids=["datasets", "separate_fields"],
)
def test_datasets_saved_without_a_limit_keep_the_scenarios_old_one(
    *, scenario_name: str, old_limit: int, fields: dict[str, Any]
) -> None:
    document = {"scenario_name": scenario_name, **fields}
    assert convert_saved_dataset_settings(document, defaults=DEFAULTS)["seed_groups"] == {
        "dataset_names": ["one", "two"],
        "max_seed_groups": 2 * old_limit,
    }


@pytest.mark.parametrize(
    ("datasets", "expected"),
    [
        ({"max_per_dataset": 6}, 18),
        ({"max_per_dataset": "all"}, "all"),
        ({"sources": [_source("one", 50)]}, 50),
        ({"sources": [_source("one"), _source("two", 90)]}, 94),
        ({"sources": [_source("one"), _source("two")], "max_per_dataset": 6}, 12),
        # A total didn't lift the limit for each dataset.
        ({"sources": [_source("one")], "max_total": 20}, 4),
        ({"max_total": "all"}, 12),
        ({"max_total": 7}, 7),
    ],
)
def test_limits_for_each_dataset_add_up_when_the_scenario_had_no_total(
    datasets: dict[str, Any], expected: int | str
) -> None:
    document = {"scenario_name": "airt.rapid_response", "datasets": datasets}
    assert convert_saved_dataset_settings(document, defaults=DEFAULTS)["seed_groups"]["max_seed_groups"] == expected


@pytest.mark.parametrize(
    ("datasets", "expected"),
    [
        ({}, None),
        ({"max_total": 24}, {"dataset_names": ["harmbench"], "max_seed_groups": 24}),
        (
            {"max_total": "all", "filters": {"harm_categories": ["cybercrime"]}},
            {"dataset_names": ["harmbench"], "harm_categories": ["cybercrime"], "max_seed_groups": "all"},
        ),
        ({"sources": [_source("mine")]}, {"dataset_names": ["mine"]}),
    ],
)
def test_a_saved_benchmark_keeps_its_old_default_dataset(
    datasets: dict[str, Any], expected: dict[str, Any] | None
) -> None:
    document = {"scenario_name": "benchmark.adversarial", "datasets": datasets}
    defaults = ScenarioDatasetSettings(dataset_names=["adversarial_benchmark_default"], max_seed_groups=8)
    assert convert_saved_dataset_settings(document, defaults=defaults)["seed_groups"] == expected


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"dataset_names": ["one"]}, {"dataset_names": ["one"]}),
        ({"max_dataset_size": 7}, {"max_seed_groups": 7}),
        ({"max_dataset_size": "default"}, None),
        (
            {"dataset_names": ["templates", "one"], "max_dataset_size": "all"},
            {"dataset_names": ["one"], "max_seed_groups": "all"},
        ),
        ({"dataset_filters": {"data_types": ["text"]}}, {"data_types": ["text"]}),
    ],
)
def test_the_separate_dataset_fields_become_a_query(fields: dict[str, Any], expected: dict[str, Any] | None) -> None:
    document = {"datasets": None, "dataset_names": None, "dataset_filters": None, **fields}
    assert convert_saved_dataset_settings(document, defaults=DEFAULTS) == {"seed_groups": expected}


@pytest.mark.parametrize("datasets", [{}, {"filters": {"data_types": ["text"]}}])
def test_a_document_without_datasets_or_limits_keeps_the_scenarios_default(datasets: dict[str, Any]) -> None:
    document = {"scenario_name": "airt.rapid_response", "datasets": datasets}
    assert "max_seed_groups" not in (convert_saved_dataset_settings(document, defaults=DEFAULTS)["seed_groups"] or {})


@pytest.mark.parametrize("scenario_name", ["technique.sweep", "gone"])
def test_a_limit_for_each_dataset_without_any_dataset_is_left_out(scenario_name: str) -> None:
    document = {"scenario_name": scenario_name, "datasets": {"max_per_dataset": 3}}
    assert (
        convert_saved_dataset_settings(document, defaults=ScenarioDatasetSettings(max_seed_groups=5))["seed_groups"]
        is None
    )


def test_a_saved_selection_becomes_a_list_and_the_document_stays_as_it_was() -> None:
    entries = [{"objective": "typed"}, {"dataset_name": "one", "group_id": "id", "fingerprint": "f"}]
    document = {"seed_group_selection": {"seed_groups": entries}, "datasets": None, "max_dataset_size": "default"}
    before = deepcopy(document)
    assert convert_saved_dataset_settings(document, defaults=DEFAULTS) == {"seed_groups": entries}
    assert document == before


def test_a_document_saved_with_seed_groups_is_not_converted() -> None:
    document = {"scenario_name": "s", "seed_groups": {"max_seed_groups": 3}}
    assert not has_saved_dataset_fields(document)
    assert not has_saved_dataset_fields({"datasets": None, "dataset_names": None})
    assert convert_saved_dataset_settings(document, defaults=DEFAULTS) == document


@pytest.mark.parametrize(
    "document",
    [
        {"datasets": {"max_total": 0}},
        {"datasets": {"unknown": 1}},
        {"datasets": {"filters": {"authors": ["me"]}}},
        {"dataset_names": "one"},
        {"seed_group_selection": {"seed_groups": "one"}},
    ],
)
def test_damaged_settings_are_refused(document: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        convert_saved_dataset_settings(document, defaults=DEFAULTS)
