# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What launch and estimate requests accept."""

import json
import re
from uuid import uuid4

import pytest
from pydantic import ValidationError

from pyrit.models import ScenarioRunSizeEstimateRequest, SeedGroupQuery
from pyrit.models.catalog import RunScenarioRequest


def _body(model: type, **fields: object) -> dict[str, object]:
    """A body with only the fields ``model`` declares: only a run request takes a scenario name."""
    scenario = {"scenario_name": "s"} if model is RunScenarioRequest else {}
    return {**scenario, "target_name": "t", **fields}


@pytest.mark.parametrize("model", [RunScenarioRequest, ScenarioRunSizeEstimateRequest])
@pytest.mark.parametrize("field", ["example_selection", "seed_groups_selection"])
def test_requests_reject_unknown_fields(*, model: type, field: str) -> None:
    # A renamed or misspelled field must fail, not run or estimate the default datasets.
    with pytest.raises(ValidationError) as error:
        model.model_validate(_body(model, **{field: {"seed_groups": []}}))

    assert [(item["type"], item["loc"]) for item in error.value.errors()] == [("extra_forbidden", (field,))]


_REFERENCE = {"dataset_name": "airt_hate", "group_id": "00000000-0000-0000-0000-000000000001", "fingerprint": "a" * 64}


@pytest.mark.parametrize("model", [RunScenarioRequest, ScenarioRunSizeEstimateRequest])
@pytest.mark.parametrize(
    ("seed_groups", "kind"),
    [
        ({"dataset_names": ["airt_hate"], "data_types": ["text"], "max_seed_groups": 12}, SeedGroupQuery),
        ({}, SeedGroupQuery),
        ([_REFERENCE, {"objective": "Typed objective"}], list),
    ],
    ids=["query", "empty query", "list"],
)
def test_seed_groups_are_a_query_or_a_list(*, model: type, seed_groups: object, kind: type) -> None:
    request = model.model_validate(_body(model, seed_groups=seed_groups))
    assert isinstance(request.seed_groups, kind)
    assert model.model_validate(request.model_dump(mode="json", exclude_none=True)) == request
    assert model.model_validate_json(request.model_dump_json()) == request
    assert model.model_validate(_body(model)).seed_groups is None


@pytest.mark.parametrize("model", [RunScenarioRequest, ScenarioRunSizeEstimateRequest])
@pytest.mark.parametrize(
    "replaced",
    [
        {"datasets": {"max_total": 2}},
        {"seed_group_selection": {"seed_groups": []}},
        {"dataset_names": ["a"]},
        {"max_dataset_size": 3},
        {"dataset_filters": {"data_types": ["text"]}},
    ],
    ids=lambda replaced: next(iter(replaced)),
)
def test_replaced_fields_name_the_new_one(*, model: type, replaced: dict[str, object]) -> None:
    name = next(iter(replaced))
    with pytest.raises(
        ValidationError, match=rf'{name} was replaced by seed_groups. .*"dataset_names": \["airt_hate"\]'
    ):
        model.model_validate(_body(model, **replaced))


@pytest.mark.parametrize("model", [RunScenarioRequest, ScenarioRunSizeEstimateRequest])
def test_the_requests_the_replaced_fields_suggest_are_valid(model: type) -> None:
    with pytest.raises(ValidationError) as raised:
        model.model_validate(_body(model, dataset_names=["a"]))
    message = raised.value.errors()[0]["msg"]
    suggested = [
        json.JSONDecoder().raw_decode(message, match.start())[0] for match in re.finditer(r'{"seed_groups"', message)
    ]

    assert [type(model.model_validate(_body(model, **fields)).seed_groups) for fields in suggested] == [
        SeedGroupQuery,
        list,
    ]


@pytest.mark.parametrize("model", [RunScenarioRequest, ScenarioRunSizeEstimateRequest])
@pytest.mark.parametrize(
    "seed_groups",
    [[], {"dataset_names": []}, {"filters": {}}, "airt_hate"],
    ids=["empty", "no_datasets", "filters", "name"],
)
def test_invalid_seed_groups_fail(*, model: type, seed_groups: object) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(_body(model, seed_groups=seed_groups))


@pytest.mark.parametrize("model", [RunScenarioRequest, ScenarioRunSizeEstimateRequest])
def test_a_list_holds_up_to_a_thousand_seed_groups(model: type) -> None:
    listed = [{**_REFERENCE, "group_id": str(uuid4())} for _ in range(1_001)]

    assert len(model.model_validate(_body(model, seed_groups=listed[:1_000])).seed_groups) == 1_000
    with pytest.raises(ValidationError, match="at most 1000 items"):
        model.model_validate(_body(model, seed_groups=listed))


@pytest.mark.parametrize(
    "overrides",
    [
        {"scenario_name": "s" * 257},
        {"scenario_result_id": "r" * 257},
        {"techniques": ["technique"] * 101},
        {"initializers": ["i" * 257]},
        {"seed_groups": {"harm_categories": ["cyber"] * 101}},
        {"seed_groups": {"dataset_names": [f"dataset{i}" for i in range(101)]}},
        {"labels": {f"key{i}": "value" for i in range(101)}},
        {"labels": {"k" * 129: "value"}},
        {"labels": {"key": "v" * 1_025}},
        {"scenario_params": {f"param{i}": 1 for i in range(101)}},
        {"initializer_args": {"target": {f"arg{i}": 1 for i in range(101)}}},
    ],
)
def test_run_request_rejects_values_over_limits(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        RunScenarioRequest.model_validate({"scenario_name": "s", "target_name": "t", **overrides})


def test_run_request_accepts_values_at_limits() -> None:
    request = RunScenarioRequest(
        scenario_name="s" * 256,
        target_name="t",
        techniques=["technique"] * 100,
        labels={"k" * 128: "v" * 1_024},
    )

    assert request.techniques is not None
    assert len(request.techniques) == 100


@pytest.mark.parametrize("model", [RunScenarioRequest, ScenarioRunSizeEstimateRequest])
def test_requests_accept_technique_with_converter_modifiers(model: type) -> None:
    technique = "prompt_sending" + "".join(f":converter.{'c' * 64}" for _ in range(4))

    request = model.model_validate(_body(model, techniques=[technique]))

    assert request.techniques == [technique]


@pytest.mark.parametrize("model", [RunScenarioRequest, ScenarioRunSizeEstimateRequest])
def test_requests_reject_oversized_technique(model: type) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(_body(model, techniques=["t" * 4_097]))
