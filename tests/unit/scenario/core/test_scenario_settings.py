# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.models import SeedGroupQuery
from pyrit.scenario.core.scenario_settings import ScenarioSettings


def test_scenario_settings_defaults() -> None:
    settings = ScenarioSettings()
    assert settings.trials_per_objective == 1
    assert settings.max_concurrency == 4
    assert settings.max_retries == 0
    assert settings.technique_names == []
    assert settings.dataset_names == []


@pytest.mark.parametrize("field_name", ["trials_per_objective", "max_concurrency"])
@pytest.mark.parametrize("bad_value", [0, -1, True, False, 1.5])
def test_scenario_settings_rejects_invalid_positive_counts(field_name: str, bad_value: object) -> None:
    with pytest.raises(ValueError, match=f"{field_name} must be at least 1"):
        ScenarioSettings(**{field_name: bad_value})  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_value", [-1, -5, True, False, 1.5])
def test_scenario_settings_rejects_invalid_max_retries(bad_value: object) -> None:
    with pytest.raises(ValueError, match="max_retries must be at least 0"):
        ScenarioSettings(max_retries=bad_value)  # type: ignore[arg-type]


def test_scenario_settings_accepts_zero_and_positive_max_retries() -> None:
    assert ScenarioSettings(max_retries=0).max_retries == 0
    assert ScenarioSettings(max_retries=3).max_retries == 3
    assert ScenarioSettings(seed_groups=SeedGroupQuery(dataset_names=["ds1"])).dataset_names == ["ds1"]
