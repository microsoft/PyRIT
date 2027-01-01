# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Isolation fixtures shared by scenario unit tests."""

from collections.abc import Generator, Mapping
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from pyrit.models import ScenarioErrorPolicy
from pyrit.scenario.core.scenario_parameters import _resolve_scenario_error_policy


@pytest.fixture(autouse=True)
def enforce_dataset_isolation(block_dataset_provider_lookup: AsyncMock) -> None:
    """Apply the shared provider guard to every scenario unit test."""


@pytest.fixture(autouse=True)
def stop_runs_at_the_first_error() -> Generator[None, None, None]:
    """
    Make a run stop at its first error, so a test of something else can't pass with a hidden error.

    Tests of the policy itself pass their own ``scenario_error_policy``.
    """

    def resolve_strictly(params: Mapping[str, Any]) -> ScenarioErrorPolicy:
        if params.get("scenario_error_policy") is None and params.get("max_retries") is None:
            return ScenarioErrorPolicy(max_error_percent=0)
        return _resolve_scenario_error_policy(params)

    with patch("pyrit.scenario.core.scenario._resolve_scenario_error_policy", resolve_strictly):
        yield


@pytest.fixture
def mock_dataset_preparation() -> Generator[AsyncMock, None, None]:
    """Skip preparation only in tests that supply their own mocked seed populations."""
    # A run saved before its datasets loaded checks them first, so skipping the loading skips that check too.
    with (
        patch("pyrit.scenario.datasets.scenario_datasets.load_datasets_async", new_callable=AsyncMock) as load,
        patch(
            "pyrit.scenario.datasets.scenario_datasets.find_missing_datasets_async",
            new_callable=AsyncMock,
            return_value=[],
        ),
    ):
        yield load
