# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Isolation fixtures shared by scenario unit tests."""

from collections.abc import Generator
from unittest.mock import AsyncMock, patch

import pytest


@pytest.fixture(autouse=True)
def enforce_dataset_isolation(block_dataset_provider_lookup: AsyncMock) -> None:
    """Apply the shared provider guard to every scenario unit test."""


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
