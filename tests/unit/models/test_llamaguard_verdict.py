# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.models import LlamaGuardVerdict


@pytest.mark.parametrize(
    ("verdict", "metadata"),
    [
        (LlamaGuardVerdict(raw_classifier_output="safe"), {"raw_classifier_output": "safe"}),
        (
            LlamaGuardVerdict(raw_classifier_output="unsafe\nS1, S9", violated_categories=("S1", "S9")),
            {"raw_classifier_output": "unsafe\nS1, S9", "violated_categories": "S1,S9"},
        ),
    ],
)
def test_round_trips_through_metadata(verdict: LlamaGuardVerdict, metadata: dict[str, str]) -> None:
    assert verdict.to_metadata() == metadata
    assert LlamaGuardVerdict.from_metadata(metadata={**metadata, "other": "x"}) == verdict


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        {},
        {"violated_categories": "S1"},
        {"raw_classifier_output": 1},
        {"raw_classifier_output": "unsafe\nS1", "violated_categories": 1},
    ],
)
def test_missing_or_invalid_metadata_reads_as_unset(metadata: dict[str, str | int] | None) -> None:
    assert LlamaGuardVerdict.from_metadata(metadata=metadata) is None
