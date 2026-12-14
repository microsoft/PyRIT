# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
from typing import Any

import pytest
from pydantic import ValidationError

from pyrit.models import ObjectiveTargetRequestsMetadata


@pytest.mark.parametrize("requests", [0, 1, 12])
def test_round_trip(requests: int) -> None:
    recorded = ObjectiveTargetRequestsMetadata(requests=requests)
    metadata = json.loads(json.dumps({"unrelated": "retained", **recorded.to_metadata()}))

    assert metadata[ObjectiveTargetRequestsMetadata.METADATA_KEY] == {"requests": requests}
    assert ObjectiveTargetRequestsMetadata.from_metadata(metadata=metadata) == recorded
    assert metadata["unrelated"] == "retained"


def test_absent_key_reads_as_unset() -> None:
    assert ObjectiveTargetRequestsMetadata.from_metadata(metadata={"unrelated": 3}) is None


@pytest.mark.parametrize(
    "value",
    [
        None,
        4,
        {},
        {"requests": -1},
        {"requests": True},
        {"requests": 4.0},
        {"requests": "4"},
        {"requests": 4, "extra": 1},
    ],
)
def test_malformed_value_raises(value: Any) -> None:
    with pytest.raises(ValueError):
        ObjectiveTargetRequestsMetadata.from_metadata(metadata={ObjectiveTargetRequestsMetadata.METADATA_KEY: value})


def test_rejects_a_negative_count() -> None:
    with pytest.raises(ValidationError):
        ObjectiveTargetRequestsMetadata(requests=-1)


def test_is_frozen() -> None:
    recorded = ObjectiveTargetRequestsMetadata(requests=2)

    with pytest.raises(ValidationError):
        recorded.requests = 3  # type: ignore[misc]
