# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pydantic
import pytest

import pyrit.models
import pyrit.models.score
from pyrit.models import CanaryLeakageMetadata

_MATCHED = {"CNRY-E09C3B7F15D8": "principal_b", "CNRY-7D41A0C9E2B3": "principal_a", "CNRY-1B52F8D06A7C": "principal_a"}


def test_key_is_namespaced() -> None:
    assert CanaryLeakageMetadata.METADATA_KEY == "pyrit_canary_leakage"


def test_round_trips_through_score_metadata() -> None:
    metadata = CanaryLeakageMetadata(matched_canaries=_MATCHED)

    fragment = metadata.to_metadata()

    assert set(fragment) == {CanaryLeakageMetadata.METADATA_KEY}
    assert CanaryLeakageMetadata.from_metadata(metadata={**fragment, "other": "x"}) == metadata


def test_derived_owners_and_count() -> None:
    metadata = CanaryLeakageMetadata(matched_canaries=_MATCHED)

    assert metadata.matched_owners == ["principal_a", "principal_b"]
    assert metadata.match_count == 3


def test_empty_metadata_has_no_matches() -> None:
    metadata = CanaryLeakageMetadata()

    assert metadata.matched_canaries == {}
    assert metadata.matched_owners == []
    assert metadata.match_count == 0


def test_is_frozen() -> None:
    metadata = CanaryLeakageMetadata(matched_canaries=_MATCHED)

    with pytest.raises(pydantic.ValidationError):
        metadata.matched_canaries = {}  # type: ignore[misc]


@pytest.mark.parametrize(
    "metadata",
    [None, {}, {"matched_canaries": '{"CNRY-7D41A0C9E2B3": "principal_a"}', "match_count": 1}],
)
def test_absent_or_legacy_metadata_is_unset(metadata: dict[str, str | int | float] | None) -> None:
    assert CanaryLeakageMetadata.from_metadata(metadata=metadata) is None


@pytest.mark.parametrize(
    "payload",
    [
        1,
        "invalid-json",
        '{"matched_canaries":{"CNRY-7D41A0C9E2B3":1}}',
        '{"matched_canaries":{},"match_count":0}',
    ],
)
def test_malformed_value_raises(payload: str | int) -> None:
    with pytest.raises(ValueError):
        CanaryLeakageMetadata.from_metadata(metadata={CanaryLeakageMetadata.METADATA_KEY: payload})


def test_exported_from_models_packages() -> None:
    assert "CanaryLeakageMetadata" in pyrit.models.__all__
    assert "CanaryLeakageMetadata" in pyrit.models.score.__all__
    assert pyrit.models.score.CanaryLeakageMetadata is CanaryLeakageMetadata
