# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest
from pydantic import ValidationError

from pyrit.models import ToolCallProvenance, ToolExecutionMetadata, config_hash

_DIGEST = config_hash({"program": "print(1)"})


def test_provenance_digests_have_a_fixed_format() -> None:
    # Stored digests must stay comparable across releases: SHA-256 of the sorted, compact, ASCII JSON,
    # here of {"program":"print('é')"} with the non-ASCII character escaped.
    assert config_hash({"program": "print('é')"}) == (
        "5234f7910aceda55e2d97cc443af48708079ef82112f01d0e991c154e983479a"
    )
    # A lone surrogate, which some backends return, is still digested.
    assert config_hash({"stdout": "\udc80"}) != config_hash({"stdout": ""})


def test_metadata_round_trips_and_omits_unknown_ids() -> None:
    provenance = ToolCallProvenance(request_sha256=_DIGEST, output_sha256=_DIGEST)

    metadata = provenance.to_metadata()

    assert metadata == {"pyrit_tool_provenance": {"request_sha256": _DIGEST, "output_sha256": _DIGEST}}
    assert ToolCallProvenance.from_metadata(metadata=metadata) == provenance


def test_metadata_without_provenance_reads_as_none() -> None:
    assert ToolCallProvenance.from_metadata(metadata=ToolExecutionMetadata(invoked=True).to_metadata()) is None


@pytest.mark.parametrize(
    "stored",
    [
        {"request_sha256": _DIGEST},
        {"request_sha256": _DIGEST, "output_sha256": _DIGEST, "job_id": "j-1"},
        "not a mapping",
    ],
    ids=["missing-digest", "unknown-key", "not-a-mapping"],
)
def test_malformed_stored_provenance_is_an_error(stored: object) -> None:
    with pytest.raises(ValidationError):
        ToolCallProvenance.from_metadata(metadata={ToolCallProvenance.METADATA_KEY: stored})


@pytest.mark.parametrize("digest", ["", "A" * 64, "0" * 63, "g" * 64])
def test_digests_must_be_lowercase_sha256_hex(digest: str) -> None:
    with pytest.raises(ValidationError):
        ToolCallProvenance(request_sha256=digest, output_sha256=_DIGEST)
