# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest
from pydantic import ValidationError

from pyrit.models import ToolCallProvenance, ToolExecutionMetadata

_DIGEST = ToolCallProvenance.digest({"program": "print(1)"})


def test_digest_is_independent_of_key_order_and_sensitive_to_content() -> None:
    assert ToolCallProvenance.digest({"a": 1, "b": "é"}) == ToolCallProvenance.digest({"b": "é", "a": 1})
    assert ToolCallProvenance.digest({"a": 1}) != ToolCallProvenance.digest({"a": 2})
    assert len(_DIGEST) == 64


def test_digest_accepts_any_text_a_backend_returns() -> None:
    # A lone surrogate can't be encoded as UTF-8, but is still digested.
    assert ToolCallProvenance.digest({"stdout": "\udc80"}) != ToolCallProvenance.digest({"stdout": ""})


def test_metadata_round_trips_and_omits_unknown_ids() -> None:
    provenance = ToolCallProvenance(request_sha256=_DIGEST, output_sha256=_DIGEST)

    metadata = provenance.to_metadata()

    assert metadata == {"pyrit_tool_provenance": {"request_sha256": _DIGEST, "output_sha256": _DIGEST}}
    assert ToolCallProvenance.from_metadata(metadata=metadata) == provenance


def test_metadata_without_provenance_reads_as_none() -> None:
    assert ToolCallProvenance.from_metadata(metadata=ToolExecutionMetadata(invoked=True).to_metadata()) is None


@pytest.mark.parametrize("digest", ["", "ABC", "0" * 63, "g" * 64])
def test_digests_must_be_lowercase_sha256_hex(digest: str) -> None:
    with pytest.raises(ValidationError):
        ToolCallProvenance(request_sha256=digest, output_sha256=_DIGEST)
