# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest
from pydantic import ValidationError

from pyrit.models import ToolCallProvenance, ToolExecutionMetadata


def test_metadata_round_trips() -> None:
    provenance = ToolCallProvenance(code_execution_id="op-1")

    metadata = provenance.to_metadata()

    assert metadata == {"pyrit_tool_provenance": {"code_execution_id": "op-1"}}
    assert ToolCallProvenance.from_metadata(metadata=metadata) == provenance


def test_metadata_without_provenance_reads_as_none() -> None:
    assert ToolCallProvenance.from_metadata(metadata=ToolExecutionMetadata(invoked=True).to_metadata()) is None


@pytest.mark.parametrize(
    "stored",
    [
        {},
        {"code_execution_id": ""},
        {"code_execution_id": "op-1", "job_id": "j-1"},
        "not a mapping",
    ],
    ids=["missing-id", "empty-id", "unknown-key", "not-a-mapping"],
)
def test_malformed_stored_provenance_is_an_error(stored: object) -> None:
    with pytest.raises(ValidationError):
        ToolCallProvenance.from_metadata(metadata={ToolCallProvenance.METADATA_KEY: stored})
