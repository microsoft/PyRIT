# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest
from pydantic import ValidationError

from pyrit.models import ToolCallProvenance, ToolExecutionMetadata


class _NewerProvenance(ToolCallProvenance):
    """Provenance as a later PyRIT might store it, with a field this version doesn't know."""

    job_id: str | None = None


def test_metadata_round_trips() -> None:
    provenance = ToolCallProvenance(code_execution_id="op-1")

    metadata = provenance.to_metadata()

    assert metadata == {"pyrit_tool_provenance": {"code_execution_id": "op-1"}}
    assert ToolCallProvenance.from_metadata(metadata=metadata) == provenance


def test_metadata_without_provenance_reads_as_none() -> None:
    assert ToolCallProvenance.from_metadata(metadata=ToolExecutionMetadata(invoked=True).to_metadata()) is None


def test_provenance_from_a_newer_version_reads_the_fields_this_version_knows() -> None:
    stored = _NewerProvenance(code_execution_id="op-1", job_id="j-1").to_metadata()

    assert ToolCallProvenance.from_metadata(metadata=stored) == ToolCallProvenance(code_execution_id="op-1")


def test_unset_optional_fields_are_not_stored() -> None:
    assert _NewerProvenance(code_execution_id="op-1").to_metadata() == {
        "pyrit_tool_provenance": {"code_execution_id": "op-1"}
    }


@pytest.mark.parametrize(
    "stored",
    [{}, {"job_id": "j-1"}, {"code_execution_id": None}],
    ids=["empty", "only-unknown-fields", "null-id"],
)
def test_provenance_without_a_known_identifier_reads_as_none(stored: dict[str, object]) -> None:
    assert ToolCallProvenance.from_metadata(metadata={ToolCallProvenance.METADATA_KEY: stored}) is None


@pytest.mark.parametrize(
    "stored",
    [{"code_execution_id": ""}, {"code_execution_id": 7}, "not a mapping"],
    ids=["empty-id", "non-string-id", "not-a-mapping"],
)
def test_malformed_stored_provenance_is_an_error(stored: object) -> None:
    with pytest.raises(ValidationError):
        ToolCallProvenance.from_metadata(metadata={ToolCallProvenance.METADATA_KEY: stored})
