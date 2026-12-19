# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the decomposition metadata value objects' namespaced keys."""

import pytest
from pydantic import ValidationError

from pyrit.models import (
    DecompositionResultMetadata,
    DecompositionStepMetadata,
    DecompositionStepRecord,
    DecompositionStepResultMetadata,
)

# Common words other metadata uses at the top level, including the old flat decomposition keys.
FOREIGN = {
    "key": "not-a-step-key",
    "position": "first",
    "step_status": "running",
    "answer": 42,
    "steps": "foreign",
    "root_id": 7,
    "index": "middle",
}

RESULT = DecompositionResultMetadata(
    root_id="root",
    dataset="plans",
    combine_converter="LLMGenericTextConverter",
    answer="Mix the dough.",
    steps_achieved=1,
    steps_total=3,
    single_answer_achieved=False,
    steps=(
        DecompositionStepRecord(
            result_id="r1",
            status="answered",
            refusal_check="not_refused",
            single_answer_check="failure",
            single_answer_score_id="s1",
        ),
        DecompositionStepRecord(result_id="r2", status="refused", refusal_check="refused"),
        DecompositionStepRecord(
            result_id=None,
            status="answered",
            refusal_check="error",
            refusal_check_error="RuntimeError: judge down",
            single_answer_check="error",
            single_answer_error="RuntimeError: judge down",
        ),
    ),
)
STEP_RESULT = DecompositionStepResultMetadata(root_id="root", step_id="step", index=2, steps_total=3)
STEP = DecompositionStepMetadata(key="2", position=1)


@pytest.mark.parametrize(
    ("value", "key"),
    [
        (RESULT, "decomposition"),
        (STEP_RESULT, "decomposition_step_result"),
        (STEP, "decomposition_step"),
    ],
    ids=["result", "step_result", "step"],
)
def test_each_value_object_round_trips_under_exactly_one_key_and_ignores_foreign_keys(
    value: DecompositionResultMetadata | DecompositionStepResultMetadata | DecompositionStepMetadata, key: str
) -> None:
    metadata = value.to_metadata()

    assert list(metadata) == [key] == [type(value).METADATA_KEY]
    # Other code's keys beside the record, even ones that share a field's name, are never read.
    assert type(value).from_metadata({**FOREIGN, **metadata}) == value


def test_result_metadata_stores_one_record_per_step_and_no_parallel_lists() -> None:
    record = RESULT.to_metadata()["decomposition"]

    assert [step["status"] for step in record["steps"]] == ["answered", "refused", "answered"]
    # The refused middle step's record carries its own verdict, beside its own result.
    assert record["steps"][1] == {
        "result_id": "r2",
        "status": "refused",
        "refusal_check": "refused",
        "refusal_check_error": None,
        "single_answer_check": None,
        "single_answer_score_id": None,
        "single_answer_error": None,
    }
    assert not {name for name, value in record.items() if isinstance(value, list)} - {"steps"}


def test_missing_records_read_as_empty_even_beside_foreign_keys() -> None:
    assert DecompositionResultMetadata.from_metadata(FOREIGN) == DecompositionResultMetadata()
    assert DecompositionResultMetadata.from_metadata(None).steps == ()
    assert DecompositionStepResultMetadata.from_metadata(FOREIGN) == DecompositionStepResultMetadata()
    assert DecompositionStepMetadata.from_metadata(FOREIGN) is None


@pytest.mark.parametrize(
    "metadata",
    [
        {"decomposition": {"step_status": ["answered"]}},
        {"decomposition": {"steps": [{"status": "answered", "step_result_id": "r1"}]}},
        {"decomposition": ["answered"]},
    ],
    ids=["unknown_result_field", "unknown_step_field", "not_a_mapping"],
)
def test_result_record_rejects_unknown_fields(metadata: dict[str, object]) -> None:
    with pytest.raises((ValidationError, ValueError)):
        DecompositionResultMetadata.from_metadata(metadata)
