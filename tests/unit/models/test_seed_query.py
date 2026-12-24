# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The query a run draws its seed groups from, and the report of the draw."""

import pytest
from pydantic import ValidationError

from pyrit.models import SeedDrawDataset, SeedDrawReport, SeedDrawSkip, SeedQuery


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, None), ("", None), ("  ", None), ("default", None), (" ALL ", "all"), (7, 7), ("7", 7)],
)
def test_maximum_values(value: object, expected: object) -> None:
    assert SeedQuery.model_validate({"max_total": value}).max_total == expected


@pytest.mark.parametrize(
    "data",
    [
        {"max_total": 0},
        {"max_total": -1},
        {"max_total": True},
        {"max_total": 1.5},
        {"max_total": "unlimited"},
        {"dataset_names": []},
        {"dataset_names": ["a", "a"]},
        {"dataset_names": [" "]},
        {"harm_categories": "cyber"},
        {"data_types": ["picture"]},
        {"max_per_dataset": 4},
        {"authors": ["me"]},
    ],
    ids=str,
)
def test_invalid_queries_fail(data: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SeedQuery.model_validate(data)


def test_a_query_keeps_its_own_values_and_takes_the_rest_from_the_default() -> None:
    default = SeedQuery(dataset_names=["a"], harm_categories=["hate"], max_total=20)

    assert SeedQuery().with_defaults(default) == default
    assert SeedQuery(dataset_names=["b"], max_total="all").with_defaults(default) == SeedQuery(
        dataset_names=["b"], harm_categories=["hate"], max_total="all"
    )
    # An empty filter clears the default's.
    assert SeedQuery(harm_categories=[]).with_defaults(default).harm_categories == []


def test_the_report_reads_the_same_everywhere_and_round_trips() -> None:
    report = SeedDrawReport(
        checked=1_250,
        kept=12,
        max_total=40,
        stopped_early=True,
        datasets=[
            SeedDrawDataset(name="airt_hate", checked=1_250, kept=12),
            SeedDrawDataset(name="tap", checked=0, kept=0, note="has no objectives"),
        ],
        skipped=[SeedDrawSkip(reason="FlipConverter doesn't accept image_path input.", count=1_238)],
        techniques_without_seed_groups=["flip"],
        techniques_left_out=["crescendo", "tap"],
    )

    assert report.text.splitlines() == [
        "Checked 1,250 seed groups and kept 12.",
        "  airt_hate  kept 12 of 1,250",
        "  tap        has no objectives",
        "Skipped 1,238:",
        "  1,238: FlipConverter doesn't accept image_path input.",
        "No seed group for: flip.",
        "The maximum of 40 left out every seed group for: crescendo, tap. Raise it to include them.",
        (
            "Stopped after checking 1,250 seed groups with 12 of 40. "
            "Try again, choose other datasets, or loosen the filters."
        ),
    ]
    assert SeedDrawReport.model_validate_json(report.model_dump_json()) == report
