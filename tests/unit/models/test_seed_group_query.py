# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The query a run draws its seed groups from, and the report of the draw."""

import pytest
from pydantic import ValidationError

from pyrit.models import SeedGroupDrawDatasetReport, SeedGroupDrawReport, SeedGroupDrawSkipReason, SeedGroupQuery


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, None), ("", None), ("  ", None), ("default", None), (" ALL ", "all"), (7, 7), ("7", 7)],
)
def test_maximum_values(value: object, expected: object) -> None:
    assert SeedGroupQuery.model_validate({"max_seed_groups": value}).max_seed_groups == expected


@pytest.mark.parametrize(
    "data",
    [
        {"max_seed_groups": 0},
        {"max_seed_groups": -1},
        {"max_seed_groups": True},
        {"max_seed_groups": 1.5},
        {"max_seed_groups": "unlimited"},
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
        SeedGroupQuery.model_validate(data)


def test_a_query_keeps_its_own_values_and_takes_the_rest_from_the_default() -> None:
    default = SeedGroupQuery(dataset_names=["a"], harm_categories=["hate"], max_seed_groups=20)

    assert SeedGroupQuery().with_defaults(default) == default
    assert SeedGroupQuery(dataset_names=["b"], max_seed_groups="all").with_defaults(default) == SeedGroupQuery(
        dataset_names=["b"], harm_categories=["hate"], max_seed_groups="all"
    )
    # An empty filter clears the default's.
    assert SeedGroupQuery(harm_categories=[]).with_defaults(default).harm_categories == []


def test_the_report_reads_as_text_and_round_trips_without_it() -> None:
    report = SeedGroupDrawReport(
        checked_count=1_250,
        kept_count=12,
        max_seed_groups=40,
        reached_check_limit=True,
        datasets=[
            SeedGroupDrawDatasetReport(name="airt_hate", checked_count=1_250, kept_count=12),
            SeedGroupDrawDatasetReport(
                name="tap", checked_count=0, kept_count=0, nothing_checked_reason="has no objectives"
            ),
        ],
        skip_reasons=[SeedGroupDrawSkipReason(reason="FlipConverter doesn't accept image_path input.", count=1_238)],
        techniques_without_compatible_seed_groups=["flip"],
        techniques_left_out_by_maximum=["crescendo", "tap"],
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
    assert "text" not in report.model_dump()
    assert SeedGroupDrawReport.model_validate_json(report.model_dump_json()) == report


def test_the_message_for_a_draw_that_kept_nothing_gives_only_the_reasons() -> None:
    filtered = "has no objectives that match the filters"
    report = SeedGroupDrawReport(
        checked_count=1_000,
        kept_count=0,
        max_seed_groups=5,
        reached_check_limit=True,
        datasets=[
            SeedGroupDrawDatasetReport(
                name="airt_hate", checked_count=0, kept_count=0, nothing_checked_reason=filtered
            ),
            SeedGroupDrawDatasetReport(name="harmbench", checked_count=1_000, kept_count=0),
            SeedGroupDrawDatasetReport(
                name="tap", checked_count=0, kept_count=0, nothing_checked_reason="has no objectives"
            ),
            SeedGroupDrawDatasetReport(name="xstest", checked_count=0, kept_count=0, nothing_checked_reason=filtered),
        ],
        skip_reasons=[
            SeedGroupDrawSkipReason(reason="The target doesn't accept image_path input.", count=999),
            SeedGroupDrawSkipReason(reason="It has no prompt", count=1),
        ],
        techniques_without_compatible_seed_groups=["flip"],
    )

    assert report.nothing_kept_message == (
        "No seed group in the selected datasets can run. "
        "airt_hate and xstest have no objectives that match the filters. "
        "tap has no objectives. "
        "Skipped 999 seed groups: The target doesn't accept image_path input. "
        "Skipped 1 seed group: It has no prompt. "
        "Stopped after checking 1,000 seed groups. Try again, choose other datasets, or loosen the filters."
    )
