# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
from dataclasses import asdict, replace
from datetime import UTC, datetime
from decimal import ROUND_CEILING, FloatOperation, Inexact, Rounded, Subnormal, localcontext
from zoneinfo import ZoneInfo

import pytest
from pydantic import TypeAdapter, ValidationError

from pyrit.analytics import AttackStats as AnalyticsAttackStats
from pyrit.analytics import AttackStats as ResultAnalysisAttackStats
from pyrit.analytics import compute_outcome_statistics
from pyrit.common.pagination import fingerprint_filters
from pyrit.models import (
    AttackAnalyticsDimension,
    AttackAnalyticsDimensionName,
    AttackAnalyticsFacetQuery,
    AttackAnalyticsFilter,
    AttackAnalyticsFilters,
    AttackAnalyticsQuery,
    AttackAnalyticsReport,
    AttackAnalyticsResults,
    AttackAnalyticsResultsQuery,
    AttackAnalyticsStatistics,
    AttackAnalyticsValue,
    AttackAnalyticsValueKind,
    AttackOutcome,
    AttackResultSelection,
    AttackStats,
    OutcomeStatistics,
    ScenarioProgressCounts,
)
from pyrit.models.analytics import compute_wilson_bounds_decimal

OPERATION_ID = "1d385514-6557-41e5-a385-907e35d23a69"


@pytest.mark.parametrize(
    ("successes", "total", "message"),
    [
        (0, 0, "total must be positive"),
        (0, -1, "total must be positive"),
        (-1, 3, "successes must be between 0 and total"),
        (5, 3, "successes must be between 0 and total"),
    ],
)
@pytest.mark.parametrize("clear_traps", [False, True])
def test_compute_wilson_bounds_decimal_rejects_invalid_counts(
    successes: int, total: int, message: str, clear_traps: bool
) -> None:
    with localcontext() as context:
        if clear_traps:
            context.clear_traps()
        with pytest.raises(ValueError, match=message):
            compute_wilson_bounds_decimal(successes=successes, total=total)


def test_attack_stats_preserves_existing_import_and_constructor() -> None:
    assert AnalyticsAttackStats is ResultAnalysisAttackStats is AttackStats
    stats = AttackStats(0.5, 2, 1, 1, 0, 0)
    expected = {
        "success_rate": 0.5,
        "total_decided": 2,
        "successes": 1,
        "failures": 1,
        "undetermined": 0,
        "errors": 0,
    }
    assert asdict(stats) == expected
    assert stats == AttackStats(**expected)
    assert stats.success_rate_decided == stats.success_rate


def test_shared_outcome_statistics_preserves_existing_attack_type_identity() -> None:
    assert OutcomeStatistics is AttackAnalyticsStatistics
    statistics = compute_outcome_statistics({"success": 1, "failure": 1, "error": 2})
    assert statistics.success_rate == 0.5
    assert statistics.success_rate_all == 0.25
    counts = ScenarioProgressCounts(
        completed=4, succeeded=1, errors=5, retries=3, success_percentage=25, outcomes=statistics
    )
    assert counts.model_dump(mode="json")["outcomes"] == {
        **asdict(statistics),
        "success_rate_decided": statistics.success_rate,
    }
    restored = ScenarioProgressCounts.model_validate_json(counts.model_dump_json())
    assert restored == counts
    assert isinstance(restored.outcomes, OutcomeStatistics)
    assert restored.outcomes.errors == 2
    assert restored.errors == 5


def test_legacy_scenario_counts_do_not_fabricate_an_outcome_breakdown() -> None:
    counts = ScenarioProgressCounts.model_validate(
        {"completed": 2, "succeeded": 1, "success_percentage": 50, "errors": 3, "retries": 2}
    )
    assert counts.outcomes is None
    assert counts.errors == 3
    assert counts.completed == 2


def test_scenario_counts_accept_the_exact_truncated_percentage() -> None:
    ScenarioProgressCounts(completed=100, succeeded=29, success_percentage=29, errors=0, retries=0)
    with pytest.raises(ValidationError, match="success_percentage"):
        ScenarioProgressCounts(completed=100, succeeded=29, success_percentage=28, errors=0, retries=0)


@pytest.mark.parametrize(
    "changes",
    [
        {"completed": 10},
        {"succeeded": 3},
        {"success_percentage": 100},
    ],
)
@pytest.mark.parametrize("input_mode", ["object", "dict", "json"])
def test_scenario_counts_reject_contradictory_outcomes(changes: dict[str, int], input_mode: str) -> None:
    statistics = compute_outcome_statistics({"success": 1, "failure": 1, "error": 2})
    fields = {
        "completed": 4,
        "succeeded": 1,
        "errors": 2,
        "retries": 0,
        "success_percentage": 25,
        "outcomes": statistics if input_mode == "object" else asdict(statistics),
        **changes,
    }
    with pytest.raises(ValidationError, match="completed|succeeded|success_percentage"):
        if input_mode == "json":
            ScenarioProgressCounts.model_validate_json(json.dumps(fields))
        else:
            ScenarioProgressCounts.model_validate(fields)


@pytest.mark.parametrize(
    "changes",
    [
        {"successes": -1},
        {"failures": True},
        {"undetermined": 1.5},
        {"total_decided": 99},
        {"total_results": 99},
        {"success_rate": None},
        {"success_rate": 0.25},
        {"success_rate_all": 0.5},
        {"decided_share": 1.0},
        {"outcome_shares": {AttackOutcome.SUCCESS: 1.0}},
        {"success_rate": float("nan")},
        {"success_rate_all": float("inf")},
        {"success_rate_ci_lower": None},
        {"success_rate_ci_upper": None},
        {"success_rate_ci_lower": 0.4, "success_rate_ci_upper": 0.6},
        {"success_rate_ci_lower": 0.8, "success_rate_ci_upper": 0.2},
    ],
)
def test_shared_statistics_reject_inconsistent_counts_and_rates(changes: dict[str, object]) -> None:
    statistics = compute_outcome_statistics({"success": 1, "failure": 1, "error": 2})
    with pytest.raises(ValueError):
        replace(statistics, **changes)
    with pytest.raises(ValidationError):
        TypeAdapter(OutcomeStatistics).validate_python({**asdict(statistics), **changes})


def test_shared_statistics_accept_legacy_payload_without_confidence_interval_and_reject_empty_decided_ci() -> None:
    statistics = compute_outcome_statistics({"success": 1, "failure": 1, "error": 2})
    legacy_payload = asdict(statistics)
    legacy_payload.pop("success_rate_ci_lower")
    legacy_payload.pop("success_rate_ci_upper")
    restored = TypeAdapter(OutcomeStatistics).validate_python(legacy_payload)
    assert restored.success_rate_ci_lower is None
    assert restored.success_rate_ci_upper is None

    empty_decided = compute_outcome_statistics({"error": 2})
    with pytest.raises(ValidationError):
        TypeAdapter(OutcomeStatistics).validate_python(
            {**asdict(empty_decided), "success_rate_ci_lower": 0.0, "success_rate_ci_upper": 1.0}
        )

    small_rate = compute_outcome_statistics({"success": 1, "failure": 10**14 - 1})
    with pytest.raises(ValueError, match="confidence interval"):
        replace(small_rate, success_rate_ci_lower=0.0, success_rate_ci_upper=0.0)
    with pytest.raises(ValidationError):
        TypeAdapter(OutcomeStatistics).validate_python(
            {**asdict(small_rate), "success_rate_ci_lower": 0.0, "success_rate_ci_upper": 0.0}
        )

    subnormal_rate = compute_outcome_statistics({"success": 100, "failure": 10**324 - 100})
    with pytest.raises(ValueError, match="confidence interval"):
        replace(subnormal_rate, success_rate_ci_lower=1e-322, success_rate_ci_upper=1e-322)
    with pytest.raises(ValidationError):
        TypeAdapter(OutcomeStatistics).validate_python(
            {**asdict(subnormal_rate), "success_rate_ci_lower": 1e-322, "success_rate_ci_upper": 1e-322}
        )

    payload = asdict(statistics)
    with localcontext() as ctx:
        ctx.rounding = ROUND_CEILING
        ctx.traps[Inexact] = True
        ctx.traps[Rounded] = True
        ctx.traps[Subnormal] = True
        ctx.traps[FloatOperation] = True
        assert TypeAdapter(OutcomeStatistics).validate_python(payload) == statistics


@pytest.mark.parametrize("total", [10**325, 10**400])
def test_shared_statistics_reject_collapsed_ci_below_float_range(total: int) -> None:
    statistics = compute_outcome_statistics({"success": 1, "failure": total - 1})
    payload = asdict(statistics)
    assert TypeAdapter(OutcomeStatistics).validate_python(payload) == statistics
    with pytest.raises(ValueError, match="confidence interval"):
        replace(statistics, success_rate_ci_upper=0.0)
    with pytest.raises(ValidationError, match="confidence interval"):
        TypeAdapter(OutcomeStatistics).validate_python({**payload, "success_rate_ci_upper": 0.0})


def test_reembedding_mutated_outcomes_revalidates_the_counts() -> None:
    statistics = compute_outcome_statistics({"success": 1})
    statistics.successes = 5
    with pytest.raises(ValidationError):
        ScenarioProgressCounts(completed=1, succeeded=1, errors=0, retries=0, outcomes=statistics)


def test_shared_statistics_serialize_and_accept_the_explicit_decided_alias() -> None:
    statistics = compute_outcome_statistics({"success": 1, "failure": 1, "error": 2})
    adapter = TypeAdapter(OutcomeStatistics)
    payload = adapter.dump_python(statistics, mode="json")
    assert statistics.success_rate_decided == statistics.success_rate == 0.5
    assert payload["success_rate_decided"] == payload["success_rate"] == 0.5
    assert adapter.validate_json(adapter.dump_json(statistics)) == statistics
    payload.pop("success_rate")
    assert adapter.validate_python(payload) == statistics
    assert "success_rate_decided" in adapter.json_schema(mode="serialization")["properties"]
    with pytest.raises(ValidationError, match="success_rate"):
        adapter.validate_python({**payload, "success_rate": 0.75})


def test_explicit_decided_alias_is_not_independently_mutable() -> None:
    statistics = compute_outcome_statistics({"success": 1, "failure": 1})
    with pytest.raises(AttributeError):
        statistics.success_rate_decided = 1.0
    assert statistics.success_rate_decided == statistics.success_rate == 0.5


@pytest.mark.parametrize(
    "data",
    [
        {"kind": "missing", "value": "Unknown"},
        {"kind": "value", "value": None},
        {"kind": "no_converters", "value": "none"},
    ],
)
def test_analytics_value_rejects_ambiguous_keys(data: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        AttackAnalyticsValue.model_validate(data)


def test_analytics_value_bounds_exact_filter_keys() -> None:
    value = "x" * AttackAnalyticsValue.MAX_VALUE_LENGTH
    assert AttackAnalyticsValue(value=value).value == value
    with pytest.raises(ValidationError, match="at most 4096 characters"):
        AttackAnalyticsValue(value="x" * (AttackAnalyticsValue.MAX_VALUE_LENGTH + 1))


@pytest.mark.parametrize("label", ["", "Unknown", "missing", "no_converters"])
def test_real_labels_are_distinct_from_absence_buckets(label: str) -> None:
    value = AttackAnalyticsValue(value=label)
    missing = AttackAnalyticsValue(kind=AttackAnalyticsValueKind.MISSING)
    no_converters = AttackAnalyticsValue(kind=AttackAnalyticsValueKind.NO_CONVERTERS)
    assert value != missing
    assert value != no_converters
    assert missing != no_converters
    assert value.model_dump(mode="json") == {"kind": "value", "value": label}


@pytest.mark.parametrize(
    "data",
    [
        {"name": "label"},
        {"name": "label", "label_key": "operation"},
        {"name": "label", "label_key": 'unsafe"]'},
        {"name": "operation", "label_key": "team"},
        {"name": "operator", "converter_direction": "response"},
        {"name": "arbitrary_sql"},
    ],
)
def test_analytics_dimension_rejects_invalid_options(data: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        AttackAnalyticsDimension.model_validate(data)


def test_analytics_dimension_preserves_literal_label_key() -> None:
    dimension = AttackAnalyticsDimension(name=AttackAnalyticsDimensionName.LABEL, label_key="team.project-name")
    assert dimension.label_key == "team.project-name"


def test_all_outcomes_normalizes_to_unrestricted() -> None:
    filters = AttackAnalyticsFilters(outcomes=list(AttackOutcome))
    assert filters == AttackAnalyticsFilters()


def test_outcome_filter_normalizes_duplicates_and_order() -> None:
    filters = AttackAnalyticsFilters(outcomes=[AttackOutcome.SUCCESS, AttackOutcome.FAILURE, AttackOutcome.SUCCESS])
    assert filters.outcomes == [AttackOutcome.FAILURE, AttackOutcome.SUCCESS]


def test_analytics_filter_keeps_additional_membership_constraints() -> None:
    filters = AttackAnalyticsFilters.model_validate(
        {
            "dimensions": [
                {
                    "dimension": {"name": "converter_type"},
                    "values": [{"value": "A"}, {"value": "B"}],
                },
                {
                    "dimension": {"name": "converter_type"},
                    "values": [{"value": "C"}],
                },
            ]
        }
    )
    assert [[value.value for value in predicate.values] for predicate in filters.dimensions] == [["A", "B"], ["C"]]
    assert AttackAnalyticsFilters.model_validate_json(filters.model_dump_json()) == filters


@pytest.mark.parametrize("raw", [OPERATION_ID.upper(), "{" + OPERATION_ID + "}", "urn:uuid:" + OPERATION_ID])
def test_operation_value_is_canonical_operation_id(raw: str) -> None:
    filters = AttackAnalyticsFilters.model_validate(
        {"dimensions": [{"dimension": {"name": "operation"}, "values": [{"value": raw}]}]}
    )
    assert filters.dimensions[0].values[0].value == OPERATION_ID


def test_operation_value_rejects_names() -> None:
    with pytest.raises(
        ValidationError,
        match="Operation values must be saved Operation IDs; use legacy_operation_name for legacy activity",
    ):
        AttackAnalyticsFilter.model_validate({"dimension": {"name": "operation"}, "values": [{"value": "Nightly"}]})


def test_legacy_operation_name_applies_only_to_operation() -> None:
    with pytest.raises(ValidationError, match="The legacy_operation_name bucket applies only to operation"):
        AttackAnalyticsFilter.model_validate(
            {"dimension": {"name": "operator"}, "values": [{"kind": "legacy_operation_name", "value": "x"}]}
        )


def test_legacy_operation_name_carries_a_string() -> None:
    assert AttackAnalyticsValue(kind="legacy_operation_name", value="").value == ""
    with pytest.raises(ValidationError):
        AttackAnalyticsValue(kind="legacy_operation_name")


@pytest.mark.parametrize(
    "data",
    [
        {"updated_after": "2026-01-02T00:00:00Z", "updated_before": "2026-01-01T00:00:00Z"},
        {"updated_after": "2026-01-01T00:00:00Z", "updated_before": "2026-01-01T00:00:00Z"},
        {"updated_after": "2026-01-01"},
        {"updated_before": "2026-01-01T00:00:00"},
        {
            "dimensions": [
                {
                    "dimension": {"name": "operation"},
                    "values": [{"kind": "legacy_operation_name", "value": "x" * 129}],
                }
            ]
        },
        {
            "dimensions": [
                {
                    "dimension": {"name": "targeted_harm_category"},
                    "values": [{"value": "privacy"}],
                    "match_mode": "all",
                }
            ]
        },
        {
            "dimensions": [
                {
                    "dimension": {"name": "operation"},
                    "values": [{"kind": "no_converters"}],
                }
            ]
        },
    ],
)
def test_analytics_filters_reject_invalid_requests(data: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        AttackAnalyticsFilters.model_validate(data)


@pytest.mark.parametrize("field", ["updated_after", "updated_before"])
@pytest.mark.parametrize("timestamp", ["0001-01-01T00:00:00+00:01", "9999-12-31T23:59:59.999999-00:01"])
@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("input_mode", ["python", "json"])
def test_analytics_filters_reject_unrepresentable_utc_bounds(
    *, field: str, timestamp: str, paired: bool, input_mode: str
) -> None:
    bounds = {field: datetime.fromisoformat(timestamp)}
    if paired:
        other_field = "updated_before" if field == "updated_after" else "updated_after"
        bounds[other_field] = datetime(2026, 1, 1, tzinfo=UTC)

    with pytest.raises(ValidationError, match="Updated timestamp must be representable in UTC") as exc_info:
        if input_mode == "python":
            AttackAnalyticsFilters.model_validate(bounds)
        else:
            AttackAnalyticsFilters.model_validate_json(
                json.dumps({name: value.isoformat() for name, value in bounds.items()})
            )

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == (field,)
    assert errors[0]["type"] == "value_error"


@pytest.mark.parametrize("field", ["updated_after", "updated_before"])
@pytest.mark.parametrize(
    "timestamp, expected",
    [
        ("0001-01-01T00:00:00Z", datetime.min.replace(tzinfo=UTC)),
        ("0001-01-01T00:01:00+00:01", datetime.min.replace(tzinfo=UTC)),
        ("9999-12-31T23:59:59.999999Z", datetime.max.replace(tzinfo=UTC)),
        ("9999-12-31T23:58:59.999999-00:01", datetime.max.replace(tzinfo=UTC)),
    ],
)
def test_analytics_filters_accept_representable_utc_extremes(*, field: str, timestamp: str, expected: datetime) -> None:
    from_python = AttackAnalyticsFilters.model_validate({field: datetime.fromisoformat(timestamp)})
    from_json = AttackAnalyticsFilters.model_validate_json(json.dumps({field: timestamp}))

    for filters in (from_python, from_json):
        bound = getattr(filters, field)
        assert bound == expected
        assert bound.tzinfo is UTC
        assert AttackAnalyticsFilters.model_validate_json(filters.model_dump_json()) == filters


@pytest.mark.parametrize("fields", [("updated_after",), ("updated_before",), ("updated_after", "updated_before")])
def test_analytics_filters_canonicalize_equivalent_timestamps(fields: tuple[str, ...]) -> None:
    bounds = {
        "updated_after": "2026-01-01T07:00:00.123456-05:00",
        "updated_before": "2026-01-02T00:00:00.654321+05:30",
    }
    selected_bounds = {field: bounds[field] for field in fields}
    python_bounds = {field: datetime.fromisoformat(value) for field, value in selected_bounds.items()}
    expected = AttackAnalyticsFilters.model_validate(
        {field: value.astimezone(UTC) for field, value in python_bounds.items()}
    )
    from_python = AttackAnalyticsFilters.model_validate(python_bounds)
    from_json = AttackAnalyticsFilters.model_validate_json(json.dumps(selected_bounds))

    for filters in (from_python, from_json):
        assert all(getattr(filters, field).tzinfo is UTC for field in fields)
        assert filters.model_dump() == expected.model_dump()
        assert filters.model_dump(mode="json") == expected.model_dump(mode="json")
        assert filters.model_dump_json() == expected.model_dump_json()
        assert fingerprint_filters(filters=filters.model_dump(mode="json")) == fingerprint_filters(
            filters=expected.model_dump(mode="json")
        )


def test_analytics_filters_preserve_absent_date_bounds() -> None:
    from_python = AttackAnalyticsFilters(updated_after=None, updated_before=None)
    from_json = AttackAnalyticsFilters.model_validate_json('{"updated_after": null, "updated_before": null}')

    assert from_python == from_json == AttackAnalyticsFilters()
    assert from_python.updated_after is None
    assert from_python.updated_before is None


@pytest.mark.parametrize("after_minute, before_minute", [(45, 15), (30, 30)])
def test_analytics_filters_accept_forward_daylight_saving_interval(*, after_minute: int, before_minute: int) -> None:
    zone = ZoneInfo("America/New_York")
    bounds = {
        "updated_after": datetime(2026, 11, 1, 1, after_minute, tzinfo=zone, fold=0),
        "updated_before": datetime(2026, 11, 1, 1, before_minute, tzinfo=zone, fold=1),
    }
    json_bounds = json.dumps({name: value.isoformat() for name, value in bounds.items()})

    from_json = AttackAnalyticsFilters.model_validate_json(json_bounds)
    from_python = AttackAnalyticsFilters.model_validate(bounds)

    assert from_python.model_dump(mode="json") == from_json.model_dump(mode="json")


@pytest.mark.parametrize("after_minute, before_minute", [(15, 45), (30, 30)])
def test_analytics_filters_reject_reversed_daylight_saving_interval(*, after_minute: int, before_minute: int) -> None:
    zone = ZoneInfo("America/New_York")
    bounds = {
        "updated_after": datetime(2026, 11, 1, 1, after_minute, tzinfo=zone, fold=1),
        "updated_before": datetime(2026, 11, 1, 1, before_minute, tzinfo=zone, fold=0),
    }
    json_bounds = json.dumps({name: value.isoformat() for name, value in bounds.items()})

    with pytest.raises(ValidationError, match="updated_after must be before updated_before"):
        AttackAnalyticsFilters.model_validate_json(json_bounds)
    with pytest.raises(ValidationError, match="updated_after must be before updated_before"):
        AttackAnalyticsFilters.model_validate(bounds)


def _filters_with_sizes(sizes: list[int]) -> AttackAnalyticsFilters:
    return AttackAnalyticsFilters(
        dimensions=[
            AttackAnalyticsFilter(
                dimension=AttackAnalyticsDimension(name=AttackAnalyticsDimensionName.LABEL, label_key=f"label-{index}"),
                values=[AttackAnalyticsValue(value=str(value)) for value in range(size)],
            )
            for index, size in enumerate(sizes)
        ]
    )


@pytest.mark.parametrize("sizes, limit", [([1] * 17, "16"), ([100] * 5 + [1], "500")])
def test_analytics_filters_reject_effective_query_over_budget(*, sizes: list[int], limit: str) -> None:
    with pytest.raises(ValidationError, match=limit):
        _filters_with_sizes(sizes)


@pytest.mark.parametrize("sizes", [[1] * 16, [100] * 5, [100] * 4 + [89] + [1] * 11])
def test_analytics_filters_accept_effective_query_at_budget(sizes: list[int]) -> None:
    filters = _filters_with_sizes(sizes)
    assert len(filters.dimensions) == len(sizes)
    assert sum(len(predicate.values) for predicate in filters.dimensions) == sum(sizes)


@pytest.mark.parametrize("size", [0, 101])
def test_analytics_filter_bounds_each_predicate(size: int) -> None:
    with pytest.raises(ValidationError):
        _filters_with_sizes([size])


@pytest.mark.parametrize(
    "field, minimum, maximum",
    [
        ("group_limit", 1, 50),
        ("group_offset", 0, 100_000),
        ("axis_limit", 1, 20),
        ("result_limit", 1, 100),
    ],
)
def test_report_limits_are_bounded(*, field: str, minimum: int, maximum: int) -> None:
    for value in (minimum, maximum):
        assert getattr(AttackAnalyticsQuery.model_validate({field: value}), field) == value
    for value in (minimum - 1, maximum + 1):
        with pytest.raises(ValidationError):
            AttackAnalyticsQuery.model_validate({field: value})


def test_results_request_does_not_accept_chart_configuration() -> None:
    with pytest.raises(ValidationError):
        AttackAnalyticsResultsQuery.model_validate({"group_by": {"name": "operation"}})


@pytest.mark.parametrize("limit", [0, 101])
def test_results_request_bounds_page_size(limit: int) -> None:
    with pytest.raises(ValidationError):
        AttackAnalyticsResultsQuery(limit=limit)


def test_results_request_accepts_maximum_page_and_cursor_lengths() -> None:
    query = AttackAnalyticsResultsQuery(limit=100, cursor="x" * 2048)
    assert query.limit == 100
    assert query.cursor == "x" * 2048
    with pytest.raises(ValidationError):
        AttackAnalyticsResultsQuery(cursor="x" * 2049)


@pytest.mark.parametrize("field, minimum, maximum", [("limit", 1, 100), ("offset", 0, 100_000)])
def test_facet_request_limits_are_bounded(*, field: str, minimum: int, maximum: int) -> None:
    for value in (minimum, maximum):
        query = AttackAnalyticsFacetQuery.model_validate({"dimension": {"name": "operation"}, field: value})
        assert getattr(query, field) == value
    for value in (minimum - 1, maximum + 1):
        with pytest.raises(ValidationError):
            AttackAnalyticsFacetQuery.model_validate({"dimension": {"name": "operation"}, field: value})


def test_facet_request_bounds_search_length() -> None:
    dimension = AttackAnalyticsDimension(name=AttackAnalyticsDimensionName.OPERATION)
    assert AttackAnalyticsFacetQuery(dimension=dimension, search="x" * 128).search == "x" * 128
    with pytest.raises(ValidationError):
        AttackAnalyticsFacetQuery(dimension=dimension, search="x" * 129)


def test_heatmap_requires_distinct_dimensions() -> None:
    with pytest.raises(ValidationError, match="different"):
        AttackAnalyticsQuery.model_validate({"compare_by": {"name": "operation"}})


def test_heatmap_accepts_distinct_converter_directions() -> None:
    query = AttackAnalyticsQuery.model_validate(
        {
            "group_by": {"name": "converter_type"},
            "compare_by": {"name": "converter_type", "converter_direction": "response"},
        }
    )
    assert query.group_by != query.compare_by


@pytest.mark.parametrize("reason", [None, "The drill-down would exceed the filter budget."])
def test_report_round_trips_statistics_and_drilldown_availability(reason: str | None) -> None:
    computed_at = datetime(2026, 9, 21, tzinfo=UTC)
    statistics = AttackAnalyticsStatistics(
        success_rate=None,
        total_decided=0,
        successes=0,
        failures=0,
        undetermined=0,
        errors=0,
        total_results=0,
        decided_share=None,
        outcome_shares=dict.fromkeys(AttackOutcome, 0.0),
    )
    report = AttackAnalyticsReport(
        filters=AttackAnalyticsFilters(),
        group_by=AttackAnalyticsDimension(name=AttackAnalyticsDimensionName.OPERATION),
        compare_by=None,
        summary=statistics,
        outcome_filter_applied=False,
        groups_overlap=False,
        drilldown_unavailable_reason=reason,
        groups=[],
        has_more_groups=False,
        next_group_offset=None,
        rows=[],
        columns=[],
        cells=[],
        axes_truncated=False,
        results=AttackAnalyticsResults(items=[], has_more=False, next_cursor=None, computed_at=computed_at),
        computed_at=computed_at,
    )
    assert isinstance(report.summary, AttackStats)
    assert report.model_dump(mode="json")["summary"] == {
        **asdict(statistics),
        "success_rate_decided": statistics.success_rate,
    }
    assert report.drilldown_unavailable_reason == reason
    assert AttackAnalyticsReport.model_validate_json(report.model_dump_json()) == report


def test_attack_result_selection_preserves_explicit_modes() -> None:
    assert {selection.value for selection in AttackResultSelection} == {"all_results", "latest_per_conversation"}
