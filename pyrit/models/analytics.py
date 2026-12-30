# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Lightweight contracts for querying persisted attack outcomes."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import MAX_EMAX, MIN_EMIN, ROUND_HALF_EVEN, Context, Decimal, localcontext
from enum import StrEnum
from functools import lru_cache
from math import isclose, isfinite, nextafter
from typing import Annotated, Any, ClassVar, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator
from pydantic.dataclasses import dataclass as validated_dataclass

from pyrit.common.text_search import validate_text_search
from pyrit.models.results.attack_result import AttackOutcome

_OutcomeCount = Annotated[int, Field(strict=True, ge=0)]
_OutcomeRate = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
_WILSON_DECIMAL_CONTEXT = Context(
    prec=50,
    rounding=ROUND_HALF_EVEN,
    Emin=MIN_EMIN,
    Emax=MAX_EMAX,
    capitals=1,
    clamp=0,
    flags=[],
    traps=[],
)
WILSON_Z_95 = Decimal("1.959963984540054")


def compute_wilson_ci(*, successes: int, total: int) -> tuple[float | None, float | None]:
    """
    Calculate the 95% Wilson score confidence interval for a proportion.

    Args:
        successes (int): Number of successful observations.
        total (int): Total number of decided observations.

    Returns:
        tuple[float | None, float | None]: The (lower, upper) confidence interval bounds,
            or (None, None) when total is 0.
    """
    if not total:
        return None, None
    return _wilson_ci(successes=successes, total=total)


# Reports compute and validate the interval for hundreds of cells that share few distinct counts.
@lru_cache(maxsize=4096)
def _wilson_ci(*, successes: int, total: int) -> tuple[float, float]:
    with localcontext(_WILSON_DECIMAL_CONTEXT):
        lower_decimal, upper_decimal = compute_wilson_bounds_decimal(successes=successes, total=total)
        return probability_bounds_to_float(lower=lower_decimal, upper=upper_decimal)


def probability_bounds_to_float(*, lower: Decimal, upper: Decimal) -> tuple[float, float]:
    """
    Convert ``Decimal`` probability bounds to ``float``, keeping a positive upper bound above zero.

    A positive upper bound that underflows to ``0.0`` becomes the smallest positive ``float``
    so the interval does not exclude the estimate it bounds.

    Args:
        lower (Decimal): Lower probability bound.
        upper (Decimal): Upper probability bound.

    Returns:
        tuple[float, float]: The (lower, upper) bounds as ``float`` values.
    """
    upper_float = float(upper)
    if upper_float == 0.0 and upper > 0:
        upper_float = nextafter(0.0, 1.0)
    return float(lower), upper_float


def compute_wilson_bounds_decimal(*, successes: int, total: int) -> tuple[Decimal, Decimal]:
    """
    Compute 95% Wilson score bounds as ``Decimal`` values in the active Decimal context.

    Callers choose the context precision, so huge counts can keep digits a ``float`` would lose.

    Args:
        successes (int): Number of successful observations.
        total (int): Total number of decided observations; must be positive.

    Returns:
        tuple[Decimal, Decimal]: The (lower, upper) bounds in ``[0, 1]``.

    Raises:
        ValueError: If total is not positive or successes is outside ``[0, total]``.
    """
    if total <= 0:
        raise ValueError("total must be positive")
    if not 0 <= successes <= total:
        raise ValueError("successes must be between 0 and total")
    n = Decimal(total)
    p = Decimal(successes) / n
    q = Decimal(total - successes) / n
    z2_inv_n = (WILSON_Z_95 * WILSON_Z_95) / n
    denom = Decimal(1) + z2_inv_n
    center = (p + Decimal("0.5") * z2_inv_n) / denom
    half_width = (WILSON_Z_95 * ((p * q + Decimal("0.25") * z2_inv_n) / n).sqrt()) / denom
    lower = Decimal(0) if successes == 0 else max(Decimal(0), center - half_width)
    upper = Decimal(1) if successes == total else min(Decimal(1), center + half_width)
    return lower, upper


@dataclass
class AttackStats:
    """Compatible six-field statistics for attack analysis results."""

    success_rate: float | None
    total_decided: int
    successes: int
    failures: int
    undetermined: int
    errors: int

    @property
    def success_rate_decided(self) -> float | None:
        """The decided-only rate, exposed without changing the legacy dataclass fields."""
        return self.success_rate


@validated_dataclass(config=ConfigDict(revalidate_instances="always", extra="forbid"))
class AttackAnalyticsStatistics(AttackStats):
    """
    Shared outcome statistics for saved results or selected scenario execution units.

    ``success_rate_decided`` (also available as ``success_rate``) uses successes /
    decided results; errors and undetermined outcomes do not enter that denominator.
    ``success_rate_ci_lower`` and ``success_rate_ci_upper`` give the 95% Wilson score
    confidence interval for ``success_rate_decided`` (``None`` when ``total_decided == 0``
    or when omitted on older payloads).
    ``success_rate_all`` instead includes
    every outcome in its denominator, as do ``decided_share`` and ``outcome_shares``.
    Rates with no applicable denominator are ``None``; shares for an empty cohort
    are zero. All proportions are in the range 0 through 1.

    Analytics calculates these values after selecting the counted population.
    ``total_results`` can therefore describe distinct saved IDs or latest scenario
    units. The model does not select attempts or infer a counting policy.
    Construction and explicit revalidation reject contradictory supplied values.
    The nullable all-outcome rate and confidence-interval bounds preserve older
    payloads that omit those fields.
    """

    success_rate: _OutcomeRate | None
    total_decided: _OutcomeCount
    successes: _OutcomeCount
    failures: _OutcomeCount
    undetermined: _OutcomeCount
    errors: _OutcomeCount
    total_results: _OutcomeCount
    decided_share: _OutcomeRate | None
    outcome_shares: dict[AttackOutcome, _OutcomeRate]
    success_rate_all: _OutcomeRate | None = field(default=None, kw_only=True)
    success_rate_ci_lower: _OutcomeRate | None = field(default=None, kw_only=True)
    success_rate_ci_upper: _OutcomeRate | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        """Validate the supplied statistics without recalculating or replacing fields."""
        self.validate_consistency()

    @computed_field  # type: ignore[prop-decorator]
    @property
    def success_rate_decided(self) -> float | None:
        """The explicit decided-only rate; a read-only alias of ``success_rate``."""
        return self.success_rate

    def validate_consistency(self) -> None:
        """
        Check supplied counts, totals, rates, and shares without replacing any of them.

        This also validates mutable instances at analytics input boundaries.
        Analytics remains responsible for calculating statistics from counts.

        Raises:
            ValueError: If a count is invalid or a derived value contradicts its counts.
        """
        counts = {
            AttackOutcome.SUCCESS: self.successes,
            AttackOutcome.FAILURE: self.failures,
            AttackOutcome.UNDETERMINED: self.undetermined,
            AttackOutcome.ERROR: self.errors,
        }
        if any(
            type(count) is not int or count < 0 for count in (*counts.values(), self.total_decided, self.total_results)
        ):
            raise ValueError("Outcome counts and totals must be nonnegative integers.")
        if self.total_decided != self.successes + self.failures:
            raise ValueError("total_decided must equal successes plus failures.")
        if self.total_results != sum(counts.values()):
            raise ValueError("total_results must equal the sum of all outcome counts.")
        self._validate_rate(
            name="success_rate", value=self.success_rate, numerator=self.successes, denominator=self.total_decided
        )
        self._validate_wilson_ci(
            lower=self.success_rate_ci_lower,
            upper=self.success_rate_ci_upper,
            numerator=self.successes,
            denominator=self.total_decided,
        )
        self._validate_rate(
            name="decided_share", value=self.decided_share, numerator=self.total_decided, denominator=self.total_results
        )
        if self.success_rate_all is not None:
            self._validate_rate(
                name="success_rate_all",
                value=self.success_rate_all,
                numerator=self.successes,
                denominator=self.total_results,
            )
        if set(self.outcome_shares) != set(AttackOutcome):
            raise ValueError("outcome_shares must contain each supported outcome exactly once.")
        for outcome, count in counts.items():
            self._validate_rate(
                name=f"outcome_shares.{outcome.value}",
                value=self.outcome_shares[outcome],
                numerator=count,
                denominator=self.total_results,
                empty=0.0,
            )

    @model_validator(mode="before")
    @classmethod
    def _normalize_success_rate_alias(cls, value: Any) -> Any:
        """
        Accept either rate name in validated payloads, rejecting disagreeing aliases.

        Returns:
            Any: The payload with one stored decided-rate value.

        Raises:
            ValueError: If both rate names are supplied with different values.
        """
        if isinstance(value, dict) and "success_rate_decided" in value:
            value = dict(value)
            rate = value.pop("success_rate_decided")
            if "success_rate" in value and value["success_rate"] != rate:
                raise ValueError("success_rate and success_rate_decided must agree.")
            value["success_rate"] = rate
        return value

    @staticmethod
    def _validate_rate(
        *, name: str, value: float | None, numerator: int, denominator: int, empty: float | None = None
    ) -> None:
        if denominator == 0 and value is None and empty is None:
            return
        if (
            value is None
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or not 0 <= value <= 1
            or (denominator == 0 and value != empty)
            or (denominator > 0 and not isclose(value, numerator / denominator, rel_tol=1e-12, abs_tol=0.0))
        ):
            raise ValueError(f"{name} must agree with its outcome counts.")

    @staticmethod
    def _validate_wilson_ci(*, lower: float | None, upper: float | None, numerator: int, denominator: int) -> None:
        if lower is None and upper is None:
            return
        if (
            denominator == 0
            or lower is None
            or upper is None
            or isinstance(lower, bool)
            or isinstance(upper, bool)
            or not isinstance(lower, (int, float))
            or not isinstance(upper, (int, float))
            or not isfinite(lower)
            or not isfinite(upper)
            or not 0 <= lower <= upper <= 1
        ):
            raise ValueError("success_rate confidence interval must agree with its outcome counts.")
        expected_lower, expected_upper = compute_wilson_ci(successes=numerator, total=denominator)
        if (
            expected_lower is None
            or expected_upper is None
            or not (
                isclose(lower, expected_lower, rel_tol=1e-12, abs_tol=0.0)
                and isclose(upper, expected_upper, rel_tol=1e-12, abs_tol=0.0)
            )
        ):
            raise ValueError("success_rate confidence interval must agree with its outcome counts.")


# Preserve the existing class/constructor identity while sharing it beyond attack reports.
OutcomeStatistics = AttackAnalyticsStatistics


class AttackResultSelection(StrEnum):
    """
    The identity used when selecting persisted results.

    ``ALL_RESULTS`` keeps different result IDs distinct even when they share a
    conversation. ``LATEST_PER_CONVERSATION`` represents the legacy
    newest-matching-result-per-conversation behavior. Defining these modes does
    not change any caller's selection policy.
    """

    ALL_RESULTS = "all_results"
    LATEST_PER_CONVERSATION = "latest_per_conversation"


class AttackAnalyticsDimensionName(StrEnum):
    """
    Supported dimensions from saved result metadata, not current registry state.

    Objective-target keys use a persisted, versioned evaluation identity so
    deployment details do not split equivalent configurations. Scenario keys
    identify saved runs, not their possibly repeated display names.
    Operation keys are saved Operation IDs; legacy activity saved with only an
    Operation name uses ``legacy_operation_name`` keys.
    Harm categories describe the attack's intended coverage, not detected harms.
    Converter membership describes recorded usage, not an ordered per-turn pipeline.
    """

    OPERATION = "operation"
    OPERATOR = "operator"
    TARGETED_HARM_CATEGORY = "targeted_harm_category"
    ATTACK_TYPE = "attack_type"
    CONVERTER_TYPE = "converter_type"
    OBJECTIVE_TARGET = "objective_target"
    MODEL = "model"
    SCENARIO = "scenario"
    LABEL = "label"


class AttackAnalyticsConverterDirection(StrEnum):
    """The converter pipeline recorded on an attack."""

    REQUEST = "request"
    RESPONSE = "response"


class AttackAnalyticsMatchMode(StrEnum):
    """How values within one dimension predicate are combined."""

    ANY = "any"
    ALL = "all"


class AttackAnalyticsValueKind(StrEnum):
    """Disambiguate real metadata from missing values, empty pipelines, and legacy Operation names."""

    VALUE = "value"
    MISSING = "missing"
    NO_CONVERTERS = "no_converters"
    LEGACY_OPERATION_NAME = "legacy_operation_name"


class _AnalyticsModel(BaseModel):
    """Reject unknown fields rather than silently broadening a misspelled query."""

    model_config = ConfigDict(extra="forbid")


class AttackAnalyticsDimension(_AnalyticsModel):
    """
    A metadata dimension, optionally selecting a literal label key or pipeline side.

    Label keys containing dots are still literal keys, not nested JSON paths.
    The dedicated operation/operator dimensions must be used for attribution.
    """

    name: AttackAnalyticsDimensionName
    label_key: str | None = Field(default=None, min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")
    converter_direction: AttackAnalyticsConverterDirection = AttackAnalyticsConverterDirection.REQUEST

    @model_validator(mode="after")
    def _validate_options(self) -> Self:
        """
        Reject options that do not belong to the selected dimension.

        Returns:
            Self: The validated dimension.

        Raises:
            ValueError: If a label key or converter direction is used on the wrong dimension.
        """
        if (self.name is AttackAnalyticsDimensionName.LABEL) != (self.label_key is not None):
            raise ValueError("label_key is required only for the label dimension")
        if (
            self.name is not AttackAnalyticsDimensionName.CONVERTER_TYPE
            and self.converter_direction is not AttackAnalyticsConverterDirection.REQUEST
        ):
            raise ValueError("converter_direction applies only to converter_type")
        if self.label_key in {"operator", "operation"}:
            raise ValueError("Use the dedicated operator or operation dimension")
        return self


class AttackAnalyticsValue(_AnalyticsModel):
    """
    An exact metadata value, a legacy Operation name, or an explicit absence bucket.

    A real empty string or a label named "Unknown" remains a ``VALUE``.
    ``LEGACY_OPERATION_NAME`` carries the stored name, possibly empty, of activity
    saved without an Operation ID.
    ``MISSING`` and ``NO_CONVERTERS`` carry no string, so neither can collide with
    user metadata; an absent identifier is different from a known empty pipeline.
    """

    MAX_VALUE_LENGTH: ClassVar[int] = 4096

    kind: AttackAnalyticsValueKind = AttackAnalyticsValueKind.VALUE
    value: str | None = Field(default=None, max_length=MAX_VALUE_LENGTH)

    @model_validator(mode="after")
    def _validate_value(self) -> Self:
        """
        Enforce the exclusive real-value versus absence representation.

        Returns:
            Self: The validated key.

        Raises:
            ValueError: If a value or legacy name has no string or an absence key carries a string.
        """
        carries_text = self.kind in {AttackAnalyticsValueKind.VALUE, AttackAnalyticsValueKind.LEGACY_OPERATION_NAME}
        if carries_text != (self.value is not None):
            raise ValueError("Only value and legacy_operation_name buckets have a string value")
        return self


class AttackAnalyticsFilter(_AnalyticsModel):
    """
    One predicate, with ANY/ALL applied only to the values inside this predicate.

    Separate predicates are AND-combined, including repeated predicates for the
    same dimension. A drill-down must append its predicate instead of replacing
    an existing converter ANY filter and unintentionally broadening the cohort.
    """

    dimension: AttackAnalyticsDimension
    values: list[AttackAnalyticsValue] = Field(min_length=1, max_length=100)
    match_mode: AttackAnalyticsMatchMode = AttackAnalyticsMatchMode.ANY

    @model_validator(mode="after")
    def _validate_values(self) -> Self:
        """
        Restrict special buckets to their dimensions, bound attribution values, and canonicalize Operation IDs.

        Returns:
            Self: The validated predicate, with Operation ``VALUE`` keys stored as lowercase UUID strings.

        Raises:
            ValueError: If matching semantics, bucket kinds, attribution lengths, or Operation IDs are invalid.
        """
        converter = self.dimension.name is AttackAnalyticsDimensionName.CONVERTER_TYPE
        operation = self.dimension.name is AttackAnalyticsDimensionName.OPERATION
        if self.match_mode is AttackAnalyticsMatchMode.ALL and not converter:
            raise ValueError("ALL matching is supported only for converter_type")
        for value in self.values:
            if value.kind is AttackAnalyticsValueKind.NO_CONVERTERS and not converter:
                raise ValueError("The no_converters bucket applies only to converter_type")
            if value.kind is AttackAnalyticsValueKind.LEGACY_OPERATION_NAME and not operation:
                raise ValueError("The legacy_operation_name bucket applies only to operation")
            if (
                self.dimension.name
                in {
                    AttackAnalyticsDimensionName.OPERATION,
                    AttackAnalyticsDimensionName.OPERATOR,
                }
                and value.value is not None
                and len(value.value) > 128
            ):
                raise ValueError("Operator and operation values must not exceed 128 characters")
        if operation:
            self.values = [self._canonical_operation_key(value) for value in self.values]
        return self

    @staticmethod
    def _canonical_operation_key(value: AttackAnalyticsValue) -> AttackAnalyticsValue:
        """
        Copy a saved Operation ID key into canonical form, leaving the caller's key unchanged.

        Returns:
            AttackAnalyticsValue: A canonical copy of a ``VALUE`` key, or any other key as given.

        Raises:
            ValueError: If a ``VALUE`` key is not a UUID.
        """
        if value.kind is not AttackAnalyticsValueKind.VALUE or value.value is None:
            return value
        try:
            operation_id = uuid.UUID(value.value)
        except ValueError as error:
            raise ValueError(
                "Operation values must be saved Operation IDs; use legacy_operation_name for legacy activity"
            ) from error
        return value.model_copy(update={"value": str(operation_id)})


class AttackAnalyticsFilters(_AnalyticsModel):
    """
    The shared cohort selection for reports, facets, and result pages.

    No predicates and no outcomes means unrestricted saved results. All four
    outcomes normalize to the same unrestricted representation. Updated bounds
    form a half-open interval [after, before) over last-modified timestamps, not
    attack execution time. Bounds are stored as UTC instants; values outside the
    supported UTC datetime range are rejected.
    Request-size limits bound work without sampling results.
    """

    MAX_PREDICATES: ClassVar[int] = 16
    MAX_VALUES: ClassVar[int] = 500

    dimensions: list[AttackAnalyticsFilter] = Field(default_factory=list, max_length=MAX_PREDICATES)
    outcomes: list[AttackOutcome] = Field(default_factory=list, max_length=4)
    updated_after: AwareDatetime | None = None
    updated_before: AwareDatetime | None = None

    @model_validator(mode="after")
    def _validate_filters(self) -> Self:
        """
        Bound the combined predicates, validate the interval, and canonicalize outcomes.

        Returns:
            Self: The normalized filters used for queries and cursor fingerprints.

        Raises:
            ValueError: If the combined value limit or timestamp ordering is invalid.
        """
        if sum(len(predicate.values) for predicate in self.dimensions) > self.MAX_VALUES:
            raise ValueError(f"At most {self.MAX_VALUES} dimension values may be selected")
        if (
            self.updated_after is not None
            and self.updated_before is not None
            and self.updated_after >= self.updated_before
        ):
            raise ValueError("updated_after must be before updated_before")
        self.outcomes = sorted(set(self.outcomes), key=lambda outcome: outcome.value)
        if set(self.outcomes) == set(AttackOutcome):
            self.outcomes = []
        return self

    @field_validator("updated_after", "updated_before")
    @classmethod
    def _normalize_updated_bound(cls, value: datetime | None) -> datetime | None:
        """
        Store each updated bound as a representable UTC instant.

        Args:
            value (datetime | None): The timezone-aware bound, if supplied.

        Returns:
            datetime | None: The bound normalized to UTC, or None.

        Raises:
            ValueError: If the bound is outside the supported UTC datetime range.
        """
        if value is None:
            return None
        try:
            return value.astimezone(UTC)
        except OverflowError as exc:
            raise ValueError("Updated timestamp must be representable in UTC") from exc


class AttackAnalyticsQuery(_AnalyticsModel):
    """
    A report request, including the initial lightweight result page.

    ``compare_by=None`` requests one-dimensional groups; otherwise the response
    contains a bounded heatmap. Group offset/limits paginate groups, not individual
    attacks. Result and axis limits affect displayed output, never the cohort totals.
    """

    filters: AttackAnalyticsFilters = Field(default_factory=AttackAnalyticsFilters)
    group_by: AttackAnalyticsDimension = Field(
        default_factory=lambda: AttackAnalyticsDimension(name=AttackAnalyticsDimensionName.OPERATION)
    )
    compare_by: AttackAnalyticsDimension | None = None
    group_limit: int = Field(default=15, ge=1, le=50)
    group_offset: int = Field(default=0, ge=0, le=100_000)
    axis_limit: int = Field(default=20, ge=1, le=20)
    result_limit: int = Field(default=25, ge=1, le=100)

    @model_validator(mode="after")
    def _validate_dimensions(self) -> Self:
        """
        Reject a matrix whose axes select the identical dimension.

        Returns:
            Self: The validated report query.

        Raises:
            ValueError: If both axes are identical.
        """
        if self.compare_by == self.group_by:
            raise ValueError("Heatmap dimensions must be different")
        return self


class AttackAnalyticsResultsQuery(_AnalyticsModel):
    """
    A results-only request that does not recalculate aggregates.

    The opaque cursor belongs to these filters and must be discarded when the
    cohort changes. Each page is a new read, not a frozen snapshot of an old report.
    """

    filters: AttackAnalyticsFilters = Field(default_factory=AttackAnalyticsFilters)
    cursor: str | None = Field(default=None, max_length=2048)
    limit: int = Field(default=25, ge=1, le=100)


class AttackAnalyticsFacetQuery(_AnalyticsModel):
    """
    A bounded lookup for one opened filter control.

    Other dimension predicates and outcome/date restrictions remain active.
    Predicates on this exact dimension are omitted so alternatives remain
    discoverable. Search is a case-insensitive literal substring of option labels,
    not attack objectives. ``search_pattern`` supplies a full LIKE pattern instead,
    with '%' and '_' wildcards and '/' escaping.
    """

    filters: AttackAnalyticsFilters = Field(default_factory=AttackAnalyticsFilters)
    dimension: AttackAnalyticsDimension
    search: str | None = Field(default=None, max_length=128)
    search_pattern: str | None = Field(default=None, max_length=128)
    offset: int = Field(default=0, ge=0, le=100_000)
    limit: int = Field(default=50, ge=1, le=100)

    @model_validator(mode="after")
    def _validate_search(self) -> Self:
        validate_text_search(value=self.search, pattern=self.search_pattern)
        return self


class AttackAnalyticsOption(_AnalyticsModel):
    """A filter or axis option with a stable, typed key."""

    key: AttackAnalyticsValue
    label: str


class AttackAnalyticsGroup(AttackAnalyticsOption):
    """One grouped outcome aggregate and its additional drill-down predicate."""

    statistics: AttackAnalyticsStatistics
    drilldown_filters: list[AttackAnalyticsFilter]


class AttackAnalyticsCell(_AnalyticsModel):
    """A heatmap cell and the predicates that select its exact cohort."""

    row: AttackAnalyticsValue
    column: AttackAnalyticsValue
    statistics: AttackAnalyticsStatistics
    drilldown_filters: list[AttackAnalyticsFilter]


class AttackAnalyticsResultRow(_AnalyticsModel):
    """A lightweight result projection retaining the exact target content hash for inspection."""

    attack_result_id: str
    objective_preview: str
    outcome: AttackOutcome
    updated_at: AwareDatetime
    operation: str | None
    operation_id: str | None
    operator: str | None
    attack_type: str | None
    target_model: str | None
    target_identifier_hash: str | None
    scenario_result_id: str | None
    targeted_harm_categories: list[str]
    request_converters: list[str]
    response_converters: list[str]
    labels: dict[str, str]


class AttackAnalyticsResults(_AnalyticsModel):
    """One fresh result page, independent of the last report's refresh time."""

    items: list[AttackAnalyticsResultRow]
    has_more: bool
    next_cursor: str | None
    computed_at: AwareDatetime


class AttackAnalyticsFacets(_AnalyticsModel):
    """A single page of facet options."""

    items: list[AttackAnalyticsOption]
    has_more: bool
    next_offset: int | None
    computed_at: AwareDatetime


class AttackAnalyticsReport(_AnalyticsModel):
    """
    A coherent saved-result report; all numeric analytics come from the SDK.

    ``computed_at`` belongs to this report and its included first result page.
    ``outcome_filter_applied`` requests the ASR asterisk but never changes the rate
    formula. ``groups_overlap`` warns that multi-valued group/cell totals cannot
    be summed to recover the overall result count. A non-null
    ``drilldown_unavailable_reason`` means appending this chart's predicates would
    exceed the shared filter budget; the current report and result pages remain valid.
    """

    filters: AttackAnalyticsFilters
    group_by: AttackAnalyticsDimension
    compare_by: AttackAnalyticsDimension | None
    summary: AttackAnalyticsStatistics
    outcome_filter_applied: bool
    groups_overlap: bool
    drilldown_unavailable_reason: str | None = None
    groups: list[AttackAnalyticsGroup]
    has_more_groups: bool
    next_group_offset: int | None
    rows: list[AttackAnalyticsOption]
    columns: list[AttackAnalyticsOption]
    cells: list[AttackAnalyticsCell]
    axes_truncated: bool
    results: AttackAnalyticsResults
    computed_at: AwareDatetime
    warnings: list[str] = Field(default_factory=list)
