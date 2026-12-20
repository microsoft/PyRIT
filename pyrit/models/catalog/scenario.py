# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Scenario catalog and run-summary models.

These describe canonical PyRIT entities exposed over the REST catalog and
scenario-run endpoints; both the backend and external REST clients (the CLI
today) consume them. REST envelopes (pagination, list wrappers) stay in
``pyrit.backend.models``.

Validators that affect runtime behavior (``ge``, ``le``) remain on the
canonical models.
"""

from datetime import datetime
from enum import StrEnum
from math import prod
from typing import Annotated, Any, Literal, Self
from uuid import UUID

from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    computed_field,
    field_validator,
    model_validator,
)

from pyrit.models.component_spec import RegisteredComponentReference
from pyrit.models.identifiers.component_identifier import ComponentIdentifier
from pyrit.models.literals import PromptDataType, SeedType
from pyrit.models.parameter import Parameter
from pyrit.models.request_limits import MAX_IDENTIFIER_LENGTH, MAX_ITEMS, MAX_LABEL_KEY_LENGTH, MAX_LABEL_VALUE_LENGTH
from pyrit.models.results.scenario_result import ScenarioRunState
from pyrit.models.retry_event import RetryEvent
from pyrit.models.scenario_dataset import (
    DATASET_FILTERS,
    DatasetExampleSelection,
    DatasetLimitInputValue,
    DatasetSourceInput,
    ScenarioDatasetOptions,
    ScenarioDatasetRequest,
    ScenarioDatasetSettings,
)
from pyrit.models.scenario_dataset_size_estimate import (
    DatasetLimitInput,
    IndeterminateDatasetSize,
    ScenarioDatasetSizeEstimate,
)
from pyrit.models.technique_edit import TechniqueOverride

# Technique tokens can append converter modifiers (``technique:converter.<name>:...``).
_MAX_REQUEST_TECHNIQUE_LENGTH = 4_096
# A seed-group search cursor also carries a dataset name, which JSON may escape to several times its length.
_SEARCH_CURSOR_LENGTH = 4_096
_RequestName = Annotated[str, Field(max_length=MAX_IDENTIFIER_LENGTH)]
_RequestNames = Annotated[list[_RequestName], Field(max_length=MAX_ITEMS)]
_RequestTechniques = Annotated[
    list[Annotated[str, Field(max_length=_MAX_REQUEST_TECHNIQUE_LENGTH)]], Field(max_length=MAX_ITEMS)
]
_RequestFilters = Annotated[dict[_RequestName, _RequestNames], Field(max_length=MAX_ITEMS)]
_RequestParams = Annotated[dict[_RequestName, Any], Field(max_length=MAX_ITEMS)]
_RequestLabels = Annotated[
    dict[
        Annotated[str, Field(max_length=MAX_LABEL_KEY_LENGTH)],
        Annotated[str, Field(max_length=MAX_LABEL_VALUE_LENGTH)],
    ],
    Field(max_length=MAX_ITEMS),
]
_RequestMaxConcurrency = Annotated[int, Field(ge=1, le=100)]
_RequestMaxRetries = Annotated[int, Field(ge=0, le=20)]


def _validate_dataset_filter_mapping(
    value: dict[str, list[str]] | None,
) -> dict[str, list[str]] | None:
    """
    Validate dataset filter keys shared by launch and estimate requests.

    Returns:
        dict[str, list[str]] | None: Validated filters.

    Raises:
        ValueError: If a filter key is not supported.
    """
    for key in value or {}:
        if key not in DATASET_FILTERS:
            raise ValueError(f"Unknown dataset filter '{key}'. Allowed: {', '.join(sorted(DATASET_FILTERS))}.")
    return value


class _ScenarioLaunchOptions(BaseModel):
    """
    Launch fields shared by scenario, preset, and suite launches.

    The objective target is declared by each request because a direct scenario
    run may omit it, while a preset or suite launch must supply it.
    """

    scoring_target_name: _RequestName | None = Field(
        None,
        min_length=1,
        description="Registered target for the scenario's default scoring rubric",
    )
    adversarial_target_name: _RequestName | None = Field(
        None,
        min_length=1,
        description="Registered multi-turn target overriding the adversarial fallback",
    )
    initializers: _RequestNames | None = Field(
        None,
        description="Initializer names to run before each scenario",
    )
    initializer_args: dict[_RequestName, _RequestParams] | None = Field(
        None,
        max_length=MAX_ITEMS,
        description="Per-initializer arguments keyed by initializer name",
    )
    max_concurrency: _RequestMaxConcurrency | None = Field(
        None,
        description="Maximum concurrent operations; omit to use the run default",
    )
    max_retries: _RequestMaxRetries | None = Field(
        None,
        description=(
            "Budget of unplanned failures: objectives that may end incomplete from unexpected exceptions "
            "(each trial counts separately) before the run fails; omit to use the run default"
        ),
    )
    operation_id: UUID | None = Field(None, description="Saved Operation reference, or unassigned")
    labels: _RequestLabels | None = Field(None, description="Labels to attach to memory entries")


class ScenarioLaunchConfiguration(_ScenarioLaunchOptions):
    """Target and execution fields a preset or suite launch supplies."""

    objective_scorer: RegisteredComponentReference | None = None
    target_name: _RequestName = Field(..., min_length=1, description="Registered objective target name")


class ScenarioRunSizeEstimateStatus(StrEnum):
    """Confidence level for a scenario run-size estimate."""

    Exact = "exact"
    Approximate = "approximate"
    Conditional = "conditional"
    Unavailable = "unavailable"


class _DatasetRequestModel(BaseModel):
    """Dataset selection shared by launch and estimate requests."""

    datasets: ScenarioDatasetRequest | None = Field(
        None, description="Dataset sources, limits, fetch policy, and filters. Omit to use scenario defaults."
    )
    example_selection: DatasetExampleSelection | None = Field(
        None,
        description=(
            "Exact seed groups: stored example references and typed seed groups. Omit for named-dataset behavior. "
            "Cannot be combined with sources, filters, limits, fetch, or deprecated dataset fields."
        ),
    )
    dataset_names: _RequestNames | None = Field(None, description="Deprecated; use datasets.sources.")
    max_dataset_size: DatasetLimitInputValue = Field("default", description="Deprecated; use datasets.max_total.")
    dataset_filters: _RequestFilters | None = Field(
        None, description="Deprecated; use datasets.filters. Accepted keys: harm_categories, data_types."
    )

    @property
    def dataset_request(self) -> ScenarioDatasetRequest | None:
        """The dataset edits, converted from the deprecated fields when they are used."""
        if self.datasets is not None or not self._uses_deprecated_dataset_fields():
            return self.datasets
        return ScenarioDatasetRequest(
            sources=[DatasetSourceInput(name=name) for name in self.dataset_names] if self.dataset_names else None,
            max_total=self.max_dataset_size,
            filters=self.dataset_filters or None,
        )

    @field_validator("dataset_filters")
    @classmethod
    def _validate_dataset_filters(cls, value: dict[str, list[str]] | None) -> dict[str, list[str]] | None:
        return _validate_dataset_filter_mapping(value)

    @model_validator(mode="after")
    def _validate_dataset_form(self) -> Self:
        if self.datasets is not None and self._uses_deprecated_dataset_fields():
            raise ValueError("Use either 'datasets' or the deprecated dataset fields, not both.")
        self.dataset_request  # noqa: B018 - converts deprecated fields so invalid values fail here
        return self

    def _uses_deprecated_dataset_fields(self) -> bool:
        return bool(self.dataset_names) or self.max_dataset_size != "default" or bool(self.dataset_filters)


class ScenarioRunSizeEstimateCondition(StrEnum):
    """Reason an estimate remains conditional until launch."""

    TargetCapabilities = "target_capabilities"
    LaunchConfiguration = "launch_configuration"
    PriorExecutionResults = "prior_execution_results"


class ScenarioRunSizeFactor(BaseModel):
    """One labeled multiplicative factor in a run-size component."""

    label: str = Field(..., min_length=1)
    count: int = Field(..., ge=0)


class ScenarioRunSizeComponent(BaseModel):
    """One additive component of a default-run size estimate."""

    label: str = Field(..., min_length=1)
    count: int = Field(..., ge=0)
    factors: list[ScenarioRunSizeFactor] = Field(default_factory=list)
    is_baseline: bool = False
    note: str | None = None

    @model_validator(mode="after")
    def validate_factor_product(self) -> Self:
        """
        Require known component totals to equal their ordered factor product.

        Returns:
            ScenarioRunSizeComponent: The validated component.

        Raises:
            ValueError: If a component with factors has an inconsistent count.
        """
        if self.factors:
            factor_product = prod(factor.count for factor in self.factors)
            if self.count != factor_product:
                raise ValueError(
                    f"Component '{self.label}' count ({self.count}) must equal its factor product ({factor_product})"
                )
        return self


class ScenarioDatasetSizeCap(BaseModel):
    """One configured cap affecting a dataset or compound population."""

    label: str = Field(..., min_length=1)
    count: int = Field(..., ge=1)
    configured_on: Literal["dataset", "configuration", "compound"] = "dataset"
    dataset_name: str | None = None


class ScenarioDatasetSummary(BaseModel):
    """Logical seed-group counts for one default dataset or synthesized population."""

    name: str = Field(..., min_length=1)
    kind: Literal["dataset", "synthesized"] = "dataset"
    logical_seed_group_count: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices("logical_seed_group_count", "seed_group_count"),
    )
    selected_seed_group_count: int | None = Field(default=None, ge=0)
    configured_caps: list[ScenarioDatasetSizeCap] = Field(default_factory=list)
    selection_note: str | None = None


class ScenarioProducerCategoryCounts(BaseModel):
    """Raw attempt totals for one specific producer role."""

    attempts: int = Field(default=0, ge=0)
    errors: int = Field(default=0, ge=0)
    retries: int = Field(default=0, ge=0)


class ScenarioProducerCounts(BaseModel):
    """Raw attempts grouped by their recorded producer role."""

    target_facing: ScenarioProducerCategoryCounts = Field(default_factory=ScenarioProducerCategoryCounts)
    orchestration: ScenarioProducerCategoryCounts = Field(default_factory=ScenarioProducerCategoryCounts)
    unknown: ScenarioProducerCategoryCounts = Field(default_factory=ScenarioProducerCategoryCounts)


class ScenarioTechniqueSummary(BaseModel):
    """One concrete attack technique available to a scenario."""

    name: str = Field(..., min_length=1)
    description: str | None = None
    tags: list[str] = Field(default_factory=list)
    identifier: ComponentIdentifier | None = None


class SeedGroupOutcome(StrEnum):
    """How a scenario treats a passed seed group that it won't run as given."""

    #: A technique or the baseline can't run the group. Under the default ``skip`` incompatible-technique
    #: policy the technique skips it; under ``raise`` a technique's skip fails launch. Launch also fails
    #: when no selected technique can run any group.
    SKIPPED = "skipped"
    #: A technique sends only the group's objective instead of the whole group.
    ADAPTED = "adapted"
    #: The scenario's own seed-group rules refuse the group; launch fails until it is removed.
    REJECTED = "rejected"


class SeedGroupIssue(BaseModel):
    """One passed seed group that a technique, the baseline, or the scenario won't run as given."""

    index: int = Field(..., ge=0, description="Position of the group in the passed seed groups")
    technique: str | None = Field(
        None, description="Technique name, 'baseline', or None for the scenario's own seed-group rules"
    )
    outcome: SeedGroupOutcome
    reason: str = Field(..., min_length=1)


class ScenarioRunSizeEstimate(BaseModel):
    """
    Structured estimate of default planned scenario execution units.

    Counts use the same outer unit as ``ScenarioRunPlan``: one atomic-attack and
    logical-seed-group pair. Retries and internal attack turns are excluded.
    """

    status: ScenarioRunSizeEstimateStatus = ScenarioRunSizeEstimateStatus.Conditional
    total_attack_count: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices("total_attack_count", "estimated_attack_count", "total"),
    )
    minimum_attack_count: int | None = Field(default=None, ge=0)
    maximum_attack_count: int | None = Field(default=None, ge=0)
    condition: ScenarioRunSizeEstimateCondition | None = None
    components: list[ScenarioRunSizeComponent] = Field(default_factory=list)
    datasets: list[ScenarioDatasetSummary] = Field(default_factory=list)
    dataset_size: ScenarioDatasetSizeEstimate = Field(default_factory=IndeterminateDatasetSize)
    dataset_options: ScenarioDatasetOptions = Field(default_factory=ScenarioDatasetOptions)
    dataset_defaults: ScenarioDatasetSettings = Field(default_factory=ScenarioDatasetSettings)
    effective_datasets: ScenarioDatasetSettings = Field(default_factory=ScenarioDatasetSettings)
    dataset_limit: DatasetLimitInput = Field(default_factory=DatasetLimitInput)
    effective_parameters: dict[str, bool | int | float | str | list[str]] = Field(
        default_factory=dict,
        description="Scenario parameter values used by this estimate, including implicit runtime defaults.",
    )
    note: str | None = Field(default=None, validation_alias=AliasChoices("note", "caveat"))
    seed_group_issues: list[SeedGroupIssue] = Field(
        default_factory=list,
        description=(
            "Passed seed groups that a technique or the baseline skips or adapts, or that the scenario rejects, "
            "ordered by position. Empty for named datasets."
        ),
    )
    unresolved_techniques: list[str] = Field(
        default_factory=list,
        description=(
            "Selected techniques that seed_group_issues leave out, since they can't be resolved before the run "
            "is initialized."
        ),
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def estimated_attack_count(self) -> int | None:
        """Compatibility projection of ``total_attack_count``."""
        return self.total_attack_count

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_estimate(cls, data: Any) -> Any:
        """
        Infer status for callers using the original additive estimate fields.

        Returns:
            Any: The normalized estimate input.

        Raises:
            ValueError: If duplicate total fields disagree.
        """
        if not isinstance(data, dict):
            return data

        normalized = dict(data)
        total_field_names = ("total_attack_count", "estimated_attack_count", "total")
        present_total_fields = [key for key in total_field_names if key in normalized]
        total_values = [normalized[key] for key in present_total_fields if normalized[key] is not None]
        if total_values and any(value != total_values[0] for value in total_values[1:]):
            raise ValueError("total_attack_count and compatibility total fields must match")
        if present_total_fields:
            normalized["total_attack_count"] = total_values[0] if total_values else None
            normalized.pop("estimated_attack_count", None)
            normalized.pop("total", None)
        if "status" not in normalized:
            normalized["status"] = (
                ScenarioRunSizeEstimateStatus.Exact if total_values else ScenarioRunSizeEstimateStatus.Conditional
            )
        status = normalized["status"]
        if total_values and (
            status == ScenarioRunSizeEstimateStatus.Exact or status == ScenarioRunSizeEstimateStatus.Exact.value
        ):
            total = total_values[0]
            if normalized.get("minimum_attack_count") is None:
                normalized["minimum_attack_count"] = total
            if normalized.get("maximum_attack_count") is None:
                normalized["maximum_attack_count"] = total
        return normalized

    @model_validator(mode="after")
    def validate_estimate(self) -> Self:
        """
        Ensure status, bounds, and additive components describe one estimate.

        Returns:
            ScenarioRunSizeEstimate: The validated estimate.

        Raises:
            ValueError: If the estimate contains contradictory values.
        """
        component_total = sum(component.count for component in self.components)
        if self.status is not ScenarioRunSizeEstimateStatus.Conditional and self.condition is not None:
            raise ValueError(f"{self.status.value.capitalize()} run-size estimates cannot include condition")

        if self.status in (ScenarioRunSizeEstimateStatus.Exact, ScenarioRunSizeEstimateStatus.Approximate):
            if self.total_attack_count is None:
                raise ValueError(f"{self.status.value.capitalize()} run-size estimates require total_attack_count")
            for field_name, bound in (
                ("minimum_attack_count", self.minimum_attack_count),
                ("maximum_attack_count", self.maximum_attack_count),
            ):
                if bound is not None and bound != self.total_attack_count:
                    raise ValueError(
                        f"{self.status.value.capitalize()} run-size estimates require {field_name} "
                        "to equal total_attack_count"
                    )
            if component_total != self.total_attack_count:
                raise ValueError(f"Run-size estimate components total {component_total}, not {self.total_attack_count}")
            return self

        if (
            self.minimum_attack_count is not None
            and self.maximum_attack_count is not None
            and self.minimum_attack_count > self.maximum_attack_count
        ):
            raise ValueError("minimum_attack_count must be less than or equal to maximum_attack_count")

        if self.total_attack_count is not None:
            raise ValueError(f"{self.status.value.capitalize()} run-size estimates cannot include total_attack_count")

        if self.status is ScenarioRunSizeEstimateStatus.Unavailable:
            if self.minimum_attack_count is not None or self.maximum_attack_count is not None:
                raise ValueError("Unavailable run-size estimates cannot include numeric bounds")
            if self.components:
                raise ValueError("Unavailable run-size estimates cannot include numeric components")
            return self

        if self.components:
            if self.minimum_attack_count is not None and component_total < self.minimum_attack_count:
                raise ValueError(
                    f"Run-size estimate components total {component_total}, below minimum_attack_count "
                    f"{self.minimum_attack_count}"
                )
            if self.maximum_attack_count is not None and component_total > self.maximum_attack_count:
                raise ValueError(
                    f"Run-size estimate components total {component_total}, above maximum_attack_count "
                    f"{self.maximum_attack_count}"
                )
        return self

    @classmethod
    def unavailable(
        cls,
        *,
        note: str = "Default-run size estimate is unavailable.",
        dataset_size: ScenarioDatasetSizeEstimate | None = None,
        dataset_limit: DatasetLimitInput | None = None,
    ) -> Self:
        """
        Build an unavailable estimate without presenting a guessed total.

        Returns:
            ScenarioRunSizeEstimate: An unavailable estimate.
        """
        return cls(
            status=ScenarioRunSizeEstimateStatus.Unavailable,
            note=note,
            dataset_size=dataset_size or IndeterminateDatasetSize(),
            dataset_limit=dataset_limit or DatasetLimitInput(),
        )


ScenarioDefaultRunSizeEstimate = ScenarioRunSizeEstimate


class ScenarioModuleSummary(BaseModel):
    """A built-in scenario package, such as ``garak``, that groups related scenarios."""

    name: str = Field(..., description="Package name, which prefixes its scenario names (e.g., 'garak')")
    display_name: str = Field(..., description="Human-readable package name (e.g., 'AI Red Team')")
    description: str = Field("", description="One-line summary of the package's scenarios")


class ScenarioExactSelection(BaseModel):
    """Whether a scenario can run an exact list of seed groups in place of its datasets."""

    unsupported_reason: str | None = Field(None, description="Why the scenario can't run an exact list; None if it can")
    max_seed_groups: int = Field(MAX_ITEMS, ge=1, description="Most seed groups one exact list can hold")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def supported(self) -> bool:
        """Whether the scenario can run an exact list."""
        return self.unsupported_reason is None


class RegisteredScenario(BaseModel):
    """Summary of a registered scenario."""

    scenario_name: str = Field(..., description="Scenario name  (e.g., 'foundry.red_team_agent')")
    module: str | None = Field(
        None,
        description="Built-in scenario package (e.g., 'foundry'); None for scenarios registered outside PyRIT",
    )
    scenario_type: str = Field(..., description="Scenario type identifier (e.g., 'RedTeamAgentScenario')")
    scenario_version: int = Field(1, ge=1, description="Scenario definition version used for default metadata")
    supports_objective_scorer: bool = False
    description: str = Field(..., description="Human-readable description of the scenario")
    description_markdown: str = Field(
        "",
        description=(
            "Dedented Markdown source preserving the scenario docstring structure. "
            "Clients must treat embedded HTML as untrusted text."
        ),
    )
    default_technique: str = Field(..., description="Default technique name used when none specified")
    default_techniques: list[str] = Field(
        default_factory=list,
        description="Ordered concrete techniques selected by the scenario's default technique policy",
    )
    aggregate_techniques: list[str] = Field(
        ..., description="Aggregate techniques that combine multiple attack approaches"
    )
    aggregate_technique_expansions: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Concrete ordered technique expansion for every aggregate selector",
    )
    all_techniques: list[str] = Field(..., description="All available concrete technique names")
    max_concrete_techniques: int | None = Field(
        None,
        ge=1,
        description="Maximum resolved concrete techniques per run; None means unrestricted. Excludes baseline.",
    )
    technique_summaries: list[ScenarioTechniqueSummary] = Field(
        default_factory=list,
        description="Descriptions and tags for the available concrete techniques",
    )
    default_datasets: list[str] = Field(..., description="Default dataset names used by the scenario")
    dataset_options: ScenarioDatasetOptions = Field(default_factory=ScenarioDatasetOptions)
    dataset_defaults: ScenarioDatasetSettings = Field(default_factory=ScenarioDatasetSettings)
    exact_selection: ScenarioExactSelection = Field(
        default_factory=ScenarioExactSelection,
        description="Whether the scenario runs an exact list of seed groups (example_selection), and why not",
    )
    baseline_policy: Literal["enabled", "disabled", "forbidden"] = Field(
        "enabled", description="Whether baseline execution is enabled, disabled, or forbidden"
    )
    include_baseline_by_default: bool = Field(True, description="Whether an omitted baseline flag includes it")
    uses_default_adversarial_target: bool = Field(
        False, description="Whether any available technique uses the shared adversarial target"
    )
    supported_parameters: list[Parameter] = Field(
        default_factory=list, description="Scenario-declared external input descriptors"
    )
    supported_parameter_names: list[str] = Field(
        ...,
        description="All scenario-declared input names, including opaque inputs handled by dedicated API fields. "
        "Clients use these names for input support, not defaults or run-size estimates.",
    )
    default_run_size: ScenarioRunSizeEstimate = Field(
        default_factory=ScenarioRunSizeEstimate.unavailable,
        description="Scenario-owned structured estimate of the default planned execution units",
    )


class _ScenarioScanRequest(BaseModel):
    """Scan settings an estimate and a seed-group search resolve: techniques, targets, baseline, and parameters."""

    technique_override: TechniqueOverride | None = None
    objective_scorer: RegisteredComponentReference | None = None
    scoring_target_name: _RequestName | None = Field(None, min_length=1)

    adversarial_target_name: _RequestName | None = Field(
        None,
        min_length=1,
        description="Registered multi-turn target overriding only the adversarial fallback for this request",
    )
    target_name: _RequestName | None = Field(
        None,
        description="Optional registered objective target used to resolve target-capability-dependent estimates",
    )
    techniques: _RequestTechniques | None = Field(
        None, description="Technique names to estimate (uses scenario default if omitted)"
    )
    include_baseline: bool | None = Field(
        None,
        description="Override the scenario baseline default; forbidden scenarios reject true",
    )
    scenario_params: _RequestParams | None = Field(
        None,
        description="Scenario-declared parameters such as Jailbreak template and attempt counts",
    )


class ScenarioRunSizeEstimateRequest(_ScenarioScanRequest, _DatasetRequestModel):
    """Request-specific scenario run-size configuration."""


class ScenarioSeedGroupSearchRequest(_ScenarioScanRequest):
    """
    Find stored seed groups for an exact list for a scenario, across several datasets.

    The scan settings are the estimate's, so each found row is marked with the issues an exact
    list of the page's rows would report.
    """

    dataset_names: _RequestNames | None = Field(
        None,
        description=(
            "Loaded datasets to search; omit to search every loaded dataset the scenario draws from "
            "under these scan settings"
        ),
    )
    search: str | None = Field(
        None,
        max_length=1_000,
        description="Case-insensitive literal text to find in text prompt and objective values",
    )
    seed_types: list[SeedType] | None = Field(None, max_length=MAX_ITEMS, description="Seed types, OR-matched")
    harm_categories: list[Annotated[str, Field(max_length=MAX_LABEL_VALUE_LENGTH)]] | None = Field(
        None, max_length=MAX_ITEMS, description="Whole harm categories, case-insensitive, OR-matched"
    )
    data_types: list[PromptDataType] | None = Field(None, max_length=MAX_ITEMS, description="Data types, OR-matched")
    limit: int = Field(20, ge=1, le=MAX_ITEMS, description="Maximum seed groups per page")
    cursor: str | None = Field(
        None,
        max_length=_SEARCH_CURSOR_LENGTH,
        description="The next_cursor of the previous page, valid only with the same datasets and filters",
    )

    def to_estimate_request(self) -> ScenarioRunSizeEstimateRequest:
        """
        Build the estimate request with these scan settings, for the found rows' seed groups.

        Returns:
            ScenarioRunSizeEstimateRequest: The scan settings, without a population.
        """
        scan = self.model_dump(include=set(_ScenarioScanRequest.model_fields), exclude_unset=True)
        return ScenarioRunSizeEstimateRequest.model_validate(scan)


class RunScenarioRequest(_DatasetRequestModel, _ScenarioLaunchOptions):
    """Request body for starting a scenario run."""

    technique_override: TechniqueOverride | None = None
    objective_scorer: RegisteredComponentReference | None = None
    prepare_in_background: bool = Field(
        False, description="For a fresh run, save a preparing run first and load its datasets while it starts."
    )

    scenario_name: _RequestName = Field(..., description="Scenario name (e.g., 'foundry.red_team_agent')")
    target_name: _RequestName | None = Field(
        None, description="Registered objective target name; required when the scenario declares objective_target"
    )
    techniques: _RequestTechniques | None = Field(
        None, description="Technique names to use (uses scenario default if omitted)"
    )
    max_concurrency: _RequestMaxConcurrency | None = Field(10, description="Maximum concurrent operations")
    max_retries: _RequestMaxRetries | None = Field(
        0,
        description=(
            "Budget of unplanned failures: objectives that may end incomplete (each trial counts "
            "separately) before the run fails"
        ),
    )
    include_baseline: bool | None = Field(
        None, description="Override the scenario baseline default; forbidden scenarios reject true"
    )
    scenario_params: _RequestParams | None = Field(
        None,
        description="Custom parameters for the scenario (passed to scenario.set_params_from_args). "
        "Keys are parameter names declared by the scenario's supported_parameters().",
    )
    scenario_result_id: _RequestName | None = Field(
        None,
        description="Optional ID of an existing ScenarioResult to resume. "
        "If provided, the scenario will resume from prior progress instead of starting fresh.",
    )


class AttackErrorSummary(BaseModel):
    """A single errored attack result surfaced in a run summary."""

    atomic_attack_name: str = Field(..., description="Atomic-attack cell that errored")
    objective: str = Field("", description="Objective that was being attempted")
    error_type: str | None = Field(None, description="Exception class name")
    error_message: str | None = Field(None, description="Exception message")
    total_retries: int = Field(0, ge=0, description="Retry attempts recorded for this attack")


class AttackRetrySummary(BaseModel):
    """Retry events recorded for one attack result, for near-real-time CLI display."""

    attack_result_id: str = Field(..., description="Stable ID of the attack result (used to de-duplicate)")
    atomic_attack_name: str = Field(..., description="Atomic-attack cell that retried")
    total_retries: int = Field(0, ge=0, description="Total retry attempts recorded for this attack")
    retries: list[RetryEvent] = Field(
        default_factory=list, description="Retry attempts, each with component role/name, endpoint, and exception"
    )
    retries_truncated: bool = Field(False, description="Whether the retries list was truncated to a maximum budget")


class ScenarioOverloadSummary(BaseModel):
    """Recent structured overload signals grouped by component role."""

    component_role: str = Field(..., description="Role of the component that observed overload")
    count: int = Field(..., ge=1, description="Recent HTTP 429 and 5xx retry signals")
    rate_limit_count: int = Field(0, ge=0, description="Recent HTTP 429 retry signals")
    server_error_count: int = Field(0, ge=0, description="Recent HTTP 5xx retry signals")
    status_codes: list[int] = Field(default_factory=list, description="Observed overload status codes")
    latest_timestamp: datetime = Field(..., description="Latest overload signal timestamp")


class ScenarioRunSummary(BaseModel):
    """Response for a scenario run (status + result details)."""

    scenario_result_id: str = Field(..., description="UUID of the ScenarioResult in memory")
    scenario_name: str = Field(..., description="Registry key of the scenario being run")
    scenario_registry_name: str | None = Field(None, description="Requested scenario registry key when available")
    scenario_version: int = Field(0, ge=0, description="Version of the scenario")
    status: ScenarioRunState = Field(..., description="Current run status")
    dataset_preparation_pending: bool = Field(False, description="The run has not yet finished preparing its datasets")
    created_at: datetime = Field(..., description="When the run was created")
    started_at: datetime | None = Field(None, description="When active scenario execution started")
    updated_at: datetime = Field(..., description="When the run status last changed")
    error: str | None = Field(None, description="Error message if status is FAILED")
    error_type: str | None = Field(None, description="Exception class name if status is FAILED")
    techniques_used: list[str] = Field(default_factory=list, description="Technique names that were executed")
    total_attacks: int = Field(
        0, ge=0, description="Planned execution units, or the observed units when no plan is persisted"
    )
    completed_attacks: int = Field(0, ge=0, description="Planned execution units that reached a terminal outcome")
    objective_achieved_rate: int = Field(0, ge=0, le=100, description="Success rate as percentage (0-100)")
    failed_attacks: list[AttackErrorSummary] = Field(
        default_factory=list,
        description="Individual attack results that errored, surfaced regardless of overall run status",
    )
    attack_retries: list[AttackRetrySummary] = Field(
        default_factory=list,
        description="Per-attack retry events, surfaced as each attack result lands so the CLI can stream warnings",
    )
    total_retries: int = Field(
        0,
        ge=0,
        description="Total retry work beyond each logical unit's initial attempt, including inner retries "
        "and additional scenario attempts",
    )
    labels: dict[str, str] = Field(default_factory=dict, description="Labels attached to this run")
    completed_at: datetime | None = Field(None, description="When the scenario finished")
    pyrit_version: str | None = Field(None, description="PyRIT version that created the run")
    target: "ScenarioTargetSummary | None" = Field(None, description="Safe objective-target identity")
    datasets_used: list[str] = Field(default_factory=list, description="Resolved datasets selected for the run")
    scenario_parameters: dict[str, Any] = Field(
        default_factory=dict,
        description="Safe resolved scenario parameters; sensitive fields are removed",
    )
    planned_total_available: bool = Field(
        True,
        description="Whether total_attacks comes from a complete persisted run plan",
    )
    successful_attacks: int = Field(0, ge=0, description="Latest successful planned units")
    error_attacks: int = Field(0, ge=0, description="Persisted error attempts")
    attack_details_available: bool = Field(
        True,
        description="Whether failed_attacks and attack_retries contain per-attempt details",
    )
    queue_position: int | None = Field(None, ge=1, description="Current 1-based waiting position")
    active_scenario_result_id: str | None = Field(None, description="Currently executing scenario result ID")
    overload_summaries: list[ScenarioOverloadSummary] = Field(
        default_factory=list,
        description="Bounded recent HTTP 429 and 5xx retry evidence grouped by component role",
    )
    producer_counts: ScenarioProducerCounts | None = Field(None, description="Raw producer attempts")


class ScenarioRunListItem(BaseModel):
    """Lightweight scenario run metadata returned by the history endpoint."""

    scenario_result_id: str = Field(..., description="UUID of the ScenarioResult in memory")
    scenario_name: str = Field(..., description="Registry key of the scenario being run")
    scenario_registry_name: str | None = Field(None, description="Requested scenario registry key when available")
    scenario_version: int = Field(0, ge=0, description="Version of the scenario")
    status: ScenarioRunState = Field(..., description="Current run status")
    dataset_preparation_pending: bool = Field(False, description="The run has not yet finished preparing its datasets")
    created_at: datetime = Field(..., description="When the run was created")
    started_at: datetime | None = Field(None, description="When active scenario execution started")
    updated_at: datetime = Field(..., description="When the run status last changed")
    error: str | None = Field(None, description="Persisted run-level error message")
    error_type: str | None = Field(None, description="Persisted run-level exception class")
    techniques_used: list[str] = Field(
        default_factory=list,
        description="Canonical technique names, with display-group or attack-name fallbacks for legacy runs",
    )
    total_attacks: int | None = Field(None, ge=0, description="Number of planned execution units when known")
    completed_attacks: int = Field(0, ge=0, description="Latest completed planned units")
    objective_achieved_rate: int = Field(0, ge=0, le=100, description="Success rate as percentage (0-100)")
    total_retries: int = Field(0, ge=0, description="Retry attempts recorded across projected work units")
    labels: dict[str, str] = Field(default_factory=dict, description="Labels attached to this run")
    operation_id: UUID | None = Field(None, description="Saved Operation reference, or unassigned")
    operation_name: str | None = Field(
        None, description="Current saved Operation name, or the historical name for legacy runs"
    )
    completed_at: datetime | None = Field(None, description="When the scenario finished")
    pyrit_version: str | None = Field(None, description="PyRIT version that created the run")
    target: "ScenarioTargetSummary | None" = Field(None, description="Safe objective-target identity")
    scorer: "ScenarioScorerSummary | None" = Field(
        None, description="Objective scorer the run recorded, or None for runs that recorded none"
    )
    scorer_error: str | None = Field(
        None,
        description="Why the recorded objective scorer could not be read, or None when it was read or never recorded",
    )
    datasets_used: list[str] = Field(default_factory=list, description="Resolved datasets selected for the run")
    scenario_parameters: dict[str, Any] = Field(
        default_factory=dict,
        description="Safe resolved scenario parameters; sensitive fields are removed",
    )
    planned_total_available: bool = Field(
        True,
        description="Whether total_attacks comes from a complete persisted run plan",
    )
    successful_attacks: int = Field(0, ge=0, description="Latest successful planned units")
    error_attacks: int = Field(0, ge=0, description="Persisted error attempts")
    attack_details_available: bool = Field(
        True,
        description="Whether failed_attacks and attack_retries contain per-attempt details",
    )
    producer_counts: ScenarioProducerCounts | None = Field(None, description="Raw producer attempts")


class ScenarioTargetSummary(BaseModel):
    """Safe target identity suitable for scenario history and run headers."""

    target_type: str = Field(..., description="Target implementation type")
    endpoint: str | None = Field(None, description="Configured endpoint, when present")
    model_name: str | None = Field(None, description="Configured model or deployment name")
    identifier_hash: str | None = Field(None, description="Canonical target identifier hash")


class ScenarioScorerSummary(BaseModel):
    """Secret-free objective-scorer identity suitable for scenario history."""

    scorer_type: str = Field(..., description="Scorer implementation type")
    display_type: str = Field(..., description="Scorer type including any wrapped sub-scorer types")
    identifier_hash: str = Field(..., description="Canonical scorer identifier hash, matching registered scorers")


ScenarioRunSummary.model_rebuild()
ScenarioRunListItem.model_rebuild()
