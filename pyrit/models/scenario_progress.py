# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Canonical models for durable scenario run plans and incremental progress."""

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal, Self
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from pyrit.models.analytics import OutcomeStatistics
from pyrit.models.catalog.scenario import (
    ScenarioOverloadSummary,
    ScenarioProducerCounts,
    ScenarioTargetSummary,
)
from pyrit.models.identifiers.atomic_attack_identifier import AtomicAttackIdentifier
from pyrit.models.identifiers.component_identifier import ComponentIdentifier
from pyrit.models.results.attack_result import AttackOutcome, AttackResultRole
from pyrit.models.results.scenario_result import ScenarioRunState
from pyrit.models.retry_event import RetryEvent
from pyrit.models.scenario_dataset import SeedGroupDrawReport
from pyrit.models.score.score import ScoreStatus

SCENARIO_RUN_PLAN_METADATA_KEY = "run_plan"
SCENARIO_CONVERSATIONS_METADATA_KEY = "scenario_conversations_v1"
SCENARIO_RUN_STARTED_AT_METADATA_KEY = "started_at"
SCENARIO_RUN_PLAN_VERSION = 1


class ScenarioRunPlanGroupKind(StrEnum):
    """What a planned atomic group runs, recorded by the code that builds the group."""

    #: An ordinary technique attack.
    ATTACK = "attack"

    #: The unmodified comparison built by ``build_baseline_atomic_attack``.
    BASELINE = "baseline"

    #: A negative control: cases where a success can't be the failure the scenario tests for, so it
    #: shows that the target or the scorer reacts to something else.
    CONTROL = "control"

    #: One Adaptive objective, run as an orchestration parent and its attempts.
    ADAPTIVE = "adaptive"

    #: Read-side value for groups whose plan does not record a kind, such as plans persisted
    #: before kinds were recorded. Plans never store it.
    UNKNOWN = "unknown"


class ScenarioRunPlanSeedGroup(BaseModel):
    """A de-duplicated logical seed group in a scenario run plan."""

    id: str
    objective_sha256: str
    objective: str
    prompts: list["ScenarioRunPlanSeedPrompt"] = Field(default_factory=list)
    seed_metadata: list[dict[str, Any]] | None = None


class ScenarioRunPlanSeedPrompt(BaseModel):
    """One non-objective prompt persisted with a logical seed group."""

    value: str
    data_type: str | None = None
    role: str | None = None
    sequence: int
    parameters: list[str] = Field(default_factory=list)


class ScenarioRunPlanScorerBinding(BaseModel):
    """
    The objective scorer a pool selected for one atomic group.

    Recorded only for runs that use a scorer pool. It is part of the group's id, so a
    resumed run that would select a different scorer cannot match its saved groups.
    """

    model_config = ConfigDict(extra="forbid")

    #: Position of the selected candidate in the pool.
    candidate_index: int = Field(ge=0)
    #: The selected candidate's evaluation key, if it has one.
    evaluation: str | None = None
    #: Content hash of the selected scorer's identifier.
    scorer_hash: str


class ScenarioRunPlanAtomicGroup(BaseModel):
    """A planned atomic-attack group and its ordered units of work."""

    id: str
    atomic_attack_name: str
    display_group: str
    technique_name: str | None = None
    technique_eval_hash: str
    seed_group_ids: list[str]
    description: str | None = None
    tags: list[str] = Field(default_factory=list)
    #: None for plans persisted before kinds were recorded, so those plans round-trip unchanged.
    kind: ScenarioRunPlanGroupKind | None = None
    selected_technique_eval_hashes: list[str] | None = Field(default=None, min_length=1)
    #: Unknown for legacy plans; saved attempts and result roles cannot establish topology.
    is_compound: bool | None = None
    #: The selected objective scorer for pool runs; absent for single-scorer runs.
    objective_scorer_binding: ScenarioRunPlanScorerBinding | None = None
    #: Which trial this group is, from 1, when the run sends each objective ``trials_per_objective`` times.
    #: Absent for single-trial runs. A group's trials share its display group, technique, and scorer binding.
    trial_index: int | None = Field(default=None, ge=1)

    @property
    def technique_label(self) -> str:
        """
        Name the technique this group's results count toward.

        A baseline counts as ``baseline`` whatever its display group. Groups saved without a
        technique name otherwise count under their display group.

        Returns:
            str: The technique label.
        """
        if self.kind == ScenarioRunPlanGroupKind.BASELINE:
            return ScenarioRunPlanGroupKind.BASELINE.value
        return self.technique_name or self.display_group

    @property
    def counts_as_attack(self) -> bool:
        """Whether this group's results belong in the attack statistics; those of baselines and controls don't."""
        return self.kind not in (ScenarioRunPlanGroupKind.BASELINE, ScenarioRunPlanGroupKind.CONTROL)


class ScenarioRunPlan(BaseModel):
    """Versioned normalized execution plan persisted in ScenarioResult metadata."""

    version: Literal[1] = 1
    scenario_registry_name: str | None = None
    atomic_groups: list[ScenarioRunPlanAtomicGroup]
    seed_groups: list[ScenarioRunPlanSeedGroup]
    #: Absent on plans created before run-owned seed snapshots.
    stores_seed_groups: Literal[True] | None = None

    @model_validator(mode="after")
    def _validate_normalized_plan(self) -> Self:
        """
        Reject ambiguous IDs and invalid normalized references.

        Returns:
            ScenarioRunPlan: The validated normalized plan.

        Raises:
            ValueError: If IDs are duplicated or a group references an unknown seed.
        """
        atomic_group_ids = [group.id for group in self.atomic_groups]
        if len(atomic_group_ids) != len(set(atomic_group_ids)):
            raise ValueError("Scenario run plan contains duplicate atomic group IDs.")

        seed_group_ids = [seed.id for seed in self.seed_groups]
        if len(seed_group_ids) != len(set(seed_group_ids)):
            raise ValueError("Scenario run plan contains duplicate seed group IDs.")

        known_seed_group_ids = set(seed_group_ids)
        for group in self.atomic_groups:
            if len(group.seed_group_ids) != len(set(group.seed_group_ids)):
                raise ValueError(f"Scenario run plan atomic group '{group.id}' contains duplicate seed group IDs.")
            missing_seed_group_ids = set(group.seed_group_ids) - known_seed_group_ids
            if missing_seed_group_ids:
                raise ValueError(
                    f"Scenario run plan atomic group '{group.id}' references unknown seed group IDs: "
                    f"{', '.join(sorted(missing_seed_group_ids))}."
                )
        return self


class ScenarioProgressHeader(BaseModel):
    """Compact persisted run header returned by the progress endpoint."""

    dataset_preparation_pending: bool = False
    scenario_result_id: str
    scenario_name: str
    scenario_registry_name: str | None = None
    scenario_version: int
    status: ScenarioRunState
    created_at: datetime
    started_at: AwareDatetime | None = None
    completed_at: datetime | None = None
    error: str | None = None
    error_type: str | None = None
    pyrit_version: str | None = None
    target: "ScenarioTargetSummary | None" = None
    techniques_used: list[str] = Field(default_factory=list)
    datasets_used: list[str] = Field(default_factory=list)
    scenario_parameters: dict[str, Any] = Field(default_factory=dict)
    labels: dict[str, str] = Field(default_factory=dict)
    operation_id: UUID | None = None
    operation_name: str | None = None
    description: str | None = None
    scenario_identity: "ScenarioComponentIdentity | None" = None
    queue_position: int | None = Field(None, ge=1)
    active_scenario_result_id: str | None = None
    overload_summaries: list["ScenarioOverloadSummary"] = Field(default_factory=list)
    seed_group_draw: SeedGroupDrawReport | None = None


class ScenarioProgressScore(BaseModel):
    """The objective score attached to one persisted scenario attack result."""

    scorer_name: str
    score_type: Literal["true_false", "float_scale", "unknown"]
    status: ScoreStatus
    score_value: str | None = None
    score_rationale: str | None = None
    score_category: list[str] = Field(default_factory=list)


class ScenarioComponentIdentity(BaseModel):
    """Display-safe projection of a component's behavioral identity."""

    component_name: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    children: dict[str, list["ScenarioComponentIdentity"]] = Field(default_factory=dict)


class ScenarioAttackTechniqueDetails(ScenarioComponentIdentity):
    """REST details for the technique used by one scenario attack attempt."""


class ScenarioProgressResult(BaseModel):
    """One persisted attack attempt in ascending progress order."""

    attack_result_id: str
    conversation_id: str
    atomic_group_id: str
    atomic_attack_name: str
    seed_group_id: str
    outcome: AttackOutcome
    execution_time_ms: int
    timestamp: AwareDatetime
    total_retries: int = 0
    retries: list[RetryEvent] = Field(default_factory=list)
    error_type: str | None = None
    error_message: str | None = None
    score: ScenarioProgressScore | None = None
    seed_identifiers: list[ScenarioComponentIdentity] = Field(default_factory=list)
    #: Recorded by the producing strategy. ``unknown`` when the row predates roles.
    result_role: AttackResultRole = AttackResultRole.UNKNOWN
    #: Ordered results this orchestration parent ran, as persisted by ``SequentialAttack``.
    child_attack_result_ids: list[str] = Field(default_factory=list)
    #: Step evidence is available on demand, not part of the scenario's trial population.
    has_decomposition: bool = False
    #: Related conversation IDs for this attack attempt (e.g. pruned, adversarial, preparation).
    related_conversation_ids: list[str] = Field(default_factory=list)
    #: 1-based position of this result among its orchestration parent's children.
    attempt_index: int | None = Field(default=None, ge=1)


class ScenarioProgressCounts(BaseModel):
    """
    Canonical progress counts for a set of scenario execution units.

    ``outcomes`` describes only the selected latest attempts and supplies both
    decided-only and all-outcome success rates. ``errors`` and ``retries`` retain
    their historical-attempt meaning and must not be used as outcome denominators.
    None preserves older count-only payloads whose outcome breakdown is unknown.
    Supplied totals must agree with the outcome breakdown; mutable values are
    revalidated when they are passed back into analytics. ``producer_counts``
    uses a separate historical population and never changes these logical totals.
    """

    model_config = ConfigDict(revalidate_instances="always")

    completed: int = Field(..., ge=0)
    planned: int | None = Field(default=None, ge=0)
    succeeded: int = Field(..., ge=0)
    success_percentage: int | None = Field(default=None, ge=0, le=100)
    errors: int = Field(..., ge=0)
    retries: int = Field(..., ge=0)
    producer_counts: ScenarioProducerCounts = Field(default_factory=ScenarioProducerCounts)
    outcomes: OutcomeStatistics | None = None

    @model_validator(mode="after")
    def _validate_statistics(self) -> Self:
        """
        Reject contradictory progress totals instead of presenting two success rates for different counts.

        Returns:
            Self: The unchanged consistent counts, including legacy count-only payloads.

        Raises:
            ValueError: If successes exceed completed units, a supplied percentage is inconsistent,
                or the nested latest-outcome counts disagree with progress totals.
        """
        if self.succeeded > self.completed:
            raise ValueError("succeeded must not exceed completed.")
        if self.success_percentage is not None:
            expected = self.succeeded * 100 // self.completed if self.completed else 0
            if self.success_percentage != expected:
                raise ValueError("success_percentage must agree with succeeded and completed.")
        if self.outcomes is not None:
            self.outcomes.validate_consistency()
            if self.completed != self.outcomes.total_results:
                raise ValueError("completed must equal outcomes.total_results.")
            if self.succeeded != self.outcomes.successes:
                raise ValueError("succeeded must equal outcomes.successes.")
        return self


class ScenarioExecutionUnit(BaseModel):
    """
    Identity of one scenario execution unit.

    ``atomic_group_id`` identifies the atomic attack together with its technique configuration, so
    two configurations that share an atomic attack name are separate units. ``seed_group_id``
    identifies the logical seed group within it.
    """

    model_config = ConfigDict(frozen=True)

    atomic_group_id: str
    seed_group_id: str


class ScenarioObjectiveScorerAttribution(StrEnum):
    """How a report knows which objective scorer judged a set of execution units."""

    #: The unit's effective result recorded the objective scorer it ran with.
    RECORDED = "recorded"
    #: Only the run plan's scorer-pool binding names the scorer.
    PLANNED = "planned"
    #: Only the identifier of a single-scorer run names the scorer.
    RUN = "run"
    #: The recorded scorer disagrees with the planned binding.
    CONFLICT = "conflict"
    #: Saved evidence cannot identify one scorer, including mixed or incomplete child scorer evidence.
    UNKNOWN = "unknown"


class ScenarioObjectiveScorerScope(StrEnum):
    """Whether a scenario's completed results come from one identified objective scorer."""

    #: One identified scorer judged every completed unit.
    SINGLE_SCORER = "single_scorer"
    #: Completed units were judged by more than one scorer, or by an identified and an unidentified one.
    MIXED_SCORERS = "mixed_scorers"
    #: Completed units exist, but the scorer that judged them is unknown or conflicting.
    UNKNOWN_SCORER = "unknown_scorer"
    #: No unit has completed.
    NO_RESULTS = "no_results"


class ScenarioObjectiveScorerStatistics(BaseModel):
    """
    Effective execution-unit statistics for the units one objective scorer judged.

    Success rates are only comparable within one objective scorer: different scorers apply different rubrics.
    ``attribution`` is the weakest evidence used for any attempted unit in the set.
    """

    attribution: ScenarioObjectiveScorerAttribution
    #: Content hash of the scorer's identifier; None for unknown or conflicting attribution.
    scorer_hash: str | None = None
    #: The scorer's identifier when a result or the run records it.
    scorer_identifier: ComponentIdentifier | None = None
    #: Position of the scorer in the run's scorer pool, for pool runs.
    candidate_index: int | None = None
    #: The pool candidate's evaluation key, if it has one.
    evaluation: str | None = None
    #: Counts across the units this scorer judged.
    overall: ScenarioProgressCounts
    #: Counts keyed by atomic attack name.
    atomic_attacks: dict[str, ScenarioProgressCounts] = Field(default_factory=dict)


class ScenarioObjectiveTrial(BaseModel):
    """One planned trial of an objective, counted the way ``count_execution_units`` counts its unit."""

    atomic_group_id: str
    #: The trial's latest top-level result; None while the trial is pending.
    latest_result_id: str | None = None
    #: Historical retry pressure, including new executions of the trial.
    retries: int = Field(default=0, ge=0)
    #: Historical errored executions.
    errors: int = Field(default=0, ge=0)
    #: The most recent errored execution's error message, or its error type.
    latest_error_message: str | None = None


class ScenarioObjectiveSummary(BaseModel):
    """Read-time verdict and latest trial counts for one seed and technique configuration."""

    seed_group_id: str
    technique_name: str
    technique_eval_hash: str
    #: Planned trials in trial order.
    trials: list[ScenarioObjectiveTrial]
    #: The display group of every trial; None when the trials span display groups.
    display_group: str | None = None
    outcome: AttackOutcome | None = None
    planned: int = Field(ge=1)
    pending: int = Field(ge=0)
    outcomes: OutcomeStatistics
    #: The trials' retries combined.
    retries: int = Field(default=0, ge=0)
    #: The trials' errors combined.
    errors: int = Field(default=0, ge=0)


class ScenarioObjectiveCounts(BaseModel):
    """Verdicts for a set of objectives, separate from their trial outcomes."""

    #: Objectives, each counted once per technique configuration.
    planned: int = Field(ge=1)
    #: Objectives with a verdict.
    completed: int = Field(ge=0)
    outcomes: OutcomeStatistics


class ScenarioExecutionStatistics(BaseModel):
    """
    Effective execution-unit statistics for one scenario run, calculated by ``pyrit.analytics``.

    Each execution unit counts once, by its latest attempt, so recovered errors do not lower the success
    percentage. ``attempts`` and the ``errors`` and ``retries`` of each count keep the historical attempt
    history separately from the effective-unit statistics.
    """

    #: Counts across every counted execution unit.
    overall: ScenarioProgressCounts
    #: Counts keyed by atomic attack name (all technique configurations that share the name).
    atomic_attacks: dict[str, ScenarioProgressCounts] = Field(default_factory=dict)
    #: Counts keyed by display group label.
    display_groups: dict[str, ScenarioProgressCounts] = Field(default_factory=dict)
    #: Actual execution attempts, including superseded ones but not duplicate orchestration envelopes.
    attempts: int = Field(default=0, ge=0)
    #: Actual attempts per recorded atomic attack name, without duplicate orchestration envelopes.
    atomic_attack_attempts: dict[str, int] = Field(default_factory=dict)
    #: Attempts excluded from logical-unit counts, but retained in producer counts.
    unattributed_attempts: int = Field(default=0, ge=0)
    #: Counts per objective scorer, in plan (or first-attempt) order.
    objective_scorers: list[ScenarioObjectiveScorerStatistics] = Field(default_factory=list)
    #: Whether one identified scorer judged every completed unit.
    objective_scorer_scope: ScenarioObjectiveScorerScope = ScenarioObjectiveScorerScope.NO_RESULTS
    objective_summaries: list[ScenarioObjectiveSummary] = Field(default_factory=list)
    #: Objective verdicts keyed by display group label, from a complete saved plan.
    display_group_objectives: dict[str, ScenarioObjectiveCounts] = Field(default_factory=dict)
    #: Attack-only counts when explicit baseline or control groups exist; otherwise use ``overall``.
    attack_counts: ScenarioProgressCounts | None = None
    #: Explicit baseline counts, or None when the plan has no baseline groups.
    baseline_counts: ScenarioProgressCounts | None = None
    #: Explicit control counts keyed by display group label. Controls are never added together, because a
    #: clean control would hide one that reacts.
    control_counts: dict[str, ScenarioProgressCounts] = Field(default_factory=dict)
    #: Attack-side attempts, retaining unattributed attempts and excluding duplicate envelopes.
    attack_attempts: int = Field(default=0, ge=0)
    #: Attack-side scorer statistics, attributed against the complete original plan.
    attack_objective_scorers: list[ScenarioObjectiveScorerStatistics] = Field(default_factory=list)
    attack_technique_count: int = Field(default=0, ge=0)
    attack_objective_count: int = Field(default=0, ge=0)
    #: Attack-side objective verdicts when the plan repeats trials; None for single-trial and legacy runs.
    attack_objective_verdicts: ScenarioObjectiveCounts | None = None


class ScenarioTechniqueProgress(ScenarioProgressCounts):
    """Progress for one scenario technique."""

    id: str
    display_group: str
    atomic_attack_names: list[str]
    #: Member atomic group IDs, so clients can attribute attempts without matching display text.
    atomic_group_ids: list[str] = Field(default_factory=list)
    description: str | None = None
    tags: list[str] = Field(default_factory=list)


class ScenarioDisplayGroupProgress(ScenarioProgressCounts):
    """Progress for one scenario-defined display group."""

    id: str
    display_group: str
    atomic_attack_names: list[str]
    #: Member atomic group IDs, so clients can attribute attempts without matching display text.
    atomic_group_ids: list[str] = Field(default_factory=list)
    #: Objective verdicts from the complete saved plan.
    objectives: ScenarioObjectiveCounts | None = None


class ScenarioSeedGroupProgress(ScenarioProgressCounts):
    """Progress for one logical seed group across atomic attacks."""

    id: str
    objective: str | None = None
    objective_summaries: list[ScenarioObjectiveSummary] = Field(default_factory=list)


class ScenarioAtomicGroupProgress(ScenarioProgressCounts):
    """Progress for one planned atomic-attack group."""

    id: str
    atomic_attack_name: str
    display_group: str
    status: Literal["RUNNING", "PENDING", "INCOMPLETE", "COMPLETED"]
    technique_details: ScenarioAttackTechniqueDetails | None = None
    kind: ScenarioRunPlanGroupKind = ScenarioRunPlanGroupKind.UNKNOWN


class ScenarioObjectiveScorerMetrics(BaseModel):
    """Official evaluation metrics for an objective scorer configuration."""

    accuracy: float = Field(..., ge=0, le=1)
    accuracy_standard_error: float | None = Field(default=None, ge=0)
    f1_score: float | None = Field(default=None, ge=0, le=1)
    precision: float | None = Field(default=None, ge=0, le=1)
    recall: float | None = Field(default=None, ge=0, le=1)
    average_score_time_seconds: float | None = Field(default=None, ge=0)
    num_responses: int | None = Field(default=None, ge=0)
    num_input_responses: int | None = Field(default=None, ge=0)


class ScenarioScorerIdentity(ScenarioComponentIdentity):
    """Display identity for a scorer and its nested sub-scorers."""


class ScenarioObjectiveScorer(ScenarioScorerIdentity):
    """Objective scorer identity and official evaluation metrics."""

    metrics: ScenarioObjectiveScorerMetrics | None = None


class ScenarioProgressSummary(BaseModel):
    """Backend-owned progress rollups for a scenario run."""

    overall: ScenarioProgressCounts
    objective_scorer: ScenarioObjectiveScorer | None = None
    display_groups: list[ScenarioDisplayGroupProgress] = Field(default_factory=list)
    techniques: list[ScenarioTechniqueProgress] = Field(default_factory=list)
    seed_groups: list[ScenarioSeedGroupProgress] = Field(default_factory=list)
    atomic_groups: list[ScenarioAtomicGroupProgress] = Field(default_factory=list)
    #: Persisted attempts excluded from logical-unit rollups. Overall producer counts
    #: still include them; planned-group producer counts require unambiguous group attribution.
    unattributed_attempts: int = Field(default=0, ge=0)


class ScenarioActiveConversation(BaseModel):
    """A saved objective conversation and the scan execution that produced it."""

    attack_result_id: str
    #: The conversation the attack is working on, or the recorded objective conversation.
    conversation_id: str
    #: Every objective conversation the attack has started so far, in first-use order.
    conversation_ids: list[str] = Field(default_factory=list)
    atomic_attack_name: str
    seed_group_id: str | None = None
    objective: str
    started_at: AwareDatetime
    technique_details: ScenarioAttackTechniqueDetails | None = None
    seed_identifiers: list[ScenarioComponentIdentity] = Field(default_factory=list)


class ScenarioRunProgress(BaseModel):
    """Canonical rollups and an incremental page of scenario progress results."""

    run: ScenarioProgressHeader
    plan: ScenarioRunPlan | None = None
    results: list[ScenarioProgressResult] = Field(default_factory=list)
    summary: ScenarioProgressSummary
    next_cursor: str | None = None
    has_more: bool = False
    plan_complete: bool
    active_conversations: list[ScenarioActiveConversation] = Field(default_factory=list)
    recorded_conversations: list[ScenarioActiveConversation] = Field(default_factory=list)


class ScenarioQueueEntry(BaseModel):
    """One active or queued scenario run in scheduler order."""

    scenario_result_id: str
    scenario_name: str
    scenario_registry_name: str
    created_at: AwareDatetime
    enqueued_at: AwareDatetime
    started_at: AwareDatetime | None = None
    state: ScenarioRunState
    position: int | None = Field(None, ge=1)


class ScenarioQueueSnapshot(BaseModel):
    """Point-in-time FIFO scheduler state."""

    revision: int = Field(ge=0)
    snapshot_at: AwareDatetime
    active: ScenarioQueueEntry | None = None
    queued: list[ScenarioQueueEntry] = Field(default_factory=list)


class ScenarioAttackResultDelta(BaseModel):
    """Lightweight memory projection used to map one scenario progress delta."""

    attack_result_id: str
    conversation_id: str
    objective: str
    objective_sha256: str | None = None
    atomic_attack_identifier: AtomicAttackIdentifier | None = None
    outcome: AttackOutcome
    execution_time_ms: int
    timestamp: AwareDatetime
    retry_events: list[RetryEvent] = Field(default_factory=list)
    total_retries: int = 0
    error_type: str | None = None
    error_message: str | None = None
    executed_turns: int | None = None
    outcome_reason: str | None = None
    attribution_data: dict[str, Any] = Field(default_factory=dict)
    attack_metadata: dict[str, Any] = Field(default_factory=dict)
    related_conversation_ids: list[str] = Field(default_factory=list)
    score: ScenarioProgressScore | None = None


ScenarioProgressHeader.model_rebuild()
