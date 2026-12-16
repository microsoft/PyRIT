# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import Literal, NotRequired, TypedDict

from pyrit.models.literals import ChatMessageRole, PromptDataType, PromptResponseError
from pyrit.models.score.score import ScoreType


class ScorerNode(TypedDict):
    """Recursive behavioral identity; empty params and children are omitted."""

    class_name: str
    params: NotRequired[dict[str, object]]
    children: NotRequired[dict[str, "ScorerNode | list[ScorerNode]"]]


class ScorerInfo(ScorerNode):
    """Top-level scorer report; metrics is always present, including when unavailable."""

    metrics: dict[str, object] | None


class ScoreInfo(TypedDict):
    """Curated score fields; nullable values remain present rather than omitted."""

    scorer: str | None
    score_type: ScoreType
    score_value: str | None
    score_category: list[str] | None
    score_rationale: str | None
    objective: str | None


class ReasoningPieceInfo(TypedDict):
    """Reasoning-only piece; an unavailable summary is an explicit null."""

    data_type: Literal["reasoning"]
    reasoning_summary: str | None


class RegularPieceInfo(TypedDict):
    """Original/converted values; partial content and nonempty scores are optional."""

    data_type: Literal[
        "text",
        "image_path",
        "audio_path",
        "video_path",
        "binary_path",
        "url",
        "error",
        "function_call",
        "tool_call",
        "function_call_output",
    ]
    original_value_data_type: PromptDataType
    converted_value_data_type: PromptDataType
    original_value: str
    converted_value: str
    response_error: PromptResponseError
    partial_content: NotRequired[str]
    scores: NotRequired[list[ScoreInfo]]


class MessageInfo(TypedDict):
    """A renderable conversation message, with reasoning or regular pieces."""

    role: ChatMessageRole
    is_simulated: bool
    pieces: list[ReasoningPieceInfo | RegularPieceInfo]


class ScenarioInfo(TypedDict):
    """Scenario identity and display metadata."""

    name: str
    id: str
    version: int
    pyrit_version: str
    description: str


class TargetInfo(TypedDict):
    """Target display fields; absent identifiers produce null values."""

    type: str | None
    model: str | None
    endpoint: str | None


class GroupInfo(TypedDict):
    """Aggregate execution statistics for one display group."""

    name: str
    num_objective_executions: int
    num_attempts: int
    success_rate: int
    outcomes: dict[str, object] | None
    producer_counts: dict[str, object] | None


class ScenarioStats(TypedDict):
    """Aggregate statistics for the complete scenario."""

    total_techniques: int
    total_objective_executions: int
    total_attempts: int
    overall_success_rate: int | None
    outcomes: dict[str, object] | None
    producer_counts: dict[str, object] | None
    unique_objectives: int
    objective_scorer_scope: str | None


class ObjectiveScorerInfo(TypedDict):
    """Per-objective-scorer report, including nullable attribution and outcome details."""

    label: str
    attribution: str
    scorer_hash: str | None
    candidate_index: int | None
    evaluation: str | None
    scorer: ScorerInfo | None
    planned: int | None
    num_objective_executions: int
    outcomes: dict[str, object] | None
    success_rate_decided: float | None
    success_rate_all: float | None
    atomic_attacks: list[str]


class BaselineStatistics(TypedDict):
    """Latest execution-unit outcomes of the recorded baseline groups, excluded from the attack statistics."""

    completed: int
    planned: int | None
    successes: int | None
    failures: int | None
    errors: int | None
    undetermined: int | None
    success_rate_all: float | None
    success_percentage: int | None


class ScenarioOverview(TypedDict):
    """Overview view; scorer and baseline_statistics are required but may be null."""

    view: Literal["overview"]
    scenario: ScenarioInfo
    target: TargetInfo
    scorer: ScorerInfo | None
    stats: ScenarioStats
    baseline_statistics: BaselineStatistics | None
    objective_scorers: list[ObjectiveScorerInfo]
    groups: list[GroupInfo]


class AttackInfo(TypedDict):
    """Per-attack summary shared by attacks and conversation views."""

    id: str
    technique: str
    objective: str
    outcome: str
    executed_turns: int
    score: str | None


class ScenarioAttacks(TypedDict):
    """Filtered attacks view, including the shown and total counts."""

    view: Literal["attacks"]
    attacks: list[AttackInfo]
    shown: int
    total: int


class ReportDetailInfo(TypedDict):
    """One labeled fact about how an attack reached its outcome, such as a check's verdict."""

    label: str
    value: str


class ConversationInfo(AttackInfo):
    """
    An attack summary with its conversation identifier and structured messages.

    The optional keys appear only for attacks that record them. ``judged_content`` is the text the objective
    scorer judged when the attack built it rather than the target sending it, such as a decomposition's
    combined answer. ``details`` are labeled facts about how the outcome was reached. ``children`` are the
    attack's own sub-attempts, such as a decomposition's steps, each with its own conversation.
    """

    conversation_id: str | None
    messages: list[MessageInfo]
    judged_content: NotRequired[str]
    details: NotRequired[list[ReportDetailInfo]]
    children: NotRequired[list["ConversationInfo"]]


class ScenarioConversations(TypedDict):
    """Conversation-only document envelope."""

    view: Literal["conversations"]
    scenario_result_id: str
    conversations: list[ConversationInfo]


class ComparisonCellInfo(TypedDict):
    """One objective under one technique: how many attempts ran and succeeded."""

    attempts: int
    successes: int
    outcome: str
    attack_result_ids: list[str]


class ComparisonRowInfo(TypedDict):
    """One objective, with one cell per technique in ``ComparisonInfo.techniques`` order."""

    objective: str
    #: The harm categories the objective's attacks targeted, sorted; empty when it has none.
    harm_categories: list[str]
    cells: list[ComparisonCellInfo]


class ComparisonBreakdownInfo(TypedDict):
    """Objectives a group achieved through one set of its techniques, such as only one of them, or all."""

    label: str
    count: int


class ComparisonCombinedInfo(TypedDict):
    """
    A group's techniques counted as one technique: an objective is achieved when any of them achieved it.

    This gives the technique more than one chance at each objective, so it isn't directly comparable with
    a single control.
    """

    label: str
    achieved: int
    ran: int
    breakdown: list[ComparisonBreakdownInfo]


class ComparisonGroupInfo(TypedDict):
    """A run of adjacent techniques shown together, such as the controls or the variants of one technique."""

    label: str
    techniques: list[str]
    combined: NotRequired[ComparisonCombinedInfo]


class ComparisonRateInfo(TypedDict):
    """
    One technique's attack success rate over objectives: those achieved of those run.

    A technique run several ways counts as one, achieving an objective when any way did.
    """

    label: str
    control: bool
    achieved: int
    ran: int


class ComparisonHarmInfo(TypedDict):
    """The rates of ``ComparisonInfo.rates`` within one harm category; ``category`` is None for untagged objectives."""

    category: str | None
    objectives: int
    rates: list[ComparisonRateInfo]


class ComparisonInfo(TypedDict):
    """
    Every objective under every technique, so one objective's outcomes can be read across techniques.

    ``techniques`` lists the controls first; ``groups`` splits that same order into the controls and the
    techniques that share a name, such as ``decomposition`` and ``decomposition_smart_combine``.
    ``rates`` has one rate per control and one per group, each group's ways counted as one technique, and
    ``by_harm_category`` repeats them within each harm category, empty when no objective has one. Rows are ordered
    by harm category.
    """

    techniques: list[str]
    groups: list[ComparisonGroupInfo]
    rows: list[ComparisonRowInfo]
    rates: list[ComparisonRateInfo]
    by_harm_category: list[ComparisonHarmInfo]
    #: Each technique's display name, such as ``decomposition_concatenated`` for a decomposition that joined
    #: its replies with no model; the technique's own name otherwise.
    labels: dict[str, str]


class ScenarioFull(TypedDict):
    """
    Full JSON/HTML report envelope, including its overview and conversations.

    ``comparison`` appears when the scenario ran more than one technique.
    """

    view: Literal["full"]
    scenario_result_id: str
    overview: ScenarioOverview
    conversations: list[ConversationInfo]
    comparison: NotRequired[ComparisonInfo]
