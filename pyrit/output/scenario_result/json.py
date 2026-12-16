# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Literal, overload

from pydantic import TypeAdapter

from pyrit.models import AttackOutcome, AttackResult, OutcomeStatistics, ScenarioProducerCounts, ScenarioResult
from pyrit.models._json_report_types import (
    AttackInfo,
    BaselineStatistics,
    ConversationInfo,
    GroupInfo,
    MessageInfo,
    ObjectiveScorerInfo,
    ScenarioAttacks,
    ScenarioConversations,
    ScenarioFull,
    ScenarioOverview,
)
from pyrit.output._derivation import (
    attack_report_contribution,
    attack_score_display,
    attack_technique_label,
    build_scenario_comparison,
    objective_scorer_label,
    resolve_target_info,
    scenario_overview,
    select_attacks,
)
from pyrit.output.scenario_result.base import ScenarioResultPrinterBase, ScenarioView
from pyrit.output.sink import Sink

if TYPE_CHECKING:
    from pyrit.output.scorer.json import JsonScorerPrinter

# A per-attack conversation the scenario layer stitches into the conversations/full
# document: the atomic-attack name, its result, and its already-structured messages.
ConversationEntry = tuple[str, AttackResult, list[MessageInfo]]


class JsonScenarioResultPrinter(ScenarioResultPrinterBase):
    """
    JSON printer for scenario results.

    Builds a view-shaped dict from the ``ScenarioResult`` value object and
    serializes it once (``render_async``), so the JSON reports the same facts the
    pretty printer shows for each view. This format class does no data I/O; scorer
    metrics come from an injected ``ScorerPrinterBase`` (the ``*MemoryPrinter`` leaf
    supplies a memory-backed one).
    """

    _OUTCOME_ADAPTER: ClassVar[TypeAdapter[OutcomeStatistics | None]] = TypeAdapter(OutcomeStatistics | None)
    _PRODUCER_ADAPTER: ClassVar[TypeAdapter[ScenarioProducerCounts | None]] = TypeAdapter(ScenarioProducerCounts | None)

    def __init__(
        self,
        *,
        sink: Sink | None = None,
        indent: int = 2,
        scorer_printer: "JsonScorerPrinter | None" = None,
    ) -> None:
        """
        Initialize the JSON scenario printer.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
            indent (int): JSON indentation width. Defaults to 2.
            scorer_printer (JsonScorerPrinter | None): Scorer printer whose ``build`` supplies the
                overview's scorer block. Required to render an overview when the result has an
                objective scorer; leaf classes provide a default. Defaults to None.
        """
        super().__init__(sink=sink)
        self._indent = indent
        self._scorer_printer = scorer_printer

    async def render_async(
        self,
        result: ScenarioResult,
        *,
        view: ScenarioView = "overview",
        attack_result_ids: list[str] | None = None,
        limit: int | None = None,
        outcome: AttackOutcome | None = None,
    ) -> str:
        """
        Render a scenario result's ``overview`` or ``attacks`` view as JSON.

        The ``conversations`` / ``full`` document needs per-attack messages the
        caller fetches, so it is assembled by ``build_scenario_conversations_document``
        rather than here.

        Args:
            result (ScenarioResult): The scenario result to render.
            view (ScenarioView): ``"overview"`` or ``"attacks"``. Defaults to ``"overview"``.
            attack_result_ids (list[str] | None): For ``"attacks"``, restrict to these ids.
            limit (int | None): For ``"attacks"``, the maximum number of attacks.
            outcome (AttackOutcome | None): For ``"attacks"``, keep only attacks with this outcome
                before applying ``limit``. Ignored by the overview. Defaults to None.

        Returns:
            str: The rendered JSON document.
        """
        payload = self.build(result, view=view, attack_result_ids=attack_result_ids, limit=limit, outcome=outcome)
        return self._dumps(payload)

    @overload
    def build(
        self,
        result: ScenarioResult,
        *,
        view: Literal["overview"] = "overview",
        attack_result_ids: list[str] | None = None,
        limit: int | None = None,
        outcome: AttackOutcome | None = None,
    ) -> ScenarioOverview: ...

    @overload
    def build(
        self,
        result: ScenarioResult,
        *,
        view: Literal["attacks"],
        attack_result_ids: list[str] | None = None,
        limit: int | None = None,
        outcome: AttackOutcome | None = None,
    ) -> ScenarioAttacks: ...

    def build(
        self,
        result: ScenarioResult,
        *,
        view: ScenarioView = "overview",
        attack_result_ids: list[str] | None = None,
        limit: int | None = None,
        outcome: AttackOutcome | None = None,
    ) -> ScenarioOverview | ScenarioAttacks:
        """
        Build the structured (dict) payload for a scenario ``view``.

        Public so a larger document (e.g. the ``full`` report) can embed the overview.

        Args:
            result (ScenarioResult): The scenario result.
            view (ScenarioView): ``"overview"`` or ``"attacks"``. Defaults to ``"overview"``.
            attack_result_ids (list[str] | None): For ``"attacks"``, restrict to these ids.
            limit (int | None): For ``"attacks"``, the maximum number of attacks.
            outcome (AttackOutcome | None): For ``"attacks"``, keep only attacks with this outcome
                before applying ``limit``. Ignored by the overview. Defaults to None.

        Returns:
            ScenarioOverview | ScenarioAttacks: The view-shaped payload.
        """
        if view == "attacks":
            return self._build_attacks(result, attack_result_ids=attack_result_ids, limit=limit, outcome=outcome)
        return self._build_overview(result)

    def _build_overview(self, result: ScenarioResult) -> ScenarioOverview:
        """
        Build the ``overview`` payload from the scenario result and scorer metrics.

        Args:
            result (ScenarioResult): The scenario result.

        Returns:
            ScenarioOverview: The overview envelope.

        Raises:
            ValueError: If the result has an objective scorer but no scorer printer is configured.
        """
        target = resolve_target_info(result.objective_target_identifier)

        overview = scenario_overview(result)
        groups: list[GroupInfo] = [
            {
                "name": group.name,
                "num_objective_executions": group.objective_executions,
                "num_attempts": group.attempts,
                "success_rate": group.success_rate,
                "outcomes": self._OUTCOME_ADAPTER.dump_python(group.outcomes, mode="json"),
                "producer_counts": self._PRODUCER_ADAPTER.dump_python(group.producer_counts, mode="json"),
            }
            for group in overview.groups
        ]

        scorer_identifier = result.objective_scorer_identifier
        if scorer_identifier is not None:
            if self._scorer_printer is None:
                raise ValueError("scorer_printer is required when result has objective_scorer_identifier")
            scorer = self._scorer_printer.build(scorer_identifier=scorer_identifier)
        else:
            scorer = None

        objective_scorers: list[ObjectiveScorerInfo] = [
            {
                "label": objective_scorer_label(objective_scorer),
                "attribution": objective_scorer.attribution.value,
                "scorer_hash": objective_scorer.scorer_hash,
                "candidate_index": objective_scorer.candidate_index,
                "evaluation": objective_scorer.evaluation,
                "scorer": (
                    self._scorer_printer.build(scorer_identifier=objective_scorer.scorer_identifier)
                    if objective_scorer.scorer_identifier is not None and self._scorer_printer is not None
                    else None
                ),
                "planned": objective_scorer.overall.planned,
                "num_objective_executions": objective_scorer.overall.completed,
                "outcomes": self._OUTCOME_ADAPTER.dump_python(objective_scorer.overall.outcomes, mode="json"),
                "success_rate_decided": (
                    objective_scorer.overall.outcomes.success_rate_decided
                    if objective_scorer.overall.outcomes is not None
                    else None
                ),
                "success_rate_all": (
                    objective_scorer.overall.outcomes.success_rate_all
                    if objective_scorer.overall.outcomes is not None
                    else None
                ),
                "atomic_attacks": list(objective_scorer.atomic_attacks),
            }
            for objective_scorer in overview.objective_scorers
        ]

        return {
            "view": "overview",
            "scenario": {
                "name": result.scenario_name,
                "id": str(result.id),
                "version": result.scenario_version,
                "pyrit_version": result.pyrit_version,
                "description": result.scenario_description,
            },
            "target": {
                "type": target.type,
                "model": target.model,
                "endpoint": target.endpoint,
            },
            "scorer": scorer,
            "stats": {
                "total_techniques": overview.technique_count,
                "total_objective_executions": overview.objective_executions,
                "total_attempts": overview.attempts,
                "overall_success_rate": overview.success_rate,
                "outcomes": self._OUTCOME_ADAPTER.dump_python(overview.outcomes, mode="json"),
                "producer_counts": self._PRODUCER_ADAPTER.dump_python(overview.producer_counts, mode="json"),
                "unique_objectives": overview.objective_count,
                "objective_scorer_scope": overview.objective_scorer_scope.value
                if overview.objective_scorer_scope is not None
                else None,
            },
            "baseline_statistics": (
                BaselineStatistics(
                    completed=overview.baseline.completed,
                    planned=overview.baseline.planned,
                    successes=overview.baseline.successes,
                    failures=overview.baseline.failures,
                    errors=overview.baseline.errors,
                    undetermined=overview.baseline.undetermined,
                    success_rate_all=overview.baseline.success_rate_all,
                    success_percentage=overview.baseline.success_percentage,
                )
                if overview.baseline is not None
                else None
            ),
            "objective_scorers": objective_scorers,
            "groups": groups,
        }

    def _build_attacks(
        self,
        result: ScenarioResult,
        *,
        attack_result_ids: list[str] | None = None,
        limit: int | None = None,
        outcome: AttackOutcome | None = None,
    ) -> ScenarioAttacks:
        """
        Build the ``attacks`` payload, honoring the id and outcome filters before the limit.

        Args:
            result (ScenarioResult): The scenario result.
            attack_result_ids (list[str] | None): Restrict to these attack ids.
            limit (int | None): Maximum number of attacks to include.
            outcome (AttackOutcome | None): Keep only attacks with this outcome. Defaults to None.

        Returns:
            ScenarioAttacks: The attacks envelope with ``shown`` / ``total`` counts.
        """
        selected = select_attacks(result, attack_result_ids=attack_result_ids, outcome=outcome)
        total = len(selected)
        if limit is not None:
            selected = selected[:limit]
        return {
            "view": "attacks",
            "attacks": [_attack_entry(atomic_attack_name=name, attack=attack) for name, attack in selected],
            "shown": len(selected),
            "total": total,
        }

    def _dumps(self, payload: Any) -> str:
        """
        Serialize a payload to indented JSON (``default=str`` for UUID/datetime).

        Args:
            payload (Any): The JSON-ready structure.

        Returns:
            str: The serialized JSON.
        """
        return _dumps_json(payload, indent=self._indent)


class JsonScenarioResultMemoryPrinter(JsonScenarioResultPrinter):
    """JSON scenario printer whose scorer block is backed by the evaluation registry."""

    def __init__(self, *, sink: Sink | None = None, indent: int = 2) -> None:
        """
        Initialize with a registry-backed scorer printer.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
            indent (int): JSON indentation width. Defaults to 2.
        """
        from pyrit.output.scorer.json import JsonScorerMemoryPrinter

        super().__init__(sink=sink, indent=indent, scorer_printer=JsonScorerMemoryPrinter(indent=indent))


def _attack_entry(*, atomic_attack_name: str, attack: AttackResult) -> AttackInfo:
    """
    Build the per-attack summary shared by the attacks and conversations views.

    Args:
        atomic_attack_name (str): The atomic attack name, the technique label unless the result
            records its own technique name.
        attack (AttackResult): The attack result to summarize.

    Returns:
        AttackInfo: The attack's id, technique, objective, outcome, turns, and score.
    """
    return {
        "id": attack.attack_result_id,
        "technique": attack_technique_label(atomic_attack_name=atomic_attack_name, attack=attack),
        "objective": attack.objective,
        "outcome": attack.outcome.value,
        "executed_turns": attack.executed_turns,
        "score": attack_score_display(attack),
    }


def build_scenario_conversations_document(
    *,
    result: ScenarioResult,
    entries: list[ConversationEntry],
    children: Mapping[str, list[ConversationEntry]] | None = None,
    indent: int = 2,
) -> str:
    """
    Assemble the ``conversations`` JSON document from fetched messages.

    This composite spans two domains — per-attack summaries (scenario) and message
    transcripts (conversation) — so it is orchestration, not a single printer's job:
    the conversation printer renders each transcript, and this function stitches those
    around the scenario-level attack summaries and envelope. Each entry carries the
    per-attack summary inline (id, technique, objective, outcome, turns, score) plus
    its transcript, so the summary and detail live in one structure.

    Args:
        result (ScenarioResult): The scenario result (for its id).
        entries (list[ConversationEntry]): Per-attack ``(name, result, messages)`` triples,
            whose messages are already rendered by ``JsonConversationPrinter``.
        children (Mapping[str, list[ConversationEntry]] | None): Each attack's own sub-attempts, such as a
            decomposition's steps, keyed by its attack result id. Defaults to None.
        indent (int): JSON indentation width. Defaults to 2.

    Returns:
        str: The rendered JSON document.
    """
    payload: ScenarioConversations = {
        "view": "conversations",
        "scenario_result_id": str(result.id),
        "conversations": _build_conversations_list(entries, children=children),
    }
    return _dumps_json(payload, indent=indent)


def build_scenario_full_document(
    *,
    result: ScenarioResult,
    overview: ScenarioOverview,
    entries: list[ConversationEntry],
    children: Mapping[str, list[ConversationEntry]] | None = None,
    indent: int = 2,
) -> str:
    """
    Assemble the ``full`` JSON document: the scenario overview plus every conversation.

    ``full`` is the complete report — the aggregate scorecard (``overview``) that the
    transcripts lack, combined with the per-attack summaries and transcripts. It is the
    natural structure a shareable HTML report renders.

    Args:
        result (ScenarioResult): The scenario result (for its id).
        overview (ScenarioOverview): The overview payload from ``JsonScenarioResultPrinter.build``.
        entries (list[ConversationEntry]): Per-attack ``(name, result, messages)`` triples,
            whose messages are already rendered by ``JsonConversationPrinter``.
        children (Mapping[str, list[ConversationEntry]] | None): Each attack's own sub-attempts, keyed by its
            attack result id. Defaults to None.
        indent (int): JSON indentation width. Defaults to 2.

    Returns:
        str: The rendered JSON document.
    """
    payload = build_scenario_full_payload(result=result, overview=overview, entries=entries, children=children)
    return _dumps_json(payload, indent=indent)


def build_scenario_full_payload(
    *,
    result: ScenarioResult,
    overview: ScenarioOverview,
    entries: list[ConversationEntry],
    children: Mapping[str, list[ConversationEntry]] | None = None,
) -> ScenarioFull:
    """
    Build the format-agnostic ``full`` report structure (overview + conversations).

    Shared by the JSON document (serialized) and the HTML report (templated), so both
    render the same facts. When the scenario ran more than one technique, ``comparison``
    lays out every objective under every technique.

    Args:
        result (ScenarioResult): The scenario result (for its id).
        overview (ScenarioOverview): The overview payload from ``JsonScenarioResultPrinter.build``.
        entries (list[ConversationEntry]): Per-attack ``(name, result, messages)`` triples.
        children (Mapping[str, list[ConversationEntry]] | None): Each attack's own sub-attempts, keyed by its
            attack result id. Defaults to None.

    Returns:
        ScenarioFull: The ``{view, scenario_result_id, overview, conversations}`` structure, plus
            ``comparison`` when it applies.
    """
    payload: ScenarioFull = {
        "view": "full",
        "scenario_result_id": str(result.id),
        "overview": overview,
        "conversations": _build_conversations_list(entries, children=children),
    }
    comparison = build_scenario_comparison(result)
    if comparison is not None:
        payload["comparison"] = comparison
    return payload


def _build_conversations_list(
    entries: list[ConversationEntry], *, children: Mapping[str, list[ConversationEntry]] | None = None
) -> list[ConversationInfo]:
    """
    Stitch per-attack summaries and transcripts into the conversations list.

    An attack that records judged content, details, or sub-attempts gets those keys too; others don't.

    Args:
        entries (list[ConversationEntry]): Per-attack ``(name, result, messages)`` triples.
        children (Mapping[str, list[ConversationEntry]] | None): Each attack's own sub-attempts, keyed by its
            attack result id. Defaults to None.

    Returns:
        list[ConversationInfo]: One entry per attack: its summary, conversation id, and messages.
    """
    conversations: list[ConversationInfo] = []
    for atomic_attack_name, attack, messages in entries:
        entry: ConversationInfo = {
            **_attack_entry(atomic_attack_name=atomic_attack_name, attack=attack),
            "conversation_id": attack.conversation_id,
            "messages": messages,
        }
        contribution = attack_report_contribution(attack)
        if contribution.judged_content is not None:
            entry["judged_content"] = contribution.judged_content
        if contribution.details:
            entry["details"] = contribution.details
        sub_attempts = (children or {}).get(attack.attack_result_id or "")
        if sub_attempts:
            entry["children"] = _build_conversations_list(sub_attempts)
        conversations.append(entry)
    return conversations


def _dumps_json(payload: Any, *, indent: int = 2) -> str:
    """
    Serialize a payload to indented JSON (``default=str`` for UUID/datetime).

    Args:
        payload (Any): The JSON-ready structure.
        indent (int): JSON indentation width. Defaults to 2.

    Returns:
        str: The serialized JSON.
    """
    return json.dumps(payload, indent=indent, default=str, ensure_ascii=False)
