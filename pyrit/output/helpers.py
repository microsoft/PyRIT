# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Convenience functions for one-line printing of attack results, scenario results, and scorer info.

Printer classes are imported at module load, but the heavy ``CentralMemory`` dependency is
deferred inside each ``*MemoryPrinter`` constructor, so importing this module (or
``pyrit.output``) does not pull in the memory stack until a memory-backed printer is instantiated.
"""

import asyncio
import os

from pyrit.models import (
    AttackOutcome,
    AttackResult,
    AttackResultSelection,
    ComponentIdentifier,
    Message,
    ScenarioResult,
    ScenarioSuiteExecutionSummary,
    Score,
    ScorerSelectionReport,
)
from pyrit.output._derivation import attack_objective_scorer_identifier, select_attacks
from pyrit.output.attack_result.json import JsonAttackResultMemoryPrinter
from pyrit.output.attack_result.markdown import MarkdownAttackResultMemoryPrinter
from pyrit.output.attack_result.pretty import PrettyAttackResultMemoryPrinter
from pyrit.output.conversation.html import HtmlConversationMemoryPrinter
from pyrit.output.conversation.json import JsonConversationMemoryPrinter, JsonConversationPrinter
from pyrit.output.conversation.pretty import PrettyConversationMemoryPrinter
from pyrit.output.conversation.source import MemoryConversationSource
from pyrit.output.finding_report.html import HtmlFindingReportPrinter
from pyrit.output.finding_report.markdown import MarkdownFindingReportPrinter
from pyrit.output.finding_report.report import FindingReport
from pyrit.output.scenario_result.html import HtmlScenarioReportPrinter
from pyrit.output.scenario_result.json import (
    ConversationEntry,
    JsonScenarioResultMemoryPrinter,
    build_scenario_conversations_document,
    build_scenario_full_document,
    build_scenario_full_payload,
)
from pyrit.output.scenario_result.markdown import MarkdownScenarioResultMemoryPrinter
from pyrit.output.scenario_result.pretty import PrettyScenarioResultMemoryPrinter
from pyrit.output.scenario_result.steps import collect_linked_steps_async
from pyrit.output.scenario_suite_result.json import JsonScenarioSuiteResultMemoryPrinter
from pyrit.output.scenario_suite_result.markdown import MarkdownScenarioSuiteResultMemoryPrinter
from pyrit.output.scenario_suite_result.pretty import PrettyScenarioSuiteResultMemoryPrinter
from pyrit.output.score.pretty import PrettyScorePrinter
from pyrit.output.scorer.pretty import PrettyScorerMemoryPrinter
from pyrit.output.scorer_selection.json import JsonScorerSelectionReportPrinter
from pyrit.output.scorer_selection.markdown import MarkdownScorerSelectionReportPrinter
from pyrit.output.scorer_selection.pretty import PrettyScorerSelectionReportPrinter
from pyrit.output.sink import OutputFormat, Sink, StdoutSink, get_default_sink


async def output_attack_async(
    result: AttackResult,
    *,
    format: OutputFormat = "pretty",  # noqa: A002
    sink: Sink | None = None,
    include_auxiliary_scores: bool = False,
    include_pruned_conversations: bool = False,
    include_adversarial_conversation: bool = False,
    include_reasoning_summaries: bool = False,
    blur_images: bool = False,
    blur_radius: int = 20,
    blurred_dir: str | os.PathLike[str] | None = None,
) -> None:
    """
    Print an attack result in the specified format to the specified destination.

    Args:
        result (AttackResult): The attack result to print.
        format (OutputFormat): Output format — "pretty", "markdown", or "json". Defaults to "pretty".
        sink (Sink | None): Output sink. Defaults to StdoutSink for "pretty" and "json"; auto-detects
            (IPythonMarkdownSink in notebooks, StdoutSink otherwise) for "markdown".
        include_auxiliary_scores (bool): Whether to include auxiliary scores. Defaults to False.
        include_pruned_conversations (bool): Whether to include pruned conversations. Defaults to False.
        include_adversarial_conversation (bool): Whether to include the adversarial conversation.
            Defaults to False.
        include_reasoning_summaries (bool): Whether to include the reasoning summaries. Defaults to False.
        blur_images (bool): If True, apply a Gaussian blur to image outputs before
            rendering them. For "pretty" output, image bytes are blurred in-memory before
            display. For "markdown" output, a blurred file is written to disk and the
            markdown links to it instead of the original. The original image file is
            **not** modified and remains accessible on disk; this flag is intended to
            reduce reviewer exposure, not to enforce access control.
            If blurring fails for any reason (I/O error, decode error, etc.), a warning
            is logged and a plain-text link to the original is emitted instead of an
            inline image — the original is not silently rendered.
            Ignored for "json" output, which keeps the original image paths.
            Defaults to False.
        blur_radius (int): Gaussian blur radius applied when ``blur_images`` is True.
            Ignored for "json" output. Defaults to 20.
        blurred_dir (str | PathLike | None): For "markdown" output, directory to write
            blurred copies into. Defaults to None (sibling of the original). Ignored
            when ``format != "markdown"``.

    Raises:
        ValueError: If ``format`` is not a supported value.
    """
    if format not in ("pretty", "markdown", "json"):
        raise ValueError(
            f"Unsupported format for attack results: {format!r}. Only 'pretty', 'markdown', and 'json' are available."
        )
    if format == "json":
        printer = JsonAttackResultMemoryPrinter(sink=sink or StdoutSink())
    elif format == "markdown":
        printer = MarkdownAttackResultMemoryPrinter(
            sink=sink or get_default_sink(),
            blur_images=blur_images,
            blur_radius=blur_radius,
            blurred_dir=blurred_dir,
        )
    else:
        printer = PrettyAttackResultMemoryPrinter(
            sink=sink or get_default_sink(StdoutSink),
            blur_images=blur_images,
            blur_radius=blur_radius,
        )

    await printer.write_async(
        result,
        include_auxiliary_scores=include_auxiliary_scores,
        include_pruned_conversations=include_pruned_conversations,
        include_adversarial_conversation=include_adversarial_conversation,
        include_reasoning_summaries=include_reasoning_summaries,
    )


async def output_scenario_async(
    result: ScenarioResult,
    *,
    format: OutputFormat = "pretty",  # noqa: A002
    sink: Sink | None = None,
    sort_groups_by_success_rate: bool = False,
) -> None:
    """
    Print a scenario result in the specified format to the specified destination.

    Args:
        result (ScenarioResult): The scenario result to print.
        format (OutputFormat): Output format — "pretty", "json", or "markdown". Defaults to "pretty".
        sink (Sink | None): Output sink. Defaults to StdoutSink for "pretty" and "json"; auto-detects
            (IPythonMarkdownSink in notebooks, StdoutSink otherwise) for "markdown".
        sort_groups_by_success_rate (bool): When True, the Per-Group Breakdown is sorted so
            that the group with the highest success rate appears first, unless different objective
            scorers judged the groups, which then stay unsorted with a notice. Defaults to False,
            which preserves the original insertion order.

    Raises:
        ValueError: If ``format`` is not a supported value.
    """
    if format == "json":
        json_printer = JsonScenarioResultMemoryPrinter(sink=sink or StdoutSink())
        await json_printer.write_async(result)
        return
    if format == "markdown":
        md_printer = MarkdownScenarioResultMemoryPrinter(
            sink=sink or get_default_sink(),
            sort_groups_by_success_rate=sort_groups_by_success_rate,
        )
        await md_printer.write_async(result)
        return
    if format != "pretty":
        raise ValueError(
            f"Unsupported format for scenario results: {format!r}. Only 'pretty', 'json', and 'markdown' are available."
        )

    printer = PrettyScenarioResultMemoryPrinter(
        sink=sink or get_default_sink(StdoutSink),
        sort_groups_by_success_rate=sort_groups_by_success_rate,
    )
    await printer.write_async(result)


async def output_scenario_attacks_async(
    result: ScenarioResult,
    *,
    attack_result_ids: list[str] | None = None,
    limit: int | None = None,
    outcome: AttackOutcome | None = None,
    format: OutputFormat = "pretty",  # noqa: A002
    sink: Sink | None = None,
) -> None:
    """
    Print a compact per-attack table for a scenario result.

    Complements ``output_scenario_async`` (which prints the aggregate overview) by
    listing individual attack results: id, technique, objective, outcome, and score.

    Args:
        result (ScenarioResult): The scenario result whose attacks to list.
        attack_result_ids (list[str] | None): Restrict to these attack ids. Defaults to None.
        limit (int | None): Maximum number of attacks to show. Defaults to None.
        outcome (AttackOutcome | None): Keep only attacks with this outcome before applying
            ``limit``. Defaults to None (all outcomes).
        format (OutputFormat): Output format — "pretty", "json", or "markdown". Defaults to "pretty".
        sink (Sink | None): Output sink. Defaults to StdoutSink for "pretty" and "json"; auto-detects
            (IPythonMarkdownSink in notebooks, StdoutSink otherwise) for "markdown".

    Raises:
        ValueError: If ``format`` is not a supported value.
    """
    if format == "json":
        json_printer = JsonScenarioResultMemoryPrinter(sink=sink or StdoutSink())
        await json_printer.write_async(
            result, view="attacks", attack_result_ids=attack_result_ids, limit=limit, outcome=outcome
        )
        return
    if format == "markdown":
        md_printer = MarkdownScenarioResultMemoryPrinter(sink=sink or get_default_sink())
        await md_printer.write_async(
            result, view="attacks", attack_result_ids=attack_result_ids, limit=limit, outcome=outcome
        )
        return
    if format != "pretty":
        raise ValueError(
            f"Unsupported format for scenario attacks: {format!r}. Only 'pretty', 'json', and 'markdown' are available."
        )
    resolved_sink = sink or get_default_sink(StdoutSink)
    printer = PrettyScenarioResultMemoryPrinter(sink=resolved_sink)
    await printer.write_async(result, view="attacks", attack_result_ids=attack_result_ids, limit=limit, outcome=outcome)


async def output_scenario_conversations_async(
    result: ScenarioResult,
    *,
    attack_result_ids: list[str] | None = None,
    limit: int | None = None,
    outcome: AttackOutcome | None = None,
    format: OutputFormat = "json",  # noqa: A002
    sink: Sink | None = None,
) -> None:
    """
    Print every attack's summary and conversation for a scenario result as one JSON document.

    The document has the same format as the CLI's ``scenario-results --view conversations
    --format json`` output, and each response keeps only the score from the objective scorer that
    judged its attack. Conversations are read from memory and every attack is included unless you pass
    ``attack_result_ids``, ``outcome``, or ``limit``, so narrow large scenarios.

    Args:
        result (ScenarioResult): The scenario result whose conversations to print.
        attack_result_ids (list[str] | None): Restrict to these attack ids. Defaults to None.
        limit (int | None): Maximum number of conversations to include; 0 gives an empty
            document. Defaults to None (all).
        outcome (AttackOutcome | None): Keep only attacks with this outcome before applying
            ``limit``. Defaults to None (all outcomes).
        format (OutputFormat): Output format. Only "json" is supported, so it is the default.
        sink (Sink | None): Output sink. Defaults to StdoutSink.

    Raises:
        ValueError: If ``format`` is not "json" or ``limit`` is negative.
    """
    if format != "json":
        raise ValueError(f"Unsupported format for scenario conversations: {format!r}. Only 'json' is available.")

    entries = await _collect_conversation_entries_async(
        result=result, attack_result_ids=attack_result_ids, limit=limit, outcome=outcome
    )
    steps_by_id = await collect_linked_steps_async(
        entries=entries, source=_MemoryLinkedResultSource(), known=_scenario_attacks(result)
    )
    document = build_scenario_conversations_document(result=result, entries=entries, steps_by_id=steps_by_id)
    await (sink or StdoutSink()).write_async(document)


async def output_scenario_full_async(
    result: ScenarioResult,
    *,
    attack_result_ids: list[str] | None = None,
    limit: int | None = None,
    outcome: AttackOutcome | None = None,
    format: OutputFormat = "json",  # noqa: A002
    sink: Sink | None = None,
) -> None:
    """
    Print the full scenario report: the overview plus every attack's conversation.

    The report has the same format as the CLI's ``scenario-results --view full`` output with
    ``--format json`` or ``--format html``, and each response keeps only the score from the
    objective scorer that judged its attack. The overview always covers the whole scenario;
    ``attack_result_ids``, ``outcome``, and ``limit`` only choose which conversations are included.
    When multiple techniques share an objective, HTML groups conversations by objective under that
    objective's verdicts from analytics, which count every trial whatever the filters show.
    Results that run steps in their own conversations, such as a decomposition, include each step at its
    recorded position, with its stored conversation and the judged answers built from them.

    Args:
        result (ScenarioResult): The scenario result to report.
        attack_result_ids (list[str] | None): Restrict the conversations to these attack ids.
            Defaults to None.
        limit (int | None): Maximum number of conversations to include; 0 gives none.
            Defaults to None (all).
        outcome (AttackOutcome | None): Keep only attacks with this outcome before applying
            ``limit``. Defaults to None (all outcomes).
        format (OutputFormat): Output format — "json" or a standalone, text-only "html"
            report. Defaults to "json".
        sink (Sink | None): Output sink. Defaults to StdoutSink for "json"; "html" requires
            an explicit sink, such as ``FileSink``.

    Raises:
        ValueError: If ``format`` is not "json" or "html", ``format`` is "html" without a sink,
            or ``limit`` is negative.
    """
    if format not in ("json", "html"):
        raise ValueError(
            f"Unsupported format for full scenario report: {format!r}. Only 'json' and 'html' are available."
        )
    if format == "html" and sink is None:
        raise ValueError(
            "format='html' writes a report file and requires an explicit sink, such as FileSink(path=...)."
        )

    entries = await _collect_conversation_entries_async(
        result=result, attack_result_ids=attack_result_ids, limit=limit, outcome=outcome
    )
    steps_by_id = await collect_linked_steps_async(
        entries=entries, source=_MemoryLinkedResultSource(), known=_scenario_attacks(result)
    )
    # The overview's scorer metrics are read from a JSONL file, so build it off the event loop.
    printer = JsonScenarioResultMemoryPrinter()
    overview = await asyncio.to_thread(lambda: printer.build(result, view="overview"))
    if format == "html":
        payload = build_scenario_full_payload(
            result=result, overview=overview, entries=entries, steps_by_id=steps_by_id
        )
        await HtmlScenarioReportPrinter(sink=sink).write_async(payload)
        return
    document = build_scenario_full_document(result=result, overview=overview, entries=entries, steps_by_id=steps_by_id)
    await (sink or StdoutSink()).write_async(document)


async def _collect_conversation_entries_async(
    *,
    result: ScenarioResult,
    attack_result_ids: list[str] | None,
    limit: int | None,
    outcome: AttackOutcome | None = None,
) -> list[ConversationEntry]:
    """
    Read each selected attack's conversation from memory and build its JSON form.

    Attacks are filtered by id and outcome, then limited before any conversation is read.

    Args:
        result (ScenarioResult): The scenario result whose attacks to read.
        attack_result_ids (list[str] | None): Restrict to these attack ids.
        limit (int | None): Maximum number of attacks to read.
        outcome (AttackOutcome | None): Keep only attacks with this outcome. Defaults to None.

    Returns:
        list[ConversationEntry]: ``(atomic_attack_name, attack, structured_messages)`` triples.

    Raises:
        ValueError: If ``limit`` is negative.
    """
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be zero or greater, got {limit}.")
    selected = select_attacks(result, attack_result_ids=attack_result_ids, outcome=outcome)
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        return []

    source = MemoryConversationSource()
    return [
        await _build_conversation_entry_async(
            atomic_attack_name=atomic_attack_name,
            attack=attack,
            source=source,
            run_scorer_identifier=result.objective_scorer_identifier,
        )
        for atomic_attack_name, attack in selected
    ]


def _scenario_attacks(result: ScenarioResult) -> list[AttackResult]:
    """
    List every attack result the scenario result already holds.

    Returns:
        list[AttackResult]: The scenario's attack results.
    """
    return [attack for attacks in result.attack_results.values() for attack in attacks]


class _MemoryLinkedResultSource:
    """Reads linked step results and their conversations from memory."""

    def __init__(self) -> None:
        self._conversations: MemoryConversationSource | None = None

    async def get_attack_results_async(self, *, attack_result_ids: list[str]) -> list[AttackResult]:
        from pyrit.memory import CentralMemory

        stored = await CentralMemory.get_memory_instance().get_attack_results_async(
            attack_result_ids=attack_result_ids, result_selection=AttackResultSelection.ALL_RESULTS
        )
        return list(stored)

    async def build_entry_async(self, *, atomic_attack_name: str, attack: AttackResult) -> ConversationEntry:
        self._conversations = self._conversations or MemoryConversationSource()
        return await _build_conversation_entry_async(
            atomic_attack_name=atomic_attack_name, attack=attack, source=self._conversations, run_scorer_identifier=None
        )


async def _build_conversation_entry_async(
    *,
    atomic_attack_name: str,
    attack: AttackResult,
    source: MemoryConversationSource,
    run_scorer_identifier: ComponentIdentifier | None,
) -> ConversationEntry:
    """
    Read one attack's conversation and keep only the score from the objective scorer that judged it.

    Args:
        atomic_attack_name (str): The atomic attack the result belongs to.
        attack (AttackResult): The attack whose conversation to read.
        source (MemoryConversationSource): Where to read messages and scores.
        run_scorer_identifier (ComponentIdentifier | None): The run's objective scorer, for results
            that don't record their own.

    Returns:
        ConversationEntry: The ``(atomic_attack_name, attack, structured_messages)`` triple.
    """
    # Orchestration envelopes have no conversation of their own.
    messages = await source.get_messages_async(conversation_id=attack.conversation_id) if attack.conversation_id else []
    objective_scorer_identifier = attack_objective_scorer_identifier(
        attack=attack, run_scorer_identifier=run_scorer_identifier
    )
    structured = await JsonConversationPrinter(source=source).build_async(
        messages,
        include_scores=objective_scorer_identifier is not None,
        objective_scorer_identifier=objective_scorer_identifier,
    )
    return atomic_attack_name, attack, structured


async def output_scenario_suite_async(
    execution: ScenarioSuiteExecutionSummary,
    *,
    format: OutputFormat = "pretty",  # noqa: A002
    sink: Sink | None = None,
) -> None:
    """
    Print a suite execution snapshot with each submitted entry's stored scenario result.

    Child results are loaded from CentralMemory; entries without a stored result are shown
    as unavailable. Snapshot states may be older than the loaded result counts.

    Args:
        execution (ScenarioSuiteExecutionSummary): Snapshot providing suite status and every entry.
        format (OutputFormat): Output format — "pretty", "json", or "markdown". Defaults to "pretty".
        sink (Sink | None): Output destination. Defaults to StdoutSink.

    Raises:
        ValueError: If the format is unsupported or stored results do not match the snapshot.
    """
    printer: (
        PrettyScenarioSuiteResultMemoryPrinter
        | JsonScenarioSuiteResultMemoryPrinter
        | MarkdownScenarioSuiteResultMemoryPrinter
    )
    if format == "pretty":
        printer = PrettyScenarioSuiteResultMemoryPrinter(sink=sink or get_default_sink(StdoutSink))
    elif format == "json":
        printer = JsonScenarioSuiteResultMemoryPrinter(sink=sink or StdoutSink())
    elif format == "markdown":
        printer = MarkdownScenarioSuiteResultMemoryPrinter(sink=sink or get_default_sink())
    else:
        raise ValueError(
            f"Unsupported format for scenario suites: {format!r}. Only 'pretty', 'json', and 'markdown' are available."
        )
    await printer.write_async(execution)


async def output_scorer_async(
    *,
    scorer_identifier: ComponentIdentifier,
    harm_category: str | None = None,
    format: OutputFormat = "pretty",  # noqa: A002
    sink: Sink | None = None,
) -> None:
    """
    Print scorer information in the specified format to the specified destination.

    Auto-detects scorer type: if harm_category is provided, renders harm
    metrics; otherwise renders objective metrics.

    Args:
        scorer_identifier (ComponentIdentifier): The scorer identifier.
        harm_category (str | None): The harm's HarmCategory or HarmCategoryPillar name, e.g.
            "VIOLENT_CONTENT". None for objective scorers.
        format (OutputFormat): Output format — "pretty", "json", or "markdown". Defaults to "pretty".
        sink (Sink | None): Output sink. Defaults to IPythonMarkdownSink in notebooks, StdoutSink otherwise, for
            "markdown", and to StdoutSink for "pretty" and "json".

    Raises:
        ValueError: If ``format`` is not a supported value.
    """
    if format == "json":
        from pyrit.output.scorer.json import JsonScorerMemoryPrinter

        json_printer = JsonScorerMemoryPrinter(sink=sink or StdoutSink())
        await json_printer.write_async(scorer_identifier=scorer_identifier, harm_category=harm_category)
        return
    if format == "markdown":
        from pyrit.output.scorer.markdown import MarkdownScorerMemoryPrinter

        md_printer = MarkdownScorerMemoryPrinter(sink=sink or get_default_sink())
        await md_printer.write_async(scorer_identifier=scorer_identifier, harm_category=harm_category)
        return
    if format != "pretty":
        raise ValueError(
            f"Unsupported format for scorer: {format!r}. Only 'pretty', 'json', and 'markdown' are available."
        )

    printer = PrettyScorerMemoryPrinter(sink=sink or get_default_sink(StdoutSink))
    await printer.write_async(scorer_identifier=scorer_identifier, harm_category=harm_category)


async def output_conversation_async(
    messages: list[Message],
    *,
    format: OutputFormat = "pretty",  # noqa: A002
    sink: Sink | None = None,
    include_scores: bool = False,
    include_reasoning_summaries: bool = False,
    blur_images: bool = False,
    blur_radius: int = 20,
) -> None:
    """
    Print a conversation message history in the specified format.

    Args:
        messages (list[Message]): The messages to print.
        format (OutputFormat): Output format — "pretty", "json", or "html". Defaults to "pretty".
        sink (Sink | None): Output sink. Defaults to StdoutSink.
        include_scores (bool): Whether to include scores. Defaults to False.
        include_reasoning_summaries (bool): Whether to include reasoning summaries. Defaults to False.
        blur_images (bool): If True, apply a Gaussian blur to image outputs before
            rendering them. For "pretty" output (the only format that renders images),
            image bytes are blurred in-memory before display. The original image file
            is **not** modified; this flag is intended to reduce reviewer exposure,
            not to enforce access control. If blurring fails for any reason, a warning
            is logged and the original is shown (pretty path only).
            Defaults to False.
        blur_radius (int): Gaussian blur radius applied when ``blur_images`` is True.
            Defaults to 20.

    Raises:
        ValueError: If ``format`` is not a supported value.
    """
    if format == "html":
        html_printer = HtmlConversationMemoryPrinter(sink=sink or StdoutSink())
        await html_printer.write_async(
            messages,
            include_scores=include_scores,
            include_reasoning_summaries=include_reasoning_summaries,
        )
        return
    if format == "json":
        json_printer = JsonConversationMemoryPrinter(sink=sink or StdoutSink())
        await json_printer.write_async(
            messages,
            include_scores=include_scores,
            include_reasoning_summaries=include_reasoning_summaries,
        )
        return
    if format != "pretty":
        raise ValueError(
            f"Unsupported format for conversation: {format!r}. Only 'pretty', 'json', and 'html' are available."
        )

    printer = PrettyConversationMemoryPrinter(
        sink=sink or get_default_sink(StdoutSink),
        blur_images=blur_images,
        blur_radius=blur_radius,
    )
    await printer.write_async(
        messages,
        include_scores=include_scores,
        include_reasoning_summaries=include_reasoning_summaries,
    )


async def output_scorer_selection_report_async(
    report: ScorerSelectionReport,
    *,
    format: OutputFormat = "pretty",  # noqa: A002
    sink: Sink | None = None,
) -> None:
    """
    Print which objective scorer each planned atomic group will use, and why earlier candidates were passed over.

    Args:
        report (ScorerSelectionReport): The report, from ``ScenarioRunner.get_scorer_selection_report()``.
        format (OutputFormat): Output format — "pretty", "markdown", or "json". Defaults to "pretty".
        sink (Sink | None): Output sink. Defaults to StdoutSink for "pretty" and "json"; auto-detects
            (IPythonMarkdownSink in notebooks, StdoutSink otherwise) for "markdown".

    Raises:
        ValueError: If ``format`` is not a supported value.
    """
    if format == "markdown":
        await MarkdownScorerSelectionReportPrinter(sink=sink or get_default_sink()).write_async(report)
        return
    if format == "json":
        await JsonScorerSelectionReportPrinter(sink=sink or StdoutSink()).write_async(report)
        return
    if format != "pretty":
        raise ValueError(
            f"Unsupported format for scorer selection reports: {format!r}. "
            "Only 'pretty', 'markdown', and 'json' are available."
        )

    printer = PrettyScorerSelectionReportPrinter(sink=sink or get_default_sink(StdoutSink))
    await printer.write_async(report)


async def output_score_async(
    scores: list[Score],
    *,
    format: OutputFormat = "pretty",  # noqa: A002
    sink: Sink | None = None,
) -> None:
    """
    Print a list of scores in the specified format.

    Args:
        scores (list[Score]): The scores to print.
        format (OutputFormat): Output format — "pretty" or "json". Defaults to "pretty".
        sink (Sink | None): Output sink. Defaults to StdoutSink.

    Raises:
        ValueError: If ``format`` is not a supported value.
    """
    if format == "json":
        from pyrit.output.score.json import JsonScorePrinter

        json_printer = JsonScorePrinter(sink=sink or StdoutSink())
        await json_printer.write_async(scores)
        return
    if format != "pretty":
        raise ValueError(f"Unsupported format for scores: {format!r}. Only 'pretty' and 'json' are available.")

    printer = PrettyScorePrinter(sink=sink or get_default_sink(StdoutSink))
    await printer.write_async(scores)


async def output_finding_report_async(
    report: FindingReport,
    *,
    format: OutputFormat = "markdown",  # noqa: A002
    sink: Sink | None = None,
) -> None:
    """
    Print a report of an Operation's findings in the specified format.

    Args:
        report (FindingReport): The findings to print.
        format (OutputFormat): Output format — "markdown", or "html" for an HTML fragment to place in a page or a
            rich-text field. Defaults to "markdown".
        sink (Sink | None): Output sink. Defaults to IPythonMarkdownSink in notebooks, StdoutSink otherwise, for
            "markdown", and to StdoutSink for "html".

    Raises:
        ValueError: If ``format`` is not "markdown" or "html".
    """
    if format not in ("markdown", "html"):
        raise ValueError(
            f"Unsupported format for finding reports: {format!r}. Only 'markdown' and 'html' are available."
        )
    if format == "html":
        await HtmlFindingReportPrinter(sink=sink or get_default_sink(StdoutSink)).write_async(report)
        return
    await MarkdownFindingReportPrinter(sink=sink or get_default_sink()).write_async(report)
