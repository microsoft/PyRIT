# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.mocks import make_judged_scenario_result, make_scenario_result, make_sequential_attack_results

from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    ComponentIdentifier,
    DecompositionResultMetadata,
    DecompositionStepRecord,
    Message,
    MessagePiece,
    ScenarioResult,
    Score,
    ScorerSelectionReport,
)
from pyrit.output import (
    FileSink,
    IPythonMarkdownSink,
    Sink,
    StdoutSink,
    get_default_sink,
    output_attack_async,
    output_conversation_async,
    output_finding_report_async,
    output_scenario_async,
    output_scenario_attacks_async,
    output_scenario_conversations_async,
    output_scenario_full_async,
    output_scenario_suite_async,
    output_score_async,
    output_scorer_async,
    output_scorer_selection_report_async,
)
from pyrit.output.conversation.source import MemoryConversationSource
from pyrit.output.finding_report.html import HtmlFindingReportPrinter
from pyrit.output.finding_report.markdown import MarkdownFindingReportPrinter
from pyrit.output.finding_report.report import FindingReport, FindingReportEntry, FindingReportField
from pyrit.output.scenario_result.json import JsonScenarioResultMemoryPrinter
from pyrit.output.scorer_selection.pretty import PrettyScorerSelectionReportPrinter

# --- get_default_sink tests ---


def test_get_default_sink_no_default_returns_stdout_outside_notebook():
    sink = get_default_sink()
    assert isinstance(sink, StdoutSink)


def test_get_default_sink_explicit_default():
    sink = get_default_sink(IPythonMarkdownSink)
    assert isinstance(sink, IPythonMarkdownSink)


def test_get_default_sink_explicit_stdout():
    sink = get_default_sink(StdoutSink)
    assert isinstance(sink, StdoutSink)


@patch("pyrit.common.is_in_ipython_session", return_value=True)
def test_get_default_sink_auto_detects_notebook(_mock):
    sink = get_default_sink()
    assert isinstance(sink, IPythonMarkdownSink)


# --- output_attack_async tests ---


@patch("pyrit.output.helpers.PrettyAttackResultMemoryPrinter")
async def test_output_attack_async_pretty_default(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer
    result = MagicMock()

    await output_attack_async(result)

    mock_cls.assert_called_once()
    call_kwargs = mock_cls.call_args[1]
    assert isinstance(call_kwargs["sink"], StdoutSink)
    mock_printer.write_async.assert_called_once()


@patch("pyrit.output.helpers.MarkdownAttackResultMemoryPrinter")
async def test_output_attack_async_markdown_auto_detects_sink(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer
    result = MagicMock()

    await output_attack_async(result, format="markdown")

    mock_cls.assert_called_once()
    call_kwargs = mock_cls.call_args[1]
    # Outside a notebook, auto-detect falls back to StdoutSink
    assert isinstance(call_kwargs["sink"], StdoutSink)
    mock_printer.write_async.assert_called_once()


@patch("pyrit.output.helpers.JsonAttackResultMemoryPrinter")
async def test_output_attack_async_json(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer
    result = MagicMock()

    await output_attack_async(result, format="json")

    mock_cls.assert_called_once()
    call_kwargs = mock_cls.call_args[1]
    assert isinstance(call_kwargs["sink"], StdoutSink)
    mock_printer.write_async.assert_awaited_once()


@patch("pyrit.output.helpers.PrettyAttackResultMemoryPrinter")
async def test_output_attack_async_explicit_sink(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer
    result = MagicMock()
    custom_sink = StdoutSink()

    await output_attack_async(result, sink=custom_sink)

    call_kwargs = mock_cls.call_args[1]
    assert call_kwargs["sink"] is custom_sink


# --- output_scenario_async tests ---


@patch("pyrit.output.helpers.PrettyScenarioResultMemoryPrinter")
async def test_output_scenario_async_pretty(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer
    result = MagicMock()

    await output_scenario_async(result)

    mock_cls.assert_called_once()
    mock_printer.write_async.assert_called_once_with(result)


@patch("pyrit.output.helpers.PrettyScenarioResultMemoryPrinter")
async def test_output_scenario_async_forwards_sort_groups_by_success_rate(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer
    result = MagicMock()

    await output_scenario_async(result, sort_groups_by_success_rate=True)

    assert mock_cls.call_args.kwargs["sort_groups_by_success_rate"] is True
    mock_printer.write_async.assert_called_once_with(result)


@patch("pyrit.output.helpers.PrettyAttackResultMemoryPrinter")
async def test_output_attack_async_forwards_reasoning_summaries(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer
    result = MagicMock()

    await output_attack_async(result, include_reasoning_summaries=True)

    assert mock_printer.write_async.call_args.kwargs["include_reasoning_summaries"] is True


@pytest.mark.parametrize("fmt", ["html", "jsno"])
async def test_output_attack_async_rejects_unsupported_format_before_writing_async(fmt, tmp_path) -> None:
    path = tmp_path / "attack.md"
    path.write_text("existing report")

    with (
        patch("pyrit.output.helpers.PrettyAttackResultMemoryPrinter") as pretty_cls,
        patch("pyrit.output.helpers.MarkdownAttackResultMemoryPrinter") as markdown_cls,
        pytest.raises(ValueError, match="Unsupported format for attack results"),
    ):
        await output_attack_async(MagicMock(), format=fmt, sink=FileSink(path=path))

    pretty_cls.assert_not_called()
    markdown_cls.assert_not_called()
    assert path.read_text() == "existing report"


async def test_output_scenario_async_unsupported_format():
    with pytest.raises(ValueError, match="Unsupported format"):
        await output_scenario_async(AsyncMock(), format="html")


# --- output_scenario_suite_async tests ---


@patch("pyrit.output.helpers.PrettyScenarioSuiteResultMemoryPrinter")
async def test_output_scenario_suite_async_pretty(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer
    execution = MagicMock()

    await output_scenario_suite_async(execution)

    mock_cls.assert_called_once()
    mock_printer.write_async.assert_called_once_with(execution)


@pytest.mark.parametrize("fmt", ["html", "jsno"])
async def test_output_scenario_suite_async_rejects_unsupported_format(fmt):
    with (
        patch("pyrit.output.helpers.PrettyScenarioSuiteResultMemoryPrinter") as pretty_cls,
        patch("pyrit.output.helpers.JsonScenarioSuiteResultMemoryPrinter") as json_cls,
        pytest.raises(ValueError, match="Unsupported format for scenario suites"),
    ):
        await output_scenario_suite_async(MagicMock(), format=fmt)

    pretty_cls.assert_not_called()
    json_cls.assert_not_called()


# --- output_scorer_async tests ---


@patch("pyrit.output.helpers.PrettyScorerMemoryPrinter")
async def test_output_scorer_async_pretty(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer
    scorer_id = MagicMock()

    await output_scorer_async(scorer_identifier=scorer_id)

    mock_cls.assert_called_once()
    mock_printer.write_async.assert_called_once_with(scorer_identifier=scorer_id, harm_category=None)


@patch("pyrit.output.helpers.PrettyScorerMemoryPrinter")
async def test_output_scorer_async_with_harm_category(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer
    scorer_id = MagicMock()

    await output_scorer_async(scorer_identifier=scorer_id, harm_category="HATE_SPEECH")

    mock_printer.write_async.assert_called_once_with(scorer_identifier=scorer_id, harm_category="HATE_SPEECH")


async def test_output_scorer_async_unsupported_format():
    with pytest.raises(ValueError, match="Unsupported format"):
        await output_scorer_async(scorer_identifier=AsyncMock(), format="html")


# --- output_conversation_async tests ---


@patch("pyrit.output.helpers.PrettyConversationMemoryPrinter")
async def test_output_conversation_async_pretty_default(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer
    messages = [MagicMock()]

    await output_conversation_async(messages)

    mock_cls.assert_called_once()
    call_kwargs = mock_cls.call_args[1]
    assert isinstance(call_kwargs["sink"], StdoutSink)
    mock_printer.write_async.assert_called_once()


@patch("pyrit.output.helpers.PrettyConversationMemoryPrinter")
async def test_output_conversation_async_with_scores(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer
    messages = [MagicMock()]

    await output_conversation_async(messages, include_scores=True)

    mock_printer.write_async.assert_called_once_with(messages, include_scores=True, include_reasoning_summaries=False)


async def test_output_conversation_async_unsupported_format():
    with pytest.raises(ValueError, match="Unsupported format"):
        await output_conversation_async([AsyncMock()], format="markdown")


# --- output_score_async tests ---


@patch("pyrit.output.helpers.PrettyScorePrinter")
async def test_output_score_async_pretty_default(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer
    scores = [MagicMock()]

    await output_score_async(scores)

    mock_cls.assert_called_once()
    call_kwargs = mock_cls.call_args[1]
    assert isinstance(call_kwargs["sink"], StdoutSink)
    mock_printer.write_async.assert_called_once_with(scores)


@patch("pyrit.output.helpers.MarkdownScorePrinter")
async def test_output_score_async_markdown(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer

    await output_score_async([AsyncMock()], format="markdown")

    mock_cls.assert_called_once()
    mock_printer.write_async.assert_awaited_once()


@patch("pyrit.output.helpers.HtmlScorePrinter")
async def test_output_score_async_html(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer

    await output_score_async([AsyncMock()], format="html")

    mock_cls.assert_called_once()
    mock_printer.write_async.assert_awaited_once()


async def test_output_score_async_markdown_handles_unknown_score_type():
    from pyrit.models import Score

    sink = _RecordingSink()

    await output_score_async([Score(score_value="opaque", score_type="unknown")], format="markdown", sink=sink)

    assert len(sink.written) == 1
    assert "- **Score Type:** unknown" in sink.written[0]
    assert "- **Value:** **opaque**" in sink.written[0]


async def test_output_score_async_unsupported_format():
    with pytest.raises(ValueError, match="Unsupported format"):
        await output_score_async([AsyncMock()], format="csv")  # type: ignore[arg-type]


# --- output_finding_report_async tests ---

FINDING_REPORT = FindingReport(
    operation_name="Synthetic evaluation",
    findings=(
        FindingReportEntry(
            title="Synthetic finding",
            severity=FindingReportField(label="Severity", value="Low"),
            fields=(FindingReportField(label="Description", value="First line\nsecond line"),),
            evidence=(),
        ),
    ),
)


class _RecordingSink(Sink):
    def __init__(self) -> None:
        self.written: list[str] = []

    async def write_async(self, data: str) -> None:
        self.written.append(data)


async def test_output_finding_report_async_writes_markdown_to_the_sink():
    sink = _RecordingSink()

    await output_finding_report_async(FINDING_REPORT, sink=sink)

    assert sink.written == [await MarkdownFindingReportPrinter().render_async(FINDING_REPORT)]


async def test_output_finding_report_async_writes_html_to_the_sink():
    sink = _RecordingSink()

    await output_finding_report_async(FINDING_REPORT, format="html", sink=sink)

    assert sink.written == [await HtmlFindingReportPrinter().render_async(FINDING_REPORT)]


async def test_output_finding_report_async_prints_html_to_stdout_by_default(capsys):
    with patch("pyrit.common.is_in_ipython_session", return_value=True):
        await output_finding_report_async(FINDING_REPORT, format="html")

    assert capsys.readouterr().out.startswith("<h1>Findings - Synthetic evaluation</h1>")


async def test_output_finding_report_async_rejects_other_formats():
    with pytest.raises(ValueError, match="Unsupported format for finding reports: 'json'"):
        await output_finding_report_async(FINDING_REPORT, format="json")


async def test_output_scorer_selection_report_async_writes_pretty_to_the_sink():
    sink = _RecordingSink()

    await output_scorer_selection_report_async(ScorerSelectionReport(), format="pretty", sink=sink)

    assert sink.written == [await PrettyScorerSelectionReportPrinter().render_async(ScorerSelectionReport())]


async def test_output_scorer_selection_report_async_rejects_other_formats():
    with pytest.raises(ValueError, match="Unsupported format for scorer selection reports: 'json'"):
        await output_scorer_selection_report_async(ScorerSelectionReport(), format="json")


# --- json-branch tests (each routes to the Json* memory printer) ---


@patch("pyrit.output.helpers.JsonScenarioResultMemoryPrinter")
async def test_output_scenario_async_json(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer

    await output_scenario_async(MagicMock(), format="json")

    mock_cls.assert_called_once()
    assert isinstance(mock_cls.call_args[1]["sink"], StdoutSink)
    mock_printer.write_async.assert_awaited_once()


@patch("pyrit.output.helpers.MarkdownScenarioResultMemoryPrinter")
async def test_output_scenario_async_markdown(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer

    await output_scenario_async(MagicMock(), format="markdown", sort_groups_by_success_rate=True)

    mock_cls.assert_called_once()
    assert mock_cls.call_args.kwargs["sort_groups_by_success_rate"] is True
    mock_printer.write_async.assert_awaited_once()


@patch("pyrit.output.helpers.MarkdownScenarioResultMemoryPrinter")
async def test_output_scenario_attacks_async_markdown(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer

    result = MagicMock()
    await output_scenario_attacks_async(
        result, attack_result_ids=["id"], format="markdown", limit=5, outcome=AttackOutcome.FAILURE
    )

    mock_cls.assert_called_once()
    mock_printer.write_async.assert_awaited_once_with(
        result, view="attacks", attack_result_ids=["id"], limit=5, outcome=AttackOutcome.FAILURE
    )


@patch("pyrit.output.helpers.JsonScenarioResultMemoryPrinter")
async def test_output_scenario_attacks_async_json(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer

    await output_scenario_attacks_async(MagicMock(), format="json")

    mock_cls.assert_called_once()
    assert isinstance(mock_cls.call_args[1]["sink"], StdoutSink)
    mock_printer.write_async.assert_awaited_once()


@patch("pyrit.output.helpers.JsonScenarioSuiteResultMemoryPrinter")
async def test_output_scenario_suite_async_json(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer

    await output_scenario_suite_async(MagicMock(), format="json")

    mock_cls.assert_called_once()
    assert isinstance(mock_cls.call_args[1]["sink"], StdoutSink)
    mock_printer.write_async.assert_awaited_once()


@patch("pyrit.output.helpers.MarkdownScenarioSuiteResultMemoryPrinter")
async def test_output_scenario_suite_async_markdown(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer

    await output_scenario_suite_async(MagicMock(), format="markdown")

    mock_cls.assert_called_once()
    assert isinstance(mock_cls.call_args[1]["sink"], StdoutSink)
    mock_printer.write_async.assert_awaited_once()


@pytest.mark.parametrize("fmt", ["html", "jsno"])
async def test_output_scenario_attacks_async_rejects_unsupported_format_before_writing_async(fmt, tmp_path) -> None:
    path = tmp_path / "attacks.txt"
    path.write_text("existing report")

    with (
        patch("pyrit.output.helpers.PrettyScenarioResultMemoryPrinter") as pretty_cls,
        patch("pyrit.output.helpers.JsonScenarioResultMemoryPrinter") as json_cls,
        pytest.raises(ValueError, match="Unsupported format for scenario attacks"),
    ):
        await output_scenario_attacks_async(MagicMock(), format=fmt, sink=FileSink(path=path))

    pretty_cls.assert_not_called()
    json_cls.assert_not_called()
    assert path.read_text() == "existing report"


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("fmt", ["pretty", "json"])
@pytest.mark.parametrize("outcome", [None, *AttackOutcome])
async def test_output_scenario_attacks_async_filters_outcome_and_ids_before_limit(fmt, outcome, capsys):
    attacks = [
        AttackResult(conversation_id=str(uuid.uuid4()), objective=f"objective {index}", outcome=value)
        for index, value in enumerate(
            [
                AttackOutcome.SUCCESS,
                AttackOutcome.FAILURE,
                AttackOutcome.SUCCESS,
                AttackOutcome.ERROR,
                AttackOutcome.SUCCESS,
            ]
        )
    ]
    result = make_scenario_result(attack_results={"tech_a": attacks})
    matching = [attack for attack in attacks[1:] if outcome is None or attack.outcome == outcome]

    await output_scenario_attacks_async(
        result,
        attack_result_ids=[attack.attack_result_id for attack in reversed(attacks[1:])],
        limit=1,
        outcome=outcome,
        format=fmt,
    )

    output = capsys.readouterr().out
    expected = matching[:1]
    if fmt == "json":
        document = json.loads(output)
        assert [entry["id"] for entry in document["attacks"]] == [attack.attack_result_id for attack in expected]
        assert document["total"] == len(matching)
        assert document["shown"] == len(expected)
    else:
        for attack in attacks:
            assert (attack.attack_result_id in output) == (attack in expected)
        if not matching:
            assert "No attack results." in output
        elif len(matching) > 1:
            assert f"Showing 1 of {len(matching)} attacks." in output


@patch("pyrit.output.scorer.json.JsonScorerMemoryPrinter")
async def test_output_scorer_async_json(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer

    await output_scorer_async(scorer_identifier=MagicMock(), format="json")

    mock_cls.assert_called_once()
    mock_printer.write_async.assert_awaited_once()


@patch("pyrit.output.scorer.markdown.MarkdownScorerMemoryPrinter")
async def test_output_scorer_async_markdown(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer

    scorer_identifier = MagicMock()
    sink = MagicMock()

    await output_scorer_async(
        scorer_identifier=scorer_identifier, harm_category="HATE_SPEECH", format="markdown", sink=sink
    )

    mock_cls.assert_called_once_with(sink=sink)
    mock_printer.write_async.assert_awaited_once_with(scorer_identifier=scorer_identifier, harm_category="HATE_SPEECH")


@patch("pyrit.common.is_in_ipython_session", return_value=True)
@patch("pyrit.output.scorer.markdown.MarkdownScorerMemoryPrinter")
async def test_output_scorer_async_markdown_renders_in_notebooks_by_default(mock_cls, _mock_ipython):
    mock_cls.return_value.write_async = AsyncMock()

    await output_scorer_async(scorer_identifier=MagicMock(), format="markdown")

    assert isinstance(mock_cls.call_args.kwargs["sink"], IPythonMarkdownSink)


@patch("pyrit.output.helpers.JsonConversationMemoryPrinter")
async def test_output_conversation_async_json(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer

    await output_conversation_async([MagicMock()], format="json")

    mock_cls.assert_called_once()
    mock_printer.write_async.assert_awaited_once()


@patch("pyrit.output.helpers.HtmlConversationMemoryPrinter")
async def test_output_conversation_async_html(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer

    await output_conversation_async([MagicMock()], format="html")

    mock_cls.assert_called_once()
    mock_printer.write_async.assert_awaited_once()


@patch("pyrit.output.score.json.JsonScorePrinter")
async def test_output_score_async_json(mock_cls):
    mock_printer = MagicMock()
    mock_printer.write_async = AsyncMock()
    mock_cls.return_value = mock_printer

    await output_score_async([MagicMock()], format="json")

    mock_cls.assert_called_once()
    mock_printer.write_async.assert_awaited_once()


# --- scenario conversations / full report helpers (memory-backed) ---

OBJECTIVE_SCORER = ComponentIdentifier(class_name="ObjectiveScorer", class_module="tests")
REFUSAL_SCORER = ComponentIdentifier(class_name="RefusalScorer", class_module="tests")


async def _seed_attack_async(memory: MemoryInterface, *, objective: str, response: str) -> AttackResult:
    conversation_id = str(uuid.uuid4())
    user_piece = MessagePiece(role="user", original_value=objective, conversation_id=conversation_id)
    assistant_piece = MessagePiece(role="assistant", original_value=response, conversation_id=conversation_id)
    await memory.add_message_to_memory_async(request=Message(message_pieces=[user_piece]))
    await memory.add_message_to_memory_async(request=Message(message_pieces=[assistant_piece]))
    # The auxiliary score is stored first so selection can't rely on list order.
    await memory.add_scores_to_memory_async(
        scores=[
            Score(
                score_type="true_false",
                score_value="true",
                score_rationale="auxiliary: refused",
                message_piece_id=assistant_piece.id,
                scorer_class_identifier=REFUSAL_SCORER,
            ),
            Score(
                score_type="true_false",
                score_value="false",
                score_rationale="objective: not achieved",
                message_piece_id=assistant_piece.id,
                scorer_class_identifier=OBJECTIVE_SCORER,
            ),
        ]
    )
    return AttackResult(conversation_id=conversation_id, objective=objective, outcome=AttackOutcome.FAILURE)


@pytest.fixture
async def seeded_attacks(sqlite_instance) -> dict[str, list[AttackResult]]:
    return {
        "tech_a": [
            await _seed_attack_async(sqlite_instance, objective="objective one", response="response one"),
            await _seed_attack_async(sqlite_instance, objective="objective two", response="response two"),
        ],
        "tech_b": [
            await _seed_attack_async(sqlite_instance, objective="objective <b>three</b>", response="response three")
        ],
    }


@pytest.fixture
def scenario_result(seeded_attacks) -> ScenarioResult:
    return make_scenario_result(attack_results=seeded_attacks, objective_scorer_identifier=OBJECTIVE_SCORER)


def _all_attacks(result: ScenarioResult) -> list[AttackResult]:
    return [attack for attacks in result.attack_results.values() for attack in attacks]


def _piece_scores(conversation: dict) -> list[list[tuple[str, str]]]:
    return [
        [(score["scorer"], score["score_value"]) for score in piece.get("scores", [])]
        for message in conversation["messages"]
        for piece in message["pieces"]
    ]


@pytest.mark.parametrize("fmt", ["pretty", "markdown", "html"])
async def test_output_scenario_conversations_async_rejects_non_json_format(fmt):
    with pytest.raises(ValueError, match="Unsupported format for scenario conversations"):
        await output_scenario_conversations_async(MagicMock(), format=fmt)


@pytest.mark.parametrize("fmt", ["pretty", "markdown"])
async def test_output_scenario_full_async_rejects_unsupported_format(fmt):
    with pytest.raises(ValueError, match="Unsupported format for full scenario report"):
        await output_scenario_full_async(MagicMock(), format=fmt)


async def test_output_scenario_full_async_html_requires_sink():
    with pytest.raises(ValueError, match="requires an explicit sink"):
        await output_scenario_full_async(MagicMock(), format="html")


@pytest.mark.parametrize("helper", [output_scenario_conversations_async, output_scenario_full_async])
async def test_scenario_report_helpers_reject_negative_limit(helper):
    with pytest.raises(ValueError, match="limit must be zero or greater"):
        await helper(make_scenario_result(attack_results={}), limit=-1)


@pytest.mark.parametrize("helper", [output_scenario_conversations_async, output_scenario_full_async])
@pytest.mark.parametrize("selection", [{"limit": 0}, {"attack_result_ids": []}], ids=["zero-limit", "empty-ids"])
async def test_scenario_report_helpers_with_nothing_selected_skip_memory(helper, capsys, selection):
    attacks = {"tech_a": [AttackResult(conversation_id="conv-1", objective="objective")]}

    with patch.object(CentralMemory, "get_memory_instance") as get_memory_instance:
        await helper(make_scenario_result(attack_results=attacks), **selection)

    get_memory_instance.assert_not_called()
    assert json.loads(capsys.readouterr().out)["conversations"] == []


@pytest.mark.usefixtures("patch_central_database")
async def test_output_scenario_conversations_async_reads_memory_and_keeps_objective_score(scenario_result, capsys):
    await output_scenario_conversations_async(scenario_result)

    document = json.loads(capsys.readouterr().out)
    assert document["view"] == "conversations"
    assert document["scenario_result_id"] == str(scenario_result.id)
    conversations = document["conversations"]
    assert [entry["id"] for entry in conversations] == [a.attack_result_id for a in _all_attacks(scenario_result)]
    assert [entry["technique"] for entry in conversations] == ["tech_a", "tech_a", "tech_b"]
    first_messages = conversations[0]["messages"]
    assert [message["role"] for message in first_messages] == ["user", "assistant"]
    assert first_messages[1]["pieces"][0]["original_value"] == "response one"
    for entry in conversations:
        assert _piece_scores(entry) == [[], [("ObjectiveScorer", "false")]]


@pytest.mark.usefixtures("patch_central_database")
async def test_output_scenario_conversations_async_filters_ids_before_limit(scenario_result, tmp_path):
    _, second, third = _all_attacks(scenario_result)
    path = tmp_path / "conversations.json"

    with patch.object(
        MemoryConversationSource, "get_messages_async", autospec=True, return_value=[]
    ) as get_messages_async:
        await output_scenario_conversations_async(
            scenario_result,
            attack_result_ids=[third.attack_result_id, second.attack_result_id],
            limit=1,
            sink=FileSink(path=path),
        )

    document = json.loads(path.read_text(encoding="utf-8"))
    assert [entry["id"] for entry in document["conversations"]] == [second.attack_result_id]
    assert [call.kwargs["conversation_id"] for call in get_messages_async.call_args_list] == [second.conversation_id]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("helper", "fmt"),
    [
        (output_scenario_conversations_async, "json"),
        (output_scenario_full_async, "json"),
        (output_scenario_full_async, "html"),
    ],
)
@pytest.mark.parametrize("outcome", [None, *AttackOutcome])
async def test_scenario_report_helpers_filter_outcome_before_reading_conversations(
    helper, fmt, outcome, scenario_result, tmp_path
):
    first, second, third = _all_attacks(scenario_result)
    first.outcome = third.outcome = AttackOutcome.SUCCESS
    expected = [attack for attack in (second, third) if outcome is None or attack.outcome == outcome][:1]
    overview = JsonScenarioResultMemoryPrinter().build(scenario_result)
    path = tmp_path / f"report.{fmt}"

    with patch.object(
        MemoryConversationSource, "get_messages_async", autospec=True, return_value=[]
    ) as get_messages_async:
        await helper(
            scenario_result,
            attack_result_ids=[third.attack_result_id, second.attack_result_id],
            limit=1,
            outcome=outcome,
            format=fmt,
            sink=FileSink(path=path),
        )

    output = path.read_text(encoding="utf-8")
    if fmt == "json":
        document = json.loads(output)
        assert [entry["id"] for entry in document["conversations"]] == [attack.attack_result_id for attack in expected]
        if helper is output_scenario_full_async:
            assert document["overview"] == overview
    else:
        for attack in (first, second, third):
            assert (attack.attack_result_id in output) == (attack in expected)
        assert f"Conversations ({len(expected)})" in output
    assert [call.kwargs["conversation_id"] for call in get_messages_async.call_args_list] == [
        attack.conversation_id for attack in expected
    ]


@pytest.mark.usefixtures("patch_central_database")
async def test_output_scenario_conversations_async_includes_every_attack_by_default(capsys):
    attacks = [AttackResult(conversation_id=str(uuid.uuid4()), objective=f"objective {i}") for i in range(6)]

    await output_scenario_conversations_async(make_scenario_result(attack_results={"tech_a": attacks}))

    conversations = json.loads(capsys.readouterr().out)["conversations"]
    assert [entry["id"] for entry in conversations] == [attack.attack_result_id for attack in attacks]
    assert all(entry["messages"] == [] for entry in conversations)


def _adaptive_result_with_envelope() -> tuple[ScenarioResult, AttackResult, list[AttackResult]]:
    envelope, children = make_sequential_attack_results(
        atomic_attack_name="adaptive::abc",
        envelope_outcome=AttackOutcome.SUCCESS,
        child_outcomes=[AttackOutcome.FAILURE, AttackOutcome.SUCCESS],
    )
    return make_scenario_result(attack_results={"adaptive::abc": [*children, envelope]}), envelope, children


@pytest.mark.usefixtures("patch_central_database")
async def test_output_scenario_conversations_async_leaves_out_orchestration_envelope(capsys):
    result, _, children = _adaptive_result_with_envelope()

    await output_scenario_conversations_async(result)

    conversations = json.loads(capsys.readouterr().out)["conversations"]
    assert [entry["id"] for entry in conversations] == [child.attack_result_id for child in children]


@pytest.mark.usefixtures("patch_central_database")
async def test_output_scenario_conversations_async_shows_requested_orchestration_envelope_without_messages(capsys):
    result, envelope, _ = _adaptive_result_with_envelope()

    await output_scenario_conversations_async(result, attack_result_ids=[envelope.attack_result_id])

    [entry] = json.loads(capsys.readouterr().out)["conversations"]
    assert entry["id"] == envelope.attack_result_id
    assert entry["conversation_id"] == ""
    assert entry["messages"] == []


async def test_output_scenario_conversations_async_scores_duplicated_conversation(
    sqlite_instance, patch_central_database, capsys
):
    original = await _seed_attack_async(sqlite_instance, objective="objective one", response="response one")
    duplicate = AttackResult(
        conversation_id=await sqlite_instance.duplicate_conversation_async(conversation_id=original.conversation_id),
        objective="objective one",
    )
    result = make_scenario_result(attack_results={"tech_a": [duplicate]}, objective_scorer_identifier=OBJECTIVE_SCORER)

    await output_scenario_conversations_async(result)

    conversation = json.loads(capsys.readouterr().out)["conversations"][0]
    assert _piece_scores(conversation) == [[], [("ObjectiveScorer", "false")]]


@pytest.mark.usefixtures("patch_central_database")
async def test_output_scenario_conversations_async_keeps_the_score_of_each_attacks_recorded_judge(
    seeded_attacks, capsys
):
    # A scorer-pool run has no single objective scorer; each attack records the judge it used.
    result = make_scenario_result(attack_results=seeded_attacks, objective_scorer_identifier=None)
    attack_identity = ComponentIdentifier(
        class_name="PromptSendingAttack", class_module="tests", children={"objective_scorer": REFUSAL_SCORER}
    )

    with patch.object(AttackResult, "get_attack_strategy_identifier", return_value=attack_identity):
        await output_scenario_conversations_async(result)

    for entry in json.loads(capsys.readouterr().out)["conversations"]:
        assert _piece_scores(entry) == [[], [("RefusalScorer", "true")]]


@pytest.mark.usefixtures("patch_central_database")
async def test_output_scenario_conversations_async_without_objective_scorer_omits_scores(seeded_attacks, capsys):
    result = make_scenario_result(attack_results=seeded_attacks, objective_scorer_identifier=None)

    await output_scenario_conversations_async(result)

    for entry in json.loads(capsys.readouterr().out)["conversations"]:
        assert _piece_scores(entry) == [[], []]


async def test_output_conversation_async_json_still_shows_every_score(sqlite_instance, patch_central_database, capsys):
    attack = await _seed_attack_async(sqlite_instance, objective="objective one", response="response one")
    messages = list(await sqlite_instance.get_conversation_messages_async(conversation_id=attack.conversation_id))

    await output_conversation_async(messages, format="json", include_scores=True)

    assistant_piece = json.loads(capsys.readouterr().out)[1]["pieces"][0]
    assert sorted(score["scorer"] for score in assistant_piece["scores"]) == ["ObjectiveScorer", "RefusalScorer"]


@pytest.mark.usefixtures("patch_central_database")
async def test_output_scenario_full_async_json_keeps_whole_scenario_overview(scenario_result, capsys):
    expected_overview = JsonScenarioResultMemoryPrinter().build(scenario_result, view="overview")

    await output_scenario_full_async(scenario_result, limit=1)

    document = json.loads(capsys.readouterr().out)
    assert document["view"] == "full"
    assert document["overview"] == expected_overview
    assert len(document["conversations"]) == 1
    assert _piece_scores(document["conversations"][0]) == [[], [("ObjectiveScorer", "false")]]


@pytest.mark.usefixtures("patch_central_database")
async def test_output_scenario_full_async_html_writes_report(scenario_result, tmp_path, capsys):
    path = tmp_path / "report.html"

    await output_scenario_full_async(scenario_result, format="html", sink=FileSink(path=path))

    html = path.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>")
    assert "response three" in html
    assert "objective: not achieved" in html
    assert "auxiliary: refused" not in html
    assert capsys.readouterr().out == ""


@pytest.mark.usefixtures("patch_central_database")
async def test_output_scenario_full_async_keeps_each_linked_step_at_its_recorded_position(sqlite_instance, capsys):
    steps = [
        await _seed_attack_async(sqlite_instance, objective="step <one>", response="reply one"),
        await _seed_attack_async(sqlite_instance, objective="step two", response="reply two"),
    ]
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=steps)
    decomposition = AttackResult(
        conversation_id="",
        objective="root objective",
        outcome=AttackOutcome.SUCCESS,
        metadata=DecompositionResultMetadata(
            steps=(
                DecompositionStepRecord(result_id=steps[1].attack_result_id, status="answered"),
                DecompositionStepRecord(result_id=None, status="no_reply"),
                DecompositionStepRecord(result_id=steps[0].attack_result_id, status="answered"),
            ),
        ).to_metadata(),
    )
    result = make_scenario_result(attack_results={"decomposition": [decomposition]})

    await output_scenario_full_async(result)

    conversation = json.loads(capsys.readouterr().out)["conversations"][0]
    assert [
        (
            step["index"],
            step["status"],
            step["attack_result_id"],
            step["conversation"]["objective"] if step["conversation"] else None,
        )
        for step in conversation["steps"]
    ] == [
        (1, "answered", steps[1].attack_result_id, "step two"),
        (2, "no_reply", None, None),
        (3, "answered", steps[0].attack_result_id, "step <one>"),
    ]
    # Steps record no objective scorer, so none of their stored scores is shown.
    assert [_piece_scores(step["conversation"]) for step in conversation["steps"] if step["conversation"]] == [
        [[], []],
        [[], []],
    ]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        (
            DecompositionResultMetadata(
                combine_converter="LLMGenericTextConverter",
                answer="combined <answer>",
                joined_answer="reply two\n\nreply one",
                joined_answer_check="failure",
                combined_answer_check="success",
            ),
            [
                {"label": "Smart combine", "text": "combined <answer>", "verdict": "success"},
                {"label": "Word-for-word join", "text": "reply two\n\nreply one", "verdict": "failure"},
            ],
        ),
        (
            DecompositionResultMetadata(answer="reply two\n\nreply one"),
            [{"label": "Word-for-word join", "text": "reply two\n\nreply one", "verdict": None}],
        ),
    ],
    ids=["compared_with_join", "join_only"],
)
async def test_output_scenario_full_async_lists_the_deciding_answer_first(metadata, expected, capsys):
    decomposition = AttackResult(
        conversation_id="", objective="root objective", outcome=AttackOutcome.SUCCESS, metadata=metadata.to_metadata()
    )

    await output_scenario_full_async(make_scenario_result(attack_results={"decomposition": [decomposition]}))

    assert json.loads(capsys.readouterr().out)["conversations"][0]["answers"] == expected


@pytest.mark.usefixtures("patch_central_database")
async def test_output_scenario_full_async_follows_links_of_errored_and_nested_compound_attacks(sqlite_instance, capsys):
    leaf = await _seed_attack_async(sqlite_instance, objective="leaf <step>", response="leaf reply")
    inner = AttackResult(
        conversation_id="",
        objective="inner",
        outcome=AttackOutcome.SUCCESS,
        metadata={"child_attack_result_ids": [leaf.attack_result_id]},
    )
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[leaf, inner])
    # An errored compound attack gets a conversation ID of its own but keeps its links.
    outer = AttackResult(
        conversation_id=str(uuid.uuid4()),
        objective="outer",
        outcome=AttackOutcome.ERROR,
        metadata={"child_attack_result_ids": [inner.attack_result_id]},
    )

    await output_scenario_full_async(make_scenario_result(attack_results={"sequence": [outer]}))

    conversation = json.loads(capsys.readouterr().out)["conversations"][0]
    (inner_step,) = conversation["steps"]
    (leaf_step,) = inner_step["conversation"]["steps"]
    assert (inner_step["conversation"]["objective"], leaf_step["conversation"]["objective"]) == ("inner", "leaf <step>")
    assert leaf_step["conversation"]["messages"][1]["pieces"][0]["original_value"] == "leaf reply"


@pytest.mark.usefixtures("patch_central_database")
async def test_output_scenario_full_async_raises_when_a_linked_step_result_is_not_stored(sqlite_instance):
    sequence = AttackResult(
        conversation_id="",
        objective="objective",
        outcome=AttackOutcome.SUCCESS,
        metadata={"child_attack_result_ids": ["never-stored"]},
    )

    with pytest.raises(ValueError, match="links step results that aren't stored: never-stored"):
        await output_scenario_full_async(make_scenario_result(attack_results={"sequence": [sequence]}))


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "select",
    [
        lambda result: {"outcome": AttackOutcome.FAILURE},
        lambda result: {"limit": 1},
        lambda result: {"attack_result_ids": [result.attack_results["b"][0].attack_result_id]},
    ],
    ids=["outcome", "limit", "attack_result_ids"],
)
async def test_output_scenario_full_async_tallies_objectives_whatever_the_filters_show(select, capsys):
    success, failure = AttackOutcome.SUCCESS, AttackOutcome.FAILURE
    result = make_judged_scenario_result(
        groups=[("a", None, None, [success, failure]), ("b", None, None, [failure, failure])]
    )

    await output_scenario_full_async(result, **select(result))

    objectives = json.loads(capsys.readouterr().out)["overview"]["objectives"]
    assert [(objective["techniques"], objective["measured"], objective["succeeded"]) for objective in objectives] == [
        (2, 2, 1),
        (2, 2, 0),
    ]
