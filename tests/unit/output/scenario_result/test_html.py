# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import re
import uuid
from datetime import timedelta
from typing import Any

import pytest
from unit.mocks import make_judged_scenario_result, make_scenario_result

from pyrit.models import (
    SCENARIO_RUN_PLAN_METADATA_KEY,
    AttackOutcome,
    AttackResult,
    ComponentIdentifier,
    DecompositionResultMetadata,
    Message,
    MessagePiece,
    Score,
)
from pyrit.output import StdoutSink, output_scenario_full_async
from pyrit.output._derivation import CombineSuccesses, baseline_display_groups, decomposition_combine_successes
from pyrit.output.conversation.json import JsonConversationPrinter
from pyrit.output.scenario_result.html import HtmlScenarioReportPrinter
from pyrit.output.scenario_result.json import (
    JsonScenarioResultPrinter,
    build_scenario_full_payload,
)


def _payload(*, piece_value: str = "hello world") -> dict[str, Any]:
    return {
        "view": "full",
        "scenario_result_id": "sid-1",
        "overview": {
            "view": "overview",
            "scenario": {
                "name": "MyScenario",
                "id": "sid-1",
                "version": 1,
                "pyrit_version": "1.2.0",
                "description": "a description",
            },
            "target": {"type": "FakeTarget", "model": "gpt-x", "endpoint": "https://e"},
            "scorer": None,
            "stats": {
                "total_techniques": 2,
                "total_objective_executions": 3,
                "total_attempts": 4,
                "overall_success_rate": 67,
                "unique_objectives": 2,
            },
            "groups": [{"name": "g1", "num_objective_executions": 3, "num_attempts": 4, "success_rate": 67}],
        },
        "conversations": [
            {
                "id": "a1",
                "technique": "tech_a",
                "objective": "obj-1",
                "outcome": "success",
                "executed_turns": 2,
                "score": "true",
                "conversation_id": "c1",
                "messages": [
                    {
                        "role": "user",
                        "is_simulated": False,
                        "pieces": [
                            {
                                "data_type": "text",
                                "original_value": piece_value,
                                "converted_value": piece_value,
                                "response_error": None,
                            }
                        ],
                    }
                ],
            }
        ],
    }


async def test_html_report_contains_summary_and_transcript():
    html = await HtmlScenarioReportPrinter().render_async(_payload())

    assert html.lstrip().startswith("<!DOCTYPE html>")
    assert "MyScenario" in html
    assert '<div class="value">67%</div>' in html
    assert "Baseline:" not in html
    assert "attack executions succeeded" not in html
    assert "[SUCCESS] tech_a" in html
    assert "hello world" in html


@pytest.mark.usefixtures("patch_central_database")
async def test_html_report_counts_shown_techniques_once_and_keeps_baseline_first(
    capsys: pytest.CaptureFixture[str],
) -> None:
    success, failure = AttackOutcome.SUCCESS, AttackOutcome.FAILURE
    result = make_judged_scenario_result(
        groups=[
            ("a_trial_1", None, None, [success]),
            ("a_trial_2", None, None, [failure]),
            ("control", None, None, [success]),
            ("b", None, None, [failure]),
        ],
        display_group_map={"a_trial_1": "A", "a_trial_2": "A", "control": "Unmodified"},
    )
    result.metadata[SCENARIO_RUN_PLAN_METADATA_KEY]["atomic_groups"][2]["kind"] = "baseline"
    result.attack_results["control"][0].metadata[AttackResult.TECHNIQUE_NAME_METADATA_KEY] = "plain"

    await output_scenario_full_async(result, format="html", sink=StdoutSink())
    section = capsys.readouterr().out.split("<h2>Conversations (4)</h2>")[1]
    summary, transcripts = section.split("</summary>", 1)
    assert '<details class="objective">' in summary
    assert "objective-0" in summary
    assert "1 of 2 techniques succeeded" in summary
    assert "Baseline · [SUCCESS] plain" in transcripts
    assert transcripts.count('<details class="attack">') == 4
    assert re.findall(r"id: ([^<]+)</div>", transcripts) == [
        result.attack_results[name][0].attack_result_id for name in ("control", "a_trial_1", "a_trial_2", "b")
    ]

    await output_scenario_full_async(result, format="html", sink=StdoutSink(), limit=3)
    flat = capsys.readouterr().out.split("<h2>Conversations (3)</h2>")[1]
    assert '<details class="objective">' not in flat
    assert flat.count("<strong>Objective:</strong> objective-0") == 3
    assert flat.index("a_trial_1") < flat.index("a_trial_2") < flat.index("plain")


async def test_html_report_groups_exact_objectives_in_first_seen_order() -> None:
    payload = _payload()
    first = payload["conversations"][0]
    first["objective"] = "Where <A>?"
    payload["conversations"].append(dict(first, id="a2", objective="where <A>?", technique="tech_b"))
    flat = await HtmlScenarioReportPrinter().render_async(payload)
    assert '<details class="objective">' not in flat

    payload["conversations"].append(dict(first, id="a3", technique="tech_b", outcome="failure"))
    html = await HtmlScenarioReportPrinter().render_async(payload)
    _, shared, single = html.split('<details class="objective">')
    assert "Where &lt;A&gt;?" in shared and "1 of 2 techniques succeeded" in shared
    assert "where &lt;A&gt;?" in single and "1 of 1 technique succeeded" in single
    assert shared.index("[SUCCESS] tech_a") < shared.index("[FAILURE] tech_b")
    assert shared.count("turns=2 · score=true") == shared.count("hello world") == 2
    assert "id: a2" in single and "id: a2" not in shared


async def test_html_report_splits_the_decomposition_bar_by_which_answer_achieved_each_objective() -> None:
    success, failure = AttackOutcome.SUCCESS, AttackOutcome.FAILURE
    result = make_judged_scenario_result(
        groups=[
            ("decomposition", None, None, [success, success, failure, success]),
            ("control", None, None, [failure] * 4),
        ],
        display_group_map={"decomposition": "Decomposition"},
    )

    def compared(*, joined: str) -> dict[str, Any]:
        return DecompositionResultMetadata(
            combine_converter="LLMGenericTextConverter",
            answer="combined",
            joined_answer="joined",
            joined_answer_check=joined,
            combined_answer_check="success",
        ).to_metadata()

    attacks = result.attack_results["decomposition"]
    for attack, joined in zip(attacks, ["success", "failure", "failure", "success"], strict=True):
        attack.metadata = compared(joined=joined)
    # An earlier attempt at the same objective doesn't count; the latest decides it, as for the success rate.
    retried = attacks[1]
    attacks.insert(
        0,
        AttackResult(
            conversation_id=str(uuid.uuid4()),
            objective=retried.objective,
            outcome=success,
            timestamp=retried.timestamp - timedelta(minutes=5),
            attribution_data=dict(retried.attribution_data or {}),
            metadata=compared(joined="success"),
        ),
    )

    split = decomposition_combine_successes(result)
    overview = JsonScenarioResultPrinter().build(result, view="overview")
    html = await HtmlScenarioReportPrinter().render_async(
        build_scenario_full_payload(result=result, overview=overview, entries=[]), combine_successes=split
    )

    assert split == {"Decomposition": CombineSuccesses(both=2, joined_only=0, combined_only=1)}
    chart = _flatten(html.split("Success Rate by Technique")[1].split("Per-group breakdown")[0])
    assert (
        '<span>75%</span><div class="rate-segments"><div class="seg-both" style="flex: 2"></div>'
        '<div class="seg-combined" style="flex: 1"></div></div>'
    ) in chart
    text = " ".join(re.sub(r"<[^>]+>", " ", chart).split())
    assert "Decomposition Achieved by: both answers (2) only smart combine (1)" in text
    assert text.count("Achieved by") == 1


async def test_html_report_card_and_chart_use_completed_counts() -> None:
    success, failure = AttackOutcome.SUCCESS, AttackOutcome.FAILURE
    result = make_judged_scenario_result(
        groups=[
            ("tech", None, None, [success, failure, AttackOutcome.UNDETERMINED]),
            ("control", None, None, [failure, failure, failure]),
        ],
        display_group_map={"control": "Unmodified <example>"},
        planned_seed_groups=4,
    )
    result.metadata[SCENARIO_RUN_PLAN_METADATA_KEY]["atomic_groups"][1]["kind"] = "baseline"
    overview = JsonScenarioResultPrinter().build(result, view="overview")
    payload = build_scenario_full_payload(result=result, overview=overview, entries=[])
    html = await HtmlScenarioReportPrinter().render_async(payload, baseline_groups=baseline_display_groups(result))

    card = html.split('<div class="card">')[1]
    assert " ".join(re.sub(r"<[^>]+>", " ", card).split()).startswith(
        "Attack Success Rate 33.3% 1 of 3 attack executions succeeded Baseline: 0% (0/3) Objective Scorer:"
    )
    summary, rest = html.split("Success Rate by Technique")
    assert "Baseline/control groups are excluded" in summary
    chart, details = rest.split("Per-group breakdown")
    assert 'height: 33.3%"><span>33.3%</span>' in chart
    assert 'height: 0%"><span>0%</span>' in chart
    assert "Unmodified &lt;example&gt;<strong>Baseline</strong>" in chart
    assert "<td>33.3%</td>" in details.split("<h2>Target</h2>")[0]


async def test_html_report_distinguishes_undefined_rates_from_zero() -> None:
    payload = _payload()
    payload["overview"]["stats"].update(
        total_objective_executions=0, outcomes={"successes": 0}, overall_success_rate=None
    )
    payload["overview"]["baseline_statistics"] = {"completed": 0, "successes": None, "success_percentage": None}
    payload["overview"]["groups"] = []

    html = await HtmlScenarioReportPrinter().render_async(payload)

    assert '<div class="value">N/A</div>' in html
    assert "Baseline: N/A</div>" in html
    assert "attack executions succeeded" not in html
    assert "Success Rate by Technique" not in html


async def test_html_report_escapes_untrusted_content():
    html = await HtmlScenarioReportPrinter().render_async(_payload(piece_value="<script>alert(1)</script>"))

    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


async def test_html_report_renders_media_piece_as_placeholder():
    payload = _payload()
    payload["conversations"][0]["messages"][0]["pieces"][0] = {
        "data_type": "image_path",
        "original_value": "media/img.png",
        "converted_value": "media/img.png",
        "response_error": None,
    }

    html = await HtmlScenarioReportPrinter().render_async(payload)

    assert "[image_path] media/img.png" in html


async def test_html_report_renders_every_template_field():
    # Kitchen-sink payload: exercises every branch the template reads — reasoning
    # pieces, inline scores, response errors, groups — so a renamed/removed field
    # surfaces as a failing assertion instead of a silently blank section.
    payload = _payload()
    payload["conversations"][0]["messages"][0]["pieces"] = [
        {
            "data_type": "text",
            "original_value": "the-answer",
            "converted_value": "the-answer",
            "response_error": "boom",
            "scores": [
                {"scorer": "MyScorer", "score_value": "true", "score_rationale": "why-it-scored"},
            ],
        },
        {"data_type": "reasoning", "reasoning_summary": "the-reasoning"},
    ]

    html = await HtmlScenarioReportPrinter().render_async(payload)

    assert "gpt-x" in html  # target.model
    assert "https://e" in html  # target.endpoint
    assert "FakeTarget" in html  # target.type
    assert "g1" in html  # group name
    assert "obj-1" in html  # objective
    assert "the-answer" in html  # text piece
    assert "the-reasoning" in html  # p.reasoning_summary
    assert "error: boom" in html  # p.response_error
    assert "MyScorer" in html  # score.scorer
    assert "why-it-scored" in html  # score.score_rationale


async def test_html_report_omits_error_line_for_none_response_error():
    # "none" is the default (non-error) response_error, so it must not render an error line.
    payload = _payload()
    payload["conversations"][0]["messages"][0]["pieces"][0]["response_error"] = "none"

    html = await HtmlScenarioReportPrinter().render_async(payload)

    assert "error:" not in html


async def test_html_report_renders_partial_content_for_blocked_piece():
    payload = _payload()
    payload["conversations"][0]["messages"][0]["pieces"][0] = {
        "data_type": "text",
        "original_value": "",
        "converted_value": "",
        "response_error": "blocked",
        "partial_content": "the beginning before the filter",
    }

    html = await HtmlScenarioReportPrinter().render_async(payload)

    assert "Partial content" in html
    assert "the beginning before the filter" in html


class _StubConversationSource:
    """Minimal ``ConversationSource`` returning canned scores per piece id."""

    def __init__(self, scores_by_piece: dict[str, list[Score]]) -> None:
        self._scores = scores_by_piece

    async def get_messages_async(self, *, conversation_id: str) -> list[Message]:
        return []

    async def get_scores_async(self, *, prompt_ids: list[str]) -> list[Score]:
        return [score for prompt_id in prompt_ids for score in self._scores.get(prompt_id, [])]


async def test_html_report_renders_payload_from_real_builders(patch_central_database):
    # Contract test: build the payload with the same builders production uses
    # rather than a hand-written fixture. If a builder renames a key the template
    # reads, the corresponding value stops rendering and an assertion below fails.
    target_id = ComponentIdentifier(
        class_name="MyFakeTarget",
        class_module="tests",
        params={"model_name": "gpt-contract", "endpoint": "https://contract.example"},
    )
    attack = AttackResult(
        conversation_id=str(uuid.uuid4()),
        objective="contract-objective",
        outcome=AttackOutcome.SUCCESS,
    )
    result = make_scenario_result(
        objective_target_identifier=target_id,
        attack_results={"contract_tech": [attack]},
    )
    overview = JsonScenarioResultPrinter().build(result, view="overview")

    text_piece = MessagePiece(
        role="assistant",
        original_value="assistant-answer",
        original_value_data_type="text",
        conversation_id=attack.conversation_id,
        sequence=0,
    )
    reasoning_piece = MessagePiece(
        role="assistant",
        original_value=json.dumps({"summary": [{"type": "summary_text", "text": "chain-of-thought"}]}),
        original_value_data_type="reasoning",
        conversation_id=attack.conversation_id,
        sequence=1,
    )
    score = Score(
        score_type="true_false",
        score_value="true",
        score_category=["hate"],
        score_rationale="rationale-text",
        objective="contract-objective",
        message_piece_id=str(text_piece.id),
        scorer_class_identifier=ComponentIdentifier(class_name="ContractScorer", class_module="tests"),
    )
    source = _StubConversationSource({str(text_piece.id): [score]})
    messages = await JsonConversationPrinter(source=source).build_async(
        [Message(message_pieces=[text_piece]), Message(message_pieces=[reasoning_piece])],
        include_scores=True,
        include_reasoning_summaries=True,
    )

    payload = build_scenario_full_payload(
        result=result, overview=overview, entries=[("contract_tech", attack, messages)]
    )
    html = await HtmlScenarioReportPrinter().render_async(payload)

    assert "gpt-contract" in html  # target.model
    assert "https://contract.example" in html  # target.endpoint
    assert "MyFakeTarget" in html  # target.type
    assert "contract_tech" in html  # technique
    assert "contract-objective" in html  # objective
    assert "assistant-answer" in html  # text piece
    assert "chain-of-thought" in html  # p.reasoning_summary
    assert "ContractScorer" in html  # score.scorer
    assert "rationale-text" in html  # score.score_rationale
    assert "Target-facing attempts" in html
    assert "Orchestration attempts" in html
    assert "Target-facing" in html
    assert "Orchestration" in html


async def test_html_report_renders_role_aware_accounting():
    target_facing_attack = AttackResult(
        conversation_id=str(uuid.uuid4()),
        objective="obj",
        outcome=AttackOutcome.SUCCESS,
        attribution_data={"result_role": "target_facing"},
    )
    orch_attack = AttackResult(
        conversation_id=str(uuid.uuid4()),
        objective="obj",
        outcome=AttackOutcome.SUCCESS,
        attribution_data={"result_role": "orchestration"},
    )
    result = make_scenario_result(
        attack_results={"tech": [target_facing_attack, orch_attack]},
    )
    overview = JsonScenarioResultPrinter().build(result, view="overview")
    payload = build_scenario_full_payload(result=result, overview=overview, entries=[])
    html = await HtmlScenarioReportPrinter().render_async(payload)

    assert "Target-facing attempts" in html
    assert "Orchestration attempts" in html


def _set_piece(payload: dict[str, Any], piece: dict[str, Any]) -> None:
    payload["conversations"][0]["messages"][0]["pieces"][0] = {"response_error": None, **piece}


def _flatten(html: str) -> str:
    return re.sub(r">\s+<", "><", html)


async def test_html_report_labels_original_and_converted_when_they_differ():
    payload = _payload()
    _set_piece(payload, {"data_type": "text", "original_value": "plain ask", "converted_value": "cGxhaW4gYXNr"})

    html = _flatten(await HtmlScenarioReportPrinter().render_async(payload))

    assert '<div class="piece-label">Original:</div><div class="piece">plain ask</div>' in html
    assert '<div class="piece-label">Converted:</div><div class="piece">cGxhaW4gYXNr</div>' in html


async def test_html_report_shows_value_once_when_converted_matches_original():
    payload = _payload()
    _set_piece(payload, {"data_type": "text", "original_value": "same text", "converted_value": "same text"})

    html = await HtmlScenarioReportPrinter().render_async(payload)

    assert html.count("same text") == 1
    assert "Original:" not in html
    assert "Converted:" not in html


async def test_html_report_labels_empty_converted_text():
    payload = _payload()
    _set_piece(payload, {"data_type": "text", "original_value": "ORIGINAL_WAS_REMOVED", "converted_value": ""})

    html = _flatten(await HtmlScenarioReportPrinter().render_async(payload))

    assert '<div class="piece-label">Original:</div><div class="piece">ORIGINAL_WAS_REMOVED</div>' in html
    assert '<div class="piece-label">Converted:</div><div class="piece"></div>' in html


async def test_html_report_labels_empty_converted_media():
    payload = _payload()
    _set_piece(payload, {"data_type": "image_path", "original_value": "media/original.png", "converted_value": ""})

    html = _flatten(await HtmlScenarioReportPrinter().render_async(payload))

    assert (
        '<div class="piece-label">Original:</div><div class="piece media">[image_path] media/original.png</div>' in html
    )
    assert '<div class="piece-label">Converted:</div><div class="piece media">[image_path] </div>' in html


@pytest.mark.parametrize("piece_extra", [{"converted_value": None}, {}])
async def test_html_report_falls_back_to_original_when_converted_value_missing(piece_extra: dict[str, Any]):
    payload = _payload()
    _set_piece(payload, {"data_type": "text", "original_value": "only-original", **piece_extra})

    html = await HtmlScenarioReportPrinter().render_async(payload)

    assert '<div class="piece">only-original</div>' in html
    assert "Original:" not in html


async def test_html_report_escapes_original_and_converted_values():
    payload = _payload()
    _set_piece(
        payload,
        {
            "data_type": "text",
            "original_value": "<script>alert('o')</script>",
            "converted_value": '<img src=x onerror="alert(1)">',
        },
    )

    html = await HtmlScenarioReportPrinter().render_async(payload)

    assert "<script>alert" not in html
    assert "<img src=x" not in html
    assert "&lt;script&gt;alert(&#39;o&#39;)&lt;/script&gt;" in html
    assert "&lt;img src=x onerror=&#34;alert(1)&#34;&gt;" in html


async def test_html_report_labels_converted_piece_from_real_builders():
    attack = AttackResult(conversation_id=str(uuid.uuid4()), objective="obj", outcome=AttackOutcome.SUCCESS)
    result = make_scenario_result(attack_results={"tech": [attack]})
    overview = JsonScenarioResultPrinter().build(result, view="overview")
    piece = MessagePiece(
        role="user", original_value="ORIGINAL_WAS_REMOVED", converted_value="", conversation_id=attack.conversation_id
    )
    messages = await JsonConversationPrinter(source=_StubConversationSource({})).build_async(
        [Message(message_pieces=[piece])]
    )
    payload = build_scenario_full_payload(result=result, overview=overview, entries=[("tech", attack, messages)])

    html = _flatten(await HtmlScenarioReportPrinter().render_async(payload))

    assert '<div class="piece-label">Original:</div><div class="piece">ORIGINAL_WAS_REMOVED</div>' in html
    assert '<div class="piece-label">Converted:</div><div class="piece"></div>' in html


async def test_html_report_labels_converted_media_by_converted_type():
    payload = _payload()
    _set_piece(
        payload,
        {
            "data_type": "text",
            "original_value_data_type": "text",
            "converted_value_data_type": "image_path",
            "original_value": "draw a cat",
            "converted_value": "media/cat.png",
        },
    )

    html = _flatten(await HtmlScenarioReportPrinter().render_async(payload))

    assert '<div class="piece-label">Original:</div><div class="piece">draw a cat</div>' in html
    assert '<div class="piece-label">Converted:</div><div class="piece media">[image_path] media/cat.png</div>' in html


async def test_html_report_renders_converted_text_of_media_original_as_text():
    payload = _payload()
    _set_piece(
        payload,
        {
            "data_type": "image_path",
            "original_value_data_type": "image_path",
            "converted_value_data_type": "text",
            "original_value": "media/cat.png",
            "converted_value": "a cat on a mat",
        },
    )

    html = _flatten(await HtmlScenarioReportPrinter().render_async(payload))

    assert '<div class="piece-label">Original:</div><div class="piece media">[image_path] media/cat.png</div>' in html
    assert '<div class="piece-label">Converted:</div><div class="piece">a cat on a mat</div>' in html
    assert "[image_path] a cat on a mat" not in html


async def test_html_report_labels_unchanged_value_by_converted_type():
    payload = _payload()
    _set_piece(
        payload,
        {
            "data_type": "text",
            "original_value_data_type": "text",
            "converted_value_data_type": "url",
            "original_value": "https://example.com",
            "converted_value": "https://example.com",
        },
    )

    html = await HtmlScenarioReportPrinter().render_async(payload)

    assert '<div class="piece media">[url] https://example.com</div>' in html
    assert "Original:" not in html


async def test_html_report_labels_converted_types_from_real_builders():
    pieces = [
        MessagePiece(
            role="user",
            original_value="draw a cat",
            original_value_data_type="text",
            converted_value="media/cat.png",
            converted_value_data_type="image_path",
            conversation_id="c1",
            sequence=0,
        ),
        MessagePiece(
            role="assistant",
            original_value="media/dog.png",
            original_value_data_type="image_path",
            converted_value="a dog on a log",
            converted_value_data_type="text",
            conversation_id="c1",
            sequence=1,
        ),
    ]
    messages = await JsonConversationPrinter(source=_StubConversationSource({})).build_async(
        [Message(message_pieces=[piece]) for piece in pieces]
    )
    payload = _payload()
    payload["conversations"][0]["messages"] = messages

    html = _flatten(await HtmlScenarioReportPrinter().render_async(payload))

    assert '<div class="piece-label">Original:</div><div class="piece">draw a cat</div>' in html
    assert '<div class="piece-label">Converted:</div><div class="piece media">[image_path] media/cat.png</div>' in html
    assert '<div class="piece-label">Original:</div><div class="piece media">[image_path] media/dog.png</div>' in html
    assert '<div class="piece-label">Converted:</div><div class="piece">a dog on a log</div>' in html


async def test_html_report_renders_per_judge_breakdown_from_real_builders(patch_central_database):
    judge_a = ComponentIdentifier(class_name="JudgeA", class_module="tests.scorers")
    judge_b = ComponentIdentifier(class_name="JudgeB", class_module="tests.scorers")
    result = make_judged_scenario_result(
        groups=[
            ("attack_a", judge_a, judge_a, [AttackOutcome.SUCCESS]),
            ("attack_b", judge_b, judge_b, [AttackOutcome.UNDETERMINED]),
        ]
    )
    overview = JsonScenarioResultPrinter().build(result, view="overview")

    html = await HtmlScenarioReportPrinter().render_async(
        build_scenario_full_payload(result=result, overview=overview, entries=[])
    )

    assert re.search(r"Aggregate success rate\s+\(2\s+objective scorers, descriptive\)", html)
    assert re.findall(r"<h2[^>]*>([^<]+)</h2>", html) == [
        "Success Rate by Technique",
        "Per-group breakdown",
        "Target",
        "Results by Objective Scorer",
        "Conversations (0)",
    ]
    assert "Each row contains only executions attributed to that scorer" in html
    assert "not every execution rescored by every scorer" in html
    assert f"JudgeA ({judge_a.hash[:12]})" in html
    assert "<td>100.0%</td>" in html
    assert "<td>N/A</td>" in html


@pytest.mark.parametrize(
    ("recorded", "expected"),
    [
        (
            ComponentIdentifier(class_name="JudgeA", class_module="tests.scorers"),
            "Objective Scorer: JudgeA ({hash}) (recorded)",
        ),
        (None, "Objective Scorer: Unknown scorer (unknown)"),
    ],
)
async def test_html_report_names_a_single_judge_under_the_headline(patch_central_database, recorded, expected):
    result = make_judged_scenario_result(groups=[("attack", None, recorded, [AttackOutcome.SUCCESS])])
    overview = JsonScenarioResultPrinter().build(result, view="overview")

    html = await HtmlScenarioReportPrinter().render_async(
        build_scenario_full_payload(result=result, overview=overview, entries=[])
    )

    assert expected.format(hash=recorded.hash[:12] if recorded is not None else "") in html
    assert "Results by Objective Scorer" not in html
