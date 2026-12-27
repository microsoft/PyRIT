# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import re
import uuid
from html import unescape
from typing import Any

import pytest
from unit.mocks import make_judged_scenario_result, make_scenario_result

from pyrit.models import (
    AttackOutcome,
    AttackResult,
    ComponentIdentifier,
    Message,
    MessagePiece,
    Score,
)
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


def _text(html: str) -> str:
    """The report's visible text, so tests don't depend on markup or styling."""
    return unescape(" ".join(re.sub(r"<[^>]+>", " ", html).split()))


def _conversation(conversation_id: str, *, seed_group_id: str | None = None, **fields: Any) -> dict[str, Any]:
    return {
        "id": conversation_id,
        "technique": f"tech_{conversation_id}",
        "objective": f"objective of {conversation_id}",
        "outcome": "success",
        "executed_turns": 1,
        "score": None,
        "conversation_id": f"conv-{conversation_id}",
        "messages": [],
        "seed_group_id": seed_group_id,
        "is_baseline": False,
        **fields,
    }


def _objective(seed_group_id: str, **counts: int) -> dict[str, Any]:
    return {
        "seed_group_id": seed_group_id,
        "objective": f"objective {seed_group_id}",
        "techniques": 2,
        "measured": 2,
        "succeeded": 1,
        "unfinished": 0,
        **counts,
    }


async def test_html_report_contains_summary_and_transcript():
    html = await HtmlScenarioReportPrinter().render_async(_payload())

    text = _text(html)
    assert html.lstrip().startswith("<!DOCTYPE html>")
    assert "MyScenario" in text
    assert "Attack Success Rate 67%" in text
    assert "Baseline:" not in text
    assert "[SUCCESS] tech_a" in text
    assert "hello world" in text


async def test_html_report_card_and_chart_show_the_analytics_rates(patch_central_database) -> None:
    success, failure = AttackOutcome.SUCCESS, AttackOutcome.FAILURE
    result = make_judged_scenario_result(
        groups=[
            ("tech", None, None, [success, failure, AttackOutcome.UNDETERMINED]),
            ("control", None, None, [failure, failure, failure]),
        ],
        display_group_map={"control": "Unmodified <example>"},
        planned_seed_groups=4,
        baseline_groups={"control"},
    )
    overview = JsonScenarioResultPrinter().build(result, view="overview")

    html = await HtmlScenarioReportPrinter().render_async(
        build_scenario_full_payload(result=result, overview=overview, entries=[])
    )

    summary, rest = _text(html).split("Success Rate by Group")
    chart, details = rest.split("Per-group breakdown")
    assert (
        "Attack Success Rate 33% 1 of 3 objective executions succeeded Baseline: 0% (0/3) Objective Scorer:" in summary
    )
    assert "Baseline/control groups are excluded" in summary
    assert "33% tech 0% Unmodified <example> Baseline" in chart
    assert "tech 3 3 0 0 33%" in details


async def test_html_report_shows_no_rate_for_a_group_without_objective_executions() -> None:
    payload = _payload()
    payload["overview"]["groups"] = [
        {"name": "g0", "num_objective_executions": 0, "num_attempts": 1, "success_rate": 0}
    ]

    html = await HtmlScenarioReportPrinter().render_async(payload)

    _, rest = _text(html).split("Success Rate by Group")
    chart, details = rest.split("Per-group breakdown")
    assert chart.strip().endswith("N/A g0")
    assert "g0 0 1 — — N/A" in details


async def test_html_report_distinguishes_undefined_rates_from_zero() -> None:
    payload = _payload()
    payload["overview"]["stats"].update(
        total_objective_executions=0, outcomes={"successes": 0}, overall_success_rate=None
    )
    payload["overview"]["baseline_statistics"] = {"completed": 0, "successes": None, "success_percentage": None}
    payload["overview"]["groups"] = []

    text = _text(await HtmlScenarioReportPrinter().render_async(payload))

    assert "Attack Success Rate N/A Baseline: N/A" in text
    assert "objective executions succeeded" not in text
    assert "Success Rate by Group" not in text


async def test_html_report_shows_the_answer_comparison_under_its_group() -> None:
    payload = _payload()
    payload["overview"]["groups"] = [
        {
            "name": "Decomposition",
            "num_objective_executions": 4,
            "num_attempts": 4,
            "success_rate": 50,
            "answer_comparison": {
                "compared": 4,
                "word_for_word_successes": 2,
                "smart_combine_successes": 2,
                "both_successes": 1,
                "best_of_successes": 3,
                "word_for_word_percentage": 50,
                "smart_combine_percentage": 50,
                "best_of_percentage": 75,
            },
        },
        {"name": "Plain", "num_objective_executions": 1, "num_attempts": 1, "success_rate": 100},
    ]

    text = _text(await HtmlScenarioReportPrinter().render_async(payload))

    assert (
        "Decomposition Answers compared on 4 objective executions: Smart combine (decides): 50% (2) "
        "Word-for-word: 50% (2) Either answer succeeded: 75% (3)"
    ) in text
    assert "Both answers (1) Smart combine only (1) Word-for-word only (1)" in text
    assert text.count("Answers compared") == 1


async def test_html_report_groups_conversations_by_objective_with_baselines_first(patch_central_database) -> None:
    success, failure = AttackOutcome.SUCCESS, AttackOutcome.FAILURE
    result = make_judged_scenario_result(
        groups=[
            ("a_trial_1", None, None, [success]),
            ("a_trial_2", None, None, [failure]),
            ("control", None, None, [success]),
            ("b", None, None, [failure]),
        ],
        baseline_groups={"control"},
    )
    result.attack_results["control"][0].metadata[AttackResult.TECHNIQUE_NAME_METADATA_KEY] = "plain"
    entries = [(name, attack, []) for name, attacks in result.attack_results.items() for attack in attacks]
    overview = JsonScenarioResultPrinter().build(result, view="overview")

    html = await HtmlScenarioReportPrinter().render_async(
        build_scenario_full_payload(result=result, overview=overview, entries=entries)
    )

    section = _text(html).split("Conversations (4)")[1].strip()
    assert section.startswith("objective-0 1 of 3 techniques succeeded Baseline · [SUCCESS] plain")
    assert re.findall(r"id: (\S+)", section) == [
        result.attack_results[name][0].attack_result_id for name in ("control", "a_trial_1", "a_trial_2", "b")
    ]
    assert "Objective: objective-0" not in section


async def test_html_report_lists_conversations_flat_when_no_objective_ran_several_techniques() -> None:
    payload = _payload()
    payload["overview"]["objectives"] = [_objective("s1", techniques=1, measured=1), _objective("s2", techniques=1)]
    payload["conversations"] = [_conversation("c1", seed_group_id="s1"), _conversation("c2", seed_group_id="s2")]

    text = _text(await HtmlScenarioReportPrinter().render_async(payload))

    assert "technique succeeded" not in text
    assert text.index("Objective: objective of c1") < text.index("Objective: objective of c2")


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ({"measured": 2, "succeeded": 1}, "1 of 2 techniques succeeded"),
        ({"measured": 1, "succeeded": 1, "unfinished": 1}, "1 of 1 technique succeeded · 1 unfinished"),
        ({"measured": 0, "succeeded": 0, "unfinished": 2}, "No technique has a measured verdict yet · 2 unfinished"),
    ],
    ids=["measured", "partly_unfinished", "all_unfinished"],
)
async def test_html_report_heads_each_objective_with_its_payload_verdicts(counts: dict[str, int], expected: str):
    payload = _payload()
    payload["overview"]["objectives"] = [_objective("s1", **counts)]
    # Only one of the objective's techniques is shown; the header still reads the payload's verdicts.
    payload["conversations"] = [_conversation("c1", seed_group_id="s1")]

    text = _text(await HtmlScenarioReportPrinter().render_async(payload))

    assert f"objective s1 {expected} [SUCCESS] tech_c1" in text


async def test_html_report_lists_conversations_without_a_matching_objective_after_the_sections() -> None:
    payload = _payload()
    payload["overview"]["objectives"] = [_objective("s1")]
    payload["conversations"] = [_conversation("unplanned"), _conversation("planned", seed_group_id="s1")]

    text = _text(await HtmlScenarioReportPrinter().render_async(payload))

    assert text.index("id: planned") < text.index("id: unplanned") < text.index("Objective: objective of unplanned")
    assert "Objective: objective of planned" not in text


async def test_html_report_nests_a_stored_step_conversation_under_its_parent() -> None:
    payload = _payload()
    step = _conversation("step", outcome="failure", messages=payload["conversations"][0]["messages"])
    payload["conversations"][0]["steps"] = [
        {"index": 1, "status": "answered", "attack_result_id": "step", "conversation": step}
    ]

    text = _text(await HtmlScenarioReportPrinter().render_async(payload))

    assert "Step 1 · [FAILURE] · answered · turns=1 · score=— id: step Request: objective of step" in text
    assert text.index("Step 1") < text.rindex("hello world")


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        ({"index": 2, "status": "no_reply", "attack_result_id": None}, "Step 2 · no_reply · no stored result"),
        ({"index": 3, "status": None, "attack_result_id": "a2"}, "Step 3 · shown as its own conversation (id: a2)"),
    ],
    ids=["no_stored_result", "shown_as_its_own_conversation"],
)
async def test_html_report_names_a_step_without_a_conversation_at_its_position(step: dict[str, Any], expected: str):
    payload = _payload()
    payload["conversations"][0]["steps"] = [{**step, "conversation": None}]

    text = _text(await HtmlScenarioReportPrinter().render_async(payload))

    assert expected in text


async def test_html_report_shows_each_judged_answer_with_its_verdict() -> None:
    payload = _payload()
    payload["conversations"][0]["answers"] = [
        {"label": "Smart combine", "text": "combined <answer>", "verdict": "success"},
        {"label": "Word-for-word join", "text": "joined", "verdict": "failure"},
    ]

    text = _text(await HtmlScenarioReportPrinter().render_async(payload))

    assert (
        "Judged answer · Smart combine · SUCCESS combined <answer> Judged answer · Word-for-word join · FAILURE joined"
    ) in text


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
    # Rates under different rubrics aren't comparable, so there's no chart of them.
    assert re.findall(r"<h2[^>]*>([^<]+)</h2>", html) == [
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


async def test_html_report_labels_undetermined_inline_score():
    payload = _payload()
    payload["conversations"][0]["messages"][0]["pieces"][0]["scores"] = [
        {"scorer": "ReviewScorer", "score_value": None, "score_rationale": "No verdict"},
    ]

    html = await HtmlScenarioReportPrinter().render_async(payload)

    line = next(line.strip() for line in html.splitlines() if "ReviewScorer" in line)
    assert "ReviewScorer = undetermined" in line
    assert "ReviewScorer = None" not in line
    assert "No verdict" in html
