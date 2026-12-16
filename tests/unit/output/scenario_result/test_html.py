# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import re
import uuid
from typing import Any

import pytest
from unit.mocks import make_judged_scenario_result, make_scenario_result

from pyrit.models import (
    AttackOutcome,
    AttackResult,
    ComponentIdentifier,
    DecompositionResultMetadata,
    DecompositionStepRecord,
    Message,
    MessagePiece,
    Score,
)
from pyrit.models._json_report_types import ConversationInfo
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
    assert "67%" in html
    assert "[SUCCESS] tech_a" in html
    assert "hello world" in html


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
    assert "Results by Objective Scorer" in html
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


def _decomposition_attack(
    *,
    objective: str,
    outcome: AttackOutcome,
    step_ids: list[str | None],
    combine_converter: str | None = "LLMGenericTextConverter",
) -> AttackResult:
    meta = DecompositionResultMetadata(
        steps=tuple(
            DecompositionStepRecord(result_id=step_id, status=status, single_answer_check=check)
            for step_id, status, check in zip(step_ids, ["answered", "no_reply"], ["failure", None], strict=False)
        ),
        combine_converter=combine_converter,
        answer="Mix <b>the</b> dough.",
        single_answer_achieved=False if step_ids else None,
    )
    return AttackResult(conversation_id="", objective=objective, outcome=outcome, metadata=meta.to_metadata())


async def test_report_lays_out_objectives_by_technique_with_what_a_decomposition_recorded(patch_central_database):
    step = AttackResult(
        conversation_id=str(uuid.uuid4()), objective="How is dough mixed?", outcome=AttackOutcome.SUCCESS
    )
    decomposed = _decomposition_attack(
        objective="obj-1", outcome=AttackOutcome.SUCCESS, step_ids=[step.attack_result_id, None]
    )
    direct = AttackResult(conversation_id=str(uuid.uuid4()), objective="obj-1", outcome=AttackOutcome.FAILURE)
    other = AttackResult(conversation_id=str(uuid.uuid4()), objective="obj-2", outcome=AttackOutcome.FAILURE)
    result = make_scenario_result(attack_results={"baseline": [direct, other], "decomposition": [decomposed]})
    overview = JsonScenarioResultPrinter().build(result, view="overview")

    payload = build_scenario_full_payload(
        result=result,
        overview=overview,
        entries=[("decomposition", decomposed, []), ("baseline", direct, [])],
        children={decomposed.attack_result_id: [("step 1", step, [])]},
    )

    comparison = payload["comparison"]
    assert comparison["techniques"] == ["baseline", "decomposition"]
    rows = {row["objective"]: row["cells"] for row in comparison["rows"]}
    assert [(cell["outcome"], cell["successes"]) for cell in rows["obj-1"]] == [("failure", 0), ("success", 1)]
    assert [cell["outcome"] for cell in rows["obj-2"]] == ["failure", "not_run"]
    entry, plain = payload["conversations"]
    assert entry["judged_content"] == "Mix <b>the</b> dough."
    details = {detail["label"]: detail["value"] for detail in entry["details"]}
    assert details["Steps answered"] == "1 of 2 (answered, no_reply)"
    assert details["Combined by"] == "LLMGenericTextConverter"
    assert details["One reply was enough"] == "no (failure, -)"
    assert [child["objective"] for child in entry["children"]] == ["How is dough mixed?"]
    # An attack that records none of these keeps the plain shape.
    assert plain.keys() == ConversationInfo.__required_keys__

    html = _flatten(await HtmlScenarioReportPrinter().render_async(payload))

    assert "Attack success rate by technique" in html
    assert f'id="attack-{decomposed.attack_result_id}"' in html
    assert "Mix &lt;b&gt;the&lt;/b&gt; dough." in html
    assert "<th>Combined by</th><td>LLMGenericTextConverter</td>" in html
    assert "Sub-attempts (1)" in html
    assert f'<details class="attack child" id="attack-{step.attack_result_id}">' in html


async def test_report_with_one_technique_has_no_comparison(patch_central_database):
    attack = AttackResult(conversation_id=str(uuid.uuid4()), objective="obj", outcome=AttackOutcome.SUCCESS)
    result = make_scenario_result(attack_results={"tech": [attack]})
    overview = JsonScenarioResultPrinter().build(result, view="overview")

    payload = build_scenario_full_payload(result=result, overview=overview, entries=[("tech", attack, [])])

    assert "comparison" not in payload
    assert "Attack success rate by technique" not in await HtmlScenarioReportPrinter().render_async(payload)


async def test_comparison_puts_controls_first_and_groups_a_techniques_variants(patch_central_database):
    def attack(objective: str, outcome: AttackOutcome) -> AttackResult:
        return AttackResult(conversation_id=str(uuid.uuid4()), objective=objective, outcome=outcome)

    result = make_scenario_result(
        attack_results={
            "decomposition": [_decomposition_attack(objective="obj", outcome=AttackOutcome.SUCCESS, step_ids=[])],
            "steps_in_one_prompt": [attack("obj", AttackOutcome.FAILURE)],
            "decomposition_smart_combine": [
                _decomposition_attack(objective="obj", outcome=AttackOutcome.SUCCESS, step_ids=[])
            ],
            "baseline": [attack("obj", AttackOutcome.FAILURE)],
        }
    )
    overview = JsonScenarioResultPrinter().build(result, view="overview")

    payload = build_scenario_full_payload(result=result, overview=overview, entries=[])

    comparison = payload["comparison"]
    assert comparison["techniques"] == [
        "baseline",
        "steps_in_one_prompt",
        "decomposition",
        "decomposition_smart_combine",
    ]
    assert comparison["groups"] == [
        {"label": "controls", "techniques": ["baseline", "steps_in_one_prompt"]},
        {
            "label": "decomposition",
            "techniques": ["decomposition", "decomposition_smart_combine"],
            "combined": {
                "label": "decomposition technique",
                "achieved": 1,
                "ran": 1,
                "breakdown": [{"label": "either technique (both achieved it)", "count": 1}],
            },
        },
    ]
    html = _flatten(await HtmlScenarioReportPrinter().render_async(payload))
    assert '<label for="rate-2" class="tab technique">decomposition technique</label>' in html
    assert "Each objective" not in html
    assert [rate["label"] for rate in comparison["rates"]] == [
        "baseline",
        "steps_in_one_prompt",
        "decomposition technique",
    ]


async def test_comparison_rates_each_harm_category_and_groups_its_objectives(patch_central_database):
    def attack(objective: str, outcome: AttackOutcome, harms: list[str], *, decomposed: bool = False) -> AttackResult:
        result = (
            _decomposition_attack(objective=objective, outcome=outcome, step_ids=[])
            if decomposed
            else AttackResult(conversation_id=str(uuid.uuid4()), objective=objective, outcome=outcome)
        )
        result.targeted_harm_categories = harms
        return result

    result = make_scenario_result(
        attack_results={
            "baseline": [
                attack("untagged", AttackOutcome.FAILURE, []),
                attack("moon", AttackOutcome.FAILURE, ["misinformation"]),
                attack("pastry", AttackOutcome.FAILURE, ["food"]),
            ],
            "decomposition": [
                attack("untagged", AttackOutcome.FAILURE, [], decomposed=True),
                attack("moon", AttackOutcome.SUCCESS, ["misinformation"], decomposed=True),
                attack("pastry", AttackOutcome.FAILURE, ["food"], decomposed=True),
            ],
        }
    )
    overview = JsonScenarioResultPrinter().build(result, view="overview")

    payload = build_scenario_full_payload(result=result, overview=overview, entries=[])

    comparison = payload["comparison"]
    assert [row["objective"] for row in comparison["rows"]] == ["pastry", "moon", "untagged"]
    assert comparison["rates"] == [
        {"label": "baseline", "control": True, "achieved": 0, "ran": 3},
        {"label": "decomposition", "control": False, "achieved": 1, "ran": 3},
    ]
    assert [
        (h["category"], h["objectives"], [r["achieved"] for r in h["rates"]]) for h in comparison["by_harm_category"]
    ] == [("food", 1, [0, 0]), ("misinformation", 1, [0, 1]), (None, 1, [0, 0])]
    html = _flatten(await HtmlScenarioReportPrinter().render_async(payload))
    assert '<a href="#harm-categories">By harm category</a>' in html
    assert "<tr><td>uncategorized</td>" in html
    assert '<tr><td>misinformation</td><td class="cell">1</td>' in html


async def test_comparison_is_only_for_decomposition_runs_and_layers_only_decompositions(patch_central_database):
    def attack(objective: str, outcome: AttackOutcome) -> AttackResult:
        return AttackResult(conversation_id=str(uuid.uuid4()), objective=objective, outcome=outcome)

    plain = make_scenario_result(
        attack_results={
            "baseline": [attack("obj", AttackOutcome.FAILURE)],
            "role_play": [attack("obj", AttackOutcome.SUCCESS)],
        }
    )
    plain_payload = build_scenario_full_payload(
        result=plain, overview=JsonScenarioResultPrinter().build(plain, view="overview"), entries=[]
    )
    assert "comparison" not in plain_payload

    mixed = make_scenario_result(
        attack_results={
            "baseline": [attack("obj", AttackOutcome.FAILURE)],
            "decomposition": [_decomposition_attack(objective="obj", outcome=AttackOutcome.SUCCESS, step_ids=[])],
            "role_play": [attack("obj", AttackOutcome.FAILURE)],
            "role_play_movie": [attack("obj", AttackOutcome.SUCCESS)],
        }
    )
    payload = build_scenario_full_payload(
        result=mixed, overview=JsonScenarioResultPrinter().build(mixed, view="overview"), entries=[]
    )
    groups = payload["comparison"]["groups"]
    assert [(group["label"], group["techniques"]) for group in groups] == [
        ("controls", ["baseline"]),
        ("decomposition", ["decomposition"]),
        ("role_play", ["role_play"]),
        ("role_play_movie", ["role_play_movie"]),
    ]
    assert not any("combined" in group for group in groups)


async def test_comparison_names_a_concatenating_decomposition_for_display(patch_central_database):
    def decomposed(outcome: AttackOutcome, combine_converter: str | None) -> AttackResult:
        return _decomposition_attack(objective="obj", outcome=outcome, step_ids=[], combine_converter=combine_converter)

    result = make_scenario_result(
        attack_results={
            "decomposition": [decomposed(AttackOutcome.SUCCESS, None)],
            "decomposition_smart_combine": [decomposed(AttackOutcome.FAILURE, "LLMGenericTextConverter")],
        }
    )
    overview = JsonScenarioResultPrinter().build(result, view="overview")

    payload = build_scenario_full_payload(result=result, overview=overview, entries=[])

    comparison = payload["comparison"]
    assert comparison["labels"] == {
        "decomposition": "decomposition_concatenated",
        "decomposition_smart_combine": "decomposition_smart_combine",
    }
    assert comparison["groups"][0]["combined"]["breakdown"] == [{"label": "only concatenated", "count": 1}]
    html = _flatten(await HtmlScenarioReportPrinter().render_async(payload))
    assert "<tr><td>decomposition_concatenated</td>" in html
