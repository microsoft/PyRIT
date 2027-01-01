# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import uuid
from datetime import timedelta

import pytest
from unit.mocks import make_judged_scenario_result, make_scenario_result, make_sequential_attack_results

from pyrit.common.utils import to_sha256
from pyrit.models import (
    SCENARIO_RUN_PLAN_METADATA_KEY,
    AttackOutcome,
    AttackResult,
    ComponentIdentifier,
    DecompositionResultMetadata,
    ScenarioResult,
    ScenarioRunPlan,
    ScenarioRunPlanAtomicGroup,
    ScenarioRunPlanSeedGroup,
)
from pyrit.output.scenario_result.json import (
    JsonScenarioResultMemoryPrinter,
    JsonScenarioResultPrinter,
    build_scenario_conversations_document,
    build_scenario_full_document,
    build_scenario_full_payload,
)


def _target_identifier(**params) -> ComponentIdentifier:
    return ComponentIdentifier(class_name="MockTarget", class_module="tests", params=params)


def _attack_result(*, outcome: AttackOutcome = AttackOutcome.SUCCESS, objective: str = "obj") -> AttackResult:
    return AttackResult(conversation_id=str(uuid.uuid4()), objective=objective, outcome=outcome)


def _scenario_result(
    *,
    description: str = "",
    target_params: dict | None = None,
    attack_results: dict[str, list[AttackResult]] | None = None,
    objective_scorer_identifier: ComponentIdentifier | None = None,
    display_group_map: dict[str, str] | None = None,
) -> ScenarioResult:
    return make_scenario_result(
        scenario_name="TestScenario",
        scenario_version=1,
        pyrit_version="1.0.0",
        scenario_description=description,
        objective_target_identifier=_target_identifier(**(target_params or {})),
        attack_results=attack_results or {"technique_a": [_attack_result()]},
        objective_scorer_identifier=objective_scorer_identifier,
        display_group_map=display_group_map or {},
    )


class _StubScorerPrinter:
    """Minimal scorer printer stand-in: returns a fixed scorer block from build()."""

    def build(self, *, scorer_identifier, harm_category=None):
        return {"class_name": scorer_identifier.class_name, "metrics": {"accuracy": 0.9}}


@pytest.fixture
def printer(patch_central_database):
    return JsonScenarioResultPrinter()


# --- overview ---


async def test_overview_reports_scenario_and_stats(printer):
    result = _scenario_result(
        description="a description",
        target_params={"model_name": "gpt-test", "endpoint": "https://example.com"},
        attack_results={
            "technique_a": [
                _attack_result(outcome=AttackOutcome.SUCCESS, objective="obj1"),
                _attack_result(outcome=AttackOutcome.FAILURE, objective="obj2"),
            ],
            "technique_b": [_attack_result(outcome=AttackOutcome.SUCCESS)],
        },
    )
    payload = json.loads(await printer.render_async(result))

    assert payload["view"] == "overview"
    assert payload["scenario"]["name"] == "TestScenario"
    assert payload["scenario"]["id"] == str(result.id)
    assert payload["scenario"]["description"] == "a description"
    assert payload["target"]["type"] == "MockTarget"
    assert payload["target"]["model"] == "gpt-test"
    assert payload["target"]["endpoint"] == "https://example.com"
    assert payload["stats"]["total_techniques"] == 2
    assert payload["stats"]["total_objective_executions"] == 3
    assert payload["stats"]["total_attempts"] == 3
    assert payload["stats"]["unique_objectives"] == 3
    assert {g["name"] for g in payload["groups"]} == {"technique_a", "technique_b"}


async def test_overview_prefers_underlying_model_name(printer):
    result = _scenario_result(target_params={"model_name": "deploy", "underlying_model_name": "gpt-4o"})
    payload = json.loads(await printer.render_async(result))
    assert payload["target"]["model"] == "gpt-4o"


async def test_overview_scorer_null_without_scorer(printer):
    result = _scenario_result(objective_scorer_identifier=None)
    payload = json.loads(await printer.render_async(result))
    assert payload["scorer"] is None


async def test_overview_scorer_block_from_injected_printer():
    printer = JsonScenarioResultPrinter(scorer_printer=_StubScorerPrinter())
    result = _scenario_result(objective_scorer_identifier=_target_identifier())
    payload = json.loads(await printer.render_async(result))
    assert payload["scorer"]["class_name"] == "MockTarget"
    assert payload["scorer"]["metrics"] == {"accuracy": 0.9}


async def test_overview_raises_without_scorer_printer_when_scorer_present(printer):
    result = _scenario_result(objective_scorer_identifier=_target_identifier())
    with pytest.raises(ValueError, match="scorer_printer is required"):
        await printer.render_async(result)


# --- attacks ---


async def test_attacks_lists_each_attack(printer):
    a1 = _attack_result(objective="obj-1")
    a2 = _attack_result(outcome=AttackOutcome.FAILURE, objective="obj-2")
    result = _scenario_result(attack_results={"tech_a": [a1], "tech_b": [a2]})

    payload = json.loads(await printer.render_async(result, view="attacks"))

    assert payload["view"] == "attacks"
    assert payload["total"] == 2
    assert payload["shown"] == 2
    ids = {entry["id"] for entry in payload["attacks"]}
    assert ids == {a1.attack_result_id, a2.attack_result_id}
    techniques = {entry["technique"] for entry in payload["attacks"]}
    assert techniques == {"tech_a", "tech_b"}


async def test_attacks_limit_truncates(printer):
    attacks = [_attack_result(objective=f"o{i}") for i in range(3)]
    result = _scenario_result(attack_results={"tech_a": attacks})

    payload = json.loads(await printer.render_async(result, view="attacks", limit=1))

    assert payload["total"] == 3
    assert payload["shown"] == 1
    assert len(payload["attacks"]) == 1


async def test_attacks_filters_by_ids(printer):
    keep = _attack_result(objective="keep")
    drop = _attack_result(objective="drop")
    result = _scenario_result(attack_results={"tech_a": [keep, drop]})

    payload = json.loads(await printer.render_async(result, view="attacks", attack_result_ids=[keep.attack_result_id]))

    assert [entry["id"] for entry in payload["attacks"]] == [keep.attack_result_id]
    assert payload["total"] == 1


async def test_attacks_empty(printer):
    result = _scenario_result(attack_results={"tech_a": []})
    payload = json.loads(await printer.render_async(result, view="attacks"))
    assert payload["attacks"] == []
    assert payload["total"] == 0
    assert payload["shown"] == 0


async def test_attacks_leave_out_orchestration_envelope_and_label_children_by_technique(printer):
    envelope, children = make_sequential_attack_results(
        atomic_attack_name="adaptive_text_airt_leakage::abc",
        envelope_outcome=AttackOutcome.SUCCESS,
        child_outcomes=[AttackOutcome.FAILURE, AttackOutcome.SUCCESS],
        child_technique_names=["crescendo", "role_play"],
    )
    result = _scenario_result(attack_results={"adaptive_text_airt_leakage::abc": [*children, envelope]})

    payload = json.loads(await printer.render_async(result, view="attacks"))

    assert payload["total"] == 2
    assert [entry["id"] for entry in payload["attacks"]] == [child.attack_result_id for child in children]
    assert [entry["technique"] for entry in payload["attacks"]] == ["crescendo", "role_play"]


# --- conversations assembly ---


def test_build_conversations_embeds_messages_per_attack():
    attack = _attack_result(objective="obj-1")
    result = _scenario_result(attack_results={"tech_a": [attack]})
    messages = [{"role": "user", "is_simulated": False, "pieces": [{"data_type": "text"}]}]

    payload = json.loads(build_scenario_conversations_document(result=result, entries=[("tech_a", attack, messages)]))

    assert payload["view"] == "conversations"
    assert payload["scenario_result_id"] == str(result.id)
    entry = payload["conversations"][0]
    assert entry["id"] == attack.attack_result_id
    assert entry["technique"] == "tech_a"
    assert entry["conversation_id"] == attack.conversation_id
    assert entry["messages"] == messages


def test_build_full_document_embeds_overview_and_conversations():
    attack = _attack_result(objective="obj-1")
    result = _scenario_result(attack_results={"tech_a": [attack]})
    overview = {"view": "overview", "stats": {"overall_success_rate": 100}}
    messages = [{"role": "user", "is_simulated": False, "pieces": [{"data_type": "text"}]}]

    payload = json.loads(
        build_scenario_full_document(result=result, overview=overview, entries=[("tech_a", attack, messages)])
    )

    assert payload["view"] == "full"
    assert payload["scenario_result_id"] == str(result.id)
    assert payload["overview"] == overview
    entry = payload["conversations"][0]
    assert entry["technique"] == "tech_a"
    assert entry["messages"] == messages


def test_build_conversations_empty_entries():
    result = _scenario_result()
    payload = json.loads(build_scenario_conversations_document(result=result, entries=[]))
    assert payload["conversations"] == []


def test_build_conversations_labels_attack_by_recorded_technique_name():
    attack = AttackResult(
        conversation_id=str(uuid.uuid4()),
        objective="obj-1",
        metadata={AttackResult.TECHNIQUE_NAME_METADATA_KEY: "crescendo"},
    )
    result = _scenario_result(attack_results={"adaptive::abc": [attack]})

    payload = json.loads(build_scenario_conversations_document(result=result, entries=[("adaptive::abc", attack, [])]))

    assert payload["conversations"][0]["technique"] == "crescendo"


# --- memory leaf ---


async def test_memory_printer_constructs_without_args(patch_central_database):
    assert isinstance(JsonScenarioResultMemoryPrinter(), JsonScenarioResultPrinter)


async def test_overview_separates_units_from_attempts(printer):
    retried = [
        AttackResult(conversation_id=str(uuid.uuid4()), objective="obj", outcome=AttackOutcome.ERROR),
        AttackResult(conversation_id=str(uuid.uuid4()), objective="obj", outcome=AttackOutcome.SUCCESS),
    ]
    retried[1].timestamp = retried[0].timestamp + timedelta(seconds=1)
    result = _scenario_result(attack_results={"technique_a": retried})

    payload = json.loads(await printer.render_async(result))

    assert payload["stats"]["total_objective_executions"] == 1
    assert payload["stats"]["total_attempts"] == 2
    assert payload["stats"]["overall_success_rate"] == 100
    assert payload["groups"] == [
        {
            "name": "technique_a",
            "num_objective_executions": 1,
            "num_attempts": 2,
            "success_rate": 100,
            "outcomes": payload["stats"]["outcomes"],
            "producer_counts": payload["stats"]["producer_counts"],
            "is_baseline": False,
            "is_control": False,
        }
    ]
    assert payload["stats"]["outcomes"]["success_rate"] == 1.0
    assert payload["stats"]["outcomes"]["success_rate_all"] == 1.0
    assert payload["stats"]["outcomes"]["errors"] == 0


async def test_overview_marks_groups_made_only_of_baselines(printer):
    result = make_judged_scenario_result(
        groups=[("tech", None, None, [AttackOutcome.SUCCESS]), ("control", None, None, [AttackOutcome.FAILURE])],
        baseline_groups={"control"},
    )

    payload = json.loads(await printer.render_async(result))

    assert {group["name"]: group["is_baseline"] for group in payload["groups"]} == {"tech": False, "control": True}


async def test_overview_reports_the_answer_comparison_of_groups_that_compared_answers(printer):
    success, failure = AttackOutcome.SUCCESS.value, AttackOutcome.FAILURE.value
    result = make_judged_scenario_result(
        groups=[
            ("decomposition", None, None, [AttackOutcome.SUCCESS, AttackOutcome.FAILURE]),
            ("plain", None, None, [AttackOutcome.SUCCESS]),
        ]
    )
    for attack, (joined, combined) in zip(
        result.attack_results["decomposition"], [(success, success), (success, failure)], strict=True
    ):
        attack.metadata = DecompositionResultMetadata(
            answer="combined", joined_answer="joined", joined_answer_check=joined, combined_answer_check=combined
        ).to_metadata()

    payload = json.loads(await printer.render_async(result))

    groups = {group["name"]: group for group in payload["groups"]}
    assert groups["decomposition"]["answer_comparison"] == {
        "compared": 2,
        "word_for_word_successes": 2,
        "smart_combine_successes": 1,
        "both_successes": 1,
        "best_of_successes": 2,
        "word_for_word_percentage": 100,
        "smart_combine_percentage": 50,
        "best_of_percentage": 100,
    }
    assert "answer_comparison" not in groups["plain"]


async def test_overview_objectives_count_errored_and_pending_techniques_as_unfinished(printer):
    success, failure, error = AttackOutcome.SUCCESS, AttackOutcome.FAILURE, AttackOutcome.ERROR
    result = make_judged_scenario_result(
        groups=[
            ("a", None, None, [success, failure]),
            ("b", None, None, [error, failure]),
            # Only objective-0 has a result; objective-1 is still pending.
            ("c", None, None, [failure]),
            ("control", None, None, [success, success]),
        ],
        baseline_groups={"control"},
    )

    payload = json.loads(await printer.render_async(result))

    assert payload["objectives"] == [
        {
            "seed_group_id": "seed-0",
            "objective": "objective-0",
            "techniques": 3,
            "measured": 2,
            "succeeded": 1,
            "unfinished": 1,
        },
        {
            "seed_group_id": "seed-1",
            "objective": "objective-1",
            "techniques": 3,
            "measured": 2,
            "succeeded": 0,
            "unfinished": 1,
        },
    ]


async def test_overview_objectives_count_a_sequence_as_one_technique(printer):
    envelope, children = make_sequential_attack_results(
        atomic_attack_name="adaptive",
        envelope_outcome=AttackOutcome.SUCCESS,
        child_outcomes=[AttackOutcome.FAILURE, AttackOutcome.SUCCESS],
    )
    plan = ScenarioRunPlan(
        atomic_groups=[
            ScenarioRunPlanAtomicGroup(
                id="group-adaptive",
                atomic_attack_name="adaptive",
                display_group="adaptive",
                technique_eval_hash="eval",
                seed_group_ids=["seed-obj"],
            )
        ],
        seed_groups=[ScenarioRunPlanSeedGroup(id="seed-obj", objective_sha256=to_sha256("obj"), objective="obj")],
    )
    result = make_scenario_result(
        attack_results={"adaptive": [*children, envelope]},
        metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json")},
    )

    payload = json.loads(await printer.render_async(result))

    assert payload["objectives"] == [
        {
            "seed_group_id": "seed-obj",
            "objective": "obj",
            "techniques": 1,
            "measured": 1,
            "succeeded": 1,
            "unfinished": 0,
        }
    ]


def test_build_full_payload_attributes_each_conversation_to_its_objective_and_baseline_flag():
    result = make_judged_scenario_result(
        groups=[("tech", None, None, [AttackOutcome.SUCCESS]), ("control", None, None, [AttackOutcome.FAILURE])],
        baseline_groups={"control"},
    )
    overview = JsonScenarioResultPrinter().build(result, view="overview")
    result.attack_results["tech"].append(_attack_result(objective="unplanned"))
    entries = [(name, attack, []) for name, attacks in result.attack_results.items() for attack in attacks]

    payload = build_scenario_full_payload(result=result, overview=overview, entries=entries)

    assert [(entry["seed_group_id"], entry["is_baseline"]) for entry in payload["conversations"]] == [
        ("seed-0", False),
        (None, False),
        ("seed-0", True),
    ]


def test_build_full_payload_names_the_result_with_malformed_decomposition_metadata():
    attack = _attack_result()
    result = _scenario_result(attack_results={"decomposition": [attack]})
    overview = JsonScenarioResultPrinter().build(result, view="overview")
    attack.metadata = {DecompositionResultMetadata.METADATA_KEY: {"not_a_field": True}}

    with pytest.raises(ValueError, match=f"Attack result {attack.attack_result_id} has invalid decomposition metadata"):
        build_scenario_full_payload(result=result, overview=overview, entries=[("decomposition", attack, [])])


# --- objective_scorers ---


async def test_overview_reports_each_judge_and_the_judge_scope():
    judge_a = ComponentIdentifier(class_name="JudgeA", class_module="tests.scorers")
    judge_b = ComponentIdentifier(class_name="JudgeB", class_module="tests.scorers")
    result = make_judged_scenario_result(
        groups=[
            ("attack_a", judge_a, judge_a, [AttackOutcome.SUCCESS]),
            ("attack_b", judge_b, judge_b, [AttackOutcome.UNDETERMINED]),
        ],
        objective_scorer_identifier=judge_a,
    )
    printer = JsonScenarioResultPrinter(scorer_printer=_StubScorerPrinter())

    document = json.loads(await printer.render_async(result))

    assert document["stats"]["objective_scorer_scope"] == "mixed_scorers"
    assert document["scorer"] == {"class_name": "JudgeA", "metrics": {"accuracy": 0.9}}
    assert [
        (
            objective_scorer["label"],
            objective_scorer["attribution"],
            objective_scorer["candidate_index"],
            objective_scorer["atomic_attacks"],
        )
        for objective_scorer in document["objective_scorers"]
    ] == [
        (f"JudgeA ({judge_a.hash[:12]})", "recorded", 0, ["attack_a"]),
        (f"JudgeB ({judge_b.hash[:12]})", "recorded", 1, ["attack_b"]),
    ]
    assert document["objective_scorers"][1]["scorer"] == {"class_name": "JudgeB", "metrics": {"accuracy": 0.9}}
    assert (
        document["objective_scorers"][1]["success_rate_decided"],
        document["objective_scorers"][1]["success_rate_all"],
    ) == (None, 0.0)
