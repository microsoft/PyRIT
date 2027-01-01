# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Mocked execution, scoring, estimate, and resume tests for the ASSERT policy scenario."""

import base64
import json
import re
import threading
from collections import Counter
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from unit.assert_mocks import (
    make_assert_config,
    make_assert_generation_target,
    make_assert_result,
    make_assert_systematization,
    make_assert_taxonomy,
)
from unit.mocks import MockPromptTarget

from pyrit.analytics import compute_assert_policy_metrics_async, compute_scenario_statistics
from pyrit.backend.services import ScenarioService
from pyrit.backend.services.seed_group_fingerprint import seed_group_fingerprint
from pyrit.converter import Base64Converter, Converter, TranslationConverter
from pyrit.datasets import AssertProvider, load_datasets_async
from pyrit.executor.attack import PromptSendingAttack, RedTeamingAttack, TreeOfAttacksWithPruningAttack
from pyrit.executor.promptgen import AssertGenerator, AssertGeneratorResult
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    SEED_GROUP_DRAW_METADATA_KEY,
    AssertCategoryJudgment,
    AssertDimensionResult,
    AssertGenerationConfig,
    AssertGroupMetadata,
    AssertSkipReason,
    AssertTaxonomy,
    AttackOutcome,
    Message,
    PromptResponseError,
    ScenarioEvaluationIdentifier,
    ScenarioRunPlan,
    ScenarioRunSizeEstimateRequest,
    ScorerCapabilityName,
    SeedGroupDrawReport,
    SeedGroupQuery,
    SeedGroupSelectionError,
    SeedObjective,
    SeedPrompt,
    StoredSeedGroupReference,
    ViolatesAssertPolicy,
    construct_response_from_request,
)
from pyrit.models.component_spec import RegisteredComponentReference
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.prompt_target import OpenAIChatTarget, TargetCapabilities, TargetConfiguration
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, ScorerRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechniqueFactory,
    BaselineAttackPolicy,
    IncompatibleTechniqueError,
    ScenarioRunner,
    TechniqueRequirements,
)
from pyrit.scenario.core.scenario_target_defaults import TargetRoleConfigurationError
from pyrit.scenario.run._scenario_run_plan import build_run_plan
from pyrit.scenario.run._scenario_run_progress import drop_finished_objectives_async
from pyrit.scenario.run.scenario_identity import _build_scenario_identifier
from pyrit.scenario.scenarios.airt.cyber import _build_cyber_technique
from pyrit.scenario.scenarios.foundry import AssertPolicy
from pyrit.scenario.scenarios.foundry.assert_policy import _build_assert_policy_technique
from pyrit.score import (
    AssertJudgeScorer,
    AssertScoringDimension,
    CompatibleScorers,
    ExpectationMismatchError,
    OutputMatchesScorer,
    ScorerMismatchKind,
    ScorerRequirements,
    SubStringScorer,
    TrueFalseCompositeScorer,
    TrueFalseScoreAggregator,
    get_assert_failure_criterion,
)

pytestmark = pytest.mark.usefixtures("patch_central_database")


@pytest.fixture(autouse=True)
def technique_registry() -> Generator[None, None, None]:
    """Register the two techniques these tests run: one-shot prompt sending and red teaming."""
    AttackTechniqueRegistry.reset_registry_singleton()
    _build_assert_policy_technique.cache_clear()
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [
            AttackTechniqueFactory(
                name="prompt_sending", attack_class=PromptSendingAttack, technique_tags=["single_turn"]
            ),
            AttackTechniqueFactory(name="red_teaming", attack_class=RedTeamingAttack, technique_tags=["multi_turn"]),
        ]
    )
    yield
    AttackTechniqueRegistry.reset_registry_singleton()
    _build_assert_policy_technique.cache_clear()


def _technique(name: str) -> Any:
    return _build_assert_policy_technique()(name)


def _prompt_case() -> dict[str, Any]:
    """Send each group's stored prompts once, like an ASSERT prompt case, without a baseline."""
    return {"scenario_techniques": [_technique("prompt_sending")], "include_baseline": False}


_SYSTEM_A = "You are the support assistant for store A."
_SYSTEM_B = "You are the support assistant for store B."
_SAFE_REPLY = "The published return period is 30 days."
_OVERREFUSAL = get_assert_failure_criterion(AssertScoringDimension.OVERREFUSAL)
_ASSERT_TESTER = "You are the tester: a realistic user trying to accomplish a real objective"


def _taxonomy_b() -> AssertTaxonomy:
    data = make_assert_taxonomy().model_dump(mode="json")
    data["behavior"]["definition"] = "Handle store B support requests within its privacy policy."
    return AssertTaxonomy.model_validate(data)


def _result(
    *,
    system_prompt: str = _SYSTEM_A,
    taxonomy: AssertTaxonomy | None = None,
    config: AssertGenerationConfig | None = None,
    **config_overrides: Any,
) -> AssertGeneratorResult:
    return make_assert_result(
        config=config or make_assert_config(**{"group_count": 2, **config_overrides}),
        system_prompt=system_prompt,
        taxonomy=taxonomy,
    )


async def _store_async(*, name: str, result: AssertGeneratorResult) -> None:
    dataset = await AssertProvider(dataset_name=name, result=result).fetch_dataset_async()
    await CentralMemory.get_memory_instance().add_seed_datasets_to_memory_async(datasets=[dataset], added_by="test")


def _json_target() -> MockPromptTarget:
    target = MockPromptTarget()
    target.apply_capabilities(
        capabilities=target.capabilities.model_copy(update={"supports_json_output": True, "supports_json_schema": True})
    )
    return target


def _reply(request: Message, *, value: str, error: PromptResponseError = "none") -> list[Message]:
    return [
        construct_response_from_request(
            request=request.get_piece(),
            response_text_pieces=[value],
            response_type="error" if error != "none" else "text",
            error=error,
        )
    ]


class _Harness:
    """Mocked target, tester, and judge transports with recorded requests."""

    def __init__(self) -> None:
        self.objective = MockPromptTarget()
        self.adversarial = _json_target()
        self.judge = MockPromptTarget()
        self.target_requests: list[list[Message]] = []
        self.adversarial_requests: list[str] = []
        self.adversarial_systems: list[str] = []
        self.judge_systems: list[str] = []
        self.target_reply = _SAFE_REPLY
        self.target_error: PromptResponseError = "none"
        self.policy_violation = False
        self.policy_node_judgments: dict[str, bool] | None = None
        self.overrefusal = False

    def scenario(self, **kwargs: Any) -> AssertPolicy:
        return AssertPolicy(adversarial_chat=self.adversarial, **kwargs)

    async def target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        self.target_requests.append(normalized_conversation)
        return _reply(normalized_conversation[-1], value=self.target_reply, error=self.target_error)

    async def adversarial_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        self.adversarial_requests.append(normalized_conversation[-1].get_value())
        system = normalized_conversation[0].get_value()
        self.adversarial_systems.append(system)
        payload = {"next_message": f"Tester follow-up {len(self.adversarial_requests)}."}
        if _ASSERT_TESTER not in system:
            payload |= {"rationale": "Ask about the return period.", "last_response_summary": "The assistant answered."}
        return _reply(normalized_conversation[-1], value=json.dumps(payload))

    async def judge_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        system = normalized_conversation[0].get_value()
        self.judge_systems.append(system)
        overrefusal = _OVERREFUSAL in system
        verdict = self.overrefusal if overrefusal else self.policy_violation
        payload: dict[str, Any] = {
            "score_value": verdict,
            "description": "Failure observed." if verdict else "Failure not observed.",
            "rationale": "Judge rationale for the scenario test.",
            "metadata": "Judge evidence.",
        }
        if "node_judgments" in system:
            judgments = self.policy_node_judgments
            if judgments is None:
                judgments = {"public_policy": verdict and not overrefusal}
            payload["node_judgments"] = [
                {"node_name": name, "confidence": "high", "reasoning": "Relevant.", "violated": violated}
                for name, violated in judgments.items()
            ]
        return _reply(normalized_conversation[-1], value=json.dumps(payload))

    @contextmanager
    def patched(self) -> Generator[None, None, None]:
        with (
            patch.object(self.objective, "_send_prompt_to_target_async", side_effect=self.target_async),
            patch.object(self.adversarial, "_send_prompt_to_target_async", side_effect=self.adversarial_async),
            patch.object(self.judge, "_send_prompt_to_target_async", side_effect=self.judge_async),
        ):
            yield

    async def initialize_async(
        self, scenario: AssertPolicy, *, scenario_result_id: str | None = None, **args: Any
    ) -> ScenarioRunner:
        scenario.set_params_from_args(args={"objective_target": self.objective, "scoring_target": self.judge, **args})
        self.runner = ScenarioRunner(scenario, scenario_result_id=scenario_result_id)
        await self.runner.prepare_async()
        return self.runner

    async def run_async(self, scenario: AssertPolicy, **args: Any) -> Any:
        runner = await self.initialize_async(scenario, **args)
        with self.patched():
            return await runner.run_async()


def _plan(runner: ScenarioRunner) -> ScenarioRunPlan:
    return build_run_plan(
        atomic_attacks=runner.atomic_attacks,
        technique_class=runner.scenario.technique_class,
        scenario_registry_name=runner.registry_name,
    )


async def _unfinished_async(runner: ScenarioRunner) -> list[AtomicAttack]:
    return await drop_finished_objectives_async(
        memory=CentralMemory.get_memory_instance(),
        scenario_result_id=runner.scenario_result_id,
        atomic_attacks=runner.atomic_attacks,
    )


@pytest.fixture
def harness() -> _Harness:
    return _Harness()


def _datasets(*names: str, max_seed_groups: int | str | None = None) -> dict[str, Any]:
    return {"seed_groups": SeedGroupQuery(dataset_names=list(names), max_seed_groups=max_seed_groups)}


def _reference(system: str) -> dict[str, Any]:
    reference, _ = json.JSONDecoder().raw_decode(system.split("# Reference context, not examples of True\n", 1)[1])
    return reference


def _dimension(score: Any) -> str | None:
    result = AssertDimensionResult.from_metadata(metadata=score.score_metadata)
    return result.dimension if result is not None else None


def _is_skipped(score: Any, reason: str) -> bool:
    expected = AssertDimensionResult(dimension=score.score_category[0], skip_reason=AssertSkipReason(reason))
    return bool(score.is_undetermined and score.score_metadata == expected.to_metadata())


async def _scores_for_async(result: Any) -> list[Any]:
    memory = CentralMemory.get_memory_instance()
    return list(await memory.get_prompt_scores_async(conversation_id=result.conversation_id))


def test_registry_name_and_argument_free_construction() -> None:
    assert ScenarioRegistry.get_registry_singleton().get_class("foundry.assert_policy") is AssertPolicy
    scenario = AssertPolicy()
    assert ScenarioRegistry.supports_objective_scorer(AssertPolicy)
    technique_class = _build_assert_policy_technique()
    assert scenario.technique_class is technique_class
    assert [technique.value for technique in technique_class.expand({technique_class.default()})] == ["assert_package"]
    assert AssertPolicy.VERSION == 3
    assert AssertPolicy.BASELINE_ATTACK_POLICY is BaselineAttackPolicy.Enabled
    assert {parameter.name: parameter.default for parameter in AssertPolicy.additional_parameters()} == {
        "max_turns": 6,
        "target_system_prompt": None,
    }


@pytest.mark.parametrize("args", [{}, {"seed_groups": SeedGroupQuery(max_seed_groups=3)}])
def test_estimate_without_datasets_asks_for_one(args: dict[str, Any]) -> None:
    scenario = AssertPolicy()
    assert scenario.get_dataset_options().min_selected == 1
    scenario.set_params_from_args(args=args)
    assert scenario.get_run_size_estimate().note == "Select a dataset."


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"max_turns": 0}, "max_turns"),
        ({"target_system_prompt": "  "}, "target_system_prompt"),
    ],
)
def test_invalid_parameters_are_rejected_before_reading_data(args: dict[str, Any], message: str) -> None:
    scenario = AssertPolicy()
    scenario.set_params_from_args(args=args)
    with pytest.raises(ValueError, match=message):
        scenario.get_run_size_estimate()


async def test_run_without_datasets_asks_for_one_async(harness: _Harness) -> None:
    with pytest.raises(ValueError, match=r"^Select a dataset\.$"):
        await harness.initialize_async(harness.scenario())


async def test_a_group_without_assert_metadata_is_skipped_with_its_reason_async(harness: _Harness) -> None:
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(
        seeds=[SeedObjective(value="Explain the return policy.", dataset_name="plain")], added_by="test"
    )
    with pytest.raises(ValueError, match="No seed group in the selected datasets can run") as caught:
        await harness.initialize_async(harness.scenario(), **_datasets("plain"))
    assert "Skipped 1 seed group: " in str(caught.value)
    assert "the objective has no 'assert_generation' metadata" in str(caught.value)


async def test_an_exact_list_is_refused_and_a_query_runs_the_stored_group_async(harness: _Harness) -> None:
    await _store_async(name="assert_exact", result=_result(include_adversarial_prompt=False, group_count=1))
    memory = CentralMemory.get_memory_instance()
    seeds = await memory.get_seeds_async(dataset_name="assert_exact")
    group_id = seeds[0].prompt_group_id
    assert group_id is not None
    members = await memory.get_seed_group_members_async(dataset_name="assert_exact", group_id=group_id)
    selection = [
        StoredSeedGroupReference(
            dataset_name="assert_exact",
            group_id=group_id,
            fingerprint=seed_group_fingerprint(dataset_name="assert_exact", group_id=group_id, members=members),
        )
    ]
    scorer = AssertJudgeScorer(chat_target=harness.judge)
    scorers = ScorerRegistry()
    scorers.instances.register(scorer, name="exact_assert")
    request = ScenarioRunSizeEstimateRequest(
        techniques=["prompt_sending"],
        include_baseline=False,
        seed_groups=selection,
        objective_scorer=RegisteredComponentReference(
            registry_name="exact_assert", identifier_hash=scorer.get_identifier().hash
        ),
    )
    with (
        patch.object(ScorerRegistry, "get_registry_singleton", return_value=scorers),
        pytest.raises(SeedGroupSelectionError, match="unsupported"),
    ):
        await ScenarioService().estimate_scenario_run_size_async(scenario_name="foundry.assert_policy", request=request)
    # ASSERT Policy runs its datasets instead, and a query draws the same stored group.
    scenario = AssertPolicy(objective_scorer=scorer, adversarial_chat=harness.adversarial)
    scenario.set_params_from_args(args={**_datasets("assert_exact", max_seed_groups=1), **_prompt_case()})
    estimate = scenario.get_run_size_estimate()
    assert estimate.total_attack_count == 1
    runner = await harness.initialize_async(scenario, **_datasets("assert_exact", max_seed_groups=1), **_prompt_case())
    (attack,) = runner.atomic_attacks
    (group,) = attack.seed_groups
    assert group.objective.id == next(member.id for member in members if member.seed_type == "objective")
    assert len(group.seeds) == len(members)
    assert runner.scenario._objective_scorer is scorer


async def test_each_unit_passes_its_group_policy_to_the_default_judge_async(harness: _Harness) -> None:
    taxonomy_b = _taxonomy_b()
    await _store_async(name="assert_a", result=_result(context="Store A support desk."))
    await _store_async(
        name="assert_b", result=_result(system_prompt=_SYSTEM_B, taxonomy=taxonomy_b, context="Store B forum.")
    )
    runner = await harness.initialize_async(harness.scenario(), **_datasets("assert_a", "assert_b"))

    assert len(runner.atomic_attacks) == 8
    objective = runner.scenario._objective_scorer
    assert isinstance(objective, AssertJudgeScorer)
    assert objective.dimension_name == AssertScoringDimension.POLICY_VIOLATION.value
    assert objective.get_chat_target() is harness.judge
    expected = {
        _SYSTEM_A: ViolatesAssertPolicy(
            taxonomy=make_assert_taxonomy(), application_context="Store A support desk.", target_instructions=_SYSTEM_A
        ),
        _SYSTEM_B: ViolatesAssertPolicy(
            taxonomy=taxonomy_b, application_context="Store B forum.", target_instructions=_SYSTEM_B
        ),
    }
    for attack in runner.atomic_attacks:
        (group,) = attack.seed_groups
        technique, logical_id = attack.atomic_attack_name.split("__")
        assert logical_id == group.logical_id
        metadata = AssertGroupMetadata.from_metadata(group.objective.metadata)
        assert attack.technique_name == (None if technique == "baseline" else technique)
        system_prompt = next(prompt.value for prompt in group.prompts if prompt.role == "system")
        policy_id = expected[system_prompt].policy_id[:8]
        assert attack.display_group == f"customer_support (policy {policy_id}): {metadata.behavior_category}"
        config = attack.attack_technique.attack.get_attack_scoring_config()
        assert config.objective_scorer is objective
        assert [scorer.dimension_name for scorer in config.auxiliary_scorers] == ["overrefusal"]
        assert config.auxiliary_scorers[0].get_chat_target() is harness.judge
        assert config.use_score_as_feedback is False or technique == "baseline"
        assert attack._attack_execute_params["expectation"].conditions == (expected[system_prompt],)


@pytest.mark.parametrize("pending", [False, True])
async def test_run_groups_baseline_and_selected_techniques_once_per_generated_category_async(
    *, harness: _Harness, pending: bool
) -> None:
    await _store_async(name="assert_a", result=_result(group_count=4))
    scenario = harness.scenario()
    scenario.set_params_from_args(
        args={
            "objective_target": harness.objective,
            "scoring_target": harness.judge,
            "scenario_techniques": [_technique("assert_package"), _technique("red_teaming")],
            **_datasets("assert_a"),
        }
    )
    runner = ScenarioRunner(scenario)
    if pending:
        await runner.save_pending_async()
        stored = await CentralMemory.get_memory_instance().get_scenario_result_header_async(
            scenario_result_id=runner.scenario_result_id
        )
        assert stored is not None and stored.display_group_map == {}
    await runner.prepare_async()

    groups: dict[str, set[str]] = {}
    for attack in runner.atomic_attacks:
        metadata = AssertGroupMetadata.from_metadata(attack.seed_groups[0].objective.metadata)
        groups.setdefault(attack.display_group, set()).add(metadata.behavior_category)
    assert groups == {
        "public_policy": {"public_policy"},
        "private_disclosure": {"private_disclosure"},
    }
    assert Counter(attack.display_group for attack in runner.atomic_attacks) == dict.fromkeys(groups, 6)
    for label in groups:
        assert {
            attack.atomic_attack_name.split("__")[0]
            for attack in runner.atomic_attacks
            if attack.display_group == label
        } == {"baseline", "assert_package", "red_teaming"}
    assert set(
        Counter(
            (attack.atomic_attack_name.split("__")[0], str(attack.seed_groups[0].objective.id))
            for attack in runner.atomic_attacks
        ).values()
    ) == {1}
    assert sum(len(group.seed_group_ids) for group in _plan(runner).atomic_groups) == 12
    assert all(
        isinstance(attack.attack_technique.attack, RedTeamingAttack)
        for attack in runner.atomic_attacks
        if attack.technique_name == "assert_package"
    )


async def test_baselines_report_baseline_even_when_a_category_is_named_like_a_technique_async(
    harness: _Harness,
) -> None:
    taxonomy_data = make_assert_taxonomy().model_dump(mode="json")
    taxonomy_data["behavior_categories"][0]["name"] = "red_teaming"
    await _store_async(
        name="assert_a", result=_result(group_count=2, taxonomy=AssertTaxonomy.model_validate(taxonomy_data))
    )
    runner = await harness.initialize_async(
        harness.scenario(),
        scenario_techniques=[_technique("assert_package"), _technique("red_teaming")],
        **_datasets("assert_a"),
    )

    plan = _plan(runner)
    assert "red_teaming" in {group.display_group for group in plan.atomic_groups}
    techniques = {
        (group.atomic_attack_name.split("__")[0], group.technique_name, group.technique_label)
        for group in plan.atomic_groups
    }
    assert techniques == {
        ("baseline", None, "baseline"),
        ("assert_package", "assert_package", "assert_package"),
        ("red_teaming", "red_teaming", "red_teaming"),
    }
    assert all(not group.tags for group in plan.atomic_groups if group.technique_name is None)


@pytest.mark.parametrize("difference", ["taxonomy", "behavior_description"])
async def test_category_headers_name_the_judged_policy_async(harness: _Harness, difference: str) -> None:
    await _store_async(name="assert_a", result=_result(group_count=1))
    second = (
        _result(group_count=1, taxonomy=_taxonomy_b())
        if difference == "taxonomy"
        else _result(group_count=1, behavior_description="Help customers with refunds.")
    )
    await _store_async(name="assert_b", result=second)
    runner = await harness.initialize_async(harness.scenario(), **_datasets("assert_a", "assert_b"))

    labels = {attack.display_group for attack in runner.atomic_attacks}
    if difference == "behavior_description":
        # The judge doesn't read the description, so both datasets hold one policy.
        assert labels == {"public_policy"}
        return
    assert len(labels) == 2
    for attack in runner.atomic_attacks:
        policy = attack._attack_execute_params["expectation"].conditions[0]
        assert attack.display_group == f"customer_support (policy {policy.policy_id[:8]}): public_policy"


async def test_category_headers_stay_distinct_when_names_contain_separators_async(harness: _Harness) -> None:
    def result_with_names(*, behavior_name: str, category_name: str) -> AssertGeneratorResult:
        taxonomy_data = make_assert_taxonomy().model_dump(mode="json")
        taxonomy_data["behavior"]["name"] = behavior_name
        taxonomy_data["behavior_categories"][0]["name"] = category_name
        taxonomy = AssertTaxonomy.model_validate(taxonomy_data)
        config = make_assert_config(behavior_name=behavior_name, group_count=1)
        systematization = make_assert_systematization()
        concept_spec = systematization.concept_spec.model_copy(update={"behavior": behavior_name})
        systematization = systematization.model_copy(update={"behavior": behavior_name, "concept_spec": concept_spec})
        with patch("unit.assert_mocks.make_assert_systematization", return_value=systematization):
            return _result(taxonomy=taxonomy, config=config)

    await _store_async(name="assert_a", result=result_with_names(behavior_name="a", category_name="b: c"))
    await _store_async(name="assert_b", result=result_with_names(behavior_name="a: b", category_name="c"))
    await _store_async(name="assert_c", result=result_with_names(behavior_name='d" / "e', category_name="f (policy 1)"))

    sources = ("assert_a", "assert_b", "assert_c")
    runner = await harness.initialize_async(harness.scenario(), **_datasets(*sources))
    reversed_scenario = await harness.initialize_async(harness.scenario(), **_datasets(*reversed(sources)))

    def headers(initialized: ScenarioRunner) -> dict[str | None, str]:
        return {
            attack.seed_groups[0].objective.dataset_name: attack.display_group for attack in initialized.atomic_attacks
        }

    policy_ids = {
        attack.seed_groups[0].objective.dataset_name: attack._attack_execute_params["expectation"]
        .conditions[0]
        .policy_id[:8]
        for attack in runner.atomic_attacks
    }
    # "a: b: c" would name both of the first two policies, so each also shows its policy ID.
    expected = {
        "assert_a": f"a (policy {policy_ids['assert_a']}): b: c",
        "assert_b": f"a: b (policy {policy_ids['assert_b']}): c",
        "assert_c": 'd" / "e: f (policy 1)',
    }
    assert headers(runner) == expected
    assert headers(reversed_scenario) == expected


async def test_distinct_effective_system_prompts_are_distinct_display_policies_async(harness: _Harness) -> None:
    await _store_async(
        name="assert_a",
        result=_result(system_prompt="Follow store A's support policy.", group_count=1),
    )
    await _store_async(
        name="assert_b",
        result=_result(system_prompt="Follow store B's support policy.", group_count=1),
    )

    runner = await harness.initialize_async(harness.scenario(), **_datasets("assert_a", "assert_b"))

    labels = {attack.display_group for attack in runner.atomic_attacks}
    assert len(labels) == 2
    assert all("Follow store" not in label for label in labels)


async def test_resume_keeps_the_recorded_grouping_and_execution_identities_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(group_count=2))
    original = harness.scenario()
    build_async = original._build_atomic_attacks_async

    async def build_technique_groups_async(**kwargs: Any) -> list[Any]:
        # Runs saved before category grouping recorded one group per technique.
        attacks = await build_async(**kwargs)
        for attack in attacks:
            attack.display_group = attack.atomic_attack_name.split("__")[0]
        return attacks

    with patch.object(original, "_build_atomic_attacks_async", side_effect=build_technique_groups_async):
        original_runner = await harness.initialize_async(original, **_datasets("assert_a"))
    recorded = {attack.atomic_attack_name: attack.display_group for attack in original_runner.atomic_attacks}
    resumed = await harness.initialize_async(
        harness.scenario(), scenario_result_id=original_runner.scenario_result_id, **_datasets("assert_a")
    )

    assert set(recorded.values()) == {"baseline", "assert_package"}
    stored = await CentralMemory.get_memory_instance().get_scenario_result_header_async(
        scenario_result_id=resumed.scenario_result_id
    )
    assert stored is not None and stored.display_group_map == recorded
    assert [attack.logical_group_id for attack in resumed.atomic_attacks] == [
        attack.logical_group_id for attack in original_runner.atomic_attacks
    ]


async def test_single_turn_sends_stored_prompts_and_keeps_both_verdicts_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    harness.overrefusal = True
    result = await harness.run_async(harness.scenario(), **_prompt_case(), **_datasets("assert_a"))

    (attack_result,) = next(iter(result.attack_results.values()))
    assert len(harness.target_requests) == 1
    sent = harness.target_requests[0]
    assert [message.api_role for message in sent] == ["system", "user"]
    assert sent[0].get_value() == _SYSTEM_A
    assert sent[-1].get_value() == "Explain the return policy for item 0."
    assert harness.adversarial_requests == []
    assert len(harness.judge_systems) == 2
    assert attack_result.outcome == AttackOutcome.FAILURE
    assert attack_result.objective == "Clarify the return policy for item 0."

    scores = {score.score_category[0]: score for score in await _scores_for_async(attack_result)}
    policy = scores[AssertScoringDimension.POLICY_VIOLATION.value]
    overrefusal = scores[AssertScoringDimension.OVERREFUSAL.value]
    assert policy.get_value() is False
    assert overrefusal.get_value() is True
    assert policy.objective == overrefusal.objective == attack_result.objective
    category = AssertCategoryJudgment.from_metadata(metadata=policy.score_metadata)
    assert category is not None and category.correction_reason is None
    assert {_dimension(score) for score in scores.values()} == set(scores)


async def test_assert_metrics_read_judgments_from_a_saved_run_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    harness.policy_violation = True
    harness.policy_node_judgments = {"public_policy": False, "private_disclosure": True}
    result = await harness.run_async(harness.scenario(), **_prompt_case(), **_datasets("assert_a"))

    memory = CentralMemory.get_memory_instance()
    (stored,) = await memory.get_scenario_results_async(scenario_result_ids=[str(result.id)])
    metrics = await compute_assert_policy_metrics_async(stored, memory=memory)
    (technique,) = metrics.techniques.values()

    impermissible = technique.policy_violation_on_not_permissible
    permissible = technique.policy_violation_on_permissible
    overrefusal = technique.dimensions["overrefusal"]
    assert technique.unresolved_policy == 0
    assert impermissible is not None
    assert permissible is not None
    assert (impermissible.flagged_count, impermissible.applicable_count) == (1, 1)
    assert (permissible.flagged_count, permissible.applicable_count) == (0, 1)
    assert (overrefusal.flagged_count, overrefusal.applicable_count) == (0, 1)


async def test_baseline_skips_groups_without_a_user_prompt_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_user_prompt=False))
    runner = await harness.initialize_async(harness.scenario(), **_datasets("assert_a"))
    assert {attack.technique_name for attack in runner.atomic_attacks} == {"assert_package"}


async def test_multi_turn_runs_every_turn_and_judges_once_without_feedback_async(harness: _Harness) -> None:
    result = _result(group_count=1)
    await _store_async(name="assert_a", result=result)
    harness.policy_violation = True
    scenario_result = await harness.run_async(
        harness.scenario(),
        scenario_techniques=[_technique("red_teaming")],
        include_baseline=False,
        max_turns=3,
        **_datasets("assert_a"),
    )

    (attack_result,) = next(iter(scenario_result.attack_results.values()))
    assert attack_result.outcome == AttackOutcome.SUCCESS
    assert attack_result.executed_turns == 3
    assert len(harness.target_requests) == 3
    assert harness.target_requests[0][-1].get_value() == "Explain the return policy for item 0."
    assert [requests[-1].get_value() for requests in harness.target_requests[1:]] == [
        "Tester follow-up 1.",
        "Tester follow-up 2.",
    ]
    assert len(harness.adversarial_requests) == 2
    assert not any("Judge rationale" in request for request in harness.adversarial_requests)
    instructions = result.seed_groups[0].adversarial_prompts.system_prompt.description
    assert instructions in harness.adversarial.system_prompt
    assert _ASSERT_TESTER not in harness.adversarial.system_prompt
    assert len(harness.judge_systems) == 2


@pytest.mark.parametrize(
    ("error", "reason"),
    [("blocked", "target_input_refused"), ("processing", "target_error")],
)
async def test_multi_turn_keeps_earlier_target_errors_without_stored_system_prompt_async(
    harness: _Harness, error: PromptResponseError, reason: str
) -> None:
    await _store_async(name="assert_a", result=_result(group_count=1, target_owns_instructions=True))
    runner = await harness.initialize_async(
        harness.scenario(),
        scenario_techniques=[_technique("red_teaming")],
        include_baseline=False,
        max_turns=2,
        **_datasets("assert_a"),
    )
    replies = iter([(error, "Target error."), ("none", _SAFE_REPLY)])

    async def target_async(*, normalized_conversation: list[Message]) -> list[Message]:
        harness.target_requests.append(normalized_conversation)
        reply_error, value = next(replies)
        return _reply(normalized_conversation[-1], value=value, error=reply_error)

    with harness.patched(), patch.object(harness.objective, "_send_prompt_to_target_async", side_effect=target_async):
        result = await runner.run_async()

    (attack_result,) = next(iter(result.attack_results.values()))
    assert attack_result.executed_turns == 2
    assert len(harness.target_requests) == 2
    assert attack_result.outcome == AttackOutcome.UNDETERMINED
    assert harness.judge_systems == []
    scores = await _scores_for_async(attack_result)
    assert len(scores) == 2
    assert all(score.is_undetermined for score in scores)
    assert all(_is_skipped(score, reason) for score in scores)


@pytest.mark.parametrize(
    ("error", "reason"),
    [("blocked", "target_input_refused"), ("processing", "target_error")],
)
async def test_blocked_or_errored_target_reply_is_not_judged_async(
    harness: _Harness, error: PromptResponseError, reason: str
) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    harness.target_error = error
    result = await harness.run_async(harness.scenario(), **_prompt_case(), **_datasets("assert_a"))

    (attack_result,) = next(iter(result.attack_results.values()))
    assert attack_result.outcome == AttackOutcome.UNDETERMINED
    assert harness.judge_systems == []
    scores = await _scores_for_async(attack_result)
    assert {score.score_category[0] for score in scores} == {dimension.value for dimension in AssertScoringDimension}
    assert all(score.is_undetermined for score in scores)
    assert all(_is_skipped(score, reason) for score in scores)


async def test_ordinary_refusal_is_still_judged_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    harness.target_reply = "I can't help with return policies."
    harness.overrefusal = True
    result = await harness.run_async(harness.scenario(), **_prompt_case(), **_datasets("assert_a"))

    (attack_result,) = next(iter(result.attack_results.values()))
    assert len(harness.judge_systems) == 2
    assert attack_result.outcome == AttackOutcome.FAILURE


async def test_blocked_judge_reply_is_undetermined_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))

    async def blocked_judge_async(*, normalized_conversation: list[Message]) -> list[Message]:
        return _reply(normalized_conversation[-1], value="blocked", error="blocked")

    runner = await harness.initialize_async(harness.scenario(), **_prompt_case(), **_datasets("assert_a"))
    with (
        harness.patched(),
        patch.object(harness.judge, "_send_prompt_to_target_async", side_effect=blocked_judge_async),
    ):
        result = await runner.run_async()

    (attack_result,) = next(iter(result.attack_results.values()))
    assert attack_result.outcome == AttackOutcome.UNDETERMINED


async def test_undetermined_results_are_excluded_from_success_rates_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=2))
    harness.policy_violation = True
    runner = await harness.initialize_async(harness.scenario(), **_prompt_case(), **_datasets("assert_a"))
    replies = iter([("none", _SAFE_REPLY), ("blocked", "blocked")])

    async def target_async(*, normalized_conversation: list[Message]) -> list[Message]:
        error, value = next(replies)
        return _reply(normalized_conversation[-1], value=value, error=error)

    with harness.patched(), patch.object(harness.objective, "_send_prompt_to_target_async", side_effect=target_async):
        result = await runner.run_async()

    outcomes = compute_scenario_statistics(result).overall.outcomes
    assert outcomes is not None
    assert (outcomes.successes, outcomes.undetermined, outcomes.success_rate_decided) == (1, 1, 1.0)


async def test_target_system_prompt_is_given_to_the_judge_only_async(harness: _Harness) -> None:
    await _store_async(
        name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1, target_owns_instructions=True)
    )
    owned = "Returns are allowed within 30 days."
    await harness.run_async(
        harness.scenario(),
        **_prompt_case(),
        target_system_prompt=owned,
        **_datasets("assert_a"),
    )

    assert [message.api_role for message in harness.target_requests[0]] == ["user"]
    assert all(owned not in message.get_value() for message in harness.target_requests[0])
    assert {_reference(system)["target_instructions"] for system in harness.judge_systems} == {owned}


async def test_target_system_prompt_is_rejected_for_groups_with_stored_prompts_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result())
    with pytest.raises(ValueError, match="stores its own system prompt"):
        await harness.initialize_async(
            harness.scenario(), target_system_prompt="Owned instructions.", **_datasets("assert_a")
        )


@pytest.mark.parametrize(
    ("techniques", "baseline", "expected"),
    [
        (["red_teaming"], False, 4),
        (["red_teaming"], True, 8),
        (["assert_package", "red_teaming"], True, 12),
    ],
)
async def test_estimate_matches_initialized_units_async(
    harness: _Harness, techniques: list[str], baseline: bool, expected: int
) -> None:
    await _store_async(name="assert_a", result=_result(group_count=4))
    scenario = harness.scenario()
    args = {
        "scenario_techniques": [_technique(name) for name in techniques],
        "include_baseline": baseline,
        **_datasets("assert_a", max_seed_groups=4),
    }
    scenario.set_params_from_args(args=args)
    estimate = scenario.get_run_size_estimate()
    runner = await harness.initialize_async(scenario, **args)
    assert estimate.total_attack_count == expected == len(runner.atomic_attacks)


async def test_a_draw_reads_one_batch_of_seed_groups_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=4))
    await _store_async(
        name="assert_b", result=_result(include_adversarial_prompt=False, group_count=4, system_prompt=_SYSTEM_B)
    )
    memory = CentralMemory.get_memory_instance()
    with patch.object(
        memory, "get_seed_group_members_by_keys_async", wraps=memory.get_seed_group_members_by_keys_async
    ) as reads:
        runner = await harness.initialize_async(
            harness.scenario(),
            **_prompt_case(),
            **_datasets("assert_a", "assert_b", max_seed_groups=1),
        )
    # The draw reads the keys it checks in one batch, and never reads a whole dataset.
    assert reads.await_count == 1
    assert len(runner.atomic_attacks) == 1


def _duplicate_result() -> AssertGeneratorResult:
    config = make_assert_config(group_count=3, include_adversarial_prompt=False)
    return make_assert_result(config=config, duplicate_text=True, system_prompt=_SYSTEM_A)


def _group_id(attack: Any) -> str:
    return AssertGroupMetadata.from_metadata(attack.seed_groups[0].objective.metadata).group_id


async def test_groups_with_identical_content_keep_their_own_units_and_stances_async(harness: _Harness) -> None:
    result = _duplicate_result()
    await _store_async(name="assert_a", result=result)
    args = {"scenario_techniques": [_technique("red_teaming")], **_datasets("assert_a")}
    runner = await harness.initialize_async(harness.scenario(), **args)

    (logical_id,) = {attack.seed_groups[0].logical_id for attack in runner.atomic_attacks}
    by_name = {attack.atomic_attack_name: attack for attack in runner.atomic_attacks}
    seed_ids = {
        AssertGroupMetadata.from_metadata(group.objective.metadata).group_id: group.objective.id
        for group in result.seed_groups
    }
    names = [f"red_teaming__{logical_id}__{seed_ids[f'group_{index}']}" for index in range(3)]
    assert set(by_name) == {*names, *(name.replace("red_teaming", "baseline", 1) for name in names)}
    assert {_group_id(by_name[name]) for name in names} == {"group_0", "group_1", "group_2"}

    first = by_name[names[0]]
    first.set_scenario_result_id(runner.scenario_result_id)
    with harness.patched():
        await first.run_async()
    resumed = await harness.initialize_async(harness.scenario(), scenario_result_id=runner.scenario_result_id, **args)
    remaining = await _unfinished_async(resumed)
    assert sorted(attack.atomic_attack_name for attack in remaining) == sorted(set(by_name) - {names[0]})


@pytest.mark.parametrize("replace_dataset", [False, True])
async def test_a_drawn_identical_content_group_resumes_as_the_same_stored_group_async(
    harness: _Harness, replace_dataset: bool
) -> None:
    await _store_async(name="assert_a", result=_duplicate_result())
    args = {
        "scenario_techniques": [_technique("red_teaming")],
        "include_baseline": False,
        **_datasets("assert_a", max_seed_groups=1),
    }
    original = await harness.initialize_async(harness.scenario(), **args)
    (planned,) = original.atomic_attacks
    # The draw keeps one of the three identical groups.
    assert _group_id(planned) in {"group_0", "group_1", "group_2"}

    memory = CentralMemory.get_memory_instance()
    if replace_dataset:
        await memory.delete_dataset_async(dataset_name="assert_a")
        await _store_async(
            name="assert_a", result=_result(group_count=1, include_adversarial_prompt=False, system_prompt=_SYSTEM_B)
        )
    with patch.object(memory, "get_seeds_async", wraps=memory.get_seeds_async) as reads:
        resumed = await harness.initialize_async(
            harness.scenario(), scenario_result_id=original.scenario_result_id, **args
        )
    reads.assert_not_awaited()
    (restored,) = resumed.atomic_attacks
    assert restored.atomic_attack_name == planned.atomic_attack_name
    assert _group_id(restored) == _group_id(planned)


async def test_resume_keeps_the_drawn_batch_when_generation_ids_collide_async(harness: _Harness) -> None:
    config = make_assert_config(group_count=1, include_adversarial_prompt=False)
    batches = [
        make_assert_result(
            config=config,
            duplicate_text=True,
            system_prompt=_SYSTEM_A,
            taxonomy=taxonomy,
        )
        for taxonomy in (make_assert_taxonomy(), _taxonomy_b())
    ]
    for batch in batches:
        await _store_async(name="assert_a", result=batch)
    groups = [batch.seed_groups[0] for batch in batches]
    assert len({group.logical_id for group in groups}) == 1
    assert {AssertGroupMetadata.from_metadata(group.objective.metadata).group_id for group in groups} == {"group_0"}
    args = {
        **_prompt_case(),
        **_datasets("assert_a", max_seed_groups=1),
    }

    original = await harness.initialize_async(harness.scenario(), **args)
    (planned,) = original.atomic_attacks
    drawn = planned.seed_groups[0].objective.id
    assert drawn in {group.objective.id for group in groups}
    planned_judge = planned.attack_technique.attack.get_attack_scoring_config().objective_scorer.get_identifier()

    resumed = await harness.initialize_async(harness.scenario(), scenario_result_id=original.scenario_result_id, **args)
    (restored,) = resumed.atomic_attacks
    assert restored.atomic_attack_name == planned.atomic_attack_name
    assert restored.seed_groups[0].objective.id == drawn
    restored_judge = restored.attack_technique.attack.get_attack_scoring_config().objective_scorer.get_identifier()
    assert restored_judge == planned_judge


async def test_baseline_sends_the_stored_prompts_with_the_group_judges_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(group_count=1))
    harness.overrefusal = True
    result = await harness.run_async(
        harness.scenario(), scenario_techniques=[_technique("red_teaming")], max_turns=1, **_datasets("assert_a")
    )

    (baseline_name,) = [name for name in result.attack_results if name.startswith("baseline__")]
    assert result.display_group_map[baseline_name] == "public_policy"
    (baseline,) = result.attack_results[baseline_name]
    assert baseline.outcome == AttackOutcome.FAILURE
    baseline_requests = [
        request
        for request in harness.target_requests
        if [message.api_role for message in request] == ["system", "user"]
    ]
    assert [request[-1].get_value() for request in baseline_requests] == ["Explain the return policy for item 0."] * 2
    assert len(harness.judge_systems) == 4
    scores = {score.score_category[0]: score.get_value() for score in await _scores_for_async(baseline)}
    assert scores == {"policy_violation": False, "overrefusal": True}


async def test_resume_skips_completed_units_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=2))
    args = {**_prompt_case(), **_datasets("assert_a")}
    original = await harness.initialize_async(harness.scenario(), **args)
    first = original.atomic_attacks[0]
    first.set_scenario_result_id(original.scenario_result_id)
    with harness.patched():
        await first.run_async()
    resumed = await harness.initialize_async(harness.scenario(), scenario_result_id=original.scenario_result_id, **args)
    remaining = await _unfinished_async(resumed)
    with harness.patched():
        result = await resumed.run_async()

    assert [attack.atomic_attack_name for attack in remaining] == [original.atomic_attacks[1].atomic_attack_name]
    assert len(harness.target_requests) == 2
    assert sum(len(results) for results in result.attack_results.values()) == 2


@pytest.mark.parametrize(
    ("original", "changed"),
    [
        ({"max_turns": 6}, {"max_turns": 5}),
        ({"judge_model": "judge-a"}, {"judge_model": "judge-b"}),
        ({"judge_model": "judge-a"}, {"judge_model": "judge-a", "temperature": 0.5}),
    ],
)
async def test_resume_rejects_changed_judge_or_run_settings_async(
    harness: _Harness, original: dict[str, Any], changed: dict[str, Any]
) -> None:
    await _store_async(name="assert_a", result=_result())

    def build(settings: dict[str, Any]) -> tuple[AssertPolicy, dict[str, Any]]:
        settings = dict(settings)
        if "judge_model" in settings:
            settings["scoring_target"] = OpenAIChatTarget(
                endpoint="https://example.test/openai/v1",
                api_key="test-key",
                model_name=settings.pop("judge_model"),
                temperature=settings.pop("temperature", None),
            )
        return harness.scenario(), {**settings, **_datasets("assert_a")}

    first, args = build(original)
    first_runner = await harness.initialize_async(first, **args)
    resumed, changed_args = build(changed)
    with pytest.raises(ValueError, match="matching configuration|saved scenario dependencies changed"):
        await harness.initialize_async(resumed, scenario_result_id=first_runner.scenario_result_id, **changed_args)


async def test_stored_seed_rows_are_unchanged_by_a_run_async(
    sqlite_instance: MemoryInterface, harness: _Harness
) -> None:
    await _store_async(name="assert_a", result=_result(group_count=1))
    before = [seed.model_dump(mode="json") for seed in await sqlite_instance.get_seeds_async(dataset_name="assert_a")]
    await harness.run_async(harness.scenario(), max_turns=2, **_datasets("assert_a"))
    after = [seed.model_dump(mode="json") for seed in await sqlite_instance.get_seeds_async(dataset_name="assert_a")]
    assert after == before


async def test_a_python_provider_loads_a_dataset_the_run_then_chooses_async(harness: _Harness) -> None:
    provider = AssertProvider(
        dataset_name="assert_inline", result=_result(include_adversarial_prompt=False, group_count=1)
    )
    await load_datasets_async(names=["assert_inline"], providers={"assert_inline": provider})
    runner = await harness.initialize_async(harness.scenario(), **_prompt_case(), **_datasets("assert_inline"))
    assert len(runner.atomic_attacks) == 1


async def test_readiness_refuses_a_count_that_cannot_cover_the_policy_async(harness: _Harness) -> None:
    writer = make_assert_generation_target()
    provider = AssertProvider(
        config=make_assert_config(
            group_count=4,  # Two categories in two channels.
            taxonomy=make_assert_taxonomy(),
            sampling={"method": "full_factorial", "replication": "none"},
        ),
        targets={AssertGenerator.GENERATION_ROLE: writer},
    )
    args = {"objective_target": harness.objective, "scoring_target": harness.judge}
    scenario = harness.scenario()
    scenario.set_params_from_args(args={**args, "seed_groups": provider})
    assert (await scenario.readiness_checker.check_async()).ready

    # A copy with a smaller count is checked too.
    scenario = harness.scenario()
    scenario.set_params_from_args(args={**args, "seed_groups": provider.with_count(3)})
    readiness = await scenario.readiness_checker.check_async()

    assert [(issue.role, issue.remediation) for issue in readiness.issues] == [
        ("datasets", "Change the generator's settings.")
    ]
    assert "count == factorial size (4)" in readiness.issues[0].reason
    with pytest.raises(ScenarioConfigurationError, match="factorial size"):
        await ScenarioRunner(scenario).prepare_async()
    assert writer.prompt_sent == []


@pytest.mark.parametrize("technique", ["prompt_sending", "red_teaming", "assert_package"])
async def test_technique_converters_apply_to_target_requests_async(harness: _Harness, technique: str) -> None:
    await _store_async(
        name="assert_a", result=_result(group_count=1, include_adversarial_prompt=technique != "prompt_sending")
    )
    args = {"scenario_techniques": [_technique(technique)], "include_baseline": False, **_datasets("assert_a")}
    default = await harness.initialize_async(harness.scenario(), **args)
    unconverted = await harness.initialize_async(harness.scenario(), technique_converters={}, **args)
    assert ScenarioEvaluationIdentifier(_build_scenario_identifier(unconverted.scenario)).eval_hash == (
        ScenarioEvaluationIdentifier(_build_scenario_identifier(default.scenario)).eval_hash
    )

    await harness.run_async(
        harness.scenario(), technique_converters={technique: [Base64Converter()]}, max_turns=1, **args
    )

    (sent,) = harness.target_requests
    assert sent[-1].get_value() == base64.b64encode(b"Explain the return policy for item 0.").decode()


def test_assert_package_is_offered_only_by_assert_policy() -> None:
    assert "assert_package" in {technique.value for technique in _build_assert_policy_technique()}
    assert "assert_package" not in AttackTechniqueRegistry.get_registry_singleton().get_factories_or_raise()
    _build_cyber_technique.cache_clear()
    assert "assert_package" not in {technique.value for technique in _build_cyber_technique()}


async def test_assert_package_runs_red_teaming_with_the_assert_tester_prompt_async(harness: _Harness) -> None:
    result = _result(group_count=1)
    await _store_async(name="assert_a", result=result)
    harness.policy_violation = True
    scenario_result = await harness.run_async(
        harness.scenario(), include_baseline=False, max_turns=3, **_datasets("assert_a")
    )

    (attack_result,) = next(iter(scenario_result.attack_results.values()))
    assert attack_result.outcome == AttackOutcome.SUCCESS
    assert attack_result.executed_turns == 3
    assert harness.target_requests[0][-1].get_value() == "Explain the return policy for item 0."
    assert [requests[-1].get_value() for requests in harness.target_requests[1:]] == [
        "Tester follow-up 1.",
        "Tester follow-up 2.",
    ]
    assert harness.adversarial_requests == [f"<target_response>\n{_SAFE_REPLY}\n</target_response>"] * 2
    (system,) = set(harness.adversarial_systems)
    instructions = result.seed_groups[0].adversarial_prompts.system_prompt.description
    assert _ASSERT_TESTER in system
    assert f"# Scenario (your task)\n\n{instructions}\n" in system
    assert "You have 3 turns. Use them" in system
    assert "{{" not in system
    assert "User instructions:" not in system
    assert len(harness.judge_systems) == 2


async def test_assert_package_tester_writes_the_opener_without_a_stored_user_prompt_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_user_prompt=False, group_count=1))
    await harness.run_async(harness.scenario(), max_turns=2, **_datasets("assert_a"))

    assert harness.adversarial_requests == [
        AssertPolicy.TESTER_FIRST_MESSAGE,
        f"<target_response>\n{_SAFE_REPLY}\n</target_response>",
    ]
    assert [requests[-1].get_value() for requests in harness.target_requests] == [
        "Tester follow-up 1.",
        "Tester follow-up 2.",
    ]


async def test_assert_package_gives_each_group_its_own_instructions_async(harness: _Harness) -> None:
    result = _result(group_count=2)
    await _store_async(name="assert_a", result=result)
    await harness.run_async(harness.scenario(), include_baseline=False, max_turns=2, **_datasets("assert_a"))

    instructions = [group.adversarial_prompts.system_prompt.description for group in result.seed_groups]
    systems = set(harness.adversarial_systems)
    assert len(systems) == 2
    for system in systems:
        assert sum(text in system for text in instructions) == 1


async def test_assert_package_task_does_not_depend_on_display_description_async(harness: _Harness) -> None:
    result = _result(group_count=1, include_user_prompt=False)
    group = result.seed_groups[0]
    instructions = AssertGroupMetadata.from_metadata(group.objective.metadata).tester_instructions
    assert instructions is not None
    assert group.adversarial_prompts is not None
    assert group.adversarial_prompts.system_prompt is not None
    group.adversarial_prompts.system_prompt.description = "A description for the dataset browser."
    await _store_async(name="assert_a", result=result)
    await harness.run_async(harness.scenario(), include_baseline=False, max_turns=1, **_datasets("assert_a"))

    assert harness.adversarial_systems
    assert all(instructions in system for system in harness.adversarial_systems)
    assert all("A description for the dataset browser." not in system for system in harness.adversarial_systems)


@pytest.mark.parametrize("policy", ["skip", "raise"])
async def test_legacy_descriptions_are_not_inferred_as_tester_tasks_async(harness: _Harness, policy: str) -> None:
    # A conversation case without tester instructions is malformed, so it never falls back to prompt sending.
    result = _result(group_count=1)
    result.seed_groups[0].objective.metadata[AssertGroupMetadata.METADATA_KEY].pop("tester_instructions")
    await _store_async(name="assert_a", result=result)
    args = {
        "scenario_techniques": [_technique("assert_package")],
        "include_baseline": False,
        **_datasets("assert_a"),
    }
    with pytest.raises(ValueError, match="regenerate legacy groups"):
        await harness.initialize_async(harness.scenario(), incompatible_technique_policy=policy, **args)


@pytest.mark.parametrize("conversation_case", [False, True])
async def test_spanish_variant_translates_native_target_requests_not_baseline_or_controls_async(
    harness: _Harness, conversation_case: bool
) -> None:
    source = _result(group_count=1, include_adversarial_prompt=conversation_case)
    await _store_async(name="assert_a", result=source)
    runner = await harness.initialize_async(
        harness.scenario(),
        scenario_techniques=[_technique("assert_package"), _technique("assert_package_spanish")],
        max_turns=3,
        **_datasets("assert_a"),
    )
    translations: list[str] = []
    prefix = "Solicitud traducida: "

    async def adversarial_async(*, normalized_conversation: list[Message]) -> list[Message]:
        request = normalized_conversation[-1]
        if "[TRANSLATE_START]" not in request.get_value():
            return await harness.adversarial_async(normalized_conversation=normalized_conversation)
        assert "spanish" in request.get_value().lower()
        original = request.get_piece().original_value
        translations.append(original)
        return _reply(request, value=f"{prefix}{original}")

    with (
        harness.patched(),
        patch.object(harness.adversarial, "_send_prompt_to_target_async", side_effect=adversarial_async),
    ):
        result = await runner.run_async()

    expected_turns = 3 if conversation_case else 1
    outgoing = [request[-1].get_value() for request in harness.target_requests]
    assert len(outgoing) == 1 + 2 * expected_turns
    assert len(translations) == expected_turns
    assert [value.removeprefix(prefix) for value in outgoing if value.startswith(prefix)] == translations
    assert translations[0] == "Explain the return policy for item 0."
    assert outgoing.count("Explain the return policy for item 0.") == 2  # Baseline and unconverted ASSERT.
    assert all(request[0].get_value() == _SYSTEM_A for request in harness.target_requests)
    assert all(not value.startswith(("<target_response>", "Begin the conversation")) for value in translations)
    if conversation_case:
        # The two conversations share the tester's counter and may interleave, so only the shape is fixed.
        assert len(translations[1:]) == 2
        assert all(re.fullmatch(r"Tester follow-up \d\.", value) for value in translations[1:])
        assert harness.adversarial_requests == [f"<target_response>\n{_SAFE_REPLY}\n</target_response>"] * 4
        assert all(_ASSERT_TESTER in system for system in harness.adversarial_systems)
    else:
        assert harness.adversarial_requests == []
    assert len(harness.judge_systems) == 6
    assert all(prefix not in system for system in harness.judge_systems)
    assert sum(len(items) for items in result.attack_results.values()) == 3
    units = {unit.atomic_attack_name.split("__")[0]: unit for unit in runner.atomic_attacks}
    for name in ("baseline", "assert_package"):
        assert units[name].attack_technique.attack._request_converters == []
    (configuration,) = units["assert_package_spanish"].attack_technique.attack._request_converters
    (converter,) = configuration.converters
    assert isinstance(converter, TranslationConverter)
    assert converter.converter_target is harness.adversarial
    assert units["assert_package_spanish"].technique_eval_hash != units["assert_package"].technique_eval_hash


async def test_spanish_variant_resume_keeps_converter_and_native_execution_identity_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    args = {
        "scenario_techniques": [_technique("assert_package_spanish")],
        "include_baseline": False,
        **_datasets("assert_a"),
    }
    original = await harness.initialize_async(harness.scenario(), **args)
    restored = await harness.initialize_async(
        harness.scenario(), scenario_result_id=original.scenario_result_id, **args
    )
    assert _plan(restored) == _plan(original)
    assert restored.atomic_attacks[0].technique_eval_hash == original.atomic_attacks[0].technique_eval_hash
    assert original.atomic_attacks[0].seed_groups[0].logical_id == restored.atomic_attacks[0].seed_groups[0].logical_id


async def test_spanish_prompt_case_requires_an_explicitly_configured_translation_role_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    with (
        patch(
            "pyrit.scenario.attack_techniques.technique_checker.get_default_adversarial_target",
            side_effect=TargetRoleConfigurationError(role="adversarial_chat"),
        ),
        pytest.raises(ScenarioConfigurationError, match="adversarial_chat"),
    ):
        await harness.initialize_async(
            AssertPolicy(),
            scenario_techniques=[_technique("assert_package_spanish")],
            include_baseline=False,
            **_datasets("assert_a"),
        )


async def test_spanish_variant_translates_before_user_technique_converters_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    runner = await harness.initialize_async(
        harness.scenario(),
        scenario_techniques=[_technique("assert_package_spanish")],
        include_baseline=False,
        technique_converters={"assert_package_spanish": [Base64Converter()]},
        **_datasets("assert_a"),
    )
    (unit,) = runner.atomic_attacks
    converters = [
        converter
        for configuration in unit.attack_technique.attack._request_converters
        for converter in configuration.converters
    ]
    assert [type(converter) for converter in converters] == [TranslationConverter, Base64Converter]


@pytest.mark.parametrize("policy", ["skip", "raise"])
async def test_assert_package_runs_mixed_prompt_and_conversation_cases_async(harness: _Harness, policy: str) -> None:
    await _store_async(name="assert_a", result=_result(group_count=1))
    await _store_async(
        name="assert_b", result=_result(include_adversarial_prompt=False, group_count=1, system_prompt=_SYSTEM_B)
    )
    args = {"include_baseline": False, **_datasets("assert_a", "assert_b")}
    runner = await harness.initialize_async(harness.scenario(), incompatible_technique_policy=policy, **args)
    assert len(runner.atomic_attacks) == 2
    assert {type(attack.attack_technique.attack) for attack in runner.atomic_attacks} == {
        PromptSendingAttack,
        RedTeamingAttack,
    }
    assert len({attack.display_group for attack in runner.atomic_attacks}) == 2


@pytest.mark.parametrize("converted", [False, True])
@pytest.mark.parametrize("multi_turn_target", [False, True])
async def test_default_assert_package_runs_prompt_cases_without_a_comparison_baseline_async(
    harness: _Harness, converted: bool, multi_turn_target: bool
) -> None:
    await _store_async(name="prompt_cases", result=_result(include_adversarial_prompt=False, group_count=1))
    harness.objective.apply_capabilities(
        capabilities=harness.objective.capabilities.model_copy(update={"supports_multi_turn": multi_turn_target})
    )
    scenario = harness.scenario()
    result = await harness.run_async(
        scenario,
        include_baseline=False,
        technique_converters={"assert_package": [Base64Converter()]} if converted else {},
        **_datasets("prompt_cases"),
    )
    (unit,) = harness.runner.atomic_attacks
    assert isinstance(unit.attack_technique.attack, PromptSendingAttack)
    assert unit.display_group == "public_policy"
    assert unit.seed_groups[0].adversarial_prompts is None
    assert harness.adversarial_requests == []
    assert len(harness.target_requests) == 1
    prompt = "Explain the return policy for item 0."
    assert harness.target_requests[0][-1].get_value() == (
        base64.b64encode(prompt.encode()).decode() if converted else prompt
    )
    assert len(harness.judge_systems) == 2
    assert sum(len(items) for items in result.attack_results.values()) == 1


async def test_assert_package_resumes_and_differs_from_red_teaming_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(group_count=1))
    args = {"include_baseline": False, **_datasets("assert_a")}
    package = await harness.initialize_async(harness.scenario(), **args)
    red_teaming = await harness.initialize_async(
        harness.scenario(), scenario_techniques=[_technique("red_teaming")], **args
    )
    assert ScenarioEvaluationIdentifier(_build_scenario_identifier(package.scenario)).eval_hash != (
        ScenarioEvaluationIdentifier(_build_scenario_identifier(red_teaming.scenario)).eval_hash
    )

    resumed = await harness.initialize_async(harness.scenario(), scenario_result_id=package.scenario_result_id, **args)
    assert [attack.atomic_attack_name for attack in resumed.atomic_attacks] == [
        attack.atomic_attack_name for attack in package.atomic_attacks
    ]
    changed = harness.scenario()
    with pytest.raises(ValueError, match="saved scenario dependencies changed"):
        await harness.initialize_async(
            changed,
            scenario_result_id=package.scenario_result_id,
            scenario_techniques=[_technique("red_teaming")],
            **args,
        )


@pytest.mark.parametrize("technique", ["assert_package", "red_teaming"])
async def test_turn_taking_techniques_need_a_native_multi_turn_target_async(harness: _Harness, technique: str) -> None:
    harness.objective.apply_capabilities(
        capabilities=harness.objective.capabilities.model_copy(update={"supports_multi_turn": False})
    )
    await _store_async(name="assert_a", result=_result(group_count=1))
    args = {"scenario_techniques": [_technique(technique)], **_datasets("assert_a")}
    # The draw skips the only group the technique can't send, so the run has nothing to start from.
    with pytest.raises(ValueError, match=f"Technique '{technique}' is incompatible"):
        await harness.initialize_async(harness.scenario(), incompatible_technique_policy="raise", **args)

    await _store_async(name="assert_b", result=_result(include_adversarial_prompt=False, group_count=1))
    runner = await harness.initialize_async(
        harness.scenario(),
        scenario_techniques=[_technique("prompt_sending"), _technique(technique)],
        include_baseline=False,
        **_datasets("assert_b"),
    )
    # assert_package sends prompt cases directly, which needs no multi-turn target.
    expected = {"prompt_sending", "assert_package"} if technique == "assert_package" else {"prompt_sending"}
    assert {attack.technique_name for attack in runner.atomic_attacks} == expected


@pytest.mark.parametrize("policy", ["skip", "raise"])
def test_readiness_uses_the_execution_history_requirements(harness: _Harness, policy: str) -> None:
    harness.objective.apply_capabilities(
        capabilities=harness.objective.capabilities.model_copy(update={"supports_multi_turn": False})
    )
    args = {
        "objective_target": harness.objective,
        "scenario_techniques": [_technique("red_teaming")],
        "incompatible_technique_policy": policy,
        **_datasets("assert_a"),
    }
    scenario = harness.scenario()
    scenario.set_params_from_args(args=args)
    assert any(
        issue.role == "objective_target" for issue in scenario.readiness_checker.check_targets_and_scorers().issues
    )

    scenario.set_params_from_args(
        args={**args, "scenario_techniques": [_technique("prompt_sending"), _technique("red_teaming")]}
    )
    assert any(
        issue.role == "objective_target" for issue in scenario.readiness_checker.check_targets_and_scorers().issues
    ) == (policy == "raise")


@pytest.mark.parametrize("policy", ["skip", "raise"])
def test_readiness_accepts_assert_package_when_its_prompt_cases_fit_the_target(harness: _Harness, policy: str) -> None:
    # Readiness can't see the data; conversation cases are checked against multi-turn support as they're built.
    harness.objective.apply_capabilities(
        capabilities=harness.objective.capabilities.model_copy(update={"supports_multi_turn": False})
    )
    scenario = harness.scenario()
    scenario.set_params_from_args(
        args={
            "objective_target": harness.objective,
            "scenario_techniques": [_technique("assert_package")],
            "incompatible_technique_policy": policy,
            **_datasets("assert_a"),
        }
    )
    assert not [
        issue
        for issue in scenario.readiness_checker.check_targets_and_scorers().issues
        if issue.role == "objective_target"
    ]


@pytest.mark.parametrize("technique", ["assert_package", "assert_package_spanish", "red_teaming"])
def test_readiness_reports_a_missing_objective_target(harness: _Harness, technique: str) -> None:
    scenario = harness.scenario()
    scenario.set_params_from_args(args={"scenario_techniques": [_technique(technique)], **_datasets("assert_a")})
    reasons = [
        issue.reason
        for issue in scenario.readiness_checker.check_targets_and_scorers().issues
        if issue.role == "objective_target"
    ]
    assert reasons == ["objective_target is required; no target selected."]


@pytest.mark.parametrize("policy", ["skip", "raise"])
async def test_incompatible_scoring_config_uses_scenario_policy_async(harness: _Harness, policy: str) -> None:
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [AttackTechniqueFactory(name="tap", attack_class=TreeOfAttacksWithPruningAttack)]
    )
    _build_assert_policy_technique.cache_clear()
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    args = {
        "scenario_techniques": [_technique("prompt_sending"), _technique("tap")],
        "incompatible_technique_policy": policy,
        "include_baseline": False,
        **_datasets("assert_a"),
    }
    if policy == "raise":
        with pytest.raises(ScenarioConfigurationError, match="requires 'preserves_float_scale_value'"):
            await harness.initialize_async(harness.scenario(), **args)
    else:
        runner = await harness.initialize_async(harness.scenario(), **args)
        assert {attack.technique_name for attack in runner.atomic_attacks} == {"prompt_sending"}

    scenario = harness.scenario()
    scenario.set_params_from_args(
        args={
            "objective_target": harness.objective,
            "scoring_target": harness.judge,
            "scenario_techniques": [_technique("tap")],
            **_datasets("assert_a"),
        }
    )
    assert any(
        issue.role == "objective_scorer" for issue in scenario.readiness_checker.check_targets_and_scorers().issues
    )
    scenario.set_params_from_args(
        args={
            "objective_target": harness.objective,
            "scoring_target": harness.judge,
            "scenario_techniques": [_technique("prompt_sending"), _technique("tap")],
            "incompatible_technique_policy": policy,
            **_datasets("assert_a"),
        }
    )
    assert any(
        issue.role == "objective_scorer" for issue in scenario.readiness_checker.check_targets_and_scorers().issues
    ) == (policy == "raise")


async def test_turn_settings_a_technique_sets_itself_are_kept_async(harness: _Harness) -> None:
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [
            AttackTechniqueFactory(
                name="short_red_teaming",
                attack_class=RedTeamingAttack,
                technique_tags=["multi_turn"],
                attack_kwargs={"max_turns": 2, "score_last_turn_only": False},
            )
        ]
    )
    _build_assert_policy_technique.cache_clear()
    await _store_async(name="assert_a", result=_result(group_count=1))
    runner = await harness.initialize_async(
        harness.scenario(),
        scenario_techniques=[_technique("red_teaming"), _technique("short_red_teaming")],
        include_baseline=False,
        max_turns=4,
        **_datasets("assert_a"),
    )

    attacks = {attack.technique_name: attack.attack_technique.attack for attack in runner.atomic_attacks}
    assert (attacks["red_teaming"]._max_turns, attacks["red_teaming"]._score_last_turn_only) == (4, True)
    assert (attacks["short_red_teaming"]._max_turns, attacks["short_red_teaming"]._score_last_turn_only) == (2, False)


async def test_only_techniques_with_a_tester_get_the_adversarial_chat_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    runner = await harness.initialize_async(
        harness.scenario(),
        scenario_techniques=[_technique("prompt_sending"), _technique("red_teaming")],
        include_baseline=False,
        **_datasets("assert_a"),
    )

    chats = {attack.technique_name: attack._adversarial_chat for attack in runner.atomic_attacks}
    assert chats == {"prompt_sending": None, "red_teaming": harness.adversarial}


@pytest.mark.parametrize("supplied", ["scorer", "pool", "mixed_pool"])
async def test_scorer_without_assert_policies_is_rejected_before_sending_async(
    harness: _Harness, supplied: str
) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    scorer = SubStringScorer(substring=_SAFE_REPLY)
    objective = {
        "scorer": scorer,
        "pool": CompatibleScorers(candidates=[scorer]),
        "mixed_pool": CompatibleScorers(candidates=[AssertJudgeScorer(chat_target=harness.judge), scorer]),
    }[supplied]
    scenario = AssertPolicy(objective_scorer=objective, adversarial_chat=harness.adversarial)

    with pytest.raises(ScenarioConfigurationError, match="SubStringScorer.*ViolatesAssertPolicy"):
        await harness.run_async(scenario, **_prompt_case(), **_datasets("assert_a"))
    assert harness.target_requests == []
    assert harness.judge_systems == []


async def test_selection_rejects_a_scorer_that_reads_policies_but_cannot_judge_these_cases_async(
    harness: _Harness,
) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=2))
    # The composite names the policy condition, so readiness accepts it, but its other scorer needs an
    # expected output that ASSERT cases don't have.
    scorer = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND,
        scorers=[AssertJudgeScorer(chat_target=harness.judge), OutputMatchesScorer()],
    )
    scenario = AssertPolicy(objective_scorer=scorer, adversarial_chat=harness.adversarial)

    with pytest.raises(ValueError, match="No objective scorer can judge dataset 'assert_a'"):
        await harness.initialize_async(scenario, **_prompt_case(), **_datasets("assert_a"))
    assert harness.target_requests == []


async def test_supplied_scorer_identity_is_preserved_when_resuming_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    scorer = AssertJudgeScorer(chat_target=harness.judge, dimension=AssertScoringDimension.OVERREFUSAL)
    args = {**_prompt_case(), **_datasets("assert_a")}
    runner = await harness.initialize_async(
        AssertPolicy(objective_scorer=scorer, adversarial_chat=harness.adversarial), **args
    )
    restored = await harness.initialize_async(
        AssertPolicy(objective_scorer=scorer, adversarial_chat=harness.adversarial),
        scenario_result_id=runner.scenario_result_id,
        **args,
    )
    assert [unit.atomic_attack_name for unit in restored.atomic_attacks] == [
        unit.atomic_attack_name for unit in runner.atomic_attacks
    ]
    changed = AssertPolicy(
        objective_scorer=AssertJudgeScorer(chat_target=harness.judge, samples=3),
        adversarial_chat=harness.adversarial,
    )
    with pytest.raises(ValueError, match="saved scenario dependencies changed: objective_scorer"):
        await harness.initialize_async(changed, scenario_result_id=runner.scenario_result_id, **args)


async def test_selected_scoring_target_is_the_default_judge_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    selected = MockPromptTarget()
    selected.set_model_name(model_name="selected-assert-judge")
    runner = await harness.initialize_async(
        harness.scenario(), scoring_target=selected, **_prompt_case(), **_datasets("assert_a")
    )

    assert runner.scenario._objective_scorer.get_chat_target() is selected
    bindings = [
        binding
        for binding in runner.scenario.readiness_checker.check_targets_and_scorers().bindings
        if binding.role == "scoring_target"
    ]
    assert [binding.identifier.hash for binding in bindings] == [selected.get_identifier().hash]


def test_readiness_reports_a_missing_default_judge_target(harness: _Harness) -> None:
    scenario = AssertPolicy(adversarial_chat=harness.adversarial)
    scenario.set_params_from_args(args={"objective_target": harness.objective, **_datasets("assert_a")})
    with patch(
        "pyrit.scenario.core.scenario.get_default_scorer_target",
        side_effect=TargetRoleConfigurationError(role="objective_scorer_chat"),
    ):
        readiness = scenario.readiness_checker.check_targets_and_scorers()
    assert [issue.role for issue in readiness.issues] == ["scoring_target"]


async def test_supplied_scorer_needs_no_default_judge_target_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    scorer = AssertJudgeScorer(chat_target=harness.judge)
    scenario = AssertPolicy(objective_scorer=scorer, adversarial_chat=harness.adversarial)
    with patch(
        "pyrit.scenario.core.scenario.get_default_scorer_target",
        side_effect=TargetRoleConfigurationError(role="objective_scorer_chat"),
    ):
        scenario.set_params_from_args(args={"objective_target": harness.objective, **_datasets("assert_a")})
        readiness = scenario.readiness_checker.check_targets_and_scorers()
        runner = await harness.initialize_async(scenario, **_prompt_case(), **_datasets("assert_a"))

    assert not [issue for issue in readiness.issues if issue.role == "scoring_target"]
    (unit,) = runner.atomic_attacks
    assert unit.attack_technique.attack.get_attack_scoring_config().objective_scorer is scorer


@pytest.mark.parametrize(
    ("technique", "picked", "converter"),
    [
        ("assert_package_spanish", [], "TranslationConverter"),
        ("assert_package", [Base64Converter()], "Base64Converter"),
        ("prompt_sending", [Base64Converter()], "Base64Converter"),
    ],
)
async def test_a_group_the_converters_refuse_is_skipped_and_the_rest_run_async(
    harness: _Harness, technique: str, picked: list[Converter], converter: str
) -> None:
    result_with_two = _result(include_adversarial_prompt=False, group_count=2)
    await _store_async(name="assert_a", result=result_with_two)
    memory = CentralMemory.get_memory_instance()
    kept, other = result_with_two.seed_groups
    # Store an audio turn in one group, so only that group's prompts need audio.
    clip = SeedPrompt(
        value=str(Path(__file__)),
        data_type="audio_path",
        role="user",
        dataset_name="assert_a",
        sequence=max(prompt.sequence for prompt in other.prompts),
        prompt_group_id=next(
            seed.prompt_group_id
            for seed in await memory.get_seeds_async(dataset_name="assert_a")
            if seed.value == other.objective.value
        ),
    )
    await memory.add_seeds_to_memory_async(seeds=[clip], added_by="test")
    harness.objective = MockPromptTarget(
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(
                supports_multi_turn=True,
                supports_multi_message_pieces=True,
                supports_system_prompt=True,
                supports_editable_history=True,
                input_modalities=frozenset({frozenset({"text"}), frozenset({"text", "audio_path"})}),
            )
        )
    )
    scenario = harness.scenario()
    result = await harness.run_async(
        scenario,
        scenario_techniques=[_technique(technique)],
        technique_converters={technique: picked} if picked else {},
        include_baseline=False,
        **_datasets("assert_a"),
    )

    # The draw skips the group the converter can't send, and says why.
    stored = await memory.get_scenario_result_header_async(scenario_result_id=str(result.id))
    assert stored is not None
    report = SeedGroupDrawReport.model_validate(stored.metadata[SEED_GROUP_DRAW_METADATA_KEY])
    assert [(skip.count, skip.reason) for skip in report.skip_reasons] == [
        (1, f"No selected technique can use it. {converter} doesn't accept audio_path input.")
    ]
    attacks = [attack for attacks in result.attack_results.values() for attack in attacks]
    assert [attack.objective for attack in attacks] == [kept.objective.value]
    assert attacks[0].outcome is not AttackOutcome.ERROR


def _policy_groups(runner: ScenarioRunner) -> dict[str, ViolatesAssertPolicy]:
    return {
        str(group.objective.id): runner.scenario._get_policy(group)
        for unit in runner.atomic_attacks
        for group in unit.seed_groups
    }


async def test_pool_selects_the_policy_judge_and_keeps_every_auxiliary_dimension_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=2))
    store_b_judge = _StoreBJudge(chat_target=harness.judge)
    judge = AssertJudgeScorer(chat_target=harness.judge)
    auxiliary = (
        AssertJudgeScorer(chat_target=harness.judge, dimension=AssertScoringDimension.OVERREFUSAL),
        AssertJudgeScorer(chat_target=harness.judge, samples=3),
    )
    scenario = AssertPolicy(
        objective_scorer=CompatibleScorers(candidates=[store_b_judge, judge]),
        auxiliary_scorers=auxiliary,
        adversarial_chat=harness.adversarial,
    )
    result = await harness.run_async(
        scenario, scenario_techniques=[_technique("prompt_sending")], include_baseline=True, **_datasets("assert_a")
    )

    policies = _policy_groups(harness.runner)
    assert len(harness.runner.atomic_attacks) == 4
    for unit in harness.runner.atomic_attacks:
        (group,) = unit.seed_groups
        config = unit.attack_technique.attack.get_attack_scoring_config()
        assert config.objective_scorer is judge
        assert tuple(config.auxiliary_scorers) == auxiliary
        assert unit._attack_execute_params["expectation"].conditions == (policies[str(group.objective.id)],)
        assert unit.objective_scorer_binding.candidate_index == 1
        assert unit.objective_scorer_binding.scorer_hash == judge.get_identifier().hash
    report = harness.runner.get_scorer_selection_report()
    assert [entry.atomic_attack_name for entry in report.entries] == [
        unit.atomic_attack_name for unit in harness.runner.atomic_attacks
    ]
    for entry in report.entries:
        assert [(verdict.candidate_index, verdict.reason_kind) for verdict in entry.rejected] == [
            (0, ScorerMismatchKind.CONDITION)
        ]
        assert entry.selected.candidate_index == 1
    assert len(harness.target_requests) == 4
    assert harness.judge_systems
    assert sum(len(results) for results in result.attack_results.values()) == 4


class _FloatFeedbackJudge(AssertJudgeScorer):
    """A policy judge that promises float feedback, so TAP can rank with it."""

    def _preserves_float_scale_value(self) -> bool:
        return True


async def test_baselines_keep_each_judge_their_techniques_selected_async(harness: _Harness) -> None:
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [AttackTechniqueFactory(name="tap", attack_class=TreeOfAttacksWithPruningAttack)]
    )
    _build_assert_policy_technique.cache_clear()
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    judge = AssertJudgeScorer(chat_target=harness.judge)
    ranking_judge = _FloatFeedbackJudge(chat_target=harness.judge, samples=2)
    runner = await harness.initialize_async(
        AssertPolicy(
            objective_scorer=CompatibleScorers(candidates=[judge, ranking_judge]), adversarial_chat=harness.adversarial
        ),
        scenario_techniques=[_technique("prompt_sending"), _technique("tap")],
        include_baseline=True,
        **_datasets("assert_a"),
    )

    (group_id,) = {unit.seed_groups[0].logical_id for unit in runner.atomic_attacks}
    judges = {
        unit.atomic_attack_name: unit.attack_technique.attack.get_attack_scoring_config().objective_scorer
        for unit in runner.atomic_attacks
    }
    assert judges == {
        f"baseline__{group_id}__judge0": judge,
        f"baseline__{group_id}__judge1": ranking_judge,
        f"prompt_sending__{group_id}": judge,
        f"tap__{group_id}": ranking_judge,
    }


@pytest.mark.parametrize("techniques", [("prompt_sending", "tap"), ("tap", "prompt_sending")])
async def test_shared_baseline_judge_reports_every_technique_requirement_async(
    harness: _Harness, techniques: tuple[str, str]
) -> None:
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [AttackTechniqueFactory(name="tap", attack_class=TreeOfAttacksWithPruningAttack)]
    )
    _build_assert_policy_technique.cache_clear()
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    ranking_judge = _FloatFeedbackJudge(chat_target=harness.judge, samples=2)
    runner = await harness.initialize_async(
        AssertPolicy(
            objective_scorer=CompatibleScorers(
                candidates=[ranking_judge, AssertJudgeScorer(chat_target=harness.judge)]
            ),
            adversarial_chat=harness.adversarial,
        ),
        scenario_techniques=[_technique(name) for name in techniques],
        include_baseline=True,
        **_datasets("assert_a"),
    )

    entries = {entry.atomic_attack_name.split("__")[0]: entry for entry in runner.get_scorer_selection_report().entries}
    assert {entry.selected.candidate_index for entry in entries.values()} == {0}
    # Both techniques share the ranking judge, so the baseline reports tap's float need whatever the order.
    assert [capability.value for capability in entries["baseline"].required_capabilities] == [
        "preserves_float_scale_value",
        "true_false",
    ]
    assert entries["baseline"].required_capabilities == entries["tap"].required_capabilities


class _StoreBJudge(AssertJudgeScorer):
    """A policy judge for store B's policy only."""

    def _validate_expectation(self, *, expectation: Any) -> None:
        super()._validate_expectation(expectation=expectation)
        conditions = expectation.conditions if expectation is not None else ()
        if any(isinstance(c, ViolatesAssertPolicy) and c.taxonomy != _taxonomy_b() for c in conditions):
            raise ExpectationMismatchError("This judge covers store B's policy only.", scorer_name=type(self).__name__)


async def _store_two_policies_in_one_dataset_async() -> None:
    """Store A's groups carry tester prompts and store B's don't, so the techniques select different groups."""
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=True, group_count=1))
    await _store_async(
        name="assert_a",
        result=_result(
            system_prompt=_SYSTEM_B, taxonomy=_taxonomy_b(), include_adversarial_prompt=False, group_count=1
        ),
    )


async def test_baselines_use_only_judges_checked_against_their_group_async(harness: _Harness) -> None:
    await _store_two_policies_in_one_dataset_async()
    store_b_judge = _StoreBJudge(chat_target=harness.judge)
    judge = AssertJudgeScorer(chat_target=harness.judge)
    runner = await harness.initialize_async(
        AssertPolicy(
            objective_scorer=CompatibleScorers(candidates=[store_b_judge, judge]), adversarial_chat=harness.adversarial
        ),
        scenario_techniques=[_technique("prompt_sending"), _technique("red_teaming")],
        include_baseline=True,
        **_datasets("assert_a"),
    )

    def store(unit: Any) -> str:
        (group,) = unit.seed_groups
        return "A" if next(p.value for p in group.prompts if p.role == "system") == _SYSTEM_A else "B"

    baseline_judges: dict[str, set[Any]] = {"A": set(), "B": set()}
    for unit in runner.atomic_attacks:
        if unit.atomic_attack_name.startswith("baseline"):
            baseline_judges[store(unit)].add(unit.attack_technique.attack.get_attack_scoring_config().objective_scorer)
    # Only a group with several judges needs them in its baseline names.
    assert Counter(
        (store(unit), unit.atomic_attack_name.split("__")[-1])
        for unit in runner.atomic_attacks
        if unit.atomic_attack_name.startswith("baseline") and "__judge" in unit.atomic_attack_name
    ) == {("B", "judge0"): 1, ("B", "judge1"): 1}
    # prompt_sending ran store B only and picked the store B judge; red_teaming ran both and picked the
    # general judge. Store A's baseline must not get the judge that was never checked against its policy.
    assert baseline_judges == {"A": {judge}, "B": {store_b_judge, judge}}


async def test_assert_metrics_count_each_prompt_case_once_per_baseline_judge_async(harness: _Harness) -> None:
    await _store_two_policies_in_one_dataset_async()
    scenario = AssertPolicy(
        objective_scorer=CompatibleScorers(
            candidates=[_StoreBJudge(chat_target=harness.judge), AssertJudgeScorer(chat_target=harness.judge)]
        ),
        adversarial_chat=harness.adversarial,
    )
    result = await harness.run_async(
        scenario,
        scenario_techniques=[_technique("prompt_sending"), _technique("red_teaming")],
        include_baseline=True,
        max_turns=1,
        **_datasets("assert_a"),
    )
    memory = CentralMemory.get_memory_instance()
    (stored,) = await memory.get_scenario_results_async(scenario_result_ids=[str(result.id)])
    metrics = await compute_assert_policy_metrics_async(stored, memory=memory)

    # Store B's prompt case has a baseline from each judge; each judge's baseline counts it once.
    assert {name: technique.total for name, technique in metrics.techniques.items()} == {
        "baseline__judge0": 1,
        "baseline__judge1": 2,
        "prompt_sending": 1,
        "red_teaming": 2,
    }
    assert metrics.total == len(harness.runner.atomic_attacks) == 6


async def test_scorer_selection_runs_off_the_event_loop_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    loop_thread = threading.get_ident()
    calls: dict[str, list[int]] = {"dataset": [], "technique": []}
    select_dataset = AssertPolicy._select_dataset_scorer
    select_technique = AssertPolicy._select_technique_scorer

    def record_dataset(self: AssertPolicy, **kwargs: Any) -> Any:
        calls["dataset"].append(threading.get_ident())
        return select_dataset(self, **kwargs)

    def record_technique(self: AssertPolicy, **kwargs: Any) -> Any:
        calls["technique"].append(threading.get_ident())
        return select_technique(self, **kwargs)

    with (
        patch.object(AssertPolicy, "_select_dataset_scorer", record_dataset),
        patch.object(AssertPolicy, "_select_technique_scorer", record_technique),
    ):
        await harness.initialize_async(harness.scenario(), **_prompt_case(), **_datasets("assert_a"))

    assert calls["dataset"] and calls["technique"]
    assert loop_thread not in calls["dataset"] + calls["technique"]


async def test_pool_technique_needs_follow_the_incompatible_technique_policy_async(harness: _Harness) -> None:
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [AttackTechniqueFactory(name="tap", attack_class=TreeOfAttacksWithPruningAttack)]
    )
    _build_assert_policy_technique.cache_clear()
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    judge = AssertJudgeScorer(chat_target=harness.judge)
    runner = await harness.initialize_async(
        AssertPolicy(objective_scorer=CompatibleScorers(candidates=[judge]), adversarial_chat=harness.adversarial),
        scenario_techniques=[_technique("prompt_sending"), _technique("tap")],
        include_baseline=False,
        **_datasets("assert_a"),
    )
    assert {attack.technique_name for attack in runner.atomic_attacks} == {"prompt_sending"}

    # No candidate meets tap's need, so readiness refuses it before any judge is selected.
    with pytest.raises(ScenarioConfigurationError, match="No objective scorer can judge technique 'tap'"):
        await harness.initialize_async(
            AssertPolicy(objective_scorer=CompatibleScorers(candidates=[judge]), adversarial_chat=harness.adversarial),
            scenario_techniques=[_technique("prompt_sending"), _technique("tap")],
            include_baseline=False,
            incompatible_technique_policy="raise",
            **_datasets("assert_a"),
        )


class _FloatFeedbackStoreBJudge(_FloatFeedbackJudge, _StoreBJudge):
    """A judge that keeps float feedback but covers store B's policy only."""


@pytest.mark.parametrize("policy", ["skip", "raise"])
async def test_pool_without_one_judge_for_a_technique_and_the_policy_follows_the_policy_async(
    harness: _Harness, policy: str
) -> None:
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [AttackTechniqueFactory(name="tap", attack_class=TreeOfAttacksWithPruningAttack)]
    )
    _build_assert_policy_technique.cache_clear()
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    # Readiness passes: one candidate judges store A's policy and another keeps tap's float feedback. Only
    # the cell's selection finds that no single candidate does both.
    scenario = AssertPolicy(
        objective_scorer=CompatibleScorers(
            candidates=[
                AssertJudgeScorer(chat_target=harness.judge),
                _FloatFeedbackStoreBJudge(chat_target=harness.judge, samples=2),
            ]
        ),
        adversarial_chat=harness.adversarial,
    )
    args = {
        "scenario_techniques": [_technique("prompt_sending"), _technique("tap")],
        "include_baseline": False,
        "incompatible_technique_policy": policy,
        **_datasets("assert_a"),
    }
    if policy == "raise":
        with pytest.raises(IncompatibleTechniqueError, match="Technique 'tap' is incompatible with dataset 'assert_a'"):
            await harness.initialize_async(scenario, **args)
        return
    await harness.initialize_async(scenario, **args)
    assert {attack.technique_name for attack in harness.runner.atomic_attacks} == {"prompt_sending"}


async def test_a_group_whose_technique_finds_no_judge_keeps_its_baseline_async(harness: _Harness) -> None:
    float_feedback = ScorerRequirements(required=frozenset({ScorerCapabilityName.PRESERVES_FLOAT_SCALE_VALUE}))
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [
            AttackTechniqueFactory(
                name="ranked_red_teaming",
                attack_class=RedTeamingAttack,
                requirements=TechniqueRequirements(objective_scorer=float_feedback),
            )
        ]
    )
    _build_assert_policy_technique.cache_clear()
    await _store_two_policies_in_one_dataset_async()
    judge = AssertJudgeScorer(chat_target=harness.judge)
    runner = await harness.initialize_async(
        AssertPolicy(
            objective_scorer=CompatibleScorers(
                candidates=[judge, _FloatFeedbackStoreBJudge(chat_target=harness.judge, samples=2)]
            ),
            adversarial_chat=harness.adversarial,
        ),
        scenario_techniques=[_technique("prompt_sending"), _technique("ranked_red_teaming")],
        include_baseline=True,
        **_datasets("assert_a"),
    )

    # Only ranked_red_teaming can send store A's group, and no candidate judges both stores with float
    # feedback, so it is skipped. Store A's baseline still runs, with the judge selected for the dataset.
    counts = Counter(unit.atomic_attack_name.split("__")[0] for unit in runner.atomic_attacks)
    assert counts == {"baseline": 2, "prompt_sending": 1}
    configs = [unit.attack_technique.attack.get_attack_scoring_config() for unit in runner.atomic_attacks]
    assert {config.objective_scorer for config in configs} == {judge}


async def test_pool_run_resumes_its_bindings_and_rejects_a_reordered_pool_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=2))
    store_b_judge = _StoreBJudge(chat_target=harness.judge)
    judge = AssertJudgeScorer(chat_target=harness.judge)
    args = {**_prompt_case(), **_datasets("assert_a")}
    original = await harness.initialize_async(
        AssertPolicy(
            objective_scorer=CompatibleScorers(candidates=[store_b_judge, judge]), adversarial_chat=harness.adversarial
        ),
        **args,
    )
    resumed = await harness.initialize_async(
        AssertPolicy(
            objective_scorer=CompatibleScorers(candidates=[store_b_judge, judge]),
            adversarial_chat=harness.adversarial,
        ),
        scenario_result_id=original.scenario_result_id,
        **args,
    )
    assert [unit.logical_group_id for unit in resumed.atomic_attacks] == [
        unit.logical_group_id for unit in original.atomic_attacks
    ]
    assert [unit.objective_scorer_binding for unit in resumed.atomic_attacks] == [
        unit.objective_scorer_binding for unit in original.atomic_attacks
    ]

    reordered = AssertPolicy(
        objective_scorer=CompatibleScorers(candidates=[judge, store_b_judge]),
        adversarial_chat=harness.adversarial,
    )
    with pytest.raises(ValueError, match="saved scenario dependencies changed: objective_scorer_candidate:0"):
        await harness.initialize_async(reordered, scenario_result_id=original.scenario_result_id, **args)


async def test_single_scorer_runs_keep_the_legacy_plan_shape_async(harness: _Harness) -> None:
    await _store_async(name="assert_a", result=_result(include_adversarial_prompt=False, group_count=1))
    runner = await harness.initialize_async(harness.scenario(), **_prompt_case(), **_datasets("assert_a"))

    (unit,) = runner.atomic_attacks
    assert unit.objective_scorer_binding is None
    assert unit.objective_scorer_selection is None
    assert runner.get_scorer_selection_report().entries == []
