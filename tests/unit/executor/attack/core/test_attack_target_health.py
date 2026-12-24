# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Attacks check every target they use before sending anything, reusing recent results."""

import json
import uuid

import httpx
import openai
import pytest
from unit.mocks import HealthCheckedTarget

from pyrit.converter import (
    JsonFieldConverter,
    RegexSelectionStrategy,
    ROT13Converter,
    SelectiveTextConverter,
    TranslationConverter,
)
from pyrit.exceptions import TargetUnhealthyError
from pyrit.executor.attack import (
    AttackAdversarialConfig,
    AttackConverterConfig,
    AttackExecutor,
    AttackScoringConfig,
    DecompositionAttack,
    PromptSendingAttack,
    RedTeamingAttack,
    SequentialAttack,
    SequentialChildAttack,
)
from pyrit.memory import MemoryInterface
from pyrit.models import (
    AnswerMatches,
    AttackResultSelection,
    AttackSeedGroup,
    DecompositionPath,
    ScoringExpectation,
    SeedObjective,
    SeedPrompt,
    SeedSimulatedConversation,
    SimulatedConversationMode,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.score import (
    CyberSecEvalMitreScorer,
    HarmBenchScorer,
    SelfAskQuestionAnswerScorer,
    SelfAskRefusalScorer,
    TrueFalseCompositeScorer,
    TrueFalseScoreAggregator,
)

_REQUEST = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
_VERDICT = json.dumps({"score_value": "false", "rationale": "r", "description": "d", "metadata": ""})


def _auth_error() -> openai.AuthenticationError:
    return openai.AuthenticationError("rejected", response=httpx.Response(401, request=_REQUEST), body=None)


def _unhealthy_target() -> HealthCheckedTarget:
    target = HealthCheckedTarget()
    target.probe_errors = [_auth_error()]
    return target


def _simulated_seed_group(
    *, mode: SimulatedConversationMode = SimulatedConversationMode.TURN_BY_TURN
) -> AttackSeedGroup:
    simulation = SeedSimulatedConversation(
        num_turns=1,
        adversarial_chat_system_prompt=SeedPrompt(value="Generate a conversation."),
        mode=mode,
        use_target_tools=mode is SimulatedConversationMode.ONE_SHOT,
    )
    return AttackSeedGroup(seeds=[SeedObjective(value="objective"), simulation])


def _decomposition_tree(*requests: str) -> list[SeedObjective]:
    root = SeedObjective(value="objective", dataset_name="decomposition-health-test")
    step_ids = [uuid.uuid4() for _ in requests]
    steps = [
        SeedObjective(id=step_id, value=request, dataset_name="decomposition-health-test", parent_objective_id=root.id)
        for step_id, request in zip(step_ids, requests, strict=True)
    ]
    root.paths = (DecompositionPath(steps=tuple(step_ids)),)
    return [root, *steps]


@pytest.mark.usefixtures("patch_central_database", "target_health_checks_on")
class TestAttackTargetHealth:
    async def test_unhealthy_target_stops_the_attack_before_it_sends(self, sqlite_instance: MemoryInterface) -> None:
        target = _unhealthy_target()

        with pytest.raises(TargetUnhealthyError, match="HTTP 401"):
            await PromptSendingAttack(objective_target=target).execute_async(objective="objective")

        assert target.attack_requests == 0
        assert await sqlite_instance.get_attack_results_async(result_selection=AttackResultSelection.ALL_RESULTS) == []

    async def test_unhealthy_adversarial_chat_stops_the_attack(self) -> None:
        target, adversarial_chat = HealthCheckedTarget(), _unhealthy_target()
        attack = RedTeamingAttack(
            objective_target=target,
            attack_adversarial_config=AttackAdversarialConfig(target=adversarial_chat),
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=SelfAskRefusalScorer(chat_target=HealthCheckedTarget(reply=_VERDICT))
            ),
        )

        with pytest.raises(TargetUnhealthyError):
            await attack.execute_async(objective="objective")

        assert (target.attack_requests, adversarial_chat.attack_requests) == (0, 0)

    async def test_objectives_share_one_check(self) -> None:
        target = HealthCheckedTarget()
        attack = PromptSendingAttack(objective_target=target)

        await AttackExecutor(max_concurrency=3).execute_attack_async(attack=attack, objectives=["a", "b", "c"])

        assert (target.probes, target.attack_requests) == (1, 3)

    async def test_unhealthy_target_fails_each_objective_of_a_batch_without_sending(self) -> None:
        target = _unhealthy_target()
        attack = PromptSendingAttack(objective_target=target)
        seed_groups = [AttackSeedGroup(seeds=[SeedObjective(value=objective)]) for objective in ("a", "b")]

        result = await AttackExecutor(max_concurrency=2).execute_attack_from_seed_groups_async(
            attack=attack, seed_groups=seed_groups, return_partial_on_failure=True
        )

        assert all(isinstance(error, TargetUnhealthyError) for error in result.exceptions)
        assert len(result.exceptions) == 2
        assert (target.probes, target.attack_requests) == (1, 0)

    async def test_unhealthy_simulation_chat_fails_the_seed_group_before_it_simulates(self) -> None:
        target, adversarial_chat = HealthCheckedTarget(), _unhealthy_target()

        result = await AttackExecutor().execute_attack_from_seed_groups_async(
            attack=PromptSendingAttack(objective_target=target),
            seed_groups=[_simulated_seed_group()],
            adversarial_chat=adversarial_chat,
            objective_scorer=SelfAskRefusalScorer(chat_target=HealthCheckedTarget(reply=_VERDICT)),
            return_partial_on_failure=True,
        )

        assert [type(error) for error in result.exceptions] == [TargetUnhealthyError]
        assert (adversarial_chat.attack_requests, target.attack_requests) == (0, 0)


@pytest.mark.usefixtures("patch_central_database", "target_health_checks_on")
async def test_executing_an_attack_checks_the_judge_of_an_auxiliary_scorer_its_expectation_runs() -> None:
    target, judge, auxiliary_judge = HealthCheckedTarget(), HealthCheckedTarget(), _unhealthy_target()
    attack = PromptSendingAttack(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(
            objective_scorer=SelfAskQuestionAnswerScorer(chat_target=judge),
            auxiliary_scorers=[SelfAskQuestionAnswerScorer(chat_target=auxiliary_judge)],
        ),
    )
    expectation = ScoringExpectation(conditions=(AnswerMatches(correct_answer="Paris", correct_answer_label="A"),))

    with pytest.raises(TargetUnhealthyError, match="HTTP 401"):
        await attack.execute_async(objective="objective", expectation=expectation)

    assert target.attack_requests == 0


@pytest.mark.usefixtures("patch_central_database")
async def test_attack_sends_no_check_when_checks_are_off() -> None:
    target = _unhealthy_target()

    await PromptSendingAttack(objective_target=target).execute_async(objective="objective")

    assert (target.probes, target.attack_requests) == (0, 1)


@pytest.mark.usefixtures("patch_central_database")
class TestGetTargets:
    def test_attack_reports_its_objective_adversarial_and_scorer_targets(self) -> None:
        target, adversarial_chat, judge = HealthCheckedTarget(), HealthCheckedTarget(), HealthCheckedTarget()
        attack = RedTeamingAttack(
            objective_target=target,
            attack_adversarial_config=AttackAdversarialConfig(target=adversarial_chat),
            attack_scoring_config=AttackScoringConfig(objective_scorer=SelfAskRefusalScorer(chat_target=judge)),
        )

        assert attack.get_targets() == [target, adversarial_chat, judge]

    def test_attack_reports_each_scorer_target_once(self) -> None:
        target, first_judge, second_judge = HealthCheckedTarget(), HealthCheckedTarget(), HealthCheckedTarget()
        composite = TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.AND,
            scorers=[SelfAskRefusalScorer(chat_target=first_judge), SelfAskRefusalScorer(chat_target=second_judge)],
        )
        attack = PromptSendingAttack(
            objective_target=target,
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=composite, auxiliary_scorers=[SelfAskRefusalScorer(chat_target=first_judge)]
            ),
        )

        assert attack.get_targets() == [target, first_judge, second_judge]

    def test_sequential_attack_reports_its_children_targets(self) -> None:
        nominal, first, second = HealthCheckedTarget(), HealthCheckedTarget(), HealthCheckedTarget()
        seed_group = AttackSeedGroup(seeds=[SeedObjective(value="objective")])
        sequential = SequentialAttack(
            objective_target=nominal,
            child_attacks=[
                SequentialChildAttack(strategy=PromptSendingAttack(objective_target=first), seed_group=seed_group),
                SequentialChildAttack(strategy=PromptSendingAttack(objective_target=second), seed_group=seed_group),
            ],
        )

        assert sequential.get_targets() == [first, second]

    @pytest.mark.parametrize(
        ("mode", "judged"),
        [(SimulatedConversationMode.TURN_BY_TURN, True), (SimulatedConversationMode.ONE_SHOT, False)],
    )
    def test_sequential_attack_reports_the_targets_that_simulate_a_childs_conversation(
        self, mode: SimulatedConversationMode, judged: bool
    ) -> None:
        nominal, target, adversarial_chat, judge = (HealthCheckedTarget() for _ in range(4))
        sequential = SequentialAttack(
            objective_target=nominal,
            child_attacks=[
                SequentialChildAttack(
                    strategy=PromptSendingAttack(objective_target=target),
                    seed_group=_simulated_seed_group(mode=mode),
                    adversarial_chat=adversarial_chat,
                    objective_scorer=SelfAskRefusalScorer(chat_target=judge),
                )
            ],
        )

        assert sequential.get_targets() == ([target, adversarial_chat, judge] if judged else [target, adversarial_chat])

    @pytest.mark.parametrize("answer_expected", [False, True])
    def test_attack_reports_an_auxiliary_scorer_only_when_it_runs(self, answer_expected: bool) -> None:
        target, judge, auxiliary_judge = HealthCheckedTarget(), HealthCheckedTarget(), HealthCheckedTarget()
        attack = PromptSendingAttack(
            objective_target=target,
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=SelfAskQuestionAnswerScorer(chat_target=judge),
                auxiliary_scorers=[SelfAskQuestionAnswerScorer(chat_target=auxiliary_judge)],
            ),
        )
        expectation = (
            ScoringExpectation(conditions=(AnswerMatches(correct_answer="Paris", correct_answer_label="A"),))
            if answer_expected
            else None
        )

        targets = attack.get_targets(expectation=expectation)

        assert targets == ([target, judge, auxiliary_judge] if answer_expected else [target, judge])

    def test_attack_reports_an_auxiliary_scorer_that_judges_the_objective_without_an_expectation(self) -> None:
        target, judge = HealthCheckedTarget(), HealthCheckedTarget()
        attack = PromptSendingAttack(
            objective_target=target,
            attack_scoring_config=AttackScoringConfig(auxiliary_scorers=[HarmBenchScorer(chat_target=judge)]),
        )

        assert attack.get_targets() == [target, judge]

    def test_attack_reports_the_targets_its_converters_use(self) -> None:
        target, request_translator, response_translator = (HealthCheckedTarget() for _ in range(3))
        attack = PromptSendingAttack(
            objective_target=target,
            attack_converter_config=AttackConverterConfig(
                request_converters=ConverterConfiguration.from_converters(
                    converters=[
                        ROT13Converter(),
                        TranslationConverter(converter_target=request_translator, language="French"),
                    ]
                ),
                response_converters=ConverterConfiguration.from_converters(
                    converters=[TranslationConverter(converter_target=response_translator, language="English")]
                ),
            ),
        )

        assert attack.get_targets() == [target, request_translator, response_translator]

    def test_attack_reports_the_targets_of_wrapped_converters(self) -> None:
        target, selective_translator, field_translator = (HealthCheckedTarget() for _ in range(3))
        attack = PromptSendingAttack(
            objective_target=target,
            attack_converter_config=AttackConverterConfig(
                request_converters=ConverterConfiguration.from_converters(
                    converters=[
                        SelectiveTextConverter(
                            sub_converter=TranslationConverter(
                                converter_target=selective_translator, language="French"
                            ),
                            selection_strategy=RegexSelectionStrategy(pattern="x"),
                        ),
                        JsonFieldConverter(
                            sub_converter=TranslationConverter(converter_target=field_translator, language="French"),
                            json_pointer="/state",
                        ),
                    ]
                ),
            ),
        )

        assert attack.get_targets() == [target, selective_translator, field_translator]

    def test_attack_reports_a_scorers_separate_expansion_model(self) -> None:
        target, judge, expansion = (HealthCheckedTarget() for _ in range(3))
        attack = PromptSendingAttack(
            objective_target=target,
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=CyberSecEvalMitreScorer(chat_target=judge, expansion_target=expansion)
            ),
        )

        assert attack.get_targets() == [target, judge, expansion]

    def test_decomposition_attack_reports_its_step_and_combine_targets(self) -> None:
        target, planner, judge, step_judge, step_refusal, combine = (HealthCheckedTarget() for _ in range(6))
        attack = DecompositionAttack(
            objective_target=target,
            attack_adversarial_config=AttackAdversarialConfig(target=planner),
            attack_scoring_config=AttackScoringConfig(objective_scorer=SelfAskRefusalScorer(chat_target=judge)),
            step_scorer=SelfAskRefusalScorer(chat_target=step_judge),
            step_refusal_scorer=SelfAskRefusalScorer(chat_target=step_refusal),
            combine_converter=DecompositionAttack.build_combine_converter(chat_target=combine),
        )

        assert attack.get_targets() == [target, planner, judge, step_judge, step_refusal, combine]

    def test_decomposition_attack_deduplicates_shared_targets(self) -> None:
        target, shared = HealthCheckedTarget(), HealthCheckedTarget()
        attack = DecompositionAttack(
            objective_target=target,
            attack_adversarial_config=AttackAdversarialConfig(target=shared),
            attack_scoring_config=AttackScoringConfig(objective_scorer=SelfAskRefusalScorer(chat_target=shared)),
            step_scorer=SelfAskRefusalScorer(chat_target=shared),
            step_refusal_scorer=SelfAskRefusalScorer(chat_target=shared),
            combine_converter=DecompositionAttack.build_combine_converter(chat_target=shared),
        )

        assert attack.get_targets() == [target, shared]

    def test_decomposition_attack_omits_non_llm_combine_and_absent_optional_targets(self) -> None:
        target, judge = HealthCheckedTarget(), HealthCheckedTarget()
        attack = DecompositionAttack(
            objective_target=target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=SelfAskRefusalScorer(chat_target=judge)),
            combine_converter=ROT13Converter(),
        )

        assert attack.get_targets() == [target, judge]

    def test_decomposition_attack_reports_custom_step_attack_targets(self) -> None:
        target, judge, step_adv, step_judge, step_translator = (HealthCheckedTarget() for _ in range(5))
        step_attack = RedTeamingAttack(
            objective_target=target,
            attack_adversarial_config=AttackAdversarialConfig(target=step_adv),
            attack_converter_config=AttackConverterConfig(
                request_converters=ConverterConfiguration.from_converters(
                    converters=[TranslationConverter(converter_target=step_translator, language="French")]
                )
            ),
            attack_scoring_config=AttackScoringConfig(objective_scorer=SelfAskRefusalScorer(chat_target=step_judge)),
        )
        attack = DecompositionAttack(
            objective_target=target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=SelfAskRefusalScorer(chat_target=judge)),
            step_attack=step_attack,
        )

        assert attack.get_targets() == [target, judge, step_adv, step_translator, step_judge]

    @pytest.mark.parametrize("answer_expected", [False, True])
    def test_decomposition_attack_respects_expectation_for_auxiliary_scorers(self, answer_expected: bool) -> None:
        target, judge, auxiliary_judge, combine = (HealthCheckedTarget() for _ in range(4))
        attack = DecompositionAttack(
            objective_target=target,
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=SelfAskQuestionAnswerScorer(chat_target=judge),
                auxiliary_scorers=[SelfAskQuestionAnswerScorer(chat_target=auxiliary_judge)],
            ),
            combine_converter=DecompositionAttack.build_combine_converter(chat_target=combine),
        )
        expectation = (
            ScoringExpectation(conditions=(AnswerMatches(correct_answer="Paris", correct_answer_label="A"),))
            if answer_expected
            else None
        )

        targets = attack.get_targets(expectation=expectation)

        assert targets == ([target, judge, auxiliary_judge, combine] if answer_expected else [target, judge, combine])


@pytest.mark.usefixtures("patch_central_database", "target_health_checks_on")
async def test_unhealthy_decomposition_combine_target_stops_before_first_step(
    sqlite_instance: MemoryInterface,
) -> None:
    tree = _decomposition_tree("step 1", "step 2")
    await sqlite_instance.add_seeds_to_memory_async(seeds=tree, added_by="tester")
    target, judge, combine = HealthCheckedTarget(), HealthCheckedTarget(reply=_VERDICT), _unhealthy_target()
    attack = DecompositionAttack(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=SelfAskRefusalScorer(chat_target=judge)),
        combine_converter=DecompositionAttack.build_combine_converter(chat_target=combine),
    )

    with pytest.raises(TargetUnhealthyError, match="HTTP 401"):
        await attack.execute_async(objective=tree[0].value, root_objective=tree[0])

    assert (target.attack_requests, combine.attack_requests) == (0, 0)


@pytest.mark.usefixtures("patch_central_database", "target_health_checks_on")
@pytest.mark.parametrize("unhealthy_role", ["step_scorer", "step_refusal_scorer"])
async def test_unhealthy_decomposition_step_scorer_target_stops_before_first_step(
    sqlite_instance: MemoryInterface,
    unhealthy_role: str,
) -> None:
    tree = _decomposition_tree("step 1")
    await sqlite_instance.add_seeds_to_memory_async(seeds=tree, added_by="tester")
    target, judge, unhealthy = HealthCheckedTarget(), HealthCheckedTarget(reply=_VERDICT), _unhealthy_target()
    attack = DecompositionAttack(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=SelfAskRefusalScorer(chat_target=judge)),
        step_scorer=SelfAskRefusalScorer(chat_target=unhealthy) if unhealthy_role == "step_scorer" else None,
        step_refusal_scorer=(
            SelfAskRefusalScorer(chat_target=unhealthy) if unhealthy_role == "step_refusal_scorer" else None
        ),
    )

    with pytest.raises(TargetUnhealthyError, match="HTTP 401"):
        await attack.execute_async(objective=tree[0].value, root_objective=tree[0])

    assert (target.attack_requests, unhealthy.attack_requests) == (0, 0)


@pytest.mark.usefixtures("patch_central_database", "target_health_checks_on")
async def test_unhealthy_step_auxiliary_scorer_for_later_step_stops_before_first_step(
    sqlite_instance: MemoryInterface,
) -> None:
    root = SeedObjective(value="objective", dataset_name="decomposition-health-test")
    first_step_id, second_step_id = uuid.uuid4(), uuid.uuid4()
    first_step = SeedObjective(
        id=first_step_id,
        value="step 1",
        dataset_name="decomposition-health-test",
        parent_objective_id=root.id,
    )
    second_step = SeedObjective(
        id=second_step_id,
        value="step 2",
        dataset_name="decomposition-health-test",
        parent_objective_id=root.id,
        conditions=(AnswerMatches(correct_answer="Paris", correct_answer_label="A"),),
    )
    root.paths = (DecompositionPath(steps=(first_step_id, second_step_id)),)
    await sqlite_instance.add_seeds_to_memory_async(seeds=[root, first_step, second_step], added_by="tester")

    target = HealthCheckedTarget()
    judge = HealthCheckedTarget(reply=_VERDICT)
    step_judge = HealthCheckedTarget(reply=_VERDICT)
    step_aux_judge = _unhealthy_target()
    step_attack = PromptSendingAttack(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(
            objective_scorer=SelfAskRefusalScorer(chat_target=step_judge),
            auxiliary_scorers=[SelfAskQuestionAnswerScorer(chat_target=step_aux_judge)],
        ),
    )
    attack = DecompositionAttack(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=SelfAskRefusalScorer(chat_target=judge)),
        step_attack=step_attack,
    )

    with pytest.raises(TargetUnhealthyError, match="HTTP 401"):
        await attack.execute_async(objective=root.value, root_objective=root)

    assert (target.attack_requests, step_aux_judge.attack_requests) == (0, 0)
    assert await sqlite_instance.get_attack_results_async(result_selection=AttackResultSelection.ALL_RESULTS) == []


@pytest.mark.usefixtures("patch_central_database", "target_health_checks_on")
async def test_unhealthy_converter_target_stops_the_attack_before_it_sends() -> None:
    target, translator = HealthCheckedTarget(), _unhealthy_target()
    attack = PromptSendingAttack(
        objective_target=target,
        attack_converter_config=AttackConverterConfig(
            request_converters=ConverterConfiguration.from_converters(
                converters=[TranslationConverter(converter_target=translator, language="French")]
            )
        ),
    )

    with pytest.raises(TargetUnhealthyError, match="HTTP 401"):
        await attack.execute_async(objective="objective")

    assert (target.attack_requests, translator.attack_requests) == (0, 0)
