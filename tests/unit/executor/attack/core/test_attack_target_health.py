# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Attacks check every target they use before sending anything, reusing recent results."""

import json

import httpx
import openai
import pytest
from unit.mocks import HealthCheckedTarget

from pyrit.exceptions import TargetUnhealthyError
from pyrit.executor.attack import (
    AttackAdversarialConfig,
    AttackExecutor,
    AttackScoringConfig,
    PromptSendingAttack,
    RedTeamingAttack,
    SequentialAttack,
    SequentialChildAttack,
)
from pyrit.memory import MemoryInterface
from pyrit.models import AttackResultSelection, AttackSeedGroup, SeedObjective
from pyrit.score import SelfAskRefusalScorer, TrueFalseCompositeScorer, TrueFalseScoreAggregator

_REQUEST = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
_VERDICT = json.dumps({"score_value": "false", "rationale": "r", "description": "d", "metadata": ""})


def _auth_error() -> openai.AuthenticationError:
    return openai.AuthenticationError("rejected", response=httpx.Response(401, request=_REQUEST), body=None)


def _unhealthy_target() -> HealthCheckedTarget:
    target = HealthCheckedTarget()
    target.probe_errors = [_auth_error()]
    return target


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

        assert sequential.get_targets() == [nominal, first, second]
