# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Scenario runs check their targets before any atomic attack starts, and after each failed attempt."""

import asyncio
import json
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest
from unit.mocks import HealthCheckedTarget

from pyrit.exceptions import RateLimitException, ScenarioPartialFailureException, TargetUnhealthyError
from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack
from pyrit.memory import MemoryInterface
from pyrit.models import (
    AttackResultSelection,
    AttackSeedGroup,
    ComponentIdentifier,
    ScenarioRunState,
    SeedObjective,
)
from pyrit.scenario import DatasetConfiguration
from pyrit.scenario.core import AtomicAttack, AttackTechnique, BaselineAttackPolicy, Scenario, ScenarioTechnique
from pyrit.score import Scorer, SelfAskRefusalScorer

_REQUEST = httpx.Request("POST", "https://api.example.test/v1/chat/completions")


def _auth_error() -> openai.AuthenticationError:
    return openai.AuthenticationError("rejected", response=httpx.Response(401, request=_REQUEST), body=None)


class _TestTechnique(ScenarioTechnique):
    TEST = ("test", {"concrete"})
    ALL = ("all", {"all"})

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _OneAttackScenario(Scenario):
    """Runs one prepared atomic attack."""

    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden

    def __init__(self, *, atomic_attack: AtomicAttack) -> None:
        scorer = MagicMock(spec=Scorer)
        scorer.get_identifier.return_value = ComponentIdentifier(class_name="MockScorer", class_module="test")
        super().__init__(
            version=1,
            technique_class=_TestTechnique,
            default_dataset_config=DatasetConfiguration(),
            objective_scorer=scorer,
        )
        self._atomic_attack = atomic_attack

    async def _resolve_seed_groups_by_dataset_async(self, *, apply_sampling: bool = True) -> dict[str, Any]:
        return {}

    async def _build_atomic_attacks_async(self, *, context: Any) -> list[AtomicAttack]:
        return [self._atomic_attack]


async def _initialized_scenario_async(
    *, objective_target: HealthCheckedTarget, max_retries: int, judge: HealthCheckedTarget | None = None
) -> _OneAttackScenario:
    scoring = AttackScoringConfig(objective_scorer=SelfAskRefusalScorer(chat_target=judge)) if judge else None
    attack = PromptSendingAttack(objective_target=objective_target, attack_scoring_config=scoring)
    atomic_attack = AtomicAttack(
        atomic_attack_name="direct",
        attack_technique=AttackTechnique(attack=attack),
        seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value="objective")])],
    )
    scenario = _OneAttackScenario(atomic_attack=atomic_attack)
    scenario.set_params_from_args(
        args={"objective_target": objective_target, "max_concurrency": 1, "max_retries": max_retries}
    )
    await scenario.initialize_async()
    return scenario


@pytest.mark.usefixtures("patch_central_database", "target_health_checks_on")
class TestScenarioTargetHealth:
    async def test_unhealthy_target_fails_the_run_before_any_attack_starts(
        self, sqlite_instance: MemoryInterface
    ) -> None:
        target = HealthCheckedTarget()
        target.probe_errors = [_auth_error()]
        scenario = await _initialized_scenario_async(objective_target=target, max_retries=3)

        with pytest.raises(TargetUnhealthyError, match=r"HealthCheckedTarget is unhealthy.*HTTP 401"):
            await scenario.run_async()

        assert target.attack_requests == 0
        [stored] = await sqlite_instance.get_scenario_results_async()
        assert stored.scenario_run_state == ScenarioRunState.FAILED
        assert stored.error_type == "TargetUnhealthyError"
        assert await sqlite_instance.get_attack_results_async(result_selection=AttackResultSelection.ALL_RESULTS) == []

    async def test_target_whose_key_is_rejected_during_a_run_stops_its_retries(
        self, sqlite_instance: MemoryInterface
    ) -> None:
        target = HealthCheckedTarget()
        target.failed_attack_requests = 1
        target.attack_error = _auth_error()
        scenario = await _initialized_scenario_async(objective_target=target, max_retries=3)

        with pytest.raises(TargetUnhealthyError):
            await scenario.run_async()

        assert (target.probes, target.attack_requests) == (1, 1)
        [stored] = await sqlite_instance.get_scenario_results_async()
        assert stored.number_tries == 1
        assert stored.error_type == "TargetUnhealthyError"

    async def test_target_whose_key_is_rejected_on_the_last_attempt_fails_the_run_as_unhealthy(
        self, sqlite_instance: MemoryInterface
    ) -> None:
        target = HealthCheckedTarget()
        target.failed_attack_requests = 1
        target.attack_error = _auth_error()
        scenario = await _initialized_scenario_async(objective_target=target, max_retries=0)

        with pytest.raises(TargetUnhealthyError, match="HTTP 401"):
            await scenario.run_async()

        assert (target.probes, target.attack_requests) == (1, 1)
        [stored] = await sqlite_instance.get_scenario_results_async()
        assert stored.scenario_run_state == ScenarioRunState.FAILED
        assert stored.error_type == "TargetUnhealthyError"

    async def test_last_attempt_with_a_healthy_target_keeps_its_own_error(
        self, sqlite_instance: MemoryInterface
    ) -> None:
        target = HealthCheckedTarget()
        target.failed_attack_requests = 1
        scenario = await _initialized_scenario_async(objective_target=target, max_retries=0)

        with pytest.raises(ScenarioPartialFailureException):
            await scenario.run_async()

        assert (target.probes, target.attack_requests) == (1, 1)
        [stored] = await sqlite_instance.get_scenario_results_async()
        assert stored.error_type == "ScenarioPartialFailureException"

    async def test_retry_reuses_what_the_failed_attempt_showed(self) -> None:
        target = HealthCheckedTarget()
        target.failed_attack_requests = 1
        scenario = await _initialized_scenario_async(objective_target=target, max_retries=1)

        result = await scenario.run_async()

        assert result.scenario_run_state == ScenarioRunState.COMPLETED
        assert (target.probes, target.attack_requests) == (1, 2)

    @pytest.mark.parametrize("cancelled_check", [1, 2], ids=["before-the-run", "before-a-retry"])
    async def test_cancelling_a_health_check_marks_the_run_cancelled(
        self, sqlite_instance: MemoryInterface, cancelled_check: int
    ) -> None:
        target = HealthCheckedTarget()
        target.failed_attack_requests = 1
        scenario = await _initialized_scenario_async(objective_target=target, max_retries=1)
        outcomes: list[BaseException | None] = [None] * (cancelled_check - 1) + [asyncio.CancelledError()]

        with (
            patch(
                "pyrit.scenario.core.scenario.ensure_targets_healthy_async",
                new_callable=AsyncMock,
                side_effect=outcomes,
            ),
            pytest.raises(asyncio.CancelledError),
        ):
            await scenario.run_async()

        [stored] = await sqlite_instance.get_scenario_results_async()
        assert stored.scenario_run_state == ScenarioRunState.CANCELLED
        assert stored.number_tries == cancelled_check - 1

    async def test_inconclusive_check_does_not_stop_the_run(self) -> None:
        target = HealthCheckedTarget()
        target.probe_errors = [RateLimitException()]
        scenario = await _initialized_scenario_async(objective_target=target, max_retries=0)

        result = await scenario.run_async()

        assert result.scenario_run_state == ScenarioRunState.COMPLETED
        assert target.attack_requests == 1

    async def test_unhealthy_scorer_target_fails_the_run(self) -> None:
        verdict = json.dumps({"score_value": "false", "rationale": "r", "description": "d", "metadata": ""})
        target, judge = HealthCheckedTarget(), HealthCheckedTarget(reply=verdict)
        judge.set_model_name(model_name="judge-model")
        judge.probe_errors = [_auth_error()]
        scenario = await _initialized_scenario_async(objective_target=target, max_retries=0, judge=judge)

        with pytest.raises(TargetUnhealthyError, match="judge-model"):
            await scenario.run_async()

        assert (target.attack_requests, judge.attack_requests) == (0, 0)

    async def test_attacks_inside_the_run_reuse_its_checks(self) -> None:
        target = HealthCheckedTarget()
        scenario = await _initialized_scenario_async(objective_target=target, max_retries=0)

        await scenario.run_async()

        assert (target.probes, target.attack_requests) == (1, 1)

    async def test_finished_run_is_not_checked_again(self) -> None:
        target = HealthCheckedTarget()
        target.probe_errors = [None, _auth_error()]
        scenario = await _initialized_scenario_async(objective_target=target, max_retries=0)
        await scenario.run_async()

        result = await scenario.run_async()

        assert result.scenario_run_state == ScenarioRunState.COMPLETED
        assert (target.probes, target.attack_requests) == (1, 1)


@pytest.mark.usefixtures("patch_central_database")
async def test_scenario_sends_no_check_when_checks_are_off() -> None:
    target = HealthCheckedTarget()
    target.probe_errors = [_auth_error()]
    scenario = await _initialized_scenario_async(objective_target=target, max_retries=0)

    result = await scenario.run_async()

    assert result.scenario_run_state == ScenarioRunState.COMPLETED
    assert target.probes == 0
