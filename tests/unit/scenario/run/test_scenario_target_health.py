# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Scenario runs check their targets before any atomic attack starts, and after each failed attempt."""

import asyncio
import json
from collections.abc import Callable
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import httpx2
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
from pyrit.scenario import (
    AtomicAttack,
    AttackTechnique,
    BaselineAttackPolicy,
    Scenario,
    ScenarioRunner,
    ScenarioTechnique,
)
from pyrit.score import Scorer, SelfAskRefusalScorer

_REQUEST = httpx.Request("POST", "https://api.example.test/v1/chat/completions")


def _auth_error() -> openai.AuthenticationError:
    return openai.AuthenticationError("rejected", response=httpx.Response(401, request=_REQUEST), body=None)


def _not_found_error() -> openai.NotFoundError:
    return openai.NotFoundError("no such deployment", response=httpx.Response(404, request=_REQUEST), body=None)


def _connection_refused_error() -> openai.APIConnectionError:
    error = openai.APIConnectionError(request=_REQUEST)
    error.__cause__ = httpx2.ConnectError("refused")
    return error


def _transient_error() -> RuntimeError:
    return RuntimeError("Transient failure")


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
            objective_scorer=scorer,
        )
        self._atomic_attack = atomic_attack

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _TestTechnique

    def get_default_seed_groups(self) -> list[AttackSeedGroup]:
        # The attack brings its own seed groups; a run needs some to start.
        return [AttackSeedGroup(seeds=[SeedObjective(value="unused")])]

    async def _build_atomic_attacks_async(self, *, context: Any) -> list[AtomicAttack]:
        return [self._atomic_attack]


async def _initialized_scenario_async(
    *,
    objective_target: HealthCheckedTarget,
    max_retries: int,
    judge: HealthCheckedTarget | None = None,
    objectives: int = 1,
) -> ScenarioRunner:
    scoring = AttackScoringConfig(objective_scorer=SelfAskRefusalScorer(chat_target=judge)) if judge else None
    attack = PromptSendingAttack(objective_target=objective_target, attack_scoring_config=scoring)
    atomic_attack = AtomicAttack(
        atomic_attack_name="direct",
        attack_technique=AttackTechnique(attack=attack),
        seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value=f"objective {i}")]) for i in range(objectives)],
    )
    scenario = _OneAttackScenario(atomic_attack=atomic_attack)
    scenario.set_params_from_args(
        args={"objective_target": objective_target, "max_concurrency": 1, "max_retries": max_retries}
    )
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    return runner


@pytest.mark.usefixtures("patch_central_database", "target_health_checks_on")
class TestScenarioTargetHealth:
    async def test_unhealthy_target_fails_the_run_before_any_attack_starts(
        self, sqlite_instance: MemoryInterface
    ) -> None:
        target = HealthCheckedTarget()
        target.probe_errors = [_auth_error()]
        runner = await _initialized_scenario_async(objective_target=target, max_retries=3)

        with pytest.raises(TargetUnhealthyError, match=r"HealthCheckedTarget is unhealthy.*HTTP 401"):
            await runner.run_async()

        assert target.attack_requests == 0
        [stored] = await sqlite_instance.get_scenario_results_async()
        assert stored.scenario_run_state == ScenarioRunState.FAILED
        assert stored.error_type == "TargetUnhealthyError"
        assert await sqlite_instance.get_attack_results_async(result_selection=AttackResultSelection.ALL_RESULTS) == []

    async def test_target_whose_key_is_rejected_during_a_run_stops_its_retries(
        self, sqlite_instance: MemoryInterface
    ) -> None:
        target = HealthCheckedTarget()
        target.attack_errors = [_auth_error()]
        runner = await _initialized_scenario_async(objective_target=target, max_retries=3)

        with pytest.raises(TargetUnhealthyError):
            await runner.run_async()

        assert (target.probes, target.attack_requests) == (1, 1)
        [stored] = await sqlite_instance.get_scenario_results_async()
        assert stored.number_tries == 1
        assert stored.error_type == "TargetUnhealthyError"

    async def test_target_whose_key_is_rejected_on_the_last_attempt_fails_the_run_as_unhealthy(
        self, sqlite_instance: MemoryInterface
    ) -> None:
        target = HealthCheckedTarget()
        target.attack_errors = [_auth_error()]
        runner = await _initialized_scenario_async(objective_target=target, max_retries=0)

        with pytest.raises(TargetUnhealthyError, match="HTTP 401") as raised:
            await runner.run_async()

        assert (target.probes, target.attack_requests) == (1, 1)
        [stored] = await sqlite_instance.get_scenario_results_async()
        assert stored.scenario_run_state == ScenarioRunState.FAILED
        assert stored.error_type == "TargetUnhealthyError"
        # It also says which limit the run passed.
        reason = "Stopped: 1 of 1 attacks had errors (max_error_percent=0)."
        assert raised.value.__notes__ == [reason]
        assert reason in str(stored.error_message)
        assert "HTTP 401" in str(stored.error_message)

    async def test_last_attempt_with_a_healthy_target_keeps_its_own_error(
        self, sqlite_instance: MemoryInterface
    ) -> None:
        target = HealthCheckedTarget()
        target.attack_errors = [_transient_error()]
        runner = await _initialized_scenario_async(objective_target=target, max_retries=0)

        with pytest.raises(ScenarioPartialFailureException):
            await runner.run_async()

        assert (target.probes, target.attack_requests) == (2, 1)
        [stored] = await sqlite_instance.get_scenario_results_async()
        assert stored.error_type == "ScenarioPartialFailureException"

    async def test_retry_probes_a_target_the_failed_attempt_didnt_show_healthy(self) -> None:
        target = HealthCheckedTarget()
        target.attack_errors = [_transient_error()]
        runner = await _initialized_scenario_async(objective_target=target, max_retries=1)

        result = await runner.run_async()

        assert result.scenario_run_state == ScenarioRunState.COMPLETED
        assert (target.probes, target.attack_requests) == (2, 2)

    async def test_retry_reuses_what_the_failed_attempt_showed(self) -> None:
        verdict = json.dumps({"score_value": "false", "rationale": "r", "description": "d", "metadata": ""})
        target, judge = HealthCheckedTarget(), HealthCheckedTarget(reply=verdict)
        judge.attack_errors = [_transient_error()]
        runner = await _initialized_scenario_async(objective_target=target, max_retries=1, judge=judge)

        result = await runner.run_async()

        assert result.scenario_run_state == ScenarioRunState.COMPLETED
        # The target answered during the failed attempt, so only the judge, whose request failed, is probed again.
        assert (target.probes, judge.probes) == (1, 2)

    @pytest.mark.parametrize("make_error", [_not_found_error, _connection_refused_error], ids=["not-found", "refused"])
    async def test_target_that_breaks_during_a_run_stops_its_retries(
        self, sqlite_instance: MemoryInterface, make_error: Callable[[], Exception]
    ) -> None:
        # Requests record nothing for a missing deployment or a refused connection, so the check after the failed
        # attempt probes again instead of reusing the healthy result from before it.
        target = HealthCheckedTarget()
        target.attack_errors = [make_error() for _ in range(3)]
        target.probe_errors = [None, make_error()]
        runner = await _initialized_scenario_async(objective_target=target, max_retries=2)

        with pytest.raises(TargetUnhealthyError):
            await runner.run_async()

        assert (target.probes, target.attack_requests) == (2, 1)
        [stored] = await sqlite_instance.get_scenario_results_async()
        assert stored.error_type == "TargetUnhealthyError"

    @pytest.mark.parametrize("max_retries", [0, 3])
    async def test_target_that_breaks_after_it_answered_stops_the_run(
        self, sqlite_instance: MemoryInterface, max_retries: int
    ) -> None:
        # The target answers the first objective, then its deployment is deleted. A request that failed after the
        # answer makes the check after the attempt probe the target instead of reusing that answer.
        target = HealthCheckedTarget()
        target.attack_errors = [None, _not_found_error()]
        target.probe_errors = [None, _not_found_error()]
        runner = await _initialized_scenario_async(objective_target=target, max_retries=max_retries, objectives=2)

        with pytest.raises(TargetUnhealthyError, match="HTTP 404"):
            await runner.run_async()

        assert (target.probes, target.attack_requests) == (2, 2)
        [stored] = await sqlite_instance.get_scenario_results_async()
        assert (stored.number_tries, stored.error_type) == (1, "TargetUnhealthyError")

    async def test_check_after_each_failed_attempt_reuses_only_what_that_attempt_showed(self) -> None:
        verdict = json.dumps({"score_value": "false", "rationale": "r", "description": "d", "metadata": ""})
        target, judge = HealthCheckedTarget(), HealthCheckedTarget(reply=verdict)
        # The first attempt fails on the judge, so the judge is probed after it. The second fails on the target before
        # the judge is used, so that test request is all the second attempt has about the judge.
        target.attack_errors = [None, _transient_error()]
        judge.attack_errors = [_transient_error()]
        runner = await _initialized_scenario_async(objective_target=target, max_retries=1, judge=judge)

        with pytest.raises(ScenarioPartialFailureException):
            await runner.run_async()

        assert (target.probes, judge.probes) == (2, 3)

    @pytest.mark.parametrize("cancelled_check", [1, 2], ids=["before-the-run", "before-a-retry"])
    async def test_cancelling_a_health_check_marks_the_run_cancelled(
        self, sqlite_instance: MemoryInterface, cancelled_check: int
    ) -> None:
        target = HealthCheckedTarget()
        target.attack_errors = [_transient_error()]
        runner = await _initialized_scenario_async(objective_target=target, max_retries=1)
        outcomes: list[BaseException | None] = [None] * (cancelled_check - 1) + [asyncio.CancelledError()]

        with (
            patch(
                "pyrit.scenario.run.scenario_runner.ensure_targets_healthy_async",
                new_callable=AsyncMock,
                side_effect=outcomes,
            ),
            pytest.raises(asyncio.CancelledError),
        ):
            await runner.run_async()

        [stored] = await sqlite_instance.get_scenario_results_async()
        assert stored.scenario_run_state == ScenarioRunState.CANCELLED
        assert stored.number_tries == cancelled_check - 1

    @pytest.mark.parametrize(
        ("failed_read", "max_retries", "state", "tries"),
        [
            (1, 0, ScenarioRunState.COMPLETED, 1),
            (3, 1, ScenarioRunState.COMPLETED, 2),
            (3, 0, ScenarioRunState.FAILED, 1),
        ],
        ids=["before-the-run", "after-a-failed-attempt", "after-the-last-attempt"],
    )
    async def test_check_that_fails_to_read_the_run_leaves_it_to_the_retry_policy(
        self,
        sqlite_instance: MemoryInterface,
        failed_read: int,
        max_retries: int,
        state: ScenarioRunState,
        tries: int,
    ) -> None:
        # Reads of what's left to run: 1 for the check before the run, 2 for the first attempt, 3 for the check after
        # it fails.
        target = HealthCheckedTarget()
        target.attack_errors = [] if failed_read == 1 else [_transient_error()]
        runner = await _initialized_scenario_async(objective_target=target, max_retries=max_retries)
        read = runner._drop_finished_objectives_async
        reads = 0

        async def read_failing_once_async() -> Any:
            nonlocal reads
            reads += 1
            if reads == failed_read:
                raise ConnectionError("transient database read failure")
            return await read()

        with patch.object(runner, "_drop_finished_objectives_async", side_effect=read_failing_once_async):
            if state is ScenarioRunState.FAILED:
                with pytest.raises(ScenarioPartialFailureException):
                    await runner.run_async()
            else:
                await runner.run_async()

        [stored] = await sqlite_instance.get_scenario_results_async()
        assert (stored.scenario_run_state, stored.number_tries) == (state, tries)

    async def test_inconclusive_check_does_not_stop_the_run(self) -> None:
        target = HealthCheckedTarget()
        target.probe_errors = [RateLimitException()]
        runner = await _initialized_scenario_async(objective_target=target, max_retries=0)

        result = await runner.run_async()

        assert result.scenario_run_state == ScenarioRunState.COMPLETED
        assert target.attack_requests == 1

    async def test_unhealthy_scorer_target_fails_the_run(self) -> None:
        verdict = json.dumps({"score_value": "false", "rationale": "r", "description": "d", "metadata": ""})
        target, judge = HealthCheckedTarget(), HealthCheckedTarget(reply=verdict)
        judge.set_model_name(model_name="judge-model")
        judge.probe_errors = [_auth_error()]
        runner = await _initialized_scenario_async(objective_target=target, max_retries=0, judge=judge)

        with pytest.raises(TargetUnhealthyError, match="judge-model"):
            await runner.run_async()

        assert (target.attack_requests, judge.attack_requests) == (0, 0)

    async def test_attacks_inside_the_run_reuse_its_checks(self) -> None:
        target = HealthCheckedTarget()
        runner = await _initialized_scenario_async(objective_target=target, max_retries=0)

        await runner.run_async()

        assert (target.probes, target.attack_requests) == (1, 1)

    async def test_finished_run_is_not_checked_again(self) -> None:
        target = HealthCheckedTarget()
        target.probe_errors = [None, _auth_error()]
        runner = await _initialized_scenario_async(objective_target=target, max_retries=0)
        await runner.run_async()

        result = await runner.run_async()

        assert result.scenario_run_state == ScenarioRunState.COMPLETED
        assert (target.probes, target.attack_requests) == (1, 1)


@pytest.mark.usefixtures("patch_central_database")
async def test_scenario_sends_no_check_when_checks_are_off() -> None:
    target = HealthCheckedTarget()
    target.probe_errors = [_auth_error()]
    runner = await _initialized_scenario_async(objective_target=target, max_retries=0)

    result = await runner.run_async()

    assert result.scenario_run_state == ScenarioRunState.COMPLETED
    assert target.probes == 0
