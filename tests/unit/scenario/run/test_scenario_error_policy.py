# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What a failed attack does to the rest of a run under each ``error_policy``, with real attacks and a fake target."""

import asyncio
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.mocks import MockPromptTarget

from pyrit.converter import SuffixAppendConverter
from pyrit.exceptions import ScenarioNoProgressException, ScenarioPartialFailureException
from pyrit.executor.attack import AttackConverterConfig, PromptSendingAttack
from pyrit.executor.attack.core.attack_preparation import AttackPreparationFailure, AttackPreparationFailureKind
from pyrit.memory import CentralMemory
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    AttackSeedGroup,
    Message,
    ScenarioResult,
    ScenarioRunState,
    SeedGroupQuery,
    SeedObjective,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario import (
    AttackTechniqueFactory,
    Scenario,
    ScenarioErrorPolicy,
    ScenarioRunner,
    ScenarioTechnique,
)
from pyrit.score import SubStringScorer


class _Technique(ScenarioTechnique):
    ALL = ("all", {"all"})
    ONE = ("one", set[str]())
    TWO = ("two", set[str]())
    THREE = ("three", set[str]())
    FOUR = ("four", set[str]())
    REFUSED = ("refused", set[str]())

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _Scenario(Scenario):
    """Sends each objective with each technique, which adds its name to the prompt, such as ``a1 [one]``."""

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _Technique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        return SeedGroupQuery()


class _Refused(PromptSendingAttack):
    """Never reaches the target, because the chat that would write its prompts refuses."""

    async def _perform_async(self, *, context: Any) -> AttackResult:
        refusal = AttackPreparationFailure(
            kind=AttackPreparationFailureKind.ADVERSARIAL_CHAT_REFUSED, reason="The chat refused."
        )
        return AttackResult(conversation_id="", objective=context.objective, metadata=refusal.to_metadata())


class _Target(MockPromptTarget):
    """Raises for the prompts that ``breaks`` picks."""

    def __init__(self, *, breaks: Callable[[str], bool]) -> None:
        super().__init__()
        self.breaks = breaks
        self.before_send_async = AsyncMock()

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        prompt = normalized_conversation[-1].get_value()
        await self.before_send_async(prompt)
        reply = await super()._send_prompt_to_target_async(normalized_conversation=normalized_conversation)
        if self.breaks(prompt):
            raise RuntimeError("The request could not be processed.")
        return reply


@pytest.fixture(autouse=True)
def techniques(patch_central_database: Any) -> Iterator[None]:
    def make_factory(name: str) -> AttackTechniqueFactory:
        suffix = ConverterConfiguration.from_converters(converters=[SuffixAppendConverter(suffix=f"[{name}]")])
        return AttackTechniqueFactory(
            name=name,
            attack_class=_Refused if name == "refused" else PromptSendingAttack,
            attack_kwargs={"attack_converter_config": AttackConverterConfig(request_converters=suffix)},
        )

    factories = {technique.value: make_factory(technique.value) for technique in _Technique.get_all_techniques()}
    with patch.object(AttackTechniqueRegistry.get_registry_singleton(), "get_factories", return_value=factories):
        yield


def _make_runner(
    breaks: Callable[[str], bool],
    *,
    scenario_class: type[Scenario] = _Scenario,
    techniques: Sequence[str] = ("one", "two", "three", "four"),
    datasets: Sequence[str] = ("a", "b", "c"),
    objectives: int = 2,
    scenario_result_id: str | None = None,
    **args: Any,
) -> tuple[ScenarioRunner, _Target]:
    target = _Target(breaks=breaks)
    scenario = scenario_class(objective_scorer=SubStringScorer(substring="never"))
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scenario_techniques": [_Technique(name) for name in techniques],
            "seed_groups": [
                AttackSeedGroup(seeds=[SeedObjective(value=f"{dataset}{number}", dataset_name=dataset)])
                for dataset in datasets
                for number in range(1, objectives + 1)
            ],
            "include_baseline": False,
            "max_concurrency": 1,
            **args,
        }
    )
    return ScenarioRunner(scenario, scenario_result_id=scenario_result_id), target


async def _get_stored_async(runner: ScenarioRunner) -> ScenarioResult:
    [stored] = await CentralMemory.get_memory_instance().get_scenario_results_async(
        scenario_result_ids=[str(runner.scenario_result_id)]
    )
    return stored


def _fail_first(failures: dict[str, int]) -> Callable[[str], bool]:
    """Fail each prompt the given number of times, then let it through."""
    left = Counter(failures)

    def breaks(prompt: str) -> bool:
        left[prompt] -= 1
        return left[prompt] >= 0

    return breaks


_PLANNED = [
    f"{objective}{suffix}"
    for objective in ("a1", "a2", "b1", "b2", "c1", "c2")
    for suffix in ("", " [one]", " [two]", " [three]", " [four]")
]


@pytest.mark.parametrize("max_concurrency", [1, 10])
@pytest.mark.parametrize("stop_on_success", [False, True])
@pytest.mark.parametrize("broken", ["[one]", "[four]", "a", "b2"])
async def test_one_broken_technique_dataset_or_objective_doesnt_stop_the_others_async(
    broken: str, stop_on_success: bool, max_concurrency: int
) -> None:
    runner, target = _make_runner(
        lambda prompt: broken in prompt,
        include_baseline=True,
        stop_on_success=stop_on_success,
        max_concurrency=max_concurrency,
    )
    failing = [prompt for prompt in _PLANNED if broken in prompt]

    with pytest.raises((ExceptionGroup, ScenarioPartialFailureException)):
        await runner.run_async()

    assert sorted(target.prompt_sent) == sorted(_PLANNED)
    stored = await _get_stored_async(runner)
    assert stored.scenario_run_state == ScenarioRunState.FAILED
    assert "The request could not be processed." in str(stored.error_message)
    saved = await CentralMemory.get_memory_instance().get_attack_results_async(
        scenario_result_id=str(runner.scenario_result_id)
    )
    errors = [one for one in saved if one.outcome == AttackOutcome.ERROR]
    assert len(errors) == len(failing) + (len({one.split()[0] for one in failing}) if stop_on_success else 0)

    # Once it works again, resuming sends only what failed.
    target.prompt_sent.clear()
    target.breaks = lambda prompt: False
    result = await runner.run_async()

    assert sorted(target.prompt_sent) == sorted(failing)
    assert result.scenario_run_state == ScenarioRunState.COMPLETED


@pytest.mark.parametrize(
    ("args", "broken", "sent"),
    [
        # Every technique and every dataset fails somewhere.
        pytest.param(
            {"objectives": 1},
            ("c1 [one]", "c1 [two]", "b1 [three]", "a1 [four]", "b1 [four]"),
            12,
            id="verdicts_in_between",
        ),
        pytest.param(
            {"stop_on_success": True},
            ("a1 [one]", "a2 [two]", "b1 [three]", "b2 [four]", "c1 [one]", "c2 [two]"),
            24,
            id="verdicts_in_the_same_sequence",
        ),
    ],
)
async def test_failures_between_verdicts_dont_stop_the_run_async(
    args: dict[str, Any], broken: tuple[str, ...], sent: int
) -> None:
    runner, target = _make_runner(lambda prompt: any(part in prompt for part in broken), **args)

    with pytest.raises(ExceptionGroup):
        await runner.run_async()

    assert len(target.prompt_sent) == sent


@pytest.mark.parametrize(
    ("args", "sent"),
    [
        pytest.param({}, 10, id="one_at_a_time"),
        # Four attacks are running at first. Each of the first four failures starts another one.
        pytest.param({"objectives": 1, "max_concurrency": 4}, 8, id="several_at_once"),
        pytest.param({"objectives": 1, "techniques": ["one"], "trials_per_objective": 3}, 5, id="trials"),
        pytest.param({"stop_on_success": True}, 20, id="sequences"),
        # A technique that never reaches the target can't show that it works, so it doesn't keep the run going.
        pytest.param(
            {"stop_on_success": True, "techniques": ["one", "refused"]}, 5, id="sequences_with_a_refused_technique"
        ),
    ],
)
async def test_a_broken_target_stops_the_run_async(args: dict[str, Any], sent: int) -> None:
    runner, target = _make_runner(lambda prompt: True, **args)

    with pytest.raises(ScenarioNoProgressException, match="This pass didn't start"):
        await runner.run_async()

    assert len(target.prompt_sent) == sent
    stored = await _get_stored_async(runner)
    assert stored.scenario_run_state == ScenarioRunState.FAILED
    assert stored.number_tries == 1
    assert "The request could not be processed." in str(stored.error_message)


async def test_a_target_that_breaks_later_stops_the_run_async() -> None:
    # The baseline, which is one attack over all six objectives, gets its verdicts first.
    runner, target = _make_runner(lambda prompt: len(target.prompt_sent) > 6, include_baseline=True)

    with pytest.raises(ScenarioNoProgressException, match="This pass didn't start 7 of its 13 attacks"):
        await runner.run_async()

    assert len(target.prompt_sent) == 6 + 10


async def test_a_broken_target_with_nothing_left_to_skip_raises_its_errors_async() -> None:
    runner, target = _make_runner(lambda prompt: True, techniques=["one", "two", "three"], datasets="a")

    with pytest.raises(ExceptionGroup):
        await runner.run_async()

    assert len(target.prompt_sent) == 6


@pytest.mark.parametrize("max_retries", [10, 1000])
async def test_a_broken_target_ends_the_run_after_one_retry_async(max_retries: int) -> None:
    runner, target = _make_runner(lambda prompt: True, max_retries=max_retries)

    with pytest.raises(ScenarioNoProgressException, match="A retry of 5 attacks got no result"):
        await runner.run_async()

    assert (await _get_stored_async(runner)).number_tries == 2
    assert len(target.prompt_sent) == 20


async def test_a_target_that_recovers_finishes_the_run_async() -> None:
    sent: list[str] = []

    def breaks(prompt: str) -> bool:
        sent.append(prompt)
        return len(sent) <= 10

    runner, target = _make_runner(breaks, max_retries=10)

    result = await runner.run_async()

    assert result.scenario_run_state == ScenarioRunState.COMPLETED
    assert result.number_tries == 2
    assert len(target.prompt_sent) == 10 + 24


@pytest.mark.parametrize(("error_policy", "sent"), [("continue", 24), ("fail_fast", 2)])
async def test_error_policy_decides_whether_a_failure_stops_new_attacks_async(error_policy: str, sent: int) -> None:
    runner, target = _make_runner(lambda prompt: "[one]" in prompt, error_policy=error_policy)

    with pytest.raises((ExceptionGroup, ScenarioPartialFailureException)):
        await runner.run_async()

    assert len(target.prompt_sent) == sent


async def test_a_scenario_sets_its_default_and_a_resume_can_change_it_async() -> None:
    class _FailsFast(_Scenario):
        ERROR_POLICY = ScenarioErrorPolicy.FAIL_FAST

    runner, target = _make_runner(lambda prompt: "[one]" in prompt, scenario_class=_FailsFast)
    with pytest.raises(ScenarioPartialFailureException):
        await runner.run_async()
    assert len(target.prompt_sent) == 2
    assert (await _get_stored_async(runner)).metadata["error_policy"] == "fail_fast"

    resumed, target = _make_runner(
        lambda prompt: "[one]" in prompt,
        scenario_class=_FailsFast,
        scenario_result_id=runner.scenario_result_id,
        error_policy="continue",
    )
    with pytest.raises(ExceptionGroup):
        await resumed.run_async()
    assert len(target.prompt_sent) == 24


async def test_a_running_attack_that_gets_a_verdict_keeps_the_run_going_async() -> None:
    runner, target = _make_runner(lambda prompt: "a1 [one]" not in target.prompt_sent, objectives=1, max_concurrency=2)

    async def hold_the_first_attack_async(prompt: str) -> None:
        if prompt != "a1 [one]":
            return
        # The target looks broken by the time only this attack is running.
        async with asyncio.timeout(TEST_WATCHDOG_SECONDS):
            while len(target.prompt_sent) < 5 or len(runner.active_executions) > 1:
                await asyncio.sleep(0.01)

    target.before_send_async.side_effect = hold_the_first_attack_async

    with pytest.raises(ExceptionGroup):
        await runner.run_async()

    assert target.prompt_sent.index("a1 [one]") == 5
    assert len(target.prompt_sent) == 12


@pytest.mark.parametrize("selected", [["one"], ["one", "refused"]])
async def test_one_failing_attack_can_use_the_whole_budget_async(selected: list[str]) -> None:
    runner, _ = _make_runner(
        _fail_first({"a1 [one]": 4}), techniques=selected, datasets="a", objectives=1, max_retries=4
    )

    assert (await runner.run_async()).number_tries == 5


@pytest.mark.parametrize(
    ("failures", "stop_on_success"),
    [
        pytest.param({"a1 [one]": 1, "b1 [one]": 2, "c1 [one]": 2}, False, id="another_attack_finished"),
        pytest.param(
            {"a1 [one]": 1, "b1 [one]": 1, "a1 [two]": 2, "b1 [two]": 2}, True, id="attempts_in_sequences_finished"
        ),
    ],
)
async def test_a_retry_that_gets_a_verdict_leaves_the_rest_of_the_budget_async(
    failures: dict[str, int], stop_on_success: bool
) -> None:
    runner, _ = _make_runner(
        _fail_first(failures), techniques=["one", "two"], objectives=1, stop_on_success=stop_on_success, max_retries=10
    )

    assert (await runner.run_async()).number_tries == 3


async def test_a_retry_that_only_reuses_verdicts_ends_the_run_async() -> None:
    runner, target = _make_runner(lambda prompt: "[two]" in prompt, objectives=4, stop_on_success=True, max_retries=100)

    with pytest.raises(ScenarioNoProgressException, match="A retry of 5 attacks got no result"):
        await runner.run_async()

    # The first pass sends everything. The retry reuses what the other techniques got, so only this one runs again.
    assert Counter(prompt[3:] for prompt in target.prompt_sent[48:]) == {"[two]": 5}
