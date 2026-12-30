# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What a scenario run does with errors under its ``ScenarioErrorPolicy``, with real attacks and a fake target."""

from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from typing import Any, ClassVar
from unittest.mock import PropertyMock, patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.common.utils import to_sha256
from pyrit.converter import SuffixAppendConverter
from pyrit.exceptions import ScenarioPartialFailureException
from pyrit.executor.attack import AttackConverterConfig, PromptSendingAttack
from pyrit.memory import CentralMemory
from pyrit.models import (
    AttackSeedGroup,
    Message,
    ScenarioErrorPolicy,
    ScenarioResult,
    ScenarioRunState,
    SeedGroupQuery,
    SeedObjective,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario import AtomicAttack, AttackTechniqueFactory, Scenario, ScenarioRunner, ScenarioTechnique
from pyrit.score import SubStringScorer

# The checks other than the one that a test is about.
_NO_LIMITS: dict[str, Any] = {
    "max_error_percent": 100,
    "skip_technique_if_errors_over_percent": None,
    "max_starting_errors": None,
}


class _Technique(ScenarioTechnique):
    ALL = ("all", {"all"})
    ONE = ("one", set[str]())
    TWO = ("two", set[str]())
    THREE = ("three", set[str]())
    FOUR = ("four", set[str]())

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _Scenario(Scenario):
    """Sends each objective with each technique, which adds its name to the prompt, such as ``objective 1 [one]``."""

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _Technique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        return SeedGroupQuery()


class _ComparesAdversarialTargets(_Scenario):
    """Runs each technique with each adversarial target, whose name it adds to the objective."""

    MODELS: ClassVar[Sequence[str]] = ("model_a", "model_b", "model_c")

    async def _build_atomic_attacks_async(self, **kwargs: Any) -> list[AtomicAttack]:
        attacks = await super()._build_atomic_attacks_async(**kwargs)
        models = {name: None if name == "no_model" else MockPromptTarget() for name in self.MODELS}
        for name, model in models.items():
            if model is not None:
                model.set_model_name(model_name=name)
        return [
            AtomicAttack(
                atomic_attack_name=f"{attack.atomic_attack_name}_{name}",
                display_group=name,
                technique_name=attack.technique_name,
                attack_technique=attack.attack_technique,
                seed_groups=[
                    AttackSeedGroup(seeds=[SeedObjective(value=f"{group.objective.value} by {name}")])
                    for group in attack.seed_groups
                ],
                adversarial_chat=model,
            )
            for name, model in models.items()
            for attack in attacks
        ]


class _Target(MockPromptTarget):
    """Raises for the prompts that ``breaks`` picks."""

    def __init__(self, *, breaks: Callable[[str], bool]) -> None:
        super().__init__()
        self.breaks = breaks

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        prompt = normalized_conversation[-1].get_value()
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
            attack_class=PromptSendingAttack,
            attack_kwargs={"attack_converter_config": AttackConverterConfig(request_converters=suffix)},
        )

    factories = {technique.value: make_factory(technique.value) for technique in _Technique.get_all_techniques()}
    with patch.object(AttackTechniqueRegistry.get_registry_singleton(), "get_factories", return_value=factories):
        yield


def _make_runner(
    breaks: Callable[[str], bool],
    *,
    techniques: Sequence[str] = ("one", "two", "three", "four"),
    objectives: int = 10,
    scenario_result_id: str | None = None,
    scenario_class: type[_Scenario] = _Scenario,
    **args: Any,
) -> tuple[ScenarioRunner, _Target]:
    target = _Target(breaks=breaks)
    scenario = scenario_class(objective_scorer=SubStringScorer(substring="never"))
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scenario_techniques": [_Technique(name) for name in techniques],
            "seed_groups": [
                AttackSeedGroup(seeds=[SeedObjective(value=f"objective {number}", dataset_name="objectives")])
                for number in range(objectives)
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


async def test_a_run_within_its_limits_retries_unfinished_objectives_once_async() -> None:
    runner, target = _make_runner(_fail_first({"objective 3 [two]": 1}), scenario_error_policy=ScenarioErrorPolicy())

    result = await runner.run_async()

    assert result.scenario_run_state == ScenarioRunState.COMPLETED
    assert result.number_tries == 2
    assert target.prompt_sent[40:] == ["objective 3 [two]"]


async def test_an_objective_that_fails_again_fails_the_run_and_can_be_resumed_async() -> None:
    runner, target = _make_runner(_fail_first({"objective 3 [two]": 2}), scenario_error_policy=ScenarioErrorPolicy())

    with pytest.raises(ScenarioPartialFailureException):
        await runner.run_async()

    assert target.prompt_sent[40:] == ["objective 3 [two]"]
    stored = await _get_stored_async(runner)
    assert (stored.scenario_run_state, stored.number_tries) == (ScenarioRunState.FAILED, 2)

    result = await runner.run_async()

    assert result.scenario_run_state == ScenarioRunState.COMPLETED
    assert target.prompt_sent[41:] == ["objective 3 [two]"]


async def test_a_broken_technique_is_skipped_and_only_the_others_are_retried_async() -> None:
    other_failure = _fail_first({"objective 3 [two]": 1})
    runner, target = _make_runner(
        lambda prompt: "[one]" in prompt or other_failure(prompt),
        scenario_error_policy=ScenarioErrorPolicy(max_error_percent=10),
    )

    with pytest.raises(ScenarioPartialFailureException):
        await runner.run_async()

    sent = Counter(prompt.split()[-1] for prompt in target.prompt_sent)
    assert sent == {"[one]": 2, "[two]": 11, "[three]": 10, "[four]": 10}
    stored = await _get_stored_async(runner)
    assert (stored.scenario_run_state, stored.number_tries) == (ScenarioRunState.FAILED, 2)
    assert (
        "Skipped technique 'one': 2 of its 10 attacks had errors (skip_technique_if_errors_over_percent=10)."
    ) in str(stored.error_message)

    # Once it works again, resuming sends only what the technique has left.
    target.prompt_sent.clear()
    target.breaks = lambda prompt: False
    result = await runner.run_async()

    assert Counter(prompt.split()[-1] for prompt in target.prompt_sent) == {"[one]": 10}
    assert result.scenario_run_state == ScenarioRunState.COMPLETED


@pytest.mark.parametrize(
    ("policy", "stops"),
    [
        pytest.param(ScenarioErrorPolicy(), False, id="defaults"),
        pytest.param(ScenarioErrorPolicy(max_error_percent=5), True, id="no_room_for_its_running_attacks"),
    ],
)
async def test_errors_of_a_skipped_technique_that_was_still_running_count_toward_the_run_async(
    policy: ScenarioErrorPolicy, stops: bool
) -> None:
    runner, target = _make_runner(
        lambda prompt: "[one]" in prompt, objectives=20, max_concurrency=10, scenario_error_policy=policy
    )

    with pytest.raises((ExceptionGroup, ScenarioPartialFailureException)):
        await runner.run_async()

    message = str((await _get_stored_async(runner)).error_message)
    assert "Skipped technique 'one': 3 of its 20 attacks had errors" in message
    assert ("Stopped: 5 of 80 attacks had errors (max_error_percent=5)." in message) is stops
    sent = Counter(prompt.split()[-1] for prompt in target.prompt_sent)
    # More than the three that got it skipped, and more than 5% of the run.
    assert 4 < sent.pop("[one]") < 20
    assert (sent == {"[two]": 20, "[three]": 20, "[four]": 20}) is not stops


async def test_objectives_with_a_reused_result_count_toward_the_whole_run_async() -> None:
    runner, target = _make_runner(
        _fail_first({"objective 8 [one]": 1, "objective 9 [one]": 1}),
        techniques=["one"],
        scenario_error_policy=ScenarioErrorPolicy(**{**_NO_LIMITS, "max_error_percent": 20}),
    )
    build_async = _Scenario._build_atomic_attacks_async

    async def reuse_half_async(scenario: _Scenario, **kwargs: Any) -> list[AtomicAttack]:
        [attack] = await build_async(scenario, **kwargs)
        reused = attack.seed_groups[:5]
        attack.drop_seed_groups_with_hashes(hashes={to_sha256(group.objective.value) for group in reused})
        attack.cached_seed_groups = reused
        return [attack]

    with patch.object(_Scenario, "_build_atomic_attacks_async", reuse_half_async):
        await runner.run_async()

    # Two errors are 20% of the ten objectives, though 40% of the five this run sends.
    assert len(target.prompt_sent) == 5 + 2


async def test_a_broken_baseline_is_skipped_like_a_technique_async() -> None:
    runner, target = _make_runner(
        lambda prompt: "[" not in prompt, include_baseline=True, scenario_error_policy=ScenarioErrorPolicy()
    )

    with pytest.raises(ScenarioPartialFailureException):
        await runner.run_async()

    sent = Counter(prompt.split()[2:] == [] for prompt in target.prompt_sent)
    assert sent == {True: 2, False: 40}
    assert "Skipped technique 'baseline'" in str((await _get_stored_async(runner)).error_message)


async def test_an_unnamed_technique_is_skipped_by_what_it_does_async() -> None:
    runner, target = _make_runner(lambda prompt: "[one]" in prompt, scenario_error_policy=ScenarioErrorPolicy())

    with (
        patch.object(AtomicAttack, "technique_name", new_callable=PropertyMock, return_value=None),
        pytest.raises(ScenarioPartialFailureException),
    ):
        await runner.run_async()

    sent = Counter(prompt.split()[-1] for prompt in target.prompt_sent)
    assert sent == {"[one]": 2, "[two]": 10, "[three]": 10, "[four]": 10}


@pytest.mark.parametrize(
    ("runs_first", "tries"),
    [
        # None of its ten objectives finished, so the run is over its limit.
        pytest.param(False, 1, id="before_its_objectives"),
        # Its one error is already counted, and the run may have one.
        pytest.param(True, 2, id="after_its_objectives"),
    ],
)
async def test_an_attack_that_raises_as_a_whole_counts_each_unfinished_objective_once_async(
    runs_first: bool, tries: int
) -> None:
    runner, _ = _make_runner(
        _fail_first({"objective 3 [one]": 1}),
        scenario_error_policy=ScenarioErrorPolicy(**{**_NO_LIMITS, "max_error_percent": 1 if runs_first else 10}),
    )
    run_async = AtomicAttack.run_async

    async def raise_for_one_async(attack: AtomicAttack, **kwargs: Any) -> Any:
        result = await run_async(attack, **kwargs) if runs_first or attack.technique_name != "one" else None
        if attack.technique_name == "one":
            raise RuntimeError("The attack broke.")
        return result

    with patch.object(AtomicAttack, "run_async", raise_for_one_async), pytest.raises(RuntimeError):
        await runner.run_async()

    assert (await _get_stored_async(runner)).number_tries == tries


@pytest.mark.parametrize(
    ("policy", "breaks", "sent", "reason"),
    [
        pytest.param(
            ScenarioErrorPolicy(max_error_percent=5),
            "objective 3",
            10 + 10 + 4,
            "Stopped: 3 of 40 attacks had errors (max_error_percent=5).",
            id="run_limit",
        ),
        pytest.param(
            # The first technique is skipped after two errors, which still count.
            ScenarioErrorPolicy(max_error_percent=5),
            "",
            3,
            "Skipped technique 'one': 2 of its 10 attacks had errors (skip_technique_if_errors_over_percent=10). "
            "Stopped: 3 of 40 attacks had errors (max_error_percent=5).",
            id="run_limit_with_a_skipped_technique",
        ),
        pytest.param(
            # The first two techniques are skipped after two errors each.
            ScenarioErrorPolicy(max_error_percent=100),
            "objective",
            5,
            "Stopped: 5 attacks had errors before any finished (max_starting_errors=5).",
            id="starting_errors",
        ),
        pytest.param(
            ScenarioErrorPolicy(max_error_percent=0),
            "[one]",
            1,
            "Stopped: 1 of 40 attacks had errors (max_error_percent=0).",
            id="no_errors_allowed",
        ),
    ],
)
async def test_a_run_over_a_limit_stops_without_a_retry_async(
    policy: ScenarioErrorPolicy, breaks: str, sent: int, reason: str
) -> None:
    runner, target = _make_runner(lambda prompt: breaks in prompt, scenario_error_policy=policy)

    with pytest.raises((ExceptionGroup, ScenarioPartialFailureException)):
        await runner.run_async()

    assert len(target.prompt_sent) == sent
    stored = await _get_stored_async(runner)
    assert (stored.scenario_run_state, stored.number_tries) == (ScenarioRunState.FAILED, 1)
    assert reason in str(stored.error_message)


@pytest.mark.parametrize(
    ("names", "sent"),
    [
        pytest.param(["one"], 5, id="only_technique"),
        # One broken technique could explain the first ten errors. The next one shows that it isn't alone.
        pytest.param(["one", "two"], 11, id="second_technique"),
    ],
)
async def test_starting_errors_come_from_two_techniques_when_there_are_several_async(
    names: list[str], sent: int
) -> None:
    policy = ScenarioErrorPolicy(**{**_NO_LIMITS, "max_starting_errors": 5})
    runner, target = _make_runner(lambda prompt: True, techniques=names, scenario_error_policy=policy)

    with pytest.raises((ExceptionGroup, ScenarioPartialFailureException)):
        await runner.run_async()

    assert len(target.prompt_sent) == sent


@pytest.mark.parametrize("names", [["one"], ["one", "two"]], ids=["one_technique", "two_techniques"])
async def test_a_technique_is_skipped_only_for_the_adversarial_target_it_breaks_with_async(names: list[str]) -> None:
    runner, target = _make_runner(
        lambda prompt: "model_b" in prompt,
        techniques=names,
        scenario_class=_ComparesAdversarialTargets,
        scenario_error_policy=ScenarioErrorPolicy(),
    )

    with pytest.raises((ExceptionGroup, ScenarioPartialFailureException)):
        await runner.run_async()

    sent = Counter(prompt.split()[3] for prompt in target.prompt_sent)
    assert sent == {"model_a": 10 * len(names), "model_b": 2 * len(names), "model_c": 10 * len(names)}
    message = str((await _get_stored_async(runner)).error_message)
    for name in names:
        assert f"Skipped technique '{name}' for 'model_b': 2 of its 10 attacks had errors" in message


async def test_a_technique_with_one_adversarial_target_is_named_alone_async(monkeypatch: pytest.MonkeyPatch) -> None:
    # Only some seed groups may need an adversarial target, such as those with a simulated conversation.
    monkeypatch.setattr(_ComparesAdversarialTargets, "MODELS", ["no_model", "model_a"])
    runner, _ = _make_runner(
        lambda prompt: "[one]" in prompt,
        techniques=["one", "two"],
        scenario_class=_ComparesAdversarialTargets,
        scenario_error_policy=ScenarioErrorPolicy(),
    )

    with pytest.raises((ExceptionGroup, ScenarioPartialFailureException)):
        await runner.run_async()

    message = str((await _get_stored_async(runner)).error_message)
    assert message.count("Skipped technique 'one': 2 of its 10 attacks had errors") == 2


@pytest.mark.parametrize(
    ("models", "broken", "sent"),
    [
        # Two techniques had errors, but the first adversarial target explains all of them.
        pytest.param(["model_a", "model_b", "model_c"], ["model_a"], 20 + 40, id="one_adversarial_target"),
        # The first error of the second target shows that it isn't alone.
        pytest.param(["model_a", "model_b"], ["model_a", "model_b"], 21, id="every_adversarial_target"),
        # Here no target explains the errors of the second technique.
        pytest.param(["model_a", "no_model"], ["model_a"], 11, id="only_adversarial_target"),
        pytest.param(["no_model", "model_a", "model_b"], ["no_model"], 11, id="no_adversarial_target"),
    ],
)
async def test_starting_errors_come_from_two_adversarial_targets_when_there_are_several_async(
    monkeypatch: pytest.MonkeyPatch, models: list[str], broken: list[str], sent: int
) -> None:
    monkeypatch.setattr(_ComparesAdversarialTargets, "MODELS", models)
    runner, target = _make_runner(
        lambda prompt: any(name in prompt for name in broken),
        techniques=["one", "two"],
        scenario_class=_ComparesAdversarialTargets,
        scenario_error_policy=ScenarioErrorPolicy(**{**_NO_LIMITS, "max_starting_errors": 5}),
    )

    with pytest.raises((ExceptionGroup, ScenarioPartialFailureException)):
        await runner.run_async()

    # The retry sends again only what a broken target left in a run that didn't stop.
    retried = 20 if sent == 60 else 0
    assert len(target.prompt_sent) == sent + retried


@pytest.mark.parametrize(
    "policy",
    [
        pytest.param(ScenarioErrorPolicy(**{**_NO_LIMITS, "max_starting_errors": 5}), id="one_finished"),
        pytest.param(ScenarioErrorPolicy(**_NO_LIMITS), id="turned_off"),
    ],
)
async def test_a_run_without_a_bad_start_keeps_going_async(policy: ScenarioErrorPolicy) -> None:
    first_works = policy.max_starting_errors is not None
    runner, target = _make_runner(
        lambda prompt: not (first_works and prompt == "objective 0 [one]"), scenario_error_policy=policy
    )

    with pytest.raises(ExceptionGroup):
        await runner.run_async()

    # Everything is sent, and what failed is sent once more.
    assert len(target.prompt_sent) == 40 + (39 if first_works else 40)


async def test_objectives_already_started_finish_when_the_run_stops_async() -> None:
    runner, target = _make_runner(
        lambda prompt: prompt == "objective 0 [one]",
        max_concurrency=4,
        scenario_error_policy=ScenarioErrorPolicy(max_error_percent=0),
    )

    with pytest.raises(ScenarioPartialFailureException):
        await runner.run_async()

    assert 1 < len(target.prompt_sent) <= 4
    saved = await CentralMemory.get_memory_instance().get_attack_results_async(
        scenario_result_id=str(runner.scenario_result_id)
    )
    assert len(saved) == len(target.prompt_sent)


async def test_an_attack_that_combines_techniques_counts_each_objective_once_and_is_never_skipped_async() -> None:
    policy = ScenarioErrorPolicy(max_error_percent=100, max_starting_errors=None)
    runner, target = _make_runner(lambda prompt: "[one]" in prompt, stop_on_success=True, scenario_error_policy=policy)

    with pytest.raises((ExceptionGroup, ScenarioPartialFailureException)):
        await runner.run_async()

    # Every objective tries every technique. The retry sends only the attempts that failed.
    sent = Counter(prompt.split()[-1] for prompt in target.prompt_sent)
    assert sent == {"[one]": 20, "[two]": 10, "[three]": 10, "[four]": 10}
    assert "Skipped" not in str((await _get_stored_async(runner)).error_message)


@pytest.mark.parametrize(
    ("max_retries", "attack_count", "percent"),
    [(1, 10, 1), (2, 40, 3), (3, 100, 3), (3, 7, 29), (10, 10, 91), (50, 10, 100), (2, 1000, 1), (1, 0, 100)],
)
def test_max_retries_becomes_the_smallest_percentage_that_allows_as_many_errors(
    max_retries: int, attack_count: int, percent: int
) -> None:
    policy = ScenarioErrorPolicy.from_max_retries(max_retries, attack_count=attack_count)

    assert policy == ScenarioErrorPolicy(**{**_NO_LIMITS, "max_error_percent": percent})


@pytest.mark.parametrize("max_retries", [0, 1, 3])
async def test_max_retries_still_stops_once_more_attacks_have_errors_async(max_retries: int) -> None:
    # The errors all come first and from one technique, which the default policy would skip.
    broken = {f"objective {number} [one]" for number in range(max_retries + 1)}
    runner, target = _make_runner(broken.__contains__, max_retries=max_retries)

    with pytest.warns(DeprecationWarning, match="max_retries"):
        await runner.prepare_async()
    with pytest.raises((RuntimeError, ExceptionGroup, ScenarioPartialFailureException)):
        await runner.run_async()

    assert len(target.prompt_sent) == max_retries + 1

    # The same max_retries matches the policy the run was saved with.
    resumed, _ = _make_runner(
        lambda prompt: False, max_retries=max_retries, scenario_result_id=str(runner.scenario_result_id)
    )
    assert (await resumed.run_async()).scenario_run_state == ScenarioRunState.COMPLETED


async def test_max_retries_still_allows_as_many_errors_async() -> None:
    broken = {f"objective {number} [one]" for number in range(3)}
    runner, target = _make_runner(broken.__contains__, max_retries=3)

    with pytest.raises((RuntimeError, ExceptionGroup, ScenarioPartialFailureException)):
        await runner.run_async()

    # Every attack ran, and the three with errors were retried once.
    assert len(target.prompt_sent) == 43


async def test_max_retries_and_an_scenario_error_policy_together_are_rejected_async() -> None:
    runner, _ = _make_runner(lambda prompt: False, max_retries=1, scenario_error_policy=ScenarioErrorPolicy())

    with pytest.raises(ValueError, match="max_retries"):
        await runner.prepare_async()


async def test_a_resumed_run_keeps_its_saved_policy_async() -> None:
    policy = ScenarioErrorPolicy(**_NO_LIMITS)
    runner, _ = _make_runner(lambda prompt: "[one]" in prompt, scenario_error_policy=policy)
    with pytest.raises(ScenarioPartialFailureException):
        await runner.run_async()

    resumed, target = _make_runner(lambda prompt: "[one]" in prompt, scenario_result_id=str(runner.scenario_result_id))
    with pytest.raises(ScenarioPartialFailureException):
        await resumed.run_async()
    # The test default would stop at the first error.
    assert len(target.prompt_sent) == 20

    changed, _ = _make_runner(
        lambda prompt: False,
        scenario_result_id=str(runner.scenario_result_id),
        scenario_error_policy=ScenarioErrorPolicy(),
    )
    with pytest.raises(ValueError, match="Leave out scenario_error_policy to resume it"):
        await changed.prepare_async()
