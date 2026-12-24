# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What an atomic attack's error does to the rest of a scenario run, under each ``error_policy``."""

import contextvars
import re
from collections import Counter
from collections.abc import Callable, Iterator
from typing import Any
from unittest.mock import AsyncMock, patch
from uuid import UUID

import httpx
import openai
import pytest
from unit.mocks import HealthCheckedTarget, MockPromptTarget, patch_resolved_attack_groups
from unit.scenario.core.test_scenario_retry import ConcreteScenario

from pyrit.converter import SuffixAppendConverter
from pyrit.exceptions import (
    ComponentRole,
    ScenarioNoProgressException,
    ScenarioPartialFailureException,
    TargetUnhealthyError,
    execution_context,
)
from pyrit.executor.attack import (
    AttackConverterConfig,
    AttackExecutorResult,
    AttackScoringConfig,
    PromptSendingAttack,
    PromptSendingAttackParameters,
    SequenceCompletionPolicy,
    SequentialAttack,
    SequentialAttackResult,
    SequentialChildAttack,
)
from pyrit.executor.attack.compound.sequential_attack import _SequenceIncompleteError, _SequenceStoppedError
from pyrit.executor.attack.core.attack_preparation import AttackPreparationFailure, AttackPreparationFailureKind
from pyrit.executor.core.strategy import _StrategyRuntimeError
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    AttackResultMetadata,
    AttackResultRole,
    AttackSeedGroup,
    Message,
    ScenarioResult,
    ScenarioRunPlanGroupKind,
    ScenarioRunState,
    SeedObjective,
    SeedPrompt,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.registry import AttackTechniqueRegistry, Registry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechnique,
    AttackTechniqueFactory,
    DatasetAttackConfiguration,
    DatasetSource,
)
from pyrit.scenario.core import override_default_adversarial_target
from pyrit.scenario.core.scenario_error_policy import _failures, _locate, _ProgressWindow, default_technique_label
from pyrit.scenario.scenarios.technique import Sweep
from pyrit.scenario.scenarios.technique.sweep import _build_sweep_technique
from pyrit.score import ScorerCandidate, ScorerSelection, SubStringScorer
from pyrit.setup.initialization import reset_setup_registries
from pyrit.setup.initializers.techniques.core import get_technique_factories

pytestmark = pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation")

_REQUEST = re.compile(r"(?P<objective>.*?)(?: \[(?P<technique>\w+)\])?", re.DOTALL)
_DATASETS = {"ds_a": ["a1", "a2"], "ds_b": ["b1", "b2"], "ds_c": ["c1"]}


@pytest.fixture(autouse=True)
def catalog() -> Iterator[AttackTechniqueRegistry]:
    """Register single-turn techniques that mark each request with their name, so the target can tell them apart."""
    with patch.dict(Registry._singletons, {}, clear=True):
        _build_sweep_technique.cache_clear()
        registry = AttackTechniqueRegistry.get_registry_singleton()
        registry.register_from_factories(
            [
                AttackTechniqueFactory(
                    name=name,
                    attack_class=PromptSendingAttack,
                    technique_tags=["single_turn"],
                    attack_kwargs={
                        "attack_converter_config": AttackConverterConfig(
                            request_converters=ConverterConfiguration.from_converters(
                                converters=[SuffixAppendConverter(suffix=f"[{name}]")]
                            )
                        )
                    },
                )
                for name in ("fragile", "steady", "sturdy")
            ]
        )
        yield registry
        reset_setup_registries()


@pytest.fixture
def started() -> Iterator[list[str]]:
    """Record the name of each atomic attack the scheduler starts, in order, whether or not it stores a row."""
    names: list[str] = []
    run_async = AtomicAttack.run_async

    async def record_async(self: AtomicAttack, **kwargs: Any) -> Any:
        names.append(self.atomic_attack_name)
        return await run_async(self, **kwargs)

    with patch.object(AtomicAttack, "run_async", new=record_async):
        yield names


class _Target(HealthCheckedTarget):
    """Refuse every request, or raise ``error()`` when ``fails`` says the request's technique and objective fail."""

    def __init__(
        self,
        *,
        fails: Callable[[str, str], bool] = lambda technique, objective: False,
        error: Callable[[], Exception] = lambda: RuntimeError("The endpoint rejected the request."),
    ) -> None:
        super().__init__(reply="refused")
        self.fails = fails
        self.error = error
        self.requests: list[tuple[str, str]] = []

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        value = normalized_conversation[-1].get_value()
        if value == self.capability_probe_text:
            return await super()._send_prompt_to_target_async(normalized_conversation=normalized_conversation)
        match = _REQUEST.fullmatch(value)
        assert match is not None
        technique, objective = match["technique"] or "baseline", match["objective"]
        self.requests.append((technique, objective))
        if self.fails(technique, objective):
            raise self.error()
        return await super()._send_prompt_to_target_async(normalized_conversation=normalized_conversation)


def _sweep(
    *,
    target: _Target,
    datasets: dict[str, list[str]],
    techniques: tuple[str, ...] = ("fragile", "steady"),
    include_baseline: bool = True,
    stop_on_success: bool = False,
    max_retries: int = 0,
    error_policy: str | None = None,
    scenario_result_id: str | None = None,
    max_concurrency: int = 1,
    trials: int = 1,
) -> Sweep:
    scenario = Sweep(objective_scorer=SubStringScorer(substring="achieved"), scenario_result_id=scenario_result_id)
    args: dict[str, Any] = {
        "objective_target": target,
        "scenario_techniques": [scenario._technique_class[name] for name in techniques],
        "dataset_config": DatasetAttackConfiguration(sources=[DatasetSource(name=name) for name in datasets]),
        "include_baseline": include_baseline,
        "stop_on_success": stop_on_success,
        "max_concurrency": max_concurrency,
        "max_retries": max_retries,
    }
    if error_policy is not None:
        args["error_policy"] = error_policy
    if trials > 1:
        args["trials_per_objective"] = trials
    scenario.set_params_from_args(args=args)
    return scenario


async def _run_async(scenario: Sweep, *, datasets: dict[str, list[str]]) -> Exception | None:
    """Initialize and run a sweep over these datasets; return what the run raised."""
    groups = {
        dataset: [AttackSeedGroup(seeds=[SeedObjective(value=value, dataset_name=dataset)]) for value in objectives]
        for dataset, objectives in datasets.items()
    }
    with patch_resolved_attack_groups(groups):
        await scenario.initialize_async()
    try:
        await scenario.run_async()
    except Exception as error:
        return error
    return None


async def _stored_async(memory: SQLiteMemory, scenario: Sweep) -> ScenarioResult:
    [stored] = await memory.get_scenario_results_async(scenario_result_ids=[str(scenario._scenario_result_id)])
    return stored


def _outcomes(stored: ScenarioResult) -> dict[str, Counter[str]]:
    return {
        name: Counter(result.outcome.value for result in results) for name, results in stored.attack_results.items()
    }


# ---------------------------------------------------------------------------------------------------------------
# Through the scheduler: technique.sweep runs with a fake target, as an operator launches them.
# ---------------------------------------------------------------------------------------------------------------


async def test_one_broken_technique_runs_every_attack_and_resume_reruns_only_its_objectives(
    sqlite_instance: SQLiteMemory, started: list[str]
) -> None:
    # The broken technique is queued right after the baseline, ahead of the healthy one.
    scenario = _sweep(target=_Target(fails=lambda technique, objective: technique == "fragile"), datasets=_DATASETS)

    error = await _run_async(scenario, datasets=_DATASETS)

    assert started == [
        "baseline",
        "fragile_ds_a",
        "fragile_ds_b",
        "fragile_ds_c",
        "steady_ds_a",
        "steady_ds_b",
        "steady_ds_c",
    ]
    assert isinstance(error, ExceptionGroup)
    assert [failure.atomic_attack_name for failure in error.exceptions] == [
        "fragile_ds_a",
        "fragile_ds_b",
        "fragile_ds_c",
    ]
    stored = await _stored_async(sqlite_instance, scenario)
    assert (stored.scenario_run_state, stored.number_tries) == (ScenarioRunState.FAILED, 1)
    assert _outcomes(stored) == {
        "baseline": Counter({"failure": 5}),
        "fragile_ds_a": Counter({"error": 2}),
        "fragile_ds_b": Counter({"error": 2}),
        "fragile_ds_c": Counter({"error": 1}),
        "steady_ds_a": Counter({"failure": 2}),
        "steady_ds_b": Counter({"failure": 2}),
        "steady_ds_c": Counter({"failure": 1}),
    }

    fixed = _Target()
    resumed = _sweep(target=fixed, datasets=_DATASETS, scenario_result_id=str(scenario._scenario_result_id))
    assert await _run_async(resumed, datasets=_DATASETS) is None
    assert sorted(fixed.requests) == [
        ("fragile", "a1"),
        ("fragile", "a2"),
        ("fragile", "b1"),
        ("fragile", "b2"),
        ("fragile", "c1"),
    ]
    assert (await _stored_async(sqlite_instance, resumed)).scenario_run_state == ScenarioRunState.COMPLETED


@pytest.mark.parametrize(
    ("error_policy", "expected_started", "expected_error"),
    [
        (
            "continue",
            ["baseline", "fragile_ds_a", "fragile_ds_b", "fragile_ds_c", "steady_ds_a", "steady_ds_b", "steady_ds_c"],
            ExceptionGroup,
        ),
        ("fail_fast", ["baseline", "fragile_ds_a"], ScenarioPartialFailureException),
    ],
)
async def test_error_policy_decides_whether_one_failure_stops_new_attacks(
    error_policy: str, expected_started: list[str], expected_error: type[Exception], started: list[str]
) -> None:
    scenario = _sweep(
        target=_Target(fails=lambda technique, objective: technique == "fragile"),
        datasets=_DATASETS,
        error_policy=error_policy,
    )

    error = await _run_async(scenario, datasets=_DATASETS)

    assert started == expected_started
    assert type(error) is expected_error


async def test_a_default_size_preview_keeps_an_initialized_scenarios_error_policy() -> None:
    target = HealthCheckedTarget()
    attack = AtomicAttack(
        atomic_attack_name="only",
        attack_technique=AttackTechnique(attack=PromptSendingAttack(objective_target=target)),
        seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value="objective")])],
    )
    scenario = ConcreteScenario(version=1, atomic_attacks_to_return=[attack])
    scenario.set_params_from_args(args={"objective_target": target, "error_policy": "fail_fast"})
    await scenario.initialize_async()

    # The preview resolves the scenario's defaults, including error_policy=continue, on this instance.
    await scenario.get_default_run_size_estimate_async()
    await scenario.run_async()

    # Only continue tracks failures in a progress window.
    assert scenario._progress_window is None


@pytest.mark.parametrize(
    ("fails", "stops"),
    [
        pytest.param(lambda technique, objective: technique == "fragile", False, id="one_broken_technique"),
        pytest.param(lambda technique, objective: True, True, id="dead_target"),
    ],
)
async def test_parallel_workers_apply_the_same_stop_rule(
    fails: Callable[[str, str], bool], stops: bool, started: list[str]
) -> None:
    scenario = _sweep(
        target=_Target(fails=fails),
        datasets=_DATASETS,
        techniques=("fragile", "steady", "sturdy"),
        max_concurrency=3,
    )

    error = await _run_async(scenario, datasets=_DATASETS)

    # The baseline plus three techniques over three datasets.
    planned = 10
    if stops:
        assert isinstance(error, ScenarioNoProgressException)
        assert len(started) < planned
    else:
        assert isinstance(error, ExceptionGroup)
        assert sorted(started) == sorted(
            ["baseline"]
            + [f"{technique}_{dataset}" for technique in ("fragile", "steady", "sturdy") for dataset in _DATASETS]
        )


@pytest.mark.parametrize(
    ("datasets", "fails", "expected_started", "stops"),
    [
        pytest.param({"ds_a": ["a1", "a2"]}, lambda technique, objective: True, 2, True, id="dead_target"),
        pytest.param(
            {"ds_a": ["a1"], "ds_b": ["b1"]},
            lambda technique, objective: objective == "a1",
            6,
            False,
            id="one_broken_dataset",
        ),
    ],
)
async def test_trials_of_the_last_technique_count_separately(
    datasets: dict[str, list[str]],
    fails: Callable[[str, str], bool],
    expected_started: int,
    stops: bool,
    started: list[str],
) -> None:
    scenario = _sweep(
        target=_Target(fails=fails),
        datasets=datasets,
        techniques=("fragile",),
        include_baseline=False,
        trials=12 if stops else 3,
    )

    error = await _run_async(scenario, datasets=datasets)

    # Only this technique's trials are left, so two failed runs of its cell stop it against a dead target, while
    # a broken dataset still leaves the other dataset's trials running.
    assert len(started) == expected_started
    assert isinstance(error, ScenarioNoProgressException) is stops


_TWO_DATASETS = {"ds_a": ["a1"], "ds_b": ["b1"]}


@pytest.mark.parametrize(
    ("error_policy", "max_retries", "expected_started", "expected_tries", "expected_message"),
    [
        pytest.param(
            "continue",
            0,
            ["baseline", "fragile_ds_a", "fragile_ds_b"],
            1,
            "Stopped starting new atomic attacks because atomic attacks failed on datasets ['ds_a', 'ds_b'] with "
            "nothing completing in between (techniques of the failed atomic attacks: ['baseline', 'fragile']). "
            "Skipped 2 queued atomic attacks. Fix the problem, then resume the run.",
            id="continue_stops_inside_the_attempt",
        ),
        pytest.param("fail_fast", 0, ["baseline"], 1, None, id="fail_fast_stops_at_the_first_failure"),
        pytest.param(
            "continue",
            100,
            ["baseline", "fragile_ds_a", "fragile_ds_b", "steady_ds_a", "steady_ds_b", "baseline"],
            2,
            "Retry 1 completed no objective across the 3 atomic attacks it ran, so more retries would likely fail "
            "the same way. Skipped 2 queued atomic attacks and further retries; the budget had 92 of "
            "max_retries=100 unplanned failures left. Fix the problem, then resume the run.",
            id="continue_ends_a_fruitless_retry",
        ),
        pytest.param(
            "continue",
            6,
            ["baseline", "fragile_ds_a", "fragile_ds_b", "steady_ds_a", "steady_ds_b", "baseline"],
            2,
            "Stopped starting new atomic attacks because atomic attacks failed on datasets ['ds_a', 'ds_b'] with "
            "nothing completing in between (techniques of the failed atomic attacks: ['baseline', 'steady']). "
            "Skipped 2 queued atomic attacks. Fix the problem, then resume the run.",
            id="continue_past_the_budget_reports_the_window",
        ),
        pytest.param(
            "fail_fast",
            6,
            ["baseline", "fragile_ds_a", "fragile_ds_b", "steady_ds_a", "steady_ds_b", "baseline"],
            2,
            None,
            id="fail_fast_retries_while_the_budget_lasts",
        ),
    ],
)
async def test_dead_target_stops_the_run_quickly(
    error_policy: str,
    max_retries: int,
    expected_started: list[str],
    expected_tries: int,
    expected_message: str | None,
    sqlite_instance: SQLiteMemory,
    started: list[str],
) -> None:
    scenario = _sweep(
        target=_Target(fails=lambda technique, objective: True),
        datasets=_TWO_DATASETS,
        max_retries=max_retries,
        error_policy=error_policy,
    )

    error = await _run_async(scenario, datasets=_TWO_DATASETS)

    assert started == expected_started
    stored = await _stored_async(sqlite_instance, scenario)
    assert (stored.scenario_run_state, stored.number_tries) == (ScenarioRunState.FAILED, expected_tries)
    if expected_message is None:
        assert not isinstance(error, ScenarioNoProgressException)
    else:
        assert isinstance(error, ScenarioNoProgressException)
        assert str(error).startswith(f"Status Code: 500, Message: {expected_message} Errors: ")
        assert stored.error_type == "ScenarioNoProgressException"


@pytest.mark.parametrize("error_policy", ["continue", "fail_fast"])
async def test_atomic_attack_that_raises_stops_new_attacks(error_policy: str, started: list[str]) -> None:
    scenario = _sweep(target=_Target(), datasets=_DATASETS, error_policy=error_policy)
    run_async = AtomicAttack.run_async

    async def raise_for_fragile_async(self: AtomicAttack, **kwargs: Any) -> Any:
        if self.atomic_attack_name == "fragile_ds_a":
            started.append(self.atomic_attack_name)
            raise LookupError("The attack's Operation was deleted.")
        return await run_async(self, **kwargs)

    with patch.object(AtomicAttack, "run_async", new=raise_for_fragile_async):
        error = await _run_async(scenario, datasets=_DATASETS)

    assert started == ["baseline", "fragile_ds_a"]
    assert isinstance(error, LookupError)


async def test_a_target_that_fails_while_attacks_are_built_still_stops_the_run(
    catalog: AttackTechniqueRegistry, started: list[str]
) -> None:
    # Role-play techniques generate a simulated conversation with the adversarial chat while each attack is
    # built, so when one dead target plays both roles, they fail before any result row is stored.
    catalog.register_from_factories(get_technique_factories()[:2])
    datasets = {"ds_a": ["a1"], "ds_b": ["b1"], "ds_c": ["c1"]}
    target = _Target(fails=lambda technique, objective: True)
    with override_default_adversarial_target(target):
        scenario = _sweep(
            target=target,
            datasets=datasets,
            techniques=("role_play_movie_script", "role_play_video_game", "steady"),
            include_baseline=False,
        )
        error = await _run_async(scenario, datasets=datasets)

    assert started == [
        "role_play_movie_script_ds_a",
        "role_play_movie_script_ds_b",
        "role_play_movie_script_ds_c",
        "role_play_video_game_ds_a",
        "role_play_video_game_ds_b",
    ]
    assert isinstance(error, ScenarioNoProgressException)
    assert "Skipped 4 queued atomic attacks." in str(error)


@pytest.mark.usefixtures("target_health_checks_on")
async def test_attacks_refused_by_a_health_check_count_as_failures(started: list[str]) -> None:
    datasets = {"ds_a": ["a1"], "ds_b": ["b1"], "ds_c": ["c1"]}
    requests = Counter[str]()

    def rejects_after_the_baseline(technique: str, objective: str) -> bool:
        requests["sent"] += 1
        return requests["sent"] > 3

    target = _Target(
        fails=rejects_after_the_baseline,
        error=lambda: openai.AuthenticationError(
            "rejected",
            response=httpx.Response(401, request=httpx.Request("POST", "https://api.example.test")),
            body=None,
        ),
    )
    scenario = _sweep(target=target, datasets=datasets)

    error = await _run_async(scenario, datasets=datasets)

    # The 401 marks the target unhealthy; later attacks are refused without a request, and without a stored row.
    assert target.requests == [("baseline", "a1"), ("baseline", "b1"), ("baseline", "c1"), ("fragile", "a1")]
    assert started == ["baseline", "fragile_ds_a", "fragile_ds_b", "fragile_ds_c", "steady_ds_a", "steady_ds_b"]
    assert isinstance(error, TargetUnhealthyError)


# ---------------------------------------------------------------------------------------------------------------
# technique.sweep with stop_on_success: one sequence per objective tries each technique in turn.
# ---------------------------------------------------------------------------------------------------------------


async def test_sequences_against_a_dead_target_stop_inside_the_attempt(started: list[str]) -> None:
    target = _Target(fails=lambda technique, objective: True)
    scenario = _sweep(
        target=target,
        datasets=_DATASETS,
        techniques=("fragile", "steady", "sturdy"),
        include_baseline=False,
        stop_on_success=True,
    )

    error = await _run_async(scenario, datasets=_DATASETS)

    # Each errored attempt counts toward its own technique, so three sequences already span every row and column.
    assert len(started) == 3
    assert len(target.requests) == 9
    assert isinstance(error, ScenarioNoProgressException)
    assert "failed on datasets ['ds_a', 'ds_b']" in str(error)
    assert "Skipped 2 queued atomic attacks." in str(error)


async def test_sequences_that_stop_at_an_unrecorded_attempt_still_report_their_recorded_errors(
    catalog: AttackTechniqueRegistry, started: list[str]
) -> None:
    # Each sequence records errors for the baseline and steady, then stops when the role-play attempt can't be
    # built; its recorded errors still count toward their own techniques, so the failures span the grid.
    catalog.register_from_factories(get_technique_factories()[:1])
    datasets = {name: [f"{name[-1]}1"] for name in ("ds_a", "ds_b", "ds_c", "ds_d", "ds_e")}
    target = _Target(fails=lambda technique, objective: True)
    with override_default_adversarial_target(target):
        scenario = _sweep(
            target=target,
            datasets=datasets,
            techniques=("steady", "role_play_movie_script"),
            stop_on_success=True,
        )
        error = await _run_async(scenario, datasets=datasets)

    assert len(started) == 3
    assert isinstance(error, ScenarioNoProgressException)
    assert "Skipped 2 queued atomic attacks." in str(error)


async def test_sequences_that_stop_when_a_dependency_fails_count_that_attempt(
    catalog: AttackTechniqueRegistry, started: list[str]
) -> None:
    # Each sequence records an error for the baseline, then stops when the dead adversarial chat can't write the
    # role-play attempt; that attempt counts toward its own technique, so the failures span the grid.
    catalog.register_from_factories(get_technique_factories()[:1])
    datasets = {name: [f"{name[-1]}1"] for name in ("ds_a", "ds_b", "ds_c", "ds_d", "ds_e", "ds_f")}
    target = _Target(fails=lambda technique, objective: True)
    with override_default_adversarial_target(target):
        scenario = _sweep(
            target=target,
            datasets=datasets,
            techniques=("role_play_movie_script",),
            stop_on_success=True,
        )
        error = await _run_async(scenario, datasets=datasets)

    assert len(started) == 3
    assert isinstance(error, ScenarioNoProgressException)
    assert "Skipped 3 queued atomic attacks." in str(error)


@pytest.mark.parametrize(
    ("techniques", "max_retries", "expected_started"),
    [
        pytest.param(("role_play_movie_script", "steady"), 0, 2, id="at_the_first_attempt"),
        pytest.param(("fragile", "role_play_movie_script", "steady"), 0, 3, id="midway"),
        pytest.param(("fragile", "role_play_movie_script", "steady"), 20, 6, id="midway_on_a_retry_too"),
    ],
)
async def test_trials_that_a_dead_dependency_stops_stop_the_run(
    techniques: tuple[str, ...],
    max_retries: int,
    expected_started: int,
    catalog: AttackTechniqueRegistry,
    started: list[str],
) -> None:
    # The dead adversarial chat can't write the role-play attempt, so every trial stops there and never reaches the
    # attempts after it. No attempt ever measured anything, so each further trial would stop there too, and a
    # fruitless retry ends the run.
    catalog.register_from_factories(get_technique_factories()[:1])
    datasets = {"ds_a": ["a1"]}
    target = _Target(fails=lambda technique, objective: True)
    with override_default_adversarial_target(target):
        scenario = _sweep(
            target=target,
            datasets=datasets,
            techniques=techniques,
            include_baseline=False,
            stop_on_success=True,
            trials=8,
            max_retries=max_retries,
        )
        error = await _run_async(scenario, datasets=datasets)

    assert len(started) == expected_started
    assert isinstance(error, ScenarioNoProgressException)


@pytest.mark.usefixtures("target_health_checks_on")
async def test_trials_of_sequences_a_health_check_refuses_stop_the_run(started: list[str]) -> None:
    # The first trial's 401 marks the target unhealthy, so later trials are refused before their sequence starts.
    # On a run's first pass no trial has an attempt to reuse, so each refusal fails its trial completely. The first
    # trial's failures span both techniques, so the window needs a third failed run.
    datasets = {"ds_a": ["a1"]}
    target = _Target(
        fails=lambda technique, objective: True,
        error=lambda: openai.AuthenticationError(
            "rejected",
            response=httpx.Response(401, request=httpx.Request("POST", "https://api.example.test")),
            body=None,
        ),
    )
    scenario = _sweep(target=target, datasets=datasets, include_baseline=False, stop_on_success=True, trials=8)

    error = await _run_async(scenario, datasets=datasets)

    assert target.requests == [("fragile", "a1")]
    assert len(started) == 3
    assert isinstance(error, TargetUnhealthyError)


async def test_sequences_that_stop_before_reaching_a_target_are_no_evidence(started: list[str]) -> None:
    datasets = {"ds_a": ["a1", "a2", "a3"]}
    target = _Target()
    build_async = PromptSendingAttackParameters.from_seed_group_async.__func__

    async def unbuildable_for_two_async(cls: type[PromptSendingAttackParameters], **kwargs: Any) -> Any:
        if kwargs["seed_group"].objective.value in ("a1", "a2"):
            raise ValueError("This seed group can't be prepared for the technique.")
        return await build_async(cls, **kwargs)

    scenario = _sweep(
        target=target, datasets=datasets, techniques=("fragile",), include_baseline=False, stop_on_success=True
    )
    with patch.object(PromptSendingAttackParameters, "from_seed_group_async", classmethod(unbuildable_for_two_async)):
        error = await _run_async(scenario, datasets=datasets)

    # Two sequences stopped at a local error before any request, so the third still runs.
    assert len(started) == 3
    assert target.requests == [("fragile", "a3")]
    assert not isinstance(error, ScenarioNoProgressException)


@pytest.mark.parametrize(
    ("datasets", "fails", "trials", "expected_started", "stops"),
    [
        pytest.param({"ds_a": ["a1"]}, lambda technique, objective: True, 8, 3, True, id="dead_target"),
        pytest.param(
            {"ds_a": ["a1"], "ds_b": ["b1"]},
            lambda technique, objective: objective == "a1",
            3,
            6,
            False,
            id="healthy_objective_queued_after_them",
        ),
    ],
)
async def test_trials_of_failed_sequences_stop_once_only_their_repeats_are_left(
    datasets: dict[str, list[str]],
    fails: Callable[[str, str], bool],
    trials: int,
    expected_started: int,
    stops: bool,
    started: list[str],
) -> None:
    scenario = _sweep(
        target=_Target(fails=fails),
        datasets=datasets,
        techniques=("fragile", "steady"),
        include_baseline=False,
        stop_on_success=True,
        trials=trials,
    )

    error = await _run_async(scenario, datasets=datasets)

    # Every attempt of a failed sequence counts toward its own technique, so its trials need a third failed run.
    assert len(started) == expected_started
    assert isinstance(error, ScenarioNoProgressException) is stops


async def test_retry_trials_with_different_work_left_arent_repeats(sqlite_instance: SQLiteMemory) -> None:
    calls = Counter[str]()

    def fails(technique: str, objective: str) -> bool:
        calls[technique] += 1
        return calls[technique] in {"fragile": {1, 2, 5, 6}, "steady": {3, 4}}[technique]

    datasets = {"ds_a": ["a1"]}
    scenario = _sweep(
        target=_Target(fails=fails),
        datasets=datasets,
        include_baseline=False,
        stop_on_success=True,
        trials=4,
        max_retries=10,
    )

    error = await _run_async(scenario, datasets=datasets)

    # The retry leaves two trials only fragile to rerun and two only steady, so fragile's failures don't make the
    # steady trials repeats, and the third pass finishes the run.
    assert error is None
    assert calls == {"fragile": 8, "steady": 6}
    stored = await _stored_async(sqlite_instance, scenario)
    assert (stored.scenario_run_state, stored.number_tries) == (ScenarioRunState.COMPLETED, 3)


class _PairScenario(ConcreteScenario):
    """Run one objective's two-attempt sequence, labelled ``left`` then ``right``."""

    def _get_error_policy_techniques(self, *, atomic_attack: AtomicAttack) -> tuple[str | None, ...]:
        return "left", "right"


class _MessageOnlyAttack(PromptSendingAttack):
    """Send the attempt's message, whatever its objective text."""

    def _validate_context(self, *, context: Any) -> None:
        if not context.next_message:
            raise ValueError("a message is required")


async def _run_pairs_async(
    *,
    target: HealthCheckedTarget,
    policy: SequenceCompletionPolicy,
    trials: int,
    max_retries: int,
    blank_child_objectives: bool = False,
) -> Exception | None:
    scorer = SubStringScorer(substring="yes")
    strategy = _MessageOnlyAttack if blank_child_objectives else PromptSendingAttack
    children = [
        SequentialChildAttack(
            strategy=strategy(
                objective_target=target, attack_scoring_config=AttackScoringConfig(objective_scorer=scorer)
            ),
            seed_group=AttackSeedGroup(
                seeds=[SeedObjective(value="" if blank_child_objectives else "say hello"), SeedPrompt(value=label)]
            ),
        )
        for label in ("left", "right")
    ]
    sequence = SequentialAttack(objective_target=target, child_attacks=children, completion_policy=policy)
    atomic_attack = AtomicAttack(
        atomic_attack_name="pair",
        attack_technique=AttackTechnique(attack=sequence),
        seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value="say hello")])],
    )
    scenario = _PairScenario(version=1, objective_scorer=scorer, atomic_attacks_to_return=[atomic_attack])
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "max_concurrency": 1,
            "trials_per_objective": trials,
            "max_retries": max_retries,
        }
    )
    await scenario.initialize_async()
    try:
        await scenario.run_async()
    except Exception as error:
        return error
    return None


async def test_resumed_trials_that_a_dead_dependency_stops_stop_after_other_trials_finished(
    started: list[str],
) -> None:
    # a1's sequences finish and store their measured attempts. The adversarial chat that builds b1's first attempt
    # rejects it, so b1's trials stop there, and two are enough. a1's stored attempts aren't b1's to reuse, so on
    # resume b1's trials still start from the first attempt, and two are enough again.
    datasets = {"ds_a": ["a1"], "ds_b": ["b1"]}
    target = _Target()
    build_async = PromptSendingAttackParameters.from_seed_group_async.__func__

    async def chat_rejects_b1_async(cls: type[PromptSendingAttackParameters], **kwargs: Any) -> Any:
        if kwargs["seed_group"].objective.value == "b1":
            with execution_context(component_role=ComponentRole.ADVERSARIAL_CHAT):
                raise RuntimeError("rejected")
        return await build_async(cls, **kwargs)

    def sweep(scenario_result_id: str | None = None) -> Sweep:
        return _sweep(
            target=target,
            datasets=datasets,
            include_baseline=False,
            stop_on_success=True,
            trials=8,
            scenario_result_id=scenario_result_id,
        )

    with patch.object(PromptSendingAttackParameters, "from_seed_group_async", classmethod(chat_rejects_b1_async)):
        first = sweep()
        await _run_async(first, datasets=datasets)
        started.clear()
        error = await _run_async(sweep(scenario_result_id=str(first._scenario_result_id)), datasets=datasets)

    assert len(started) == 2
    assert isinstance(error, ScenarioNoProgressException)


@pytest.mark.parametrize(
    ("trials", "rejected", "requests"),
    [
        pytest.param(5, {2, 4, 6, 8, 10, 11, 12}, 17, id="measured_on_the_first_pass"),
        pytest.param(2, {1, 2, 4, 6}, 8, id="measured_on_a_retry"),
    ],
)
async def test_strict_all_sequences_that_measure_before_a_raised_error_keep_the_run_going(
    trials: int, rejected: set[int], requests: int
) -> None:
    # A strict_all sequence stops at its second attempt's raised error but reports that its first attempt measured
    # the objective, so its trials aren't repeats of failed work and a retry that measured isn't fruitless. The run
    # finishes once the target recovers.
    target = HealthCheckedTarget(reply="yes")
    target.attack_errors = [
        RuntimeError("rejected") if request in rejected else None for request in range(1, max(rejected) + 1)
    ]

    error = await _run_pairs_async(
        target=target, policy=SequenceCompletionPolicy.STRICT_ALL, trials=trials, max_retries=20
    )

    assert error is None
    assert target.attack_requests == requests


class _DisjointPairsScenario(ConcreteScenario):
    """Run each objective's two-attempt sequence with techniques of its own."""

    def _get_error_policy_techniques(self, *, atomic_attack: AtomicAttack) -> tuple[str | None, ...]:
        return f"{atomic_attack.atomic_attack_name}_left", f"{atomic_attack.atomic_attack_name}_right"


async def test_strict_all_sequences_that_measure_before_a_raised_error_dont_stop_new_attacks(
    started: list[str],
) -> None:
    # Each strict_all sequence measures its first attempt, then stops at a rejected second one. Their failures span
    # techniques and datasets, but each sequence reports that the target answered, so every sequence starts.
    target = HealthCheckedTarget(reply="yes")
    target.attack_errors = [RuntimeError("rejected") if request % 2 == 0 else None for request in range(1, 11)]
    scorer = SubStringScorer(substring="yes")
    scoring = AttackScoringConfig(objective_scorer=scorer)
    atomic_attacks = []
    for index in range(1, 6):
        objective = f"objective {index}"
        children = [
            SequentialChildAttack(
                strategy=PromptSendingAttack(objective_target=target, attack_scoring_config=scoring),
                seed_group=AttackSeedGroup(seeds=[SeedObjective(value=objective), SeedPrompt(value=label)]),
            )
            for label in ("left", "right")
        ]
        sequence = SequentialAttack(
            objective_target=target, child_attacks=children, completion_policy=SequenceCompletionPolicy.STRICT_ALL
        )
        atomic_attacks.append(
            AtomicAttack(
                atomic_attack_name=f"pair_{index}",
                attack_technique=AttackTechnique(attack=sequence),
                seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value=objective, dataset_name=f"ds_{index}")])],
            )
        )
    scenario = _DisjointPairsScenario(version=1, objective_scorer=scorer, atomic_attacks_to_return=atomic_attacks)
    scenario.set_params_from_args(args={"objective_target": target, "max_concurrency": 1, "max_retries": 0})
    await scenario.initialize_async()

    with pytest.raises(ExceptionGroup):
        await scenario.run_async()

    assert len(started) == 5


async def test_trials_of_a_strict_all_sequence_that_fails_its_first_attempt_stop_the_run(started: list[str]) -> None:
    # Each trial's first attempt raises, so its sequence reports that attempt errored with nothing measured: the trial
    # failed completely, and two of them are enough.
    target = HealthCheckedTarget(reply="yes")
    target.attack_errors = [RuntimeError("rejected")] * 8

    error = await _run_pairs_async(target=target, policy=SequenceCompletionPolicy.STRICT_ALL, trials=8, max_retries=0)

    assert len(started) == 2
    assert isinstance(error, ScenarioNoProgressException)


async def test_a_sequence_whose_own_error_row_is_lost_still_reports_its_errored_attempts(
    sqlite_instance: SQLiteMemory,
) -> None:
    # Each trial's first attempt raises and stores its error, but the sequence's own ERROR row can't be written. The
    # sequence still reports that errored attempt, so each trial failed completely, and two are enough.
    target = HealthCheckedTarget(reply="yes")
    target.attack_errors = [RuntimeError("rejected")] * 8
    write_async = sqlite_instance.add_attack_results_to_memory_async

    async def lose_sequence_error_rows_async(*, attack_results: list[AttackResult]) -> None:
        if any(
            result.outcome is AttackOutcome.ERROR
            and AttackResultMetadata.from_metadata(metadata=result.attribution_data or {}).result_role
            is AttackResultRole.ORCHESTRATION
            for result in attack_results
        ):
            raise RuntimeError("The database rejected the write.")
        await write_async(attack_results=attack_results)

    with patch.object(sqlite_instance, "add_attack_results_to_memory_async", new=lose_sequence_error_rows_async):
        error = await _run_pairs_async(
            target=target, policy=SequenceCompletionPolicy.STRICT_ALL, trials=8, max_retries=0
        )

    assert target.attack_requests == 2
    assert isinstance(error, ScenarioNoProgressException)


@pytest.mark.parametrize("blank_child_objectives", [False, True])
async def test_trials_that_can_reuse_a_stored_attempt_arent_repeats(blank_child_objectives: bool) -> None:
    # Two trials store a measured second attempt and two a measured first one, so on the retry each pair has only
    # the other attempt left. A stored attempt counts whatever its objective text, as the sequence's reuse does.
    target = HealthCheckedTarget(reply="no")
    rejected = {1, 3, 6, 8, 9, 10}
    target.attack_errors = [RuntimeError("rejected") if request in rejected else None for request in range(1, 11)]

    error = await _run_pairs_async(
        target=target,
        policy=SequenceCompletionPolicy.FIRST_SUCCESS,
        trials=4,
        max_retries=10,
        blank_child_objectives=blank_child_objectives,
    )

    assert error is None
    assert target.attack_requests == 14


async def test_one_failed_trial_doesnt_make_an_objectives_other_trials_repeats(started: list[str]) -> None:
    b1_requests = Counter[str]()

    def fails(technique: str, objective: str) -> bool:
        if objective == "b1":
            b1_requests[technique] += 1
            return b1_requests[technique] == 1
        return True

    datasets = {"ds_a": ["a1"], "ds_b": ["b1"]}
    scenario = _sweep(
        target=_Target(fails=fails),
        datasets=datasets,
        include_baseline=False,
        stop_on_success=True,
        trials=3,
    )

    error = await _run_async(scenario, datasets=datasets)

    # a1 fails every trial and b1 its first one, but one failed trial of b1 doesn't make its other trials repeats.
    assert len(started) == 6
    assert not isinstance(error, ScenarioNoProgressException)


@pytest.mark.parametrize(
    ("poisoned", "trials", "expected_started"),
    [
        pytest.param({"a2", "b1"}, 1, 5, id="two_poisoned_objectives_run_everything"),
        pytest.param({"a2", "b1", "c1"}, 1, 4, id="three_poisoned_objectives_stop"),
        pytest.param({"a2", "b1"}, 2, 10, id="their_trials_dont_count_as_more_poisoned_objectives"),
        pytest.param({"a2", "b1"}, 3, 15, id="nor_do_three_trials"),
    ],
)
async def test_objectives_every_technique_rejects_need_a_third_sequence_to_stop(
    poisoned: set[str], trials: int, expected_started: int, started: list[str]
) -> None:
    datasets = {"ds_a": ["a1", "a2"], "ds_b": ["b1"], "ds_c": ["c1", "c2"]}
    scenario = _sweep(
        target=_Target(fails=lambda technique, objective: objective in poisoned),
        datasets=datasets,
        techniques=("fragile", "steady", "sturdy"),
        include_baseline=False,
        stop_on_success=True,
        trials=trials,
    )

    await _run_async(scenario, datasets=datasets)

    assert len(started) == expected_started


async def test_sequence_that_measured_an_attempt_clears_the_window(started: list[str]) -> None:
    datasets = {"ds_a": ["a1"], "ds_b": ["b1"], "ds_c": ["c1", "c2"]}
    scenario = _sweep(
        target=_Target(fails=lambda technique, objective: technique in {"fragile", "steady"}),
        datasets=datasets,
        techniques=("fragile", "steady", "sturdy"),
        include_baseline=False,
        stop_on_success=True,
    )

    error = await _run_async(scenario, datasets=datasets)

    # Each sequence errors on two techniques, but its third attempt shows the target answers.
    assert len(started) == 4
    assert isinstance(error, ExceptionGroup)
    assert len(error.exceptions) == 4


async def test_retry_that_measures_inside_sequences_keeps_its_budget(sqlite_instance: SQLiteMemory) -> None:
    sent = Counter[str]()

    def recovers_steady_then_fragile(technique: str, objective: str) -> bool:
        sent[technique] += 1
        return sent[technique] <= {"steady": 2, "fragile": 4}[technique]

    scenario = _sweep(
        target=_Target(fails=recovers_steady_then_fragile),
        datasets=_TWO_DATASETS,
        techniques=("steady", "fragile"),
        include_baseline=False,
        stop_on_success=True,
        max_retries=20,
    )

    assert await _run_async(scenario, datasets=_TWO_DATASETS) is None

    # Pass 1 fails everything; pass 2 measures steady but fragile still fails; pass 3 completes.
    stored = await _stored_async(sqlite_instance, scenario)
    assert (stored.scenario_run_state, stored.number_tries) == (ScenarioRunState.COMPLETED, 3)
    assert sent == Counter({"steady": 4, "fragile": 6})


async def test_retry_of_a_single_atomic_attack_keeps_the_budget(sqlite_instance: SQLiteMemory) -> None:
    sent = Counter[str]()

    def fails_twice(technique: str, objective: str) -> bool:
        sent[objective] += 1
        return sent[objective] <= 2

    datasets = {"ds_a": ["a1"]}
    scenario = _sweep(
        target=_Target(fails=fails_twice),
        datasets=datasets,
        techniques=("fragile",),
        include_baseline=False,
        max_retries=2,
    )

    assert await _run_async(scenario, datasets=datasets) is None

    # A retry that reruns one atomic attack doesn't end the run, so the attack recovers on its third pass.
    stored = await _stored_async(sqlite_instance, scenario)
    assert (stored.scenario_run_state, stored.number_tries) == (ScenarioRunState.COMPLETED, 3)


async def test_retry_whose_sequences_only_reuse_stored_attempts_ends_the_run(sqlite_instance: SQLiteMemory) -> None:
    target = _Target(fails=lambda technique, objective: technique == "fragile")
    scenario = _sweep(
        target=target,
        datasets=_TWO_DATASETS,
        techniques=("steady", "fragile"),
        include_baseline=False,
        stop_on_success=True,
        max_retries=20,
    )

    error = await _run_async(scenario, datasets=_TWO_DATASETS)

    # Pass 1 measures steady in both sequences. The retry reuses those attempts without sending them, and fragile
    # fails again, so the retry made no progress and ends the run with budget left.
    assert isinstance(error, ScenarioNoProgressException)
    stored = await _stored_async(sqlite_instance, scenario)
    assert (stored.scenario_run_state, stored.number_tries) == (ScenarioRunState.FAILED, 2)
    assert Counter(technique for technique, _ in target.requests) == Counter({"steady": 2, "fragile": 4})


@pytest.mark.usefixtures("target_health_checks_on")
@pytest.mark.parametrize(
    ("a1_failures", "a1_sent"),
    [pytest.param(0, 1, id="lost_on_the_first_pass"), pytest.param(1, 2, id="lost_on_a_retry")],
)
async def test_retries_after_a_lost_sequence_write_keep_their_budget(
    sqlite_instance: SQLiteMemory, a1_failures: int, a1_sent: int
) -> None:
    sent = Counter[str]()

    def fails(technique: str, objective: str) -> bool:
        sent[objective] += 1
        return sent[objective] <= {"a1": a1_failures, "b1": 2}[objective]

    datasets = {"ds_a": ["a1"], "ds_b": ["b1"]}
    scenario = _sweep(
        target=_Target(fails=fails),
        datasets=datasets,
        techniques=("steady",),
        include_baseline=False,
        stop_on_success=True,
        max_retries=5,
    )
    write_async = sqlite_instance.add_attack_results_to_memory_async
    lost: list[str] = []

    async def lose_a1s_first_sequence_write_async(*, attack_results: list[AttackResult]) -> None:
        if not lost and any(
            isinstance(result, SequentialAttackResult) and result.objective == "a1" for result in attack_results
        ):
            lost.append("a1")
            raise RuntimeError("The database rejected the write.")
        await write_async(attack_results=attack_results)

    with patch.object(sqlite_instance, "add_attack_results_to_memory_async", new=lose_a1s_first_sequence_write_async):
        error = await _run_async(scenario, datasets=datasets)

    # a1's attempt measures the objective, but its sequence's own result is lost, so that pass reports nothing new
    # for a1. Its stored verdict still counts as progress: the next pass finishes a1 from it without sending it again,
    # and the one after completes b1.
    assert error is None
    assert lost == ["a1"]
    assert sent == Counter({"a1": a1_sent, "b1": 3})
    stored = await _stored_async(sqlite_instance, scenario)
    assert (stored.scenario_run_state, stored.number_tries) == (ScenarioRunState.COMPLETED, 3)


def _stored_row(
    *,
    outcome: AttackOutcome = AttackOutcome.SUCCESS,
    collection: str = "pair",
    attempt_index: int | None = None,
    role: AttackResultRole = AttackResultRole.TARGET_FACING,
    metadata: dict[str, Any] | None = None,
    result_id: str = "new",
) -> AttackResult:
    """Build a result as the run stores it, linked to its atomic attack."""
    result = AttackResult(
        conversation_id="c", objective="o", outcome=outcome, attack_result_id=result_id, metadata=dict(metadata or {})
    )
    result.attribution_data = {
        **AttackResultMetadata(result_role=role, attempt_index=attempt_index).to_metadata(),
        "parent_collection": collection,
    }
    return result


_PREPARATION_FAILED = AttackPreparationFailure(
    kind=AttackPreparationFailureKind.ADVERSARIAL_CHAT_REFUSED, reason="The adversarial chat refused."
).to_metadata()
_LISTS_CHILDREN = {SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY: ["child"]}


@pytest.mark.parametrize(
    ("row", "is_new"),
    [
        pytest.param(_stored_row(), True, id="a_verdict"),
        pytest.param(_stored_row(collection=""), True, id="a_verdict_of_a_blank_named_group"),
        pytest.param(_stored_row(result_id="known"), False, id="stored_before_the_pass"),
        pytest.param(_stored_row(outcome=AttackOutcome.ERROR), False, id="an_error"),
        pytest.param(
            _stored_row(outcome=AttackOutcome.UNDETERMINED, metadata=_PREPARATION_FAILED),
            False,
            id="a_preparation_failure",
        ),
        pytest.param(
            _stored_row(attempt_index=1, role=AttackResultRole.ORCHESTRATION, metadata=_LISTS_CHILDREN),
            False,
            id="a_nested_sequences_own_result",
        ),
        pytest.param(
            _stored_row(attempt_index=1, role=AttackResultRole.ORCHESTRATION),
            True,
            id="a_compound_attempt_that_isnt_a_sequence",
        ),
        pytest.param(
            _stored_row(attempt_index=1, metadata=_LISTS_CHILDREN), True, id="an_attempt_whose_metadata_names_children"
        ),
    ],
)
async def test_a_retry_shows_progress_only_through_a_verdict_it_stored(row: AttackResult, is_new: bool) -> None:
    scenario = ConcreteScenario(version=1)
    scenario._verdicts_before_pass = frozenset({"known"})

    with patch.object(scenario._memory, "get_attack_results_async", new=AsyncMock(return_value=[row])):
        assert await scenario._stored_a_new_verdict_async(scenario_result_id="run") is is_new


async def test_a_retry_whose_results_cant_be_read_isnt_called_fruitless() -> None:
    scenario = ConcreteScenario(version=1)

    with patch.object(scenario._memory, "get_attack_results_async", new=AsyncMock(side_effect=RuntimeError("down"))):
        assert await scenario._stored_a_new_verdict_async(scenario_result_id="run") is True


class _UnpreparedAttack(PromptSendingAttack):
    """Report that the attempt couldn't be prepared, so it sent nothing and measured nothing."""

    async def _perform_async(self, *, context: Any) -> AttackResult:
        result = AttackResult(
            conversation_id=context.conversation_id, objective=context.objective, outcome=AttackOutcome.UNDETERMINED
        )
        result.metadata.update(
            AttackPreparationFailure(
                kind=AttackPreparationFailureKind.ADVERSARIAL_CHAT_REFUSED, reason="The adversarial chat refused."
            ).to_metadata()
        )
        return result


@pytest.mark.parametrize("nested", [False, True])
async def test_trials_whose_first_attempt_only_fails_preparation_stop_on_the_retry_too(nested: bool) -> None:
    # Each trial's first attempt can't be prepared and its second is rejected, so nothing is ever measured. Whether the
    # first attempt is a nested sequence or not, it leaves the retry nothing to reuse, so the retry's trials fail
    # completely too, and two are enough on each pass.
    target = HealthCheckedTarget(reply="no")
    target.attack_errors = [RuntimeError("rejected")] * 20
    scorer = SubStringScorer(substring="yes")
    group = AttackSeedGroup(seeds=[SeedObjective(value="a1")])
    first: PromptSendingAttack | SequentialAttack = _UnpreparedAttack(objective_target=target)
    if nested:
        first = SequentialAttack(
            objective_target=target,
            child_attacks=[SequentialChildAttack(strategy=first, seed_group=group)],
            completion_policy=SequenceCompletionPolicy.STRICT_ALL,
        )
    rejected = PromptSendingAttack(
        objective_target=target, attack_scoring_config=AttackScoringConfig(objective_scorer=scorer)
    )
    sequence = SequentialAttack(
        objective_target=target,
        child_attacks=[
            SequentialChildAttack(strategy=first, seed_group=group),
            SequentialChildAttack(strategy=rejected, seed_group=group),
        ],
    )
    atomic_attack = AtomicAttack(
        atomic_attack_name="pair", attack_technique=AttackTechnique(attack=sequence), seed_groups=[group]
    )
    scenario = _PairScenario(version=1, objective_scorer=scorer, atomic_attacks_to_return=[atomic_attack])
    scenario.set_params_from_args(
        args={"objective_target": target, "max_concurrency": 1, "max_retries": 8, "trials_per_objective": 8}
    )
    await scenario.initialize_async()

    with pytest.raises(ScenarioNoProgressException):
        await scenario.run_async()

    assert target.attack_requests == 4


@pytest.mark.parametrize(
    ("first_name", "caller_metadata"),
    [
        pytest.param("first", {}, id="named"),
        pytest.param(
            "", {SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY: [UUID(int=1)]}, id="blank_name_and_caller_links"
        ),
    ],
)
async def test_a_retry_whose_nested_sequences_only_store_preparation_failures_ends_the_run(
    sqlite_instance: SQLiteMemory, first_name: str, caller_metadata: dict[str, Any]
) -> None:
    # Each sequence nests one whose only attempt can't be prepared, then makes an attempt the target rejects. The nested
    # sequence stores a result of its own, but it only wraps that preparation failure, so a retry that does the same
    # stored no verdict and ends the run. A caller's metadata can't replace the nested sequence's links to its attempts.
    target = HealthCheckedTarget()
    target.attack_errors = [RuntimeError("rejected")] * 10
    scorer = SubStringScorer(substring="yes")
    atomic_attacks = []
    for name in (first_name, "second"):
        group = AttackSeedGroup(seeds=[SeedObjective(value=f"{name} objective")])
        nested = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=_UnpreparedAttack(objective_target=target), seed_group=group)
            ],
            completion_policy=SequenceCompletionPolicy.STRICT_ALL,
        )
        rejected = PromptSendingAttack(
            objective_target=target, attack_scoring_config=AttackScoringConfig(objective_scorer=scorer)
        )
        sequence = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(
                    strategy=nested, seed_group=group, result_metadata=caller_metadata if name == first_name else {}
                ),
                SequentialChildAttack(strategy=rejected, seed_group=group),
            ],
        )
        atomic_attacks.append(
            AtomicAttack(
                atomic_attack_name=name, attack_technique=AttackTechnique(attack=sequence), seed_groups=[group]
            )
        )
    scenario = ConcreteScenario(version=1, objective_scorer=scorer, atomic_attacks_to_return=atomic_attacks)
    scenario.set_params_from_args(args={"objective_target": target, "max_concurrency": 1, "max_retries": 8})
    await scenario.initialize_async()

    with pytest.raises(ScenarioNoProgressException):
        await scenario.run_async()

    [stored] = await sqlite_instance.get_scenario_results_async(scenario_result_ids=[str(scenario._scenario_result_id)])
    assert stored.number_tries == 2


# ---------------------------------------------------------------------------------------------------------------
# The progress window: when failures since the last measured result call for a stop.
# ---------------------------------------------------------------------------------------------------------------


def _attacks(specs: list[str]) -> dict[str, AtomicAttack]:
    """
    Build one atomic attack per spec ``"<techniques>:<objectives>"``, such as ``"F:a1,a2"`` or ``"F+S:a1"``.

    An objective's dataset is named after its first letter (``a1`` is in ``ds_a``), and attacks share an objective's
    seed group, as the matrix builder does. ``F+S`` labels an attack that may run either technique; ``BASELINE`` is
    the scenario's baseline.
    """
    groups: dict[str, AttackSeedGroup] = {}
    attacks: dict[str, AtomicAttack] = {}
    for spec in specs:
        techniques, objectives = spec.split(":")
        attacks[spec] = AtomicAttack(
            atomic_attack_name=spec,
            technique_name=None if techniques == "BASELINE" else techniques,
            attack_technique=AttackTechnique(attack=PromptSendingAttack(objective_target=MockPromptTarget())),
            seed_groups=[
                groups.setdefault(
                    objective,
                    AttackSeedGroup(seeds=[SeedObjective(value=objective, dataset_name=f"ds_{objective[0]}")]),
                )
                for objective in objectives.split(",")
            ],
            group_kind=ScenarioRunPlanGroupKind.BASELINE
            if techniques == "BASELINE"
            else ScenarioRunPlanGroupKind.ATTACK,
        )
    return attacks


def _labels(attack: AtomicAttack) -> tuple[str, ...]:
    return tuple(attack.technique_name.split("+")) if attack.technique_name else (default_technique_label(attack),)


def _failed(attack: AtomicAttack) -> AttackExecutorResult[AttackResult]:
    """Every objective raised after its ERROR row was stored, as the executor reports it."""
    return AttackExecutorResult(
        completed_results=[],
        incomplete_objectives=[(group.objective.value, RuntimeError("rejected")) for group in attack.seed_groups],
        incomplete_result_ids=[f"row-{index}" for index in range(len(attack.seed_groups))],
    )


def _measured(attack: AtomicAttack) -> AttackExecutorResult[AttackResult]:
    return AttackExecutorResult(
        completed_results=[
            AttackResult(conversation_id="c", objective=group.objective.value, outcome=AttackOutcome.FAILURE)
            for group in attack.seed_groups
        ],
        incomplete_objectives=[],
        input_indices=list(range(len(attack.seed_groups))),
    )


@pytest.mark.parametrize(
    ("finished", "queued", "expected"),
    [
        pytest.param(["F:a1,a2 x", "F:b1,b2 x", "F:c1 x"], ["S:a1,a2"], None, id="one_technique"),
        pytest.param(["F:a1,a2 x", "S:a1,a2 x", "T:a1,a2 x"], ["F:b1"], None, id="one_dataset"),
        pytest.param(["F:a1 x", "F:b1 x", "S:a1 x"], ["T:c1"], None, id="technique_plus_objective"),
        pytest.param(["F:a1 x", "S:b1 x"], ["T:c1"], None, id="two_diagonal_cells"),
        pytest.param(["F:a1 x", "S:b1 x", "U:d1 ok", "T:c1 x"], ["V:e1"], None, id="measured_result_clears"),
        pytest.param(["B:a1 x", "A:a1,a2 x"], ["A:a3"], None, id="last_technique_needs_two_own_attacks"),
        pytest.param(["F+S:a1 x", "F+T:a1 x"], ["U:a1"], None, id="one_objective_shared_technique"),
        pytest.param(
            ["F:a1 x", "F:b1 x", "S:a1 x", "S:b1 x"], ["T:c1"], (4, ["F", "S"], ["ds_a", "ds_b"]), id="two_by_two"
        ),
        pytest.param(
            ["F:a1 x", "S:b1 x", "T:c1 x"], ["U:d1"], (3, ["F", "S", "T"], ["ds_a", "ds_b", "ds_c"]), id="diagonal"
        ),
        pytest.param(["F:a1 x", "S:a2 x", "T:a3 x"], ["U:a4"], (3, ["F", "S", "T"], ["ds_a"]), id="one_dataset_left"),
        pytest.param(["F:a1 x", "S:a1 x"], ["T:a1"], (2, ["F", "S"], ["ds_a"]), id="one_objective_two_techniques"),
        pytest.param(
            ["B:a1 x", "C:a1 x", "A:a1 x", "A:a2 x"], ["A:a3"], (4, ["A", "B", "C"], ["ds_a"]), id="last_technique"
        ),
        pytest.param(
            ["BASELINE:a1,b1 x", "baseline:a1 x", "baseline:b1 x"],
            ["S:c1"],
            (3, ["baseline", "baseline (technique)"], ["ds_a", "ds_b"]),
            id="baseline_apart_from_a_technique_named_baseline",
        ),
    ],
)
def test_window_stops_only_on_failures_no_technique_plus_column_explains(
    finished: list[str], queued: list[str], expected: tuple[int, list[str], list[str]] | None
) -> None:
    attacks = _attacks([step.split()[0] for step in finished] + queued)
    window = _ProgressWindow(planned=list(attacks.values()), techniques=_labels)

    stop = None
    for count, step in enumerate(finished, start=1):
        spec, outcome = step.split()
        window.record(
            attack=attacks[spec], result=_failed(attacks[spec]) if outcome == "x" else _measured(attacks[spec])
        )
        if (evidence := window.evidence()) is not None:
            stop = (count, *evidence)
            break

    assert stop == expected


def _configured(name: str, *, suffix: str, group: AttackSeedGroup, pool_scorer: int | None = None) -> AtomicAttack:
    """Build an ``F+S`` atomic attack whose converter suffix, or pool scorer, gives it a configuration of its own."""
    converters = ConverterConfiguration.from_converters(converters=[SuffixAppendConverter(suffix=suffix)])
    selection = (
        ScorerSelection(
            candidate=ScorerCandidate(scorer=SubStringScorer(substring=f"pool-{pool_scorer}")),
            candidate_index=pool_scorer,
        )
        if pool_scorer is not None
        else None
    )
    return AtomicAttack(
        atomic_attack_name=name,
        technique_name="F+S",
        attack_technique=AttackTechnique(
            attack=PromptSendingAttack(
                objective_target=MockPromptTarget(),
                attack_converter_config=AttackConverterConfig(request_converters=converters),
            )
        ),
        seed_groups=[group],
        objective_scorer_selection=selection,
    )


def _errored_every_attempt(attack: AtomicAttack) -> AttackExecutorResult[AttackResult]:
    """Each objective's two-attempt sequence stored an error for both attempts, as the executor reports it."""

    def error() -> _StrategyRuntimeError:
        incomplete = _SequenceIncompleteError(
            policy=SequenceCompletionPolicy.FIRST_SUCCESS,
            attempt_count=2,
            errored_attempts=[(1, "row-1", "raised RuntimeError: rejected"), (2, "row-2", "raised RuntimeError")],
        )
        wrapped = _StrategyRuntimeError("Strategy execution failed for SequentialAttack")
        wrapped.__cause__ = incomplete
        return wrapped

    return AttackExecutorResult(
        completed_results=[],
        incomplete_objectives=[(group.objective.value, error()) for group in attack.seed_groups],
        incomplete_result_ids=[f"row-{index}" for index in range(len(attack.seed_groups))],
    )


@pytest.mark.parametrize("trials", [True, False])
def test_same_named_attacks_with_another_configuration_arent_repeats(trials: bool) -> None:
    shared = AttackSeedGroup(seeds=[SeedObjective(value="a1", dataset_name="ds_a")])
    broken = _configured("shared", suffix="[x]", group=shared)
    healthy = _configured("shared", suffix="[y]", group=shared)
    if trials:
        failing = [broken.for_trial(trial_index=index) for index in range(1, 5)]
        planned = failing + [healthy.for_trial(trial_index=index) for index in range(1, 3)]
        fail = _errored_every_attempt
    else:
        other = _configured(
            "other", suffix="[x]", group=AttackSeedGroup(seeds=[SeedObjective(value="a2", dataset_name="ds_a")])
        )
        failing = [other, broken]
        planned = [*failing, healthy]
        fail = _failed
    window = _ProgressWindow(planned=planned, techniques=_labels)

    # The healthy configuration shares the broken one's name, labels, and seed group, but it's other work.
    for attack in failing:
        window.record(attack=attack, result=fail(attack))
        assert window.evidence() is None


def test_trials_of_same_named_attacks_with_another_pool_scorer_arent_repeats() -> None:
    shared = AttackSeedGroup(seeds=[SeedObjective(value="a1", dataset_name="ds_a")])
    broken, healthy = (_configured("shared", suffix="[x]", group=shared, pool_scorer=index) for index in (0, 1))
    failing = [broken.for_trial(trial_index=index) for index in range(1, 5)]
    window = _ProgressWindow(
        planned=[*failing, *(healthy.for_trial(trial_index=index) for index in range(1, 3))], techniques=_labels
    )

    # The scorer a pool selected is part of an atomic group's ID, so the other scorer's trials are other work.
    for attack in failing:
        window.record(attack=attack, result=_errored_every_attempt(attack))
        assert window.evidence() is None


def _errored_first_of_two(attack: AtomicAttack) -> AttackExecutorResult[AttackResult]:
    """Each objective's two-attempt sequence stored an error for its first attempt only."""

    def error() -> _StrategyRuntimeError:
        incomplete = _SequenceIncompleteError(
            policy=SequenceCompletionPolicy.FIRST_SUCCESS,
            attempt_count=2,
            errored_attempts=[(1, "row-1", "raised RuntimeError: rejected")],
        )
        wrapped = _StrategyRuntimeError("Strategy execution failed for SequentialAttack")
        wrapped.__cause__ = incomplete
        return wrapped

    return AttackExecutorResult(
        completed_results=[],
        incomplete_objectives=[(group.objective.value, error()) for group in attack.seed_groups],
        incomplete_result_ids=[f"row-{index}" for index in range(len(attack.seed_groups))],
    )


@pytest.mark.parametrize(
    ("stored_for", "stops"),
    [
        pytest.param(None, True, id="nothing_stored"),
        pytest.param("partial", False, id="stored_for_a_trial_of_the_family"),
        pytest.param("complete", True, id="stored_only_for_another_family"),
    ],
)
def test_a_sequence_that_failed_some_attempts_fails_completely_only_without_attempts_to_reuse(
    stored_for: str | None, stops: bool
) -> None:
    attacks = _attacks(["F:a1", "S:b1"])
    trials = {
        "partial": [attacks["F:a1"].for_trial(trial_index=index) for index in range(1, 4)],
        "complete": [attacks["S:b1"].for_trial(trial_index=index) for index in range(1, 4)],
    }
    stored = (
        {(trials[stored_for][2].atomic_attack_name, trials[stored_for][2].seed_groups[0].logical_id)}
        if stored_for
        else set()
    )
    window = _ProgressWindow(
        planned=[*trials["complete"], *trials["partial"]], techniques=_labels, stored_attempts=stored
    )
    for attack in trials["complete"][:2]:
        window.record(attack=attack, result=_failed(attack))
    for attack in trials["partial"][:2]:
        window.record(attack=attack, result=_errored_first_of_two(attack))

    # One label can't say which attempts are left, so once a trial of the family has a measured attempt stored for
    # a retry to reuse, failing only the first attempt doesn't make the family's other trials repeats.
    assert (window.evidence() is not None) is stops


def test_a_measured_result_clears_the_failed_trials_the_repeats_rule_counts() -> None:
    attacks = _attacks(["F:a1", "S:b1", "G:c1"])
    f_trials = [attacks["F:a1"].for_trial(trial_index=index) for index in range(1, 5)]
    g_trials = [attacks["G:c1"].for_trial(trial_index=index) for index in range(1, 3)]
    healthy = attacks["S:b1"].for_trial(trial_index=1)
    window = _ProgressWindow(planned=[*f_trials, healthy, *g_trials], techniques=_labels)

    # F's two failed trials came before the measured result, so its third alone doesn't make the fourth a repeat.
    for attack, result in [
        (f_trials[0], _failed),
        (f_trials[1], _failed),
        (healthy, _measured),
        (g_trials[0], _failed),
        (g_trials[1], _failed),
        (f_trials[2], _failed),
    ]:
        window.record(attack=attack, result=result(attack))
        assert window.evidence() is None


# ---------------------------------------------------------------------------------------------------------------
# Placing failures: by the executor's input positions, confirmed by what ran.
# ---------------------------------------------------------------------------------------------------------------

_GROUPS = (("a1", "id-a1", "ds_a"), ("b1", "id-b1", "ds_b"), ("c1", "id-c1", "ds_c"))


def _row(
    objective: str, *, outcome: AttackOutcome = AttackOutcome.FAILURE, group_id: str | None = None
) -> AttackResult:
    return AttackResult(
        conversation_id="c",
        objective=objective,
        outcome=outcome,
        attribution_data={"seed_group_id": group_id} if group_id else None,
    )


_ERROR = RuntimeError("rejected")
_REFUSED = TargetUnhealthyError(unhealthy_targets=[])


def _raised_in(role: ComponentRole) -> RuntimeError:
    """Raise as a component's own call does, so the error carries that component's role."""

    def raise_in_role() -> None:
        with execution_context(component_role=role):
            raise RuntimeError("rejected")

    try:
        contextvars.copy_context().run(raise_in_role)
    except RuntimeError as error:
        return error
    raise AssertionError("The component call didn't raise.")


_SENT = _raised_in(ComponentRole.ADVERSARIAL_CHAT)
_SCORED = _raised_in(ComponentRole.OBJECTIVE_SCORER)
_LOCAL = _raised_in(ComponentRole.CONVERTER)


def _stopped_by(
    cause: Exception, *, errored_attempts: list[tuple[int, str, str]] | None = None
) -> _StrategyRuntimeError:
    """Report a sequence that stopped at its last attempt, after any recorded errors, as its strategy does."""
    stopped = _SequenceStoppedError(
        policy=SequenceCompletionPolicy.FIRST_SUCCESS,
        attempt_index=2 if errored_attempts else 1,
        attempt_count=2,
        child_error=cause,
        errored_attempts=errored_attempts or [],
    )
    stopped.__cause__ = cause
    error = _StrategyRuntimeError("Strategy execution failed for SequentialAttack")
    error.__cause__ = stopped
    return error


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        pytest.param(
            AttackExecutorResult(
                completed_results=[_row("b1", group_id="id-b1")],
                incomplete_objectives=[("a1", _ERROR), ("c1", _ERROR)],
                input_indices=[1],
                incomplete_result_ids=["row-a1", "row-c1"],
            ),
            [("id-a1", "ds_a"), ("id-c1", "ds_c")],
            id="at_the_inputs_that_did_not_complete",
        ),
        pytest.param(
            AttackExecutorResult(
                completed_results=[_row("a1"), _row("b1", outcome=AttackOutcome.ERROR)],
                incomplete_objectives=[("c1", _ERROR)],
                input_indices=[0, 1],
                incomplete_result_ids=["row-c1"],
            ),
            [("id-c1", "ds_c"), ("id-b1", "ds_b")],
            id="returned_error_at_its_own_input",
        ),
        pytest.param(
            AttackExecutorResult(
                completed_results=[_row("a1", group_id="id-b1")],
                incomplete_objectives=[("b1", _ERROR), ("c1", _ERROR)],
                input_indices=[0],
                incomplete_result_ids=["row-b1", "row-c1"],
            ),
            [],
            id="completed_row_names_another_group",
        ),
        pytest.param(
            AttackExecutorResult(
                completed_results=[_row("a1")],
                incomplete_objectives=[("replacement", _ERROR), ("c1", _ERROR)],
                input_indices=[0],
                incomplete_result_ids=["row-b1", "row-c1"],
            ),
            [],
            id="replaced_objective",
        ),
        pytest.param(
            AttackExecutorResult(
                completed_results=[_row("a1"), _row("b1")],
                incomplete_objectives=[("c1", _ERROR)],
                input_indices=[0, 0],
                incomplete_result_ids=["row-c1"],
            ),
            [],
            id="positions_do_not_line_up",
        ),
        pytest.param(
            AttackExecutorResult(
                completed_results=[_row("a1")],
                incomplete_objectives=[("b1", _ERROR), ("c1", _ERROR)],
                input_indices=[0],
                incomplete_result_ids=[None, "row-c1"],
            ),
            [("id-c1", "ds_c")],
            id="failure_without_a_stored_row",
        ),
        pytest.param(
            AttackExecutorResult(
                completed_results=[_row("a1")],
                incomplete_objectives=[("b1", _REFUSED), ("c1", _ERROR)],
                input_indices=[0],
                incomplete_result_ids=[None, "row-c1"],
            ),
            [("id-b1", "ds_b"), ("id-c1", "ds_c")],
            id="health_check_refusal_without_a_row",
        ),
        pytest.param(
            AttackExecutorResult(
                completed_results=[_row("a1")],
                incomplete_objectives=[("b1", _SENT), ("c1", _LOCAL)],
                input_indices=[0],
                incomplete_result_ids=[None, None],
            ),
            [("id-b1", "ds_b")],
            id="failure_without_a_row_counts_when_a_target_raised",
        ),
        pytest.param(
            AttackExecutorResult(
                completed_results=[_row("a1")],
                incomplete_objectives=[("b1", _SCORED), ("c1", _LOCAL)],
                input_indices=[0],
                incomplete_result_ids=[None, None],
            ),
            [("id-b1", "ds_b")],
            id="failure_without_a_row_counts_when_a_scorer_raised",
        ),
        pytest.param(
            AttackExecutorResult(
                completed_results=[_row("a1")],
                incomplete_objectives=[("b1", _stopped_by(_LOCAL)), ("c1", _stopped_by(_REFUSED))],
                input_indices=[0],
                incomplete_result_ids=["row-b1", "row-c1"],
            ),
            [("id-c1", "ds_c")],
            id="sequence_that_stopped_before_storing_an_error_counts_only_from_a_dependency",
        ),
        pytest.param(
            AttackExecutorResult(
                completed_results=[],
                incomplete_objectives=[
                    ("a1", _stopped_by(_stopped_by(_REFUSED))),
                    ("b1", _stopped_by(_stopped_by(_LOCAL))),
                    ("c1", _stopped_by(_stopped_by(_LOCAL, errored_attempts=[(1, "row", "raised RuntimeError")]))),
                ],
                incomplete_result_ids=["row-a1", "row-b1", "row-c1"],
            ),
            [("id-a1", "ds_a"), ("id-c1", "ds_c")],
            id="a_nested_stop_counts_from_a_dependency_or_an_error_the_nested_sequence_stored",
        ),
    ],
)
def test_failures_are_placed_by_input_position_and_confirmed_by_what_ran(
    result: AttackExecutorResult[AttackResult], expected: list[tuple[str, str]]
) -> None:
    located = _locate(result=result, failures=_failures(result), groups=_GROUPS)

    assert [(group_id, dataset) for group_id, dataset, _ in located] == expected


def test_failures_sharing_a_prepared_objective_place_nothing_when_only_some_stored_a_row() -> None:
    groups = (("same", "id-a1", "ds_a"), ("same", "id-b1", "ds_b"))
    mixed = AttackExecutorResult(
        completed_results=[],
        incomplete_objectives=[("same", _ERROR), ("same", _ERROR)],
        incomplete_result_ids=["row-a1", None],
    )
    stored = AttackExecutorResult(
        completed_results=[],
        incomplete_objectives=[("same", _ERROR), ("same", _ERROR)],
        incomplete_result_ids=["row-a1", "row-b1"],
    )

    assert _locate(result=mixed, failures=_failures(mixed), groups=groups) == []
    assert [group_id for group_id, _, _ in _locate(result=stored, failures=_failures(stored), groups=groups)] == [
        "id-a1",
        "id-b1",
    ]


def test_atomic_attack_keeps_its_own_seed_order_and_prepared_objectives() -> None:
    groups = [AttackSeedGroup(seeds=[SeedObjective(value=value)]) for value in ("first", "second")]
    attack = AtomicAttack(
        atomic_attack_name="direct",
        attack_technique=AttackTechnique(attack=PromptSendingAttack(objective_target=MockPromptTarget())),
        seed_groups=groups,
    )

    groups.reverse()

    assert attack.objectives == ["first", "second"]
    assert attack.prepared_objectives == ["first", "second"]
