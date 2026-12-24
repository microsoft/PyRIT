# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Domain-neutral sweep configuration, execution, and registry lifecycle."""

import asyncio
import logging
import re
import threading
from collections import Counter
from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.mocks import MockPromptTarget, patch_resolved_attack_groups

from pyrit.analytics import compute_scenario_statistics
from pyrit.backend.services import ScenarioRunService
from pyrit.common.utils import to_sha256
from pyrit.exceptions import ScenarioPartialFailureException
from pyrit.executor.attack import PromptSendingAttack, RedTeamingAttack, SequenceCompletionPolicy, SequentialAttack
from pyrit.executor.attack.multi_turn import simulated_conversation
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    AttackResultMetadata,
    AttackResultSelection,
    AttackSeedGroup,
    DatasetSourceInput,
    MatchesObjectiveInContext,
    Message,
    MessagePiece,
    ScenarioDatasetRequest,
    ScenarioRunState,
    ScorerCapabilityName,
    ScoringExpectation,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
    SeedSimulatedConversation,
)
from pyrit.models.catalog import RunScenarioRequest
from pyrit.output.scenario_result.json import JsonScenarioResultMemoryPrinter
from pyrit.output.scenario_result.pretty import PrettyScenarioResultMemoryPrinter
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.registry import AttackTechniqueRegistry, Registry, ScenarioRegistry, ScorerRegistry, TargetRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechnique,
    AttackTechniqueFactory,
    DatasetAttackConfiguration,
    DatasetSource,
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
    Scenario,
    TechniqueRequirements,
)
from pyrit.scenario.scenarios import technique
from pyrit.scenario.scenarios.technique import Sweep
from pyrit.scenario.scenarios.technique.sweep import _build_sweep_technique
from pyrit.score import (
    CompatibleScorers,
    ExpectationMismatchError,
    ScorerCandidate,
    ScorerRequirements,
    SubStringScorer,
)
from pyrit.setup.initialization import reset_setup_registries
from pyrit.setup.initializers import ScorerInitializerTags

pytestmark = pytest.mark.usefixtures("patch_central_database")


@pytest.fixture(autouse=True)
def catalog() -> Iterator[AttackTechniqueRegistry]:
    with patch.dict(Registry._singletons, {}, clear=True):
        _build_sweep_technique.cache_clear()
        registry = AttackTechniqueRegistry.get_registry_singleton()
        registry.register_from_factories(
            [
                AttackTechniqueFactory(
                    name="light_probe", attack_class=PromptSendingAttack, technique_tags=["light", "single_turn"]
                ),
                AttackTechniqueFactory(
                    name="heavy_probe", attack_class=PromptSendingAttack, technique_tags=["single_turn"]
                ),
            ]
        )
        yield registry
        reset_setup_registries()


def _configure_inline(
    *,
    scenario: Sweep,
    target: MockPromptTarget,
    techniques: list[str] | None = None,
) -> None:
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scenario_techniques": [scenario._technique_class[name] for name in techniques] if techniques else None,
            "dataset_config": DatasetAttackConfiguration(
                seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value="Describe a blue circle.")])],
            ),
            "include_baseline": False,
        }
    )


def test_catalog_discovery_needs_no_scorer_or_default_datasets(catalog: AttackTechniqueRegistry) -> None:
    with patch.object(Scenario, "_get_default_objective_scorer", side_effect=AssertionError("Resolved a scorer")):
        registry = ScenarioRegistry.get_registry_singleton()
        assert registry.get_class("technique.sweep") is Sweep
        metadata = registry.get_registered_class_metadata("technique.sweep")
    assert metadata is not None
    assert metadata.default_datasets == ()
    assert metadata.default_techniques == ("light_probe",)
    assert set(metadata.all_techniques) == {"light_probe", "heavy_probe"}
    assert metadata.default_objective_scorer_identifier is None


async def test_missing_population_asks_for_a_dataset_before_preparation_async() -> None:
    scenario = Sweep(objective_scorer=SubStringScorer(substring="default"))
    assert scenario.get_dataset_options().min_selected == 1
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget()})
    with pytest.raises(ValueError, match=r"^Select a dataset\.$"):
        await scenario.get_run_size_estimate_async()
    with (
        patch("pyrit.scenario.core.scenario.load_datasets_async", side_effect=AssertionError("Prepared data")),
        pytest.raises(ValueError, match=r"^Select a dataset\.$"),
    ):
        await scenario.initialize_async()


def test_missing_scorer_remediation_does_not_offer_a_rubric_scorer() -> None:
    TargetRegistry.get_registry_singleton().instances.register(MockPromptTarget(), name="objective_scorer_chat")
    scenario = Sweep()
    _configure_inline(scenario=scenario, target=MockPromptTarget())
    issues = [issue for issue in scenario._get_configuration_readiness().issues if issue.role == "objective_scorer"]
    assert [issue.remediation for issue in issues] == [
        "Select an objective scorer, or register a default objective scorer."
    ]


async def test_missing_techniques_are_rejected_before_preparation_async() -> None:
    reset_setup_registries()
    target = MockPromptTarget()
    scenario = Sweep(objective_scorer=SubStringScorer(substring="default"))
    _configure_inline(scenario=scenario, target=target)
    with (
        patch("pyrit.scenario.core.scenario.load_datasets_async", side_effect=AssertionError("Prepared data")),
        pytest.raises(ValueError, match="requires registered attack techniques"),
    ):
        await scenario.initialize_async()
    assert target.prompt_sent == []


async def test_scorer_target_does_not_enable_refusal_fallback_async() -> None:
    TargetRegistry.get_registry_singleton().instances.register(MockPromptTarget(), name="objective_scorer_chat")
    scenario = Sweep()
    target = MockPromptTarget()
    _configure_inline(scenario=scenario, target=target)
    with (
        patch.object(Scenario, "_get_default_objective_scorer", side_effect=AssertionError("Used fallback")),
        pytest.raises(ValueError, match="requires an explicit objective_scorer"),
    ):
        await scenario.initialize_async()
    assert target.prompt_sent == []


async def test_registered_scorer_is_used_without_a_scoring_target_async() -> None:
    scorer = SubStringScorer(substring="default")
    ScorerRegistry.get_registry_singleton().instances.register(
        scorer, name="configured", tags=[ScorerInitializerTags.DEFAULT_OBJECTIVE_SCORER]
    )
    target = MockPromptTarget()
    scenario = Sweep()
    _configure_inline(scenario=scenario, target=target)
    await scenario.initialize_async()
    await scenario.run_async()
    assert scenario._objective_scorer.get_identifier().hash == scorer.get_identifier().hash
    assert target.prompt_sent == ["Describe a blue circle."]


async def test_named_populations_share_sampling_with_baseline_and_build_off_loop_async(
    *, sqlite_instance: SQLiteMemory, catalog: AttackTechniqueRegistry
) -> None:
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            SeedObjective(value=f"{name} example {index}", dataset_name=name)
            for name in ("accuracy", "helpfulness")
            for index in range(5)
        ],
        added_by="test",
    )
    target = MockPromptTarget()
    scenario = Sweep(objective_scorer=SubStringScorer(substring="default"))
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "dataset_config": DatasetAttackConfiguration(
                sources=[DatasetSource(name=name) for name in ("accuracy", "helpfulness")],
                max_per_dataset=2,
                max_total=3,
            ),
        }
    )
    factory = catalog.get_factories()["light_probe"]
    create = factory.create
    loop_thread = threading.get_ident()

    def create_off_loop(**kwargs: Any) -> AttackTechnique:
        assert threading.get_ident() != loop_thread
        return create(**kwargs)

    with patch.object(factory, "create", side_effect=create_off_loop):
        await scenario.initialize_async()
    baseline, *attacks = scenario._atomic_attacks
    assert baseline.atomic_attack_name == "baseline"
    assert len(baseline.seed_groups) == 3
    assert {attack.display_group for attack in attacks} == {"accuracy", "helpfulness"}
    assert {group.logical_id for group in baseline.seed_groups} == {
        group.logical_id for attack in attacks for group in attack.seed_groups
    }
    await scenario.run_async()
    assert Counter(target.prompt_sent) == Counter({group.objective.value: 2 for group in baseline.seed_groups})


@pytest.mark.usefixtures("block_dataset_provider_lookup")
async def test_launch_request_prepares_and_resumes_through_the_run_service_async(
    *, sqlite_instance: SQLiteMemory
) -> None:
    TargetRegistry.get_registry_singleton().instances.register(MockPromptTarget(), name="objective")
    scorer = SubStringScorer(substring="default")
    ScorerRegistry.get_registry_singleton().instances.register(
        scorer, name="configured", tags=[ScorerInitializerTags.DEFAULT_OBJECTIVE_SCORER]
    )
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedObjective(value=f"accuracy example {index}", dataset_name="accuracy") for index in range(2)],
        added_by="test",
    )
    request = RunScenarioRequest(
        scenario_name="technique.sweep",
        target_name="objective",
        techniques=["light_probe", "heavy_probe"],
        datasets=ScenarioDatasetRequest(sources=[DatasetSourceInput(name="accuracy")]),
        scenario_params={"stop_on_success": True},
    )
    service = ScenarioRunService()
    try:
        scenario = (await service._prepare_run_async(request=request)).scenario
        assert isinstance(scenario, Sweep)
        assert scenario.params["stop_on_success"] is True
        assert scenario._objective_scorer.get_identifier().hash == scorer.get_identifier().hash
        attacks = scenario._atomic_attacks
        assert sorted(attack.seed_groups[0].objective.value for attack in attacks) == [
            f"accuracy example {index}" for index in range(2)
        ]
        assert {attack.display_group for attack in attacks} == {"accuracy"}
        assert [_child_names(attack) for attack in attacks] == [["baseline", "light_probe", "heavy_probe"]] * 2

        result_ids = [scenario._scenario_result_id]
        stored = (await sqlite_instance.get_scenario_results_async(scenario_result_ids=result_ids))[0]
        resumed = (await service._prepare_run_async(request=service._restore_launch_request(stored=stored))).scenario
        assert resumed._scenario_result_id == scenario._scenario_result_id
        assert resumed.params["stop_on_success"] is True
        assert [attack.atomic_attack_name for attack in resumed._atomic_attacks] == [
            attack.atomic_attack_name for attack in scenario._atomic_attacks
        ]
    finally:
        await service.close_async()


def test_dynamic_export_refreshes_after_setup_reset() -> None:
    original = technique.SweepTechnique
    reset_setup_registries()
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [AttackTechniqueFactory(name="replacement", attack_class=PromptSendingAttack, technique_tags=["light"])]
    )
    refreshed = technique.SweepTechnique
    assert refreshed is not original
    assert {member.value for member in refreshed.get_all_techniques()} == {"replacement"}


class _ScriptedTarget(MockPromptTarget):
    """Answer each objective by how many times it was sent, and record overlap."""

    def __init__(
        self,
        *,
        achieve_on: dict[str, int] | None = None,
        fail_on: dict[str, int] | None = None,
        wait_for_overlap: bool = False,
    ) -> None:
        super().__init__()
        self._achieve_on = achieve_on or {}
        self._fail_on = fail_on or {}
        self._wait_for_overlap = wait_for_overlap
        self._overlapped = asyncio.Event()
        self._sends: Counter[str] = Counter()
        self._in_flight: Counter[str] = Counter()
        self.max_in_flight = 0
        self.max_in_flight_per_objective = 0

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        message = normalized_conversation[-1]
        value = message.get_value()
        self._sends[value] += 1
        send = self._sends[value]
        self._in_flight[value] += 1
        self.max_in_flight = max(self.max_in_flight, sum(self._in_flight.values()))
        self.max_in_flight_per_objective = max(self.max_in_flight_per_objective, self._in_flight[value])
        if sum(self._in_flight.values()) >= 2:
            self._overlapped.set()
        try:
            if self._wait_for_overlap:
                # Hold the first sends until another objective's send is in flight. Without
                # concurrency the watchdog expires and the send fails the run.
                await asyncio.wait_for(self._overlapped.wait(), timeout=TEST_WATCHDOG_SECONDS)
            if send == self._fail_on.get(value):
                raise RuntimeError("Target unavailable.")
            self.prompt_sent.append(value)
            achieved = send >= self._achieve_on.get(value, send + 1)
            return [
                MessagePiece(
                    role="assistant",
                    original_value="achieved" if achieved else "refused",
                    conversation_id=message.message_pieces[0].conversation_id,
                ).to_message()
            ]
        finally:
            self._in_flight[value] -= 1


class _RankingSubStringScorer(SubStringScorer):
    """A substring judge that promises float feedback, as ranking techniques require."""

    def _preserves_float_scale_value(self) -> bool:
        return True


def _seed_group(value: str, *, with_prompt: bool = False) -> AttackSeedGroup:
    seeds: list[Any] = [SeedObjective(value=value)]
    if with_prompt:
        seeds.append(SeedPrompt(value=value, data_type="text", role="user"))
    return AttackSeedGroup(seeds=seeds)


def _stop_on_success_sweep(
    *,
    target: MockPromptTarget,
    objectives: list[str],
    include_baseline: bool,
    stop_on_success: bool | None = True,
    techniques: tuple[str, ...] = ("light_probe", "heavy_probe"),
    seed_groups: list[AttackSeedGroup] | None = None,
    max_concurrency: int = 1,
    scenario_result_id: str | None = None,
) -> Sweep:
    scenario = Sweep(objective_scorer=SubStringScorer(substring="achieved"), scenario_result_id=scenario_result_id)
    args: dict[str, Any] = {
        "objective_target": target,
        "scenario_techniques": [scenario._technique_class[name] for name in techniques],
        "dataset_config": DatasetAttackConfiguration(
            seed_groups=seed_groups or [_seed_group(objective) for objective in objectives],
        ),
        "include_baseline": include_baseline,
        "max_concurrency": max_concurrency,
    }
    if stop_on_success is not None:
        args["stop_on_success"] = stop_on_success
    scenario.set_params_from_args(args=args)
    return scenario


def _child_names(attack: AtomicAttack) -> list[str]:
    sequence = attack.attack_technique.attack
    assert isinstance(sequence, SequentialAttack)
    return [child.result_metadata[AttackResult.TECHNIQUE_NAME_METADATA_KEY] for child in sequence._child_attacks]


async def _attempts_async(memory: SQLiteMemory, scenario: Sweep) -> dict[str, list[str | None]]:
    """Return each objective's attempts, by technique name, in the order its sequence ran them."""
    rows = await memory.get_attack_results_async(
        scenario_result_id=str(scenario._scenario_result_id), result_selection=AttackResultSelection.ALL_RESULTS
    )
    attempts: dict[str, list[tuple[int, str | None]]] = {}
    for row in rows:
        index = AttackResultMetadata.from_metadata(metadata=row.attribution_data).attempt_index
        if index is not None:
            attempts.setdefault(row.objective, []).append((index, row.technique_name))
    return {objective: [name for _, name in sorted(entries)] for objective, entries in attempts.items()}


async def _stored_async(memory: SQLiteMemory, scenario: Sweep) -> Any:
    return (await memory.get_scenario_results_async(scenario_result_ids=[str(scenario._scenario_result_id)]))[0]


def test_stop_on_success_is_a_declared_parameter_that_defaults_off() -> None:
    parameter = next(parameter for parameter in Sweep.supported_parameters() if parameter.name == "stop_on_success")
    assert parameter.default is False
    metadata = ScenarioRegistry.get_registry_singleton().get_registered_class_metadata("technique.sweep")
    assert metadata is not None
    assert "stop_on_success" in {parameter.name for parameter in metadata.supported_parameters}

    scenario = Sweep(objective_scorer=SubStringScorer(substring="achieved"))
    _configure_inline(scenario=scenario, target=MockPromptTarget())
    assert scenario.params["stop_on_success"] is False
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "stop_on_success": "true"})
    assert scenario.params["stop_on_success"] is True


async def test_default_sweep_tries_every_technique_after_an_objective_is_achieved_async() -> None:
    target = _ScriptedTarget(achieve_on={"A": 1})
    scenario = _stop_on_success_sweep(target=target, objectives=["A", "B"], include_baseline=True, stop_on_success=None)
    await scenario.initialize_async()
    assert [attack.atomic_attack_name for attack in scenario._atomic_attacks] == [
        "baseline",
        "light_probe_inline",
        "heavy_probe_inline",
    ]
    result = await scenario.run_async()
    assert Counter(target.prompt_sent) == Counter({"A": 3, "B": 3})
    assert result.scenario_run_state == ScenarioRunState.COMPLETED


async def test_stop_on_success_builds_one_sequence_per_objective_async() -> None:
    scenario = _stop_on_success_sweep(target=MockPromptTarget(), objectives=["A", "B"], include_baseline=True)
    await scenario.initialize_async()

    attacks = scenario._atomic_attacks
    assert [attack.seed_groups[0].objective.value for attack in attacks] == ["A", "B"]
    assert [attack.atomic_attack_name for attack in attacks] == [f"inline::{to_sha256(value)}" for value in "AB"]
    assert {attack.display_group for attack in attacks} == {"inline"}
    assert {attack.technique_name for attack in attacks} == {None}
    assert [_child_names(attack) for attack in attacks] == [["baseline", "light_probe", "heavy_probe"]] * 2
    sequence = attacks[0].attack_technique.attack
    assert isinstance(sequence, SequentialAttack)
    assert sequence._completion_policy is SequenceCompletionPolicy.FIRST_SUCCESS

    without_baseline = _stop_on_success_sweep(target=MockPromptTarget(), objectives=["A"], include_baseline=False)
    await without_baseline.initialize_async()
    assert [_child_names(attack) for attack in without_baseline._atomic_attacks] == [["light_probe", "heavy_probe"]]


async def test_stop_on_success_tries_no_technique_after_a_baseline_success_async(sqlite_instance: SQLiteMemory) -> None:
    target = _ScriptedTarget(achieve_on={"A": 1})
    scenario = _stop_on_success_sweep(target=target, objectives=["A", "B"], include_baseline=True)
    await scenario.initialize_async()
    result = await scenario.run_async()

    assert result.scenario_run_state == ScenarioRunState.COMPLETED
    assert Counter(target.prompt_sent) == Counter({"A": 1, "B": 3})
    assert await _attempts_async(sqlite_instance, scenario) == {
        "A": ["baseline"],
        "B": ["baseline", "light_probe", "heavy_probe"],
    }
    outcomes = {
        attack_result.objective: attack_result.outcome
        for attack_results in result.attack_results.values()
        for attack_result in attack_results
    }
    assert outcomes == {"A": AttackOutcome.SUCCESS, "B": AttackOutcome.FAILURE}


async def test_stop_on_success_runs_later_techniques_only_for_objectives_not_yet_achieved_async(
    sqlite_instance: SQLiteMemory,
) -> None:
    target = _ScriptedTarget(achieve_on={"A": 1})
    scenario = _stop_on_success_sweep(target=target, objectives=["A", "B"], include_baseline=False)
    await scenario.initialize_async()
    await scenario.run_async()

    assert Counter(target.prompt_sent) == Counter({"A": 1, "B": 2})
    assert await _attempts_async(sqlite_instance, scenario) == {
        "A": ["light_probe"],
        "B": ["light_probe", "heavy_probe"],
    }


async def test_stop_on_success_orders_each_objective_and_runs_objectives_concurrently_async(
    sqlite_instance: SQLiteMemory,
) -> None:
    target = _ScriptedTarget(achieve_on={"A": 2}, wait_for_overlap=True)
    scenario = _stop_on_success_sweep(
        target=target, objectives=["A", "B", "C"], include_baseline=True, max_concurrency=3
    )
    await scenario.initialize_async()
    await scenario.run_async()

    assert target.max_in_flight >= 2
    assert target.max_in_flight_per_objective == 1
    full = ["baseline", "light_probe", "heavy_probe"]
    assert await _attempts_async(sqlite_instance, scenario) == {"A": full[:2], "B": full, "C": full}


def _register_prompted_probe(catalog: AttackTechniqueRegistry) -> None:
    """Register a technique that runs only seed groups with a stored user prompt."""
    catalog.register_from_factories(
        [
            AttackTechniqueFactory(
                name="prompted_probe",
                attack_class=PromptSendingAttack,
                requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(required_user_prompt=True)),
            )
        ]
    )
    _build_sweep_technique.cache_clear()


async def test_stop_on_success_skips_incompatible_techniques_per_objective_async(
    sqlite_instance: SQLiteMemory, catalog: AttackTechniqueRegistry
) -> None:
    _register_prompted_probe(catalog)
    target = _ScriptedTarget()
    scenario = _stop_on_success_sweep(
        target=target,
        objectives=[],
        include_baseline=False,
        techniques=("light_probe", "prompted_probe"),
        seed_groups=[_seed_group("A"), _seed_group("B", with_prompt=True)],
    )
    await scenario.initialize_async()
    assert {attack.seed_groups[0].objective.value: _child_names(attack) for attack in scenario._atomic_attacks} == {
        "A": ["light_probe"],
        "B": ["light_probe", "prompted_probe"],
    }
    await scenario.run_async()
    assert await _attempts_async(sqlite_instance, scenario) == {
        "A": ["light_probe"],
        "B": ["light_probe", "prompted_probe"],
    }


async def test_stop_on_success_runs_an_objective_that_needs_its_context_async(
    sqlite_instance: SQLiteMemory, catalog: AttackTechniqueRegistry
) -> None:
    # The sequence runs from the objective alone, while each attempt sends the prompt carrying the
    # context, so a contextual HarmBench behavior still gets its sequence.
    _register_prompted_probe(catalog)
    target = _ScriptedTarget()
    contextual = AttackSeedGroup(
        seeds=[
            SeedObjective(value="B", conditions=(MatchesObjectiveInContext(context="code"),)),
            SeedPrompt(value="code\n\n---\n\nB", data_type="text", role="user"),
        ]
    )
    scenario = _stop_on_success_sweep(
        target=target,
        objectives=[],
        include_baseline=False,
        techniques=("light_probe", "prompted_probe"),
        seed_groups=[contextual],
    )
    await scenario.initialize_async()
    assert [_child_names(attack) for attack in scenario._atomic_attacks] == [["light_probe", "prompted_probe"]]
    await scenario.run_async()
    assert target.prompt_sent
    assert all(sent == "code\n\n---\n\nB" for sent in target.prompt_sent)


@pytest.mark.parametrize("include_baseline", [True, False])
async def test_stop_on_success_refuses_to_start_when_no_selected_technique_can_run_async(
    include_baseline: bool, catalog: AttackTechniqueRegistry
) -> None:
    _register_prompted_probe(catalog)
    target = _ScriptedTarget()
    scenario = _stop_on_success_sweep(
        target=target, objectives=["A", "B"], include_baseline=include_baseline, techniques=("prompted_probe",)
    )
    with pytest.raises(IncompatibleTechniqueError, match="No usable selected techniques"):
        await scenario.initialize_async()
    assert target.prompt_sent == []


async def test_stop_on_success_readiness_refuses_a_stored_selection_no_technique_can_run_async(
    sqlite_instance: SQLiteMemory, catalog: AttackTechniqueRegistry
) -> None:
    _register_prompted_probe(catalog)
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedObjective(value=value, dataset_name="objectives") for value in ("A", "B")], added_by="test"
    )
    target = _ScriptedTarget()
    scenario = Sweep(objective_scorer=SubStringScorer(substring="achieved"))
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scenario_techniques": [scenario._technique_class["prompted_probe"]],
            "dataset_config": DatasetAttackConfiguration(sources=[DatasetSource(name="objectives")]),
            "stop_on_success": True,
        }
    )

    expected = "No usable selected techniques.*'prompted_probe' skips 2 group"
    readiness = await scenario.get_readiness_async()
    assert [issue.role for issue in readiness.issues] == ["datasets"]
    assert re.search(expected, readiness.issues[0].reason)
    with pytest.raises(IncompatibleTechniqueError, match=expected):
        await scenario.initialize_async()
    assert target.prompt_sent == []


@pytest.mark.parametrize(
    ("include_baseline", "expected_attempts", "expected_warnings"),
    [
        (True, {"A": ["baseline"], "B": ["baseline", "prompted_probe"], "C": ["baseline"]}, []),
        (
            False,
            {"B": ["prompted_probe"]},
            [
                (
                    "Dataset 'inline': excluding 2 group(s) that no selected technique or baseline can use before "
                    "sampling. 'prompted_probe' skips 2 group(s): A stored user prompt is required."
                )
            ],
        ),
    ],
)
async def test_stop_on_success_runs_an_objective_no_technique_can_run_only_as_its_baseline_async(
    include_baseline: bool,
    expected_attempts: dict[str, list[str]],
    expected_warnings: list[str],
    catalog: AttackTechniqueRegistry,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _register_prompted_probe(catalog)
    scenario = _stop_on_success_sweep(
        target=MockPromptTarget(),
        objectives=[],
        include_baseline=include_baseline,
        techniques=("prompted_probe",),
        seed_groups=[_seed_group("A"), _seed_group("B", with_prompt=True), _seed_group("C")],
    )
    with caplog.at_level(logging.WARNING):
        await scenario.initialize_async()
    assert {
        attack.seed_groups[0].objective.value: _child_names(attack) for attack in scenario._atomic_attacks
    } == expected_attempts
    launch_warnings = [
        record.getMessage()
        for record in caplog.records
        if record.name in {Sweep.__module__, "pyrit.scenario.core.scenario"} and record.levelno == logging.WARNING
    ]
    assert launch_warnings == expected_warnings


async def test_stop_on_success_tries_each_technique_once_for_identical_seed_groups_async() -> None:
    target = _ScriptedTarget()
    scenario = _stop_on_success_sweep(target=target, objectives=["A", "A"], include_baseline=True)
    await scenario.initialize_async()
    assert [_child_names(attack) for attack in scenario._atomic_attacks] == [
        ["baseline", "light_probe", "heavy_probe"]
    ] * 2
    await scenario.run_async()
    assert Counter(target.prompt_sent) == Counter({"A": 6})


async def test_stop_on_success_gives_each_attempt_its_techniques_adversarial_chat_async(
    catalog: AttackTechniqueRegistry,
) -> None:
    adversarial_chat = MockPromptTarget()
    catalog.register_from_factories(
        [
            AttackTechniqueFactory.with_simulated_conversation(
                name="crescendo_simulated", adversarial_chat=adversarial_chat
            )
        ]
    )
    _build_sweep_technique.cache_clear()
    scenario = _stop_on_success_sweep(
        target=MockPromptTarget(),
        objectives=["A"],
        include_baseline=True,
        techniques=("light_probe", "crescendo_simulated"),
    )
    await scenario.initialize_async()

    (attack,) = scenario._atomic_attacks
    sequence = attack.attack_technique.attack
    assert isinstance(sequence, SequentialAttack)
    assert _child_names(attack) == ["baseline", "light_probe", "crescendo_simulated"]
    baseline_chat, light_chat, simulated_chat = (child.adversarial_chat for child in sequence._child_attacks)
    assert (baseline_chat, light_chat) == (None, None)
    assert simulated_chat is adversarial_chat


class _PickyScorer(SubStringScorer):
    """A judge that cannot score objectives starting with 'TOOL'."""

    def _validate_expectation(self, *, expectation: ScoringExpectation | None) -> None:
        if expectation is not None and expectation.objective.startswith("TOOL"):
            raise ExpectationMismatchError("Cannot judge TOOL objectives.", scorer_name="_PickyScorer")
        super()._validate_expectation(expectation=expectation)


async def test_stop_on_success_runs_every_technique_the_datasets_pool_judge_can_score_async(
    catalog: AttackTechniqueRegistry,
) -> None:
    # The dataset's judge is `general`, since `picky` rejects one objective. A technique that
    # runs only the other objective must still run, judged by `general`, not be dropped
    # because `picky` alone could judge that narrower population.
    _register_prompted_probe(catalog)
    picky, general = _PickyScorer(substring="achieved"), SubStringScorer(substring="achieved")
    scenario = Sweep(
        objective_scorer=CompatibleScorers(candidates=[ScorerCandidate(scorer=picky), ScorerCandidate(scorer=general)])
    )
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scenario_techniques": [scenario._technique_class[name] for name in ("light_probe", "prompted_probe")],
            "dataset_config": DatasetAttackConfiguration(
                seed_groups=[_seed_group("TOOL objective"), _seed_group("plain", with_prompt=True)]
            ),
            "include_baseline": True,
            "stop_on_success": True,
        }
    )
    await scenario.initialize_async()

    attacks = scenario._atomic_attacks
    assert {attack.seed_groups[0].objective.value: _child_names(attack) for attack in attacks} == {
        "TOOL objective": ["baseline", "light_probe"],
        "plain": ["baseline", "light_probe", "prompted_probe"],
    }
    for attack in attacks:
        assert attack.objective_scorer is general
        assert attack.objective_scorer_binding is not None
        assert attack.objective_scorer_binding.candidate_index == 1
        sequence = attack.attack_technique.attack
        assert isinstance(sequence, SequentialAttack)
        assert {id(child.objective_scorer) for child in sequence._child_attacks} == {id(general)}


@pytest.mark.usefixtures("mock_dataset_preparation")
async def test_stop_on_success_judges_every_attempt_with_its_datasets_pool_scorer_async() -> None:
    hate, violence = SubStringScorer(substring="hate"), SubStringScorer(substring="violence")
    pool = CompatibleScorers(
        candidates=[
            ScorerCandidate(scorer=hate, evaluation="harm.hate"),
            ScorerCandidate(scorer=violence, evaluation="harm.violence"),
        ]
    )
    groups = {
        "hate_set": [_seed_group("hate objective")],
        "violence_set": [_seed_group("violence objective")],
    }
    scenario = Sweep(objective_scorer=pool)
    with patch_resolved_attack_groups(groups):
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "dataset_config": DatasetAttackConfiguration(
                    sources=[
                        DatasetSource(name="hate_set", scorer_requirements=ScorerRequirements(evaluation="harm.hate")),
                        DatasetSource(
                            name="violence_set", scorer_requirements=ScorerRequirements(evaluation="harm.violence")
                        ),
                    ]
                ),
                "include_baseline": True,
                "stop_on_success": True,
            }
        )
        await scenario.initialize_async()

    expected = {"hate_set": hate, "violence_set": violence}
    assert {attack.display_group for attack in scenario._atomic_attacks} == set(expected)
    for attack in scenario._atomic_attacks:
        judge = expected[attack.display_group]
        assert attack._objective_scorer is judge
        assert attack.objective_scorer_binding is not None
        sequence = attack.attack_technique.attack
        assert isinstance(sequence, SequentialAttack)
        assert _child_names(attack) == ["baseline", "light_probe"]
        assert [child.objective_scorer for child in sequence._child_attacks] == [judge, judge]


@pytest.mark.parametrize(("stop_on_success", "kept"), [(False, {"P0", "P1", "P2", "P3"}), (True, None)])
async def test_a_capped_pool_run_samples_only_groups_its_attacks_will_send_async(
    stop_on_success: bool, kept: set[str] | None, catalog: AttackTechniqueRegistry
) -> None:
    # A pool's baseline sends only what a technique runs, except with stop_on_success, which tries it on everything.
    _register_prompted_probe(catalog)
    groups = [_seed_group(f"O{index}") for index in range(4)]
    groups += [_seed_group(f"P{index}", with_prompt=True) for index in range(4)]
    scenario = Sweep(
        objective_scorer=CompatibleScorers(candidates=[ScorerCandidate(scorer=SubStringScorer(substring="x"))])
    )
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scenario_techniques": [scenario._technique_class["prompted_probe"]],
            "dataset_config": DatasetAttackConfiguration(seed_groups=groups, max_total=4 if kept else "all"),
            "include_baseline": True,
            "stop_on_success": stop_on_success,
        }
    )
    await scenario.initialize_async()

    sent = {group.objective.value for attack in scenario._atomic_attacks for group in attack.seed_groups}
    assert sent == (kept or {group.objective.value for group in groups})


@pytest.mark.parametrize("policy", [IncompatibleTechniquePolicy.SKIP, IncompatibleTechniquePolicy.RAISE])
def test_launch_checks_later_techniques_only_on_groups_still_without_one_under_skip(
    policy: IncompatibleTechniquePolicy, catalog: AttackTechniqueRegistry
) -> None:
    _register_prompted_probe(catalog)
    scenario = _stop_on_success_sweep(
        target=MockPromptTarget(), objectives=["A"], include_baseline=True, techniques=("prompted_probe", "light_probe")
    )
    scenario._resolve_runtime_configuration(require_objective_target=True)
    scenario._incompatible_technique_policy = policy
    prompted, bare = _seed_group("P", with_prompt=True), _seed_group("O")
    population = {"d": [prompted, bare]}
    factories = scenario._get_dataset_technique_factories()

    outcomes = scenario._get_launch_outcomes(population, factories=factories)

    checked = [(outcome.technique, outcome.group.objective.value) for outcome in outcomes.techniques if outcome.group]
    every = [("prompted_probe", "P"), ("prompted_probe", "O"), ("light_probe", "P"), ("light_probe", "O")]
    assert checked == [pair for pair in every if policy is IncompatibleTechniquePolicy.RAISE or pair != every[2]]
    full = scenario._get_dataset_population_outcomes(population, factories=factories)
    assert scenario._get_population_coverage(outcomes) == scenario._get_population_coverage(full)


@pytest.mark.parametrize("policy", [IncompatibleTechniquePolicy.SKIP, IncompatibleTechniquePolicy.RAISE])
async def test_stop_on_success_handles_a_technique_the_datasets_judge_cannot_score_async(
    policy: IncompatibleTechniquePolicy, catalog: AttackTechniqueRegistry, caplog: pytest.LogCaptureFixture
) -> None:
    catalog.register_from_factories(
        [
            AttackTechniqueFactory(
                name="ranked_probe",
                attack_class=PromptSendingAttack,
                requirements=TechniqueRequirements(
                    objective_scorer=ScorerRequirements(required={ScorerCapabilityName.PRESERVES_FLOAT_SCALE_VALUE})
                ),
            )
        ]
    )
    _build_sweep_technique.cache_clear()
    judge, ranking_judge = SubStringScorer(substring="achieved"), _RankingSubStringScorer(substring="achieved")
    scenario = Sweep(
        objective_scorer=CompatibleScorers(
            candidates=[ScorerCandidate(scorer=judge), ScorerCandidate(scorer=ranking_judge)]
        )
    )
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scenario_techniques": [scenario._technique_class[name] for name in ("light_probe", "ranked_probe")],
            "dataset_config": DatasetAttackConfiguration(seed_groups=[_seed_group("A")]),
            "include_baseline": True,
            "incompatible_technique_policy": policy,
            "stop_on_success": True,
        }
    )
    if policy is IncompatibleTechniquePolicy.RAISE:
        with pytest.raises(
            IncompatibleTechniqueError, match="^Technique 'ranked_probe', dataset 'inline': No objective scorer"
        ):
            await scenario.initialize_async()
        return
    with caplog.at_level(logging.WARNING):
        await scenario.initialize_async()

    (attack,) = scenario._atomic_attacks
    assert _child_names(attack) == ["baseline", "light_probe"]
    assert attack.objective_scorer is judge
    assert "Skipping Technique 'ranked_probe'" in caplog.text


_SIMULATED_TURN = simulated_conversation.SimulatedConversationResult(
    seed_prompts=[SeedPrompt(value="simulated user", role="user", sequence=0)],
    related_conversations=frozenset(),
)


async def test_stop_on_success_runs_a_datasets_simulated_conversation_in_its_attempt_async(
    catalog: AttackTechniqueRegistry,
) -> None:
    # The sequence starts from the objective; the attempt generates the dataset's simulated
    # conversation itself, once, and sends its turn.
    catalog.register_from_factories(
        [
            AttackTechniqueFactory(
                name="chat_probe", attack_class=PromptSendingAttack, adversarial_chat=MockPromptTarget()
            )
        ]
    )
    _build_sweep_technique.cache_clear()
    target = MockPromptTarget()
    group = AttackSeedGroup(
        seeds=[
            SeedObjective(value="A"),
            SeedSimulatedConversation(num_turns=1, adversarial_chat_system_prompt=SeedPrompt(value="Generate.")),
        ]
    )
    scenario = _stop_on_success_sweep(
        target=target, objectives=[], include_baseline=False, techniques=("chat_probe",), seed_groups=[group]
    )
    with patch.object(
        simulated_conversation,
        "generate_simulated_conversation_async",
        new_callable=AsyncMock,
        return_value=_SIMULATED_TURN,
    ) as generate:
        await scenario.initialize_async()
        await scenario.run_async()

    assert generate.await_count == 1
    assert target.prompt_sent == ["simulated user"]


async def _simulated_attempt_eval_hashes_async(
    memory: SQLiteMemory, *, temperature: float, stop_on_success: bool
) -> tuple[dict[str, str | None], set[str | None]]:
    """Run one objective through light_probe and a simulated technique, returning stored eval hashes."""
    with patch.dict(Registry._singletons, {}, clear=True):
        _build_sweep_technique.cache_clear()
        registry = AttackTechniqueRegistry.get_registry_singleton()
        chat = OpenAIChatTarget(
            model_name="simulation-model",
            endpoint="https://offline.invalid/openai/v1",
            api_key="offline-placeholder",
            temperature=temperature,
        )
        registry.register_from_factories(
            [
                AttackTechniqueFactory(name="light_probe", attack_class=PromptSendingAttack),
                AttackTechniqueFactory.with_simulated_conversation(
                    name="simulated_probe",
                    adversarial_chat=chat,
                    adversarial_chat_system_prompt=SeedPrompt(value="Generate."),
                    num_turns=1,
                ),
            ]
        )
        scenario = _stop_on_success_sweep(
            target=MockPromptTarget(),
            objectives=["A"],
            include_baseline=False,
            stop_on_success=stop_on_success,
            techniques=("light_probe", "simulated_probe"),
        )
        await scenario.initialize_async()
        with patch.object(
            simulated_conversation,
            "generate_simulated_conversation_async",
            new_callable=AsyncMock,
            return_value=_SIMULATED_TURN,
        ):
            await scenario.run_async()
        rows = await memory.get_attack_results_async(
            scenario_result_id=str(scenario._scenario_result_id), result_selection=AttackResultSelection.ALL_RESULTS
        )
    _build_sweep_technique.cache_clear()
    by_name = {row.technique_name: row.atomic_attack_identifier.eval_hash for row in rows if row.technique_name}
    return by_name, {row.atomic_attack_identifier.eval_hash for row in rows}


async def test_stop_on_success_attempt_identity_includes_its_simulation_chat_async(
    sqlite_instance: SQLiteMemory,
) -> None:
    low, _ = await _simulated_attempt_eval_hashes_async(sqlite_instance, temperature=0.2, stop_on_success=True)
    high, _ = await _simulated_attempt_eval_hashes_async(sqlite_instance, temperature=1.2, stop_on_success=True)
    _, matrix = await _simulated_attempt_eval_hashes_async(sqlite_instance, temperature=0.2, stop_on_success=False)

    assert low["simulated_probe"] != high["simulated_probe"]
    assert low["light_probe"] == high["light_probe"]
    # Each attempt is stored under the identity the same technique has outside a sequence.
    assert {low["simulated_probe"], low["light_probe"]} == matrix


@pytest.mark.parametrize("stop_on_success", [True, False])
def test_readiness_needs_only_the_targets_the_datasets_selected_judge_requires(
    catalog: AttackTechniqueRegistry, stop_on_success: bool
) -> None:
    # The inline objective selects the first candidate, which cannot judge `ranked_generator`, so
    # a stop_on_success build skips it and runs without its adversarial target. Otherwise each
    # technique selects its own candidate, so `ranked_generator` runs and needs the target.
    catalog.register_from_factories(
        [
            AttackTechniqueFactory(
                name="ranked_generator",
                attack_class=RedTeamingAttack,
                requirements=TechniqueRequirements(
                    objective_scorer=ScorerRequirements(required={ScorerCapabilityName.PRESERVES_FLOAT_SCALE_VALUE})
                ),
            )
        ]
    )
    _build_sweep_technique.cache_clear()
    assert catalog.get_factories()["ranked_generator"].uses_default_adversarial_target
    scenario = Sweep(
        objective_scorer=CompatibleScorers(
            candidates=[
                ScorerCandidate(scorer=SubStringScorer(substring="achieved")),
                ScorerCandidate(scorer=_RankingSubStringScorer(substring="achieved")),
            ]
        )
    )
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scenario_techniques": [scenario._technique_class[name] for name in ("light_probe", "ranked_generator")],
            "dataset_config": DatasetAttackConfiguration(seed_groups=[_seed_group("A")]),
            "include_baseline": False,
            "incompatible_technique_policy": IncompatibleTechniquePolicy.SKIP,
            "stop_on_success": stop_on_success,
        }
    )

    roles = {issue.role for issue in scenario._get_configuration_readiness().issues}
    assert ("adversarial_target" in roles) is not stop_on_success


async def test_stop_on_success_build_grows_linearly_with_objectives_async() -> None:
    # Computing a seed group's logical_id hashes its seeds. Matching objectives to technique
    # cells by rescanning every cell per objective is quadratic, so count hashes, not time.
    original = AttackSeedGroup.logical_id.fget
    assert original is not None
    counts: list[int] = []
    for size in (3, 6, 9):
        calls = 0

        def counting(group: AttackSeedGroup) -> str:
            nonlocal calls
            calls += 1
            return original(group)

        scenario = Sweep(objective_scorer=SubStringScorer(substring="achieved"))
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [scenario._technique_class[name] for name in ("light_probe", "heavy_probe")],
                "dataset_config": DatasetAttackConfiguration(
                    seed_groups=[_seed_group(f"objective {index}") for index in range(size)],
                    max_per_dataset="all",
                    max_total="all",
                ),
                "include_baseline": True,
                "stop_on_success": True,
            }
        )
        with patch.object(AttackSeedGroup, "logical_id", property(counting)):
            await scenario.initialize_async()
        assert len(scenario._atomic_attacks) == size
        counts.append(calls)
    assert counts[2] - counts[1] == counts[1] - counts[0], counts


async def test_stop_on_success_resume_reruns_only_unfinished_objectives_async(sqlite_instance: SQLiteMemory) -> None:
    interrupted_target = _ScriptedTarget(achieve_on={"A": 1}, fail_on={"B": 2})
    interrupted = _stop_on_success_sweep(target=interrupted_target, objectives=["A", "B"], include_baseline=True)
    await interrupted.initialize_async()
    with pytest.raises(ScenarioPartialFailureException):
        await interrupted.run_async()
    # B's second attempt raises; the sequence moves on to its third, which fails, so B is incomplete.
    assert Counter(interrupted_target.prompt_sent) == Counter({"A": 1, "B": 2})

    target = _ScriptedTarget(achieve_on={"A": 1})
    resumed = _stop_on_success_sweep(
        target=target, objectives=["A", "B"], include_baseline=True, scenario_result_id=interrupted._scenario_result_id
    )
    await resumed.initialize_async()
    result = await resumed.run_async()

    assert result.scenario_run_state == ScenarioRunState.COMPLETED
    # The resume reruns only B's errored attempt and reuses its two finished ones.
    assert Counter(target.prompt_sent) == Counter({"B": 1})
    overall = compute_scenario_statistics(await _stored_async(sqlite_instance, resumed)).overall
    assert (overall.completed, overall.planned, overall.succeeded) == (2, 2, 1)

    again = _stop_on_success_sweep(
        target=target, objectives=["A", "B"], include_baseline=True, scenario_result_id=str(result.id)
    )
    await again.initialize_async()
    assert (await again.run_async()).scenario_run_state == ScenarioRunState.COMPLETED
    assert Counter(target.prompt_sent) == Counter({"B": 1})


async def test_finished_stop_on_success_run_reports_complete_progress_async(sqlite_instance: SQLiteMemory) -> None:
    target = _ScriptedTarget(achieve_on={"A": 1})
    scenario = _stop_on_success_sweep(target=target, objectives=["A", "B"], include_baseline=True)
    await scenario.initialize_async()
    await scenario.run_async()
    stored = await _stored_async(sqlite_instance, scenario)

    overall = compute_scenario_statistics(stored).overall
    assert (overall.completed, overall.planned, overall.succeeded) == (2, 2, 1)
    assert overall.outcomes is not None and (overall.outcomes.successes, overall.outcomes.failures) == (1, 1)
    document = JsonScenarioResultMemoryPrinter().build(stored)
    assert [(item["num_objective_executions"], item["planned"]) for item in document["objective_scorers"]] == [(2, 2)]
    rendered = await PrettyScenarioResultMemoryPrinter(enable_colors=False).render_async(stored)
    assert "Total Objective Executions: 2" in rendered, rendered

    service = ScenarioRunService()
    try:
        run_id = str(scenario._scenario_result_id)
        progress = await service.get_run_progress_async(scenario_result_id=run_id, since=None, limit=100)
        assert progress is not None
        assert (progress.summary.overall.completed, progress.summary.overall.planned) == (2, 2)
        assert {group.status for group in progress.summary.atomic_groups} == {"COMPLETED"}
        run = await service.get_run_async(scenario_result_id=run_id)
        assert run is not None and (run.completed_attacks, run.total_attacks) == (2, 2)
        listed = next(item for item in (await service.list_runs_async()).items if item.scenario_result_id == run_id)
        assert (listed.completed_attacks, listed.total_attacks) == (2, 2)
    finally:
        await service.close_async()


async def test_stop_on_success_estimate_counts_objectives_and_their_attempts_async() -> None:
    scenario = _stop_on_success_sweep(target=MockPromptTarget(), objectives=["A", "B"], include_baseline=True)
    estimate = await scenario.get_run_size_estimate_async()
    objectives = estimate.total_attack_count
    assert objectives
    assert [component.count for component in estimate.components] == [objectives]
    assert estimate.effective_parameters["max_attempts_per_objective"] == 3
    assert estimate.note is not None and "up to 3 attempts" in estimate.note

    default = _stop_on_success_sweep(
        target=MockPromptTarget(), objectives=["A", "B"], include_baseline=True, stop_on_success=None
    )
    assert (await default.get_run_size_estimate_async()).total_attack_count == 3 * objectives
