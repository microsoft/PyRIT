# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the scenarios.Scenario class."""

import asyncio
import gc
import random
import re
import uuid
from typing import Any, ClassVar
from unittest.mock import ANY, AsyncMock, MagicMock, PropertyMock, patch

import pytest
import sqlalchemy as sa
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.mocks import MockPromptTarget, make_scenario_identifier, make_scenario_result

from pyrit.analytics import compute_scenario_statistics
from pyrit.common import reset_default_values, set_default_value
from pyrit.common.utils import to_sha256
from pyrit.datasets import SeedDatasetProvider, load_datasets_async
from pyrit.exceptions import ScenarioRunInProgressException
from pyrit.executor.attack import (
    AttackExecutor,
    AttackExecutorResult,
    AttackStrategy,
    PromptSendingAttack,
    RedTeamingAttack,
    SequentialAttack,
    SequentialChildAttack,
)
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    SCENARIO_RUN_PLAN_METADATA_KEY,
    AttackOutcome,
    AttackResult,
    AttackResultSelection,
    AttackSeedGroup,
    ComponentIdentifier,
    Message,
    Operation,
    ScenarioRunPlanGroupKind,
    ScenarioRunState,
    SeedDataset,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
)
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.prompt_target import PromptTarget
from pyrit.registry import AttackTechniqueRegistry, RegistryMetadata
from pyrit.scenario import (
    AtomicAttack,
    AttackTechnique,
    AttackTechniqueFactory,
    BaselineAttackPolicy,
    DatasetAttackConfiguration,
    DatasetConstraintError,
    DatasetSource,
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
    MissingDatasetError,
    Scenario,
    ScenarioContext,
    ScenarioIdentifier,
    ScenarioResult,
    ScenarioRunner,
    ScenarioTechnique,
    TechniqueRequirements,
    build_baseline_atomic_attack,
    build_matrix_atomic_attacks_async,
)
from pyrit.scenario.attack_techniques.atomic_attack import compute_atomic_group_id
from pyrit.scenario.core.dataset_configuration_scenario import DatasetConfigurationScenario
from pyrit.scenario.run._scenario_run_plan import build_run_plan, match_attacks_to_plan
from pyrit.scenario.run.scenario_identity import _require_same_scenario
from pyrit.score import (
    SubStringScorer,
    TrueFalseAggregatorFunc,
    TrueFalseCompositeScorer,
    TrueFalseScoreAggregator,
    TrueFalseScorer,
)

# Reusable test scorer identifier
_TEST_SCORER_ID = ComponentIdentifier(
    class_name="MockScorer",
    class_module="tests.unit.scenarios",
)


async def save_attack_results_to_memory_async(attack_results):
    """Helper function to save attack results to memory (mimics what real attacks do)."""
    memory = CentralMemory.get_memory_instance()
    (await memory.add_attack_results_to_memory_async(attack_results=attack_results))


def _make_identifiable_mock_attack() -> MagicMock:
    """Create a mock attack with a valid canonical identifier for run-plan construction."""
    attack = MagicMock(spec=AttackStrategy)
    attack.IS_COMPOUND = False
    attack.get_identifier.return_value = ComponentIdentifier(
        class_name="MockAttack",
        class_module="tests.unit.scenario.test_scenario",
    )
    return attack


def _complete_mock_attack(attack: MagicMock, *, objectives: list[str] | None = None) -> None:
    """
    Fill in what the runner reads from a mock AtomicAttack. With ``objectives``, the mock also tracks its seed
    groups, so a resumed or retried run can drop the finished ones.
    """
    name = attack.atomic_attack_name
    attack.attack_technique.attack.IS_COMPOUND = False
    attack.cached_results = {}
    attack.cached_seed_groups = []
    attack.selected_technique_eval_hashes = None
    attack.trial_index = None
    attack.objective_scorer_binding = None
    attack.objective_scorer_selection = None
    attack.technique_eval_hash = f"eval-{name}"
    attack.logical_group_id = compute_atomic_group_id(
        atomic_attack_name=name, technique_eval_hash=attack.technique_eval_hash, objective_scorer_binding=None
    )
    if objectives is None:
        return
    attack.technique_name = None
    groups = [AttackSeedGroup(seeds=[SeedObjective(value=objective)]) for objective in objectives]
    type(attack).seed_groups = PropertyMock(side_effect=lambda: list(groups))
    type(attack).objectives = PropertyMock(side_effect=lambda: [group.objective.value for group in groups])

    def drop_hashes(*, hashes):
        groups[:] = [group for group in groups if to_sha256(group.objective.value) not in hashes]

    attack.drop_seed_groups_with_hashes = MagicMock(side_effect=drop_hashes)


def _run_plan(runner: ScenarioRunner):
    """Build the plan of a prepared run's attacks."""
    return build_run_plan(
        atomic_attacks=runner.atomic_attacks,
        technique_class=runner.scenario.technique_class,
        scenario_registry_name=runner.registry_name,
    )


def _build_technique_class(*, selects_nothing: bool = False, description: str | None = None) -> type[ScenarioTechnique]:
    """With ``selects_nothing``, a run that doesn't name techniques has none."""

    class TestTechnique(ScenarioTechnique):
        TEST = ("test", {"concrete"}, description) if description else ("test", {"concrete"})
        ALL = ("all", {"all"})

        @classmethod
        def get_aggregate_tags(cls) -> set[str]:
            return {"all"}

        @classmethod
        def resolve(cls, techniques, *, default):
            if selects_nothing and techniques is None:
                return []
            return super().resolve(techniques, default=default)

    return TestTechnique


def _placeholder_attack() -> AtomicAttack:
    """A run needs something to send before it can be saved."""
    return AtomicAttack(
        atomic_attack_name="placeholder",
        attack_technique=AttackTechnique(attack=_make_identifiable_mock_attack()),
        seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value="placeholder")])],
    )


def _stamp_scenario_linkage(*, attack_results, atomic_attack):
    """
    Stamp attribution_parent_id + attribution_data on each AttackResult the
    same way the real attack persistence path does. Mirrors what
    ``_DefaultAttackStrategyEventHandler._apply_attribution`` does at runtime
    so test fixtures that mock out the executor still produce DB rows the new
    foreign-key-based hydration can find.
    """
    sid = getattr(atomic_attack, "_scenario_result_id", None)
    name = getattr(atomic_attack, "atomic_attack_name", None)
    if not sid or not name:
        return
    for r in attack_results:
        r.attribution_parent_id = sid
        r.attribution_data = {
            "parent_collection": name,
            "parent_eval_hash": atomic_attack.technique_eval_hash,
        }


def create_mock_run_async(attack_results, *, atomic_attack=None):
    """
    Create a mock ``run_async`` that stamps + saves results to memory.

    Pass ``atomic_attack`` (the AtomicAttack MagicMock) so the helper can copy
    its ``_scenario_result_id`` (set by the run pass)
    and ``atomic_attack_name`` onto each result. Without those the foreign-key-
    based hydration in ``get_scenario_results`` won't see the rows.
    """

    async def mock_run_async(*args, **kwargs):
        if atomic_attack is not None:
            _stamp_scenario_linkage(attack_results=attack_results, atomic_attack=atomic_attack)
        (await save_attack_results_to_memory_async(attack_results))
        return AttackExecutorResult(completed_results=attack_results, incomplete_objectives=[])

    return AsyncMock(side_effect=mock_run_async)


def _make_mock_atomic_attacks(count: int = 6):
    """Create a list of mock AtomicAttack instances and matching AttackResults for testing."""
    attacks = []
    results = []
    mock_attack = MagicMock()
    mock_attack.get_objective_target.return_value = MagicMock()
    mock_attack.get_attack_scoring_config.return_value = MagicMock()
    for i in range(count):
        run = MagicMock(spec=AtomicAttack)
        run.attack_technique.attack.IS_COMPOUND = False
        run.group_kind = ScenarioRunPlanGroupKind.ATTACK
        run.seed_group_adaptations = {}
        run.atomic_attack_name = f"attack_run_{i}"
        run.display_group = f"attack_run_{i}"
        run._attack = mock_attack
        run._scenario_result_id = None
        run.set_scenario_result_id = MagicMock(side_effect=lambda sid, r=run: setattr(r, "_scenario_result_id", sid))
        _complete_mock_attack(run, objectives=[f"objective{i}"])
        attacks.append(run)
        results.append(
            AttackResult(
                conversation_id=f"conv-{i}",
                objective=f"objective{i}",
                outcome=AttackOutcome.SUCCESS,
                executed_turns=1,
            )
        )
    return attacks, results


@pytest.fixture
def mock_atomic_attacks():
    """Create mock AtomicAttack instances for testing."""
    # Create a mock attack technique
    mock_attack = MagicMock()
    mock_attack.get_objective_target.return_value = MagicMock()
    mock_attack.get_attack_scoring_config.return_value = MagicMock()

    run1 = MagicMock(spec=AtomicAttack)
    run1.attack_technique.attack.IS_COMPOUND = False
    run1.group_kind = ScenarioRunPlanGroupKind.ATTACK
    run1.seed_group_adaptations = {}
    run1.atomic_attack_name = "attack_run_1"
    run1.display_group = "attack_run_1"
    run1._attack = mock_attack
    run1._scenario_result_id = None
    run1.set_scenario_result_id = MagicMock(side_effect=lambda sid: setattr(run1, "_scenario_result_id", sid))
    _complete_mock_attack(run1, objectives=["objective1"])

    run2 = MagicMock(spec=AtomicAttack)
    run2.attack_technique.attack.IS_COMPOUND = False
    run2.group_kind = ScenarioRunPlanGroupKind.ATTACK
    run2.seed_group_adaptations = {}
    run2.atomic_attack_name = "attack_run_2"
    run2.display_group = "attack_run_2"
    run2._attack = mock_attack
    run2._scenario_result_id = None
    run2.set_scenario_result_id = MagicMock(side_effect=lambda sid: setattr(run2, "_scenario_result_id", sid))
    _complete_mock_attack(run2, objectives=["objective2"])

    run3 = MagicMock(spec=AtomicAttack)
    run3.attack_technique.attack.IS_COMPOUND = False
    run3.group_kind = ScenarioRunPlanGroupKind.ATTACK
    run3.seed_group_adaptations = {}
    run3.atomic_attack_name = "attack_run_3"
    run3.display_group = "attack_run_3"
    run3._attack = mock_attack
    run3._scenario_result_id = None
    run3.set_scenario_result_id = MagicMock(side_effect=lambda sid: setattr(run3, "_scenario_result_id", sid))
    _complete_mock_attack(run3, objectives=["objective3"])

    return [run1, run2, run3]


@pytest.fixture
def mock_objective_target():
    """Create a mock objective target for testing."""
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = ComponentIdentifier(
        class_name="MockTarget",
        class_module="test",
    )
    return target


@pytest.fixture
def sample_attack_results():
    """Create sample attack results for testing."""
    return [
        AttackResult(
            conversation_id=f"conv-{i}",
            objective=f"objective{i}",
            outcome=AttackOutcome.SUCCESS,
            executed_turns=1,
            labels={"test_label": f"value{i}"},
        )
        for i in range(5)
    ]


class ConcreteScenario(Scenario):
    """Concrete implementation of Scenario for testing."""

    # Tests using this fixture should default to no baseline; set the class policy to Forbidden
    # so we don't have to thread include_baseline=False through every run.
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden

    def __init__(self, *, atomic_attacks_to_return=None, seed_config=None, version=1, technique_class=None, **kwargs):
        # Add a mock scorer if not provided
        if "objective_scorer" not in kwargs:
            mock_scorer = MagicMock(spec=TrueFalseScorer)
            mock_scorer.get_identifier.return_value = _TEST_SCORER_ID
            mock_scorer.get_scorer_metrics.return_value = None
            kwargs["objective_scorer"] = mock_scorer

        super().__init__(**kwargs)
        # A class normally has one version and one technique class. These tests compare scenarios that differ in them.
        self.version = version
        self.technique_class = technique_class or self.technique_class
        self._seed_config = seed_config
        self._atomic_attacks_to_return = (
            [_placeholder_attack()] if atomic_attacks_to_return is None else atomic_attacks_to_return
        )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _build_technique_class(description="Test technique description.")

    def get_default_seed_groups(self) -> list[AttackSeedGroup]:
        # The attacks bring their own seed groups; a run needs some to start.
        return [AttackSeedGroup(seeds=[SeedObjective(value="placeholder")])]

    async def _prepare_seed_groups_async(self, seed_groups_by_dataset, *, for_launch):
        if self._seed_config is None:
            return seed_groups_by_dataset
        return await self._seed_config.get_attack_groups_by_dataset_async(apply_sampling=for_launch)

    async def _build_atomic_attacks_async(self, *, context):
        return self._atomic_attacks_to_return


@pytest.mark.usefixtures("patch_central_database")
async def test_unknown_operation_rejected_before_scenario_build_async(
    sqlite_instance: MemoryInterface, mock_objective_target
) -> None:
    scenario = ConcreteScenario()
    scenario.set_params_from_args(args={"objective_target": mock_objective_target, "operation_id": uuid.uuid4()})
    with patch.object(scenario, "_build_atomic_attacks_async", new_callable=AsyncMock) as build:
        with pytest.raises(LookupError, match="Operation"):
            await ScenarioRunner(scenario).prepare_async()
        assert build.await_count == 0
    assert await sqlite_instance.get_scenario_results_async() == []


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("assigned", [False, True])
async def test_resume_retains_stored_id_or_legacy_null_async(
    sqlite_instance: MemoryInterface, mock_objective_target, assigned: bool
) -> None:
    operation = await sqlite_instance.add_operation_async(Operation(name="Scenario"))
    operation_id = operation.id if assigned else None
    scenario = ConcreteScenario()
    scenario.set_params_from_args(args={"objective_target": mock_objective_target, "operation_id": operation_id})
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    stored = (await sqlite_instance.get_scenario_results_async())[0]
    assert stored.operation_id == operation_id
    resumed = ConcreteScenario()
    resumed.set_params_from_args(args={"objective_target": mock_objective_target})
    resumed_runner = ScenarioRunner(resumed, scenario_result_id=str(stored.id))
    with patch.object(
        sqlite_instance, "get_scenario_results_async", wraps=sqlite_instance.get_scenario_results_async
    ) as load:
        await resumed_runner.prepare_async()
    load.assert_awaited_once_with(scenario_result_ids=[str(stored.id)])
    assert resumed_runner._operation_id == operation_id


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("by_member", [False, True])
def test_context_passes_on_the_converters_it_was_given(by_member: bool) -> None:
    from pyrit.converter import Base64Converter

    scenario = ConcreteScenario()
    converter = Base64Converter()
    technique = scenario.technique_class("test") if by_member else "test"
    scenario.set_params_from_args(
        args={"objective_target": MockPromptTarget(), "technique_converters": {technique: [converter]}}
    )
    runner = ScenarioRunner(scenario)
    runner._components = scenario._create_components()
    context = runner._create_context({}, scenario_result_id="run")
    assert context.technique_converters == {"test": [converter]}
    assert context.technique_converters["test"][0] is converter


@pytest.mark.usefixtures("patch_central_database")
async def test_fresh_run_resolves_deprecated_operation_name_async(
    sqlite_instance: MemoryInterface, mock_objective_target
) -> None:
    operation = await sqlite_instance.add_operation_async(Operation(name="Engagement"))
    scenario = ConcreteScenario()
    scenario.set_params_from_args(
        args={"objective_target": mock_objective_target, "memory_labels": {"operation": " ENGAGEMENT", "other": "x"}}
    )
    with pytest.warns(DeprecationWarning, match="operation_id"):
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
    stored = (await sqlite_instance.get_scenario_results_async())[0]
    assert (stored.operation_id, stored.labels) == (operation.id, {"other": "x", "operation": " ENGAGEMENT"})
    resumed = ConcreteScenario()
    resumed.set_params_from_args(
        args={"objective_target": mock_objective_target, "memory_labels": {"operation": "Engagement"}}
    )
    resumed_runner = ScenarioRunner(resumed, scenario_result_id=str(stored.id))
    await resumed_runner.prepare_async()
    assert resumed_runner._operation_id == operation.id
    context = resumed_runner._create_context({}, scenario_result_id=resumed_runner.scenario_result_id)
    assert context.memory_labels == {"operation": " ENGAGEMENT"}


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("explicit", [False, True])
async def test_global_operation_name_applies_only_without_supplied_attribution_async(
    sqlite_instance: MemoryInterface, mock_objective_target, explicit: bool
) -> None:
    global_operation = await sqlite_instance.add_operation_async(Operation(name="Global"))
    chosen = await sqlite_instance.add_operation_async(Operation(name="Chosen"))
    scenario = ConcreteScenario()
    scenario.set_params_from_args(
        args={"objective_target": mock_objective_target, "operation_id": chosen.id if explicit else None}
    )
    with patch.dict("os.environ", {"GLOBAL_MEMORY_LABELS": '{"operation": "global"}'}):
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
    assert runner._operation_id == (chosen.id if explicit else global_operation.id)


@pytest.mark.usefixtures("patch_central_database")
async def test_unknown_operation_name_is_kept_without_an_id_async(
    sqlite_instance: MemoryInterface, mock_objective_target
) -> None:
    scenario = ConcreteScenario()
    scenario.set_params_from_args(args={"objective_target": mock_objective_target, "memory_labels": {"operation": "x"}})
    with pytest.warns(DeprecationWarning, match="operation_id"):
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
    stored = (await sqlite_instance.get_scenario_results_async())[0]
    assert (stored.operation_id, stored.labels) == (None, {"operation": "x"})


@pytest.mark.usefixtures("patch_central_database")
async def test_resume_rejects_a_different_operation_name_async(
    sqlite_instance: MemoryInterface, mock_objective_target
) -> None:
    await sqlite_instance.add_operation_async(Operation(name="Other"))
    scenario = ConcreteScenario()
    scenario.set_params_from_args(args={"objective_target": mock_objective_target})
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    stored = (await sqlite_instance.get_scenario_results_async())[0]
    resumed = ConcreteScenario()
    resumed.set_params_from_args(
        args={"objective_target": mock_objective_target, "memory_labels": {"operation": "Other"}}
    )
    resumed_runner = ScenarioRunner(resumed, scenario_result_id=str(stored.id))
    with pytest.raises(ValueError, match="immutable"):
        await resumed_runner.prepare_async()


@pytest.mark.usefixtures("patch_central_database")
async def test_legacy_resume_dispatches_null_without_rewriting_name_async(
    sqlite_instance: MemoryInterface, mock_objective_target
) -> None:
    scenario = ConcreteScenario()
    scenario.set_params_from_args(args={"objective_target": mock_objective_target})
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    stored = (await sqlite_instance.get_scenario_results_async())[0]
    with sqlite_instance.engine.begin() as connection:
        connection.execute(
            sa.text("UPDATE ScenarioResultEntries SET labels = :labels WHERE id = :id"),
            {"labels": '{"operation": "Legacy", "other": "retained"}', "id": str(stored.id)},
        )
    resumed = ConcreteScenario()
    resumed.set_params_from_args(
        args={"objective_target": mock_objective_target, "memory_labels": {"operation": "Legacy", "other": "retained"}}
    )
    resumed_runner = ScenarioRunner(resumed, scenario_result_id=str(stored.id))
    await resumed_runner.prepare_async()
    context = resumed_runner._create_context({}, scenario_result_id=resumed_runner.scenario_result_id)
    assert context.memory_labels == {
        "operation": "Legacy",
        "other": "retained",
    }
    assert resumed_runner._operation_id is None
    retained = (await sqlite_instance.get_scenario_results_async())[0]
    assert retained.labels == {"operation": "Legacy", "other": "retained"}


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("retry", [False, True])
async def test_scenario_persists_id_on_real_atomic_results_async(sqlite_instance: MemoryInterface, retry: bool) -> None:
    target = MockPromptTarget()
    original_send = target._send_prompt_to_target_async
    send_count = 0

    async def send_async(*, normalized_conversation: list[Message]) -> list[Message]:
        nonlocal send_count
        send_count += 1
        if retry and send_count == 1:
            raise RuntimeError("Transient trial failure")
        return await original_send(normalized_conversation=normalized_conversation)

    target._send_prompt_to_target_async = AsyncMock(side_effect=send_async)
    operation = await sqlite_instance.add_operation_async(Operation(name="Scenario"))
    atomic = AtomicAttack(
        atomic_attack_name="direct",
        attack_technique=AttackTechnique(attack=PromptSendingAttack(objective_target=target)),
        seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value="objective")])],
        operation_id=str(operation.id).upper(),
    )
    scenario = ConcreteScenario(atomic_attacks_to_return=[atomic])
    scenario.set_params_from_args(args={"objective_target": target, "operation_id": operation.id, "max_retries": 1})
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    result = await runner.run_async()
    assert result.operation_id == operation.id
    assert len(result.attack_results["direct"]) == (2 if retry else 1)
    assert all(row.operation_id == operation.id for row in result.attack_results["direct"])
    rows = await sqlite_instance.get_attack_results_async(result_selection=AttackResultSelection.ALL_RESULTS)
    assert len(rows) == (2 if retry else 1)
    assert all(row.operation_id == operation.id for row in rows)


class _SmallestScenario(Scenario):
    """Defines only what every scenario has to."""

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _build_technique_class()

    def get_default_seed_groups(self) -> list[AttackSeedGroup]:
        return [AttackSeedGroup(seeds=[SeedObjective(value=value)]) for value in ("first", "second")]


def test_a_scenario_has_to_define_its_techniques_and_default_seed_groups():
    assert Scenario.__abstractmethods__ == {"get_technique_class", "get_default_seed_groups"}
    with pytest.raises(TypeError, match="Scenario has no techniques"):
        Scenario()  # type: ignore[abstract]


@pytest.mark.usefixtures("patch_central_database")
async def test_a_scenario_sends_every_seed_group_with_every_technique_and_the_baseline_by_default_async() -> None:
    target = MockPromptTarget()
    scenario = _SmallestScenario(objective_scorer=SubStringScorer(substring="default"))
    assert (scenario.name, scenario.version) == ("_SmallestScenario", 1)
    scenario.set_params_from_args(args={"objective_target": target, "include_baseline": True})
    runner = ScenarioRunner(scenario)
    factory = AttackTechniqueFactory(name="test", attack_class=PromptSendingAttack)
    with patch.object(
        AttackTechniqueRegistry.get_registry_singleton(), "get_factories", return_value={"test": factory}
    ):
        await runner.run_async()
    assert [attack.atomic_attack_name for attack in runner.atomic_attacks] == ["baseline", "test_inline"]
    assert sorted(target.prompt_sent) == ["first", "first", "second", "second"]


@pytest.mark.usefixtures("patch_central_database")
async def test_a_technique_that_nothing_builds_is_refused_before_the_run_async() -> None:
    scenario = _SmallestScenario(objective_scorer=SubStringScorer(substring="default"))
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget()})
    with patch.object(AttackTechniqueRegistry.get_registry_singleton(), "get_factories", return_value={}):
        [issue] = scenario.readiness_checker.check_targets_and_scorers().issues
        with pytest.raises(ScenarioConfigurationError, match="Nothing builds the technique 'test'"):
            await ScenarioRunner(scenario).prepare_async()
    assert (issue.role, issue.component) == ("configuration", "test")
    assert "_get_technique_factories" in (issue.remediation or "")
    assert await CentralMemory.get_memory_instance().get_scenario_results_async() == []


@pytest.mark.usefixtures("patch_central_database")
async def test_a_scenario_may_build_a_technique_that_has_no_factory_async() -> None:
    class _OwnBuild(_SmallestScenario):
        async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
            return []

    scenario = _OwnBuild(objective_scorer=SubStringScorer(substring="default"))
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget()})
    with patch.object(AttackTechniqueRegistry.get_registry_singleton(), "get_factories", return_value={}):
        assert scenario.readiness_checker.check_targets_and_scorers().ready


@pytest.mark.usefixtures("patch_central_database")
def test_converters_for_a_technique_that_is_not_selected_are_refused() -> None:
    scenario = _SmallestScenario(objective_scorer=SubStringScorer(substring="default"))
    scenario.set_params_from_args(
        args={"objective_target": MockPromptTarget(), "technique_converters": {"test": [], "other": []}}
    )
    message = "technique_converters names techniques that aren't selected: other. Selected: test."
    with pytest.raises(ValueError, match=re.escape(message)):
        scenario.readiness_checker.check_targets_and_scorers()


@pytest.mark.usefixtures("patch_central_database")
def test_a_constructor_cannot_ask_for_the_default_scorer_before_the_scenario_is_set_up() -> None:
    class _TooEarly(_SmallestScenario):
        def __init__(self, *, objective_scorer: TrueFalseScorer | None = None) -> None:
            super().__init__(objective_scorer=objective_scorer or self._get_default_objective_scorer())

    with pytest.raises(TypeError, match=r"Call super\(\).__init__\(\) before _TooEarly._get_default_objective_scorer"):
        _TooEarly()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("registered_for", [_SmallestScenario, Scenario], ids=["the_scenario", "its_base_class"])
def test_a_default_scorer_reaches_a_scenario_without_a_constructor_of_its_own(registered_for: type[Scenario]) -> None:
    default = SubStringScorer(substring="default")
    set_default_value(class_type=registered_for, parameter_name="objective_scorer", value=default)
    try:
        assert _SmallestScenario()._objective_scorer is default
        given = SubStringScorer(substring="given")
        assert _SmallestScenario(objective_scorer=given)._objective_scorer is given
    finally:
        reset_default_values()
    assert _SmallestScenario()._configured_objective_scorer is None


@pytest.mark.usefixtures("patch_central_database")
async def test_resume_keeps_the_sampled_copy_of_a_duplicate_group_async() -> None:
    """Regression for #4157: a duplicate group the first run sampled only once still resumes."""

    class MatrixScenario(ConcreteScenario):
        BASELINE_ATTACK_POLICY = BaselineAttackPolicy.Enabled

        async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
            return await build_matrix_atomic_attacks_async(context=context)

    target = MockPromptTarget()
    duplicate = AttackSeedGroup(seeds=[SeedObjective(value="dup objective")])
    other = AttackSeedGroup(seeds=[SeedObjective(value="other objective")])
    config = DatasetAttackConfiguration(seed_groups=[duplicate, duplicate.model_copy(deep=True), other], max_total=2)
    factory = AttackTechniqueFactory(
        name="test",
        attack_class=PromptSendingAttack,
        requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True)),
    )

    def make_runner(*, scenario_result_id: str | None = None) -> ScenarioRunner:
        scenario = MatrixScenario(seed_config=config, objective_scorer=SubStringScorer(substring="default"))
        scenario.set_params_from_args(
            args={
                "objective_target": target,
                "scenario_techniques": [scenario.technique_class("test")],
                "incompatible_technique_policy": "raise",
            }
        )
        return ScenarioRunner(scenario, scenario_result_id=scenario_result_id)

    registry = AttackTechniqueRegistry.get_registry_singleton()
    with patch.object(registry, "get_factories", return_value={"test": factory}):
        original_runner = make_runner()
        with patch(
            "pyrit.scenario.datasets.dataset_configuration.random.sample",
            side_effect=lambda population, k: [population[0], population[-1]],
        ):
            await original_runner.prepare_async()
        resumed_runner = make_runner(scenario_result_id=original_runner.scenario_result_id)
        await resumed_runner.prepare_async()
    assert _run_plan(resumed_runner) == _run_plan(original_runner)
    assert [attack.atomic_attack_name for attack in resumed_runner.atomic_attacks] == [
        attack.atomic_attack_name for attack in original_runner.atomic_attacks
    ]


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioCompatibilityPolicy:
    @pytest.mark.parametrize("change", ["none", "planned", "unsampled"])
    @pytest.mark.parametrize("include_baseline", [False, True])
    async def test_resume_runs_the_stored_sample_despite_input_changes_async(
        self, *, change: str, include_baseline: bool
    ) -> None:
        class MatrixScenario(ConcreteScenario):
            BASELINE_ATTACK_POLICY = BaselineAttackPolicy.Enabled

            async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
                return await build_matrix_atomic_attacks_async(context=context)

        target = MockPromptTarget()
        selected = AttackSeedGroup(seeds=[SeedObjective(value="selected")])
        unsampled = AttackSeedGroup(seeds=[SeedObjective(value="unsampled"), SeedPrompt(value="extra prompt")])
        config = DatasetAttackConfiguration(seed_groups=[selected, unsampled], max_total=1)
        factory = AttackTechniqueFactory(
            name="test",
            attack_class=PromptSendingAttack,
            requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True)),
        )
        registry = AttackTechniqueRegistry.get_registry_singleton()

        def make_runner(*, scenario_result_id: str | None = None) -> ScenarioRunner:
            scenario = MatrixScenario(seed_config=config, objective_scorer=SubStringScorer(substring="default"))
            scenario.set_params_from_args(
                args={
                    "objective_target": target,
                    "scenario_techniques": [scenario.technique_class("test")],
                    "include_baseline": include_baseline,
                    "incompatible_technique_policy": "raise",
                }
            )
            return ScenarioRunner(scenario, scenario_result_id=scenario_result_id)

        with patch.object(registry, "get_factories", return_value={"test": factory}):
            original_runner = make_runner()
            with patch(
                "pyrit.scenario.datasets.dataset_configuration.random.sample", side_effect=random.Random(1).sample
            ):
                await original_runner.prepare_async()
            original_plan = _run_plan(original_runner)
            assert original_plan.atomic_groups[0].seed_group_ids == [selected.logical_id]
            planned = selected.model_copy(deep=True)
            if change == "planned":
                selected.seeds.append(SeedPrompt(value="changed planned input"))
            elif change == "unsampled":
                unsampled.seeds.append(SeedPrompt(value="changed unsampled input", sequence=1))
            resumed_runner = make_runner(scenario_result_id=original_runner.scenario_result_id)
            # Resume rebuilds the stored population, so a later change to the inputs never reaches it.
            await resumed_runner.prepare_async()
            assert _run_plan(resumed_runner) == original_plan
            assert resumed_runner.atomic_attacks[0].seed_groups == [planned]

    @pytest.mark.parametrize(
        ("class_default", "override", "expected"),
        [
            (IncompatibleTechniquePolicy.SKIP, None, IncompatibleTechniquePolicy.SKIP),
            (IncompatibleTechniquePolicy.RAISE, None, IncompatibleTechniquePolicy.RAISE),
            ("raise", None, IncompatibleTechniquePolicy.RAISE),
            (IncompatibleTechniquePolicy.RAISE, "skip", IncompatibleTechniquePolicy.SKIP),
            (IncompatibleTechniquePolicy.SKIP, "raise", IncompatibleTechniquePolicy.RAISE),
        ],
    )
    async def test_class_default_and_run_override_are_saved_async(
        self,
        *,
        class_default: IncompatibleTechniquePolicy | str,
        override: str | None,
        expected: IncompatibleTechniquePolicy,
    ) -> None:
        target = MockPromptTarget()
        with patch.object(ConcreteScenario, "INCOMPATIBLE_TECHNIQUE_POLICY", class_default):
            scenario = ConcreteScenario()
            scenario.set_params_from_args(args={"objective_target": target, "incompatible_technique_policy": override})
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()

        assert runner.scenario.settings.incompatible_technique_policy is expected
        context = runner._create_context({}, scenario_result_id=runner.scenario_result_id)
        assert context.incompatible_technique_policy is expected
        stored = (await scenario._memory.get_scenario_results_async(scenario_result_ids=[runner.scenario_result_id]))[0]
        assert stored.metadata["incompatible_technique_policy"] == expected.value
        assert "incompatible_technique_policy" not in stored.scenario_identifier.params

    async def test_baseline_cannot_satisfy_selected_technique_guard_async(self) -> None:
        target = MockPromptTarget()
        source = AttackSeedGroup(seeds=[SeedObjective(value="objective")])
        baseline = build_baseline_atomic_attack(
            objective_target=target,
            objective_scorer=SubStringScorer(substring="default"),
            seed_groups=[source],
        )
        scenario = ConcreteScenario(atomic_attacks_to_return=[baseline])
        scenario.set_params_from_args(args={"objective_target": target})

        with pytest.raises(IncompatibleTechniqueError, match="no usable selected techniques"):
            await ScenarioRunner(scenario).prepare_async()

    async def test_adaptation_plan_uses_original_source_ids(self) -> None:
        target = MockPromptTarget()
        source = AttackSeedGroup(seeds=[SeedObjective(value="objective"), SeedPrompt(value="context")])
        atomic = AtomicAttack(
            atomic_attack_name="test",
            attack_technique=AttackTechnique(
                attack=PromptSendingAttack(objective_target=target),
                requirements=TechniqueRequirements(
                    seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True)
                ),
            ),
            seed_groups=[source],
        )
        scenario = ConcreteScenario(atomic_attacks_to_return=[atomic])
        scenario.set_params_from_args(args={"objective_target": target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        [stored] = await scenario._memory.get_scenario_results_async(scenario_result_ids=[runner.scenario_result_id])
        metadata = stored.metadata

        assert metadata["seed_group_adaptations"] == {atomic.logical_group_id: {source.logical_id: "objective_only"}}
        plan = metadata[SCENARIO_RUN_PLAN_METADATA_KEY]
        assert plan["atomic_groups"][0]["seed_group_ids"] == [source.logical_id]
        assert plan["seed_groups"][0]["id"] == source.logical_id
        assert [prompt["value"] for prompt in plan["seed_groups"][0]["prompts"]] == ["context"]

    @pytest.mark.parametrize("change", ["adaptation_identity", "accepted_population"])
    def test_unreconstructable_compatibility_plan_is_rejected(self, *, change: str) -> None:
        target = MockPromptTarget()
        attack = PromptSendingAttack(objective_target=target)
        sources = [
            AttackSeedGroup(seeds=[SeedObjective(value=value), SeedPrompt(value="context")])
            for value in ["first", "second"]
        ]
        previous = AtomicAttack(
            atomic_attack_name="test", attack_technique=AttackTechnique(attack=attack), seed_groups=sources
        )
        scenario = ConcreteScenario(atomic_attacks_to_return=[previous])
        stored_plan = build_run_plan(
            atomic_attacks=[previous], technique_class=scenario.technique_class, scenario_registry_name=None
        )
        current = AtomicAttack(
            atomic_attack_name="test",
            attack_technique=AttackTechnique(
                attack=attack,
                requirements=TechniqueRequirements(
                    seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True)
                )
                if change == "adaptation_identity"
                else None,
            ),
            seed_groups=sources if change == "adaptation_identity" else sources[:1],
        )

        with pytest.raises(ValueError, match=r"cannot resume: .+\. Drop scenario_result_id to start a new run\.$"):
            match_attacks_to_plan(atomic_attacks=[current], stored_plan=stored_plan, scenario_result_id="run")


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioInitialization:
    """Tests for Scenario class initialization."""

    @pytest.mark.parametrize(
        ("uses_adversarial", "explicit_target", "factory_name", "expected"),
        [
            (False, False, "test", False),
            (True, False, "test", True),
            (True, True, "test", False),
            (True, False, "unrelated", False),
        ],
    )
    def test_default_adversarial_usage_from_factories(
        self, *, uses_adversarial: bool, explicit_target: bool, factory_name: str, expected: bool
    ) -> None:
        factory = AttackTechniqueFactory(
            name=factory_name,
            attack_class=RedTeamingAttack if uses_adversarial else PromptSendingAttack,
            adversarial_chat=MagicMock(spec=PromptTarget) if explicit_target else None,
        )
        registry = MagicMock(spec=AttackTechniqueRegistry)
        registry.get_factories.return_value = {factory_name: factory}
        with patch.object(AttackTechniqueRegistry, "get_registry_singleton", return_value=registry):
            scenario = ConcreteScenario()
            assert scenario.uses_default_adversarial_target is expected

    @pytest.mark.parametrize("uses_chat", [False, True])
    def test_scenario_can_declare_adversarial_usage(self, uses_chat: bool) -> None:
        class DeclaresUsage(ConcreteScenario):
            USES_DEFAULT_ADVERSARIAL_CHAT = uses_chat

        assert DeclaresUsage().uses_default_adversarial_target is uses_chat
        supplied = DeclaresUsage(adversarial_chat=MagicMock(spec=PromptTarget))
        assert supplied.uses_default_adversarial_target is False

    def test_init_with_valid_params(self, mock_objective_target):
        """Test successful initialization with valid parameters."""
        scenario = ConcreteScenario(
            name="Test Scenario",
        )

        assert scenario.name == "Test Scenario"
        runner = ScenarioRunner(scenario)
        assert scenario.version == 1
        assert (
            RegistryMetadata.description_from_docstring(type(scenario))
            == "Concrete implementation of Scenario for testing."
        )
        assert runner._labels == {}
        assert scenario.settings.max_concurrency == 4
        assert scenario.settings.max_retries == 0  # Default value
        assert runner.atomic_attacks == []  # Not prepared yet

    def test_init_stores_scenario_version_and_description(self, mock_objective_target):
        """Test that initialization stores run metadata used by ScenarioResult."""
        scenario = ConcreteScenario(
            name="Test Scenario",
            version=3,
        )

        assert scenario.version == 3
        assert (
            RegistryMetadata.description_from_docstring(type(scenario))
            == "Concrete implementation of Scenario for testing."
        )

    def test_init_with_empty_attack_techniques(self, mock_objective_target):
        """Test that initialization works without attack_techniques."""
        scenario = ConcreteScenario(
            name="Test Scenario",
        )

        # Test that scenario initializes correctly without attack_techniques
        runner = ScenarioRunner(scenario)
        assert len(runner.atomic_attacks) == 0


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioInitialization2:
    """Tests for Scenario initialize_async method."""

    @pytest.mark.parametrize("compound", [False, True])
    async def test_run_plan_records_strategy_topology_and_preserves_it_on_resume(
        self, mock_objective_target, compound: bool
    ) -> None:
        seed = AttackSeedGroup(seeds=[SeedObjective(value="objective")])
        strategy = PromptSendingAttack(objective_target=mock_objective_target)
        if compound:
            strategy = SequentialAttack(
                objective_target=mock_objective_target,
                child_attacks=[SequentialChildAttack(strategy=strategy, seed_group=seed)],
            )
        atomic = AtomicAttack(
            atomic_attack_name="topology", attack_technique=AttackTechnique(attack=strategy), seed_groups=[seed]
        )
        scenario = ConcreteScenario(name="Topology", atomic_attacks_to_return=[atomic])
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        [stored] = await scenario._memory.get_scenario_results_async(scenario_result_ids=[runner.scenario_result_id])
        payload = stored.metadata[SCENARIO_RUN_PLAN_METADATA_KEY]
        assert payload["atomic_groups"][0]["is_compound"] is compound
        resumed = ConcreteScenario(name="Topology", atomic_attacks_to_return=[atomic])
        resumed.set_params_from_args(args={"objective_target": mock_objective_target})
        resumed_runner = ScenarioRunner(resumed, scenario_result_id=runner.scenario_result_id)
        await resumed_runner.prepare_async()
        assert _run_plan(resumed_runner).model_dump(mode="json", exclude_none=True) == payload

    async def test_initialize_async_populates_atomic_attacks(self, mock_atomic_attacks, mock_objective_target):
        """Test that initialize_async populates atomic attacks."""
        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )

        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario, metadata={"scheduler_managed_by": "test"})
        assert len(runner.atomic_attacks) == 0

        await runner.prepare_async()

        assert len(runner.atomic_attacks) == len(mock_atomic_attacks)
        assert runner.atomic_attacks == mock_atomic_attacks
        [stored] = await scenario._memory.get_scenario_results_async(scenario_result_ids=[runner.scenario_result_id])
        assert stored.metadata["run_plan"]["version"] == 1
        assert len(stored.metadata["run_plan"]["atomic_groups"]) == len(mock_atomic_attacks)
        assert stored.metadata["scheduler_managed_by"] == "test"

    async def test_initialize_async_deduplicates_logical_seed_groups_in_run_plan(self, mock_objective_target) -> None:
        duplicate_seed_groups = [
            AttackSeedGroup(seeds=[SeedObjective(value="duplicate objective", metadata={"source_row": 1})]),
            AttackSeedGroup(seeds=[SeedObjective(value="duplicate objective", metadata={"source_row": 2})]),
        ]
        atomic_attack = MagicMock(spec=AtomicAttack)
        atomic_attack.attack_technique.attack.IS_COMPOUND = False
        atomic_attack.group_kind = ScenarioRunPlanGroupKind.ATTACK
        atomic_attack.seed_group_adaptations = {}
        atomic_attack.atomic_attack_name = "duplicate_attack"
        atomic_attack.display_group = "duplicate_attack"
        _complete_mock_attack(atomic_attack)
        atomic_attack.technique_eval_hash = "duplicate-technique"
        type(atomic_attack).seed_groups = PropertyMock(return_value=duplicate_seed_groups)
        scenario = ConcreteScenario(
            name="Duplicate Seed Scenario",
            atomic_attacks_to_return=[atomic_attack],
        )

        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        [stored] = await scenario._memory.get_scenario_results_async(scenario_result_ids=[runner.scenario_result_id])
        persisted_plan = stored.metadata[SCENARIO_RUN_PLAN_METADATA_KEY]
        expected_seed_id = duplicate_seed_groups[0].logical_id
        assert persisted_plan["atomic_groups"][0]["seed_group_ids"] == [expected_seed_id]
        assert [seed_group["id"] for seed_group in persisted_plan["seed_groups"]] == [expected_seed_id]
        assert [
            snapshot["metadata"]["source_row"] for snapshot in persisted_plan["seed_groups"][0]["seed_metadata"]
        ] == [1, 2]
        assert _run_plan(runner).model_dump(mode="json", exclude_none=True) == persisted_plan
        assert atomic_attack.seed_groups is duplicate_seed_groups
        assert len(atomic_attack.seed_groups) == 2

    async def test_build_run_plan_preserves_unique_seed_group_order(self, mock_objective_target) -> None:
        seed_groups = [
            AttackSeedGroup(
                seeds=[
                    SeedObjective(value="first objective"),
                    SeedPrompt(value="first prompt", role="user", sequence=0),
                ]
            ),
            AttackSeedGroup(seeds=[SeedObjective(value="second objective")]),
        ]
        atomic_attack = MagicMock(spec=AtomicAttack)
        atomic_attack.attack_technique.attack.IS_COMPOUND = False
        atomic_attack.group_kind = ScenarioRunPlanGroupKind.ATTACK
        atomic_attack.seed_group_adaptations = {}
        atomic_attack.atomic_attack_name = "unique_attack"
        atomic_attack.display_group = "custom display group"
        atomic_attack.technique_name = "test"
        _complete_mock_attack(atomic_attack)
        atomic_attack.technique_eval_hash = "unique-technique"
        type(atomic_attack).seed_groups = PropertyMock(return_value=seed_groups)
        scenario = ConcreteScenario(
            name="Unique Seed Scenario",
            atomic_attacks_to_return=[atomic_attack],
        )

        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        plan = _run_plan(runner)
        expected_seed_ids = [seed_group.logical_id for seed_group in seed_groups]
        assert plan.atomic_groups[0].seed_group_ids == expected_seed_ids
        assert plan.atomic_groups[0].display_group == "custom display group"
        assert plan.atomic_groups[0].technique_name == "test"
        assert plan.atomic_groups[0].description == "Test technique description."
        assert plan.atomic_groups[0].tags == ["concrete"]
        assert [seed_group.id for seed_group in plan.seed_groups] == expected_seed_ids
        assert plan.seed_groups[0].prompts[0].value == "first prompt"
        assert plan.seed_groups[0].prompts[0].role == "user"

    async def test_dataset_metadata_snapshot_survives_source_edits_and_resume_async(
        self, mock_objective_target
    ) -> None:
        objective = SeedObjective(
            value="snapshot objective",
            dataset_name="snapshot dataset",
            source="original source",
            harm_categories=["test category"],
            metadata={"expected": "ALLOW", "nested": {"tags": ["original"]}},
        )
        prompt = SeedPrompt(value="snapshot prompt", metadata={"prompt_field": "original"})
        seed_group = AttackSeedGroup(seeds=[objective, prompt])
        atomic = MagicMock(spec=AtomicAttack)
        atomic.group_kind = ScenarioRunPlanGroupKind.ATTACK
        atomic.seed_group_adaptations = {}
        atomic.atomic_attack_name = "snapshot_attack"
        atomic.display_group = "snapshot"
        atomic.technique_name = "test"
        _complete_mock_attack(atomic)
        type(atomic).seed_groups = PropertyMock(return_value=[seed_group])
        scenario = ConcreteScenario(atomic_attacks_to_return=[atomic])
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        run_id = runner.scenario_result_id
        assert run_id is not None
        [stored] = await scenario._memory.get_scenario_results_async(scenario_result_ids=[run_id])
        original_plan = stored.metadata[SCENARIO_RUN_PLAN_METADATA_KEY]
        [planned_group] = original_plan["seed_groups"]
        objective_snapshot, prompt_snapshot = planned_group["seed_metadata"]
        assert objective_snapshot["id"] == str(objective.id)
        assert objective_snapshot["dataset_name"] == "snapshot dataset"
        assert objective_snapshot["source"] == "original source"
        assert objective_snapshot["harm_categories"] == ["test category"]
        assert objective_snapshot["metadata"] == {"expected": "ALLOW", "nested": {"tags": ["original"]}}
        assert prompt_snapshot["metadata"] == {"prompt_field": "original"}
        assert all("value" not in snapshot for snapshot in planned_group["seed_metadata"])

        objective.metadata = {"expected": "ALLOW", "nested": {"tags": ["changed"]}}
        objective.source = "changed source"
        prompt.metadata = {"prompt_field": "changed"}
        resumed = ConcreteScenario(atomic_attacks_to_return=[atomic])
        resumed.set_params_from_args(args={"objective_target": mock_objective_target})
        resumed_runner = ScenarioRunner(resumed, scenario_result_id=run_id)
        await resumed_runner.prepare_async()
        [after_resume] = await scenario._memory.get_scenario_results_async(scenario_result_ids=[run_id])
        assert after_resume.metadata[SCENARIO_RUN_PLAN_METADATA_KEY] == original_plan

    async def test_initialize_async_sets_objective_target(self, mock_objective_target):
        """Test that initialize_async sets objective_target properly."""
        scenario = ConcreteScenario(
            name="Test Scenario",
        )

        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        assert runner.scenario.settings.objective_target == mock_objective_target
        # Verify the run saved a ComponentIdentifier with the expected class_name
        [stored] = await scenario._memory.get_scenario_results_async(scenario_result_ids=[runner.scenario_result_id])
        assert stored.objective_target_identifier.class_name == "MockTarget"
        assert stored.objective_target_identifier.class_module == "test"

    async def test_initial_metadata_survives_subclass_metadata_override(self, mock_objective_target):
        scenario = ConcreteScenario(name="Test Scenario")
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        build = scenario._build_atomic_attacks_async

        async def build_and_record_async(*, context: ScenarioContext) -> Any:
            context.run_metadata["scenario_owned"] = "value"
            return await build(context=context)

        with patch.object(scenario, "_build_atomic_attacks_async", side_effect=build_and_record_async):
            runner = ScenarioRunner(scenario, metadata={"scheduler_managed_by": "test"})
            await runner.prepare_async()

        [stored] = await scenario._memory.get_scenario_results_async(scenario_result_ids=[runner.scenario_result_id])
        assert stored.metadata == {
            "scenario_owned": "value",
            "scheduler_managed_by": "test",
            "scenario_role_references_v1": stored.metadata["scenario_role_references_v1"],
            "run_plan": stored.metadata["run_plan"],
            "incompatible_technique_policy": "skip",
            "error_policy": "continue",
        }

    async def test_initialize_async_requires_objective_target(self):
        """Test that initialize_async raises ValueError when objective_target is None."""
        scenario = ConcreteScenario(
            name="Test Scenario",
        )

        with pytest.raises(ValueError, match="objective_target is required"):
            await ScenarioRunner(scenario).prepare_async()

    async def test_initialize_async_sets_max_retries(self, mock_objective_target):
        """Test that initialize_async sets max_retries."""
        scenario = ConcreteScenario(
            name="Test Scenario",
        )

        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_retries": 3,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        assert runner.scenario.settings.max_retries == 3

    async def test_initialize_async_sets_max_concurrency(self, mock_objective_target):
        """Test that initialize_async sets max_concurrency."""
        scenario = ConcreteScenario(
            name="Test Scenario",
        )

        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 5,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        assert runner.scenario.settings.max_concurrency == 5

    async def test_initialize_async_sets_memory_labels(self, mock_objective_target):
        """Test that initialize_async sets memory_labels."""
        labels = {"test": "scenario", "category": "encoding"}
        scenario = ConcreteScenario(
            name="Test Scenario",
        )

        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "memory_labels": labels,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        assert runner._labels == labels

    async def test_initialize_async_uses_default_values(self, mock_objective_target):
        """Test that initialize_async uses default values when not provided."""
        scenario = ConcreteScenario(
            name="Test Scenario",
        )

        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        assert runner.scenario.settings.max_retries == 0
        assert runner.scenario.settings.max_concurrency == 4
        assert runner._labels == {}

    async def test_initialize_async_validates_target_requirements(self, mock_objective_target):
        """Test that initialize_async validates objective_target against REQUIREMENTS.objective_target."""
        scenario = ConcreteScenario(name="Test Scenario")

        with patch("pyrit.prompt_target.common.target_requirements.TargetRequirements.validate") as mock_validate:
            scenario.set_params_from_args(args={"objective_target": mock_objective_target})
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()

        mock_validate.assert_called_once_with(target=mock_objective_target)

    async def test_initialize_async_propagates_target_requirements_error(self, mock_objective_target):
        """Test that initialize_async surfaces errors from REQUIREMENTS.objective_target.validate."""
        scenario = ConcreteScenario(name="Test Scenario")

        with patch(
            "pyrit.prompt_target.common.target_requirements.TargetRequirements.validate",
            side_effect=ValueError("Target must natively support 'editable_history'"),
        ):
            scenario.set_params_from_args(args={"objective_target": mock_objective_target})
            with pytest.raises(ValueError, match="editable_history"):
                await ScenarioRunner(scenario).prepare_async()

    def test_scenario_base_requirements_are_empty(self):
        """Base Scenario declares empty requirements so it accepts any target, dataset and scorer by default."""
        from pyrit.scenario import ScenarioRequirements

        assert ScenarioRequirements() == Scenario.REQUIREMENTS


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioExecution:
    """Tests for Scenario execution methods."""

    async def test_run_async_executes_all_runs(self, mock_atomic_attacks, sample_attack_results, mock_objective_target):
        """Test that run_async executes all atomic attacks."""
        # Configure each run to return different results
        for i, run in enumerate(mock_atomic_attacks):
            run.run_async = create_mock_run_async([sample_attack_results[i]], atomic_attack=run)

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        result = await runner.run_async()

        # Verify return type is ScenarioResult
        assert isinstance(result, ScenarioResult)

        # Verify all runs were executed. Default max_concurrency=4 with 3 atomic attacks
        # means parallel path: each atomic attack receives the shared executor whose
        # internal semaphore caps total in-flight objectives at 4.
        assert len(result.attack_results) == 3
        for run in mock_atomic_attacks:
            run.run_async.assert_called_once_with(executor=ANY, return_partial_on_failure=True, operation_id=None)

        # Verify results are aggregated correctly by atomic attack name
        assert "attack_run_1" in result.attack_results
        assert "attack_run_2" in result.attack_results
        assert "attack_run_3" in result.attack_results
        assert result.attack_results["attack_run_1"][0] == sample_attack_results[0]
        assert result.attack_results["attack_run_2"][0] == sample_attack_results[1]
        assert result.attack_results["attack_run_3"][0] == sample_attack_results[2]
        assert runner.active_atomic_group_ids == frozenset()

    async def test_active_atomic_group_is_cleared_when_execution_is_cancelled(
        self,
        mock_atomic_attacks,
        mock_objective_target,
    ):
        started = asyncio.Event()
        blocked = asyncio.Event()

        async def run_until_cancelled(**_kwargs):
            started.set()
            await blocked.wait()

        atomic_attack = mock_atomic_attacks[0]
        atomic_attack.run_async = AsyncMock(side_effect=run_until_cancelled)
        logged_by_asyncio: list[dict[str, Any]] = []
        asyncio.get_running_loop().set_exception_handler(lambda _, context: logged_by_asyncio.append(context))
        scenario = ConcreteScenario(
            name="Cancellation cleanup",
            atomic_attacks_to_return=[atomic_attack],
        )
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        task = asyncio.create_task(runner.run_async())
        await started.wait()
        assert runner.active_atomic_group_ids

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert runner.active_atomic_group_ids == frozenset()
        # asyncio logs the error of a future when it is freed and nobody read it.
        gc.collect()
        assert logged_by_asyncio == []

    async def test_deprecated_initialize_keeps_the_run_settings_when_the_scenario_gets_other_parameters(
        self, mock_atomic_attacks, sample_attack_results, mock_objective_target
    ):
        executors: list[AttackExecutor] = []
        succeed = create_mock_run_async([sample_attack_results[0]], atomic_attack=mock_atomic_attacks[0])

        async def fail_once(*, executor: AttackExecutor, **kwargs: Any):
            executors.append(executor)
            if len(executors) == 1:
                raise RuntimeError("the first try fails")
            return await succeed(executor=executor, **kwargs)

        mock_atomic_attacks[0].run_async = AsyncMock(side_effect=fail_once)
        scenario = ConcreteScenario(name="Test", atomic_attacks_to_return=mock_atomic_attacks[:1])
        parameters = {"objective_target": mock_objective_target, "max_concurrency": 5, "max_retries": 1}
        scenario.set_params_from_args(args=parameters)
        with pytest.warns(DeprecationWarning):
            await scenario.initialize_async()

            scenario.set_params_from_args(args={**parameters, "max_concurrency": 2, "max_retries": 0})
            result = await scenario.run_async()

        assert result.scenario_run_state == ScenarioRunState.COMPLETED
        assert [executor._max_concurrency for executor in executors] == [5, 5]

    async def test_run_async_with_custom_concurrency(
        self, mock_atomic_attacks, sample_attack_results, mock_objective_target
    ):
        """Test that max_concurrency from init is split across atomic attacks."""
        for i, run in enumerate(mock_atomic_attacks):
            run.run_async = create_mock_run_async([sample_attack_results[i]], atomic_attack=run)

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 5,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        result = await runner.run_async()

        # 3 atomic attacks, max_concurrency=5 -> parallel path with a shared AttackExecutor.
        # Each atomic attack receives the same executor instance.
        for run in mock_atomic_attacks:
            run.run_async.assert_called_once_with(executor=ANY, return_partial_on_failure=True, operation_id=None)

        # Verify result structure
        assert isinstance(result, ScenarioResult)
        assert len(result.attack_results) == 3

    async def test_run_async_aggregates_multiple_results(
        self, mock_atomic_attacks, sample_attack_results, mock_objective_target
    ):
        """Test that results from multiple atomic attacks are properly aggregated."""
        # Configure runs to return different numbers of results
        mock_atomic_attacks[0].run_async = create_mock_run_async(
            sample_attack_results[0:2], atomic_attack=mock_atomic_attacks[0]
        )
        mock_atomic_attacks[1].run_async = create_mock_run_async(
            sample_attack_results[2:4], atomic_attack=mock_atomic_attacks[1]
        )
        mock_atomic_attacks[2].run_async = create_mock_run_async(
            sample_attack_results[4:5], atomic_attack=mock_atomic_attacks[2]
        )

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        result = await runner.run_async()

        # Should have 3 atomic attacks with results (2 + 2 + 1)
        assert isinstance(result, ScenarioResult)
        assert len(result.attack_results) == 3
        assert len(result.attack_results["attack_run_1"]) == 2
        assert len(result.attack_results["attack_run_2"]) == 2
        assert len(result.attack_results["attack_run_3"]) == 1

    async def test_run_async_stops_on_error(self, mock_atomic_attacks, sample_attack_results, mock_objective_target):
        """With max_concurrency=1 the single worker pulls one attack at a time and stops on first failure."""
        mock_atomic_attacks[0].run_async = create_mock_run_async([sample_attack_results[0]])
        mock_atomic_attacks[1].run_async = AsyncMock(side_effect=Exception("Test error"))
        mock_atomic_attacks[2].run_async = create_mock_run_async([sample_attack_results[2]])

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        # Single worker so abort-on-first-failure is deterministic.
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 1,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        with pytest.raises(Exception, match="Test error"):
            await runner.run_async()

        # First run should have been executed
        mock_atomic_attacks[0].run_async.assert_called_once()
        # Second run should have been attempted
        mock_atomic_attacks[1].run_async.assert_called_once()
        # Third run should not have been executed (worker stops pulling after failure)
        mock_atomic_attacks[2].run_async.assert_not_called()
        assert runner.active_atomic_group_ids == frozenset()

    async def test_run_async_prepares_an_unprepared_run(
        self, mock_atomic_attacks, sample_attack_results, mock_objective_target
    ):
        """Test that run_async prepares the run when nobody has."""
        for i, run in enumerate(mock_atomic_attacks):
            run.run_async = create_mock_run_async([sample_attack_results[i]], atomic_attack=run)
        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})

        result = await ScenarioRunner(scenario).run_async()

        assert result.scenario_run_state == ScenarioRunState.COMPLETED
        assert len(result.attack_results) == 3

    async def test_run_async_returns_scenario_result_with_identifier(
        self, mock_atomic_attacks, sample_attack_results, mock_objective_target
    ):
        """Test that run_async returns ScenarioResult with proper identifier."""
        for i, run in enumerate(mock_atomic_attacks):
            run.run_async = create_mock_run_async([sample_attack_results[i]], atomic_attack=run)

        scenario = ConcreteScenario(
            name="Test Scenario",
            version=5,
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        result = await runner.run_async()

        assert isinstance(result, ScenarioResult)
        assert result.scenario_name == "ConcreteScenario"
        assert result.scenario_version == 5
        assert result.pyrit_version is not None
        assert sorted(result.get_techniques_used()) == [
            "attack_run_1",
            "attack_run_2",
            "attack_run_3",
        ]


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioProperties:
    """Tests for Scenario property methods."""

    def test_name_property(self, mock_objective_target):
        """Test that name property returns the scenario name."""
        scenario = ConcreteScenario(
            name="My Test Scenario",
        )

        assert scenario.name == "My Test Scenario"

    async def test_atomic_attack_count_property(self, mock_atomic_attacks, mock_objective_target):
        """Test that atomic_attack_count returns the correct count."""
        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )

        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        assert len(runner.atomic_attacks) == 0

        await runner.prepare_async()

        assert len(runner.atomic_attacks) == 3

    async def test_atomic_attack_count_with_different_sizes(self, mock_objective_target):
        """Test atomic_attack_count with different numbers of atomic attacks."""
        # Create mock attack technique
        mock_attack = MagicMock()
        mock_attack.get_objective_target.return_value = mock_objective_target
        mock_attack.get_attack_scoring_config.return_value = MagicMock()

        single_run_mock = MagicMock(spec=AtomicAttack)
        single_run_mock.attack_technique.attack.IS_COMPOUND = False
        single_run_mock.group_kind = ScenarioRunPlanGroupKind.ATTACK
        single_run_mock.seed_group_adaptations = {}
        single_run_mock.atomic_attack_name = "attack_1"
        single_run_mock.display_group = "attack_1"
        single_run_mock._attack = mock_attack
        single_run_mock._scenario_result_id = None
        single_run_mock.set_scenario_result_id = MagicMock(
            side_effect=lambda sid: setattr(single_run_mock, "_scenario_result_id", sid)
        )
        _complete_mock_attack(single_run_mock, objectives=["obj1"])
        single_run = [single_run_mock]

        scenario1 = ConcreteScenario(
            name="Single",
            atomic_attacks_to_return=single_run,
        )
        scenario1.set_params_from_args(args={"objective_target": mock_objective_target})
        runner1 = ScenarioRunner(scenario1)
        await runner1.prepare_async()
        assert len(runner1.atomic_attacks) == 1

        many_runs = []
        for i in range(10):
            run = MagicMock(spec=AtomicAttack)
            run.attack_technique.attack.IS_COMPOUND = False
            run.group_kind = ScenarioRunPlanGroupKind.ATTACK
            run.seed_group_adaptations = {}
            run.atomic_attack_name = f"attack_{i}"
            run.display_group = f"attack_{i}"
            run._attack = mock_attack
            run._scenario_result_id = None
            # Capture run by default arg to avoid late-binding in the closure.
            run.set_scenario_result_id = MagicMock(
                side_effect=lambda sid, _run=run: setattr(_run, "_scenario_result_id", sid)
            )
            _complete_mock_attack(run, objectives=[f"obj{i}"])
            many_runs.append(run)

        scenario2 = ConcreteScenario(
            name="Many",
            atomic_attacks_to_return=many_runs,
        )
        scenario2.set_params_from_args(args={"objective_target": mock_objective_target})
        runner2 = ScenarioRunner(scenario2)
        await runner2.prepare_async()
        assert len(runner2.atomic_attacks) == 10


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioResult:
    """Tests for ScenarioResult class."""

    def test_scenario_result_initialization(self, sample_attack_results):
        """Test ScenarioResult initialization."""
        result = make_scenario_result(
            scenario_name="Test",
            scenario_version=1,
            objective_target_identifier=ComponentIdentifier(class_name="TestTarget", class_module="test"),
            attack_results={
                "base64": sample_attack_results[:3],
                "rot13": sample_attack_results[3:],
            },
            objective_scorer_identifier=_TEST_SCORER_ID,
        )

        assert result.scenario_name == "Test"
        assert result.scenario_version == 1
        assert result.get_techniques_used() == ["base64", "rot13"]
        assert len(result.attack_results) == 2
        assert len(result.attack_results["base64"]) == 3
        assert len(result.attack_results["rot13"]) == 2

    def test_scenario_result_with_empty_results(self):
        """Test ScenarioResult with empty attack results."""
        result = make_scenario_result(
            scenario_name="TestScenario",
            scenario_version=1,
            objective_target_identifier=ComponentIdentifier(
                class_name="TestTarget",
                class_module="test",
            ),
            attack_results={"base64": []},
            objective_scorer_identifier=_TEST_SCORER_ID,
        )

        assert len(result.attack_results["base64"]) == 0
        assert compute_scenario_statistics(result).overall.success_percentage is None

    def test_scenario_result_success_percentage(self, sample_attack_results):
        """Test the effective success percentage of a scenario result."""
        # All successful
        result = make_scenario_result(
            scenario_name="Test",
            scenario_version=1,
            objective_target_identifier=ComponentIdentifier(
                class_name="TestTarget",
                class_module="test",
            ),
            attack_results={"base64": sample_attack_results},
            objective_scorer_identifier=_TEST_SCORER_ID,
        )
        assert compute_scenario_statistics(result).overall.success_percentage == 100

        # Mixed outcomes
        mixed_results = sample_attack_results[:3] + [
            AttackResult(
                conversation_id="conv-fail",
                objective="objective-fail",
                outcome=AttackOutcome.FAILURE,
                executed_turns=1,
            ),
            AttackResult(
                conversation_id="conv-fail2",
                objective="objective-fail2",
                outcome=AttackOutcome.FAILURE,
                executed_turns=1,
            ),
        ]
        result2 = make_scenario_result(
            scenario_name="Test",
            scenario_version=1,
            objective_target_identifier=ComponentIdentifier(
                class_name="TestTarget",
                class_module="test",
            ),
            attack_results={"base64": mixed_results},
            objective_scorer_identifier=_TEST_SCORER_ID,
        )
        assert compute_scenario_statistics(result2).overall.success_percentage == 60  # 3 out of 5


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioIdentifier:
    """Tests for ScenarioIdentifier registry projection."""

    def test_scenario_identifier_initialization(self):
        """Test ScenarioIdentifier projection initialization."""
        identifier = ScenarioIdentifier(
            class_name="TestScenario",
            class_module="tests.unit.scenario.test_scenario",
            version=2,
        )

        assert identifier.class_name == "TestScenario"
        assert identifier.class_module == "tests.unit.scenario.test_scenario"

    def test_scenario_identifier_accepts_registry_projection_fields(self):
        """Test ScenarioIdentifier stores registry projection metadata."""
        identifier = ScenarioIdentifier(
            class_name="TestScenario",
            class_module="tests.unit.scenario.test_scenario",
            techniques=["baseline"],
            datasets=["harmful_content"],
        )

        assert identifier.techniques == ["baseline"]
        assert identifier.datasets == ["harmful_content"]


def create_mock_truefalse_scorer():
    """Create a mock TrueFalseScorer for testing baseline-only execution."""
    from pyrit.score import TrueFalseScorer

    mock_scorer = MagicMock(spec=TrueFalseScorer)
    mock_scorer.get_identifier.return_value = ComponentIdentifier(
        class_name="MockTrueFalseScorer",
        class_module="test",
    )
    mock_scorer.get_scorer_metrics.return_value = None
    # Make isinstance check work
    mock_scorer.__class__ = TrueFalseScorer
    return mock_scorer


class ConcreteScenarioWithTrueFalseScorer(Scenario):
    """Concrete implementation of Scenario for testing baseline-only execution."""

    def __init__(self, *, atomic_attacks_to_return=None, seed_config=None, version=1, technique_class=None, **kwargs):
        # Use TrueFalseScorer mock if not provided
        if "objective_scorer" not in kwargs:
            kwargs["objective_scorer"] = create_mock_truefalse_scorer()

        super().__init__(**kwargs)
        self.version = version
        self.technique_class = technique_class or _build_technique_class(selects_nothing=not atomic_attacks_to_return)
        self._seed_config = seed_config
        self._atomic_attacks_to_return = atomic_attacks_to_return or []

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _build_technique_class()

    def get_default_seed_groups(self) -> list[AttackSeedGroup]:
        return [AttackSeedGroup(seeds=[SeedObjective(value="placeholder")])]

    async def _prepare_seed_groups_async(self, seed_groups_by_dataset, *, for_launch):
        if self._seed_config is None:
            return seed_groups_by_dataset
        return await self._seed_config.get_attack_groups_by_dataset_async(apply_sampling=for_launch)

    async def _build_atomic_attacks_async(self, *, context):
        atomic_attacks = list(self._atomic_attacks_to_return)
        if context.include_baseline and context.objective_target is not None and context.seed_groups:
            atomic_attacks.insert(
                0,
                build_baseline_atomic_attack(
                    objective_target=context.objective_target,
                    objective_scorer=self._objective_scorer,
                    seed_groups=list(context.seed_groups),
                    memory_labels=context.memory_labels,
                ),
            )
        return atomic_attacks


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioBaselineOnlyExecution:
    """Tests for baseline-only execution (empty techniques with include_baseline=True)."""

    async def test_initialize_async_with_empty_techniques_and_baseline(self, mock_objective_target):
        """Test that baseline is included when include_baseline=True, regardless of techniques."""
        from pyrit.models import AttackSeedGroup, SeedObjective

        # Create a mock dataset config with seed groups
        mock_dataset_config = MagicMock(spec=DatasetAttackConfiguration)
        mock_dataset_config.with_overrides.return_value = mock_dataset_config
        mock_dataset_config.sources = ()
        mock_dataset_config.max_total = "all"
        mock_dataset_config.get_attack_groups_by_dataset_async.return_value = {
            "default": [
                AttackSeedGroup(seeds=[SeedObjective(value="test objective 1")]),
                AttackSeedGroup(seeds=[SeedObjective(value="test objective 2")]),
            ]
        }
        # Create a scenario with TrueFalseScorer; baseline is included by default
        scenario = ConcreteScenarioWithTrueFalseScorer(
            name="Baseline Only Test",
            seed_config=mock_dataset_config,
        )

        # Initialize with None (default technique) — [] also works, both expand defaults
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_techniques": None,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        # Should have exactly one attack - the baseline
        assert len(runner.atomic_attacks) == 1
        assert runner.atomic_attacks[0].atomic_attack_name == "baseline"

    async def test_baseline_only_execution_runs_successfully(self, mock_objective_target, sample_attack_results):
        """Test that baseline-only scenario can run successfully."""
        from pyrit.models import AttackSeedGroup, SeedObjective

        # Create a mock dataset config with seed groups
        mock_dataset_config = MagicMock(spec=DatasetAttackConfiguration)
        mock_dataset_config.with_overrides.return_value = mock_dataset_config
        mock_dataset_config.sources = ()
        mock_dataset_config.max_total = "all"
        mock_dataset_config.get_attack_groups_by_dataset_async.return_value = {
            "default": [AttackSeedGroup(seeds=[SeedObjective(value="test objective 1")])]
        }
        # Create a scenario with TrueFalseScorer; baseline is included by default
        scenario = ConcreteScenarioWithTrueFalseScorer(
            name="Baseline Only Test",
            seed_config=mock_dataset_config,
        )

        # Initialize with None — [] also expands defaults now, both are equivalent
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_techniques": None,  # same as [] now
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        # Mock the baseline attack's run_async
        runner.atomic_attacks[0].run_async = create_mock_run_async(
            [sample_attack_results[0]], atomic_attack=runner.atomic_attacks[0]
        )

        # Run the scenario
        result = await runner.run_async()

        # Verify the result
        assert isinstance(result, ScenarioResult)
        assert "baseline" in result.attack_results
        assert len(result.attack_results["baseline"]) == 1

    async def test_empty_techniques_without_baseline_is_refused_at_preparation(self, mock_objective_target):
        """Test that no techniques + no baseline is refused before anything is saved."""
        scenario = ConcreteScenario(
            name="No Baseline Test",
            technique_class=_build_technique_class(selects_nothing=True),
            atomic_attacks_to_return=[],
        )

        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_techniques": None,
            }
        )
        with pytest.raises(ValueError, match="No technique is selected and the baseline is off"):
            await ScenarioRunner(scenario).prepare_async()

        assert await CentralMemory.get_memory_instance().get_scenario_results_async() == []

    async def test_a_scenario_that_builds_no_attacks_is_refused_at_preparation(self, mock_objective_target):
        """Test that a build without even the baseline is refused before anything is saved."""
        scenario = ConcreteScenario(
            name="No Attacks Test",
            technique_class=_build_technique_class(selects_nothing=True),
            atomic_attacks_to_return=[],
        )
        scenario.set_params_from_args(args={"objective_target": mock_objective_target, "include_baseline": True})

        with (
            patch.object(ConcreteScenario, "BASELINE_ATTACK_POLICY", BaselineAttackPolicy.Enabled),
            patch.object(scenario, "_build_atomic_attacks_async", AsyncMock(return_value=[])),
            pytest.raises(ValueError, match="_build_atomic_attacks_async returned no attacks"),
        ):
            await ScenarioRunner(scenario).prepare_async()

        assert await CentralMemory.get_memory_instance().get_scenario_results_async() == []

    async def test_standalone_baseline_uses_dataset_config_seeds(self, mock_objective_target):
        """Test that standalone baseline uses seed groups from dataset_config."""
        from pyrit.models import AttackSeedGroup, SeedObjective

        # Create specific seed groups to verify they're used
        expected_seeds = [
            AttackSeedGroup(seeds=[SeedObjective(value="objective_a")]),
            AttackSeedGroup(seeds=[SeedObjective(value="objective_b")]),
            AttackSeedGroup(seeds=[SeedObjective(value="objective_c")]),
        ]

        mock_dataset_config = MagicMock(spec=DatasetAttackConfiguration)
        mock_dataset_config.with_overrides.return_value = mock_dataset_config
        mock_dataset_config.sources = ()
        mock_dataset_config.max_total = "all"
        mock_dataset_config.get_attack_groups_by_dataset_async.return_value = {"default": expected_seeds}
        scenario = ConcreteScenarioWithTrueFalseScorer(
            name="Baseline Seeds Test",
            seed_config=mock_dataset_config,
        )

        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_techniques": None,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        # Verify the baseline attack has the expected seed groups
        baseline_attack = runner.atomic_attacks[0]
        assert baseline_attack.atomic_attack_name == "baseline"
        assert baseline_attack.seed_groups == expected_seeds

    def test_empty_list_techniques_expands_defaults_same_as_none(self):
        """Test that [] and None both expand to the default technique set."""
        scenario = ConcreteScenario(name="Test", atomic_attacks_to_return=[MagicMock()])
        technique_class = scenario.technique_class
        default = technique_class.default()

        resolved_none = technique_class.resolve(None, default=default)
        resolved_empty = technique_class.resolve([], default=default)

        assert resolved_none == resolved_empty
        assert len(resolved_none) > 0

    def test_unknown_technique_raises(self):
        """Test that an item outside the technique catalog is rejected instead of dropped."""
        scenario = ConcreteScenario(name="Test")
        technique_class = scenario.technique_class

        with pytest.raises(ValueError, match="unsupported techniques"):
            technique_class.resolve(["not_a_technique"], default=technique_class.default())


@pytest.mark.usefixtures("patch_central_database")
class TestGetDefaultObjectiveScorer:
    """Tests for Scenario._get_default_objective_scorer method."""

    @patch("pyrit.scenario.core.default_objective_scorer.ScorerRegistry")
    def test_returns_registry_scorer_when_tagged(self, mock_registry_cls) -> None:
        """A tagged registry scorer that cannot express the block policy is returned unchanged."""
        from pyrit.score import TrueFalseScorer

        mock_scorer = MagicMock(spec=TrueFalseScorer)
        mock_scorer.__class__ = TrueFalseScorer
        # A scorer with no LLM-backed leaf returns itself rather than a copy.
        mock_scorer.with_scorer_block_policy.return_value = mock_scorer
        mock_scorer.get_chat_target.return_value = None

        mock_entry = MagicMock()
        mock_entry.instance = mock_scorer

        mock_registry = MagicMock()
        mock_registry.instances.get_by_tag.return_value = [mock_entry]
        mock_registry_cls.get_registry_singleton.return_value = mock_registry

        scenario = ConcreteScenario(objective_scorer=None)
        with patch.object(ConcreteScenario, "RAISE_IF_DEFAULT_SCORER_BLOCKS", True):
            result = scenario._objective_scorer_input
        assert result is mock_scorer

    @pytest.mark.parametrize("raise_if_blocks", [True, False])
    @patch("pyrit.scenario.core.scenario.get_default_scorer_target")
    @patch("pyrit.scenario.core.default_objective_scorer.ScorerRegistry")
    def test_registry_scorer_gets_block_policy_without_mutating_shared_instance(
        self, mock_registry_cls, mock_get_scorer_target, raise_if_blocks: bool
    ) -> None:
        """The registry default is a shared instance, so the policy must land on a copy.

        The shape mirrors the registered ``scale_and_refusal`` default: a composite whose
        LLM-backed leaves sit behind a threshold wrapper and an inverter. A policy applied
        only to the composite would never reach them.
        """
        from pyrit.score import (
            FloatScaleThresholdScorer,
            PlagiarismScorer,
            SubStringScorer,
            TrueFalseCompositeScorer,
            TrueFalseInverterScorer,
            TrueFalseScoreAggregator,
        )

        scale_leaf = PlagiarismScorer(reference_text="unused")
        refusal_leaf = SubStringScorer(substring="unused")
        scale_leaf.raise_if_scorer_blocks = not raise_if_blocks
        refusal_leaf.raise_if_scorer_blocks = not raise_if_blocks

        registry_scorer = TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.AND,
            scorers=[
                FloatScaleThresholdScorer(scorer=scale_leaf, threshold=0.5),
                TrueFalseInverterScorer(scorer=refusal_leaf),
            ],
        )

        mock_entry = MagicMock()
        mock_entry.instance = registry_scorer

        mock_registry = MagicMock()
        mock_registry.instances.get_by_tag.return_value = [mock_entry]
        mock_registry_cls.get_registry_singleton.return_value = mock_registry

        scenario = ConcreteScenario(objective_scorer=None)
        with patch.object(ConcreteScenario, "RAISE_IF_DEFAULT_SCORER_BLOCKS", raise_if_blocks):
            result = scenario._objective_scorer_input

        # The policy reached both LLM-backed leaves, not just the composite root.
        scoped_scale = result._scorers[0]._scorer
        scoped_refusal = result._scorers[1]._scorer
        assert scoped_scale.raise_if_scorer_blocks is raise_if_blocks
        assert scoped_refusal.raise_if_scorer_blocks is raise_if_blocks

        # The shared registry instance and its leaves were left untouched.
        assert result is not registry_scorer
        assert scale_leaf.raise_if_scorer_blocks is (not raise_if_blocks)
        assert refusal_leaf.raise_if_scorer_blocks is (not raise_if_blocks)

    @pytest.mark.parametrize("raise_if_blocks", [True, False])
    @patch("pyrit.scenario.core.scenario.get_default_scorer_target")
    @patch("pyrit.scenario.core.default_objective_scorer.ScorerRegistry")
    def test_fallback_scorer_carries_block_policy(
        self, mock_registry_cls, mock_get_scorer_target, raise_if_blocks: bool
    ) -> None:
        """With no registered default, the constructed fallback still honors the policy."""
        mock_registry = MagicMock()
        mock_registry.instances.get_by_tag.return_value = []
        mock_registry_cls.get_registry_singleton.return_value = mock_registry

        scenario = ConcreteScenario(objective_scorer=None)
        with patch.object(ConcreteScenario, "RAISE_IF_DEFAULT_SCORER_BLOCKS", raise_if_blocks):
            result = scenario._objective_scorer_input
        assert result._scorer.raise_if_scorer_blocks is raise_if_blocks

    @patch("pyrit.scenario.core.scenario.get_default_scorer_target")
    @patch("pyrit.scenario.core.default_objective_scorer.ScorerRegistry")
    def test_returns_fallback_when_registry_empty(self, mock_registry_cls, mock_get_scorer_target) -> None:
        """Test fallback to TrueFalseInverterScorer when no tagged scorer exists."""
        from pyrit.score import TrueFalseInverterScorer

        mock_registry = MagicMock()
        mock_registry.instances.get_by_tag.return_value = []
        mock_registry_cls.get_registry_singleton.return_value = mock_registry

        scenario = ConcreteScenario(objective_scorer=None)

        result = scenario._objective_scorer_input
        assert isinstance(result, TrueFalseInverterScorer)


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioBaselineUniformObjectives:
    """ADO 9012 regression: baseline and technique share objectives under max_dataset_size.

    The structural fix collapses to a single seed-group resolution call per scenario
    run. Both the technique atomic attacks and the baseline use the same sampled
    population, so ``random.sample`` runs once and the two groups match.
    """

    async def test_baseline_objectives_match_atomic_attacks_under_max_dataset_size(
        self,
        mock_objective_target,
    ):
        from pyrit.models import SeedGroup, SeedObjective
        from pyrit.scenario import AttackTechnique

        seed_groups = [SeedGroup(seeds=[SeedObjective(value=f"obj{i}")]) for i in range(10)]
        config = DatasetAttackConfiguration(seed_groups=seed_groups, max_total=3)

        class TechniqueScenario(ConcreteScenarioWithTrueFalseScorer):
            async def _build_atomic_attacks_async(self, *, context):
                attacks = []
                if context.include_baseline:
                    attacks.append(
                        build_baseline_atomic_attack(
                            objective_target=context.objective_target,
                            objective_scorer=self._objective_scorer,
                            seed_groups=list(context.seed_groups),
                            memory_labels=context.memory_labels,
                        )
                    )
                attacks.append(
                    AtomicAttack(
                        atomic_attack_name="technique",
                        attack_technique=AttackTechnique(attack=_make_identifiable_mock_attack()),
                        seed_groups=list(context.seed_groups),
                    )
                )
                return attacks

        # A single deterministic resolution: random.sample must be called exactly once,
        # so baseline and technique draw from the same sampled population and share objectives.
        def _sample_first_k(population, k):
            return list(population)[:k]

        with patch(
            "pyrit.scenario.datasets.dataset_configuration.random.sample",
            side_effect=_sample_first_k,
        ) as mock_sample:
            scenario = TechniqueScenario(name="ADO 9012 regression", seed_config=config)
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_techniques": None,
                }
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()

        assert mock_sample.call_count == 1

        baseline, technique = runner.atomic_attacks
        assert baseline.atomic_attack_name == "baseline"
        assert technique.atomic_attack_name == "technique"
        assert set(baseline.objectives) == set(technique.objectives)
        assert len(baseline.objectives) == 3


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioResumeDeterministicUnderMaxDatasetSize:
    """Phase H regression: resume must reconstruct the persisted objective subset.

    ``max_dataset_size`` applies an unseeded ``random.sample`` on every seed
    resolution. Before the fix, resume re-sampled and intersected the persisted
    objective hashes against a *fresh* (divergent) draw, so resume aborted with
    "persisted objective hash(es) are no longer present in the dataset" whenever
    ``max_dataset_size`` was smaller than the dataset. The fix bypasses sampling on
    the resume branch: the full deterministic dataset is resolved and the persisted
    hashes drive selection, reconstructing exactly the first run's objectives.
    """

    class _StrategyScenario(ConcreteScenarioWithTrueFalseScorer):
        async def _build_atomic_attacks_async(self, *, context):
            from pyrit.scenario import AttackTechnique

            attacks = []
            if context.include_baseline:
                attacks.append(
                    build_baseline_atomic_attack(
                        objective_target=context.objective_target,
                        objective_scorer=self._objective_scorer,
                        seed_groups=list(context.seed_groups),
                        memory_labels=context.memory_labels,
                    )
                )
            attacks.append(
                AtomicAttack(
                    atomic_attack_name="strategy",
                    attack_technique=AttackTechnique(attack=_make_identifiable_mock_attack()),
                    seed_groups=list(context.seed_groups),
                )
            )
            return attacks

    class _PerObjectiveScenario(ConcreteScenarioWithTrueFalseScorer):
        async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
            from pyrit.scenario import AttackTechnique

            attacks: list[AtomicAttack] = []
            if context.include_baseline:
                attacks.append(
                    build_baseline_atomic_attack(
                        objective_target=context.objective_target,
                        objective_scorer=self._objective_scorer,
                        seed_groups=list(context.seed_groups),
                        memory_labels=context.memory_labels,
                    )
                )
            attacks.extend(
                AtomicAttack(
                    atomic_attack_name=f"strategy-{index}",
                    attack_technique=AttackTechnique(attack=_make_identifiable_mock_attack()),
                    seed_groups=[seed_group],
                )
                for index, seed_group in enumerate(context.seed_groups)
            )
            return attacks

    class _ConfiguredScenario(DatasetConfigurationScenario, _StrategyScenario):
        """Reads its datasets with a ``DatasetAttackConfiguration``."""

    def _make_config(self):
        from pyrit.models import SeedGroup, SeedObjective

        seed_groups = [SeedGroup(seeds=[SeedObjective(value=f"obj{i}")]) for i in range(10)]
        return DatasetAttackConfiguration(seed_groups=seed_groups, max_total=3)

    @pytest.mark.parametrize("resume_state", ["valid", "missing-id", "missing-dataset", "incompatible", "refreshed"])
    @pytest.mark.parametrize("configured_provider", [False, True], ids=["registered", "configured"])
    async def test_named_source_preparation_and_resume(
        self, *, mock_objective_target: PromptTarget, resume_state: str, configured_provider: bool
    ) -> None:
        provider = MagicMock(spec=SeedDatasetProvider)
        provider.dataset_name = "fixture"
        provider.fetch_dataset_async.return_value = SeedDataset(
            dataset_name="fixture",
            seeds=[SeedObjective(value=f"fixture-{index}", dataset_name="fixture") for index in range(10)],
        )
        config = DatasetAttackConfiguration(
            sources=[DatasetSource(name="fixture", max_size=3, provider=provider if configured_provider else None)],
        )
        scenario = self._ConfiguredScenario(name="Named sources", default_dataset_config=config)
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        # The estimate sizes the run from configured limits and reads no datasets.
        with (
            patch.object(
                scenario._memory,
                "get_seed_dataset_names_async",
                side_effect=AssertionError("Estimates must not read dataset presence"),
            ),
            patch.object(
                DatasetAttackConfiguration,
                "_resolve_attack_groups_async",
                side_effect=AssertionError("Estimates must not read the selection"),
            ),
        ):
            scenario.get_run_size_estimate()
        provider.fetch_dataset_async.assert_not_awaited()
        with (
            patch(
                "pyrit.scenario.datasets.scenario_datasets.load_datasets_async", wraps=load_datasets_async
            ) as prepare,
            patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value={"fixture": provider}),
        ):
            await scenario.load_datasets_async()
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
        prepare.assert_awaited_once()
        provider.fetch_dataset_async.assert_awaited_once()
        baseline, strategy = runner.atomic_attacks
        assert baseline.seed_groups == strategy.seed_groups
        assert len(strategy.seed_groups) == 3
        original_plan = _run_plan(runner)
        provider.fetch_dataset_async.reset_mock()

        if resume_state == "missing-dataset":
            await scenario._memory.remove_seeds_from_memory_async(dataset_name="fixture")
        elif resume_state == "refreshed":
            await scenario._memory.replace_seeds_for_dataset_async(
                dataset_name="fixture",
                seeds=[SeedObjective(value="Replacement objective", dataset_name="fixture")],
                added_by="test",
            )
        result_id = (
            "00000000-0000-0000-0000-000000000000" if resume_state == "missing-id" else runner.scenario_result_id
        )
        resumed = self._ConfiguredScenario(
            name="Named sources",
            default_dataset_config=config,
            version=2 if resume_state == "incompatible" else 1,
        )
        resumed.set_params_from_args(args={"objective_target": mock_objective_target})
        resumed_runner = ScenarioRunner(resumed, scenario_result_id=result_id)
        with (
            patch(
                "pyrit.scenario.datasets.scenario_datasets.load_datasets_async",
                side_effect=AssertionError("Resume must not prepare"),
            ) as prepare,
            patch.object(
                SeedDatasetProvider, "get_providers_by_name_async", side_effect=AssertionError("No lookup")
            ) as lookup,
            patch(
                "pyrit.scenario.datasets.dataset_configuration.random.sample",
                side_effect=AssertionError("No resampling"),
            ) as sample,
        ):
            if resume_state in ("valid", "missing-dataset", "refreshed"):
                # Resume rebuilds the stored population, so deleting or refreshing the dataset doesn't matter.
                await resumed_runner.prepare_async()
                assert _run_plan(resumed_runner) == original_plan
            else:
                with pytest.raises(ValueError):
                    await resumed_runner.prepare_async()
        prepare.assert_not_awaited()
        provider.fetch_dataset_async.assert_not_awaited()
        lookup.assert_not_awaited()
        sample.assert_not_called()

    class _OverridingScenario(_ConfiguredScenario):
        async def _build_seed_groups_async(self, *, apply_sampling: bool):
            return await self._dataset_config.get_attack_groups_by_dataset_async(apply_sampling=apply_sampling)

    async def _plan_then_delete_dataset_async(
        self, *, scenario_class: type[Scenario], mock_objective_target: PromptTarget
    ) -> tuple[ScenarioRunner, ScenarioRunner]:
        """Plan a run over the ``owned`` dataset, delete that dataset, and return the run and its resume."""
        memory = CentralMemory.get_memory_instance()
        await memory.add_seeds_to_memory_async(
            seeds=[SeedObjective(value=f"objective-{index}", dataset_name="owned") for index in range(2)],
            added_by="test",
        )
        config = DatasetAttackConfiguration(sources=[DatasetSource(name="owned")])
        original = scenario_class(name="Overriding", default_dataset_config=config)
        original.set_params_from_args(args={"objective_target": mock_objective_target})
        original_runner = ScenarioRunner(original)
        await original_runner.prepare_async()
        await memory.remove_seeds_from_memory_async(dataset_name="owned")
        resumed = scenario_class(name="Overriding", default_dataset_config=config)
        resumed.set_params_from_args(args={"objective_target": mock_objective_target})
        return original_runner, ScenarioRunner(resumed, scenario_result_id=original_runner.scenario_result_id)

    async def test_overriding_resolution_is_not_rerun_on_resume(self, mock_objective_target) -> None:
        # An override that only selects seeds sets no state, so the deleted dataset doesn't matter.
        original, resumed = await self._plan_then_delete_dataset_async(
            scenario_class=self._OverridingScenario, mock_objective_target=mock_objective_target
        )
        await resumed.prepare_async()
        assert _run_plan(resumed) == _run_plan(original)

    async def test_run_state_hook_gets_stored_groups_and_names_deleted_datasets(self, mock_objective_target) -> None:
        received: list[dict[str, list[AttackSeedGroup]]] = []

        class _StatefulScenario(self._OverridingScenario):  # ty: ignore[unsupported-base]
            async def _build_atomic_attacks_async(self, *, context):
                received.append(context.seed_groups_by_dataset)
                await self._build_seed_groups_async(apply_sampling=False)
                return await super()._build_atomic_attacks_async(context=context)

        _, resumed = await self._plan_then_delete_dataset_async(
            scenario_class=_StatefulScenario, mock_objective_target=mock_objective_target
        )
        # The new run set its state up from the population it planned.
        assert len(received) == 1
        with pytest.raises(
            ValueError, match=r"dataset 'owned', which this run read when it was planned, is no longer in memory"
        ) as error:
            await resumed.prepare_async()
        assert isinstance(error.value.__cause__, MissingDatasetError)
        assert [sorted(group.objective.value for group in groups) for groups in received[1].values()] == [
            ["objective-0", "objective-1"]
        ]

    @pytest.mark.parametrize("configuration_changed", [True, False])
    async def test_resume_reports_an_unlisted_missing_dataset_by_whether_the_configuration_changed(
        self, mock_objective_target, configuration_changed: bool
    ) -> None:
        missing = MissingDatasetError("no seeds", dataset_name="unlisted")

        class _UnlistedScenario(self._OverridingScenario):  # ty: ignore[unsupported-base]
            async def _build_atomic_attacks_async(self, *, context):
                # Only the resumed run finds the dataset gone.
                if context.stored_run_plan is not None:
                    raise missing
                return await super()._build_atomic_attacks_async(context=context)

        original, resumed = await self._plan_then_delete_dataset_async(
            scenario_class=_UnlistedScenario, mock_objective_target=mock_objective_target
        )
        if configuration_changed:
            # A new version changes the stored identity, so the unlisted dataset comes from the new configuration.
            changed = _UnlistedScenario(
                name="Overriding", default_dataset_config=original.scenario._dataset_config, version=2
            )
            changed.set_params_from_args(args={"objective_target": mock_objective_target})
            resumed = ScenarioRunner(changed, scenario_result_id=original.scenario_result_id)
            expected = "does not match the current '_UnlistedScenario' configuration"
        else:
            # Unchanged configuration: the scenario read a dataset it doesn't list, and it is gone now.
            expected = "dataset 'unlisted', which this run read when it was planned, is no longer in memory"
        with pytest.raises(ValueError, match=expected) as error:
            await resumed.prepare_async()
        assert error.value.__context__ is missing

    async def test_resume_reraises_other_dataset_errors_unchanged(self, mock_objective_target) -> None:
        invalid = DatasetConstraintError("templates are invalid")

        class _InvalidScenario(self._OverridingScenario):  # ty: ignore[unsupported-base]
            async def _build_atomic_attacks_async(self, *, context):
                # Only the resumed run finds the templates invalid.
                if context.stored_run_plan is not None:
                    raise invalid
                return await super()._build_atomic_attacks_async(context=context)

        _, resumed = await self._plan_then_delete_dataset_async(
            scenario_class=_InvalidScenario, mock_objective_target=mock_objective_target
        )
        with pytest.raises(DatasetConstraintError) as error:
            await resumed.prepare_async()
        assert error.value is invalid

    async def test_resume_reconstructs_persisted_subset_without_resampling(self, mock_objective_target):
        config = self._make_config()

        def _sample_first_k(population, k):
            return list(population)[:k]

        # First run: deterministic "first 3" sample persists obj0/obj1/obj2.
        with patch(
            "pyrit.scenario.datasets.dataset_configuration.random.sample",
            side_effect=_sample_first_k,
        ):
            scenario = self._StrategyScenario(name="Phase H resume", seed_config=config)
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_strategies": None,
                }
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()

        original_id = runner.scenario_result_id
        assert original_id is not None
        original_header = await scenario._memory.get_scenario_result_header_async(scenario_result_id=original_id)
        assert original_header is not None
        original_plan = original_header.metadata[SCENARIO_RUN_PLAN_METADATA_KEY]
        _, first_strategy = runner.atomic_attacks
        persisted_objectives = set(first_strategy.objectives)
        assert persisted_objectives == {"obj0", "obj1", "obj2"}

        # Resume: a *divergent* sample (last 3) would have broken the pre-fix intersection.
        # With the fix, resume never samples, so this side_effect must go uncalled.
        def _sample_last_k(population, k):
            return list(population)[-k:]

        with patch(
            "pyrit.scenario.datasets.dataset_configuration.random.sample",
            side_effect=_sample_last_k,
        ) as resume_sample_mock:
            resumed = self._StrategyScenario(
                name="Phase H resume",
                seed_config=self._make_config(),
            )
            resumed.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_strategies": None,
                }
            )
            resumed_runner = ScenarioRunner(resumed, scenario_result_id=original_id)
            # Must not raise "persisted objective hash(es) are no longer present in the dataset".
            await resumed_runner.prepare_async()

        # Sampling is bypassed on resume — the full dataset is resolved deterministically.
        assert resume_sample_mock.call_count == 0
        assert resumed_runner.scenario_result_id == original_id

        baseline, strategy = resumed_runner.atomic_attacks
        assert baseline.atomic_attack_name == "baseline"
        assert strategy.atomic_attack_name == "strategy"
        # Exactly the originally-persisted subset, not the divergent "last 3" draw.
        assert set(strategy.objectives) == persisted_objectives
        assert set(baseline.objectives) == persisted_objectives
        resumed_header = await resumed._memory.get_scenario_result_header_async(scenario_result_id=original_id)
        assert resumed_header is not None
        assert resumed_header.metadata[SCENARIO_RUN_PLAN_METADATA_KEY] == original_plan

    async def test_resume_runs_planned_companion_seed_after_it_changes(self, mock_objective_target):
        objective = "unchanged objective"
        original_seed_group = AttackSeedGroup(
            seeds=[SeedObjective(value=objective), SeedPrompt(value="original context")]
        )
        scenario = self._StrategyScenario(
            name="Changed seed-group resume",
            technique_class=_build_technique_class(),
            seed_config=DatasetAttackConfiguration(seed_groups=[original_seed_group]),
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "include_baseline": False,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        scenario_result_id = runner.scenario_result_id
        assert scenario_result_id is not None
        header = await scenario._memory.get_scenario_result_header_async(scenario_result_id=scenario_result_id)
        assert header is not None
        persisted_plan = header.metadata[SCENARIO_RUN_PLAN_METADATA_KEY]
        assert persisted_plan["atomic_groups"][0]["seed_group_ids"] == [original_seed_group.logical_id]

        changed_seed_group = AttackSeedGroup(
            seeds=[SeedObjective(value=objective), SeedPrompt(value="changed context")]
        )
        assert changed_seed_group.logical_id != original_seed_group.logical_id
        resumed = self._StrategyScenario(
            name="Changed seed-group resume",
            technique_class=_build_technique_class(),
            seed_config=DatasetAttackConfiguration(seed_groups=[changed_seed_group]),
        )
        resumed.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "include_baseline": False,
            }
        )
        resumed_runner = ScenarioRunner(resumed, scenario_result_id=scenario_result_id)

        await resumed_runner.prepare_async()
        assert [attack.seed_groups for attack in resumed_runner.atomic_attacks] == [[original_seed_group]]

    @pytest.mark.parametrize("removed", ["marker", "plan"])
    async def test_resume_refuses_run_without_stored_planned_seeds(self, mock_objective_target, removed: str):
        config = self._make_config()
        with patch(
            "pyrit.scenario.datasets.dataset_configuration.random.sample",
            side_effect=lambda population, k: list(population)[:k],
        ):
            scenario = self._StrategyScenario(name="Legacy resume", seed_config=config)
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_strategies": None,
                }
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()

        scenario_result_id = runner.scenario_result_id
        assert scenario_result_id is not None
        header = await scenario._memory.get_scenario_result_header_async(scenario_result_id=scenario_result_id)
        assert header is not None
        legacy_metadata = dict(header.metadata)
        if removed == "marker":
            legacy_plan = dict(legacy_metadata[SCENARIO_RUN_PLAN_METADATA_KEY])
            assert legacy_plan.pop("stores_seed_groups") is True
            legacy_metadata[SCENARIO_RUN_PLAN_METADATA_KEY] = legacy_plan
        else:
            legacy_metadata.pop(SCENARIO_RUN_PLAN_METADATA_KEY)
        await scenario._memory.update_scenario_metadata_async(
            scenario_result_id=scenario_result_id, metadata=legacy_metadata
        )

        resumed = self._StrategyScenario(
            name="Legacy resume",
            seed_config=self._make_config(),
        )
        resumed.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_strategies": None,
            }
        )
        resumed_runner = ScenarioRunner(resumed, scenario_result_id=scenario_result_id)
        with pytest.raises(ValueError, match="created by an older PyRIT version"):
            await resumed_runner.prepare_async()

    @pytest.mark.parametrize("change", ["missing", "unplanned"])
    async def test_resume_refuses_an_atomic_group_that_builds_other_seed_groups(
        self, mock_objective_target, change: str
    ) -> None:
        def make(scenario_result_id: str | None = None) -> ScenarioRunner:
            scenario = self._StrategyScenario(
                name="Rebuilt groups",
                seed_config=self._make_config(),
            )
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_strategies": None,
                }
            )
            return ScenarioRunner(scenario, scenario_result_id=scenario_result_id)

        original_runner = make()
        await original_runner.prepare_async()
        resumed_runner = make(scenario_result_id=original_runner.scenario_result_id)
        build = resumed_runner.scenario._build_atomic_attacks_async

        async def build_other_groups(*, context: ScenarioContext) -> list[AtomicAttack]:
            *baseline, strategy = await build(context=context)
            planned = list(strategy.seed_groups)
            unplanned = AttackSeedGroup(seeds=[SeedObjective(value="unplanned objective")])
            groups = planned[1:] if change == "missing" else [*planned, unplanned]
            rebuilt = AtomicAttack(
                atomic_attack_name=strategy.atomic_attack_name,
                attack_technique=strategy.attack_technique,
                seed_groups=groups,
            )
            return [*baseline, rebuilt]

        with (
            patch.object(resumed_runner.scenario, "_build_atomic_attacks_async", side_effect=build_other_groups),
            pytest.raises(ValueError, match="'strategy' no longer builds the seed groups it planned") as error,
        ):
            await resumed_runner.prepare_async()
        assert "re-import" not in str(error.value)

    async def test_resume_discards_per_objective_attacks_outside_persisted_subset(self, mock_objective_target):
        def _sample_first_k(population, k):
            return list(population)[:k]

        with patch(
            "pyrit.scenario.datasets.dataset_configuration.random.sample",
            side_effect=_sample_first_k,
        ):
            scenario = self._PerObjectiveScenario(name="Per-objective resume", seed_config=self._make_config())
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_strategies": None,
                }
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()

        original_id = runner.scenario_result_id
        assert original_id is not None

        resumed = self._PerObjectiveScenario(
            name="Per-objective resume",
            seed_config=self._make_config(),
        )
        resumed.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_strategies": None,
            }
        )
        resumed_runner = ScenarioRunner(resumed, scenario_result_id=original_id)
        await resumed_runner.prepare_async()

        assert len(resumed_runner.atomic_attacks) == 4
        assert all(atomic_attack.seed_groups for atomic_attack in resumed_runner.atomic_attacks)

    async def test_fresh_run_still_samples(self, mock_objective_target):
        """The resume bypass must not disable sampling for a normal (non-resume) run."""
        config = self._make_config()

        def _sample_first_k(population, k):
            return list(population)[:k]

        with patch(
            "pyrit.scenario.datasets.dataset_configuration.random.sample",
            side_effect=_sample_first_k,
        ) as sample_mock:
            scenario = self._StrategyScenario(name="Phase H fresh", seed_config=config)
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_strategies": None,
                }
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()

        assert sample_mock.call_count == 1
        _, strategy = runner.atomic_attacks
        assert len(strategy.objectives) == 3


@pytest.mark.usefixtures("patch_central_database")
class TestValidateStoredScenario:
    """Tests for _require_same_scenario."""

    def _require_same_scenario(self, scenario, *, stored_result, current_identifier) -> None:
        with patch("pyrit.scenario.run.scenario_identity._build_scenario_identifier", return_value=current_identifier):
            _require_same_scenario(scenario, stored_result=stored_result)

    def _make_scenario(self, *, name: str = "TestScenario", version: int = 1) -> ConcreteScenario:
        scenario = ConcreteScenario(name=name, version=version)
        scenario.params = {}
        return scenario

    def test_passes_when_name_and_version_match(self):
        """Valid match (identical eval hash) does not raise."""
        scenario = self._make_scenario(name="TestScenario", version=2)

        current = make_scenario_identifier(scenario_name="ConcreteScenario", version=2)
        stored_result = make_scenario_result(
            scenario_name="ConcreteScenario", scenario_version=2, scenario_run_state="CREATED", attack_results={}
        )

        # Should not raise
        self._require_same_scenario(scenario, stored_result=stored_result, current_identifier=current)

    def test_raises_when_name_mismatches(self):
        """Mismatched name raises ValueError."""
        scenario = self._make_scenario(name="TestScenario", version=1)

        current = make_scenario_identifier(scenario_name="ConcreteScenario", version=1)
        stored_result = make_scenario_result(scenario_name="DifferentScenario", scenario_version=1, attack_results={})

        with pytest.raises(ValueError, match="does not match the current"):
            self._require_same_scenario(scenario, stored_result=stored_result, current_identifier=current)

    def test_raises_when_version_mismatches(self):
        """Mismatched version changes the eval hash and raises ValueError."""
        scenario = self._make_scenario(name="TestScenario", version=2)

        current = make_scenario_identifier(scenario_name="ConcreteScenario", version=2)
        stored_result = make_scenario_result(scenario_name="ConcreteScenario", scenario_version=99, attack_results={})

        with pytest.raises(ValueError, match="does not match the current"):
            self._require_same_scenario(scenario, stored_result=stored_result, current_identifier=current)


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioResumption:
    """Tests for scenario resumption logic in initialize_async."""

    @pytest.mark.parametrize("aggregator", [TrueFalseScoreAggregator.OR, TrueFalseScoreAggregator.AND])
    @pytest.mark.parametrize("replacement_substrings", [["b", "a"], ["a", "c"], ["a", "b", "b"]])
    async def test_resume_with_composite_scorer_async(
        self,
        mock_objective_target: PromptTarget,
        aggregator: TrueFalseAggregatorFunc,
        replacement_substrings: list[str],
    ) -> None:
        scorer = TrueFalseCompositeScorer(
            aggregator=aggregator, scorers=[SubStringScorer(substring=value) for value in ("a", "b")]
        )
        dataset_config = MagicMock(spec=DatasetAttackConfiguration)
        dataset_config.with_overrides.return_value = dataset_config
        dataset_config.sources = ()
        dataset_config.max_total = "all"
        dataset_config.get_attack_groups_by_dataset_async.return_value = {
            "default": [AttackSeedGroup(seeds=[SeedObjective(value="test objective")])]
        }
        args = {"objective_target": mock_objective_target}
        original = ConcreteScenarioWithTrueFalseScorer(
            name="Composite resume", seed_config=dataset_config, objective_scorer=scorer
        )
        original.set_params_from_args(args=args)
        original_runner = ScenarioRunner(original)
        await original_runner.prepare_async()
        assert len(original_runner.atomic_attacks) == 1
        original_id = original_runner.scenario_result_id
        header = await original._memory.get_scenario_result_header_async(scenario_result_id=original_id)
        assert header is not None
        stored_plan = header.metadata[SCENARIO_RUN_PLAN_METADATA_KEY]

        replacement = TrueFalseCompositeScorer(
            aggregator=aggregator,
            scorers=[SubStringScorer(substring=value) for value in replacement_substrings],
        )
        resumed = ConcreteScenarioWithTrueFalseScorer(
            name="Composite resume",
            seed_config=dataset_config,
            objective_scorer=replacement,
        )
        resumed.set_params_from_args(args=args)
        resumed_runner = ScenarioRunner(resumed, scenario_result_id=original_id)
        if replacement_substrings != ["b", "a"]:
            with pytest.raises(ValueError, match="saved scenario dependencies changed: objective_scorer"):
                await resumed_runner.prepare_async()
            return

        await resumed_runner.prepare_async()
        assert resumed_runner.scenario_result_id == original_id
        assert resumed_runner.atomic_attacks[0].objectives == ["test objective"]
        resumed_header = await resumed._memory.get_scenario_result_header_async(scenario_result_id=original_id)
        assert resumed_header is not None
        assert resumed_header.metadata[SCENARIO_RUN_PLAN_METADATA_KEY] == stored_plan

    async def test_resume_succeeds_when_stored_result_matches(self, mock_objective_target, mock_atomic_attacks):
        """When scenario_result_id finds a matching result, no new result is created."""
        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )

        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        # Capture the created scenario_result_id
        original_id = runner.scenario_result_id
        assert original_id is not None

        # Now create a second scenario that reuses the same result id
        scenario2 = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )

        scenario2.set_params_from_args(args={"objective_target": mock_objective_target})
        runner2 = ScenarioRunner(scenario2, scenario_result_id=original_id)
        await runner2.prepare_async()

        # Should reuse the same ID (no new creation)
        assert runner2.scenario_result_id == original_id

    async def test_resume_raises_when_id_not_found(self, mock_objective_target, mock_atomic_attacks):
        """When scenario_result_id doesn't exist in memory, ValueError is raised."""
        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario, scenario_result_id="nonexistent-id")

        with pytest.raises(ValueError, match="not found in memory"):
            await runner.prepare_async()


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioParallelExecution:
    """Tests for parallel atomic-attack execution sharing a single max_concurrency budget."""

    async def test_atomic_attacks_share_one_executor(
        self, mock_atomic_attacks, sample_attack_results, mock_objective_target
    ):
        """All atomic attacks in parallel mode receive the same shared AttackExecutor instance."""
        from pyrit.executor.attack import AttackExecutor

        for i, run in enumerate(mock_atomic_attacks):
            run.run_async = create_mock_run_async([sample_attack_results[i]], atomic_attack=run)

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 4,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        await runner.run_async()

        # Each atomic attack got an executor kwarg, and it's the SAME AttackExecutor instance,
        # sized to max_concurrency=4.
        executors_seen = []
        for run in mock_atomic_attacks:
            assert run.run_async.call_count == 1
            kwargs = run.run_async.call_args.kwargs
            assert kwargs["return_partial_on_failure"] is True
            assert isinstance(kwargs["executor"], AttackExecutor)
            executors_seen.append(kwargs["executor"])
        assert executors_seen[0] is executors_seen[1] is executors_seen[2]
        assert executors_seen[0]._max_concurrency == 4

    async def test_shared_executor_bounds_global_concurrency(
        self, mock_atomic_attacks, sample_attack_results, mock_objective_target
    ):
        """Total in-flight objectives across all atomic attacks never exceeds max_concurrency.

        Simulates each atomic attack 'using' the executor's internal semaphore for two
        objectives. With max_concurrency=2 and 3 atomic attacks (= 6 objectives total),
        peak in-flight objective count must stay <= 2 even though all three atomic
        attacks are launched.
        """
        peak = [0]
        in_flight = [0]
        lock = asyncio.Lock()

        def make_run_async(idx):
            async def run_async(*, executor, **kwargs):
                # Simulate two objectives per atomic attack, each acquiring the shared
                # executor's semaphore. Use the public-ish accessor so the executor can
                # rebind the semaphore to the currently running event loop on demand.
                semaphore = executor._get_semaphore()
                for _ in range(2):
                    async with semaphore:
                        async with lock:
                            in_flight[0] += 1
                            peak[0] = max(peak[0], in_flight[0])
                        # Yield so other tasks contending for the semaphore can enter.
                        await asyncio.sleep(0)
                        async with lock:
                            in_flight[0] -= 1
                _stamp_scenario_linkage(
                    attack_results=[sample_attack_results[idx]],
                    atomic_attack=mock_atomic_attacks[idx],
                )
                (await save_attack_results_to_memory_async([sample_attack_results[idx]]))
                return AttackExecutorResult(
                    completed_results=[sample_attack_results[idx]],
                    incomplete_objectives=[],
                )

            return AsyncMock(side_effect=run_async)

        for i, run in enumerate(mock_atomic_attacks):
            run.run_async = make_run_async(i)

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 2,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        await runner.run_async()

        assert peak[0] <= 2, f"shared executor budget violated: peak in-flight was {peak[0]}"
        assert peak[0] == 2, f"expected to saturate budget of 2, peaked at {peak[0]}"

    async def test_atomic_attacks_run_concurrently(
        self, mock_atomic_attacks, sample_attack_results, mock_objective_target
    ):
        """When max_concurrency permits, multiple atomic attacks are in-flight simultaneously."""
        started = asyncio.Event()
        in_flight = 0
        max_in_flight = 0
        lock = asyncio.Lock()

        def make_run_async(idx):
            async def run_async(*args, **kwargs):
                nonlocal in_flight, max_in_flight
                async with lock:
                    in_flight += 1
                    max_in_flight = max(max_in_flight, in_flight)
                if in_flight >= 3:
                    started.set()
                try:
                    await asyncio.wait_for(started.wait(), timeout=TEST_WATCHDOG_SECONDS)
                finally:
                    async with lock:
                        in_flight -= 1
                _stamp_scenario_linkage(
                    attack_results=[sample_attack_results[idx]],
                    atomic_attack=mock_atomic_attacks[idx],
                )
                (await save_attack_results_to_memory_async([sample_attack_results[idx]]))
                return AttackExecutorResult(
                    completed_results=[sample_attack_results[idx]],
                    incomplete_objectives=[],
                )

            return AsyncMock(side_effect=run_async)

        for i, run in enumerate(mock_atomic_attacks):
            run.run_async = make_run_async(i)

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 6,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        result = await runner.run_async()

        assert max_in_flight == 3, f"expected all 3 atomic attacks in flight, peaked at {max_in_flight}"
        assert len(result.attack_results) == 3

    async def test_failure_lets_inflight_siblings_finish_but_skips_queued(
        self, mock_atomic_attacks, sample_attack_results, mock_objective_target
    ):
        """In-flight siblings finish so partial work persists; queued siblings don't start.

        Uses max_concurrency=2 with 3 atomic attacks so the third is unambiguously queued
        rather than already-started. attack[0] takes a slot and sleeps; attack[1] takes
        the second slot and fails. attack[2] is queued behind them — once attack[1]'s
        worker observes the failure and stops pulling, attack[2] must never start.
        """
        started_calls: list[str] = []
        completed_calls: list[str] = []
        bad_started = asyncio.Event()

        async def ok_run(idx, name):
            started_calls.append(name)
            # Wait for the bad task to fail before this one completes, so the
            # failure is observed mid-flight (no wall-clock dependency).
            await bad_started.wait()
            completed_calls.append(name)
            _stamp_scenario_linkage(
                attack_results=[sample_attack_results[idx]],
                atomic_attack=mock_atomic_attacks[idx],
            )
            (await save_attack_results_to_memory_async([sample_attack_results[idx]]))
            return AttackExecutorResult(completed_results=[sample_attack_results[idx]], incomplete_objectives=[])

        async def bad_run(*args, **kwargs):
            started_calls.append("attack_run_2")
            bad_started.set()
            raise RuntimeError("boom")

        async def side_run_0(*a, **k):
            return await ok_run(0, "attack_run_1")

        async def side_run_2(*a, **k):
            return await ok_run(2, "attack_run_3")

        mock_atomic_attacks[0].run_async = AsyncMock(side_effect=side_run_0)
        mock_atomic_attacks[1].run_async = AsyncMock(side_effect=bad_run)
        mock_atomic_attacks[2].run_async = AsyncMock(side_effect=side_run_2)

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 2,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        with pytest.raises(RuntimeError, match="boom"):
            await runner.run_async()

        # attack[0] was in-flight when attack[1] failed and must complete cleanly.
        assert "attack_run_1" in completed_calls
        # attack[2] was queued behind the failed one and must never have started.
        assert "attack_run_3" not in started_calls
        assert "attack_run_3" not in completed_calls
        # Sanity check: the failure actually happened.
        assert bad_started.is_set()

    async def test_child_cancellation_stops_queue_before_ready_sibling_finishes(
        self, mock_atomic_attacks, sample_attack_results, mock_objective_target
    ):
        sibling_started = asyncio.Event()
        release_sibling = asyncio.Event()

        async def cancelled_run_async(**_kwargs):
            await sibling_started.wait()
            release_sibling.set()
            raise asyncio.CancelledError("atomic attack cancelled")

        async def sibling_run_async(**_kwargs):
            sibling_started.set()
            await release_sibling.wait()
            return AttackExecutorResult(completed_results=[sample_attack_results[1]], incomplete_objectives=[])

        mock_atomic_attacks[0].run_async = AsyncMock(side_effect=cancelled_run_async)
        mock_atomic_attacks[1].run_async = AsyncMock(side_effect=sibling_run_async)
        mock_atomic_attacks[2].run_async = create_mock_run_async(
            [sample_attack_results[2]], atomic_attack=mock_atomic_attacks[2]
        )
        scenario = ConcreteScenario(
            name="Child Cancellation Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(args={"objective_target": mock_objective_target, "max_concurrency": 2})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        with pytest.raises(asyncio.CancelledError, match="atomic attack cancelled"):
            await asyncio.wait_for(runner.run_async(), timeout=TEST_WATCHDOG_SECONDS)

        mock_atomic_attacks[2].run_async.assert_not_called()
        assert not runner.active_atomic_group_ids

    async def test_multiple_inflight_failures_are_grouped_into_exception_group(
        self, mock_atomic_attacks, sample_attack_results, mock_objective_target
    ):
        """When multiple in-flight atomic attacks fail, all failures are surfaced via ExceptionGroup."""

        # All three workers fail concurrently, so all three are in-flight when failure is
        # observed (no queueing) and every failure should propagate.
        def make_fail_run(name: str):
            async def _run(*args, **kwargs):
                # Yield so all three workers are in-flight before any fails.
                await asyncio.sleep(0)
                raise RuntimeError(f"{name} boom")

            return AsyncMock(side_effect=_run)

        mock_atomic_attacks[0].run_async = make_fail_run("a")
        mock_atomic_attacks[1].run_async = make_fail_run("b")
        mock_atomic_attacks[2].run_async = make_fail_run("c")

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 3,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        with pytest.raises(ExceptionGroup) as exc_info:
            await runner.run_async()

        # All three failures must be present in the group.
        messages = sorted(str(e) for e in exc_info.value.exceptions)
        assert messages == ["a boom", "b boom", "c boom"]
        assert all(isinstance(e, RuntimeError) for e in exc_info.value.exceptions)
        assert sorted(error.__notes__ for error in exc_info.value.exceptions) == [
            ["Failed atomic attack 'attack_run_1' in scenario 'Test Scenario'."],
            ["Failed atomic attack 'attack_run_2' in scenario 'Test Scenario'."],
            ["Failed atomic attack 'attack_run_3' in scenario 'Test Scenario'."],
        ]

    async def test_single_failure_is_raised_directly_not_wrapped(
        self, mock_atomic_attacks, sample_attack_results, mock_objective_target
    ):
        """A lone failure is re-raised as-is (no ExceptionGroup wrapping for the common case)."""
        for i in [0, 2]:
            mock_atomic_attacks[i].run_async = create_mock_run_async(
                [sample_attack_results[i]], atomic_attack=mock_atomic_attacks[i]
            )

        failure = RuntimeError("solo boom")

        async def bad_run(*a, **k):
            raise failure

        mock_atomic_attacks[1].run_async = AsyncMock(side_effect=bad_run)

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 3,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        # Bare RuntimeError, not ExceptionGroup, with the original exception identity.
        with pytest.raises(RuntimeError, match="solo boom") as exc_info:
            await runner.run_async()

        assert exc_info.value is failure
        assert exc_info.value.__notes__ == ["Failed atomic attack 'attack_run_2' in scenario 'Test Scenario'."]

    async def test_max_concurrency_one_serializes_via_single_worker(
        self, mock_atomic_attacks, sample_attack_results, mock_objective_target
    ):
        """max_concurrency=1 reduces the worker pool to one worker; attacks still get the shared executor."""
        for i, run in enumerate(mock_atomic_attacks):
            run.run_async = create_mock_run_async([sample_attack_results[i]], atomic_attack=run)

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 1,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        await runner.run_async()

        for run in mock_atomic_attacks:
            run.run_async.assert_called_once_with(executor=ANY, return_partial_on_failure=True, operation_id=None)

    async def test_concurrent_run_async_rejects_second_execution_before_target_work(
        self, sqlite_instance: MemoryInterface, mock_objective_target
    ):
        """Two concurrent run_async calls on the same initialized scenario reject the second before target work."""
        ScenarioRunner._clear_active_runs()
        attacks, sample_results = _make_mock_atomic_attacks(count=6)

        target_calls = 0
        in_flight = 0
        peak_concurrency = 0
        target_lock = asyncio.Lock()

        def make_run_async(idx):
            async def run_async(*, executor, **kwargs):
                nonlocal target_calls, in_flight, peak_concurrency
                semaphore = executor._get_semaphore()
                async with semaphore:
                    async with target_lock:
                        target_calls += 1
                        in_flight += 1
                        peak_concurrency = max(peak_concurrency, in_flight)
                    await asyncio.sleep(0.01)
                    async with target_lock:
                        in_flight -= 1

                _stamp_scenario_linkage(
                    attack_results=[sample_results[idx]],
                    atomic_attack=attacks[idx],
                )
                await save_attack_results_to_memory_async([sample_results[idx]])
                return AttackExecutorResult(
                    completed_results=[sample_results[idx]],
                    incomplete_objectives=[],
                )

            return AsyncMock(side_effect=run_async)

        for i, attack in enumerate(attacks):
            attack.run_async = make_run_async(i)

        scenario = ConcreteScenario(
            name="Test Concurrent Scenario",
            atomic_attacks_to_return=attacks,
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 2,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        run_id = runner.scenario_result_id

        # Invoke two concurrent run_async calls on the same initialized scenario instance
        results = await asyncio.gather(runner.run_async(), runner.run_async(), return_exceptions=True)

        succeeded = [r for r in results if isinstance(r, ScenarioResult)]
        rejected = [r for r in results if isinstance(r, ScenarioRunInProgressException)]

        assert len(succeeded) == 1, f"Expected 1 succeeded run, got {len(succeeded)}"
        assert len(rejected) == 1, f"Expected 1 rejected run, got {len(rejected)}"
        assert isinstance(rejected[0], RuntimeError)
        assert rejected[0].status_code == 409
        assert f"execution is already in progress for run '{run_id}'" in str(rejected[0])

        # Exact expected metrics from Issue #3748:
        assert peak_concurrency <= 2, f"Peak concurrency {peak_concurrency} exceeded max_concurrency 2"
        assert target_calls == 6, f"Expected exactly 6 target calls, got {target_calls}"
        assert len(succeeded[0].attack_results) == 6

        # Check SQLite persistence
        db_results = await sqlite_instance.get_attack_results_async(result_selection=AttackResultSelection.ALL_RESULTS)
        assert len(db_results) == 6, f"Expected 6 persisted attack results, got {len(db_results)}"

        db_scenarios = await sqlite_instance.get_scenario_results_async(scenario_result_ids=[run_id])
        assert len(db_scenarios) == 1
        assert db_scenarios[0].number_tries == 1
        assert db_scenarios[0].scenario_run_state == ScenarioRunState.COMPLETED

    async def test_concurrent_run_async_on_different_instances_same_run_id_rejects_second(
        self, sqlite_instance: MemoryInterface, mock_objective_target
    ):
        """Two concurrent run_async calls on different Scenario instances sharing a run_id reject the second."""
        ScenarioRunner._clear_active_runs()
        attacks, sample_results = _make_mock_atomic_attacks(count=3)

        for i, attack in enumerate(attacks):
            attack.run_async = create_mock_run_async([sample_results[i]], atomic_attack=attack)

        scenario1 = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=attacks,
        )
        scenario1.set_params_from_args(args={"objective_target": mock_objective_target, "max_concurrency": 2})
        runner1 = ScenarioRunner(scenario1)
        await runner1.prepare_async()
        run_id = runner1.scenario_result_id

        scenario2 = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=attacks,
        )
        scenario2.set_params_from_args(args={"objective_target": mock_objective_target, "max_concurrency": 2})
        runner2 = ScenarioRunner(scenario2, scenario_result_id=run_id)
        await runner2.prepare_async()

        results = await asyncio.gather(runner1.run_async(), runner2.run_async(), return_exceptions=True)
        succeeded = [r for r in results if isinstance(r, ScenarioResult)]
        rejected = [r for r in results if isinstance(r, ScenarioRunInProgressException)]

        assert len(succeeded) == 1
        assert len(rejected) == 1
        assert isinstance(rejected[0], RuntimeError)
        assert rejected[0].status_code == 409
        assert f"execution is already in progress for run '{run_id}'" in str(rejected[0])

    async def test_cancellation_cleans_up_guard_and_allows_legitimate_resume(
        self, sqlite_instance: MemoryInterface, mock_objective_target
    ):
        """Cancellation releases the same-run guard and marks CANCELLED; subsequent run_async resumes cleanly."""
        ScenarioRunner._clear_active_runs()
        attacks, sample_results = _make_mock_atomic_attacks(count=6)

        two_completed = asyncio.Event()
        completed_count = 0
        pause_event = asyncio.Event()

        def make_cancellable_run_async(idx):
            async def run_async(*, executor, **kwargs):
                nonlocal completed_count
                if idx < 2:
                    _stamp_scenario_linkage(attack_results=[sample_results[idx]], atomic_attack=attacks[idx])
                    await save_attack_results_to_memory_async([sample_results[idx]])
                    completed_count += 1
                    if completed_count == 2:
                        two_completed.set()
                    return AttackExecutorResult(completed_results=[sample_results[idx]], incomplete_objectives=[])
                await pause_event.wait()
                _stamp_scenario_linkage(attack_results=[sample_results[idx]], atomic_attack=attacks[idx])
                await save_attack_results_to_memory_async([sample_results[idx]])
                return AttackExecutorResult(completed_results=[sample_results[idx]], incomplete_objectives=[])

            return AsyncMock(side_effect=run_async)

        for i, attack in enumerate(attacks):
            attack.run_async = make_cancellable_run_async(i)

        scenario = ConcreteScenario(
            name="Cancellable Scenario",
            atomic_attacks_to_return=attacks,
        )
        scenario.set_params_from_args(args={"objective_target": mock_objective_target, "max_concurrency": 2})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        run_id = runner.scenario_result_id

        task = asyncio.create_task(runner.run_async())
        await asyncio.wait_for(two_completed.wait(), timeout=TEST_WATCHDOG_SECONDS)

        # Cancel the active run while in progress
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Verify guard was released after worker cleanup
        assert run_id not in ScenarioRunner._active_runs

        # Verify state in SQLite is CANCELLED and 2 results saved
        stored = (await sqlite_instance.get_scenario_results_async(scenario_result_ids=[run_id]))[0]
        assert stored.scenario_run_state == ScenarioRunState.CANCELLED
        assert stored.number_tries == 1

        partial_attack_results = await sqlite_instance.get_attack_results_async(
            result_selection=AttackResultSelection.ALL_RESULTS
        )
        assert len(partial_attack_results) == 2

        # Legitimate later resume on the same scenario instance
        pause_event.set()
        resume_result = await runner.run_async()

        assert resume_result.scenario_run_state == ScenarioRunState.COMPLETED
        assert run_id not in ScenarioRunner._active_runs

        # Stored in SQLite: all 6 attack results, number_tries is 2
        final_stored = (await sqlite_instance.get_scenario_results_async(scenario_result_ids=[run_id]))[0]
        assert final_stored.scenario_run_state == ScenarioRunState.COMPLETED
        assert final_stored.number_tries == 2

        final_attack_results = await sqlite_instance.get_attack_results_async(
            result_selection=AttackResultSelection.ALL_RESULTS
        )
        assert len(final_attack_results) == 6

    async def test_concurrent_run_async_distinct_scenarios_run_in_parallel(
        self, sqlite_instance: MemoryInterface, mock_objective_target
    ):
        """Two different scenarios with distinct run_ids run concurrently without blocking each other.

        Uses an event-based rendezvous barrier so both scenarios must actively enter
        execution in parallel before either can complete, strictly verifying that
        unrelated scenarios are never serialized.
        """
        ScenarioRunner._clear_active_runs()
        attacks1, sample_results1 = _make_mock_atomic_attacks(count=2)
        attacks2, sample_results2 = _make_mock_atomic_attacks(count=2)

        entered1 = asyncio.Event()
        entered2 = asyncio.Event()

        base_run_1 = create_mock_run_async([sample_results1[0]], atomic_attack=attacks1[0])
        base_run_2 = create_mock_run_async([sample_results2[0]], atomic_attack=attacks2[0])

        async def run_with_rendezvous(
            entered_this: asyncio.Event,
            entered_other: asyncio.Event,
            base_run: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            entered_this.set()
            # Both scenarios must enter their attack execution before either can proceed
            await asyncio.wait_for(entered_other.wait(), timeout=TEST_WATCHDOG_SECONDS)
            return await base_run(*args, **kwargs)

        async def attack1_run(*args: Any, **kwargs: Any) -> Any:
            return await run_with_rendezvous(entered1, entered2, base_run_1, *args, **kwargs)

        async def attack2_run(*args: Any, **kwargs: Any) -> Any:
            return await run_with_rendezvous(entered2, entered1, base_run_2, *args, **kwargs)

        attacks1[0].run_async = AsyncMock(side_effect=attack1_run)
        attacks1[1].run_async = create_mock_run_async([sample_results1[1]], atomic_attack=attacks1[1])

        attacks2[0].run_async = AsyncMock(side_effect=attack2_run)
        attacks2[1].run_async = create_mock_run_async([sample_results2[1]], atomic_attack=attacks2[1])

        scenario1 = ConcreteScenario(name="Distinct Scenario 1", atomic_attacks_to_return=attacks1)
        scenario1.set_params_from_args(args={"objective_target": mock_objective_target, "max_concurrency": 2})
        runner1 = ScenarioRunner(scenario1)
        await runner1.prepare_async()

        scenario2 = ConcreteScenario(name="Distinct Scenario 2", atomic_attacks_to_return=attacks2)
        scenario2.set_params_from_args(args={"objective_target": mock_objective_target, "max_concurrency": 2})
        runner2 = ScenarioRunner(scenario2)
        await runner2.prepare_async()

        task1 = asyncio.create_task(runner1.run_async())
        task2 = asyncio.create_task(runner2.run_async())

        try:
            res1, res2 = await asyncio.wait_for(asyncio.gather(task1, task2), timeout=TEST_WATCHDOG_SECONDS)
        except BaseException:
            task1.cancel()
            task2.cancel()
            await asyncio.gather(task1, task2, return_exceptions=True)
            raise

        assert isinstance(res1, ScenarioResult)
        assert isinstance(res2, ScenarioResult)
        assert res1.id != res2.id

    async def test_a_cancel_while_the_failure_is_saved_ends_the_run_as_cancelled(
        self, sqlite_instance: MemoryInterface, mock_objective_target
    ):
        attacks, _ = _make_mock_atomic_attacks(count=1)
        attacks[0].run_async = AsyncMock(side_effect=RuntimeError("the attack fails"))
        scenario = ConcreteScenario(name="Cancelled Failure", atomic_attacks_to_return=attacks)
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        update_async = sqlite_instance.update_scenario_run_state_async

        async def cancel_the_failure(*, scenario_run_state, **kwargs):
            if scenario_run_state == ScenarioRunState.FAILED:
                raise asyncio.CancelledError
            return await update_async(scenario_run_state=scenario_run_state, **kwargs)

        with patch.object(sqlite_instance, "update_scenario_run_state_async", side_effect=cancel_the_failure):
            with pytest.raises(asyncio.CancelledError):
                await runner.run_async()

        [stored] = await sqlite_instance.get_scenario_results_async(scenario_result_ids=[runner.scenario_result_id])
        assert stored.scenario_run_state == ScenarioRunState.CANCELLED

    async def test_cancellation_state_persistence_failure_logs_and_propagates(
        self, sqlite_instance: MemoryInterface, mock_objective_target
    ):
        """When persisting CANCELLED state in memory raises, the error is logged and CancelledError propagates."""
        ScenarioRunner._clear_active_runs()
        attacks, sample_results = _make_mock_atomic_attacks(count=1)

        async def cancel_run(*args, **kwargs):
            raise asyncio.CancelledError

        attacks[0].run_async = AsyncMock(side_effect=cancel_run)

        scenario = ConcreteScenario(name="Cancel Fail Scenario", atomic_attacks_to_return=attacks)
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        orig_update = sqlite_instance.update_scenario_run_state_async

        async def mock_update(*, scenario_run_state, **kwargs):
            if scenario_run_state == ScenarioRunState.CANCELLED:
                raise RuntimeError("DB disconnected")
            return await orig_update(scenario_run_state=scenario_run_state, **kwargs)

        with patch.object(sqlite_instance, "update_scenario_run_state_async", side_effect=mock_update):
            with pytest.raises(asyncio.CancelledError):
                await runner.run_async()

        assert runner.scenario_result_id not in ScenarioRunner._active_runs
