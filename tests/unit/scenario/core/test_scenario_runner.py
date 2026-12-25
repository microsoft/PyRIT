# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for which configuration a ``ScenarioRunner`` runs, and for ``Scenario``'s deprecated run methods."""

import asyncio
from collections.abc import Iterator
from unittest.mock import patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.exceptions import ScenarioRunInProgressException
from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import MemoryInterface
from pyrit.models import AttackSeedGroup, ScenarioResult, SeedGroupRequirements, SeedObjective
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechniqueFactory,
    Scenario,
    ScenarioContext,
    ScenarioRunner,
    ScenarioTechnique,
    TechniqueRequirements,
)
from pyrit.scenario.core.matrix_atomic_attack_builder import build_matrix_atomic_attacks
from pyrit.score import SubStringScorer

pytestmark = pytest.mark.usefixtures("patch_central_database", "test_techniques")


class _Technique(ScenarioTechnique):
    TEST = ("test", {"concrete"})
    OTHER = ("other", {"concrete"})
    ALL = ("all", {"all"})

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _RecordingScenario(Scenario):
    """Sends one objective, and records on itself which target it was built for."""

    def __init__(self) -> None:
        super().__init__(version=1, technique_class=_Technique, objective_scorer=SubStringScorer(substring="unused"))
        self.built_for: list[object] = []

    def get_default_seed_groups(self) -> list[AttackSeedGroup]:
        return [AttackSeedGroup(seeds=[SeedObjective(value="objective")])]

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        self.built_for = [*self.built_for, context.objective_target]
        return build_matrix_atomic_attacks(context=context, objective_scorer=self._objective_scorer)


@pytest.fixture
def test_techniques() -> Iterator[None]:
    factories = {
        name: AttackTechniqueFactory(
            name=name,
            attack_class=PromptSendingAttack,
            requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True)),
        )
        for name in ("test", "other")
    }
    registry = AttackTechniqueRegistry.get_registry_singleton()
    with patch.object(registry, "get_factories", return_value=factories):
        yield


def _configure(scenario: Scenario, *, target: MockPromptTarget, technique: _Technique = _Technique.TEST) -> None:
    scenario.set_params_from_args(
        args={"objective_target": target, "scenario_techniques": [technique], "include_baseline": False}
    )


async def test_one_scenario_configured_for_each_target_attacks_each_async() -> None:
    targets = [MockPromptTarget(id="first"), MockPromptTarget(id="second")]
    scenario = _RecordingScenario()
    runners = []
    for target in targets:
        _configure(scenario, target=target)
        runners.append(ScenarioRunner(scenario))

    results = [await runner.run_async() for runner in runners]

    assert [target.prompt_sent for target in targets] == [["objective"], ["objective"]]
    assert [result.objective_target_identifier for result in results] == [target.get_identifier() for target in targets]


async def test_a_run_saved_first_keeps_its_configuration_when_the_scenario_gets_another_async(
    sqlite_instance: MemoryInterface,
) -> None:
    first, second = MockPromptTarget(id="first"), MockPromptTarget(id="second")
    scenario = _RecordingScenario()
    _configure(scenario, target=first)
    runner = ScenarioRunner(scenario)
    await runner.save_pending_async()

    _configure(scenario, target=second, technique=_Technique.OTHER)
    await ScenarioRunner(scenario).run_async()
    await runner.run_async()

    assert (first.prompt_sent, second.prompt_sent) == (["objective"], ["objective"])
    [stored] = await sqlite_instance.get_scenario_results_async(scenario_result_ids=[runner.scenario_result_id])
    assert stored.scenario_identifier.objective_target == first.get_identifier()
    assert stored.scenario_identifier.techniques == ["test"]


async def test_two_runs_of_an_unprepared_runner_at_once_run_it_once_async(sqlite_instance: MemoryInterface) -> None:
    target = MockPromptTarget()
    scenario = _RecordingScenario()
    _configure(scenario, target=target)
    runner = ScenarioRunner(scenario)

    outcomes = await asyncio.gather(runner.run_async(), runner.run_async(), return_exceptions=True)

    assert {type(outcome) for outcome in outcomes} == {ScenarioResult, ScenarioRunInProgressException}
    assert target.prompt_sent == ["objective"]
    assert len(await sqlite_instance.get_scenario_results_async()) == 1


async def test_deprecated_methods_keep_what_the_run_stores_on_the_scenario_async() -> None:
    first, second = MockPromptTarget(id="first"), MockPromptTarget(id="second")
    scenario = _RecordingScenario()
    _configure(scenario, target=first)

    with pytest.warns(DeprecationWarning, match=r"Scenario\.initialize_async.*removed in 1\.5\.0"):
        await scenario.initialize_async()

    assert scenario.built_for == [first]
    assert scenario.settings.objective_target is first

    # The prepared run keeps its target, whatever the scenario is set to before it runs.
    _configure(scenario, target=second)
    with pytest.warns(DeprecationWarning, match=r"Scenario\.run_async.*removed in 1\.5\.0"):
        await scenario.run_async()

    assert (first.prompt_sent, second.prompt_sent) == (["objective"], [])
