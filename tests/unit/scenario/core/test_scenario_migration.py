# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""A scenario written for an earlier PyRIT version says what to change, instead of running without its overrides."""

from __future__ import annotations

from typing import Any

import pytest
from unit.mocks import MockPromptTarget

from pyrit.executor.attack import PromptSendingAttack
from pyrit.models import AttackSeedGroup, ScenarioRunState, SeedGroupQuery, SeedObjective
from pyrit.registry import ScenarioRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechnique,
    AttackTechniqueFactory,
    ResolvedTechnique,
    Scenario,
    ScenarioContext,
    ScenarioRunner,
    ScenarioTechnique,
)
from pyrit.scenario.core._scenario_migration import _MOVED_TO_RUNNER, _REPLACED_MEMBERS
from pyrit.score import SubStringScorer, TrueFalseScorer


class _Technique(ScenarioTechnique):
    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})
    Direct = ("direct", {"default"})


class _Current(Scenario):
    """What a scenario needs now. The tests add what an earlier version had."""

    def __init__(self, **scenario: Any) -> None:
        super().__init__(objective_scorer=None, **scenario)

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _Technique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        return SeedGroupQuery(dataset_names=["harmbench"], max_seed_groups=4)


class _WithBuild(_Current):
    """A scenario that builds its attacks, and says beforehand how."""

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return []

    def _describe_technique(self, name: str, *, factory: AttackTechniqueFactory) -> ResolvedTechnique:
        return super()._describe_technique(name, factory=factory)

    def _get_objective_scorers_for_dataset(self, dataset_name: str) -> list[TrueFalseScorer]:
        return []


@pytest.mark.parametrize("name", sorted(_REPLACED_MEMBERS))
def test_an_override_that_was_replaced_names_its_replacement(name: str) -> None:
    with pytest.raises(TypeError, match=rf"_Old\.{name} is no longer used\. Write .+ instead\.") as raised:
        type("_Old", (_Current,), {name: None})
    assert _REPLACED_MEMBERS[name] in str(raised.value)


@pytest.mark.parametrize("name", sorted(_MOVED_TO_RUNNER))
def test_an_override_of_how_a_scenario_runs_is_refused(name: str) -> None:
    with pytest.raises(TypeError, match=rf"_Old\.{name} is no longer used: ScenarioRunner runs every scenario"):
        type("_Old", (_Current,), {name: None})


@pytest.mark.parametrize(
    "name", ["SUPPORTS_TECHNIQUE_CONVERTERS", "_get_additional_scoring_questions", "_execute_scenario_async"]
)
def test_an_override_that_a_scenario_inherits_names_the_class_that_has_it(name: str) -> None:
    shared = type("_Shared", (), {name: None})
    mixin = type("_Mixin", (shared,), {})
    with pytest.raises(TypeError, match=rf"^_Shared\.{name} is no longer used"):
        type("_Old", (mixin, _Current), {})


def test_a_required_objective_check_is_not_lost_silently() -> None:
    with pytest.raises(TypeError, match="draw_from_every_dataset or seed_group_types_to_draw"):

        class _Old(_Current):
            def _get_required_objective_keys(self) -> set[str]:
                return {"kept", "deleted"}


def test_a_scenario_without_a_technique_class_says_what_to_define(sqlite_instance) -> None:
    # A scenario written for PyRIT 1.2 passed it to the constructor instead, with its version.
    class _Old(Scenario):
        def __init__(self) -> None:
            super().__init__(version=2, technique_class=_Technique, objective_scorer=None)

        def get_default_seed_groups(self) -> SeedGroupQuery:
            return SeedGroupQuery(dataset_names=["harmbench"])

    with pytest.raises(
        TypeError, match=r"_Old has no techniques\. Define .+ get_technique_class.+ class attribute VERSION"
    ):
        _Old()


def test_a_scenario_without_default_seed_groups_says_what_to_define(sqlite_instance) -> None:
    # A scenario written for PyRIT 1.2 passed its default to the constructor instead.
    class _Old(Scenario):
        def __init__(self) -> None:
            super().__init__(objective_scorer=None, default_dataset_config=object())

        @classmethod
        def get_technique_class(cls) -> type[ScenarioTechnique]:
            return _Technique

    with pytest.raises(TypeError, match=r"_Old has no default seed groups\. Define get_default_seed_groups\(\)"):
        _Old()


@pytest.mark.parametrize(
    ("argument", "advice"),
    [
        ("adversarial_target", "is now adversarial_chat"),
        ("default_dataset_config", r"Define get_default_seed_groups\(\)"),
        ("technique_class", r"Define the classmethod get_technique_class\(\)"),
        ("uses_default_adversarial_target", "class attribute USES_DEFAULT_ADVERSARIAL_CHAT = True"),
        ("version", "class attribute VERSION"),
    ],
)
def test_a_removed_argument_says_what_replaced_it(argument: str, advice: str, sqlite_instance) -> None:
    with pytest.raises(TypeError, match=rf"_Current got unexpected arguments \['{argument}'\]\. .*{advice}"):
        _Current(**{argument: None})


def test_removed_arguments_are_named_together(sqlite_instance) -> None:
    with pytest.raises(TypeError, match=r"is now adversarial_chat\. .*USES_DEFAULT_ADVERSARIAL_CHAT = True"):
        _Current(adversarial_target=None, uses_default_adversarial_target=True)


def test_an_argument_that_never_existed_is_refused(sqlite_instance) -> None:
    with pytest.raises(TypeError, match=r"^_Current got unexpected arguments \['objective_scorers'\]\.$"):
        _Current(objective_scorers=None)


@pytest.mark.parametrize("name", ["_describe_technique", "_get_objective_scorers_for_dataset"])
def test_an_override_that_describes_a_build_needs_one(name: str, sqlite_instance) -> None:
    # Readiness uses the override, and the default build doesn't, so the run would do something else.
    shared = type("_Shared", (_Current,), {name: getattr(_WithBuild, name)})
    with pytest.raises(TypeError, match=rf"_Shared overrides {name} without _build_atomic_attacks_async\."):
        shared()
    type("_Complete", (shared,), {"_build_atomic_attacks_async": _WithBuild._build_atomic_attacks_async})()


def test_a_current_scenario_is_accepted(sqlite_instance) -> None:
    assert _Current().get_default_dataset_settings().dataset_names == ["harmbench"]


class _Runnable(_Current):
    """Sends one objective of its own."""

    def _get_default_objective_scorer(self) -> TrueFalseScorer:
        return SubStringScorer(substring="default")

    def get_default_seed_groups(self) -> list[AttackSeedGroup]:
        return [AttackSeedGroup(seeds=[SeedObjective(value="goal")])]

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        technique = AttackTechnique(attack=PromptSendingAttack(objective_target=context.objective_target))
        return [
            AtomicAttack(atomic_attack_name="direct", attack_technique=technique, seed_groups=list(context.seed_groups))
        ]


async def test_running_a_scenario_itself_still_works_and_warns_at_the_callers_line_async(sqlite_instance) -> None:
    target = MockPromptTarget()
    scenario = _Runnable()
    scenario.set_params_from_args(args={"objective_target": target})
    with pytest.warns(DeprecationWarning, match=r"^Scenario\.run_async is deprecated .* 1\.5\.0") as warned:
        result = await scenario.run_async()
    # Default warning filters only show a warning that points outside PyRIT.
    assert [warning.filename for warning in warned] == [__file__]
    assert result.scenario_run_state is ScenarioRunState.COMPLETED

    with pytest.warns(DeprecationWarning, match=r"_Runnable\(scenario_result_id=\.\.\.\)") as warned:
        resumed = _Runnable(scenario_result_id=result.id)
    assert [warning.filename for warning in warned] == [__file__]
    resumed.set_params_from_args(args={"objective_target": target})
    with pytest.warns(DeprecationWarning, match=r"^Scenario\.initialize_async is deprecated") as warned:
        await resumed.initialize_async()
    assert [warning.filename for warning in warned] == [__file__]
    with pytest.warns(DeprecationWarning):
        assert (await resumed.run_async()).id == result.id
    assert target.prompt_sent == ["goal"]


async def test_the_deprecated_registry_call_returns_a_scenario_that_runs_what_it_prepared_async(
    sqlite_instance,
) -> None:
    target = MockPromptTarget()
    registry = ScenarioRegistry()
    registry.register_class(_Runnable, name="test.runnable")

    with pytest.warns(DeprecationWarning, match=r"create_and_initialize_async is deprecated .* 1\.5\.0") as warned:
        scenario = await registry.create_and_initialize_async("test.runnable", objective_target=target)
    assert [warning.filename for warning in warned] == [__file__]
    assert target.prompt_sent == []
    with pytest.warns(DeprecationWarning, match=r"^Scenario\.atomic_attack_count is deprecated .* 1\.5\.0"):
        assert scenario.atomic_attack_count == 1
    [prepared] = await sqlite_instance.get_scenario_results_async()
    with pytest.warns(DeprecationWarning):
        assert (await scenario.run_async()).id == prepared.id
    assert target.prompt_sent == ["goal"]


def test_a_scenario_that_isnt_initialized_has_no_atomic_attacks(sqlite_instance) -> None:
    with pytest.warns(DeprecationWarning):
        assert _Runnable().atomic_attack_count == 0


@pytest.mark.parametrize("named_by", ["scenario_result_id", "initialize_async"])
async def test_a_runner_for_a_scenario_with_a_deprecated_run_needs_its_id_async(named_by: str, sqlite_instance) -> None:
    target = MockPromptTarget()
    scenario = _Runnable()
    scenario.set_params_from_args(args={"objective_target": target})
    with pytest.warns(DeprecationWarning):
        await scenario.initialize_async()
        [saved] = await sqlite_instance.get_scenario_results_async()
        if named_by == "scenario_result_id":
            scenario = _Runnable(scenario_result_id=saved.id)
            scenario.set_params_from_args(args={"objective_target": target})

    with pytest.raises(ValueError, match=rf"belongs to run '{saved.id}'\. Pass scenario_result_id='{saved.id}'"):
        ScenarioRunner(scenario)
    result = await ScenarioRunner(scenario, scenario_result_id=saved.id).run_async()

    assert result.id == saved.id
    assert len(await sqlite_instance.get_scenario_results_async()) == 1
    assert target.prompt_sent == ["goal"]
