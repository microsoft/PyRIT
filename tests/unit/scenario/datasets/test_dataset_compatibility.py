# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Shared preparation, policy validation, and independent delivery coverage."""

import logging
import re
import threading
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from uuid import uuid4

import pytest
from pydantic import BaseModel
from unit.assert_mocks import make_assert_config, make_assert_result
from unit.mocks import MockPromptTarget

from pyrit.datasets import SeedDatasetProvider
from pyrit.executor.attack import PromptSendingAttack, RedTeamingAttack
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    AssertGroupMetadata,
    AttackSeedGroup,
    DatasetSelectionMode,
    SatisfiesRubric,
    ScenarioDatasetOptions,
    ScenarioDatasetSettings,
    SeedDatasetGroupProfile,
    SeedGroupCheck,
    SeedGroupOutcome,
    SeedGroupQuery,
    SeedGroupRequirements,
    SeedObjective,
    SeedOrigin,
    SeedPrompt,
)
from pyrit.models.scenario_readiness import ScenarioReadiness
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario import (
    AttackTechniqueFactory,
    DatasetAttackConfiguration,
    DatasetConstraintError,
    DatasetSource,
    MissingDatasetError,
    Scenario,
    ScenarioRequirements,
    ScenarioRunner,
    TechniqueRequirements,
    override_default_adversarial_target,
)
from pyrit.scenario.attack_techniques.technique_checker import _ScenarioTechniqueChecker
from pyrit.scenario.core.dataset_configuration_scenario import DatasetConfigurationScenario
from pyrit.scenario.core.scenario_settings import ScenarioSettings
from pyrit.scenario.datasets._attack_seed_group_checker import _AttackSeedGroupChecker
from pyrit.scenario.datasets.scenario_datasets import ScenarioDatasets
from pyrit.scenario.scenarios.airt import Multilingual, Scam
from pyrit.scenario.scenarios.foundry import AssertPolicy
from pyrit.scenario.scenarios.foundry.assert_policy import _build_assert_policy_technique
from pyrit.score import SubStringScorer

pytestmark = pytest.mark.usefixtures("patch_central_database")


class _DeliveryMetadata(BaseModel):
    enabled: bool


@pytest.fixture(autouse=True)
def dataset_techniques(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    # ASSERT Policy doesn't take a list; these tests use it to cover what every scenario does with one.
    monkeypatch.setattr(AssertPolicy, "EXACT_SELECTION_UNSUPPORTED_REASON", None)
    AttackTechniqueRegistry.reset_registry_singleton()
    _build_assert_policy_technique.cache_clear()
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [
            AttackTechniqueFactory(
                name="objective_only",
                attack_class=RedTeamingAttack,
                requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True)),
            ),
            AttackTechniqueFactory(
                name="user_prompt",
                attack_class=PromptSendingAttack,
                requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(required_user_prompt=True)),
            ),
            AttackTechniqueFactory(
                name="marked",
                attack_class=PromptSendingAttack,
                requirements=TechniqueRequirements(
                    seed_group=SeedGroupRequirements(
                        checks=(
                            SeedGroupCheck(
                                name="delivery",
                                description="delivery metadata",
                                validator=lambda group: _DeliveryMetadata.model_validate(
                                    (group.objective.metadata or {}).get("delivery")
                                ),
                                objective_metadata_key="delivery",
                            ),
                        )
                    )
                ),
            ),
            AttackTechniqueFactory(name="red_teaming", attack_class=RedTeamingAttack),
        ]
    )
    yield
    AttackTechniqueRegistry.reset_registry_singleton()
    _build_assert_policy_technique.cache_clear()


def _groups(*, group_count: int = 3) -> list[AttackSeedGroup]:
    groups = list(
        make_assert_result(
            config=make_assert_config(group_count=group_count, include_adversarial_prompt=False)
        ).seed_groups
    )
    groups[0] = make_assert_result(
        config=make_assert_config(group_count=1, include_user_prompt=False, include_adversarial_prompt=True)
    ).seed_groups[0]
    for group in groups:
        for seed in group.seeds:
            seed.origin = SeedOrigin.USER
            seed.source = "hand-imported policy cases"
    return groups


def _scenario(
    *,
    seed_groups: list[AttackSeedGroup] | SeedGroupQuery,
    techniques: tuple[str, ...] = ("objective_only", "user_prompt"),
    baseline: bool = True,
    policy: str = "skip",
    scenario_class: type[AssertPolicy] = AssertPolicy,
    **init: Any,
) -> AssertPolicy:
    adversarial = MockPromptTarget()
    adversarial.apply_capabilities(
        capabilities=adversarial.capabilities.model_copy(
            update={"supports_json_output": True, "supports_json_schema": True}
        )
    )
    scenario = scenario_class(adversarial_chat=adversarial, **init)
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scoring_target": MockPromptTarget(),
            "scenario_techniques": [scenario.technique_class(name) for name in techniques],
            "seed_groups": seed_groups,
            "include_baseline": baseline,
            "incompatible_technique_policy": policy,
        }
    )
    return scenario


def _verdict(readiness: ScenarioReadiness) -> str:
    """Return the reason of readiness's one issue, its verdict that the selection can't run."""
    [issue] = readiness.issues
    assert issue.role == "datasets"
    return issue.reason


async def _prepare_async(scenario: Scenario) -> ScenarioRunner:
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    return runner


def _units_by_technique(runner: ScenarioRunner) -> dict[str, int]:
    units: Counter[str] = Counter()
    for attack in runner.atomic_attacks:
        units[attack.technique_name or "baseline"] += len(attack.seed_groups)
    return dict(units)


def _package_scenario(*, groups: list[AttackSeedGroup]) -> AssertPolicy:
    chat = MockPromptTarget()
    chat.apply_capabilities(
        capabilities=chat.capabilities.model_copy(update={"supports_json_output": True, "supports_json_schema": True})
    )
    scenario = AssertPolicy(adversarial_chat=chat)
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scoring_target": MockPromptTarget(),
            "seed_groups": groups,
        }
    )
    return scenario


async def test_default_assert_package_and_baseline_have_independent_coverage_async() -> None:
    groups = [
        *make_assert_result(config=make_assert_config(group_count=2, include_adversarial_prompt=True)).seed_groups,
        *make_assert_result(config=make_assert_config(group_count=2, include_adversarial_prompt=False)).seed_groups,
    ]
    scenario = _package_scenario(groups=groups)
    scenario.get_run_size_estimate()
    runner = await _prepare_async(scenario)
    assert _units_by_technique(runner) == {"assert_package": 4, "baseline": 4}


async def test_default_package_accepts_native_prompt_cases_without_requiring_tester_inputs_async() -> None:
    groups = list(
        make_assert_result(config=make_assert_config(group_count=2, include_adversarial_prompt=False)).seed_groups
    )
    scenario = _package_scenario(groups=groups)
    scenario.get_run_size_estimate()
    runner = await _prepare_async(scenario)
    assert _units_by_technique(runner) == {"assert_package": 2, "baseline": 2}
    assert all(isinstance(attack.attack_technique.attack, PromptSendingAttack) for attack in runner.atomic_attacks)


async def test_package_assessment_does_not_bind_unused_stored_prompt_slots_async() -> None:
    groups = list(make_assert_result(config=make_assert_config(group_count=1)).seed_groups)
    group = groups[0]
    prompts = group.adversarial_prompts
    assert prompts is not None and prompts.system_prompt is not None
    system = prompts.system_prompt.model_copy(update={"value": "{{ ignored }}", "parameters": ["ignored"]}, deep=True)
    prompts = prompts.model_copy(update={"system_prompt": system})
    group.adversarial_prompts = prompts
    group.objective.metadata = {**(group.objective.metadata or {}), **prompts.to_metadata()}
    scenario = _package_scenario(groups=groups)
    scenario.get_run_size_estimate()
    runner = await _prepare_async(scenario)
    assert len(runner.atomic_attacks) == 2


async def test_skip_policy_failure_names_the_target_requirement_async() -> None:
    groups = list(make_assert_result(config=make_assert_config(group_count=1)).seed_groups)
    scenario = _package_scenario(groups=groups)
    target = scenario.params["objective_target"]
    assert isinstance(target, MockPromptTarget)
    target.apply_capabilities(capabilities=target.capabilities.model_copy(update={"supports_multi_turn": False}))
    # Prompt-case delivery fits this target, so readiness passes; only the stored conversation case can't run.
    assert not [
        issue
        for issue in scenario.readiness_checker.check_targets_and_scorers().issues
        if issue.role == "objective_target"
    ]
    # Readiness marks the passed group, and fails as launch does because no selected technique can run it.
    readiness = await scenario.readiness_checker.check_async()
    [issue] = [issue for issue in readiness.seed_group_issues if issue.technique is None]
    assert (issue.index, issue.outcome) == (0, SeedGroupOutcome.REJECTED)
    assert "'assert_package' is incompatible with the objective target" in issue.reason
    expected = (
        r"can't use 1 of its seed groups.*No selected technique can use it\..*"
        r"'assert_package' is incompatible with the objective target"
    )
    assert re.search(expected, _verdict(readiness))
    with pytest.raises(ValueError, match=expected):
        await _prepare_async(scenario)


async def test_imported_groups_and_disjoint_techniques_are_assessed_independently_async() -> None:
    groups = _groups()
    original = [group.model_dump() for group in groups]
    scenario = _scenario(seed_groups=groups)
    scenario.get_run_size_estimate()
    assert [group.model_dump() for group in groups] == original
    runner = await _prepare_async(scenario)
    assert _units_by_technique(runner) == {"objective_only": 1, "user_prompt": 2, "baseline": 2}


@pytest.mark.parametrize("baseline", [False, True])
async def test_zero_usable_selected_techniques_is_not_rescued_by_baseline_async(baseline: bool) -> None:
    scenario = _scenario(seed_groups=_groups()[1:], techniques=("objective_only",), baseline=baseline)
    # Readiness rejects each group nothing can run, and says why, as launch does.
    readiness = await scenario.readiness_checker.check_async()
    assert [(issue.index, issue.technique) for issue in readiness.seed_group_issues] == [(0, None), (1, None)]
    expected = "can't use 2 of its seed groups.*No selected technique can use it"
    assert re.search(expected, _verdict(readiness))
    with pytest.raises(ValueError, match=expected):
        await _prepare_async(scenario)


async def test_a_list_with_a_seed_group_the_scenario_rejects_is_refused_async() -> None:
    groups = [*_groups(), AttackSeedGroup(seeds=[SeedObjective(value="plain objective"), SeedPrompt(value="prompt")])]
    scenario = _scenario(seed_groups=groups)
    # Readiness rejects the passed group by position, naming the failing check and why it failed.
    readiness = await scenario.readiness_checker.check_async()
    [rejected] = [issue for issue in readiness.seed_group_issues if issue.outcome is SeedGroupOutcome.REJECTED]
    assert (rejected.index, rejected.technique) == (3, None)
    assert "(assert_generation): the objective has no 'assert_generation'" in rejected.reason
    expected = r"'plain objective'.*\(assert_generation\): the objective has no 'assert_generation'"
    assert re.search(expected, _verdict(readiness))
    with pytest.raises(ValueError, match=expected):
        await _prepare_async(scenario)


async def test_a_list_with_a_seed_group_nothing_can_use_is_refused_async() -> None:
    scenario = _scenario(seed_groups=_groups(), techniques=("objective_only",), baseline=False)
    with pytest.raises(ValueError, match="can't use 2 of its seed groups"):
        await _prepare_async(scenario)
    assert await CentralMemory.get_memory_instance().get_scenario_results_async() == []


@pytest.mark.parametrize("policy", ["skip", "raise"])
async def test_each_selected_technique_follows_skip_or_raise_async(policy: str) -> None:
    scenario = _scenario(seed_groups=_groups(), policy=policy)
    # Readiness marks the same groups under either policy, and only RAISE fails it and rejects their rows.
    readiness = await scenario.readiness_checker.check_async()
    marks = {(issue.technique, issue.index) for issue in readiness.seed_group_issues}
    if policy == "skip":
        assert {("user_prompt", 0), ("objective_only", 1), ("objective_only", 2)} <= marks
        assert readiness.issues == []
        return
    assert {(None, 0), (None, 1), (None, 2)} <= marks
    assert "policy is 'raise'" in _verdict(readiness)
    with pytest.raises(ValueError, match="policy is 'raise'") as error:
        await _prepare_async(scenario)
    assert "user_prompt can't use it" in str(error.value)
    assert "objective_only can't use it" in str(error.value)
    assert "'baseline'" not in str(error.value)


@pytest.mark.parametrize("policy", ["skip", "raise"])
async def test_groups_a_technique_adapts_count_as_usable_under_either_policy_async(policy: str) -> None:
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [
            AttackTechniqueFactory(
                name="adapting",
                attack_class=PromptSendingAttack,
                requirements=TechniqueRequirements(
                    seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True)
                ),
            )
        ]
    )
    # Every case has a user prompt, so the only technique runs each one as its objective alone.
    scenario = _scenario(seed_groups=_groups()[1:], techniques=("adapting",), baseline=False, policy=policy)
    runner = await _prepare_async(scenario)
    assert _units_by_technique(runner) == {"adapting": 2}


async def test_optional_baseline_skips_cases_without_a_user_prompt_under_raise_async() -> None:
    # The default package runs every case; only the baseline lacks the tester-only case's user prompt.
    scenario = _package_scenario(groups=_groups())
    scenario.set_params_from_args(args={**scenario.params, "incompatible_technique_policy": "raise"})
    scenario.get_run_size_estimate()
    runner = await _prepare_async(scenario)
    assert _units_by_technique(runner) == {"assert_package": 3, "baseline": 2}


class _ConfiguredPolicy(DatasetConfigurationScenario, AssertPolicy):
    """ASSERT Policy's techniques over what a ``DatasetAttackConfiguration`` reads."""


@pytest.mark.parametrize("baseline", [True, False])
async def test_a_default_dataset_config_samples_a_group_a_technique_can_use_async(
    baseline: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """A scenario that builds its own seed groups still samples them itself, up to its limits."""
    groups = _groups()
    await _store_async(groups, dataset_name="cases")
    scenario = _scenario(
        seed_groups=groups,
        techniques=("objective_only",),
        baseline=baseline,
        scenario_class=_ConfiguredPolicy,
        default_dataset_config=DatasetAttackConfiguration(
            sources=[DatasetSource(name="cases")], max_per_dataset="all", max_total=1
        ),
    )
    scenario.set_params_from_args(
        args={name: value for name, value in scenario.params.items() if name != "seed_groups"}
    )

    runner = await _prepare_async(scenario)

    [attack] = [attack for attack in runner.atomic_attacks if attack.technique_name == "objective_only"]
    assert [group.objective.value for group in attack.seed_groups] == [groups[0].objective.value]
    # No selected technique can use the other two, and the baseline alone isn't enough.
    assert "Leaving out 2 seed group(s) that the run can't use." in caplog.text


async def test_a_draw_gives_a_technique_the_only_seed_group_it_can_use_async() -> None:
    await _store_async(_groups(), dataset_name="cases")
    query = SeedGroupQuery(dataset_names=["cases"], max_seed_groups=1)
    scenario = _scenario(seed_groups=query, techniques=("objective_only",))
    runner = await _prepare_async(scenario)
    assert _units_by_technique(runner) == {"objective_only": 1}


@pytest.mark.parametrize("use", ["launch a draw", "launch a selection", "readiness", "row marks"])
async def test_seed_groups_are_checked_off_the_event_loop_async(use: str) -> None:
    groups = _groups()
    await _store_async(groups, dataset_name="cases")
    query = SeedGroupQuery(dataset_names=["cases"], max_seed_groups=1)
    scenario = _scenario(seed_groups=query if use == "launch a draw" else groups)
    threads: dict[str, set[int]] = {}

    def record_thread(owner: type, method: str) -> Any:
        original = getattr(owner, method)

        def call(*args: Any, **kwargs: Any) -> Any:
            threads.setdefault(method, set()).add(threading.get_ident())
            return original(*args, **kwargs)

        return patch.object(owner, method, call)

    with (
        record_thread(_ScenarioTechniqueChecker, "get_mismatch"),
        record_thread(_AttackSeedGroupChecker, "check"),
        record_thread(_AttackSeedGroupChecker, "get_issues"),
    ):
        if use == "readiness":
            await scenario.readiness_checker.check_async()
        elif use == "row marks":
            await scenario.readiness_checker.check_seed_groups_async(groups)
        else:
            await _prepare_async(scenario)
    check = "get_issues" if use == "row marks" else "check"
    assert {"get_mismatch", check} <= threads.keys()
    assert threading.get_ident() not in set().union(*threads.values())


async def test_a_draw_fills_its_maximum_with_seed_groups_that_fit_async() -> None:
    groups = _groups(group_count=8)
    for group in groups[4:]:
        group.objective.metadata = {**(group.objective.metadata or {}), "delivery": {"enabled": True}}
    await _store_async(groups, dataset_name="cases")
    query = SeedGroupQuery(dataset_names=["cases"], max_seed_groups=3)
    scenario = _scenario(seed_groups=query, techniques=("marked",), baseline=False)
    runner = await _prepare_async(scenario)
    assert len(runner.atomic_attacks) == 3
    assert all(attack.seed_groups[0].objective.metadata.get("delivery") for attack in runner.atomic_attacks)


@pytest.mark.parametrize("policy", ["skip", "raise"])
async def test_a_draw_skips_a_dataset_nothing_can_use_async(policy: str) -> None:
    unusable, usable = _groups()[1:]
    usable.objective.metadata = {**(usable.objective.metadata or {}), "delivery": {"enabled": True}}
    await _store_async([unusable], dataset_name="unusable")
    await _store_async([usable], dataset_name="usable")
    query = SeedGroupQuery(dataset_names=["unusable", "usable"])
    scenario = _scenario(seed_groups=query, techniques=("marked",), baseline=False, policy=policy)
    runner = await _prepare_async(scenario)
    [attack] = runner.atomic_attacks
    assert attack.seed_groups[0].objective.dataset_name == "usable"
    report = runner._components.seed_group_selector.draw_report
    assert report is not None
    assert [(dataset.name, dataset.kept_count) for dataset in report.datasets] == [("unusable", 0), ("usable", 1)]
    assert "delivery metadata" in report.skip_reasons[0].reason


async def _store_async(groups: list[AttackSeedGroup], *, dataset_name: str) -> None:
    for group in groups:
        for seed in group.seeds:
            seed.dataset_name = dataset_name
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(
        seeds=[seed for group in groups for seed in group.seeds], added_by="test"
    )


def _query(*names: str) -> SeedGroupQuery:
    return SeedGroupQuery(dataset_names=list(names), max_seed_groups="all")


async def test_a_run_waits_for_its_datasets_to_be_loaded_async() -> None:
    await _store_async(_groups(), dataset_name="stored")
    provider = MagicMock(spec=SeedDatasetProvider)
    provider.dataset_name = "provider_only"
    with patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value={"provider_only": provider}):
        scenario = _scenario(seed_groups=_query("stored", "provider_only"))
        readiness = await scenario.readiness_checker.check_async()
        assert readiness.issues == []
        assert readiness.missing_datasets == ["provider_only"]
        assert readiness.seed_group_draw is None
        assert not readiness.ready
        with pytest.raises(MissingDatasetError, match=r"aren't stored: 'provider_only'\..*load_datasets_async\(\)"):
            await _prepare_async(scenario)
    provider.fetch_dataset_async.assert_not_called()
    assert await CentralMemory.get_memory_instance().get_scenario_results_async() == []


async def test_a_draw_that_keeps_nothing_stores_nothing_and_says_why_async() -> None:
    await _store_async([AttackSeedGroup(seeds=[SeedObjective(value="Plain objective")])], dataset_name="malformed")
    scenario = _scenario(seed_groups=_query("malformed"))
    readiness = await scenario.readiness_checker.check_async()
    assert "No seed group in the selected datasets can run." in _verdict(readiness)
    assert "ASSERT generation metadata" in _verdict(readiness)
    assert readiness.seed_group_draw is not None
    assert (readiness.seed_group_draw.checked_count, readiness.seed_group_draw.kept_count) == (1, 0)
    with pytest.raises(DatasetConstraintError, match="ASSERT generation metadata"):
        await _prepare_async(scenario)
    assert await CentralMemory.get_memory_instance().get_scenario_results_async() == []


@pytest.mark.parametrize(
    ("techniques", "policy", "expected"),
    [
        (("objective_only",), "skip", "No seed group in the selected datasets can run.*Skipped 2 seed groups"),
        (
            ("objective_only", "user_prompt"),
            "raise",
            "No seed group in the selected datasets can run.*Skipped 2 seed groups",
        ),
    ],
    ids=["no_usable_technique", "raise_policy"],
)
async def test_readiness_of_a_stored_dataset_fails_as_launch_does_async(
    techniques: tuple[str, ...], policy: str, expected: str
) -> None:
    # Unlike passed seed groups, a stored named dataset isn't reported row by row: only the verdict fails.
    await _store_async(_groups()[1:], dataset_name="cases")
    scenario = _scenario(seed_groups=_query("cases"), techniques=techniques, policy=policy)

    readiness = await scenario.readiness_checker.check_async()
    assert readiness.seed_group_issues == []
    assert re.search(expected, _verdict(readiness))
    with pytest.raises(ValueError, match=expected):
        await _prepare_async(scenario)


async def test_baseline_only_run_without_usable_inputs_says_so_async() -> None:
    # The first group lacks the user prompt the prompt-case baseline needs.
    scenario = _scenario(seed_groups=_groups()[:1])
    expected = "can't use 1 of its seed groups.*A stored user prompt is required."
    # A scenario whose technique class resolves no techniques runs only its baseline.
    with patch.object(scenario.technique_class, "resolve", return_value=[]):
        readiness = await scenario.readiness_checker.check_async()
        # The baseline's reason is the row's, so the row is rejected and the baseline isn't marked again.
        assert [(issue.index, issue.technique) for issue in readiness.seed_group_issues] == [(0, None)]
        assert re.search(expected, _verdict(readiness))
        with pytest.raises(ValueError, match=expected):
            await _prepare_async(scenario)


async def test_readiness_checks_the_scenario_contract_but_not_unregistered_techniques_async() -> None:
    plain = AttackSeedGroup(seeds=[SeedObjective(value="Plain objective")])
    with patch.object(AssertPolicy, "_get_technique_factories", return_value={}):
        assert (await _scenario(seed_groups=_groups()).readiness_checker.check_async()).issues == []
        readiness = await _scenario(seed_groups=[*_groups(), plain]).readiness_checker.check_async()
    # The passed group that fails the contract is still rejected by position.
    [rejected] = [issue for issue in readiness.seed_group_issues if issue.outcome is SeedGroupOutcome.REJECTED]
    assert rejected.index == 3
    assert "(assert_generation)" in rejected.reason
    assert "(assert_generation)" in _verdict(readiness)


class _AssembledPolicy(AssertPolicy):
    REQUIRED_DATASETS = ("ingredient",)


@pytest.mark.parametrize("scenario_class", [AssertPolicy, _AssembledPolicy], ids=["selection", "required_data"])
def test_estimate_reads_no_datasets(scenario_class: type[AssertPolicy]) -> None:
    scenario = scenario_class()
    scenario.set_params_from_args(
        args={
            **_scenario(seed_groups=_groups()).params,
            "seed_groups": _query("stored"),
        }
    )
    with (
        patch.object(DatasetAttackConfiguration, "_resolve_attack_groups_async", new_callable=AsyncMock) as resolve,
        patch.object(
            DatasetAttackConfiguration, "get_attack_groups_by_dataset_async", new_callable=AsyncMock
        ) as read_groups,
        patch.object(CentralMemory.get_memory_instance(), "draw_seed_group_keys_async", new_callable=AsyncMock) as draw,
    ):
        scenario.get_run_size_estimate()
    resolve.assert_not_awaited()
    read_groups.assert_not_awaited()
    draw.assert_not_awaited()


def _profile(**facts: Any) -> SeedDatasetGroupProfile:
    values: dict[str, Any] = {
        "dataset_name": "imported",
        "group_count": 3,
        "single_objective": True,
        "single_seed": False,
        "has_user_prompt": True,
        "has_non_user_prompt": False,
        "has_simulated_conversation": False,
        "metadata_keys": ("policy",),
    }
    return SeedDatasetGroupProfile(**{**values, **facts})


_POLICY = SeedGroupCheck(
    name="policy", description="policy metadata", validator=Mock(), objective_metadata_key="policy"
)
_UNKEYED = SeedGroupCheck(name="shape", description="case shape", validator=Mock())
_RUBRIC = SeedGroupCheck(name="rubric", description="grading rubric", objective_condition_type=SatisfiesRubric)


async def _list_profiled_async(requirements: SeedGroupRequirements, profile: SeedDatasetGroupProfile) -> list[str]:
    """List one stored dataset with the given facts for a scenario with the given requirements."""
    memory = MagicMock(spec=MemoryInterface)
    memory.get_seed_dataset_group_profiles_async = AsyncMock(return_value=[profile])
    datasets = ScenarioDatasets(
        settings=ScenarioSettings(),
        required_datasets=[],
        defaults=ScenarioDatasetSettings(),
        options=ScenarioDatasetOptions(),
        requirements=requirements,
        memory=memory,
    )
    return await datasets.list_compatible_async(
        dataset_names=[profile.dataset_name], loaded_dataset_names=[profile.dataset_name]
    )


@pytest.mark.parametrize(
    ("requirements", "facts", "ruled_out"),
    [
        (SeedGroupRequirements(checks=(_POLICY,)), {}, False),
        (SeedGroupRequirements(checks=(_POLICY,)), {"single_objective": False}, True),
        (SeedGroupRequirements(checks=(_POLICY,)), {"metadata_keys": ()}, True),
        (SeedGroupRequirements(checks=(_RUBRIC,)), {"condition_types": ("satisfies_rubric",)}, False),
        (
            SeedGroupRequirements(checks=(_RUBRIC,)),
            {},
            True,
        ),
        (
            SeedGroupRequirements(checks=(_RUBRIC,)),
            {"condition_types": ("satisfies_rubric",), "single_objective": False},
            True,
        ),
        # A check that reads no objective metadata key or condition type can't rule a dataset out from stored facts.
        (SeedGroupRequirements(checks=(_UNKEYED,)), {"metadata_keys": ()}, False),
        # Attack groups can't be built without exactly one objective, whatever else the scenario requires.
        (SeedGroupRequirements(checks=(_UNKEYED,)), {"single_objective": False}, True),
        (SeedGroupRequirements(required_user_prompt=True), {"single_objective": False}, True),
        (SeedGroupRequirements(required_user_prompt=True), {"has_user_prompt": False}, True),
        (SeedGroupRequirements(objective_only=True), {}, True),
        (SeedGroupRequirements(objective_only=True, try_adapt=True), {}, False),
        (SeedGroupRequirements(objective_only=True), {"single_seed": True}, False),
        (SeedGroupRequirements(user_prompts_only=True), {"has_non_user_prompt": True}, True),
        (SeedGroupRequirements(user_prompts_only=True), {"has_simulated_conversation": True}, True),
        (SeedGroupRequirements(user_prompts_only=True), {}, False),
    ],
)
async def test_candidate_profiles_rule_out_only_datasets_that_cannot_comply_async(
    *, requirements: SeedGroupRequirements, facts: dict[str, Any], ruled_out: bool
) -> None:
    listed = await _list_profiled_async(requirements, _profile(**facts))
    assert listed == ([] if ruled_out else ["imported"])


@pytest.mark.parametrize(
    ("facts", "reason"),
    [({"metadata_keys": ()}, "'policy'"), ({"single_objective": False}, "exactly one objective")],
    ids=["missing_key", "not_one_objective"],
)
async def test_candidate_profile_rule_outs_are_logged_with_dataset_and_reason_async(
    caplog: pytest.LogCaptureFixture, facts: dict[str, Any], reason: str
) -> None:
    requirements = SeedGroupRequirements(checks=(_POLICY,))
    with caplog.at_level(logging.DEBUG, logger="pyrit.scenario.datasets.scenario_datasets"):
        assert await _list_profiled_async(requirements, _profile(**facts)) == []
    [record] = [record for record in caplog.records if record.levelno == logging.DEBUG]
    assert reason in record.getMessage()
    assert "'imported'" in record.getMessage()


async def test_candidate_hints_never_run_a_schema_validator_async() -> None:
    scenario = _scenario(seed_groups=_groups())
    requirements = scenario.get_requirements().seed_group
    parser = Mock(side_effect=AssertionError("Listing must not parse taxonomy bodies."))
    requirements = replace(requirements, checks=(replace(requirements.checks[0], validator=parser),))
    profile = SeedDatasetGroupProfile(
        dataset_name="imported",
        group_count=4,
        single_objective=True,
        single_seed=False,
        has_user_prompt=True,
        has_non_user_prompt=False,
        has_simulated_conversation=False,
        metadata_keys=("assert_generation",),
    )
    assert await _list_profiled_async(requirements, profile) == ["imported"]
    parser.assert_not_called()


async def test_key_presence_is_not_validated_policy_metadata_async() -> None:
    groups = _groups()
    groups[1].objective.metadata = {"assert_generation": {"taxonomy": {}}}
    readiness = await _scenario(seed_groups=groups).readiness_checker.check_async()
    [rejected] = [issue for issue in readiness.seed_group_issues if issue.outcome is SeedGroupOutcome.REJECTED]
    assert rejected.index == 1
    assert "ASSERT generation metadata" in rejected.reason


async def _store_listing_async(name: str, *, include_adversarial_prompt: bool = True) -> None:
    groups = make_assert_result(
        config=make_assert_config(group_count=2, include_adversarial_prompt=include_adversarial_prompt)
    ).seed_groups
    seeds = [seed for group in groups for seed in group.seeds]
    for seed in seeds:
        seed.dataset_name = name
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(seeds=seeds, added_by="test")


def _listing_scenario(scenario_class: type[AssertPolicy] = AssertPolicy, **args: Any) -> AssertPolicy:
    scenario = scenario_class()
    scenario.set_params_from_args(args=args)
    return scenario


class _RestrictedPolicy(AssertPolicy):
    DATASET_OPTIONS = ScenarioDatasetOptions(mode=DatasetSelectionMode.SUBSET, allowed_names=["imported"])


async def _refusal_async(name: str) -> str:
    return _verdict(await _scenario(seed_groups=_query(name)).readiness_checker.check_async())


async def test_compatible_listing_offers_what_stored_facts_allow_and_readiness_refuses_bad_contents_async() -> None:
    await _store_listing_async("conversation_cases")
    await _store_listing_async("prompt_cases", include_adversarial_prompt=False)
    invalid_case = (
        make_assert_result(config=make_assert_config(group_count=1, include_adversarial_prompt=False))
        .seed_groups[0]
        .objective
    )
    invalid_case.dataset_name = "invalid_case"
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(
        seeds=[
            invalid_case,
            SeedObjective(value="Generic objective", dataset_name="ordinary"),
            SeedObjective(value="Malformed policy", dataset_name="malformed", metadata={"assert_generation": {}}),
        ],
        added_by="test",
    )
    stored = ["conversation_cases", "prompt_cases", "invalid_case", "ordinary", "malformed"]
    with (
        patch.object(
            AssertPolicy,
            "_get_technique_factories",
            side_effect=AssertionError("Dataset eligibility must not depend on delivery techniques."),
        ),
        patch.object(
            DatasetAttackConfiguration,
            "get_attack_groups_by_dataset_async",
            side_effect=AssertionError("Listing must not read dataset contents."),
        ),
        patch.object(
            CentralMemory.get_memory_instance(),
            "get_seeds_async",
            side_effect=AssertionError("Listing must not read dataset contents."),
        ),
    ):
        names = await _listing_scenario().datasets.list_compatible_async(
            dataset_names=["unloaded", *stored], loaded_dataset_names=stored
        )
    # Stored facts rule out the dataset without ASSERT metadata, but can't tell whether the metadata is valid.
    assert names == ["conversation_cases", "prompt_cases", "invalid_case", "malformed"]
    for name in ("invalid_case", "malformed"):
        assert "ASSERT generation metadata" in await _refusal_async(name)


async def test_a_listed_dataset_whose_groups_cannot_be_built_is_refused_with_the_reason_async() -> None:
    objective = (
        make_assert_result(config=make_assert_config(group_count=1, include_adversarial_prompt=False))
        .seed_groups[0]
        .objective
    )
    group_id = uuid4()
    # Valid ASSERT metadata, but a system and a user prompt share one sequence, so no AttackSeedGroup can be built.
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(
        seeds=[
            SeedObjective(
                value=objective.value, metadata=objective.metadata, dataset_name="broken", prompt_group_id=group_id
            ),
            SeedPrompt(value="System", role="system", sequence=1, dataset_name="broken", prompt_group_id=group_id),
            SeedPrompt(value="User", role="user", sequence=1, dataset_name="broken", prompt_group_id=group_id),
        ],
        added_by="test",
    )
    assert await _listing_scenario().datasets.list_compatible_async(
        dataset_names=["broken"], loaded_dataset_names=["broken"]
    ) == ["broken"]
    assert re.search(r"Skipped 1 seed group: .*Inconsistent roles", await _refusal_async("broken"))


async def test_compatible_listing_keeps_subset_restrictions_and_mixed_datasets_async() -> None:
    await _store_listing_async("imported")
    await _store_listing_async("other")
    names = ["imported", "other"]
    listing = _listing_scenario(_RestrictedPolicy)
    assert await listing.datasets.list_compatible_async(dataset_names=names, loaded_dataset_names=names) == ["imported"]
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(
        seeds=[SeedObjective(value="Ordinary objective", dataset_name="imported")], added_by="test"
    )
    # A draw skips the seed groups it can't use, so the dataset is still offered for the ones that may.
    assert await listing.datasets.list_compatible_async(dataset_names=names, loaded_dataset_names=names) == ["imported"]


async def test_compatible_listing_offers_unstored_datasets_only_when_the_scenario_names_them_async() -> None:
    names = ["imported", "other"]
    assert await _listing_scenario(_RestrictedPolicy).datasets.list_compatible_async(
        dataset_names=names, loaded_dataset_names=[]
    ) == ["imported"]
    assert await _listing_scenario().datasets.list_compatible_async(dataset_names=names, loaded_dataset_names=[]) == []


_ASSERT_METADATA = SeedGroupRequirements(
    checks=(
        SeedGroupCheck(
            name="assert_generation",
            description="ASSERT generation metadata",
            validator=lambda group: AssertGroupMetadata.from_metadata(group.objective.metadata),
            objective_metadata_key=AssertGroupMetadata.METADATA_KEY,
        ),
    )
)


def _objective_only_assert_groups(count: int) -> list[AttackSeedGroup]:
    return [
        AttackSeedGroup(seeds=[group.objective])
        for group in make_assert_result(
            config=make_assert_config(group_count=count, include_adversarial_prompt=False)
        ).seed_groups
    ]


class _CheckedScam(Scam):
    """A base-path scenario that declares requirements, as the next scenario with requirements would."""

    REQUIREMENTS = ScenarioRequirements(seed_group=_ASSERT_METADATA)
    checked: ClassVar[list[int]] = []

    async def _prepare_seed_groups_async(
        self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]], *, for_launch: bool
    ) -> dict[str, list[AttackSeedGroup]]:
        self.checked.append(sum(len(groups) for groups in seed_groups_by_dataset.values()))
        if any(
            group.objective.value.startswith("Rejected")
            for groups in seed_groups_by_dataset.values()
            for group in groups
        ):
            raise DatasetConstraintError("The scenario rejects this selection.")
        return seed_groups_by_dataset


@pytest.mark.parametrize("rejected", [False, True])
async def test_base_launch_validates_and_assesses_one_population_async(rejected: bool) -> None:
    # Scam's techniques take objective-only groups; the ASSERT metadata satisfies the declared requirement.
    groups = _objective_only_assert_groups(3)
    if rejected:
        groups[2].objective.value = "Rejected policy case."
    _CheckedScam.checked = []
    # Stand-ins for Scam's default techniques, so the base dataset checks can resolve them.
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [
            AttackTechniqueFactory(name=name, attack_class=PromptSendingAttack)
            for name in ("context_compliance", "role_play_persuasion_written")
        ]
    )
    with (
        patch.object(Scenario, "_get_default_objective_scorer", return_value=SubStringScorer(substring="test")),
        override_default_adversarial_target(MockPromptTarget()),
    ):
        scenario = _CheckedScam()
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "seed_groups": groups,
            }
        )
        # Declaring requirements is what makes the GUI offer only compatible stored datasets.
        assert scenario.get_dataset_options().compatible_only is True
        assert Scam().get_dataset_options().compatible_only is False
        if rejected:
            with pytest.raises(DatasetConstraintError, match="rejects this selection"):
                await _prepare_async(scenario)
        else:
            runner = await _prepare_async(scenario)
            used = {id(group) for attack in runner.atomic_attacks for group in attack.seed_groups}
            assert len(used) == 3
    # The hook sees the whole list once.
    assert _CheckedScam.checked == [3]


@pytest.mark.parametrize("resume", [False, True], ids=["fresh_launch", "resume"])
async def test_only_resume_says_the_scenario_requirements_changed_since_planning_async(resume: bool) -> None:
    groups = _objective_only_assert_groups(2)
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [
            AttackTechniqueFactory(name=name, attack_class=PromptSendingAttack)
            for name in ("context_compliance", "role_play_persuasion_written")
        ]
    )
    reviewed = SeedGroupCheck(
        name="reviewed", description="reviewed policy case", validator=Mock(side_effect=ValueError("not reviewed"))
    )
    stricter = ScenarioRequirements(seed_group=replace(_ASSERT_METADATA, checks=(*_ASSERT_METADATA.checks, reviewed)))
    args = {"objective_target": MockPromptTarget(), "seed_groups": groups}
    with (
        patch.object(Scenario, "_get_default_objective_scorer", return_value=SubStringScorer(substring="test")),
        override_default_adversarial_target(MockPromptTarget()),
    ):
        result_id = None
        if resume:
            planned = _CheckedScam()
            planned.set_params_from_args(args=args)
            result_id = (await _prepare_async(planned)).scenario_result_id
        scenario = _CheckedScam()
        scenario.set_params_from_args(args=args)
        runner = ScenarioRunner(scenario, scenario_result_id=result_id)
        with (
            patch.object(_CheckedScam, "REQUIREMENTS", stricter),
            pytest.raises(DatasetConstraintError, match=r"\(reviewed\): not reviewed") as raised,
        ):
            await runner.prepare_async()
    # A fresh launch has no earlier plan, so only resume blames a requirement change.
    changed = "This scenario's requirements changed since the run was planned; start a new run."
    assert (changed in str(raised.value)) is resume


def _stored_scam(dataset_name: str) -> Scam:
    scenario = Scam(objective_scorer=SubStringScorer(substring="test"))
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "seed_groups": _query(dataset_name),
        }
    )
    return scenario


async def test_readiness_without_seed_checks_fails_a_stored_selection_as_launch_does_async() -> None:
    # Scam declares no seed checks, and both default techniques take only objective-only groups.
    stored = [
        AttackSeedGroup(seeds=[SeedObjective(value=f"Stored objective {index}."), SeedPrompt(value="Hi.", role="user")])
        for index in range(2)
    ]
    await _store_async(stored, dataset_name="prompted")
    expected = "No seed group in the selected datasets can run.*Skipped 2 seed groups"
    with override_default_adversarial_target(MockPromptTarget()):
        assert re.search(expected, _verdict(await _stored_scam("prompted").readiness_checker.check_async()))
        with pytest.raises(ValueError, match=expected):
            await ScenarioRunner(_stored_scam("prompted")).prepare_async()


class _CheckedMultilingual(Multilingual):
    """Selects ``prompt_sending``, which only the scenario's readiness factories supply, not the registry."""

    REQUIREMENTS = replace(Multilingual.REQUIREMENTS, seed_group=_ASSERT_METADATA)


@pytest.mark.parametrize("valid", [True, False])
async def test_seed_checks_apply_when_a_technique_has_no_registered_factory_async(valid: bool) -> None:
    groups = _objective_only_assert_groups(2)
    if not valid:
        groups.append(AttackSeedGroup(seeds=[SeedObjective(value="Objective without ASSERT metadata.")]))
    chat = MockPromptTarget()
    chat.apply_capabilities(
        capabilities=chat.capabilities.model_copy(
            update={"supports_multi_turn": True, "supports_editable_history": True}
        )
    )
    with (
        patch.object(Scenario, "_get_default_objective_scorer", return_value=SubStringScorer(substring="test")),
        override_default_adversarial_target(chat),
    ):
        scenario = _CheckedMultilingual()
        assert "prompt_sending" not in AttackTechniqueRegistry.get_registry_singleton().get_factories()
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [scenario.technique_class("prompt_sending")],
                "seed_groups": groups,
                "languages": ["French"],
                "include_baseline": False,
            }
        )
        if not valid:
            # Readiness marks the passed group rejected by position and fails on it, as launch does.
            readiness = await scenario.readiness_checker.check_async()
            [rejected] = [issue for issue in readiness.seed_group_issues if issue.outcome is SeedGroupOutcome.REJECTED]
            assert rejected.index == 2
            assert "(assert_generation)" in rejected.reason
            assert "assert_generation" in _verdict(readiness)
            with pytest.raises(DatasetConstraintError, match="assert_generation"):
                await _prepare_async(scenario)
            return
        scenario.get_run_size_estimate()
        runner = await _prepare_async(scenario)
    assert {group.objective.value for attack in runner.atomic_attacks for group in attack.seed_groups} == {
        group.objective.value for group in groups
    }
