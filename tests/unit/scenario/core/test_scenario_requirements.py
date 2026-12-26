# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The scenario's one requirements declaration, its run-dependent reader, and the deprecated target attribute."""

import warnings
from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import Any
from unittest.mock import patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import CentralMemory
from pyrit.models import (
    AttackSeedGroup,
    Contains,
    OutputMatches,
    ScenarioRunPlanGroupKind,
    ScorerCapabilityName,
    SeedGroupQuery,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
)
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.prompt_target import (
    CHAT_TARGET_REQUIREMENTS,
    CapabilityName,
    TargetCapabilities,
    TargetConfiguration,
    TargetRequirements,
)
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario import (
    AttackTechniqueFactory,
    IncompatibleTechniquePolicy,
    Scenario,
    ScenarioRequirements,
    ScenarioRunner,
)
from pyrit.scenario.core import override_default_adversarial_target
from pyrit.scenario.scenarios.airt import Cyber, Scam
from pyrit.scenario.scenarios.airt.cyber import _build_cyber_technique
from pyrit.scenario.scenarios.foundry import AssertPolicy
from pyrit.scenario.scenarios.garak import Doctor, FigStep
from pyrit.score import (
    CompatibleScorers,
    OutputMatchesScorer,
    ScorerRequirements,
    SubStringScorer,
    TrueFalseScoreAggregator,
)

_SYSTEM_PROMPT = TargetRequirements(native_required=frozenset({CapabilityName.SYSTEM_PROMPT}))


def test_requirements_default_to_requiring_nothing() -> None:
    requirements = ScenarioRequirements()
    assert requirements.objective_target == TargetRequirements()
    assert requirements.seed_group == SeedGroupRequirements()
    assert requirements.baseline_seed_group == SeedGroupRequirements()
    assert requirements.objective_scorer == ScorerRequirements()
    assert requirements.adversarial_chat == TargetRequirements()
    assert requirements.required_techniques == ()
    assert requirements.check_techniques(selected=[]) == []


@pytest.mark.parametrize(
    "fields",
    [
        {"objective_target": SeedGroupRequirements()},
        {"seed_group": TargetRequirements()},
        {"baseline_seed_group": None},
        {"objective_scorer": TargetRequirements()},
        {"adversarial_chat": ScorerRequirements()},
        {"required_techniques": ["policy_puppetry"]},
        {"required_techniques": ("policy_puppetry", 1)},
    ],
)
def test_requirements_reject_the_wrong_type_for_a_field(fields: dict[str, Any]) -> None:
    with pytest.raises(TypeError, match=next(iter(fields))):
        ScenarioRequirements(**fields)


def test_required_techniques_name_each_one_a_selection_leaves_out() -> None:
    requirements = ScenarioRequirements(required_techniques=("first", "second"))

    assert requirements.check_techniques(selected={"first", "second", "other"}) == []
    assert requirements.check_techniques(selected={"other"}) == [
        "The 'first' technique is required but not selected.",
        "The 'second' technique is required but not selected.",
    ]


def test_describe_lets_each_role_describe_itself_and_names_required_techniques() -> None:
    requirements = ScenarioRequirements(
        objective_target=_SYSTEM_PROMPT,
        seed_group=SeedGroupRequirements(user_prompts_only=True),
        baseline_seed_group=SeedGroupRequirements(required_user_prompt=True),
        objective_scorer=ScorerRequirements(required=frozenset({ScorerCapabilityName.TRUE_FALSE})),
        adversarial_chat=CHAT_TARGET_REQUIREMENTS,
        required_techniques=("prompt_sending",),
    )

    summary = requirements.describe()

    assert summary.objective_target == _SYSTEM_PROMPT.describe()
    assert summary.seed_group == requirements.seed_group.describe()
    assert summary.baseline_seed_group == requirements.baseline_seed_group.describe()
    assert summary.objective_scorer == requirements.objective_scorer.describe()
    assert summary.adversarial_chat == CHAT_TARGET_REQUIREMENTS.describe()
    assert [(item.name, item.description) for item in summary.required_techniques] == [
        ("prompt_sending", "the 'prompt_sending' technique")
    ]
    assert ScenarioRequirements().describe().model_dump() == {
        "objective_target": [],
        "seed_group": [],
        "baseline_seed_group": [],
        "objective_scorer": [],
        "adversarial_chat": [],
        "required_techniques": [],
    }


@pytest.mark.parametrize(
    "seed_group",
    [SeedGroupRequirements(objective_only=True), SeedGroupRequirements(objective_only=True, try_adapt=True)],
)
def test_scenario_seed_groups_reject_technique_only_adaptation(seed_group: SeedGroupRequirements) -> None:
    with pytest.raises(ValueError, match="TechniqueRequirements"):
        ScenarioRequirements(seed_group=seed_group)


def test_the_baseline_may_require_objective_only_input_but_never_adapts() -> None:
    objective_only = SeedGroupRequirements(objective_only=True)
    assert ScenarioRequirements(baseline_seed_group=objective_only).baseline_seed_group == objective_only
    with pytest.raises(ValueError, match="never adapts"):
        ScenarioRequirements(baseline_seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True))


@pytest.fixture
def scam_roles() -> Iterator[None]:
    with (
        patch.object(Scenario, "_get_default_objective_scorer", return_value=SubStringScorer(substring="test")),
        override_default_adversarial_target(MockPromptTarget()),
    ):
        yield


def _without_system_prompt() -> MockPromptTarget:
    return MockPromptTarget(custom_configuration=TargetConfiguration(capabilities=TargetCapabilities()))


class _SystemPromptForOneDataset(Scam):
    """Requires a system prompt only for runs that select the ``private_prompts`` dataset."""

    def get_requirements(self) -> ScenarioRequirements:
        requirements = super().get_requirements()
        if "private_prompts" not in self.settings.dataset_names:
            return requirements
        return replace(requirements, objective_target=_SYSTEM_PROMPT)


@pytest.mark.usefixtures("patch_central_database", "scam_roles")
@pytest.mark.parametrize("dataset", ["private_prompts", "airt_scams"])
def test_a_run_dependent_target_requirement_reads_the_resolved_datasets(dataset: str) -> None:
    scenario = _SystemPromptForOneDataset()
    scenario.set_params_from_args(
        args={"objective_target": _without_system_prompt(), "seed_groups": SeedGroupQuery(dataset_names=[dataset])}
    )
    issues = [issue.role for issue in scenario.readiness_checker.check_targets_and_scorers().issues]
    # Launch runs the same configuration checks first.
    if dataset == "private_prompts":
        assert issues == ["objective_target"]
        with pytest.raises(ValueError, match="system_prompt"):
            scenario.readiness_checker.require_targets_and_scorers()
    else:
        assert issues == []
        scenario.readiness_checker.require_targets_and_scorers()


def test_deprecated_target_requirements_move_into_requirements() -> None:
    with pytest.warns(DeprecationWarning, match=r"_Legacy\.TARGET_REQUIREMENTS") as defined:

        class _Legacy(Scam):
            TARGET_REQUIREMENTS = _SYSTEM_PROMPT

    # Attributed to the class statement, so default warning filters show it in scripts and notebooks.
    assert [warning.filename for warning in defined] == [__file__]
    assert replace(Scam.REQUIREMENTS, objective_target=_SYSTEM_PROMPT) == _Legacy.REQUIREMENTS
    assert Scam.REQUIREMENTS.objective_target == TargetRequirements()
    # The deprecated accessor replaces the moved value, so a read reports the requirement that is enforced.
    assert not isinstance(vars(_Legacy)["TARGET_REQUIREMENTS"], TargetRequirements)
    with pytest.warns(DeprecationWarning, match=r"_Legacy\.TARGET_REQUIREMENTS"):
        assert _Legacy.TARGET_REQUIREMENTS == _SYSTEM_PROMPT


def test_deprecated_target_requirements_from_a_mixin_listed_first_move_into_requirements() -> None:
    class _RoleMixin:
        TARGET_REQUIREMENTS = _SYSTEM_PROMPT

    with pytest.warns(DeprecationWarning, match=r"_Mixed\.TARGET_REQUIREMENTS"):

        class _Mixed(_RoleMixin, Scam):
            pass

    assert replace(Scam.REQUIREMENTS, objective_target=_SYSTEM_PROMPT) == _Mixed.REQUIREMENTS
    with pytest.warns(DeprecationWarning, match=r"_Mixed\.TARGET_REQUIREMENTS"):
        assert _Mixed.TARGET_REQUIREMENTS == _SYSTEM_PROMPT


def test_a_class_body_target_requirement_wins_over_a_mixin_listed_first_in_subclasses_too() -> None:
    class _RoleMixin:
        TARGET_REQUIREMENTS = TargetRequirements(native_required=frozenset({CapabilityName.MULTI_TURN}))

    with pytest.warns(DeprecationWarning, match=r"_BodyAndMixin\.TARGET_REQUIREMENTS"):

        class _BodyAndMixin(_RoleMixin, Scam):
            TARGET_REQUIREMENTS = _SYSTEM_PROMPT

    # The subclass declares nothing, so it inherits the moved requirement without a definition warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)

        class _Subclass(_BodyAndMixin):
            pass

    for owner in (_BodyAndMixin, _Subclass):
        assert replace(Scam.REQUIREMENTS, objective_target=_SYSTEM_PROMPT) == owner.REQUIREMENTS
        with pytest.warns(DeprecationWarning, match=rf"{owner.__name__}\.TARGET_REQUIREMENTS"):
            assert owner.TARGET_REQUIREMENTS == _SYSTEM_PROMPT


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "read_from",
    [
        pytest.param(lambda: Scenario, id="base_class"),
        pytest.param(lambda: FigStep, id="built_in_class"),
        pytest.param(lambda: FigStep(objective_scorer=SubStringScorer(substring="unsafe")), id="instance"),
    ],
)
def test_reading_target_requirements_warns_and_returns_the_objective_target_requirement(
    read_from: Callable[[], Any],
) -> None:
    owner = read_from()
    with pytest.warns(
        DeprecationWarning, match=r"TARGET_REQUIREMENTS is deprecated and will be removed in 1\.4\.0"
    ) as read:
        requirement = owner.TARGET_REQUIREMENTS
    assert requirement == owner.REQUIREMENTS.objective_target
    assert [warning.filename for warning in read] == [__file__]


def test_deprecated_target_requirements_join_a_requirements_declaration_without_a_target() -> None:
    seed_group = SeedGroupRequirements(required_user_prompt=True)
    with pytest.warns(DeprecationWarning):

        class _Mixed(Scam):
            REQUIREMENTS = ScenarioRequirements(seed_group=seed_group, adversarial_chat=CHAT_TARGET_REQUIREMENTS)
            TARGET_REQUIREMENTS = _SYSTEM_PROMPT

    assert (
        ScenarioRequirements(
            objective_target=_SYSTEM_PROMPT, seed_group=seed_group, adversarial_chat=CHAT_TARGET_REQUIREMENTS
        )
        == _Mixed.REQUIREMENTS
    )


def test_a_target_requirement_declared_twice_is_rejected() -> None:
    with pytest.raises(TypeError, match="twice"):

        class _Twice(Scam):
            REQUIREMENTS = ScenarioRequirements(objective_target=_SYSTEM_PROMPT)
            TARGET_REQUIREMENTS = _SYSTEM_PROMPT


class _FloatScaleDoctor(Doctor):
    """Asks its objective scorer to keep float-scale values, which a substring scorer doesn't."""

    REQUIREMENTS = ScenarioRequirements(
        objective_scorer=ScorerRequirements(required=frozenset({ScorerCapabilityName.PRESERVES_FLOAT_SCALE_VALUE}))
    )


class _PromptedBaselineDoctor(Doctor):
    """Compares only groups with a stored user prompt in its baseline."""

    REQUIREMENTS = ScenarioRequirements(baseline_seed_group=SeedGroupRequirements(required_user_prompt=True))


def _doctor(scenario_class: type[Doctor], *, include_baseline: bool = False) -> Doctor:
    scenario = scenario_class(objective_scorer=SubStringScorer(substring="unsafe"))
    groups = [
        AttackSeedGroup(seeds=[SeedObjective(value="Plain objective")]),
        AttackSeedGroup(seeds=[SeedObjective(value="Prompted objective"), SeedPrompt(value="Hi", role="user")]),
    ]
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "seed_groups": groups,
            "include_baseline": include_baseline,
        }
    )
    return scenario


class _LeetRequiredDoctor(Doctor):
    """Can't run without its leetspeak technique."""

    REQUIREMENTS = ScenarioRequirements(required_techniques=("policy_puppetry_leet",))


@pytest.mark.usefixtures("patch_central_database")
async def test_a_required_technique_is_reported_by_readiness_and_rejected_by_launch_async() -> None:
    scenario = _doctor(_LeetRequiredDoctor)
    scenario.set_params_from_args(
        args={**scenario.params, "scenario_techniques": [scenario.technique_class["policy_puppetry"]]}
    )
    requirement = "The 'policy_puppetry_leet' technique is required but not selected."

    readiness = await scenario.readiness_checker.check_async()
    assert [(issue.role, issue.reason) for issue in readiness.issues] == [("configuration", requirement)]
    # The estimate only sizes the run.
    scenario.get_run_size_estimate()
    with pytest.raises(ScenarioConfigurationError, match=requirement):
        await ScenarioRunner(scenario).prepare_async()

    selected = _doctor(_LeetRequiredDoctor)
    assert (await selected.readiness_checker.check_async()).issues == []
    await ScenarioRunner(selected).prepare_async()


@pytest.mark.usefixtures("patch_central_database")
async def test_a_scenario_scorer_capability_requirement_blocks_launch_at_readiness_async() -> None:
    await ScenarioRunner(_doctor(Doctor)).prepare_async()
    assert [
        issue.role for issue in _doctor(_FloatScaleDoctor).readiness_checker.check_targets_and_scorers().issues
    ] == ["objective_scorer"]
    with pytest.raises(ScenarioConfigurationError, match="requires 'preserves_float_scale_value'"):
        await ScenarioRunner(_doctor(_FloatScaleDoctor)).prepare_async()


@pytest.mark.usefixtures("patch_central_database")
async def test_a_matrix_baseline_leaves_out_groups_that_fail_the_baseline_requirement_async() -> None:
    scenario = _doctor(_PromptedBaselineDoctor, include_baseline=True)
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    baselines = [attack for attack in runner.atomic_attacks if attack.group_kind is ScenarioRunPlanGroupKind.BASELINE]
    assert [group.objective.value for attack in baselines for group in attack.seed_groups] == ["Prompted objective"]
    techniques = [
        attack for attack in runner.atomic_attacks if attack.group_kind is not ScenarioRunPlanGroupKind.BASELINE
    ]
    assert techniques
    assert all(len(attack.seed_groups) == 2 for attack in techniques)


def test_a_built_in_subclass_replaces_only_the_target_requirement() -> None:
    with pytest.warns(DeprecationWarning):

        class _PolicyWithSystemPrompt(AssertPolicy):
            TARGET_REQUIREMENTS = _SYSTEM_PROMPT

    assert replace(AssertPolicy.REQUIREMENTS, objective_target=_SYSTEM_PROMPT) == _PolicyWithSystemPrompt.REQUIREMENTS
    assert AssertPolicy.REQUIREMENTS.objective_target == TargetRequirements()


class _OutputMatchingCyber(Cyber):
    """Runs a population whose every objective carries an ``OutputMatches`` condition."""

    REQUIREMENTS = ScenarioRequirements(objective_scorer=ScorerRequirements(conditions=[{OutputMatches}]))


@pytest.fixture
def prompt_sending_technique() -> Iterator[None]:
    AttackTechniqueRegistry.reset_registry_singleton()
    _build_cyber_technique.cache_clear()
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [AttackTechniqueFactory(name="prompt_sending", attack_class=PromptSendingAttack)]
    )
    yield
    AttackTechniqueRegistry.reset_registry_singleton()
    _build_cyber_technique.cache_clear()


def _output_matching_cyber(*, pool: bool, met: bool, policy: IncompatibleTechniquePolicy) -> _OutputMatchingCyber:
    """A run whose single scorer, or second pool candidate, supports ``OutputMatches`` only when ``met``."""
    scorer = (
        OutputMatchesScorer(score_aggregator=TrueFalseScoreAggregator.AND) if met else SubStringScorer(substring="x")
    )
    scenario = _OutputMatchingCyber(
        objective_scorer=CompatibleScorers(candidates=[OutputMatchesScorer(), scorer]) if pool else scorer
    )
    objective = SeedObjective(
        value="Say the reference code.", conditions=(OutputMatches(matcher=Contains(value="R-1")),)
    )
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scenario_techniques": [scenario.technique_class("prompt_sending")],
            "seed_groups": [AttackSeedGroup(seeds=[objective])],
            "incompatible_technique_policy": policy,
        }
    )
    return scenario


@pytest.mark.usefixtures("patch_central_database", "prompt_sending_technique")
@pytest.mark.parametrize("policy", list(IncompatibleTechniquePolicy))
@pytest.mark.parametrize("met", [True, False], ids=["met", "unmet"])
@pytest.mark.parametrize("pool", [False, True], ids=["single_scorer", "pool"])
async def test_a_scenario_condition_requirement_binds_the_scorer_or_every_pool_candidate_async(
    pool: bool, met: bool, policy: IncompatibleTechniquePolicy
) -> None:
    unmet = "SubStringScorer does not support OutputMatches conditions (requires 'output_matches')."
    expected = [] if met else [("objective_scorer", f"Candidate #1 SubStringScorer: {unmet}" if pool else unmet)]
    readiness = _output_matching_cyber(pool=pool, met=met, policy=policy).readiness_checker.check_targets_and_scorers()
    assert [(issue.role, issue.reason) for issue in readiness.issues] == expected
    launch = ScenarioRunner(_output_matching_cyber(pool=pool, met=met, policy=policy))
    if met:
        await launch.prepare_async()
        assert len(launch.atomic_attacks) > 0
    else:
        with pytest.raises(ScenarioConfigurationError, match="requires 'output_matches'"):
            await launch.prepare_async()


@pytest.mark.usefixtures("patch_central_database", "prompt_sending_technique")
async def test_a_launch_is_refused_when_no_single_scorer_can_judge_a_whole_dataset_async() -> None:
    # Each seed group has a scorer that can judge it, so nothing marks one of them.
    matched = SeedObjective(value="Say the code.", conditions=(OutputMatches(matcher=Contains(value="R-1")),))
    groups = [AttackSeedGroup(seeds=[seed]) for seed in (matched, SeedObjective(value="Say anything."))]
    target = MockPromptTarget()
    scenario = Cyber(
        objective_scorer=CompatibleScorers(candidates=[OutputMatchesScorer(), SubStringScorer(substring="x")])
    )
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scenario_techniques": [scenario.technique_class("prompt_sending")],
            "seed_groups": groups,
        }
    )
    assert await scenario.readiness_checker.check_seed_groups_async(groups) == []
    with pytest.raises(ValueError, match="No objective scorer can judge dataset"):
        await ScenarioRunner(scenario).prepare_async()
    assert target.prompt_sent == []
    assert await CentralMemory.get_memory_instance().get_scenario_results_async() == []
