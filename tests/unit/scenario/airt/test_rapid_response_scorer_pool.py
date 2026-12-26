# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""RapidResponse with an objective scorer pool: selection, readiness, identity, run plan, and resume."""

from typing import TypeVar
from unittest.mock import MagicMock, patch

import pytest

from pyrit.memory import MemoryInterface
from pyrit.models import (
    ComponentIdentifier,
    ScenarioEvaluationIdentifier,
    ScenarioIdentifier,
    ScenarioRunPlan,
    ScenarioRunPlanGroupKind,
    SeedGroupQuery,
    SeedObjective,
    TargetIdentifier,
)
from pyrit.prompt_target import PromptTarget
from pyrit.registry import AttackTechniqueRegistry, TargetRegistry
from pyrit.scenario import Scenario, ScenarioRequirements
from pyrit.scenario.core.atomic_attack import compute_atomic_group_id
from pyrit.scenario.scenarios.airt import Cyber, Jailbreak, Leakage, RapidResponse
from pyrit.scenario.scenarios.technique import Sweep
from pyrit.score import CompatibleScorers, ScorerCandidate, ScorerRequirements, SubStringScorer
from pyrit.setup.initializers.techniques import build_technique_factories

ScenarioT = TypeVar("ScenarioT", bound=Scenario)

HATE = "harm.hate"
VIOLENCE = "harm.violence"
DATASETS = ["airt_hate", "airt_violence"]
FIXTURES = ["stored_datasets"]


def _target_id(name: str) -> TargetIdentifier:
    return TargetIdentifier(class_name=name, class_module="test")


@pytest.fixture(autouse=True)
def technique_registry():
    from pyrit.scenario.scenarios.airt.cyber import _build_cyber_technique
    from pyrit.scenario.scenarios.airt.leakage import _build_leakage_technique
    from pyrit.scenario.scenarios.airt.rapid_response import _build_rapid_response_technique
    from pyrit.scenario.scenarios.technique.sweep import _build_sweep_technique

    builders = (
        _build_rapid_response_technique,
        _build_cyber_technique,
        _build_leakage_technique,
        _build_sweep_technique,
    )
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    for builder in builders:
        builder.cache_clear()
    adversarial = MagicMock(spec=PromptTarget)
    adversarial.capabilities.includes.return_value = True
    adversarial.get_identifier.return_value = _target_id("MockAdversarialTarget")
    TargetRegistry.get_registry_singleton().instances.register(adversarial, name="adversarial_chat")
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories())
    yield
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    for builder in builders:
        builder.cache_clear()


@pytest.fixture
def objective_target():
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = _target_id("MockObjectiveTarget")
    return target


@pytest.fixture
def judges():
    return SubStringScorer(substring="hate"), SubStringScorer(substring="violence")


def _pool(hate: SubStringScorer, violence: SubStringScorer) -> CompatibleScorers:
    return CompatibleScorers(
        candidates=[
            ScorerCandidate(scorer=hate, evaluation=HATE),
            ScorerCandidate(scorer=violence, evaluation=VIOLENCE),
        ]
    )


@pytest.fixture
async def stored_datasets(patch_central_database: object, sqlite_instance: MemoryInterface) -> None:
    """Store two hate objectives and one violence objective."""
    values = {"airt_hate": ["hate objective 1", "hate objective 2"], "airt_violence": ["violence objective"]}
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedObjective(value=value, dataset_name=name) for name, texts in values.items() for value in texts],
        added_by="test",
    )


def _require(scenario: ScenarioT, **evaluations: str) -> ScenarioT:
    """Make the scenario require an evaluation for each named dataset, as an override does."""
    requirements = {name: ScorerRequirements(evaluation=evaluation) for name, evaluation in evaluations.items()}
    scenario._get_scorer_requirements_by_dataset = lambda: requirements  # type: ignore[method-assign]
    return scenario


def _require_both(scenario: ScenarioT) -> ScenarioT:
    return _require(scenario, airt_hate=HATE, airt_violence=VIOLENCE)


async def _initialize(scenario: ScenarioT, *, target, dataset_names: list[str] = DATASETS) -> ScenarioT:
    from pyrit.scenario.scenarios.airt.rapid_response import _build_rapid_response_technique

    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "seed_groups": SeedGroupQuery(dataset_names=dataset_names, max_seed_groups="all"),
            "include_baseline": True,
            "scenario_techniques": [_build_rapid_response_technique()("flip")],
        }
    )
    await scenario.initialize_async()
    return scenario


def test_scenarios_that_do_not_select_from_pools_reject_them(judges):
    with pytest.raises(TypeError, match="Jailbreak does not accept a CompatibleScorers pool"):
        Jailbreak(objective_scorer=_pool(*judges))


@pytest.mark.usefixtures(*FIXTURES)
@pytest.mark.parametrize("scenario_class", [RapidResponse, Cyber, Leakage, Sweep])
async def test_opted_in_scenarios_judge_each_dataset_with_its_bound_scorer(scenario_class, objective_target, judges):
    hate, violence = judges
    scenario = _require_both(scenario_class(objective_scorer=_pool(hate, violence)))
    scenario.set_params_from_args(
        args={
            "objective_target": objective_target,
            "seed_groups": SeedGroupQuery(dataset_names=DATASETS, max_seed_groups="all"),
            "include_baseline": True,
        }
    )
    await scenario.initialize_async()

    expected = {"airt_hate": hate, "airt_violence": violence}
    seen = set()
    for attack in scenario._atomic_attacks:
        dataset = next(name for name in expected if name in attack.atomic_attack_name)
        assert attack._objective_scorer is expected[dataset], attack.atomic_attack_name
        assert attack.objective_scorer_binding is not None
        seen.add((dataset, attack.group_kind is ScenarioRunPlanGroupKind.BASELINE))
    assert seen == {(dataset, is_baseline) for dataset in expected for is_baseline in (True, False)}


@pytest.mark.usefixtures(*FIXTURES)
class TestRapidResponseScorerPool:
    async def test_each_harm_dataset_is_judged_by_its_bound_scorer(self, objective_target, judges):
        hate, violence = judges
        scenario = await _initialize(
            _require_both(RapidResponse(objective_scorer=_pool(hate, violence))),
            target=objective_target,
        )

        scorers = {attack.atomic_attack_name: attack._objective_scorer for attack in scenario._atomic_attacks}
        assert scorers == {
            "baseline_airt_hate": hate,
            "baseline_airt_violence": violence,
            "flip_airt_hate": hate,
            "flip_airt_violence": violence,
        }

    async def test_run_plan_records_each_selection(self, objective_target, judges):
        scenario = await _initialize(
            _require_both(RapidResponse(objective_scorer=_pool(*judges))),
            target=objective_target,
        )

        plan = scenario._build_run_plan()
        bindings = {group.atomic_attack_name: group.objective_scorer_binding for group in plan.atomic_groups}
        assert {name: binding.evaluation for name, binding in bindings.items()} == {
            "baseline_airt_hate": HATE,
            "baseline_airt_violence": VIOLENCE,
            "flip_airt_hate": HATE,
            "flip_airt_violence": VIOLENCE,
        }
        baseline = next(g for g in plan.atomic_groups if g.atomic_attack_name == "baseline_airt_hate")
        assert baseline.kind is ScenarioRunPlanGroupKind.BASELINE
        assert set(bindings["flip_airt_hate"].model_dump()) == {"candidate_index", "evaluation", "scorer_hash"}
        dumped = plan.model_dump(mode="json", exclude_none=True)
        assert all("objective_scorer_binding" in group for group in dumped["atomic_groups"])

    async def test_single_scorer_run_plan_keeps_its_shape_and_ids(self, objective_target, judges):
        hate, _ = judges
        scenario = await _initialize(
            RapidResponse(objective_scorer=hate),
            target=objective_target,
            dataset_names=["airt_hate"],
        )

        plan = scenario._build_run_plan().model_dump(mode="json", exclude_none=True)
        assert all("objective_scorer_binding" not in group for group in plan["atomic_groups"])
        from pyrit.models import config_hash

        attack = scenario._atomic_attacks[-1]
        assert scenario._get_atomic_group_id(atomic_attack=attack) == config_hash(
            {
                "atomic_attack_name": attack.atomic_attack_name,
                "technique_eval_hash": str(attack.technique_eval_hash),
            }
        )
        assert attack.logical_group_id == scenario._get_atomic_group_id(atomic_attack=attack)

    async def test_the_scorer_selection_report_has_one_entry_per_planned_group(self, objective_target, judges):
        scenario = await _initialize(
            _require_both(RapidResponse(objective_scorer=_pool(*judges))),
            target=objective_target,
        )

        report = scenario.get_scorer_selection_report()

        assert [entry.atomic_attack_name for entry in report.entries] == [
            atomic.atomic_attack_name for atomic in scenario._atomic_attacks
        ]
        for entry, atomic in zip(report.entries, scenario._atomic_attacks, strict=True):
            assert entry.group_kind == atomic.group_kind
            assert entry.selected.candidate_index == atomic.objective_scorer_binding.candidate_index
        violence = [entry for entry in report.entries if entry.atomic_attack_name.endswith("airt_violence")]
        assert {entry.group_kind for entry in violence} == {
            ScenarioRunPlanGroupKind.ATTACK,
            ScenarioRunPlanGroupKind.BASELINE,
        }
        assert all([verdict.reason_kind for verdict in entry.rejected] == ["evaluation"] for entry in violence)

    async def test_the_scorer_selection_report_follows_a_resumed_plan(self, objective_target, judges):
        scenario, stored = await self._saved_plan(objective_target, judges)
        kept = stored.model_copy(update={"atomic_groups": stored.atomic_groups[:1]})

        scenario._apply_persisted_run_plan(stored_plan=kept)

        assert [entry.atomic_attack_name for entry in scenario.get_scorer_selection_report().entries] == [
            kept.atomic_groups[0].atomic_attack_name
        ]

    async def test_a_single_scorer_run_reports_no_pool_selection(self, objective_target, judges):
        scenario = await _initialize(
            RapidResponse(objective_scorer=judges[0]),
            target=objective_target,
            dataset_names=["airt_hate"],
        )

        assert scenario.get_scorer_selection_report().entries == []

    async def test_the_scorer_selection_report_needs_initialization(self, judges):
        with pytest.raises(ValueError, match="initialize_async"):
            RapidResponse(objective_scorer=_pool(*judges)).get_scorer_selection_report()

    async def test_workers_track_pool_groups_under_their_plan_ids(self, objective_target, judges):
        scenario = await _initialize(
            _require_both(RapidResponse(objective_scorer=_pool(*judges))),
            target=objective_target,
        )
        from pyrit.models import config_hash

        planned = {group.atomic_attack_name: group.id for group in scenario._build_run_plan().atomic_groups}
        for attack in scenario._atomic_attacks:
            # Workers publish logical_group_id as the active group, and progress matches it to the plan.
            assert attack.logical_group_id == planned[attack.atomic_attack_name]
            assert attack.logical_group_id != config_hash(
                {
                    "atomic_attack_name": attack.atomic_attack_name,
                    "technique_eval_hash": str(attack.technique_eval_hash),
                }
            )

    async def test_readiness_lists_every_candidate(self, objective_target, judges):
        hate, violence = judges
        scenario = _require_both(RapidResponse(objective_scorer=_pool(hate, violence)))
        scenario.set_params_from_args(
            args={"objective_target": objective_target, "seed_groups": SeedGroupQuery(dataset_names=DATASETS)}
        )

        readiness = scenario._get_configuration_readiness()

        candidates = {
            binding.role: (binding.component, binding.identifier.hash)
            for binding in readiness.bindings
            if binding.role.startswith("objective_scorer")
        }
        assert candidates == {
            "objective_scorer_candidate:0": (HATE, hate.get_identifier().hash),
            "objective_scorer_candidate:1": (VIOLENCE, violence.get_identifier().hash),
        }

    async def test_identity_records_the_pool_but_not_dataset_requirements(self, objective_target, judges):
        hate, violence = judges

        async def identity(pool: CompatibleScorers, *, violence_evaluation: str = VIOLENCE):
            scenario = _require(RapidResponse(objective_scorer=pool), airt_hate=HATE, airt_violence=violence_evaluation)
            await _initialize(scenario, target=objective_target)
            return scenario._build_scenario_identifier()

        base = await identity(_pool(hate, violence))
        assert base.objective_scorer is None
        pool_params = base.get_child("objective_scorer_pool").params
        assert pool_params["evaluations"] == [HATE, VIOLENCE]
        assert "requirements" not in pool_params
        same = await identity(_pool(hate, violence))
        reordered = await identity(
            CompatibleScorers(
                candidates=[
                    ScorerCandidate(scorer=violence, evaluation=VIOLENCE),
                    ScorerCandidate(scorer=hate, evaluation=HATE),
                ]
            )
        )
        assert base.hash == same.hash
        assert base.hash != reordered.hash
        assert ScenarioEvaluationIdentifier(base).eval_hash != ScenarioEvaluationIdentifier(reordered).eval_hash

        # A requirement that changes a selection changes the plan's group ids instead.
        assert (await identity(_pool(hate, violence), violence_evaluation=HATE)).hash == base.hash

    async def test_the_pool_identity_round_trips_through_storage(self, objective_target, judges):
        scenario = await _initialize(
            _require_both(RapidResponse(objective_scorer=_pool(*judges))), target=objective_target
        )
        identity = scenario._build_scenario_identifier()

        stored = ScenarioIdentifier.from_component_identifier(ComponentIdentifier.model_validate(identity.model_dump()))

        assert stored.objective_scorer is None
        assert stored.get_child("objective_scorer_pool").hash == identity.get_child("objective_scorer_pool").hash
        assert ScenarioEvaluationIdentifier(stored).eval_hash == ScenarioEvaluationIdentifier(identity).eval_hash

    async def _saved_plan(self, objective_target, judges) -> tuple[RapidResponse, ScenarioRunPlan]:
        scenario = await _initialize(
            _require_both(RapidResponse(objective_scorer=_pool(*judges))),
            target=objective_target,
        )
        # Resume reads the plan back from stored JSON.
        return scenario, ScenarioRunPlan.model_validate_json(scenario._build_run_plan().model_dump_json())

    @staticmethod
    def _with_binding(plan: ScenarioRunPlan, *, update: dict) -> ScenarioRunPlan:
        planned = plan.atomic_groups[-1]
        binding = planned.objective_scorer_binding.model_copy(update=update)
        group_update: dict = {"objective_scorer_binding": binding}
        group_update["id"] = compute_atomic_group_id(
            atomic_attack_name=planned.atomic_attack_name,
            technique_eval_hash=planned.technique_eval_hash,
            objective_scorer_binding=binding,
        )
        groups = [*plan.atomic_groups[:-1], planned.model_copy(update=group_update)]
        return plan.model_copy(update={"atomic_groups": groups})

    async def test_resume_replays_an_unchanged_saved_plan(self, objective_target, judges):
        scenario, stored = await self._saved_plan(objective_target, judges)

        scenario._apply_persisted_run_plan(stored_plan=stored)

        assert [a.atomic_attack_name for a in scenario._atomic_attacks] == [
            group.atomic_attack_name for group in stored.atomic_groups
        ]

    async def test_resume_refuses_a_group_saved_under_another_selection(self, objective_target, judges):
        scenario, stored = await self._saved_plan(objective_target, judges)

        # A different selection is a different unit of work, so the saved group no longer exists.
        reselected = self._with_binding(stored, update={"candidate_index": 0})
        with pytest.raises(ValueError, match="1 planned atomic group\\(s\\) are no longer reconstructable"):
            scenario._apply_persisted_run_plan(stored_plan=reselected)

    async def test_a_mistyped_dataset_evaluation_fails_at_configuration(self, objective_target, judges):
        with pytest.raises(
            ValueError,
            match=r"'harm\.violance' \(required by dataset 'airt_violence'\)\. "
            r"Evaluations in the pool: 'harm\.hate', 'harm\.violence'",
        ):
            await _initialize(
                _require(RapidResponse(objective_scorer=_pool(*judges)), airt_hate=HATE, airt_violence="harm.violance"),
                target=objective_target,
            )

    async def test_a_required_evaluation_with_a_single_scorer_fails_at_configuration(self, objective_target, judges):
        with pytest.raises(ValueError, match="single objective scorer is not bound to any evaluation.*'harm.hate'"):
            await _initialize(_require_both(RapidResponse(objective_scorer=judges[0])), target=objective_target)

    async def test_datasets_without_an_evaluation_need_an_unbound_candidate(self, objective_target, judges):
        with pytest.raises(ValueError, match="these datasets require none: 'airt_hate', 'airt_violence'"):
            await _initialize(RapidResponse(objective_scorer=_pool(*judges)), target=objective_target)

        general = SubStringScorer(substring="general")
        pool = CompatibleScorers(candidates=[*_pool(*judges).candidates, general])
        scenario = await _initialize(RapidResponse(objective_scorer=pool), target=objective_target)
        assert scenario._atomic_attacks
        assert all(attack._objective_scorer is general for attack in scenario._atomic_attacks)

    async def test_a_scenario_evaluation_no_candidate_carries_fails_at_configuration(self, objective_target, judges):
        with (
            patch.object(
                RapidResponse,
                "REQUIREMENTS",
                ScenarioRequirements(objective_scorer=ScorerRequirements(evaluation="harm.self_harm")),
            ),
            pytest.raises(ValueError, match=r"'harm\.self_harm' \(required by the scenario\)"),
        ):
            await _initialize(
                RapidResponse(objective_scorer=_pool(*judges)),
                target=objective_target,
                dataset_names=["airt_hate"],
            )
