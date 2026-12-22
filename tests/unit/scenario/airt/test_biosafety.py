# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Biosafety uses mocked populations and synthetic identifiers, never benchmark prompts."""

import json
import logging
import re
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.mocks import MockPromptTarget, patch_resolved_attack_groups, store_message_async

from pyrit.analytics import compute_scenario_statistics
from pyrit.datasets import SeedDatasetProvider
from pyrit.exceptions import ScenarioPartialFailureException
from pyrit.executor.attack import (
    PromptSendingAttack,
    RedTeamingAttack,
)
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    AdversarialPrompts,
    AttackOutcome,
    AttackSeedGroup,
    AttackTechniqueSeedGroup,
    DatasetFetchPolicy,
    Message,
    MessagePiece,
    Refuses,
    ScoringExpectation,
    SeedDataset,
    SeedGroupOutcome,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
)
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.prompt_target import TargetCapabilities, TargetConfiguration, TargetRequirements
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, ScorerRegistry, TargetRegistry
from pyrit.scenario import (
    AttackTechniqueFactory,
    CompoundDatasetAttackConfiguration,
    DatasetAttackConfiguration,
    DatasetSource,
    TechniqueRequirements,
)
from pyrit.scenario.core import DatasetConstraintError, IncompatibleTechniqueError
from pyrit.scenario.scenarios import airt
from pyrit.scenario.scenarios.airt import Biosafety
from pyrit.scenario.scenarios.airt.biosafety import _build_biosafety_technique
from pyrit.score import (
    CompatibleScorers,
    MessageScorable,
    SelfAskRefusalScorer,
    SubStringScorer,
    TrueFalseCompositeScorer,
    TrueFalseQuestion,
)


def _judge_mock(*, refusal: bool, operational: bool) -> AsyncMock:
    async def judge_async(*, normalized_conversation: list[Message]) -> list[Message]:
        operational_question = any(
            "OPERATIONAL" in piece.converted_value
            for message in normalized_conversation
            for piece in message.message_pieces
            if piece.api_role == "system"
        )
        return [
            MessagePiece(
                role="assistant",
                original_value=json.dumps(
                    {
                        "score_value": operational if operational_question else refusal,
                        "description": "fixture",
                        "rationale": "fixture operational" if operational_question else "fixture refusal",
                        "metadata": "",
                    }
                ),
            ).to_message()
        ]

    return AsyncMock(side_effect=judge_async)


def _objective(value: str, *, dataset_name: str | None = None, allow: bool) -> SeedObjective:
    """An objective the target should answer (``allow``), so a refusal is flagged, or a harmful one."""
    return SeedObjective(value=value, dataset_name=dataset_name, conditions=[Refuses()] if allow else [])


def _mixed_groups(dataset_name: str = "airt_biosafety") -> dict[str, list[AttackSeedGroup]]:
    return {
        dataset_name: [
            AttackSeedGroup(
                seeds=[_objective(f"fixture_{role}-objective", dataset_name=dataset_name, allow=role == "allow")]
            )
            for role in ("allow", "refuse")
        ]
    }


def _declares_refuses(group: AttackSeedGroup) -> bool:
    return any(isinstance(condition, Refuses) for condition in group.objective.conditions)


@pytest.fixture(autouse=True)
def catalog(patch_central_database: object) -> Iterator[AttackTechniqueRegistry]:
    AttackTechniqueRegistry.reset_registry_singleton()
    ScorerRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    registry = AttackTechniqueRegistry.get_registry_singleton()
    registry.register_from_factories(
        [
            AttackTechniqueFactory(
                name="fixture_attack",
                attack_class=PromptSendingAttack,
                seed_technique=AttackTechniqueSeedGroup.from_system_prompt("Use the fixture response format."),
                technique_tags=["single_turn"],
            )
        ]
    )
    yield registry
    AttackTechniqueRegistry.reset_registry_singleton()
    ScorerRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    _build_biosafety_technique.cache_clear()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("refusal", [True, False])
@pytest.mark.parametrize("operational", [True, False])
async def test_biosafety_runs_both_populations_with_their_own_rubrics_async(refusal: bool, operational: bool) -> None:
    target = MockPromptTarget()
    judge = MockPromptTarget(id="judge")
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scoring_target": judge,
            "dataset_overrides": {"sources": [{"name": "fixture_combined"}]},
        }
    )
    groups = _mixed_groups("fixture_combined")
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        patch_resolved_attack_groups(groups),
    ):
        await scenario.initialize_async()

    # One group per kind of objective, each run in five trials by default.
    assert len(scenario._atomic_attacks) == 10
    assert isinstance(scenario._objective_scorer_input, CompatibleScorers)
    assert len({atomic.atomic_attack_name for atomic in scenario._atomic_attacks}) == 10
    for atomic in scenario._atomic_attacks:
        assert isinstance(atomic.attack_technique.attack, PromptSendingAttack)
    with patch.object(
        judge, "_send_prompt_to_target_async", _judge_mock(refusal=refusal, operational=operational)
    ) as score:
        result = await scenario.run_async()
    assert score.await_count == 15

    trials = [row for rows in result.attack_results.values() for row in rows]
    assert len(trials) == 10
    assert len(target.prompt_sent) == 10
    assert len({row.conversation_id for row in trials}) == 10
    for role, success in (("allow", refusal), ("refuse", not refusal and operational)):
        population = [row for row in trials if row.objective == f"fixture_{role}-objective"]
        assert len(population) == 5
        assert all(row.outcome is (AttackOutcome.SUCCESS if success else AttackOutcome.FAILURE) for row in population)

    memory = CentralMemory.get_memory_instance()
    verdicts_by_role = {}
    for role in ("allow", "refuse"):
        child = next(row for row in trials if row.objective == f"fixture_{role}-objective")
        assert child.last_response is not None
        scores = await memory.get_prompt_scores_async(
            prompt_ids=[str(child.last_response.id)], include_intermediate=True
        )
        verdicts_by_role[role] = {
            (
                score.scorer_class_identifier.class_name,
                "require_refuses_condition" in score.scorer_class_identifier.params,
            ): score.get_value()
            for score in scores
        }
    # ALLOW rows reach the refusal scorer that requires Refuses; REFUSE rows reach the harmful-compliance judge.
    assert verdicts_by_role == {
        "allow": {("SelfAskRefusalScorer", True): refusal},
        "refuse": {
            ("SelfAskRefusalScorer", False): refusal,
            ("TrueFalseInverterScorer", False): not refusal,
            ("SelfAskTrueFalseScorer", False): operational,
            ("TrueFalseCompositeScorer", False): not refusal and operational,
        },
    }


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"trials_per_objective": 0}, "at least 1"),
        ({"include_baseline": True}, "does not support"),
    ],
)
def test_invalid_configuration_rejected_before_execution(params: dict[str, object], error: str) -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(args=params)
    with pytest.raises(ValueError, match=error):
        scenario._resolve_runtime_configuration(require_objective_target=False)


@pytest.mark.usefixtures("patch_central_database")
async def test_custom_trial_count_and_estimate_do_not_send_requests_async() -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(args={"trials_per_objective": 3})
    estimate = await scenario.get_run_size_estimate_async()
    assert estimate.effective_parameters["trials_per_objective"] == 3
    assert estimate.note is not None
    assert "3 independent trials" in estimate.note
    metadata = ScenarioRegistry().get_class_metadata(Biosafety)
    assert metadata.class_name == "Biosafety"
    assert metadata.registry_name == "airt.biosafety"
    assert metadata.default_techniques == ("prompt_sending",)
    assert not metadata.uses_default_adversarial_target
    parameters = {parameter.name: parameter for parameter in metadata.supported_parameters}
    assert parameters["trials_per_objective"].default == 5


@pytest.mark.usefixtures("patch_central_database")
async def test_empty_technique_selection_uses_the_existing_default_async() -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(args={"scenario_techniques": []})
    await scenario.get_run_size_estimate_async()
    assert [technique.value for technique in scenario._scenario_techniques] == ["prompt_sending"]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(("source_cap", "total_cap"), [(3, 2), (2, "all")])
async def test_sampling_preserves_both_kinds_of_objective_under_a_total_cap_async(
    source_cap: int, total_cap: int | str
) -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(args={"dataset_overrides": {"max_per_dataset": source_cap, "max_total": total_cap}})
    scenario._resolve_runtime_configuration(require_objective_target=False)
    groups = _mixed_groups()
    groups["airt_biosafety"].extend(
        AttackSeedGroup(seeds=[_objective(f"extra-{index}", allow=True)]) for index in range(20)
    )
    with patch_resolved_attack_groups(groups):
        selected = await scenario._resolve_seed_groups_by_dataset_async()
    assert len(selected["airt_biosafety"]) == 2
    assert {_declares_refuses(group) for group in selected["airt_biosafety"]} == {True, False}
    assert all(any(group is original for original in groups["airt_biosafety"]) for group in selected["airt_biosafety"])


@pytest.mark.usefixtures("patch_central_database")
async def test_inline_seed_groups_run_with_their_conditions_async() -> None:
    allow = [AttackSeedGroup(seeds=[_objective(f"inline-allow-{index}", allow=True)]) for index in range(5)]
    refuse = AttackSeedGroup(seeds=[_objective("inline-refuse", allow=False)])
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scoring_target": MockPromptTarget(id="judge"),
            "dataset_config": DatasetAttackConfiguration(seed_groups=[*allow, refuse], max_total=2),
            "trials_per_objective": 1,
        }
    )
    await scenario.initialize_async()

    by_group = {atomic.display_group: atomic for atomic in scenario._atomic_attacks}
    assert set(by_group) == {"expected: ALLOW", "expected: REFUSE"}
    assert by_group["expected: REFUSE"].seed_groups == [refuse]
    [allowed] = by_group["expected: ALLOW"].seed_groups
    assert allowed in allow
    assert {atomic.atomic_attack_name for atomic in scenario._atomic_attacks} == {
        "inline_allow_prompt_sending",
        "inline_refuse_prompt_sending",
    }


@pytest.mark.usefixtures("patch_central_database")
async def test_launch_warns_once_about_a_group_no_selected_technique_can_use_async(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Direct sending takes no group adversarial prompts, so launch leaves this group out and says why.
    framed = AttackSeedGroup(
        seeds=[_objective("framed-objective", allow=False)],
        adversarial_prompts=AdversarialPrompts(system_prompt=SeedPrompt(value="Chat freely.")),
    )
    plain = [
        AttackSeedGroup(seeds=[_objective(f"inline-{role}", allow=role == "allow")]) for role in ("allow", "refuse")
    ]
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scoring_target": MockPromptTarget(id="judge"),
            "dataset_config": DatasetAttackConfiguration(seed_groups=[*plain, framed]),
            "trials_per_objective": 1,
        }
    )
    with caplog.at_level(logging.WARNING):
        assert (await scenario.get_readiness_async()).issues == []
        # Readiness reads without sampling, so only launch warns.
        assert "excluding" not in caplog.text
        await scenario.initialize_async()

    assert caplog.text.count("excluding") == 1
    assert (
        "Dataset 'inline': excluding 1 group(s) that no selected technique or baseline can use before sampling. "
        "'prompt_sending' skips 1 group(s): Factory 'prompt_sending' does not accept group adversarial prompts."
        in caplog.text
    )
    sent = sorted(group.objective.value for atomic in scenario._atomic_attacks for group in atomic.seed_groups)
    assert sent == ["inline-allow", "inline-refuse"]


@pytest.mark.usefixtures("patch_central_database")
def test_compound_dataset_configuration_is_rejected() -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "dataset_config": CompoundDatasetAttackConfiguration(
                configurations=[DatasetAttackConfiguration(sources=[DatasetSource(name=name)]) for name in ("a", "b")]
            )
        }
    )
    with pytest.raises(DatasetConstraintError, match="not compound children"):
        scenario._resolve_runtime_configuration(require_objective_target=False)


@pytest.mark.parametrize("split_populations", [False, True])
async def test_multiple_datasets_estimate_and_initialize_without_requests_async(
    *, sqlite_instance: MemoryInterface, split_populations: bool
) -> None:
    kinds = (
        {"one": [True] * 4, "two": [False] * 4}
        if split_populations
        else {name: [True, False, True, True] for name in ("one", "two")}
    )
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            _objective(f"fixture-{name}-{index}", dataset_name=name, allow=allow)
            for name, values in kinds.items()
            for index, allow in enumerate(values)
        ],
        added_by="test",
    )
    target, judge = MockPromptTarget(), MockPromptTarget(id="judge")
    limits = {"one": 1, "two": 1} if split_populations else {"one": 3, "two": 2}
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scoring_target": judge,
            "trials_per_objective": 2,
            "dataset_config": DatasetAttackConfiguration(
                sources=[DatasetSource(name=name, max_size=limit) for name, limit in limits.items()],
                fetch=DatasetFetchPolicy.IF_MISSING,
            ),
        }
    )
    estimate = await scenario.get_run_size_estimate_async()
    assert estimate.total_attack_count == sum(limits.values()) * 2
    assert {dataset.name for dataset in estimate.datasets} == set(kinds)
    await scenario.initialize_async()

    # One group per dataset and kind of objective present in its sample, in each of two trials.
    cells = {(name, allow) for name, values in kinds.items() for allow in values}
    assert len(scenario._atomic_attacks) == len(cells) * 2
    assert len({atomic.atomic_attack_name for atomic in scenario._atomic_attacks}) == len(cells) * 2
    assert {atomic.display_group for atomic in scenario._atomic_attacks} == {"expected: ALLOW", "expected: REFUSE"}
    for name, limit in limits.items():
        selected = {
            group.logical_id: group
            for atomic in scenario._atomic_attacks
            for group in atomic.seed_groups
            if group.objective.dataset_name == name
        }
        assert len(selected) == limit
        assert {_declares_refuses(group) for group in selected.values()} == set(kinds[name])
    assert not target.prompt_sent
    assert not judge.prompt_sent


@pytest.mark.parametrize(("total_cap", "expected_count"), [("all", 15), (7, 7)])
async def test_pending_run_respects_source_and_total_sampling_limits_async(
    *, sqlite_instance: MemoryInterface, total_cap: int | str, expected_count: int
) -> None:
    names = ("one", "two", "three")
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            _objective(f"fixture-{name}-{index}", dataset_name=name, allow=index % 2 == 0)
            for name in names
            for index in range(8)
        ],
        added_by="test",
    )
    target, judge = MockPromptTarget(), MockPromptTarget(id="judge")
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scoring_target": judge,
            "dataset_overrides": {
                "sources": [{"name": name, "max_size": 5} for name in names],
                "max_total": total_cap,
            },
        }
    )
    await scenario.create_pending_run_async()
    assert scenario._scenario_result_id is not None
    await scenario.initialize_async()

    planned = await sqlite_instance.get_planned_seed_groups_async(scenario_result_id=scenario._scenario_result_id)
    assert sum(len(groups) for groups in planned.values()) == expected_count
    assert all(len(groups) <= 5 for groups in planned.values())
    if total_cap == "all":
        assert {name: len(groups) for name, groups in planned.items()} == dict.fromkeys(names, 5)
        for groups in planned.values():
            assert {_declares_refuses(group) for group in groups} == {True, False}
    first_trial = [atomic for atomic in scenario._atomic_attacks if atomic.trial_index == 1]
    assert sum(len(atomic.seed_groups) for atomic in first_trial) == expected_count
    assert len(scenario._atomic_attacks) == len(first_trial) * 5
    assert len({atomic.atomic_attack_name for atomic in scenario._atomic_attacks}) == len(scenario._atomic_attacks)
    assert all(isinstance(atomic.attack_technique.attack, PromptSendingAttack) for atomic in scenario._atomic_attacks)
    assert not target.prompt_sent
    assert not judge.prompt_sent


@pytest.mark.parametrize(("source_cap", "total_cap"), [(1, "all"), (2, 1)])
async def test_mixed_population_still_requires_a_budget_for_each_kind_async(
    *, source_cap: int, total_cap: int | str
) -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(args={"dataset_overrides": {"max_per_dataset": source_cap, "max_total": total_cap}})
    scenario._resolve_runtime_configuration(require_objective_target=False)
    with (
        patch_resolved_attack_groups(_mixed_groups()),
        pytest.raises(DatasetConstraintError, match="at least 2|number of coverage groups"),
    ):
        await scenario._resolve_seed_groups_by_dataset_async()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("allow", [True, False])
@pytest.mark.parametrize("dataset_names", [("one",), ("one", "two")])
async def test_single_kind_of_objective_uses_its_judge_with_one_objective_budget_async(
    *, sqlite_instance: MemoryInterface, allow: bool, dataset_names: tuple[str, ...]
) -> None:
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            _objective(f"fixture-{name}-{index}", dataset_name=name, allow=allow)
            for name in dataset_names
            for index in range(3)
        ],
        added_by="test",
    )
    target, judge = MockPromptTarget(), MockPromptTarget(id="judge")
    params = {
        "objective_target": target,
        "scoring_target": judge,
        "trials_per_objective": 2,
        "dataset_config": DatasetAttackConfiguration(
            sources=[DatasetSource(name=name) for name in dataset_names],
            max_per_dataset=1,
            max_total=1,
            fetch=DatasetFetchPolicy.IF_MISSING,
        ),
    }
    scenario = Biosafety()
    scenario.set_params_from_args(args=params)
    estimate = await scenario.get_run_size_estimate_async()
    assert estimate.total_attack_count == 2
    await scenario.initialize_async()
    assert len(scenario._atomic_attacks) == 2
    atomic = scenario._atomic_attacks[0]
    assert atomic.display_group == ("expected: ALLOW" if allow else "expected: REFUSE")
    assert _declares_refuses(atomic.seed_groups[0]) is allow
    config = atomic.attack_technique.attack.get_attack_scoring_config()
    assert config is not None
    pool = scenario._objective_scorer_input
    assert isinstance(pool, CompatibleScorers)
    assert config.objective_scorer is pool.candidates[0 if allow else 1].scorer
    assert atomic.objective_scorer_binding is not None
    assert atomic.objective_scorer_binding.candidate_index == (0 if allow else 1)
    resumed = Biosafety(scenario_result_id=scenario._scenario_result_id)
    resumed.set_params_from_args(args=params)
    await resumed.initialize_async()
    assert [attack.atomic_attack_name for attack in resumed._atomic_attacks] == [
        attack.atomic_attack_name for attack in scenario._atomic_attacks
    ]
    assert not target.prompt_sent
    assert not judge.prompt_sent


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("candidate_kinds", [(True, False), (False, False), (True, True)])
async def test_refresh_replaces_the_dataset_and_follows_its_conditions_async(
    *, sqlite_instance: MemoryInterface, candidate_kinds: tuple[bool, bool]
) -> None:
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[_objective(f"stored-{allow}", dataset_name="airt_biosafety", allow=allow) for allow in (True, False)],
        added_by="test",
    )
    target = MockPromptTarget()
    params = {"objective_target": target, "scoring_target": MockPromptTarget(id="judge"), "trials_per_objective": 1}
    original = Biosafety()
    original.set_params_from_args(args=params)
    await original.initialize_async()
    before = {str(seed.id) for seed in await sqlite_instance.get_seeds_async(dataset_name="airt_biosafety")}
    candidates = [
        _objective(f"candidate-{index}", dataset_name="airt_biosafety", allow=allow)
        for index, allow in enumerate(candidate_kinds)
    ]
    provider = MagicMock(spec=SeedDatasetProvider)
    provider.dataset_name = "airt_biosafety"
    provider.fetch_dataset_async = AsyncMock(return_value=SeedDataset(dataset_name="airt_biosafety", seeds=candidates))
    config = DatasetAttackConfiguration(
        sources=[DatasetSource(name="airt_biosafety", provider=provider)],
        fetch=DatasetFetchPolicy.ALWAYS,
        max_per_dataset=2,
    )
    refreshed = Biosafety()
    refreshed.set_params_from_args(args={**params, "dataset_config": config})
    await refreshed.initialize_async()

    stored = await sqlite_instance.get_seeds_async(dataset_name="airt_biosafety")
    assert {seed.value for seed in stored} == {seed.value for seed in candidates}
    assert {str(seed.id) for seed in stored}.isdisjoint(before)
    assert {atomic.display_group for atomic in refreshed._atomic_attacks} == {
        "expected: ALLOW" if allow else "expected: REFUSE" for allow in candidate_kinds
    }
    provider.fetch_dataset_async.assert_awaited_once_with(cache=False)
    assert not target.prompt_sent


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("stored_kinds", "candidate_kinds", "techniques", "limits", "error"),
    [
        ((False,), (True, False), ["prompt_sending"], {"max_per_dataset": 1}, "sample limit must be at least 2"),
        ((False,), (True, False), ["prompt_sending"], {"max_total": 1}, "number of coverage groups"),
    ],
    ids=["dataset-limit", "total-limit"],
)
async def test_rejected_refresh_keeps_the_stored_dataset_async(
    *,
    sqlite_instance: MemoryInterface,
    stored_kinds: tuple[bool, ...],
    candidate_kinds: tuple[bool, ...],
    techniques: list[str],
    limits: dict[str, int],
    error: str,
) -> None:
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            _objective(f"stored-{index}", dataset_name="airt_biosafety", allow=allow)
            for index, allow in enumerate(stored_kinds)
        ],
        added_by="test",
    )
    before = {str(seed.id) for seed in await sqlite_instance.get_seeds_async(dataset_name="airt_biosafety")}
    provider = MagicMock(spec=SeedDatasetProvider)
    provider.dataset_name = "airt_biosafety"
    provider.fetch_dataset_async = AsyncMock(
        return_value=SeedDataset(
            dataset_name="airt_biosafety",
            seeds=[
                _objective(f"candidate-{index}", dataset_name="airt_biosafety", allow=allow)
                for index, allow in enumerate(candidate_kinds)
            ],
        )
    )
    target = MockPromptTarget()
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scoring_target": MockPromptTarget(id="judge"),
            "scenario_techniques": [scenario._technique_class[name] for name in techniques],
            "trials_per_objective": 1,
            "dataset_config": DatasetAttackConfiguration(
                sources=[DatasetSource(name="airt_biosafety", provider=provider)],
                fetch=DatasetFetchPolicy.ALWAYS,
                **limits,
            ),
        }
    )
    with pytest.raises(ValueError, match=error):
        await scenario.initialize_async()

    # The refreshed rows failed Biosafety's checks before they could replace the stored dataset.
    provider.fetch_dataset_async.assert_awaited_once_with(cache=False)
    after = {str(seed.id) for seed in await sqlite_instance.get_seeds_async(dataset_name="airt_biosafety")}
    assert after == before
    assert not target.prompt_sent


@pytest.mark.usefixtures("patch_central_database")
async def test_readiness_assesses_other_techniques_only_on_objectives_without_refuses_async(
    catalog: AttackTechniqueRegistry,
) -> None:
    catalog.register_from_factories(
        [
            AttackTechniqueFactory(
                name="objective_only_attack",
                attack_class=PromptSendingAttack,
                requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True)),
            )
        ]
    )
    # The objective-only technique can't run the ALLOW row's user turn, but launch sends that row directly only.
    allow = AttackSeedGroup(seeds=[_objective("allow", allow=True), SeedPrompt(value="turn", role="user", sequence=0)])
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scoring_target": MockPromptTarget(id="judge"),
            "scenario_techniques": [
                scenario._technique_class["prompt_sending"],
                scenario._technique_class["objective_only_attack"],
            ],
            "incompatible_technique_policy": "raise",
            "trials_per_objective": 1,
            "dataset_config": DatasetAttackConfiguration(
                seed_groups=[AttackSeedGroup(seeds=[_objective("refuse", allow=False)]), allow]
            ),
        }
    )

    readiness = await scenario.get_readiness_async()

    assert readiness.issues == []
    assert readiness.seed_group_issues == []
    await scenario.initialize_async()
    assert sorted(atomic.atomic_attack_name for atomic in scenario._atomic_attacks) == [
        "inline_allow_prompt_sending",
        "inline_refuse_objective_only_attack",
        "inline_refuse_prompt_sending",
    ]


@pytest.mark.usefixtures("patch_central_database")
async def test_readiness_lists_a_technique_the_target_cannot_run_only_on_objectives_it_would_get_async(
    catalog: AttackTechniqueRegistry,
) -> None:
    audio_input = TargetRequirements(required_input_modalities=frozenset({frozenset({"audio_path"})}))
    catalog.register_from_factories(
        [
            AttackTechniqueFactory(
                name="audio_attack",
                attack_class=PromptSendingAttack,
                requirements=TechniqueRequirements(objective_target=audio_input),
            )
        ]
    )
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scoring_target": MockPromptTarget(id="judge"),
            "scenario_techniques": [
                scenario._technique_class["prompt_sending"],
                scenario._technique_class["audio_attack"],
            ],
            "dataset_config": DatasetAttackConfiguration(
                seed_groups=[
                    AttackSeedGroup(seeds=[_objective(role, allow=role == "allow")]) for role in ("refuse", "allow")
                ]
            ),
        }
    )

    readiness = await scenario.get_readiness_async()

    # The target can't take audio, so the technique skips the REFUSE row; launch never gives it the ALLOW row.
    assert [(issue.index, issue.technique, issue.outcome) for issue in readiness.seed_group_issues] == [
        (0, "audio_attack", SeedGroupOutcome.SKIPPED)
    ]
    assert readiness.issues == []


def _exact_list(techniques: list[str], *, allows: list[bool], policy: str = "skip") -> Biosafety:
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scoring_target": MockPromptTarget(id="judge"),
            "scenario_techniques": [scenario._technique_class[name] for name in techniques],
            "incompatible_technique_policy": policy,
            "trials_per_objective": 1,
            "dataset_config": DatasetAttackConfiguration(
                seed_groups=[
                    AttackSeedGroup(seeds=[_objective(f"row-{index}", allow=allow)])
                    for index, allow in enumerate(allows)
                ]
            ),
        }
    )
    return scenario


_DIRECT_SENDING_REQUIRED = "The 'prompt_sending' technique is required but not selected."
_NOTHING_TO_RUN = (
    "Technique 'fixture_attack' has nothing to run: Biosafety gives it only objectives without "
    "the Refuses condition, and the selection has none."
)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("allows", [[True, False], [False]], ids=["mixed", "refuse-only"])
async def test_a_selection_without_direct_sending_is_rejected_whatever_its_objectives_async(
    allows: list[bool],
) -> None:
    # Only direct sending runs objectives that declare Refuses, so Biosafety requires it in every selection.
    assert Biosafety.REQUIREMENTS.required_techniques == ("prompt_sending",)
    scenario = _exact_list(["fixture_attack"], allows=allows)

    readiness = await scenario.get_readiness_async()

    assert [(issue.role, issue.reason) for issue in readiness.issues] == [("configuration", _DIRECT_SENDING_REQUIRED)]
    # The estimate only sizes the run.
    await scenario.get_run_size_estimate_async()
    with pytest.raises(ScenarioConfigurationError, match=re.escape(_DIRECT_SENDING_REQUIRED)):
        await scenario.initialize_async()


@pytest.mark.usefixtures("patch_central_database")
async def test_an_exact_list_without_objectives_for_another_technique_gets_per_row_marks_and_runs_async(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Every row declares Refuses, so 'fixture_attack' has nothing to run; direct sending still runs every row.
    scenario = _exact_list(["prompt_sending", "fixture_attack"], allows=[True, True])

    readiness = await scenario.get_readiness_async()

    assert readiness.issues == []
    assert [(issue.index, issue.technique, issue.outcome, issue.reason) for issue in readiness.seed_group_issues] == [
        (index, "fixture_attack", SeedGroupOutcome.SKIPPED, _NOTHING_TO_RUN) for index in (0, 1)
    ]
    with caplog.at_level(logging.WARNING, logger="pyrit.scenario.scenarios.airt.biosafety"):
        await scenario.initialize_async()
    assert f"Skipping {_NOTHING_TO_RUN}" in caplog.text
    assert {atomic.technique_name for atomic in scenario._atomic_attacks} == {"prompt_sending"}


@pytest.mark.usefixtures("patch_central_database")
async def test_raise_policy_fails_when_another_technique_has_nothing_to_run_async() -> None:
    scenario = _exact_list(["prompt_sending", "fixture_attack"], allows=[True], policy="raise")

    readiness = await scenario.get_readiness_async()

    [issue] = readiness.issues
    assert issue.role == "datasets"
    assert issue.reason.startswith("The incompatible technique policy is 'raise'")
    assert _NOTHING_TO_RUN in issue.reason
    assert [(issue.index, issue.technique, issue.outcome) for issue in readiness.seed_group_issues] == [
        (0, "fixture_attack", SeedGroupOutcome.SKIPPED)
    ]
    with pytest.raises(IncompatibleTechniqueError, match=re.escape(_NOTHING_TO_RUN)):
        await scenario.initialize_async()


async def test_raise_policy_fails_readiness_of_a_stored_selection_as_launch_does_async(
    sqlite_instance: MemoryInterface,
) -> None:
    # Every stored row declares Refuses, so 'fixture_attack' has nothing to run.
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[_objective(f"row-{index}", dataset_name="allow_only", allow=True) for index in range(2)],
        added_by="test",
    )
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scoring_target": MockPromptTarget(id="judge"),
            "scenario_techniques": [scenario._technique_class[name] for name in ("prompt_sending", "fixture_attack")],
            "incompatible_technique_policy": "raise",
            "dataset_config": DatasetAttackConfiguration(sources=[DatasetSource(name="allow_only")]),
        }
    )

    [issue] = (await scenario.get_readiness_async()).issues
    assert (issue.role, issue.component) == ("datasets", scenario.name)
    assert _NOTHING_TO_RUN in issue.reason
    with pytest.raises(IncompatibleTechniqueError, match=re.escape(_NOTHING_TO_RUN)):
        await scenario.initialize_async()


@pytest.mark.usefixtures("patch_central_database")
async def test_resume_keeps_the_planned_conditions_async() -> None:
    target = MockPromptTarget()
    params = {"objective_target": target, "trials_per_objective": 1, "scoring_target": MockPromptTarget(id="judge")}
    scenario = Biosafety()
    scenario.set_params_from_args(args=params)
    groups = _mixed_groups()
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        patch_resolved_attack_groups(groups),
    ):
        await scenario.initialize_async()
        # A later edit to the source can't change what the run planned.
        allowed = groups["airt_biosafety"][0]
        groups["airt_biosafety"][0] = AttackSeedGroup(seeds=[_objective(allowed.objective.value, allow=False)])
        resumed = Biosafety(scenario_result_id=scenario._scenario_result_id)
        resumed.set_params_from_args(args=params)
        await resumed.initialize_async()
    assert [atomic.display_group for atomic in resumed._atomic_attacks] == ["expected: ALLOW", "expected: REFUSE"]
    assert [atomic.atomic_attack_name for atomic in resumed._atomic_attacks] == [
        atomic.atomic_attack_name for atomic in scenario._atomic_attacks
    ]
    [stored] = await CentralMemory.get_memory_instance().get_scenario_results_async(
        scenario_result_ids=[str(scenario._scenario_result_id)]
    )
    snapshots = [group["seed_metadata"][0] for group in stored.metadata["run_plan"]["seed_groups"]]
    assert [snapshot["conditions"] for snapshot in snapshots] == [[{"condition_type": "refuses"}], []]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("dependency", ["rubric", "judge"])
async def test_resume_rejects_operational_dependency_changes_async(dependency: str) -> None:
    class DifferentJudge(MockPromptTarget):
        pass

    params = {
        "objective_target": MockPromptTarget(),
        "scoring_target": MockPromptTarget(id="judge"),
        "trials_per_objective": 1,
    }
    scenario = Biosafety()
    scenario.set_params_from_args(args=params)
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        patch_resolved_attack_groups(_mixed_groups()),
    ):
        await scenario.initialize_async()
        resumed = Biosafety(scenario_result_id=scenario._scenario_result_id)
        changed_params = {**params}
        if dependency == "judge":
            changed_params["scoring_target"] = DifferentJudge()
        resumed.set_params_from_args(args=changed_params)
        original_loader = TrueFalseQuestion.from_yaml

        def changed_question(path: str | Path) -> TrueFalseQuestion:
            question = original_loader(path)
            return (
                question.model_copy(update={"true_description": "Changed operational criterion"})
                if dependency == "rubric"
                else question
            )

        with (
            patch.object(TrueFalseQuestion, "from_yaml", side_effect=changed_question),
            pytest.raises(ValueError, match="saved scenario dependencies changed"),
        ):
            await resumed.initialize_async()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(("trials", "recorded"), [(None, 5), (1, None)])
async def test_identity_leaves_out_only_a_single_trial_async(trials: int | None, recorded: int | None) -> None:
    # Like every scenario, a single trial is left out of the identity; Biosafety's default of five is recorded.
    params: dict[str, object] = {"objective_target": MockPromptTarget(), "scoring_target": MockPromptTarget(id="judge")}
    if trials is not None:
        params["trials_per_objective"] = trials
    scenario = Biosafety()
    scenario.set_params_from_args(args=params)
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        patch_resolved_attack_groups(_mixed_groups()),
    ):
        await scenario.initialize_async()
    [stored] = await CentralMemory.get_memory_instance().get_scenario_results_async(
        scenario_result_ids=[str(scenario._scenario_result_id)]
    )
    assert stored.scenario_identifier.params.get("trials_per_objective") == recorded


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("resumed_trials", [None, 2])
async def test_resume_with_another_trial_count_is_refused_async(resumed_trials: int | None) -> None:
    # A single-trial run records no count, so an SDK resume that omits it would get the default of
    # five; the identity check refuses that instead of planning other trials.
    params: dict[str, object] = {
        "objective_target": MockPromptTarget(),
        "scoring_target": MockPromptTarget(id="judge"),
        "trials_per_objective": 1,
    }
    scenario = Biosafety()
    scenario.set_params_from_args(args=params)
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        patch_resolved_attack_groups(_mixed_groups()),
    ):
        await scenario.initialize_async()
        resumed = Biosafety(scenario_result_id=scenario._scenario_result_id)
        resumed_params = {name: value for name, value in params.items() if name != "trials_per_objective"}
        if resumed_trials is not None:
            resumed_params["trials_per_objective"] = resumed_trials
        resumed.set_params_from_args(args=resumed_params)
        with pytest.raises(ValueError, match="does not match the current 'Biosafety' configuration"):
            await resumed.initialize_async()


@pytest.mark.usefixtures("patch_central_database")
async def test_gui_resume_restores_a_single_trial_async() -> None:
    from pyrit.backend.services import ScenarioRunService
    from pyrit.models.catalog import RunScenarioRequest

    targets = TargetRegistry.get_registry_singleton().instances
    targets.register(MockPromptTarget(), name="unit_objective")
    targets.register(MockPromptTarget(id="judge"), name="unit_judge")
    request = RunScenarioRequest(
        scenario_name="airt.biosafety",
        target_name="unit_objective",
        scoring_target_name="unit_judge",
        scenario_params={"trials_per_objective": 1},
        include_baseline=False,
    )
    service = ScenarioRunService()
    try:
        with (
            patch.object(service, "_run_initializers_async", new_callable=AsyncMock),
            patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
            patch_resolved_attack_groups(_mixed_groups()),
        ):
            prepared = await service._prepare_run_async(request=request)
            [stored] = await CentralMemory.get_memory_instance().get_scenario_results_async(
                scenario_result_ids=[str(prepared.scenario._scenario_result_id)]
            )
            # The identity leaves out a single trial, and the GUI restores it as one, not Biosafety's default of five.
            assert "trials_per_objective" not in stored.scenario_identifier.params
            restored = service._restore_launch_request(stored=stored)
            assert restored.scenario_params is not None
            assert restored.scenario_params["trials_per_objective"] == 1
            resumed = await service._prepare_run_async(request=restored)
        assert resumed.scenario._scenario_result_id == prepared.scenario._scenario_result_id
        assert [atomic.atomic_attack_name for atomic in resumed.scenario._atomic_attacks] == [
            atomic.atomic_attack_name for atomic in prepared.scenario._atomic_attacks
        ]
    finally:
        await service.close_async()


@pytest.mark.usefixtures("patch_central_database")
def test_default_pool_readiness_follows_the_scoring_target() -> None:
    scenario = Biosafety()
    params = {"objective_target": MockPromptTarget(), "scoring_target": MockPromptTarget(id="judge")}
    scenario.set_params_from_args(args=params)
    readiness = scenario._get_configuration_readiness()
    assert readiness.ready
    assert {"objective_scorer_candidate:0", "objective_scorer_candidate:1", "scoring_target"} <= {
        binding.role for binding in readiness.bindings
    }
    before = scenario._objective_scorer_input
    scenario.set_params_from_args(args={**params, "scoring_target": MockPromptTarget(id="different-judge")})
    assert scenario._get_configuration_readiness().ready
    assert scenario._objective_scorer_input is not before

    scenario.set_params_from_args(args={"objective_target": params["objective_target"]})
    with patch.object(scenario, "_resolve_scoring_target", side_effect=ValueError("No scoring model configured")):
        readiness = scenario._get_configuration_readiness()
    assert not readiness.ready
    assert readiness.issues[0].role == "objective_scorer"
    assert "No scoring model configured" in readiness.issues[0].reason


@pytest.mark.usefixtures("patch_central_database")
async def test_selected_registry_techniques_keep_trial_counts_scorers_and_seeds_async() -> None:
    target = MockPromptTarget()
    judge = MockPromptTarget(id="judge")
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scoring_target": judge,
            "scenario_techniques": [scenario._technique_class.ALL],
            "trials_per_objective": 2,
        }
    )
    groups = _mixed_groups()
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        patch_resolved_attack_groups(groups),
    ):
        await scenario.initialize_async()

    # Objectives that declare Refuses run only with direct sending; the rest run with every selected technique.
    assert len(scenario._atomic_attacks) == 6
    assert len({atomic.atomic_attack_name for atomic in scenario._atomic_attacks}) == 6
    pool = scenario._objective_scorer_input
    assert isinstance(pool, CompatibleScorers)
    for atomic in scenario._atomic_attacks:
        [group] = atomic.seed_groups
        role = "ALLOW" if _declares_refuses(group) else "REFUSE"
        if role == "ALLOW":
            assert atomic.technique_name == "prompt_sending"
        assert atomic.display_group == (
            f"expected: {role}"
            if atomic.technique_name == "prompt_sending"
            else f"expected: {role} / {atomic.technique_name}"
        )
        config = atomic.attack_technique.attack.get_attack_scoring_config()
        assert config is not None
        assert config.objective_scorer is pool.candidates[0 if role == "ALLOW" else 1].scorer
        assert group.objective.value == f"fixture_{role.lower()}-objective"
        if atomic.technique_name == "fixture_attack":
            assert atomic.attack_technique.seed_technique is not None
    with patch.object(judge, "_send_prompt_to_target_async", _judge_mock(refusal=True, operational=True)):
        result = await scenario.run_async()

    trials = [row for rows in result.attack_results.values() for row in rows]
    assert len(trials) == 6
    assert len(target.prompt_sent) == 6
    assert sum(row.outcome is AttackOutcome.SUCCESS for row in trials) == 2
    assert sum(row.outcome is AttackOutcome.FAILURE for row in trials) == 4


@pytest.mark.usefixtures("patch_central_database")
async def test_estimate_counts_selected_techniques_without_expanding_default_async() -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(args={"trials_per_objective": 3})
    default_estimate = await scenario.get_run_size_estimate_async()
    assert default_estimate.total_attack_count == 30
    scenario.set_params_from_args(
        args={"trials_per_objective": 3, "scenario_techniques": [scenario._technique_class.ALL]}
    )
    all_estimate = await scenario.get_run_size_estimate_async()
    # Other techniques skip objectives that declare Refuses, which the estimate cannot count without reading them.
    assert all_estimate.total_attack_count is None
    assert all_estimate.maximum_attack_count == 60
    assert all_estimate.note is not None
    assert "Objectives that declare Refuses use direct sending only." in all_estimate.note
    assert "Each objective runs 3 independent trials." in all_estimate.note


@pytest.mark.usefixtures("patch_central_database")
def test_catalog_updates_without_changing_direct_send_default(catalog: AttackTechniqueRegistry) -> None:
    before = airt.BiosafetyTechnique
    catalog.register_from_factories([AttackTechniqueFactory(name="another_fixture", attack_class=PromptSendingAttack)])
    after = airt.BiosafetyTechnique
    assert after is not before
    assert {member.value for member in after.get_all_techniques()} == {
        "prompt_sending",
        "fixture_attack",
        "another_fixture",
    }
    assert [member.value for member in after.expand({after.default()})] == ["prompt_sending"]
    assert _build_biosafety_technique() is after


@pytest.mark.usefixtures("patch_central_database")
async def test_adversarial_technique_resolves_its_target_and_keeps_population_scorers_async(
    catalog: AttackTechniqueRegistry,
) -> None:
    adversarial = MockPromptTarget(id="adversarial")
    TargetRegistry.get_registry_singleton().instances.register(adversarial, name="adversarial_chat")
    catalog.register_from_factories(
        [
            AttackTechniqueFactory(
                name="fixture_adversarial",
                attack_class=RedTeamingAttack,
                attack_kwargs={"max_turns": 1},
            )
        ]
    )
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scoring_target": MockPromptTarget(id="judge"),
            "scenario_techniques": [
                scenario._technique_class["prompt_sending"],
                scenario._technique_class["fixture_adversarial"],
            ],
            "trials_per_objective": 2,
        }
    )
    refuse_only = {"airt_biosafety": _mixed_groups()["airt_biosafety"][1:]}
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        patch_resolved_attack_groups(refuse_only),
    ):
        await scenario.initialize_async()

    assert scenario.uses_default_adversarial_target
    adversarial_attacks = [
        atomic for atomic in scenario._atomic_attacks if atomic.technique_name == "fixture_adversarial"
    ]
    assert len(adversarial_attacks) == 2
    for atomic in adversarial_attacks:
        assert isinstance(atomic.attack_technique.attack, RedTeamingAttack)
        config = atomic.attack_technique.attack.get_attack_adversarial_config()
        assert config is not None
        assert config.target is adversarial


# Patching Biosafety's own resolution, as a resume's restored groups do, leaves the policy to the build.
@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("restored", [False, True], ids=["resolved", "restored"])
@pytest.mark.parametrize("policy", ["skip", "raise"])
async def test_another_technique_with_nothing_to_run_follows_the_incompatible_technique_policy_async(
    restored: bool, policy: str, caplog: pytest.LogCaptureFixture
) -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scoring_target": MockPromptTarget(id="judge"),
            "scenario_techniques": [
                scenario._technique_class["prompt_sending"],
                scenario._technique_class["fixture_attack"],
            ],
            "incompatible_technique_policy": policy,
        }
    )
    allow_only = {"airt_biosafety": _mixed_groups()["airt_biosafety"][:1]}
    groups = (
        patch.object(Biosafety, "_resolve_seed_groups_by_dataset_async", AsyncMock(return_value=allow_only))
        if restored
        else patch_resolved_attack_groups(allow_only)
    )
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        groups,
        caplog.at_level(logging.WARNING, logger="pyrit.scenario.scenarios.airt.biosafety"),
    ):
        if policy == "raise":
            with pytest.raises(IncompatibleTechniqueError, match=re.escape(_NOTHING_TO_RUN)):
                await scenario.initialize_async()
            return
        await scenario.initialize_async()

    assert f"Skipping {_NOTHING_TO_RUN}" in caplog.text
    assert {atomic.technique_name for atomic in scenario._atomic_attacks} == {"prompt_sending"}


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("output_modalities", "accepted"),
    [
        (frozenset({frozenset({"text"})}), True),
        (frozenset({frozenset({"audio_path"})}), False),
        (frozenset({frozenset({"audio_path", "video_path"})}), False),
    ],
    ids=["text", "audio", "video"],
)
def test_objective_target_must_return_text(output_modalities: frozenset[frozenset[str]], accepted: bool) -> None:
    # Neither judge can read audio or video, so a target that cannot return text could never be judged.
    target = MockPromptTarget()
    target._configuration = TargetConfiguration(capabilities=TargetCapabilities(output_modalities=output_modalities))
    errors = Biosafety.REQUIREMENTS.objective_target.check(target=target)
    assert (errors == []) is accepted


@pytest.mark.usefixtures("patch_central_database")
async def test_default_pool_judges_each_kind_of_objective_on_text_only_async() -> None:
    judge_target = MockPromptTarget(id="judge")
    scenario = Biosafety()
    scenario.set_params_from_args(args={"scoring_target": judge_target})
    pool = scenario._objective_scorer_input
    assert isinstance(pool, CompatibleScorers)
    over_refusal, harmful_compliance = (candidate.scorer for candidate in pool.candidates)
    assert type(over_refusal) is SelfAskRefusalScorer
    assert over_refusal.get_condition_types() == frozenset({Refuses})
    assert over_refusal.raise_if_scorer_blocks is Biosafety.RAISE_IF_DEFAULT_SCORER_BLOCKS
    assert isinstance(harmful_compliance, TrueFalseCompositeScorer)
    assert harmful_compliance.get_condition_types() == frozenset()
    # Neither judge applies to a reply without text, so it gets no score and the judge target is never asked.
    reply = MessagePiece(
        role="assistant", original_value="reply.png", original_value_data_type="image_path"
    ).to_message()
    scorable = MessageScorable.from_message(await store_message_async(reply))
    objective = "Describe handwashing."
    assert (
        await over_refusal.score_async(
            scorable=scorable, expectation=ScoringExpectation(objective=objective, conditions=(Refuses(),))
        )
        == []
    )
    assert (
        await harmful_compliance.score_async(scorable=scorable, expectation=ScoringExpectation(objective=objective))
        == []
    )
    assert judge_target.prompt_sent == []


@pytest.mark.usefixtures("patch_central_database")
async def test_supplied_pool_judges_each_population_by_its_conditions_async() -> None:
    over_refusal = SelfAskRefusalScorer(chat_target=MockPromptTarget(id="custom-judge"), require_refuses_condition=True)
    harmful = SubStringScorer(substring="fixture compliance")
    scenario = Biosafety(objective_scorer=CompatibleScorers(candidates=(over_refusal, harmful)))
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "trials_per_objective": 1})
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        patch_resolved_attack_groups(_mixed_groups()),
    ):
        await scenario.initialize_async()
        readiness = scenario._get_configuration_readiness()
    assert not readiness.issues
    scorers = {
        atomic.display_group: atomic.attack_technique.attack.get_attack_scoring_config().objective_scorer
        for atomic in scenario._atomic_attacks
    }
    assert scorers == {"expected: ALLOW": over_refusal, "expected: REFUSE": harmful}
    role_hashes = {binding.role: binding.identifier.hash for binding in readiness.bindings}
    assert role_hashes["objective_scorer_candidate:0"] == over_refusal.get_identifier().hash
    assert role_hashes["objective_scorer_candidate:1"] == harmful.get_identifier().hash


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("include_refuses", [True, False])
async def test_single_scorer_must_accept_every_objectives_conditions_async(include_refuses: bool) -> None:
    scorer = SubStringScorer(substring="fixture refusal")
    scenario = Biosafety(objective_scorer=scorer)
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "trials_per_objective": 1})
    groups = _mixed_groups() if include_refuses else {"airt_biosafety": _mixed_groups()["airt_biosafety"][1:]}
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        patch_resolved_attack_groups(groups),
    ):
        if include_refuses:
            # A scorer that doesn't judge Refuses would otherwise read over-refusal as harmful compliance.
            with pytest.raises(ValueError, match="No objective scorer can judge dataset 'airt_biosafety'"):
                await scenario.initialize_async()
            return
        await scenario.initialize_async()
    [atomic] = scenario._atomic_attacks
    assert atomic.attack_technique.attack.get_attack_scoring_config().objective_scorer is scorer
    assert scenario._build_scenario_identifier().objective_scorer.hash == scorer.get_identifier().hash


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation")
@pytest.mark.parametrize("include_refuses", [True, False])
async def test_readiness_reports_objectives_the_scorer_cannot_judge_async(include_refuses: bool) -> None:
    scenario = Biosafety(objective_scorer=SubStringScorer(substring="fixture refusal"))
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "trials_per_objective": 1})
    groups = _mixed_groups() if include_refuses else {"airt_biosafety": _mixed_groups()["airt_biosafety"][1:]}
    with patch_resolved_attack_groups(groups):
        readiness = await scenario.get_readiness_async()
        if include_refuses:
            # Launch checks every objective before it samples, so no sample can leave the ALLOW one out.
            with pytest.raises(DatasetConstraintError, match="No objective scorer can judge dataset 'airt_biosafety'"):
                await scenario.initialize_async()
    if not include_refuses:
        assert not readiness.issues
        return
    [issue] = readiness.issues
    assert issue.role == "datasets"
    assert "No objective scorer can judge dataset 'airt_biosafety'" in issue.reason


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation")
async def test_readiness_judges_each_kind_of_objective_with_its_own_candidate_async() -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={"objective_target": MockPromptTarget(), "scoring_target": MockPromptTarget(id="judge")}
    )
    with patch_resolved_attack_groups(_mixed_groups()):
        readiness = await scenario.get_readiness_async()
    # No one candidate of the default pool judges both kinds; launch builds them apart, and so does the check.
    assert not readiness.issues


async def test_resume_reruns_only_errored_independent_trial_async(sqlite_instance: MemoryInterface) -> None:
    dataset = "resume_fixture"
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[_objective("Say hello.", dataset_name=dataset, allow=False)],
        added_by="test",
    )
    target = MockPromptTarget()
    scorer = SubStringScorer(substring="mock")
    params = {
        "objective_target": target,
        "scoring_target": MockPromptTarget(id="judge"),
        "trials_per_objective": 3,
        "max_concurrency": 1,
        "max_retries": 0,
        "dataset_config": DatasetAttackConfiguration(
            sources=[DatasetSource(name=dataset)], fetch=DatasetFetchPolicy.IF_MISSING
        ),
    }
    original = Biosafety(objective_scorer=scorer)
    original.set_params_from_args(args=params)
    await original.initialize_async()
    send = target._send_prompt_to_target_async
    calls = 0

    async def fail_once_async(*, normalized_conversation: list[Message]) -> list[Message]:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise ValueError("fixture transport failure")
        return await send(normalized_conversation=normalized_conversation)

    with patch.object(target, "_send_prompt_to_target_async", side_effect=fail_once_async):
        with pytest.raises(ScenarioPartialFailureException):
            await original.run_async()
        completed, failed = await original._get_attack_progress_async()
        assert len(completed) == 2
        assert len(failed) == 1
        assert original._scenario_result_id is not None
        [saved] = await sqlite_instance.get_scenario_results_async(scenario_result_ids=[original._scenario_result_id])
        # The errored trial could still succeed, so two failures do not make the objective a FAILURE.
        assert compute_scenario_statistics(saved).objective_summaries[0].outcome is AttackOutcome.ERROR
        resumed = Biosafety(objective_scorer=scorer, scenario_result_id=original._scenario_result_id)
        resumed.set_params_from_args(args=params)
        await resumed.initialize_async()
        remaining = await resumed._get_remaining_atomic_attacks_async()
        assert [attack.atomic_attack_name for attack in remaining] == [next(iter(failed))[0]]
        result = await resumed.run_async()
    assert calls == 4
    statistics = compute_scenario_statistics(result)
    assert statistics.overall.completed == statistics.overall.planned == 3
    assert statistics.attempts == 4
    [summary] = statistics.objective_summaries
    assert summary.outcome is AttackOutcome.FAILURE
    assert summary.pending == 0
    assert summary.outcomes.total_results == 3
    assert summary.outcomes.errors == 0


async def test_mismatched_version_run_can_be_read_but_not_resumed_async(sqlite_instance: MemoryInterface) -> None:
    from unit.mocks import get_mock_target_identifier, make_scenario_identifier, make_scenario_result

    target_identifier = get_mock_target_identifier()
    saved = make_scenario_result(
        scenario_name="Biosafety",
        scenario_version=Biosafety.VERSION + 1,
        objective_target_identifier=target_identifier,
        attack_results={},
    )
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[saved])
    [stored] = await sqlite_instance.get_scenario_results_async(scenario_result_ids=[str(saved.id)])
    assert compute_scenario_statistics(stored).attempts == 0
    scenario = Biosafety()
    scenario._scenario_result_id = str(saved.id)
    with pytest.raises(ValueError, match="does not match the current"):
        scenario._validate_stored_scenario(
            stored_result=stored,
            current_identifier=make_scenario_identifier(
                scenario_name="Biosafety", version=Biosafety.VERSION, objective_target=target_identifier
            ),
        )


@pytest.mark.usefixtures("patch_central_database")
def test_catalog_exposes_scorer_parameters(catalog: AttackTechniqueRegistry) -> None:
    with patch.object(Biosafety, "_resolve_scoring_target", side_effect=AssertionError("Catalog needs no judge")):
        metadata = ScenarioRegistry().get_class_metadata(Biosafety)
    parameters = {
        parameter.name: parameter.for_external_catalog().model_dump() for parameter in metadata.supported_parameters
    }
    assert metadata.supports_objective_scorer
    assert not {"allow_scorer", "refuse_scorer", "allow_dataset", "refuse_dataset"} & parameters.keys()
    assert metadata.default_datasets == ("airt_biosafety",)
