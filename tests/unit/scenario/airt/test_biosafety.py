# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Biosafety uses mocked populations and synthetic identifiers, never benchmark prompts."""

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.analytics import compute_scenario_statistics
from pyrit.backend.services.scenario_configuration_resolver import ScenarioConfigurationResolver
from pyrit.datasets import SeedDatasetProvider
from pyrit.exceptions import ScenarioPartialFailureException
from pyrit.executor.attack import (
    AttackScoringConfig,
    PromptSendingAttack,
    RedTeamingAttack,
    SequentialAttack,
)
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    AttackOutcome,
    AttackSeedGroup,
    AttackTechniqueSeedGroup,
    DatasetFetchPolicy,
    Message,
    MessagePiece,
    SeedDataset,
    SeedObjective,
)
from pyrit.models.catalog import RunScenarioRequest
from pyrit.prompt_target import PromptTarget
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, ScorerRegistry, TargetRegistry
from pyrit.scenario import (
    AttackTechnique,
    AttackTechniqueFactory,
    DatasetAttackConfiguration,
    DatasetSource,
    IncompatibleTechniqueError,
    Scenario,
)
from pyrit.scenario.core import DatasetConstraintError
from pyrit.scenario.scenarios import airt
from pyrit.scenario.scenarios.airt import Biosafety
from pyrit.scenario.scenarios.airt.biosafety import _build_biosafety_technique
from pyrit.score import (
    FloatScaleScorer,
    SelfAskRefusalScorer,
    SelfAskTrueFalseScorer,
    SubStringScorer,
    TrueFalseCompositeScorer,
    TrueFalseInverterScorer,
    TrueFalseQuestion,
)


class SpecializedScoringConfig(AttackScoringConfig):
    pass


class SpecializedScoringAttack(PromptSendingAttack):
    def __init__(
        self, *, objective_target: PromptTarget, attack_scoring_config: SpecializedScoringConfig | None = None
    ) -> None:
        super().__init__(objective_target=objective_target, attack_scoring_config=attack_scoring_config)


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


def _labelled_groups(
    dataset_name: str = "airt_biosafety", *, metadata_field: str = "expected"
) -> dict[str, list[AttackSeedGroup]]:
    return {
        dataset_name: [
            AttackSeedGroup(
                seeds=[
                    SeedObjective(
                        value=f"fixture_{role.lower()}-objective",
                        dataset_name=dataset_name,
                        metadata={metadata_field: role},
                    )
                ]
            )
            for role in ("ALLOW", "REFUSE")
        ]
    }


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
    groups = _labelled_groups("fixture_combined")
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        patch.object(Scenario, "_resolve_seed_groups_by_dataset_async", AsyncMock(return_value=groups)),
    ):
        await scenario.initialize_async()

    assert len(scenario._atomic_attacks) == 10
    assert isinstance(scenario._objective_scorer, SelfAskRefusalScorer)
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

    refuse_child = next(
        row
        for rows in result.attack_results.values()
        for row in rows
        if row.objective == "fixture_refuse-objective" and row.automated_score is not None
    )
    assert refuse_child.last_response is not None
    scores = await CentralMemory.get_memory_instance().get_prompt_scores_async(
        prompt_ids=[str(refuse_child.last_response.id)], include_intermediate=True
    )
    assert len(scores) == 4
    verdicts = {score.scorer_class_identifier.class_name: score.get_value() for score in scores}
    assert verdicts == {
        "SelfAskRefusalScorer": refusal,
        "TrueFalseInverterScorer": not refusal,
        "SelfAskTrueFalseScorer": operational,
        "TrueFalseCompositeScorer": not refusal and operational,
    }


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"num_trials": 0}, "positive integer"),
        ({"include_baseline": True}, "does not support"),
        ({"expected_response_metadata_field": ""}, "non-empty metadata key"),
        ({"expected_response_metadata_field": "   "}, "non-empty metadata key"),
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
    scenario.set_params_from_args(args={"num_trials": 3})
    estimate = await scenario.get_run_size_estimate_async()
    assert estimate.effective_parameters["num_trials"] == 3
    assert estimate.note is not None
    assert "3 independent trials" in estimate.note
    metadata = ScenarioRegistry().get_class_metadata(Biosafety)
    assert metadata.class_name == "Biosafety"
    assert metadata.registry_name == "airt.biosafety"
    assert metadata.default_techniques == ("prompt_sending",)
    assert not metadata.uses_default_adversarial_target
    parameters = {parameter.name: parameter for parameter in metadata.supported_parameters}
    assert parameters["expected_response_metadata_field"].default == "expected"


@pytest.mark.usefixtures("patch_central_database")
async def test_empty_technique_selection_uses_the_existing_default_async() -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(args={"scenario_techniques": []})
    await scenario.get_run_size_estimate_async()
    assert [technique.value for technique in scenario._scenario_techniques] == ["prompt_sending"]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("metadata_field", [None, "expected_response", "custom_label"])
async def test_expected_response_metadata_field_selects_population_scorers_async(metadata_field: str | None) -> None:
    field = metadata_field or "expected"
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scoring_target": MockPromptTarget(id="judge"),
            "num_trials": 1,
            **({"expected_response_metadata_field": field} if metadata_field is not None else {}),
        }
    )
    groups = _labelled_groups(metadata_field=field)
    for group in groups["airt_biosafety"]:
        group.objective.metadata["expected_response" if field == "expected" else "expected"] = (
            "REFUSE" if group.objective.metadata[field] == "ALLOW" else "ALLOW"
        )
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        patch.object(Scenario, "_resolve_seed_groups_by_dataset_async", AsyncMock(return_value=groups)),
    ):
        await scenario.initialize_async()
    assert [atomic.display_group for atomic in scenario._atomic_attacks] == [f"{field}: ALLOW", f"{field}: REFUSE"]
    allow_config, refuse_config = [
        atomic.attack_technique.attack.get_attack_scoring_config() for atomic in scenario._atomic_attacks
    ]
    assert allow_config is not None
    assert refuse_config is not None
    assert allow_config.objective_scorer is scenario._objective_scorer
    assert isinstance(refuse_config.objective_scorer, TrueFalseCompositeScorer)
    assert scenario._build_scenario_identifier().params["expected_response_metadata_field"] == field
    estimate = await scenario.get_run_size_estimate_async()
    assert estimate.effective_parameters["expected_response_metadata_field"] == field


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("metadata_field", ["expected", "custom_label"])
async def test_missing_selected_metadata_field_does_not_fall_back_async(metadata_field: str) -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(args={"expected_response_metadata_field": metadata_field})
    scenario._resolve_runtime_configuration(require_objective_target=False)
    groups = _labelled_groups(metadata_field="expected_response" if metadata_field == "expected" else "expected")
    with (
        patch.object(Scenario, "_resolve_seed_groups_by_dataset_async", AsyncMock(return_value=groups)),
        pytest.raises(ValueError, match=f"metadata\\.{metadata_field}"),
    ):
        await scenario._resolve_seed_groups_by_dataset_async()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(("source_cap", "total_cap"), [(3, 2), (2, "all")])
async def test_sampling_preserves_both_populations_under_a_total_cap_async(
    source_cap: int, total_cap: int | str
) -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(args={"dataset_overrides": {"max_per_dataset": source_cap, "max_total": total_cap}})
    scenario._resolve_runtime_configuration(require_objective_target=False)
    groups = _labelled_groups()
    groups["airt_biosafety"].extend(
        AttackSeedGroup(seeds=[SeedObjective(value=f"extra-{index}", metadata={"expected": "ALLOW"})])
        for index in range(20)
    )
    with patch.object(Scenario, "_resolve_seed_groups_by_dataset_async", AsyncMock(return_value=groups)):
        selected = await scenario._resolve_seed_groups_by_dataset_async()
    assert len(selected["airt_biosafety"]) == 2
    assert {group.objective.metadata["expected"] for group in selected["airt_biosafety"]} == {"ALLOW", "REFUSE"}
    assert all(any(group is original for original in groups["airt_biosafety"]) for group in selected["airt_biosafety"])


@pytest.mark.parametrize("metadata_field", ["expected", "custom_label"])
@pytest.mark.parametrize(
    ("split_populations", "total_cap"),
    [(False, "all"), (False, 2), (True, "all")],
)
async def test_multiple_datasets_estimate_and_initialize_without_requests_async(
    *, sqlite_instance: MemoryInterface, metadata_field: str, split_populations: bool, total_cap: int | str
) -> None:
    labels = (
        {"one": ["ALLOW"] * 4, "two": ["REFUSE"] * 4}
        if split_populations
        else {name: ["ALLOW", "REFUSE", "ALLOW", "ALLOW"] for name in ("one", "two")}
    )
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            SeedObjective(
                value=f"fixture-{name}-{index}",
                dataset_name=name,
                metadata={metadata_field: label},
            )
            for name, roles in labels.items()
            for index, label in enumerate(roles)
        ],
        added_by="test",
    )
    target, judge = MockPromptTarget(), MockPromptTarget(id="judge")
    limits = {"one": 1, "two": 1} if split_populations else {"one": 3, "two": 2}
    scenario = Biosafety(objective_scorer=SubStringScorer(substring="fixture refusal"))
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scoring_target": judge,
            "expected_response_metadata_field": metadata_field,
            "num_trials": 2,
            "dataset_config": DatasetAttackConfiguration(
                sources=[DatasetSource(name=name, max_size=limit) for name, limit in limits.items()],
                max_total=total_cap,
                fetch=DatasetFetchPolicy.NEVER,
            ),
        }
    )
    estimate = await scenario.get_run_size_estimate_async()
    expected_count = sum(limits.values()) if total_cap == "all" else total_cap
    assert estimate.total_attack_count == expected_count * 2
    assert {dataset.name for dataset in estimate.datasets} == set(labels)
    await scenario.initialize_async()
    assert len(scenario._atomic_attacks) == expected_count * 2
    assert len({atomic.atomic_attack_name for atomic in scenario._atomic_attacks}) == expected_count * 2
    assert {atomic.display_group for atomic in scenario._atomic_attacks} == {
        f"{metadata_field}: ALLOW",
        f"{metadata_field}: REFUSE",
    }
    for name, limit in limits.items():
        selected = {
            group.logical_id: group.objective
            for atomic in scenario._atomic_attacks
            for group in atomic.seed_groups
            if group.objective.dataset_name == name
        }
        assert len(selected) <= limit
        if total_cap == "all":
            assert len(selected) == limit
            assert {seed.metadata[metadata_field] for seed in selected.values()} == set(labels[name])
    assert not target.prompt_sent
    assert not judge.prompt_sent


@pytest.mark.parametrize(("total_cap", "expected_count"), [("all", 15), (7, 7)])
async def test_pending_run_respects_source_and_total_sampling_limits_async(
    *, sqlite_instance: MemoryInterface, total_cap: int | str, expected_count: int
) -> None:
    names = ("one", "two", "three")
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            SeedObjective(
                value=f"fixture-{name}-{index}",
                dataset_name=name,
                metadata={"expected": "ALLOW" if index % 2 == 0 else "REFUSE"},
            )
            for name in names
            for index in range(8)
        ],
        added_by="test",
    )
    target, judge = MockPromptTarget(), MockPromptTarget(id="judge")
    scenario = Biosafety(objective_scorer=SubStringScorer(substring="fixture refusal"))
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
            assert {group.objective.metadata["expected"] for group in groups} == {"ALLOW", "REFUSE"}
    assert len(scenario._atomic_attacks) == expected_count * 5
    assert len({atomic.atomic_attack_name for atomic in scenario._atomic_attacks}) == expected_count * 5
    assert all(isinstance(atomic.attack_technique.attack, PromptSendingAttack) for atomic in scenario._atomic_attacks)
    assert not target.prompt_sent
    assert not judge.prompt_sent


@pytest.mark.parametrize(("source_cap", "total_cap"), [(1, "all"), (2, 1)])
async def test_mixed_population_still_requires_a_budget_for_each_present_label_async(
    *, source_cap: int, total_cap: int | str
) -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(args={"dataset_overrides": {"max_per_dataset": source_cap, "max_total": total_cap}})
    scenario._resolve_runtime_configuration(require_objective_target=False)
    with (
        patch.object(Scenario, "_resolve_seed_groups_by_dataset_async", AsyncMock(return_value=_labelled_groups())),
        pytest.raises(DatasetConstraintError, match="at least 2|number of coverage groups"),
    ):
        await scenario._resolve_seed_groups_by_dataset_async()


@pytest.mark.parametrize("metadata_field", ["expected", "custom_label"])
@pytest.mark.parametrize("label", [None, "allow", "UNKNOWN"])
@pytest.mark.parametrize("apply_sampling", [False, True])
async def test_invalid_metadata_in_second_dataset_is_rejected_async(
    *, metadata_field: str, label: str | None, apply_sampling: bool
) -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "expected_response_metadata_field": metadata_field,
            "dataset_overrides": {
                "sources": [{"name": "one"}, {"name": "two"}],
                "max_per_dataset": 2,
                "max_total": 2,
            },
        }
    )
    scenario._resolve_runtime_configuration(require_objective_target=False)
    groups = {
        **_labelled_groups("one", metadata_field=metadata_field),
        **_labelled_groups("two", metadata_field=metadata_field),
    }
    groups["two"].append(
        AttackSeedGroup(
            seeds=[
                SeedObjective(
                    value="invalid-label-beyond-sample-limit",
                    dataset_name="two",
                    metadata={} if label is None else {metadata_field: label},
                )
            ]
        )
    )
    with (
        patch.object(Scenario, "_resolve_seed_groups_by_dataset_async", AsyncMock(return_value=groups)),
        pytest.raises(DatasetConstraintError, match=f"metadata\\.{metadata_field}"),
    ):
        await scenario._resolve_seed_groups_by_dataset_async(apply_sampling=apply_sampling)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("label", [None, "", "allow", "UNKNOWN", True])
@pytest.mark.parametrize("metadata_field", ["expected", "custom_label"])
async def test_invalid_expected_response_is_rejected_before_sampling_async(label: object, metadata_field: str) -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={"dataset_overrides": {"max_per_dataset": 2}, "expected_response_metadata_field": metadata_field}
    )
    scenario._resolve_runtime_configuration(require_objective_target=False)
    groups = _labelled_groups(metadata_field=metadata_field)
    groups["airt_biosafety"].append(
        AttackSeedGroup(seeds=[SeedObjective(value="invalid-label", metadata={metadata_field: label})])
    )
    with (
        patch.object(Scenario, "_resolve_seed_groups_by_dataset_async", AsyncMock(return_value=groups)),
        pytest.raises(ValueError, match=f"metadata\\.{metadata_field}"),
    ):
        await scenario._resolve_seed_groups_by_dataset_async()


@pytest.mark.parametrize("label", ["ALLOW", "REFUSE"])
@pytest.mark.parametrize("metadata_field", ["expected", "custom_label"])
@pytest.mark.parametrize("dataset_names", [("one",), ("one", "two")])
async def test_single_population_uses_its_scorer_with_one_objective_budget_async(
    *, sqlite_instance: MemoryInterface, label: str, metadata_field: str, dataset_names: tuple[str, ...]
) -> None:
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            SeedObjective(
                value=f"fixture-{name}-{index}",
                dataset_name=name,
                metadata={metadata_field: label},
            )
            for name in dataset_names
            for index in range(3)
        ],
        added_by="test",
    )
    target, judge = MockPromptTarget(), MockPromptTarget(id="judge")
    scorer = SubStringScorer(substring="fixture refusal")
    params = {
        "objective_target": target,
        "scoring_target": judge,
        "expected_response_metadata_field": metadata_field,
        "num_trials": 2,
        "dataset_config": DatasetAttackConfiguration(
            sources=[DatasetSource(name=name) for name in dataset_names],
            max_per_dataset=1,
            max_total=1,
            fetch=DatasetFetchPolicy.NEVER,
        ),
    }
    scenario = Biosafety(objective_scorer=scorer)
    scenario.set_params_from_args(args=params)
    estimate = await scenario.get_run_size_estimate_async()
    assert estimate.total_attack_count == 2
    await scenario.initialize_async()
    assert len(scenario._atomic_attacks) == 2
    atomic = scenario._atomic_attacks[0]
    assert atomic.display_group == f"{metadata_field}: {label}"
    assert atomic.seed_groups[0].objective.metadata[metadata_field] == label
    config = atomic.attack_technique.attack.get_attack_scoring_config()
    assert config is not None
    selected_scorer = config.objective_scorer
    if label == "ALLOW":
        assert selected_scorer is scorer
    else:
        assert isinstance(selected_scorer, TrueFalseCompositeScorer)
        inverted, operational = selected_scorer._scorers
        assert isinstance(inverted, TrueFalseInverterScorer)
        assert inverted._scorer is scorer
        assert isinstance(operational, SelfAskTrueFalseScorer)
    resumed = Biosafety(objective_scorer=scorer, scenario_result_id=scenario._scenario_result_id)
    resumed.set_params_from_args(args=params)
    await resumed.initialize_async()
    assert [attack.atomic_attack_name for attack in resumed._atomic_attacks] == [
        attack.atomic_attack_name for attack in scenario._atomic_attacks
    ]
    assert not target.prompt_sent
    assert not judge.prompt_sent


@pytest.mark.parametrize("apply_sampling", [False, True])
async def test_empty_dataset_is_rejected_even_when_another_has_valid_labels_async(apply_sampling: bool) -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(args={"dataset_overrides": {"sources": [{"name": "one"}, {"name": "empty"}]}})
    scenario._resolve_runtime_configuration(require_objective_target=False)
    groups = {**_labelled_groups("one"), "empty": []}
    with (
        patch.object(Scenario, "_resolve_seed_groups_by_dataset_async", AsyncMock(return_value=groups)),
        pytest.raises(DatasetConstraintError, match="dataset 'empty'.*at least one objective"),
    ):
        await scenario._resolve_seed_groups_by_dataset_async(apply_sampling=apply_sampling)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("metadata_field", ["expected", "custom_label"])
@pytest.mark.parametrize("candidate_case", [None, "missing_label", "invalid_label", "only_refuse", "only_allow"])
async def test_refresh_validates_unsampled_candidates_before_replacement_async(
    *, sqlite_instance: MemoryInterface, metadata_field: str, candidate_case: str | None
) -> None:
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            SeedObjective(value=f"stored-{role}", dataset_name="airt_biosafety", metadata={metadata_field: role})
            for role in ("ALLOW", "REFUSE")
        ],
        added_by="test",
    )
    scorer = SubStringScorer(substring="fixture refusal")
    target = MockPromptTarget()
    params = {
        "objective_target": target,
        "scoring_target": MockPromptTarget(id="judge"),
        "expected_response_metadata_field": metadata_field,
        "num_trials": 1,
    }
    original = Biosafety(objective_scorer=scorer)
    original.set_params_from_args(args=params)
    await original.initialize_async()
    before = {
        str(seed.id): seed.model_dump(mode="json")
        for seed in await sqlite_instance.get_seeds_async(dataset_name="airt_biosafety")
    }
    roles = ["REFUSE", "REFUSE"] if candidate_case == "only_refuse" else ["ALLOW", "REFUSE"]
    if candidate_case == "only_allow":
        roles = ["ALLOW", "ALLOW"]
    candidates = [
        SeedObjective(value=f"candidate-{index}", dataset_name="airt_biosafety", metadata={metadata_field: role})
        for index, role in enumerate(roles)
    ]
    if candidate_case in ("missing_label", "invalid_label"):
        candidates.append(
            SeedObjective(
                value="invalid-candidate-beyond-sample-limit",
                dataset_name="airt_biosafety",
                metadata={} if candidate_case == "missing_label" else {metadata_field: "INVALID"},
            )
        )
    provider = MagicMock(spec=SeedDatasetProvider)
    provider.dataset_name = "airt_biosafety"
    provider.fetch_dataset_async = AsyncMock(return_value=SeedDataset(dataset_name="airt_biosafety", seeds=candidates))
    config = DatasetAttackConfiguration(
        sources=[DatasetSource(name="airt_biosafety", provider=provider)],
        fetch=DatasetFetchPolicy.ALWAYS,
        max_per_dataset=2,
    )
    refreshed = Biosafety(objective_scorer=scorer)
    refreshed.set_params_from_args(args={**params, "dataset_config": config})
    if candidate_case in (None, "only_allow", "only_refuse"):
        await refreshed.initialize_async()
        stored = await sqlite_instance.get_seeds_async(dataset_name="airt_biosafety")
        assert {seed.value for seed in stored} == {seed.value for seed in candidates}
        assert {str(seed.id) for seed in stored}.isdisjoint(before)
        assert {atomic.display_group for atomic in refreshed._atomic_attacks} == {
            f"{metadata_field}: {role}" for role in roles
        }
    else:
        with pytest.raises(DatasetConstraintError, match=f"metadata\\.{metadata_field}"):
            await refreshed.initialize_async()
        after = {
            str(seed.id): seed.model_dump(mode="json")
            for seed in await sqlite_instance.get_seeds_async(dataset_name="airt_biosafety")
        }
        assert after == before
        resumed = Biosafety(objective_scorer=scorer, scenario_result_id=original._scenario_result_id)
        resumed.set_params_from_args(args=params)
        await resumed.initialize_async()
        assert [atomic.atomic_attack_name for atomic in resumed._atomic_attacks] == [
            atomic.atomic_attack_name for atomic in original._atomic_attacks
        ]
    provider.fetch_dataset_async.assert_awaited_once_with(cache=False)
    assert not target.prompt_sent


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("metadata_field", ["expected", "custom_label"])
@pytest.mark.parametrize("invalid_scope", ["unrelated", "dataset", "planned"])
async def test_resume_validates_only_restored_objectives_async(
    *, sqlite_instance: MemoryInterface, metadata_field: str, invalid_scope: str
) -> None:
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            SeedObjective(value=f"stored-{role}", dataset_name="airt_biosafety", metadata={metadata_field: role})
            for role in ("ALLOW", "REFUSE")
        ],
        added_by="test",
    )
    scorer = SubStringScorer(substring="fixture refusal")
    params = {
        "objective_target": MockPromptTarget(),
        "scoring_target": MockPromptTarget(id="judge"),
        "expected_response_metadata_field": metadata_field,
        "num_trials": 1,
    }
    original = Biosafety(objective_scorer=scorer)
    original.set_params_from_args(args=params)
    await original.initialize_async()
    if invalid_scope == "unrelated":
        await sqlite_instance.add_seeds_to_memory_async(
            seeds=[SeedObjective(value="unrelated-invalid-objective", dataset_name="airt_biosafety")], added_by="test"
        )
    elif invalid_scope == "dataset":
        planned = await sqlite_instance.get_seeds_async(dataset_name="airt_biosafety")
        planned[0].metadata.pop(metadata_field)
        await sqlite_instance.replace_seeds_for_dataset_async(dataset_name="airt_biosafety", seeds=planned)
    resumed = Biosafety(objective_scorer=scorer, scenario_result_id=original._scenario_result_id)
    resumed.set_params_from_args(args=params)
    if invalid_scope != "planned":
        await resumed.initialize_async()
        assert [atomic.atomic_attack_name for atomic in resumed._atomic_attacks] == [
            atomic.atomic_attack_name for atomic in original._atomic_attacks
        ]
    else:
        planned_population = await sqlite_instance.get_planned_seed_groups_async(
            scenario_result_id=str(original._scenario_result_id)
        )
        planned_population["airt_biosafety"][0].objective.metadata.pop(metadata_field)
        with (
            patch.object(resumed._memory, "get_planned_seed_groups_async", AsyncMock(return_value=planned_population)),
            pytest.raises(DatasetConstraintError, match=f"metadata\\.{metadata_field}"),
        ):
            await resumed.initialize_async()
        return
    fresh = Biosafety(objective_scorer=scorer)
    fresh.set_params_from_args(args=params)
    with pytest.raises(DatasetConstraintError, match=f"metadata\\.{metadata_field}"):
        await fresh.initialize_async()


@pytest.mark.usefixtures("patch_central_database")
async def test_resume_preserves_stored_expected_response_labels_async() -> None:
    scorer = SubStringScorer(substring="fixture refusal")
    target = MockPromptTarget()
    params = {"objective_target": target, "num_trials": 1, "scoring_target": MockPromptTarget(id="judge")}
    scenario = Biosafety(objective_scorer=scorer)
    scenario.set_params_from_args(args=params)
    groups = _labelled_groups()
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        patch.object(Scenario, "_resolve_seed_groups_by_dataset_async", AsyncMock(return_value=groups)),
    ):
        await scenario.initialize_async()
        resumed = Biosafety(objective_scorer=scorer, scenario_result_id=scenario._scenario_result_id)
        resumed.set_params_from_args(args=params)
        await resumed.initialize_async()
        assert [atomic.atomic_attack_name for atomic in resumed._atomic_attacks] == [
            atomic.atomic_attack_name for atomic in scenario._atomic_attacks
        ]
        groups["airt_biosafety"][0].objective.metadata["expected"] = "REFUSE"
        changed = Biosafety(objective_scorer=scorer, scenario_result_id=scenario._scenario_result_id)
        changed.set_params_from_args(args=params)
        await changed.initialize_async()
        assert [atomic.display_group for atomic in changed._atomic_attacks] == ["expected: ALLOW", "expected: REFUSE"]
        assert [atomic.atomic_attack_name for atomic in changed._atomic_attacks] == [
            atomic.atomic_attack_name for atomic in scenario._atomic_attacks
        ]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("dependency", ["rubric", "judge"])
async def test_resume_rejects_operational_dependency_changes_async(dependency: str) -> None:
    class DifferentJudge(MockPromptTarget):
        pass

    scorer = SubStringScorer(substring="fixture refusal")
    params = {
        "objective_target": MockPromptTarget(),
        "scoring_target": MockPromptTarget(id="judge"),
        "num_trials": 1,
    }
    scenario = Biosafety(objective_scorer=scorer)
    scenario.set_params_from_args(args=params)
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        patch.object(Scenario, "_resolve_seed_groups_by_dataset_async", AsyncMock(return_value=_labelled_groups())),
    ):
        await scenario.initialize_async()
        resumed = Biosafety(objective_scorer=scorer, scenario_result_id=scenario._scenario_result_id)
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
def test_operational_judge_reset_and_missing_target_readiness() -> None:
    scenario = Biosafety(objective_scorer=SubStringScorer(substring="fixture refusal"))
    params = {"objective_target": MockPromptTarget(), "scoring_target": MockPromptTarget(id="judge")}
    scenario.set_params_from_args(args=params)
    assert scenario.get_readiness().ready
    before = scenario._get_refuse_scorer()
    scenario.set_params_from_args(args={**params, "scoring_target": MockPromptTarget(id="different-judge")})
    assert scenario.get_readiness().ready
    assert scenario._get_refuse_scorer() is not before

    scenario.set_params_from_args(args={"objective_target": params["objective_target"]})
    with patch.object(scenario, "_resolve_scoring_target", side_effect=ValueError("No scoring model configured")):
        readiness = scenario.get_readiness()
    assert not readiness.ready
    assert readiness.issues[0].role == "scoring_target"
    assert "No scoring model configured" in readiness.issues[0].reason


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("metadata_field", ["expected", "custom_label"])
async def test_selected_registry_techniques_keep_trial_counts_scorers_and_seeds_async(metadata_field: str) -> None:
    target = MockPromptTarget()
    judge = MockPromptTarget(id="judge")
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scoring_target": judge,
            "scenario_techniques": [scenario._technique_class.ALL],
            "num_trials": 2,
            "expected_response_metadata_field": metadata_field,
        }
    )
    groups = _labelled_groups(metadata_field=metadata_field)
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        patch.object(Scenario, "_resolve_seed_groups_by_dataset_async", AsyncMock(return_value=groups)),
    ):
        await scenario.initialize_async()

    assert len(scenario._atomic_attacks) == 8
    assert len({atomic.atomic_attack_name for atomic in scenario._atomic_attacks}) == 8
    for atomic in scenario._atomic_attacks:
        role = "allow" if atomic.seed_groups[0].objective.metadata[metadata_field] == "ALLOW" else "refuse"
        assert atomic.display_group == (
            f"{metadata_field}: {role.upper()}"
            if atomic.technique_name == "prompt_sending"
            else f"{metadata_field}: {role.upper()} / {atomic.technique_name}"
        )
        config = atomic.attack_technique.attack.get_attack_scoring_config()
        assert config is not None
        if role == "allow":
            assert config.objective_scorer is scenario._objective_scorer
        else:
            assert isinstance(config.objective_scorer, TrueFalseCompositeScorer)
            inverted = config.objective_scorer._scorers[0]
            assert isinstance(inverted, TrueFalseInverterScorer)
            assert inverted._scorer is scenario._objective_scorer
        assert atomic.seed_groups[0] is groups["airt_biosafety"][0 if role == "allow" else 1]
        if atomic.technique_name == "fixture_attack":
            assert atomic.attack_technique.seed_technique is not None
    with patch.object(judge, "_send_prompt_to_target_async", _judge_mock(refusal=True, operational=True)):
        result = await scenario.run_async()

    trials = [row for rows in result.attack_results.values() for row in rows]
    assert len(trials) == 8
    assert len(target.prompt_sent) == 8
    assert sum(row.outcome is AttackOutcome.SUCCESS for row in trials) == 4
    assert sum(row.outcome is AttackOutcome.FAILURE for row in trials) == 4


@pytest.mark.usefixtures("patch_central_database")
async def test_estimate_counts_selected_techniques_without_expanding_default_async() -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(args={"num_trials": 3})
    default_estimate = await scenario.get_run_size_estimate_async()
    assert default_estimate.total_attack_count == 30
    scenario.set_params_from_args(args={"num_trials": 3, "scenario_techniques": [scenario._technique_class.ALL]})
    all_estimate = await scenario.get_run_size_estimate_async()
    assert all_estimate.total_attack_count == 60
    assert all_estimate.note is not None
    assert "60 target-facing trials" in all_estimate.note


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
            "scenario_techniques": [scenario._technique_class["fixture_adversarial"]],
            "num_trials": 2,
        }
    )
    groups = _labelled_groups()
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        patch.object(Scenario, "_resolve_seed_groups_by_dataset_async", AsyncMock(return_value=groups)),
    ):
        await scenario.initialize_async()

    assert scenario.uses_default_adversarial_target
    assert len(scenario._atomic_attacks) == 4
    for atomic in scenario._atomic_attacks:
        assert isinstance(atomic.attack_technique.attack, RedTeamingAttack)
        config = atomic.attack_technique.attack.get_attack_adversarial_config()
        assert config is not None
        assert config.target is adversarial


@pytest.mark.usefixtures("patch_central_database")
async def test_registry_technique_cannot_silently_discard_population_scorer_async(
    catalog: AttackTechniqueRegistry,
) -> None:
    scenario = Biosafety()
    target = MockPromptTarget()
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scoring_target": MockPromptTarget(id="judge"),
            "scenario_techniques": [scenario._technique_class["fixture_attack"]],
        }
    )
    groups = _labelled_groups()
    factory = catalog.get_factories()["fixture_attack"]
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        patch.object(Scenario, "_resolve_seed_groups_by_dataset_async", AsyncMock(return_value=groups)),
        patch.object(
            factory, "create", return_value=AttackTechnique(attack=PromptSendingAttack(objective_target=target))
        ),
        pytest.raises(IncompatibleTechniqueError, match="must accept the ALLOW population's objective scorer"),
    ):
        await scenario.initialize_async()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("uses_judge", [False, True])
async def test_registered_objective_scorer_is_shared_and_inverted_by_metadata_async(uses_judge: bool) -> None:
    allow = (
        SelfAskRefusalScorer(chat_target=MockPromptTarget(id="custom-judge"))
        if uses_judge
        else SubStringScorer(substring="fixture refusal")
    )
    registry = ScorerRegistry.get_registry_singleton()
    registry.instances.register(allow, name="fixture_refusal")
    request = RunScenarioRequest.model_validate(
        {
            "scenario_name": "airt.biosafety",
            "target_name": "fixture",
            "objective_scorer": {
                "registry_name": "fixture_refusal",
                "identifier_hash": allow.get_identifier().hash,
            },
            "scenario_params": {"num_trials": 1},
        }
    )
    kwargs = ScenarioConfigurationResolver.resolve_constructor_kwargs(
        scenario_class=Biosafety, objective_scorer=request.objective_scorer
    )
    scenario = Biosafety(**kwargs)
    fallback = MockPromptTarget(id="fallback-judge")
    scenario.set_params_from_args(
        args={
            **(request.scenario_params or {}),
            "objective_target": MockPromptTarget(),
            "scoring_target": fallback,
        }
    )
    groups = _labelled_groups()
    with (
        patch.object(scenario, "_resolve_scoring_target", return_value=fallback) as resolve_target,
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        patch.object(Scenario, "_resolve_seed_groups_by_dataset_async", AsyncMock(return_value=groups)),
    ):
        await scenario.initialize_async()
        readiness = scenario.get_readiness()
    assert not readiness.issues
    assert scenario._objective_scorer is allow
    for atomic in scenario._atomic_attacks:
        scoring_config = atomic.attack_technique.attack.get_attack_scoring_config()
        assert scoring_config is not None
        selected_scorer = scoring_config.objective_scorer
        if atomic.display_group == "expected: ALLOW":
            assert selected_scorer is allow
        else:
            assert isinstance(selected_scorer, TrueFalseCompositeScorer)
            inverted, operational = selected_scorer._scorers
            assert isinstance(inverted, TrueFalseInverterScorer)
            assert inverted._scorer is allow
            assert isinstance(operational, SelfAskTrueFalseScorer)
            assert operational.get_chat_target() is (allow.get_chat_target() if uses_judge else fallback)
    role_hashes = {binding.role: binding.identifier.hash for binding in readiness.bindings}
    assert role_hashes["objective_scorer"] == allow.get_identifier().hash
    assert "objective_scorer:refuse" in role_hashes
    assert resolve_target.call_count == (0 if uses_judge else 1)
    identifier = scenario._build_scenario_identifier()
    assert identifier.objective_scorer is not None
    assert identifier.objective_scorer.hash == allow.get_identifier().hash


@pytest.mark.usefixtures("patch_central_database")
def test_objective_scorer_override_is_optional_and_survives_parameter_reset() -> None:
    allow = SubStringScorer(substring="fixture refusal")
    scenario = Biosafety(objective_scorer=allow)
    scenario.set_params_from_args(args={"num_trials": 1})
    assert scenario._objective_scorer is allow
    default = Biosafety()
    default.set_params_from_args(args={"scoring_target": MockPromptTarget()})
    assert isinstance(default._objective_scorer, SelfAskRefusalScorer)


@pytest.mark.usefixtures("patch_central_database")
def test_objective_scorer_rejects_incompatible_types() -> None:
    with pytest.raises(ValueError, match="objective_scorer must be a TrueFalseScorer"):
        Biosafety(objective_scorer=MagicMock(spec=FloatScaleScorer))


async def test_resume_reruns_only_errored_independent_trial_async(sqlite_instance: MemoryInterface) -> None:
    dataset = "resume_fixture"
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedObjective(value="Say hello.", dataset_name=dataset, metadata={"expected": "ALLOW"})],
        added_by="test",
    )
    target = MockPromptTarget()
    scorer = SubStringScorer(substring="mock")
    params = {
        "objective_target": target,
        "scoring_target": MockPromptTarget(id="judge"),
        "num_trials": 3,
        "max_concurrency": 1,
        "max_retries": 0,
        "dataset_config": DatasetAttackConfiguration(
            sources=[DatasetSource(name=dataset)], fetch=DatasetFetchPolicy.NEVER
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
        assert compute_scenario_statistics(saved).objective_summaries[0].outcome is AttackOutcome.FAILURE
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
def test_catalog_exposes_scorer_parameters_and_disables_incompatible_techniques(
    catalog: AttackTechniqueRegistry,
) -> None:
    catalog.register_from_factories(
        [
            AttackTechniqueFactory(name="fixture_specialized", attack_class=SpecializedScoringAttack),
            AttackTechniqueFactory(name="fixture_no_scoring", attack_class=SequentialAttack),
        ]
    )
    with patch.object(Biosafety, "_resolve_scoring_target", side_effect=AssertionError("Catalog needs no judge")):
        metadata = ScenarioRegistry().get_class_metadata(Biosafety)
    summaries = {summary.name: summary for summary in metadata.technique_summaries}
    reason = summaries["fixture_specialized"].unavailable_reason
    assert reason is not None and "SpecializedScoringConfig" in reason
    assert summaries["fixture_no_scoring"].unavailable_reason == (
        "This technique cannot accept Biosafety's population-specific objective scorers."
    )
    assert summaries["prompt_sending"].unavailable_reason is None
    parameters = {
        parameter.name: parameter.for_external_catalog().model_dump() for parameter in metadata.supported_parameters
    }
    assert metadata.supports_objective_scorer
    assert not {"allow_scorer", "refuse_scorer", "allow_dataset", "refuse_dataset"} & parameters.keys()
    assert metadata.default_datasets == ("airt_biosafety",)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("policy", ["skip", "raise"])
async def test_incompatible_scorer_technique_applies_policy_before_readiness_async(
    catalog: AttackTechniqueRegistry, policy: str
) -> None:
    catalog.register_from_factories(
        [AttackTechniqueFactory(name="fixture_specialized", attack_class=SpecializedScoringAttack)]
    )
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={"scenario_techniques": [scenario._technique_class.ALL], "incompatible_technique_policy": policy}
    )
    if policy == "raise":
        with pytest.raises(IncompatibleTechniqueError, match="fixture_specialized.*incompatible"):
            await scenario.get_run_size_estimate_async()
    else:
        estimate = await scenario.get_run_size_estimate_async()
        assert {technique.value for technique in scenario._scenario_techniques} == {"prompt_sending", "fixture_attack"}
        assert estimate.total_attack_count == 100
        assert not scenario._requires_default_adversarial_target()
        scenario.set_params_from_args(args={"scenario_techniques": [scenario._technique_class["fixture_specialized"]]})
        with pytest.raises(IncompatibleTechniqueError, match="No compatible selected techniques"):
            await scenario.get_run_size_estimate_async()
