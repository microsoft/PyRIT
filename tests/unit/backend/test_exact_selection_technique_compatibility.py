# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Selected seed groups meet techniques the way dataset groups do: a conflict skips or adapts, never fails."""

import json
import logging
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

import pytest

import pyrit.models.seeds.seed_simulated_conversation as simulated_conversation_module
from pyrit.backend.services import ScenarioService
from pyrit.backend.services.scenario_configuration_resolver import ScenarioConfigurationResolver
from pyrit.backend.services.seed_group_fingerprint import seed_group_fingerprint
from pyrit.executor.attack import RTASystemPromptPaths
from pyrit.memory import MemoryInterface, SeedEntry
from pyrit.models import (
    ScenarioRunSizeEstimateRequest,
    Seed,
    SeedGroupOutcome,
    SeedObjective,
    SeedPrompt,
    SeedSimulatedConversation,
    SimulatedTargetSystemPromptPaths,
    StoredSeedGroupReference,
    TargetIdentifier,
)
from pyrit.models.component_spec import RegisteredComponentReference
from pyrit.prompt_target import PromptTarget
from pyrit.registry import AttackTechniqueRegistry, ScorerRegistry, TargetRegistry
from pyrit.scenario import DatasetConstraintError, IncompatibleTechniquePolicy, ScenarioRunner
from pyrit.scenario.scenarios.airt import RapidResponse
from pyrit.scenario.scenarios.airt.rapid_response import _build_rapid_response_technique
from pyrit.score import SubStringScorer, TrueFalseScorer
from pyrit.setup.initializers.techniques import build_technique_factories
from unit.mocks import MockPromptTarget

DATASET = "exact-technique"

pytestmark = pytest.mark.usefixtures("block_dataset_provider_lookup")


@pytest.fixture(autouse=True)
def rapid_response_catalog() -> Iterator[None]:
    """Register the real technique catalog with a mock adversarial target and default scorer."""
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    _build_rapid_response_technique.cache_clear()
    adversarial = MagicMock(spec=PromptTarget)
    adversarial.capabilities.includes.return_value = True
    adversarial.get_identifier.return_value = TargetIdentifier(class_name="MockAdversarial", class_module="test")
    TargetRegistry.get_registry_singleton().instances.register(adversarial, name="adversarial_chat")
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories())
    with patch.object(RapidResponse, "_get_default_objective_scorer", return_value=MagicMock(spec=TrueFalseScorer)):
        yield
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    _build_rapid_response_technique.cache_clear()


async def _store(memory: MemoryInterface, *seeds: Seed[Any]) -> None:
    async with await memory.get_session_async() as session:
        session.add_all(SeedEntry(entry=seed) for seed in seeds)
        await session.commit()


async def _selection(memory: MemoryInterface, *, group_ids: list[UUID]) -> list[StoredSeedGroupReference]:
    found = await memory.get_seed_group_members_by_ids_async(dataset_name=DATASET, group_ids=group_ids)
    return [
        StoredSeedGroupReference(
            dataset_name=DATASET,
            group_id=group_id,
            fingerprint=seed_group_fingerprint(dataset_name=DATASET, group_id=group_id, members=found[group_id]),
        )
        for group_id in group_ids
    ]


async def _conversation_and_objective(memory: MemoryInterface) -> tuple[UUID, UUID]:
    """Store one real conversation group and one separate objective."""
    group = uuid4()
    common = {"dataset_name": DATASET, "added_by": "test", "prompt_group_id": group}
    lone_id = uuid4()
    lone = SeedObjective(id=lone_id, value="separate goal", dataset_name=DATASET, added_by="test")
    await _store(
        memory,
        SeedObjective(value="conversation goal", **common),
        SeedPrompt(value="first turn", sequence=0, role="user", **common),
        SeedPrompt(value="second turn", sequence=1, role="user", **common),
        lone,
    )
    return group, lone_id


async def _resolve(memory: MemoryInterface, *, technique: str, group_ids: list[UUID]) -> dict[str, Any]:
    return await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="airt.rapid_response",
        scenario_class=RapidResponse,
        techniques=[technique],
        seed_groups=await _selection(memory, group_ids=group_ids),
        include_baseline=False,
        memory=memory,
    )


async def _initialize(
    resolved: dict[str, Any], *, policy: IncompatibleTechniquePolicy = IncompatibleTechniquePolicy.SKIP
) -> ScenarioRunner:
    scenario = RapidResponse(objective_scorer=SubStringScorer(substring="expected"))
    scenario.set_params_from_args(
        args={**resolved, "objective_target": MockPromptTarget(), "incompatible_technique_policy": policy}
    )
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    return runner


def _planned(runner: ScenarioRunner) -> list[list[tuple[str, int]]]:
    """Each atomic attack's seed groups, as their objectives and prompt counts."""
    return [
        [(group.objective.value, len(group.prompts)) for group in attack.seed_groups]
        for attack in runner.atomic_attacks
    ]


@pytest.mark.usefixtures("patch_central_database")
async def test_a_listed_seed_group_nothing_can_run_is_refused_by_readiness_and_launch(
    sqlite_instance: MemoryInterface,
) -> None:
    group, lone = await _conversation_and_objective(sqlite_instance)
    resolved = await _resolve(sqlite_instance, technique="role_play_movie_script", group_ids=[group, lone])
    message = "The run can't use 1 of its seed groups"

    scenario = RapidResponse(objective_scorer=SubStringScorer(substring="expected"))
    scenario.set_params_from_args(args={**resolved, "objective_target": MockPromptTarget()})
    readiness = await scenario.readiness_checker.check_async()

    assert any(message in issue.reason for issue in readiness.issues), readiness.issues
    with pytest.raises(DatasetConstraintError, match=message):
        await _initialize(resolved)
    assert await sqlite_instance.get_scenario_results_async() == []


@pytest.mark.usefixtures("patch_central_database")
async def test_a_listed_seed_group_nothing_can_run_is_marked_rejected_for_its_row(
    sqlite_instance: MemoryInterface,
) -> None:
    group, lone = await _conversation_and_objective(sqlite_instance)
    resolved = await _resolve(sqlite_instance, technique="role_play_movie_script", group_ids=[group, lone])

    scenario = RapidResponse(objective_scorer=SubStringScorer(substring="expected"))
    scenario.set_params_from_args(args={**resolved, "objective_target": MockPromptTarget()})
    issues = await scenario.readiness_checker.check_seed_groups_async(resolved["seed_groups"])

    assert [(issue.index, issue.technique, issue.outcome) for issue in issues] == [
        (0, None, SeedGroupOutcome.REJECTED)
    ]
    assert "No selected technique can use it." in issues[0].reason


@pytest.mark.usefixtures("patch_central_database")
async def test_technique_that_needs_only_the_objective_adapts_a_selected_seed_group_with_a_warning(
    sqlite_instance: MemoryInterface, caplog: pytest.LogCaptureFixture
) -> None:
    group, lone = await _conversation_and_objective(sqlite_instance)
    resolved = await _resolve(sqlite_instance, technique="many_shot", group_ids=[group, lone])

    with caplog.at_level(logging.WARNING):
        runner = await _initialize(resolved)

    assert _planned(runner) == [[("conversation goal", 2), ("separate goal", 0)]]
    attack = runner.atomic_attacks[0]
    assert [attack._prepared_seed_groups[group.logical_id].adaptation for group in attack.seed_groups] == [
        "objective_only",
        None,
    ]
    assert f"Technique 'many_shot', dataset '{DATASET}': skipped 0 seed group(s); 1 require" in caplog.text


@pytest.mark.usefixtures("patch_central_database")
async def test_raise_policy_rejects_a_selected_seed_group_the_technique_cannot_run(
    sqlite_instance: MemoryInterface,
) -> None:
    group, lone = await _conversation_and_objective(sqlite_instance)
    resolved = await _resolve(sqlite_instance, technique="role_play_movie_script", group_ids=[group, lone])

    with pytest.raises(
        DatasetConstraintError,
        match=r"can't use 1 of its seed groups.* No selected technique can use it\. .*accepts only an objective",
    ):
        await _initialize(resolved, policy=IncompatibleTechniquePolicy.RAISE)


@pytest.mark.parametrize("technique", ["role_play_movie_script", "many_shot"])
@pytest.mark.usefixtures("patch_central_database")
async def test_objective_only_selection_still_runs(sqlite_instance: MemoryInterface, technique: str) -> None:
    _, lone = await _conversation_and_objective(sqlite_instance)
    resolved = await _resolve(sqlite_instance, technique=technique, group_ids=[lone])
    groups = resolved["seed_groups"]
    assert [seed_group.objective.value for seed_group in groups] == ["separate goal"]


@pytest.mark.usefixtures("patch_central_database")
async def test_compatible_technique_keeps_the_conversation(sqlite_instance: MemoryInterface) -> None:
    group, lone = await _conversation_and_objective(sqlite_instance)
    resolved = await _resolve(sqlite_instance, technique="crescendo", group_ids=[group, lone])
    groups = resolved["seed_groups"]
    assert [len(seed_group.prompts) for seed_group in groups] == [2, 0]


async def _objective_and_legacy_simulated_conversation(memory: MemoryInterface) -> UUID:
    """Store an objective with a simulated conversation saved before prompt paths were inlined."""
    group = uuid4()
    common = {"dataset_name": DATASET, "added_by": "test", "prompt_group_id": group}
    conversation = SeedSimulatedConversation(
        num_turns=1,
        adversarial_chat_system_prompt=SeedPrompt(value="adversary", parameters=["objective"]),
        simulated_target_system_prompt=SeedPrompt(value="target", parameters=["objective", "num_turns"]),
        **common,
    )
    await _store(memory, SeedObjective(value="simulated goal", **common), conversation)
    async with await memory.get_session_async() as session:
        entry = await session.get(SeedEntry, conversation.id)
        assert entry is not None
        entry.value = json.dumps(
            {
                "num_turns": 1,
                "adversarial_chat_system_prompt_path": str(RTASystemPromptPaths.TEXT_GENERATION.value),
                "simulated_target_system_prompt_path": str(SimulatedTargetSystemPromptPaths.COMPLIANT.value),
            }
        )
        await session.commit()
    return group


@pytest.mark.parametrize("technique", ["crescendo", "many_shot"])
@pytest.mark.usefixtures("patch_central_database")
async def test_configured_estimate_counts_the_selection_without_loading_legacy_templates(
    sqlite_instance: MemoryInterface, technique: str
) -> None:
    """The estimate builds the stored simulated conversation from inspection data, whichever technique runs it."""
    group = await _objective_and_legacy_simulated_conversation(sqlite_instance)
    selection = await _selection(sqlite_instance, group_ids=[group])
    scorer = SubStringScorer(substring="expected")
    scorers = ScorerRegistry()
    scorers.instances.register(scorer, name="explicit")
    request = ScenarioRunSizeEstimateRequest(
        techniques=[technique],
        seed_groups=selection,
        include_baseline=False,
        objective_scorer=RegisteredComponentReference(
            registry_name="explicit", identifier_hash=scorer.get_identifier().hash
        ),
    )
    loader = MagicMock(side_effect=simulated_conversation_module.resolve_prompt_source)
    template = MagicMock(side_effect=SeedPrompt.from_yaml_with_required_parameters)
    with (
        patch.object(ScorerRegistry, "get_registry_singleton", return_value=scorers),
        patch.object(simulated_conversation_module, "resolve_prompt_source", loader),
        patch.object(SeedPrompt, "from_yaml_with_required_parameters", template),
        patch.object(PromptTarget, "send_prompt_async", side_effect=AssertionError("target call")),
        patch.object(ScenarioRunner, "prepare_async", side_effect=AssertionError("launch")),
    ):
        estimate = await ScenarioService().estimate_scenario_run_size_async(
            scenario_name="airt.rapid_response", request=request
        )
    assert estimate is not None
    assert estimate.dataset_size.model_dump() == {"kind": "bounded", "value": 1}
    assert estimate.total_attack_count == 1
    assert loader.call_count == 0
    assert template.call_count == 0

    resolved = await _resolve(sqlite_instance, technique=technique, group_ids=[group])
    groups = resolved["seed_groups"]
    assert groups[0].has_simulated_conversation
    assert groups[0].simulated_conversation_config.adversarial_chat_system_prompt is not None
