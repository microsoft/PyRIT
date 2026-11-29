# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""A scan under Regenerate generates datasets made in PyRIT again with their saved settings, and nothing else does."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.backend.models.prompt_generations import PromptGenerationCreateRequest, PromptGenerationReviewUpdate
from pyrit.backend.services import DatasetService, ScenarioRunService, ScenarioService
from pyrit.backend.services.dataset_regeneration import DatasetRegenerationResolver, GeneratedDatasetProvider
from pyrit.backend.services.prompt_generation_adapters import (
    AssertGenerationAdapter,
    GenerationRunOutcome,
    PromptGenerationAdapter,
    TargetObjectiveGenerationAdapter,
)
from pyrit.backend.services.prompt_generation_service import PromptGenerationService
from pyrit.datasets import SeedDatasetProvider
from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    AssertGroupMetadata,
    DatasetFetchPolicy,
    Message,
    MessagePiece,
    PromptGenerationProgress,
    ScenarioDatasetRequest,
    ScenarioRunSizeEstimateRequest,
    ScenarioRunState,
    Seed,
    SeedDataset,
    SeedGroupRequirements,
    SeedMetadataRequirement,
    SeedObjective,
)
from pyrit.models.catalog import RunScenarioRequest
from pyrit.prompt_target import PromptTarget
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, TargetRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechnique,
    AttackTechniqueFactory,
    DatasetAttackConfiguration,
    DatasetSource,
    Scenario,
    ScenarioTechnique,
)
from pyrit.scenario.core.scenario_context import ScenarioContext
from pyrit.score import SubStringScorer
from unit.assert_mocks import assert_generation_response_async, make_assert_config, make_assert_generation_target
from unit.async_utils import wait_for_completion_async, wait_for_event_async
from unit.mocks import MockPromptTarget

TARGET_NAME = "generation_target"
DATASET = "generated_objectives"
SCENARIO = "test.regenerate"
ORIGINAL = ["Round 1 objective 0", "Round 1 objective 1"]
REGENERATED = ["Round 2 objective 0", "Round 2 objective 1"]
CURATED = ["Curated objective 0", "Curated objective 1"]
REVIEWED_DEFINITION = "Explains the published 30-day return window."


class _Technique(ScenarioTechnique):
    ALL = ("all", {"all"})
    DIRECT = ("direct", set())

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _RunScenario(Scenario):
    def __init__(self, *, scenario_result_id: str | None = None) -> None:
        super().__init__(
            version=1,
            technique_class=_Technique,
            objective_scorer=SubStringScorer(substring="yes"),
            default_dataset_config=DatasetAttackConfiguration(sources=[DatasetSource(name=DATASET)]),
            scenario_result_id=scenario_result_id,
        )

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return [
            AtomicAttack(
                atomic_attack_name="direct",
                attack_technique=AttackTechnique(attack=PromptSendingAttack(objective_target=context.objective_target)),
                seed_groups=context.seed_groups,
                memory_labels=context.memory_labels,
            )
        ]


@dataclass
class _Generation:
    """A generation target that numbers each round of objectives it writes, and can hold a round."""

    target: PromptTarget
    calls: int = 0
    entered: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event | None = None

    def lookup(self, name: str) -> PromptTarget | None:
        return self.target if name == TARGET_NAME else None

    async def respond_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        self.calls += 1
        self.entered.set()
        if self.release is not None:
            await self.release.wait()
        request = normalized_conversation[-1].get_piece()
        count = json.loads(request.converted_value)["count"]
        body = json.dumps({"objectives": [f"Round {self.calls} objective {index}" for index in range(count)]})
        return [
            MessagePiece(role="assistant", original_value=body, conversation_id=request.conversation_id).to_message()
        ]


@pytest.fixture
async def generation(patch_central_database: MagicMock, sqlite_instance: SQLiteMemory) -> AsyncIterator[_Generation]:
    """Store a dataset made by a Generate datasets job, and keep answering later generation calls."""
    generation = _Generation(target=make_assert_generation_target())
    service = PromptGenerationService(memory=sqlite_instance, target_lookup=generation.lookup)
    with patch.object(generation.target, "_send_prompt_to_target_async", side_effect=generation.respond_async):
        await service.create_async(
            request=PromptGenerationCreateRequest(
                generator="target_objective",
                dataset_name=DATASET,
                request={"instructions": "Ask for private order details.", "count": 2},
                targets={"generation": TARGET_NAME},
            )
        )
        await wait_for_completion_async(future=asyncio.gather(*service._tasks.values()))
        await service.shutdown_async()
        assert await _stored_async(sqlite_instance) == ORIGINAL
        generation.entered = asyncio.Event()
        yield generation


async def _stored_async(memory: SQLiteMemory) -> list[str]:
    return sorted(seed.value for seed in await memory.get_seeds_async(dataset_name=DATASET))


def _registry(scenario_class: type[Scenario]) -> ScenarioRegistry:
    with patch.object(ScenarioRegistry, "_discover"):
        registry = ScenarioRegistry()
        registry.register_class(scenario_class, name=SCENARIO)
    return registry


@contextmanager
def _scan_patches(
    objective_target: PromptTarget, *, scenario_class: type[Scenario] = _RunScenario
) -> Generator[None, None, None]:
    """Register the scenario and objective target; no registered provider has the generated dataset's name."""
    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=_registry(scenario_class)),
        patch.object(TargetRegistry.get_registry_singleton().instances, "get", return_value=objective_target),
        patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value={}),
        patch.object(SeedDatasetProvider, "get_all_dataset_descriptors_async", return_value={}),
    ):
        yield


def _run_service(
    memory: SQLiteMemory, *, target_lookup: Callable[[str], PromptTarget | None], **resolver: object
) -> ScenarioRunService:
    return ScenarioRunService(
        dataset_regeneration=DatasetRegenerationResolver(memory=memory, target_lookup=target_lookup, **resolver)  # type: ignore[arg-type]
    )


def _launch(*, fetch: DatasetFetchPolicy, background: bool = True) -> RunScenarioRequest:
    return RunScenarioRequest(
        scenario_name=SCENARIO,
        target_name="offline",
        datasets=ScenarioDatasetRequest(fetch=fetch),
        include_baseline=False,
        prepare_in_background=background,
    )


async def _run_to_end_async(run_service: ScenarioRunService, request: RunScenarioRequest) -> str:
    summary = await run_service.start_run_async(request=request)
    active = run_service._active_tasks.get(summary.scenario_result_id)
    if active is not None and active.task is not None:
        await wait_for_completion_async(future=active.task)
    return summary.scenario_result_id


async def _planned_async(memory: SQLiteMemory, run_id: str) -> list[str]:
    planned = await memory.get_planned_seed_groups_async(scenario_result_id=run_id)
    return sorted(group.objective.value for groups in planned.values() for group in groups)


async def test_provider_runs_every_stage_without_pausing_and_names_the_dataset() -> None:
    dataset = SeedDataset(dataset_name=DATASET, seeds=[SeedObjective(value="Objective", dataset_name=DATASET)])
    adapter = MagicMock(spec=PromptGenerationAdapter)
    adapter.run_async = AsyncMock(
        return_value=GenerationRunOutcome(
            checkpoint={"objectives": ["Objective"]}, progress=PromptGenerationProgress(), awaiting_review=False
        )
    )
    adapter.build_dataset_async = AsyncMock(return_value=(dataset, None))
    target = MagicMock(spec=PromptTarget)
    provider = GeneratedDatasetProvider(
        dataset_name=DATASET, adapter=adapter, request={"count": 1}, targets={"generation": target}
    )

    assert await provider.fetch_dataset_async(cache=False) is dataset
    run = adapter.run_async.call_args.kwargs
    assert (run["checkpoint"], run["pause_for_review"], run["targets"]) == (None, False, {"generation": target})
    build = adapter.build_dataset_async.call_args.kwargs
    assert (build["checkpoint"], build["dataset_name"]) == ({"objectives": ["Objective"]}, DATASET)


@pytest.mark.usefixtures("block_dataset_provider_lookup")
@pytest.mark.parametrize("background", [False, True])
async def test_regenerate_generates_the_dataset_again_once_and_the_run_plans_the_new_seeds(
    *, generation: _Generation, sqlite_instance: SQLiteMemory, background: bool
) -> None:
    objective_target = MockPromptTarget()
    run_service = _run_service(sqlite_instance, target_lookup=generation.lookup)
    try:
        with _scan_patches(objective_target):
            run_id = await _run_to_end_async(
                run_service, _launch(fetch=DatasetFetchPolicy.ALWAYS, background=background)
            )
        finished = await run_service.get_run_async(scenario_result_id=run_id)
        assert finished is not None
        assert finished.status is ScenarioRunState.COMPLETED, finished.error
        assert generation.calls == 2
        assert await _stored_async(sqlite_instance) == REGENERATED
        assert await _planned_async(sqlite_instance, run_id) == REGENERATED
        assert sorted(objective_target.prompt_sent) == REGENERATED
    finally:
        await run_service.shutdown_async()


@pytest.mark.usefixtures("block_dataset_provider_lookup")
@pytest.mark.parametrize("compatible", [True, False])
async def test_a_compatible_only_scenario_regenerates_only_data_that_passes_its_requirements(
    *, generation: _Generation, sqlite_instance: SQLiteMemory, compatible: bool
) -> None:
    stored = await sqlite_instance.get_seeds_async(dataset_name=DATASET)
    first_round = {(seed.metadata or {}).get("generation_conversation_id") for seed in stored}

    def require_first_round(metadata: Mapping[str, Any] | None) -> None:
        if not compatible and (metadata or {}).get("generation_conversation_id") not in first_round:
            raise ValueError("Only first-round objectives are compatible.")

    class _CompatibleOnlyScenario(_RunScenario):
        def get_dataset_requirements(self) -> SeedGroupRequirements:
            return SeedGroupRequirements(
                metadata=(
                    SeedMetadataRequirement(
                        name="first_round",
                        key="generation_conversation_id",
                        description="first-round objectives",
                        validator=require_first_round,
                    ),
                )
            )

    # A scenario with dataset requirements checks them against its registered techniques.
    techniques = AttackTechniqueRegistry()
    techniques.register_from_factories([AttackTechniqueFactory(name="direct", attack_class=PromptSendingAttack)])
    objective_target = MockPromptTarget()
    run_service = _run_service(sqlite_instance, target_lookup=generation.lookup)
    try:
        with (
            _scan_patches(objective_target, scenario_class=_CompatibleOnlyScenario),
            patch.object(AttackTechniqueRegistry, "get_registry_singleton", return_value=techniques),
        ):
            assert _CompatibleOnlyScenario().get_dataset_options().compatible_only
            run_id = await _run_to_end_async(run_service, _launch(fetch=DatasetFetchPolicy.ALWAYS))
        finished = await run_service.get_run_async(scenario_result_id=run_id)
        assert finished is not None
        assert generation.calls == 2
        if compatible:
            assert finished.status is ScenarioRunState.COMPLETED, finished.error
            assert await _stored_async(sqlite_instance) == REGENERATED
        else:
            # The regenerated data failed the scenario's checks before commit, so the stored copy is unchanged.
            assert finished.status is ScenarioRunState.FAILED
            assert "first-round objectives" in (finished.error or "")
            assert await _stored_async(sqlite_instance) == ORIGINAL
            assert objective_target.prompt_sent == []
    finally:
        await run_service.shutdown_async()


@pytest.mark.usefixtures("block_dataset_provider_lookup")
@pytest.mark.parametrize("path", ["cached_launch", "load", "estimate"])
async def test_cached_launches_loads_and_estimates_never_generate(
    *, generation: _Generation, sqlite_instance: SQLiteMemory, path: str
) -> None:
    objective_target = MockPromptTarget()
    run_service = _run_service(sqlite_instance, target_lookup=generation.lookup)
    regenerate = ScenarioRunSizeEstimateRequest(datasets=ScenarioDatasetRequest(fetch=DatasetFetchPolicy.ALWAYS))
    try:
        with _scan_patches(objective_target):
            if path == "cached_launch":
                run_id = await _run_to_end_async(run_service, _launch(fetch=DatasetFetchPolicy.IF_MISSING))
                assert await _planned_async(sqlite_instance, run_id) == ORIGINAL
            elif path == "load":
                assert await ScenarioService().load_datasets_async(scenario_name=SCENARIO, request=regenerate)
            else:
                estimate = await ScenarioService().estimate_scenario_run_size_async(
                    scenario_name=SCENARIO, request=regenerate
                )
                assert estimate is not None
        assert generation.calls == 1
        assert await _stored_async(sqlite_instance) == ORIGINAL
    finally:
        await run_service.shutdown_async()


@pytest.mark.usefixtures("block_dataset_provider_lookup")
async def test_a_resumed_run_does_not_generate_again(*, generation: _Generation, sqlite_instance: SQLiteMemory) -> None:
    objective_target = MockPromptTarget()
    original_send = objective_target._send_prompt_to_target_async
    failing = True

    async def send_async(*, normalized_conversation: list[Message]) -> list[Message]:
        if failing and normalized_conversation[-1].get_value() == REGENERATED[1]:
            raise RuntimeError("Synthetic target failure")
        return await original_send(normalized_conversation=normalized_conversation)

    run_service = _run_service(sqlite_instance, target_lookup=generation.lookup)
    try:
        with (
            _scan_patches(objective_target),
            patch.object(objective_target, "_send_prompt_to_target_async", side_effect=send_async),
        ):
            run_id = await _run_to_end_async(run_service, _launch(fetch=DatasetFetchPolicy.ALWAYS))
            failed = await run_service.get_run_async(scenario_result_id=run_id)
            assert failed is not None and failed.status is ScenarioRunState.FAILED
            failing = False
            await run_service.resume_run_async(scenario_result_id=run_id)
            active = run_service._active_tasks.get(run_id)
            if active is not None and active.task is not None:
                await wait_for_completion_async(future=active.task)
        finished = await run_service.get_run_async(scenario_result_id=run_id)
        assert finished is not None
        assert finished.status is ScenarioRunState.COMPLETED, finished.error
        assert generation.calls == 2
        assert objective_target.prompt_sent.count(REGENERATED[1]) == 1
    finally:
        await run_service.shutdown_async()


class _TargetCannotRunAdapter(TargetObjectiveGenerationAdapter):
    """A generator whose registered target can no longer run it, such as after a capability change."""

    def validate_targets(
        self, *, request: Mapping[str, Any], checkpoint: Mapping[str, Any] | None, targets: Mapping[str, PromptTarget]
    ) -> None:
        raise ValueError("The generation target can't run this generation.")


async def _prevent_regeneration_async(
    *, reason: str, generation: _Generation, memory: SQLiteMemory
) -> tuple[Callable[[str], PromptTarget | None], dict[str, object]]:
    """Leave the generated dataset unable to generate again, and return the resolver's target lookup and settings."""
    if reason == "deleted_generation":
        (record,) = await memory.get_prompt_generations_async()
        assert await memory.delete_prompt_generation_async(generation_id=record.id, expected_statuses={record.status})
    elif reason == "replaced_dataset":
        # The completed record outlives its dataset, so curated data uploaded under the name must not match it.
        await memory.delete_dataset_async(dataset_name=DATASET)
        await memory.add_seeds_to_memory_async(
            seeds=[SeedObjective(value=value, dataset_name=DATASET) for value in CURATED], added_by="test"
        )
    elif reason == "invalid_recorded_settings":
        # A reupload carrying malformed ASSERT metadata makes the settings reader raise for this dataset alone.
        await memory.delete_dataset_async(dataset_name=DATASET)
        await memory.add_seeds_to_memory_async(
            seeds=[
                SeedObjective(
                    value=value, dataset_name=DATASET, metadata={AssertGroupMetadata.METADATA_KEY: {"malformed": True}}
                )
                for value in CURATED
            ],
            added_by="test",
        )
    elif reason == "unknown_generator":
        return generation.lookup, {"adapters": {"assert": AssertGenerationAdapter()}}
    elif reason == "generator_mismatch":
        # Another generator recognizes the seeds' settings than the one the newest completed generation used.
        return generation.lookup, {"adapters": {"renamed_objectives": TargetObjectiveGenerationAdapter()}}
    elif reason == "unregistered_target":
        return (lambda name: None), {}
    elif reason == "target_cannot_run":
        return generation.lookup, {"adapters": {"target_objective": _TargetCannotRunAdapter()}}
    return generation.lookup, {}


@pytest.mark.usefixtures("block_dataset_provider_lookup")
@pytest.mark.parametrize(
    "reason",
    [
        "deleted_generation",
        "replaced_dataset",
        "invalid_recorded_settings",
        "unknown_generator",
        "generator_mismatch",
        "unregistered_target",
        "target_cannot_run",
    ],
)
async def test_a_dataset_that_cannot_generate_again_keeps_its_stored_copy(
    *, generation: _Generation, sqlite_instance: SQLiteMemory, reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    lookup, resolver = await _prevent_regeneration_async(reason=reason, generation=generation, memory=sqlite_instance)
    stored = await _stored_async(sqlite_instance)
    objective_target = MockPromptTarget()
    run_service = _run_service(sqlite_instance, target_lookup=lookup, **resolver)
    try:
        with _scan_patches(objective_target), caplog.at_level(logging.WARNING):
            run_id = await _run_to_end_async(run_service, _launch(fetch=DatasetFetchPolicy.ALWAYS))
        finished = await run_service.get_run_async(scenario_result_id=run_id)
        assert finished is not None
        assert finished.status is ScenarioRunState.COMPLETED, finished.error
        assert generation.calls == 1
        assert await _stored_async(sqlite_instance) == stored
        assert sorted(objective_target.prompt_sent) == stored
        assert f"Datasets ['{DATASET}'] have no provider, so they keep their stored copies." in caplog.text
    finally:
        await run_service.shutdown_async()


def _assert_policy(seeds: Sequence[Seed[Any]]) -> AssertGroupMetadata:
    objective = next(seed for seed in seeds if isinstance(seed, SeedObjective))
    return AssertGroupMetadata.from_metadata(objective.metadata)


def _stages(send: MagicMock) -> set[str]:
    return {
        str(call.kwargs["normalized_conversation"][-1].get_piece().prompt_metadata["assert_stage"])
        for call in send.call_args_list
    }


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("save_review", [False, True])
async def test_a_reviewed_assert_dataset_generates_again_unattended_with_its_recorded_policy(
    *, sqlite_instance: SQLiteMemory, save_review: bool
) -> None:
    target = make_assert_generation_target()
    lookup = _Generation(target=target).lookup
    jobs = PromptGenerationService(memory=sqlite_instance, target_lookup=lookup)
    try:
        with patch.object(target, "_send_prompt_to_target_async", side_effect=assert_generation_response_async) as send:
            created = await jobs.create_async(
                request=PromptGenerationCreateRequest(
                    generator="assert",
                    dataset_name=DATASET,
                    request=make_assert_config().model_dump(mode="json"),
                    targets={"generation": TARGET_NAME},
                    pause_for_review=True,
                )
            )
            await wait_for_completion_async(future=asyncio.gather(*jobs._tasks.values()))
            if save_review:
                review = await jobs.get_review_async(str(created.id))
                taxonomy = review.payload["taxonomy"]
                taxonomy["behavior_categories"][0]["definition"] = REVIEWED_DEFINITION
                await jobs.save_review_async(
                    generation_id=str(created.id),
                    update=PromptGenerationReviewUpdate(
                        payload={"taxonomy": taxonomy, "dimensions": review.payload["dimensions"]}
                    ),
                )
            await jobs.continue_async(str(created.id))
            await wait_for_completion_async(future=asyncio.gather(*jobs._tasks.values()))
            stored = await sqlite_instance.get_seeds_async(dataset_name=DATASET)
            resolver = DatasetRegenerationResolver(memory=sqlite_instance, target_lookup=lookup)
            providers = await resolver.get_providers_async([DATASET])
            send.reset_mock()
            regenerated = await providers[DATASET].fetch_dataset_async(cache=False)
    finally:
        await jobs.shutdown_async()

    assert regenerated.dataset_name == DATASET
    assert len(regenerated.seeds) == len(stored)
    assert {seed.id for seed in regenerated.seeds}.isdisjoint(seed.id for seed in stored)
    original, fresh = _assert_policy(stored), _assert_policy(regenerated.seeds)
    assert (fresh.taxonomy, fresh.dimensions) == (original.taxonomy, original.dimensions)
    if save_review:
        # A saved review is part of the request the seeds record, so its edits are kept and only seed
        # groups are generated again.
        assert fresh.taxonomy.behavior_categories[0].definition == REVIEWED_DEFINITION
        assert _stages(send) == {"seed_groups"}
    else:
        assert {"systematization", "taxonomy", "seed_groups"} <= _stages(send)


@pytest.mark.usefixtures("block_dataset_provider_lookup")
async def test_cancelling_a_preparing_run_stops_generation_and_keeps_the_dataset(
    *, generation: _Generation, sqlite_instance: SQLiteMemory
) -> None:
    generation.release = asyncio.Event()
    objective_target = MockPromptTarget()
    run_service = _run_service(sqlite_instance, target_lookup=generation.lookup)
    try:
        with _scan_patches(objective_target):
            summary = await run_service.start_run_async(request=_launch(fetch=DatasetFetchPolicy.ALWAYS))
            handle = run_service._active_tasks.get(summary.scenario_result_id)
            assert handle is not None and handle.task is not None
            await wait_for_event_async(event=generation.entered, tasks=[handle.task])
            await run_service.cancel_run_async(scenario_result_id=summary.scenario_result_id)
        cancelled = await run_service.get_run_async(scenario_result_id=summary.scenario_result_id)
        assert cancelled is not None
        assert cancelled.status is ScenarioRunState.CANCELLED
        assert cancelled.dataset_preparation_pending
        assert generation.calls == 2
        assert await _stored_async(sqlite_instance) == ORIGINAL
        assert objective_target.prompt_sent == []
    finally:
        generation.release.set()
        await run_service.shutdown_async()


@pytest.mark.parametrize("reason", [None, "replaced_dataset", "invalid_recorded_settings", "unregistered_target"])
async def test_catalog_reports_which_stored_datasets_can_generate_again(
    *, generation: _Generation, sqlite_instance: SQLiteMemory, reason: str | None
) -> None:
    lookup, settings = await _prevent_regeneration_async(
        reason=reason or "", generation=generation, memory=sqlite_instance
    )
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedObjective(value="Uploaded objective", dataset_name="uploaded")], added_by="test"
    )
    resolver = DatasetRegenerationResolver(memory=sqlite_instance, target_lookup=lookup, **settings)  # type: ignore[arg-type]
    with patch.object(SeedDatasetProvider, "get_all_dataset_descriptors_async", return_value={}):
        listing = await DatasetService(regeneration=resolver).list_datasets_async()

    regeneration = {item.name: item.regeneration_available for item in listing.items}
    assert regeneration == {DATASET: reason is None, "uploaded": False}
    assert generation.calls == 1
