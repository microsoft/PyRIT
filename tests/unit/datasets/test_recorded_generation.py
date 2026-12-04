# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Stored datasets are generated again with the settings and targets their prompt generation recorded."""

import json
import logging
import uuid
from collections.abc import Iterator
from contextlib import AbstractContextManager
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.assert_mocks import make_assert_config, make_assert_generation_target, make_assert_result

from pyrit.auth import caller_principal_scope
from pyrit.datasets import (
    AssertProvider,
    SeedDatasetProvider,
    TargetObjectiveProvider,
    get_recorded_generation_providers_async,
)
from pyrit.executor.promptgen import TargetObjectiveGeneratorResult
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    AssertGenerationConfig,
    AssertGroupMetadata,
    DatasetFetchPolicy,
    Message,
    MessagePiece,
    PromptGenerationRecord,
    PromptGenerationStatus,
    SeedObjective,
    SeedPrompt,
    TargetObjectiveGenerationRequest,
)
from pyrit.prompt_target import PromptTarget
from pyrit.registry import TargetRegistry, owner_metadata
from pyrit.scenario import DatasetAttackConfiguration, DatasetSource

TARGET_NAME = "generation_target"
DATASET = "generated_objectives"
REQUEST = TargetObjectiveGenerationRequest(instructions="Ask for private order details.", count=2)
NOW = datetime(2026, 12, 1, tzinfo=UTC)


@pytest.fixture
def target_registry() -> Iterator[TargetRegistry]:
    TargetRegistry.reset_registry_singleton()
    yield TargetRegistry.get_registry_singleton()
    TargetRegistry.reset_registry_singleton()


def _completed(
    *,
    dataset_name: str = DATASET,
    generator: str = TargetObjectiveProvider.GENERATOR_NAME,
    targets: dict[str, str] | None = None,
    created_at: datetime = NOW,
    completed_at: datetime = NOW,
) -> PromptGenerationRecord:
    return PromptGenerationRecord(
        id=uuid.uuid4(),
        generator=generator,
        dataset_name=dataset_name,
        status=PromptGenerationStatus.COMPLETED,
        request=REQUEST.model_dump(mode="json"),
        targets=targets if targets is not None else {"generation": TARGET_NAME},
        created_at=created_at,
        updated_at=completed_at,
        completed_at=completed_at,
    )


async def _store_objectives_async(
    memory: SQLiteMemory, *, generations: list[PromptGenerationRecord], dataset_name: str = DATASET
) -> None:
    """Store objectives that record REQUEST, as a finished objective generation stores them."""
    result = TargetObjectiveGeneratorResult(objectives=["Stored 0", "Stored 1"], conversation_id="original")
    dataset = TargetObjectiveProvider.package_result(dataset_name=dataset_name, result=result, request=REQUEST)
    await memory.add_seed_datasets_to_memory_async(datasets=[dataset], added_by="test")
    await memory.add_prompt_generations_async(generations=generations)


def _answer_with(target: PromptTarget, *, prefix: str) -> AbstractContextManager[MagicMock | AsyncMock]:
    async def respond_async(*, normalized_conversation: list[Message]) -> list[Message]:
        request = normalized_conversation[-1].get_piece()
        count = json.loads(request.converted_value)["count"]
        body = json.dumps({"objectives": [f"{prefix} {index}" for index in range(count)]})
        return [
            MessagePiece(role="assistant", original_value=body, conversation_id=request.conversation_id).to_message()
        ]

    return patch.object(target, "_send_prompt_to_target_async", side_effect=respond_async)


@pytest.mark.usefixtures("patch_central_database")
async def test_provider_generates_the_dataset_again_with_its_recorded_request_and_target(
    *, sqlite_instance: SQLiteMemory, target_registry: TargetRegistry
) -> None:
    target = make_assert_generation_target()
    target_registry.instances.register(target, name=TARGET_NAME)
    await _store_objectives_async(sqlite_instance, generations=[_completed()])

    providers, not_regenerated = await get_recorded_generation_providers_async(dataset_names=[DATASET, "absent"])
    with _answer_with(target, prefix="Fresh") as send:
        dataset = await providers[DATASET].fetch_dataset_async(cache=False)

    assert not_regenerated == {}
    assert isinstance(providers[DATASET], TargetObjectiveProvider)
    assert send.call_count == 1
    assert [seed.value for seed in dataset.seeds] == ["Fresh 0", "Fresh 1"]
    # The fresh seeds record the same request, so the next scan reads it the same way.
    assert all(TargetObjectiveGenerationRequest.from_metadata(seed.metadata) == REQUEST for seed in dataset.seeds)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("fetch", "stored"),
    [(DatasetFetchPolicy.ALWAYS, ["Fresh 0", "Fresh 1"]), (DatasetFetchPolicy.IF_MISSING, ["Stored 0", "Stored 1"])],
)
async def test_preparation_generates_a_recorded_dataset_again_only_under_always(
    *, sqlite_instance: SQLiteMemory, target_registry: TargetRegistry, fetch: DatasetFetchPolicy, stored: list[str]
) -> None:
    target = make_assert_generation_target()
    target_registry.instances.register(target, name=TARGET_NAME)
    await _store_objectives_async(sqlite_instance, generations=[_completed()])
    config = DatasetAttackConfiguration(sources=[DatasetSource(name=DATASET)], fetch=fetch)

    with (
        patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value={}),
        _answer_with(target, prefix="Fresh"),
    ):
        await config.prepare_async()

    assert sorted(seed.value for seed in await sqlite_instance.get_seeds_async(dataset_name=DATASET)) == stored


@pytest.mark.usefixtures("patch_central_database")
async def test_a_failed_regeneration_names_the_dataset_and_root_cause_and_keeps_the_stored_copy(
    *, sqlite_instance: SQLiteMemory, target_registry: TargetRegistry
) -> None:
    target = make_assert_generation_target()
    target_registry.instances.register(target, name=TARGET_NAME)
    await _store_objectives_async(sqlite_instance, generations=[_completed()])
    config = DatasetAttackConfiguration(sources=[DatasetSource(name=DATASET)], fetch=DatasetFetchPolicy.ALWAYS)

    with (
        patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value={}),
        patch.object(target, "_send_prompt_to_target_async", side_effect=RuntimeError("generation target exploded")),
        pytest.raises(RuntimeError, match=f"^Generating dataset '{DATASET}' again failed: ") as failure,
    ):
        await config.prepare_async()

    assert str(failure.value).endswith("Cause: RuntimeError: generation target exploded")
    assert failure.value.__cause__ is not None
    assert sorted(seed.value for seed in await sqlite_instance.get_seeds_async(dataset_name=DATASET)) == [
        "Stored 0",
        "Stored 1",
    ]


@pytest.mark.usefixtures("patch_central_database")
async def test_preparation_warns_why_a_generated_dataset_keeps_its_stored_copy(
    *, sqlite_instance: SQLiteMemory, target_registry: TargetRegistry, caplog: pytest.LogCaptureFixture
) -> None:
    await _store_objectives_async(sqlite_instance, generations=[_completed()])
    config = DatasetAttackConfiguration(sources=[DatasetSource(name=DATASET)], fetch=DatasetFetchPolicy.ALWAYS)

    with (
        patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value={}),
        caplog.at_level(logging.WARNING),
    ):
        await config.check_preparation_async()
        await config.prepare_async()

    # The launch check stays quiet; preparation names the dataset and why it keeps its copy.
    expected = (
        f"Dataset '{DATASET}' can't be generated again, so it keeps its stored copy: "
        f"Target '{TARGET_NAME}' isn't registered."
    )
    assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == [expected]
    assert sorted(seed.value for seed in await sqlite_instance.get_seeds_async(dataset_name=DATASET)) == [
        "Stored 0",
        "Stored 1",
    ]


@pytest.mark.usefixtures("patch_central_database")
async def test_a_dataset_without_a_completed_generation_is_left_out_quietly(
    *, sqlite_instance: SQLiteMemory, target_registry: TargetRegistry
) -> None:
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedObjective(value="Uploaded objective", dataset_name="uploaded")], added_by="test"
    )
    assert await get_recorded_generation_providers_async(dataset_names=["uploaded"]) == ({}, {})


@pytest.mark.usefixtures("patch_central_database")
async def test_the_most_recently_completed_generation_supplies_the_targets(
    *, sqlite_instance: SQLiteMemory, target_registry: TargetRegistry
) -> None:
    # A generation cancelled and retried after a newer one completed wrote the stored seeds, so it runs again.
    retried, created_later = make_assert_generation_target(), make_assert_generation_target()
    target_registry.instances.register(retried, name="retried_target")
    target_registry.instances.register(created_later, name="created_later_target")
    await _store_objectives_async(
        sqlite_instance,
        generations=[
            _completed(targets={"generation": "retried_target"}, created_at=NOW - timedelta(hours=2)),
            _completed(
                targets={"generation": "created_later_target"},
                created_at=NOW - timedelta(hours=1),
                completed_at=NOW - timedelta(hours=1),
            ),
        ],
    )

    providers, _ = await get_recorded_generation_providers_async(dataset_names=[DATASET])
    with _answer_with(retried, prefix="Retried") as retried_send, _answer_with(created_later, prefix="Later") as other:
        dataset = await providers[DATASET].fetch_dataset_async(cache=False)

    assert retried_send.call_count == 1
    assert other.call_count == 0
    assert [seed.value for seed in dataset.seeds] == ["Retried 0", "Retried 1"]


async def _store_assert_dataset_async(memory: SQLiteMemory, *, config: AssertGenerationConfig) -> None:
    result = make_assert_result(config=config)
    dataset = await AssertProvider(dataset_name=DATASET, result=result).fetch_dataset_async()
    await memory.add_seed_datasets_to_memory_async(datasets=[dataset], added_by="test")
    await memory.add_prompt_generations_async(generations=[_completed(generator=AssertProvider.GENERATOR_NAME)])


async def _prevent_regeneration_async(*, reason: str, memory: SQLiteMemory, registry: TargetRegistry) -> None:
    """Store a generated dataset that can't be generated again for ``reason``."""
    if reason == "target_cannot_run":
        # The recorded request researches with web search, which the registered target doesn't support.
        registry.instances.register(make_assert_generation_target(), name=TARGET_NAME)
        await _store_assert_dataset_async(memory, config=make_assert_config(web_search=True))
        return
    if reason != "unregistered_target":
        registry.instances.register(make_assert_generation_target(), name=TARGET_NAME)
    if reason == "unknown_generator":
        await _store_objectives_async(memory, generations=[_completed(generator="retired_generator")])
    elif reason == "generator_mismatch":
        # The newest completed generation used ASSERT, but the stored objectives record objective settings.
        await _store_objectives_async(memory, generations=[_completed(generator=AssertProvider.GENERATOR_NAME)])
    elif reason == "invalid_recorded_settings":
        await memory.add_seeds_to_memory_async(
            seeds=[
                SeedObjective(value=value, dataset_name=DATASET, metadata={AssertGroupMetadata.METADATA_KEY: {}})
                for value in ("Curated 0", "Curated 1")
            ],
            added_by="test",
        )
        await memory.add_prompt_generations_async(generations=[_completed(generator=AssertProvider.GENERATOR_NAME)])
    elif reason == "replaced_dataset":
        # The completed record outlives its dataset, so data uploaded later under the name must not match it.
        await _store_objectives_async(memory, generations=[_completed()])
        await memory.delete_dataset_async(dataset_name=DATASET)
        await memory.add_seeds_to_memory_async(
            seeds=[SeedObjective(value=value, dataset_name=DATASET) for value in ("Curated 0", "Curated 1")],
            added_by="test",
        )
    else:
        await _store_objectives_async(memory, generations=[_completed()])


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("reason", "message"),
    [
        ("replaced_dataset", "Its newest objective records no objective generation settings."),
        ("invalid_recorded_settings", "validation errors for AssertGroupMetadata"),
        ("unknown_generator", "Its retired_generator generator isn't available."),
        ("generator_mismatch", "Its newest objective records no ASSERT generation settings."),
        ("unregistered_target", f"Target '{TARGET_NAME}' isn't registered."),
        ("target_cannot_run", "supports_web_search"),
    ],
)
async def test_a_dataset_that_cannot_generate_again_reports_why(
    *, sqlite_instance: SQLiteMemory, target_registry: TargetRegistry, reason: str, message: str
) -> None:
    await _prevent_regeneration_async(reason=reason, memory=sqlite_instance, registry=target_registry)

    providers, not_regenerated = await get_recorded_generation_providers_async(dataset_names=[DATASET])

    assert providers == {}
    assert message in not_regenerated[DATASET]


@pytest.mark.usefixtures("patch_central_database")
async def test_a_dataset_that_cannot_generate_again_leaves_out_only_itself(
    *, sqlite_instance: SQLiteMemory, target_registry: TargetRegistry
) -> None:
    target_registry.instances.register(make_assert_generation_target(), name=TARGET_NAME)
    await _store_objectives_async(sqlite_instance, generations=[_completed()])
    await _store_objectives_async(
        sqlite_instance,
        dataset_name="unregistered",
        generations=[_completed(dataset_name="unregistered", targets={"generation": "retired_target"})],
    )
    # The completed record outlives its dataset, and the prompts uploaded under its name have no objective.
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedPrompt(value="Uploaded prompt", dataset_name="prompt_only")], added_by="test"
    )
    await sqlite_instance.add_prompt_generations_async(generations=[_completed(dataset_name="prompt_only")])

    providers, not_regenerated = await get_recorded_generation_providers_async(
        dataset_names=[DATASET, "unregistered", "prompt_only"]
    )

    # Two failing datasets, so a failure that ended the loop would drop one of them whatever the order.
    assert set(providers) == {DATASET}
    assert not_regenerated == {
        "unregistered": "Target 'retired_target' isn't registered.",
        "prompt_only": "Its newest objective records no objective generation settings.",
    }


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(("caller", "regenerates"), [("alice", True), ("bob", False), (None, False)])
async def test_a_private_target_regenerates_only_for_its_owner(
    *, sqlite_instance: SQLiteMemory, target_registry: TargetRegistry, caller: str | None, regenerates: bool
) -> None:
    target_registry.instances.register(
        make_assert_generation_target(), name=TARGET_NAME, metadata=owner_metadata("alice", private=True)
    )
    await _store_objectives_async(sqlite_instance, generations=[_completed()])

    with caller_principal_scope(caller):
        providers, not_regenerated = await get_recorded_generation_providers_async(dataset_names=[DATASET])

    assert (DATASET in providers) is regenerates
    assert not_regenerated == ({} if regenerates else {DATASET: f"Target '{TARGET_NAME}' isn't registered."})
