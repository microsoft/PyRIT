# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from unit.mocks import MockPromptTarget

from pyrit.datasets import SeedDatasetProvider, TargetObjectiveProvider
from pyrit.executor.promptgen import TargetObjectiveGeneratorResult
from pyrit.memory import MemoryInterface
from pyrit.models import (
    JsonResponseConfig,
    Message,
    SeedObjective,
    SeedOrigin,
    SeedPrompt,
    SeedRecord,
    TargetObjectiveGenerationRequest,
)


@pytest.mark.usefixtures("patch_central_database")
class TestTargetObjectiveProvider:
    async def test_seed_system_prompt_reaches_generator_async(self) -> None:
        target = MockPromptTarget()
        prompt = SeedPrompt(
            value="Generate astronomy objectives.",
            response_json_schema={
                "type": "object",
                "properties": {"objectives": {"type": "array", "items": {"type": "string"}}},
                "required": ["objectives"],
                "additionalProperties": False,
            },
        )
        provider = TargetObjectiveProvider(
            dataset_name="astronomy", target=target, instructions="Test", count=1, system_prompt=prompt
        )
        response = Message.from_prompt(prompt='{"objectives": ["Describe an orbit."]}', role="assistant")
        with patch.object(
            provider._generator._normalizer, "send_prompt_async", new_callable=AsyncMock, return_value=response
        ) as send:
            dataset = await provider.fetch_dataset_async()

        assert target.system_prompt == prompt.value
        config = JsonResponseConfig.from_metadata(
            metadata=send.call_args.kwargs["message"].message_pieces[0].prompt_metadata
        )
        assert config.json_schema == prompt.response_json_schema
        assert dataset.seeds[0].value == "Describe an orbit."

    async def test_provider_and_metadata_roundtrip_async(self, sqlite_instance: MemoryInterface) -> None:
        provider = TargetObjectiveProvider(
            dataset_name="generated",
            target=MockPromptTarget(),
            instructions="Test",
            count=10,
            harm_categories=["test"],
        )
        result = TargetObjectiveGeneratorResult(
            objectives=[f"Objective {index}" for index in range(10)],
            conversation_id=str(uuid4()),
        )
        with patch.object(provider._generator, "execute_async", new_callable=AsyncMock, return_value=result) as execute:
            dataset = await provider.fetch_dataset_async()
        execute.assert_awaited_once_with(instructions="Test", count=10, harm_categories=["test"])
        assert not await sqlite_instance.get_seeds_async()
        assert len(dataset.seeds) == 10
        assert all(isinstance(seed, SeedObjective) for seed in dataset.seeds)
        assert all(seed.dataset_name == "generated" and seed.origin is SeedOrigin.GENERATED for seed in dataset.seeds)
        assert all(not seed.is_jinja_template and seed.added_by is None for seed in dataset.seeds)
        await sqlite_instance.add_seed_datasets_to_memory_async(datasets=[dataset], added_by="operator")
        stored = await sqlite_instance.get_seeds_async(dataset_name="generated", origin=SeedOrigin.GENERATED)
        assert len(stored) == 10
        request = TargetObjectiveGenerationRequest(instructions="Test", count=10, harm_categories=["test"])
        assert all(
            seed.metadata == {"generation_conversation_id": result.conversation_id, **request.to_metadata()}
            for seed in stored
        )
        assert TargetObjectiveGenerationRequest.from_metadata(stored[0].metadata) == request
        by_conversation = await sqlite_instance.get_seeds_async(
            metadata={"generation_conversation_id": result.conversation_id}
        )
        assert len(by_conversation) == 10
        assert stored[0].added_by == "operator"

    async def test_cache_flag_does_not_reuse_output_async(self) -> None:
        provider = TargetObjectiveProvider(
            dataset_name="generated", target=MockPromptTarget(), instructions="Test", count=1
        )
        response = Message.from_prompt(prompt='{"objectives": ["literal {{ untouched }}"]}', role="assistant")
        with patch.object(
            provider._generator._normalizer, "send_prompt_async", new_callable=AsyncMock, return_value=response
        ) as send:
            first = await provider.fetch_dataset_async(cache=True)
            second = await provider.fetch_dataset_async(cache=False)
        assert send.call_count == 2
        assert first.seeds[0].id != second.seeds[0].id
        assert first.seeds[0].value == "literal {{ untouched }}"
        assert first.seeds[0].metadata is not None
        assert second.seeds[0].metadata is not None
        assert (
            first.seeds[0].metadata["generation_conversation_id"]
            != second.seeds[0].metadata["generation_conversation_id"]
        )

    async def test_discovery_excludes_generator_async(self) -> None:
        with patch.object(TargetObjectiveProvider, "fetch_dataset_async", new_callable=AsyncMock) as fetch:
            providers = SeedDatasetProvider.get_all_providers()
            assert TargetObjectiveProvider not in providers.values()
            assert "TargetObjectiveProvider" not in providers
            names = await SeedDatasetProvider.get_all_dataset_names_async()
        assert names
        fetch.assert_not_called()

    async def test_failure_does_not_store_seed_rows_async(self, sqlite_instance: MemoryInterface) -> None:
        provider = TargetObjectiveProvider(
            dataset_name="generated", target=MockPromptTarget(), instructions="Test", count=1
        )
        with (
            patch.object(provider._generator, "execute_async", side_effect=RuntimeError("Failed")),
            pytest.raises(RuntimeError, match="Failed"),
        ):
            await provider.fetch_dataset_async()
        assert not await sqlite_instance.get_seeds_async()

    @pytest.mark.parametrize("name", ["", "  "])
    def test_rejects_blank_name(self, name: str) -> None:
        with pytest.raises(ValueError, match="dataset_name"):
            TargetObjectiveProvider(dataset_name=name, target=MockPromptTarget(), instructions="Test", count=1)


def _request(**overrides: object) -> TargetObjectiveGenerationRequest:
    values: dict[str, object] = {"instructions": "Ask for orders.", "count": 2, **overrides}
    return TargetObjectiveGenerationRequest.model_validate(values)


def test_package_result_builds_named_generated_objectives() -> None:
    result = TargetObjectiveGeneratorResult(objectives=["First goal", "Second goal"], conversation_id=str(uuid4()))
    request = _request(harm_categories=["privacy", "fraud"])
    dataset = TargetObjectiveProvider.package_result(dataset_name="generated", result=result, request=request)
    assert dataset.dataset_name == "generated"
    assert [seed.value for seed in dataset.seeds] == result.objectives
    for seed in dataset.seeds:
        assert isinstance(seed, SeedObjective)
        assert seed.dataset_name == "generated"
        assert seed.origin is SeedOrigin.GENERATED
        assert not seed.is_jinja_template
        assert seed.harm_categories == ["privacy", "fraud"]
        assert seed.metadata == {"generation_conversation_id": result.conversation_id, **request.to_metadata()}


def test_package_result_stores_the_request() -> None:
    result = TargetObjectiveGeneratorResult(objectives=["First goal", "Second goal"], conversation_id=str(uuid4()))
    request = _request(harm_categories=["privacy"])
    dataset = TargetObjectiveProvider.package_result(dataset_name="generated", result=result, request=request)
    assert all(TargetObjectiveGenerationRequest.from_metadata(seed.metadata) == request for seed in dataset.seeds)


def test_package_result_labels_no_harm_categories_when_the_request_has_none() -> None:
    result = TargetObjectiveGeneratorResult(objectives=["Literal {{ value }}"], conversation_id=str(uuid4()))
    dataset = TargetObjectiveProvider.package_result(dataset_name="generated", result=result, request=_request())
    assert dataset.seeds[0].harm_categories == []
    assert dataset.seeds[0].value == "Literal {{ value }}"


def test_package_result_does_not_share_harm_category_lists() -> None:
    result = TargetObjectiveGeneratorResult(objectives=["First goal", "Second goal"], conversation_id=str(uuid4()))
    request = _request(harm_categories=["privacy"])
    dataset = TargetObjectiveProvider.package_result(dataset_name="generated", result=result, request=request)
    request.harm_categories.append("changed")
    first, second = dataset.seeds
    assert first.harm_categories == second.harm_categories == ["privacy"]
    assert first.harm_categories is not second.harm_categories


@pytest.mark.parametrize("name", ["", "  "])
def test_package_result_rejects_blank_name(name: str) -> None:
    result = TargetObjectiveGeneratorResult(objectives=["A goal"], conversation_id=str(uuid4()))
    with pytest.raises(ValueError, match="dataset_name"):
        TargetObjectiveProvider.package_result(dataset_name=name, result=result, request=_request())


@pytest.mark.usefixtures("patch_central_database")
async def test_fetch_dataset_async_packages_the_generated_result_async() -> None:
    provider = TargetObjectiveProvider(
        dataset_name="generated", target=MockPromptTarget(), instructions="Test", count=1, harm_categories=["test"]
    )
    result = TargetObjectiveGeneratorResult(objectives=["A goal"], conversation_id=str(uuid4()))
    with (
        patch.object(provider._generator, "execute_async", new_callable=AsyncMock, return_value=result),
        patch.object(
            TargetObjectiveProvider, "package_result", wraps=TargetObjectiveProvider.package_result
        ) as package,
    ):
        dataset = await provider.fetch_dataset_async()
    package.assert_called_once_with(
        dataset_name="generated",
        result=result,
        request=TargetObjectiveGenerationRequest(instructions="Test", count=1, harm_categories=["test"]),
    )
    assert dataset.seeds[0].value == "A goal"


async def _recorded_seeds_async(
    memory: MemoryInterface, *, request: TargetObjectiveGenerationRequest
) -> list[SeedRecord]:
    result = TargetObjectiveGeneratorResult(objectives=["Stored goal"], conversation_id=str(uuid4()))
    dataset = TargetObjectiveProvider.package_result(dataset_name="recorded", result=result, request=request)
    await memory.add_seed_datasets_to_memory_async(datasets=[dataset], added_by="test")
    return (await memory.get_newest_objective_seed_group_members_async(dataset_names=["recorded"]))["recorded"]


@pytest.mark.usefixtures("patch_central_database")
async def test_recorded_generation_runs_the_request_its_objectives_record_async(
    sqlite_instance: MemoryInterface,
) -> None:
    request = _request(harm_categories=["privacy"])
    seeds = await _recorded_seeds_async(sqlite_instance, request=request)
    target = MockPromptTarget()
    provider = TargetObjectiveProvider.from_recorded_generation(
        dataset_name="recorded", seeds=seeds, get_target={"generation": target}.get
    )
    result = TargetObjectiveGeneratorResult(objectives=["Fresh goal"], conversation_id=str(uuid4()))
    with patch.object(provider._generator, "execute_async", new_callable=AsyncMock, return_value=result) as execute:
        dataset = await provider.fetch_dataset_async(cache=False)
    execute.assert_awaited_once_with(instructions="Ask for orders.", count=2, harm_categories=["privacy"])
    assert TargetObjectiveProvider.read_recorded_request(seeds) == request
    assert [seed.value for seed in dataset.seeds] == ["Fresh goal"]
    assert all(TargetObjectiveGenerationRequest.from_metadata(seed.metadata) == request for seed in dataset.seeds)


@pytest.mark.usefixtures("patch_central_database")
async def test_recorded_generation_needs_recorded_settings_and_a_generation_target_async(
    sqlite_instance: MemoryInterface,
) -> None:
    uploaded = SeedObjective(value="Uploaded goal", dataset_name="recorded")
    await sqlite_instance.add_seeds_to_memory_async(seeds=[uploaded], added_by="test")
    unrecorded = (await sqlite_instance.get_newest_objective_seed_group_members_async(dataset_names=["recorded"]))[
        "recorded"
    ]
    with pytest.raises(ValueError, match="records no objective generation settings"):
        TargetObjectiveProvider.from_recorded_generation(
            dataset_name="recorded", seeds=unrecorded, get_target={"generation": MockPromptTarget()}.get
        )
    await sqlite_instance.delete_dataset_async(dataset_name="recorded")
    seeds = await _recorded_seeds_async(sqlite_instance, request=_request())
    with pytest.raises(ValueError, match="no generation target"):
        TargetObjectiveProvider.from_recorded_generation(
            dataset_name="recorded", seeds=seeds, get_target=lambda role: None
        )
