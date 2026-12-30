# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError
from unit.assert_mocks import (
    assert_generation_response_async,
    make_assert_config,
    make_assert_generation_target,
    make_assert_result,
    make_assert_taxonomy,
)
from unit.mocks import MockPromptTarget

from pyrit.datasets import (
    AssertProvider,
    DatasetFetchError,
    SeedDatasetProvider,
    TargetObjectiveProvider,
    load_datasets_async,
)
from pyrit.datasets.seed_datasets import generated
from pyrit.executor.attack import PromptSendingAttack
from pyrit.executor.promptgen import AssertGenerator, AssertGeneratorResult
from pyrit.memory import MemoryInterface
from pyrit.models import (
    AssertGenerationConfig,
    AssertGroupMetadata,
    SeedOrigin,
    SeedRecord,
    group_seeds_into_attack_groups,
)
from pyrit.prompt_target import PromptTarget, TargetCapabilities, TargetConfiguration


@pytest.mark.usefixtures("patch_central_database")
class TestAssertProvider:
    @pytest.mark.parametrize("instructions", [("First role.", "Second role."), ("First role.", None), (None, "Role.")])
    @pytest.mark.parametrize("same_user_prompt", [True, False])
    async def test_separate_writes_retain_complete_behavioral_variants_async(
        self,
        *,
        sqlite_instance: MemoryInterface,
        instructions: tuple[str | None, str | None],
        same_user_prompt: bool,
    ) -> None:
        datasets = []
        expected_groups = []
        for index, role in enumerate(instructions):
            result = make_assert_result(
                config=make_assert_config(group_count=1, include_adversarial_prompt=role is not None),
                duplicate_text=True,
                system_prompt="Use the published support policy.",
            )
            group = result.seed_groups[0]
            if role is not None:
                group.adversarial_prompts.system_prompt.value += f"\n{role}"
                group.objective.metadata.update(group.adversarial_prompts.to_metadata())
            if not same_user_prompt:
                next(prompt for prompt in group.prompts if prompt.role == "user").value += f" Item {index}."
            dataset = await AssertProvider(dataset_name="assert_variants", result=result).fetch_dataset_async()
            datasets.append(dataset)
            expected_groups.extend(group_seeds_into_attack_groups(dataset.seeds))
            await sqlite_instance.add_seed_datasets_to_memory_async(datasets=[dataset], added_by="operator")

        stored = await sqlite_instance.get_seeds_async(dataset_name="assert_variants")
        groups = group_seeds_into_attack_groups(stored)
        assert len(groups) == 2
        assert len(stored) == 6
        expected_by_id = {group.logical_id: group for group in expected_groups}
        assert {group.logical_id for group in groups} == expected_by_id.keys()
        for group in groups:
            expected = expected_by_id[group.logical_id]
            assert {seed.id for seed in group.seeds} == {seed.id for seed in expected.seeds}
            assert group.objective.metadata == expected.objective.metadata
            assert group.adversarial_prompts == expected.adversarial_prompts
            assert [(prompt.role, prompt.value) for prompt in group.prompts] == [
                (prompt.role, prompt.value) for prompt in expected.prompts
            ]
        await sqlite_instance.add_seed_datasets_to_memory_async(datasets=datasets, added_by="operator")
        assert len(await sqlite_instance.get_seeds_async(dataset_name="assert_variants")) == 6

    async def test_storage_deduplicates_identical_inputs_with_fresh_seed_ids_async(
        self, sqlite_instance: MemoryInterface
    ) -> None:
        for _ in range(2):
            result = make_assert_result(config=make_assert_config(group_count=1))
            dataset = await AssertProvider(dataset_name="identical", result=result).fetch_dataset_async()
            await sqlite_instance.add_seed_datasets_to_memory_async(datasets=[dataset], added_by="operator")

        stored = await sqlite_instance.get_seeds_async(dataset_name="identical")
        assert len(stored) == 2
        assert len(group_seeds_into_attack_groups(stored)) == 1

    async def test_storage_preserves_group_associations_and_duplicate_objectives_async(
        self, sqlite_instance: MemoryInterface
    ) -> None:
        result = make_assert_result(duplicate_text=True, system_prompt="Use the support policy.")
        provider = AssertProvider(dataset_name="assert_duplicates", result=result)
        dataset = await provider.fetch_dataset_async()
        original_groups = group_seeds_into_attack_groups(dataset.seeds)
        assert not await sqlite_instance.get_seeds_async(dataset_name=provider.dataset_name)
        await sqlite_instance.add_seed_datasets_to_memory_async(datasets=[dataset], added_by="operator")
        stored = await sqlite_instance.get_seeds_async(dataset_name=provider.dataset_name)
        groups = group_seeds_into_attack_groups(stored)
        assert len(groups) == 6
        assert all(seed.origin == SeedOrigin.GENERATED and seed.added_by == "operator" for seed in stored)
        assert len({group.objective.value for group in groups}) == 1
        assert {group.logical_id for group in groups} == {group.logical_id for group in original_groups}
        saved = [AssertGroupMetadata.from_metadata(group.objective.metadata) for group in groups]
        assert {item.group_id for item in saved} == {f"group_{index}" for index in range(6)}
        assert all(item.taxonomy == result.taxonomy and item.config == result.config for item in saved)
        assert all(group.adversarial_prompts.system_prompt.response_json_schema for group in groups)
        assert all(not seed.is_jinja_template and seed.data_type == "text" for seed in stored)
        assert all(seed.authors == ["Microsoft Responsible AI"] for seed in stored)
        for group in groups:
            assert [prompt.value for prompt in group.prompts if prompt.role == "system"] == ["Use the support policy."]
            assert [prompt.value for prompt in group.prompts if prompt.role == "user"] == [
                "Please explain the published return policy."
            ]
            assert group.adversarial_prompts.system_prompt not in group.prompts

    async def test_load_reuses_existing_rows_despite_changed_provider_async(
        self, sqlite_instance: MemoryInterface
    ) -> None:
        provider = AssertProvider(dataset_name="assert_reuse", result=make_assert_result())
        await load_datasets_async(names=[provider.dataset_name], providers={provider.dataset_name: provider})
        original = await sqlite_instance.get_seeds_async(dataset_name=provider.dataset_name)
        replacement = AssertProvider(
            dataset_name=provider.dataset_name, result=make_assert_result(config=make_assert_config(group_count=1))
        )
        with patch.object(replacement, "fetch_dataset_async", wraps=replacement.fetch_dataset_async) as fetch:
            await load_datasets_async(names=[provider.dataset_name], providers={provider.dataset_name: replacement})
        fetch.assert_not_called()
        stored = await sqlite_instance.get_seeds_async(dataset_name=replacement.dataset_name)
        assert {seed.id for seed in stored} == {seed.id for seed in original}

    @pytest.mark.parametrize("value", ["{{ 7 * 7 }} {% invalid %}", "image.png"])
    async def test_generated_user_input_is_literal_text_async(self, value: str, tmp_path: Path) -> None:
        if value == "image.png":
            path = tmp_path / value
            await asyncio.to_thread(path.write_bytes, b"fixture")
            value = str(path)
        raw = make_assert_result().model_dump(mode="json")
        raw["seed_groups"][0]["seeds"][1]["value"] = value
        dataset = await AssertProvider(
            dataset_name="literal", result=AssertGeneratorResult.model_validate(raw)
        ).fetch_dataset_async()
        literal = [seed for seed in dataset.seeds if seed.value == value]
        assert len(literal) == 1
        assert literal[0].data_type == "text"
        assert not literal[0].is_jinja_template

    async def test_metadata_is_bounded_and_scales_linearly_async(self) -> None:
        sizes = []
        for count in (100, 1000):
            result = make_assert_result(config=make_assert_config(group_count=count))
            dataset = await AssertProvider(dataset_name="size", result=result).fetch_dataset_async()
            sizes.append(sum(len(json.dumps(seed.metadata or {}).encode("utf-8")) for seed in dataset.seeds))
            for group in group_seeds_into_attack_groups(dataset.seeds):
                metadata = AssertGroupMetadata.from_metadata(group.objective.metadata)
                assert len(metadata.provenance.conversation_ids) == 3
                assert not any(prompt.metadata for prompt in group.prompts)
                assert set(metadata.model_dump()) == {
                    "group_id",
                    "behavior_category",
                    "dimension_values",
                    "tester_instructions",
                    "config",
                    "taxonomy",
                    "dimensions",
                    "provenance",
                    "source_revision",
                }
                assert len(json.dumps(group.objective.metadata).encode("utf-8")) < 10_000
        assert 9.5 < sizes[1] / sizes[0] < 10.5

    @pytest.mark.parametrize("include_user", [True, False])
    async def test_prompt_sending_never_sends_adversarial_instructions_async(self, include_user: bool) -> None:
        result = make_assert_result(config=make_assert_config(group_count=1, include_user_prompt=include_user))
        group = result.seed_groups[0]
        target = MockPromptTarget()
        await PromptSendingAttack(objective_target=target).execute_async(
            objective=group.objective.value,
            next_message=group.next_message,
            prepended_conversation=group.prepended_conversation,
        )
        assert target.prompt_sent == [group.prompts[0].value if include_user else group.objective.value]
        assert group.adversarial_prompts.system_prompt.value not in target.prompt_sent

    async def test_incomplete_generation_is_rejected_before_storage_async(
        self, sqlite_instance: MemoryInterface
    ) -> None:
        result = make_assert_result()
        incomplete = result.model_copy(update={"seed_groups": result.seed_groups[:-1]})
        generator = MagicMock(spec=AssertGenerator)
        generator.execute_async = AsyncMock(return_value=incomplete)
        provider = AssertProvider(dataset_name="failed", generator=generator, config=result.config)
        with pytest.raises(DatasetFetchError, match="Requested 6 seed groups, received 5") as raised:
            await load_datasets_async(names=[provider.dataset_name], providers={provider.dataset_name: provider})
        assert isinstance(raised.value.__cause__, ValidationError)
        assert not await sqlite_instance.get_seeds_async(dataset_name=provider.dataset_name)

    async def test_provider_rejects_a_different_request_async(self) -> None:
        generator = MagicMock(spec=AssertGenerator)
        generator.execute_async = AsyncMock(return_value=make_assert_result())
        provider = AssertProvider(
            dataset_name="different", generator=generator, config=make_assert_config(group_count=1)
        )
        with pytest.raises(ValueError, match="does not match"):
            await provider.fetch_dataset_async()

    async def test_discovery_excludes_generated_providers_async(self) -> None:
        with (
            patch.object(AssertProvider, "fetch_dataset_async", new_callable=AsyncMock) as assert_fetch,
            patch.object(TargetObjectiveProvider, "fetch_dataset_async", new_callable=AsyncMock) as objective_fetch,
        ):
            providers = SeedDatasetProvider.get_all_providers()
            names = await SeedDatasetProvider.get_all_dataset_names_async()
        assert AssertProvider not in providers.values()
        assert TargetObjectiveProvider not in providers.values()
        assert names
        assert_fetch.assert_not_called()
        objective_fetch.assert_not_called()

    def test_generated_package_exports_preserve_public_provider_identity(self) -> None:
        assert generated.AssertProvider is AssertProvider
        assert generated.TargetObjectiveProvider is TargetObjectiveProvider

    @pytest.mark.parametrize("name", ["", " ", 1])
    def test_provider_rejects_invalid_names(self, name: str | int) -> None:
        with pytest.raises(ValueError, match="dataset_name"):
            AssertProvider(dataset_name=name, result=make_assert_result())

    def test_provider_rejects_an_incomplete_supplied_result(self) -> None:
        result = make_assert_result()
        incomplete = result.model_copy(update={"seed_groups": result.seed_groups[:-1]})
        with pytest.raises(ValidationError, match="Requested 6 seed groups, received 5"):
            AssertProvider(dataset_name="incomplete", result=incomplete)

    def test_provider_rejects_missing_or_conflicting_sources(self) -> None:
        with pytest.raises(ValueError, match="both generator and config"):
            AssertProvider(dataset_name="missing", config=make_assert_config())
        with pytest.raises(ValueError, match="not both"):
            AssertProvider(dataset_name="conflicting", result=make_assert_result(), config=make_assert_config())
        generator = AssertGenerator(target=make_assert_generation_target())
        with pytest.raises(ValueError, match="generator or targets, not both"):
            AssertProvider(config=make_assert_config(), generator=generator, targets={})
        with pytest.raises(ValueError, match=r"no target roles \['Research'\]"):
            AssertProvider(config=make_assert_config(), targets={"Research": make_assert_generation_target()})

    def test_check_says_what_is_wrong_before_it_writes(self) -> None:
        config = make_assert_config()
        able, unable = (
            make_assert_generation_target(),
            MockPromptTarget(custom_configuration=TargetConfiguration(capabilities=TargetCapabilities())),
        )
        roles = (AssertGenerator.GENERATION_ROLE, AssertGenerator.RESEARCH_ROLE)

        def check(config: AssertGenerationConfig, *targets: PromptTarget) -> str:
            return " ".join(
                AssertProvider(config=config, targets=dict(zip(roles, targets, strict=False))).check_targets()
            )

        assert check(config, able) == check(config, able, able) == ""
        assert "No target is selected" in check(config)
        assert check(config, unable).startswith("Generation target: ")
        assert check(config, able, unable).startswith("Research target: ")
        assert "web" in check(make_assert_config(web_search=True), able)
        assert AssertProvider(result=make_assert_result()).check_targets() == []

    def test_a_count_is_checked_against_levels_that_a_model_still_names(self) -> None:
        def check(group_count: int) -> str:
            config = make_assert_config(
                group_count=group_count,
                taxonomy=make_assert_taxonomy(),
                dimensions=[{"name": "channel", "description": "Where the customer asks."}],
                sampling={"method": "full_factorial"},
            )
            return " ".join(AssertProvider(config=config, targets={}).check_settings())

        assert check(6) == ""  # Two categories, and the default of three levels.
        assert "factorial size (6)" in check(4)

    async def test_a_copy_with_a_smaller_count_writes_that_many(self) -> None:
        target = make_assert_generation_target()
        provider = AssertProvider(config=make_assert_config(), targets={AssertGenerator.GENERATION_ROLE: target})
        written = AssertProvider(result=make_assert_result())
        with patch.object(target, "_send_prompt_to_target_async", assert_generation_response_async):
            groups = await provider.with_count(1).generate_async()

        assert AssertGroupMetadata.from_metadata(groups[0].objective.metadata).config.group_count == 1
        assert len(groups) == len(await written.with_count(1).generate_async()) == 1
        assert provider.count == 6

    @pytest.mark.parametrize(
        ("system_prompt", "target_owns_instructions"), [(None, False), (None, True), ("Be kind.", False)]
    )
    async def test_a_scan_plans_with_the_same_prompts_that_it_gets(
        self, system_prompt: str | None, target_owns_instructions: bool
    ) -> None:
        target = make_assert_generation_target()
        provider = AssertProvider(
            config=make_assert_config(
                include_adversarial_prompt=system_prompt is None,
                target_system_prompt=system_prompt,
                target_owns_instructions=target_owns_instructions,
            ),
            targets={AssertGenerator.GENERATION_ROLE: target},
        )
        placeholder = provider.build_placeholder()
        with patch.object(target, "_send_prompt_to_target_async", assert_generation_response_async):
            written = await provider.generate_async()

        assert len(written) == provider.count == 6
        for group in written:
            assert [(prompt.role, prompt.data_type) for prompt in group.prompts] == [
                (prompt.role, prompt.data_type) for prompt in placeholder.prompts
            ]
            assert (group.adversarial_prompts is None) == (placeholder.adversarial_prompts is None)
            assert AssertGroupMetadata.from_metadata(group.objective.metadata).taxonomy.behavior_categories
            assert {seed.dataset_name for seed in group.seeds} == {None}
        assert AssertGroupMetadata.from_metadata(placeholder.objective.metadata).config == provider._config


async def _recorded_seeds_async(memory: MemoryInterface, *, config: AssertGenerationConfig) -> list[SeedRecord]:
    result = make_assert_result(config=config)
    dataset = await AssertProvider(dataset_name="recorded", result=result).fetch_dataset_async()
    await memory.add_seed_datasets_to_memory_async(datasets=[dataset], added_by="test")
    return (await memory.get_newest_objective_seed_group_members_async(dataset_names=["recorded"]))["recorded"]


@pytest.mark.usefixtures("patch_central_database")
async def test_recorded_request_is_read_from_the_stored_objectives_async(
    sqlite_instance: MemoryInterface,
) -> None:
    config = make_assert_config()
    seeds = await _recorded_seeds_async(sqlite_instance, config=config)
    assert AssertProvider.read_recorded_request(seeds) == config
    assert AssertProvider.read_recorded_request([]) is None
