# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Rebuild the providers that generate stored datasets again with the settings their generation recorded."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from pyrit.datasets.seed_datasets.generated.assert_provider import AssertProvider
from pyrit.datasets.seed_datasets.generated.target_objective_provider import TargetObjectiveProvider
from pyrit.memory import CentralMemory
from pyrit.registry import TargetRegistry

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from pyrit.datasets.seed_datasets.seed_dataset_provider import SeedDatasetProvider
    from pyrit.memory import MemoryInterface
    from pyrit.models import PromptGenerationRecord, SeedRecord
    from pyrit.prompt_target import PromptTarget


async def get_recorded_generation_providers_async(
    *, dataset_names: Collection[str], memory: MemoryInterface | None = None
) -> tuple[dict[str, SeedDatasetProvider], dict[str, str]]:
    """
    Build a provider that generates each stored dataset again with the settings its generation recorded.

    A prompt generation job records its request in the objectives it stores. Each provider runs the request
    that the dataset's newest objective records, including a saved ASSERT review, through every stage without
    pausing, with the targets of the dataset's most recently completed generation, looked up by name in the
    target registry. Building the providers makes no model calls.

    Args:
        dataset_names (Collection[str]): The stored dataset names to check.
        memory (MemoryInterface | None): Memory that stores the datasets and their generations. Defaults to
            the central memory.

    Returns:
        tuple[dict[str, SeedDatasetProvider], dict[str, str]]: A provider for each dataset that can be
            generated again, and why each other dataset with a completed generation can't be, both keyed by
            dataset name. A dataset without a completed generation is in neither.
    """
    memory = memory or CentralMemory.get_memory_instance()
    generations = await memory.get_newest_completed_prompt_generations_async(dataset_names=dataset_names)
    if not generations:
        return {}, {}
    newest_members = await memory.get_newest_objective_seed_group_members_async(dataset_names=list(generations))
    # Building generators reads prompt files, so it runs off the event loop. The thread keeps the caller's
    # context, so the target registry still shows only the targets this caller may see.
    return await asyncio.to_thread(_build_providers, generations=generations, newest_members=newest_members)


def _build_providers(
    *, generations: Mapping[str, PromptGenerationRecord], newest_members: Mapping[str, Sequence[SeedRecord]]
) -> tuple[dict[str, SeedDatasetProvider], dict[str, str]]:
    providers: dict[str, SeedDatasetProvider] = {}
    reasons: dict[str, str] = {}
    for name, generation in generations.items():
        try:
            providers[name] = _build_provider(generation=generation, seeds=newest_members.get(name, []))
        except ValueError as error:
            # A dataset that can't be generated again leaves out only itself, never the whole listing or launch.
            reasons[name] = str(error)
    return providers, reasons


def _build_provider(*, generation: PromptGenerationRecord, seeds: Sequence[SeedRecord]) -> SeedDatasetProvider:
    provider_classes: dict[str, type[AssertProvider] | type[TargetObjectiveProvider]] = {
        provider.GENERATOR_NAME: provider for provider in (AssertProvider, TargetObjectiveProvider)
    }
    provider_class = provider_classes.get(generation.generator)
    if provider_class is None:
        raise ValueError(f"Its {generation.generator} generator isn't available.")
    return provider_class.from_recorded_generation(
        dataset_name=generation.dataset_name,
        seeds=seeds,
        get_target=lambda role: _get_recorded_target(targets=generation.targets, role=role),
    )


def _get_recorded_target(*, targets: Mapping[str, str], role: str) -> PromptTarget | None:
    name = targets.get(role)
    if name is None:
        return None
    target = TargetRegistry.get_registry_singleton().instances.get(name)
    if target is None:
        raise ValueError(f"Target '{name}' isn't registered.")
    return target
