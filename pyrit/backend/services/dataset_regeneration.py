# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Generate a stored generated dataset again with the settings its generation saved.

A scan that regenerates its datasets uses these providers for datasets generated in PyRIT. They run
unattended, without the review pause or a generation record, inside the scan's dataset preparation.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from pyrit.backend.services.prompt_generation_adapters import (
    create_prompt_generation_adapters,
    lookup_registered_target,
    resolve_generation_targets,
)
from pyrit.datasets import SeedDatasetProvider

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping

    from pyrit.backend.services.prompt_generation_adapters import PromptGenerationAdapter
    from pyrit.memory import MemoryInterface
    from pyrit.models import PromptGenerationProgress, PromptGenerationRecord, SeedDataset, SeedRecord
    from pyrit.prompt_target import PromptTarget

logger = logging.getLogger(__name__)


class GeneratedDatasetProvider(SeedDatasetProvider):
    """Generate a dataset again, unattended, with a generator's saved request and targets."""

    should_register = False

    def __init__(
        self,
        *,
        dataset_name: str,
        adapter: PromptGenerationAdapter,
        request: Mapping[str, Any],
        targets: Mapping[str, PromptTarget],
    ) -> None:
        """
        Configure one generation.

        Args:
            dataset_name (str): The name every generated seed gets.
            adapter (PromptGenerationAdapter): The generator's adapter.
            request (Mapping[str, Any]): The generator's normalized request.
            targets (Mapping[str, PromptTarget]): The resolved targets by role.
        """
        self._dataset_name = dataset_name
        self._adapter = adapter
        self._request = dict(request)
        self._targets = dict(targets)

    @property
    def dataset_name(self) -> str:
        """The name every generated seed gets."""
        return self._dataset_name

    async def fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Run every generation stage without pausing for review, and package the result.

        Args:
            cache (bool): Accepted for provider compatibility; generated output is never cached.

        Returns:
            SeedDataset: The generated dataset.
        """
        outcome = await self._adapter.run_async(
            request=self._request,
            targets=self._targets,
            checkpoint=None,
            pause_for_review=False,
            on_checkpoint=_discard_checkpoint_async,
        )
        dataset, _ = await self._adapter.build_dataset_async(
            request=self._request, targets=self._targets, checkpoint=outcome.checkpoint, dataset_name=self.dataset_name
        )
        return dataset


class DatasetRegenerationResolver:
    """Find the saved settings that can generate stored datasets again."""

    def __init__(
        self,
        *,
        memory: MemoryInterface,
        adapters: Mapping[str, PromptGenerationAdapter] | None = None,
        target_lookup: Callable[[str], PromptTarget | None] | None = None,
    ) -> None:
        """
        Configure memory, generators, and target lookup.

        Args:
            memory (MemoryInterface): Memory that stores the generation records.
            adapters (Mapping[str, PromptGenerationAdapter] | None): Generators by name. Defaults to every
                built-in generator.
            target_lookup (Callable[[str], PromptTarget | None] | None): Resolves a target registry name.
                Defaults to the target registry.
        """
        self._memory = memory
        self._adapters = dict(adapters) if adapters is not None else create_prompt_generation_adapters()
        self._target_lookup = target_lookup or lookup_registered_target

    async def get_providers_async(self, dataset_names: Collection[str]) -> dict[str, GeneratedDatasetProvider]:
        """
        Build a provider for each dataset that can be generated again, without model calls.

        A provider runs the generation request the dataset's stored seeds record, as **Edit & regenerate**
        reads it, so a reviewed policy stays part of it, with the targets of the newest completed generation
        of that name. A dataset can't regenerate without a completed generation record, when no generator
        recognizes a request in its stored seeds (such as data uploaded under the name of a deleted generated
        dataset), when that generator isn't the record's, or when a target the generation needs is no longer
        registered or can't run it. Those are left out, and the reason is logged.

        Args:
            dataset_names (Collection[str]): The dataset names to check.

        Returns:
            dict[str, GeneratedDatasetProvider]: Providers keyed by dataset name.
        """
        wanted = set(dataset_names)
        if not wanted:
            return {}
        newest: dict[str, PromptGenerationRecord] = {}
        # Records come newest first, so the first record per name is its newest.
        for record in await self._memory.get_completed_prompt_generations_async():
            if record.dataset_name in wanted:
                newest.setdefault(record.dataset_name, record)
        samples = await asyncio.gather(*(self._read_sample_seeds_async(name) for name in newest))
        candidates = list(zip(newest.values(), samples, strict=True))
        # Resolving targets and building generators reads prompt files, so it runs off the event loop.
        return await asyncio.to_thread(self._create_providers, candidates)

    async def _read_sample_seeds_async(self, dataset_name: str) -> list[SeedRecord]:
        examples, _, _ = await self._memory.get_seed_examples_async(
            dataset_name=dataset_name, limit=1, seed_types=["objective"]
        )
        return next(iter(examples.values()), [])

    def _create_providers(
        self, candidates: list[tuple[PromptGenerationRecord, list[SeedRecord]]]
    ) -> dict[str, GeneratedDatasetProvider]:
        providers: dict[str, GeneratedDatasetProvider] = {}
        for record, seeds in candidates:
            try:
                providers[record.dataset_name] = self._create_provider(record=record, seeds=seeds)
            except ValueError as error:
                logger.info("Dataset '%s' can't be generated again: %s", record.dataset_name, error)
        return providers

    def _create_provider(self, *, record: PromptGenerationRecord, seeds: list[SeedRecord]) -> GeneratedDatasetProvider:
        generator, recorded = self._read_recorded_request(seeds)
        if generator != record.generator:
            raise ValueError(
                f"Its stored seeds come from the {generator} generator, but its newest completed generation "
                f"used {record.generator}."
            )
        adapter = self._adapters[generator]
        request = adapter.normalize_request(recorded)
        targets = resolve_generation_targets(
            adapter=adapter, request=request, checkpoint=None, targets=record.targets, target_lookup=self._target_lookup
        )
        adapter.validate_targets(request=request, checkpoint=None, targets=targets)
        return GeneratedDatasetProvider(
            dataset_name=record.dataset_name, adapter=adapter, request=request, targets=targets
        )

    def _read_recorded_request(self, seeds: list[SeedRecord]) -> tuple[str, dict[str, Any]]:
        """
        Find the generator that recognizes the request the stored seeds record.

        Returns:
            tuple[str, dict[str, Any]]: The generator name and the recorded request.

        Raises:
            ValueError: If no available generator recognizes a request in the seeds.
        """
        for name, adapter in self._adapters.items():
            request = adapter.request_from_seeds(seeds)
            if request is not None:
                return name, request
        raise ValueError("No available generator recognizes a generation request in its stored seeds.")


async def _discard_checkpoint_async(checkpoint: dict[str, Any], *, progress: PromptGenerationProgress) -> None:
    """Keep no checkpoint: a regeneration that stops starts over with the next scan."""
