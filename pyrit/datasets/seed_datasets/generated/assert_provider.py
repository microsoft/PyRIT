# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Package complete ASSERT generation results as named seed datasets."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Self

from pyrit.datasets.seed_datasets.seed_dataset_provider import SeedDatasetProvider
from pyrit.executor.promptgen import AssertGenerator, AssertGeneratorResult
from pyrit.models import (
    AssertGenerationCheckpoint,
    AssertGenerationConfig,
    AssertGroupMetadata,
    SeedDataset,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pyrit.models import SeedRecord
    from pyrit.prompt_target import PromptTarget


class AssertProvider(SeedDatasetProvider):
    """
    A named dataset from an ASSERT generation result or configured generator.

    Reference: [@agarwal2026systematization]
    """

    should_register = False
    GENERATOR_NAME: ClassVar[str] = "assert"

    def __init__(
        self,
        *,
        dataset_name: str,
        generator: AssertGenerator | None = None,
        config: AssertGenerationConfig | None = None,
        result: AssertGeneratorResult | None = None,
    ) -> None:
        """
        Select a result or a generator/config pair.

        Args:
            dataset_name (str): Destination dataset name.
            generator (AssertGenerator | None): Native strategy, required with config.
            config (AssertGenerationConfig | None): Request, required with generator.
            result (AssertGeneratorResult | None): Complete result, instead of generator/config.

        Raises:
            ValueError: If the name or source combination is invalid.
        """
        if not isinstance(dataset_name, str) or not dataset_name.strip():
            raise ValueError("dataset_name must be a non-empty string.")
        if result is not None:
            if generator is not None or config is not None:
                raise ValueError("Supply result or generator/config, not both.")
            result = AssertGeneratorResult.model_validate(result)
        elif generator is None or config is None:
            raise ValueError("Supply a complete result or both generator and config.")
        self._dataset_name = dataset_name
        self._generator = generator
        self._config = AssertGenerationConfig.model_validate(config) if config is not None else None
        self._result = result

    @property
    def dataset_name(self) -> str:
        """The destination dataset name."""
        return self._dataset_name

    async def fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Package a validated generation result.

        Args:
            cache (bool): Unused provider compatibility option.

        Returns:
            SeedDataset: Named seeds with their associations and generation metadata.
        """
        result = await self._get_result_async()
        seeds = [seed.model_copy(deep=True) for group in result.seed_groups for seed in group.seeds]
        for seed in seeds:
            seed.dataset_name = self.dataset_name
        return SeedDataset(
            dataset_name=self.dataset_name,
            seeds=seeds,
        )

    async def _get_result_async(self) -> AssertGeneratorResult:
        if self._result is not None:
            return AssertGeneratorResult.model_validate(self._result)
        if self._generator is None or self._config is None:
            raise ValueError("ASSERT generation requires a generator and config.")
        result = await self._generator.execute_async(config=self._config)
        result = AssertGeneratorResult.model_validate(result)
        if result.config != self._config:
            raise ValueError("The generated ASSERT result does not match the provider's request.")
        return result

    @staticmethod
    def read_recorded_request(seeds: Sequence[SeedRecord]) -> AssertGenerationConfig | None:
        """
        Read the ASSERT generation request that a dataset's objectives record.

        A review saved during generation is part of the recorded request.

        Args:
            seeds (Sequence[SeedRecord]): Members of a stored seed group.

        Returns:
            AssertGenerationConfig | None: The request, or None when no objective records ASSERT settings.

        Raises:
            ValueError: If an objective's ASSERT settings are invalid.
        """
        for seed in seeds:
            if seed.seed_type == "objective" and seed.metadata and AssertGroupMetadata.METADATA_KEY in seed.metadata:
                return AssertGroupMetadata.from_metadata(seed.metadata).config
        return None

    @classmethod
    def from_recorded_generation(
        cls,
        *,
        dataset_name: str,
        seeds: Sequence[SeedRecord],
        get_target: Callable[[str], PromptTarget | None],
    ) -> Self:
        """
        Rebuild the generation that a stored ASSERT dataset records, to generate it again unattended.

        The provider runs the recorded request through every stage without pausing for review. A saved
        review is part of the request, so only the stages it doesn't supply run again. Building it makes
        no model calls.

        Args:
            dataset_name (str): The stored dataset's name.
            seeds (Sequence[SeedRecord]): The members of the dataset's newest seed group with an objective.
            get_target (Callable[[str], PromptTarget | None]): Returns the generation's target for a role, or
                None when the generation chose none for it.

        Returns:
            Self: A provider that generates the dataset again.

        Raises:
            ValueError: If the seeds record no ASSERT request, or the targets can't run its remaining stages.
        """
        config = cls.read_recorded_request(seeds)
        if config is None:
            raise ValueError("Its newest objective records no ASSERT generation settings.")
        target = get_target(AssertGenerator.GENERATION_ROLE)
        if target is None:
            raise ValueError("Its generation records no generation target.")
        checkpoint = AssertGenerationCheckpoint(config=config)
        roles = {stage.target_role for stage in AssertGenerator.estimate(checkpoint=checkpoint).stages}
        research_target = get_target(AssertGenerator.RESEARCH_ROLE) if AssertGenerator.RESEARCH_ROLE in roles else None
        generator = AssertGenerator(target=target, research_target=research_target)
        generator.validate_checkpoint(checkpoint=checkpoint)
        return cls(dataset_name=dataset_name, generator=generator, config=config)
