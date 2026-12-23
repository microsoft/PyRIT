# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Self

from pyrit.datasets.seed_datasets.seed_dataset_provider import SeedDatasetProvider
from pyrit.executor.promptgen import TargetObjectiveGenerator
from pyrit.models import SeedDataset, SeedObjective, SeedOrigin, TargetObjectiveGenerationRequest

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pyrit.executor.promptgen import TargetObjectiveGeneratorResult
    from pyrit.models import SeedPrompt, SeedRecord
    from pyrit.prompt_target import PromptTarget


class TargetObjectiveProvider(SeedDatasetProvider):
    """Explicitly generate named objectives without storing or registering them."""

    should_register = False
    GENERATOR_NAME: ClassVar[str] = "target_objective"

    def __init__(
        self,
        *,
        dataset_name: str,
        target: PromptTarget,
        instructions: str,
        count: int,
        system_prompt: SeedPrompt | None = None,
        harm_categories: list[str] | None = None,
        timeout_seconds: float = 120,
    ) -> None:
        """
        Configure one objective generation request.

        Args:
            dataset_name: Non-empty destination name, assigned to every seed.
            target: Target used by the generation strategy.
            instructions: Guidance for generation.
            count: Exact number of distinct non-empty objectives to generate.
            system_prompt: Optional text SeedPrompt with generation rules and a response_json_schema.
                Defaults to the bundled generation YAML.
            harm_categories: Generation guidance and caller-supplied seed labels.
            timeout_seconds: Execution deadline, including retry waits.
                Cleanup can take up to five additional seconds after cancellation.

        Raises:
            ValueError: If the name or generator configuration is invalid.
        """
        if not isinstance(dataset_name, str) or not dataset_name.strip():
            raise ValueError("dataset_name must be a non-empty string.")
        self._dataset_name = dataset_name
        self._instructions = instructions
        self._count = count
        self._harm_categories = list(harm_categories or [])
        self._generator = TargetObjectiveGenerator(
            target=target, system_prompt=system_prompt, timeout_seconds=timeout_seconds
        )

    @property
    def dataset_name(self) -> str:
        """The destination name shared by every generated seed."""
        return self._dataset_name

    async def fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Generate a fresh, complete dataset on every explicit call.

        Args:
            cache: Accepted for provider compatibility; generated output is never cached.

        Returns:
            Text objectives with generation evidence references and no actor attribution.
        """
        result = await self._generator.execute_async(
            instructions=self._instructions, count=self._count, harm_categories=self._harm_categories
        )
        request = TargetObjectiveGenerationRequest(
            instructions=self._instructions, count=self._count, harm_categories=self._harm_categories
        )
        return self.package_result(dataset_name=self.dataset_name, result=result, request=request)

    @classmethod
    def package_result(
        cls,
        *,
        dataset_name: str,
        result: TargetObjectiveGeneratorResult,
        request: TargetObjectiveGenerationRequest,
    ) -> SeedDataset:
        """
        Package generated objectives as a named dataset.

        Args:
            dataset_name (str): Destination name, assigned to every seed.
            result (TargetObjectiveGeneratorResult): The generated objectives.
            request (TargetObjectiveGenerationRequest): The request that generated the objectives. Its harm
                categories label every seed, and every seed stores it, so it can be read back and run again.

        Returns:
            SeedDataset: Text objectives with generation evidence references and no actor attribution.

        Raises:
            ValueError: If dataset_name is empty.
        """
        if not isinstance(dataset_name, str) or not dataset_name.strip():
            raise ValueError("dataset_name must be a non-empty string.")
        return SeedDataset(
            dataset_name=dataset_name,
            seeds=[
                SeedObjective(
                    value=value,
                    dataset_name=dataset_name,
                    origin=SeedOrigin.GENERATED,
                    is_jinja_template=False,
                    harm_categories=list(request.harm_categories),
                    metadata={"generation_conversation_id": result.conversation_id, **request.to_metadata()},
                )
                for value in result.objectives
            ],
        )

    @staticmethod
    def read_recorded_request(seeds: Sequence[SeedRecord]) -> TargetObjectiveGenerationRequest | None:
        """
        Read the objective generation request that a dataset's objectives record.

        Args:
            seeds (Sequence[SeedRecord]): Members of a stored seed group.

        Returns:
            TargetObjectiveGenerationRequest | None: The request, or None when no seed records a valid one.
        """
        for seed in seeds:
            request = TargetObjectiveGenerationRequest.from_metadata(seed.metadata)
            if request is not None:
                return request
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
        Rebuild the generation that a stored objective dataset records, to generate it again.

        Building it makes no model calls.

        Args:
            dataset_name (str): The stored dataset's name.
            seeds (Sequence[SeedRecord]): The members of the dataset's newest seed group with an objective.
            get_target (Callable[[str], PromptTarget | None]): Returns the generation's target for a role, or
                None when the generation chose none for it.

        Returns:
            Self: A provider that generates the dataset again.

        Raises:
            ValueError: If the seeds record no objective generation request, or it has no generation target.
        """
        request = cls.read_recorded_request(seeds)
        if request is None:
            raise ValueError("Its newest objective records no objective generation settings.")
        target = get_target(TargetObjectiveGenerator.GENERATION_ROLE)
        if target is None:
            raise ValueError("Its generation records no generation target.")
        return cls(
            dataset_name=dataset_name,
            target=target,
            instructions=request.instructions,
            count=request.count,
            harm_categories=request.harm_categories,
        )
