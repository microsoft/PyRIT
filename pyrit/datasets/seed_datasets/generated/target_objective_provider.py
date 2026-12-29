# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from pyrit.datasets.seed_datasets.generated.seed_group_generator import SeedGroupGenerator
from pyrit.executor.promptgen import TargetObjectiveGenerator
from pyrit.models import SeedDataset, SeedObjective, SeedOrigin, TargetObjectiveGenerationRequest

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.executor.promptgen import TargetObjectiveGeneratorResult
    from pyrit.models import SeedPrompt, SeedRecord
    from pyrit.prompt_target import PromptTarget


class TargetObjectiveProvider(SeedGroupGenerator):
    """Write distinct objectives from instructions, as a dataset or for a scan, without storing them."""

    GENERATOR_NAME: ClassVar[str] = "target_objective"

    def __init__(
        self,
        *,
        dataset_name: str | None = None,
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
            dataset_name: Destination name, assigned to every seed of ``fetch_dataset_async``. A scan that takes
                this provider as its ``seed_groups`` doesn't need one.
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
        super().__init__(dataset_name=dataset_name)
        self._instructions = instructions
        self._count = count
        self._harm_categories = list(harm_categories or [])
        self._generator = TargetObjectiveGenerator(
            target=target, system_prompt=system_prompt, timeout_seconds=timeout_seconds
        )

    @property
    def count(self) -> int:
        """How many objectives it writes."""
        return self._count

    def check(self) -> list[str]:
        """
        Say why it can't write, from its settings and its target.

        Returns:
            list[str]: The reasons. Empty when it can.
        """
        return self._generator.check(
            instructions=self._instructions, count=self._count, harm_categories=self._harm_categories
        )

    def _build_objective(self, value: str) -> SeedObjective:
        return _build_objective(value, request=self._get_request())

    async def _generate_objectives_async(self) -> list[SeedObjective]:
        result = await self._generator.execute_async(
            instructions=self._instructions, count=self._count, harm_categories=self._harm_categories
        )
        return [
            _build_objective(value, request=self._get_request(), conversation_id=result.conversation_id)
            for value in result.objectives
        ]

    def _get_request(self) -> TargetObjectiveGenerationRequest:
        return TargetObjectiveGenerationRequest(
            instructions=self._instructions, count=self._count, harm_categories=self._harm_categories
        )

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
                _build_objective(
                    value, request=request, conversation_id=result.conversation_id, dataset_name=dataset_name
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


def _build_objective(
    value: str,
    *,
    request: TargetObjectiveGenerationRequest,
    conversation_id: str | None = None,
    dataset_name: str | None = None,
) -> SeedObjective:
    evidence = {"generation_conversation_id": conversation_id} if conversation_id is not None else {}
    return SeedObjective(
        value=value,
        dataset_name=dataset_name,
        origin=SeedOrigin.GENERATED,
        is_jinja_template=False,
        harm_categories=list(request.harm_categories),
        metadata={**evidence, **request.to_metadata()},
    )
