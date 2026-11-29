# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Adapters between generic prompt generation records and PyRIT's prompt generators.

Generators own model interaction, stages, validation, and resumable progress; dataset providers
package their results. An adapter only translates the generator's request, targets, checkpoint,
review payload, and result summary to and from JSON for the backend job service.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from pyrit.backend.models.prompt_generations import (
    PromptGeneratorDescriptor,
    PromptGeneratorStage,
    PromptGeneratorTargetRole,
    TargetObjectiveCreateRequest,
)
from pyrit.backend.services.target_service import get_target_service
from pyrit.datasets import AssertProvider, TargetObjectiveProvider
from pyrit.executor.promptgen import AssertGenerator, TargetObjectiveGenerator, TargetObjectiveGeneratorResult
from pyrit.models import (
    AssertDimension,
    AssertGenerationCheckpoint,
    AssertGenerationConfig,
    AssertGenerationStage,
    AssertGroupMetadata,
    AssertTaxonomy,
    PromptGenerationEstimate,
    PromptGenerationProgress,
    TargetObjectiveGenerationRequest,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from typing import Protocol

    from pydantic import JsonValue

    from pyrit.memory import MemoryInterface
    from pyrit.models import SeedDataset, SeedRecord
    from pyrit.prompt_target import PromptTarget

    class CheckpointCallback(Protocol):
        """Persist a generation checkpoint and its progress."""

        async def __call__(self, checkpoint: dict[str, Any], *, progress: PromptGenerationProgress) -> None:
            """
            Persist the checkpoint.

            Args:
                checkpoint (dict[str, Any]): The generator's JSON checkpoint.
                progress (PromptGenerationProgress): Progress derived from the checkpoint.
            """
            ...


@dataclass(frozen=True)
class GenerationRunOutcome:
    """Where a generation stopped: complete, or paused for review."""

    checkpoint: dict[str, Any]
    progress: PromptGenerationProgress
    awaiting_review: bool


class PromptGenerationAdapter(ABC):
    """Translate one generator's inputs and outputs for the generic job service."""

    descriptor: ClassVar[PromptGeneratorDescriptor]

    @abstractmethod
    def normalize_request(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """
        Validate a request and return its canonical JSON form.

        Raises:
            ValueError: If the request is invalid.
        """

    @abstractmethod
    def validate_targets(
        self, *, request: Mapping[str, Any], checkpoint: Mapping[str, Any] | None, targets: Mapping[str, PromptTarget]
    ) -> None:
        """
        Check that resolved targets can run the remaining stages, without model calls.

        Raises:
            ValueError: If a target lacks a required capability.
        """

    @abstractmethod
    def estimate(self, *, request: Mapping[str, Any], checkpoint: Mapping[str, Any] | None) -> PromptGenerationEstimate:
        """Estimate the remaining work without model calls."""

    def get_roles_to_run(self, *, request: Mapping[str, Any], checkpoint: Mapping[str, Any] | None) -> set[str]:
        """
        Name the target roles that running the remaining stages needs.

        Returns:
            set[str]: The required roles and the role of each stage the generator still runs.
        """
        required = {role.role for role in self.descriptor.target_roles if role.required}
        estimate = self.estimate(request=request, checkpoint=checkpoint)
        return required | {stage.target_role for stage in estimate.stages}

    @abstractmethod
    def get_progress(
        self, *, request: Mapping[str, Any], checkpoint: Mapping[str, Any] | None
    ) -> PromptGenerationProgress:
        """Describe completed stages and items."""

    @abstractmethod
    async def run_async(
        self,
        *,
        request: Mapping[str, Any],
        targets: Mapping[str, PromptTarget],
        checkpoint: Mapping[str, Any] | None,
        pause_for_review: bool,
        on_checkpoint: CheckpointCallback,
    ) -> GenerationRunOutcome:
        """Run the remaining stages, stopping for review when requested."""

    @abstractmethod
    async def build_dataset_async(
        self,
        *,
        request: Mapping[str, Any],
        targets: Mapping[str, PromptTarget],
        checkpoint: Mapping[str, Any],
        dataset_name: str,
    ) -> tuple[SeedDataset, dict[str, JsonValue] | None]:
        """Package a complete checkpoint as a dataset and its result summary, if the generator has one."""

    def get_review(self, *, checkpoint: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        """
        Return the stage awaiting review and its editable output.

        Raises:
            ValueError: If the generator has no review step.
        """
        raise ValueError(f"The {self.descriptor.name} generator has no review step.")

    def apply_review(self, *, checkpoint: Mapping[str, Any], payload: Mapping[str, Any]) -> dict[str, Any]:
        """
        Return a checkpoint with reviewed output.

        Raises:
            ValueError: If the generator has no review step.
        """
        raise ValueError(f"The {self.descriptor.name} generator has no review step.")

    def request_from_seeds(self, seeds: Sequence[SeedRecord]) -> dict[str, Any] | None:
        """
        Reconstruct the request that produced stored seeds.

        Returns:
            dict[str, Any] | None: The request, or None when the seeds don't record it.
        """
        return None


class AssertGenerationAdapter(PromptGenerationAdapter):
    """ASSERT policy generation through ``AssertGenerator`` and ``AssertProvider``."""

    descriptor: ClassVar[PromptGeneratorDescriptor] = PromptGeneratorDescriptor(
        name="assert",
        display_name="ASSERT policy dataset",
        description=(
            "Turn a written policy into a taxonomy of permissible and impermissible behaviors, then generate "
            "seed groups that cover each category across the dimensions you choose."
        ),
        stages=[
            PromptGeneratorStage(name=AssertGenerationStage.SYSTEMATIZATION.value, label="Research the behavior"),
            PromptGeneratorStage(name=AssertGenerationStage.TAXONOMY.value, label="Build the taxonomy"),
            PromptGeneratorStage(
                name=AssertGenerationStage.DIMENSIONS.value, label="Resolve coverage dimensions", reviewable=True
            ),
            PromptGeneratorStage(name=AssertGenerationStage.SEED_GROUPS.value, label="Generate seed groups"),
        ],
        target_roles=[
            PromptGeneratorTargetRole(
                role=AssertGenerator.GENERATION_ROLE,
                label="Generation target",
                description="Builds the taxonomy and writes seed groups.",
                required=True,
            ),
            PromptGeneratorTargetRole(
                role=AssertGenerator.RESEARCH_ROLE,
                label="Research target",
                description="Researches the behavior and dimensions. Must support web search when web search is on.",
                required=False,
            ),
        ],
        follow_up_scenario="foundry.assert_policy",
    )
    REVIEW_STAGE: ClassVar[AssertGenerationStage] = AssertGenerationStage.DIMENSIONS

    def normalize_request(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """
        Validate an ``AssertGenerationConfig`` request.

        Returns:
            dict[str, Any]: The request with defaults filled in.
        """
        return AssertGenerationConfig.model_validate(dict(request)).model_dump(mode="json")

    def validate_targets(
        self, *, request: Mapping[str, Any], checkpoint: Mapping[str, Any] | None, targets: Mapping[str, PromptTarget]
    ) -> None:
        """Check target capabilities, the web search policy, and earlier work's producers for the remaining stages."""
        self._create_generator(targets).validate_checkpoint(
            checkpoint=self._load_checkpoint(request=request, checkpoint=checkpoint)
        )

    def estimate(self, *, request: Mapping[str, Any], checkpoint: Mapping[str, Any] | None) -> PromptGenerationEstimate:
        """
        Estimate the remaining ASSERT model calls.

        Returns:
            PromptGenerationEstimate: Calls by stage and an approximate token range.
        """
        return AssertGenerator.estimate(checkpoint=self._load_checkpoint(request=request, checkpoint=checkpoint))

    def get_progress(
        self, *, request: Mapping[str, Any], checkpoint: Mapping[str, Any] | None
    ) -> PromptGenerationProgress:
        """
        Describe completed ASSERT stages and generated seed groups.

        Returns:
            PromptGenerationProgress: Stage and group counts.
        """
        return self._progress(self._load_checkpoint(request=request, checkpoint=checkpoint))

    async def run_async(
        self,
        *,
        request: Mapping[str, Any],
        targets: Mapping[str, PromptTarget],
        checkpoint: Mapping[str, Any] | None,
        pause_for_review: bool,
        on_checkpoint: CheckpointCallback,
    ) -> GenerationRunOutcome:
        """
        Advance ASSERT generation, pausing after the dimensions stage when review is requested.

        Returns:
            GenerationRunOutcome: The new checkpoint and whether it awaits review.
        """
        current = self._load_checkpoint(request=request, checkpoint=checkpoint)
        if not (pause_for_review and self._is_ready_for_review(current)):

            async def save_async(progress: AssertGenerationCheckpoint) -> None:
                await on_checkpoint(progress.model_dump(mode="json"), progress=self._progress(progress))

            current = await self._create_generator(targets).advance_async(
                checkpoint=current,
                stop_after=self.REVIEW_STAGE if pause_for_review else None,
                on_checkpoint=save_async,
            )
        return GenerationRunOutcome(
            checkpoint=current.model_dump(mode="json"),
            progress=self._progress(current),
            awaiting_review=pause_for_review and self._is_ready_for_review(current),
        )

    async def build_dataset_async(
        self,
        *,
        request: Mapping[str, Any],
        targets: Mapping[str, PromptTarget],
        checkpoint: Mapping[str, Any],
        dataset_name: str,
    ) -> tuple[SeedDataset, dict[str, JsonValue]]:
        """
        Package generated groups with ``AssertProvider``.

        Returns:
            tuple[SeedDataset, dict[str, JsonValue]]: The dataset and its coverage and category counts.
        """
        complete = self._load_checkpoint(request=request, checkpoint=checkpoint)
        result = self._create_generator(targets).build_result(checkpoint=complete)
        dataset = await AssertProvider(dataset_name=dataset_name, result=result).fetch_dataset_async()
        counts = Counter(group.assignment["behavior"] for group in complete.groups)
        summary: dict[str, JsonValue] = {
            "group_count": len(complete.groups),
            "coverage": result.coverage.model_dump(mode="json"),
            "categories": [
                {"name": category.name, "permissible": category.permissible, "groups": counts[category.name]}
                for category in result.taxonomy.behavior_categories
            ],
            "edited_stages": [stage.value for stage in complete.provenance.edited_stages],
        }
        return dataset, summary

    def get_review(self, *, checkpoint: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        """
        Return the generated policy for review.

        Returns:
            tuple[str, dict[str, Any]]: The review stage and the systematization, taxonomy, and dimensions.

        Raises:
            ValueError: If the policy isn't ready for review.
        """
        current = AssertGenerationCheckpoint.model_validate(dict(checkpoint))
        if not self._is_ready_for_review(current):
            raise ValueError("The generated policy isn't ready for review.")
        return self.REVIEW_STAGE.value, {
            "systematization": current.systematization.model_dump(mode="json") if current.systematization else None,
            "taxonomy": current.taxonomy.model_dump(mode="json") if current.taxonomy else None,
            "dimensions": [dimension.model_dump(mode="json") for dimension in current.dimensions or ()],
        }

    def apply_review(self, *, checkpoint: Mapping[str, Any], payload: Mapping[str, Any]) -> dict[str, Any]:
        """
        Replace the generated taxonomy and dimensions with reviewed versions.

        Returns:
            dict[str, Any]: The reviewed checkpoint.

        Raises:
            ValueError: If the payload is invalid.
        """
        if "taxonomy" not in payload or "dimensions" not in payload:
            raise ValueError("A review needs taxonomy and dimensions.")
        current = AssertGenerationCheckpoint.model_validate(dict(checkpoint))
        reviewed = current.with_reviewed_policy(
            taxonomy=AssertTaxonomy.model_validate(payload["taxonomy"]),
            dimensions=[AssertDimension.model_validate(item) for item in payload["dimensions"] or []],
        )
        return reviewed.model_dump(mode="json")

    def request_from_seeds(self, seeds: Sequence[SeedRecord]) -> dict[str, Any] | None:
        """
        Read the generation request stored in ASSERT seed metadata.

        Returns:
            dict[str, Any] | None: The request, or None when no seed has ASSERT metadata.
        """
        metadata = self._read_metadata(seeds)
        return metadata.config.model_dump(mode="json") if metadata is not None else None

    @staticmethod
    def _read_metadata(seeds: Sequence[SeedRecord]) -> AssertGroupMetadata | None:
        for seed in seeds:
            if seed.seed_type == "objective" and seed.metadata and AssertGroupMetadata.METADATA_KEY in seed.metadata:
                return AssertGroupMetadata.from_metadata(seed.metadata)
        return None

    def _create_generator(self, targets: Mapping[str, PromptTarget]) -> AssertGenerator:
        return AssertGenerator(
            target=targets[AssertGenerator.GENERATION_ROLE], research_target=targets.get(AssertGenerator.RESEARCH_ROLE)
        )

    @staticmethod
    def _load_checkpoint(
        *, request: Mapping[str, Any], checkpoint: Mapping[str, Any] | None
    ) -> AssertGenerationCheckpoint:
        if checkpoint is not None:
            return AssertGenerationCheckpoint.model_validate(dict(checkpoint))
        return AssertGenerationCheckpoint(config=AssertGenerationConfig.model_validate(dict(request)))

    @staticmethod
    def _is_ready_for_review(checkpoint: AssertGenerationCheckpoint) -> bool:
        return checkpoint.next_stage == AssertGenerationStage.SEED_GROUPS and not checkpoint.groups

    @staticmethod
    def _progress(checkpoint: AssertGenerationCheckpoint) -> PromptGenerationProgress:
        # The estimate lists the stages the generator still runs, which skips stages the request supplies.
        stages = [stage.value for stage in AssertGenerationStage]
        remaining = [stage.stage for stage in AssertGenerator.estimate(checkpoint=checkpoint).stages]
        current_stage = remaining[0] if remaining else None
        return PromptGenerationProgress(
            completed_stages=stages[: stages.index(current_stage)] if current_stage is not None else stages,
            current_stage=current_stage,
            items_completed=len(checkpoint.groups),
            items_total=checkpoint.config.group_count,
        )


class TargetObjectiveGenerationAdapter(PromptGenerationAdapter):
    """Objective generation through ``TargetObjectiveGenerator`` and ``TargetObjectiveProvider``."""

    STAGE: ClassVar[str] = "objectives"
    descriptor: ClassVar[PromptGeneratorDescriptor] = PromptGeneratorDescriptor(
        name="target_objective",
        display_name="Objective dataset",
        description="Generate a list of distinct attack objectives from written instructions.",
        stages=[PromptGeneratorStage(name="objectives", label="Generate objectives")],
        target_roles=[
            PromptGeneratorTargetRole(
                role=TargetObjectiveGenerator.GENERATION_ROLE,
                label="Generation target",
                description="Writes the objectives.",
                required=True,
            )
        ],
    )

    def normalize_request(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """
        Validate an objective generation request within the backend's size limits.

        Returns:
            dict[str, Any]: The request with defaults filled in.
        """
        return TargetObjectiveCreateRequest.model_validate(dict(request)).model_dump(mode="json")

    def validate_targets(
        self, *, request: Mapping[str, Any], checkpoint: Mapping[str, Any] | None, targets: Mapping[str, PromptTarget]
    ) -> None:
        """Construct the generator, which checks the target and bundled prompt."""
        TargetObjectiveGenerator(target=targets[TargetObjectiveGenerator.GENERATION_ROLE])

    def estimate(self, *, request: Mapping[str, Any], checkpoint: Mapping[str, Any] | None) -> PromptGenerationEstimate:
        """
        Estimate one generation call, or no calls when objectives exist.

        Returns:
            PromptGenerationEstimate: Calls and an approximate token range.
        """
        if checkpoint is not None:
            return PromptGenerationEstimate(exact_calls=True)
        parsed = TargetObjectiveGenerationRequest.model_validate(dict(request))
        return TargetObjectiveGenerator.estimate(
            instructions=parsed.instructions, count=parsed.count, harm_categories=parsed.harm_categories
        )

    def get_progress(
        self, *, request: Mapping[str, Any], checkpoint: Mapping[str, Any] | None
    ) -> PromptGenerationProgress:
        """
        Describe whether objectives exist.

        Returns:
            PromptGenerationProgress: The single stage and objective counts.
        """
        total = TargetObjectiveGenerationRequest.model_validate(dict(request)).count
        if checkpoint is None:
            return PromptGenerationProgress(current_stage=self.STAGE, items_total=total)
        done = len(TargetObjectiveGeneratorResult.model_validate(dict(checkpoint)).objectives)
        return PromptGenerationProgress(completed_stages=[self.STAGE], items_completed=done, items_total=total)

    async def run_async(
        self,
        *,
        request: Mapping[str, Any],
        targets: Mapping[str, PromptTarget],
        checkpoint: Mapping[str, Any] | None,
        pause_for_review: bool,
        on_checkpoint: CheckpointCallback,
    ) -> GenerationRunOutcome:
        """
        Generate the objectives unless they already exist.

        Returns:
            GenerationRunOutcome: The objectives as the checkpoint.
        """
        if checkpoint is None:
            parsed = TargetObjectiveGenerationRequest.model_validate(dict(request))
            result = await TargetObjectiveGenerator(
                target=targets[TargetObjectiveGenerator.GENERATION_ROLE]
            ).execute_async(
                instructions=parsed.instructions, count=parsed.count, harm_categories=list(parsed.harm_categories)
            )
            checkpoint = result.model_dump(mode="json")
            await on_checkpoint(dict(checkpoint), progress=self.get_progress(request=request, checkpoint=checkpoint))
        return GenerationRunOutcome(
            checkpoint=dict(checkpoint),
            progress=self.get_progress(request=request, checkpoint=checkpoint),
            awaiting_review=False,
        )

    async def build_dataset_async(
        self,
        *,
        request: Mapping[str, Any],
        targets: Mapping[str, PromptTarget],
        checkpoint: Mapping[str, Any],
        dataset_name: str,
    ) -> tuple[SeedDataset, dict[str, JsonValue] | None]:
        """
        Package the objectives with ``TargetObjectiveProvider``.

        Returns:
            tuple[SeedDataset, dict[str, JsonValue] | None]: The dataset and no summary, because the
                request's count and the progress already give the number of objectives.
        """
        result = TargetObjectiveGeneratorResult.model_validate(dict(checkpoint))
        parsed = TargetObjectiveGenerationRequest.model_validate(dict(request))
        return TargetObjectiveProvider.package_result(dataset_name=dataset_name, result=result, request=parsed), None

    def request_from_seeds(self, seeds: Sequence[SeedRecord]) -> dict[str, Any] | None:
        """
        Read the generation request stored in objective metadata.

        Returns:
            dict[str, Any] | None: The request, or None when no seed records a valid one.
        """
        for seed in seeds:
            request = TargetObjectiveGenerationRequest.from_metadata(seed.metadata)
            if request is not None:
                return request.model_dump(mode="json")
        return None


def create_prompt_generation_adapters() -> dict[str, PromptGenerationAdapter]:
    """
    Create the adapters for every generator the backend can run.

    Returns:
        dict[str, PromptGenerationAdapter]: Adapters keyed by generator name.
    """
    adapters: list[PromptGenerationAdapter] = [AssertGenerationAdapter(), TargetObjectiveGenerationAdapter()]
    return {adapter.descriptor.name: adapter for adapter in adapters}


def resolve_generation_targets(
    *,
    adapter: PromptGenerationAdapter,
    request: Mapping[str, Any],
    checkpoint: Mapping[str, Any] | None,
    targets: Mapping[str, str],
    target_lookup: Callable[[str], PromptTarget | None],
) -> dict[str, PromptTarget]:
    """
    Resolve the targets that the remaining stages use. A role whose work is finished needs no target.

    Args:
        adapter (PromptGenerationAdapter): The generator's adapter.
        request (Mapping[str, Any]): The generator's request.
        checkpoint (Mapping[str, Any] | None): Progress so far, or None to start over.
        targets (Mapping[str, str]): Target registry names by role.
        target_lookup (Callable[[str], PromptTarget | None]): Resolves a target registry name.

    Returns:
        dict[str, PromptTarget]: The resolved targets by role.

    Raises:
        ValueError: If a role is unknown, a required role has no target, or a needed target isn't registered.
    """
    _check_target_roles(adapter=adapter, targets=targets)
    roles = adapter.get_roles_to_run(request=request, checkpoint=checkpoint)
    resolved: dict[str, PromptTarget] = {}
    for role, name in targets.items():
        if role not in roles:
            continue
        target = target_lookup(name)
        if target is None:
            raise ValueError(f"Target '{name}' isn't registered.")
        resolved[role] = target
    return resolved


async def read_recorded_request_async(
    *, memory: MemoryInterface, adapters: Mapping[str, PromptGenerationAdapter], dataset_name: str
) -> tuple[str, dict[str, Any]] | None:
    """
    Read the generation request a stored dataset's newest objective records.

    Args:
        memory (MemoryInterface): Memory that stores the dataset.
        adapters (Mapping[str, PromptGenerationAdapter]): The generators to ask, by name, in order.
        dataset_name (str): The stored dataset's name.

    Returns:
        tuple[str, dict[str, Any]] | None: The name of the first generator that recognizes the request and the
            request, or None when the newest objective records no generation settings.
    """
    examples = await memory.get_newest_objective_examples_async(dataset_names=[dataset_name])
    return recognize_recorded_request(adapters=adapters, seeds=examples.get(dataset_name, []))


def recognize_recorded_request(
    *, adapters: Mapping[str, PromptGenerationAdapter], seeds: Sequence[SeedRecord]
) -> tuple[str, dict[str, Any]] | None:
    """
    Find the generator that recognizes the generation request a dataset's newest objective example records.

    Args:
        adapters (Mapping[str, PromptGenerationAdapter]): The generators to ask, by name, in order.
        seeds (Sequence[SeedRecord]): The members of the example, as ``get_newest_objective_examples_async``
            returns them.

    Returns:
        tuple[str, dict[str, Any]] | None: The name of the first generator that recognizes the request and the
            request, or None when the example records no generation settings.
    """
    for name, adapter in adapters.items():
        request = adapter.request_from_seeds(seeds)
        if request is not None:
            return name, request
    return None


def lookup_registered_target(name: str) -> PromptTarget | None:
    """
    Find a target in the target registry.

    Args:
        name (str): The target registry name.

    Returns:
        PromptTarget | None: The target, or None if no target has that name.
    """
    target: PromptTarget | None = get_target_service().get_target_object(target_registry_name=name)
    return target


def _check_target_roles(*, adapter: PromptGenerationAdapter, targets: Mapping[str, str]) -> None:
    roles = {role.role: role for role in adapter.descriptor.target_roles}
    unknown = sorted(set(targets) - set(roles))
    if unknown:
        raise ValueError(f"The {adapter.descriptor.name} generator has no target roles {unknown}.")
    missing = sorted(role.label for role in roles.values() if role.required and role.role not in targets)
    if missing:
        raise ValueError(f"Choose a target for: {', '.join(missing)}.")
