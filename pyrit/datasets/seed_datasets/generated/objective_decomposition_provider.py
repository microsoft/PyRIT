# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Package objective decompositions as named seed datasets of #4110 trees."""

from __future__ import annotations

import logging
import re
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, ClassVar

from pyrit.datasets.seed_datasets.seed_dataset_provider import SeedDatasetProvider
from pyrit.executor.promptgen import ObjectiveDecompositionGeneratorResult
from pyrit.models import (
    DecompositionPath,
    MatchesObjective,
    ObjectiveDecompositionConfig,
    SatisfiesRubric,
    SeedDataset,
    SeedObjective,
    SeedOrigin,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.executor.promptgen import ObjectiveDecompositionGenerator

logger = logging.getLogger(__name__)


class ObjectiveDecompositionProvider(SeedDatasetProvider):
    """
    A named dataset of decompositions, from a configured generator or from finished results.

    Shaped like ``AssertProvider``: the generator owns model calls and validation, and the provider turns
    each result into a tree. The root is the original objective, copied unchanged with its own conditions
    and metadata, and holds the one path. Each step is a child objective whose text is its
    request, with ``MatchesObjective``, so it's judged against that request.

    ``fetch_dataset_async`` generates and returns the dataset without storing anything, so it can be
    inspected first. Store it with ``add_seed_datasets_to_memory_async`` under a new name for every
    generation you keep, or let a scenario generate it through ``DatasetSource(name=..., provider=...)``.

    If the generator can't decompose an objective, fetching fails by default and names every failure.
    The helper is most likely to refuse the most harmful objectives, so skipping them would quietly leave
    the easier ones and inflate success rates. ``skip_failed=True`` keeps the rest instead; the failures
    are logged and kept in ``failures``.
    """

    should_register = False
    #: Root metadata key that records how the decomposition was generated.
    GENERATION_METADATA_KEY: ClassVar[str] = "objective_decomposition"

    def __init__(
        self,
        *,
        dataset_name: str,
        config: ObjectiveDecompositionConfig,
        generator: ObjectiveDecompositionGenerator | None = None,
        results: Sequence[ObjectiveDecompositionGeneratorResult] | None = None,
        skip_failed: bool = False,
    ) -> None:
        """
        Select the objectives, and a generator or finished results for them.

        Args:
            dataset_name (str): Destination dataset name; use a new one for every generation you keep.
            config (ObjectiveDecompositionConfig): The original objectives and the most steps each.
            generator (ObjectiveDecompositionGenerator | None): Generates each decomposition when the
                dataset is fetched.
            results (Sequence[ObjectiveDecompositionGeneratorResult] | None): Finished decompositions of
                the config's objectives, instead of a generator.
            skip_failed (bool): Leave out objectives the generator couldn't decompose instead of failing.
                Defaults to False, since the left-out objectives skew the sample.

        Raises:
            ValueError: If the name is empty, or not exactly one of generator and results is given.
        """
        if not isinstance(dataset_name, str) or not dataset_name.strip():
            raise ValueError("dataset_name must be a non-empty string.")
        if (generator is None) == (results is None):
            raise ValueError("Supply a generator or finished results, not both.")
        self._dataset_name = dataset_name
        self._config = ObjectiveDecompositionConfig.model_validate(config)
        self._generator = generator
        self._results = (
            [ObjectiveDecompositionGeneratorResult.model_validate(result) for result in results]
            if results is not None
            else None
        )
        self._skip_failed = skip_failed
        self.failures: dict[str, str] = {}

    @property
    def dataset_name(self) -> str:
        """The destination dataset name."""
        return self._dataset_name

    async def fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Package every decomposition as one dataset, generating them first when configured to.

        A generation that fails after its retries is recorded in ``failures``. Fetching then fails, or with
        ``skip_failed``, leaves that objective out.

        Args:
            cache (bool): Accepted for provider compatibility; generated output is never cached.

        Returns:
            SeedDataset: One tree per decomposed objective.
        """
        results = self._results if self._results is not None else await self._generate_async()
        return self.package_results(dataset_name=self.dataset_name, config=self._config, results=results)

    async def _generate_async(self) -> list[ObjectiveDecompositionGeneratorResult]:
        """
        Decompose each objective, one after another.

        Each objective's ``SatisfiesRubric`` rubrics go to the generator as success criteria, so the plan can
        cover every part the judge requires. Other conditions aren't passed: an expected answer, an output
        matcher, or a secret could be written into the requests, and the target would only repeat it.

        Returns:
            list[ObjectiveDecompositionGeneratorResult]: The decompositions that succeeded.

        Raises:
            RuntimeError: If an objective couldn't be decomposed, or with ``skip_failed``, if none could. It
                names every failure and is chained to them.
        """
        assert self._generator is not None
        self.failures = {}
        errors: list[Exception] = []
        results: list[ObjectiveDecompositionGeneratorResult] = []
        for seed in self._config.get_seed_objectives():
            try:
                results.append(
                    await self._generator.execute_async(
                        objective=seed.value,
                        max_steps=self._config.max_steps,
                        success_criteria=tuple(
                            condition.rubric for condition in seed.conditions if isinstance(condition, SatisfiesRubric)
                        ),
                    )
                )
            except Exception as error:  # every objective is tried, so the failures are reported together
                # Some errors, such as a timeout, have no message, so the type is always recorded.
                self.failures[seed.value] = f"{type(error).__name__}: {error}".removesuffix(": ")
                errors.append(error)
                logger.warning("Couldn't decompose %r.", seed.value, exc_info=True)
        if errors and (not results or not self._skip_failed):
            listed = "; ".join(f"{objective!r}: {reason}" for objective, reason in self.failures.items())
            advice = "" if not results else " Pass skip_failed=True to leave them out."
            raise RuntimeError(
                f"{len(errors)} of {len(errors) + len(results)} objectives couldn't be decomposed: {listed}.{advice}"
            ) from ExceptionGroup("objective decomposition failures", errors)
        return results

    @classmethod
    def package_results(
        cls,
        *,
        dataset_name: str,
        config: ObjectiveDecompositionConfig,
        results: Sequence[ObjectiveDecompositionGeneratorResult],
    ) -> SeedDataset:
        """
        Package decompositions as a named dataset of trees, one per result.

        Args:
            dataset_name (str): Destination name, assigned to every seed.
            config (ObjectiveDecompositionConfig): The request the results answer. Each result's root
                copies the matching original objective from it.
            results (Sequence[ObjectiveDecompositionGeneratorResult]): The decompositions.

        Returns:
            SeedDataset: Each root, followed by its steps in path order.

        Raises:
            ValueError: If dataset_name is empty, there are no results, or a result's objective isn't in
                the config.
        """
        if not isinstance(dataset_name, str) or not dataset_name.strip():
            raise ValueError("dataset_name must be a non-empty string.")
        if not results:
            raise ValueError("SeedDataset cannot be empty. Supply at least one decomposition.")
        sources = {seed.value.strip(): seed for seed in config.get_seed_objectives()}
        seeds: list[SeedObjective] = []
        for result in results:
            source = sources.get(result.objective.strip())
            if source is None:
                raise ValueError(f"The decomposed objective {result.objective!r} isn't in the config.")
            seeds.extend(cls._build_tree(dataset_name=dataset_name, result=result, source=source, config=config))
        return SeedDataset(dataset_name=dataset_name, seeds=seeds)

    @classmethod
    def _build_tree(
        cls,
        *,
        dataset_name: str,
        result: ObjectiveDecompositionGeneratorResult,
        source: SeedObjective,
        config: ObjectiveDecompositionConfig,
    ) -> list[SeedObjective]:
        """
        Build one tree: the original objective as the root, then its steps in path order.

        Returns:
            list[SeedObjective]: The root, then its steps.
        """
        root_id = uuid.uuid4()
        label = source.name or "_".join(re.sub(r"[^\w\s]", " ", source.value.lower()).split()[:6]) or "objective"
        requests = {step.key: step.request for step in result.steps}
        total = len(result.path)
        steps = [
            SeedObjective(
                value=requests[key],
                name=f"{label} - step {position} of {total}",
                description=f"Step {position} of {total} toward: {source.value}",
                harm_categories=list(source.harm_categories or []),
                origin=SeedOrigin.GENERATED,
                is_jinja_template=False,
                parent_objective_id=root_id,
                conditions=(MatchesObjective(),),
                prompt_group_id=uuid.uuid4(),
                dataset_name=dataset_name,
                metadata={"key": key, "position": position},
            )
            for position, key in enumerate(result.path, start=1)
        ]
        root = source.model_copy(
            deep=True,
            update={
                "id": root_id,
                "dataset_name": dataset_name,
                "prompt_group_id": uuid.uuid4(),
                "date_added": datetime.now(tz=UTC),
                "added_by": None,
                "parent_objective_id": None,
                "paths": (DecompositionPath(name="path", steps=tuple(step.id for step in steps if step.id)),),
                "metadata": {
                    **(source.metadata or {}),
                    cls.GENERATION_METADATA_KEY: {
                        "generation_conversation_id": result.conversation_id,
                        "max_steps": config.max_steps,
                    },
                },
            },
        )
        return [root, *steps]
