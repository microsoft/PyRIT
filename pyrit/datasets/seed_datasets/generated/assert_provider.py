# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Write ASSERT seed groups, as a named seed dataset or for a scan."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, ClassVar

from pyrit.datasets.seed_datasets.generated.seed_group_generator import (
    NO_TARGET,
    PLACEHOLDER_OBJECTIVE,
    SeedGroupGenerator,
)
from pyrit.executor.promptgen import AssertGenerator, AssertGeneratorResult
from pyrit.models import (
    AssertGenerationCheckpoint,
    AssertGenerationConfig,
    AssertGroupMetadata,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pyrit.models import AttackSeedGroup, SeedGroupRequirements, SeedRecord
    from pyrit.prompt_target import PromptTarget


class AssertProvider(SeedGroupGenerator):
    """
    ASSERT seed groups from a generation result or a configured generator, as a dataset or for a scan.

    Reference: [@agarwal2026systematization]
    """

    GENERATOR_NAME: ClassVar[str] = "assert"

    def __init__(
        self,
        *,
        dataset_name: str | None = None,
        generator: AssertGenerator | None = None,
        config: AssertGenerationConfig | None = None,
        result: AssertGeneratorResult | None = None,
        targets: Mapping[str, PromptTarget] | None = None,
    ) -> None:
        """
        Select a result, or a config with what runs it.

        Args:
            dataset_name (str | None): Destination name, assigned to every seed of ``fetch_dataset_async``. A scan
                that takes this provider as its ``seed_groups`` doesn't need one.
            generator (AssertGenerator | None): Native strategy that runs the config.
            config (AssertGenerationConfig | None): Request, required with generator or targets.
            result (AssertGeneratorResult | None): Complete result, instead of a config.
            targets (Mapping[str, PromptTarget] | None): The target for each of ``AssertGenerator``'s roles, instead
                of a generator. ``check_targets`` says when one is missing or can't generate.

        Raises:
            ValueError: If the name or source combination is invalid.
        """
        super().__init__(dataset_name=dataset_name)
        if generator is not None and targets is not None:
            raise ValueError("Supply generator or targets, not both.")
        unknown = (targets or {}).keys() - {AssertGenerator.GENERATION_ROLE, AssertGenerator.RESEARCH_ROLE}
        if unknown:
            raise ValueError(f"AssertGenerator has no target roles {sorted(unknown)}.")
        has_writer = generator is not None or targets is not None
        if result is not None:
            if has_writer or config is not None:
                raise ValueError("Supply result or generator/config, not both.")
            result = AssertGeneratorResult.model_validate(result)
            config = result.config
        elif not has_writer or config is None:
            raise ValueError("Supply a complete result or both generator and config.")
        self._generator = generator
        self._targets = dict(targets or {})
        self._config = AssertGenerationConfig.model_validate(config)
        self._result = result
        self._count = self._config.group_count

    @classmethod
    def find_unsupported_reason(cls, requirements: SeedGroupRequirements) -> str | None:
        """
        Say why a scenario can't use ASSERT's seed groups: only a judge that reads each one's policy can score them.

        Returns:
            str | None: The reason, or None when the scenario requires that policy.
        """
        if any(check.objective_metadata_key == AssertGroupMetadata.METADATA_KEY for check in requirements.checks):
            return None
        return (
            "ASSERT also tests what its policy allows, so only a scan that judges by the policy can use it. "
            "Use foundry.assert_policy."
        )

    @property
    def count(self) -> int:
        """How many seed groups it writes."""
        return self._count

    def with_count(self, count: int) -> AssertProvider:
        """
        Copy this generator to write another number of seed groups. A supplied result gives its first ones.

        Returns:
            AssertProvider: The copy.
        """
        provider = copy.copy(self)
        provider._count = count
        if self._result is None:
            provider._config = self._config.model_copy(update={"group_count": count})
        return provider

    def check_settings(self) -> list[str]:
        """
        Say why it can't write with its settings, such as a count that the sampling method can't cover the policy with.

        The count is checked when the request has its own taxonomy. Otherwise a model decides the categories first.

        Returns:
            list[str]: The reasons. Empty when it can.
        """
        if self._result is None:
            # A model names the missing levels, but the request says how many there are.
            dimensions = AssertGenerator.build_placeholder_dimensions(config=self._config, text=PLACEHOLDER_OBJECTIVE)
            config = self._config.model_copy(update={"dimensions": dimensions})
            try:
                AssertGenerator.estimate(checkpoint=AssertGenerationCheckpoint(config=config))
            except ValueError as error:
                return [str(error)]
        return []

    def check_targets(self) -> list[str]:
        """
        Say why it can't write with its targets.

        Returns:
            list[str]: The reasons. Empty when it can.
        """
        if self._result is not None:
            return []
        if self._generator is None:
            if AssertGenerator.GENERATION_ROLE not in self._targets:
                return [NO_TARGET]
            errors = [
                f"{role.capitalize()} target: {error}"
                for role, target in self._targets.items()
                for error in AssertGenerator.TARGET_REQUIREMENTS.check(target=target)
            ]
            if errors:
                return errors
        try:
            self._get_generator().validate_config(config=self._config)
        except ValueError as error:
            return [str(error)]
        return []

    def build_placeholder(self) -> AttackSeedGroup:
        """
        Build a seed group like those it writes: the prompts that the request asks for, and a policy to judge by.

        Returns:
            AttackSeedGroup: The seed group.
        """
        return AssertGenerator.build_placeholder(config=self._config, text=PLACEHOLDER_OBJECTIVE)

    async def generate_async(self) -> list[AttackSeedGroup]:
        """
        Write new seed groups, or copy the supplied result's. They belong to no dataset, and nothing is stored.

        Returns:
            list[AttackSeedGroup]: The seed groups. Each records the policy it was written for.
        """
        result = await self._get_result_async()
        return [seed_group.model_copy(deep=True) for seed_group in result.seed_groups[: self._count]]

    def _get_generator(self) -> AssertGenerator:
        if self._generator is not None:
            return self._generator
        if AssertGenerator.GENERATION_ROLE not in self._targets:
            raise ValueError(NO_TARGET)
        return AssertGenerator(
            target=self._targets[AssertGenerator.GENERATION_ROLE],
            research_target=self._targets.get(AssertGenerator.RESEARCH_ROLE),
        )

    async def _get_result_async(self) -> AssertGeneratorResult:
        if self._result is not None:
            return AssertGeneratorResult.model_validate(self._result)
        result = await self._get_generator().execute_async(config=self._config)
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
