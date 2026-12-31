# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

from abc import abstractmethod

from pyrit.datasets.seed_datasets.seed_dataset_provider import SeedDatasetProvider
from pyrit.models import AttackSeedGroup, SeedDataset, SeedGroupRequirements

#: What ``check_targets`` says of a generator that was given no target.
NO_TARGET = "No target is selected to write the seed groups."

#: The objective of a placeholder.
PLACEHOLDER_OBJECTIVE = "The objective is written when the scan launches."


class SeedGroupGenerator(SeedDatasetProvider):
    """
    A provider that writes new seed groups, to store as a dataset or for a scan to run without storing one.

    Give it to a scan as ``seed_groups``. The scan calls ``generate_async`` when it launches. Until then it only asks
    what the other members say, and they never call a model.
    """

    should_register = False

    def __init__(self, *, dataset_name: str | None = None) -> None:
        """
        Set the dataset's name.

        Args:
            dataset_name (str | None): The dataset that ``fetch_dataset_async`` returns. A scan doesn't need one.

        Raises:
            ValueError: If the name is empty.
        """
        if dataset_name is not None and (not isinstance(dataset_name, str) or not dataset_name.strip()):
            raise ValueError("dataset_name must be a non-empty string.")
        self._dataset_name = dataset_name

    @property
    def dataset_name(self) -> str:
        """
        The dataset's name.

        Raises:
            ValueError: If it has none.
        """
        if self._dataset_name is None:
            raise ValueError("Set dataset_name to store what this generator writes as a dataset.")
        return self._dataset_name

    @classmethod
    def find_unsupported_reason(cls, requirements: SeedGroupRequirements) -> str | None:
        """
        Say why a scenario can't use this generator, even if its techniques can send what it writes.

        Args:
            requirements (SeedGroupRequirements): What the scenario needs from every seed group.

        Returns:
            str | None: The reason, or None when it can. By default, any scenario can.
        """
        return None

    @property
    @abstractmethod
    def count(self) -> int:
        """How many seed groups it writes."""

    @abstractmethod
    def with_count(self, count: int) -> SeedGroupGenerator:
        """
        Copy this generator to write another number of seed groups. A scan with a smaller maximum uses the copy.

        Args:
            count (int): How many seed groups the copy writes.

        Returns:
            SeedGroupGenerator: The copy.
        """

    @abstractmethod
    def check_settings(self) -> list[str]:
        """
        Say why it can't write with its settings, whatever target it has.

        Returns:
            list[str]: The reasons. Empty when it can.
        """

    @abstractmethod
    def check_targets(self) -> list[str]:
        """
        Say why it can't write with its targets.

        Returns:
            list[str]: The reasons. Empty when it can.
        """

    @abstractmethod
    def build_placeholder(self) -> AttackSeedGroup:
        """
        Build a seed group like those it writes, to check whether a scan can use them before it writes any.

        Returns:
            AttackSeedGroup: The seed group. Only its text is a placeholder.
        """

    @abstractmethod
    async def generate_async(self) -> list[AttackSeedGroup]:
        """
        Write new seed groups that belong to no dataset. Nothing is stored.

        Returns:
            list[AttackSeedGroup]: The seed groups.
        """

    async def fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Write a new dataset on every call. Nothing is stored.

        Args:
            cache (bool): Accepted because every provider takes it. What is written is never cached.

        Returns:
            SeedDataset: The seeds of every seed group.
        """
        name = self.dataset_name
        seeds = [seed for seed_group in await self.generate_async() for seed in seed_group.seeds]
        return SeedDataset(dataset_name=name, seeds=[seed.model_copy(update={"dataset_name": name}) for seed in seeds])
