# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

from abc import abstractmethod

from pyrit.datasets.seed_datasets.seed_dataset_provider import SeedDatasetProvider
from pyrit.models import AttackSeedGroup, SeedDataset, SeedObjective

#: What ``check`` says of a generator that was given no target.
NO_TARGET = "No target is selected to write the seed groups."


class SeedGroupGenerator(SeedDatasetProvider):
    """
    A provider that writes new objectives, to store as a dataset or for a scan to run without storing one.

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

    @property
    @abstractmethod
    def count(self) -> int:
        """How many seed groups it writes."""

    @abstractmethod
    def check(self) -> list[str]:
        """
        Say why it can't write, from its settings and its target.

        Returns:
            list[str]: The reasons. Empty when it can.
        """

    @abstractmethod
    def _build_objective(self, value: str) -> SeedObjective:
        """
        Build one of the objectives it writes, without a dataset name.

        Returns:
            SeedObjective: The objective.
        """

    @abstractmethod
    async def _generate_objectives_async(self) -> list[SeedObjective]:
        """
        Write the objectives, without a dataset name.

        Returns:
            list[SeedObjective]: The new objectives.
        """

    def build_placeholder(self) -> AttackSeedGroup:
        """
        Build a seed group like those it writes, to check whether a scan can use them before it writes any.

        Returns:
            AttackSeedGroup: The seed group. Only its text is a placeholder.
        """
        return AttackSeedGroup(seeds=[self._build_objective("The objective is written when the scan launches.")])

    async def generate_async(self) -> list[AttackSeedGroup]:
        """
        Write new seed groups that belong to no dataset. Nothing is stored.

        Returns:
            list[AttackSeedGroup]: The seed groups.
        """
        return [AttackSeedGroup(seeds=[objective]) for objective in await self._generate_objectives_async()]

    async def fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Write a new dataset on every call. Nothing is stored.

        Args:
            cache (bool): Accepted because every provider takes it. What is written is never cached.

        Returns:
            SeedDataset: The objectives, with references to the conversation that wrote them.
        """
        name = self.dataset_name
        objectives = await self._generate_objectives_async()
        return SeedDataset(
            dataset_name=name, seeds=[objective.model_copy(update={"dataset_name": name}) for objective in objectives]
        )
