# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Refresh datasets already loaded into memory.

Re-fetches datasets that are present in ``CentralMemory`` from their registered providers and
replaces their stored seeds, so previously loaded copies pick up upstream changes such as
standardized harm categories, corrected metadata, or live threat-feed updates. This is the
maintenance twin of ``LoadDatasets``: it is opt-in and never runs on the scenario hot path.
"""

import logging
import textwrap
from datetime import UTC, datetime, timedelta

from pyrit.datasets import SeedDatasetProvider, load_datasets_async
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import Parameter
from pyrit.setup.pyrit_initializer import PyRITInitializer

logger = logging.getLogger(__name__)


class RefreshDatasets(PyRITInitializer):
    """
    Refresh datasets already loaded in memory from their registered providers.

    For each selected dataset that is present in memory and backed by a registered provider, this
    re-fetches the dataset with caching disabled and replaces its stored seeds. Selection can be
    narrowed with ``dataset_names``; a ``days`` threshold limits the refresh to datasets whose
    newest seed is older than ``days`` days (``days=0`` refreshes every selected dataset regardless
    of age).

    Datasets in memory that have no registered provider (for example custom, manually added ones)
    are skipped, since there is nothing to re-fetch.
    """

    DEFAULT_DAYS: int = 30

    @property
    def description(self) -> str:
        """A description of this initializer."""
        return textwrap.dedent(
            """
                Refreshes datasets already present in memory by re-fetching them from their
                registered providers with caching disabled and replacing their stored seeds. Use
                days to refresh only datasets whose newest seed is older than N days (days=0
                refreshes all selected datasets); use dataset_names to narrow the selection.

                Note: this is intended for periodic maintenance, not the scenario hot path. It only
                refreshes datasets that are already in memory and backed by a registered provider.
            """
        ).strip()

    @property
    def required_env_vars(self) -> list[str]:
        """The list of required environment variables."""
        return []

    @classmethod
    def supported_parameters(cls) -> list[Parameter]:
        """
        Declare the initializer parameters.

        Returns:
            list[Parameter]: Supported inputs and defaults.
        """
        return [
            Parameter(
                name="days",
                description=(
                    "Refresh only datasets whose newest seed is older than this many days. "
                    "0 refreshes every selected dataset regardless of age."
                ),
                default=cls.DEFAULT_DAYS,
                param_type=int,
            ),
            Parameter(
                name="dataset_names",
                description="Explicit dataset names to refresh; refreshes all in-memory datasets if omitted.",
                default=[],
                param_type=list[str],
            ),
        ]

    async def initialize_async(self) -> None:
        """
        Refresh the selected stale datasets, isolating per-dataset failures.

        Raises:
            ValueError: If the age limit is negative.
        """
        days = self.params["days"]
        if days < 0:
            raise ValueError("'days' must be non-negative")
        memory = CentralMemory.get_memory_instance()

        names_in_memory = set(await memory.get_seed_dataset_names_async())
        if not names_in_memory:
            logger.warning("No datasets in memory to refresh")
            return

        candidates = await self._select_candidates_async(names_in_memory=names_in_memory)
        if not candidates:
            logger.warning("No datasets matched the requested selection")
            return

        refreshed: list[str] = []
        up_to_date: list[str] = []
        failed: list[str] = []
        for name in candidates:
            if not (await self._is_stale_async(memory=memory, dataset_name=name, days=days)):
                up_to_date.append(name)
                continue
            try:
                await load_datasets_async(names=[name], reload=True, memory=memory)
                refreshed.append(name)
            except Exception as exc:  # isolate one dataset's failure from the rest
                logger.warning(f"Skipping refresh for dataset '{name}': {exc}")
                failed.append(name)

        logger.info(f"Refresh complete: {len(refreshed)} refreshed, {len(up_to_date)} up-to-date, {len(failed)} failed")

    async def _select_candidates_async(self, *, names_in_memory: set[str]) -> list[str]:
        """
        Resolve which in-memory datasets to consider for refresh.

        With explicit ``dataset_names``, only those are considered; otherwise every in-memory
        dataset that has a registered provider is considered. Names that are not in memory or have
        no registered provider are skipped with a log message.

        Args:
            names_in_memory (set[str]): The dataset names currently present in memory.

        Returns:
            list[str]: The dataset names to evaluate for staleness.
        """
        dataset_names = self.params.get("dataset_names", [])
        registered = set(await SeedDatasetProvider.get_all_dataset_names_async())

        if dataset_names:
            candidates: list[str] = []
            for name in dict.fromkeys(dataset_names):
                if name not in names_in_memory:
                    logger.warning(f"Skipping '{name}': not present in memory")
                elif name not in registered:
                    logger.warning(f"Skipping '{name}': no registered provider to refresh from")
                else:
                    candidates.append(name)
            return candidates

        selected: list[str] = []
        for name in sorted(names_in_memory):
            if name in registered:
                selected.append(name)
            else:
                logger.debug(f"Skipping '{name}': no registered provider to refresh from")
        return selected

    async def _is_stale_async(self, *, memory: MemoryInterface, dataset_name: str, days: int) -> bool:
        """
        Determine whether a dataset is stale enough to refresh.

        Args:
            memory (MemoryInterface): The memory instance to read existing seeds from.
            dataset_name (str): The dataset to evaluate.
            days (int): The staleness threshold in days; 0 always refreshes.

        Returns:
            bool: True if the dataset should be refreshed, otherwise False.
        """
        if days == 0:
            return True

        seeds = await memory.get_seeds_async(dataset_name=dataset_name)
        newest = max((seed.date_added for seed in seeds if seed.date_added is not None), default=None)
        if newest is None:
            return True

        cutoff = datetime.now(tz=UTC) - timedelta(days=days)
        return newest <= cutoff
