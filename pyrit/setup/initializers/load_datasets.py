# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Load PyRIT's built-in datasets into memory, for example when a deployment starts."""

import asyncio
import logging
from typing import ClassVar, cast

from tqdm import tqdm

from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.common.azure_storage import redact_urls
from pyrit.datasets import SeedDatasetFilter, SeedDatasetProvider
from pyrit.memory import CentralMemory
from pyrit.models import DatasetFetchPolicy, Parameter
from pyrit.registry import ScenarioRegistry
from pyrit.scenario import DatasetConfiguration, DatasetSource
from pyrit.setup.pyrit_initializer import PyRITInitializer

logger = logging.getLogger(__name__)


class LoadDatasets(PyRITInitializer):
    """
    Load PyRIT's built-in datasets into memory.

    With no parameters, this loads the datasets the registered scenarios use by default. ``all`` selects
    every registered dataset instead, ``dataset_names`` the named datasets, and ``tags`` the datasets
    whose metadata matches the tags; set at most one of them. Only selected datasets that memory doesn't
    store yet are loaded, unless ``reload`` fetches them again and replaces their stored copies. A
    dataset that fails to load, for example because its credentials are missing, is logged and skipped
    so the rest still load.

    Datasets load one at a time, and none is kept after it's stored, so peak memory is one dataset:
    some built-in datasets, including multimedia ones, are very large.

    ``background`` starts the load as a task on the running event loop and returns at once, so a
    long-running server such as ``pyrit_backend`` doesn't wait for it to start. A short-lived process,
    such as a CLI command, may exit before the load finishes. Built-in datasets are each stored in one
    transaction, so an interrupted load loses at most the datasets in progress, and the next missing-only
    load fetches them again. One background load runs per process at a time.
    """

    _SELECTORS: tuple[str, ...] = ("all", "dataset_names", "tags")
    # Keeps the running background load referenced, so it isn't garbage collected, and limits it to one per process.
    _background_load: ClassVar[asyncio.Task[None] | None] = None

    @classmethod
    def supported_parameters(cls) -> list[Parameter]:
        """
        Declare the initializer parameters.

        Returns:
            list[Parameter]: Supported inputs and defaults.
        """
        return [
            Parameter(
                name="all",
                description="Load every registered dataset instead of the ones the registered scenarios use.",
                default=False,
                param_type=bool,
            ),
            Parameter(
                name="dataset_names",
                description="Load only these datasets instead of the ones the registered scenarios use.",
                default=[],
                param_type=list[str],
            ),
            Parameter(
                name="tags",
                description="Load the datasets whose metadata matches these tags instead.",
                default=[],
                param_type=list[str],
            ),
            Parameter(
                name="reload",
                description="Fetch the selected datasets again and replace their stored copies.",
                default=False,
                param_type=bool,
            ),
            Parameter(
                name="background",
                description=(
                    "Load in the background and return at once, for long-running servers such as pyrit_backend. "
                    "A short-lived CLI process may exit before the load finishes."
                ),
                default=False,
                param_type=bool,
            ),
        ]

    async def initialize_async(self) -> None:
        """
        Load the selected datasets, logging and skipping each one that fails.

        With ``background``, the selection is still checked first; then the load starts as a task and this
        returns without waiting for it.

        Raises:
            ValueError: If more than one of ``all``, ``dataset_names``, and ``tags`` is set, or a selected
                dataset has no registered provider. Nothing is fetched then.
        """
        names = await self._select_dataset_names_async()
        if not names:
            logger.warning("No datasets matched the requested selection")
            return
        if not self.params["background"]:
            await self._load_selection_async(names=names)
            return

        running = LoadDatasets._background_load
        if running is not None and not running.done():
            logger.info("A background dataset load is already running, so another one isn't started.")
            return
        LoadDatasets._background_load = asyncio.create_task(self._load_in_background_async(names=names))
        logger.info(f"Loading {len(names)} datasets in the background")

    async def _load_in_background_async(self, *, names: list[str]) -> None:
        """
        Load the selection as a background task, logging an error instead of raising it.

        Args:
            names (list[str]): The selected dataset names.
        """
        try:
            await self._load_selection_async(names=names)
        except Exception as error:
            logger.error(
                f"Background dataset loading stopped before it finished: {type(error).__name__}: "
                f"{redact_urls(str(error))}"
            )

    async def _load_selection_async(self, *, names: list[str]) -> None:
        """
        Load the selected datasets that need loading, then log what was loaded, kept, and skipped.

        Args:
            names (list[str]): The selected dataset names.
        """
        reload = self.params["reload"]
        stored = set() if reload else set(await CentralMemory.get_memory_instance().get_seed_dataset_names_async())
        to_load = [name for name in names if name not in stored]
        failed = await self._load_async(
            names=to_load, fetch=DatasetFetchPolicy.ALWAYS if reload else DatasetFetchPolicy.IF_MISSING
        )
        logger.info(
            f"Dataset loading finished. Loaded: {[name for name in to_load if name not in failed]}. "
            f"Already stored: {[name for name in names if name in stored]}. Failed: {failed}."
        )

    async def _select_dataset_names_async(self) -> list[str]:
        """
        Resolve the selection to registered dataset names.

        Returns:
            list[str]: The deduplicated dataset names to load.

        Raises:
            ValueError: If more than one selector is set, or a selected dataset has no registered provider.
        """
        selectors = [name for name in self._SELECTORS if self.params[name]]
        if len(selectors) > 1:
            raise ValueError(f"Set only one of {list(self._SELECTORS)} for load_datasets, not {selectors}.")

        registered = await SeedDatasetProvider.get_all_dataset_names_async()
        tags = cast("list[str]", self.params["tags"])
        if self.params["all"]:
            names = registered
        elif self.params["dataset_names"]:
            names = cast("list[str]", self.params["dataset_names"])
        elif tags:
            names = await SeedDatasetProvider.get_all_dataset_names_async(filters=SeedDatasetFilter(tags=set(tags)))
        else:
            names = await run_legacy_sync_async(self._scenario_default_dataset_names)

        unknown = [name for name in names if name not in registered]
        if unknown:
            raise ValueError(f"Datasets {unknown} have no registered provider. Registered datasets: {registered}")
        return list(dict.fromkeys(names))

    async def _load_async(self, *, names: list[str], fetch: DatasetFetchPolicy) -> list[str]:
        """
        Load the datasets one at a time, so one failure leaves the others unaffected.

        Each dataset goes through ``DatasetConfiguration.prepare_async``, the path the dataset API uses,
        and nothing here keeps it after it's stored, so memory holds one fetched dataset at a time.
        ``ALWAYS`` fetches it again from its provider without the cache and replaces its stored seeds in
        one transaction. Every name has a registered provider, so nothing is generated again with model calls.

        Args:
            names (list[str]): Registered dataset names to load.
            fetch (DatasetFetchPolicy): ``IF_MISSING`` to load missing datasets, ``ALWAYS`` to reload.

        Returns:
            list[str]: The names that failed to load.
        """
        if not names:
            return []
        failed: list[str] = []
        # The server launcher recognizes a slow startup preload by this progress text.
        with tqdm(total=len(names), desc="Loading datasets - this can take a few minutes", unit="dataset") as progress:
            for name in names:
                try:
                    await DatasetConfiguration(sources=[DatasetSource(name=name)]).prepare_async(fetch=fetch)
                except Exception as error:
                    logger.warning(f"Skipping dataset '{name}': {type(error).__name__}: {redact_urls(str(error))}")
                    failed.append(name)
                progress.update(1)
        return failed

    @staticmethod
    def _scenario_default_dataset_names() -> list[str]:
        """
        Collect the deduplicated default dataset names across all registered scenarios.

        Returns:
            list[str]: The deduplicated dataset names required by all registered scenarios.
        """
        registry = ScenarioRegistry.get_registry_singleton()

        all_default_datasets: list[str] = []
        for metadata in registry.get_all_registered_class_metadata():
            datasets = list(metadata.default_datasets)
            all_default_datasets.extend(datasets)
            logger.info(f"Scenario '{metadata.registry_name}' uses datasets: {datasets}")

        return list(dict.fromkeys(all_default_datasets))
