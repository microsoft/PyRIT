# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Load datasets from their providers into memory, where everything else reads them."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pyrit.datasets.seed_datasets.seed_dataset_provider import SeedDatasetProvider
from pyrit.memory import CentralMemory
from pyrit.memory.dataset_mutation import CHANGED_DURING_RELOAD, DatasetVersionConflictError
from pyrit.models import SeedDataset

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping, Sequence

    from pyrit.memory import MemoryInterface

# Seeds stored before loading moved here carry this attribution.
_ADDED_BY = "DatasetConfiguration"


class DatasetFetchError(RuntimeError):
    """Raised when a dataset's provider fails to fetch it, naming that dataset; the provider's error is the cause."""

    def __init__(self, message: str, *, dataset_name: str) -> None:
        """
        Initialize the error.

        Args:
            message (str): The error message.
            dataset_name (str): The dataset the provider failed to fetch.
        """
        super().__init__(message)
        self.dataset_name = dataset_name


class DatasetProviderError(ValueError):
    """Raised when a dataset has no provider to load it from, or its provider returns no seeds or another dataset's."""


@dataclass
class _DatasetWriter:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    users: int = 0


# Writers keyed by event loop, memory instance and dataset name. An entry lives only while it has users,
# and its lock is only ever awaited on the loop in its key.
_dataset_writers: dict[tuple[int, int, str], _DatasetWriter] = {}


@asynccontextmanager
async def _dataset_writer_async(*, memory: MemoryInterface, name: str) -> AsyncGenerator[None, None]:
    """
    Hold the right to load or reload one dataset in one memory, within this event loop.

    The key leaves out the provider, so two providers configured for the same name never write it
    at once. Holding a writer doesn't share data: each holder rechecks memory and fetches for itself.

    Args:
        memory (MemoryInterface): The memory the dataset is written to.
        name (str): The dataset name.

    Yields:
        None: While this caller is the only writer of the dataset.
    """
    key = (id(asyncio.get_running_loop()), id(memory), name)
    writer = _dataset_writers.setdefault(key, _DatasetWriter())
    writer.users += 1
    try:
        async with writer.lock:
            yield
    finally:
        writer.users -= 1
        if not writer.users:
            del _dataset_writers[key]


async def load_datasets_async(
    *,
    names: Sequence[str],
    providers: Mapping[str, SeedDatasetProvider] | None = None,
    reload: bool = False,
    memory: MemoryInterface | None = None,
) -> None:
    """
    Load the named datasets that memory doesn't store yet, or reload all of them.

    Every dataset is fetched and checked before any is stored, and each is stored in one transaction,
    so a failed reload keeps the stored copy. A reload also keeps a dataset that changed after the
    reload began, and raises.

    Loads of the same dataset in the same memory take turns. A caller that waited skips a missing
    dataset another caller stored meanwhile. A reload that waited raises if the dataset changed while
    it waited, including by another reload.

    Args:
        names (Sequence[str]): The datasets to load.
        providers (Mapping[str, SeedDatasetProvider] | None): Providers to use instead of the registered
            ones, keyed by dataset name.
        reload (bool): Fetch every named dataset again, without the cache, and replace its stored copy.
        memory (MemoryInterface | None): The memory to load into. Defaults to the central memory.

    Raises:
        DatasetProviderError: If a dataset to load has no provider, or its provider returns no seeds or another
            dataset's.
        ValueError: If the fetched seeds don't form valid groups or objective trees.
        DatasetFetchError: If a provider fails to fetch a dataset.
        DatasetVersionConflictError: If a dataset changed while it was reloading.
    """
    if not names:
        return
    memory = memory or CentralMemory.get_memory_instance()
    to_load = await _find_providers_async(names=names, providers=providers, reload=reload, memory=memory)
    if not to_load:
        return
    versions: dict[str, str] = {}
    if reload:
        # Read before waiting for a turn, so a change saved during the wait counts too.
        versions = {name: await memory.get_dataset_version_async(dataset_name=name) for name in to_load}
    async with AsyncExitStack() as held:
        # One acquisition order keeps loads that share datasets from waiting on each other.
        for name in sorted(to_load):
            await held.enter_async_context(_dataset_writer_async(memory=memory, name=name))
        fetched = await _fetch_datasets_async(providers=to_load, reload=reload, memory=memory)
        if not reload:
            for dataset in fetched.values():
                await memory.add_seed_datasets_to_memory_async(datasets=[dataset], added_by=_ADDED_BY)
            return
        batches = {
            name: await memory.prepare_seed_batch_async(seeds=dataset.seeds, added_by=_ADDED_BY)
            for name, dataset in fetched.items()
        }
        if len(batches) > 1:
            # Each replacement checks its own dataset; this finds a change to any of them before the first.
            for name, version in versions.items():
                if await memory.get_dataset_version_async(dataset_name=name) != version:
                    raise DatasetVersionConflictError(CHANGED_DURING_RELOAD.format(name))
        for name, batch in batches.items():
            await memory.replace_prepared_seed_batch_async(
                dataset_name=name, batch=batch, expected_version=versions[name]
            )


async def find_missing_datasets_async(
    *,
    names: Sequence[str],
    providers: Mapping[str, SeedDatasetProvider] | None = None,
    memory: MemoryInterface | None = None,
) -> list[str]:
    """
    Find which of the named datasets ``load_datasets_async`` would load, without fetching or writing.

    Args:
        names (Sequence[str]): The dataset names to check.
        providers (Mapping[str, SeedDatasetProvider] | None): Providers to use instead of the registered
            ones, keyed by dataset name.
        memory (MemoryInterface | None): The memory to check. Defaults to the central memory.

    Returns:
        list[str]: The datasets that memory doesn't store, in the given order.

    Raises:
        DatasetProviderError: If a missing dataset has no provider.
    """
    if not names:
        return []
    memory = memory or CentralMemory.get_memory_instance()
    return list(await _find_providers_async(names=names, providers=providers, reload=False, memory=memory))


async def _find_providers_async(
    *,
    names: Sequence[str],
    providers: Mapping[str, SeedDatasetProvider] | None,
    reload: bool,
    memory: MemoryInterface,
) -> dict[str, SeedDatasetProvider]:
    """
    Find the given or registered provider of each dataset to load: the missing ones, or all for a reload.

    Returns:
        dict[str, SeedDatasetProvider]: The providers, keyed by dataset name, in the given order.

    Raises:
        DatasetProviderError: If a dataset to load has no provider.
    """
    stored_names = set() if reload else set(await memory.get_seed_dataset_names_async())
    to_load = [name for name in dict.fromkeys(names) if name not in stored_names]
    found = {name: provider for name, provider in (providers or {}).items() if name in to_load}
    unresolved = [name for name in to_load if name not in found]
    if unresolved:
        found.update(await SeedDatasetProvider.get_providers_by_name_async(dataset_names=unresolved))
    unavailable = [name for name in to_load if name not in found]
    if unavailable:
        raise DatasetProviderError(
            f"Datasets {unavailable} have no provider to reload them from."
            if reload
            else f"Datasets {unavailable} are missing and have no provider. Import them first, for example with "
            "memory.add_seed_datasets_to_memory_async(), or select others."
        )
    return {name: found[name] for name in to_load}


async def _fetch_datasets_async(
    *, providers: Mapping[str, SeedDatasetProvider], reload: bool, memory: MemoryInterface
) -> dict[str, SeedDataset]:
    """
    Fetch the datasets, while holding their writers, without writing.

    A missing dataset that another writer stored meanwhile is skipped, unless this is a reload.

    Returns:
        dict[str, SeedDataset]: The fetched datasets, keyed by dataset name.

    Raises:
        DatasetProviderError: If a provider returns no seeds or another dataset's.
        ValueError: If the fetched seeds don't form valid groups or objective trees.
        DatasetFetchError: If a provider fails to fetch a dataset; it names the dataset and the provider's
            error is its cause.
    """
    stored_names = set() if reload else set(await memory.get_seed_dataset_names_async())
    fetched: dict[str, SeedDataset] = {}
    for name, provider in providers.items():
        if name in stored_names:
            continue
        try:
            dataset = (
                await provider.fetch_dataset_async(cache=False) if reload else await provider.fetch_dataset_async()
            )
        except Exception as error:
            raise DatasetFetchError(
                f"Couldn't fetch dataset '{name}' from its provider: {type(error).__name__}: {error}",
                dataset_name=name,
            ) from error
        if (
            not dataset.seeds
            or dataset.dataset_name != name
            or any(seed.dataset_name != name for seed in dataset.seeds)
        ):
            raise DatasetProviderError(f"Provider for '{name}' must return non-empty seeds with that dataset name.")
        SeedDataset.group_seed_prompts_by_prompt_group_id(dataset.seeds)
        dataset.get_decomposition_tree()
        fetched[name] = dataset
    return fetched
