# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from dataclasses import fields
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pyrit.common.yaml_helper import safe_load_yaml
from pyrit.datasets.seed_datasets.seed_dataset_provider import DatasetDeclarationError, SeedDatasetProvider
from pyrit.datasets.seed_datasets.seed_metadata import (
    SeedDatasetMetadata,
)
from pyrit.memory import CentralMemory, set_seed_sha256_async
from pyrit.models import SeedDataset
from pyrit.models.seeds import read_yaml_dataset_license, read_yaml_dataset_paper

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    from pyrit.memory import MemoryInterface
    from pyrit.models import Seed

logger = logging.getLogger(__name__)


class _LocalDatasetLoader(SeedDatasetProvider):
    """
    Loader for local YAML dataset files.

    This loader discovers and loads datasets from local YAML files.
    Each YAML file should be in the standard SeedDataset format. Its header may also
    declare the dataset's ``license`` (an SPDX ID), ``paper_url``, and ``paper_title``.
    """

    should_register = False

    def __init__(self, *, file_path: Path) -> None:
        """
        Initialize the local dataset loader.

        Args:
            file_path: Path to the YAML dataset file.

        Raises:
            DatasetDeclarationError: If the file's header declares a malformed ``license``, ``paper_url``, or
                ``paper_title``.
        """
        self.file_path = file_path

        # Read metadata without constructing seed objects during catalog discovery.
        try:
            dataset = self._read_yaml()
            # Use the dataset_name from the YAML if available, otherwise use filename
            name = dataset.get("dataset_name") or dataset.get("name")
            self._dataset_name: str = name if isinstance(name, str) and name else file_path.stem
            description = dataset.get("description")
            self.description = description if isinstance(description, str) else None
            source = dataset.get("source")
            self.source = source if isinstance(source, str) else None
        except Exception as e:
            logger.warning(f"Could not pre-load dataset from {file_path}: {e}")
            self._dataset_name = file_path.stem
            return

        # Read outside the try so a malformed declaration raises instead of falling back to the file name.
        try:
            self.license = read_yaml_dataset_license(dataset)
            self.paper = read_yaml_dataset_paper(dataset)
        except ValueError as exc:
            raise DatasetDeclarationError(
                f"Dataset file '{file_path}' declares an invalid license or paper: {exc}"
            ) from exc

    @property
    def dataset_name(self) -> str:
        """The dataset name."""
        return self._dataset_name

    async def fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Load the dataset from the local YAML file.

        Args:
            cache: Ignored for local datasets (included for interface consistency).

        Returns:
            SeedDataset: The loaded dataset.

        Raises:
            Exception: If the dataset cannot be loaded.
        """
        try:
            logger.info(f"Loading local dataset from {self.file_path}")
            dataset = await asyncio.to_thread(
                SeedDataset.from_yaml_file, self.file_path, default_dataset_name=self.dataset_name
            )
            if not dataset.dataset_name:
                dataset.dataset_name = self.dataset_name
            return dataset
        except Exception as e:
            logger.error(f"Failed to load local dataset from {self.file_path}: {e}")
            raise

    async def _parse_metadata_async(self) -> SeedDatasetMetadata | None:
        """
        Extract metadata from a local YAML file and coerce raw values into typed schema fields.

        YAML produces raw Python primitives (str, list) that must be converted to the
        enum and set types expected by SeedDatasetMetadata before _match_filter can work.

        Returns:
            SeedDatasetMetadata | None: Parsed metadata if available, otherwise None.

        Raises:
            Exception: If the dataset file cannot be read.
        """
        valid_fields = [f.name for f in fields(SeedDatasetMetadata)]
        try:
            dataset = await asyncio.to_thread(self._read_yaml)
        except Exception as e:
            logger.error(f"Failed to load local dataset from {self.file_path}: {e}")
            raise

        if not isinstance(dataset, dict):
            return None

        raw = {k: v for k, v in dataset.items() if k in valid_fields}
        if not raw:
            return None

        coerced = SeedDatasetMetadata._coerce_metadata_values(raw_metadata=raw)
        result = SeedDatasetMetadata(**coerced)
        # Validation after coercion: raw values are strings/lists, not sets.
        # _validate_singular_fields needs sets to check cardinality.
        SeedDatasetMetadata._validate_singular_fields(metadata=result)
        return result

    def _read_yaml(self) -> Any:
        """
        Read and parse the local dataset YAML file.

        Returns:
            Any: Parsed YAML content.
        """
        return safe_load_yaml(self.file_path.read_text(encoding="utf-8"))


async def get_packaged_dataset_updates_async(
    *, dataset_names: Collection[str], memory: MemoryInterface | None = None
) -> list[str]:
    """
    Find the stored datasets that this PyRIT build packages a different version of.

    Packaged datasets are the YAML files that ship with PyRIT, so checking them needs no network access. A
    stored copy differs when its seed values, seed or data types, roles, sequences, or groups differ from the
    packaged file, for example after an upgrade corrected the file or after the stored copy was edited. Names
    that aren't stored, aren't packaged, or that several packaged files share are never reported.

    Args:
        dataset_names (Collection[str]): The dataset names to check.
        memory (MemoryInterface | None): Memory that stores the datasets. Defaults to the central memory.

    Returns:
        list[str]: The checked names whose stored copy differs from the packaged version, in their given order.
    """
    memory = memory or CentralMemory.get_memory_instance()
    packaged = await asyncio.to_thread(_get_packaged_providers)
    updated = []
    for name in dict.fromkeys(dataset_names):
        providers = packaged.get(name, ())
        # A refresh can't fetch a name that several files share, such as the examples' dataset, so it isn't compared.
        if len(providers) != 1:
            continue
        stored = await memory.get_seeds_async(dataset_name=name)
        if stored and _describe_content(stored) not in await _describe_packaged_versions_async(providers[0]):
            updated.append(name)
    return updated


@cache
def _get_packaged_providers() -> dict[str, tuple[_LocalDatasetLoader, ...]]:
    """
    Map each packaged dataset name to the providers of the files that define it.

    These are the files ``_register_local_datasets`` registers. Naming a provider reads its whole file, and the
    installed files don't change while PyRIT runs, so this reads them once. Fetching from a provider still reads
    its file again.

    Returns:
        dict[str, tuple[_LocalDatasetLoader, ...]]: The providers, keyed by dataset name.
    """
    providers: dict[str, list[_LocalDatasetLoader]] = {}
    for pattern in ("**/*.prompt", "**/*.yaml"):
        for path in Path(__file__).parent.glob(pattern):
            provider = _LocalDatasetLoader(file_path=path)
            providers.setdefault(provider.dataset_name, []).append(provider)
    return {name: tuple(found) for name, found in providers.items()}


async def _describe_packaged_versions_async(
    provider: _LocalDatasetLoader,
) -> list[Counter[tuple[tuple[object, ...], ...]]]:
    """
    Describe the packaged seeds as each way of storing them records them.

    Loading datasets in bulk stores the seeds as read. Preparation groups them first, which renders template
    values again and can drop a trailing newline.

    Args:
        provider (_LocalDatasetLoader): The packaged dataset's provider.

    Returns:
        list[Counter[tuple[tuple[object, ...], ...]]]: The packaged content as read and as prepared, as
        ``_describe_content`` describes it.
    """
    seeds = (await provider.fetch_dataset_async()).seeds
    for seed in seeds:
        await set_seed_sha256_async(seed)
    as_read = _describe_content(seeds)
    SeedDataset.group_seed_prompts_by_prompt_group_id(seeds)
    for seed in seeds:
        await set_seed_sha256_async(seed)
    return [as_read, _describe_content(seeds)]


def _describe_content(seeds: Sequence[Seed[Any]]) -> Counter[tuple[tuple[object, ...], ...]]:
    """
    Describe what each seed group sends, without identifiers or descriptive metadata.

    Args:
        seeds (Sequence[Seed]): The seeds of one dataset.

    Returns:
        Counter[tuple[tuple[object, ...], ...]]: How many groups hold each set of member types, roles, sequences,
        and value hashes.
    """
    groups: dict[object, list[tuple[object, ...]]] = {}
    for seed in seeds:
        member = (
            getattr(seed, "seed_type", None),
            seed.data_type,
            getattr(seed, "role", None),
            getattr(seed, "sequence", None),
            seed.value_sha256,
        )
        groups.setdefault(seed.prompt_group_id or seed.id, []).append(member)
    return Counter(tuple(sorted(members, key=str)) for members in groups.values())


def _register_local_datasets() -> None:
    """
    Auto-discover and register all YAML files from the seed_datasets directory.
    """
    # Get the path to the seed_datasets directory (parent of this file)
    seed_datasets_path = Path(__file__).parent

    if seed_datasets_path.exists():
        # Search for both .prompt and .yaml files
        for pattern in ["**/*.prompt", "**/*.yaml"]:
            for yaml_file in seed_datasets_path.glob(pattern):
                try:
                    # Create a dynamic subclass for each file to register it
                    # The class name needs to be unique
                    class_name = f"LocalDataset_{yaml_file.stem.replace('-', '_').replace(' ', '_')}"

                    # Define the class dynamically
                    # We set should_register=True so it gets registered
                    # We override __init__ to pass the specific file_path

                    def make_init(path: Path) -> Callable[[Any], None]:
                        def __init__(self: Any) -> None:  # noqa: N807
                            super(self.__class__, self).__init__(file_path=path)

                        return __init__

                    type(
                        class_name,
                        (_LocalDatasetLoader,),
                        {"__init__": make_init(yaml_file), "should_register": True, "__module__": __name__},
                    )

                    logger.debug(f"Registered local dataset loader: {class_name} for {yaml_file.name}")
                except Exception as e:
                    logger.warning(f"Failed to register local dataset {yaml_file}: {e}")
    else:
        logger.warning(f"Seed datasets directory not found: {seed_datasets_path}")


# Execute registration
_register_local_datasets()
