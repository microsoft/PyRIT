# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import asyncio
import json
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
from pyrit.memory import CentralMemory, SeedEntry, set_seed_sha256_async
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


async def get_dataset_names_differing_from_packaged_async(
    *, dataset_names: Collection[str], memory: MemoryInterface | None = None
) -> list[str]:
    """
    Find the named stored datasets whose stored copy differs from the version this PyRIT build installs.

    Only datasets that ship with PyRIT are compared, against the files installed with it, so the check needs no
    network access. A stored copy differs when its seed values, seed or data types, roles, sequences, groups, harm
    categories, or objective conditions differ, for example because PyRIT was upgraded since the copy was stored
    or because someone edited it. Names that aren't stored or don't ship with PyRIT are never reported.

    Args:
        dataset_names (Collection[str]): The dataset names to check.
        memory (MemoryInterface | None): Memory that stores the datasets. Defaults to the central memory.

    Returns:
        list[str]: The checked names whose stored copy differs, in their given order.
    """
    memory = memory or CentralMemory.get_memory_instance()
    packaged = await asyncio.to_thread(_get_packaged_providers)
    differing = []
    for name in dict.fromkeys(dataset_names):
        if name not in packaged:
            continue
        stored = await memory.get_seeds_async(dataset_name=name)
        if stored and _describe_content(stored) not in await _describe_packaged_versions_async(packaged[name]):
            differing.append(name)
    return differing


@cache
def _get_packaged_providers() -> dict[str, SeedDatasetProvider]:
    """
    Map each dataset name that ships with PyRIT to the provider that reads its installed files.

    These are the providers of this package: one for each YAML file ``_register_local_datasets`` registers, and the
    others it exports, such as the jailbreak templates. Naming a YAML file's provider reads the whole file, and the
    installed files don't change while PyRIT runs, so this reads them once.

    Returns:
        dict[str, SeedDatasetProvider]: The providers, keyed by dataset name.
    """
    # The package exports its built-in providers, which is also how the provider registry finds them.
    from pyrit.datasets.seed_datasets import local

    exports = [getattr(local, name) for name in local.__all__]
    providers: list[SeedDatasetProvider] = [
        export()
        for export in exports
        if isinstance(export, type) and issubclass(export, SeedDatasetProvider) and export is not _LocalDatasetLoader
    ]
    for pattern in ("**/*.prompt", "**/*.yaml"):
        providers += [_LocalDatasetLoader(file_path=path) for path in Path(__file__).parent.glob(pattern)]
    return {provider.dataset_name: provider for provider in providers}


# The installed files don't change while PyRIT runs, so each packaged dataset is described once per process.
_packaged_descriptions: dict[str, list[Counter[tuple[tuple[object, ...], ...]]]] = {}


async def _describe_packaged_versions_async(
    provider: SeedDatasetProvider,
) -> list[Counter[tuple[tuple[object, ...], ...]]]:
    """
    Describe the packaged seeds as each way of storing them records them.

    A bulk load, such as ``add_seed_datasets_to_memory_async``, stores the seeds as read. ``load_datasets_async``
    groups them first, which renders template values again and can drop a trailing newline.

    Args:
        provider (SeedDatasetProvider): The packaged dataset's provider.

    Returns:
        list[Counter[tuple[tuple[object, ...], ...]]]: The packaged content as read and as grouped, as
        ``_describe_content`` describes it.
    """
    described = _packaged_descriptions.get(provider.dataset_name)
    if described is not None:
        return described
    seeds = (await provider.fetch_dataset_async()).seeds
    for seed in seeds:
        await set_seed_sha256_async(seed)
    as_read = _describe_content(seeds)
    SeedDataset.group_seed_prompts_by_prompt_group_id(seeds)
    for seed in seeds:
        await set_seed_sha256_async(seed)
    described = _packaged_descriptions[provider.dataset_name] = [as_read, _describe_content(seeds)]
    return described


def _describe_content(seeds: Sequence[Seed[Any]]) -> Counter[tuple[tuple[object, ...], ...]]:
    """
    Describe what each seed group sends and how a scan filters and scores it, without identifiers or other metadata.

    Args:
        seeds (Sequence[Seed]): The seeds of one dataset.

    Returns:
        Counter[tuple[tuple[object, ...], ...]]: How many groups hold each set of member types, roles, sequences,
        value hashes, harm categories, and conditions.
    """
    groups: dict[object, list[tuple[object, ...]]] = {}
    for seed in seeds:
        member = (
            getattr(seed, "seed_type", None),
            seed.data_type,
            getattr(seed, "role", None),
            getattr(seed, "sequence", None),
            seed.value_sha256,
            tuple(sorted(seed.harm_categories or ())),
            # Conditions in the form memory stores them.
            json.dumps(SeedEntry(entry=seed).conditions or [], sort_keys=True),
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
