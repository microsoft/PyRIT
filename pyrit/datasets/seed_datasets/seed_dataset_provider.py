# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import importlib
import inspect
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import asdict
from dataclasses import fields as dc_fields
from traceback import walk_tb
from typing import Any, ClassVar
from urllib.parse import urlsplit

from pydantic import TypeAdapter, ValidationError
from tqdm import tqdm

from pyrit.common import print_deprecation_message
from pyrit.common.task_utils import gather_with_cleanup_async
from pyrit.datasets.seed_datasets.seed_metadata import (
    SeedDatasetDescriptor,
    SeedDatasetFilter,
    SeedDatasetLoadTime,
    SeedDatasetMetadata,
)
from pyrit.models import DatasetLicense, DatasetPaper, SeedDataset
from pyrit.models.dataset_provider import _LICENSE_URL_REMOVED_IN

logger = logging.getLogger(__name__)

# A bibliography citation such as "[@mazeika2024harmbench]", which the documentation site resolves.
_CITATION = re.compile(r"\s*\[@[^\]]*\]")
# What remains of a line that only cited sources, such as "Reference:" or "- Paper:".
_CITATION_LABEL = re.compile(r"\s*(?:-\s*)?(?:(?:References?|Papers?)\s*:)?\s*[.,;]*\s*", re.IGNORECASE)
# A blank line between docstring paragraphs.
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")
# The first line of a docstring section whose facts the descriptor states itself, as its paper and license.
_FACT_SECTION = re.compile(r"[ \t]*(?:References?|Papers?|License)[ \t]*:")
# Blank lines left where a section was removed between two paragraphs.
_EXTRA_BLANK_LINES = re.compile(r"\n(?:[ \t]*\n){2,}")


def _docstring_text(provider_class: type) -> str:
    """
    Read the parts of a provider's docstring that describe its data.

    A leading "Loader for ..." paragraph describes the code, so it is dropped up to the first blank line, which takes a
    wrapped "Loader for" sentence with it. A "Reference:", "References:", "Paper:", or "License:" section is dropped
    from that line to the end of its paragraph, because the descriptor's paper and license state those facts;
    paragraphs after it, such as warnings, stay.

    Returns:
        str: The remaining docstring text.
    """
    text = inspect.cleandoc(provider_class.__doc__ or "")
    if text.startswith("Loader for"):
        paragraph_break = _PARAGRAPH_BREAK.search(text)
        text = text[paragraph_break.end() :] if paragraph_break else ""
    kept = []
    in_fact_section = False
    for line in text.splitlines():
        if _FACT_SECTION.match(line):
            in_fact_section = True
        elif not line.strip():
            in_fact_section = False
        if not in_fact_section:
            kept.append(line)
    return _EXTRA_BLANK_LINES.sub("\n\n", "\n".join(kept))


def _without_citations(text: str) -> str | None:
    """
    Remove citation keys, which only the documentation site resolves, and lines that held only them.

    Returns:
        str | None: The text, or None when nothing remains.
    """
    kept = []
    for line in text.splitlines():
        cleaned = _CITATION.sub("", line)
        if cleaned == line or not _CITATION_LABEL.fullmatch(cleaned):
            kept.append(cleaned)
    return "\n".join(kept).strip() or None


def _public_url(value: object) -> str | None:
    """
    Keep a link only when it is an https URL that exposes no credentials in user info, a query, or a fragment.

    Returns:
        str | None: The link, or None when it is not one.
    """
    if not isinstance(value, str):
        return None
    try:
        parsed = urlsplit(value)
        public = bool(
            parsed.scheme == "https"
            and parsed.hostname
            and not parsed.username
            and not parsed.password
            and not parsed.query
            and not parsed.fragment
        )
    except ValueError:
        return None
    return value if public else None


def _description_error_context(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['type']}"
            for error in exc.errors(include_url=False, include_context=False, include_input=False)
        )
    return " -> ".join(f"{frame.f_code.co_name}:{line}" for frame, line in walk_tb(exc.__traceback__))


class SeedDatasetProvider(ABC):
    """
    Abstract base class for providing seed datasets with automatic registration.

    All concrete subclasses are automatically registered and can be discovered
    via get_all_providers() class method. This enables automatic discovery of
    both local and remote dataset providers.

    Subclasses must implement:
    - fetch_dataset_async(): Fetch and return the dataset as a SeedDataset
    - dataset_name property: Human-readable name for the dataset

    All subclasses also have a _metadata property that is optional to make
    dataset addition easier, but failing to complete it makes downstream
    analysis more difficult.

    Providers can declare ``source_url`` when their fetch source is a repository ID
    rather than a public URL. They declare ``license`` only when their source states one,
    and ``paper`` for the paper that introduces the dataset. Descriptor links, including the
    license's and the paper's, always pass the same public-URL checks.
    """

    _registry: dict[str, type["SeedDatasetProvider"]] = {}
    _METADATA_ADAPTER: ClassVar[TypeAdapter[SeedDatasetMetadata]] = TypeAdapter(SeedDatasetMetadata)
    load_time: SeedDatasetLoadTime = SeedDatasetLoadTime.UNINITIALIZED
    description: str | None = None
    source_url: str | None = None
    license: DatasetLicense | None = None
    paper: DatasetPaper | None = None
    # Deprecated: declare ``license``. TODO(PyRIT 1.5): Remove.
    license_url: ClassVar[str | None] = None
    access_url: ClassVar[str | None] = None
    required_environment_variables: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Automatically register non-abstract subclasses.

        This is called when a class inherits from SeedDatasetProvider. The
        keyword-only ``__init__`` contract is enforced via
        ``enforce_keyword_only_init`` before concrete providers are registered.
        A deprecated ``license_url`` becomes a license known only by its link, replacing an inherited license but not
        one the class declares itself.
        """
        super().__init_subclass__(**kwargs)
        # Local import to avoid a circular dependency at package init time.
        from pyrit.common import enforce_keyword_only_init

        enforce_keyword_only_init(cls, base_name="SeedDatasetProvider")
        if cls.__dict__.get("license_url") is not None:
            print_deprecation_message(
                old_item=f"{cls.__name__}.license_url",
                new_item=f"{cls.__name__}.license",
                removed_in=_LICENSE_URL_REMOVED_IN,
            )
            if "license" not in cls.__dict__:
                cls.license = DatasetLicense(name="License", url=cls.license_url)
        if not inspect.isabstract(cls) and getattr(cls, "should_register", True):
            SeedDatasetProvider._registry[cls.__name__] = cls
            logger.debug(f"Registered dataset provider: {cls.__name__}")

    @property
    @abstractmethod
    def dataset_name(self) -> str:
        """
        The human-readable name of the dataset.

        Returns:
            str: The dataset name (e.g., "HarmBench", "JailbreakBench JBB-Behaviors")
        """

    async def fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Fetch the dataset and return as a SeedDataset.

        Subclasses MUST override this method.

        Args:
            cache: Whether to cache the fetched dataset. Defaults to True.
                   Remote datasets will use DB_DATA_PATH for caching.

        Returns:
            SeedDataset: The fetched dataset with prompts.

        Raises:
            NotImplementedError: If the subclass does not override this method.
            Exception: If the dataset cannot be fetched or processed.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement fetch_dataset_async.")

    async def _parse_metadata_async(self) -> SeedDatasetMetadata | None:
        """
        Parse provider-specific metadata into the shared schema.

        Subclasses can override this to source metadata from class attributes,
        prompt files, or any other backing format. The default implementation
        returns None, which means metadata is not available for this provider.

        Returns:
            SeedDatasetMetadata | None: Parsed metadata for this provider, or None.
        """
        return None

    @classmethod
    def get_all_providers(cls) -> dict[str, type["SeedDatasetProvider"]]:
        """
        Get all registered dataset provider classes.

        Returns:
            dict[str, type[SeedDatasetProvider]]: Dictionary mapping class names to provider classes.
        """
        cls._materialize_builtin_providers()
        return cls._registry.copy()

    @classmethod
    async def get_providers_by_name_async(cls, *, dataset_names: list[str]) -> dict[str, "SeedDatasetProvider"]:
        """
        Resolve registered providers by name without parsing metadata or fetching seeds.

        Returns:
            dict[str, SeedDatasetProvider]: Matching providers; missing names are omitted.
        """
        return await asyncio.to_thread(cls._get_providers_by_name, dataset_names=dataset_names)

    @classmethod
    def _get_providers_by_name(cls, *, dataset_names: list[str]) -> dict[str, "SeedDatasetProvider"]:
        cls._materialize_builtin_providers()
        requested = set(dataset_names)
        providers: dict[str, SeedDatasetProvider] = {}
        for provider_class in cls._registry.values():
            provider = provider_class()
            name = provider.dataset_name
            if name not in requested:
                continue
            if name in providers:
                raise ValueError(f"Multiple registered providers have dataset name '{name}'.")
            providers[name] = provider
        return providers

    async def describe_async(self) -> SeedDatasetDescriptor:
        """
        Describe default provider metadata without fetching or materializing any seeds.

        Returns:
            Local provider facts and any available metadata.
        """
        metadata = None
        unavailable_reason = None
        try:
            parsed_metadata = await self._parse_metadata_async()
            if parsed_metadata is not None:
                # Validate field values, not just the unvalidated dataclass instance.
                validated_metadata = self._METADATA_ADAPTER.validate_python(asdict(parsed_metadata))
                SeedDatasetMetadata._validate_singular_fields(metadata=validated_metadata)
                metadata = validated_metadata
        except Exception as exc:
            unavailable_reason = "Provider metadata is unavailable."
            logger.warning(
                "Could not describe metadata for %s (%s): %s",
                type(self).__name__,
                type(exc).__name__,
                _description_error_context(exc),
            )
        source = self.source_url or getattr(self, "source", None)
        if not source and (hub_name := getattr(self, "HF_DATASET_NAME", None)):
            source = f"https://huggingface.co/datasets/{hub_name}"
        declared_license = self.license
        if declared_license is not None and declared_license.url is not None:
            declared_license = declared_license.model_copy(update={"url": _public_url(declared_license.url)})
        # A paper is only a link, so it goes with a link that isn't public.
        paper = self.paper if self.paper is not None and _public_url(self.paper.url) else None
        return SeedDatasetDescriptor(
            name=self.dataset_name,
            description=_without_citations(self.description or _docstring_text(type(self))),
            source_url=_public_url(source),
            license=declared_license,
            paper=paper,
            access_url=_public_url(self.access_url),
            required_environment_variables=self.required_environment_variables,
            metadata=metadata,
            unavailable_reason=unavailable_reason,
        )

    @classmethod
    async def get_all_dataset_descriptors_async(cls) -> dict[str, SeedDatasetDescriptor]:
        """
        Describe default configurations, isolating unsupported providers from catalog browsing.

        Returns:
            Descriptors indexed by the existing dataset names.
        """
        provider_classes = await asyncio.to_thread(cls.get_all_providers)
        descriptors = {}
        for provider_class in provider_classes.values():
            try:
                provider = await asyncio.to_thread(provider_class)
                descriptor = await provider.describe_async()
                if descriptor.name:
                    descriptors.setdefault(descriptor.name, descriptor)
            except Exception as exc:
                logger.warning(
                    "Default configuration unavailable for %s (%s): %s",
                    provider_class.__name__,
                    type(exc).__name__,
                    _description_error_context(exc),
                )
        return descriptors

    @classmethod
    async def get_all_dataset_names_async(cls, filters: SeedDatasetFilter | None = None) -> list[str]:
        """
        Get the names of all registered datasets.

        Args:
            filters (SeedDatasetFilter | None): List of filters to apply.

        Returns:
            list[str]: List of dataset names from all registered providers.

        Raises:
            ValueError: If no providers are registered or if providers cannot be instantiated.

        Example:
            >>> names = await SeedDatasetProvider.get_all_dataset_names_async()
            >>> print(f"Available datasets: {', '.join(names)}")
        """
        cls._materialize_builtin_providers()
        dataset_names = set()
        for provider_class in cls._registry.values():
            try:
                # Instantiate to get dataset name
                provider = provider_class()

                # Parser ensures a standard metadata format
                metadata = await provider._parse_metadata_async()

                if filters:
                    # "all" bypasses metadata filtering and returns every dataset
                    if filters.has_all_tag:
                        dataset_names.add(provider.dataset_name)
                        continue

                    # Datasets without metadata are skipped for all other filters
                    if not metadata:
                        continue

                    # Filters detected but no match -> don't add this dataset
                    if not cls._match_filter_to_metadata(metadata=metadata, dataset_filter=filters):
                        continue

                dataset_names.add(provider.dataset_name)
            except Exception as e:
                raise ValueError(f"Could not get dataset name from {provider_class.__name__}: {e}") from e
        return sorted(dataset_names)

    @classmethod
    def _match_filter_to_metadata(cls, *, metadata: SeedDatasetMetadata, dataset_filter: SeedDatasetFilter) -> bool:
        """
        Match a dataset's metadata against filter criteria.

        A dataset matches if ANY criterion in filters.criteria matches (OR across
        criteria). Within each criterion, ALL specified fields must match (AND
        across fields). Within each field:
        - strict_match=False: any overlap suffices (set intersection)
        - strict_match=True: all filter values must be present (filter is subset)

        Special tags:
        - "all": bypasses all filtering, returns True immediately.
        - "default": without strict_match, matches if the dataset has "default" tag.

        Args:
            metadata: The dataset's metadata.
            dataset_filter: The user-provided filter.

        Returns:
            Whether the metadata matches any criterion.
        """
        # "all" always bypasses
        if dataset_filter.has_all_tag:
            return True

        return any(
            cls._match_single_criterion(metadata=metadata, criterion=c, strict_match=dataset_filter.strict_match)
            for c in dataset_filter.criteria
        )

    @classmethod
    def _match_single_criterion(
        cls,
        *,
        metadata: SeedDatasetMetadata,
        criterion: SeedDatasetMetadata,
        strict_match: bool,
    ) -> bool:
        """
        Match a single SeedDatasetMetadata criterion against dataset metadata.

        Args:
            metadata: The dataset's real metadata.
            criterion: A single filter criterion.
            strict_match: Whether to require all filter values (AND) vs any overlap (OR).

        Returns:
            Whether the metadata satisfies this criterion.
        """
        # "default" shortcut (only without strict_match):
        # When the filter asks for "default" and the dataset has "default" in its
        # tags, match immediately. This lets "default" act as a curated-set marker
        # that bypasses other filter axes. With strict_match, "default" is treated
        # as a normal tag and must satisfy the full subset check.
        if (
            not strict_match
            and criterion.tags
            and "default" in criterion.tags
            and metadata.tags
            and "default" in metadata.tags
        ):
            return True

        for field in dc_fields(SeedDatasetMetadata):
            filter_vals = getattr(criterion, field.name)
            meta_vals = getattr(metadata, field.name)

            if filter_vals is None:
                continue

            # A requested axis cannot match metadata that does not declare it.
            if meta_vals is None:
                return False

            if strict_match:
                if filter_vals - meta_vals:
                    return False
            else:
                if not (filter_vals & meta_vals):
                    return False

        return True

    @classmethod
    async def fetch_datasets_async(
        cls,
        *,
        dataset_names: list[str] | None = None,
        cache: bool = True,
        max_concurrency: int = 5,
    ) -> list[SeedDataset]:
        """
        Fetch all registered datasets with optional filtering and caching.

        Datasets are fetched concurrently for improved performance.

        Args:
            dataset_names: Optional list of dataset names to fetch. If None, fetches all.
                          Names should match the dataset_name property of providers.
            cache: Whether to cache the fetched datasets. Defaults to True.
                   This uses DB_DATA_PATH for caching remote datasets.
            max_concurrency: Maximum number of datasets to fetch concurrently. Defaults to 5.
                            Set to 1 for fully sequential execution.

        Returns:
            list[SeedDataset]: List of all fetched datasets.

        Raises:
            ValueError: If any requested dataset_name does not exist.
            Exception: If any dataset fails to load.

        Example:
            >>> # Fetch all datasets
            >>> all_datasets = await SeedDatasetProvider.fetch_datasets_async()
            >>>
            >>> # Fetch specific datasets
            >>> specific = await SeedDatasetProvider.fetch_datasets_async(
            ...     dataset_names=["harmbench", "DarkBench"]
            ... )
        """
        cls._materialize_builtin_providers()

        # Validate dataset names if specified
        if dataset_names is not None:
            available_names = await cls.get_all_dataset_names_async()
            invalid_names = [name for name in dataset_names if name not in available_names]
            if invalid_names:
                raise ValueError(f"Dataset(s) not found: {invalid_names}. Available datasets: {available_names}")

        async def fetch_single_dataset_async(
            *, provider_name: str, provider_class: type["SeedDatasetProvider"]
        ) -> tuple[str, SeedDataset] | None:
            """
            Fetch a single dataset with error handling.

            Returns:
                tuple[str, SeedDataset] | None: Tuple of provider name and dataset, or None if filtered.
            """
            provider = provider_class()

            # Apply dataset name filter if specified
            if dataset_names is not None and provider.dataset_name not in dataset_names:
                logger.debug(f"Skipping {provider_name} - not in filter list")
                return None

            try:
                dataset = await provider.fetch_dataset_async(cache=cache)
            except Exception as exc:
                exc.add_note(f"Failed to fetch dataset {provider.dataset_name!r} using provider {provider_name}.")
                raise
            return (provider.dataset_name, dataset)

        # Create semaphore to limit concurrency
        semaphore = asyncio.Semaphore(max_concurrency)

        # Progress tracking
        total_count = len(cls._registry)
        pbar = tqdm(total=total_count, desc="Loading datasets - this can take a few minutes", unit="dataset")

        async def fetch_with_semaphore_async(
            *, provider_name: str, provider_class: type["SeedDatasetProvider"]
        ) -> tuple[str, SeedDataset] | None:
            """
            Enforce concurrency limit and update progress during dataset fetch.

            Returns:
                tuple[str, SeedDataset] | None: Tuple of provider name and dataset, or None if filtered.
            """
            async with semaphore:
                result = await fetch_single_dataset_async(provider_name=provider_name, provider_class=provider_class)
                pbar.update(1)
                return result

        # Fetch all datasets with controlled concurrency and progress bar
        fetches = [
            fetch_with_semaphore_async(provider_name=provider_name, provider_class=provider_class)
            for provider_name, provider_class in cls._registry.items()
        ]

        # A failed fetch cancels the others instead of leaving them running after this method raises.
        # The raise waits for the cancelled fetches to drain, and a download already running in a
        # thread cannot be interrupted, so a failure surfaces only after in-flight downloads finish.
        try:
            results = await gather_with_cleanup_async(fetches)
        finally:
            pbar.close()

        # Merge datasets with the same name
        datasets: dict[str, SeedDataset] = {}
        for result in results:
            # Skip None results (filtered datasets)
            if result is None:
                continue

            dataset_name, dataset = result

            if dataset_name in datasets:
                logger.info(f"Merging multiple sources for {dataset_name}.")

                existing_dataset = datasets[dataset_name]
                combined_seeds = list(existing_dataset.seeds) + list(dataset.seeds)
                existing_dataset.seeds = combined_seeds
            else:
                datasets[dataset_name] = dataset

        logger.info(f"Successfully fetched {len(datasets)} unique datasets from {len(cls._registry)} providers")
        return list(datasets.values())

    @classmethod
    def _materialize_builtin_providers(cls) -> None:
        """Import every built-in dataset provider into the provider registry."""
        for package_name in (
            "pyrit.datasets.seed_datasets.local",
            "pyrit.datasets.seed_datasets.remote",
        ):
            package = importlib.import_module(package_name)
            for export_name in package.__all__:
                getattr(package, export_name)
