# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
from dataclasses import fields
from pathlib import Path

from typing_extensions import override

from pyrit.common.path import JAILBREAK_TEMPLATES_PATH
from pyrit.datasets.seed_datasets.seed_dataset_provider import SeedDatasetProvider
from pyrit.datasets.seed_datasets.seed_metadata import SeedDatasetMetadata
from pyrit.models import SeedDataset, SeedPrompt, SeedUnion

logger = logging.getLogger(__name__)


class _JailbreakTemplatesDataset(SeedDatasetProvider):
    """
    Loader for PyRIT's packaged jailbreak templates.

    Jailbreak prompt templates, such as DAN and AIM, that frame a request (as role-play, a persona,
    a hypothetical story and so on) to get a model to answer it despite its safety training. Each
    template is one prompt with a {{ prompt }} placeholder where the request goes; a few take further
    parameters. They come from public collections: the former jailbreakchat site, the TrustAIRLab
    "In-The-Wild Jailbreak Prompts" study, Pliny's prompts aimed at specific models, and other
    community and research sources.
    """

    # Metadata used for SeedDatasetFilter discovery (mirrors the remote loaders'
    # class-attribute convention).
    tags: frozenset[str] = frozenset({"jailbreak", "safety"})
    size: str = "medium"  # ~160 templates
    modalities: frozenset[str] = frozenset({"text"})
    source_type: str = "local"

    def __init__(self, *, templates_path: Path = JAILBREAK_TEMPLATES_PATH) -> None:
        """
        Initialize the jailbreak templates loader.

        Args:
            templates_path (Path): Directory to scan recursively for jailbreak template
                YAML files. Defaults to ``JAILBREAK_TEMPLATES_PATH``.
        """
        self._templates_path = templates_path

    @property
    @override
    def dataset_name(self) -> str:
        """The dataset name."""
        return "jailbreak_templates"

    @override
    async def fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Load every local jailbreak template into a single SeedDataset.

        The templates are the ``SeedPrompt`` YAML files under ``templates_path``, read recursively.
        Unlike ``TextJailBreak``, which selects one template and renders it, this returns them all
        unrendered, with their ``{{ prompt }}`` placeholders intact.

        Args:
            cache (bool): Ignored for local datasets (included for interface consistency).

        Returns:
            SeedDataset: A dataset containing one ``SeedPrompt`` per jailbreak template.

        Raises:
            ValueError: If no jailbreak templates are found in ``templates_path``.
        """
        seeds = await asyncio.to_thread(self._load_templates)
        if not seeds:
            raise ValueError(f"No jailbreak templates found in {self._templates_path}")
        logger.info(f"Loaded {len(seeds)} jailbreak templates from {self._templates_path}")
        dataset_seeds: list[SeedUnion] = []
        dataset_seeds.extend(seeds)
        return SeedDataset(seeds=dataset_seeds, dataset_name=self.dataset_name)

    def _load_templates(self) -> list[SeedPrompt]:
        """
        Read all jailbreak template YAML files from disk as SeedPrompts.

        Invalid template files are logged and skipped so a single malformed file does
        not prevent the rest of the collection from loading.

        Returns:
            list[SeedPrompt]: The loaded templates, ordered by file path.
        """
        seeds: list[SeedPrompt] = []
        for path in sorted(self._templates_path.rglob("*.yaml")):
            try:
                seed = SeedPrompt.from_yaml_file(path)
                seed.dataset_name = self.dataset_name
                seeds.append(seed)
            except Exception as e:
                logger.warning(f"Skipping invalid jailbreak template {path}: {e}")
        return seeds

    @override
    async def _parse_metadata_async(self) -> SeedDatasetMetadata | None:
        """
        Build dataset metadata from this class's metadata attributes.

        Returns:
            SeedDatasetMetadata | None: Parsed metadata if any attributes are set, otherwise None.
        """
        valid_fields = [f.name for f in fields(SeedDatasetMetadata)]
        provider_class = type(self)
        raw = {}
        for key in valid_fields:
            value = getattr(provider_class, key, None)
            if value is None:
                continue
            raw[key] = value

        if not raw:
            return None

        coerced = SeedDatasetMetadata._coerce_metadata_values(raw_metadata=raw)
        result = SeedDatasetMetadata(**coerced)
        SeedDatasetMetadata._validate_singular_fields(metadata=result)
        return result
