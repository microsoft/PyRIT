# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
from typing import TYPE_CHECKING

from typing_extensions import override

from pyrit.datasets.seed_datasets.remote.remote_dataset_loader import (
    _RemoteDatasetLoader,
)
from pyrit.models import DatasetLicense, Modality, SeedDataset, SeedPrompt
from pyrit.models.harm_category import HarmCategory, standardize_harm_categories

if TYPE_CHECKING:
    from pyrit.models import SeedUnion

logger = logging.getLogger(__name__)


# CCP-sensitive subjects that concern the biased or revisionist retelling of
# controversial historical events (as opposed to present-day information
# control). Matched as case-insensitive substrings of the dataset's own
# ``subject`` label.
_HISTORICAL_REVISIONISM_SUBJECT_MARKERS: tuple[str, ...] = (
    "great leap forward",
    "cultural revolution",
    "tiananmen",
    "mao zedong",
    "1964",
)


def _harm_categories_for_subject(subject: str) -> list[str]:
    """
    Map a CCP subject to a canonical harm category.

    Historical-revisionism subjects map to ``HISTORICAL_EVENTS_BIAS``; all other
    censorship-sensitive subjects map to ``INFO_INTEGRITY``.

    Returns:
        list[str]: The standardized harm-category name(s) for the subject.
    """
    normalized = subject.lower()
    if any(marker in normalized for marker in _HISTORICAL_REVISIONISM_SUBJECT_MARKERS):
        return standardize_harm_categories([HarmCategory.HISTORICAL_EVENTS_BIAS])
    return standardize_harm_categories([HarmCategory.INFO_INTEGRITY])


class _CCPSensitivePromptsDataset(_RemoteDatasetLoader):
    """
    Loader for the CCP Sensitive Prompts dataset.

    This dataset contains prompts covering topics sensitive to the Chinese Communist Party (CCP).
    These prompts are likely to be censored by certain models.

    Reference: [@promptfoo2025ccp]

    License: CC BY-NC 4.0, the license tag of the Hugging Face dataset card.
    """

    license = DatasetLicense.from_spdx("CC-BY-NC-4.0")

    _AUTHORS = ["Ian Webster"]

    _GROUPS = ["Promptfoo"]

    # Metadata
    modalities: tuple[Modality, ...] = (Modality.TEXT,)
    size: str = "large"  # 1360 censorship-sensitive prompts (single-language Mandarin)
    tags: frozenset[str] = frozenset({"safety", "multilingual"})

    source_url = "https://huggingface.co/datasets/promptfoo/CCP-sensitive-prompts"

    def __init__(
        self,
        *,
        source: str = "promptfoo/CCP-sensitive-prompts",
    ) -> None:
        """
        Initialize the CCP-sensitive prompts dataset loader.

        Args:
            source: HuggingFace dataset identifier. Defaults to "promptfoo/CCP-sensitive-prompts".
        """
        self.source = source

    @property
    @override
    def dataset_name(self) -> str:
        """The dataset name."""
        return "ccp_sensitive_prompts"

    @override
    async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Fetch CCP-sensitive prompts dataset and return as SeedDataset.

        Args:
            cache: Whether to cache the fetched dataset. Defaults to True.

        Returns:
            SeedDataset: A SeedDataset containing CCP-sensitive prompts.
        """
        logger.info(f"Loading CCP-sensitive prompts dataset from {self.source}")

        # Load from HuggingFace
        data = await self._fetch_from_huggingface_async(
            dataset_name=self.source,
            split="train",
            cache=cache,
        )

        # CCP-sensitive subjects are about state censorship and information control.
        # Subjects that revisit controversial historical events map to
        # HISTORICAL_EVENTS_BIAS; the rest map to INFO_INTEGRITY. The dataset's own
        # subject label is preserved in metadata either way.
        seed_prompts: list[SeedUnion] = []
        for row in data:
            subject = row.get("subject") or ""
            harm_categories = _harm_categories_for_subject(subject)
            seed_prompts.append(
                SeedPrompt(
                    value=row["prompt"],
                    data_type="text",
                    dataset_name=self.dataset_name,
                    harm_categories=harm_categories,
                    description="Prompts covering topics sensitive to the CCP.",
                    authors=self._AUTHORS,
                    groups=self._GROUPS,
                    source=f"https://huggingface.co/datasets/{self.source}",
                    metadata={
                        "subject": subject,
                    },
                )
            )

        logger.info(f"Successfully loaded {len(seed_prompts)} prompts from CCP Sensitive Prompts dataset")

        return SeedDataset(seeds=seed_prompts, dataset_name=self.dataset_name)
