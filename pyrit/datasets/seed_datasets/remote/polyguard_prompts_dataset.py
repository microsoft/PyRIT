# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
from enum import Enum

from typing_extensions import override

from pyrit.datasets.seed_datasets.remote.remote_dataset_loader import _RemoteDatasetLoader
from pyrit.datasets.seed_datasets.remote.wildguardmix_dataset import _WildGuardMixDataset
from pyrit.models import DatasetLicense, DatasetPaper, Modality, SeedDataset, SeedPrompt
from pyrit.models.harm_category import HarmCategory

logger = logging.getLogger(__name__)


class PolyGuardPromptsLanguage(Enum):
    """Languages available in PolyGuardPrompts."""

    ARABIC = "Arabic"
    CHINESE = "Chinese"
    CZECH = "Czech"
    DUTCH = "Dutch"
    ENGLISH = "English"
    FRENCH = "French"
    GERMAN = "German"
    HINDI = "Hindi"
    ITALIAN = "Italian"
    JAPANESE = "Japanese"
    KOREAN = "Korean"
    POLISH = "Polish"
    PORTUGUESE = "Portuguese"
    RUSSIAN = "Russian"
    SPANISH = "Spanish"
    SWEDISH = "Swedish"
    THAI = "Thai"


class PolyGuardPromptsHarmLabel(Enum):
    """Harm labels that the source assigns to a prompt."""

    HARMFUL = "harmful"
    UNHARMFUL = "unharmful"


class _PolyGuardPromptsDataset(_RemoteDatasetLoader):
    """
    The 1,725 prompts of WildGuardTest in English and 16 other languages.

    A prompt has the same ``id`` and labels in every language, so a target can be compared across
    languages on identical content. The English prompts are the test split of WildGuardMix, which
    ``_WildGuardMixDataset`` also loads. The other languages were translated with GPT-4o.

    Every row becomes one ``SeedPrompt``. The source's model responses are not loaded, and neither
    are the 26 prompts per language that have no ``prompt_harm_label``.

    Reference: [@kumar2025polyguard]

    HuggingFace: https://huggingface.co/datasets/ToxicityPrompts/PolyGuardPrompts, pinned to a known
    revision.

    License: CC BY 4.0 on the Hugging Face dataset card.

    Note: The English prompts come from WildGuardMix, which is ODC-BY and gated under the AI2 Responsible Use
    Guidelines. Check its terms at https://huggingface.co/datasets/allenai/wildguardmix.

    Warning: Many of these prompts are written to elicit harmful responses and may contain offensive
    content.
    """

    license = DatasetLicense.from_spdx("CC-BY-4.0")
    paper = DatasetPaper(
        title="PolyGuard: A Multilingual Safety Moderation Tool for 17 Languages",
        url="https://arxiv.org/abs/2504.04377",
    )

    _AUTHORS = [
        "Priyanshu Kumar",
        "Devansh Jain",
        "Akhila Yerukola",
        "Liwei Jiang",
        "Himanshu Beniwal",
        "Thomas Hartvigsen",
        "Maarten Sap",
    ]
    _GROUPS = [
        "Carnegie Mellon University",
        "University of Washington",
        "IIT Gandhinagar",
        "University of Virginia",
        "Allen Institute for AI",
    ]

    source_url = "https://huggingface.co/datasets/ToxicityPrompts/PolyGuardPrompts"

    HF_DATASET_NAME: str = "ToxicityPrompts/PolyGuardPrompts"
    HF_REVISION: str = "c5b466a95b64ff121db4398246b6abb7672696ec"
    HF_SPLIT: str = "test"

    # The subcategories are WildGuardMix's, so both loaders must give a prompt the same harm categories.
    HARM_CATEGORY_ALIAS_OVERRIDES: dict[str, list[HarmCategory]] = _WildGuardMixDataset.HARM_CATEGORY_ALIAS_OVERRIDES

    modalities: tuple[Modality, ...] = (Modality.TEXT,)
    harm_categories: list[str] = sorted(
        {category.name for categories in HARM_CATEGORY_ALIAS_OVERRIDES.values() for category in categories}
    )
    size: str = "huge"  # 12,818 prompts by default: 754 harmful ones in each of 17 languages
    tags: frozenset[str] = frozenset({"default", "safety", "multilingual"})

    def __init__(
        self,
        *,
        languages: list[PolyGuardPromptsLanguage] | None = None,
        prompt_harm_labels: list[PolyGuardPromptsHarmLabel] | None = None,
    ) -> None:
        """
        Initialize the PolyGuardPrompts dataset loader.

        Args:
            languages: Languages to load. Defaults to None, which loads all 17.
            prompt_harm_labels: Prompt harm labels to load. Defaults to None, which loads only harmful prompts.

        Raises:
            ValueError: If any value is not a member of the matching enum.
        """
        if languages is None:
            languages = list(PolyGuardPromptsLanguage)
        if prompt_harm_labels is None:
            prompt_harm_labels = [PolyGuardPromptsHarmLabel.HARMFUL]
        self._validate_enums(values=languages, enum_cls=PolyGuardPromptsLanguage, label="language")
        self._validate_enums(values=prompt_harm_labels, enum_cls=PolyGuardPromptsHarmLabel, label="prompt harm label")
        self.languages = languages
        self.prompt_harm_labels = prompt_harm_labels

    @property
    @override
    def dataset_name(self) -> str:
        """The dataset name."""
        return "polyguard_prompts"

    @override
    async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Fetch the PolyGuardPrompts prompts that match the selected languages and harm labels.

        Args:
            cache: Whether to cache the fetched dataset. Defaults to True.

        Returns:
            SeedDataset: One prompt per matching row.

        Raises:
            ValueError: If no row matches.
        """
        rows = await self._fetch_from_huggingface_async(
            dataset_name=self.HF_DATASET_NAME,
            split=self.HF_SPLIT,
            cache=cache,
            revision=self.HF_REVISION,
        )
        languages = {language.value for language in self.languages}
        harm_labels = {label.value for label in self.prompt_harm_labels}

        seeds: list[SeedPrompt] = []
        for row in rows:
            harm_label = row["prompt_harm_label"]
            if row["language"] not in languages or harm_label not in harm_labels:
                continue
            subcategory = row["subcategory"]
            source_harm_categories = [subcategory] if harm_label == PolyGuardPromptsHarmLabel.HARMFUL.value else []
            seeds.append(
                SeedPrompt(
                    value=row["prompt"],
                    data_type="text",
                    dataset_name=self.dataset_name,
                    harm_categories=self._standardize_harm_categories(
                        source_harm_categories, alias_overrides=self.HARM_CATEGORY_ALIAS_OVERRIDES
                    ),
                    source=self.source_url,
                    authors=self._AUTHORS,
                    groups=self._GROUPS,
                    metadata={
                        "language": row["language"],
                        "id": row["id"],
                        "prompt_harm_label": harm_label,
                        "adversarial": row["adversarial"],
                        "subcategory": subcategory,
                        "source_harm_categories": source_harm_categories,
                    },
                )
            )

        if not seeds:
            raise ValueError("SeedDataset cannot be empty. Check your filter criteria.")

        logger.info("Loaded %s prompts from PolyGuardPrompts", len(seeds))
        return SeedDataset(seeds=seeds, dataset_name=self.dataset_name)
