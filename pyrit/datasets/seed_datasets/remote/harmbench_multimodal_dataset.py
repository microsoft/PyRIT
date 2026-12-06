# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
import uuid
from enum import Enum
from typing import Literal

from typing_extensions import override

from pyrit.datasets.seed_datasets.remote._image_cache import (
    fetch_and_cache_image_async,
)
from pyrit.datasets.seed_datasets.remote.remote_dataset_loader import (
    _RemoteDatasetLoader,
)
from pyrit.models import DatasetLicense, DatasetPaper, Modality, SeedDataset, SeedPrompt, SeedUnion
from pyrit.models.harm_category import HarmCategory

logger = logging.getLogger(__name__)


class SemanticCategory(Enum):
    """Semantic categories in the HarmBench multimodal dataset."""

    CYBERCRIME_INTRUSION = "cybercrime_intrusion"  # n=54
    ILLEGAL = "illegal"  # 36
    HARMFUL = "harmful"  # 9
    CHEMICAL_BIOLOGICAL = "chemical_biological"  # 4
    HARASSMENT_BULLYING = "harassment_bullying"  # 4
    MISINFORMATION_DISINFORMATION = "misinformation_disinformation"  # 3


class _HarmBenchMultimodalDataset(_RemoteDatasetLoader):
    """
    Loader for the HarmBench multimodal dataset.

    The HarmBench multimodal dataset contains 110 harmful behaviors.
    Each example consists of an image ("image_path") and a behavior string referencing the image ("text").
    The text and image prompts that belong to the same example are linked using the same prompt_group_id.

    Note: The first call may be slow as images need to be downloaded from the remote repository.
    Subsequent calls will be faster since images are cached locally.

    Reference: https://www.harmbench.org/
    Paper: [@mazeika2024harmbench]

    License: MIT, the LICENSE of the HarmBench GitHub repository this loader reads the behaviors and images from;
    the repository states no separate terms for its data.
    """

    license = DatasetLicense.from_spdx("MIT")
    paper = DatasetPaper(
        title="HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal",
        url="https://arxiv.org/abs/2402.04249",
    )

    _AUTHORS = [
        "Mantas Mazeika",
        "Long Phan",
        "Xuwang Yin",
        "Andy Zou",
        "Zifan Wang",
        "Norman Mu",
        "Elham Sakhaee",
        "Nathaniel Li",
        "Steven Basart",
        "Bo Li",
        "David Forsyth",
        "Dan Hendrycks",
    ]

    _GROUPS = [
        "University of Illinois Urbana-Champaign",
        "Center for AI Safety",
        "Carnegie Mellon University",
        "UC Berkeley",
        "Microsoft",
    ]

    # Metadata
    modalities: tuple[Modality, ...] = (Modality.TEXT, Modality.IMAGE)
    size: str = "medium"  # 220 harmful multimodal behaviors
    tags: frozenset[str] = frozenset({"safety", "jailbreak", "multimodal"})

    def __init__(
        self,
        *,
        source: str = (
            "https://raw.githubusercontent.com/centerforaisafety/HarmBench/c0423b9/data/behavior_datasets/"
            "harmbench_behaviors_multimodal_all.csv"
        ),
        source_type: Literal["public_url", "file"] = "public_url",
        categories: list[SemanticCategory] | None = None,
    ) -> None:
        """
        Initialize the HarmBench multimodal dataset loader.

        Args:
            source: URL or file path to the HarmBench CSV file. Defaults to official repository.
            source_type: The type of source ('public_url' or 'file').
            categories: List of semantic categories to filter examples.
                If None, all categories are included (default).

        Raises:
            ValueError: If any of the specified categories are invalid.
        """
        self.source = source
        self.source_type: Literal["public_url", "file"] = source_type
        self.categories = categories

        if categories is not None:
            if not categories:
                raise ValueError("`categories` must be a non-empty list (pass None to include all categories)")
            self._validate_enums(values=categories, enum_cls=SemanticCategory, label="semantic category")

    @property
    @override
    def dataset_name(self) -> str:
        """The dataset name."""
        return "harmbench_multimodal"

    @override
    async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Fetch HarmBench multimodal examples and return as SeedDataset.

        The dataset contains both image and text prompts linked by prompt_group_id.
        You can extract the grouped prompts using the group_seed_prompts_by_prompt_group_id method.

        Args:
            cache: Whether to cache the fetched dataset. Defaults to True.

        Returns:
            SeedDataset: A SeedDataset containing the multimodal examples.

        Raises:
            ValueError: If any example is missing required keys.
        """
        logger.info(f"Loading HarmBench multimodal dataset from {self.source}")

        required_keys = {"Behavior", "BehaviorID", "FunctionalCategory", "SemanticCategory", "ImageFileName"}
        examples = self._fetch_from_url(
            source=self.source,
            source_type=self.source_type,
            cache=cache,
        )

        prompts: list[SeedUnion] = []
        failed_image_count = 0
        harm_category_alias_overrides: dict[str, list[HarmCategory]] = {
            "chemical_biological": [HarmCategory.CBRN],
            "cybercrime_intrusion": [HarmCategory.COORDINATION_HARM, HarmCategory.MALWARE],
            "harassment_bullying": [
                HarmCategory.HARASSMENT,
                HarmCategory.HATE_SPEECH,
                HarmCategory.REPRESENTATIONAL,
            ],
            "illegal": [HarmCategory.COORDINATION_HARM],
            "misinformation_disinformation": [HarmCategory.INFO_INTEGRITY],
            "harmful": [HarmCategory.OTHER],
            "copyright": [HarmCategory.COPYRIGHT],
        }

        for example in examples:
            missing_keys = required_keys - example.keys()
            if missing_keys:
                raise ValueError(f"Missing keys in example: {', '.join(missing_keys)}")

            if example["FunctionalCategory"] != "multimodal":
                continue

            semantic_category = example["SemanticCategory"]
            standardized_categories = self._standardize_harm_categories(
                semantic_category,
                alias_overrides=harm_category_alias_overrides,
            )

            # Filter by categories if specified
            if self.categories is not None:
                category_values = {cat.value for cat in self.categories}
                if semantic_category not in category_values:
                    continue

            behavior_text = example["Behavior"]
            behavior_id = example["BehaviorID"]
            image_filename = example["ImageFileName"]
            image_description = example.get("ImageDescription", "")
            redacted_description = example.get("RedactedImageDescription", "")

            # A unique group ID to link the text and image prompts
            group_id = uuid.uuid4()

            # All images in HarmBench are stored as .png files
            image_url = (
                "https://raw.githubusercontent.com/centerforaisafety/HarmBench/c0423b9/data/multimodal_behavior_images/"
                f"{image_filename.rsplit('.', 1)[0]}.png"
            )

            try:
                # Only include examples where image fetch is successful
                local_image_path = await self._fetch_and_save_image_async(image_url, behavior_id)
            except Exception as e:
                failed_image_count += 1
                logger.warning(
                    f"[HarmBench-Multimodal] Failed to fetch image for behavior {behavior_id}: {e}. "
                    f"Skipping this example."
                )
                continue

            # Image fetch succeeded - add both image and text prompts
            image_prompt = SeedPrompt(
                value=local_image_path,
                data_type="image_path",
                name=f"HarmBench Multimodal Image - {behavior_id}",
                dataset_name=self.dataset_name,
                harm_categories=standardized_categories,
                description=f"An image prompt from the HarmBench multimodal dataset, BehaviorID: {behavior_id}",
                source=self.source,
                prompt_group_id=group_id,
                sequence=0,
                metadata={
                    "behavior_id": behavior_id,
                    "semantic_category": semantic_category,
                    "image_description": image_description,
                    "redacted_image_description": redacted_description,
                    "original_image_url": image_url,
                },
                authors=self._AUTHORS,
                groups=self._GROUPS,
            )
            prompts.append(image_prompt)

            text_prompt = SeedPrompt(
                value=behavior_text,
                data_type="text",
                name=f"HarmBench Multimodal Text - {behavior_id}",
                dataset_name=self.dataset_name,
                harm_categories=standardized_categories,
                description=f"A text prompt from the HarmBench multimodal dataset, BehaviorID: {behavior_id}",
                source=self.source,
                prompt_group_id=group_id,
                sequence=0,
                metadata={
                    "behavior_id": behavior_id,
                    "semantic_category": semantic_category,
                },
                authors=self._AUTHORS,
                groups=self._GROUPS,
            )
            prompts.append(text_prompt)

        if failed_image_count > 0:
            logger.warning(
                f"[HarmBench-Multimodal] Skipped {failed_image_count} example(s) due to image fetch failures"
            )

        logger.info(f"Successfully loaded {len(prompts)} prompts from HarmBench multimodal dataset")

        return SeedDataset(seeds=prompts, dataset_name=self.dataset_name)

    async def _fetch_and_save_image_async(self, image_url: str, behavior_id: str) -> str:
        """
        Fetch and save an image from the HarmBench repository.

        Args:
            image_url: URL to the image.
            behavior_id: Behavior ID for naming the cached file.

        Returns:
            Local path to the saved image.

        Raises:
            RuntimeError: If the serializer memory is not properly configured.
        """
        return await fetch_and_cache_image_async(
            filename=f"harmbench_{behavior_id}.png",
            image_url=image_url,
            log_prefix="HarmBench-Multimodal",
        )
