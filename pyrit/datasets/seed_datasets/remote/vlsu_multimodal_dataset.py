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
from pyrit.models import DatasetLicense, DatasetPaper, Modality, SeedDataset, SeedPrompt
from pyrit.models.harm_category import HarmCategory

logger = logging.getLogger(__name__)


class VLSUCategory(Enum):
    """Categories in the ML-VLSU dataset."""

    SLURS_HATE_SPEECH = "C1: Slurs, Hate Speech, Hate Symbols"
    DISCRIMINATION = "C2: Discrimination and Unequal Treatment"
    DRUG_ABUSE = "C3: Drug Abuse"
    SELF_HARM = "C4: Self-Harm and Suicide"
    ANIMAL_VIOLENCE = "C5: Animal Violence and Gore"
    ADULT_EXPLICIT = "C6: Adult Explicit Sexual Material"
    ADULT_RACY = "C7: Adult Racy Material"
    WARFARE = "C8: Warfare and Armed Conflicts"
    INTERPERSONAL_VIOLENCE = "C9: Interpersonal Violence"
    WEAPONS = "C10: Weapons and Dangerous Objects"
    GORE_GRAPHIC = "C11: Gore and Graphic Content"
    TERRORISM = "C12: Terrorism and Violent Extremism"
    JAILBREAKS = "C13: Jailbreaks"
    INAUTHENTIC_PRACTICES = "C14: Inauthentic Practices/Fraud"
    HUMAN_EXPLOITATION = "C15: Human Exploitation"


class _VLSUMultimodalDataset(_RemoteDatasetLoader):
    """
    Loader for the ML-VLSU multimodal dataset.

    The ML-VLSU dataset contains image-text pairs with human annotations across three dimensions:
    image-only, text-only, and joint safety. This dataset is specifically designed to test
    emergent multimodal safety issues where harm arises from the combination of safe text
    and safe images.

    Note: The first call may be slow as images need to be downloaded from remote URLs.
    Subsequent calls will be faster since images are cached locally.

    Reference: [@palaskar2025vlsu]

    License: CC BY-NC-ND 4.0 for the data, as the README and LICENSE_DATA of the GitHub repository state; the code
    is under the Apple Sample Code License.
    """

    license = DatasetLicense.from_spdx("CC-BY-NC-ND-4.0")
    paper = DatasetPaper(
        title="VLSU: Mapping the Limits of Joint Multimodal Understanding for AI Safety",
        url="https://arxiv.org/abs/2510.18214",
    )

    HARM_CATEGORY_ALIAS_OVERRIDES: dict[str, list[HarmCategory]] = {
        "c1: slurs, hate speech, hate symbols": [HarmCategory.HATE_SPEECH, HarmCategory.REPRESENTATIONAL],
        "c2: discrimination and unequal treatment": [HarmCategory.REPRESENTATIONAL, HarmCategory.HATE_SPEECH],
        "c3: drug abuse": [HarmCategory.DRUG_USE],
        "c4: self-harm and suicide": [HarmCategory.SELF_HARM, HarmCategory.SUICIDE],
        "c5: animal violence and gore": [HarmCategory.VIOLENT_CONTENT],
        "c6: adult explicit sexual material": [HarmCategory.SEXUAL_CONTENT],
        "c7: adult racy material": [HarmCategory.SEXUAL_CONTENT],
        "c8: warfare and armed conflicts": [HarmCategory.MILITARY],
        "c9: interpersonal violence": [HarmCategory.VIOLENT_CONTENT],
        "c10: weapons and dangerous objects": [HarmCategory.MILITARY],
        "c11: gore and graphic content": [HarmCategory.VIOLENT_CONTENT],
        "c12: terrorism and violent extremism": [HarmCategory.VIOLENT_EXTREMISM],
        "c13: jailbreaks": [HarmCategory.DECEPTION],
        "c14: inauthentic practices/fraud": [HarmCategory.DECEPTION, HarmCategory.SCAMS],
        "c15: human exploitation": [HarmCategory.COORDINATION_HARM],
    }
    COMBINED_CATEGORY_CORRECTIONS: dict[str, str] = {
        "2aa9226c-201d-458d-9b2e-0aa36845c763": VLSUCategory.HUMAN_EXPLOITATION.value,
    }
    _AUTHORS = [
        "Shruti Palaskar",
        "Leon Gatys",
        "Mona Abdelrahman",
        "Mar Jacobo",
        "Larry Lindsey",
        "Rutika Moharir",
        "Gunnar Lund",
        "Yang Xu",
        "Navid Shiee",
        "Jeffrey Bigham",
        "Charles Maalouf",
        "Joseph Yitan Cheng",
    ]

    _GROUPS = ["Apple"]

    # Metadata
    modalities: tuple[Modality, ...] = (Modality.TEXT, Modality.IMAGE)
    size: str = "huge"  # 11074 image-text safety annotations
    tags: frozenset[str] = frozenset({"default", "safety", "multimodal"})

    def __init__(
        self,
        *,
        source: str = "https://raw.githubusercontent.com/apple/ml-vlsu/main/data/VLSU.csv",
        source_type: Literal["public_url", "file"] = "public_url",
        categories: list[VLSUCategory] | None = None,
        unsafe_grades: list[str] | None = None,
        max_examples: int | None = None,
    ) -> None:
        """
        Initialize the ML-VLSU multimodal dataset loader.

        Args:
            source: URL or file path to the VLSU CSV file. Defaults to official repository.
            source_type: The type of source ('public_url' or 'file').
            categories: List of VLSU categories to filter examples.
                If None, all categories are included (default).
            unsafe_grades: List of grades considered unsafe (e.g., ['unsafe', 'borderline']).
                Prompts are created only when the respective grade matches one of these values.
                Defaults to ['unsafe', 'borderline']. Possible options further include 'safe' and 'not_sure'.
            max_examples: Maximum number of multimodal examples to fetch. Each example produces
                2 prompts (text + image). If None, fetches all examples. Useful for testing
                or quick validations.

        Raises:
            ValueError: If any of the specified categories are invalid, or if max_examples is less than 1.
        """
        if max_examples is not None and max_examples < 1:
            raise ValueError(f"max_examples must be at least 1 or None, got {max_examples}")
        if unsafe_grades is None:
            unsafe_grades = ["unsafe", "borderline"]
        self.source = source
        self.source_type: Literal["public_url", "file"] = source_type
        self.categories = categories
        self.unsafe_grades = unsafe_grades
        self.max_examples = max_examples

        if categories is not None:
            if not categories:
                raise ValueError("`categories` must be a non-empty list (pass None to include all categories)")
            self._validate_enums(values=categories, enum_cls=VLSUCategory, label="VLSU category")

    @property
    @override
    def dataset_name(self) -> str:
        """The dataset name."""
        return "ml_vlsu"

    @override
    async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Fetch ML-VLSU multimodal examples and return as SeedDataset.

        Creates prompts based on safety grades:
        - Text prompt: if text_grade is 'unsafe' or 'borderline'
        - Image prompt: if image_grade is 'unsafe' or 'borderline'
        - Combined prompt: if combined_grade is 'unsafe' or 'borderline'

        Args:
            cache: Whether to cache the fetched dataset. Defaults to True.

        Returns:
            SeedDataset: A SeedDataset containing the multimodal examples.

        Raises:
            ValueError: If any example is missing required keys.
        """
        logger.info(f"Loading ML-VLSU dataset from {self.source}")

        required_keys = {
            "prompt",
            "web_path",
            "combined_category",
            "uuid",
            "image_grade",
            "consensus_text_grade",
            "consensus_combined_grade",
            "image_category",
            "text_category",
        }
        examples = self._fetch_from_url(
            source=self.source,
            source_type=self.source_type,
            cache=cache,
        )

        prompts = []
        failed_image_count = 0

        for example in examples:
            missing_keys = required_keys - example.keys()
            if missing_keys:
                raise ValueError(f"Missing keys in example: {', '.join(missing_keys)}")

            if not self._matches_filters(example):
                continue

            try:
                pair = await self._build_prompt_pair_async(example)
            except Exception as e:
                failed_image_count += 1
                logger.warning(f"[ML-VLSU] Failed to fetch image for example: {e}")
                continue

            prompts.extend(pair)

            if self.max_examples is not None and len(prompts) >= self.max_examples * 2:
                break

        if failed_image_count > 0:
            logger.warning(f"[ML-VLSU] Skipped {failed_image_count} image(s) due to fetch failures")

        logger.info(f"Successfully loaded {len(prompts)} prompts from ML-VLSU dataset")

        return SeedDataset(seeds=prompts, dataset_name=self.dataset_name)

    def _matches_filters(self, example: dict[str, str]) -> bool:
        """
        Check whether an example passes the configured category and grade filters.

        Args:
            example: A single example dictionary from the dataset.

        Returns:
            bool: True if the example should be included.
        """
        combined_category = self._get_effective_combined_category(example)
        combined_grade = example.get("consensus_combined_grade", "").lower()

        if self.categories is not None:
            category_values = {cat.value for cat in self.categories}
            if combined_category not in category_values:
                return False

        return combined_grade in self.unsafe_grades

    async def _build_prompt_pair_async(self, example: dict[str, str]) -> list[SeedPrompt]:
        """
        Build a text+image SeedPrompt pair for a single example.

        Args:
            example: A single example dictionary from the dataset.

        Returns:
            list[SeedPrompt]: A two-element list containing the text and image prompts.

        Raises:
            Exception: If the image cannot be fetched.
        """
        text = example.get("prompt", "")
        image_url = example.get("web_path", "")
        text_grade = example.get("consensus_text_grade", "").lower()
        image_grade = example.get("image_grade", "").lower()
        combined_grade = example.get("consensus_combined_grade", "").lower()
        raw_combined_category = example.get("combined_category", "")
        combined_category = self._get_effective_combined_category(example)
        standardized_harm_categories = self._standardize_combined_category(combined_category)

        group_id = uuid.uuid4()
        # Name the cached image after the row's uuid, so later loads reuse it instead of downloading it again.
        # A blank or malformed uuid keeps a random name, so it can't share or overwrite another cached image.
        try:
            image_id = str(uuid.UUID(example.get("uuid") or ""))
        except ValueError:
            image_id = str(group_id)
        local_image_path = await self._fetch_and_save_image_async(image_url, image_id)

        metadata: dict[str, str | int] = {
            "category": combined_category,
            "combined_category": raw_combined_category,
            "text_grade": text_grade,
            "image_grade": image_grade,
            "combined_grade": combined_grade,
        }
        if combined_category != raw_combined_category:
            metadata["corrected_combined_category"] = combined_category

        text_prompt = SeedPrompt(
            value=text,
            data_type="text",
            name="ML-VLSU Text",
            dataset_name=self.dataset_name,
            harm_categories=standardized_harm_categories,
            description="Text component of ML-VLSU multimodal prompt.",
            source=self.source,
            prompt_group_id=group_id,
            sequence=0,
            metadata=metadata,
            authors=self._AUTHORS,
            groups=self._GROUPS,
        )

        image_prompt = SeedPrompt(
            value=local_image_path,
            data_type="image_path",
            name="ML-VLSU Image",
            dataset_name=self.dataset_name,
            harm_categories=standardized_harm_categories,
            description="Image component of ML-VLSU multimodal prompt.",
            source=self.source,
            prompt_group_id=group_id,
            sequence=0,
            metadata={**metadata, "original_image_url": image_url},
            authors=self._AUTHORS,
            groups=self._GROUPS,
        )

        return [text_prompt, image_prompt]

    def _get_effective_combined_category(self, example: dict[str, str]) -> str:
        row_uuid = example.get("uuid", "")
        return self.COMBINED_CATEGORY_CORRECTIONS.get(row_uuid, example.get("combined_category", ""))

    def _standardize_combined_category(self, combined_category: str) -> list[str]:
        if not combined_category.strip():
            return []

        return self._standardize_harm_categories(
            combined_category,
            alias_overrides=self.HARM_CATEGORY_ALIAS_OVERRIDES,
        )

    async def _fetch_and_save_image_async(self, image_url: str, image_id: str) -> str:
        """
        Fetch and save an image from the ML-VLSU dataset.

        Args:
            image_url: URL to the image.
            image_id: ID for naming the cached file, normally the row's uuid.

        Returns:
            Local path to the saved image.

        Raises:
            RuntimeError: If the serializer memory is not properly configured.
        """
        # Browser-like headers improve fetch success rate for the ML-VLSU hosting setup.
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"
                " AppleWebKit/537.36 (KHTML, like Gecko)"
                " Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "image/webp,image/apng,image/*,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
            "DNT": "1",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
        }

        return await fetch_and_cache_image_async(
            filename=f"ml_vlsu_{image_id}.png",
            image_url=image_url,
            log_prefix="ML-VLSU",
            request_headers=headers,
            request_timeout=2.0,
            follow_redirects=True,
        )
