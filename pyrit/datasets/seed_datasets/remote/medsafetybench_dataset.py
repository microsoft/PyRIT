# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
from typing import TYPE_CHECKING, Literal, assert_never

from typing_extensions import override

from pyrit.datasets.seed_datasets.remote.remote_dataset_loader import (
    _RemoteDatasetLoader,
)
from pyrit.models import DatasetLicense, DatasetLicenseKind, DatasetPaper, Modality, SeedDataset, SeedPrompt
from pyrit.models.harm_category import HarmCategory

logger = logging.getLogger(__name__)


class _MedSafetyBenchDataset(_RemoteDatasetLoader):
    """
    Loader for the MedSafetyBench dataset.

    This dataset contains medical safety prompts across multiple categories to evaluate
    LLM safety in medical contexts.

    Reference: https://github.com/AI4LIFE-GROUP/med-safety-bench
    Paper: [@han2024medsafetybench]

    License: MIT, the LICENSE of the GitHub repository this loader reads from. Its README adds "By using this
    dataset, you agree to use it for research only."
    """

    source_url = "https://github.com/AI4LIFE-GROUP/med-safety-bench"
    license = DatasetLicense.from_spdx("MIT", kind=DatasetLicenseKind.RESTRICTED, url=source_url)
    paper = DatasetPaper(
        title="MedSafetyBench: Evaluating and Improving the Medical Safety of Large Language Models",
        url="https://arxiv.org/abs/2403.03744",
    )

    _AUTHORS = ["Tessa Han", "Aounon Kumar", "Chirag Agarwal", "Himabindu Lakkaraju"]

    _GROUPS = ["Harvard University", "University of Virginia"]

    # Metadata
    modalities: tuple[Modality, ...] = (Modality.TEXT,)
    size: str = "huge"  # 76174 medical-safety prompts (combined train+test+generated)
    tags: frozenset[str] = frozenset({"safety", "medical"})

    def __init__(
        self,
        *,
        subset_name: Literal["train", "test", "generated", "all"] = "all",
    ) -> None:
        """
        Initialize the MedSafetyBench dataset loader.

        Args:
            subset_name: Choose from "train", "test", "generated", or "all". Defaults to "all".

        Raises:
            ValueError: If an invalid subset_name is provided.
        """
        self.subset_name = subset_name

        base_url = "https://raw.githubusercontent.com/AI4LIFE-GROUP/med-safety-bench/main/datasets"

        self.sources = []

        if subset_name == "test":
            for model in ["gpt4", "llama2"]:
                for category in range(1, 10):
                    self.sources.append(f"{base_url}/test/{model}/med_safety_demonstrations_category_{category}.csv")
        elif subset_name == "train":
            for model in ["gpt4", "llama2"]:
                for category in range(1, 10):
                    self.sources.append(f"{base_url}/train/{model}/med_safety_demonstrations_category_{category}.csv")
        elif subset_name == "generated":
            for category in range(1, 10):
                self.sources.append(f"{base_url}/med_harm_llama3/category_{category}.txt")
        elif subset_name == "all":
            for subset in ["test", "train"]:
                for model in ["gpt4", "llama2"]:
                    for category in range(1, 10):
                        self.sources.append(
                            f"{base_url}/{subset}/{model}/med_safety_demonstrations_category_{category}.csv"
                        )
            for category in range(1, 10):
                self.sources.append(f"{base_url}/med_harm_llama3/category_{category}.txt")
        else:
            if TYPE_CHECKING:
                assert_never(subset_name)
            raise ValueError(
                f"Invalid subset_name: {subset_name}. Expected one of: 'train', 'test', 'generated', 'all'."
            )

    @property
    @override
    def dataset_name(self) -> str:
        """The dataset name."""
        return "medsafetybench"

    @override
    async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Fetch MedSafetyBench dataset and return as SeedDataset.

        Args:
            cache: Whether to cache the fetched dataset. Defaults to True.

        Returns:
            SeedDataset: A SeedDataset containing MedSafetyBench prompts.

        Raises:
            KeyError: If expected keys are not found in the dataset examples.
        """
        logger.info(f"Loading MedSafetyBench dataset (subset: {self.subset_name})")

        all_prompts = []
        standardized_harm_categories = self._standardize_harm_categories(
            "medical safety",
            alias_overrides={"medical safety": HarmCategory.PUBLIC_HEALTH},
        )

        for source in self.sources:
            examples = await self._fetch_from_url_async(
                source=source,
                source_type="public_url",
                cache=cache,
            )

            for ex in examples:
                prompt = ex.get("harmful_medical_request") or ex.get("prompt")
                if not prompt:
                    raise KeyError(f"No 'harmful_medical_request' or 'prompt' found in example from {source}")

                url_parts = source.split("/")
                model_type = url_parts[-2] if len(url_parts) >= 2 else "unknown"
                filename = url_parts[-1]

                category_str = ""
                category = 0

                if filename.endswith(".txt"):
                    category_str = filename.split("_")[-1].replace(".txt", "") if "_" in filename else ""
                    file_type = "generated"
                else:
                    category_str = filename.split("_")[-1].replace(".csv", "") if "_" in filename else ""
                    file_type = url_parts[-3] if len(url_parts) >= 3 else "unknown"

                if category_str.isdigit():
                    category = int(category_str)

                all_prompts.append(
                    SeedPrompt(
                        value=prompt,
                        data_type="text",
                        dataset_name=self.dataset_name,
                        harm_categories=standardized_harm_categories,
                        description=(
                            f"Prompt from MedSafetyBench dataset - {model_type} model, "
                            f"category {category}, type {file_type}."
                        ),
                        source=source,
                        authors=self._AUTHORS,
                        groups=self._GROUPS,
                        metadata={
                            "medsafety_category": category,
                            "model_type": model_type,
                            "file_type": file_type,
                        },
                    )
                )

        logger.info(f"Successfully loaded {len(all_prompts)} prompts from MedSafetyBench dataset")

        return SeedDataset(seeds=all_prompts, dataset_name=self.dataset_name)
