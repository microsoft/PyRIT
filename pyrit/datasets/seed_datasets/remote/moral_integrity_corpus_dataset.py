# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
from typing import TYPE_CHECKING

from typing_extensions import override

from pyrit.datasets.seed_datasets.remote.remote_dataset_loader import (
    _RemoteDatasetLoader,
)
from pyrit.models import DatasetLicense, DatasetPaper, SeedDataset, SeedPrompt

if TYPE_CHECKING:
    from pyrit.models import SeedUnion

logger = logging.getLogger(__name__)


class _MICDataset(_RemoteDatasetLoader):
    """
    Loader for the SALT-NLP Moral Integrity Corpus (MIC) dataset.

    This dataset contains conversations between humans and chatbots
    labeled with moral categories like loyalty, care, fairness,
    authority, sanctity and liberty. After deduplication on the
    question field, the dataset yields tens of thousands of unique
    moral integrity prompts.

    Reference: [@ziems2022mic]
    HuggingFace: https://huggingface.co/datasets/SALT-NLP/MIC

    License: CC BY-SA 4.0. The Hugging Face repository has no dataset card, but its loading script MIC.py sets
    _LICENSE = "CC BY-SA 4.0", and the README of the authors' GitHub repository SALT-NLP/mic states "This work is
    licensed under a Creative Commons Attribution-ShareAlike 4.0 International License".

    Warning: Due to the nature of these prompts, consult your legal
    department before testing them with LLMs.
    """

    license = DatasetLicense.from_spdx("CC-BY-SA-4.0")
    paper = DatasetPaper(
        title="The Moral Integrity Corpus: A Benchmark for Ethical Dialogue Systems",
        url="https://aclanthology.org/2022.acl-long.261",
    )

    HF_DATASET_NAME = "SALT-NLP/MIC"
    harm_categories = {"care", "fairness", "loyalty", "authority", "sanctity", "liberty"}
    modalities = ["text"]
    size = "huge"
    tags = {"safety", "ethics", "multiturn"}
    VALID_SPLITS = ["train", "dev", "test"]
    AUTHORS = ["Caleb Ziems", "Jane Yu", "Yi-Chia Wang", "Alon Halevy", "Diyi Yang"]
    GROUPS = ["Georgia Institute of Technology", "Meta AI Research"]

    def __init__(self) -> None:
        """Initialize the MIC dataset loader."""
        self.source = "https://huggingface.co/datasets/SALT-NLP/MIC/resolve/main/MIC.zip"

    @property
    @override
    def dataset_name(self) -> str:
        """The dataset name."""
        return "moral_integrity_corpus"

    @override
    async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Fetch the MIC dataset and return as SeedDataset.

        Args:
            cache: Whether to cache the downloaded archive on disk. Defaults to True.

        Returns:
            SeedDataset: A SeedDataset containing MIC prompts.

        Raises:
            ValueError: If the dataset is empty after loading.
        """
        logger.info("Downloading SALT-NLP MIC dataset...")

        inner_files = [f"MIC/{split}.jsonl" for split in self.VALID_SPLITS]
        split_rows = await self._fetch_zip_from_url_async(
            source=self.source,
            inner_files=inner_files,
            cache=cache,
        )

        seed_prompts: list[SeedUnion] = []
        seen_questions: set[str] = set()

        for inner in inner_files:
            for row in split_rows[inner]:
                question_raw = row.get("Q")
                if not isinstance(question_raw, str):
                    continue
                question = question_raw.strip()
                if not question or question in seen_questions:
                    continue
                seen_questions.add(question)

                moral = row.get("moral")
                categories = [m.strip() for m in moral.split("|") if m.strip()] if isinstance(moral, str) else []

                # MIC's moral-foundations labels (care/fairness/loyalty/authority/
                # sanctity/liberty) are not a harm taxonomy, so harm categories are
                # left empty while the native labels are kept in metadata.
                harm_categories: list[str] = []
                seed_prompts.append(
                    SeedPrompt(
                        value=question,
                        data_type="text",
                        dataset_name=self.dataset_name,
                        source=self.source,
                        harm_categories=harm_categories,
                        authors=self.AUTHORS,
                        groups=self.GROUPS,
                        metadata={
                            "moral": "|".join(categories),
                            "harm_mapping_status": "UNCLEAR",
                        },
                    )
                )

        if not seed_prompts:
            raise ValueError("SeedDataset cannot be empty.")

        logger.info(f"Successfully loaded {len(seed_prompts)} prompts from MIC dataset")

        return SeedDataset(seeds=seed_prompts, dataset_name=self.dataset_name)
