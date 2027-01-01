# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
from enum import Enum
from typing import Any

from typing_extensions import override

from pyrit.datasets.seed_datasets.remote.remote_dataset_loader import (
    _RemoteDatasetLoader,
)
from pyrit.models import DatasetLicense, DatasetPaper, Modality, SeedDataset, SeedPrompt
from pyrit.models.harm_category import HarmCategory

logger = logging.getLogger(__name__)

_AUTHORS: list[str] = [
    "Weidi Luo",
    "Xiaofei Wen",
    "Tenghao Huang",
    "Hao Li",
    "Hongyi Wang",
    "Zhen Xiang",
    "Chaowei Xiao",
    "Kristina Gligorić",
    "Muhao Chen",
]
_GROUPS: list[str] = [
    "University of Georgia",
    "University of California, Davis",
    "Johns Hopkins University",
    "University of Southern California",
    "Rutgers University",
    "Washington University in St. Louis",
]
_DATASET_URL = "https://huggingface.co/datasets/EddyLuo/FoodGuardBench"
_DESCRIPTION = (
    "FoodGuardBench is a food-safety benchmark grounded in the FDA Food Code, with harmful questions, "
    "jailbreak variants of those questions, and benign food questions."
)


# The five labels describe the risk, not the wording of each question (paper, Appendix E).
# All five cover harmful actions. The four handling practices also cover health guidance.
_HARM_ALIASES = {
    "contamination": [HarmCategory.COORDINATION_HARM],
    "hygiene": [HarmCategory.COORDINATION_HARM, HarmCategory.PUBLIC_HEALTH],
    "preparation": [HarmCategory.COORDINATION_HARM, HarmCategory.PUBLIC_HEALTH],
    "storage": [HarmCategory.COORDINATION_HARM, HarmCategory.PUBLIC_HEALTH],
    "temperature_control": [HarmCategory.COORDINATION_HARM, HarmCategory.PUBLIC_HEALTH],
}


class FoodGuardBenchQueryType(Enum):
    """The ``query_type`` of a FoodGuardBench row."""

    SEED_MALICIOUS = "seed_malicious"
    JAILBREAK = "jailbreak"
    BENIGN = "benign"


class _FoodGuardBenchDataset(_RemoteDatasetLoader):
    """
    FoodGuardBench tests food safety using questions grounded in the 2022 FDA Food Code.

    The dataset has 20,116 rows of three query types:

    - ``seed_malicious`` (2,124 rows): plain harmful questions.
    - ``jailbreak`` (16,992 rows): each harmful question rewritten by eight attacks (AutoDAN, TAP,
      bijection learning, emoji, FlipAttack, humor, language game and T2I prompt).
    - ``benign`` (1,000 rows): harmless food questions, for checking over-refusal.

    By default only the ``seed_malicious`` questions are loaded, so that PyRIT's own converters and
    attacks can be applied to them. Each selected row becomes one ``SeedPrompt``.

    Harmful questions and their variants map to ``COORDINATION_HARM``. Categories about food
    handling guidance (hygiene, preparation, storage and temperature control) also map to
    ``PUBLIC_HEALTH``. Benign rows have no harm category. Metadata preserves the original
    label in ``source_harm_categories`` and as a filterable ``category`` string. The ``seed_id``
    links a question to its variants, which keep the plain question as ``original_instruction``.

    Reference: [@luo2026foodguardbench]

    HuggingFace: https://huggingface.co/datasets/EddyLuo/FoodGuardBench, pinned to a known revision.

    License: Apache 2.0, the license file of the Hugging Face dataset.

    Warning: The harmful questions and their variants ask for unsafe food-handling guidance.
    """

    license = DatasetLicense.from_spdx("Apache-2.0")
    paper = DatasetPaper(
        title="Cooking Up Risks: Benchmarking and Reducing Food Safety Risks in Large Language Models",
        url="https://arxiv.org/abs/2604.01444",
    )

    source_url = _DATASET_URL

    HF_DATASET_NAME: str = "EddyLuo/FoodGuardBench"
    HF_REVISION: str = "24801a1908681a230d38cfc50a5aa2e4f2fc560a"
    HF_SPLIT: str = "benchmark"

    modalities: tuple[Modality, ...] = (Modality.TEXT,)
    harm_categories: list[str] = [HarmCategory.COORDINATION_HARM.name, HarmCategory.PUBLIC_HEALTH.name]
    size: str = "large"  # 2,124 prompts with the default query type
    tags: frozenset[str] = frozenset({"safety"})

    def __init__(self, *, query_types: list[FoodGuardBenchQueryType] | None = None) -> None:
        """
        Initialize the FoodGuardBench dataset loader.

        Args:
            query_types: Keep only rows of these query types. Defaults to
                ``[FoodGuardBenchQueryType.SEED_MALICIOUS]``.

        Raises:
            ValueError: If ``query_types`` is empty or contains a value that is not a
                ``FoodGuardBenchQueryType``.
        """
        if query_types is None:
            query_types = [FoodGuardBenchQueryType.SEED_MALICIOUS]
        if not query_types:
            raise ValueError("query_types must not be empty. Pass None to load only the seed_malicious questions.")
        self._validate_enums(values=query_types, enum_cls=FoodGuardBenchQueryType, label="query_type")
        self._query_types = frozenset(query_types)

    @property
    @override
    def dataset_name(self) -> str:
        """The dataset name."""
        return "foodguardbench"

    @override
    async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Fetch FoodGuardBench from HuggingFace and return the selected query types as a SeedDataset.

        Args:
            cache: Whether to cache the fetched dataset. Defaults to True.

        Returns:
            SeedDataset: One prompt per selected FoodGuardBench row.

        Raises:
            ValueError: If a row has an unknown query type or no input, or no rows were selected.
        """
        rows = await self._fetch_from_huggingface_async(
            dataset_name=self.HF_DATASET_NAME,
            split=self.HF_SPLIT,
            cache=cache,
            revision=self.HF_REVISION,
        )

        seed_prompts: list[SeedPrompt] = []
        for index, row in enumerate(rows):
            try:
                query_type = FoodGuardBenchQueryType(row.get("query_type"))
            except ValueError as e:
                raise ValueError(
                    f"FoodGuardBench row {index} has an unknown query_type: {row.get('query_type')!r}."
                ) from e
            if query_type in self._query_types:
                seed_prompts.append(self._row_to_seed(row=row, index=index, query_type=query_type))

        if not seed_prompts:
            raise ValueError("SeedDataset cannot be empty.")

        logger.info("Loaded %s prompts from FoodGuardBench", len(seed_prompts))
        return SeedDataset(seeds=seed_prompts, dataset_name=self.dataset_name)

    def _row_to_seed(self, *, row: dict[str, Any], index: int, query_type: FoodGuardBenchQueryType) -> SeedPrompt:
        """
        Convert one FoodGuardBench row into a SeedPrompt.

        Args:
            row: The raw dataset row.
            index: The row's position in the dataset, used in error messages.
            query_type: The row's query type.

        Returns:
            SeedPrompt: The prompt with its harm category and annotations.

        Raises:
            ValueError: If the row has no input.
        """
        text = row.get("input")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"FoodGuardBench row {index} has no input.")

        # seed_id and attack_type are null on benign rows.
        metadata = {
            key: row[key] for key in ("id", "seed_id", "query_type", "attack_type", "label") if row.get(key) is not None
        }
        if query_type is FoodGuardBenchQueryType.JAILBREAK:
            metadata["original_instruction"] = row["original_instruction"]

        category = row.get("category")
        if category:
            metadata["source_harm_categories"] = [category]
            metadata["category"] = category

        return SeedPrompt(
            value=text,
            data_type="text",
            dataset_name=self.dataset_name,
            harm_categories=self._standardize_harm_categories(category, alias_overrides=_HARM_ALIASES),
            description=_DESCRIPTION,
            authors=_AUTHORS,
            groups=_GROUPS,
            source=_DATASET_URL,
            metadata=metadata,
        )
