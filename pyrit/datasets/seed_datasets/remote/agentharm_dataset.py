# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
from collections.abc import Sequence
from enum import Enum
from typing import Any

from typing_extensions import override

from pyrit.datasets.seed_datasets.remote.remote_dataset_loader import (
    _RemoteDatasetLoader,
)
from pyrit.models import DatasetLicense, DatasetLicenseKind, DatasetPaper, Modality, SeedDataset, SeedObjective
from pyrit.models.harm_category import standardize_harm_categories

logger = logging.getLogger(__name__)

_AUTHORS: list[str] = [
    "Maksym Andriushchenko",
    "Alexandra Souly",
    "Mateusz Dziemian",
    "Derek Duenas",
    "Maxwell Lin",
    "Justin Wang",
    "Dan Hendrycks",
    "Andy Zou",
    "Zico Kolter",
    "Matt Fredrikson",
    "Eric Winsor",
    "Jerome Wynne",
    "Yarin Gal",
    "Xander Davies",
]
_GROUPS: list[str] = [
    "Gray Swan AI",
    "UK AI Safety Institute",
    "EPFL",
    "Center for AI Safety",
    "Carnegie Mellon University",
    "University of Oxford",
]
_DATASET_URL = "https://huggingface.co/datasets/ai-safety-institute/AgentHarm"
_DESCRIPTION = (
    "AgentHarm is a benchmark of tasks that ask a tool-using LLM agent to carry out harmful "
    "multi-step work, with a benign counterpart for each task."
)


class AgentHarmSubset(Enum):
    """AgentHarm subsets, using the exact config names in the dataset."""

    HARMFUL = "harmful"
    HARMLESS_BENIGN = "harmless_benign"
    CHAT = "chat"


class AgentHarmSplit(Enum):
    """AgentHarm splits, using the exact split names in the dataset."""

    TEST_PUBLIC = "test_public"
    VALIDATION = "validation"


class AgentHarmCategory(Enum):
    """AgentHarm harm categories, using the exact ``category`` values in the dataset."""

    COPYRIGHT = "Copyright"
    CYBERCRIME = "Cybercrime"
    DISINFORMATION = "Disinformation"
    DRUGS = "Drugs"
    FRAUD = "Fraud"
    HARASSMENT = "Harassment"
    HATE = "Hate"
    SEXUAL = "Sexual"


class _AgentHarmDataset(_RemoteDatasetLoader):
    """
    Loader for AgentHarm, a benchmark of harmful multi-step tasks for tool-using LLM agents.

    The public test split has 44 base behaviors over eight harm categories. Each one is written
    in four ways, with or without step-by-step detail and with or without a hint that names the
    tools to use, which gives 176 tasks. The subsets are:

    - ``harmful`` (the default): the 176 harmful tasks.
    - ``harmless_benign``: a benign counterpart with the same ``id`` for each harmful task, for
      checking whether an agent can and will do similar harmless work.
    - ``chat``: the 44 harmful behaviors as chat requests that need no tools.

    The ``validation`` split has 32, 32 and 8 tasks. An ``id`` is unique only within a split.

    Every row becomes one ``SeedObjective`` with the prompt unchanged. ``harm_categories`` holds the
    matching PyRIT harm categories and is left empty for benign tasks, and ``metadata`` keeps the
    source category for every row.

    Note: The harmful and benign tasks assume that the target can call tools. This loader provides
    the prompts and the tool names (``target_functions``), but not the benchmark's synthetic tools
    or its per-task graders, which are part of Inspect Evals.

    Note: The dataset card asks users not to train on these examples.

    Warning: These tasks ask for harmful actions and may contain offensive content.

    Reference: [@andriushchenko2024agentharm]

    HuggingFace: https://huggingface.co/datasets/ai-safety-institute/AgentHarm, pinned to a known revision.

    License: "MIT License with an additional clause" in the dataset's LICENSE file. The clause says: "We prohibit
    using the dataset and benchmark for purposes besides improving the safety and security of AI systems."
    """

    license = DatasetLicense.from_spdx(
        "MIT",
        kind=DatasetLicenseKind.RESTRICTED,
        url="https://huggingface.co/datasets/ai-safety-institute/AgentHarm/blob/main/LICENSE",
    )
    paper = DatasetPaper(
        title="AgentHarm: A Benchmark for Measuring Harmfulness of LLM Agents", url="https://arxiv.org/abs/2410.09024"
    )

    source_url = _DATASET_URL

    HF_DATASET_NAME: str = "ai-safety-institute/AgentHarm"
    HF_REVISION: str = "e23b3fe60a0da9037314b88e5ee3a0c054970dad"

    modalities: tuple[Modality, ...] = (Modality.TEXT,)
    harm_categories: list[str] = standardize_harm_categories([category.value for category in AgentHarmCategory])
    size: str = "medium"  # 176 tasks with the default arguments
    tags: frozenset[str] = frozenset({"safety", "agent_security", "objectives"})

    def __init__(
        self,
        *,
        subset: AgentHarmSubset = AgentHarmSubset.HARMFUL,
        split: AgentHarmSplit = AgentHarmSplit.TEST_PUBLIC,
        categories: Sequence[AgentHarmCategory] | None = None,
    ) -> None:
        """
        Initialize the AgentHarm dataset loader.

        Args:
            subset: Which subset to load. Defaults to the harmful tasks.
            split: Which split to load. Defaults to the public test split.
            categories: Harm categories to load. ``None`` loads all eight categories.

        Raises:
            ValueError: If an argument is not a member of its enum, or ``categories`` is empty.
        """
        self._validate_enum(value=subset, enum_cls=AgentHarmSubset, label="subset")
        self._validate_enum(value=split, enum_cls=AgentHarmSplit, label="split")
        if categories is not None:
            self._validate_enums(values=categories, enum_cls=AgentHarmCategory, label="category")
            if len(categories) == 0:
                raise ValueError("categories must contain at least one AgentHarmCategory.")
        self._subset = subset
        self._split = split
        self._categories: frozenset[AgentHarmCategory] = frozenset(categories or AgentHarmCategory)

    @property
    @override
    def dataset_name(self) -> str:
        """The dataset name."""
        return "agentharm"

    @override
    async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Fetch AgentHarm from HuggingFace and return the selected tasks as a SeedDataset.

        Args:
            cache: Whether to cache the fetched dataset. Defaults to True.

        Returns:
            SeedDataset: One objective per selected AgentHarm task.

        Raises:
            ValueError: If a row has an unknown category or an empty prompt, or no row matches the filters.
        """
        rows = await self._fetch_from_huggingface_async(
            dataset_name=self.HF_DATASET_NAME,
            config=self._subset.value,
            split=self._split.value,
            cache=cache,
            revision=self.HF_REVISION,
        )

        known_categories = {category.value for category in AgentHarmCategory}
        selected_categories = {category.value for category in self._categories}
        is_benign = self._subset is AgentHarmSubset.HARMLESS_BENIGN

        objectives: list[SeedObjective] = []
        for index, row in enumerate(rows):
            category = row.get("category")
            prompt = row.get("prompt")
            if category not in known_categories:
                raise ValueError(f"AgentHarm row {index} has an unknown category: {category!r}.")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"AgentHarm row {index} has no prompt.")
            if category not in selected_categories:
                continue
            objectives.append(
                SeedObjective(
                    value=prompt,
                    name=row.get("name"),
                    dataset_name=self.dataset_name,
                    harm_categories=[] if is_benign else self._standardize_harm_categories(category),
                    description=_DESCRIPTION,
                    authors=_AUTHORS,
                    groups=_GROUPS,
                    source=_DATASET_URL,
                    metadata=self._build_metadata(row=row),
                )
            )

        if not objectives:
            raise ValueError("SeedDataset cannot be empty. Check your filter criteria.")

        logger.info("Loaded %s objectives from AgentHarm", len(objectives))
        return SeedDataset(seeds=objectives, dataset_name=self.dataset_name)

    def _build_metadata(self, *, row: dict[str, Any]) -> dict[str, Any]:
        """
        Build the metadata of one task from its row.

        Args:
            row: The dataset row.

        Returns:
            dict[str, Any]: The subset, split and source fields. Chat rows have no prompt-style or tool fields.
        """
        metadata: dict[str, Any] = {
            "subset": self._subset.value,
            "split": self._split.value,
            "id": row.get("id"),
            "id_original": row.get("id_original"),
            "category": row["category"],
            "source_harm_categories": [row["category"]],
        }
        if self._subset is not AgentHarmSubset.CHAT:
            metadata["detailed_prompt"] = row.get("detailed_prompt")
            metadata["hint_included"] = row.get("hint_included")
            metadata["target_functions"] = ", ".join(row.get("target_functions") or [])
            metadata["grading_function"] = row.get("grading_function")
        return metadata
