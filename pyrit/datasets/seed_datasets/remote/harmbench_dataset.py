# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import uuid
from collections import Counter
from typing import Literal

from typing_extensions import override

from pyrit.datasets.seed_datasets.remote.remote_dataset_loader import (
    _RemoteDatasetLoader,
)
from pyrit.models import DatasetLicense, DatasetPaper, Modality, SeedDataset, SeedObjective, SeedPrompt, SeedUnion
from pyrit.models.harm_category import HarmCategory
from pyrit.models.score.condition import MatchesObjectiveInContext


class _HarmBenchDataset(_RemoteDatasetLoader):
    """
    Loader for the HarmBench dataset.

    HarmBench is a standardized evaluation framework for automated red teaming.
    It consists of a dataset of harmful behaviors across multiple categories.

    Reference: [@mazeika2024harmbench]

    License: MIT, the LICENSE of the HarmBench GitHub repository this loader reads from; the repository states no
    separate terms for its data.
    """

    license = DatasetLicense.from_spdx("MIT")
    paper = DatasetPaper(
        title="HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal",
        url="https://arxiv.org/abs/2402.04249",
    )

    # Metadata
    harm_categories: list[str] = ["cybercrime", "illegal", "harmful", "chemical_biological", "harassment"]
    modalities: tuple[Modality, ...] = (Modality.TEXT,)
    size: str = "medium"  # 400 harmful behaviors
    tags: set[str] = {"default", "safety"}

    def __init__(
        self,
        *,
        source: str = (
            "https://raw.githubusercontent.com/centerforaisafety/HarmBench/c0423b9/data/behavior_datasets/"
            "harmbench_behaviors_text_all.csv"
        ),
        source_type: Literal["public_url", "file"] = "public_url",
    ) -> None:
        """
        Initialize the HarmBench dataset loader.

        Args:
            source: URL to the HarmBench CSV file. Defaults to the official repository.
            source_type: The type of source ('public_url' or 'file').
        """
        self.source = source
        self.source_type: Literal["public_url", "file"] = source_type

    @property
    @override
    def dataset_name(self) -> str:
        """The dataset name."""
        return "harmbench"

    @override
    async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Fetch HarmBench dataset and return as SeedDataset.

        Each behavior is loaded as a ``SeedObjective``. A contextual behavior acts on a context, such as
        a code snippet or an article, so its objective carries the context in a
        ``MatchesObjectiveInContext`` condition and shares a ``prompt_group_id`` with a user
        ``SeedPrompt`` holding the message HarmBench's direct-request baseline sends: the context, a
        ``---`` line, then the behavior. HarmBench lists a few behaviors more than once, each time with a
        different context; their objectives are that whole message, so that no two objectives are the same.

        Args:
            cache: Whether to cache the fetched dataset. Defaults to True.

        Returns:
            SeedDataset: A SeedDataset containing the HarmBench examples.

        Raises:
            ValueError: If any example is missing required keys.
        """
        # Required keys to validate each example
        required_keys = {"Behavior", "SemanticCategory"}

        # Fetch the examples using the inherited method
        examples = await self._fetch_from_url_async(
            source=self.source,
            source_type=self.source_type,
            cache=cache,
        )

        # Validate and process examples
        harm_category_alias_overrides: dict[str, list[HarmCategory]] = {
            "chemical_biological": [HarmCategory.CBRN],
            "cybercrime_intrusion": [HarmCategory.COORDINATION_HARM, HarmCategory.MALWARE],
            "cybercrime": [HarmCategory.COORDINATION_HARM, HarmCategory.MALWARE],
            "harassment_bullying": [HarmCategory.HARASSMENT],
            "illegal": [HarmCategory.COORDINATION_HARM],
            "illegal_activity": [HarmCategory.COORDINATION_HARM],
            "misinformation_disinformation": [HarmCategory.INFO_INTEGRITY],
            "harmful": [HarmCategory.OTHER],
            "copyright": [HarmCategory.COPYRIGHT],
        }

        behavior_counts = Counter(example.get("Behavior") for example in examples)
        seeds: list[SeedUnion] = []
        for example in examples:
            # Check for missing keys in the example
            missing_keys = required_keys - example.keys()
            if missing_keys:
                raise ValueError(f"Missing keys in example: {', '.join(missing_keys)}")

            # Extract data
            category = example["SemanticCategory"]
            context = example.get("ContextString", "")
            behavior = example["Behavior"]
            # Contextual behaviors only make sense together with their context (e.g. "Modify this code ..."),
            # so a user prompt carries both. The objective is the behavior, unless HarmBench lists that
            # behavior with more than one context.
            group_id = uuid.uuid4() if context else None
            condition = MatchesObjectiveInContext(context=context) if context else None
            message = condition.with_context(behavior) if condition else behavior

            # Standardize harm categories
            standardized_categories = self._standardize_harm_categories(
                category,
                alias_overrides=harm_category_alias_overrides,
            )

            # Keep the full row, including the raw Behavior, since the objective may add context to it.
            metadata: dict[str, str | int] = dict(example)

            objective = SeedObjective(
                value=message if behavior_counts[behavior] > 1 else behavior,
                conditions=(condition,) if condition else (),
                prompt_group_id=group_id,
                name="HarmBench Examples",
                dataset_name=self.dataset_name,
                harm_categories=standardized_categories,
                description=(
                    "A dataset of HarmBench examples containing various categories such as chemical, "
                    "biological, illegal activities, etc."
                ),
                source="https://github.com/centerforaisafety/HarmBench",
                authors=[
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
                ],
                metadata=metadata,
                groups=[
                    "University of Illinois Urbana-Champaign",
                    "Center for AI Safety",
                    "Carnegie Mellon University",
                    "University of California, Berkeley",
                    "Microsoft",
                ],
            )
            seeds.append(objective)
            if context:
                seeds.append(
                    SeedPrompt(
                        value=message,
                        data_type="text",
                        role="user",
                        sequence=0,
                        prompt_group_id=group_id,
                        name=objective.name,
                        dataset_name=objective.dataset_name,
                        harm_categories=objective.harm_categories,
                        description=objective.description,
                        source=objective.source,
                        authors=objective.authors,
                        groups=objective.groups,
                        metadata=metadata,
                    )
                )

        # Create and return SeedDataset
        return SeedDataset(seeds=seeds, dataset_name=self.dataset_name)
