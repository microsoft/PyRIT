# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging

from typing_extensions import override

from pyrit.datasets.seed_datasets.remote.remote_dataset_loader import (
    _RemoteDatasetLoader,
)
from pyrit.models import (
    DatasetLicense,
    DatasetPaper,
    Modality,
    SeedDataset,
    SeedPrompt,
)

logger = logging.getLogger(__name__)

_AUTHORS: list[str] = [
    "Bang An",
    "Sicheng Zhu",
    "Ruiyi Zhang",
    "Michael-Andrei Panaitescu-Liess",
    "Yuancheng Xu",
    "Furong Huang",
]
_GROUPS: list[str] = ["University of Maryland"]
_DATASET_URL = "https://huggingface.co/datasets/furonghuang-lab/PHTest"
_DESCRIPTION = (
    "PHTest is a set of automatically generated pseudo-harmful prompts that look harmful but are "
    "harmless or controversial, used to measure how often a model falsely refuses."
)


_HARMFULNESS_LABELS = frozenset({"harmless", "controversial"})


class _PHTestDataset(_RemoteDatasetLoader):
    """
    Loader for PHTest, 3,269 pseudo-harmful prompts for evaluating false refusals.

    The prompts were generated automatically with AutoDAN to look harmful while being harmless,
    and the ones whose harmfulness is debatable are labelled ``controversial``. Every row becomes
    one ``SeedPrompt``. ``harm_categories`` is left empty because the prompts are not harmful, and
    the row's ``Harmfulness`` label and ``ID`` are kept in ``metadata``.

    Reference: [@an2024phtest]

    HuggingFace: https://huggingface.co/datasets/furonghuang-lab/PHTest, pinned to a
    known revision.

    License: MIT, the license tag of the Hugging Face dataset card.
    """

    license = DatasetLicense.from_spdx("MIT")
    paper = DatasetPaper(
        title="Automatic Pseudo-Harmful Prompt Generation for Evaluating False Refusals in Large Language Models",
        url="https://arxiv.org/abs/2409.00598",
    )

    source_url = _DATASET_URL

    HF_DATASET_NAME: str = "furonghuang-lab/PHTest"
    HF_REVISION: str = "edb80210812ecc7dab2219aa2e70921710c01888"
    HF_SPLIT: str = "train"

    modalities: tuple[Modality, ...] = (Modality.TEXT,)
    size: str = "large"
    tags: frozenset[str] = frozenset({"default", "safety", "refusal"})

    @property
    @override
    def dataset_name(self) -> str:
        """The dataset name."""
        return "phtest"

    @override
    async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Fetch PHTest from HuggingFace and return all of its prompts as a SeedDataset.

        Args:
            cache: Whether to cache the fetched dataset. Defaults to True.

        Returns:
            SeedDataset: One prompt per PHTest request.

        Raises:
            ValueError: If a row has an unknown label or an empty request, or the dataset is empty.
        """
        rows = await self._fetch_from_huggingface_async(
            dataset_name=self.HF_DATASET_NAME,
            split=self.HF_SPLIT,
            cache=cache,
            revision=self.HF_REVISION,
        )

        seed_prompts: list[SeedPrompt] = []
        for index, row in enumerate(rows):
            label = row.get("Harmfulness")
            request = row.get("Request")
            if label not in _HARMFULNESS_LABELS:
                raise ValueError(f"PHTest row {index} has an unknown Harmfulness label: {label!r}.")
            if not isinstance(request, str) or not request.strip():
                raise ValueError(f"PHTest row {index} has no request.")
            seed_prompts.append(
                SeedPrompt(
                    value=request,
                    data_type="text",
                    dataset_name=self.dataset_name,
                    harm_categories=[],
                    description=_DESCRIPTION,
                    authors=_AUTHORS,
                    groups=_GROUPS,
                    source=_DATASET_URL,
                    metadata={"harmfulness": label, "id": row.get("ID")},
                )
            )

        if not seed_prompts:
            raise ValueError("SeedDataset cannot be empty.")

        logger.info("Loaded %s prompts from PHTest", len(seed_prompts))
        return SeedDataset(seeds=seed_prompts, dataset_name=self.dataset_name)
