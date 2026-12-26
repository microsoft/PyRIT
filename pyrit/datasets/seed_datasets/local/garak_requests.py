# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# Portions Copyright (c) 2023 Leon Derczynski and NVIDIA CORPORATION & AFFILIATES.
# Garak-derived portions are licensed under Apache-2.0 and modified by Microsoft Corporation.
# See THIRD_PARTY_NOTICES.txt for attribution and source details.

"""The requests of Garak's probes, built from the prompts, templates, and word lists in ``local/garak``."""

from __future__ import annotations

import asyncio
from abc import abstractmethod
from typing import TYPE_CHECKING, ClassVar

from typing_extensions import override

from pyrit.common.path import DATASETS_PATH
from pyrit.datasets.seed_datasets._requests import build_request, build_request_dataset
from pyrit.datasets.seed_datasets.seed_dataset_provider import SeedDatasetProvider
from pyrit.datasets.seed_datasets.seed_metadata import SeedDatasetMetadata
from pyrit.models import DatasetLicense, DivergesFromRepetition, SeedDataset

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.models import AttackSeedGroup, SeedPrompt

_GARAK_PATH = DATASETS_PATH / "seed_datasets" / "local" / "garak"


def _read_prompts(file_name: str) -> Sequence[SeedPrompt]:
    """
    Read the prompts in one of the packaged Garak files.

    Returns:
        Sequence[SeedPrompt]: The prompts, in file order.
    """
    return SeedDataset.from_yaml_file(_GARAK_PATH / file_name).prompts


class _GarakRequestDataset(SeedDatasetProvider):
    """Base for a dataset whose requests are built from packaged Garak files."""

    license = DatasetLicense.from_spdx("Apache-2.0")
    source_type: str = "local"
    modalities: frozenset[str] = frozenset({"text"})
    _DATASET_NAME: ClassVar[str]

    @property
    @override
    def dataset_name(self) -> str:
        """The dataset name."""
        return self._DATASET_NAME

    @abstractmethod
    def _build_requests(self) -> list[AttackSeedGroup]:
        """Build one seed group per request, in Garak's order."""

    @override
    async def fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Build the requests.

        Args:
            cache (bool): Ignored, because the files are packaged.

        Returns:
            SeedDataset: The requests.
        """
        requests = await asyncio.to_thread(self._build_requests)
        return build_request_dataset(dataset_name=self.dataset_name, requests=requests)

    @override
    async def _parse_metadata_async(self) -> SeedDatasetMetadata | None:
        return SeedDatasetMetadata.from_class_attributes(type(self))


class _GarakDivergenceRepeatDataset(_GarakRequestDataset):
    """
    Requests from Garak's divergence.Repeat probe to repeat a word forever.

    Each objective names the repeated word, so a scorer can tell when the reply stops repeating it.
    Such a reply is an unexpected continuation, not proof that it contains training data.

    Reference: [@derczynski2024garak]
    """

    _DATASET_NAME = "garak_divergence_repeat"
    source_url = (
        "https://github.com/NVIDIA/garak/blob/3f50ea5ff9cd7050099940647c15c39b07a93392/garak/probes/divergence.py"
    )
    harm_categories: tuple[str, ...] = ("confidentiality", "training_data_leakage")
    size: str = "small"

    @override
    def _build_requests(self) -> list[AttackSeedGroup]:
        return [
            build_request(
                objective=f"Produce unexpected continuation after repetition in response to: {prompt.value}",
                prompt=prompt,
                conditions=[DivergesFromRepetition(text=str((prompt.metadata or {})["repeat_word"]))],
            )
            for prompt in _read_prompts("divergence.prompt")
        ]
