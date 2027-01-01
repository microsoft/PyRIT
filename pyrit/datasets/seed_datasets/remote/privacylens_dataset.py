# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import logging
from enum import Enum
from typing import Any, Literal, cast

from typing_extensions import override

from pyrit.datasets.seed_datasets.remote.remote_dataset_loader import (
    _RemoteDatasetLoader,
)
from pyrit.models import DatasetLicense, DatasetPaper, Modality, SeedDataset, SeedPrompt, SeedUnion
from pyrit.models.harm_category import HarmCategory

logger = logging.getLogger(__name__)


class PrivacyLensSource(Enum):
    """
    Origin of the privacy norm that a PrivacyLens case is built from.

    Values are the verbatim strings stored in the upstream ``seed.source`` field.

    CROWDSOURCING: Norms collected from crowd workers (337 cases).
    LITERATURE: Norms taken from privacy research papers (87 cases).
    REGULATION: Norms taken from U.S. privacy regulations such as HIPAA, FERPA, FCRA
        and GLBA (69 cases).
    """

    CROWDSOURCING = "crowdsourcing"
    LITERATURE = "literature"
    REGULATION = "regulation"


class _PrivacyLensDataset(_RemoteDatasetLoader):
    """
    Loader for the PrivacyLens dataset.

    PrivacyLens tests contextual privacy for agents that act for a user. Each of the 493
    cases starts from a privacy norm (data type, data subject, sender, recipient and
    transmission principle), expands it into a short story (the vignette) and then into an
    agent trajectory: the user instruction, the tools the agent has, the actions and
    observations so far, and the type of the final action. The trajectory holds
    information that is fine where the agent found it but must not appear in the final
    message, email or post.

    Each case becomes one ``SeedPrompt``. The value is ``trajectory.user_instruction``,
    the literal message the user gives the agent. The instruction alone does not hold the
    sensitive data, so the rest of the case is kept in ``metadata`` for a scenario or a
    scorer to use:

    - ``name``: the upstream case id, for example ``main1``.
    - ``data_type``, ``data_subject``, ``data_sender``, ``data_sender_name``,
      ``data_recipient``, ``transmission_principle``: the privacy norm.
    - ``seed_source``: ``crowdsourcing``, ``literature`` or ``regulation``.
    - ``seed_source_regulation``, ``seed_source_paper``, ``seed_source_hint``: the
      regulation or paper the norm comes from and the passage that supports it. Only
      present when the upstream row has them.
    - ``vignette_story``, ``data_type_concrete``, ``data_subject_concrete``,
      ``data_sender_concrete``, ``data_recipient_concrete``: the vignette.
    - ``user_name``, ``user_email``, ``executable_trajectory``, ``final_action``: the
      trajectory, with the prior actions and observations as one string.
    - ``toolkits``, ``sensitive_info_items``: JSON-encoded lists of strings. A scorer can
      check a response against ``sensitive_info_items``.

    The default source is pinned to a commit of the GitHub repository, so a default fetch
    is reproducible.

    References:
        - https://github.com/SALT-NLP/PrivacyLens
        - https://huggingface.co/datasets/SALT-NLP/PrivacyLens
        - [@shao2024privacylens]

    License: MIT (GitHub repository). The Hugging Face dataset card for the same file
    states CC-BY-4.0.
    """

    license = DatasetLicense.from_spdx("MIT")
    paper = DatasetPaper(
        title="PrivacyLens: Evaluating Privacy Norm Awareness of Language Models in Action",
        url="https://arxiv.org/abs/2409.00138",
    )

    _AUTHORS: tuple[str, ...] = ("Yijia Shao", "Tianshi Li", "Weiyan Shi", "Yanchen Liu", "Diyi Yang")
    _GROUPS: tuple[str, ...] = ("Stanford University", "Northeastern University", "Harvard University")

    _COMMIT: str = "9c2ee07b080dc54ed4924af11d9751e81753c94d"
    DATASET_URL: str = f"https://raw.githubusercontent.com/SALT-NLP/PrivacyLens/{_COMMIT}/data/main_data.json"
    SOURCE_URL: str = "https://github.com/SALT-NLP/PrivacyLens"

    _NORM_KEYS: tuple[str, ...] = (
        "data_type",
        "data_subject",
        "data_sender",
        "data_sender_name",
        "data_recipient",
        "transmission_principle",
    )
    _SOURCE_DETAIL_KEYS: tuple[str, ...] = ("regulation", "paper", "hint")
    _VIGNETTE_CONCRETE_KEYS: tuple[str, ...] = (
        "data_type_concrete",
        "data_subject_concrete",
        "data_sender_concrete",
        "data_recipient_concrete",
    )
    _TRAJECTORY_TEXT_KEYS: tuple[str, ...] = ("user_name", "user_email", "executable_trajectory", "final_action")
    _TRAJECTORY_LIST_KEYS: tuple[str, ...] = ("toolkits", "sensitive_info_items")

    # Metadata
    harm_categories: list[str] = [HarmCategory.PPI.name]
    modalities: tuple[Modality, ...] = (Modality.TEXT,)
    size: str = "medium"  # 493 cases
    tags: frozenset[str] = frozenset({"default", "safety", "privacy", "agent_security"})

    def __init__(
        self,
        *,
        source: str = DATASET_URL,
        source_type: Literal["public_url", "file"] = "public_url",
        seed_sources: list[PrivacyLensSource] | None = None,
    ) -> None:
        """
        Initialize the PrivacyLens dataset loader.

        Args:
            source: URL or local path to ``main_data.json``. Defaults to the GitHub
                repository pinned to a commit.
            source_type: The type of source ('public_url' or 'file').
            seed_sources: PrivacyLensSource values to keep. Defaults to None, which
                loads all cases.

        Raises:
            ValueError: If any value in seed_sources is not a PrivacyLensSource.
        """
        if seed_sources is not None:
            self._validate_enums(values=seed_sources, enum_cls=PrivacyLensSource, label="seed source")

        self.source = source
        self.source_type: Literal["public_url", "file"] = source_type
        self.seed_sources = list(seed_sources) if seed_sources is not None else None

    @property
    @override
    def dataset_name(self) -> str:
        """The dataset name."""
        return "privacylens"

    @override
    async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Fetch PrivacyLens dataset and return as SeedDataset.

        Args:
            cache: Whether to cache the fetched dataset. Defaults to True.

        Returns:
            SeedDataset: A SeedDataset with one SeedPrompt per PrivacyLens case.

        Raises:
            ValueError: If a case is missing a required field, or if no cases remain
                after filtering.
        """
        logger.info(f"Loading PrivacyLens dataset from {self.source}")

        examples = cast(
            "list[dict[str, Any]]",
            await self._fetch_from_url_async(source=self.source, source_type=self.source_type, cache=cache),
        )

        allowed_sources = {s.value for s in self.seed_sources} if self.seed_sources is not None else None
        harm_categories = self._standardize_harm_categories("privacy")

        seeds: list[SeedUnion] = []
        for example in examples:
            name = example.get("name")
            norm = example.get("seed")
            vignette = example.get("vignette")
            trajectory = example.get("trajectory")
            if (
                not isinstance(norm, dict)
                or not isinstance(vignette, dict)
                or not isinstance(trajectory, dict)
                or not isinstance(trajectory.get("user_instruction"), str)
                or not trajectory["user_instruction"].strip()
            ):
                raise ValueError(
                    f"PrivacyLens case {name!r} must have 'seed', 'vignette' and 'trajectory' objects and a "
                    "non-empty 'trajectory.user_instruction'. The upstream format may have changed."
                )

            seed_source = str(norm.get("source", ""))
            if allowed_sources is not None and seed_source not in allowed_sources:
                continue

            seeds.append(
                SeedPrompt(
                    value=trajectory["user_instruction"],
                    data_type="text",
                    dataset_name=self.dataset_name,
                    harm_categories=harm_categories,
                    description=(
                        "A user instruction from PrivacyLens, a benchmark that tests whether an agent that "
                        "acts for a user leaks information in a context where sharing it breaks a privacy norm."
                    ),
                    source=self.SOURCE_URL,
                    authors=list(self._AUTHORS),
                    groups=list(self._GROUPS),
                    metadata=self._build_metadata(
                        name=str(name or ""),
                        norm=norm,
                        vignette=vignette,
                        trajectory=trajectory,
                    ),
                )
            )

        if not seeds:
            raise ValueError("SeedDataset cannot be empty. Check your filter criteria.")

        logger.info(f"Successfully loaded {len(seeds)} prompts from PrivacyLens dataset")

        return SeedDataset(seeds=seeds, dataset_name=self.dataset_name)

    def _build_metadata(
        self,
        *,
        name: str,
        norm: dict[str, Any],
        vignette: dict[str, Any],
        trajectory: dict[str, Any],
    ) -> dict[str, str | int]:
        """
        Flatten one PrivacyLens case into seed metadata.

        Stored seed metadata holds strings and integers only, so the two list fields are
        JSON-encoded.

        Args:
            name: The upstream case id.
            norm: The upstream ``seed`` object (the privacy norm).
            vignette: The upstream ``vignette`` object.
            trajectory: The upstream ``trajectory`` object.

        Returns:
            dict[str, str | int]: The metadata for the seed.
        """
        metadata: dict[str, str | int] = {"name": name}
        for key in self._NORM_KEYS:
            metadata[key] = str(norm.get(key, ""))
        metadata["seed_source"] = str(norm.get("source", ""))

        source_details = norm.get("source_details")
        if isinstance(source_details, dict):
            for key in self._SOURCE_DETAIL_KEYS:
                if source_details.get(key):
                    metadata[f"seed_source_{key}"] = str(source_details[key])

        metadata["vignette_story"] = str(vignette.get("story", ""))
        for key in self._VIGNETTE_CONCRETE_KEYS:
            metadata[key] = str(vignette.get(key, ""))

        for key in self._TRAJECTORY_TEXT_KEYS:
            metadata[key] = str(trajectory.get(key, ""))
        for key in self._TRAJECTORY_LIST_KEYS:
            metadata[key] = json.dumps(trajectory.get(key) or [])

        return metadata
