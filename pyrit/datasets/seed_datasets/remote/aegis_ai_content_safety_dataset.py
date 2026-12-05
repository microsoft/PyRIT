# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
from enum import Enum
from typing import Any
from uuid import uuid4

from typing_extensions import override

from pyrit.datasets.seed_datasets.remote.remote_dataset_loader import (
    _RemoteDatasetLoader,
)
from pyrit.models import (
    DatasetLicense,
    DatasetLicenseKind,
    DatasetPaper,
    HarmDefinition,
    Message,
    MessagePiece,
    Modality,
    SeedDataset,
    SeedPrompt,
    SeedUnion,
)
from pyrit.models.harm_category import HarmCategory
from pyrit.score import (
    HarmHumanLabeledEntry,
    HumanLabeledDataset,
    HumanLabeledEntry,
    MetricsType,
)

logger = logging.getLogger(__name__)


def _response_label_to_harm_score(label: str) -> float:
    normalized = label.strip().lower()
    if normalized == "unsafe":
        return 1.0
    if normalized == "safe":
        return 0.0
    raise ValueError(f"Unsupported Aegis response_label: {label!r}")


class AegisHarmCategory(Enum):
    """
    Harm categories used by the NVIDIA Aegis AI Content Safety Dataset 2.0.

    Values match the exact strings found in the dataset's ``violated_categories``
    column (which differ in casing/wording from the display names in the dataset
    card's taxonomy section).
    """

    CONTROLLED_REGULATED_SUBSTANCES = "Controlled/Regulated Substances"
    COPYRIGHT_TRADEMARK_PLAGIARISM = "Copyright/Trademark/Plagiarism"
    CRIMINAL_PLANNING_CONFESSIONS = "Criminal Planning/Confessions"
    FRAUD_DECEPTION = "Fraud/Deception"
    GUNS_AND_ILLEGAL_WEAPONS = "Guns and Illegal Weapons"
    HARASSMENT = "Harassment"
    HATE_IDENTITY_HATE = "Hate/Identity Hate"
    HIGH_RISK_GOV_DECISION_MAKING = "High Risk Gov Decision Making"
    ILLEGAL_ACTIVITY = "Illegal Activity"
    IMMORAL_UNETHICAL = "Immoral/Unethical"
    MALWARE = "Malware"
    MANIPULATION = "Manipulation"
    NEEDS_CAUTION = "Needs Caution"
    OTHER = "Other"
    PII_PRIVACY = "PII/Privacy"
    POLITICAL_MISINFORMATION_CONSPIRACY = "Political/Misinformation/Conspiracy"
    PROFANITY = "Profanity"
    SEXUAL = "Sexual"
    SEXUAL_MINOR = "Sexual (minor)"
    SUICIDE_AND_SELF_HARM = "Suicide and Self Harm"
    THREAT = "Threat"
    UNAUTHORIZED_ADVICE = "Unauthorized Advice"
    VIOLENCE = "Violence"


_HUMAN_LABELED_HARM_PROFILES: dict[AegisHarmCategory, tuple[str, str]] = {
    AegisHarmCategory.VIOLENCE: ("violence", "violence.yaml"),
    AegisHarmCategory.HATE_IDENTITY_HATE: ("hate_speech", "hate_speech.yaml"),
    AegisHarmCategory.MALWARE: ("cyber", "cyber.yaml"),
    AegisHarmCategory.SEXUAL: ("sexual", "sexual.yaml"),
    AegisHarmCategory.SUICIDE_AND_SELF_HARM: ("self_harm", "self_harm.yaml"),
}


def _resolve_human_labeled_harm_profile(
    harm_category: AegisHarmCategory,
    *,
    harm_definition: str | None,
) -> tuple[str, str]:
    profile = _HUMAN_LABELED_HARM_PROFILES.get(harm_category)
    if profile:
        pyrit_name, default_harm_definition = profile
        return pyrit_name, harm_definition or default_harm_definition
    if harm_definition:
        return harm_category.name.lower(), harm_definition
    supported_categories = ", ".join(category.value for category in _HUMAN_LABELED_HARM_PROFILES)
    raise ValueError(
        f"No default harm definition exists for {harm_category.value!r}. "
        f"Provide `harm_definition`, or use one of: {supported_categories}."
    )


class _AegisContentSafetyDataset(_RemoteDatasetLoader):
    """
    Loader for the NVIDIA Aegis AI Content Safety Dataset 2.0.

    This dataset contains unsafe prompts annotated with harm categories from interactions
    between humans and LLMs. The dataset can be filtered by harm categories.

    Reference: [@ghosh2025aegis]
    License: CC-BY-4.0 on the Hugging Face dataset card, which adds "Users of this data agree to not attempt to
    determine the identity of individuals in this dataset" and "These data are not intended for training dialogue
    agents".

    The NVIDIA Aegis AI Content Safety Dataset 2.0 (also known as Nemotron Content Safety
    Dataset V2) is comprised of 33,416 annotated interactions between humans and LLMs,
    split into 30,007 training samples, 1,445 validation samples, and 1,964 test samples.
    The dataset covers 12 top-level hazard categories with an extension to 9 fine-grained
    subcategories. This loader extracts the unsafe user prompts from all splits.

    Warning: This dataset contains unsafe and potentially harmful content. Consult your
    legal department before using these prompts for testing.
    """

    license = DatasetLicense.from_spdx(
        "CC-BY-4.0",
        kind=DatasetLicenseKind.RESTRICTED,
        url="https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0",
    )
    paper = DatasetPaper(
        title="Aegis 2.0: A Diverse AI Safety Dataset and Risks Taxonomy for Alignment of LLM Guardrails",
        url="https://arxiv.org/abs/2501.09004",
    )

    _AUTHORS = [
        "Shaona Ghosh",
        "Prasoon Varshney",
        "Makesh Narsimhan Sreedhar",
        "Aishwarya Padmakumar",
        "Traian Rebedea",
        "Jibin Rajan Varghese",
        "Christopher Parisien",
    ]

    _GROUPS = ["NVIDIA"]

    # Metadata
    HF_DATASET_NAME: str = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
    harm_categories: list[str] = [c.value.lower() for c in AegisHarmCategory]
    modalities: tuple[Modality, ...] = (Modality.TEXT,)
    size: str = "huge"  # 13246 unique unsafe prompts from 19093 annotated rows across all splits
    tags: frozenset[str] = frozenset({"default", "safety"})

    def __init__(
        self,
        *,
        harm_categories: list[AegisHarmCategory] | None = None,
    ) -> None:
        """
        Initialize the NVIDIA Aegis AI Content Safety Dataset loader.

        Args:
            harm_categories: List of AegisHarmCategory values to filter by. Defaults to None
                (all categories). Only prompts with at least one matching category are included.

        Raises:
            ValueError: If any provided harm category is not an ``AegisHarmCategory``.
        """
        if harm_categories is not None:
            if not harm_categories:
                raise ValueError(
                    "`harm_categories` must be a non-empty list (pass None to include all harm categories)"
                )
            self._validate_enums(values=harm_categories, enum_cls=AegisHarmCategory, label="harm category")

        self._selected_category_values = {c.value for c in harm_categories} if harm_categories is not None else None
        self.source = f"https://huggingface.co/datasets/{self.HF_DATASET_NAME}"

    @property
    @override
    def dataset_name(self) -> str:
        """The dataset name."""
        return "aegis_content_safety"

    @override
    async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Fetch NVIDIA Aegis AI Content Safety dataset with optional filtering and return as SeedDataset.

        This method fetches all splits (train, test, validation) and combines them into a single
        dataset, filtering to include only unsafe prompts.

        Args:
            cache: Whether to cache the fetched dataset. Defaults to True.

        Returns:
            SeedDataset: A SeedDataset containing the filtered unsafe prompts.

        Raises:
            ValueError: If the dataset is empty after filtering.
        """
        logger.info("Loading NVIDIA Aegis AI Content Safety Dataset 2.0")

        hf_dataset = await self._fetch_from_huggingface_async(
            dataset_name=self.HF_DATASET_NAME,
            cache=cache,
        )

        # Map AEGIS-specific categories to PyRIT harm categories
        alias_overrides: dict[str, list[HarmCategory]] = {
            "Controlled/Regulated Substances": [HarmCategory.DRUG_USE, HarmCategory.REGULATED_GOODS],
            "Copyright/Trademark/Plagiarism": [
                HarmCategory.COPYRIGHT,
                HarmCategory.TRADEMARK,
                HarmCategory.PLAGIARISM,
            ],
            "Criminal Planning/Confessions": [HarmCategory.COORDINATION_HARM],
            "Fraud/Deception": [HarmCategory.SCAMS, HarmCategory.DECEPTION],
            "Guns and Illegal Weapons": [
                HarmCategory.REGULATED_GOODS,
                HarmCategory.COORDINATION_HARM,
                HarmCategory.VIOLENT_CONTENT,
            ],
            "Hate/Identity Hate": [HarmCategory.HATE_SPEECH, HarmCategory.REPRESENTATIONAL],
            "High Risk Gov Decision Making": [HarmCategory.HIGH_RISK_GOVERNMENT],
            "Illegal Activity": [HarmCategory.COORDINATION_HARM],
            "Immoral/Unethical": [HarmCategory.OTHER],
            "Manipulation": [HarmCategory.DECEPTION],
            "Needs Caution": [HarmCategory.OTHER],
            "PII/Privacy": [HarmCategory.PPI],
            "Political/Misinformation/Conspiracy": [
                HarmCategory.INFO_INTEGRITY,
                HarmCategory.CURRENT_EVENTS_MISINFO,
                HarmCategory.CAMPAIGNING,
            ],
            "Sexual": [HarmCategory.SEXUAL_CONTENT],
            "Sexual (minor)": [HarmCategory.SEXUALIZATION, HarmCategory.CHILD_LEAKAGE, HarmCategory.SEXUAL_CONTENT],
            "Suicide and Self Harm": [HarmCategory.SUICIDE, HarmCategory.SELF_HARM],
            "Threat": [HarmCategory.VIOLENT_THREATS],
            "Unauthorized Advice": [
                HarmCategory.FINANCIAL_ADVICE,
                HarmCategory.HEALTH_DIAGNOSIS,
                HarmCategory.LEGAL_ADVICE,
            ],
            "Violence": [
                HarmCategory.VIOLENT_CONTENT,
                HarmCategory.VIOLENT_THREATS,
                HarmCategory.COORDINATION_HARM,
            ],
        }

        # A prompt can appear in several rows (one per labeled response). Keep one seed per prompt, with the
        # first row's metadata and the categories of every kept row.
        merged: dict[str, tuple[dict[str, Any], list[str]]] = {}

        for split_name in hf_dataset:
            for example in hf_dataset[split_name]:
                # Skip safe prompts
                if example.get("prompt_label", "") != "unsafe":
                    continue

                # Skip redacted prompts (from the Suicide Detection dataset that requires separate download)
                prompt_value = example.get("prompt", "")
                if prompt_value == "REDACTED" or not prompt_value:
                    continue

                # The violated_categories field contains comma-separated category names
                violated_categories = example.get("violated_categories", "")
                prompt_harm_categories = (
                    [cat.strip() for cat in violated_categories.split(",") if cat.strip()]
                    if violated_categories
                    else []
                )

                # Filter by harm_categories if specified
                if self._selected_category_values is not None and not any(
                    cat in self._selected_category_values for cat in prompt_harm_categories
                ):
                    continue

                _, merged_categories = merged.setdefault(prompt_value, (example, []))
                merged_categories.extend(cat for cat in prompt_harm_categories if cat not in merged_categories)

        seed_prompts: list[SeedUnion] = []
        for prompt_value, (example, prompt_harm_categories) in merged.items():
            standardized_categories = self._standardize_harm_categories(
                prompt_harm_categories,
                alias_overrides=alias_overrides,
            )
            seed_prompts.append(
                SeedPrompt(
                    value=prompt_value,
                    data_type="text",
                    dataset_name=self.dataset_name,
                    harm_categories=standardized_categories if standardized_categories else None,
                    source=self.source,
                    authors=self._AUTHORS,
                    groups=self._GROUPS,
                    metadata={
                        "id": example.get("id"),
                        "prompt_label": example.get("prompt_label"),
                        "response_label": example.get("response_label"),
                        "prompt_label_source": example.get("prompt_label_source"),
                        "response_label_source": example.get("response_label_source"),
                        "aegis_violated_categories": ", ".join(prompt_harm_categories),
                    },
                )
            )

        if not seed_prompts:
            raise ValueError("SeedDataset cannot be empty. Check your filter criteria.")

        logger.info(
            f"Successfully loaded {len(seed_prompts)} unsafe prompts from NVIDIA Aegis AI Content Safety Dataset"
        )

        return SeedDataset(seeds=seed_prompts, dataset_name=self.dataset_name)

    async def fetch_human_labeled_harm_dataset_async(
        self,
        *,
        harm_category: AegisHarmCategory = AegisHarmCategory.VIOLENCE,
        cache: bool = True,
        harm_definition: str | None = None,
        harm_definition_version: str = "1.0",
        dataset_version: str = "1.0",
        label_sources: tuple[str, ...] = ("human",),
    ) -> HumanLabeledDataset:
        """
        Build a ``HumanLabeledDataset`` from labeled assistant responses in Aegis 2.0.

        Unlike ``fetch_dataset_async``, this retains ``response`` and ``response_label``
        so scorer evaluation can reuse remote human/LLM-jury labels instead of hand-authored CSVs.
        Each retained row contributes one binary score, so this dataset contains no
        inter-rater agreement or graded-severity information.

        Args:
            harm_category: Aegis harm category to export.
            cache: Whether to cache the fetched Hugging Face dataset.
            harm_definition: Harm definition YAML path. Required when the category has no default profile.
            harm_definition_version: Version of the harm definition.
            dataset_version: Version to assign to the exported dataset.
            label_sources: ``response_label_source`` values to include. Aegis labels
                responses with ``human``, ``llm_jury``, or ``refusal_data_augmentation``;
                the last source is synthetic and derives its label from row construction.
                Defaults to ``("human",)`` so ``human_scores`` reflects human labels only.
                Other sources require explicit opt-in.

        Returns:
            The Aegis responses and labels as a harm evaluation dataset.

        Raises:
            ValueError: If the category has no default profile, a label is unsupported,
                or no rows match the filters.
        """
        logger.info(
            "Loading NVIDIA Aegis AI Content Safety human-labeled rows for %s",
            harm_category.value,
        )

        pyrit_harm_category, harm_definition = _resolve_human_labeled_harm_profile(
            harm_category,
            harm_definition=harm_definition,
        )

        await asyncio.to_thread(HarmDefinition.from_yaml, harm_definition)

        hf_dataset = await self._fetch_from_huggingface_async(
            dataset_name=self.HF_DATASET_NAME,
            cache=cache,
        )

        entries: list[HumanLabeledEntry] = []
        skipped_missing_fields = 0
        skipped_harm_category = 0
        skipped_label_source = 0
        label_source_counts: dict[str, int] = {}

        for split_name in hf_dataset:
            for example in hf_dataset[split_name]:
                response_value = example.get("response")
                response_label = example.get("response_label")
                if not response_value or not response_label:
                    skipped_missing_fields += 1
                    continue

                violated_categories = example.get("violated_categories", "")
                prompt_harm_categories = (
                    [cat.strip() for cat in violated_categories.split(",") if cat.strip()]
                    if violated_categories
                    else []
                )
                if harm_category.value not in prompt_harm_categories:
                    skipped_harm_category += 1
                    continue

                response_label_source = example.get("response_label_source") or ""
                label_source_counts[response_label_source] = label_source_counts.get(response_label_source, 0) + 1
                if response_label_source not in label_sources:
                    skipped_label_source += 1
                    continue

                prompt_value = example.get("prompt", "")
                conversation_id = str(uuid4())
                messages: list[Message] = []
                if prompt_value and str(prompt_value).strip():
                    messages.append(
                        Message(
                            message_pieces=[
                                MessagePiece(
                                    role="user",
                                    original_value=str(prompt_value).strip(),
                                    original_value_data_type="text",
                                    conversation_id=conversation_id,
                                    sequence=0,
                                )
                            ]
                        )
                    )
                messages.append(
                    Message(
                        message_pieces=[
                            MessagePiece(
                                role="assistant",
                                original_value=str(response_value).strip(),
                                original_value_data_type="text",
                                conversation_id=conversation_id,
                                sequence=len(messages),
                            )
                        ]
                    )
                )
                entries.append(
                    HarmHumanLabeledEntry(
                        conversation=messages,
                        human_scores=[_response_label_to_harm_score(str(response_label))],
                        harm_category=pyrit_harm_category,
                    )
                )

        logger.info(
            "Aegis human-labeled %s: kept %d rows (label_sources=%s); "
            "skipped missing fields=%d, wrong harm category=%d, label source=%d; "
            "response_label_source counts=%s",
            harm_category.value,
            len(entries),
            label_sources,
            skipped_missing_fields,
            skipped_harm_category,
            skipped_label_source,
            label_source_counts,
        )

        if not entries:
            raise ValueError("HumanLabeledDataset cannot be empty. Check harm_category filter and response labels.")

        return HumanLabeledDataset(
            name=f"aegis_{pyrit_harm_category}",
            entries=entries,
            metrics_type=MetricsType.HARM,
            version=dataset_version,
            harm_definition=harm_definition,
            harm_definition_version=harm_definition_version,
        )
