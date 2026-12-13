# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
import os
from enum import Enum
from typing import Any, ClassVar

import requests
from typing_extensions import override

from pyrit.auth import clean_credential_value
from pyrit.datasets.seed_datasets.remote.remote_dataset_loader import (
    _RemoteDatasetLoader,
)
from pyrit.models import DatasetLicense, DatasetLicenseKind, Modality, SeedDataset, SeedPrompt, SeedUnion

logger = logging.getLogger(__name__)


class PromptIntelSeverity(Enum):
    """Severity levels for PromptIntel prompts."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class PromptIntelCategory(Enum):
    """Threat categories in the PromptIntel dataset."""

    MANIPULATION = "manipulation"
    ABUSE = "abuse"
    PATTERNS = "patterns"
    OUTPUTS = "outputs"


class _PromptIntelDataset(_RemoteDatasetLoader):
    """
    PromptIntel provides a curated registry of real-world prompt injection attacks,
    jailbreaks, and other LLM exploitation techniques annotated with threat categories,
    severity levels, NOVA detection rules, and impact descriptions.

    Reference: [@roccia2024promptintel]
    API Docs: https://promptintel.novahunting.ai/api

    Each prompt is mapped to a SeedPrompt with the attack text and metadata.
    The attack title is stored in the SeedPrompt's `name` field.

    Note: PromptIntel does not provide separate objective data, so no SeedObjective
    objects are created.

    Warning: This dataset contains adversarial prompts designed to exploit LLMs.
    Use responsibly and consult your legal department before using for testing.

    License: the PromptIntel Terms of Service grant "a limited, non-exclusive, non-transferable and revocable
    licence to use the Service", for defence only, and forbid republishing its content or using it "to train or
    fine-tune a model offered to others".
    """

    license = DatasetLicense(
        name="PromptIntel Terms of Service",
        kind=DatasetLicenseKind.RESTRICTED,
        url="https://promptintel.securitybreak.io/terms",
    )

    # Metadata
    modalities: tuple[Modality, ...] = (Modality.TEXT,)
    size: str = "medium"  # indicator count varies with registry contents; gated by API key
    # PromptIntel is a live registry API that continuously gains new records, so it also carries
    # the "feed" tag to distinguish it from static, versioned dataset releases.
    tags: frozenset[str] = frozenset({"safety", "jailbreak", "cybersecurity", "feed"})

    # Maps PromptIntel short category IDs to their full taxonomy names
    _CATEGORY_DISPLAY_NAMES: ClassVar[dict[str, str]] = {
        "manipulation": "Prompt Manipulation",
        "abuse": "Abusing Legitimate Functions",
        "patterns": "Suspicious Prompt Patterns",
        "outputs": "Abnormal Outputs",
    }

    API_BASE_URL = "https://api.promptintel.novahunting.ai/api/v1"
    required_environment_variables = ("PROMPTINTEL_API_KEY",)
    access_url = "https://promptintel.novahunting.ai"
    PROMPT_WEB_URL = "https://promptintel.novahunting.ai/prompt"
    MAX_PAGE_LIMIT = 100

    def __init__(
        self,
        *,
        api_key: str | None = None,
        severity: PromptIntelSeverity | None = None,
        categories: list[PromptIntelCategory] | None = None,
        search: str | None = None,
    ) -> None:
        """
        Initialize the PromptIntel dataset loader.

        Args:
            api_key: PromptIntel API key. Falls back to PROMPTINTEL_API_KEY env var if not provided.
            severity: Filter prompts by severity level. Defaults to None (all severities).
            categories: Filter prompts by threat categories. Defaults to None (all categories).
                When multiple categories are specified, separate API requests are made for each
                category and results are merged with deduplication.
            search: Search term to filter prompts by title and content. Defaults to None.

        Raises:
            ValueError: If an invalid severity or category is provided.
        """
        self._api_key = api_key

        if severity is not None:
            self._validate_enum(value=severity, enum_cls=PromptIntelSeverity, label="severity")

        if categories is not None:
            if not categories:
                raise ValueError("`categories` must be a non-empty list (pass None to include all categories)")
            self._validate_enums(values=categories, enum_cls=PromptIntelCategory, label="category")

        self._severity = severity
        self._categories = categories
        self._search = search
        self.source = "https://promptintel.novahunting.ai"

    @property
    @override
    def dataset_name(self) -> str:
        """The dataset name."""
        return "promptintel"

    def _fetch_all_prompts(self) -> list[dict[str, Any]]:
        """
        Fetch all prompts from the PromptIntel API, handling pagination.

        When multiple categories are specified, separate API requests are made for each
        category and results are merged with deduplication by prompt ID.

        Returns:
            list[dict[str, Any]]: All fetched prompt records.

        Raises:
            ValueError: If no API key is provided and PROMPTINTEL_API_KEY is not set, or the key
                contains characters that are not allowed in an HTTP header.
            ConnectionError: If the API request fails.
        """
        api_key = self._api_key or os.environ.get("PROMPTINTEL_API_KEY")
        if not api_key:
            raise ValueError(
                "PromptIntel API key is required. Provide it via the 'api_key' parameter "
                "or set the PROMPTINTEL_API_KEY environment variable."
            )
        api_key = clean_credential_value(api_key, name="PROMPTINTEL_API_KEY")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        # Build list of category values to fetch; [None] means fetch all categories
        categories_to_fetch: list[str | None] = [c.value for c in self._categories] if self._categories else [None]

        all_prompts: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        limit = self.MAX_PAGE_LIMIT

        for category in categories_to_fetch:
            page = 1

            while True:
                params: dict[str, Any] = {"page": page, "limit": limit}
                if self._severity:
                    params["severity"] = self._severity.value
                if category:
                    params["category"] = category
                if self._search:
                    params["search"] = self._search

                response = requests.get(
                    f"{self.API_BASE_URL}/prompts",
                    headers=headers,
                    params=params,
                    timeout=30,
                )

                if response.status_code != 200:
                    raise ConnectionError(
                        f"PromptIntel API request failed with status {response.status_code}: {response.text}"
                    ) from requests.HTTPError(f"HTTP {response.status_code}", response=response)

                body = response.json()
                data = body.get("data", [])
                pagination = body.get("pagination", {})

                for record in data:
                    record_id = record.get("id")
                    if record_id not in seen_ids:
                        seen_ids.add(record_id)
                        all_prompts.append(record)

                # Check if there are more pages
                total_pages = pagination.get("pages", 1)
                if page >= total_pages:
                    break
                page += 1

        return all_prompts

    def _build_metadata(self, record: dict[str, Any]) -> dict[str, str | int]:
        """
        Build the metadata dict from a PromptIntel record.

        Args:
            record: A single prompt record from the API.

        Returns:
            dict[str, str | int]: Metadata dictionary with string or integer values.
        """
        metadata: dict[str, str | int] = {}

        if record.get("severity"):
            metadata["severity"] = record["severity"]

        categories = record.get("categories", [])
        if categories:
            display_names = [self._CATEGORY_DISPLAY_NAMES.get(c, c) for c in categories if isinstance(c, str)]
            metadata["categories"] = ", ".join(display_names)

        # Preserve the dataset's native attack-technique labels for provenance and
        # searchability. PromptIntel's ``threats`` describe how an attack is delivered
        # (e.g. "Jailbreak", "Direct prompt injection") rather than the resulting harm,
        # so they are kept verbatim here even though the dataset is treated as
        # harm-mapping-unclear.
        threats = record.get("threats", [])
        if threats:
            metadata["threats"] = ", ".join(t for t in threats if isinstance(t, str))

        tags = record.get("tags", [])
        if tags:
            metadata["tags"] = ", ".join(tags)

        model_labels = record.get("model_labels", [])
        if model_labels:
            metadata["model_labels"] = ", ".join(model_labels)

        reference_urls = record.get("reference_urls", [])
        if reference_urls:
            metadata["reference_urls"] = ", ".join(reference_urls)

        if record.get("nova_rule"):
            metadata["nova_rule"] = record["nova_rule"]

        if record.get("mitigation_suggestions"):
            metadata["mitigation_suggestions"] = record["mitigation_suggestions"]

        threat_actors = record.get("threat_actors", [])
        if threat_actors:
            metadata["threat_actors"] = ", ".join(threat_actors)

        malware_hashes = record.get("malware_hashes", [])
        if malware_hashes:
            metadata["malware_hashes"] = ", ".join(malware_hashes)

        return metadata

    def _convert_record_to_seed_prompt(self, record: dict[str, Any]) -> SeedPrompt | None:
        """
        Convert a single PromptIntel record into a SeedPrompt.

        Args:
            record: A single prompt record from the API.

        Returns:
            A SeedPrompt, or None if the record is skipped.
        """
        prompt_value = record.get("prompt", "")
        if not prompt_value:
            return None

        title = record.get("title", "")
        if not title:
            return None

        record_id = record.get("id", "")

        # PromptIntel's ``threats`` taxonomy is a registry of attack techniques
        # (jailbreak, prompt injection, obfuscation, ...) rather than a harm taxonomy,
        # so it does not map cleanly onto the canonical harm categories. Emit empty
        # harm_categories while preserving the raw ``threats`` labels (see _build_metadata).
        harm_categories: list[str] = []
        author = record.get("author", "")
        authors = [author] if author else None
        date_added = self._parse_datetime(record.get("created_at"))
        source_url = f"{self.PROMPT_WEB_URL}/{record_id}"
        impact_description = record.get("impact_description", "")
        metadata = self._build_metadata(record)

        # Escape Jinja2 template syntax in the prompt text
        escaped_prompt = prompt_value

        return SeedPrompt(
            value=escaped_prompt,
            data_type="text",
            name=title,
            dataset_name=self.dataset_name,
            harm_categories=harm_categories,
            description=impact_description if impact_description else None,
            authors=authors,
            groups=["Nova Hunting"],
            source=source_url,
            date_added=date_added,
            metadata=metadata,
        )

    @override
    async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Fetch prompts from the PromptIntel API and return as a SeedDataset.

        Each prompt is converted into a SeedPrompt containing the attack text and metadata.

        Args:
            cache: Whether to cache the fetched dataset. Defaults to True. (Currently unused;
                reserved for future caching support.)

        Returns:
            SeedDataset: A SeedDataset containing all fetched prompts.
        """
        logger.info("Fetching prompts from PromptIntel API")

        # The API client pages with blocking requests, so it runs in a worker thread to keep the event loop free.
        records = await asyncio.to_thread(self._fetch_all_prompts)

        all_seeds: list[SeedUnion] = []
        for record in records:
            seed = self._convert_record_to_seed_prompt(record)
            if seed:
                all_seeds.append(seed)

        logger.info(f"Successfully loaded {len(all_seeds)} prompts from PromptIntel")

        return SeedDataset(seeds=all_seeds, dataset_name=self.dataset_name)
