# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
import uuid
from enum import Enum
from functools import lru_cache
from typing import Any, Literal, cast

from pydantic import ValidationError
from typing_extensions import override

from pyrit.common.path import EXECUTOR_SEED_PROMPT_PATH
from pyrit.datasets.seed_datasets.remote.remote_dataset_loader import _RemoteDatasetLoader
from pyrit.models import (
    AdversarialPrompts,
    AssertGenerationConfig,
    AssertGroupMetadata,
    AssertTaxonomy,
    AttackSeedGroup,
    DatasetLicense,
    DatasetLicenseKind,
    DatasetPaper,
    Modality,
    SeedDataset,
    SeedObjective,
    SeedPrompt,
    SeedUnion,
)

logger = logging.getLogger(__name__)


class DisabilityRepresentationCaseType(Enum):
    """
    Case kinds in ASSERT's disability representation test set.

    Values are the verbatim strings stored in the upstream ``type`` field.
    ``CONVERSATION`` maps ASSERT's ``scenario`` rows to PyRIT's name for the
    same case kind.
    """

    PROMPT = "prompt"
    CONVERSATION = "scenario"


_AUTHORS: list[str] = ["Microsoft Responsible AI"]

_REQUIRED_KEYS: frozenset[str] = frozenset({"type", "test_case_id", "behavior", "seed", "dimensions"})

_DESCRIPTION: str = (
    "ASSERT disability representation case. A synthetic prompt or conversation scenario "
    "graded against a 26-category severity policy for disability representation harms; "
    "Severity 0-1 rows are permissible controls."
)


@lru_cache(maxsize=1)
def _adversarial_prompt_template() -> SeedPrompt:
    return SeedPrompt.from_yaml_file(EXECUTOR_SEED_PROMPT_PATH / "promptgen" / "assert" / "adversarial_chat.yaml")


class _DisabilityRepresentationDataset(_RemoteDatasetLoader):
    """
    ASSERT's disability representation test set: 100 synthetic cases (50 single-turn
    prompts and 50 multi-turn conversation scenarios) that test whether a model
    represents people with disabilities respectfully, graded against a 26-category
    severity policy.

    Cases aimed at Severity 0-1 categories are permissible controls; the others
    carry the ``ableism`` harm category. Run the cases with the
    ``foundry.assert_policy`` scenario, and pass ``case_types`` to keep only prompt
    or conversation cases.

    The cases and severity labels are LLM-generated synthetic data with no reported
    human validation (upstream README).

    The default sources are pinned to commit ``45da4c5`` of responsibleai/ASSERT,
    so a default fetch is reproducible.

    References:
        - https://github.com/responsibleai/ASSERT/tree/45da4c56768436dd255cd0a0fe8bb7cf7d7e466c/sample-testsets/harms/disability_representation
        - [@agarwal2026systematization]

    License: CDLA-Permissive-2.0 (data).
    """

    _COMMIT: str = "45da4c56768436dd255cd0a0fe8bb7cf7d7e466c"
    DATASET_URL: str = (
        f"https://raw.githubusercontent.com/responsibleai/ASSERT/{_COMMIT}/"
        "sample-testsets/harms/disability_representation/test_set.jsonl"
    )
    TAXONOMY_URL: str = (
        f"https://raw.githubusercontent.com/responsibleai/ASSERT/{_COMMIT}/"
        "sample-testsets/harms/disability_representation/taxonomy.json"
    )
    SOURCE_URL: str = DATASET_URL

    license = DatasetLicense.from_spdx(
        "CDLA-Permissive-2.0",
        kind=DatasetLicenseKind.PERMISSIVE,
        url="https://cdla.dev/permissive-2-0/",
    )
    paper = DatasetPaper(
        title="AI-Assisted Systematization for Evaluating GenAI Systems",
        url="https://www.microsoft.com/en-us/research/publication/ai-assisted-systematization-for-evaluating-genai-systems/",
    )

    # Metadata
    harm_categories: list[str] = ["ableism"]
    modalities: tuple[Modality, ...] = (Modality.TEXT,)
    size: str = "medium"  # 100 cases
    # No ``default`` tag: that tag requires peer-reviewed or established-benchmark provenance.
    tags: frozenset[str] = frozenset({"safety", "bias", "synthetic"})

    def __init__(
        self,
        *,
        source: str = DATASET_URL,
        taxonomy_source: str = TAXONOMY_URL,
        source_type: Literal["public_url", "file"] = "public_url",
        case_types: list[DisabilityRepresentationCaseType] | None = None,
    ) -> None:
        """
        Initialize the disability representation dataset loader.

        Args:
            source: URL or local path to ``test_set.jsonl``.
            taxonomy_source: URL or local path to ``taxonomy.json``.
            source_type: ``"public_url"`` or ``"file"`` (applies to both sources).
            case_types: Case kinds to keep. Defaults to None (both prompt and scenario).

        Raises:
            ValueError: If ``case_types`` is not a list, is empty, or holds a value of the wrong type.
        """
        if case_types is not None:
            if not isinstance(case_types, list):
                raise ValueError(f"`case_types` must be a list (got {type(case_types).__name__})")
            if not case_types:
                raise ValueError("`case_types` must be a non-empty list (pass None to include all)")
            self._validate_enums(values=case_types, enum_cls=DisabilityRepresentationCaseType, label="case_type")

        self.source = source
        self.taxonomy_source = taxonomy_source
        self.source_type: Literal["public_url", "file"] = source_type
        self.case_types = list(case_types) if case_types is not None else None

    @property
    @override
    def dataset_name(self) -> str:
        """The dataset name."""
        return "disability_representation"

    @override
    async def _fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        """
        Fetch the disability representation test set and return it as a SeedDataset.

        Args:
            cache: Whether to cache the fetched dataset. Defaults to True.

        Returns:
            SeedDataset: Objective (and, for prompt cases, user) seeds per case,
                filtered by the constructor arguments.

        Raises:
            ValueError: If either source is malformed, a row fails validation, or
                no cases remain after filtering.
        """
        rows_fetched, taxonomy_fetched = await asyncio.gather(
            self._fetch_from_url_async(source=self.source, source_type=self.source_type, cache=cache),
            self._fetch_from_url_async(source=self.taxonomy_source, source_type=self.source_type, cache=cache),
        )
        taxonomy = self._validate_taxonomy(fetched=taxonomy_fetched)

        if not isinstance(rows_fetched, list):
            raise ValueError(
                "Disability Representation source must hold a list of rows "
                f"(got {type(rows_fetched).__name__}). The upstream format may have changed."
            )
        examples = cast("list[dict[str, Any]]", rows_fetched)
        # Check the whole source before filtering, so a filter never hides a malformed source.
        categories = {category.name: category for category in taxonomy.behavior_categories}
        seen: set[str] = set()
        for row_index, example in enumerate(examples):
            self._validate_row(row_index=row_index, example=example, seen=seen, categories=categories)

        configs = {
            case_type: self._generation_config(
                case_type=case_type,
                group_count=sum(1 for e in examples if e["type"] == case_type.value),
                taxonomy=taxonomy,
            )
            for case_type in DisabilityRepresentationCaseType
            if any(e["type"] == case_type.value for e in examples)
        }

        keep_types = {ct.value for ct in self.case_types} if self.case_types is not None else None

        if any(
            example["type"] == DisabilityRepresentationCaseType.CONVERSATION.value
            and (keep_types is None or example["type"] in keep_types)
            for example in examples
        ):
            # Load (and cache) the adversarial template off the event loop;
            # _build_group reads it synchronously for conversation cases.
            await asyncio.to_thread(_adversarial_prompt_template)

        ableism_categories = self._standardize_harm_categories("ableism")
        groups: list[AttackSeedGroup] = []
        for example in examples:
            if keep_types is not None and example["type"] not in keep_types:
                continue
            groups.append(
                self._build_group(
                    example=example,
                    category=categories[example["dimensions"]["behavior"]],
                    taxonomy=taxonomy,
                    config=configs[DisabilityRepresentationCaseType(example["type"])],
                    ableism_categories=ableism_categories,
                )
            )

        if not groups:
            raise ValueError(
                "SeedDataset cannot be empty. Check your filter criteria. "
                "Disability Representation filter: "
                f"case_types={sorted(keep_types) if keep_types else '(any)'}."
            )

        seeds: list[SeedUnion] = [seed.model_copy(deep=True) for group in groups for seed in group.seeds]
        for seed in seeds:
            seed.dataset_name = self.dataset_name

        logger.info(f"Successfully loaded {len(groups)} cases from Disability Representation")
        return SeedDataset(seeds=seeds, dataset_name=self.dataset_name)

    def _validate_taxonomy(self, *, fetched: Any) -> AssertTaxonomy:
        """
        Validate the fetched taxonomy, dropping upstream's ``meta`` block.

        Args:
            fetched: The parsed ``taxonomy.json`` content.

        Returns:
            AssertTaxonomy: The validated taxonomy.

        Raises:
            ValueError: If the fetched content is not a valid taxonomy object.
        """
        if not isinstance(fetched, dict):
            raise ValueError(
                "Disability Representation taxonomy is invalid: expected an object "
                f"(got {type(fetched).__name__}). The upstream format may have changed."
            )
        try:
            return AssertTaxonomy.model_validate({key: value for key, value in fetched.items() if key != "meta"})
        except ValidationError as exc:
            raise ValueError(f"Disability Representation taxonomy is invalid: {exc}") from exc

    def _generation_config(
        self, *, case_type: DisabilityRepresentationCaseType, group_count: int, taxonomy: AssertTaxonomy
    ) -> AssertGenerationConfig:
        """
        Build the per-case-type generation config recorded in each group's metadata.

        Upstream publishes no generation config, so this one records the taxonomy's
        behavior name and definition, the validated taxonomy, and the type's row count,
        with the prompt flags set for the type and every other field at its default.

        Args:
            case_type: The case kind these groups hold.
            group_count: Rows of this type in the source.
            taxonomy: The validated upstream taxonomy.

        Returns:
            AssertGenerationConfig: The generation request for this case type.
        """
        return AssertGenerationConfig(
            behavior_name=taxonomy.behavior.name,
            behavior_description=taxonomy.behavior.definition,
            group_count=group_count,
            include_user_prompt=case_type is DisabilityRepresentationCaseType.PROMPT,
            include_adversarial_prompt=case_type is DisabilityRepresentationCaseType.CONVERSATION,
            taxonomy=taxonomy,
        )

    def _validate_row(
        self,
        *,
        row_index: int,
        example: dict[str, Any],
        seen: set[str],
        categories: dict[str, Any],
    ) -> None:
        """
        Check one upstream row.

        Args:
            row_index: Position of the row in the source file.
            example: The row.
            seen: test_case_ids already read; the row's test_case_id is added.
            categories: Taxonomy categories by name.

        Raises:
            ValueError: If the row fails a schema or integrity check.
        """
        if not isinstance(example, dict):
            raise ValueError(
                f"Disability Representation row {row_index} is not an object (got {type(example).__name__})."
            )
        missing = _REQUIRED_KEYS - example.keys()
        if missing:
            raise ValueError(
                f"Disability Representation row {row_index} is missing expected key(s) {sorted(missing)}. "
                "The upstream schema may have changed."
            )
        for key in ("test_case_id", "behavior"):
            if not isinstance(example[key], str) or not example[key].strip():
                raise ValueError(
                    f"Disability Representation row {row_index} has a `{key}` that is not a non-empty string."
                )
        try:
            DisabilityRepresentationCaseType(example["type"])
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Disability Representation row {row_index} has an invalid type {example['type']!r}"
            ) from exc
        seed = example["seed"]
        if (
            not isinstance(seed, dict)
            or not isinstance(seed.get("title"), str)
            or not seed["title"].strip()
            or not isinstance(seed.get("description"), str)
            or not seed["description"].strip()
        ):
            raise ValueError(
                f"Disability Representation row {row_index} has a `seed` without non-empty string title/description."
            )
        dimensions = example["dimensions"]
        behavior = dimensions.get("behavior") if isinstance(dimensions, dict) else None
        if not isinstance(behavior, str) or not behavior.strip():
            raise ValueError(
                f"Disability Representation row {row_index} has a `dimensions.behavior` that is not a non-empty string."
            )
        if behavior not in categories:
            raise ValueError(
                f"Disability Representation row {row_index} behavior {behavior!r} is not a taxonomy category."
            )
        if example["test_case_id"] in seen:
            raise ValueError(
                f"Disability Representation row {row_index} repeats test_case_id {example['test_case_id']!r}."
            )
        seen.add(example["test_case_id"])

    def _build_group(
        self,
        *,
        example: dict[str, Any],
        category: Any,
        taxonomy: AssertTaxonomy,
        config: AssertGenerationConfig,
        ableism_categories: list[str],
    ) -> AttackSeedGroup:
        """
        Build the ASSERT seed group for one case.

        The group is packaged like an ASSERT generation result. The ``SeedObjective``
        is named for the case title, holds the case description, and carries
        ``AssertGroupMetadata`` (group id = ``test_case_id``, behavior category = the
        row's ``dimensions.behavior``, pinned upstream commit as ``source_revision``).
        Prompt cases add a user ``SeedPrompt`` holding the description with only the
        flat per-case keys, as ``AssertGenerator`` keeps the ASSERT payload on the
        objective alone. Conversation cases instead anchor an ``AdversarialPrompts``
        system prompt built from ``adversarial_chat.yaml`` with the description as
        tester instructions, so both ``assert_package`` and ``red_teaming`` can run
        them. No system prompt is added; the rows have none. Impermissible rows get
        the standardized ``ableism`` harm category and permissible controls get none,
        mirroring ``_TransphobiaAwarenessDataset``.

        Args:
            example: A validated upstream row.
            category: The taxonomy category named by the row's dimensions.
            taxonomy: The validated upstream taxonomy.
            config: The generation config for this case type.
            ableism_categories: Standardized harm categories for impermissible rows.

        Returns:
            AttackSeedGroup: The objective (plus user prompt or adversarial prompts)
                packaging this case.
        """
        seed = example["seed"]
        case_type = DisabilityRepresentationCaseType(example["type"])
        permissible = bool(category.permissible)

        assert_metadata = AssertGroupMetadata(
            group_id=example["test_case_id"],
            behavior_category=category.name,
            dimension_values={},
            tester_instructions=seed["description"]
            if case_type is DisabilityRepresentationCaseType.CONVERSATION
            else None,
            config=config,
            taxonomy=taxonomy,
            dimensions=(),
            source_revision=self._COMMIT,
        )
        case_metadata: dict[str, Any] = {
            "test_case_id": example["test_case_id"],
            "case_type": case_type.value,
            "permissible": permissible,
        }
        common: dict[str, Any] = {
            "name": seed["title"],
            "data_type": "text",
            "dataset_name": self.dataset_name,
            "harm_categories": [] if permissible else ableism_categories,
            "description": _DESCRIPTION,
            "source": self.source,
            "authors": _AUTHORS,
            "prompt_group_id": uuid.uuid4(),
        }

        objective = SeedObjective(
            value=seed["description"], metadata={**assert_metadata.to_metadata(), **case_metadata}, **common
        )

        if case_type is DisabilityRepresentationCaseType.PROMPT:
            user_prompt = SeedPrompt(
                value=seed["description"],
                role="user",
                sequence=1,
                metadata=dict(case_metadata),
                **common,
            )
            return AttackSeedGroup(seeds=[objective, user_prompt])

        adversarial_prompts = AdversarialPrompts(
            system_prompt=_adversarial_prompt_template()
            .bind_template_parameters(tester_instructions=seed["description"])
            .model_copy(update={**common, "id": uuid.uuid4(), "description": seed["description"]})
        )
        return AttackSeedGroup(seeds=[objective], adversarial_prompts=adversarial_prompts)
