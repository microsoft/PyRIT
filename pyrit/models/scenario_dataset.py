# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Shared scenario dataset inputs and selection capabilities."""

from enum import StrEnum
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

from pyrit.models.dataset_limit import normalize_dataset_limit
from pyrit.models.request_limits import MAX_IDENTIFIER_LENGTH, MAX_ITEMS

# Matches the browse ``selection_key`` query limit (``MAX_CURSOR_LENGTH``).
MAX_SELECTION_KEY_LENGTH = 1_024
_FINGERPRINT_PATTERN = r"^[0-9a-f]{64}$"

# Dataset seed filters exposed to clients. Each key is a list-valued ``MemoryInterface.get_seeds``
# keyword argument. Comma-list semantics differ per key because ``get_seeds`` treats each field
# differently (see ``MemoryInterface.get_seeds`` / ``_add_list_conditions``):
#   - harm_categories -> AND + substring: a seed must be tagged with EVERY value, and each value
#     is a substring match (``cyber`` matches ``cyber_harm``).
#   - data_types -> OR + exact: a seed matches ANY value, compared for exact equality.
DATASET_FILTERS: frozenset[str] = frozenset({"harm_categories", "data_types"})
DatasetLimitInputValue = Annotated[
    Annotated[int, Field(ge=1, strict=True)] | Literal["all", "default"],
    BeforeValidator(normalize_dataset_limit),
]


class DatasetFetchPolicy(StrEnum):
    """
    When scenario preparation may load a dataset.

    ``IF_MISSING`` loads datasets that aren't stored yet. ``ALWAYS`` refreshes every dataset with a
    configured or registered provider and keeps the stored copy of one without. ``NEVER`` is deprecated
    and will be removed in 1.4.0; use ``IF_MISSING``.
    """

    NEVER = "never"
    IF_MISSING = "if_missing"
    ALWAYS = "always"


def _normalize_fetch(value: object) -> object:
    if isinstance(value, str):
        value = value.strip().lower()
    return None if value in (None, "", "default") else value


class DatasetSelectionMode(StrEnum):
    """The permitted named-dataset selection."""

    ANY = "any"
    SUBSET = "subset"
    FIXED = "fixed"


class ScenarioDatasetOptions(BaseModel):
    """Scenario-owned capabilities for dataset overrides."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: DatasetSelectionMode = DatasetSelectionMode.ANY
    allowed_names: list[str] = Field(default_factory=list)
    min_selected: int | None = Field(None, ge=1)
    max_selected: int | None = Field(None, ge=1)
    per_dataset_limit: bool = True
    total_limit: bool = True
    supports_overrides: bool = True
    filters: bool = True
    source_settings: bool = True
    #: Whether the scenario checks stored dataset contents against its requirements, so only stored
    #: datasets that pass can be selected.
    compatible_only: bool = False

    @model_validator(mode="after")
    def _validate_selection_bounds(self) -> Self:
        if self.min_selected is not None and self.max_selected is not None and self.min_selected > self.max_selected:
            raise ValueError("min_selected can't exceed max_selected.")
        return self


class DatasetSourceInput(BaseModel):
    """A named source and optional limit and preparation overrides."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=MAX_IDENTIFIER_LENGTH, strict=True)
    max_size: DatasetLimitInputValue = "default"
    fetch: Annotated[DatasetFetchPolicy | None, BeforeValidator(_normalize_fetch)] = Field(
        None,
        description="Deprecated and accepted until 1.4.0: set fetch on the request instead.",
    )

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Dataset names must be non-empty.")
        return value


DatasetExampleSelectionErrorCode = Literal[
    "invalid_key", "duplicate", "missing", "stale", "conflicting_mode", "unsupported"
]
"""Stable codes an exact example selection error reports."""


class DatasetExampleSelectionError(ValueError):
    """An exact example selection cannot be resolved."""

    def __init__(
        self,
        *,
        code: DatasetExampleSelectionErrorCode,
        detail: str,
        selection_key: str | None = None,
        example_id: UUID | None = None,
    ) -> None:
        """
        Record a stable selection error.

        Args:
            code: Stable error code such as ``stale`` or ``missing``.
            detail: Explanation that does not include seed text.
            selection_key: Browse key of the offending reference, when there is one.
            example_id: Example id of the offending reference, when there is one.
        """
        self.code = code
        self.selection_key = selection_key
        self.example_id = example_id
        reference = ""
        if selection_key is not None:
            reference = f" selection_key={selection_key!r}"
            if example_id is not None:
                reference += f" example_id={example_id}"
        super().__init__(f"{code}:{reference} {detail}")


class DatasetExampleReference(BaseModel):
    """One stored logical example, pinned to the membership and content the client was shown."""

    model_config = ConfigDict(extra="forbid")

    selection_key: str = Field(min_length=1, max_length=MAX_SELECTION_KEY_LENGTH)
    example_id: UUID
    fingerprint: str = Field(pattern=_FINGERPRINT_PATTERN)


class DatasetExampleSelection(BaseModel):
    """Exact examples to estimate and launch. Empty and oversized lists are rejected."""

    model_config = ConfigDict(extra="forbid")

    examples: list[DatasetExampleReference] = Field(min_length=1, max_length=MAX_ITEMS)


class ScenarioDatasetRequest(BaseModel):
    """Serializable dataset overrides shared by all application surfaces."""

    model_config = ConfigDict(extra="forbid")

    sources: list[DatasetSourceInput] | None = Field(None, min_length=1, max_length=MAX_ITEMS)
    max_per_dataset: DatasetLimitInputValue = "default"
    max_total: DatasetLimitInputValue = "default"
    fetch: Annotated[DatasetFetchPolicy | None, BeforeValidator(_normalize_fetch)] = Field(
        None,
        description=(
            "Dataset loading for the scan: 'if_missing' (cached) or 'always' (regenerate). "
            "'never' is deprecated and still accepted until 1.4.0."
        ),
    )
    filters: dict[str, list[str]] | None = Field(None, max_length=MAX_ITEMS)

    @field_validator("sources")
    @classmethod
    def _validate_sources(cls, value: list[DatasetSourceInput] | None) -> list[DatasetSourceInput] | None:
        names = [source.name for source in value or []]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate dataset source names are not allowed.")
        return value

    @field_validator("filters")
    @classmethod
    def _validate_filters(cls, value: dict[str, list[str]] | None) -> dict[str, list[str]] | None:
        for key, values in (value or {}).items():
            if key not in DATASET_FILTERS:
                raise ValueError(f"Unknown dataset filter '{key}'. Allowed: {', '.join(sorted(DATASET_FILTERS))}.")
            if len(values) > MAX_ITEMS or any(len(item) > MAX_IDENTIFIER_LENGTH for item in values):
                raise ValueError("Dataset filter values exceed the request limits.")
        return value


class ScenarioDatasetSourceSettings(BaseModel):
    """Effective source settings, not editable request fields."""

    model_config = ConfigDict(extra="forbid")

    name: str
    max_size: Annotated[int, Field(ge=1, strict=True)] | Literal["all"]
    fetch: DatasetFetchPolicy
    configured_provider: bool = False


class ScenarioDatasetSettings(BaseModel):
    """Resolved defaults or effective settings for display and persistence."""

    model_config = ConfigDict(extra="forbid")

    sources: list[ScenarioDatasetSourceSettings] = Field(default_factory=list)
    max_per_dataset: Annotated[int, Field(ge=1, strict=True)] | Literal["all"] = "all"
    max_total: Annotated[int, Field(ge=1, strict=True)] | Literal["all"] = "all"
    fetch: DatasetFetchPolicy = DatasetFetchPolicy.IF_MISSING
    filters: dict[str, list[str]] = Field(default_factory=dict)
