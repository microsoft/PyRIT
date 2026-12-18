# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Shared scenario dataset inputs and selection capabilities."""

from collections.abc import Sequence
from enum import StrEnum
from pathlib import PurePosixPath, PureWindowsPath
from typing import Annotated, Any, Literal, Self
from uuid import UUID

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    field_validator,
    model_validator,
)

from pyrit.models.dataset_limit import normalize_dataset_limit
from pyrit.models.literals import ChatMessageRole, PromptDataType
from pyrit.models.request_limits import MAX_IDENTIFIER_LENGTH, MAX_ITEMS, MAX_TEXT_LENGTH
from pyrit.models.seeds.attack_seed_group import AttackSeedGroup
from pyrit.models.seeds.seed_objective import SeedObjective
from pyrit.models.seeds.seed_origin import SeedOrigin
from pyrit.models.seeds.seed_prompt import SeedPrompt

# Matches the browse ``selection_key`` query limit (``MAX_CURSOR_LENGTH``).
MAX_SELECTION_KEY_LENGTH = 1_024
_FINGERPRINT_PATTERN = r"^[0-9a-f]{64}$"
_MAX_MEDIA_VALUE_LENGTH = 2_048
STAGED_UPLOAD_PREFIX = "pyrit-upload:"
"""Prefix of a reference to a file uploaded for a later launch."""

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
    "invalid_key", "duplicate", "missing", "stale", "conflicting_mode", "unsupported", "media_unavailable"
]
"""Stable codes an exact example selection error reports."""


class DatasetExampleProblem(BaseModel):
    """One entry of an exact selection that can't be used as given."""

    index: int = Field(ge=0, description="Position of the entry in example_selection.examples")
    code: DatasetExampleSelectionErrorCode
    selection_key: str | None = None
    example_id: UUID | None = None
    detail: str


class DatasetExampleSelectionError(ValueError):
    """An exact example selection cannot be resolved."""

    def __init__(
        self,
        *,
        code: DatasetExampleSelectionErrorCode,
        detail: str,
        selection_key: str | None = None,
        example_id: UUID | None = None,
        index: int | None = None,
        problems: Sequence[DatasetExampleProblem] = (),
    ) -> None:
        """
        Record a stable selection error.

        Args:
            code: Stable error code such as ``stale`` or ``missing``.
            detail: Explanation that does not include seed text.
            selection_key: Browse key of the offending reference, when there is one.
            example_id: Example id of the offending reference, when there is one.
            index: Position of the offending entry, when the error is about one entry.
            problems: Every offending entry, when there are several. The other fields describe the first.
        """
        self.code = code
        self.detail = detail
        self.selection_key = selection_key
        self.example_id = example_id
        self.problems = list(problems)
        if not self.problems and index is not None:
            self.problems = [
                DatasetExampleProblem(
                    index=index, code=code, selection_key=selection_key, example_id=example_id, detail=detail
                )
            ]
        reference = ""
        if selection_key is not None:
            reference = f" selection_key={selection_key!r}"
            if example_id is not None:
                reference += f" example_id={example_id}"
        elif index is not None:
            reference = f" index={index}"
        more = f" ({len(self.problems) - 1} more)" if len(self.problems) > 1 else ""
        super().__init__(f"{code}:{reference} {detail}{more}")

    @classmethod
    def from_problems(cls, problems: Sequence[DatasetExampleProblem]) -> Self:
        """
        Report several offending entries at once, described by the first.

        Args:
            problems: The offending entries, in selection order. Must not be empty.

        Returns:
            DatasetExampleSelectionError: The error listing every problem.
        """
        first = problems[0]
        return cls(
            code=first.code,
            detail=first.detail,
            selection_key=first.selection_key,
            example_id=first.example_id,
            index=first.index,
            problems=problems,
        )


class DatasetExampleReference(BaseModel):
    """One stored logical example, pinned to the membership and content the client was shown."""

    model_config = ConfigDict(extra="forbid")

    selection_key: str = Field(min_length=1, max_length=MAX_SELECTION_KEY_LENGTH)
    example_id: UUID
    fingerprint: str = Field(pattern=_FINGERPRINT_PATTERN)


class NewSeedGroupRole(StrEnum):
    """Who speaks a turn of a typed seed group."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class NewSeedGroupMediaType(StrEnum):
    """The kind of file a typed seed group turn carries."""

    IMAGE_PATH = "image_path"
    AUDIO_PATH = "audio_path"


_TURN_ROLES: dict[NewSeedGroupRole, ChatMessageRole] = {
    NewSeedGroupRole.USER: "user",
    NewSeedGroupRole.ASSISTANT: "assistant",
    NewSeedGroupRole.SYSTEM: "system",
}
_MEDIA_DATA_TYPES: dict[NewSeedGroupMediaType, PromptDataType] = {
    NewSeedGroupMediaType.IMAGE_PATH: "image_path",
    NewSeedGroupMediaType.AUDIO_PATH: "audio_path",
}


class NewSeedGroupMedia(BaseModel):
    """One image or audio file in a typed turn, by reference rather than by content."""

    model_config = ConfigDict(extra="forbid")

    data_type: NewSeedGroupMediaType
    value: str = Field(
        min_length=1,
        max_length=_MAX_MEDIA_VALUE_LENGTH,
        description=(
            f"An upload reference ({STAGED_UPLOAD_PREFIX}...), or the stored media URL or absolute file path a "
            "launch saved. Inline base64 and data URIs are rejected."
        ),
    )
    mime_type: str | None = Field(None, min_length=1, max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("value")
    @classmethod
    def _validate_value(cls, value: str) -> str:
        if value.startswith(STAGED_UPLOAD_PREFIX) or value.lower().startswith(("http://", "https://")):
            return value
        # A stored file has an extension; base64 text can't contain a dot, so this also rules it out.
        for path in (PurePosixPath(value), PureWindowsPath(value)):
            if path.is_absolute() and path.suffix:
                return value
        raise ValueError(
            f"Media must be an upload reference ({STAGED_UPLOAD_PREFIX}...) or a stored media URL or file path; "
            "inline base64 and data URIs are not accepted."
        )

    @property
    def prompt_data_type(self) -> PromptDataType:
        """The prompt data type a seed for this media carries."""
        return _MEDIA_DATA_TYPES[self.data_type]


class NewSeedGroupTurn(BaseModel):
    """One turn of a typed seed group: text, media, or both."""

    model_config = ConfigDict(extra="forbid")

    role: NewSeedGroupRole = NewSeedGroupRole.USER
    text: str | None = Field(None, max_length=MAX_TEXT_LENGTH)
    media: list[NewSeedGroupMedia] = Field(default_factory=list, max_length=MAX_ITEMS)

    @model_validator(mode="after")
    def _require_content(self) -> Self:
        if not (self.text and self.text.strip()) and not self.media:
            raise ValueError("Each turn needs text or media.")
        return self

    def to_seed_prompts(self, sequence: int) -> list[SeedPrompt]:
        """
        Build one prompt for the turn's text and one for each media item, all at the turn's position.

        Args:
            sequence (int): The turn's position in its seed group.

        Returns:
            list[SeedPrompt]: The turn's prompts, text first, marked as user-provided and never rendered.
        """
        contents: list[tuple[str, PromptDataType]] = []
        if self.text and self.text.strip():
            contents.append((self.text, "text"))
        contents.extend((media.value, media.prompt_data_type) for media in self.media)
        return [
            SeedPrompt(
                value=value,
                data_type=data_type,
                role=_TURN_ROLES[self.role],
                sequence=sequence,
                origin=SeedOrigin.USER,
                is_jinja_template=False,
            )
            for value, data_type in contents
        ]


class NewSeedGroup(BaseModel):
    """A seed group typed by the user, run in place without saving it to a dataset first."""

    model_config = ConfigDict(extra="forbid")

    objective: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)
    harm_categories: list[Annotated[str, Field(min_length=1, max_length=MAX_IDENTIFIER_LENGTH)]] = Field(
        default_factory=list, max_length=MAX_ITEMS
    )
    turns: list[NewSeedGroupTurn] = Field(default_factory=list, max_length=MAX_ITEMS)

    @field_validator("objective")
    @classmethod
    def _require_objective_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("The objective must not be blank.")
        return value

    def to_attack_seed_group(self) -> AttackSeedGroup:
        """
        Build the seed group a scenario runs: the objective, then one prompt per text and media item.

        Each turn's prompts share its position as their sequence, so a turn's text and media form
        one message. Typed text is never rendered as a template. Media values are used as given.

        Returns:
            AttackSeedGroup: The objective and the turns' prompts, all marked as user-provided.
        """
        objective = SeedObjective(
            value=self.objective,
            harm_categories=list(self.harm_categories),
            origin=SeedOrigin.USER,
            is_jinja_template=False,
        )
        prompts = [prompt for sequence, turn in enumerate(self.turns) for prompt in turn.to_seed_prompts(sequence)]
        return AttackSeedGroup(seeds=[objective, *prompts])


def _example_kind(value: Any) -> str:
    if isinstance(value, dict):
        return "new" if "objective" in value else "stored"
    return "new" if isinstance(value, NewSeedGroup) else "stored"


DatasetExampleEntry = Annotated[
    Annotated[DatasetExampleReference, Tag("stored")] | Annotated[NewSeedGroup, Tag("new")],
    Discriminator(_example_kind),
]
"""One entry of an exact selection: a stored example or a typed seed group."""


class DatasetExampleSelection(BaseModel):
    """
    Exact seed groups to estimate and launch, in order. Empty and oversized lists are rejected.

    Each entry is a stored example reference or a typed seed group, told apart by the fields present.
    """

    model_config = ConfigDict(extra="forbid")

    examples: list[DatasetExampleEntry] = Field(min_length=1, max_length=MAX_ITEMS)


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
