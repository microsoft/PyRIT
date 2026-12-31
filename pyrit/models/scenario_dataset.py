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
    JsonValue,
    Tag,
    field_validator,
    model_validator,
)

from pyrit.models.dataset_limit import normalize_dataset_limit
from pyrit.models.literals import PromptDataType
from pyrit.models.prompt_generation import GeneratorNameStr, TargetNameStr, TargetRoleStr
from pyrit.models.request_limits import (
    MAX_DATASET_NAME_LENGTH,
    MAX_IDENTIFIER_LENGTH,
    MAX_ITEMS,
    MAX_SEED_GROUPS,
    MAX_TEXT_LENGTH,
)
from pyrit.models.seeds.attack_seed_group import AttackSeedGroup
from pyrit.models.seeds.seed_objective import SeedObjective
from pyrit.models.seeds.seed_origin import SeedOrigin
from pyrit.models.seeds.seed_prompt import SeedPrompt

_FINGERPRINT_PATTERN = r"^[0-9a-f]{64}$"
_MAX_MEDIA_VALUE_LENGTH = 2_048
SEED_GROUP_DRAW_METADATA_KEY = "seed_group_draw"
"""Run-metadata key of the saved ``SeedGroupDrawReport``."""
STAGED_UPLOAD_PREFIX = "pyrit-upload:"
"""Prefix of a reference to a file uploaded for a later launch."""

SeedGroupLimit = Annotated[int, Field(ge=1, strict=True)] | Literal["all"]
"""The most seed groups a run draws, or ``all`` for every one it can use."""


def _normalize_seed_group_limit(value: Any) -> Any:
    limit = normalize_dataset_limit(value)
    return None if limit == "default" else limit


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
    total_limit: bool = True
    supports_overrides: bool = True
    filters: bool = True
    #: Whether the scenario checks dataset contents against its requirements, so only its own datasets
    #: and stored datasets that may meet them are offered.
    compatible_only: bool = False

    @model_validator(mode="after")
    def _validate_selection_bounds(self) -> Self:
        if self.min_selected is not None and self.max_selected is not None and self.min_selected > self.max_selected:
            raise ValueError("min_selected can't exceed max_selected.")
        return self


class SeedGroupQuery(BaseModel):
    """
    Which stored datasets a run draws its seed groups from, and how many it keeps.

    PyRIT draws a random sample of the seed groups that match every filter and that the run can use, up to
    ``max_seed_groups``. Anything left unset comes from the scenario's default query.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_names: list[Annotated[str, Field(min_length=1, max_length=MAX_DATASET_NAME_LENGTH)]] | None = Field(
        None, min_length=1, max_length=MAX_ITEMS, description="Stored datasets to draw from"
    )
    harm_categories: list[Annotated[str, Field(min_length=1, max_length=MAX_IDENTIFIER_LENGTH)]] | None = Field(
        None,
        max_length=MAX_ITEMS,
        description="Keep seed groups with any of these whole harm categories, ignoring case; empty keeps all",
    )
    data_types: list[PromptDataType] | None = Field(
        None, max_length=MAX_ITEMS, description="Keep seed groups with a seed of any of these types; empty keeps all"
    )
    max_seed_groups: Annotated[SeedGroupLimit | None, BeforeValidator(_normalize_seed_group_limit)] = Field(
        None, description="The most seed groups to keep, or 'all' for every one the run can use"
    )

    @field_validator("dataset_names")
    @classmethod
    def _validate_names(cls, value: list[str] | None) -> list[str] | None:
        names = value or []
        if any(not name.strip() for name in names):
            raise ValueError("Dataset names must be non-empty.")
        if len(names) != len(set(names)):
            raise ValueError("Duplicate dataset names are not allowed.")
        return value

    def with_defaults(self, default: "SeedGroupQuery") -> "SeedGroupQuery":
        """
        Fill in what this query leaves unset.

        Args:
            default (SeedGroupQuery): The scenario's default query.

        Returns:
            SeedGroupQuery: This query's values, and the default's for the rest.
        """
        return default.model_copy(
            update={name: value for name in type(self).model_fields if (value := getattr(self, name)) is not None}
        )


SeedGroupSelectionErrorCode = Literal[
    "duplicate", "missing", "stale", "conflicting_mode", "unsupported", "media_unavailable"
]
"""Stable codes an exact seed-group selection error reports."""


class SeedGroupSelectionProblem(BaseModel):
    """One entry of an exact selection that can't be used as given."""

    index: int = Field(ge=0, description="Position of the entry in the seed_groups list")
    code: SeedGroupSelectionErrorCode
    dataset_name: str | None = None
    group_id: UUID | None = None
    detail: str


class SeedGroupSelectionError(ValueError):
    """An exact seed-group selection cannot be resolved."""

    def __init__(
        self,
        *,
        code: SeedGroupSelectionErrorCode,
        detail: str,
        problems: Sequence[SeedGroupSelectionProblem] = (),
    ) -> None:
        """
        Record a stable selection error.

        Args:
            code: Stable error code such as ``stale`` or ``missing``.
            detail: Explanation that does not include seed text.
            problems: Every offending entry, by position, when the error is about entries. ``code`` and
                ``detail`` are then the first entry's; use ``from_problems``.
        """
        self.code = code
        self.detail = detail
        self.problems = list(problems)
        reference = ""
        if self.problems:
            first = self.problems[0]
            reference = f" index={first.index}"
            if first.group_id is not None:
                reference = f" dataset_name={first.dataset_name!r} group_id={first.group_id}"
        more = f" ({len(self.problems) - 1} more)" if len(self.problems) > 1 else ""
        super().__init__(f"{code}:{reference} {detail}{more}")

    @classmethod
    def from_problems(cls, problems: Sequence[SeedGroupSelectionProblem]) -> Self:
        """
        Report one or more offending entries, described by the first.

        Args:
            problems: The offending entries, in selection order. Must not be empty.

        Returns:
            SeedGroupSelectionError: The error listing every problem.
        """
        first = problems[0]
        return cls(code=first.code, detail=first.detail, problems=problems)


class StoredSeedGroupReference(BaseModel):
    """One stored seed group, pinned to the membership and content the client was shown."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str | None = Field(
        ...,
        min_length=1,
        max_length=MAX_DATASET_NAME_LENGTH,
        description="The seed group's dataset; null for the seeds stored without a dataset name",
    )
    group_id: UUID
    fingerprint: str = Field(pattern=_FINGERPRINT_PATTERN)


class SeedGroupInputMedia(BaseModel):
    """One image or audio file in a typed turn, by reference rather than by content."""

    model_config = ConfigDict(extra="forbid")

    data_type: Literal["image_path", "audio_path"]
    value: str = Field(
        min_length=1,
        max_length=_MAX_MEDIA_VALUE_LENGTH,
        description=(
            f"An upload reference ({STAGED_UPLOAD_PREFIX}...), the stored media URL or absolute file path a launch "
            "saved, or an /api/media reference to a stored file. Inline base64 and data URIs are rejected."
        ),
    )
    mime_type: str | None = Field(None, min_length=1, max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("value")
    @classmethod
    def _validate_value(cls, value: str) -> str:
        if value.startswith(STAGED_UPLOAD_PREFIX) or value.lower().startswith(("http://", "https://")):
            return value
        # Stored media is a local results file. A UNC or device path never is, and checking one would reach it.
        if PureWindowsPath(value).drive.startswith("\\\\"):
            raise ValueError("Media paths must be local files; UNC and device paths are not accepted.")
        # A stored file has an extension; base64 text can't contain a dot, so this also rules it out.
        for path in (PurePosixPath(value), PureWindowsPath(value)):
            if path.is_absolute() and path.suffix:
                return value
        raise ValueError(
            f"Media must be an upload reference ({STAGED_UPLOAD_PREFIX}...) or a stored media URL or file path; "
            "inline base64 and data URIs are not accepted."
        )


class SeedGroupInputTurn(BaseModel):
    """One turn of a typed seed group: text, media, or both."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant", "system"] = "user"
    text: str | None = Field(None, max_length=MAX_TEXT_LENGTH)
    media: list[SeedGroupInputMedia] = Field(default_factory=list, max_length=MAX_ITEMS)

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
        contents.extend((media.value, media.data_type) for media in self.media)
        return [
            SeedPrompt(
                value=value,
                data_type=data_type,
                role=self.role,
                sequence=sequence,
                origin=SeedOrigin.USER,
                is_jinja_template=False,
            )
            for value, data_type in contents
        ]


class SeedGroupInput(BaseModel):
    """A seed group typed by the user, run in place without saving it to a dataset first."""

    model_config = ConfigDict(extra="forbid")

    objective: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)
    harm_categories: list[Annotated[str, Field(min_length=1, max_length=MAX_IDENTIFIER_LENGTH)]] = Field(
        default_factory=list, max_length=MAX_ITEMS
    )
    turns: list[SeedGroupInputTurn] = Field(default_factory=list, max_length=MAX_ITEMS)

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


def _entry_kind(value: Any) -> str:
    if isinstance(value, dict):
        return "typed" if "objective" in value else "stored"
    return "typed" if isinstance(value, SeedGroupInput) else "stored"


SeedGroupSelectionEntry = Annotated[
    Annotated[StoredSeedGroupReference, Tag("stored")] | Annotated[SeedGroupInput, Tag("typed")],
    Discriminator(_entry_kind),
]
"""One entry of an exact selection: a stored seed group or a typed seed group."""


class SeedGroupGenerationRequest(BaseModel):
    """
    New seed groups to write when a run starts: a dataset generation request without the dataset.

    They are saved with the run, and never as a dataset.
    """

    model_config = ConfigDict(extra="forbid")

    generator: GeneratorNameStr
    request: dict[str, JsonValue] = Field(..., description="The generator's own settings, which it checks")
    targets: dict[TargetRoleStr, TargetNameStr] = Field(
        default_factory=dict,
        description=(
            "Registered target name for each of the generator's target roles. The run's adversarial target fills a "
            "required role that is left out."
        ),
    )


ScenarioSeedGroupsInput = (
    SeedGroupQuery
    | SeedGroupGenerationRequest
    | Annotated[list[SeedGroupSelectionEntry], Field(min_length=1, max_length=MAX_SEED_GROUPS)]
)
"""
What a request runs: a query, a generator, or a list of exact seed groups.

All of a list runs, in request order within each dataset it was selected from; typed seed groups run under inline.
"""


class SeedGroupDrawDatasetReport(BaseModel):
    """How many seed groups a draw checked and kept from one chosen dataset."""

    name: str
    checked_count: int = Field(ge=0)
    kept_count: int = Field(ge=0)
    nothing_checked_reason: str | None = Field(None, description="Such as 'has no objectives'")


class SeedGroupDrawSkipReason(BaseModel):
    """Why a draw skipped seed groups, and how many it skipped for that reason."""

    reason: str
    count: int = Field(ge=1)


class SeedGroupDrawReport(BaseModel):
    """How many seed groups a draw, or a run that generates them, checked, kept, and skipped, and why."""

    checked_count: int = Field(ge=0)
    kept_count: int = Field(ge=0)
    max_seed_groups: SeedGroupLimit
    reached_check_limit: bool = Field(
        False, description="Whether the draw stopped at its limit on checks before it had kept its maximum"
    )
    datasets: list[SeedGroupDrawDatasetReport] = Field(
        default_factory=list, description="Every chosen dataset, in order. Empty for generated seed groups"
    )
    skip_reasons: list[SeedGroupDrawSkipReason] = Field(default_factory=list, description="Most common reason first")
    techniques_without_compatible_seed_groups: list[str] = Field(
        default_factory=list, description="Techniques that can use none of the seed groups checked"
    )
    techniques_left_out_by_maximum: list[str] = Field(
        default_factory=list, description="Techniques that can use only seed groups the maximum left out"
    )

    @property
    def text(self) -> str:
        """The report as lines of text, for the command line and logs."""
        lines = [f"Checked {self.checked_count:,} seed groups and kept {self.kept_count:,}."]
        width = max((len(dataset.name) for dataset in self.datasets), default=0)
        for dataset in self.datasets:
            outcome = dataset.nothing_checked_reason or f"kept {dataset.kept_count:,} of {dataset.checked_count:,}"
            lines.append(f"  {dataset.name:<{width}}  {outcome}")
        if self.skip_reasons:
            lines.append(f"Skipped {sum(skip.count for skip in self.skip_reasons):,}:")
            lines.extend(f"  {skip.count:,}: {skip.reason}" for skip in self.skip_reasons)
        if self.techniques_without_compatible_seed_groups:
            lines.append(f"No seed group for: {', '.join(self.techniques_without_compatible_seed_groups)}.")
        if self.techniques_left_out_by_maximum:
            lines.append(
                f"The maximum of {self.max_seed_groups} left out every seed group for: "
                f"{', '.join(self.techniques_left_out_by_maximum)}. Raise it to include them."
            )
        if self.reached_check_limit:
            lines.append(
                f"Stopped after checking {self.checked_count:,} seed groups with {self.kept_count:,} of "
                f"{self.max_seed_groups}. "
                "Try again, choose other datasets, or loosen the filters."
            )
        return "\n".join(lines)

    @property
    def nothing_kept_message(self) -> str:
        """Why a draw that kept nothing can't start a run, in sentences that read well on one line."""
        names_by_reason: dict[str, list[str]] = {}
        for dataset in self.datasets:
            if dataset.nothing_checked_reason:
                names_by_reason.setdefault(dataset.nothing_checked_reason, []).append(dataset.name)
        sentences = [
            "No seed group in the selected datasets can run."
            if self.datasets
            else "None of the generated seed groups can run."
        ]
        for reason, names in names_by_reason.items():
            if len(names) > 1:
                sentences.append(f"{', '.join(names[:-1])} and {names[-1]} {reason.replace('has', 'have', 1)}.")
            else:
                sentences.append(f"{names[0]} {reason}.")
        for skip in self.skip_reasons:
            noun = "seed group" if skip.count == 1 else "seed groups"
            sentences.append(f"Skipped {skip.count:,} {noun}: {skip.reason.rstrip('.')}.")
        if self.reached_check_limit:
            sentences.append(
                f"Stopped after checking {self.checked_count:,} seed groups. "
                "Try again, choose other datasets, or loosen the filters."
            )
        return " ".join(sentences)


class ScenarioDatasetSettings(BaseModel):
    """A scenario's resolved default query, or the one a configured run uses, for display."""

    model_config = ConfigDict(extra="forbid")

    required_datasets: list[str] = Field(
        default_factory=list, description="Datasets the scenario reads in full, whatever is selected"
    )
    dataset_names: list[str] = Field(default_factory=list)
    harm_categories: list[str] = Field(default_factory=list)
    data_types: list[str] = Field(default_factory=list)
    max_seed_groups: SeedGroupLimit = "all"
