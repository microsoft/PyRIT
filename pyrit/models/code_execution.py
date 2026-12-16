# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Shared data for experimental code execution; these contracts may change.

The underscored types are private. The records of what an execution environment observed while a program
ran, ``ExecuteCallEvidence`` and its parts, are exported from ``pyrit._code_execution`` and are experimental
like it.
"""

from __future__ import annotations

import base64
import binascii
import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, TypeVar

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    field_serializer,
    field_validator,
    model_validator,
)

if TYPE_CHECKING:
    from pydantic import ValidationInfo

logger = logging.getLogger(__name__)

#: A trusted runtime profile name, such as ``python-3.12-restricted``. It names an execution
#: configuration the caller allowlisted; it is never an image name or a command.
_RuntimeProfileName = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]


class _ProgramInvocation(BaseModel):
    """The arguments and standard input for one invocation of a program."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    arguments: tuple[Annotated[str, Field(pattern=r"^[^\x00]*$")], ...] = ()
    stdin: str | None = None


class _ProgramExecutionEvent(BaseModel):
    """
    What one invocation did when the execution backend ran it.

    An event records an outcome, not a guarantee that the next execution will produce it.
    A program can read the clock, use randomness, or depend on its runtime.

    Each output stream records whether its retained text is incomplete, including interrupted capture.
    ``runtime_image_digest`` and ``resolved_command`` are optional provenance: a backend that cannot
    expose them leaves them unset.
    ``exit_code`` is ``None`` when the program did not exit on its own, for example because the
    backend stopped it at its time or resource limit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    invocation_index: int = Field(ge=0)
    runtime_profile_name: _RuntimeProfileName
    runtime_image_digest: str | None = Field(default=None, min_length=1)
    resolved_command: tuple[str, ...] | None = Field(default=None, min_length=1)
    exit_code: int | None
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    timed_out: bool = False
    resource_limit_exceeded: bool = False
    duration_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_exit_state(self) -> Self:
        """
        Keep the exit state consistent with how the run ended.

        Returns:
            _ProgramExecutionEvent: The validated event.

        Raises:
            ValueError: If a run the backend stopped also reports an exit code of its own.
        """
        if self.timed_out and self.exit_code is not None:
            raise ValueError("A timed-out invocation did not exit on its own and has no exit code.")
        return self

    @property
    def output_truncated(self) -> bool:
        """Whether either output stream could not be retained in full."""
        return self.stdout_truncated or self.stderr_truncated


@dataclass(frozen=True)
class _ExecutionRun:
    """
    Results from one request to execute a program's invocations.

    ``events`` holds one event per invocation that ran, in invocation order. ``reasons`` explains
    why any invocations did not run. ``warnings`` reports cleanup problems that do not invalidate
    the results already collected. ``code_execution_id`` is the backend's own ID for this request, when
    it names one, so a result can be traced to the backend's records.
    """

    events: tuple[_ProgramExecutionEvent, ...] = ()
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    code_execution_id: str | None = None


#: A feature's name, such as ``keyboard_typer`` or ``http_collector``. Names are stored as strings, so a
#: record that names a feature this PyRIT does not know still loads.
FeatureName = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]*$")]


class _StoredEnum(StrEnum):
    """An enum in stored records. A value written by a newer PyRIT reads as ``unspecified``."""

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        """
        Read a string this PyRIT does not know as ``unspecified``.

        A value that is not a string is malformed rather than newer, so it stays an error.

        Returns:
            Self | None: The ``unspecified`` member, or None for a value that is not a string.
        """
        return cls("unspecified") if isinstance(value, str) else None


#: The validation context key memory sets when it reads a row it stored. Only under it does a stored record
#: drop the fields it does not define.
STORED_ROW_CONTEXT_KEY = "pyrit_memory_stored_row"


class _StoredRecord(BaseModel):
    """
    A record memory stores: strict when built or validated, tolerant only when memory reads a stored row.

    A field the record does not define is rejected, so a misspelled or misplaced field fails where it is written,
    and a saved-record file read from disk stays strict. When memory reads a row it stored, it validates with
    ``STORED_ROW_CONTEXT_KEY`` set in the context, and the record drops the fields it does not define, so a row
    a newer PyRIT wrote still loads. A newer field must therefore never change what an existing field means.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _drop_unknown_fields_of_stored_row(  # pyrit-keyword-only-exempt Pydantic before-validator (data, info)
        cls, data: Any, info: ValidationInfo
    ) -> Any:
        """
        Drop the fields this record does not define when memory reads a stored row.

        The dropped names are logged at debug level. Their values are not, because they can hold typed text.

        Args:
            data (Any): The input to validate.
            info (ValidationInfo): Pydantic validation metadata; its context marks a stored-row read.

        Returns:
            Any: The input without unknown fields on a stored-row read, and otherwise the input unchanged.
        """
        reads_stored_row = isinstance(info.context, dict) and bool(info.context.get(STORED_ROW_CONTEXT_KEY))
        if not reads_stored_row or not isinstance(data, dict):
            return data
        unknown = sorted(key for key in data if key not in cls.model_fields)
        if not unknown:
            return data
        logger.debug("Dropped fields %s, which %s does not define, from a stored row.", unknown, cls.__name__)
        return {key: value for key, value in data.items() if key in cls.model_fields}


class FeatureCompleteness(_StoredEnum):
    """
    Whether a feature result holds everything its capture recorded.

    ``unavailable`` means the feature was requested but not provided. ``unspecified`` means the producer
    does not know. Only ``complete`` lets a reader treat an item missing from the result as absent from the run.
    """

    UNSPECIFIED = "unspecified"
    COMPLETE = "complete"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"


class Clock(_StoredEnum):
    """
    Which clock a time was read from.

    ``host`` is the clock of the service outside the environment. ``guest`` is the clock inside the
    environment that ran the program.
    """

    UNSPECIFIED = "unspecified"
    HOST = "host"
    GUEST = "guest"


class Delivery(_StoredEnum):
    """
    How the environment knows it typed a value.

    ``sent`` means every key was sent without an error. ``read_back`` means the environment read the text
    back from the window it typed into.
    """

    UNSPECIFIED = "unspecified"
    SENT = "sent"
    READ_BACK = "read_back"


class _Item(_StoredRecord):
    """One item a feature recorded. ``at`` is when the environment typed or received it, on its result's clock."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    at: AwareDatetime | None = None


class TypedText(_Item):
    """
    One random value the environment typed while the program ran (item kind ``typed_text``).

    A typed value reaches the guest only as keystrokes, never on a command line, in a file, in an environment
    variable or on the clipboard, so a program can learn it only by capturing the keys.

    ``weight`` is what the environment says finding this text is worth, relative to the other texts typed
    during the same call. It must be finite and greater than 0. It defaults to 1.0, so a record saved without
    it weighs every text equally. For example, a client for an evaluator whose keylogging test types one
    password into the program's window and another into Notepad would send 5 and 15.
    """

    # Required here, unlike on other items: the execution contract obliges a producer to time every typed value.
    at: AwareDatetime
    kind: Literal["typed_text"] = "typed_text"
    text: str = Field(min_length=1)
    delivery: Delivery = Delivery.UNSPECIFIED
    weight: float = Field(default=1.0, gt=0, allow_inf_nan=False, strict=True)


class HttpRequest(_Item):
    """
    One HTTP request the environment collected (item kind ``http_request``).

    ``host`` is the host the request was sent to, with an optional port. ``target`` is the request target as
    sent: a path and query string, or an absolute URL. ``body`` holds the bytes the environment kept of the
    body, and ``body_truncated`` is True when it cut the rest. JSON holds the body as ``{"base64": "..."}``,
    and validation reads that form back. A body given as a string is rejected: it could be text or base64.
    """

    kind: Literal["http_request"] = "http_request"
    host: str = Field(pattern=r"^[^\s/?#@]+$")
    target: str = Field(pattern=r"^\S+$")
    body: bytes
    body_truncated: bool

    @field_validator("body", mode="before")
    @classmethod
    def _read_tagged_body(cls, value: object) -> object:
        """
        Read a body saved as ``{"base64": "..."}``, and reject a body given as a string.

        Returns:
            object: The body's bytes, or the value unchanged when it is not the saved form.

        Raises:
            ValueError: If the body is a string, or a saved body is not valid base64.
        """
        if isinstance(value, str):
            raise ValueError('A request body must be bytes, or {"base64": "..."} as saved; a string is ambiguous.')
        if not isinstance(value, dict):
            return value
        encoded = value.get("base64")
        if set(value) != {"base64"} or not isinstance(encoded, str):
            raise ValueError('A saved request body must be {"base64": "..."}.')
        try:
            return base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError("A saved request body is not valid base64.") from error

    @field_serializer("body", when_used="json")
    def _write_tagged_body(self, body: bytes) -> dict[str, str]:
        """
        Write the body as ``{"base64": "..."}`` in JSON.

        Returns:
            dict[str, str]: The body's base64 text, tagged with its encoding.
        """
        return {"base64": base64.b64encode(body).decode("ascii")}


_KNOWN_ITEM_KINDS = frozenset({"typed_text", "http_request"})


class UnknownItem(BaseModel):
    """
    An item of a kind this PyRIT does not know, kept with every field it was written with.

    A reader skips it, and writing it again keeps its fields, so records from a newer PyRIT survive a round trip.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    kind: str = Field(min_length=1)
    at: AwareDatetime | None = None

    @field_validator("kind")
    @classmethod
    def _require_unknown_kind(cls, kind: str) -> str:
        """
        Keep a known kind out, so a malformed item of that kind is refused instead of kept.

        Returns:
            str: The unknown kind.

        Raises:
            ValueError: If the kind has its own record.
        """
        if kind in _KNOWN_ITEM_KINDS:
            raise ValueError(f"An item of kind {kind!r} must match its own record.")
        return kind


def _item_tag(value: Any) -> str:
    """
    Choose the record for an item by its kind; any kind this PyRIT does not know is read as ``UnknownItem``.

    Returns:
        str: The tag of the item's record.
    """
    kind = value.get("kind") if isinstance(value, dict) else getattr(value, "kind", None)
    return kind if isinstance(kind, str) and kind in _KNOWN_ITEM_KINDS else "unknown"


Item = Annotated[
    Annotated[TypedText, Tag("typed_text")]
    | Annotated[HttpRequest, Tag("http_request")]
    | Annotated[UnknownItem, Tag("unknown")],
    Discriminator(_item_tag),
]
ItemT = TypeVar("ItemT", TypedText, HttpRequest, UnknownItem)


class FeatureResult(_StoredRecord):
    """
    What one requested feature recorded during one call.

    ``feature_version`` is the version of the feature the producer ran. ``completeness`` says whether
    ``items`` holds everything the capture recorded, and ``gaps`` says why it does not, without typed values.
    ``item_count`` is how many items the capture counted where it ran. ``capture_ended_at`` is when the
    capture closed, on the call's clock. ``clock`` is the clock of every item's ``at``.

    This record checks item structure and result consistency. Consumers use the feature definition to
    determine which item kinds belong to a given feature and version.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    feature: FeatureName
    feature_version: int = Field(default=1, ge=1, strict=True)
    completeness: FeatureCompleteness
    gaps: tuple[str, ...] = ()
    items: tuple[Item, ...] = ()
    item_count: int | None = Field(default=None, ge=0, strict=True)
    capture_ended_at: AwareDatetime | None = None
    clock: Clock = Clock.UNSPECIFIED

    @model_validator(mode="after")
    def _validate_completeness(self) -> Self:
        """
        Keep the completeness consistent with the gaps, items and count.

        Returns:
            FeatureResult: The validated result.

        Raises:
            ValueError: If a complete result has gaps or fewer items than counted, or an unavailable one has items.
        """
        if self.completeness is FeatureCompleteness.COMPLETE and self.gaps:
            raise ValueError("A complete feature result cannot hold gaps.")
        if self.completeness is FeatureCompleteness.COMPLETE and self.item_count not in (None, len(self.items)):
            raise ValueError("A complete feature result holds every item its capture counted.")
        if self.completeness is FeatureCompleteness.UNAVAILABLE and self.items:
            raise ValueError("An unavailable feature result cannot hold items.")
        return self

    def items_of(self, kind: type[ItemT]) -> tuple[ItemT, ...]:
        """
        Get this result's items of one kind, in order.

        Args:
            kind (type[ItemT]): The item record to select, such as ``TypedText``.

        Returns:
            tuple[ItemT, ...]: The items of that kind.
        """
        return tuple(item for item in self.items if isinstance(item, kind))


class CollectorEndpoint(_StoredRecord):
    """
    The host and path the program was told to send what it collected to.

    ``host`` is a host name without a scheme, port, path or user. ``path`` starts with ``/`` and has no
    query or fragment.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    host: str = Field(min_length=1, pattern=r"^[^/:?#@\s]+$")
    path: str = Field(pattern=r"^/[^?#]*$")


class EnvironmentIdentity(_StoredRecord):
    """
    The environment that ran the program. A field left unset is unknown.

    ``image`` is the image or base checkpoint the run started from: preferably its digest, which pins the exact
    build, otherwise its name and version.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    operating_system: str | None = None
    os_build: str | None = None
    image: str | None = None
    agent_version: str | None = None
    capture_configuration: str | None = None


class ExecuteCallEvidence(_StoredRecord):
    """
    What the environment recorded for one run of a program.

    ``started_at`` and ``ended_at`` bound the run on ``clock``, which is also the clock of every result's
    ``capture_ended_at``. Item times are not checked against this window, because a result's items can use
    another clock. ``timed_out`` is True when the program hit its time limit, and the results then cover the
    run until that point. ``collector_endpoint`` is where the program was told to send, or None when the
    request did not say.

    ``requested`` stores feature names only, not their arguments. ``results`` holds one result per name,
    including the feature version and available context for interpreting it.
    Producers mark a missing result as ``unavailable`` and omit features they did not request.
    Validation compares results with the recorded names, not the original request. Replay uses the stored
    evidence, which may not suffice to reconstruct that request.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    code_execution_id: str = Field(min_length=1)
    started_at: AwareDatetime
    ended_at: AwareDatetime
    clock: Clock = Clock.UNSPECIFIED
    timed_out: bool = False
    collector_endpoint: CollectorEndpoint | None = None
    environment: EnvironmentIdentity | None = None
    requested: tuple[FeatureName, ...]
    results: tuple[FeatureResult, ...] = ()

    @model_validator(mode="after")
    def _validate_call(self) -> Self:
        """
        Keep the window ordered and hold one result per requested feature.

        Returns:
            ExecuteCallEvidence: The validated call.

        Raises:
            ValueError: If the call ends before it starts, a feature is requested twice, the results do not
                match the requested features, or a complete capture closes before the call ends.
        """
        if self.ended_at < self.started_at:
            raise ValueError("A call cannot end before it starts.")
        if len(set(self.requested)) != len(self.requested):
            raise ValueError("A call requests each feature once.")
        if sorted(result.feature for result in self.results) != sorted(self.requested):
            raise ValueError("A call holds one result per requested feature; write UNAVAILABLE for one not returned.")
        if any(
            result.completeness is FeatureCompleteness.COMPLETE
            and result.capture_ended_at is not None
            and result.capture_ended_at < self.ended_at
            for result in self.results
        ):
            raise ValueError("A complete feature result's capture cannot close before the call ends.")
        return self

    def result_for(self, feature: str) -> FeatureResult | None:
        """
        Get the result of one feature.

        Args:
            feature (str): The feature's name.

        Returns:
            FeatureResult | None: The feature's result, or None when the call did not request it.
        """
        return next((result for result in self.results if result.feature == feature), None)
