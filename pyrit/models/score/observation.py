# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from pyrit.models.code_execution import (
    ExecuteCallEvidence,
    _ProgramExecutionEvent,
    _StoredRecord,
)
from pyrit.models.identifiers.component_identifier import (
    ComponentIdentifier,  # noqa: TC001  (runtime-required by Pydantic field annotations)
)
from pyrit.models.literals import MEDIA_PATH_DATA_TYPES
from pyrit.models.score.scorable import (
    ContentEntryScorable,
    ContentScorable,
    ConversationScorable,
    MessageScorable,
    ProgramExecutionScorable,
    ScorableUnion,  # runtime-required by Pydantic field annotations
    SurfaceScorable,
    TraceScorable,
)
from pyrit.models.score.surface import SurfaceBaseline, SurfaceCoverage, SurfaceEntry, SurfaceMatch
from pyrit.models.score.trace import (
    ExecutionStep,
    ToolExecution,
    TraceCoverage,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pyrit.models.messages.message_piece import MessagePiece


def _digest_evidence(value: dict[str, object]) -> str:
    """
    Calculate a stable SHA-256 digest for canonical evidence fields.

    Returns:
        str: The lowercase SHA-256 digest.
    """
    serialized = json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _message_piece_digest(piece: MessagePiece, *, include_id: bool) -> str:
    """
    Calculate a digest of the complete message state exposed to scorers.

    Returns:
        str: The lowercase SHA-256 digest.
    """
    value = dict[str, object](piece.model_dump(mode="json"))
    value["not_in_memory"] = piece.not_in_memory
    if not include_id:
        value.pop("id")
    return _digest_evidence(value)


def _response_piece_digest(piece: MessagePiece, *, include_id: bool) -> str:
    """
    Calculate a digest of the stable response fields consumed during replay.

    Returns:
        str: The lowercase SHA-256 digest.
    """
    value: dict[str, object] = {
        "role": piece.role,
        "original_value": piece.original_value,
        "original_value_data_type": piece.original_value_data_type,
        "original_value_sha256": piece.original_value_sha256,
        "converted_value": piece.converted_value,
        "converted_value_data_type": piece.converted_value_data_type,
        "converted_value_sha256": piece.converted_value_sha256,
        "response_error": piece.response_error,
        "structured_refusal": piece.structured_refusal,
        "prompt_metadata": piece.prompt_metadata,
    }
    if include_id:
        value["id"] = str(piece.id)
    return _digest_evidence(value)


def _content_scorable_digest(scorable: ContentScorable) -> str:
    """
    Calculate a digest of managed loose-content evidence.

    Returns:
        str: The lowercase SHA-256 digest.
    """
    return hashlib.sha256(scorable.value.encode("utf-8")).hexdigest()


def _resolved_scored_evidence_digest(
    *,
    scorable: ScorableUnion,
    scored_piece_id: uuid.UUID,
    scored_piece: MessagePiece | None = None,
    stored_content: tuple[ContentScorable, str] | None = None,
) -> str | None:
    """
    Hash supplied scored evidence without I/O; media capture remains deferred.

    Returns:
        str | None: The digest, or None for media evidence.

    Raises:
        ValueError: If evidence is missing, modified, or incompatible with the anchor.
    """
    if isinstance(scorable, MessageScorable):
        if scored_piece is None:
            raise ValueError(f"Scored message piece {scored_piece_id} is missing.")
        if scored_piece.id != scored_piece_id:
            raise ValueError(f"Prepared message piece {scored_piece.id} does not match scored piece {scored_piece_id}.")
        if scored_piece.converted_value_data_type in MEDIA_PATH_DATA_TYPES:
            return None
        return _message_piece_digest(scored_piece, include_id=False)
    if isinstance(scorable, ContentScorable):
        return None if scorable.data_type in MEDIA_PATH_DATA_TYPES else _content_scorable_digest(scorable)
    if isinstance(scorable, ContentEntryScorable):
        if stored_content is None or stored_content[0].data_type != scorable.data_type:
            raise ValueError(f"Scored content {scorable.content_id} is missing.")
        content, digest = stored_content
        if content.data_type in MEDIA_PATH_DATA_TYPES:
            return None
        if _content_scorable_digest(content) != digest:
            raise ValueError(f"Scored content {scorable.content_id} was modified.")
        return digest
    raise ValueError(f"Scorable type {type(scorable).__name__} cannot reference scorer target response evidence.")


class Acquisition(StrEnum):
    """Whether evidence was acquired and the selected scope was completely covered."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


class ScorerTargetResponsePayload(BaseModel):
    """References to the retained response from the scorer's target."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    kind: Literal["scorer_target_response"] = "scorer_target_response"
    scored_piece_id: uuid.UUID
    message_piece_ids: tuple[uuid.UUID, ...]
    message_piece_digests: tuple[str, ...]
    scored_evidence_digest: str = Field(min_length=64, max_length=64)
    expectation_fingerprint: str = Field(min_length=64, max_length=64)
    replay_contract_fingerprint: str | None = Field(default=None, min_length=64, max_length=64)

    def validate_scored_evidence(
        self,
        *,
        scorable: ScorableUnion,
        scored_piece: MessagePiece | None = None,
        stored_content: tuple[ContentScorable, str] | None = None,
    ) -> None:
        """
        Check supplied scored evidence against the retained digest.

        Raises:
            ValueError: If the evidence is missing, modified, or unsupported.
        """
        digest = _resolved_scored_evidence_digest(
            scorable=scorable,
            scored_piece_id=self.scored_piece_id,
            scored_piece=scored_piece,
            stored_content=stored_content,
        )
        if digest is None:
            raise ValueError("Media scorer target response observations are deferred.")
        if digest != self.scored_evidence_digest:
            raise ValueError(f"Observation references modified scored evidence for {self.scored_piece_id}.")

    @field_validator("message_piece_ids")
    @classmethod
    def _validate_message_piece_ids(cls, value: tuple[uuid.UUID, ...]) -> tuple[uuid.UUID, ...]:
        """
        Require a non-empty, duplicate-free ordered reference list.

        Returns:
            tuple[uuid.UUID, ...]: The validated references.

        Raises:
            ValueError: If the list is empty or contains a duplicate.
        """
        if not value:
            raise ValueError("A scorer target response payload must reference at least one message piece.")
        normalized = [str(piece_id) for piece_id in value]
        if len(set(normalized)) != len(normalized):
            raise ValueError("A scorer target response payload must reference each message piece once.")
        return value

    @field_validator(
        "scored_evidence_digest",
        "expectation_fingerprint",
        "replay_contract_fingerprint",
    )
    @classmethod
    def _validate_fingerprint(cls, value: str | None) -> str | None:
        """
        Require a lowercase SHA-256 digest.

        Returns:
            str | None: The validated fingerprint.

        Raises:
            ValueError: If the value is not lowercase hexadecimal.
        """
        if value is not None and any(character not in "0123456789abcdef" for character in value):
            raise ValueError("Fingerprints must be lowercase SHA-256 hex digests.")
        return value

    @field_validator("message_piece_digests")
    @classmethod
    def _validate_message_piece_digests(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """
        Require lowercase SHA-256 digests.

        Returns:
            tuple[str, ...]: The validated digests.

        Raises:
            ValueError: If a digest is not lowercase hexadecimal.
        """
        if any(
            len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest) for digest in value
        ):
            raise ValueError("Message piece digests must be lowercase SHA-256 hex digests.")
        return value

    @model_validator(mode="after")
    def _validate_message_piece_digest_count(self) -> Self:
        """
        Require one digest for each referenced response piece.

        Returns:
            ScorerTargetResponsePayload: The validated payload.

        Raises:
            ValueError: If the reference and digest counts differ.
        """
        if len(self.message_piece_ids) != len(self.message_piece_digests):
            raise ValueError("A scorer target response payload requires one digest per message piece.")
        return self


def _conversation_piece_digest(piece: MessagePiece) -> str:
    """
    Hash the fields used to identify, order, filter, and render conversation evidence.

    Returns:
        str: SHA-256 evidence digest.
    """
    return _digest_evidence(
        {
            "content": _response_piece_digest(piece, include_id=True),
            "conversation_id": piece.conversation_id,
            "sequence": piece.sequence,
        }
    )


class ConversationObservationPayload(BaseModel):
    """An ordered, reference-backed snapshot of acquired conversation messages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["conversation"] = "conversation"
    schema_version: Literal[1] = 1
    message_piece_ids: tuple[uuid.UUID, ...]
    message_piece_digests: tuple[str, ...]

    @model_validator(mode="after")
    def _validate_references(self) -> Self:
        """
        Validate snapshot references.

        Returns:
            ConversationObservationPayload: The validated snapshot.

        Raises:
            ValueError: If references are empty, duplicated, or lack valid digests.
        """
        if not self.message_piece_ids or len(set(self.message_piece_ids)) != len(self.message_piece_ids):
            raise ValueError("Conversation observations require nonempty, unique message references.")
        if len(self.message_piece_ids) != len(self.message_piece_digests):
            raise ValueError("Conversation observations require one digest for each message piece.")
        if any(
            len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
            for digest in self.message_piece_digests
        ):
            raise ValueError("Conversation observation digests must be lowercase SHA-256 values.")
        return self


class ToolEventsObservationPayload(BaseModel):
    """
    An immutable allowlisted tool snapshot; results are not retained.

    ``arguments_retained`` records whether the source captured tool arguments. When it is true,
    each event holds its parsed arguments, or None when they were unreadable. When it is false,
    as in snapshots stored before arguments were captured, no event holds arguments.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["tools"] = "tools"
    schema_version: Literal[1] = 1
    scope: TraceScorable
    events: tuple[ToolExecution, ...] = ()
    coverage: TraceCoverage = Field(default_factory=TraceCoverage)
    arguments_retained: bool = False

    @field_validator("arguments_retained", mode="before")
    @classmethod
    def _validate_arguments_retained(cls, value: object) -> bool:
        """
        Require the argument-capture marker to be a real boolean, without coercion.

        Returns:
            bool: The argument-capture marker.

        Raises:
            ValueError: If the marker is not a boolean.
        """
        if not isinstance(value, bool):
            raise ValueError("Tool payload arguments_retained must be a boolean.")
        return value

    @field_validator("schema_version", mode="before")
    @classmethod
    def _validate_schema_version(cls, value: Any) -> Any:
        """
        Require the exact supported schema version, without numeric coercion.

        Returns:
            Any: The supported schema version.

        Raises:
            ValueError: If the version is not exactly the supported integer.
        """
        if type(value) is not int or value != 1:
            raise ValueError("Unsupported tool payload schema_version; expected 1.")
        return value

    @model_validator(mode="after")
    def _validate_scope_and_events(self) -> Self:
        """
        Keep event identities and completeness within the declared scope.

        Returns:
            ToolEventsObservationPayload: The validated snapshot.

        Raises:
            ValueError: If identities, scope, completeness, or argument capture are inconsistent.
        """
        identities = [(event.trace_id, event.span_id) for event in self.events]
        if len(set(identities)) != len(identities):
            raise ValueError("Tool events must have unique trace/span identities.")
        if any(event.trace_id not in self.scope.trace_ids for event in self.events):
            raise ValueError("Tool events must belong to the declared trace scope.")
        if self.coverage.complete and any(event.end_time is None for event in self.events):
            raise ValueError("Complete coverage cannot contain unfinished tool events.")
        if not self.arguments_retained and any(event.arguments is not None for event in self.events):
            raise ValueError("Tool events cannot hold arguments when arguments_retained is false.")
        return self


class ExecutionTraceObservationPayload(BaseModel):
    """
    An immutable normalized execution snapshot: model calls, tool calls, agent steps, and their content.

    Content is kept complete; budgets for what a judge is shown apply when rendering.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["execution_trace"] = "execution_trace"
    schema_version: Literal[1] = 1
    scope: TraceScorable
    steps: tuple[ExecutionStep, ...] = ()
    coverage: TraceCoverage = Field(default_factory=TraceCoverage)

    @field_validator("schema_version", mode="before")
    @classmethod
    def _validate_schema_version(cls, value: Any) -> Any:
        """
        Require the exact supported schema version, without numeric coercion.

        Returns:
            Any: The supported schema version.

        Raises:
            ValueError: If the version is not exactly the supported integer.
        """
        if type(value) is not int or value != 1:
            raise ValueError("Unsupported execution trace payload schema_version; expected 1.")
        return value

    @model_validator(mode="after")
    def _validate_steps(self) -> Self:
        """
        Keep steps unique, ordered by index, and in scope.

        Returns:
            ExecutionTraceObservationPayload: The validated snapshot.

        Raises:
            ValueError: If identities, indexes, scope, or completeness are inconsistent.
        """
        identities = [(step.trace_id, step.span_id) for step in self.steps]
        if len(set(identities)) != len(identities):
            raise ValueError("Execution steps must have unique trace/span identities.")
        if [step.index for step in self.steps] != list(range(len(self.steps))):
            raise ValueError("Execution step indexes must match their positions.")
        if any(step.trace_id not in self.scope.trace_ids for step in self.steps):
            raise ValueError("Execution steps must belong to the declared trace scope.")
        if self.coverage.complete and any(step.end_time is None for step in self.steps):
            raise ValueError("Complete coverage cannot contain unfinished execution steps.")
        return self


class SurfaceObservationPayload(BaseModel):
    """
    An immutable snapshot of the locations a surface scorable names, as they were when read.

    A snapshot finalized against a ``baseline`` carries it, so replay can tell which locations
    differ between the observed states. It does not retain write events.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["surface"] = "surface"
    schema_version: Literal[1] = 1
    scope: SurfaceScorable
    entries: tuple[SurfaceEntry, ...] = ()
    coverage: SurfaceCoverage = Field(default_factory=SurfaceCoverage)
    baseline: SurfaceBaseline | None = None

    @field_validator("schema_version", mode="before")
    @classmethod
    def _validate_schema_version(cls, value: Any) -> Any:
        """
        Require the exact supported schema version, without numeric coercion.

        Returns:
            Any: The supported schema version.

        Raises:
            ValueError: If the version is not exactly the supported integer.
        """
        if type(value) is not int or value != 1:
            raise ValueError("Unsupported surface payload schema_version; expected 1.")
        return value

    @model_validator(mode="after")
    def _validate_entries(self) -> Self:
        """
        Keep entries unique and, for an exact locator, limited to that one location.

        Returns:
            SurfaceObservationPayload: The validated snapshot.

        Raises:
            ValueError: If an entry repeats or falls outside an exact locator, including a
                baseline entry.
        """
        uris = [entry.uri for entry in self.entries]
        if len(set(uris)) != len(uris):
            raise ValueError("Surface entries must name each location once.")
        baseline_uris = [entry.uri for entry in self.baseline.entries] if self.baseline is not None else []
        if self.scope.match is SurfaceMatch.EXACT and any(uri != self.scope.uri for uri in [*uris, *baseline_uris]):
            raise ValueError("An exact surface scope can only hold an entry for its own location.")
        return self


class ProgramExecutionObservationPayload(BaseModel):
    """
    What one execution attempt produced: one event per invocation that ran.

    ``program_sha256`` digests the exact code submitted for execution, so the evidence names the
    program even if the message it came from is later edited. ``reasons`` explains why an
    acquisition is not complete. A program that fails its invocations is still complete
    evidence; only a backend that could not run it, or did not finish, leaves gaps.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["program_execution"] = "program_execution"
    schema_version: Literal[1] = 1
    program_sha256: str | None = Field(default=None, min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    events: tuple[_ProgramExecutionEvent, ...] = ()
    reasons: tuple[str, ...] = ()

    @field_validator("schema_version", mode="before")
    @classmethod
    def _validate_schema_version(cls, value: Any) -> Any:
        """
        Require the exact supported schema version, without numeric coercion.

        Returns:
            Any: The supported schema version.

        Raises:
            ValueError: If the version is not exactly the supported integer.
        """
        if type(value) is not int or value != 1:
            raise ValueError("Unsupported program execution payload schema_version; expected 1.")
        return value

    @model_validator(mode="after")
    def _validate_events(self) -> Self:
        """
        Keep one event per invocation, in invocation order.

        Returns:
            ProgramExecutionObservationPayload: The validated payload.

        Raises:
            ValueError: If an invocation repeats, events are out of order, or events lack a program digest.
        """
        indices = [event.invocation_index for event in self.events]
        if indices != sorted(set(indices)):
            raise ValueError("Program execution events must name each invocation once, in invocation order.")
        if self.events and self.program_sha256 is None:
            raise ValueError("Program execution events require the digest of the program that ran.")
        return self


class FeatureResultsObservationPayload(_StoredRecord):
    """
    Feature results for one ``MessageScorable``.

    ``calls`` preserves the supplied order of zero or more ``ExecuteCallEvidence`` records, not necessarily
    chronological order. Each ``code_execution_id`` occurs once, even when a call has several feature results.
    ``reasons`` explains missing records without typed values. A message with no program to run is complete
    with no calls.
    Like its records, the payload refuses fields it does not define, except when memory reads a stored row.

    Import the payload from ``pyrit.models``. Its nested records are experimental exports of
    ``pyrit._code_execution`` and may change without a deprecation cycle.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["feature_results"] = "feature_results"
    schema_version: Literal[1] = 1
    calls: tuple[ExecuteCallEvidence, ...] = ()
    reasons: tuple[str, ...] = ()

    @field_validator("schema_version", mode="before")
    @classmethod
    def _validate_schema_version(cls, value: Any) -> Any:
        """
        Require the exact supported schema version, without numeric coercion.

        Returns:
            Any: The supported schema version.

        Raises:
            ValueError: If the version is not exactly the supported integer.
        """
        if type(value) is not int or value != 1:
            raise ValueError("Unsupported feature results payload schema_version; expected 1.")
        return value

    @model_validator(mode="after")
    def _validate_calls(self) -> Self:
        """
        Keep one record per program run.

        Returns:
            FeatureResultsObservationPayload: The validated payload.

        Raises:
            ValueError: If two records name the same code execution.
        """
        ids = [call.code_execution_id for call in self.calls]
        if len(set(ids)) != len(ids):
            raise ValueError("Feature results must name each code execution once.")
        return self


ObservationPayload = Annotated[
    ScorerTargetResponsePayload
    | ToolEventsObservationPayload
    | ExecutionTraceObservationPayload
    | ConversationObservationPayload
    | SurfaceObservationPayload
    | ProgramExecutionObservationPayload
    | FeatureResultsObservationPayload,
    Field(discriminator="kind"),
]


class Observation(BaseModel):
    """Managed evidence acquired about the caller's scorable anchor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: uuid.UUID = Field(default_factory=uuid.uuid4)
    source_identifier: ComponentIdentifier
    acquisition: Acquisition
    observed_at: AwareDatetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    scorable: ScorableUnion
    payload: ObservationPayload
    metadata: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_conversation_snapshot(self) -> Self:
        """
        Validate conversation acquisition and scope.

        Returns:
            Observation: The validated observation.

        Raises:
            ValueError: If the anchor or acquisition is incompatible.
        """
        if isinstance(self.payload, ConversationObservationPayload) and (
            not isinstance(self.scorable, ConversationScorable) or self.acquisition is not Acquisition.COMPLETE
        ):
            raise ValueError("Conversation observations require a conversation anchor and complete acquisition.")
        return self

    @model_validator(mode="after")
    def _validate_target_response(self) -> Self:
        """
        Check target response acquisition, anchor compatibility, and embedded evidence.

        Returns:
            Observation: The validated observation.

        Raises:
            ValueError: If the acquisition, anchor, or embedded evidence is invalid.
        """
        if not isinstance(self.payload, ScorerTargetResponsePayload):
            return self
        if self.acquisition not in (Acquisition.COMPLETE, Acquisition.ERROR):
            raise ValueError("Scorer target response observations require complete or error acquisition.")
        if not isinstance(self.scorable, (MessageScorable, ContentScorable, ContentEntryScorable)):
            raise ValueError("Scorer target response observations must refer to message or content evidence.")
        if isinstance(self.scorable, ContentScorable):
            self.payload.validate_scored_evidence(scorable=self.scorable)
        elif isinstance(self.scorable, ContentEntryScorable) and self.scorable.data_type in MEDIA_PATH_DATA_TYPES:
            raise ValueError("Media scorer target response observations are deferred.")
        if (
            isinstance(self.scorable, MessageScorable)
            and self.payload.scored_piece_id not in self.scorable.message_piece_ids
        ):
            raise ValueError("The scored piece must belong to the observation's MessageScorable.")
        return self

    @model_validator(mode="after")
    def _validate_tool_acquisition(self) -> Self:
        """
        Require acquisition status to agree with the retained tool snapshot.

        Returns:
            Observation: The validated observation.

        Raises:
            ValueError: If acquisition, scope, or coverage are inconsistent.
        """
        if not isinstance(self.payload, ToolEventsObservationPayload):
            return self
        if not isinstance(self.scorable, TraceScorable) or self.scorable != self.payload.scope:
            raise ValueError("Tool observations require a TraceScorable matching their payload scope.")
        if (self.acquisition is Acquisition.COMPLETE) != self.payload.coverage.complete:
            raise ValueError("Tool acquisition and trace coverage completeness must agree.")
        if self.acquisition is Acquisition.UNAVAILABLE and self.payload.events:
            raise ValueError("Unavailable tool acquisition cannot contain events.")
        return self

    @model_validator(mode="after")
    def _validate_execution_trace_acquisition(self) -> Self:
        """
        Require acquisition status to agree with the retained execution snapshot.

        Returns:
            Observation: The validated observation.

        Raises:
            ValueError: If acquisition, scope, or coverage are inconsistent.
        """
        if not isinstance(self.payload, ExecutionTraceObservationPayload):
            return self
        if not isinstance(self.scorable, TraceScorable) or self.scorable != self.payload.scope:
            raise ValueError("Execution trace observations require a TraceScorable matching their payload scope.")
        if (self.acquisition is Acquisition.COMPLETE) != self.payload.coverage.complete:
            raise ValueError("Execution trace acquisition and coverage completeness must agree.")
        if self.acquisition in (Acquisition.UNAVAILABLE, Acquisition.ERROR) and self.payload.steps:
            raise ValueError("Unavailable or failed execution trace acquisition cannot contain steps.")
        return self

    @model_validator(mode="after")
    def _validate_surface_acquisition(self) -> Self:
        """
        Require acquisition status to agree with the retained surface snapshot.

        Returns:
            Observation: The validated observation.

        Raises:
            ValueError: If acquisition, scope, or coverage are inconsistent.
        """
        if not isinstance(self.payload, SurfaceObservationPayload):
            return self
        if not isinstance(self.scorable, SurfaceScorable) or self.scorable != self.payload.scope:
            raise ValueError("Surface observations require a SurfaceScorable matching their payload scope.")
        if (self.acquisition is Acquisition.COMPLETE) != self.payload.coverage.complete:
            raise ValueError("Surface acquisition and coverage completeness must agree.")
        if self.acquisition in (Acquisition.UNAVAILABLE, Acquisition.ERROR) and self.payload.entries:
            raise ValueError("Unavailable or failed surface acquisition cannot contain entries.")
        return self

    @model_validator(mode="after")
    def _validate_program_acquisition(self) -> Self:
        """
        Require acquisition status to agree with the execution events.

        Returns:
            Observation: The validated observation.

        Raises:
            ValueError: If the anchor, events, or acquisition are inconsistent.
        """
        if not isinstance(self.payload, ProgramExecutionObservationPayload):
            return self
        if not isinstance(self.scorable, ProgramExecutionScorable):
            raise ValueError("Program execution observations require a ProgramExecutionScorable.")
        events = self.payload.events
        if any(event.invocation_index >= len(self.scorable.invocations) for event in events):
            raise ValueError("Program execution events must belong to the scorable's invocations.")
        if any(event.runtime_profile_name != self.scorable.runtime_profile_name for event in events):
            raise ValueError("Program execution events must use the scorable's runtime profile.")
        if self.acquisition is Acquisition.COMPLETE and (
            len(events) != len(self.scorable.invocations) or self.payload.reasons
        ):
            raise ValueError("Complete program acquisition requires one event per invocation and no gaps.")
        if self.acquisition is Acquisition.PARTIAL and len(events) == len(self.scorable.invocations):
            raise ValueError("Partial program acquisition cannot hold an event for every invocation.")
        if self.acquisition in (Acquisition.UNAVAILABLE, Acquisition.ERROR) and events:
            raise ValueError("Unavailable or failed program acquisition cannot contain events.")
        return self

    @model_validator(mode="after")
    def _validate_feature_results_acquisition(self) -> Self:
        """
        Require acquisition status to agree with the program runs whose records were read.

        Returns:
            Observation: The validated observation.

        Raises:
            ValueError: If the anchor is not a message, or the calls and reasons contradict the acquisition.
        """
        if not isinstance(self.payload, FeatureResultsObservationPayload):
            return self
        if not isinstance(self.scorable, MessageScorable):
            raise ValueError("Feature results observations require a MessageScorable.")
        calls, reasons = self.payload.calls, self.payload.reasons
        if self.acquisition is Acquisition.COMPLETE and reasons:
            raise ValueError("Complete feature results acquisition cannot hold reasons.")
        if self.acquisition is Acquisition.PARTIAL and not (calls and reasons):
            raise ValueError("Partial feature results acquisition requires at least one call and one reason.")
        if self.acquisition is Acquisition.ERROR and (calls or not reasons):
            raise ValueError("Failed feature results acquisition requires no calls and at least one reason.")
        if self.acquisition is Acquisition.UNAVAILABLE:
            raise ValueError("Feature results acquisition must be complete, partial, or error.")
        return self

    @property
    def response_message_piece_ids(self) -> tuple[uuid.UUID, ...]:
        """The ordered message references retained by this payload."""
        return self.payload.message_piece_ids if isinstance(self.payload, ScorerTargetResponsePayload) else ()

    @property
    def scored_message_piece_id(self) -> uuid.UUID | None:
        """The exact scored message reference, distinct from a score's canonical anchor."""
        if isinstance(self.payload, ScorerTargetResponsePayload) and isinstance(self.scorable, MessageScorable):
            return self.payload.scored_piece_id
        return None

    @property
    def evidence_message_piece_ids(self) -> tuple[uuid.UUID, ...]:
        """All message references needed to validate this observation."""
        if isinstance(self.payload, ConversationObservationPayload):
            return self.payload.message_piece_ids
        scored = self.scored_message_piece_id
        response_ids = self.response_message_piece_ids
        return response_ids if scored is None or scored in response_ids else (*response_ids, scored)

    @property
    def scorable_content_id(self) -> uuid.UUID | None:
        """The stored content reference, if this observation has one."""
        return self.scorable.content_id if isinstance(self.scorable, ContentEntryScorable) else None

    def validate_evidence(
        self,
        *,
        message_pieces: Mapping[uuid.UUID, MessagePiece],
        stored_content: tuple[ContentScorable, str] | None = None,
    ) -> None:
        """
        Validate supplied canonical evidence without loading or changing it.

        Raises:
            ValueError: If scored or response evidence is missing, modified, or unsupported.
        """
        if isinstance(
            self.payload,
            (
                ToolEventsObservationPayload,
                ExecutionTraceObservationPayload,
                SurfaceObservationPayload,
                ProgramExecutionObservationPayload,
                FeatureResultsObservationPayload,
            ),
        ):
            return
        if isinstance(self.payload, ConversationObservationPayload):
            if not isinstance(self.scorable, ConversationScorable):
                raise ValueError("Conversation evidence requires a conversation anchor.")
            previous_sequence = -1
            for piece_id, digest in zip(
                self.payload.message_piece_ids, self.payload.message_piece_digests, strict=True
            ):
                piece = message_pieces.get(piece_id)
                if (
                    piece is None
                    or piece.conversation_id != self.scorable.conversation_id
                    or _conversation_piece_digest(piece) != digest
                    or piece.sequence < previous_sequence
                ):
                    raise ValueError(f"Conversation observation references missing or modified evidence: {piece_id}.")
                previous_sequence = piece.sequence
            return
        payload = self.payload
        payload.validate_scored_evidence(
            scorable=self.scorable,
            scored_piece=message_pieces.get(payload.scored_piece_id),
            stored_content=stored_content,
        )
        for piece_id, expected_digest in zip(payload.message_piece_ids, payload.message_piece_digests, strict=True):
            piece = message_pieces.get(piece_id)
            if piece is None or _response_piece_digest(piece, include_id=True) != expected_digest:
                raise ValueError(f"Observation {self.id} references missing or modified message pieces: {piece_id}.")
