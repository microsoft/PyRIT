# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Attack-related request and response models.

All interactions in the UI are modeled as "attacks" - including manual conversations.
This is the attack-centric API design where every user interaction targets a model.
"""

import copy
import uuid
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Self, cast

from pydantic import (
    AfterValidator,
    BaseModel,
    Field,
    GetJsonSchemaHandler,
    computed_field,
    field_serializer,
    model_validator,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema

from pyrit.backend.models._media import build_filename, infer_mime_type
from pyrit.backend.models.common import (
    MAX_IDENTIFIER_LENGTH,
    MAX_ITEMS,
    IdentifierStr,
    LabelDict,
    PaginationInfo,
    TextStr,
)
from pyrit.common import print_deprecation_message
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    ChatMessageRole,
    ComponentIdentifier,
    ConversationReference,
    ConversationSummary,
    Message,
    MessagePiece,
    PromptDataType,
    PromptResponseError,
    Score,
    TargetCapabilities,
)
from pyrit.models.component_spec import RegisteredComponentReference, TargetBinding
from pyrit.models.results.attack_result import ManualContinuation, ScoringFailure, normalize_legacy_attack_attribution


class TargetInfo(BaseModel):
    """Target identity plus an optional persisted registry lookup hint."""

    target_type: str = Field(..., description="Target class name (e.g., 'OpenAIChatTarget')")
    target_registry_name: str | None = Field(None, description="Registry alias used to create the attack")
    identifier: ComponentIdentifier | None = Field(None, description="Persisted target identity for inspection")
    endpoint: str | None = Field(None, description="Target endpoint URL")
    model_name: str | None = Field(None, description="Model or deployment name")
    identifier_hash: str = Field(..., description="Canonical target identifier hash")
    binding: TargetBinding | None = None
    capabilities: TargetCapabilities | None = None
    supports_history_replay: bool | None = None


class ScoreView(Score):
    """
    API view of a ``pyrit.models.Score``.

    Exposes every canonical score field and adds a flattened ``scorer_type`` so
    clients don't have to dig into ``scorer_class_identifier``.
    """

    is_objective_score: bool = Field(
        default=False,
        description="Whether this is the effective objective score referenced by AttackResult.last_score.",
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def scorer_type(self) -> str:
        """The scorer class name, or ``"Unknown"`` when unavailable."""
        identifier = self.scorer_class_identifier
        if identifier and identifier.class_name:
            return identifier.class_name
        return "Unknown"

    @classmethod
    def from_domain(cls, score: Score, *, is_objective_score: bool = False) -> Self:
        """
        Build a ``ScoreView`` from a domain ``Score`` without re-validating.

        Uses ``model_construct`` to bypass the domain validators (the score is
        already valid) and copies fields by reference to preserve UUIDs,
        datetimes, and identifier objects.

        Returns:
            A ``ScoreView`` mirroring the domain score's fields.
        """
        return cls.model_construct(
            **{name: getattr(score, name) for name in Score.model_fields},
            is_objective_score=is_objective_score,
        )


class MessagePieceView(MessagePiece):
    """
    API view of a ``pyrit.models.MessagePiece``.

    Inherits the canonical piece fields unchanged: ``original_value`` /
    ``converted_value`` carry the raw stored content the server holds (text, a
    local file path, a blob URL, or a data URI — whatever the database has).

    Adds presentation-only fields the client needs:

    - ``original_value_url`` / ``converted_value_url`` — client-fetchable URLs
      populated by the mapper for media pieces (``/api/media?path=...`` for
      local files; SAS-signed URLs for Azure Blob; pass-through for data URIs
      and existing http(s) URLs). ``None`` for plain text and empty values.
    - ``*_mime_type`` / ``*_filename`` — MIME types and download filenames
      derived from the raw values at map time.

    ``response_error_description`` is an optional error detail that defaults to
    ``None``; the canonical piece carries no separate description.
    """

    scores: list[ScoreView] = Field(default_factory=list)
    original_value_url: str | None = Field(
        default=None,
        description=(
            "Client-fetchable URL for the original media value (e.g. "
            "/api/media?path=... or a SAS-signed blob URL). None for text pieces."
        ),
    )
    converted_value_url: str | None = Field(
        default=None,
        description=(
            "Client-fetchable URL for the converted media value (e.g. "
            "/api/media?path=... or a SAS-signed blob URL). None for text pieces."
        ),
    )
    original_value_mime_type: str | None = Field(default=None, description="MIME type of the original value")
    converted_value_mime_type: str | None = Field(default=None, description="MIME type of the converted value")
    original_filename: str | None = Field(default=None, description="Download filename for the original value")
    converted_filename: str | None = Field(default=None, description="Download filename for the converted value")
    response_error_description: str | None = Field(
        default=None, description="Description of the error if response_error is not 'none'"
    )

    @classmethod
    def from_domain(
        cls,
        piece: MessagePiece,
        *,
        scores: list[Score] | None = None,
        objective_score_id: uuid.UUID | str | None = None,
        original_value_url: str | None = None,
        converted_value_url: str | None = None,
    ) -> Self:
        """
        Build a ``MessagePieceView`` from a domain piece without re-validating.

        The canonical piece fields (``original_value``, ``converted_value``,
        sha256s, role, ids, etc.) are copied through unchanged. The optional
        kwargs are purely additive: ``scores`` is fetched separately from memory
        (``MessagePiece`` no longer carries scores) and the ``*_value_url`` fields
        give the client fetchable media URLs.

        Args:
            piece: The domain message piece.
            scores: Domain scores attached to this piece, fetched from memory.
            objective_score_id: ID of the attack's canonical objective score.
            original_value_url: Client-fetchable URL for ``piece.original_value``
                when it's media; ``None`` for text.
            converted_value_url: Client-fetchable URL for ``piece.converted_value``
                when it's media; ``None`` for text.

        Returns:
            A ``MessagePieceView`` with derived MIME types, filenames, and views.
        """
        data = {name: getattr(piece, name) for name in MessagePiece.model_fields}
        orig_dtype = piece.original_value_data_type or "text"
        conv_dtype = piece.converted_value_data_type or "text"
        data.update(
            scores=[
                ScoreView.from_domain(
                    score,
                    is_objective_score=objective_score_id is not None and str(score.id) == str(objective_score_id),
                )
                for score in (scores or [])
            ],
            original_value_url=original_value_url,
            converted_value_url=converted_value_url,
            original_value_mime_type=infer_mime_type(value=piece.original_value, data_type=orig_dtype),
            converted_value_mime_type=infer_mime_type(value=piece.converted_value, data_type=conv_dtype),
            original_filename=build_filename(
                data_type=orig_dtype, sha256=piece.original_value_sha256, value=piece.original_value
            ),
            converted_filename=build_filename(
                data_type=conv_dtype, sha256=piece.converted_value_sha256, value=piece.converted_value
            ),
        )
        return cls.model_construct(**data)


class MessageView(Message[MessagePieceView]):
    """
    API view of a ``pyrit.models.Message``.

    Adds turn-level metadata (``turn_number``, ``role``, ``created_at``) derived
    from the first piece, and narrows ``message_pieces`` to ``MessagePieceView``.
    """

    message_pieces: list[MessagePieceView] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def turn_number(self) -> int:
        """The sequence of the first piece (the conversation turn)."""
        return self.message_pieces[0].sequence if self.message_pieces else 0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def role(self) -> ChatMessageRole:
        """The role of the first piece."""
        return self.message_pieces[0].role if self.message_pieces else "user"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def created_at(self) -> datetime:
        """The timestamp of the first piece."""
        return self.message_pieces[0].timestamp if self.message_pieces else datetime.now(UTC)


class AttackSummary(AttackResult[MessagePieceView, ScoreView]):
    """
    API view of a ``pyrit.models.AttackResult``.

    Inherits every canonical attack-result field (including ``last_response``,
    score fields, and ``retry_events``) and adds presentation data: computed
    projections of the strategy identifier plus mapper-populated conversation
    stats. ``last_response`` and score fields are narrowed to their view types so
    their presentation fields serialize.
    """

    last_response: MessagePieceView | None = None
    automated_score: ScoreView | None = None
    human_score: ScoreView | None = None

    # Mapper-populated presentation fields (need external stats / metadata).
    operation_name: str | None = Field(
        default=None, description="Current saved Operation name, or the historical name for legacy activity"
    )
    message_count: int = Field(default=0, description="Total number of messages in the attack")
    last_message_preview: str | None = Field(default=None, description="Preview of the last message")
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC), description="Attack creation timestamp")
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC), description="Last update timestamp")

    chat_scorer: RegisteredComponentReference | None = Field(
        default=None, description="Scorer for future manual responses"
    )
    chat_scorer_inherited: bool = Field(default=False, description="Uses the scan's registered original scorer")
    execution_read_only: bool = Field(default=False, description="Execution changes require a manual continuation")
    in_progress: bool = Field(
        default=False, description="The attack is still running in a scan; its result is not saved yet"
    )
    scenario_result_id: str | None = Field(default=None, description="The scan run that produced this attack")
    scenario_run_name: str | None = Field(
        default=None, description="That scan's registered scenario name, or its scenario's own name when it has none"
    )

    @computed_field
    @property
    def manual_continuation(self) -> ManualContinuation | None:
        """The original automated conversation and handoff response, when this is a continuation."""
        value = self.metadata.get(ManualContinuation.METADATA_KEY)
        return ManualContinuation.model_validate(value) if value is not None else None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def target_unbound(self) -> bool:
        """Whether this manual attack was deliberately saved without a target."""
        return self.metadata.get("target_unbound") is True

    @computed_field  # type: ignore[prop-decorator]
    @property
    def last_score(self) -> ScoreView | None:
        """The human score when present, otherwise the automated score."""
        return self.human_score or self.automated_score

    @field_serializer("related_conversations")
    def _serialize_related_conversations(
        self,
        related_conversations: set[ConversationReference],
    ) -> list[dict[str, Any]]:
        """
        Serialize related conversations in a stable (sorted) order for deterministic output.

        Returns:
            A list of serialized conversation references ordered by ``conversation_id``.
        """
        ordered = sorted(related_conversations, key=lambda ref: ref.conversation_id)
        return [ref.model_dump() for ref in ordered]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def attack_type(self) -> str:
        """The attack strategy class name, or ``"Unknown"``."""
        identifier = self.get_attack_strategy_identifier()
        return identifier.class_name if identifier else "Unknown"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def attack_specific_params(self) -> dict[str, Any] | None:
        """The attack strategy params, or ``None``."""
        identifier = self.get_attack_strategy_identifier()
        return (identifier.params or None) if identifier else None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def target(self) -> TargetInfo | None:
        """The objective target info extracted from the identifier."""
        identifier = self.get_attack_strategy_identifier()
        target_id = identifier.get_child("objective_target") if identifier else None
        if not target_id:
            return None
        target_registry_name = self.metadata.get("target_registry_name")
        binding = TargetBinding.from_metadata(self.metadata)
        saved = self.metadata.get("target_capabilities")
        capabilities = TargetCapabilities.model_validate(saved) if saved is not None else None
        if binding is not None:
            capabilities = binding.capabilities
        return TargetInfo(
            target_type=target_id.class_name,
            target_registry_name=target_registry_name if isinstance(target_registry_name, str) else None,
            identifier=target_id,
            endpoint=cast("str | None", target_id.params.get("endpoint") or None),
            model_name=cast("str | None", target_id.params.get("model_name") or None),
            identifier_hash=target_id.hash,
            binding=binding,
            capabilities=capabilities,
            supports_history_replay=self.metadata.get("target_supports_history_replay"),
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def converters(self) -> list[str]:
        """The request-converter class names applied in this attack."""
        identifier = self.get_attack_strategy_identifier()
        converter_ids = identifier.get_child_list("request_converters") if identifier else []
        return [c.class_name for c in converter_ids]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def related_conversation_ids(self) -> list[str]:
        """The IDs of related conversations, sorted for stable output."""
        return sorted(ref.conversation_id for ref in self.related_conversations)


class AttackMetadata(BaseModel):
    """Chat metadata without reference collections, transcript bodies, or result hierarchies."""

    attack_result_id: str
    conversation_id: str
    objective: str
    labels: dict[str, str] = Field(default_factory=dict)
    operator: str | None = None
    operation_id: str | None = None
    operation_name: str | None = Field(
        default=None, description="Current saved Operation name, or the historical name for legacy activity"
    )
    target: TargetInfo | None = None
    target_unbound: bool = False
    outcome: AttackOutcome
    automated_score: ScoreView | None = None
    human_score: ScoreView | None = None
    chat_scorer: RegisteredComponentReference | None = None
    chat_scorer_inherited: bool = False
    execution_read_only: bool = False
    in_progress: bool = Field(
        default=False, description="The attack is still running in a scan; its result is not saved yet"
    )
    scenario_result_id: str | None = Field(default=None, description="The scan run that produced this attack")
    manual_continuation: ManualContinuation | None = None
    last_response_message_piece_id: str | None = None
    related_conversation_count: int = Field(..., ge=0, description="Number of pruned conversations, excluding main")
    selected_conversation_id: str
    selected_conversation_valid: bool = Field(
        ..., description="Selected conversation is a saved main or pruned reference"
    )


# ============================================================================
# Conversation Messages Response
# ============================================================================


class TargetResponseStatus(BaseModel):
    """Error status and turn identifiers for the latest real target response."""

    response_error: PromptResponseError = Field(
        ...,
        description="Error category recorded for the latest target response, or 'none' if no piece reports an error",
    )
    request_turn_number: int = Field(..., description="Turn number of the user request sent to the target")
    response_turn_number: int = Field(..., description="Turn number of the target's assistant response")


class ConversationMessagesResponse(BaseModel):
    """Response containing all messages for a conversation."""

    conversation_id: str = Field(..., description="Conversation identifier")
    messages: list[MessageView] = Field(default_factory=list, description="All messages in order")
    scoring_failure: ScoringFailure | None = None
    automated_score: ScoreView | None = None
    outcome: AttackOutcome | None = Field(
        default=None, description="Outcome for the latest response; a human score overrides the attack"
    )
    latest_response_id: str | None = Field(
        default=None, description="First piece ID of the latest live assistant response"
    )
    target_response_status: TargetResponseStatus | None = Field(
        default=None,
        description=(
            "Error status of the latest real assistant response and its associated user request. "
            "None when the conversation does not end with a target response."
        ),
    )
    pagination: PaginationInfo | None = None
    partial_message_sequences: list[int] = Field(default_factory=list)


# ============================================================================
# Attack List Response (Paginated)
# ============================================================================


class AttackListResponse(BaseModel):
    """Paginated response for listing attacks."""

    items: list[AttackSummary] = Field(..., description="List of attack summaries")
    pagination: PaginationInfo = Field(..., description="Pagination metadata")


class AttackOptionsResponse(BaseModel):
    """Response containing unique attack type names used across attacks."""

    attack_types: list[str] = Field(..., description="Sorted list of unique attack type names found in attack results")


class ConverterOptionsResponse(BaseModel):
    """Response containing unique converter type names used across attacks."""

    converter_types: list[str] = Field(
        ..., description="Sorted list of unique converter type names found in attack results"
    )


# ============================================================================
# Message Input Models
# ============================================================================


class MessagePieceRequest(BaseModel):
    """A piece of content for a message."""

    data_type: PromptDataType = Field(default="text", description="Original value's prompt data type.")
    original_value: str = Field(..., description="Original value (text or base64 for media)")
    converted_value: str | None = Field(None, description="Converted value. If provided, bypasses converters.")
    converted_value_data_type: PromptDataType | None = Field(
        None,
        description="Final converted value's data type. Defaults to data_type; requires converted_value.",
    )
    applied_converter_ids: list[IdentifierStr] | None = Field(
        None,
        max_length=MAX_ITEMS,
        description="Registry IDs of converters already applied, in execution order, including duplicates. "
        "Requires converted_value. Use an empty list for manual edits.",
    )
    applied_converter_provenance: list[str | None] | None = Field(None, max_length=MAX_ITEMS)
    mime_type: IdentifierStr | None = Field(None, description="MIME type for media content")
    prompt_metadata: dict[IdentifierStr, Any] | None = Field(
        None,
        max_length=MAX_ITEMS,
        description="Metadata to attach to the piece (e.g., {'video_id': '...'} for remix mode).",
    )
    original_prompt_id: uuid.UUID | None = Field(
        None,
        description="ID of the source piece when prepending from an existing conversation. "
        "Preserves lineage so the new piece traces back to the original.",
    )
    source_piece_id: uuid.UUID | None = Field(
        None, description="Source piece for a complete conversation save; verified against its source conversation."
    )

    @model_validator(mode="after")
    def _validate_converted_value_data_type(self) -> Self:
        """
        Validate that an explicit converted type accompanies a converted value.

        Returns:
            The validated request piece.

        Raises:
            ValueError: If a converted type is supplied without a converted value.
        """
        if self.converted_value_data_type is not None and self.converted_value is None:
            raise ValueError("converted_value_data_type requires converted_value")
        if self.applied_converter_ids is not None and self.converted_value is None:
            raise ValueError("applied_converter_ids requires converted_value")
        if self.applied_converter_provenance is not None and (
            self.applied_converter_ids is None
            or len(self.applied_converter_provenance) != len(self.applied_converter_ids)
        ):
            raise ValueError("applied_converter_provenance must match applied_converter_ids")
        return self


class MessageRequest(BaseModel):
    """An ordered message input shared by conversation creation and editing."""

    role: ChatMessageRole = Field(..., description="Message role")
    pieces: list[MessagePieceRequest] = Field(
        ..., description="Message pieces (supports multimodal)", min_length=1, max_length=50
    )


PrependedMessageRequest = MessageRequest


class _AttackAttributionInput(BaseModel):
    """Shared first-class attribution input with temporary legacy label aliases."""

    operator: str | None = Field(None, max_length=128, description="Operator responsible for the attack")
    # TODO(PyRIT 1.4): Remove with Operation name attribution.
    operation: str | None = Field(None, max_length=128, description="Deprecated saved Operation name; use operation_id")
    operation_id: uuid.UUID | None = Field(None, description="Saved Operation reference, or unassigned")
    labels: LabelDict | None = Field(None, description="Arbitrary user-defined labels for filtering")

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_attribution_labels(cls, data: Any) -> Any:
        """
        Normalize deprecated label aliases without mutating the caller's dictionaries.

        TODO(PyRIT 1.4): Remove this validator with legacy attribution label aliases.

        Returns:
            The normalized model input.

        Raises:
            ValueError: If an alias is not a string or conflicts with a dedicated field.
        """
        if not isinstance(data, dict) or not isinstance(data.get("labels"), dict):
            return data
        normalized = dict(data)
        remaining, operator, operation = normalize_legacy_attack_attribution(
            labels=normalized["labels"],
            operator=normalized.get("operator"),
            operation=normalized.get("operation"),
        )
        normalized["labels"] = remaining
        normalized["operator"] = operator
        normalized["operation"] = operation
        return normalized


_TARGET_BINDING_LIMITED_FIELDS = ("source_name", "source_hash", "effective_hash")


def _limit_target_binding(binding: TargetBinding) -> TargetBinding:
    """
    Apply the identifier limit to a binding a caller sends.

    Saved bindings are read without this limit, so attacks saved before it keep loading.

    Returns:
        TargetBinding: The unchanged binding.

    Raises:
        ValueError: If a name or hash is longer than the identifier limit.
    """
    if any(len(getattr(binding, field)) > MAX_IDENTIFIER_LENGTH for field in _TARGET_BINDING_LIMITED_FIELDS):
        raise ValueError(f"Target binding names and hashes are limited to {MAX_IDENTIFIER_LENGTH} characters.")
    return binding


class _TargetBindingInputSchema:
    """Show the identifier limit in the schema of a binding a caller sends."""

    def __get_pydantic_json_schema__(self, core_schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        """Return the binding schema with the limit, described inline for request fields only."""
        schema = handler(core_schema)
        if handler.mode != "validation":
            return schema
        # Saved bindings are read without the limit, so the shared definition stays unchanged.
        limited = copy.deepcopy(handler.resolve_ref_schema(schema))
        for field in _TARGET_BINDING_LIMITED_FIELDS:
            limited["properties"][field]["maxLength"] = MAX_IDENTIFIER_LENGTH
        return limited


TargetBindingInput = Annotated[TargetBinding, AfterValidator(_limit_target_binding), _TargetBindingInputSchema()]


# ============================================================================
# Create Attack
# ============================================================================


class CreateAttackRequest(_AttackAttributionInput):
    """
    Request to create a new manual attack.

    ``objective`` is the goal, not the strategy type or a display name.
    The deprecated ``name`` input aliases ``objective`` when it is omitted
    or null. If both are non-null, they must match exactly, including empty strings.

    For branching from an existing conversation into a new attack, provide
    ``source_conversation_id`` and ``cutoff_index``.  The backend will
    duplicate messages up to and including the cutoff turn, preserving
    lineage via ``original_prompt_id``.  The new attack gets the labels
    supplied in ``labels`` (typically the current operator's labels).
    """

    objective: TextStr | None = Field(None, description="Attack objective; omitted or null means no objective")
    name: TextStr | None = Field(
        None,
        description="Deprecated input alias for objective, not a display name or strategy type. "
        "Used when objective is omitted or null; non-null values must match when both are supplied.",
        json_schema_extra={"deprecated": True},
    )
    target_binding: TargetBindingInput | None = None
    chat_scorer: RegisteredComponentReference | None = None
    target_registry_name: IdentifierStr | None = Field(
        None, description="Target registry name, or None for a saved unbound attack"
    )
    source_conversation_id: IdentifierStr | None = Field(
        None, description="Conversation to branch from (clone messages into the new attack)"
    )
    cutoff_index: int | None = Field(
        None, ge=0, description="Include messages up to and including this turn index (0-based)"
    )
    system_prompt: str | None = Field(
        None,
        description="System prompt lowered to a single system-role message at the front of the conversation. "
        "Composes with prepended_conversation (the system message is inserted first).",
    )
    prepended_conversation: list[MessageRequest] | None = Field(
        None, description="Messages to prepend (system prompts, branching context)", max_length=200
    )

    @model_validator(mode="after")
    def _normalize_legacy_objective(self) -> Self:
        """
        Normalize the deprecated name input.

        Returns:
            The request with its resolved objective.

        Raises:
            ValueError: If non-null name and objective values disagree.
        """
        if self.name is not None:
            print_deprecation_message(
                old_item="CreateAttackRequest.name",
                new_item="CreateAttackRequest.objective",
                removed_in="1.4.0",
            )
            if self.objective is not None and self.objective != self.name:
                raise ValueError("name and objective must match when both are supplied")
            self.objective = self.name
        return self


class CreateAttackResponse(BaseModel):
    """Response after creating an attack."""

    attack_result_id: str = Field(..., description="Database-assigned unique ID for the AttackResult")
    conversation_id: str = Field(..., description="Unique conversation identifier")
    created_at: datetime = Field(..., description="Attack creation timestamp")


# ============================================================================
# Update Attack
# ============================================================================


class UpdateAttackRequest(BaseModel):
    """Request to update mutable attack fields."""

    outcome: Literal["undetermined", "success", "failure", "error"] | None = Field(
        default=None,
        description="Updated attack outcome",
    )
    chat_scorer: RegisteredComponentReference | None = None
    default_chat_scorer: RegisteredComponentReference | None = None
    objective: TextStr | None = Field(default=None, description="Shared objective for all conversations in the attack")
    expected_objective: str | None = Field(
        default=None, description="Objective read before editing, for conflict detection"
    )

    @model_validator(mode="after")
    def _validate_update(self) -> Self:
        """
        Validate that the request contains a supported update.

        Returns:
            UpdateAttackRequest: The validated request.
        """
        if self.outcome is None and self.objective is None and "chat_scorer" not in self.model_fields_set:
            raise ValueError("At least one mutable attack field must be supplied")
        if self.objective is not None:
            self.objective = self.objective.strip()
        return self


# ============================================================================
# Related Conversations
# ============================================================================


class AttackConversationsResponse(BaseModel):
    """Response listing all conversations belonging to an attack."""

    attack_result_id: str = Field(..., description="The AttackResult ID")
    main_conversation_id: str = Field(..., description="The attack's primary conversation_id")
    conversations: list[ConversationSummary] = Field(
        default_factory=list, description="All conversations including main"
    )
    pagination: PaginationInfo | None = None
    total_count: int | None = None


class CreateConversationRequest(BaseModel):
    """
    Request to create a new conversation within an existing attack.

    For branching from an existing conversation, provide ``source_conversation_id``
    and ``cutoff_index``. The backend will duplicate messages up to and including
    the cutoff turn, preserving tracking relationships (original_prompt_id).
    """

    source_conversation_id: IdentifierStr | None = Field(None, description="Conversation to branch from")
    cutoff_index: int | None = Field(
        None, ge=0, description="Include messages up to and including this turn index (0-based)"
    )


class CreateConversationResponse(BaseModel):
    """Response after creating a new related conversation."""

    conversation_id: str = Field(..., description="New conversation identifier")
    created_at: datetime = Field(..., description="Conversation creation timestamp")


ConversationPieceRequest = MessagePieceRequest
ConversationMessageRequest = MessageRequest


class SaveConversationRequest(_AttackAttributionInput):
    """Save a complete draft without sending it, optionally reusing unsent history."""

    save_id: uuid.UUID
    chat_scorer: RegisteredComponentReference | None = None
    default_chat_scorer: RegisteredComponentReference | None = None
    destination: Literal["same_attack", "new_attack"]
    attack_result_id: uuid.UUID | None = None
    source_attack_result_id: uuid.UUID | None = None
    source_conversation_id: uuid.UUID | None = None
    expected_objective: str | None = None
    objective: str | None = Field(None, description="Omit to keep the destination's objective unchanged")
    target_registry_name: IdentifierStr | None = None
    target_binding: TargetBindingInput | None = None
    messages: list[MessageRequest] = Field(default_factory=list)
    reuse_unsent_conversation: bool = False
    expected_source_piece_ids: list[uuid.UUID] | None = None

    @model_validator(mode="after")
    def _validate_destination(self) -> Self:
        """
        Validate source and destination references.

        Returns:
            The validated save request.
        """
        if (self.destination == "same_attack") != (self.attack_result_id is not None):
            raise ValueError("Same attack requires attack_result_id; New attack must not supply it")
        if (self.source_attack_result_id is None) != (self.source_conversation_id is None):
            raise ValueError("Both source attack and source conversation are required together")
        if self.reuse_unsent_conversation and (
            self.destination != "same_attack"
            or self.source_attack_result_id != self.attack_result_id
            or self.source_conversation_id is None
            or self.expected_source_piece_ids is None
        ):
            raise ValueError("Reusing unsent history requires the same source attack and an expected piece snapshot")
        if self.objective is not None:
            self.objective = self.objective.strip()
        for message in self.messages:
            if message.role not in ("system", "user", "simulated_assistant", "simulated_tool", "developer"):
                raise ValueError("Draft replies must use simulated_assistant or simulated_tool roles")
        return self


class UpdateMainConversationRequest(BaseModel):
    """Request to update the main conversation of an attack result."""

    conversation_id: IdentifierStr = Field(..., description="The conversation to promote to main")


class UpdateMainConversationResponse(BaseModel):
    """Response after updating the main conversation of an attack result."""

    attack_result_id: str = Field(..., description="The AttackResult whose main conversation was swapped")
    conversation_id: str = Field(..., description="The conversation that is now the main conversation")
    updated_at: datetime = Field(..., description="Timestamp when the main conversation was changed")


# ============================================================================
# Add Message
# ============================================================================


class ConverterConfigurationRequest(BaseModel):
    """Registry-backed converter configuration for one ordered pipeline."""

    converter_ids: list[IdentifierStr] = Field(
        ...,
        min_length=1,
        max_length=MAX_ITEMS,
        description="Converter instance IDs to apply in order.",
    )
    indexes_to_apply: list[Annotated[int, Field(ge=0)]] | None = Field(
        None,
        min_length=1,
        max_length=MAX_ITEMS,
        description="Zero-based message piece indexes to which this pipeline applies. Defaults to all indexes.",
    )
    prompt_data_types_to_apply: list[PromptDataType] | None = Field(
        None,
        min_length=1,
        max_length=MAX_ITEMS,
        description="Prompt data types to which this pipeline applies. Defaults to all data types.",
    )


class AddMessageRequest(MessageRequest):
    """
    Request to add a message to an attack.

    If send=True (default for user role), the message is sent to the target
    and we wait for a response. If send=False, the message is just stored
    in memory without sending (useful for system messages, context injection).
    """

    role: ChatMessageRole = Field(default="user", description="Message role")
    send: bool = Field(
        default=True,
        description="If True, send to target and wait for response. If False, just store in memory.",
    )
    target_registry_name: IdentifierStr | None = Field(
        None,
        description="Target registry name. Required when send=True so the backend knows which target to use.",
    )
    target_binding: TargetBindingInput | None = None
    request_converter_configurations: list[ConverterConfigurationRequest] | None = Field(
        None,
        min_length=1,
        max_length=MAX_ITEMS,
        description="Ordered registry-backed converter pipelines to apply to the request.",
    )
    response_converter_configurations: list[ConverterConfigurationRequest] | None = Field(
        None,
        min_length=1,
        max_length=MAX_ITEMS,
        description="Ordered registry-backed converter pipelines to apply to the response.",
    )
    start_token: str = Field(
        default="⟪",
        min_length=1,
        max_length=MAX_IDENTIFIER_LENGTH,
        description="Opening marker for request and response converter pipelines",
    )
    end_token: str = Field(
        default="⟫",
        min_length=1,
        max_length=MAX_IDENTIFIER_LENGTH,
        description="Closing marker for request and response converter pipelines",
    )
    target_conversation_id: IdentifierStr = Field(
        ...,
        description="The conversation_id to store and send messages under. "
        "Usually the attack's main conversation, but can be a related conversation.",
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_converter_ids(cls, data: Any) -> Any:
        """
        Reject the removed top-level ``converter_ids`` field instead of silently ignoring it.

        Unknown fields are otherwise ignored, so a client still sending ``converter_ids``
        would have its message sent without converters and without any error.

        Returns:
            The unchanged model input.

        Raises:
            ValueError: If the input has a top-level ``converter_ids`` field.
        """
        if isinstance(data, dict) and "converter_ids" in data:
            raise ValueError(
                "converter_ids is no longer supported on this request; use request_converter_configurations instead"
            )
        return data

    @model_validator(mode="after")
    def _validate_converter_configurations(self) -> Self:
        """
        Validate converter configuration combinations and request indexes.

        Returns:
            AddMessageRequest: The validated request.

        Raises:
            ValueError: If converter fields conflict, cannot run, or contain an out-of-range request index.
        """
        if any(piece.source_piece_id is not None for piece in self.pieces):
            raise ValueError("source_piece_id requires a complete conversation save")
        has_converter_configurations = bool(
            self.request_converter_configurations or self.response_converter_configurations
        )
        if not self.send and has_converter_configurations:
            raise ValueError("Converter configurations require send=True")

        piece_count = len(self.pieces)
        for configuration in self.request_converter_configurations or []:
            if configuration.indexes_to_apply is None:
                continue
            invalid_indexes = [index for index in configuration.indexes_to_apply if index >= piece_count]
            if invalid_indexes:
                raise ValueError(
                    f"Request converter indexes {invalid_indexes} are out of range for {piece_count} message pieces"
                )

        return self


class AddMessageResponse(BaseModel):
    """
    Response after adding a message.

    Returns the attack metadata and all messages. If send=True was used, the new
    assistant response will be in the messages list. Check messages.target_response_status
    for its error category and associated user turn. HTTP success does not imply
    error-free target processing.
    """

    attack: AttackSummary = Field(..., description="Updated attack metadata")
    messages: ConversationMessagesResponse = Field(..., description="All messages including new one(s)")
