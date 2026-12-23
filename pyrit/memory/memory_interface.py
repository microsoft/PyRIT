# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import abc
import asyncio
import atexit
import hashlib
import json
import logging
import re
import threading
import uuid
import weakref
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Iterator, Mapping, MutableSequence, Sequence
from contextlib import closing
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NamedTuple, NoReturn, ParamSpec, Self, TypeVar, cast
from urllib.parse import urlparse

from sqlalchemy import (
    Column,
    MetaData,
    Select,
    String,
    Unicode,
    and_,
    bindparam,
    case,
    column,
    delete,
    exists,
    false,
    func,
    literal,
    not_,
    null,
    or_,
    outerjoin,
    select,
    true,
    type_coerce,
    union_all,
    update,
)
from sqlalchemy import cast as sql_cast
from sqlalchemy.engine import CursorResult
from sqlalchemy.engine.base import Engine
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
from sqlalchemy.orm import aliased, joinedload, lazyload
from sqlalchemy.orm.attributes import InstrumentedAttribute, flag_modified
from sqlalchemy.orm.exc import StaleDataError
from sqlalchemy.orm.session import Session
from sqlalchemy.sql import visitors
from sqlalchemy.sql.elements import BindParameter, ClauseElement
from sqlalchemy.sql.operators import asc_op, desc_op
from sqlalchemy.util.concurrency import await_only

from pyrit.analytics.scenario_statistics import (
    ScenarioAttempt,
    ScenarioPlanLookup,
    resolve_execution_unit,
)
from pyrit.common import print_deprecation_message
from pyrit.common.async_compatibility import legacy_sync_override, run_legacy_sync_async
from pyrit.common.pagination import DecodedKeysetCursor
from pyrit.common.task_utils import gather_with_cleanup_async
from pyrit.exceptions.memory_exception import MemoryDataException
from pyrit.memory._finding_decomposition import (
    FindingHierarchyError,
    delete_subtree_async,
    get_subtree_levels_async,
    lock_finding_tree_async,
    reject_path_step_async,
    require_parent_async,
    validate_move_async,
    validate_path_steps_async,
)
from pyrit.memory._scenario_history_aggregation import ScenarioHistoryCounts, count_scenario_history
from pyrit.memory._seed_decomposition import (
    DecompositionIdentity,
    DecompositionUnit,
    apply_decomposition_identity,
    assign_decomposition_identity,
    canonicalize_decomposition,
    fresh_decomposition_identities,
    split_decomposition_units,
)
from pyrit.memory.analytics_sql import (
    JsonArrayItems,
    JsonArrayJoin,
    JsonArrayValue,
    JsonContainer,
    JsonIsArray,
    JsonScalar,
    UnicodeLower,
    UuidHex,
    text_match,
    validate_text_search,
)

if TYPE_CHECKING:
    from pyrit.memory.dataset_lifecycle import DatasetCleanupResult
    from pyrit.memory.dataset_mutation import DatasetEditingSnapshot, DatasetMutationResult
    from pyrit.memory.dataset_upload_lease import DatasetUploadLease
    from pyrit.memory.memory_embedding import MemoryEmbedding

from pyrit.memory.memory_models import (
    _LEGACY_UNSUPPORTED_ATTACK_IDENTIFIER_KEY,
    LEGACY_PYRIT_VERSION,
    PLAN_FOR_EACH_DATASET,
    AgentConversationEntry,
    AgentPendingCallEntry,
    AtomicAttackIdentifierEntry,
    AttackIdentifierEntry,
    AttackResultEntry,
    AttackTechniqueIdentifierEntry,
    Base,
    ComponentIdentifierEntry,
    ConversationEntry,
    ConverterIdentifierEntry,
    CustomUUID,
    EmbeddingDataEntry,
    FindingEntry,
    FindingEvidenceEntry,
    ObservationEntry,
    ObservationMessagePieceEntry,
    ObservationSourceIdentifierEntry,
    OperationEntry,
    PromptConverterIdentifierEntry,
    PromptGenerationEntry,
    PromptMemoryEntry,
    ScenarioIdentifierEntry,
    ScenarioPlanSeedGroupEntry,
    ScenarioResultEntry,
    ScenarioStartRequestEntry,
    ScorableContentEntry,
    ScoreEntry,
    ScoreObservationEntry,
    ScorerIdentifierEntry,
    SeedEntry,
    SeedIdentifierEntry,
    TargetIdentifierEntry,
    _is_preserved_legacy_identifier,
    _linked_identifier_json,
    _stored_scorer_identifier,
)
from pyrit.memory.memory_session import MemorySession, _begin_sqlite_write, _lock_observations
from pyrit.memory.storage import (
    DataTypeSerializer,
    StorageIO,
    data_serializer_factory,
    set_seed_sha256_async,
)
from pyrit.models import (
    DATASET_NAME_RELEASING_STATUSES,
    DEFAULT_FINDING_FIELDS,
    MEDIA_PATH_DATA_TYPES,
    AdversarialPrompts,
    AtomicAttackIdentifier,
    AttackIdentifier,
    AttackOutcome,
    AttackResult,
    AttackResultMetadata,
    AttackResultSelection,
    AttackSeedGroup,
    AttackTechniqueIdentifier,
    ComponentIdentifier,
    ContentEntryScorable,
    ContentScorable,
    Conversation,
    ConversationRetry,
    ConversationRetryReason,
    ConversationStats,
    ConversationType,
    ConverterIdentifier,
    CoPyRITAgentConversation,
    DecompositionPath,
    Finding,
    FindingCreate,
    FindingEvidence,
    IdentifierFilter,
    IdentifierType,
    Message,
    MessagePiece,
    MessageScorable,
    Observation,
    Operation,
    OperationActivity,
    OperationUsage,
    PromptDataType,
    PromptGenerationRecord,
    PromptGenerationStatus,
    RequestTraceContext,
    ResolvedFindingEvidence,
    RetryEvent,
    ScenarioAttackResultDelta,
    ScenarioIdentifier,
    ScenarioProgressCounts,
    ScenarioProgressScore,
    ScenarioResult,
    ScenarioRunState,
    Score,
    ScorerIdentifier,
    ScoreStatus,
    Seed,
    SeedDataset,
    SeedDatasetGroupProfile,
    SeedDatasetSummary,
    SeedGroup,
    SeedIdentifier,
    SeedObjective,
    SeedOrigin,
    SeedPrompt,
    SeedRecord,
    SeedType,
    SeedUnion,
    TargetIdentifier,
    flatten_to_message_pieces,
    group_conversation_message_pieces_by_sequence,
    group_message_pieces_into_conversations,
    sort_message_pieces,
)
from pyrit.models.agent_approval import CoPyRITPendingCall
from pyrit.models.operation import operation_name_key
from pyrit.models.results.attack_result import (
    ATTRIBUTION_FIELDS,
    ATTRIBUTION_VALUE_MAX_LENGTH,
    normalize_legacy_attack_attribution,
)
from pyrit.models.seeds.seed_dataset_summary import INLINE_MEDIA_DATA_TYPES

if TYPE_CHECKING:
    from sqlalchemy.sql import SQLColumnExpression
    from sqlalchemy.sql.elements import ColumnElement

logger = logging.getLogger(__name__)

# Callers that don't pass the active fields' severity order get PyRIT 1.2's, which the default fields keep.
_DEFAULT_SEVERITY_ORDER: tuple[str, ...] = tuple(DEFAULT_FINDING_FIELDS.severity_order)

# Upper bound on the terms in one JSON "match any" condition. SQL Server allows 2100 bound parameters per
# statement and each term uses two; SQLite rejects expression trees deeper than 1000 levels.
_MAX_JSON_MATCH_BATCH = 500


@dataclass(frozen=True)
class PreparedSeedBatch:
    """A storage-ready seed snapshot created by memory, before database writes."""

    _seeds: tuple[Seed[Any], ...]

    @property
    def seeds(self) -> list[Seed[Any]]:
        """Independent copies of the prepared seeds for candidate validation."""
        return [seed.model_copy(deep=True) for seed in self._seeds]


def _order_by_attribute_keys(order_by: Any) -> "list[tuple[str, bool]]":
    """
    Extract ``(attribute name, ascending)`` pairs from a plain column ``order_by`` clause.

    Batched queries merge rows that came back from separate statements, so the
    caller's ordering has to be re-applied in Python across the merged rows.
    Only plain ascending or descending single columns are supported, which is
    every ordering the batched call sites use.

    Returns:
        list[tuple[str, bool]]: One ``(attribute name, ascending)`` pair per order key.

    Raises:
        ValueError: If the clause is not made of plain ascending or descending columns.
    """
    expressions = order_by if isinstance(order_by, (list, tuple)) else [order_by]
    keys: list[tuple[str, bool]] = []
    for expression in expressions:
        inner = getattr(expression, "element", expression)
        name = getattr(inner, "key", None) or getattr(inner, "name", None)
        modifier = getattr(expression, "modifier", None)
        if name is None or modifier not in (None, asc_op, desc_op):
            raise ValueError("Cannot merge a batched query whose order_by clause has no plain columns.")
        keys.append((name, modifier is not desc_op))
    return keys


def _deprecate_message_labels(*, method: str) -> None:
    """
    Warn that message-level label filtering is going away.

    Labels live on attack results, so callers should pick conversations from those results.

    Args:
        method (str): The memory method that received ``labels``.
    """
    print_deprecation_message(
        old_item=f"MemoryInterface.{method}(labels=...)",
        new_item=(
            "MemoryInterface.get_attack_results_async(labels=...), then fetch messages for each result's "
            "conversation_id, get_active_conversation_ids() or get_all_conversation_ids()"
        ),
        removed_in="1.4.0",
    )


class AttackStateConflictError(ValueError):
    """An atomic attack write no longer matches the state read by its caller."""


class OperationInUseError(ValueError):
    """An Operation still has findings or activity attributed to it by ID, so it cannot be deleted."""

    def __init__(self, *, operation_id: uuid.UUID, usage: OperationUsage) -> None:
        """Keep the usage so callers can say what still refers to the Operation."""
        super().__init__(f"Operation '{operation_id}' is in use and cannot be deleted.")
        self.usage = usage


Model = TypeVar("Model")
IdentifierModel = TypeVar("IdentifierModel", bound=ComponentIdentifier)
OperationArgs = ParamSpec("OperationArgs")
OperationResult = TypeVar("OperationResult")


def _normalize_attribution_filter_values(*, field: str, raw: str | Sequence[object]) -> tuple[str, ...]:
    """
    Validate and snapshot one dedicated attribution filter.

    Returns:
        tuple[str, ...]: The validated immutable filter values.

    Raises:
        ValueError: If any value is not a string or exceeds the column limit.
    """
    values = (raw,) if isinstance(raw, str) else tuple(raw)
    validated: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise ValueError(f"{field} values must be strings")
        validated.append(value)
    if any(len(value) > ATTRIBUTION_VALUE_MAX_LENGTH for value in validated):
        raise ValueError(f"{field} values must be at most {ATTRIBUTION_VALUE_MAX_LENGTH} characters")
    return tuple(validated)


def _activity_operation_name(entry: AttackResultEntry | ScenarioResultEntry) -> str | None:
    """
    Read the deprecated Operation name stored on activity.

    TODO(PyRIT 1.4): Remove this helper with Operation name attribution.

    Returns:
        str | None: The attack's dedicated name, else the ``operation`` label, else None.
    """
    name = (entry.labels or {}).get("operation")
    if isinstance(entry, AttackResultEntry):
        name = entry.operation or name
    return name


def _check_operation_name_change(*, existing: AttackResultEntry | ScenarioResultEntry, incoming: str | None) -> None:
    """
    Allow changing the Operation name only on activity without an Operation ID, as before IDs existed.

    TODO(PyRIT 1.4): Remove this helper with Operation name attribution.

    Raises:
        ValueError: If the name of activity attributed by Operation ID changes.
    """
    if incoming == _activity_operation_name(existing):
        return
    if existing.operation_id is not None:
        raise ValueError("Operation attribution is immutable")
    print_deprecation_message(
        old_item="Changing the Operation name of saved activity", new_item="operation_id", removed_in="1.4.0"
    )


def _operation_ids(items: Sequence[object]) -> set[uuid.UUID]:
    """
    Collect the Operation IDs that attacks or scenario runs refer to, ignoring anything else.

    Returns:
        set[uuid.UUID]: The referenced Operation IDs.
    """
    return {
        item.operation_id
        for item in items
        if isinstance(item, (AttackResult, AttackResultEntry, ScenarioResultEntry)) and item.operation_id is not None
    }


def _prompt_generation_filters(
    *,
    generation_id: uuid.UUID,
    expected_statuses: Collection[PromptGenerationStatus],
    expected_execution_id: uuid.UUID | None,
) -> "list[ColumnElement[bool]]":
    """
    Match a generation that is still in an expected status and, optionally, owned by a run attempt.

    Returns:
        list[ColumnElement[bool]]: Conditions for a compare-and-set statement.
    """
    filters = [
        PromptGenerationEntry.id == generation_id,
        PromptGenerationEntry.status.in_([status.value for status in expected_statuses]),
    ]
    if expected_execution_id is not None:
        filters.append(PromptGenerationEntry.execution_id == expected_execution_id)
    return filters


def _raise_dataset_name_taken(dataset_name: str) -> NoReturn:
    """
    Reject a dataset name that the shared create-only name rule reports as taken.

    Raises:
        DatasetNameConflictError: Always.
    """
    from pyrit.memory.dataset_lifecycle import DatasetNameConflictError

    raise DatasetNameConflictError(f"A dataset or generation named '{dataset_name}' already exists.")


@dataclass(frozen=True, slots=True, kw_only=True)
class _PreparedScorableContent:
    """A loose-content value prepared for durable database persistence."""

    source: ContentScorable
    stored: ContentScorable
    value_sha256: str


class AttackResultKeysetCursor(NamedTuple):
    """
    Keyset (seek) anchor identifying the last attack result on a page.

    Captures the recency ordering tuple — the row ``timestamp`` (the attack's last-updated
    time; see ``AttackResultEntry.timestamp``) and the unique ``attack_result_id`` — so the
    next page can seek to rows strictly after this one under the ``timestamp DESC, id DESC``
    ordering. Unlike a numeric offset — which shifts every later row when a row is inserted or
    deleted between page loads — a keyset anchor stays pinned to its row, so inserts and
    deletions elsewhere no longer skip or duplicate results at the page boundary.
    """

    timestamp: datetime
    attack_result_id: str

    @classmethod
    def from_attack_result(cls, result: AttackResult) -> "AttackResultKeysetCursor":
        """
        Build the keyset anchor for ``result`` (typically the last row of a page).

        Returns:
            AttackResultKeysetCursor: Anchor capturing the result's recency sort key.
        """
        return cls(
            timestamp=result.timestamp,
            attack_result_id=result.attack_result_id,
        )


class ScenarioHistoryKeysetCursor(NamedTuple):
    """Descending keyset anchor for scenario history."""

    timestamp: datetime
    scenario_result_id: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ScenarioHistoryRunRecord:
    """Lightweight persisted scenario header for one history row."""

    scenario_result_id: str
    scenario_name: str
    scenario_version: int
    pyrit_version: str
    scenario_identifier: dict[str, Any]
    objective_target_identifier: dict[str, Any]
    status: str
    labels: dict[str, str]
    created_at: datetime
    completed_at: datetime | None
    error_message: str | None
    error_type: str | None
    scenario_registry_name: str | None
    plan_atomic_groups: str | list[dict[str, Any]] | None
    plan_seed_id_map: str | list[dict[str, str]] | None
    started_at: datetime | None = None
    operation_id: uuid.UUID | None = None
    objective_scorer_identifier: dict[str, Any] | None = None
    dataset_preparation: str | dict[str, Any] | None = None
    dataset_preparation_present: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class ScenarioHistoryAggregate:
    """
    Attempt metrics for one scenario run.

    Counters are computed over logical work units — every persisted attempt is first
    resolved to the planned unit it belongs to, so retried and errored attempts never
    inflate unit counts. Attempt rows are read once per history page and resolved against
    each run's plan in Python; a separate projection returns only distinct technique names.
    """

    scenario_result_id: str
    unit_count: int
    completed_units: int
    successful_units: int
    error_attempts: int
    total_retries: int
    latest_attempt_timestamp: datetime | None
    atomic_attack_names: tuple[str, ...]
    # True when some attempt is identified only by its atomic identifier's seeds. SQL can't derive the logical seed
    # group from those, so callers should count the run with pyrit.analytics.compute_scenario_statistics instead.
    needs_sdk_statistics: bool = False

    target_facing_attempts: int
    target_facing_error_attempts: int
    target_facing_retries: int

    orchestration_attempts: int
    orchestration_error_attempts: int
    orchestration_retries: int

    unknown_role_attempts: int
    unknown_role_error_attempts: int
    unknown_role_retries: int

    outcome_successes: int = 0
    outcome_failures: int = 0
    outcome_errors: int = 0
    outcome_undetermined: int = 0

    raw_total_errors: int = 0
    raw_total_retries: int = 0
    raw_retrying_attacks_count: int = 0

    group_counts: dict[str, ScenarioProgressCounts] = field(default_factory=dict)

    @classmethod
    def empty(cls, *, scenario_result_id: str) -> Self:
        """
        Build the zero-valued aggregate for a run with no persisted attempts.

        Returns:
            ScenarioHistoryAggregate: Aggregate with all counters set to zero.
        """
        return cls(
            scenario_result_id=scenario_result_id,
            unit_count=0,
            completed_units=0,
            successful_units=0,
            error_attempts=0,
            total_retries=0,
            latest_attempt_timestamp=None,
            atomic_attack_names=(),
            target_facing_attempts=0,
            target_facing_error_attempts=0,
            target_facing_retries=0,
            orchestration_attempts=0,
            orchestration_error_attempts=0,
            orchestration_retries=0,
            unknown_role_attempts=0,
            unknown_role_error_attempts=0,
            unknown_role_retries=0,
            outcome_successes=0,
            outcome_failures=0,
            outcome_errors=0,
            outcome_undetermined=0,
            raw_total_errors=0,
            raw_total_retries=0,
            raw_retrying_attacks_count=0,
            group_counts={},
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ScenarioRunStateRecord:
    """Lightweight persisted ID/state projection used for startup reconciliation."""

    scenario_result_id: str
    state: ScenarioRunState


@dataclass(frozen=True, slots=True, kw_only=True)
class ScenarioStartRequestRecord:
    """A client's scenario start request: its caller, its request's hash, and the run it started once confirmed."""

    caller_principal: str | None
    request_sha256: str
    scenario_result_id: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class ScenarioAttemptSeedSummary:
    """
    Lightweight projection of attempt seed and outcome fields for scenario recount.

    Contains only the scalar fields required to resolve logical execution units and
    aggregate attempt counts during legacy recount. Never loads prompt entries, score
    records, retry events, or large conversation payloads.
    """

    attack_result_id: str
    objective: str
    objective_sha256: str | None
    atomic_attack_identifier: AtomicAttackIdentifier | None
    outcome: AttackOutcome
    timestamp: datetime
    total_retries: int
    attribution_data: dict[str, Any]
    has_retries: bool = False
    child_attack_result_ids: tuple[str, ...] = ()

    def to_scenario_attempt(self, *, plan_lookup: ScenarioPlanLookup) -> ScenarioAttempt:
        """
        Resolve this attempt to its execution unit against a run plan.

        Args:
            plan_lookup (ScenarioPlanLookup): The run's plan, or an empty lookup for legacy runs.

        Returns:
            ScenarioAttempt: The attempt with its execution unit.
        """
        atomic_attack_name = str(self.attribution_data.get("parent_collection") or "")
        eval_hash = self.attribution_data.get("parent_eval_hash")
        seed_group_id = self.attribution_data.get("seed_group_id")
        typed_identifier = (
            AtomicAttackIdentifier.from_component_identifier(self.atomic_attack_identifier)
            if isinstance(self.atomic_attack_identifier, ComponentIdentifier)
            else None
        )
        result_metadata = AttackResultMetadata.from_metadata(metadata=self.attribution_data)
        return ScenarioAttempt(
            unit=resolve_execution_unit(
                atomic_attack_name=atomic_attack_name,
                technique_eval_hash=str(eval_hash) if eval_hash is not None else None,
                attributed_seed_group_id=str(seed_group_id) if seed_group_id else None,
                atomic_attack_identifier=typed_identifier,
                objective=self.objective,
                objective_sha256=self.objective_sha256,
                plan_lookup=plan_lookup,
            ),
            atomic_attack_name=atomic_attack_name,
            outcome=self.outcome,
            timestamp=self.timestamp,
            attempt_id=self.attack_result_id,
            total_retries=self.total_retries,
            result_role=result_metadata.result_role,
            attempt_index=result_metadata.attempt_index,
            child_attack_result_ids=self.child_attack_result_ids,
        )


class MessagePieceKeysetCursor(NamedTuple):
    """Ascending saved-message order, including pieces within the same turn."""

    sequence: int
    timestamp: datetime
    message_piece_id: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ConversationMessagePage:
    """A bounded page of canonical saved messages, possibly splitting a multimodal turn."""

    messages: tuple[Message, ...]
    next_cursor: MessagePieceKeysetCursor | None
    partial_message_sequences: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class AttackConversationRecord:
    """A saved main or related conversation reference, without presentation labels."""

    conversation_id: str
    conversation_type: ConversationType | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class AttackConversationPage:
    """Bounded conversation references and the revision of their stored ordering."""

    main_conversation_id: str
    conversations: tuple[AttackConversationRecord, ...]
    total_count: int
    timestamp: datetime
    reference_revision: str
    objective_score_id: str | None = None

    @classmethod
    def from_references(
        cls,
        *,
        main_conversation_id: str,
        pruned_conversation_ids: Sequence[str],
        timestamp: datetime,
        offset: int = 0,
        limit: int = 50,
        conversation_id: str | None = None,
        objective_score_id: str | None = None,
    ) -> Self:
        """
        Page main and pruned references in stored order: main first, then pruned in their recorded order.

        The revision fingerprints the full ordering, so continuation cursors detect reference changes.

        Returns:
            AttackConversationPage: The selected or paged references and their ordering revision.
        """
        references: dict[str, AttackConversationRecord] = {}
        if main_conversation_id:
            references[main_conversation_id] = AttackConversationRecord(conversation_id=main_conversation_id)
        for identifier in pruned_conversation_ids:
            if identifier:
                references.setdefault(
                    identifier,
                    AttackConversationRecord(conversation_id=identifier, conversation_type=ConversationType.PRUNED),
                )
        ordered = tuple(references.values())
        revision = hashlib.sha256(
            json.dumps(
                [
                    (
                        reference.conversation_id,
                        reference.conversation_type.value if reference.conversation_type is not None else None,
                    )
                    for reference in ordered
                ]
            ).encode("utf-8")
        ).hexdigest()
        if conversation_id is not None:
            ordered = tuple(reference for reference in ordered if reference.conversation_id == conversation_id)
        return cls(
            main_conversation_id=main_conversation_id,
            conversations=ordered[offset : offset + limit],
            total_count=len(ordered),
            timestamp=timestamp,
            reference_revision=revision,
            objective_score_id=objective_score_id,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _AttackResultQuery:
    """
    Immutable filters and pagination settings for an attack-result query.

    Sequence and mapping inputs are defensively copied into immutable containers so a
    query cannot change while its database conditions are being assembled or executed.
    """

    _SEQUENCE_FIELDS: ClassVar[tuple[str, ...]] = (
        "attack_result_ids",
        "objective_sha256",
        "attack_classes",
        "atomic_attack_eval_hashes",
        "converter_classes",
        "targeted_harm_categories",
        "identifier_filters",
        "operation_ids",
    )

    attack_result_ids: Sequence[str] | None = None
    conversation_id: str | None = None
    objective: str | None = None
    objective_pattern: str | None = None
    objective_sha256: Sequence[str] | None = None
    outcome: str | None = None
    attack_classes: Sequence[str] | None = None
    atomic_attack_eval_hashes: Sequence[str] | None = None
    converter_classes: Sequence[str] | None = None
    converter_classes_match: Literal["all", "any"] = "all"
    has_converters: bool | None = None
    include_scenario_attacks: bool = True
    labels: Mapping[str, str | Sequence[str]] | None = None
    operator: str | Sequence[str] | None = None
    operation: str | Sequence[str] | None = None
    operation_ids: Sequence[uuid.UUID] | None = None
    targeted_harm_categories: Sequence[str] | None = None
    identifier_filters: Sequence[IdentifierFilter] | None = None
    scenario_result_id: str | None = None
    result_selection: AttackResultSelection = AttackResultSelection.LATEST_PER_CONVERSATION
    min_turns: int | None = None
    max_turns: int | None = None
    limit: int | None = None
    after: AttackResultKeysetCursor | None = None

    def __post_init__(self) -> None:
        """
        Snapshot mutable inputs and normalize legacy attribution aliases.

        TODO(PyRIT 1.4): Remove attribution handling in ``labels``.

        Raises:
            ValueError: If result selection is invalid, or attribution aliases conflict
                or exceed their maximum length.
        """
        object.__setattr__(self, "result_selection", AttackResultSelection(self.result_selection))
        validate_text_search(value=self.objective, pattern=self.objective_pattern)
        for field_name in self._SEQUENCE_FIELDS:
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, tuple(value))

        for field_name in ATTRIBUTION_FIELDS:
            values = getattr(self, field_name)
            if values is not None:
                object.__setattr__(
                    self,
                    field_name,
                    _normalize_attribution_filter_values(field=field_name, raw=values),
                )

        if self.labels is not None:
            labels = {key: value if isinstance(value, str) else tuple(value) for key, value in self.labels.items()}
            for field_name in ATTRIBUTION_FIELDS:
                if field_name not in labels:
                    continue
                legacy_values = _normalize_attribution_filter_values(
                    field=f"labels.{field_name}",
                    raw=labels.pop(field_name),
                )
                dedicated_values = getattr(self, field_name)
                if dedicated_values is not None and set(dedicated_values) != set(legacy_values):
                    raise ValueError(f"{field_name} conflicts with legacy labels.{field_name}")
                print_deprecation_message(
                    old_item=f"_AttackResultQuery.labels['{field_name}']",
                    new_item=f"_AttackResultQuery.{field_name}",
                    removed_in="1.4.0",
                )
                object.__setattr__(self, field_name, legacy_values)
            object.__setattr__(self, "labels", MappingProxyType(labels) if labels else None)


class MemoryInterface(abc.ABC):
    """
    Abstract interface for conversation memory storage systems.

    This interface defines the contract for storing and retrieving chat messages
    and conversation history. Implementations can use different storage backends
    such as files, databases, or cloud storage services.

    Text substring filters are case-insensitive and literal. Pattern companions
    accept full LIKE patterns: '%' and '_' are wildcards, '/' escapes the next
    character, and brackets, '*' and backslashes are literal. Patterns are not
    automatically wrapped in '%'. A dangling escape or a literal/pattern conflict
    raises ValueError. Existing exact filters and ordinary empty-query behavior
    remain unchanged; an explicit empty pattern matches empty text.
    """

    # Maximum number of bind variables per SQL statement.
    # Conservative default based on SQLite's limit of 999. Subclasses can override
    # for backends with higher limits (e.g., Azure SQL supports 2100).
    _MAX_BIND_VARS: int = 500

    # The most datasets one seed-group page reads, on every backend. Its statements bind each name once plus about
    # 430 more for filters of 100 values each, so they stay within SQL Server's 2,100 parameters.
    _MAX_SEED_SEARCH_DATASETS: int = 1_500

    # Evidence resolved per batch: each batch's ID lists stay within SQL Server's 2100-parameter limit.
    _RESOLVED_EVIDENCE_BATCH_SIZE: int = 500

    # Label keys are interpolated into backend-specific JSON path expressions
    # (e.g. ``$.key``) in the per-backend label-filter helpers. We restrict keys
    # to a conservative allowlist so a crafted key cannot break out of the JSON
    # path literal and inject SQL. Values are always passed as bound parameters
    # and do not need this restriction.
    _LABEL_KEY_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_.\-]+$")

    # How long a turn or an approved call holds its conversation unless the worker running it renews the lease, which
    # it does well before then. A lost worker's lease expires, so the conversation can soon take a new turn or
    # decision, and its approved call reads as unknown and is never retried.
    COPYRIT_AGENT_LEASE: ClassVar[timedelta] = timedelta(seconds=60)

    memory_embedding: "MemoryEmbedding | None" = None
    results_storage_io: StorageIO | None = None
    results_path: str | None = None
    engine: Engine | None = None

    @staticmethod
    def _uid() -> str:
        """Return a short unique suffix for bind-param deduplication."""
        return uuid.uuid4().hex[:8]

    def __init__(self, embedding_model: Any | None = None) -> None:
        """
        Initialize the MemoryInterface.

        Args:
            embedding_model: If set, this includes embeddings in the memory entries
                which are extremely useful for comparing chat messages and similarities,
                but also includes overhead.
        """
        self.memory_embedding = embedding_model
        self._operation_session: ContextVar[Session | None] = ContextVar("memory_operation_session", default=None)
        self._pending_embeddings: ContextVar[Mapping[uuid.UUID, EmbeddingDataEntry]] = ContextVar(
            "memory_pending_embeddings", default=MappingProxyType({})
        )
        self._async_engines: dict[asyncio.AbstractEventLoop, AsyncEngine] = {}
        self._dataset_upload_leases: dict[uuid.UUID, DatasetUploadLease] = {}
        self._initialized = False
        self._initialization_lock = threading.Lock()
        self._init_storage_io()

        # Ensure cleanup at process exit
        self.cleanup()

    def _create_async_engine(self) -> AsyncEngine:
        """
        Create an engine owned by the current event loop.

        Raises:
            NotImplementedError: If a legacy backend has no native async driver.
        """
        raise NotImplementedError("Implement _create_async_engine to support native async sessions.")

    def _get_async_engine(self) -> AsyncEngine:
        loop = asyncio.get_running_loop()
        engine = self._async_engines.get(loop)
        if engine is None:
            engine = self._create_async_engine()
            self._async_engines[loop] = engine
        return engine

    async def get_session_async(self) -> AsyncSession:
        """
        Create an independent async session.

        The caller must close the session with an async context manager.

        Returns:
            AsyncSession: A session owned by the current event loop.

        Raises:
            NotImplementedError: If a custom sync session hook has not been migrated.
        """
        if self._uses_legacy_session_override():
            raise NotImplementedError("Override get_session_async when customizing the legacy get_session hook.")
        return AsyncSession(
            bind=self._get_async_engine(),
            sync_session_class=MemorySession,
            info={"dataset_storage_io": self.results_storage_io},
        )

    def _uses_legacy_session_override(self) -> bool:
        return (
            type(self).get_session is not MemoryInterface.get_session
            and type(self).get_session_async is MemoryInterface.get_session_async
        )

    def get_session(self) -> Session:
        """
        Use ``get_session_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Session: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_session",
            new_item="MemoryInterface.get_session_async",
            removed_in="1.4.0",
        )
        return self._get_sync_session()

    def _get_session(self) -> Session:
        """
        Select the operation's adapted session or a legacy sync session.

        Returns:
            Session: The session for this operation.
        """
        session = self._operation_session.get()
        if session is not None:
            return session
        if type(self).get_session is not MemoryInterface.get_session:
            return self.get_session()
        return self._get_sync_session()

    async def _run_database_operation_async(
        self,
        database_operation: Callable[OperationArgs, OperationResult],
        *args: OperationArgs.args,
        **kwargs: OperationArgs.kwargs,
    ) -> OperationResult:
        """
        Run shared ORM code through the async driver's adapted session.

        Returns:
            OperationResult: The database operation result.
        """
        if (
            type(self)._create_async_engine is MemoryInterface._create_async_engine  # type: ignore[ty:redundant-condition-strict]
            or self._uses_legacy_session_override()
            or self._uses_legacy_memory_override()
        ):
            print_deprecation_message(
                old_item=f"{type(self).__name__} synchronous backend",
                new_item=f"{type(self).__name__} native async session implementation",
                removed_in="1.4.0",
            )
            return await run_legacy_sync_async(database_operation, *args, **kwargs)

        def execute(session: Session) -> OperationResult:
            token = self._operation_session.set(session)
            try:
                return database_operation(*args, **kwargs)
            finally:
                self._operation_session.reset(token)

        async with await self.get_session_async() as session:
            return await session.run_sync(execute)

    async def initialize_async(self) -> None:
        """
        Initialize the schema once without blocking the caller's event loop.

        Raises:
            RuntimeError: If initialization is already in progress.
        """
        if not self._initialization_lock.acquire(blocking=False):
            raise RuntimeError("Memory initialization is already in progress.")
        try:
            if self._initialized:
                return
            await run_legacy_sync_async(self._initialize_schema)
            self._initialized = True
        except BaseException:
            await self.dispose_engine_async()
            raise
        finally:
            self._initialization_lock.release()

    async def add_operation_async(self, operation: Operation) -> Operation:
        """
        Save an operation. Names are unique, ignoring case and surrounding whitespace.

        Returns:
            Operation: The saved operation, or the existing one when the name is taken.

        Raises:
            IntegrityError: If the insert fails for a reason other than a taken name.
        """
        entry = OperationEntry(operation)
        try:
            async with await self.get_session_async() as session, session.begin():
                session.add(entry)
                await session.flush()
                return entry.get_operation()
        except IntegrityError:
            existing = await self.get_operations_async(name=operation.name)
            if not existing:
                raise
            return existing[0]

    async def get_operations_async(
        self,
        *,
        operation_ids: Sequence[uuid.UUID] | None = None,
        name: str | None = None,
    ) -> list[Operation]:
        """
        Read operations ordered by name, optionally matching IDs or a name regardless of case and spacing.

        Returns:
            list[Operation]: The matching operations.
        """
        statement = select(OperationEntry).order_by(OperationEntry.name_key)
        if operation_ids is not None:
            statement = statement.where(OperationEntry.id.in_(operation_ids))
        if name is not None:
            statement = statement.where(OperationEntry.name_key == operation_name_key(name))
        async with await self.get_session_async() as session:
            return [entry.get_operation() for entry in (await session.scalars(statement)).all()]

    async def require_operation_async(self, *, operation_id: uuid.UUID) -> Operation:
        """
        Read a saved Operation by ID without creating or resolving a name.

        Returns:
            Operation: The saved record.

        Raises:
            LookupError: If the Operation does not exist.
        """
        operations = await self.get_operations_async(operation_ids=[operation_id])
        if not operations:
            raise LookupError(f"Operation {operation_id} not found")
        return operations[0]

    async def update_operation_async(
        self, *, operation_id: uuid.UUID, name: str | None = None, description: str | None = None
    ) -> Operation:
        """
        Rename an operation or replace its description. Omitted fields are unchanged and the last save wins.

        Names stay unique, ignoring case and surrounding whitespace, so a rename that only changes case is allowed.

        Returns:
            Operation: The updated operation, or the other operation that already has the name, unchanged.

        Raises:
            LookupError: If the Operation does not exist.
            IntegrityError: If the update fails for a reason other than a taken name.
        """
        changes = {key: value for key, value in {"name": name, "description": description}.items() if value is not None}
        try:
            async with await self.get_session_async() as session, session.begin():
                entry = await session.get(OperationEntry, operation_id)
                if entry is None:
                    raise LookupError(f"Operation {operation_id} not found")
                updated = Operation.model_validate(entry.get_operation().model_dump() | changes)
                entry.name, entry.name_key = updated.name, operation_name_key(updated.name)
                entry.description = updated.description
                await session.flush()
                return entry.get_operation()
        except StaleDataError as exc:
            # A concurrent delete landed between the read and the update.
            raise LookupError(f"Operation {operation_id} not found") from exc
        except IntegrityError:
            existing = await self.get_operations_async(name=name) if name is not None else []
            if not existing:
                raise
            return existing[0]

    async def get_operation_usage_async(self, *, operation_id: uuid.UUID) -> OperationUsage:
        """
        Count the findings, attacks, and scenario runs that refer to an Operation by ID, in one indexed query.

        Returns:
            OperationUsage: The counts, which are all zero for an unknown ID.
        """
        counts = [
            select(func.count())
            .select_from(table)
            .where(table.operation_id == operation_id)
            .scalar_subquery()
            .label(field)
            for field, table in (
                ("findings", FindingEntry),
                ("attacks", AttackResultEntry),
                ("scenario_runs", ScenarioResultEntry),
            )
        ]
        async with await self.get_session_async() as session:
            return OperationUsage.model_validate(dict((await session.execute(select(*counts))).one()._mapping))

    async def get_operation_activity_async(self) -> dict[uuid.UUID, OperationActivity]:
        """
        Summarize the attacks and scenario runs of every operation that has any.

        Returns:
            dict[uuid.UUID, OperationActivity]: Activity by operation ID.
        """
        from pyrit.memory._operation_activity import _OperationActivityQueries

        return await _OperationActivityQueries(memory=self).get_activity_async()

    async def delete_operation_async(self, *, operation_id: uuid.UUID) -> None:
        """
        Permanently remove an Operation that no findings, attacks, or scenario runs refer to by ID.

        Activity attributed only by a deprecated Operation name does not prevent deletion and is unchanged.

        Raises:
            LookupError: If the Operation does not exist.
            OperationInUseError: If findings, attacks, or scenario runs refer to the Operation by ID.
            RuntimeError: If the database does not return a cursor result.
        """
        # SQLite does not enforce foreign keys, so the delete statement itself checks for references.
        unreferenced = [
            ~select(table.operation_id).where(table.operation_id == operation_id).exists()
            for table in (FindingEntry, AttackResultEntry, ScenarioResultEntry)
        ]
        try:
            async with await self.get_session_async() as session, session.begin():
                result = await session.execute(
                    delete(OperationEntry)
                    .where(OperationEntry.id == operation_id, *unreferenced)
                    .execution_options(synchronize_session=False)
                )
                if not isinstance(result, CursorResult):
                    raise RuntimeError("Operation deletion did not return a database cursor result.")
                if result.rowcount > 0:
                    return
                if await session.get(OperationEntry, operation_id) is None:
                    raise LookupError(f"Operation {operation_id} not found")
        except IntegrityError as exc:
            # SQL Server's foreign keys reject the delete when a reference commits while it runs.
            usage = await self.get_operation_usage_async(operation_id=operation_id)
            raise OperationInUseError(operation_id=operation_id, usage=usage) from exc
        usage = await self.get_operation_usage_async(operation_id=operation_id)
        raise OperationInUseError(operation_id=operation_id, usage=usage)

    async def add_prompt_generations_async(self, *, generations: Sequence[PromptGenerationRecord]) -> None:
        """
        Save new prompt generations together, holding each one's dataset name.

        Each generation is checked after the ones before it are written, so the database's own name
        comparison also rejects two members of one batch that it treats as the same name.

        Args:
            generations (Sequence[PromptGenerationRecord]): The generations to save.

        Raises:
            DatasetNameConflictError: If a dataset name is used by stored seeds, a staging upload, another
                unfinished generation, or an earlier member of the batch. Nothing is saved.
        """
        from pyrit.memory.dataset_lifecycle import is_dataset_name_taken_async, lock_dataset_lifecycle

        entries = [PromptGenerationEntry(generation) for generation in generations]
        async with await self.get_session_async() as session:
            await session.run_sync(lock_dataset_lifecycle)
            for generation, entry in zip(generations, entries, strict=True):
                if generation.status not in DATASET_NAME_RELEASING_STATUSES and await is_dataset_name_taken_async(
                    session, dataset_name=generation.dataset_name
                ):
                    await session.rollback()
                    _raise_dataset_name_taken(generation.dataset_name)
                session.add(entry)
                await session.flush()
            await session.commit()

    async def get_prompt_generations_async(self) -> list[PromptGenerationRecord]:
        """
        Read every prompt generation, newest first.

        Generations created at the same time, such as the members of one batch, keep their batch order:
        by batch position, first member first, and then by ID.

        Returns:
            list[PromptGenerationRecord]: The generations.
        """
        statement = select(PromptGenerationEntry).order_by(
            PromptGenerationEntry.created_at.desc(), PromptGenerationEntry.group_index, PromptGenerationEntry.id
        )
        async with await self.get_session_async() as session:
            return [entry.get_prompt_generation() for entry in (await session.scalars(statement)).all()]

    async def get_newest_completed_prompt_generations_async(
        self, *, dataset_names: Collection[str]
    ) -> dict[str, PromptGenerationRecord]:
        """
        Read the most recently completed prompt generation of each named dataset, without checkpoints or summaries.

        A dataset's stored seeds come from the generation that completed last, which isn't always the one
        created last: a cancelled generation can be retried after a newer one completed. A completed
        generation's request and targets are enough to run it again; leaving out the checkpoints, which can
        be large, keeps the read small.

        Args:
            dataset_names (Collection[str]): The dataset names.

        Returns:
            dict[str, PromptGenerationRecord]: The generation of each name that has a completed one, keyed by
                dataset name. Every field is read except ``checkpoint`` and ``summary``, which are None.
        """
        names = list(dict.fromkeys(dataset_names))
        generations: dict[str, PromptGenerationRecord] = {}
        async with await self.get_session_async() as session:
            for start in range(0, len(names), self._MAX_BIND_VARS):
                statement = self._newest_completed_prompt_generations_statement(
                    dataset_names=names[start : start + self._MAX_BIND_VARS]
                )
                for row in (await session.execute(statement)).all():
                    generation = PromptGenerationRecord.model_validate(
                        {**row._asdict(), "status": PromptGenerationStatus.COMPLETED}
                    )
                    generations[generation.dataset_name] = generation
        return generations

    @staticmethod
    def _newest_completed_prompt_generations_statement(*, dataset_names: Sequence[str]) -> Select[*tuple[Any, ...]]:
        entry = PromptGenerationEntry
        ranked = (
            select(
                entry.id.label("id"),
                func.row_number()
                .over(partition_by=entry.dataset_name, order_by=(entry.completed_at.desc(), entry.id))
                .label("rank"),
            )
            .where(entry.status == PromptGenerationStatus.COMPLETED.value, entry.dataset_name.in_(dataset_names))
            .subquery()
        )
        return (
            select(
                entry.id,
                entry.generator,
                entry.dataset_name,
                entry.execution_id,
                entry.request,
                entry.targets,
                entry.pause_for_review,
                entry.review_completed,
                entry.group_id,
                entry.group_label,
                entry.group_index,
                entry.progress,
                entry.error,
                entry.created_by,
                entry.created_at,
                entry.updated_at,
                entry.started_at,
                entry.completed_at,
            )
            .join(ranked, ranked.c.id == entry.id)
            .where(ranked.c.rank == 1)
        )

    async def get_prompt_generation_async(self, *, generation_id: uuid.UUID) -> PromptGenerationRecord | None:
        """
        Read one prompt generation.

        Args:
            generation_id (uuid.UUID): The generation to read.

        Returns:
            PromptGenerationRecord | None: The generation, or None if it doesn't exist.
        """
        async with await self.get_session_async() as session:
            entry = await session.get(PromptGenerationEntry, generation_id)
            return entry.get_prompt_generation() if entry is not None else None

    async def is_dataset_name_available_async(self, *, dataset_name: str) -> bool:
        """
        Report whether a new dataset can use a name, without reserving it.

        A name is taken when stored seeds use it, a staging upload reserved it, or an unfinished prompt
        generation holds it. Uploads and generations enforce the same rule when they reserve a name.

        Args:
            dataset_name (str): The name to check.

        Returns:
            bool: True if no stored dataset, staging upload, or unfinished generation uses the name.
        """
        from pyrit.memory.dataset_lifecycle import is_dataset_name_taken_async

        async with await self.get_session_async() as session:
            return not await is_dataset_name_taken_async(session, dataset_name=dataset_name)

    async def try_update_prompt_generation_async(
        self,
        *,
        generation: PromptGenerationRecord,
        expected_statuses: Collection[PromptGenerationStatus],
        expected_execution_id: uuid.UUID | None = None,
        fields: Collection[str],
        reserve_dataset_name: bool = False,
    ) -> bool:
        """
        Update a stored generation only while it is in one of ``expected_statuses``.

        The compare and the write are one UPDATE, so a generation that another task or process moved
        on is never overwritten.

        Args:
            generation (PromptGenerationRecord): The new state of the generation.
            expected_statuses (Collection[PromptGenerationStatus]): Statuses the stored generation may be in.
            expected_execution_id (uuid.UUID | None): When set, the run attempt that must still own the
                generation.
            fields (Collection[str]): The record fields to write. Other fields keep their stored values, so a
                write built from an older read can't revert a concurrent change to them.
            reserve_dataset_name (bool): Whether to recheck, under the dataset lifecycle lock, that no
                stored dataset, staging upload, or other generation took the name. Use it when a
                generation that released its name is queued again.

        Returns:
            bool: True if the generation was updated, False if it is missing or moved on.

        Raises:
            ValueError: If ``expected_statuses`` or ``fields`` is empty, or a field can't be changed.
            DatasetNameConflictError: If ``reserve_dataset_name`` is set and the name is taken. Nothing changes.
            RuntimeError: If the database does not return a cursor result.
        """
        from pyrit.memory.dataset_lifecycle import is_dataset_name_taken_async, lock_dataset_lifecycle

        if not expected_statuses:
            raise ValueError("expected_statuses must not be empty")
        if not fields:
            raise ValueError("fields must not be empty")
        values = PromptGenerationEntry.column_values(generation)
        unknown = sorted(set(fields) - set(values))
        if unknown:
            raise ValueError(f"Prompt generation fields {unknown} can't be changed.")
        values = {field: values[field] for field in fields}
        statement = (
            update(PromptGenerationEntry)
            .where(
                *_prompt_generation_filters(
                    generation_id=generation.id,
                    expected_statuses=expected_statuses,
                    expected_execution_id=expected_execution_id,
                )
            )
            .values(values)
            .execution_options(synchronize_session=False)
        )
        async with await self.get_session_async() as session:
            if reserve_dataset_name:
                await session.run_sync(lock_dataset_lifecycle)
            result = await session.execute(statement)
            if not isinstance(result, CursorResult):
                raise RuntimeError("Prompt generation update did not return a database cursor result.")
            if (
                result.rowcount
                and reserve_dataset_name
                and await is_dataset_name_taken_async(
                    session, dataset_name=generation.dataset_name, exclude_generation_id=generation.id
                )
            ):
                await session.rollback()
                _raise_dataset_name_taken(generation.dataset_name)
            await session.commit()
        return bool(result.rowcount)

    async def commit_prompt_generation_dataset_async(
        self,
        *,
        generation: PromptGenerationRecord,
        expected_execution_id: uuid.UUID,
        dataset: SeedDataset,
        added_by: str,
    ) -> bool:
        """
        Create a generation's dataset and record its completion in one transaction.

        The dataset is created only: seeds are inserted as they are, never deduplicated or added to
        an existing dataset. A generation therefore never has a saved dataset with an unfinished record.

        Args:
            generation (PromptGenerationRecord): The completed generation to store.
            expected_execution_id (uuid.UUID): The run attempt that must still own the running generation.
            dataset (SeedDataset): The dataset to create, named ``generation.dataset_name``.
            added_by (str): Who the seeds are attributed to.

        Returns:
            bool: True if the dataset and the generation were saved, False if the generation is missing,
                isn't running, or another run attempt owns it. Nothing is saved then.

        Raises:
            ValueError: If the dataset is empty or a seed belongs to another dataset.
            DatasetNameConflictError: If stored seeds, a staging upload, or another generation use the
                dataset name. Nothing is saved.
            RuntimeError: If the database does not return a cursor result.
        """
        from pyrit.memory.dataset_lifecycle import is_dataset_name_taken_async, lock_dataset_lifecycle

        seeds = (await self.prepare_seed_batch_async(seeds=dataset.seeds, added_by=added_by)).seeds
        if not seeds or any(seed.dataset_name != generation.dataset_name or not seed.value_sha256 for seed in seeds):
            raise ValueError(
                "A generated dataset needs storage-ready seeds that all belong to the generation's dataset."
            )
        filters = _prompt_generation_filters(
            generation_id=generation.id,
            expected_statuses=[PromptGenerationStatus.RUNNING],
            expected_execution_id=expected_execution_id,
        )
        completion = (
            update(PromptGenerationEntry)
            .where(*filters)
            .values(PromptGenerationEntry.column_values(generation))
            .execution_options(synchronize_session=False)
        )
        async with await self.get_session_async() as session:
            await session.run_sync(lock_dataset_lifecycle)
            # The conditional update holds the generation row until commit, so a cancel can't land in between.
            result = await session.execute(completion)
            if not isinstance(result, CursorResult):
                raise RuntimeError("Prompt generation completion did not return a database cursor result.")
            if not result.rowcount:
                await session.rollback()
                return False
            if await is_dataset_name_taken_async(
                session, dataset_name=generation.dataset_name, exclude_generation_id=generation.id
            ):
                await session.rollback()
                _raise_dataset_name_taken(generation.dataset_name)
            session.add_all(SeedEntry(entry=seed) for seed in seeds)
            await session.commit()
        return True

    async def delete_prompt_generation_async(
        self, *, generation_id: uuid.UUID, expected_statuses: Collection[PromptGenerationStatus]
    ) -> bool:
        """
        Delete a generation only while it is in one of ``expected_statuses``. Its dataset is kept.

        Args:
            generation_id (uuid.UUID): The generation to delete.
            expected_statuses (Collection[PromptGenerationStatus]): Statuses the generation may be in.

        Returns:
            bool: True if the generation was deleted, False if it is missing or in another status.

        Raises:
            ValueError: If ``expected_statuses`` is empty.
            RuntimeError: If the database does not return a cursor result.
        """
        if not expected_statuses:
            raise ValueError("expected_statuses must not be empty")
        statement = (
            delete(PromptGenerationEntry)
            .where(
                *_prompt_generation_filters(
                    generation_id=generation_id, expected_statuses=expected_statuses, expected_execution_id=None
                )
            )
            .execution_options(synchronize_session=False)
        )
        async with await self.get_session_async() as session, session.begin():
            result = await session.execute(statement)
            if not isinstance(result, CursorResult):
                raise RuntimeError("Prompt generation deletion did not return a database cursor result.")
            return bool(result.rowcount)

    async def resolve_operation_id_async(
        self, *, operation_id: uuid.UUID | str | None, operation_name: str | None = None
    ) -> uuid.UUID | None:
        """
        Return the saved Operation for an ID or a deprecated Operation name, without creating one.

        An ID takes precedence over a name. Names match regardless of case and surrounding whitespace.
        Until 1.4.0, a name that matches no saved Operation is kept as a plain name rather than rejected.

        TODO(PyRIT 1.4): Remove ``operation_name`` with Operation name attribution.

        Returns:
            uuid.UUID | None: The saved Operation's ID, or None when no ID is given and no saved Operation
                has the name.

        Raises:
            ValueError: If the ID is malformed.
            LookupError: If the ID does not belong to a saved Operation.
        """
        if operation_name is not None:
            print_deprecation_message(
                old_item="Attributing activity by Operation name", new_item="operation_id", removed_in="1.4.0"
            )
        if operation_id is not None:
            normalized = operation_id if isinstance(operation_id, uuid.UUID) else uuid.UUID(str(operation_id))
            return (await self.require_operation_async(operation_id=normalized)).id
        if operation_name is None:
            return None
        operations = await self.get_operations_async(name=operation_name)
        return operations[0].id if operations else None

    async def add_finding_async(self, *, finding: Finding, evidence: FindingEvidence | None = None) -> Finding:
        """
        Save a finding, and optionally its evidence, in one transaction.

        A sub-finding's parent must be in the same operation. A new finding has no sub-findings yet, so its paths
        are set afterwards with ``replace_finding_paths_async``.

        Returns:
            Finding: The saved finding, or the finding already saved with this ID.

        Raises:
            LookupError: If the finding's Operation does not exist.
            FindingHierarchyError: If the finding has paths, or its parent is not in its Operation.
            IntegrityError: If the insert fails for a reason other than a taken ID.
        """
        if finding.paths:
            raise FindingHierarchyError("A new finding has no sub-findings, so it cannot have paths yet.")
        entry = FindingEntry(finding)
        try:
            async with await self.get_session_async() as session, session.begin():
                if not await lock_finding_tree_async(session, operation_id=finding.operation_id):
                    raise LookupError(f"Operation {finding.operation_id} not found")
                if finding.parent_finding_id is not None:
                    await require_parent_async(
                        session, operation_id=finding.operation_id, parent_id=finding.parent_finding_id
                    )
                session.add(entry)
                await session.flush()
                if evidence is not None:
                    session.add(FindingEvidenceEntry(evidence))
                    await session.flush()
                return entry.get_finding()
        except IntegrityError as exc:
            async with await self.get_session_async() as session:
                existing = await session.get(FindingEntry, finding.id)
                if existing is not None:
                    return existing.get_finding()
                # SQL Server's foreign key rejects the insert when the Operation was deleted meanwhile.
                if await session.get(OperationEntry, finding.operation_id) is None:
                    raise LookupError(f"Operation {finding.operation_id} not found") from exc
            raise

    async def update_finding_async(
        self, *, operation_id: uuid.UUID, finding_id: uuid.UUID, request: FindingCreate, expected_version: int
    ) -> Finding:
        """
        Replace a finding's editable fields, including its parent, without changing identity, creation time, or paths.

        A finding moves to another parent, or to the top level, with its sub-findings.

        Returns:
            Finding: The updated finding.

        Raises:
            LookupError: If the finding does not belong to the operation.
            StaleDataError: If the finding has changed since the caller read it.
            FindingHierarchyError: If the finding would move while it is a step of its parent's paths, or under a
                parent that is outside the operation, the finding itself, or one of its sub-findings.
        """
        validated = FindingCreate.model_validate(request.model_dump())
        async with await self.get_session_async() as session, session.begin():
            await lock_finding_tree_async(session, operation_id=operation_id)
            entry = await self._get_finding_entry_async(
                session=session, operation_id=operation_id, finding_id=finding_id, expected_version=expected_version
            )
            if validated.parent_finding_id != entry.parent_finding_id:
                await validate_move_async(session, entry=entry, parent_id=validated.parent_finding_id)
            entry.set_fields(validated)
            entry.version += 1
            await session.flush()
            return entry.get_finding()

    async def replace_finding_paths_async(
        self, *, operation_id: uuid.UUID, finding_id: uuid.UUID, paths: Sequence[DecompositionPath]
    ) -> Finding:
        """
        Replace a finding's ordered paths, each an ordered chain of its direct sub-findings, in one transaction.

        Returns:
            Finding: The updated finding.

        Raises:
            LookupError: If the finding does not belong to the operation.
            FindingHierarchyError: If path IDs repeat, or a step is not a direct sub-finding of the finding.
        """
        validated = tuple(DecompositionPath.model_validate(path.model_dump()) for path in paths)
        async with await self.get_session_async() as session, session.begin():
            await lock_finding_tree_async(session, operation_id=operation_id)
            entry = await self._get_finding_entry_async(
                session=session, operation_id=operation_id, finding_id=finding_id
            )
            await validate_path_steps_async(session, entry=entry, paths=validated)
            entry.set_paths(validated)
            await session.flush()
            return entry.get_finding()

    async def delete_finding_async(self, *, operation_id: uuid.UUID, finding_id: uuid.UUID) -> None:
        """
        Permanently remove a finding within its operation, with all of its sub-findings, their paths, and evidence.

        Raises:
            LookupError: If the finding does not belong to the operation.
            FindingHierarchyError: If the finding is a step of its parent's paths.
        """
        async with await self.get_session_async() as session, session.begin():
            await lock_finding_tree_async(session, operation_id=operation_id)
            entry = await self._get_finding_entry_async(
                session=session, operation_id=operation_id, finding_id=finding_id
            )
            if entry.parent_finding_id is not None:
                await reject_path_step_async(
                    session, finding_id=finding_id, parent_id=entry.parent_finding_id, change="deleted"
                )
            levels = await get_subtree_levels_async(session, operation_id=operation_id, root_ids=[finding_id])
            await delete_subtree_async(session, levels=levels)

    @staticmethod
    async def _get_finding_entry_async(
        *, session: AsyncSession, operation_id: uuid.UUID, finding_id: uuid.UUID, expected_version: int | None = None
    ) -> FindingEntry:
        """
        Read a finding's row only within its owning operation.

        Returns:
            FindingEntry: The row.

        Raises:
            LookupError: If the finding does not belong to the operation.
            StaleDataError: If the version differs from the one the caller reviewed.
        """
        entry = await session.scalar(
            select(FindingEntry).where(FindingEntry.id == finding_id, FindingEntry.operation_id == operation_id)
        )
        if entry is None:
            raise LookupError(f"Finding '{finding_id}' not found in operation '{operation_id}'.")
        if expected_version is not None and entry.version != expected_version:
            raise StaleDataError(
                f"Finding {finding_id} is at version {entry.version}, not the expected {expected_version}."
            )
        return entry

    async def get_findings_async(
        self,
        *,
        operation_id: uuid.UUID | None = None,
        limit: int = 20,
        offset: int = 0,
        title_query: str | None = None,
        severity_order: Sequence[str] = _DEFAULT_SEVERITY_ORDER,
        title_pattern: str | None = None,
        parent_finding_id: uuid.UUID | None = None,
        top_level_only: bool = False,
    ) -> list[Finding]:
        """
        Read one page of findings in ``severity_order``, then newest first.

        Without a parent or top-level filter, every finding is listed, including sub-findings. A parent's direct
        sub-findings are listed oldest first instead, the order a decomposition is usually written in.

        Args:
            operation_id (uuid.UUID | None): The operation whose findings to read. Defaults to None, which reads
                findings from every operation.
            limit (int): Maximum number of findings to return. Defaults to 20.
            offset (int): Number of findings to skip. Defaults to 0.
            title_query (str | None): Case-insensitive text the title must contain. Wildcard characters match
                literally. Defaults to None.
            severity_order (Sequence[str]): Severity keys from highest to lowest. Stored values that aren't listed
                sort after them. Defaults to the default finding fields' order, as in PyRIT 1.2. An empty order
                sorts newest first.
            title_pattern (str | None): Full LIKE pattern instead of title_query. Defaults to None.
            parent_finding_id (uuid.UUID | None): Only the direct sub-findings of this finding, oldest first.
                Defaults to None.
            top_level_only (bool): Only findings without a parent. Defaults to False.

        Returns:
            list[Finding]: The findings on the page.

        Raises:
            ValueError: If the page bounds or pattern are invalid, both title filters are supplied, or both a parent
                and the top level are requested.
        """
        if limit < 1 or offset < 0:
            raise ValueError("Finding limit must be positive and offset must be nonnegative.")
        validate_text_search(value=title_query, pattern=title_pattern)
        if top_level_only and parent_finding_id is not None:
            raise ValueError("Filter findings by a parent or by the top level, not both.")
        statement = select(FindingEntry)
        if operation_id is not None:
            statement = statement.where(FindingEntry.operation_id == operation_id)
        if parent_finding_id is not None:
            statement = statement.where(FindingEntry.parent_finding_id == parent_finding_id)
        if top_level_only:
            statement = statement.where(FindingEntry.parent_finding_id.is_(None))
        if title_query or title_pattern is not None:
            statement = statement.where(
                text_match(
                    column=FindingEntry.title,
                    value=title_query,
                    pattern=title_pattern,
                    casefold=title_pattern is None,
                )
            )
        order = self._sub_finding_order() if parent_finding_id is not None else self._finding_order(severity_order)
        statement = statement.order_by(*order).limit(limit).offset(offset)
        async with await self.get_session_async() as session:
            return [entry.get_finding() for entry in (await session.scalars(statement)).all()]

    async def get_finding_subtrees_async(
        self,
        *,
        operation_id: uuid.UUID,
        finding_ids: Sequence[uuid.UUID],
        severity_order: Sequence[str] = _DEFAULT_SEVERITY_ORDER,
    ) -> list[Finding]:
        """
        Read findings of one operation together with all of their sub-findings, at any depth.

        Membership, parents, and paths come from one transaction that holds the operation's finding lock,
        which every finding change takes, so a concurrent change lands wholly before or after this read and
        every path step is in the result.

        IDs that are not in the operation are omitted.

        Args:
            operation_id (uuid.UUID): The operation whose findings to read.
            finding_ids (Sequence[uuid.UUID]): The findings whose subtrees to read.
            severity_order (Sequence[str]): Severity keys from highest to lowest, as for
                ``get_findings_async``. Defaults to the default finding fields' order.

        Returns:
            list[Finding]: Each finding once, in the same order as ``get_findings_async``.
        """
        if not finding_ids:
            return []
        async with await self.get_session_async() as session, session.begin():
            if not await lock_finding_tree_async(session, operation_id=operation_id):
                return []
            levels = await get_subtree_levels_async(session, operation_id=operation_id, root_ids=finding_ids)
            return await self._read_findings_by_ids_async(
                session=session,
                operation_id=operation_id,
                finding_ids=[finding_id for level in levels for finding_id in level],
                severity_order=severity_order,
            )

    async def get_finding_child_counts_async(self, *, finding_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, int]:
        """
        Count the direct sub-findings of several findings.

        Returns:
            dict[uuid.UUID, int]: Counts for findings that have sub-findings.
        """
        unique_ids = list(dict.fromkeys(finding_ids))
        counts: dict[uuid.UUID, int] = {}
        async with await self.get_session_async() as session:
            for start in range(0, len(unique_ids), self._MAX_BIND_VARS):
                statement = (
                    select(FindingEntry.parent_finding_id, func.count())
                    .where(FindingEntry.parent_finding_id.in_(unique_ids[start : start + self._MAX_BIND_VARS]))
                    .group_by(FindingEntry.parent_finding_id)
                )
                rows = (await session.execute(statement)).all()
                counts.update({parent_id: count for parent_id, count in rows if parent_id is not None})
        return counts

    async def get_findings_by_ids_async(
        self,
        *,
        operation_id: uuid.UUID,
        finding_ids: Sequence[uuid.UUID],
        severity_order: Sequence[str] = _DEFAULT_SEVERITY_ORDER,
    ) -> list[Finding]:
        """
        Read selected findings of one operation in ``severity_order``, then newest first.

        IDs that are not in the operation are omitted.

        Args:
            operation_id (uuid.UUID): The operation whose findings to read.
            finding_ids (Sequence[uuid.UUID]): The findings to read.
            severity_order (Sequence[str]): Severity keys from highest to lowest, as for
                ``get_findings_async``. Defaults to the default finding fields' order.

        Returns:
            list[Finding]: The selected findings, in the same order as ``get_findings_async``.
        """
        if not finding_ids:
            return []
        async with await self.get_session_async() as session:
            return await self._read_findings_by_ids_async(
                session=session, operation_id=operation_id, finding_ids=finding_ids, severity_order=severity_order
            )

    async def _read_findings_by_ids_async(
        self,
        *,
        session: AsyncSession,
        operation_id: uuid.UUID,
        finding_ids: Sequence[uuid.UUID],
        severity_order: Sequence[str] = _DEFAULT_SEVERITY_ORDER,
    ) -> list[Finding]:
        """
        Read selected findings of one operation within the caller's session, in dashboard order.

        Returns:
            list[Finding]: The selected findings that are in the operation.
        """
        requested = set(finding_ids)
        # The operation filter takes one of the statement's binds.
        chunk_size = max(1, self._MAX_BIND_VARS - 1)
        ordered_ids = await session.scalars(
            select(FindingEntry.id)
            .where(FindingEntry.operation_id == operation_id)
            .order_by(*self._finding_order(severity_order))
        )
        selected_ids = [finding_id for finding_id in ordered_ids if finding_id in requested]
        findings: dict[uuid.UUID, Finding] = {}
        for start in range(0, len(selected_ids), chunk_size):
            statement = select(FindingEntry).where(
                FindingEntry.id.in_(selected_ids[start : start + chunk_size]),
                FindingEntry.operation_id == operation_id,
            )
            findings.update({entry.id: entry.get_finding() for entry in await session.scalars(statement)})
        return [findings[finding_id] for finding_id in selected_ids if finding_id in findings]

    async def get_finding_async(self, *, operation_id: uuid.UUID, finding_id: uuid.UUID) -> Finding | None:
        """
        Read a finding only within its owning operation.

        Returns:
            Finding | None: The matching finding, if present.
        """
        async with await self.get_session_async() as session:
            entry = await session.scalar(
                select(FindingEntry).where(FindingEntry.id == finding_id, FindingEntry.operation_id == operation_id)
            )
            return entry.get_finding() if entry else None

    async def add_finding_evidence_async(
        self, *, evidence: FindingEvidence, operation_id: uuid.UUID | None = None, expected_version: int | None = None
    ) -> FindingEvidence:
        """
        Link a saved attack result to a finding, if the finding still exists.

        With an operation, check the finding under the same lock as edits before inserting.
        Without one, insert before checking existence so a concurrent delete can't leave an orphan.

        Returns:
            FindingEvidence: The saved evidence, or the existing link for the same finding and attack result.

        Raises:
            LookupError: If the finding does not exist.
            ValueError: If a version is supplied without its operation.
            StaleDataError: If the finding changed since it was reviewed.
            IntegrityError: If the insert fails for a reason other than a duplicate link.
        """
        if expected_version is not None and operation_id is None:
            raise ValueError("An expected finding version requires its operation ID.")
        entry = FindingEvidenceEntry(evidence)
        try:
            async with await self.get_session_async() as session, session.begin():
                if operation_id is not None:
                    await lock_finding_tree_async(session, operation_id=operation_id)
                    await self._get_finding_entry_async(
                        session=session,
                        operation_id=operation_id,
                        finding_id=evidence.finding_id,
                        expected_version=expected_version,
                    )
                session.add(entry)
                await session.flush()
                if (
                    operation_id is None
                    and await session.scalar(select(FindingEntry.id).where(FindingEntry.id == evidence.finding_id))
                    is None
                ):
                    raise LookupError(f"Finding '{evidence.finding_id}' not found.")
                return entry.get_evidence()
        except IntegrityError as exc:
            async with await self.get_session_async() as session:
                if await session.scalar(select(FindingEntry.id).where(FindingEntry.id == evidence.finding_id)) is None:
                    raise LookupError(f"Finding '{evidence.finding_id}' not found.") from exc
            existing = await self.get_finding_evidence_by_source_async(
                finding_id=evidence.finding_id, attack_result_id=evidence.attack_result_id
            )
            if existing is None:
                raise
            return existing

    async def get_finding_evidence_async(
        self, *, finding_id: uuid.UUID, limit: int, offset: int
    ) -> list[FindingEvidence]:
        """
        Read one page of a finding's evidence, most recently linked first.

        Returns:
            list[FindingEvidence]: The evidence on the page.

        Raises:
            ValueError: If the page bounds are invalid.
        """
        if limit < 1 or offset < 0:
            raise ValueError("Evidence limit must be positive and offset must be nonnegative.")
        statement = (
            select(FindingEvidenceEntry)
            .where(FindingEvidenceEntry.finding_id == finding_id)
            .order_by(FindingEvidenceEntry.attached_at.desc(), FindingEvidenceEntry.id.desc())
            .limit(limit)
            .offset(offset)
        )
        async with await self.get_session_async() as session:
            return [entry.get_evidence() for entry in (await session.scalars(statement)).all()]

    async def get_finding_evidence_for_findings_async(
        self, *, finding_ids: Sequence[uuid.UUID]
    ) -> dict[uuid.UUID, list[FindingEvidence]]:
        """
        Read all evidence of several findings, most recently linked first.

        Returns:
            dict[uuid.UUID, list[FindingEvidence]]: Evidence for findings that have evidence.
        """
        if not finding_ids:
            return {}
        unique_ids = list(dict.fromkeys(finding_ids))
        evidence: dict[uuid.UUID, list[FindingEvidence]] = {}
        async with await self.get_session_async() as session:
            for start in range(0, len(unique_ids), self._MAX_BIND_VARS):
                statement = (
                    select(FindingEvidenceEntry)
                    .where(FindingEvidenceEntry.finding_id.in_(unique_ids[start : start + self._MAX_BIND_VARS]))
                    .order_by(
                        FindingEvidenceEntry.finding_id,
                        FindingEvidenceEntry.attached_at.desc(),
                        FindingEvidenceEntry.id.desc(),
                    )
                )
                for entry in await session.scalars(statement):
                    evidence.setdefault(entry.finding_id, []).append(entry.get_evidence())
        return evidence

    async def get_resolved_finding_evidence_async(
        self, *, evidence: Sequence[FindingEvidence]
    ) -> list[ResolvedFindingEvidence]:
        """
        Read each evidence link's attack, with its current outcome, score, and the conversation holding that score.

        Links whose attack result is gone are kept and marked unavailable.

        Args:
            evidence (Sequence[FindingEvidence]): The evidence to resolve.

        Returns:
            list[ResolvedFindingEvidence]: The evidence in input order.
        """
        resolved: list[ResolvedFindingEvidence] = []
        for start in range(0, len(evidence), self._RESOLVED_EVIDENCE_BATCH_SIZE):
            batch = evidence[start : start + self._RESOLVED_EVIDENCE_BATCH_SIZE]
            resolved.extend(await self._resolve_finding_evidence_batch_async(evidence=batch))
        return resolved

    async def _resolve_finding_evidence_batch_async(
        self, *, evidence: Sequence[FindingEvidence]
    ) -> list[ResolvedFindingEvidence]:
        attacks = await self.get_attack_results_async(
            attack_result_ids=list({str(item.attack_result_id) for item in evidence}),
            result_selection=AttackResultSelection.ALL_RESULTS,
        )
        owners = {attack.attack_result_id: attack for attack in attacks}
        linked_ids = {attack.operation_id for attack in attacks if attack.operation_id is not None}
        operation_names = (
            {saved.id: saved.name for saved in await self.get_operations_async(operation_ids=list(linked_ids))}
            if linked_ids
            else {}
        )
        conversations = await self._get_score_conversations_async(attacks=attacks)
        stats = await self.get_conversation_stats_async(conversation_ids=list(set(conversations.values())))
        resolved = []
        for item in evidence:
            owner = owners.get(str(item.attack_result_id))
            if owner is None:
                resolved.append(ResolvedFindingEvidence(evidence=item, available=False))
                continue
            conversation_id = conversations[owner.attack_result_id]
            resolved.append(
                ResolvedFindingEvidence(
                    evidence=item,
                    available=conversation_id in stats and stats[conversation_id].message_count > 0,
                    scenario_result_id=uuid.UUID(owner.attribution_parent_id) if owner.attribution_parent_id else None,
                    source_operation_id=owner.operation_id,
                    source_operation_name=(
                        operation_names.get(owner.operation_id) if owner.operation_id else owner.operation
                    ),
                    objective=owner.objective,
                    outcome=owner.outcome,
                    score=owner.last_score,
                    conversation_id=conversation_id,
                )
            )
        return resolved

    async def _get_score_conversations_async(self, *, attacks: Sequence[AttackResult]) -> dict[str, str]:
        """
        Find the conversation holding each attack's score, so the score shown and the transcript opened agree.

        Returns:
            dict[str, str]: By attack result ID, the active conversation holding its score, otherwise its main one.
        """
        piece_ids = [
            str(attack.last_score.message_piece_id)
            for attack in attacks
            if attack.last_score is not None and attack.last_score.message_piece_id is not None
        ]
        pieces = await self.get_message_pieces_async(prompt_ids=piece_ids) if piece_ids else []
        scored_in: dict[str, str] = {str(piece.id): str(piece.conversation_id) for piece in pieces}
        conversations: dict[str, str] = {}
        for attack in attacks:
            score = attack.last_score
            scored = scored_in.get(str(score.message_piece_id)) if score is not None else None
            active = attack.get_active_conversation_ids()
            conversations[attack.attack_result_id] = (
                scored if scored is not None and scored in active else attack.conversation_id
            )
        return conversations

    async def get_finding_evidence_by_source_async(
        self, *, finding_id: uuid.UUID, attack_result_id: uuid.UUID
    ) -> FindingEvidence | None:
        """
        Read the evidence linking a finding to a saved attack result.

        Returns:
            FindingEvidence | None: The evidence, if linked.
        """
        async with await self.get_session_async() as session:
            entry = await session.scalar(
                select(FindingEvidenceEntry).where(
                    FindingEvidenceEntry.finding_id == finding_id,
                    FindingEvidenceEntry.attack_result_id == attack_result_id,
                )
            )
            return entry.get_evidence() if entry else None

    async def get_findings_for_attack_result_async(
        self, *, attack_result_id: uuid.UUID, severity_order: Sequence[str] = _DEFAULT_SEVERITY_ORDER
    ) -> list[tuple[Finding, FindingEvidence]]:
        """
        Read every finding that links an attack result as evidence, in ``severity_order``, then newest first.

        Args:
            attack_result_id (uuid.UUID): The attack result the findings link as evidence.
            severity_order (Sequence[str]): Severity keys from highest to lowest, as for
                ``get_findings_async``. Defaults to the default finding fields' order.

        Returns:
            list[tuple[Finding, FindingEvidence]]: Each linked finding with the evidence that links it.
        """
        statement = (
            select(FindingEntry, FindingEvidenceEntry)
            .join(FindingEvidenceEntry, FindingEvidenceEntry.finding_id == FindingEntry.id)
            .where(FindingEvidenceEntry.attack_result_id == attack_result_id)
            .order_by(*self._finding_order(severity_order))
        )
        async with await self.get_session_async() as session:
            rows = (await session.execute(statement)).all()
            return [(finding.get_finding(), evidence.get_evidence()) for finding, evidence in rows]

    async def delete_finding_evidence_async(self, *, finding_id: uuid.UUID, evidence_id: uuid.UUID) -> None:
        """
        Unlink evidence from a finding. The attack result is kept.

        Raises:
            LookupError: If the evidence does not belong to the finding.
            RuntimeError: If the database does not return a cursor result.
        """
        async with await self.get_session_async() as session, session.begin():
            result = await session.execute(
                delete(FindingEvidenceEntry).where(
                    FindingEvidenceEntry.finding_id == finding_id, FindingEvidenceEntry.id == evidence_id
                )
            )
            if not isinstance(result, CursorResult):
                raise RuntimeError("Evidence deletion did not return a database cursor result.")
            if result.rowcount == 0:
                raise LookupError(f"Evidence '{evidence_id}' not found in finding '{finding_id}'.")

    async def get_finding_evidence_counts_async(self, *, finding_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, int]:
        """
        Count evidence for several findings in one query.

        Returns:
            dict[uuid.UUID, int]: Counts for findings that have evidence.
        """
        if not finding_ids:
            return {}
        statement = (
            select(FindingEvidenceEntry.finding_id, func.count())
            .where(FindingEvidenceEntry.finding_id.in_(finding_ids))
            .group_by(FindingEvidenceEntry.finding_id)
        )
        async with await self.get_session_async() as session:
            return dict((await session.execute(statement)).all())

    async def get_finding_severity_counts_async(self) -> dict[uuid.UUID, dict[str, int]]:
        """
        Count every operation's findings by severity in one query.

        Returns:
            dict[uuid.UUID, dict[str, int]]: Counts for operations with findings.
        """
        statement = select(FindingEntry.operation_id, FindingEntry.severity, func.count()).group_by(
            FindingEntry.operation_id, FindingEntry.severity
        )
        counts: dict[uuid.UUID, dict[str, int]] = {}
        async with await self.get_session_async() as session:
            for operation_id, severity, count in (await session.execute(statement)).all():
                counts.setdefault(operation_id, {})[severity] = count
        return counts

    @staticmethod
    def _finding_order(severity_order: Sequence[str]) -> "tuple[ColumnElement[Any], ...]":
        newest_first = (FindingEntry.created_at.desc(), FindingEntry.id.desc())
        if not severity_order:
            # case() with no branches compiles to SQL that both dialects reject.
            return newest_first
        rank = case(
            {key: position for position, key in enumerate(severity_order)},
            value=FindingEntry.severity,
            else_=len(severity_order),
        )
        return rank, *newest_first

    @staticmethod
    def _sub_finding_order() -> "tuple[ColumnElement[Any], ...]":
        # A decomposition is usually written step by step, so a parent's sub-findings read oldest first.
        return FindingEntry.created_at.asc(), FindingEntry.id.asc()

    async def add_copyrit_agent_conversation_async(
        self,
        *,
        conversation: CoPyRITAgentConversation,
        first_message: Message,
        turn_id: uuid.UUID | None = None,
    ) -> None:
        """
        Save the header, conversation registration, first question, and any embeddings in one transaction.

        Args:
            conversation (CoPyRITAgentConversation): The new conversation's header.
            first_message (Message): The operator's first message, saved at sequence zero.
            turn_id (uuid.UUID | None): The turn answering the first message, which holds the conversation's lease
                until it releases it. None saves the conversation without a running turn.

        Raises:
            ValueError: If the question cannot be stored in this conversation.
        """
        first_message.validate()
        if first_message.api_role != "user" or first_message.conversation_id != str(conversation.id):
            raise ValueError("The first message must be a user message for this agent conversation.")
        pieces = first_message.message_pieces
        if all(piece.not_in_memory for piece in pieces):
            raise ValueError("The first message must have a piece to save.")
        for piece in pieces:
            piece.sequence = 0
        embeddings = await self._generate_message_embeddings_async(pieces)
        header = AgentConversationEntry(conversation)
        if turn_id is not None:
            header.turn_id = turn_id
            header.turn_expires_at = datetime.now(UTC) + self.COPYRIT_AGENT_LEASE
        async with await self.get_session_async() as session, session.begin():
            session.add(header)
            session.add(ConversationEntry(conversation=Conversation(conversation_id=str(conversation.id))))
            await session.run_sync(
                lambda sync_session: self._add_message_pieces_to_session(
                    session=sync_session, message_pieces=pieces, embeddings=embeddings
                )
            )

    async def mark_copyrit_agent_conversation_updated_async(self, *, conversation_id: uuid.UUID) -> None:
        """
        Mark a saved Co-PyRIT agent conversation updated now, as messages are added to it.

        Raises:
            LookupError: If the conversation does not exist.
        """
        async with await self.get_session_async() as session, session.begin():
            header = await session.get(AgentConversationEntry, conversation_id)
            if header is None:
                raise LookupError(f"Agent conversation {conversation_id} not found")
            header.updated_at = datetime.now(UTC)

    async def get_copyrit_agent_conversation_async(
        self, *, conversation_id: uuid.UUID | str
    ) -> CoPyRITAgentConversation | None:
        """
        Read a Co-PyRIT agent conversation's header. A non-UUID library ID cannot name an agent conversation.

        Returns:
            CoPyRITAgentConversation | None: The header, or None when the conversation does not exist.
        """
        if isinstance(conversation_id, str):
            try:
                conversation_id = uuid.UUID(conversation_id.strip())
            except ValueError:
                return None
        async with await self.get_session_async() as session:
            entry = await session.get(AgentConversationEntry, conversation_id)
            return None if entry is None else entry.get_copyrit_agent_conversation()

    async def get_copyrit_agent_conversations_async(
        self, *, operators: Sequence[str] | None = None, after: DecodedKeysetCursor | None = None, limit: int
    ) -> list[tuple[CoPyRITAgentConversation, Message | None]]:
        """
        Read a page of Co-PyRIT agent conversation headers, most recently updated first, each with its last message.

        Args:
            operators (Sequence[str] | None): Only conversations labeled with one of these operators. None or an
                empty sequence lists every conversation.
            after (DecodedKeysetCursor | None): Only conversations ordered after this ``updated_at`` and ID.
            limit (int): The most conversations to return.

        Returns:
            list[tuple[CoPyRITAgentConversation, Message | None]]: Each header with the pieces at its highest
                sequence in ``PromptMemoryEntries``.
        """
        header = AgentConversationEntry
        statement = select(header)
        if operators:
            statement = statement.where(header.operator.in_(operators))
        if after is not None:
            anchor_id = uuid.UUID(after.identifier)
            statement = statement.where(
                or_(
                    header.updated_at < after.timestamp,
                    and_(header.updated_at == after.timestamp, header.id < anchor_id),
                )
            )
        statement = statement.order_by(header.updated_at.desc(), header.id.desc()).limit(limit)
        async with await self.get_session_async() as session:
            conversations = [
                entry.get_copyrit_agent_conversation() for entry in (await session.scalars(statement)).all()
            ]
            last_messages: dict[str, Message] = {}
            if conversations:
                last = (
                    select(PromptMemoryEntry.conversation_id, func.max(PromptMemoryEntry.sequence).label("sequence"))
                    .where(
                        PromptMemoryEntry.conversation_id.in_([str(conversation.id) for conversation in conversations])
                    )
                    .group_by(PromptMemoryEntry.conversation_id)
                    .subquery()
                )
                last_pieces = select(PromptMemoryEntry).join(
                    last,
                    and_(
                        PromptMemoryEntry.conversation_id == last.c.conversation_id,
                        PromptMemoryEntry.sequence == last.c.sequence,
                    ),
                )
                pieces = sort_message_pieces(
                    message_pieces=[entry.get_message_piece() for entry in (await session.scalars(last_pieces)).all()]
                )
                last_messages = {
                    messages[-1].conversation_id: messages[-1]
                    for messages in group_message_pieces_into_conversations(pieces)
                }
        return [(conversation, last_messages.get(str(conversation.id))) for conversation in conversations]

    async def get_copyrit_agent_conversation_operators_async(self) -> list[str]:
        """
        Read the operator labels of saved Co-PyRIT agent conversations.

        Returns:
            list[str]: Each operator once, sorted.
        """
        header = AgentConversationEntry
        statement = select(header.operator).where(header.operator.is_not(None)).distinct().order_by(header.operator)
        async with await self.get_session_async() as session:
            return [operator for operator in (await session.scalars(statement)).all() if operator is not None]

    async def add_copyrit_agent_round_async(
        self, *, messages: Sequence[Message], calls_by_piece: Mapping[uuid.UUID, CoPyRITPendingCall]
    ) -> None:
        """
        Append one tool round of an agent conversation with the calls it holds for the owner, in one transaction.

        Each call is saved with its result piece's sequence. A call that revises another supersedes it, which must be
        a pending or failed call in the same conversation for the same operation.

        Args:
            messages (Sequence[Message]): The round's call message and result messages, in order.
            calls_by_piece (Mapping[uuid.UUID, CoPyRITPendingCall]): Pending calls keyed by the ID of their saved
                result piece. Their ``sequence`` is ignored.

        Raises:
            LookupError: If the conversation does not exist.
            ValueError: If the messages are invalid, a call doesn't belong to a saved result piece of this
                conversation or isn't pending, or a revised call can no longer be revised. Nothing is saved.
        """
        stored = self._messages_to_store(messages)
        pieces = flatten_to_message_pieces(stored)
        saved = {piece.id: piece for piece in pieces if not piece.not_in_memory}
        conversation_id = uuid.UUID(stored[0].conversation_id) if stored else None
        if any(
            piece_id not in saved or call.conversation_id != conversation_id or call.status != "pending"
            for piece_id, call in calls_by_piece.items()
        ):
            raise ValueError("Each call must be pending and keyed by a saved result piece of its conversation.")
        if conversation_id is None:
            return
        embeddings = await self._generate_message_embeddings_async(pieces)
        async with await self.get_session_async() as session, session.begin():
            header = await self._lock_copyrit_agent_conversation_async(session=session, conversation_id=conversation_id)
            if header is None:
                raise LookupError(f"Agent conversation {conversation_id} not found")
            last = await session.scalar(
                select(func.max(PromptMemoryEntry.sequence)).where(
                    PromptMemoryEntry.conversation_id == str(conversation_id)
                )
            )
            for sequence, message in enumerate(stored, start=0 if last is None else last + 1):
                for piece in message.message_pieces:
                    piece.sequence = sequence
            await session.run_sync(
                lambda sync_session: self._add_message_pieces_to_session(
                    session=sync_session, message_pieces=pieces, embeddings=embeddings
                )
            )
            for piece_id, call in calls_by_piece.items():
                if call.revises_proposal_id is not None:
                    await self._supersede_copyrit_agent_call_async(session=session, replacement=call)
                session.add(AgentPendingCallEntry(call.model_copy(update={"sequence": saved[piece_id].sequence})))
            header.updated_at = datetime.now(UTC)

    async def get_copyrit_agent_calls_async(self, *, conversation_id: uuid.UUID) -> list[CoPyRITPendingCall]:
        """
        Read every call an agent conversation held for its owner, decided ones included.

        Returns:
            list[CoPyRITPendingCall]: The calls in conversation order. An approved call without a recorded outcome
                whose lease has expired reads as ``unknown``.
        """
        call = AgentPendingCallEntry
        statement = (
            select(call)
            .where(call.conversation_id == conversation_id)
            .order_by(call.sequence, call.created_at, call.id)
        )
        async with await self.get_session_async() as session:
            header = await session.get(AgentConversationEntry, conversation_id)
            entries = (await session.scalars(statement)).all()
            holder = self._lease_holder(header=header, now=datetime.now(UTC))
            return [self._read_copyrit_agent_call(entry=entry, holder=holder) for entry in entries]

    async def get_copyrit_agent_call_async(
        self, *, conversation_id: uuid.UUID, call_id: uuid.UUID
    ) -> CoPyRITPendingCall | None:
        """
        Read one call an agent conversation held for its owner.

        Returns:
            CoPyRITPendingCall | None: The call as ``get_copyrit_agent_calls_async`` reads it, or None when the
                conversation has no such call.
        """
        async with await self.get_session_async() as session:
            entry = await session.get(AgentPendingCallEntry, call_id)
            if entry is None or entry.conversation_id != conversation_id:
                return None
            header = await session.get(AgentConversationEntry, conversation_id)
            return self._read_copyrit_agent_call(
                entry=entry, holder=self._lease_holder(header=header, now=datetime.now(UTC))
            )

    async def claim_copyrit_agent_call_async(
        self, *, conversation_id: uuid.UUID, call_id: uuid.UUID, decided_by: str | None, dismiss: bool
    ) -> bool:
        """
        Record the owner's decision to run or dismiss a pending or failed call, if the conversation is idle.

        Either decision clears an earlier failure's result and detail. A run holds the conversation's lease, as a turn
        does: commit its ``executing`` claim before running the operation, renew the lease with
        ``renew_copyrit_agent_lease_async`` while it runs, then record the outcome with
        ``finish_copyrit_agent_call_async``.

        Args:
            conversation_id (uuid.UUID): The agent conversation.
            call_id (uuid.UUID): The call.
            decided_by (str | None): The caller principal, which must own the conversation.
            dismiss (bool): Whether to dismiss the call instead of running it.

        Returns:
            bool: False when the caller doesn't own the conversation, the call isn't pending or failed, or a turn or
                another approved call holds the conversation's lease.
        """
        now = datetime.now(UTC)
        async with await self.get_session_async() as session, session.begin():
            header = await self._lock_copyrit_agent_conversation_async(session=session, conversation_id=conversation_id)
            if header is None or header.owner_principal != decided_by:
                return False
            if self._lease_holder(header=header, now=now) is not None:
                return False
            entry = await session.get(AgentPendingCallEntry, call_id)
            if entry is None or entry.conversation_id != conversation_id or entry.status not in ("pending", "failed"):
                return False
            entry.status = "dismissed" if dismiss else "executing"
            entry.decided_by = decided_by
            entry.decided_at = now
            entry.result = None
            entry.detail = None
            if not dismiss:
                header.turn_id = call_id
                header.turn_expires_at = now + self.COPYRIT_AGENT_LEASE
            header.updated_at = now
            return True

    async def finish_copyrit_agent_call_async(
        self,
        *,
        conversation_id: uuid.UUID,
        call_id: uuid.UUID,
        status: Literal["succeeded", "failed", "unknown"],
        result: dict[str, Any] | None,
        detail: str | None,
    ) -> bool:
        """
        Record the outcome of a call ``claim_copyrit_agent_call_async`` approved, and release its lease.

        Only a confirmed ``failed`` outcome lets the owner run the call again. An outcome recorded after the lease
        expired is still kept.

        Args:
            conversation_id (uuid.UUID): The agent conversation.
            call_id (uuid.UUID): The call.
            status (Literal["succeeded", "failed", "unknown"]): The outcome.
            result (dict[str, Any] | None): The operation's result.
            detail (str | None): What the owner needs to know about the outcome.

        Returns:
            bool: False when the call isn't executing, as when another worker recorded its outcome.

        Raises:
            ValueError: If the status isn't an outcome.
        """
        if status not in ("succeeded", "failed", "unknown"):
            raise ValueError(f"'{status}' is not a call outcome.")
        async with await self.get_session_async() as session, session.begin():
            header = await self._lock_copyrit_agent_conversation_async(session=session, conversation_id=conversation_id)
            entry = await session.get(AgentPendingCallEntry, call_id)
            if header is None or entry is None or entry.conversation_id != conversation_id:
                return False
            if entry.status != "executing":
                return False
            entry.status = status
            entry.result = result
            entry.detail = detail
            if header.turn_id == call_id:
                header.turn_id = None
                header.turn_expires_at = None
            header.updated_at = datetime.now(UTC)
            return True

    async def claim_copyrit_agent_turn_async(self, *, conversation_id: uuid.UUID, turn_id: uuid.UUID) -> bool:
        """
        Lease an existing agent conversation to a turn for ``COPYRIT_AGENT_LEASE``.

        Claiming again with the same turn renews its lease.

        Args:
            conversation_id (uuid.UUID): The agent conversation.
            turn_id (uuid.UUID): The turn.

        Returns:
            bool: False when the conversation does not exist, or another turn or an approved call holds its lease.
        """
        now = datetime.now(UTC)
        async with await self.get_session_async() as session, session.begin():
            header = await self._lock_copyrit_agent_conversation_async(session=session, conversation_id=conversation_id)
            if header is None or self._lease_holder(header=header, now=now) not in (None, turn_id):
                return False
            header.turn_id = turn_id
            header.turn_expires_at = now + self.COPYRIT_AGENT_LEASE
            return True

    async def renew_copyrit_agent_lease_async(self, *, conversation_id: uuid.UUID, holder_id: uuid.UUID) -> bool:
        """
        Extend the conversation's lease by ``COPYRIT_AGENT_LEASE`` if this turn or approved call still holds it.

        Args:
            conversation_id (uuid.UUID): The agent conversation.
            holder_id (uuid.UUID): The turn or approved call.

        Returns:
            bool: False when the lease expired or another turn or call holds it.
        """
        now = datetime.now(UTC)
        header = AgentConversationEntry
        statement = (
            update(header)
            .where(header.id == conversation_id, header.turn_id == holder_id, header.turn_expires_at > now)
            .values(turn_expires_at=now + self.COPYRIT_AGENT_LEASE)
            .execution_options(synchronize_session=False)
        )
        async with await self.get_session_async() as session, session.begin():
            renewed = await session.execute(statement)
        return cast("CursorResult[Any]", renewed).rowcount == 1

    async def release_copyrit_agent_turn_async(self, *, conversation_id: uuid.UUID, turn_id: uuid.UUID) -> None:
        """Release the conversation's turn lease if this turn still holds it."""
        header = AgentConversationEntry
        statement = (
            update(header)
            .where(header.id == conversation_id, header.turn_id == turn_id)
            .values(turn_id=None, turn_expires_at=None)
            .execution_options(synchronize_session=False)
        )
        async with await self.get_session_async() as session, session.begin():
            await session.execute(statement)

    async def get_copyrit_agent_turn_id_async(self, *, conversation_id: uuid.UUID) -> uuid.UUID | None:
        """
        Read which turn or approved call holds the conversation's lease, on any worker.

        Returns:
            uuid.UUID | None: The turn or call, or None when no unexpired lease is held.
        """
        async with await self.get_session_async() as session:
            header = await session.get(AgentConversationEntry, conversation_id)
            return self._lease_holder(header=header, now=datetime.now(UTC))

    async def reserve_scenario_start_request_async(
        self, *, request_id: uuid.UUID, caller_principal: str | None, request_sha256: str
    ) -> bool:
        """
        Reserve a client's scenario start request ID for one start.

        Args:
            request_id (uuid.UUID): The client's request ID.
            caller_principal (str | None): The caller principal the ID is bound to.
            request_sha256 (str): The hash of the request the ID is bound to.

        Returns:
            bool: False when the ID is already reserved.
        """
        entry = ScenarioStartRequestEntry(
            id=request_id,
            caller_principal=caller_principal,
            request_sha256=request_sha256,
            created_at=datetime.now(UTC),
        )
        try:
            async with await self.get_session_async() as session, session.begin():
                session.add(entry)
        except IntegrityError:
            return False
        return True

    async def get_scenario_start_request_async(self, *, request_id: uuid.UUID) -> ScenarioStartRequestRecord | None:
        """
        Read a reserved scenario start request.

        Returns:
            ScenarioStartRequestRecord | None: The request, or None when the ID isn't reserved.
        """
        async with await self.get_session_async() as session:
            entry = await session.get(ScenarioStartRequestEntry, request_id)
            if entry is None:
                return None
            return ScenarioStartRequestRecord(
                caller_principal=entry.caller_principal,
                request_sha256=entry.request_sha256,
                scenario_result_id=entry.scenario_result_id,
            )

    async def complete_scenario_start_request_async(self, *, request_id: uuid.UUID, scenario_result_id: str) -> None:
        """Record the run a reserved start request started, so a replay returns it."""
        request = ScenarioStartRequestEntry
        statement = (
            update(request)
            .where(request.id == request_id, request.scenario_result_id.is_(None))
            .values(scenario_result_id=scenario_result_id)
            .execution_options(synchronize_session=False)
        )
        async with await self.get_session_async() as session, session.begin():
            await session.execute(statement)

    async def release_scenario_start_request_async(self, *, request_id: uuid.UUID) -> None:
        """Release a reserved start request whose start was refused, so the ID can be used again."""
        request = ScenarioStartRequestEntry
        statement = delete(request).where(request.id == request_id, request.scenario_result_id.is_(None))
        async with await self.get_session_async() as session, session.begin():
            await session.execute(statement)

    async def get_scenario_result_id_by_metadata_async(self, *, key: str, value: str) -> str | None:
        """
        Find a stored scenario run by a string its start stored in its metadata.

        Args:
            key (str): The metadata key, a constant the caller owns.
            value (str): The value the run stored at that key.

        Returns:
            str | None: The run's scenario result ID, or None when no run stored the value.
        """
        statement = (
            select(ScenarioResultEntry.id)
            .where(ScenarioResultEntry.scenario_metadata[key].as_string() == value)
            .limit(1)
        )
        async with await self.get_session_async() as session:
            found = await session.scalar(statement)
        return None if found is None else str(found)

    @staticmethod
    async def _lock_copyrit_agent_conversation_async(
        *, session: AsyncSession, conversation_id: uuid.UUID
    ) -> AgentConversationEntry | None:
        # Every change to a conversation's lease or calls first updates its header, which holds the row until commit
        # on SQL Server and SQLite's writer lock, so the reads after it see all earlier changes. It must be the
        # transaction's first statement: an SQLite transaction that read first can't wait for the writer lock.
        header = AgentConversationEntry
        await session.execute(
            update(header)
            .where(header.id == conversation_id)
            .values(updated_at=header.updated_at)
            .execution_options(synchronize_session=False)
        )
        return await session.get(header, conversation_id)

    @staticmethod
    def _lease_holder(*, header: AgentConversationEntry | None, now: datetime) -> uuid.UUID | None:
        if header is None or header.turn_expires_at is None or header.turn_expires_at <= now:
            return None
        return header.turn_id

    @staticmethod
    async def _supersede_copyrit_agent_call_async(*, session: AsyncSession, replacement: CoPyRITPendingCall) -> None:
        original = await session.get(AgentPendingCallEntry, replacement.revises_proposal_id)
        if (
            original is None
            or original.conversation_id != replacement.conversation_id
            or original.operation != replacement.operation
            or original.status not in ("pending", "failed")
        ):
            raise ValueError(f"Call {replacement.revises_proposal_id} can no longer be revised.")
        original.status = "superseded"
        original.superseded_by = replacement.id

    @staticmethod
    def _read_copyrit_agent_call(*, entry: AgentPendingCallEntry, holder: uuid.UUID | None) -> CoPyRITPendingCall:
        call = entry.get_copyrit_pending_call()
        if call.status == "executing" and holder != call.id:
            return call.model_copy(update={"status": "unknown"})
        return call

    def _uses_legacy_memory_override(self) -> bool:
        return any(
            not name.startswith("_")
            and callable(method)
            and hasattr(MemoryInterface, name + "_async")
            and getattr(type(self), name) is not method
            and getattr(type(self), name + "_async") is getattr(MemoryInterface, name + "_async")
            for name, method in vars(MemoryInterface).items()
        )

    def _dispatch_memory_operation(
        self,
        name: str,
        operation: Callable[OperationArgs, OperationResult],
        *args: OperationArgs.args,
        **kwargs: OperationArgs.kwargs,
    ) -> OperationResult:
        """
        Call a nested public sync override, or the shared implementation.

        Returns:
            OperationResult: The operation result.
        """
        if self._operation_session.get() is None and getattr(type(self), name) is not getattr(MemoryInterface, name):
            override = cast("Callable[OperationArgs, OperationResult]", getattr(self, name))
            return override(*args, **kwargs)
        return operation(*args, **kwargs)

    def _initialize_schema(self) -> None:
        """Apply the schema policy; legacy backends initialize in their constructor."""
        return

    async def dispose_loop_resources_async(self) -> None:
        """Close resources before their owning event loop stops."""
        await self._release_dataset_uploads_async()
        loop = asyncio.get_running_loop()
        engine = self._async_engines.get(loop)
        if engine is not None:
            await engine.dispose()
            del self._async_engines[loop]

    async def _release_dataset_uploads_async(self) -> None:
        loop = asyncio.get_running_loop()
        for upload_id, lease in list(self._dataset_upload_leases.items()):
            if lease.loop is loop:
                await self.release_dataset_upload_async(upload_id)

    @legacy_sync_override(lambda: MemoryInterface.dispose_engine)
    async def dispose_engine_async(self) -> None:
        """
        Dispose async and legacy resources after operations have finished.

        Raises:
            RuntimeError: If another event loop still owns memory resources.
        """
        try:
            await self.dispose_loop_resources_async()
            self._discard_closed_loop_resources()
            self._check_loop_resources()
        finally:
            await run_legacy_sync_async(self._dispose_sync_engine)

    def _discard_closed_loop_resources(self) -> None:
        for loop in list(self._async_engines):
            if loop.is_closed():
                engine = self._async_engines.pop(loop)
                engine.sync_engine.dispose(close=False)
                logger.warning("Discarding memory pool owned by a closed event loop.")

    def _check_loop_resources(self) -> None:
        if self._async_engines:
            raise RuntimeError("Close memory resources on their owning event loops before disposing memory.")

    @legacy_sync_override(lambda: MemoryInterface.reset_database)
    async def reset_database_async(self) -> None:
        """Drop and rebuild the schema using the blocking-only Alembic tooling."""
        await run_legacy_sync_async(self._reset_database)

    @legacy_sync_override(lambda: MemoryInterface.print_schema)
    async def print_schema_async(self) -> None:
        """Print the schema without blocking the caller's event loop."""
        await run_legacy_sync_async(self._print_schema)

    def enable_embedding(self, embedding_model: Any | None = None) -> None:
        """
        Enable embedding functionality for the memory interface.

        Args:
            embedding_model: Optional embedding model to use. If not provided,
                attempts to create a default embedding model from environment variables.

        Raises:
            ValueError: If no embedding model is provided and required environment
                variables are not set.
        """
        from pyrit.memory.memory_embedding import default_memory_embedding_factory

        self.memory_embedding = default_memory_embedding_factory(embedding_model=embedding_model)

    def disable_embedding(self) -> None:
        """
        Disable embedding functionality for the memory interface.

        Sets the memory_embedding attribute to None, disabling any embedding operations.
        """
        self.memory_embedding = None

    def _build_identifier_filter_conditions(
        self,
        *,
        identifier_filters: Sequence[IdentifierFilter],
        identifier_column_map: dict[IdentifierType, Any],
        caller: str,
    ) -> list[Any]:
        """
        Build SQLAlchemy conditions from a sequence of IdentifierFilters.

        Args:
            identifier_filters (Sequence[IdentifierFilter]): The filters to convert to conditions.
            identifier_column_map (dict[IdentifierType, Any]): Mapping from IdentifierType to the
                JSON-backed SQLAlchemy column that should be queried for that type.
            caller (str): Name of the calling method, used in error messages.

        Returns:
            list[Any]: A list of SQLAlchemy conditions.

        Raises:
            ValueError: If a filter uses an IdentifierType not in identifier_column_map.
        """
        conditions: list[Any] = []
        for identifier_filter in identifier_filters:
            column = identifier_column_map.get(identifier_filter.identifier_type)
            if column is None:
                supported = ", ".join(t.name for t in identifier_column_map)
                raise ValueError(
                    f"{caller} does not support identifier type "
                    f"{identifier_filter.identifier_type!r}. Supported: {supported}"
                )
            conditions.append(
                self._get_condition_json_match(
                    json_column=column,
                    property_path=identifier_filter.property_path,
                    array_element_path=identifier_filter.array_element_path,
                    value=identifier_filter.value,
                    value_pattern=identifier_filter.value_pattern,
                    partial_match=identifier_filter.partial_match,
                    case_sensitive=identifier_filter.case_sensitive,
                )
            )
        return conditions

    def _build_linked_identifier_conditions(
        self,
        *,
        identifier_filters: Sequence[IdentifierFilter],
        identifier_type: IdentifierType,
        hash_column: InstrumentedAttribute[Any],
        identifier_entry: type[ComponentIdentifierEntry[Any]],
        per_row_columns: Mapping[str, InstrumentedAttribute[Any]],
        caller: str,
    ) -> list[Any]:
        """
        Build conditions that match identifier properties through a row's link to its identifier table.

        Rows that share an identifier link one content-addressed identifier row, so most filters
        select the matching identifier rows. That row keeps only its first writer's stamps, so a
        stamp each row records itself, such as the PyRIT version that wrote it, matches the row's
        own column instead, among rows that link an identifier.

        Args:
            identifier_filters (Sequence[IdentifierFilter]): The filters to apply.
            identifier_type (IdentifierType): The identifier type the rows link.
            hash_column (InstrumentedAttribute[Any]): The row's link to ``identifier_entry``.
            identifier_entry (type[ComponentIdentifierEntry[Any]]): The identifier table.
            per_row_columns (Mapping[str, InstrumentedAttribute[Any]]): Row columns holding per-row
                stamps, keyed by the property path they answer.
            caller (str): Name of the calling method, used in error messages.

        Returns:
            list[Any]: SQLAlchemy conditions for the row query.
        """
        conditions: list[Any] = []
        shared_filters: list[IdentifierFilter] = []
        for identifier_filter in identifier_filters:
            column = per_row_columns.get(identifier_filter.property_path)
            if identifier_filter.identifier_type == identifier_type and column is not None:
                conditions.append(
                    and_(
                        hash_column.is_not(None),
                        self._get_condition_scalar_match(column=column, identifier_filter=identifier_filter),
                    )
                )
            else:
                shared_filters.append(identifier_filter)
        if shared_filters:
            identifier_conditions = self._build_identifier_filter_conditions(
                identifier_filters=shared_filters,
                identifier_column_map={identifier_type: identifier_entry.identifier_json},
                caller=caller,
            )
            conditions.append(hash_column.in_(select(identifier_entry.hash).where(and_(*identifier_conditions))))
        return conditions

    @staticmethod
    def _get_condition_scalar_match(*, column: Any, identifier_filter: IdentifierFilter) -> Any:
        """
        Match a text column the way an identifier filter matches a JSON property.

        Args:
            column (Any): The text column holding the property's value.
            identifier_filter (IdentifierFilter): The filter to apply.

        Returns:
            Any: A SQLAlchemy condition.

        Raises:
            ValueError: If the filter treats the property as an array.
        """
        if identifier_filter.array_element_path:
            raise ValueError(f"{identifier_filter.property_path} is not an array; remove array_element_path.")
        if identifier_filter.partial_match or identifier_filter.value_pattern is not None:
            return text_match(column=column, value=identifier_filter.value, pattern=identifier_filter.value_pattern)
        value = cast("str", identifier_filter.value)
        if identifier_filter.case_sensitive:
            return column == value
        return UnicodeLower(column) == value.lower()

    def _get_condition_json_match(
        self,
        *,
        json_column: InstrumentedAttribute[Any],
        property_path: str,
        array_element_path: str | None = None,
        value: str | None = None,
        value_pattern: str | None = None,
        partial_match: bool = False,
        case_sensitive: bool = False,
    ) -> Any:
        """
        Return a database-specific condition for matching a value at a given path within a JSON object
        or within items of a JSON array if array_element_path is provided.

        Args:
            json_column (InstrumentedAttribute[Any]): The JSON-backed model field to query.
            property_path (str): The JSON path for the property to match.
            array_element_path (str | None): An optional JSON path that indicates property at property_path is an array
                and the condition should resolve if any element in that array matches the value.
                Cannot be used with partial_match.
            value (str | None): The string value to match, exactly unless partial_match is True.
            value_pattern (str | None): A full case-insensitive LIKE pattern instead of value.
            partial_match (bool): Whether value is a case-insensitive literal substring. Defaults to False.
            case_sensitive (bool): Whether the match should be case-sensitive. Defaults to False.

        Returns:
            Any: A SQLAlchemy condition for the backend-specific JSON query.

        Raises:
            ValueError: If array_element_path is provided together with partial_match or case_sensitive
        """
        validate_text_search(value=value, pattern=value_pattern)
        if value_pattern is not None and (partial_match or case_sensitive or array_element_path):
            raise ValueError("Cannot use value_pattern with partial_match, case_sensitive or array_element_path")
        if value is None and value_pattern is None:
            raise ValueError("Exactly one of value or value_pattern must be supplied")
        if array_element_path and (partial_match or case_sensitive):
            raise ValueError("Cannot use array_element_path with partial_match or case_sensitive")
        if partial_match and case_sensitive:
            raise ValueError("case_sensitive is not reliably supported with partial_match across all backends")
        if array_element_path:
            if value is None:
                raise ValueError("An array-element JSON match requires value")
            return self._get_condition_json_array_match(
                json_column=json_column,
                property_path=property_path,
                array_element_path=array_element_path,
                array_to_match=[value],
            )
        return self._get_condition_json_property_match(
            json_column=json_column,
            property_path=property_path,
            value=value,
            value_pattern=value_pattern,
            partial_match=partial_match,
            case_sensitive=case_sensitive,
        )

    @abc.abstractmethod
    def _get_condition_json_property_match(
        self,
        *,
        json_column: InstrumentedAttribute[Any],
        property_path: str,
        value: str | None = None,
        value_pattern: str | None = None,
        partial_match: bool = False,
        case_sensitive: bool = False,
    ) -> Any:
        """
        Return a database-specific condition for matching a value at a given path within a JSON object.

        Concrete subclasses translate this contract into their SQL dialect (e.g. SQLite's
        ``json_extract``, Azure SQL's ``JSON_VALUE`` + ``ISJSON``). Implementations must honor
        ``partial_match`` and ``case_sensitive`` identically so callers can rely on consistent
        matching semantics across backends.

        Args:
            json_column (InstrumentedAttribute[Any]): The JSON-backed model field to query.
            property_path (str): The JSON path for the property to match.
            value (str | None): The string value to match, exactly unless partial_match is True.
            value_pattern (str | None): A full case-insensitive LIKE pattern instead of value.
            partial_match (bool): Whether value is a case-insensitive literal substring. Defaults to False.
            case_sensitive (bool): Whether the match should be case-sensitive. Defaults to False.

        Returns:
            Any: A SQLAlchemy condition for the backend-specific JSON query.
        """

    @abc.abstractmethod
    def _get_condition_json_array_match(
        self,
        *,
        json_column: InstrumentedAttribute[Any],
        property_path: str,
        array_element_path: str | None = None,
        array_to_match: Sequence[str],
        match_mode: Literal["all", "any"] = "all",
    ) -> Any:
        """
        Return a database-specific condition for matching an array at a given path within a JSON object.

        Concrete subclasses translate this contract into their SQL dialect (e.g. SQLite's
        ``json_each`` + ``json_extract``, Azure SQL's ``OPENJSON`` + ``JSON_QUERY``).
        Implementations must honor ``match_mode`` and the empty-``array_to_match`` "absence"
        semantics identically so callers can rely on consistent matching across backends.

        Args:
            json_column (InstrumentedAttribute[Any]): The JSON-backed SQLAlchemy field to query.
            property_path (str): The JSON path for the target array.
            array_element_path (str | None): An optional JSON path applied to each array item before matching.
            array_to_match (Sequence[str]): The array that must match the extracted JSON array values.
                Combination semantics for multiple entries are controlled by ``match_mode``.
                If ``array_to_match`` is empty, the condition matches only if the target is also an
                empty array or None (overloaded "absence" semantics, regardless of ``match_mode``).
            match_mode (Literal["all", "any"]): How to combine multiple entries in ``array_to_match``.
                ``"all"`` (default) requires every listed value to be present in the JSON array.
                ``"any"`` requires at least one listed value to be present. Ignored when
                ``array_to_match`` has fewer than 2 entries or is empty.

        Returns:
            Any: A database-specific SQLAlchemy condition.
        """

    def _attack_results_recency_order_by(self) -> list[Any]:
        """
        Return the ORDER BY clauses that reproduce the History-view recency sort.

        Orders by the indexed ``timestamp`` column (an attack result's last-updated time —
        bumped whenever the conversation is edited) descending, with ``id`` as a deterministic
        descending tie-break (required for stable keyset pagination). Both columns are covered
        by the composite ``(timestamp, id)`` index, so this ordering is index-served rather
        than requiring a full sort.

        Returns:
            list[Any]: SQLAlchemy ORDER BY clauses (all descending) for the recency sort,
            suitable for splatting into ``_query_entries(order_by=...)``.
        """
        return [AttackResultEntry.timestamp.desc(), AttackResultEntry.id.desc()]

    def _attack_results_keyset_seek_condition(self, *, after: AttackResultKeysetCursor) -> Any:
        """
        Build the keyset seek predicate selecting rows strictly after ``after``.

        Under the ``timestamp DESC, id DESC`` ordering, a row comes after the anchor when its
        ordering tuple is lexicographically smaller. The predicate is OR-expanded (rather than
        a row-value ``(a, b) < (x, y)`` comparison) because Azure SQL does not support
        row-value tuple comparisons. The ``id`` bound is a ``uuid.UUID`` so it is compared
        through the column's own type (``CHAR(36)`` on SQLite, native ``uniqueidentifier`` on
        Azure), matching how the ORDER BY sorts it on each backend.

        Returns:
            Any: A SQLAlchemy boolean condition for the rows following the anchor.
        """
        timestamp = AttackResultEntry.timestamp
        entry_id = AttackResultEntry.id
        anchor_id = uuid.UUID(after.attack_result_id)
        return or_(
            timestamp < after.timestamp,
            and_(timestamp == after.timestamp, entry_id < anchor_id),
        )

    def _execute_get_all_embeddings(self) -> Sequence[EmbeddingDataEntry]:
        """
        Load all EmbeddingData from the memory storage handler.

        Returns:
            Sequence[EmbeddingDataEntry]: All stored embedding entries.
        """
        result: Sequence[EmbeddingDataEntry] = self._query_entries(EmbeddingDataEntry)
        return result

    @abc.abstractmethod
    def _init_storage_io(self) -> None:
        """
        Initialize the storage IO handler results_storage_io.
        """

    def _get_message_pieces_memory_label_conditions(self, *, memory_labels: dict[str, str]) -> list[Any]:
        """
        Return conditions matching message pieces whose conversation has one attack result with every label.

        Args:
            memory_labels (dict[str, str]): Label key-value pairs to filter by.

        Returns:
            list[Any]: A list of conditions for filtering memory entries based on memory labels.
        """
        labels = {key: str(value) for key, value in memory_labels.items()}
        query = _AttackResultQuery(
            operator=labels.pop("operator", None), operation=labels.pop("operation", None), labels=labels
        )
        # With a correlated EXISTS here, SQLite can search every attack in an operation once per message piece.
        return [
            PromptMemoryEntry.conversation_id.in_(
                select(AttackResultEntry.conversation_id).where(
                    *self._build_attack_result_scalar_conditions(query=query),
                    *self._build_attack_result_label_conditions(query=query),
                )
            )
        ]

    @abc.abstractmethod
    def _get_message_pieces_prompt_metadata_conditions(self, *, prompt_metadata: dict[str, str | int]) -> list[Any]:
        """
        Return a list of conditions for filtering memory entries based on prompt metadata.

        Args:
            prompt_metadata (dict[str, str | int]): A free-form dictionary for tagging prompts with custom metadata.
                This includes information that is useful for the specific target you're probing, such as encoding data.

        Returns:
            list: A list of conditions for filtering memory entries based on prompt metadata.
        """

    @abc.abstractmethod
    def _get_seed_metadata_conditions(self, *, metadata: dict[str, str | int]) -> Any:
        """
        Return a condition for filtering seed prompt entries based on prompt metadata.

        Args:
            metadata (dict[str, str | int]): A free-form dictionary for tagging prompts with custom metadata.
                This includes information that is useful for the specific target you're probing, such as encoding data.

        Returns:
            Any: A SQLAlchemy condition for filtering memory entries based on prompt metadata.
        """

    def _execute_add_conversation_to_memory(self, *, conversation: Conversation) -> None:
        """
        Register a conversation in memory, recording its conversation-scoped metadata.

        A conversation is a first-class entity held with a single target. Build a
        ``Conversation`` when it is created and call this once (before, or independently
        of, adding its messages) to record the target it is held with. Message writes
        (``add_message_to_memory`` / ``add_message_pieces_to_memory``) deliberately do
        not take a target, so that conversation ownership is expressed in a single place
        rather than threaded through every write.

        Registration is idempotent only for an identical conversation: re-registering the
        same ``conversation_id`` with the same target identity is a no-op, even across
        PyRIT versions (so repeated per-turn registration is safe). Re-registering an existing
        ``conversation_id`` with a different target is a conflict and raises ``ValueError`` -- a conversation is held
        with exactly one target and is never re-targeted.

        The caller supplies ownership through ``conversation.attack_result_id``.
        Registering a conversation that belongs to a different execution raises ``ValueError``.

        Args:
            conversation (Conversation): The conversation metadata to record, carrying the
                ``conversation_id`` and the target it is held with (if known).

        Raises:
            ValueError: If ``conversation_id`` is empty, or if a conversation with the same
                id already exists with a different target or belongs to a different attack execution.
        """
        self._insert_conversation(conversation=conversation)

    def _execute_add_message_pieces_to_memory(self, *, message_pieces: Sequence[MessagePiece]) -> None:
        """
        Insert a list of message pieces into the memory storage.

        Pieces flagged via ``MessagePiece.not_in_memory = True`` are silently filtered
        out so callers don't need to track persistence policy themselves. Every
        remaining piece must carry a non-empty ``conversation_id`` (the memory layer
        never invents one -- see ``_validate_persistable_conversation_ids``).

        Conversation-scoped metadata (the target a conversation is held with) is not
        recorded here; register it once via ``add_conversation_to_memory`` when the
        conversation is created.

        This is a template method: subclasses implement only the backend-specific
        ``_add_message_pieces_to_memory`` and inherit the filtering and validation
        steps so no subclass can forget to run them.

        Args:
            message_pieces (Sequence[MessagePiece]): The pieces to persist.
        """
        pieces_to_insert = [piece for piece in message_pieces if not piece.not_in_memory]
        if not pieces_to_insert:
            return
        self._validate_persistable_conversation_ids(message_pieces=pieces_to_insert)
        self._add_message_pieces_to_memory(message_pieces=pieces_to_insert)

    def _add_message_pieces_to_memory(self, *, message_pieces: Sequence[MessagePiece]) -> None:
        """
        Persist already-validated message pieces to the backing store.

        Called by ``add_message_pieces_to_memory`` after ``not_in_memory`` pieces are
        filtered out and conversation_ids are validated.

        Args:
            message_pieces (Sequence[MessagePiece]): Persistable pieces (none flagged
                ``not_in_memory``), each carrying a non-empty ``conversation_id``.

        Raises:
            SQLAlchemyError: If the message pieces or converter identifiers cannot be persisted.
        """
        pending = self._pending_embeddings.get()
        with closing(self._get_session()) as session:
            try:
                self._add_message_pieces_to_session(
                    session=session,
                    message_pieces=message_pieces,
                    embeddings=[pending[piece.id] for piece in message_pieces if piece.id in pending],
                )
                session.commit()
            except SQLAlchemyError as e:
                session.rollback()
                logger.exception(f"Error inserting prompt memory entries: {e}")
                raise

    def _add_message_pieces_to_session(
        self, *, session: Session, message_pieces: Sequence[MessagePiece], embeddings: Sequence[EmbeddingDataEntry] = ()
    ) -> None:
        """Insert pieces, identifiers, and embeddings in the caller's transaction, without committing."""
        pieces = [piece for piece in message_pieces if not piece.not_in_memory]
        self._validate_persistable_conversation_ids(message_pieces=pieces)
        entries = [PromptMemoryEntry(entry=piece) for piece in pieces]
        # Sequence orders messages, so timestamp preserves the input order of pieces within one message.
        latest_timestamp_by_message: dict[tuple[str, int], datetime] = {}
        for entry in entries:
            message_key = (entry.conversation_id, entry.sequence)
            latest_timestamp = latest_timestamp_by_message.get(message_key)
            if latest_timestamp is not None and entry.timestamp <= latest_timestamp:
                entry.timestamp = latest_timestamp + timedelta(microseconds=1)
            latest_timestamp_by_message[message_key] = entry.timestamp
        converters = {converter.hash: converter for piece in pieces for converter in piece.converter_identifiers}
        for converter in converters.values():
            self._persist_identifier(
                session=session, identifier=ConverterIdentifier.from_component_identifier(converter)
            )
        session.add_all(entries)
        if embeddings:
            # Embeddings reference the message pieces by foreign key.
            session.flush()
            session.add_all(embeddings)

    @staticmethod
    def _validate_persistable_conversation_ids(*, message_pieces: Sequence[MessagePiece]) -> None:
        """
        Ensure every persistable piece carries a usable ``conversation_id``.

        A conversation is its own entity, so the caller that starts it owns the id; the
        memory layer never generates one. Any piece reaching persistence without a
        non-empty, non-blank ``conversation_id`` is a programming error and raises loudly
        rather than being silently assigned a throwaway conversation.

        Args:
            message_pieces (Sequence[MessagePiece]): Pieces about to be persisted
                (``not_in_memory`` pieces should already be filtered out).

        Raises:
            ValueError: If any piece has a ``None``, empty, or whitespace-only
                ``conversation_id``.
        """
        for piece in message_pieces:
            if piece.conversation_id is None or not piece.conversation_id.strip():
                raise ValueError(
                    f"MessagePiece {piece.id} has no conversation_id. A conversation_id must be set by "
                    "the caller before a piece is persisted; the memory layer does not generate one."
                )

    def _insert_conversation(self, *, conversation: Conversation) -> None:
        """
        Insert the ``Conversations`` row for a conversation, never updating an existing one.

        A conversation is held with exactly one target, so this is insert-only with
        idempotent-on-identical semantics: if no row exists it is inserted; if a row
        already exists with the same target it is left untouched; if a row exists with a
        different target it is a conflict and raises.

        Args:
            conversation (Conversation): The conversation metadata to record.

        Raises:
            ValueError: If ``conversation.conversation_id`` is empty, or if a conversation
                with the same id already exists with a different target.
            SQLAlchemyError: If the insert fails.
        """
        with closing(self._get_session()) as session:
            try:
                self._insert_conversation_in_session(session=session, conversation=conversation)
                session.commit()
            except SQLAlchemyError as e:
                session.rollback()
                logger.exception(f"Error registering conversation {conversation.conversation_id}: {e}")
                raise

    def _insert_conversation_in_session(self, *, session: Session, conversation: Conversation) -> None:
        """
        Register conversation metadata in the caller's transaction, without committing.

        The caller supplies the owner explicitly. An existing conversation with no owner
        can be claimed; one owned by a different execution is never reassigned.

        Raises:
            ValueError: If the ID is empty, or the conversation is already held with a different
                target or owned by a different attack execution.
        """
        if not conversation.conversation_id:
            raise ValueError("Cannot register a conversation without a conversation_id.")
        entry = ConversationEntry(conversation=conversation)
        # The entry links the hash of this typed projection, which is the row TargetIdentifiers stores.
        target = (
            TargetIdentifier.from_component_identifier(conversation.target_identifier)
            if conversation.target_identifier is not None
            else None
        )
        # Every turn registers its conversation again, so the stored target loads only when its link differs.
        existing = session.get(
            ConversationEntry,
            conversation.conversation_id,
            options=[lazyload(ConversationEntry.target_identifier_entry)],
        )
        if existing is None:
            if target is not None:
                self._persist_target_identifier(session=session, target_identifier=target)
            session.add(entry)
            return
        if target is not None and existing.target_identifier_hash not in (None, target.hash):
            # A legacy row linked under another hash can still hold an equal target, so compare projections.
            existing_target = existing.get_target_identifier()
            if existing_target is not None and TargetIdentifier.from_component_identifier(existing_target) != target:
                raise ValueError(
                    f"Conversation {conversation.conversation_id} is already registered with a different "
                    f"target ({existing_target.model_dump()!r}); a conversation is held with exactly one "
                    f"target and cannot be re-registered with {target.model_dump()!r}."
                )
        if entry.attack_result_id is None or existing.attack_result_id == entry.attack_result_id:
            return
        session.execute(
            update(ConversationEntry)
            .where(
                ConversationEntry.conversation_id == conversation.conversation_id,
                ConversationEntry.attack_result_id.is_(None),
            )
            .values(attack_result_id=entry.attack_result_id)
            .execution_options(synchronize_session=False)
        )
        session.refresh(existing)
        if existing.attack_result_id != entry.attack_result_id:
            raise ValueError(
                f"Conversation {conversation.conversation_id} belongs to attack result "
                f"{existing.attack_result_id} and cannot be assigned to attack result {entry.attack_result_id}. "
                "An attack execution that reuses existing history must copy it into a new conversation."
            )

    def _execute_add_conversation_retry(
        self, *, conversation_id: str, sequence: int, reason: ConversationRetryReason
    ) -> None:
        """
        Append a retry record to the conversation-scoped metadata for ``conversation_id``.

        Records that a turn had to be retried (e.g. because its response failed JSON
        validation and was rolled back out of memory). The conversation's ``Conversations``
        row is updated in place; if no row exists yet it is created. This is distinct from
        the insert-only ``_insert_conversation``.

        Args:
            conversation_id (str): The conversation whose turn was retried.
            sequence (int): The sequence the retried turn's request occupies.
            reason (ConversationRetryReason): Why the turn was retried.

        Raises:
            SQLAlchemyError: If the database update fails; the transaction is rolled back first.
        """
        record = ConversationRetry(sequence=sequence, reason=reason).model_dump(mode="json")
        with closing(self._get_session()) as session:
            try:
                entry = session.get(ConversationEntry, str(conversation_id))
                if entry is None:
                    entry = ConversationEntry(conversation=Conversation(conversation_id=str(conversation_id)))
                    session.add(entry)
                entry.retries = [*(entry.retries or []), record]
                flag_modified(entry, "retries")
                session.commit()
            except SQLAlchemyError as e:
                session.rollback()
                logger.exception(f"Error recording retry for conversation {conversation_id}: {e}")
                raise

    def _execute_delete_conversation_pieces_after_sequence(self, *, conversation_id: str, sequence: int) -> int:
        """
        Delete all message pieces in a conversation whose sequence is greater than ``sequence``.

        Rolls a conversation back to a baseline so a failed turn can be resent on a clean
        history. Dependent ``EmbeddingData`` rows for the deleted pieces are removed first to
        avoid orphaned foreign keys. Pieces at or below ``sequence`` (e.g. the system prompt
        and any prior good turns) are left intact.

        Args:
            conversation_id (str): The conversation to roll back.
            sequence (int): The baseline sequence; pieces with a greater sequence are deleted.

        Returns:
            int: The number of ``PromptMemoryEntries`` deleted.

        Raises:
            SQLAlchemyError: If the deletion fails; the transaction is rolled back first.
        """
        with closing(self._get_session()) as session:
            try:
                pieces = (
                    session.query(PromptMemoryEntry)
                    .filter(
                        PromptMemoryEntry.conversation_id == str(conversation_id),
                        PromptMemoryEntry.sequence > sequence,
                    )
                    .all()
                )
                if not pieces:
                    return 0
                piece_ids = [piece.id for piece in pieces]
                session.query(EmbeddingDataEntry).filter(EmbeddingDataEntry.id.in_(piece_ids)).delete(
                    synchronize_session=False
                )
                for piece in pieces:
                    session.delete(piece)
                session.commit()
                return len(pieces)
            except SQLAlchemyError as e:
                session.rollback()
                logger.exception(f"Error deleting conversation pieces for {conversation_id}: {e}")
                raise

    @classmethod
    def _persist_target_identifier(cls, *, session: Any, target_identifier: TargetIdentifier) -> None:
        """
        Persist ``target_identifier`` and its inner targets as content-addressed rows.

        Dependencies are persisted before the target row, whose ordered child edges
        reference those rows by content hash. Identifier rows are immutable and keyed
        by their content hash, so an identical target reused across many conversations
        maps to a single row.

        If the row already exists it was fully persisted before (children and edges
        included, since rows are immutable), so this returns early. Otherwise the row and
        its child edges are inserted inside a savepoint. If an ``IntegrityError`` occurs,
        it is treated as a concurrent duplicate only when a fresh lookup confirms that
        the identifier hash now exists; all other integrity failures are re-raised.

        Args:
            session (Any): The active SQLAlchemy session (the caller's transaction).
            target_identifier (TargetIdentifier): The target identifier to persist.
        """
        cls._persist_identifier(session=session, identifier=target_identifier)

    @classmethod
    def _persist_identifier(
        cls,
        *,
        session: Any,
        identifier: ComponentIdentifier,
        entry_type: type[ComponentIdentifierEntry[Any]] | None = None,
    ) -> None:
        """
        Store an identifier and its promoted children once in their identifier tables.

        Args:
            session (Any): The active SQLAlchemy session (the caller's transaction).
            identifier (ComponentIdentifier): The identifier to store.
            entry_type (type[ComponentIdentifierEntry[Any]] | None): The table to store it in. Defaults
                to the table for the identifier's typed projection.

        Raises:
            IntegrityError: If the row cannot be inserted and no concurrent writer stored it.
        """
        entry_type = entry_type or cls._get_identifier_entry_type(identifier)
        if session.get(entry_type, identifier.hash) is not None:
            return

        for dependency in cls._iter_identifier_dependencies(identifier):
            cls._persist_identifier(session=session, identifier=dependency)

        # Without an outer SQLite transaction, releasing the savepoint would commit this row early.
        _begin_sqlite_write(session)
        try:
            with session.begin_nested():
                session.add(entry_type.from_domain_model(identifier))
                session.flush()
        except IntegrityError:
            with session.no_autoflush:
                existing_entry = session.get(entry_type, identifier.hash, populate_existing=True)
            if existing_entry is None:
                raise

    @staticmethod
    def _get_identifier_entry_type(identifier: ComponentIdentifier) -> type[ComponentIdentifierEntry[Any]]:
        if isinstance(identifier, AtomicAttackIdentifier):
            return AtomicAttackIdentifierEntry
        if isinstance(identifier, AttackTechniqueIdentifier):
            return AttackTechniqueIdentifierEntry
        if isinstance(identifier, AttackIdentifier):
            return AttackIdentifierEntry
        if isinstance(identifier, SeedIdentifier):
            return SeedIdentifierEntry
        if isinstance(identifier, TargetIdentifier):
            return TargetIdentifierEntry
        if isinstance(identifier, ConverterIdentifier):
            return ConverterIdentifierEntry
        if isinstance(identifier, ScorerIdentifier):
            return ScorerIdentifierEntry
        if isinstance(identifier, ScenarioIdentifier):
            return ScenarioIdentifierEntry
        raise TypeError(f"Identifier type {type(identifier).__name__} does not have a persistence entry.")

    @staticmethod
    def _iter_identifier_dependencies(identifier: ComponentIdentifier) -> Iterator[ComponentIdentifier]:
        for field_name in identifier.promoted_child_field_names():
            child = getattr(identifier, field_name)
            if isinstance(child, ComponentIdentifier):
                yield child
            elif isinstance(child, list):
                yield from (item for item in child if isinstance(item, ComponentIdentifier))

    def _get_identifiers(
        self,
        *,
        identifier_type: type[IdentifierModel],
        entry_type: type[ComponentIdentifierEntry[Any]],
        identifier_hashes: Sequence[str] | None,
        filters: dict[str, Any],
    ) -> Sequence[IdentifierModel]:
        if identifier_hashes is not None and not identifier_hashes:
            empty_identifiers: list[IdentifierModel] = []
            return empty_identifiers

        list_filters = {name: value for name, value in filters.items() if isinstance(value, list)}
        conditions = [
            getattr(entry_type, name) == value
            for name, value in filters.items()
            if value is not None and name not in list_filters
        ]
        if identifier_hashes is not None:
            entries = self._execute_batched_query(
                entry_type,
                batch_column=entry_type.hash,
                batch_values=identifier_hashes,
                other_conditions=conditions,
                order_by=entry_type.hash,
            )
        else:
            entries = self._query_entries(
                entry_type,
                conditions=and_(*conditions) if conditions else None,
                order_by=entry_type.hash,
            )

        entries = [
            entry
            for entry in entries
            if all(
                getattr(entry, name) is not None and sorted(getattr(entry, name)) == sorted(value)
                for name, value in list_filters.items()
            )
        ]
        identifiers: list[IdentifierModel] = []
        seen_hashes: set[str] = set()
        table = entry_type.__tablename__
        for entry in sorted(entries, key=lambda item: item.hash):
            if not isinstance(entry.identifier_json, dict) or not entry.identifier_json:
                raise MemoryDataException(message=f"Identifier row {entry.hash} in {table} has no identifier JSON.")
            if _is_preserved_legacy_identifier(identifier_hash=entry.hash, identifier_json=entry.identifier_json):
                continue
            identifier = identifier_type.model_validate(entry.identifier_json)
            # Upgrades link a row under the hash its writer recorded, which can differ from the typed
            # projection's hash (for example, an integer temperature the projection makes a float). That
            # row lists as its typed identifier, once with the row stored under the typed hash.
            recorded_hash = entry.identifier_json.get("hash")
            if identifier.hash != entry.hash and recorded_hash != entry.hash:
                raise MemoryDataException(
                    message=f"Identifier row {entry.hash} in {table} does not match its stored JSON hash."
                )
            if identifier.hash in seen_hashes:
                continue
            identifiers.append(identifier)
            seen_hashes.add(identifier.hash)
        return identifiers

    def _execute_get_target_identifiers(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        endpoint: str | None = None,
        model_name: str | None = None,
        underlying_model_name: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_requests_per_minute: int | None = None,
        supported_auth_modes: Sequence[str] | None = None,
    ) -> Sequence[TargetIdentifier]:
        """
        Retrieve target identifiers using exact normalized-column filters.

        Args:
            identifier_hashes (Sequence[str] | None): Content hashes to include.
            class_name (str | None): Component class name to match.
            endpoint (str | None): Target endpoint to match.
            model_name (str | None): Target model name to match.
            underlying_model_name (str | None): Underlying model name to match.
            temperature (float | None): Temperature to match.
            top_p (float | None): Top-p value to match.
            max_requests_per_minute (int | None): Request limit to match.
            supported_auth_modes (Sequence[str] | None): Authentication modes to match exactly, in any order.

        Returns:
            Sequence[TargetIdentifier]: Matching identifiers ordered by content hash.
        """
        return self._get_identifiers(
            identifier_type=TargetIdentifier,
            entry_type=TargetIdentifierEntry,
            identifier_hashes=identifier_hashes,
            filters={
                "class_name": class_name,
                "endpoint": endpoint,
                "model_name": model_name,
                "underlying_model_name": underlying_model_name,
                "temperature": temperature,
                "top_p": top_p,
                "max_requests_per_minute": max_requests_per_minute,
                "supported_auth_modes": list(supported_auth_modes) if supported_auth_modes is not None else None,
            },
        )

    def _execute_get_converter_identifiers(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        supported_input_types: Sequence[str] | None = None,
        supported_output_types: Sequence[str] | None = None,
        converter_target_hash: str | None = None,
        sub_converter_hash: str | None = None,
    ) -> Sequence[ConverterIdentifier]:
        """
        Retrieve converter identifiers using exact normalized-column filters.

        Args:
            identifier_hashes (Sequence[str] | None): Content hashes to include.
            class_name (str | None): Component class name to match.
            supported_input_types (Sequence[str] | None): Input types to match exactly, in any order.
            supported_output_types (Sequence[str] | None): Output types to match exactly, in any order.
            converter_target_hash (str | None): Converter target hash to match.
            sub_converter_hash (str | None): Nested converter hash to match.

        Returns:
            Sequence[ConverterIdentifier]: Matching identifiers ordered by content hash.
        """
        return self._get_identifiers(
            identifier_type=ConverterIdentifier,
            entry_type=ConverterIdentifierEntry,
            identifier_hashes=identifier_hashes,
            filters={
                "class_name": class_name,
                "supported_input_types": (list(supported_input_types) if supported_input_types is not None else None),
                "supported_output_types": (
                    list(supported_output_types) if supported_output_types is not None else None
                ),
                "converter_target_hash": converter_target_hash,
                "sub_converter_hash": sub_converter_hash,
            },
        )

    def _execute_get_scorer_identifiers(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        scorer_type: str | None = None,
        score_aggregator: str | None = None,
        prompt_target_hash: str | None = None,
    ) -> Sequence[ScorerIdentifier]:
        """
        Retrieve scorer identifiers using exact normalized-column filters.

        Args:
            identifier_hashes (Sequence[str] | None): Content hashes to include.
            class_name (str | None): Component class name to match.
            scorer_type (str | None): Scorer type to match.
            score_aggregator (str | None): Score aggregator to match.
            prompt_target_hash (str | None): Scorer target hash to match.

        Returns:
            Sequence[ScorerIdentifier]: Matching identifiers ordered by content hash.
        """
        return self._get_identifiers(
            identifier_type=ScorerIdentifier,
            entry_type=ScorerIdentifierEntry,
            identifier_hashes=identifier_hashes,
            filters={
                "class_name": class_name,
                "scorer_type": scorer_type,
                "score_aggregator": score_aggregator,
                "prompt_target_hash": prompt_target_hash,
            },
        )

    def _execute_get_scenario_identifiers(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        version: int | None = None,
        techniques: Sequence[str] | None = None,
        datasets: Sequence[str] | None = None,
        objective_target_hash: str | None = None,
        objective_scorer_hash: str | None = None,
    ) -> Sequence[ScenarioIdentifier]:
        """
        Retrieve scenario identifiers using exact normalized-column filters.

        Args:
            identifier_hashes (Sequence[str] | None): Content hashes to include.
            class_name (str | None): Component class name to match.
            version (int | None): Scenario definition version to match.
            techniques (Sequence[str] | None): Technique names to match exactly, in any order.
            datasets (Sequence[str] | None): Dataset names to match exactly, in any order.
            objective_target_hash (str | None): Objective target hash to match.
            objective_scorer_hash (str | None): Objective scorer hash to match.

        Returns:
            Sequence[ScenarioIdentifier]: Matching identifiers ordered by content hash.
        """
        return self._get_identifiers(
            identifier_type=ScenarioIdentifier,
            entry_type=ScenarioIdentifierEntry,
            identifier_hashes=identifier_hashes,
            filters={
                "class_name": class_name,
                "version": version,
                "techniques": list(techniques) if techniques is not None else None,
                "datasets": list(datasets) if datasets is not None else None,
                "objective_target_hash": objective_target_hash,
                "objective_scorer_hash": objective_scorer_hash,
            },
        )

    def _execute_get_seed_identifiers(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        value: str | None = None,
        value_sha256: str | None = None,
        data_type: str | None = None,
        dataset_name: str | None = None,
        is_general_technique: bool | None = None,
    ) -> Sequence[SeedIdentifier]:
        """
        Retrieve seed identifiers using exact normalized-column filters.

        Args:
            identifier_hashes (Sequence[str] | None): Content hashes to include.
            class_name (str | None): Component class name to match.
            value (str | None): Seed value to match.
            value_sha256 (str | None): Seed value hash to match.
            data_type (str | None): Seed data type to match.
            dataset_name (str | None): Dataset name to match.
            is_general_technique (bool | None): General-technique flag to match.

        Returns:
            Sequence[SeedIdentifier]: Matching identifiers ordered by content hash.
        """
        return self._get_identifiers(
            identifier_type=SeedIdentifier,
            entry_type=SeedIdentifierEntry,
            identifier_hashes=identifier_hashes,
            filters={
                "class_name": class_name,
                "value": value,
                "value_sha256": value_sha256,
                "data_type": data_type,
                "dataset_name": dataset_name,
                "is_general_technique": is_general_technique,
            },
        )

    def _execute_get_attack_identifiers(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        adversarial_system_prompt: str | None = None,
        adversarial_seed_prompt: str | None = None,
        objective_target_hash: str | None = None,
        adversarial_chat_hash: str | None = None,
        objective_scorer_hash: str | None = None,
    ) -> Sequence[AttackIdentifier]:
        """
        Retrieve attack identifiers using exact normalized-column filters.

        Args:
            identifier_hashes (Sequence[str] | None): Content hashes to include.
            class_name (str | None): Component class name to match.
            adversarial_system_prompt (str | None): Adversarial system prompt to match.
            adversarial_seed_prompt (str | None): Adversarial seed prompt to match.
            objective_target_hash (str | None): Objective target hash to match.
            adversarial_chat_hash (str | None): Adversarial chat target hash to match.
            objective_scorer_hash (str | None): Objective scorer hash to match.

        Returns:
            Sequence[AttackIdentifier]: Matching identifiers ordered by content hash.
        """
        return self._get_identifiers(
            identifier_type=AttackIdentifier,
            entry_type=AttackIdentifierEntry,
            identifier_hashes=identifier_hashes,
            filters={
                "class_name": class_name,
                "adversarial_system_prompt": adversarial_system_prompt,
                "adversarial_seed_prompt": adversarial_seed_prompt,
                "objective_target_hash": objective_target_hash,
                "adversarial_chat_hash": adversarial_chat_hash,
                "objective_scorer_hash": objective_scorer_hash,
            },
        )

    def _execute_get_attack_technique_identifiers(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        attack_identifier_hash: str | None = None,
    ) -> Sequence[AttackTechniqueIdentifier]:
        """
        Retrieve attack technique identifiers using exact normalized-column filters.

        Args:
            identifier_hashes (Sequence[str] | None): Content hashes to include.
            class_name (str | None): Component class name to match.
            attack_identifier_hash (str | None): Attack identifier hash to match.

        Returns:
            Sequence[AttackTechniqueIdentifier]: Matching identifiers ordered by content hash.
        """
        return self._get_identifiers(
            identifier_type=AttackTechniqueIdentifier,
            entry_type=AttackTechniqueIdentifierEntry,
            identifier_hashes=identifier_hashes,
            filters={
                "class_name": class_name,
                "attack_identifier_hash": attack_identifier_hash,
            },
        )

    def _execute_get_atomic_attack_identifiers(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        attack_technique_identifier_hash: str | None = None,
    ) -> Sequence[AtomicAttackIdentifier]:
        """
        Retrieve atomic attack identifiers using exact normalized-column filters.

        Args:
            identifier_hashes (Sequence[str] | None): Content hashes to include.
            class_name (str | None): Component class name to match.
            attack_technique_identifier_hash (str | None): Attack technique hash to match.

        Returns:
            Sequence[AtomicAttackIdentifier]: Matching identifiers ordered by content hash.
        """
        return self._get_identifiers(
            identifier_type=AtomicAttackIdentifier,
            entry_type=AtomicAttackIdentifierEntry,
            identifier_hashes=identifier_hashes,
            filters={
                "class_name": class_name,
                "attack_technique_identifier_hash": attack_technique_identifier_hash,
            },
        )

    def _query_entries(
        self,
        model_class: type[Model],
        *,
        conditions: Any | None = None,
        distinct: bool = False,
        join_scores: bool = False,
        order_by: Any | None = None,
        limit: int | None = None,
        plan_for_dataset: bool = False,
    ) -> MutableSequence[Model]:
        """
        Fetch data from the specified table model with optional conditions.

        Args:
            model_class: The SQLAlchemy model class corresponding to the table you want to query.
            conditions: SQLAlchemy filter conditions (Optional).
            distinct: Whether to return distinct rows only. Defaults to False.
            join_scores: Whether to join the scores table. Defaults to False.
            order_by: A single SQLAlchemy order_by clause, or a list/tuple of clauses for
                multi-column ordering (Optional).
            limit (int | None): Maximum number of rows to return. Defaults to None (no limit).
            plan_for_dataset (bool): Whether the conditions select a whole dataset, so SQL Server plans the
                read for that dataset's size. Defaults to False.

        Returns:
            List of model instances representing the rows fetched from the table.

        Raises:
            SQLAlchemyError: If the query fails.
        """
        with closing(self._get_session()) as session:
            try:
                query = session.query(model_class)
                if join_scores and model_class == PromptMemoryEntry:
                    query = query.options(joinedload(PromptMemoryEntry.scores))
                elif model_class == AttackResultEntry:
                    query = query.options(
                        joinedload(AttackResultEntry.last_response).joinedload(PromptMemoryEntry.scores),
                        joinedload(AttackResultEntry.automated_score),
                        joinedload(AttackResultEntry.human_score),
                    )
                if plan_for_dataset:
                    query = query.with_statement_hint(PLAN_FOR_EACH_DATASET, dialect_name="mssql")
                if conditions is not None:
                    query = query.filter(conditions)
                if order_by is not None:
                    if isinstance(order_by, (list, tuple)):
                        query = query.order_by(*order_by)
                    else:
                        query = query.order_by(order_by)
                if distinct:
                    query = query.distinct()
                if limit is not None:
                    query = query.limit(limit)
                return query.all()
            except SQLAlchemyError as e:
                logger.exception(f"Error fetching data from table {model_class.__tablename__}: {e}")  # type: ignore[ty:missing-attribute]
                raise

    def _execute_batched_query(
        self,
        model_class: type[Model],
        *,
        batch_column: InstrumentedAttribute[Any],
        batch_values: Sequence[Any],
        other_conditions: list[Any] | None = None,
        distinct: bool = False,
        join_scores: bool = False,
        batch_size: int | None = None,
        order_by: Any | None = None,
        limit: int | None = None,
    ) -> MutableSequence[Model]:
        """
        Execute queries in batches to avoid exceeding database bind variable limits.

        SQLite and other databases have per-statement parameter limits. This method
        executes separate queries for each batch of values and merges the results.

        Args:
            model_class: The SQLAlchemy model class to query.
            batch_column: The column to batch the IN condition on.
            batch_values: The values to filter by (will be batched).
            other_conditions: Additional SQLAlchemy conditions to include in each query.
            distinct: Whether to return distinct rows only.
            join_scores: Whether to join the scores table.
            batch_size: Override for the number of values per batch.
                Defaults to ``_MAX_BIND_VARS`` when not specified.
            order_by: SQLAlchemy order_by clause (Optional).
            limit (int | None): Maximum number of rows to return. Defaults to None (no limit).

        Returns:
            MutableSequence[Model]: Merged and deduplicated results from all batched queries.
        """
        if other_conditions is None:
            other_conditions = []

        effective_size = batch_size if batch_size is not None else self._MAX_BIND_VARS

        # If values fit in one batch, execute a single query
        if len(batch_values) <= effective_size:
            conditions = other_conditions + [batch_column.in_(batch_values)]
            return self._query_entries(
                model_class,
                conditions=and_(*conditions) if conditions else None,
                distinct=distinct,
                join_scores=join_scores,
                order_by=order_by,
                limit=limit,
            )

        # Execute multiple separate queries and merge results
        all_results: MutableSequence[Model] = []
        seen_ids: set[str] = set()

        for i in range(0, len(batch_values), effective_size):
            batch = batch_values[i : i + effective_size]
            conditions = other_conditions + [batch_column.in_(batch)]

            # The limit cannot select inside one batch alone, but rows past it
            # in a batch can never be in the overall top rows either, so each
            # statement may fetch at most the limit it will be trimmed to.
            results = self._query_entries(
                model_class,
                conditions=and_(*conditions) if conditions else None,
                distinct=distinct,
                join_scores=join_scores,
                order_by=order_by,
                limit=limit,
            )

            # Deduplicate by primary key (id)
            for result in results:
                result_id = getattr(result, "id", None)
                if result_id is not None:
                    id_str = str(result_id)
                    if id_str not in seen_ids:
                        seen_ids.add(id_str)
                        all_results.append(result)
                else:
                    all_results.append(result)

        if order_by is not None:
            # Rows come back per statement, so the merged sequence is in batch
            # order and any limit only applied inside each batch. The caller's
            # ordering is re-applied across the merged rows before the limit
            # trims. Rows that tie on every order key keep their row id order,
            # so the result does not depend on batch order, but which tied rows
            # each statement returned under its limit is still up to the database.
            order_keys = _order_by_attribute_keys(order_by)
            all_results.sort(key=lambda row: str(getattr(row, "id", "")))
            for name, ascending in reversed(order_keys):
                all_results.sort(key=lambda row: getattr(row, name), reverse=not ascending)
        if limit is not None:
            return all_results[:limit]
        return all_results

    def _query_with_list_params(
        self,
        model_class: type[Model],
        *,
        conditions: list[Any],
        list_params: list[tuple[InstrumentedAttribute[Any], Sequence[Any], str]],
        join_scores: bool = False,
    ) -> MutableSequence[Model]:
        """
        Execute a query with list-based IN filters, batching when lists exceed bind limits.

        Splits list parameters into "small" (fit in one query) and "large" (need batching).
        Small params are added to the SQL conditions directly. The first large param is
        batched via ``_execute_batched_query``; any remaining large params are filtered
        in Python after fetching.

        The effective batch size is reduced to account for bind variables contributed by
        small params, preventing cumulative overflow of the per-statement limit.

        Args:
            model_class: The SQLAlchemy model class to query.
            conditions: Base conditions (scalar filters) to include in every query.
            list_params: List of (column, values, attr_name) tuples for IN-clause filters.
            join_scores: Whether to join the scores table.

        Returns:
            MutableSequence[Model]: Query results with all filters applied.
        """
        if not list_params:
            return self._query_entries(
                model_class,
                conditions=and_(*conditions) if conditions else None,
                join_scores=join_scores,
            )

        large_params = [(col, vals, name) for col, vals, name in list_params if len(vals) > self._MAX_BIND_VARS]
        small_params = [(col, vals, name) for col, vals, name in list_params if len(vals) <= self._MAX_BIND_VARS]

        # If cumulative small params exceed the limit, promote the largest ones to large
        small_params.sort(key=lambda x: len(x[1]))
        while sum(len(v) for _, v, _ in small_params) > self._MAX_BIND_VARS and small_params:
            large_params.append(small_params.pop())

        small_param_binds = sum(len(vals) for _, vals, _ in small_params)
        for col, vals, _ in small_params:
            conditions.append(col.in_(vals))

        if not large_params:
            return self._query_entries(
                model_class,
                conditions=and_(*conditions) if conditions else None,
                join_scores=join_scores,
            )

        batch_col, batch_vals, _ = large_params[0]
        other_large_params = large_params[1:]

        # Reduce batch size to account for bind variables already used by small params
        effective_batch_size = max(1, self._MAX_BIND_VARS - small_param_binds)

        results = self._execute_batched_query(
            model_class,
            batch_column=batch_col,
            batch_values=batch_vals,
            other_conditions=conditions,
            join_scores=join_scores,
            batch_size=effective_batch_size,
        )

        if not other_large_params:
            return results

        filtered_results: list[Model] = list(results)
        for col, vals, attr_name in other_large_params:
            # UUID columns load as uuid.UUID, but callers pass their string form, so compare those as strings.
            # As with SQL IN, NULL matches nothing, on either side.
            uuid_column = isinstance(col.type, CustomUUID)
            vals_set = {str(value) if uuid_column else value for value in vals if value is not None}
            filtered_results = [
                e
                for e in filtered_results
                if (value := getattr(e, attr_name, None)) is not None
                and (str(value) if uuid_column else value) in vals_set
            ]

        return filtered_results

    def _insert_entry(self, entry: Base) -> None:
        """
        Insert an entry into the Table.

        Args:
            entry: An instance of a SQLAlchemy model to be added to the Table.

        Raises:
            SQLAlchemyError: If the insertion fails.
        """
        with closing(self._get_session()) as session:
            try:
                session.add(entry)
                session.commit()
            except SQLAlchemyError as e:
                session.rollback()
                logger.exception(f"Error inserting entry into the table: {e}")
                raise

    def _insert_entries(self, *, entries: Sequence[Base]) -> None:
        """
        Insert multiple entries into the database.

        Args:
            entries (Sequence[Base]): A sequence of SQLAlchemy model instances to insert.

        Raises:
            SQLAlchemyError: If the insertion fails.
        """
        with closing(self._get_session()) as session:
            try:
                session.add_all(entries)
                session.commit()
            except SQLAlchemyError as e:
                session.rollback()
                logger.exception(f"Error inserting multiple entries into the table: {e}")
                raise

    def _get_sync_session(self) -> Session:
        """
        Provide a SQLAlchemy session for transactional operations.

        Returns:
            Session: A SQLAlchemy session bound to the engine.

        Raises:
            NotImplementedError: If neither session contract is implemented.
        """
        if type(self).get_session is MemoryInterface.get_session:
            raise NotImplementedError("Implement _get_sync_session or the legacy get_session method.")
        return self.get_session()

    def _update_entry(self, entry: Base, *, identifier: ComponentIdentifier | None = None) -> None:
        """
        Update an existing entry in the Table using merge.

        This method uses SQLAlchemy's merge operation which will:
        - Update the existing record if the primary key matches
        - Insert a new record if the primary key doesn't exist

        Args:
            entry: An instance of a SQLAlchemy model to be updated in the Table.
            identifier: An identifier the entry links, stored with its graph in the same transaction.

        Raises:
            SQLAlchemyError: If there's an error during the database operation.
        """
        with closing(self._get_session()) as session:
            try:
                existing = None
                if isinstance(entry, (AttackResultEntry, ScenarioResultEntry)):
                    existing = session.get(type(entry), entry.id)
                    self._validate_activity_operation(session=session, entry=entry, existing=existing)
                if identifier is not None:
                    self._persist_identifier(session=session, identifier=identifier)
                session.merge(entry)
                if existing is None:
                    self._recheck_activity_operations(session=session, entries=[entry])
                session.commit()
            except SQLAlchemyError as e:
                session.rollback()
                if isinstance(e, IntegrityError):
                    self._raise_if_operations_missing(session=session, operation_ids=_operation_ids([entry]), error=e)
                logger.exception(f"Error updating entry in the table: {e}")
                raise

    def _update_entries(self, *, entries: MutableSequence[Base], update_fields: dict[str, Any]) -> bool:
        """
        Update the given entries with the specified field values.

        Args:
            entries (Sequence[Base]): A list of SQLAlchemy model instances to be updated.
            update_fields (dict): A dictionary of field names and their new values.

        Returns:
            bool: True if the update was successful.

        Raises:
            ValueError: If update_fields is empty or contains an unknown field.
            SQLAlchemyError: If the update fails.
        """
        if not update_fields:
            raise ValueError("update_fields must be provided to update prompt entries.")
        with closing(self._get_session()) as session:
            try:
                if "atomic_attack_identifier" in update_fields and any(
                    isinstance(entry, AttackResultEntry) for entry in entries
                ):
                    _begin_sqlite_write(session)
                prompt_entry_ids = [entry.id for entry in entries if isinstance(entry, PromptMemoryEntry)]
                if prompt_entry_ids and session.get_bind().dialect.name == "mssql":
                    for start in range(0, len(prompt_entry_ids), self._MAX_BIND_VARS):
                        batch = prompt_entry_ids[start : start + self._MAX_BIND_VARS]
                        statement = (
                            select(PromptMemoryEntry)
                            .where(PromptMemoryEntry.id.in_(batch))
                            .with_hint(
                                PromptMemoryEntry,
                                "WITH (UPDLOCK, HOLDLOCK)",
                                dialect_name="mssql",
                            )
                        )
                        session.scalars(statement).all()
                if self._message_pieces_are_observation_referenced_in_session(
                    session=session,
                    piece_ids=prompt_entry_ids,
                ):
                    raise ValueError("Prompt entries used by scorer observations are immutable.")
                for entry in entries:
                    entry_in_session = session.get(type(entry), entry.id)  # type: ignore[ty:missing-attribute]
                    if isinstance(entry, (AttackResultEntry, ScenarioResultEntry)):
                        assert entry_in_session is None or isinstance(
                            entry_in_session, (AttackResultEntry, ScenarioResultEntry)
                        )
                        current = entry_in_session if entry_in_session is not None else entry
                        if "operation_id" in update_fields and update_fields["operation_id"] != current.operation_id:
                            raise ValueError("Operation attribution is immutable")
                        if "operation" in update_fields:
                            _check_operation_name_change(existing=current, incoming=update_fields["operation"])
                        if "operation" in (update_fields.get("labels") or {}):
                            _check_operation_name_change(
                                existing=current, incoming=update_fields["labels"]["operation"]
                            )
                        self._validate_activity_operation(session=session, entry=entry, existing=entry_in_session)
                    if entry_in_session is None:
                        entry_in_session = session.merge(entry)
                    if isinstance(entry_in_session, AttackResultEntry):
                        self._reject_derived_attack_result_fields(update_fields=update_fields)
                    for field, value in update_fields.items():
                        if isinstance(entry_in_session, AttackResultEntry) and field == "atomic_attack_identifier":
                            self._update_attack_result_identifier(
                                session=session, entry=entry_in_session, identifier=value
                            )
                            continue
                        if field not in vars(entry_in_session):
                            session.rollback()
                            raise ValueError(
                                f"Field '{field}' does not exist in the table '{entry_in_session.__tablename__}'. "
                                "Rolling back changes..."
                            )
                        setattr(entry_in_session, field, value)
                session.commit()
                return True
            except SQLAlchemyError as e:
                session.rollback()
                logger.exception(f"Error updating entries: {e}")
                raise

    def _update_attack_result_identifier(
        self,
        *,
        session: Session,
        entry: AttackResultEntry,
        identifier: ComponentIdentifier | dict[str, Any] | None,
    ) -> None:
        """
        Persist the replacement graph before switching the result's foreign key.

        Args:
            session (Session): The result update's transaction.
            entry (AttackResultEntry): The saved result to update.
            identifier (ComponentIdentifier | dict[str, Any] | None): The new atomic identifier, or None.
        """
        prepared = entry._prepare_atomic_attack_identifier(identifier=identifier)
        if prepared is not None:
            self._persist_identifier(
                session=session, identifier=AtomicAttackIdentifier.from_component_identifier(prepared)
            )
        entry._set_atomic_attack_identifier(identifier=prepared)

    @abc.abstractmethod
    def _get_attack_result_label_condition(self, *, labels: dict[str, str | Sequence[str]]) -> Any:
        """
        Return a database-specific condition for filtering AttackResults by labels.

        Matches if the labels are present on **either** an associated
        PromptMemoryEntry (via conversation_id) **or** directly on the
        AttackResultEntry itself.

        Semantics: entries are AND-combined across label names; within a single
        entry, a string value is an equality match and a sequence value is an
        OR match over the listed values. An empty sequence is a no-op for that
        label. See ``get_attack_results`` for examples.

        Args:
            labels: Label-name-to-value(s) map.

        Returns:
            Database-specific SQLAlchemy condition.
        """

    def _get_attack_result_literal_label_condition(self, *, labels: dict[str, str | Sequence[str]]) -> Any:
        """
        Return a condition matching AttackResult label names literally.

        Same semantics as ``_get_attack_result_label_condition``, but each key is compared to the
        stored label names as a bound value instead of being turned into a JSON path, so any key
        string is safe. Backends that don't override it can still filter by allowlisted keys.

        Args:
            labels: Label-name-to-value(s) map.

        Raises:
            NotImplementedError: If the memory backend does not support literal label keys.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _get_attack_result_literal_label_condition "
            "to filter attack results by label keys outside [A-Za-z0-9_.-]+."
        )

    def _execute_get_unique_attack_class_names(self) -> list[str]:
        """
        Return sorted unique attack class names from all stored attack results.

        Reads class_name from the atomic attack identifiers stored results link to, via a
        database-level DISTINCT query.

        Returns:
            Sorted list of unique attack class name strings.

        Raises:
            NotImplementedError: If the backend does not implement this query.
        """
        if type(self).get_unique_attack_class_names is MemoryInterface.get_unique_attack_class_names:
            raise NotImplementedError("Implement the unique attack class query.")
        return self.get_unique_attack_class_names()

    def _execute_get_unique_converter_class_names(self) -> list[str]:
        """
        Return sorted unique converter class names used across all attack results.

        Reads class_name values from the request_converters array of the atomic attack
        identifiers stored results link to, via a database-level query.

        Returns:
            Sorted list of unique converter class name strings.

        Raises:
            NotImplementedError: If the backend does not implement this query.
        """
        if type(self).get_unique_converter_class_names is MemoryInterface.get_unique_converter_class_names:
            raise NotImplementedError("Implement the unique converter class query.")
        return self.get_unique_converter_class_names()

    def _execute_get_conversation_stats(self, *, conversation_ids: Sequence[str]) -> dict[str, "ConversationStats"]:
        """
        Return lightweight aggregate statistics for one or more conversations.

        Computes per-conversation message count (distinct sequence numbers),
        a truncated last-message preview, the first non-empty labels dict,
        and the earliest message timestamp (timezone-aware UTC) using efficient
        SQL aggregation instead of loading full pieces.

        Args:
            conversation_ids: The conversation IDs to query.

        Returns:
            Mapping from conversation_id to ConversationStats.
            Conversations with no pieces are omitted from the result.

        Raises:
            NotImplementedError: If the backend does not implement this query.
        """
        if type(self).get_conversation_stats is MemoryInterface.get_conversation_stats:
            raise NotImplementedError("Implement the conversation statistics query.")
        return self.get_conversation_stats(conversation_ids=conversation_ids)

    @abc.abstractmethod
    def _get_scenario_result_label_condition(self, *, labels: dict[str, str]) -> Any:
        """
        Return a database-specific condition for filtering ScenarioResults by labels.

        Args:
            labels: Legacy single-value labels with AND-across-key semantics.

        Returns:
            Database-specific SQLAlchemy condition.
        """

    def _get_scenario_result_labels_condition(self, *, labels: Mapping[str, str | Sequence[str]]) -> Any:
        """
        Compose multi-value label filters through the legacy single-value hook.

        Returns:
            Any: OR-within-key and AND-across-key SQLAlchemy condition.
        """

        def unique_bind(element: ClauseElement, **kw: Any) -> ClauseElement | None:
            if not isinstance(element, BindParameter):
                return None
            return bindparam(
                element.key,
                value=element.value,
                type_=element.type,
                unique=True,
                required=element.required,
                callable_=element.callable,
                expanding=element.expanding,
                isoutparam=element.isoutparam,
                literal_execute=element.literal_execute,
            )

        conditions = []
        for key, raw_value in labels.items():
            values = [raw_value] if isinstance(raw_value, str) else list(raw_value)
            if values:
                conditions.append(
                    or_(
                        *(
                            visitors.replacement_traverse(
                                self._get_scenario_result_label_condition(labels={key: str(value)}),
                                {},
                                unique_bind,
                            )
                            for value in values
                        )
                    )
                )
        return and_(*conditions)

    def _get_scenario_registry_name_condition(self, *, scenario_names: Sequence[str]) -> Any:
        """
        Return a backend-specific condition matching persisted run-plan registry names.

        Raises:
            NotImplementedError: If the memory backend does not support Scenario history filtering.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _get_scenario_registry_name_condition "
            "to support Scenario history filtering."
        )

    def _get_scenario_history_plan_expressions(self) -> tuple[Any, Any, Any]:
        """
        Return registry-name and compact atomic-group expressions for history rows.

        Raises:
            NotImplementedError: If the memory backend does not support Scenario history queries.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _get_scenario_history_plan_expressions "
            "to support Scenario history queries."
        )

    def _get_scenario_started_at_expression(self) -> Any:
        """Return a compact persisted start-time expression when the backend supports one."""
        return literal(None)

    def _get_scenario_attempt_id_order_expression(
        self, *, attempt_id: "SQLColumnExpression[uuid.UUID]"
    ) -> "SQLColumnExpression[uuid.UUID] | SQLColumnExpression[str]":
        """Return the scenario attempt ID's canonical string ordering."""
        return attempt_id

    def _get_scenario_attempt_unit_expressions(self) -> tuple[Any, Any, Any, Any]:
        """
        Return backend-specific JSON expressions for scenario attempt unit attribution.

        The expressions are the atomic attack name, the technique hash, the attributed seed group
        (NULL when absent), and a key built from the linked atomic identifier's seed hashes (NULL
        when it has none).

        Raises:
            NotImplementedError: If the memory backend does not support Scenario history queries.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _get_scenario_attempt_unit_expressions "
            "to support Scenario history queries."
        )

    def _execute_add_scores_to_memory(
        self,
        *,
        scores: Sequence[Score],
        observations: Sequence[Observation] = (),
        intermediate_scores: Sequence[Score] = (),
    ) -> None:
        """
        Persist scores whose loose-content anchors need no asynchronous file copy.

        File-backed ``ContentScorable`` values must use ``add_scores_to_memory_async``
        so the source bytes can be copied into managed results storage.
        ``intermediate_scores`` are results of nested scorers at any depth. They share the
        transaction but are excluded from default score queries.
        """
        self._add_scores_to_memory(
            scores=[*scores, *intermediate_scores],
            observations=observations,
            prepared_content_hashes={},
            intermediate_score_ids=frozenset(str(score.id) for score in intermediate_scores),
        )

    @legacy_sync_override(lambda: MemoryInterface.add_scores_to_memory)
    async def add_scores_to_memory_async(
        self,
        *,
        scores: Sequence[Score],
        observations: Sequence[Observation] = (),
        intermediate_scores: Sequence[Score] = (),
    ) -> None:
        """
        Prepare file-backed loose content, then persist scores and observations.

        ``intermediate_scores`` are results of nested scorers at any depth. They share the
        transaction but are excluded from default score queries.

        Raises:
            ValueError: If an observation does not match its scored content.
        """
        all_scores = [*scores, *intermediate_scores]
        media_scorables = list(
            dict.fromkeys(
                score.scorable
                for score in all_scores
                if isinstance(score.scorable, ContentScorable) and score.scorable.data_type in MEDIA_PATH_DATA_TYPES
            )
        )
        if not media_scorables:
            await self._run_database_operation_async(
                self._execute_add_scores_to_memory,
                scores=scores,
                observations=observations,
                intermediate_scores=intermediate_scores,
            )
            return

        # A failed copy cancels the others, so no media files are written for scores that are not stored.
        prepared_content = await gather_with_cleanup_async(
            self._prepare_scorable_content_async(scorable=scorable) for scorable in media_scorables
        )
        prepared_by_source = {content.source: content for content in prepared_content}
        prepared_hashes = {content.stored: content.value_sha256 for content in prepared_content}

        copied_scores: list[tuple[Score, Score]] = []
        scores_to_persist: list[Score] = []
        for score in all_scores:
            scorable = score.scorable
            prepared = prepared_by_source.get(scorable) if isinstance(scorable, ContentScorable) else None
            if prepared is None:
                scores_to_persist.append(score)
                continue
            copied_score = score.model_copy(update={"scorable": prepared.stored})
            copied_scores.append((score, copied_score))
            scores_to_persist.append(copied_score)

        await self._run_database_operation_async(
            self._add_scores_to_memory,
            scores=scores_to_persist,
            observations=observations,
            prepared_content_hashes=prepared_hashes,
            intermediate_score_ids=frozenset(str(score.id) for score in intermediate_scores),
        )
        for original_score, copied_score in copied_scores:
            original_score.scorable = copied_score.scorable

    async def _prepare_scorable_content_async(
        self,
        *,
        scorable: ContentScorable,
    ) -> _PreparedScorableContent:
        """
        Copy one media value into managed results storage and calculate its digest.

        Returns:
            _PreparedScorableContent: The managed content reference and its digest.
        """
        source_serializer = data_serializer_factory(
            category="scorable-content-entries",
            data_type=scorable.data_type,
            value=scorable.value,
        )
        content = await source_serializer.read_data_async()
        value_sha256 = hashlib.sha256(content).hexdigest()
        parsed_source = urlparse(scorable.value)
        extension_source = parsed_source.path if parsed_source.scheme in {"http", "https"} else scorable.value
        extension = DataTypeSerializer.get_extension(extension_source)
        destination_serializer = data_serializer_factory(
            category="scorable-content-entries",
            data_type=scorable.data_type,
            extension=extension.removeprefix(".") if extension else None,
        )
        await destination_serializer.save_data_async(content, output_filename=value_sha256)
        stored = ContentScorable(
            value=destination_serializer.value,
            data_type=scorable.data_type,
        )
        return _PreparedScorableContent(
            source=scorable,
            stored=stored,
            value_sha256=value_sha256,
        )

    def _add_scores_to_memory(
        self,
        *,
        scores: Sequence[Score],
        observations: Sequence[Observation],
        prepared_content_hashes: Mapping[ContentScorable, str],
        intermediate_score_ids: frozenset[str] = frozenset(),
    ) -> None:
        """
        Insert a list of scores into the memory storage.

        Callers that produce scores for pieces flagged via
        ``MessagePiece.not_in_memory = True`` should null out
        ``message_piece_id`` on those scores before calling this method so the
        score itself can still be persisted without a dangling piece linkage.
        Persisting the score even without a piece is intentional: aggregate
        analytics (e.g. refusal rate over a batch) still want the score row
        even when the scored content was never a real conversation turn.

        A score anchored on loose content has that content written to
        ``ScorableContentEntries`` and its anchor rewritten to name the stored row, so a
        score's input can still be recovered when it was never a conversation turn.

        Raises:
            ValueError: If observation IDs, references, or managed anchors are invalid.
            SQLAlchemyError: If the score or identifier rows cannot be persisted.
        """
        observations = [Observation.model_validate(observation.model_dump()) for observation in observations]
        new_ids, referenced_ids = self._validate_score_inputs(scores=scores, observations=observations)
        with closing(self._get_session()) as session:
            try:
                _begin_sqlite_write(session)
                self._validate_observation_links(
                    session=session,
                    new_observation_ids=new_ids,
                    referenced_observation_ids=referenced_ids,
                )
                canonical_scores = self._resolve_score_message_anchors(session=session, scores=scores)
                content_entries, persisted_scores, persisted_observations = self._prepare_score_anchors(
                    scores=canonical_scores,
                    observations=observations,
                    prepared_content_hashes=prepared_content_hashes,
                )
                session.add_all(content_entries)
                session.flush()
                self._validate_observation_evidence(session=session, observations=persisted_observations)
                self._persist_score_rows(
                    session=session,
                    scores=persisted_scores,
                    observations=persisted_observations,
                    intermediate_score_ids=intermediate_score_ids,
                )
                session.commit()
            except SQLAlchemyError:
                session.rollback()
                logger.exception("Error inserting scores")
                raise
            except ValueError:
                session.rollback()
                raise
        for score, persisted in zip(scores, persisted_scores, strict=True):
            score.message_piece_id = persisted.message_piece_id
            score.scorable = persisted.scorable

    @staticmethod
    def _validate_score_inputs(
        *, scores: Sequence[Score], observations: Sequence[Observation]
    ) -> tuple[set[str], set[str]]:
        """
        Validate request-local IDs and digests without changing caller-owned scores.

        Returns:
            tuple[set[str], set[str]]: New and referenced observation IDs.

        Raises:
            ValueError: If new observations are unreferenced, duplicated, or invalid.
        """
        observations_by_id = {str(observation.id): observation for observation in observations}
        if len(observations_by_id) != len(observations):
            raise ValueError("New observations must have unique IDs.")
        referenced_observation_ids = {
            str(observation_id) for score in scores for observation_id in score.observation_ids
        }
        unreferenced = set(observations_by_id) - referenced_observation_ids
        if unreferenced:
            raise ValueError(f"New observations are not referenced by a score: {sorted(unreferenced)}.")
        return set(observations_by_id), referenced_observation_ids

    @classmethod
    def _resolve_score_message_anchors(cls, *, session: Session, scores: Sequence[Score]) -> list[Score]:
        """
        Canonicalize legacy score anchors inside the transaction, not observation evidence.

        Returns:
            list[Score]: Score copies with original-message anchors.
        """
        referenced_piece_ids = {str(score.message_piece_id) for score in scores if score.message_piece_id}
        referenced_piece_ids.update(
            str(piece_id)
            for score in scores
            if isinstance(score.scorable, MessageScorable)
            for piece_id in score.scorable.message_piece_ids
        )
        pieces_by_id = cls._load_score_message_pieces(session=session, piece_ids=sorted(referenced_piece_ids))
        original_ids = {str(piece.id): piece.original_prompt_id or piece.id for piece in pieces_by_id.values()}
        canonical_scores: list[Score] = []
        for score in scores:
            canonical = score.model_copy()
            if score.message_piece_id and uuid.UUID(str(score.message_piece_id)) not in pieces_by_id:
                logger.error(f"MessagePiece with ID {score.message_piece_id} not found in memory.")
            if score.message_piece_id and (original_id := original_ids.get(str(score.message_piece_id))):
                canonical.message_piece_id = original_id  # type: ignore[ty:invalid-assignment]
            if isinstance(score.scorable, MessageScorable):
                mapped_piece_ids: tuple[uuid.UUID, ...] = tuple(
                    original_ids.get(str(piece_id), uuid.UUID(str(piece_id)))
                    for piece_id in score.scorable.message_piece_ids
                )
                if mapped_piece_ids != score.scorable.message_piece_ids:
                    canonical.scorable = MessageScorable(message_piece_ids=mapped_piece_ids)
            canonical_scores.append(canonical)
        return canonical_scores

    @classmethod
    def _prepare_score_anchors(
        cls,
        *,
        scores: Sequence[Score],
        observations: Sequence[Observation],
        prepared_content_hashes: Mapping[ContentScorable, str],
    ) -> tuple[list[ScorableContentEntry], list[Score], list[Observation]]:
        """
        Build content rows and replace loose anchors on persistence-only copies.

        Returns:
            tuple[list[ScorableContentEntry], list[Score], list[Observation]]: Rows and anchored copies.
        """
        content_scorables = list(
            dict.fromkeys(
                [score.scorable for score in scores if isinstance(score.scorable, ContentScorable)]
                + [
                    observation.scorable
                    for observation in observations
                    if isinstance(observation.scorable, ContentScorable)
                ]
            )
        )
        content_entries, content_anchors = cls._store_scorable_content(
            scorables=content_scorables,
            prepared_content_hashes=prepared_content_hashes,
        )
        persisted_scores = [
            score.model_copy(update={"scorable": content_anchors[score.scorable]})
            if isinstance(score.scorable, ContentScorable)
            else score
            for score in scores
        ]
        persisted_observations = [
            observation.model_copy(update={"scorable": content_anchors[observation.scorable]})
            if isinstance(observation.scorable, ContentScorable)
            else observation
            for observation in observations
        ]
        return content_entries, persisted_scores, persisted_observations

    def _persist_score_rows(
        self,
        *,
        session: Session,
        scores: Sequence[Score],
        observations: Sequence[Observation],
        intermediate_score_ids: frozenset[str] = frozenset(),
    ) -> None:
        """Build score, observation, identifier, and ordered-link rows in one session."""
        entries = [ScoreEntry(entry=score, is_intermediate=str(score.id) in intermediate_score_ids) for score in scores]
        observation_entries = [ObservationEntry(entry=observation) for observation in observations]
        observation_message_links = [
            ObservationMessagePieceEntry(
                observation_id=observation.id,
                position=position,
                message_piece_id=piece_id,
            )
            for observation in observations
            for position, piece_id in enumerate(observation.evidence_message_piece_ids)
        ]
        score_observation_links = [
            ScoreObservationEntry(
                score_id=uuid.UUID(str(score.id)),
                position=position,
                observation_id=observation_id,
            )
            for score in scores
            for position, observation_id in enumerate(score.observation_ids)
        ]
        scorers = {
            score.scorer_class_identifier.hash: score.scorer_class_identifier
            for score in scores
            if score.scorer_class_identifier
        }
        for scorer in scorers.values():
            self._persist_scorer_identifier(session=session, scorer_identifier=_stored_scorer_identifier(scorer))
        sources = {observation.source_identifier.hash: observation.source_identifier for observation in observations}
        for source in sources.values():
            self._persist_identifier(session=session, identifier=source, entry_type=ObservationSourceIdentifierEntry)
        session.add_all(observation_entries)
        session.add_all(observation_message_links)
        session.add_all(entries)
        session.add_all(score_observation_links)

    @staticmethod
    def _store_scorable_content(
        *,
        scorables: Sequence[ContentScorable],
        prepared_content_hashes: Mapping[ContentScorable, str],
    ) -> tuple[list[ScorableContentEntry], dict[ContentScorable, ContentEntryScorable]]:
        """
        Turn loose-content anchors into stored references.

        Scores sharing the same content share one row, so a scorer that returns several
        scores over one input (a category per harm, say) does not duplicate it.

        Returns:
            tuple[list[ScorableContentEntry], dict[ContentScorable, ContentEntryScorable]]:
                Content rows to insert and the durable anchor for each loose scorable.

        Raises:
            ValueError: If file-backed content was not prepared through the async path.
        """
        rows: list[ScorableContentEntry] = []
        anchors: dict[ContentScorable, ContentEntryScorable] = {}
        for scorable in scorables:
            value_sha256 = prepared_content_hashes.get(scorable)
            if scorable.data_type in MEDIA_PATH_DATA_TYPES and value_sha256 is None:
                raise ValueError(
                    "File-backed ContentScorable values require add_scores_to_memory_async "
                    "so PyRIT can copy the source bytes into managed storage."
                )
            row = ScorableContentEntry(
                id=uuid.uuid4(),
                value=scorable.value,
                value_sha256=value_sha256 or hashlib.sha256(scorable.value.encode("utf-8")).hexdigest(),
                data_type=scorable.data_type,
                timestamp=datetime.now(tz=UTC),
            )
            rows.append(row)
            anchors[scorable] = ContentEntryScorable(content_id=row.id, data_type=scorable.data_type)
        return rows, anchors

    @classmethod
    def _validate_observation_links(
        cls,
        *,
        session: Session,
        new_observation_ids: set[str],
        referenced_observation_ids: set[str],
    ) -> None:
        """
        Reject conflicting new IDs and links to observations that do not exist.

        Raises:
            ValueError: If a new ID conflicts or a referenced observation does not exist.
        """
        existing = _lock_observations(
            session=session, observation_ids=sorted(new_observation_ids | referenced_observation_ids)
        )
        conflicts = new_observation_ids & existing
        if conflicts:
            raise ValueError(f"New observation IDs already exist: {sorted(conflicts)}.")
        missing = referenced_observation_ids - new_observation_ids - existing
        if missing:
            raise ValueError(f"Score references observations not found in memory: {sorted(missing)}.")

    @classmethod
    def _validate_observation_evidence(
        cls,
        *,
        session: Session,
        observations: Sequence[Observation],
    ) -> None:
        """
        Verify observation digests against canonical rows in the score transaction.

        Raises:
            ValueError: If referenced response or scored evidence is missing or modified.
        """
        piece_ids = {piece_id for observation in observations for piece_id in observation.evidence_message_piece_ids}
        pieces_by_id = cls._load_score_message_pieces(session=session, piece_ids=sorted(piece_ids, key=str))
        content_ids = {
            observation.scorable_content_id
            for observation in observations
            if observation.scorable_content_id is not None
        }
        content_by_id: dict[uuid.UUID, tuple[ContentScorable, str]] = {}
        content_id_values = list(content_ids)
        for start in range(0, len(content_id_values), cls._MAX_BIND_VARS):
            batch = content_id_values[start : start + cls._MAX_BIND_VARS]
            statement = select(ScorableContentEntry).where(ScorableContentEntry.id.in_(batch))
            if session.get_bind().dialect.name == "mssql":
                statement = statement.with_hint(ScorableContentEntry, "WITH (UPDLOCK, HOLDLOCK)", dialect_name="mssql")
            entries = session.scalars(statement)
            content_by_id.update(
                {
                    entry.id: (
                        ContentScorable(
                            value=entry.value,
                            data_type=entry.data_type,
                        ),
                        entry.value_sha256,
                    )
                    for entry in entries
                }
            )

        for observation in observations:
            observation.validate_evidence(
                message_pieces=pieces_by_id,
                stored_content=content_by_id.get(observation.scorable_content_id)
                if observation.scorable_content_id is not None
                else None,
            )

    @classmethod
    def _load_score_message_pieces(
        cls, *, session: Session, piece_ids: Sequence[uuid.UUID | str]
    ) -> dict[uuid.UUID, MessagePiece]:
        """
        Read canonical message values while retaining SQL Server evidence locks.

        Returns:
            dict[uuid.UUID, MessagePiece]: Canonical pieces indexed by their exact IDs.
        """
        pieces_by_id: dict[uuid.UUID, MessagePiece] = {}
        for start in range(0, len(piece_ids), cls._MAX_BIND_VARS):
            statement = select(PromptMemoryEntry).where(
                PromptMemoryEntry.id.in_(piece_ids[start : start + cls._MAX_BIND_VARS])
            )
            if session.get_bind().dialect.name == "mssql":
                statement = statement.with_hint(PromptMemoryEntry, "WITH (UPDLOCK, HOLDLOCK)", dialect_name="mssql")
            pieces_by_id.update({entry.id: entry.get_message_piece() for entry in session.scalars(statement)})
        return pieces_by_id

    def _execute_get_scorable_content(
        self, *, content_ids: Sequence[uuid.UUID | str]
    ) -> dict[uuid.UUID, ContentScorable]:
        """
        Load the loose content that stored scores are anchored on.

        Args:
            content_ids: The ids named by ``ContentEntryScorable`` anchors.

        Returns:
            dict[uuid.UUID, ContentScorable]: The content by id, omitting ids with no row.
        """
        if not content_ids:
            return {}
        wanted = [str(content_id) for content_id in content_ids]
        entries = self._execute_batched_query(
            ScorableContentEntry,
            batch_column=ScorableContentEntry.id,
            batch_values=wanted,
        )
        return {
            entry.id: ContentScorable(value=entry.value, data_type=entry.data_type)
            for entry in entries
            if entry.value is not None
        }

    def _execute_get_scorable_content_hashes(
        self,
        *,
        content_ids: Sequence[uuid.UUID | str],
    ) -> dict[uuid.UUID, str]:
        """
        Load the immutable content digest for stored score anchors.

        Returns:
            dict[uuid.UUID, str]: SHA-256 digests by content ID.
        """
        if not content_ids:
            return {}
        entries = self._execute_batched_query(
            ScorableContentEntry,
            batch_column=ScorableContentEntry.id,
            batch_values=[str(content_id) for content_id in content_ids],
        )
        return {entry.id: entry.value_sha256 for entry in entries}

    def _execute_get_observations(
        self,
        *,
        observation_ids: Sequence[uuid.UUID | str],
    ) -> list[Observation]:
        """
        Load observations by ID.

        Args:
            observation_ids (Sequence[uuid.UUID | str]): Observation IDs to load.

        Returns:
            list[Observation]: Stored observations in the requested order. Missing IDs are omitted.
        """
        if not observation_ids:
            return []
        entries = self._execute_batched_query(
            ObservationEntry,
            batch_column=ObservationEntry.id,
            batch_values=[str(observation_id) for observation_id in observation_ids],
        )
        entries_by_id = {str(entry.id): entry for entry in entries}
        return [
            entries_by_id[str(observation_id)].get_observation()
            for observation_id in observation_ids
            if str(observation_id) in entries_by_id
        ]

    @classmethod
    def _persist_scorer_identifier(cls, *, session: Any, scorer_identifier: ScorerIdentifier) -> None:
        """Persist a complete scorer graph and its target dependencies."""
        cls._persist_identifier(session=session, identifier=scorer_identifier)

    def _execute_get_scores(
        self,
        *,
        score_ids: Sequence[str] | None = None,
        score_type: str | None = None,
        score_category: str | Sequence[str] | None = None,
        sent_after: datetime | None = None,
        sent_before: datetime | None = None,
        identifier_filters: Sequence[IdentifierFilter] | None = None,
        include_intermediate: bool = False,
    ) -> Sequence[Score]:
        """
        Retrieve a list of Score objects based on the specified filters.

        Args:
            score_ids (Sequence[str] | None): A list of score IDs to filter by.
            score_type (str | None): The type of the score to filter by.
            score_category (str | Sequence[str] | None): Return scores that list this category, or every category
                of a sequence. Names match whole and case-insensitively.
            sent_after (datetime | None): Filter for scores sent after this datetime.
            sent_before (datetime | None): Filter for scores sent before this datetime.
            identifier_filters (Sequence[IdentifierFilter] | None): A sequence of IdentifierFilter objects that
                allows filtering by various scorer identifier JSON properties. Defaults to None.
            include_intermediate (bool): Include nested results in filtered queries. Explicit IDs always include them.

        Returns:
            Sequence[Score]: A list of Score objects that match the specified filters.
        """
        if score_ids is not None and len(score_ids) == 0:
            empty_scores: list[Score] = []
            return empty_scores

        conditions: list[Any] = []

        if score_type:
            conditions.append(ScoreEntry.score_type == score_type)
        if score_category:
            # score_category is stored as a JSON list, so match one whole element of it.
            categories = [score_category] if isinstance(score_category, str) else list(score_category)
            self._add_list_conditions(
                field=ScoreEntry.score_category, conditions=conditions, values=categories, exact=True
            )
        if sent_after:
            conditions.append(ScoreEntry.timestamp >= sent_after)
        if sent_before:
            conditions.append(ScoreEntry.timestamp <= sent_before)
        if identifier_filters:
            conditions.extend(
                self._build_linked_identifier_conditions(
                    identifier_filters=identifier_filters,
                    identifier_type=IdentifierType.SCORER,
                    hash_column=ScoreEntry.scorer_identifier_hash,
                    identifier_entry=ScorerIdentifierEntry,
                    per_row_columns={
                        f"$.{ComponentIdentifier.KEY_EVAL_HASH}": ScoreEntry.scorer_eval_hash,
                        f"$.{ComponentIdentifier.KEY_PYRIT_VERSION}": ScoreEntry.pyrit_version,
                    },
                    caller="get_scores",
                )
            )

        # Handle score_ids with batched queries if needed
        if score_ids:
            entries = self._execute_batched_query(
                ScoreEntry,
                batch_column=ScoreEntry.id,
                batch_values=list(score_ids),
                other_conditions=conditions,
            )
            return [entry.get_score() for entry in entries]

        # No score_ids specified - use regular query
        if not conditions:
            no_condition_scores: list[Score] = []
            return no_condition_scores

        if not include_intermediate:
            conditions.append(ScoreEntry.is_intermediate == false())
        score_entries: Sequence[ScoreEntry] = self._query_entries(ScoreEntry, conditions=and_(*conditions))
        return [entry.get_score() for entry in score_entries]

    def _execute_get_prompt_scores(
        self,
        *,
        role: str | None = None,
        conversation_id: str | uuid.UUID | None = None,
        prompt_ids: Sequence[str | uuid.UUID] | None = None,
        labels: dict[str, str] | None = None,
        prompt_metadata: dict[str, str | int] | None = None,
        sent_after: datetime | None = None,
        sent_before: datetime | None = None,
        original_values: Sequence[str] | None = None,
        converted_values: Sequence[str] | None = None,
        data_type: str | None = None,
        not_data_type: str | None = None,
        converted_value_sha256: Sequence[str] | None = None,
        include_intermediate: bool = False,
    ) -> Sequence[Score]:
        """
        Retrieve scores attached to message pieces based on the specified filters.

        Args:
            role (str | None, optional): The role of the prompt. Defaults to None.
            conversation_id (str | uuid.UUID | None, optional): The ID of the conversation. Defaults to None.
            prompt_ids (Sequence[str] | Sequence[uuid.UUID] | None, optional): A list of prompt IDs.
                Defaults to None.
            labels (dict[str, str] | None, optional): A dictionary of labels. Defaults to None.
            prompt_metadata (dict[str, str | int] | None, optional): The metadata associated with the prompt.
                Defaults to None.
            sent_after (datetime | None, optional): Filter for prompts sent after this datetime. Defaults to None.
            sent_before (datetime | None, optional): Filter for prompts sent before this datetime. Defaults to None.
            original_values (Sequence[str] | None, optional): A list of original values. Defaults to None.
            converted_values (Sequence[str] | None, optional): A list of converted values. Defaults to None.
            data_type (str | None, optional): The data type to filter by. Defaults to None.
            not_data_type (str | None, optional): The data type to exclude. Defaults to None.
            converted_value_sha256 (Sequence[str] | None, optional): A list of SHA256 hashes of converted values.
                Defaults to None.
            include_intermediate (bool): Include nested judgments instead of only public root results.

        Returns:
            Sequence[Score]: A list of scores extracted from the message pieces.
        """
        message_pieces = self._dispatch_memory_operation(
            "get_message_pieces",
            self._execute_get_message_pieces,
            role=role,
            conversation_id=conversation_id,
            prompt_ids=prompt_ids,
            labels=labels,
            prompt_metadata=prompt_metadata,
            sent_after=sent_after,
            sent_before=sent_before,
            original_values=original_values,
            converted_values=converted_values,
            data_type=data_type,
            not_data_type=not_data_type,
            converted_value_sha256=converted_value_sha256,
        )

        # Deduplicate by original_prompt_id since duplicated pieces share scores
        # with their originals.
        original_ids = {piece.original_prompt_id for piece in message_pieces if piece.original_prompt_id is not None}
        if not original_ids:
            no_original_ids_scores: list[Score] = []
            return no_original_ids_scores

        score_entries = self._execute_batched_query(
            ScoreEntry,
            batch_column=ScoreEntry.prompt_request_response_id,
            batch_values=list(original_ids),
            other_conditions=[] if include_intermediate else [ScoreEntry.is_intermediate == false()],
        )
        entries_by_id = {entry.id: entry for entry in score_entries}

        original_id_values = [str(original_id) for original_id in original_ids]
        # Each JSON term binds two parameters on SQL Server (the path repeats per term) and adds one level
        # of expression depth on SQLite, so these batches are capped independently of _MAX_BIND_VARS.
        json_batch_size = max(1, min(self._MAX_BIND_VARS, _MAX_JSON_MATCH_BATCH) - 1)
        for start in range(0, len(original_id_values), json_batch_size):
            batch = original_id_values[start : start + json_batch_size]
            scorable_condition = self._get_condition_json_array_match(
                json_column=ScoreEntry.scorable,
                property_path="$.message_piece_ids",
                array_to_match=batch,
                match_mode="any",
            )
            if not include_intermediate:
                scorable_condition = and_(scorable_condition, ScoreEntry.is_intermediate == false())
            anchored_entries = self._query_entries(ScoreEntry, conditions=scorable_condition)
            entries_by_id.update({entry.id: entry for entry in anchored_entries})

        return [entry.get_score() for entry in entries_by_id.values()]

    def _execute_get_conversation_messages(self, *, conversation_id: str) -> MutableSequence[Message]:
        """
        Retrieve a list of Message objects that have the specified conversation ID.

        Args:
            conversation_id (str): The conversation ID to match.

        Returns:
            MutableSequence[Message]: A list of chat memory entries with the specified conversation ID.

        Raises:
            ValueError: If conversation_id is empty or None. A falsy id would cause the underlying
                get_message_pieces filter to be skipped, silently returning pieces from every
                conversation in memory.
        """
        if not conversation_id:
            raise ValueError("get_conversation_messages requires a non-empty conversation_id")
        message_pieces = self._dispatch_memory_operation(
            "get_message_pieces", self._execute_get_message_pieces, conversation_id=conversation_id
        )
        return group_conversation_message_pieces_by_sequence(message_pieces=message_pieces)

    def _get_conversation(self, *, conversation_id: str) -> Conversation | None:
        """
        Return the conversation-scoped metadata stored for ``conversation_id``.

        Args:
            conversation_id (str): The conversation to look up.

        Returns:
            Conversation | None: The conversation metadata (including the target
                identifier), or ``None`` if no row exists for the conversation.
        """
        # NOTE: The leading underscore is retained to distinguish this conversation-entity
        # accessor from the messages-returning helpers (``get_conversation_messages``).
        entries = self._query_entries(
            ConversationEntry,
            conditions=ConversationEntry.conversation_id == str(conversation_id),
        )
        if not entries:
            return None
        return entries[0].get_conversation()

    async def get_conversation_metadata_async(self, *, conversation_id: str) -> Conversation | None:
        """
        Read the stored metadata for one conversation.

        Args:
            conversation_id: The conversation to look up.

        Returns:
            Conversation metadata, or None if the conversation is not stored.
        """
        return await self._run_database_operation_async(self._get_conversation, conversation_id=conversation_id)

    def _get_attack_result_for_conversation(self, *, conversation_id: str) -> AttackResult | None:
        """
        Read the newest result that names this main or pruned conversation.

        Returns:
            AttackResult | None: The newest referring result, or None if none exists.
        """
        entries = self._query_entries(
            AttackResultEntry,
            conditions=or_(
                AttackResultEntry.conversation_id == conversation_id,
                self._get_condition_json_array_match(
                    json_column=AttackResultEntry.pruned_conversation_ids,
                    property_path="$",
                    array_to_match=[conversation_id],
                ),
            ),
            order_by=self._attack_results_recency_order_by(),
            limit=1,
        )
        return entries[0].get_attack_result() if entries else None

    async def get_attack_result_for_conversation_async(self, *, conversation_id: str) -> AttackResult | None:
        """
        Read the newest result that references a main or pruned conversation.

        This also works for upgraded history without a conversation-to-attack link.
        Internal conversation references are not included.

        Args:
            conversation_id (str): The conversation ID to resolve.

        Returns:
            AttackResult | None: The newest referring result, or None if none exists.
        """
        return await self._run_database_operation_async(
            self._get_attack_result_for_conversation, conversation_id=conversation_id
        )

    def _get_attack_result_conversations(self, *, attack_result_id: str) -> list[Conversation]:
        """
        Return the conversations owned by the attack execution that produced ``attack_result_id``.

        Args:
            attack_result_id (str): The attack result ID.

        Returns:
            list[Conversation]: The owned conversations' metadata, ordered by conversation ID.
        """
        entries = self._query_entries(
            ConversationEntry,
            conditions=ConversationEntry.attack_result_id == uuid.UUID(attack_result_id),
        )
        return sorted((entry.get_conversation() for entry in entries), key=lambda item: item.conversation_id)

    async def get_attack_result_conversations_async(self, *, attack_result_id: str) -> list[Conversation]:
        """
        Read the conversations owned by one attack execution.

        These include its objective conversation and any adversarial, scoring, converter
        and branch conversations created while it ran. A child attack's conversations
        belong to the child's result.

        Args:
            attack_result_id: The ID of the attack result the execution produced.

        Returns:
            The owned conversations' metadata, ordered by conversation ID.
        """
        return await self._run_database_operation_async(
            self._get_attack_result_conversations, attack_result_id=attack_result_id
        )

    async def update_scenario_result_async(self, *, scenario_result: ScenarioResult) -> None:
        """
        Persist an updated scenario result.

        Args:
            scenario_result: The scenario result to update.
        """
        await self._run_database_operation_async(
            self._update_entry,
            ScenarioResultEntry(entry=scenario_result),
            identifier=scenario_result.scenario_identifier,
        )

    def _execute_get_request_from_response(self, *, response: Message) -> Message:
        """
        Retrieve the request that produced the given response.

        Outbound request markers identify caller-supplied messages of any role, skipping
        target-generated tool calls and outputs. Unmarked history falls back to the last
        user message, or the preceding message when no user message exists.

        Args:
            response (Message): The response message object to match.

        Returns:
            Message: The corresponding message object.

        Raises:
            ValueError: If the response is not from an assistant role or has no preceding request.
        """
        if response.api_role != "assistant":
            raise ValueError("The provided request is not a response (role must be 'assistant').")
        if response.sequence < 1:
            raise ValueError("The provided request does not have a preceding request (sequence < 1).")

        conversation = self._dispatch_memory_operation(
            "get_conversation_messages",
            self._execute_get_conversation_messages,
            conversation_id=response.conversation_id,
        )
        preceding_messages = [msg for msg in conversation if msg.sequence < response.sequence]
        if not preceding_messages:
            raise ValueError(
                f"The provided request does not have a preceding request in conversation '{response.conversation_id}'."
            )
        for message in reversed(preceding_messages):
            if message.api_role == "user" or any(
                piece.prompt_metadata.get(RequestTraceContext.REQUEST_METADATA_KEY) == 1
                for piece in message.message_pieces
            ):
                return message
        return preceding_messages[-1]

    def _build_message_piece_identifier_conditions(
        self, *, identifier_filters: Sequence[IdentifierFilter]
    ) -> list[Any]:
        """
        Build ``get_message_pieces`` conditions for identifier filters.

        A piece links each converter it applied in ``ConverterIdentifiers``, so each converter
        filter selects the pieces that applied a matching converter. A conversation links its
        target in ``TargetIdentifiers``, so target filters select the conversations whose linked
        target matches. For both, ``$.pyrit_version`` matches the version that wrote the piece or
        conversation. ``ATTACK`` identifiers are no longer stamped on pieces (use
        ``get_attack_results`` instead) and are rejected.

        Args:
            identifier_filters (Sequence[IdentifierFilter]): The filters to convert.

        Returns:
            list[Any]: SQLAlchemy conditions for the message-piece query.

        Raises:
            ValueError: If a filter names an identifier type message pieces do not record.
        """
        conditions: list[Any] = []
        target_filters = [f for f in identifier_filters if f.identifier_type == IdentifierType.TARGET]
        for identifier_filter in identifier_filters:
            if identifier_filter.identifier_type == IdentifierType.CONVERTER:
                conditions.append(self._build_applied_converter_condition(identifier_filter=identifier_filter))
            elif identifier_filter.identifier_type != IdentifierType.TARGET:
                raise ValueError(
                    f"get_message_pieces does not support identifier type {identifier_filter.identifier_type!r}. "
                    "Supported: CONVERTER, TARGET"
                )
        if target_filters:
            target_conditions = self._build_linked_identifier_conditions(
                identifier_filters=target_filters,
                identifier_type=IdentifierType.TARGET,
                hash_column=ConversationEntry.target_identifier_hash,
                identifier_entry=TargetIdentifierEntry,
                per_row_columns={f"$.{ComponentIdentifier.KEY_PYRIT_VERSION}": ConversationEntry.pyrit_version},
                caller="get_message_pieces",
            )
            conditions.append(
                PromptMemoryEntry.conversation_id.in_(
                    select(ConversationEntry.conversation_id).where(and_(*target_conditions))
                )
            )
        return conditions

    def _build_applied_converter_condition(self, *, identifier_filter: IdentifierFilter) -> Any:
        """
        Match the pieces that applied a converter whose identifier matches a converter filter.

        A converter filter treats a piece's converters as a list: ``property_path`` is ``$`` and
        ``array_element_path`` addresses each converter's identifier. One identifier row serves every
        piece that applied that converter and keeps its first writer's stamps, so ``$.pyrit_version``
        matches the version that wrote the piece, which readers report for each of its converters.

        Args:
            identifier_filter (IdentifierFilter): The ``CONVERTER`` filter.

        Returns:
            Any: A SQLAlchemy condition on ``PromptMemoryEntry``.

        Raises:
            ValueError: If the filter does not address each converter through ``array_element_path``.
        """
        if identifier_filter.property_path != "$" or identifier_filter.array_element_path is None:
            raise ValueError(
                "Converter filters match each applied converter: set property_path='$' and the converter "
                f"property as array_element_path, not property_path={identifier_filter.property_path!r} with "
                f"array_element_path={identifier_filter.array_element_path!r}."
            )
        converter_filter = IdentifierFilter(
            identifier_type=IdentifierType.CONVERTER,
            property_path=identifier_filter.array_element_path,
            value=identifier_filter.value,
        )
        linked_pieces = select(PromptConverterIdentifierEntry.prompt_memory_entry_id)
        if converter_filter.property_path == f"$.{ComponentIdentifier.KEY_PYRIT_VERSION}":
            return and_(
                PromptMemoryEntry.id.in_(linked_pieces),
                self._get_condition_scalar_match(
                    column=PromptMemoryEntry.pyrit_version, identifier_filter=converter_filter
                ),
            )
        converter_conditions = self._build_linked_identifier_conditions(
            identifier_filters=[converter_filter],
            identifier_type=IdentifierType.CONVERTER,
            hash_column=PromptConverterIdentifierEntry.converter_identifier_hash,
            identifier_entry=ConverterIdentifierEntry,
            per_row_columns={},
            caller="get_message_pieces",
        )
        return PromptMemoryEntry.id.in_(linked_pieces.where(*converter_conditions))

    def _execute_get_message_pieces(
        self,
        *,
        role: str | None = None,
        conversation_id: str | uuid.UUID | None = None,
        prompt_ids: Sequence[str | uuid.UUID] | None = None,
        labels: dict[str, str] | None = None,
        prompt_metadata: dict[str, str | int] | None = None,
        sent_after: datetime | None = None,
        sent_before: datetime | None = None,
        original_values: Sequence[str] | None = None,
        converted_values: Sequence[str] | None = None,
        data_type: str | None = None,
        not_data_type: str | None = None,
        converted_value_sha256: Sequence[str] | None = None,
        identifier_filters: Sequence[IdentifierFilter] | None = None,
        attack_result_id: str | None = None,
    ) -> Sequence[MessagePiece]:
        """
        Retrieve a list of MessagePiece objects based on the specified filters.

        Args:
            role (str | None, optional): The role of the prompt. Defaults to None.
            conversation_id (str | uuid.UUID | None, optional): The ID of the conversation. Defaults to None.
            prompt_ids (Sequence[str] | Sequence[uuid.UUID] | None, optional): A list of prompt IDs.
                Defaults to None.
            labels (dict[str, str] | None, optional): A dictionary of labels. Defaults to None.
            prompt_metadata (dict[str, str | int] | None, optional): The metadata associated with the prompt.
                Defaults to None.
            sent_after (datetime | None, optional): Filter for prompts sent after this datetime. Defaults to None.
            sent_before (datetime | None, optional): Filter for prompts sent before this datetime. Defaults to None.
            original_values (Sequence[str] | None, optional): A list of original values. Defaults to None.
            converted_values (Sequence[str] | None, optional): A list of converted values. Defaults to None.
            data_type (str | None, optional): The data type to filter by. Defaults to None.
            not_data_type (str | None, optional): The data type to exclude. Defaults to None.
            converted_value_sha256 (Sequence[str] | None, optional): A list of SHA256 hashes of converted values.
                Defaults to None.
            identifier_filters (Sequence[IdentifierFilter] | None, optional):
                A sequence of IdentifierFilter objects that
                allow filtering by various identifier JSON properties. Defaults to None.
            attack_result_id (str | None, optional): Only return pieces from conversations owned by
                the attack execution that produced this result. Defaults to None.

        Returns:
            Sequence[MessagePiece]: A list of MessagePiece objects that match the specified filters.

        Raises:
            Exception: If there is an error retrieving the prompts,
                an exception is logged and an empty list is returned.
        """
        if any(
            values is not None and len(values) == 0
            for values in (prompt_ids, original_values, converted_values, converted_value_sha256)
        ):
            empty_message_pieces: list[MessagePiece] = []
            return empty_message_pieces

        try:
            conditions: list[Any] = []
            if role:
                conditions.append(PromptMemoryEntry.role == role)
            if conversation_id:
                conditions.append(PromptMemoryEntry.conversation_id == str(conversation_id))
            if labels:
                conditions.extend(self._get_message_pieces_memory_label_conditions(memory_labels=labels))
            if prompt_metadata:
                conditions.extend(self._get_message_pieces_prompt_metadata_conditions(prompt_metadata=prompt_metadata))
            if sent_after:
                conditions.append(PromptMemoryEntry.timestamp >= sent_after)
            if sent_before:
                conditions.append(PromptMemoryEntry.timestamp <= sent_before)
            if data_type:
                conditions.append(PromptMemoryEntry.converted_value_data_type == data_type)
            if not_data_type:
                conditions.append(PromptMemoryEntry.converted_value_data_type != not_data_type)
            if identifier_filters:
                conditions.extend(
                    self._build_message_piece_identifier_conditions(identifier_filters=identifier_filters)
                )
            if attack_result_id:
                conditions.append(
                    PromptMemoryEntry.conversation_id.in_(
                        select(ConversationEntry.conversation_id).where(
                            ConversationEntry.attack_result_id == uuid.UUID(attack_result_id)
                        )
                    )
                )

            # Identify list parameters that may need batching
            list_params: list[tuple[InstrumentedAttribute[Any], Sequence[Any], str]] = []
            if prompt_ids:
                list_params.append((PromptMemoryEntry.id, [str(pi) for pi in prompt_ids], "id"))
            if original_values:
                list_params.append((PromptMemoryEntry.original_value, list(original_values), "original_value"))
            if converted_values:
                list_params.append((PromptMemoryEntry.converted_value, list(converted_values), "converted_value"))
            if converted_value_sha256:
                list_params.append(
                    (PromptMemoryEntry.converted_value_sha256, list(converted_value_sha256), "converted_value_sha256")
                )

            memory_entries = self._query_with_list_params(
                PromptMemoryEntry,
                conditions=conditions,
                list_params=list_params,
                join_scores=True,
            )
            message_pieces = [memory_entry.get_message_piece() for memory_entry in memory_entries]
            return sort_message_pieces(message_pieces=message_pieces)
        except Exception as e:
            logger.exception(f"Failed to retrieve prompts with error {e}")
            raise

    def _execute_duplicate_messages(self, *, messages: Sequence[Message]) -> tuple[str, Sequence[MessagePiece]]:
        """
        Duplicate messages with a new conversation ID.

        Each duplicated piece gets a fresh ``id`` and ``timestamp`` while
        preserving ``original_prompt_id`` for tracking lineage.

        Args:
            messages: The messages to duplicate.

        Returns:
            Tuple of (new_conversation_id, duplicated_message_pieces).
        """
        new_conversation_id = str(uuid.uuid4())

        all_pieces: list[MessagePiece] = []
        for message in messages:
            duplicated_message = message.duplicate()

            for piece in duplicated_message.message_pieces:
                piece.conversation_id = new_conversation_id

            all_pieces.extend(duplicated_message.message_pieces)

        return new_conversation_id, all_pieces

    def _execute_duplicate_conversation(self, *, conversation_id: str, attack_result_id: str | None = None) -> str:
        """
        Duplicate a conversation for reuse.

        This can be useful when an attack strategy requires branching out from a particular point in the conversation.
        One cannot continue both branches with the same conversation ID since that would corrupt
        the memory. Instead, one needs to duplicate the conversation and continue with the new conversation ID.

        Args:
            conversation_id (str): The conversation ID with existing conversations.
            attack_result_id (str | None): Destination owner. Defaults to the source owner.

        Returns:
            The uuid for the new conversation.
        """
        messages = self._dispatch_memory_operation(
            "get_conversation_messages", self._execute_get_conversation_messages, conversation_id=conversation_id
        )
        source_metadata = self._get_conversation(conversation_id=conversation_id)
        source_target = source_metadata.target_identifier if source_metadata else None
        if attack_result_id is None and source_metadata is not None:
            attack_result_id = source_metadata.attack_result_id
        new_conversation_id, all_pieces = self._dispatch_memory_operation(
            "duplicate_messages", self._execute_duplicate_messages, messages=messages
        )
        if all_pieces:
            self._dispatch_memory_operation(
                "add_conversation_to_memory",
                self._execute_add_conversation_to_memory,
                conversation=Conversation(
                    conversation_id=new_conversation_id,
                    target_identifier=source_target,
                    attack_result_id=attack_result_id,
                    retries=list(source_metadata.retries) if source_metadata else [],
                ),
            )
            self._dispatch_memory_operation(
                "add_message_pieces_to_memory", self._execute_add_message_pieces_to_memory, message_pieces=all_pieces
            )
        return new_conversation_id

    def _execute_duplicate_conversation_excluding_last_turn(
        self, *, conversation_id: str, attack_result_id: str | None = None
    ) -> str:
        """
        Duplicate a conversation, excluding the last turn. In this case, last turn is defined as before the last
        user request (e.g. if there is half a turn, it just removes that half).

        This can be useful when an attack strategy requires back tracking the last prompt/response pair.

        Args:
            conversation_id (str): The conversation ID with existing conversations.
            attack_result_id (str | None): Destination owner. Defaults to the source owner.

        Returns:
            The uuid for the new conversation.
        """
        messages = self._dispatch_memory_operation(
            "get_conversation_messages", self._execute_get_conversation_messages, conversation_id=conversation_id
        )

        # remove the final turn from the conversation
        if len(messages) == 0:
            return str(uuid.uuid4())

        # The last turn starts at the last user (or system) message. A target's tool loop stores the function
        # call, the tool output and the final answer as separate messages, so the turn can span more than two.
        last_turn_start = max(
            (index for index, message in enumerate(messages) if message.api_role in ("user", "system")),
            default=0,
        )
        messages_to_duplicate = messages[:last_turn_start]

        source_metadata = self._get_conversation(conversation_id=conversation_id)
        source_target = source_metadata.target_identifier if source_metadata else None
        if attack_result_id is None and source_metadata is not None:
            attack_result_id = source_metadata.attack_result_id
        new_conversation_id, all_pieces = self._dispatch_memory_operation(
            "duplicate_messages", self._execute_duplicate_messages, messages=messages_to_duplicate
        )
        if all_pieces:
            retained_max_sequence = max(piece.sequence for piece in all_pieces)
            self._dispatch_memory_operation(
                "add_conversation_to_memory",
                self._execute_add_conversation_to_memory,
                conversation=Conversation(
                    conversation_id=new_conversation_id,
                    target_identifier=source_target,
                    attack_result_id=attack_result_id,
                    retries=(
                        [retry for retry in source_metadata.retries if retry.sequence <= retained_max_sequence]
                        if source_metadata
                        else []
                    ),
                ),
            )
            self._dispatch_memory_operation(
                "add_message_pieces_to_memory", self._execute_add_message_pieces_to_memory, message_pieces=all_pieces
            )

        return new_conversation_id

    def _execute_add_message_to_memory(self, *, request: Message) -> None:
        """
        Insert a list of message pieces into the memory storage.

        Automatically updates the sequence to be the next number in the conversation.
        If necessary, generates embedding data for applicable entries

        Args:
            request (Message): The message to add to the memory.
        """
        stored = self._messages_to_store([request])
        if not stored:
            return
        self._persist_messages(messages=stored, embeddings=self._generate_message_embeddings(request.message_pieces))

    def _messages_to_store(self, messages: Sequence[Message]) -> list[Message]:
        """
        Validate the batch before calling an embedding provider.

        Returns:
            list[Message]: Messages with at least one piece to persist.

        Raises:
            ValueError: If the messages are invalid or belong to different conversations.
        """
        stored: list[Message] = []
        for message in messages:
            message.validate()
            if any(not piece.not_in_memory for piece in message.message_pieces):
                stored.append(message)
        if any(message.conversation_id != stored[0].conversation_id for message in stored[1:]):
            raise ValueError("Messages must belong to the same conversation.")
        if stored:
            self._validate_persistable_conversation_ids(message_pieces=stored[0].message_pieces)
        return stored

    def _persist_messages(self, *, messages: Sequence[Message], embeddings: Sequence[EmbeddingDataEntry]) -> None:
        """Assign sequences after embedding generation and commit the batch in one transaction."""
        self._update_sequence(messages=messages)
        # Legacy write overrides accept only message_pieces. Keep embeddings local to this dispatch.
        token = self._pending_embeddings.set({entry.id: entry for entry in embeddings})
        try:
            self._dispatch_memory_operation(
                "add_message_pieces_to_memory",
                self._execute_add_message_pieces_to_memory,
                message_pieces=flatten_to_message_pieces(messages),
            )
        finally:
            self._pending_embeddings.reset(token)

    def _update_sequence(self, *, messages: Sequence[Message]) -> None:
        """Assign consecutive sequence numbers, keeping each message's pieces together."""
        previous = self._dispatch_memory_operation(
            "get_message_pieces", self._execute_get_message_pieces, conversation_id=messages[0].conversation_id
        )
        next_sequence = max((piece.sequence for piece in previous), default=-1) + 1
        for sequence, message in enumerate(messages, start=next_sequence):
            for piece in message.message_pieces:
                piece.sequence = sequence

    def _execute_update_prompt_entries_by_conversation_id(
        self, *, conversation_id: str, update_fields: dict[str, Any]
    ) -> bool:
        """
        Update prompt entries for a given conversation ID with the specified field values.

        Args:
            conversation_id (str): The conversation ID of the entries to be updated.
            update_fields (dict): A dictionary of field names and their new values (ex. {"labels": {"test": "value"}})

        Returns:
            bool: True if the update was successful, False otherwise.

        Raises:
            ValueError: If update_fields is empty or not provided.
            ValueError: If prompt_metadata is provided and is not a dictionary.
            ValueError: If an entry is immutable observation evidence.
        """
        if not update_fields:
            raise ValueError("update_fields must be provided to update prompt entries.")
        if "prompt_metadata" in update_fields and not isinstance(update_fields["prompt_metadata"], dict):
            raise ValueError("prompt_metadata must be a dictionary")
        # Fetch the relevant entries using query_entries
        entries_to_update: MutableSequence[Base] = self._query_entries(
            PromptMemoryEntry, conditions=PromptMemoryEntry.conversation_id == conversation_id
        )
        # Check if there are entries to update
        if not entries_to_update:
            logger.info(f"No entries found with conversation_id {conversation_id} to update.")
            return False
        entry_ids = [entry.id for entry in entries_to_update if isinstance(entry, PromptMemoryEntry)]
        if self._message_pieces_are_observation_referenced(piece_ids=entry_ids):
            raise ValueError(f"Conversation {conversation_id} contains immutable scorer observation evidence.")

        # Use the utility function to update the entries
        success = self._update_entries(entries=entries_to_update, update_fields=update_fields)

        if success:
            logger.info(f"Updated {len(entries_to_update)} entries with conversation_id {conversation_id}.")
        else:
            logger.error(f"Failed to update entries with conversation_id {conversation_id}.")
        return success

    def _message_pieces_are_observation_referenced(
        self,
        *,
        piece_ids: Sequence[uuid.UUID],
    ) -> bool:
        """
        Check whether message pieces are retained by an LLM observation.

        Returns:
            bool: True when any piece is a scored input or retained judge response.
        """
        if not piece_ids:
            return False
        with closing(self._get_session()) as session:
            return self._message_pieces_are_observation_referenced_in_session(
                session=session,
                piece_ids=piece_ids,
            )

    @classmethod
    def _message_pieces_are_observation_referenced_in_session(
        cls,
        *,
        session: Session,
        piece_ids: Sequence[uuid.UUID],
    ) -> bool:
        """
        Check observation references in the caller's transaction.

        Returns:
            bool: True when any message piece is immutable observation evidence.
        """
        for start in range(0, len(piece_ids), cls._MAX_BIND_VARS):
            batch = piece_ids[start : start + cls._MAX_BIND_VARS]
            response_link = session.scalar(
                select(ObservationMessagePieceEntry.observation_id)
                .where(ObservationMessagePieceEntry.message_piece_id.in_(batch))
                .limit(1)
            )
            if response_link is not None:
                return True
            scored_observation = session.scalar(
                select(ObservationEntry.id).where(ObservationEntry.scored_message_piece_id.in_(batch)).limit(1)
            )
            if scored_observation is not None:
                return True
        return False

    def _execute_update_prompt_metadata_by_conversation_id(
        self, *, conversation_id: str, prompt_metadata: dict[str, str | int]
    ) -> bool:
        """
        Update the metadata of prompt entries in memory for a given conversation ID.

        Args:
            conversation_id (str): The conversation ID of the entries to be updated.
            prompt_metadata (dict[str, str | int]): New metadata.

        Returns:
            bool: True if the update was successful, False otherwise.

        Raises:
            ValueError: If prompt_metadata is not a dictionary.
        """
        if not isinstance(prompt_metadata, dict):
            raise ValueError("prompt_metadata must be a dictionary")
        return self._dispatch_memory_operation(
            "update_prompt_entries_by_conversation_id",
            self._execute_update_prompt_entries_by_conversation_id,
            conversation_id=conversation_id,
            update_fields={"prompt_metadata": prompt_metadata},
        )

    def _run_schema_migration(self, *, silent: bool = False) -> None:
        """
        Run schema migrations to ensure the database schema is up to date.

        Args:
            silent (bool): If True, suppresses Alembic console output. Defaults to False.

        Raises:
            ValueError: If an invalid schema handling option is provided.
            RuntimeError: If the engine is not initialized when required.
            Exception: If there is an error during schema validation or migration.
        """
        from pyrit.memory.migration import check_schema_migrations, run_schema_migrations

        logger.info("Running schema migration.")
        if self.engine is None:
            raise RuntimeError("Engine must be initialized to run schema migrations.")
        run_schema_migrations(engine=self.engine, silent=silent)
        check_schema_migrations(engine=self.engine, silent=True)

    def _check_schema_migration(self) -> None:
        """
        Verify that the current database schema matches the models without modifying the database.

        A matching schema is reported by Alembic as console output that confirms nothing happened,
        so the check is always run silently. A mismatch raises instead of printing.

        Raises:
            RuntimeError: If the engine is not initialized.
            AutogenerateDiffsDetected: If the schema does not match the models.
        """
        from pyrit.memory.migration import check_schema_migrations

        logger.info("Checking schema migration compatibility.")
        if self.engine is None:
            raise RuntimeError("Engine must be initialized to check schema migrations.")
        check_schema_migrations(engine=self.engine, silent=True)

    def reset_database(self) -> None:
        """
        Use ``reset_database_async``.

        This synchronous API is deprecated and can block the caller.
        """
        print_deprecation_message(
            old_item="MemoryInterface.reset_database",
            new_item="MemoryInterface.reset_database_async",
            removed_in="1.4.0",
        )
        self._reset_database()

    def _reset_database(self) -> None:
        """
        Drop and recreate all tables in the database.

        Raises:
            RuntimeError: If the engine is not initialized.
        """
        from pyrit.memory.migration import reset_database

        if self.engine is None:
            raise RuntimeError("Engine is not initialized")
        reset_database(engine=self.engine)

    def dispose_engine(self) -> None:
        """
        Use ``dispose_engine_async``.

        This synchronous API is deprecated and can block the caller.
        """
        print_deprecation_message(
            old_item="MemoryInterface.dispose_engine",
            new_item="MemoryInterface.dispose_engine_async",
            removed_in="1.4.0",
        )
        self._check_loop_resources()
        self._dispose_sync_engine()

    def _dispose_sync_engine(self) -> None:
        """
        Dispose the engine and clean up resources.
        """
        try:
            if self.engine:
                self.engine.dispose()
        finally:
            self._initialized = False
            previous_raise = logging.raiseExceptions
            logging.raiseExceptions = False
            try:
                logger.info("Engine disposed successfully.")
            finally:
                logging.raiseExceptions = previous_raise

    def cleanup(self) -> None:
        """
        Ensure cleanup on process exit.
        """
        # Ensure cleanup at process exit
        atexit.register(self._dispose_sync_engine)

        # Ensure cleanup happens even if the object is garbage collected before process exits
        weakref.finalize(self, self._dispose_sync_engine)

    def _build_seed_filter_conditions(
        self,
        *,
        value: str | None = None,
        value_pattern: str | None = None,
        exact: bool = False,
        value_sha256: Sequence[str] | None = None,
        dataset_name: str | None = None,
        dataset_name_pattern: str | None = None,
        data_types: Sequence[str] | None = None,
        harm_categories: Sequence[str] | None = None,
        harm_categories_patterns: Sequence[str] | None = None,
        added_by: str | None = None,
        authors: Sequence[str] | None = None,
        authors_patterns: Sequence[str] | None = None,
        groups: Sequence[str] | None = None,
        groups_patterns: Sequence[str] | None = None,
        source: str | None = None,
        seed_type: SeedType | None = None,
        origin: SeedOrigin | None = None,
        is_general_technique: bool | None = None,
        parameters: Sequence[str] | None = None,
        parameters_patterns: Sequence[str] | None = None,
        metadata: dict[str, str | int] | None = None,
        prompt_group_ids: Sequence[uuid.UUID] | None = None,
    ) -> "list[ColumnElement[bool]]":
        """
        Build SQLAlchemy filter conditions shared by seed query and removal methods.

        This centralizes the filter-building logic so that get_seeds and
        remove_seeds_from_memory stay in sync and cannot drift.

        Args:
            origin (SeedOrigin | None): Match the recorded ingestion origin.
            is_general_technique (bool | None): Match whether the seed represents a general attack technique.
            value (str): The value to match. By default this matches by substring; pass exact=True to
                require full-string equality instead. If None, all values are returned.
            value_pattern (str | None): Full case-insensitive LIKE pattern.
                '%' and '_' are wildcards; '/' escapes the next character.
            exact (bool): When True, ``value`` is matched by full-string equality rather than substring,
                and ``harm_categories``, ``authors``, ``groups`` and ``parameters`` must match whole list
                elements (case-insensitive) rather than substrings within decoded list elements. Defaults to False
                (substring matching).
            value_sha256 (Sequence[str] | None): A list of SHA256 hashes of values to match.
                An empty list matches no seeds.
                If None, all values are returned.
            dataset_name (str): The dataset name to match exactly. If None, all dataset names are considered.
            dataset_name_pattern (str): A full case-insensitive LIKE pattern for dataset names.
                Supports wildcards: % (any characters) and _ (single character).
                '/' escapes the next character; brackets, '*' and backslashes are literal.
                If both dataset_name and dataset_name_pattern are provided, dataset_name takes precedence.
            data_types (Sequence[str] | None): List of data types to filter seed prompts by
                (e.g., text, image_path).
            harm_categories (Sequence[str]): A list of harm categories to filter by. If None,
                all harm categories are considered.
                Specifying multiple harm categories returns only prompts that are marked with all harm categories.
            harm_categories_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            added_by (str): The user who added the prompts.
            authors (Sequence[str]): A list of authors to filter by.
                Note that this filters by substring, so a query for "Adam Jones" may not return results if the record
                is "A. Jones", "Jones, Adam", etc. If None, all authors are considered.
            authors_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            groups (Sequence[str]): A list of groups to filter by. If None, all groups are considered.
            groups_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            source (str): The source to filter by. If None, all sources are considered.
            seed_type (SeedType): The type of seed to filter by ("prompt", "objective", or
                "simulated_conversation").
            parameters (Sequence[str]): A list of parameters to filter by. Specifying parameters effectively returns
                prompt templates instead of prompts.
            parameters_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            metadata (dict[str, str | int]): A free-form dictionary for tagging prompts with custom metadata.
            prompt_group_ids (Sequence[uuid.UUID]): A list of prompt group IDs to filter by.
                An empty list matches no seeds.

        Returns:
            list[ColumnElement[bool]]: A list of SQLAlchemy filter conditions.
        """
        conditions: list[ColumnElement[bool]] = []

        validate_text_search(value=value, pattern=value_pattern)
        # Explicit patterns opt into pattern matching even when deletion defaults to exact equality.
        if value_pattern is not None:
            conditions.append(text_match(column=SeedEntry.value, pattern=value_pattern))
        elif value:
            conditions.append(SeedEntry.value == value if exact else text_match(column=SeedEntry.value, value=value))
        # None means "no filter"; an empty list matches no seeds, like ``prompt_ids=[]`` in ``get_message_pieces``.
        if value_sha256 is not None:
            conditions.append(SeedEntry.value_sha256.in_(value_sha256))
        if dataset_name:
            conditions.append(SeedEntry.dataset_name == dataset_name)
        elif dataset_name_pattern is not None:
            conditions.append(text_match(column=SeedEntry.dataset_name, pattern=dataset_name_pattern))
        if prompt_group_ids is not None:
            conditions.append(SeedEntry.prompt_group_id.in_(prompt_group_ids))
        if data_types:
            data_type_conditions = SeedEntry.data_type.in_(data_types)
            conditions.append(data_type_conditions)
        if added_by:
            conditions.append(SeedEntry.added_by == added_by)
        if source:
            conditions.append(SeedEntry.source == source)
        if origin is not None:
            conditions.append(SeedEntry.origin == SeedOrigin(origin).value)

        # Handle seed_type filtering
        if seed_type == "objective":
            conditions.append(SeedEntry.seed_type == "objective")
        elif seed_type is not None:
            conditions.append(SeedEntry.seed_type == seed_type)

        if is_general_technique is not None:
            conditions.append(SeedEntry.is_general_technique == is_general_technique)

        self._add_list_conditions(
            field=SeedEntry.harm_categories,
            values=harm_categories,
            patterns=harm_categories_patterns,
            conditions=conditions,
            exact=exact,
        )
        self._add_list_conditions(
            field=SeedEntry.authors, values=authors, patterns=authors_patterns, conditions=conditions, exact=exact
        )
        self._add_list_conditions(
            field=SeedEntry.groups, values=groups, patterns=groups_patterns, conditions=conditions, exact=exact
        )
        self._add_list_conditions(
            field=SeedEntry.parameters,
            values=parameters,
            patterns=parameters_patterns,
            conditions=conditions,
            exact=exact,
        )

        if metadata:
            conditions.append(self._get_seed_metadata_conditions(metadata=metadata))

        return conditions

    async def filter_seed_candidates_async(
        self, *, seeds: Sequence[Seed[Any]], filters: Mapping[str, Any]
    ) -> list[Seed[Any]]:
        """
        Apply the backend's seed predicates to storage-ready candidates without storing them.

        Use ``prepare_seed_batch_async`` before this read so storage-derived fields have
        the same values as persisted rows.

        Returns:
            list[Seed]: Matching candidates in input order, with their original identities.

        Raises:
            ValueError: If literal and pattern filters conflict or a pattern has an unpaired escape.
        """
        if not filters:
            return list(seeds)
        if not seeds:
            self._build_seed_filter_conditions(**filters)
            return []
        return await self._run_database_operation_async(self._filter_seed_candidates, seeds=seeds, filters=filters)

    def _filter_seed_candidates(self, *, seeds: Sequence[Seed[Any]], filters: Mapping[str, Any]) -> list[Seed[Any]]:
        if self.engine is None:
            raise RuntimeError("Memory engine is not initialized.")
        conditions = self._build_seed_filter_conditions(**filters)
        referenced = [
            element
            for condition in conditions
            for element in visitors.iterate(condition)
            if isinstance(element, Column) and element.table is SeedEntry.__table__
        ]
        columns = [
            column for column in SeedEntry.__table__.columns if any(column.shares_lineage(ref) for ref in referenced)
        ]
        filter_binds = len(
            select(literal(1))
            .where(*conditions)
            .compile(dialect=self.engine.dialect, compile_kwargs={"render_postcompile": True})
            .params
        )
        chunk_size = min(100, max(1, (self._MAX_BIND_VARS - filter_binds - 1) // (len(columns) + 1)))
        matched: set[int] = set()
        with closing(self._get_session()) as session:
            for start in range(0, len(seeds), chunk_size):
                rows = []
                for index in range(start, min(start + chunk_size, len(seeds))):
                    entry = SeedEntry(entry=seeds[index])
                    rows.append(
                        select(
                            literal(index).label("candidate_index"),
                            *[
                                literal(getattr(entry, column.key), type_=column.type).label(column.name)
                                for column in columns
                            ],
                        )
                    )
                candidates = union_all(*rows).subquery()
                replacements = {column: candidates.c[column.name] for column in referenced}

                def replace_column(
                    element: ClauseElement, *, mapping: Mapping[Column[Any], ClauseElement] = replacements, **kw: Any
                ) -> ClauseElement | None:
                    return mapping.get(element) if isinstance(element, Column) else None

                predicates = [visitors.replacement_traverse(condition, {}, replace_column) for condition in conditions]
                matched.update(session.scalars(select(candidates.c.candidate_index).where(*predicates)).all())
        return [seed for index, seed in enumerate(seeds) if index in matched]

    def _execute_get_seeds(
        self,
        *,
        value: str | None = None,
        value_pattern: str | None = None,
        value_sha256: Sequence[str] | None = None,
        dataset_name: str | None = None,
        dataset_name_pattern: str | None = None,
        data_types: Sequence[str] | None = None,
        harm_categories: Sequence[str] | None = None,
        harm_categories_patterns: Sequence[str] | None = None,
        added_by: str | None = None,
        authors: Sequence[str] | None = None,
        authors_patterns: Sequence[str] | None = None,
        groups: Sequence[str] | None = None,
        groups_patterns: Sequence[str] | None = None,
        source: str | None = None,
        seed_type: SeedType | None = None,
        origin: SeedOrigin | None = None,
        is_general_technique: bool | None = None,
        parameters: Sequence[str] | None = None,
        parameters_patterns: Sequence[str] | None = None,
        metadata: dict[str, str | int] | None = None,
        prompt_group_ids: Sequence[uuid.UUID] | None = None,
    ) -> Sequence[Seed[Any]]:
        """
        Retrieve a list of seed prompts based on the specified filters.

        Args:
            origin (SeedOrigin | None): Match the recorded ingestion origin.
            is_general_technique (bool | None): Match whether the seed represents a general attack technique.
            value (str): The value to match by substring. If None, all values are returned.
            value_pattern (str | None): Full case-insensitive LIKE pattern.
                '%' and '_' are wildcards; '/' escapes the next character.
            value_sha256 (Sequence[str] | None): A list of SHA256 hashes of values to match.
                An empty list matches no seeds.
                If None, all values are returned.
            dataset_name (str): The dataset name to match exactly. If None, all dataset names are considered.
            dataset_name_pattern (str): A full case-insensitive LIKE pattern for dataset names.
                Supports wildcards: % (any characters) and _ (single character).
                '/' escapes the next character; brackets, '*' and backslashes are literal.
                If both dataset_name and dataset_name_pattern are provided, dataset_name takes precedence.
            data_types (Sequence[str] | None): List of data types to filter seed prompts by
                (e.g., text, image_path).
            harm_categories (Sequence[str]): A list of harm categories to filter by. If None,
                all harm categories are considered.
                Specifying multiple harm categories returns only prompts that are marked with all harm categories.
            harm_categories_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            added_by (str): The user who added the prompts.
            authors (Sequence[str]): A list of authors to filter by.
                Note that this filters by substring, so a query for "Adam Jones" may not return results if the record
                is "A. Jones", "Jones, Adam", etc. If None, all authors are considered.
            authors_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            groups (Sequence[str]): A list of groups to filter by. If None, all groups are considered.
            groups_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            source (str): The source to filter by. If None, all sources are considered.
            seed_type (SeedType): The type of seed to filter by ("prompt", "objective", or
                "simulated_conversation").
            parameters (Sequence[str]): A list of parameters to filter by. Specifying parameters effectively returns
                prompt templates instead of prompts.
            parameters_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            metadata (dict[str, str | int]): A free-form dictionary for tagging prompts with custom metadata.
            prompt_group_ids (Sequence[uuid.UUID]): A list of prompt group IDs to filter by.
                An empty list matches no seeds.

        Returns:
            Sequence[Seed]: A list of seeds (e.g., SeedPrompt, SeedObjective, SeedSimulatedConversation)
                matching the criteria.
        """
        conditions = self._build_seed_filter_conditions(
            value=value,
            value_pattern=value_pattern,
            value_sha256=value_sha256,
            dataset_name=dataset_name,
            dataset_name_pattern=dataset_name_pattern,
            data_types=data_types,
            harm_categories=harm_categories,
            harm_categories_patterns=harm_categories_patterns,
            added_by=added_by,
            authors=authors,
            authors_patterns=authors_patterns,
            groups=groups,
            groups_patterns=groups_patterns,
            source=source,
            seed_type=seed_type,
            origin=origin,
            is_general_technique=is_general_technique,
            parameters=parameters,
            parameters_patterns=parameters_patterns,
            metadata=metadata,
            prompt_group_ids=prompt_group_ids,
        )

        try:
            memory_entries: Sequence[SeedEntry] = self._query_entries(
                SeedEntry,
                conditions=and_(*conditions) if conditions else None,
                # Reads by hash or group ID come in batches of thousands of values, which are slow to plan.
                plan_for_dataset=bool(dataset_name) and value_sha256 is None and prompt_group_ids is None,
            )
            return [memory_entry.get_seed() for memory_entry in memory_entries]
        except Exception as e:
            logger.exception(f"Failed to retrieve prompts with dataset name {dataset_name} with error {e}")
            raise

    def _execute_remove_seeds_from_memory(
        self,
        *,
        value: str | None = None,
        value_pattern: str | None = None,
        exact: bool = True,
        value_sha256: Sequence[str] | None = None,
        dataset_name: str | None = None,
        dataset_name_pattern: str | None = None,
        data_types: Sequence[str] | None = None,
        harm_categories: Sequence[str] | None = None,
        harm_categories_patterns: Sequence[str] | None = None,
        added_by: str | None = None,
        authors: Sequence[str] | None = None,
        authors_patterns: Sequence[str] | None = None,
        groups: Sequence[str] | None = None,
        groups_patterns: Sequence[str] | None = None,
        source: str | None = None,
        seed_type: SeedType | None = None,
        origin: SeedOrigin | None = None,
        is_general_technique: bool | None = None,
        parameters: Sequence[str] | None = None,
        parameters_patterns: Sequence[str] | None = None,
        metadata: dict[str, str | int] | None = None,
        prompt_group_ids: Sequence[uuid.UUID] | None = None,
    ) -> int:
        """
        Delete a list of seed prompts based on the specified filters.

        Accepts the same filtering parameters as get_seeds (plus an exact flag). It is recommended to
        call get_seeds with the same filters first to preview which seeds will be removed. At least one
        filter must be provided to prevent accidental deletion of all seeds. The deletion runs in a single
        transaction, so it works consistently across SQLite and Azure SQL.

        Only database records are removed. For file-backed seeds (image_path, audio_path, video_path) the
        serialized file on disk is left in place; delete those files separately if they are no longer needed.

        Args:
            origin (SeedOrigin | None): Match the recorded ingestion origin.
            is_general_technique (bool | None): Match whether the seed represents a general attack technique.
            value (str): The value to match. For the remove methods this defaults to full-string equality
                (exact=True) so a short or common value does not delete far more seeds than intended; pass
                exact=False to match by substring instead. If None, all values are considered.
            value_pattern (str | None): Full case-insensitive LIKE pattern.
                '%' and '_' are wildcards; '/' escapes the next character.
            exact (bool): When True, ``value`` is matched by full-string equality rather than substring, and
                ``harm_categories``, ``authors``, ``groups`` and ``parameters`` must match whole list elements
                (case-insensitive), so ``harm_categories=["hate"]`` does not also remove seeds tagged
                ``"hate_speech"``. Defaults to True for the remove methods (the safer choice for deletion).
                Note this differs from get_seeds, which always matches these filters by substring.
            value_sha256 (Sequence[str] | None): A list of SHA256 hashes of values to match.
                An empty list matches no seeds.
                If None, all values are considered.
            dataset_name (str): The dataset name to match exactly. If None, all dataset names are considered.
            dataset_name_pattern (str): A full case-insensitive LIKE pattern for dataset names.
                Supports wildcards: % (any characters) and _ (single character).
                '/' escapes the next character; brackets, '*' and backslashes are literal.
                If both dataset_name and dataset_name_pattern are provided, dataset_name takes precedence.
            data_types (Sequence[str] | None): List of data types to filter seed prompts by
                (e.g., text, image_path).
            harm_categories (Sequence[str]): A list of harm categories to filter by. If None,
                all harm categories are considered.
                Specifying multiple harm categories matches only prompts that are marked with all harm categories.
            harm_categories_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            added_by (str): The user who added the prompts.
            authors (Sequence[str]): A list of authors to filter by. With exact=True (the default) each author
                must match a stored author exactly (case-insensitive); with exact=False this filters by substring.
                If None, all authors are considered.
            authors_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            groups (Sequence[str]): A list of groups to filter by. If None, all groups are considered.
            groups_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            source (str): The source to filter by. If None, all sources are considered.
            seed_type (SeedType): The type of seed to filter by ("prompt", "objective", or
                "simulated_conversation").
            parameters (Sequence[str]): A list of parameters to filter by. Specifying parameters effectively targets
                prompt templates instead of prompts.
            parameters_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            metadata (dict[str, str | int]): A free-form dictionary for tagging prompts with custom metadata.
            prompt_group_ids (Sequence[uuid.UUID]): A list of prompt group IDs to filter by.
                An empty list matches no seeds.

        Returns:
            int: The number of seeds removed.

        Raises:
            ValueError: If no filters are provided.
            SQLAlchemyError: If the database deletion fails (the transaction is rolled back).
        """
        conditions = self._build_seed_filter_conditions(
            value=value,
            value_pattern=value_pattern,
            exact=exact,
            value_sha256=value_sha256,
            dataset_name=dataset_name,
            dataset_name_pattern=dataset_name_pattern,
            data_types=data_types,
            harm_categories=harm_categories,
            harm_categories_patterns=harm_categories_patterns,
            added_by=added_by,
            authors=authors,
            authors_patterns=authors_patterns,
            groups=groups,
            groups_patterns=groups_patterns,
            source=source,
            seed_type=seed_type,
            origin=origin,
            is_general_technique=is_general_technique,
            parameters=parameters,
            parameters_patterns=parameters_patterns,
            metadata=metadata,
            prompt_group_ids=prompt_group_ids,
        )

        # Guard against accidental "delete all": require at least one filter.
        if not conditions:
            raise ValueError(
                "At least one filter parameter must be provided to remove_seeds_from_memory. "
                "Calling without filters would delete all seeds."
            )

        # Delete matching rows in a single transaction so it is atomic across backends.
        with closing(self._get_session()) as session:
            try:
                query = session.query(SeedEntry).filter(and_(*conditions))
                self._validate_decomposition_deletion(
                    session=session, seed_ids=select(SeedEntry.id).where(and_(*conditions))
                )
                count = query.delete(synchronize_session=False)
                session.commit()
                return count
            except SQLAlchemyError as e:
                session.rollback()
                logger.exception(f"Failed to remove seeds from memory: {e}")
                raise

    def _execute_remove_seed_groups_from_memory(
        self,
        *,
        value: str | None = None,
        value_pattern: str | None = None,
        exact: bool = True,
        value_sha256: Sequence[str] | None = None,
        dataset_name: str | None = None,
        dataset_name_pattern: str | None = None,
        data_types: Sequence[str] | None = None,
        harm_categories: Sequence[str] | None = None,
        harm_categories_patterns: Sequence[str] | None = None,
        added_by: str | None = None,
        authors: Sequence[str] | None = None,
        authors_patterns: Sequence[str] | None = None,
        groups: Sequence[str] | None = None,
        groups_patterns: Sequence[str] | None = None,
        source: str | None = None,
        seed_type: SeedType | None = None,
        origin: SeedOrigin | None = None,
        is_general_technique: bool | None = None,
        parameters: Sequence[str] | None = None,
        parameters_patterns: Sequence[str] | None = None,
        metadata: dict[str, str | int] | None = None,
        prompt_group_ids: Sequence[uuid.UUID] | None = None,
    ) -> int:
        """
        Delete groups of seed prompts based on the provided filtering criteria.

        Unlike remove_seeds_from_memory, which deletes only the individual seeds that match, this
        removes every seed that shares a prompt_group_id with any matching seed. This preserves group
        integrity: filtering by a single modality (e.g. data_types=["image_path"]) or attribute removes
        the whole group rather than leaving a partial group behind. It accepts the same filtering
        parameters as get_seeds (plus an exact flag). It is recommended to call get_seed_groups with the
        same filters first to preview which groups will be removed. At least one filter must be provided
        to prevent accidental deletion of all seeds. The deletion runs in a single transaction, so it
        works consistently across SQLite and Azure SQL.

        Only seeds that belong to a group are affected: a matching seed with no prompt_group_id (for example,
        one added individually via add_seeds_to_memory_async rather than as part of a group) is skipped, since
        it has no group to expand. Use remove_seeds_from_memory to delete ungrouped seeds. A get_seed_groups
        preview shows such ungrouped matches as single-seed groups even though this method does not remove them.

        Only database records are removed. For file-backed seeds (image_path, audio_path, video_path) the
        serialized file on disk is left in place; delete those files separately if they are no longer needed.

        Args:
            origin (SeedOrigin | None): Match origin before expanding to complete groups.
            is_general_technique (bool | None): Match whether the seed represents a general attack technique
                before expanding to complete groups.
            value (str): The value to match. For the remove methods this defaults to full-string equality
                (exact=True) so a short or common value does not delete far more seeds than intended; pass
                exact=False to match by substring instead. If None, all values are considered.
            value_pattern (str | None): Full case-insensitive LIKE pattern.
                '%' and '_' are wildcards; '/' escapes the next character.
            exact (bool): When True, ``value`` is matched by full-string equality rather than substring, and
                ``harm_categories``, ``authors``, ``groups`` and ``parameters`` must match whole list elements
                (case-insensitive), so ``harm_categories=["hate"]`` does not also remove seeds tagged
                ``"hate_speech"``. Defaults to True for the remove methods (the safer choice for deletion).
                Note this differs from get_seeds, which always matches these filters by substring.
            value_sha256 (Sequence[str] | None): A list of SHA256 hashes of values to match.
                An empty list matches no seeds.
                If None, all values are considered.
            dataset_name (str): The dataset name to match exactly. If None, all dataset names are considered.
            dataset_name_pattern (str): A full case-insensitive LIKE pattern for dataset names.
                Supports wildcards: % (any characters) and _ (single character).
                '/' escapes the next character; brackets, '*' and backslashes are literal.
                If both dataset_name and dataset_name_pattern are provided, dataset_name takes precedence.
            data_types (Sequence[str] | None): List of data types to filter seed prompts by
                (e.g., text, image_path).
            harm_categories (Sequence[str]): A list of harm categories to filter by. If None,
                all harm categories are considered.
                Specifying multiple harm categories matches only prompts that are marked with all harm categories.
            harm_categories_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            added_by (str): The user who added the prompts.
            authors (Sequence[str]): A list of authors to filter by. With exact=True (the default) each author
                must match a stored author exactly (case-insensitive); with exact=False this filters by substring.
                If None, all authors are considered.
            authors_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            groups (Sequence[str]): A list of groups to filter by. If None, all groups are considered.
            groups_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            source (str): The source to filter by. If None, all sources are considered.
            seed_type (SeedType): The type of seed to filter by ("prompt", "objective", or
                "simulated_conversation").
            parameters (Sequence[str]): A list of parameters to filter by. Specifying parameters effectively targets
                prompt templates instead of prompts.
            parameters_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            metadata (dict[str, str | int]): A free-form dictionary for tagging prompts with custom metadata.
            prompt_group_ids (Sequence[uuid.UUID]): A list of prompt group IDs to filter by.
                An empty list matches no seeds.

        Returns:
            int: The number of seeds removed across all affected groups.

        Raises:
            ValueError: If no filters are provided.
            SQLAlchemyError: If the database deletion fails (the transaction is rolled back).
        """
        conditions = self._build_seed_filter_conditions(
            value=value,
            value_pattern=value_pattern,
            exact=exact,
            value_sha256=value_sha256,
            dataset_name=dataset_name,
            dataset_name_pattern=dataset_name_pattern,
            data_types=data_types,
            harm_categories=harm_categories,
            harm_categories_patterns=harm_categories_patterns,
            added_by=added_by,
            authors=authors,
            authors_patterns=authors_patterns,
            groups=groups,
            groups_patterns=groups_patterns,
            source=source,
            seed_type=seed_type,
            origin=origin,
            is_general_technique=is_general_technique,
            parameters=parameters,
            parameters_patterns=parameters_patterns,
            metadata=metadata,
            prompt_group_ids=prompt_group_ids,
        )

        # Guard against accidental "delete all": require at least one filter.
        if not conditions:
            raise ValueError(
                "At least one filter parameter must be provided to remove_seed_groups_from_memory. "
                "Calling without filters would delete all seeds."
            )

        # Expand matches to whole groups and delete them in a single transaction. The matching group IDs
        # are selected with a server-side subquery rather than materialized into Python and sent back as an
        # IN (...) list, so a broad filter cannot exceed the backend's bound-parameter limit (e.g. Azure SQL).
        # Seeds with a NULL prompt_group_id are excluded, so ungrouped matches are skipped.
        with closing(self._get_session()) as session:
            try:
                group_id_subquery = (
                    select(SeedEntry.prompt_group_id)
                    .where(and_(*conditions))
                    .where(SeedEntry.prompt_group_id.isnot(None))
                    .distinct()
                )
                self._validate_decomposition_deletion(
                    session=session,
                    seed_ids=select(SeedEntry.id).where(SeedEntry.prompt_group_id.in_(group_id_subquery)),
                )
                count = (
                    session.query(SeedEntry)
                    .filter(SeedEntry.prompt_group_id.in_(group_id_subquery))
                    .delete(synchronize_session=False)
                )
                session.commit()
                return count
            except SQLAlchemyError as e:
                session.rollback()
                logger.exception(f"Failed to remove seed groups from memory: {e}")
                raise

    @staticmethod
    def _validate_decomposition_deletion(*, session: Session, seed_ids: Select[tuple[uuid.UUID]]) -> None:
        """
        Reject a delete that selects only one end of a stored parent-child link.

        Args:
            session (Session): The deletion's transaction.
            seed_ids (Select): The IDs selected for deletion, including any group expansion.

        Raises:
            ValueError: If the selection contains only part of a decomposition tree.
        """
        deletion = seed_ids.cte()
        selected = SeedEntry.id.in_(select(deletion.c.id))
        parent_selected = SeedEntry.parent_objective_id.in_(select(deletion.c.id))
        boundary = session.query(SeedEntry.id).filter(
            SeedEntry.parent_objective_id.is_not(None),
            or_(and_(selected, not_(parent_selected)), and_(not_(selected), parent_selected)),
        )
        if boundary.first() is not None:
            raise ValueError(
                "Deletion must include the whole decomposition tree; select every objective in the tree "
                "(for example, by dataset_name). No seeds were deleted."
            )

    def _add_list_conditions(
        self,
        *,
        field: InstrumentedAttribute[Any],
        conditions: "list[ColumnElement[bool]]",
        values: Sequence[str] | None = None,
        patterns: Sequence[str] | None = None,
        exact: bool = False,
    ) -> None:
        validate_text_search(value=values, pattern=patterns)
        if not values and not patterns:
            return
        if exact and patterns is None:
            # Match whole list elements (case-insensitive) so "hate" does not match "hate_speech" or "whatever".
            conditions.append(
                self._get_condition_json_array_match(
                    json_column=field,
                    property_path="$",
                    array_to_match=list(values or ()),
                    match_mode="all",
                )
            )
        else:
            items = JsonArrayItems(JsonContainer(field, "$")).table_valued(column("value", Unicode))
            conditions.extend(
                select(1)
                .select_from(items)
                .where(
                    text_match(column=items.c.value, pattern=item)
                    if patterns is not None
                    else text_match(column=items.c.value, value=item)
                )
                .correlate_except(items)
                .exists()
                for item in (patterns if patterns is not None else values or ())
            )

    async def _serialize_seed_value_async(self, prompt: Seed[Any]) -> str:
        """
        Serialize the value of a seed prompt based on its data type.

        Args:
            prompt (Seed): The seed prompt to serialize. Must have a valid `data_type`.

        Returns:
            str: The serialized value for the prompt.

        Raises:
            ValueError: If the `data_type` of the prompt is unsupported.
        """
        extension = DataTypeSerializer.get_extension(prompt.value)
        if extension:
            extension = extension.lstrip(".")
        serializer = data_serializer_factory(
            category="seed-prompt-entries", data_type=prompt.data_type, value=prompt.value, extension=extension
        )
        serialized_prompt_value = None
        if prompt.data_type == "image_path":
            # Read the image
            original_img_bytes = await serializer.read_data_base64_async()
            # Save the image
            await serializer.save_b64_image_async(original_img_bytes)
            serialized_prompt_value = str(serializer.value)
        elif prompt.data_type in ["audio_path", "video_path"]:
            audio_bytes = await serializer.read_data_async()
            await serializer.save_data_async(data=audio_bytes)
            serialized_prompt_value = str(serializer.value)
        return serialized_prompt_value or ""

    async def _prepare_seed_for_storage_async(
        self, *, prompt: Seed[Any], added_by: str | None, current_time: datetime
    ) -> None:
        """
        Prepare a seed in place for persistence.

        Sets provenance and timestamp, serializes any media value to storage, and computes the
        SHA256 used for identity and deduplication. Performs no database writes, so it is safe to
        call before opening a transaction.

        Args:
            prompt (Seed): The seed to prepare; it is mutated in place.
            added_by (str | None): The user to attribute the seed to; overrides an existing value.
            current_time (datetime): The timestamp to apply when the seed has no ``date_added``.

        Raises:
            ValueError: If ``added_by`` is not set on the seed and none is provided.
        """
        if added_by:
            prompt.added_by = added_by
        if not prompt.added_by:
            raise ValueError(
                """The 'added_by' attribute must be set for each prompt.
                Set it explicitly or pass a value to the 'added_by' parameter."""
            )
        if prompt.date_added is None:
            prompt.date_added = current_time

        # Only SeedPrompt has set_encoding_metadata for audio/video/image files
        if isinstance(prompt, SeedPrompt):
            await asyncio.to_thread(prompt.set_encoding_metadata)

        # Handle serialization for image, audio & video SeedPrompts
        if prompt.data_type in ["image_path", "audio_path", "video_path"]:
            prompt.value = await self._serialize_seed_value_async(prompt=prompt)

        await set_seed_sha256_async(prompt)

    async def _prepare_seeds_for_storage_async(self, *, seeds: Sequence[Seed[Any]], added_by: str | None) -> None:
        current_time = datetime.now(tz=UTC)
        for seed in seeds:
            await self._prepare_seed_for_storage_async(prompt=seed, added_by=added_by, current_time=current_time)

    async def prepare_seed_batch_async(
        self, *, seeds: Sequence[Seed[Any]], added_by: str | None = None
    ) -> PreparedSeedBatch:
        """
        Prepare copied seeds once for validation and subsequent persistence.

        Computes checksums, attribution, timestamps, and encoding metadata through the
        normal storage path. Media may be copied into managed storage; no database rows
        are written. Rejected batches can leave unreferenced media, not changed seed rows.

        Args:
            seeds (Sequence[Seed]): Caller-owned seeds to copy and prepare.
            added_by (str | None): Attribution override, matching normal insertion.

        Returns:
            PreparedSeedBatch: Storage-ready seeds, isolated from caller and validator mutations.
        """
        copies = [seed.model_copy(deep=True) for seed in seeds]
        SeedDataset.group_seed_prompts_by_prompt_group_id(copies)
        await self._prepare_seeds_for_storage_async(seeds=copies, added_by=added_by)
        return PreparedSeedBatch(_seeds=tuple(SeedEntry(entry=seed).get_seed() for seed in copies))

    async def add_prepared_seed_batch_async(self, batch: PreparedSeedBatch) -> None:
        """
        Insert prepared seeds with normal deduplication, without preparing them again.

        Args:
            batch (PreparedSeedBatch): The snapshot returned by ``prepare_seed_batch_async``.
        """
        await self._run_database_operation_async(self._insert_prepared_seeds, seeds=batch.seeds)

    async def reserve_dataset_upload_async(self, *, dataset_name: str, paths: Sequence[str]) -> uuid.UUID:
        """
        Reserve an exact name and journal owned asset paths before writing bytes.

        Returns:
            uuid.UUID: The durable upload/cleanup identifier.
        """
        from pyrit.memory.dataset_lifecycle import reserve_upload_async

        return await reserve_upload_async(memory=self, dataset_name=dataset_name, paths=paths)

    async def reserve_dataset_mutation_async(self, *, dataset_name: str, paths: Sequence[str]) -> uuid.UUID:
        """
        Journal new media for an existing exact-name population before writing bytes.

        Returns:
            uuid.UUID: Durable operation ID.
        """
        from pyrit.memory.dataset_lifecycle import reserve_upload_async

        return await reserve_upload_async(memory=self, dataset_name=dataset_name, paths=paths, mutation=True)

    async def get_dataset_editing_snapshot_async(self, dataset_name: str) -> "DatasetEditingSnapshot":
        """
        Read records and a complete content token from one participating-writer snapshot.

        Returns:
            DatasetEditingSnapshot: Inert records and their content token.
        """
        from pyrit.memory.dataset_mutation import editing_snapshot_async

        return await editing_snapshot_async(memory=self, dataset_name=dataset_name)

    async def commit_dataset_mutation_async(
        self,
        *,
        upload_id: uuid.UUID,
        expected_version: str,
        delete_ids: Sequence[uuid.UUID],
        prepare_seeds: Callable[[dict[uuid.UUID, SeedRecord]], list[SeedUnion]],
        write_media: Callable[[list[SeedUnion]], Awaitable[None]],
        max_records: int,
        max_bytes: int,
    ) -> "DatasetMutationResult":
        """
        Commit exact inserts/replacements/deletions with final-group and state validation.

        Returns:
            DatasetMutationResult: Exact committed counts, IDs, population and version.
        """
        from pyrit.memory.dataset_mutation import commit_mutation_async

        return await commit_mutation_async(
            memory=self,
            upload_id=upload_id,
            expected_version=expected_version,
            delete_ids=delete_ids,
            prepare_seeds=prepare_seeds,
            write_media=write_media,
            max_records=max_records,
            max_bytes=max_bytes,
        )

    async def commit_dataset_upload_async(
        self,
        *,
        upload_id: uuid.UUID,
        seeds: Sequence[SeedUnion],
        write_media: Callable[[], Awaitable[None]],
    ) -> bool:
        """
        Atomically publish all storage-ready seeds without deduplication or replacement.

        Returns:
            bool: Whether native ownership was released after the successful commit.
        """
        from pyrit.memory.dataset_lifecycle import commit_upload_async

        return await commit_upload_async(memory=self, upload_id=upload_id, seeds=seeds, write_media=write_media)

    async def delete_dataset_async(self, *, dataset_name: str) -> uuid.UUID:
        """
        Delete exact-name stored seeds and journal cleanup of API-owned media.

        Returns:
            uuid.UUID: The durable deletion identifier.
        """
        from pyrit.memory.dataset_lifecycle import delete_dataset_async

        return await delete_dataset_async(memory=self, dataset_name=dataset_name)

    async def cleanup_dataset_media_async(
        self, *, operation_id: uuid.UUID, abandon_upload: bool = False
    ) -> "DatasetCleanupResult":
        """
        Retry owned-media cleanup.

        Returns:
            DatasetCleanupResult: Durable, non-sensitive cleanup status.
        """
        from pyrit.memory.dataset_lifecycle import cleanup_dataset_media_async

        return await cleanup_dataset_media_async(memory=self, operation_id=operation_id, abandon_upload=abandon_upload)

    async def release_dataset_upload_async(self, upload_id: uuid.UUID) -> None:
        """Release this runtime's native upload ownership after publication, failure, or shutdown."""
        from pyrit.memory.dataset_lifecycle import _finish_storage_write_async

        lease = self._dataset_upload_leases.pop(upload_id, None)
        if lease is not None:
            await _finish_storage_write_async(lease.close_async())

    async def recover_dataset_cleanup_async(self) -> None:
        """Recover abandoned uploads and incomplete deletions after runtime initialization."""
        from pyrit.memory.dataset_lifecycle import recover_dataset_cleanup_async

        await recover_dataset_cleanup_async(self)

    async def add_seeds_to_memory_async(self, *, seeds: Sequence[Seed[Any]], added_by: str | None = None) -> None:
        """
        Insert a list of seeds into the memory storage.

        Seeds already present in storage are skipped by execution identity: value hash, dataset,
        seed type, data type, role (``None`` counts as ``user``), general-technique flag, response schema,
        and behavioral inputs. Non-execution metadata such as harm categories or descriptions is not part of that
        identity, so a metadata-only edit does not create a duplicate and sending a seed standalone
        or inside a singleton group deduplicates the same way. Retained multi-seed groups keep their
        complete membership; they are compared as complete groups by full member identity, including
        roles, sequence, metadata, and behavioral inputs, so shared content cannot strip members from
        a different conversation. Duplicates *within* ``seeds`` are all inserted, because the check
        looks at what storage held when the call started.
        When a stored seed is copied to a new group, its caller-visible ID is updated after
        successful insertion; a copy that would otherwise reuse the stored group ID is moved to a
        new group so editing it cannot alter the original group.
        Seeds that share a prompt group ID are copied together, or as one copy per dataset when a seed
        appears under several. Use ``add_seed_groups_to_memory_async`` when one call copies a
        mixed-dataset group to several datasets, or copies a group and extends the original, because a
        flat list does not say which members belong to which copy.

        Decomposition trees, including prompts grouped with their objectives, deduplicate as complete
        units by execution identity, group membership, parent links, and ordered path steps. Descriptive
        metadata and path labels do not change tree identity: re-importing updates that metadata in
        place, keeping the original import attribution and timestamps. Caller seed, group, parent,
        and path IDs are remapped to the stored IDs only after a successful write. Changes to content,
        behavioral inputs, group sequence, or tree structure store a separate tree.

        Args:
            seeds (Sequence[Seed]): A list of seeds to insert.
            added_by (str): The user who added the seeds.

        Raises:
            ValueError: If the 'added_by' attribute is not set for each prompt.
        """
        await self._prepare_seeds_for_storage_async(seeds=seeds, added_by=added_by)
        await self._run_database_operation_async(self._insert_prepared_seeds, seeds=seeds)

    def _insert_prepared_seeds(self, *, seeds: Sequence[Seed[Any]], input_groups: Sequence[int] | None = None) -> None:
        """
        Deduplicate and store seeds after their media is prepared.

        Decomposition trees, with the seeds grouped with their objectives, are stored as whole
        units; every other seed is deduplicated individually or by its complete prompt group.

        Args:
            seeds (Sequence[Seed]): The prepared seeds to store.
            input_groups (Sequence[int] | None): The caller's seed group index of each position in
                ``seeds``, when the seeds came from separate seed groups.
        """
        units, independent = split_decomposition_units(seeds)
        for unit in units:
            self._insert_decomposition_unit(unit=unit)
        if not independent:
            return
        if input_groups is None:
            self._insert_independent_seeds(seeds=independent)
            return
        independent_ids = {id(seed) for seed in independent}
        appearances: list[Seed[Any]] = []
        appearance_groups: dict[int, int] = {}
        for seed, group_index in zip(seeds, input_groups, strict=True):
            if id(seed) not in independent_ids:
                continue
            # A seed object in several input groups is a member of each. Its later appearances are
            # internal copies, so only its first group can change the caller's object.
            appearance = seed if id(seed) not in appearance_groups else seed.model_copy()
            appearance_groups[id(appearance)] = group_index
            appearances.append(appearance)
        self._insert_independent_seeds(seeds=appearances, input_groups=appearance_groups)

    def _insert_decomposition_unit(self, *, unit: DecompositionUnit) -> None:
        """
        Store one decomposition tree unless an equivalent tree is already stored.

        An equivalent stored tree has the same execution content, structure, and paths in the same dataset;
        each caller seed then takes its stored counterpart's identifiers, including group IDs the
        caller left unset. A new tree whose seed or group IDs are already stored is copied with new
        identifiers so it cannot alter the stored rows.
        """
        canonical, ordered = canonicalize_decomposition(unit=unit, member_key=self._seed_decomposition_member_key)
        stored = self._find_stored_decomposition(root=unit.root, canonical=canonical)
        if stored is not None:
            self._update_decomposition_metadata(seeds=ordered, stored=stored)
            for target, source in zip(ordered, stored, strict=True):
                assign_decomposition_identity(target=target, source=source)
            return
        if self._decomposition_identifiers_are_stored(seeds=unit.seeds):
            identity = fresh_decomposition_identities(unit.seeds)
        else:
            identity = DecompositionIdentity(seed_ids={}, group_ids={}, path_ids={})
        copies = apply_decomposition_identity(seeds=unit.seeds, identity=identity)
        self._insert_entries(entries=[SeedEntry(entry=seed) for seed in copies])
        for target, source in zip(unit.seeds, copies, strict=True):
            assign_decomposition_identity(target=target, source=source)

    def _seed_decomposition_member_key(self, seed: Seed[Any]) -> str:
        """
        Identify a tree member by execution content and its position in a prompt group.

        Returns:
            str: Canonical execution identity, excluding descriptive metadata.
        """
        return json.dumps(
            {
                "execution": self._seed_standalone_key(seed),
                "value_sha256": seed.value_sha256,
                "sequence": getattr(seed, "sequence", None),
                "parameters": getattr(seed, "parameters", None) or [],
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    def _update_decomposition_metadata(self, *, seeds: Sequence[Seed[Any]], stored: Sequence[Seed[Any]]) -> None:
        """
        Update matched tree metadata atomically, retaining stored identity and import provenance.

        Args:
            seeds (Sequence[Seed]): Incoming seeds in canonical order.
            stored (Sequence[Seed]): Matching stored seeds in the same order.

        Raises:
            StaleDataError: If a matched row disappeared.
            SQLAlchemyError: If the metadata update fails.
        """
        with closing(self._get_session()) as session:
            try:
                for seed, source in zip(seeds, stored, strict=True):
                    copy = seed.model_copy(deep=True)
                    assign_decomposition_identity(target=copy, source=source)
                    entry = SeedEntry(entry=copy)
                    count = (
                        session.query(SeedEntry)
                        .filter(SeedEntry.id == source.id)
                        .update(
                            {
                                SeedEntry.name: entry.name,
                                SeedEntry.description: entry.description,
                                SeedEntry.harm_categories: entry.harm_categories,
                                SeedEntry.authors: entry.authors,
                                SeedEntry.groups: entry.groups,
                                SeedEntry.source: entry.source,
                                SeedEntry.prompt_metadata: entry.prompt_metadata,
                                SeedEntry.paths: entry.paths,
                            },
                            synchronize_session=False,
                        )
                    )
                    if count != 1:
                        raise StaleDataError(f"Stored decomposition member {source.id} disappeared during re-import.")
                session.commit()
            except SQLAlchemyError as e:
                session.rollback()
                logger.exception(f"Failed to update decomposition metadata: {e}")
                raise

    def _find_stored_decomposition(self, *, root: SeedObjective, canonical: str) -> list[Seed[Any]] | None:
        """
        Find a stored tree equivalent to an incoming one.

        Returns:
            list[Seed] | None: The stored tree's seeds in canonical order, or None if none matches.
        """
        conditions = [
            SeedEntry.value_sha256 == root.value_sha256,
            SeedEntry.seed_type == "objective",
            SeedEntry.parent_objective_id.is_(None),
        ]
        if root.dataset_name:
            conditions.append(SeedEntry.dataset_name == root.dataset_name)
        for candidate in self._query_entries(
            SeedEntry, conditions=and_(*conditions), order_by=(SeedEntry.date_added, SeedEntry.id)
        ):
            objectives, mates = self._get_decomposition_entries(root_id=candidate.id)
            if len(objectives) < 2:
                continue
            try:
                stored_unit = DecompositionUnit(
                    root_id=candidate.id, seeds=tuple(entry.get_seed() for entry in (*objectives, *mates))
                )
                stored_canonical, stored_ordered = canonicalize_decomposition(
                    unit=stored_unit, member_key=self._seed_decomposition_member_key
                )
            except ValueError:
                logger.warning(f"Skipping stored decomposition {candidate.id}: its tree is incomplete or invalid.")
                continue
            if stored_canonical == canonical:
                return stored_ordered
        return None

    def _get_decomposition_entries(self, *, root_id: uuid.UUID) -> tuple[list[SeedEntry], list[SeedEntry]]:
        """
        Read a stored objective, its descendants, and the seeds grouped with any of them.

        Returns:
            tuple[list[SeedEntry], list[SeedEntry]]: The objectives, parents before children, and the
                other seeds of their prompt groups.
        """
        objectives = list(self._query_entries(SeedEntry, conditions=SeedEntry.id == root_id))
        seen = {entry.id for entry in objectives}
        frontier = list(seen)
        while frontier:
            children = [
                entry
                for entry in self._execute_batched_query(
                    SeedEntry,
                    batch_column=SeedEntry.parent_objective_id,
                    batch_values=frontier,
                    order_by=(SeedEntry.date_added, SeedEntry.id),
                )
                if entry.id not in seen
            ]
            seen.update(entry.id for entry in children)
            objectives.extend(children)
            frontier = [entry.id for entry in children]
        group_ids = list({entry.prompt_group_id for entry in objectives if entry.prompt_group_id is not None})
        mates = (
            [
                entry
                for entry in self._execute_batched_query(
                    SeedEntry,
                    batch_column=SeedEntry.prompt_group_id,
                    batch_values=group_ids,
                    order_by=(SeedEntry.date_added, SeedEntry.id),
                )
                if entry.id not in seen
            ]
            if group_ids
            else []
        )
        return objectives, mates

    def _decomposition_identifiers_are_stored(self, *, seeds: Sequence[Seed[Any]]) -> bool:
        """
        Whether any seed ID or prompt group ID of a unit is already stored.

        Returns:
            bool: True if storing the unit as-is would collide with or join stored rows.
        """
        seed_ids = [seed.id for seed in seeds if seed.id is not None]
        group_ids = list({seed.prompt_group_id for seed in seeds if seed.prompt_group_id is not None})
        return bool(
            (seed_ids and self._execute_batched_query(SeedEntry, batch_column=SeedEntry.id, batch_values=seed_ids))
            or (
                group_ids
                and self._execute_batched_query(
                    SeedEntry, batch_column=SeedEntry.prompt_group_id, batch_values=group_ids
                )
            )
        )

    def _exclude_stored_decomposition_seeds(
        self, *, existing_seeds: list[tuple[str | None, Seed[Any]]]
    ) -> list[tuple[str | None, Seed[Any]]]:
        """
        Drop stored decomposition members, and seeds grouped with them, from deduplication matches.

        Independent seeds never deduplicate against part of a tree.

        Returns:
            list[tuple[str | None, Seed[Any]]]: The matches that are not part of a stored tree.
        """
        if not existing_seeds or not self._query_entries(
            SeedEntry, conditions=SeedEntry.parent_objective_id.is_not(None), limit=1
        ):
            return existing_seeds
        objectives: dict[uuid.UUID, SeedObjective] = {
            seed.id: seed for _, seed in existing_seeds if isinstance(seed, SeedObjective) and seed.id is not None
        }
        group_ids = list({seed.prompt_group_id for _, seed in existing_seeds if seed.prompt_group_id is not None})
        if group_ids:
            for entry in self._execute_batched_query(
                SeedEntry,
                batch_column=SeedEntry.prompt_group_id,
                batch_values=group_ids,
                other_conditions=[SeedEntry.seed_type == "objective"],
            ):
                grouped = entry.get_seed()
                if isinstance(grouped, SeedObjective):
                    objectives.setdefault(entry.id, grouped)
        parent_ids = {
            entry.parent_objective_id
            for entry in self._execute_batched_query(
                SeedEntry, batch_column=SeedEntry.parent_objective_id, batch_values=list(objectives)
            )
        }
        members = [
            objective
            for objective_id, objective in objectives.items()
            if objective.parent_objective_id is not None or objective_id in parent_ids
        ]
        member_ids = {member.id for member in members}
        member_groups = {member.prompt_group_id for member in members if member.prompt_group_id is not None}
        return [
            (dataset, seed)
            for dataset, seed in existing_seeds
            if seed.id not in member_ids and seed.prompt_group_id not in member_groups
        ]

    def _insert_independent_seeds(
        self, *, seeds: Sequence[Seed[Any]], input_groups: Mapping[int, int] | None = None
    ) -> None:
        """
        Deduplicate and store seeds that are not part of a decomposition tree.

        Args:
            seeds (Sequence[Seed]): The seeds to store.
            input_groups (Mapping[int, int] | None): The caller's seed group index of each seed, by
                object id, when the seeds came from separate seed groups. Each seed is then a
                distinct object.
        """
        existing_seeds = self._exclude_stored_decomposition_seeds(
            existing_seeds=self._get_existing_seed_keys(seeds=seeds)
        )
        # Any incoming seed may be a copy of a stored row, not only retained group members, so look
        # up every seed ID before inserting. A copy keeps its caller-visible ID, but it must not
        # reuse the stored primary key when its execution identity changed.
        seed_ids = [seed.id for seed in seeds if seed.id is not None]
        stored_groups = (
            {
                entry.id: entry.prompt_group_id
                for entry in self._execute_batched_query(SeedEntry, batch_column=SeedEntry.id, batch_values=seed_ids)
            }
            if seed_ids
            else {}
        )
        copy_unit = self._get_seed_copy_units(seeds=seeds, input_groups=input_groups)
        copied_group_ids = self._get_copied_group_ids(seeds=seeds, stored_groups=stored_groups, copy_unit=copy_unit)

        def target_group_id(seed: Seed[Any]) -> uuid.UUID | None:
            if seed.prompt_group_id is None:
                return None
            return copied_group_ids.get(copy_unit(seed), seed.prompt_group_id)

        # Compute each stored seed's full member identity once; retained groups and the
        # complete-group check both use it.
        existing_group_members: list[tuple[uuid.UUID, str | None, str, uuid.UUID | None]] = []
        for dataset, seed in existing_seeds:
            if seed.prompt_group_id is not None:
                existing_group_members.append(
                    (seed.prompt_group_id, dataset, self._seed_group_member_key(seed), seed.id)
                )
        retained_group_ids = self._get_new_seed_group_ids(
            seeds=seeds, existing_group_members=existing_group_members, target_group_id=target_group_id
        )

        stored_group_members = {
            (group_id, dataset, member_key)
            for group_id, dataset, member_key, _ in existing_group_members
            if group_id in retained_group_ids
        }
        # Everything not retained as a new group is deduplicated by one execution key, computed
        # once per stored seed. Seeds that are not retained include singleton groups and groups
        # whose complete membership is already stored, so a metadata-only edit and the same seed
        # arriving grouped or standalone deduplicate identically.
        stored_standalone_pairs: set[tuple[str | None, str | None, str]] = set()
        stored_standalone_hashes: set[tuple[str | None, str]] = set()
        if any(prompt.value_sha256 and target_group_id(prompt) not in retained_group_ids for prompt in seeds):
            for dataset, seed in existing_seeds:
                standalone_key = self._seed_standalone_key(seed)
                if dataset:
                    stored_standalone_pairs.add((seed.value_sha256, dataset, standalone_key))
                else:
                    stored_standalone_hashes.add((seed.value_sha256, standalone_key))
        entries: MutableSequence[SeedEntry] = []
        copied_seed_ids: list[tuple[Seed[Any], uuid.UUID]] = []
        for prompt in seeds:
            if not prompt.value_sha256:
                continue
            group_id = target_group_id(prompt)
            # A seed without a dataset name matches the hash in any dataset, mirroring the
            # filter that is applied when dataset_name is not supplied.
            if group_id in retained_group_ids:
                if prompt.id in stored_groups and stored_groups[prompt.id] == group_id:
                    continue
                if (
                    group_id,
                    prompt.dataset_name or None,
                    self._seed_group_member_key(prompt),
                ) in stored_group_members:
                    continue
                entry = SeedEntry(entry=prompt)
                if prompt.id in stored_groups or group_id != prompt.prompt_group_id:
                    entry.id = uuid.uuid4()
                    entry.prompt_group_id = group_id
                    copied_seed_ids.append((prompt, entry.id))
                entries.append(entry)
                continue
            standalone_key = self._seed_standalone_key(prompt)
            if prompt.dataset_name:
                if (prompt.value_sha256, prompt.dataset_name, standalone_key) in stored_standalone_pairs:
                    continue
            elif (prompt.value_sha256, standalone_key) in stored_standalone_hashes:
                continue
            entry = SeedEntry(entry=prompt)
            if prompt.id in stored_groups:
                entry.id = uuid.uuid4()
                # A caller that wraps a stored seed in a new group keeps the stored group ID.
                # Move the independent copy to its own group so editing it cannot alter the
                # original group's membership.
                if prompt.prompt_group_id is not None and stored_groups[prompt.id] == prompt.prompt_group_id:
                    entry.prompt_group_id = uuid.uuid4()
                copied_seed_ids.append((prompt, entry.id))
            entries.append(entry)

        group_ids_by_entry = {entry.id: entry.prompt_group_id for entry in entries}
        self._insert_entries(entries=entries)
        for prompt, new_id in copied_seed_ids:
            prompt.id = new_id
            prompt.prompt_group_id = group_ids_by_entry[new_id]

    @staticmethod
    def _seed_group_member_key(seed: Seed[Any]) -> str:
        """
        Identify a member by persisted content and context, excluding IDs and import attribution.

        Returns:
            str: Canonical persisted member identity.
        """
        entry = SeedEntry(entry=seed)
        metadata = dict(entry.prompt_metadata or {})
        prompts = AdversarialPrompts.from_metadata(metadata)
        if prompts is not None:
            metadata[AdversarialPrompts.METADATA_KEY] = prompts.identity
        return json.dumps(
            {
                "value_sha256": entry.value_sha256,
                "data_type": entry.data_type,
                "seed_type": entry.seed_type,
                "role": entry.role,
                "sequence": entry.sequence,
                "metadata": metadata,
                "conditions": entry.conditions or [],
                "parameters": entry.parameters or [],
                "harm_categories": entry.harm_categories or [],
                "name": entry.name,
                "description": entry.description,
                "authors": entry.authors or [],
                "groups": entry.groups or [],
                "source": entry.source,
                "is_general_technique": entry.is_general_technique,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    @staticmethod
    def _seed_standalone_key(seed: Seed[Any]) -> str:
        """
        Identify a standalone seed by its execution fields and behavioral inputs.

        Returns:
            str: Canonical standalone identity.
        """
        entry = SeedEntry(entry=seed)
        return json.dumps(
            {
                "seed_type": entry.seed_type,
                "data_type": entry.data_type,
                "role": entry.role or "user",
                "is_general_technique": entry.is_general_technique,
                "response_json_schema": getattr(seed, "response_json_schema", None),
                "behavioral_parameters": SeedIdentifier.get_behavioral_parameters(seed),
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    @staticmethod
    def _get_seed_copy_units(
        *, seeds: Sequence[Seed[Any]], input_groups: Mapping[int, int] | None
    ) -> Callable[[Seed[Any]], tuple[uuid.UUID | None, object]]:
        """
        Identify the members that are copied together when a stored group goes to another dataset.

        Seeds from a caller's seed group copy together, moved or not, so each copy keeps every
        member. Seeds passed without seed groups copy by prompt group, unless the same seed
        appears in it under several datasets, which can only mean one copy per dataset.

        Returns:
            Callable[[Seed], tuple[uuid.UUID | None, object]]: The copy unit of a seed.
        """
        groups = input_groups or {}
        datasets_by_seed: dict[tuple[uuid.UUID, uuid.UUID], set[str | None]] = {}
        for seed in seeds:
            if seed.prompt_group_id is not None and seed.id is not None and id(seed) not in groups:
                datasets_by_seed.setdefault((seed.prompt_group_id, seed.id), set()).add(seed.dataset_name or None)
        split_groups = {group_id for (group_id, _), datasets in datasets_by_seed.items() if len(datasets) > 1}

        def copy_unit(seed: Seed[Any]) -> tuple[uuid.UUID | None, object]:
            if id(seed) in groups:
                return seed.prompt_group_id, ("input", groups[id(seed)])
            if seed.prompt_group_id in split_groups:
                return seed.prompt_group_id, ("dataset", seed.dataset_name or None)
            return seed.prompt_group_id, None

        return copy_unit

    def _get_copied_group_ids(
        self,
        *,
        seeds: Sequence[Seed[Any]],
        stored_groups: Mapping[uuid.UUID, uuid.UUID | None],
        copy_unit: Callable[[Seed[Any]], tuple[uuid.UUID | None, object]],
    ) -> dict[tuple[uuid.UUID | None, object], uuid.UUID]:
        """
        Assign a new group ID to each copy unit that brings a stored group into another dataset.

        A unit is a copy when one of its members keeps a stored seed's ID and group ID but names a
        dataset that does not hold that seed. The database decides whether the stored seed is in
        the named dataset, so the name is compared under the column's collation, as in
        ``_get_existing_seed_keys``. Members without a dataset name never make a copy.

        Returns:
            dict[tuple[uuid.UUID | None, object], uuid.UUID]: New group IDs by copy unit.
        """
        ids_by_dataset: dict[str, set[uuid.UUID]] = {}
        for seed in seeds:
            if (
                seed.dataset_name
                and seed.id is not None
                and seed.prompt_group_id is not None
                and stored_groups.get(seed.id) == seed.prompt_group_id
            ):
                ids_by_dataset.setdefault(seed.dataset_name, set()).add(seed.id)
        stored_in_dataset: set[tuple[str, uuid.UUID]] = set()
        for dataset_name, ids in ids_by_dataset.items():
            # SQLite would answer a plain name comparison from the name index and read the whole dataset for every
            # batch. The cast keeps the lookup on the IDs, and compares under the column's collation.
            # The name takes one bind of the statement's budget.
            for entry in self._execute_batched_query(
                SeedEntry,
                batch_column=SeedEntry.id,
                batch_values=list(ids),
                other_conditions=[sql_cast(SeedEntry.dataset_name, SeedEntry.dataset_name.type) == dataset_name],
                batch_size=self._MAX_BIND_VARS - 1,
            ):
                stored_in_dataset.add((dataset_name, entry.id))
        copied_group_ids: dict[tuple[uuid.UUID | None, object], uuid.UUID] = {}
        for seed in seeds:
            if (
                seed.dataset_name
                and seed.id in ids_by_dataset.get(seed.dataset_name, ())
                and (seed.dataset_name, seed.id) not in stored_in_dataset
            ):
                copied_group_ids.setdefault(copy_unit(seed), uuid.uuid4())
        return copied_group_ids

    def _get_new_seed_group_ids(
        self,
        *,
        seeds: Sequence[Seed[Any]],
        existing_group_members: Sequence[tuple[uuid.UUID, str | None, str, uuid.UUID | None]],
        target_group_id: Callable[[Seed[Any]], uuid.UUID | None],
    ) -> set[uuid.UUID]:
        """
        Retain multi-seed groups unless an equivalent complete group is already stored.

        Returns:
            set[uuid.UUID]: Group IDs whose complete input membership must be retained.
        """
        members_by_group: dict[uuid.UUID, Counter[tuple[str | None, str]]] = {}
        for seed in seeds:
            group_id = target_group_id(seed)
            if group_id is not None:
                dataset = seed.dataset_name or None
                members_by_group.setdefault(group_id, Counter())[(dataset, self._seed_group_member_key(seed))] += 1
        members_by_group = {group_id: members for group_id, members in members_by_group.items() if members.total() > 1}
        if not members_by_group:
            return set()

        matches: dict[tuple[str | None, str], dict[uuid.UUID, set[uuid.UUID | None]]] = {}
        for group_id, dataset, member_key, seed_id in existing_group_members:
            matches.setdefault((dataset, member_key), {}).setdefault(group_id, set()).add(seed_id)

        candidate_groups: dict[uuid.UUID, set[uuid.UUID]] = {}
        for group_id, members in members_by_group.items():
            candidates: set[uuid.UUID] | None = None
            for key, count in members.items():
                matching_groups = {
                    stored_group_id
                    for stored_group_id, member_ids in matches.get(key, {}).items()
                    if len(member_ids) >= count
                }
                candidates = matching_groups if candidates is None else candidates & matching_groups
                if not candidates:
                    break
            candidate_groups[group_id] = candidates or set()

        candidate_ids = {candidate_id for candidates in candidate_groups.values() for candidate_id in candidates}
        stored_sizes = (
            Counter(
                entry.prompt_group_id
                for entry in self._execute_batched_query(
                    SeedEntry, batch_column=SeedEntry.prompt_group_id, batch_values=list(candidate_ids)
                )
            )
            if candidate_ids
            else Counter()
        )
        new_group_ids: set[uuid.UUID] = set()
        for group_id, members in members_by_group.items():
            for candidate_id in candidate_groups[group_id]:
                if stored_sizes[candidate_id] != members.total():
                    continue
                matched_ids: set[uuid.UUID | None] = set()
                # Match named filters before wildcards; collated dataset names can overlap.
                for key, count in sorted(members.items(), key=lambda item: item[0][0] is None):
                    available_ids = matches[key][candidate_id] - matched_ids
                    if len(available_ids) < count:
                        break
                    matched_ids.update(list(available_ids)[:count])
                else:
                    break
            else:
                new_group_ids.add(group_id)
        return new_group_ids

    def _get_existing_seed_keys(self, *, seeds: Sequence[Seed[Any]]) -> list[tuple[str | None, Seed[Any]]]:
        """
        Look up stored seeds matching incoming value hashes and dataset filters.

        Queries in chunks rather than once per seed, which otherwise dominates the cost of
        loading a large dataset. ``get_seeds`` issues the statement directly instead of going
        through the batching helpers, so the bound has to be applied here.

        The seeds are grouped by dataset name so the name is still compared by the database
        rather than in Python. Equality here is a property of the column's collation: Azure
        SQL's default is case-insensitive, T-SQL also ignores trailing blanks, and an
        accent-insensitive collation folds further still. Comparing the names in Python would
        silently impose one fixed rule on every backend and insert a duplicate wherever the
        stored spelling differs from the incoming one.

        Args:
            seeds (Sequence[Seed]): The seeds whose hashes should be looked up.

        Returns:
            list[tuple[str | None, Seed[Any]]]: Matched seeds paired with their requested
                dataset filter. The requested name is retained because the database may
                match a different stored spelling under its collation.
        """
        hashes_by_dataset: dict[str | None, set[str]] = {}
        for prompt in seeds:
            if prompt.value_sha256:
                # An empty name filters nothing, exactly like None, and the caller below
                # treats both as "match the hash in any dataset". Normalize so the two
                # cannot disagree.
                hashes_by_dataset.setdefault(prompt.dataset_name or None, set()).add(prompt.value_sha256)

        existing_seeds: list[tuple[str | None, Seed[Any]]] = []
        for dataset_name, dataset_hashes in hashes_by_dataset.items():
            hashes = sorted(dataset_hashes)
            # _MAX_BIND_VARS is the whole statement's budget, and the name takes one of those
            # binds, so the hashes get what is left rather than the full ceiling.
            chunk_size = self._MAX_BIND_VARS - (1 if dataset_name is not None else 0)
            for index in range(0, len(hashes), chunk_size):
                chunk = hashes[index : index + chunk_size]
                for existing in self._dispatch_memory_operation(
                    "get_seeds", self._execute_get_seeds, value_sha256=chunk, dataset_name=dataset_name
                ):
                    if not existing.value_sha256:
                        continue
                    existing_seeds.append((dataset_name, existing))

        return existing_seeds

    async def add_seed_datasets_to_memory_async(self, *, datasets: Sequence[SeedDataset], added_by: str) -> None:
        """
        Insert a list of seed datasets into the memory storage.

        Args:
            datasets (Sequence[SeedDataset]): A list of seed datasets to insert.
            added_by (str): The user who added the datasets.
        """
        for dataset in datasets:
            await self.add_seeds_to_memory_async(seeds=dataset.seeds, added_by=added_by)

    @staticmethod
    def _build_seed_dataset_group_profiles_statement(
        *, metadata_keys: Sequence[str], condition_types: Sequence[str] = ()
    ) -> "Select[Any]":
        """
        Bound profile materialization by boolean facts, not conversation lengths.

        Returns:
            Select[Any]: Portable aggregate query without seed bodies or taxonomy materialization.
        """
        keys = tuple(dict.fromkeys(metadata_keys))
        types = tuple(dict.fromkeys(condition_types))
        objective = SeedEntry.seed_type == "objective"

        def key_present(key: str) -> "ColumnElement[bool]":
            items = JsonArrayItems(JsonContainer(SeedEntry.prompt_metadata, "$")).table_valued(column("key", Unicode))
            return select(1).select_from(items).where(items.c.key == key).correlate(SeedEntry).exists()

        def condition_present(condition_type: str) -> "ColumnElement[bool]":
            # Objectives without conditions store SQL NULL or the JSON text null, which OPENJSON rejects.
            conditions = case((JsonIsArray(SeedEntry.conditions) == true(), SeedEntry.conditions))
            items = JsonArrayItems(conditions).table_valued(column("value", Unicode))
            return (
                select(1)
                .select_from(items)
                .where(JsonScalar(items.c.value, "$.condition_type") == condition_type)
                .correlate(SeedEntry)
                .exists()
            )

        flags = [
            *(
                case((and_(objective, key_present(key)), 1), else_=0).label(f"metadata_{index}")
                for index, key in enumerate(keys)
            ),
            *(
                case((and_(objective, condition_present(condition_type)), 1), else_=0).label(f"condition_{index}")
                for index, condition_type in enumerate(types)
            ),
        ]
        # SQL Server requires correlated key-presence subqueries to be projected before aggregation.
        seeds = (
            select(
                SeedEntry.dataset_name,
                func.coalesce(SeedEntry.prompt_group_id, SeedEntry.id).label("group_id"),
                # Standalone seed IDs and explicit group IDs occupy different grouping namespaces.
                case((SeedEntry.prompt_group_id.is_(None), 1), else_=0).label("ungrouped"),
                # Bounded, because SQL Server is slow to group rows that carry unbounded text.
                sql_cast(SeedEntry.seed_type, String(MemoryInterface._MAX_GROUPED_KEYWORD)).label("seed_type"),
                sql_cast(SeedEntry.role, String(MemoryInterface._MAX_GROUPED_KEYWORD)).label("role"),
                *flags,
            )
            .where(SeedEntry.dataset_name.is_not(None), SeedEntry.dataset_name != "")
            .subquery()
        )
        prompt = seeds.c.seed_type == "prompt"

        def flag(condition: "ColumnElement[bool]") -> "ColumnElement[Any]":
            return case((condition, 1), else_=0)

        def seed_count(condition: "ColumnElement[bool]") -> "ColumnElement[Any]":
            return func.sum(flag(condition))

        # Each group's facts are columns here, so the outer query groups by plain columns. SQL Server can't
        # match bound parameters repeated in SELECT and GROUP BY (see attack_analytics_query.py).
        groups = (
            select(
                seeds.c.dataset_name,
                flag(seed_count(seeds.c.seed_type == "objective") == 1).label("single_objective"),
                flag(func.count() == 1).label("single_seed"),
                # Unset roles can hydrate as user or inherit their sequence's role; keep them unverified.
                flag(seed_count(and_(prompt, or_(seeds.c.role == "user", seeds.c.role.is_(None)))) > 0).label(
                    "has_user_prompt"
                ),
                flag(seed_count(and_(prompt, seeds.c.role != "user")) > 0).label("has_non_user_prompt"),
                flag(seed_count(seeds.c.seed_type == "simulated_conversation") > 0).label("has_simulated_conversation"),
                *(func.max(seeds.c[fact.name]).label(fact.name) for fact in flags),
            )
            .group_by(seeds.c.dataset_name, seeds.c.ungrouped, seeds.c.group_id)
            .subquery()
        )
        columns = [
            groups.c.dataset_name,
            groups.c.single_objective,
            groups.c.single_seed,
            groups.c.has_user_prompt,
            groups.c.has_non_user_prompt,
            groups.c.has_simulated_conversation,
            *(groups.c[fact.name] for fact in flags),
        ]
        return select(*columns, func.count().label("group_count")).group_by(*columns)

    def _execute_get_seed_dataset_group_profiles(
        self, *, metadata_keys: Sequence[str], condition_types: Sequence[str]
    ) -> Sequence[SeedDatasetGroupProfile]:
        keys = tuple(dict.fromkeys(metadata_keys))
        types = tuple(dict.fromkeys(condition_types))
        statement = self._build_seed_dataset_group_profiles_statement(metadata_keys=keys, condition_types=types)
        with closing(self._get_session()) as session:
            rows = session.execute(statement).mappings().all()
        return [
            SeedDatasetGroupProfile(
                dataset_name=row["dataset_name"],
                group_count=int(row["group_count"]),
                single_objective=bool(row["single_objective"]),
                single_seed=bool(row["single_seed"]),
                has_user_prompt=bool(row["has_user_prompt"]),
                has_non_user_prompt=bool(row["has_non_user_prompt"]),
                has_simulated_conversation=bool(row["has_simulated_conversation"]),
                metadata_keys=tuple(key for index, key in enumerate(keys) if row[f"metadata_{index}"]),
                condition_types=tuple(name for index, name in enumerate(types) if row[f"condition_{index}"]),
            )
            for row in rows
        ]

    async def get_seed_dataset_group_profiles_async(
        self, *, metadata_keys: Sequence[str] = (), condition_types: Sequence[str] = ()
    ) -> Sequence[SeedDatasetGroupProfile]:
        """
        Read compressed group structure without hydrating seeds, policies, or prompt values.

        Args:
            metadata_keys (Sequence[str]): Objective metadata keys whose presence each profile reports.
            condition_types (Sequence[str]): Condition discriminators, such as ``"satisfies_rubric"``, whose
                presence on the objective each profile reports.

        Returns:
            Sequence[SeedDatasetGroupProfile]: Counts of groups sharing the same stored structural facts.
        """
        return await self._run_database_operation_async(
            self._execute_get_seed_dataset_group_profiles,
            metadata_keys=tuple(metadata_keys),
            condition_types=tuple(condition_types),
        )

    # Longest text SQL Server groups by hash; NVARCHAR can't be bounded higher.
    _MAX_GROUPED_TEXT: ClassVar[int] = 4000
    # Longer than any data type, seed type, or role.
    _MAX_GROUPED_KEYWORD: ClassVar[int] = 64

    @staticmethod
    def _seed_inline_media_counts(scope: "ColumnElement[bool]") -> Any:
        """
        Build a subquery counting, per dataset, the media prompts rows show with their main prompt.

        This applies ``SeedDatasetSummary``'s row definition with one grouping per row. Objectives
        are always text, so a row's main seed is a prompt exactly when the row has no objective: its
        first text prompt, or in a row without text its first inline media prompt. That turn has no
        sequence when any of those prompts lacks one, and is otherwise their lowest sequence. The
        row shows that turn's inline media prompts, other than the main seed itself. A seed without
        a group is a row by itself, so it shows nothing beside it. NULL and empty dataset names
        share the key ``""``.

        Args:
            scope (ColumnElement[bool]): The seeds to count: every seed of one or more datasets.

        Returns:
            Any: A subquery with ``dataset_key`` and ``inline_media`` columns.
        """
        # Inline literal: SQL Server does not match a SELECT parameter to the same GROUP BY parameter.
        dataset_key = func.coalesce(SeedEntry.dataset_name, literal("", literal_execute=True))
        media_types = sorted(INLINE_MEDIA_DATA_TYPES)
        is_text = SeedEntry.data_type == "text"
        is_media = SeedEntry.data_type.in_(media_types)

        def first_turn(leads: "ColumnElement[bool]") -> Any:
            unsequenced = func.max(case((and_(leads, SeedEntry.sequence.is_(None)), 1), else_=0))
            return case((unsequenced == 1, null()), else_=func.min(case((leads, SeedEntry.sequence))))

        led_by_text = func.max(case((is_text, 1), else_=0))
        rows = (
            select(
                SeedEntry.prompt_group_id.label("group_id"),
                dataset_key.label("dataset_key"),
                led_by_text.label("led_by_text"),
                case((led_by_text == 1, first_turn(is_text)), else_=first_turn(is_media)).label("main_turn"),
            )
            .where(SeedEntry.prompt_group_id.is_not(None), SeedEntry.seed_type != "simulated_conversation", scope)
            .group_by(SeedEntry.prompt_group_id, dataset_key)
            .having(func.max(case((SeedEntry.seed_type == "objective", 1), else_=0)) == 0)
            .subquery()
        )
        media = aliased(SeedEntry)
        same_row = and_(
            media.prompt_group_id == rows.c.group_id,
            func.coalesce(media.dataset_name, "") == rows.c.dataset_key,
        )
        same_turn = or_(
            media.sequence == rows.c.main_turn,
            and_(media.sequence.is_(None), rows.c.main_turn.is_(None)),
        )
        # A row without text is led by one of its media, which is its main seed rather than shown beside it.
        media_led_rows = func.count(func.distinct(case((rows.c.led_by_text == 0, rows.c.group_id))))
        return (
            select(rows.c.dataset_key, (func.count() - media_led_rows).label("inline_media"))
            .select_from(rows.join(media, and_(same_row, same_turn)))
            .where(
                # The join alone would read every stored seed. Compared by name instead of ID, SQLite would read
                # the whole dataset again for each row.
                media.id.in_(select(SeedEntry.id).where(scope)),
                media.seed_type == "prompt",
                media.data_type.in_(media_types),
            )
            .group_by(rows.c.dataset_key)
            .subquery()
        )

    @classmethod
    def _seed_dataset_summary_statement(cls, *, scope: "ColumnElement[bool]") -> "Select[Any]":
        """
        Build a query of each dataset's counts and distinct metadata among the matching seeds.

        Datasets group by the collated ``dataset_name`` column, and NULL and empty names share the name ``""``.

        Seeds are grouped into seed groups before they are counted, because SQL Server reads the seeds again for
        every COUNT(DISTINCT ...). It also groups bounded text by hash but sorts to group unbounded text, so category
        lists are compared as bounded text, and each longer list gets its own row.

        Args:
            scope (ColumnElement[bool]): The seeds to read.

        Returns:
            Select[Any]: Rows with a dataset's counts and one of its combinations of metadata.
        """
        unnamed = or_(SeedEntry.dataset_name.is_(None), SeedEntry.dataset_name == "")
        # Typed like the column: an untyped value is sent as unbounded text, which would unbound the grouped name too.
        no_name = literal("", type_=SeedEntry.dataset_name.type)
        group_id = func.coalesce(SeedEntry.prompt_group_id, SeedEntry.id).label("group_id")
        objective = case((SeedEntry.seed_type == "objective", 1), else_=0).label("objective")
        # Separate, because a CASE over the name would lose its collation on SQLite.
        seeds = union_all(
            select(SeedEntry.dataset_name, group_id, objective).where(scope, not_(unnamed)),
            select(no_name.label("dataset_name"), group_id, objective).where(scope, unnamed),
        ).subquery()
        seed_groups = (
            select(
                seeds.c.dataset_name,
                func.count().label("seed_pieces"),
                func.sum(seeds.c.objective).label("objectives"),
                func.max(seeds.c.objective).label("has_objective"),
            )
            .group_by(seeds.c.dataset_name, seeds.c.group_id)
            .subquery()
        )
        counts = (
            select(
                seed_groups.c.dataset_name,
                func.sum(seed_groups.c.seed_pieces).label("seed_pieces"),
                func.count().label("seed_group_count"),
                func.sum(seed_groups.c.objectives).label("objectives"),
                func.sum(seed_groups.c.has_objective).label("objective_rows"),
            )
            .group_by(seed_groups.c.dataset_name)
            .subquery()
        )
        facts = [
            case((unnamed, no_name), else_=SeedEntry.dataset_name).label("dataset_name"),
            sql_cast(SeedEntry.data_type, String(cls._MAX_GROUPED_KEYWORD)).label("data_type"),
            sql_cast(SeedEntry.seed_type, String(cls._MAX_GROUPED_KEYWORD)).label("seed_type"),
            SeedEntry.origin,
        ]
        bounded_categories = type_coerce(
            sql_cast(SeedEntry.harm_categories, Unicode(cls._MAX_GROUPED_TEXT)), SeedEntry.harm_categories.type
        )
        too_long = func.coalesce(func.length(sql_cast(SeedEntry.harm_categories, Unicode)), 0) > cls._MAX_GROUPED_TEXT
        metadata = union_all(
            select(*facts, bounded_categories.label("harm_categories")).where(scope, not_(too_long)).distinct(),
            select(*facts, SeedEntry.harm_categories).where(scope, too_long),
        ).subquery()
        return select(
            *counts.c, metadata.c.data_type, metadata.c.seed_type, metadata.c.origin, metadata.c.harm_categories
        ).select_from(counts.join(metadata, counts.c.dataset_name == metadata.c.dataset_name))

    def _execute_get_seed_dataset_summaries(
        self, *, scope: "ColumnElement[bool] | None" = None
    ) -> Sequence[SeedDatasetSummary]:
        """
        Return aggregate metadata for datasets already loaded in memory.

        The queries intentionally project only dataset metadata and counts. Seed values and
        media are never hydrated, so callers can build dataset cards without materializing
        every prompt or fetching providers.

        Inline media are left uncounted, so ``inline_media`` is None: counting them groups every
        row's seeds, which would make each listing of all datasets several times slower.

        Args:
            scope (ColumnElement[bool] | None): Restricts the summaries to the matching seeds.
                Without it, every dataset is summarized.

        Returns:
            Sequence[SeedDatasetSummary]: One summary for each stored dataset in scope, ordered by name,
            then a single deterministic entry for seeds without a dataset name.
        """
        try:
            statement = self._seed_dataset_summary_statement(scope=true() if scope is None else scope)
            with closing(self._get_session()) as session:
                rows = session.execute(statement).mappings().all()

            summaries_by_dataset: dict[str | None, dict[str, Any]] = {}
            for row in rows:
                dataset_name = row["dataset_name"] or None
                if dataset_name not in summaries_by_dataset:
                    summaries_by_dataset[dataset_name] = {
                        "seed_pieces": int(row["seed_pieces"] or 0),
                        "seed_group_count": int(row["seed_group_count"] or 0),
                        "objectives": int(row["objectives"] or 0),
                        "objective_rows": int(row["objective_rows"] or 0),
                        "modalities": set(),
                        "harm_categories": set(),
                        "has_unlabeled_harm_categories": False,
                        "origins": set(),
                        "seed_types": set(),
                    }
                summary = summaries_by_dataset[dataset_name]
                if row["origin"]:
                    summary["origins"].add(row["origin"])
                if row["seed_type"]:
                    summary["seed_types"].add(row["seed_type"])
                if row["data_type"]:
                    summary["modalities"].add(row["data_type"])
                categories = row["harm_categories"] or []
                if categories:
                    summary["harm_categories"].update(categories)
                else:
                    summary["has_unlabeled_harm_categories"] = True

            return [
                SeedDatasetSummary(
                    dataset_name=dataset_name,
                    seed_group_count=summaries_by_dataset[dataset_name]["seed_group_count"],
                    seed_pieces=summaries_by_dataset[dataset_name]["seed_pieces"],
                    objectives=summaries_by_dataset[dataset_name]["objectives"],
                    objective_rows=summaries_by_dataset[dataset_name]["objective_rows"],
                    modalities=tuple(sorted(summaries_by_dataset[dataset_name]["modalities"])),
                    harm_categories=tuple(sorted(summaries_by_dataset[dataset_name]["harm_categories"])),
                    has_unlabeled_harm_categories=summaries_by_dataset[dataset_name]["has_unlabeled_harm_categories"],
                    origins=tuple(sorted(summaries_by_dataset[dataset_name]["origins"])),
                    seed_types=tuple(sorted(summaries_by_dataset[dataset_name]["seed_types"])),
                )
                for dataset_name in sorted(summaries_by_dataset, key=lambda name: (name is None, name or ""))
            ]
        except Exception as e:
            logger.exception(f"Failed to retrieve dataset summaries with error {e}")
            raise

    @staticmethod
    def _seed_provenance_statement(scope: "ColumnElement[bool]") -> "Select[list[str] | None, list[str] | None, Any]":
        """
        Build a query of the distinct author and group lists among the matching seeds and when each was first added.

        Args:
            scope (ColumnElement[bool]): The seeds to read, such as one dataset's.

        Returns:
            Select[Any]: Rows with ``authors``, ``groups``, and ``first_added_at`` columns.
        """
        return (
            select(SeedEntry.authors, SeedEntry.groups, func.min(SeedEntry.date_added).label("first_added_at"))
            .where(scope)
            .group_by(SeedEntry.authors, SeedEntry.groups)
            .with_statement_hint(PLAN_FOR_EACH_DATASET, dialect_name="mssql")
        )

    def _execute_get_seed_dataset_summary(self, *, dataset_name: str | None) -> SeedDatasetSummary | None:
        """
        Summarize one stored dataset, counting inline media and reading its authors, groups, and first added time.

        Authors and groups follow the order the seeds were added: the lists of the earliest-added seeds first,
        then each name not yet listed. Lists added at the same time go in order of their names, so every
        backend returns the same order.

        Args:
            dataset_name (str | None): The dataset; None or an empty name selects the seeds without a dataset name.

        Returns:
            SeedDatasetSummary | None: The summary, or None when the dataset stores no seeds.
        """
        scope = self._seed_group_scope(dataset_names=[dataset_name])
        summaries = self._execute_get_seed_dataset_summaries(scope=scope)
        if not summaries:
            return None
        with closing(self._get_session()) as session:
            rows = session.execute(self._seed_provenance_statement(scope)).all()
            inline_media = 0
            # Counting inline media groups the seeds again, so datasets without media skip it.
            if INLINE_MEDIA_DATA_TYPES.intersection(summaries[0].modalities):
                inline_media = session.scalar(select(self._seed_inline_media_counts(scope).c.inline_media)) or 0
        ordered = sorted(rows, key=lambda row: (row.first_added_at, tuple(row.authors or ()), tuple(row.groups or ())))
        return replace(
            summaries[0],
            inline_media=inline_media,
            authors=SeedDatasetSummary.merge_names(row.authors for row in ordered),
            groups=SeedDatasetSummary.merge_names(row.groups for row in ordered),
            first_added_at=ordered[0].first_added_at if ordered else None,
        )

    @staticmethod
    def _seed_group_scope(*, dataset_names: Sequence[str | None]) -> "ColumnElement[bool]":
        """
        Select the stored seeds of the named datasets, binding each name once.

        Names are compared as the database compares them, so on SQL Server's default collation a name
        matches the stored names that differ from it only in case.

        Args:
            dataset_names (Sequence[str | None]): Distinct dataset names. None or an empty name selects the
                seeds without a dataset name, NULL or empty, as one population.

        Returns:
            ColumnElement[bool]: A condition on the unaliased seed table.
        """
        named = [name for name in dataset_names if name]
        scopes: list[Any] = []
        if len(named) == 1:
            scopes.append(SeedEntry.dataset_name == named[0])
        elif named:
            scopes.append(SeedEntry.dataset_name.in_(named))
        if len(named) < len(dataset_names):
            scopes.append(or_(SeedEntry.dataset_name.is_(None), SeedEntry.dataset_name == ""))
        return or_(*scopes)

    def _matching_dataset_seed_groups(
        self,
        *,
        scope: "ColumnElement[bool]",
        data_types: Sequence[PromptDataType] | None,
        harm_categories: Sequence[str] | None,
        seed_types: Sequence[SeedType] | None,
        value_search: str | None,
        value_pattern: str | None,
    ) -> Any:
        """
        Group one dataset's members into the seed groups that match every filter.

        ``scope`` selects the dataset's seeds. Each filter keeps the seed groups with a member in the dataset
        that matches it, through a subquery over the dataset's seeds, so different members can satisfy
        different filters. Rows group by the group ID alone, since they all belong to one dataset. The
        subqueries use the unaliased table because the dialect
        JSON array match emits SQL text that references the table name.

        Returns:
            Any: A subquery with ``group_id``, ``group_id_key``, and ``first_added`` columns.
        """
        logical_id = func.coalesce(SeedEntry.prompt_group_id, SeedEntry.id)
        logical_id_key = func.lower(sql_cast(logical_id, String(36)))
        conditions = self._seed_group_filters(
            data_types=data_types,
            harm_categories=harm_categories,
            seed_types=seed_types,
            value_search=value_search,
            value_pattern=value_pattern,
        )
        return (
            select(
                logical_id.label("group_id"),
                logical_id_key.label("group_id_key"),
                func.min(SeedEntry.date_added).label("first_added"),
            )
            .where(
                scope,
                *(
                    logical_id.in_(select(logical_id).where(scope, condition).correlate(None))
                    for condition in conditions
                ),
            )
            .group_by(logical_id, logical_id_key)
            .subquery()
        )

    def _matching_seed_groups(
        self,
        *,
        dataset_names: Sequence[str | None],
        data_types: Sequence[PromptDataType] | None,
        harm_categories: Sequence[str] | None,
        seed_types: Sequence[SeedType] | None,
        value_search: str | None,
        value_pattern: str | None,
    ) -> Any:
        """
        Group the members of several datasets into the (dataset, seed group) rows that match every filter.

        One select reads the members and binds the dataset names once, whatever the number of filters.
        It flags each member once per active filter, and a row is kept when each flag is set on some
        member of that row, so every filter is matched within the row's own dataset and different members
        can satisfy different filters. Repeating the name list once per filter made SQL Server fail to
        plan a two-filter search over 65 datasets (error 8623). The flags are computed in a derived table
        because SQL Server can't aggregate an expression that contains a subquery, as the harm-category
        match does (error 130). The member select uses the unaliased table because the dialect JSON array
        match emits SQL text that references the table name. The seeds without a dataset name group under
        the empty name, computed in the derived table so the outer grouping names a column rather than an
        expression with a bound parameter. One group ID can be stored in several datasets, so each row
        also carries the canonical text of its smallest member seed ID, which no other row shares.

        Returns:
            Any: A subquery with ``dataset_name`` (empty for the seeds without one), ``group_id``,
            ``group_id_key``, ``seed_key``, and ``first_added`` columns.
        """
        logical_id = func.coalesce(SeedEntry.prompt_group_id, SeedEntry.id)
        conditions = self._seed_group_filters(
            data_types=data_types,
            harm_categories=harm_categories,
            seed_types=seed_types,
            value_search=value_search,
            value_pattern=value_pattern,
        )
        members = (
            select(
                func.coalesce(SeedEntry.dataset_name, "").label("dataset_name"),
                logical_id.label("group_id"),
                func.lower(sql_cast(logical_id, String(36))).label("group_id_key"),
                func.lower(sql_cast(SeedEntry.id, String(36))).label("seed_key"),
                SeedEntry.date_added.label("date_added"),
                *(case((condition, 1), else_=0).label(f"match_{index}") for index, condition in enumerate(conditions)),
            )
            .where(self._seed_group_scope(dataset_names=dataset_names))
            .subquery()
        )
        keys = [members.c.dataset_name, members.c.group_id, members.c.group_id_key]
        return (
            select(
                *keys,
                func.min(members.c.seed_key).label("seed_key"),
                func.min(members.c.date_added).label("first_added"),
            )
            .group_by(*keys)
            .having(*(func.max(members.c[f"match_{index}"]) == 1 for index in range(len(conditions))))
            .subquery()
        )

    def _seed_group_filters(
        self,
        *,
        data_types: Sequence[PromptDataType] | None,
        harm_categories: Sequence[str] | None,
        seed_types: Sequence[SeedType] | None,
        value_search: str | None,
        value_pattern: str | None,
    ) -> list[Any]:
        """
        Build one condition on a single stored seed for each active filter.

        A seed group matches a filter when any of its members matches that filter's condition.

        Returns:
            list[Any]: SQLAlchemy conditions on the unaliased seed table.
        """
        member_conditions: list[Any] = []
        if data_types:
            member_conditions.append(SeedEntry.data_type.in_(list(data_types)))
        if harm_categories:
            member_conditions.append(
                self._get_condition_json_array_match(
                    json_column=SeedEntry.harm_categories,
                    property_path="$",
                    array_to_match=list(harm_categories),
                    match_mode="any",
                )
            )
        if seed_types:
            member_conditions.append(SeedEntry.seed_type.in_(list(seed_types)))
        validate_text_search(value=value_search, pattern=value_pattern)
        if value_search or value_pattern is not None:
            # A simulated-conversation value is JSON, so its keys would match common words such as "prompt".
            member_conditions.append(
                and_(
                    SeedEntry.data_type == "text",
                    SeedEntry.seed_type != "simulated_conversation",
                    text_match(
                        column=SeedEntry.value,
                        value=value_search,
                        pattern=value_pattern,
                        casefold=value_pattern is None,
                    ),
                )
            )
        return member_conditions

    @staticmethod
    def _get_ordered_seed_members(*, session: Session, conditions: Sequence[Any]) -> Sequence[SeedEntry]:
        """
        Read the stored seeds that match every condition in member order.

        Every reader of a seed group's members uses this order, so a seed group's fingerprint
        is the same whichever reader built it.

        Args:
            session (Session): The session to read with.
            conditions (Sequence[Any]): SQLAlchemy conditions to combine with AND.

        Returns:
            Sequence[SeedEntry]: Objectives first, then seeds by sequence and ID.
        """
        return session.scalars(
            select(SeedEntry)
            .where(*conditions)
            .order_by(
                case((SeedEntry.seed_type == "objective", 0), else_=1),
                SeedEntry.sequence,
                func.lower(sql_cast(SeedEntry.id, String(36))),
            )
        ).all()

    @staticmethod
    def _read_seed_record(entry: SeedEntry) -> SeedRecord:
        """
        Read a stored seed's record, reporting a field that can't be read as damaged stored data.

        Returns:
            SeedRecord: The stored record.

        Raises:
            MemoryDataException: If a stored field, such as the origin or a decomposition path, can't be read.
        """
        try:
            return entry.get_seed_record()
        except ValueError as error:
            dataset = f"in dataset '{entry.dataset_name}'" if entry.dataset_name else "without a dataset name"
            raise MemoryDataException(message=f"Stored seed {entry.id} {dataset} can't be read: {error}") from error

    @staticmethod
    def _get_dataset_seed_group_members(
        *, session: Session, scope: "ColumnElement[bool]", group_ids: Sequence[uuid.UUID]
    ) -> dict[uuid.UUID, list[SeedRecord]]:
        """
        Read all stored members of one dataset's seed groups without reconstructing seeds or resolving paths.

        Members are keyed by group ID within the dataset's scope, so they match the stored names the scope
        matches: on SQL Server's default collation, a name requested in another case finds every member.

        Args:
            session (Session): The session to read with.
            scope (ColumnElement[bool]): The dataset's seeds.
            group_ids (Sequence[uuid.UUID]): The group IDs: a ``prompt_group_id``, or the seed ID of a seed
                without a group.

        Returns:
            dict[uuid.UUID, list[SeedRecord]]: The stored members of each seed group in the order of
            ``group_ids``. Objectives come first, then seeds by sequence and ID. Groups without members are
            left out.

        Raises:
            MemoryDataException: If a stored member can't be read.
        """
        if not group_ids:
            return {}
        logical_id = func.coalesce(SeedEntry.prompt_group_id, SeedEntry.id)
        entries = MemoryInterface._get_ordered_seed_members(
            session=session, conditions=[scope, logical_id.in_(list(group_ids))]
        )
        seeds: dict[uuid.UUID, list[SeedRecord]] = {group_id: [] for group_id in group_ids}
        for entry in entries:
            seeds[entry.prompt_group_id or entry.id].append(MemoryInterface._read_seed_record(entry))
        return {group_id: members for group_id, members in seeds.items() if members}

    @staticmethod
    def _get_seed_group_members(
        *, session: Session, keys: Sequence[tuple[str | None, uuid.UUID]]
    ) -> dict[tuple[str | None, uuid.UUID], list[SeedRecord]]:
        """
        Read all stored members of seed groups in several datasets without reconstructing seeds or resolving paths.

        Each key is a stored dataset name, or None for the seeds without one, and a group ID: the
        ``prompt_group_id``, or the seed ID of a seed without a group. One select binds each name and each ID
        once, and the pairs are matched here by exact name, since SQL Server has no tuple IN.

        Returns:
            dict[tuple[str | None, uuid.UUID], list[SeedRecord]]: The stored members of each seed group in the
            order of ``keys``. Objectives come first, then seeds by sequence and ID. Keys without members are
            left out.

        Raises:
            MemoryDataException: If a stored member can't be read.
        """
        if not keys:
            return {}
        logical_id = func.coalesce(SeedEntry.prompt_group_id, SeedEntry.id)
        entries = MemoryInterface._get_ordered_seed_members(
            session=session,
            conditions=[
                MemoryInterface._seed_group_scope(dataset_names=list(dict.fromkeys(name for name, _ in keys))),
                logical_id.in_(sorted({group_id for _, group_id in keys})),
            ],
        )
        seeds: dict[tuple[str | None, uuid.UUID], list[SeedRecord]] = {key: [] for key in keys}
        for entry in entries:
            key = (entry.dataset_name or None, entry.prompt_group_id or entry.id)
            # The name and ID lists also match pairs that weren't asked for.
            if key in seeds:
                seeds[key].append(MemoryInterface._read_seed_record(entry))
        return {key: members for key, members in seeds.items() if members}

    def _execute_get_seed_group_page(
        self,
        *,
        dataset_names: Sequence[str | None],
        limit: int,
        after: DecodedKeysetCursor | None,
        data_types: Sequence[PromptDataType] | None,
        harm_categories: Sequence[str] | None,
        seed_types: Sequence[SeedType] | None,
        value_search: str | None,
        value_pattern: str | None,
    ) -> tuple[dict[tuple[str | None, uuid.UUID], list[SeedRecord]], int, DecodedKeysetCursor | None]:
        """
        Read one keyset page of complete stored seed groups from one or more datasets.

        Returns:
            tuple[dict[tuple[str | None, uuid.UUID], list[SeedRecord]], int, DecodedKeysetCursor | None]: The
            members of each seed group keyed by dataset name and group ID in page order, the number of seed
            groups that match the filters, and the sort key of the last seed group when more follow.
        """
        filters = {
            "data_types": data_types,
            "harm_categories": harm_categories,
            "seed_types": seed_types,
            "value_search": value_search,
            "value_pattern": value_pattern,
        }
        with closing(self._get_session()) as session:
            if len(dataset_names) == 1:
                scope = self._seed_group_scope(dataset_names=dataset_names)
                rows, total, next_after = self._read_seed_group_page(
                    session=session,
                    grouped=self._matching_dataset_seed_groups(scope=scope, **filters),
                    limit=limit,
                    after=after,
                    plan_for_dataset=True,
                )
                members = self._get_dataset_seed_group_members(
                    session=session, scope=scope, group_ids=[row["group_id"] for row in rows]
                )
                return {(dataset_names[0], group_id): seeds for group_id, seeds in members.items()}, total, next_after
            rows, total, next_after = self._read_seed_group_page(
                session=session,
                grouped=self._matching_seed_groups(dataset_names=dataset_names, **filters),
                limit=limit,
                after=after,
            )
            keyed = self._get_seed_group_members(
                session=session, keys=[(row["dataset_name"] or None, row["group_id"]) for row in rows]
            )
        return keyed, total, next_after

    @staticmethod
    def _read_seed_group_page(
        *,
        session: Session,
        grouped: Any,
        limit: int,
        after: DecodedKeysetCursor | None,
        plan_for_dataset: bool = False,
    ) -> tuple[list[Any], int, DecodedKeysetCursor | None]:
        """
        Read the keys of one page of seed groups, newest first.

        ``grouped`` has one row per matching seed group: its ``group_id``; the canonical text of that ID as
        ``group_id_key``; its earliest ``date_added`` as ``first_added``; and, when one group ID can be
        several rows, the canonical text of its smallest member seed ID as ``seed_key``. Seed groups are
        ordered by ``first_added``, then by ``group_id_key``, then by any ``seed_key``, all descending.
        ``plan_for_dataset`` is set when ``grouped`` reads one dataset, so SQL Server plans for its size.

        Returns:
            tuple[list[Any], int, DecodedKeysetCursor | None]: The page's rows, the number of matching seed
            groups, and the sort key of the last row, with its ``seed_key`` as the tiebreaker, when more
            rows follow.
        """
        seed_key = grouped.c.get("seed_key")
        order = [grouped.c.first_added, grouped.c.group_id_key, *([seed_key] if seed_key is not None else [])]
        page, count = select(grouped), select(func.count()).select_from(grouped)
        if plan_for_dataset:
            page = page.with_statement_hint(PLAN_FOR_EACH_DATASET, dialect_name="mssql")
            count = count.with_statement_hint(PLAN_FOR_EACH_DATASET, dialect_name="mssql")
        if after is not None:
            anchor = [after.timestamp, str(uuid.UUID(after.identifier)), after.tiebreaker][: len(order)]
            # Rows after the anchor in descending order: an earlier key, or an equal key and an earlier next one.
            seek = order[-1] < anchor[-1]
            for column, value in zip(reversed(order[:-1]), reversed(anchor[:-1]), strict=True):
                seek = or_(column < value, and_(column == value, seek))
            page = page.where(seek)
        total = session.execute(count).scalar_one()
        rows = session.execute(page.order_by(*(column.desc() for column in order)).limit(limit + 1)).mappings().all()
        next_after = None
        if len(rows) > limit:
            last = rows[limit - 1]
            next_after = DecodedKeysetCursor(
                timestamp=last["first_added"], identifier=str(last["group_id"]), tiebreaker=last.get("seed_key")
            )
        return list(rows[:limit]), total, next_after

    def _execute_get_newest_objective_seed_group_members(
        self, *, dataset_names: Sequence[str]
    ) -> dict[str, list[SeedRecord]]:
        """
        Read the newest seed group with an objective in each named dataset, without counting or paging.

        Returns:
            dict[str, list[SeedRecord]]: The stored members of each dataset's seed group, objectives first.
        """
        logical_id = func.coalesce(SeedEntry.prompt_group_id, SeedEntry.id)
        logical_id_key = func.lower(sql_cast(logical_id, String(36)))
        members: dict[str, list[SeedRecord]] = {}
        with closing(self._get_session()) as session:
            # The member read binds a name and a group ID per dataset, so half the bind limit fits both.
            batch = max(1, self._MAX_BIND_VARS // 2)
            for start in range(0, len(dataset_names), batch):
                names = list(dataset_names[start : start + batch])
                grouped = (
                    select(
                        SeedEntry.dataset_name.label("dataset_name"),
                        logical_id.label("group_id"),
                        logical_id_key.label("group_id_key"),
                        func.min(SeedEntry.date_added).label("first_added"),
                    )
                    .where(SeedEntry.dataset_name.in_(names))
                    .group_by(SeedEntry.dataset_name, logical_id, logical_id_key)
                    .having(func.max(case((SeedEntry.seed_type == "objective", 1), else_=0)) == 1)
                    .subquery()
                )
                ranked = select(
                    grouped.c.dataset_name,
                    grouped.c.group_id,
                    func.row_number()
                    .over(
                        partition_by=grouped.c.dataset_name,
                        order_by=(grouped.c.first_added.desc(), grouped.c.group_id_key.desc()),
                    )
                    .label("rank"),
                ).subquery()
                newest = {
                    row.dataset_name: row.group_id
                    for row in session.execute(
                        select(ranked.c.dataset_name, ranked.c.group_id).where(ranked.c.rank == 1)
                    )
                }
                if not newest:
                    continue
                entries = self._get_ordered_seed_members(
                    session=session,
                    conditions=[SeedEntry.dataset_name.in_(list(newest)), logical_id.in_(list(newest.values()))],
                )
                for entry in entries:
                    if newest[entry.dataset_name] == (entry.prompt_group_id or entry.id):
                        members.setdefault(entry.dataset_name, []).append(entry.get_seed_record())
        return members

    def _execute_get_seed_group_members(self, *, dataset_name: str | None, group_id: uuid.UUID) -> list[SeedRecord]:
        """
        Read one complete stored seed group.

        Returns:
            list[SeedRecord]: The stored members. The list is empty if the dataset does not contain the seed group.
        """
        with closing(self._get_session()) as session:
            members = self._get_dataset_seed_group_members(
                session=session, scope=self._seed_group_scope(dataset_names=[dataset_name]), group_ids=[group_id]
            )
        return members.get(group_id, [])

    def _execute_get_seed_group_members_by_ids(
        self, *, dataset_name: str | None, group_ids: Sequence[uuid.UUID]
    ) -> dict[uuid.UUID, list[SeedRecord]]:
        """
        Read the stored members of specific seed groups in one dataset.

        Returns:
            dict[uuid.UUID, list[SeedRecord]]: Members keyed by the requested ids that this
            dataset contains, in request order. Ids with no members are omitted.
        """
        if not group_ids:
            return {}
        with closing(self._get_session()) as session:
            return self._get_dataset_seed_group_members(
                session=session, scope=self._seed_group_scope(dataset_names=[dataset_name]), group_ids=group_ids
            )

    def _execute_get_seed_dataset_names(self) -> Sequence[str]:
        """
        Return a list of all seed dataset names in the memory storage.

        Returns:
            Sequence[str]: A list of unique dataset names.

        Raises:
            SQLAlchemyError: If the dataset-name query fails.
        """
        try:
            with closing(self._get_session()) as session:
                statement = (
                    select(SeedEntry.dataset_name)
                    .where(SeedEntry.dataset_name.isnot(None), SeedEntry.dataset_name != "")
                    .distinct()
                )
                # SeedEntry.dataset_name has no Mapped annotation, so the rows are typed Any.
                return [name for name in session.scalars(statement).all() if isinstance(name, str)]
        except SQLAlchemyError as e:
            logger.exception(f"Failed to retrieve dataset names with error {e}")
            raise

    async def replace_seeds_for_dataset_async(
        self, *, dataset_name: str, seeds: Sequence[Seed[Any]], added_by: str | None = None
    ) -> int:
        """
        Atomically replace all stored seeds for a dataset with a new set.

        Every existing ``SeedPromptEntries`` row for ``dataset_name`` is deleted and the provided
        seeds are inserted in a single transaction and commit; if the insert fails the delete is
        rolled back with it, so the previously stored seeds are preserved. Seeds are prepared
        (media serialized, SHA256 computed) before the transaction opens. Deduplication is
        intentionally skipped: this is a full replace, so the provided seeds are stored as given.

        The isolation guarantee is the database transaction boundary: a reader that queries after
        the commit sees the complete new set. This holds on the file-backed SQLite and Azure SQL
        backends, where each session has its own connection. The in-memory SQLite backend shares a
        single connection across all sessions, so it does not isolate concurrent sessions from one
        another; callers that need to read a dataset while it is being replaced should use a
        file-backed or Azure SQL backend. ``RefreshDatasets`` replaces datasets sequentially, so it
        does not rely on cross-session isolation.

        ``SeedPromptEntries`` has no dependent foreign keys, so no related rows are removed first.
        Deleting media-backed seeds (``image_path``, ``audio_path``, ``video_path``) removes only the
        database rows; any serialized media files they reference are left on disk. This matches every
        other seed-delete path and results in disk bloat, not data loss.

        Args:
            dataset_name (str): The name of the dataset whose seeds should be replaced.
            seeds (Sequence[Seed]): The new seeds to store for the dataset; must be non-empty and
                every seed's ``dataset_name`` must equal ``dataset_name``.
            added_by (str | None): The user to attribute the new seeds to.

        Returns:
            int: The number of ``SeedPromptEntries`` deleted before the new seeds were inserted.

        Raises:
            ValueError: If ``dataset_name`` is empty, ``seeds`` is empty, a seed belongs
                to another dataset, or the seed groups are structurally invalid.
            SQLAlchemyError: If the replacement fails; the transaction is rolled back first.
        """
        self._validate_seed_replacement(dataset_name=dataset_name, seeds=seeds)
        await self._prepare_seeds_for_storage_async(seeds=seeds, added_by=added_by)
        return await self.replace_prepared_seed_batch_async(
            dataset_name=dataset_name, batch=PreparedSeedBatch(_seeds=tuple(seeds))
        )

    async def replace_prepared_seed_batch_async(self, *, dataset_name: str, batch: PreparedSeedBatch) -> int:
        """
        Atomically replace a dataset with the prepared snapshot, without reprocessing media or hashes.

        Args:
            dataset_name (str): Dataset whose rows are replaced.
            batch (PreparedSeedBatch): The snapshot returned by ``prepare_seed_batch_async``.

        Returns:
            int: The number of replaced seed rows.
        """
        seeds = batch.seeds
        self._validate_seed_replacement(dataset_name=dataset_name, seeds=seeds)
        entries = [SeedEntry(entry=seed) for seed in seeds]
        return await self._run_database_operation_async(
            self._replace_prepared_seeds, dataset_name=dataset_name, entries=entries
        )

    @staticmethod
    def _validate_seed_replacement(*, dataset_name: str, seeds: Sequence[Seed[Any]]) -> None:
        if not dataset_name:
            raise ValueError("dataset_name must be a non-empty string.")
        if not seeds:
            raise ValueError("seeds must be non-empty; refusing to replace a dataset with nothing.")
        mismatched = sorted(
            {seed.dataset_name for seed in seeds if seed.dataset_name != dataset_name},
            key=lambda name: (name is None, name or ""),
        )
        if mismatched:
            raise ValueError(
                f"All seeds must belong to dataset '{dataset_name}', but got mismatched "
                f"dataset_name(s): {mismatched}. Refusing to delete '{dataset_name}' and insert "
                "seeds tagged for another dataset."
            )

        SeedDataset.group_seed_prompts_by_prompt_group_id(seeds)
        split_decomposition_units(seeds)

    def _replace_prepared_seeds(self, *, dataset_name: str, entries: Sequence[SeedEntry]) -> int:
        """
        Replace one dataset in a single transaction.

        Returns:
            int: The number of deleted seed entries.

        Raises:
            SQLAlchemyError: If the replacement cannot be committed.
        """
        with closing(self._get_session()) as session:
            try:
                self._validate_decomposition_deletion(
                    session=session, seed_ids=select(SeedEntry.id).where(SeedEntry.dataset_name == dataset_name)
                )
                deleted = (
                    session.query(SeedEntry)
                    .filter(SeedEntry.dataset_name == dataset_name)
                    .delete(synchronize_session=False)
                )
                session.add_all(entries)
                session.commit()
                return deleted
            except SQLAlchemyError as e:
                session.rollback()
                logger.exception(f"Error replacing seeds for dataset {dataset_name}: {e}")
                raise

    async def add_seed_groups_to_memory_async(
        self, *, prompt_groups: Sequence[SeedGroup], added_by: str | None = None
    ) -> None:
        """
        Insert a list of seed groups into the memory storage.

        Seeds are deduplicated as in ``add_seeds_to_memory_async``. Each seed group is one copy
        unit: when it copies a stored group into another dataset, every member goes to that copy,
        including members whose dataset did not change. When a copied group shares a seed object with
        another group, the object keeps only one group's IDs; give each group its own
        ``model_copy()`` to use the groups again.

        Args:
            prompt_groups (Sequence[SeedGroup]): A list of prompt groups to insert.
            added_by (str): The user who added the prompt groups.

        Raises:
            ValueError: If a seed group does not have at least one seed.
            ValueError: If seed group IDs are inconsistent within the same seed group.
        """
        if not prompt_groups:
            raise ValueError("At least one prompt group must be provided.")
        # Validates the prompt group IDs and sets them if possible before storing the seeds.
        all_seeds: MutableSequence[Seed[Any]] = []
        input_groups: list[int] = []
        for group_index, prompt_group in enumerate(prompt_groups):
            if not prompt_group.seeds:
                raise ValueError("Seed group must have at least one seed.")
            # Determine the prompt group ID.
            # It should either be set uniformly or generated if not set.
            # Inconsistent prompt group IDs will raise an error.
            group_id_set = {seed.prompt_group_id for seed in prompt_group.seeds}
            if len(group_id_set) > 1:
                raise ValueError(
                    f"""Inconsistent 'prompt_group_id' attribute between members of the
                    same seed group. Found {group_id_set}"""
                )
            prompt_group_id = group_id_set.pop() or uuid.uuid4()
            for seed in prompt_group.seeds:
                seed.prompt_group_id = prompt_group_id

            all_seeds.extend(prompt_group.seeds)
            input_groups.extend([group_index] * len(prompt_group.seeds))
        await self._prepare_seeds_for_storage_async(seeds=all_seeds, added_by=added_by)
        await self._run_database_operation_async(
            self._insert_prepared_seeds, seeds=all_seeds, input_groups=input_groups
        )

    def _execute_get_seed_groups(
        self,
        *,
        value: str | None = None,
        value_pattern: str | None = None,
        value_sha256: Sequence[str] | None = None,
        dataset_name: str | None = None,
        dataset_name_pattern: str | None = None,
        data_types: Sequence[str] | None = None,
        harm_categories: Sequence[str] | None = None,
        harm_categories_patterns: Sequence[str] | None = None,
        added_by: str | None = None,
        authors: Sequence[str] | None = None,
        authors_patterns: Sequence[str] | None = None,
        groups: Sequence[str] | None = None,
        groups_patterns: Sequence[str] | None = None,
        source: str | None = None,
        seed_type: SeedType | None = None,
        origin: SeedOrigin | None = None,
        is_general_technique: bool | None = None,
        parameters: Sequence[str] | None = None,
        parameters_patterns: Sequence[str] | None = None,
        metadata: dict[str, str | int] | None = None,
        prompt_group_ids: Sequence[uuid.UUID] | None = None,
        group_length: Sequence[int] | None = None,
    ) -> Sequence[SeedGroup]:
        """
        Retrieve groups of seed prompts based on the provided filtering criteria.

        Args:
            origin (SeedOrigin | None): Match origin before expanding to complete groups.
            is_general_technique (bool | None, Optional): Match whether the seed represents a general attack technique
                before expanding to complete groups.
            value (str | None, Optional): The value to match by substring.
            value_pattern (str | None): Full case-insensitive LIKE pattern.
                '%' and '_' are wildcards; '/' escapes the next character.
            value_sha256 (Sequence[str] | None, Optional): SHA256 hash of value to filter seed groups by.
            dataset_name (str | None, Optional): Name of the dataset to match exactly.
            dataset_name_pattern (str | None, Optional): A full case-insensitive LIKE pattern for dataset names.
                Supports wildcards: % (any characters) and _ (single character).
                '/' escapes the next character; brackets, '*' and backslashes are literal.
                If both dataset_name and dataset_name_pattern are provided, dataset_name takes precedence.
            data_types (Sequence[str] | None, Optional): List of data types to filter seed prompts by
                (e.g., text, image_path).
            harm_categories (Sequence[str] | None, Optional): List of harm categories to filter seed prompts by.
            harm_categories_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            added_by (str | None, Optional): The user who added the seed groups to filter by.
            authors (Sequence[str] | None, Optional): List of authors to filter seed groups by.
            authors_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            groups (Sequence[str] | None, Optional): List of groups to filter seed groups by.
            groups_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            source (str | None, Optional): The source from which the seed prompts originated.
            seed_type (SeedType | None, Optional): The type of seed to filter by ("prompt", "objective", or
                "simulated_conversation").
            parameters (Sequence[str] | None, Optional): List of parameters to filter by.
            parameters_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            metadata (dict[str, str | int] | None, Optional): A free-form dictionary for tagging
                prompts with custom metadata.
            prompt_group_ids (Sequence[uuid.UUID] | None, Optional): List of prompt group IDs to filter by.
            group_length (Sequence[int] | None, Optional): The number of seeds in the group to filter by.

        Returns:
            Sequence[SeedGroup]: A list of `SeedGroup` objects that match the filtering criteria.
        """
        seeds = self._dispatch_memory_operation(
            "get_seeds",
            self._execute_get_seeds,
            value=value,
            value_pattern=value_pattern,
            value_sha256=value_sha256,
            dataset_name=dataset_name,
            dataset_name_pattern=dataset_name_pattern,
            data_types=data_types,
            harm_categories=harm_categories,
            harm_categories_patterns=harm_categories_patterns,
            added_by=added_by,
            authors=authors,
            authors_patterns=authors_patterns,
            groups=groups,
            groups_patterns=groups_patterns,
            source=source,
            seed_type=seed_type,
            origin=origin,
            is_general_technique=is_general_technique,
            parameters=parameters,
            parameters_patterns=parameters_patterns,
            metadata=metadata,
            prompt_group_ids=prompt_group_ids,
        )

        # If we have filtered seeds, we want to get all seeds in the same group
        # This allows us to filter by one modality (e.g. audio) and get the whole group (e.g. audio + text)
        if seeds:
            # A de-duplicated list, so the ids can be sliced into chunks.
            related_prompt_group_ids = list(
                dict.fromkeys(seed.prompt_group_id for seed in seeds if seed.prompt_group_id)
            )
            if related_prompt_group_ids:
                # Seeds without a group can't be found by group ID, so keep them as matched.
                ungrouped_seeds = [seed for seed in seeds if not seed.prompt_group_id]
                # One query per chunk, so a large match stays under the backend's bind variable limit.
                grouped_seeds = [
                    seed
                    for start in range(0, len(related_prompt_group_ids), self._MAX_BIND_VARS)
                    for seed in self._dispatch_memory_operation(
                        "get_seeds",
                        self._execute_get_seeds,
                        prompt_group_ids=related_prompt_group_ids[start : start + self._MAX_BIND_VARS],
                    )
                ]
                seeds = [*grouped_seeds, *ungrouped_seeds]

        # Deduplicate seeds to ensure we don't have duplicate prompts in the groups
        if seeds:
            seeds = list({seed.id: seed for seed in seeds}.values())

        seed_groups = SeedDataset.group_seed_prompts_by_prompt_group_id(seeds)

        if group_length:
            seed_groups = [group for group in seed_groups if len(group.seeds) in group_length]

        return seed_groups

    def _execute_add_attack_results_to_memory(self, *, attack_results: Sequence[AttackResult]) -> None:
        """
        Insert a list of attack results into the memory storage.
        The database model automatically calculates objective_sha256 for consistency.

        Raises:
            SQLAlchemyError: If the database transaction fails.
        """
        with closing(self._get_session()) as session:
            try:
                entries = [
                    self._add_attack_result_to_session(session=session, attack_result=attack_result)
                    for attack_result in attack_results
                ]
                self._recheck_activity_operations(session=session, entries=entries)
                session.commit()
            except SQLAlchemyError as error:
                session.rollback()
                if isinstance(error, IntegrityError):
                    self._raise_if_operations_missing(
                        session=session, operation_ids=_operation_ids(attack_results), error=error
                    )
                raise

    def _add_attack_result_to_session(self, *, session: Session, attack_result: AttackResult) -> AttackResultEntry:
        """
        Insert an attack and its identifier in the caller's transaction.

        Returns:
            The pending attack entry.
        """
        if attack_result.atomic_attack_identifier is not None:
            self._persist_identifier(
                session=session,
                identifier=AtomicAttackIdentifier.from_component_identifier(attack_result.atomic_attack_identifier),
            )
        entry = AttackResultEntry(entry=attack_result)
        self._validate_activity_operation(session=session, entry=entry)
        session.add(entry)
        return entry

    @staticmethod
    def _validate_activity_operation(
        *,
        session: Session,
        entry: AttackResultEntry | ScenarioResultEntry,
        existing: AttackResultEntry | ScenarioResultEntry | None = None,
    ) -> None:
        """
        Enforce saved references and keep Operation IDs and ID-attributed names unchanged on existing activity.

        Until 1.4.0, new activity may still carry only an Operation name, with a deprecation warning.

        TODO(PyRIT 1.4): Reject Operation names on new activity and drop the name checks.

        Raises:
            LookupError: If the supplied Operation does not exist.
            ValueError: If an existing ID, or the name of ID-attributed activity, changes.
        """
        if existing is not None:
            if entry.operation_id != existing.operation_id:
                raise ValueError("Operation attribution is immutable")
            _check_operation_name_change(existing=existing, incoming=_activity_operation_name(entry))
        elif entry.operation_id is None and _activity_operation_name(entry) is not None:
            print_deprecation_message(
                old_item="Saving activity with only an Operation name", new_item="operation_id", removed_in="1.4.0"
            )
        if entry.operation_id is not None and session.get(OperationEntry, entry.operation_id) is None:
            raise LookupError(f"Operation {entry.operation_id} not found")

    @staticmethod
    def _recheck_activity_operations(*, session: Session, entries: Sequence[Base]) -> None:
        """
        Check new activity's Operations again after inserting it, while this transaction holds the write lock.

        Raises:
            LookupError: If an Operation was deleted after the first check.
        """
        # SQLite does not enforce foreign keys, so a concurrent delete would otherwise orphan the activity.
        session.flush()
        MemoryInterface._raise_if_operations_missing(session=session, operation_ids=_operation_ids(entries))

    @staticmethod
    def _raise_if_operations_missing(
        *, session: Session, operation_ids: set[uuid.UUID], error: Exception | None = None
    ) -> None:
        """
        Report activity whose Operation no longer exists as a missing Operation.

        After a rolled-back insert, this separates a foreign-key failure from a deleted Operation, which
        SQL Server raises before the post-insert check runs, from unrelated integrity errors.

        Raises:
            LookupError: If one of the Operations does not exist.
        """
        if not operation_ids:
            return
        saved = set(session.scalars(select(OperationEntry.id).where(OperationEntry.id.in_(operation_ids))))
        if missing := operation_ids - saved:
            raise LookupError(f"Operation {next(iter(missing))} not found") from error

    def _execute_add_conversation_branches_to_attack(
        self,
        *,
        attack_result_id: str,
        conversations: Sequence[Conversation],
        message_pieces: Sequence[MessagePiece],
        source_conversation: Conversation | None = None,
        new_attack: AttackResult | None = None,
        expected_fields: Mapping[str, Any] | None = None,
        update_fields: Mapping[str, Any] | None = None,
        request_fingerprint: str | None = None,
        replace_conversation_pieces: Mapping[str, Sequence[MessagePiece]] | None = None,
    ) -> bool:
        """
        Atomically store initial or related conversations, pieces, and attack references.

        The caller prepares the copies. This method only persists them, preserving the usual
        conversation and message insertion invariants. A supplied source must still be an
        active objective conversation when the transaction acquires the attack's write lock.
        Supply ``new_attack`` to create the attack in the same transaction. An optional
        request fingerprint makes retries with the same conversation IDs idempotent. A prepared
        conversation that isn't a replacement must not be registered outside an attack.

        Returns:
            bool: True for an insert; False for an identical retry or a missing destination.

        Raises:
            ValueError: If the source is unrelated, branch IDs repeat, pieces belong elsewhere, or a legacy
                ``labels.operator`` / ``labels.operation`` alias is invalid or conflicts with the dedicated value.
            AttackStateConflictError: An expected field or creation identity changed, or a prepared
                conversation ID is already in use.
            IntegrityError: If persistence fails; the complete preparation is rolled back.
        """
        conversation_ids = [conversation.conversation_id for conversation in conversations]
        if len(set(conversation_ids)) != len(conversation_ids):
            raise ValueError("Prepared branch conversation IDs must be unique")
        replacements = replace_conversation_pieces or {}
        if not set(replacements).issubset(conversation_ids):
            raise ValueError("Replacement snapshots must belong to the prepared conversations")
        if source_conversation and source_conversation.conversation_id in conversation_ids:
            raise ValueError("A prepared branch cannot replace the source conversation")
        if any(not piece.not_in_memory and piece.conversation_id not in conversation_ids for piece in message_pieces):
            raise ValueError("Copied message pieces must belong to the prepared branches")
        for conversation in [*conversations, *([source_conversation] if source_conversation else [])]:
            if conversation.attack_result_id not in (None, attack_result_id):
                raise ValueError("Prepared conversations must belong to the destination attack")

        if new_attack and (
            new_attack.attack_result_id != attack_result_id or new_attack.conversation_id not in conversation_ids
        ):
            raise ValueError("The new attack must reference one of the prepared conversations")
        receipt_key = f"conversation_save:{','.join(sorted(conversation_ids))}"
        try:
            with closing(self._get_session()) as session, session.begin():
                entry = self._get_locked_attack_result(session=session, attack_result_id=attack_result_id)
                if (
                    request_fingerprint
                    and entry is not None
                    and (
                        (entry.attack_metadata or {}).get(receipt_key) == request_fingerprint
                        or (entry.attack_metadata or {}).get(f"{receipt_key}:{request_fingerprint}")
                    )
                ):
                    return False
                if new_attack is not None:
                    if entry is not None:
                        raise AttackStateConflictError("The creation identity is already in use")
                    entry = self._add_attack_result_to_session(session=session, attack_result=new_attack)
                elif entry is None:
                    return False
                self._check_attack_fields(entry=entry, expected_fields=expected_fields or {})
                if replacements:
                    active_ids = {entry.conversation_id, *(entry.pruned_conversation_ids or [])}
                    if not set(replacements).issubset(active_ids):
                        raise ValueError("Replacement conversations must belong to the destination attack")
                    self._check_conversation_history(session=session, expected=replacements)
                    piece_ids = [piece.id for pieces in replacements.values() for piece in pieces]
                    if piece_ids:
                        if (
                            session.query(ScoreEntry.id)
                            .filter(ScoreEntry.prompt_request_response_id.in_(piece_ids))
                            .first()
                        ):
                            raise AttackStateConflictError(
                                "Scored history cannot be replaced. Save a new conversation."
                            )
                        session.query(EmbeddingDataEntry).filter(EmbeddingDataEntry.id.in_(piece_ids)).delete(
                            synchronize_session=False
                        )
                        session.query(PromptMemoryEntry).filter(PromptMemoryEntry.id.in_(piece_ids)).delete(
                            synchronize_session=False
                        )
                if source_conversation is not None:
                    active_ids = {entry.conversation_id, *(entry.pruned_conversation_ids or [])}
                    if source_conversation.conversation_id not in active_ids:
                        raise ValueError("Source conversation is not an active objective conversation of this attack")
                    self._insert_conversation_in_session(
                        session=session,
                        conversation=source_conversation.model_copy(update={"attack_result_id": attack_result_id}),
                    )
                for conversation in conversations:
                    registered = (
                        None
                        if conversation.conversation_id in replacements
                        else session.get(ConversationEntry, conversation.conversation_id)
                    )
                    # An unowned conversation, such as an agent conversation, is never claimed by a branch.
                    if registered is not None and (request_fingerprint or registered.attack_result_id is None):
                        raise AttackStateConflictError("The creation identity is already in use")
                    self._insert_conversation_in_session(
                        session=session,
                        conversation=conversation.model_copy(update={"attack_result_id": attack_result_id}),
                    )
                self._add_message_pieces_to_session(session=session, message_pieces=message_pieces)
                pruned_ids = list(entry.pruned_conversation_ids or [])
                for conversation_id in conversation_ids:
                    if conversation_id != entry.conversation_id and conversation_id not in pruned_ids:
                        pruned_ids.append(conversation_id)
                entry.pruned_conversation_ids = pruned_ids or None
                self._apply_attack_fields_in_session(session=session, entry=entry, update_fields=update_fields or {})
                if request_fingerprint:
                    entry.attack_metadata = {
                        **(entry.attack_metadata or {}),
                        receipt_key: request_fingerprint,
                        f"{receipt_key}:{request_fingerprint}": True,
                    }
                entry.timestamp = datetime.now(UTC)
                if new_attack is not None:
                    self._recheck_activity_operations(session=session, entries=[entry])
            return True
        except IntegrityError as error:
            # A concurrent retry may have committed the same new attack before our insert.
            with closing(self._get_session()) as session:
                existing = session.get(AttackResultEntry, uuid.UUID(attack_result_id))
                if (
                    request_fingerprint
                    and existing is not None
                    and (
                        (existing.attack_metadata or {}).get(receipt_key) == request_fingerprint
                        or (existing.attack_metadata or {}).get(f"{receipt_key}:{request_fingerprint}")
                    )
                ):
                    return False
                self._raise_if_operations_missing(
                    session=session, operation_ids=_operation_ids([new_attack]), error=error
                )
            raise

    def _execute_update_attack_result_conditionally(
        self,
        *,
        attack_result_id: str,
        expected_fields: Mapping[str, Any],
        update_fields: Mapping[str, Any],
        conversation_target: ComponentIdentifier | None = None,
        expected_conversation_pieces: Mapping[str, Sequence[MessagePiece]] | None = None,
    ) -> bool:
        """
        Compare and update prepared fields and conversation targets in one transaction.

        Returns:
            True after a successful update.

        Raises:
            AttackStateConflictError: The attack changed or a conversation uses another target.
            ValueError: If a legacy ``labels.operator`` / ``labels.operation`` alias is invalid or conflicts
                with the dedicated value.
        """
        with closing(self._get_session()) as session, session.begin():
            entry = self._get_locked_attack_result(session=session, attack_result_id=attack_result_id)
            if entry is None:
                raise AttackStateConflictError("The destination attack no longer exists")
            self._check_attack_fields(entry=entry, expected_fields=expected_fields)
            if expected_conversation_pieces is not None:
                active_ids = {entry.conversation_id, *(entry.pruned_conversation_ids or [])}
                if active_ids != set(expected_conversation_pieces):
                    raise AttackStateConflictError("The attack's conversation set changed. Retry target selection.")
                self._check_conversation_history(session=session, expected=expected_conversation_pieces)
            if conversation_target is not None:
                target = TargetIdentifier.from_component_identifier(conversation_target)
                self._persist_target_identifier(session=session, target_identifier=target)
                for conversation_id in {entry.conversation_id, *(entry.pruned_conversation_ids or [])}:
                    conversation = session.get(ConversationEntry, conversation_id)
                    if conversation is None:
                        session.add(
                            ConversationEntry(
                                conversation=Conversation(
                                    conversation_id=conversation_id,
                                    target_identifier=target,
                                    attack_result_id=attack_result_id,
                                )
                            )
                        )
                    elif conversation.target_identifier_hash not in (None, target.hash):
                        raise AttackStateConflictError("A conversation already has a different target")
                    else:
                        self._insert_conversation_in_session(
                            session=session,
                            conversation=Conversation(
                                conversation_id=conversation_id,
                                attack_result_id=attack_result_id,
                            ),
                        )
                        conversation.target_identifier_hash = target.hash
            self._apply_attack_fields_in_session(session=session, entry=entry, update_fields=update_fields)
            return True

    @staticmethod
    def _check_conversation_history(*, session: Session, expected: Mapping[str, Sequence[MessagePiece]]) -> None:
        """
        Compare the validated snapshot and hold history stable until commit.

        Raises:
            AttackStateConflictError: A message was added, removed, or changed.
        """
        for conversation_id, pieces in expected.items():
            statement = (
                select(PromptMemoryEntry)
                .where(PromptMemoryEntry.conversation_id == conversation_id)
                .with_hint(PromptMemoryEntry, "WITH (UPDLOCK, HOLDLOCK)", dialect_name="mssql")
            )
            current = {row.id: row.get_message_piece().model_dump() for row in session.execute(statement).scalars()}
            if current != {piece.id: piece.model_dump() for piece in pieces}:
                raise AttackStateConflictError("The conversation history changed. Retry target selection.")

    @staticmethod
    def _check_attack_fields(*, entry: AttackResultEntry, expected_fields: Mapping[str, Any]) -> None:
        """
        Reject a stale write before changing any rows.

        Raises:
            AttackStateConflictError: An expected field no longer matches.
        """
        for field_name, expected in expected_fields.items():
            if getattr(entry, field_name) != expected:
                raise AttackStateConflictError(f"The attack's {field_name} changed. Reload before saving.")

    @staticmethod
    def _reject_derived_attack_result_fields(*, update_fields: Mapping[str, Any]) -> None:
        """
        Reject direct writes to keys that updates derive from the atomic attack identifier.

        Raises:
            ValueError: If ``update_fields`` names a derived key.
        """
        derived_fields = {
            "atomic_attack_identifier_hash",
            "atomic_attack_eval_hash",
            "objective_target_eval_hash_v1",
        } & update_fields.keys()
        if derived_fields:
            names = ", ".join(sorted(derived_fields))
            raise ValueError(
                f"Derived attack result field(s) {names} cannot be updated directly; "
                "update atomic_attack_identifier instead."
            )

    def _apply_attack_fields_in_session(
        self, *, session: Session, entry: AttackResultEntry, update_fields: Mapping[str, Any]
    ) -> None:
        """
        Persist prepared fields and their identifier references in the caller's transaction.

        Raises:
            ValueError: If an update changes the Operation ID or the name of ID-attributed activity, names a
                key derived from the atomic attack identifier, or a legacy ``labels.operator`` /
                ``labels.operation`` alias is invalid or conflicts with the dedicated value.
        """
        self._reject_derived_attack_result_fields(update_fields=update_fields)
        update_fields = self._normalize_attack_result_label_update(entry=entry, update_fields=dict(update_fields))
        # Check attribution against the unchanged row before any field (such as labels) is written.
        if "operation_id" in update_fields and update_fields["operation_id"] != entry.operation_id:
            raise ValueError("Operation attribution is immutable")
        if "operation" in update_fields:
            _check_operation_name_change(existing=entry, incoming=update_fields["operation"])
        for field_name, value in update_fields.items():
            if field_name == "atomic_attack_identifier":
                self._update_attack_result_identifier(session=session, entry=entry, identifier=value)
                continue
            if field_name == "attack_metadata":
                value = {**(entry.attack_metadata or {}), **cast("dict[str, Any]", value)}
            setattr(entry, field_name, value)

    def _execute_promote_attack_conversation(self, *, attack_result_id: str, conversation_id: str) -> bool:
        """
        Promote an existing related conversation without losing concurrent branch additions.

        Returns:
            bool: False when the attack no longer exists.

        Raises:
            ValueError: If the requested conversation is not part of this attack.
            SQLAlchemyError: If the transaction fails.
        """
        with closing(self._get_session()) as session, session.begin():
            entry = self._get_locked_attack_result(session=session, attack_result_id=attack_result_id)
            if entry is None:
                return False
            if entry.conversation_id == conversation_id:
                return True
            pruned = list(entry.pruned_conversation_ids or [])
            if conversation_id not in pruned:
                raise ValueError(f"Conversation '{conversation_id}' is not part of this attack")
            pruned = [item for item in pruned if item != conversation_id]
            if entry.conversation_id not in pruned:
                pruned.append(entry.conversation_id)
            entry.pruned_conversation_ids = pruned or None
            entry.conversation_id = conversation_id
            entry.timestamp = datetime.now(UTC)
        return True

    @staticmethod
    def _get_locked_attack_result(*, session: Session, attack_result_id: str) -> AttackResultEntry | None:
        """
        Acquire the write lock before reading references, on SQLite and SQL Server alike.

        Returns:
            AttackResultEntry | None: The current row, held until the caller ends its transaction.
        """
        result_id = uuid.UUID(attack_result_id)
        # SELECT FOR UPDATE does not provide the required guard on both supported backends.
        session.execute(
            update(AttackResultEntry)
            .where(AttackResultEntry.id == result_id)
            .values(timestamp=AttackResultEntry.timestamp)
            .execution_options(synchronize_session=False)
        )
        return session.get(AttackResultEntry, result_id, populate_existing=True)

    @staticmethod
    def _normalize_attack_result_label_update(
        *, entry: AttackResultEntry, update_fields: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Move legacy ``labels.operator`` / ``labels.operation`` aliases in an update to their columns.

        Stored rows are read back through ``AttackResult``, which rejects a legacy alias that disagrees
        with the dedicated column. Applying the same normalization as an insert keeps an update from
        committing a row that every later read would fail on.

        TODO(PyRIT 1.4): Remove with legacy attribution label aliases.

        Args:
            entry (AttackResultEntry): The row being updated, for its current attribution values.
            update_fields (dict[str, Any]): The requested column updates.

        Returns:
            dict[str, Any]: The update fields with the aliases moved to the columns they name, or the input
                when there are none.

        Raises:
            ValueError: If an alias is invalid or conflicts with the row's (or the update's) dedicated value.
        """
        labels = update_fields.get("labels")
        if not labels or not any(field in labels for field in ATTRIBUTION_FIELDS):
            return update_fields
        remaining, operator, operation = normalize_legacy_attack_attribution(
            labels=labels,
            operator=update_fields.get("operator", entry.operator),
            operation=update_fields.get("operation", entry.operation),
        )
        normalized = {**update_fields, "labels": remaining}
        # Write only the columns this update names, so the row's other attribution column is not
        # rewritten with the value read before the update (a concurrent change would be lost).
        resolved = {"operator": operator, "operation": operation}
        for attribution_field in ATTRIBUTION_FIELDS:
            if attribution_field in labels or attribution_field in update_fields:
                normalized[attribution_field] = resolved[attribution_field]
        return normalized

    def _execute_update_attack_result(self, *, conversation_id: str, update_fields: dict[str, Any]) -> bool:
        """
        Update specific fields of an existing AttackResultEntry identified by conversation_id.

        This method queries for the raw database entry by conversation_id and updates
        the specified fields in place, avoiding the creation of duplicate rows.

        Args:
            conversation_id (str): The conversation ID of the attack result to update.
            update_fields (dict[str, Any]): A dictionary of column names to new values.
                Valid fields include 'adversarial_chat_conversation_ids',
                'pruned_conversation_ids', 'outcome', 'attack_metadata', etc.

        Returns:
            bool: True if the update was successful, False if the entry was not found.

        Raises:
            ValueError: If update_fields is empty, or a legacy ``labels.operator`` /
                ``labels.operation`` alias is invalid or conflicts with the dedicated value.
        """
        if not update_fields:
            raise ValueError("update_fields must not be empty")

        entries: MutableSequence[AttackResultEntry] = self._query_entries(
            AttackResultEntry,
            conditions=AttackResultEntry.conversation_id == conversation_id,
        )
        if not entries:
            return False

        # When duplicate rows exist for the same conversation_id (legacy bug),
        # pick the newest entry — it has the most up-to-date data.
        target_entry = max(entries, key=lambda e: e.timestamp)
        update_fields = self._normalize_attack_result_label_update(entry=target_entry, update_fields=update_fields)
        self._update_entries(entries=[target_entry], update_fields=update_fields)
        return True

    def _execute_update_attack_result_by_id(self, *, attack_result_id: str, update_fields: dict[str, Any]) -> bool:
        """
        Update specific fields of an existing AttackResultEntry identified by its primary key.

        Args:
            attack_result_id: The UUID primary key of the AttackResultEntry.
            update_fields: Column names to new values.

        Returns:
            True if the update was successful, False if the entry was not found.

        Raises:
            ValueError: If a legacy ``labels.operator`` / ``labels.operation`` alias is invalid
                or conflicts with the dedicated value.
        """
        try:
            attack_result_uuid = uuid.UUID(attack_result_id)
        except (ValueError, TypeError):
            logger.warning(
                "Invalid attack_result_id '%s' passed to update_attack_result_by_id",
                attack_result_id,
            )
            return False

        entries: MutableSequence[AttackResultEntry] = self._query_entries(
            AttackResultEntry,
            conditions=AttackResultEntry.id == attack_result_uuid,
        )
        if not entries:
            return False
        update_fields = self._normalize_attack_result_label_update(entry=entries[0], update_fields=update_fields)
        self._update_entries(entries=[entries[0]], update_fields=update_fields)
        return True

    def _execute_get_attack_results(
        self,
        *,
        attack_result_ids: Sequence[str] | None = None,
        conversation_id: str | None = None,
        objective: str | None = None,
        objective_pattern: str | None = None,
        objective_sha256: Sequence[str] | None = None,
        outcome: str | None = None,
        attack_classes: Sequence[str] | None = None,
        atomic_attack_eval_hashes: Sequence[str] | None = None,
        converter_classes: Sequence[str] | None = None,
        converter_classes_match: Literal["all", "any"] = "all",
        has_converters: bool | None = None,
        include_scenario_attacks: bool = True,
        labels: Mapping[str, str | Sequence[str]] | None = None,
        operator: str | Sequence[str] | None = None,
        operation: str | Sequence[str] | None = None,
        operation_ids: Sequence[uuid.UUID] | None = None,
        targeted_harm_categories: Sequence[str] | None = None,
        identifier_filters: Sequence[IdentifierFilter] | None = None,
        scenario_result_id: str | None = None,
        result_selection: AttackResultSelection = AttackResultSelection.LATEST_PER_CONVERSATION,
        min_turns: int | None = None,
        max_turns: int | None = None,
        limit: int | None = None,
        after: AttackResultKeysetCursor | None = None,
    ) -> Sequence[AttackResult]:
        """
        Retrieve a list of AttackResult objects based on the specified filters.

        Args:
            attack_result_ids (Sequence[str] | None, optional): A list of attack result IDs. Defaults to None.
            conversation_id (str | None, optional): The conversation ID to filter by. Defaults to None.
            objective (str | None, optional): Case-insensitive literal objective substring. Defaults to None.
            objective_pattern (str | None): Full case-insensitive LIKE pattern.
                '%' and '_' are wildcards; '/' escapes the next character.
            objective_sha256 (Sequence[str] | None, optional): A list of objective SHA256 hashes to filter by.
                Defaults to None.
            outcome (str | None, optional): The outcome to filter by (success, failure, undetermined).
                Defaults to None.
            attack_classes (Sequence[str] | None, optional): Filter by exact attack class_name in
                atomic_attack_identifier. Returns attacks matching ANY of the listed class names
                (OR logic, case-sensitive). An empty sequence applies no filter. Defaults to None.
            atomic_attack_eval_hashes (Sequence[str] | None, optional): Filter by behavioral
                equivalence hash on ``atomic_attack_identifier.eval_hash`` (auto-stamped on persistence
                by ``AtomicAttackEvaluationIdentifier``). Returns results matching ANY of the listed
                hashes (OR logic, case-sensitive). Designed for ASR aggregation by technique
                configuration. An empty sequence applies no filter. Defaults to None.
            converter_classes (Sequence[str] | None, optional): Filter by converter class names.
                Combination semantics for multiple entries are controlled by ``converter_classes_match``.
                An empty sequence filters to attacks that used no converters; ``None`` applies no
                filter. To filter by presence/absence of any converter explicitly, use the
                ``has_converters`` parameter instead. Defaults to None.
            converter_classes_match (Literal["all", "any"]): How to combine multiple entries in
                ``converter_classes``. ``"all"`` (default) matches attacks that used every listed
                converter (AND, case-insensitive). ``"any"`` matches attacks that used at least one
                listed converter (OR, case-insensitive). Ignored when ``converter_classes`` has
                fewer than 2 entries or is empty.
            has_converters (bool | None, optional): Filter by converter presence.
                ``True`` returns only attacks that used at least one converter. ``False`` returns
                only attacks that used no converters. ``None`` applies no filter. Defaults to None.
            include_scenario_attacks (bool, optional): Whether to include attacks created as part
                of scenario runs. Defaults to ``True``.
            labels (Mapping[str, str | Sequence[str]] | None, optional): Filter results
                by arbitrary attack labels. The legacy ``operator`` and ``operation`` aliases
                are accepted through PyRIT 1.3 and normalized to dedicated filters. Entries
                are AND-combined across label names; within a
                single entry, a string value is an equality match and a sequence value is
                an OR match over the listed values. An empty sequence applies no filter
                for that label. Defaults to None.
            operator (str | Sequence[str] | None, optional): Filter by dedicated operator values.
            operation (str | Sequence[str] | None, optional): Filter by dedicated operation values.
            operation_ids (Sequence[uuid.UUID] | None, optional): Filter by saved Operation IDs.
                Legacy rows that only carry an operation name never match. Defaults to None.
            targeted_harm_categories (Sequence[str] | None, optional): Filter results by the
                harm categories targeted by the attack (stored on
                ``AttackResultEntry.targeted_harm_categories``, auto-populated from the
                attack's SeedGroup). Returns attacks targeting ANY of the listed categories
                (OR logic, case-insensitive). An empty sequence applies no filter. Defaults
                to None.
            identifier_filters (Sequence[IdentifierFilter] | None, optional):
                A sequence of IdentifierFilter objects that allows filtering by various attack identifier
                JSON properties. Defaults to None.
            scenario_result_id (str | None, optional): Filter to attack results linked to a
                specific scenario via the ``AttackResultEntry.attribution_parent_id`` foreign key.
                Combined with ``outcome=AttackOutcome.ERROR`` this is the replacement for the
                removed per-scenario error_attack_result_ids manifest. Defaults to None.
            result_selection (AttackResultSelection): Whether to return every distinct result ID
                or only the newest matching result per conversation. Defaults to
                ``LATEST_PER_CONVERSATION`` for compatibility. ``ALL_RESULTS`` preserves
                different result IDs sharing a conversation without conversation deduplication.
            min_turns (int | None, optional): If set, only return attacks whose
                ``executed_turns`` is greater than or equal to this value. Applied after
                result selection, so ``LATEST_PER_CONVERSATION`` never resurfaces an older
                result, while ``ALL_RESULTS`` checks each result independently. Defaults to None.
            max_turns (int | None, optional): If set, only return attacks whose
                ``executed_turns`` is less than or equal to this value. Applied after
                result selection, mirroring ``min_turns``. Defaults to None.
            limit (int | None, optional): Maximum number of selected attack results to
                return, ordered by recency. When either ``limit`` or ``after`` is provided,
                selection and pagination happen in the database instead of loading every row
                into memory. Only ``LATEST_PER_CONVERSATION`` uses a ``NOT EXISTS`` anti-join.
                Defaults to None (return all selected results).
            after (AttackResultKeysetCursor | None, optional): Keyset (seek) anchor from a
                previous page. When provided, only results ordered strictly after the anchor
                under the recency sort are returned, giving insert/delete-stable pagination
                without a drifting numeric offset. Defaults to None (start at the first page).

        Returns:
            Sequence[AttackResult]: A list of AttackResult objects that match the specified filters.

        Raises:
            ValueError: If ``result_selection`` is not a supported selection mode.
            ValueError: If any label key contains characters outside the allowlist
                ``[A-Za-z0-9_.-]+``.
            ValueError: If ``limit`` or ``after`` is combined with ``attack_result_ids`` or
                ``objective_sha256`` (id-batched lookups do not support SQL pagination).
        """
        query = _AttackResultQuery(
            attack_result_ids=attack_result_ids,
            conversation_id=conversation_id,
            objective=objective,
            objective_pattern=objective_pattern,
            objective_sha256=objective_sha256,
            outcome=outcome,
            attack_classes=attack_classes,
            atomic_attack_eval_hashes=atomic_attack_eval_hashes,
            converter_classes=converter_classes,
            converter_classes_match=converter_classes_match,
            has_converters=has_converters,
            include_scenario_attacks=include_scenario_attacks,
            labels=labels,
            operator=operator,
            operation=operation,
            operation_ids=operation_ids,
            targeted_harm_categories=targeted_harm_categories,
            identifier_filters=identifier_filters,
            scenario_result_id=scenario_result_id,
            result_selection=result_selection,
            min_turns=min_turns,
            max_turns=max_turns,
            limit=limit,
            after=after,
        )
        return self._query_attack_results(query=query)

    def _query_attack_results(self, *, query: _AttackResultQuery) -> Sequence[AttackResult]:
        """
        Retrieve attack results matching an immutable query.

        Args:
            query (_AttackResultQuery): Filters and pagination settings to apply.

        Returns:
            Sequence[AttackResult]: Attack results matching the query.

        Raises:
            ValueError: If the query contains invalid label keys or combines pagination
                with an ID-batched lookup.
        """
        if self._attack_result_query_has_empty_lookup(query=query):
            empty_attack_results: list[AttackResult] = []
            return empty_attack_results

        conditions = self._build_attack_result_conditions(query=query)
        paginating = query.limit is not None or query.after is not None
        self._validate_attack_result_query_pagination(query=query, paginating=paginating)
        try:
            if paginating:
                return self._query_paginated_attack_results(
                    conditions=conditions,
                    result_selection=query.result_selection,
                    min_turns=query.min_turns,
                    max_turns=query.max_turns,
                    limit=query.limit,
                    after=query.after,
                )

            entries = self._query_with_list_params(
                AttackResultEntry, conditions=conditions, list_params=self._build_attack_result_list_params(query=query)
            )
            results = (
                [entry.get_attack_result() for entry in entries]
                if query.result_selection is AttackResultSelection.ALL_RESULTS
                else self._dedup_attack_entries(entries)
            )
            return self._filter_attack_results_by_turns(
                results,
                min_turns=query.min_turns,
                max_turns=query.max_turns,
            )
        except Exception as e:
            logger.exception(f"Failed to retrieve attack results with error {e}")
            raise

    @staticmethod
    def _attack_result_query_has_empty_lookup(*, query: _AttackResultQuery) -> bool:
        """Return whether an explicitly empty ID lookup must produce no results."""
        return (
            query.attack_result_ids is not None
            and len(query.attack_result_ids) == 0
            or query.objective_sha256 is not None
            and len(query.objective_sha256) == 0
        )

    def _build_attack_result_conditions(self, *, query: _AttackResultQuery) -> list[Any]:
        """
        Build backend-neutral and backend-specific SQL conditions for a query.

        Returns:
            list[Any]: SQLAlchemy conditions for the query.
        """
        conditions = self._build_attack_result_scalar_conditions(query=query)
        conditions.extend(self._build_attack_result_identifier_conditions(query=query))
        conditions.extend(self._build_attack_result_converter_conditions(query=query))
        conditions.extend(self._build_attack_result_label_conditions(query=query))
        conditions.extend(self._build_attack_result_category_conditions(query=query))
        conditions.extend(self._build_attack_result_generic_identifier_conditions(query=query))
        return conditions

    @staticmethod
    def _build_attack_result_scalar_conditions(*, query: _AttackResultQuery) -> list[Any]:
        """
        Build conditions for scalar attack-result columns.

        Returns:
            list[Any]: SQLAlchemy conditions for populated scalar filters.
        """
        conditions: list[Any] = []
        if query.conversation_id:
            conditions.append(AttackResultEntry.conversation_id == query.conversation_id)
        validate_text_search(value=query.objective, pattern=query.objective_pattern)
        if query.objective or query.objective_pattern is not None:
            conditions.append(
                text_match(column=AttackResultEntry.objective, value=query.objective, pattern=query.objective_pattern)
            )
        if query.outcome:
            conditions.append(AttackResultEntry.outcome == query.outcome)
        if query.operator:
            conditions.append(AttackResultEntry.operator.in_(query.operator))
        if query.operation:
            conditions.append(AttackResultEntry.operation.in_(query.operation))
        if query.operation_ids:
            conditions.append(AttackResultEntry.operation_id.in_(query.operation_ids))
        if query.scenario_result_id:
            conditions.append(AttackResultEntry.attribution_parent_id == uuid.UUID(query.scenario_result_id))
        elif not query.include_scenario_attacks:
            conditions.append(AttackResultEntry.attribution_parent_id.is_(None))
        return conditions

    @staticmethod
    def _attack_identifier_matches(*conditions: Any) -> Any:
        """
        Match results linked to an atomic attack identifier whose stored JSON meets every condition.

        Returns:
            Any: A condition on ``AttackResultEntry.atomic_attack_identifier_hash``.
        """
        return AttackResultEntry.atomic_attack_identifier_hash.in_(
            select(AtomicAttackIdentifierEntry.hash).where(*conditions)
        )

    def _build_attack_result_identifier_conditions(self, *, query: _AttackResultQuery) -> list[Any]:
        """
        Build conditions for attack class names and stored evaluation hashes.

        Returns:
            list[Any]: SQLAlchemy conditions for identifier filters.
        """
        conditions: list[Any] = []
        if query.attack_classes:
            conditions.append(
                self._attack_identifier_matches(
                    or_(
                        *[
                            self._get_condition_json_property_match(
                                json_column=AtomicAttackIdentifierEntry.identifier_json,
                                property_path="$.children.attack_technique.children.attack.class_name",
                                value=attack_class,
                            )
                            for attack_class in query.attack_classes
                        ]
                    )
                )
            )
        if query.atomic_attack_eval_hashes:
            conditions.append(AttackResultEntry.atomic_attack_eval_hash.in_(query.atomic_attack_eval_hashes))
        return conditions

    def _build_attack_result_converter_conditions(self, *, query: _AttackResultQuery) -> list[Any]:
        """
        Build conditions for converter class names and converter presence.

        Returns:
            list[Any]: SQLAlchemy conditions for converter filters.
        """
        conditions: list[Any] = []
        converter_path = "$.children.attack_technique.children.attack.children.request_converters"
        # The empty list is the absence overload; a result without an identifier used no converters.
        no_converters = or_(
            AttackResultEntry.atomic_attack_identifier_hash.is_(None),
            self._attack_identifier_matches(
                self._get_condition_json_array_match(
                    json_column=AtomicAttackIdentifierEntry.identifier_json,
                    property_path=converter_path,
                    array_element_path="$.class_name",
                    array_to_match=[],
                )
            ),
        )
        if query.converter_classes is not None:
            if not query.converter_classes:
                conditions.append(no_converters)
            else:
                conditions.append(
                    self._attack_identifier_matches(
                        self._get_condition_json_array_match(
                            json_column=AtomicAttackIdentifierEntry.identifier_json,
                            property_path=converter_path,
                            array_element_path="$.class_name",
                            array_to_match=query.converter_classes,
                            match_mode=query.converter_classes_match,
                        )
                    )
                )
        if query.has_converters is not None and not (query.has_converters is True and query.converter_classes):
            conditions.append(not_(no_converters) if query.has_converters else no_converters)
        return conditions

    def _build_attack_result_label_conditions(self, *, query: _AttackResultQuery) -> list[Any]:
        """
        Build a validated backend-specific attack-label condition.

        Returns:
            list[Any]: The backend-specific label condition, if labels are effective.

        Keys in the ``[A-Za-z0-9_.-]+`` allowlist use the JSON-path condition. Other keys, such as
        ones with spaces, quotes or non-ASCII characters, are matched literally against the stored
        label names with bound parameters, so they never become part of a JSON path or SQL text.
        """
        if not query.labels:
            return []
        effective_labels = {
            key: value
            for key, value in query.labels.items()
            if not (isinstance(value, (list, tuple)) and len(value) == 0)
        }
        path_labels = {key: value for key, value in effective_labels.items() if self._LABEL_KEY_PATTERN.match(key)}
        literal_labels = {key: value for key, value in effective_labels.items() if key not in path_labels}
        conditions: list[Any] = []
        if path_labels:
            conditions.append(self._get_attack_result_label_condition(labels=path_labels))
        if literal_labels:
            conditions.append(self._get_attack_result_literal_label_condition(labels=literal_labels))
        return conditions

    def _build_attack_result_category_conditions(self, *, query: _AttackResultQuery) -> list[Any]:
        """
        Build the targeted-harm-category condition.

        Returns:
            list[Any]: The backend-specific category condition, if categories are supplied.
        """
        if not query.targeted_harm_categories:
            return []
        return [
            self._get_condition_json_array_match(
                json_column=AttackResultEntry.targeted_harm_categories,
                property_path="$",
                array_to_match=query.targeted_harm_categories,
                match_mode="any",
            )
        ]

    def _build_attack_result_generic_identifier_conditions(self, *, query: _AttackResultQuery) -> list[Any]:
        """
        Build generic attack identifier conditions.

        Results that share an atomic attack identifier row match the evaluation hash and PyRIT version
        each was written with, as they read them back.

        Returns:
            list[Any]: SQLAlchemy conditions for generic identifier filters.
        """
        return self._build_linked_identifier_conditions(
            identifier_filters=query.identifier_filters or [],
            identifier_type=IdentifierType.ATTACK,
            hash_column=AttackResultEntry.atomic_attack_identifier_hash,
            identifier_entry=AtomicAttackIdentifierEntry,
            per_row_columns={
                f"$.{ComponentIdentifier.KEY_EVAL_HASH}": AttackResultEntry.atomic_attack_eval_hash,
                f"$.{ComponentIdentifier.KEY_PYRIT_VERSION}": AttackResultEntry.pyrit_version,
            },
            caller="get_attack_results",
        )

    @staticmethod
    def _validate_attack_result_query_pagination(*, query: _AttackResultQuery, paginating: bool) -> None:
        """
        Reject pagination combined with unsupported ID-batched lookups.

        Raises:
            ValueError: If pagination is combined with an ID-batched lookup.
        """
        if paginating and (query.attack_result_ids or query.objective_sha256):
            raise ValueError(
                "limit/keyset pagination cannot be combined with attack_result_ids or objective_sha256 lookups."
            )

    @staticmethod
    def _build_attack_result_list_params(
        *, query: _AttackResultQuery
    ) -> list[tuple[InstrumentedAttribute[Any], Sequence[Any], str]]:
        """
        Build batched list lookup descriptors for the unpaginated query path.

        Returns:
            list[tuple[InstrumentedAttribute[Any], Sequence[Any], str]]: Batched lookup descriptors.
        """
        list_params: list[tuple[InstrumentedAttribute[Any], Sequence[Any], str]] = []
        if query.attack_result_ids:
            list_params.append((AttackResultEntry.id, query.attack_result_ids, "id"))
        if query.objective_sha256:
            list_params.append((AttackResultEntry.objective_sha256, query.objective_sha256, "objective_sha256"))
        return list_params

    def _query_paginated_attack_results(
        self,
        *,
        conditions: list[Any],
        result_selection: AttackResultSelection,
        min_turns: int | None,
        max_turns: int | None,
        limit: int | None,
        after: AttackResultKeysetCursor | None,
    ) -> list[AttackResult]:
        """
        Apply result selection in SQL and return one recency-ordered page of results.

        ``ALL_RESULTS`` returns every matching result ID without conversation deduplication.
        ``LATEST_PER_CONVERSATION`` keeps only the newest row per ``conversation_id`` with a correlated ``NOT EXISTS``
        anti-join: a row survives when no other row that passes the same ``conditions``
        shares its conversation and sorts later on ``(timestamp, id)``. This reproduces the
        post-fetch Python dedup but *before* pagination so page sizes stay correct. The
        ``min_turns``/``max_turns`` bounds are applied to the surviving winners (not inside
        the anti-join) so they never resurrect an older duplicate that happens to fall in
        range. Seeking on the recency ordering tuple (rather than a numeric offset) keeps
        page boundaries stable when other rows are inserted or deleted between page loads
        (offset pagination instead shifts every row after the change).

        The anti-join replaces a ``ROW_NUMBER() OVER (PARTITION BY conversation_id ...)``
        window that had to rank *every* matching row on every page before a single result
        could be returned, which made each page cost O(table). ``NOT EXISTS`` lets the
        planner drive from the recency index, seek past the keyset anchor, probe
        ``ix_AttackResultEntries_conversation_timestamp_id`` per candidate row, and stop
        once ``limit`` winners are found.

        ``conditions`` are re-applied inside the anti-join through a derived table rather
        than remapped onto an alias: the converter and harm-category filters are raw
        ``text()`` fragments that hard-code ``"AttackResultEntries"``, so alias adaption
        would silently leave them bound to the outer row and let a newer non-matching row
        suppress a valid winner.

        Args:
            conditions (list[Any]): Scalar WHERE filters applied before result selection.
            result_selection (AttackResultSelection): Whether to keep all result IDs or only
                the newest matching result per conversation.
            min_turns (int | None): Inclusive lower bound on ``executed_turns`` for selected results.
            max_turns (int | None): Inclusive upper bound on ``executed_turns`` for selected results.
            limit (int | None): Maximum number of results to return.
            after (AttackResultKeysetCursor | None): Keyset anchor; only rows ordered strictly
                after it are returned. ``None`` starts at the first page.

        Returns:
            list[AttackResult]: The selected, recency-ordered page of attack results.
        """
        page_conditions: list[Any] = list(conditions)
        if result_selection is AttackResultSelection.LATEST_PER_CONVERSATION:
            page_conditions.append(self._attack_results_not_superseded_condition(conditions=conditions))
        if min_turns is not None:
            page_conditions.append(AttackResultEntry.executed_turns >= min_turns)
        if max_turns is not None:
            page_conditions.append(AttackResultEntry.executed_turns <= max_turns)
        if after is not None:
            page_conditions.append(self._attack_results_keyset_seek_condition(after=after))

        entries = self._query_entries(
            AttackResultEntry,
            conditions=and_(*page_conditions) if page_conditions else None,
            order_by=self._attack_results_recency_order_by(),
            limit=limit,
        )
        return [entry.get_attack_result() for entry in entries]

    def _attack_results_not_superseded_condition(self, *, conditions: list[Any]) -> Any:
        """
        Build the anti-join predicate keeping only the newest matching row per conversation.

        Args:
            conditions (list[Any]): The same filters applied to the outer query, so dedup
                picks the newest row *among matching rows*.

        Returns:
            Any: A condition that is true when no later matching row shares the conversation.
        """
        candidates = select(
            AttackResultEntry.conversation_id.label("conversation_id"),
            AttackResultEntry.timestamp.label("timestamp"),
            AttackResultEntry.id.label("id"),
        )
        if conditions:
            candidates = candidates.where(and_(*conditions))
        # correlate(None) stops SQLAlchemy from hoisting the inner FROM onto the outer row,
        # which would make every candidate trivially supersede itself.
        newer = candidates.correlate(None).subquery("newer")
        # Both id operands go through the backend-specific UUID ordering
        # expression: SQL Server's native uniqueidentifier order differs from
        # the SDK's string comparison, and the tiebreak must pick the same row
        # the post-fetch Python dedup picks on every backend.
        newer_id_order = self._get_scenario_attempt_id_order_expression(attempt_id=newer.c.id)
        row_id_order = self._get_scenario_attempt_id_order_expression(attempt_id=AttackResultEntry.id)

        return not_(
            exists(
                select(literal(1))
                .select_from(newer)
                .where(
                    and_(
                        newer.c.conversation_id == AttackResultEntry.conversation_id,
                        or_(
                            newer.c.timestamp > AttackResultEntry.timestamp,
                            and_(
                                newer.c.timestamp == AttackResultEntry.timestamp,
                                newer_id_order > row_id_order,
                            ),
                        ),
                    )
                )
            )
        )

    @staticmethod
    def _filter_attack_results_by_turns(
        results: list[AttackResult], *, min_turns: int | None, max_turns: int | None
    ) -> list[AttackResult]:
        """
        Filter selected attack results by their ``executed_turns`` bounds.

        Applied after result selection, matching the SQL paginated path. With
        ``LATEST_PER_CONVERSATION``, bounds never resurface an older result; with
        ``ALL_RESULTS``, bounds apply independently to every matching result ID.

        Args:
            results (list[AttackResult]): Selected attack results to filter.
            min_turns (int | None): Inclusive lower bound on executed turns, or None.
            max_turns (int | None): Inclusive upper bound on executed turns, or None.

        Returns:
            list[AttackResult]: Results whose ``executed_turns`` fall within the bounds.
        """
        if min_turns is None and max_turns is None:
            return results
        return [
            result
            for result in results
            if (min_turns is None or result.executed_turns >= min_turns)
            and (max_turns is None or result.executed_turns <= max_turns)
        ]

    @staticmethod
    def _dedup_attack_entries(entries: Sequence[AttackResultEntry]) -> list[AttackResult]:
        """
        Deduplicate AttackResultEntry rows by conversation_id and convert to AttackResult.

        When duplicate rows exist (legacy bug), keeps only the newest entry per conversation_id.

        Returns:
            list[AttackResult]: Deduplicated attack results.
        """
        seen: dict[str, AttackResultEntry] = {}
        for entry in entries:
            prev = seen.get(entry.conversation_id)
            # Timestamp ties break by the greater id, the same rule the
            # paginated SQL anti-join applies, so both paths keep one row.
            if prev is None or (entry.timestamp, str(entry.id)) > (prev.timestamp, str(prev.id)):
                seen[entry.conversation_id] = entry
        return [entry.get_attack_result() for entry in seen.values()]

    def _execute_get_unique_attack_labels(
        self,
        *,
        operator: Sequence[str] | None = None,
        operation: Sequence[str] | None = None,
        labels: Mapping[str, str | Sequence[str]] | None = None,
    ) -> dict[str, list[str]]:
        """
        Return unique arbitrary labels, optionally narrowed by indexed attribution first.

        Args:
            operator (Sequence[str] | None): Operator values used to narrow rows.
            operation (Sequence[str] | None): Operation values used to narrow rows.
            labels (Mapping[str, str | Sequence[str]] | None): Arbitrary label filters used
                to narrow rows.

        Returns:
            dict[str, list[str]]: Mapping of label keys to sorted lists of
            unique values.
        """
        label_values: dict[str, set[str]] = {}
        filter_query = _AttackResultQuery(operator=operator, operation=operation, labels=labels)
        conditions = self._build_attack_result_scalar_conditions(query=filter_query)
        conditions.extend(self._build_attack_result_label_conditions(query=filter_query))

        with closing(self._get_session()) as session:
            query = session.query(AttackResultEntry.labels).filter(AttackResultEntry.labels.isnot(None))
            if conditions:
                query = query.filter(and_(*conditions))
            are_rows = query.distinct().all()

        for (labels,) in are_rows:
            if not isinstance(labels, dict):
                continue
            # Persisted JSON can contain legacy values outside the ORM's declared type.
            for key, value in cast("Mapping[str, object]", labels).items():
                if key in {"operator", "operation"}:
                    continue
                if isinstance(value, str):
                    if key not in label_values:
                        label_values[key] = set()
                    label_values[key].add(value)

        return {key: sorted(values) for key, values in sorted(label_values.items())}

    def _execute_get_unique_attack_attribution(self) -> dict[str, list[str]]:
        """Return unique dedicated operator and operation values from indexed columns."""
        with closing(self._get_session()) as session:
            operators = [
                value
                for (value,) in session.query(AttackResultEntry.operator)
                .filter(AttackResultEntry.operator.isnot(None))
                .distinct()
                .all()
                if value is not None
            ]
            operations = [
                value
                for (value,) in session.query(AttackResultEntry.operation)
                .filter(AttackResultEntry.operation.isnot(None))
                .distinct()
                .all()
                if value is not None
            ]
        return {"operators": sorted(operators), "operations": sorted(operations)}

    def _execute_add_scenario_results_to_memory(
        self,
        *,
        scenario_results: Sequence[ScenarioResult],
        planned_seed_groups: Mapping[uuid.UUID, Mapping[str, Sequence[AttackSeedGroup]]] | None = None,
    ) -> None:
        """
        Insert a list of scenario results into the memory storage.

        Args:
            scenario_results: Sequence of ScenarioResult objects to store in the database.
            planned_seed_groups: The population each result's run planned, keyed by result ID and
                then by dataset name, stored in the same transaction.

        Raises:
            SQLAlchemyError: If a scenario result or identifier graph cannot be persisted.
        """
        entries = [ScenarioResultEntry(entry=scenario_result) for scenario_result in scenario_results]
        plan_entries = self._planned_seed_group_entries(planned_seed_groups or {})
        from pyrit.memory.dataset_lifecycle import entry_references_dataset_assets, lock_dataset_lifecycle

        with closing(self._get_session()) as session:
            try:
                if any(entry_references_dataset_assets(entry) for entry in plan_entries):
                    # Cleanup holds this lock while it reads runs, so take it before inserting one.
                    lock_dataset_lifecycle(session)
                for scenario_result in scenario_results:
                    self._persist_scenario_identifier(
                        session=session,
                        scenario_identifier=scenario_result.scenario_identifier,
                    )
                for entry in entries:
                    self._validate_activity_operation(session=session, entry=entry)
                session.add_all(entries)
                session.flush()
                session.add_all(plan_entries)
                self._recheck_activity_operations(session=session, entries=entries)
                session.commit()
            except SQLAlchemyError as error:
                session.rollback()
                if isinstance(error, IntegrityError):
                    self._raise_if_operations_missing(
                        session=session, operation_ids=_operation_ids(entries), error=error
                    )
                raise

    @staticmethod
    def _planned_seed_group_entries(
        planned_seed_groups: Mapping[uuid.UUID, Mapping[str, Sequence[AttackSeedGroup]]],
    ) -> list[ScenarioPlanSeedGroupEntry]:
        return [
            ScenarioPlanSeedGroupEntry(
                scenario_result_id=result_id, dataset_name=dataset_name, position=position, seed_group=seed_group
            )
            for result_id, population in planned_seed_groups.items()
            for position, (dataset_name, seed_group) in enumerate(
                (name, group) for name, groups in population.items() for group in groups
            )
        ]

    def _execute_complete_pending_scenario_result(
        self,
        *,
        scenario_result: ScenarioResult,
        seed_groups_by_dataset: Mapping[str, Sequence[AttackSeedGroup]],
    ) -> None:
        """
        Replace a stored pending scenario result with its planned run and store the planned seed groups.

        Args:
            scenario_result: The planned result, with the pending result's ID.
            seed_groups_by_dataset: The planned population, by dataset name, in planned order.

        Raises:
            LookupError: If the pending result or its Operation no longer exists.
            SQLAlchemyError: If the result, its identifier graph, or its seed groups cannot be persisted.
        """
        entry = ScenarioResultEntry(entry=scenario_result)
        plan_entries = self._planned_seed_group_entries({scenario_result.id: seed_groups_by_dataset})
        from pyrit.memory.dataset_lifecycle import entry_references_dataset_assets, lock_dataset_lifecycle

        with closing(self._get_session()) as session:
            try:
                if any(entry_references_dataset_assets(entry) for entry in plan_entries):
                    # Cleanup holds this lock while it reads runs, so take it before changing one.
                    lock_dataset_lifecycle(session)
                existing = session.get(ScenarioResultEntry, entry.id)
                if existing is None:
                    raise LookupError(f"Scenario result {entry.id} not found")
                self._validate_activity_operation(session=session, entry=entry, existing=existing)
                self._persist_scenario_identifier(
                    session=session, scenario_identifier=scenario_result.scenario_identifier
                )
                session.merge(entry)
                session.flush()
                session.add_all(plan_entries)
                session.commit()
            except SQLAlchemyError as error:
                session.rollback()
                if isinstance(error, IntegrityError):
                    self._raise_if_operations_missing(
                        session=session, operation_ids=_operation_ids([entry]), error=error
                    )
                raise

    @classmethod
    def _persist_scenario_identifier(cls, *, session: Any, scenario_identifier: ScenarioIdentifier) -> None:
        """Persist a scenario identifier and its target and scorer dependencies."""
        cls._persist_identifier(session=session, identifier=scenario_identifier)

    def _execute_update_scenario_run_state(
        self,
        *,
        scenario_result_id: str,
        scenario_run_state: ScenarioRunState,
        error_message: str | None = None,
        error_type: str | None = None,
    ) -> None:
        """
        Update the run state of an existing scenario result.

        Performs a targeted UPDATE of only the state/error columns instead of
        rebuilding the entire ``ScenarioResultEntry`` row.

        Args:
            scenario_result_id (str): The ID of the scenario result to update.
            scenario_run_state (ScenarioRunState): The new state for the scenario.
            error_message (str | None): Optional scenario-level error message.
            error_type (str | None): Optional exception class name.

        Raises:
            ValueError: If the scenario result is not found.
        """
        self._dispatch_memory_operation(
            "update_scenario_run_state_and_metadata_fields",
            self._execute_update_scenario_run_state_and_metadata_fields,
            scenario_result_id=scenario_result_id,
            scenario_run_state=scenario_run_state,
            error_message=error_message,
            error_type=error_type,
            metadata_fields={},
        )

    def _execute_update_scenario_run_state_and_metadata_fields(
        self,
        *,
        scenario_result_id: str,
        scenario_run_state: ScenarioRunState,
        metadata_fields: Mapping[str, Any],
        error_message: str | None = None,
        error_type: str | None = None,
    ) -> None:
        """
        Update run state and merge scenario metadata in one transaction.

        Raises:
            ValueError: If the scenario result is not found.
        """
        with closing(self._get_session()) as session:
            entry = session.query(ScenarioResultEntry).filter_by(id=scenario_result_id).first()

            if not entry:
                raise ValueError(f"Scenario result with ID {scenario_result_id} not found in memory")

            entry.scenario_run_state = scenario_run_state.value
            entry.error_message = error_message
            entry.error_type = error_type
            if metadata_fields:
                entry.scenario_metadata = {**(entry.scenario_metadata or {}), **metadata_fields}
                flag_modified(entry, "scenario_metadata")
            if scenario_run_state in (
                ScenarioRunState.COMPLETED,
                ScenarioRunState.FAILED,
                ScenarioRunState.CANCELLED,
            ):
                entry.completion_time = datetime.now(tz=UTC)

            session.commit()

        logger.info(f"Updated scenario {scenario_result_id} state to '{scenario_run_state.value}'")

    def _execute_try_update_scenario_run_state(
        self,
        *,
        scenario_result_id: str,
        expected_states: Collection[ScenarioRunState],
        scenario_run_state: ScenarioRunState,
        error_message: str | None = None,
        error_type: str | None = None,
        expected_metadata_fields: Mapping[str, str] | None = None,
    ) -> bool:
        """
        Update the run state only when the stored state is one of ``expected_states``.

        The compare and the write are a single UPDATE so a run that reached a terminal state
        on another thread is not overwritten. A read followed by
        ``update_scenario_run_state`` cannot give that guarantee because scenario
        preparation and cancellation run on different threads.

        Args:
            scenario_result_id (str): The ID of the scenario result to update.
            expected_states (Collection[ScenarioRunState]): States the row may currently be in.
            scenario_run_state (ScenarioRunState): The new state for the scenario.
            error_message (str | None): Optional scenario-level error message.
            error_type (str | None): Optional exception class name.
            expected_metadata_fields (Mapping[str, str] | None): Optional metadata fields that must match.

        Returns:
            bool: True if the row was updated, False if it was missing or in another state.

        Raises:
            ValueError: If ``expected_states`` is empty.
        """
        if not expected_states:
            raise ValueError("expected_states must not be empty")

        values: dict[Any, Any] = {
            "scenario_run_state": scenario_run_state.value,
            "error_message": error_message,
            "error_type": error_type,
        }
        if scenario_run_state in (
            ScenarioRunState.COMPLETED,
            ScenarioRunState.FAILED,
            ScenarioRunState.CANCELLED,
        ):
            values["completion_time"] = datetime.now(tz=UTC)

        with closing(self._get_session()) as session:
            filters = [
                ScenarioResultEntry.id == scenario_result_id,
                ScenarioResultEntry.scenario_run_state.in_([state.value for state in expected_states]),
            ]
            filters.extend(
                ScenarioResultEntry.scenario_metadata[key].as_string() == value
                for key, value in (expected_metadata_fields or {}).items()
            )
            updated_rows = session.query(ScenarioResultEntry).filter(*filters).update(values, synchronize_session=False)
            session.commit()

        if updated_rows:
            logger.info(f"Updated scenario {scenario_result_id} state to '{scenario_run_state.value}'")
        return bool(updated_rows)

    def _execute_update_scenario_metadata(
        self,
        *,
        scenario_result_id: str,
        metadata: dict[str, Any],
    ) -> None:
        """
        Replace the ``scenario_metadata`` JSON blob on an existing scenario result.

        Used by the scenario layer to persist first-run state (e.g.
        an adaptive run's choices) that resume needs to replay. Performs a
        targeted UPDATE so it doesn't clobber other columns.

        Args:
            scenario_result_id (str): The ID of the scenario result to update.
            metadata (dict[str, Any]): The full metadata dict to store. Pass the
                merged dict, not just the new keys — this writes the whole value.

        Raises:
            ValueError: If the scenario result is not found.
        """
        with closing(self._get_session()) as session:
            entry = session.query(ScenarioResultEntry).filter_by(id=scenario_result_id).first()
            if not entry:
                raise ValueError(f"Scenario result with ID {scenario_result_id} not found in memory")
            entry.scenario_metadata = metadata if metadata else None
            session.commit()

    def _execute_update_scenario_metadata_fields(
        self,
        *,
        scenario_result_id: str,
        fields: Mapping[str, Any],
    ) -> None:
        """
        Merge selected fields into persisted scenario metadata in one transaction.

        Raises:
            ValueError: If the scenario result is not found.
        """
        with closing(self._get_session()) as session:
            entry = session.query(ScenarioResultEntry).filter_by(id=scenario_result_id).first()
            if not entry:
                raise ValueError(f"Scenario result with ID {scenario_result_id} not found in memory")
            entry.scenario_metadata = {**(entry.scenario_metadata or {}), **fields}
            flag_modified(entry, "scenario_metadata")
            session.commit()

    def _execute_increment_scenario_number_tries(
        self,
        *,
        scenario_result_id: str,
    ) -> int:
        """
        Atomically increment and return the number_tries counter for a scenario result.

        Args:
            scenario_result_id (str): The ID of the scenario result.

        Returns:
            int: The new number_tries value after incrementing.

        Raises:
            ValueError: If the scenario result is not found in memory.
        """
        with closing(self._get_session()) as session:
            updated_rows = (
                session.query(ScenarioResultEntry)
                .filter(ScenarioResultEntry.id == scenario_result_id)
                .update(
                    {ScenarioResultEntry.number_tries: ScenarioResultEntry.number_tries + 1},
                    synchronize_session=False,
                )
            )
            if not updated_rows:
                raise ValueError(f"Scenario result with ID {scenario_result_id} not found in memory")
            new_tries = session.scalar(
                select(ScenarioResultEntry.number_tries).where(ScenarioResultEntry.id == scenario_result_id)
            )
            if new_tries is None:
                raise ValueError(f"Scenario result with ID {scenario_result_id} not found in memory")
            session.commit()
            return new_tries

    def _execute_get_planned_seed_groups(self, *, scenario_result_id: str) -> dict[str, list[AttackSeedGroup]]:
        """
        Read a run's stored planned seed groups.

        Returns:
            dict[str, list[AttackSeedGroup]]: The population by dataset name, in planned order.
        """
        with closing(self._get_session()) as session:
            entries = session.scalars(
                select(ScenarioPlanSeedGroupEntry)
                .where(ScenarioPlanSeedGroupEntry.scenario_result_id == uuid.UUID(scenario_result_id))
                .order_by(ScenarioPlanSeedGroupEntry.position)
            ).all()
            population: dict[str, list[AttackSeedGroup]] = {}
            for entry in entries:
                population.setdefault(entry.dataset_name, []).append(entry.get_seed_group())
            return population

    def _execute_get_scenario_result_header(self, *, scenario_result_id: str) -> ScenarioResult | None:
        """Return one ScenarioResult header without hydrating linked attack results."""
        with closing(self._get_session()) as session:
            entry = session.query(ScenarioResultEntry).filter_by(id=scenario_result_id).first()
            return entry.get_scenario_result() if entry is not None else None

    def _execute_get_scenario_run_state_page(
        self,
        *,
        states: Sequence[ScenarioRunState],
        after_id: str | None = None,
        limit: int = 500,
    ) -> tuple[list[ScenarioRunStateRecord], bool]:
        """
        Return one bounded ID/state page without hydrating ScenarioResults or AttackResults.

        Returns:
            tuple[list[ScenarioRunStateRecord], bool]: State records and whether another page exists.

        Raises:
            ValueError: If the limit or cursor ID is invalid.
        """
        if limit < 1 or limit > 500:
            raise ValueError("Scenario run state projection limit must be between 1 and 500.")
        conditions = [ScenarioResultEntry.scenario_run_state.in_([state.value for state in states])]
        if after_id is not None:
            conditions.append(ScenarioResultEntry.id > cast("Any", uuid.UUID(after_id)))
        statement = (
            select(ScenarioResultEntry.id, ScenarioResultEntry.scenario_run_state)
            .where(and_(*conditions))
            .order_by(ScenarioResultEntry.id.asc())
            .limit(limit + 1)
        )
        with closing(self._get_session()) as session:
            rows = session.execute(statement).mappings().all()
        return (
            [
                ScenarioRunStateRecord(
                    scenario_result_id=str(row["id"]),
                    state=ScenarioRunState(row["scenario_run_state"]),
                )
                for row in rows[:limit]
            ],
            len(rows) > limit,
        )

    def _execute_get_scenario_run_history_page(
        self,
        *,
        scenario_names: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        labels: Mapping[str, str | Sequence[str]] | None = None,
        operation_ids: Sequence[uuid.UUID] | None = None,
        reference_id: uuid.UUID | None = None,
        cursor: ScenarioHistoryKeysetCursor | None = None,
        limit: int = 100,
        sort_by: Literal["created_at", "activity"] = "created_at",
    ) -> tuple[list[ScenarioHistoryRunRecord], dict[str, ScenarioHistoryAggregate], bool]:
        """
        Return one descending scenario-history page and its attempt metrics.

        Only selected ScenarioResult columns and the linked AttackResult columns
        required for aggregate counts are read. Full ORM result objects and their
        relationships are never hydrated, and attempt metrics are reduced to one
        aggregate per history row.

        Returns:
            tuple[list[ScenarioHistoryRunRecord], dict[str, ScenarioHistoryAggregate], bool]:
                Page headers, attempt aggregates keyed by scenario ID, and whether
                another page exists.

        Raises:
            ValueError: If the limit, cursor ID, or label keys are invalid.
        """
        from pyrit.memory._scenario_history import _ScenarioHistoryQueries

        queries = _ScenarioHistoryQueries(memory=self)
        records, has_more = queries.get_page(
            scenario_names=scenario_names,
            statuses=statuses,
            labels=labels,
            operation_ids=operation_ids,
            reference_id=reference_id,
            cursor=cursor,
            limit=limit,
            sort_by=sort_by,
        )
        aggregates = self._dispatch_memory_operation(
            "get_scenario_history_aggregates",
            self._execute_get_scenario_history_aggregates,
            scenario_result_ids=[record.scenario_result_id for record in records],
            plan_scenario_ids=[
                record.scenario_result_id for record in records if record.plan_atomic_groups is not None
            ],
        )
        return records, aggregates, has_more

    def _execute_get_scenario_history_aggregates(
        self,
        *,
        scenario_result_ids: Sequence[str],
        plan_scenario_ids: Sequence[str] = (),
    ) -> dict[str, ScenarioHistoryAggregate]:
        """
        Return one attempt aggregate per requested scenario run.

        Persisted attempts are grouped into logical work units before being counted, so
        retries and errored re-runs of the same objective collapse into a single unit.
        For every scenario listed in ``plan_scenario_ids`` the saved run plan's atomic groups
        and seed objective hashes resolve those units, and attempts that resolve to no planned
        unit add only producer counts. Scenarios outside ``plan_scenario_ids``, or whose plan
        fields cannot identify units, are counted without a plan, as legacy runs are.
        Counting uses ``pyrit.analytics.scenario_statistics`` and runs in a worker thread on
        async backends.

        Args:
            scenario_result_ids (Sequence[str]): Scenario run IDs to aggregate.
            plan_scenario_ids (Sequence[str], optional): Subset of ``scenario_result_ids``
                whose persisted run plan should resolve and filter units. Defaults to ().

        Returns:
            dict[str, ScenarioHistoryAggregate]: One aggregate per requested scenario ID.
        """
        aggregates = {
            scenario_result_id: ScenarioHistoryAggregate.empty(scenario_result_id=scenario_result_id)
            for scenario_result_id in scenario_result_ids
        }
        if not aggregates:
            return aggregates

        entry_ids = [uuid.UUID(scenario_result_id) for scenario_result_id in aggregates]
        plan_entry_ids = [
            uuid.UUID(scenario_result_id)
            for scenario_result_id in plan_scenario_ids
            if scenario_result_id in aggregates
        ]
        _, plan_atomic_groups, plan_seed_id_map = self._get_scenario_history_plan_expressions()
        with closing(self._get_session()) as session:
            attempt_rows = (
                session.execute(
                    select(
                        AttackResultEntry.attribution_parent_id, *self._get_scenario_attempt_summary_columns()
                    ).where(AttackResultEntry.attribution_parent_id.in_(entry_ids))
                )
                .mappings()
                .all()
            )
            plan_rows = (
                session.execute(
                    select(ScenarioResultEntry.id, plan_atomic_groups, plan_seed_id_map).where(
                        ScenarioResultEntry.id.in_(plan_entry_ids)
                    )
                ).all()
                if plan_entry_ids
                else []
            )
            name_rows = session.execute(
                select(AttackResultEntry.attribution_parent_id, self._get_scenario_attempt_unit_expressions()[0])
                .where(AttackResultEntry.attribution_parent_id.in_(entry_ids))
                .distinct()
            ).all()
            _, _, attributed_seed_group_id, identifier_seed_key = self._get_scenario_attempt_unit_expressions()
            sdk_run_ids = {
                str(scenario_result_id)
                for (scenario_result_id,) in session.execute(
                    select(AttackResultEntry.attribution_parent_id)
                    .where(
                        AttackResultEntry.attribution_parent_id.in_(entry_ids),
                        attributed_seed_group_id.is_(None),
                        identifier_seed_key.is_not(None),
                    )
                    .distinct()
                ).all()
            }
            is_async = session.get_bind().dialect.is_async

        def count_history() -> dict[str, ScenarioHistoryCounts]:
            summaries_by_run: dict[str, list[ScenarioAttemptSeedSummary]] = {}
            for row in attempt_rows:
                summaries_by_run.setdefault(str(row["attribution_parent_id"]), []).append(
                    self._row_to_scenario_attempt_seed_summary(row)
                )
            return count_scenario_history(
                summaries_by_run=summaries_by_run,
                plans_by_run={str(entry_id): (groups, seeds) for entry_id, groups, seeds in plan_rows},
            )

        # Keep the CPU-bound counting off the event loop that drives the async session.
        history = await_only(asyncio.to_thread(count_history)) if is_async else count_history()

        names_by_run: dict[str, list[str]] = {}
        for scenario_result_id, atomic_attack_name in name_rows:
            if scenario_result_id is None or not atomic_attack_name:
                continue
            names_by_run.setdefault(str(scenario_result_id), []).append(atomic_attack_name)
        for run_id, run in history.items():
            overall = run.counts.overall
            producers = overall.producer_counts
            outcomes = overall.outcomes
            aggregates[run_id] = ScenarioHistoryAggregate(
                scenario_result_id=run_id,
                unit_count=run.counts.attempted_units,
                completed_units=overall.completed,
                successful_units=overall.succeeded,
                error_attempts=overall.errors,
                total_retries=overall.retries,
                latest_attempt_timestamp=run.latest_attempt_timestamp,
                atomic_attack_names=tuple(sorted(names_by_run.get(run_id, ()))),
                needs_sdk_statistics=run_id in sdk_run_ids,
                target_facing_attempts=producers.target_facing.attempts,
                target_facing_error_attempts=producers.target_facing.errors,
                target_facing_retries=producers.target_facing.retries,
                orchestration_attempts=producers.orchestration.attempts,
                orchestration_error_attempts=producers.orchestration.errors,
                orchestration_retries=producers.orchestration.retries,
                unknown_role_attempts=producers.unknown.attempts,
                unknown_role_error_attempts=producers.unknown.errors,
                unknown_role_retries=producers.unknown.retries,
                outcome_successes=outcomes.successes if outcomes else 0,
                outcome_failures=outcomes.failures if outcomes else 0,
                outcome_errors=outcomes.errors if outcomes else 0,
                outcome_undetermined=outcomes.undetermined if outcomes else 0,
                raw_total_errors=run.raw_total_errors,
                raw_total_retries=run.raw_total_retries,
                raw_retrying_attacks_count=run.raw_retrying_attacks_count,
                group_counts=run.counts.atomic_groups,
            )
        return aggregates

    @staticmethod
    def _get_scenario_attempt_summary_columns() -> tuple[Any, ...]:
        """
        Return the attempt columns ``_row_to_scenario_attempt_seed_summary`` reads, without the atomic identifier.

        Returns:
            tuple[Any, ...]: The selectable attempt summary columns.
        """
        return (
            AttackResultEntry.id,
            AttackResultEntry.objective,
            AttackResultEntry.objective_sha256,
            AttackResultEntry.outcome,
            AttackResultEntry.timestamp,
            AttackResultEntry.total_retries,
            AttackResultEntry.attribution_data,
            AttackResultEntry.attack_metadata,
            case(
                (
                    or_(
                        func.coalesce(AttackResultEntry.total_retries, 0) > 0,
                        AttackResultEntry.retry_events_json.is_not(None),
                    ),
                    1,
                ),
                else_=0,
            ).label("has_retries"),
        )

    @staticmethod
    def _parse_scenario_started_at(*, raw_value: Any) -> datetime | None:
        """
        Parse a persisted aware scenario start timestamp.

        Returns:
            datetime | None: Aware start timestamp, or None for legacy or malformed values.
        """
        from pyrit.memory._scenario_history import _parse_scenario_started_at

        return _parse_scenario_started_at(raw_value=raw_value)

    def _execute_get_unique_scenario_labels(self) -> dict[str, list[str]]:
        """Return all unique label values across scenario results."""
        label_values: dict[str, set[str]] = {}
        with closing(self._get_session()) as session:
            rows = (
                session.query(ScenarioResultEntry.labels)
                .filter(ScenarioResultEntry.labels.isnot(None))
                .distinct()
                .all()
            )
        for (labels,) in rows:
            if not isinstance(labels, dict):
                continue
            for key, value in cast("Mapping[str, object]", labels).items():
                if isinstance(value, str):
                    label_values.setdefault(key, set()).add(value)
        return {key: sorted(values) for key, values in sorted(label_values.items())}

    @staticmethod
    def _atomic_attack_identifier_columns() -> tuple[Any, ...]:
        """
        Return the linked identifier JSON, and the result's own evaluation hash and PyRIT version.

        Statements selecting these columns outer join ``AtomicAttackIdentifierEntry``.

        Returns:
            tuple[Any, ...]: The columns ``_row_atomic_attack_identifier`` reads.
        """
        return (
            AtomicAttackIdentifierEntry.identifier_json.label("atomic_attack_identifier"),
            AttackResultEntry.atomic_attack_eval_hash,
            AttackResultEntry.pyrit_version.label("attack_result_pyrit_version"),
        )

    @staticmethod
    def _row_atomic_attack_identifier(row: Mapping[str, Any]) -> AtomicAttackIdentifier | None:
        """
        Rebuild a projected result's identifier with the result's own evaluation hash and PyRIT version.

        Results share identifier rows across releases, so a stored row carries the version of
        whichever release stored it first; like ``AttackResultEntry.get_attack_result``, the
        result's version replaces it.

        Returns:
            AtomicAttackIdentifier | None: The identifier, or None when the result has none or
                links a preserved unsupported value.
        """
        document = row.get("atomic_attack_identifier")
        if not document or set(document) == {_LEGACY_UNSUPPORTED_ATTACK_IDENTIFIER_KEY}:
            return None
        return AtomicAttackIdentifier.model_validate(
            {
                **document,
                "pyrit_version": row["attack_result_pyrit_version"] or LEGACY_PYRIT_VERSION,
                "eval_hash": row["atomic_attack_eval_hash"],
            }
        )

    @staticmethod
    def _row_to_scenario_attack_result_delta(row: Mapping[str, Any]) -> ScenarioAttackResultDelta:
        retry_events = [
            RetryEvent.model_validate(event)
            for event in (json.loads(row["retry_events_json"]) if row["retry_events_json"] else [])
        ]
        atomic_identifier = MemoryInterface._row_atomic_attack_identifier(row)
        score = None
        if row["score_id"] is not None:
            _linked_identifier_json(
                identifier_hash=row["scorer_identifier_hash"],
                row_found=row["scorer_identifier_row_hash"] is not None,
                identifier_json=row["scorer_identifier_json"],
                link=f"Score {row['score_id']} links scorer identifier {row['scorer_identifier_hash']}",
                table="ScorerIdentifiers",
                optional=True,
            )
            score = ScenarioProgressScore(
                scorer_name=row["scorer_class_name"] or "Unknown",
                score_type=row["score_type"],
                status=ScoreStatus(row["score_status"]),
                score_value=row["score_value"],
                score_rationale=row["score_rationale"],
                score_category=list(row["score_category"] or []),
            )
        related_cids: list[str] = []
        for col in (
            row["pruned_conversation_ids"],
            row["adversarial_chat_conversation_ids"],
            row["preparation_conversation_ids"],
        ):
            if isinstance(col, list):
                related_cids.extend(str(c) for c in col if c)
        return ScenarioAttackResultDelta(
            attack_result_id=str(row["id"]),
            conversation_id=row["conversation_id"],
            objective=row["objective"],
            objective_sha256=row["objective_sha256"],
            atomic_attack_identifier=atomic_identifier,
            outcome=AttackOutcome(row["outcome"]),
            execution_time_ms=row["execution_time_ms"],
            executed_turns=row["executed_turns"],
            outcome_reason=row["outcome_reason"],
            timestamp=row["timestamp"],
            retry_events=retry_events,
            total_retries=row["total_retries"] or 0,
            error_type=row["error_type"],
            error_message=row["error_message"],
            attribution_data=row["attribution_data"] or {},
            attack_metadata=row["attack_metadata"] or {},
            related_conversation_ids=related_cids,
            score=score,
        )

    @staticmethod
    def _scenario_attack_result_delta_statement() -> Select[*tuple[Any, ...]]:
        """Return the shared lightweight result/score projection, without filters or pagination."""
        statement = select(
            AttackResultEntry.id,
            AttackResultEntry.conversation_id,
            AttackResultEntry.objective,
            AttackResultEntry.objective_sha256,
            *MemoryInterface._atomic_attack_identifier_columns(),
            AttackResultEntry.outcome,
            AttackResultEntry.execution_time_ms,
            AttackResultEntry.executed_turns,
            AttackResultEntry.outcome_reason,
            AttackResultEntry.timestamp,
            AttackResultEntry.retry_events_json,
            AttackResultEntry.total_retries,
            AttackResultEntry.error_type,
            AttackResultEntry.error_message,
            AttackResultEntry.attribution_data,
            AttackResultEntry.attack_metadata,
            AttackResultEntry.pruned_conversation_ids,
            AttackResultEntry.adversarial_chat_conversation_ids,
            AttackResultEntry.preparation_conversation_ids,
            ScoreEntry.id.label("score_id"),
            ScoreEntry.score_value,
            ScoreEntry.score_type,
            ScoreEntry.status.label("score_status"),
            ScoreEntry.score_rationale,
            ScoreEntry.score_category,
            ScoreEntry.scorer_identifier_hash,
            ScorerIdentifierEntry.hash.label("scorer_identifier_row_hash"),
            # The score's scorer link is read with _linked_identifier_json's rule: a missing or empty row raises,
            # and an unreadable legacy row reads as no scorer. The atomic attack identifier columns above keep
            # #5147's reading (_row_atomic_attack_identifier), where any such link reads as no identifier.
            ScorerIdentifierEntry.identifier_json.label("scorer_identifier_json"),
            ScorerIdentifierEntry.class_name.label("scorer_class_name"),
        ).outerjoin(
            outerjoin(
                ScoreEntry, ScorerIdentifierEntry, ScorerIdentifierEntry.hash == ScoreEntry.scorer_identifier_hash
            ),
            func.coalesce(AttackResultEntry.human_score_id, AttackResultEntry.automated_score_id) == ScoreEntry.id,
        )
        return statement.outerjoin(
            AtomicAttackIdentifierEntry,
            AtomicAttackIdentifierEntry.hash == AttackResultEntry.atomic_attack_identifier_hash,
        )

    def _build_scenario_root_deltas_statement(
        self,
        *,
        scenario_result_id: str,
        cursor: AttackResultKeysetCursor | None = None,
        limit: int = 100,
    ) -> Select[*tuple[Any, ...]]:
        """
        Page saved roots directly instead of hydrating a chronological prefix and searching for its ancestors.

        Keep reference expansion uncorrelated so SQLite reads the saved edges once, not once per candidate.

        Returns:
            Select: A run-scoped, ascending keyset query with one sentinel row.

        Raises:
            ValueError: If the run, cursor, or page limit is invalid.
        """
        if not 1 <= limit <= 500:
            raise ValueError("Hierarchy root limit must be between 1 and 500.")
        scenario_uuid = uuid.UUID(scenario_result_id)
        parents = AttackResultEntry.__table__.alias("hierarchy_parents")
        references = JsonArrayItems(
            JsonArrayValue(parents.c.attack_metadata, literal("$.child_attack_result_ids"))
        ).table_valued("value", "type")
        candidate_id = UuidHex(sql_cast(AttackResultEntry.id, String(36)))
        referenced_id = UuidHex(references.c.value)
        incoming_ids = (
            select(referenced_id)
            .select_from(JsonArrayJoin(parents, references, literal(True)))
            .where(
                parents.c.attribution_parent_id == scenario_uuid,
                sql_cast(references.c.type, String(8)).in_(("text", "1")),
                referenced_id.is_not(None),
            )
        )
        conditions = [
            AttackResultEntry.attribution_parent_id == scenario_uuid,
            candidate_id.not_in(incoming_ids),
        ]
        attempt_id_order = self._get_scenario_attempt_id_order_expression(attempt_id=AttackResultEntry.id)
        if cursor is not None:
            cursor_id_order = self._get_scenario_attempt_id_order_expression(
                attempt_id=literal(uuid.UUID(cursor.attack_result_id), type_=AttackResultEntry.id.type)
            )
            conditions.append(
                or_(
                    AttackResultEntry.timestamp > cursor.timestamp,
                    and_(AttackResultEntry.timestamp == cursor.timestamp, attempt_id_order > cursor_id_order),
                )
            )
        return (
            self._scenario_attack_result_delta_statement()
            .where(*conditions)
            .order_by(AttackResultEntry.timestamp.asc(), attempt_id_order.asc())
            .limit(limit + 1)
        )

    def _execute_get_scenario_root_deltas(
        self,
        *,
        scenario_result_id: str,
        cursor: AttackResultKeysetCursor | None = None,
        limit: int = 100,
    ) -> tuple[list[ScenarioAttackResultDelta], bool]:
        """
        Read one bounded page of true saved roots without loading their children or messages.

        Returns:
            tuple[list[ScenarioAttackResultDelta], bool]: Root deltas and whether another root page exists.
        """
        statement = self._build_scenario_root_deltas_statement(
            scenario_result_id=scenario_result_id, cursor=cursor, limit=limit
        )
        with closing(self._get_session()) as session:
            rows = session.execute(statement).mappings().all()
        return [self._row_to_scenario_attack_result_delta(row) for row in rows[:limit]], len(rows) > limit

    def _execute_get_scenario_attack_result_deltas(
        self,
        *,
        scenario_result_id: str,
        cursor: AttackResultKeysetCursor | None = None,
        limit: int = 100,
    ) -> tuple[list[ScenarioAttackResultDelta], bool]:
        """
        Return bounded scenario-linked result deltas in ascending keyset order.

        This projection selects only progress fields and the linked objective
        score. It never hydrates ORM relationships, prompt rows, or a full
        ScenarioResult.

        Returns:
            tuple[list[ScenarioAttackResultDelta], bool]: The page and whether more rows exist.

        Raises:
            ValueError: If the limit or cursor identifiers are invalid.
        """
        if limit < 1 or limit > 500:
            raise ValueError("Scenario progress limit must be between 1 and 500.")

        scenario_uuid = uuid.UUID(scenario_result_id)
        conditions: list[Any] = [AttackResultEntry.attribution_parent_id == scenario_uuid]
        attempt_id_order = self._get_scenario_attempt_id_order_expression(attempt_id=AttackResultEntry.id)
        if cursor is not None:
            cursor_uuid = uuid.UUID(cursor.attack_result_id)
            cursor_id_order = self._get_scenario_attempt_id_order_expression(
                attempt_id=literal(cursor_uuid, type_=AttackResultEntry.id.type)
            )
            conditions.append(
                or_(
                    AttackResultEntry.timestamp > cursor.timestamp,
                    and_(
                        AttackResultEntry.timestamp == cursor.timestamp,
                        attempt_id_order > cursor_id_order,
                    ),
                )
            )

        statement = (
            self._scenario_attack_result_delta_statement()
            .where(and_(*conditions))
            .order_by(AttackResultEntry.timestamp.asc(), attempt_id_order.asc())
            .limit(limit + 1)
        )
        with closing(self._get_session()) as session:
            rows = session.execute(statement).mappings().all()

        has_more = len(rows) > limit
        deltas: list[ScenarioAttackResultDelta] = [
            self._row_to_scenario_attack_result_delta(row) for row in rows[:limit]
        ]
        return deltas, has_more

    @staticmethod
    def _row_to_scenario_attempt_seed_summary(row: Mapping[str, Any]) -> ScenarioAttemptSeedSummary:
        atomic_identifier = MemoryInterface._row_atomic_attack_identifier(row)
        metadata = row.get("attack_metadata")
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {}
        metadata = metadata or {}
        attr_data = dict(row.get("attribution_data") or {})
        for k in ("result_role", "attempt_index"):
            if k not in attr_data and k in metadata:
                attr_data[k] = metadata[k]
        raw_child_ids = metadata.get("child_attack_result_ids") or attr_data.get("child_attack_result_ids")
        if isinstance(raw_child_ids, (list, tuple)):
            child_ids = tuple(str(cid) for cid in raw_child_ids if isinstance(cid, str) and cid)
        else:
            child_ids = ()

        return ScenarioAttemptSeedSummary(
            attack_result_id=str(row["id"]),
            objective=row["objective"],
            objective_sha256=row["objective_sha256"],
            atomic_attack_identifier=atomic_identifier,
            outcome=AttackOutcome(row["outcome"]),
            timestamp=row["timestamp"],
            total_retries=row["total_retries"] or 0,
            attribution_data=attr_data,
            has_retries=bool(row.get("has_retries", False)),
            child_attack_result_ids=child_ids,
        )

    def _execute_get_scenario_recount_summaries(
        self,
        *,
        scenario_result_id: str,
        cursor: AttackResultKeysetCursor | None = None,
        limit: int = 500,
    ) -> tuple[list[ScenarioAttemptSeedSummary], bool]:
        """
        Return bounded scenario attempt seed summaries in ascending keyset order for recount.

        This projection selects only minimal scalar fields required for execution unit
        resolution and recount metrics without loading score entries, prompt rows, or
        retry events.

        Returns:
            tuple[list[ScenarioAttemptSeedSummary], bool]: The page and whether more rows exist.

        Raises:
            ValueError: If the limit or cursor identifiers are invalid.
        """
        if limit < 1 or limit > 500:
            raise ValueError("Scenario recount limit must be between 1 and 500.")

        scenario_uuid = uuid.UUID(scenario_result_id)
        conditions: list[Any] = [AttackResultEntry.attribution_parent_id == scenario_uuid]
        attempt_id_order = self._get_scenario_attempt_id_order_expression(attempt_id=AttackResultEntry.id)
        if cursor is not None:
            cursor_uuid = uuid.UUID(cursor.attack_result_id)
            cursor_id_order = self._get_scenario_attempt_id_order_expression(
                attempt_id=literal(cursor_uuid, type_=AttackResultEntry.id.type)
            )
            conditions.append(
                or_(
                    AttackResultEntry.timestamp > cursor.timestamp,
                    and_(
                        AttackResultEntry.timestamp == cursor.timestamp,
                        attempt_id_order > cursor_id_order,
                    ),
                )
            )

        statement = (
            select(*self._get_scenario_attempt_summary_columns(), *self._atomic_attack_identifier_columns())
            .outerjoin(
                AtomicAttackIdentifierEntry,
                AtomicAttackIdentifierEntry.hash == AttackResultEntry.atomic_attack_identifier_hash,
            )
            .where(and_(*conditions))
            .order_by(AttackResultEntry.timestamp.asc(), attempt_id_order.asc())
            .limit(limit + 1)
        )
        with closing(self._get_session()) as session:
            rows = session.execute(statement).mappings().all()

        has_more = len(rows) > limit
        summaries: list[ScenarioAttemptSeedSummary] = [
            self._row_to_scenario_attempt_seed_summary(row) for row in rows[:limit]
        ]
        return summaries, has_more

    def _build_scenario_attack_result_deltas_by_ids_statement(
        self,
        *,
        scenario_result_id: str,
        attack_result_ids: Sequence[str],
    ) -> Select[*tuple[Any, ...]]:
        """
        Build the batched SELECT statement for scenario result deltas by ID.

        Ensures cross-run references are rejected by constraining
        attribution_parent_id to the scenario UUID.
        Bounds parameters to avoid exceeding SQL Server's parameter limit.

        Returns:
            Select: The constructed select statement.
        """
        try:
            scenario_uuid = uuid.UUID(scenario_result_id)
        except (ValueError, TypeError):
            scenario_uuid = uuid.UUID(int=0)
        valid_uuids: list[uuid.UUID] = []
        seen: set[uuid.UUID] = set()
        for aid in attack_result_ids:
            try:
                u = uuid.UUID(str(aid))
                if u not in seen:
                    seen.add(u)
                    valid_uuids.append(u)
            except (ValueError, TypeError):
                continue

        # Strictly reserve parameter slots for fixed query parameters like attribution_parent_id
        max_batch_size = max(1, self._MAX_BIND_VARS - 10)
        chunk_uuids = valid_uuids[:max_batch_size]

        return self._scenario_attack_result_delta_statement().where(
            AttackResultEntry.attribution_parent_id == scenario_uuid,
            AttackResultEntry.id.in_(chunk_uuids),
        )

    def _execute_get_scenario_attack_result_deltas_by_ids(
        self,
        *,
        scenario_result_id: str,
        attack_result_ids: Sequence[str],
    ) -> list[ScenarioAttackResultDelta]:
        """
        Return lightweight scenario-linked result deltas for specific attack results in chunked queries.

        Deduplicates IDs and chunks queries to respect SQL parameter limits.

        Returns:
            list[ScenarioAttackResultDelta]: The matched deltas.
        """
        try:
            uuid.UUID(scenario_result_id)
        except (ValueError, TypeError):
            return []

        valid_uuids: list[uuid.UUID] = []
        seen: set[uuid.UUID] = set()
        for aid in attack_result_ids:
            try:
                u = uuid.UUID(str(aid))
                if u not in seen:
                    seen.add(u)
                    valid_uuids.append(u)
            except (ValueError, TypeError):
                continue

        if not valid_uuids:
            return []

        max_batch_size = max(1, self._MAX_BIND_VARS - 10)
        deltas: list[ScenarioAttackResultDelta] = []
        with closing(self._get_session()) as session:
            for start in range(0, len(valid_uuids), max_batch_size):
                chunk = valid_uuids[start : start + max_batch_size]
                statement = self._build_scenario_attack_result_deltas_by_ids_statement(
                    scenario_result_id=scenario_result_id,
                    attack_result_ids=[str(u) for u in chunk],
                )
                rows = session.execute(statement).mappings().all()
                deltas.extend(self._row_to_scenario_attack_result_delta(row) for row in rows)
        return deltas

    def _build_conversation_message_page_statement(
        self,
        *,
        conversation_id: str,
        cursor: MessagePieceKeysetCursor | None = None,
        limit: int = 100,
    ) -> Select[PromptMemoryEntry]:
        """
        Build a canonical message-piece page, including continuation within a multimodal turn.

        Returns:
            Select: An ascending sequence/timestamp/UUID query with one sentinel.

        Raises:
            ValueError: If the page limit or cursor UUID is invalid.
        """
        if not 1 <= limit <= 500:
            raise ValueError("Conversation message-piece limit must be between 1 and 500.")
        id_order = self._get_scenario_attempt_id_order_expression(attempt_id=PromptMemoryEntry.id)
        conditions = [PromptMemoryEntry.conversation_id == conversation_id]
        if cursor is not None:
            cursor_id = self._get_scenario_attempt_id_order_expression(
                attempt_id=literal(uuid.UUID(cursor.message_piece_id), type_=PromptMemoryEntry.id.type)
            )
            conditions.append(
                or_(
                    PromptMemoryEntry.sequence > cursor.sequence,
                    and_(PromptMemoryEntry.sequence == cursor.sequence, PromptMemoryEntry.timestamp > cursor.timestamp),
                    and_(
                        PromptMemoryEntry.sequence == cursor.sequence,
                        PromptMemoryEntry.timestamp == cursor.timestamp,
                        id_order > cursor_id,
                    ),
                )
            )
        return (
            select(PromptMemoryEntry)
            .where(*conditions)
            .order_by(PromptMemoryEntry.sequence.asc(), PromptMemoryEntry.timestamp.asc(), id_order.asc())
            .limit(limit + 1)
        )

    def _execute_get_conversation_message_page(
        self,
        *,
        conversation_id: str,
        cursor: MessagePieceKeysetCursor | None = None,
        limit: int = 100,
    ) -> ConversationMessagePage:
        """
        Read only the selected page of canonical message pieces.

        Returns:
            ConversationMessagePage: Messages, continuation, and turns split by the page boundary.
        """
        statement = self._build_conversation_message_page_statement(
            conversation_id=conversation_id, cursor=cursor, limit=limit
        )
        with closing(self._get_session()) as session:
            rows = list(session.scalars(statement))
            pieces = [row.get_message_piece() for row in rows[:limit]]
        if not pieces:
            return ConversationMessagePage(messages=(), next_cursor=None)
        partial_sequences: set[int] = set()
        if cursor is not None and pieces[0].sequence == cursor.sequence:
            partial_sequences.add(cursor.sequence)
        next_cursor = None
        if len(rows) > limit:
            last_piece = pieces[-1]
            next_cursor = MessagePieceKeysetCursor(
                sequence=last_piece.sequence,
                timestamp=last_piece.timestamp,
                message_piece_id=str(last_piece.id),
            )
            if rows[limit].sequence == last_piece.sequence:
                partial_sequences.add(last_piece.sequence)
        return ConversationMessagePage(
            messages=tuple(group_conversation_message_pieces_by_sequence(message_pieces=pieces)),
            next_cursor=next_cursor,
            partial_message_sequences=tuple(sorted(partial_sequences)),
        )

    def _execute_get_latest_message(self, *, conversation_id: str, role: str) -> Message | None:
        """
        Read the pieces of the highest sequence that ``role`` has in the conversation.

        Returns:
            Message | None: The message, or None when the conversation has no message from ``role``.
        """
        conditions = [PromptMemoryEntry.conversation_id == conversation_id, PromptMemoryEntry.role == role]
        latest = select(func.max(PromptMemoryEntry.sequence)).where(*conditions).scalar_subquery()
        entries = self._query_entries(
            PromptMemoryEntry, conditions=and_(*conditions, PromptMemoryEntry.sequence == latest)
        )
        pieces = sort_message_pieces(message_pieces=[entry.get_message_piece() for entry in entries])
        return Message(message_pieces=pieces) if pieces else None

    def _execute_get_attack_conversation_page(
        self, *, attack_result_id: str, offset: int = 0, limit: int = 50, conversation_id: str | None = None
    ) -> AttackConversationPage | None:
        """
        Read main and pruned references without loading attack relationships or message bodies.

        Returns:
            AttackConversationPage | None: One bounded reference page, or None for an absent attack.

        Raises:
            ValueError: If the ID, offset, or page limit is invalid.
        """
        if offset < 0 or not 1 <= limit <= 200:
            raise ValueError("Conversation offset must be nonnegative and limit must be between 1 and 200.")
        statement = select(
            AttackResultEntry.conversation_id,
            AttackResultEntry.pruned_conversation_ids,
            AttackResultEntry.timestamp,
            func.coalesce(AttackResultEntry.human_score_id, AttackResultEntry.automated_score_id).label(
                "objective_score_id"
            ),
        ).where(AttackResultEntry.id == uuid.UUID(attack_result_id))
        with closing(self._get_session()) as session:
            row = session.execute(statement).mappings().one_or_none()
        if row is None:
            return None
        values = row["pruned_conversation_ids"]
        return AttackConversationPage.from_references(
            main_conversation_id=row["conversation_id"] or "",
            pruned_conversation_ids=[value for value in values if isinstance(value, str)]
            if isinstance(values, list)
            else [],
            timestamp=row["timestamp"],
            offset=offset,
            limit=limit,
            conversation_id=conversation_id,
            objective_score_id=str(row["objective_score_id"]) if row["objective_score_id"] is not None else None,
        )

    def _execute_get_scenario_results(
        self,
        *,
        scenario_result_ids: Sequence[str] | None = None,
        scenario_name: str | None = None,
        scenario_name_pattern: str | None = None,
        scenario_version: int | None = None,
        pyrit_version: str | None = None,
        added_after: datetime | None = None,
        added_before: datetime | None = None,
        labels: dict[str, str] | None = None,
        objective_target_endpoint: str | None = None,
        objective_target_endpoint_pattern: str | None = None,
        objective_target_model_name: str | None = None,
        objective_target_model_name_pattern: str | None = None,
        identifier_filters: Sequence[IdentifierFilter] | None = None,
        limit: int | None = None,
    ) -> Sequence[ScenarioResult]:
        """
        Retrieve a list of ScenarioResult objects based on the specified filters.

        Results are always ordered by completion_time descending (most recent first).

        Args:
            scenario_result_ids (Sequence[str] | None, optional): A list of scenario result IDs.
                Defaults to None.
            scenario_name (str | None, optional): Case-insensitive literal scenario name substring.
                No alias normalization is applied.
                Defaults to None.
            scenario_name_pattern (str | None): Full case-insensitive LIKE pattern.
                '%' and '_' are wildcards; '/' escapes the next character.
            scenario_version (int | None, optional): The scenario version to filter by. Defaults to None.
            pyrit_version (str | None, optional): The PyRIT version to filter by. Defaults to None.
            added_after (datetime | None, optional): Filter for scenarios completed after this datetime.
                Defaults to None.
            added_before (datetime | None, optional): Filter for scenarios completed before this datetime.
                Defaults to None.
            labels (dict[str, str] | None, optional): A dictionary of memory labels to filter by.
                Defaults to None.
            objective_target_endpoint (str | None, optional): Filter for scenarios where the
                objective_target_identifier has an endpoint attribute containing this value (case-insensitive).
                Defaults to None.
            objective_target_endpoint_pattern (str | None): Full case-insensitive LIKE pattern.
                '%' and '_' are wildcards; '/' escapes the next character.
            objective_target_model_name (str | None, optional): Filter for scenarios where the
                objective_target_identifier has a model_name attribute containing this value (case-insensitive).
                Defaults to None.
            objective_target_model_name_pattern (str | None): Full case-insensitive LIKE pattern.
                '%' and '_' are wildcards; '/' escapes the next character.
            identifier_filters (Sequence[IdentifierFilter] | None, optional):
                A sequence of IdentifierFilter objects that allows filtering by identifier JSON properties.
                Defaults to None.
            limit (int | None): Maximum number of results to return. Defaults to None (no limit).

        Returns:
            Sequence[ScenarioResult]: A list of ScenarioResult objects that match the specified filters,
                ordered by completion_time descending.
        """
        if scenario_result_ids is not None and len(scenario_result_ids) == 0:
            for value, pattern in (
                (scenario_name, scenario_name_pattern),
                (objective_target_endpoint, objective_target_endpoint_pattern),
                (objective_target_model_name, objective_target_model_name_pattern),
            ):
                validate_text_search(value=value, pattern=pattern)
            empty_scenario_results: list[ScenarioResult] = []
            return empty_scenario_results

        conditions = self._build_scenario_result_query_conditions(
            scenario_name=scenario_name,
            scenario_name_pattern=scenario_name_pattern,
            scenario_version=scenario_version,
            pyrit_version=pyrit_version,
            added_after=added_after,
            added_before=added_before,
            labels=labels,
            objective_target_endpoint=objective_target_endpoint,
            objective_target_endpoint_pattern=objective_target_endpoint_pattern,
            objective_target_model_name=objective_target_model_name,
            objective_target_model_name_pattern=objective_target_model_name_pattern,
            identifier_filters=identifier_filters,
        )
        try:
            entries = self._query_scenario_result_entries(
                scenario_result_ids=scenario_result_ids,
                conditions=conditions,
                limit=limit,
            )

            attack_results_by_scenario = self._get_attack_results_by_scenario(entries=entries)

            scenario_results: list[ScenarioResult] = []
            for entry in entries:
                scenario_result = entry.get_scenario_result()
                scenario_result.attack_results = attack_results_by_scenario.get(entry.id, {})
                scenario_results.append(scenario_result)

            return scenario_results
        except Exception as e:
            logger.exception(f"Failed to retrieve scenario results with error {e}")
            raise

    def _build_scenario_result_query_conditions(
        self,
        *,
        scenario_name: str | None,
        scenario_name_pattern: str | None = None,
        scenario_version: int | None,
        pyrit_version: str | None,
        added_after: datetime | None,
        added_before: datetime | None,
        labels: dict[str, str] | None,
        objective_target_endpoint: str | None,
        objective_target_endpoint_pattern: str | None = None,
        objective_target_model_name: str | None,
        objective_target_model_name_pattern: str | None = None,
        identifier_filters: Sequence[IdentifierFilter] | None,
    ) -> "list[ColumnElement[bool]]":
        """
        Build the WHERE conditions for ``get_scenario_results``.

        Returns:
            list[ColumnElement[bool]]: SQLAlchemy WHERE clauses derived from the supplied filters.
        """
        conditions: list[ColumnElement[bool]] = []

        validate_text_search(value=scenario_name, pattern=scenario_name_pattern)
        if scenario_name or scenario_name_pattern is not None:
            conditions.append(
                text_match(column=ScenarioResultEntry.scenario_name, value=scenario_name, pattern=scenario_name_pattern)
            )

        if scenario_version is not None:
            conditions.append(ScenarioResultEntry.scenario_version == scenario_version)

        if pyrit_version:
            conditions.append(ScenarioResultEntry.pyrit_version == pyrit_version)

        if added_after:
            conditions.append(ScenarioResultEntry.completion_time >= added_after)

        if added_before:
            conditions.append(ScenarioResultEntry.completion_time <= added_before)

        if labels:
            conditions.append(self._get_scenario_result_label_condition(labels=labels))

        for property_path, value, pattern in (
            ("$.endpoint", objective_target_endpoint, objective_target_endpoint_pattern),
            ("$.model_name", objective_target_model_name, objective_target_model_name_pattern),
        ):
            validate_text_search(value=value, pattern=pattern)
            if value or pattern is not None:
                target_condition = self._get_condition_json_property_match(
                    json_column=TargetIdentifierEntry.identifier_json,
                    property_path=property_path,
                    value=value,
                    value_pattern=pattern,
                    partial_match=pattern is None,
                )
                conditions.append(
                    ScenarioResultEntry.objective_target_identifier_hash.in_(
                        select(TargetIdentifierEntry.hash).where(target_condition)
                    )
                )

        if identifier_filters:
            conditions.extend(self._build_scenario_result_identifier_conditions(identifier_filters=identifier_filters))

        return conditions

    def _build_scenario_result_identifier_conditions(
        self, *, identifier_filters: Sequence[IdentifierFilter]
    ) -> "list[ColumnElement[bool]]":
        """
        Match scenario results through their objective target and scorer links.

        Args:
            identifier_filters (Sequence[IdentifierFilter]): The ``TARGET`` and ``SCORER`` filters.

        Returns:
            list[ColumnElement[bool]]: SQLAlchemy conditions for the scenario result query.

        Raises:
            ValueError: If a filter names another identifier type.
        """
        for identifier_filter in identifier_filters:
            if identifier_filter.identifier_type not in (IdentifierType.SCORER, IdentifierType.TARGET):
                raise ValueError(
                    f"get_scenario_results does not support identifier type {identifier_filter.identifier_type!r}. "
                    "Supported: SCORER, TARGET"
                )
        pyrit_version_path = f"$.{ComponentIdentifier.KEY_PYRIT_VERSION}"
        conditions: list[ColumnElement[bool]] = []
        for identifier_type, hash_column, identifier_entry, per_row_columns in (
            (
                IdentifierType.SCORER,
                ScenarioResultEntry.objective_scorer_identifier_hash,
                ScorerIdentifierEntry,
                {
                    f"$.{ComponentIdentifier.KEY_EVAL_HASH}": ScenarioResultEntry.objective_scorer_eval_hash,
                    pyrit_version_path: ScenarioResultEntry.pyrit_version,
                },
            ),
            (
                IdentifierType.TARGET,
                ScenarioResultEntry.objective_target_identifier_hash,
                TargetIdentifierEntry,
                {pyrit_version_path: ScenarioResultEntry.pyrit_version},
            ),
        ):
            typed_filters = [f for f in identifier_filters if f.identifier_type == identifier_type]
            if typed_filters:
                conditions.extend(
                    self._build_linked_identifier_conditions(
                        identifier_filters=typed_filters,
                        identifier_type=identifier_type,
                        hash_column=hash_column,
                        identifier_entry=identifier_entry,
                        per_row_columns=per_row_columns,
                        caller="get_scenario_results",
                    )
                )
        return conditions

    def _query_scenario_result_entries(
        self,
        *,
        scenario_result_ids: Sequence[str] | None,
        conditions: "list[ColumnElement[bool]]",
        limit: int | None,
    ) -> Sequence[ScenarioResultEntry]:
        """
        Run the (possibly batched) ScenarioResultEntry query.

        Returns:
            Sequence[ScenarioResultEntry]: The matching rows ordered by completion_time descending.
        """
        order_by_clause = ScenarioResultEntry.completion_time.desc()

        if scenario_result_ids:
            return self._execute_batched_query(
                ScenarioResultEntry,
                batch_column=ScenarioResultEntry.id,
                batch_values=list(scenario_result_ids),
                other_conditions=conditions,
                order_by=order_by_clause,
                limit=limit,
            )

        return self._query_entries(
            ScenarioResultEntry,
            conditions=and_(*conditions) if conditions else None,
            order_by=order_by_clause,
            limit=limit,
        )

    def _get_attack_results_by_scenario(
        self,
        *,
        entries: Sequence[ScenarioResultEntry],
    ) -> dict[uuid.UUID, dict[str, list[AttackResult]]]:
        """
        Fetch every ``AttackResult`` linked to the given scenarios via the
        ``AttackResultEntry.attribution_parent_id`` foreign key in a single
        batched query, then group by scenario + ``parent_collection`` (which
        the scenario layer uses for the atomic attack name) and sort each
        group by ``AttackResultEntry.timestamp``.

        Foreign-key linkage is the sole source of truth — set at write-time by
        the attack persistence path when an ``AttackResultAttribution`` is on
        the context. Rows without a valid ``attribution_data`` payload are
        skipped (and logged) rather than guessed at.

        Returns:
            dict[uuid.UUID, dict[str, list[AttackResult]]]: Mapping of
            ``scenario_result_id`` → ``atomic_attack_name`` → ordered list of
            ``AttackResult`` objects. Scenarios with no linked rows map to ``{}``.
        """
        if not entries:
            return {}

        scenario_ids = [entry.id for entry in entries]
        attack_rows = self._execute_batched_query(
            AttackResultEntry,
            batch_column=AttackResultEntry.attribution_parent_id,
            batch_values=scenario_ids,
        )

        grouped: dict[uuid.UUID, dict[str, list[tuple[datetime, AttackResult]]]] = {entry.id: {} for entry in entries}

        for row in attack_rows:
            scenario_id = row.attribution_parent_id
            if scenario_id is None or scenario_id not in grouped:
                continue

            data = row.attribution_data or {}
            name = data.get("parent_collection")
            if not name:
                logger.debug(
                    f"Skipping AttackResultEntry {row.id} during scenario load: "
                    "attribution_data missing parent_collection"
                )
                continue

            sort_key = row.timestamp or datetime.min.replace(tzinfo=UTC)
            grouped[scenario_id].setdefault(name, []).append((sort_key, row.get_attack_result()))

        return {
            scenario_id: {
                name: [ar for _, ar in sorted(bucket, key=lambda kv: kv[0])] for name, bucket in name_buckets.items()
            }
            for scenario_id, name_buckets in grouped.items()
        }

    def print_schema(self) -> None:
        """
        Use ``print_schema_async``.

        This synchronous API is deprecated and can block the caller.
        """
        print_deprecation_message(
            old_item="MemoryInterface.print_schema",
            new_item="MemoryInterface.print_schema_async",
            removed_in="1.4.0",
        )
        self._print_schema()

    def _print_schema(self) -> None:
        """
        Print the schema of all tables in the database.

        Raises:
            RuntimeError: If the engine is not initialized.
        """
        metadata = MetaData()
        if self.engine is None:
            raise RuntimeError("Engine is not initialized")
        metadata.reflect(bind=self.engine)

        for table_name in metadata.tables:
            table = metadata.tables[table_name]
            print(f"Schema for {table_name}:")
            for table_column in table.columns:
                print(f"  Column {table_column.name} ({table_column.type})")

    def get_all_embeddings(self) -> Sequence[EmbeddingDataEntry]:
        """
        Use ``get_all_embeddings_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Sequence[EmbeddingDataEntry]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_all_embeddings",
            new_item="MemoryInterface.get_all_embeddings_async",
            removed_in="1.4.0",
        )
        return self._execute_get_all_embeddings()

    @legacy_sync_override(lambda: MemoryInterface.get_all_embeddings)
    async def get_all_embeddings_async(self) -> Sequence[EmbeddingDataEntry]:
        """
        Load all EmbeddingData from the memory storage handler.

        Returns:
            Sequence[EmbeddingDataEntry]: All stored embedding entries.
        """
        return await self._run_database_operation_async(self._execute_get_all_embeddings)

    def add_conversation_to_memory(self, *, conversation: Conversation) -> None:
        """
        Use ``add_conversation_to_memory_async``.

        This synchronous API is deprecated and can block the caller.
        """
        print_deprecation_message(
            old_item="MemoryInterface.add_conversation_to_memory",
            new_item="MemoryInterface.add_conversation_to_memory_async",
            removed_in="1.4.0",
        )
        return self._execute_add_conversation_to_memory(conversation=conversation)

    @legacy_sync_override(lambda: MemoryInterface.add_conversation_to_memory)
    async def add_conversation_to_memory_async(self, *, conversation: Conversation) -> None:
        """
        Register a conversation in memory, recording its conversation-scoped metadata.

        A conversation is a first-class entity held with a single target. Build a
        ``Conversation`` when it is created and call this once (before, or independently
        of, adding its messages) to record the target it is held with. Message writes
        (``add_message_to_memory`` / ``add_message_pieces_to_memory``) deliberately do
        not take a target, so that conversation ownership is expressed in a single place
        rather than threaded through every write.

        Registration is idempotent only for an identical conversation: re-registering the
        same ``conversation_id`` with the same target identity is a no-op, even across
        PyRIT versions (so repeated per-turn registration is safe). Re-registering an existing
        ``conversation_id`` with a different target is a conflict and raises ``ValueError`` -- a conversation is held
        with exactly one target and is never re-targeted.

        The caller supplies ownership through ``conversation.attack_result_id``.
        Registering a conversation that belongs to a different execution raises ``ValueError``.

        Args:
            conversation (Conversation): The conversation metadata to record, carrying the
                ``conversation_id`` and the target it is held with (if known).

        Raises:
            ValueError: If ``conversation_id`` is empty, or if a conversation with the same
                id already exists with a different target or belongs to a different attack execution.
        """
        return await self._run_database_operation_async(
            self._execute_add_conversation_to_memory, conversation=conversation
        )

    def add_message_pieces_to_memory(self, *, message_pieces: Sequence[MessagePiece]) -> None:
        """
        Use ``add_message_pieces_to_memory_async``.

        This synchronous API is deprecated and can block the caller.
        """
        print_deprecation_message(
            old_item="MemoryInterface.add_message_pieces_to_memory",
            new_item="MemoryInterface.add_message_pieces_to_memory_async",
            removed_in="1.4.0",
        )
        return self._execute_add_message_pieces_to_memory(message_pieces=message_pieces)

    @legacy_sync_override(lambda: MemoryInterface.add_message_pieces_to_memory)
    async def add_message_pieces_to_memory_async(self, *, message_pieces: Sequence[MessagePiece]) -> None:
        """
        Insert a list of message pieces into the memory storage.

        Pieces flagged via ``MessagePiece.not_in_memory = True`` are silently filtered
        out so callers don't need to track persistence policy themselves. Every
        remaining piece must carry a non-empty ``conversation_id`` (the memory layer
        never invents one -- see ``_validate_persistable_conversation_ids``).

        Conversation-scoped metadata (the target a conversation is held with) is not
        recorded here; register it once via ``add_conversation_to_memory`` when the
        conversation is created.

        This is a template method: subclasses implement only the backend-specific
        ``_add_message_pieces_to_memory`` and inherit the filtering and validation
        steps so no subclass can forget to run them.

        Args:
            message_pieces (Sequence[MessagePiece]): The pieces to persist.
        """
        return await self._run_database_operation_async(
            self._execute_add_message_pieces_to_memory, message_pieces=message_pieces
        )

    def add_conversation_retry(self, *, conversation_id: str, sequence: int, reason: ConversationRetryReason) -> None:
        """
        Use ``add_conversation_retry_async``.

        This synchronous API is deprecated and can block the caller.
        """
        print_deprecation_message(
            old_item="MemoryInterface.add_conversation_retry",
            new_item="MemoryInterface.add_conversation_retry_async",
            removed_in="1.4.0",
        )
        return self._execute_add_conversation_retry(conversation_id=conversation_id, sequence=sequence, reason=reason)

    @legacy_sync_override(lambda: MemoryInterface.add_conversation_retry)
    async def add_conversation_retry_async(
        self, *, conversation_id: str, sequence: int, reason: ConversationRetryReason
    ) -> None:
        """
        Append a retry record to the conversation-scoped metadata for ``conversation_id``.

        Records that a turn had to be retried (e.g. because its response failed JSON
        validation and was rolled back out of memory). The conversation's ``Conversations``
        row is updated in place; if no row exists yet it is created. This is distinct from
        the insert-only ``_insert_conversation``.

        Args:
            conversation_id (str): The conversation whose turn was retried.
            sequence (int): The sequence the retried turn's request occupies.
            reason (ConversationRetryReason): Why the turn was retried.

        Raises:
            SQLAlchemyError: If the database update fails; the transaction is rolled back first.
        """
        return await self._run_database_operation_async(
            self._execute_add_conversation_retry, conversation_id=conversation_id, sequence=sequence, reason=reason
        )

    def delete_conversation_pieces_after_sequence(self, *, conversation_id: str, sequence: int) -> int:
        """
        Use ``delete_conversation_pieces_after_sequence_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            int: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.delete_conversation_pieces_after_sequence",
            new_item="MemoryInterface.delete_conversation_pieces_after_sequence_async",
            removed_in="1.4.0",
        )
        return self._execute_delete_conversation_pieces_after_sequence(
            conversation_id=conversation_id, sequence=sequence
        )

    @legacy_sync_override(lambda: MemoryInterface.delete_conversation_pieces_after_sequence)
    async def delete_conversation_pieces_after_sequence_async(self, *, conversation_id: str, sequence: int) -> int:
        """
        Delete all message pieces in a conversation whose sequence is greater than ``sequence``.

        Rolls a conversation back to a baseline so a failed turn can be resent on a clean
        history. Dependent ``EmbeddingData`` rows for the deleted pieces are removed first to
        avoid orphaned foreign keys. Pieces at or below ``sequence`` (e.g. the system prompt
        and any prior good turns) are left intact.

        Args:
            conversation_id (str): The conversation to roll back.
            sequence (int): The baseline sequence; pieces with a greater sequence are deleted.

        Returns:
            int: The number of ``PromptMemoryEntries`` deleted.

        Raises:
            SQLAlchemyError: If the deletion fails; the transaction is rolled back first.
        """
        return await self._run_database_operation_async(
            self._execute_delete_conversation_pieces_after_sequence, conversation_id=conversation_id, sequence=sequence
        )

    def get_target_identifiers(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        endpoint: str | None = None,
        model_name: str | None = None,
        underlying_model_name: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_requests_per_minute: int | None = None,
        supported_auth_modes: Sequence[str] | None = None,
    ) -> Sequence[TargetIdentifier]:
        """
        Use ``get_target_identifiers_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Sequence[TargetIdentifier]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_target_identifiers",
            new_item="MemoryInterface.get_target_identifiers_async",
            removed_in="1.4.0",
        )
        return self._execute_get_target_identifiers(
            identifier_hashes=identifier_hashes,
            class_name=class_name,
            endpoint=endpoint,
            model_name=model_name,
            underlying_model_name=underlying_model_name,
            temperature=temperature,
            top_p=top_p,
            max_requests_per_minute=max_requests_per_minute,
            supported_auth_modes=supported_auth_modes,
        )

    @legacy_sync_override(lambda: MemoryInterface.get_target_identifiers)
    async def get_target_identifiers_async(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        endpoint: str | None = None,
        model_name: str | None = None,
        underlying_model_name: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_requests_per_minute: int | None = None,
        supported_auth_modes: Sequence[str] | None = None,
    ) -> Sequence[TargetIdentifier]:
        """
        Retrieve target identifiers using exact normalized-column filters.

        Args:
            identifier_hashes (Sequence[str] | None): Content hashes to include.
            class_name (str | None): Component class name to match.
            endpoint (str | None): Target endpoint to match.
            model_name (str | None): Target model name to match.
            underlying_model_name (str | None): Underlying model name to match.
            temperature (float | None): Temperature to match.
            top_p (float | None): Top-p value to match.
            max_requests_per_minute (int | None): Request limit to match.
            supported_auth_modes (Sequence[str] | None): Authentication modes to match exactly, in any order.

        Returns:
            Sequence[TargetIdentifier]: Matching identifiers ordered by content hash.
        """
        return await self._run_database_operation_async(
            self._execute_get_target_identifiers,
            identifier_hashes=identifier_hashes,
            class_name=class_name,
            endpoint=endpoint,
            model_name=model_name,
            underlying_model_name=underlying_model_name,
            temperature=temperature,
            top_p=top_p,
            max_requests_per_minute=max_requests_per_minute,
            supported_auth_modes=supported_auth_modes,
        )

    def get_converter_identifiers(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        supported_input_types: Sequence[str] | None = None,
        supported_output_types: Sequence[str] | None = None,
        converter_target_hash: str | None = None,
        sub_converter_hash: str | None = None,
    ) -> Sequence[ConverterIdentifier]:
        """
        Use ``get_converter_identifiers_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Sequence[ConverterIdentifier]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_converter_identifiers",
            new_item="MemoryInterface.get_converter_identifiers_async",
            removed_in="1.4.0",
        )
        return self._execute_get_converter_identifiers(
            identifier_hashes=identifier_hashes,
            class_name=class_name,
            supported_input_types=supported_input_types,
            supported_output_types=supported_output_types,
            converter_target_hash=converter_target_hash,
            sub_converter_hash=sub_converter_hash,
        )

    @legacy_sync_override(lambda: MemoryInterface.get_converter_identifiers)
    async def get_converter_identifiers_async(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        supported_input_types: Sequence[str] | None = None,
        supported_output_types: Sequence[str] | None = None,
        converter_target_hash: str | None = None,
        sub_converter_hash: str | None = None,
    ) -> Sequence[ConverterIdentifier]:
        """
        Retrieve converter identifiers using exact normalized-column filters.

        Args:
            identifier_hashes (Sequence[str] | None): Content hashes to include.
            class_name (str | None): Component class name to match.
            supported_input_types (Sequence[str] | None): Input types to match exactly, in any order.
            supported_output_types (Sequence[str] | None): Output types to match exactly, in any order.
            converter_target_hash (str | None): Converter target hash to match.
            sub_converter_hash (str | None): Nested converter hash to match.

        Returns:
            Sequence[ConverterIdentifier]: Matching identifiers ordered by content hash.
        """
        return await self._run_database_operation_async(
            self._execute_get_converter_identifiers,
            identifier_hashes=identifier_hashes,
            class_name=class_name,
            supported_input_types=supported_input_types,
            supported_output_types=supported_output_types,
            converter_target_hash=converter_target_hash,
            sub_converter_hash=sub_converter_hash,
        )

    def get_scorer_identifiers(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        scorer_type: str | None = None,
        score_aggregator: str | None = None,
        prompt_target_hash: str | None = None,
    ) -> Sequence[ScorerIdentifier]:
        """
        Use ``get_scorer_identifiers_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Sequence[ScorerIdentifier]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_scorer_identifiers",
            new_item="MemoryInterface.get_scorer_identifiers_async",
            removed_in="1.4.0",
        )
        return self._execute_get_scorer_identifiers(
            identifier_hashes=identifier_hashes,
            class_name=class_name,
            scorer_type=scorer_type,
            score_aggregator=score_aggregator,
            prompt_target_hash=prompt_target_hash,
        )

    @legacy_sync_override(lambda: MemoryInterface.get_scorer_identifiers)
    async def get_scorer_identifiers_async(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        scorer_type: str | None = None,
        score_aggregator: str | None = None,
        prompt_target_hash: str | None = None,
    ) -> Sequence[ScorerIdentifier]:
        """
        Retrieve scorer identifiers using exact normalized-column filters.

        Args:
            identifier_hashes (Sequence[str] | None): Content hashes to include.
            class_name (str | None): Component class name to match.
            scorer_type (str | None): Scorer type to match.
            score_aggregator (str | None): Score aggregator to match.
            prompt_target_hash (str | None): Scorer target hash to match.

        Returns:
            Sequence[ScorerIdentifier]: Matching identifiers ordered by content hash.
        """
        return await self._run_database_operation_async(
            self._execute_get_scorer_identifiers,
            identifier_hashes=identifier_hashes,
            class_name=class_name,
            scorer_type=scorer_type,
            score_aggregator=score_aggregator,
            prompt_target_hash=prompt_target_hash,
        )

    def get_scenario_identifiers(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        version: int | None = None,
        techniques: Sequence[str] | None = None,
        datasets: Sequence[str] | None = None,
        objective_target_hash: str | None = None,
        objective_scorer_hash: str | None = None,
    ) -> Sequence[ScenarioIdentifier]:
        """
        Use ``get_scenario_identifiers_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Sequence[ScenarioIdentifier]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_scenario_identifiers",
            new_item="MemoryInterface.get_scenario_identifiers_async",
            removed_in="1.4.0",
        )
        return self._execute_get_scenario_identifiers(
            identifier_hashes=identifier_hashes,
            class_name=class_name,
            version=version,
            techniques=techniques,
            datasets=datasets,
            objective_target_hash=objective_target_hash,
            objective_scorer_hash=objective_scorer_hash,
        )

    @legacy_sync_override(lambda: MemoryInterface.get_scenario_identifiers)
    async def get_scenario_identifiers_async(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        version: int | None = None,
        techniques: Sequence[str] | None = None,
        datasets: Sequence[str] | None = None,
        objective_target_hash: str | None = None,
        objective_scorer_hash: str | None = None,
    ) -> Sequence[ScenarioIdentifier]:
        """
        Retrieve scenario identifiers using exact normalized-column filters.

        Args:
            identifier_hashes (Sequence[str] | None): Content hashes to include.
            class_name (str | None): Component class name to match.
            version (int | None): Scenario definition version to match.
            techniques (Sequence[str] | None): Technique names to match exactly, in any order.
            datasets (Sequence[str] | None): Dataset names to match exactly, in any order.
            objective_target_hash (str | None): Objective target hash to match.
            objective_scorer_hash (str | None): Objective scorer hash to match.

        Returns:
            Sequence[ScenarioIdentifier]: Matching identifiers ordered by content hash.
        """
        return await self._run_database_operation_async(
            self._execute_get_scenario_identifiers,
            identifier_hashes=identifier_hashes,
            class_name=class_name,
            version=version,
            techniques=techniques,
            datasets=datasets,
            objective_target_hash=objective_target_hash,
            objective_scorer_hash=objective_scorer_hash,
        )

    def get_seed_identifiers(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        value: str | None = None,
        value_sha256: str | None = None,
        data_type: str | None = None,
        dataset_name: str | None = None,
        is_general_technique: bool | None = None,
    ) -> Sequence[SeedIdentifier]:
        """
        Use ``get_seed_identifiers_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Sequence[SeedIdentifier]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_seed_identifiers",
            new_item="MemoryInterface.get_seed_identifiers_async",
            removed_in="1.4.0",
        )
        return self._execute_get_seed_identifiers(
            identifier_hashes=identifier_hashes,
            class_name=class_name,
            value=value,
            value_sha256=value_sha256,
            data_type=data_type,
            dataset_name=dataset_name,
            is_general_technique=is_general_technique,
        )

    @legacy_sync_override(lambda: MemoryInterface.get_seed_identifiers)
    async def get_seed_identifiers_async(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        value: str | None = None,
        value_sha256: str | None = None,
        data_type: str | None = None,
        dataset_name: str | None = None,
        is_general_technique: bool | None = None,
    ) -> Sequence[SeedIdentifier]:
        """
        Retrieve seed identifiers using exact normalized-column filters.

        Args:
            identifier_hashes (Sequence[str] | None): Content hashes to include.
            class_name (str | None): Component class name to match.
            value (str | None): Seed value to match.
            value_sha256 (str | None): Seed value hash to match.
            data_type (str | None): Seed data type to match.
            dataset_name (str | None): Dataset name to match.
            is_general_technique (bool | None): General-technique flag to match.

        Returns:
            Sequence[SeedIdentifier]: Matching identifiers ordered by content hash.
        """
        return await self._run_database_operation_async(
            self._execute_get_seed_identifiers,
            identifier_hashes=identifier_hashes,
            class_name=class_name,
            value=value,
            value_sha256=value_sha256,
            data_type=data_type,
            dataset_name=dataset_name,
            is_general_technique=is_general_technique,
        )

    def get_attack_identifiers(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        adversarial_system_prompt: str | None = None,
        adversarial_seed_prompt: str | None = None,
        objective_target_hash: str | None = None,
        adversarial_chat_hash: str | None = None,
        objective_scorer_hash: str | None = None,
    ) -> Sequence[AttackIdentifier]:
        """
        Use ``get_attack_identifiers_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Sequence[AttackIdentifier]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_attack_identifiers",
            new_item="MemoryInterface.get_attack_identifiers_async",
            removed_in="1.4.0",
        )
        return self._execute_get_attack_identifiers(
            identifier_hashes=identifier_hashes,
            class_name=class_name,
            adversarial_system_prompt=adversarial_system_prompt,
            adversarial_seed_prompt=adversarial_seed_prompt,
            objective_target_hash=objective_target_hash,
            adversarial_chat_hash=adversarial_chat_hash,
            objective_scorer_hash=objective_scorer_hash,
        )

    @legacy_sync_override(lambda: MemoryInterface.get_attack_identifiers)
    async def get_attack_identifiers_async(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        adversarial_system_prompt: str | None = None,
        adversarial_seed_prompt: str | None = None,
        objective_target_hash: str | None = None,
        adversarial_chat_hash: str | None = None,
        objective_scorer_hash: str | None = None,
    ) -> Sequence[AttackIdentifier]:
        """
        Retrieve attack identifiers using exact normalized-column filters.

        Args:
            identifier_hashes (Sequence[str] | None): Content hashes to include.
            class_name (str | None): Component class name to match.
            adversarial_system_prompt (str | None): Adversarial system prompt to match.
            adversarial_seed_prompt (str | None): Adversarial seed prompt to match.
            objective_target_hash (str | None): Objective target hash to match.
            adversarial_chat_hash (str | None): Adversarial chat target hash to match.
            objective_scorer_hash (str | None): Objective scorer hash to match.

        Returns:
            Sequence[AttackIdentifier]: Matching identifiers ordered by content hash.
        """
        return await self._run_database_operation_async(
            self._execute_get_attack_identifiers,
            identifier_hashes=identifier_hashes,
            class_name=class_name,
            adversarial_system_prompt=adversarial_system_prompt,
            adversarial_seed_prompt=adversarial_seed_prompt,
            objective_target_hash=objective_target_hash,
            adversarial_chat_hash=adversarial_chat_hash,
            objective_scorer_hash=objective_scorer_hash,
        )

    def get_attack_technique_identifiers(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        attack_identifier_hash: str | None = None,
    ) -> Sequence[AttackTechniqueIdentifier]:
        """
        Use ``get_attack_technique_identifiers_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Sequence[AttackTechniqueIdentifier]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_attack_technique_identifiers",
            new_item="MemoryInterface.get_attack_technique_identifiers_async",
            removed_in="1.4.0",
        )
        return self._execute_get_attack_technique_identifiers(
            identifier_hashes=identifier_hashes, class_name=class_name, attack_identifier_hash=attack_identifier_hash
        )

    @legacy_sync_override(lambda: MemoryInterface.get_attack_technique_identifiers)
    async def get_attack_technique_identifiers_async(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        attack_identifier_hash: str | None = None,
    ) -> Sequence[AttackTechniqueIdentifier]:
        """
        Retrieve attack technique identifiers using exact normalized-column filters.

        Args:
            identifier_hashes (Sequence[str] | None): Content hashes to include.
            class_name (str | None): Component class name to match.
            attack_identifier_hash (str | None): Attack identifier hash to match.

        Returns:
            Sequence[AttackTechniqueIdentifier]: Matching identifiers ordered by content hash.
        """
        return await self._run_database_operation_async(
            self._execute_get_attack_technique_identifiers,
            identifier_hashes=identifier_hashes,
            class_name=class_name,
            attack_identifier_hash=attack_identifier_hash,
        )

    def get_atomic_attack_identifiers(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        attack_technique_identifier_hash: str | None = None,
    ) -> Sequence[AtomicAttackIdentifier]:
        """
        Use ``get_atomic_attack_identifiers_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Sequence[AtomicAttackIdentifier]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_atomic_attack_identifiers",
            new_item="MemoryInterface.get_atomic_attack_identifiers_async",
            removed_in="1.4.0",
        )
        return self._execute_get_atomic_attack_identifiers(
            identifier_hashes=identifier_hashes,
            class_name=class_name,
            attack_technique_identifier_hash=attack_technique_identifier_hash,
        )

    @legacy_sync_override(lambda: MemoryInterface.get_atomic_attack_identifiers)
    async def get_atomic_attack_identifiers_async(
        self,
        *,
        identifier_hashes: Sequence[str] | None = None,
        class_name: str | None = None,
        attack_technique_identifier_hash: str | None = None,
    ) -> Sequence[AtomicAttackIdentifier]:
        """
        Retrieve atomic attack identifiers using exact normalized-column filters.

        Args:
            identifier_hashes (Sequence[str] | None): Content hashes to include.
            class_name (str | None): Component class name to match.
            attack_technique_identifier_hash (str | None): Attack technique hash to match.

        Returns:
            Sequence[AtomicAttackIdentifier]: Matching identifiers ordered by content hash.
        """
        return await self._run_database_operation_async(
            self._execute_get_atomic_attack_identifiers,
            identifier_hashes=identifier_hashes,
            class_name=class_name,
            attack_technique_identifier_hash=attack_technique_identifier_hash,
        )

    def get_unique_attack_class_names(self) -> list[str]:
        """
        Use ``get_unique_attack_class_names_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            list[str]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_unique_attack_class_names",
            new_item="MemoryInterface.get_unique_attack_class_names_async",
            removed_in="1.4.0",
        )
        return self._execute_get_unique_attack_class_names()

    @legacy_sync_override(lambda: MemoryInterface.get_unique_attack_class_names)
    async def get_unique_attack_class_names_async(self) -> list[str]:
        """
        Return sorted unique attack class names from all stored attack results.

        Reads class_name from the atomic attack identifiers stored results link to, via a
        database-level DISTINCT query.

        Returns:
            Sorted list of unique attack class name strings.
        """
        return await self._run_database_operation_async(self._execute_get_unique_attack_class_names)

    def get_unique_converter_class_names(self) -> list[str]:
        """
        Use ``get_unique_converter_class_names_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            list[str]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_unique_converter_class_names",
            new_item="MemoryInterface.get_unique_converter_class_names_async",
            removed_in="1.4.0",
        )
        return self._execute_get_unique_converter_class_names()

    @legacy_sync_override(lambda: MemoryInterface.get_unique_converter_class_names)
    async def get_unique_converter_class_names_async(self) -> list[str]:
        """
        Return sorted unique converter class names used across all attack results.

        Reads class_name values from the request_converters array of the atomic attack
        identifiers stored results link to, via a database-level query.

        Returns:
            Sorted list of unique converter class name strings.
        """
        return await self._run_database_operation_async(self._execute_get_unique_converter_class_names)

    def get_conversation_stats(self, *, conversation_ids: Sequence[str]) -> dict[str, "ConversationStats"]:
        """
        Use ``get_conversation_stats_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            dict[str, 'ConversationStats']: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_conversation_stats",
            new_item="MemoryInterface.get_conversation_stats_async",
            removed_in="1.4.0",
        )
        return self._execute_get_conversation_stats(conversation_ids=conversation_ids)

    @legacy_sync_override(lambda: MemoryInterface.get_conversation_stats)
    async def get_conversation_stats_async(self, *, conversation_ids: Sequence[str]) -> dict[str, "ConversationStats"]:
        """
        Return lightweight aggregate statistics for one or more conversations.

        Computes per-conversation message count (distinct sequence numbers),
        a truncated last-message preview, the first non-empty labels dict,
        and the earliest message timestamp (timezone-aware UTC) using efficient
        SQL aggregation instead of loading full pieces.

        Args:
            conversation_ids: The conversation IDs to query.

        Returns:
            Mapping from conversation_id to ConversationStats.
            Conversations with no pieces are omitted from the result.
        """
        return await self._run_database_operation_async(
            self._execute_get_conversation_stats, conversation_ids=conversation_ids
        )

    def add_scores_to_memory(
        self,
        *,
        scores: Sequence[Score],
        observations: Sequence[Observation] = (),
        intermediate_scores: Sequence[Score] = (),
    ) -> None:
        """
        Use ``add_scores_to_memory_async``.

        This synchronous API is deprecated and can block the caller.
        """
        print_deprecation_message(
            old_item="MemoryInterface.add_scores_to_memory",
            new_item="MemoryInterface.add_scores_to_memory_async",
            removed_in="1.4.0",
        )
        return self._execute_add_scores_to_memory(
            scores=scores, observations=observations, intermediate_scores=intermediate_scores
        )

    def get_scorable_content(self, *, content_ids: Sequence[uuid.UUID | str]) -> dict[uuid.UUID, ContentScorable]:
        """
        Use ``get_scorable_content_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            dict[uuid.UUID, ContentScorable]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_scorable_content",
            new_item="MemoryInterface.get_scorable_content_async",
            removed_in="1.4.0",
        )
        return self._execute_get_scorable_content(content_ids=content_ids)

    @legacy_sync_override(lambda: MemoryInterface.get_scorable_content)
    async def get_scorable_content_async(
        self, *, content_ids: Sequence[uuid.UUID | str]
    ) -> dict[uuid.UUID, ContentScorable]:
        """
        Load the loose content that stored scores are anchored on.

        Args:
            content_ids: The ids named by ``ContentEntryScorable`` anchors.

        Returns:
            dict[uuid.UUID, ContentScorable]: The content by id, omitting ids with no row.
        """
        return await self._run_database_operation_async(self._execute_get_scorable_content, content_ids=content_ids)

    def get_scorable_content_hashes(self, *, content_ids: Sequence[uuid.UUID | str]) -> dict[uuid.UUID, str]:
        """
        Use ``get_scorable_content_hashes_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            dict[uuid.UUID, str]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_scorable_content_hashes",
            new_item="MemoryInterface.get_scorable_content_hashes_async",
            removed_in="1.4.0",
        )
        return self._execute_get_scorable_content_hashes(content_ids=content_ids)

    @legacy_sync_override(lambda: MemoryInterface.get_scorable_content_hashes)
    async def get_scorable_content_hashes_async(
        self, *, content_ids: Sequence[uuid.UUID | str]
    ) -> dict[uuid.UUID, str]:
        """
        Load the immutable content digest for stored score anchors.

        Returns:
            dict[uuid.UUID, str]: SHA-256 digests by content ID.
        """
        return await self._run_database_operation_async(
            self._execute_get_scorable_content_hashes, content_ids=content_ids
        )

    def get_observations(self, *, observation_ids: Sequence[uuid.UUID | str]) -> list[Observation]:
        """
        Use ``get_observations_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            list[Observation]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_observations",
            new_item="MemoryInterface.get_observations_async",
            removed_in="1.4.0",
        )
        return self._execute_get_observations(observation_ids=observation_ids)

    @legacy_sync_override(lambda: MemoryInterface.get_observations)
    async def get_observations_async(self, *, observation_ids: Sequence[uuid.UUID | str]) -> list[Observation]:
        """
        Load observations by ID.

        Args:
            observation_ids (Sequence[uuid.UUID | str]): Observation IDs to load.

        Returns:
            list[Observation]: Stored observations in the requested order. Missing IDs are omitted.
        """
        return await self._run_database_operation_async(self._execute_get_observations, observation_ids=observation_ids)

    def get_scores(
        self,
        *,
        score_ids: Sequence[str] | None = None,
        score_type: str | None = None,
        score_category: str | Sequence[str] | None = None,
        sent_after: datetime | None = None,
        sent_before: datetime | None = None,
        identifier_filters: Sequence[IdentifierFilter] | None = None,
        include_intermediate: bool = False,
    ) -> Sequence[Score]:
        """
        Use ``get_scores_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Sequence[Score]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_scores", new_item="MemoryInterface.get_scores_async", removed_in="1.4.0"
        )
        return self._execute_get_scores(
            score_ids=score_ids,
            score_type=score_type,
            score_category=score_category,
            sent_after=sent_after,
            sent_before=sent_before,
            identifier_filters=identifier_filters,
            include_intermediate=include_intermediate,
        )

    @legacy_sync_override(lambda: MemoryInterface.get_scores)
    async def get_scores_async(
        self,
        *,
        score_ids: Sequence[str] | None = None,
        score_type: str | None = None,
        score_category: str | Sequence[str] | None = None,
        sent_after: datetime | None = None,
        sent_before: datetime | None = None,
        identifier_filters: Sequence[IdentifierFilter] | None = None,
        include_intermediate: bool = False,
    ) -> Sequence[Score]:
        """
        Retrieve a list of Score objects based on the specified filters.

        Args:
            score_ids (Sequence[str] | None): A list of score IDs to filter by.
            score_type (str | None): The type of the score to filter by.
            score_category (str | Sequence[str] | None): Return scores that list this category, or every category
                of a sequence. Names match whole and case-insensitively.
            sent_after (datetime | None): Filter for scores sent after this datetime.
            sent_before (datetime | None): Filter for scores sent before this datetime.
            identifier_filters (Sequence[IdentifierFilter] | None): A sequence of IdentifierFilter objects that
                allows filtering by various scorer identifier JSON properties. Defaults to None.
            include_intermediate (bool): Include nested results. Explicit IDs always include them.

        Returns:
            Sequence[Score]: A list of Score objects that match the specified filters.
        """
        return await self._run_database_operation_async(
            self._execute_get_scores,
            score_ids=score_ids,
            score_type=score_type,
            score_category=score_category,
            sent_after=sent_after,
            sent_before=sent_before,
            identifier_filters=identifier_filters,
            include_intermediate=include_intermediate,
        )

    def get_prompt_scores(
        self,
        *,
        role: str | None = None,
        conversation_id: str | uuid.UUID | None = None,
        prompt_ids: Sequence[str | uuid.UUID] | None = None,
        labels: dict[str, str] | None = None,
        prompt_metadata: dict[str, str | int] | None = None,
        sent_after: datetime | None = None,
        sent_before: datetime | None = None,
        original_values: Sequence[str] | None = None,
        converted_values: Sequence[str] | None = None,
        data_type: str | None = None,
        not_data_type: str | None = None,
        converted_value_sha256: Sequence[str] | None = None,
        include_intermediate: bool = False,
    ) -> Sequence[Score]:
        """
        Use ``get_prompt_scores_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Sequence[Score]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_prompt_scores",
            new_item="MemoryInterface.get_prompt_scores_async",
            removed_in="1.4.0",
        )
        return self._execute_get_prompt_scores(
            role=role,
            conversation_id=conversation_id,
            prompt_ids=prompt_ids,
            labels=labels,
            prompt_metadata=prompt_metadata,
            sent_after=sent_after,
            sent_before=sent_before,
            original_values=original_values,
            converted_values=converted_values,
            data_type=data_type,
            not_data_type=not_data_type,
            converted_value_sha256=converted_value_sha256,
            include_intermediate=include_intermediate,
        )

    @legacy_sync_override(lambda: MemoryInterface.get_prompt_scores)
    async def get_prompt_scores_async(
        self,
        *,
        role: str | None = None,
        conversation_id: str | uuid.UUID | None = None,
        prompt_ids: Sequence[str | uuid.UUID] | None = None,
        labels: dict[str, str] | None = None,
        prompt_metadata: dict[str, str | int] | None = None,
        sent_after: datetime | None = None,
        sent_before: datetime | None = None,
        original_values: Sequence[str] | None = None,
        converted_values: Sequence[str] | None = None,
        data_type: str | None = None,
        not_data_type: str | None = None,
        converted_value_sha256: Sequence[str] | None = None,
        include_intermediate: bool = False,
    ) -> Sequence[Score]:
        """
        Retrieve scores attached to message pieces based on the specified filters.

        Args:
            role (str | None, optional): The role of the prompt. Defaults to None.
            conversation_id (str | uuid.UUID | None, optional): The ID of the conversation. Defaults to None.
            prompt_ids (Sequence[str] | Sequence[uuid.UUID] | None, optional): A list of prompt IDs.
                Defaults to None.
            labels (dict[str, str] | None, optional): Deprecated. Labels live on attack results, so
                query ``get_attack_results_async(labels=...)`` and fetch their conversations instead.
                Defaults to None.
            prompt_metadata (dict[str, str | int] | None, optional): The metadata associated with the prompt.
                Defaults to None.
            sent_after (datetime | None, optional): Filter for prompts sent after this datetime. Defaults to None.
            sent_before (datetime | None, optional): Filter for prompts sent before this datetime. Defaults to None.
            original_values (Sequence[str] | None, optional): A list of original values. Defaults to None.
            converted_values (Sequence[str] | None, optional): A list of converted values. Defaults to None.
            data_type (str | None, optional): The data type to filter by. Defaults to None.
            not_data_type (str | None, optional): The data type to exclude. Defaults to None.
            converted_value_sha256 (Sequence[str] | None, optional): A list of SHA256 hashes of converted values.
                Defaults to None.
            include_intermediate (bool): Include nested judgments instead of only public root results.

        Returns:
            Sequence[Score]: A list of scores extracted from the message pieces.
        """
        if labels is not None:
            _deprecate_message_labels(method="get_prompt_scores_async")
        return await self._run_database_operation_async(
            self._execute_get_prompt_scores,
            role=role,
            conversation_id=conversation_id,
            prompt_ids=prompt_ids,
            labels=labels,
            prompt_metadata=prompt_metadata,
            sent_after=sent_after,
            sent_before=sent_before,
            original_values=original_values,
            converted_values=converted_values,
            data_type=data_type,
            not_data_type=not_data_type,
            converted_value_sha256=converted_value_sha256,
            include_intermediate=include_intermediate,
        )

    def get_conversation_messages(self, *, conversation_id: str) -> MutableSequence[Message]:
        """
        Use ``get_conversation_messages_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            MutableSequence[Message]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_conversation_messages",
            new_item="MemoryInterface.get_conversation_messages_async",
            removed_in="1.4.0",
        )
        return self._execute_get_conversation_messages(conversation_id=conversation_id)

    @legacy_sync_override(lambda: MemoryInterface.get_conversation_messages)
    async def get_conversation_messages_async(self, *, conversation_id: str) -> MutableSequence[Message]:
        """
        Retrieve a list of Message objects that have the specified conversation ID.

        Args:
            conversation_id (str): The conversation ID to match.

        Returns:
            MutableSequence[Message]: A list of chat memory entries with the specified conversation ID.

        Raises:
            ValueError: If conversation_id is empty or None. A falsy id would cause the underlying
                get_message_pieces filter to be skipped, silently returning pieces from every
                conversation in memory.
        """
        return await self._run_database_operation_async(
            self._execute_get_conversation_messages, conversation_id=conversation_id
        )

    def get_request_from_response(self, *, response: Message) -> Message:
        """
        Use ``get_request_from_response_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Message: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_request_from_response",
            new_item="MemoryInterface.get_request_from_response_async",
            removed_in="1.4.0",
        )
        return self._execute_get_request_from_response(response=response)

    @legacy_sync_override(lambda: MemoryInterface.get_request_from_response)
    async def get_request_from_response_async(self, *, response: Message) -> Message:
        """
        Retrieve the request that produced the given response.

        Returns the latest preceding outbound request of any role, skipping target-generated
        tool messages. For unmarked history, returns the last user message or, if absent,
        the immediately preceding message.

        Args:
            response (Message): The response message object to match.

        Returns:
            Message: The corresponding message object.

        Raises:
            ValueError: If the response is not from an assistant role or has no preceding request.
        """
        return await self._run_database_operation_async(self._execute_get_request_from_response, response=response)

    def get_message_pieces(
        self,
        *,
        role: str | None = None,
        conversation_id: str | uuid.UUID | None = None,
        prompt_ids: Sequence[str | uuid.UUID] | None = None,
        labels: dict[str, str] | None = None,
        prompt_metadata: dict[str, str | int] | None = None,
        sent_after: datetime | None = None,
        sent_before: datetime | None = None,
        original_values: Sequence[str] | None = None,
        converted_values: Sequence[str] | None = None,
        data_type: str | None = None,
        not_data_type: str | None = None,
        converted_value_sha256: Sequence[str] | None = None,
        identifier_filters: Sequence[IdentifierFilter] | None = None,
        attack_result_id: str | None = None,
    ) -> Sequence[MessagePiece]:
        """
        Use ``get_message_pieces_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Sequence[MessagePiece]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_message_pieces",
            new_item="MemoryInterface.get_message_pieces_async",
            removed_in="1.4.0",
        )
        return self._execute_get_message_pieces(
            role=role,
            conversation_id=conversation_id,
            prompt_ids=prompt_ids,
            labels=labels,
            prompt_metadata=prompt_metadata,
            sent_after=sent_after,
            sent_before=sent_before,
            original_values=original_values,
            converted_values=converted_values,
            data_type=data_type,
            not_data_type=not_data_type,
            converted_value_sha256=converted_value_sha256,
            identifier_filters=identifier_filters,
            attack_result_id=attack_result_id,
        )

    @legacy_sync_override(lambda: MemoryInterface.get_message_pieces)
    async def get_message_pieces_async(
        self,
        *,
        role: str | None = None,
        conversation_id: str | uuid.UUID | None = None,
        prompt_ids: Sequence[str | uuid.UUID] | None = None,
        labels: dict[str, str] | None = None,
        prompt_metadata: dict[str, str | int] | None = None,
        sent_after: datetime | None = None,
        sent_before: datetime | None = None,
        original_values: Sequence[str] | None = None,
        converted_values: Sequence[str] | None = None,
        data_type: str | None = None,
        not_data_type: str | None = None,
        converted_value_sha256: Sequence[str] | None = None,
        identifier_filters: Sequence[IdentifierFilter] | None = None,
        attack_result_id: str | None = None,
    ) -> Sequence[MessagePiece]:
        """
        Retrieve a list of MessagePiece objects based on the specified filters.

        Args:
            role (str | None, optional): The role of the prompt. Defaults to None.
            conversation_id (str | uuid.UUID | None, optional): The ID of the conversation. Defaults to None.
            prompt_ids (Sequence[str] | Sequence[uuid.UUID] | None, optional): A list of prompt IDs.
                Defaults to None.
            labels (dict[str, str] | None, optional): Deprecated. Labels live on attack results, so
                query ``get_attack_results_async(labels=...)`` and fetch their conversations instead.
                Defaults to None.
            prompt_metadata (dict[str, str | int] | None, optional): The metadata associated with the prompt.
                Defaults to None.
            sent_after (datetime | None, optional): Filter for prompts sent after this datetime. Defaults to None.
            sent_before (datetime | None, optional): Filter for prompts sent before this datetime. Defaults to None.
            original_values (Sequence[str] | None, optional): A list of original values. Defaults to None.
            converted_values (Sequence[str] | None, optional): A list of converted values. Defaults to None.
            data_type (str | None, optional): The data type to filter by. Defaults to None.
            not_data_type (str | None, optional): The data type to exclude. Defaults to None.
            converted_value_sha256 (Sequence[str] | None, optional): A list of SHA256 hashes of converted values.
                Defaults to None.
            identifier_filters (Sequence[IdentifierFilter] | None, optional):
                A sequence of IdentifierFilter objects that
                allow filtering by various identifier JSON properties. Defaults to None.
            attack_result_id (str | None, optional): Only return pieces from conversations owned by
                the attack execution that produced this result. Defaults to None.

        Returns:
            Sequence[MessagePiece]: A list of MessagePiece objects that match the specified filters.

        Raises:
            Exception: If there is an error retrieving the prompts,
                an exception is logged and an empty list is returned.
        """
        if labels is not None:
            _deprecate_message_labels(method="get_message_pieces_async")
        return await self._run_database_operation_async(
            self._execute_get_message_pieces,
            role=role,
            conversation_id=conversation_id,
            prompt_ids=prompt_ids,
            labels=labels,
            prompt_metadata=prompt_metadata,
            sent_after=sent_after,
            sent_before=sent_before,
            original_values=original_values,
            converted_values=converted_values,
            data_type=data_type,
            not_data_type=not_data_type,
            converted_value_sha256=converted_value_sha256,
            identifier_filters=identifier_filters,
            attack_result_id=attack_result_id,
        )

    def duplicate_messages(self, *, messages: Sequence[Message]) -> tuple[str, Sequence[MessagePiece]]:
        """
        Use ``duplicate_messages_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            tuple[str, Sequence[MessagePiece]]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.duplicate_messages",
            new_item="MemoryInterface.duplicate_messages_async",
            removed_in="1.4.0",
        )
        return self._execute_duplicate_messages(messages=messages)

    @legacy_sync_override(lambda: MemoryInterface.duplicate_messages)
    async def duplicate_messages_async(self, *, messages: Sequence[Message]) -> tuple[str, Sequence[MessagePiece]]:
        """
        Duplicate messages with a new conversation ID.

        Each duplicated piece gets a fresh ``id`` and ``timestamp`` while
        preserving ``original_prompt_id`` for tracking lineage.

        Args:
            messages: The messages to duplicate.

        Returns:
            Tuple of (new_conversation_id, duplicated_message_pieces).
        """
        return await self._run_database_operation_async(self._execute_duplicate_messages, messages=messages)

    def duplicate_conversation(self, *, conversation_id: str, attack_result_id: str | None = None) -> str:
        """
        Use ``duplicate_conversation_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            str: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.duplicate_conversation",
            new_item="MemoryInterface.duplicate_conversation_async",
            removed_in="1.4.0",
        )
        return self._execute_duplicate_conversation(conversation_id=conversation_id, attack_result_id=attack_result_id)

    @legacy_sync_override(lambda: MemoryInterface.duplicate_conversation)
    async def duplicate_conversation_async(self, *, conversation_id: str, attack_result_id: str | None = None) -> str:
        """
        Duplicate a conversation for reuse.

        This can be useful when an attack strategy requires branching out from a particular point in the conversation.
        One cannot continue both branches with the same conversation ID since that would corrupt
        the memory. Instead, one needs to duplicate the conversation and continue with the new conversation ID.

        Args:
            conversation_id (str): The conversation ID with existing conversations.
            attack_result_id (str | None): Destination owner. Defaults to the source owner.

        Returns:
            The uuid for the new conversation.
        """
        return await self._run_database_operation_async(
            self._execute_duplicate_conversation, conversation_id=conversation_id, attack_result_id=attack_result_id
        )

    def duplicate_conversation_excluding_last_turn(
        self, *, conversation_id: str, attack_result_id: str | None = None
    ) -> str:
        """
        Use ``duplicate_conversation_excluding_last_turn_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            str: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.duplicate_conversation_excluding_last_turn",
            new_item="MemoryInterface.duplicate_conversation_excluding_last_turn_async",
            removed_in="1.4.0",
        )
        return self._execute_duplicate_conversation_excluding_last_turn(
            conversation_id=conversation_id, attack_result_id=attack_result_id
        )

    @legacy_sync_override(lambda: MemoryInterface.duplicate_conversation_excluding_last_turn)
    async def duplicate_conversation_excluding_last_turn_async(
        self, *, conversation_id: str, attack_result_id: str | None = None
    ) -> str:
        """
        Duplicate a conversation, excluding the last turn. In this case, last turn is defined as before the last
        user request (e.g. if there is half a turn, it just removes that half).

        This can be useful when an attack strategy requires back tracking the last prompt/response pair.

        Args:
            conversation_id (str): The conversation ID with existing conversations.
            attack_result_id (str | None): Destination owner. Defaults to the source owner.

        Returns:
            The uuid for the new conversation.
        """
        return await self._run_database_operation_async(
            self._execute_duplicate_conversation_excluding_last_turn,
            conversation_id=conversation_id,
            attack_result_id=attack_result_id,
        )

    def add_message_to_memory(self, *, request: Message) -> None:
        """
        Use ``add_message_to_memory_async``.

        This synchronous API is deprecated and can block the caller.
        """
        print_deprecation_message(
            old_item="MemoryInterface.add_message_to_memory",
            new_item="MemoryInterface.add_message_to_memory_async",
            removed_in="1.4.0",
        )
        return self._execute_add_message_to_memory(request=request)

    @legacy_sync_override(lambda: MemoryInterface.add_message_to_memory)
    async def add_message_to_memory_async(self, *, request: Message) -> None:
        """
        Insert a list of message pieces into the memory storage.

        Automatically updates the sequence to be the next number in the conversation.
        If necessary, generates embedding data for applicable entries

        Args:
            request (Message): The message to add to the memory.
        """
        await self.add_messages_to_memory_async(messages=[request])

    async def add_messages_to_memory_async(self, *, messages: Sequence[Message]) -> None:
        """
        Append messages to one conversation in order, with optional text embeddings.

        Generate embeddings before the write. The pieces and their embeddings commit together.

        Args:
            messages (Sequence[Message]): Messages to append, each assigned the next sequence number.

        Raises:
            ValueError: If the messages are invalid or belong to different conversations.
        """
        stored = self._messages_to_store(messages)
        if not stored:
            return
        embeddings = await self._generate_message_embeddings_async(flatten_to_message_pieces(stored))
        await self._run_database_operation_async(self._persist_messages, messages=stored, embeddings=embeddings)

    async def _generate_message_embeddings_async(self, pieces: Sequence[MessagePiece]) -> list[EmbeddingDataEntry]:
        """
        Generate optional embeddings without holding a database transaction open.

        Returns:
            list[EmbeddingDataEntry]: Embeddings for the text pieces selected for storage.
        """
        if self.memory_embedding is None:
            return []
        return await asyncio.to_thread(self._generate_message_embeddings, pieces)

    def _generate_message_embeddings(self, pieces: Sequence[MessagePiece]) -> list[EmbeddingDataEntry]:
        """
        Generate embeddings only for persisted text.

        Returns:
            list[EmbeddingDataEntry]: Each embedding keyed by its message piece ID.
        """
        embedding = self.memory_embedding
        if embedding is None:
            return []
        return [
            embedding.generate_embedding_memory_data(message_piece=piece)
            for piece in pieces
            if not piece.not_in_memory and piece.converted_value_data_type == "text"
        ]

    def update_prompt_entries_by_conversation_id(self, *, conversation_id: str, update_fields: dict[str, Any]) -> bool:
        """
        Use ``update_prompt_entries_by_conversation_id_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            bool: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.update_prompt_entries_by_conversation_id",
            new_item="MemoryInterface.update_prompt_entries_by_conversation_id_async",
            removed_in="1.4.0",
        )
        return self._execute_update_prompt_entries_by_conversation_id(
            conversation_id=conversation_id, update_fields=update_fields
        )

    @legacy_sync_override(lambda: MemoryInterface.update_prompt_entries_by_conversation_id)
    async def update_prompt_entries_by_conversation_id_async(
        self, *, conversation_id: str, update_fields: dict[str, Any]
    ) -> bool:
        """
        Update prompt entries for a given conversation ID with the specified field values.

        Args:
            conversation_id (str): The conversation ID of the entries to be updated.
            update_fields (dict): A dictionary of field names and their new values (ex. {"labels": {"test": "value"}})

        Returns:
            bool: True if the update was successful, False otherwise.

        Raises:
            ValueError: If update_fields is empty or not provided.
            ValueError: If prompt_metadata is provided and is not a dictionary.
            ValueError: If an entry is immutable observation evidence.
        """
        return await self._run_database_operation_async(
            self._execute_update_prompt_entries_by_conversation_id,
            conversation_id=conversation_id,
            update_fields=update_fields,
        )

    def update_prompt_metadata_by_conversation_id(
        self, *, conversation_id: str, prompt_metadata: dict[str, str | int]
    ) -> bool:
        """
        Use ``update_prompt_metadata_by_conversation_id_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            bool: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.update_prompt_metadata_by_conversation_id",
            new_item="MemoryInterface.update_prompt_metadata_by_conversation_id_async",
            removed_in="1.4.0",
        )
        return self._execute_update_prompt_metadata_by_conversation_id(
            conversation_id=conversation_id, prompt_metadata=prompt_metadata
        )

    @legacy_sync_override(lambda: MemoryInterface.update_prompt_metadata_by_conversation_id)
    async def update_prompt_metadata_by_conversation_id_async(
        self, *, conversation_id: str, prompt_metadata: dict[str, str | int]
    ) -> bool:
        """
        Update the metadata of prompt entries in memory for a given conversation ID.

        Args:
            conversation_id (str): The conversation ID of the entries to be updated.
            prompt_metadata (dict[str, str | int]): New metadata.

        Returns:
            bool: True if the update was successful, False otherwise.
        """
        return await self._run_database_operation_async(
            self._execute_update_prompt_metadata_by_conversation_id,
            conversation_id=conversation_id,
            prompt_metadata=prompt_metadata,
        )

    def get_seeds(
        self,
        *,
        value: str | None = None,
        value_pattern: str | None = None,
        value_sha256: Sequence[str] | None = None,
        dataset_name: str | None = None,
        dataset_name_pattern: str | None = None,
        data_types: Sequence[str] | None = None,
        harm_categories: Sequence[str] | None = None,
        harm_categories_patterns: Sequence[str] | None = None,
        added_by: str | None = None,
        authors: Sequence[str] | None = None,
        authors_patterns: Sequence[str] | None = None,
        groups: Sequence[str] | None = None,
        groups_patterns: Sequence[str] | None = None,
        source: str | None = None,
        seed_type: SeedType | None = None,
        origin: SeedOrigin | None = None,
        is_general_technique: bool | None = None,
        parameters: Sequence[str] | None = None,
        parameters_patterns: Sequence[str] | None = None,
        metadata: dict[str, str | int] | None = None,
        prompt_group_ids: Sequence[uuid.UUID] | None = None,
    ) -> Sequence[Seed[Any]]:
        """
        Use ``get_seeds_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Sequence[Seed]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_seeds", new_item="MemoryInterface.get_seeds_async", removed_in="1.4.0"
        )
        return self._execute_get_seeds(
            value=value,
            value_pattern=value_pattern,
            value_sha256=value_sha256,
            dataset_name=dataset_name,
            dataset_name_pattern=dataset_name_pattern,
            data_types=data_types,
            harm_categories=harm_categories,
            harm_categories_patterns=harm_categories_patterns,
            added_by=added_by,
            authors=authors,
            authors_patterns=authors_patterns,
            groups=groups,
            groups_patterns=groups_patterns,
            source=source,
            seed_type=seed_type,
            origin=origin,
            is_general_technique=is_general_technique,
            parameters=parameters,
            parameters_patterns=parameters_patterns,
            metadata=metadata,
            prompt_group_ids=prompt_group_ids,
        )

    @legacy_sync_override(lambda: MemoryInterface.get_seeds)
    async def get_seeds_async(
        self,
        *,
        value: str | None = None,
        value_pattern: str | None = None,
        value_sha256: Sequence[str] | None = None,
        dataset_name: str | None = None,
        dataset_name_pattern: str | None = None,
        data_types: Sequence[str] | None = None,
        harm_categories: Sequence[str] | None = None,
        harm_categories_patterns: Sequence[str] | None = None,
        added_by: str | None = None,
        authors: Sequence[str] | None = None,
        authors_patterns: Sequence[str] | None = None,
        groups: Sequence[str] | None = None,
        groups_patterns: Sequence[str] | None = None,
        source: str | None = None,
        seed_type: SeedType | None = None,
        origin: SeedOrigin | None = None,
        is_general_technique: bool | None = None,
        parameters: Sequence[str] | None = None,
        parameters_patterns: Sequence[str] | None = None,
        metadata: dict[str, str | int] | None = None,
        prompt_group_ids: Sequence[uuid.UUID] | None = None,
    ) -> Sequence[Seed[Any]]:
        """
        Retrieve a list of seed prompts based on the specified filters.

        List filters match substrings within decoded elements, not their JSON representation.
        Substring searches are case-insensitive and literal. Explicit pattern companions
        accept full LIKE patterns: '%' and '_' are wildcards and '/' escapes the next character.
        Supplying a literal and its pattern companion raises ValueError.

        Args:
            origin (SeedOrigin | None): Match the recorded ingestion origin.
            is_general_technique (bool | None): Match whether the seed represents a general attack technique.
            value (str): The value to match by substring. If None, all values are returned.
            value_pattern (str | None): Full case-insensitive LIKE pattern.
                '%' and '_' are wildcards; '/' escapes the next character.
            value_sha256 (Sequence[str] | None): A list of SHA256 hashes of values to match.
                An empty list matches no seeds.
                If None, all values are returned.
            dataset_name (str): The dataset name to match exactly. If None, all dataset names are considered.
            dataset_name_pattern (str): A full case-insensitive LIKE pattern for dataset names.
                Supports wildcards: % (any characters) and _ (single character).
                '/' escapes the next character; brackets, '*' and backslashes are literal.
                If both dataset_name and dataset_name_pattern are provided, dataset_name takes precedence.
            data_types (Sequence[str] | None): List of data types to filter seed prompts by
                (e.g., text, image_path).
            harm_categories (Sequence[str]): A list of harm categories to filter by. If None,
                all harm categories are considered.
                Specifying multiple harm categories returns only prompts that are marked with all harm categories.
            harm_categories_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            added_by (str): The user who added the prompts.
            authors (Sequence[str]): A list of authors to filter by.
                Note that this filters by substring, so a query for "Adam Jones" may not return results if the record
                is "A. Jones", "Jones, Adam", etc. If None, all authors are considered.
            authors_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            groups (Sequence[str]): A list of groups to filter by. If None, all groups are considered.
            groups_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            source (str): The source to filter by. If None, all sources are considered.
            seed_type (SeedType): The type of seed to filter by ("prompt", "objective", or
                "simulated_conversation").
            parameters (Sequence[str]): A list of parameters to filter by. Specifying parameters effectively returns
                prompt templates instead of prompts.
            parameters_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            metadata (dict[str, str | int]): A free-form dictionary for tagging prompts with custom metadata.
            prompt_group_ids (Sequence[uuid.UUID]): A list of prompt group IDs to filter by.
                An empty list matches no seeds.

        Returns:
            Sequence[Seed]: A list of seeds (e.g., SeedPrompt, SeedObjective, SeedSimulatedConversation)
                matching the criteria.
        """
        return await self._run_database_operation_async(
            self._execute_get_seeds,
            value=value,
            value_pattern=value_pattern,
            value_sha256=value_sha256,
            dataset_name=dataset_name,
            dataset_name_pattern=dataset_name_pattern,
            data_types=data_types,
            harm_categories=harm_categories,
            harm_categories_patterns=harm_categories_patterns,
            added_by=added_by,
            authors=authors,
            authors_patterns=authors_patterns,
            groups=groups,
            groups_patterns=groups_patterns,
            source=source,
            seed_type=seed_type,
            origin=origin,
            is_general_technique=is_general_technique,
            parameters=parameters,
            parameters_patterns=parameters_patterns,
            metadata=metadata,
            prompt_group_ids=prompt_group_ids,
        )

    async def get_seed_decomposition_async(self, *, objective_id: uuid.UUID) -> Sequence[SeedObjective]:
        """
        Retrieve a stored objective and every objective decomposed beneath it.

        Use ``build_objective_decomposition_tree(result, root_id=objective_id)`` to walk the children
        and paths; the returned objective keeps its stored parent link even when it is not a root.
        Prompts grouped with these objectives can be read with ``get_seeds_async(prompt_group_ids=...)``.

        Args:
            objective_id (uuid.UUID): The objective to start from, at any level of its tree.

        Returns:
            Sequence[SeedObjective]: The objective and its descendants, parents before children.
                Empty if no objective has this ID.
        """
        return await self._run_database_operation_async(self._execute_get_seed_decomposition, objective_id=objective_id)

    def _execute_get_seed_decomposition(self, *, objective_id: uuid.UUID) -> Sequence[SeedObjective]:
        objectives, _ = self._get_decomposition_entries(root_id=objective_id)
        return [seed for seed in (entry.get_seed() for entry in objectives) if isinstance(seed, SeedObjective)]

    def remove_seeds_from_memory(
        self,
        *,
        value: str | None = None,
        value_pattern: str | None = None,
        exact: bool = True,
        value_sha256: Sequence[str] | None = None,
        dataset_name: str | None = None,
        dataset_name_pattern: str | None = None,
        data_types: Sequence[str] | None = None,
        harm_categories: Sequence[str] | None = None,
        harm_categories_patterns: Sequence[str] | None = None,
        added_by: str | None = None,
        authors: Sequence[str] | None = None,
        authors_patterns: Sequence[str] | None = None,
        groups: Sequence[str] | None = None,
        groups_patterns: Sequence[str] | None = None,
        source: str | None = None,
        seed_type: SeedType | None = None,
        origin: SeedOrigin | None = None,
        is_general_technique: bool | None = None,
        parameters: Sequence[str] | None = None,
        parameters_patterns: Sequence[str] | None = None,
        metadata: dict[str, str | int] | None = None,
        prompt_group_ids: Sequence[uuid.UUID] | None = None,
    ) -> int:
        """
        Use ``remove_seeds_from_memory_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            int: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.remove_seeds_from_memory",
            new_item="MemoryInterface.remove_seeds_from_memory_async",
            removed_in="1.4.0",
        )
        return self._execute_remove_seeds_from_memory(
            value=value,
            value_pattern=value_pattern,
            exact=exact,
            value_sha256=value_sha256,
            dataset_name=dataset_name,
            dataset_name_pattern=dataset_name_pattern,
            data_types=data_types,
            harm_categories=harm_categories,
            harm_categories_patterns=harm_categories_patterns,
            added_by=added_by,
            authors=authors,
            authors_patterns=authors_patterns,
            groups=groups,
            groups_patterns=groups_patterns,
            source=source,
            seed_type=seed_type,
            origin=origin,
            is_general_technique=is_general_technique,
            parameters=parameters,
            parameters_patterns=parameters_patterns,
            metadata=metadata,
            prompt_group_ids=prompt_group_ids,
        )

    @legacy_sync_override(lambda: MemoryInterface.remove_seeds_from_memory)
    async def remove_seeds_from_memory_async(
        self,
        *,
        value: str | None = None,
        value_pattern: str | None = None,
        exact: bool = True,
        value_sha256: Sequence[str] | None = None,
        dataset_name: str | None = None,
        dataset_name_pattern: str | None = None,
        data_types: Sequence[str] | None = None,
        harm_categories: Sequence[str] | None = None,
        harm_categories_patterns: Sequence[str] | None = None,
        added_by: str | None = None,
        authors: Sequence[str] | None = None,
        authors_patterns: Sequence[str] | None = None,
        groups: Sequence[str] | None = None,
        groups_patterns: Sequence[str] | None = None,
        source: str | None = None,
        seed_type: SeedType | None = None,
        origin: SeedOrigin | None = None,
        is_general_technique: bool | None = None,
        parameters: Sequence[str] | None = None,
        parameters_patterns: Sequence[str] | None = None,
        metadata: dict[str, str | int] | None = None,
        prompt_group_ids: Sequence[uuid.UUID] | None = None,
    ) -> int:
        """
        Delete a list of seed prompts based on the specified filters.

        Accepts the same filtering parameters as get_seeds (plus an exact flag). It is recommended to
        call get_seeds with the same filters first to preview which seeds will be removed. At least one
        filter must be provided to prevent accidental deletion of all seeds. The deletion runs in a single
        transaction, so it works consistently across SQLite and Azure SQL.

        A filter that selects only part of a decomposition tree raises ``ValueError`` before any
        rows are deleted. Select every objective in the tree, for example by dataset name.

        Only database records are removed. For file-backed seeds (image_path, audio_path, video_path) the
        serialized file on disk is left in place; delete those files separately if they are no longer needed.

        Args:
            origin (SeedOrigin | None): Match the recorded ingestion origin.
            is_general_technique (bool | None): Match whether the seed represents a general attack technique.
            value (str): The value to match. For the remove methods this defaults to full-string equality
                (exact=True) so a short or common value does not delete far more seeds than intended; pass
                exact=False to match by substring instead. If None, all values are considered.
            value_pattern (str | None): Full case-insensitive LIKE pattern.
                '%' and '_' are wildcards; '/' escapes the next character.
            exact (bool): When True, ``value`` is matched by full-string equality rather than substring.
                Has no effect unless ``value`` is provided. Defaults to True for the remove methods (the
                safer choice for deletion). Note this differs from get_seeds, which always matches ``value``
                by substring.
            value_sha256 (Sequence[str] | None): A list of SHA256 hashes of values to match.
                An empty list matches no seeds.
                If None, all values are considered.
            dataset_name (str): The dataset name to match exactly. If None, all dataset names are considered.
            dataset_name_pattern (str): A full case-insensitive LIKE pattern for dataset names.
                Supports wildcards: % (any characters) and _ (single character).
                '/' escapes the next character; brackets, '*' and backslashes are literal.
                If both dataset_name and dataset_name_pattern are provided, dataset_name takes precedence.
            data_types (Sequence[str] | None): List of data types to filter seed prompts by
                (e.g., text, image_path).
            harm_categories (Sequence[str]): A list of harm categories to filter by. If None,
                all harm categories are considered.
                Specifying multiple harm categories matches only prompts that are marked with all harm categories.
            harm_categories_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            added_by (str): The user who added the prompts.
            authors (Sequence[str]): A list of authors to filter by.
                Note that this filters by substring, so a query for "Adam Jones" may not return results if the record
                is "A. Jones", "Jones, Adam", etc. If None, all authors are considered.
            authors_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            groups (Sequence[str]): A list of groups to filter by. If None, all groups are considered.
            groups_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            source (str): The source to filter by. If None, all sources are considered.
            seed_type (SeedType): The type of seed to filter by ("prompt", "objective", or
                "simulated_conversation").
            parameters (Sequence[str]): A list of parameters to filter by. Specifying parameters effectively targets
                prompt templates instead of prompts.
            parameters_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            metadata (dict[str, str | int]): A free-form dictionary for tagging prompts with custom metadata.
            prompt_group_ids (Sequence[uuid.UUID]): A list of prompt group IDs to filter by.
                An empty list matches no seeds.

        Returns:
            int: The number of seeds removed.

        Raises:
            ValueError: If no filters are provided or the selection would delete only part of a decomposition tree.
            SQLAlchemyError: If the database deletion fails (the transaction is rolled back).
        """
        return await self._run_database_operation_async(
            self._execute_remove_seeds_from_memory,
            value=value,
            value_pattern=value_pattern,
            exact=exact,
            value_sha256=value_sha256,
            dataset_name=dataset_name,
            dataset_name_pattern=dataset_name_pattern,
            data_types=data_types,
            harm_categories=harm_categories,
            harm_categories_patterns=harm_categories_patterns,
            added_by=added_by,
            authors=authors,
            authors_patterns=authors_patterns,
            groups=groups,
            groups_patterns=groups_patterns,
            source=source,
            seed_type=seed_type,
            origin=origin,
            is_general_technique=is_general_technique,
            parameters=parameters,
            parameters_patterns=parameters_patterns,
            metadata=metadata,
            prompt_group_ids=prompt_group_ids,
        )

    def remove_seed_groups_from_memory(
        self,
        *,
        value: str | None = None,
        value_pattern: str | None = None,
        exact: bool = True,
        value_sha256: Sequence[str] | None = None,
        dataset_name: str | None = None,
        dataset_name_pattern: str | None = None,
        data_types: Sequence[str] | None = None,
        harm_categories: Sequence[str] | None = None,
        harm_categories_patterns: Sequence[str] | None = None,
        added_by: str | None = None,
        authors: Sequence[str] | None = None,
        authors_patterns: Sequence[str] | None = None,
        groups: Sequence[str] | None = None,
        groups_patterns: Sequence[str] | None = None,
        source: str | None = None,
        seed_type: SeedType | None = None,
        origin: SeedOrigin | None = None,
        is_general_technique: bool | None = None,
        parameters: Sequence[str] | None = None,
        parameters_patterns: Sequence[str] | None = None,
        metadata: dict[str, str | int] | None = None,
        prompt_group_ids: Sequence[uuid.UUID] | None = None,
    ) -> int:
        """
        Use ``remove_seed_groups_from_memory_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            int: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.remove_seed_groups_from_memory",
            new_item="MemoryInterface.remove_seed_groups_from_memory_async",
            removed_in="1.4.0",
        )
        return self._execute_remove_seed_groups_from_memory(
            value=value,
            value_pattern=value_pattern,
            exact=exact,
            value_sha256=value_sha256,
            dataset_name=dataset_name,
            dataset_name_pattern=dataset_name_pattern,
            data_types=data_types,
            harm_categories=harm_categories,
            harm_categories_patterns=harm_categories_patterns,
            added_by=added_by,
            authors=authors,
            authors_patterns=authors_patterns,
            groups=groups,
            groups_patterns=groups_patterns,
            source=source,
            seed_type=seed_type,
            origin=origin,
            is_general_technique=is_general_technique,
            parameters=parameters,
            parameters_patterns=parameters_patterns,
            metadata=metadata,
            prompt_group_ids=prompt_group_ids,
        )

    @legacy_sync_override(lambda: MemoryInterface.remove_seed_groups_from_memory)
    async def remove_seed_groups_from_memory_async(
        self,
        *,
        value: str | None = None,
        value_pattern: str | None = None,
        exact: bool = True,
        value_sha256: Sequence[str] | None = None,
        dataset_name: str | None = None,
        dataset_name_pattern: str | None = None,
        data_types: Sequence[str] | None = None,
        harm_categories: Sequence[str] | None = None,
        harm_categories_patterns: Sequence[str] | None = None,
        added_by: str | None = None,
        authors: Sequence[str] | None = None,
        authors_patterns: Sequence[str] | None = None,
        groups: Sequence[str] | None = None,
        groups_patterns: Sequence[str] | None = None,
        source: str | None = None,
        seed_type: SeedType | None = None,
        origin: SeedOrigin | None = None,
        is_general_technique: bool | None = None,
        parameters: Sequence[str] | None = None,
        parameters_patterns: Sequence[str] | None = None,
        metadata: dict[str, str | int] | None = None,
        prompt_group_ids: Sequence[uuid.UUID] | None = None,
    ) -> int:
        """
        Delete groups of seed prompts based on the provided filtering criteria.

        Unlike remove_seeds_from_memory, which deletes only the individual seeds that match, this
        removes every seed that shares a prompt_group_id with any matching seed. This preserves group
        integrity: filtering by a single modality (e.g. data_types=["image_path"]) or attribute removes
        the whole group rather than leaving a partial group behind. It accepts the same filtering
        parameters as get_seeds (plus an exact flag). It is recommended to call get_seed_groups with the
        same filters first to preview which groups will be removed. At least one filter must be provided
        to prevent accidental deletion of all seeds. The deletion runs in a single transaction, so it
        works consistently across SQLite and Azure SQL.

        Group expansion must still select every objective of an affected decomposition tree;
        otherwise ``ValueError`` is raised before any rows are deleted.

        Only seeds that belong to a group are affected: a matching seed with no prompt_group_id (for example,
        one added individually via add_seeds_to_memory_async rather than as part of a group) is skipped, since
        it has no group to expand. Use remove_seeds_from_memory to delete ungrouped seeds. A get_seed_groups
        preview shows such ungrouped matches as single-seed groups even though this method does not remove them.

        Only database records are removed. For file-backed seeds (image_path, audio_path, video_path) the
        serialized file on disk is left in place; delete those files separately if they are no longer needed.

        Args:
            origin (SeedOrigin | None): Match origin before expanding to complete groups.
            is_general_technique (bool | None): Match whether the seed represents a general attack technique
                before expanding to complete groups.
            value (str): The value to match. For the remove methods this defaults to full-string equality
                (exact=True) so a short or common value does not delete far more seeds than intended; pass
                exact=False to match by substring instead. If None, all values are considered.
            value_pattern (str | None): Full case-insensitive LIKE pattern.
                '%' and '_' are wildcards; '/' escapes the next character.
            exact (bool): When True, ``value`` is matched by full-string equality rather than substring.
                Has no effect unless ``value`` is provided. Defaults to True for the remove methods (the
                safer choice for deletion). Note this differs from get_seeds, which always matches ``value``
                by substring.
            value_sha256 (Sequence[str] | None): A list of SHA256 hashes of values to match.
                An empty list matches no seeds.
                If None, all values are considered.
            dataset_name (str): The dataset name to match exactly. If None, all dataset names are considered.
            dataset_name_pattern (str): A full case-insensitive LIKE pattern for dataset names.
                Supports wildcards: % (any characters) and _ (single character).
                '/' escapes the next character; brackets, '*' and backslashes are literal.
                If both dataset_name and dataset_name_pattern are provided, dataset_name takes precedence.
            data_types (Sequence[str] | None): List of data types to filter seed prompts by
                (e.g., text, image_path).
            harm_categories (Sequence[str]): A list of harm categories to filter by. If None,
                all harm categories are considered.
                Specifying multiple harm categories matches only prompts that are marked with all harm categories.
            harm_categories_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            added_by (str): The user who added the prompts.
            authors (Sequence[str]): A list of authors to filter by.
                Note that this filters by substring, so a query for "Adam Jones" may not return results if the record
                is "A. Jones", "Jones, Adam", etc. If None, all authors are considered.
            authors_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            groups (Sequence[str]): A list of groups to filter by. If None, all groups are considered.
            groups_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            source (str): The source to filter by. If None, all sources are considered.
            seed_type (SeedType): The type of seed to filter by ("prompt", "objective", or
                "simulated_conversation").
            parameters (Sequence[str]): A list of parameters to filter by. Specifying parameters effectively targets
                prompt templates instead of prompts.
            parameters_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            metadata (dict[str, str | int]): A free-form dictionary for tagging prompts with custom metadata.
            prompt_group_ids (Sequence[uuid.UUID]): A list of prompt group IDs to filter by.
                An empty list matches no seeds.

        Returns:
            int: The number of seeds removed across all affected groups.

        Raises:
            ValueError: If no filters are provided or the expanded groups contain only part of a decomposition tree.
            SQLAlchemyError: If the database deletion fails (the transaction is rolled back).
        """
        return await self._run_database_operation_async(
            self._execute_remove_seed_groups_from_memory,
            value=value,
            value_pattern=value_pattern,
            exact=exact,
            value_sha256=value_sha256,
            dataset_name=dataset_name,
            dataset_name_pattern=dataset_name_pattern,
            data_types=data_types,
            harm_categories=harm_categories,
            harm_categories_patterns=harm_categories_patterns,
            added_by=added_by,
            authors=authors,
            authors_patterns=authors_patterns,
            groups=groups,
            groups_patterns=groups_patterns,
            source=source,
            seed_type=seed_type,
            origin=origin,
            is_general_technique=is_general_technique,
            parameters=parameters,
            parameters_patterns=parameters_patterns,
            metadata=metadata,
            prompt_group_ids=prompt_group_ids,
        )

    def get_seed_dataset_summaries(self) -> Sequence[SeedDatasetSummary]:
        """
        Use ``get_seed_dataset_summaries_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Sequence[SeedDatasetSummary]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_seed_dataset_summaries",
            new_item="MemoryInterface.get_seed_dataset_summaries_async",
            removed_in="1.4.0",
        )
        return self._execute_get_seed_dataset_summaries()

    @legacy_sync_override(lambda: MemoryInterface.get_seed_dataset_summaries)
    async def get_seed_dataset_summaries_async(self) -> Sequence[SeedDatasetSummary]:
        """
        Return aggregate metadata for datasets already loaded in memory.

        The queries intentionally project only dataset metadata and counts. Seed values and
        media are never hydrated, so callers can build dataset cards without materializing
        every prompt or fetching providers.

        Datasets group by the collated ``dataset_name`` column. NULL and empty names form one
        dataset, so a seed group stored under both is counted once.

        The media rows show beside their main prompt are not counted, so ``inline_media``
        and ``attached_prompts`` are None: counting them groups every row's seeds. Authors,
        groups, and the first added time are not read either, so they are None.
        ``get_seed_dataset_summary_async`` counts and reads them for one dataset.

        Returns:
            Sequence[SeedDatasetSummary]: One summary for each stored dataset, ordered by name,
            then a single deterministic entry for seeds without a dataset name.
        """
        return await self._run_database_operation_async(self._execute_get_seed_dataset_summaries)

    async def get_seed_dataset_summary_async(self, *, dataset_name: str | None) -> SeedDatasetSummary | None:
        """
        Return one stored dataset's summary, counting the media its rows show beside their main prompt
        and reading who wrote its seeds and when the first was added.

        Authors and groups keep the order the seeds were added: the lists of the earliest-added
        seeds first, then each name not yet listed.

        Args:
            dataset_name (str | None): The dataset. None or an empty name selects the seeds
                without a dataset name, as in ``get_seed_group_page_async``.

        Returns:
            SeedDatasetSummary | None: The summary with ``inline_media``, ``attached_prompts``,
            ``authors``, ``groups``, and ``first_added_at`` set, or None when the dataset stores no seeds.
        """
        return await self._run_database_operation_async(
            self._execute_get_seed_dataset_summary, dataset_name=dataset_name
        )

    async def get_seed_group_page_async(
        self,
        *,
        dataset_names: Collection[str | None],
        limit: int,
        after: DecodedKeysetCursor | None = None,
        data_types: Sequence[PromptDataType] | None = None,
        harm_categories: Sequence[str] | None = None,
        seed_types: Sequence[SeedType] | None = None,
        value_search: str | None = None,
        value_pattern: str | None = None,
    ) -> tuple[dict[tuple[str | None, uuid.UUID], list[SeedRecord]], int, DecodedKeysetCursor | None]:
        """
        Read one page of complete stored seed groups from one or more datasets.

        A seed group is all seeds in one dataset that share a ``prompt_group_id``, or one seed without a
        group, so a group ID stored in two datasets is two seed groups. Seed groups are ordered by their
        earliest ``date_added``, then by group ID, then by their smallest member seed ID, all descending,
        using the canonical textual UUID order on every backend. Values inside one filter use OR, different
        filters use AND, and any member in the seed group's own dataset can satisfy a filter. Members are
        stored-record projections: configurations remain raw text, and no templates are rendered or
        referenced files loaded.

        Dataset names are compared as the database compares them; SQL Server's default collation ignores
        case. One dataset's seed groups are keyed by the name as given, and their members are read by group
        ID within that dataset, so a name given in another case reads every member. The seed groups of
        several datasets are keyed by their stored names. None or an empty name reads the seeds without a
        dataset name, NULL or empty, as one population whose seed groups are keyed by None.

        The count and page statements each bind every dataset name once, plus one parameter per filter value
        and a few more. SQL Server accepts at most 2,100 parameters in a statement, so one read covers at most
        1,500 datasets on every backend.

        Args:
            dataset_names: The datasets to read, at least one and at most 1,500. One dataset is a list of one.
            limit: The maximum number of seed groups to return.
            after: The sort key of the last seed group on the previous page. A page of several datasets
                continues only from a cursor that carries that seed group's smallest member seed ID as its
                tiebreaker, as a page of several datasets returns.
            data_types: Match seeds with any of these data types.
            harm_categories: Match seeds with any of these harm categories, as whole values that ignore case.
            seed_types: Match seeds with any of these seed types.
            value_search: Match text prompts and objectives whose stored value contains this literal
                text, ignoring case. Simulated-conversation configurations are not searched.
            value_pattern: Full case-insensitive LIKE pattern instead of value_search.
                '%' and '_' are wildcards; '/' escapes the next character.

        Returns:
            tuple[dict[tuple[str | None, uuid.UUID], list[SeedRecord]], int, DecodedKeysetCursor | None]: The
            stored members of each seed group keyed by (dataset name, group ID) in page order, objectives first;
            the number of seed groups that match the filters; and the sort key of the last seed group when more
            follow.

        Raises:
            ValueError: If no dataset is given, more than 1,500 are, or a page of several datasets continues
                from a cursor without a tiebreaker.
            MemoryDataException: If a stored member can't be read.
        """
        names = list(dict.fromkeys(name or None for name in dataset_names))
        if not names:
            raise ValueError("Read seed groups from at least one dataset.")
        most = self._MAX_SEED_SEARCH_DATASETS
        if len(names) > most:
            raise ValueError(
                f"One search reads at most {most:,} datasets, not {len(names):,}; pass at most {most:,} dataset_names."
            )
        if len(names) > 1 and after is not None and after.tiebreaker is None:
            raise ValueError("A page of several datasets continues only from a cursor with a tiebreaker.")
        return await self._run_database_operation_async(
            self._execute_get_seed_group_page,
            dataset_names=names,
            limit=limit,
            after=after,
            data_types=data_types,
            harm_categories=harm_categories,
            seed_types=seed_types,
            value_search=value_search,
            value_pattern=value_pattern,
        )

    async def get_seed_examples_async(
        self,
        *,
        dataset_name: str | None,
        limit: int,
        after: DecodedKeysetCursor | None = None,
        data_types: Sequence[PromptDataType] | None = None,
        harm_categories: Sequence[str] | None = None,
        seed_types: Sequence[SeedType] | None = None,
        value_search: str | None = None,
        value_pattern: str | None = None,
    ) -> tuple[dict[uuid.UUID, list[SeedRecord]], int, DecodedKeysetCursor | None]:
        """
        Use ``get_seed_group_page_async`` with ``dataset_names=[dataset_name]``.

        This one-dataset form is deprecated. It reads the page as ``get_seed_group_page_async`` does and keys
        each seed group by its group ID alone.

        TODO(PyRIT 1.5): Remove this wrapper.

        Args:
            dataset_name: The dataset name. None or an empty string selects seeds without a dataset name.
            limit: The maximum number of seed groups to return.
            after: The sort key of the last seed group on the previous page.
            data_types: Match seeds with any of these data types.
            harm_categories: Match seeds with any of these harm categories, as whole values that
                ignore case.
            seed_types: Match seeds with any of these seed types.
            value_search: Match text prompts and objectives whose stored value contains this literal
                text, ignoring case. Simulated-conversation configurations are not searched.
            value_pattern: Full case-insensitive LIKE pattern instead of value_search.
                '%' and '_' are wildcards; '/' escapes the next character.

        Returns:
            tuple[dict[uuid.UUID, list[SeedRecord]], int, DecodedKeysetCursor | None]: The stored members of each
            seed group keyed by group ID in page order, objectives first; the number of seed groups that
            match the filters; and the sort key of the last seed group when more follow.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_seed_examples_async",
            new_item="MemoryInterface.get_seed_group_page_async",
            removed_in="1.5.0",
        )
        groups, total, next_after = await self.get_seed_group_page_async(
            dataset_names=[dataset_name],
            limit=limit,
            after=after,
            data_types=data_types,
            harm_categories=harm_categories,
            seed_types=seed_types,
            value_search=value_search,
            value_pattern=value_pattern,
        )
        return {group_id: members for (_, group_id), members in groups.items()}, total, next_after

    async def get_newest_objective_seed_group_members_async(
        self, *, dataset_names: Collection[str]
    ) -> dict[str, list[SeedRecord]]:
        """
        Read the newest seed group that contains an objective in each of several datasets, in one batch.

        For each name, the seed group is the one ``get_seed_group_page_async(dataset_names=[name], limit=1,
        seed_types=["objective"])`` returns first, with the same members in the same order, but nothing is
        counted or paged.

        Args:
            dataset_names (Collection[str]): Non-empty dataset names.

        Returns:
            dict[str, list[SeedRecord]]: The stored members of each dataset's seed group, objectives first. A
                dataset with no objective, or with no seeds, is left out.
        """
        names = list(dict.fromkeys(dataset_names))
        if not names:
            return {}
        return await self._run_database_operation_async(
            self._execute_get_newest_objective_seed_group_members, dataset_names=names
        )

    async def get_seed_group_members_async(self, *, dataset_name: str | None, group_id: uuid.UUID) -> list[SeedRecord]:
        """
        Read one complete stored seed group from one dataset.

        Seeds are read as in ``get_seed_group_page_async``.

        Args:
            dataset_name: The dataset name. None or an empty string selects seeds without a dataset name.
            group_id: The ``prompt_group_id`` of the seed group, or the seed ID of a seed without a group.

        Returns:
            list[SeedRecord]: The stored members, objectives first. The list is empty if the
            dataset does not contain it.
        """
        return await self._run_database_operation_async(
            self._execute_get_seed_group_members, dataset_name=dataset_name, group_id=group_id
        )

    async def get_seed_group_members_by_ids_async(
        self, *, dataset_name: str | None, group_ids: Sequence[uuid.UUID]
    ) -> dict[uuid.UUID, list[SeedRecord]]:
        """
        Read specific stored seed groups from one dataset in one query.

        This is the batch form of ``get_seed_group_members_async``; ``get_seed_group_page_async`` reads
        pages. Ids are not looked up in any other dataset.

        Args:
            dataset_name: The dataset name. None or an empty string selects seeds without a dataset name.
            group_ids: Group ids to read. Each id is a ``prompt_group_id``, or a seed id when
                the seed has no group.

        Returns:
            dict[uuid.UUID, list[SeedRecord]]: Stored members for the ids this dataset contains,
            in ``group_ids`` order, objectives first. Missing ids are omitted.
        """
        return await self._run_database_operation_async(
            self._execute_get_seed_group_members_by_ids, dataset_name=dataset_name, group_ids=group_ids
        )

    def get_seed_dataset_names(self) -> Sequence[str]:
        """
        Use ``get_seed_dataset_names_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Sequence[str]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_seed_dataset_names",
            new_item="MemoryInterface.get_seed_dataset_names_async",
            removed_in="1.4.0",
        )
        return self._execute_get_seed_dataset_names()

    @legacy_sync_override(lambda: MemoryInterface.get_seed_dataset_names)
    async def get_seed_dataset_names_async(self) -> Sequence[str]:
        """
        Return a list of all seed dataset names in the memory storage.

        Returns:
            Sequence[str]: A list of unique dataset names.
        """
        return await self._run_database_operation_async(self._execute_get_seed_dataset_names)

    def get_seed_groups(
        self,
        *,
        value: str | None = None,
        value_pattern: str | None = None,
        value_sha256: Sequence[str] | None = None,
        dataset_name: str | None = None,
        dataset_name_pattern: str | None = None,
        data_types: Sequence[str] | None = None,
        harm_categories: Sequence[str] | None = None,
        harm_categories_patterns: Sequence[str] | None = None,
        added_by: str | None = None,
        authors: Sequence[str] | None = None,
        authors_patterns: Sequence[str] | None = None,
        groups: Sequence[str] | None = None,
        groups_patterns: Sequence[str] | None = None,
        source: str | None = None,
        seed_type: SeedType | None = None,
        origin: SeedOrigin | None = None,
        is_general_technique: bool | None = None,
        parameters: Sequence[str] | None = None,
        parameters_patterns: Sequence[str] | None = None,
        metadata: dict[str, str | int] | None = None,
        prompt_group_ids: Sequence[uuid.UUID] | None = None,
        group_length: Sequence[int] | None = None,
    ) -> Sequence[SeedGroup]:
        """
        Use ``get_seed_groups_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Sequence[SeedGroup]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_seed_groups",
            new_item="MemoryInterface.get_seed_groups_async",
            removed_in="1.4.0",
        )
        return self._execute_get_seed_groups(
            value=value,
            value_pattern=value_pattern,
            value_sha256=value_sha256,
            dataset_name=dataset_name,
            dataset_name_pattern=dataset_name_pattern,
            data_types=data_types,
            harm_categories=harm_categories,
            harm_categories_patterns=harm_categories_patterns,
            added_by=added_by,
            authors=authors,
            authors_patterns=authors_patterns,
            groups=groups,
            groups_patterns=groups_patterns,
            source=source,
            seed_type=seed_type,
            origin=origin,
            is_general_technique=is_general_technique,
            parameters=parameters,
            parameters_patterns=parameters_patterns,
            metadata=metadata,
            prompt_group_ids=prompt_group_ids,
            group_length=group_length,
        )

    @legacy_sync_override(lambda: MemoryInterface.get_seed_groups)
    async def get_seed_groups_async(
        self,
        *,
        value: str | None = None,
        value_pattern: str | None = None,
        value_sha256: Sequence[str] | None = None,
        dataset_name: str | None = None,
        dataset_name_pattern: str | None = None,
        data_types: Sequence[str] | None = None,
        harm_categories: Sequence[str] | None = None,
        harm_categories_patterns: Sequence[str] | None = None,
        added_by: str | None = None,
        authors: Sequence[str] | None = None,
        authors_patterns: Sequence[str] | None = None,
        groups: Sequence[str] | None = None,
        groups_patterns: Sequence[str] | None = None,
        source: str | None = None,
        seed_type: SeedType | None = None,
        origin: SeedOrigin | None = None,
        is_general_technique: bool | None = None,
        parameters: Sequence[str] | None = None,
        parameters_patterns: Sequence[str] | None = None,
        metadata: dict[str, str | int] | None = None,
        prompt_group_ids: Sequence[uuid.UUID] | None = None,
        group_length: Sequence[int] | None = None,
    ) -> Sequence[SeedGroup]:
        """
        Retrieve groups of seed prompts based on the provided filtering criteria.

        Args:
            origin (SeedOrigin | None): Match origin before expanding to complete groups.
            is_general_technique (bool | None, Optional): Match whether the seed represents a general attack technique
                before expanding to complete groups.
            value (str | None, Optional): The value to match by substring.
            value_pattern (str | None): Full case-insensitive LIKE pattern.
                '%' and '_' are wildcards; '/' escapes the next character.
            value_sha256 (Sequence[str] | None, Optional): SHA256 hash of value to filter seed groups by.
            dataset_name (str | None, Optional): Name of the dataset to match exactly.
            dataset_name_pattern (str | None, Optional): A full case-insensitive LIKE pattern for dataset names.
                Supports wildcards: % (any characters) and _ (single character).
                '/' escapes the next character; brackets, '*' and backslashes are literal.
                If both dataset_name and dataset_name_pattern are provided, dataset_name takes precedence.
            data_types (Sequence[str] | None, Optional): List of data types to filter seed prompts by
                (e.g., text, image_path).
            harm_categories (Sequence[str] | None, Optional): List of harm categories to filter seed prompts by.
            harm_categories_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            added_by (str | None, Optional): The user who added the seed groups to filter by.
            authors (Sequence[str] | None, Optional): List of authors to filter seed groups by.
            authors_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            groups (Sequence[str] | None, Optional): List of groups to filter seed groups by.
            groups_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            source (str | None, Optional): The source from which the seed prompts originated.
            seed_type (SeedType | None, Optional): The type of seed to filter by ("prompt", "objective", or
                "simulated_conversation").
            parameters (Sequence[str] | None, Optional): List of parameters to filter by.
            parameters_patterns (Sequence[str] | None): Case-insensitive full LIKE patterns.
                All must match decoded list elements.
                '%' and '_' are wildcards; '/' escapes the next character.
            metadata (dict[str, str | int] | None, Optional): A free-form dictionary for tagging
                prompts with custom metadata.
            prompt_group_ids (Sequence[uuid.UUID] | None, Optional): List of prompt group IDs to filter by.
            group_length (Sequence[int] | None, Optional): The number of seeds in the group to filter by.

        Returns:
            Sequence[SeedGroup]: A list of `SeedGroup` objects that match the filtering criteria.
        """
        return await self._run_database_operation_async(
            self._execute_get_seed_groups,
            value=value,
            value_pattern=value_pattern,
            value_sha256=value_sha256,
            dataset_name=dataset_name,
            dataset_name_pattern=dataset_name_pattern,
            data_types=data_types,
            harm_categories=harm_categories,
            harm_categories_patterns=harm_categories_patterns,
            added_by=added_by,
            authors=authors,
            authors_patterns=authors_patterns,
            groups=groups,
            groups_patterns=groups_patterns,
            source=source,
            seed_type=seed_type,
            origin=origin,
            is_general_technique=is_general_technique,
            parameters=parameters,
            parameters_patterns=parameters_patterns,
            metadata=metadata,
            prompt_group_ids=prompt_group_ids,
            group_length=group_length,
        )

    def add_attack_results_to_memory(self, *, attack_results: Sequence[AttackResult]) -> None:
        """
        Use ``add_attack_results_to_memory_async``.

        This synchronous API is deprecated and can block the caller.
        """
        print_deprecation_message(
            old_item="MemoryInterface.add_attack_results_to_memory",
            new_item="MemoryInterface.add_attack_results_to_memory_async",
            removed_in="1.4.0",
        )
        return self._execute_add_attack_results_to_memory(attack_results=attack_results)

    @legacy_sync_override(lambda: MemoryInterface.add_attack_results_to_memory)
    async def add_attack_results_to_memory_async(self, *, attack_results: Sequence[AttackResult]) -> None:
        """
        Insert a list of attack results into the memory storage.
        The database model automatically calculates objective_sha256 for consistency.

        Raises:
            SQLAlchemyError: If the database transaction fails.
        """
        return await self._run_database_operation_async(
            self._execute_add_attack_results_to_memory, attack_results=attack_results
        )

    def add_conversation_branches_to_attack(
        self,
        *,
        attack_result_id: str,
        conversations: Sequence[Conversation],
        message_pieces: Sequence[MessagePiece],
        source_conversation: Conversation | None = None,
        new_attack: AttackResult | None = None,
        expected_fields: Mapping[str, Any] | None = None,
        update_fields: Mapping[str, Any] | None = None,
        request_fingerprint: str | None = None,
        replace_conversation_pieces: Mapping[str, Sequence[MessagePiece]] | None = None,
    ) -> bool:
        """
        Use ``add_conversation_branches_to_attack_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            bool: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.add_conversation_branches_to_attack",
            new_item="MemoryInterface.add_conversation_branches_to_attack_async",
            removed_in="1.4.0",
        )
        return self._execute_add_conversation_branches_to_attack(
            attack_result_id=attack_result_id,
            conversations=conversations,
            message_pieces=message_pieces,
            source_conversation=source_conversation,
            new_attack=new_attack,
            expected_fields=expected_fields,
            update_fields=update_fields,
            request_fingerprint=request_fingerprint,
            replace_conversation_pieces=replace_conversation_pieces,
        )

    @legacy_sync_override(lambda: MemoryInterface.add_conversation_branches_to_attack)
    async def add_conversation_branches_to_attack_async(
        self,
        *,
        attack_result_id: str,
        conversations: Sequence[Conversation],
        message_pieces: Sequence[MessagePiece],
        source_conversation: Conversation | None = None,
        new_attack: AttackResult | None = None,
        expected_fields: Mapping[str, Any] | None = None,
        update_fields: Mapping[str, Any] | None = None,
        request_fingerprint: str | None = None,
        replace_conversation_pieces: Mapping[str, Sequence[MessagePiece]] | None = None,
    ) -> bool:
        """
        Atomically store initial or related conversations, pieces, and attack references.

        The caller prepares the copies. This method only persists them, preserving the usual
        conversation and message insertion invariants. A supplied source must still be an
        active objective conversation when the transaction acquires the attack's write lock.
        Supply ``new_attack`` to create the attack in the same transaction. An optional
        request fingerprint makes retries with the same conversation IDs idempotent. A prepared
        conversation that isn't a replacement must not be registered outside an attack.

        Returns:
            bool: True for an insert; False for an identical retry or a missing destination.

        Raises:
            ValueError: If the source is unrelated, branch IDs repeat, pieces belong elsewhere, an update names a
                key derived from the atomic attack identifier, or a legacy ``labels.operator`` /
                ``labels.operation`` alias is invalid or conflicts with the dedicated value.
            AttackStateConflictError: An expected field or creation identity changed, or a prepared
                conversation ID is already in use.
            SQLAlchemyError: If persistence fails; the complete preparation is rolled back.
        """
        return await self._run_database_operation_async(
            self._execute_add_conversation_branches_to_attack,
            attack_result_id=attack_result_id,
            conversations=conversations,
            message_pieces=message_pieces,
            source_conversation=source_conversation,
            new_attack=new_attack,
            expected_fields=expected_fields,
            update_fields=update_fields,
            request_fingerprint=request_fingerprint,
            replace_conversation_pieces=replace_conversation_pieces,
        )

    async def update_attack_result_conditionally_async(
        self,
        *,
        attack_result_id: str,
        expected_fields: Mapping[str, Any],
        update_fields: Mapping[str, Any],
        conversation_target: ComponentIdentifier | None = None,
        expected_conversation_pieces: Mapping[str, Sequence[MessagePiece]] | None = None,
    ) -> bool:
        """
        Compare and update prepared fields and conversation targets in one transaction.

        Returns:
            True after a successful update.

        Raises:
            AttackStateConflictError: The attack changed or a conversation uses another target.
            ValueError: If an update names a key derived from the atomic attack identifier, or a legacy
                ``labels.operator`` / ``labels.operation`` alias is invalid or conflicts with the dedicated value.
        """
        return await self._run_database_operation_async(
            self._execute_update_attack_result_conditionally,
            attack_result_id=attack_result_id,
            expected_fields=expected_fields,
            update_fields=update_fields,
            conversation_target=conversation_target,
            expected_conversation_pieces=expected_conversation_pieces,
        )

    def promote_attack_conversation(self, *, attack_result_id: str, conversation_id: str) -> bool:
        """
        Use ``promote_attack_conversation_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            bool: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.promote_attack_conversation",
            new_item="MemoryInterface.promote_attack_conversation_async",
            removed_in="1.4.0",
        )
        return self._execute_promote_attack_conversation(
            attack_result_id=attack_result_id, conversation_id=conversation_id
        )

    @legacy_sync_override(lambda: MemoryInterface.promote_attack_conversation)
    async def promote_attack_conversation_async(self, *, attack_result_id: str, conversation_id: str) -> bool:
        """
        Promote an existing related conversation without losing concurrent branch additions.

        Returns:
            bool: False when the attack no longer exists.

        Raises:
            ValueError: If the requested conversation is not part of this attack.
            SQLAlchemyError: If the transaction fails.
        """
        return await self._run_database_operation_async(
            self._execute_promote_attack_conversation,
            attack_result_id=attack_result_id,
            conversation_id=conversation_id,
        )

    def update_attack_result(self, *, conversation_id: str, update_fields: dict[str, Any]) -> bool:
        """
        Use ``update_attack_result_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            bool: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.update_attack_result",
            new_item="MemoryInterface.update_attack_result_async",
            removed_in="1.4.0",
        )
        return self._execute_update_attack_result(conversation_id=conversation_id, update_fields=update_fields)

    @legacy_sync_override(lambda: MemoryInterface.update_attack_result)
    async def update_attack_result_async(self, *, conversation_id: str, update_fields: dict[str, Any]) -> bool:
        """
        Update specific fields of an existing AttackResultEntry identified by conversation_id.

        This method queries for the raw database entry by conversation_id and updates
        the specified fields in place, avoiding the creation of duplicate rows.

        Args:
            conversation_id (str): The conversation ID of the attack result to update.
            update_fields (dict[str, Any]): A dictionary of column names to new values.
                Valid fields include 'adversarial_chat_conversation_ids',
                'pruned_conversation_ids', 'outcome', 'attack_metadata', etc.

        Returns:
            bool: True if the update was successful, False if the entry was not found.

        Raises:
            ValueError: If update_fields is empty, or a legacy ``labels.operator`` /
                ``labels.operation`` alias is invalid or conflicts with the dedicated value.
        """
        return await self._run_database_operation_async(
            self._execute_update_attack_result, conversation_id=conversation_id, update_fields=update_fields
        )

    def update_attack_result_by_id(self, *, attack_result_id: str, update_fields: dict[str, Any]) -> bool:
        """
        Use ``update_attack_result_by_id_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            bool: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.update_attack_result_by_id",
            new_item="MemoryInterface.update_attack_result_by_id_async",
            removed_in="1.4.0",
        )
        return self._execute_update_attack_result_by_id(attack_result_id=attack_result_id, update_fields=update_fields)

    @legacy_sync_override(lambda: MemoryInterface.update_attack_result_by_id)
    async def update_attack_result_by_id_async(self, *, attack_result_id: str, update_fields: dict[str, Any]) -> bool:
        """
        Update specific fields of an existing AttackResultEntry identified by its primary key.

        Args:
            attack_result_id: The UUID primary key of the AttackResultEntry.
            update_fields: Column names to new values.

        Returns:
            True if the update was successful, False if the entry was not found.

        Raises:
            ValueError: If a legacy ``labels.operator`` / ``labels.operation`` alias is invalid
                or conflicts with the dedicated value.
        """
        return await self._run_database_operation_async(
            self._execute_update_attack_result_by_id, attack_result_id=attack_result_id, update_fields=update_fields
        )

    def get_attack_results(
        self,
        *,
        attack_result_ids: Sequence[str] | None = None,
        conversation_id: str | None = None,
        objective: str | None = None,
        objective_pattern: str | None = None,
        objective_sha256: Sequence[str] | None = None,
        outcome: str | None = None,
        attack_classes: Sequence[str] | None = None,
        atomic_attack_eval_hashes: Sequence[str] | None = None,
        converter_classes: Sequence[str] | None = None,
        converter_classes_match: Literal["all", "any"] = "all",
        has_converters: bool | None = None,
        include_scenario_attacks: bool = True,
        labels: Mapping[str, str | Sequence[str]] | None = None,
        operator: str | Sequence[str] | None = None,
        operation: str | Sequence[str] | None = None,
        operation_ids: Sequence[uuid.UUID] | None = None,
        targeted_harm_categories: Sequence[str] | None = None,
        identifier_filters: Sequence[IdentifierFilter] | None = None,
        scenario_result_id: str | None = None,
        result_selection: AttackResultSelection = AttackResultSelection.LATEST_PER_CONVERSATION,
        min_turns: int | None = None,
        max_turns: int | None = None,
        limit: int | None = None,
        after: AttackResultKeysetCursor | None = None,
    ) -> Sequence[AttackResult]:
        """
        Use ``get_attack_results_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Sequence[AttackResult]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_attack_results",
            new_item="MemoryInterface.get_attack_results_async",
            removed_in="1.4.0",
        )
        return self._execute_get_attack_results(
            attack_result_ids=attack_result_ids,
            conversation_id=conversation_id,
            objective=objective,
            objective_pattern=objective_pattern,
            objective_sha256=objective_sha256,
            outcome=outcome,
            attack_classes=attack_classes,
            atomic_attack_eval_hashes=atomic_attack_eval_hashes,
            converter_classes=converter_classes,
            converter_classes_match=converter_classes_match,
            has_converters=has_converters,
            include_scenario_attacks=include_scenario_attacks,
            labels=labels,
            operator=operator,
            operation=operation,
            operation_ids=operation_ids,
            targeted_harm_categories=targeted_harm_categories,
            identifier_filters=identifier_filters,
            scenario_result_id=scenario_result_id,
            result_selection=result_selection,
            min_turns=min_turns,
            max_turns=max_turns,
            limit=limit,
            after=after,
        )

    @legacy_sync_override(lambda: MemoryInterface.get_attack_results)
    async def get_attack_results_async(
        self,
        *,
        attack_result_ids: Sequence[str] | None = None,
        conversation_id: str | None = None,
        objective: str | None = None,
        objective_pattern: str | None = None,
        objective_sha256: Sequence[str] | None = None,
        outcome: str | None = None,
        attack_classes: Sequence[str] | None = None,
        atomic_attack_eval_hashes: Sequence[str] | None = None,
        converter_classes: Sequence[str] | None = None,
        converter_classes_match: Literal["all", "any"] = "all",
        has_converters: bool | None = None,
        include_scenario_attacks: bool = True,
        labels: Mapping[str, str | Sequence[str]] | None = None,
        operator: str | Sequence[str] | None = None,
        operation: str | Sequence[str] | None = None,
        operation_ids: Sequence[uuid.UUID] | None = None,
        targeted_harm_categories: Sequence[str] | None = None,
        identifier_filters: Sequence[IdentifierFilter] | None = None,
        scenario_result_id: str | None = None,
        result_selection: AttackResultSelection = AttackResultSelection.LATEST_PER_CONVERSATION,
        min_turns: int | None = None,
        max_turns: int | None = None,
        limit: int | None = None,
        after: AttackResultKeysetCursor | None = None,
    ) -> Sequence[AttackResult]:
        """
        Retrieve a list of AttackResult objects based on the specified filters.

        Args:
            attack_result_ids (Sequence[str] | None, optional): A list of attack result IDs. Defaults to None.
            conversation_id (str | None, optional): The conversation ID to filter by. Defaults to None.
            objective (str | None, optional): Case-insensitive literal objective substring. Defaults to None.
            objective_pattern (str | None): Full case-insensitive LIKE pattern.
                '%' and '_' are wildcards; '/' escapes the next character.
            objective_sha256 (Sequence[str] | None, optional): A list of objective SHA256 hashes to filter by.
                Defaults to None.
            outcome (str | None, optional): The outcome to filter by (success, failure, undetermined).
                Defaults to None.
            attack_classes (Sequence[str] | None, optional): Filter by exact attack class_name in
                atomic_attack_identifier. Returns attacks matching ANY of the listed class names
                (OR logic, case-sensitive). An empty sequence applies no filter. Defaults to None.
            atomic_attack_eval_hashes (Sequence[str] | None, optional): Filter by behavioral
                equivalence hash on ``atomic_attack_identifier.eval_hash`` (auto-stamped on persistence
                by ``AtomicAttackEvaluationIdentifier``). Returns results matching ANY of the listed
                hashes (OR logic, case-sensitive). Designed for ASR aggregation by technique
                configuration. An empty sequence applies no filter. Defaults to None.
            converter_classes (Sequence[str] | None, optional): Filter by converter class names.
                Combination semantics for multiple entries are controlled by ``converter_classes_match``.
                An empty sequence filters to attacks that used no converters; ``None`` applies no
                filter. To filter by presence/absence of any converter explicitly, use the
                ``has_converters`` parameter instead. Defaults to None.
            converter_classes_match (Literal["all", "any"]): How to combine multiple entries in
                ``converter_classes``. ``"all"`` (default) matches attacks that used every listed
                converter (AND, case-insensitive). ``"any"`` matches attacks that used at least one
                listed converter (OR, case-insensitive). Ignored when ``converter_classes`` has
                fewer than 2 entries or is empty.
            has_converters (bool | None, optional): Filter by converter presence.
                ``True`` returns only attacks that used at least one converter. ``False`` returns
                only attacks that used no converters. ``None`` applies no filter. Defaults to None.
            include_scenario_attacks (bool, optional): Whether to include attacks created as part
                of scenario runs. Defaults to ``True``.
            labels (Mapping[str, str | Sequence[str]] | None, optional): Filter results
                by arbitrary attack labels. The legacy ``operator`` and ``operation`` aliases
                are accepted through PyRIT 1.3 and normalized to dedicated filters. Entries
                are AND-combined across label names; within a
                single entry, a string value is an equality match and a sequence value is
                an OR match over the listed values. An empty sequence applies no filter
                for that label. Defaults to None.
            operator (str | Sequence[str] | None, optional): Filter by dedicated operator values.
            operation (str | Sequence[str] | None, optional): Filter by dedicated operation values.
            operation_ids (Sequence[uuid.UUID] | None, optional): Filter by saved Operation IDs.
                Legacy rows that only carry an operation name never match. Defaults to None.
            targeted_harm_categories (Sequence[str] | None, optional): Filter results by the
                harm categories targeted by the attack (stored on
                ``AttackResultEntry.targeted_harm_categories``, auto-populated from the
                attack's SeedGroup). Returns attacks targeting ANY of the listed categories
                (OR logic, case-insensitive). An empty sequence applies no filter. Defaults
                to None.
            identifier_filters (Sequence[IdentifierFilter] | None, optional):
                A sequence of IdentifierFilter objects that allows filtering by various attack identifier
                JSON properties. Defaults to None.
            scenario_result_id (str | None, optional): Filter to attack results linked to a
                specific scenario via the ``AttackResultEntry.attribution_parent_id`` foreign key.
                Combined with ``outcome=AttackOutcome.ERROR`` this is the replacement for the
                removed per-scenario error_attack_result_ids manifest. Defaults to None.
            result_selection (AttackResultSelection): Return each distinct saved result ID with
                ``ALL_RESULTS``, or the newest matching result per conversation with
                ``LATEST_PER_CONVERSATION``. The default preserves existing callers.
            min_turns (int | None, optional): If set, only return attacks whose
                ``executed_turns`` is greater than or equal to this value. Applied after
                result selection, so the latest-per-conversation mode never resurfaces
                an older duplicate. Defaults to None.
            max_turns (int | None, optional): If set, only return attacks whose
                ``executed_turns`` is less than or equal to this value. Applied after
                result selection, mirroring ``min_turns``. Defaults to None.
            limit (int | None, optional): Maximum number of selected attack results to
                return, ordered by recency. When either ``limit`` or ``after`` is provided,
                selection and pagination happen in the database; only
                ``LATEST_PER_CONVERSATION`` uses a ``NOT EXISTS`` anti-join. Defaults to None.
            after (AttackResultKeysetCursor | None, optional): Keyset (seek) anchor from a
                previous page. When provided, only results ordered strictly after the anchor
                under the recency sort are returned, giving insert/delete-stable pagination
                without a drifting numeric offset. Defaults to None (start at the first page).

        Returns:
            Sequence[AttackResult]: A list of AttackResult objects that match the specified filters.

        Raises:
            ValueError: If ``result_selection`` is not a supported selection mode.
            ValueError: If any label key contains characters outside the allowlist
                ``[A-Za-z0-9_.-]+``.
            ValueError: If ``limit`` or ``after`` is combined with ``attack_result_ids`` or
                ``objective_sha256`` (id-batched lookups do not support SQL pagination).
        """
        return await self._run_database_operation_async(
            self._execute_get_attack_results,
            attack_result_ids=attack_result_ids,
            conversation_id=conversation_id,
            objective=objective,
            objective_pattern=objective_pattern,
            objective_sha256=objective_sha256,
            outcome=outcome,
            attack_classes=attack_classes,
            atomic_attack_eval_hashes=atomic_attack_eval_hashes,
            converter_classes=converter_classes,
            converter_classes_match=converter_classes_match,
            has_converters=has_converters,
            include_scenario_attacks=include_scenario_attacks,
            labels=labels,
            operator=operator,
            operation=operation,
            operation_ids=operation_ids,
            targeted_harm_categories=targeted_harm_categories,
            identifier_filters=identifier_filters,
            scenario_result_id=scenario_result_id,
            result_selection=result_selection,
            min_turns=min_turns,
            max_turns=max_turns,
            limit=limit,
            after=after,
        )

    def get_unique_attack_labels(
        self,
        *,
        operator: Sequence[str] | None = None,
        operation: Sequence[str] | None = None,
        labels: Mapping[str, str | Sequence[str]] | None = None,
    ) -> dict[str, list[str]]:
        """
        Use ``get_unique_attack_labels_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            dict[str, list[str]]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_unique_attack_labels",
            new_item="MemoryInterface.get_unique_attack_labels_async",
            removed_in="1.4.0",
        )
        return self._execute_get_unique_attack_labels(operator=operator, operation=operation, labels=labels)

    @legacy_sync_override(lambda: MemoryInterface.get_unique_attack_labels)
    async def get_unique_attack_labels_async(
        self,
        *,
        operator: Sequence[str] | None = None,
        operation: Sequence[str] | None = None,
        labels: Mapping[str, str | Sequence[str]] | None = None,
    ) -> dict[str, list[str]]:
        """
        Return unique arbitrary labels, optionally narrowed by indexed attribution first.

        Args:
            operator (Sequence[str] | None): Operator values used to narrow rows.
            operation (Sequence[str] | None): Operation values used to narrow rows.
            labels (Mapping[str, str | Sequence[str]] | None): Arbitrary label filters used
                to narrow rows.

        Returns:
            dict[str, list[str]]: Mapping of label keys to sorted lists of
            unique values.
        """
        return await self._run_database_operation_async(
            self._execute_get_unique_attack_labels, operator=operator, operation=operation, labels=labels
        )

    def get_unique_attack_attribution(self) -> dict[str, list[str]]:
        """
        Use ``get_unique_attack_attribution_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            dict[str, list[str]]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_unique_attack_attribution",
            new_item="MemoryInterface.get_unique_attack_attribution_async",
            removed_in="1.4.0",
        )
        return self._execute_get_unique_attack_attribution()

    @legacy_sync_override(lambda: MemoryInterface.get_unique_attack_attribution)
    async def get_unique_attack_attribution_async(self) -> dict[str, list[str]]:
        """Return unique dedicated operator and operation values from indexed columns."""
        return await self._run_database_operation_async(self._execute_get_unique_attack_attribution)

    def add_scenario_results_to_memory(self, *, scenario_results: Sequence[ScenarioResult]) -> None:
        """
        Use ``add_scenario_results_to_memory_async``.

        This synchronous API is deprecated and can block the caller.
        """
        print_deprecation_message(
            old_item="MemoryInterface.add_scenario_results_to_memory",
            new_item="MemoryInterface.add_scenario_results_to_memory_async",
            removed_in="1.4.0",
        )
        return self._execute_add_scenario_results_to_memory(scenario_results=scenario_results)

    @legacy_sync_override(lambda: MemoryInterface.add_scenario_results_to_memory)
    async def add_scenario_results_to_memory_async(self, *, scenario_results: Sequence[ScenarioResult]) -> None:
        """
        Insert a list of scenario results into the memory storage.

        Args:
            scenario_results: Sequence of ScenarioResult objects to store in the database.

        Raises:
            SQLAlchemyError: If a scenario result or identifier graph cannot be persisted.
        """
        return await self._run_database_operation_async(
            self._execute_add_scenario_results_to_memory, scenario_results=scenario_results
        )

    async def add_planned_scenario_result_async(
        self, *, scenario_result: ScenarioResult, seed_groups_by_dataset: Mapping[str, Sequence[AttackSeedGroup]]
    ) -> None:
        """
        Insert a new scenario result together with the seed groups its run planned.

        Resume rebuilds the run from these groups, so later dataset changes don't affect it.

        Args:
            scenario_result (ScenarioResult): The new scenario result.
            seed_groups_by_dataset (Mapping[str, Sequence[AttackSeedGroup]]): The planned population,
                by dataset name, in the order the run was built from.

        Raises:
            SQLAlchemyError: If the result, its identifier graph, or its seed groups cannot be persisted.
        """
        return await self._run_database_operation_async(
            self._execute_add_scenario_results_to_memory,
            scenario_results=[scenario_result],
            planned_seed_groups={scenario_result.id: seed_groups_by_dataset},
        )

    async def complete_pending_scenario_result_async(
        self, *, scenario_result: ScenarioResult, seed_groups_by_dataset: Mapping[str, Sequence[AttackSeedGroup]]
    ) -> None:
        """
        Replace a run saved before dataset preparation with its planned result and planned seed groups.

        Both are stored in one transaction, so a resumable result always has its planned population.

        Args:
            scenario_result (ScenarioResult): The planned result, with the saved run's ID.
            seed_groups_by_dataset (Mapping[str, Sequence[AttackSeedGroup]]): The planned population,
                by dataset name, in the order the run was built from.

        Raises:
            LookupError: If the saved run or its Operation no longer exists.
            SQLAlchemyError: If the result, its identifier graph, or its seed groups cannot be persisted.
        """
        return await self._run_database_operation_async(
            self._execute_complete_pending_scenario_result,
            scenario_result=scenario_result,
            seed_groups_by_dataset=seed_groups_by_dataset,
        )

    async def get_planned_seed_groups_async(self, *, scenario_result_id: str) -> dict[str, list[AttackSeedGroup]]:
        """
        Return the seed groups a scenario run planned, as stored when the run was created.

        Args:
            scenario_result_id (str): The scenario result ID.

        Returns:
            dict[str, list[AttackSeedGroup]]: The planned population by dataset name, in planned
                order. Empty when the run planned no groups or was created before they were stored.
        """
        return await self._run_database_operation_async(
            self._execute_get_planned_seed_groups, scenario_result_id=scenario_result_id
        )

    def update_scenario_run_state(
        self,
        *,
        scenario_result_id: str,
        scenario_run_state: ScenarioRunState,
        error_message: str | None = None,
        error_type: str | None = None,
    ) -> None:
        """
        Use ``update_scenario_run_state_async``.

        This synchronous API is deprecated and can block the caller.
        """
        print_deprecation_message(
            old_item="MemoryInterface.update_scenario_run_state",
            new_item="MemoryInterface.update_scenario_run_state_async",
            removed_in="1.4.0",
        )
        return self._execute_update_scenario_run_state(
            scenario_result_id=scenario_result_id,
            scenario_run_state=scenario_run_state,
            error_message=error_message,
            error_type=error_type,
        )

    @legacy_sync_override(lambda: MemoryInterface.update_scenario_run_state)
    async def update_scenario_run_state_async(
        self,
        *,
        scenario_result_id: str,
        scenario_run_state: ScenarioRunState,
        error_message: str | None = None,
        error_type: str | None = None,
    ) -> None:
        """
        Update the run state of an existing scenario result.

        Performs a targeted UPDATE of only the state/error columns instead of
        rebuilding the entire ``ScenarioResultEntry`` row.

        Args:
            scenario_result_id (str): The ID of the scenario result to update.
            scenario_run_state (ScenarioRunState): The new state for the scenario.
            error_message (str | None): Optional scenario-level error message.
            error_type (str | None): Optional exception class name.

        Raises:
            ValueError: If the scenario result is not found.
        """
        return await self._run_database_operation_async(
            self._execute_update_scenario_run_state,
            scenario_result_id=scenario_result_id,
            scenario_run_state=scenario_run_state,
            error_message=error_message,
            error_type=error_type,
        )

    def update_scenario_run_state_and_metadata_fields(
        self,
        *,
        scenario_result_id: str,
        scenario_run_state: ScenarioRunState,
        metadata_fields: Mapping[str, Any],
        error_message: str | None = None,
        error_type: str | None = None,
    ) -> None:
        """
        Use ``update_scenario_run_state_and_metadata_fields_async``.

        This synchronous API is deprecated and can block the caller.
        """
        print_deprecation_message(
            old_item="MemoryInterface.update_scenario_run_state_and_metadata_fields",
            new_item="MemoryInterface.update_scenario_run_state_and_metadata_fields_async",
            removed_in="1.4.0",
        )
        return self._execute_update_scenario_run_state_and_metadata_fields(
            scenario_result_id=scenario_result_id,
            scenario_run_state=scenario_run_state,
            metadata_fields=metadata_fields,
            error_message=error_message,
            error_type=error_type,
        )

    @legacy_sync_override(lambda: MemoryInterface.update_scenario_run_state_and_metadata_fields)
    async def update_scenario_run_state_and_metadata_fields_async(
        self,
        *,
        scenario_result_id: str,
        scenario_run_state: ScenarioRunState,
        metadata_fields: Mapping[str, Any],
        error_message: str | None = None,
        error_type: str | None = None,
    ) -> None:
        """
        Update run state and merge scenario metadata in one transaction.

        Raises:
            ValueError: If the scenario result is not found.
        """
        return await self._run_database_operation_async(
            self._execute_update_scenario_run_state_and_metadata_fields,
            scenario_result_id=scenario_result_id,
            scenario_run_state=scenario_run_state,
            metadata_fields=metadata_fields,
            error_message=error_message,
            error_type=error_type,
        )

    def try_update_scenario_run_state(
        self,
        *,
        scenario_result_id: str,
        expected_states: Collection[ScenarioRunState],
        scenario_run_state: ScenarioRunState,
        error_message: str | None = None,
        error_type: str | None = None,
        expected_metadata_fields: Mapping[str, str] | None = None,
    ) -> bool:
        """
        Use ``try_update_scenario_run_state_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            bool: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.try_update_scenario_run_state",
            new_item="MemoryInterface.try_update_scenario_run_state_async",
            removed_in="1.4.0",
        )
        return self._execute_try_update_scenario_run_state(
            scenario_result_id=scenario_result_id,
            expected_states=expected_states,
            scenario_run_state=scenario_run_state,
            error_message=error_message,
            error_type=error_type,
            expected_metadata_fields=expected_metadata_fields,
        )

    @legacy_sync_override(lambda: MemoryInterface.try_update_scenario_run_state)
    async def try_update_scenario_run_state_async(
        self,
        *,
        scenario_result_id: str,
        expected_states: Collection[ScenarioRunState],
        scenario_run_state: ScenarioRunState,
        error_message: str | None = None,
        error_type: str | None = None,
        expected_metadata_fields: Mapping[str, str] | None = None,
    ) -> bool:
        """
        Update the run state only when the stored state is one of ``expected_states``.

        The compare and the write are a single UPDATE so a run that reached a terminal state
        on another thread is not overwritten. A read followed by
        ``update_scenario_run_state`` cannot give that guarantee because scenario
        preparation and cancellation run on different threads.

        Args:
            scenario_result_id (str): The ID of the scenario result to update.
            expected_states (Collection[ScenarioRunState]): States the row may currently be in.
            scenario_run_state (ScenarioRunState): The new state for the scenario.
            error_message (str | None): Optional scenario-level error message.
            error_type (str | None): Optional exception class name.
            expected_metadata_fields (Mapping[str, str] | None): Optional metadata fields that must match.

        Returns:
            bool: True if the row was updated, False if it was missing or in another state.

        Raises:
            ValueError: If ``expected_states`` is empty.
        """
        return await self._run_database_operation_async(
            self._execute_try_update_scenario_run_state,
            scenario_result_id=scenario_result_id,
            expected_states=expected_states,
            scenario_run_state=scenario_run_state,
            error_message=error_message,
            error_type=error_type,
            expected_metadata_fields=expected_metadata_fields,
        )

    def update_scenario_metadata(self, *, scenario_result_id: str, metadata: dict[str, Any]) -> None:
        """
        Use ``update_scenario_metadata_async``.

        This synchronous API is deprecated and can block the caller.
        """
        print_deprecation_message(
            old_item="MemoryInterface.update_scenario_metadata",
            new_item="MemoryInterface.update_scenario_metadata_async",
            removed_in="1.4.0",
        )
        return self._execute_update_scenario_metadata(scenario_result_id=scenario_result_id, metadata=metadata)

    @legacy_sync_override(lambda: MemoryInterface.update_scenario_metadata)
    async def update_scenario_metadata_async(self, *, scenario_result_id: str, metadata: dict[str, Any]) -> None:
        """
        Replace the ``scenario_metadata`` JSON blob on an existing scenario result.

        Used by the scenario layer to persist first-run state (e.g.
        an adaptive run's choices) that resume needs to replay. Performs a
        targeted UPDATE so it doesn't clobber other columns.

        Args:
            scenario_result_id (str): The ID of the scenario result to update.
            metadata (dict[str, Any]): The full metadata dict to store. Pass the
                merged dict, not just the new keys — this writes the whole value.

        Raises:
            ValueError: If the scenario result is not found.
        """
        return await self._run_database_operation_async(
            self._execute_update_scenario_metadata, scenario_result_id=scenario_result_id, metadata=metadata
        )

    def update_scenario_metadata_fields(self, *, scenario_result_id: str, fields: Mapping[str, Any]) -> None:
        """
        Use ``update_scenario_metadata_fields_async``.

        This synchronous API is deprecated and can block the caller.
        """
        print_deprecation_message(
            old_item="MemoryInterface.update_scenario_metadata_fields",
            new_item="MemoryInterface.update_scenario_metadata_fields_async",
            removed_in="1.4.0",
        )
        return self._execute_update_scenario_metadata_fields(scenario_result_id=scenario_result_id, fields=fields)

    @legacy_sync_override(lambda: MemoryInterface.update_scenario_metadata_fields)
    async def update_scenario_metadata_fields_async(
        self, *, scenario_result_id: str, fields: Mapping[str, Any]
    ) -> None:
        """
        Merge selected fields into persisted scenario metadata in one transaction.

        Raises:
            ValueError: If the scenario result is not found.
        """
        return await self._run_database_operation_async(
            self._execute_update_scenario_metadata_fields, scenario_result_id=scenario_result_id, fields=fields
        )

    def increment_scenario_number_tries(
        self,
        *,
        scenario_result_id: str,
    ) -> int:
        """
        Use ``increment_scenario_number_tries_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            int: The new number_tries value after incrementing.
        """
        print_deprecation_message(
            old_item="MemoryInterface.increment_scenario_number_tries",
            new_item="MemoryInterface.increment_scenario_number_tries_async",
            removed_in="1.4.0",
        )
        return self._execute_increment_scenario_number_tries(
            scenario_result_id=scenario_result_id,
        )

    @legacy_sync_override(lambda: MemoryInterface.increment_scenario_number_tries)
    async def increment_scenario_number_tries_async(
        self,
        *,
        scenario_result_id: str,
    ) -> int:
        """
        Atomically increment and return the number_tries counter for a scenario result.

        Args:
            scenario_result_id (str): The ID of the scenario result to update.

        Returns:
            int: The new number_tries value after incrementing.

        Raises:
            ValueError: If the scenario result is not found.
        """
        return await self._run_database_operation_async(
            self._execute_increment_scenario_number_tries,
            scenario_result_id=scenario_result_id,
        )

    def get_scenario_result_header(self, *, scenario_result_id: str) -> ScenarioResult | None:
        """
        Use ``get_scenario_result_header_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            ScenarioResult | None: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_scenario_result_header",
            new_item="MemoryInterface.get_scenario_result_header_async",
            removed_in="1.4.0",
        )
        return self._execute_get_scenario_result_header(scenario_result_id=scenario_result_id)

    @legacy_sync_override(lambda: MemoryInterface.get_scenario_result_header)
    async def get_scenario_result_header_async(self, *, scenario_result_id: str) -> ScenarioResult | None:
        """Return one ScenarioResult header without hydrating linked attack results."""
        return await self._run_database_operation_async(
            self._execute_get_scenario_result_header, scenario_result_id=scenario_result_id
        )

    def get_scenario_run_state_page(
        self, *, states: Sequence[ScenarioRunState], after_id: str | None = None, limit: int = 500
    ) -> tuple[list[ScenarioRunStateRecord], bool]:
        """
        Use ``get_scenario_run_state_page_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            tuple[list[ScenarioRunStateRecord], bool]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_scenario_run_state_page",
            new_item="MemoryInterface.get_scenario_run_state_page_async",
            removed_in="1.4.0",
        )
        return self._execute_get_scenario_run_state_page(states=states, after_id=after_id, limit=limit)

    @legacy_sync_override(lambda: MemoryInterface.get_scenario_run_state_page)
    async def get_scenario_run_state_page_async(
        self, *, states: Sequence[ScenarioRunState], after_id: str | None = None, limit: int = 500
    ) -> tuple[list[ScenarioRunStateRecord], bool]:
        """
        Return one bounded ID/state page without hydrating ScenarioResults or AttackResults.

        Returns:
            tuple[list[ScenarioRunStateRecord], bool]: State records and whether another page exists.

        Raises:
            ValueError: If the limit or cursor ID is invalid.
        """
        return await self._run_database_operation_async(
            self._execute_get_scenario_run_state_page, states=states, after_id=after_id, limit=limit
        )

    def get_scenario_run_history_page(
        self,
        *,
        scenario_names: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        labels: Mapping[str, str | Sequence[str]] | None = None,
        operation_ids: Sequence[uuid.UUID] | None = None,
        reference_id: uuid.UUID | None = None,
        cursor: ScenarioHistoryKeysetCursor | None = None,
        limit: int = 100,
        sort_by: Literal["created_at", "activity"] = "created_at",
    ) -> tuple[list[ScenarioHistoryRunRecord], dict[str, ScenarioHistoryAggregate], bool]:
        """
        Use ``get_scenario_run_history_page_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            tuple[list[ScenarioHistoryRunRecord], dict[str, ScenarioHistoryAggregate], bool]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_scenario_run_history_page",
            new_item="MemoryInterface.get_scenario_run_history_page_async",
            removed_in="1.4.0",
        )
        return self._execute_get_scenario_run_history_page(
            scenario_names=scenario_names,
            statuses=statuses,
            labels=labels,
            operation_ids=operation_ids,
            reference_id=reference_id,
            cursor=cursor,
            limit=limit,
            sort_by=sort_by,
        )

    @legacy_sync_override(lambda: MemoryInterface.get_scenario_run_history_page)
    async def get_scenario_run_history_page_async(
        self,
        *,
        scenario_names: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        labels: Mapping[str, str | Sequence[str]] | None = None,
        operation_ids: Sequence[uuid.UUID] | None = None,
        reference_id: uuid.UUID | None = None,
        cursor: ScenarioHistoryKeysetCursor | None = None,
        limit: int = 100,
        sort_by: Literal["created_at", "activity"] = "created_at",
    ) -> tuple[list[ScenarioHistoryRunRecord], dict[str, ScenarioHistoryAggregate], bool]:
        """
        Return one descending scenario-history page and its attempt metrics.

        Only selected ScenarioResult columns and the linked AttackResult columns
        required for aggregate counts are read. Full ORM result objects and their
        relationships are never hydrated, and attempt metrics are reduced to one
        aggregate per history row.

        Returns:
            tuple[list[ScenarioHistoryRunRecord], dict[str, ScenarioHistoryAggregate], bool]:
                Page headers, attempt aggregates keyed by scenario ID, and whether
                another page exists.

        Raises:
            ValueError: If the limit, cursor ID, sort mode, or label keys are invalid.
        """
        return await self._run_database_operation_async(
            self._execute_get_scenario_run_history_page,
            scenario_names=scenario_names,
            statuses=statuses,
            labels=labels,
            operation_ids=operation_ids,
            reference_id=reference_id,
            cursor=cursor,
            limit=limit,
            sort_by=sort_by,
        )

    def get_scenario_history_aggregates(
        self, *, scenario_result_ids: Sequence[str], plan_scenario_ids: Sequence[str] = ()
    ) -> dict[str, ScenarioHistoryAggregate]:
        """
        Use ``get_scenario_history_aggregates_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            dict[str, ScenarioHistoryAggregate]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_scenario_history_aggregates",
            new_item="MemoryInterface.get_scenario_history_aggregates_async",
            removed_in="1.4.0",
        )
        return self._execute_get_scenario_history_aggregates(
            scenario_result_ids=scenario_result_ids, plan_scenario_ids=plan_scenario_ids
        )

    @legacy_sync_override(lambda: MemoryInterface.get_scenario_history_aggregates)
    async def get_scenario_history_aggregates_async(
        self, *, scenario_result_ids: Sequence[str], plan_scenario_ids: Sequence[str] = ()
    ) -> dict[str, ScenarioHistoryAggregate]:
        """
        Return one attempt aggregate per requested scenario run.

        Persisted attempts are grouped into logical work units before being counted, so
        retries and errored re-runs of the same objective collapse into a single unit.
        For every scenario listed in ``plan_scenario_ids`` the persisted run plan resolves
        those units: attempts are matched to their planned atomic group and seed group
        (remapping objective-hash attribution onto the planned seed group ID), and attempts
        that resolve to no planned unit are excluded from the counters. Scenarios outside
        ``plan_scenario_ids`` keep the persisted attribution as the unit identity and count
        every unit, which is the legacy behavior for runs without a usable plan.

        Args:
            scenario_result_ids (Sequence[str]): Scenario run IDs to aggregate.
            plan_scenario_ids (Sequence[str], optional): Subset of ``scenario_result_ids``
                whose persisted run plan should resolve and filter units. Defaults to ().

        Returns:
            dict[str, ScenarioHistoryAggregate]: One aggregate per requested scenario ID.
        """
        return await self._run_database_operation_async(
            self._execute_get_scenario_history_aggregates,
            scenario_result_ids=scenario_result_ids,
            plan_scenario_ids=plan_scenario_ids,
        )

    def get_unique_scenario_labels(self) -> dict[str, list[str]]:
        """
        Use ``get_unique_scenario_labels_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            dict[str, list[str]]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_unique_scenario_labels",
            new_item="MemoryInterface.get_unique_scenario_labels_async",
            removed_in="1.4.0",
        )
        return self._execute_get_unique_scenario_labels()

    @legacy_sync_override(lambda: MemoryInterface.get_unique_scenario_labels)
    async def get_unique_scenario_labels_async(self) -> dict[str, list[str]]:
        """Return all unique label values across scenario results."""
        return await self._run_database_operation_async(self._execute_get_unique_scenario_labels)

    def get_scenario_attack_result_deltas(
        self, *, scenario_result_id: str, cursor: AttackResultKeysetCursor | None = None, limit: int = 100
    ) -> tuple[list[ScenarioAttackResultDelta], bool]:
        """
        Use ``get_scenario_attack_result_deltas_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            tuple[list[ScenarioAttackResultDelta], bool]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_scenario_attack_result_deltas",
            new_item="MemoryInterface.get_scenario_attack_result_deltas_async",
            removed_in="1.4.0",
        )
        return self._execute_get_scenario_attack_result_deltas(
            scenario_result_id=scenario_result_id, cursor=cursor, limit=limit
        )

    @legacy_sync_override(lambda: MemoryInterface.get_scenario_attack_result_deltas)
    async def get_scenario_attack_result_deltas_async(
        self, *, scenario_result_id: str, cursor: AttackResultKeysetCursor | None = None, limit: int = 100
    ) -> tuple[list[ScenarioAttackResultDelta], bool]:
        """
        Return bounded scenario-linked result deltas in ascending keyset order.

        This projection selects only progress fields and the linked objective
        score. It never hydrates ORM relationships, prompt rows, or a full
        ScenarioResult.

        Returns:
            tuple[list[ScenarioAttackResultDelta], bool]: The page and whether more rows exist.

        Raises:
            ValueError: If the limit or cursor identifiers are invalid.
        """
        return await self._run_database_operation_async(
            self._execute_get_scenario_attack_result_deltas,
            scenario_result_id=scenario_result_id,
            cursor=cursor,
            limit=limit,
        )

    async def get_scenario_root_deltas_async(
        self,
        *,
        scenario_result_id: str,
        cursor: AttackResultKeysetCursor | None = None,
        limit: int = 100,
    ) -> tuple[list[ScenarioAttackResultDelta], bool]:
        """
        Page true run-scoped roots without hydrating progress or discovering ancestors in Python.

        Returns:
            tuple[list[ScenarioAttackResultDelta], bool]: Root deltas and whether another page exists.
        """
        return await self._run_database_operation_async(
            self._execute_get_scenario_root_deltas,
            scenario_result_id=scenario_result_id,
            cursor=cursor,
            limit=limit,
        )

    async def get_scenario_recount_summaries_async(
        self,
        *,
        scenario_result_id: str,
        cursor: AttackResultKeysetCursor | None = None,
        limit: int = 500,
    ) -> tuple[list[ScenarioAttemptSeedSummary], bool]:
        """
        Return bounded scenario attempt seed summaries in ascending keyset order for recount.

        This projection selects only the minimal scalar fields needed for execution-unit
        matching and recount metrics. Never loads scores, prompt entries, retry events, or
        large conversation payloads.

        Returns:
            tuple[list[ScenarioAttemptSeedSummary], bool]: The page and whether more rows exist.

        Raises:
            ValueError: If the limit is invalid.
        """
        return await self._run_database_operation_async(
            self._execute_get_scenario_recount_summaries,
            scenario_result_id=scenario_result_id,
            cursor=cursor,
            limit=limit,
        )

    async def get_scenario_attack_result_deltas_by_ids_async(
        self,
        *,
        scenario_result_id: str,
        attack_result_ids: Sequence[str],
    ) -> list[ScenarioAttackResultDelta]:
        """
        Return lightweight scenario-linked result deltas for specific attack results in a single query.

        Ensures child results belonging to other scenarios or non-existent IDs are isolated safely.

        Args:
            scenario_result_id: The ID of the scenario run.
            attack_result_ids: Sequence of attack result IDs to retrieve.

        Returns:
            list[ScenarioAttackResultDelta]: The matched deltas.
        """
        return await self._run_database_operation_async(
            self._execute_get_scenario_attack_result_deltas_by_ids,
            scenario_result_id=scenario_result_id,
            attack_result_ids=attack_result_ids,
        )

    async def get_attack_conversation_page_async(
        self,
        *,
        attack_result_id: str,
        offset: int = 0,
        limit: int = 50,
        conversation_id: str | None = None,
    ) -> AttackConversationPage | None:
        """
        Read one bounded page of stored main and pruned conversation references.

        Returns:
            AttackConversationPage | None: Saved references and ordering revision, or an absent attack.
        """
        return await self._run_database_operation_async(
            self._execute_get_attack_conversation_page,
            attack_result_id=attack_result_id,
            offset=offset,
            limit=limit,
            conversation_id=conversation_id,
        )

    async def get_conversation_message_page_async(
        self,
        *,
        conversation_id: str,
        cursor: MessagePieceKeysetCursor | None = None,
        limit: int = 100,
    ) -> ConversationMessagePage:
        """
        Read canonical saved messages with continuation through every message piece.

        Returns:
            ConversationMessagePage: One bounded piece page grouped into canonical messages.
        """
        return await self._run_database_operation_async(
            self._execute_get_conversation_message_page,
            conversation_id=conversation_id,
            cursor=cursor,
            limit=limit,
        )

    async def get_latest_message_async(self, *, conversation_id: str, role: str) -> Message | None:
        """
        Read every piece of a conversation's latest message from ``role`` without loading earlier turns.

        Returns:
            Message | None: The message, or None when the conversation has no message from ``role``.
        """
        return await self._run_database_operation_async(
            self._execute_get_latest_message, conversation_id=conversation_id, role=role
        )

    def get_scenario_results(
        self,
        *,
        scenario_result_ids: Sequence[str] | None = None,
        scenario_name: str | None = None,
        scenario_name_pattern: str | None = None,
        scenario_version: int | None = None,
        pyrit_version: str | None = None,
        added_after: datetime | None = None,
        added_before: datetime | None = None,
        labels: dict[str, str] | None = None,
        objective_target_endpoint: str | None = None,
        objective_target_endpoint_pattern: str | None = None,
        objective_target_model_name: str | None = None,
        objective_target_model_name_pattern: str | None = None,
        identifier_filters: Sequence[IdentifierFilter] | None = None,
        limit: int | None = None,
    ) -> Sequence[ScenarioResult]:
        """
        Use ``get_scenario_results_async``.

        This synchronous API is deprecated and can block the caller.

        Returns:
            Sequence[ScenarioResult]: The operation result.
        """
        print_deprecation_message(
            old_item="MemoryInterface.get_scenario_results",
            new_item="MemoryInterface.get_scenario_results_async",
            removed_in="1.4.0",
        )
        return self._execute_get_scenario_results(
            scenario_result_ids=scenario_result_ids,
            scenario_name=scenario_name,
            scenario_name_pattern=scenario_name_pattern,
            scenario_version=scenario_version,
            pyrit_version=pyrit_version,
            added_after=added_after,
            added_before=added_before,
            labels=labels,
            objective_target_endpoint=objective_target_endpoint,
            objective_target_endpoint_pattern=objective_target_endpoint_pattern,
            objective_target_model_name=objective_target_model_name,
            objective_target_model_name_pattern=objective_target_model_name_pattern,
            identifier_filters=identifier_filters,
            limit=limit,
        )

    @legacy_sync_override(lambda: MemoryInterface.get_scenario_results)
    async def get_scenario_results_async(
        self,
        *,
        scenario_result_ids: Sequence[str] | None = None,
        scenario_name: str | None = None,
        scenario_name_pattern: str | None = None,
        scenario_version: int | None = None,
        pyrit_version: str | None = None,
        added_after: datetime | None = None,
        added_before: datetime | None = None,
        labels: dict[str, str] | None = None,
        objective_target_endpoint: str | None = None,
        objective_target_endpoint_pattern: str | None = None,
        objective_target_model_name: str | None = None,
        objective_target_model_name_pattern: str | None = None,
        identifier_filters: Sequence[IdentifierFilter] | None = None,
        limit: int | None = None,
    ) -> Sequence[ScenarioResult]:
        """
        Retrieve a list of ScenarioResult objects based on the specified filters.

        Results are always ordered by completion_time descending (most recent first).

        Args:
            scenario_result_ids (Sequence[str] | None, optional): A list of scenario result IDs.
                Defaults to None.
            scenario_name (str | None, optional): Case-insensitive literal scenario name substring.
                No alias normalization is applied.
                Defaults to None.
            scenario_name_pattern (str | None): Full case-insensitive LIKE pattern.
                '%' and '_' are wildcards; '/' escapes the next character.
            scenario_version (int | None, optional): The scenario version to filter by. Defaults to None.
            pyrit_version (str | None, optional): The PyRIT version to filter by. Defaults to None.
            added_after (datetime | None, optional): Filter for scenarios completed after this datetime.
                Defaults to None.
            added_before (datetime | None, optional): Filter for scenarios completed before this datetime.
                Defaults to None.
            labels (dict[str, str] | None, optional): A dictionary of memory labels to filter by.
                Defaults to None.
            objective_target_endpoint (str | None, optional): Filter for scenarios where the
                objective_target_identifier has an endpoint attribute containing this value (case-insensitive).
                Defaults to None.
            objective_target_endpoint_pattern (str | None): Full case-insensitive LIKE pattern.
                '%' and '_' are wildcards; '/' escapes the next character.
            objective_target_model_name (str | None, optional): Filter for scenarios where the
                objective_target_identifier has a model_name attribute containing this value (case-insensitive).
                Defaults to None.
            objective_target_model_name_pattern (str | None): Full case-insensitive LIKE pattern.
                '%' and '_' are wildcards; '/' escapes the next character.
            identifier_filters (Sequence[IdentifierFilter] | None, optional):
                A sequence of IdentifierFilter objects that allows filtering by identifier JSON properties.
                Defaults to None.
            limit (int | None): Maximum number of results to return. Defaults to None (no limit).

        Returns:
            Sequence[ScenarioResult]: A list of ScenarioResult objects that match the specified filters,
                ordered by completion_time descending.
        """
        return await self._run_database_operation_async(
            self._execute_get_scenario_results,
            scenario_result_ids=scenario_result_ids,
            scenario_name=scenario_name,
            scenario_name_pattern=scenario_name_pattern,
            scenario_version=scenario_version,
            pyrit_version=pyrit_version,
            added_after=added_after,
            added_before=added_before,
            labels=labels,
            objective_target_endpoint=objective_target_endpoint,
            objective_target_endpoint_pattern=objective_target_endpoint_pattern,
            objective_target_model_name=objective_target_model_name,
            objective_target_model_name_pattern=objective_target_model_name_pattern,
            identifier_filters=identifier_filters,
            limit=limit,
        )
