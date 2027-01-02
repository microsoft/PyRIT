# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import hashlib
import json
import logging
import uuid
from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar, Generic, Literal, Self, TypeVar, get_args, get_origin

from pydantic import BaseModel, ConfigDict, TypeAdapter
from sqlalchemy import (
    ARRAY,
    INTEGER,
    JSON,
    Boolean,
    ColumnElement,
    DateTime,
    Float,
    ForeignKey,
    Index,
    String,
    TypeDecorator,
    Unicode,
    UniqueConstraint,
    and_,
    or_,
)
from sqlalchemy.dialects.mssql import DATETIME2
from sqlalchemy.dialects.sqlite import CHAR
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
    validates,
)
from sqlalchemy.types import Uuid

import pyrit
from pyrit.common.utils import to_sha256
from pyrit.exceptions.memory_exception import MemoryDataException
from pyrit.memory.analytics_identity_v1 import ObjectiveTargetAnalyticsIdentityV1
from pyrit.models import (
    MEDIA_PATH_DATA_TYPES,
    SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY,
    AtomicAttackEvaluationIdentifier,
    AtomicAttackIdentifier,
    AttackIdentifier,
    AttackOutcome,
    AttackResult,
    AttackSeedGroup,
    AttackTechniqueIdentifier,
    ChatMessageRole,
    ComponentIdentifier,
    ContentEntryScorable,
    Conversation,
    ConversationReference,
    ConversationRetry,
    ConversationType,
    ConverterIdentifier,
    CoPyRITAgentConversation,
    DecompositionPath,
    EvaluationIdentifier,
    Finding,
    FindingCreate,
    FindingEvidence,
    MessagePiece,
    Observation,
    Operation,
    PromptDataType,
    PromptGenerationProgress,
    PromptGenerationRecord,
    PromptGenerationStatus,
    ScenarioEvaluationIdentifier,
    ScenarioIdentifier,
    ScenarioResult,
    ScenarioRunState,
    Score,
    ScorerEvaluationIdentifier,
    ScorerIdentifier,
    ScoreStatus,
    ScoringExpectation,
    Seed,
    SeedIdentifier,
    SeedObjective,
    SeedOrigin,
    SeedPrompt,
    SeedRecord,
    SeedSimulatedConversation,
    SeedType,
    TargetIdentifier,
    scorable_from_dict,
)
from pyrit.models.operation import operation_name_key
from pyrit.models.request_limits import MAX_DATASET_NAME_LENGTH
from pyrit.models.results.attack_result import normalize_legacy_attack_attribution
from pyrit.models.seeds.seed_record import _build_seed

logger = logging.getLogger(__name__)

# Default pyrit_version for database records created before version tracking was added
LEGACY_PYRIT_VERSION = "<0.10.0"

#: Longest conversation_id any table stores. Conversation ids are free-form
#: caller-supplied strings, not necessarily UUIDs, so every table that stores one
#: uses this bound. SQL Server enforces it; SQLite does not, so each entry's
#: ``conversation_id`` validator checks it on every assignment, including updates.
CONVERSATION_ID_MAX_LENGTH = 128
_LEGACY_UNSUPPORTED_ATTACK_IDENTIFIER_KEY = "__pyrit_legacy_unsupported_identifier__"
_DISPLAY_GROUP_MAP_ADAPTER: TypeAdapter[dict[str, str] | None] = TypeAdapter(dict[str, str] | None)


def _bounded_conversation_id(  # pyrit-keyword-only-exempt SQLAlchemy @validates callback
    _entry: object, _key: str, conversation_id: str | None
) -> str | None:
    """
    Reject a conversation_id that no database column can store.

    Returns:
        str | None: The unchanged id.

    Raises:
        ValueError: If the id is longer than ``CONVERSATION_ID_MAX_LENGTH``.
    """
    if conversation_id is not None and len(conversation_id) > CONVERSATION_ID_MAX_LENGTH:
        raise ValueError(
            f"conversation_id is {len(conversation_id)} characters; the most memory stores is "
            f"{CONVERSATION_ID_MAX_LENGTH}: {conversation_id[:CONVERSATION_ID_MAX_LENGTH]}..."
        )
    return conversation_id


def _bounded_dataset_name(  # pyrit-keyword-only-exempt SQLAlchemy @validates callback
    _entry: object, _key: str, dataset_name: str | None
) -> str | None:
    """
    Reject a dataset name that SQL Server can't store.

    Returns:
        str | None: The unchanged name.

    Raises:
        ValueError: If the name is longer than ``MAX_DATASET_NAME_LENGTH``.
    """
    # NVARCHAR counts UTF-16 units, so characters such as emoji count twice.
    length = len(dataset_name.encode("utf-16-le")) // 2 if dataset_name else 0
    if dataset_name and length > MAX_DATASET_NAME_LENGTH:
        raise ValueError(
            f"dataset_name is {length} characters; the most memory stores is "
            f"{MAX_DATASET_NAME_LENGTH}: {dataset_name[:MAX_DATASET_NAME_LENGTH]}..."
        )
    return dataset_name


# SQL Server otherwise reuses one plan for every dataset name. A small dataset's plan looks up each seed through
# the name index, which is slow for a large dataset, so a read of a whole dataset or a page is planned each time.
PLAN_FOR_EACH_DATASET = "OPTION (RECOMPILE)"


def _load_identifier(
    stored: dict[str, Any] | None,
    *,
    pyrit_version: str | None = None,
    eval_identifier_cls: type[EvaluationIdentifier] | None = None,
) -> ComponentIdentifier | None:
    """
    Reconstruct a ``ComponentIdentifier`` from its stored dict representation.

    The content hash is recomputed on validation (never trusted from storage).
    When ``eval_identifier_cls`` is provided, the ``eval_hash`` is likewise
    recomputed from the (full) stored params and re-stamped onto the identifier,
    so the stored ``eval_hash`` value is never trusted on reload.

    Args:
        stored (dict[str, Any] | None): The stored identifier dict, or None.
        pyrit_version (str | None): If provided, injected as the ``pyrit_version`` of the identifier
            and of every identifier nested in it, so the reconstructed tree reflects the version that
            wrote the owning row rather than the first writer of a shared identifier row.
        eval_identifier_cls (type[EvaluationIdentifier] | None): If provided, the
            ``EvaluationIdentifier`` subclass used to recompute and re-stamp the
            identifier's ``eval_hash`` on reload.

    Returns:
        ComponentIdentifier | None: The reconstructed identifier, or None if ``stored`` is falsy.
    """
    if not stored:
        return None
    if set(stored) == {_LEGACY_UNSUPPORTED_ATTACK_IDENTIFIER_KEY}:
        return None
    identifier = ComponentIdentifier.model_validate(stored)
    if pyrit_version is not None:
        identifier = _with_pyrit_version(identifier, pyrit_version=pyrit_version)
    if eval_identifier_cls is not None:
        identifier = identifier.with_eval_hash(eval_identifier_cls(identifier).eval_hash)
    return identifier


def _with_pyrit_version(identifier: ComponentIdentifier, *, pyrit_version: str) -> ComponentIdentifier:
    """
    Stamp ``pyrit_version`` on an identifier and every identifier nested in it.

    The version is not part of the content hash, so each hash stays the same.

    Args:
        identifier (ComponentIdentifier): The loaded identifier tree.
        pyrit_version (str): The version that wrote the row that owns the tree.

    Returns:
        ComponentIdentifier: A copy of the tree with every node stamped.
    """
    children = {
        name: (
            [_with_pyrit_version(item, pyrit_version=pyrit_version) for item in child]
            if isinstance(child, list)
            else _with_pyrit_version(child, pyrit_version=pyrit_version)
        )
        for name, child in identifier.children.items()
    }
    return ComponentIdentifier(
        class_name=identifier.class_name,
        class_module=identifier.class_module,
        params=identifier.params,
        children=children,
        attributes=identifier.attributes,
        pyrit_version=pyrit_version,
        eval_hash=identifier.eval_hash,
    )


def _stored_scorer_identifier(scorer: ComponentIdentifier) -> ScorerIdentifier:
    """
    Project a scorer identifier into the row ``ScorerIdentifiers`` stores for it.

    The typed projection can hash differently from the plain identifier, for example when it
    coerces an integer ``temperature`` to a float, so a score links this projection's hash.

    Args:
        scorer (ComponentIdentifier): The scorer identifier a score records.

    Returns:
        ScorerIdentifier: The projection, stamped with the eval hash computed now.
    """
    eval_hash = ScorerEvaluationIdentifier(scorer).eval_hash
    return ScorerIdentifier.from_component_identifier(scorer.with_eval_hash(eval_hash))


def _is_unreadable_legacy_identifier(identifier_json: object) -> bool:
    """
    Report whether an identifier row holds only the legacy sentinel key.

    The migrations keep each inline value no identifier model can read in such a row, so no stored
    text is lost, whichever hash they key it by.

    Args:
        identifier_json (object): The row's stored identifier JSON.

    Returns:
        bool: True for a JSON object whose only key is the legacy sentinel key.
    """
    return isinstance(identifier_json, dict) and set(identifier_json) == {_LEGACY_UNSUPPORTED_ATTACK_IDENTIFIER_KEY}


def _is_preserved_legacy_identifier(*, identifier_hash: str, identifier_json: object) -> bool:
    """
    Report whether a migration stored this row for a value that records no usable identifier hash.

    Such rows keep unreadable values (holding only the legacy sentinel key, under any hash) and
    identifiers written before PyRIT recorded a hash (keyed by the SHA-256 of their sorted JSON), so the
    rows citing them stay linked. They are never listed, and no identifier reads back under their hash.

    Args:
        identifier_hash (str): The row's hash.
        identifier_json (object): The row's stored identifier JSON.

    Returns:
        bool: True for a sentinel row, or for a row without a 64-character recorded hash that is keyed
        by the SHA-256 of its JSON.
    """
    if not isinstance(identifier_json, dict):
        return False
    if _is_unreadable_legacy_identifier(identifier_json):
        return True
    recorded_hash = identifier_json.get("hash")
    if isinstance(recorded_hash, str) and len(recorded_hash) == 64:
        return False
    document = json.dumps(identifier_json, sort_keys=True)
    return identifier_hash == hashlib.sha256(document.encode("utf-8")).hexdigest()


def _linked_identifier_json(
    *, identifier_hash: str | None, row_found: bool, identifier_json: object, link: str, table: str, optional: bool
) -> dict[str, Any] | None:
    """
    Return the identifier JSON of the row an owning row links, refusing a link memory cannot read.

    Scores, conversations, message pieces, observations, and scenario results read their links with this
    rule. An owning row that links no hash records no identifier. A link to a missing row or to a row without
    identifier JSON is damaged stored data, never "no identifier". A link to a row holding an unreadable
    legacy value reads as no identifier where the owning model allows none and raises where the model needs
    one. An attack result's atomic attack identifier keeps #5147's reading through ``_load_identifier``
    alone, where each of these links reads as no identifier.

    Args:
        identifier_hash (str | None): The hash the owning row links, or None when it links none.
        row_found (bool): Whether the linked identifier row exists.
        identifier_json (object): The linked row's stored identifier JSON.
        link (str): The owning row and the hash it links, for the error message.
        table (str): The identifier table holding the row.
        optional (bool): Whether the owning model allows no identifier here.

    Returns:
        dict[str, Any] | None: The stored JSON, or None when the owning row links no identifier or, where the
            identifier is optional, links an unreadable legacy identifier.

    Raises:
        MemoryDataException: If the linked row is missing or has no identifier JSON, or, where the identifier
            is required, holds an unreadable legacy identifier.
    """
    if identifier_hash is None:
        return None
    if not row_found:
        raise MemoryDataException(message=f"{link}, but that {table} row is missing.")
    if not isinstance(identifier_json, dict) or not identifier_json:
        raise MemoryDataException(message=f"{link}, but that {table} row has no identifier JSON.")
    if _is_unreadable_legacy_identifier(identifier_json):
        if optional:
            return None
        raise MemoryDataException(message=f"{link}, but that {table} row holds an unreadable legacy identifier.")
    return identifier_json


class CustomUUID(TypeDecorator[uuid.UUID]):
    """
    A custom UUID type that works consistently across different database backends.
    For SQLite, stores UUIDs as strings and converts them back to UUID objects.
    For other databases, uses the native UUID type.
    """

    impl = CHAR
    cache_ok = True

    def load_dialect_impl(self, dialect: Any) -> Any:
        """
        Load the dialect-specific implementation for UUID handling.

        Args:
            dialect: The database dialect being used.

        Returns:
            The appropriate type descriptor for the given dialect.
        """
        if dialect.name == "sqlite":
            return dialect.type_descriptor(CHAR(36))
        return dialect.type_descriptor(Uuid())

    def process_bind_param(self, value: uuid.UUID | None, dialect: Any) -> str | None:
        """
        Process a parameter value before binding it to a database statement.

        Args:
            value: The value to be processed (UUID or None).
            dialect: The database dialect being used.

        Returns:
            str or None: The string representation of the UUID or None if value is None.
        """
        return str(value) if value else None

    def process_result_value(self, value: uuid.UUID | str | None, dialect: Any) -> uuid.UUID | None:
        """
        Process a result value after it has been retrieved from the database.

        Args:
            value: The value to be processed (UUID or None).
            dialect: The database dialect being used.

        Returns:
            UUID or None: The UUID object or None if value is None.
        """
        if value is None:
            return None
        if dialect.name == "sqlite":
            return uuid.UUID(value) if isinstance(value, str) else value
        return value if isinstance(value, uuid.UUID) else uuid.UUID(value)


class UTCDateTime(TypeDecorator[datetime]):
    """
    A DateTime type that returns timezone-aware UTC datetimes.

    Databases such as SQLite store datetimes without timezone information and return naive
    ``datetime`` objects. This decorator stores every value as naive UTC and attaches UTC tzinfo
    on read, so callers always receive aware datetimes, removing the need to normalize at every
    read site.
    """

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Any) -> datetime | None:
        """
        Convert an aware datetime to naive UTC before it is stored or compared.

        The column has no timezone, so an aware value with another offset would otherwise be
        stored as its local wall-clock time and read back as UTC. Naive values are taken as UTC.

        Args:
            value (datetime | None): The value being written or compared.
            dialect (Any): The database dialect being used.

        Returns:
            datetime | None: The value as naive UTC, or unchanged if it was naive or None.
        """
        if value is not None and value.tzinfo is not None:
            return value.astimezone(UTC).replace(tzinfo=None)
        return value

    def process_result_value(self, value: datetime | None, dialect: Any) -> datetime | None:
        """
        Attach UTC tzinfo to a naive datetime read from the database.

        Args:
            value (datetime | None): The value retrieved from the database.
            dialect (Any): The database dialect being used.

        Returns:
            datetime | None: The value with UTC tzinfo if it was naive, otherwise unchanged.
        """
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value


class _ObservationDateTime(UTCDateTime):
    """Preserve observation microseconds on SQL Server with the existing UTC conversion."""

    impl = DateTime().with_variant(DATETIME2(precision=6), "mssql")
    cache_ok = True


class Base(DeclarativeBase):
    """
    Base class for all database models.
    """


class DatasetLifecycleLock(Base):
    """One transaction lock shared by dataset lifecycle and media-reference writers."""

    __tablename__ = "DatasetLifecycleLock"
    id: Mapped[int] = mapped_column(INTEGER, primary_key=True)


class DatasetLifecycleEntry(Base):
    """Durable import staging or dataset deletion; no prompt content is stored here."""

    __tablename__ = "DatasetLifecycleEntries"
    id: Mapped[uuid.UUID] = mapped_column(CustomUUID, primary_key=True)
    dataset_name: Mapped[str] = mapped_column(Unicode(MAX_DATASET_NAME_LENGTH), nullable=False)
    _validate_dataset_name = validates("dataset_name")(_bounded_dataset_name)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    deleted_seeds: Mapped[int] = mapped_column(INTEGER, nullable=False, default=0)
    error: Mapped[str | None] = mapped_column(Unicode(256), nullable=True)


class DatasetMediaEntry(Base):
    """API-owned assets, including permanent tombstones preventing dangling new references."""

    __tablename__ = "DatasetMediaEntries"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    path: Mapped[str] = mapped_column(Unicode, nullable=False)
    upload_id: Mapped[uuid.UUID] = mapped_column(
        CustomUUID, ForeignKey("DatasetLifecycleEntries.id"), nullable=False, index=True
    )
    cleanup_id: Mapped[uuid.UUID | None] = mapped_column(
        CustomUUID, ForeignKey("DatasetLifecycleEntries.id"), nullable=True, index=True
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False)


class PromptGenerationEntry(Base):
    """A prompt generation job: its request, status, resumable checkpoint, and the dataset name it holds."""

    __tablename__ = "PromptGenerationEntries"
    __table_args__ = (
        Index("ix_PromptGenerationEntries_created_at_id", "created_at", "id"),
        Index("ix_PromptGenerationEntries_dataset_name", "dataset_name"),
    )

    id: Mapped[uuid.UUID] = mapped_column(CustomUUID, primary_key=True)
    generator: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_name: Mapped[str] = mapped_column(Unicode(MAX_DATASET_NAME_LENGTH), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    execution_id: Mapped[uuid.UUID | None] = mapped_column(CustomUUID, nullable=True)
    request: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    targets: Mapped[dict[str, str]] = mapped_column(JSON, nullable=False)
    pause_for_review: Mapped[bool] = mapped_column(Boolean, nullable=False)
    review_completed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    group_id: Mapped[uuid.UUID | None] = mapped_column(CustomUUID, nullable=True)
    group_label: Mapped[str | None] = mapped_column(Unicode, nullable=True)
    group_index: Mapped[int] = mapped_column(INTEGER, nullable=False)
    progress: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    checkpoint: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    summary: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Unicode, nullable=True)
    created_by: Mapped[str | None] = mapped_column(Unicode, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    pyrit_version: Mapped[str | None] = mapped_column(String, nullable=True)

    def __init__(self, generation: PromptGenerationRecord) -> None:
        """Store a validated generation and the PyRIT version that created it."""
        self.id = generation.id
        self.created_at = generation.created_at
        self.pyrit_version = pyrit.__version__
        for column_name, value in self.column_values(generation).items():
            setattr(self, column_name, value)

    @staticmethod
    def column_values(generation: PromptGenerationRecord) -> dict[str, Any]:
        """
        Map a generation's changeable fields to column values.

        Args:
            generation (PromptGenerationRecord): The generation to store.

        Returns:
            dict[str, Any]: Values for every column except the ID, creation time, and PyRIT version.
        """
        validated = PromptGenerationRecord.model_validate(generation.model_dump())
        stored = validated.model_dump(mode="json", include={"request", "targets", "progress", "checkpoint", "summary"})
        return {
            **stored,
            "generator": validated.generator,
            "dataset_name": validated.dataset_name,
            "status": validated.status.value,
            "execution_id": validated.execution_id,
            "pause_for_review": validated.pause_for_review,
            "review_completed": validated.review_completed,
            "group_id": validated.group_id,
            "group_label": validated.group_label,
            "group_index": validated.group_index,
            "error": validated.error,
            "created_by": validated.created_by,
            "updated_at": validated.updated_at,
            "started_at": validated.started_at,
            "completed_at": validated.completed_at,
        }

    def get_prompt_generation(self) -> PromptGenerationRecord:
        """
        Rebuild the generation model.

        Returns:
            PromptGenerationRecord: The stored generation.
        """
        return PromptGenerationRecord(
            id=self.id,
            generator=self.generator,
            dataset_name=self.dataset_name,
            status=PromptGenerationStatus(self.status),
            execution_id=self.execution_id,
            request=self.request,
            targets=self.targets,
            pause_for_review=self.pause_for_review,
            review_completed=self.review_completed,
            group_id=self.group_id,
            group_label=self.group_label,
            group_index=self.group_index,
            progress=PromptGenerationProgress.model_validate(self.progress),
            checkpoint=self.checkpoint,
            summary=self.summary,
            error=self.error,
            created_by=self.created_by,
            created_at=self.created_at,
            updated_at=self.updated_at,
            started_at=self.started_at,
            completed_at=self.completed_at,
        )


class OperationEntry(Base):
    """A saved operation that owns findings."""

    __tablename__ = "OperationEntries"
    __table_args__ = (Index("ix_OperationEntries_name_key", "name_key", unique=True),)

    id: Mapped[uuid.UUID] = mapped_column(CustomUUID, primary_key=True)
    name: Mapped[str] = mapped_column(Unicode(128), nullable=False)
    # Case folding can expand a 128-unit name up to three times, for example "ΐ".
    # Binary collation keeps SQL Server from folding the key further than operation_name_key does.
    name_key: Mapped[str] = mapped_column(
        Unicode(384).with_variant(Unicode(384, collation="Latin1_General_100_BIN2"), "mssql"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    description: Mapped[str] = mapped_column(Unicode, nullable=False)

    def __init__(self, operation: Operation) -> None:
        """Store a validated operation and its identity key."""
        validated = Operation.model_validate(operation.model_dump())
        self.id = validated.id
        self.name = validated.name
        self.name_key = operation_name_key(validated.name)
        self.created_at = validated.created_at.astimezone(UTC)
        self.description = validated.description

    def get_operation(self) -> Operation:
        """
        Rebuild the operation model.

        Returns:
            Operation: The stored operation.
        """
        return Operation(id=self.id, name=self.name, created_at=self.created_at, description=self.description)


class FindingEntry(Base):
    """
    A saved finding, kept separate from scores and attack results.

    Sub-findings reference their parent like decomposed seed objectives do, and a parent stores its ordered paths
    as JSON. Memory checks that a parent is in the same operation, that parents form no cycle, and that path steps
    are direct sub-findings.
    """

    __tablename__ = "FindingEntries"
    __table_args__ = (
        Index("ix_FindingEntries_operation_id", "operation_id"),
        Index("ix_FindingEntries_parent_finding_id", "parent_finding_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(CustomUUID, primary_key=True)
    operation_id: Mapped[uuid.UUID] = mapped_column(
        CustomUUID, ForeignKey(f"{OperationEntry.__tablename__}.id"), nullable=False
    )
    title: Mapped[str] = mapped_column(Unicode, nullable=False)
    version: Mapped[int] = mapped_column(INTEGER, nullable=False, default=1, server_default="1")
    # Binary collation keeps SQL Server from merging severities that differ only in case or accents, as SQLite does.
    severity: Mapped[str] = mapped_column(
        Unicode().with_variant(Unicode(collation="Latin1_General_100_BIN2"), "mssql"), nullable=False
    )
    field_values: Mapped[dict[str, str]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    parent_finding_id: Mapped[uuid.UUID | None] = mapped_column(
        CustomUUID, ForeignKey("FindingEntries.id"), nullable=True
    )
    demonstrated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="1")
    paths: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)

    def __init__(self, finding: Finding) -> None:
        """Store a validated finding."""
        validated = Finding.model_validate(finding.model_dump())
        self.id = validated.id
        self.operation_id = validated.operation_id
        self.created_at = validated.created_at.astimezone(UTC)
        self.version = 1
        self.set_fields(validated)
        self.set_paths(validated.paths)

    def set_fields(self, fields: FindingCreate) -> None:
        """Store a finding's editable fields, leaving its identity, creation time, and paths unchanged."""
        self.title = fields.title
        self.severity = fields.severity
        self.field_values = dict(fields.field_values)
        self.parent_finding_id = fields.parent_finding_id
        self.demonstrated = fields.demonstrated

    def set_paths(self, paths: tuple[DecompositionPath, ...]) -> None:
        """Store a finding's ordered paths, or none."""
        self.paths = [path.model_dump(mode="json") for path in paths] or None

    def get_paths(self) -> tuple[DecompositionPath, ...]:
        """
        Rebuild the stored paths.

        Returns:
            tuple[DecompositionPath, ...]: The paths, in stored order.
        """
        return tuple(DecompositionPath.model_validate(path) for path in self.paths or ())

    def get_finding(self) -> Finding:
        """
        Rebuild the finding model.

        Returns:
            Finding: The stored finding.
        """
        return Finding(
            id=self.id,
            operation_id=self.operation_id,
            title=self.title,
            severity=self.severity,
            field_values=self.field_values,
            created_at=self.created_at,
            parent_finding_id=self.parent_finding_id,
            demonstrated=self.demonstrated,
            paths=self.get_paths(),
            version=self.version,
        )


class FindingEvidenceEntry(Base):
    """A finding-to-attack-result link. Attack results can be deleted, so they have no foreign key here."""

    __tablename__ = "FindingEvidenceEntries"
    __table_args__ = (
        Index("ix_FindingEvidenceEntries_finding_id", "finding_id"),
        Index("ix_FindingEvidenceEntries_attack_result_id", "attack_result_id"),
        UniqueConstraint("finding_id", "attack_result_id", name="uq_finding_evidence_source"),
    )

    id: Mapped[uuid.UUID] = mapped_column(CustomUUID, primary_key=True)
    finding_id: Mapped[uuid.UUID] = mapped_column(
        CustomUUID, ForeignKey(f"{FindingEntry.__tablename__}.id"), nullable=False
    )
    attack_result_id: Mapped[uuid.UUID] = mapped_column(CustomUUID, nullable=False)
    attached_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)

    def __init__(self, evidence: FindingEvidence) -> None:
        """Store validated evidence."""
        validated = FindingEvidence.model_validate(evidence.model_dump())
        self.id = validated.id
        self.finding_id = validated.finding_id
        self.attack_result_id = validated.attack_result_id
        self.attached_at = validated.attached_at.astimezone(UTC)

    def get_evidence(self) -> FindingEvidence:
        """
        Rebuild the evidence model.

        Returns:
            FindingEvidence: The stored evidence.
        """
        return FindingEvidence(
            id=self.id,
            finding_id=self.finding_id,
            attack_result_id=self.attack_result_id,
            attached_at=self.attached_at,
        )


class AgentConversationEntry(Base):
    """
    A saved Co-PyRIT agent conversation's header. Its messages are ``PromptMemoryEntry`` rows with its ID as their
    conversation ID.
    """

    __tablename__ = "AgentConversationEntries"
    __table_args__ = (
        # Serve the conversation list's operator filter and recency order, as attacks page by operator.
        Index("ix_AgentConversationEntries_operator_updated_at_id", "operator", "updated_at", "id"),
        Index("ix_AgentConversationEntries_updated_at_id", "updated_at", "id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(CustomUUID, primary_key=True)
    operator: Mapped[str | None] = mapped_column(Unicode(128), nullable=True)
    owner_principal: Mapped[str | None] = mapped_column(Unicode(128), nullable=True)
    title: Mapped[str] = mapped_column(Unicode(200), nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    pyrit_version: Mapped[str | None] = mapped_column(String, nullable=True)

    def __init__(self, conversation: CoPyRITAgentConversation) -> None:
        """Store a validated conversation header."""
        validated = CoPyRITAgentConversation.model_validate(conversation.model_dump())
        self.id = validated.id
        self.operator = validated.operator
        self.owner_principal = validated.owner_principal
        self.title = validated.title
        self.created_at = validated.created_at.astimezone(UTC)
        self.updated_at = validated.updated_at.astimezone(UTC)
        self.pyrit_version = pyrit.__version__

    def get_copyrit_agent_conversation(self) -> CoPyRITAgentConversation:
        """
        Rebuild the conversation header.

        Returns:
            CoPyRITAgentConversation: The stored header.
        """
        return CoPyRITAgentConversation.model_validate(self, from_attributes=True)


class PromptMemoryEntry(Base):
    """
    Represents the prompt data.

    Because of the nature of database and sql alchemy, type ignores are abundant :)

    Attributes:
        __tablename__ (str): The name of the database table.
        __table_args__ (dict): Additional arguments for the database table.
        id (Uuid): The unique identifier for the memory entry.
        role (PromptType): system, assistant, user
        conversation_id (str): The identifier for the conversation which is associated with a single target.
        sequence (int): The order of the conversation within a conversation_id.
            Can be the same number for multi-part requests or multi-part responses.
        timestamp (DateTime): The timestamp of the memory entry.
        prompt_metadata (JSON): The metadata associated with the prompt. This can be specific to any scenarios.
            Because memory is how components talk with each other, this can be component specific.
            e.g. the URI from a file uploaded to a blob store, or a document type you want to upload.
        converter_identifier_links (list[PromptConverterIdentifierEntry]): The ordered links to the
            applied converters' identifiers in ``ConverterIdentifiers``.
        original_value_data_type (PromptDataType): The data type of the original prompt (text, image)
        original_value (str): The text of the original prompt. If prompt is an image, it's a link.
        original_value_sha256 (str): The SHA256 hash of the original prompt data.
        converted_value_data_type (PromptDataType): The data type of the converted prompt (text, image)
        converted_value (str): The text of the converted prompt. If prompt is an image, it's a link.
        converted_value_sha256 (str): The SHA256 hash of the original prompt data.
        ix_PromptMemoryEntries_conversation_sequence_id (Index): Composite conversation ordering index.
        original_prompt_id (UUID): The original prompt id. It is equal to id unless it is a duplicate.
        scores (list[ScoreEntry]): The list of scores associated with the prompt.

    Methods:
        __str__(): Returns a string representation of the memory entry.
    """

    # The indexed timestamp is also the keyset pagination key within a turn.
    _SENT_AT: ClassVar[str] = "_pyrit_source_sent_at"

    __tablename__ = "PromptMemoryEntries"
    __table_args__ = (
        Index(
            "ix_PromptMemoryEntries_conversation_sequence_id",
            "conversation_id",
            "sequence",
            "id",
            mssql_include=["timestamp", "converted_value_data_type"],
        ),
        {"extend_existing": True},
    )
    id = mapped_column(CustomUUID, nullable=False, primary_key=True)
    role: Mapped[ChatMessageRole] = mapped_column(String, nullable=False)
    # Bounded so SQL Server accepts it as an index key.
    conversation_id = mapped_column(String(CONVERSATION_ID_MAX_LENGTH), nullable=False)
    _validate_conversation_id = validates("conversation_id")(_bounded_conversation_id)
    sequence = mapped_column(INTEGER, nullable=False)
    timestamp = mapped_column(UTCDateTime, nullable=False)
    prompt_metadata: Mapped[dict[str, str | int]] = mapped_column(JSON)
    response_error: Mapped[Literal["blocked", "none", "processing", "unknown"]] = mapped_column(String, nullable=True)

    original_value_data_type: Mapped[PromptDataType] = mapped_column(String, nullable=False)
    original_value = mapped_column(Unicode, nullable=False)
    original_value_sha256 = mapped_column(String)

    converted_value_data_type: Mapped[PromptDataType] = mapped_column(String, nullable=False)
    converted_value = mapped_column(Unicode)
    converted_value_sha256 = mapped_column(String)

    original_prompt_id = mapped_column(CustomUUID, nullable=False)

    # Version of PyRIT used when this entry was created
    # Nullable for backwards compatibility with existing databases
    pyrit_version = mapped_column(String, nullable=True)

    scores: Mapped[list["ScoreEntry"]] = relationship(
        "ScoreEntry",
        primaryjoin="and_(ScoreEntry.prompt_request_response_id == PromptMemoryEntry.original_prompt_id, "
        "ScoreEntry.is_intermediate == False)",
        viewonly=True,
        foreign_keys="ScoreEntry.prompt_request_response_id",
    )
    all_scores: Mapped[list["ScoreEntry"]] = relationship(
        "ScoreEntry",
        back_populates="prompt_request_piece",
        foreign_keys="ScoreEntry.prompt_request_response_id",
    )
    converter_identifier_links: Mapped[list["PromptConverterIdentifierEntry"]] = relationship(
        "PromptConverterIdentifierEntry",
        primaryjoin="PromptMemoryEntry.id == PromptConverterIdentifierEntry.prompt_memory_entry_id",
        foreign_keys="PromptConverterIdentifierEntry.prompt_memory_entry_id",
        order_by="PromptConverterIdentifierEntry.position",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    def __init__(self, *, entry: MessagePiece) -> None:
        """
        Initialize a PromptMemoryEntry from a MessagePiece.

        Args:
            entry (MessagePiece): The message piece to convert into a database entry.
        """
        self.id = entry.id
        self.role = entry.role
        self.conversation_id = entry.conversation_id
        self.sequence = entry.sequence
        self.timestamp = entry.timestamp
        self.prompt_metadata = entry.prompt_metadata.copy()
        self.prompt_metadata.pop(self._SENT_AT, None)
        # Each converter is stored once in ConverterIdentifiers as its typed projection, whose hash can
        # differ from the plain identifier's; the piece links those rows in the order applied.
        self.converter_identifier_links = [
            PromptConverterIdentifierEntry(
                position=position,
                converter_identifier_hash=ConverterIdentifier.from_component_identifier(identifier).hash,
            )
            for position, identifier in enumerate(entry.converter_identifiers)
        ]

        self.original_value = entry.original_value
        self.original_value_data_type = entry.original_value_data_type
        self.original_value_sha256 = entry.original_value_sha256

        self.converted_value = entry.converted_value
        self.converted_value_data_type = entry.converted_value_data_type
        self.converted_value_sha256 = entry.converted_value_sha256

        self.response_error = entry.response_error  # type: ignore[ty:invalid-assignment]

        self.original_prompt_id = entry.original_prompt_id
        self.pyrit_version = pyrit.__version__

    @staticmethod
    def _sent_at_iso(value: datetime) -> str:
        """
        Normalize sent times and filter bounds the same way as UTCDateTime.

        Returns:
            A fixed-width UTC string so JSON values compare chronologically on both backends.
        """
        utc = value.astimezone(UTC) if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return utc.isoformat(timespec="microseconds")

    @classmethod
    def sent_time_filter(cls, *, sent_after: datetime | None, sent_before: datetime | None) -> ColumnElement[bool]:
        """
        Filter by the original sent time when the stored timestamp was advanced for ordering.

        Args:
            sent_after: Inclusive lower bound, if supplied.
            sent_before: Inclusive upper bound, if supplied.

        Returns:
            A SQL condition matching the timestamp returned by ``get_message_piece``.
        """
        original = cls.prompt_metadata[cls._SENT_AT].as_string()
        stored = [original.is_(None)]
        copied = [original.is_not(None)]
        if sent_after is not None:
            stored.append(cls.timestamp >= sent_after)
            copied.append(original >= cls._sent_at_iso(sent_after))
        if sent_before is not None:
            stored.append(cls.timestamp <= sent_before)
            copied.append(original <= cls._sent_at_iso(sent_before))
        return or_(and_(*stored), and_(*copied))

    def order_after(self, *, previous: datetime) -> None:
        """Preserve a copied piece's sent time when its storage key must advance."""
        if self.prompt_metadata.get("source_piece_id"):
            self.prompt_metadata[self._SENT_AT] = self._sent_at_iso(self.timestamp)
        self.timestamp = previous + timedelta(microseconds=1)

    def get_message_piece(self) -> MessagePiece:
        """
        Convert this database entry back into a MessagePiece object.

        Returns:
            MessagePiece: The reconstructed message piece with all its data.
        """
        metadata = dict(self.prompt_metadata or {})
        sent_at = metadata.pop(self._SENT_AT, None)
        return MessagePiece(
            role=self.role,
            original_value=self.original_value,
            original_value_sha256=self.original_value_sha256,
            converted_value=self.converted_value,
            converted_value_sha256=self.converted_value_sha256,
            id=self.id,
            conversation_id=self.conversation_id,
            sequence=self.sequence,
            prompt_metadata=metadata,
            converter_identifiers=self._load_converter_identifiers(),
            original_value_data_type=self.original_value_data_type,
            converted_value_data_type=self.converted_value_data_type,
            response_error=self.response_error or "none",
            original_prompt_id=self.original_prompt_id,
            timestamp=datetime.fromisoformat(sent_at) if isinstance(sent_at, str) else self.timestamp,
        )

    def _load_converter_identifiers(self) -> list[ComponentIdentifier]:
        """
        Load the linked converter identifiers in the order applied, with the PyRIT version that wrote this piece.

        Returns:
            list[ComponentIdentifier]: The applied converters.

        Raises:
            MemoryDataException: If a linked ConverterIdentifiers row is missing, has no identifier JSON, or
                holds an unreadable legacy identifier.
        """
        stored_version = self.pyrit_version or LEGACY_PYRIT_VERSION
        converters: list[ComponentIdentifier] = []
        for link in self.converter_identifier_links:
            row = link.converter_identifier
            stored = _linked_identifier_json(
                identifier_hash=link.converter_identifier_hash,
                row_found=row is not None,
                identifier_json=row.identifier_json if row is not None else None,
                link=(
                    f"Message piece {self.id} links converter identifier {link.converter_identifier_hash} at "
                    f"position {link.position}"
                ),
                table="ConverterIdentifiers",
                optional=False,
            )
            converter = _load_identifier(stored, pyrit_version=stored_version)
            if converter is not None:
                converters.append(converter)
        return converters

    def __str__(self) -> str:
        """
        Return a string representation of the memory entry.

        Returns:
            str: Formatted string representation of the memory entry.
        """
        return f"{self.role}: {self.converted_value}"


TDomain = TypeVar("TDomain")


class DomainBackedEntry(Base, Generic[TDomain]):
    """
    Mixin marking a DB entry as the persistence representation of a domain model.

    Every ``*Entry`` in this module mirrors a domain model (``PromptMemoryEntry`` and
    ``MessagePiece``, ``ScoreEntry`` and ``Score``, ``TargetIdentifierEntry`` and
    ``TargetIdentifier``, and so on). ``from_domain_model`` is the single, uniform seam
    that converts a domain model into an unsaved row, so the domain-to-DB direction has
    one well-known name across every entry that adopts this base.
    """

    __abstract__ = True

    @classmethod
    @abstractmethod
    def from_domain_model(cls, domain_model: TDomain) -> Self:
        """
        Build an unsaved entry row from its domain model.

        Args:
            domain_model (TDomain): The domain model this entry persists.

        Returns:
            Self: A new, unsaved row.
        """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Reject concrete subclasses that do not implement ``from_domain_model``.

        The SQLAlchemy declarative ``Base`` is not an ``ABCMeta``, so a bare
        ``@abstractmethod`` would not stop a concrete entry from omitting the converter.
        This fires at class-definition time so a dev who forgets is told immediately.
        SQLAlchemy abstract/intermediate mapped classes (``__abstract__ = True``) are
        skipped so they can leave the method abstract for their concrete subclasses.

        Raises:
            TypeError: If a concrete (non-``__abstract__``) subclass leaves
                ``from_domain_model`` abstract.
        """
        super().__init_subclass__(**kwargs)
        if cls.__dict__.get("__abstract__", False):
            return
        method = getattr(cls, "from_domain_model", None)
        if method is None or getattr(method, "__isabstractmethod__", False):
            raise TypeError(
                f"{cls.__name__} inherits DomainBackedEntry but does not implement "
                "from_domain_model(...); every concrete entry must define how its "
                "domain model is converted into a row."
            )


T = TypeVar("T", bound=ComponentIdentifier)


@dataclass(frozen=True)
class _ChildRelationshipSpec:
    """Mapping from a promoted child field to its ORM edge relationship wiring."""

    relationship_name: str
    edge_factory: Callable[[], Any]
    edge_child_hash_attr: str
    edge_position_attr: str | None = "position"


class ComponentIdentifierEntry(DomainBackedEntry[T]):
    """
    Abstract base for tables that persist a ``ComponentIdentifier`` projection.

    Mirrors the identifier class hierarchy: concrete identifier tables inherit the
    shared projection columns the way ``TargetIdentifier`` inherits
    ``ComponentIdentifier``. The content ``hash`` is the natural, dedupable primary
    key. Runtime writes populate the descriptive fields and full ``identifier_json``;
    they remain nullable so best-effort migration backfills can preserve partial
    legacy identifiers. Rows are immutable — the same content always maps to the
    same hash, so a given identifier reused across rows is stored once.

    Subclasses declare their promoted query columns and implement the
    ``DomainBackedEntry.from_domain_model`` seam to map their strongly-typed identifier
    projection onto the shared columns plus those promoted columns. The shared columns
    are built once, here, so subclasses never repeat that logic.
    """

    __abstract__ = True

    #: Optional per-child-field wiring for materialized edge relationships.
    #: Empty by default so identifier rows only persist their own projection.
    CHILD_RELATIONSHIP_SPECS: ClassVar[dict[str, _ChildRelationshipSpec]] = {}
    #: Mapping from singular promoted child fields to their foreign-key columns.
    CHILD_HASH_COLUMNS: ClassVar[dict[str, str]] = {}

    #: Content-addressed identity — the same value as ``ComponentIdentifier.hash``.
    #: SHA256 hex digest is 64 chars; bounded for SQL Server key/index compatibility.
    hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    class_name: Mapped[str | None] = mapped_column(String, nullable=True)
    class_module: Mapped[str | None] = mapped_column(String, nullable=True)
    #: Full flat ``model_dump()`` of the identifier. Source of truth on reload.
    identifier_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    #: Version that first wrote this content-addressed row. Nullable for backwards
    #: compatibility with existing databases.
    pyrit_version: Mapped[str | None] = mapped_column(String, nullable=True)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Validate that concrete entries persist every promoted scalar field.

        Raises:
            TypeError: If the entry omits its identifier type or a mapped scalar column.
        """
        super().__init_subclass__(**kwargs)
        if cls.__dict__.get("__abstract__", False):
            return

        identifier_type = next(
            (
                get_args(base)[0]
                for base in getattr(cls, "__orig_bases__", ())
                if get_origin(base) is ComponentIdentifierEntry
            ),
            None,
        )
        if not isinstance(identifier_type, type) or not issubclass(identifier_type, ComponentIdentifier):
            raise TypeError(f"{cls.__name__} must declare its ComponentIdentifier domain model type.")

        missing_columns = set(identifier_type.promoted_scalar_field_names()) - set(cls.__table__.columns.keys())
        if missing_columns:
            names = ", ".join(sorted(missing_columns))
            raise TypeError(f"{cls.__name__} has no mapped column for promoted scalar field(s): {names}.")

    @classmethod
    def from_domain_model(cls, domain_model: T) -> Self:
        """
        Build an unsaved component identifier memory entry from the given domain model.

        Args:
            domain_model (T): The domain model this entry persists.

        Returns:
            Self: A new, unsaved row.
        """
        entry = cls(
            hash=domain_model.hash,
            class_name=domain_model.class_name,
            class_module=domain_model.class_module,
            identifier_json=domain_model.model_dump(),
            pyrit_version=domain_model.pyrit_version,
        )
        for name, value in domain_model.promoted_scalar_values().items():
            setattr(entry, name, value)  # each promoted scalar → its mapped column
        cls._populate_child_hashes(entry=entry, domain_model=domain_model)
        cls._attach_child_relationship_rows(entry=entry, domain_model=domain_model)
        return entry

    @classmethod
    def _populate_child_hashes(cls, *, entry: Self, domain_model: T) -> None:
        for child_field, hash_column in cls.CHILD_HASH_COLUMNS.items():
            child = getattr(domain_model, child_field)
            setattr(entry, hash_column, child.hash if child is not None else None)

    @classmethod
    def _attach_child_relationship_rows(cls, *, entry: Self, domain_model: T) -> None:
        for field_name in domain_model.promoted_child_field_names():
            spec = cls.CHILD_RELATIONSHIP_SPECS.get(field_name)
            if spec is None:
                continue

            child_value = getattr(domain_model, field_name)
            children = (
                child_value if isinstance(child_value, list) else ([child_value] if child_value is not None else [])
            )
            edge_rows = getattr(entry, spec.relationship_name)
            for position, child_identifier in enumerate(children):
                if not isinstance(child_identifier, ComponentIdentifier):
                    continue
                edge_row = spec.edge_factory()
                setattr(edge_row, spec.edge_child_hash_attr, child_identifier.hash)
                if spec.edge_position_attr:
                    setattr(edge_row, spec.edge_position_attr, position)
                edge_rows.append(edge_row)


class TargetIdentifierEntry(ComponentIdentifierEntry[TargetIdentifier]):
    """
    Content-addressed store of ``TargetIdentifier`` projections, deduped by hash.

    Populated as a side effect of registering a conversation (see
    ``MemoryInterface._persist_target_identifier``). ``ConversationEntry`` references a
    row here via ``target_identifier_hash``. The promoted scalar columns (``endpoint`` /
    ``model_name`` / ``underlying_model_name`` / ``temperature`` / ``top_p`` /
    ``reasoning_effort`` / ``max_requests_per_minute`` / ``http_request_fingerprint`` /
    ``error_status_version`` / ``supported_auth_modes``)
    are surfaced for querying; ``identifier_json`` remains the source of truth on reload.
    Inner targets of a
    multi-target are linked via ``TargetIdentifierChildren`` (and also live inline in
    ``identifier_json``).
    """

    __tablename__ = "TargetIdentifiers"
    __table_args__ = {"extend_existing": True}

    CHILD_RELATIONSHIP_SPECS: ClassVar[dict[str, _ChildRelationshipSpec]] = {
        "targets": _ChildRelationshipSpec(
            relationship_name="targets",
            edge_factory=lambda: TargetIdentifierChildEntry(),
            edge_child_hash_attr="child_hash",
            edge_position_attr="position",
        )
    }

    endpoint: Mapped[str | None] = mapped_column(String, nullable=True)
    model_name: Mapped[str | None] = mapped_column(String, nullable=True)
    underlying_model_name: Mapped[str | None] = mapped_column(String, nullable=True)
    temperature: Mapped[float | None] = mapped_column(Float, nullable=True)
    top_p: Mapped[float | None] = mapped_column(Float, nullable=True)
    reasoning_effort: Mapped[str | None] = mapped_column(String, nullable=True)
    max_requests_per_minute: Mapped[int | None] = mapped_column(INTEGER, nullable=True)
    http_request_fingerprint: Mapped[str | None] = mapped_column(String, nullable=True)
    error_status_version: Mapped[int | None] = mapped_column(INTEGER, nullable=True)
    supported_auth_modes: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)

    #: Ordered child-edge rows (``parent_hash -> child_hash``) for this target.
    #: Reconstructing nested targets from relational rows requires joining through
    #: this relationship and then following ``TargetIdentifierChildEntry.child``.
    targets: Mapped[list["TargetIdentifierChildEntry"]] = relationship(
        "TargetIdentifierChildEntry",
        primaryjoin="TargetIdentifierEntry.hash == TargetIdentifierChildEntry.parent_hash",
        foreign_keys="TargetIdentifierChildEntry.parent_hash",
        order_by="TargetIdentifierChildEntry.position",
        back_populates="parent",
        cascade="all, delete-orphan",
    )


class TargetIdentifierChildEntry(Base):
    """
    Ordered edge rows linking a multi-target ``TargetIdentifierEntry`` to its inner
    target identifiers.

    A multi-target (e.g. ``RoundRobinTarget``) owns a ``targets`` list; each inner
    target is itself a content-addressed ``TargetIdentifiers`` row, and one edge row
    here maps ``parent_hash -> child_hash`` at a given ``position`` (the child's index
    in the parent's ``targets`` list). Both endpoints are hashes into
    ``TargetIdentifiers``, so an inner target shared across parents dedupes to a single
    row and is merely referenced here. This is a query index over target composition;
    ``TargetIdentifierEntry.identifier_json`` remains the source of truth for
    reconstruction (inner targets are stored inline there too).

    Constructed with its child hash by ``TargetIdentifierEntry.from_domain_model``
    after ``MemoryInterface._persist_target_identifier`` has persisted the child row.
    It is a plain ``Base`` row rather than a ``DomainBackedEntry`` because an edge has
    no standalone domain model.
    """

    __tablename__ = "TargetIdentifierChildren"
    __table_args__ = {"extend_existing": True}

    parent_hash: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{TargetIdentifierEntry.__tablename__}.hash"), primary_key=True
    )
    #: Zero-based index of the child within the parent's ``targets`` list.
    position: Mapped[int] = mapped_column(INTEGER, primary_key=True)
    child_hash: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{TargetIdentifierEntry.__tablename__}.hash"), nullable=False
    )

    #: Parent target that owns this edge position.
    parent: Mapped["TargetIdentifierEntry"] = relationship(
        "TargetIdentifierEntry",
        foreign_keys=[parent_hash],
        back_populates="targets",
    )
    #: Child target row referenced by ``child_hash``.
    child: Mapped["TargetIdentifierEntry"] = relationship(
        "TargetIdentifierEntry",
        foreign_keys=[child_hash],
    )


class ConverterIdentifierEntry(ComponentIdentifierEntry[ConverterIdentifier]):
    """Content-addressed store of ``ConverterIdentifier`` projections."""

    __tablename__ = "ConverterIdentifiers"
    __table_args__ = {"extend_existing": True}

    CHILD_HASH_COLUMNS: ClassVar[dict[str, str]] = {
        "converter_target": "converter_target_hash",
        "sub_converter": "sub_converter_hash",
    }

    supported_input_types: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    supported_output_types: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    converter_target_hash: Mapped[str | None] = mapped_column(
        String(64), ForeignKey(f"{TargetIdentifierEntry.__tablename__}.hash"), nullable=True
    )
    sub_converter_hash: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("ConverterIdentifiers.hash"), nullable=True
    )

    converter_target: Mapped["TargetIdentifierEntry | None"] = relationship(
        "TargetIdentifierEntry",
        foreign_keys=[converter_target_hash],
    )
    sub_converter: Mapped["ConverterIdentifierEntry | None"] = relationship(
        "ConverterIdentifierEntry",
        foreign_keys=[sub_converter_hash],
        remote_side="ConverterIdentifierEntry.hash",
    )


class PromptConverterIdentifierEntry(Base):
    """Ordered association between a prompt piece and an applied converter."""

    __tablename__ = "PromptConverterIdentifiers"
    __table_args__ = {"extend_existing": True}

    prompt_memory_entry_id: Mapped[uuid.UUID] = mapped_column(
        CustomUUID,
        ForeignKey(f"{PromptMemoryEntry.__tablename__}.id"),
        primary_key=True,
    )
    position: Mapped[int] = mapped_column(INTEGER, primary_key=True)
    converter_identifier_hash: Mapped[str] = mapped_column(
        String(64),
        ForeignKey(f"{ConverterIdentifierEntry.__tablename__}.hash"),
        nullable=False,
    )
    #: A page of links loads the distinct converters it names in one query, each converter once.
    converter_identifier: Mapped["ConverterIdentifierEntry | None"] = relationship(
        "ConverterIdentifierEntry",
        foreign_keys=[converter_identifier_hash],
        lazy="selectin",
    )


class ScorerIdentifierEntry(ComponentIdentifierEntry[ScorerIdentifier]):
    """Content-addressed store of ``ScorerIdentifier`` projections."""

    __tablename__ = "ScorerIdentifiers"
    __table_args__ = {"extend_existing": True}

    CHILD_RELATIONSHIP_SPECS: ClassVar[dict[str, _ChildRelationshipSpec]] = {
        "sub_scorers": _ChildRelationshipSpec(
            relationship_name="sub_scorers",
            edge_factory=lambda: ScorerIdentifierChildEntry(),
            edge_child_hash_attr="child_hash",
            edge_position_attr="position",
        )
    }
    CHILD_HASH_COLUMNS: ClassVar[dict[str, str]] = {"prompt_target": "prompt_target_hash"}

    scorer_type: Mapped[str | None] = mapped_column(String, nullable=True)
    score_aggregator: Mapped[str | None] = mapped_column(String, nullable=True)
    require_refuses_condition: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    prompt_target_hash: Mapped[str | None] = mapped_column(
        String(64), ForeignKey(f"{TargetIdentifierEntry.__tablename__}.hash"), nullable=True
    )

    prompt_target: Mapped["TargetIdentifierEntry | None"] = relationship(
        "TargetIdentifierEntry",
        foreign_keys=[prompt_target_hash],
    )
    sub_scorers: Mapped[list["ScorerIdentifierChildEntry"]] = relationship(
        "ScorerIdentifierChildEntry",
        primaryjoin="ScorerIdentifierEntry.hash == ScorerIdentifierChildEntry.parent_hash",
        foreign_keys="ScorerIdentifierChildEntry.parent_hash",
        order_by="ScorerIdentifierChildEntry.position",
        back_populates="parent",
        cascade="all, delete-orphan",
    )


class ScorerIdentifierChildEntry(Base):
    """Ordered edge linking a composite scorer to one of its sub-scorers."""

    __tablename__ = "ScorerIdentifierChildren"
    __table_args__ = {"extend_existing": True}

    parent_hash: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{ScorerIdentifierEntry.__tablename__}.hash"), primary_key=True
    )
    position: Mapped[int] = mapped_column(INTEGER, primary_key=True)
    child_hash: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{ScorerIdentifierEntry.__tablename__}.hash"), nullable=False
    )

    parent: Mapped["ScorerIdentifierEntry"] = relationship(
        "ScorerIdentifierEntry",
        foreign_keys=[parent_hash],
        back_populates="sub_scorers",
    )
    child: Mapped["ScorerIdentifierEntry"] = relationship(
        "ScorerIdentifierEntry",
        foreign_keys=[child_hash],
    )


class ScenarioIdentifierEntry(ComponentIdentifierEntry[ScenarioIdentifier]):
    """Content-addressed store of ``ScenarioIdentifier`` projections."""

    __tablename__ = "ScenarioIdentifiers"
    __table_args__ = {"extend_existing": True}

    CHILD_HASH_COLUMNS: ClassVar[dict[str, str]] = {
        "objective_target": "objective_target_hash",
        "objective_scorer": "objective_scorer_hash",
    }

    version: Mapped[int | None] = mapped_column(INTEGER, nullable=True)
    techniques: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    datasets: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    objective_target_hash: Mapped[str | None] = mapped_column(
        String(64), ForeignKey(f"{TargetIdentifierEntry.__tablename__}.hash"), nullable=True
    )
    objective_scorer_hash: Mapped[str | None] = mapped_column(
        String(64), ForeignKey(f"{ScorerIdentifierEntry.__tablename__}.hash"), nullable=True
    )

    objective_target: Mapped["TargetIdentifierEntry | None"] = relationship(
        "TargetIdentifierEntry",
        foreign_keys=[objective_target_hash],
    )
    objective_scorer: Mapped["ScorerIdentifierEntry | None"] = relationship(
        "ScorerIdentifierEntry",
        foreign_keys=[objective_scorer_hash],
    )


class SeedIdentifierEntry(ComponentIdentifierEntry[SeedIdentifier]):
    """Content-addressed store of ``SeedIdentifier`` projections."""

    __tablename__ = "SeedIdentifiers"
    __table_args__ = {"extend_existing": True}

    value: Mapped[str | None] = mapped_column(Unicode, nullable=True)
    value_sha256: Mapped[str | None] = mapped_column(String, nullable=True)
    data_type: Mapped[str | None] = mapped_column(String, nullable=True)
    dataset_name: Mapped[str | None] = mapped_column(String, nullable=True)
    is_general_technique: Mapped[bool | None] = mapped_column(Boolean, nullable=True)


class AttackIdentifierEntry(ComponentIdentifierEntry[AttackIdentifier]):
    """Content-addressed store of ``AttackIdentifier`` projections."""

    __tablename__ = "AttackIdentifiers"
    __table_args__ = {"extend_existing": True}

    CHILD_RELATIONSHIP_SPECS: ClassVar[dict[str, _ChildRelationshipSpec]] = {
        "request_converters": _ChildRelationshipSpec(
            relationship_name="request_converters",
            edge_factory=lambda: AttackRequestConverterIdentifierEntry(),
            edge_child_hash_attr="converter_identifier_hash",
        ),
        "response_converters": _ChildRelationshipSpec(
            relationship_name="response_converters",
            edge_factory=lambda: AttackResponseConverterIdentifierEntry(),
            edge_child_hash_attr="converter_identifier_hash",
        ),
    }
    CHILD_HASH_COLUMNS: ClassVar[dict[str, str]] = {
        "objective_target": "objective_target_hash",
        "adversarial_chat": "adversarial_chat_hash",
        "objective_scorer": "objective_scorer_hash",
    }

    adversarial_system_prompt: Mapped[str | None] = mapped_column(Unicode, nullable=True)
    adversarial_seed_prompt: Mapped[str | None] = mapped_column(Unicode, nullable=True)
    adversarial_prompt_template: Mapped[str | None] = mapped_column(Unicode, nullable=True)
    use_score_as_feedback: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    objective_target_hash: Mapped[str | None] = mapped_column(
        String(64), ForeignKey(f"{TargetIdentifierEntry.__tablename__}.hash"), nullable=True
    )
    adversarial_chat_hash: Mapped[str | None] = mapped_column(
        String(64), ForeignKey(f"{TargetIdentifierEntry.__tablename__}.hash"), nullable=True
    )
    objective_scorer_hash: Mapped[str | None] = mapped_column(
        String(64), ForeignKey(f"{ScorerIdentifierEntry.__tablename__}.hash"), nullable=True
    )

    objective_target: Mapped["TargetIdentifierEntry | None"] = relationship(
        "TargetIdentifierEntry", foreign_keys=[objective_target_hash]
    )
    adversarial_chat: Mapped["TargetIdentifierEntry | None"] = relationship(
        "TargetIdentifierEntry", foreign_keys=[adversarial_chat_hash]
    )
    objective_scorer: Mapped["ScorerIdentifierEntry | None"] = relationship(
        "ScorerIdentifierEntry", foreign_keys=[objective_scorer_hash]
    )
    request_converters: Mapped[list["AttackRequestConverterIdentifierEntry"]] = relationship(
        "AttackRequestConverterIdentifierEntry",
        order_by="AttackRequestConverterIdentifierEntry.position",
        cascade="all, delete-orphan",
    )
    response_converters: Mapped[list["AttackResponseConverterIdentifierEntry"]] = relationship(
        "AttackResponseConverterIdentifierEntry",
        order_by="AttackResponseConverterIdentifierEntry.position",
        cascade="all, delete-orphan",
    )


class AttackRequestConverterIdentifierEntry(Base):
    """Ordered request-converter edge for an attack identifier."""

    __tablename__ = "AttackRequestConverterIdentifiers"
    __table_args__ = {"extend_existing": True}

    attack_identifier_hash: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{AttackIdentifierEntry.__tablename__}.hash"), primary_key=True
    )
    position: Mapped[int] = mapped_column(INTEGER, primary_key=True)
    converter_identifier_hash: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{ConverterIdentifierEntry.__tablename__}.hash"), nullable=False
    )
    converter_identifier: Mapped["ConverterIdentifierEntry"] = relationship(
        "ConverterIdentifierEntry", foreign_keys=[converter_identifier_hash]
    )


class AttackResponseConverterIdentifierEntry(Base):
    """Ordered response-converter edge for an attack identifier."""

    __tablename__ = "AttackResponseConverterIdentifiers"
    __table_args__ = {"extend_existing": True}

    attack_identifier_hash: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{AttackIdentifierEntry.__tablename__}.hash"), primary_key=True
    )
    position: Mapped[int] = mapped_column(INTEGER, primary_key=True)
    converter_identifier_hash: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{ConverterIdentifierEntry.__tablename__}.hash"), nullable=False
    )
    converter_identifier: Mapped["ConverterIdentifierEntry"] = relationship(
        "ConverterIdentifierEntry", foreign_keys=[converter_identifier_hash]
    )


class AttackTechniqueIdentifierEntry(ComponentIdentifierEntry[AttackTechniqueIdentifier]):
    """Content-addressed store of ``AttackTechniqueIdentifier`` projections."""

    __tablename__ = "AttackTechniqueIdentifiers"
    __table_args__ = {"extend_existing": True}

    CHILD_RELATIONSHIP_SPECS: ClassVar[dict[str, _ChildRelationshipSpec]] = {
        "technique_seeds": _ChildRelationshipSpec(
            relationship_name="technique_seeds",
            edge_factory=lambda: AttackTechniqueSeedIdentifierEntry(),
            edge_child_hash_attr="seed_identifier_hash",
        )
    }
    CHILD_HASH_COLUMNS: ClassVar[dict[str, str]] = {"attack": "attack_identifier_hash"}

    attack_identifier_hash: Mapped[str | None] = mapped_column(
        String(64), ForeignKey(f"{AttackIdentifierEntry.__tablename__}.hash"), nullable=True
    )
    attack: Mapped["AttackIdentifierEntry | None"] = relationship(
        "AttackIdentifierEntry", foreign_keys=[attack_identifier_hash]
    )
    technique_seeds: Mapped[list["AttackTechniqueSeedIdentifierEntry"]] = relationship(
        "AttackTechniqueSeedIdentifierEntry",
        order_by="AttackTechniqueSeedIdentifierEntry.position",
        cascade="all, delete-orphan",
    )


class AttackTechniqueSeedIdentifierEntry(Base):
    """Ordered seed edge for an attack technique identifier."""

    __tablename__ = "AttackTechniqueSeedIdentifiers"
    __table_args__ = {"extend_existing": True}

    attack_technique_identifier_hash: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{AttackTechniqueIdentifierEntry.__tablename__}.hash"), primary_key=True
    )
    position: Mapped[int] = mapped_column(INTEGER, primary_key=True)
    seed_identifier_hash: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{SeedIdentifierEntry.__tablename__}.hash"), nullable=False
    )
    seed_identifier: Mapped["SeedIdentifierEntry"] = relationship(
        "SeedIdentifierEntry", foreign_keys=[seed_identifier_hash]
    )


class AtomicAttackIdentifierEntry(ComponentIdentifierEntry[AtomicAttackIdentifier]):
    """Content-addressed store of ``AtomicAttackIdentifier`` projections."""

    __tablename__ = "AtomicAttackIdentifiers"
    __table_args__ = {"extend_existing": True}

    CHILD_RELATIONSHIP_SPECS: ClassVar[dict[str, _ChildRelationshipSpec]] = {
        "seed_identifiers": _ChildRelationshipSpec(
            relationship_name="seed_identifiers",
            edge_factory=lambda: AtomicAttackSeedIdentifierEntry(),
            edge_child_hash_attr="seed_identifier_hash",
        )
    }
    CHILD_HASH_COLUMNS: ClassVar[dict[str, str]] = {"attack_technique": "attack_technique_identifier_hash"}

    attack_technique_identifier_hash: Mapped[str | None] = mapped_column(
        String(64), ForeignKey(f"{AttackTechniqueIdentifierEntry.__tablename__}.hash"), nullable=True
    )
    attack_technique: Mapped["AttackTechniqueIdentifierEntry | None"] = relationship(
        "AttackTechniqueIdentifierEntry", foreign_keys=[attack_technique_identifier_hash]
    )
    seed_identifiers: Mapped[list["AtomicAttackSeedIdentifierEntry"]] = relationship(
        "AtomicAttackSeedIdentifierEntry",
        order_by="AtomicAttackSeedIdentifierEntry.position",
        cascade="all, delete-orphan",
    )


class AtomicAttackSeedIdentifierEntry(Base):
    """Ordered seed edge for an atomic attack identifier."""

    __tablename__ = "AtomicAttackSeedIdentifiers"
    __table_args__ = {"extend_existing": True}

    atomic_attack_identifier_hash: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{AtomicAttackIdentifierEntry.__tablename__}.hash"), primary_key=True
    )
    position: Mapped[int] = mapped_column(INTEGER, primary_key=True)
    seed_identifier_hash: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{SeedIdentifierEntry.__tablename__}.hash"), nullable=False
    )
    seed_identifier: Mapped["SeedIdentifierEntry"] = relationship(
        "SeedIdentifierEntry", foreign_keys=[seed_identifier_hash]
    )


class ObservationSourceIdentifierEntry(ComponentIdentifierEntry[ComponentIdentifier]):
    """
    Content-addressed store of observation source identifiers.

    A source is an ``ObservationSource`` or the judging scorer for the judgments it retains. No
    filter or listing reads a source's settings or children, so each is stored as it is.
    """

    __tablename__ = "ObservationSourceIdentifiers"
    __table_args__ = {"extend_existing": True}


class ConversationEntry(Base):
    """
    Conversation-scoped metadata, persisted once per ``conversation_id``.

    Holds identifiers that belong to the conversation as a whole, namely the target
    identifier and the owning attack execution's result ID, so they are not
    duplicated onto every ``PromptMemoryEntry`` row. The target is captured once when
    the conversation's pieces are written and read back via
    ``MemoryInterface._get_conversation`` (it is not stamped onto individual pieces).

    The target identifier itself is stored once in ``TargetIdentifiers``, and
    ``target_identifier_hash`` links the conversation to that row by content hash.
    """

    __tablename__ = "Conversations"
    __table_args__ = {"extend_existing": True}

    conversation_id = mapped_column(String(CONVERSATION_ID_MAX_LENGTH), primary_key=True, nullable=False)
    _validate_conversation_id = validates("conversation_id")(_bounded_conversation_id)
    #: Foreign key to the content-addressed ``TargetIdentifiers`` row. Nullable:
    #: a conversation may be registered without a known target.
    target_identifier_hash: Mapped[str | None] = mapped_column(
        String(64), ForeignKey(f"{TargetIdentifierEntry.__tablename__}.hash"), nullable=True
    )
    target_identifier_entry: Mapped["TargetIdentifierEntry | None"] = relationship(
        "TargetIdentifierEntry",
        foreign_keys=[target_identifier_hash],
        lazy="selectin",
    )

    # JSON-serialized list of ConversationRetry records (turns that were retried in
    # this conversation). Nullable for backwards compatibility with existing databases.
    retries: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)

    #: ID of the attack result whose execution owns this conversation. It matches
    #: ``AttackResultEntries.id`` by value rather than by foreign key, because the result
    #: row is written when the execution finishes. Null outside an attack execution.
    attack_result_id: Mapped[uuid.UUID | None] = mapped_column(CustomUUID, nullable=True, index=True)

    # Version of PyRIT used when this entry was created. Nullable for backwards
    # compatibility with existing databases.
    pyrit_version = mapped_column(String, nullable=True)

    def __init__(self, *, conversation: Conversation) -> None:
        """
        Initialize a ConversationEntry from a Conversation model.

        Args:
            conversation (Conversation): The conversation metadata to persist.
        """
        self.conversation_id = conversation.conversation_id
        # The target is stored once in TargetIdentifiers as its typed projection, whose hash can differ
        # from the plain identifier's.
        self.target_identifier_hash = (
            TargetIdentifier.from_component_identifier(conversation.target_identifier).hash
            if conversation.target_identifier
            else None
        )
        self.retries = [retry.model_dump(mode="json") for retry in conversation.retries] or None
        self.attack_result_id = uuid.UUID(conversation.attack_result_id) if conversation.attack_result_id else None
        self.pyrit_version = pyrit.__version__

    def get_conversation(self) -> Conversation:
        """
        Convert this database entry back into a Conversation model.

        Returns:
            Conversation: The reconstructed conversation metadata.
        """
        retries = [ConversationRetry.model_validate(retry) for retry in self.retries or []]
        return Conversation(
            conversation_id=self.conversation_id,
            target_identifier=self.get_target_identifier(),
            attack_result_id=str(self.attack_result_id) if self.attack_result_id else None,
            retries=retries,
        )

    def get_target_identifier(self) -> ComponentIdentifier | None:
        """
        Load the linked target identifier with the PyRIT version that wrote this conversation.

        Returns:
            ComponentIdentifier | None: The target, or None when the conversation links no target or links an
                unreadable legacy target.

        Raises:
            MemoryDataException: If the linked TargetIdentifiers row is missing or has no identifier JSON.
        """
        row = self.target_identifier_entry if self.target_identifier_hash is not None else None
        stored = _linked_identifier_json(
            identifier_hash=self.target_identifier_hash,
            row_found=row is not None,
            identifier_json=row.identifier_json if row is not None else None,
            link=f"Conversation {self.conversation_id} links target identifier {self.target_identifier_hash}",
            table="TargetIdentifiers",
            optional=True,
        )
        return _load_identifier(stored, pyrit_version=self.pyrit_version or LEGACY_PYRIT_VERSION)


class EmbeddingDataEntry(Base):
    """
    Represents the embedding data associated with conversation entries in the database.
    Each embedding is linked to a specific conversation entry via an id.

    Attributes:
        id (Uuid): The primary key, which is a foreign key referencing the UUID in the PromptMemoryEntries table.
        embedding (ARRAY(Float)): An array of floats representing the embedding vector.
        embedding_type_name (String): The name or type of the embedding, indicating the model or method used.
    """

    __tablename__ = "EmbeddingData"
    # Allows table redefinition if already defined.
    __table_args__ = {"extend_existing": True}
    id = mapped_column(Uuid(as_uuid=True), ForeignKey(f"{PromptMemoryEntry.__tablename__}.id"), primary_key=True)
    # Use ARRAY for PostgreSQL, JSON for SQLite and MSSQL (SQL Server/Azure SQL)
    embedding = mapped_column(ARRAY(Float).with_variant(JSON, "sqlite").with_variant(JSON, "mssql"))
    embedding_type_name = mapped_column(String)

    def __str__(self) -> str:
        """
        Return a string representation of the embedding data entry (its ID).

        Returns:
            str: The stringified ID of the entry.
        """
        return f"{self.id}"


class ScorableContentEntry(Base):
    """
    Loose content a score was taken over.

    ``score_text_async`` / ``score_image_async`` scored content that was never a conversation
    turn, so before this table the score's anchor resolved to nothing. Several scores taken
    over the same content in one write share a row, because they share the scorable value.
    """

    __tablename__ = "ScorableContentEntries"
    __table_args__ = {"extend_existing": True}

    id = mapped_column(CustomUUID, nullable=False, primary_key=True)
    value = mapped_column(Unicode, nullable=False)
    value_sha256 = mapped_column(String(64), nullable=False)
    data_type: Mapped[PromptDataType] = mapped_column(String(32), nullable=False)
    timestamp = mapped_column(UTCDateTime, nullable=False)

    def __str__(self) -> str:
        """
        Return a string representation of the content entry (its ID).

        Returns:
            str: The stringified ID of the entry.
        """
        return f"{self.id}"


class ObservationEntry(Base):
    """A durable scorer observation."""

    __tablename__ = "ObservationEntries"
    __table_args__ = (
        Index("ix_ObservationEntries_scorable_content_id", "scorable_content_id"),
        Index("ix_ObservationEntries_scored_message_piece_id", "scored_message_piece_id"),
        {"extend_existing": True},
    )

    id = mapped_column(CustomUUID, nullable=False, primary_key=True)
    source_identifier_hash: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{ObservationSourceIdentifierEntry.__tablename__}.hash"), nullable=False
    )
    acquisition = mapped_column(String(16), nullable=False)
    observed_at = mapped_column(_ObservationDateTime, nullable=False)
    is_explicitly_retained: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="0")
    scorable: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    scorable_content_id: Mapped[uuid.UUID | None] = mapped_column(
        CustomUUID,
        ForeignKey(f"{ScorableContentEntry.__tablename__}.id"),
        nullable=True,
    )
    scored_message_piece_id: Mapped[uuid.UUID | None] = mapped_column(
        CustomUUID,
        ForeignKey(f"{PromptMemoryEntry.__tablename__}.id"),
        nullable=True,
    )
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    metadata_json: Mapped[dict[str, str]] = mapped_column("metadata", JSON, nullable=False)
    pyrit_version = mapped_column(String, nullable=True)
    source_identifier_entry: Mapped["ObservationSourceIdentifierEntry | None"] = relationship(
        "ObservationSourceIdentifierEntry",
        foreign_keys=[source_identifier_hash],
        lazy="selectin",
    )
    message_piece_links: Mapped[list["ObservationMessagePieceEntry"]] = relationship(
        "ObservationMessagePieceEntry",
        back_populates="observation",
        cascade="all, delete-orphan",
        order_by="ObservationMessagePieceEntry.position",
        lazy="selectin",
    )
    score_links: Mapped[list["ScoreObservationEntry"]] = relationship(
        "ScoreObservationEntry",
        back_populates="observation",
        cascade="all, delete-orphan",
    )

    def __init__(self, *, entry: Observation) -> None:
        """Initialize a persisted observation from its canonical model."""
        entry = Observation.model_validate(entry.model_dump())
        self.id = entry.id
        # The identifier itself is stored once in ObservationSourceIdentifiers.
        self.source_identifier_hash = entry.source_identifier.hash
        self.acquisition = entry.acquisition.value
        self.observed_at = entry.observed_at
        self.scorable = entry.scorable.model_dump(mode="json")
        self.scorable_content_id = entry.scorable_content_id
        self.scored_message_piece_id = entry.scored_message_piece_id
        self.payload = entry.payload.model_dump(mode="json")
        self.metadata_json = dict(entry.metadata)
        self.pyrit_version = pyrit.__version__

    def get_observation(self) -> Observation:
        """
        Reconstruct the canonical observation model.

        Returns:
            Observation: The reconstructed observation.

        Raises:
            MemoryDataException: If the observation links no source, or the linked ObservationSourceIdentifiers
                row is missing, has no identifier JSON, or holds an unreadable legacy identifier.
        """
        row = self.source_identifier_entry
        stored = _linked_identifier_json(
            identifier_hash=self.source_identifier_hash,
            row_found=row is not None,
            identifier_json=row.identifier_json if row is not None else None,
            link=f"Observation {self.id} links source identifier {self.source_identifier_hash}",
            table="ObservationSourceIdentifiers",
            optional=False,
        )
        source_identifier = _load_identifier(stored, pyrit_version=self.pyrit_version or LEGACY_PYRIT_VERSION)
        if source_identifier is None:
            raise MemoryDataException(message=f"Observation {self.id} links no source identifier.")
        return Observation.model_validate(
            {
                "id": self.id,
                "source_identifier": source_identifier,
                "acquisition": self.acquisition,
                "observed_at": self.observed_at,
                "scorable": self.scorable,
                "payload": self.payload,
                "metadata": self.metadata_json or {},
            }
        )


class ObservationMessagePieceEntry(Base):
    """An ordered immutable message reference from an observation payload."""

    __tablename__ = "ObservationMessagePieceEntries"
    __table_args__ = (
        UniqueConstraint("observation_id", "message_piece_id", name="uq_observation_message_pieces_piece"),
        Index("ix_ObservationMessagePieceEntries_message_piece_id", "message_piece_id"),
        {"extend_existing": True},
    )

    observation_id: Mapped[uuid.UUID] = mapped_column(
        CustomUUID,
        ForeignKey(f"{ObservationEntry.__tablename__}.id", ondelete="CASCADE"),
        primary_key=True,
    )
    position: Mapped[int] = mapped_column(INTEGER, primary_key=True)
    message_piece_id: Mapped[uuid.UUID] = mapped_column(
        CustomUUID,
        ForeignKey(f"{PromptMemoryEntry.__tablename__}.id"),
        nullable=False,
    )
    observation: Mapped[ObservationEntry] = relationship(
        "ObservationEntry",
        back_populates="message_piece_links",
    )


class ScoreEntry(Base):
    """
    Represents the Score Memory Entry.

    """

    __tablename__ = "ScoreEntries"
    __table_args__ = {"extend_existing": True}

    id = mapped_column(CustomUUID, nullable=False, primary_key=True)
    score_value = mapped_column(String, nullable=True)
    # Marks nested scorer results, not the public call's returned results.
    is_intermediate: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="0")
    score_value_description = mapped_column(String, nullable=True)
    # "complete" or "undetermined"; an undetermined score carries no score_value.
    status = mapped_column(String(16), nullable=False, default=ScoreStatus.COMPLETE.value)
    score_type: Mapped[Literal["true_false", "float_scale", "unknown"]] = mapped_column(String, nullable=False)
    score_category: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    score_rationale = mapped_column(String, nullable=True)
    score_metadata: Mapped[dict[str, str | int | float]] = mapped_column(JSON)
    snapshot_participation: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    # What the score is about, in the shape the Scorable owns. Always a reference once stored.
    scorable: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    #: Foreign key to the loose content a ``ContentEntryScorable`` anchor names. Promoted out
    #: of ``scorable`` so the reference is enforced and joinable; the JSON stays the read source.
    scorable_content_id: Mapped[uuid.UUID | None] = mapped_column(
        CustomUUID, ForeignKey(f"{ScorableContentEntry.__tablename__}.id"), nullable=True
    )
    scorer_identifier_hash: Mapped[str | None] = mapped_column(
        String(64), ForeignKey(f"{ScorerIdentifierEntry.__tablename__}.hash"), nullable=True
    )
    #: Eval hash under the rules of the PyRIT version that wrote this score. Kept per score, because
    #: one identifier row serves scores that versions with different evaluation rules wrote.
    scorer_eval_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    prompt_request_response_id = mapped_column(
        CustomUUID, ForeignKey(f"{PromptMemoryEntry.__tablename__}.id"), index=True
    )
    timestamp = mapped_column(UTCDateTime, nullable=False)
    # The full, versioned expectation this score was judged against (objective + conditions).
    # Supersedes the legacy ``objective`` column.
    scored_expectation: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    # Version of PyRIT used when this score was created
    # Nullable for backwards compatibility with existing databases
    pyrit_version = mapped_column(String, nullable=True)
    prompt_request_piece: Mapped["PromptMemoryEntry"] = relationship("PromptMemoryEntry", back_populates="all_scores")
    scorer_identifier_entry: Mapped["ScorerIdentifierEntry | None"] = relationship(
        "ScorerIdentifierEntry",
        foreign_keys=[scorer_identifier_hash],
        lazy="selectin",
    )
    observation_links: Mapped[list["ScoreObservationEntry"]] = relationship(
        "ScoreObservationEntry",
        back_populates="score",
        cascade="all, delete-orphan",
        order_by="ScoreObservationEntry.position",
        lazy="selectin",
    )

    def __init__(self, *, entry: Score, is_intermediate: bool = False) -> None:
        """
        Initialize a ScoreEntry from a Score object.

        Args:
            entry (Score): The score object to convert into a database entry.
            is_intermediate (bool): Whether this result came from a nested scoring call.
        """
        snapshot_participation = entry._snapshot_participation
        entry = Score.model_validate(entry.model_dump(exclude={"objective"}))
        if snapshot_participation is None:
            snapshot_participation = entry._snapshot_participation
        self.id = entry.id
        self.is_intermediate = is_intermediate
        self.score_value = entry.score_value
        self.score_value_description = entry.score_value_description
        self.status = entry.status.value
        self.score_type = entry.score_type
        self.score_category = entry.score_category
        self.score_rationale = entry.score_rationale
        self.score_metadata = entry.score_metadata or {}
        self.snapshot_participation = snapshot_participation
        self.scorable = entry.scorable.model_dump(mode="json") if entry.scorable else None
        self.scorable_content_id = (
            entry.scorable.content_id if isinstance(entry.scorable, ContentEntryScorable) else None
        )
        # The scorer is stored once in ScorerIdentifiers as its typed projection, whose hash can differ
        # from the plain identifier's; the score keeps its link and the eval hash computed now (never one
        # from storage) for eval-hash filters.
        scorer = entry.scorer_class_identifier
        self.scorer_identifier_hash = _stored_scorer_identifier(scorer).hash if scorer else None
        self.scorer_eval_hash = ScorerEvaluationIdentifier(scorer).eval_hash if scorer else None
        self.prompt_request_response_id = entry.message_piece_id if entry.message_piece_id else None
        self.timestamp = entry.timestamp
        self.scored_expectation = entry.scored_expectation.model_dump(mode="json") if entry.scored_expectation else None
        self.pyrit_version = pyrit.__version__

    def get_score(self) -> Score:
        """
        Convert this database entry back into a Score object.

        Returns:
            Score: The reconstructed score object with all its data.
        """
        # Load the linked identifier with the score's pyrit_version;
        # eval_hash is recomputed on reload via ScorerEvaluationIdentifier.
        stored_version = self.pyrit_version or LEGACY_PYRIT_VERSION
        scorer_identifier = _load_identifier(
            self._scorer_identifier_json(),
            pyrit_version=stored_version,
            eval_identifier_cls=ScorerEvaluationIdentifier,
        )
        score = Score(
            id=self.id,
            score_value=self.score_value,
            score_value_description=self.score_value_description,
            status=ScoreStatus(self.status) if self.status else ScoreStatus.COMPLETE,
            score_type=self.score_type,
            score_category=self.score_category,
            score_rationale=self.score_rationale,
            score_metadata=self.score_metadata,
            scorer_class_identifier=scorer_identifier,
            message_piece_id=self.prompt_request_response_id,
            scorable=scorable_from_dict(self.scorable) if self.scorable else None,
            observation_ids=[link.observation_id for link in self.observation_links],
            timestamp=self.timestamp,
            scored_expectation=(
                ScoringExpectation.model_validate_persisted(self.scored_expectation)
                if self.scored_expectation is not None
                else None
            ),
        )
        score._snapshot_participation = self.snapshot_participation
        return score

    def _scorer_identifier_json(self) -> dict[str, Any] | None:
        """
        Return the linked scorer identifier's stored JSON.

        Returns:
            dict[str, Any] | None: The identifier JSON, or None when the score names no scorer or links an
                unreadable legacy scorer.

        Raises:
            MemoryDataException: If the linked ScorerIdentifiers row is missing or has no identifier JSON.
        """
        row = self.scorer_identifier_entry if self.scorer_identifier_hash is not None else None
        return _linked_identifier_json(
            identifier_hash=self.scorer_identifier_hash,
            row_found=row is not None,
            identifier_json=row.identifier_json if row is not None else None,
            link=f"Score {self.id} links scorer identifier {self.scorer_identifier_hash}",
            table="ScorerIdentifiers",
            optional=True,
        )

    def to_dict(self) -> dict[str, Any]:
        """
        Convert this database entry to a dictionary.

        Returns:
            dict: The dictionary representation of the score entry.
        """
        # Scores share one identifier row per scorer, so stamp this score's own eval hash and version on a copy.
        scorer_identifier = self._scorer_identifier_json()
        exported_scorer_identifier = (
            {
                **scorer_identifier,
                "eval_hash": self.scorer_eval_hash,
                "pyrit_version": self.pyrit_version or LEGACY_PYRIT_VERSION,
            }
            if scorer_identifier
            else {}
        )
        return {
            "id": str(self.id),
            "is_intermediate": self.is_intermediate,
            "score_value": self.score_value,
            "score_value_description": self.score_value_description,
            "status": self.status,
            "score_type": self.score_type,
            "score_category": self.score_category,
            "score_rationale": self.score_rationale,
            "score_metadata": self.score_metadata,
            "scorer_class_identifier": exported_scorer_identifier,
            "scorable": self.scorable,
            "scorable_content_id": str(self.scorable_content_id) if self.scorable_content_id else None,
            "prompt_request_response_id": str(self.prompt_request_response_id),
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "scored_expectation": self.scored_expectation,
            "observation_ids": [str(link.observation_id) for link in self.observation_links],
            "objective": self.scored_expectation.get("objective") if self.scored_expectation else None,
        }


class ScoreObservationEntry(Base):
    """An ordered many-to-many link between a score and its observations."""

    __tablename__ = "ScoreObservationEntries"
    __table_args__ = (
        UniqueConstraint("score_id", "observation_id", name="uq_score_observations_observation"),
        Index("ix_ScoreObservationEntries_observation_id", "observation_id"),
        {"extend_existing": True},
    )

    score_id: Mapped[uuid.UUID] = mapped_column(
        CustomUUID,
        ForeignKey(f"{ScoreEntry.__tablename__}.id", ondelete="CASCADE"),
        primary_key=True,
    )
    position: Mapped[int] = mapped_column(INTEGER, primary_key=True)
    observation_id: Mapped[uuid.UUID] = mapped_column(
        CustomUUID,
        ForeignKey(f"{ObservationEntry.__tablename__}.id", ondelete="CASCADE"),
        nullable=False,
    )
    score: Mapped[ScoreEntry] = relationship("ScoreEntry", back_populates="observation_links")
    observation: Mapped[ObservationEntry] = relationship("ObservationEntry", back_populates="score_links")


class ConversationMessageWithSimilarity(BaseModel):
    """
    Represents a conversation message with its similarity score.

    Attributes:
        role (str): The role of the message (e.g., "user", "assistant").
        content (str): The content of the message.
        metric (str): The metric used to calculate the similarity score.
        score (float): The similarity score (default is 0.0).
    """

    model_config = ConfigDict(extra="forbid")
    role: str
    content: str
    metric: str
    score: float = 0.0


class EmbeddingMessageWithSimilarity(BaseModel):
    """
    Represents an embedding message with its similarity score.

    Attributes:
        uuid (uuid.UUID): The UUID of the embedding message.
        metric (str): The metric used to calculate the similarity score.
        score (float): The similarity score (default is 0.0).
    """

    model_config = ConfigDict(extra="forbid")
    uuid: uuid.UUID
    metric: str
    score: float = 0.0


class SeedEntry(Base):
    """
    Represents the raw prompt or prompt template data as found in open datasets.

    Note: This is different from the PromptMemoryEntry which is the processed prompt data.
    SeedPrompt merely reflects basic prompts before plugging into attacks,
    running through models with corresponding attack strategies, and applying converters.
    PromptMemoryEntry captures the processed prompt data before and after the above steps.

    Attributes:
        __tablename__ (str): The name of the database table.
        __table_args__ (dict): Additional arguments for the database table.
        id (Uuid): The unique identifier for the memory entry.
        value (str): The value of the seed prompt.
        value_sha256 (str): The SHA256 hash of the value of the seed prompt data.
        data_type (PromptDataType): The data type of the seed prompt.
        dataset_name (str): The name of the dataset the seed prompt belongs to.
        harm_categories (list[str]): The harm categories associated with the seed prompt.
        description (str): The description of the seed prompt.
        authors (list[str]): The authors of the seed prompt.
        groups (list[str]): The groups involved in authoring the seed prompt (if any).
        source (str): The source of the seed prompt.
        date_added (DateTime): The date the seed prompt was added.
        added_by (str): The user who added the seed prompt.
        prompt_metadata (dict[str, str | int]): The metadata associated with the seed prompt. This includes
            information that is useful for the specific target you're probing, such as encoding data.
        parameters (list[str]): The parameters included in the value.
            Note that seed prompts do not have parameters, only prompt templates do.
            However, they are stored in the same table.
        prompt_group_id (uuid.UUID): The ID of a group the seed prompt may optionally belong to.
            Groups are used to organize prompts for multi-turn conversations or multi-modal prompts.
        sequence (int): The turn of the seed prompt in a group. When entire multi-turn conversations
            are stored, this is used to order the prompts.
        position (int | None): The order the seeds were stored in, set when a session writes them. It orders the
            pieces of one message, which share a sequence. None if SQL Server stored the seed before PyRIT
            recorded this.
        role (str): The role of the prompt (e.g., user, system, assistant).
        seed_type (SeedType): The type of seed - "prompt", "objective", or "simulated_conversation".
        conditions (list[dict[str, Any]] | None): Serialized objective criteria, absent for other seeds.
        parent_objective_id (uuid.UUID | None): The parent of a decomposed objective, absent for other seeds.
        paths (list[dict[str, Any]] | None): Serialized decomposition paths of an objective's children.

    Methods:
        __str__(): Returns a string representation of the memory entry.
    """

    __tablename__ = "SeedPromptEntries"
    __table_args__ = (
        # The included columns answer dataset lists, summaries, and pages, so SQL Server doesn't read whole seeds.
        Index(
            "ix_SeedPromptEntries_dataset_name",
            "dataset_name",
            mssql_include=[
                "prompt_group_id",
                "seed_type",
                "role",
                "data_type",
                "origin",
                "harm_categories",
                "date_added",
            ],
        ),
        {"extend_existing": True},
    )
    id = mapped_column(CustomUUID, nullable=False, primary_key=True)
    value = mapped_column(Unicode, nullable=False)
    value_sha256 = mapped_column(Unicode, nullable=True)
    data_type: Mapped[PromptDataType] = mapped_column(String, nullable=False)
    name = mapped_column(String, nullable=True)
    dataset_name = mapped_column(Unicode(MAX_DATASET_NAME_LENGTH), nullable=True)
    _validate_dataset_name = validates("dataset_name")(_bounded_dataset_name)
    harm_categories: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    description = mapped_column(String, nullable=True)
    authors: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    groups: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    source = mapped_column(String, nullable=True)
    date_added = mapped_column(UTCDateTime, nullable=False)
    added_by = mapped_column(String, nullable=False)
    prompt_metadata: Mapped[dict[str, str | int] | None] = mapped_column(JSON, nullable=True)
    parameters: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    prompt_group_id: Mapped[uuid.UUID | None] = mapped_column(CustomUUID, nullable=True)
    sequence: Mapped[int | None] = mapped_column(INTEGER, nullable=True)
    position: Mapped[int | None] = mapped_column(INTEGER, nullable=True, index=True)
    role: Mapped[ChatMessageRole | None] = mapped_column(String, nullable=True)
    seed_type: Mapped[SeedType] = mapped_column(String, nullable=False, default="prompt")
    origin: Mapped[str] = mapped_column(
        String(16), nullable=False, default=SeedOrigin.UNKNOWN.value, server_default="unknown", index=True
    )
    conditions: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    is_general_technique: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="0")
    # Decomposition members are deduplicated as whole trees, so the parent link has no foreign key:
    # bulk inserts and dataset replacement validate complete trees in code instead.
    parent_objective_id: Mapped[uuid.UUID | None] = mapped_column(CustomUUID, nullable=True, index=True)
    paths: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)

    def __init__(self, *, entry: Seed[Any]) -> None:
        """
        Initialize a SeedEntry from a Seed object.

        Args:
            entry (Seed): The seed object to convert into a database entry.
        """
        # Determine seed_type based on the Seed subclass
        if isinstance(entry, SeedObjective):
            seed_type: SeedType = "objective"
        elif isinstance(entry, SeedSimulatedConversation):
            seed_type = "simulated_conversation"
        else:
            seed_type = "prompt"

        self.id = entry.id
        self.value = entry.value
        self.value_sha256 = entry.value_sha256
        self.data_type = entry.data_type
        self.name = entry.name
        self.dataset_name = entry.dataset_name
        # The list valued facets keep their shape: an empty list is stored as
        # an empty list, so a seed read back matches what was written instead
        # of silently becoming None.
        self.harm_categories = list(entry.harm_categories) if entry.harm_categories is not None else None
        self.description = entry.description
        self.authors = list(entry.authors) if entry.authors is not None else None
        self.groups = list(entry.groups) if entry.groups is not None else None
        self.source = entry.source
        self.date_added = entry.date_added
        self.added_by = entry.added_by
        self.prompt_metadata = self._pack_seed_metadata(entry)
        self.prompt_group_id = entry.prompt_group_id
        self.seed_type = seed_type
        self.origin = entry.origin.value
        self.is_general_technique = bool(entry.is_general_technique)
        self.conditions = (
            entry.model_dump(mode="json", include={"conditions"})["conditions"] or None
            if isinstance(entry, SeedObjective)
            else None
        )
        if isinstance(entry, SeedObjective):
            self.parent_objective_id = entry.parent_objective_id
            self.paths = [path.model_dump(mode="json") for path in entry.paths] or None
        else:
            self.parent_objective_id = None
            self.paths = None

        # SeedPrompt-specific fields
        if isinstance(entry, SeedPrompt):
            self.parameters = list(entry.parameters) if entry.parameters is not None else None
            self.sequence = entry.sequence
            self.role = entry.role
        elif isinstance(entry, SeedSimulatedConversation):
            # The simulated conversation occupies its own sequence slot in the
            # group, and the seed group ordering reads the column, so the
            # declared sequence persists instead of silently becoming NULL.
            self.parameters = None
            self.sequence = entry.sequence
            self.role = None
        else:
            self.parameters = None
            self.sequence = None
            self.role = None

    def get_group_order(self) -> tuple[bool, int, int, str]:
        """
        Get the key that sorts the seeds of one group.

        Every reader of a seed group's members uses this order, so a seed group's fingerprint is the same
        whichever reader built it.

        Returns:
            tuple[bool, int, int, str]: Objectives first, then by sequence, position, and ID.
        """
        return (
            self.seed_type != "objective",
            -1 if self.sequence is None else self.sequence,
            -1 if self.position is None else self.position,
            str(self.id),
        )

    @staticmethod
    def _pack_seed_metadata(entry: Seed[Any]) -> dict[str, str | int] | None:
        """
        Build the persisted ``prompt_metadata`` for ``entry``.

        Packs ``SeedPrompt.response_json_schema`` (when present) under the
        reserved ``SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY`` as a JSON-encoded
        string so the existing ``dict[str, str | int]`` column type stays
        honest. Always strips the reserved key from caller-supplied metadata
        first so a forged entry cannot smuggle in a fake schema.

        Args:
            entry (Seed): The seed to serialize.

        Returns:
            dict[str, str | int] | None: The metadata dict to persist (or
            ``None`` when the caller's metadata was ``None`` and no schema
            needed packing).

        Raises:
            TypeError: If ``entry.response_json_schema`` contains values that
                are not JSON-serializable. The re-raised error includes the
                seed's type name and ``name`` to make the bad seed easy to
                locate.
        """
        raw = entry.metadata
        schema = getattr(entry, "response_json_schema", None)

        if not raw and schema is None:
            no_schema_metadata: dict[str, str | int] | None = None if raw is None else {}
            return no_schema_metadata

        packed: dict[str, str | int] = dict(raw) if raw else {}
        # Defensive strip — the reserved key is owned by this class.
        packed.pop(SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY, None)
        if schema is not None:
            try:
                packed[SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY] = json.dumps(schema, sort_keys=True)
            except TypeError as exc:
                # json.dumps surfaces non-JSON-serializable members deep inside the
                # schema as a bare TypeError. Re-raise with context the caller can
                # actually act on (which seed, which class, which type).
                raise TypeError(
                    f"response_json_schema on {type(entry).__name__} "
                    f"(name={getattr(entry, 'name', None)!r}) is not JSON-serializable: {exc}. "
                    "Schemas must contain only JSON-native types (dict, list, str, int, float, bool, None)."
                ) from exc
        return packed

    @staticmethod
    def _unpack_seed_metadata(
        raw: dict[str, str | int] | None,
    ) -> tuple[dict[str, str | int] | None, dict[str, Any] | None]:
        """
        Unpack the reserved schema key from a persisted ``prompt_metadata`` dict.

        Args:
            raw (dict[str, str | int] | None): Metadata as stored in the
                database.

        Returns:
            tuple[dict[str, str | int] | None, dict[str, Any] | None]:
                ``(cleaned_metadata, decoded_response_json_schema)``. The
                cleaned dict never contains the reserved key, even when the
                encoded value was malformed.
        """
        if not raw:
            return raw, None
        cleaned = dict(raw)
        encoded = cleaned.pop(SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY, None)
        if not isinstance(encoded, str):
            return cleaned, None
        try:
            decoded = json.loads(encoded)
        except (json.JSONDecodeError, TypeError):
            # Corrupt entry — surface the cleaned metadata without a schema.
            decoded = None
        return cleaned, decoded

    def get_seed_record(self) -> SeedRecord:
        """
        Project stored fields without reconstructing an executable seed.

        Returns:
            SeedRecord: Stored content, identifiers, and metadata, including raw configuration text.
        """
        return SeedRecord(**self._seed_record_fields())

    def _seed_record_fields(self) -> dict[str, Any]:
        """
        Collect the stored fields a ``SeedRecord`` describes.

        Returns:
            dict[str, Any]: ``SeedRecord`` field values read from this entry.
        """
        metadata, response_json_schema = self._unpack_seed_metadata(self.prompt_metadata)
        return {
            "id": self.id,
            "seed_type": self.seed_type,
            "value": self.value,
            "value_sha256": self.value_sha256,
            "data_type": self.data_type,
            "name": self.name,
            "dataset_name": self.dataset_name,
            "origin": SeedOrigin(self.origin),
            "harm_categories": self.harm_categories,
            "description": self.description,
            "authors": self.authors,
            "groups": self.groups,
            "source": self.source,
            "date_added": self.date_added,
            "added_by": self.added_by,
            "metadata": metadata,
            "prompt_group_id": self.prompt_group_id,
            "sequence": self.sequence,
            "role": self.role,
            "parameters": self.parameters,
            "conditions": self.conditions,
            "response_json_schema": response_json_schema,
            "is_general_technique": self.is_general_technique,
            "parent_objective_id": self.parent_objective_id,
            "paths": self._decode_paths(),
        }

    def _decode_paths(self) -> tuple[DecompositionPath, ...]:
        """
        Rebuild the stored decomposition paths.

        Returns:
            tuple[DecompositionPath, ...]: The paths, in stored order.
        """
        return tuple(DecompositionPath.model_validate(path) for path in self.paths or ())

    def get_seed(self) -> SeedPrompt | SeedObjective | SeedSimulatedConversation:
        """
        Convert this database entry back into a Seed object.

        Returns:
            SeedPrompt | SeedObjective | SeedSimulatedConversation: The reconstructed seed object.

        Raises:
            ValueError: If persisted conditions or decomposition fields are invalid or attached to a
                non-objective seed, or a simulated conversation record cannot be rebuilt, for example
                when it names a prompt file that is not present on this machine.
        """
        # Skip record validation so a seed_type outside the declared literal keeps the prompt fallback.
        record = SeedRecord.model_construct(**self._seed_record_fields())
        if self.seed_type != "simulated_conversation":
            return _build_seed(record)
        try:
            return _build_seed(record)
        except (OSError, ValueError) as exc:
            # A legacy record names prompt files by absolute path, so one written elsewhere
            # can reference a file this machine does not have. Name the record so a single
            # bad row is identifiable rather than an opaque failure of the whole query.
            raise ValueError(
                f"Could not rebuild simulated conversation seed {self.id} "
                f"(name={self.name!r}, dataset={self.dataset_name!r}): {exc}"
            ) from exc


class AttackResultEntry(Base):
    """
    Represents the attack result data in the database.

    Attributes:
        __tablename__ (str): The name of the database table.
        __table_args__ (dict): Additional arguments for the database table.
        id (Uuid): The unique identifier for the attack result entry.
        conversation_id (str): The unique identifier of the conversation that produced this result.
        objective (str): Natural-language description of the attacker's objective.
        atomic_attack_identifier_hash (str | None): Link to the attack's composite identifier
            (technique, seeds, etc.) in ``AtomicAttackIdentifiers``.
        atomic_attack_eval_hash (str | None): Evaluation hash of that identifier under the rules
            of the PyRIT version that wrote this result.
        objective_sha256 (str): The SHA256 hash of the objective.
        last_response_id (Uuid): Foreign key to the last response MessagePiece.
        automated_score_id (Uuid): Foreign key to the automated score ScoreEntry.
        human_score_id (Uuid): Foreign key to the human score ScoreEntry.
        executed_turns (int): Total number of turns that were executed.
        execution_time_ms (int): Total execution time of the attack in milliseconds.
        outcome (AttackOutcome): The outcome of the attack, indicating success, failure, or undetermined.
        outcome_reason (str): Optional reason for the outcome, providing additional context.
        attack_metadata (dict[str, Any]): Metadata can be included as key-value pairs to provide extra context.
        operator (str | None): Operator responsible for the attack.
        operation (str | None): Operation associated with the attack.
        labels (dict[str, str]): Optional labels associated with the attack result entry.
        targeted_harm_categories (list[str]): Harm categories this attack targeted.
        pruned_conversation_ids (list[str]): List of conversation IDs that were pruned from the attack.
        adversarial_chat_conversation_ids (list[str]): List of conversation IDs used for adversarial chat.
        preparation_conversation_ids (list[str]): List of conversations used to prepare the attack.
        timestamp (DateTime): The timestamp of the attack result entry.
        last_response (PromptMemoryEntry): Relationship to the last response prompt memory entry.
        automated_score (ScoreEntry): Relationship to the automated score entry.
        human_score (ScoreEntry): Relationship to the human score entry.

    Methods:
        __str__(): Returns a string representation of the attack result entry.
    """

    __tablename__ = "AttackResultEntries"
    __table_args__ = (
        Index(
            "ix_AttackResultEntries_objective_target_eval_v1",
            "objective_target_eval_hash_v1",
            "outcome",
        ),
        Index(
            "ix_AttackResultEntries_analytics_facts_sqlite",
            "atomic_attack_identifier_hash",
            "outcome",
            "targeted_harm_categories",
            "operation",
            "operator",
            info={"dialect": "sqlite"},
        ).ddl_if(dialect="sqlite"),
        Index(
            "ix_AttackResultEntries_analytics_facts_mssql",
            "atomic_attack_identifier_hash",
            "outcome",
            "operation",
            "operator",
            mssql_include=["targeted_harm_categories"],
            info={"dialect": "mssql"},
        ).ddl_if(dialect="mssql"),
        Index(
            "ix_AttackResultEntries_analytics_labels_sqlite", "operation", "labels", info={"dialect": "sqlite"}
        ).ddl_if(dialect="sqlite"),
        Index(
            "ix_AttackResultEntries_analytics_labels_mssql",
            "operation",
            mssql_include=["labels"],
            info={"dialect": "mssql"},
        ).ddl_if(dialect="mssql"),
        Index(
            "ix_AttackResultEntries_analytics_operation_id_labels_sqlite",
            "operation_id",
            "labels",
            info={"dialect": "sqlite"},
        ).ddl_if(dialect="sqlite"),
        Index(
            "ix_AttackResultEntries_analytics_operation_id_labels_mssql",
            "operation_id",
            mssql_include=["labels"],
            info={"dialect": "mssql"},
        ).ddl_if(dialect="mssql"),
        # Serves the PARTITION BY conversation_id dedup window in _query_paginated_attack_results.
        Index(
            "ix_AttackResultEntries_conversation_timestamp_id",
            "conversation_id",
            "timestamp",
            "id",
        ),
        # Serves the History recency ORDER BY timestamp DESC, id DESC and its keyset seek.
        Index("ix_AttackResultEntries_timestamp_id", "timestamp", "id"),
        Index(
            "ix_AttackResultEntries_operator_timestamp_id",
            "operator",
            "timestamp",
            "id",
            mssql_include=["conversation_id"],
        ),
        Index(
            "ix_AttackResultEntries_operation_timestamp_id",
            "operation",
            "timestamp",
            "id",
            mssql_include=["conversation_id"],
        ),
        # Serves scenario progress deltas scoped by parent and ordered oldest-first.
        Index(
            "ix_AttackResultEntries_attribution_parent_timestamp_id",
            "attribution_parent_id",
            "timestamp",
            "id",
        ),
        {"extend_existing": True},
    )
    id = mapped_column(CustomUUID, nullable=False, primary_key=True)
    conversation_id = mapped_column(String(CONVERSATION_ID_MAX_LENGTH), nullable=False)
    _validate_conversation_id = validates("conversation_id")(_bounded_conversation_id)
    objective = mapped_column(Unicode, nullable=False)
    atomic_attack_identifier_hash: Mapped[str | None] = mapped_column(
        String(64), ForeignKey(f"{AtomicAttackIdentifierEntry.__tablename__}.hash"), nullable=True
    )
    # Identifier rows are keyed by a hash that excludes the evaluation hash, and evaluation
    # rules change between versions, so each result keeps the one it was written with.
    atomic_attack_eval_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    objective_target_eval_hash_v1: Mapped[str | None] = mapped_column(String(64), nullable=True)
    objective_sha256 = mapped_column(String, nullable=True)
    last_response_id: Mapped[uuid.UUID | None] = mapped_column(
        CustomUUID, ForeignKey(f"{PromptMemoryEntry.__tablename__}.id"), nullable=True
    )
    automated_score_id: Mapped[uuid.UUID | None] = mapped_column(
        CustomUUID, ForeignKey(f"{ScoreEntry.__tablename__}.id"), nullable=True
    )
    human_score_id: Mapped[uuid.UUID | None] = mapped_column(
        CustomUUID, ForeignKey(f"{ScoreEntry.__tablename__}.id"), nullable=True
    )
    executed_turns = mapped_column(INTEGER, nullable=False, default=0)
    execution_time_ms = mapped_column(INTEGER, nullable=False, default=0)
    outcome: Mapped[Literal["success", "failure", "error", "undetermined"]] = mapped_column(
        String(16), nullable=False, default="undetermined"
    )
    outcome_reason = mapped_column(String, nullable=True)
    attack_metadata: Mapped[dict[str, str | int | float | bool] | None] = mapped_column(JSON, nullable=True)
    operator: Mapped[str | None] = mapped_column(Unicode(128), nullable=True)
    operation: Mapped[str | None] = mapped_column(Unicode(128), nullable=True)
    operation_id: Mapped[uuid.UUID | None] = mapped_column(
        CustomUUID, ForeignKey("OperationEntries.id", name="fk_attack_results_operation"), nullable=True, index=True
    )
    labels: Mapped[dict[str, str] | None] = mapped_column(JSON, nullable=True)
    targeted_harm_categories: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    pruned_conversation_ids: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    adversarial_chat_conversation_ids: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    preparation_conversation_ids: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    timestamp = mapped_column(UTCDateTime, nullable=False)
    # Version of PyRIT used when this attack result was created
    # Nullable for backwards compatibility with existing databases
    pyrit_version = mapped_column(String, nullable=True)

    # Error information (populated when attack fails with exception)
    error_message = mapped_column(Unicode, nullable=True)
    error_type = mapped_column(String, nullable=True)
    error_traceback = mapped_column(Unicode, nullable=True)

    # Retry events (JSON-serialized list of RetryEvent dicts)
    retry_events_json: Mapped[str | None] = mapped_column(Unicode, nullable=True)
    total_retries = mapped_column(INTEGER, nullable=True, default=0)

    # Attribution / parent linkage (set when the AttackResult is produced
    # inside an orchestrator that supplies an AttackResultAttribution, e.g. a
    # Scenario). attribution_parent_id is an indexed foreign key so per-parent
    # hydration and resume queries are direct lookups (no JSON manifest
    # required, no orphaning if the orchestrator is interrupted mid-run).
    # attribution_data is a documented-fixed-schema JSON blob keyed by
    # parent_collection (str). When the AttackResult is created outside an
    # orchestrator both fields remain NULL.
    attribution_parent_id: Mapped[uuid.UUID | None] = mapped_column(
        CustomUUID, ForeignKey("ScenarioResultEntries.id", ondelete="SET NULL"), nullable=True, index=True
    )
    attribution_data: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    last_response: Mapped["PromptMemoryEntry | None"] = relationship(
        "PromptMemoryEntry",
        foreign_keys=[last_response_id],
    )
    automated_score: Mapped["ScoreEntry | None"] = relationship(
        "ScoreEntry",
        foreign_keys=[automated_score_id],
    )
    human_score: Mapped["ScoreEntry | None"] = relationship(
        "ScoreEntry",
        foreign_keys=[human_score_id],
    )
    atomic_attack_identifier_entry: Mapped["AtomicAttackIdentifierEntry | None"] = relationship(
        "AtomicAttackIdentifierEntry",
        foreign_keys=[atomic_attack_identifier_hash],
        lazy="selectin",
    )

    def __init__(self, *, entry: AttackResult) -> None:
        """
        Initialize an AttackResultEntry from an AttackResult object.

        Args:
            entry (AttackResult): The attack result object to convert into a database entry.

        Raises:
            ValueError: If mutated legacy attribution labels are invalid or conflict.
        """
        self.id = uuid.UUID(entry.attack_result_id)
        self.conversation_id = entry.conversation_id
        self.objective = entry.objective
        atomic_attack_identifier = self._prepare_atomic_attack_identifier(identifier=entry.atomic_attack_identifier)
        self._set_atomic_attack_identifier(identifier=atomic_attack_identifier)
        if atomic_attack_identifier is not None:
            entry.atomic_attack_identifier = atomic_attack_identifier
        self.objective_sha256 = to_sha256(entry.objective)

        # Use helper method for UUID conversions
        self.last_response_id = self._get_id_as_uuid(entry.last_response)
        self.automated_score_id = self._get_id_as_uuid(entry.automated_score)
        self.human_score_id = self._get_id_as_uuid(entry.human_score)

        self.executed_turns = entry.executed_turns
        self.execution_time_ms = entry.execution_time_ms
        self.outcome = entry.outcome.value
        self.outcome_reason = entry.outcome_reason
        self.attack_metadata = self.filter_json_serializable_metadata(entry.metadata)
        remaining_labels, operator, operation = normalize_legacy_attack_attribution(
            labels=entry.labels or {},
            operator=entry.operator,
            operation=entry.operation,
        )
        self.operator = operator
        self.operation = operation
        self.operation_id = entry.operation_id
        self.labels = remaining_labels
        self.targeted_harm_categories = entry.targeted_harm_categories or None

        # Persist conversation references by type
        self.pruned_conversation_ids = [
            ref.conversation_id for ref in entry.get_conversations_by_type(ConversationType.PRUNED)
        ] or None

        self.adversarial_chat_conversation_ids = [
            ref.conversation_id for ref in entry.get_conversations_by_type(ConversationType.ADVERSARIAL)
        ] or None

        self.preparation_conversation_ids = [
            ref.conversation_id for ref in entry.get_conversations_by_type(ConversationType.PREPARATION)
        ] or None

        self.timestamp = entry.timestamp or datetime.now(tz=UTC)
        self.pyrit_version = pyrit.__version__

        # Error information
        self.error_message = entry.error_message
        self.error_type = entry.error_type
        # Truncate traceback to 10KB to avoid excessive DB storage
        self.error_traceback = entry.error_traceback[:10240] if entry.error_traceback else None

        # Retry events
        self.retry_events_json = (
            json.dumps([evt.model_dump(mode="json") for evt in entry.retry_events]) if entry.retry_events else None
        )
        self.total_retries = entry.total_retries

        # Attribution / parent linkage (set by the attack persistence path when
        # an AttackResultAttribution is present on the AttackContext; otherwise None)
        self.attribution_parent_id = uuid.UUID(entry.attribution_parent_id) if entry.attribution_parent_id else None
        self.attribution_data = entry.attribution_data

    @staticmethod
    def _prepare_atomic_attack_identifier(
        *, identifier: ComponentIdentifier | dict[str, Any] | None
    ) -> ComponentIdentifier | None:
        """
        Validate an atomic identifier and recompute its stored evaluation hash.

        Args:
            identifier (ComponentIdentifier | dict[str, Any] | None): The replacement identifier or None.

        Returns:
            ComponentIdentifier | None: A normalized identifier with a fresh evaluation hash.
        """
        if identifier is None:
            return None
        atomic = (
            AtomicAttackIdentifier.from_component_identifier(identifier)
            if isinstance(identifier, ComponentIdentifier)
            else AtomicAttackIdentifier.model_validate(identifier)
        )
        return atomic.with_eval_hash(AtomicAttackEvaluationIdentifier(atomic).eval_hash)

    def _set_atomic_attack_identifier(self, *, identifier: ComponentIdentifier | None) -> None:
        """
        Set the identifier link, its evaluation hash, and the frozen target evaluation key together.

        The caller persists the identifier row itself.

        Args:
            identifier (ComponentIdentifier | None): An identifier prepared by
                ``_prepare_atomic_attack_identifier``, or None to clear the association.
        """
        self.atomic_attack_identifier_hash = identifier.hash if identifier is not None else None
        self.atomic_attack_eval_hash = identifier.eval_hash if identifier is not None else None
        self.objective_target_eval_hash_v1 = ObjectiveTargetAnalyticsIdentityV1.from_atomic_identifier(
            identifier=identifier
        )

    @staticmethod
    def _get_id_as_uuid(obj: Any) -> uuid.UUID | None:
        """
        Safely extract and convert an object's id to UUID.

        Args:
            obj: Object that might have an id attribute

        Returns:
            UUID if successful, None otherwise
        """
        if obj and hasattr(obj, "id") and obj.id:
            try:
                return uuid.UUID(str(obj.id))
            except (ValueError, TypeError):
                pass

        return None

    @staticmethod
    def filter_json_serializable_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
        """
        Filter a dictionary to only include JSON-serializable values.

        This function iterates through the metadata dictionary and keeps only
        values that can be serialized to JSON, discarding any non-serializable objects.

        Args:
            metadata: Dictionary with potentially non-serializable values

        Returns:
            Dictionary with only JSON-serializable values
        """
        if not metadata:
            return {}

        filtered_metadata = {}

        for key, value in metadata.items():
            try:
                json.dumps(value)
                filtered_metadata[key] = value
            except (TypeError, ValueError):
                pass

        return filtered_metadata

    def get_attack_result(self) -> AttackResult:
        """
        Convert this database entry back into an AttackResult object.

        Returns:
            AttackResult: The reconstructed attack result including related conversations and scores.
        """
        related_conversations: set[ConversationReference] = set()

        for cid in self.pruned_conversation_ids or []:
            related_conversations.add(
                ConversationReference(
                    conversation_id=cid,
                    conversation_type=ConversationType.PRUNED,
                    description="pruned conversation",
                )
            )

        for cid in self.adversarial_chat_conversation_ids or []:
            related_conversations.add(
                ConversationReference(
                    conversation_id=cid,
                    conversation_type=ConversationType.ADVERSARIAL,
                    description="adversarial chat conversation",
                )
            )

        for cid in self.preparation_conversation_ids or []:
            related_conversations.add(
                ConversationReference(
                    conversation_id=cid,
                    conversation_type=ConversationType.PREPARATION,
                    description="preparation conversation",
                )
            )

        # eval_hash is recomputed on reload via AtomicAttackEvaluationIdentifier.
        identifier_entry = self.atomic_attack_identifier_entry
        atomic_id = _load_identifier(
            identifier_entry.identifier_json if identifier_entry is not None else None,
            pyrit_version=self.pyrit_version or LEGACY_PYRIT_VERSION,
            eval_identifier_cls=AtomicAttackEvaluationIdentifier,
        )

        # Deserialize retry events from JSON
        retry_events = []
        if self.retry_events_json:
            from pyrit.models import RetryEvent

            retry_events = [RetryEvent.model_validate(evt_dict) for evt_dict in json.loads(self.retry_events_json)]

        return AttackResult(
            conversation_id=self.conversation_id,
            attack_result_id=str(self.id),
            objective=self.objective,
            atomic_attack_identifier=atomic_id,
            last_response=self.last_response.get_message_piece() if self.last_response else None,
            automated_score=self.automated_score.get_score() if self.automated_score else None,
            human_score=self.human_score.get_score() if self.human_score else None,
            executed_turns=self.executed_turns,
            execution_time_ms=self.execution_time_ms,
            outcome=AttackOutcome(self.outcome),
            outcome_reason=self.outcome_reason,
            related_conversations=related_conversations,
            metadata=self.attack_metadata or {},
            timestamp=self.timestamp or datetime.now(tz=UTC),
            operator=self.operator,
            operation=self.operation,
            operation_id=self.operation_id,
            labels=self.labels or {},
            targeted_harm_categories=self.targeted_harm_categories or [],
            error_message=self.error_message,
            error_type=self.error_type,
            error_traceback=self.error_traceback,
            retry_events=retry_events,
            total_retries=self.total_retries or 0,
            attribution_parent_id=str(self.attribution_parent_id) if self.attribution_parent_id else None,
            attribution_data=self.attribution_data,
        )


class ScenarioResultEntry(Base):
    """
    Represents a scenario execution result in the database.

    This class stores the high-level metadata and results of a PyRIT scenario execution,
    AttackResult objects are stored separately in AttackResultEntries and linked to their
    parent scenario through attribution_parent_id.

    Attributes:
        __tablename__ (str): The name of the database table ("ScenarioResultEntries").
        __table_args__ (dict): Additional arguments for the database table.
        id (Uuid): Unique identifier for this scenario result entry.
        scenario_name (str): Name of the scenario that was executed.
        scenario_description (str): Optional detailed description of the scenario.
        scenario_version (int): Version number of the scenario definition (default: 1).
        pyrit_version (str): Version of PyRIT framework used during scenario execution.
        scenario_identifier_hash (str): Link to the canonical scenario identity (class name, version,
            techniques, datasets, resolved params, objective target / scorer children) in
            ``ScenarioIdentifiers``. Null only for results written before v1.0 without one.
        objective_target_identifier_hash (str): Link to the target being evaluated in
            ``TargetIdentifiers``, which target-based queries match on. Results written before v1.0
            record their target only here.
        objective_scorer_identifier_hash (str): Optional link to the scorer used to evaluate results
            in ``ScorerIdentifiers``.
        objective_scorer_eval_hash (str): The scorer's eval hash under the rules of the PyRIT version
            that wrote this result, which eval-hash filters match on.
        scenario_run_state (str): Current execution state of the scenario
            (one of CREATED, IN_PROGRESS, COMPLETED, FAILED, CANCELLED).
        labels (dict): Optional key-value pairs for categorization and filtering.
        number_tries (int): Number of execution passes started for this scenario run, counted across
            retries and resumes (incremented at the start of each pass).
        completion_time (DateTime): When the scenario execution completed.
        timestamp (DateTime): When this database entry was created.

    Methods:
        get_scenario_result(): Returns a ScenarioResult object with scenario metadata.
            Note: attack_results will be empty. Use memory_interface.get_scenario_results()
            to automatically populate AttackResults from the database.
        __str__(): Returns a human-readable string representation.
    """

    __tablename__ = "ScenarioResultEntries"
    __table_args__ = (
        Index("ix_ScenarioResultEntries_timestamp_id", "timestamp", "id"),
        Index("ix_ScenarioResultEntries_scenario_name_timestamp_id", "scenario_name", "timestamp", "id"),
        Index(
            "ix_ScenarioResultEntries_scenario_run_state_timestamp_id",
            "scenario_run_state",
            "timestamp",
            "id",
        ),
        {"extend_existing": True},
    )
    id = mapped_column(CustomUUID, nullable=False, primary_key=True)
    scenario_name = mapped_column(String(256), nullable=False)
    scenario_description = mapped_column(Unicode, nullable=True)
    scenario_version = mapped_column(INTEGER, nullable=False, default=1)
    pyrit_version = mapped_column(String, nullable=False)
    #: Canonical scenario identity (class name, version, techniques, datasets, resolved params,
    #: objective target / scorer children), stored once in ScenarioIdentifiers.
    scenario_identifier_hash: Mapped[str | None] = mapped_column(
        String(64), ForeignKey(f"{ScenarioIdentifierEntry.__tablename__}.hash"), nullable=True
    )
    scenario_identifier_entry: Mapped["ScenarioIdentifierEntry | None"] = relationship(
        "ScenarioIdentifierEntry",
        foreign_keys=[scenario_identifier_hash],
        lazy="selectin",
    )
    #: The scenario's objective target and scorer. Since v1.0 they are the scenario identifier's
    #: children; results written before v1.0 record them only through these links.
    objective_target_identifier_hash: Mapped[str | None] = mapped_column(
        String(64), ForeignKey(f"{TargetIdentifierEntry.__tablename__}.hash"), nullable=True
    )
    objective_scorer_identifier_hash: Mapped[str | None] = mapped_column(
        String(64), ForeignKey(f"{ScorerIdentifierEntry.__tablename__}.hash"), nullable=True
    )
    #: Eval hash under the rules of the PyRIT version that wrote this result. Kept per result, because
    #: one scorer identifier row serves results that versions with different evaluation rules wrote.
    objective_scorer_eval_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    scenario_run_state: Mapped[str] = mapped_column(String(32), nullable=False, default="CREATED")
    display_group_map_json: Mapped[str | None] = mapped_column(Unicode, nullable=True)
    labels: Mapped[dict[str, str] | None] = mapped_column(JSON, nullable=True)
    number_tries: Mapped[int] = mapped_column(INTEGER, nullable=False, default=0)
    operation_id: Mapped[uuid.UUID | None] = mapped_column(
        CustomUUID, ForeignKey("OperationEntries.id", name="fk_scenario_results_operation"), nullable=True, index=True
    )
    completion_time = mapped_column(UTCDateTime, nullable=False)
    timestamp = mapped_column(UTCDateTime, nullable=False)

    # Scenario-level error info (persisted so it survives process restarts)
    error_message: Mapped[str | None] = mapped_column(Unicode, nullable=True)
    error_type: Mapped[str | None] = mapped_column(String, nullable=True)

    # Free-form JSON metadata stamped by the scenario. Stores the normalized run
    # plan and sampled objective hashes. Column is named ``scenario_metadata``
    # because SQLAlchemy's ``DeclarativeBase`` reserves ``metadata``.
    scenario_metadata: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    def __init__(self, *, entry: ScenarioResult) -> None:
        """
        Initialize a ScenarioResultEntry from a ScenarioResult object.

        Args:
            entry (ScenarioResult): The scenario result object to convert into a database entry.

        Raises:
            ValueError: If ``entry`` has no ``objective_target_identifier``. Target-based queries
                filter on the target link, so a result without one would be persisted as a row
                those queries could never return.
        """
        self.id = entry.id
        self.scenario_name = entry.scenario_name
        self.scenario_description = entry.scenario_description
        self.scenario_version = entry.scenario_version
        self.pyrit_version = entry.pyrit_version

        # The identifiers themselves are stored once in their identifier tables, which the
        # caller persists with the scenario identifier graph; the result keeps the links.
        self.scenario_identifier_hash = entry.scenario_identifier.hash
        target_identifier = entry.objective_target_identifier
        if target_identifier is None:
            raise ValueError(
                "objective_target_identifier is required to persist a ScenarioResult. "
                f"Scenario '{entry.scenario_name}' produced a result with no objective target; "
                "a scenario must declare and resolve objective_target before its result is stored."
            )
        self.objective_target_identifier_hash = target_identifier.hash
        # The eval hash computed now (never one from storage), for eval-hash filters.
        scorer_identifier = entry.objective_scorer_identifier
        self.objective_scorer_identifier_hash = scorer_identifier.hash if scorer_identifier else None
        self.objective_scorer_eval_hash = (
            ScorerEvaluationIdentifier(scorer_identifier).eval_hash if scorer_identifier else None
        )
        self.scenario_run_state = entry.scenario_run_state.value
        self.labels = entry.labels
        self.operation_id = entry.operation_id
        self.number_tries = entry.number_tries
        self.completion_time = entry.completion_time

        # Serialize display_group_map if present
        self.display_group_map_json = json.dumps(entry.display_group_map) if entry.display_group_map else None

        self.error_message = entry.error_message
        self.error_type = entry.error_type
        self.scenario_metadata = entry.metadata if entry.metadata else None

        self.timestamp = entry.creation_time

    def get_scenario_result(self) -> ScenarioResult:
        """
        Convert the database entry back to a ScenarioResult object.

        Note: This returns a ScenarioResult with empty attack_results.
        Use memory_interface.get_scenario_results() to automatically populate
        the full AttackResults by querying the database.

        Returns:
            ScenarioResult object with scenario metadata but empty attack_results
        """
        # The canonical scenario identity (name / version / techniques / datasets /
        # params / target / scorer children) is the linked identifier row, reconstructed
        # here as a typed ScenarioIdentifier. eval_hash is recomputed on reload (never
        # trusted from storage). The objective target / scorer links are read only by
        # scenario-result filters and the history page, not here, so a result written before
        # v1.0 is still rebuilt from its name and version alone.
        stored_version = self.pyrit_version or LEGACY_PYRIT_VERSION

        # Return empty attack_results - will be populated by memory_interface
        attack_results: dict[str, list[AttackResult]] = {}

        # Rows from v0.13 and v0.14 kept scenario_init_data, which was always null for built-in
        # scenarios, so they link no scenario identifier. The denormalized scenario_version column
        # survives the upgrade, so carry it into the reconstructed identifier rather than letting
        # the version default to 1.
        base_identifier = _load_identifier(
            self._scenario_identifier_json(), pyrit_version=stored_version
        ) or ComponentIdentifier.model_validate(
            {"class_name": self.scenario_name, "version": self.scenario_version, "pyrit_version": stored_version}
        )
        scenario_eval_hash = ScenarioEvaluationIdentifier(base_identifier).eval_hash
        # Results that share one identifier row each keep the objective scorer eval hash they were written
        # with, as scores do, so the scorer reads back the value $.eval_hash filters match.
        objective_scorer = base_identifier.children.get("objective_scorer")
        if self.objective_scorer_eval_hash and isinstance(objective_scorer, ComponentIdentifier):
            base_identifier = ComponentIdentifier(
                class_name=base_identifier.class_name,
                class_module=base_identifier.class_module,
                params=base_identifier.params,
                children={
                    **base_identifier.children,
                    "objective_scorer": objective_scorer.with_eval_hash(self.objective_scorer_eval_hash),
                },
                attributes=base_identifier.attributes,
                pyrit_version=base_identifier.pyrit_version,
            )
        scenario_identifier = ScenarioIdentifier.from_component_identifier(
            base_identifier.with_eval_hash(scenario_eval_hash)
        )

        # Deserialize display_group_map if stored
        display_group_map: dict[str, str] | None = None
        if self.display_group_map_json:
            display_group_map = _DISPLAY_GROUP_MAP_ADAPTER.validate_json(self.display_group_map_json)

        return ScenarioResult(
            id=self.id,
            scenario_identifier=scenario_identifier,
            scenario_description=self.scenario_description or "",
            attack_results=attack_results,
            scenario_run_state=ScenarioRunState(self.scenario_run_state),
            labels=self.labels or {},
            creation_time=self.timestamp,
            operation_id=self.operation_id,
            number_tries=self.number_tries,
            completion_time=self.completion_time,
            display_group_map=display_group_map or {},
            error_message=self.error_message,
            error_type=self.error_type,
            metadata=dict(self.scenario_metadata) if self.scenario_metadata else {},
        )

    def _scenario_identifier_json(self) -> dict[str, Any] | None:
        """
        Return the linked scenario identifier's stored JSON.

        Returns:
            dict[str, Any] | None: The identifier JSON, or None when the result links no scenario identifier.

        Raises:
            MemoryDataException: If the linked ScenarioIdentifiers row is missing, has no identifier JSON, or
                holds an unreadable legacy identifier.
        """
        row = self.scenario_identifier_entry if self.scenario_identifier_hash is not None else None
        return _linked_identifier_json(
            identifier_hash=self.scenario_identifier_hash,
            row_found=row is not None,
            identifier_json=row.identifier_json if row is not None else None,
            link=f"Scenario result {self.id} links scenario identifier {self.scenario_identifier_hash}",
            table="ScenarioIdentifiers",
            optional=False,
        )

    def __str__(self) -> str:
        """
        Return a string representation of the scenario result entry.

        Returns:
            str: String representation of the scenario result entry
        """
        return f"ScenarioResultEntry: {self.scenario_name} (version {self.scenario_version})"


SIMULATED_CONVERSATION_PROMPT_FIELDS = (
    "adversarial_chat_system_prompt",
    "simulated_target_system_prompt",
    "next_message_system_prompt",
)


def planned_media_values(seed_group: dict[str, Any]) -> list[str]:
    """
    Return the media paths a stored planned seed group references.

    Args:
        seed_group (dict[str, Any]): A ``ScenarioPlanSeedGroupEntry.seed_group`` value.

    Returns:
        list[str]: The media paths, in seed order.
    """
    values: list[str] = []
    for seed in seed_group.get("seeds", []):
        prompts = [seed]
        if seed.get("seed_type") == "simulated_conversation":
            prompts = [seed.get(field) for field in SIMULATED_CONVERSATION_PROMPT_FIELDS]
        values.extend(
            prompt["value"]
            for prompt in prompts
            if isinstance(prompt, dict) and prompt.get("data_type") in MEDIA_PATH_DATA_TYPES
        )
    return values


class ScenarioPlanSeedGroupEntry(Base):
    """
    One seed group a scenario run planned, stored when the run is created.

    Resume rebuilds the run's population from these rows instead of reading its datasets, so
    editing, refreshing, or deleting a dataset doesn't change what a run resumes on. Rows are
    deleted with their scenario result.
    """

    __tablename__ = "ScenarioPlanSeedGroupEntries"
    __table_args__ = (
        Index("ix_ScenarioPlanSeedGroupEntries_scenario_result_id_position", "scenario_result_id", "position"),
        Index("ix_ScenarioPlanSeedGroupEntries_has_media", "has_media"),
    )

    id: Mapped[uuid.UUID] = mapped_column(CustomUUID, primary_key=True)
    scenario_result_id: Mapped[uuid.UUID] = mapped_column(
        CustomUUID, ForeignKey("ScenarioResultEntries.id", ondelete="CASCADE"), nullable=False
    )
    #: The population key the group was planned under, usually its dataset name.
    dataset_name: Mapped[str] = mapped_column(Unicode, nullable=False)
    #: The group's order in the planned population, across all datasets.
    position: Mapped[int] = mapped_column(INTEGER, nullable=False)
    #: The ``AttackSeedGroup`` as JSON.
    seed_group: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    #: Whether ``seed_group`` references media files, so media cleanup reads only these rows.
    has_media: Mapped[bool] = mapped_column(Boolean, nullable=False)

    def __init__(
        self, *, scenario_result_id: uuid.UUID, dataset_name: str, position: int, seed_group: AttackSeedGroup
    ) -> None:
        """
        Store one planned seed group.

        Args:
            scenario_result_id (uuid.UUID): The run that planned the group.
            dataset_name (str): The population key the group was planned under.
            position (int): The group's order in the planned population.
            seed_group (AttackSeedGroup): The planned group.
        """
        self.id = uuid.uuid4()
        self.scenario_result_id = scenario_result_id
        self.dataset_name = dataset_name
        self.position = position
        self.seed_group = seed_group.model_dump(mode="json")
        self.has_media = bool(planned_media_values(self.seed_group))

    def get_seed_group(self) -> AttackSeedGroup:
        """
        Rebuild the planned seed group.

        Returns:
            AttackSeedGroup: The original planned inputs, without reapplying template preparation.
        """
        seeds: list[Any] = []
        for seed in self.seed_group["seeds"]:
            if seed["seed_type"] == "simulated_conversation":
                seed = dict(seed)
                # The stored prompt values have already had their one-shot template substitution.
                for field in (
                    "adversarial_chat_system_prompt",
                    "simulated_target_system_prompt",
                    "next_message_system_prompt",
                ):
                    if (prompt := seed.get(field)) is not None:
                        seed[field] = {**prompt, "is_jinja_template": False}
                # Group validation strips prompt-only keys such as ``sequence`` from dicts, so pass an instance.
                seed = SeedSimulatedConversation.model_validate(seed)
            seeds.append(seed)
        return AttackSeedGroup.model_validate({**self.seed_group, "seeds": seeds})
