# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Attack mappers – domain ↔ DTO translation for attack-related models.

Most functions are pure (no database or service calls).  The exceptions are
``pyrit_messages_to_dto_async`` which signs Azure Blob Storage URLs and
constructs local media endpoint URLs for media content.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlparse

from azure.identity.aio import DefaultAzureCredential
from azure.storage.blob import BlobSasPermissions, UserDelegationKey, generate_blob_sas
from azure.storage.blob.aio import BlobServiceClient

from pyrit.backend.mappers._preview import format_last_message_preview
from pyrit.backend.models import (
    AddMessageRequest,
    AttackSummary,
    MessagePieceRequest,
    MessagePieceView,
    MessageView,
    ScoreView,
)
from pyrit.backend.services.media_persistence import (
    MediaAccessDeniedError,
    results_container_url,
    validate_blob_media_url,
)
from pyrit.backend.services.media_url_signing import build_signed_media_url
from pyrit.common.azure_storage import redact_url_credentials
from pyrit.memory import CentralMemory
from pyrit.models import (
    MEDIA_PATH_DATA_TYPES,
    AttackResult,
    ChatMessageRole,
    Message,
    MessagePiece,
    Score,
)

logger = logging.getLogger(__name__)

_LEGACY_MANUAL_ATTACK_PLACEHOLDER = "Manual attack via GUI"

if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from pyrit.memory import MemoryInterface
    from pyrit.models import ConversationStats
    from pyrit.models.results.attack_result import AttackScoringInputs

# ============================================================================
# Domain → DTO  (for API responses)
# ============================================================================

# ---------------------------------------------------------------------------
# Azure Blob user delegation key cache
# ---------------------------------------------------------------------------
# Account URL -> (user_delegation_key, key_start, key_expiry, refresh_after_epoch)
_delegation_key_cache: dict[str, tuple[UserDelegationKey, datetime, datetime, float]] = {}
_SAS_CACHE_BUFFER_SECONDS = 300  # refresh 5 min before key expiry


def _is_azure_blob_url(value: str) -> bool:
    """Return True if *value* looks like an Azure Blob Storage URL."""
    parsed = urlparse(value)
    # Azure Blob Storage enforces HTTPS; rejecting HTTP also limits SSRF surface.
    if parsed.scheme != "https":
        return False
    host = parsed.hostname
    return bool(host) and host.endswith(".blob.core.windows.net") and bool(host.split(".")[0])


async def _get_user_delegation_key_async(*, account_url: str) -> tuple[UserDelegationKey, datetime, datetime]:
    """
    Return a user delegation key for *account_url* and its validity window, caching it until shortly before it expires.

    Args:
        account_url: The Azure Blob Storage account URL (e.g. ``https://account.blob.core.windows.net``).

    Returns:
        The user delegation key, its start time, and its expiry time.
    """
    cached = _delegation_key_cache.get(account_url)
    if cached and cached[3] > time.time():
        return cached[0], cached[1], cached[2]

    start_time = datetime.now(tz=UTC) - timedelta(minutes=5)
    expiry_time = start_time + timedelta(hours=1)

    credential = DefaultAzureCredential()
    try:
        async with BlobServiceClient(account_url=account_url, credential=credential) as bsc:
            delegation_key = await bsc.get_user_delegation_key(
                key_start_time=start_time,
                key_expiry_time=expiry_time,
            )
    finally:
        await credential.close()

    _delegation_key_cache[account_url] = (
        delegation_key,
        start_time,
        expiry_time,
        expiry_time.timestamp() - _SAS_CACHE_BUFFER_SECONDS,
    )
    return delegation_key, start_time, expiry_time


async def _get_sas_for_blob_async(*, account_url: str, container_name: str, blob_name: str) -> str:
    """
    Return a read-only SAS query string scoped to a single blob.

    The SAS uses the cached key's validity window, so a blob's signed URL stays unchanged until the key
    refreshes and clients that poll messages don't reload unchanged media.

    Args:
        account_url: The Azure Blob Storage account URL.
        container_name: The container holding the blob.
        blob_name: The decoded blob name within the container.

    Returns:
        A SAS query string (without the leading ``?``).
    """
    delegation_key, start_time, expiry_time = await _get_user_delegation_key_async(account_url=account_url)
    return generate_blob_sas(
        account_name=urlparse(account_url).netloc.split(".")[0],
        container_name=container_name,
        blob_name=blob_name,
        user_delegation_key=delegation_key,
        permission=BlobSasPermissions(read=True),
        expiry=expiry_time,
        start=start_time,
    )


async def _sign_blob_url_async(*, blob_url: str) -> str:
    """
    Append a read-only SAS token to an Azure Blob Storage URL in the results container.

    Non-blob URLs (local paths, data URIs, etc.) and blob URLs outside the media
    subdirectories of the results container are returned unchanged, so the server
    only signs the result media it manages.

    Args:
        blob_url: The raw Azure Blob Storage URL.

    Returns:
        The URL with an appended SAS query string, or the original value for
        other URLs.
    """
    if not _is_azure_blob_url(blob_url):
        return blob_url
    results_container = results_container_url()
    if results_container is None:
        return blob_url
    try:
        validate_blob_media_url(url=blob_url, container_url=results_container)
    except MediaAccessDeniedError:
        logger.debug("Not signing a blob URL outside the results container: %s", redact_url_credentials(blob_url))
        return blob_url

    parsed = urlparse(blob_url)

    # Strip any existing query string (e.g. expired SAS) so we always re-sign
    base_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"

    # Extract container and blob names from path: /container/path/to/blob
    parts = parsed.path.strip("/").split("/", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return blob_url
    container_name, blob_name = parts

    try:
        sas = await _get_sas_for_blob_async(
            account_url=f"{parsed.scheme}://{parsed.netloc}",
            container_name=container_name,
            blob_name=unquote(blob_name),
        )
        return f"{base_url}?{sas}"
    except Exception:
        logger.warning(
            "Failed to generate SAS token for %s; returning unsigned URL",
            redact_url_credentials(blob_url),
            exc_info=True,
        )
        return blob_url


def _resolve_media_url(*, value: str | None, data_type: str) -> str | None:
    """
    Resolve a media value to a client-fetchable URL.

    Returns ``None`` for non-media data types or empty values — there's no URL
    to expose for plain text. For media values:

    - Local file paths -> signed ``/api/media?path=...`` URLs
    - data URIs and http(s) URLs -> passed through as-is (blob URLs are
      signed later in ``pyrit_messages_to_dto_async``)
    - Anything else (e.g. nonexistent paths) -> passed through unchanged

    Args:
        value: The stored value (file path, blob URL, data URI, or text).
        data_type: The prompt data type (e.g. ``image_path``, ``text``).

    Returns:
        A client-fetchable URL for media, or ``None`` for text / empty values.
    """
    if not value or data_type not in MEDIA_PATH_DATA_TYPES:
        return None
    # Already a URL or data URI — pass through (schemes are case-insensitive)
    if value.lower().startswith(("http://", "https://", "data:")):
        return value
    # Local file path — construct a signed media endpoint URL
    if Path(value).is_file():
        return build_signed_media_url(str(value))
    return value


def _normalize_summary_objective(ar: AttackResult) -> str:
    """
    Normalize the placeholder only for legacy unnamed manual attacks.

    Returns:
        The summary objective, with legacy manual placeholders converted to an empty string.
    """
    if ar.metadata.get("objective_is_placeholder") is False:
        return ar.objective
    identifier = ar.get_attack_strategy_identifier()
    is_manual_attack = identifier is not None and identifier.class_name == "ManualAttack"
    has_placeholder_metadata = ar.metadata.get("objective_is_placeholder") is True
    if ar.objective == _LEGACY_MANUAL_ATTACK_PLACEHOLDER and (is_manual_attack or has_placeholder_metadata):
        return ""
    return ar.objective


async def attack_result_to_summary_async(
    ar: AttackResult,
    *,
    stats: ConversationStats,
    operation_name: str | None = None,
    scenario_run_name: str | None = None,
    scoring_inputs: AttackScoringInputs | None = None,
    execution_read_only: bool = False,
    in_progress: bool = False,
) -> AttackSummary:
    """
    Build an AttackSummary view from an AttackResult.

    Conversation-level stats (message count, preview, labels, timestamps) are
    injected here; every other field is inherited from the AttackResult. The
    summary's ``last_response`` media is resolved to a ``/api/media`` URL and
    Azure Blob URLs are SAS-signed so they're directly fetchable by the client.

    Args:
        ar: The domain AttackResult.
        stats: Pre-aggregated conversation stats (from ``get_conversation_stats``).
        operation_name: The current name of the saved Operation, when the attack has one.
            Legacy attacks without an Operation ID show their historical name instead.
        scenario_run_name: The name of the scan run that produced the attack, when one did.
        scoring_inputs: Effective inputs resolved against the current registry by the service.
        execution_read_only: Whether execution changes require a manual continuation.
        in_progress: Whether ``ar`` projects an attack still running in a scan.

    Returns:
        AttackSummary view ready for the API response.
    """
    labels = dict(ar.labels) if ar.labels else {}
    labels.update(stats.labels or {})
    labels.pop("operator", None)
    labels.pop("operation", None)
    created_at, updated_at = _resolve_summary_timestamps(ar)

    data = {name: getattr(ar, name) for name in AttackResult.model_fields}
    data.update(
        objective=_normalize_summary_objective(ar),
        chat_scorer=scoring_inputs.scorer if scoring_inputs else None,
        chat_scorer_inherited=scoring_inputs.inherited if scoring_inputs else False,
        execution_read_only=execution_read_only,
        in_progress=in_progress,
        scenario_result_id=ar.attribution_parent_id,
        scenario_run_name=scenario_run_name,
        last_response=await _summary_last_response_async(ar.last_response),
        automated_score=(
            ScoreView.from_domain(ar.automated_score, is_objective_score=True) if ar.automated_score else None
        ),
        human_score=ScoreView.from_domain(ar.human_score, is_objective_score=True) if ar.human_score else None,
        labels=labels,
        operation_name=operation_name if ar.operation_id is not None else ar.operation,
        message_count=stats.message_count,
        last_message_preview=format_last_message_preview(
            value=stats.last_message_preview,
            data_type=stats.last_message_data_type,
        ),
        created_at=created_at,
        updated_at=updated_at,
    )
    return AttackSummary.model_construct(**data)


def _resolve_summary_timestamps(ar: AttackResult) -> tuple[datetime, datetime]:
    """
    Resolve ``created_at`` / ``updated_at`` for a summary.

    ``updated_at`` is the persisted ``AttackResult.timestamp`` — the single indexed recency
    key that manual edits (add message, branch, promote conversation) bump. ``created_at``
    comes from the display-only ``metadata.created_at`` override, falling back to
    ``AttackResult.timestamp`` and finally ``datetime.now`` for never-persisted results.

    Returns:
        A ``(created_at, updated_at)`` tuple.
    """
    return _resolve_timestamps(created_str=ar.metadata.get("created_at"), timestamp=ar.timestamp)


def _resolve_timestamps(*, created_str: str | None, timestamp: datetime | None) -> tuple[datetime, datetime]:
    """
    Resolve display times, retaining fallbacks for unpersisted mutable results.

    Returns:
        tuple[datetime, datetime]: Creation and last-update timestamps.
    """
    if created_str:
        created_at = datetime.fromisoformat(created_str)
    elif timestamp is not None:
        created_at = timestamp
    else:
        created_at = datetime.now(UTC)
    return created_at, timestamp if timestamp is not None else created_at


async def _summary_last_response_async(piece: MessagePiece | None) -> MessagePieceView | None:
    """
    Build a ``MessagePieceView`` for a summary's last response with signed media URLs.

    Returns:
        A ``MessagePieceView`` for the piece, or ``None`` when no piece is given.
    """
    if piece is None:
        return None
    return MessagePieceView.from_domain(
        piece,
        original_value_url=await _resolve_and_sign_media_async(
            value=piece.original_value, data_type=piece.original_value_data_type or "text"
        ),
        converted_value_url=await _resolve_and_sign_media_async(
            value=piece.converted_value, data_type=piece.converted_value_data_type or "text"
        ),
    )


async def _resolve_and_sign_media_async(*, value: str | None, data_type: str) -> str | None:
    """
    Resolve a media value to a fetchable URL, signing Azure Blob URLs when present.

    Returns:
        The resolved (and signed, if a blob) URL, or ``None`` when *value* is empty.
    """
    if not value or data_type not in MEDIA_PATH_DATA_TYPES:
        return None
    resolved = await asyncio.to_thread(_resolve_media_url, value=value, data_type=data_type)
    if resolved and _is_azure_blob_url(resolved):
        return await _sign_blob_url_async(blob_url=resolved)
    return resolved


async def resolve_client_media_url_async(*, value: str | None, data_type: str) -> str | None:
    """
    Resolve a stored media value to a client-fetchable display URL.

    This is the shared mapper for chat messages and dataset seed details.
    Local files that exist become ``/api/media`` URLs. Azure Blob URLs are
    signed. Data URIs and other HTTP URLs pass through. The stored value is
    not modified; callers keep it as the stable source reference.

    Args:
        value: The stored file path, blob URL, data URI, or text.
        data_type: The prompt data type (for example ``image_path`` or ``text``).

    Returns:
        The display URL, or ``None`` when the value is empty or not media.
    """
    return await _resolve_and_sign_media_async(value=value, data_type=data_type)


def _score_lookup_key(*, piece: MessagePiece) -> str:
    """
    Compute the score-lookup key for a piece.

    Scores are linked to the piece's ``original_prompt_id`` (set by
    ``MemoryInterface.add_scores_to_memory``), which equals ``piece.id``
    for original pieces and points at the original for duplicates.

    Returns:
        Stringified piece identifier suitable for matching ``Score.message_piece_id``.
    """
    return str(piece.original_prompt_id or piece.id)


async def fetch_message_scores_async(
    *,
    pyrit_messages: Sequence[Message],
    memory: MemoryInterface | None = None,
) -> list[Score]:
    """
    Batch-fetch the stored scores for every piece in ``pyrit_messages``.

    Returns:
        The scores, linked by ``message_piece_id`` to each piece's original.
    """
    score_lookup_ids = sorted({_score_lookup_key(piece=p) for msg in pyrit_messages for p in msg.message_pieces})
    if not score_lookup_ids:
        return []

    source = memory if memory is not None else CentralMemory.get_memory_instance()
    return list(await source.get_prompt_scores_async(prompt_ids=score_lookup_ids))


async def pyrit_messages_to_dto_async(
    pyrit_messages: list[Message],
    *,
    objective_score_id: uuid.UUID | str | None = None,
    memory: MemoryInterface | None = None,
    scores: Sequence[Score] | None = None,
) -> list[MessageView]:
    """
    Translate PyRIT messages to backend MessageView responses.

    The raw stored ``original_value`` / ``converted_value`` are passed through
    unchanged. Media file paths are additionally resolved into client-fetchable
    URLs and exposed via ``original_value_url`` / ``converted_value_url``:

    - Local files -> ``/api/media?path=...`` (served by the media endpoint)
    - Azure Blob Storage files -> signed URLs with SAS tokens

    Scores are attached to their originating piece. Callers that already read them
    pass ``scores``; otherwise they are fetched from the supplied memory, or
    ``CentralMemory`` by default (``MessagePiece`` no longer carries them), in one
    batched read. When ``objective_score_id`` is provided, the matching score is
    marked as the attack's canonical objective score.

    Returns:
        List of MessageView responses for the API.
    """
    if scores is None:
        scores = await fetch_message_scores_async(pyrit_messages=pyrit_messages, memory=memory)
    scores_by_piece: dict[str, list[Score]] = {}
    for score in scores:
        scores_by_piece.setdefault(str(score.message_piece_id), []).append(score)

    messages: list[MessageView] = []
    for msg in pyrit_messages:
        pieces: list[MessagePieceView] = []
        for p in msg.message_pieces:
            original_value_url = await _resolve_and_sign_media_async(
                value=p.original_value, data_type=p.original_value_data_type or "text"
            )
            converted_value_url = await _resolve_and_sign_media_async(
                value=p.converted_value, data_type=p.converted_value_data_type or "text"
            )
            piece_scores = scores_by_piece.get(_score_lookup_key(piece=p), [])
            pieces.append(
                MessagePieceView.from_domain(
                    p,
                    scores=piece_scores,
                    objective_score_id=objective_score_id,
                    original_value_url=original_value_url,
                    converted_value_url=converted_value_url,
                )
            )
        messages.append(MessageView.model_construct(message_pieces=pieces))
    return messages


# ============================================================================
# DTO → Domain  (for inbound requests)
# ============================================================================


def request_piece_to_pyrit_message_piece(
    *,
    piece: MessagePieceRequest,
    role: ChatMessageRole,
    conversation_id: str,
    sequence: int,
) -> MessagePiece:
    """
    Convert a single request piece DTO to a PyRIT MessagePiece domain object.

    Args:
        piece: The request piece (with data_type, original_value, converted_value).
        role: The message role.
        conversation_id: The conversation/attack ID.
        sequence: The message sequence number.

    Returns:
        MessagePiece domain object.
    """
    metadata: dict[str, str | int] = {}
    if piece.prompt_metadata:
        metadata = dict(piece.prompt_metadata)
    elif piece.mime_type:
        metadata = {"mime_type": piece.mime_type}
    return MessagePiece(
        role=role,
        original_value=piece.original_value,
        original_value_data_type=piece.data_type,
        converted_value=piece.converted_value if piece.converted_value is not None else piece.original_value,
        converted_value_data_type=piece.converted_value_data_type or piece.data_type,
        conversation_id=conversation_id,
        sequence=sequence,
        prompt_metadata=metadata,
        original_prompt_id=piece.original_prompt_id,
    )


def request_to_pyrit_message(
    *,
    request: AddMessageRequest,
    conversation_id: str,
    sequence: int,
) -> Message:
    """
    Build a PyRIT Message from an AddMessageRequest DTO.

    Args:
        request: The inbound API request.
        conversation_id: The conversation/attack ID.
        sequence: The message sequence number.

    Returns:
        Message ready to send to the target.
    """
    pieces = [
        request_piece_to_pyrit_message_piece(
            piece=p,
            role=request.role,
            conversation_id=conversation_id,
            sequence=sequence,
        )
        for p in request.pieces
    ]
    return Message(message_pieces=pieces)


# ============================================================================
# Private Helpers
# ============================================================================
