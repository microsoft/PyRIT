# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Attack API routes.

All interactions are modeled as "attacks" - including manual conversations.
This is the attack-centric API design.
"""

import logging
import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import Field

from pyrit.backend.middleware.auth import current_user_alias
from pyrit.backend.models import (
    AddMessageRequest,
    AddMessageResponse,
    AttackConversationsResponse,
    AttackListResponse,
    AttackOptionsResponse,
    AttackSummary,
    ConversationMessagesResponse,
    ConverterOptionsResponse,
    CreateAttackRequest,
    CreateAttackResponse,
    CreateConversationRequest,
    CreateConversationResponse,
    ProblemDetail,
    UpdateAttackRequest,
    UpdateMainConversationRequest,
    UpdateMainConversationResponse,
)
from pyrit.backend.models.attacks import AttackMetadata, SaveConversationRequest
from pyrit.backend.models.common import MAX_IDENTIFIER_LENGTH, MAX_ITEMS, CursorStr, IdentifierStr, LabelFilterStr
from pyrit.backend.models.operations import AttackFindingListResponse
from pyrit.backend.models.scores import ApplyChatScorerRequest, ApplyChatScorerResponse
from pyrit.backend.routes.common import parse_label_query_params
from pyrit.backend.services import get_attack_service
from pyrit.backend.services.attack_service import AttackObjectiveConflictError
from pyrit.backend.services.chat_scoring_service import ChatScoringError, get_chat_scoring_service
from pyrit.backend.services.history_replay import HistoryReplayError
from pyrit.backend.services.manual_send_scheduler import ManualSendConflictError, ManualSendQueueFullError
from pyrit.backend.services.media_persistence import InvalidMediaValueError, MediaAccessDeniedError
from pyrit.backend.services.operation_service import OperationService
from pyrit.common import print_deprecation_message
from pyrit.memory.memory_interface import AttackStateConflictError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/attacks", tags=["attacks"])


@router.post("/{attack_result_id}/apply-scorer", response_model=ApplyChatScorerResponse)
async def apply_chat_scorer_async(
    *, attack_result_id: IdentifierStr, request: ApplyChatScorerRequest
) -> ApplyChatScorerResponse:
    """
    Apply the selected scorer only to the latest saved response in the requested conversation.

    Returns:
        The persisted result and whether an existing complete score was reused.
    """
    try:
        return await get_chat_scoring_service().apply_async(attack_result_id=attack_result_id, request=request)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (AttackStateConflictError, ManualSendConflictError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ManualSendQueueFullError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ChatScoringError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/save-conversation", response_model=AddMessageResponse)
async def save_conversation_async(*, body: SaveConversationRequest, request: Request) -> AddMessageResponse:
    """
    Save a complete draft without sending messages.

    Returns:
        The stored attack and conversation.
    """
    alias = current_user_alias(request)
    if alias is not None:
        body.operator = alias
    try:
        return await get_attack_service().save_conversation_async(request=body)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except (AttackStateConflictError, ManualSendConflictError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ManualSendQueueFullError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except LookupError as exc:
        raise FileNotFoundError(str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/conversations/{conversation_id}", response_model=AddMessageResponse)
async def get_saved_conversation_async(conversation_id: IdentifierStr) -> AddMessageResponse:
    """
    Get a saved chat conversation and its attack for the scanner editor.

    Returns:
        The stored attack and conversation.
    """
    response = await get_attack_service().get_saved_conversation_async(conversation_id=conversation_id)
    if response is None:
        raise HTTPException(status_code=404, detail="Saved chat conversation not found")
    return response


def _reconcile_legacy_filter(*, legacy_name: str, dedicated: list[str] | None, legacy: list[str]) -> None:
    """
    Reconcile a legacy label alias with its dedicated query parameter.

    The legacy values arrive through label parsing rather than the dedicated
    parameter's field constraints, so the dedicated limit is enforced here, and
    the conflict check compares the values as a set because the two spellings
    of one filter list their values in any order.
    """
    overlong = [value for value in legacy if len(value) > 128]
    if overlong:
        raise HTTPException(
            status_code=422,
            detail=f"{legacy_name} values must be at most 128 characters",
        )
    if dedicated is not None and set(dedicated) != set(legacy):
        raise HTTPException(status_code=422, detail=f"{legacy_name} conflicts with legacy label={legacy_name} filter")


@router.get(
    "",
    response_model=AttackListResponse,
)
async def list_attacks(  # pyrit-async-suffix-exempt
    attack_types: list[IdentifierStr] | None = Query(
        None,
        max_length=MAX_ITEMS,
        description="Filter by attack type names. May be specified multiple times to OR-match "
        "across types (e.g. ?attack_types=A&attack_types=B). Case-insensitive. "
        "Omit to return all attacks regardless of type.",
    ),
    converter_types: list[IdentifierStr] | None = Query(
        None,
        max_length=MAX_ITEMS,
        description="Filter by converter type names. May be specified multiple times; "
        "combination semantics are controlled by converter_types_match "
        "(e.g. ?converter_types=A&converter_types=B). "
        "Omit (or pass an empty value) to apply no converter filter. "
        "To restrict to attacks with no converters, use has_converters=false.",
    ),
    converter_types_match: Literal["any", "all"] = Query(
        "all",
        description="How to combine multiple converter_types: 'any' (attack has at least one) "
        "or 'all' (attack has every one). Defaults to 'all'.",
    ),
    has_converters: bool | None = Query(
        None,
        description="Filter by converter presence. true = attacks with at least one converter; "
        "false = attacks with no converters. Omit for no filter.",
    ),
    include_scenario_attacks: bool = Query(
        True,
        description="Include attacks created as part of scenario runs. Defaults to true.",
    ),
    outcome: Literal["undetermined", "success", "failure", "error"] | None = Query(
        None, description="Filter by outcome"
    ),
    operator: list[Annotated[str, Field(max_length=128)]] | None = Query(
        None, max_length=MAX_ITEMS, description="Filter by dedicated operator values"
    ),
    operation: list[Annotated[str, Field(max_length=128)]] | None = Query(
        None, max_length=MAX_ITEMS, description="Filter by dedicated operation values"
    ),
    operation_id: list[uuid.UUID] | None = Query(
        None, max_length=MAX_ITEMS, description="Filter by saved Operation IDs; legacy name-only attacks never match"
    ),
    label: list[LabelFilterStr] | None = Query(
        None,
        max_length=MAX_ITEMS,
        description="Filter by labels (format: key:value). May be specified multiple times; "
        "OR-matched within a key, AND-matched across keys "
        "(e.g. ?label=op:red&label=op:blue matches op=red OR op=blue).",
    ),
    min_turns: int | None = Query(None, ge=0, le=10_000, description="Filter by minimum executed turns"),
    max_turns: int | None = Query(None, ge=0, le=10_000, description="Filter by maximum executed turns"),
    limit: int = Query(20, ge=1, le=100, description="Maximum items per page"),
    cursor: CursorStr | None = Query(
        None,
        description="Opaque pagination cursor returned as next_cursor by the previous page. "
        "Treat it as opaque and pass it back unmodified. "
        "Omit to start from the beginning; the response includes next_cursor for the next page.",
    ),
) -> AttackListResponse:
    """
    List attacks with optional filtering and pagination.

    Returns attack summaries (not full message content).
    Use GET /attacks/{id} for full details.

    Returns:
        AttackListResponse: Paginated list of attack summaries.
    """
    labels = parse_label_query_params(label) or {}
    # TODO(PyRIT 1.4): Remove legacy attribution aliases from label query parameters.
    legacy_operator = labels.pop("operator", None)
    legacy_operation = labels.pop("operation", None)
    if legacy_operator is not None:
        print_deprecation_message(
            old_item="GET /attacks?label=operator:...",
            new_item="GET /attacks?operator=...",
            removed_in="1.4.0",
        )
        _reconcile_legacy_filter(
            legacy_name="operator",
            dedicated=operator,
            legacy=legacy_operator,
        )
        operator = legacy_operator
    if legacy_operation is not None:
        print_deprecation_message(
            old_item="GET /attacks?label=operation:...",
            new_item="GET /attacks?operation=...",
            removed_in="1.4.0",
        )
        _reconcile_legacy_filter(
            legacy_name="operation",
            dedicated=operation,
            legacy=legacy_operation,
        )
        operation = legacy_operation
    # Strip empty strings from the list-valued query params. The service layer
    # coerces an all-empty ``converter_types`` list to None ("no filter"); the
    # "attacks with no converters" case is expressed through ``has_converters``.
    if converter_types is not None:
        converter_types = [c for c in converter_types if c]
    if attack_types is not None:
        attack_types = [a for a in attack_types if a]
    service = get_attack_service()
    return await service.list_attacks_async(
        attack_types=attack_types,
        converter_types=converter_types,
        converter_types_match=converter_types_match,
        has_converters=has_converters,
        include_scenario_attacks=include_scenario_attacks,
        outcome=outcome,
        operator=operator,
        operation=operation,
        operation_ids=operation_id,
        labels=labels or None,
        min_turns=min_turns,
        max_turns=max_turns,
        limit=limit,
        cursor=cursor,
    )


@router.get(
    "/attack-options",
    response_model=AttackOptionsResponse,
)
async def get_attack_options() -> AttackOptionsResponse:  # pyrit-async-suffix-exempt
    """
    Get unique attack type names used across all attacks.

    Returns all attack type names found in stored attack results.
    Useful for populating attack type filter dropdowns in the GUI.

    Returns:
        AttackOptionsResponse: Sorted list of unique attack type names.
    """
    service = get_attack_service()
    type_names = await service.get_attack_options_async()
    return AttackOptionsResponse(attack_types=type_names)


@router.get(
    "/converter-options",
    response_model=ConverterOptionsResponse,
)
async def get_converter_options() -> ConverterOptionsResponse:  # pyrit-async-suffix-exempt
    """
    Get unique converter type names used across all attacks.

    Returns all converter type names found in stored attack results.
    Useful for populating converter filter dropdowns in the GUI.

    Returns:
        ConverterOptionsResponse: Sorted list of unique converter type names.
    """
    service = get_attack_service()
    type_names = await service.get_converter_options_async()
    return ConverterOptionsResponse(converter_types=type_names)


@router.post(
    "",
    response_model=CreateAttackResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        400: {"model": ProblemDetail, "description": "Invalid request"},
        404: {"model": ProblemDetail, "description": "Target, converter, or source conversation not found"},
        409: {"model": ProblemDetail, "description": "Attack creation state conflict"},
        422: {"model": ProblemDetail, "description": "Validation error"},
    },
)
async def create_attack(request: CreateAttackRequest) -> CreateAttackResponse:  # pyrit-async-suffix-exempt
    """
    Create a new attack.

    Establishes a new attack session with the specified target.
    Optionally specify source_conversation_id and cutoff_index to branch from a stored conversation other than
    an agent conversation.

    Returns:
        CreateAttackResponse: The created attack details.
    """
    service = get_attack_service()

    try:
        return await service.create_attack_async(request=request)
    except LookupError as e:
        raise FileNotFoundError(str(e)) from e
    except (AttackStateConflictError, ManualSendConflictError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (MediaAccessDeniedError, InvalidMediaValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except HistoryReplayError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ValueError as e:
        error_msg = str(e)
        lowered = error_msg.lower()
        # A changed target exists, whatever words its name adds to the message.
        is_changed_target = error_msg.endswith("' has changed")
        if not is_changed_target and any(
            token in lowered
            for token in ("not found", "no longer registered", "not registered", "is missing or ambiguous")
        ):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=error_msg,
            ) from e
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=error_msg,
        ) from e


@router.get(
    "/{attack_result_id}",
    response_model=AttackSummary,
    responses={
        404: {"model": ProblemDetail, "description": "Attack not found"},
    },
)
async def get_attack(attack_result_id: IdentifierStr) -> AttackSummary:  # pyrit-async-suffix-exempt
    """
    Get attack details.

    Returns the attack metadata. Use GET /attacks/{id}/messages for messages.

    Returns:
        AttackSummary: Attack details.
    """
    service = get_attack_service()

    attack = await service.get_attack_async(attack_result_id=attack_result_id)
    if not attack:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Attack '{attack_result_id}' not found",
        )

    return attack


@router.get(
    "/{attack_result_id}/metadata",
    response_model=AttackMetadata,
    responses={
        400: {"model": ProblemDetail, "description": "Invalid metadata request"},
        404: {"model": ProblemDetail, "description": "Attack not found"},
    },
)
async def get_attack_metadata_async(
    *,
    attack_result_id: IdentifierStr,
    conversation_id: IdentifierStr | None = Query(None, description="Selected main or pruned conversation to validate"),
) -> AttackMetadata:
    """
    Get Chat metadata without downloading either complete conversation-reference array.

    Membership is checked independently of reference paging. An invalid selection is
    reported in the metadata rather than replacing it with the main conversation.
    GET /attacks/{id} retains its full legacy summary.

    Returns:
        AttackMetadata: Metadata, pruned-reference count, and selected membership.
    """
    try:
        metadata = await get_attack_service().get_attack_metadata_async(
            attack_result_id=attack_result_id, conversation_id=conversation_id
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if metadata is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Attack '{attack_result_id}' not found")
    return metadata


@router.get("/{attack_result_id}/findings", response_model=AttackFindingListResponse)
async def get_attack_findings_async(attack_result_id: uuid.UUID) -> AttackFindingListResponse:
    """
    List the findings that link this attack as evidence, across all Operations.

    An attack with no linked findings, including a running scan attack that is not saved yet,
    returns an empty list rather than 404.

    Returns:
        AttackFindingListResponse: The linked findings with their Operation names and evidence links.
    """
    return await OperationService().list_attack_findings_async(attack_result_id)


@router.patch(
    "/{attack_result_id}",
    response_model=AttackSummary,
    responses={
        404: {"model": ProblemDetail, "description": "Attack not found"},
        409: {"model": ProblemDetail, "description": "The shared objective changed since it was read"},
    },
)
async def update_attack(  # pyrit-async-suffix-exempt
    attack_result_id: IdentifierStr,
    request: UpdateAttackRequest,
) -> AttackSummary:
    """
    Update mutable attack fields.

    Returns:
        AttackSummary: Updated attack details.
    """
    service = get_attack_service()

    try:
        attack = await service.update_attack_async(attack_result_id=attack_result_id, request=request)
    except AttackObjectiveConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    if not attack:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Attack '{attack_result_id}' not found",
        )

    return attack


@router.delete(
    "/{attack_result_id}/human-score",
    response_model=AttackSummary,
    responses={
        404: {"model": ProblemDetail, "description": "Attack not found"},
    },
)
async def remove_human_score(attack_result_id: IdentifierStr) -> AttackSummary:  # pyrit-async-suffix-exempt
    """
    Remove the attack's human-score override.

    Returns:
        AttackSummary: Updated attack details.
    """
    service = get_attack_service()
    try:
        attack = await service.remove_human_score_async(attack_result_id=attack_result_id)
    except AttackObjectiveConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    if not attack:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Attack '{attack_result_id}' not found",
        )
    return attack


@router.get(
    "/{attack_result_id}/messages",
    response_model=ConversationMessagesResponse,
    responses={
        400: {"model": ProblemDetail, "description": "Invalid conversation"},
        404: {"model": ProblemDetail, "description": "Attack or conversation not found"},
    },
)
async def get_conversation_messages(  # pyrit-async-suffix-exempt
    attack_result_id: IdentifierStr,
    conversation_id: str = Query(
        ..., max_length=MAX_IDENTIFIER_LENGTH, description="The conversation_id whose messages to return"
    ),
    limit: int | None = Query(None, ge=1, le=500, description="Optional saved message-piece page size"),
    cursor: CursorStr | None = Query(None, description="Opaque message-piece continuation cursor"),
) -> ConversationMessagesResponse:
    """
    Get saved messages for a main or pruned conversation belonging to an attack.

    Omitting limit preserves the existing full-conversation response. Paged reads can
    split a multimodal turn; append pieces by their IDs and turn number across pages.

    Returns:
        ConversationMessagesResponse: All messages for the conversation.
    """
    service = get_attack_service()

    try:
        messages = await service.get_conversation_messages_async(
            attack_result_id=attack_result_id,
            conversation_id=conversation_id,
            limit=limit,
            cursor=cursor,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e

    if not messages:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Attack '{attack_result_id}' not found",
        )

    return messages


@router.get(
    "/{attack_result_id}/conversations",
    response_model=AttackConversationsResponse,
    responses={
        400: {"model": ProblemDetail, "description": "Invalid conversation cursor"},
        404: {"model": ProblemDetail, "description": "Attack not found"},
    },
)
async def get_conversations(  # pyrit-async-suffix-exempt
    attack_result_id: IdentifierStr,
    limit: int | None = Query(None, ge=1, le=200, description="Optional saved conversation-reference page size"),
    cursor: CursorStr | None = Query(None, description="Opaque conversation-reference continuation cursor"),
) -> AttackConversationsResponse:
    """
    Get main and pruned conversations belonging to an attack.

    Without a limit, preserve the existing active-conversation list and timestamp
    ordering. Paged reads use stored-reference order, with message counts and
    preview text. Both paths exclude adversarial and preparation contexts.

    Returns:
        AttackConversationsResponse: All conversations for the attack.
    """
    service = get_attack_service()

    try:
        result = await service.get_conversations_async(attack_result_id=attack_result_id, limit=limit, cursor=cursor)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Attack '{attack_result_id}' not found",
        )

    return result


@router.post(
    "/{attack_result_id}/conversations",
    response_model=CreateConversationResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        404: {"model": ProblemDetail, "description": "Attack not found"},
        400: {"model": ProblemDetail, "description": "Invalid request"},
    },
)
async def create_related_conversation(  # pyrit-async-suffix-exempt
    attack_result_id: IdentifierStr,
    request: CreateConversationRequest,
) -> CreateConversationResponse:
    """
    Create a new conversation within an existing attack.

    Generates a new conversation_id, adds it as a related conversation
    to the AttackResult, and optionally stores prepended messages.

    Returns:
        CreateConversationResponse: The new conversation details.
    """
    service = get_attack_service()

    try:
        result = await service.create_related_conversation_async(
            attack_result_id=attack_result_id,
            request=request,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e

    if not result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Attack '{attack_result_id}' not found",
        )

    return result


@router.post(
    "/{attack_result_id}/update-main-conversation",
    response_model=UpdateMainConversationResponse,
    responses={
        404: {"model": ProblemDetail, "description": "Attack not found"},
        400: {"model": ProblemDetail, "description": "Invalid conversation"},
    },
)
async def update_main_conversation(  # pyrit-async-suffix-exempt
    attack_result_id: IdentifierStr,
    request: UpdateMainConversationRequest,
) -> UpdateMainConversationResponse:
    """
    Change the main conversation for an attack.

    Swaps the attack's ``conversation_id`` to the specified conversation
    and moves the previous main into the related conversations list.

    Returns:
        UpdateMainConversationResponse: The AttackResult ID and new main conversation.
    """
    service = get_attack_service()

    try:
        result = await service.update_main_conversation_async(
            attack_result_id=attack_result_id,
            request=request,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e

    if not result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Attack '{attack_result_id}' not found",
        )

    return result


@router.post(
    "/{attack_result_id}/messages",
    response_model=AddMessageResponse,
    responses={
        404: {"model": ProblemDetail, "description": "Attack not found"},
        400: {"model": ProblemDetail, "description": "Message send failed"},
        403: {"model": ProblemDetail, "description": "Automated results require a manual continuation"},
        409: {"model": ProblemDetail, "description": "Conversation has an active manual operation"},
        429: {"model": ProblemDetail, "description": "Manual-message admission limit reached"},
    },
)
async def add_message(  # pyrit-async-suffix-exempt
    attack_result_id: IdentifierStr,
    request: AddMessageRequest,
) -> AddMessageResponse:
    """
    Add a message to an attack.

    If send=True (default), sends the message to the target and waits for a response.
    If send=False, just stores the message in memory without sending (useful for
    system messages, context injection, or replaying assistant responses).

    Request and response converters can be supplied as ordered, registry-backed
    configurations. Each configuration can target message piece indexes, prompt
    data types, or both.

    Returns:
        AddMessageResponse: Updated attack with new message(s).
    """
    service = get_attack_service()

    try:
        return await service.add_message_async(attack_result_id=attack_result_id, request=request)
    except PermissionError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e)) from e
    except (AttackStateConflictError, ManualSendConflictError) as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
    except ManualSendQueueFullError as e:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(e)) from e
    except ValueError as e:
        error_msg = str(e)
        if "not found" in error_msg.lower():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=error_msg,
            ) from e
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=error_msg,
        ) from e
    except Exception as e:
        logger.exception("Failed to add message to attack '%s'", attack_result_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error. Check server logs for details.",
        ) from e
