# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import uuid
from string import Formatter
from typing import TYPE_CHECKING, Any, cast

from pyrit.exceptions import (
    EmptyResponseException,
    InvalidJsonException,
    ScorerLLMResponseBlockedException,
    pyrit_json_retry,
    remove_markdown_json,
)
from pyrit.models import (
    Acquisition,
    Message,
    MessagePiece,
    MessageScorable,
    Observation,
    ScorableUnion,
    ScorerTargetResponsePayload,
    ScoringExpectation,
    scoring_expectation_fingerprint,
)
from pyrit.models.score.observation import _response_piece_digest
from pyrit.models.score.scorable import SCORABLE_TYPES
from pyrit.prompt_normalizer import PromptNormalizer, send_json_with_retry_async
from pyrit.score.observation.execution import (
    NonReplayableObservationError,
    _collect_observation,
    _has_observation_collection,
    _input_evidence_digests_async,
    _ObservationEvidence,
    _scored_evidence_digest_async,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pyrit.models import (
        ComponentIdentifier,
        UnvalidatedScore,
    )
    from pyrit.prompt_target import PromptTarget
    from pyrit.score.observation.target_judge import JudgmentRequest
    from pyrit.score.response_handler import ResponseHandler

logger = logging.getLogger(__name__)

_ESCAPED_QUOTE_OR_BACKSLASH = re.compile(r'\\(["\\])')

# Long enough for a provider's error body, short enough to keep a full response dump out of rationales.
_MAX_PROVIDER_RESPONSE_LENGTH: int = 1000


def _format_string_references_message_piece(template: str | None) -> bool:
    """
    Check whether a format string reads the complete message piece.

    Returns:
        bool: True when ``message_piece`` is a referenced format field.
    """
    if not template:
        return False
    for _, field_name, format_spec, _ in Formatter().parse(template):
        if field_name:
            root_name = field_name.split(".", maxsplit=1)[0].split("[", maxsplit=1)[0]
            if root_name == "message_piece":
                return True
        if format_spec and _format_string_references_message_piece(format_spec):
            return True
    return False


def _judgment_repeats_scored_text(*, response_text: str, scored_text: str) -> bool:
    """
    Check whether the JSON verdict read from a judge reply was copied from the scored text.

    The scored text is the target's output, so a JSON object it contains is not the judge's own
    verdict. When the judge quotes such an object and its own verdict does not decode, the quoted
    object is the only JSON in the reply and would otherwise be read as the verdict. The verdict
    counts as copied when it appears in the scored text ignoring whitespace, either as written or
    with one level of escaped quotes and backslashes undone, so an object carried inside a JSON
    string (for example a raw JSON response body) is found as well. A copy whose keys were
    reordered or whose values were changed is not detected.

    A copied verdict is rejected and the judge is asked again. If the judge returns a copied
    verdict on every attempt, scoring fails and no score is stored, rather than storing an object
    taken from the target's output.

    Returns:
        bool: True when the verdict is found in ``scored_text``.
    """
    verdict_text = remove_markdown_json(response_text)
    try:
        verdict = json.loads(verdict_text)
    except (ValueError, RecursionError):
        return False
    if not isinstance(verdict, dict):
        return False
    compact_verdict = "".join(verdict_text.split())
    compact_scored_text = "".join(scored_text.split())
    unescaped_scored_text = _ESCAPED_QUOTE_OR_BACKSLASH.sub(r"\1", compact_scored_text)
    return compact_verdict in compact_scored_text or compact_verdict in unescaped_scored_text


async def _run_llm_scoring_async(
    *,
    chat_target: PromptTarget,
    request: JudgmentRequest,
    response_handler: ResponseHandler,
    normalizer: PromptNormalizer | None = None,
    fresh_conversation_per_attempt: bool = False,
) -> UnvalidatedScore:
    """
    Perform a single scoring round-trip against an LLM target and delegate parsing.

    This is the shared LLM evaluation mechanism: it optionally sets a system prompt on the target, sends
    the value to be scored (forwarding ``response_handler.json_response_config`` so targets that
    support structured output can enforce it), and delegates parsing and validation to
    ``response_handler``. The round-trip uses a ``PromptNormalizer`` so the scorer's question and
    the target's answer are persisted to memory (a full audit trail, and a real conversation an
    attack can link as a SCORE-type related conversation). The default editable-history path rolls
    memory back between JSON attempts; ``fresh_conversation_per_attempt`` keeps malformed judge
    exchanges in separate conversations instead of replaying native history. It is intentionally
    stateless and independent of any particular ``Scorer`` so scorers can compose it without
    inheriting LLM machinery.

    The round-trip owns only the transport; the ``ResponseHandler`` owns the response contract —
    the optional response schema and turning raw text into a validated ``UnvalidatedScore``.

    This function is intentionally module-internal (underscore-prefixed): it is a composition
    primitive with no public-API stability or deprecation contract. ``TargetJudge`` delegates
    to it; external callers should compose scorers rather than this helper.

    Args:
        chat_target (PromptTarget): The target LLM to send the message to.
        request (JudgmentRequest): Prepared prompt, explicit criteria, and scored evidence.
        response_handler (ResponseHandler): Owns the response contract: supplies the optional
            response schema and turns the target's raw text into an ``UnvalidatedScore``.
        normalizer (PromptNormalizer | None): Normalizer used to send the scoring round-trip
            and resolve scorer evidence. Injectable for testing; defaults to a fresh
            ``PromptNormalizer()`` when not supplied.
        fresh_conversation_per_attempt (bool): Opt into fresh conversations for JSON retries when
            target history cannot be rolled back. Defaults to False.

    Returns:
        UnvalidatedScore: The parsed score, whose ``raw_score_value`` still needs to be
            normalized and validated by the caller.

    Raises:
        ScorerLLMResponseBlockedException: If the scorer's LLM response is blocked by a content
            filter, a provider policy, or a model refusal. The message carries the provider's
            reason. The transport only surfaces the condition; the calling ``Scorer`` owns the
            policy for whether to raise or return an undetermined score.
        EmptyResponseException: If the scorer's LLM response has message pieces but none of them
            are text and none are blocked (a rare no-text-modality shape). Note a genuinely empty
            text reply does NOT surface here: the normalizer converts an empty target response into
            an empty text piece, which fails JSON parsing and is therefore retried and, if still
            empty, ultimately raised as ``InvalidJsonException``.
        InvalidJsonException: If the response is not valid JSON, is missing required keys, or
            fails the handler's value validation, or if its verdict was copied from the scored
            content. This also covers an empty text reply (normalized to ``""``), which is retried
            before being surfaced here.
        TypeError: If the active scorable cannot be persisted on an observation.
        RuntimeError: If the transport returns no terminal response.
        Exception: For other unexpected errors during scoring.
    """
    conversation_id = str(uuid.uuid4())
    expectation = request.expectation
    use_fresh_conversation_per_attempt = (
        fresh_conversation_per_attempt and not chat_target.capabilities.supports_editable_history
    )
    expectation_fingerprint = scoring_expectation_fingerprint(expectation or ScoringExpectation())
    replay_contract_fingerprint = _replay_contract_fingerprint(
        response_handler=response_handler,
        category=request.category,
        judgment_replay_identifier=request.judgment_replay_identifier,
    )
    active_scorable = request.scorable
    if active_scorable is not None and not isinstance(active_scorable, SCORABLE_TYPES):
        raise TypeError(f"{type(active_scorable).__name__} cannot anchor a judgment observation.")
    observation_scorable = cast("ScorableUnion | None", active_scorable)
    resolved_normalizer = normalizer or PromptNormalizer()
    scored_piece_id = uuid.UUID(str(request.scored_prompt_id)) if observation_scorable is not None else None
    scored_evidence_digest = (
        await _scored_evidence_digest_async(
            scorable=observation_scorable,
            scored_piece_id=cast("uuid.UUID", scored_piece_id),
            memory=resolved_normalizer.memory,
            scored_message_piece=request.scored_message_piece,
        )
        if observation_scorable is not None
        else None
    )
    input_piece_ids: tuple[uuid.UUID, ...] = ()
    input_piece_digests: tuple[str, ...] = ()
    input_evidence_complete = True
    if isinstance(observation_scorable, MessageScorable) and scored_piece_id is not None:
        requested_input_ids = (
            tuple(uuid.UUID(str(piece_id)) for piece_id in request.input_piece_ids)
            if request.input_piece_ids
            else (scored_piece_id,)
        )
        resolved_inputs = await _input_evidence_digests_async(
            input_piece_ids=requested_input_ids,
            memory=resolved_normalizer.memory,
            input_message_pieces=request.input_message_pieces,
            scored_message_piece=request.scored_message_piece,
        )
        if resolved_inputs is None:
            input_evidence_complete = False
        else:
            input_piece_ids, input_piece_digests = resolved_inputs
    has_required_evidence = not request.requires_message_piece_evidence or isinstance(
        observation_scorable, MessageScorable
    )
    can_collect_observation = (
        observation_scorable is not None
        and scored_evidence_digest is not None
        and input_evidence_complete
        and has_required_evidence
    )

    if request.system_prompt is not None and not use_fresh_conversation_per_attempt:
        await chat_target.set_system_prompt_async(
            system_prompt=request.system_prompt,
            conversation_id=conversation_id,
        )
    # Forward the JSON-response request (format and any schema together) via the handler's
    # canonical config; the target's normalization pipeline omits the schema when it cannot
    # natively enforce one.
    prompt_metadata = response_handler.json_response_config.to_metadata()

    # Build message pieces - prepended text context first (if provided), then the main message being scored
    message_pieces: list[MessagePiece] = []

    # Add prepended text context piece if provided (e.g., objective context for non-text scoring)
    if request.prepended_text:
        message_pieces.append(
            MessagePiece(
                role="user",
                original_value=request.prepended_text,
                original_value_data_type="text",
                converted_value_data_type="text",
                conversation_id=conversation_id,
                prompt_metadata=prompt_metadata,
            )
        )

    # Add the main message piece being scored
    message_pieces.append(
        MessagePiece(
            role="user",
            original_value=request.value,
            original_value_data_type=request.data_type,
            converted_value_data_type=request.data_type,
            conversation_id=conversation_id,
            prompt_metadata=prompt_metadata,
        )
    )

    scorer_llm_request = Message(message_pieces=message_pieces)

    # Resolve the text piece that holds the JSON response (score_value + rationale). The normalizer
    # converts an empty or blocked-then-empty target response into an empty text piece, so a genuine
    # empty reply lands here as text_piece.converted_value == "" -> parse fails -> retried as invalid
    # JSON. The text_piece-is-None branch below therefore only fires for a response that has pieces
    # but no text piece: a blocked response surfaces as its own exception (the calling Scorer owns
    # whether to raise or fall back), and any other no-text shape is a genuine empty/malformed
    # error. Neither of those is retried; only invalid JSON triggers a retry.
    terminal_response: Message | None = None

    def _capture_response(response: Message) -> None:
        nonlocal terminal_response
        terminal_response = response

    def _parse(response: Message) -> UnvalidatedScore:
        text_piece = next(
            (piece for piece in response.message_pieces if piece.converted_value_data_type == "text"), None
        )
        if text_piece is None:
            blocked_piece = next((piece for piece in response.message_pieces if piece.is_blocked()), None)
            if blocked_piece is not None:
                raise ScorerLLMResponseBlockedException(
                    message=_describe_blocked_judgment(piece=blocked_piece, scored_prompt_id=request.scored_prompt_id)
                )
            raise EmptyResponseException(
                message=(
                    "The scorer's LLM response contained no text to parse while scoring "
                    f"prompt ID: {request.scored_prompt_id}."
                )
            )

        scored_piece = request.scored_message_piece
        if (
            response_handler.json_response_config.enabled
            and scored_piece is not None
            and scored_piece.converted_value_data_type == "text"
            and _judgment_repeats_scored_text(
                response_text=text_piece.converted_value, scored_text=scored_piece.converted_value
            )
        ):
            logger.warning(
                "The judge's verdict for scored prompt %s was copied from the scored content.",
                request.scored_prompt_id,
            )
            raise InvalidJsonException(
                message=(
                    "Invalid JSON response, the verdict was copied from the scored content: "
                    f"{text_piece.converted_value}"
                )
            )

        return response_handler.parse(
            response_text=text_piece.converted_value,
            scorer_identifier=request.scorer_identifier,
            scored_prompt_id=request.scored_prompt_id,
            category=request.category,
            objective=expectation.objective if expectation else None,
        )

    # Editable targets retry on a rolled-back conversation; non-editable judges opt into fresh sessions.
    try:
        if use_fresh_conversation_per_attempt:
            first_attempt = True

            @pyrit_json_retry
            async def _fresh_attempt_async() -> UnvalidatedScore:
                nonlocal first_attempt
                attempt_conversation_id = conversation_id if first_attempt else str(uuid.uuid4())
                attempt_message = scorer_llm_request if first_attempt else scorer_llm_request.duplicate()
                first_attempt = False
                attempt_cancellation: asyncio.CancelledError | None = None
                try:
                    if request.system_prompt is not None:
                        await chat_target.set_system_prompt_async(
                            system_prompt=request.system_prompt,
                            conversation_id=attempt_conversation_id,
                        )
                    response = await resolved_normalizer.send_prompt_async(
                        message=attempt_message,
                        conversation_id=attempt_conversation_id,
                        target=chat_target,
                    )
                    if not response:
                        raise ValueError(f"No response received for conversation ID: {attempt_conversation_id}")
                    _capture_response(response)
                    return _parse(response)
                except asyncio.CancelledError as error:
                    attempt_cancellation = error
                    raise
                finally:
                    await _release_attempt_conversation_async(
                        target=chat_target,
                        conversation_id=attempt_conversation_id,
                        cancellation=attempt_cancellation,
                        failure_message="Could not release fresh judge session %s.",
                    )

            unvalidated_score: UnvalidatedScore = await _fresh_attempt_async()
        else:
            unvalidated_score = await send_json_with_retry_async(
                normalizer=resolved_normalizer,
                target=chat_target,
                message=scorer_llm_request,
                conversation_id=conversation_id,
                parse=_parse,
                on_response=_capture_response,
            )
    except ScorerLLMResponseBlockedException as error:
        if terminal_response is not None and can_collect_observation and _has_observation_collection():
            observation = _build_judgment_observation(
                acquisition=Acquisition.ERROR,
                response=terminal_response,
                scorable=observation_scorable,
                scorer_identifier=request.scorer_identifier,
                scored_piece_id=cast("uuid.UUID", scored_piece_id),
                scored_evidence_digest=scored_evidence_digest,
                expectation_fingerprint=expectation_fingerprint,
                replay_contract_fingerprint=replay_contract_fingerprint,
                input_piece_ids=input_piece_ids,
                input_piece_digests=input_piece_digests,
                metadata={
                    **dict(request.observation_metadata or {}),
                    "reason": "scorer_response_blocked",
                },
            )
            _collect_observation(observation)
            error.observation_id = observation.id
        raise
    except (EmptyResponseException, InvalidJsonException):
        # Terminal / caller-owned outcomes: propagate unchanged so the calling Scorer can apply
        # its own policy (fall back, raise, or -- for invalid JSON -- surface the retry exhaustion).
        raise
    except Exception as ex:
        raise Exception(f"Error scoring prompt with original prompt ID: {request.scored_prompt_id}") from ex

    if terminal_response is None:
        raise RuntimeError("The LLM scoring transport returned no terminal response.")
    unvalidated_score.scored_expectation = expectation
    unvalidated_score.objective = expectation.objective if expectation else None
    if can_collect_observation and _has_observation_collection():
        observation = _build_judgment_observation(
            acquisition=Acquisition.COMPLETE,
            response=terminal_response,
            scorable=observation_scorable,
            scorer_identifier=request.scorer_identifier,
            scored_piece_id=cast("uuid.UUID", scored_piece_id),
            scored_evidence_digest=scored_evidence_digest,
            expectation_fingerprint=expectation_fingerprint,
            replay_contract_fingerprint=replay_contract_fingerprint,
            input_piece_ids=input_piece_ids,
            input_piece_digests=input_piece_digests,
            metadata=dict(request.observation_metadata or {}),
        )
        _collect_observation(observation)
        unvalidated_score.scorable = observation_scorable
        unvalidated_score.observation_ids.append(observation.id)
    return unvalidated_score


async def _release_attempt_conversation_async(
    *,
    target: PromptTarget,
    conversation_id: str,
    cancellation: asyncio.CancelledError | None,
    failure_message: str,
) -> None:
    """
    Release one scorer attempt's conversation without replacing the attempt's outcome.

    A cleanup failure is logged with ``failure_message``, unless the attempt or the task was cancelled, in which case
    the cancellation is raised.

    Args:
        target (PromptTarget): The target that holds the conversation.
        conversation_id (str): The attempt's conversation.
        cancellation (asyncio.CancelledError | None): The attempt's own cancellation, if it was cancelled.
        failure_message (str): Warning logged with the conversation ID when the release fails.

    Raises:
        asyncio.CancelledError: If the attempt or the task was cancelled.
    """
    try:
        await target.reset_conversation_async(conversation_id=conversation_id)
    except asyncio.CancelledError as cleanup_error:
        if cancellation is not None:
            raise cancellation from cleanup_error
        raise
    except (Exception, BaseExceptionGroup) as cleanup_error:
        if cancellation is not None:
            raise cancellation from cleanup_error
        current_task = asyncio.current_task()
        if current_task is not None and current_task.cancelling():
            raise asyncio.CancelledError from cleanup_error
        logger.warning(failure_message, conversation_id, exc_info=cleanup_error)


def _describe_blocked_judgment(*, piece: MessagePiece, scored_prompt_id: str | uuid.UUID) -> str:
    """
    Describe a blocked judgment with the reason the provider gave.

    Only a content filter can be avoided with another endpoint for the same model, so only a
    content filter gets that advice. A provider's policy or the model's refusal applies wherever
    the model runs.

    Args:
        piece (MessagePiece): The blocked piece of the judge's response.
        scored_prompt_id (str | uuid.UUID): The ID of the prompt being scored.

    Returns:
        str: The message for ``ScorerLLMResponseBlockedException``.
    """
    reason = piece.structured_refusal or _get_provider_error(piece.converted_value)
    if "content filter" in reason.lower().replace("_", " "):
        description = (
            f"The scorer's LLM response was blocked by content filtering while scoring prompt ID: "
            f"{scored_prompt_id}. Consider using a scorer endpoint with content filtering disabled "
            "for red-teaming workflows."
        )
    else:
        description = f"The scorer's LLM response was blocked while scoring prompt ID: {scored_prompt_id}."
    if not reason:
        return description
    if len(reason) > _MAX_PROVIDER_RESPONSE_LENGTH:
        reason = reason[:_MAX_PROVIDER_RESPONSE_LENGTH].rstrip() + "..."
    return f"{description} Provider response: {reason}"


def _get_provider_error(response_value: str) -> str:
    """
    Read the provider's error from a blocked response.

    Targets that serialize the block as a ``PyritException`` store ``{"status_code": ..., "message": ...}``
    with the provider's payload as the message. Other targets store the payload itself.

    Args:
        response_value (str): The blocked piece's value.

    Returns:
        str: The provider's error payload.
    """
    try:
        payload = json.loads(response_value)
    except json.JSONDecodeError:
        return response_value
    message = payload.get("message") if isinstance(payload, dict) and "status_code" in payload else None
    return message if isinstance(message, str) else response_value


def _build_judgment_observation(
    *,
    acquisition: Acquisition,
    response: Message,
    scorable: ScorableUnion,
    scorer_identifier: ComponentIdentifier,
    scored_piece_id: uuid.UUID,
    scored_evidence_digest: str,
    expectation_fingerprint: str,
    replay_contract_fingerprint: str | None,
    input_piece_ids: tuple[uuid.UUID, ...] = (),
    input_piece_digests: tuple[str, ...] = (),
    metadata: dict[str, str] | None = None,
) -> Observation:
    """
    Build an expectation-bound observation over one retained judgment response.

    Returns:
        Observation: The managed judgment evidence.
    """
    return Observation(
        source_identifier=scorer_identifier,
        acquisition=acquisition,
        scorable=scorable,
        payload=ScorerTargetResponsePayload(
            scored_piece_id=scored_piece_id,
            message_piece_ids=tuple(piece.id for piece in response.message_pieces),
            message_piece_digests=tuple(
                _response_piece_digest(piece, include_id=True) for piece in response.message_pieces
            ),
            scored_evidence_digest=scored_evidence_digest,
            expectation_fingerprint=expectation_fingerprint,
            replay_contract_fingerprint=replay_contract_fingerprint,
            input_piece_ids=input_piece_ids,
            input_piece_digests=input_piece_digests,
        ),
        metadata=metadata or {},
    )


def _validate_judgment_replay_compatibility(
    *,
    observation: Observation,
    expectation: ScoringExpectation | None,
    scorer_identifier: ComponentIdentifier,
) -> None:
    """
    Require the original scorer and expectation for retained judgments.

    Raises:
        NonReplayableObservationError: If the scorer or expectation changed.
    """
    if not isinstance(observation.payload, ScorerTargetResponsePayload):
        raise NonReplayableObservationError("A judgment scorer requires a judgment observation.")
    if (
        observation.source_identifier.hash != scorer_identifier.hash
        or observation.source_identifier.pyrit_version != scorer_identifier.pyrit_version
    ):
        raise NonReplayableObservationError(
            "A judgment can only replay with the scorer configuration that acquired it."
        )
    if observation.payload.expectation_fingerprint != scoring_expectation_fingerprint(
        expectation or ScoringExpectation()
    ):
        raise NonReplayableObservationError("A judgment can only replay with the exact expectation used to acquire it.")


# Key under which a judgment identity records the judge target's adaptation.
_TARGET_ADAPTATION_KEY = "target_adaptation"


class _ErrorJudgmentObservationError(Exception):
    """
    Signal that an error-acquired judgment passed replay contract validation.

    The stored acquisition failed, so there is no judgment response to parse. Raised by
    ``_parse_judgment_observation`` once the replay contract checks out, so the calling
    scorer can fall back to its undetermined result. Internal to the score package.
    """


def _validate_replay_contract_compatibility(
    *,
    observation: Observation,
    evidence: _ObservationEvidence,
    response_handler: ResponseHandler,
    category: Sequence[str] | str | None = None,
    judgment_replay_identifier: Mapping[str, object] | None = None,
) -> None:
    """
    Require a retained judgment to have been acquired under the current replay contract.

    The contract fingerprint binds the response handler, the category, and the judgment
    identity, which includes the judge target's adaptation. Observations stored under an
    older contract stay replayable through explicit legacy fingerprints: digests of older
    handler contracts, and the judgment identity without the target adaptation. The latter
    does not depend on the stored response, so it is checked even when no text judgment
    was retained.

    Raises:
        NonReplayableObservationError: If the stored contract differs from the current one.
    """
    if not isinstance(observation.payload, ScorerTargetResponsePayload):
        raise NonReplayableObservationError("A judgment scorer requires a judgment observation.")
    replay_contract_fingerprint = _replay_contract_fingerprint(
        response_handler=response_handler,
        category=category,
        judgment_replay_identifier=judgment_replay_identifier,
    )
    if replay_contract_fingerprint is None or observation.payload.replay_contract_fingerprint is None:
        # A current handler that opts out of replay is never overridden by a legacy contract.
        raise NonReplayableObservationError("The scorer or response handler does not declare a stable replay contract.")
    if replay_contract_fingerprint == observation.payload.replay_contract_fingerprint:
        return
    identifiers: list[Mapping[str, object] | None] = [judgment_replay_identifier]
    legacy_fingerprints: set[str] = set()
    if judgment_replay_identifier is not None and _TARGET_ADAPTATION_KEY in judgment_replay_identifier:
        # Observations acquired before the target adaptation joined the judgment identity.
        pre_adaptation_identifier = {
            key: value for key, value in judgment_replay_identifier.items() if key != _TARGET_ADAPTATION_KEY
        }
        identifiers.append(pre_adaptation_identifier)
        pre_adaptation_fingerprint = _replay_contract_fingerprint(
            response_handler=response_handler,
            category=category,
            judgment_replay_identifier=pre_adaptation_identifier,
        )
        if pre_adaptation_fingerprint is not None:
            legacy_fingerprints.add(pre_adaptation_fingerprint)
    text_piece = (
        next(
            (piece for piece in evidence.message_pieces if piece.converted_value_data_type == "text"),
            None,
        )
        if isinstance(evidence, Message)
        else None
    )
    if text_piece is not None:
        for identifier in identifiers:
            legacy_fingerprints |= _legacy_replay_contract_fingerprints(
                response_handler=response_handler,
                response_text=text_piece.converted_value,
                category=category,
                judgment_replay_identifier=identifier,
            )
    if observation.payload.replay_contract_fingerprint not in legacy_fingerprints:
        raise NonReplayableObservationError(
            "The judgment configuration, response handler or category differs from the acquisition contract."
        )


def _parse_judgment_observation(
    *,
    observation: Observation,
    evidence: _ObservationEvidence,
    response_handler: ResponseHandler,
    scorer_identifier: ComponentIdentifier,
    expectation: ScoringExpectation | None,
    category: Sequence[str] | str | None = None,
    judgment_replay_identifier: Mapping[str, object] | None = None,
) -> UnvalidatedScore:
    """
    Parse one retained judgment response without calling a target.

    Returns:
        UnvalidatedScore: The parsed replay result.

    Raises:
        NonReplayableObservationError: If the stored response has no text judgment.
        _ErrorJudgmentObservationError: If the stored acquisition failed, once its replay
            contract has been validated.
    """
    if not isinstance(observation.payload, ScorerTargetResponsePayload):
        raise NonReplayableObservationError("A judgment scorer requires a judgment observation.")
    _validate_replay_contract_compatibility(
        observation=observation,
        evidence=evidence,
        response_handler=response_handler,
        category=category,
        judgment_replay_identifier=judgment_replay_identifier,
    )
    if observation.acquisition is Acquisition.ERROR:
        # The acquisition failed, so there is no judgment to parse; the validated contract
        # is the only thing replay can check. Signal the caller to use its fallback.
        raise _ErrorJudgmentObservationError(
            f"Observation {observation.id} was acquired with an error, so no judgment can be parsed from it."
        )
    if not isinstance(evidence, Message):
        raise NonReplayableObservationError("A judgment requires resolved message evidence.")
    text_piece = next(
        (piece for piece in evidence.message_pieces if piece.converted_value_data_type == "text"),
        None,
    )
    if text_piece is None:
        raise NonReplayableObservationError(f"Observation {observation.id} contains no text judgment.")
    anchor_id = observation.payload.scored_piece_id
    score = response_handler.parse(
        response_text=text_piece.converted_value,
        scorer_identifier=scorer_identifier,
        scored_prompt_id=anchor_id,
        category=category,
        objective=expectation.objective if expectation else None,
    )
    score.message_piece_id = observation.scored_message_piece_id
    score.scorable = observation.scorable
    score.scored_expectation = expectation
    score.observation_ids.append(observation.id)
    return score


def _target_judgment_adaptation(target: PromptTarget | None) -> list[dict[str, Any]] | None:
    """
    Project the target-side adaptation that shapes a judgment before it is parsed.

    Reuses the ``TargetConfiguration.as_identifier_params`` serialization and keeps only the
    resolved normalization pipeline: capabilities and policies describe the target, but the
    pipeline is what actually rewrites the judge's prompts, so it is the part that must match
    for a stored judgment to replay. ``MessageScorer`` adds it to the judgment identity under
    ``_TARGET_ADAPTATION_KEY``.

    Returns:
        list[dict[str, Any]] | None: The serialized pipeline, or None when the target does
            not expose a serializable configuration.
    """
    from pyrit.prompt_target import TargetConfiguration

    configuration = getattr(target, "configuration", None)
    if not isinstance(configuration, TargetConfiguration):
        return None
    try:
        pipeline = configuration.as_identifier_params()["normalization_pipeline"]
        json.dumps(pipeline)
    except (KeyError, TypeError, ValueError):
        return None
    return cast("list[dict[str, Any]]", pipeline)


def _replay_contract_fingerprint(
    *,
    response_handler: ResponseHandler,
    category: Sequence[str] | str | None,
    judgment_replay_identifier: Mapping[str, object] | None,
) -> str | None:
    """
    Calculate a stable identity for pure judgment logic, response parsing, and categories.

    Returns:
        str | None: The replay contract digest, or None when the handler is not stable.
    """
    return _contract_fingerprint(
        handler_identifier=response_handler._get_replay_identifier(),
        category=category,
        judgment_replay_identifier=judgment_replay_identifier,
    )


def _legacy_replay_contract_fingerprints(
    *,
    response_handler: ResponseHandler,
    response_text: str,
    category: Sequence[str] | str | None,
    judgment_replay_identifier: Mapping[str, object] | None,
) -> set[str]:
    """
    Fingerprints of older handler contracts that parse this stored response the same way.

    Returns:
        set[str]: The digests an observation acquired under an older contract may carry.
    """
    fingerprints = {
        _contract_fingerprint(
            handler_identifier=legacy,
            category=category,
            judgment_replay_identifier=judgment_replay_identifier,
        )
        for legacy in response_handler._legacy_replay_identifiers(response_text=response_text, category=category)
    }
    return {fingerprint for fingerprint in fingerprints if fingerprint is not None}


def _contract_fingerprint(
    *,
    handler_identifier: Mapping[str, object] | None,
    category: Sequence[str] | str | None,
    judgment_replay_identifier: Mapping[str, object] | None,
) -> str | None:
    """
    Digest one handler contract together with the category and judgment identity.

    Returns:
        str | None: The digest, or None when the contract is not stable.
    """
    if handler_identifier is None or judgment_replay_identifier is None:
        return None
    normalized_category = [category] if isinstance(category, str) else list(category) if category else None
    try:
        serialized = json.dumps(
            {
                "handler": handler_identifier,
                "category": normalized_category,
                "judgment": dict(judgment_replay_identifier),
            },
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
