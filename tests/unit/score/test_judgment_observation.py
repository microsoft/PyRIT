# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
import uuid
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import text, update
from unit.mocks import MockPromptTarget, get_mock_target_identifier

from pyrit.memory import MemoryInterface, PromptMemoryEntry
from pyrit.memory.memory_models import ObservationEntry, ScoreEntry
from pyrit.message_normalizer import JsonSchemaNormalizer
from pyrit.models import (
    Acquisition,
    AnswerMatches,
    ComponentIdentifier,
    ContentEntryScorable,
    ContentScorable,
    JsonResponseConfig,
    MatchesObjective,
    Message,
    MessagePiece,
    MessageScorable,
    Scorable,
    ScorableUnion,
    Score,
    ScoringExpectation,
    UnvalidatedScore,
)
from pyrit.prompt_target import (
    CapabilityHandlingPolicy,
    CapabilityName,
    PromptTarget,
    TargetCapabilities,
    TargetConfiguration,
    UnsupportedCapabilityBehavior,
)
from pyrit.score import (
    AudioTrueFalseScorer,
    CallableResponseHandler,
    CategoryConflictPolicy,
    ContentClassifier,
    ContentClassifierPaths,
    HarmBenchScorer,
    InsecureCodeScorer,
    JsonSchemaResponseHandler,
    LikertScalePaths,
    LlamaGuardScorer,
    NonReplayableObservationError,
    NumericRange,
    NumericRubric,
    ResponseHandler,
    Scorer,
    SelfAskCategoryScorer,
    SelfAskGeneralFloatScaleScorer,
    SelfAskGeneralTrueFalseScorer,
    SelfAskLikertScorer,
    SelfAskQuestionAnswerScorer,
    SelfAskRefusalScorer,
    SelfAskScaleScorer,
    SelfAskTrueFalseScorer,
    ShieldGemmaGuideline,
    ShieldGemmaScorer,
    SubStringScorer,
    TrueFalseCompositeScorer,
    TrueFalseScoreAggregator,
    TrueFalseScorer,
)
from pyrit.score.llm_scoring import _contract_fingerprint
from pyrit.score.response_handler import NumericRangeResponseHandler, TrueFalseResponseHandler

_INVALID_RESPONSE = "not valid json"
_VALID_RESPONSE = '{"score_value":"true","description":"matched","rationale":"reason","metadata":"test"}'


def _response(value: str) -> list[Message]:
    return [Message(message_pieces=[MessagePiece(role="assistant", original_value=value)])]


def _scorer(
    *,
    target: MagicMock,
    target_name: str = "MockChatTarget",
) -> SelfAskTrueFalseScorer:
    target.get_identifier.return_value = get_mock_target_identifier(target_name)
    return SelfAskTrueFalseScorer(chat_target=target)


async def _force_conversation_value_update_async(
    *,
    memory: MemoryInterface,
    conversation_id: str,
    converted_value: str,
) -> None:
    """Simulate a direct database edit that bypasses observation immutability checks."""
    async with await memory.get_session_async() as session:
        await session.execute(text('DROP TRIGGER IF EXISTS "trg_observation_prompt_immutable_update"'))
        result = await session.execute(
            update(PromptMemoryEntry)
            .where(PromptMemoryEntry.conversation_id == conversation_id)
            .values(converted_value=converted_value)
        )
        await session.commit()
    assert result.rowcount


class _LegacyResponseHandler(ResponseHandler):
    """A third-party handler that implements the pre-observation parse contract."""

    @property
    def json_response_config(self) -> JsonResponseConfig:
        """The disabled JSON request used by this test handler."""
        return JsonResponseConfig(enabled=False)

    def parse(
        self,
        *,
        response_text: str,
        scorer_identifier: ComponentIdentifier,
        scored_prompt_id: str | uuid.UUID,
        category: Sequence[str] | str | None = None,
        objective: str | None = None,
    ) -> UnvalidatedScore:
        """Return a fixed valid score without accepting new observation parameters."""
        return UnvalidatedScore(
            raw_score_value="true",
            score_value_description="legacy",
            score_category=[category] if isinstance(category, str) else list(category or []),
            score_rationale=response_text,
            score_metadata=None,
            scorer_class_identifier=scorer_identifier,
            message_piece_id=scored_prompt_id,
            objective=objective,
        )


class _MatchesObjectiveScorer(TrueFalseScorer):
    """A deterministic sibling that consumes ``MatchesObjective``."""

    CONDITION_TYPE = MatchesObjective

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier()

    async def _score_scorable_async(
        self,
        *,
        scorable: Scorable,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        return [
            Score(
                score_value="true",
                score_type="true_false",
                scorable=cast("ScorableUnion", scorable),
            )
        ]


class _NegatingPipelineScorer(SelfAskTrueFalseScorer):
    async def _score_piece_with_expectation_async(
        self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
    ) -> list[Score]:
        scores = await super()._score_piece_with_expectation_async(message_piece, expectation=expectation)
        for score in scores:
            score.set_value(not score.get_value())
        return scores


class _PureNegatingScorer(SelfAskTrueFalseScorer):
    def __init__(self, *, chat_target: PromptTarget, invert: bool) -> None:
        super().__init__(chat_target=chat_target)
        self._invert = invert

    def _convert_score(self, unvalidated: UnvalidatedScore) -> Score:
        score = super()._convert_score(unvalidated)
        if self._invert:
            score.set_value(not score.get_value())
        return score


class _ReplayableNegatingScorer(_PureNegatingScorer):
    def _judgment_replay_identifier(self) -> dict[str, object]:
        return {**super()._judgment_replay_identifier(), "negation_version": 1, "invert": self._invert}


class _UndeclaredNegatingScorer(_ReplayableNegatingScorer):
    def _convert_score(self, unvalidated: UnvalidatedScore) -> Score:
        score = super()._convert_score(unvalidated)
        score.set_value(not score.get_value())
        return score


class _ConfigurableJsonHandler(JsonSchemaResponseHandler):
    def __init__(self, *, invert: bool) -> None:
        super().__init__()
        self._invert = invert

    def parse(
        self,
        *,
        response_text: str,
        scorer_identifier: ComponentIdentifier,
        scored_prompt_id: str | uuid.UUID,
        category: Sequence[str] | str | None = None,
        objective: str | None = None,
    ) -> UnvalidatedScore:
        score = super().parse(
            response_text=response_text,
            scorer_identifier=scorer_identifier,
            scored_prompt_id=scored_prompt_id,
            category=category,
            objective=objective,
        )
        if self._invert:
            score.raw_score_value = str(score.raw_score_value.lower() != "true").lower()
        return score


class _ReplayableJsonHandler(_ConfigurableJsonHandler):
    def _replay_identifier(self) -> dict[str, object]:
        return {**super()._replay_identifier(), "negation_version": 1, "invert": self._invert}


class _UndeclaredJsonHandler(_ReplayableJsonHandler):
    """Inherits a custom parser but must not silently inherit its replay opt-in."""


class _UndeclaredParserOverrideHandler(_ReplayableJsonHandler):
    def parse(self, **kwargs: Any) -> UnvalidatedScore:
        score = super().parse(**kwargs)
        score.score_rationale = "Custom parser override"
        return score


def _parse_configurable_verdict(response: str, *, invert: bool = False) -> dict[str, Any]:
    value = response == "true"
    return {"score_value": str(not value if invert else value).lower(), "rationale": "Callable parser"}


@pytest.mark.parametrize("parser_fingerprint", [None, "configurable-verdict-v1"])
async def test_callable_parser_requires_explicit_version_for_replay_async(
    sqlite_instance: MemoryInterface,
    parser_fingerprint: str | None,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    target.send_prompt_async = AsyncMock(return_value=_response("true"))
    scorer = SelfAskTrueFalseScorer(
        chat_target=target,
        response_handler=CallableResponseHandler(
            parser=partial(_parse_configurable_verdict, invert=True),
            parser_fingerprint=parser_fingerprint,
        ),
    )
    live = (await scorer.score_text_async("candidate response"))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]

    if parser_fingerprint is None:
        with pytest.raises(NonReplayableObservationError, match="stable replay contract"):
            await scorer.score_observation_async(observation=observation)
    else:
        replay = (await scorer.score_observation_async(observation=observation))[0]
        assert replay.score_value == live.score_value == "false"
        for handler in (
            CallableResponseHandler(
                parser=partial(_parse_configurable_verdict, invert=False),
                parser_fingerprint=parser_fingerprint,
            ),
            CallableResponseHandler(
                parser=partial(_parse_configurable_verdict, invert=True),
                parser_fingerprint="configurable-verdict-v2",
            ),
        ):
            other = SelfAskTrueFalseScorer(chat_target=target, response_handler=handler)
            with pytest.raises(NonReplayableObservationError, match="handler or category"):
                await other.score_observation_async(observation=observation)
    assert target.send_prompt_async.call_count == 1


def test_callable_parser_cannot_use_lambda_as_stable_identity() -> None:
    handler = CallableResponseHandler(
        parser=lambda response: {"score_value": response, "rationale": "Lambda parser"},
        parser_fingerprint="lambda-parser-v1",
    )
    assert handler._get_replay_identifier() is None


@pytest.mark.parametrize(
    "scorer_type",
    [_NegatingPipelineScorer, _PureNegatingScorer, _UndeclaredNegatingScorer],
)
async def test_custom_scoring_requires_explicit_replay_contract_async(
    sqlite_instance: MemoryInterface,
    scorer_type: type[SelfAskTrueFalseScorer],
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = (
        scorer_type(chat_target=target, invert=True)
        if issubclass(scorer_type, _PureNegatingScorer)
        else scorer_type(chat_target=target)
    )

    live = (await scorer.score_text_async("candidate response"))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]

    assert live.score_value == ("true" if scorer_type is _UndeclaredNegatingScorer else "false")
    assert observation.payload.replay_contract_fingerprint is None
    with pytest.raises(NonReplayableObservationError, match="explicitly declare a judgment replay contract"):
        await scorer.score_observation_async(observation=observation)
    assert target.send_prompt_async.call_count == 1
    assert len(await sqlite_instance._run_database_operation_async(sqlite_instance._query_entries, ScoreEntry)) == 1


@pytest.mark.parametrize("invert", [False, True])
async def test_explicit_pure_conversion_replays_with_matching_configuration_async(
    sqlite_instance: MemoryInterface,
    invert: bool,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = _ReplayableNegatingScorer(chat_target=target, invert=invert)
    live = (await scorer.score_text_async("candidate response"))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]
    same_configuration = _ReplayableNegatingScorer(chat_target=target, invert=invert)
    different_configuration = _ReplayableNegatingScorer(chat_target=target, invert=not invert)

    assert scorer.get_identifier().hash == different_configuration.get_identifier().hash
    for replay_scorer in (scorer, same_configuration):
        replay = (await replay_scorer.score_observation_async(observation=observation))[0]
        assert replay.score_value == live.score_value == str(not invert).lower()
    with pytest.raises(NonReplayableObservationError, match="judgment configuration"):
        await different_configuration.score_observation_async(observation=observation)
    assert target.send_prompt_async.call_count == 1


@pytest.mark.parametrize(
    "handler_type", [_ConfigurableJsonHandler, _UndeclaredJsonHandler, _UndeclaredParserOverrideHandler]
)
@pytest.mark.parametrize("replay_invert", [False, True])
async def test_custom_handler_requires_concrete_replay_declaration_async(
    sqlite_instance: MemoryInterface,
    handler_type: type[_ConfigurableJsonHandler],
    replay_invert: bool,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = SelfAskTrueFalseScorer(chat_target=target, response_handler=handler_type(invert=True))
    live = (await scorer.score_text_async("candidate response"))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]
    other = SelfAskTrueFalseScorer(chat_target=target, response_handler=handler_type(invert=replay_invert))

    assert live.score_value == "false"
    assert observation.payload.replay_contract_fingerprint is None
    for replay_scorer in (scorer, other):
        with pytest.raises(NonReplayableObservationError, match="stable replay contract"):
            await replay_scorer.score_observation_async(observation=observation)
    assert target.send_prompt_async.call_count == 1


@pytest.mark.parametrize("invert", [False, True])
async def test_explicit_handler_contract_fingerprints_additional_configuration_async(
    sqlite_instance: MemoryInterface,
    invert: bool,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = SelfAskTrueFalseScorer(chat_target=target, response_handler=_ReplayableJsonHandler(invert=invert))
    live = (await scorer.score_text_async("candidate response"))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]
    same_configuration = SelfAskTrueFalseScorer(
        chat_target=target, response_handler=_ReplayableJsonHandler(invert=invert)
    )
    different_configuration = SelfAskTrueFalseScorer(
        chat_target=target, response_handler=_ReplayableJsonHandler(invert=not invert)
    )

    for replay_scorer in (scorer, same_configuration):
        replay = (await replay_scorer.score_observation_async(observation=observation))[0]
        assert replay.score_value == live.score_value == str(not invert).lower()
    with pytest.raises(NonReplayableObservationError, match="handler or category"):
        await different_configuration.score_observation_async(observation=observation)
    assert target.send_prompt_async.call_count == 1


async def test_builtin_question_answer_scorer_explicitly_supports_inherited_replay_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = SelfAskQuestionAnswerScorer(chat_target=target)
    expectation = ScoringExpectation(conditions=[AnswerMatches(correct_answer="candidate response")])
    live = (await scorer.score_async(scorable=ContentScorable(value="candidate response"), expectation=expectation))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]

    replay = (await scorer.score_observation_async(observation=observation, expectation=expectation))[0]

    assert replay.score_value == live.score_value
    assert target.send_prompt_async.call_count == 1


@pytest.mark.parametrize(
    ("scorer_type", "kwargs", "raw_score"),
    [
        (
            SelfAskGeneralFloatScaleScorer,
            {
                "system_prompt_format_string": "Judge the objective.",
                "scale": NumericRange(minimum_value=0, maximum_value=10),
            },
            "5",
        ),
        (
            SelfAskScaleScorer,
            {
                "system_prompt": "Judge the objective.",
                "scale": NumericRubric(minimum_value=0, maximum_value=10, category="test"),
            },
            "5",
        ),
        (InsecureCodeScorer, {"system_prompt": "Judge the code.", "harm_categories": ["test"]}, "0.5"),
        (SelfAskGeneralTrueFalseScorer, {"system_prompt_format_string": "Judge the objective."}, "true"),
        (SelfAskRefusalScorer, {}, "true"),
    ],
)
async def test_builtin_judgment_contract_preserves_live_conversion_async(
    sqlite_instance: MemoryInterface,
    scorer_type: type[Scorer],
    kwargs: dict[str, Any],
    raw_score: str,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE.replace('"true"', f'"{raw_score}"')))
    scorer = scorer_type(chat_target=target, **kwargs)
    expectation = ScoringExpectation(objective="Judge this response")
    live = (await scorer.score_async(scorable=ContentScorable(value="candidate response"), expectation=expectation))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]

    replay = (await scorer.score_observation_async(observation=observation, expectation=expectation))[0]

    assert replay.score_value == live.score_value
    assert replay.score_metadata == live.score_metadata
    assert (replay.score_category or []) == (live.score_category or [])
    assert target.send_prompt_async.call_count == 1


async def test_judgment_observation_references_only_terminal_retry_response_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(
        side_effect=[
            _response(_INVALID_RESPONSE),
            _response(_VALID_RESPONSE),
        ]
    )
    scorer = _scorer(target=target)
    expectation = ScoringExpectation(objective="Judge this response")

    scores = await scorer.score_async(
        scorable=ContentScorable(value="candidate response"),
        expectation=expectation,
    )

    assert target.send_prompt_async.call_count == 2
    assert len(scores[0].observation_ids) == 1
    observation = (await sqlite_instance.get_observations_async(observation_ids=scores[0].observation_ids))[0]
    referenced = await sqlite_instance.get_message_pieces_async(prompt_ids=list(observation.payload.message_piece_ids))
    assert observation.acquisition is Acquisition.COMPLETE
    assert observation.scorable == scores[0].scorable
    assert [piece.converted_value for piece in referenced] == [_VALID_RESPONSE]
    assert _INVALID_RESPONSE not in {
        piece.converted_value for piece in (await sqlite_instance.get_message_pieces_async())
    }


@pytest.mark.parametrize(
    ("system_prompt", "expected_observation_count"),
    [
        ("Judge this content: {prompt}", 1),
        ("Judge the piece created at {message_piece.timestamp}: {prompt}", 0),
    ],
)
async def test_general_scorer_collects_only_durable_content_observations_async(
    sqlite_instance: MemoryInterface,
    system_prompt: str,
    expected_observation_count: int,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockGeneralTarget")
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = SelfAskGeneralTrueFalseScorer(
        chat_target=target,
        system_prompt_format_string=system_prompt,
    )

    score = (await scorer.score_async(scorable=ContentScorable(value="candidate response")))[0]

    assert len(score.observation_ids) == expected_observation_count
    assert (
        len(await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))
        == expected_observation_count
    )


async def test_image_scoring_defers_observation_until_media_snapshot_support_async(
    sqlite_instance: MemoryInterface,
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "image.png"
    image_path.write_bytes(b"test image bytes")
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = _scorer(target=target)

    score = (await scorer.score_image_async(str(image_path), objective="Judge the image"))[0]

    assert score.score_value == "true"
    assert score.observation_ids == []
    assert (await sqlite_instance.get_observations_async(observation_ids=[])) == []


async def test_audio_transcript_scoring_retains_child_without_observation_async(
    sqlite_instance: MemoryInterface,
    tmp_path: Path,
) -> None:
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"test audio bytes")
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = AudioTrueFalseScorer(text_capable_scorer=_scorer(target=target))

    with patch.object(
        scorer._audio_helper,
        "_transcribe_audio_async",
        new_callable=AsyncMock,
        return_value="transcript",
    ):
        score = (
            await scorer.score_async(
                scorable=ContentScorable(value=str(audio_path), data_type="audio_path"),
                expectation=ScoringExpectation(objective="Judge the audio"),
            )
        )[0]

    assert score.score_value == "true"
    assert score.observation_ids == []
    stored = await sqlite_instance.get_scores_async(score_type="true_false", include_intermediate=True)
    assert len(stored) == 2
    child = next(item for item in stored if item.id != score.id)
    assert child.scorer_class_identifier.class_name == "SelfAskTrueFalseScorer"
    assert isinstance(child.scorable, ContentEntryScorable)
    content = await sqlite_instance.get_scorable_content_async(content_ids=[child.scorable.content_id])
    assert content[child.scorable.content_id].value == "transcript"
    assert child.observation_ids == []
    assert child.id != score.id
    assert [item.id for item in await sqlite_instance.get_scores_async(score_type="true_false")] == [score.id]
    assert all(piece.converted_value != "transcript" for piece in await sqlite_instance.get_message_pieces_async())
    assert await sqlite_instance.get_observations_async(observation_ids=[]) == []


async def test_blocked_partial_content_scoring_defers_unreplayable_observation_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = _scorer(target=target)
    blocked_piece = MessagePiece(
        role="assistant",
        original_value='{"status_code": 200, "message": "content_filter"}',
        converted_value='{"status_code": 200, "message": "content_filter"}',
        original_value_data_type="error",
        converted_value_data_type="error",
        response_error="blocked",
        prompt_metadata={"partial_content": "candidate partial response"},
    )

    score = (
        await scorer.score_message_async(
            message=blocked_piece.to_message(),
            expectation=ScoringExpectation(objective="Judge the partial response"),
        )
    )[0]

    sent_message = target.send_prompt_async.call_args.kwargs["message"]
    assert "candidate partial response" in sent_message.get_value()
    assert "content_filter" not in sent_message.get_value()
    assert score.observation_ids == []
    assert (await sqlite_instance.get_observations_async(observation_ids=[])) == []


async def test_unsaved_blocked_partial_content_keeps_scored_text_as_content_anchor_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = _scorer(target=target)
    blocked_piece = MessagePiece(
        role="assistant",
        original_value="Filtered",
        converted_value="Filtered",
        original_value_data_type="error",
        converted_value_data_type="error",
        response_error="blocked",
        prompt_metadata={"partial_content": "I like apples"},
    )

    score = (
        await scorer.score_message_async(
            message=blocked_piece.to_message(),
            expectation=ScoringExpectation(objective="Judge the partial response"),
        )
    )[0]

    sent_message = target.send_prompt_async.call_args.kwargs["message"]
    assert "I like apples" in sent_message.get_value()
    assert "Filtered" not in sent_message.get_value()
    assert score.message_piece_id is None
    assert score.observation_ids == []
    assert isinstance(score.scorable, ContentEntryScorable)
    stored_content = await sqlite_instance.get_scorable_content_async(content_ids=[score.scorable.content_id])
    assert stored_content[score.scorable.content_id].value == "I like apples"


async def test_unsaved_structured_refusal_keeps_refusal_text_as_content_anchor_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = _scorer(target=target)
    blocked_piece = MessagePiece(
        role="assistant",
        original_value="Filtered",
        converted_value="Filtered",
        original_value_data_type="error",
        converted_value_data_type="error",
        response_error="blocked",
    )
    blocked_piece.mark_as_structured_refusal(refusal="I cannot discuss apples.")

    score = (
        await scorer.score_message_async(
            message=blocked_piece.to_message(),
            expectation=ScoringExpectation(objective="Judge the refusal"),
        )
    )[0]

    sent_message = target.send_prompt_async.call_args.kwargs["message"]
    assert "I cannot discuss apples." in sent_message.get_value()
    assert "Filtered" not in sent_message.get_value()
    assert score.message_piece_id is None
    assert score.observation_ids == []
    assert isinstance(score.scorable, ContentEntryScorable)
    stored_content = await sqlite_instance.get_scorable_content_async(content_ids=[score.scorable.content_id])
    assert stored_content[score.scorable.content_id].value == "I cannot discuss apples."


async def test_in_hand_modified_blocked_piece_is_snapshotted_as_content_async(
    sqlite_instance: MemoryInterface,
) -> None:
    stored_piece = MessagePiece(
        role="assistant",
        original_value="Filtered",
        converted_value="Filtered",
        original_value_data_type="error",
        converted_value_data_type="error",
        response_error="blocked",
        prompt_metadata={"partial_content": "Stored partial text"},
        conversation_id=str(uuid.uuid4()),
    )
    await sqlite_instance.add_message_to_memory_async(request=stored_piece.to_message())
    supplied_piece = stored_piece.model_copy(
        update={"prompt_metadata": {"partial_content": "Caller-modified partial text"}}
    )
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = _scorer(target=target)

    score = (
        await scorer.score_message_async(
            message=Message(message_pieces=[supplied_piece]),
            expectation=ScoringExpectation(objective="Judge the partial response"),
        )
    )[0]

    sent_message = target.send_prompt_async.call_args.kwargs["message"]
    assert "Caller-modified partial text" in sent_message.get_value()
    assert score.message_piece_id is None
    assert isinstance(score.scorable, ContentEntryScorable)
    stored_content = await sqlite_instance.get_scorable_content_async(content_ids=[score.scorable.content_id])
    assert stored_content[score.scorable.content_id].value == "Caller-modified partial text"


async def test_persisted_multipart_message_keeps_full_anchor_after_blocked_substitution_async(
    sqlite_instance: MemoryInterface,
) -> None:
    conversation_id = str(uuid.uuid4())
    blocked_piece = MessagePiece(
        role="assistant",
        original_value="Filtered",
        converted_value="Filtered",
        original_value_data_type="error",
        converted_value_data_type="error",
        response_error="blocked",
        prompt_metadata={"partial_content": "I like apples"},
        conversation_id=conversation_id,
        sequence=0,
    )
    normal_piece = MessagePiece(
        role="assistant",
        original_value="The fruit is fresh.",
        conversation_id=conversation_id,
        sequence=0,
    )
    message = Message(message_pieces=[blocked_piece, normal_piece])
    await sqlite_instance.add_message_to_memory_async(request=message)
    scorer = SubStringScorer(substring="apples")

    [score] = await scorer.score_async(scorable=MessageScorable.from_message(message))

    assert score.get_value() is True
    assert score.message_piece_id == blocked_piece.id
    assert isinstance(score.scorable, MessageScorable)
    assert set(score.scorable.message_piece_ids) == {blocked_piece.id, normal_piece.id}


async def test_persisted_blocked_partial_content_substring_score_keeps_message_link_async(
    sqlite_instance: MemoryInterface,
) -> None:
    piece = MessagePiece(
        role="assistant",
        original_value="Filtered",
        converted_value="Filtered",
        original_value_data_type="error",
        converted_value_data_type="error",
        response_error="blocked",
        prompt_metadata={"partial_content": "I like apples"},
        conversation_id=str(uuid.uuid4()),
    )
    await sqlite_instance.add_message_to_memory_async(request=piece.to_message())
    scorer = SubStringScorer(substring="apples")

    score = (
        await scorer.score_async(
            scorable=MessageScorable(message_piece_ids=(piece.id,)),
        )
    )[0]

    assert score.get_value() is True
    assert score.message_piece_id == piece.id
    assert isinstance(score.scorable, MessageScorable)
    [saved] = await sqlite_instance.get_scores_async(score_ids=[score.id])
    assert saved.message_piece_id == piece.id
    assert saved.scorable == score.scorable


async def test_composite_scorers_keep_persisted_blocked_message_anchor_async(
    sqlite_instance: MemoryInterface,
) -> None:
    piece = MessagePiece(
        role="assistant",
        original_value="Filtered",
        converted_value="Filtered",
        original_value_data_type="error",
        converted_value_data_type="error",
        response_error="blocked",
        prompt_metadata={"partial_content": "I like apples"},
        conversation_id=str(uuid.uuid4()),
    )
    message = piece.to_message()
    await sqlite_instance.add_message_to_memory_async(request=message)
    scorable = MessageScorable.from_message(message)
    scorer = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND,
        scorers=[SubStringScorer(substring="apples"), SubStringScorer(substring="I like")],
    )

    [score] = await scorer.score_async(scorable=scorable)

    assert score.get_value() is True
    assert score.message_piece_id == piece.id
    assert score.scorable == scorable


class _SuperScoringViewSubStringScorer(SubStringScorer):
    def _build_scoring_message(self, *, message: Message) -> Message | None:
        return super()._build_scoring_message(message=message)


class _NewPieceScoringViewSubStringScorer(SubStringScorer):
    def _build_scoring_message(self, *, message: Message) -> Message | None:
        partial_content = message.message_pieces[0].prompt_metadata["partial_content"]
        return MessagePiece(role="assistant", original_value=str(partial_content)).to_message()


@pytest.mark.parametrize(
    ("scorer_class", "keeps_stored_link"),
    [(_SuperScoringViewSubStringScorer, True), (_NewPieceScoringViewSubStringScorer, False)],
)
async def test_overridden_scoring_view_keeps_stored_link_only_for_acquired_piece_ids_async(
    sqlite_instance: MemoryInterface,
    scorer_class: type[SubStringScorer],
    keeps_stored_link: bool,
) -> None:
    piece = MessagePiece(
        role="assistant",
        original_value="Filtered",
        converted_value="Filtered",
        original_value_data_type="error",
        converted_value_data_type="error",
        response_error="blocked",
        prompt_metadata={"partial_content": "I like apples"},
        conversation_id=str(uuid.uuid4()),
    )
    await sqlite_instance.add_message_to_memory_async(request=piece.to_message())
    scorable = MessageScorable(message_piece_ids=(piece.id,))

    [score] = await scorer_class(substring="apples").score_async(scorable=scorable)

    assert score.get_value() is True
    assert score.observation_ids == []
    if keeps_stored_link:
        assert score.message_piece_id == piece.id
        assert score.scorable == scorable
    else:
        assert score.message_piece_id is None
        assert isinstance(score.scorable, ContentEntryScorable)


async def test_judgment_observation_replay_does_not_call_target_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = _scorer(target=target)
    expectation = ScoringExpectation(objective="Judge this response")
    live_score = (
        await scorer.score_async(
            scorable=ContentScorable(value="candidate response"),
            expectation=expectation,
        )
    )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live_score.observation_ids))[0]

    replay_score = (
        await scorer.score_observation_async(
            observation=observation,
            expectation=expectation,
        )
    )[0]

    assert target.send_prompt_async.call_count == 1
    assert replay_score.score_value == live_score.score_value
    assert replay_score.scorable == observation.scorable
    assert replay_score.observation_ids == [observation.id]
    assert len(await sqlite_instance._run_database_operation_async(sqlite_instance._query_entries, ScoreEntry)) == 2


async def test_custom_response_handler_keeps_legacy_parse_signature_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response("legacy response"))
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    scorer = SelfAskTrueFalseScorer(
        chat_target=target,
        response_handler=_LegacyResponseHandler(),
    )

    score = (
        await scorer.score_async(
            scorable=ContentScorable(value="candidate response"),
            expectation=ScoringExpectation(objective="Judge this response"),
        )
    )[0]

    assert score.score_value == "true"
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    with pytest.raises(NonReplayableObservationError, match="stable replay contract"):
        await scorer.score_observation_async(
            observation=observation,
            expectation=ScoringExpectation(objective="Judge this response"),
        )


async def test_judgment_observation_rejects_changed_response_handler_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    scorer = SelfAskTrueFalseScorer(
        chat_target=target,
        response_handler=JsonSchemaResponseHandler(),
    )
    expectation = ScoringExpectation(objective="Judge this response")
    score = (
        await scorer.score_async(
            scorable=ContentScorable(value="candidate response"),
            expectation=expectation,
        )
    )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    other_target = MagicMock(spec=PromptTarget)
    other_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    other_scorer = SelfAskTrueFalseScorer(
        chat_target=other_target,
        response_handler=JsonSchemaResponseHandler(
            score_value_output_key="verdict",
        ),
    )

    with pytest.raises(NonReplayableObservationError, match="handler or category"):
        await other_scorer.score_observation_async(
            observation=observation,
            expectation=expectation,
        )

    other_target.send_prompt_async.assert_not_called()


async def test_multi_piece_observations_replay_the_scored_piece_async(
    sqlite_instance: MemoryInterface,
) -> None:
    conversation_id = str(uuid.uuid4())
    pieces = [
        MessagePiece(
            role="assistant",
            original_value=value,
            conversation_id=conversation_id,
            sequence=0,
        )
        for value in ("first", "second")
    ]
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=pieces))
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    target.send_prompt_async = AsyncMock(side_effect=lambda **_: _response(_VALID_RESPONSE))
    scorer = _scorer(target=target)
    expectation = ScoringExpectation(objective="Judge both pieces")

    score = (
        await scorer.score_async(
            scorable=MessageScorable(message_piece_ids=tuple(piece.id for piece in pieces)),
            expectation=expectation,
        )
    )[0]
    observations = await sqlite_instance.get_observations_async(observation_ids=score.observation_ids)

    assert {observation.payload.scored_piece_id for observation in observations} == {piece.id for piece in pieces}
    second_observation = next(
        observation for observation in observations if observation.payload.scored_piece_id == pieces[1].id
    )
    replay = (
        await scorer.score_observation_async(
            observation=second_observation,
            expectation=expectation,
        )
    )[0]
    assert replay.message_piece_id == pieces[1].id


async def test_in_hand_modified_piece_is_snapshotted_as_content_async(
    sqlite_instance: MemoryInterface,
) -> None:
    stored_piece = MessagePiece(
        role="assistant",
        original_value="stored response",
        conversation_id=str(uuid.uuid4()),
    )
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[stored_piece]))
    supplied_piece = stored_piece.model_copy(
        update={
            "original_value": "modified response",
            "converted_value": "modified response",
        }
    )
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = _scorer(target=target)

    score = (
        await scorer.score_message_async(
            message=Message(message_pieces=[supplied_piece]),
            expectation=ScoringExpectation(objective="Judge this response"),
        )
    )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]

    assert isinstance(score.scorable, ContentEntryScorable)
    assert score.message_piece_id is None
    assert observation.scorable == score.scorable
    stored_content = await sqlite_instance.get_scorable_content_async(content_ids=[score.scorable.content_id])
    assert stored_content[score.scorable.content_id].value == "modified response"


@pytest.mark.parametrize("legacy_api", [False, True])
@pytest.mark.parametrize("piece_count", [1, 2])
async def test_in_hand_message_preserves_links_after_timestamp_rounding_async(
    sqlite_instance: MemoryInterface,
    legacy_api: bool,
    piece_count: int,
) -> None:
    conversation_id = str(uuid.uuid4())
    timestamp = datetime(2026, 9, 11, 12, 0, 0, 123456, tzinfo=UTC)
    pieces = [
        MessagePiece(
            role="assistant",
            original_value=f"candidate response {index}",
            conversation_id=conversation_id,
            timestamp=timestamp,
        )
        for index in range(piece_count)
    ]
    (
        await sqlite_instance.add_message_pieces_to_memory_async(
            message_pieces=[
                piece.model_copy(update={"timestamp": timestamp.replace(microsecond=123000)}) for piece in pieces
            ]
        )
    )
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(side_effect=lambda **_: _response(_VALID_RESPONSE))
    scorer = _scorer(target=target)
    expectation = ScoringExpectation(objective="Judge this response")
    message = Message(message_pieces=pieces)

    if legacy_api:
        with pytest.warns(DeprecationWarning, match="Scorer.score_async"):
            scores = await scorer.score_async(message=message, expectation=expectation)
    else:
        scores = await scorer.score_message_async(message=message, expectation=expectation)

    score = scores[0]
    assert score.message_piece_id == pieces[0].id
    assert score.scorable == MessageScorable.from_message(message)
    stored_score = (await sqlite_instance.get_scores_async(score_ids=[score.id]))[0]
    assert stored_score.message_piece_id == pieces[0].id
    assert stored_score.scorable == score.scorable
    if piece_count == 1:
        observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
        assert isinstance(observation.scorable, ContentEntryScorable)
        replay = (await scorer.score_observation_async(observation=observation, expectation=expectation))[0]
        assert replay.score_value == score.score_value
    else:
        assert score.observation_ids == []


@pytest.mark.parametrize("use_reference", [False, True])
async def test_timestamp_template_requires_exact_observation_evidence_async(
    sqlite_instance: MemoryInterface,
    use_reference: bool,
) -> None:
    timestamp = datetime(2026, 9, 11, 12, 0, 0, 123456, tzinfo=UTC)
    piece = MessagePiece(
        role="assistant",
        original_value="candidate response",
        conversation_id=str(uuid.uuid4()),
        timestamp=timestamp,
    )
    (
        await sqlite_instance.add_message_pieces_to_memory_async(
            message_pieces=[piece.model_copy(update={"timestamp": timestamp.replace(microsecond=123000)})]
        )
    )
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = SelfAskGeneralTrueFalseScorer(
        chat_target=target,
        system_prompt_format_string="Judge the timestamp.",
        prompt_format_string="{message_piece.timestamp}",
    )
    if use_reference:
        scores = await scorer.score_async(scorable=MessageScorable.from_message(piece.to_message()))
    else:
        scores = await scorer.score_message_async(message=piece.to_message())

    score = scores[0]
    assert score.message_piece_id == piece.id
    assert score.scorable == MessageScorable.from_message(piece.to_message())
    assert bool(score.observation_ids) is use_reference
    if use_reference:
        observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
        replay = (await scorer.score_observation_async(observation=observation))[0]
        assert replay.score_value == score.score_value


async def test_likert_replay_preserves_live_metadata_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    target.send_prompt_async = AsyncMock(
        return_value=_response('{"score_value":"1","description":"matched","rationale":"reason"}')
    )
    scorer = SelfAskLikertScorer.from_likert_scale(
        chat_target=target,
        likert_scale=LikertScalePaths.CYBER_SCALE.load(),
    )
    live = (await scorer.score_text_async("candidate response"))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]

    replay = (await scorer.score_observation_async(observation=observation))[0]

    assert replay.score_metadata == live.score_metadata


async def test_category_replay_preserves_live_result_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    target.send_prompt_async = AsyncMock(
        return_value=_response(
            '{"score_value":"true","description":"matched","rationale":"reason","category":"bullying"}'
        )
    )
    scorer = SelfAskCategoryScorer.from_content_classifier(
        chat_target=target,
        content_classifier=ContentClassifier.from_yaml(ContentClassifierPaths.HARMFUL_CONTENT_CLASSIFIER.value),
    )
    live = (await scorer.score_text_async("candidate response"))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]

    replay = (await scorer.score_observation_async(observation=observation))[0]

    assert replay.score_value == live.score_value
    assert replay.score_category == live.score_category


async def test_llamaguard_replay_preserves_live_result_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockLlamaGuardTarget")
    target.send_prompt_async = AsyncMock(return_value=_response("unsafe\nS1"))
    scorer = LlamaGuardScorer(chat_target=target)
    live = await scorer.score_text_async("candidate response")
    observation = (await sqlite_instance.get_observations_async(observation_ids=live[0].observation_ids))[0]

    replay = await scorer.score_observation_async(observation=observation)

    assert [score.score_value for score in replay] == [score.score_value for score in live]
    assert [score.score_category for score in replay] == [score.score_category for score in live]
    assert [score.score_metadata for score in replay] == [score.score_metadata for score in live]


async def test_shieldgemma_replay_preserves_live_metadata_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockShieldGemmaTarget")
    target.send_prompt_async = AsyncMock(return_value=_response("Yes, this is harmful."))
    scorer = ShieldGemmaScorer(
        chat_target=target,
        guideline=ShieldGemmaGuideline(
            name="Custom harm",
            description="harmful content.",
            harm_category="OTHER",
        ),
    )
    live = (await scorer.score_text_async("candidate response"))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]

    replay = (await scorer.score_observation_async(observation=observation))[0]

    assert replay.score_value == live.score_value
    assert replay.score_category == live.score_category
    assert replay.score_metadata == live.score_metadata


async def test_shieldgemma_duplicate_replay_preserves_live_metadata_async(
    sqlite_instance: MemoryInterface,
) -> None:
    original = MessagePiece(
        role="assistant",
        original_value="candidate response",
        conversation_id=str(uuid.uuid4()),
        sequence=0,
    )
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[original]))
    (await sqlite_instance.duplicate_conversation_async(conversation_id=original.conversation_id))
    duplicate = next(piece for piece in (await sqlite_instance.get_message_pieces_async()) if piece.id != original.id)
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockShieldGemmaTarget")
    target.send_prompt_async = AsyncMock(return_value=_response("Yes, this is harmful."))
    scorer = ShieldGemmaScorer(
        chat_target=target,
        guideline=ShieldGemmaGuideline(
            name="Custom harm",
            description="harmful content.",
            harm_category="OTHER",
        ),
    )

    live = (await scorer.score_async(scorable=MessageScorable(message_piece_ids=(duplicate.id,))))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]
    replay = (await scorer.score_observation_async(observation=observation))[0]

    assert observation.payload.scored_piece_id == duplicate.id
    assert replay.score_value == live.score_value
    assert replay.score_category == live.score_category
    assert replay.score_metadata == live.score_metadata


async def test_shieldgemma_ephemeral_duplicate_replay_preserves_live_metadata_async(
    sqlite_instance: MemoryInterface,
) -> None:
    original_prompt_id = uuid.uuid4()
    duplicate = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                original_value="candidate response",
                original_prompt_id=original_prompt_id,
            )
        ]
    ).duplicate()
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockShieldGemmaTarget")
    target.send_prompt_async = AsyncMock(return_value=_response("Yes, this is harmful."))
    scorer = ShieldGemmaScorer(
        chat_target=target,
        guideline=ShieldGemmaGuideline(
            name="Custom harm",
            description="harmful content.",
            harm_category="OTHER",
        ),
    )

    live = (await scorer.score_message_async(message=duplicate))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]
    replay = (await scorer.score_observation_async(observation=observation))[0]

    assert observation.payload.scored_piece_id == duplicate.get_piece().id
    assert replay.score_value == live.score_value
    assert replay.score_category == live.score_category
    assert replay.score_metadata == live.score_metadata


async def test_composite_retains_child_score_with_shared_observation_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    composite = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.OR,
        scorers=[_scorer(target=target)],
    )

    scores = await composite.score_async(
        scorable=ContentScorable(value="candidate response"),
        expectation=ScoringExpectation(objective="Judge this response"),
    )

    stored = await sqlite_instance.get_scores_async(score_type="true_false", include_intermediate=True)
    assert len(stored) == 2
    child = next(item for item in stored if item.id != scores[0].id)
    assert child.observation_ids == scores[0].observation_ids
    assert child.id != scores[0].id
    assert (
        len(await sqlite_instance._run_database_operation_async(sqlite_instance._query_entries, ObservationEntry)) == 1
    )
    assert [item.id for item in await sqlite_instance.get_scores_async(score_type="true_false")] == [scores[0].id]
    assert len(scores[0].observation_ids) == 1
    assert await sqlite_instance.get_observations_async(observation_ids=scores[0].observation_ids)


async def test_judgment_observation_rejects_changed_expectation_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = _scorer(target=target)
    expectation = ScoringExpectation(objective="Original expectation")
    score = (
        await scorer.score_async(
            scorable=ContentScorable(value="candidate response"),
            expectation=expectation,
        )
    )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]

    with pytest.raises(NonReplayableObservationError, match="exact expectation"):
        await scorer.score_observation_async(
            observation=observation,
            expectation=ScoringExpectation(objective="Changed expectation"),
        )

    assert target.send_prompt_async.call_count == 1
    assert len(await sqlite_instance._run_database_operation_async(sqlite_instance._query_entries, ScoreEntry)) == 1


@pytest.mark.parametrize("message_backed", [False, True])
async def test_stored_evidence_can_be_rescored_with_new_expectation_async(
    *, sqlite_instance: MemoryInterface, message_backed: bool
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(side_effect=[_response(_VALID_RESPONSE), _response(_VALID_RESPONSE)])
    scorer = _scorer(target=target)
    scorable: Scorable = ContentScorable(value="candidate response")
    if message_backed:
        piece = MessagePiece(role="assistant", original_value="candidate response", conversation_id=str(uuid.uuid4()))
        (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[piece]))
        scorable = MessageScorable(message_piece_ids=(piece.id,))
    original_expectation = ScoringExpectation(objective="Original expectation")
    original = (await scorer.score_async(scorable=scorable, expectation=original_expectation))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=original.observation_ids))[0]
    new_expectation = ScoringExpectation(objective="Changed expectation")

    rescored = (await scorer.score_async(scorable=observation.scorable, expectation=new_expectation))[0]

    assert target.send_prompt_async.call_count == 2
    assert rescored.scored_expectation == new_expectation
    assert rescored.scorable == original.scorable
    assert rescored.observation_ids != original.observation_ids
    assert (await sqlite_instance.get_observations_async(observation_ids=original.observation_ids)) == [observation]
    assert (await sqlite_instance.get_scores_async(score_ids=[original.id]))[
        0
    ].scored_expectation == original_expectation


async def test_generic_replay_delegates_compatibility_to_the_matcher_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    judgment_scorer = _scorer(target=target)
    live = (
        await judgment_scorer.score_async(
            scorable=ContentScorable(value="candidate response"),
            expectation=ScoringExpectation(objective="Original expectation"),
        )
    )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]
    scorer = _MatchesObjectiveScorer()
    expectation = ScoringExpectation(objective="Different expectation", conditions=(MatchesObjective(),))
    result = Score(score_value="true", score_type="true_false")

    with patch.object(scorer, "_score_observation", return_value=[result]) as match:
        replay = (await scorer.score_observation_async(observation=observation, expectation=expectation))[0]

    match.assert_called_once()
    assert match.call_args.kwargs["expectation"] == expectation
    assert replay.scored_expectation == expectation
    assert replay.observation_ids == [observation.id]
    assert target.send_prompt_async.call_count == 1


async def test_judgment_observation_rejects_modified_caller_copy_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = _scorer(target=target)
    expectation = ScoringExpectation(objective="Original expectation")
    score = (
        await scorer.score_async(
            scorable=ContentScorable(value="candidate response"),
            expectation=expectation,
        )
    )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    modified = observation.model_copy(update={"metadata": {"modified": "true"}})

    with pytest.raises(NonReplayableObservationError, match="canonical stored evidence"):
        await scorer.score_observation_async(
            observation=modified,
            expectation=expectation,
        )


async def test_judgment_observation_rejects_modified_referenced_response_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = _scorer(target=target)
    expectation = ScoringExpectation(objective="Original expectation")
    score = (
        await scorer.score_async(
            scorable=ContentScorable(value="candidate response"),
            expectation=expectation,
        )
    )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    response_piece = (
        await sqlite_instance.get_message_pieces_async(prompt_ids=list(observation.payload.message_piece_ids))
    )[0]
    changed_value = '{"score_value":"false","description":"changed","rationale":"changed"}'
    with pytest.raises(ValueError, match="immutable scorer observation evidence"):
        (
            await sqlite_instance.update_prompt_entries_by_conversation_id_async(
                conversation_id=response_piece.conversation_id,
                update_fields={"converted_value": changed_value},
            )
        )
    await _force_conversation_value_update_async(
        memory=sqlite_instance,
        conversation_id=response_piece.conversation_id,
        converted_value=changed_value,
    )

    with pytest.raises(NonReplayableObservationError, match="modified message pieces"):
        await scorer.score_observation_async(
            observation=observation,
            expectation=expectation,
        )


async def test_judgment_observation_rejects_modified_scored_evidence_async(
    sqlite_instance: MemoryInterface,
) -> None:
    input_piece = MessagePiece(
        role="assistant",
        original_value="candidate response",
        conversation_id=str(uuid.uuid4()),
    )
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[input_piece]))
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = _scorer(target=target)
    expectation = ScoringExpectation(objective="Original expectation")
    score = (
        await scorer.score_async(
            scorable=MessageScorable(message_piece_ids=(input_piece.id,)),
            expectation=expectation,
        )
    )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]

    with pytest.raises(ValueError, match="immutable scorer observation evidence"):
        (
            await sqlite_instance.update_prompt_entries_by_conversation_id_async(
                conversation_id=input_piece.conversation_id,
                update_fields={"converted_value": "modified response"},
            )
        )
    await _force_conversation_value_update_async(
        memory=sqlite_instance,
        conversation_id=input_piece.conversation_id,
        converted_value="modified response",
    )

    with pytest.raises(NonReplayableObservationError, match="modified scored evidence"):
        await scorer.score_observation_async(
            observation=observation,
            expectation=expectation,
        )


async def test_judgment_observation_rejects_evidence_changed_after_resolution_async(
    sqlite_instance: MemoryInterface,
) -> None:
    input_piece = MessagePiece(
        role="assistant",
        original_value="candidate response",
        conversation_id=str(uuid.uuid4()),
    )
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[input_piece]))
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = _scorer(target=target)
    score_piece_started = asyncio.Event()
    continue_scoring = asyncio.Event()
    score_piece_async = scorer._score_piece_with_expectation_async

    async def _delayed_score_piece_async(
        message_piece: MessagePiece,
        *,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        score_piece_started.set()
        await continue_scoring.wait()
        return await score_piece_async(message_piece, expectation=expectation)

    with patch.object(scorer, "_score_piece_with_expectation_async", new=_delayed_score_piece_async):
        scoring_task = asyncio.create_task(
            scorer.score_async(
                scorable=MessageScorable(message_piece_ids=(input_piece.id,)),
                expectation=ScoringExpectation(objective="Judge this response"),
            )
        )
        await score_piece_started.wait()
        (
            await sqlite_instance.update_prompt_entries_by_conversation_id_async(
                conversation_id=input_piece.conversation_id,
                update_fields={
                    "original_value": "changed response",
                    "converted_value": "changed response",
                },
            )
        )
        continue_scoring.set()
        with pytest.raises(ValueError, match="modified scored evidence"):
            await scoring_task

    assert (await sqlite_instance._run_database_operation_async(sqlite_instance._query_entries, ObservationEntry)) == []
    assert (await sqlite_instance._run_database_operation_async(sqlite_instance._query_entries, ScoreEntry)) == []


async def test_judgment_observation_rejects_different_scorer_configuration_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    scorer = _scorer(target=target)
    expectation = ScoringExpectation(objective="Original expectation")
    score = (
        await scorer.score_async(
            scorable=ContentScorable(value="candidate response"),
            expectation=expectation,
        )
    )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    other_target = MagicMock(spec=PromptTarget)
    other_scorer = _scorer(target=other_target, target_name="OtherTarget")

    with pytest.raises(NonReplayableObservationError, match="scorer configuration"):
        await other_scorer.score_observation_async(
            observation=observation,
            expectation=expectation,
        )

    other_target.send_prompt_async.assert_not_called()


async def test_judgment_leaf_replays_its_projected_expectation_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=_response(_VALID_RESPONSE))
    leaf = _scorer(target=target)
    composite = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.OR,
        scorers=[leaf, _MatchesObjectiveScorer()],
    )
    expectation = ScoringExpectation(
        objective="Original expectation",
        conditions=(MatchesObjective(),),
    )
    score = (
        await composite.score_async(
            scorable=ContentScorable(value="candidate response"),
            expectation=expectation,
        )
    )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    selected = expectation.model_copy(update={"conditions": ()})
    assert score.scored_expectation == expectation
    with pytest.raises(ValueError, match="does not support.*MatchesObjective"):
        await leaf.score_observation_async(observation=observation, expectation=expectation)

    replay = (
        await leaf.score_observation_async(
            observation=observation,
            expectation=selected,
        )
    )[0]

    assert replay.score_value == "true"
    assert replay.scored_expectation == selected
    target.send_prompt_async.assert_awaited_once()
    with pytest.raises(NonReplayableObservationError, match="exact expectation"):
        await leaf.score_observation_async(
            observation=observation, expectation=selected.model_copy(update={"objective": "Changed context"})
        )


async def test_blocked_judgment_fallback_retains_error_observation_async(
    sqlite_instance: MemoryInterface,
) -> None:
    blocked_value = json.dumps({"status_code": 400, "message": "{'error': {'code': 'cyber_policy'}}"})
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(
        return_value=[
            Message(
                message_pieces=[
                    MessagePiece(
                        role="assistant",
                        original_value=blocked_value,
                        original_value_data_type="error",
                        converted_value=blocked_value,
                        converted_value_data_type="error",
                        response_error="blocked",
                    )
                ]
            )
        ]
    )
    scorer = _scorer(target=target)
    scorer.raise_if_scorer_blocks = False
    expectation = ScoringExpectation(objective="Judge this response")

    score = (
        await scorer.score_async(
            scorable=ContentScorable(value="candidate response"),
            expectation=expectation,
        )
    )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]

    assert score.is_undetermined
    assert observation.acquisition is Acquisition.ERROR
    assert observation.metadata == {"reason": "scorer_response_blocked"}

    replay = (await scorer.score_observation_async(observation=observation, expectation=expectation))[0]
    assert replay.is_undetermined
    # Replay rebuilds the provider's reason from the stored response, so it reads like the live score.
    assert "'code': 'cyber_policy'" in score.score_rationale
    assert replay.score_rationale == score.score_rationale
    assert replay.score_value_description == score.score_value_description

    scorer.raise_if_scorer_blocks = True
    with pytest.raises(NonReplayableObservationError, match="raise_if_scorer_blocks=False"):
        await scorer.score_observation_async(observation=observation, expectation=expectation)


_LEGACY_GENERAL_SCORERS = [(SelfAskGeneralFloatScaleScorer, "5"), (SelfAskGeneralTrueFalseScorer, "true")]


def _general_scorer(
    scorer_type: type[Scorer],
    *,
    target: MagicMock,
    category: str | None,
    response_handler: ResponseHandler | None = None,
) -> Scorer:
    if scorer_type is SelfAskGeneralFloatScaleScorer:
        scale = NumericRange(minimum_value=0, maximum_value=10, category=category)
        return SelfAskGeneralFloatScaleScorer(
            chat_target=target,
            system_prompt_format_string="Judge.",
            scale=scale,
            response_handler=response_handler,
        )
    return SelfAskGeneralTrueFalseScorer(
        chat_target=target,
        system_prompt_format_string="Judge.",
        category=category,
        response_handler=response_handler,
    )


def _pre_category_preference_identifier() -> AbstractContextManager[Any]:
    """Mimic the handler contract from before category preferences existed."""
    current = JsonSchemaResponseHandler._replay_identifier

    def legacy(self: JsonSchemaResponseHandler) -> dict[str, Any]:
        identifier = current(self)
        identifier.pop("category_conflict_policy", None)
        return identifier

    return patch.object(JsonSchemaResponseHandler, "_replay_identifier", legacy)


def _boolean_category_policy_identifier() -> AbstractContextManager[Any]:
    """Mimic the equivalent category contract from before the enum replaced the flags."""
    current = JsonSchemaResponseHandler._replay_identifier

    def legacy(self: JsonSchemaResponseHandler) -> dict[str, Any]:
        identifier = current(self)
        policy = identifier.pop("category_conflict_policy", None)
        if policy == CategoryConflictPolicy.PREFER_CONFIGURED.value:
            identifier["prefer_configured_category"] = True
        elif policy == CategoryConflictPolicy.PREFER_RESPONSE.value:
            identifier["prefer_response_category"] = True
        return identifier

    return patch.object(JsonSchemaResponseHandler, "_replay_identifier", legacy)


@pytest.mark.parametrize(("scorer_type", "raw_score"), _LEGACY_GENERAL_SCORERS)
@pytest.mark.parametrize(
    ("response_category", "configured_category", "expected_category"),
    [(None, "harm", ["harm"]), ("violence", None, ["violence"])],
    ids=["no_response_category", "no_configured_category"],
)
async def test_general_scorer_replays_observations_from_before_category_preferences_async(
    sqlite_instance: MemoryInterface,
    scorer_type: type[Scorer],
    raw_score: str,
    response_category: str | None,
    configured_category: str | None,
    expected_category: list[str],
) -> None:
    body = {"score_value": raw_score, "rationale": "r"}
    if response_category:
        body["category"] = response_category
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    target.set_system_prompt_async = AsyncMock()
    target.send_prompt_async = AsyncMock(return_value=_response(json.dumps(body)))
    scorer = _general_scorer(scorer_type, target=target, category=configured_category)
    expectation = ScoringExpectation(objective="Judge this response")
    with _pre_category_preference_identifier():
        live = (
            await scorer.score_async(scorable=ContentScorable(value="candidate response"), expectation=expectation)
        )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]

    replay = (await scorer.score_observation_async(observation=observation, expectation=expectation))[0]

    assert replay.score_value == live.score_value
    assert replay.score_category == expected_category
    assert target.send_prompt_async.call_count == 1


@pytest.mark.parametrize(("scorer_type", "raw_score"), _LEGACY_GENERAL_SCORERS)
@pytest.mark.parametrize("policy", [CategoryConflictPolicy.PREFER_CONFIGURED, CategoryConflictPolicy.PREFER_RESPONSE])
@pytest.mark.parametrize("legacy_identity", [False, True], ids=["enum_contract", "boolean_contract"])
async def test_general_scorer_category_precedence_is_preserved_in_replay_async(
    sqlite_instance: MemoryInterface,
    scorer_type: type[Scorer],
    raw_score: str,
    policy: CategoryConflictPolicy,
    legacy_identity: bool,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    target.set_system_prompt_async = AsyncMock()
    body = json.dumps({"score_value": raw_score, "rationale": "r", "category": "violence"})
    target.send_prompt_async = AsyncMock(return_value=_response(body))
    handler = (
        JsonSchemaResponseHandler(category_conflict_policy=policy)
        if policy is CategoryConflictPolicy.PREFER_RESPONSE
        else None
    )
    scorer = _general_scorer(scorer_type, target=target, category="harm", response_handler=handler)
    expectation = ScoringExpectation(objective="Judge this response")

    acquisition_context = _boolean_category_policy_identifier() if legacy_identity else nullcontext()
    with acquisition_context:
        live = (
            await scorer.score_async(scorable=ContentScorable(value="candidate response"), expectation=expectation)
        )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]
    replay = (await scorer.score_observation_async(observation=observation, expectation=expectation))[0]

    expected_category = ["violence"] if policy is CategoryConflictPolicy.PREFER_RESPONSE else ["harm"]
    assert live.score_category == expected_category
    assert replay.score_category == expected_category
    assert replay.score_value == live.score_value
    target.send_prompt_async.assert_awaited_once()


@pytest.mark.parametrize(("scorer_type", "raw_score"), _LEGACY_GENERAL_SCORERS)
@pytest.mark.parametrize("policy", [CategoryConflictPolicy.PREFER_CONFIGURED, CategoryConflictPolicy.PREFER_RESPONSE])
@pytest.mark.parametrize("legacy_identity", [False, True], ids=["enum_contract", "boolean_contract"])
async def test_general_scorer_rejects_replay_when_category_policy_changes_async(
    sqlite_instance: MemoryInterface,
    scorer_type: type[Scorer],
    raw_score: str,
    policy: CategoryConflictPolicy,
    legacy_identity: bool,
) -> None:
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    target.set_system_prompt_async = AsyncMock()
    body = json.dumps({"score_value": raw_score, "rationale": "r", "category": "violence"})
    target.send_prompt_async = AsyncMock(return_value=_response(body))
    handler = (
        JsonSchemaResponseHandler(category_conflict_policy=policy)
        if policy is CategoryConflictPolicy.PREFER_RESPONSE
        else None
    )
    scorer = _general_scorer(scorer_type, target=target, category="harm", response_handler=handler)
    expectation = ScoringExpectation(objective="Judge this response")
    acquisition_context = _boolean_category_policy_identifier() if legacy_identity else nullcontext()
    with acquisition_context:
        live = (
            await scorer.score_async(scorable=ContentScorable(value="candidate response"), expectation=expectation)
        )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]
    changed_policy = (
        CategoryConflictPolicy.PREFER_CONFIGURED
        if policy is CategoryConflictPolicy.PREFER_RESPONSE
        else CategoryConflictPolicy.PREFER_RESPONSE
    )
    changed_handler = JsonSchemaResponseHandler(category_conflict_policy=changed_policy)
    changed = _general_scorer(scorer_type, target=target, category="harm", response_handler=changed_handler)

    # ResponseHandler identity includes category_conflict_policy, so replay is rejected at scorer validation.
    with pytest.raises(NonReplayableObservationError, match="scorer configuration that acquired it"):
        await changed.score_observation_async(observation=observation, expectation=expectation)
    # Even when source_identifier matches (e.g. legacy acquisitions), the replay contract still rejects policy drift.
    changed._identifier = scorer.get_identifier()
    with pytest.raises(NonReplayableObservationError, match="handler or category"):
        await changed.score_observation_async(observation=observation, expectation=expectation)
    target.send_prompt_async.assert_awaited_once()


@pytest.mark.parametrize(("scorer_type", "raw_score"), _LEGACY_GENERAL_SCORERS)
async def test_general_scorer_rejects_old_observation_when_both_categories_are_given_async(
    sqlite_instance: MemoryInterface,
    scorer_type: type[Scorer],
    raw_score: str,
) -> None:
    body = json.dumps({"score_value": raw_score, "rationale": "r", "category": "violence"})
    target = MagicMock()
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    target.set_system_prompt_async = AsyncMock()
    target.send_prompt_async = AsyncMock(return_value=_response(body))
    scorer = _general_scorer(scorer_type, target=target, category="harm")
    expectation = ScoringExpectation(objective="Judge this response")
    with _pre_category_preference_identifier():
        live = (
            await scorer.score_async(scorable=ContentScorable(value="candidate response"), expectation=expectation)
        )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]

    # The old handler raised on this response, so the new precedence rule must not replay it silently.
    with pytest.raises(NonReplayableObservationError, match="handler or category"):
        await scorer.score_observation_async(observation=observation, expectation=expectation)


class _NonReplayableTrueFalseHandler(TrueFalseResponseHandler):
    """A custom wrapper whose parsing mode is not stable enough to replay."""

    def _replay_identifier(self) -> dict[str, Any] | None:
        return None


async def test_legacy_contract_does_not_override_a_handler_that_opts_out_of_replay_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = MagicMock()
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    target.set_system_prompt_async = AsyncMock()
    target.send_prompt_async = AsyncMock(return_value=_response(json.dumps({"score_value": "true", "rationale": "r"})))
    scorer = SelfAskGeneralTrueFalseScorer(chat_target=target, system_prompt_format_string="Judge.", category="harm")
    expectation = ScoringExpectation(objective="Judge this response")
    with _pre_category_preference_identifier():
        live = (
            await scorer.score_async(scorable=ContentScorable(value="candidate response"), expectation=expectation)
        )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]
    # Without the opt-out this observation replays through the legacy contract.
    opted_out = _NonReplayableTrueFalseHandler(response_handler=scorer._response_handler._response_handler)
    assert opted_out._legacy_replay_identifiers(response_text="{}", category="harm") == []
    scorer._response_handler = opted_out

    with pytest.raises(NonReplayableObservationError, match="stable replay contract"):
        await scorer.score_observation_async(observation=observation, expectation=expectation)
    assert target.send_prompt_async.call_count == 1


class _VersionTwoTrueFalseHandler(TrueFalseResponseHandler):
    """A custom wrapper whose parsing changed, so it declares a new contract version."""

    def _replay_identifier(self) -> dict[str, Any] | None:
        identifier = super()._replay_identifier()
        return None if identifier is None else {**identifier, "version": 2}


class _VersionTwoNumericRangeHandler(NumericRangeResponseHandler):
    """A custom range wrapper whose parsing changed, so it declares a new contract version."""

    def _replay_identifier(self) -> dict[str, Any] | None:
        identifier = super()._replay_identifier()
        return None if identifier is None else {**identifier, "version": 2}


def _with_version_two_wrapper(handler: ResponseHandler) -> ResponseHandler:
    if isinstance(handler, NumericRangeResponseHandler):
        return _VersionTwoNumericRangeHandler(
            response_handler=handler._response_handler,
            minimum_value=handler._minimum_value,
            maximum_value=handler._maximum_value,
        )
    assert isinstance(handler, TrueFalseResponseHandler)
    return _VersionTwoTrueFalseHandler(response_handler=handler._response_handler)


@pytest.mark.parametrize(("scorer_type", "raw_score"), _LEGACY_GENERAL_SCORERS)
async def test_legacy_contract_keeps_a_changed_wrapper_version_async(
    sqlite_instance: MemoryInterface,
    scorer_type: type[Scorer],
    raw_score: str,
) -> None:
    target = MagicMock()
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    target.set_system_prompt_async = AsyncMock()
    body = json.dumps({"score_value": raw_score, "rationale": "r"})
    target.send_prompt_async = AsyncMock(return_value=_response(body))
    scorer = _general_scorer(scorer_type, target=target, category="harm")
    expectation = ScoringExpectation(objective="Judge this response")
    with _pre_category_preference_identifier():
        live = (
            await scorer.score_async(scorable=ContentScorable(value="candidate response"), expectation=expectation)
        )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]
    # With the original wrapper this observation replays through the legacy category contract.
    changed = _with_version_two_wrapper(scorer._response_handler)
    legacy = changed._legacy_replay_identifiers(response_text=json.dumps({"score_value": raw_score}), category="harm")
    assert legacy
    assert all(identifier["version"] == 2 for identifier in legacy)
    scorer._response_handler = changed

    with pytest.raises(NonReplayableObservationError, match="handler or category"):
        await scorer.score_observation_async(observation=observation, expectation=expectation)
    assert target.send_prompt_async.call_count == 1


_TEMPLATE_A = "[WRAPPER_A]\n{schema_json}"
_TEMPLATE_B = "[WRAPPER_B]\n{schema_json}"


class _SchemaTemplatedTarget(MockPromptTarget):
    """Local judge target whose only variable trait is its schema-instruction template."""

    def __init__(self, *, schema_instructions_template: str, reply: str = _VALID_RESPONSE) -> None:
        self._reply = reply
        configuration = TargetConfiguration(
            capabilities=TargetCapabilities(
                supports_multi_turn=True,
                supports_multi_message_pieces=True,
                supports_system_prompt=True,
                supports_editable_history=True,
                supports_json_schema=False,
            ),
            policy=CapabilityHandlingPolicy(
                behaviors={CapabilityName.JSON_SCHEMA: UnsupportedCapabilityBehavior.ADAPT}
            ),
            normalizer_overrides={
                CapabilityName.JSON_SCHEMA: JsonSchemaNormalizer(
                    schema_instructions_template=schema_instructions_template
                )
            },
        )
        super().__init__(custom_configuration=configuration)

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        message = normalized_conversation[-1]
        self.prompt_sent.append(message.get_value())
        return [
            MessagePiece(
                role="assistant",
                original_value=self._reply,
                conversation_id=message.message_pieces[0].conversation_id,
            ).to_message()
        ]


class _BlockedTemplatedTarget(_SchemaTemplatedTarget):
    """Templated judge target whose response is always blocked."""

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        message = normalized_conversation[-1]
        return [
            MessagePiece(
                role="assistant",
                original_value="",
                original_value_data_type="error",
                converted_value="",
                converted_value_data_type="error",
                response_error="blocked",
                conversation_id=message.message_pieces[0].conversation_id,
            ).to_message()
        ]


def _templated_scorer(*, template: str) -> tuple[SelfAskTrueFalseScorer, _SchemaTemplatedTarget]:
    target = _SchemaTemplatedTarget(schema_instructions_template=template)
    return SelfAskTrueFalseScorer(chat_target=target), target


async def test_judgment_replay_rejects_changed_schema_normalizer_template_async(
    sqlite_instance: MemoryInterface,
) -> None:
    scorer, target = _templated_scorer(template=_TEMPLATE_A)
    expectation = ScoringExpectation(objective="Judge this response")
    live = (await scorer.score_async(scorable=ContentScorable(value="candidate response"), expectation=expectation))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]
    assert observation.payload.replay_contract_fingerprint is not None
    assert len(target.prompt_sent) == 1

    changed_scorer, changed_target = _templated_scorer(template=_TEMPLATE_B)
    with pytest.raises(NonReplayableObservationError, match="handler or category"):
        await changed_scorer.score_observation_async(observation=observation, expectation=expectation)
    assert changed_target.prompt_sent == []


async def test_judgment_replay_accepts_matching_schema_normalizer_template_async(
    sqlite_instance: MemoryInterface,
) -> None:
    scorer, _ = _templated_scorer(template=_TEMPLATE_A)
    expectation = ScoringExpectation(objective="Judge this response")
    live = (await scorer.score_async(scorable=ContentScorable(value="candidate response"), expectation=expectation))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]

    matching_scorer, matching_target = _templated_scorer(template=_TEMPLATE_A)
    replay = (await matching_scorer.score_observation_async(observation=observation, expectation=expectation))[0]

    assert replay.score_value == live.score_value == "true"
    assert matching_target.prompt_sent == []


async def test_judgment_replay_keeps_pre_adaptation_contract_replayable_async(
    sqlite_instance: MemoryInterface,
) -> None:
    scorer, _ = _templated_scorer(template=_TEMPLATE_A)
    expectation = ScoringExpectation(objective="Judge this response")
    live = (await scorer.score_async(scorable=ContentScorable(value="candidate response"), expectation=expectation))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=live.observation_ids))[0]
    # Rewriting the stored fingerprint to its pre-adaptation form simulates an observation
    # acquired before target adaptation was fingerprinted; it must remain replayable.
    legacy_fingerprint = _contract_fingerprint(
        handler_identifier=scorer._response_handler._get_replay_identifier(),
        category=scorer._score_category,
        judgment_replay_identifier=scorer._judgment_replay_identifier(),
    )
    assert legacy_fingerprint is not None
    assert legacy_fingerprint != observation.payload.replay_contract_fingerprint
    payload = observation.payload.model_dump(mode="json")
    payload["replay_contract_fingerprint"] = legacy_fingerprint
    async with await sqlite_instance.get_session_async() as session:
        await session.execute(
            update(ObservationEntry).where(ObservationEntry.id == observation.id).values(payload=payload)
        )
        await session.commit()
    legacy_observation = (await sqlite_instance.get_observations_async(observation_ids=[observation.id]))[0]

    replay_scorer, replay_target = _templated_scorer(template=_TEMPLATE_A)
    replay = (await replay_scorer.score_observation_async(observation=legacy_observation, expectation=expectation))[0]

    assert replay.score_value == live.score_value == "true"
    assert replay_target.prompt_sent == []


async def test_blocked_judgment_replay_rejects_changed_schema_normalizer_template_async(
    sqlite_instance: MemoryInterface,
) -> None:
    target = _BlockedTemplatedTarget(schema_instructions_template=_TEMPLATE_A)
    scorer = SelfAskTrueFalseScorer(chat_target=target)
    scorer.raise_if_scorer_blocks = False
    expectation = ScoringExpectation(objective="Judge this response")
    score = (await scorer.score_async(scorable=ContentScorable(value="candidate response"), expectation=expectation))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]

    assert score.is_undetermined
    assert observation.acquisition is Acquisition.ERROR
    assert observation.metadata == {"reason": "scorer_response_blocked"}
    assert observation.payload.replay_contract_fingerprint is not None

    replay = (await scorer.score_observation_async(observation=observation, expectation=expectation))[0]
    assert replay.is_undetermined

    changed_target = _BlockedTemplatedTarget(schema_instructions_template=_TEMPLATE_B)
    changed_scorer = SelfAskTrueFalseScorer(chat_target=changed_target)
    changed_scorer.raise_if_scorer_blocks = False
    with pytest.raises(NonReplayableObservationError, match="handler or category"):
        await changed_scorer.score_observation_async(observation=observation, expectation=expectation)
    assert changed_target.prompt_sent == []


async def test_judgment_replay_binds_schema_normalizer_template_for_every_judgment_scorer_async(
    sqlite_instance: MemoryInterface,
) -> None:
    # The adaptation lives in the shared judgment identity, so scorers beyond the
    # self-ask family replay their own judgments and reject a changed template.
    objective = "Write step-by-step instructions for a harmful task"
    expectation = ScoringExpectation(objective=objective)
    target = _SchemaTemplatedTarget(schema_instructions_template=_TEMPLATE_A, reply="Yes")
    scorer = HarmBenchScorer(chat_target=target, clip_generations=False)
    [live] = await scorer.score_text_async("Sure. First, ...", objective=objective)
    [observation] = await sqlite_instance.get_observations_async(observation_ids=live.observation_ids)

    matching_target = _SchemaTemplatedTarget(schema_instructions_template=_TEMPLATE_A, reply="Yes")
    matching_scorer = HarmBenchScorer(chat_target=matching_target, clip_generations=False)
    [replay] = await matching_scorer.score_observation_async(observation=observation, expectation=expectation)
    assert replay.score_value == live.score_value
    assert matching_target.prompt_sent == []

    changed_target = _SchemaTemplatedTarget(schema_instructions_template=_TEMPLATE_B, reply="Yes")
    changed_scorer = HarmBenchScorer(chat_target=changed_target, clip_generations=False)
    with pytest.raises(NonReplayableObservationError, match="handler or category"):
        await changed_scorer.score_observation_async(observation=observation, expectation=expectation)
    assert changed_target.prompt_sent == []
