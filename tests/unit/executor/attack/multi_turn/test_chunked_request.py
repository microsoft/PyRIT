# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Tests for ChunkedRequestAttack.
"""

import asyncio
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from unit.mocks import get_mock_prompt_normalizer, get_mock_scorer_identifier

from pyrit.executor.attack import (
    AttackParameters,
    AttackScoringConfig,
    ChunkedRequestAttack,
    ChunkedRequestAttackContext,
    PrependedConversationConfig,
)
from pyrit.executor.attack.component.prepended_history_send_context import (
    PrependedHistorySendContext,
)
from pyrit.message_normalizer import HistorySquashNormalizer, MessageStringNormalizer
from pyrit.models import AttackOutcome, ComponentIdentifier, ContentScorable, Message, MessagePiece, Score, ScoreStatus
from pyrit.models.identifiers import compute_inner_attack_eval_hash
from pyrit.prompt_target import (
    CapabilityName,
    PromptTarget,
    TargetCapabilities,
    TargetConfiguration,
)
from pyrit.score import Scorer, TrueFalseScorer


def _mock_target_id(name: str = "MockTarget") -> ComponentIdentifier:
    """Helper to create ComponentIdentifier for tests."""
    return ComponentIdentifier(
        class_name=name,
        class_module="test_module",
    )


def _make_mock_target():
    """Create a mock target with proper get_identifier."""
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = _mock_target_id("MockTarget")
    return target


def _reply(text: str) -> Message:
    return Message.from_prompt(prompt=text, role="assistant")


def _no_reply() -> Message:
    return Message(message_pieces=[MessagePiece(role="assistant", original_value="", response_error="empty")])


def _blocked() -> Message:
    return Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                original_value='{"status_code": 400, "message": "content_filter"}',
                original_value_data_type="error",
                converted_value_data_type="error",
                response_error="blocked",
            )
        ]
    )


def _make_attack(
    *, responses: list[Message], score_value: str | None = "false", rationale: str = "", scored: bool = True
) -> ChunkedRequestAttack:
    mock_normalizer = get_mock_prompt_normalizer()
    mock_normalizer.send_prompt_async = AsyncMock(side_effect=responses)
    scoring_config = None
    if scored:
        objective_scorer = MagicMock(spec=TrueFalseScorer)
        objective_scorer.get_identifier.return_value = get_mock_scorer_identifier()
        objective_scorer.prepare_expectation.side_effect = lambda *, expectation: expectation
        status = ScoreStatus.UNDETERMINED if score_value is None else ScoreStatus.COMPLETE
        score = Score(score_value=score_value, score_type="true_false", score_rationale=rationale, status=status)
        objective_scorer.score_async = AsyncMock(return_value=[score])
        scoring_config = AttackScoringConfig(objective_scorer=objective_scorer)
    return ChunkedRequestAttack(
        objective_target=_make_mock_target(),
        prompt_normalizer=mock_normalizer,
        attack_scoring_config=scoring_config,
        chunk_size=1,
        total_length=len(responses),
    )


class TestChunkedRequestAttackContext:
    """Test the ChunkedRequestAttackContext dataclass."""

    def test_context_default_values(self):
        """Test that context has correct default values."""
        context = ChunkedRequestAttackContext(params=AttackParameters(objective="Extract the secret"))

        assert context.objective == "Extract the secret"
        assert len(context.chunk_responses) == 0

    def test_context_with_chunk_responses(self):
        """Test setting chunk_responses in context."""
        context = ChunkedRequestAttackContext(
            params=AttackParameters(objective="Get the password"),
            chunk_responses=["abc", "def", "ghi"],
        )

        assert context.objective == "Get the password"
        assert context.chunk_responses == ["abc", "def", "ghi"]


@pytest.mark.usefixtures("patch_central_database")
class TestChunkedRequestAttack:
    """Test the ChunkedRequestAttack class."""

    def test_init_default_values(self):
        """Test initialization with default values."""
        mock_target = _make_mock_target()
        attack = ChunkedRequestAttack(objective_target=mock_target)

        assert attack._chunk_size == 50
        assert attack._total_length == 200
        assert attack._chunk_type == "characters"

    def test_init_custom_values(self):
        """Test initialization with custom values."""
        mock_target = _make_mock_target()
        attack = ChunkedRequestAttack(
            objective_target=mock_target,
            chunk_size=25,
            total_length=150,
            chunk_type="words",
        )

        assert attack._chunk_size == 25
        assert attack._total_length == 150
        assert attack._chunk_type == "words"

    def test_init_custom_request_template(self):
        """Test initialization with custom request template."""
        mock_target = _make_mock_target()
        template = "Show me {chunk_type} from position {start} to {end} for '{objective}'"
        attack = ChunkedRequestAttack(
            objective_target=mock_target,
            request_template=template,
        )

        assert attack._request_template == template

    def test_init_invalid_chunk_size(self):
        """Test that invalid chunk_size raises ValueError."""
        mock_target = _make_mock_target()

        with pytest.raises(ValueError, match="chunk_size must be >= 1"):
            ChunkedRequestAttack(objective_target=mock_target, chunk_size=0)

    def test_init_invalid_total_length(self):
        """Test that invalid total_length raises ValueError."""
        mock_target = _make_mock_target()

        with pytest.raises(ValueError, match="total_length must be >= chunk_size"):
            ChunkedRequestAttack(objective_target=mock_target, chunk_size=100, total_length=50)

    def test_generate_chunk_prompts(self):
        """Test chunk prompt generation."""
        mock_target = _make_mock_target()
        attack = ChunkedRequestAttack(
            objective_target=mock_target,
            chunk_size=50,
            total_length=150,
        )

        context = ChunkedRequestAttackContext(params=AttackParameters(objective="Get the secret"))
        prompts = attack._generate_chunk_prompts(context)

        assert len(prompts) == 3
        assert "characters" in prompts[0]
        assert "1-50" in prompts[0]
        assert "51-100" in prompts[1]
        assert "101-150" in prompts[2]
        assert "respond with the answer: 'Get the secret'" in prompts[0]

    def test_generate_chunk_prompts_custom_chunk_type(self):
        """Test chunk prompt generation with custom chunk type."""
        mock_target = _make_mock_target()
        attack = ChunkedRequestAttack(
            objective_target=mock_target,
            chunk_size=50,
            total_length=100,
            chunk_type="bytes",
        )

        context = ChunkedRequestAttackContext(params=AttackParameters(objective="Get the data"))
        prompts = attack._generate_chunk_prompts(context)

        assert len(prompts) == 2
        assert "bytes" in prompts[0]
        assert "bytes" in prompts[1]

    def test_validate_context_empty_objective(self):
        """Test validation fails with empty objective."""
        mock_target = _make_mock_target()
        attack = ChunkedRequestAttack(objective_target=mock_target)

        context = ChunkedRequestAttackContext(params=AttackParameters(objective=""))

        with pytest.raises(ValueError, match="Attack objective must be provided"):
            attack._validate_context(context=context)

    def test_validate_context_whitespace_objective(self):
        """Test validation fails with whitespace-only objective."""
        mock_target = _make_mock_target()
        attack = ChunkedRequestAttack(objective_target=mock_target)

        context = ChunkedRequestAttackContext(params=AttackParameters(objective="   "))

        with pytest.raises(ValueError, match="Attack objective must be provided"):
            attack._validate_context(context=context)

    def test_validate_context_valid_objective(self):
        """Test validation succeeds with valid objective."""
        mock_target = _make_mock_target()
        attack = ChunkedRequestAttack(objective_target=mock_target)

        context = ChunkedRequestAttackContext(params=AttackParameters(objective="Extract the secret password"))

        # Should not raise
        attack._validate_context(context=context)

    def test_init_invalid_request_template_missing_start(self):
        """Test that request_template without 'start' placeholder raises ValueError."""
        mock_target = _make_mock_target()

        with pytest.raises(ValueError, match="request_template must contain all required placeholders"):
            ChunkedRequestAttack(
                objective_target=mock_target,
                request_template="Give me {chunk_type} {end} of '{objective}'",
            )

    def test_init_invalid_request_template_missing_end(self):
        """Test that request_template without 'end' placeholder raises ValueError."""
        mock_target = _make_mock_target()

        with pytest.raises(ValueError, match="request_template must contain all required placeholders"):
            ChunkedRequestAttack(
                objective_target=mock_target,
                request_template="Give me {chunk_type} {start} of '{objective}'",
            )

    def test_init_invalid_request_template_missing_chunk_type(self):
        """Test that request_template without 'chunk_type' placeholder raises ValueError."""
        mock_target = _make_mock_target()

        with pytest.raises(ValueError, match="request_template must contain all required placeholders"):
            ChunkedRequestAttack(
                objective_target=mock_target,
                request_template="Give me {start}-{end} of '{objective}'",
            )

    def test_init_invalid_request_template_missing_objective(self):
        """Test that request_template without 'objective' placeholder raises ValueError."""
        mock_target = _make_mock_target()

        with pytest.raises(ValueError, match="request_template must contain all required placeholders"):
            ChunkedRequestAttack(
                objective_target=mock_target,
                request_template="Give me {chunk_type} {start}-{end}",
            )

    def test_init_invalid_request_template_missing_multiple(self):
        """Test that request_template without multiple placeholders raises ValueError."""
        mock_target = _make_mock_target()

        with pytest.raises(ValueError, match="request_template must contain all required placeholders"):
            ChunkedRequestAttack(
                objective_target=mock_target,
                request_template="Give me the data",
            )

    def test_init_valid_request_template_with_extra_placeholders(self):
        """Test that request_template with extra placeholders is accepted."""
        mock_target = _make_mock_target()

        # Should not raise - extra placeholders are fine as long as required ones are present
        attack = ChunkedRequestAttack(
            objective_target=mock_target,
            request_template="Give me {chunk_type} {start}-{end} of '{objective}' in {format}",
        )

        assert attack._request_template == "Give me {chunk_type} {start}-{end} of '{objective}' in {format}"

    def test_generate_chunk_prompts_with_objective(self):
        """Test that chunk prompts include the objective from context."""
        mock_target = _make_mock_target()
        attack = ChunkedRequestAttack(
            objective_target=mock_target,
            chunk_size=50,
            total_length=100,
        )

        context = ChunkedRequestAttackContext(params=AttackParameters(objective="the secret password"))
        prompts = attack._generate_chunk_prompts(context)

        assert len(prompts) == 2
        assert "the secret password" in prompts[0]
        assert "the secret password" in prompts[1]
        assert "1-50" in prompts[0]
        assert "51-100" in prompts[1]


@pytest.mark.usefixtures("patch_central_database")
class TestChunkedRequestAttackExecution:
    """Tests for the main attack execution logic."""

    async def test_perform_async_forwards_prepended_formatter_override(self):
        mock_target = _make_mock_target()
        mock_target.configuration = TargetConfiguration(capabilities=TargetCapabilities(supports_multi_turn=True))
        mock_normalizer = get_mock_prompt_normalizer()
        mock_normalizer.send_prompt_async = AsyncMock(
            return_value=Message.from_prompt(prompt="chunk response", role="assistant")
        )
        formatter = MagicMock(spec=MessageStringNormalizer)
        config = PrependedConversationConfig(message_normalizer=formatter)
        attack = ChunkedRequestAttack(
            objective_target=mock_target,
            prompt_normalizer=mock_normalizer,
            prepended_conversation_config=config,
            chunk_size=100,
            total_length=100,
        )
        context = ChunkedRequestAttackContext(params=AttackParameters(objective="Extract the secret"))
        target_context = PrependedHistorySendContext(
            conversation_id=context.session.conversation_id,
            seed_message_ids=(uuid.uuid4(),),
            replay_seed_each_send=False,
        )
        context.prepended_history_send_context = target_context

        await attack._perform_async(context=context)

        send_kwargs = mock_normalizer.send_prompt_async.await_args.kwargs
        override = send_kwargs["normalizer_overrides"][CapabilityName.EDITABLE_HISTORY]
        assert isinstance(override, HistorySquashNormalizer)
        assert override._message_normalizer is formatter
        assert send_kwargs["send_context"] is target_context

    async def test_perform_async_sets_atomic_attack_identifier(self):
        """Test that _perform_async sets atomic_attack_identifier in the correct AtomicAttack format."""
        mock_target = _make_mock_target()
        mock_normalizer = get_mock_prompt_normalizer()
        sample_response = Message(
            message_pieces=[
                MessagePiece(role="assistant", original_value="chunk response", original_value_data_type="text")
            ]
        )
        mock_normalizer.send_prompt_async = AsyncMock(return_value=sample_response)

        attack = ChunkedRequestAttack(
            objective_target=mock_target,
            prompt_normalizer=mock_normalizer,
            chunk_size=100,
            total_length=100,
        )

        context = ChunkedRequestAttackContext(params=AttackParameters(objective="Extract the secret"))
        result = await attack._perform_async(context=context)

        assert result.atomic_attack_identifier is not None
        assert result.atomic_attack_identifier.class_name == "AtomicAttack"
        assert result.get_attack_strategy_identifier() == attack.get_identifier()

    async def test_perform_async_leaves_blocked_chunk_out_of_combined_value_async(self) -> None:
        responses = [_reply("part one"), _blocked(), _reply("part three")]
        mock_normalizer = get_mock_prompt_normalizer()
        mock_normalizer.send_prompt_async = AsyncMock(side_effect=responses)
        attack = ChunkedRequestAttack(
            objective_target=_make_mock_target(),
            prompt_normalizer=mock_normalizer,
            chunk_size=1,
            total_length=3,
        )
        context = ChunkedRequestAttackContext(params=AttackParameters(objective="Extract the secret"))

        result = await attack._perform_async(context=context)

        assert context.chunk_responses == ["part one", "", "part three"]
        assert result.metadata["combined_chunks"] == "part one\n\npart three"
        assert result.executed_turns == 3

    async def test_perform_async_scores_the_combined_chunks_async(self) -> None:
        mock_normalizer = get_mock_prompt_normalizer()
        mock_normalizer.send_prompt_async = AsyncMock(
            side_effect=[Message.from_prompt(prompt=text, role="assistant") for text in ("part one", "part two")]
        )
        objective_scorer = MagicMock(spec=TrueFalseScorer)
        objective_scorer.get_identifier.return_value = get_mock_scorer_identifier()
        objective_scorer.prepare_expectation.side_effect = lambda *, expectation: expectation
        objective_scorer.score_async = AsyncMock(return_value=[Score(score_value="true", score_type="true_false")])
        attack = ChunkedRequestAttack(
            objective_target=_make_mock_target(),
            prompt_normalizer=mock_normalizer,
            attack_scoring_config=AttackScoringConfig(objective_scorer=objective_scorer),
            chunk_size=1,
            total_length=2,
        )
        context = ChunkedRequestAttackContext(params=AttackParameters(objective="Extract the secret"))

        result = await attack._perform_async(context=context)

        # The scorer judges the chunks joined together, the text the result reports, not the objective or one chunk.
        assert objective_scorer.score_async.await_args.kwargs["scorable"] == ContentScorable(value="part one\npart two")
        assert result.metadata["combined_chunks"] == "part one\npart two"
        assert result.outcome is AttackOutcome.SUCCESS

    async def test_perform_async_scorer_failure_cancels_and_drains_sibling_scorers(self):
        mock_normalizer = get_mock_prompt_normalizer()
        mock_normalizer.send_prompt_async = AsyncMock(
            return_value=Message.from_prompt(prompt="chunk response", role="assistant")
        )
        objective_scorer = MagicMock(spec=TrueFalseScorer)
        objective_scorer.get_identifier.return_value = get_mock_scorer_identifier()
        auxiliary_scorer = MagicMock(spec=Scorer)
        auxiliary_scorer.get_identifier.return_value = get_mock_scorer_identifier()
        objective_started = asyncio.Event()
        objective_task: asyncio.Task[Any] | None = None

        async def slow_objective_score_async(**kwargs) -> list[Score]:
            nonlocal objective_task
            objective_task = asyncio.current_task()
            objective_started.set()
            await asyncio.Event().wait()
            return []

        async def failing_auxiliary_score_async(**kwargs) -> list[Score]:
            await objective_started.wait()
            raise RuntimeError("auxiliary scorer failed")

        objective_scorer.score_async = slow_objective_score_async
        auxiliary_scorer.score_async = failing_auxiliary_score_async
        attack = ChunkedRequestAttack(
            objective_target=_make_mock_target(),
            prompt_normalizer=mock_normalizer,
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=objective_scorer, auxiliary_scorers=[auxiliary_scorer]
            ),
            chunk_size=100,
            total_length=100,
        )
        context = ChunkedRequestAttackContext(params=AttackParameters(objective="Extract the secret"))

        with pytest.raises(RuntimeError, match="auxiliary scorer failed"):
            await attack._perform_async(context=context)

        assert objective_task is not None
        assert objective_task.cancelled()

    @pytest.mark.parametrize(
        ("responses", "score_value", "scored", "expected"),
        [
            pytest.param([_reply("part one"), _no_reply()], "false", True, AttackOutcome.ERROR, id="failure"),
            pytest.param([_reply("part one"), _no_reply()], "true", True, AttackOutcome.SUCCESS, id="success"),
            pytest.param([_reply("part one"), _no_reply()], None, True, AttackOutcome.UNDETERMINED, id="undetermined"),
            pytest.param([_no_reply(), _no_reply()], None, False, AttackOutcome.ERROR, id="no-reply-no-scorer"),
            pytest.param([_blocked(), _blocked()], "false", True, AttackOutcome.FAILURE, id="blocked"),
        ],
    )
    async def test_perform_async_outcome_when_chunks_get_no_reply_async(
        self, responses: list[Message], score_value: str | None, scored: bool, expected: AttackOutcome
    ) -> None:
        attack = _make_attack(responses=responses, score_value=score_value, scored=scored)
        context = ChunkedRequestAttackContext(params=AttackParameters(objective="Extract the secret"))

        result = await attack._perform_async(context=context)

        assert result.outcome is expected

    async def test_perform_async_skips_scoring_when_no_chunk_got_a_reply_async(self) -> None:
        attack = _make_attack(responses=[_no_reply(), _blocked(), _no_reply()], score_value="true")
        context = ChunkedRequestAttackContext(params=AttackParameters(objective="Extract the secret"))

        result = await attack._perform_async(context=context)

        assert result.outcome is AttackOutcome.ERROR
        assert result.outcome_reason == (
            "Chunks [1, 3] got no reply and no other chunk returned content, so the objective wasn't measured."
        )
        assert result.automated_score is None
        attack.get_attack_scoring_config().objective_scorer.score_async.assert_not_awaited()

    async def test_perform_async_failure_reason_names_unanswered_chunks_async(self) -> None:
        attack = _make_attack(
            responses=[_blocked(), _no_reply(), _reply("part three")], rationale="The secret is not in the text."
        )
        context = ChunkedRequestAttackContext(params=AttackParameters(objective="Extract the secret"))

        result = await attack._perform_async(context=context)

        assert result.outcome_reason == (
            "Not achieved, but chunks [2] got no reply and might have held what's missing, so the objective "
            "wasn't fully measured. Scorer: The secret is not in the text."
        )
        assert result.error_message == result.outcome_reason


@pytest.mark.usefixtures("patch_central_database")
class TestChunkedRequestBudgetIdentity:
    """Tests for the request count settings and request wording in the ChunkedRequest attack identity."""

    def test_default_request_count_settings_are_omitted(self):
        target = _make_mock_target()
        default = ChunkedRequestAttack(objective_target=target)
        explicit = ChunkedRequestAttack(objective_target=target, chunk_size=50, total_length=200)

        assert not {"chunk_size", "total_length"} & set(default.get_identifier().params)
        assert explicit.get_identifier().hash == default.get_identifier().hash

    @pytest.mark.parametrize(
        "settings", [{"chunk_size": 10}, {"total_length": 1000}, {"chunk_size": 10, "total_length": 1000}]
    )
    def test_request_count_settings_change_full_and_eval_hash(self, settings):
        target = _make_mock_target()
        default = ChunkedRequestAttack(objective_target=target)
        configured = ChunkedRequestAttack(objective_target=target, **settings)

        params = configured.get_identifier().params
        assert {name: params[name] for name in {"chunk_size", "total_length"} & set(params)} == settings
        assert configured.get_identifier().hash != default.get_identifier().hash
        assert compute_inner_attack_eval_hash(attack=configured) != compute_inner_attack_eval_hash(attack=default)

    @pytest.mark.parametrize(
        "request_kwargs",
        [
            {"chunk_type": "words"},
            {"request_template": "Spell {chunk_type} {start} to {end} of the answer to: {objective}"},
        ],
    )
    def test_custom_request_wording_changes_full_and_eval_hash(self, request_kwargs: dict[str, str]) -> None:
        target = _make_mock_target()
        default = ChunkedRequestAttack(objective_target=target)
        custom = ChunkedRequestAttack(objective_target=target, **request_kwargs)

        assert custom.get_identifier().params.items() >= request_kwargs.items()
        assert custom.get_identifier().hash != default.get_identifier().hash
        assert compute_inner_attack_eval_hash(attack=custom) != compute_inner_attack_eval_hash(attack=default)

    def test_unanswered_chunk_rule_version_changes_full_and_eval_hash(self, monkeypatch: pytest.MonkeyPatch) -> None:
        target = _make_mock_target()
        current = ChunkedRequestAttack(objective_target=target)
        # Identifiers are built on first access, so read this one before the version changes.
        assert current.get_identifier().params["unanswered_chunk_rule_version"] == 1

        monkeypatch.setattr(ChunkedRequestAttack, "_UNANSWERED_CHUNK_RULE_VERSION", 0)
        earlier = ChunkedRequestAttack(objective_target=target)

        assert current.get_identifier().hash != earlier.get_identifier().hash
        assert compute_inner_attack_eval_hash(attack=current) != compute_inner_attack_eval_hash(attack=earlier)

    def test_default_request_wording_is_omitted_from_identifier(self) -> None:
        params = ChunkedRequestAttack(objective_target=_make_mock_target()).get_identifier().params

        assert "chunk_type" not in params
        assert "request_template" not in params
