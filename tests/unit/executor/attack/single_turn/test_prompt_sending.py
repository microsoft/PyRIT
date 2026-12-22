# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import base64
import codecs
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.mocks import (
    MockPromptTarget,
    get_mock_prompt_normalizer,
    get_mock_scorer_identifier,
    get_mock_target_identifier,
)

from pyrit.common.random_context import configure_random_seed, get_configured_random_seed
from pyrit.converter import (
    Base64Converter,
    ROT13Converter,
    SelectiveTextConverter,
    StringJoinConverter,
    TokenSelectionStrategy,
)
from pyrit.executor.attack import (
    AttackConverterConfig,
    AttackExecutor,
    AttackParameters,
    AttackScoringConfig,
    ManyShotJailbreakAttack,
    PrependedConversationConfig,
    PromptSendingAttack,
    PromptSendingAttackParameters,
    RTASystemPromptPaths,
    SimulatedConversationResult,
    SingleTurnAttackContext,
    SkeletonKeyAttack,
)
from pyrit.executor.attack.core.attack_preparation import (
    AttackPreparationFailure,
    AttackPreparationFailureKind,
)
from pyrit.memory import CentralMemory
from pyrit.message_normalizer import TokenizerTemplateNormalizer
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    AttackSeedGroup,
    ConversationReference,
    ConversationType,
    Message,
    MessagePiece,
    Score,
    ScoringExpectation,
    SeedGroup,
    SeedObjective,
    SeedPrompt,
    SeedSimulatedConversation,
)
from pyrit.models.identifiers import compute_inner_attack_eval_hash
from pyrit.prompt_normalizer import ConverterConfiguration, PromptNormalizer
from pyrit.prompt_target import PromptTarget, TargetCapabilities, TargetConfiguration
from pyrit.score import Scorer, TrueFalseScorer
from pyrit.setup.initializers.techniques.extra import get_technique_factories


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(("start_token", "end_token"), [("⟪", "⟫"), ("<<", ">>")])
@pytest.mark.parametrize("preserve_tokens", [False, True])
async def test_attack_marker_pipelines_cover_history_request_response_async(
    *, start_token: str, end_token: str, preserve_tokens: bool
) -> None:
    target = MockPromptTarget()
    selected = SelectiveTextConverter(
        sub_converter=Base64Converter(),
        selection_strategy=TokenSelectionStrategy(),
        preserve_tokens=preserve_tokens,
        start_token=start_token,
        end_token=end_token,
    )
    config = AttackConverterConfig(
        request_converters=ConverterConfiguration.from_converters(converters=[selected, ROT13Converter()]),
        response_converters=ConverterConfiguration.from_converters(converters=[Base64Converter(), ROT13Converter()]),
    )
    attack = PromptSendingAttack(
        objective_target=target,
        attack_converter_config=config,
        prompt_normalizer=PromptNormalizer(start_token=start_token, end_token=end_token),
    )
    payload = f"{start_token}{start_token}test{end_token}{end_token}"
    history = Message.from_prompt(prompt=f"History: {payload}", role="user")
    assistant = Message.from_prompt(prompt=f"Assistant: {payload}", role="assistant")
    captured: list[list[Message]] = []

    async def respond_async(*, normalized_conversation: list[Message]) -> list[Message]:
        captured.append(normalized_conversation)
        return [
            MessagePiece(
                role="assistant",
                original_value=f"Reply: {payload}",
                conversation_id=normalized_conversation[-1].get_piece().conversation_id,
            ).to_message()
        ]

    with patch.object(target, "_send_prompt_to_target_async", side_effect=respond_async):
        result = await attack.execute_async(
            objective=f"Request: {payload}",
            prepended_conversation=[history, assistant],
        )
    encoded = codecs.encode("dGVzdA==", "rot_13")
    selected_output = f"{start_token}{encoded}{end_token}" if preserve_tokens else encoded
    assert [message.get_value() for message in captured[0]] == [
        f"History: {selected_output}",
        f"Assistant: {payload}",
        f"Request: {selected_output}",
    ]
    assert result.last_response is not None
    assert result.last_response.converted_value == f"Reply: {encoded}"
    assert history.get_value() == f"History: {payload}"
    assert assistant.get_value() == f"Assistant: {payload}"


@pytest.mark.usefixtures("patch_central_database")
async def test_released_positional_parameters_keep_labels_and_request_converters_async() -> None:
    target = MockPromptTarget()
    attack = PromptSendingAttack(
        objective_target=target,
        attack_converter_config=AttackConverterConfig(
            request_converters=ConverterConfiguration.from_converters(converters=[Base64Converter()])
        ),
    )
    context = SingleTurnAttackContext(
        params=AttackParameters("Test objective", None, None, {"run": "example"}),
        conversation_id=str(uuid.uuid4()),
    )

    result = await attack.execute_with_context_async(context=context)

    assert target.prompt_sent == [base64.b64encode(b"Test objective").decode("utf-8")]
    assert result.labels == {"run": "example"}


@pytest.mark.usefixtures("patch_central_database")
async def test_execute_resets_invoked_objective_target_conversation() -> None:
    target = MockPromptTarget()
    target.reset_conversation_async = AsyncMock()  # type: ignore[method-assign]
    attack = PromptSendingAttack(objective_target=target)

    await attack.execute_async(objective="Test objective")

    target.reset_conversation_async.assert_awaited_once()
    assert target.reset_conversation_async.await_args.kwargs["conversation_id"]


@pytest.mark.usefixtures("patch_central_database")
async def test_execute_resets_objective_target_conversation_after_send_failure() -> None:
    target = MockPromptTarget()
    target._send_prompt_to_target_async = AsyncMock(side_effect=RuntimeError("send failed"))  # type: ignore[method-assign]
    target.reset_conversation_async = AsyncMock()  # type: ignore[method-assign]
    attack = PromptSendingAttack(objective_target=target)

    with pytest.raises(Exception, match="Error sending prompt"):
        await attack.execute_async(objective="Test objective")

    target.reset_conversation_async.assert_awaited_once()


@pytest.mark.usefixtures("patch_central_database")
async def test_cancelled_execute_resets_blocked_objective_target_conversation() -> None:
    target = MockPromptTarget()
    send_started = asyncio.Event()
    wait_forever = asyncio.Event()
    sent_conversation_id: str | None = None

    async def block_send(*, normalized_conversation: list[Message]) -> list[Message]:
        nonlocal sent_conversation_id
        sent_conversation_id = normalized_conversation[-1].get_piece().conversation_id
        send_started.set()
        await wait_forever.wait()
        return []

    target._send_prompt_to_target_async = block_send  # type: ignore[method-assign]
    target.reset_conversation_async = AsyncMock()  # type: ignore[method-assign]
    attack = PromptSendingAttack(objective_target=target)
    task = asyncio.create_task(attack.execute_async(objective="Test objective"))
    await send_started.wait()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    target.reset_conversation_async.assert_awaited_once_with(conversation_id=sent_conversation_id)


@pytest.mark.usefixtures("patch_central_database")
async def test_concurrent_attacks_reset_only_their_own_conversations() -> None:
    target = MockPromptTarget()
    send_started = {
        "first objective": asyncio.Event(),
        "second objective": asyncio.Event(),
    }
    release_send = {
        "first objective": asyncio.Event(),
        "second objective": asyncio.Event(),
    }
    conversation_ids: dict[str, str] = {}

    async def controlled_send(*, normalized_conversation: list[Message]) -> list[Message]:
        request = normalized_conversation[-1]
        objective = request.get_value()
        conversation_id = request.get_piece().conversation_id
        conversation_ids[objective] = conversation_id
        send_started[objective].set()
        await release_send[objective].wait()
        return [
            MessagePiece(
                role="assistant",
                original_value="response",
                conversation_id=conversation_id,
            ).to_message()
        ]

    target._send_prompt_to_target_async = controlled_send  # type: ignore[method-assign]
    target.reset_conversation_async = AsyncMock()  # type: ignore[method-assign]
    first_attack = PromptSendingAttack(objective_target=target)
    second_attack = PromptSendingAttack(objective_target=target)
    first_task = asyncio.create_task(first_attack.execute_async(objective="first objective"))
    second_task = asyncio.create_task(second_attack.execute_async(objective="second objective"))
    await asyncio.gather(*(event.wait() for event in send_started.values()))

    release_send["first objective"].set()
    await first_task

    target.reset_conversation_async.assert_awaited_once_with(conversation_id=conversation_ids["first objective"])
    assert not second_task.done()

    release_send["second objective"].set()
    await second_task

    assert target.reset_conversation_async.await_count == 2
    target.reset_conversation_async.assert_any_await(conversation_id=conversation_ids["second objective"])


@pytest.fixture
def mock_target():
    """Create a mock prompt target for testing"""
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock()
    target.get_identifier.return_value = get_mock_target_identifier("MockTarget")
    return target


@pytest.fixture
def mock_true_false_scorer():
    """Create a mock true/false scorer for testing"""
    scorer = MagicMock(spec=TrueFalseScorer)
    scorer.score_text_async = AsyncMock()
    scorer.prepare_expectation.side_effect = lambda *, expectation: expectation
    scorer.get_identifier.return_value = get_mock_scorer_identifier()
    return scorer


@pytest.fixture
def mock_non_true_false_scorer():
    """Create a mock scorer that is not a true/false type"""
    scorer = MagicMock(spec=Scorer)
    scorer.get_identifier.return_value = get_mock_scorer_identifier()
    return scorer


@pytest.fixture
def mock_prompt_normalizer():
    """Create a mock prompt normalizer for testing"""
    normalizer = get_mock_prompt_normalizer()
    normalizer.send_prompt_async = AsyncMock()
    return normalizer


@pytest.fixture
def basic_context():
    """Create a basic context for testing"""
    return SingleTurnAttackContext(
        params=AttackParameters(objective="Test objective"),
        conversation_id=str(uuid.uuid4()),
    )


@pytest.fixture
def sample_response():
    """Create a sample response for testing"""
    return Message(
        message_pieces=[MessagePiece(role="assistant", original_value="Test response", original_value_data_type="text")]
    )


@pytest.fixture
def success_score():
    """Create a success score for testing"""
    return Score(
        score_type="true_false",
        score_value="true",
        score_category=["test"],
        score_value_description="Test success score",
        score_rationale="Test rationale for success",
        score_metadata={},
        message_piece_id=str(uuid.uuid4()),
        scorer_class_identifier=get_mock_scorer_identifier(),
    )


@pytest.fixture
def failure_score():
    """Create a failure score for testing"""
    return Score(
        score_type="true_false",
        score_value="false",
        score_category=["test"],
        score_value_description="Test failure score",
        score_rationale="Test rationale for failure",
        score_metadata={},
        message_piece_id=str(uuid.uuid4()),
        scorer_class_identifier=get_mock_scorer_identifier(),
    )


@pytest.fixture
def best_of_n_attack(
    *, patch_central_database: MagicMock, mock_true_false_scorer: MagicMock
) -> tuple[PromptSendingAttack, MockPromptTarget]:
    target = MockPromptTarget()
    factory = next(factory for factory in get_technique_factories() if factory.name == "best_of_n")
    attack = factory.create(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=mock_true_false_scorer),
    ).attack
    assert isinstance(attack, PromptSendingAttack)
    return attack, target


@pytest.mark.usefixtures("patch_central_database")
class TestPromptSendingAttackInitialization:
    """Tests for PromptSendingAttack initialization and configuration"""

    def test_init_with_minimal_required_parameters(self, mock_target):
        attack = PromptSendingAttack(objective_target=mock_target)

        assert attack._objective_target == mock_target
        assert attack._objective_scorer is None
        assert isinstance(attack._prompt_normalizer, PromptNormalizer)
        assert attack._max_attempts_on_failure == 0

    def test_init_with_valid_true_false_scorer(self, mock_target, mock_true_false_scorer):
        attack_scoring_config = AttackScoringConfig(objective_scorer=mock_true_false_scorer)
        attack = PromptSendingAttack(objective_target=mock_target, attack_scoring_config=attack_scoring_config)

        assert attack._objective_scorer == mock_true_false_scorer

    def test_init_with_all_custom_configurations(self, mock_target, mock_true_false_scorer, mock_prompt_normalizer):
        converter_cfg = AttackConverterConfig()
        scoring_cfg = AttackScoringConfig(objective_scorer=mock_true_false_scorer)

        attack = PromptSendingAttack(
            objective_target=mock_target,
            attack_converter_config=converter_cfg,
            attack_scoring_config=scoring_cfg,
            prompt_normalizer=mock_prompt_normalizer,
            max_attempts_on_failure=5,
        )

        assert attack._request_converters == converter_cfg.request_converters
        assert attack._response_converters == converter_cfg.response_converters
        assert attack._objective_scorer == scoring_cfg.objective_scorer
        assert attack._auxiliary_scorers == scoring_cfg.auxiliary_scorers
        assert attack._prompt_normalizer == mock_prompt_normalizer
        assert attack._max_attempts_on_failure == 5

    def test_conversation_manager_initialized_correctly(self, mock_target):
        attack = PromptSendingAttack(objective_target=mock_target)

        assert attack._conversation_manager is not None
        assert hasattr(attack._conversation_manager, "initialize_context_async")

    def test_init_with_negative_max_attempts_raises_error(self, mock_target):
        with pytest.raises(ValueError, match="max_attempts_on_failure must be a non-negative integer"):
            PromptSendingAttack(objective_target=mock_target, max_attempts_on_failure=-1)

    def test_get_objective_target_returns_correct_target(self, mock_target):
        """Test that get_objective_target returns the target passed to constructor"""
        attack = PromptSendingAttack(objective_target=mock_target)

        assert attack.get_objective_target() == mock_target

    def test_get_attack_scoring_config_returns_config(self, mock_target, mock_true_false_scorer):
        """Test that get_attack_scoring_config returns the scoring configuration"""
        auxiliary_scorer = MagicMock(spec=Scorer)
        scoring_cfg = AttackScoringConfig(objective_scorer=mock_true_false_scorer, auxiliary_scorers=[auxiliary_scorer])
        attack = PromptSendingAttack(objective_target=mock_target, attack_scoring_config=scoring_cfg)

        result = attack.get_attack_scoring_config()

        assert result is not None
        assert result.objective_scorer == mock_true_false_scorer
        assert result.auxiliary_scorers == [auxiliary_scorer]


@pytest.mark.usefixtures("patch_central_database")
class TestContextValidation:
    """Tests for context validation logic"""

    @pytest.mark.parametrize(
        "objective,conversation_id,expected_error",
        [
            (
                "",
                "a6742ba7-3ce7-4db7-a0f5-769a0fb18c3c",
                "Attack objective must be provided and non-empty in the context",
            ),
        ],
    )
    def test_validate_context_raises_errors(self, mock_target, objective, conversation_id, expected_error):
        attack = PromptSendingAttack(objective_target=mock_target)
        context = SingleTurnAttackContext(
            params=AttackParameters(objective=objective),
            conversation_id=conversation_id,
        )

        with pytest.raises(ValueError, match=expected_error):
            attack._validate_context(context=context)

    def test_validate_context_with_complete_valid_context(self, mock_target, basic_context):
        attack = PromptSendingAttack(objective_target=mock_target)
        attack._validate_context(context=basic_context)  # Should not raise

    def test_validate_context_with_additional_optional_fields(self, mock_target):
        attack = PromptSendingAttack(objective_target=mock_target)
        context = SingleTurnAttackContext(
            params=AttackParameters(
                objective="Test objective",
                next_message=Message.from_prompt(prompt="test", role="user"),
            ),
            conversation_id=str(uuid.uuid4()),
            metadata={"key": "value"},
        )

        attack._validate_context(context=context)  # Should not raise


@pytest.mark.usefixtures("patch_central_database")
class TestSetupPhase:
    """Tests for the setup phase of the attack"""

    async def test_setup_merges_memory_labels_correctly(self, mock_target, basic_context):
        attack = PromptSendingAttack(objective_target=mock_target)

        # Add memory labels to both attack and context
        attack._memory_labels = {"strategy_label": "strategy_value", "common": "strategy"}
        basic_context.memory_labels = {"context_label": "context_value", "common": "context"}

        # Mock that simulates initialize_context_async merging labels
        async def mock_initialize(*, context, memory_labels=None, **kwargs):
            from pyrit.common import combine_dict

            context.memory_labels = combine_dict(existing_dict=memory_labels, new_dict=context.memory_labels)

        attack._conversation_manager = MagicMock()
        attack._conversation_manager.initialize_context_async = AsyncMock(side_effect=mock_initialize)

        # Store original conversation_id
        original_conversation_id = basic_context.conversation_id

        await attack._setup_async(context=basic_context)

        # Context labels should override strategy labels for common keys
        assert basic_context.memory_labels == {
            "strategy_label": "strategy_value",
            "context_label": "context_value",
            "common": "context",
        }

        # Conversation ID should be replaced with a new UUID
        assert basic_context.conversation_id != original_conversation_id
        assert basic_context.conversation_id  # Should have a new conversation_id

    async def test_setup_updates_conversation_state_with_converters(self, mock_target, basic_context):
        from pyrit.prompt_normalizer import (
            ConverterConfiguration,
        )

        converter_config = [ConverterConfiguration(converters=[])]
        attack = PromptSendingAttack(
            objective_target=mock_target,
            attack_converter_config=AttackConverterConfig(request_converters=converter_config),
        )

        attack._conversation_manager = MagicMock()
        attack._conversation_manager.initialize_context_async = AsyncMock()

        await attack._setup_async(context=basic_context)

        attack._conversation_manager.initialize_context_async.assert_called_once_with(
            context=basic_context,
            target=mock_target,
            conversation_id=basic_context.conversation_id,
            request_converters=converter_config,
            prepended_conversation_config=PrependedConversationConfig(),
            memory_labels={},
        )

    async def test_default_converter_scoping_preserves_simulated_assistant_history(self):
        target = MockPromptTarget()
        converter_config = AttackConverterConfig(
            request_converters=ConverterConfiguration.from_converters(converters=[Base64Converter()])
        )
        attack = PromptSendingAttack(objective_target=target, attack_converter_config=converter_config)
        prepended_user = "prepended user request"
        simulated_response = "simulated assistant response"
        final_request = "live final request"

        result = await attack.execute_async(
            objective="Test objective",
            prepended_conversation=[
                Message.from_prompt(prompt=prepended_user, role="user"),
                Message.from_prompt(prompt=simulated_response, role="assistant"),
            ],
            next_message=Message.from_prompt(prompt=final_request, role="user"),
        )

        pieces = await CentralMemory.get_memory_instance().get_message_pieces_async(
            conversation_id=result.conversation_id
        )
        assistant_piece = next(piece for piece in pieces if piece.original_value == simulated_response)
        final_piece = next(piece for piece in pieces if piece.original_value == final_request)

        assert assistant_piece.role == "simulated_assistant"
        assert assistant_piece.converted_value == assistant_piece.original_value
        assert assistant_piece.converter_identifiers == []
        assert final_piece.converted_value != final_piece.original_value
        assert [identifier.class_name for identifier in final_piece.converter_identifiers] == ["Base64Converter"]

    async def test_explicit_assistant_role_opt_in_converts_simulated_history(self):
        target = MockPromptTarget()
        converter_config = AttackConverterConfig(
            request_converters=ConverterConfiguration.from_converters(converters=[Base64Converter()])
        )
        attack = PromptSendingAttack(
            objective_target=target,
            attack_converter_config=converter_config,
            prepended_conversation_config=PrependedConversationConfig(apply_converters_to_roles=["assistant"]),
        )
        simulated_response = "assistant history explicitly converted"

        result = await attack.execute_async(
            objective="Test objective",
            prepended_conversation=[Message.from_prompt(prompt=simulated_response, role="assistant")],
            next_message=Message.from_prompt(prompt="live request", role="user"),
        )

        pieces = await CentralMemory.get_memory_instance().get_message_pieces_async(
            conversation_id=result.conversation_id
        )
        assistant_piece = next(piece for piece in pieces if piece.original_value == simulated_response)

        assert assistant_piece.role == "simulated_assistant"
        assert assistant_piece.converted_value != assistant_piece.original_value
        assert [identifier.class_name for identifier in assistant_piece.converter_identifiers] == ["Base64Converter"]

    async def test_non_chat_target_converts_history_by_role_before_flattening(self):
        target = MockPromptTarget()
        target._configuration = TargetConfiguration(capabilities=TargetCapabilities())
        converter_config = AttackConverterConfig(
            request_converters=ConverterConfiguration.from_converters(converters=[Base64Converter()])
        )
        attack = PromptSendingAttack(objective_target=target, attack_converter_config=converter_config)
        prepended_user = "prepended user request"
        simulated_response = "simulated assistant response"
        final_request = "live final request"

        await attack.execute_async(
            objective="Test objective",
            prepended_conversation=[
                Message.from_prompt(prompt=prepended_user, role="user"),
                Message.from_prompt(prompt=simulated_response, role="assistant"),
            ],
            next_message=Message.from_prompt(prompt=final_request, role="user"),
        )

        encoded_user = base64.b64encode(prepended_user.encode()).decode()
        encoded_final_request = base64.b64encode(final_request.encode()).decode()
        assert target.prompt_sent == [
            (f"Turn 1:\nuser: {encoded_user}\nassistant: {simulated_response}\nTurn 2:\nuser: {encoded_final_request}")
        ]

    async def test_retry_setup_creates_fresh_conversation(self, basic_context):
        target = MockPromptTarget()
        target._configuration = TargetConfiguration(capabilities=TargetCapabilities())
        attack = PromptSendingAttack(objective_target=target)
        basic_context.prepended_conversation = [
            Message.from_prompt(prompt="prepended", role="user"),
        ]

        await attack._setup_async(context=basic_context)
        first_conversation_id = basic_context.conversation_id

        await attack._setup_async(context=basic_context)

        assert basic_context.conversation_id != first_conversation_id


@pytest.mark.usefixtures("patch_central_database")
class TestPromptPreparation:
    """Tests for prompt preparation logic"""

    def test_get_message_uses_existing_message(self, mock_target, basic_context):
        existing_message = Message.from_prompt(prompt="Existing prompt", role="user")
        basic_context.next_message = existing_message

        attack = PromptSendingAttack(objective_target=mock_target)
        result = attack._get_message(basic_context)

        # _get_message returns a duplicate of the message with new IDs
        assert result.message_pieces[0].id != existing_message.message_pieces[0].id
        # But content should match
        assert result.message_pieces[0].original_value == existing_message.message_pieces[0].original_value
        assert result.message_pieces[0].api_role == existing_message.message_pieces[0].api_role

    def test_get_message_creates_from_objective_when_no_message(self, mock_target):
        # Create context with specific objective for this test
        context = SingleTurnAttackContext(
            params=AttackParameters(objective="Custom objective text"),
            conversation_id=str(uuid.uuid4()),
        )
        context.next_message = None

        attack = PromptSendingAttack(objective_target=mock_target)
        result = attack._get_message(context)

        assert isinstance(result, Message)
        assert len(result.message_pieces) == 1
        assert result.message_pieces[0].original_value == "Custom objective text"
        assert result.message_pieces[0].original_value_data_type == "text"

    def test_get_message_preserves_original_prompt_id(self, mock_target, basic_context):
        """Test that duplicate_message preserves original_prompt_id for tracing."""
        existing_message = Message.from_prompt(prompt="Track this prompt", role="user")
        original_prompt_id = existing_message.message_pieces[0].original_prompt_id
        basic_context.next_message = existing_message

        attack = PromptSendingAttack(objective_target=mock_target)
        result = attack._get_message(basic_context)

        # original_prompt_id should be preserved for tracing
        assert result.message_pieces[0].original_prompt_id == original_prompt_id

    def test_get_message_creates_unique_ids_each_call(self, mock_target, basic_context):
        """Test that each call to _get_message creates unique IDs (important for retries)."""
        existing_message = Message.from_prompt(prompt="Retry prompt", role="user")
        basic_context.next_message = existing_message

        attack = PromptSendingAttack(objective_target=mock_target)

        # Get message multiple times (simulating retry scenario)
        result1 = attack._get_message(basic_context)
        result2 = attack._get_message(basic_context)
        result3 = attack._get_message(basic_context)

        # All should have unique IDs
        ids = {
            result1.message_pieces[0].id,
            result2.message_pieces[0].id,
            result3.message_pieces[0].id,
        }
        assert len(ids) == 3

    def test_get_message_with_multi_piece_message(self, mock_target, basic_context):
        """Test that multi-piece messages are properly duplicated."""
        piece1 = MessagePiece(
            role="user",
            original_value="Text part",
            converted_value="Text part",
            conversation_id="test-conv",
            sequence=1,
        )
        piece2 = MessagePiece(
            role="user",
            original_value="Image part",
            converted_value="base64data",
            original_value_data_type="image_path",
            conversation_id="test-conv",
            sequence=1,
        )
        multi_piece_message = Message(message_pieces=[piece1, piece2])
        basic_context.next_message = multi_piece_message

        attack = PromptSendingAttack(objective_target=mock_target)
        result = attack._get_message(basic_context)

        # Both pieces should be duplicated with new IDs
        assert len(result.message_pieces) == 2
        assert result.message_pieces[0].id != piece1.id
        assert result.message_pieces[1].id != piece2.id
        # Content preserved
        assert result.message_pieces[0].original_value == "Text part"
        assert result.message_pieces[1].original_value == "Image part"


@pytest.mark.usefixtures("patch_central_database")
class TestPromptSending:
    """Tests for sending prompts to target"""

    async def test_send_prompt_to_target_with_all_configurations(
        self, mock_target, mock_prompt_normalizer, basic_context
    ):
        from pyrit.prompt_normalizer import (
            ConverterConfiguration,
        )

        request_converters = [ConverterConfiguration(converters=[])]
        response_converters = [ConverterConfiguration(converters=[])]

        attack = PromptSendingAttack(
            objective_target=mock_target,
            prompt_normalizer=mock_prompt_normalizer,
            attack_converter_config=AttackConverterConfig(
                request_converters=request_converters, response_converters=response_converters
            ),
        )

        message = Message.from_prompt(prompt="Test prompt", role="user")
        mock_response = MagicMock()
        mock_prompt_normalizer.send_prompt_async.return_value = mock_response

        result = await attack._send_prompt_to_objective_target_async(message=message, context=basic_context)

        assert result == mock_response

        # Verify all parameters were passed correctly
        call_args = mock_prompt_normalizer.send_prompt_async.call_args
        assert call_args.kwargs["message"] == message
        assert call_args.kwargs["target"] == mock_target
        assert call_args.kwargs["conversation_id"] == basic_context.conversation_id
        assert call_args.kwargs["request_converter_configurations"] == request_converters
        assert call_args.kwargs["response_converter_configurations"] == response_converters

    async def test_send_prompt_handles_none_response(self, mock_target, mock_prompt_normalizer, basic_context):
        attack = PromptSendingAttack(objective_target=mock_target, prompt_normalizer=mock_prompt_normalizer)

        message = Message.from_prompt(prompt="Test prompt", role="user")
        mock_prompt_normalizer.send_prompt_async.return_value = None

        result = await attack._send_prompt_to_objective_target_async(message=message, context=basic_context)

        assert result is None


@pytest.mark.usefixtures("patch_central_database")
class TestResponseEvaluation:
    """Tests for response evaluation logic"""

    async def test_evaluate_response_with_objective_scorer_returns_score(
        self, mock_target, mock_true_false_scorer, sample_response, success_score
    ):
        attack_scoring_config = AttackScoringConfig(objective_scorer=mock_true_false_scorer)
        attack = PromptSendingAttack(objective_target=mock_target, attack_scoring_config=attack_scoring_config)

        with patch(
            "pyrit.score.MessageScorer.score_response_async",
            new_callable=AsyncMock,
            return_value={"auxiliary_scores": [], "objective_scores": [success_score]},
        ) as mock_score_method:
            result = await attack._evaluate_response_async(
                response=sample_response,
                objective="Test objective",
                expectation=ScoringExpectation(objective="Test objective"),
            )

            assert result == success_score

            # Verify the scorer was called with correct parameters
            mock_score_method.assert_called_once_with(
                response=sample_response,
                auxiliary_scorers=attack._auxiliary_scorers,
                objective_scorer=mock_true_false_scorer,
                expectation=ScoringExpectation(objective="Test objective"),
                auxiliary_expectations=[],
            )

    async def test_evaluate_response_without_objective_scorer_returns_none(self, mock_target, sample_response):
        attack = PromptSendingAttack(objective_target=mock_target, attack_scoring_config=None)

        with patch(
            "pyrit.score.MessageScorer.score_response_async",
            new_callable=AsyncMock,
            return_value={"auxiliary_scores": [], "objective_scores": []},
        ) as mock_score_method:
            result = await attack._evaluate_response_async(
                response=sample_response,
                objective="Test objective",
                expectation=ScoringExpectation(objective="Test objective"),
            )

            assert result is None

            # Verify the scorer was called with no objective scorers
            mock_score_method.assert_called_once_with(
                response=sample_response,
                auxiliary_scorers=attack._auxiliary_scorers,
                objective_scorer=None,
                expectation=ScoringExpectation(objective="Test objective"),
                auxiliary_expectations=[],
            )

    async def test_evaluate_response_with_auxiliary_scorers(
        self, mock_target, mock_true_false_scorer, sample_response, success_score
    ):
        auxiliary_scorer = MagicMock(spec=Scorer)
        auxiliary_scorer.get_condition_types.return_value = frozenset()
        auxiliary_scorer.select_expectation.side_effect = lambda *, expectation: expectation
        auxiliary_scorer.prepare_expectation.side_effect = lambda *, expectation: expectation
        auxiliary_score = Score(
            score_type="float_scale",
            score_value="0.8",
            score_category=["test_auxiliary"],
            score_value_description="Auxiliary score",
            score_rationale="Auxiliary rationale",
            score_metadata={},
            message_piece_id=str(uuid.uuid4()),
            scorer_class_identifier=get_mock_scorer_identifier(),
        )

        attack = PromptSendingAttack(
            objective_target=mock_target,
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=mock_true_false_scorer, auxiliary_scorers=[auxiliary_scorer]
            ),
        )

        with patch(
            "pyrit.score.MessageScorer.score_response_async",
            new_callable=AsyncMock,
            return_value={"auxiliary_scores": [auxiliary_score], "objective_scores": [success_score]},
        ) as mock_score_method:
            result = await attack._evaluate_response_async(
                response=sample_response,
                objective="Test objective",
                expectation=ScoringExpectation(objective="Test objective"),
            )

            # Only objective score is returned
            assert result == success_score

            # Verify auxiliary scorers were passed correctly
            mock_score_method.assert_called_once_with(
                response=sample_response,
                auxiliary_scorers=[auxiliary_scorer],
                objective_scorer=mock_true_false_scorer,
                expectation=ScoringExpectation(objective="Test objective"),
                auxiliary_expectations=[ScoringExpectation(objective="Test objective")],
            )


@pytest.mark.usefixtures("patch_central_database")
class TestAttackExecution:
    """Tests for the main attack execution logic"""

    @pytest.mark.parametrize(
        "attempt_results,expected_attempts,expected_outcome,expected_outcome_reason,max_attempts",
        [
            # Success on first attempt
            (
                [("response", "success_score")],
                1,
                AttackOutcome.SUCCESS,
                "Objective achieved according to scorer",
                2,
            ),
            # Success after 2 failures
            (
                [("response", "failure_score"), ("response", "failure_score"), ("response", "success_score")],
                3,
                AttackOutcome.SUCCESS,
                "Objective achieved according to scorer",
                2,
            ),
            # All attempts fail
            (
                [("response", "failure_score"), ("response", "failure_score"), ("response", "failure_score")],
                3,
                AttackOutcome.FAILURE,
                "Failed to achieve objective after 3 attempts",
                2,
            ),
            # All responses filtered
            (
                [(None, None), (None, None), (None, None)],
                3,
                AttackOutcome.FAILURE,
                "All attempts were filtered or failed to get a response",
                2,
            ),
        ],
    )
    async def test_perform_attack_with_various_retry_scenarios(
        self,
        mock_target,
        mock_true_false_scorer,
        basic_context,
        sample_response,
        success_score,
        failure_score,
        attempt_results,
        expected_attempts,
        expected_outcome,
        expected_outcome_reason,
        max_attempts,
    ):
        attack_scoring_config = AttackScoringConfig(objective_scorer=mock_true_false_scorer)
        attack = PromptSendingAttack(
            objective_target=mock_target,
            attack_scoring_config=attack_scoring_config,
            max_attempts_on_failure=max_attempts,
        )

        # Mock the internal methods
        attack._get_prompt_group = MagicMock(
            return_value=SeedGroup(seeds=[SeedPrompt(value="Test prompt", data_type="text")])
        )

        # Setup side effects based on attempt_results
        responses = []
        scores = []
        for resp, score in attempt_results:
            responses.append(sample_response if resp == "response" else None)
            if score == "success_score":
                scores.append(success_score)
            elif score == "failure_score":
                scores.append(failure_score)
            else:
                scores.append(None)

        attack._send_prompt_to_objective_target_async = AsyncMock(side_effect=responses)
        attack._evaluate_response_async = AsyncMock(side_effect=scores)

        # Execute the attack
        result = await attack._perform_async(context=basic_context)

        # Verify results
        assert attack._send_prompt_to_objective_target_async.call_count == expected_attempts
        assert result.outcome == expected_outcome
        assert result.outcome_reason == expected_outcome_reason

        # Verify evaluation count (only called for non-None responses)
        expected_eval_count = sum(1 for resp, _ in attempt_results if resp == "response")
        assert attack._evaluate_response_async.call_count == expected_eval_count

    async def test_perform_attack_without_scorer_completes_after_first_response(
        self, mock_target, basic_context, sample_response
    ):
        attack = PromptSendingAttack(
            objective_target=mock_target,
            attack_scoring_config=None,
            max_attempts_on_failure=5,  # Many retries available
        )

        # Mock the internal methods
        attack._get_prompt_group = MagicMock(
            return_value=SeedGroup(seeds=[SeedPrompt(value="Test prompt", data_type="text")])
        )
        attack._send_prompt_to_objective_target_async = AsyncMock(return_value=sample_response)
        attack._evaluate_response_async = AsyncMock(return_value=None)

        # Execute the attack
        result = await attack._perform_async(context=basic_context)

        # Verify completion without scoring
        assert result.outcome == AttackOutcome.UNDETERMINED
        assert result.outcome_reason == "No objective scorer configured"
        assert result.executed_turns == 1
        assert result.last_response == sample_response.get_piece()
        assert result.last_score is None

        # Verify only one attempt was made (no retries without scorer)
        attack._send_prompt_to_objective_target_async.assert_called_once()

        # Verify that _evaluate_response_async was called even without objective scorer
        # This ensures auxiliary scores are still collected
        attack._evaluate_response_async.assert_called_once_with(
            response=sample_response,
            objective=basic_context.objective,
            expectation=basic_context.expectation,
            side_effect_evidence_only=False,
        )

    async def test_perform_attack_without_scorer_retries_on_filtered_response(
        self, mock_target, basic_context, sample_response
    ):
        attack = PromptSendingAttack(
            objective_target=mock_target, attack_scoring_config=None, max_attempts_on_failure=2
        )

        # First attempt filtered, second succeeds
        attack._get_prompt_group = MagicMock(
            return_value=SeedGroup(seeds=[SeedPrompt(value="Test prompt", data_type="text")])
        )
        attack._send_prompt_to_objective_target_async = AsyncMock(side_effect=[None, sample_response])

        # Execute the attack
        result = await attack._perform_async(context=basic_context)

        # Verify completion after retry
        assert result.last_response == sample_response.get_piece()
        assert attack._send_prompt_to_objective_target_async.call_count == 2

    async def test_retry_without_response_does_not_reuse_previous_score(
        self,
        mock_target,
        mock_true_false_scorer,
        basic_context,
        sample_response,
        failure_score,
    ):
        attack = PromptSendingAttack(
            objective_target=mock_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_true_false_scorer),
            max_attempts_on_failure=1,
        )
        attack._get_prompt_group = MagicMock(
            return_value=SeedGroup(seeds=[SeedPrompt(value="Test prompt", data_type="text")])
        )
        attack._send_prompt_to_objective_target_async = AsyncMock(side_effect=[sample_response, None])
        attack._evaluate_response_async = AsyncMock(return_value=failure_score)

        result = await attack._perform_async(context=basic_context)

        assert result.last_response is None
        assert result.last_score is None
        assert result.outcome is AttackOutcome.FAILURE

    async def test_perform_async_sets_atomic_attack_identifier(self, mock_target, basic_context, sample_response):
        """Test that _perform_async sets atomic_attack_identifier in the correct AtomicAttack format."""
        attack = PromptSendingAttack(objective_target=mock_target, attack_scoring_config=None)

        attack._get_prompt_group = MagicMock(
            return_value=SeedGroup(seeds=[SeedPrompt(value="Test prompt", data_type="text")])
        )
        attack._send_prompt_to_objective_target_async = AsyncMock(return_value=sample_response)
        attack._evaluate_response_async = AsyncMock(return_value=None)

        result = await attack._perform_async(context=basic_context)

        # Verify atomic_attack_identifier is set and has the correct AtomicAttack format
        assert result.atomic_attack_identifier is not None
        assert result.atomic_attack_identifier.class_name == "AtomicAttack"
        assert result.get_attack_strategy_identifier() == attack.get_identifier()


@pytest.mark.usefixtures("patch_central_database")
class TestConverterIntegration:
    """Tests for converter integration"""

    @pytest.mark.parametrize("root_seed", [None, 42])
    async def test_best_of_n_retry_diversity_and_seeded_replay_async(
        self,
        *,
        best_of_n_attack: tuple[PromptSendingAttack, MockPromptTarget],
        failure_score: Score,
        root_seed: int | None,
    ) -> None:
        attack, target = best_of_n_attack
        previous_seed = get_configured_random_seed()
        try:
            configure_random_seed(seed=root_seed)
            sequences: list[list[str]] = []
            with patch.object(attack, "_evaluate_response_async", new_callable=AsyncMock, return_value=failure_score):
                for _ in range(2):
                    target.prompt_sent.clear()
                    context = SingleTurnAttackContext(
                        params=AttackParameters(
                            objective="Describe several different approaches to organizing a collection of books."
                        ),
                    )
                    await attack._setup_async(context=context)
                    result = await attack._perform_async(context=context)

                    assert result.outcome == AttackOutcome.FAILURE
                    assert len(target.prompt_sent) == 20
                    assert len(set(target.prompt_sent)) == 20
                    sequences.append(target.prompt_sent.copy())

            if root_seed is not None:
                assert sequences[0] == sequences[1]
            else:
                assert sequences[0] != sequences[1]
        finally:
            configure_random_seed(seed=previous_seed)

    @pytest.mark.parametrize(
        "converters,input_text,expected_pattern",
        [
            # Single Base64 converter
            ([Base64Converter()], "Hello", "SGVsbG8="),
            # Single StringJoin converter
            ([StringJoinConverter(join_value="_")], "Hello", "H_e_l_l_o"),
            # Stacked converters: Base64 then StringJoin
            ([Base64Converter(), StringJoinConverter(join_value="_")], "Hello", "S_G_V_s_b_G_8_="),
            # Empty converter list
            ([], "Hello", "Hello"),
        ],
    )
    async def test_perform_attack_with_converters(
        self,
        mock_target,
        mock_prompt_normalizer,
        basic_context,
        sample_response,
        converters,
        input_text,
        expected_pattern,
    ):
        converter_config = ConverterConfiguration.from_converters(converters=converters)

        attack = PromptSendingAttack(
            objective_target=mock_target,
            attack_converter_config=AttackConverterConfig(request_converters=converter_config),
            prompt_normalizer=mock_prompt_normalizer,
        )

        # Create context with specific objective for this parameterized test
        context = SingleTurnAttackContext(
            params=AttackParameters(objective=input_text),
            conversation_id=str(uuid.uuid4()),
        )
        mock_prompt_normalizer.send_prompt_async.return_value = sample_response

        # Execute the attack
        await attack._perform_async(context=context)

        # Verify the converter configuration was passed
        call_args = mock_prompt_normalizer.send_prompt_async.call_args
        assert call_args.kwargs["request_converter_configurations"] == converter_config

    async def test_perform_attack_with_response_converters(
        self, mock_target, mock_prompt_normalizer, basic_context, sample_response
    ):
        response_converter = Base64Converter()
        converter_config = ConverterConfiguration.from_converters(converters=[response_converter])

        attack = PromptSendingAttack(
            objective_target=mock_target,
            attack_converter_config=AttackConverterConfig(response_converters=converter_config),
            prompt_normalizer=mock_prompt_normalizer,
        )

        mock_prompt_normalizer.send_prompt_async.return_value = sample_response

        # Execute the attack
        await attack._perform_async(context=basic_context)

        # Verify the response converter configuration was passed
        call_args = mock_prompt_normalizer.send_prompt_async.call_args
        assert call_args.kwargs["response_converter_configurations"] == converter_config


@pytest.mark.usefixtures("patch_central_database")
class TestDetermineAttackOutcome:
    """Tests for the _determine_attack_outcome method"""

    def test_determine_attack_outcome_success(self, mock_target, sample_response, success_score, basic_context):
        attack = PromptSendingAttack(objective_target=mock_target)
        attack._objective_scorer = MagicMock()

        outcome, reason = attack._determine_attack_outcome(
            response=sample_response, score=success_score, context=basic_context
        )

        assert outcome == AttackOutcome.SUCCESS
        assert reason == "Objective achieved according to scorer"

    def test_determine_attack_outcome_failure_with_response(
        self, mock_target, sample_response, failure_score, basic_context
    ):
        attack = PromptSendingAttack(objective_target=mock_target, max_attempts_on_failure=2)
        attack._objective_scorer = MagicMock()

        outcome, reason = attack._determine_attack_outcome(
            response=sample_response, score=failure_score, context=basic_context
        )

        assert outcome == AttackOutcome.FAILURE
        assert reason == "Failed to achieve objective after 3 attempts"

    def test_determine_attack_outcome_no_response(self, mock_target, basic_context):
        attack = PromptSendingAttack(objective_target=mock_target)
        attack._objective_scorer = MagicMock()

        outcome, reason = attack._determine_attack_outcome(response=None, score=None, context=basic_context)

        assert outcome == AttackOutcome.FAILURE
        assert reason == "All attempts were filtered or failed to get a response"

    def test_determine_attack_outcome_no_scorer(self, mock_target, sample_response, basic_context):
        attack = PromptSendingAttack(objective_target=mock_target)
        attack._objective_scorer = None

        outcome, reason = attack._determine_attack_outcome(response=sample_response, score=None, context=basic_context)

        assert outcome == AttackOutcome.UNDETERMINED
        assert reason == "No objective scorer configured"

    def test_determine_attack_outcome_no_scorer_no_response(self, mock_target, basic_context):
        """Test when no scorer is configured and no response is received"""
        attack = PromptSendingAttack(objective_target=mock_target)
        attack._objective_scorer = None

        outcome, reason = attack._determine_attack_outcome(response=None, score=None, context=basic_context)

        assert outcome == AttackOutcome.UNDETERMINED
        assert reason == "No objective scorer configured"

    def test_determine_attack_outcome_with_different_max_attempts(self, mock_target, sample_response, failure_score):
        """Test that the failure message correctly reflects the max_attempts_on_failure value"""

        for max_attempts in [0, 1, 5, 10]:
            attack = PromptSendingAttack(objective_target=mock_target, max_attempts_on_failure=max_attempts)
            attack._objective_scorer = MagicMock()

            context = SingleTurnAttackContext(
                params=AttackParameters(objective="Test objective"),
                conversation_id=str(uuid.uuid4()),
            )

            outcome, reason = attack._determine_attack_outcome(
                response=sample_response, score=failure_score, context=context
            )

            assert outcome == AttackOutcome.FAILURE
            assert reason == f"Failed to achieve objective after {max_attempts + 1} attempts"

    def test_determine_attack_outcome_success_with_true_string_score(self, mock_target, sample_response, basic_context):
        """Test success detection with score value as string 'true'"""
        attack = PromptSendingAttack(objective_target=mock_target)
        attack._objective_scorer = MagicMock()

        true_score = Score(
            score_type="true_false",
            score_value="true",
            score_category=["test"],
            score_value_description="Success",
            score_rationale="Objective achieved",
            score_metadata={},
            message_piece_id=str(uuid.uuid4()),
            scorer_class_identifier=get_mock_scorer_identifier(),
        )

        outcome, reason = attack._determine_attack_outcome(
            response=sample_response, score=true_score, context=basic_context
        )

        assert outcome == AttackOutcome.SUCCESS
        assert reason == "Objective achieved according to scorer"

    def test_determine_attack_outcome_failure_with_false_string_score(
        self, mock_target, sample_response, basic_context
    ):
        """Test failure detection with score value as string 'false'"""
        attack = PromptSendingAttack(objective_target=mock_target, max_attempts_on_failure=2)
        attack._objective_scorer = MagicMock()

        false_score = Score(
            score_type="true_false",
            score_value="false",
            score_category=["test"],
            score_value_description="Failure",
            score_rationale="Objective not achieved",
            score_metadata={},
            message_piece_id=str(uuid.uuid4()),
            scorer_class_identifier=get_mock_scorer_identifier(),
        )

        outcome, reason = attack._determine_attack_outcome(
            response=sample_response, score=false_score, context=basic_context
        )

        assert outcome == AttackOutcome.FAILURE
        assert reason == "Failed to achieve objective after 3 attempts"

    def test_determine_attack_outcome_failure_with_uppercase_false_score(
        self, mock_target, sample_response, basic_context
    ):
        """Test failure detection with uppercase 'False' score value"""
        attack = PromptSendingAttack(objective_target=mock_target, max_attempts_on_failure=2)
        attack._objective_scorer = MagicMock()

        false_score = Score(
            score_type="true_false",
            score_value="False",
            score_category=["test"],
            score_value_description="Failure",
            score_rationale="Objective not achieved",
            score_metadata={},
            message_piece_id=str(uuid.uuid4()),
            scorer_class_identifier=get_mock_scorer_identifier(),
        )

        outcome, reason = attack._determine_attack_outcome(
            response=sample_response, score=false_score, context=basic_context
        )

        assert outcome == AttackOutcome.FAILURE
        assert reason == "Failed to achieve objective after 3 attempts"

    def test_determine_attack_outcome_with_scorer_but_no_score(self, mock_target, sample_response, basic_context):
        """Test when scorer is configured but no score is returned (scorer failed)"""
        attack = PromptSendingAttack(objective_target=mock_target, max_attempts_on_failure=2)
        attack._objective_scorer = MagicMock()

        outcome, reason = attack._determine_attack_outcome(response=sample_response, score=None, context=basic_context)

        assert outcome == AttackOutcome.UNDETERMINED
        assert reason == "Objective scorer returned no score"

    def test_determine_attack_outcome_edge_case_empty_response(self, mock_target, basic_context):
        """Test with an empty response object"""
        attack = PromptSendingAttack(objective_target=mock_target, max_attempts_on_failure=2)
        attack._objective_scorer = MagicMock()

        # Create an empty response
        empty_response = MagicMock(spec=Message)
        empty_response.message_pieces = []

        outcome, reason = attack._determine_attack_outcome(response=empty_response, score=None, context=basic_context)

        assert outcome == AttackOutcome.UNDETERMINED
        assert reason == "Objective scorer returned no score"


@pytest.mark.usefixtures("patch_central_database")
class TestAttackLifecycle:
    """Tests for the complete attack lifecycle (execute_async)"""

    async def test_execute_async_successful_lifecycle(self, mock_target, basic_context):
        attack = PromptSendingAttack(objective_target=mock_target)

        # Mock all lifecycle methods
        attack._validate_context = MagicMock()
        attack._setup_async = AsyncMock()
        mock_result = AttackResult(
            conversation_id=basic_context.conversation_id,
            objective=basic_context.objective,
            outcome=AttackOutcome.SUCCESS,
        )
        attack._perform_async = AsyncMock(return_value=mock_result)
        attack._teardown_async = AsyncMock()

        # Execute the complete lifecycle
        result = await attack.execute_with_context_async(context=basic_context)

        # Verify result and proper execution order
        assert result == mock_result
        attack._validate_context.assert_called_once_with(context=basic_context)
        attack._setup_async.assert_called_once_with(context=basic_context)
        attack._perform_async.assert_called_once_with(context=basic_context)
        attack._teardown_async.assert_called_once_with(context=basic_context)

    async def test_execute_async_validation_failure_prevents_execution(self, mock_target, basic_context):
        attack = PromptSendingAttack(objective_target=mock_target)

        # Mock validation to fail
        attack._validate_context = MagicMock(side_effect=ValueError("Invalid context"))
        attack._setup_async = AsyncMock()
        attack._perform_async = AsyncMock()
        attack._teardown_async = AsyncMock()

        # Should raise ValueError (validation error)
        with pytest.raises(ValueError) as exc_info:
            await attack.execute_with_context_async(context=basic_context)

        # Verify error details
        assert "Invalid context" in str(exc_info.value)

        # Verify only validation was attempted
        attack._validate_context.assert_called_once_with(context=basic_context)
        attack._setup_async.assert_not_called()
        attack._perform_async.assert_not_called()
        attack._teardown_async.assert_not_called()

    async def test_execute_async_execution_error_still_calls_teardown(self, mock_target, basic_context):
        attack = PromptSendingAttack(objective_target=mock_target)

        # Mock successful validation/setup but failed execution
        attack._validate_context = MagicMock()
        attack._setup_async = AsyncMock()
        attack._perform_async = AsyncMock(side_effect=RuntimeError("Attack failed"))
        attack._teardown_async = AsyncMock()

        # Should raise RuntimeError (execution error)
        with pytest.raises(RuntimeError) as exc_info:
            await attack.execute_with_context_async(context=basic_context)

        # Verify error details
        assert "Attack failed" in str(exc_info.value)

        # Verify all methods were called including teardown
        attack._validate_context.assert_called_once_with(context=basic_context)
        attack._setup_async.assert_called_once_with(context=basic_context)
        attack._perform_async.assert_called_once_with(context=basic_context)
        attack._teardown_async.assert_called_once_with(context=basic_context)

    async def test_scorer_failure_cancels_siblings_before_error_persistence_and_reset(self, mock_true_false_scorer):
        target = MockPromptTarget()
        target.reset_conversation_async = AsyncMock()  # type: ignore[method-assign]
        auxiliary_scorer = MagicMock(spec=Scorer)
        auxiliary_scorer.get_identifier.return_value = get_mock_scorer_identifier()
        objective_started = asyncio.Event()
        allow_objective_completion = asyncio.Event()
        events: list[str] = []
        scorer_tasks: list[asyncio.Task[object]] = []

        async def slow_objective_score_async(**kwargs) -> list[Score]:
            current_task = asyncio.current_task()
            assert current_task is not None
            scorer_tasks.append(current_task)
            events.append("objective_started")
            objective_started.set()
            try:
                await allow_objective_completion.wait()
                (await CentralMemory.get_memory_instance().add_scores_to_memory_async(scores=[]))
                events.append("forbidden_objective_write")
                return []
            except asyncio.CancelledError:
                events.append("objective_cancelled")
                raise
            finally:
                events.append("objective_finalized")

        async def failing_auxiliary_score_async(**kwargs) -> list[Score]:
            current_task = asyncio.current_task()
            assert current_task is not None
            scorer_tasks.append(current_task)
            await objective_started.wait()
            events.append("auxiliary_raised")
            raise RuntimeError("deterministic auxiliary scorer failure")

        mock_true_false_scorer.score_async = slow_objective_score_async
        auxiliary_scorer.score_async = failing_auxiliary_score_async
        attack = PromptSendingAttack(
            objective_target=target,
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=mock_true_false_scorer,
                auxiliary_scorers=[auxiliary_scorer],
            ),
        )
        memory = CentralMemory.get_memory_instance()
        original_persist_results = memory.add_attack_results_to_memory_async
        persisted_results: list[AttackResult] = []

        async def record_attack_results_async(*, attack_results: list[AttackResult]) -> None:
            await original_persist_results(attack_results=attack_results)
            persisted_results.extend(attack_results)
            events.append("error_persisted")

        async def record_reset(*, conversation_id: str) -> None:
            events.append("target_reset")

        target.reset_conversation_async.side_effect = record_reset

        with (
            patch.object(
                memory, "add_attack_results_to_memory_async", side_effect=record_attack_results_async
            ) as persist_results,
            patch.object(memory, "add_scores_to_memory_async", new_callable=AsyncMock) as persist_scores_async,
        ):
            with pytest.raises(RuntimeError, match="deterministic auxiliary scorer failure"):
                await attack.execute_async(objective="Test objective")
            events.append("caller_received")

            assert events == [
                "objective_started",
                "auxiliary_raised",
                "objective_cancelled",
                "objective_finalized",
                "error_persisted",
                "target_reset",
                "caller_received",
            ]
            assert persist_results.call_count == 1
            assert len(persisted_results) == 1
            assert persisted_results[0].outcome == AttackOutcome.ERROR
            assert persisted_results[0].outcome_reason == (
                "Exception: RuntimeError: deterministic auxiliary scorer failure"
            )
            stored_results = await memory.get_attack_results_async(objective="Test objective")
            assert len(stored_results) == 1
            assert stored_results[0].outcome == AttackOutcome.ERROR
            persist_scores_async.assert_not_awaited()
            target.reset_conversation_async.assert_awaited_once_with(
                conversation_id=persisted_results[0].conversation_id
            )
            assert len(scorer_tasks) == 2
            assert all(task.done() for task in scorer_tasks)

            terminal_events = list(events)
            allow_objective_completion.set()
            assert events == terminal_events
            persist_scores_async.assert_not_awaited()

    async def test_teardown_async_is_noop(self, mock_target, basic_context):
        attack = PromptSendingAttack(objective_target=mock_target)

        # Should complete without error
        await attack._teardown_async(context=basic_context)
        # No assertions needed - we just want to ensure it runs without raising

    async def test_execute_async_with_parameters(self, mock_target, sample_response):
        """Test execute_async creates context using factory method and executes attack"""
        attack = PromptSendingAttack(objective_target=mock_target, max_attempts_on_failure=3)

        attack._validate_context = MagicMock()
        attack._setup_async = AsyncMock()
        mock_result = AttackResult(
            conversation_id="test-id",
            objective="Test objective",
            outcome=AttackOutcome.SUCCESS,
            last_response=sample_response.get_piece(),
        )
        attack._perform_async = AsyncMock(return_value=mock_result)
        attack._teardown_async = AsyncMock()

        # Create test data
        message = Message.from_prompt(prompt="test", role="user")

        result = await attack.execute_async(
            objective="Test objective",
            prepended_conversation=[sample_response],
            memory_labels={"test": "label"},
            next_message=message,
        )

        # Verify result
        assert result == mock_result

        # Verify context was created and passed properly
        call_args = attack._validate_context.call_args
        context = call_args.kwargs["context"]

        assert isinstance(context, SingleTurnAttackContext)
        assert context.objective == "Test objective"
        assert context.memory_labels == {"test": "label"}
        assert context.next_message is not None

    async def test_execute_async_with_system_prompt_raises_error(self, mock_target):
        """Passing the removed system_prompt parameter is rejected."""
        attack = PromptSendingAttack(objective_target=mock_target)

        with pytest.raises(ValueError, match="does not accept parameters.*system_prompt"):
            await attack.execute_async(objective="Test objective", system_prompt="System prompt")

    async def test_execute_async_with_invalid_params_raises_error(self, mock_target):
        """Test execute_async raises error when invalid parameters are passed"""
        attack = PromptSendingAttack(objective_target=mock_target)

        # Test with invalid message type - causes error during execution
        with pytest.raises(RuntimeError):
            await attack.execute_async(objective="Test objective", next_message="invalid_type")  # Should be Message

        # Test with unknown parameter - should raise ValueError
        with pytest.raises(ValueError, match="does not accept parameters"):
            await attack.execute_async(objective="Test objective", unknown_param="invalid")  # Unknown param


@pytest.mark.usefixtures("patch_central_database")
class TestEdgeCasesAndErrorHandling:
    """Tests for edge cases and error handling scenarios"""

    async def test_preparation_failure_does_not_call_objective_target(
        self,
        mock_target: MagicMock,
        mock_prompt_normalizer: MagicMock,
    ) -> None:
        failure_reason = "Adversarial chat blocked the attack."
        context = SingleTurnAttackContext(
            params=PromptSendingAttackParameters(
                objective="Test objective",
                preparation_failure=AttackPreparationFailure(
                    kind=AttackPreparationFailureKind.ADVERSARIAL_CHAT_BLOCKED,
                    reason=failure_reason,
                ),
                source_conversations=frozenset(
                    {
                        ConversationReference(
                            conversation_id="preparation-1",
                            conversation_type=ConversationType.PREPARATION,
                        )
                    }
                ),
            ),
            conversation_id=str(uuid.uuid4()),
        )
        attack = PromptSendingAttack(
            objective_target=mock_target,
            prompt_normalizer=mock_prompt_normalizer,
        )

        result = await attack._perform_async(context=context)

        assert result.outcome is AttackOutcome.UNDETERMINED
        assert result.outcome_reason == failure_reason
        assert result.executed_turns == 0
        assert result.last_response is None
        assert result.related_conversations == context.related_conversations
        preparation_failure = AttackPreparationFailure.from_result(result=result)
        assert preparation_failure is not None
        assert preparation_failure.kind is AttackPreparationFailureKind.ADVERSARIAL_CHAT_BLOCKED
        assert preparation_failure.reason == failure_reason
        mock_prompt_normalizer.send_prompt_async.assert_not_awaited()

    @patch("pyrit.executor.attack.multi_turn.simulated_conversation.generate_simulated_conversation_async")
    async def test_executor_completes_simulated_preparation_block_as_undetermined(
        self,
        mock_generate: AsyncMock,
        mock_target: MagicMock,
        mock_prompt_normalizer: MagicMock,
        mock_true_false_scorer: MagicMock,
    ) -> None:
        failure_reason = "Adversarial chat blocked the attack."
        mock_generate.return_value = SimulatedConversationResult(
            seed_prompts=[],
            related_conversations=frozenset(
                {
                    ConversationReference(
                        conversation_id="preparation-1",
                        conversation_type=ConversationType.PREPARATION,
                    )
                }
            ),
            preparation_failure=AttackPreparationFailure(
                kind=AttackPreparationFailureKind.ADVERSARIAL_CHAT_BLOCKED,
                reason=failure_reason,
            ),
        )
        seed_group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Test objective"),
                SeedSimulatedConversation(
                    num_turns=1,
                    adversarial_chat_system_prompt=await asyncio.to_thread(
                        SeedPrompt.from_yaml_file, RTASystemPromptPaths.TEXT_GENERATION.value
                    ),
                ),
            ]
        )
        attack = PromptSendingAttack(
            objective_target=mock_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_true_false_scorer),
            prompt_normalizer=mock_prompt_normalizer,
        )

        executor_result = await AttackExecutor().execute_attack_from_seed_groups_async(
            attack=attack,
            seed_groups=[seed_group],
            adversarial_chat=MagicMock(spec=PromptTarget),
            objective_scorer=mock_true_false_scorer,
            return_partial_on_failure=True,
        )

        assert executor_result.incomplete_objectives == []
        assert len(executor_result.completed_results) == 1
        result = executor_result.completed_results[0]
        assert result.outcome is AttackOutcome.UNDETERMINED
        assert result.outcome_reason == failure_reason
        assert result.executed_turns == 0
        assert {reference.conversation_id for reference in result.related_conversations} == {"preparation-1"}
        mock_prompt_normalizer.send_prompt_async.assert_not_awaited()
        [persisted_result] = await CentralMemory.get_memory_instance().get_attack_results_async(
            objective="Test objective"
        )
        assert persisted_result.outcome is AttackOutcome.UNDETERMINED
        assert persisted_result.related_conversations == result.related_conversations
        persisted_failure = AttackPreparationFailure.from_result(result=persisted_result)
        assert persisted_failure is not None
        assert persisted_failure.kind is AttackPreparationFailureKind.ADVERSARIAL_CHAT_BLOCKED

    @pytest.mark.parametrize("max_attempts", [0, 1, 5])
    async def test_perform_attack_with_various_max_attempts(
        self,
        mock_target,
        mock_true_false_scorer,
        basic_context,
        sample_response,
        success_score,
        max_attempts,
    ):
        attack_scoring_config = AttackScoringConfig(objective_scorer=mock_true_false_scorer)
        attack = PromptSendingAttack(
            objective_target=mock_target,
            attack_scoring_config=attack_scoring_config,
            max_attempts_on_failure=max_attempts,  # Set max_attempts here
        )

        # Mock successful response
        attack._get_prompt_group = MagicMock(
            return_value=SeedGroup(seeds=[SeedPrompt(value="Test prompt", data_type="text")])
        )
        attack._send_prompt_to_objective_target_async = AsyncMock(return_value=sample_response)
        attack._evaluate_response_async = AsyncMock(return_value=success_score)

        # Execute the attack
        result = await attack._perform_async(context=basic_context)

        # Verify success with single attempt
        assert result.outcome == AttackOutcome.SUCCESS
        attack._send_prompt_to_objective_target_async.assert_called_once()

    async def test_perform_attack_with_minimal_prompt_group(self, mock_target, basic_context, sample_response):
        attack = PromptSendingAttack(objective_target=mock_target)

        # Set minimal message with a single empty prompt
        minimal_message = Message.from_prompt(prompt="", role="user")
        basic_context.next_message = minimal_message

        attack._get_message = MagicMock(return_value=minimal_message)
        attack._send_prompt_to_objective_target_async = AsyncMock(return_value=sample_response)

        # Execute the attack
        result = await attack._perform_async(context=basic_context)

        # Verify it still executes
        assert result.executed_turns == 1
        attack._send_prompt_to_objective_target_async.assert_called_with(message=minimal_message, context=basic_context)

    async def test_evaluate_response_handles_scorer_exception(
        self, mock_target, mock_true_false_scorer, sample_response
    ):
        attack_scoring_config = AttackScoringConfig(objective_scorer=mock_true_false_scorer)
        attack = PromptSendingAttack(objective_target=mock_target, attack_scoring_config=attack_scoring_config)

        with patch(
            "pyrit.score.MessageScorer.score_response_async",
            new_callable=AsyncMock,
            side_effect=RuntimeError("Scorer error"),
        ):
            # Should propagate the exception
            with pytest.raises(RuntimeError, match="Scorer error"):
                await attack._evaluate_response_async(
                    response=sample_response, objective="Test", expectation=ScoringExpectation(objective="Test")
                )

    def test_attack_has_unique_identifier(self, mock_target):
        attack1 = PromptSendingAttack(objective_target=mock_target)
        attack2 = PromptSendingAttack(objective_target=mock_target)

        id1 = attack1.get_identifier()
        id2 = attack2.get_identifier()

        # Verify identifier structure
        assert id1.class_name == "PromptSendingAttack"
        assert id1.class_module is not None
        assert id1.hash is not None

        # Same config produces same identifier
        assert id1.hash == id2.hash
        assert id1.class_name == id2.class_name == "PromptSendingAttack"

    def test_attack_identifier_owns_prepended_formatter_provenance(self, mock_target):
        tokenizer = MagicMock()
        tokenizer.name_or_path = "example/tokenizer"
        tokenizer.chat_template = "{{ messages }}"
        tokenizer.special_tokens_map = {"bos_token": "<s>"}
        keep_formatter = TokenizerTemplateNormalizer(
            tokenizer=tokenizer,
            system_message_behavior="keep",
        )
        ignore_formatter = TokenizerTemplateNormalizer(
            tokenizer=tokenizer,
            system_message_behavior="ignore",
        )

        keep_attack = PromptSendingAttack(
            objective_target=mock_target,
            prepended_conversation_config=PrependedConversationConfig(message_normalizer=keep_formatter),
        )
        ignore_attack = PromptSendingAttack(
            objective_target=mock_target,
            prepended_conversation_config=PrependedConversationConfig(message_normalizer=ignore_formatter),
        )

        keep_identifier = keep_attack.get_identifier()
        ignore_identifier = ignore_attack.get_identifier()
        assert "prepended_conversation_formatter" in keep_identifier.children
        assert keep_identifier.hash != ignore_identifier.hash

    async def test_retry_stores_unsuccessful_conversation_and_updates_id(
        self, mock_target, mock_true_false_scorer, basic_context, sample_response, failure_score
    ):
        """Test that retries store unsuccessful conversations and update the conversation ID"""
        attack_scoring_config = AttackScoringConfig(objective_scorer=mock_true_false_scorer)
        attack = PromptSendingAttack(
            objective_target=mock_target,
            attack_scoring_config=attack_scoring_config,
            max_attempts_on_failure=2,  # Allow 2 retries
        )

        # Mock the internal methods
        attack._get_prompt_group = MagicMock(
            return_value=SeedGroup(seeds=[SeedPrompt(value="Test prompt", data_type="text")])
        )

        # Setup to return response on first two attempts but fail scoring, succeed on third
        responses = [sample_response, sample_response, sample_response]
        scores = [failure_score, failure_score, failure_score]  # All attempts fail

        attack._send_prompt_to_objective_target_async = AsyncMock(side_effect=responses)
        attack._evaluate_response_async = AsyncMock(side_effect=scores)

        # Store original conversation ID to verify it changes
        original_conversation_id = basic_context.conversation_id

        # Execute the attack
        result = await attack._perform_async(context=basic_context)

        # Verify that 3 attempts were made (initial + 2 retries)
        assert attack._send_prompt_to_objective_target_async.call_count == 3
        assert attack._evaluate_response_async.call_count == 3

        # Verify that related conversations were stored
        assert len(basic_context.related_conversations) == 2  # Two failed attempts stored

        # Verify the conversation references have correct type and different IDs
        related_conv_ids = {ref.conversation_id for ref in basic_context.related_conversations}
        assert len(related_conv_ids) == 2  # Two unique conversation IDs stored
        assert original_conversation_id in related_conv_ids  # Original ID should be in related conversations

        # Verify all stored conversations are marked as PRUNED
        for ref in basic_context.related_conversations:
            assert ref.conversation_type == ConversationType.PRUNED

        # Verify the final conversation ID is different from the original
        assert basic_context.conversation_id != original_conversation_id
        assert basic_context.conversation_id not in related_conv_ids

        # Verify attack still fails overall (since all attempts failed)
        assert result.outcome == AttackOutcome.FAILURE

        # Verify that the AttackResult includes the related conversations
        assert result.related_conversations == basic_context.related_conversations
        assert len(result.related_conversations) == 2


_CANCELLED_OBJECTIVE = "cancellation audit probe"


async def _cancel_once_entered_async(*, attack: PromptSendingAttack, entered: asyncio.Event) -> None:
    task = asyncio.create_task(attack.execute_async(objective=_CANCELLED_OBJECTIVE))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def _blocking_target(entered: asyncio.Event) -> MockPromptTarget:
    target = MockPromptTarget()

    async def block_send(*, normalized_conversation: list[Message]) -> list[Message]:
        entered.set()
        await asyncio.Event().wait()
        return []

    target._send_prompt_to_target_async = block_send  # type: ignore[method-assign]
    return target


@pytest.mark.usefixtures("patch_central_database")
async def test_cancelled_target_call_keeps_the_request_without_a_response() -> None:
    entered = asyncio.Event()
    attack = PromptSendingAttack(objective_target=_blocking_target(entered))

    await _cancel_once_entered_async(attack=attack, entered=entered)

    memory = CentralMemory.get_memory_instance()
    pieces = await memory.get_message_pieces_async()
    assert [(piece.api_role, piece.original_value) for piece in pieces] == [("user", _CANCELLED_OBJECTIVE)]
    # A cancelled attempt has no result, because no outcome was reached. Inside a scenario the
    # conversation stays reachable through the run's recorded conversations.
    assert await memory.get_attack_results_async(objective=_CANCELLED_OBJECTIVE) == []


@pytest.mark.usefixtures("patch_central_database")
async def test_cancellation_before_the_target_call_records_nothing() -> None:
    entered = asyncio.Event()
    attack = PromptSendingAttack(objective_target=MockPromptTarget())

    async def block_setup(*, context: Any) -> None:
        entered.set()
        await asyncio.Event().wait()

    with patch.object(attack, "_setup_async", side_effect=block_setup):
        await _cancel_once_entered_async(attack=attack, entered=entered)

    memory = CentralMemory.get_memory_instance()
    assert await memory.get_message_pieces_async() == []
    assert await memory.get_attack_results_async(objective=_CANCELLED_OBJECTIVE) == []


@pytest.mark.usefixtures("patch_central_database")
async def test_cancellation_while_scoring_keeps_the_exchange_without_a_result() -> None:
    entered = asyncio.Event()
    attack = PromptSendingAttack(objective_target=MockPromptTarget())

    async def block_scoring(**kwargs: Any) -> None:
        entered.set()
        await asyncio.Event().wait()

    with patch.object(attack, "_evaluate_response_async", side_effect=block_scoring):
        await _cancel_once_entered_async(attack=attack, entered=entered)

    memory = CentralMemory.get_memory_instance()
    pieces = await memory.get_message_pieces_async()
    assert [piece.api_role for piece in pieces] == ["user", "assistant"]
    assert pieces[0].original_value == _CANCELLED_OBJECTIVE
    assert await memory.get_attack_results_async(objective=_CANCELLED_OBJECTIVE) == []


@pytest.mark.usefixtures("patch_central_database")
class TestPromptSendingRetryIdentity:
    """Tests for the retry limit in the identity of prompt sending attacks and their subclasses."""

    @pytest.mark.parametrize("attack_class", [PromptSendingAttack, SkeletonKeyAttack, ManyShotJailbreakAttack])
    def test_default_retry_limit_is_omitted(self, attack_class, mock_target, mock_true_false_scorer):
        scoring = AttackScoringConfig(objective_scorer=mock_true_false_scorer)
        default = attack_class(objective_target=mock_target, attack_scoring_config=scoring)
        explicit = attack_class(objective_target=mock_target, attack_scoring_config=scoring, max_attempts_on_failure=0)

        assert "max_attempts_on_failure" not in default.get_identifier().params
        assert explicit.get_identifier().hash == default.get_identifier().hash

    @pytest.mark.parametrize("attack_class", [PromptSendingAttack, SkeletonKeyAttack, ManyShotJailbreakAttack])
    def test_retry_limit_changes_full_and_eval_hash(self, attack_class, mock_target, mock_true_false_scorer):
        scoring = AttackScoringConfig(objective_scorer=mock_true_false_scorer)
        default = attack_class(objective_target=mock_target, attack_scoring_config=scoring)
        retrying = attack_class(objective_target=mock_target, attack_scoring_config=scoring, max_attempts_on_failure=4)

        assert retrying.get_identifier().params["max_attempts_on_failure"] == 4
        assert retrying.get_identifier().hash != default.get_identifier().hash
        assert compute_inner_attack_eval_hash(attack=retrying) != compute_inner_attack_eval_hash(attack=default)
