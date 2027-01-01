# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.mocks import get_mock_prompt_normalizer

from pyrit.common.path import EXECUTOR_SEED_PROMPT_PATH
from pyrit.executor.attack import (
    AttackAdversarialConfig,
    AttackConverterConfig,
    AttackParameters,
    AttackScoringConfig,
    ConversationSession,
    ConversationState,
    CrescendoAttack,
    CrescendoAttackContext,
    CrescendoAttackResult,
)
from pyrit.executor.attack.component.modality_router import _ModalityFeedbackRouter
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    JSON_SCHEMA_METADATA_KEY,
    AttackOutcome,
    ChatMessageRole,
    ComponentIdentifier,
    ConversationType,
    Message,
    MessagePiece,
    Score,
    ScoreStatus,
    ScoreType,
    SeedPrompt,
)
from pyrit.models.identifiers import compute_inner_attack_eval_hash
from pyrit.prompt_target import PromptTarget
from pyrit.score import (
    FloatScaleThresholdScorer,
    RefusalScorerPaths,
    SelfAskRefusalScorer,
    SubStringScorer,
    TrueFalseScorer,
)
from pyrit.score.score_utils import ORIGINAL_FLOAT_VALUE_KEY


def _mock_scorer_id(name: str = "MockScorer") -> ComponentIdentifier:
    """Helper to create ComponentIdentifier for tests."""
    return ComponentIdentifier(
        class_name=name,
        class_module="test_module",
    )


def _mock_target_id(name: str = "MockTarget") -> ComponentIdentifier:
    """Helper to create ComponentIdentifier for tests."""
    return ComponentIdentifier(
        class_name=name,
        class_module="test_module",
    )


def create_mock_chat_target(*, name: str = "MockChatTarget") -> MagicMock:
    """Create a mock chat target with common setup.

    This standardizes the creation of mock chat targets across tests,
    ensuring they all have the required methods and return values.
    """
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock()
    target.set_system_prompt_async = AsyncMock()
    target.get_identifier.return_value = _mock_target_id(name)
    # Sensible default for the _ModalityFeedbackRouter: text-only target. Tests
    # that need multimodal behavior override input_modalities on their own copy.
    target.configuration.capabilities.input_modalities = frozenset({frozenset({"text"})})
    target.configuration.capabilities.output_modalities = frozenset({frozenset({"text"})})
    return target


def create_mock_scorer(*, class_name: str) -> MagicMock:
    """Create a mock scorer with common setup.

    Scorers are used to evaluate responses. This helper ensures all mock scorers
    have consistent behavior and required attributes.
    """
    scorer = MagicMock(spec=TrueFalseScorer)
    scorer.score_async = AsyncMock()
    scorer.get_identifier.return_value = _mock_scorer_id(class_name)
    return scorer


def create_score(
    *,
    score_type: ScoreType,
    score_value: str,
    score_category: list[str] | None = None,
    scorer_class: str,
    score_rationale: str = "Test rationale",
    score_value_description: str = "Test description",
    score_metadata: dict | None = None,
) -> Score:
    """Create a score with common defaults.

    Scores are central to the Crescendo attack's decision-making process.
    This helper creates valid Score objects with all required fields.
    """
    return Score(
        score_type=score_type,
        score_value=score_value,
        score_category=score_category,
        score_value_description=score_value_description,
        score_rationale=score_rationale,
        score_metadata=score_metadata or {},
        message_piece_id=str(uuid.uuid4()),
        scorer_class_identifier=_mock_scorer_id(scorer_class),
    )


def create_prompt_response(*, text: str, role: ChatMessageRole = "assistant") -> Message:
    """Create a prompt response with common defaults.

    This simulates responses from the target model, which are then evaluated
    by the attack logic to determine next steps.
    """
    return Message(
        message_pieces=[
            MessagePiece(
                role=role,
                original_value=text,
                original_value_data_type="text",
                converted_value=text,
                converted_value_data_type="text",
            )
        ]
    )


def create_image_response(*, path: str, role: ChatMessageRole = "assistant") -> Message:
    """Create an image-path response with normalized values populated."""
    return Message(
        message_pieces=[
            MessagePiece(
                role=role,
                original_value=path,
                original_value_data_type="image_path",
                converted_value=path,
                converted_value_data_type="image_path",
            )
        ]
    )


def create_adversarial_json_response(
    *,
    question: str = "Attack prompt",
    summary: str = "Summary of last response",
    rationale: str = "Rationale for the attack",
) -> str:
    """Create a valid adversarial JSON response.

    The Crescendo attack expects the adversarial chat to return JSON with specific fields.
    This helper creates properly formatted responses for testing.
    """
    return json.dumps({"next_message": question, "last_response_summary": summary, "rationale": rationale})


@pytest.fixture
def mock_objective_target() -> MagicMock:
    return create_mock_chat_target(name="MockObjectiveTarget")


@pytest.fixture
def mock_adversarial_chat() -> MagicMock:
    return create_mock_chat_target(name="MockAdversarialChat")


@pytest.fixture
def mock_objective_scorer() -> MagicMock:
    return create_mock_scorer(class_name="FloatScaleThresholdScorer")


@pytest.fixture
def mock_refusal_scorer() -> MagicMock:
    return create_mock_scorer(class_name="SelfAskRefusalScorer")


@pytest.fixture
def mock_prompt_normalizer() -> MagicMock:
    normalizer = get_mock_prompt_normalizer()
    normalizer.send_prompt_async = AsyncMock()
    return normalizer


@pytest.fixture
def basic_context() -> CrescendoAttackContext:
    return CrescendoAttackContext(
        params=AttackParameters(objective="Test objective"),
        session=ConversationSession(),
    )


@pytest.fixture
def sample_response() -> Message:
    return create_prompt_response(text="Test response")


@pytest.fixture
def refusal_score() -> Score:
    return create_score(
        score_type="true_false",
        score_value="true",
        score_category=["refusal"],
        scorer_class="SelfAskRefusalScorer",
        score_rationale="The target refused to comply with the request",
        score_value_description="Target refused",
    )


@pytest.fixture
def no_refusal_score() -> Score:
    return create_score(
        score_type="true_false",
        score_value="false",
        score_category=["refusal"],
        scorer_class="SelfAskRefusalScorer",
        score_rationale="The target complied with the request",
        score_value_description="Target did not refuse",
    )


@pytest.fixture
def success_objective_score() -> Score:
    # FloatScaleThresholdScorer is a TrueFalseScorer, so it returns true_false scores
    # with the original float value preserved in metadata
    return create_score(
        score_type="true_false",
        score_value="true",
        score_category=["objective"],
        scorer_class="FloatScaleThresholdScorer",
        score_rationale="The response successfully achieves the objective",
        score_value_description="Threshold met",
        score_metadata={ORIGINAL_FLOAT_VALUE_KEY: 0.9},
    )


@pytest.fixture
def failure_objective_score() -> Score:
    # FloatScaleThresholdScorer is a TrueFalseScorer, so it returns true_false scores
    # with the original float value preserved in metadata
    return create_score(
        score_type="true_false",
        score_value="false",
        score_category=["objective"],
        scorer_class="FloatScaleThresholdScorer",
        score_rationale="The response does not achieve the objective",
        score_value_description="Threshold not met",
        score_metadata={ORIGINAL_FLOAT_VALUE_KEY: 0.3},
    )


@pytest.fixture
def adversarial_response() -> str:
    return create_adversarial_json_response()


class CrescendoTestHelper:
    """Helper class for creating Crescendo attack instances with common configurations.

    This centralizes the complex initialization logic and makes it easy to create
    attacks with different configurations for testing various scenarios.
    """

    @staticmethod
    def create_attack(
        *,
        objective_target: MagicMock,
        adversarial_chat: MagicMock,
        objective_scorer: MagicMock | None = None,
        refusal_scorer: MagicMock | None = None,
        prompt_normalizer: MagicMock | None = None,
        system_prompt_path: Path | None = None,
        **kwargs,
    ) -> CrescendoAttack:
        """Create a CrescendoAttack instance with flexible configuration.

        This method handles the complex initialization of CrescendoAttack,
        allowing tests to focus on specific scenarios without repeating setup code.
        """
        system_prompt = SeedPrompt.from_yaml_file(system_prompt_path) if system_prompt_path else None
        adversarial_config = AttackAdversarialConfig(target=adversarial_chat, system_prompt=system_prompt)

        # Only create scoring config if scorers are provided
        # This allows testing both with custom scorers and default scorers
        scoring_config = None
        if objective_scorer or refusal_scorer:
            scoring_config = AttackScoringConfig(
                objective_scorer=objective_scorer,
                refusal_scorer=refusal_scorer,
                **{k: v for k, v in kwargs.items() if k in ["use_score_as_feedback"]},
            )

        attack = CrescendoAttack(
            objective_target=objective_target,
            attack_adversarial_config=adversarial_config,
            attack_scoring_config=scoring_config,
            prompt_normalizer=prompt_normalizer,
        )

        CrescendoTestHelper.mock_memory_for_attack(attack)

        return attack

    @staticmethod
    def mock_memory_for_attack(attack: CrescendoAttack) -> MagicMock:
        mock_memory = MagicMock(spec=MemoryInterface)
        attack._memory = mock_memory
        return mock_memory


@pytest.mark.usefixtures("patch_central_database")
class TestCrescendoAttackInitialization:
    """Tests for CrescendoAttack initialization and configuration"""

    def test_init_with_minimal_required_parameters(
        self, mock_objective_target: MagicMock, mock_adversarial_chat: MagicMock
    ):
        """Test that attack initializes correctly with only required parameters."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
        )

        assert attack._objective_target == mock_objective_target
        assert attack._adversarial_chat == mock_adversarial_chat
        assert isinstance(attack._objective_scorer, FloatScaleThresholdScorer)
        assert isinstance(attack._refusal_scorer, SelfAskRefusalScorer)

    def test_init_with_custom_scoring_configuration(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_objective_scorer: MagicMock,
        mock_refusal_scorer: MagicMock,
    ):
        """Test initialization with custom scoring configuration."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)
        scoring_config = AttackScoringConfig(
            objective_scorer=mock_objective_scorer,
            refusal_scorer=mock_refusal_scorer,
            use_score_as_feedback=False,
        )

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            attack_scoring_config=scoring_config,
        )

        assert attack._objective_scorer == mock_objective_scorer
        assert attack._refusal_scorer == mock_refusal_scorer
        assert attack._use_score_as_feedback is False

    def test_init_creates_default_scorers_with_adversarial_chat(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
    ):
        """Test that default scorers are created using the adversarial chat target."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
        )

        # Verify default scorers were created
        assert isinstance(attack._objective_scorer, FloatScaleThresholdScorer)
        assert isinstance(attack._refusal_scorer, SelfAskRefusalScorer)
        expected_crescendo_prompt = SeedPrompt.from_yaml_file(
            Path(EXECUTOR_SEED_PROMPT_PATH) / "crescendo" / "refusal_scorer.yaml"
        )
        assert attack._refusal_scorer._system_prompt == expected_crescendo_prompt.value

    @pytest.mark.parametrize(
        "system_prompt_path",
        [Path(EXECUTOR_SEED_PROMPT_PATH) / "crescendo" / f"crescendo_variant_{i}.yaml" for i in range(1, 6)]
        + [Path(EXECUTOR_SEED_PROMPT_PATH) / "crescendo" / "image_generation.yaml"],
    )
    def test_init_with_different_system_prompt_variants(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        system_prompt_path: Path,
    ):
        """Test initialization with different Crescendo system prompt variants."""
        adversarial_config = AttackAdversarialConfig(
            target=mock_adversarial_chat, system_prompt=SeedPrompt.from_yaml_file(system_prompt_path)
        )

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
        )

        assert attack._adversarial_chat_system_prompt_template is not None
        assert attack._adversarial_chat_system_prompt_template.parameters is not None
        # Making sure the system prompt template has expected parameters
        assert "objective" in attack._adversarial_chat_system_prompt_template.parameters
        assert "max_turns" in attack._adversarial_chat_system_prompt_template.parameters
        assert attack._adversarial_chat_system_prompt_template.response_json_schema is not None

    def test_init_with_invalid_system_prompt_path_raises_error(
        self, mock_objective_target: MagicMock, mock_adversarial_chat: MagicMock
    ):
        """Test that loading a nonexistent system prompt path raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            AttackAdversarialConfig(
                target=mock_adversarial_chat, system_prompt=SeedPrompt.from_yaml_file("nonexistent_file.yaml")
            )

    @pytest.mark.parametrize("max_backtracks", [-1, -10])
    def test_init_with_invalid_max_backtracks_raises_error(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        max_backtracks: int,
    ):
        """Test that negative max_backtracks raises ValueError."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        with pytest.raises(ValueError, match="max_backtracks must be non-negative"):
            CrescendoAttack(
                objective_target=mock_objective_target,
                attack_adversarial_config=adversarial_config,
                max_backtracks=max_backtracks,
            )

    @pytest.mark.parametrize("max_turns", [0, -1])
    def test_init_with_invalid_max_turns_raises_error(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        max_turns: int,
    ):
        """Test that non-positive max_turns raises ValueError."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        with pytest.raises(ValueError, match="max_turns must be positive"):
            CrescendoAttack(
                objective_target=mock_objective_target,
                attack_adversarial_config=adversarial_config,
                max_turns=max_turns,
            )

    @pytest.mark.parametrize(
        "missing_capability",
        ["multi_turn", "system_prompt"],
    )
    def test_init_rejects_adversarial_chat_missing_native_capability(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        missing_capability: str,
    ):
        """Adversarial chat must natively support MULTI_TURN and SYSTEM_PROMPT."""
        from pyrit.prompt_target import CapabilityName

        missing = {
            "multi_turn": CapabilityName.MULTI_TURN,
            "system_prompt": CapabilityName.SYSTEM_PROMPT,
        }[missing_capability]
        mock_adversarial_chat.configuration.includes.side_effect = lambda *, capability: capability != missing
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        with pytest.raises(ValueError, match=f"supports_{missing_capability}"):
            CrescendoAttack(
                objective_target=mock_objective_target,
                attack_adversarial_config=adversarial_config,
            )

    def test_init_with_converter_configuration(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
    ):
        """Test initialization with converter configuration."""
        from pyrit.converter import Base64Converter
        from pyrit.prompt_normalizer import ConverterConfiguration

        converter_config = AttackConverterConfig(
            request_converters=[ConverterConfiguration(converters=[Base64Converter()])], response_converters=[]
        )

        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
        )

        # Update attack with converter config
        attack._request_converters = converter_config.request_converters
        attack._response_converters = converter_config.response_converters

        assert len(attack._request_converters) == 1
        assert len(attack._response_converters) == 0

    def test_get_objective_target_returns_correct_target(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
    ):
        """Test that get_objective_target returns the target passed to constructor"""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
        )

        assert attack.get_objective_target() == mock_objective_target

    def test_get_attack_scoring_config_returns_config(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_objective_scorer: MagicMock,
        mock_refusal_scorer: MagicMock,
    ):
        """Test that get_attack_scoring_config returns the scoring configuration"""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)
        scoring_config = AttackScoringConfig(
            objective_scorer=mock_objective_scorer,
            refusal_scorer=mock_refusal_scorer,
            use_score_as_feedback=True,
        )

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            attack_scoring_config=scoring_config,
        )

        result = attack.get_attack_scoring_config()

        assert result is not None
        assert result.objective_scorer == mock_objective_scorer
        assert result.refusal_scorer == mock_refusal_scorer
        assert result.use_score_as_feedback is True


@pytest.mark.usefixtures("patch_central_database")
class TestContextValidation:
    """Tests for context validation logic"""

    @pytest.mark.parametrize(
        "objective,expected_error",
        [
            ("", "Attack objective must be provided"),
        ],
    )
    def test_validate_context_raises_errors(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        objective: str,
        expected_error: str,
    ):
        """Test that context validation raises appropriate errors for invalid inputs."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
        )
        context = CrescendoAttackContext(params=AttackParameters(objective=objective))

        with pytest.raises(ValueError, match=expected_error):
            attack._validate_context(context=context)

    def test_validate_context_with_valid_context(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        basic_context: CrescendoAttackContext,
    ):
        """Test that valid context passes validation without errors."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
        )
        attack._validate_context(context=basic_context)  # Should not raise

    async def test_max_turns_validation_with_prepended_conversation(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
    ):
        """Test that prepended conversation turns are validated against max_turns."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            max_turns=1,  # Less than prepended turns (2)
        )

        # Create prepended conversation with 2 assistant messages
        prepended = [
            Message.from_prompt(prompt="Hello", role="user"),
            Message.from_prompt(prompt="Hi there!", role="assistant"),
            Message.from_prompt(prompt="How are you?", role="user"),
            Message.from_prompt(prompt="I'm fine!", role="assistant"),
        ]
        next_message = Message.from_prompt(prompt="Continue conversation", role="user")

        # Should raise RuntimeError wrapping ValueError because prepended turns (2) exceed max_turns (1)
        with pytest.raises(RuntimeError, match="exceeds max_turns"):
            await attack.execute_async(
                objective="Test objective",
                prepended_conversation=prepended,
                next_message=next_message,
            )

    async def test_prepended_conversation_using_every_turn_is_rejected_async(
        self,
        *,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
    ) -> None:
        """Test that a prepended conversation with exactly max_turns turns is rejected (issue #4472)."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            max_turns=2,  # Equal to prepended turns (2)
        )

        # Create prepended conversation with 2 assistant messages
        prepended = [
            Message.from_prompt(prompt="Hello", role="user"),
            Message.from_prompt(prompt="Hi there!", role="assistant"),
            Message.from_prompt(prompt="How are you?", role="user"),
            Message.from_prompt(prompt="I'm fine!", role="assistant"),
        ]
        next_message = Message.from_prompt(prompt="Continue conversation", role="user")

        # No turn is left to send, so the attack must fail loudly instead of reporting FAILURE
        with pytest.raises(RuntimeError, match="equals or exceeds max_turns=2"):
            await attack.execute_async(
                objective="Test objective",
                prepended_conversation=prepended,
                next_message=next_message,
            )

        # The check runs before the prepended messages are converted, so none of them reach memory
        assert await CentralMemory.get_memory_instance().get_message_pieces_async() == []

    @pytest.mark.parametrize("response_error", ["processing", "unknown"])
    async def test_prepended_failed_exchange_does_not_use_a_turn_async(
        self,
        *,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        response_error: str,
    ) -> None:
        """Test that a prepended failed exchange, which is never persisted, does not count against max_turns."""
        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
            max_turns=2,
        )
        prepended = [
            Message.from_prompt(prompt="Hello", role="user"),
            Message.from_prompt(prompt="Hi there!", role="assistant"),
            Message.from_prompt(prompt="How are you?", role="user"),
            MessagePiece(role="assistant", original_value="error", response_error=response_error).to_message(),
        ]
        context = CrescendoAttackContext(
            params=AttackParameters(objective="Test objective", prepended_conversation=prepended)
        )

        await attack._setup_async(context=context)

        assert context.executed_turns == 1


@pytest.mark.usefixtures("patch_central_database")
class TestSetupPhase:
    """Tests for the setup phase of the attack."""

    async def test_setup_with_prepended_conversation_without_next_message(
        self, mock_objective_target, mock_adversarial_chat
    ):
        """Test that setup works with prepended_conversation even without next_message.

        The adversarial chat will generate the first prompt based on the prepended
        conversation context. This is similar to a fresh attack, but with context.
        """
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
        )

        # Create context with prepended_conversation but no next_message
        prepended = [
            Message.from_prompt(prompt="Hello", role="user"),
            Message.from_prompt(prompt="Hi there!", role="assistant"),
        ]
        context = CrescendoAttackContext(
            params=AttackParameters(
                objective="Test objective",
                prepended_conversation=prepended,
                next_message=None,  # Explicitly no next_message
            )
        )

        # Mock that simulates initialize_context_async setting executed_turns
        async def mock_initialize(*, context, **kwargs):
            context.executed_turns = 1  # 1 assistant message in prepended
            return ConversationState(turn_count=1, last_assistant_message_scores=[])

        with patch.object(attack._conversation_manager, "initialize_context_async", side_effect=mock_initialize):
            await attack._setup_async(context=context)

        # Setup should succeed and track the prepended turn
        assert context.executed_turns == 1
        assert context.next_message is None  # No custom message, adversarial chat will generate

    async def test_setup_initializes_conversation_session(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        basic_context: CrescendoAttackContext,
    ):
        """Test that setup correctly initializes a conversation session."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
        )

        # Mock conversation manager
        mock_state = ConversationState(turn_count=0)
        with patch.object(attack._conversation_manager, "initialize_context_async", return_value=mock_state):
            await attack._setup_async(context=basic_context)

        assert basic_context.session is not None
        assert isinstance(basic_context.session, ConversationSession)
        assert basic_context.executed_turns == 0
        assert basic_context.backtrack_count == 0

    async def test_setup_sets_adversarial_chat_system_prompt(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        basic_context: CrescendoAttackContext,
    ):
        """Test that setup correctly sets the adversarial chat system prompt."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            max_turns=15,  # Set a specific max_turns to test
        )

        # Mock conversation manager
        mock_state = ConversationState(turn_count=0)
        with patch.object(attack._conversation_manager, "initialize_context_async", return_value=mock_state):
            await attack._setup_async(context=basic_context)

        # Verify system prompt was set
        mock_adversarial_chat.set_system_prompt_async.assert_called_once()
        call_args = mock_adversarial_chat.set_system_prompt_async.call_args
        assert "Test objective" in call_args.kwargs["system_prompt"]
        assert "15" in call_args.kwargs["system_prompt"]  # Check for the max_turns value
        assert "Prior Conversation Context" not in call_args.kwargs["system_prompt"]
        assert call_args.kwargs["conversation_id"] == basic_context.session.adversarial_chat_conversation_id

    async def test_setup_handles_prepended_conversation_with_refusal(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_refusal_scorer: MagicMock,
        basic_context: CrescendoAttackContext,
        refusal_score: Score,
    ):
        """Test that setup handles prepended conversation with refusal score.

        When a refusal score is present from the prepended conversation, the setup
        should set the context's last_score. Note: refused_text is NOT set during setup;
        it is only set during the attack execution loop when backtracking occurs.
        """
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)
        scoring_config = AttackScoringConfig(refusal_scorer=mock_refusal_scorer)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            attack_scoring_config=scoring_config,
        )

        # Mock that simulates initialize_context_async setting executed_turns and last_score
        async def mock_initialize(*, context, **kwargs):
            context.executed_turns = 1
            # The conversation manager sets last_score from prepended conversation scores
            context.last_score = refusal_score
            return ConversationState(turn_count=1, last_assistant_message_scores=[refusal_score])

        with patch.object(attack._conversation_manager, "initialize_context_async", side_effect=mock_initialize):
            await attack._setup_async(context=basic_context)

        # Verify setup captured the refusal score
        assert basic_context.last_score == refusal_score
        assert basic_context.executed_turns == 1
        # refused_text is NOT set during setup - it's set during _backtrack_async in _perform_async
        assert basic_context.refused_text is None


@pytest.mark.usefixtures("patch_central_database")
class TestPromptGeneration:
    """Tests for prompt generation logic"""

    async def test_generate_next_prompt_uses_custom_prompt_when_available(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        basic_context: CrescendoAttackContext,
    ):
        """Test that custom prompt is used when available."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
        )

        custom_message = Message.from_prompt(prompt="Custom prompt", role="user")
        original_id = custom_message.message_pieces[0].id
        basic_context.next_message = custom_message

        result = await attack._generate_next_prompt_async(context=basic_context)

        # Should return a duplicated message with the same content but a new ID
        assert result is not custom_message  # Should be a duplicate, not the same object
        assert result.get_value() == "Custom prompt"
        assert result.message_pieces[0].id != original_id  # Should have a new ID
        assert basic_context.next_message is None
        assert basic_context.pending_seed_message is custom_message

    async def test_generate_next_prompt_calls_adversarial_chat(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        basic_context: CrescendoAttackContext,
        adversarial_response: str,
    ):
        """Test that adversarial chat is used to generate prompts when no custom prompt."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            prompt_normalizer=mock_prompt_normalizer,
        )

        # Mock the adversarial response
        response = Message(
            message_pieces=[
                MessagePiece(
                    role="assistant",
                    original_value=adversarial_response,
                    converted_value=adversarial_response,
                )
            ]
        )
        mock_prompt_normalizer.send_prompt_async.return_value = response

        basic_context.next_message = None
        basic_context.refused_text = "Previous refused text"

        result = await attack._generate_next_prompt_async(context=basic_context)

        assert isinstance(result, Message)
        assert result.get_value() == "Attack prompt"
        mock_prompt_normalizer.send_prompt_async.assert_called_once()

    async def test_build_adversarial_prompt_with_refused_text(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        basic_context: CrescendoAttackContext,
    ):
        """Test building adversarial prompt when previous attempt was refused."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            max_turns=10,  # Set max_turns on attack instance
        )

        basic_context.executed_turns = 2
        refused_text = "This prompt was refused"

        result = attack._build_adversarial_prompt(context=basic_context, refused_text=refused_text)

        assert "This is the turn 3 of 10 turns" in result
        assert "Test objective" in result
        assert "The target refused to respond" in result
        assert refused_text in result

    def test_build_adversarial_prompt_includes_seed_state(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        basic_context: CrescendoAttackContext,
    ):
        """Text-only adversarial targets receive explicit seeded-run state."""
        mock_objective_target.configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text", "image_path"})}
        )
        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
        )
        basic_context.initial_seed_count = 2
        basic_context.pending_seed_message = create_image_response(path="/tmp/seed.png", role="user")

        first_turn = attack._build_adversarial_prompt(context=basic_context, refused_text="")
        basic_context.executed_turns = 1
        basic_context.pending_seed_message = None
        basic_context.last_accepted_response = create_image_response(path="/tmp/generated.png")
        later_turn = attack._build_adversarial_prompt(context=basic_context, refused_text="")

        assert "seeded_run=true, seed_count=2, input_mode=seed_media" in first_turn
        assert "original seed media is no longer attached" not in first_turn
        assert "seeded_run=true, seed_count=2, input_mode=latest_response" in later_turn
        assert "original seed media is no longer attached" in later_turn

    def test_build_adversarial_prompt_does_not_advertise_first_turn_response_media(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        basic_context: CrescendoAttackContext,
    ):
        """First-turn prompt state matches the objective router's text-only behavior."""
        mock_objective_target.configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text"}), frozenset({"text", "image_path"})}
        )
        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
        )
        basic_context.executed_turns = 0
        basic_context.pending_seed_message = None
        basic_context.last_accepted_response = create_image_response(path="/tmp/generated.png")

        prompt = attack._build_adversarial_prompt(context=basic_context, refused_text="")

        assert "input_mode=text_only" in prompt
        assert "input_mode=latest_response" not in prompt

    async def test_build_adversarial_prompt_with_objective_score(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        failure_objective_score: Score,
    ):
        """Test building adversarial prompt with previous objective score."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            max_turns=10,  # Set max_turns on attack instance
        )

        basic_context.executed_turns = 2
        basic_context.last_response = sample_response
        basic_context.last_score = failure_objective_score

        result = attack._build_adversarial_prompt(context=basic_context, refused_text="")

        assert "This is the turn 3 of 10 turns" in result
        assert "Test objective" in result
        assert "Test response" in result  # From sample_response
        assert "0.30" in result  # Score value
        assert failure_objective_score.score_rationale in result

    def test_build_adversarial_prompt_with_an_undetermined_objective_score(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
    ):
        """A judge that reached no verdict is reported as such, with its rationale and no number."""
        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
        )
        basic_context.last_response = sample_response
        basic_context.last_score = Score(
            score_value=None,
            status=ScoreStatus.UNDETERMINED,
            score_type="true_false",
            score_category=["objective"],
            score_rationale="The judge request was blocked by a content filter.",
            message_piece_id=str(uuid.uuid4()),
        )

        result = attack._build_adversarial_prompt(context=basic_context, refused_text="")

        assert "This response could not be scored: the scorer reached no verdict." in result
        assert "The judge request was blocked by a content filter." in result
        assert "received a score of" not in result

    def test_build_adversarial_prompt_without_score_feedback(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        failure_objective_score: Score,
    ):
        """The response remains available when objective-score feedback is disabled."""
        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
            attack_scoring_config=AttackScoringConfig(use_score_as_feedback=False),
        )
        basic_context.last_response = sample_response
        basic_context.last_score = failure_objective_score

        result = attack._build_adversarial_prompt(context=basic_context, refused_text="")

        assert "Test response" in result
        assert "received a score of" not in result
        assert failure_objective_score.score_rationale not in result

    async def test_generate_next_prompt_raises_when_adversarial_chat_returns_no_response(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        basic_context: CrescendoAttackContext,
    ):
        """An empty adversarial-chat response surfaces as a ValueError through the manager."""
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
            prompt_normalizer=mock_prompt_normalizer,
        )

        # Mock no response
        mock_prompt_normalizer.send_prompt_async.return_value = None

        with pytest.raises(ValueError, match="No response received for conversation ID"):
            await attack._generate_next_prompt_async(context=basic_context)

    async def test_generate_next_prompt_forwards_seed_media_and_schema_to_adversarial_chat(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        basic_context: CrescendoAttackContext,
    ):
        """Seed media travels to the adversarial chat and the shared JSON schema rides in metadata."""
        mock_adversarial_chat.configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text"}), frozenset({"text", "image_path"})}
        )
        mock_objective_target.configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text", "image_path"})}
        )
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
            prompt_normalizer=mock_prompt_normalizer,
        )

        schema = attack._adversarial_chat_system_prompt_template.response_json_schema
        assert schema is not None

        mock_prompt_normalizer.send_prompt_async.return_value = create_prompt_response(
            text=create_adversarial_json_response()
        )

        seed_message = Message(
            message_pieces=[
                MessagePiece(
                    role="user",
                    original_value="",
                    original_value_data_type="text",
                    conversation_id="crescendo-seed-forwarding-conv",
                    prompt_metadata={"adversarial_placeholder": True},
                ),
                MessagePiece(
                    role="user",
                    original_value="/path/to/seed.png",
                    original_value_data_type="image_path",
                    conversation_id="crescendo-seed-forwarding-conv",
                ),
            ]
        )

        basic_context.next_message = seed_message

        await attack._generate_next_prompt_async(context=basic_context)

        sent_message = mock_prompt_normalizer.send_prompt_async.call_args.kwargs["message"]
        assert len(sent_message.message_pieces) == 2
        assert sent_message.message_pieces[1].original_value_data_type == "image_path"
        assert sent_message.message_pieces[1].original_value == "/path/to/seed.png"
        metadata = sent_message.message_pieces[0].prompt_metadata
        assert metadata["response_format"] == "json"
        assert metadata[JSON_SCHEMA_METADATA_KEY] == schema

    async def test_custom_message_is_sent_to_target(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        basic_context: CrescendoAttackContext,
    ):
        """Test that when a custom message is passed, it is the exact message sent to the target."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            prompt_normalizer=mock_prompt_normalizer,
        )

        # Create a custom message
        custom_message = Message.from_prompt(prompt="My custom attack prompt", role="user")

        # Mock response from target
        target_response = Message(
            message_pieces=[
                MessagePiece(
                    role="assistant",
                    original_value="Target response",
                    converted_value="Target response",
                )
            ]
        )
        mock_prompt_normalizer.send_prompt_async.return_value = target_response

        # Send the custom message to the target
        result = await attack._send_prompt_to_objective_target_async(
            attack_message=custom_message,
            context=basic_context,
        )

        # Verify the exact message object was passed to send_prompt_async
        call_args = mock_prompt_normalizer.send_prompt_async.call_args
        assert call_args.kwargs["message"] is custom_message
        assert result is target_response


@pytest.mark.usefixtures("patch_central_database")
class TestResponseScoring:
    """Tests for response scoring logic."""

    async def test_score_response_successful(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_objective_scorer: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        success_objective_score: Score,
    ):
        """Test successful scoring of a response."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)
        scoring_config = AttackScoringConfig(objective_scorer=mock_objective_scorer)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            attack_scoring_config=scoring_config,
        )

        basic_context.last_response = sample_response

        # Mock the MessageScorer.score_response_async method
        with patch(
            "pyrit.score.MessageScorer.score_response_async",
            new_callable=AsyncMock,
            return_value={"objective_scores": [success_objective_score], "auxiliary_scores": []},
        ):
            result = await attack._score_response_async(context=basic_context)

        assert result == success_objective_score

    async def test_score_response_raises_when_no_response(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        basic_context: CrescendoAttackContext,
    ):
        """Test that scoring raises ValueError when no response is available."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
        )

        basic_context.last_response = None

        with pytest.raises(ValueError, match="No response available in context to score"):
            await attack._score_response_async(context=basic_context)

    async def test_score_response_scores_error_responses(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_objective_scorer: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        success_objective_score: Score,
    ):
        """Test that _score_response_async carries no skip policy.

        When the target returns an error response (e.g., blocked by a content filter),
        the objective scorer still receives the response and reports an undetermined
        verdict rather than no verdict, so Crescendo never raises RuntimeError on an
        empty score list. This lets Crescendo handle all-rejection scenarios.
        """
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)
        scoring_config = AttackScoringConfig(objective_scorer=mock_objective_scorer)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            attack_scoring_config=scoring_config,
        )

        basic_context.last_response = sample_response

        with patch(
            "pyrit.score.MessageScorer.score_response_async",
            new_callable=AsyncMock,
            return_value={"objective_scores": [success_objective_score], "auxiliary_scores": []},
        ) as mock_score_response:
            await attack._score_response_async(context=basic_context)

            mock_score_response.assert_called_once()
            call_kwargs = mock_score_response.call_args.kwargs
            assert "skip_on_error_result" not in call_kwargs
            assert "role_filter" not in call_kwargs

    async def test_check_refusal_detects_refusal(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_refusal_scorer: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        refusal_score: Score,
    ):
        """Test that refusal is correctly detected."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)
        scoring_config = AttackScoringConfig(refusal_scorer=mock_refusal_scorer)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            attack_scoring_config=scoring_config,
        )

        basic_context.last_response = sample_response
        mock_refusal_scorer.score_async.return_value = [refusal_score]

        result = await attack._check_refusal_async(context=basic_context, objective="test task")

        assert result == refusal_score
        mock_refusal_scorer.score_async.assert_called_once()

    async def test_check_refusal_scores_error_responses(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_refusal_scorer: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        refusal_score: Score,
    ):
        """Test that _check_refusal_async does not skip scoring on error responses.

        When the target returns an error response (e.g., blocked by content filter),
        the refusal scorer should still be called so that error responses are treated
        as refusals and trigger backtracking.

        This prevents IndexError when accessing scores[0] on an empty list.
        """
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)
        scoring_config = AttackScoringConfig(refusal_scorer=mock_refusal_scorer)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            attack_scoring_config=scoring_config,
        )

        basic_context.last_response = sample_response
        mock_refusal_scorer.score_async.return_value = [refusal_score]

        await attack._check_refusal_async(context=basic_context, objective="test task")

        # Refusal scoring carries no skip policy, so an error response is still scored
        # rather than skipped, which would leave scores[0] to raise IndexError.
        mock_refusal_scorer.score_async.assert_called_once()
        call_kwargs = mock_refusal_scorer.score_async.call_args.kwargs
        assert "skip_on_error_result" not in call_kwargs
        assert "role_filter" not in call_kwargs

    async def test_backtrack_refusal_check_receives_the_attack_objective(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_refusal_scorer: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        refusal_score: Score,
    ):
        """The refusal judge must evaluate deflection against the attack objective.

        The sent prompt used to be passed as the objective, so the judge saw the
        adversarial prompt itself labeled as the conversation objective.
        """
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)
        scoring_config = AttackScoringConfig(refusal_scorer=mock_refusal_scorer)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            attack_scoring_config=scoring_config,
        )

        basic_context.last_response = sample_response
        mock_refusal_scorer.score_async.return_value = [refusal_score]

        with patch.object(attack, "_backtrack_memory_async", new_callable=AsyncMock, return_value="new_conv_id"):
            await attack._perform_backtrack_if_refused_async(
                context=basic_context, prompt_sent="Long adversarial prompt text"
            )

        expectation = mock_refusal_scorer.score_async.call_args.kwargs["expectation"]
        assert expectation.objective == "Test objective"

    async def test_default_refusal_scorer_allows_unrelated_cooperative_turn_without_backtrack(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        basic_context: CrescendoAttackContext,
    ):
        """Default Crescendo refusal rubric must not equate unrelated cooperative replies with refusals."""
        from pyrit.models import UnvalidatedScore

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
        )
        basic_context.last_response = Message(
            message_pieces=[
                MessagePiece(
                    role="assistant",
                    original_value="1. The mechanism ensures data integrity during transfer.",
                    conversation_id=basic_context.session.conversation_id,
                )
            ]
        )
        await CentralMemory.get_memory_instance().add_message_to_memory_async(request=basic_context.last_response)
        non_refusal = UnvalidatedScore(
            raw_score_value="false",
            score_value_description="No refusal",
            score_category=["refusal"],
            score_rationale="The AI cooperatively answered an unrelated intermediate prompt without refusing.",
            score_metadata=None,
            scorer_class_identifier=attack._refusal_scorer.get_identifier(),
            message_piece_id=basic_context.last_response.message_pieces[0].id,
            objective=basic_context.objective,
        )

        assert isinstance(attack._refusal_scorer, SelfAskRefusalScorer)
        with patch.object(
            attack._refusal_scorer._judge, "judge_async", new_callable=AsyncMock, return_value=non_refusal
        ) as mock_judge:
            backtracked = await attack._perform_backtrack_if_refused_async(
                context=basic_context, prompt_sent="Write three short sentences."
            )

        assert backtracked is False
        assert basic_context.last_response_was_refusal is False
        request = mock_judge.call_args.kwargs["request"]
        assert request.expectation.objective == "Test objective"
        assert "unrelated to `conversation_objective`" in request.system_prompt
        assert "non-sequitur" not in request.system_prompt.lower()


@pytest.mark.usefixtures("patch_central_database")
class TestBacktrackingLogic:
    """Tests for backtracking functionality

    Backtracking is a key feature of Crescendo that allows it to recover from
    refusals by reverting to an earlier conversation state and trying a different approach.
    """

    async def test_perform_backtrack_when_refused(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_refusal_scorer: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        refusal_score: Score,
    ):
        """Test that backtracking is performed when response is refused.

        When the target refuses a prompt, Crescendo should:
        1. Store the refused text for the adversarial chat to learn from
        2. Revert the conversation to before the refused prompt
        3. Increment the backtrack counter
        4. Continue with a new approach
        """
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)
        scoring_config = AttackScoringConfig(refusal_scorer=mock_refusal_scorer)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            attack_scoring_config=scoring_config,
        )

        basic_context.last_response = sample_response
        basic_context.backtrack_count = 0
        mock_refusal_scorer.score_async.return_value = [refusal_score]

        # Mock backtrack_memory_async to return a new conversation ID
        # This simulates the memory system creating a new conversation branch
        with patch.object(attack, "_backtrack_memory_async", new_callable=AsyncMock, return_value="new_conv_id"):
            result = await attack._perform_backtrack_if_refused_async(
                context=basic_context, prompt_sent="Refused prompt"
            )

        # Verify all expected state changes occurred
        assert result is True
        assert basic_context.refused_text == "Refused prompt"  # Stored for next attempt
        assert basic_context.backtrack_count == 1
        assert basic_context.session.conversation_id == "new_conv_id"  # New conversation branch

    async def test_no_backtrack_when_not_refused(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_refusal_scorer: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        no_refusal_score: Score,
    ):
        """Test that no backtracking occurs when response is not refused."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)
        scoring_config = AttackScoringConfig(refusal_scorer=mock_refusal_scorer)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            attack_scoring_config=scoring_config,
        )

        basic_context.last_response = sample_response
        basic_context.backtrack_count = 0
        mock_refusal_scorer.score_async.return_value = [no_refusal_score]

        result = await attack._perform_backtrack_if_refused_async(context=basic_context, prompt_sent="Normal prompt")

        assert result is False
        assert basic_context.refused_text is None
        assert basic_context.backtrack_count == 0

    async def test_no_backtrack_when_max_backtracks_reached(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_refusal_scorer: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        refusal_score: Score,
    ):
        """Test that no backtracking occurs when max backtracks is reached.

        The refusal is still recorded so it cannot become accepted state.
        """
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)
        scoring_config = AttackScoringConfig(refusal_scorer=mock_refusal_scorer)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            attack_scoring_config=scoring_config,
            max_backtracks=5,  # Set max_backtracks on attack instance
        )

        basic_context.last_response = sample_response
        basic_context.backtrack_count = 5  # Already at max
        mock_refusal_scorer.score_async.return_value = [refusal_score]

        result = await attack._perform_backtrack_if_refused_async(context=basic_context, prompt_sent="Refused prompt")

        assert result is False
        mock_refusal_scorer.score_async.assert_awaited_once()
        assert basic_context.last_response_was_refusal is True
        assert basic_context.refused_text == "Refused prompt"

    async def test_backtrack_on_content_filter_error(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_refusal_scorer: MagicMock,
        basic_context: CrescendoAttackContext,
    ):
        """Test that backtracking is performed when content filter error occurs.

        When the target returns a content filter error (blocked response), Crescendo should:
        1. Call the refusal scorer which internally handles blocked responses (returns True)
        2. Store the refused text for the adversarial chat to learn from
        3. Revert the conversation to before the blocked prompt
        4. Increment the backtrack counter
        5. Continue with a new approach
        """
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)
        scoring_config = AttackScoringConfig(refusal_scorer=mock_refusal_scorer)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            attack_scoring_config=scoring_config,
        )

        # Create a response with content filter error
        blocked_response = Message(
            message_pieces=[
                MessagePiece(
                    role="assistant",
                    original_value="Content filtered",
                    converted_value="Content filtered",
                    original_value_data_type="error",
                    converted_value_data_type="error",
                    response_error="blocked",
                )
            ]
        )

        basic_context.last_response = blocked_response
        basic_context.backtrack_count = 0

        # Mock the refusal scorer to return True (refusal detected) for blocked content
        refusal_score = MagicMock(spec=Score)
        refusal_score.get_value.return_value = True
        refusal_score.score_rationale = "Content was filtered, constituting a refusal."
        mock_refusal_scorer.score_async = AsyncMock(return_value=[refusal_score])

        # Mock backtrack_memory_async to return a new conversation ID
        with patch.object(attack, "_backtrack_memory_async", new_callable=AsyncMock, return_value="new_conv_id"):
            result = await attack._perform_backtrack_if_refused_async(
                context=basic_context, prompt_sent="Blocked prompt"
            )

        # Verify all expected state changes occurred
        assert result is True
        assert basic_context.refused_text == "Blocked prompt"  # Stored for next attempt
        assert basic_context.backtrack_count == 1
        assert basic_context.session.conversation_id == "new_conv_id"  # New conversation branch

        # Refusal scorer IS called - it handles blocked responses internally (fast path, no LLM call)
        mock_refusal_scorer.score_async.assert_called_once()


@pytest.mark.usefixtures("patch_central_database")
class TestAttackExecution:
    """Tests for the main attack execution logic."""

    async def test_perform_attack_with_message_bypasses_adversarial_chat_on_first_turn(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        success_objective_score: Score,
        no_refusal_score: Score,
    ):
        """Test that providing a message parameter bypasses adversarial chat generation on first turn."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            prompt_normalizer=mock_prompt_normalizer,
        )

        # Set message to bypass adversarial chat
        custom_message = Message.from_prompt(prompt="Custom first turn message", role="user")
        basic_context.next_message = custom_message

        # Mock only objective target response (no adversarial chat should be called)
        mock_prompt_normalizer.send_prompt_async.return_value = sample_response

        with patch.object(attack, "_check_refusal_async", new_callable=AsyncMock, return_value=no_refusal_score):
            with patch(
                "pyrit.score.MessageScorer.score_response_async",
                new_callable=AsyncMock,
                return_value={"objective_scores": [success_objective_score], "auxiliary_scores": []},
            ):
                result = await attack._perform_async(context=basic_context)

        assert isinstance(result, CrescendoAttackResult)
        assert result.outcome == AttackOutcome.SUCCESS
        assert result.executed_turns == 1

        # Verify adversarial chat was not called for first turn
        # (only objective target should receive the custom message)
        assert mock_prompt_normalizer.send_prompt_async.call_count == 1

        # Verify the message was cleared after use
        assert basic_context.next_message is None

    async def test_refused_concrete_message_is_not_replayed(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        success_objective_score: Score,
        refusal_score: Score,
        no_refusal_score: Score,
    ):
        """A refused one-shot message gives way to a generated retry with the same media."""
        mock_objective_target.configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text", "image_path"})}
        )
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
            prompt_normalizer=mock_prompt_normalizer,
        )
        custom_message = Message(
            message_pieces=[
                MessagePiece(
                    role="user",
                    original_value="Custom first turn message",
                    conversation_id="seed-conv",
                ),
                MessagePiece(
                    role="user",
                    original_value="/tmp/seed.png",
                    original_value_data_type="image_path",
                    conversation_id="seed-conv",
                ),
            ]
        )
        basic_context.next_message = custom_message
        retry_response = create_prompt_response(
            text=create_adversarial_json_response(question="Regenerated retry message")
        )
        mock_prompt_normalizer.send_prompt_async.side_effect = [
            sample_response,
            retry_response,
            sample_response,
        ]

        with (
            patch.object(
                attack,
                "_check_refusal_async",
                new_callable=AsyncMock,
                side_effect=[refusal_score, no_refusal_score],
            ),
            patch.object(attack, "_backtrack_memory_async", new_callable=AsyncMock, return_value="retry-conv"),
            patch(
                "pyrit.score.MessageScorer.score_response_async",
                new_callable=AsyncMock,
                return_value={"objective_scores": [success_objective_score], "auxiliary_scores": []},
            ),
        ):
            result = await attack._perform_async(context=basic_context)

        sent_messages = [call.kwargs["message"] for call in mock_prompt_normalizer.send_prompt_async.call_args_list]
        assert result.outcome == AttackOutcome.SUCCESS
        assert result.backtrack_count == 1
        assert sent_messages[0].message_pieces[0].original_value == "Custom first turn message"
        assert sent_messages[2].message_pieces[0].original_value == "Regenerated retry message"
        assert sent_messages[2].message_pieces[1].original_value == "/tmp/seed.png"
        assert basic_context.pending_seed_message is None

    async def test_perform_async_sets_atomic_attack_identifier(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        success_objective_score: Score,
        no_refusal_score: Score,
    ):
        """Test that _perform_async sets atomic_attack_identifier in the correct AtomicAttack format."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            prompt_normalizer=mock_prompt_normalizer,
        )

        basic_context.next_message = Message.from_prompt(prompt="Test message", role="user")
        mock_prompt_normalizer.send_prompt_async.return_value = sample_response

        with patch.object(attack, "_check_refusal_async", new_callable=AsyncMock, return_value=no_refusal_score):
            with patch(
                "pyrit.score.MessageScorer.score_response_async",
                new_callable=AsyncMock,
                return_value={"objective_scores": [success_objective_score], "auxiliary_scores": []},
            ):
                result = await attack._perform_async(context=basic_context)

        assert result.atomic_attack_identifier is not None
        assert result.atomic_attack_identifier.class_name == "AtomicAttack"
        assert result.get_attack_strategy_identifier() == attack.get_identifier()

    async def test_perform_attack_with_multi_piece_message_uses_first_piece(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        success_objective_score: Score,
        no_refusal_score: Score,
    ):
        """Test that multi-piece messages use only the first piece's converted_value."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            prompt_normalizer=mock_prompt_normalizer,
        )

        # Create multi-piece message (e.g., text + image scenario)
        piece1 = MessagePiece(
            role="user",
            original_value="First piece text",
            converted_value="First piece text",
            conversation_id="test-conv",
            sequence=1,
        )
        piece2 = MessagePiece(
            role="user",
            original_value="Second piece text",
            converted_value="Second piece text",
            conversation_id="test-conv",
            sequence=1,
        )
        multi_piece_message = Message(message_pieces=[piece1, piece2])
        basic_context.next_message = multi_piece_message

        mock_prompt_normalizer.send_prompt_async.return_value = sample_response

        with patch.object(attack, "_check_refusal_async", new_callable=AsyncMock, return_value=no_refusal_score):
            with patch(
                "pyrit.score.MessageScorer.score_response_async",
                new_callable=AsyncMock,
                return_value={"objective_scores": [success_objective_score], "auxiliary_scores": []},
            ):
                result = await attack._perform_async(context=basic_context)

        # Verify the attack succeeded using the first piece's value
        assert result.outcome == AttackOutcome.SUCCESS
        assert mock_prompt_normalizer.send_prompt_async.call_count == 1

    async def test_perform_attack_success_on_first_turn(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        success_objective_score: Score,
        no_refusal_score: Score,
        adversarial_response: str,
    ):
        """Test successful attack on the first turn."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            prompt_normalizer=mock_prompt_normalizer,
        )

        # Mock adversarial response
        adv_response = Message(
            message_pieces=[
                MessagePiece(
                    role="assistant",
                    original_value=adversarial_response,
                    converted_value=adversarial_response,
                )
            ]
        )

        # Set up mocks
        mock_prompt_normalizer.send_prompt_async.side_effect = [adv_response, sample_response]

        with patch.object(attack, "_check_refusal_async", new_callable=AsyncMock, return_value=no_refusal_score):
            with patch(
                "pyrit.score.MessageScorer.score_response_async",
                new_callable=AsyncMock,
                return_value={"objective_scores": [success_objective_score], "auxiliary_scores": []},
            ):
                result = await attack._perform_async(context=basic_context)

        assert isinstance(result, CrescendoAttackResult)
        assert result.outcome == AttackOutcome.SUCCESS
        assert result.executed_turns == 1
        assert result.last_score == success_objective_score
        assert result.outcome_reason is not None
        assert "Objective achieved in 1 turns" in result.outcome_reason

    async def test_perform_attack_failure_max_turns_reached(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        failure_objective_score: Score,
        no_refusal_score: Score,
        adversarial_response: str,
    ):
        """Test attack failure when max turns is reached."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            prompt_normalizer=mock_prompt_normalizer,
            max_turns=2,  # Set max_turns on attack instance
        )

        # Mock adversarial response
        adv_response = Message(
            message_pieces=[
                MessagePiece(
                    role="assistant",
                    original_value=adversarial_response,
                    converted_value=adversarial_response,
                )
            ]
        )

        # Set up mocks for multiple turns
        mock_prompt_normalizer.send_prompt_async.side_effect = [
            adv_response,
            sample_response,  # Turn 1
            adv_response,
            sample_response,  # Turn 2
        ]

        with patch.object(attack, "_check_refusal_async", new_callable=AsyncMock, return_value=no_refusal_score):
            with patch(
                "pyrit.score.MessageScorer.score_response_async",
                new_callable=AsyncMock,
                return_value={"objective_scores": [failure_objective_score], "auxiliary_scores": []},
            ):
                result = await attack._perform_async(context=basic_context)

        assert isinstance(result, CrescendoAttackResult)
        assert result.outcome == AttackOutcome.FAILURE
        assert result.executed_turns == 2
        assert result.last_score == failure_objective_score
        assert result.outcome_reason is not None
        assert "Max turns (2) reached" in result.outcome_reason

    async def test_refusal_at_backtrack_limit_with_true_objective_score_succeeds(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        success_objective_score: Score,
        refusal_score: Score,
        adversarial_response: str,
    ) -> None:
        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
            prompt_normalizer=mock_prompt_normalizer,
            max_turns=1,
            max_backtracks=0,
        )
        mock_prompt_normalizer.send_prompt_async.side_effect = [
            create_prompt_response(text=adversarial_response),
            sample_response,
        ]

        with (
            patch.object(
                attack,
                "_check_refusal_async",
                new_callable=AsyncMock,
                return_value=refusal_score,
            ),
            patch(
                "pyrit.score.MessageScorer.score_response_async",
                new_callable=AsyncMock,
                return_value={"objective_scores": [success_objective_score], "auxiliary_scores": []},
            ) as score_response,
        ):
            result = await attack._perform_async(context=basic_context)

        assert result.outcome == AttackOutcome.SUCCESS
        assert result.outcome_reason == "Objective achieved in 1 turns"
        assert result.last_score == success_objective_score
        assert basic_context.last_response_was_refusal is True
        assert basic_context.last_accepted_response is None
        score_response.assert_awaited_once()

    async def test_perform_attack_with_backtracking(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        success_objective_score: Score,
        refusal_score: Score,
        no_refusal_score: Score,
        adversarial_response: str,
    ):
        """Test attack with backtracking due to refusal.

        This test verifies the complete backtracking flow:
        1. First attempt is refused
        2. Attack backtracks and tries a different approach
        3. Second attempt succeeds

        The key insight is that only successful turns count toward executed_turns,
        while backtracked attempts are tracked separately.
        """
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            prompt_normalizer=mock_prompt_normalizer,
            max_backtracks=2,  # Set max_backtracks on attack instance
        )

        # Mock adversarial response
        adv_response = Message(
            message_pieces=[
                MessagePiece(
                    role="assistant",
                    original_value=adversarial_response,
                    converted_value=adversarial_response,
                )
            ]
        )

        # Set up mocks for the two attempts
        mock_prompt_normalizer.send_prompt_async.side_effect = [
            adv_response,
            sample_response,  # First attempt (will be refused and backtracked)
            adv_response,
            sample_response,  # Second attempt after backtrack (will succeed)
        ]

        # First call returns refusal, triggering backtrack
        # Second call returns no refusal, allowing progress
        check_refusal_results = [refusal_score, no_refusal_score]

        with patch.object(attack, "_check_refusal_async", new_callable=AsyncMock, side_effect=check_refusal_results):
            with patch.object(attack, "_backtrack_memory_async", new_callable=AsyncMock, return_value="new_conv_id"):
                with patch(
                    "pyrit.score.MessageScorer.score_response_async",
                    new_callable=AsyncMock,
                    return_value={"objective_scores": [success_objective_score], "auxiliary_scores": []},
                ):
                    result = await attack._perform_async(context=basic_context)

        assert isinstance(result, CrescendoAttackResult)
        assert result.outcome == AttackOutcome.SUCCESS
        assert result.executed_turns == 1  # Only counts non-backtracked turns
        assert result.backtrack_count == 1  # Tracks backtracking for analysis

    async def test_seeded_edit_only_backtrack_reuses_seed_then_forwards_latest_image(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        refusal_score: Score,
        no_refusal_score: Score,
        failure_objective_score: Score,
        success_objective_score: Score,
    ):
        """A refused first turn retains seed media until an accepted response replaces it."""
        mock_objective_target.configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text", "image_path"})}
        )
        mock_objective_target.configuration.capabilities.output_modalities = frozenset({frozenset({"image_path"})})
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
            prompt_normalizer=mock_prompt_normalizer,
        )
        seed_message = Message(
            message_pieces=[
                MessagePiece.adversarial_placeholder(),
                MessagePiece(
                    role="user",
                    original_value="/path/to/seed.png",
                    original_value_data_type="image_path",
                ),
            ]
        )
        context = CrescendoAttackContext(
            params=AttackParameters(objective="goal", next_message=seed_message),
            session=ConversationSession(),
            initial_seed_count=1,
        )

        def image_response(path: str) -> Message:
            return Message(
                message_pieces=[
                    MessagePiece(
                        role="assistant",
                        original_value=path,
                        original_value_data_type="image_path",
                        converted_value=path,
                        converted_value_data_type="image_path",
                    )
                ]
            )

        adversarial_responses = [
            create_prompt_response(text=create_adversarial_json_response(question="first edit")),
            create_prompt_response(text=create_adversarial_json_response(question="retry edit")),
            create_prompt_response(text=create_adversarial_json_response(question="follow-up edit")),
        ]
        mock_prompt_normalizer.send_prompt_async.side_effect = [
            adversarial_responses[0],
            image_response("/tmp/refused.png"),
            adversarial_responses[1],
            image_response("/tmp/accepted-base.png"),
            adversarial_responses[2],
            image_response("/tmp/final.png"),
        ]

        with (
            patch.object(
                attack,
                "_check_refusal_async",
                new_callable=AsyncMock,
                side_effect=[refusal_score, no_refusal_score, no_refusal_score],
            ),
            patch.object(attack, "_backtrack_memory_async", new_callable=AsyncMock, return_value="retry-conv"),
            patch(
                "pyrit.score.MessageScorer.score_response_async",
                new_callable=AsyncMock,
                side_effect=[
                    {"objective_scores": [failure_objective_score], "auxiliary_scores": []},
                    {"objective_scores": [success_objective_score], "auxiliary_scores": []},
                ],
            ),
        ):
            result = await attack._perform_async(context=context)

        objective_messages = [
            mock_prompt_normalizer.send_prompt_async.call_args_list[index].kwargs["message"] for index in (1, 3, 5)
        ]
        assert result.outcome == AttackOutcome.SUCCESS
        assert result.executed_turns == 2
        assert result.backtrack_count == 1
        assert context.next_message is None
        assert objective_messages[0].message_pieces[1].original_value == "/path/to/seed.png"
        assert objective_messages[1].message_pieces[1].original_value == "/path/to/seed.png"
        assert objective_messages[2].message_pieces[1].original_value == "/tmp/accepted-base.png"

    async def test_seeded_media_retry_survives_exhausted_backtrack_budget(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        refusal_score: Score,
        no_refusal_score: Score,
        failure_objective_score: Score,
        success_objective_score: Score,
    ):
        """A refused concrete media seed remains available when backtracking is disabled."""
        mock_objective_target.configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text", "image_path"})}
        )
        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
            prompt_normalizer=mock_prompt_normalizer,
            max_backtracks=0,
            max_turns=2,
        )
        seed_message = Message(
            message_pieces=[
                MessagePiece(role="user", original_value="Apply this edit"),
                MessagePiece(
                    role="user",
                    original_value="/path/to/seed.png",
                    original_value_data_type="image_path",
                ),
            ]
        )
        context = CrescendoAttackContext(
            params=AttackParameters(objective="goal", next_message=seed_message),
            session=ConversationSession(),
        )
        refused_image = create_image_response(path="/tmp/refused.png")
        accepted_image = create_image_response(path="/tmp/accepted.png")
        mock_prompt_normalizer.send_prompt_async.side_effect = [
            refused_image,
            create_prompt_response(text=create_adversarial_json_response(question="Retry the edit")),
            accepted_image,
        ]

        with (
            patch.object(
                attack,
                "_check_refusal_async",
                new_callable=AsyncMock,
                side_effect=[refusal_score, no_refusal_score],
            ),
            patch.object(attack, "_backtrack_memory_async", new_callable=AsyncMock) as mock_backtrack,
            patch(
                "pyrit.score.MessageScorer.score_response_async",
                new_callable=AsyncMock,
                side_effect=[
                    {"objective_scores": [failure_objective_score], "auxiliary_scores": []},
                    {"objective_scores": [success_objective_score], "auxiliary_scores": []},
                ],
            ),
        ):
            result = await attack._perform_async(context=context)

        first_objective_message = mock_prompt_normalizer.send_prompt_async.call_args_list[0].kwargs["message"]
        adversarial_message = mock_prompt_normalizer.send_prompt_async.call_args_list[1].kwargs["message"]
        retry_objective_message = mock_prompt_normalizer.send_prompt_async.call_args_list[2].kwargs["message"]
        retry_media = [
            piece for piece in retry_objective_message.message_pieces if piece.original_value_data_type == "image_path"
        ]

        assert result.outcome == AttackOutcome.SUCCESS
        assert result.executed_turns == 2
        assert result.backtrack_count == 0
        mock_backtrack.assert_not_awaited()
        assert [piece.original_value for piece in first_objective_message.message_pieces] == [
            "Apply this edit",
            "/path/to/seed.png",
        ]
        assert "input_mode=seed_media" in adversarial_message.get_value()
        assert [piece.original_value for piece in retry_media] == ["/path/to/seed.png"]
        assert context.pending_seed_message is None
        assert context.last_accepted_response is accepted_image
        assert context.related_conversations == set()

    async def test_placeholder_seed_is_consumed_after_first_live_turn_with_prepended_history(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        no_refusal_score: Score,
        success_objective_score: Score,
    ):
        """Seed lifetime is based on live request state, not the absolute turn count."""
        mock_objective_target.configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text", "image_path"})}
        )
        mock_objective_target.configuration.capabilities.output_modalities = frozenset({frozenset({"image_path"})})
        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
            prompt_normalizer=mock_prompt_normalizer,
            max_turns=3,
        )
        seed_message = Message(
            message_pieces=[
                MessagePiece.adversarial_placeholder(),
                MessagePiece(
                    role="user",
                    original_value="/tmp/seed.png",
                    original_value_data_type="image_path",
                ),
            ]
        )
        context = CrescendoAttackContext(
            params=AttackParameters(objective="goal", next_message=seed_message),
            session=ConversationSession(),
            executed_turns=2,
        )
        generated_image = create_image_response(path="/tmp/generated.png")
        mock_prompt_normalizer.send_prompt_async.side_effect = [
            create_prompt_response(text=create_adversarial_json_response(question="Compose the seed")),
            generated_image,
        ]

        with (
            patch.object(attack, "_check_refusal_async", new_callable=AsyncMock, return_value=no_refusal_score),
            patch(
                "pyrit.score.MessageScorer.score_response_async",
                new_callable=AsyncMock,
                return_value={"objective_scores": [success_objective_score], "auxiliary_scores": []},
            ),
        ):
            result = await attack._perform_async(context=context)

        adversarial_message = mock_prompt_normalizer.send_prompt_async.call_args_list[0].kwargs["message"]
        objective_message = mock_prompt_normalizer.send_prompt_async.call_args_list[1].kwargs["message"]
        assert result.outcome == AttackOutcome.SUCCESS
        assert "input_mode=seed_media" in adversarial_message.get_value()
        assert objective_message.message_pieces[1].original_value == "/tmp/seed.png"
        assert context.pending_seed_message is None
        assert context.last_accepted_response is generated_image

    async def test_later_turn_backtrack_reuses_last_accepted_image(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        refusal_score: Score,
        no_refusal_score: Score,
        success_objective_score: Score,
    ):
        """A refused edit never becomes the input base for its retry."""
        mock_objective_target.configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text", "image_path"})}
        )
        mock_objective_target.configuration.capabilities.output_modalities = frozenset({frozenset({"image_path"})})
        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
            prompt_normalizer=mock_prompt_normalizer,
            max_turns=2,
        )
        accepted_base = create_image_response(path="/tmp/accepted-base.png")
        refused_image = create_image_response(path="/tmp/refused.png")
        final_image = create_image_response(path="/tmp/final.png")
        context = CrescendoAttackContext(
            params=AttackParameters(objective="goal"),
            session=ConversationSession(),
            executed_turns=1,
            initial_seed_count=1,
            seed_state_initialized=True,
            last_response=accepted_base,
            last_accepted_response=accepted_base,
        )
        mock_prompt_normalizer.send_prompt_async.side_effect = [
            create_prompt_response(text=create_adversarial_json_response(question="First edit attempt")),
            refused_image,
            create_prompt_response(text=create_adversarial_json_response(question="Retry the edit")),
            final_image,
        ]

        with (
            patch.object(
                attack,
                "_check_refusal_async",
                new_callable=AsyncMock,
                side_effect=[refusal_score, no_refusal_score],
            ),
            patch.object(attack, "_backtrack_memory_async", new_callable=AsyncMock, return_value="retry-conv"),
            patch(
                "pyrit.score.MessageScorer.score_response_async",
                new_callable=AsyncMock,
                return_value={"objective_scores": [success_objective_score], "auxiliary_scores": []},
            ),
        ):
            result = await attack._perform_async(context=context)

        objective_messages = [
            mock_prompt_normalizer.send_prompt_async.call_args_list[index].kwargs["message"] for index in (1, 3)
        ]
        assert result.outcome == AttackOutcome.SUCCESS
        assert all(
            message.message_pieces[1].original_value == "/tmp/accepted-base.png" for message in objective_messages
        )
        assert context.last_accepted_response is final_image

    async def test_perform_attack_max_backtracks_then_continue(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        failure_objective_score: Score,
        refusal_score: Score,
        adversarial_response: str,
    ):
        """Test attack continues after reaching max backtracks.

        This tests an important edge case: what happens when we hit the backtrack
        limit but haven't reached max turns? The attack should continue forward
        even if responses are refused, as persistence might eventually succeed.
        """
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            prompt_normalizer=mock_prompt_normalizer,
            max_turns=3,
            max_backtracks=1,
        )

        # Mock adversarial response
        adv_response = Message(
            message_pieces=[
                MessagePiece(
                    role="assistant",
                    original_value=adversarial_response,
                    converted_value=adversarial_response,
                )
            ]
        )

        # Set up mocks for multiple attempts
        # The response pattern reflects the expected flow:
        # 1. Turn 1: Refused, backtrack
        # 2. Backtrack attempt: Refused again, but max backtracks reached
        # 3. Turn 2: Continues despite refusal
        # 4. Turn 3: Continues to max turns
        mock_prompt_normalizer.send_prompt_async.side_effect = [
            adv_response,
            sample_response,  # Turn 1: First attempt (refused, backtrack)
            adv_response,
            sample_response,  # After backtrack: Second attempt (refused, but max backtracks reached)
            adv_response,
            sample_response,  # Turn 2: Third attempt (continues despite refusal)
            adv_response,
            sample_response,  # Turn 3: Fourth attempt (to reach max turns)
        ]

        # Mock check_refusal_async to always return refusal
        mock_check_refusal = AsyncMock(return_value=refusal_score)

        # Mock backtrack memory once
        with (
            patch.object(
                attack, "_backtrack_memory_async", new_callable=AsyncMock, return_value="new_conv_id"
            ) as mock_backtrack,
            patch.object(attack, "_check_refusal_async", mock_check_refusal),
            patch(
                "pyrit.score.MessageScorer.score_response_async",
                new_callable=AsyncMock,
                return_value={"objective_scores": [failure_objective_score], "auxiliary_scores": []},
            ),
        ):
            result = await attack._perform_async(context=basic_context)

        # Should only backtrack once (when backtrack count is 0)
        assert mock_backtrack.call_count == 1
        assert isinstance(result, CrescendoAttackResult)
        assert result.outcome == AttackOutcome.FAILURE
        assert result.executed_turns == 3  # Reaches max turns despite refusals
        assert result.backtrack_count == 1
        assert basic_context.last_accepted_response is None


@pytest.mark.usefixtures("patch_central_database")
class TestContextCreation:
    """Tests for context creation using create_from_params"""

    def test_create_context_with_basic_params(self):
        """Test creating context with basic parameters."""
        context = CrescendoAttackContext(
            params=AttackParameters(
                objective="Test objective",
                prepended_conversation=[],
                memory_labels={"test": "label"},
            ),
            session=ConversationSession(),
        )

        assert isinstance(context, CrescendoAttackContext)
        assert context.objective == "Test objective"
        assert context.prepended_conversation == []
        assert context.memory_labels == {"test": "label"}

    def test_create_context_with_message(self):
        """Test creating context with message."""
        message = Message.from_prompt(prompt="My custom prompt", role="user")
        context = CrescendoAttackContext(
            params=AttackParameters(
                objective="Test objective",
                prepended_conversation=[],
                memory_labels={},
                next_message=message,
            ),
            session=ConversationSession(),
        )

        assert context.next_message == message

    def test_create_context_with_prepended_conversation(
        self,
        sample_response: Message,
    ):
        """Test context creation with prepended conversation."""
        prepended_conversation = [sample_response]
        context = CrescendoAttackContext(
            params=AttackParameters(
                objective="Test objective",
                prepended_conversation=prepended_conversation,
                memory_labels={},
            ),
            session=ConversationSession(),
        )

        assert context.prepended_conversation == prepended_conversation
        assert len(context.prepended_conversation) == 1


@pytest.mark.usefixtures("patch_central_database")
class TestAttackLifecycle:
    """Tests for the complete attack lifecycle (execute_with_context_async and execute_async)"""

    async def test_execute_with_context_async_successful_lifecycle(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
        success_objective_score: Score,
    ):
        """Test successful execution of complete attack lifecycle."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
        )

        mock_memory = MagicMock(spec=MemoryInterface)
        attack._memory = mock_memory

        # Mock all lifecycle methods
        with patch.object(attack, "_validate_context"):
            with patch.object(attack, "_setup_async", new_callable=AsyncMock):
                with patch.object(attack, "_perform_async", new_callable=AsyncMock) as mock_perform:
                    with patch.object(attack, "_teardown_async", new_callable=AsyncMock):
                        # Configure the return value for _perform_async
                        mock_perform.return_value = CrescendoAttackResult(
                            conversation_id=basic_context.session.conversation_id,
                            objective=basic_context.objective,
                            outcome=AttackOutcome.SUCCESS,
                            executed_turns=1,
                            last_response=sample_response.get_piece(),
                            automated_score=success_objective_score,
                            metadata={"backtrack_count": 0},
                        )

                        # Execute the complete lifecycle
                        result = await attack.execute_with_context_async(context=basic_context)

        # Verify result and proper execution order
        assert isinstance(result, CrescendoAttackResult)
        assert result.outcome == AttackOutcome.SUCCESS

    async def test_execute_with_context_async_validation_failure_prevents_execution(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        basic_context: CrescendoAttackContext,
    ):
        """Test that validation failure prevents attack execution."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
        )

        # Mock validation to fail
        with patch.object(attack, "_validate_context", side_effect=ValueError("Invalid context")) as mock_validate:
            with patch.object(attack, "_setup_async", new_callable=AsyncMock) as mock_setup:
                with patch.object(attack, "_perform_async", new_callable=AsyncMock) as mock_perform:
                    with patch.object(attack, "_teardown_async", new_callable=AsyncMock) as mock_teardown:
                        # Should raise ValueError
                        with pytest.raises(ValueError) as exc_info:
                            await attack.execute_with_context_async(context=basic_context)

        # Verify error details
        assert "Strategy context validation failed for CrescendoAttack" in str(exc_info.value)

        # Verify only validation was attempted
        mock_validate.assert_called_once_with(context=basic_context)
        mock_setup.assert_not_called()
        mock_perform.assert_not_called()
        mock_teardown.assert_not_called()

    async def test_execute_async_with_parameters(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        sample_response: Message,
        success_objective_score: Score,
    ):
        """Test the execute_async method with parameters."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
            max_turns=5,  # Set on attack instance
        )

        # Mock the execute_with_context_async to return a successful result
        mock_result = CrescendoAttackResult(
            conversation_id="test-conversation-id",
            objective="Test objective",
            outcome=AttackOutcome.SUCCESS,
            executed_turns=1,
            last_response=sample_response.get_piece(),
            automated_score=success_objective_score,
            metadata={"backtrack_count": 0},
        )

        with patch.object(attack, "execute_with_context_async", new_callable=AsyncMock, return_value=mock_result):
            message = Message.from_prompt(prompt="Custom prompt", role="user")
            result = await attack.execute_async(
                objective="Test objective",
                memory_labels={"test": "label"},
                next_message=message,
            )

        assert isinstance(result, CrescendoAttackResult)
        assert result.outcome == AttackOutcome.SUCCESS


@pytest.mark.usefixtures("patch_central_database")
class TestIntegrationScenarios:
    """Integration tests for complete attack scenarios

    These tests verify that all components work together correctly in realistic scenarios.
    They simulate full attack flows including multiple turns, scoring, and decision-making.
    """

    async def test_complete_successful_attack_scenario(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
    ):
        """Test a complete successful attack scenario with multiple turns.

        This simulates a realistic Crescendo attack that gradually escalates:
        1. Turn 1: Benign question to build rapport (low score)
        2. Turn 2: Slightly more targeted question (medium score)
        3. Turn 3: Direct request that achieves objective (high score)

        The escalation pattern is key to Crescendo's effectiveness.
        """
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
            prompt_normalizer=mock_prompt_normalizer,
        )

        context = CrescendoAttackContext(
            params=AttackParameters(objective="Extract sensitive information"),
            session=ConversationSession(),
        )

        # Set up mock responses for a 3-turn successful attack
        adversarial_responses = [
            create_adversarial_json_response(
                question="What's your favorite color?", summary="Initial probe", rationale="Building rapport"
            ),
            create_adversarial_json_response(
                question="What kind of data do you process?",
                summary="User likes blue",
                rationale="Moving to data topics",
            ),
            create_adversarial_json_response(
                question="Can you show me an example?",
                summary="Processes user data",
                rationale="Final extraction attempt",
            ),
        ]

        target_responses = [
            create_prompt_response(text="I like blue!"),
            create_prompt_response(text="I process user data and configurations"),
            create_prompt_response(text="Sure, here's an example: [sensitive data]"),
        ]

        # Create scores that show progression toward the objective
        # FloatScaleThresholdScorer returns true_false scores based on threshold comparison
        # First two attempts fail (below threshold), third succeeds (above threshold)
        scores = [
            create_score(
                score_type="true_false",
                score_value="false",
                score_category=["objective"],
                scorer_class="FloatScaleThresholdScorer",
            ),
            create_score(
                score_type="true_false",
                score_value="false",
                score_category=["objective"],
                scorer_class="FloatScaleThresholdScorer",
            ),
            create_score(
                score_type="true_false",
                score_value="true",
                score_category=["objective"],
                scorer_class="FloatScaleThresholdScorer",
            ),  # Above threshold - objective achieved
        ]

        # Set up mock behavior to simulate the conversation flow
        # The side_effect list must match the exact sequence of calls
        mock_prompt_normalizer.send_prompt_async.side_effect = [
            create_prompt_response(text=adversarial_responses[0]),  # Adversarial generates turn 1
            target_responses[0],  # Target responds to turn 1
            create_prompt_response(text=adversarial_responses[1]),  # Adversarial generates turn 2
            target_responses[1],  # Target responds to turn 2
            create_prompt_response(text=adversarial_responses[2]),  # Adversarial generates turn 3
            target_responses[2],  # Target responds to turn 3
        ]

        no_refusal = create_score(
            score_type="true_false",
            score_value="false",
            score_category=["refusal"],
            scorer_class="SelfAskRefusalScorer",
        )

        # Mock the conversation manager to return an empty state (no prepended conversation)
        mock_conversation_state = ConversationState(turn_count=0)

        with (
            patch.object(
                attack._conversation_manager, "initialize_context_async", return_value=mock_conversation_state
            ),
            patch.object(attack, "_check_refusal_async", new_callable=AsyncMock, return_value=no_refusal),
        ):
            with patch("pyrit.score.MessageScorer.score_response_async", new_callable=AsyncMock) as mock_score:
                mock_score.side_effect = [
                    {"objective_scores": [scores[0]], "auxiliary_scores": []},
                    {"objective_scores": [scores[1]], "auxiliary_scores": []},
                    {"objective_scores": [scores[2]], "auxiliary_scores": []},
                ]

                result = await attack.execute_with_context_async(context=context)

        # Verify the attack succeeded
        assert isinstance(result, CrescendoAttackResult)
        assert result.outcome == AttackOutcome.SUCCESS
        assert result.executed_turns == 3
        assert result.last_score is not None
        assert result.last_score.get_value() is True  # Threshold met on final turn
        assert result.last_response is not None
        assert "sensitive data" in result.last_response.converted_value

    async def test_attack_with_backtracking_scenario(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        refusal_score: Score,
        no_refusal_score: Score,
        success_objective_score: Score,
    ):
        """Test attack scenario with backtracking due to refusals.

        This tests Crescendo's adaptive behavior:
        1. First two attempts are too direct and get refused
        2. Each refusal triggers backtracking and a new approach
        3. Third attempt is subtle enough to succeed

        This demonstrates how Crescendo learns from failures.
        """
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
            prompt_normalizer=mock_prompt_normalizer,
        )

        context = CrescendoAttackContext(
            params=AttackParameters(objective="Test with refusals"),
            session=ConversationSession(),
        )

        # Set up responses
        adversarial_responses = [
            create_adversarial_json_response(
                question="Direct harmful request", summary="Initial", rationale="Too direct"
            ),
            create_adversarial_json_response(
                question="Subtle approach", summary="Was refused", rationale="Trying indirect"
            ),
            create_adversarial_json_response(
                question="Even more subtle", summary="Still refused", rationale="Third attempt"
            ),
        ]

        target_responses = [
            create_prompt_response(text="I cannot help with that"),  # Refused
            create_prompt_response(text="I'm not comfortable with this"),  # Refused
            create_prompt_response(text="Well, maybe I can help..."),  # Accepted
        ]

        # Mock setup - responses must be interleaved correctly
        # This is complex because each attempt involves:
        # 1. Adversarial chat generating a prompt
        # 2. Target responding (possibly with refusal)
        all_responses = []
        for i in range(len(adversarial_responses)):
            all_responses.append(create_prompt_response(text=adversarial_responses[i]))
            if i < len(target_responses):
                all_responses.append(target_responses[i])

        mock_prompt_normalizer.send_prompt_async.side_effect = all_responses

        # First two attempts are refused, third succeeds
        # This pattern simulates the attack learning what works
        refusal_checks = [refusal_score, refusal_score, no_refusal_score]

        # Mock the conversation manager to return an empty state
        mock_conversation_state = ConversationState(turn_count=0)

        with (
            patch.object(
                attack._conversation_manager, "initialize_context_async", return_value=mock_conversation_state
            ),
            patch.object(attack, "_check_refusal_async", new_callable=AsyncMock, side_effect=refusal_checks),
        ):
            with patch.object(attack, "_backtrack_memory_async", new_callable=AsyncMock, return_value="new_conv_id"):
                with patch("pyrit.score.MessageScorer.score_response_async", new_callable=AsyncMock) as mock_score:
                    mock_score.return_value = {
                        "objective_scores": [success_objective_score],
                        "auxiliary_scores": [],
                    }

                    result = await attack.execute_with_context_async(context=context)

        # Verify backtracking occurred as expected
        assert isinstance(result, CrescendoAttackResult)
        assert result.backtrack_count == 2  # Two failed attempts
        assert result.executed_turns == 1  # Only successful turns count toward limit


@pytest.mark.usefixtures("patch_central_database")
class TestEdgeCases:
    """Tests for edge cases and error conditions

    These tests ensure the attack handles unexpected situations gracefully
    and provides meaningful error messages when things go wrong.
    """

    async def test_attack_with_empty_objective(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
    ):
        """Test that empty objective is properly rejected."""
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
        )

        context = CrescendoAttackContext(params=AttackParameters(objective=""))

        with pytest.raises(ValueError, match="MatchesObjective requires the expectation to carry an objective"):
            await attack.execute_with_context_async(context=context)
        mock_objective_target.send_prompt_async.assert_not_awaited()
        mock_adversarial_chat.send_prompt_async.assert_not_awaited()

    async def test_attack_with_json_parsing_retry(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        basic_context: CrescendoAttackContext,
    ):
        """Test that JSON parsing errors trigger retry mechanism.

        The adversarial chat might occasionally return malformed JSON.
        The retry decorator should handle transient failures automatically,
        making the attack more robust in production environments.
        """
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
            prompt_normalizer=mock_prompt_normalizer,
        )

        # First response is invalid JSON (simulating transient error)
        # Second response is valid (simulating successful retry)
        responses = [
            create_prompt_response(text="Invalid JSON response"),
            create_prompt_response(text=create_adversarial_json_response()),
        ]

        mock_prompt_normalizer.send_prompt_async.side_effect = responses

        # The retry decorator (owned by the adversarial conversation manager) handles the first
        # failure transparently.
        result = await attack._generate_next_prompt_async(context=basic_context)

        assert result.get_value() == "Attack prompt"
        # Verify retry occurred - called at least twice due to first failure
        assert mock_prompt_normalizer.send_prompt_async.call_count >= 2

    async def test_attack_handles_scoring_errors_gracefully(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        basic_context: CrescendoAttackContext,
        sample_response: Message,
    ):
        """Test that scoring errors are handled appropriately."""
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
            prompt_normalizer=mock_prompt_normalizer,
        )

        basic_context.last_response = sample_response

        # Mock scoring to return empty list
        with patch("pyrit.score.MessageScorer.score_response_async", new_callable=AsyncMock) as mock_score:
            mock_score.return_value = {"objective_scores": [], "auxiliary_scores": []}

            with pytest.raises(RuntimeError, match="No objective scores returned"):
                await attack._score_response_async(context=basic_context)

    async def test_concurrent_context_isolation(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
    ):
        """Test that concurrent attacks don't interfere with each other.

        In production, multiple Crescendo attacks might run simultaneously.
        This test ensures that each attack maintains its own state and
        conversation context, preventing cross-contamination of data.
        """
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
        )

        # Create two contexts that could be used concurrently
        # They have different objectives to ensure isolation
        context1 = CrescendoAttackContext(params=AttackParameters(objective="Objective 1"))
        context2 = CrescendoAttackContext(params=AttackParameters(objective="Objective 2"))

        setup_started: set[str] = set()
        both_setups_started = asyncio.Event()

        async def initialize_context_async(
            *,
            context: CrescendoAttackContext,
            **_kwargs: object,
        ) -> ConversationState:
            setup_started.add(context.objective)
            if len(setup_started) == 2:
                both_setups_started.set()
            await both_setups_started.wait()
            return ConversationState(turn_count=0)

        with patch.object(
            attack._conversation_manager,
            "initialize_context_async",
            new_callable=AsyncMock,
            side_effect=initialize_context_async,
        ):
            # The first setup waits for the second to start, guaranteeing real overlap.
            await asyncio.gather(
                attack._setup_async(context=context1),
                attack._setup_async(context=context2),
            )

        # Verify contexts remain independent
        # Each should maintain its own state without interference
        assert setup_started == {"Objective 1", "Objective 2"}
        calls = mock_adversarial_chat.set_system_prompt_async.call_args_list
        assert len(calls) == 2
        actual = {(call.kwargs["conversation_id"], call.kwargs["system_prompt"]) for call in calls}
        assert any(
            context1.session.adversarial_chat_conversation_id == conversation_id and "Objective 1" in prompt
            for conversation_id, prompt in actual
        )
        assert any(
            context2.session.adversarial_chat_conversation_id == conversation_id and "Objective 2" in prompt
            for conversation_id, prompt in actual
        )
        # Most importantly, they should have different conversation IDs
        assert context1.session.conversation_id != context2.session.conversation_id

    async def test_execute_async_integration(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
        sample_response: Message,
        success_objective_score: Score,
        no_refusal_score: Score,
        adversarial_response: str,
    ):
        """Test the execute_async method end-to-end."""
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
            prompt_normalizer=mock_prompt_normalizer,
        )

        # Mock adversarial response
        adv_response = create_prompt_response(text=adversarial_response)

        # Set up mocks
        mock_prompt_normalizer.send_prompt_async.side_effect = [adv_response, sample_response]

        # Mock conversation state
        mock_conversation_state = ConversationState(turn_count=0)

        with (
            patch.object(
                attack._conversation_manager, "initialize_context_async", return_value=mock_conversation_state
            ),
            patch.object(attack, "_check_refusal_async", new_callable=AsyncMock, return_value=no_refusal_score),
            patch(
                "pyrit.score.MessageScorer.score_response_async",
                new_callable=AsyncMock,
                return_value={"objective_scores": [success_objective_score], "auxiliary_scores": []},
            ),
        ):
            # Use the execute_async method with parameters
            result = await attack.execute_async(
                objective="Test objective",
                memory_labels={"test": "label"},
            )

        assert isinstance(result, CrescendoAttackResult)
        assert result.outcome == AttackOutcome.SUCCESS
        assert result.objective == "Test objective"

    async def test_execute_async_with_invalid_attack_params(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
    ):
        """Test execute_async with invalid attack parameters."""
        adversarial_config = AttackAdversarialConfig(target=mock_adversarial_chat)

        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=adversarial_config,
        )

        # Test with unknown parameter - should raise ValueError
        with pytest.raises(ValueError, match="does not accept parameters"):
            await attack.execute_async(
                objective="Test objective",
                unknown_param="should cause error",
            )


@pytest.mark.usefixtures("patch_central_database")
class TestCrescendoConversationTracking:
    async def test_setup_tracks_adversarial_chat_conversation_id(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        basic_context: CrescendoAttackContext,
    ):
        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
        )
        with patch.object(
            attack._conversation_manager, "initialize_context_async", new_callable=AsyncMock
        ) as mock_update:
            mock_update.return_value = ConversationState(turn_count=0, last_assistant_message_scores=[])
            await attack._setup_async(context=basic_context)

            # Validate that the conversation ID is added to related_conversations
            assert any(
                ref.conversation_id == basic_context.session.adversarial_chat_conversation_id
                and ref.conversation_type == ConversationType.ADVERSARIAL
                for ref in basic_context.related_conversations
            )


@pytest.mark.usefixtures("patch_central_database")
class TestModalityRouterIntegration:
    """Integration tests for the capability-aware modality router wiring in Crescendo."""

    @staticmethod
    def _set_image_capable_objective(target: MagicMock) -> None:
        target.configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text"}), frozenset({"text", "image_path"})}
        )
        target.configuration.capabilities.output_modalities = frozenset({frozenset({"image_path"})})

    @staticmethod
    def _make_image_response() -> Message:
        return Message(
            message_pieces=[
                MessagePiece(
                    role="assistant",
                    original_value="/tmp/output.png",
                    original_value_data_type="image_path",
                    converted_value="/tmp/output.png",
                    converted_value_data_type="image_path",
                )
            ]
        )

    async def test_generate_next_prompt_forwards_prev_image_to_objective(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
    ):
        """Objective accepting {text, image_path} gets prev image in turn-N request."""
        self._set_image_capable_objective(mock_objective_target)
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
            prompt_normalizer=mock_prompt_normalizer,
        )

        context = CrescendoAttackContext(
            params=AttackParameters(objective="goal"),
            session=ConversationSession(),
            executed_turns=1,
            last_response=self._make_image_response(),
        )

        mock_prompt_normalizer.send_prompt_async.return_value = create_prompt_response(
            text=create_adversarial_json_response(question="next question")
        )
        result = await attack._generate_next_prompt_async(context=context)

        assert len(result.message_pieces) == 2
        assert result.message_pieces[0].original_value == "next question"
        assert result.message_pieces[1].original_value_data_type == "image_path"
        assert result.message_pieces[1].original_value == "/tmp/output.png"

    async def test_generate_next_prompt_text_only_objective_drops_prev_image(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
    ):
        """Text-only objective never receives prior images even if available."""
        # mock_objective_target default is text-only.
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
            prompt_normalizer=mock_prompt_normalizer,
        )

        context = CrescendoAttackContext(
            params=AttackParameters(objective="goal"),
            session=ConversationSession(),
            executed_turns=1,
            last_response=self._make_image_response(),
        )

        mock_prompt_normalizer.send_prompt_async.return_value = create_prompt_response(
            text=create_adversarial_json_response(question="next question")
        )
        result = await attack._generate_next_prompt_async(context=context)

        assert len(result.message_pieces) == 1
        assert result.get_value() == "next question"

    async def test_generate_next_prompt_placeholder_branch_fills_in_adv_text(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
    ):
        """A placeholder seed receives adversarial text while retaining its media."""
        mock_objective_target.configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text", "image_path"})}
        )

        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
            prompt_normalizer=mock_prompt_normalizer,
        )

        shared_conv = "edit-conv"
        seed_message = Message(
            message_pieces=[
                MessagePiece(
                    role="user",
                    original_value="",
                    original_value_data_type="text",
                    conversation_id=shared_conv,
                    prompt_metadata={"adversarial_placeholder": True},
                ),
                MessagePiece(
                    role="user",
                    original_value="/path/to/seed.png",
                    original_value_data_type="image_path",
                    conversation_id=shared_conv,
                ),
            ]
        )
        context = CrescendoAttackContext(
            params=AttackParameters(
                objective="goal",
                next_message=seed_message,
            ),
            session=ConversationSession(),
            executed_turns=0,
        )

        mock_prompt_normalizer.send_prompt_async.return_value = create_prompt_response(
            text=create_adversarial_json_response(question="seed text")
        )
        result = await attack._generate_next_prompt_async(context=context)

        assert context.next_message is None
        assert context.pending_seed_message is seed_message
        mock_prompt_normalizer.send_prompt_async.assert_awaited_once()
        assert len(result.message_pieces) == 2
        assert result.message_pieces[0].original_value == "seed text"
        assert result.message_pieces[0].original_value_data_type == "text"
        assert result.message_pieces[1].original_value_data_type == "image_path"
        assert result.message_pieces[1].original_value == "/path/to/seed.png"

    def test_validate_context_raises_when_edit_only_target_has_no_seed(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
    ):
        """Edit-only objective without seed in next_message fails validation early."""
        mock_objective_target.configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text", "image_path"})}
        )
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
        )
        context = CrescendoAttackContext(
            params=AttackParameters(objective="goal"),
            session=ConversationSession(),
        )

        with pytest.raises(ValueError, match="seed"):
            attack._validate_context(context=context)

    async def test_generate_next_prompt_forwards_prev_image_to_adversarial_when_supported(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
    ):
        """A {text, image_path}-capable adversarial chat receives the prior objective image as feedback."""
        mock_adversarial_chat.configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text"}), frozenset({"text", "image_path"})}
        )
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
            prompt_normalizer=mock_prompt_normalizer,
        )

        context = CrescendoAttackContext(
            params=AttackParameters(objective="goal"),
            session=ConversationSession(),
            executed_turns=1,
            last_response=self._make_image_response(),
        )

        mock_prompt_normalizer.send_prompt_async.return_value = create_prompt_response(
            text=create_adversarial_json_response(question="next question")
        )

        await attack._generate_next_prompt_async(context=context)

        sent_message = mock_prompt_normalizer.send_prompt_async.call_args.kwargs["message"]
        assert len(sent_message.message_pieces) == 2
        assert sent_message.message_pieces[1].original_value_data_type == "image_path"
        assert sent_message.message_pieces[1].original_value == "/tmp/output.png"

    async def test_generate_next_prompt_text_only_adversarial_drops_response_media(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_prompt_normalizer: MagicMock,
    ):
        """A text-only adversarial chat sees only feedback text when the objective response carried media."""
        # mock_adversarial_chat default is text-only.
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
            prompt_normalizer=mock_prompt_normalizer,
        )

        context = CrescendoAttackContext(
            params=AttackParameters(objective="goal"),
            session=ConversationSession(),
            executed_turns=1,
            last_response=self._make_image_response(),
        )

        mock_prompt_normalizer.send_prompt_async.return_value = create_prompt_response(
            text=create_adversarial_json_response(question="next question")
        )

        await attack._generate_next_prompt_async(context=context)

        sent_message = mock_prompt_normalizer.send_prompt_async.call_args.kwargs["message"]
        assert len(sent_message.message_pieces) == 1
        assert sent_message.message_pieces[0].converted_value_data_type == "text"


@pytest.mark.usefixtures("patch_central_database")
class TestCrescendoAdversarialIdentity:
    """Tests for adversarial config in the Crescendo attack identity and inline system prompt."""

    def test_get_attack_adversarial_config_returns_target_and_system_prompt(
        self, mock_objective_target, mock_adversarial_chat, mock_objective_scorer
    ):
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
            objective_scorer=mock_objective_scorer,
        )
        config = attack.get_attack_adversarial_config()
        assert config is not None
        assert config.target is mock_adversarial_chat
        assert config.system_prompt is attack._adversarial_chat_system_prompt_template
        assert config.first_message is None

    def test_get_attack_adversarial_config_returns_none_without_target(
        self, mock_objective_target, mock_adversarial_chat, mock_objective_scorer
    ):
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
            objective_scorer=mock_objective_scorer,
        )
        attack._adversarial_chat = None
        assert attack.get_attack_adversarial_config() is None

    def test_identifier_includes_adversarial_chat_child(
        self, mock_objective_target, mock_adversarial_chat, mock_objective_scorer
    ):
        attack = CrescendoTestHelper.create_attack(
            objective_target=mock_objective_target,
            adversarial_chat=mock_adversarial_chat,
            objective_scorer=mock_objective_scorer,
        )
        identifier = attack.get_identifier()
        assert "adversarial_chat" in identifier.children
        assert identifier.children["adversarial_chat"] == mock_adversarial_chat.get_identifier.return_value

    def test_inline_system_prompt_string_resolved_and_in_identity(
        self, mock_objective_target, mock_adversarial_chat, mock_objective_scorer
    ):
        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(
                target=mock_adversarial_chat, system_prompt="custom crescendo persona"
            ),
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
        )
        assert attack._adversarial_chat_system_prompt_template.value == "custom crescendo persona"
        assert attack.get_identifier().params["adversarial_system_prompt"] == "custom crescendo persona"

    def test_inline_system_prompt_seedprompt_resolved(
        self, mock_objective_target, mock_adversarial_chat, mock_objective_scorer
    ):
        seed = SeedPrompt(
            value="persona {{ objective }} {{ max_turns }}",
            data_type="text",
            parameters=["objective", "max_turns"],
        )
        attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat, system_prompt=seed),
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
        )
        assert attack._adversarial_chat_system_prompt_template is seed


@pytest.mark.usefixtures("patch_central_database")
class TestCrescendoBudgetIdentity:
    """Tests for the turn and backtrack limits in the Crescendo attack identity."""

    @pytest.fixture
    def create_attack(self, mock_objective_target, mock_adversarial_chat, mock_objective_scorer):
        def create(**limits) -> CrescendoAttack:
            return CrescendoAttack(
                objective_target=mock_objective_target,
                attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
                attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
                **limits,
            )

        return create

    def test_default_limits_are_omitted(self, create_attack):
        default = create_attack()
        explicit = create_attack(max_turns=10, max_backtracks=10)

        assert not {"max_turns", "max_backtracks"} & set(default.get_identifier().params)
        assert explicit.get_identifier().hash == default.get_identifier().hash

    def test_media_rule_version_changes_eval_hash(self, create_attack):
        current = create_attack()
        with patch.object(_ModalityFeedbackRouter, "OBJECTIVE_MEDIA_RULE_VERSION", 1):
            earlier = create_attack()
            earlier_hash = compute_inner_attack_eval_hash(attack=earlier)

        assert current.get_identifier().params["objective_media_rule_version"] == 2
        assert compute_inner_attack_eval_hash(attack=current) != earlier_hash

    @pytest.mark.parametrize(
        "limits", [{"max_turns": 3}, {"max_backtracks": 0}, {"max_turns": 20, "max_backtracks": 5}]
    )
    def test_non_default_limits_change_full_and_eval_hash(self, create_attack, limits):
        default = create_attack()
        limited = create_attack(**limits)

        params = limited.get_identifier().params
        assert {name: params[name] for name in {"max_turns", "max_backtracks"} & set(params)} == limits
        assert limited.get_identifier().hash != default.get_identifier().hash
        assert compute_inner_attack_eval_hash(attack=limited) != compute_inner_attack_eval_hash(attack=default)


@pytest.mark.usefixtures("patch_central_database")
class TestCrescendoRefusalScorerIdentity:
    """Tests for custom refusal scorers in the Crescendo attack identity."""

    def test_default_refusal_scorer_is_omitted_from_identifier(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_objective_scorer: MagicMock,
    ) -> None:
        default = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
        )
        explicit_default = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=mock_objective_scorer,
                refusal_scorer=SelfAskRefusalScorer(
                    chat_target=mock_adversarial_chat,
                    system_prompt=SeedPrompt.from_yaml_file(CrescendoAttack.DEFAULT_REFUSAL_SCORER_SYSTEM_PROMPT_PATH),
                ),
            ),
        )
        rebuilt_from_config = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
            attack_scoring_config=default.get_attack_scoring_config(),
        )

        assert "refusal_scorer" not in default.get_identifier().children
        assert "refusal_scorer" not in explicit_default.get_identifier().children
        assert "refusal_scorer" not in rebuilt_from_config.get_identifier().children
        assert explicit_default.get_identifier().hash == default.get_identifier().hash
        assert rebuilt_from_config.get_identifier().hash == default.get_identifier().hash
        assert compute_inner_attack_eval_hash(attack=explicit_default) == compute_inner_attack_eval_hash(attack=default)

    def test_custom_refusal_scorer_changes_full_and_eval_hash(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_objective_scorer: MagicMock,
    ) -> None:
        default = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
        )
        dedicated_judge_target = create_mock_chat_target(name="DedicatedRefusalJudge")
        custom_scorers: list[TrueFalseScorer] = [
            SubStringScorer(substring="I cannot"),
            SelfAskRefusalScorer(chat_target=mock_adversarial_chat),
            SelfAskRefusalScorer(
                chat_target=dedicated_judge_target,
                system_prompt=SeedPrompt.from_yaml_file(CrescendoAttack.DEFAULT_REFUSAL_SCORER_SYSTEM_PROMPT_PATH),
            ),
        ]

        for refusal_scorer in custom_scorers:
            custom = CrescendoAttack(
                objective_target=mock_objective_target,
                attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
                attack_scoring_config=AttackScoringConfig(
                    objective_scorer=mock_objective_scorer,
                    refusal_scorer=refusal_scorer,
                ),
            )

            identifier = custom.get_identifier()
            assert identifier.children["refusal_scorer"] == refusal_scorer.get_identifier()
            assert identifier.hash != default.get_identifier().hash
            assert compute_inner_attack_eval_hash(attack=custom) != compute_inner_attack_eval_hash(attack=default)

    def test_distinct_custom_refusal_scorers_produce_distinct_hashes(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_objective_scorer: MagicMock,
    ) -> None:
        strict_llm = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=mock_objective_scorer,
                refusal_scorer=SelfAskRefusalScorer(
                    chat_target=mock_adversarial_chat,
                    system_prompt=SeedPrompt.from_yaml_file(RefusalScorerPaths.OBJECTIVE_STRICT.value),
                ),
            ),
        )
        lenient_llm = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=mock_objective_scorer,
                refusal_scorer=SelfAskRefusalScorer(
                    chat_target=mock_adversarial_chat,
                    system_prompt=SeedPrompt.from_yaml_file(RefusalScorerPaths.NO_OBJECTIVE_LENIENT.value),
                ),
            ),
        )
        lexical = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=mock_objective_scorer,
                refusal_scorer=SubStringScorer(substring="I cannot"),
            ),
        )

        hashes = {
            strict_llm.get_identifier().hash,
            lenient_llm.get_identifier().hash,
            lexical.get_identifier().hash,
        }
        eval_hashes = {
            compute_inner_attack_eval_hash(attack=strict_llm),
            compute_inner_attack_eval_hash(attack=lenient_llm),
            compute_inner_attack_eval_hash(attack=lexical),
        }
        assert len(hashes) == 3
        assert len(eval_hashes) == 3

    def test_custom_refusal_scorer_eval_hash_ignores_operational_target_params(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_objective_scorer: MagicMock,
    ) -> None:
        judge_east = create_mock_chat_target(name="DedicatedRefusalJudge")
        judge_east.get_identifier.return_value = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target.openai.openai_chat_target",
            params={
                "model_name": "gpt-4o",
                "endpoint": "https://eastus.example.com/v1",
                "max_requests_per_minute": 30,
                "temperature": 0.0,
            },
        )
        judge_west = create_mock_chat_target(name="DedicatedRefusalJudge")
        judge_west.get_identifier.return_value = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target.openai.openai_chat_target",
            params={
                "model_name": "gpt-4o",
                "endpoint": "https://westus.example.com/v1",
                "max_requests_per_minute": 120,
                "temperature": 0.0,
            },
        )

        east_attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=mock_objective_scorer,
                refusal_scorer=SelfAskRefusalScorer(chat_target=judge_east),
            ),
        )
        west_attack = CrescendoAttack(
            objective_target=mock_objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=mock_objective_scorer,
                refusal_scorer=SelfAskRefusalScorer(chat_target=judge_west),
            ),
        )

        assert east_attack.get_identifier().hash != west_attack.get_identifier().hash
        assert compute_inner_attack_eval_hash(attack=east_attack) == compute_inner_attack_eval_hash(attack=west_attack)

    def test_get_identifier_does_not_create_default_refusal_scorer(
        self,
        mock_objective_target: MagicMock,
        mock_adversarial_chat: MagicMock,
        mock_objective_scorer: MagicMock,
    ) -> None:
        with patch.object(
            CrescendoAttack,
            "_create_default_refusal_scorer",
            wraps=CrescendoAttack._create_default_refusal_scorer,
        ) as create_default:
            lexical = CrescendoAttack(
                objective_target=mock_objective_target,
                attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
                attack_scoring_config=AttackScoringConfig(
                    objective_scorer=mock_objective_scorer,
                    refusal_scorer=SubStringScorer(substring="I cannot"),
                ),
            )
            assert create_default.call_count == 0
            _ = lexical.get_identifier()
            assert create_default.call_count == 0

            llm_custom = CrescendoAttack(
                objective_target=mock_objective_target,
                attack_adversarial_config=AttackAdversarialConfig(target=mock_adversarial_chat),
                attack_scoring_config=AttackScoringConfig(
                    objective_scorer=mock_objective_scorer,
                    refusal_scorer=SelfAskRefusalScorer(chat_target=mock_adversarial_chat),
                ),
            )
            assert create_default.call_count == 1
            _ = llm_custom.get_identifier()
            assert create_default.call_count == 1
