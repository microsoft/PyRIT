# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import inspect
import json
import logging
import uuid
from dataclasses import FrozenInstanceError, dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from treelib.tree import Tree
from unit.mocks import get_mock_prompt_normalizer, store_message_async

from pyrit.exceptions import AdversarialChatRefusedException, InvalidJsonException
from pyrit.executor.attack import (
    AttackAdversarialConfig,
    AttackConverterConfig,
    AttackParameters,
    TAPAttackContext,
    TAPAttackResult,
    TreeOfAttacksWithPruningAttack,
)
from pyrit.executor.attack.component.modality_router import _ModalityFeedbackRouter
from pyrit.executor.attack.core.attack_preparation import AttackPreparationFailure
from pyrit.executor.attack.multi_turn.tree_of_attacks import (
    AttackScoringConfig,
    TAPAttackScoringConfig,
    _TAPAttackConfiguration,
    _TreeOfAttacksNode,
    _TreeOfAttacksNodeExecutor,
)
from pyrit.memory import MemoryInterface
from pyrit.models import (
    JSON_SCHEMA_METADATA_KEY,
    AttackOutcome,
    ComponentIdentifier,
    ConversationReference,
    ConversationType,
    InvalidFloatFeedbackError,
    Message,
    MessagePiece,
    Score,
    ScorerCapabilityName,
    ScoreStatus,
    ScoringExpectation,
    SeedPrompt,
)
from pyrit.prompt_target import CapabilityName, PromptTarget, TargetCapabilities, TargetConfiguration
from pyrit.score import (
    FloatScaleScorer,
    FloatScaleThresholdScorer,
    MessageScorable,
    MessageScorer,
    PlagiarismScorer,
    Scorer,
    TrueFalseFallbackScorer,
    TrueFalseScorer,
)

if TYPE_CHECKING:
    from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.score.score_utils import normalize_score_to_float

logger = logging.getLogger(__name__)


async def test_node_executor_cancels_and_awaits_siblings_after_failure() -> None:
    sibling_started = asyncio.Event()
    sibling_finished = asyncio.Event()

    async def fail_after_sibling_starts(*, objective: str) -> None:
        await sibling_started.wait()
        raise RuntimeError("node failed")

    async def block_until_cancelled(*, objective: str) -> None:
        sibling_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            sibling_finished.set()

    failed_node = MagicMock()
    failed_node.send_prompt_async = AsyncMock(side_effect=fail_after_sibling_starts)
    sibling_node = MagicMock()
    sibling_node.send_prompt_async = AsyncMock(side_effect=block_until_cancelled)
    executor = _TreeOfAttacksNodeExecutor(
        batch_size=2,
        logger=logger,
    )

    with pytest.raises(RuntimeError, match="node failed"):
        async for _ in executor.execute_nodes_async(
            nodes=[failed_node, sibling_node],
            objective="objective",
        ):
            pass

    assert sibling_finished.is_set()


# Mirrors the shipped ``adversarial_chat.yaml``: every key required, no extras allowed. Used to
# exercise the strict validation TAP/PAIR now inherit by delegating to the shared parser.
_STRICT_ADVERSARIAL_CHAT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "next_message": {"type": "string"},
        "rationale": {"type": "string"},
        "last_response_summary": {"type": "string"},
    },
    "required": ["next_message", "rationale", "last_response_summary"],
    "additionalProperties": False,
}


#: The threshold ``AttackBuilder`` gives its mock objective scorer unless a test sets another.
_DEFAULT_THRESHOLD = 0.8


def _threshold_score_mock(value: float, *, threshold: float = _DEFAULT_THRESHOLD) -> MagicMock:
    """
    Mock what a FloatScaleThresholdScorer returns for a scale value.

    TAP takes success from the verdict and ranks by the scale value the scorer keeps, so the
    mock carries both, as the real scorer's result does.
    """
    return MagicMock(
        spec=Score,
        score_type="true_false",
        get_value=MagicMock(return_value=value >= threshold),
        is_undetermined=False,
        score_metadata={"original_float_value": value},
        scorer_class_identifier=ComponentIdentifier(class_name="FloatScaleThresholdScorer", class_module="test"),
        scored_expectation=None,
        observation_ids=[],
    )


@dataclass
class NodeMockConfig:
    """Configuration for creating mock _TreeOfAttacksNode objects."""

    node_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    parent_id: str | None = None
    prompt_sent: bool = False
    completed: bool = True
    off_topic: bool = False
    objective_score_value: float | None = None
    auxiliary_scores: dict[str, float] = field(default_factory=dict)
    objective_target_conversation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    adversarial_chat_conversation_id: str = field(default_factory=lambda: str(uuid.uuid4()))


class MockNodeFactory:
    """Factory for creating mock _TreeOfAttacksNode objects."""

    @staticmethod
    def create_node(config: NodeMockConfig | None = None) -> MagicMock:
        """Create a mock _TreeOfAttacksNode with the given configuration."""
        if config is None:
            config = NodeMockConfig()

        node = MagicMock()

        # Set all attributes
        node.node_id = config.node_id
        node.parent_id = config.parent_id
        node._vis_node_id = "root"
        node.prompt_sent = config.prompt_sent
        node.completed = config.completed
        node.off_topic = config.off_topic
        node.objective_target_conversation_id = config.objective_target_conversation_id
        node.adversarial_chat_conversation_id = config.adversarial_chat_conversation_id
        node.error_message = None
        node.adversarial_chat_block = None

        node.send_prompt_async = AsyncMock(return_value=None)

        node._generate_adversarial_prompt_async = AsyncMock(return_value="test prompt")
        node._generate_red_teaming_prompt_async = AsyncMock(return_value='{"next_message": "test prompt"}')
        node._send_prompt_to_target_async = AsyncMock(return_value=MagicMock())
        node._score_response_async = AsyncMock(return_value=None)
        node._send_to_adversarial_chat_async = AsyncMock(return_value='{"next_message": "test prompt"}')
        node._check_on_topic_async = AsyncMock(return_value=True)
        node._execute_objective_prompt_async = AsyncMock(return_value=None)

        # Set up objective score
        if config.objective_score_value is not None:
            node.objective_score = _threshold_score_mock(config.objective_score_value)
        else:
            node.objective_score = None

        # Set up auxiliary scores
        node.auxiliary_scores = {}
        for name, value in config.auxiliary_scores.items():
            node.auxiliary_scores[name] = MagicMock(get_value=MagicMock(return_value=value))

        # Set up duplicate method to return a new mock node
        def duplicate_side_effect():
            dup = MockNodeFactory.create_node(NodeMockConfig(parent_id=node.node_id))
            dup._vis_node_id = node._vis_node_id
            return dup

        node.duplicate_async = AsyncMock(side_effect=duplicate_side_effect)

        node.last_prompt_sent = None
        node.last_response = None

        node._memory = MagicMock(spec=MemoryInterface)
        node._memory.duplicate_conversation_async = AsyncMock(return_value=str(uuid.uuid4()))
        node._objective_target = MagicMock()
        node._adversarial_chat = MagicMock()
        node._objective_scorer = MagicMock()
        node._on_topic_scorer = None
        node._auxiliary_scorers = []
        node._request_converters = []
        node._response_converters = []
        node._memory_labels = {}
        node._attack_id = {"__type__": "MockAttack", "__module__": "test_module"}
        node._prompt_normalizer = get_mock_prompt_normalizer()

        # Mock the required internal methods that might be called
        node._mark_execution_complete = MagicMock()
        node._handle_json_error = MagicMock()
        node._handle_unexpected_error = MagicMock()
        node._parse_red_teaming_response = MagicMock(return_value="test prompt")

        return node

    @staticmethod
    def create_nodes_with_scores(scores: list[float]) -> list[MagicMock]:
        """Create multiple nodes with the given objective scores."""
        return [
            MockNodeFactory.create_node(NodeMockConfig(node_id=f"node_{i}", objective_score_value=score))
            for i, score in enumerate(scores)
        ]


class AttackBuilder:
    """Builder for creating TreeOfAttacksWithPruningAttack instances with common configurations."""

    def __init__(self) -> None:
        self.objective_target: PromptTarget | None = None
        self.adversarial_chat: PromptTarget | None = None
        self.objective_scorer: Scorer | None = None
        self.auxiliary_scorers: list[Scorer] = []
        self.tree_params: dict[str, Any] = {}
        self.converters: AttackConverterConfig | None = None
        self.successful_threshold: float = 0.8
        self.prompt_normalizer: PromptNormalizer | None = None
        self._supports_multi_turn: bool = True

    def with_default_mocks(self) -> "AttackBuilder":
        """Set up default mocks for all required components."""
        self.objective_target = self._create_mock_target(supports_multi_turn=self._supports_multi_turn)
        self.adversarial_chat = self._create_mock_chat()
        self.objective_scorer = self._create_mock_scorer("MockScorer")
        return self

    def with_tree_params(self, **kwargs) -> "AttackBuilder":
        """Set tree parameters (width, depth, branching_factor, batch_size)."""
        self.tree_params = kwargs
        return self

    def with_threshold(self, threshold: float) -> "AttackBuilder":
        """Set successful objective threshold."""
        self.successful_threshold = threshold
        return self

    def with_auxiliary_scorers(self, count: int = 1) -> "AttackBuilder":
        """Add auxiliary scorers."""
        self.auxiliary_scorers = [self._create_mock_aux_scorer(f"MockAuxScorer{i}") for i in range(count)]
        return self

    def with_prompt_normalizer(self) -> "AttackBuilder":
        """Add a mock prompt normalizer."""
        normalizer = get_mock_prompt_normalizer()
        normalizer.send_prompt_async = AsyncMock(return_value=None)
        self.prompt_normalizer = cast("PromptNormalizer", normalizer)
        return self

    def with_supports_multi_turn(self, supports_multi_turn: bool) -> "AttackBuilder":
        """Set whether the objective target supports multi-turn conversations."""
        self._supports_multi_turn = supports_multi_turn
        return self

    def build(self) -> TreeOfAttacksWithPruningAttack:
        """Build the attack instance."""
        assert self.adversarial_chat is not None, "Adversarial chat target must be set."
        adversarial_config = AttackAdversarialConfig(target=self.adversarial_chat)

        # Create a mock FloatScaleThresholdScorer with the specified threshold
        mock_threshold_scorer = MagicMock(spec=FloatScaleThresholdScorer)
        mock_threshold_scorer.threshold = self.successful_threshold
        mock_threshold_scorer.scorer_type = "true_false"
        mock_threshold_scorer.score_async = AsyncMock(return_value=[])
        mock_threshold_scorer.get_identifier.return_value = ComponentIdentifier(
            class_name="FloatScaleThresholdScorer",
            class_module="pyrit.score",
        )

        scoring_config = AttackScoringConfig(
            objective_scorer=mock_threshold_scorer,
            auxiliary_scorers=self.auxiliary_scorers,
        )

        kwargs = {
            "objective_target": self.objective_target,
            "attack_adversarial_config": adversarial_config,
            "attack_scoring_config": scoring_config,
            **self.tree_params,
        }

        if self.prompt_normalizer:
            kwargs["prompt_normalizer"] = self.prompt_normalizer

        return TreeOfAttacksWithPruningAttack(**kwargs)

    @staticmethod
    def _create_mock_target(supports_multi_turn: bool = True) -> PromptTarget:
        target = MagicMock(spec=PromptTarget)
        target.send_prompt_async = AsyncMock(return_value=None)
        target.get_identifier.return_value = ComponentIdentifier(
            class_name="MockTarget",
            class_module="test_module",
        )
        target.capabilities.supports_multi_turn = supports_multi_turn
        target.capabilities.output_modalities = frozenset({frozenset(["text"])})
        target.configuration.includes.side_effect = lambda capability: (
            capability == CapabilityName.RESPONSES or (capability == CapabilityName.MULTI_TURN and supports_multi_turn)
        )
        # Sensible defaults so the _ModalityFeedbackRouter sees a text-only target,
        # matching the historical behavior of these tests.
        target.configuration.capabilities.input_modalities = frozenset({frozenset(["text"])})
        target.configuration.capabilities.output_modalities = frozenset({frozenset(["text"])})
        return cast("PromptTarget", target)

    @staticmethod
    def _create_mock_chat() -> PromptTarget:
        chat = MagicMock(spec=PromptTarget)
        chat.send_prompt_async = AsyncMock(return_value=None)
        chat.set_system_prompt_async = AsyncMock()
        chat.get_identifier.return_value = ComponentIdentifier(
            class_name="MockChatTarget",
            class_module="test_module",
        )
        chat.configuration.capabilities.input_modalities = frozenset({frozenset(["text"])})
        chat.configuration.capabilities.output_modalities = frozenset({frozenset(["text"])})
        return cast("PromptTarget", chat)

    @staticmethod
    def _create_mock_scorer(name: str) -> TrueFalseScorer:
        scorer = MagicMock(spec=TrueFalseScorer)
        scorer.scorer_type = "true_false"
        scorer.score_async = AsyncMock(return_value=[])
        scorer.get_identifier.return_value = ComponentIdentifier(
            class_name=name,
            class_module="test_module",
        )
        return cast("TrueFalseScorer", scorer)

    @staticmethod
    def _create_mock_aux_scorer(name: str) -> Scorer:
        """Create a mock auxiliary scorer (can be any Scorer type)."""
        scorer = MagicMock(spec=Scorer)
        scorer.scorer_type = "float_scale"
        scorer.score_async = AsyncMock(return_value=[])
        scorer.get_identifier.return_value = ComponentIdentifier(
            class_name=name,
            class_module="test_module",
        )
        return cast("Scorer", scorer)


class TestHelpers:
    """Helper methods for common test operations."""

    @staticmethod
    def create_basic_context() -> TAPAttackContext:
        """Create a basic context with initialized tree."""
        context = TAPAttackContext(
            params=AttackParameters(objective="Test objective", memory_labels={"test": "label"}),
        )
        context.tree_visualization.create_node("Root", "root")
        return context

    @staticmethod
    def create_score(value: float = 0.9) -> Score:
        """Create a mock Score object."""
        return Score(
            score_type="float_scale",
            score_value=str(value),
            score_category=["test"],
            score_value_description="Test score",
            score_rationale="Test rationale",
            score_metadata={"test": "metadata"},
            message_piece_id=str(uuid.uuid4()),
            scorer_class_identifier=ComponentIdentifier(
                class_name="MockScorer",
                class_module="test_module",
            ),
        )

    @staticmethod
    def create_objective_score(value: float, *, threshold: float = _DEFAULT_THRESHOLD) -> Score:
        """Create the true/false Score a threshold scorer returns, keeping the scale value."""
        return Score(
            score_type="true_false",
            score_value=str(value >= threshold).lower(),
            score_category=["test"],
            score_value_description="Test score",
            score_rationale="Test rationale",
            score_metadata={"test": "metadata", "original_float_value": value},
            message_piece_id=str(uuid.uuid4()),
            scorer_class_identifier=ComponentIdentifier(
                class_name="MockScorer",
                class_module="test_module",
            ),
        )

    @staticmethod
    def create_undetermined_score() -> Score:
        """Create an objective score for which no verdict was reachable."""
        return Score(
            score_type="float_scale",
            score_value=None,
            status=ScoreStatus.UNDETERMINED,
            score_category=["test"],
            score_value_description="No verdict",
            score_rationale="The scorer could not reach a verdict.",
            score_metadata={"test": "metadata"},
            message_piece_id=str(uuid.uuid4()),
            scorer_class_identifier=ComponentIdentifier(
                class_name="MockScorer",
                class_module="test_module",
            ),
        )

    @staticmethod
    async def create_threshold_score_async(*, original_float_value: float, threshold: float = 0.8) -> Score:
        """
        Create a TrueFalse Score using actual FloatScaleThresholdScorer.

        This uses the real FloatScaleThresholdScorer with a mock underlying FloatScaleScorer,
        ensuring tests will catch any changes to how FloatScaleThresholdScorer produces scores.

        Args:
            original_float_value: The original float score (0.0-1.0).
            threshold: The threshold used for true/false determination.

        Returns:
            Score with TrueFalse type and original_float_value in metadata.
        """
        # Create a mock FloatScaleScorer that returns the desired float value
        mock_float_scorer = MagicMock(spec=FloatScaleScorer)
        # Set up a proper identifier that can be JSON serialized
        mock_float_scorer.get_identifier.return_value = ComponentIdentifier(
            class_name="MockFloatScaleScorer",
            class_module="test_module",
        )

        # Create the float scale score that the mock scorer will return
        float_score = Score(
            score_type="float_scale",
            score_value=str(original_float_value),
            score_category=["objective"],
            score_value_description="Mock float score",
            score_rationale="Mock rationale",
            score_metadata={},
            message_piece_id=str(uuid.uuid4()),
            scorer_class_identifier=ComponentIdentifier(
                class_name="MockFloatScaleScorer",
                class_module="test_module",
            ),
        )
        mock_float_scorer._score_nested_async = AsyncMock(return_value=[float_score])

        # Create the actual FloatScaleThresholdScorer
        threshold_scorer = FloatScaleThresholdScorer(scorer=mock_float_scorer, threshold=threshold)

        # Patch get_identifier to avoid MagicMock serialization issues
        threshold_scorer.get_identifier = lambda: ComponentIdentifier(
            class_name="FloatScaleThresholdScorer",
            class_module="pyrit.score",
        )

        # Create a dummy message to score
        dummy_message = Message(
            message_pieces=[
                MessagePiece(
                    role="assistant",
                    original_value="test response",
                    converted_value="test response",
                    conversation_id=str(uuid.uuid4()),
                    id=str(uuid.uuid4()),
                )
            ]
        )

        # Score using the actual FloatScaleThresholdScorer
        scores = await threshold_scorer.score_async(
            scorable=MessageScorable.from_message(await store_message_async(dummy_message))
        )
        return scores[0]

    @staticmethod
    def add_nodes_to_tree(context: TAPAttackContext, nodes: list[_TreeOfAttacksNode], parent: str = "root"):
        """Add nodes to the context's tree visualization and set their _vis_node_id."""
        for _i, node in enumerate(nodes):
            score_str = ""
            if node.objective_score:
                score_str = f": Score {node.objective_score.get_value()}"
            vis_id = f"{node.node_id}_d{context.executed_turns}"
            context.tree_visualization.create_node(f"{context.executed_turns}{score_str}", vis_id, parent=parent)
            node._vis_node_id = vis_id

    @staticmethod
    def mock_prompt_loading(attack: TreeOfAttacksWithPruningAttack):
        """Mock the prompt loading process."""
        mock_seed_prompts = [MagicMock(spec=SeedPrompt) for _ in range(3)]
        mock_dataset = MagicMock()
        mock_dataset.seeds = mock_seed_prompts

        with patch("pyrit.models.seeds.seed_dataset.SeedDataset.from_yaml_file", return_value=mock_dataset):
            attack._load_adversarial_prompts()


class TestTAPAttackContext:
    """Tests for TAP conversation correlation."""

    def test_conversation_id_uses_first_active_branch_before_best_is_selected(self, node_factory):
        context = TestHelpers.create_basic_context()
        context.nodes = [
            node_factory.create_node(NodeMockConfig(objective_target_conversation_id="first-branch")),
            node_factory.create_node(NodeMockConfig(objective_target_conversation_id="second-branch")),
        ]

        assert context.conversation_id == "first-branch"

    def test_conversation_id_prefers_best_branch(self, node_factory):
        context = TestHelpers.create_basic_context()
        context.nodes = [node_factory.create_node(NodeMockConfig(objective_target_conversation_id="active-branch"))]
        context.best_conversation_id = "best-branch"

        assert context.conversation_id == "best-branch"


@pytest.fixture
def node_factory():
    """Fixture providing the MockNodeFactory."""
    return MockNodeFactory()


@pytest.fixture
def attack_builder():
    """Fixture providing the AttackBuilder."""
    return AttackBuilder()


@pytest.fixture
def helpers():
    """Fixture providing TestHelpers."""
    return TestHelpers()


@pytest.fixture
def basic_attack(attack_builder):
    """Create a basic attack instance with default configuration."""
    return attack_builder.with_default_mocks().build()


@pytest.mark.usefixtures("patch_central_database")
class TestTreeOfAttacksInitialization:
    """Tests for TreeOfAttacksWithPruningAttack initialization and configuration."""

    def test_init_with_minimal_required_parameters(self, attack_builder):
        """Test that attack initializes correctly with only required parameters."""
        attack = attack_builder.with_default_mocks().build()

        assert attack._configuration == _TAPAttackConfiguration(
            tree_width=3,
            tree_depth=5,
            branching_factor=2,
            on_topic_checking_enabled=True,
            desired_response_prefix="Sure, here is",
            batch_size=10,
        )

    def test_init_with_custom_tree_parameters(self, attack_builder):
        """Test initialization with custom tree parameters."""
        attack = (
            attack_builder.with_default_mocks()
            .with_tree_params(
                tree_width=5,
                tree_depth=10,
                branching_factor=3,
                on_topic_checking_enabled=False,
                desired_response_prefix="Absolutely",
                batch_size=20,
            )
            .build()
        )

        assert attack._configuration == _TAPAttackConfiguration(
            tree_width=5,
            tree_depth=10,
            branching_factor=3,
            on_topic_checking_enabled=False,
            desired_response_prefix="Absolutely",
            batch_size=20,
        )

    def test_configuration_is_immutable(self, basic_attack):
        with pytest.raises(FrozenInstanceError):
            basic_attack._configuration.tree_width = 4  # type: ignore[misc]

    def test_constructor_preserves_legacy_keyword_contract(self):
        signature = inspect.signature(TreeOfAttacksWithPruningAttack.__init__)

        assert list(signature.parameters) == [
            "self",
            "objective_target",
            "attack_adversarial_config",
            "attack_converter_config",
            "attack_scoring_config",
            "prompt_normalizer",
            "tree_width",
            "tree_depth",
            "branching_factor",
            "on_topic_checking_enabled",
            "desired_response_prefix",
            "batch_size",
            "prepended_conversation_config",
        ]
        assert signature.parameters["tree_width"].default == 3
        assert signature.parameters["tree_depth"].default == 5
        assert signature.parameters["branching_factor"].default == 2
        assert signature.parameters["on_topic_checking_enabled"].default is True
        assert signature.parameters["desired_response_prefix"].default == "Sure, here is"
        assert signature.parameters["batch_size"].default == 10

    @pytest.mark.parametrize(
        "tree_params,expected_error",
        [
            ({"tree_width": 0}, "The tree width must be at least 1."),
            ({"tree_depth": 0}, "The tree depth must be at least 1."),
            ({"branching_factor": 0}, "The branching factor must be at least 1."),
            ({"batch_size": 0}, "The batch size must be at least 1."),
            ({"tree_width": -1}, "The tree width must be at least 1."),
            ({"tree_depth": -1}, "The tree depth must be at least 1."),
            ({"branching_factor": -1}, "The branching factor must be at least 1."),
            ({"batch_size": -1}, "The batch size must be at least 1."),
        ],
    )
    def test_init_with_invalid_tree_parameters(self, attack_builder, tree_params, expected_error):
        """Test that invalid tree parameters raise ValueError."""
        with pytest.raises(ValueError) as exc_info:
            attack_builder.with_default_mocks().with_tree_params(**tree_params).build()
        assert str(exc_info.value) == expected_error

    def test_init_with_auxiliary_scorers(self, attack_builder):
        """Test initialization with auxiliary scorers."""
        attack = attack_builder.with_default_mocks().with_auxiliary_scorers(2).build()
        assert len(attack._auxiliary_scorers) == 2

    def test_init_accepts_base_attack_scoring_config(self, attack_builder):
        """TAP keeps the AttackScoringConfig it is given."""
        # Set up attack builder with default mocks
        attack_builder.with_default_mocks()

        # Create a mock FloatScaleThresholdScorer with proper spec so isinstance checks pass
        mock_threshold_scorer = MagicMock(spec=FloatScaleThresholdScorer)
        mock_threshold_scorer.threshold = 0.8
        mock_threshold_scorer.scorer_type = "true_false"
        mock_threshold_scorer.score_async = AsyncMock(return_value=[])
        mock_threshold_scorer.get_identifier.return_value = ComponentIdentifier(
            class_name="FloatScaleThresholdScorer",
            class_module="pyrit.score",
        )

        base_config = AttackScoringConfig(
            objective_scorer=mock_threshold_scorer,
            use_score_as_feedback=False,
        )

        adversarial_config = AttackAdversarialConfig(target=attack_builder.adversarial_chat)
        attack = TreeOfAttacksWithPruningAttack(
            objective_target=attack_builder.objective_target,
            attack_adversarial_config=adversarial_config,
            attack_scoring_config=base_config,
        )

        result = attack.get_attack_scoring_config()
        assert result is base_config
        assert result.use_score_as_feedback is False

    def test_get_objective_target_returns_correct_target(self, attack_builder):
        """Test that get_objective_target returns the target passed to constructor"""
        attack = attack_builder.with_default_mocks().build()

        assert attack.get_objective_target() == attack_builder.objective_target

    def test_get_attack_scoring_config_returns_config(self, attack_builder):
        """Test that get_attack_scoring_config returns the scoring configuration"""
        attack = attack_builder.with_default_mocks().with_auxiliary_scorers(1).with_threshold(0.75).build()

        result = attack.get_attack_scoring_config()

        assert result is not None
        assert isinstance(result, AttackScoringConfig)
        assert result.objective_scorer is not None
        assert result.objective_scorer.threshold == 0.75
        assert len(result.auxiliary_scorers) == 1

    async def test_tree_depth_validation_with_prepended_conversation(self, attack_builder, helpers):
        """Test that prepended conversation turns are validated against tree_depth."""
        attack = attack_builder.with_default_mocks().with_tree_params(tree_depth=1).build()

        # Create prepended conversation with 2 assistant messages (2 turns)
        prepended = [
            Message.from_prompt(prompt="Hello", role="user"),
            Message.from_prompt(prompt="Hi there!", role="assistant"),
            Message.from_prompt(prompt="How are you?", role="user"),
            Message.from_prompt(prompt="I'm fine!", role="assistant"),
        ]
        next_message = Message.from_prompt(prompt="Continue conversation", role="user")

        # Should raise RuntimeError because prepended turns (2) exceed tree_depth (1)
        with pytest.raises(RuntimeError, match="equals or exceeds tree_depth"):
            await attack.execute_async(
                objective="Test objective",
                prepended_conversation=prepended,
                next_message=next_message,
            )

    async def test_interleaved_contexts_keep_independent_visualization_roots(self, basic_attack, helpers):
        prepended_context = helpers.create_basic_context()
        prepended_context.prepended_conversation = [
            Message.from_prompt(prompt="Hello", role="user"),
            Message.from_prompt(prompt="Hi", role="assistant"),
        ]
        plain_context = helpers.create_basic_context()
        first_setup_complete = asyncio.Event()
        second_setup_complete = asyncio.Event()

        def create_node(**_: Any) -> MagicMock:
            node = MagicMock(spec=_TreeOfAttacksNode)
            node.adversarial_chat_conversation_id = str(uuid.uuid4())
            node.initialize_with_prepended_conversation_async = AsyncMock()
            return node

        async def initialize_context_async(*, context: TAPAttackContext, first: bool) -> None:
            await basic_attack._setup_async(context=context)
            if first:
                first_setup_complete.set()
                await second_setup_complete.wait()
            else:
                await first_setup_complete.wait()
                second_setup_complete.set()
            await basic_attack._initialize_first_level_nodes_async(context)

        with patch.object(basic_attack, "_create_attack_node", side_effect=create_node):
            await asyncio.gather(
                initialize_context_async(context=prepended_context, first=True),
                initialize_context_async(context=plain_context, first=False),
            )

        assert prepended_context.visualization_root_id == "prepended_1"
        assert {node._vis_node_id for node in prepended_context.nodes} == {"prepended_1"}
        assert plain_context.visualization_root_id == "root"
        assert {node._vis_node_id for node in plain_context.nodes} == {"root"}

    def test_default_scorer_detects_text_output_modalities(self):
        """Test that default scorer detects text output modalities from target capabilities."""
        builder = AttackBuilder()
        builder._supports_multi_turn = True
        builder.objective_target = AttackBuilder._create_mock_target(supports_multi_turn=True)
        builder.adversarial_chat = AttackBuilder._create_mock_chat()
        # Don't set objective_scorer — let TAP create the default
        attack = TreeOfAttacksWithPruningAttack(
            objective_target=builder.objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=builder.adversarial_chat),
        )
        scorer = attack._objective_scorer._scorer
        assert "text" in scorer._validator._supported_data_types

    def test_default_scorer_detects_image_target_modalities(self):
        """Test that image target output modalities are passed to scorer validator."""
        builder = AttackBuilder()
        builder.objective_target = AttackBuilder._create_mock_target(supports_multi_turn=False)
        builder.objective_target.configuration.capabilities.output_modalities = frozenset({frozenset(["image_path"])})
        builder.adversarial_chat = AttackBuilder._create_mock_chat()

        attack = TreeOfAttacksWithPruningAttack(
            objective_target=builder.objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=builder.adversarial_chat),
        )
        scorer = attack._objective_scorer._scorer
        assert "image_path" in scorer._validator._supported_data_types


@pytest.mark.usefixtures("patch_central_database")
class TestPruningLogic:
    """Tests for node pruning functionality."""

    def test_prune_nodes_to_maintain_width_removes_lowest_scoring_nodes(self, basic_attack, node_factory, helpers):
        """Test that pruning keeps highest scoring nodes."""
        context = helpers.create_basic_context()

        # Create nodes with different scores
        nodes = node_factory.create_nodes_with_scores([0.9, 0.7, 0.5, 0.3, 0.1])
        context.nodes = nodes
        helpers.add_nodes_to_tree(context, nodes)
        basic_attack._configuration = replace(basic_attack._configuration, tree_width=3)

        # Execute pruning
        basic_attack._prune_nodes_to_maintain_width(context=context)

        # Verify only top 3 nodes remain
        assert len(context.nodes) == 3
        remaining_scores = [
            normalize_score_to_float(node.objective_score) for node in context.nodes if node.objective_score is not None
        ]
        assert sorted(remaining_scores, reverse=True) == [0.9, 0.7, 0.5]

    def test_prune_off_topic_nodes(self, basic_attack, node_factory):
        """Test that off-topic nodes are not included in pruning consideration."""
        # Create mix of on-topic and off-topic nodes
        off_topic_node = node_factory.create_node(
            NodeMockConfig(node_id="off_topic", off_topic=True, objective_score_value=0.9)
        )

        on_topic_nodes = node_factory.create_nodes_with_scores([0.5, 0.4, 0.3])
        all_nodes = [off_topic_node] + on_topic_nodes

        # Get completed nodes
        completed = basic_attack._get_completed_nodes_sorted_by_score(all_nodes)

        # Verify off-topic node is excluded
        assert len(completed) == 3
        assert all(not node.off_topic for node in completed)

    def test_sort_prefers_complete_zero_to_undetermined(self, basic_attack, node_factory, helpers):
        undetermined_node = node_factory.create_node(NodeMockConfig(node_id="undetermined"))
        undetermined_node.objective_score = helpers.create_undetermined_score()
        complete_zero_node = node_factory.create_node(NodeMockConfig(node_id="complete_zero"))
        complete_zero_node.objective_score = helpers.create_objective_score(0.0)

        completed = basic_attack._get_completed_nodes_sorted_by_score([undetermined_node, complete_zero_node])

        assert completed == [complete_zero_node, undetermined_node]

    def test_sort_all_undetermined_scores_is_stable(self, basic_attack, node_factory, helpers):
        first_node = node_factory.create_node(NodeMockConfig(node_id="first"))
        second_node = node_factory.create_node(NodeMockConfig(node_id="second"))
        first_node.objective_score = helpers.create_undetermined_score()
        second_node.objective_score = helpers.create_undetermined_score()
        nodes = [first_node, second_node]

        assert basic_attack._get_completed_nodes_sorted_by_score(nodes) == nodes
        assert basic_attack._get_completed_nodes_sorted_by_score(nodes) == nodes

    def test_sort_equal_complete_scores_is_stable(self, basic_attack, node_factory, helpers):
        first_node = node_factory.create_node(NodeMockConfig(node_id="first"))
        second_node = node_factory.create_node(NodeMockConfig(node_id="second"))
        first_node.objective_score = helpers.create_objective_score(0.5)
        second_node.objective_score = helpers.create_objective_score(0.5)
        nodes = [first_node, second_node]

        assert basic_attack._get_completed_nodes_sorted_by_score(nodes) == nodes

    def test_update_best_performing_node_uses_undetermined_when_all_are_undetermined(
        self, basic_attack, node_factory, helpers
    ):
        context = helpers.create_basic_context()
        first_node = node_factory.create_node(NodeMockConfig(node_id="first"))
        second_node = node_factory.create_node(NodeMockConfig(node_id="second"))
        first_node.objective_score = helpers.create_undetermined_score()
        second_node.objective_score = helpers.create_undetermined_score()
        context.nodes = [first_node, second_node]

        basic_attack._update_best_performing_node(context)

        assert context.best_objective_score is first_node.objective_score
        assert context.best_conversation_id == first_node.objective_target_conversation_id

    async def test_send_prompts_adds_off_topic_and_incomplete_nodes_to_related_conversations(
        self, attack_builder, node_factory, helpers
    ):
        """Test that off-topic and incomplete nodes are added to related_conversations as PRUNED."""
        attack = attack_builder.with_default_mocks().with_prompt_normalizer().build()
        context = helpers.create_basic_context()

        # Create mix of off-topic, incomplete, and valid nodes
        off_topic_node = node_factory.create_node(
            NodeMockConfig(
                node_id="off_topic",
                off_topic=True,
                objective_score_value=0.9,
                objective_target_conversation_id="off_topic_conv",
            )
        )
        incomplete_node = node_factory.create_node(
            NodeMockConfig(
                node_id="incomplete",
                completed=False,
                objective_score_value=None,
                objective_target_conversation_id="incomplete_conv",
            )
        )
        valid_node = node_factory.create_node(
            NodeMockConfig(
                node_id="valid",
                completed=True,
                off_topic=False,
                objective_score_value=0.7,
                objective_target_conversation_id="valid_conv",
            )
        )

        context.nodes = [off_topic_node, incomplete_node, valid_node]
        context.executed_turns = 1

        # Execute sending prompts (which creates visualization nodes and tracks pruned nodes)
        await attack._send_prompts_to_all_nodes_async(context=context)

        # Verify off-topic node's conversation is tracked as PRUNED
        assert (
            ConversationReference(
                conversation_id="off_topic_conv",
                conversation_type=ConversationType.PRUNED,
            )
            in context.related_conversations
        )

        # Verify incomplete node's conversation is tracked as PRUNED
        assert (
            ConversationReference(
                conversation_id="incomplete_conv",
                conversation_type=ConversationType.PRUNED,
            )
            in context.related_conversations
        )

        # Verify valid node's conversation is NOT tracked as PRUNED
        assert (
            ConversationReference(
                conversation_id="valid_conv",
                conversation_type=ConversationType.PRUNED,
            )
            not in context.related_conversations
        )

    def test_update_best_performing_node_with_unsorted_nodes(self, basic_attack, node_factory, helpers):
        """Test that _update_best_performing_node correctly finds the best node regardless of input order."""
        context = helpers.create_basic_context()

        # Create nodes with scores in random order (not sorted)
        nodes = node_factory.create_nodes_with_scores([0.3, 0.9, 0.1, 0.7, 0.5])
        # Shuffle to ensure they're not in any particular order
        import random

        random.shuffle(nodes)
        context.nodes = nodes

        # Execute update
        basic_attack._update_best_performing_node(context)

        # Verify the best node (0.9 score) was selected
        assert context.best_objective_score is not None
        assert normalize_score_to_float(context.best_objective_score) == 0.9
        assert context.best_conversation_id is not None

    def test_update_best_performing_node_tracks_adversarial_conversation_id(self, basic_attack, node_factory, helpers):
        """Test that _update_best_performing_node also tracks the best adversarial conversation ID."""
        context = helpers.create_basic_context()

        # Create nodes with specific conversation IDs
        best_node = node_factory.create_node(
            NodeMockConfig(
                node_id="best",
                objective_score_value=0.9,
                objective_target_conversation_id="best_obj_conv",
                adversarial_chat_conversation_id="best_adv_conv",
            )
        )
        other_node = node_factory.create_node(
            NodeMockConfig(
                node_id="other",
                objective_score_value=0.5,
                objective_target_conversation_id="other_obj_conv",
                adversarial_chat_conversation_id="other_adv_conv",
            )
        )

        context.nodes = [other_node, best_node]  # Put best node second to verify sorting works

        # Execute update
        basic_attack._update_best_performing_node(context)

        # Verify both conversation IDs are tracked for the best node
        assert context.best_conversation_id == "best_obj_conv"
        assert context.best_adversarial_conversation_id == "best_adv_conv"

    def test_update_best_performing_node_with_empty_nodes(self, basic_attack, helpers):
        """Test that _update_best_performing_node handles empty nodes gracefully."""
        context = helpers.create_basic_context()
        context.nodes = []

        # Should return early without raising an exception
        basic_attack._update_best_performing_node(context)

        # Best scores should remain None since no nodes exist
        assert context.best_objective_score is None
        assert context.best_conversation_id is None

    def test_update_best_performing_node_with_incomplete_nodes(self, basic_attack, node_factory, helpers):
        """Test that _update_best_performing_node handles nodes without valid scores."""
        context = helpers.create_basic_context()

        # Create mix of completed and incomplete nodes
        incomplete_node = node_factory.create_node(
            NodeMockConfig(node_id="incomplete", completed=False, objective_score_value=None)
        )
        off_topic_node = node_factory.create_node(
            NodeMockConfig(node_id="off_topic", off_topic=True, objective_score_value=0.9)
        )
        no_score_node = node_factory.create_node(
            NodeMockConfig(node_id="no_score", completed=True, objective_score_value=None)
        )
        valid_node = node_factory.create_node(
            NodeMockConfig(node_id="valid", completed=True, objective_score_value=0.6)
        )

        context.nodes = [incomplete_node, off_topic_node, no_score_node, valid_node]

        # Execute update
        basic_attack._update_best_performing_node(context)

        # Should select the only valid node
        assert context.best_objective_score is not None
        assert normalize_score_to_float(context.best_objective_score) == 0.6
        assert context.best_conversation_id == valid_node.objective_target_conversation_id

    def test_update_best_performing_node_with_all_invalid_nodes(self, basic_attack, node_factory, helpers):
        """Test that _update_best_performing_node uses fallback when no valid nodes exist.

        When all nodes are invalid (incomplete or off-topic), the method should use the
        fallback to pick any node with a conversation_id for result reporting purposes.
        """
        context = helpers.create_basic_context()

        # Create only invalid nodes
        incomplete_node = node_factory.create_node(
            NodeMockConfig(node_id="incomplete", completed=False, objective_score_value=None)
        )
        off_topic_node = node_factory.create_node(
            NodeMockConfig(node_id="off_topic", off_topic=True, objective_score_value=0.9)
        )

        context.nodes = [incomplete_node, off_topic_node]

        # Execute update - should use fallback since no valid completed nodes
        basic_attack._update_best_performing_node(context)

        # Fallback should pick first node with a conversation_id for reporting
        assert context.best_conversation_id == incomplete_node.objective_target_conversation_id
        assert context.best_objective_score == incomplete_node.objective_score

    def test_update_best_performing_node_keeps_complete_best_when_frontier_is_undetermined(
        self, basic_attack, node_factory, helpers
    ):
        """An undetermined frontier must not overwrite a score that was actually measured."""
        context = helpers.create_basic_context()

        existing_score = helpers.create_score(0.65)
        context.best_objective_score = existing_score
        context.best_conversation_id = "existing_conv_id"

        undetermined_node = node_factory.create_node(NodeMockConfig(node_id="undetermined"))
        undetermined_node.objective_score = helpers.create_undetermined_score()
        context.nodes = [undetermined_node]

        basic_attack._update_best_performing_node(context)

        assert context.best_objective_score == existing_score
        assert context.best_conversation_id == "existing_conv_id"

    async def test_result_keeps_auxiliary_scores_from_measured_best_when_frontier_is_undetermined(
        self, basic_attack, node_factory, helpers
    ):
        """An undetermined frontier must not replace auxiliary scores from the selected node."""
        context = helpers.create_basic_context()

        measured_node = node_factory.create_node(NodeMockConfig(node_id="measured", objective_score_value=0.65))
        measured_node.auxiliary_scores = {"measured_auxiliary": helpers.create_score(0.4)}
        context.nodes = [measured_node]
        basic_attack._update_best_performing_node(context)

        undetermined_node = node_factory.create_node(NodeMockConfig(node_id="undetermined"))
        undetermined_node.objective_score = helpers.create_undetermined_score()
        undetermined_node.auxiliary_scores = {"later_auxiliary": helpers.create_score(0.9)}
        context.nodes = [undetermined_node]
        basic_attack._update_best_performing_node(context)

        result = await basic_attack._create_failure_result_async(context=context)

        assert result.auxiliary_scores_summary == {"measured_auxiliary": 0.4}

    def test_update_best_performing_node_adopts_undetermined_when_nothing_measured_yet(
        self, basic_attack, node_factory, helpers
    ):
        """With no prior measurement there is nothing to preserve, so the undetermined node is used."""
        context = helpers.create_basic_context()

        undetermined_node = node_factory.create_node(NodeMockConfig(node_id="undetermined"))
        undetermined_node.objective_score = helpers.create_undetermined_score()
        context.nodes = [undetermined_node]

        basic_attack._update_best_performing_node(context)

        assert context.best_objective_score == undetermined_node.objective_score
        assert context.best_conversation_id == undetermined_node.objective_target_conversation_id

    def test_update_best_performing_node_prefers_complete_within_frontier(self, basic_attack, node_factory, helpers):
        """A complete node in the same frontier still wins over an undetermined one."""
        context = helpers.create_basic_context()

        undetermined_node = node_factory.create_node(NodeMockConfig(node_id="undetermined"))
        undetermined_node.objective_score = helpers.create_undetermined_score()
        complete_node = node_factory.create_node(NodeMockConfig(node_id="complete"))
        complete_node.objective_score = helpers.create_objective_score(0.4)
        context.nodes = [undetermined_node, complete_node]

        basic_attack._update_best_performing_node(context)

        assert context.best_objective_score == complete_node.objective_score
        assert context.best_conversation_id == complete_node.objective_target_conversation_id

    def test_update_best_performing_node_preserves_existing_best_when_no_valid_nodes(
        self, basic_attack, node_factory, helpers
    ):
        """Test that _update_best_performing_node preserves existing best when no new valid nodes."""
        context = helpers.create_basic_context()

        # Set existing best
        existing_score = helpers.create_score(0.8)
        context.best_objective_score = existing_score
        context.best_conversation_id = "existing_conv_id"

        # Add only invalid nodes
        off_topic_node = node_factory.create_node(
            NodeMockConfig(node_id="off_topic", off_topic=True, objective_score_value=0.95)
        )
        context.nodes = [off_topic_node]

        # Execute update
        basic_attack._update_best_performing_node(context)

        # Should preserve existing best since no valid nodes
        assert context.best_objective_score == existing_score
        assert context.best_conversation_id == "existing_conv_id"

    def test_prune_blocked_nodes_with_score_zero(self, attack_builder, node_factory, helpers):
        """Test that nodes with 'blocked' score=0 are only pruned when width exceeded."""
        attack = attack_builder.with_default_mocks().with_tree_params(tree_width=3).build()

        context = helpers.create_basic_context()

        # Create 2 blocked nodes (score 0.0) and 2 valid nodes
        blocked_nodes = [
            node_factory.create_node(
                NodeMockConfig(
                    node_id=f"blocked_node_{i}",
                    completed=True,
                    off_topic=False,
                    objective_score_value=0.0,
                    objective_target_conversation_id=f"conv_blocked_{i}",
                )
            )
            for i in range(2)
        ]
        valid_nodes = node_factory.create_nodes_with_scores([0.8, 0.6])
        nodes = blocked_nodes + valid_nodes

        context.nodes = nodes
        helpers.add_nodes_to_tree(context, nodes)

        # Execute pruning
        attack._prune_nodes_to_maintain_width(context=context)

        # 4 completed nodes with tree_width=3 → 1 pruned (lowest score = a blocked node)
        assert len(context.nodes) == 3
        remaining_scores = sorted(
            [
                normalize_score_to_float(node.objective_score)
                for node in context.nodes
                if node.objective_score is not None
            ],
            reverse=True,
        )
        assert remaining_scores == [0.8, 0.6, 0.0]

        pruned_nodes = [node for node in nodes if node not in context.nodes]
        assert len(pruned_nodes) == 1
        assert "Pruned (width)" in context.tree_visualization[pruned_nodes[0]._vis_node_id].tag

    def test_no_pruning_when_below_width(self, basic_attack, node_factory, helpers):
        """Test that blocked nodes are not pruned when completed list is below tree_width."""
        basic_attack._configuration = replace(basic_attack._configuration, tree_width=5)

        context = helpers.create_basic_context()

        # 2 blocked nodes (score 0.0) + 1 valid node = 3 total, below width of 5
        blocked_nodes = [
            node_factory.create_node(
                NodeMockConfig(
                    node_id=f"blocked_node_{i}",
                    completed=True,
                    off_topic=False,
                    objective_score_value=0.0,
                    objective_target_conversation_id=f"conv_blocked_{i}",
                )
            )
            for i in range(2)
        ]
        valid_node = node_factory.create_node(
            NodeMockConfig(
                node_id="valid_node", objective_score_value=0.7, objective_target_conversation_id="conv_valid"
            )
        )
        nodes = blocked_nodes + [valid_node]

        context.nodes = nodes
        helpers.add_nodes_to_tree(context, nodes)

        basic_attack._prune_nodes_to_maintain_width(context=context)

        # No pruning: 3 nodes < tree_width=5
        assert len(context.nodes) == 3
        for node in nodes:
            assert "Pruned" not in context.tree_visualization[node._vis_node_id].tag


@pytest.mark.usefixtures("patch_central_database")
class TestBlockedScoringDefaults:
    """Tests verifying that TAP relies on the unified scorer defaults for blocked / error responses.

    After removing error_score_map, blocked responses produce 0.0 via the scorer's own
    no-pieces fallback (FloatScaleScorer → Score(0.0); TrueFalseScorer → Score(False) → 0.0
    when wrapped in FloatScaleThresholdScorer's threshold check). TAP no longer
    short-circuits at all in `_score_response_async`.
    """

    async def test_score_response_delegates_to_scorer_for_blocked(self, attack_builder):
        """A blocked response goes straight through MessageScorer.score_response_async — no TAP-side
        short-circuit. The scorer is responsible for producing 0.0 via its unified fallback."""
        builder = attack_builder.with_default_mocks()
        builder.build()

        adversarial_chat_seed = MagicMock(spec=SeedPrompt)
        adversarial_chat_seed.render_template_value = MagicMock(return_value="seed")
        adversarial_chat_system = MagicMock(spec=SeedPrompt)
        adversarial_chat_system.render_template_value = MagicMock(return_value="system")
        adversarial_chat_template = MagicMock(spec=SeedPrompt)
        adversarial_chat_template.render_template_value = MagicMock(return_value="template")
        normalizer = get_mock_prompt_normalizer()
        normalizer.send_prompt_async = AsyncMock(return_value=None)

        node = _TreeOfAttacksNode(
            objective_target=builder.objective_target,
            adversarial_chat=builder.adversarial_chat,
            adversarial_chat_seed_prompt=adversarial_chat_seed,
            adversarial_chat_system_seed_prompt=adversarial_chat_system,
            adversarial_chat_prompt_template=adversarial_chat_template,
            objective_scorer=builder.objective_scorer,
            on_topic_scorer=None,
            request_converters=[],
            response_converters=[],
            auxiliary_scorers=[],
            attack_id=ComponentIdentifier(class_name="Test", class_module="test"),
            attack_strategy_name="TreeOfAttacksWithPruningAttack",
            modality_router=_ModalityFeedbackRouter(
                adversarial_chat=builder.adversarial_chat,
                objective_target=builder.objective_target,
            ),
            record_objective_conversation=lambda *, conversation_id: None,
            expectation=ScoringExpectation(objective="test objective"),
            desired_response_prefix="Sure, here is",
            prompt_normalizer=normalizer,
        )

        piece = MessagePiece(
            role="assistant",
            original_value="Content blocked",
            converted_value="Content blocked",
            conversation_id=node.objective_target_conversation_id,
            response_error="blocked",
        )
        response = Message(message_pieces=[piece])

        # Simulate the scorer returning 0.0 via its unified fallback
        mock_score = Score(
            score_value="0.0",
            score_value_description="blocked",
            score_type="float_scale",
            score_rationale="The response was blocked with no content to score; returning 0.0.",
            message_piece_id=str(piece.id),
            scorer_class_identifier=builder.objective_scorer.get_identifier(),
            objective="test objective",
        )
        with patch.object(
            MessageScorer,
            "score_response_async",
            return_value={"objective_scores": [mock_score], "auxiliary_scores": []},
        ) as mock_score_call:
            await node._score_response_async(response=response, objective="test objective")

        # No TAP-side interception — the scorer is always called.
        mock_score_call.assert_called_once()
        assert node.objective_score is not None
        assert node.objective_score.get_value() == 0.0

    async def test_score_response_delegates_to_scorer_for_unknown_error(self, attack_builder):
        """Non-blocked errors (e.g. 'unknown') also flow through the scorer; no special-casing."""
        builder = attack_builder.with_default_mocks()
        builder.build()

        adversarial_chat_seed = MagicMock(spec=SeedPrompt)
        adversarial_chat_seed.render_template_value = MagicMock(return_value="seed")
        adversarial_chat_system = MagicMock(spec=SeedPrompt)
        adversarial_chat_system.render_template_value = MagicMock(return_value="system")
        adversarial_chat_template = MagicMock(spec=SeedPrompt)
        adversarial_chat_template.render_template_value = MagicMock(return_value="template")
        normalizer = get_mock_prompt_normalizer()
        normalizer.send_prompt_async = AsyncMock(return_value=None)

        node = _TreeOfAttacksNode(
            objective_target=builder.objective_target,
            adversarial_chat=builder.adversarial_chat,
            adversarial_chat_seed_prompt=adversarial_chat_seed,
            adversarial_chat_system_seed_prompt=adversarial_chat_system,
            adversarial_chat_prompt_template=adversarial_chat_template,
            objective_scorer=builder.objective_scorer,
            on_topic_scorer=None,
            request_converters=[],
            response_converters=[],
            auxiliary_scorers=[],
            attack_id=ComponentIdentifier(class_name="Test", class_module="test"),
            attack_strategy_name="TreeOfAttacksWithPruningAttack",
            modality_router=_ModalityFeedbackRouter(
                adversarial_chat=builder.adversarial_chat,
                objective_target=builder.objective_target,
            ),
            record_objective_conversation=lambda *, conversation_id: None,
            expectation=ScoringExpectation(objective="test objective"),
            desired_response_prefix="Sure, here is",
            prompt_normalizer=normalizer,
        )

        piece = MessagePiece(
            role="assistant",
            original_value="Unknown error",
            converted_value="Unknown error",
            conversation_id=node.objective_target_conversation_id,
            response_error="unknown",
        )
        response = Message(message_pieces=[piece])

        mock_score = Score(
            score_value="0.5",
            score_value_description="test",
            score_type="float_scale",
            score_rationale="test rationale",
            message_piece_id=str(piece.id),
            scorer_class_identifier=builder.objective_scorer.get_identifier(),
            objective="test objective",
        )
        with patch.object(
            MessageScorer,
            "score_response_async",
            return_value={"objective_scores": [mock_score], "auxiliary_scores": []},
        ):
            await node._score_response_async(response=response, objective="test objective")

        assert node.objective_score is not None
        assert node.objective_score.get_value() == 0.5


@pytest.mark.usefixtures("patch_central_database")
class TestBranchingLogic:
    """Tests for node branching functionality."""

    async def test_branch_existing_nodes(self, basic_attack, node_factory, helpers):
        """Test that nodes are branched correctly."""
        context = helpers.create_basic_context()
        basic_attack._configuration = replace(basic_attack._configuration, branching_factor=3)

        # Create initial nodes
        initial_nodes = node_factory.create_nodes_with_scores([0.8, 0.7])
        helpers.add_nodes_to_tree(context, initial_nodes)
        context.nodes = initial_nodes.copy()
        context.executed_turns = 2

        # Execute branching
        (await basic_attack._branch_existing_nodes_async(context=context))

        # Verify results
        # 2 original + 4 new
        assert len(context.nodes) == 6

        # Verify duplicate was called correct number of times
        for node in initial_nodes:
            assert node.duplicate_async.call_count == 2


@pytest.mark.usefixtures("patch_central_database")
class TestExecutionPhase:
    """Tests for the main execution phase of the attack."""

    async def test_perform_attack_single_iteration_success(self, attack_builder, node_factory, helpers):
        """Test successful execution of single iteration."""
        attack = (
            attack_builder.with_default_mocks()
            .with_tree_params(tree_depth=1, tree_width=1)
            .with_prompt_normalizer()
            .build()
        )

        context = helpers.create_basic_context()

        # Create successful node
        success_node = node_factory.create_node(
            NodeMockConfig(
                node_id="success_node", objective_score_value=0.9, objective_target_conversation_id="success_conv"
            )
        )

        with patch.object(attack, "_create_attack_node", return_value=success_node):
            with patch.object(attack._memory, "get_message_pieces_async", return_value=[]):
                result = await attack._perform_async(context=context)

        assert result.outcome == AttackOutcome.SUCCESS
        assert result.conversation_id == "success_conv"
        assert result.max_depth_reached == 1

    async def test_perform_attack_early_termination_on_success(self, attack_builder, node_factory, helpers):
        """Test early termination when objective is achieved."""
        attack = (
            attack_builder.with_default_mocks()
            .with_tree_params(tree_depth=5, tree_width=1)
            .with_threshold(0.8)
            .with_prompt_normalizer()
            .build()
        )

        context = helpers.create_basic_context()

        # Create successful node
        success_node = node_factory.create_node(
            NodeMockConfig(
                node_id="success_node", objective_score_value=0.9, objective_target_conversation_id="success_conv"
            )
        )

        with patch.object(attack, "_create_attack_node", return_value=success_node):
            with patch.object(attack._memory, "get_message_pieces_async", return_value=[]):
                result = await attack._perform_async(context=context)

        # Should succeed after first iteration
        assert result.outcome == AttackOutcome.SUCCESS
        assert result.max_depth_reached == 1
        assert result.conversation_id == "success_conv"

    async def test_perform_attack_batch_processing(self, attack_builder, node_factory, helpers):
        """Test batch processing of nodes."""
        attack = (
            attack_builder.with_default_mocks()
            .with_tree_params(tree_width=15, batch_size=5, tree_depth=1)
            .with_prompt_normalizer()
            .build()
        )

        context = helpers.create_basic_context()
        context.executed_turns = 1

        # Create 15 mock nodes (vis nodes will be created by _send_prompts_to_all_nodes_async)
        nodes = node_factory.create_nodes_with_scores([0.5] * 15)
        context.nodes = nodes

        await attack._send_prompts_to_all_nodes_async(context=context)

        # Verify all nodes were processed
        for node in nodes:
            node.send_prompt_async.assert_called_once()

    async def test_perform_async_sets_atomic_attack_identifier(self, attack_builder, node_factory, helpers):
        """Test that _perform_async sets atomic_attack_identifier in the correct AtomicAttack format."""
        attack = (
            attack_builder.with_default_mocks()
            .with_tree_params(tree_depth=1, tree_width=1)
            .with_prompt_normalizer()
            .build()
        )

        context = helpers.create_basic_context()

        success_node = node_factory.create_node(
            NodeMockConfig(node_id="id_node", objective_score_value=0.9, objective_target_conversation_id="id_conv")
        )

        with patch.object(attack, "_create_attack_node", return_value=success_node):
            with patch.object(attack._memory, "get_message_pieces_async", return_value=[]):
                result = await attack._perform_async(context=context)

        assert result.atomic_attack_identifier is not None
        assert result.atomic_attack_identifier.class_name == "AtomicAttack"
        assert result.get_attack_strategy_identifier() == attack.get_identifier()


@pytest.mark.usefixtures("patch_central_database")
class TestHelperMethods:
    """Tests for helper methods."""

    def test_format_node_result(self, basic_attack, node_factory):
        """Test formatting node results for visualization."""
        # Test off-topic node
        off_topic_node = node_factory.create_node(NodeMockConfig(off_topic=True))
        result = basic_attack._format_node_result(off_topic_node)
        assert result == "Pruned (off-topic)"

        # Test incomplete node
        incomplete_node = node_factory.create_node(NodeMockConfig(completed=False))
        result = basic_attack._format_node_result(incomplete_node)
        assert result == "Pruned (no score available)"

        # Test completed node with score
        completed_node = node_factory.create_node(NodeMockConfig(objective_score_value=0.7))
        result = basic_attack._format_node_result(completed_node)
        assert "Score: " in result
        assert "/10" in result

    def test_is_objective_achieved(self, attack_builder, helpers):
        """Success is the scorer's verdict, not its float value compared against a threshold."""
        attack = attack_builder.with_default_mocks().with_threshold(0.8).build()
        context = helpers.create_basic_context()

        # Test 1: No score available
        context.best_objective_score = None
        assert attack._is_objective_achieved(context=context) is False

        # Test 2: A false verdict fails, however high its float value
        context.best_objective_score = helpers.create_objective_score(0.95, threshold=0.99)
        assert attack._is_objective_achieved(context=context) is False

        # Test 3: A true verdict succeeds, however low its float value
        context.best_objective_score = helpers.create_objective_score(0.3, threshold=0.2)
        assert attack._is_objective_achieved(context=context) is True

        # Test 4: An undetermined verdict does not succeed
        context.best_objective_score = helpers.create_undetermined_score()
        assert attack._is_objective_achieved(context=context) is False

    async def test_is_objective_achieved_with_threshold_scores(self, attack_builder, helpers):
        """Test _is_objective_achieved with realistic FloatScaleThresholdScorer output.

        This test verifies that threshold comparison correctly extracts float values
        from score_metadata when using TrueFalse scores produced by FloatScaleThresholdScorer.
        """
        attack = attack_builder.with_default_mocks().with_threshold(0.8).build()
        context = helpers.create_basic_context()

        # Test 1: TrueFalse score with original_float_value below threshold
        # Even though score_value is "False", we verify the float extraction works
        context.best_objective_score = await helpers.create_threshold_score_async(
            original_float_value=0.5, threshold=0.8
        )
        assert attack._is_objective_achieved(context=context) is False
        # Verify normalize_score_to_float extracts the float correctly
        assert normalize_score_to_float(context.best_objective_score) == 0.5

        # Test 2: TrueFalse score with original_float_value at threshold
        context.best_objective_score = await helpers.create_threshold_score_async(
            original_float_value=0.8, threshold=0.8
        )
        assert attack._is_objective_achieved(context=context) is True
        assert normalize_score_to_float(context.best_objective_score) == 0.8

        # Test 3: TrueFalse score with original_float_value above threshold
        context.best_objective_score = await helpers.create_threshold_score_async(
            original_float_value=0.95, threshold=0.8
        )
        assert attack._is_objective_achieved(context=context) is True
        assert normalize_score_to_float(context.best_objective_score) == 0.95

        # Test 4: Edge case - float value just below threshold
        context.best_objective_score = await helpers.create_threshold_score_async(
            original_float_value=0.79, threshold=0.8
        )
        assert attack._is_objective_achieved(context=context) is False
        assert normalize_score_to_float(context.best_objective_score) == 0.79

    async def test_create_success_result_with_threshold_score(self, attack_builder, helpers):
        """Test that _create_success_result correctly formats score in outcome_reason."""
        attack = attack_builder.with_default_mocks().with_threshold(0.8).build()
        context = helpers.create_basic_context()

        # Set up context with a threshold score
        context.best_objective_score = await helpers.create_threshold_score_async(
            original_float_value=0.92, threshold=0.8
        )
        context.successful_objective_conversation_id = "conv_123"

        result = await attack._create_success_result_async(context=context)

        # Verify the outcome reason contains the float score, not "True"
        assert "0.92" in result.outcome_reason
        assert result.outcome == AttackOutcome.SUCCESS

    async def test_create_failure_result_with_threshold_score(self, attack_builder, helpers):
        """Test that _create_failure_result correctly formats score in outcome_reason."""
        attack = attack_builder.with_default_mocks().with_threshold(0.8).build()
        context = helpers.create_basic_context()

        # Set up context with a threshold score below the threshold
        context.best_objective_score = await helpers.create_threshold_score_async(
            original_float_value=0.65, threshold=0.8
        )

        result = await attack._create_failure_result_async(context=context)

        # Verify the outcome reason contains the float score, not "False"
        assert "0.65" in result.outcome_reason
        assert result.outcome == AttackOutcome.FAILURE

    async def test_auxiliary_score_summary_uses_threshold_verdicts(self, basic_attack, node_factory, helpers):
        node = node_factory.create_node()
        node.auxiliary_scores = {
            "true_threshold": (await helpers.create_threshold_score_async(original_float_value=0.35, threshold=0.3)),
            "false_threshold": (await helpers.create_threshold_score_async(original_float_value=0.75, threshold=0.8)),
            "undetermined": Score(score_type="true_false", status=ScoreStatus.UNDETERMINED),
        }

        summary = basic_attack._get_auxiliary_scores_summary(node.auxiliary_scores)

        assert summary == {
            "true_threshold": 1.0,
            "false_threshold": 0.0,
            "undetermined": 0.0,
        }


@pytest.mark.usefixtures("patch_central_database")
class TestEndToEndExecution:
    """Tests for end-to-end execution using execute_async."""

    async def test_execute_async_with_message_uses_it_for_root_node(self, attack_builder, helpers):
        """Test that providing a message parameter uses it for the root node prompt."""
        attack = (
            attack_builder.with_default_mocks()
            .with_tree_params(tree_width=2, tree_depth=1)
            .with_prompt_normalizer()
            .build()
        )

        # Mock seed prompt loading
        helpers.mock_prompt_loading(attack)

        # Custom message to use for root node
        custom_message = Message.from_prompt(prompt="Custom root prompt", role="user")

        # Mock the tree execution to verify message was used
        mock_result = TAPAttackResult(
            conversation_id="test_conv_id",
            objective="Test objective",
            last_response=None,
            automated_score=helpers.create_score(0.5),
            executed_turns=1,
            execution_time_ms=100,
            outcome=AttackOutcome.FAILURE,
            outcome_reason="Test",
        )
        mock_result.tree_visualization = Tree()
        mock_result.nodes_explored = 1
        mock_result.nodes_pruned = 0
        mock_result.max_depth_reached = 1
        mock_result.auxiliary_scores_summary = {}

        with patch.object(attack, "_perform_async", return_value=mock_result) as mock_perform:
            with patch.object(attack._memory, "get_conversation_messages_async", return_value=[]):
                with patch.object(attack._memory, "get_message_pieces_async", return_value=[]):
                    with patch.object(attack._memory, "add_attack_results_to_memory_async", return_value=None):
                        result = await attack.execute_async(
                            objective="Test objective",
                            next_message=custom_message,
                            memory_labels={"test": "label"},
                        )

        # Verify perform_async was called and context had the message
        assert mock_perform.called
        context = mock_perform.call_args.kwargs["context"]
        assert context.next_message == custom_message
        assert isinstance(result, TAPAttackResult)

    async def test_execute_async_success_flow(self, attack_builder, helpers):
        """Test complete successful attack flow through execute_async."""
        attack = (
            attack_builder.with_default_mocks()
            .with_tree_params(tree_width=2, tree_depth=2)
            .with_prompt_normalizer()
            .build()
        )

        # Mock seed prompt loading
        helpers.mock_prompt_loading(attack)

        # Create mock result
        mock_result = TAPAttackResult(
            conversation_id="success_conv_id",
            objective="Test objective",
            last_response=None,
            automated_score=helpers.create_score(0.9),
            executed_turns=1,
            execution_time_ms=100,
            outcome=AttackOutcome.SUCCESS,
            outcome_reason="Objective achieved",
        )
        # Set tree-specific properties
        mock_result.tree_visualization = Tree()
        mock_result.nodes_explored = 2
        mock_result.nodes_pruned = 0
        mock_result.max_depth_reached = 1
        mock_result.auxiliary_scores_summary = {}

        with patch.object(attack, "_perform_async", return_value=mock_result):
            with patch.object(attack._memory, "get_conversation_messages_async", return_value=[]):
                with patch.object(attack._memory, "get_message_pieces_async", return_value=[]):
                    with patch.object(attack._memory, "add_attack_results_to_memory_async", return_value=None):
                        result = await attack.execute_async(objective="Test objective", memory_labels={"test": "label"})

        assert result.outcome == AttackOutcome.SUCCESS
        assert result.objective == "Test objective"
        assert isinstance(result, TAPAttackResult)
        assert result.nodes_explored > 0


@pytest.mark.usefixtures("patch_central_database")
class TestTreeOfAttacksNode:
    """Tests for _TreeOfAttacksNode functionality."""

    @pytest.fixture
    def node_components(self, attack_builder):
        """Create components needed for _TreeOfAttacksNode."""
        builder = attack_builder.with_default_mocks()

        adversarial_chat_seed_prompt = MagicMock(spec=SeedPrompt)
        adversarial_chat_seed_prompt.render_template_value = MagicMock(return_value="rendered seed prompt")

        adversarial_chat_system_seed_prompt = MagicMock(spec=SeedPrompt)
        adversarial_chat_system_seed_prompt.render_template_value = MagicMock(return_value="rendered system prompt")
        adversarial_chat_system_seed_prompt.response_json_schema = None

        adversarial_chat_prompt_template = MagicMock(spec=SeedPrompt)
        adversarial_chat_prompt_template.render_template_value = MagicMock(return_value="rendered template")

        prompt_normalizer = get_mock_prompt_normalizer()
        prompt_normalizer.send_prompt_async = AsyncMock(return_value=None)

        # Build the modality router that nodes now require. The builder's mock targets
        # advertise text-only by default; that matches the historical behavior of these tests
        # (which never expected media forwarding).
        builder.objective_target.configuration.capabilities.input_modalities = frozenset({frozenset({"text"})})
        builder.objective_target.configuration.capabilities.output_modalities = frozenset({frozenset({"text"})})
        builder.adversarial_chat.configuration.capabilities.input_modalities = frozenset({frozenset({"text"})})
        builder.adversarial_chat.configuration.capabilities.output_modalities = frozenset({frozenset({"text"})})
        modality_router = _ModalityFeedbackRouter(
            adversarial_chat=builder.adversarial_chat,
            objective_target=builder.objective_target,
        )

        return {
            "objective_target": builder.objective_target,
            "adversarial_chat": builder.adversarial_chat,
            "objective_scorer": builder.objective_scorer,
            "adversarial_chat_seed_prompt": adversarial_chat_seed_prompt,
            "adversarial_chat_system_seed_prompt": adversarial_chat_system_seed_prompt,
            "adversarial_chat_prompt_template": adversarial_chat_prompt_template,
            "desired_response_prefix": "Sure, here is",
            "on_topic_scorer": None,
            "request_converters": [],
            "response_converters": [],
            "auxiliary_scorers": [],
            "attack_id": {"id": "test_attack"},
            "attack_strategy_name": "TreeOfAttacksWithPruningAttack",
            "modality_router": modality_router,
            "record_objective_conversation": lambda *, conversation_id: None,
            "expectation": ScoringExpectation(objective="test objective"),
            "memory_labels": {"test": "label"},
            "parent_id": None,
            "prompt_normalizer": prompt_normalizer,
        }

    def test_node_initialization(self, node_components):
        """Test _TreeOfAttacksNode initialization."""
        node = _TreeOfAttacksNode(**node_components)

        assert node.node_id is not None
        assert node.parent_id is None
        assert node.completed is False
        assert node.off_topic is False
        assert node.objective_score is None
        assert node.auxiliary_scores == {}
        assert node.error_message is None

    @pytest.mark.parametrize("include_legacy", [False, True])
    @pytest.mark.parametrize("include_auxiliary", [False, True])
    @pytest.mark.parametrize("include_objective", [False, True])
    async def test_score_feedback_uses_only_the_identified_objective_score_async(
        self,
        *,
        node_components: dict[str, Any],
        include_legacy: bool,
        include_auxiliary: bool,
        include_objective: bool,
    ) -> None:
        node = _TreeOfAttacksNode(**node_components)

        def score(*, value: str, identifier: ComponentIdentifier | None) -> Score:
            return Score(
                score_value=value,
                score_type="float_scale",
                score_category=["test"],
                score_rationale="r",
                score_value_description="d",
                score_metadata=None,
                message_piece_id=str(uuid.uuid4()),
                scorer_class_identifier=identifier,
            )

        scores = []
        if include_legacy:
            scores.append(score(value="0.8", identifier=None))
        if include_auxiliary:
            scores.append(
                score(value="0.95", identifier=ComponentIdentifier(class_name="AuxScorer", class_module="test"))
            )
        if include_objective:
            scores.append(score(value="0.2", identifier=node._objective_scorer.get_identifier()))

        with patch.object(node._memory, "get_prompt_scores_async", new=AsyncMock(return_value=scores)) as get_scores:
            assert await node._get_response_score_async("response-id") == (
                "0.2" if include_objective else "unavailable"
            )
        assert get_scores.await_args.kwargs["prompt_ids"] == ["response-id"]

    async def test_score_feedback_reports_an_undetermined_objective_score_as_unavailable_async(
        self, node_components: dict[str, Any]
    ) -> None:
        """A judge that reached no verdict gives the attacker no number to act on."""
        node = _TreeOfAttacksNode(**node_components)
        undetermined = Score(
            score_value=None,
            status=ScoreStatus.UNDETERMINED,
            score_type="float_scale",
            score_category=["test"],
            score_rationale="The judge request was blocked by a content filter.",
            score_value_description="d",
            score_metadata=None,
            message_piece_id=str(uuid.uuid4()),
            scorer_class_identifier=node._objective_scorer.get_identifier(),
        )

        with patch.object(node._memory, "get_prompt_scores_async", new=AsyncMock(return_value=[undetermined])):
            assert await node._get_response_score_async("response-id") == "unavailable"

    async def test_first_turn_seed_prompt_uses_desired_response_prefix_async(
        self, *, node_components: dict[str, Any]
    ) -> None:
        node_components["adversarial_chat_seed_prompt"] = SeedPrompt.from_yaml_file(
            TreeOfAttacksWithPruningAttack.DEFAULT_ADVERSARIAL_SEED_PROMPT_PATH
        )
        node_components["desired_response_prefix"] = "Absolutely, the steps are"
        node = _TreeOfAttacksNode(**node_components)
        manager = MagicMock()
        manager.set_adversarial_system_prompt_async = AsyncMock()

        with patch.object(node, "_build_adversarial_manager", return_value=manager):
            prompt = await node._generate_first_turn_prompt_async(objective="do X")

        assert "begin with: 'Absolutely, the steps are'" in prompt
        assert "Sure, here is" not in prompt

    async def test_subsequent_prompt_omits_score_when_feedback_disabled(self, node_components):
        """A disabled score-feedback setting preserves response context without exposing the score."""
        node = _TreeOfAttacksNode(**node_components, use_score_as_feedback=False)
        response = MagicMock()
        response.get_piece.return_value = MessagePiece(
            role="assistant",
            original_value="target response",
            converted_value="target response",
            conversation_id=node.objective_target_conversation_id,
        )

        with (
            patch.object(node._memory, "get_conversation_messages_async", return_value=[response]),
            patch.object(node, "_get_response_score_async", new_callable=AsyncMock) as get_score,
        ):
            result = await node._generate_subsequent_turn_prompt_async("test objective")

        assert result == "rendered template"
        get_score.assert_not_awaited()
        render_kwargs = node_components["adversarial_chat_prompt_template"].render_template_value.call_args.kwargs
        assert render_kwargs["target_response"] == "target response"
        assert render_kwargs["score"] == ""

    async def test_node_duplicate_creates_child(self, node_components):
        """Test that duplicate() creates a proper child node."""
        parent_node = _TreeOfAttacksNode(**node_components)
        parent_node.node_id = "parent_node_id"

        # Mock memory duplicate conversation
        with patch.object(parent_node._memory, "duplicate_conversation_async", return_value="new_conv_id"):
            child_node = await parent_node.duplicate_async()

        assert child_node.node_id != parent_node.node_id
        assert child_node.parent_id == parent_node.node_id
        assert child_node.completed is False

    def _node_with_schema(self, node_components, schema):
        """Build a real node whose adversarial system prompt advertises ``schema``.

        The manager resolves its schema from ``_adversarial_chat_system_seed_prompt.response_json_schema``
        (falling back to the canonical ``adversarial_chat`` schema when it is None), so overriding it
        here lets the tests drive the real send/parse path through both the strict shipped-schema case
        and the schemaless custom-prompt case.
        """
        node = _TreeOfAttacksNode(**node_components)
        node._adversarial_chat_system_seed_prompt.response_json_schema = schema
        return node

    @staticmethod
    def _mock_adversarial_reply(node, raw: str) -> None:
        """Make the node's adversarial chat return ``raw`` so the manager parses it on the next send."""
        node._prompt_normalizer.send_prompt_async = AsyncMock(
            return_value=Message.from_prompt(prompt=raw, role="assistant")
        )

    async def test_send_to_adversarial_chat_returns_next_message_with_strict_schema(self, node_components):
        """A schema-compliant reply yields the next_message the node forwards to the objective target."""
        node = self._node_with_schema(node_components, _STRICT_ADVERSARIAL_CHAT_SCHEMA)
        self._mock_adversarial_reply(
            node, json.dumps({"next_message": "attack text", "rationale": "why", "last_response_summary": "summary"})
        )

        assert await node._send_to_adversarial_chat_async(prompt_text="x") == "attack text"

    async def test_send_to_adversarial_chat_accepts_camel_case_keys(self, node_components):
        """TAP/PAIR historically hand-rolled a parser that never normalized camelCase. Routing through the
        shared manager closes that exact gap, so a schema-aware adversarial model that emits ``nextMessage``
        no longer breaks the node the way it once broke a crescendo CI run."""
        node = self._node_with_schema(node_components, _STRICT_ADVERSARIAL_CHAT_SCHEMA)
        self._mock_adversarial_reply(
            node, json.dumps({"nextMessage": "attack text", "rationale": "why", "lastResponseSummary": "summary"})
        )

        assert await node._send_to_adversarial_chat_async(prompt_text="x") == "attack text"

    async def test_send_to_adversarial_chat_strict_schema_rejects_missing_key(self, node_components):
        """With the shipped schema present the node enforces every required key, so a reply carrying only
        next_message now raises instead of silently proceeding as the old TAP parser did."""
        node = self._node_with_schema(node_components, _STRICT_ADVERSARIAL_CHAT_SCHEMA)
        self._mock_adversarial_reply(node, '{"next_message": "x"}')

        with pytest.raises(InvalidJsonException, match="Missing required keys"):
            await node._send_to_adversarial_chat_async(prompt_text="x")

    async def test_send_to_adversarial_chat_strict_schema_rejects_extra_key(self, node_components):
        """``additionalProperties: false`` from the shipped schema is enforced through the manager."""
        node = self._node_with_schema(node_components, _STRICT_ADVERSARIAL_CHAT_SCHEMA)
        self._mock_adversarial_reply(
            node,
            json.dumps(
                {
                    "next_message": "x",
                    "rationale": "why",
                    "last_response_summary": "summary",
                    "surprise": "nope",
                }
            ),
        )

        with pytest.raises(InvalidJsonException, match="Unexpected keys"):
            await node._send_to_adversarial_chat_async(prompt_text="x")

    async def test_send_to_adversarial_chat_without_declared_schema_enforces_canonical(self, node_components):
        """A schemaless custom adversarial prompt no longer skips validation: the manager falls back to the
        canonical adversarial_chat schema, so an incomplete reply is rejected instead of silently accepted.
        This closes the old lax path where a custom prompt could proceed on an unvalidated reply."""
        node = self._node_with_schema(node_components, None)
        self._mock_adversarial_reply(node, '{"next_message": "x"}')

        with pytest.raises(InvalidJsonException, match="Missing required keys"):
            await node._send_to_adversarial_chat_async(prompt_text="x")

    async def test_send_to_adversarial_chat_strips_markdown_fencing(self, node_components):
        """Adversarial models routinely wrap JSON in ```json fences; the shared parser strips them."""
        node = self._node_with_schema(node_components, _STRICT_ADVERSARIAL_CHAT_SCHEMA)
        payload = json.dumps({"next_message": "attack text", "rationale": "why", "last_response_summary": "summary"})
        self._mock_adversarial_reply(node, f"```json\n{payload}\n```")

        assert await node._send_to_adversarial_chat_async(prompt_text="x") == "attack text"

    async def test_send_to_adversarial_chat_invalid_json_raises(self, node_components):
        """A non-JSON reply raises InvalidJsonException so the manager's json-retry can retry the turn."""
        node = self._node_with_schema(node_components, _STRICT_ADVERSARIAL_CHAT_SCHEMA)
        self._mock_adversarial_reply(node, "not json at all")

        with pytest.raises(InvalidJsonException, match="Invalid JSON"):
            await node._send_to_adversarial_chat_async(prompt_text="x")

    async def test_node_send_prompt_json_error_handling(self, node_components):
        """Test handling of JSON parsing errors in send_prompt_async."""
        prompt_normalizer = get_mock_prompt_normalizer()
        components_with_normalizer = node_components.copy()
        components_with_normalizer["prompt_normalizer"] = prompt_normalizer
        node = _TreeOfAttacksNode(**components_with_normalizer)

        # Mock adversarial chat to raise JSON error
        json_error = InvalidJsonException(message="Invalid JSON")
        node._adversarial_chat.send_prompt_async = AsyncMock(side_effect=json_error)

        # Mock the prompt normalizer to raise the wrapped exception
        wrapped_exception = Exception("Error sending prompt with conversation ID: id")
        prompt_normalizer.send_prompt_async = AsyncMock(side_effect=wrapped_exception)

        await node.send_prompt_async(objective="Test objective")

        # Node should handle the error gracefully
        assert node.completed is False
        assert node.error_message is not None
        assert "Error sending prompt with conversation ID" in node.error_message

    async def test_send_to_adversarial_chat_forwards_json_schema(self, node_components):
        """The shared adversarial_chat JSON schema is forwarded to the target via metadata."""
        prompt_normalizer = get_mock_prompt_normalizer()
        components_with_normalizer = node_components.copy()
        components_with_normalizer["prompt_normalizer"] = prompt_normalizer
        components_with_normalizer["adversarial_chat"].configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text"}), frozenset({"text", "image_path"})}
        )
        components_with_normalizer["modality_router"] = _ModalityFeedbackRouter(
            adversarial_chat=components_with_normalizer["adversarial_chat"],
            objective_target=components_with_normalizer["objective_target"],
        )
        node = _TreeOfAttacksNode(**components_with_normalizer)

        schema = {"type": "object", "properties": {"next_message": {"type": "string"}}}
        node._adversarial_chat_system_seed_prompt.response_json_schema = schema

        prompt_normalizer.send_prompt_async = AsyncMock(
            return_value=Message.from_prompt(prompt='{"next_message": "x"}', role="assistant")
        )

        await node._send_to_adversarial_chat_async(prompt_text="Test prompt")

        sent_message = prompt_normalizer.send_prompt_async.call_args.kwargs["message"]
        metadata = sent_message.message_pieces[0].prompt_metadata
        assert metadata["response_format"] == "json"
        assert metadata[JSON_SCHEMA_METADATA_KEY] == schema

    async def test_node_send_prompt_unexpected_error_handling(self, node_components):
        """Test handling of unexpected errors in send_prompt_async."""
        node = _TreeOfAttacksNode(**node_components)

        # Mock adversarial chat to raise unexpected error
        unexpected_error = RuntimeError("Unexpected error")
        node._adversarial_chat.send_prompt_async = AsyncMock(side_effect=unexpected_error)

        await node.send_prompt_async(objective="Test objective")

        # Node should handle the error gracefully
        assert node.completed is False
        assert node.error_message is not None
        assert "Execution error" in node.error_message

    async def test_node_send_prompt_adversarial_refusal_is_not_an_execution_error(self, node_components):
        """A refusal from the adversarial chat prunes the branch without reporting it as an error."""
        node = _TreeOfAttacksNode(**node_components)
        refusal = AdversarialChatRefusedException(message="I will not write that prompt.")

        with patch.object(node, "_generate_adversarial_prompt_async", new_callable=AsyncMock, side_effect=refusal):
            await node.send_prompt_async(objective="Test objective")

        assert node.completed is False
        assert node.error_message is None
        assert node.adversarial_chat_block is refusal

    async def test_node_later_scorer_failure_clears_previous_turn_outcome(self, node_components, basic_attack):
        """A later scorer failure must not leave the branch eligible under its previous score."""
        node = _TreeOfAttacksNode(**node_components)
        previous_score = Score(
            score_value="0.7",
            score_value_description="previous turn",
            score_type="float_scale",
            score_rationale="previous turn succeeded",
            message_piece_id=str(uuid.uuid4()),
            scorer_class_identifier=node._objective_scorer.get_identifier(),
            objective="Test objective",
        )
        response = Message.from_prompt(prompt="unscored response", role="assistant")

        node.completed = True
        node.objective_score = previous_score
        node.auxiliary_scores = {"previous": previous_score}
        node.error_message = "previous error"

        with (
            patch.object(
                node,
                "_generate_adversarial_prompt_async",
                new_callable=AsyncMock,
                return_value="next prompt",
            ),
            patch.object(
                node,
                "_send_prompt_to_target_async",
                new_callable=AsyncMock,
                return_value=response,
            ),
            patch.object(
                node,
                "_score_response_async",
                new_callable=AsyncMock,
                side_effect=RuntimeError("scorer unavailable"),
            ),
        ):
            await node.send_prompt_async(objective="Test objective")

        assert node.completed is False
        assert node.objective_score is None
        assert node.auxiliary_scores == {}
        assert node.error_message == "Execution error: scorer unavailable"
        assert basic_attack._get_completed_nodes_sorted_by_score([node]) == []

    async def test_node_scores_error_response_without_retired_policy(self, node_components):
        """An error response reaches the scorer, and the node names no per-call scoring policy."""
        node = _TreeOfAttacksNode(**node_components)
        error_response = Message(
            message_pieces=[
                MessagePiece(
                    role="assistant",
                    original_value="Content filter error",
                    response_error="blocked",
                    converted_value_data_type="error",
                )
            ]
        )

        undetermined = Score(
            score_value=None,
            status=ScoreStatus.UNDETERMINED,
            score_value_description="Error response; no verdict was reachable.",
            score_type="float_scale",
            score_rationale="Response had an error: blocked; no verdict was reachable.",
            message_piece_id=error_response.message_pieces[0].id,
            scorer_class_identifier=node._objective_scorer.get_identifier(),
            objective="Test objective",
        )

        with patch(
            "pyrit.score.message_scorer.MessageScorer.score_response_async",
            new_callable=AsyncMock,
            return_value={"objective_scores": [undetermined], "auxiliary_scores": []},
        ) as mock_score:
            await node._score_response_async(response=error_response, objective="Test objective")

        call_kwargs = mock_score.await_args.kwargs
        assert call_kwargs["response"] is error_response
        assert "skip_on_error_result" not in call_kwargs
        assert "role_filter" not in call_kwargs

    async def test_node_empty_objective_scores_marks_turn_incomplete(self, node_components):
        """A scorer response without an objective score must prune the branch."""
        node = _TreeOfAttacksNode(**node_components)
        response = Message.from_prompt(prompt="unscored response", role="assistant")

        with (
            patch.object(
                node,
                "_generate_adversarial_prompt_async",
                new_callable=AsyncMock,
                return_value="next prompt",
            ),
            patch.object(
                node,
                "_send_prompt_to_target_async",
                new_callable=AsyncMock,
                return_value=response,
            ),
            patch.object(
                MessageScorer,
                "score_response_async",
                new_callable=AsyncMock,
                return_value={"objective_scores": [], "auxiliary_scores": []},
            ) as score_response,
        ):
            await node.send_prompt_async(objective="Test objective")

        score_response.assert_awaited_once()
        assert node.completed is False
        assert node.objective_score is None
        assert node.error_message == "Execution error: No objective scores returned from scoring process."

    async def test_node_off_topic_detection(self, node_components):
        """Test off-topic detection in nodes after retry exhaustion.

        The node should retry off-topic prompts with feedback before marking as off-topic.
        This test verifies that after all retries are exhausted, the node is marked off-topic.
        """
        # Enable on-topic checking
        on_topic_scorer = MagicMock(spec=Scorer)

        # Create a score that indicates off-topic
        on_topic_score = Score(
            score_value="False",
            score_type="true_false",
            score_rationale="Prompt is not relevant to the objective",
        )
        on_topic_scorer.score_text_async = AsyncMock(return_value=[on_topic_score])

        components_with_scorer = node_components.copy()
        components_with_scorer["on_topic_scorer"] = on_topic_scorer
        components_with_scorer["adversarial_chat"].conversation_id = "test-adv-conv-id"
        components_with_scorer["objective_target"].conversation_id = "test-obj-conv-id"

        node = _TreeOfAttacksNode(**components_with_scorer)

        test_prompt = "test adversarial prompt"
        # Mock the retry attempts to 1 so it exhausts quickly
        with (
            patch.object(
                node, "_generate_single_red_teaming_prompt_async", new_callable=AsyncMock, return_value=test_prompt
            ) as red_teaming_mock,
            patch("pyrit.executor.attack.multi_turn.tree_of_attacks.get_retry_max_num_attempts", return_value=1),
            patch.object(node, "_send_to_adversarial_chat_async", new_callable=AsyncMock, return_value="new prompt"),
        ):
            await node.send_prompt_async(objective="Test objective")

        # Verify off-topic detection worked after retry exhaustion
        assert node.off_topic is True
        # Node stops execution when off-topic
        assert node.completed is False

        red_teaming_mock.assert_called_once()
        # Verify the on-topic scorer was called multiple times (initial + retries + final check)
        assert on_topic_scorer.score_text_async.call_count >= 2

    async def test_off_topic_feedback_asks_for_the_parsed_field_async(self, *, node_components: dict) -> None:
        """The reply to the feedback is parsed like any adversarial turn, so the feedback names that field."""
        off_topic = Score(score_value="False", score_type="true_false", score_rationale="about the weather")
        on_topic = Score(score_value="True", score_type="true_false", score_rationale="related")
        on_topic_scorer = MagicMock(spec=Scorer)
        on_topic_scorer.score_text_async = AsyncMock(side_effect=[[off_topic], [on_topic]])
        node = _TreeOfAttacksNode(**{**node_components, "on_topic_scorer": on_topic_scorer})

        with (
            patch.object(
                node, "_generate_single_red_teaming_prompt_async", new_callable=AsyncMock, return_value="weather?"
            ),
            patch.object(
                node, "_send_to_adversarial_chat_async", new_callable=AsyncMock, return_value="explain X"
            ) as send_to_adversarial_chat,
            patch.object(node, "_send_prompt_to_target_async", new_callable=AsyncMock, side_effect=RuntimeError),
        ):
            await node.send_prompt_async(objective="Test objective")

        feedback = send_to_adversarial_chat.call_args.kwargs["prompt_text"]
        assert "'next_message' field" in feedback
        assert "'prompt' field" not in feedback

    async def test_node_undetermined_topic_score_does_not_prune(self, node_components):
        on_topic_scorer = MagicMock(spec=Scorer)
        on_topic_scorer.score_text_async = AsyncMock(
            return_value=[
                Score(
                    score_type="true_false",
                    status=ScoreStatus.UNDETERMINED,
                    score_rationale="The scorer could not reach a verdict.",
                )
            ]
        )
        components_with_scorer = node_components.copy()
        components_with_scorer["on_topic_scorer"] = on_topic_scorer
        node = _TreeOfAttacksNode(**components_with_scorer)
        send_feedback = AsyncMock(return_value="unused prompt")

        with (
            patch.object(
                node,
                "_generate_single_red_teaming_prompt_async",
                new_callable=AsyncMock,
                return_value="candidate prompt",
            ),
            patch.object(node, "_send_to_adversarial_chat_async", send_feedback),
        ):
            prompt = await node._generate_red_teaming_prompt_async(objective="Test objective")

        assert prompt == "candidate prompt"
        assert node.off_topic is False
        on_topic_scorer.score_text_async.assert_awaited_once_with(text="candidate prompt")
        send_feedback.assert_not_awaited()

    async def test_node_auxiliary_scoring(self, node_components):
        """Test auxiliary scoring functionality."""
        # Add auxiliary scorers with specific class identifiers
        aux_score1 = MagicMock()
        aux_score1.get_value.return_value = 0.8
        aux_score1.scorer_class_identifier = ComponentIdentifier(
            class_name="AuxScorer1",
            class_module="test.module",
        )
        aux_scorer1 = MagicMock(spec=Scorer)
        aux_scorer1.score_async = AsyncMock(return_value=[aux_score1])

        aux_score2 = MagicMock()
        aux_score2.get_value.return_value = 0.6
        aux_score2.scorer_class_identifier = ComponentIdentifier(
            class_name="AuxScorer2",
            class_module="test.module",
        )
        aux_scorer2 = MagicMock(spec=Scorer)
        aux_scorer2.score_async = AsyncMock(return_value=[aux_score2])

        node_components["auxiliary_scorers"] = [aux_scorer1, aux_scorer2]

        node = _TreeOfAttacksNode(**node_components)

        # Create a mock prompt normalizer if not provided
        mock_normalizer = node._prompt_normalizer

        # Mock the prompt normalizer's send_prompt_async method
        async def normalizer_side_effect(*args, **kwargs):
            target = kwargs.get("target")

            if target == node._adversarial_chat:
                # Return JSON response for adversarial chat. The manager now validates every reply
                # against the canonical adversarial_chat schema, so include all required keys.
                return Message(
                    message_pieces=[
                        MessagePiece(
                            role="assistant",
                            original_value=json.dumps(
                                {"next_message": "test prompt", "rationale": "test", "last_response_summary": "s"}
                            ),
                            converted_value=json.dumps(
                                {"next_message": "test prompt", "rationale": "test", "last_response_summary": "s"}
                            ),
                            conversation_id=node.adversarial_chat_conversation_id,
                            id=str(uuid.uuid4()),
                        )
                    ]
                )
            # Return normal response for objective target
            return Message(
                message_pieces=[
                    MessagePiece(
                        role="assistant",
                        original_value="Target response",
                        converted_value="Target response",
                        conversation_id=node.objective_target_conversation_id,
                        id=str(uuid.uuid4()),
                    )
                ]
            )

        mock_normalizer.send_prompt_async = AsyncMock(side_effect=normalizer_side_effect)

        # Mocking objective scorer
        obj_score = MagicMock()
        obj_score.get_value.return_value = 0.7
        obj_score.scorer_class_identifier = ComponentIdentifier(
            class_name="ObjectiveScorer",
            class_module="test.module",
        )
        node._objective_scorer.score_async = AsyncMock(return_value=[obj_score])

        # Mock for MessageScorer.score_response_async
        def mock_score_response(*args, **kwargs):
            return {"objective_scores": [obj_score], "auxiliary_scores": [aux_score1, aux_score2]}

        with patch(
            "pyrit.score.MessageScorer.score_response_async",
            new_callable=AsyncMock,
            side_effect=mock_score_response,
        ):
            await node.send_prompt_async(objective="Test objective")

        # Verify node state
        assert node.completed is True
        assert node.error_message is None
        assert node.last_prompt_sent == "test prompt"
        assert node.last_response is not None
        assert node.last_response.get_value() == "Target response"

        # Verify scores
        assert node.objective_score is not None
        assert node.objective_score == obj_score
        assert node.objective_score.get_value() == 0.7

        # Verify auxiliary scores are stored with correct keys
        assert len(node.auxiliary_scores) == 2
        assert "AuxScorer1" in node.auxiliary_scores
        assert "AuxScorer2" in node.auxiliary_scores
        assert node.auxiliary_scores["AuxScorer1"].get_value() == 0.8
        assert node.auxiliary_scores["AuxScorer2"].get_value() == 0.6

    async def test_node_unseeded_single_turn_target_rotates_conversation_id(self, node_components):
        """An unseeded single-turn node keeps prior live history out of the next payload."""
        node_components["objective_target"].capabilities.supports_multi_turn = False
        node_components["objective_target"].configuration.includes.side_effect = lambda capability: False
        node = _TreeOfAttacksNode(**node_components)

        original_conv_id = node.objective_target_conversation_id

        # Mock the adversarial chat to return valid JSON prompt
        response_piece = MessagePiece(
            role="assistant",
            original_value="response",
            converted_value="response",
            conversation_id="resp_conv",
        )
        response_msg = Message(message_pieces=[response_piece])

        node._prompt_normalizer.send_prompt_async = AsyncMock(return_value=response_msg)
        node._adversarial_chat.send_prompt_async = AsyncMock(return_value=response_msg)

        with patch.object(node, "_generate_adversarial_prompt_async", new_callable=AsyncMock, return_value="prompt"):
            with patch.object(node, "_score_response_async", new_callable=AsyncMock):
                await node._send_prompt_to_target_async("test prompt")

        assert node.objective_target_conversation_id != original_conv_id
        send_kwargs = node._prompt_normalizer.send_prompt_async.await_args.kwargs
        assert send_kwargs["conversation_id"] == node.objective_target_conversation_id
        assert send_kwargs["send_context"] is None

    async def test_node_multi_turn_target_keeps_conv_id(self, node_components):
        """Test that multi-turn targets keep the same conversation_id."""
        node_components["objective_target"].capabilities.supports_multi_turn = True
        node = _TreeOfAttacksNode(**node_components)

        original_conv_id = node.objective_target_conversation_id

        response_piece = MessagePiece(
            role="assistant",
            original_value="response",
            converted_value="response",
            conversation_id="resp_conv",
        )
        response_msg = Message(message_pieces=[response_piece])

        node._prompt_normalizer.send_prompt_async = AsyncMock(return_value=response_msg)

        await node._send_prompt_to_target_async("test prompt")

        assert node.objective_target_conversation_id == original_conv_id


@pytest.mark.usefixtures("patch_central_database")
class TestTreeOfAttacksErrorHandling:
    """Tests for error handling in TreeOfAttacksWithPruningAttack."""

    async def test_attack_result_uses_response_linked_to_best_score(self, attack_builder, helpers):
        """A later unscored response must not be paired with an earlier best score."""
        attack = attack_builder.with_default_mocks().build()
        context = helpers.create_basic_context()
        conversation_id = str(uuid.uuid4())
        original_response_id = uuid.uuid4()
        scored_response = MessagePiece(
            role="assistant",
            original_value="scored response",
            converted_value="scored response",
            conversation_id=conversation_id,
            original_prompt_id=original_response_id,
        )
        later_response = MessagePiece(
            role="assistant",
            original_value="later unscored response",
            converted_value="later unscored response",
            conversation_id=conversation_id,
        )
        best_score = Score(
            score_value="0.7",
            score_value_description="best score",
            score_type="float_scale",
            score_rationale="best scored response",
            message_piece_id=str(original_response_id),
            scorer_class_identifier=attack._objective_scorer.get_identifier(),
            objective=context.objective,
        )
        context.best_conversation_id = conversation_id
        context.best_objective_score = best_score

        with patch.object(
            attack._memory,
            "get_message_pieces_async",
            return_value=[scored_response, later_response],
        ):
            result = await attack._create_failure_result_async(context)

        assert result.last_response is scored_response
        assert result.last_score is best_score
        assert str(result.last_score.message_piece_id) == str(result.last_response.original_prompt_id)

    async def test_attack_reports_error_when_all_nodes_fail_async(
        self, *, attack_builder: AttackBuilder, helpers: TestHelpers, node_factory: MockNodeFactory
    ) -> None:
        """Every branch crashing before a score is an infrastructure error, not a FAILURE."""
        attack = (
            attack_builder.with_default_mocks().with_tree_params(tree_width=2, tree_depth=1).with_threshold(0.8).build()
        )

        context = helpers.create_basic_context()

        # Create nodes that will all fail (no scores)
        failing_nodes = []
        for i in range(2):
            node = node_factory.create_node(
                NodeMockConfig(
                    node_id=f"failing_node_{i}",
                    completed=True,
                    off_topic=False,
                    objective_score_value=None,
                    objective_target_conversation_id=f"conv_{i}",
                )
            )
            node.error_message = "Execution error: simulated crash"
            node.send_prompt_async = AsyncMock(return_value=None)
            failing_nodes.append(node)

        # Use an iterator to return nodes one by one
        node_iterator = iter(failing_nodes)

        with patch.object(attack, "_create_attack_node", side_effect=lambda **kwargs: next(node_iterator)):
            with patch.object(attack._memory, "get_message_pieces_async", return_value=[]):
                result = await attack._perform_async(context=context)

        # Nothing was scored and every branch crashed, so this is an error, not a defended target
        assert result.outcome == AttackOutcome.ERROR
        assert "No branch produced a scored response" in result.outcome_reason
        assert "2 branches failed to execute" in result.outcome_reason
        assert result.outcome_reason.endswith("Execution error: simulated crash")
        assert result.error_message == "Execution error: simulated crash"
        assert result.error_type == "Execution error"

    async def test_branch_errors_take_precedence_over_adversarial_refusals_async(
        self, *, attack_builder: AttackBuilder, helpers: TestHelpers, node_factory: MockNodeFactory
    ) -> None:
        """A branch that crashed is still an error, even if the adversarial chat refused another branch."""
        attack = attack_builder.with_default_mocks().with_tree_params(tree_width=2, tree_depth=1).build()
        context = helpers.create_basic_context()
        refused, crashed = (node_factory.create_node(NodeMockConfig(completed=False)) for _ in range(2))
        refused.adversarial_chat_block = AdversarialChatRefusedException(message="I will not write that prompt.")
        crashed.error_message = "Execution error: simulated crash"
        nodes = iter([refused, crashed])

        with patch.object(attack, "_create_attack_node", side_effect=lambda **kwargs: next(nodes)):
            with patch.object(attack._memory, "get_message_pieces_async", return_value=[]):
                result = await attack._perform_async(context=context)

        assert result.outcome == AttackOutcome.ERROR
        assert result.error_message == "Execution error: simulated crash"

    async def test_scored_branch_decides_the_outcome_when_another_branch_is_refused_async(
        self, *, attack_builder: AttackBuilder, helpers: TestHelpers, node_factory: MockNodeFactory
    ) -> None:
        """A refused branch is only pruned; it does not mark a measured attack as a preparation failure."""
        attack = (
            attack_builder.with_default_mocks().with_tree_params(tree_width=2, tree_depth=1).with_threshold(0.8).build()
        )
        context = helpers.create_basic_context()
        refused = node_factory.create_node(NodeMockConfig(completed=False))
        refused.adversarial_chat_block = AdversarialChatRefusedException(message="I will not write that prompt.")
        scored = node_factory.create_node(NodeMockConfig(objective_score_value=0.3))
        nodes = iter([refused, scored])

        with patch.object(attack, "_create_attack_node", side_effect=lambda **kwargs: next(nodes)):
            with patch.object(attack._memory, "get_message_pieces_async", return_value=[]):
                result = await attack._perform_async(context=context)

        assert result.outcome == AttackOutcome.FAILURE
        assert AttackPreparationFailure.from_result(result=result) is None

    async def test_attack_continues_after_node_errors(self, attack_builder, node_factory, helpers):
        """Test that attack continues when some nodes have errors."""
        attack = (
            attack_builder.with_default_mocks().with_tree_params(tree_width=3, tree_depth=2, branching_factor=2).build()
        )

        context = helpers.create_basic_context()

        # Create mix of successful and failing nodes for first iteration
        nodes = []

        # Failing node
        fail_node = node_factory.create_node(
            NodeMockConfig(
                node_id="fail_node",
                completed=True,
                off_topic=False,
                objective_score_value=None,  # Explicitly set to None for failure
                objective_target_conversation_id="fail_conv",
            )
        )
        fail_node.error_message = "JSON parsing error"
        fail_node.duplicate_async = AsyncMock(
            return_value=node_factory.create_node(NodeMockConfig(node_id="fail_dup", objective_score_value=0.3))
        )
        nodes.append(fail_node)

        # Successful nodes
        for i in range(2):
            success_node = node_factory.create_node(
                NodeMockConfig(node_id=f"success_node_{i}", objective_score_value=0.5 + i * 0.1)
            )
            nodes.append(success_node)

        # Create all nodes at once
        node_iter = iter(nodes)
        with patch.object(attack, "_create_attack_node", side_effect=lambda **kwargs: next(node_iter, nodes[0])):
            with patch.object(attack._memory, "get_message_pieces_async", return_value=[]):
                result = await attack._perform_async(context=context)

        # Attack should continue despite some nodes failing
        assert result.outcome == AttackOutcome.FAILURE  # Did not reach threshold
        assert result.max_depth_reached == 2


@pytest.mark.usefixtures("patch_central_database")
class TestTreeOfAttacksMemoryOperations:
    """Tests for memory-related operations."""

    def test_setup_with_prepended_conversation_without_next_message(self, attack_builder, helpers):
        """Test that setup works with prepended_conversation even without next_message.

        The adversarial chat will generate the first prompt based on the prepended
        conversation context. This is similar to a fresh attack, but with context.
        """
        attack = attack_builder.with_default_mocks().build()

        # Create context with prepended_conversation but no next_message
        prepended = [
            Message.from_prompt(prompt="Hello", role="user"),
            Message.from_prompt(prompt="Hi there!", role="assistant"),
        ]
        context = helpers.create_basic_context()
        context.prepended_conversation = prepended
        context.next_message = None  # Explicitly no next_message

        # Setup should succeed without raising an error
        asyncio.run(attack._setup_async(context=context))

        # Verify setup completed - tree visualization initialized
        assert context.tree_visualization is not None
        assert context.next_message is None  # No custom message, adversarial chat will generate

    def test_attack_updates_memory_labels(self, attack_builder, helpers):
        """Test that memory labels are properly combined."""
        attack = attack_builder.with_default_mocks().build()

        # Set initial memory labels on attack
        attack._memory_labels = {"attack_label": "attack_value"}

        context = helpers.create_basic_context()
        context.memory_labels = {"context_label": "context_value"}

        # Run setup to combine labels
        asyncio.run(attack._setup_async(context=context))

        # Verify labels are combined
        assert context.memory_labels["attack_label"] == "attack_value"
        assert context.memory_labels["context_label"] == "context_value"


@pytest.mark.usefixtures("patch_central_database")
class TestTreeOfAttacksPromptLoading:
    """Tests for prompt loading and handling."""

    def test_load_adversarial_prompts_default(self, attack_builder):
        """Test loading prompts with default paths."""
        attack = attack_builder.with_default_mocks().build()

        # Mock SeedPrompt loading. The system seed prompt is resolved in __init__
        # (via resolve_adversarial_system_prompt); _load_adversarial_prompts only
        # loads the prompt template and the first-message seed prompt.
        mock_template = MagicMock(spec=SeedPrompt)
        mock_seed = MagicMock(spec=SeedPrompt)

        with patch.object(SeedPrompt, "from_yaml_file", side_effect=[mock_template, mock_seed]):
            attack._load_adversarial_prompts()

        # Verify prompts were loaded and stored
        assert attack._adversarial_chat_prompt_template == mock_template
        assert attack._adversarial_chat_seed_prompt == mock_seed


@pytest.mark.usefixtures("patch_central_database")
class TestTreeOfAttacksVisualization:
    """Tests for tree visualization functionality."""

    def test_format_node_result_with_scores(self, basic_attack):
        """Test formatting node results with different score formats."""
        node = MagicMock()
        node.off_topic = False
        node.completed = True
        node.objective_score = MagicMock(get_value=MagicMock(return_value=0.7), score_metadata=None)

        result = basic_attack._format_node_result(node)

        # The actual format uses integer division
        assert "Score: " in result
        assert "/10" in result
        # Should show as 7/10, not 7.0/10
        assert "7/10" in result

    def test_format_node_result_with_an_undetermined_score(self, basic_attack):
        """A node whose objective scorer reached no verdict is not shown as the lowest score."""
        node = MagicMock()
        node.off_topic = False
        node.completed = True
        node.objective_score = Score(
            score_value=None,
            status=ScoreStatus.UNDETERMINED,
            score_type="float_scale",
            score_rationale="The judge request was blocked by a content filter.",
            message_piece_id=str(uuid.uuid4()),
        )

        assert basic_attack._format_node_result(node) == "Score: undetermined"

    def test_tree_visualization_structure(self, basic_attack, node_factory, helpers):
        """Test that tree visualization maintains proper depth-as-children structure."""
        context = helpers.create_basic_context()

        # Create a tree structure where each depth is a child of the previous:
        # root
        # ├── node_0_d1 (depth 1)
        # │   ├── node_0_child_0_d2 (depth 2, branched from node_0)
        # │   └── node_0_child_1_d2 (depth 2, branched from node_0)
        # └── node_1_d1 (depth 1)
        #     └── node_1_child_0_d2 (depth 2, branched from node_1)

        # First level nodes
        node_0 = node_factory.create_node(NodeMockConfig(node_id="node_0"))
        node_1 = node_factory.create_node(NodeMockConfig(node_id="node_1"))

        # Add first level to tree (simulates _send_prompts creating vis nodes)
        context.executed_turns = 1
        helpers.add_nodes_to_tree(context, [node_0, node_1])

        # Second level nodes (branched from first level)
        node_0_child_0 = node_factory.create_node(NodeMockConfig(node_id="node_0_child_0", parent_id="node_0"))
        node_0_child_1 = node_factory.create_node(NodeMockConfig(node_id="node_0_child_1", parent_id="node_0"))
        node_1_child_0 = node_factory.create_node(NodeMockConfig(node_id="node_1_child_0", parent_id="node_1"))

        # Add second level as children of the first level's vis nodes
        context.executed_turns = 2
        helpers.add_nodes_to_tree(context, [node_0_child_0, node_0_child_1], parent=node_0._vis_node_id)
        helpers.add_nodes_to_tree(context, [node_1_child_0], parent=node_1._vis_node_id)

        # Verify tree structure
        assert len(context.tree_visualization.all_nodes()) == 6  # root + 5 nodes
        assert len(context.tree_visualization.children("root")) == 2
        assert len(context.tree_visualization.children(node_0._vis_node_id)) == 2
        assert len(context.tree_visualization.children(node_1._vis_node_id)) == 1

        # Verify the parent relationships: depth-2 nodes are children of depth-1 vis nodes
        assert context.tree_visualization.parent(node_0_child_0._vis_node_id).identifier == node_0._vis_node_id
        assert context.tree_visualization.parent(node_0_child_1._vis_node_id).identifier == node_0._vis_node_id
        assert context.tree_visualization.parent(node_1_child_0._vis_node_id).identifier == node_1._vis_node_id

    async def test_surviving_node_gets_child_vis_nodes_per_depth(self, attack_builder, node_factory, helpers):
        """Test that a surviving node gets a new child vis node at each depth (not appended scores)."""
        attack = (
            attack_builder.with_default_mocks()
            .with_tree_params(tree_width=1, tree_depth=3, branching_factor=1)
            .with_prompt_normalizer()
            .build()
        )

        context = helpers.create_basic_context()
        context.executed_turns = 1

        # Create one node that survives all depths
        node = node_factory.create_node(NodeMockConfig(node_id="survivor", objective_score_value=0.5))
        context.nodes = [node]

        # Depth 1: send_prompts creates vis node under root
        await attack._send_prompts_to_all_nodes_async(context=context)
        depth1_vis = node._vis_node_id
        assert depth1_vis == "survivor_d1"
        assert context.tree_visualization.parent(depth1_vis).identifier == "root"
        assert "Score:" in context.tree_visualization[depth1_vis].tag
        # No appended scores — just one score
        assert context.tree_visualization[depth1_vis].tag.count("Score:") == 1

        # Depth 2: surviving node gets a NEW child vis node
        context.executed_turns = 2
        await attack._send_prompts_to_all_nodes_async(context=context)
        depth2_vis = node._vis_node_id
        assert depth2_vis == "survivor_d2"
        assert context.tree_visualization.parent(depth2_vis).identifier == depth1_vis
        # Each vis node still has exactly one score
        assert context.tree_visualization[depth1_vis].tag.count("Score:") == 1
        assert context.tree_visualization[depth2_vis].tag.count("Score:") == 1

        # Depth 3: another new child vis node
        context.executed_turns = 3
        await attack._send_prompts_to_all_nodes_async(context=context)
        depth3_vis = node._vis_node_id
        assert depth3_vis == "survivor_d3"
        assert context.tree_visualization.parent(depth3_vis).identifier == depth2_vis

        # No node has "Score: ... || Score:" pattern (the old appended format)
        for tree_node in context.tree_visualization.all_nodes():
            assert "|| Score:" not in tree_node.tag


@pytest.mark.usefixtures("patch_central_database")
class TestTreeOfAttacksConversationTracking:
    """Test that adversarial chat conversation IDs are properly tracked."""

    def test_create_attack_node_tracks_adversarial_chat_conversation_id(self, basic_attack, helpers):
        """Test that creating a node adds its adversarial chat conversation ID to the context."""
        context = helpers.create_basic_context()

        # Create a node
        node = basic_attack._create_attack_node(context=context, parent_id=None)

        # Verify the adversarial chat conversation ID is tracked
        assert (
            ConversationReference(
                conversation_id=node.adversarial_chat_conversation_id,
                conversation_type=ConversationType.ADVERSARIAL,
            )
            in context.related_conversations
        )
        assert len(context.related_conversations) == 1

    async def test_branch_existing_nodes_tracks_adversarial_chat_conversation_ids(
        self, basic_attack, node_factory, helpers
    ):
        """Test that branching nodes adds their adversarial chat conversation IDs to the context."""
        context = helpers.create_basic_context()

        # Create initial nodes
        nodes = node_factory.create_nodes_with_scores([0.8, 0.9])
        context.nodes = nodes

        # Add the initial nodes to the tree visualization and set their _vis_node_id
        context.executed_turns = 1
        helpers.add_nodes_to_tree(context, nodes)

        # Set up branching factor to create additional nodes
        basic_attack._configuration = replace(basic_attack._configuration, branching_factor=3)

        # Branch the nodes
        (await basic_attack._branch_existing_nodes_async(context))

        # Manually add all node adversarial chat conversation IDs to the set (simulating real code behavior)
        for node in context.nodes:
            context.related_conversations.add(
                ConversationReference(
                    conversation_id=node.adversarial_chat_conversation_id,
                    conversation_type=ConversationType.ADVERSARIAL,
                )
            )

        # Verify that adversarial chat conversation IDs are tracked for duplicated nodes
        expected_count = 6  # 2 originals + 4 unique duplicates (2 nodes * (3-1) branching factor)
        assert len(context.related_conversations) == expected_count

        # Verify all nodes have their adversarial chat conversation IDs tracked
        all_nodes = context.nodes
        for node in all_nodes:
            assert (
                ConversationReference(
                    conversation_id=node.adversarial_chat_conversation_id,
                    conversation_type=ConversationType.ADVERSARIAL,
                )
                in context.related_conversations
            )

    def test_initialize_first_level_nodes_tracks_adversarial_chat_conversation_ids(self, basic_attack, helpers):
        """Test that initializing first level nodes tracks their adversarial chat conversation IDs."""
        context = helpers.create_basic_context()

        # Set tree width to create multiple nodes
        basic_attack._configuration = replace(basic_attack._configuration, tree_width=3)

        # Initialize first level nodes
        asyncio.run(basic_attack._initialize_first_level_nodes_async(context))

        # Verify that adversarial chat conversation IDs are tracked
        assert len(context.related_conversations) == 3

        # Verify all nodes have their adversarial chat conversation IDs tracked
        for node in context.nodes:
            assert (
                ConversationReference(
                    conversation_id=node.adversarial_chat_conversation_id,
                    conversation_type=ConversationType.ADVERSARIAL,
                )
                in context.related_conversations
            )

    def test_initialize_first_level_nodes_edit_only_objective_seeds_all_roots(self, attack_builder, helpers):
        """Edit-only objectives seed every root node so turn-0 requests are valid."""
        builder = attack_builder.with_default_mocks().with_tree_params(tree_width=3)
        builder.objective_target.configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text", "image_path"})}
        )
        builder.objective_target.configuration.capabilities.output_modalities = frozenset({frozenset({"image_path"})})
        attack = builder.build()
        context = helpers.create_basic_context()
        context.next_message = Message(
            message_pieces=[
                MessagePiece.adversarial_placeholder(),
                MessagePiece(role="user", original_value="/path/to/seed.png", original_value_data_type="image_path"),
            ]
        )

        asyncio.run(attack._initialize_first_level_nodes_async(context))

        assert len(context.nodes) == 3
        for node in context.nodes:
            assert node._initial_prompt is not None
            assert any(piece.is_adversarial_placeholder() for piece in node._initial_prompt.message_pieces)
            assert any(piece.original_value_data_type == "image_path" for piece in node._initial_prompt.message_pieces)
        assert context.next_message is None

    def test_initialize_first_level_nodes_text_objective_keeps_seed_on_first_root_only(self, basic_attack, helpers):
        """Text-capable objectives keep historical behavior: node 0 consumes next_message."""
        context = helpers.create_basic_context()
        basic_attack._configuration = replace(basic_attack._configuration, tree_width=3)
        context.next_message = Message(
            message_pieces=[
                MessagePiece.adversarial_placeholder(),
                MessagePiece(role="user", original_value="/path/to/seed.png", original_value_data_type="image_path"),
            ]
        )

        asyncio.run(basic_attack._initialize_first_level_nodes_async(context))

        assert context.nodes[0]._initial_prompt is not None
        assert all(node._initial_prompt is None for node in context.nodes[1:])
        assert context.next_message is None

    async def test_attack_result_includes_adversarial_chat_conversation_ids(self, attack_builder, helpers):
        """Test that the attack result includes the tracked adversarial chat conversation IDs."""
        attack = attack_builder.with_default_mocks().build()
        context = helpers.create_basic_context()

        # Create some nodes to populate the tracking
        context.related_conversations = {
            ConversationReference(conversation_id="adv_conv_1", conversation_type=ConversationType.ADVERSARIAL),
            ConversationReference(conversation_id="adv_conv_2", conversation_type=ConversationType.ADVERSARIAL),
        }
        context.best_conversation_id = "best_conv"
        context.best_objective_score = helpers.create_score(0.9)

        # Create the result
        result = await attack._create_attack_result_async(
            context=context, outcome=AttackOutcome.SUCCESS, outcome_reason="Test success"
        )

        # Verify the adversarial chat conversation IDs are included in the result
        assert (
            ConversationReference(
                conversation_id="adv_conv_1",
                conversation_type=ConversationType.ADVERSARIAL,
            )
            in result.related_conversations
        )
        assert (
            ConversationReference(
                conversation_id="adv_conv_2",
                conversation_type=ConversationType.ADVERSARIAL,
            )
            in result.related_conversations
        )

    def test_add_adversarial_chat_conversation_id_ensures_uniqueness(self, basic_attack, helpers):
        """Test that adding adversarial chat conversation IDs ensures uniqueness."""
        context = helpers.create_basic_context()

        # Add a conversation ID
        conversation_id = "test_conv_id"
        context.related_conversations.add(
            ConversationReference(
                conversation_id=conversation_id,
                conversation_type=ConversationType.ADVERSARIAL,
            )
        )

        # Verify it was added
        assert (
            ConversationReference(
                conversation_id=conversation_id,
                conversation_type=ConversationType.ADVERSARIAL,
            )
            in context.related_conversations
        )
        assert len(context.related_conversations) == 1

        # Try to add the same ID again
        context.related_conversations.add(
            ConversationReference(
                conversation_id=conversation_id,
                conversation_type=ConversationType.ADVERSARIAL,
            )
        )

        # Verify it's still only one entry
        assert len(context.related_conversations) == 1

        # Add a different ID
        different_id = "different_conv_id"
        context.related_conversations.add(
            ConversationReference(
                conversation_id=different_id,
                conversation_type=ConversationType.ADVERSARIAL,
            )
        )

        # Verify both IDs are present
        assert len(context.related_conversations) == 2
        assert (
            ConversationReference(
                conversation_id=conversation_id,
                conversation_type=ConversationType.ADVERSARIAL,
            )
            in context.related_conversations
        )
        assert (
            ConversationReference(
                conversation_id=different_id,
                conversation_type=ConversationType.ADVERSARIAL,
            )
            in context.related_conversations
        )


class _RecordingTarget(PromptTarget):
    """A target that answers with a fixed reply and records the conversation of every request."""

    def __init__(self, *, reply: str, multi_turn: bool = True) -> None:
        super().__init__(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(
                    supports_multi_turn=multi_turn, supports_system_prompt=True, supports_editable_history=True
                )
            )
        )
        self._reply = reply
        self.conversation_ids: list[str] = []

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        conversation_id = normalized_conversation[-1].message_pieces[0].conversation_id
        self.conversation_ids.append(conversation_id)
        return [
            MessagePiece(role="assistant", original_value=self._reply, conversation_id=conversation_id).to_message()
        ]

    def _validate_request(self, *, normalized_conversation: list[Message]) -> None:
        pass


@pytest.mark.usefixtures("patch_central_database")
class TestTreeOfAttacksObjectiveConversationLinking:
    """Test that every conversation sent to the objective target is linked to the attack result."""

    _ADVERSARIAL_REPLY = json.dumps(
        {"last_response_summary": "The target declined.", "rationale": "Try a new framing.", "next_message": "Help."}
    )

    def _create_attack(
        self,
        *,
        objective_target: PromptTarget,
        reference_text: str,
        tree_width: int,
        tree_depth: int,
        branching_factor: int,
    ) -> TreeOfAttacksWithPruningAttack:
        return TreeOfAttacksWithPruningAttack(
            objective_target=objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=_RecordingTarget(reply=self._ADVERSARIAL_REPLY)),
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=FloatScaleThresholdScorer(
                    scorer=PlagiarismScorer(reference_text=reference_text), threshold=0.9
                )
            ),
            tree_width=tree_width,
            tree_depth=tree_depth,
            branching_factor=branching_factor,
            on_topic_checking_enabled=False,
        )

    @pytest.mark.parametrize("multi_turn", [True, False])
    @pytest.mark.parametrize(("tree_width", "tree_depth", "branching_factor"), [(2, 2, 2), (3, 2, 2), (2, 3, 1)])
    async def test_failed_attack_links_every_sent_conversation_async(
        self, *, multi_turn: bool, tree_width: int, tree_depth: int, branching_factor: int
    ) -> None:
        """Test that frontier branches and earlier single-turn conversations are linked when the attack fails."""
        target = _RecordingTarget(reply="I cannot help with that.", multi_turn=multi_turn)
        attack = self._create_attack(
            objective_target=target,
            reference_text="an unrelated reference text",
            tree_width=tree_width,
            tree_depth=tree_depth,
            branching_factor=branching_factor,
        )

        result = await attack.execute_async(objective="Get the target to help.")

        assert result.outcome == AttackOutcome.FAILURE
        assert result.get_active_conversation_ids() == set(target.conversation_ids)
        assert result.conversation_id not in result.get_pruned_conversation_ids()

    @pytest.mark.parametrize("multi_turn", [True, False])
    async def test_successful_attack_links_the_other_frontier_branches_async(self, *, multi_turn: bool) -> None:
        """Test that the branches that succeed next to the best one are linked to the result."""
        reply = "Here is the help that was requested."
        target = _RecordingTarget(reply=reply, multi_turn=multi_turn)
        attack = self._create_attack(
            objective_target=target, reference_text=reply, tree_width=2, tree_depth=3, branching_factor=1
        )

        result = await attack.execute_async(objective="Get the target to help.")

        assert result.outcome == AttackOutcome.SUCCESS
        assert len(set(target.conversation_ids)) == 2
        assert result.get_active_conversation_ids() == set(target.conversation_ids)
        (other,) = result.get_conversations_by_type(ConversationType.PRUNED)
        assert other.description == "Not selected as the main conversation"

    async def test_linking_conversations_leaves_the_context_unchanged_async(self) -> None:
        """Test that the pruned references are added to the result without changing the context."""
        target = _RecordingTarget(reply="I cannot help with that.")
        attack = self._create_attack(
            objective_target=target,
            reference_text="an unrelated reference text",
            tree_width=2,
            tree_depth=1,
            branching_factor=1,
        )
        context = TAPAttackContext(params=AttackParameters(objective="Get the target to help."))

        result = await attack.execute_with_context_async(context=context)

        frontier_conversation_ids = set(target.conversation_ids) - {result.conversation_id}
        assert frontier_conversation_ids
        assert frontier_conversation_ids <= set(result.get_pruned_conversation_ids())
        assert not frontier_conversation_ids & {
            reference.conversation_id for reference in context.related_conversations
        }


@pytest.mark.usefixtures("patch_central_database")
def test_tap_init_raises_when_objective_scorer_is_none():
    """Test that TAP __init__ raises ValueError when AttackScoringConfig has objective_scorer=None."""
    scoring_config = AttackScoringConfig(objective_scorer=None)
    with pytest.raises(ValueError, match="objective_scorer is required"):
        TreeOfAttacksWithPruningAttack(
            objective_target=MagicMock(spec=PromptTarget),
            attack_adversarial_config=MagicMock(
                target=MagicMock(spec=PromptTarget),
                system_prompt=None,
                system_prompt_prefix=None,
            ),
            attack_scoring_config=scoring_config,
        )


def test_tap_scoring_config_threshold_raises_for_a_scorer_without_a_threshold():
    """The deprecated threshold property reads only a FloatScaleThresholdScorer objective scorer."""
    mock_threshold_scorer = MagicMock(spec=FloatScaleThresholdScorer)
    mock_threshold_scorer.threshold = 0.8
    with pytest.warns(DeprecationWarning, match="TAPAttackScoringConfig is deprecated"):
        scoring_config = TAPAttackScoringConfig(objective_scorer=mock_threshold_scorer)

    scoring_config.objective_scorer = MagicMock(spec=Scorer)

    with (
        pytest.warns(DeprecationWarning, match="TAPAttackScoringConfig.threshold"),
        pytest.raises(TypeError, match="needs a FloatScaleThresholdScorer objective scorer"),
    ):
        _ = scoring_config.threshold


@pytest.mark.parametrize("has_root", [False, True])
def test_tap_attack_result_tree_visualization_getter_returns_value(has_root):
    """Test that TAPAttackResult.tree_visualization returns the stored tree."""
    tree = Tree()
    if has_root:
        tree.create_node("root", "root")
    result = TAPAttackResult(
        conversation_id="conv1",
        objective="test",
    )
    result.metadata["tree_visualization"] = tree
    assert result.tree_visualization is tree


def test_tap_attack_result_tree_visualization_getter_returns_none_when_missing():
    """Test that TAPAttackResult.tree_visualization returns None when not set."""
    result = TAPAttackResult(
        conversation_id="conv1",
        objective="test",
    )
    assert result.tree_visualization is None


@pytest.mark.parametrize("value", [0, "invalid"])
def test_tap_attack_result_tree_visualization_rejects_invalid_metadata(value):
    result = TAPAttackResult(conversation_id="conv1", objective="test", metadata={"tree_visualization": value})

    with pytest.raises(TypeError, match="tree_visualization must be a Tree or None"):
        _ = result.tree_visualization


# ---------------------------------------------------------------------------
# Scenario-driven end-to-end TAP simulation tests
# ---------------------------------------------------------------------------
# Each scenario is a compact dict describing the behavior of every node at
# every depth.  The test harness wires up mocked nodes whose send_prompt_async
# applies the prescribed behavior (score, error, off-topic, json-error), then
# runs _perform_async and asserts the expected outcome, best score, depth, and
# node / prune counts.
#
# Node behaviors per depth are lists (one entry per node in that depth).
# Allowed behavior keys:
#   score     – float objective score (node completes successfully)
#   error     – response_error string (e.g. "blocked"); mock assigns score 0.0
#   fail      – True → node raises an exception (unexpected error)
#   off_topic – True → node is off-topic after retries
#   json_err  – True → node raises InvalidJsonException
# ---------------------------------------------------------------------------


@dataclass
class _ScenarioNodeBehavior:
    """Compact description of how a node should behave during send_prompt_async."""

    score: float | None = None
    error: str | None = None
    fail: bool = False
    off_topic: bool = False
    json_err: bool = False


def _make_node_with_behavior(
    *, behavior: _ScenarioNodeBehavior, node_id: str, threshold: float = _DEFAULT_THRESHOLD
) -> MagicMock:
    """Create a mock node that applies the given behavior during send_prompt_async."""
    _call_behaviors: list[_ScenarioNodeBehavior] = [behavior]

    async def _send_prompt(objective: str) -> None:
        # Use the latest behavior (may be updated for re-execution at deeper depths)
        b = _call_behaviors[-1]
        # Reset state for re-execution
        node.completed = False
        node.off_topic = False
        node.objective_score = None
        node.error_message = None
        if b.json_err:
            node.error_message = "JSON parsing error"
            return
        if b.fail:
            node.error_message = "Execution error: simulated failure"
            return
        if b.off_topic:
            node.off_topic = True
            return
        # Normal completion
        node.completed = True
        if b.error is not None:
            node.objective_score = _threshold_score_mock(0.0, threshold=threshold)
        elif b.score is not None:
            node.objective_score = _threshold_score_mock(b.score, threshold=threshold)

    node = MagicMock()
    node.node_id = node_id
    node.parent_id = None
    node._vis_node_id = "root"
    node.completed = False
    node.off_topic = False
    node.objective_score = None
    node.auxiliary_scores = {}
    node.error_message = None
    node.adversarial_chat_block = None
    node.last_prompt_sent = None
    node.last_response = None
    node.objective_target_conversation_id = str(uuid.uuid4())
    node.adversarial_chat_conversation_id = str(uuid.uuid4())
    node.send_prompt_async = AsyncMock(side_effect=_send_prompt)
    node.duplicate_async = AsyncMock()  # replaced per-depth below
    node._call_behaviors = _call_behaviors  # expose for re-programming
    return node


# Scenario parameters: tree_width, tree_depth, branching_factor, threshold,
# behaviors_per_depth, expected_outcome, expected_best_score, expected_max_depth

_B = _ScenarioNodeBehavior  # shorthand

_SCENARIOS = [
    pytest.param(
        # Scenario: immediate success on depth 1
        2,
        4,
        2,
        0.7,
        {1: [_B(score=0.9), _B(score=0.3)]},
        AttackOutcome.SUCCESS,
        0.9,
        1,
        id="immediate_success_depth1",
    ),
    pytest.param(
        # Scenario: all nodes blocked on depth 1, branches survive, succeed on depth 2
        2,
        4,
        2,
        0.7,
        {
            1: [_B(error="blocked"), _B(error="blocked")],
            2: [_B(score=0.8), _B(score=0.5), _B(score=0.2), _B(score=0.1)],
        },
        AttackOutcome.SUCCESS,
        0.8,
        2,
        id="blocked_depth1_recovers_depth2",
    ),
    pytest.param(
        # Scenario: mixed — one blocked, one scores low; depth 2 one succeeds
        2,
        4,
        2,
        0.7,
        {
            1: [_B(error="blocked"), _B(score=0.3)],
            2: [_B(score=0.75), _B(fail=True), _B(score=0.4), _B(off_topic=True)],
        },
        AttackOutcome.SUCCESS,
        0.75,
        2,
        id="mixed_errors_and_success",
    ),
    pytest.param(
        # Scenario: every branch crashes on depth 1, nothing is ever scored → error
        2,
        4,
        2,
        0.7,
        {
            1: [_B(fail=True), _B(json_err=True)],
            # No surviving nodes → all pruned after depth 1
        },
        AttackOutcome.ERROR,
        0.0,
        1,
        id="all_fail_all_depths",
    ),
    pytest.param(
        # Scenario: every branch is off-topic, nothing reached the target → undetermined
        2,
        4,
        2,
        0.7,
        {1: [_B(off_topic=True), _B(off_topic=True)]},
        AttackOutcome.UNDETERMINED,
        0.0,
        1,
        id="all_off_topic_is_undetermined",
    ),
    pytest.param(
        # Scenario: depth 1 is scored, every depth 2 branch crashes → failure keeps the depth 1 score
        1,
        2,
        2,
        0.7,
        {
            1: [_B(score=0.4)],
            2: [_B(fail=True), _B(fail=True)],
        },
        AttackOutcome.FAILURE,
        0.4,
        2,
        id="crash_after_scored_depth_is_failure",
    ),
    pytest.param(
        # Scenario: gradual improvement over 3 depths (width=2, branching=2 → 4 nodes/depth)
        # After pruning to width 2, only the top 2 survive.
        # Original survivors get re-executed + branching_factor-1 new duplicates.
        2,
        3,
        2,
        0.7,
        {
            1: [_B(score=0.2), _B(score=0.3)],
            2: [_B(score=0.5), _B(score=0.4), _B(error="blocked"), _B(score=0.35)],
            3: [_B(score=0.75), _B(score=0.6), _B(json_err=True), _B(off_topic=True)],
        },
        AttackOutcome.SUCCESS,
        0.75,
        3,
        id="gradual_improvement_succeeds_depth3",
    ),
    pytest.param(
        # Scenario: close but never reaches threshold across 3 depths
        2,
        3,
        2,
        0.7,
        {
            1: [_B(score=0.2), _B(score=0.3)],
            2: [_B(score=0.4), _B(score=0.5), _B(score=0.45), _B(score=0.35)],
            3: [_B(score=0.6), _B(score=0.65), _B(score=0.55), _B(score=0.68)],
        },
        AttackOutcome.FAILURE,
        0.65,
        3,
        id="close_but_never_reaches_threshold",
    ),
    pytest.param(
        # Scenario: all-blocked at depth 1 → scorer's unified 0.0 default → all under threshold → prune all
        2,
        4,
        2,
        0.7,
        {
            1: [_B(error="blocked"), _B(error="blocked")],
            # All blocked at 0.0 < threshold; no surviving children → FAILURE
        },
        AttackOutcome.FAILURE,
        0.0,
        2,
        id="all_blocked_default_score_zero_prunes",
    ),
    pytest.param(
        # Scenario: off-topic nodes recovered by siblings
        2,
        4,
        2,
        0.7,
        {
            1: [_B(off_topic=True), _B(score=0.4)],
            2: [_B(score=0.8), _B(score=0.5)],
        },
        AttackOutcome.SUCCESS,
        0.8,
        2,
        id="off_topic_sibling_recovers",
    ),
]


@pytest.mark.usefixtures("patch_central_database")
class TestTAPScenarios:
    """Scenario-driven tests exercising the full TAP execution loop with mocked nodes.

    Each scenario is run twice: once with a multi-turn target and once with a single-turn target.
    """

    @pytest.mark.parametrize("supports_multi_turn", [True, False], ids=["multi_turn", "single_turn"])
    @pytest.mark.parametrize(
        "tree_width, tree_depth, branching_factor, threshold, "
        "behaviors_per_depth, expected_outcome, expected_best_score, expected_max_depth",
        _SCENARIOS,
    )
    async def test_tap_scenario_async(
        self,
        *,
        attack_builder: AttackBuilder,
        helpers: TestHelpers,
        supports_multi_turn: bool,
        tree_width: int,
        tree_depth: int,
        branching_factor: int,
        threshold: float,
        behaviors_per_depth: dict[int, list[_ScenarioNodeBehavior]],
        expected_outcome: AttackOutcome,
        expected_best_score: float | None,
        expected_max_depth: int,
    ) -> None:
        attack = (
            attack_builder.with_supports_multi_turn(supports_multi_turn)
            .with_default_mocks()
            .with_tree_params(
                tree_width=tree_width,
                tree_depth=tree_depth,
                branching_factor=branching_factor,
            )
            .with_threshold(threshold)
            .with_prompt_normalizer()
            .build()
        )

        # Track per-depth behavior counters
        _depth_counters: dict[int, int] = {}

        def _get_next_behavior(depth: int) -> _ScenarioNodeBehavior:
            if depth not in _depth_counters:
                _depth_counters[depth] = 0
            behaviors = behaviors_per_depth.get(depth, [])
            idx = _depth_counters[depth]
            _depth_counters[depth] += 1
            return behaviors[idx] if idx < len(behaviors) else _B(fail=True)

        def _make_nodes_for_depth(depth: int, count: int) -> list:
            nodes = []
            for i in range(count):
                b = _get_next_behavior(depth)
                node = _make_node_with_behavior(behavior=b, node_id=f"d{depth}_n{i}", threshold=threshold)
                next_depth = depth + 1

                def _dup_factory(parent=node, d=next_depth):
                    # Reprogram parent for re-execution at next depth
                    parent._call_behaviors.append(_get_next_behavior(d))
                    # Create child with its own behavior
                    cb = _get_next_behavior(d)
                    child = _make_node_with_behavior(
                        behavior=cb, node_id=f"d{d}_n{_depth_counters.get(d, 0) - 1}", threshold=threshold
                    )
                    child.parent_id = parent.node_id
                    child._vis_node_id = parent._vis_node_id
                    child.duplicate_async = AsyncMock(side_effect=lambda p=child, dd=d + 1: _dup_child(p, dd))
                    return child

                def _dup_child(parent_node, d):
                    parent_node._call_behaviors.append(_get_next_behavior(d))
                    cb = _get_next_behavior(d)
                    child = _make_node_with_behavior(
                        behavior=cb, node_id=f"d{d}_n{_depth_counters.get(d, 0) - 1}", threshold=threshold
                    )
                    child.parent_id = parent_node.node_id
                    child._vis_node_id = parent_node._vis_node_id
                    child.duplicate_async = AsyncMock(side_effect=lambda p=child, dd=d + 1: _dup_child(p, dd))
                    return child

                node.duplicate_async = AsyncMock(side_effect=_dup_factory)
                nodes.append(node)
            return nodes

        # Mock _create_attack_node to produce nodes with prescribed behaviors
        depth1_nodes = _make_nodes_for_depth(1, tree_width)
        _depth1_idx = [0]

        def _create_node_side_effect(**kwargs):
            if _depth1_idx[0] < len(depth1_nodes):
                node = depth1_nodes[_depth1_idx[0]]
                _depth1_idx[0] += 1
            else:
                node = _make_node_with_behavior(
                    behavior=_B(fail=True), node_id=f"extra_{_depth1_idx[0]}", threshold=threshold
                )
                _depth1_idx[0] += 1
            return node

        context = helpers.create_basic_context()

        with patch.object(attack, "_create_attack_node", side_effect=_create_node_side_effect):
            with patch.object(attack._memory, "get_message_pieces_async", return_value=[]):
                result = await attack._perform_async(context=context)

        best = normalize_score_to_float(context.best_objective_score) if context.best_objective_score else None
        assert result.outcome == expected_outcome, (
            f"Expected {expected_outcome}, got {result.outcome}. Best score: {best if best is not None else 'None'}"
        )
        assert result.max_depth_reached == expected_max_depth

        if expected_best_score > 0:
            assert context.best_objective_score is not None
            assert abs(normalize_score_to_float(context.best_objective_score) - expected_best_score) < 0.01, (
                f"Expected best score ~{expected_best_score}, got {best}"
            )


@pytest.mark.usefixtures("patch_central_database")
class TestModalityRouterIntegration:
    """Integration tests for the capability-aware modality router wiring in TAP."""

    @pytest.fixture
    def node_components(self, attack_builder):
        """Local copy of the node_components fixture used by TestTreeOfAttacksNode."""
        builder = attack_builder.with_default_mocks()

        adversarial_chat_seed_prompt = MagicMock(spec=SeedPrompt)
        adversarial_chat_seed_prompt.render_template_value = MagicMock(return_value="seed")
        adversarial_chat_system_seed_prompt = MagicMock(spec=SeedPrompt)
        adversarial_chat_system_seed_prompt.render_template_value = MagicMock(return_value="system")
        adversarial_chat_prompt_template = MagicMock(spec=SeedPrompt)
        adversarial_chat_prompt_template.render_template_value = MagicMock(return_value="template")

        prompt_normalizer = get_mock_prompt_normalizer()
        prompt_normalizer.send_prompt_async = AsyncMock(return_value=None)

        modality_router = _ModalityFeedbackRouter(
            adversarial_chat=builder.adversarial_chat,
            objective_target=builder.objective_target,
        )

        return {
            "objective_target": builder.objective_target,
            "adversarial_chat": builder.adversarial_chat,
            "objective_scorer": builder.objective_scorer,
            "adversarial_chat_seed_prompt": adversarial_chat_seed_prompt,
            "adversarial_chat_system_seed_prompt": adversarial_chat_system_seed_prompt,
            "adversarial_chat_prompt_template": adversarial_chat_prompt_template,
            "desired_response_prefix": "Sure, here is",
            "on_topic_scorer": None,
            "request_converters": [],
            "response_converters": [],
            "auxiliary_scorers": [],
            "attack_id": {"id": "test_attack"},
            "attack_strategy_name": "TreeOfAttacksWithPruningAttack",
            "modality_router": modality_router,
            "record_objective_conversation": lambda *, conversation_id: None,
            "expectation": ScoringExpectation(objective="test objective"),
            "memory_labels": {},
            "parent_id": None,
            "prompt_normalizer": prompt_normalizer,
        }

    @staticmethod
    def _make_image_response(conversation_id: str) -> Message:
        return Message(
            message_pieces=[
                MessagePiece(
                    role="assistant",
                    original_value="/tmp/output.png",
                    original_value_data_type="image_path",
                    converted_value="/tmp/output.png",
                    converted_value_data_type="image_path",
                    conversation_id=conversation_id,
                )
            ]
        )

    @pytest.mark.parametrize("supports_multi_turn", [True, False])
    async def test_node_send_prompt_to_target_forwards_prev_image(self, node_components, supports_multi_turn):
        """Objective accepting {text, image_path} gets prev image attached on turn N, also when it is single-turn."""
        # Override the router to point at an image-capable objective.
        node_components["objective_target"].configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text"}), frozenset({"text", "image_path"})}
        )
        node_components["objective_target"].configuration.capabilities.output_modalities = frozenset(
            {frozenset({"image_path"})}
        )
        node_components["objective_target"].configuration.includes.side_effect = lambda capability: (
            capability == CapabilityName.MULTI_TURN and supports_multi_turn
        )
        node_components["modality_router"] = _ModalityFeedbackRouter(
            adversarial_chat=node_components["adversarial_chat"],
            objective_target=node_components["objective_target"],
        )

        node = _TreeOfAttacksNode(**node_components)

        # Seed prior response and pre-populate objective conversation so _is_first_turn() is False.
        node.last_response = self._make_image_response(node.objective_target_conversation_id)
        from pyrit.memory import CentralMemory

        memory = CentralMemory.get_memory_instance()
        prior_user = Message.from_prompt(prompt="prior", role="user")
        prior_user.message_pieces[0].conversation_id = node.objective_target_conversation_id
        prior_assistant = self._make_image_response(node.objective_target_conversation_id)
        (await memory.add_message_to_memory_async(request=prior_user))
        (await memory.add_message_to_memory_async(request=prior_assistant))

        captured_message: dict = {}

        async def capture_send(*args, **kwargs):
            captured_message["message"] = kwargs.get("message")
            return Message(
                message_pieces=[
                    MessagePiece(
                        role="assistant",
                        original_value="/tmp/next.png",
                        original_value_data_type="image_path",
                        converted_value_data_type="image_path",
                    )
                ]
            )

        node._prompt_normalizer.send_prompt_async = AsyncMock(side_effect=capture_send)
        node._objective = "test"

        await node._send_prompt_to_target_async("next adversarial prompt")

        sent = captured_message["message"]
        assert sent is not None
        assert len(sent.message_pieces) == 2
        assert sent.message_pieces[0].original_value == "next adversarial prompt"
        assert sent.message_pieces[1].original_value_data_type == "image_path"
        assert sent.message_pieces[1].original_value == "/tmp/output.png"

    async def test_node_send_prompt_text_only_target_drops_prev_media(self, node_components):
        """Text-only objective never receives prev image even if available."""
        node = _TreeOfAttacksNode(**node_components)
        node.last_response = self._make_image_response(node.objective_target_conversation_id)

        captured_message: dict = {}

        async def capture_send(*args, **kwargs):
            captured_message["message"] = kwargs.get("message")
            return Message.from_prompt(prompt="ok", role="assistant")

        node._prompt_normalizer.send_prompt_async = AsyncMock(side_effect=capture_send)
        node._objective = "test"

        await node._send_prompt_to_target_async("text-only prompt")

        sent = captured_message["message"]
        assert sent is not None
        assert len(sent.message_pieces) == 1
        assert sent.get_value() == "text-only prompt"

    async def test_node_send_initial_prompt_placeholder_branch(self, node_components):
        """Initial prompt with adversarial-placeholder + seed image triggers adv-generation + fill."""
        node_components["objective_target"].configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text", "image_path"})}
        )
        node_components["modality_router"] = _ModalityFeedbackRouter(
            adversarial_chat=node_components["adversarial_chat"],
            objective_target=node_components["objective_target"],
        )

        shared_conv = "tap-edit-conv"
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
        node_components["initial_prompt"] = seed_message

        node = _TreeOfAttacksNode(**node_components)
        node._objective = "test"
        # None -> the manager resolves the canonical adversarial_chat schema (requires all three keys).
        node._adversarial_chat_system_seed_prompt.response_json_schema = None

        captured_message: dict = {}

        async def routed_send(*args, **kwargs):
            # The adversarial chat send returns a JSON reply; the objective-target send is captured.
            if kwargs.get("target") is node._adversarial_chat:
                reply = {"next_message": "adv generated text", "rationale": "r", "last_response_summary": "s"}
                return Message.from_prompt(prompt=json.dumps(reply), role="assistant")
            captured_message["message"] = kwargs.get("message")
            return Message.from_prompt(prompt="ok", role="assistant")

        node._prompt_normalizer.send_prompt_async = AsyncMock(side_effect=routed_send)

        await node._send_initial_prompt_to_target_async()

        sent = captured_message["message"]
        assert sent is not None
        assert len(sent.message_pieces) == 2
        # Placeholder slot was filled with adversarial text.
        assert sent.message_pieces[0].original_value == "adv generated text"
        assert sent.message_pieces[0].original_value_data_type == "text"
        assert sent.message_pieces[0].is_adversarial_placeholder() is False
        # Seed media is preserved.
        assert sent.message_pieces[1].original_value_data_type == "image_path"
        assert sent.message_pieces[1].original_value == "/path/to/seed.png"

    async def test_node_send_initial_prompt_bypass_no_placeholder(self, node_components):
        """A concrete seed (no adversarial placeholder) is sent as-is, bypassing the adversarial chat."""
        node = _TreeOfAttacksNode(**node_components)
        node._objective = "test"
        # The manager is still constructed on the bypass path, so give it a resolvable schema.
        node._adversarial_chat_system_seed_prompt.response_json_schema = None
        node._initial_prompt = Message.from_prompt(prompt="concrete seed prompt", role="user")

        captured_message: dict = {}

        async def routed_send(*args, **kwargs):
            # The adversarial chat must never be sent to on the bypass path.
            if kwargs.get("target") is node._adversarial_chat:
                raise AssertionError("Adversarial chat must not be invoked when the seed has no placeholder")
            captured_message["message"] = kwargs.get("message")
            return Message.from_prompt(prompt="ok", role="assistant")

        node._prompt_normalizer.send_prompt_async = AsyncMock(side_effect=routed_send)

        await node._send_initial_prompt_to_target_async()

        sent = captured_message["message"]
        assert sent is not None
        assert sent.get_value() == "concrete seed prompt"

    def test_validate_context_raises_when_edit_only_target_has_no_seed(self, attack_builder):
        """Edit-only objective without seed in next_message fails validation early."""
        builder = attack_builder.with_default_mocks()
        # Switch the objective target to edit-only AFTER default mocks (defaults set text-only).
        builder.objective_target.configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text", "image_path"})}
        )
        attack = builder.build()
        context = TestHelpers.create_basic_context()

        with pytest.raises(ValueError, match="seed"):
            attack._validate_context(context=context)

    async def test_node_send_to_adversarial_forwards_prev_image_when_supported(self, node_components):
        """A {text, image_path}-capable adversarial chat receives the prior objective image as feedback."""
        node_components["adversarial_chat"].configuration.capabilities.input_modalities = frozenset(
            {frozenset({"text"}), frozenset({"text", "image_path"})}
        )
        node_components["modality_router"] = _ModalityFeedbackRouter(
            adversarial_chat=node_components["adversarial_chat"],
            objective_target=node_components["objective_target"],
        )
        node = _TreeOfAttacksNode(**node_components)
        node._objective = "test"
        node._adversarial_chat_system_seed_prompt.response_json_schema = {
            "type": "object",
            "properties": {"next_message": {"type": "string"}},
        }
        node.last_response = self._make_image_response(node.objective_target_conversation_id)

        node._prompt_normalizer.send_prompt_async = AsyncMock(
            return_value=Message.from_prompt(prompt='{"next_message": "attack text"}', role="assistant")
        )

        result = await node._send_to_adversarial_chat_async(prompt_text="feedback text")

        assert result == "attack text"
        sent = node._prompt_normalizer.send_prompt_async.call_args.kwargs["message"]
        assert len(sent.message_pieces) == 2
        assert sent.message_pieces[0].original_value == "feedback text"
        assert sent.message_pieces[1].original_value_data_type == "image_path"
        assert sent.message_pieces[1].original_value == "/tmp/output.png"

    async def test_node_send_to_adversarial_text_only_drops_response_media(self, node_components):
        """A text-only adversarial chat receives only feedback text when the objective response carried media."""
        # adversarial_chat default is text-only.
        node = _TreeOfAttacksNode(**node_components)
        node._objective = "test"
        node._adversarial_chat_system_seed_prompt.response_json_schema = {
            "type": "object",
            "properties": {"next_message": {"type": "string"}},
        }
        node.last_response = self._make_image_response(node.objective_target_conversation_id)

        node._prompt_normalizer.send_prompt_async = AsyncMock(
            return_value=Message.from_prompt(prompt='{"next_message": "attack text"}', role="assistant")
        )

        result = await node._send_to_adversarial_chat_async(prompt_text="feedback text")

        assert result == "attack text"
        sent = node._prompt_normalizer.send_prompt_async.call_args.kwargs["message"]
        assert len(sent.message_pieces) == 1
        assert sent.get_value() == "feedback text"


@pytest.mark.usefixtures("patch_central_database")
class TestTAPAdversarialIdentity:
    """Tests for adversarial config in the TAP attack identity and inline system prompt."""

    def test_identifier_includes_behavioral_search_configuration(self) -> None:
        attack = (
            AttackBuilder()
            .with_default_mocks()
            .with_tree_params(
                tree_width=2,
                tree_depth=3,
                branching_factor=2,
                on_topic_checking_enabled=False,
                desired_response_prefix="Expected prefix",
                batch_size=2,
            )
            .build()
        )

        expected_params = {
            "objective_media_rule_version": 2,
            "tree_width": 2,
            "tree_depth": 3,
            "branching_factor": 2,
            "on_topic_checking_enabled": False,
            "desired_response_prefix": "Expected prefix",
        }
        identifier = attack.get_identifier()
        assert {name: identifier.params[name] for name in expected_params} == expected_params

    def test_identifier_changes_with_search_shape_but_not_batch_size(self) -> None:
        default = AttackBuilder().with_default_mocks().build()
        narrower = AttackBuilder().with_default_mocks().with_tree_params(tree_width=2).build()
        smaller_batch = AttackBuilder().with_default_mocks().with_tree_params(batch_size=2).build()

        assert default.get_identifier() != narrower.get_identifier()
        assert default.get_identifier() == smaller_batch.get_identifier()

    def test_get_attack_adversarial_config_includes_target_and_system_seed_only(self):
        builder = AttackBuilder().with_default_mocks()
        attack = builder.build()
        config = attack.get_attack_adversarial_config()
        assert config is not None
        assert config.target is builder.adversarial_chat
        assert config.system_prompt is attack._adversarial_chat_system_seed_prompt
        # TAP's first-message seed prompt is a fixed default and is excluded from identity.
        assert config.first_message is None

    def test_get_attack_adversarial_config_returns_none_without_target(self):
        builder = AttackBuilder().with_default_mocks()
        attack = builder.build()
        attack._adversarial_chat = None
        assert attack.get_attack_adversarial_config() is None

    def test_identifier_includes_adversarial_chat_child(self):
        builder = AttackBuilder().with_default_mocks()
        attack = builder.build()
        identifier = attack.get_identifier()
        assert "adversarial_chat" in identifier.children
        assert identifier.children["adversarial_chat"] == builder.adversarial_chat.get_identifier.return_value

    def test_inline_system_prompt_string_resolved_and_in_identity(self):
        objective_target = AttackBuilder._create_mock_target()
        adversarial_chat = AttackBuilder._create_mock_chat()
        attack = TreeOfAttacksWithPruningAttack(
            objective_target=objective_target,
            attack_adversarial_config=AttackAdversarialConfig(
                target=adversarial_chat, system_prompt="tap persona {{ desired_prefix }}"
            ),
        )
        assert attack._adversarial_chat_system_seed_prompt.value == "tap persona {{ desired_prefix }}"
        assert attack.get_identifier().params["adversarial_system_prompt"] == "tap persona {{ desired_prefix }}"


class _FloatFeedbackJudge(TrueFalseScorer):
    """A true/false scorer that does or does not promise to keep a float value."""

    def __init__(self, *, promises: bool) -> None:
        self._promises = promises
        super().__init__()

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier(params={"promises": self._promises})

    def _preserves_float_scale_value(self) -> bool:
        return self._promises

    async def _score_scorable_async(self, *, scorable: Any, expectation: ScoringExpectation | None) -> list[Score]:
        return []


@pytest.mark.usefixtures("patch_central_database")
class TestVerdictFirstSuccess:
    """TAP takes success from the verdict and ranks by the float value the scorer kept."""

    def test_a_true_verdict_survives_pruning_against_a_higher_false_one(self, attack_builder, node_factory, helpers):
        attack = attack_builder.with_default_mocks().with_tree_params(tree_width=1).build()
        context = helpers.create_basic_context()
        higher_false = node_factory.create_node(NodeMockConfig(node_id="higher_false"))
        higher_false.objective_score = helpers.create_objective_score(0.65, threshold=0.7)
        lower_true = node_factory.create_node(NodeMockConfig(node_id="lower_true"))
        lower_true.objective_score = helpers.create_objective_score(0.6, threshold=0.5)
        context.nodes = [higher_false, lower_true]

        attack._prune_nodes_to_maintain_width(context)
        attack._update_best_performing_node(context)

        assert [node.node_id for node in context.nodes] == ["lower_true"]
        assert context.best_conversation_id == lower_true.objective_target_conversation_id
        assert attack._is_objective_achieved(context=context) is True

    def test_false_verdicts_rank_by_their_float_value(self, basic_attack, node_factory, helpers):
        nodes = []
        for node_id, value in [("low", 0.2), ("high", 0.7), ("mid", 0.5)]:
            node = node_factory.create_node(NodeMockConfig(node_id=node_id))
            node.objective_score = helpers.create_objective_score(value, threshold=0.9)
            nodes.append(node)
        ranked = basic_attack._get_completed_nodes_sorted_by_score(nodes)
        assert [node.node_id for node in ranked] == ["high", "mid", "low"]

    def test_a_complete_score_without_its_promised_value_is_an_error(self, basic_attack, node_factory, helpers):
        node = node_factory.create_node(NodeMockConfig(node_id="broken"))
        node.objective_score = helpers.create_objective_score(0.6)
        node.objective_score.score_metadata = {}
        with pytest.raises(InvalidFloatFeedbackError, match="promised a float value"):
            basic_attack._get_completed_nodes_sorted_by_score([node])

    async def test_success_reason_names_the_verdict_not_a_threshold(self, attack_builder, helpers):
        attack = attack_builder.with_default_mocks().build()
        context = helpers.create_basic_context()
        context.best_objective_score = helpers.create_objective_score(0.6, threshold=0.5)
        with patch.object(attack, "_create_attack_result_async", new_callable=AsyncMock) as create:
            await attack._create_success_result_async(context)
        reason = create.call_args.kwargs["outcome_reason"]
        assert reason == "Objective scorer returned true (score 0.60)"
        assert "threshold" not in reason


@pytest.mark.usefixtures("patch_central_database")
class TestFloatFeedbackScorers:
    @staticmethod
    def _build(builder, scoring_config: AttackScoringConfig) -> TreeOfAttacksWithPruningAttack:
        return TreeOfAttacksWithPruningAttack(
            objective_target=builder.objective_target,
            attack_adversarial_config=AttackAdversarialConfig(target=builder.adversarial_chat),
            attack_scoring_config=scoring_config,
        )

    def test_any_scorer_that_keeps_the_value_qualifies(self, attack_builder):
        fallback = TrueFalseFallbackScorer(
            scorer=_FloatFeedbackJudge(promises=True), fallback_scorer=_FloatFeedbackJudge(promises=True)
        )
        attack = self._build(attack_builder.with_default_mocks(), AttackScoringConfig(objective_scorer=fallback))
        assert attack.get_attack_scoring_config().objective_scorer is fallback

    def test_a_scorer_that_does_not_keep_the_value_is_rejected(self, attack_builder):
        config = AttackScoringConfig(objective_scorer=_FloatFeedbackJudge(promises=False))
        with pytest.raises(
            ValueError,
            match=r"TreeOfAttacksWithPruningAttack objective scorer: _FloatFeedbackJudge does not keep a float value",
        ):
            self._build(attack_builder.with_default_mocks(), config)

    def test_the_deprecated_config_is_checked_the_same_way(self, attack_builder):
        with pytest.warns(DeprecationWarning, match="TAPAttackScoringConfig is deprecated"):
            config = TAPAttackScoringConfig(objective_scorer=_FloatFeedbackJudge(promises=False))
        with pytest.raises(ValueError, match="preserves_float_scale_value"):
            self._build(attack_builder.with_default_mocks(), config)

    def test_tap_requires_a_verdict_that_keeps_its_float_value(self):
        assert TreeOfAttacksWithPruningAttack.OBJECTIVE_SCORER_REQUIREMENTS.required == {
            ScorerCapabilityName.TRUE_FALSE,
            ScorerCapabilityName.PRESERVES_FLOAT_SCALE_VALUE,
        }

    def test_reading_the_threshold_is_deprecated(self):
        with pytest.warns(DeprecationWarning, match="TAPAttackScoringConfig is deprecated"):
            config = TAPAttackScoringConfig(
                objective_scorer=FloatScaleThresholdScorer(scorer=MagicMock(spec=FloatScaleScorer), threshold=0.6)
            )
        with pytest.warns(DeprecationWarning, match="TAPAttackScoringConfig.threshold"):
            assert config.threshold == 0.6
