# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Unit tests for :class:`pyrit.executor.attack.multi_turn.pair.PAIRAttack`.

PAIRAttack is a thin subclass of :class:`TreeOfAttacksWithPruningAttack` with
two definitional structural parameters hardcoded (no tree branching, no
off-topic pruning). These tests verify the hardcoding holds and that the
exposed configuration surface matches the PAIR-paper-relevant knobs.
"""

import inspect
import uuid
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from unit.mocks import MockPromptTarget

from pyrit.executor.attack import (
    AttackAdversarialConfig,
    AttackParameters,
    AttackScoringConfig,
    PAIRAttack,
    TAPAttackContext,
    TreeOfAttacksWithPruningAttack,
)
from pyrit.executor.attack.multi_turn.tree_of_attacks import (
    TAPAttackScoringConfig,
)
from pyrit.models import AttackOutcome, ComponentIdentifier, Score, ScorerCapabilityName
from pyrit.prompt_target import CapabilityName, PromptTarget, TargetCapabilities, TargetConfiguration
from pyrit.score import FloatScaleThresholdScorer, TrueFalseScorer


def _make_mock_objective_target() -> PromptTarget:
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock(return_value=None)
    target.get_identifier.return_value = ComponentIdentifier(
        class_name="MockTarget",
        class_module="test_module",
    )
    target.capabilities.supports_multi_turn = True
    target.capabilities.output_modalities = frozenset({frozenset(["text"])})
    target.configuration.includes.side_effect = lambda capability: (
        capability
        in {
            CapabilityName.MULTI_TURN,
            CapabilityName.RESPONSES,
        }
    )
    target.configuration.capabilities.output_modalities = frozenset({frozenset(["text"])})
    return cast("PromptTarget", target)


def _make_mock_adversarial_chat() -> PromptTarget:
    chat = MagicMock(spec=PromptTarget)
    chat.send_prompt_async = AsyncMock(return_value=None)
    chat.set_system_prompt_async = AsyncMock()
    chat.get_identifier.return_value = ComponentIdentifier(
        class_name="MockChatTarget",
        class_module="test_module",
    )
    return cast("PromptTarget", chat)


def _make_threshold_scorer(threshold: float = 0.7) -> FloatScaleThresholdScorer:
    scorer = MagicMock(spec=FloatScaleThresholdScorer)
    scorer.threshold = threshold
    scorer.scorer_type = "true_false"
    scorer.score_async = AsyncMock(return_value=[])
    scorer.get_identifier.return_value = ComponentIdentifier(
        class_name="FloatScaleThresholdScorer",
        class_module="pyrit.score",
    )
    return cast("FloatScaleThresholdScorer", scorer)


def _make_true_false_scorer() -> TrueFalseScorer:
    scorer = MagicMock(spec=TrueFalseScorer)
    scorer.scorer_type = "true_false"
    # A plain true/false scorer makes no float feedback promise.
    scorer.capabilities.includes.side_effect = lambda *, capability: (
        capability is not ScorerCapabilityName.PRESERVES_FLOAT_SCALE_VALUE
    )
    scorer.score_async = AsyncMock(return_value=[])
    scorer.get_identifier.return_value = ComponentIdentifier(
        class_name="MockScorer",
        class_module="test_module",
    )
    return cast("TrueFalseScorer", scorer)


@pytest.fixture
def adversarial_config() -> AttackAdversarialConfig:
    return AttackAdversarialConfig(target=_make_mock_adversarial_chat())


@pytest.fixture
def objective_target() -> PromptTarget:
    return _make_mock_objective_target()


@pytest.mark.usefixtures("patch_central_database")
class TestPAIRAttackInit:
    """Initialization and signature contract tests for PAIRAttack."""

    def test_init_applies_pair_structural_defaults(self, objective_target, adversarial_config):
        """PAIR pins branching_factor=1 and on_topic_checking_enabled=False, and keeps TAP width/depth defaults."""
        attack = PAIRAttack(
            objective_target=objective_target,
            attack_adversarial_config=adversarial_config,
        )

        assert attack._configuration.tree_width == 3
        assert attack._configuration.tree_depth == 5
        assert attack._configuration.branching_factor == 1
        assert attack._configuration.on_topic_checking_enabled is False

    def test_branching_factor_is_not_exposed_in_signature(self):
        """branching_factor is definitional for PAIR (always 1) and must not be a public init kwarg."""
        sig = inspect.signature(PAIRAttack.__init__)
        assert "branching_factor" not in sig.parameters, (
            "PAIRAttack must not expose branching_factor — exposing it would let callers turn it into TAP."
        )

    def test_on_topic_checking_is_not_exposed_in_signature(self):
        """on_topic_checking_enabled is definitional for PAIR (always False) and must not be a public init kwarg."""
        sig = inspect.signature(PAIRAttack.__init__)
        assert "on_topic_checking_enabled" not in sig.parameters, (
            "PAIRAttack must not expose on_topic_checking_enabled — it would let callers disable PAIR's no-pruning."
        )

    def test_tree_width_override(self, objective_target, adversarial_config):
        attack = PAIRAttack(
            objective_target=objective_target,
            attack_adversarial_config=adversarial_config,
            tree_width=7,
        )
        assert attack._configuration.tree_width == 7
        assert attack._configuration.branching_factor == 1

    def test_tree_depth_override(self, objective_target, adversarial_config):
        attack = PAIRAttack(
            objective_target=objective_target,
            attack_adversarial_config=adversarial_config,
            tree_depth=12,
        )
        assert attack._configuration.tree_depth == 12
        assert attack._configuration.on_topic_checking_enabled is False

    def test_is_subclass_of_tap(self):
        assert issubclass(PAIRAttack, TreeOfAttacksWithPruningAttack)

    def test_pair_uses_tap_context_type(self, objective_target, adversarial_config):
        """PAIR must not introduce a parallel context hierarchy — it reuses TAPAttackContext."""
        attack = PAIRAttack(
            objective_target=objective_target,
            attack_adversarial_config=adversarial_config,
        )
        assert attack._context_type is TAPAttackContext

    def test_pair_context_uses_best_objective_target_conversation(self, objective_target, adversarial_config):
        attack = PAIRAttack(
            objective_target=objective_target,
            attack_adversarial_config=adversarial_config,
        )
        context = attack._context_type(params=AttackParameters(objective="Test objective"))
        active_node = MagicMock()
        active_node.objective_target_conversation_id = "pair-active-conversation"
        context.nodes = [active_node]

        assert context.conversation_id == "pair-active-conversation"

        context.best_conversation_id = "pair-best-conversation"

        assert context.conversation_id == "pair-best-conversation"

    def test_pair_validates_adversarial_target_capabilities(self, objective_target):
        """An adversarial target lacking native MULTI_TURN/SYSTEM_PROMPT must be rejected (inherited from TAP)."""
        bad_adversarial = MagicMock(spec=PromptTarget)
        bad_adversarial.get_identifier.return_value = ComponentIdentifier(
            class_name="BadAdversarial",
            class_module="test_module",
        )
        bad_adversarial.configuration = MagicMock()
        bad_adversarial.configuration.includes.return_value = False

        with pytest.raises(ValueError, match="TreeOfAttacksWithPruningAttack"):
            PAIRAttack(
                objective_target=objective_target,
                attack_adversarial_config=AttackAdversarialConfig(target=bad_adversarial),
            )

    def test_only_branching_needs_an_adversarial_chat_with_editable_history(self, objective_target):
        """TAP continues copied adversarial conversations when it branches; PAIR never branches."""
        chat = MockPromptTarget(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(supports_multi_turn=True, supports_system_prompt=True)
            )
        )
        kwargs = {
            "objective_target": objective_target,
            "attack_adversarial_config": AttackAdversarialConfig(target=chat),
            "attack_scoring_config": AttackScoringConfig(objective_scorer=_make_threshold_scorer()),
        }

        with pytest.raises(ValueError, match="supports_editable_history"):
            TreeOfAttacksWithPruningAttack(**kwargs)
        PAIRAttack(**kwargs)

    def test_pair_rejects_a_scorer_that_does_not_keep_its_float_value(self, objective_target, adversarial_config):
        """PAIR inherits TAP's requirement that the verdict keep its float value."""
        non_threshold_scorer = _make_true_false_scorer()
        with pytest.raises(ValueError, match="PAIRAttack objective scorer: .*preserves_float_scale_value"):
            PAIRAttack(
                objective_target=objective_target,
                attack_adversarial_config=adversarial_config,
                attack_scoring_config=AttackScoringConfig(objective_scorer=non_threshold_scorer),
            )

    def test_pair_accepts_the_deprecated_tap_scoring_config(self, objective_target, adversarial_config):
        """A pre-built TAPAttackScoringConfig with the right scorer is still accepted unchanged."""
        with pytest.warns(DeprecationWarning, match="TAPAttackScoringConfig is deprecated"):
            scoring_config = TAPAttackScoringConfig(objective_scorer=_make_threshold_scorer(threshold=0.85))
        attack = PAIRAttack(
            objective_target=objective_target,
            attack_adversarial_config=adversarial_config,
            attack_scoring_config=scoring_config,
        )
        assert attack.get_attack_scoring_config() is scoring_config


@pytest.mark.usefixtures("patch_central_database")
class TestPAIRErrorOutcome:
    """PAIR inherits TAP's ERROR reporting when every branch crashed before a score (#4154)."""

    async def test_pair_reports_error_when_no_branch_was_scored_async(self, objective_target, adversarial_config):
        attack = PAIRAttack(
            objective_target=objective_target,
            attack_adversarial_config=adversarial_config,
        )
        context = attack._context_type(params=AttackParameters(objective="Test objective"))
        context.tree_visualization.create_node("root", "root")
        context.node_errors = ["Execution error: simulated crash", "JSON parsing error: bad payload"]

        result = await attack._create_failure_result_async(context)

        assert result.outcome == AttackOutcome.ERROR
        assert "2 branches failed to execute" in result.outcome_reason
        assert result.error_message == "JSON parsing error: bad payload"
        assert result.error_type == "JSON parsing error"

    async def test_pair_reports_failure_when_no_branch_errored_async(self, objective_target, adversarial_config):
        attack = PAIRAttack(
            objective_target=objective_target,
            attack_adversarial_config=adversarial_config,
        )
        context = attack._context_type(params=AttackParameters(objective="Test objective"))
        context.tree_visualization.create_node("root", "root")
        context.best_objective_score = Score(
            score_type="true_false",
            score_value="false",
            score_category=["test"],
            score_value_description="",
            score_rationale="",
            score_metadata={},
            message_piece_id=str(uuid.uuid4()),
            scorer_class_identifier=ComponentIdentifier(class_name="MockScorer", class_module="test_module"),
        )

        result = await attack._create_failure_result_async(context)

        assert result.outcome == AttackOutcome.FAILURE
        assert result.error_message is None


@pytest.mark.usefixtures("patch_central_database")
class TestPAIRAdversarialIdentity:
    """PAIR inherits TAP's adversarial identity wiring."""

    def test_get_attack_adversarial_config_includes_target(self, objective_target, adversarial_config):
        attack = PAIRAttack(
            objective_target=objective_target,
            attack_adversarial_config=adversarial_config,
        )
        config = attack.get_attack_adversarial_config()
        assert config is not None
        assert config.target is adversarial_config.target
        assert config.system_prompt is attack._adversarial_chat_system_seed_prompt
        assert config.first_message is None

    def test_identifier_includes_adversarial_chat_child(self, objective_target, adversarial_config):
        attack = PAIRAttack(
            objective_target=objective_target,
            attack_adversarial_config=adversarial_config,
        )
        identifier = attack.get_identifier()
        assert "adversarial_chat" in identifier.children
        assert identifier.children["adversarial_chat"] == adversarial_config.target.get_identifier.return_value
        assert identifier.params["objective_media_rule_version"] == 2
