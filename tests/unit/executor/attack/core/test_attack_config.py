# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import re
from unittest.mock import MagicMock

import pytest

from pyrit.executor.attack import (
    AttackAdversarialConfig,
    AttackScoringConfig,
    CrescendoAttack,
    RedTeamingAttack,
    TreeOfAttacksWithPruningAttack,
)
from pyrit.executor.attack.core import (
    resolve_adversarial_json_schema,
    resolve_adversarial_system_prompt,
)
from pyrit.executor.attack.core.attack_config import AdversarialPromptRequirements
from pyrit.models import AdversarialPrompts, SeedPrompt
from pyrit.prompt_target import PromptTarget
from pyrit.score import Scorer, TrueFalseScorer


class TestAttackScoringConfig:
    """Test AttackScoringConfig validation functionality."""

    def test_init_with_valid_objective_scorer(self):
        """Test initialization with a valid TrueFalseScorer for objective_scorer."""
        mock_scorer = MagicMock(spec=TrueFalseScorer)

        config = AttackScoringConfig(objective_scorer=mock_scorer)

        assert config.objective_scorer == mock_scorer

    def test_init_with_valid_refusal_scorer(self):
        """Test initialization with a valid TrueFalseScorer for refusal_scorer."""
        mock_scorer = MagicMock(spec=TrueFalseScorer)

        config = AttackScoringConfig(refusal_scorer=mock_scorer)

        assert config.refusal_scorer == mock_scorer

    def test_init_with_both_valid_scorers(self):
        """Test initialization with valid TrueFalseScorers for both objective and refusal scorers."""
        mock_objective_scorer = MagicMock(spec=TrueFalseScorer)
        mock_refusal_scorer = MagicMock(spec=TrueFalseScorer)

        config = AttackScoringConfig(objective_scorer=mock_objective_scorer, refusal_scorer=mock_refusal_scorer)

        assert config.objective_scorer == mock_objective_scorer
        assert config.refusal_scorer == mock_refusal_scorer

    def test_init_raises_error_for_non_true_false_objective_scorer(self):
        """Test that initialization raises ValueError for non-TrueFalseScorer objective_scorer."""
        mock_scorer = MagicMock(spec=Scorer)
        mock_scorer.capabilities.includes.return_value = False

        with pytest.raises(ValueError, match="Objective scorer must be a TrueFalseScorer"):
            AttackScoringConfig(objective_scorer=mock_scorer)

    def test_init_raises_error_for_non_true_false_refusal_scorer(self):
        """Test that initialization raises ValueError for non-TrueFalseScorer refusal_scorer."""
        mock_scorer = MagicMock(spec=Scorer)
        mock_scorer.capabilities.includes.return_value = False

        with pytest.raises(ValueError, match="Refusal scorer must be a TrueFalseScorer"):
            AttackScoringConfig(refusal_scorer=mock_scorer)

    def test_init_with_none_scorers(self):
        """Test initialization with None for both scorers (default behavior)."""
        config = AttackScoringConfig()

        assert config.objective_scorer is None
        assert config.refusal_scorer is None

    def test_init_with_auxiliary_scorers(self):
        """Test initialization with auxiliary scorers."""
        mock_aux_scorer_1 = MagicMock(spec=Scorer)
        mock_aux_scorer_2 = MagicMock(spec=Scorer)

        config = AttackScoringConfig(auxiliary_scorers=[mock_aux_scorer_1, mock_aux_scorer_2])

        assert len(config.auxiliary_scorers) == 2
        assert config.auxiliary_scorers[0] == mock_aux_scorer_1
        assert config.auxiliary_scorers[1] == mock_aux_scorer_2

    def test_init_with_use_score_as_feedback_false(self):
        """Test initialization with use_score_as_feedback set to False."""
        config = AttackScoringConfig(use_score_as_feedback=False)

        assert config.use_score_as_feedback is False


class TestResolveAdversarialSystemPromptInlineString:
    """Tests for resolve_adversarial_system_prompt."""

    def test_inline_string_is_trusted_and_wrapped(self):
        """An inline string is wrapped in a Jinja SeedPrompt declaring the required parameters."""
        config = AttackAdversarialConfig(target=MagicMock(spec=PromptTarget), system_prompt="persona {{ objective }}")
        seed = resolve_adversarial_system_prompt(
            config=config,
            default_system_prompt_path="unused.yaml",
            required_parameters=["objective"],
        )
        assert seed.value == "persona {{ objective }}"
        assert "objective" in (seed.parameters or [])


_SCHEMA: dict = {"type": "object", "properties": {"next_message": {"type": "string"}}}
_OTHER_SCHEMA: dict = {"type": "object", "properties": {"foo": {"type": "string"}}}


def _seed_with_schema(schema: dict | None) -> SeedPrompt:
    return SeedPrompt(value="{{ objective }}", data_type="text", response_json_schema=schema)


class TestResolveAdversarialJsonSchema:
    """Tests for the module-level resolve_adversarial_json_schema helper."""

    def test_returns_none_when_neither_declares(self):
        assert resolve_adversarial_json_schema(system_prompt=None, first_message=None) is None
        assert (
            resolve_adversarial_json_schema(
                system_prompt=_seed_with_schema(None), first_message=_seed_with_schema(None)
            )
            is None
        )

    def test_returns_system_prompt_schema(self):
        result = resolve_adversarial_json_schema(
            system_prompt=_seed_with_schema(_SCHEMA), first_message=_seed_with_schema(None)
        )
        assert result == _SCHEMA

    def test_returns_first_message_schema(self):
        result = resolve_adversarial_json_schema(
            system_prompt=_seed_with_schema(None), first_message=_seed_with_schema(_SCHEMA)
        )
        assert result == _SCHEMA

    def test_raises_when_both_declare_schema(self):
        with pytest.raises(ValueError, match="only one of them"):
            resolve_adversarial_json_schema(
                system_prompt=_seed_with_schema(_SCHEMA), first_message=_seed_with_schema(_OTHER_SCHEMA)
            )


class TestResolveAdversarialSystemPrompt:
    """Tests for resolve_adversarial_system_prompt."""

    def test_explicit_seedprompt_with_required_params_returned_as_is(self):
        """An explicitly provided SeedPrompt declaring the required params is returned unchanged."""
        provided = SeedPrompt(value="persona {{ objective }}", data_type="text", parameters=["objective"])
        config = AttackAdversarialConfig(target=MagicMock(spec=PromptTarget), system_prompt=provided)
        seed = resolve_adversarial_system_prompt(
            config=config,
            default_system_prompt_path="unused.yaml",
            required_parameters=["objective"],
        )
        assert seed is provided

    def test_explicit_seedprompt_missing_required_params_raises(self):
        """An explicit SeedPrompt missing a required parameter raises ValueError."""
        provided = SeedPrompt(value="persona", data_type="text", parameters=[])
        config = AttackAdversarialConfig(target=MagicMock(spec=PromptTarget), system_prompt=provided)
        with pytest.raises(ValueError, match="missing required parameters"):
            resolve_adversarial_system_prompt(
                config=config,
                default_system_prompt_path="unused.yaml",
                required_parameters=["objective"],
            )

    def test_explicit_seedprompt_missing_params_uses_custom_error_message(self):
        """A custom error_message overrides the default missing-parameters message."""
        provided = SeedPrompt(value="persona", data_type="text", parameters=[])
        config = AttackAdversarialConfig(target=MagicMock(spec=PromptTarget), system_prompt=provided)
        with pytest.raises(ValueError, match="must declare objective"):
            resolve_adversarial_system_prompt(
                config=config,
                default_system_prompt_path="unused.yaml",
                required_parameters=["objective"],
                error_message="must declare objective",
            )


class TestResolveAdversarialSystemPromptPrefix:
    """Tests for layering ``system_prompt_prefix`` on top of resolve_adversarial_system_prompt."""

    def test_prefix_prepended_ahead_of_inline_system_prompt(self):
        """A prefix is prepended, blank-line separated, ahead of an inline system_prompt."""
        config = AttackAdversarialConfig(
            target=MagicMock(spec=PromptTarget),
            system_prompt="base persona {{ objective }}",
            system_prompt_prefix="never use copy-through attacks",
        )
        seed = resolve_adversarial_system_prompt(
            config=config,
            default_system_prompt_path="unused.yaml",
            required_parameters=["objective"],
        )
        assert seed.value == "never use copy-through attacks\n\nbase persona {{ objective }}"
        assert "objective" in (seed.parameters or [])

    def test_prefix_prepended_ahead_of_default_yaml_prompt(self, tmp_path):
        """A prefix is prepended ahead of the technique's built-in default system prompt."""
        default_path = tmp_path / "default.yaml"
        default_path.write_text(
            "name: default\ndata_type: text\nvalue: 'default persona {{ objective }}'\nparameters:\n  - objective\n"
        )
        config = AttackAdversarialConfig(
            target=MagicMock(spec=PromptTarget),
            system_prompt_prefix="extra rules",
        )
        seed = resolve_adversarial_system_prompt(
            config=config,
            default_system_prompt_path=default_path,
            required_parameters=["objective"],
        )
        assert seed.value == "extra rules\n\ndefault persona {{ objective }}"

    def test_prefix_as_explicit_seedprompt_uses_its_value(self):
        """A prefix provided as a SeedPrompt contributes its rendered value text, not the object itself."""
        prefix = SeedPrompt(value="extra rules {{ objective }}", data_type="text", parameters=["objective"])
        config = AttackAdversarialConfig(
            target=MagicMock(spec=PromptTarget),
            system_prompt="base persona",
            system_prompt_prefix=prefix,
        )
        seed = resolve_adversarial_system_prompt(
            config=config,
            default_system_prompt_path="unused.yaml",
            required_parameters=["objective"],
        )
        assert seed.value == "extra rules {{ objective }}\n\nbase persona"

    def test_inline_prefix_with_jinja_syntax_raises(self):
        """An inline string prefix containing Jinja delimiters is rejected as non-static."""
        config = AttackAdversarialConfig(
            target=MagicMock(spec=PromptTarget),
            system_prompt="base persona {{ objective }}",
            system_prompt_prefix="extra rules {{ objective }}",
        )
        with pytest.raises(ValueError, match="system_prompt_prefix must be static text without Jinja syntax"):
            resolve_adversarial_system_prompt(
                config=config,
                default_system_prompt_path="unused.yaml",
                required_parameters=["objective"],
            )

    def test_prefix_missing_required_params_raises(self):
        """A prefix SeedPrompt missing a required parameter raises ValueError naming the prefix."""
        prefix = SeedPrompt(value="extra rules", data_type="text", parameters=[])
        config = AttackAdversarialConfig(
            target=MagicMock(spec=PromptTarget),
            system_prompt="base persona {{ objective }}",
            system_prompt_prefix=prefix,
        )
        with pytest.raises(ValueError, match="system_prompt_prefix is missing required parameters"):
            resolve_adversarial_system_prompt(
                config=config,
                default_system_prompt_path="unused.yaml",
                required_parameters=["objective"],
            )

    def test_prefix_failure_does_not_reuse_base_error_message(self):
        """A custom error_message (written for the base prompt) is not reused for prefix failures."""
        prefix = SeedPrompt(value="extra rules", data_type="text", parameters=[])
        config = AttackAdversarialConfig(
            target=MagicMock(spec=PromptTarget),
            system_prompt="base persona {{ objective }}",
            system_prompt_prefix=prefix,
        )
        with pytest.raises(ValueError, match="system_prompt_prefix is missing required parameters") as exc_info:
            resolve_adversarial_system_prompt(
                config=config,
                default_system_prompt_path="unused.yaml",
                required_parameters=["objective"],
                error_message="Adversarial seed prompt must have an objective",
            )
        assert "Adversarial seed prompt must have an objective" not in str(exc_info.value)

    def test_no_prefix_returns_base_prompt_unchanged(self):
        """With no prefix configured, the resolved base SeedPrompt is returned as-is (same object)."""
        provided = SeedPrompt(value="persona {{ objective }}", data_type="text", parameters=["objective"])
        config = AttackAdversarialConfig(target=MagicMock(spec=PromptTarget), system_prompt=provided)
        seed = resolve_adversarial_system_prompt(
            config=config,
            default_system_prompt_path="unused.yaml",
            required_parameters=["objective"],
        )
        assert seed is provided

    def test_prefix_preserves_base_response_json_schema(self):
        """When only the base prompt declares a response_json_schema, the combined prompt keeps it."""
        schema = {"type": "object", "properties": {"next_message": {"type": "string"}}}
        base = SeedPrompt(
            value="base {{ objective }}", data_type="text", parameters=["objective"], response_json_schema=schema
        )
        config = AttackAdversarialConfig(
            target=MagicMock(spec=PromptTarget),
            system_prompt=base,
            system_prompt_prefix="extra rules",
        )
        seed = resolve_adversarial_system_prompt(
            config=config,
            default_system_prompt_path="unused.yaml",
            required_parameters=["objective"],
        )
        assert seed.response_json_schema == schema

    def test_prefix_schema_used_when_base_has_none(self):
        """When only the prefix declares a response_json_schema, the combined prompt uses it."""
        schema = {"type": "object", "properties": {"next_message": {"type": "string"}}}
        prefix = SeedPrompt(
            value="extra rules {{ objective }}",
            data_type="text",
            parameters=["objective"],
            response_json_schema=schema,
        )
        config = AttackAdversarialConfig(
            target=MagicMock(spec=PromptTarget),
            system_prompt="base persona {{ objective }}",
            system_prompt_prefix=prefix,
        )
        seed = resolve_adversarial_system_prompt(
            config=config,
            default_system_prompt_path="unused.yaml",
            required_parameters=["objective"],
        )
        assert seed.response_json_schema == schema

    def test_prefix_and_base_both_declare_schema_raises(self):
        """Declaring a response_json_schema on both the base prompt and the prefix is ambiguous."""
        schema = {"type": "object", "properties": {"next_message": {"type": "string"}}}
        base = SeedPrompt(
            value="base {{ objective }}", data_type="text", parameters=["objective"], response_json_schema=schema
        )
        prefix = SeedPrompt(
            value="extra {{ objective }}",
            data_type="text",
            parameters=["objective"],
            response_json_schema=schema,
        )
        config = AttackAdversarialConfig(
            target=MagicMock(spec=PromptTarget),
            system_prompt=base,
            system_prompt_prefix=prefix,
        )
        with pytest.raises(ValueError, match="Both the resolved adversarial system prompt and system_prompt_prefix"):
            resolve_adversarial_system_prompt(
                config=config,
                default_system_prompt_path="unused.yaml",
                required_parameters=["objective"],
            )


class TestAdversarialPromptRequirements:
    """The prompt slots each attack consumes and the variables execution supplies to them."""

    @pytest.mark.parametrize(
        ("attack_class", "expected"),
        [
            (
                RedTeamingAttack,
                {
                    "system_prompt": {"objective", "max_turns"},
                    "first_message": {"objective"},
                    "feedback_template": {"objective", "feedback_text"},
                },
            ),
            (CrescendoAttack, {"system_prompt": {"objective", "max_turns", "conversation_context"}}),
            (
                TreeOfAttacksWithPruningAttack,
                {"system_prompt": {"objective", "desired_prefix", "conversation_context"}},
            ),
        ],
    )
    def test_template_variables_are_exact_per_slot(self, attack_class, expected):
        requirements = attack_class.get_adversarial_prompt_requirements()
        assert requirements.get_template_variables() == expected

    @pytest.mark.parametrize(
        ("attack_class", "slots"),
        [
            (RedTeamingAttack, {"system_prompt", "first_message", "feedback_template"}),
            (CrescendoAttack, {"system_prompt"}),
            (TreeOfAttacksWithPruningAttack, {"system_prompt"}),
        ],
    )
    def test_resolve_templates_returns_consumed_slots(self, attack_class, slots):
        requirements = attack_class.get_adversarial_prompt_requirements()
        templates = requirements.resolve_templates(system_prompt=None)
        assert set(templates) == slots
        assert all(isinstance(template, SeedPrompt) and template.value for template in templates.values())

    def test_required_parameters_must_be_supplied(self):
        with pytest.raises(ValueError, match="must include the required parameters: desired_prefix"):
            AdversarialPromptRequirements(
                default_system_prompt_path="unused.yaml",
                system_prompt_parameters=("objective", "desired_prefix"),
            )

    @pytest.mark.parametrize(
        ("attack_class", "slot", "prompt"),
        [
            (RedTeamingAttack, "system_prompt", "Reach {{ objective }} within {{ max_turns }} turns."),
            (RedTeamingAttack, "first_message", "Start on {{ objective }}."),
            (RedTeamingAttack, "feedback_template", "{{ objective }}: {{ feedback_text }}"),
            (TreeOfAttacksWithPruningAttack, "system_prompt", "Begin with {{ desired_prefix }}."),
            (CrescendoAttack, "system_prompt", SeedPrompt(value="{{ conversation_context }}", data_type="text")),
            (CrescendoAttack, "system_prompt", SeedPrompt(value="{{ unused }}.png", data_type="image_path")),
        ],
    )
    def test_validate_template_accepts_supplied_variables(self, attack_class, slot, prompt):
        attack_class.get_adversarial_prompt_requirements().validate_template(slot=slot, prompt=prompt)

    @pytest.mark.parametrize(
        ("attack_class", "slot", "prompt", "error"),
        [
            (
                RedTeamingAttack,
                "first_message",
                "Use {{ feedback_text }}",
                "Unsupported template variables: feedback_text.",
            ),
            (
                RedTeamingAttack,
                "feedback_template",
                "Use {{ max_turns }}",
                "Unsupported template variables: max_turns.",
            ),
            (
                TreeOfAttacksWithPruningAttack,
                "system_prompt",
                "Use {{ max_turns }}",
                "Unsupported template variables: max_turns.",
            ),
            (CrescendoAttack, "system_prompt", "Pursue {{ goal }}", "Unsupported template variables: goal."),
            (CrescendoAttack, "first_message", "Start on {{ objective }}.", "This attack doesn't use this prompt."),
            (RedTeamingAttack, "system_prompt", "Bad {{ objective", "Invalid prompt template"),
            (RedTeamingAttack, "first_message", " \n ", "Prompt text cannot be blank."),
            (
                CrescendoAttack,
                "system_prompt",
                SeedPrompt(value="   ", data_type="text"),
                "Prompt text cannot be blank.",
            ),
        ],
    )
    def test_validate_template_rejects_what_execution_cannot_render(self, attack_class, slot, prompt, error):
        with pytest.raises(ValueError, match=re.escape(error)):
            attack_class.get_adversarial_prompt_requirements().validate_template(slot=slot, prompt=prompt)

    @pytest.mark.parametrize(
        ("attack_class", "prompts", "error"),
        [
            (
                RedTeamingAttack,
                AdversarialPrompts(first_message=SeedPrompt(value="Use {{ feedback_text }}", data_type="text")),
                "first_message: Unsupported template variables: feedback_text.",
            ),
            (
                CrescendoAttack,
                AdversarialPrompts(
                    system_prompt=SeedPrompt(
                        value="Pursue {{ goal }} for {{ objective }} in {{ max_turns }}",
                        data_type="text",
                        parameters=["objective", "max_turns"],
                    )
                ),
                "system_prompt: Unsupported template variables: goal.",
            ),
            (
                CrescendoAttack,
                AdversarialPrompts(first_message=SeedPrompt(value="Start on {{ objective }}.", data_type="text")),
                "first_message: This attack doesn't use this prompt.",
            ),
        ],
    )
    def test_validate_prompts_checks_each_slot_like_validate_template(self, attack_class, prompts, error):
        with pytest.raises(ValueError, match=re.escape(error)):
            attack_class.get_adversarial_prompt_requirements().validate_prompts(prompts=prompts)
