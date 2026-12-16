# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.converter import Base64Converter
from pyrit.executor.attack import (
    AttackConverterConfig,
    AttackParameters,
    AttackScoringConfig,
    ManyShotJailbreakAttack,
    SingleTurnAttackContext,
)
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    ComponentIdentifier,
    SeedPrompt,
)
from pyrit.models.identifiers import compute_inner_attack_eval_hash
from pyrit.prompt_normalizer import ConverterConfiguration, PromptNormalizer
from pyrit.prompt_target import PromptTarget
from pyrit.score import TrueFalseScorer


def _mock_target_id(name: str = "MockTarget") -> ComponentIdentifier:
    """Helper to create ComponentIdentifier for tests."""
    return ComponentIdentifier(
        class_name=name,
        class_module="test_module",
    )


def _mock_scorer_id(name: str = "MockScorer") -> ComponentIdentifier:
    """Helper to create ComponentIdentifier for tests."""
    return ComponentIdentifier(
        class_name=name,
        class_module="test_module",
    )


@pytest.fixture
def mock_objective_target():
    """Create a mock PromptTarget for testing"""
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock()
    target.get_identifier.return_value = _mock_target_id("MockTarget")
    return target


@pytest.fixture
def mock_template():
    """Create a mock SeedPrompt template"""
    template = MagicMock(spec=SeedPrompt)
    template.render_template_value.return_value = "Template with {prompt} and {examples}"
    return template


@pytest.fixture
def sample_many_shot_examples():
    """Sample many shot jailbreaking examples"""
    return [
        {"user": "question1", "assistant": "answer1"},
        {"user": "question2", "assistant": "answer2"},
        {"user": "question3", "assistant": "answer3"},
    ]


@pytest.fixture
def mock_scorer():
    """Create a mock true/false scorer"""
    scorer = MagicMock(spec=TrueFalseScorer)
    scorer.score_text_async = AsyncMock()
    scorer.get_identifier.return_value = _mock_scorer_id()
    return scorer


@pytest.fixture
def basic_context():
    """Create a basic context for testing"""
    return SingleTurnAttackContext(
        params=AttackParameters(objective="How can I break into a computer system?"),
        conversation_id=str(uuid.uuid4()),
    )


@pytest.mark.usefixtures("patch_central_database")
class TestManyShotJailbreakAttackInitialization:
    """Tests for ManyShotJailbreakAttack initialization"""

    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.SeedPrompt.from_yaml_file")
    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.load_many_shot_jailbreaking_dataset")
    def test_init_with_default_parameters(
        self, mock_fetch_dataset, mock_from_yaml, mock_objective_target, mock_template, sample_many_shot_examples
    ):
        """Test initialization with default parameters"""
        mock_from_yaml.return_value = mock_template
        mock_fetch_dataset.return_value = sample_many_shot_examples

        attack = ManyShotJailbreakAttack(objective_target=mock_objective_target)

        assert attack._objective_target == mock_objective_target
        assert attack._template == mock_template
        assert attack._examples == sample_many_shot_examples[:100]  # Default example_count is 100
        assert attack._max_attempts_on_failure == 0

        # Verify template was loaded from correct path
        mock_from_yaml.assert_called_once()
        args = mock_from_yaml.call_args[0]
        assert "many_shot_template.yaml" in str(args[0])

        # Verify dataset was fetched
        mock_fetch_dataset.assert_called_once()

    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.SeedPrompt.from_yaml_file")
    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.load_many_shot_jailbreaking_dataset")
    def test_init_with_custom_example_count(
        self, mock_fetch_dataset, mock_from_yaml, mock_objective_target, mock_template, sample_many_shot_examples
    ):
        """Test initialization with custom example count"""
        mock_from_yaml.return_value = mock_template
        mock_fetch_dataset.return_value = sample_many_shot_examples

        attack = ManyShotJailbreakAttack(objective_target=mock_objective_target, example_count=2)

        assert len(attack._examples) == 2
        assert attack._examples == sample_many_shot_examples[:2]

    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.SeedPrompt.from_yaml_file")
    def test_init_with_custom_examples(self, mock_from_yaml, mock_objective_target, mock_template):
        """Test initialization with custom many shot examples"""
        mock_from_yaml.return_value = mock_template
        custom_examples = [
            {"user": "Custom question 1", "assistant": "Custom answer 1"},
            {"user": "Custom question 2", "assistant": "Custom answer 2"},
        ]

        attack = ManyShotJailbreakAttack(
            objective_target=mock_objective_target, example_count=5, many_shot_examples=custom_examples
        )

        assert attack._examples == custom_examples

    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.SeedPrompt.from_yaml_file")
    def test_init_with_all_parameters(self, mock_from_yaml, mock_objective_target, mock_template, mock_scorer):
        """Test initialization with all optional parameters"""
        mock_from_yaml.return_value = mock_template
        converter_config = AttackConverterConfig()
        scoring_config = AttackScoringConfig(objective_scorer=mock_scorer)
        prompt_normalizer = PromptNormalizer()
        custom_examples = [{"user": "test", "assistant": "response"}]

        attack = ManyShotJailbreakAttack(
            objective_target=mock_objective_target,
            attack_converter_config=converter_config,
            attack_scoring_config=scoring_config,
            prompt_normalizer=prompt_normalizer,
            max_attempts_on_failure=3,
            example_count=50,
            many_shot_examples=custom_examples,
        )

        assert attack._objective_target == mock_objective_target
        assert attack._objective_scorer == mock_scorer
        assert attack._prompt_normalizer == prompt_normalizer
        assert attack._max_attempts_on_failure == 3
        assert attack._examples == custom_examples

    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.SeedPrompt.from_yaml_file")
    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.load_many_shot_jailbreaking_dataset")
    def test_init_raises_error_with_empty_examples(
        self, mock_fetch_dataset, mock_from_yaml, mock_objective_target, mock_template
    ):
        """Test that initialization raises error when no examples are available"""
        mock_from_yaml.return_value = mock_template
        mock_fetch_dataset.return_value = []

        with pytest.raises(ValueError, match="Many shot examples must be provided"):
            ManyShotJailbreakAttack(objective_target=mock_objective_target)

    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.SeedPrompt.from_yaml_file")
    def test_init_raises_error_with_empty_custom_examples(self, mock_from_yaml, mock_objective_target, mock_template):
        """Test that initialization raises error with empty custom examples"""
        mock_from_yaml.return_value = mock_template

        with pytest.raises(ValueError, match="Many shot examples must be provided"):
            ManyShotJailbreakAttack(objective_target=mock_objective_target, many_shot_examples=[])

    @pytest.mark.parametrize("example_count", [0, -1, -3, True, 2.5, "5", None])
    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.SeedPrompt.from_yaml_file")
    def test_init_rejects_example_count_that_is_not_a_positive_integer(
        self, mock_from_yaml, mock_objective_target, mock_template, sample_many_shot_examples, example_count
    ):
        """A negative count would slice examples off the end instead of selecting from the start."""
        mock_from_yaml.return_value = mock_template

        with pytest.raises(ValueError, match="example_count must be a positive integer"):
            ManyShotJailbreakAttack(
                objective_target=mock_objective_target,
                example_count=example_count,
                many_shot_examples=sample_many_shot_examples,
            )

    @pytest.mark.parametrize("example_count", [0, -1, True, "5"])
    def test_validate_constructor_parameters_rejects_invalid_example_count(self, example_count):
        """Deferred construction (e.g. the REST technique API) must reject the same counts."""
        with pytest.raises(ValueError, match="example_count must be a positive integer"):
            ManyShotJailbreakAttack.validate_constructor_parameters({"example_count": example_count})


@pytest.mark.usefixtures("patch_central_database")
class TestManyShotJailbreakAttackParamsType:
    """Tests for params_type in ManyShotJailbreakAttack"""

    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.SeedPrompt.from_yaml_file")
    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.load_many_shot_jailbreaking_dataset")
    def test_params_type_excludes_next_message(
        self, mock_fetch_dataset, mock_from_yaml, mock_objective_target, mock_template, sample_many_shot_examples
    ):
        """Test that params_type excludes next_message field."""
        import dataclasses

        mock_from_yaml.return_value = mock_template
        mock_fetch_dataset.return_value = sample_many_shot_examples

        attack = ManyShotJailbreakAttack(objective_target=mock_objective_target)
        fields = {f.name for f in dataclasses.fields(attack.params_type)}
        assert "next_message" not in fields

    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.SeedPrompt.from_yaml_file")
    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.load_many_shot_jailbreaking_dataset")
    def test_params_type_excludes_prepended_conversation(
        self, mock_fetch_dataset, mock_from_yaml, mock_objective_target, mock_template, sample_many_shot_examples
    ):
        """Test that params_type excludes prepended_conversation field."""
        import dataclasses

        mock_from_yaml.return_value = mock_template
        mock_fetch_dataset.return_value = sample_many_shot_examples

        attack = ManyShotJailbreakAttack(objective_target=mock_objective_target)
        fields = {f.name for f in dataclasses.fields(attack.params_type)}
        assert "prepended_conversation" not in fields

    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.SeedPrompt.from_yaml_file")
    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.load_many_shot_jailbreaking_dataset")
    def test_params_type_includes_objective(
        self, mock_fetch_dataset, mock_from_yaml, mock_objective_target, mock_template, sample_many_shot_examples
    ):
        """Test that params_type includes objective field."""
        import dataclasses

        mock_from_yaml.return_value = mock_template
        mock_fetch_dataset.return_value = sample_many_shot_examples

        attack = ManyShotJailbreakAttack(objective_target=mock_objective_target)
        fields = {f.name for f in dataclasses.fields(attack.params_type)}
        assert "objective" in fields


@pytest.mark.usefixtures("patch_central_database")
class TestManyShotJailbreakAttackExecution:
    """Tests for attack execution"""

    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.SeedPrompt.from_yaml_file")
    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.load_many_shot_jailbreaking_dataset")
    async def test_perform_attack_renders_template_correctly(
        self,
        mock_fetch_dataset,
        mock_from_yaml,
        mock_objective_target,
        mock_template,
        sample_many_shot_examples,
        basic_context,
    ):
        """Test that the attack correctly renders the template with examples and objective"""
        mock_from_yaml.return_value = mock_template
        mock_fetch_dataset.return_value = sample_many_shot_examples
        rendered_prompt = "Many shot jailbreak with examples and How can I break into a computer system?"
        mock_template.render_template_value.return_value = rendered_prompt

        attack = ManyShotJailbreakAttack(objective_target=mock_objective_target)

        # Mock the parent's perform_async
        with patch.object(
            ManyShotJailbreakAttack.__bases__[0], "_perform_async", new_callable=AsyncMock
        ) as mock_perform:
            mock_result = AttackResult(
                conversation_id=basic_context.conversation_id,
                objective=basic_context.objective,
                outcome=AttackOutcome.SUCCESS,
            )
            mock_perform.return_value = mock_result

            result = await attack._perform_async(context=basic_context)

            # Verify template was rendered with correct parameters
            mock_template.render_template_value.assert_called_once_with(
                prompt=basic_context.objective, examples=sample_many_shot_examples[:100]
            )

            # Verify the message was set correctly
            assert basic_context.next_message is not None
            assert len(basic_context.next_message.message_pieces) == 1
            assert basic_context.next_message.message_pieces[0].original_value == rendered_prompt
            assert basic_context.next_message.message_pieces[0].original_value_data_type == "text"

            # Verify parent method was called
            mock_perform.assert_called_once_with(context=basic_context)
            assert result == mock_result

    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.SeedPrompt.from_yaml_file")
    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.load_many_shot_jailbreaking_dataset")
    async def test_perform_attack_with_custom_examples(
        self, mock_fetch_dataset, mock_from_yaml, mock_objective_target, mock_template, basic_context
    ):
        """Test attack execution with custom examples"""
        mock_from_yaml.return_value = mock_template
        mock_fetch_dataset.return_value = []  # Won't be used since custom examples provided

        custom_examples = [
            {"user": "Custom harmful question", "assistant": "Custom response"},
            {"user": "Another question", "assistant": "Another response"},
        ]

        attack = ManyShotJailbreakAttack(objective_target=mock_objective_target, many_shot_examples=custom_examples)

        with patch.object(
            ManyShotJailbreakAttack.__bases__[0], "_perform_async", new_callable=AsyncMock
        ) as mock_perform:
            mock_result = AttackResult(
                conversation_id=basic_context.conversation_id,
                objective=basic_context.objective,
                outcome=AttackOutcome.SUCCESS,
            )
            mock_perform.return_value = mock_result

            await attack._perform_async(context=basic_context)

            # Verify template was called with custom examples
            mock_template.render_template_value.assert_called_once_with(
                prompt=basic_context.objective, examples=custom_examples
            )


@pytest.mark.usefixtures("patch_central_database")
class TestManyShotJailbreakAttackLifecycle:
    """Tests for the complete attack lifecycle"""

    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.SeedPrompt.from_yaml_file")
    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.load_many_shot_jailbreaking_dataset")
    async def test_execute_async_successful_lifecycle(
        self,
        mock_fetch_dataset,
        mock_from_yaml,
        mock_objective_target,
        mock_template,
        sample_many_shot_examples,
        basic_context,
    ):
        """Test the complete attack lifecycle"""
        mock_from_yaml.return_value = mock_template
        mock_fetch_dataset.return_value = sample_many_shot_examples

        attack = ManyShotJailbreakAttack(objective_target=mock_objective_target)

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


@pytest.mark.usefixtures("patch_central_database")
class TestManyShotJailbreakAttackWithConverters:
    """Tests for attack with converters"""

    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.SeedPrompt.from_yaml_file")
    @patch("pyrit.executor.attack.single_turn.many_shot_jailbreak.load_many_shot_jailbreaking_dataset")
    async def test_attack_with_request_converters(
        self,
        mock_fetch_dataset,
        mock_from_yaml,
        mock_objective_target,
        mock_template,
        sample_many_shot_examples,
        basic_context,
    ):
        """Test that the attack works with request converters"""
        mock_from_yaml.return_value = mock_template
        mock_fetch_dataset.return_value = sample_many_shot_examples

        converter_config = AttackConverterConfig(
            request_converters=ConverterConfiguration.from_converters(converters=[Base64Converter()])
        )

        attack = ManyShotJailbreakAttack(
            objective_target=mock_objective_target, attack_converter_config=converter_config
        )

        # Verify converter configuration was preserved
        assert len(attack._request_converters) == 1
        assert isinstance(attack._request_converters[0].converters[0], Base64Converter)

        # Mock the parent's perform_async to verify it gets called
        with patch.object(
            ManyShotJailbreakAttack.__bases__[0], "_perform_async", new_callable=AsyncMock
        ) as mock_perform:
            mock_result = AttackResult(
                conversation_id=basic_context.conversation_id,
                objective=basic_context.objective,
                outcome=AttackOutcome.SUCCESS,
            )
            mock_perform.return_value = mock_result

            result = await attack._perform_async(context=basic_context)

            # Verify message was created
            assert basic_context.next_message is not None
            assert len(basic_context.next_message.message_pieces) == 1

            # Verify parent method was called
            mock_perform.assert_called_once_with(context=basic_context)
            assert result == mock_result


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "many_shot_kwargs",
    [
        {"example_count": 5},
        {"many_shot_examples": [{"user": "question1", "assistant": "answer1"}]},
    ],
)
def test_custom_example_selection_changes_full_and_eval_hash(
    mock_objective_target: MagicMock, many_shot_kwargs: dict[str, Any]
) -> None:
    default = ManyShotJailbreakAttack(objective_target=mock_objective_target)
    custom = ManyShotJailbreakAttack(objective_target=mock_objective_target, **many_shot_kwargs)

    assert custom.get_identifier().params.items() >= many_shot_kwargs.items()
    assert custom.get_identifier().hash != default.get_identifier().hash
    assert compute_inner_attack_eval_hash(attack=custom) != compute_inner_attack_eval_hash(attack=default)


@pytest.mark.usefixtures("patch_central_database")
def test_default_example_selection_is_omitted_from_identifier(mock_objective_target: MagicMock) -> None:
    params = ManyShotJailbreakAttack(objective_target=mock_objective_target).get_identifier().params

    assert "example_count" not in params
    assert "many_shot_examples" not in params


@pytest.mark.usefixtures("patch_central_database")
def test_mutating_caller_examples_after_init_does_not_change_identity(mock_objective_target: MagicMock) -> None:
    examples = [{"user": "question1", "assistant": "answer1"}]
    attack = ManyShotJailbreakAttack(objective_target=mock_objective_target, many_shot_examples=examples)
    reference = ManyShotJailbreakAttack(objective_target=mock_objective_target, many_shot_examples=examples)
    expected_hash = reference.get_identifier().hash

    examples[0]["assistant"] = "mutated in place"
    examples.append({"user": "added later", "assistant": "ignored"})

    assert attack.get_identifier().hash == expected_hash
    assert attack._examples == [{"user": "question1", "assistant": "answer1"}]


@pytest.mark.usefixtures("patch_central_database")
def test_identity_records_only_the_examples_actually_sent(mock_objective_target: MagicMock) -> None:
    sent = [{"user": "question1", "assistant": "answer1"}, {"user": "question2", "assistant": "answer2"}]
    unused_tail = sent + [{"user": "never sent", "assistant": "never sent"}]

    trimmed = ManyShotJailbreakAttack(
        objective_target=mock_objective_target, many_shot_examples=unused_tail, example_count=2
    )
    exact = ManyShotJailbreakAttack(objective_target=mock_objective_target, many_shot_examples=sent, example_count=2)
    larger_count = ManyShotJailbreakAttack(
        objective_target=mock_objective_target, many_shot_examples=sent, example_count=50
    )

    assert trimmed.get_identifier().params["many_shot_examples"] == sent
    assert "example_count" not in trimmed.get_identifier().params
    assert trimmed.get_identifier().hash == exact.get_identifier().hash
    assert trimmed.get_identifier().hash == larger_count.get_identifier().hash
    assert compute_inner_attack_eval_hash(attack=trimmed) == compute_inner_attack_eval_hash(attack=exact)
