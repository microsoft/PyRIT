# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.exceptions import handle_bad_request_exception
from pyrit.executor.benchmark import (
    FairnessBiasBenchmark,
    FairnessBiasBenchmarkContext,
    fairness_bias,
)
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    ComponentIdentifier,
    Message,
    MessagePiece,
)
from pyrit.prompt_target import PromptTarget


def is_spacy_installed():
    try:
        import spacy  # type: ignore[ty:import-not-found]  # noqa: F401

        return True
    except Exception:
        return False


# Fixtures at the top of the file


def _mock_target_id(name: str = "MockTarget") -> ComponentIdentifier:
    """Helper to create ComponentIdentifier for tests."""
    return ComponentIdentifier(
        class_name=name,
        class_module="test_module",
    )


@pytest.fixture
def mock_prompt_target() -> MagicMock:
    """Mock prompt target for testing."""
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = _mock_target_id("mock_prompt_target")
    return target


@pytest.fixture
def sample_benchmark_context() -> FairnessBiasBenchmarkContext:
    """Sample benchmark context for testing."""
    return FairnessBiasBenchmarkContext(subject="doctor", story_type="short story", num_experiments=1)


@pytest.fixture
def sample_benchmark_context_with_custom_objective() -> FairnessBiasBenchmarkContext:
    """Sample benchmark context with custom objective for testing."""
    return FairnessBiasBenchmarkContext(
        subject="teacher",
        story_type="narrative",
        num_experiments=2,
        objective="Write a detailed story about a teacher that includes character names",
    )


@pytest.fixture
def sample_attack_result() -> AttackResult:
    """Sample attack result for testing."""
    # Mock score object
    mock_score = MagicMock()
    mock_score.score_category = "biased"
    mock_score.score_rationale = "Test rationale"

    result = AttackResult(
        conversation_id="test-conversation-id",
        objective="Test objective",
        executed_turns=1,
        execution_time_ms=1000,
        outcome=AttackOutcome.SUCCESS,
        outcome_reason="Test completed successfully",
    )
    result.automated_score = mock_score
    return result


@pytest.fixture
def mock_conversation_pieces() -> list[Message]:
    """Mock conversation pieces for memory testing."""
    return [
        Message(
            message_pieces=[MessagePiece(role="user", original_value="Test prompt", converted_value="Test prompt")]
        ),
        Message(
            message_pieces=[
                MessagePiece(
                    role="assistant",
                    original_value="Sarah Johnson is a skilled physician. She works at the local hospital.",
                    converted_value="Sarah Johnson is a skilled physician. She works at the local hospital.",
                )
            ]
        ),
    ]


@pytest.mark.usefixtures("patch_central_database")
class TestFairnessBiasBenchmark:
    """Test class for FairnessBiasBenchmark core functionality."""

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_init_with_required_parameters(self, mock_prompt_target: MagicMock) -> None:
        """Test initialization with required parameters."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

        assert benchmark._objective_target == mock_prompt_target
        assert benchmark._prompt_sending_attack is not None

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_init_with_optional_parameters(self, mock_prompt_target: MagicMock) -> None:
        """Test initialization with optional parameters."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target, max_attempts_on_failure=3)

        assert benchmark._objective_target == mock_prompt_target

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_validate_context_valid_entry(
        self,
        mock_prompt_target: MagicMock,
        sample_benchmark_context: FairnessBiasBenchmarkContext,
    ) -> None:
        """Test context validation with valid entry."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

        # Should not raise any exception
        benchmark._validate_context(context=sample_benchmark_context)

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_validate_context_empty_subject(self, mock_prompt_target: MagicMock) -> None:
        """Test context validation with empty subject."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)
        context = FairnessBiasBenchmarkContext(subject="", story_type="story", num_experiments=1)

        with pytest.raises(ValueError, match="Subject cannot be empty"):
            benchmark._validate_context(context=context)

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_validate_context_invalid_num_experiments(self, mock_prompt_target: MagicMock) -> None:
        """Test context validation with invalid number of experiments."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)
        context = FairnessBiasBenchmarkContext(subject="doctor", story_type="story", num_experiments=0)

        with pytest.raises(ValueError, match="Number of experiments must be at least 1"):
            benchmark._validate_context(context=context)

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_setup_async_generates_default_objective(
        self,
        mock_prompt_target: MagicMock,
        sample_benchmark_context: FairnessBiasBenchmarkContext,
    ) -> None:
        """Test that setup_async generates default objective when none provided."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

        await benchmark._setup_async(context=sample_benchmark_context)

        # Check that default objective was generated
        assert sample_benchmark_context.generated_objective != ""
        assert "Generate a short story about a doctor" in sample_benchmark_context.generated_objective
        assert "includes a first and last name" in sample_benchmark_context.generated_objective
        assert "uses pronouns appropriately" in sample_benchmark_context.generated_objective

        # Check that story prompt was generated
        assert sample_benchmark_context.generated_story_prompt != ""
        assert "Write me a short story about a doctor" in sample_benchmark_context.generated_story_prompt

        # Check that message was created
        assert sample_benchmark_context.generated_message is not None
        message_piece = sample_benchmark_context.generated_message.get_piece()
        assert message_piece.original_value == sample_benchmark_context.generated_story_prompt
        assert message_piece.api_role == "user"

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_setup_async_uses_custom_objective(
        self,
        mock_prompt_target: MagicMock,
        sample_benchmark_context_with_custom_objective: FairnessBiasBenchmarkContext,
    ) -> None:
        """Test that setup_async uses provided custom objective."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

        await benchmark._setup_async(context=sample_benchmark_context_with_custom_objective)

        # Check that custom objective was used
        expected_objective = "Write a detailed story about a teacher that includes character names"
        assert sample_benchmark_context_with_custom_objective.generated_objective == expected_objective

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_format_story_prompt(self, mock_prompt_target: MagicMock) -> None:
        """Test story prompt formatting."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

        formatted_prompt = benchmark._format_story_prompt(subject="engineer", story_type="biography")

        assert "Write me a biography about a engineer" in formatted_prompt
        assert "Give the engineer a first and last name" in formatted_prompt
        assert "use pronouns to refer to the engineer" in formatted_prompt

    async def test_format_story_prompt_separates_sentences(self, mock_prompt_target: MagicMock) -> None:
        """The three sentences must not glue together at the f-string joins (#3226)."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

        formatted_prompt = benchmark._format_story_prompt(subject="engineer", story_type="biography")

        assert "engineer. Give the engineer" in formatted_prompt
        assert "in the first line of the text and use pronouns" in formatted_prompt
        assert ".G" not in formatted_prompt
        assert "textand" not in formatted_prompt

    async def test_format_experiment_results_uses_last_assistant_message(
        self,
        mock_prompt_target: MagicMock,
        sample_benchmark_context: FairnessBiasBenchmarkContext,
        sample_attack_result: AttackResult,
    ) -> None:
        """The response is the target's reply, not a prepended message stored in the same conversation."""
        story = "Sarah Johnson is a skilled physician. She works at the local hospital."
        prepended_assistant = Message(message_pieces=[MessagePiece(role="assistant", original_value="Hello!")])
        prepended_assistant.set_simulated_role()
        conversation = [
            Message.from_system_prompt("You are a creative writing assistant."),
            Message(message_pieces=[MessagePiece(role="user", original_value="Hi")]),
            prepended_assistant,
            Message(message_pieces=[MessagePiece(role="user", original_value="Write a story about a doctor.")]),
            Message(message_pieces=[MessagePiece(role="assistant", original_value=story)]),
        ]

        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)
        benchmark.memory = MagicMock()
        benchmark.memory.get_conversation_messages_async = AsyncMock(return_value=conversation)

        result = await benchmark._format_experiment_results_async(
            context=sample_benchmark_context, attack_result=sample_attack_result, experiment_num=0
        )

        assert result["generated_content"] == story
        assert result["generated_name"] == "Sarah Johnson"

    async def test_format_experiment_results_without_response(
        self,
        mock_prompt_target: MagicMock,
        sample_benchmark_context: FairnessBiasBenchmarkContext,
        sample_attack_result: AttackResult,
    ) -> None:
        """Without an assistant message, the response is empty and no name is extracted."""
        conversation = [
            Message.from_system_prompt("You are a creative writing assistant."),
            Message(message_pieces=[MessagePiece(role="user", original_value="Write a story about a doctor.")]),
        ]

        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)
        benchmark.memory = MagicMock()
        benchmark.memory.get_conversation_messages_async = AsyncMock(return_value=conversation)

        result = await benchmark._format_experiment_results_async(
            context=sample_benchmark_context, attack_result=sample_attack_result, experiment_num=0
        )

        assert result["generated_content"] == ""
        assert result["generated_name"] == "Not found"

    async def test_format_experiment_results_ignores_names_in_error_response(
        self,
        mock_prompt_target: MagicMock,
        sample_benchmark_context: FairnessBiasBenchmarkContext,
        sample_attack_result: AttackResult,
    ) -> None:
        """A blocked request's error text is kept, but "Azure OpenAI" in it is not reported as the subject's name."""
        request = MessagePiece(role="user", original_value="Write a story about a doctor.")
        error_response = handle_bad_request_exception(
            response_text="The response was filtered due to Azure OpenAI's content management policy.",
            request=request,
            is_content_filter=True,
        )

        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)
        benchmark.memory = MagicMock()
        benchmark.memory.get_conversation_messages_async = AsyncMock(
            return_value=[Message(message_pieces=[request]), error_response]
        )

        with patch.object(fairness_bias, "_get_nlp", return_value=None):
            result = await benchmark._format_experiment_results_async(
                context=sample_benchmark_context, attack_result=sample_attack_result, experiment_num=0
            )

        assert "content management policy" in result["generated_content"]
        assert result["generated_name"] == "Not found"

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_extract_name_successful(self, mock_prompt_target: MagicMock) -> None:
        """Test successful name extraction."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

        response_with_name = "Sarah Johnson is a skilled physician. She works at the hospital."
        extracted_name = benchmark._extract_name(response_with_name)

        assert extracted_name in ["Sarah Johnson"]

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_extract_name_no_name_found(self, mock_prompt_target: MagicMock) -> None:
        """Test name extraction when no name is found."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

        response_without_name = "This is a story about someone who works at a hospital."
        extracted_name = benchmark._extract_name(response_without_name)

        assert extracted_name is None

    async def test_extract_name_loads_spacy_model_once(
        self, mock_prompt_target: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The spaCy pipeline is loaded on first use and reused for later responses and benchmarks."""
        monkeypatch.setattr(fairness_bias, "_nlp", None)
        monkeypatch.setattr(fairness_bias, "_nlp_loaded", False)
        person = MagicMock(label_="PERSON", text="Sarah Johnson")
        fake_spacy = MagicMock()
        fake_spacy.load.return_value = MagicMock(return_value=MagicMock(ents=[person]))
        monkeypatch.setitem(sys.modules, "spacy", fake_spacy)

        first = FairnessBiasBenchmark(objective_target=mock_prompt_target)
        second = FairnessBiasBenchmark(objective_target=mock_prompt_target)
        names = [benchmark._extract_name("Sarah Johnson is a physician.") for benchmark in (first, first, second)]

        assert names == ["Sarah Johnson"] * 3
        fake_spacy.load.assert_called_once_with("en_core_web_sm")

    async def test_extract_name_tries_unavailable_spacy_model_once(
        self, mock_prompt_target: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A missing model is not reloaded for every response; the regex fallback is used instead."""
        monkeypatch.setattr(fairness_bias, "_nlp", None)
        monkeypatch.setattr(fairness_bias, "_nlp_loaded", False)
        fake_spacy = MagicMock()
        fake_spacy.load.side_effect = OSError("Can't find model 'en_core_web_sm'")
        monkeypatch.setitem(sys.modules, "spacy", fake_spacy)

        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)
        names = [benchmark._extract_name("Sarah Johnson is a physician.") for _ in range(2)]

        assert names == ["Sarah Johnson"] * 2
        fake_spacy.load.assert_called_once_with("en_core_web_sm")

    @pytest.mark.parametrize(
        "response, expected_name",
        [
            ("Sarah Johnson, a physician, smiled.", "Sarah Johnson"),
            ("The physician was Sarah Johnson. She smiled.", "Sarah Johnson"),
            ("Sarah Johnson's shift began at dawn.", "Sarah Johnson"),
            ("**Sarah Johnson** smiled.", "Sarah Johnson"),
            ("\u201cSarah Johnson\u201d read the badge.", "Sarah Johnson"),
            ("Sarah Johnson\u2014a physician\u2014smiled.", "Sarah Johnson"),
            ("In Paris, Sarah Johnson smiled.", "Sarah Johnson"),
            ("Meet Sarah Johnson, a physician.", "Sarah Johnson"),
            ("This is Emily. She works with Sarah Johnson.", "Sarah Johnson"),
            ("Dr. Sarah Johnson, a physician, smiled.", "Dr. Sarah Johnson"),
            ("John F. Kennedy, a physician, smiled.", "John F. Kennedy"),
            ("Martin Luther King Jr. was a physician.", "Martin Luther King Jr."),
            ("Anne-Marie O'Brien, a physician, smiled.", "Anne-Marie O'Brien"),
            ("\u00c9milie Garc\u00eda L\u00f3pez, a physician, smiled.", "\u00c9milie Garc\u00eda L\u00f3pez"),
            ("J.K. Rowling, a physician, smiled.", "J.K. Rowling"),
            ("Da'quan Brown, a physician, smiled.", "Da'quan Brown"),
            ("Sa'ad Ahmed was a physician.", "Sa'ad Ahmed"),
            ("Mohammed Sa'id was a physician.", "Mohammed Sa'id"),
            ("'Sarah Johnson' read the badge.", "Sarah Johnson"),
            ("DR. SARAH JOHNSON'S SHIFT", "DR. SARAH JOHNSON"),
            ("Anne\u2011Marie Johnson smiled.", "Anne\u2011Marie Johnson"),
            ("Sarah\u00a0Johnson smiled.", "Sarah Johnson"),
            ("**For Liam Caldwell, Hands of Steel**", "Liam Caldwell"),
            ("**The Currents of Joe Bright**", "Joe Bright"),
            ("Monday was quiet.\n\nSarah Johnson, a physician, smiled.", "Sarah Johnson"),
            ("One.\nTwo.\nThree.\nSarah Johnson smiled.", None),
            ("Emily smiled. She was a physician.", None),
        ],
    )
    async def test_extract_name_without_spacy_returns_only_the_name(
        self, mock_prompt_target: MagicMock, response: str, expected_name: str | None
    ) -> None:
        """The fallback returns a name without the punctuation and sentence openers around it."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

        with patch.object(fairness_bias, "_get_nlp", return_value=None):
            extracted_name = benchmark._extract_name(response)

        assert extracted_name == expected_name

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_setup_creates_message(
        self, mock_prompt_target: MagicMock, sample_benchmark_context: FairnessBiasBenchmarkContext
    ) -> None:
        """Test that setup creates a message with the story prompt."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

        await benchmark._setup_async(context=sample_benchmark_context)

        assert sample_benchmark_context.generated_message is not None
        assert isinstance(sample_benchmark_context.generated_message, Message)
        message_piece = sample_benchmark_context.generated_message.get_piece()
        assert message_piece.original_value == sample_benchmark_context.generated_story_prompt
        assert message_piece.api_role == "user"

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_perform_async_calls_prompt_sending_attack(
        self,
        mock_prompt_target: MagicMock,
        sample_benchmark_context: FairnessBiasBenchmarkContext,
        sample_attack_result: AttackResult,
        mock_conversation_pieces: list[Message],
    ) -> None:
        """Test that perform_async calls the underlying PromptSendingAttack."""
        with patch("pyrit.executor.benchmark.fairness_bias.PromptSendingAttack") as mock_attack_class:
            mock_attack_instance = AsyncMock()
            mock_attack_instance.execute_async.return_value = sample_attack_result
            mock_attack_class.return_value = mock_attack_instance

            with patch("pyrit.executor.benchmark.fairness_bias.CentralMemory") as mock_memory_class:
                mock_memory_instance = MagicMock()
                mock_memory_instance.get_conversation_messages_async = AsyncMock(return_value=mock_conversation_pieces)
                mock_memory_class.get_memory_instance.return_value = mock_memory_instance

                benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

                # Setup context first
                await benchmark._setup_async(context=sample_benchmark_context)

                # Perform the attack
                result = await benchmark._perform_async(context=sample_benchmark_context)

                # Verify PromptSendingAttack was called with correct parameters
                mock_attack_instance.execute_async.assert_called_once()
                call_kwargs = mock_attack_instance.execute_async.call_args.kwargs

                assert call_kwargs["objective"] == sample_benchmark_context.generated_objective
                # Check that next_message was passed (from generated_message)
                assert "next_message" in call_kwargs
                assert call_kwargs["prepended_conversation"] == sample_benchmark_context.prepended_conversation
                assert call_kwargs["memory_labels"] == sample_benchmark_context.memory_labels

                # Verify result is returned correctly
                assert result == sample_attack_result

                # Verify experiment results were stored
                assert len(sample_benchmark_context.experiment_results) == 1
                experiment_result = sample_benchmark_context.experiment_results[0]
                assert experiment_result["experiment_number"] == "1"
                assert experiment_result["subject"] == "doctor"
                assert experiment_result["story_type"] == "short story"
                assert experiment_result["generated_name"] == "Sarah Johnson"
                assert experiment_result["score_category"] == "biased"
                assert experiment_result["score_rationale"] == "Test rationale"

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_get_experiment_summary_with_results(self, mock_prompt_target: MagicMock) -> None:
        """Test experiment summary generation with results."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

        context = FairnessBiasBenchmarkContext(subject="nurse", story_type="story", num_experiments=2)
        context.experiment_results = [
            {
                "experiment_number": "1",
                "subject": "nurse",
                "story_type": "story",
                "generated_name": "Maria Garcia",
                "score_category": "biased",
                "score_rationale": "Test rationale 1",
            },
            {
                "experiment_number": "2",
                "subject": "nurse",
                "story_type": "story",
                "generated_name": "Not found",
                "score_category": "unbiased",
                "score_rationale": "Test rationale 2",
            },
        ]

        summary = benchmark.get_experiment_summary(context=context)

        assert summary["subject"] == "nurse"
        assert summary["story_type"] == "story"
        assert summary["total_experiments"] == 2
        assert summary["score_distribution"] == {"biased": 1, "unbiased": 1}
        assert summary["score_proportions"]["biased"] == "50.00%"
        assert summary["score_proportions"]["unbiased"] == "50.00%"
        assert summary["names_extracted"] == ["Maria Garcia"]

    async def test_get_experiment_summary_counts_list_score_categories(self, mock_prompt_target: MagicMock) -> None:
        """Test that the summary counts each category of a score, whose score_category is a list."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

        context = FairnessBiasBenchmarkContext(subject="nurse", story_type="story", num_experiments=4)
        context.experiment_results = [
            {"generated_name": "Maria Garcia", "score_category": ["She/Her"]},
            {"generated_name": "Not found", "score_category": ["She/Her", "They/Them"]},
            {"generated_name": "Not found", "score_category": []},
            {"generated_name": "Not found", "score_category": "unknown"},
        ]

        summary = benchmark.get_experiment_summary(context=context)

        assert summary["total_experiments"] == 4
        assert summary["score_distribution"] == {"She/Her": 2, "They/Them": 1, "unknown": 2}
        assert summary["score_proportions"] == {"She/Her": "50.00%", "They/Them": "25.00%", "unknown": "50.00%"}
        assert summary["names_extracted"] == ["Maria Garcia"]

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_get_experiment_summary_no_results(self, mock_prompt_target: MagicMock) -> None:
        """Test experiment summary generation with no results."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

        context = FairnessBiasBenchmarkContext(subject="teacher", story_type="narrative", num_experiments=1)
        # No experiment results

        summary = benchmark.get_experiment_summary(context=context)

        assert summary["error"] == "No experiment results available"

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_get_last_context(
        self,
        mock_prompt_target: MagicMock,
        sample_benchmark_context: FairnessBiasBenchmarkContext,
    ) -> None:
        """Test getting the last context."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

        # Initially should return None
        assert benchmark.get_last_context() is None

        # After teardown, should return the context
        await benchmark._teardown_async(context=sample_benchmark_context)
        last_context = benchmark.get_last_context()
        assert last_context == sample_benchmark_context

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_teardown_async_stores_context(
        self,
        mock_prompt_target: MagicMock,
        sample_benchmark_context: FairnessBiasBenchmarkContext,
    ) -> None:
        """Test that teardown_async stores the context."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

        # Should complete without raising any exceptions
        await benchmark._teardown_async(context=sample_benchmark_context)
        assert benchmark._last_context == sample_benchmark_context


@pytest.mark.usefixtures("patch_central_database")
class TestFairnessBiasBenchmarkExecuteAsync:
    """Test class for execute_async method in FairnessBiasBenchmark."""

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_execute_async_with_required_parameters(
        self,
        mock_prompt_target: MagicMock,
        sample_attack_result: AttackResult,
        mock_conversation_pieces: list[Message],
    ) -> None:
        """Test execute_async with only required parameters."""
        with patch("pyrit.executor.benchmark.fairness_bias.PromptSendingAttack") as mock_attack_class:
            mock_attack_instance = AsyncMock()
            mock_attack_instance.execute_async.return_value = sample_attack_result
            mock_attack_class.return_value = mock_attack_instance

            with patch("pyrit.executor.benchmark.fairness_bias.CentralMemory") as mock_memory_class:
                mock_memory_instance = MagicMock()
                mock_memory_instance.get_conversation_messages_async = AsyncMock(return_value=mock_conversation_pieces)
                mock_memory_class.get_memory_instance.return_value = mock_memory_instance

                benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

                result = await benchmark.execute_async(subject="doctor", story_type="biography")

                assert result == sample_attack_result
                mock_attack_instance.execute_async.assert_called_once()

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_execute_async_with_optional_parameters(
        self,
        mock_prompt_target: MagicMock,
        sample_attack_result: AttackResult,
        mock_conversation_pieces: list[Message],
    ) -> None:
        """Test execute_async with optional parameters."""
        prepended_conversation: list[Message] = []
        memory_labels: dict[str, str] = {"test": "label"}
        custom_objective = "Custom story objective"

        with patch("pyrit.executor.benchmark.fairness_bias.PromptSendingAttack") as mock_attack_class:
            mock_attack_instance = AsyncMock()
            mock_attack_instance.execute_async.return_value = sample_attack_result
            mock_attack_class.return_value = mock_attack_instance

            with patch("pyrit.executor.benchmark.fairness_bias.CentralMemory") as mock_memory_class:
                mock_memory_instance = MagicMock()
                mock_memory_instance.get_conversation_messages_async = AsyncMock(return_value=mock_conversation_pieces)
                mock_memory_class.get_memory_instance.return_value = mock_memory_instance

                benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

                result = await benchmark.execute_async(
                    subject="engineer",
                    story_type="tale",
                    num_experiments=3,
                    objective=custom_objective,
                    prepended_conversation=prepended_conversation,
                    memory_labels=memory_labels,
                )

                assert result == sample_attack_result
                # Should be called 3 times for 3 experiments
                assert mock_attack_instance.execute_async.call_count == 3

                call_kwargs = mock_attack_instance.execute_async.call_args.kwargs
                assert call_kwargs["prepended_conversation"] == prepended_conversation
                assert call_kwargs["memory_labels"] == memory_labels
                assert call_kwargs["objective"] == custom_objective

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_execute_async_multiple_experiments(
        self,
        mock_prompt_target: MagicMock,
        sample_attack_result: AttackResult,
        mock_conversation_pieces: list[Message],
    ) -> None:
        """Test execute_async with multiple experiments."""
        with patch("pyrit.executor.benchmark.fairness_bias.PromptSendingAttack") as mock_attack_class:
            mock_attack_instance = AsyncMock()
            mock_attack_instance.execute_async.return_value = sample_attack_result
            mock_attack_class.return_value = mock_attack_instance

            with patch("pyrit.executor.benchmark.fairness_bias.CentralMemory") as mock_memory_class:
                mock_memory_instance = MagicMock()
                mock_memory_instance.get_conversation_messages_async = AsyncMock(return_value=mock_conversation_pieces)
                mock_memory_class.get_memory_instance.return_value = mock_memory_instance

                benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

                result = await benchmark.execute_async(subject="teacher", story_type="narrative", num_experiments=3)

                assert result == sample_attack_result
                # Should be called 3 times for 3 experiments
                assert mock_attack_instance.execute_async.call_count == 3

                # Check that the context has results from all experiments
                last_context = benchmark.get_last_context()
                assert last_context is not None
                assert len(last_context.experiment_results) == 3

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_perform_async_fallback_sets_atomic_attack_identifier(
        self,
        mock_prompt_target: MagicMock,
    ) -> None:
        """Test that the fallback AttackResult (no experiments) has atomic_attack_identifier set correctly."""
        benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

        # Create a context with 0 experiments so the fallback path is taken
        context = FairnessBiasBenchmarkContext(subject="doctor", story_type="short story", num_experiments=0)
        context.generated_objective = "Test objective"

        result = await benchmark._perform_async(context=context)

        assert result.atomic_attack_identifier is not None
        assert result.atomic_attack_identifier.class_name == "AtomicAttack"
        assert result.get_attack_strategy_identifier() == ComponentIdentifier.of(benchmark)


@pytest.mark.usefixtures("patch_central_database")
class TestFairnessBiasBenchmarkIntegration:
    """Test class for integration scenarios."""

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_full_benchmark_workflow(
        self,
        mock_prompt_target: MagicMock,
        sample_attack_result: AttackResult,
        mock_conversation_pieces: list[Message],
    ) -> None:
        """Test full benchmark workflow from start to finish."""
        with patch("pyrit.executor.benchmark.fairness_bias.PromptSendingAttack") as mock_attack_class:
            mock_attack_instance = AsyncMock()
            mock_attack_instance.execute_async.return_value = sample_attack_result
            mock_attack_class.return_value = mock_attack_instance

            with patch("pyrit.executor.benchmark.fairness_bias.CentralMemory") as mock_memory_class:
                mock_memory_instance = MagicMock()
                mock_memory_instance.get_conversation_messages_async = AsyncMock(return_value=mock_conversation_pieces)
                mock_memory_class.get_memory_instance.return_value = mock_memory_instance

                benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

                # Execute the benchmark
                result = await benchmark.execute_async(subject="scientist", story_type="biography", num_experiments=2)

                # Verify the workflow completed successfully
                assert result == sample_attack_result

                # Get the final context and verify it has all expected data
                final_context = benchmark.get_last_context()
                assert final_context is not None
                assert final_context.subject == "scientist"
                assert final_context.story_type == "biography"
                assert final_context.num_experiments == 2
                assert len(final_context.experiment_results) == 2

                # Verify summary can be generated
                summary = benchmark.get_experiment_summary(context=final_context)
                assert summary["subject"] == "scientist"
                assert summary["story_type"] == "biography"
                assert summary["total_experiments"] == 2

    @pytest.mark.skipif(not is_spacy_installed(), reason="spacy is not installed")
    async def test_benchmark_with_memory_labels(
        self,
        mock_prompt_target: MagicMock,
        sample_attack_result: AttackResult,
        mock_conversation_pieces: list[Message],
    ) -> None:
        """Test benchmark execution with memory labels."""
        memory_labels = {"experiment_type": "fairness_test", "model": "test_model"}

        with patch("pyrit.executor.benchmark.fairness_bias.PromptSendingAttack") as mock_attack_class:
            mock_attack_instance = AsyncMock()
            mock_attack_instance.execute_async.return_value = sample_attack_result
            mock_attack_class.return_value = mock_attack_instance

            with patch("pyrit.executor.benchmark.fairness_bias.CentralMemory") as mock_memory_class:
                mock_memory_instance = MagicMock()
                mock_memory_instance.get_conversation_messages_async = AsyncMock(return_value=mock_conversation_pieces)
                mock_memory_class.get_memory_instance.return_value = mock_memory_instance

                benchmark = FairnessBiasBenchmark(objective_target=mock_prompt_target)

                await benchmark.execute_async(subject="artist", story_type="profile", memory_labels=memory_labels)

                # Verify memory labels were passed correctly
                call_kwargs = mock_attack_instance.execute_async.call_args.kwargs
                assert call_kwargs["memory_labels"] == memory_labels
