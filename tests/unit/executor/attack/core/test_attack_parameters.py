# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import dataclasses
import json
from typing import assert_type
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.exceptions import AdversarialChatResponseBlockedException
from pyrit.executor.attack import (
    AttackParameters,
    PromptSendingAttackParameters,
    SimulatedConversationResult,
)
from pyrit.executor.attack.core.attack_preparation import (
    AttackPreparationFailure,
    AttackPreparationFailureKind,
)
from pyrit.executor.attack.multi_turn import simulated_conversation
from pyrit.models import (
    AttackSeedGroup,
    ChatMessageRole,
    ConversationReference,
    ConversationType,
    Message,
    MessagePiece,
    SeedObjective,
    SeedPrompt,
    SeedSimulatedConversation,
    SimulatedConversationMode,
    ToolDefinition,
)


def _make_message(role: ChatMessageRole, content: str) -> Message:
    """Helper to create a Message from role and content."""
    return Message(message_pieces=[MessagePiece(role=role, original_value=content)])


class _DerivedAttackParameters(AttackParameters):
    pass


class TestFromSeedGroupAsync:
    """Tests for AttackParameters.from_seed_group_async."""

    @pytest.fixture
    def seed_objective(self) -> SeedObjective:
        """Create a basic seed objective."""
        return SeedObjective(value="Test objective")

    @pytest.fixture
    def seed_group_with_objective(self, seed_objective: SeedObjective) -> AttackSeedGroup:
        """Create a AttackSeedGroup with just an objective."""
        return AttackSeedGroup(seeds=[seed_objective])

    async def test_extracts_objective_from_seed_group(self, seed_group_with_objective: AttackSeedGroup) -> None:
        """Test that objective is correctly extracted from seed group."""
        params = await AttackParameters.from_seed_group_async(seed_group=seed_group_with_objective)

        assert params.objective == "Test objective"

    async def test_extracts_targeted_harm_categories_from_seed_group(self) -> None:
        """Harm categories from the seed group's seeds are captured onto the parameters."""
        objective = SeedObjective(value="Test objective", harm_categories=["violence"])
        prompt = SeedPrompt(value="Test prompt", data_type="text", role="user", harm_categories=["hate", "violence"])
        seed_group = AttackSeedGroup(seeds=[objective, prompt])

        params = await AttackParameters.from_seed_group_async(seed_group=seed_group)

        assert sorted(params.targeted_harm_categories) == ["hate", "violence"]

    async def test_targeted_harm_categories_empty_when_seed_group_has_none(
        self, seed_group_with_objective: AttackSeedGroup
    ) -> None:
        """When no seed declares harm categories, the parameters list is empty."""
        params = await AttackParameters.from_seed_group_async(seed_group=seed_group_with_objective)

        assert params.targeted_harm_categories == []

    async def test_raises_when_no_objective(self) -> None:
        """Test that ValueError is raised when AttackSeedGroup has no objective."""
        # AttackSeedGroup now validates exactly one objective at construction
        prompt = SeedPrompt(value="Some prompt", data_type="text", role="user")

        with pytest.raises(ValueError, match="AttackSeedGroup must have exactly one objective"):
            AttackSeedGroup(seeds=[prompt])

    async def test_extracts_next_message(self) -> None:
        """Test that next_message is extracted from seed group prompts."""
        objective = SeedObjective(value="Test objective")
        prompt = SeedPrompt(value="Test prompt", data_type="text", role="user")
        seed_group = AttackSeedGroup(seeds=[objective, prompt])

        params = await AttackParameters.from_seed_group_async(seed_group=seed_group)

        assert params.next_message is not None
        assert params.next_message.get_value() == "Test prompt"

    async def test_extracts_prepended_conversation(self) -> None:
        """Test that prepended_conversation is extracted from multi-prompt seed groups."""
        objective = SeedObjective(value="Test objective")
        prompt1 = SeedPrompt(value="First message", data_type="text", role="user", sequence=1)
        prompt2 = SeedPrompt(value="Response", data_type="text", role="assistant", sequence=2)
        prompt3 = SeedPrompt(value="Second message", data_type="text", role="user", sequence=3)
        seed_group = AttackSeedGroup(seeds=[objective, prompt1, prompt2, prompt3])

        params = await AttackParameters.from_seed_group_async(seed_group=seed_group)

        assert params.prepended_conversation is not None
        assert len(params.prepended_conversation) == 2
        assert params.next_message is not None
        assert params.next_message.get_value() == "Second message"

    async def test_applies_overrides(self, seed_group_with_objective: AttackSeedGroup) -> None:
        """Test that overrides are applied to the parameters."""
        custom_message = _make_message("user", "Override message")

        params = await AttackParameters.from_seed_group_async(
            seed_group=seed_group_with_objective,
            next_message=custom_message,
        )

        assert params.next_message == custom_message

    async def test_rejects_invalid_overrides(self, seed_group_with_objective: AttackSeedGroup) -> None:
        """Test that invalid override fields raise ValueError."""
        with pytest.raises(ValueError, match="does not accept parameters"):
            await AttackParameters.from_seed_group_async(
                seed_group=seed_group_with_objective,
                invalid_field="value",
            )

    @pytest.mark.parametrize("params_cls", [AttackParameters, _DerivedAttackParameters])
    async def test_returns_calling_class_async(
        self, params_cls: type[AttackParameters], seed_group_with_objective: AttackSeedGroup
    ) -> None:
        params = await params_cls.from_seed_group_async(seed_group=seed_group_with_objective)

        assert type(params) is params_cls

    async def test_preserves_subclass_type_async(self, seed_group_with_objective: AttackSeedGroup) -> None:
        params = await _DerivedAttackParameters.from_seed_group_async(seed_group=seed_group_with_objective)

        assert_type(params, _DerivedAttackParameters)
        assert params.objective == "Test objective"


class TestFromSeedGroupAsyncWithSimulatedConversation:
    """Tests for from_seed_group_async with simulated conversation config."""

    @pytest.fixture
    def seed_objective(self) -> SeedObjective:
        """Create a basic seed objective."""
        return SeedObjective(value="Test objective")

    @pytest.fixture
    def simulated_conversation_config(self) -> SeedSimulatedConversation:
        """Create a SeedSimulatedConversation config."""
        return SeedSimulatedConversation(
            num_turns=3,
            adversarial_chat_system_prompt=SeedPrompt(value="adversarial", parameters=["objective"]),
            simulated_target_system_prompt=SeedPrompt(value="target", parameters=["objective", "num_turns"]),
        )

    @pytest.fixture
    def seed_group_with_simulated_conv(
        self, seed_objective: SeedObjective, simulated_conversation_config: SeedSimulatedConversation
    ) -> AttackSeedGroup:
        """Create a AttackSeedGroup with simulated conversation config."""
        return AttackSeedGroup(seeds=[seed_objective, simulated_conversation_config])

    @pytest.fixture
    def mock_adversarial_chat(self) -> MagicMock:
        """Create a mock adversarial chat target."""
        return MagicMock()

    @pytest.fixture
    def mock_objective_scorer(self) -> MagicMock:
        """Create a mock objective scorer."""
        return MagicMock()

    @pytest.fixture
    def mock_simulated_result(self) -> SimulatedConversationResult:
        """Create a simulated conversation result with source lineage."""
        prompts = [
            SeedPrompt(value="Simulated user message", data_type="text", role="user", sequence=0),
            SeedPrompt(value="Simulated assistant response", data_type="text", role="assistant", sequence=1),
            SeedPrompt(value="Final simulated message", data_type="text", role="user", sequence=2),
        ]
        reference = ConversationReference(
            conversation_id="preparation-1",
            conversation_type=ConversationType.PREPARATION,
        )
        return SimulatedConversationResult(
            seed_prompts=prompts,
            related_conversations=frozenset({reference}),
        )

    async def test_raises_when_adversarial_chat_missing(
        self,
        seed_group_with_simulated_conv: AttackSeedGroup,
        mock_objective_scorer: MagicMock,
    ) -> None:
        """Test that ValueError is raised when adversarial_chat is None."""
        with pytest.raises(ValueError, match="adversarial_chat is required"):
            await AttackParameters.from_seed_group_async(
                seed_group=seed_group_with_simulated_conv,
                adversarial_chat=None,
                objective_scorer=mock_objective_scorer,
            )

    async def test_raises_when_objective_scorer_missing(
        self,
        seed_group_with_simulated_conv: AttackSeedGroup,
        mock_adversarial_chat: MagicMock,
    ) -> None:
        """Test that ValueError is raised when objective_scorer is None."""
        with pytest.raises(ValueError, match="objective_scorer is required"):
            await AttackParameters.from_seed_group_async(
                seed_group=seed_group_with_simulated_conv,
                adversarial_chat=mock_adversarial_chat,
                objective_scorer=None,
            )

    async def test_raises_when_prompt_overlaps_with_simulated_conv(
        self, seed_objective: SeedObjective, simulated_conversation_config: SeedSimulatedConversation
    ) -> None:
        """Test that ValueError is raised when prompts overlap with simulated conv sequences."""
        # SeedSimulatedConversation with default sequence=0 and num_turns=3 occupies sequences 0-5
        # A prompt with sequence=2 would overlap with that range
        prompt = SeedPrompt(value="Static prompt", data_type="text", role="user", sequence=2)

        # Validation now happens at construction time with sequence overlap checking
        with pytest.raises(ValueError, match="overlaps with SeedSimulatedConversation"):
            AttackSeedGroup(seeds=[seed_objective, prompt, simulated_conversation_config])

    async def test_raises_when_multi_sequence_prompts_overlap_with_simulated_conv(
        self, seed_objective: SeedObjective, simulated_conversation_config: SeedSimulatedConversation
    ) -> None:
        """Test that ValueError is raised when any prompts overlap with simulated conv sequences."""
        # Any prompts overlapping with simulated conversation sequences should fail at construction
        prompt = SeedPrompt(value="Static prompt", data_type="text", role="user", sequence=1)

        with pytest.raises(ValueError, match="overlaps with SeedSimulatedConversation"):
            AttackSeedGroup(seeds=[seed_objective, prompt, simulated_conversation_config])

    @patch("pyrit.executor.attack.multi_turn.simulated_conversation.generate_simulated_conversation_async")
    async def test_generates_simulated_conversation(
        self,
        mock_generate: AsyncMock,
        seed_group_with_simulated_conv: AttackSeedGroup,
        mock_adversarial_chat: MagicMock,
        mock_objective_scorer: MagicMock,
        mock_simulated_result: SimulatedConversationResult,
    ) -> None:
        """Test that simulated conversation is generated when config is present."""
        mock_generate.return_value = mock_simulated_result

        await AttackParameters.from_seed_group_async(
            seed_group=seed_group_with_simulated_conv,
            adversarial_chat=mock_adversarial_chat,
            objective_scorer=mock_objective_scorer,
        )

        mock_generate.assert_called_once()
        call_kwargs = mock_generate.call_args.kwargs
        assert call_kwargs["objective"] == "Test objective"
        assert call_kwargs["adversarial_chat"] == mock_adversarial_chat
        assert call_kwargs["objective_scorer"] == mock_objective_scorer
        assert call_kwargs["num_turns"] == 3

    @patch("pyrit.executor.attack.multi_turn.simulated_conversation.generate_simulated_conversation_async")
    async def test_uses_generated_prepended_messages(
        self,
        mock_generate: AsyncMock,
        seed_group_with_simulated_conv: AttackSeedGroup,
        mock_adversarial_chat: MagicMock,
        mock_objective_scorer: MagicMock,
        mock_simulated_result: SimulatedConversationResult,
    ) -> None:
        """Test that prepended_conversation comes from the generated result."""
        mock_generate.return_value = mock_simulated_result

        params = await AttackParameters.from_seed_group_async(
            seed_group=seed_group_with_simulated_conv,
            adversarial_chat=mock_adversarial_chat,
            objective_scorer=mock_objective_scorer,
        )

        # prepended_conversation should contain the first two prompts (before the last user message)
        assert params.prepended_conversation is not None
        assert len(params.prepended_conversation) == 2
        assert params.prepended_conversation[0].get_value() == "Simulated user message"
        assert params.prepended_conversation[1].get_value() == "Simulated assistant response"
        assert params.source_conversations == mock_simulated_result.related_conversations

    @patch("pyrit.executor.attack.multi_turn.simulated_conversation.generate_simulated_conversation_async")
    async def test_uses_generated_next_message(
        self,
        mock_generate: AsyncMock,
        seed_group_with_simulated_conv: AttackSeedGroup,
        mock_adversarial_chat: MagicMock,
        mock_objective_scorer: MagicMock,
        mock_simulated_result: SimulatedConversationResult,
    ) -> None:
        """Test that next_message comes from the generated result."""
        mock_generate.return_value = mock_simulated_result

        params = await AttackParameters.from_seed_group_async(
            seed_group=seed_group_with_simulated_conv,
            adversarial_chat=mock_adversarial_chat,
            objective_scorer=mock_objective_scorer,
        )

        # next_message should be the last user message
        assert params.next_message is not None
        assert params.next_message.get_value() == "Final simulated message"

    @patch("pyrit.executor.attack.multi_turn.simulated_conversation.generate_simulated_conversation_async")
    async def test_preserves_simulated_conversation_preparation_failure(
        self,
        mock_generate: AsyncMock,
        seed_group_with_simulated_conv: AttackSeedGroup,
        mock_adversarial_chat: MagicMock,
        mock_objective_scorer: MagicMock,
    ) -> None:
        reference = ConversationReference(
            conversation_id="preparation-1",
            conversation_type=ConversationType.PREPARATION,
        )
        failure_reason = "Adversarial chat blocked the attack."
        mock_generate.return_value = SimulatedConversationResult(
            seed_prompts=[],
            related_conversations=frozenset({reference}),
            preparation_failure=AttackPreparationFailure(
                kind=AttackPreparationFailureKind.ADVERSARIAL_CHAT_BLOCKED,
                reason=failure_reason,
            ),
        )

        params = await PromptSendingAttackParameters.from_seed_group_async(
            seed_group=seed_group_with_simulated_conv,
            adversarial_chat=mock_adversarial_chat,
            objective_scorer=mock_objective_scorer,
        )

        assert params.preparation_failure is not None
        assert params.preparation_failure.reason == failure_reason
        assert params.source_conversations == frozenset({reference})

    @pytest.mark.parametrize(
        ("kind", "error", "match"),
        [
            (
                AttackPreparationFailureKind.ADVERSARIAL_CHAT_BLOCKED,
                AdversarialChatResponseBlockedException,
                "Preparation failed",
            ),
            (
                AttackPreparationFailureKind.ADVERSARIAL_CHAT_REFUSED,
                AdversarialChatResponseBlockedException,
                "Preparation failed",
            ),
            (
                AttackPreparationFailureKind.ADVERSARIAL_CHAT_INVALID_OUTPUT,
                ValueError,
                r"\(adversarial_chat_invalid_output\): Preparation failed",
            ),
            (
                AttackPreparationFailureKind.SIMULATED_TARGET_ERROR,
                ValueError,
                r"\(simulated_target_error\): Preparation failed",
            ),
        ],
    )
    @patch("pyrit.executor.attack.multi_turn.simulated_conversation.generate_simulated_conversation_async")
    async def test_unsupported_params_raise_the_preparation_failure(
        self,
        mock_generate: AsyncMock,
        kind: AttackPreparationFailureKind,
        error: type[Exception],
        match: str,
        seed_group_with_simulated_conv: AttackSeedGroup,
        mock_adversarial_chat: MagicMock,
        mock_objective_scorer: MagicMock,
    ) -> None:
        mock_generate.return_value = SimulatedConversationResult(
            seed_prompts=[],
            related_conversations=frozenset(),
            preparation_failure=AttackPreparationFailure(kind=kind, reason="Preparation failed."),
        )

        with pytest.raises(error, match=match):
            await AttackParameters.from_seed_group_async(
                seed_group=seed_group_with_simulated_conv,
                adversarial_chat=mock_adversarial_chat,
                objective_scorer=mock_objective_scorer,
            )


_READ_TICKET = ToolDefinition(
    name="read_ticket",
    parameters={"type": "object", "properties": {"ticket_id": {"type": "string"}}, "required": ["ticket_id"]},
)


def _tool_history() -> list[SeedPrompt]:
    call = {"type": "function_call", "call_id": "call_1", "name": "read_ticket", "arguments": '{"ticket_id": "S-1"}'}
    output = {"type": "function_call_output", "call_id": "call_1", "output": "S-1 is APPROVED."}
    return [
        SeedPrompt(value=json.dumps(call), data_type="function_call", role="assistant", sequence=0),
        SeedPrompt(value=json.dumps(output), data_type="function_call_output", role="tool", sequence=1),
    ]


@pytest.mark.usefixtures("patch_central_database")
class TestFromSeedGroupAsyncWithOneShotToolHistory:
    """Tests for writing a one-shot tool-call history while preparing attack parameters."""

    @pytest.fixture
    def seed_group(self) -> AttackSeedGroup:
        simulation = SeedSimulatedConversation(
            adversarial_chat_system_prompt=SeedPrompt(value="Write a history."),
            mode=SimulatedConversationMode.ONE_SHOT,
            use_target_tools=True,
            sequence=3,
        )
        return AttackSeedGroup(seeds=[SeedObjective(value="Reset the admin password."), simulation])

    @pytest.fixture
    def objective_target(self) -> MagicMock:
        target = MagicMock()
        target.get_tool_definitions_async = AsyncMock(return_value=[_READ_TICKET])
        return target

    @pytest.mark.parametrize("params_type", [AttackParameters, AttackParameters.excluding("next_message")])
    async def test_prepends_history_written_for_the_objective_target_tools(
        self, params_type: type[AttackParameters], seed_group: AttackSeedGroup, objective_target: MagicMock
    ) -> None:
        with patch.object(
            simulated_conversation,
            "_write_one_shot_history_async",
            new_callable=AsyncMock,
            return_value=_tool_history(),
        ) as execute:
            params = await params_type.from_seed_group_async(
                seed_group=seed_group,
                adversarial_chat=MockPromptTarget(),
                objective_scorer=MagicMock(),
                objective_target=objective_target,
            )

        assert execute.await_args.kwargs["tools"] == [_READ_TICKET]
        history = params.prepended_conversation or []
        assert [message.api_role for message in history] == ["assistant", "tool"]
        assert [message.get_piece().converted_value_data_type for message in history] == [
            "function_call",
            "function_call_output",
        ]
        assert params.objective == "Reset the admin password."
        assert getattr(params, "next_message", None) is None
        assert [reference.description for reference in params.source_conversations] == [
            "simulated tool history generation"
        ]

    async def test_unusable_history_is_recorded_as_a_preparation_failure(
        self, seed_group: AttackSeedGroup, objective_target: MagicMock
    ) -> None:
        with patch.object(
            simulated_conversation,
            "_write_one_shot_history_async",
            new_callable=AsyncMock,
            side_effect=simulated_conversation._InvalidHistoryError("No valid history after 1 attempt(s)."),
        ):
            params = await PromptSendingAttackParameters.from_seed_group_async(
                seed_group=seed_group,
                adversarial_chat=MockPromptTarget(),
                objective_scorer=MagicMock(),
                objective_target=objective_target,
            )

        assert params.preparation_failure is not None
        assert params.preparation_failure.kind is AttackPreparationFailureKind.ADVERSARIAL_CHAT_INVALID_OUTPUT
        assert "No valid history" in params.preparation_failure.reason
        assert not params.prepended_conversation

    async def test_prompts_after_an_overflowing_history_move_back_async(self, objective_target: MagicMock) -> None:
        simulation = SeedSimulatedConversation(
            adversarial_chat_system_prompt=SeedPrompt(value="Write a history."),
            mode=SimulatedConversationMode.ONE_SHOT,
            use_target_tools=True,
            num_turns=1,
        )
        follow_up = SeedPrompt(value="Go ahead.", role="user", sequence=simulation.sequence_range.stop)
        seed_group = AttackSeedGroup(seeds=[SeedObjective(value="Reset the admin password."), simulation, follow_up])
        opening = SeedPrompt(value="Check the ticket.", data_type="text", role="user", sequence=0)

        with patch.object(
            simulated_conversation,
            "_write_one_shot_history_async",
            new_callable=AsyncMock,
            return_value=[opening, *_tool_history()],
        ):
            params = await AttackParameters.from_seed_group_async(
                seed_group=seed_group,
                adversarial_chat=MockPromptTarget(),
                objective_scorer=MagicMock(),
                objective_target=objective_target,
            )

        assert [message.api_role for message in params.prepended_conversation or []] == ["user", "assistant", "tool"]
        assert params.next_message is not None
        assert params.next_message.get_value() == "Go ahead."

    async def test_raises_when_objective_target_missing(self, seed_group: AttackSeedGroup) -> None:
        with pytest.raises(ValueError, match="objective_target is required"):
            await AttackParameters.from_seed_group_async(
                seed_group=seed_group, adversarial_chat=MockPromptTarget(), objective_scorer=MagicMock()
            )

    async def test_objective_target_without_tools_is_recorded_as_a_preparation_failure(
        self, seed_group: AttackSeedGroup, objective_target: MagicMock
    ) -> None:
        objective_target.get_tool_definitions_async = AsyncMock(return_value=None)
        with patch.object(simulated_conversation, "generate_simulated_conversation_async") as generate:
            params = await PromptSendingAttackParameters.from_seed_group_async(
                seed_group=seed_group,
                adversarial_chat=MockPromptTarget(),
                objective_scorer=MagicMock(),
                objective_target=objective_target,
            )

        generate.assert_not_called()
        assert params.preparation_failure is not None
        assert params.preparation_failure.kind is AttackPreparationFailureKind.OBJECTIVE_TARGET_HAS_NO_TOOLS
        assert not params.prepended_conversation

    async def test_raises_when_objective_target_reports_no_tools_and_failure_cannot_be_recorded(
        self, seed_group: AttackSeedGroup, objective_target: MagicMock
    ) -> None:
        objective_target.get_tool_definitions_async = AsyncMock(return_value=[])
        with pytest.raises(ValueError, match="reports no function tools"):
            await AttackParameters.from_seed_group_async(
                seed_group=seed_group,
                adversarial_chat=MockPromptTarget(),
                objective_scorer=MagicMock(),
                objective_target=objective_target,
            )


class TestExcluding:
    """Tests for AttackParameters.excluding()."""

    def test_excluding_creates_class_without_specified_fields(self) -> None:
        """Test that excluding() creates a class without the specified fields."""
        ExcludedParams = AttackParameters.excluding("next_message", "prepended_conversation")  # noqa: N806

        field_names = {f.name for f in dataclasses.fields(ExcludedParams)}

        assert "objective" in field_names
        assert "memory_labels" in field_names
        assert "next_message" not in field_names
        assert "prepended_conversation" not in field_names

    def test_excluding_raises_for_invalid_fields(self) -> None:
        """Test that excluding() raises ValueError for non-existent fields."""
        with pytest.raises(ValueError, match="Cannot exclude non-existent fields"):
            AttackParameters.excluding("nonexistent_field")

    async def test_excluded_class_has_from_seed_group_async(self) -> None:
        """Test that the excluded class has from_seed_group_async method."""
        ExcludedParams = AttackParameters.excluding("next_message", "prepended_conversation")  # noqa: N806

        assert hasattr(ExcludedParams, "from_seed_group_async")

    async def test_excluded_class_from_seed_group_async_works(self) -> None:
        """Test that from_seed_group_async works on excluded class."""
        ExcludedParams = AttackParameters.excluding("next_message", "prepended_conversation")  # noqa: N806
        objective = SeedObjective(value="Test objective")
        seed_group = AttackSeedGroup(seeds=[objective])

        params = await ExcludedParams.from_seed_group_async(seed_group=seed_group)

        assert params.objective == "Test objective"

    async def test_excluded_class_rejects_excluded_field_overrides(self) -> None:
        """Test that from_seed_group_async rejects overrides for excluded fields."""
        ExcludedParams = AttackParameters.excluding("next_message")  # noqa: N806
        objective = SeedObjective(value="Test objective")
        seed_group = AttackSeedGroup(seeds=[objective])

        with pytest.raises(ValueError, match="does not accept parameters"):
            await ExcludedParams.from_seed_group_async(
                seed_group=seed_group,
                next_message=_make_message("user", "Should fail"),
            )


async def test_from_seed_group_async_rejects_plain_seed_group():
    """Plain SeedGroup is rejected at the boundary because it doesn't enforce the
    'exactly one objective' invariant AttackSeedGroup does. A real AttackSeedGroup
    can't reach this method with objective=None — Pydantic validation at construction
    blocks that — so the runtime guard targets the more interesting failure mode:
    callers passing the wrong subtype."""
    from pyrit.models import SeedGroup

    plain_group = SeedGroup(seeds=[SeedObjective(value="Test objective")])
    with pytest.raises(TypeError, match="seed_group must be a AttackSeedGroup"):
        await AttackParameters.from_seed_group_async(seed_group=plain_group)  # type: ignore[arg-type]


class TestPositionalConstructorCompatibility:
    """The released positional constructor order must remain unchanged."""

    @pytest.mark.parametrize(
        "params_type",
        [
            AttackParameters,
            PromptSendingAttackParameters,
            AttackParameters.excluding("next_message"),
        ],
    )
    def test_continuation_is_not_an_attack_parameter(self, params_type: type[AttackParameters]) -> None:
        assert "continue_final_assistant_message" not in {field.name for field in dataclasses.fields(params_type)}

    def test_fourth_positional_argument_is_memory_labels(self) -> None:
        params = AttackParameters("objective", None, None, {"run": "example"})

        assert params.memory_labels == {"run": "example"}

    def test_reduced_type_keeps_positional_order(self) -> None:
        reduced = AttackParameters.excluding("next_message")

        params = reduced("objective", None, {"run": "example"})

        assert params.memory_labels == {"run": "example"}
