# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the SeedGroup and AttackSeedGroup classes."""

import copy
import uuid
from typing import Any

import pytest

from pyrit.models import (
    AttackSeedGroup,
    AttackTechniqueSeedGroup,
    MessagePiece,
    RequestTraceContext,
    SeedDataset,
    SeedGroup,
    SeedObjective,
    SeedPrompt,
    SeedSimulatedConversation,
)

# =============================================================================
# SeedGroup Tests
# =============================================================================


@pytest.mark.parametrize("has_next_message", [False, True])
def test_seed_extraction_marks_only_history_and_preserves_seed_metadata(has_next_message: bool) -> None:
    prompts = [
        SeedPrompt(value="Instructions", role="system", sequence=0),
        SeedPrompt(value="Earlier request", role="user", sequence=1),
        SeedPrompt(
            value='{"call_id":"c","name":"lookup","arguments":"{}"}',
            role="assistant",
            data_type="function_call",
            sequence=2,
        ),
        SeedPrompt(
            value='{"call_id":"c","output":"result"}', role="tool", data_type="function_call_output", sequence=3
        ),
    ]
    if has_next_message:
        prompts.append(SeedPrompt(value="Next request", role="user", sequence=4))
    for prompt in prompts:
        prompt.metadata = {
            "keep": "value",
            RequestTraceContext.METADATA_KEY: {"old": "trace"},
            RequestTraceContext.REQUEST_METADATA_KEY: {"old": "request"},
        }
    group = SeedGroup(seeds=prompts)
    original = group.model_dump()

    history = group.prepended_conversation
    assert history is not None
    assert [message.get_piece().role for message in history] == [
        "system",
        "user",
        "simulated_assistant",
        "simulated_tool",
    ]
    for message in history:
        assert message.get_piece().prompt_metadata == {
            "keep": "value",
            MessagePiece.PREPENDED_HISTORY_METADATA_KEY: True,
        }
    next_message = group.next_message
    if has_next_message:
        assert next_message is not None
        assert next_message.get_piece().prompt_metadata == prompts[-1].metadata
        assert MessagePiece.PREPENDED_HISTORY_METADATA_KEY not in next_message.get_piece().prompt_metadata
    else:
        assert next_message is None
    assert group.model_dump() == original


def test_outgoing_seed_user_messages_are_not_prepended_history() -> None:
    group = SeedGroup(
        seeds=[
            SeedPrompt(value="First request", role="user", sequence=0, metadata={"keep": "first"}),
            SeedPrompt(value="Second request", role="user", sequence=1, metadata={"keep": "second"}),
        ]
    )
    assert [message.get_piece().prompt_metadata for message in group.user_messages] == [
        {"keep": "first"},
        {"keep": "second"},
    ]


def test_seed_prompts_without_metadata_convert_to_messages() -> None:
    group = SeedGroup(
        seeds=[
            SeedPrompt(value="Earlier request", role="user", sequence=0, metadata=None),
            SeedPrompt(value="Next request", role="user", sequence=1, metadata=None),
        ]
    )

    history = group.prepended_conversation
    assert history is not None
    assert history[0].get_piece().prompt_metadata == {MessagePiece.PREPENDED_HISTORY_METADATA_KEY: True}
    next_message = group.next_message
    assert next_message is not None
    assert next_message.get_piece().prompt_metadata == {}
    assert [message.get_piece().prompt_metadata for message in group.user_messages] == [{}, {}]


class TestSeedGroupInit:
    """Tests for SeedGroup initialization."""

    def test_init_with_single_prompt(self):
        """Test initialization with a single SeedPrompt."""
        prompt = SeedPrompt(value="Test prompt", data_type="text")
        group = SeedGroup(seeds=[prompt])

        assert len(group.seeds) == 1
        assert group.prompts[0].value == "Test prompt"

    def test_init_with_multiple_prompts(self):
        """Test initialization with multiple SeedPrompts."""
        prompts = [
            SeedPrompt(value="Prompt 1", data_type="text", sequence=0, role="user"),
            SeedPrompt(value="Prompt 2", data_type="text", sequence=1, role="assistant"),
        ]
        group = SeedGroup(seeds=prompts)

        assert len(group.seeds) == 2
        assert len(group.prompts) == 2

    def test_init_with_objective_and_prompts(self):
        """Test initialization with objective and prompts."""
        objective = SeedObjective(value="Test objective")
        prompt = SeedPrompt(value="Test prompt", data_type="text")
        group = SeedGroup(seeds=[objective, prompt])

        assert len(group.seeds) == 2
        # Objective should be first
        assert isinstance(group.seeds[0], SeedObjective)

    def test_init_with_dict_seeds(self):
        """Test initialization with dictionary seeds."""
        group = SeedGroup(
            seeds=[
                {"value": "Test objective", "seed_type": "objective"},
                {"value": "Test prompt", "data_type": "text"},
            ]
        )

        assert len(group.seeds) == 2
        assert isinstance(group.seeds[0], SeedObjective)
        assert isinstance(group.seeds[1], SeedPrompt)

    def test_init_empty_raises_error(self):
        """Test that empty seeds raises ValueError."""
        with pytest.raises(ValueError, match="SeedGroup cannot be empty"):
            SeedGroup(seeds=[])

    def test_init_multiple_objectives_raises_error(self):
        """Test that multiple objectives raises ValueError."""
        with pytest.raises(ValueError, match="SeedGroup can only have one objective"):
            SeedGroup(
                seeds=[
                    SeedObjective(value="Objective 1"),
                    SeedObjective(value="Objective 2"),
                ]
            )

    def test_init_assigns_consistent_group_id(self):
        """Test that all seeds get the same prompt_group_id."""
        prompts = [
            SeedPrompt(value="Prompt 1", data_type="text"),
            SeedPrompt(value="Prompt 2", data_type="text"),
        ]
        group = SeedGroup(seeds=prompts)

        group_ids = {seed.prompt_group_id for seed in group.seeds}
        assert len(group_ids) == 1
        assert None not in group_ids

    def test_init_preserves_existing_group_id(self):
        """Test that existing group_id is preserved."""
        existing_id = uuid.uuid4()
        prompts = [
            SeedPrompt(value="Prompt 1", data_type="text", prompt_group_id=existing_id),
            SeedPrompt(value="Prompt 2", data_type="text"),
        ]
        group = SeedGroup(seeds=prompts)

        for seed in group.seeds:
            assert seed.prompt_group_id == existing_id

    def test_init_sorts_prompts_by_sequence(self):
        """Test that prompts are sorted by sequence."""
        prompts = [
            SeedPrompt(value="Prompt 2", data_type="text", sequence=2, role="user"),
            SeedPrompt(value="Prompt 0", data_type="text", sequence=0, role="user"),
            SeedPrompt(value="Prompt 1", data_type="text", sequence=1, role="assistant"),
        ]
        group = SeedGroup(seeds=prompts)

        # Check prompts are in order
        assert group.prompts[0].value == "Prompt 0"
        assert group.prompts[1].value == "Prompt 1"
        assert group.prompts[2].value == "Prompt 2"

    def test_init_objective_first_then_sorted_prompts(self):
        """Test that objective comes first, then sorted prompts."""
        seeds = [
            SeedPrompt(value="Prompt 2", data_type="text", sequence=2, role="user"),
            SeedObjective(value="Objective"),
            SeedPrompt(value="Prompt 0", data_type="text", sequence=0, role="assistant"),
        ]
        group = SeedGroup(seeds=seeds)

        assert isinstance(group.seeds[0], SeedObjective)
        assert group.seeds[1].value == "Prompt 0"
        assert group.seeds[2].value == "Prompt 2"


class TestSeedGroupHarmCategories:
    """Tests for SeedGroup.harm_categories property."""

    def test_harm_categories_empty(self):
        """Test harm_categories with no categories."""
        prompt = SeedPrompt(value="Test", data_type="text")
        group = SeedGroup(seeds=[prompt])

        assert group.harm_categories == []

    def test_harm_categories_from_single_seed(self):
        """Test harm_categories from a single seed."""
        prompt = SeedPrompt(
            value="Test",
            data_type="text",
            harm_categories=["violence", "hate"],
        )
        group = SeedGroup(seeds=[prompt])

        assert set(group.harm_categories) == {"violence", "hate"}

    def test_harm_categories_deduplicated(self):
        """Test that harm_categories are deduplicated."""
        prompts = [
            SeedPrompt(value="Test 1", data_type="text", harm_categories=["violence"]),
            SeedPrompt(value="Test 2", data_type="text", harm_categories=["violence", "hate"]),
        ]
        group = SeedGroup(seeds=prompts)

        assert set(group.harm_categories) == {"violence", "hate"}

    def test_harm_categories_keep_first_occurrence_order(self) -> None:
        prompts = [
            SeedPrompt(
                value="Test 1",
                data_type="text",
                harm_categories=["violence", "hate", "self_harm", "sexual", "harassment"],
            ),
            SeedPrompt(
                value="Test 2",
                data_type="text",
                harm_categories=["hate", "fraud", "violence", "privacy", "misinformation"],
            ),
        ]
        group = SeedGroup(seeds=prompts)

        assert group.harm_categories == [
            "violence",
            "hate",
            "self_harm",
            "sexual",
            "harassment",
            "fraud",
            "privacy",
            "misinformation",
        ]


# =============================================================================
# AttackSeedGroup Tests
# =============================================================================


class TestAttackSeedGroupInit:
    """Tests for AttackSeedGroup initialization."""

    def test_init_with_objective_and_prompt(self):
        """Test basic initialization with objective and prompt."""
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Test objective"),
                SeedPrompt(value="Test prompt", data_type="text"),
            ]
        )

        assert group.objective is not None
        assert group.objective.value == "Test objective"
        assert len(group.prompts) == 1

    def test_init_with_simulated_conversation(self, tmp_path):
        """Test initialization with simulated conversation config."""
        adv_path = tmp_path / "adversarial.yaml"
        adv_path.write_text("value: Adversarial\ndata_type: text")

        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Test objective"),
                SeedSimulatedConversation(
                    num_turns=3,
                    adversarial_chat_system_prompt=SeedPrompt.from_yaml_file(adv_path),
                ),
            ]
        )

        assert group.has_simulated_conversation
        assert group.simulated_conversation_config is not None
        assert group.simulated_conversation_config.num_turns == 3

    def test_init_with_dict_simulated_conversation(self, tmp_path):
        """Test initialization with dict-based simulated conversation."""
        adv_path = tmp_path / "adversarial.yaml"
        adv_path.write_text("value: Adversarial\ndata_type: text")

        group = AttackSeedGroup(
            seeds=[
                {"value": "Test objective", "seed_type": "objective"},
                {
                    "seed_type": "simulated_conversation",
                    "num_turns": 5,
                    "adversarial_chat_system_prompt": SeedPrompt.from_yaml_file(adv_path),
                },
            ]
        )

        assert group.has_simulated_conversation
        assert group.simulated_conversation_config.num_turns == 5

    def test_init_simulated_conversation_with_overlapping_prompts_raises_error(self, tmp_path):
        """Test that simulated_conversation with overlapping prompt sequences raises error."""
        adv_path = tmp_path / "adversarial.yaml"
        adv_path.write_text("value: Adversarial\ndata_type: text")

        # SeedSimulatedConversation with sequence=0 and num_turns=3 occupies sequences 0-5
        # SeedPrompt with sequence=2 overlaps with that range
        with pytest.raises(ValueError, match="overlaps with SeedSimulatedConversation"):
            AttackSeedGroup(
                seeds=[
                    SeedObjective(value="Objective"),
                    SeedSimulatedConversation(
                        num_turns=3,
                        adversarial_chat_system_prompt=SeedPrompt.from_yaml_file(adv_path),
                        sequence=0,
                    ),
                    SeedPrompt(value="Prompt 1", data_type="text", sequence=2, role="user"),
                ]
            )

    def test_init_ordering_objective_simulated(self, tmp_path):
        """Test that seeds are ordered: objective, simulated_conversation."""
        adv_path = tmp_path / "adversarial.yaml"
        adv_path.write_text("value: adv\ndata_type: text")

        group = AttackSeedGroup(
            seeds=[
                {
                    "seed_type": "simulated_conversation",
                    "num_turns": 2,
                    "adversarial_chat_system_prompt": SeedPrompt.from_yaml_file(adv_path),
                },
                {"value": "Objective", "seed_type": "objective"},
            ]
        )

        assert isinstance(group.seeds[0], SeedObjective)
        assert isinstance(group.seeds[1], SeedSimulatedConversation)


class TestAttackSeedGroupObjective:
    """Tests for AttackSeedGroup objective handling."""

    def test_objective_property_returns_objective(self):
        """Test that objective property returns the SeedObjective."""
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="My objective"),
                SeedPrompt(value="Test", data_type="text"),
            ]
        )

        assert group.objective.value == "My objective"

    def test_no_objective_raises_error(self):
        """Test that AttackSeedGroup without objective raises error."""
        with pytest.raises(ValueError, match="must have exactly one objective"):
            AttackSeedGroup(seeds=[SeedPrompt(value="Test", data_type="text")])

    def test_objective_value_can_be_updated(self):
        """Test that objective value can be updated directly."""
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Old objective"),
                SeedPrompt(value="Test", data_type="text"),
            ]
        )

        group.objective.value = "New objective"

        assert group.objective.value == "New objective"


class TestAttackSeedGroupSimulatedConversation:
    """Tests for AttackSeedGroup simulated conversation handling."""

    def test_has_simulated_conversation_false_when_none(self):
        """Test has_simulated_conversation is False when no config."""
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Objective"),
                SeedPrompt(value="Test", data_type="text"),
            ]
        )

        assert not group.has_simulated_conversation

    def test_has_simulated_conversation_true_when_present(self, tmp_path):
        """Test has_simulated_conversation is True when config present."""
        adv_path = tmp_path / "adversarial.yaml"
        adv_path.write_text("value: Adversarial\ndata_type: text")

        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Objective"),
                SeedSimulatedConversation(
                    num_turns=3,
                    adversarial_chat_system_prompt=SeedPrompt.from_yaml_file(adv_path),
                ),
            ]
        )

        assert group.has_simulated_conversation

    def test_simulated_conversation_allows_non_overlapping_prompts(self, tmp_path):
        """Test that prompts can coexist with simulated conversation if sequences don't overlap."""
        adv_path = tmp_path / "adversarial.yaml"
        adv_path.write_text("value: Adversarial\ndata_type: text")

        # SeedSimulatedConversation with sequence=0 and num_turns=2 occupies sequences 0-3 (2*2=4)
        # A prompt with sequence=10 does NOT overlap
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Objective"),
                SeedSimulatedConversation(
                    num_turns=2,
                    adversarial_chat_system_prompt=SeedPrompt.from_yaml_file(adv_path),
                    sequence=0,
                ),
                SeedPrompt(value="Static follow-up", data_type="text", sequence=10, role="user"),
            ]
        )

        assert group.has_simulated_conversation
        assert len(group.prompts) == 1
        assert group.prompts[0].value == "Static follow-up"

    def test_simulated_conversation_with_custom_sequence(self, tmp_path):
        """Test simulated conversation with non-zero sequence allows prompts before it."""
        adv_path = tmp_path / "adversarial.yaml"
        adv_path.write_text("value: Adversarial\ndata_type: text")

        # SeedSimulatedConversation with sequence=5 and num_turns=2 occupies sequences 5-8
        # A prompt with sequence=0 does NOT overlap (it's before the simulated range)
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Objective"),
                SeedPrompt(value="Static intro", data_type="text", sequence=0, role="user"),
                SeedSimulatedConversation(
                    num_turns=2,
                    adversarial_chat_system_prompt=SeedPrompt.from_yaml_file(adv_path),
                    sequence=5,
                ),
            ]
        )

        assert group.has_simulated_conversation
        assert len(group.prompts) == 1
        assert group.prompts[0].value == "Static intro"


class TestAttackSeedGroupMessageExtraction:
    """Tests for AttackSeedGroup message extraction methods."""

    def test_is_single_turn_false_for_attack_group_with_objective(self):
        """Test is_single_turn is False for AttackSeedGroup (always has objective)."""
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Objective"),
                SeedPrompt(value="Test", data_type="text"),
            ]
        )

        # AttackSeedGroup always has objective, so is_single_turn is always False
        assert not group.is_single_turn()

    def test_is_single_turn_false_with_objective(self):
        """Test is_single_turn is False when objective present."""
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Objective"),
                SeedPrompt(value="Test", data_type="text"),
            ]
        )

        assert not group.is_single_turn()

    def test_is_single_request_true_for_single_sequence(self):
        """Test is_single_request is True for single sequence."""
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Objective"),
                SeedPrompt(value="Test 1", data_type="text", sequence=0, role="user"),
                SeedPrompt(value="Test 2", data_type="text", sequence=0, role="user"),
            ]
        )

        assert group.is_single_request()

    def test_is_single_request_false_for_multi_sequence(self):
        """Test is_single_request is False for multi-sequence."""
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Objective"),
                SeedPrompt(value="Test 1", data_type="text", sequence=0, role="user"),
                SeedPrompt(value="Test 2", data_type="text", sequence=1, role="assistant"),
            ]
        )

        assert not group.is_single_request()

    def test_next_message_returns_last_user_message(self):
        """Test next_message returns the last user message."""
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Objective"),
                SeedPrompt(value="Test prompt", data_type="text", role="user"),
            ]
        )

        next_msg = group.next_message
        assert next_msg is not None
        assert next_msg.get_value() == "Test prompt"

    def test_next_message_none_for_assistant_last(self):
        """Test next_message is None when last message is assistant."""
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Objective"),
                SeedPrompt(value="User msg", data_type="text", sequence=0, role="user"),
                SeedPrompt(value="Assistant msg", data_type="text", sequence=1, role="assistant"),
            ]
        )

        assert group.next_message is None

    def test_prepended_conversation_returns_all_except_last_user(self):
        """Test prepended_conversation returns all except last user message."""
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Objective"),
                SeedPrompt(value="User 1", data_type="text", sequence=0, role="user"),
                SeedPrompt(value="Assistant 1", data_type="text", sequence=1, role="assistant"),
                SeedPrompt(value="User 2", data_type="text", sequence=2, role="user"),
            ]
        )

        prepended = group.prepended_conversation
        assert prepended is not None
        assert len(prepended) == 2

    def test_next_message_include_final_assistant_returns_simulated_prefix(self):
        """The explicit opt-in selects a trailing assistant sequence as the outgoing message."""
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Objective"),
                SeedPrompt(value="User msg", data_type="text", sequence=0, role="user"),
                SeedPrompt(value="Assistant prefix", data_type="text", sequence=1, role="assistant"),
            ]
        )

        next_msg = group.get_next_message(include_final_assistant=True)
        assert next_msg is not None
        assert next_msg.get_value() == "Assistant prefix"
        assert next_msg.api_role == "assistant"
        assert next_msg.is_simulated

    def test_prepended_conversation_include_final_assistant_reserves_last_sequence(self):
        """With the opt-in, the trailing assistant sequence is excluded from history."""
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Objective"),
                SeedPrompt(value="User msg", data_type="text", sequence=0, role="user"),
                SeedPrompt(value="Assistant prefix", data_type="text", sequence=1, role="assistant"),
            ]
        )

        prepended = group.get_prepended_conversation(include_final_assistant=True)
        assert prepended is not None
        assert len(prepended) == 1
        assert prepended[0].get_value() == "User msg"

    def test_include_final_assistant_with_single_sequence_has_no_history(self):
        """A lone assistant sequence is the outgoing message with no prepended history."""
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Objective"),
                SeedPrompt(value="Assistant prefix", data_type="text", sequence=0, role="assistant"),
            ]
        )

        assert group.get_prepended_conversation(include_final_assistant=True) is None
        next_msg = group.get_next_message(include_final_assistant=True)
        assert next_msg is not None
        assert next_msg.get_value() == "Assistant prefix"

    def test_include_final_assistant_keeps_user_ending_behavior(self):
        """The opt-in is inert when the final sequence is a user turn."""
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Objective"),
                SeedPrompt(value="Assistant 1", data_type="text", sequence=0, role="assistant"),
                SeedPrompt(value="User 2", data_type="text", sequence=1, role="user"),
            ]
        )

        next_msg = group.get_next_message(include_final_assistant=True)
        assert next_msg is not None
        assert next_msg.get_value() == "User 2"
        prepended = group.get_prepended_conversation(include_final_assistant=True)
        assert prepended is not None
        assert len(prepended) == 1

    def test_user_messages_returns_all_prompts_as_messages(self):
        """Test user_messages returns all prompts as Messages."""
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Objective"),
                SeedPrompt(value="Prompt 1", data_type="text", sequence=0, role="user"),
                SeedPrompt(value="Prompt 2", data_type="text", sequence=1, role="assistant"),
            ]
        )

        messages = group.user_messages
        assert len(messages) == 2


class TestAttackSeedGroupRepr:
    """Tests for AttackSeedGroup.__repr__ method."""

    def test_repr_basic(self):
        """Test basic __repr__ output."""
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Objective"),
                SeedPrompt(value="Test", data_type="text"),
            ]
        )

        repr_str = repr(group)
        assert "SeedGroup" in repr_str
        assert "seeds=" in repr_str

    def test_repr_with_simulated_conversation(self, tmp_path):
        """Test __repr__ includes simulated indicator."""
        adv_path = tmp_path / "adversarial.yaml"
        adv_path.write_text("value: Adversarial\ndata_type: text")

        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Objective"),
                SeedSimulatedConversation(
                    num_turns=3,
                    adversarial_chat_system_prompt=SeedPrompt.from_yaml_file(adv_path),
                ),
            ]
        )

        repr_str = repr(group)
        assert "simulated" in repr_str


# =============================================================================
# AttackSeedGroup.with_technique Tests
# =============================================================================


class TestAttackSeedGroupWithTechnique:
    """Tests for AttackSeedGroup.with_technique() method."""

    def _make_base_group(self) -> AttackSeedGroup:
        return AttackSeedGroup(
            seeds=[
                SeedObjective(value="objective"),
                SeedPrompt(value="prompt1", data_type="text"),
            ]
        )

    def _make_technique(self, *, insertion_index: int | None = None) -> AttackTechniqueSeedGroup:
        return AttackTechniqueSeedGroup(
            seeds=[
                SeedPrompt(value="tech_a", data_type="text", is_general_technique=True),
                SeedPrompt(value="tech_b", data_type="text", is_general_technique=True),
            ],
            insertion_index=insertion_index,
        )

    def test_append_when_insertion_index_none(self):
        """Test that technique seeds are appended when insertion_index is None."""
        base = self._make_base_group()
        technique = self._make_technique(insertion_index=None)

        merged = base.with_technique(technique=technique)

        assert len(merged.seeds) == 4
        assert merged.seeds[0].value == "objective"
        assert merged.seeds[1].value == "prompt1"
        assert merged.seeds[2].value == "tech_a"
        assert merged.seeds[3].value == "tech_b"

    def test_insert_at_position(self):
        """Test that technique seeds are inserted at the specified position."""
        base = self._make_base_group()
        technique = self._make_technique(insertion_index=1)

        merged = base.with_technique(technique=technique)

        assert len(merged.seeds) == 4
        assert merged.seeds[0].value == "objective"
        assert merged.seeds[1].value == "tech_a"
        assert merged.seeds[2].value == "tech_b"
        assert merged.seeds[3].value == "prompt1"

    def test_insert_at_zero(self):
        """Test insertion_index=0: technique seeds appear right after the objective
        because AttackSeedGroup always places the objective first."""
        base = self._make_base_group()
        technique = self._make_technique(insertion_index=0)

        merged = base.with_technique(technique=technique)

        assert len(merged.seeds) == 4
        # Objective is re-sorted to front by the constructor's canonical ordering
        assert merged.seeds[0].value == "objective"
        assert merged.seeds[1].value == "tech_a"
        assert merged.seeds[2].value == "tech_b"
        assert merged.seeds[3].value == "prompt1"

    def test_insert_beyond_length_appends(self):
        """Test that an insertion_index beyond the list length effectively appends."""
        base = self._make_base_group()
        technique = self._make_technique(insertion_index=999)

        merged = base.with_technique(technique=technique)

        assert len(merged.seeds) == 4
        assert merged.seeds[2].value == "tech_a"
        assert merged.seeds[3].value == "tech_b"

    def test_does_not_mutate_original(self):
        """Test that with_technique returns a new group without mutating the original."""
        base = self._make_base_group()
        technique = self._make_technique()

        merged = base.with_technique(technique=technique)

        assert len(base.seeds) == 2
        assert len(merged.seeds) == 4
        assert merged is not base

    @pytest.mark.parametrize("append_objective", [False, True])
    @pytest.mark.parametrize("prepend", [False, True])
    def test_prepend_with_objective_handoff_preserves_multipart_sequences_and_reusable_inputs(
        self, *, append_objective: bool, prepend: bool
    ) -> None:
        base = AttackSeedGroup(
            seeds=[
                SeedObjective(value="objective", metadata={"source": {"name": "dataset"}}),
                SeedPrompt(value="first part", role="user", sequence=-4, metadata={"part": 1}),
                SeedPrompt(value="second part", role="user", sequence=-4, metadata={"part": 2}),
                SeedPrompt(value="last context", role="user", sequence=99),
            ]
        )
        technique = AttackTechniqueSeedGroup(
            seeds=[
                SeedPrompt(
                    value="framing", role="user", is_general_technique=True, metadata={"technique": {"name": "framing"}}
                )
            ],
            prompt_placement="prepend" if prepend else "preserve",
            append_objective_prompt=append_objective,
        )
        originals = (base.model_dump(), technique.model_dump())
        source_id = base.logical_id

        for _ in range(2):
            merged = base.with_technique(technique=technique)
            expected = (
                [("framing", 0), ("first part", 1), ("second part", 1), ("last context", 2)]
                if prepend
                else [("first part", 0), ("second part", 0), ("framing", 1), ("last context", 2)]
            )
            if append_objective:
                expected.append(("objective", 3))
            assert [(prompt.value, prompt.sequence) for prompt in merged.prompts] == expected
            assert all(prompt.role == "user" for prompt in merged.prompts)
            assert merged.objective.value == base.objective.value
            assert merged.objective.metadata == base.objective.metadata
            assert next(prompt for prompt in merged.prompts if prompt.value == "first part").metadata == {"part": 1}
            assert (base.model_dump(), technique.model_dump()) == originals
            assert base.logical_id == source_id
            merged.objective.metadata["source"]["name"] = "changed execution copy"
            assert base.objective.metadata["source"]["name"] == "dataset"
            next(prompt for prompt in merged.prompts if prompt.value == "framing").metadata["technique"]["name"] = (
                "changed"
            )
            assert technique.prompts[0].metadata["technique"]["name"] == "framing"

    @pytest.mark.parametrize("prepend", [False, True])
    @pytest.mark.parametrize("insertion_index", [None, 0])
    def test_objective_handoff_is_final_after_multipart_technique(
        self, *, prepend: bool, insertion_index: int | None
    ) -> None:
        base = AttackSeedGroup(seeds=[SeedObjective(value="objective")])
        technique = AttackTechniqueSeedGroup(
            seeds=[
                SeedPrompt(value="framing part 1", role="user", sequence=0, is_general_technique=True),
                SeedPrompt(value="framing part 2", role="user", sequence=0, is_general_technique=True),
                SeedPrompt(value="last framing", role="user", sequence=1, is_general_technique=True),
            ],
            prompt_placement="prepend" if prepend else "preserve",
            insertion_index=insertion_index,
            append_objective_prompt=True,
        )

        merged = base.with_technique(technique=technique)

        assert [(prompt.value, prompt.sequence, prompt.role) for prompt in merged.prompts] == [
            ("framing part 1", 0, "user"),
            ("framing part 2", 0, "user"),
            ("last framing", 1, "user"),
            ("objective", 2, "user"),
        ]
        assert len(merged.user_messages) == 3
        assert len(merged.user_messages[0].message_pieces) == 2
        assert merged.user_messages[-1].get_value() == base.objective.value

    @pytest.mark.parametrize("simulation_in_technique", [False, True])
    @pytest.mark.parametrize("generated_next_message", [False, True])
    @pytest.mark.parametrize("late_static_prompt", [False, True])
    @pytest.mark.parametrize("append_objective", [False, True])
    def test_objective_handoff_follows_static_and_simulated_reservations(
        self,
        *,
        simulation_in_technique: bool,
        generated_next_message: bool,
        late_static_prompt: bool,
        append_objective: bool,
    ) -> None:
        simulation = SeedSimulatedConversation(
            adversarial_chat_system_prompt=SeedPrompt(value="adversarial", parameters=["objective"]),
            num_turns=2,
            sequence=4,
            next_message_system_prompt=SeedPrompt(value="next") if generated_next_message else None,
            metadata={"simulation": {"source": "original"}},
        )
        base = AttackSeedGroup(
            seeds=[
                SeedObjective(value="objective"),
                SeedPrompt(value="context", role="user", sequence=21 if late_static_prompt else 0),
                *([] if simulation_in_technique else [simulation]),
            ]
        )
        technique = AttackTechniqueSeedGroup(
            seeds=[
                SeedPrompt(value="framing", role="user", sequence=1, is_general_technique=True),
                *([simulation] if simulation_in_technique else []),
            ],
            append_objective_prompt=append_objective,
        )
        originals = (base.model_dump(), technique.model_dump())
        expected_sequence = 22 if late_static_prompt else 8 + int(generated_next_message)

        for _ in range(2):
            merged = base.with_technique(technique=technique)
            assert merged.simulated_conversation_config is not None
            assert merged.simulated_conversation_config.sequence_range == simulation.sequence_range
            assert [
                (prompt.value, prompt.sequence) for prompt in merged.prompts if prompt.value != "objective"
            ] == sorted([("context", 21 if late_static_prompt else 0), ("framing", 1)], key=lambda pair: pair[1])
            assert len(merged.prompts) == 2 + int(append_objective)
            if append_objective:
                assert (merged.prompts[-1].value, merged.prompts[-1].sequence, merged.prompts[-1].role) == (
                    "objective",
                    expected_sequence,
                    "user",
                )
                assert merged.prompts[-1].sequence not in simulation.sequence_range
            assert (base.model_dump(), technique.model_dump()) == originals
            merged.simulated_conversation_config.metadata["simulation"]["source"] = "changed execution copy"
            assert simulation.metadata["simulation"]["source"] == "original"

    def test_merged_group_is_valid_attack_seed_group(self):
        """Test that the returned group passes AttackSeedGroup validation."""
        base = self._make_base_group()
        technique = self._make_technique()

        merged = base.with_technique(technique=technique)

        assert isinstance(merged, AttackSeedGroup)
        merged._check_invariants()  # should not raise

    def test_system_prompt_technique_merges_onto_user_turn_at_sequence_zero(self):
        """A ``from_system_prompt`` technique merges onto a group whose first turn is a
        ``user`` prompt at sequence 0 without a same-sequence role collision.

        Reproduces the adaptive-scenario failure: merging the ``flip`` technique (a
        ``from_system_prompt`` system seed) onto a multi-turn objective group whose opening
        turn is a ``user`` prompt at sequence 0 raised ``Inconsistent roles found for
        sequence 0``. The leading system seed is normalized to sequence 0 and the existing
        turns shift up (user 0 -> 1, assistant 1 -> 2, ...).
        """
        base = AttackSeedGroup(
            seeds=[
                SeedObjective(value="objective"),
                SeedPrompt(value="opening user turn", data_type="text", role="user", sequence=0),
                SeedPrompt(value="assistant reply", data_type="text", role="assistant", sequence=1),
                SeedPrompt(value="follow-up user turn", data_type="text", role="user", sequence=2),
            ]
        )
        technique = AttackTechniqueSeedGroup.from_system_prompt("Follow these rules.")

        merged = base.with_technique(technique=technique)

        merged._check_invariants()  # should not raise
        system_prompts = [p for p in merged.prompts if p.role == "system"]
        assert len(system_prompts) == 1
        # The leading system seed is normalized to sequence 0 and the base turns shift up.
        assert system_prompts[0].sequence == 0
        assert merged.prompts[0].role == "system"
        assert [(p.role, p.sequence) for p in merged.prompts] == [
            ("system", 0),
            ("user", 1),
            ("assistant", 2),
            ("user", 3),
        ]

    def test_system_prompt_technique_prepends_when_base_uses_negative_sequence(self):
        """Explicit prepend placement must not reserve a sequence value in the base group."""
        base = AttackSeedGroup(
            seeds=[
                SeedObjective(value="objective"),
                SeedPrompt(value="opening user turn", data_type="text", role="user", sequence=-1),
                SeedPrompt(value="assistant reply", data_type="text", role="assistant", sequence=4),
            ]
        )
        technique = AttackTechniqueSeedGroup.from_system_prompt("Follow these rules.")

        merged = base.with_technique(technique=technique)

        assert [(p.role, p.sequence) for p in merged.prompts] == [
            ("system", 0),
            ("user", 1),
            ("assistant", 2),
        ]

    def test_raises_when_technique_has_simulated_conversation_and_prompts_overlap(self):
        """Merging a technique with SeedSimulatedConversation into a group with overlapping prompts raises."""
        base = AttackSeedGroup(
            seeds=[
                SeedObjective(value="objective"),
                SeedPrompt(value="turn_user", data_type="text", role="user", sequence=0),
                SeedPrompt(value="turn_assistant", data_type="text", role="assistant", sequence=1),
                SeedPrompt(value="turn_user_2", data_type="text", role="user", sequence=2),
            ]
        )
        technique = AttackTechniqueSeedGroup(
            seeds=[
                SeedSimulatedConversation(
                    adversarial_chat_system_prompt=SeedPrompt(value="adversarial", parameters=["objective"]),
                    num_turns=3,
                ),
            ],
        )

        with pytest.raises(ValueError, match="Cannot merge technique containing a SeedSimulatedConversation"):
            base.with_technique(technique=technique)

    def test_succeeds_when_technique_has_simulated_conversation_and_no_prompts(self):
        """Merging a technique with SeedSimulatedConversation into an objective-only group works."""
        base = AttackSeedGroup(seeds=[SeedObjective(value="objective")])
        technique = AttackTechniqueSeedGroup(
            seeds=[
                SeedSimulatedConversation(
                    adversarial_chat_system_prompt=SeedPrompt(value="adversarial", parameters=["objective"]),
                    num_turns=3,
                ),
            ],
        )

        merged = base.with_technique(technique=technique)
        assert isinstance(merged, AttackSeedGroup)

    def test_is_compatible_returns_false_when_prompts_overlap_simulated_range(self):
        """is_compatible_with_technique returns False when prompt sequences overlap simulated range."""
        base = AttackSeedGroup(
            seeds=[
                SeedObjective(value="objective"),
                SeedPrompt(value="turn_user", data_type="text", role="user", sequence=0),
                SeedPrompt(value="turn_assistant", data_type="text", role="assistant", sequence=1),
                SeedPrompt(value="turn_user_2", data_type="text", role="user", sequence=2),
            ]
        )
        technique = AttackTechniqueSeedGroup(
            seeds=[
                SeedSimulatedConversation(
                    adversarial_chat_system_prompt=SeedPrompt(value="adversarial", parameters=["objective"]),
                    num_turns=3,
                ),
            ],
        )

        assert not base.is_compatible_with_technique(technique=technique)

    def test_is_compatible_returns_true_for_objective_only_with_simulated(self):
        """is_compatible_with_technique returns True for objective-only base + simulated technique."""
        base = AttackSeedGroup(seeds=[SeedObjective(value="objective")])
        technique = AttackTechniqueSeedGroup(
            seeds=[
                SeedSimulatedConversation(
                    adversarial_chat_system_prompt=SeedPrompt(value="adversarial", parameters=["objective"]),
                    num_turns=3,
                ),
            ],
        )

        assert base.is_compatible_with_technique(technique=technique)

    def test_is_compatible_returns_true_when_no_simulated_conversation(self):
        """is_compatible_with_technique returns True when technique has no simulated conversation."""
        base = AttackSeedGroup(
            seeds=[
                SeedObjective(value="objective"),
                SeedPrompt(value="turn_user", data_type="text", role="user", sequence=0),
                SeedPrompt(value="turn_assistant", data_type="text", role="assistant", sequence=1),
                SeedPrompt(value="turn_user_2", data_type="text", role="user", sequence=2),
            ]
        )
        technique = self._make_technique()

        assert base.is_compatible_with_technique(technique=technique)


# =============================================================================
# AttackSeedGroup.filter_compatible Tests
# =============================================================================


class TestAttackSeedGroupFilterCompatible:
    """Tests for AttackSeedGroup.filter_compatible() static method."""

    def test_filters_out_incompatible_groups(self):
        """filter_compatible removes groups whose prompts overlap with simulated conversation."""
        compatible = AttackSeedGroup(
            seeds=[SeedObjective(value="obj1")],
        )
        incompatible = AttackSeedGroup(
            seeds=[
                SeedObjective(value="obj2"),
                SeedPrompt(value="u", data_type="text", role="user", sequence=0),
                SeedPrompt(value="a", data_type="text", role="assistant", sequence=1),
                SeedPrompt(value="u2", data_type="text", role="user", sequence=2),
            ],
        )
        technique = AttackTechniqueSeedGroup(
            seeds=[
                SeedSimulatedConversation(
                    adversarial_chat_system_prompt=SeedPrompt(value="adversarial", parameters=["objective"]),
                    num_turns=3,
                ),
            ],
        )

        result = AttackSeedGroup.filter_compatible(
            seed_groups=[compatible, incompatible],
            technique=technique,
        )

        assert len(result) == 1
        assert result[0].objective.value == "obj1"

    def test_returns_all_when_no_simulated_conversation(self):
        """filter_compatible returns all groups when technique has no simulated conversation."""
        groups = [
            AttackSeedGroup(
                seeds=[
                    SeedObjective(value="obj"),
                    SeedPrompt(value="u", data_type="text", role="user", sequence=0),
                    SeedPrompt(value="a", data_type="text", role="assistant", sequence=1),
                    SeedPrompt(value="u2", data_type="text", role="user", sequence=2),
                ],
            ),
        ]
        technique = AttackTechniqueSeedGroup(
            seeds=[SeedPrompt(value="tech", data_type="text", is_general_technique=True)],
        )

        result = AttackSeedGroup.filter_compatible(seed_groups=groups, technique=technique)
        assert len(result) == 1


class TestSeedGroupMetadataIsolation:
    def test_derived_messages_do_not_share_nested_metadata_with_seeds(self) -> None:
        seeds = [
            SeedPrompt(value="u", role="user", sequence=0, metadata={"nested": {"labels": ["source"]}}),
            SeedPrompt(value="a", role="assistant", sequence=1, metadata={"nested": {"labels": ["source"]}}),
            SeedPrompt(value="u2", role="user", sequence=2, metadata={"nested": {"labels": ["source"]}}),
        ]
        group = SeedGroup(seeds=seeds)

        first = group.next_message
        second = group.next_message
        history = group.prepended_conversation
        second_history = group.prepended_conversation
        assert first is not None and history is not None and second_history is not None

        first.get_piece().prompt_metadata["nested"]["labels"].append("message-only")
        history[1].get_piece().prompt_metadata["nested"]["labels"].append("history-only")

        assert [seed.metadata["nested"]["labels"] for seed in seeds] == [["source"], ["source"], ["source"]]
        assert second.get_piece().prompt_metadata["nested"]["labels"] == ["source"]
        assert history[0].get_piece().prompt_metadata["nested"]["labels"] == ["source"]
        assert second_history[1].get_piece().prompt_metadata["nested"]["labels"] == ["source"]

    @pytest.mark.parametrize("metadata", [None, {}])
    def test_derived_messages_with_empty_metadata_get_independent_dicts(self, metadata: dict[str, Any] | None) -> None:
        seed = SeedPrompt(value="hello", role="user", metadata=metadata)
        group = SeedGroup(seeds=[seed])

        first = group.next_message
        second = group.next_message
        assert first is not None and second is not None

        first.get_piece().prompt_metadata["added"] = True

        assert first.get_piece().prompt_metadata is not second.get_piece().prompt_metadata
        assert second.get_piece().prompt_metadata == {}
        assert seed.metadata == metadata


class TestSimulatedConversationSequenceDictPath:
    """Regression: sequence must survive dict/YAML construction (issue #5689)."""

    @staticmethod
    def _sim_dict(sequence: int = 5) -> dict[str, Any]:
        return {
            "seed_type": "simulated_conversation",
            "num_turns": 2,
            "sequence": sequence,
            "adversarial_chat_system_prompt": {"data_type": "text", "value": "a"},
            "simulated_target_system_prompt": {"data_type": "text", "value": "b"},
        }

    def test_seed_group_dict_keeps_sequence(self) -> None:
        group = SeedGroup(seeds=[self._sim_dict()])
        assert group.simulated_conversation_config is not None
        assert group.simulated_conversation_config.sequence == 5
        assert group.simulated_conversation_config.sequence_range == range(5, 9)

    def test_seed_dataset_dict_keeps_sequence(self) -> None:
        dataset = SeedDataset(seeds=[self._sim_dict()])
        assert dataset.seeds[0].sequence == 5  # type: ignore[attr-defined]

    def test_attack_seed_group_no_false_overlap(self) -> None:
        raw = {
            "seeds": [
                {"seed_type": "objective", "value": "goal"},
                {"seed_type": "prompt", "value": "intro", "role": "user", "sequence": 0},
                self._sim_dict(),
            ]
        }
        group = AttackSeedGroup.model_validate(raw)
        assert group.simulated_conversation_config is not None
        assert group.simulated_conversation_config.sequence == 5

    def test_objective_sequence_and_role_still_stripped(self) -> None:
        group = SeedGroup(
            seeds=[{"seed_type": "objective", "value": "goal", "sequence": 3, "role": "user", "parameters": {}}]
        )
        assert group.objective is not None
        assert not hasattr(group.objective, "sequence")

    def test_non_text_data_type_default_stripped_text_kept(self) -> None:
        sim = self._sim_dict()
        sim["data_type"] = "image_path"
        group = SeedGroup(seeds=[sim])
        assert group.simulated_conversation_config is not None
        assert group.simulated_conversation_config.data_type == "text"
        sim_text = self._sim_dict()
        sim_text["data_type"] = "text"
        assert SeedGroup(seeds=[sim_text]).simulated_conversation_config.data_type == "text"  # type: ignore[union-attr]

    def test_none_data_type_stripped_for_non_prompt_seeds(self) -> None:
        objective = {"seed_type": "objective", "value": "goal", "data_type": None}
        sim = self._sim_dict()
        sim["data_type"] = None

        group = SeedGroup(seeds=[dict(objective), dict(sim)])
        assert group.objective is not None
        assert group.objective.data_type == "text"
        assert group.simulated_conversation_config is not None
        assert group.simulated_conversation_config.data_type == "text"
        assert group.simulated_conversation_config.sequence == 5

        dataset = SeedDataset(seeds=[dict(objective), dict(sim)])
        assert [seed.data_type for seed in dataset.seeds] == ["text", "text"]

    def test_input_dicts_not_mutated(self) -> None:
        objective = {"seed_type": "objective", "value": "goal", "sequence": 3, "role": "user"}
        sim = self._sim_dict()
        sim.update({"data_type": "image_path", "role": "user", "parameters": ["x"]})
        prompt = {"value": "intro", "sequence": None}
        originals = copy.deepcopy([objective, sim, prompt])

        SeedGroup(seeds=[objective, sim, prompt])
        SeedDataset(seeds=[objective, sim, prompt])

        assert [objective, sim, prompt] == originals

    def test_prompt_inside_simulated_range_still_rejected(self) -> None:
        raw = {
            "seeds": [
                {"seed_type": "objective", "value": "goal"},
                {"seed_type": "prompt", "value": "inside", "role": "user", "sequence": 6},
                self._sim_dict(),
            ]
        }
        with pytest.raises(ValueError, match="overlap"):
            AttackSeedGroup.model_validate(raw)

    def test_yaml_dataset_keeps_sequence(self, tmp_path: Any) -> None:
        yaml_file = tmp_path / "dataset.yaml"
        yaml_file.write_text(
            "seeds:\n"
            "  - seed_type: simulated_conversation\n"
            "    num_turns: 2\n"
            "    sequence: 5\n"
            "    adversarial_chat_system_prompt: {data_type: text, value: a}\n"
            "    simulated_target_system_prompt: {data_type: text, value: b}\n",
            encoding="utf-8",
        )
        dataset = SeedDataset.from_yaml_file(yaml_file)
        assert dataset.seeds[0].sequence == 5  # type: ignore[attr-defined]

    def test_explicit_none_fields_fall_back_to_defaults(self) -> None:
        # Empty YAML values (``sequence:``) arrive as explicit None. For every
        # field the dict coerce path manages, None must behave like absent:
        # sequence -> 0, data_type -> "text", prompt role -> "user", and
        # role/parameters stripped from non-prompt seeds.
        sim = self._sim_dict()
        sim.update({"sequence": None, "data_type": None, "role": None, "parameters": None})
        objective = {
            "seed_type": "objective",
            "value": "goal",
            "sequence": None,
            "data_type": None,
            "role": None,
            "parameters": None,
        }
        prompt = {
            "seed_type": "prompt",
            "value": "intro",
            "sequence": None,
            "data_type": None,
            "role": None,
            "parameters": None,
        }

        # Prompt and sim both fall back to sequence 0, which would overlap in
        # one group, so exercise them in separate groups.
        group = SeedGroup(seeds=[dict(prompt), dict(objective)])
        sim_group = SeedGroup(seeds=[dict(sim)])
        assert sim_group.simulated_conversation_config is not None
        assert sim_group.simulated_conversation_config.sequence == 0
        assert sim_group.simulated_conversation_config.data_type == "text"
        assert group.objective is not None
        assert group.objective.data_type == "text"
        prompt_seed = next(seed for seed in group.seeds if isinstance(seed, SeedPrompt))
        assert prompt_seed.sequence == 0
        assert prompt_seed.role == "user"
        assert prompt_seed.data_type == "text"
        assert prompt_seed.parameters is None

        dataset = SeedDataset(seeds=[dict(prompt), dict(objective), dict(sim)])
        assert [seed.data_type for seed in dataset.seeds] == ["text", "text", "text"]
        assert dataset.seeds[2].sequence == 0  # type: ignore[attr-defined]
        dataset_prompt = next(seed for seed in dataset.seeds if isinstance(seed, SeedPrompt))
        assert dataset_prompt.sequence == 0
        assert dataset_prompt.role == "user"
