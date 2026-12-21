# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the AttackTechnique class."""

from unittest.mock import MagicMock

from pyrit.executor.attack import AttackStrategy
from pyrit.models import (
    AttackSeedGroup,
    AttackTechniqueSeedGroup,
    ComponentIdentifier,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
)
from pyrit.scenario import AttackTechnique, TechniqueRequirements


def _make_technique_seeds() -> AttackTechniqueSeedGroup:
    return AttackTechniqueSeedGroup(
        seeds=[
            SeedPrompt(value="technique1", data_type="text", is_general_technique=True),
            SeedPrompt(value="technique2", data_type="text", is_general_technique=True),
        ]
    )


class TestAttackTechniqueInit:
    """Tests for AttackTechnique initialization."""

    def test_init_with_attack_only(self):
        mock_attack = MagicMock(spec=AttackStrategy)
        technique = AttackTechnique(attack=mock_attack)

        assert technique.attack is mock_attack
        assert technique.seed_technique is None

    def test_init_with_attack_and_seed_technique(self):
        mock_attack = MagicMock(spec=AttackStrategy)
        seed_technique = _make_technique_seeds()
        technique = AttackTechnique(attack=mock_attack, seed_technique=seed_technique)

        assert technique.attack is mock_attack
        assert technique.seed_technique is seed_technique

    def test_init_with_seed_technique_none_explicitly(self):
        mock_attack = MagicMock(spec=AttackStrategy)
        technique = AttackTechnique(attack=mock_attack, seed_technique=None)

        assert technique.seed_technique is None


class TestAttackTechniqueProperties:
    """Tests for AttackTechnique property access."""

    def test_attack_property_returns_same_instance(self):
        mock_attack = MagicMock(spec=AttackStrategy)
        technique = AttackTechnique(attack=mock_attack)

        assert technique.attack is technique.attack  # same object each time

    def test_seed_technique_property_returns_same_instance(self):
        mock_attack = MagicMock(spec=AttackStrategy)
        seed_technique = _make_technique_seeds()
        technique = AttackTechnique(attack=mock_attack, seed_technique=seed_technique)

        assert technique.seed_technique is technique.seed_technique


class TestAttackTechniqueIdentifier:
    """Tests for AttackTechnique.get_identifier() (Identifiable)."""

    def test_get_identifier_returns_component_identifier(self):
        mock_attack = MagicMock(spec=AttackStrategy)
        mock_attack.get_identifier.return_value = ComponentIdentifier(
            class_name="PromptSendingAttack", class_module="pyrit.executor.attack"
        )
        technique = AttackTechnique(attack=mock_attack)

        result = technique.get_identifier()
        assert isinstance(result, ComponentIdentifier)

    def test_class_name_and_module(self):
        mock_attack = MagicMock(spec=AttackStrategy)
        mock_attack.get_identifier.return_value = ComponentIdentifier(
            class_name="PromptSendingAttack", class_module="pyrit.executor.attack"
        )
        technique = AttackTechnique(attack=mock_attack)

        result = technique.get_identifier()
        assert result.class_name == "AttackTechnique"
        assert result.class_module == "pyrit.scenario.core.attack_technique"

    def test_attack_child_is_present(self):
        attack_id = ComponentIdentifier(class_name="PromptSendingAttack", class_module="pyrit.executor.attack")
        mock_attack = MagicMock(spec=AttackStrategy)
        mock_attack.get_identifier.return_value = attack_id
        technique = AttackTechnique(attack=mock_attack)

        result = technique.get_identifier()
        assert result.children["attack"] == attack_id

    def test_no_technique_seeds_when_none(self):
        mock_attack = MagicMock(spec=AttackStrategy)
        mock_attack.get_identifier.return_value = ComponentIdentifier(
            class_name="PromptSendingAttack", class_module="pyrit.executor.attack"
        )
        technique = AttackTechnique(attack=mock_attack)

        result = technique.get_identifier()
        assert "technique_seeds" not in result.children

    def test_technique_seeds_present_when_provided(self):
        mock_attack = MagicMock(spec=AttackStrategy)
        mock_attack.get_identifier.return_value = ComponentIdentifier(
            class_name="PromptSendingAttack", class_module="pyrit.executor.attack"
        )
        seed_technique = _make_technique_seeds()
        technique = AttackTechnique(attack=mock_attack, seed_technique=seed_technique)

        result = technique.get_identifier()
        assert "technique_seeds" in result.children
        assert len(result.children["technique_seeds"]) == 2

    def test_prompt_placement_is_part_of_identifier(self):
        mock_attack = MagicMock(spec=AttackStrategy)
        mock_attack.get_identifier.return_value = ComponentIdentifier(
            class_name="PromptSendingAttack", class_module="pyrit.executor.attack"
        )
        seed_technique = AttackTechniqueSeedGroup.from_system_prompt("Follow these rules.")
        technique = AttackTechnique(attack=mock_attack, seed_technique=seed_technique)

        result = technique.get_identifier()

        assert result.params["prompt_placement"] == "prepend"

    def test_prompt_placement_changes_identifier_hash(self):
        attack_id = ComponentIdentifier(class_name="PromptSendingAttack", class_module="pyrit.executor.attack")
        preserve_attack = MagicMock(spec=AttackStrategy)
        preserve_attack.get_identifier.return_value = attack_id
        prepend_attack = MagicMock(spec=AttackStrategy)
        prepend_attack.get_identifier.return_value = attack_id
        seeds = [SeedPrompt(value="technique", data_type="text", is_general_technique=True)]
        preserve = AttackTechnique(
            attack=preserve_attack,
            seed_technique=AttackTechniqueSeedGroup(seeds=seeds, prompt_placement="preserve"),
        )
        prepend = AttackTechnique(
            attack=prepend_attack,
            seed_technique=AttackTechniqueSeedGroup(seeds=seeds, prompt_placement="prepend"),
        )

        assert "prompt_placement" not in preserve.get_identifier().params
        assert prepend.get_identifier().params["prompt_placement"] == "prepend"
        assert preserve.get_identifier().hash != prepend.get_identifier().hash

    def test_identifier_is_cached(self):
        mock_attack = MagicMock(spec=AttackStrategy)
        mock_attack.get_identifier.return_value = ComponentIdentifier(
            class_name="PromptSendingAttack", class_module="pyrit.executor.attack"
        )
        technique = AttackTechnique(attack=mock_attack)

        first = technique.get_identifier()
        second = technique.get_identifier()
        assert first is second


class TestAttackTechniqueSequentialChild:
    """Tests for AttackTechnique.to_sequential_child()."""

    def test_permitted_adaptation_is_applied_and_recorded(self):
        mock_attack = MagicMock(spec=AttackStrategy)
        mock_attack.get_identifier.return_value = ComponentIdentifier(
            class_name="PromptSendingAttack", class_module="pyrit.executor.attack"
        )
        technique = AttackTechnique(
            attack=mock_attack,
            seed_technique=AttackTechniqueSeedGroup.from_system_prompt("Answer briefly."),
            requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True)),
        )
        source = AttackSeedGroup(
            seeds=[SeedObjective(value="objective"), SeedPrompt(value="dataset prompt", data_type="text", role="user")]
        )

        child = technique.to_sequential_child(seed_group=source)

        assert [prompt.value for prompt in child.seed_group.prompts] == ["Answer briefly."]
        assert child.identity_seed_group is source
        assert child.result_metadata["seed_group_adaptation"]["source_seed_group_id"] == source.logical_id
        assert child.result_metadata["seed_group_adaptation"]["adaptation"] == "objective_only"
