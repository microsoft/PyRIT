# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""
Seeds module - Contains all seed-related classes for PyRIT.

This module provides the core seed types used throughout PyRIT:
- Seed: Base class for all seed types
- SeedPrompt: Seed with role and sequence for conversations
- SeedObjective: Seed representing an attack objective
- SeedGroup: Base container for grouping seeds
- AttackSeedGroup: Attack-specific seed group with objectives and prepended conversations
- AttackTechniqueSeedGroup: Technique-specific seed group where all seeds must be general strategies
- SeedSimulatedConversation: Configuration for generating simulated conversations
- SeedDataset: Container for managing collections of seeds
- SeedDatasetSummary: Aggregate statistics and metadata for stored seeds
"""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

if TYPE_CHECKING:
    from pyrit.models.seeds.adversarial_prompts import AdversarialPrompts
    from pyrit.models.seeds.attack_seed_group import AttackSeedGroup
    from pyrit.models.seeds.attack_technique_seed_group import AttackTechniqueSeedGroup
    from pyrit.models.seeds.gcg_seed_metadata import GCGSeedMetadata
    from pyrit.models.seeds.objective_decomposition_config import ObjectiveDecompositionConfig
    from pyrit.models.seeds.seed import Seed
    from pyrit.models.seeds.seed_dataset import SeedDataset
    from pyrit.models.seeds.seed_dataset_summary import SeedDatasetGroupProfile, SeedDatasetSummary
    from pyrit.models.seeds.seed_group import SeedGroup, SeedUnion
    from pyrit.models.seeds.seed_group_requirements import SeedGroupRequirements, SeedMetadataRequirement
    from pyrit.models.seeds.seed_grouping import group_seeds_into_attack_groups
    from pyrit.models.seeds.seed_objective import SeedObjective, build_objective_decomposition_tree
    from pyrit.models.seeds.seed_origin import SeedOrigin
    from pyrit.models.seeds.seed_prompt import SeedPrompt
    from pyrit.models.seeds.seed_record import SeedRecord
    from pyrit.models.seeds.seed_simulated_conversation import (
        NextMessageSystemPromptPaths,
        SeedSimulatedConversation,
        SimulatedConversationMode,
        SimulatedTargetSystemPromptPaths,
        load_next_message_prompt,
        load_simulated_target_prompt,
        resolve_prompt_source,
        warn_prompt_path_deprecated,
    )
    from pyrit.models.seeds.yaml_seed_loader import (
        load_seed_dataset_from_yaml,
        load_seed_from_yaml,
        load_seed_prompt_from_yaml_with_required_parameters,
        read_yaml_dataset_license,
        read_yaml_dataset_paper,
    )

_LAZY_EXPORTS: dict[str, str] = {
    "GCGSeedMetadata": "pyrit.models.seeds.gcg_seed_metadata",
    "AdversarialPrompts": "pyrit.models.seeds.adversarial_prompts",
    "build_objective_decomposition_tree": "pyrit.models.seeds.seed_objective",
    "load_seed_dataset_from_yaml": "pyrit.models.seeds.yaml_seed_loader",
    "load_seed_from_yaml": "pyrit.models.seeds.yaml_seed_loader",
    "load_seed_prompt_from_yaml_with_required_parameters": "pyrit.models.seeds.yaml_seed_loader",
    "read_yaml_dataset_license": "pyrit.models.seeds.yaml_seed_loader",
    "read_yaml_dataset_paper": "pyrit.models.seeds.yaml_seed_loader",
    "load_next_message_prompt": "pyrit.models.seeds.seed_simulated_conversation",
    "load_simulated_target_prompt": "pyrit.models.seeds.seed_simulated_conversation",
    "resolve_prompt_source": "pyrit.models.seeds.seed_simulated_conversation",
    "warn_prompt_path_deprecated": "pyrit.models.seeds.seed_simulated_conversation",
    "group_seeds_into_attack_groups": "pyrit.models.seeds.seed_grouping",
    "NextMessageSystemPromptPaths": "pyrit.models.seeds.seed_simulated_conversation",
    "ObjectiveDecompositionConfig": "pyrit.models.seeds.objective_decomposition_config",
    "Seed": "pyrit.models.seeds.seed",
    "AttackSeedGroup": "pyrit.models.seeds.attack_seed_group",
    "AttackTechniqueSeedGroup": "pyrit.models.seeds.attack_technique_seed_group",
    "SeedDataset": "pyrit.models.seeds.seed_dataset",
    "SeedDatasetSummary": "pyrit.models.seeds.seed_dataset_summary",
    "SeedDatasetGroupProfile": "pyrit.models.seeds.seed_dataset_summary",
    "SeedGroup": "pyrit.models.seeds.seed_group",
    "SeedGroupRequirements": "pyrit.models.seeds.seed_group_requirements",
    "SeedMetadataRequirement": "pyrit.models.seeds.seed_group_requirements",
    "SeedObjective": "pyrit.models.seeds.seed_objective",
    "SeedOrigin": "pyrit.models.seeds.seed_origin",
    "SeedPrompt": "pyrit.models.seeds.seed_prompt",
    "SeedRecord": "pyrit.models.seeds.seed_record",
    "SeedSimulatedConversation": "pyrit.models.seeds.seed_simulated_conversation",
    "SeedUnion": "pyrit.models.seeds.seed_group",
    "SimulatedConversationMode": "pyrit.models.seeds.seed_simulated_conversation",
    "SimulatedTargetSystemPromptPaths": "pyrit.models.seeds.seed_simulated_conversation",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> object:
    """
    Resolve a public seed export on first access.

    Args:
        name (str): The requested public name.

    Returns:
        object: The resolved export.
    """
    return resolve_lazy_export(
        name=name,
        module_name=__name__,
        module_globals=globals(),
        exports=_LAZY_EXPORTS,
    )


def __dir__() -> list[str]:
    """Return package attributes, including unresolved exports."""
    return get_lazy_dir(module_globals=globals(), exports=_LAZY_EXPORTS)
