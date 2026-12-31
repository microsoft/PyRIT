# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Readable summaries of what a scenario requires, built by each requirement type for the catalog."""

from pydantic import BaseModel, ConfigDict, Field


class RequirementSummary(BaseModel):
    """One requirement, named and described in words a user can read before launching."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(..., description="Stable name of the requirement, such as a check or capability name")
    description: str = Field(
        ...,
        description="What is required, as a lowercase phrase that completes 'with ...', such as 'text output'",
    )


class ScenarioRequirementsSummary(BaseModel):
    """
    What a scenario requires from each role of a run, as the catalog shows it.

    Each list is empty when the role requires nothing. Technique requirements are not included.
    """

    model_config = ConfigDict(frozen=True)

    objective_target: list[RequirementSummary] = Field(
        default_factory=list, description="What the objective target must support"
    )
    seed_group: list[RequirementSummary] = Field(
        default_factory=list, description="What every selected seed group must contain"
    )
    baseline_seed_group: list[RequirementSummary] = Field(
        default_factory=list, description="What a seed group needs to join the baseline; others are left out of it"
    )
    objective_scorer: list[RequirementSummary] = Field(
        default_factory=list, description="What the objective scorer must provide"
    )
    adversarial_chat: list[RequirementSummary] = Field(
        default_factory=list,
        description="What the default adversarial chat must support; may apply only to certain techniques",
    )
    required_techniques: list[RequirementSummary] = Field(
        default_factory=list, description="Techniques every selection must include"
    )
