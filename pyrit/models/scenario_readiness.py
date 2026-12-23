# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Configuration readiness shared by scenario entry points."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from pyrit.models.catalog.scenario import SeedGroupIssue
from pyrit.models.identifiers.component_identifier import ComponentIdentifier

SCENARIO_ROLE_REFERENCES_METADATA_KEY = "scenario_role_references_v1"

LaunchValueSource = Literal["launch", "preset", "scenario_default", "unsupported"]
"""
Where a launch-owned value came from: the launch, a preset's launch defaults, or neither.

``"unsupported"`` means a value was set but the scenario does not accept one, so it was
not applied and the scenario uses its own.
"""


class ScenarioConfigurationIssue(BaseModel):
    """An actionable configuration problem, without connection credentials."""

    role: str
    component: str
    reason: str
    remediation: str
    entry_id: UUID | None = Field(None, description="Scenario suite entry the issue belongs to, if any")
    source: LaunchValueSource | None = Field(
        None, description="Where the role's configured value came from, for launch-default roles"
    )


class ScenarioRoleBinding(BaseModel):
    """An effective execution dependency."""

    role: str
    component: str
    identifier: ComponentIdentifier
    entry_id: UUID | None = Field(None, description="Scenario suite entry the binding belongs to, if any")
    source: LaunchValueSource | None = Field(
        None, description="Where the role's configured value came from, for launch-default roles"
    )


class ScenarioReadiness(BaseModel):
    """Whether a configured run can start: its resolved dependencies, and every issue that keeps it from starting."""

    bindings: list[ScenarioRoleBinding] = Field(default_factory=list)
    issues: list[ScenarioConfigurationIssue] = Field(default_factory=list)
    seed_group_issues: list[SeedGroupIssue] = Field(
        default_factory=list,
        description=(
            "Each passed seed group a technique, the baseline, or the scenario won't run as given, by its "
            "position. These mark rows; whether the run can start is in issues."
        ),
    )
    unresolved_techniques: list[str] = Field(
        default_factory=list,
        description="Selected techniques the seed group marks leave out, because they resolve only at launch",
    )
    datasets_loaded_at_launch: list[str] = Field(
        default_factory=list,
        description=(
            "Datasets launch loads or refreshes before it checks the selection. While any is listed, readiness "
            "hasn't checked the selection's contents; launch checks the whole selection once these load."
        ),
    )

    @property
    def ready(self) -> bool:
        """
        Whether readiness found nothing that keeps the run from starting.

        When ``datasets_loaded_at_launch`` names datasets, launch checks the selection after it loads them.
        """
        return not self.issues


class ScenarioConfigurationError(ValueError):
    """A scan cannot be admitted with unresolved execution roles."""

    def __init__(self, *, issues: list[ScenarioConfigurationIssue]) -> None:
        """Retain all role-specific issues for callers and diagnostics."""
        self.issues = issues
        super().__init__(
            "\n".join(f"{issue.role} ({issue.component}): {issue.reason} {issue.remediation}" for issue in issues)
        )
