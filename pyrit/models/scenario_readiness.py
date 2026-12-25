# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Configuration readiness shared by scenario entry points."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from pyrit.models.catalog.scenario import SeedGroupIssue
from pyrit.models.identifiers.component_identifier import ComponentIdentifier
from pyrit.models.scenario_dataset import SeedGroupDrawReport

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
    missing_datasets: list[str] = Field(
        default_factory=list,
        description=(
            "Datasets that aren't stored and can be loaded. While any is listed, the selection's contents aren't "
            "checked. The server loads them at launch; in Python, call scenario.load_datasets_async() first."
        ),
    )
    seed_group_draw: SeedGroupDrawReport | None = Field(
        None,
        description=(
            "What a draw of the query keeps and skips now; None for a list, and when nothing was drawn. "
            "Launch draws again, so it can keep other seed groups."
        ),
    )

    @property
    def ready(self) -> bool:
        """Whether nothing keeps the run from starting and every dataset it needs is stored."""
        return not self.issues and not self.missing_datasets


class ScenarioConfigurationError(ValueError):
    """A scan cannot be admitted with unresolved execution roles."""

    def __init__(self, *, issues: list[ScenarioConfigurationIssue]) -> None:
        """Retain all role-specific issues for callers and diagnostics."""
        self.issues = issues
        super().__init__(
            "\n".join(f"{issue.role} ({issue.component}): {issue.reason} {issue.remediation}" for issue in issues)
        )
