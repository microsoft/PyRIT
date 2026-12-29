# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Resolve registry-backed presets and suites into ordinary scenario run requests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from pyrit.models import (
    LaunchScenarioSuiteRequest,
    ScenarioLaunchConfiguration,
    ScenarioSuiteExecutionMetadata,
    ScenarioSuiteReadinessRequest,
)
from pyrit.models.catalog import RunScenarioRequest
from pyrit.models.component_spec import RegisteredComponentReference
from pyrit.models.scenario_readiness import ScenarioConfigurationIssue
from pyrit.registry.components.scenario_preset_registry import (
    ScenarioPresetRegistry,
    unsupported_objective_scorer_message,
)
from pyrit.registry.components.scenario_suite_registry import ScenarioSuiteRegistry

if TYPE_CHECKING:
    from uuid import UUID

    from pyrit.models import ScenarioPreset
    from pyrit.models.catalog import ScenarioSuiteRegistryEntry
    from pyrit.models.scenario_readiness import LaunchValueSource
    from pyrit.registry.components.scenario_registry import ScenarioRegistry


class _RunDefaults(TypedDict, total=False):
    """Optional ordinary-run defaults supplied by a launch."""

    max_concurrency: int
    max_retries: int


class ScenarioSuiteExecutionNotFoundError(LookupError):
    """A requested suite definition does not exist."""


class ScenarioSuiteLaunchConflictError(ValueError):
    """A suite or referenced preset changed after the operator reviewed it."""


class ScenarioSuiteNotRunnableError(ValueError):
    """A suite cannot launch because one or more entries are unresolved."""


_LaunchSource = ScenarioLaunchConfiguration | LaunchScenarioSuiteRequest | ScenarioSuiteReadinessRequest


def _bind_registered_scorer(name: str) -> RegisteredComponentReference:
    """
    Bind a preset's portable scorer name to the scorer this deployment registers under it.

    Returns:
        RegisteredComponentReference: The scorer's current registration, as a launch would select it.

    Raises:
        ValueError: If this deployment registers no scorer under the name.
    """
    from pyrit.registry.components.scorer_registry import ScorerRegistry

    scorer = ScorerRegistry.get_registry_singleton().instances.get(name)
    if scorer is None:
        raise ValueError(f"Objective scorer '{name}' is not registered in this deployment.")
    return RegisteredComponentReference(registry_name=name, identifier_hash=scorer.get_identifier().hash)


@dataclass(frozen=True)
class _ResolvedObjectiveScorer:
    """
    The objective scorer a suite entry or preset launch uses, and where it came from.

    ``error`` explains why a preset's scorer name could not be bound in this deployment;
    such a scorer keeps the ``"preset"`` source and a ``None`` value.
    """

    value: RegisteredComponentReference | None
    source: LaunchValueSource
    error: str | None = None


def _preset_scorer_name(*, preset: ScenarioPreset) -> str | None:
    """
    Read the scorer name a preset stores, if any.

    Returns:
        str | None: The preset's registered scorer name, or None for the scenario default.
    """
    return None if preset.launch_defaults is None else preset.launch_defaults.objective_scorer


def _resolve_objective_scorer(
    *, preset: ScenarioPreset, launch: _LaunchSource, launch_scorer_supported: bool = True
) -> _ResolvedObjectiveScorer:
    """
    Apply launch, then preset, then scenario-default precedence to the objective scorer.

    A launch scorer the entry's scenario cannot accept is skipped with the ``"unsupported"``
    source, because one launch value covers every suite entry. A preset scorer is bound to this
    deployment here, once, so the same binding serves readiness and execution.

    Returns:
        _ResolvedObjectiveScorer: The effective scorer and its source.
    """
    if launch.objective_scorer is not None:
        if not launch_scorer_supported:
            return _ResolvedObjectiveScorer(value=None, source="unsupported")
        return _ResolvedObjectiveScorer(value=launch.objective_scorer, source="launch")
    preset_name = _preset_scorer_name(preset=preset)
    if preset_name is None:
        return _ResolvedObjectiveScorer(value=None, source="scenario_default")
    try:
        return _ResolvedObjectiveScorer(value=_bind_registered_scorer(preset_name), source="preset")
    except ValueError as exc:
        return _ResolvedObjectiveScorer(value=None, source="preset", error=str(exc))


def bind_preset_objective_scorer(*, preset: ScenarioPreset) -> RegisteredComponentReference | None:
    """
    Bind a preset's stored scorer name to this deployment's current registration, for display.

    Returns:
        RegisteredComponentReference | None: The bound scorer, or None when the preset names none,
            its scenario cannot accept one, or this deployment registers none under the name.
    """
    name = _preset_scorer_name(preset=preset)
    if name is None or not _scenario_supports_objective_scorer(scenario_name=preset.scenario_name):
        return None
    try:
        return _bind_registered_scorer(name)
    except ValueError:
        return None


def _scenario_supports_objective_scorer(
    *, scenario_name: str, scenario_registry: ScenarioRegistry | None = None
) -> bool:
    """
    Report whether a scenario accepts a custom objective scorer.

    An unregistered scenario is treated as supporting one, leaving readiness to report it.

    Returns:
        bool: False only when a registered scenario always uses its built-in scorer.
    """
    if scenario_registry is None:
        from pyrit.registry.components.scenario_registry import ScenarioRegistry

        scenario_registry = ScenarioRegistry.get_registry_singleton()
    metadata = scenario_registry.get_registered_class_metadata(scenario_name)
    return metadata is None or metadata.supports_objective_scorer


def resolve_scenario_preset_run_request(*, preset: ScenarioPreset, launch: _LaunchSource) -> RunScenarioRequest:
    """
    Combine a preset with the target and execution fields it deliberately omits.

    The objective scorer is the launch's, then the preset's, then the scenario default.

    The preset's scorer is bound now. The launch's initializers are copied into the request but
    do not run here, so they cannot register that scorer first.

    Returns:
        RunScenarioRequest: An ordinary scenario run request.

    Raises:
        ValueError: If the launch does not override a preset scorer that the scenario cannot
            accept or this deployment does not register.
    """
    if (
        launch.objective_scorer is None
        and _preset_scorer_name(preset=preset) is not None
        and not _scenario_supports_objective_scorer(scenario_name=preset.scenario_name)
    ):
        raise ValueError(unsupported_objective_scorer_message(scenario_name=preset.scenario_name))
    objective_scorer = _resolve_objective_scorer(preset=preset, launch=launch)
    if objective_scorer.error is not None:
        if launch.initializers:
            raise ValueError(
                f"{objective_scorer.error} The request's initializers do not run when a preset is resolved, "
                "so they cannot register it. Register the scorer first, or override the objective scorer."
            )
        raise ValueError(objective_scorer.error)
    return _build_run_request(preset=preset, launch=launch, objective_scorer=objective_scorer.value)


def _build_run_request(
    *, preset: ScenarioPreset, launch: _LaunchSource, objective_scorer: RegisteredComponentReference | None
) -> RunScenarioRequest:
    """
    Build a run request from a preset, its launch, and the objective scorer already resolved for them.

    Returns:
        RunScenarioRequest: An ordinary scenario run request.
    """
    run_defaults = _RunDefaults()
    if launch.max_concurrency is not None:
        run_defaults["max_concurrency"] = launch.max_concurrency
    if launch.max_retries is not None:
        run_defaults["max_retries"] = launch.max_retries
    return RunScenarioRequest(
        scenario_name=preset.scenario_name,
        techniques=preset.techniques,
        seed_groups=preset.seed_groups,
        include_baseline=preset.include_baseline,
        scenario_params=preset.scenario_params,
        target_name=launch.target_name,
        adversarial_target_name=launch.adversarial_target_name,
        scoring_target_name=launch.scoring_target_name,
        objective_scorer=objective_scorer,
        initializers=launch.initializers,
        initializer_args=launch.initializer_args,
        operation_id=launch.operation_id,
        labels=launch.labels,
        **run_defaults,
    )


def _preset_scorer_remediation(*, preset_name: str) -> str:
    """
    Say how to fix an objective scorer a suite entry's preset supplied.

    Returns:
        str: The remediation naming the preset and the launch override.
    """
    return f"Update the objective scorer in scenario preset '{preset_name}', or override it for this launch."


@dataclass(frozen=True)
class ResolvedScenarioSuiteEntry:
    """
    One preflighted suite entry and its ordinary scenario run request.

    When ``objective_scorer_issue`` is set, this deployment could not bind the preset's scorer:
    the request leaves the scorer unset, and the entry must not be submitted.
    """

    entry_id: UUID
    entry_position: int
    preset_name: str
    preset_origin: Literal["stored", "registered"]
    preset_version: str | None
    request: RunScenarioRequest
    objective_scorer_source: LaunchValueSource = "scenario_default"
    objective_scorer_issue: ScenarioConfigurationIssue | None = None

    @property
    def objective_scorer_remediation(self) -> str | None:
        """How to fix this entry's objective scorer when its preset supplied it, else None."""
        if self.objective_scorer_source != "preset":
            return None
        return _preset_scorer_remediation(preset_name=self.preset_name)

    def metadata(self, *, suite_execution_id: UUID, suite: ScenarioSuiteRegistryEntry) -> dict[str, Any]:
        """
        Build the child attribution metadata for this resolved entry.

        Returns:
            dict[str, Any]: JSON-compatible fields for ``ScenarioResult.metadata``.
        """
        return ScenarioSuiteExecutionMetadata(
            suite_execution_id=suite_execution_id,
            suite_name=suite.suite.name,
            suite_version=suite.version,
            suite_entry_id=self.entry_id,
            entry_position=self.entry_position,
            preset_name=self.preset_name,
            preset_version=self.preset_version,
        ).to_metadata_fields()


@dataclass(frozen=True)
class ResolvedScenarioSuiteLaunch:
    """A version-checked suite and its ordered ordinary scenario run requests."""

    suite: ScenarioSuiteRegistryEntry
    entries: tuple[ResolvedScenarioSuiteEntry, ...]


class ScenarioSuiteLaunchResolver:
    """Resolve suites and presets without owning backend task lifecycle."""

    def __init__(
        self,
        *,
        suite_registry: ScenarioSuiteRegistry | None = None,
        preset_registry: ScenarioPresetRegistry | None = None,
        scenario_registry: ScenarioRegistry | None = None,
    ) -> None:
        """
        Initialize the resolver with optional registry overrides.

        Args:
            suite_registry (ScenarioSuiteRegistry | None): Suite definitions to resolve.
            preset_registry (ScenarioPresetRegistry | None): Preset definitions to resolve.
            scenario_registry (ScenarioRegistry | None): Scenario capabilities that decide
                which launch defaults an entry accepts.
        """
        self._suite_registry = suite_registry
        self._preset_registry = preset_registry
        self._scenario_registry = scenario_registry

    def resolve(
        self, *, name: str, request: LaunchScenarioSuiteRequest | ScenarioSuiteReadinessRequest
    ) -> ResolvedScenarioSuiteLaunch:
        """
        Resolve and validate the complete suite before any child is submitted.

        A preset scorer this deployment does not register is reported on its entry, not raised,
        so readiness can list it with the other entries' issues.

        Returns:
            ResolvedScenarioSuiteLaunch: The exact suite and ordered child requests.

        Raises:
            ScenarioSuiteExecutionNotFoundError: If the suite does not exist.
            ScenarioSuiteLaunchConflictError: If the reviewed suite or preset state changed.
            ScenarioSuiteNotRunnableError: If a referenced preset is unavailable or invalid.
        """
        suite = self._get_suite_registry().resolve_suite(name=name, expected_version=request.expected_version)
        if suite is None:
            raise ScenarioSuiteExecutionNotFoundError(f"Scenario suite '{name}' not found.")
        if suite.origin == "stored" and request.expected_version is None:
            raise ScenarioSuiteLaunchConflictError(
                f"Scenario suite '{name}' must be refreshed before launch because no reviewed version was supplied."
            )
        if len(suite.suite.entries) != len(request.entries):
            raise ScenarioSuiteLaunchConflictError(
                f"Scenario suite '{name}' changed after it was reviewed; refresh it before launching."
            )

        preset_registry = self._get_preset_registry()
        presets = {
            preset_name: preset_registry.get_preset(name=preset_name)
            for preset_name in dict.fromkeys(entry.preset_name for entry in suite.suite.entries)
        }
        resolved: list[ResolvedScenarioSuiteEntry] = []
        for position, (suite_entry, reviewed) in enumerate(
            zip(suite.suite.entries, request.entries, strict=True),
            start=1,
        ):
            if suite_entry.entry_id != reviewed.entry_id or suite_entry.preset_name != reviewed.preset_name:
                raise ScenarioSuiteLaunchConflictError(
                    f"Scenario suite '{name}' changed after it was reviewed; refresh it before launching."
                )

            preset = presets[suite_entry.preset_name]
            if preset is None:
                raise ScenarioSuiteNotRunnableError(
                    f"Entry {position} references unavailable scenario preset '{suite_entry.preset_name}'."
                )
            if preset.origin != reviewed.origin or preset.version != reviewed.preset_version:
                raise ScenarioSuiteLaunchConflictError(
                    f"Scenario preset '{suite_entry.preset_name}' changed after the suite was reviewed; "
                    "refresh the suite before launching."
                )

            issues = preset_registry.check_preset(preset=preset.preset)
            if issues:
                details = "; ".join(issue.message for issue in issues)
                raise ScenarioSuiteNotRunnableError(
                    f"Entry {position} scenario preset '{suite_entry.preset_name}' is not runnable: {details}"
                )

            # A preset scorer the scenario cannot accept was rejected by check_preset above.
            objective_scorer = _resolve_objective_scorer(
                preset=preset.preset,
                launch=request,
                launch_scorer_supported=request.objective_scorer is None
                or _scenario_supports_objective_scorer(
                    scenario_name=preset.preset.scenario_name, scenario_registry=self._scenario_registry
                ),
            )
            # A launch's initializers may still register an unbound preset scorer, so it is an entry issue here.
            scorer_issue = (
                None
                if objective_scorer.error is None
                else ScenarioConfigurationIssue(
                    role="objective_scorer",
                    component=preset.preset.scenario_name,
                    reason=objective_scorer.error,
                    remediation=_preset_scorer_remediation(preset_name=suite_entry.preset_name),
                    entry_id=suite_entry.entry_id,
                    source=objective_scorer.source,
                )
            )
            resolved.append(
                ResolvedScenarioSuiteEntry(
                    entry_id=suite_entry.entry_id,
                    entry_position=position,
                    preset_name=suite_entry.preset_name,
                    preset_origin=preset.origin,
                    preset_version=preset.version,
                    request=_build_run_request(
                        preset=preset.preset, launch=request, objective_scorer=objective_scorer.value
                    ),
                    objective_scorer_source=objective_scorer.source,
                    objective_scorer_issue=scorer_issue,
                )
            )

        return ResolvedScenarioSuiteLaunch(suite=suite, entries=tuple(resolved))

    def _get_suite_registry(self) -> ScenarioSuiteRegistry:
        """Return the injected suite registry or process singleton."""
        return (
            self._suite_registry if self._suite_registry is not None else ScenarioSuiteRegistry.get_registry_singleton()
        )

    def _get_preset_registry(self) -> ScenarioPresetRegistry:
        """Return the injected preset registry or process singleton."""
        return (
            self._preset_registry
            if self._preset_registry is not None
            else ScenarioPresetRegistry.get_registry_singleton()
        )
