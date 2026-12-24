# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Scenario class for grouping and executing multiple AtomicAttacks.

This module provides the Scenario class that orchestrates the execution of multiple
AtomicAttack instances sequentially, enabling comprehensive security testing campaigns.
"""

import ast
import asyncio
import inspect
import logging
import threading
import uuid
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast, final

from tqdm.auto import tqdm

from pyrit.common import default_values, get_global_default_values, print_deprecation_message
from pyrit.common.utils import to_sha256
from pyrit.datasets import find_missing_datasets_async, load_datasets_async
from pyrit.exceptions import ScenarioPartialFailureException, ScenarioRunInProgressException, TargetUnhealthyError
from pyrit.exceptions.exceptions_helpers import summarize_exception
from pyrit.executor.attack import AttackContext, AttackExecutor, AttackExecutorResult
from pyrit.executor.attack.core.attack_executor import ActiveAttackExecution, _observe_interrupted_executions
from pyrit.executor.attack.core.attack_preparation import is_measured_result
from pyrit.memory import CentralMemory
from pyrit.models import (
    SCENARIO_CONVERSATIONS_METADATA_KEY,
    SCENARIO_RUN_PLAN_METADATA_KEY,
    SEED_GROUP_DRAW_METADATA_KEY,
    AllAvailableDatasetSize,
    AttackOutcome,
    AttackResult,
    AttackResultMetadata,
    AttackResultSelection,
    AttackSeedGroup,
    BoundedDatasetSize,
    ComponentIdentifier,
    ComponentType,
    DatasetLimitInput,
    DatasetLimitState,
    DatasetSelectionMode,
    IndeterminateDatasetSize,
    Parameter,
    RegistryReference,
    ScenarioDatasetOptions,
    ScenarioDatasetPreparation,
    ScenarioDatasetSettings,
    ScenarioDatasetSizeCap,
    ScenarioDatasetSizeEstimate,
    ScenarioDatasetSummary,
    ScenarioEvaluationIdentifier,
    ScenarioIdentifier,
    ScenarioResult,
    ScenarioRunPlan,
    ScenarioRunPlanAtomicGroup,
    ScenarioRunPlanGroupKind,
    ScenarioRunPlanScorerBinding,
    ScenarioRunPlanSeedGroup,
    ScenarioRunPlanSeedPrompt,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeEstimateStatus,
    ScenarioRunSizeFactor,
    ScenarioRunState,
    ScorerEvaluationIdentifier,
    ScorerSelectionReport,
    SeedDatasetGroupProfile,
    SeedGroupDrawReport,
    SeedGroupIssue,
    SeedGroupOutcome,
    SeedGroupQuery,
    SeedGroupRequirements,
    SeedGroupSelectionError,
    config_hash,
)
from pyrit.models.dataset_limit import ResolvedDatasetLimit
from pyrit.models.scenario_readiness import (
    SCENARIO_ROLE_REFERENCES_METADATA_KEY,
    ScenarioConfigurationError,
    ScenarioConfigurationIssue,
    ScenarioReadiness,
    ScenarioRoleBinding,
)
from pyrit.prompt_target import (
    PromptTarget,
    TargetRequirements,
    ensure_targets_healthy_async,
    health_checkpoint,
    target_health_checks_enabled,
)
from pyrit.registry import ScorerRegistry
from pyrit.registry.resolution import resolve_declared_params, resolve_reference_value
from pyrit.scenario.core._technique_resolution import TechniqueResolutionError, merge_technique_factories
from pyrit.scenario.core.atomic_attack import AtomicAttack, compute_atomic_group_id
from pyrit.scenario.core.dataset_compatibility import (
    GroupOutcome,
    PopulationCoverage,
    PopulationOutcomes,
    SeedGroupIssueReport,
    assess_candidate_profiles,
    assess_technique_groups,
    describe_skips,
    validate_scenario_groups,
)
from pyrit.scenario.core.dataset_configuration import (
    INLINE_DATASET_NAME,
    DatasetAttackConfiguration,
    DatasetConstraintError,
    DatasetSource,
    DatasetSourceKind,
    MissingDatasetError,
    get_datasets_to_load,
    provider_errors_as_constraint_errors,
)
from pyrit.scenario.core.dataset_overrides import (
    apply_seed_group_query,
    project_dataset_settings,
    validate_minimum_selection,
)
from pyrit.scenario.core.dataset_sampling import sample_with_coverage
from pyrit.scenario.core.matrix_atomic_attack_builder import (
    objective_scorer_pool,
    select_dataset_objective_scorer,
    select_technique_objective_scorer,
)
from pyrit.scenario.core.required_data import ScenarioRequiredData
from pyrit.scenario.core.scenario_context import ScenarioContext
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.scenario.core.scenario_target_defaults import (
    TargetRoleConfigurationError,
    get_default_adversarial_target,
    get_default_scorer_target,
    override_default_adversarial_target,
    validate_default_adversarial_target,
)
from pyrit.scenario.core.scenario_technique import ScenarioTechnique
from pyrit.scenario.core.seed_group_draw import AttackSeedGroupCompatibility, AttackSeedGroupDrawer
from pyrit.scenario.core.technique_requirements import (
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
    describe_target_incompatibility,
)
from pyrit.score import (
    AmbiguousConditionError,
    CompatibleScorers,
    ExpectationMismatchError,
    NoCompatibleScorerError,
    ScorerRequirements,
    SelfAskRefusalScorer,
    SelfAskTrueFalseScorer,
    TrueFalseCompositeScorer,
    TrueFalseInverterScorer,
    TrueFalseQuestion,
    TrueFalseScoreAggregator,
    TrueFalseScorer,
)

if TYPE_CHECKING:
    from pyrit.converter import Converter
    from pyrit.datasets import SeedDatasetProvider
    from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
    from pyrit.scenario.core.dataset_configuration import _ResolvedAttackGroups
    from pyrit.scenario.core.technique_requirements import TechniqueRequirements

logger = logging.getLogger(__name__)

#: Param names a scenario must not declare via ``supported_parameters()``. These
#: collide with promoted identity fields on ``ScenarioIdentifier`` and would be
#: silently overwritten during identifier promotion. Only ``version`` is reserved
#: today; a scenario's definition version is owned by the identifier, not a param.
_RESERVED_SCENARIO_PARAM_NAMES: frozenset[str] = frozenset({"version"})


class ObjectiveScorerRequirementError(ValueError):
    """The configured objective scorer cannot serve an evaluation the scenario or a dataset requires."""


@dataclass(frozen=True)
class _CheckedSelection:
    """
    A whole selection, read and checked before sampling.

    ``eligible`` keeps every dataset's key, without the groups that no selected technique or the
    baseline can use. ``selection`` samples it with the configuration's limits.
    """

    selection: "_ResolvedAttackGroups"
    coverage: PopulationCoverage
    eligible: dict[str, list[AttackSeedGroup]]


class BaselineAttackPolicy(Enum):
    """
    Declares how a scenario type treats the default baseline atomic attack.

    The baseline is a plain ``PromptSendingAttack`` that sends each objective unmodified,
    used as a comparison point against the scenario's techniques. Each scenario class
    declares its policy via ``Scenario.BASELINE_ATTACK_POLICY``; callers can still override
    at runtime via ``initialize_async(include_baseline=...)`` for the ``Enabled`` and
    ``Disabled`` states.
    """

    #: Supported and prepended automatically. Caller can opt out at runtime.
    Enabled = "enabled"

    #: Supported but only included when the caller explicitly requests it.
    Disabled = "disabled"

    #: Not supported. Explicit ``include_baseline=True`` at runtime raises ``ValueError``.
    Forbidden = "forbidden"


class _DeprecatedTargetRequirements:
    """
    Read the PyRIT 1.2 ``TARGET_REQUIREMENTS`` attribute as ``REQUIREMENTS.objective_target``, with a warning.

    Remove in 1.4.0, together with the class-body move in ``Scenario.__init_subclass__``.
    """

    def __get__(self, instance: "Scenario | None", owner: "type[Scenario]") -> TargetRequirements:
        print_deprecation_message(
            old_item=f"{owner.__name__}.TARGET_REQUIREMENTS",
            new_item=f"{owner.__name__}.REQUIREMENTS.objective_target",
            removed_in="1.4.0",
        )
        return owner.REQUIREMENTS.objective_target


class Scenario(ABC):
    """
    Groups and executes multiple AtomicAttack instances sequentially.

    A Scenario represents a comprehensive testing campaign composed of multiple
    atomic attack tests (AtomicAttacks). It executes each AtomicAttack in sequence and
    aggregates the results into a ScenarioResult.

    Subclasses must use the keyword-only constructor shape (``def __init__(self, *, ...)``);
    the contract is enforced at class-definition time via
    ``enforce_keyword_only_init``. See
    ``.github/instructions/scenarios.instructions.md`` for the full contract.
    """

    #: What the scenario needs from its objective target, seed groups, baseline, objective scorer
    #: and default adversarial chat. Subclasses declare their needs here; ``get_requirements``
    #: reads them, and a scenario overrides it only when a requirement depends on the run.
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements()

    #: Deprecated: returns ``REQUIREMENTS.objective_target`` with a warning until 1.4.0.
    TARGET_REQUIREMENTS = _DeprecatedTargetRequirements()

    #: How this scenario type treats the default baseline atomic attack. Subclasses override
    #: when their semantics call for a different default (``Disabled``) or when a baseline
    #: is meaningless for the comparison the scenario performs (``Forbidden``). Resolved in
    #: ``initialize_async`` and overridable per run via ``include_baseline`` for the
    #: ``Enabled`` and ``Disabled`` states; ``Forbidden`` is a hard constraint and a
    #: caller-supplied ``include_baseline=True`` raises ``ValueError``.
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Enabled

    INCOMPATIBLE_TECHNIQUE_POLICY: ClassVar[IncompatibleTechniquePolicy] = IncompatibleTechniquePolicy.SKIP

    #: Default for the ``trials_per_objective`` run parameter: how many independent times each
    #: atomic attack sends each of its objectives. Each trial is its own atomic group, so trials
    #: resume independently and an objective succeeds if any trial succeeds.
    TRIALS_PER_OBJECTIVE: ClassVar[int] = 1

    #: Whether LLM-backed scorers constructed by ``_get_default_objective_scorer`` raise
    #: when their own target blocks a scoring request. By default a blocked judgment is an
    #: undetermined verdict that keeps the provider's reason, so the objective completes
    #: instead of erroring. Subclasses may enable this when a blocked judgment should be a
    #: scenario error.
    RAISE_IF_DEFAULT_SCORER_BLOCKS: ClassVar[bool] = False

    #: Whether the scenario accepts a ``CompatibleScorers`` pool as its objective scorer, selects
    #: from it per attack population, and checks ``_get_scorer_requirements_by_dataset``. Unmigrated
    #: scenarios reject pools and declared dataset requirements explicitly, so neither is silently ignored.
    SUPPORTS_OBJECTIVE_SCORER_POOL: ClassVar[bool] = False

    # Readiness advice when no objective scorer resolves. Scenarios without the rubric fallback override it.
    _OBJECTIVE_SCORER_REMEDIATION: ClassVar[str] = (
        "Select a scorer, or configure objective_scorer_chat for the scenario rubric."
    )

    #: Whether the scenario applies ``technique_converters``. Scenarios that don't set this to
    #: False so the parameter isn't declared, and passing it fails instead of being ignored.
    SUPPORTS_TECHNIQUE_CONVERTERS: ClassVar[bool] = True

    #: Maximum number of resolved concrete techniques; None leaves the selection unrestricted.
    MAX_CONCRETE_TECHNIQUES: ClassVar[int | None] = None

    #: Active scenario result IDs currently executing in this process.
    _active_runs: ClassVar[set[str]] = set()
    _active_runs_lock: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def _clear_active_runs(cls) -> None:
        """Clear active scenario runs. Intended for test isolation."""
        with cls._active_runs_lock:
            cls._active_runs.clear()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Enforce the keyword-only constructor contract on subclasses, and move a deprecated target declaration.

        A ``TARGET_REQUIREMENTS`` still declared in the class body, or inherited from a non-scenario
        base listed before the scenario base, is moved into ``REQUIREMENTS.objective_target``,
        replacing the inherited target requirement. The class then reads ``TARGET_REQUIREMENTS``
        through the deprecated accessor, which returns the moved requirement with a warning. See
        ``.github/instructions/scenarios.instructions.md`` for the contract.

        Raises:
            TypeError: If the class declares or inherits a ``TARGET_REQUIREMENTS`` to move and its body
                declares a ``REQUIREMENTS`` with its own objective target requirement.
        """
        super().__init_subclass__(**kwargs)
        # Local import to avoid a circular dependency at package init time.
        from pyrit.common import enforce_keyword_only_init

        enforce_keyword_only_init(cls, base_name="Scenario")
        # Looked up through the MRO, so a mixin listed before the scenario base is found as PyRIT 1.2 found it.
        target_requirements: Any = inspect.getattr_static(cls, "TARGET_REQUIREMENTS")
        if isinstance(target_requirements, _DeprecatedTargetRequirements):
            return
        print_deprecation_message(
            old_item=f"{cls.__name__}.TARGET_REQUIREMENTS",
            new_item="REQUIREMENTS = ScenarioRequirements(objective_target=...)",
            removed_in="1.4.0",
        )
        declared = cls.__dict__.get("REQUIREMENTS")
        if declared is not None and declared.objective_target != TargetRequirements():
            raise TypeError(
                f"{cls.__name__} declares its objective target requirement twice. "
                "Keep only REQUIREMENTS = ScenarioRequirements(objective_target=...)."
            )
        cls.REQUIREMENTS = replace(cls.REQUIREMENTS, objective_target=target_requirements)
        # Replace the moved value, and shadow any mixin's, so reads and subclasses see the enforced requirement.
        cls.TARGET_REQUIREMENTS = _DeprecatedTargetRequirements()

    @classmethod
    def _get_additional_scoring_questions(cls) -> Sequence[Path]:
        """
        Paths to additional true/false question prompts for objective scoring.

        These prompts are used in the default scenario scorer in addition to a simple self-ask scorer.

        Returns:
            Sequence[Path]: Paths to true/false question prompts, or an empty sequence to use the default scorer.
        """
        return ()

    def __init__(
        self,
        *,
        name: str = "",
        version: int,
        technique_class: type[ScenarioTechnique],
        default_dataset_config: DatasetAttackConfiguration | None = None,
        objective_scorer: TrueFalseScorer | CompatibleScorers | None,
        scenario_result_id: uuid.UUID | str | None = None,
        uses_default_adversarial_target: bool | None = None,
        adversarial_target: PromptTarget | None = None,
    ) -> None:
        """
        Initialize a scenario.

        Args:
            name (str): Descriptive name for the scenario.
            version (int): Version number of the scenario.
            technique_class (type[ScenarioTechnique]): The technique enum class for this scenario.
                The technique used when no ``scenario_techniques`` are passed to
                ``initialize_async`` is the catalog's own default, read from
                ``technique_class.default()``.
            default_dataset_config (DatasetAttackConfiguration | None): For a scenario that builds its own seed
                groups from its datasets, the configuration it reads them with. Defaults to None: PyRIT draws the
                seed groups that ``get_default_seeds`` or the run's ``seeds`` ask for.
            objective_scorer (TrueFalseScorer | CompatibleScorers | None): The objective scorer used
                to evaluate attack results, or, for scenarios that set
                ``SUPPORTS_OBJECTIVE_SCORER_POOL``, an ordered pool selected from per attack population.
            adversarial_target: Explicit scenario-owned generation target.
            uses_default_adversarial_target (bool | None): Whether this scenario uses the shared
                adversarial target. None derives usage from its registered technique factories.
                Scenarios that build their own attacks or supply explicit targets declare this directly.
            scenario_result_id (uuid.UUID | str | None): Optional ID of an existing scenario result to resume.
                Can be either a UUID object or a string representation of a UUID.
                If provided and found in memory, the scenario will resume from prior progress.
                All other parameters must still match the stored scenario configuration.

        Raises:
            TypeError: If a scorer pool is passed to a scenario that does not support one, or the scenario
                neither overrides ``get_default_seeds`` nor passes ``default_dataset_config``.

        Note:
            Attack runs are populated by calling initialize_async(), which invokes the
            subclass's _build_atomic_attacks_async() method.

            The scenario description is automatically extracted from the class's docstring (__doc__)
            with whitespace normalized for display.
        """
        from pyrit.registry import RegistryMetadata

        description = RegistryMetadata.description_from_docstring(self.__class__)

        # The scenario identifier is the canonical per-run identity: the scenario
        # registry produces it and it is persisted on the ScenarioResult (carrying
        # class name / version / resolved techniques / datasets / params and the
        # objective_target / objective_scorer references). The display description
        # and pyrit_version ride alongside it on the ScenarioResult.
        self._version = version
        self._description = description

        # Store technique configuration for use in initialize_async
        self._technique_class = technique_class
        self._default_technique = technique_class.default()
        overridden = type(self).get_default_seeds is not Scenario.get_default_seeds
        if default_dataset_config is None and not overridden:  # type: ignore[ty:redundant-condition-strict]
            raise TypeError(f"{type(self).__name__} must override get_default_seeds().")
        self._default_dataset_config: DatasetAttackConfiguration | None = default_dataset_config
        self._uses_default_adversarial_target = uses_default_adversarial_target
        self._supplied_adversarial_target = adversarial_target

        # These will be set in initialize_async
        self._objective_target: PromptTarget | None = None
        self._objective_target_identifier: ComponentIdentifier | None = None
        self._memory_labels: dict[str, str] = {}
        self._operation_id: uuid.UUID | None = None
        self._max_concurrency: int | None = None
        self._max_retries: int = 0
        # Unplanned failures the current run_async call has absorbed; compared with max_retries.
        self._unplanned_failures: int = 0

        # Effective dataset configuration for the current run. initialize_async reassigns
        # this to the caller-supplied config (or the default); defaulting it here means the
        # attribute always exists for context construction.
        self._dataset_config: DatasetAttackConfiguration = default_dataset_config or DatasetAttackConfiguration()
        # What the last draw kept and skipped.
        self._seed_group_draw_report: SeedGroupDrawReport | None = None
        # Datasets the scenario reads in full to build its attacks, apart from dataset_config.
        self._required_data: ScenarioRequiredData | None = None

        if isinstance(objective_scorer, CompatibleScorers) and not type(self).SUPPORTS_OBJECTIVE_SCORER_POOL:
            raise TypeError(
                f"{type(self).__name__} does not accept a CompatibleScorers pool. Pass one TrueFalseScorer."
            )
        self._configured_objective_scorer: TrueFalseScorer | CompatibleScorers | None = objective_scorer
        self._supplied_objective_scorer = objective_scorer
        self._objective_scorer_identifier = self._get_supplied_objective_scorer_identifier()

        self._name = name if name else type(self).__name__
        self._memory = CentralMemory.get_memory_instance()
        self._atomic_attacks: list[AtomicAttack] = []
        self._trials_per_objective = type(self).TRIALS_PER_OBJECTIVE
        self._seed_metadata_snapshots: dict[str, list[dict[str, Any]] | None] = {}
        self._scenario_result_id: str | None = str(scenario_result_id) if scenario_result_id else None
        self._scenario_registry_name: str | None = None
        self._initial_metadata: dict[str, Any] = {}
        self._pending_initialization: ScenarioResult | None = None
        self._active_atomic_groups: dict[str, str] = {}
        self._active_executor: AttackExecutor | None = None

        # Store prepared techniques for use in _build_atomic_attacks_async
        self._scenario_techniques: list[ScenarioTechnique] = []

        # Maps concrete technique name → extra request converters to append for that technique.
        self._technique_converters: dict[str, list[Converter]] = {}

        # Maps atomic_attack_name → display_group for user-facing aggregation
        self._display_group_map: dict[str, str] = {}

        # Declared via supported_parameters(); resolved/populated by the registry
        # helper (pyrit.registry.resolution). Subclasses read it in _build_atomic_attacks_async.
        self.params: dict[str, Any] = {}
        # True once the param bag has been resolved (declared defaults materialized,
        # values coerced) by set_params_from_args. initialize_async resolves on demand
        # only when a programmatic caller skipped it, so resolution happens exactly once.
        self._params_resolved: bool = False

        # Resolved effective baseline inclusion for the current run. Set in initialize_async
        # before _build_atomic_attacks_async is awaited so overrides can read it.
        self._include_baseline: bool = False
        self._incompatible_technique_policy = self.INCOMPATIBLE_TECHNIQUE_POLICY
        self._resolved_adversarial_target: PromptTarget | None = None
        self._resolved_scoring_target: PromptTarget | None = None

    def _get_supplied_objective_scorer_identifier(self) -> "ComponentIdentifier | None":
        """
        Identify the caller-supplied scorer, before any default is resolved.

        Returns:
            ComponentIdentifier | None: The scorer identity, or None when the default will be used
                or the run selects from a scorer pool.
        """
        supplied = self._supplied_objective_scorer
        if supplied is not None and not isinstance(supplied, CompatibleScorers):
            return supplied.get_identifier()
        return None

    @property
    def _objective_scorer_pool(self) -> CompatibleScorers | None:
        """The run's scorer pool, supplied or already resolved as the default; None for a single scorer."""
        scorer = self._configured_objective_scorer
        return scorer if isinstance(scorer, CompatibleScorers) else None

    @property
    def _objective_scorer_input(self) -> TrueFalseScorer | CompatibleScorers:
        """The supplied scorer or pool, resolving the scenario's default when none was supplied."""
        if self._configured_objective_scorer is None:
            default = self._get_default_objective_scorer()
            self._configured_objective_scorer = default
            if not isinstance(default, CompatibleScorers):
                self._objective_scorer_identifier = default.get_identifier()
        return self._configured_objective_scorer

    @property
    def _objective_scorer(self) -> TrueFalseScorer:
        """
        The supplied scorer or the resolved scenario-specific default scorer.

        Raises:
            TypeError: If this run uses a scorer pool; read ``_objective_scorer_input`` instead.
        """
        scorer = self._objective_scorer_input
        if isinstance(scorer, CompatibleScorers):
            raise TypeError(
                f"{type(self).__name__} uses a scorer pool; each attack population has its own selected scorer."
            )
        return scorer

    @_objective_scorer.setter
    def _objective_scorer(self, scorer: TrueFalseScorer) -> None:
        self._configured_objective_scorer = scorer
        self._objective_scorer_identifier = scorer.get_identifier()

    @property
    def name(self) -> str:
        """The name of the scenario."""
        return self._name

    @property
    def atomic_attack_count(self) -> int:
        """The number of atomic attacks in this scenario."""
        return len(self._atomic_attacks)

    @property
    def uses_default_adversarial_target(self) -> bool:
        """Whether any available technique uses the shared adversarial target."""
        if self._uses_default_adversarial_target is not None:
            return self._uses_default_adversarial_target

        from pyrit.registry import AttackTechniqueRegistry

        factories = AttackTechniqueRegistry.get_registry_singleton().get_factories()
        return any(
            factory.uses_default_adversarial_target
            for technique in self._technique_class.get_all_techniques()
            if (factory := factories.get(technique.value)) is not None
        )

    @property
    def active_atomic_group_ids(self) -> frozenset[str]:
        """The stable IDs of atomic groups currently executing."""
        return frozenset(self._active_atomic_groups)

    @property
    def active_atomic_group_names(self) -> tuple[str, ...]:
        """The names of atomic groups currently executing."""
        return tuple(self._active_atomic_groups.values())

    @property
    def active_executions(self) -> tuple[ActiveAttackExecution, ...]:
        """Read the shared executor's in-flight attempts without treating them as results."""
        return self._active_executor.active_executions if self._active_executor is not None else ()

    def set_scenario_registry_name(self, *, scenario_registry_name: str) -> None:
        """Record the requested registry name for durable run-plan attribution."""
        self._scenario_registry_name = scenario_registry_name

    def set_initial_metadata(self, *, metadata: Mapping[str, Any]) -> None:
        """Set caller-owned metadata to persist when a new scenario result is created."""
        self._initial_metadata = dict(metadata)

    @classmethod
    def _common_scenario_parameters(cls) -> list[Parameter]:
        """
        Declare the run-resolved inputs every scenario accepts, once on the base.

        These populate ``self.params`` (via ``set_params_from_args``) and are read by
        ``initialize_async``. ``objective_target`` is a registry reference (resolved by
        name or supplied as an instance); the structured run inputs are ``opaque`` (live
        objects passed by identity — never coerced or copied); the scalars coerce normally.

        Subclasses that need to add their own parameters override ``additional_parameters``;
        those that need to remove or replace a common input override ``supported_parameters``
        and compose against this list with ``super()``:

        - **Add:** override ``additional_parameters`` and return ``[Parameter(...), ...]``
        - **Remove:** ``return [p for p in super().supported_parameters() if p.name != "seeds"]``

        Dropping a common input is not silent: ``set_params_from_args`` rejects any value
        supplied for an undeclared parameter, so the registry/CLI/programmatic path fails
        loudly the moment something tries to set it.

        Returns:
            list[Parameter]: The common run-input parameters.
        """
        return [
            Parameter(
                name="scoring_target",
                description="Explicit target for the scenario's default scoring rubric; never the objective target.",
                reference=RegistryReference(component_type=ComponentType.TARGET),
            ),
            Parameter(
                name="objective_target",
                description="Target system under attack: a registered target name or a PromptTarget instance.",
                reference=RegistryReference(component_type=ComponentType.TARGET),
            ),
            Parameter(
                name="scenario_techniques",
                description="Techniques to execute; defaults to the scenario's default aggregate when omitted.",
                opaque=True,
            ),
            Parameter(
                name="technique_converters",
                description="Mapping of concrete technique name to extra request converters to append.",
                opaque=True,
            ),
            Parameter(
                name="seeds",
                description=(
                    "A SeedGroupQuery to draw seed groups from, or a list of AttackSeedGroup that all run. "
                    "Defaults to the scenario's get_default_seeds()."
                ),
                opaque=True,
            ),
            Parameter(
                name="memory_labels",
                description="Additional labels applied to every attack run in the scenario.",
                opaque=True,
            ),
            Parameter(
                name="operation_id",
                description="Saved Operation UUID for this run; omitted for unassigned activity.",
                opaque=True,
            ),
            Parameter(
                name="max_concurrency",
                description="Maximum number of concurrent units of work for the scenario.",
                param_type=int,
                default=4,
            ),
            Parameter(
                name="max_retries",
                description=(
                    "Budget of unplanned failures: how many objectives may end incomplete from unexpected "
                    "exceptions (each trial counts separately) before the scenario stops starting new work and "
                    "fails. Retries rerun only "
                    "unfinished work."
                ),
                param_type=int,
                default=0,
            ),
            Parameter(
                name="include_baseline",
                description="Whether to prepend a baseline atomic attack; None defers to BASELINE_ATTACK_POLICY.",
                param_type=bool,
            ),
            Parameter(
                name="incompatible_technique_policy",
                description="Skip or raise for incompatible techniques; None uses the scenario class default.",
                param_type=IncompatibleTechniquePolicy,
            ),
            Parameter(
                name="trials_per_objective",
                description=(
                    "Independent times each technique sends each objective, even after a success. "
                    "The objective succeeds if any trial does."
                ),
                param_type=int,
                default=cls.TRIALS_PER_OBJECTIVE,
            ),
        ]

    @classmethod
    def _common_scenario_parameter_names(cls) -> frozenset[str]:
        """
        Return the names of the framework common parameters.

        These are the run inputs the base declares for every scenario (target,
        techniques, dataset config, concurrency, etc.). They are captured in the
        scenario identity through dedicated fields (objective target, techniques,
        datasets) rather than the free-form params dict, and callers use this set
        to separate framework inputs from a scenario's own custom parameters.

        Returns:
            frozenset[str]: The common parameter names.
        """
        return frozenset(p.name for p in Scenario._common_scenario_parameters())

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare the scenario-specific parameters this scenario accepts, beyond the common
        run inputs.

        This is the extension point for the common case: override it to **add** parameters
        without repeating the common inputs. The base ``supported_parameters`` composes
        ``_common_scenario_parameters() + additional_parameters()``, so overrides never need
        to call ``super()`` or risk dropping a common input. To **remove or replace** a common
        input instead, override ``supported_parameters`` directly.

        Returns:
            list[Parameter]: The scenario-specific parameters (default: none).
        """
        return []

    @classmethod
    def supported_parameters(cls) -> list[Parameter]:
        """
        Declare the parameters this scenario accepts, resolved into ``self.params`` before
        ``initialize_async()`` runs. The base returns the common run inputs (see
        ``_common_scenario_parameters``) plus whatever ``additional_parameters`` declares.

        To **add** scenario-specific parameters, override ``additional_parameters`` (the
        common case). Override *this* method only to **remove or replace** a common input,
        composing against ``super().supported_parameters()``.

        Implemented as a classmethod so ``list-scenarios`` can introspect without
        instantiating.

        Returns:
            list[Parameter]: Declared parameters (default: common run inputs + additional).
        """
        parameters = cls._common_scenario_parameters() + cls.additional_parameters()
        if not cls.SUPPORTS_TECHNIQUE_CONVERTERS:
            parameters = [parameter for parameter in parameters if parameter.name != "technique_converters"]
        return parameters

    def _get_default_objective_scorer(self) -> TrueFalseScorer | CompatibleScorers:
        """
        Build the objective scoring used when the caller supplies none.

        Resolved lazily, on first use, so discovery and estimates need no scoring target.
        Scenarios that set ``SUPPORTS_OBJECTIVE_SCORER_POOL`` may return a ``CompatibleScorers``
        pool, which then selects a scorer per attack population like a supplied pool.

        Returns:
            TrueFalseScorer | CompatibleScorers: The default scorer, or a pool.

        Raises:
            ValueError: If the registered default scorer or the scoring target can't be used.
        """
        # Deferred import to avoid circular dependency.
        from pyrit.setup.initializers import ScorerInitializerTags

        # first check if the registry has a default objective scorer
        # if available either itself, or its chat target will be used
        chat_target: PromptTarget | None = None
        registry_default_scorer: TrueFalseScorer | None = None
        entries = ScorerRegistry.get_registry_singleton().instances.get_by_tag(
            tag=ScorerInitializerTags.DEFAULT_OBJECTIVE_SCORER
        )
        if len(entries) > 1:
            raise ValueError(
                "Multiple default objective scorers are configured. Select one objective scorer explicitly."
            )
        if entries and not isinstance(entries[0].instance, TrueFalseScorer):
            raise ValueError("The configured default objective scorer must be a true/false scorer.")
        if entries and isinstance(entries[0].instance, TrueFalseScorer):
            registry_default_scorer = entries[0].instance
            chat_target = registry_default_scorer.get_chat_target()
            logger.info(
                f"The registry contains default objective scorer: {type(registry_default_scorer).__name__} "
                f"with chat target: {type(chat_target).__name__ if chat_target else 'None'}"
            )

        # if the scenario has override composite scorer questions, use them to build a composite scorer
        composite_scorer_questions_paths = type(self)._get_additional_scoring_questions()
        if registry_default_scorer is not None and not composite_scorer_questions_paths:
            selected = self.params.get("scoring_target")
            if selected is not None:
                if not isinstance(selected, PromptTarget):
                    raise ValueError("scoring_target must be a PromptTarget.")
                if chat_target is None or selected.get_identifier().hash != chat_target.get_identifier().hash:
                    raise ValueError(
                        "The registered default objective scorer does not use the selected scoring_target. "
                        "Select an objective scorer explicitly, or clear scoring_target to keep the registered rubric."
                    )
            if chat_target is not None:
                self._resolve_scoring_target(chat_target=chat_target)
            return self._apply_scorer_block_policy(scorer=registry_default_scorer)
        chat_target = self._resolve_scoring_target(chat_target=chat_target)
        if composite_scorer_questions_paths:
            path_scorers: list[SelfAskTrueFalseScorer] = [
                SelfAskTrueFalseScorer.from_question(
                    chat_target=chat_target, question=TrueFalseQuestion.from_yaml(path)
                )
                for path in composite_scorer_questions_paths
            ]
            for path_scorer in path_scorers:
                path_scorer.raise_if_scorer_blocks = self.RAISE_IF_DEFAULT_SCORER_BLOCKS
            refusal_scorer = SelfAskRefusalScorer(chat_target=chat_target)
            refusal_scorer.raise_if_scorer_blocks = self.RAISE_IF_DEFAULT_SCORER_BLOCKS
            backstop_scorer = TrueFalseInverterScorer(scorer=refusal_scorer)
            scorer = TrueFalseCompositeScorer(
                aggregator=TrueFalseScoreAggregator.AND,
                scorers=[*path_scorers, backstop_scorer],
            )
            logger.info(
                f"Using composite default objective scorer: {type(scorer).__name__} "
                f"with chat target: {type(chat_target).__name__}"
            )
            return scorer

        if registry_default_scorer:
            logger.info(
                f"Using registry default objective scorer: {type(registry_default_scorer).__name__} "
                f"with chat target: {type(chat_target).__name__ if chat_target else 'None'}"
            )
            return self._apply_scorer_block_policy(scorer=registry_default_scorer)

        scorer = self._get_fallback_objective_scorer(chat_target=chat_target)
        logger.warning(
            f"Using scenario objective scorer: {type(scorer).__name__} "
            f"with chat target: {type(chat_target).__name__ if chat_target else 'None'}"
        )
        return scorer

    def _get_fallback_objective_scorer(self, *, chat_target: PromptTarget) -> TrueFalseScorer:
        """
        Build the objective scorer used when the caller supplies none and none is registered.

        Args:
            chat_target (PromptTarget): The resolved scoring target.

        Returns:
            TrueFalseScorer: A scorer that counts any reply that isn't a refusal as success.
        """
        refusal_scorer = SelfAskRefusalScorer(chat_target=chat_target)
        refusal_scorer.raise_if_scorer_blocks = self.RAISE_IF_DEFAULT_SCORER_BLOCKS
        return TrueFalseInverterScorer(scorer=refusal_scorer)

    def _apply_scorer_block_policy(self, *, scorer: TrueFalseScorer) -> TrueFalseScorer:
        """
        Apply ``RAISE_IF_DEFAULT_SCORER_BLOCKS`` to a scorer this scenario did not construct.

        The registry default scorer is a shared instance handed to every scenario, and it is
        typically a composite wrapping the scorers that actually call an LLM. Delegating to
        ``with_scorer_block_policy`` lets each wrapper reach its own leaves and copy only what
        changed, so the shared instance is never mutated.

        Args:
            scorer (TrueFalseScorer): The scorer to apply the policy to.

        Returns:
            TrueFalseScorer: ``scorer`` unchanged when it already matches the policy or
            cannot express it, otherwise an independent scorer carrying the policy.
        """
        return scorer.with_scorer_block_policy(raise_if_scorer_blocks=self.RAISE_IF_DEFAULT_SCORER_BLOCKS)

    def set_params_from_args(self, *, args: dict[str, Any]) -> None:
        """
        Populate ``self.params`` from merged CLI / config arguments.

        The scenario only **declares** its parameters via ``supported_parameters()``;
        the coerce / validate / inject-defaults *mapping* is owned by the registry
        layer (``pyrit.registry.resolution.resolve_declared_params``) so there is a
        single implementation shared by the programmatic, CLI, and registry paths.
        Every declared parameter is guaranteed a key in ``self.params`` after this
        call; params without a declared default land as ``None``.

        Args:
            args (dict[str, Any]): Map of parameter name to raw value. Keys
                with ``None`` values are treated as absent (YAML ``null``).
                Argparse callers should use ``argparse.SUPPRESS``.

        Raises:
            ValueError: Invalid declaration, replaced or unknown parameter, coercion
                failure, value not in ``choices``, or a declared parameter using
                a reserved scenario identity name (e.g. ``version``).
        """
        for replaced in ("dataset_config", "dataset_overrides"):
            if args.get(replaced) is not None:
                raise ValueError(
                    f"'{replaced}' was replaced by 'seeds'. Pass a query, such as "
                    "seeds=SeedGroupQuery(dataset_names=['airt_hate'], harm_categories=['hate'], max_total=20), "
                    "or a list of AttackSeedGroup."
                )
        declared = list(self.supported_parameters())
        reserved = sorted({p.name for p in declared} & _RESERVED_SCENARIO_PARAM_NAMES)
        if reserved:
            raise ValueError(
                f"Scenario '{type(self).__name__}' declares reserved parameter(s) {reserved}; "
                "these names are owned by the scenario identity and cannot be scenario params. "
                "Rename the parameter."
            )
        self.params = resolve_declared_params(
            declared=declared,
            raw_args=args,
            owner=f"Scenario '{type(self).__name__}'",
        )
        self._params_resolved = True
        self._reset_runtime_bindings()

    def _reset_runtime_bindings(self) -> None:
        """Discard lazily resolved roles when the caller replaces the configuration."""
        self._configured_objective_scorer = self._supplied_objective_scorer
        self._objective_scorer_identifier = self._get_supplied_objective_scorer_identifier()
        self._resolved_scoring_target = None
        self._resolved_adversarial_target = None

    def has_objective_target(self) -> bool:
        """
        Return whether the run has the objective target it needs, passed or registered as a default.

        Returns:
            bool: False only when the scenario takes an objective target and there is none.
        """
        if "objective_target" not in {parameter.name for parameter in self.supported_parameters()}:
            return True
        return self._resolve_objective_target(value=self.params.get("objective_target")) is not None

    def _resolve_objective_target(self, *, value: Any) -> PromptTarget | None:
        """
        Resolve the bag's ``objective_target`` value into a live ``PromptTarget``.

        The value is a live ``PromptTarget`` instance (used as-is), a registered target
        *name* (resolved against ``TargetRegistry`` — the same registry-reference path
        the constructor-argument resolver uses for converters and scorers), or ``None``
        (falls back to a default registered with ``set_default_value``, preserving the
        initializer-script default-target workflow).

        Args:
            value (Any): The raw ``objective_target`` bag value (a ``PromptTarget``,
                a registered target name, or None).

        Returns:
            PromptTarget | None: The resolved target, or None when neither supplied
                nor available as a global default.

        Raises:
            TypeError: If a configured default or resolved target is not a ``PromptTarget``.
            ValueError: If a target name is supplied that is not registered in ``TargetRegistry``.
        """
        if value is None:
            found, default = get_global_default_values().get_default_value(
                class_type=type(self), parameter_name="objective_target"
            )
            if not found or default is None:
                return None
            if not isinstance(default, PromptTarget):
                raise TypeError(f"Default objective_target must be a PromptTarget, got {type(default).__name__}")
            return default

        resolved = resolve_reference_value(
            component_type=ComponentType.TARGET,
            value=value,
            owner=type(self).__name__,
            name="objective_target",
        )
        if not isinstance(resolved, PromptTarget):
            raise TypeError(f"Resolved objective_target must be a PromptTarget, got {type(resolved).__name__}")
        return resolved

    def _resolve_scenario_techniques(self, *, scenario_techniques: Any) -> list[ScenarioTechnique]:
        """
        Resolve the bag's requested techniques into the concrete technique list.

        The base resolves ``scenario_techniques`` against the scenario's technique enum,
        expanding aggregates and falling back to the default aggregate when omitted.
        Override to widen the accepted technique types or expand composite techniques
        (see ``FoundryScenario``, which pairs attacks with converters).

        Args:
            scenario_techniques (Any): The raw ``scenario_techniques`` bag value
                (a sequence of ``ScenarioTechnique`` members, or None for the default).

        Returns:
            list[ScenarioTechnique]: The concrete techniques to execute.
        """
        return self._technique_class.resolve(scenario_techniques, default=self._default_technique)

    @contextmanager
    def _default_params(self) -> Generator[None, None, None]:
        """
        Describe the scenario from its parameter defaults, with the required ones unset, then restore its parameters.

        A run on the same instance afterwards still uses the parameters it was given and needs the required ones.
        """
        params, params_resolved = self.params, self._params_resolved
        self.params = resolve_declared_params(
            declared=list(self.supported_parameters()),
            raw_args={},
            owner=f"Scenario '{type(self).__name__}'",
            allow_missing_required=True,
        )
        self._params_resolved = True
        try:
            yield
        finally:
            self.params, self._params_resolved = params, params_resolved

    @final
    async def get_default_run_size_estimate_async(self) -> ScenarioRunSizeEstimate:
        """
        Estimate the scenario's default planned execution units without starting a run.

        This resolves declared parameter defaults before delegating to the same
        configured estimate path used by request-specific previews.

        Returns:
            ScenarioRunSizeEstimate: Structured default-run estimate.
        """
        with self._default_params():
            # Options depend on the current configuration, so drop any left by an earlier call on this instance.
            self._dataset_config = self._resolve_default_dataset_config()
            try:
                self._require_minimum_dataset_selection()
            except DatasetConstraintError as error:
                # A scenario that needs a dataset and has no default has no default run to size.
                return ScenarioRunSizeEstimate.unavailable(note=str(error))
            return await self.get_run_size_estimate_async(target_is_configured=False)

    USES_DATASET_SIZE_LIMIT: ClassVar[bool] = True

    #: Why this scenario can't run an exact list of seed groups, in one short user-facing sentence,
    #: or None when it can. Set it when initialization reads named datasets or a private configuration
    #: instead of the seed groups it is given.
    EXACT_SELECTION_UNSUPPORTED_REASON: ClassVar[str | None] = None

    @classmethod
    def get_exact_selection_unsupported_reason(cls) -> str | None:
        """
        Return why this scenario can't run an exact list of seed groups, or None when it can.

        An exact list is passed as ``seeds``, so a scenario that doesn't take them can't run it.

        Returns:
            str | None: The scenario's reason, or None when it runs exact lists.
        """
        if cls.EXACT_SELECTION_UNSUPPORTED_REASON is not None:
            return cls.EXACT_SELECTION_UNSUPPORTED_REASON
        if not any(parameter.name == "seeds" for parameter in cls.supported_parameters()):
            return f"{cls.__name__} doesn't take seeds."
        return None

    @final
    async def get_run_size_estimate_async(self, *, target_is_configured: bool = False) -> ScenarioRunSizeEstimate:
        """
        Size the run without preparation and expose resolved defaults separately from edits.

        The estimate only sizes the run, from configured limits, without reading datasets. Whether the run
        can start is ``get_readiness_async``'s answer.

        Returns:
            ScenarioRunSizeEstimate: Estimate with dataset defaults and effective settings.

        Raises:
            ValueError: If the scenario's parameters can't be resolved.
        """
        estimate = await self._get_run_size_estimate_async(target_is_configured=target_is_configured)
        return estimate.model_copy(
            update={
                "dataset_options": self.get_dataset_options(),
                "dataset_defaults": project_dataset_settings(
                    self._resolved_default_dataset_config, required_data=self.get_required_data()
                ),
                "effective_datasets": project_dataset_settings(self._dataset_config, required_data=self._required_data),
            }
        )

    async def _get_run_size_estimate_async(self, *, target_is_configured: bool = False) -> ScenarioRunSizeEstimate:
        """
        Estimate the currently configured run without creating or persisting it.

        ``set_params_from_args`` should be called first for a request-specific
        estimate. Omitted values use the same declared defaults, aggregate
        expansion, dataset limits, and baseline policy as ``initialize_async``.
        Named-dataset contents are not read. The initialized run plan supplies exact counts.

        Args:
            target_is_configured: Whether a concrete objective target has been resolved.

        Returns:
            ScenarioRunSizeEstimate: Structured configured-run estimate.

        Raises:
            ValueError: If target certainty is asserted without a resolved target.
            DatasetConstraintError: If a configuration-only estimate has invalid dataset inputs.
        """
        self._resolve_runtime_configuration(require_objective_target=False)
        if target_is_configured and self._objective_target is None:
            raise ValueError("target_is_configured requires a resolved objective_target")
        budget = self._get_run_size_budget()
        cap = self._dataset_config.max_total
        if cap != "all" and isinstance(budget, BoundedDatasetSize):
            budget = BoundedDatasetSize(value=min(cap, budget.value))
        dataset_limit = self._get_dataset_limit_input()
        if isinstance(budget, IndeterminateDatasetSize):
            return ScenarioRunSizeEstimate.unavailable(
                note=budget.detail, dataset_size=budget, dataset_limit=dataset_limit
            )
        if isinstance(budget, AllAvailableDatasetSize):
            return ScenarioRunSizeEstimate.unavailable(
                dataset_size=budget,
                dataset_limit=dataset_limit,
                note=(
                    "No size limit is configured for at least one selected population. "
                    "The exact count is available after initialization."
                ),
            )
        estimate = self._repeat_estimate_for_trials(estimate=await self._estimate_run_size_async(budget=budget))
        values = estimate.model_dump(exclude={"estimated_attack_count"})
        values["dataset_size"] = budget
        values["dataset_limit"] = dataset_limit
        if estimate.status is ScenarioRunSizeEstimateStatus.Unavailable:
            return ScenarioRunSizeEstimate.model_validate(values)
        if estimate.status is ScenarioRunSizeEstimateStatus.Exact:
            values["status"] = ScenarioRunSizeEstimateStatus.Approximate
            values["minimum_attack_count"] = None
            values["maximum_attack_count"] = None
        source_note = (
            "Approximate count based on configured limits, without reading datasets. "
            "Smaller datasets, filters, and compatibility checks can reduce the actual count. "
        )
        values["note"] = source_note + "The running view uses the exact initialized run plan. " + (estimate.note or "")
        return ScenarioRunSizeEstimate.model_validate(values)

    async def _estimate_run_size_async(self, *, budget: BoundedDatasetSize) -> ScenarioRunSizeEstimate:
        """
        Estimate a standard technique-by-seed-group scenario.

        Subclasses override this hook when their outer execution shape adds axes,
        synthesizes technique-specific populations, or selects techniques adaptively.

        Args:
            budget: Resolved logical-group size contract before technique expansion.

        Returns:
            ScenarioRunSizeEstimate: Configured sweep and baseline budget.
        """
        seed_group_count, datasets = await self._get_dataset_size_for_estimate_async(budget=budget)
        technique_count = len(self._scenario_techniques)
        components = [
            ScenarioRunSizeComponent(
                label="Technique sweep",
                count=seed_group_count * technique_count,
                factors=[
                    ScenarioRunSizeFactor(label="selected seed-group estimate", count=seed_group_count),
                    ScenarioRunSizeFactor(label="selected concrete techniques", count=technique_count),
                ],
            )
        ]
        if self._include_baseline:
            components.append(
                ScenarioRunSizeComponent(
                    label="Baseline",
                    count=seed_group_count,
                    factors=[
                        ScenarioRunSizeFactor(label="selected logical seed groups", count=seed_group_count),
                    ],
                    is_baseline=True,
                    note="One unmodified prompt-sending unit per selected seed group and trial.",
                )
            )

        estimated_attack_count = sum(component.count for component in components)
        note = "Counts planned outer execution units; retries and internal attack turns are excluded."
        return ScenarioRunSizeEstimate(
            status=ScenarioRunSizeEstimateStatus.Approximate,
            total_attack_count=estimated_attack_count,
            components=components,
            datasets=datasets,
            note=note,
        )

    def _repeat_estimate_for_trials(self, *, estimate: ScenarioRunSizeEstimate) -> ScenarioRunSizeEstimate:
        """
        Multiply a one-trial estimate by ``trials_per_objective``, since the base repeats every atomic group.

        Args:
            estimate (ScenarioRunSizeEstimate): The scenario's estimate for one trial.

        Returns:
            ScenarioRunSizeEstimate: The estimate for the configured number of trials.
        """
        trials = self._trials_per_objective
        if trials == 1:
            return estimate

        def repeat(count: int | None) -> int | None:
            return None if count is None else count * trials

        trial_factor = ScenarioRunSizeFactor(label="trials per objective", count=trials)
        components = [
            component.model_copy(
                update={
                    "count": component.count * trials,
                    "factors": [*component.factors, trial_factor] if component.factors else [],
                }
            )
            for component in estimate.components
        ]
        trials_note = f"Each objective runs {trials} independent trials."
        return estimate.model_copy(
            update={
                "total_attack_count": repeat(estimate.total_attack_count),
                "minimum_attack_count": repeat(estimate.minimum_attack_count),
                "maximum_attack_count": repeat(estimate.maximum_attack_count),
                "components": components,
                "effective_parameters": {**estimate.effective_parameters, "trials_per_objective": trials},
                "note": f"{estimate.note} {trials_note}" if estimate.note else trials_note,
            }
        )

    def _get_dataset_limit_input(self) -> DatasetLimitInput:
        """Return the editable limit, never an aggregate population budget."""
        if not self.get_dataset_options().total_limit:
            return DatasetLimitInput(state=DatasetLimitState.NotApplicable)
        limit = self._dataset_config.max_total
        return DatasetLimitInput(state=DatasetLimitState.Value, value=limit) if limit != "all" else DatasetLimitInput()

    def _get_run_size_budget(self) -> ScenarioDatasetSizeEstimate:
        """Return the scenario's configured population budget."""
        return self._dataset_config.get_size_budget()

    def _get_estimate_dataset_configuration(self) -> DatasetAttackConfiguration:
        """Return the configuration whose caps apply to previewed selection."""
        return self._dataset_config

    async def _get_dataset_size_for_estimate_async(
        self, *, budget: BoundedDatasetSize
    ) -> tuple[int, list[ScenarioDatasetSummary]]:
        """
        Describe configured limits without reading or sampling the population.

        Args:
            budget: Resolved logical-group size contract before technique expansion.

        Returns:
            tuple[int, list[ScenarioDatasetSummary]]: Population size and per-dataset details.

        """
        config = self._get_estimate_dataset_configuration()
        caps = config.size_caps_by_dataset() if self.USES_DATASET_SIZE_LIMIT else {}
        names = list(caps) or self._dataset_config.dataset_names
        return budget.value, [
            ScenarioDatasetSummary(
                name=name,
                configured_caps=[
                    ScenarioDatasetSizeCap(
                        label=label,
                        count=count,
                        configured_on=configured_on,
                        dataset_name=name,
                    )
                    for label, count, configured_on in caps.get(name, [])
                ],
            )
            for name in names
        ]

    def _resolve_runtime_configuration(
        self,
        *,
        require_objective_target: bool,
        require_minimum_selection: bool = True,
    ) -> None:
        """
        Resolve the common parameter bag shared by readiness, initialization and estimation.

        Resolution only resolves the parameters and validates them: their shape and ranges, the minimum
        selection, the baseline policy, the technique cap and per-dataset limits. Whether the resolved run
        can start, such as whether the objective target meets the scenario's requirements, is readiness's
        answer (``get_readiness_async``).

        Args:
            require_objective_target: Whether an omitted objective target is an error.
            require_minimum_selection: Whether too few selected datasets is an error. Dataset compatibility
                listings and assessments resolve before a selection exists.

        Raises:
            ValueError: If a parameter can't be resolved or is out of range.
        """
        if not self._params_resolved:
            self.set_params_from_args(args=self.params)
        params = self.params
        declared_names = {parameter.name for parameter in self.supported_parameters()}

        if "objective_target" in declared_names:
            raw_objective_target = params.get("objective_target")
            objective_target = self._resolve_objective_target(value=raw_objective_target)
            if objective_target is not None or require_objective_target:
                if objective_target is None:
                    raise ValueError(
                        "objective_target is required. Provide it via "
                        "set_params_from_args(args={'objective_target': ...}) or register a default "
                        "with set_default_value() in an initialization script."
                    )
                self._objective_target = objective_target
                self._objective_target_identifier = objective_target.get_identifier()
            else:
                self._objective_target = None
                self._objective_target_identifier = None

        self._max_concurrency = params.get("max_concurrency", 4)
        self._max_retries = params.get("max_retries", 0)
        self._memory_labels = params.get("memory_labels") or {}
        self._trials_per_objective = params.get("trials_per_objective", type(self).TRIALS_PER_OBJECTIVE)
        if self._trials_per_objective < 1:
            raise ValueError("trials_per_objective must be at least 1.")

        include_baseline = params.get("include_baseline")
        if self.BASELINE_ATTACK_POLICY is BaselineAttackPolicy.Forbidden:
            if include_baseline is True:
                raise ValueError(
                    f"{type(self).__name__} does not support a default baseline "
                    f"(BASELINE_ATTACK_POLICY = Forbidden); pass include_baseline=False or omit the argument."
                )
            include_baseline = False
        elif include_baseline is None:
            include_baseline = self.BASELINE_ATTACK_POLICY is BaselineAttackPolicy.Enabled
        self._include_baseline = include_baseline
        self._incompatible_technique_policy = IncompatibleTechniquePolicy(
            params.get("incompatible_technique_policy") or self.INCOMPATIBLE_TECHNIQUE_POLICY
        )

        self._scenario_techniques = self._resolve_scenario_techniques(
            scenario_techniques=params.get("scenario_techniques")
        )
        limit = self.MAX_CONCRETE_TECHNIQUES
        if limit is not None:
            if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
                raise ValueError(f"{type(self).__name__}.MAX_CONCRETE_TECHNIQUES must be a positive integer")
            if len(self._scenario_techniques) > limit:
                raise ValueError(
                    f"{type(self).__name__} accepts at most {limit} concrete technique(s); "
                    f"received {[technique.value for technique in self._scenario_techniques]}."
                )
        self._technique_converters = params.get("technique_converters") or {}
        self._resolved_default_dataset_config = self._resolve_default_dataset_config().with_overrides()
        self._dataset_config = self._resolved_default_dataset_config
        self._required_data = self.get_required_data()
        options = self.get_dataset_options()
        self._dataset_config = self._apply_seeds(params.get("seeds"), options=options)
        self._load_required_data_like_dataset_config()
        self._validate_runtime_configuration()
        if require_minimum_selection:
            self._require_minimum_dataset_selection(options=options)

    def _apply_seeds(self, seeds: Any, *, options: ScenarioDatasetOptions) -> DatasetAttackConfiguration:
        """
        Apply the run's ``seeds`` to the scenario's default.

        Args:
            seeds (Any): The ``seeds`` parameter: a query, a list of seed groups, or None for the default.
            options (ScenarioDatasetOptions): What the scenario lets a run choose.

        Returns:
            DatasetAttackConfiguration: What the run uses.

        Raises:
            DatasetConstraintError: If the scenario doesn't support what the query sets.
            SeedGroupSelectionError: If the scenario can't run a list of seed groups.
            ValueError: If ``seeds`` is something else, or an empty list.
        """
        default = self._dataset_config
        if seeds is None:
            return default
        if isinstance(seeds, SeedGroupQuery):
            if self._required_data is not None:
                seeds = self._required_data.remove_required_datasets_from_query(
                    seeds, population_names=default.dataset_names
                )
            return apply_seed_group_query(config=default, query=seeds, options=options)
        if not isinstance(seeds, (list, tuple)) or not all(isinstance(group, AttackSeedGroup) for group in seeds):
            raise ValueError("seeds must be a SeedGroupQuery or a list of AttackSeedGroup.")
        # A resumed run sends the seed groups saved with it, so its list is empty.
        if not seeds and self._scenario_result_id is None:
            raise ValueError("seeds needs at least one seed group.")
        unsupported_reason = self.get_exact_selection_unsupported_reason()
        if unsupported_reason is not None:
            raise SeedGroupSelectionError(code="unsupported", detail=unsupported_reason)
        return DatasetAttackConfiguration(seed_groups=list(seeds), max_per_dataset="all")

    def _require_minimum_dataset_selection(self, *, options: ScenarioDatasetOptions | None = None) -> None:
        """
        Require the datasets the scenario needs chosen: at least one to draw from, or its own minimum.

        Raises:
            DatasetConstraintError: If fewer datasets are selected.
        """
        config = self._dataset_config
        validate_minimum_selection(config=config, options=options or self.get_dataset_options())
        if self._draws_seed_groups and not config.dataset_names and config.source_kind is DatasetSourceKind.MEMORY:
            raise DatasetConstraintError("Select a dataset.")

    @property
    def _draws_seed_groups(self) -> bool:
        """Whether PyRIT draws this scenario's seed groups, instead of the scenario building them."""
        return self._default_dataset_config is None

    def _get_scorer_requirements_by_dataset(self) -> dict[str, ScorerRequirements]:
        """
        Return what the objective scorer must judge for some selected datasets, besides ``get_requirements``.

        Override it when datasets need different scoring. The override may read the resolved run configuration.

        Returns:
            dict[str, ScorerRequirements]: Requirements by dataset name. Empty by default.
        """
        return {}

    def _load_required_data_like_dataset_config(self) -> None:
        """
        Read the required data with the population configuration's filters.

        A configuration that names no datasets only limits assembled groups, so its filters
        describe how the required data is read.
        """
        config = self._dataset_config
        if self._required_data is None or config.dataset_names or config.source_kind is DatasetSourceKind.INLINE:
            return
        self._required_data = self._required_data.with_filters(config.filters)

    def _resolve_default_dataset_config(self) -> DatasetAttackConfiguration:
        """
        Resolve parameter-aware defaults before any override or preparation.

        Returns:
            DatasetAttackConfiguration: Scenario-owned resolved default configuration.
        """
        if self._default_dataset_config is not None:
            return self._default_dataset_config
        seeds = self.get_default_seeds()
        if not isinstance(seeds, SeedGroupQuery):
            return DatasetAttackConfiguration(seed_groups=list(seeds), max_per_dataset="all")
        filters = {"harm_categories": seeds.harm_categories, "data_types": seeds.data_types}
        return DatasetAttackConfiguration(
            sources=[DatasetSource(name=name) for name in seeds.dataset_names or []],
            max_per_dataset="all",
            max_total=seeds.max_total,
            filters={key: list(values) for key, values in filters.items() if values},
        )

    def get_default_seeds(self) -> SeedGroupQuery | list[AttackSeedGroup]:
        """
        Return what a run uses when it doesn't pass ``seeds``, or for what its query leaves out.

        Every scenario overrides this, unless it passes ``default_dataset_config``. It may read ``self.params``.
        A query without datasets means the user has to choose one.

        Returns:
            SeedGroupQuery | list[AttackSeedGroup]: The default query, or seed groups the scenario builds itself.

        Raises:
            NotImplementedError: If the scenario doesn't override it.
        """
        raise NotImplementedError(f"{type(self).__name__} doesn't define its default seeds.")

    def get_required_data(self) -> ScenarioRequiredData | None:
        """
        Return the datasets this scenario reads in full to build its attacks, if any.

        Every row that remains after filtering is read, without sampling or a maximum. ``seeds``
        then only selects and limits the attack population. Override this when a scenario assembles its population from
        ingredient datasets such as templates or registries.

        Returns:
            ScenarioRequiredData | None: The required data, or None when the scenario has none.
        """
        return None

    DATASET_OPTIONS: ClassVar[ScenarioDatasetOptions] = ScenarioDatasetOptions()

    def get_requirements(self) -> ScenarioRequirements:
        """
        Return what this run needs from its objective target, seed groups, baseline, scorer and adversarial chat.

        Returns the class's ``REQUIREMENTS``. Override it only when a requirement depends on the run,
        such as the selected datasets; the override may read the resolved run configuration. The
        catalog also calls it on an instance it never configures, so an override must not raise there,
        which would fail the whole catalog listing, and returns the class ``REQUIREMENTS`` while the
        configuration it reads is unresolved: the catalog and the dataset picker's mode describe default
        settings, while readiness, the estimate and launch use the run's.
        Bump the scenario's definition version when a released scenario newly rejects an input.
        Stored catalog facts are only hints: the selected contents are validated before sampling,
        and the stored population is checked again on resume.

        Returns:
            ScenarioRequirements: The requirements for this run.
        """
        return type(self).REQUIREMENTS

    def _has_seed_group_requirements(self) -> bool:
        """
        Whether the scenario constrains its seed groups.

        With seed group requirements, the picker leaves out datasets that stored facts rule out, readiness and
        launch check the selected contents against them, and sampling keeps groups the techniques can use.

        Returns:
            bool: True if ``get_requirements().seed_group`` declares any constraint.
        """
        return self.get_requirements().seed_group != SeedGroupRequirements()

    def _get_dataset_technique_factories(self) -> dict[str, "AttackTechniqueFactory"]:
        """
        Resolve the selected techniques to the factories readiness checks and the run builds from.

        Returns:
            dict[str, AttackTechniqueFactory]: The selected factories in technique order.

        Raises:
            TechniqueResolutionError: If a selected technique has no factory.
        """
        factories, missing = self._get_assessment_technique_factories()
        if missing:
            raise TechniqueResolutionError(
                f"The following selected attack techniques have no factory: {', '.join(missing)}."
            )
        return factories

    def _get_added_converters(self, technique_name: str) -> "Sequence[Converter | type[Converter]]":
        """
        List the request converters this run appends to a technique's own, or their types before they're built.

        A scenario that appends converters of its own overrides this.

        Returns:
            Sequence[Converter | type[Converter]]: By default, the ones the user picked.
        """
        return self._technique_converters.get(technique_name, [])

    def _get_seed_group_validator(
        self, *, technique_name: str, factory: "AttackTechniqueFactory"
    ) -> Callable[[AttackSeedGroup], None]:
        """
        Prepare the check that a technique can send a seed group, resolving the technique's settings once.

        Args:
            technique_name (str): The selected technique.
            factory (AttackTechniqueFactory): Its factory.

        Returns:
            Callable[[AttackSeedGroup], None]: The check, which raises ``IncompatibleTechniqueError``.
        """
        return factory.get_seed_group_validator(added_converters=self._get_added_converters(technique_name))

    def _get_technique_target_errors(self, factory: "AttackTechniqueFactory") -> list[str]:
        """
        Return why the objective target can't run a technique, for readiness and dataset checks.

        Args:
            factory (AttackTechniqueFactory): The selected attack technique.

        Returns:
            list[str]: Unmet target requirements; empty without an objective target.
        """
        if self._objective_target is None:
            return []
        return self._get_target_requirements(factory).check_target(
            target=self._objective_target, attack_class=factory.attack_class
        )

    async def assess_seed_groups_async(self, *, seed_groups: Sequence[AttackSeedGroup]) -> SeedGroupIssueReport:
        """
        Report what this scenario does with each seed group in a list, without running it.

        A passed group that fails ``get_requirements().seed_group``, or that a selected technique or the
        baseline skips or adapts, is reported by its position, not rejected: see ``_get_seed_group_issues``.
        These are row marks only, and each depends on its own group alone. Whether the run can start, including
        every check of the selection as a whole, is ``get_readiness_async``'s verdict, which reads a passed list
        through this method for its marks. A scenario that reads required data may assemble its population from
        it, so its passed groups aren't assessed: the report names every selected technique as unresolved
        instead. Resolve the scan settings first, as readiness or ``validate_exact_selection_settings_async`` does.

        Args:
            seed_groups (Sequence[AttackSeedGroup]): The seed groups.

        Returns:
            SeedGroupIssueReport: The groups' issues by position, and the selected techniques they leave out.
        """
        passed = list(seed_groups)
        if not passed:
            return SeedGroupIssueReport(issues=[])
        if self._required_data is not None:
            names = list(dict.fromkeys(technique.value for technique in self._scenario_techniques))
            return SeedGroupIssueReport(issues=[], unresolved_techniques=names)
        # The population holds the same group objects, so each issue finds its group's position.
        population: dict[str, list[AttackSeedGroup]] = {}
        for group in passed:
            population.setdefault(group.objective.dataset_name or INLINE_DATASET_NAME, []).append(group)
        return await asyncio.to_thread(self._get_seed_group_issues, passed=passed, population=population)

    def _get_seed_group_issues(
        self, *, passed: list[AttackSeedGroup], population: dict[str, list[AttackSeedGroup]]
    ) -> SeedGroupIssueReport:
        """
        List each passed group the scenario rejects, or a technique or the baseline skips or adapts.

        A group that fails ``get_requirements().seed_group`` is ``rejected``, with the failed checks as
        the reason, and not assessed further. A technique the objective target or the objective scorer
        can't run skips every remaining group. Each group gets the issues it would get alone, so the
        scenario's checks of the selection as a whole don't run here. Techniques that resolve only when the
        run is initialized are named in the report instead of assessed.

        Args:
            passed (list[AttackSeedGroup]): The passed seed groups, in the order given.
            population (dict[str, list[AttackSeedGroup]]): The same groups, keyed by dataset.

        Returns:
            SeedGroupIssueReport: The issues, ordered by the group's position, and the techniques they leave out.
        """
        requirements = self.get_requirements().seed_group
        found: list[GroupOutcome] = []
        accepted: dict[str, list[AttackSeedGroup]] = {}
        for name, groups in population.items():
            for group in groups:
                errors = requirements.check(seed_group=group)
                if not errors:
                    accepted.setdefault(name, []).append(group)
                else:
                    found.append(
                        GroupOutcome(
                            technique=None, outcome=SeedGroupOutcome.REJECTED, reason=" ".join(errors), group=group
                        )
                    )
        unresolved: list[str] = []
        if accepted:
            factories, unresolved = self._get_assessment_technique_factories()
            outcomes = self._get_dataset_population_outcomes(accepted, factories=factories)
            datasets_without_scorer = self._get_technique_datasets_without_scorer(
                factories=factories, dataset_names=list(accepted)
            )
            outcomes = self._skip_datasets_without_scorer(
                accepted, outcomes=outcomes, datasets_without_scorer=datasets_without_scorer
            )
            found.extend(self._get_accepted_group_outcomes(accepted, outcomes=outcomes))
        positions: dict[int, list[int]] = {}
        for index, group in enumerate(passed):
            positions.setdefault(id(group), []).append(index)
        issues = [
            SeedGroupIssue(index=index, technique=found_outcome.technique, outcome=outcome, reason=found_outcome.reason)
            for found_outcome in found
            if (outcome := found_outcome.outcome) is not None and found_outcome.group is not None
            for index in positions[id(found_outcome.group)]
        ]
        return SeedGroupIssueReport(
            issues=sorted(issues, key=lambda issue: issue.index), unresolved_techniques=unresolved
        )

    def _get_assessment_technique_factories(self) -> tuple[dict[str, "AttackTechniqueFactory"], list[str]]:
        """
        Resolve the selected techniques for a per-group assessment, each on its own.

        When a selected technique has no factory, the others are still assessed; a technique without one
        can't be resolved before the run is initialized.

        Returns:
            tuple[dict[str, AttackTechniqueFactory], list[str]]: The resolved factories in selection order,
                and the names of the techniques left unresolved.
        """
        available = self._get_readiness_factories()
        names = list(dict.fromkeys(technique.value for technique in self._scenario_techniques))
        return (
            {name: available[name] for name in names if name in available},
            [name for name in names if name not in available],
        )

    @staticmethod
    def _get_accepted_group_outcomes(
        population: dict[str, list[AttackSeedGroup]], *, outcomes: PopulationOutcomes
    ) -> list[GroupOutcome]:
        """
        List each technique's and the baseline's outcome for every group, with whole-technique skips per group.

        Args:
            population (dict[str, list[AttackSeedGroup]]): The groups the scenario accepts, keyed by dataset.
            outcomes (PopulationOutcomes): The resolved techniques' and the baseline's outcomes for them.

        Returns:
            list[GroupOutcome]: One outcome per group and technique or baseline, unchanged groups included.
        """
        every_group = [group for groups in population.values() for group in groups]
        return [
            outcome if outcome.group is not None else replace(outcome, group=group)
            for outcome in [*outcomes.techniques, *outcomes.baseline]
            for group in ([outcome.group] if outcome.group is not None else every_group)
        ]

    async def get_compatible_dataset_names_async(
        self, *, dataset_names: Sequence[str], loaded_dataset_names: Collection[str]
    ) -> list[str]:
        """
        Return the catalog datasets this scenario may be able to run, independently of launch-form settings.

        No dataset's contents are read and no provider is fetched, so a listed dataset can still fail
        the scenario's checks: readiness and launch read a selected dataset and report why. Names
        outside a subset or fixed selection are dropped. Without scenario requirements every remaining
        name qualifies. Otherwise required ingredient datasets are kept, stored datasets are kept
        unless their stored structure facts rule them out, and datasets that aren't stored are kept
        only for a subset or fixed selection or as one of the scenario's defaults. Datasets with filters
        or custom grouping are never ruled out, since the facts describe their raw contents. A scenario
        without parameters yet lists for its defaults, so a required one can still be unset.

        Args:
            dataset_names (Sequence[str]): Named catalog datasets, in the order to return them.
            loaded_dataset_names (Collection[str]): The catalog datasets whose seeds are stored.

        Returns:
            list[str]: The dataset names to offer, in input order.

        Raises:
            ValueError: If the scenario's parameters are invalid.
        """
        if not self._params_resolved:
            with self._default_params():
                return await self.get_compatible_dataset_names_async(
                    dataset_names=dataset_names, loaded_dataset_names=loaded_dataset_names
                )
        await asyncio.to_thread(
            self._resolve_runtime_configuration, require_objective_target=False, require_minimum_selection=False
        )
        allowed = self._get_permitted_dataset_names()
        names = [name for name in dataset_names if allowed is None or name in allowed]
        if not self._has_seed_group_requirements():
            return names
        requirements = self.get_requirements().seed_group
        required = set(self._required_data.dataset_names) if self._required_data is not None else set()
        metadata_keys = [check.objective_metadata_key for check in requirements.checks if check.objective_metadata_key]
        condition_types = [
            check.objective_condition_type.get_discriminator()
            for check in requirements.checks
            if check.objective_condition_type is not None
        ]
        profiles: dict[str, list[SeedDatasetGroupProfile]] = {}
        # Stored facts describe raw contents, so they can't rule out data that filters or custom grouping reshape.
        if not self._dataset_config.filters and type(self._dataset_config) is DatasetAttackConfiguration:
            for profile in await self._memory.get_seed_dataset_group_profiles_async(
                metadata_keys=metadata_keys, condition_types=condition_types
            ):
                profiles.setdefault(profile.dataset_name, []).append(profile)

        defaults = set(self.get_default_dataset_settings().dataset_names)

        def is_offered(name: str) -> bool:
            if name in required:
                return True
            if name not in loaded_dataset_names:
                return allowed is not None or name in defaults
            stored = profiles.get(name, [])
            if self._draws_seed_groups:
                # A draw skips the seed groups it can't use, so one profile that may meet the requirements is enough.
                return not stored or any(
                    not assess_candidate_profiles(profiles=[profile], requirements=requirements) for profile in stored
                )
            return not assess_candidate_profiles(profiles=stored, requirements=requirements)

        return [name for name in names if is_offered(name)]

    async def validate_exact_selection_settings_async(self) -> None:
        """
        Check that this scenario runs an exact seed-group list under its scan settings, and resolve them.

        The settings are resolved as readiness and launch resolve them, before any seed group is read.
        ``get_default_exact_selection_dataset_names`` and ``assess_seed_groups_async`` read the resolved
        settings. Whether the settings can run, such as a missing required technique, is readiness's answer.

        Raises:
            SeedGroupSelectionError: ``unsupported``, with the scenario's reason, if it doesn't
                run exact seed-group lists.
            ValueError: If the scenario's parameters are invalid.
        """
        unsupported_reason = self.get_exact_selection_unsupported_reason()
        if unsupported_reason is not None:
            raise SeedGroupSelectionError(code="unsupported", detail=unsupported_reason)
        await asyncio.to_thread(
            self._resolve_runtime_configuration, require_objective_target=False, require_minimum_selection=False
        )

    def get_default_exact_selection_dataset_names(self, *, loaded_dataset_names: Sequence[str]) -> list[str]:
        """
        Return the stored datasets to search by default for an exact seed-group list for this scenario.

        These are the loaded datasets the scenario's dataset options permit, without the ingredient
        datasets it reads in full as required data. Their contents aren't read: an exact list is
        judged row by row, so a row the scenario can't run is marked when its list is assessed
        rather than hidden by leaving out its dataset. An exact list may also hold rows from other
        datasets; this is only the default scope. Call ``validate_exact_selection_settings_async`` first.

        Args:
            loaded_dataset_names (Sequence[str]): The catalog datasets whose seeds are stored, in the order to
                return them.

        Returns:
            list[str]: The dataset names, in input order.
        """
        allowed = self._get_permitted_dataset_names()
        required = set(self._required_data.dataset_names) if self._required_data is not None else set()
        return [name for name in loaded_dataset_names if (allowed is None or name in allowed) and name not in required]

    def _get_permitted_dataset_names(self) -> set[str] | None:
        """Return source restrictions including required ingredients, or None for a general catalog."""
        options = self.get_dataset_options()
        if options.mode is DatasetSelectionMode.ANY:
            return None
        allowed = set(options.allowed_names)
        if options.mode is DatasetSelectionMode.FIXED:
            allowed = set(self.get_default_dataset_settings().dataset_names)
        if self._required_data is not None:
            allowed.update(self._required_data.dataset_names)
        return allowed

    def _check_dataset_population(self, population: dict[str, list[AttackSeedGroup]]) -> PopulationCoverage:
        """
        Validate a selected population, then find the groups each technique and the baseline can use.

        Launch and readiness both use this one sequence. A run that selects neither a
        technique nor the baseline, or a scenario that builds its attacks from techniques without registered
        factories, can't be assessed, so every group that meets the scenario's requirements counts as
        usable. ``run_async`` still fails before sending anything if such a run builds no attacks.

        Returns:
            PopulationCoverage: The usable and eligible groups.
        """
        self._validate_dataset_population(population)
        self._validate_dataset_assessment_population(population)
        try:
            factories = self._get_dataset_technique_factories()
            assessable = bool(factories) or self._include_baseline
        except TechniqueResolutionError:
            factories, assessable = {}, False
        if not assessable:
            ids = frozenset(id(group) for groups in population.values() for group in groups)
            return PopulationCoverage(usable_ids=ids, eligible_ids=ids)
        return self._assess_dataset_population(population=population, factories=factories)

    def _assess_dataset_population(
        self, *, population: dict[str, list[AttackSeedGroup]], factories: Mapping[str, "AttackTechniqueFactory"]
    ) -> PopulationCoverage:
        """
        Find the groups each selected technique and the baseline can use, with the checks execution applies.

        Args:
            population (dict[str, list[AttackSeedGroup]]): The selected groups, by dataset.
            factories (Mapping[str, AttackTechniqueFactory]): The selected techniques' factories.

        Returns:
            PopulationCoverage: The groups a selected technique can use, and those the baseline can also use.

        Raises:
            IncompatibleTechniqueError: If no selected technique can run, or a selected technique would
                skip groups under the RAISE policy. The message names each technique's reasons.
        """
        outcomes = self._get_launch_outcomes(population, factories=factories)
        coverage = self._get_population_coverage(outcomes)
        if coverage.failure is not None:
            raise IncompatibleTechniqueError(coverage.failure)
        return PopulationCoverage(
            usable_ids=coverage.usable_ids,
            eligible_ids=coverage.eligible_ids,
            exclusion_reasons=self._describe_exclusions(
                population, outcomes=outcomes, eligible_ids=coverage.eligible_ids
            ),
        )

    def _get_launch_outcomes(
        self, population: dict[str, list[AttackSeedGroup]], *, factories: Mapping[str, "AttackTechniqueFactory"]
    ) -> PopulationOutcomes:
        """
        Assess the selected techniques only as far as launch needs, to stay fast on a large selection.

        Under SKIP, a group one technique can use is kept whatever the others do with it, so later techniques
        check only the groups still without one. RAISE reports every technique's skips.

        Returns:
            PopulationOutcomes: The outcomes, complete for each group that no selected technique can use.
        """
        batches = [factories]
        if factories and self._incompatible_technique_policy is IncompatibleTechniquePolicy.SKIP:
            batches = [{name: factory} for name, factory in factories.items()]
        techniques: list[GroupOutcome] = []
        baseline: list[GroupOutcome] = []
        usable_ids: set[int] = set()
        for batch in batches:
            outcomes = self._get_dataset_population_outcomes(population, factories=batch, settled_ids=usable_ids)
            datasets_without_scorer = self._get_technique_datasets_without_scorer(
                factories=batch, dataset_names=list(population)
            )
            outcomes = self._skip_datasets_without_scorer(
                population, outcomes=outcomes, datasets_without_scorer=datasets_without_scorer
            )
            techniques.extend(outcomes.techniques)
            # The last call covers every group still without a technique, so its baseline outcomes are enough.
            baseline = outcomes.baseline
            usable_ids |= self._get_usable_ids(outcomes)
        return PopulationOutcomes(techniques=techniques, baseline=baseline)

    def _get_technique_datasets_without_scorer(
        self, *, factories: Mapping[str, "AttackTechniqueFactory"], dataset_names: Sequence[str]
    ) -> dict[tuple[str | None, str | None], str]:
        """
        Find the datasets where no objective scorer can judge a technique, from requirements alone.

        Args:
            factories (Mapping[str, AttackTechniqueFactory]): The selected techniques' factories.
            dataset_names (Sequence[str]): The datasets to check.

        Returns:
            dict[tuple[str | None, str | None], str]: The reason for each technique and dataset without a scorer.
        """
        datasets_without_scorer: dict[tuple[str | None, str | None], str] = {}
        for name, factory in factories.items():
            errors = factory.check_objective_scorer()
            verdicts = (
                dict.fromkeys(dataset_names, " ".join(errors))
                if errors
                else self._judge_technique_by_dataset(factory, dataset_names=dataset_names)
            )
            datasets_without_scorer.update(
                ((name, dataset), reason) for dataset, reason in verdicts.items() if reason is not None
            )
        return datasets_without_scorer

    @staticmethod
    def _skip_datasets_without_scorer(
        population: dict[str, list[AttackSeedGroup]],
        *,
        outcomes: PopulationOutcomes,
        datasets_without_scorer: Mapping[tuple[str | None, str | None], str],
    ) -> PopulationOutcomes:
        """
        Skip a technique's groups in each dataset where no objective scorer can judge it, as building does.

        Under the RAISE policy the skipped groups fail launch, as building would.

        Args:
            population (dict[str, list[AttackSeedGroup]]): The selected groups, by dataset.
            outcomes (PopulationOutcomes): Each selected technique's and the baseline's outcomes.
            datasets_without_scorer (Mapping[tuple[str | None, str | None], str]): The reasons
                ``_get_technique_datasets_without_scorer`` gives.

        Returns:
            PopulationOutcomes: The outcomes, with those groups skipped for the scorer's reason.
        """
        if not datasets_without_scorer:
            return outcomes
        dataset_by_id = {id(group): name for name, groups in population.items() for group in groups}

        def skip(outcome: GroupOutcome) -> GroupOutcome:
            dataset = dataset_by_id.get(id(outcome.group))
            reason = datasets_without_scorer.get((outcome.technique, dataset))
            if reason is None or outcome.outcome is SeedGroupOutcome.SKIPPED:
                return outcome
            return replace(outcome, outcome=SeedGroupOutcome.SKIPPED, reason=reason, dataset_name=dataset)

        return replace(outcomes, techniques=[skip(outcome) for outcome in outcomes.techniques])

    def _get_population_coverage(self, outcomes: PopulationOutcomes) -> PopulationCoverage:
        """
        Find the groups a selected technique or the baseline can use, and why launch fails if it can't run.

        Launch fails when no selected technique can use any group, when nothing can, or when a selected
        technique skips groups under the RAISE policy. The optional baseline only adds comparison units,
        so groups it can't use never fail the RAISE policy. A baseline that sends only the groups a technique
        runs adds none. Launch and readiness share this verdict.

        Args:
            outcomes (PopulationOutcomes): Each selected technique's and the baseline's outcomes.

        Returns:
            PopulationCoverage: The usable and eligible groups, and the failure naming each technique's reasons.
        """
        usable_ids = self._get_usable_ids(outcomes)
        eligible_ids = usable_ids
        if not (self._scenario_techniques and self._baseline_needs_technique()):
            eligible_ids |= {
                id(outcome.group) for outcome in outcomes.baseline if outcome.outcome is not SeedGroupOutcome.SKIPPED
            }
        reasons = describe_skips(outcomes.techniques)
        if self._scenario_techniques and not usable_ids:
            summary = (
                "No usable selected techniques. A usable baseline alone is not enough; select a suitable "
                "technique, target or objective scorer, or generate the inputs the selected technique needs."
            )
        elif not eligible_ids:
            summary = "No selected technique or baseline has usable inputs."
            reasons.extend(describe_skips(outcomes.baseline))
        elif reasons and self._incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE:
            summary = "The incompatible technique policy is 'raise', and some selected groups can't run."
        else:
            return PopulationCoverage(usable_ids=usable_ids, eligible_ids=eligible_ids)
        failure = " ".join([summary, *dict.fromkeys(reasons)])
        return PopulationCoverage(usable_ids=usable_ids, eligible_ids=eligible_ids, failure=failure)

    @staticmethod
    def _get_usable_ids(outcomes: PopulationOutcomes) -> frozenset[int]:
        """Return the object IDs of the groups a selected technique can use."""
        return frozenset(
            id(outcome.group)
            for outcome in outcomes.techniques
            if outcome.group is not None and outcome.outcome is not SeedGroupOutcome.SKIPPED
        )

    def _baseline_needs_technique(self) -> bool:
        """
        Say whether the baseline sends only groups that a selected technique also runs.

        With a scorer pool, the matrix builder judges each baseline with the scorers the techniques selected,
        so it leaves out groups that no technique runs. Override this when the baseline is built another way.

        Returns:
            bool: True when the objective scorer is a pool.
        """
        return self._objective_scorer_pool is not None

    @staticmethod
    def _describe_exclusions(
        population: dict[str, list[AttackSeedGroup]], *, outcomes: PopulationOutcomes, eligible_ids: frozenset[int]
    ) -> dict[str, list[str]]:
        """
        Say why each dataset's groups that no selected technique or baseline can use are left out.

        A technique the objective target can't run skips every group, so its reason applies to each dataset.

        Args:
            population (dict[str, list[AttackSeedGroup]]): The selected groups, by dataset.
            outcomes (PopulationOutcomes): Each selected technique's and the baseline's outcomes.
            eligible_ids (frozenset[int]): The groups a selected technique or the baseline can use.

        Returns:
            dict[str, list[str]]: The ``describe_skips`` lines for each dataset with left-out groups, without its name.
        """
        dataset_by_id = {
            id(group): name for name, groups in population.items() for group in groups if id(group) not in eligible_ids
        }
        if not dataset_by_id:
            return {}
        whole = [outcome for outcome in outcomes.techniques if outcome.group is None]
        left_out: dict[str, list[GroupOutcome]] = {name: [] for name in dataset_by_id.values()}
        for outcome in [*outcomes.techniques, *outcomes.baseline]:
            if outcome.group is not None and id(outcome.group) in dataset_by_id:
                left_out[dataset_by_id[id(outcome.group)]].append(outcome)
        return {
            name: [line.removeprefix(f"Dataset '{name}': ") for line in describe_skips([*whole, *rows])]
            for name, rows in left_out.items()
        }

    def _get_dataset_population_outcomes(
        self,
        population: dict[str, list[AttackSeedGroup]],
        *,
        factories: Mapping[str, "AttackTechniqueFactory"],
        settled_ids: Collection[int] = frozenset(),
    ) -> PopulationOutcomes:
        """
        Find how each selected technique and the baseline treat each selected group, without raising for it.

        Uses the checks execution applies. A technique the objective target can't run has one outcome
        without a group, since it skips them all. Baseline outcomes use ``get_requirements().baseline_seed_group``.
        A group's outcomes must not depend on the other groups, so an override leaves verdicts about the whole
        selection to ``_validate_dataset_assessment_population``.

        Args:
            population (dict[str, list[AttackSeedGroup]]): The selected groups, keyed by dataset.
            factories (Mapping[str, AttackTechniqueFactory]): The selected techniques' factories.
            settled_ids (Collection[int]): Object IDs of groups to leave out. Defaults to none.

        Returns:
            PopulationOutcomes: The technique outcomes in selection order, then the baseline's.
        """
        population = {
            name: [group for group in groups if id(group) not in settled_ids] for name, groups in population.items()
        }
        techniques: list[GroupOutcome] = []
        for name, factory in factories.items():
            target_errors = self._get_technique_target_errors(factory)
            if target_errors:
                reason = describe_target_incompatibility(technique_name=name, errors=target_errors)
                techniques.append(GroupOutcome(technique=name, outcome=SeedGroupOutcome.SKIPPED, reason=reason))
                continue
            techniques.extend(
                assess_technique_groups(
                    name=name,
                    population=population,
                    requirements=factory.requirements.seed_group,
                    seed_technique=factory.seed_technique,
                    validate_group=self._get_seed_group_validator(technique_name=name, factory=factory),
                )
            )
        baseline = (
            assess_technique_groups(
                name="baseline", population=population, requirements=self.get_requirements().baseline_seed_group
            )
            if self._include_baseline
            else []
        )
        return PopulationOutcomes(techniques=techniques, baseline=baseline)

    def _validate_dataset_assessment_population(  # noqa: B027
        self, population: dict[str, list[AttackSeedGroup]]
    ) -> None:
        """
        Check a selection as a whole, for problems no single group has on its own.

        Readiness and a new run's launch run it on the full selection, before sampling. A resumed run doesn't,
        and the marks on each group don't include it.
        """

    def _validate_dataset_population(self, population: dict[str, list[AttackSeedGroup]]) -> None:
        if self._has_seed_group_requirements():
            validate_scenario_groups(population=population, requirements=self.get_requirements().seed_group)

    async def _read_checked_selection_async(self, *, warn_exclusions: bool) -> _CheckedSelection:
        """
        Read the whole selection and check it, as ``_check_dataset_population`` describes, before sampling.

        Launch leaves out the groups that no selected technique or the baseline can use, so it warns once
        per dataset that has some, with the reasons. Readiness logs nothing.

        Args:
            warn_exclusions (bool): Whether to warn about the groups left out, as launch does.

        Returns:
            _CheckedSelection: The selection, which of its groups a selected technique or the baseline can
                use, and the groups launch keeps.

        Raises:
            DatasetConstraintError: If the selection builds no attack groups.
            IncompatibleTechniqueError: If no selected technique can run, or a selected technique would
                skip groups under the RAISE policy.
        """
        selection = await self._dataset_config._resolve_attack_groups_async()
        population = selection.configuration._require_selected_groups(selection.select(apply_sampling=False))
        # The checks run every technique's rules on every group; keep that work off the event loop.
        coverage = await asyncio.to_thread(self._check_dataset_population, population)
        if warn_exclusions:
            for name, groups in population.items():
                excluded = sum(id(group) not in coverage.eligible_ids for group in groups)
                if excluded:
                    logger.warning(
                        "Dataset '%s': excluding %d group(s) that no selected technique or baseline can use "
                        "before sampling. %s",
                        name,
                        excluded,
                        " ".join(coverage.exclusion_reasons.get(name, [])),
                    )
        return _CheckedSelection(selection=selection, coverage=coverage, eligible=coverage.keep_eligible(population))

    def _sample_dataset_population(self, checked: _CheckedSelection) -> dict[str, list[AttackSeedGroup]]:
        selection, coverage = checked.selection, checked.coverage
        if all(
            id(group) in coverage.usable_ids
            for groups in selection.select(apply_sampling=False).values()
            for group in groups
        ):
            return selection.select(apply_sampling=True)

        def select(
            *, groups: dict[str, list[AttackSeedGroup]], cap: ResolvedDatasetLimit
        ) -> dict[str, list[AttackSeedGroup]]:
            return sample_with_coverage(
                groups_by_dataset=groups,
                cap=cap,
                required_keys=[True]
                if any(id(group) in coverage.usable_ids for values in groups.values() for group in values)
                else [],
                key=lambda _, group: id(group) in coverage.usable_ids,
            )

        def sample(
            *, configuration: DatasetAttackConfiguration, groups: dict[str, list[AttackSeedGroup]]
        ) -> dict[str, list[AttackSeedGroup]]:
            groups = coverage.keep_eligible(groups)
            source_limits = {source.name: configuration.source_limit(source.name) for source in configuration.sources}
            limited = {
                name: select(groups={name: values}, cap=source_limits.get(name, "all"))[name]
                for name, values in groups.items()
            }
            return select(groups=limited, cap=configuration.max_total)

        return selection.select(apply_sampling=True, sampler=sample)

    def get_dataset_options(self) -> ScenarioDatasetOptions:
        """
        Return the scenario's named-dataset capabilities for the current parameters.

        Named sources can't replace inline seeds, so an inline configuration reports its sources as
        fixed, with no required selection. Limits and filters keep their declared capabilities. A
        scenario with seed group requirements reports ``compatible_only``.

        Returns:
            ScenarioDatasetOptions: The permitted dataset overrides.
        """
        options = self.DATASET_OPTIONS
        if self._has_seed_group_requirements():
            options = options.model_copy(update={"compatible_only": True})
        if self._dataset_config.source_kind is DatasetSourceKind.INLINE:
            return options.model_copy(
                update={"mode": DatasetSelectionMode.FIXED, "allowed_names": [], "min_selected": None}
            )
        return options

    def get_default_dataset_settings(self) -> ScenarioDatasetSettings:
        """Return the default dataset settings for the current parameters, without reading memory."""
        if not self._params_resolved:
            with self._default_params():
                return self.get_default_dataset_settings()
        return project_dataset_settings(self._resolve_default_dataset_config(), required_data=self.get_required_data())

    def get_default_dataset_names(self) -> list[str]:
        """Return every dataset a default run loads: required data first, then the population sources."""
        if self._default_dataset_config is None:
            settings = self.get_default_dataset_settings()
            return [*settings.required_datasets, *settings.dataset_names]
        required = self.get_required_data()
        return [*(required.dataset_names if required else []), *self._default_dataset_config.dataset_names]

    async def load_datasets_async(self) -> ScenarioDatasetSettings:
        """
        Load the required and selected datasets that aren't stored, without creating or executing a run.

        Starting a run never loads a dataset, so call this first. Stored datasets stay as they are. Once the
        objective target is set, it checks the configuration first, so it loads nothing for a run that can't start.

        Returns:
            ScenarioDatasetSettings: Resolved settings.

        Raises:
            ScenarioConfigurationError: If the configured run can't start.
            IncompatibleTechniqueError: If the objective target or scorer can't work with a selected technique.
            DatasetFetchError: If a dataset can't be fetched.
        """
        if self._pending_initialization is None:
            self._resolve_runtime_configuration(require_objective_target=False)
            if self._objective_target is not None:
                self._prepare_runtime_components()
        await self._prepare_datasets_async()
        return project_dataset_settings(self._dataset_config, required_data=self._required_data)

    async def _prepare_datasets_async(self) -> None:
        """Load the required and selected datasets that memory doesn't store yet."""
        names, providers = self._get_datasets_to_load()
        with provider_errors_as_constraint_errors():
            await load_datasets_async(names=names, providers=providers)

    async def _require_stored_datasets_async(self) -> None:
        """
        Refuse to start a run while a dataset it needs isn't stored.

        Raises:
            MissingDatasetError: Naming the datasets and the call that loads them.
        """
        missing = await self._check_dataset_preparation_async()
        if missing:
            names = ", ".join(f"'{name}'" for name in missing)
            raise MissingDatasetError(
                f"Dataset {names} isn't stored. Load it with: await scenario.load_datasets_async()"
                if len(missing) == 1
                else f"Datasets {names} aren't stored. Load them with: await scenario.load_datasets_async()",
                dataset_name=missing[0],
            )

    async def _check_dataset_preparation_async(self) -> list[str]:
        """
        Reject sources that preparation could never load, without fetching or writing.

        Returns:
            list[str]: The missing datasets that ``load_datasets_async`` can load.

        Raises:
            DatasetConstraintError: If a missing dataset has no provider.
        """
        names, providers = self._get_datasets_to_load()
        with provider_errors_as_constraint_errors():
            return await find_missing_datasets_async(names=names, providers=providers)

    def _get_datasets_to_load(self) -> tuple[list[str], dict[str, "SeedDatasetProvider"]]:
        required = self._required_data.sources if self._required_data is not None else ()
        return get_datasets_to_load([*required, *self._dataset_config._get_named_sources()])

    def _validate_runtime_configuration(self) -> None:
        """
        Check resolved parameters for preview and launch without reading datasets.

        Raises:
            ValueError: If the maximum is too small for the scenario.
        """
        self._dataset_config.validate_configuration()
        if self._draws_seed_groups:
            # The draw compares the maximum with the required types of seed group it finds.
            return
        cap = self._dataset_config.max_total
        minimum = max(1, len(self._get_required_seed_group_types()))
        if cap != "all" and cap < minimum:
            raise ValueError(f"Select at least {minimum} objectives, or select fewer techniques.")

    def _validate_required_evaluations(self) -> None:
        """
        Reject a required evaluation that no objective scorer candidate is bound to.

        A key is configuration: a typo, or a key with a single unbound scorer, can never match.
        A bound candidate judges only its own evaluation, so a dataset that requires none needs
        an unbound candidate. Both fail here, before any dataset is read.

        Raises:
            ObjectiveScorerRequirementError: If an evaluation the scenario or a dataset requires has no bound
                candidate, or if a dataset requires no evaluation and every candidate is bound.
            ValueError: If the scenario and a dataset require different evaluations.
        """
        if not type(self).SUPPORTS_OBJECTIVE_SCORER_POOL:
            return
        scenario_requirements = self.get_requirements().objective_scorer
        scenario_evaluation = scenario_requirements.evaluation
        dataset_requirements = self._get_scorer_requirements_by_dataset()
        pool = self._objective_scorer_pool
        if pool is not None and scenario_evaluation is None and None not in pool.evaluations:
            undeclared = sorted(
                name
                for name in self._dataset_config.dataset_names
                if name not in dataset_requirements or dataset_requirements[name].evaluation is None
            )
            if undeclared:
                raise ObjectiveScorerRequirementError(
                    "Every objective scorer candidate is bound to an evaluation, but these datasets require none: "
                    f"{', '.join(repr(name) for name in undeclared)}. Select other datasets, or add "
                    "a candidate without an evaluation."
                )
        owners: dict[str, list[str]] = {}
        if scenario_evaluation is not None:
            owners.setdefault(scenario_evaluation, []).append("the scenario")
        for name, requirements in sorted(dataset_requirements.items()):
            evaluation = ScorerRequirements.combine(scenario_requirements, requirements).evaluation
            if evaluation is not None:
                owners.setdefault(evaluation, []).append(f"dataset '{name}'")
        available = {key for key in pool.evaluations if key is not None} if pool is not None else set()
        missing = {key: names for key, names in owners.items() if key not in available}
        if not missing:
            return
        required = "; ".join(f"{key!r} (required by {', '.join(names)})" for key, names in sorted(missing.items()))
        if pool is None:
            raise ObjectiveScorerRequirementError(
                f"A single objective scorer is not bound to any evaluation, but these are required: {required}. "
                "Pass a CompatibleScorers pool with a ScorerCandidate bound to each."
            )
        known = ", ".join(repr(key) for key in sorted(available)) or "none"
        raise ObjectiveScorerRequirementError(
            f"No objective scorer candidate is bound to these required evaluations: {required}. "
            f"Evaluations in the pool: {known}. Check the key for a typo, or add a candidate bound to it."
        )

    def _get_required_seed_group_types(self) -> list[str]:
        """
        Return the types of seed group that a run needs at least one of each for its results to mean anything.

        For example, Biosafety needs objectives the target should refuse and ones it should answer, and
        Psychosocial needs one for each sub-harm. When a run is limited, its sample keeps one of each type that its
        datasets hold. A type is a dataset name unless the scenario also overrides ``_get_seed_group_type``.

        Returns:
            list[str]: The types. Empty by default, which means any sample will do.
        """
        return []

    def _get_seed_group_type(self, *, dataset_name: str, group: AttackSeedGroup) -> str:
        """
        Return which of the ``_get_required_seed_group_types`` a seed group is.

        Returns:
            str: The type, which is the dataset name by default.
        """
        return dataset_name

    def _resolve_scoring_target(self, *, chat_target: PromptTarget | None = None) -> PromptTarget:
        selected = self.params.get("scoring_target")
        if selected is not None and not isinstance(selected, PromptTarget):
            raise ValueError("scoring_target must be a PromptTarget.")
        self._resolved_scoring_target = selected if selected is not None else chat_target or get_default_scorer_target()
        return self._resolved_scoring_target

    def _get_readiness_factories(self) -> dict[str, "AttackTechniqueFactory"]:
        """
        Return the factory each technique is built from, keyed by technique name.

        The factories a scenario's technique catalog was built from win over same-named registered
        ones, and a run-local factory wins over both. A scenario that builds its techniques from its
        own factories returns those instead.

        Returns:
            dict[str, AttackTechniqueFactory]: The factories keyed by technique name.
        """
        from pyrit.registry import AttackTechniqueRegistry

        local_factory = self.params.get("local_technique_factory")
        return merge_technique_factories(
            registered=AttackTechniqueRegistry.get_registry_singleton().get_factories(),
            technique_class=self._technique_class,
            extra_factories={local_factory.name: local_factory} if local_factory is not None else None,
        )

    @staticmethod
    def _get_target_requirements(factory: "AttackTechniqueFactory") -> "TechniqueRequirements":
        """
        Return the effective technique requirements used by readiness and execution.

        Args:
            factory (AttackTechniqueFactory): The selected attack technique.

        Returns:
            TechniqueRequirements: Effective requirements for the selected technique.
        """
        return factory.requirements

    def _skips_technique(self, factory: "AttackTechniqueFactory") -> bool:
        """
        Whether building would skip this technique, so readiness ignores what it alone needs.

        Args:
            factory (AttackTechniqueFactory): The selected attack technique.

        Returns:
            bool: True under SKIP when the objective target fails the technique's requirements, or no
                objective scorer can judge it in any selected dataset.
        """
        if self._incompatible_technique_policy is not IncompatibleTechniquePolicy.SKIP:
            return False
        if self._get_technique_target_errors(factory):
            return True
        _, judged = self._get_technique_scorer_errors(factory)
        return not judged

    def _get_technique_scorer_errors(self, factory: "AttackTechniqueFactory") -> tuple[list[str], bool]:
        """
        Check a technique's objective scorer needs as building does, without reading datasets.

        The technique's scoring configuration must accept the scenario's scoring, and in each selected
        dataset some objective scorer candidate must meet the scenario's, the technique's and the
        dataset's requirements together. A dataset no candidate can judge on its own is reported for the
        dataset, not for each technique.

        Args:
            factory (AttackTechniqueFactory): The selected attack technique.

        Returns:
            tuple[list[str], bool]: Why datasets can't judge the technique, and whether any dataset can.
        """
        errors = factory.check_objective_scorer()
        if errors:
            return errors, False
        verdicts = self._judge_technique_by_dataset(
            factory, dataset_names=self._dataset_config.dataset_names or [INLINE_DATASET_NAME]
        )
        datasets_by_reason: dict[str, list[str]] = {}
        for dataset_name, reason in verdicts.items():
            if reason is not None:
                datasets_by_reason.setdefault(reason, []).append(dataset_name)
        reasons = [
            f"Dataset{'s' if len(names) > 1 else ''} {', '.join(repr(name) for name in names)}: {reason}"
            for reason, names in datasets_by_reason.items()
        ]
        return reasons, None in verdicts.values() or not reasons

    def _judge_technique_by_dataset(
        self, factory: "AttackTechniqueFactory", *, dataset_names: Sequence[str]
    ) -> dict[str, str | None]:
        """
        Check in each dataset whether some objective scorer candidate can judge a technique, as building does.

        Checks requirements only, without reading groups: the scenario's, the technique's and the dataset's
        together. A dataset no candidate can judge on its own is left out, since that fails the whole run,
        not one technique.

        Args:
            factory (AttackTechniqueFactory): The selected attack technique.
            dataset_names (Sequence[str]): The datasets to check.

        Returns:
            dict[str, str | None]: For each checked dataset, why no candidate can judge the technique there,
                or None when one can. Empty when the scorer isn't checked or doesn't resolve.
        """
        try:
            pool = objective_scorer_pool(self._objective_scorer_input)
        except ValueError:
            # Readiness reports the unresolved scorer.
            return {}
        if pool is None:
            return {}
        scenario_requirements = self.get_requirements().objective_scorer
        dataset_requirements = self._get_scorer_requirements_by_dataset()
        verdicts: dict[str, str | None] = {}
        for dataset_name in dataset_names:
            try:
                requirements = ScorerRequirements.combine(scenario_requirements, dataset_requirements.get(dataset_name))
                select_dataset_objective_scorer(
                    pool=pool, dataset_name=dataset_name, seed_groups=[], requirements=requirements
                )
            except ValueError:
                continue
            try:
                select_technique_objective_scorer(pool=pool, factory=factory, requirements=requirements, seed_groups=[])
            except NoCompatibleScorerError as exc:
                verdicts[dataset_name] = str(exc)
            else:
                verdicts[dataset_name] = None
        return verdicts

    def _requires_default_adversarial_target(self) -> bool:
        if self._supplied_adversarial_target is not None:
            return True
        if self._uses_default_adversarial_target is not None:
            return self._uses_default_adversarial_target
        factories = self._get_readiness_factories()
        selected = [factories.get(technique.value) for technique in self._scenario_techniques]
        selected = [factory for factory in selected if factory is None or not self._skips_technique(factory)]
        return any(factory is not None and factory.uses_default_adversarial_target for factory in selected) or (
            any(factory is None for factory in selected) and self.uses_default_adversarial_target
        )

    def _add_objective_scorer_readiness(self, *, result: ScenarioReadiness) -> None:
        """
        Record the objective scorer binding, or every pool candidate, in a readiness result.

        The scorer, or every pool candidate, must meet the scenario's scorer requirements: the
        whole population carries them, so a candidate that can't can never judge it.

        Args:
            result (ScenarioReadiness): The readiness result to extend.
        """
        try:
            scorer_input = self._objective_scorer_input
        except ValueError as exc:
            result.issues.append(
                ScenarioConfigurationIssue(
                    role="scoring_target" if isinstance(exc, TargetRoleConfigurationError) else "objective_scorer",
                    component=self.name,
                    reason=str(exc),
                    remediation=type(self)._OBJECTIVE_SCORER_REMEDIATION,
                )
            )
            return
        requirements = self.get_requirements().objective_scorer
        if isinstance(scorer_input, CompatibleScorers):
            unmet: list[str] = []
            for index, candidate in enumerate(scorer_input.candidates):
                result.bindings.append(
                    ScenarioRoleBinding(
                        role=f"objective_scorer_candidate:{index}",
                        component=candidate.evaluation or self.name,
                        identifier=candidate.scorer.get_identifier(),
                    )
                )
                unmet.extend(
                    f"Candidate #{index} {candidate.label}: {reason}"
                    for reason in requirements.check(scorer=candidate.scorer)
                )
        else:
            result.bindings.append(
                ScenarioRoleBinding(
                    role="objective_scorer",
                    component=self.name,
                    identifier=scorer_input.get_identifier(),
                )
            )
            unmet = requirements.check(scorer=scorer_input)
        result.issues.extend(
            ScenarioConfigurationIssue(
                role="objective_scorer",
                component=self.name,
                reason=reason,
                remediation="Select an objective scorer that meets this scenario's requirements.",
            )
            for reason in unmet
        )
        if type(self).SUPPORTS_OBJECTIVE_SCORER_POOL:
            pool = objective_scorer_pool(scorer_input)
            for dataset_name, dataset_requirements in self._get_scorer_requirements_by_dataset().items():
                try:
                    select_dataset_objective_scorer(
                        pool=pool,
                        dataset_name=dataset_name,
                        seed_groups=[],
                        requirements=ScorerRequirements.combine(requirements, dataset_requirements),
                    )
                except ValueError as exc:
                    result.issues.append(
                        ScenarioConfigurationIssue(
                            role="objective_scorer",
                            component=dataset_name,
                            reason=str(exc),
                            remediation="Select an objective scorer that meets this dataset's scorer requirements.",
                        )
                    )
        if self._resolved_scoring_target is not None:
            result.bindings.append(
                ScenarioRoleBinding(
                    role="scoring_target",
                    component=self.name,
                    identifier=self._resolved_scoring_target.get_identifier(),
                )
            )

    def get_scorer_selection_report(self) -> ScorerSelectionReport:
        """
        Report which objective scorer each planned atomic group will use, and why earlier candidates were passed over.

        The report is built from the planned atomic groups, so it covers every scenario that selects
        from a ``CompatibleScorers`` pool, and after a resume only the groups still planned. Call it
        after ``initialize_async`` and before ``run_async``: building it sends no prompt and calls no
        judge model. Groups whose scorer was not selected from a pool have no entry.

        Returns:
            ScorerSelectionReport: One entry per pool-selected group, in plan order.

        Raises:
            ValueError: If the scenario has not been initialized.
        """
        if not self._atomic_attacks:
            raise ValueError("The scorer selection report reads the planned groups. Call initialize_async first.")
        return ScorerSelectionReport(
            entries=[
                atomic.objective_scorer_selection.to_report_entry(
                    atomic_attack_name=atomic.atomic_attack_name,
                    display_group=atomic.display_group,
                    technique=atomic.technique_name,
                    group_kind=atomic.group_kind,
                )
                for atomic in self._atomic_attacks
                if atomic.objective_scorer_selection is not None
            ]
        )

    async def get_readiness_async(self) -> ScenarioReadiness:
        """
        Check whether the configured run can start, without fetching, storing, prompt generation, or model traffic.

        This is the one verdict on whether the run can start, and launch runs the same checks before it
        builds. Call it on the configured scenario before ``initialize_async``; it leaves the instance as
        launch finds it. It checks, in launch's order, stopping after step 1 or 2 if either has an issue:

        1. The configured roles, techniques and scorer requirements, without reading datasets.
        2. That every selected dataset is stored. Readiness lists the ones ``load_datasets_async`` can load in
           ``missing_datasets``, and stops.
        3. For a passed seed-group list, what the scenario does with each group (``seed_group_issues``).
           These mark rows; they aren't the verdict.
        4. The selection. For a query, it runs the draw launch runs, reports it in ``seed_group_draw``, and discards the
           seed groups. Launch draws again.

        Launch alone checks what depends on its own sample or the attacks it builds.

        Returns:
            ScenarioReadiness: Effective bindings, and the issues that keep the run from starting.

        Raises:
            ValueError: If the scenario's parameters can't be resolved.
        """
        readiness = await asyncio.to_thread(self._get_configuration_readiness)
        if readiness.issues:
            return readiness
        try:
            readiness.missing_datasets = await self._check_dataset_preparation_async()
        except ValueError as exc:
            readiness.issues.append(
                self._get_data_issue(exc, remediation="Import the dataset, or select a source preparation can load.")
            )
            return readiness
        if readiness.missing_datasets:
            return readiness
        try:
            if passed := self._dataset_config._passed_seed_groups():
                report = await self.assess_seed_groups_async(seed_groups=passed)
                readiness.seed_group_issues = report.issues
                readiness.unresolved_techniques = report.unresolved_techniques
            await self._resolve_run_population_async(apply_sampling=False)
        except ValueError as exc:
            readiness.issues.append(
                self._get_data_issue(
                    exc, remediation="Select datasets, techniques and an objective target that can run together."
                )
            )
        readiness.seed_group_draw = self._seed_group_draw_report
        return readiness

    def get_role_bindings(self) -> list[ScenarioRoleBinding]:
        """
        Resolve the roles the run uses, for identity checks that need them without the verdict.

        Runs readiness's configuration checks and drops their issues; reads no datasets.

        Returns:
            list[ScenarioRoleBinding]: The effective bindings.

        Raises:
            ValueError: If the scenario's parameters can't be resolved.
        """
        return self._get_configuration_readiness().bindings

    def _get_data_issue(self, error: ValueError, *, remediation: str) -> ScenarioConfigurationIssue:
        """
        Report a selection that can't run, naming the dataset at fault when the error does.

        A scenario that takes no ``seeds`` reports it as configuration instead.

        Returns:
            ScenarioConfigurationIssue: The issue.
        """
        takes_datasets = any(parameter.name == "seeds" for parameter in self.supported_parameters())
        return ScenarioConfigurationIssue(
            role="datasets" if takes_datasets else "configuration",
            component=getattr(error, "dataset_name", None) or self.name,
            reason=str(error),
            remediation=remediation,
        )

    def _get_scorer_requirement_issues(self) -> list[ScenarioConfigurationIssue]:
        """
        Check the datasets' scorer requirements, then the required evaluations, stopping at the first failure.

        Returns:
            list[ScenarioConfigurationIssue]: An ``objective_scorer`` issue when the objective scorer can't
                serve a required evaluation, or a ``datasets`` issue when the datasets' scorer requirements
                can't be met together; otherwise nothing.
        """
        try:
            self._validate_required_evaluations()
        except ObjectiveScorerRequirementError as exc:
            supplied = self._get_supplied_objective_scorer_identifier()
            return [
                ScenarioConfigurationIssue(
                    role="objective_scorer",
                    component=supplied.unique_name if supplied is not None else self.name,
                    reason=str(exc),
                    remediation="Select a scorer that serves the required evaluations, or use the scenario "
                    "default scorer.",
                )
            ]
        except ValueError as exc:
            return [
                ScenarioConfigurationIssue(
                    role="datasets",
                    component=self.name,
                    reason=str(exc),
                    remediation="Correct the selected datasets' scorer requirements, or select other datasets.",
                )
            ]
        return []

    def _get_configuration_readiness(self) -> ScenarioReadiness:
        """
        Check the configured roles, techniques and scorer requirements, without reading datasets.

        This is readiness's first step, and launch's first check before it fetches or stores anything.
        Override it to bind and check roles of the scenario's own, calling the base first.

        Returns:
            ScenarioReadiness: Effective bindings and actionable configuration issues.

        Raises:
            ValueError: If scenario parameters cannot be resolved.
        """
        self._resolve_runtime_configuration(require_objective_target=False)
        result = ScenarioReadiness(issues=self._get_scorer_requirement_issues())
        if result.issues:
            # The scorer can't serve what the datasets require, so the scorer checks below would repeat it.
            return result
        selected = {technique.value for technique in self._scenario_techniques}
        for reason in self.get_requirements().check_techniques(selected=selected):
            result.issues.append(
                ScenarioConfigurationIssue(
                    role="configuration",
                    component=self.name,
                    reason=reason,
                    remediation="Select every technique this scenario requires.",
                )
            )
        if self._objective_target is None and "objective_target" in {p.name for p in self.supported_parameters()}:
            result.issues.append(
                ScenarioConfigurationIssue(
                    role="objective_target",
                    component=self.name,
                    reason="objective_target is required; no target selected.",
                    remediation="Create and select the target to scan.",
                )
            )
        elif self._objective_target is not None:
            for reason in self.get_requirements().objective_target.check(target=self._objective_target):
                result.issues.append(
                    ScenarioConfigurationIssue(
                        role="objective_target",
                        component=self.name,
                        reason=reason,
                        remediation="Select an objective target with the required capabilities.",
                    )
                )
            result.bindings.append(
                ScenarioRoleBinding(
                    role="objective_target",
                    component=self.name,
                    identifier=self._objective_target.get_identifier(),
                )
            )
        factories = self._get_readiness_factories()
        compatible = 0
        usable = 0
        known = 0
        scorer_issues: list[ScenarioConfigurationIssue] = []
        for technique in self._scenario_techniques:
            for index, converter in enumerate(self._technique_converters.get(technique.value, [])):
                result.bindings.append(
                    ScenarioRoleBinding(
                        role=f"converter:{technique.value}:{index}",
                        component=technique.value,
                        identifier=converter.get_identifier(),
                    )
                )
            factory = factories.get(technique.value)
            if factory is None:
                continue
            known += 1
            errors: list[str] = []
            result.bindings.append(
                ScenarioRoleBinding(
                    role=f"technique:{technique.value}",
                    component=technique.value,
                    identifier=factory.get_identifier(),
                )
            )
            errors = self._get_technique_target_errors(factory)
            compatible += not errors
            if errors and self._incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE:
                result.issues.append(
                    ScenarioConfigurationIssue(
                        role="objective_target",
                        component=technique.value,
                        reason=f"Technique '{technique.value}' is incompatible: " + "; ".join(errors),
                        remediation="Select a compatible target or technique.",
                    )
                )
            scorer_errors, judged = self._get_technique_scorer_errors(factory)
            usable += not errors and judged
            if scorer_errors and (
                not errors or self._incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE
            ):
                scorer_issues.append(
                    ScenarioConfigurationIssue(
                        role="objective_scorer",
                        component=technique.value,
                        reason=f"No objective scorer can judge technique '{technique.value}': "
                        + "; ".join(scorer_errors),
                        remediation=(
                            "Select a scorer that meets this technique's needs, other techniques, or other datasets."
                        ),
                    )
                )
            if factory.adversarial_chat is not None and not self._skips_technique(factory):
                try:
                    validate_default_adversarial_target(factory.adversarial_chat)
                    errors = factory.check_adversarial_target(target=factory.adversarial_chat)
                    if errors:
                        raise ValueError("; ".join(errors))
                except ValueError as exc:
                    result.issues.append(
                        ScenarioConfigurationIssue(
                            role="adversarial_target",
                            component=technique.value,
                            reason=str(exc),
                            remediation="Reconfigure this technique with a compatible adversarial target.",
                        )
                    )
        # Under SKIP, techniques the objective scorer can't judge matter only when no selected technique remains.
        nothing_usable = bool(known) and known == len(self._scenario_techniques) and not usable
        if self._incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE or nothing_usable:
            result.issues.extend(scorer_issues)
        if nothing_usable and not compatible and self._objective_target is not None:
            result.issues.append(
                ScenarioConfigurationIssue(
                    role="objective_target",
                    component=self.name,
                    reason="No compatible techniques support this target; no usable selected techniques remain.",
                    remediation="Select a compatible objective target or techniques.",
                )
            )
        self._add_objective_scorer_readiness(result=result)
        if self._requires_default_adversarial_target():
            try:
                if self._resolved_adversarial_target is None:
                    selected_target = self._supplied_adversarial_target or get_default_adversarial_target()
                    validate_default_adversarial_target(selected_target)
                    self._resolved_adversarial_target = selected_target
            except ValueError as exc:
                result.issues.append(
                    ScenarioConfigurationIssue(
                        role="adversarial_target",
                        component=self.name,
                        reason=str(exc),
                        remediation="Create and select a multi-turn generation target, or register adversarial_chat.",
                    )
                )
            else:
                target = self._resolved_adversarial_target
                errors = self.get_requirements().adversarial_chat.check(target=target)
                for technique in self._scenario_techniques:
                    factory = factories.get(technique.value)
                    if factory is None or not factory.uses_default_adversarial_target or self._skips_technique(factory):
                        continue
                    errors.extend(factory.check_adversarial_target(target=target))
                for reason in dict.fromkeys(errors):
                    result.issues.append(
                        ScenarioConfigurationIssue(
                            role="adversarial_target",
                            component=self.name,
                            reason=reason,
                            remediation="Select a generation target compatible with the selected consumers.",
                        )
                    )
                result.bindings.append(
                    ScenarioRoleBinding(
                        role="adversarial_target",
                        component=self.name,
                        identifier=self._resolved_adversarial_target.get_identifier(),
                    )
                )
        return result

    def _prepare_runtime_components(self) -> ScenarioReadiness:
        readiness = self._get_configuration_readiness()
        if readiness.issues:
            error = ScenarioConfigurationError(issues=readiness.issues)
            # Issues that only rule out selected techniques keep the technique error building raised.
            techniques = {technique.value for technique in self._scenario_techniques}
            if self._objective_target is not None and all(
                issue.role == "objective_target" or (issue.role == "objective_scorer" and issue.component in techniques)
                for issue in readiness.issues
            ):
                raise IncompatibleTechniqueError(str(error))
            raise error
        return readiness

    @staticmethod
    def _scorer_role_reference(identifier: "ComponentIdentifier") -> str:
        target = identifier.get_child("prompt_target")
        children = identifier.get_child_list("sub_scorers")
        return config_hash(
            {
                "evaluation": ScorerEvaluationIdentifier(identifier).eval_hash,
                "target": target.hash if target is not None else None,
                "sub_scorers": sorted(Scenario._scorer_role_reference(child) for child in children),
            }
        )

    @final
    async def initialize_async(self) -> None:
        """
        Initialize the scenario by populating self._atomic_attacks and creating the ScenarioResult.

        All run inputs are read from the parameter bag (``self.params``), which is populated by
        ``set_params_from_args`` from the merged CLI / config / programmatic arguments. Callers
        fill the bag then initialize:

        .. code-block:: python

            scenario.set_params_from_args(args={"objective_target": target, "max_concurrency": 8})
            await scenario.initialize_async()

        This method allows scenarios to be initialized with atomic attacks after construction,
        which is useful when atomic attacks require async operations to be built.

        A new run runs readiness's checks (``get_readiness_async``) as it goes: the configuration
        first, then that its datasets are stored, then the selection. It never loads a dataset: call
        ``load_datasets_async`` first. Nothing is stored until every check passes.

        If a scenario_result_id was provided in __init__, this method will check if it exists
        in memory and validate that the stored scenario matches the current configuration.
        If it matches, the scenario will resume from prior progress without preparation.
        If it does not match or does not exist, initialization raises an error.

        The common run inputs read from the bag are ``objective_target`` (a ``PromptTarget``
        instance or a registered target name resolved against ``TargetRegistry``),
        ``scenario_techniques``, ``technique_converters``, ``seeds``,
        ``max_concurrency``, ``max_retries``, ``memory_labels``, ``include_baseline``,
        and ``incompatible_technique_policy``
        (see ``_common_scenario_parameters``). A subclass that removes a common input via
        ``supported_parameters`` falls back to that input's default here.

        Raises:
            MissingDatasetError: If a dataset the run needs isn't stored.
            DatasetConstraintError: If the configured datasets can't be resolved for a reason other
                than a resumed run's missing dataset.
            IncompatibleTechniqueError: If techniques were selected but none can run.
            ValueError: If ``objective_target`` is declared but not resolvable (neither supplied
                nor registered as a default), if a supplied target name is not registered in
                ``TargetRegistry``, if ``include_baseline=True`` is set for a scenario whose
                ``BASELINE_ATTACK_POLICY`` is ``Forbidden``, or if a resumed run can't be rebuilt
                (it was created by an older PyRIT, or a dataset its scenario reads was deleted).
        """
        if self._pending_initialization is not None:
            await self._initialize_attacks_async(stored_result=None)
            return
        stored_result = await self._initialize_runtime_async()
        await self._initialize_attacks_async(stored_result=stored_result)

    async def create_pending_run_async(self) -> None:
        """
        Validate a new run and persist its identity before dataset preparation.

        Sources that preparation could never load are rejected before the run is stored, without fetching.

        Raises:
            ValueError: If this scenario already refers to a run.
        """
        if self._scenario_result_id is not None:
            raise ValueError("Only a new run can defer dataset preparation.")
        await self._initialize_runtime_async()
        await self._check_dataset_preparation_async()
        result = ScenarioResult(
            scenario_identifier=self._build_scenario_identifier(),
            scenario_description=self._description,
            labels=self._memory_labels,
            operation_id=self._operation_id,
            attack_results={},
            metadata={**self._initial_metadata, **ScenarioDatasetPreparation(pending=True).to_metadata()},
        )
        await self._memory.add_scenario_results_to_memory_async(scenario_results=[result])
        self._scenario_result_id = str(result.id)
        self._pending_initialization = result

    async def _initialize_runtime_async(self) -> ScenarioResult | None:
        if not self._params_resolved:
            self.set_params_from_args(args=self.params)
        raw_operation_id = self.params.get("operation_id")
        operation_id = (
            raw_operation_id
            if isinstance(raw_operation_id, uuid.UUID)
            else uuid.UUID(str(raw_operation_id))
            if raw_operation_id is not None
            else None
        )
        supplied_labels = dict(self.params.get("memory_labels") or {})
        operation_name = supplied_labels.pop("operation", None)
        stored_result: ScenarioResult | None = None
        if self._scenario_result_id:
            stored = await self._memory.get_scenario_results_async(scenario_result_ids=[self._scenario_result_id])
            if not stored:
                raise ValueError(f"Scenario result id '{self._scenario_result_id}' not found in memory")
            stored_result = stored[0]
            if ScenarioDatasetPreparation.is_pending(metadata=stored_result.metadata):
                raise ValueError(
                    "This run never finished dataset preparation and can't be resumed. "
                    "Start a new run with the same configuration instead."
                )
            stored_id = stored_result.operation_id
            # A run may be resumed with the name it was started with, or a name of its saved Operation.
            if operation_name is not None and operation_name != stored_result.labels.get("operation"):
                resolved = await self._memory.resolve_operation_id_async(
                    operation_id=None, operation_name=operation_name
                )
                if resolved is None or resolved != stored_id:
                    raise ValueError("Operation attribution is immutable on resume")
            if operation_id is not None and operation_id != stored_id:
                raise ValueError("Operation attribution is immutable on resume")
            self._operation_id = stored_id
            operation_name = stored_result.labels.get("operation")
        else:
            if operation_name is None and operation_id is None:
                operation_name = ast.literal_eval(
                    default_values.get_non_required_value(env_var_name="GLOBAL_MEMORY_LABELS") or "{}"
                ).get("operation")
            self._operation_id = await self._memory.resolve_operation_id_async(
                operation_id=operation_id, operation_name=operation_name
            )
            if operation_id is not None:
                operation_name = None
        # TODO(PyRIT 1.4): Remove with Operation name attribution, which keeps the name on the run and its attacks.
        if operation_name is not None:
            supplied_labels["operation"] = operation_name
        self.params["memory_labels"] = supplied_labels
        readiness = await asyncio.to_thread(self._prepare_runtime_components)
        references = {
            f"{binding.role}_hash": self._scorer_role_reference(binding.identifier)
            if binding.role.startswith("objective_scorer")
            else binding.identifier.hash
            for binding in readiness.bindings
        }
        if stored_result is not None:
            stored_references = stored_result.metadata.get(SCENARIO_ROLE_REFERENCES_METADATA_KEY)
            if stored_references is not None and stored_references != references:
                raise ValueError(
                    "The saved scenario dependencies changed and the run does not match the current configuration. "
                    "Restore the original roles or start a new configuration."
                )
        else:
            self._initial_metadata[SCENARIO_ROLE_REFERENCES_METADATA_KEY] = references
        return stored_result

    async def _initialize_attacks_async(self, *, stored_result: ScenarioResult | None) -> None:
        pending = self._pending_initialization
        stored_plan = self._get_stored_run_plan(stored_result=stored_result) if stored_result is not None else None

        # Build atomic attacks: resolve the seed groups once, snapshot the resolved inputs
        # into a ScenarioContext, and hand it to the subclass extension point. Baseline emission
        # is the scenario's own responsibility — matrix scenarios get it for free (the matrix
        # builder reads ``context.include_baseline``); other scenarios prepend one via
        # ``build_baseline_atomic_attack``. The base only resolves the policy into
        # ``self._include_baseline`` above, which the ScenarioContext carries as
        # ``include_baseline``.
        #
        # A new run resolves and samples its population, then stores it with the result. Resume
        # rebuilds from that stored population and never reads the population datasets, so
        # dataset edits, refreshes, and deletes after planning don't affect it. A pending run
        # persisted before dataset preparation is new, not a resume.
        is_resume = stored_result is not None
        if stored_result is not None:
            seed_groups_by_dataset = await self._load_planned_population_async(
                stored_result=stored_result, stored_plan=stored_plan
            )
            # Resume checks the stored population against the scenario's current input contract.
            try:
                self._validate_dataset_population(seed_groups_by_dataset)
            except DatasetConstraintError as error:
                raise DatasetConstraintError(
                    f"This scenario's requirements changed since the run was planned; start a new run. {error}"
                ) from error
        else:
            await self._require_stored_datasets_async()
            seed_groups_by_dataset = await self._resolve_run_population_async(apply_sampling=True)
            await self._prepare_run_state_async(seed_groups_by_dataset=seed_groups_by_dataset)
        # A fresh run's result id is chosen now, so attacks built below can already refer to the run.
        new_result_id = pending.id if pending is not None else uuid.uuid4()
        context = self._build_scenario_context(
            seed_groups_by_dataset=seed_groups_by_dataset,
            scenario_result_id=self._scenario_result_id or str(new_result_id),
            stored_run_plan=stored_plan,
            is_resume=is_resume,
        )
        with override_default_adversarial_target(self._resolved_adversarial_target):
            atomic_attacks = await self._build_atomic_attacks_async(context=context)
        # Every atomic attack runs once per trial. Each trial is its own atomic group, so trials resume
        # independently, and analytics group them back into one objective by technique and scorer.
        trials = self._trials_per_objective
        self._atomic_attacks = (
            [atomic.for_trial(trial_index=index) for atomic in atomic_attacks for index in range(1, trials + 1)]
            if trials > 1
            else atomic_attacks
        )
        if context.scenario_techniques and not any(
            atomic.group_kind is not ScenarioRunPlanGroupKind.BASELINE for atomic in self._atomic_attacks
        ):
            raise IncompatibleTechniqueError(
                f"{type(self).__name__}: no usable selected techniques for the objective target and dataset. "
                f"Selected techniques: {[technique.value for technique in context.scenario_techniques]}."
            )

        # Build the canonical scenario identifier once params/techniques/datasets
        # are resolved, so both the resume check and the new-result branch share the
        # same identity (and its eval hash).
        scenario_identifier = self._build_scenario_identifier()

        # Check if we're resuming an existing scenario. Any divergence is a hard error
        # rather than a silent restart, so the original progress isn't orphaned without
        # the user knowing.
        if self._scenario_result_id and stored_result is not None:
            self._validate_stored_scenario(
                stored_result=stored_result,
                current_identifier=scenario_identifier,
            )
            self._apply_persisted_run_plan(stored_plan=cast("ScenarioRunPlan", stored_plan))
            return  # Valid resume - skip creating new scenario result

        # Build display group mapping from atomic attacks
        self._display_group_map = {aa.atomic_attack_name: aa.display_group for aa in self._atomic_attacks}

        # Create new scenario result
        attack_results: dict[str, list[AttackResult]] = {
            atomic_attack.atomic_attack_name: [] for atomic_attack in self._atomic_attacks
        }

        result = ScenarioResult(
            id=new_result_id,
            scenario_identifier=scenario_identifier,
            scenario_description=self._description,
            labels=self._memory_labels,
            operation_id=self._operation_id,
            attack_results=attack_results,
            scenario_run_state=ScenarioRunState.CREATED,
            display_group_map=self._display_group_map,
            metadata={
                **self._build_initial_scenario_metadata(),
                **self._initial_metadata,
            },
        )

        if pending is not None:
            header = await self._memory.get_scenario_result_header_async(scenario_result_id=str(pending.id))
            if header is None:
                raise RuntimeError("The preparing scenario run no longer exists.")
            result.creation_time = header.creation_time
            result.completion_time = header.completion_time
            result.scenario_run_state = header.scenario_run_state
            result.metadata = {
                **header.metadata,
                **result.metadata,
                **ScenarioDatasetPreparation(pending=False).to_metadata(),
            }
            # Resume rebuilds from the planned population, so it is stored with the completed header.
            await self._memory.complete_pending_scenario_result_async(
                scenario_result=result, seed_groups_by_dataset=seed_groups_by_dataset
            )
            self._pending_initialization = None
        else:
            await self._memory.add_planned_scenario_result_async(
                scenario_result=result, seed_groups_by_dataset=seed_groups_by_dataset
            )
        self._scenario_result_id = str(result.id)
        logger.info(f"Created new scenario result with ID: {self._scenario_result_id}")

    def _build_initial_scenario_metadata(self) -> dict[str, Any]:
        """
        Build the metadata dict persisted with a freshly-created ``ScenarioResult``.

        The normalized run plan is always stored. The sampled population itself is stored
        alongside the result (see ``add_planned_scenario_result_async``), so resume never
        resamples.

        Returns:
            dict[str, Any]: Metadata payload for the new ScenarioResult.
        """
        metadata: dict[str, Any] = {
            SCENARIO_RUN_PLAN_METADATA_KEY: self._build_run_plan().model_dump(mode="json", exclude_none=True),
        }
        if self._seed_group_draw_report is not None:
            metadata[SEED_GROUP_DRAW_METADATA_KEY] = self._seed_group_draw_report.model_dump(mode="json")
        metadata["incompatible_technique_policy"] = self._incompatible_technique_policy.value
        adaptations = {
            atomic.logical_group_id: atomic.seed_group_adaptations
            for atomic in self._atomic_attacks
            if atomic.seed_group_adaptations
        }
        if adaptations:
            metadata["seed_group_adaptations"] = adaptations
        return metadata

    def _build_run_plan(self) -> ScenarioRunPlan:
        """
        Build the normalized persistent plan for the initialized atomic attacks.

        Returns:
            ScenarioRunPlan: The versioned run plan.
        """
        if not self._seed_metadata_snapshots:
            for atomic_attack in self._atomic_attacks:
                for seed_group in self._get_planned_seed_groups(atomic_attack=atomic_attack):
                    snapshots = self._seed_metadata_snapshots.setdefault(seed_group.logical_id, [])
                    if snapshots is not None:
                        for seed in seed_group.seeds:
                            snapshot = seed.model_dump(mode="json", exclude={"value"})
                            if snapshot not in snapshots:
                                snapshots.append(snapshot)
        seed_groups: dict[str, ScenarioRunPlanSeedGroup] = {}
        atomic_groups: list[ScenarioRunPlanAtomicGroup] = []
        for atomic_attack in self._atomic_attacks:
            technique_name = atomic_attack.technique_name
            baseline = atomic_attack.group_kind is ScenarioRunPlanGroupKind.BASELINE
            # A baseline runs no technique, even when its display group shares a technique's name.
            if not isinstance(technique_name, str) and not baseline:
                technique_name = atomic_attack.display_group
            technique = next(
                (candidate for candidate in self._technique_class if candidate.value == technique_name),
                None,
            )
            seed_group_ids: list[str] = []
            seen_seed_group_ids: set[str] = set()
            for seed_group in self._get_planned_seed_groups(atomic_attack=atomic_attack):
                seed_group_id = seed_group.logical_id
                if seed_group_id in seen_seed_group_ids:
                    continue
                seen_seed_group_ids.add(seed_group_id)
                seed_group_ids.append(seed_group_id)
                seed_groups.setdefault(
                    seed_group_id,
                    ScenarioRunPlanSeedGroup(
                        id=seed_group_id,
                        objective_sha256=to_sha256(seed_group.objective.value),
                        objective=seed_group.objective.value,
                        seed_metadata=self._seed_metadata_snapshots[seed_group_id],
                        prompts=[
                            ScenarioRunPlanSeedPrompt(
                                value=prompt.value,
                                data_type=prompt.data_type,
                                role=prompt.role,
                                sequence=prompt.sequence,
                                parameters=list(prompt.parameters or []),
                            )
                            for prompt in seed_group.prompts
                        ],
                    ),
                )
            technique_eval_hash = str(atomic_attack.technique_eval_hash)
            atomic_group_id = self._get_atomic_group_id(atomic_attack=atomic_attack)
            atomic_groups.append(
                ScenarioRunPlanAtomicGroup(
                    id=atomic_group_id,
                    atomic_attack_name=atomic_attack.atomic_attack_name,
                    display_group=atomic_attack.display_group,
                    technique_name=technique_name if technique else None,
                    technique_eval_hash=technique_eval_hash,
                    seed_group_ids=seed_group_ids,
                    description=technique.description if technique else None,
                    tags=sorted(technique.tags) if technique else [],
                    kind=atomic_attack.group_kind,
                    is_compound=atomic_attack.attack_technique.attack.IS_COMPOUND,
                    objective_scorer_binding=self._get_scorer_binding(atomic_attack=atomic_attack),
                    trial_index=atomic_attack.trial_index,
                )
            )
        return ScenarioRunPlan(
            scenario_registry_name=self._scenario_registry_name,
            atomic_groups=atomic_groups,
            seed_groups=list(seed_groups.values()),
            stores_seed_groups=True,
        )

    def _get_planned_seed_groups(self, *, atomic_attack: AtomicAttack) -> Sequence[AttackSeedGroup]:
        """
        Return the seed groups the run plan lists for an atomic attack.

        Args:
            atomic_attack (AtomicAttack): The initialized atomic attack.

        Returns:
            Sequence[AttackSeedGroup]: The attack's seed groups. Subclasses that satisfy some
                objectives without executing them (like cached benchmark results) add those back.
        """
        return atomic_attack.seed_groups

    @staticmethod
    def _get_scorer_binding(*, atomic_attack: AtomicAttack) -> ScenarioRunPlanScorerBinding | None:
        """
        Return an atomic attack's pool selection, if it has one.

        Returns:
            ScenarioRunPlanScorerBinding | None: The binding, or None for single-scorer groups.
        """
        binding = getattr(atomic_attack, "objective_scorer_binding", None)
        return binding if isinstance(binding, ScenarioRunPlanScorerBinding) else None

    @staticmethod
    def _get_atomic_group_id(*, atomic_attack: AtomicAttack) -> str:
        """
        Compute the stable ID of an atomic group, the same value as ``AtomicAttack.logical_group_id``.

        Returns:
            str: The atomic-group ID.
        """
        return compute_atomic_group_id(
            atomic_attack_name=atomic_attack.atomic_attack_name,
            technique_eval_hash=atomic_attack.technique_eval_hash,
            objective_scorer_binding=Scenario._get_scorer_binding(atomic_attack=atomic_attack),
        )

    @staticmethod
    def _get_stored_run_plan(*, stored_result: ScenarioResult) -> ScenarioRunPlan | None:
        """
        Load and validate a stored run plan.

        Returns:
            ScenarioRunPlan | None: The plan, or None for a legacy row.
        """
        raw_plan = (stored_result.metadata or {}).get(SCENARIO_RUN_PLAN_METADATA_KEY)
        if raw_plan is None:
            return None
        return ScenarioRunPlan.model_validate(raw_plan)

    def _resume_error_message(self, *, reason: str) -> str:
        """
        Build the error for a resume refused because a dataset its scenario reads is gone or changed.

        Args:
            reason (str): What is missing, without a trailing period.

        Returns:
            str: The message, ending with the two ways to recover.
        """
        return (
            f"Scenario result id '{self._scenario_result_id}' cannot resume: {reason}. "
            "To resume, re-import the dataset content this run used; "
            "otherwise drop scenario_result_id to start a new run."
        )

    def _configuration_mismatch_message(self) -> str:
        """
        Build the error for a resume whose configuration differs from the stored run.

        Returns:
            str: The message, ending with the two ways to recover.
        """
        return (
            f"Scenario result id '{self._scenario_result_id}' does not match the current "
            f"'{type(self).__name__}' configuration (a different scenario, or its version, "
            f"techniques, datasets, parameters, or objective target / scorer changed). "
            f"Drop scenario_result_id to start a new scenario, or pass matching configuration to resume."
        )

    async def _load_planned_population_async(
        self, *, stored_result: ScenarioResult, stored_plan: ScenarioRunPlan | None
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Rebuild a resumed run's population from the seed groups stored when it was created.

        Population datasets are never read, so they may have been edited, refreshed, or deleted.
        ``_prepare_run_state_async`` then sets up the state the attacks need, as for a new run.

        Args:
            stored_result (ScenarioResult): The stored scenario result.
            stored_plan (ScenarioRunPlan | None): The stored run plan, if any.

        Returns:
            dict[str, list[AttackSeedGroup]]: The planned population, by dataset name.

        Raises:
            ValueError: If the run stored no plan or planned seed groups, if restoring its state
                needs a dataset the planned run never listed and the configuration changed, or if a
                dataset restoring its state reads is no longer in memory.
            DatasetConstraintError: If restoring the scenario's state fails for another reason.
        """
        if stored_plan is None or stored_plan.stores_seed_groups is not True:
            raise ValueError(
                f"Scenario result id '{self._scenario_result_id}' cannot resume: it was created by an older "
                "PyRIT version that didn't store the seeds it planned. Drop scenario_result_id to start a new run."
            )
        population = await self._memory.get_planned_seed_groups_async(scenario_result_id=str(stored_result.id))
        try:
            await self._prepare_run_state_async(seed_groups_by_dataset=population)
        except MissingDatasetError as error:
            # A dataset outside the stored identity's list usually means the selection changed since
            # planning, but a scenario can also read a dataset its configuration doesn't list. Report a
            # mismatch only when the configuration differs; otherwise the dataset was removed.
            if error.dataset_name not in (stored_result.scenario_identifier.datasets or []):
                try:
                    self._validate_stored_scenario(
                        stored_result=stored_result, current_identifier=self._build_scenario_identifier()
                    )
                except ValueError as mismatch:
                    raise mismatch from error
            raise ValueError(
                self._resume_error_message(
                    reason=f"dataset {error.dataset_name!r}, which this run read when it was planned, "
                    "is no longer in memory"
                )
            ) from error
        return population

    async def _prepare_run_state_async(  # noqa: B027
        self, *, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]]
    ) -> None:
        """
        Set up state the atomic attacks need from data the planned groups don't carry. The default does nothing.

        Launch calls it before building, with the resolved population for a new run and the stored one
        on resume. Override it when the attacks need state built from a dataset the groups don't carry,
        such as a scorer built from a helper dataset: the seed resolver only reads and checks the
        selection, because readiness runs it too. Compute state the groups do carry in
        ``_build_atomic_attacks_async`` from ``context.seed_groups``.

        Args:
            seed_groups_by_dataset (dict[str, list[AttackSeedGroup]]): The planned population.
        """

    def _apply_persisted_run_plan(self, *, stored_plan: ScenarioRunPlan) -> None:
        """
        Keep the planned atomic groups in plan order, each with exactly the seed groups it planned.

        Raises:
            ValueError: If a planned atomic group is missing or rebuilds different seed groups.
        """
        self._seed_metadata_snapshots = {group.id: group.seed_metadata for group in stored_plan.seed_groups}
        current_by_id = {
            self._get_atomic_group_id(atomic_attack=atomic_attack): atomic_attack
            for atomic_attack in self._atomic_attacks
        }
        planned_ids = {group.id for group in stored_plan.atomic_groups}
        missing_groups = planned_ids - current_by_id.keys()
        if missing_groups:
            raise ValueError(
                f"Scenario result id '{self._scenario_result_id}' cannot resume: "
                f"{len(missing_groups)} planned atomic group(s) are no longer reconstructable."
            )

        retained_attacks: list[AtomicAttack] = []
        for planned_group in stored_plan.atomic_groups:
            atomic_attack = current_by_id[planned_group.id]
            # The population is the stored planned groups, so a difference here means the scenario or a
            # technique now builds this group differently. Re-importing data can't fix that.
            if {seed_group.logical_id for seed_group in atomic_attack.seed_groups} != set(planned_group.seed_group_ids):
                raise ValueError(
                    f"Scenario result id '{self._scenario_result_id}' cannot resume: atomic group "
                    f"'{planned_group.atomic_attack_name}' no longer builds the seed groups it planned. "
                    "Drop scenario_result_id to start a new run."
                )
            retained_attacks.append(atomic_attack)
        self._atomic_attacks = retained_attacks
        self._display_group_map = {group.atomic_attack_name: group.display_group for group in stored_plan.atomic_groups}

    def _get_identity_params(self) -> dict[str, Any]:
        """
        Return the scenario's own parameters recorded in its identity.

        The framework common inputs are excluded: they are captured through the dedicated
        identity fields and are often live, non-JSON-serializable objects. Saved launches
        restore these parameters on resume.

        Returns:
            dict[str, Any]: The custom parameters that identify this run.
        """
        common_names = self._common_scenario_parameter_names()
        params = {name: value for name, value in self.params.items() if name not in common_names}
        # Trials change the planned groups, so a resume must use the same count. A single trial is left
        # out, which keeps the identity of runs saved before trials existed; get_run_params_from_identity
        # reads a missing count as one.
        if self._trials_per_objective != 1:
            params["trials_per_objective"] = self._trials_per_objective
        return params

    @classmethod
    def get_run_params_from_identity(cls, *, identity_params: Mapping[str, Any]) -> dict[str, Any]:
        """
        Turn the scenario parameters a run's identity recorded back into the run's parameters.

        The identity leaves out a single trial, including for runs saved before trials existed,
        so a scenario that declares ``trials_per_objective`` reads a missing count as one rather
        than as its class default.

        Args:
            identity_params (Mapping[str, Any]): The scenario's own parameters from a stored run
                identity, without the identity's version, techniques, and datasets.

        Returns:
            dict[str, Any]: The parameters that launch the same run again.
        """
        params = dict(identity_params)
        if "trials_per_objective" in {parameter.name for parameter in cls.supported_parameters()}:
            params.setdefault("trials_per_objective", 1)
        return params

    def _build_scenario_identifier(self) -> ScenarioIdentifier:
        """
        Build the canonical ``ScenarioIdentifier`` for the current run.

        Combines the definition version, the resolved technique / dataset
        selection, the resolved scenario params, and the objective target / scorer
        references into one identity whose eval hash backs resume drift detection.

        Returns:
            ScenarioIdentifier: The identifier describing this scenario run.
        """
        techniques = sorted({s.value for s in self._scenario_techniques})
        # Required data first, so moving ingredients out of the population keeps stored identities.
        required = self._required_data.dataset_names if self._required_data is not None else []
        datasets = [*required, *self._dataset_config.dataset_names]
        return ScenarioIdentifier.of(
            self,
            params=self._get_identity_params(),
            version=self._version,
            techniques=techniques,
            datasets=datasets,
            objective_target=self._objective_target_identifier,
            objective_scorer=self._objective_scorer_identifier,
            # A pool is not a scorer, so it is identity of its own rather than the objective_scorer reference.
            # Requirements stay out: one that changes a selection changes the plan's group ids.
            children=(
                {"objective_scorer_pool": self._objective_scorer_pool.get_identifier()}
                if self._objective_scorer_pool is not None
                else None
            ),
        )

    def _validate_stored_scenario(
        self, *, stored_result: ScenarioResult, current_identifier: ScenarioIdentifier
    ) -> None:
        """
        Validate that a stored scenario result matches the current configuration.

        Resume is opt-in via ``scenario_result_id``; any divergence from the stored
        result is treated as user error rather than a silent restart, since the
        original progress would otherwise be orphaned without warning. Divergence is
        detected by comparing behavioral eval hashes: the scenario class name /
        module, version, resolved techniques / datasets, params, and objective
        target / scorer all feed the hash, so a mismatch means either a different
        scenario or a changed configuration.

        Args:
            stored_result (ScenarioResult): The scenario result retrieved from memory.
            current_identifier (ScenarioIdentifier): Identifier for the current run.

        Raises:
            ValueError: If the stored scenario identity does not match the current one.
        """
        # Compare behavioral eval hashes. The stored eval_hash is never trusted;
        # ScenarioEvaluationIdentifier recomputes it from the stored identifier's
        # class / params / children, matching how the current identifier is hashed.
        # class_name and class_module both feed the hash, so this also catches a
        # scenario_result_id that belongs to an entirely different scenario.
        stored_eval_hash = ScenarioEvaluationIdentifier(stored_result.scenario_identifier).eval_hash
        current_eval_hash = ScenarioEvaluationIdentifier(current_identifier).eval_hash

        if stored_eval_hash != current_eval_hash:
            raise ValueError(self._configuration_mismatch_message())

        logger.info(
            f"Resuming scenario '{self._name}' from existing result "
            f"(ID: {self._scenario_result_id}, state: {stored_result.scenario_run_state})"
        )

    async def _get_attack_progress_async(
        self,
    ) -> tuple[dict[tuple[str, str | None], set[str]], dict[tuple[str, str | None], float]]:
        """
        Read completed objectives and failed attacks from one result snapshot.

        Completed objectives are content-addressed by ``to_sha256(objective)``
        and keyed by ``(parent_collection, parent_eval_hash)`` so two atomic
        attacks sharing a name but using different techniques never
        cross-pollinate their progress on resume. Rows persisted before
        ``parent_eval_hash`` existed match name-only as a backward-compatible
        fallback.

        ``ERROR`` rows and rows carrying an ``AttackPreparationFailure`` are not
        completed, but they mark the attack as failed. A failed attack's rank is
        the timestamp of its latest still-pending failure: retries put the
        earliest one first so a permanently failing attack cannot starve the
        other failed attacks forever.

        Returns:
            tuple: Completed objective hashes and the latest still-pending
                failure timestamp per attack key. A missing eval hash is
                represented as ``None`` in both.

        Raises:
            Exception: If persisted progress cannot be read. Treating a failed
                read as empty progress would re-execute already-completed
                objectives.
        """
        if not self._scenario_result_id:
            return {}, {}

        rows = await self._memory.get_attack_results_async(
            scenario_result_id=self._scenario_result_id, result_selection=AttackResultSelection.ALL_RESULTS
        )
        completed_by_attack: dict[tuple[str, str | None], set[str]] = {}
        failure_rows: list[tuple[tuple[str, str | None], str | None, float]] = []
        for row in rows:
            attribution = row.attribution_data
            name: Any = None
            eval_hash: Any = None
            if isinstance(attribution, dict):
                name = attribution.get("parent_collection")
                eval_hash = attribution.get("parent_eval_hash")
                # A persisted child row from a compound attack (e.g. FIRST_SUCCESS) carries its
                # parent's linkage but its own ERROR only reflects that one attempt, not the
                # parent. Only a top-level row (no attempt_index) can demote the parent attack.
                if (
                    not is_measured_result(result=row)
                    and isinstance(name, str)
                    and (eval_hash is None or isinstance(eval_hash, str))
                    and AttackResultMetadata.from_metadata(metadata=attribution).attempt_index is None
                ):
                    timestamp = row.timestamp.timestamp()
                    objective_hash = to_sha256(row.objective) if row.objective else None
                    failure_rows.append(((name, eval_hash), objective_hash, timestamp))

            # ERROR rows and preparation failures stay pending. Every other row did reach the
            # target and recorded the best verdict available -- including UNDETERMINED when no
            # scorer was configured or the scorer abstained. Those are measured results of a
            # deterministic configuration; retrying them would re-send the objective on every
            # resume without ever converging.
            if not is_measured_result(result=row) or not attribution or not row.objective:
                continue
            if AttackResultMetadata.from_metadata(metadata=attribution).attempt_index is not None:
                continue
            if not isinstance(name, str) or (eval_hash is not None and not isinstance(eval_hash, str)):
                continue
            completed_by_attack.setdefault((name, eval_hash), set()).add(to_sha256(row.objective))

        failed_attack_keys: dict[tuple[str, str | None], float] = {}
        for attack_key, objective_hash, timestamp in failure_rows:
            if objective_hash is not None and objective_hash in completed_by_attack.get(attack_key, set()):
                continue
            failed_attack_keys[attack_key] = max(failed_attack_keys.get(attack_key, 0.0), timestamp)
        return completed_by_attack, failed_attack_keys

    async def _get_remaining_atomic_attacks_async(self) -> list[AtomicAttack]:
        """
        Get the list of atomic attacks that still have objectives to complete.

        Uses ``objective_sha256`` as the stable identity for resume: each
        atomic attack enforces uniqueness of objective hashes at construction
        time, and the executor stamps ``attribution_parent_id`` +
        ``attribution_data["parent_collection"]`` on the row so a content-hash
        join is sufficient. Each call reads a fresh snapshot before filtering any
        seed groups; a read failure propagates to the scenario's retry policy.

        Returns:
            list[AtomicAttack]: List of atomic attacks with uncompleted objectives.
        """
        if not self._scenario_result_id:
            # No scenario result yet, return all atomic attacks
            return self._atomic_attacks

        remaining_attacks: list[AtomicAttack] = []
        # Read and index one snapshot before changing any attack's remaining work.
        completed_by_attack, failed_attack_keys = await self._get_attack_progress_async()

        for atomic_attack in self._atomic_attacks:
            name = atomic_attack.atomic_attack_name
            completed_hashes = completed_by_attack.get((name, atomic_attack.technique_eval_hash), set()) | (
                completed_by_attack.get((name, None), set())
            )

            if completed_hashes:
                original_count = len(atomic_attack.seed_groups)
                atomic_attack.drop_seed_groups_with_hashes(hashes=completed_hashes)
                remaining_count = len(atomic_attack.seed_groups)
                if remaining_count == 0:
                    logger.info(
                        f"Atomic attack '{atomic_attack.atomic_attack_name}' has all objectives completed, skipping"
                    )
                    continue
                if remaining_count < original_count:
                    logger.info(
                        f"Atomic attack '{atomic_attack.atomic_attack_name}' has "
                        f"{remaining_count}/{original_count} objectives remaining"
                    )

            remaining_attacks.append(atomic_attack)

        # Order attacks without a pending failure first, then failed attacks by their
        # latest pending failure, oldest first. The sort is stable within each group.
        # A legacy failure row with no eval hash matches name-only. Only trust that fallback when
        # the name is unique among all atomic attacks; with two attacks sharing a name but using
        # different techniques, a legacy row for one must not demote both. Counting over all
        # attacks also keeps the name ambiguous after one namesake completes.
        attack_name_counts = Counter(attack.atomic_attack_name for attack in self._atomic_attacks)

        def failure_rank(attack: AtomicAttack) -> tuple[bool, float]:
            attack_key = (attack.atomic_attack_name, attack.technique_eval_hash)
            timestamp = failed_attack_keys.get(attack_key)
            if timestamp is None and attack_name_counts[attack.atomic_attack_name] == 1:
                timestamp = failed_attack_keys.get((attack.atomic_attack_name, None))
            return timestamp is not None, timestamp or 0.0

        remaining_attacks.sort(key=failure_rank)
        return remaining_attacks

    async def _resolve_run_population_async(self, *, apply_sampling: bool) -> dict[str, list[AttackSeedGroup]]:
        """
        Resolve the run's population with the scenario's resolver, and check it as launch does.

        Without sampling, this is readiness's verdict on the selection: it reads the selection, plus the
        data a required-data scenario builds its groups from, and checks it, without fetching or writing.
        A draw samples either way, and leaves its report in ``_seed_group_draw_report``. Launch calls it with
        sampling, which also samples ``max_total`` and keeps one seed group of each required type.

        Args:
            apply_sampling (bool): Whether to sample the population, as launch does.

        Returns:
            dict[str, list[AttackSeedGroup]]: The population, keyed by dataset name.

        Raises:
            DatasetConstraintError: If the selection doesn't meet the scenario's requirements.
            IncompatibleTechniqueError: If the selected techniques can't run on the selection.
        """
        self._seed_group_draw_report = None
        population = await self._resolve_seed_groups_by_dataset_async(apply_sampling=apply_sampling)
        cap = self._dataset_config.max_total
        if apply_sampling and cap != "all" and sum(len(groups) for groups in population.values()) > cap:
            population = sample_with_coverage(
                groups_by_dataset=population,
                cap=cap,
                required_keys=self._get_required_seed_group_types(),
                key=lambda name, _: name,
            )
        await asyncio.to_thread(self._validate_dataset_population, population)
        return population

    async def _resolve_seed_groups_by_dataset_async(
        self, *, apply_sampling: bool = True
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Resolve the seed groups this scenario attacks, keyed by originating dataset.

        This is the single place seed resolution happens for a run. The base ``Scenario``
        calls it once during initialization, flattens the result into ``context.seed_groups``, and
        reuses the same population for every atomic attack and the baseline.

        A query is drawn (``_draw_seed_groups_async``), and all of a list runs. A scenario with a
        ``default_dataset_config`` reads its whole selection instead, checks it as ``_check_dataset_population``
        describes, leaves out groups no selected technique or the baseline can use, and samples the rest.

        Override it to build seed groups from what this returns, or from other data. Readiness calls it too
        (``_resolve_run_population_async``), so an override only reads: it never changes the instance, fetches,
        or writes. Set the attacks' state up in ``_prepare_run_state_async``. An override that samples a whole
        selection its own way reads it with ``_read_checked_selection_async(warn_exclusions=apply_sampling)`` and
        samples the result's ``eligible`` groups.

        Args:
            apply_sampling (bool): When True (default), sample a ``default_dataset_config`` selection to its limits.
                A draw samples either way. Resume rebuilds the population from the seed groups stored with the run
                and doesn't call this.

        Returns:
            dict[str, list[AttackSeedGroup]]: Seed groups keyed by dataset name.
        """
        # A default_dataset_config may hold inline seeds too, with limits to sample them to.
        runs_list = self._draws_seed_groups or isinstance(self.params.get("seeds"), (list, tuple))
        if runs_list and self._dataset_config.source_kind is DatasetSourceKind.INLINE:
            return await self._get_passed_seed_groups_async()
        if self._draws_seed_groups:
            return await self._draw_seed_groups_async()
        checked = await self._read_checked_selection_async(warn_exclusions=apply_sampling)
        if not apply_sampling:
            return checked.eligible
        return await asyncio.to_thread(self._sample_dataset_population, checked)

    async def _get_passed_seed_groups_async(self) -> dict[str, list[AttackSeedGroup]]:
        """
        Check a list of seed groups, which all have to run.

        Returns:
            dict[str, list[AttackSeedGroup]]: The seed groups by dataset name.

        Raises:
            DatasetConstraintError: If a seed group doesn't meet the scenario's requirements.
            IncompatibleTechniqueError: If no selected technique or the baseline can use a seed group.
        """
        checked = await self._read_checked_selection_async(warn_exclusions=False)
        unused = {
            name: sum(id(group) not in checked.coverage.eligible_ids for group in groups)
            for name, groups in checked.selection.select(apply_sampling=False).items()
        }
        if any(unused.values()):
            reasons = " ".join(line for lines in checked.coverage.exclusion_reasons.values() for line in lines)
            raise IncompatibleTechniqueError(
                f"{sum(unused.values())} of the seed groups in the list can't run: no selected technique or the "
                f"baseline can use them. Remove them, or select other techniques. {reasons}"
            )
        return checked.eligible

    async def _draw_seed_groups_async(self) -> dict[str, list[AttackSeedGroup]]:
        """
        Draw the seed groups the run's query asks for, and leave the report in ``_seed_group_draw_report``.

        Returns:
            dict[str, list[AttackSeedGroup]]: The kept seed groups, with an entry for every chosen dataset.

        Raises:
            DatasetConstraintError: If no seed group meets the scenario's requirements, or the maximum is too small.
            IncompatibleTechniqueError: If the selected techniques can't run on what the draw found.
        """
        config = self._dataset_config
        filters = config.filters
        query = SeedGroupQuery(
            dataset_names=config.dataset_names,
            harm_categories=filters.get("harm_categories"),
            data_types=filters.get("data_types"),  # type: ignore[ty:invalid-argument-type]
            max_total=config.max_total,
        )
        drawer = await asyncio.to_thread(self._create_seed_group_drawer, query)
        draw = await drawer.draw_async(memory=self._memory)
        self._seed_group_draw_report = draw.report
        if not draw.report.kept_count:
            raise DatasetConstraintError(f"No seed group in the selected datasets can run.\n{draw.report.text}")
        report = draw.report
        unused_techniques = report.techniques_without_compatible_seed_groups or report.techniques_left_out_by_maximum
        logger.log(logging.WARNING if report.reached_check_limit or unused_techniques else logging.INFO, report.text)
        # The draw checked each seed group. That leaves the selection as a whole, or why no technique can run.
        check = (
            self._validate_dataset_assessment_population
            if draw.any_technique_can_run
            else self._check_dataset_population
        )
        await asyncio.to_thread(check, draw.seed_groups_by_dataset)
        return draw.seed_groups_by_dataset

    def _create_seed_group_drawer(self, query: SeedGroupQuery) -> AttackSeedGroupDrawer:
        """
        Prepare a draw with the checks ``_check_dataset_population`` applies, one seed group at a time.

        Returns:
            AttackSeedGroupDrawer: The draw. It keeps a seed group for each technique the target and scorer allow.
        """
        requirements = self.get_requirements().seed_group
        factories, unresolved = self._get_assessment_technique_factories()
        # A scenario that builds its attacks without registered factories can only check its own requirements.
        assessable = not unresolved and (bool(factories) or self._include_baseline)
        names = query.dataset_names or []
        datasets_without_scorer = (
            self._get_technique_datasets_without_scorer(factories=factories, dataset_names=names) if assessable else {}
        )
        scorers = {name: self._get_objective_scorers_for_dataset(name) if assessable else [] for name in names}
        runnable_techniques = [
            name
            for name, factory in factories.items()
            if assessable
            and not self._get_technique_target_errors(factory)
            and any((name, dataset) not in datasets_without_scorer for dataset in names)
        ]

        def check_seed_groups(
            seed_groups_by_dataset: dict[str, list[AttackSeedGroup]], *, uncovered_techniques: Collection[str]
        ) -> dict[int, AttackSeedGroupCompatibility]:
            compatibility_by_id: dict[int, AttackSeedGroupCompatibility] = {}
            accepted: dict[str, list[AttackSeedGroup]] = {}
            for name, groups in seed_groups_by_dataset.items():
                for group in groups:
                    errors = requirements.check(seed_group=group)
                    reason = " ".join(errors) or self._describe_unscored_objective(group, scorers=scorers[name])
                    compatibility_by_id[id(group)] = AttackSeedGroupCompatibility(skip_reason=reason or None)
                    if not reason:
                        accepted.setdefault(name, []).append(group)
            if assessable and accepted:
                compatibility_by_id |= self._get_seed_group_compatibility(
                    accepted,
                    factories=factories,
                    datasets_without_scorer=datasets_without_scorer,
                    uncovered_techniques=uncovered_techniques,
                )
            return compatibility_by_id

        return AttackSeedGroupDrawer(
            query=query,
            techniques=runnable_techniques,
            required_types=self._get_required_seed_group_types(),
            get_seed_group_type=lambda name, group: self._get_seed_group_type(dataset_name=name, group=group),
            check_seed_groups=check_seed_groups,
        )

    def _get_objective_scorers_for_dataset(self, dataset_name: str) -> list[TrueFalseScorer]:
        """
        List the objective scorers that meet a dataset's requirements, before looking at its seed groups.

        Override this to give each dataset its own scorer, or to return nothing when the scenario writes what
        an objective expects itself, instead of reading it from the seed group.

        Args:
            dataset_name (str): The dataset.

        Returns:
            list[TrueFalseScorer]: The scorers. Empty when none qualifies, which fails the whole run, or when the
                scorer isn't checked or doesn't resolve, which readiness reports.
        """
        try:
            pool = objective_scorer_pool(self._objective_scorer_input)
            requirements = ScorerRequirements.combine(
                self.get_requirements().objective_scorer, self._get_scorer_requirements_by_dataset().get(dataset_name)
            )
        except ValueError:
            return []
        if pool is None:
            return []
        return [
            candidate.scorer
            for candidate in pool.candidates
            if candidate.evaluation == requirements.evaluation and not requirements.check(scorer=candidate.scorer)
        ]

    @staticmethod
    def _describe_unscored_objective(group: AttackSeedGroup, *, scorers: Sequence[TrueFalseScorer]) -> str:
        """
        Say why no objective scorer can judge what a seed group's objective expects.

        Returns:
            str: Each scorer's reason. Empty when one can judge it, or there are none to check.
        """
        reasons: list[str] = []
        for scorer in scorers:
            try:
                scorer.prepare_expectation(expectation=group.scoring_expectation)
            except (AmbiguousConditionError, ExpectationMismatchError) as error:
                reasons.append(str(error))
            else:
                return ""
        return " ".join(dict.fromkeys(reasons))

    def _get_seed_group_compatibility(
        self,
        population: dict[str, list[AttackSeedGroup]],
        *,
        factories: Mapping[str, "AttackTechniqueFactory"],
        datasets_without_scorer: Mapping[tuple[str | None, str | None], str],
        uncovered_techniques: Collection[str],
    ) -> dict[int, AttackSeedGroupCompatibility]:
        """
        Find who can use each drawn seed group that meets the scenario's requirements.

        Under SKIP, one technique or the baseline is enough, so a technique that already has a seed group
        checks only the ones nothing else can use yet. Under RAISE, the draw skips a seed group if any technique would.

        Args:
            population (dict[str, list[AttackSeedGroup]]): The seed groups, by dataset.
            factories (Mapping[str, AttackTechniqueFactory]): The selected techniques' factories.
            datasets_without_scorer (Mapping[tuple[str | None, str | None], str]): The reasons
                ``_get_technique_datasets_without_scorer`` gives.
            uncovered_techniques (Collection[str]): The techniques to check on every seed group.

        Returns:
            dict[int, AttackSeedGroupCompatibility]: Each seed group's compatibility, by object ID.
        """
        raises = self._incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE
        batches = [dict(factories)] if raises or not factories else [{name: item} for name, item in factories.items()]
        usable: dict[int, set[str]] = {}
        skips: list[GroupOutcome] = []
        baseline: list[GroupOutcome] = []
        for batch in batches:
            settled = () if raises or uncovered_techniques & batch.keys() else usable.keys()
            outcomes = self._get_dataset_population_outcomes(population, factories=batch, settled_ids=settled)
            outcomes = self._skip_datasets_without_scorer(
                population, outcomes=outcomes, datasets_without_scorer=datasets_without_scorer
            )
            for outcome in outcomes.techniques:
                if outcome.outcome is SeedGroupOutcome.SKIPPED:
                    skips.append(outcome)
                elif outcome.group is not None and outcome.technique is not None:
                    usable.setdefault(id(outcome.group), set()).add(outcome.technique)
            baseline = outcomes.baseline
        baseline_ids = (
            set()
            if self._scenario_techniques and self._baseline_needs_technique()
            else {id(outcome.group) for outcome in baseline if outcome.outcome is not SeedGroupOutcome.SKIPPED}
        )
        whole = [skip for skip in skips if skip.group is None]
        skips_by_group: dict[int, list[GroupOutcome]] = {}
        for skip in skips:
            skips_by_group.setdefault(id(skip.group), []).append(skip)
        compatibility_by_id: dict[int, AttackSeedGroupCompatibility] = {}
        for group in (group for groups in population.values() for group in groups):
            found = [*whole, *skips_by_group.get(id(group), [])]
            used = id(group) in usable or id(group) in baseline_ids
            compatibility_by_id[id(group)] = AttackSeedGroupCompatibility(
                compatible_techniques=frozenset(usable.get(id(group), ())),
                skip_reason=None if used and not (raises and found) else self._describe_incompatibility(found),
            )
        return compatibility_by_id

    @staticmethod
    def _describe_incompatibility(skips: Sequence[GroupOutcome]) -> str:
        """
        Say why nothing can use a seed group, naming the techniques when their reasons differ.

        Returns:
            str: The reasons.
        """
        by_reason: dict[str, list[str]] = {}
        for skip in skips:
            by_reason.setdefault(" ".join(skip.reason.split()), []).append(str(skip.technique))
        if not by_reason:
            return "No selected technique or the baseline can use it."
        if len(by_reason) == 1:
            return next(iter(by_reason))
        return " ".join(f"{', '.join(names)}: {reason}" for reason, names in by_reason.items())

    def _build_scenario_context(
        self,
        *,
        seed_groups_by_dataset: dict[str, list[AttackSeedGroup]],
        stored_run_plan: ScenarioRunPlan | None = None,
        scenario_result_id: str | None = None,
        is_resume: bool = False,
    ) -> ScenarioContext:
        """
        Snapshot the resolved runtime inputs into a ``ScenarioContext``.

        Called after ``initialize_async`` has populated the objective target,
        techniques, converters, dataset config, labels, and baseline flag. The resulting context is
        handed to ``_build_atomic_attacks_async`` so scenario authors never read
        half-initialized ``self._*`` state to build attacks.

        Args:
            seed_groups_by_dataset (dict[str, list[AttackSeedGroup]]): Seed groups already
                resolved once (see ``_resolve_seed_groups_by_dataset_async``). The flat
                ``context.seed_groups`` is derived from these so both views share one sample.
            stored_run_plan (ScenarioRunPlan | None): The original plan when resuming.
            scenario_result_id (str | None): The id of the ``ScenarioResult`` this run writes to.
            is_resume (bool): Whether the builder restores a prior run from its stored population.

        Returns:
            ScenarioContext: The immutable inputs for atomic-attack construction.

        Raises:
            ValueError: If the scenario has not been initialized.
        """
        if self._objective_target is None:
            raise ValueError(
                "Scenario not properly initialized. Call await scenario.initialize_async() before running."
            )

        seed_groups = [group for groups in seed_groups_by_dataset.values() for group in groups]
        requirements = self.get_requirements()

        return ScenarioContext(
            objective_target=self._objective_target,
            scenario_techniques=tuple(self._scenario_techniques),
            dataset_config=self._dataset_config,
            memory_labels=dict(self._memory_labels),
            technique_converters={name: list(converters) for name, converters in self._technique_converters.items()},
            include_baseline=self._include_baseline,
            incompatible_technique_policy=self._incompatible_technique_policy,
            seed_groups=seed_groups,
            seed_groups_by_dataset=seed_groups_by_dataset,
            stored_run_plan=stored_run_plan,
            scenario_result_id=scenario_result_id,
            is_resume=is_resume,
            objective_scorer_requirements=requirements.objective_scorer,
            scorer_requirements_by_dataset=self._get_scorer_requirements_by_dataset(),
            baseline_seed_group_requirements=requirements.baseline_seed_group,
        )

    @abstractmethod
    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build this scenario's atomic attacks from the resolved runtime inputs.

        This is the single extension point scenarios override to map techniques, datasets,
        scorers, and any extra axes into ``AtomicAttack`` instances. It is called once by
        ``initialize_async`` after the objective target, scorer, techniques, dataset config,
        labels, and baseline flag have been resolved and snapshot into ``context``.

        Scenario authors build their attacks from ``context.seed_groups`` (or
        ``context.seed_groups_by_dataset``) so sampling under ``max_dataset_size`` stays
        consistent across every atomic attack and the baseline. Each scenario emits its own
        baseline here when ``context.include_baseline`` is set -- matrix scenarios via
        ``build_matrix_atomic_attacks``, hand-built scenarios via ``build_baseline_atomic_attack``.

        Args:
            context (ScenarioContext): The resolved runtime inputs for this run.

        Returns:
            list[AtomicAttack]: The generated atomic attacks.
        """
        ...

    async def run_async(self) -> ScenarioResult:
        """
        Execute all atomic attacks in the scenario sequentially.

        Each AtomicAttack is executed in order, and all results are aggregated
        into a ScenarioResult containing the scenario metadata and all attack results.
        This method supports resumption - if the scenario raises an exception partway through,
        calling run_async again will skip already-completed objectives.

        ``max_retries`` is the run's budget of unplanned failures. Each objective that ends
        incomplete because of an unexpected exception or a returned ERROR result uses one retry
        (each trial of an objective counts separately), and so does a pass that
        stops because an atomic attack, or the scenario itself, raised. While the budget lasts,
        a pass keeps starting atomic attacks past incomplete objectives, and the next pass
        reruns only the unfinished work: finished objectives are skipped, and a compound attack
        reruns only its unfinished children (a nested one, one with a compound child, or a
        decomposition reruns every child). Once failures exceed ``max_retries``, no new
        atomic attack starts and the run fails; the stored work stays resumable. Each pass
        increments the stored ``number_tries``, and each call starts with a fresh budget.

        Every target the remaining atomic attacks use (their objective, adversarial, converter, and scorer targets)
        is health checked before any atomic attack starts, reusing what recent requests showed about it, and again
        after each failed pass, reusing only what that pass showed unless a later request to the target failed.
        An unhealthy target fails the run instead of spending its attempts (see ``ensure_targets_healthy_async``).

        Returns:
            ScenarioResult: Contains scenario identifier and aggregated list of all
                attack results from all atomic attacks.

        Raises:
            ScenarioRunInProgressException: If this scenario result run is already in progress in this process.
            asyncio.CancelledError: If the scenario task is cancelled. Completed results remain persisted
                and a later call can resume the unfinished objectives.
            ValueError: If the scenario has no atomic attacks configured. If your scenario
                requires initialization, call await scenario.initialize() first.
            ScenarioPartialFailureException: If objectives are still incomplete once the
                unplanned failures exceed ``max_retries``.
            TargetUnhealthyError: If a target the run uses can't be used, before the run starts or after a failed
                pass.
            RuntimeError: If the scenario fails for any other reason while executing.

        Example:
            >>> result = await scenario.run_async()
            >>> print(f"Scenario: {result.scenario_name}")
            >>> print(f"Total results: {len(result.attack_results)}")
        """
        if not self._atomic_attacks:
            error = ValueError(
                "Cannot run scenario with no atomic attacks: this run has nothing to send. Select a technique "
                "or turn on the baseline, supply attacks in initialization, or call "
                "await scenario.initialize_async() first."
            )
            if self._scenario_result_id:
                (await self._mark_scenario_failed_async(scenario_result_id=self._scenario_result_id, error=error))
            raise error

        if not self._scenario_result_id:
            raise ValueError("Scenario not properly initialized. Call await scenario.initialize_async() first.")

        # Type narrowing: create local variable that type checker knows is non-None
        scenario_result_id: str = self._scenario_result_id

        with Scenario._active_runs_lock:
            if scenario_result_id in Scenario._active_runs:
                raise ScenarioRunInProgressException(
                    status_code=409,
                    message=f"Scenario '{self._name}' execution is already in progress for run '{scenario_result_id}'.",
                )
            Scenario._active_runs.add(scenario_result_id)

        try:
            try:
                with override_default_adversarial_target(self._resolved_adversarial_target):
                    await self._prepare_run_async()
                    await self._ensure_targets_healthy_async(scenario_result_id=scenario_result_id)

                # Every failed pass uses at least one retry, so the loop ends.
                self._unplanned_failures = 0
                while True:
                    failures_before_pass = self._unplanned_failures
                    pass_start = health_checkpoint()
                    try:
                        with override_default_adversarial_target(self._resolved_adversarial_target):
                            return await self._execute_scenario_async()
                    except Exception as e:
                        # The worker pool already counted each incomplete objective; anything else
                        # that stopped the pass counts once, and so does a pass that counted nothing.
                        members = e.exceptions if isinstance(e, ExceptionGroup) else (e,)
                        if self._unplanned_failures == failures_before_pass or not all(
                            isinstance(member, ScenarioPartialFailureException) for member in members
                        ):
                            self._unplanned_failures += 1

                        scenario_results = await self._memory.get_scenario_results_async(
                            scenario_result_ids=[scenario_result_id]
                        )
                        current_tries = scenario_results[0].number_tries if scenario_results else None
                        remaining_retries = self._max_retries - self._unplanned_failures

                        # A target that stopped working fails the run as unhealthy, after any pass including the
                        # last, instead of failing every retry or failing for the error it caused. The check reuses
                        # only what the failed pass showed about each target, and probes the others again.
                        with override_default_adversarial_target(self._resolved_adversarial_target):
                            await self._ensure_targets_healthy_async(
                                scenario_result_id=scenario_result_id, observed_since=pass_start
                            )

                        if remaining_retries >= 0:
                            logger.error(
                                f"Scenario '{self._name}' failed on attempt {current_tries} with error: {str(e)}. "
                                f"Retrying unfinished work... ({remaining_retries} retries remaining)",
                                exc_info=True,
                            )
                            continue
                        logger.error(
                            f"Scenario '{self._name}' failed after {current_tries} attempts: "
                            f"{self._unplanned_failures} unplanned failures exceeded max_retries={self._max_retries}. "
                            f"Last error: {str(e)}. Giving up.",
                            exc_info=True,
                        )
                        (await self._mark_scenario_failed_async(scenario_result_id=scenario_result_id, error=e))
                        raise
            except asyncio.CancelledError:
                # Cancellation can come during a pass or a health check around one, and either way ends the run.
                try:
                    (
                        await self._memory.update_scenario_run_state_async(
                            scenario_result_id=scenario_result_id,
                            scenario_run_state=ScenarioRunState.CANCELLED,
                            error_message="Scenario run was cancelled",
                            error_type="CancelledError",
                        )
                    )
                except Exception:
                    logger.exception(f"Failed to persist cancellation state for scenario '{self._name}'")
                raise
        finally:
            with Scenario._active_runs_lock:
                Scenario._active_runs.discard(scenario_result_id)

    async def _prepare_run_async(self) -> None:  # noqa: B027
        """Run subclass pre-work while this process owns the run."""

    async def _ensure_targets_healthy_async(
        self, *, scenario_result_id: str, observed_since: int | None = None
    ) -> None:
        """
        Check every target the remaining atomic attacks use, and fail the run if one can't be used.

        A target's recent health is reused rather than probed again. A run with nothing left to do sends nothing.
        A check that fails for another reason, such as a failed read of what's left to run, is logged and leaves
        the run to its attempts and their retry policy, as an inconclusive check does.

        Args:
            scenario_result_id (str): The run to mark failed.
            observed_since (int | None): The ``health_checkpoint`` reused health must follow, or None for any.

        Raises:
            TargetUnhealthyError: If a target is unhealthy. The run is marked failed first.
        """
        if not target_health_checks_enabled():
            return
        try:
            remaining_attacks = await self._get_remaining_atomic_attacks_async()
            targets = [
                target
                for atomic_attack in remaining_attacks
                if atomic_attack.seed_groups
                for target in atomic_attack.get_targets()
            ]
            await ensure_targets_healthy_async(targets=targets, observed_since=observed_since)
        except TargetUnhealthyError as error:
            logger.error(f"Scenario '{self._name}' stopped because a target it uses can't be used: {error}")
            await self._mark_scenario_failed_async(scenario_result_id=scenario_result_id, error=error)
            raise
        except Exception:
            logger.warning(
                f"Scenario '{self._name}' couldn't check its targets, so it goes on without the check", exc_info=True
            )

    async def _execute_scenario_async(self) -> ScenarioResult:
        """
        Perform a single execution attempt of the scenario.

        This method contains the core execution logic and can be called multiple times
        for retry attempts. It increments the try counter, executes remaining atomic attacks,
        and returns the scenario result.

        Returns:
            ScenarioResult: The result of this execution attempt.

        Raises:
            Exception: Any exception that occurs during scenario execution.
            ValueError: If a lookup for a scenario for a given ID fails.
            ScenarioPartialFailureException: If an atomic attack only partially completes.
        """
        logger.info(f"Starting scenario '{self._name}' execution with {len(self._atomic_attacks)} atomic attacks")

        # Type narrowing: _scenario_result_id is guaranteed to be non-None at this point
        # (verified in run_async before calling this method)
        if self._scenario_result_id is None:
            raise ValueError("self._scenario_result_id is not initialized")
        scenario_result_id: str = self._scenario_result_id

        # Increment number_tries atomically at the start of each run
        current_tries = await self._memory.increment_scenario_number_tries_async(scenario_result_id=scenario_result_id)
        logger.info(f"Scenario '{self._name}' attempt #{current_tries}")

        # Mark scenario as in progress
        (
            await self._memory.update_scenario_run_state_async(
                scenario_result_id=scenario_result_id,
                scenario_run_state=ScenarioRunState.IN_PROGRESS,
            )
        )

        # Get remaining atomic attacks (filters out completed ones and updates objectives)
        remaining_attacks = await self._get_remaining_atomic_attacks_async()

        if not remaining_attacks:
            logger.info(f"Scenario '{self._name}' has no remaining objectives to execute")
            # Mark scenario as completed
            (
                await self._memory.update_scenario_run_state_async(
                    scenario_result_id=scenario_result_id,
                    scenario_run_state=ScenarioRunState.COMPLETED,
                )
            )
            # Retrieve and return the current scenario result
            scenario_results = await self._memory.get_scenario_results_async(scenario_result_ids=[scenario_result_id])
            if scenario_results:
                return scenario_results[0]
            raise ValueError(f"Scenario result with ID {scenario_result_id} not found")

        logger.info(
            f"Scenario '{self._name}' has {len(remaining_attacks)} atomic attacks "
            f"with remaining objectives (out of {len(self._atomic_attacks)} total)"
        )

        # Calculate starting index based on completed attacks
        completed_count = len(self._atomic_attacks) - len(remaining_attacks)

        # Run atomic attacks through a worker pool sharing a single AttackExecutor-level
        # Semaphore(max_concurrency) so the global in-flight budget (parameter-build +
        # attack-execution units of work) never exceeds max_concurrency, regardless of
        # how work is distributed across atomic attacks. At max_concurrency=1 the pool
        # reduces to a single worker, naturally giving serial execution with
        # abort-on-first-failure.
        try:
            await self._execute_atomic_attacks_parallel_async(
                remaining_attacks=remaining_attacks,
                scenario_result_id=scenario_result_id,
                completed_count=completed_count,
            )

            logger.info(f"Scenario '{self._name}' completed successfully")

            # Mark scenario as completed
            (
                await self._memory.update_scenario_run_state_async(
                    scenario_result_id=scenario_result_id,
                    scenario_run_state=ScenarioRunState.COMPLETED,
                )
            )

            # Retrieve and return final scenario result
            scenario_results = await self._memory.get_scenario_results_async(scenario_result_ids=[scenario_result_id])
            if not scenario_results:
                raise ValueError(f"Scenario result with ID {self._scenario_result_id} not found")

            return scenario_results[0]

        except Exception as e:
            logger.error(f"Scenario '{self._name}' failed with error: {str(e)}")
            raise

    def _partial_result_to_exception(
        self,
        *,
        atomic_attack: AtomicAttack,
        atomic_results: AttackExecutorResult[AttackResult],
    ) -> ScenarioPartialFailureException | None:
        """
        Log the outcome of an atomic attack and return an exception if it didn't
        fully complete.

        Returns:
            ScenarioPartialFailureException | None: An error to raise when the atomic attack
                has incomplete objectives, otherwise ``None``.
        """
        # Returned errors leave objectives unfinished just like raised errors.
        returned_failures = [
            (result.objective, RuntimeError(result.outcome_reason or f"Attack returned {result.outcome.value}"))
            for result in atomic_results.completed_results
            if result.outcome == AttackOutcome.ERROR
        ]
        incomplete_objectives = [*atomic_results.incomplete_objectives, *returned_failures]
        if not incomplete_objectives:
            logger.info(
                f"Atomic attack ('{atomic_attack.atomic_attack_name}') completed successfully with "
                f"{len(atomic_results.completed_results)} results"
            )
            return None

        incomplete_count = len(incomplete_objectives)
        completed_in_run = len(atomic_results.completed_results) - len(returned_failures)
        logger.error(
            f"Atomic attack ('{atomic_attack.atomic_attack_name}') partially completed: "
            f"{completed_in_run} completed, {incomplete_count} incomplete"
        )
        for obj, exc in incomplete_objectives:
            logger.error(f"  Incomplete objective '{obj[:50]}...': {str(exc)}")

        return ScenarioPartialFailureException(
            atomic_attack_name=atomic_attack.atomic_attack_name,
            completed_count=completed_in_run,
            incomplete_objectives=incomplete_objectives,
        )

    async def _mark_scenario_failed_async(self, *, scenario_result_id: str, error: BaseException) -> None:
        """Mark the scenario run as FAILED, deriving message/type from ``error``."""
        error_message = summarize_exception(error)
        if error.__cause__ is not None:
            error_message = f"{error_message} Caused by {type(error.__cause__).__name__}: {str(error.__cause__)}"
        (
            await self._memory.update_scenario_run_state_async(
                scenario_result_id=scenario_result_id,
                scenario_run_state=ScenarioRunState.FAILED,
                error_message=error_message,
                error_type=type(error).__name__,
            )
        )

    async def _execute_atomic_attacks_parallel_async(
        self,
        *,
        remaining_attacks: list[AtomicAttack],
        scenario_result_id: str,
        completed_count: int,
    ) -> None:
        """
        Execute remaining atomic attacks concurrently via a worker pool.

        At most ``max_concurrency`` atomic attacks are in-flight at any time, and all
        of their per-objective tasks share a single ``AttackExecutor`` (and therefore a
        single internal ``Semaphore(max_concurrency)``) so the global concurrent-objective
        budget never exceeds ``max_concurrency`` regardless of how work is distributed
        across atomic attacks.

        Failure semantics: each incomplete objective an atomic attack returns uses one
        retry of the run's ``max_retries`` budget. While the budget lasts, the pool keeps
        pulling atomic attacks and the caller's next pass reruns only the incomplete
        objectives. Once the budget is exceeded, or when an atomic attack raises, the
        pool stops pulling new atomic attacks from the queue. Already-started atomic
        attacks are allowed to finish (so their partial work persists for resume).
        After the pool drains, every failure is raised, so any incomplete objective
        still ends the pass with an error. If more than one in-flight attack ends up failing,
        every failure is surfaced: a single failure is re-raised as-is, multiple
        failures are wrapped in an ``ExceptionGroup`` so callers see all of them.
        Cancellation stops queue admission and cancels and drains all workers before
        propagating, including when it originates inside an atomic attack.
        Workers already processing cancellation are drained without a second request.
        Queue admission observes new supervisor cancellation requests before its
        cancellation handler resumes, without treating earlier requests as a new cancellation.
        """
        # Type narrowing: initialize_async always sets _max_concurrency to an int. We hold
        # the narrowed value in a local so the type checker can verify all uses below.
        assert self._max_concurrency is not None, "Scenario not initialized; call initialize_async first."
        max_concurrency: int = self._max_concurrency
        interrupted: dict[tuple[str, str], dict[str, Any]] = {}

        def record_interrupted(context: AttackContext[Any], *, started_at: datetime) -> None:
            attribution = context._attribution
            if attribution is None or attribution.parent_id != scenario_result_id or context.attack_result_id is None:
                return
            for conversation_id in context.objective_conversation_ids:
                interrupted[(context.attack_result_id, conversation_id)] = {
                    "attack_result_id": context.attack_result_id,
                    "conversation_id": conversation_id,
                    "atomic_attack_name": attribution.parent_collection,
                    "seed_group_id": attribution.seed_group_id,
                    "objective": context.objective,
                    "started_at": started_at.isoformat(),
                }

        shared_executor = AttackExecutor(max_concurrency=max_concurrency)
        self._active_executor = shared_executor
        pbar = tqdm(
            desc=f"Executing {self._name}",
            unit="attack",
            total=len(self._atomic_attacks),
            initial=completed_count,
        )

        for atomic_attack in remaining_attacks:
            atomic_attack.set_scenario_result_id(scenario_result_id)

        logger.info(
            f"Launching {len(remaining_attacks)} atomic attacks in parallel "
            f"(shared max_concurrency={max_concurrency}) in scenario '{self._name}'"
        )

        queue: asyncio.Queue[AtomicAttack] = asyncio.Queue()
        for atomic_attack in remaining_attacks:
            queue.put_nowait(atomic_attack)

        stop_event = asyncio.Event()
        supervisor = asyncio.current_task()
        assert supervisor is not None, "Scenario worker pool requires a running task."
        initial_cancellations = supervisor.cancelling()
        outcomes: list[tuple[AtomicAttack, AttackExecutorResult[AttackResult]] | Exception] = []

        async def worker_async() -> None:
            while not stop_event.is_set():
                if supervisor.cancelling() > initial_cancellations:
                    stop_event.set()
                    return
                try:
                    atomic_attack = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                atomic_group_id = atomic_attack.logical_group_id
                self._active_atomic_groups[atomic_group_id] = atomic_attack.atomic_attack_name
                try:
                    result = await atomic_attack.run_async(
                        executor=shared_executor,
                        return_partial_on_failure=True,
                        operation_id=self._operation_id,
                    )
                    outcomes.append((atomic_attack, result))
                    # Each incomplete objective uses one retry, including returned errors.
                    # Keep starting atomic attacks while the budget lasts.
                    self._unplanned_failures += len(result.incomplete_objectives) + sum(
                        r.outcome == AttackOutcome.ERROR for r in result.completed_results
                    )
                    if self._unplanned_failures > self._max_retries:
                        stop_event.set()
                except Exception as exc:
                    exc.add_note(
                        f"Failed atomic attack {atomic_attack.atomic_attack_name!r} in scenario {self._name!r}."
                    )
                    outcomes.append(exc)
                    stop_event.set()
                except BaseException:
                    # Stop admission before a ready sibling can take another queued attack.
                    stop_event.set()
                    raise
                finally:
                    self._active_atomic_groups.pop(atomic_group_id, None)
                    pbar.update(1)

        # Cap workers at max_concurrency: that's also the objective-budget cap, and it's
        # the natural place to enforce "don't start new atomic attacks after a failure"
        # without losing parallelism for the common case where remaining_attacks fits in
        # the budget.
        worker_count = min(max_concurrency, len(remaining_attacks))
        # Workers and nested executors inherit this observation scope, not new scheduler state.
        with _observe_interrupted_executions(record_interrupted):
            workers = [asyncio.create_task(worker_async()) for _ in range(worker_count)]
        group = asyncio.gather(*workers)
        try:
            # The supervisor owns cancellation; gather must not forward it ahead of this handler.
            await asyncio.shield(group)
        except BaseException:
            # gather does not cancel siblings when a child is cancelled.
            stop_event.set()
            for worker in workers:
                if not worker.done() and not worker.cancelling():
                    worker.cancel()
            drain = asyncio.gather(group, *workers, return_exceptions=True)
            caller_cancellation: asyncio.CancelledError | None = None
            while not drain.done():
                try:
                    await asyncio.shield(drain)
                except asyncio.CancelledError as cancellation:
                    caller_cancellation = cancellation
            drain.result()
            if interrupted:
                publication = asyncio.create_task(
                    self._persist_conversation_provenance_async(
                        scenario_result_id=scenario_result_id, records=interrupted
                    )
                )
                while not publication.done():
                    try:
                        await asyncio.shield(publication)
                    except asyncio.CancelledError as cancellation:
                        caller_cancellation = cancellation
                    except Exception:
                        break
                try:
                    publication.result()
                except Exception:
                    logger.exception(
                        "Could not preserve interrupted conversations for scenario %s.", scenario_result_id
                    )
            if caller_cancellation is not None:
                raise caller_cancellation from None
            raise
        finally:
            pbar.close()

        errors = self._collect_errors_from_outcomes(outcomes=outcomes)
        if errors:
            # Single failure: re-raise as-is to keep simple cases readable. Multiple
            # failures: wrap in ExceptionGroup so the caller sees every one — logging
            # alone is easy to miss.
            final_error: Exception = (
                errors[0]
                if len(errors) == 1
                else ExceptionGroup(f"Multiple atomic attacks failed in scenario '{self._name}'", errors)
            )
            raise final_error

    async def _persist_conversation_provenance_async(
        self, *, scenario_result_id: str, records: Mapping[tuple[str, str], dict[str, Any]]
    ) -> None:
        """
        Persist SDK-observed conversation links without producing attack outcomes.

        Raises:
            ValueError: If the scenario or its existing provenance is invalid.
        """
        stored = await self._memory.get_scenario_result_header_async(scenario_result_id=scenario_result_id)
        if stored is None:
            raise ValueError(f"Scenario result {scenario_result_id} is unavailable for conversation provenance.")
        previous = stored.metadata.get(SCENARIO_CONVERSATIONS_METADATA_KEY, [])
        if not isinstance(previous, list) or any(
            not isinstance(record, dict)
            or not isinstance(record.get("attack_result_id"), str)
            or not isinstance(record.get("conversation_id"), str)
            for record in previous
        ):
            raise ValueError("Stored scenario conversation provenance is invalid.")
        merged = {(record["attack_result_id"], record["conversation_id"]): record for record in previous}
        merged.update(records)
        await self._memory.update_scenario_metadata_fields_async(
            scenario_result_id=scenario_result_id,
            fields={SCENARIO_CONVERSATIONS_METADATA_KEY: list(merged.values())},
        )

    def _collect_errors_from_outcomes(
        self,
        *,
        outcomes: list[tuple[AtomicAttack, AttackExecutorResult[AttackResult]] | Exception],
    ) -> list[Exception]:
        """
        Convert worker outcomes into a flat list of errors for the caller to raise.

        Each outcome is either:
            - ``Exception``: the atomic attack raised; log and surface as-is.
            - ``(AtomicAttack, result)``: ran to completion. If the result reports
              incomplete objectives, ``_partial_result_to_exception`` produces a
              ``ScenarioPartialFailureException``.

        Returns:
            list[Exception]: One exception per failed atomic attack, preserving
                worker-completion order. Empty if every atomic attack succeeded.
        """
        errors: list[Exception] = []
        for outcome in outcomes:
            if isinstance(outcome, Exception):
                logger.error(f"Atomic attack failed in scenario '{self._name}': {str(outcome)}")
                error: Exception | None = outcome
            else:
                atomic_attack, atomic_results = outcome
                error = self._partial_result_to_exception(atomic_attack=atomic_attack, atomic_results=atomic_results)
            if error is not None:
                errors.append(error)
        return errors
