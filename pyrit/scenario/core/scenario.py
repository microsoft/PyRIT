# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Scenario class for grouping and executing multiple AtomicAttacks.

This module provides the Scenario class that orchestrates the execution of multiple
AtomicAttack instances sequentially, enabling comprehensive security testing campaigns.
"""

import asyncio
import inspect
import logging
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, final

from pyrit.common import get_global_default_values, print_deprecation_message
from pyrit.datasets import find_missing_datasets_async, load_datasets_async
from pyrit.memory import CentralMemory
from pyrit.models import (
    AllAvailableDatasetSize,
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
    ScenarioDatasetSettings,
    ScenarioDatasetSizeCap,
    ScenarioDatasetSizeEstimate,
    ScenarioDatasetSummary,
    ScenarioEvaluationIdentifier,
    ScenarioIdentifier,
    ScenarioResult,
    ScenarioRunPlan,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeEstimateStatus,
    ScenarioRunSizeFactor,
    SeedDatasetGroupProfile,
    SeedGroupDrawReport,
    SeedGroupQuery,
    SeedGroupRequirements,
    SeedGroupSelectionError,
)
from pyrit.models.scenario_readiness import (
    ScenarioConfigurationError,
    ScenarioConfigurationIssue,
    ScenarioReadiness,
    ScenarioRoleBinding,
)
from pyrit.prompt_target import (
    PromptTarget,
    TargetRequirements,
)
from pyrit.registry import ScorerRegistry
from pyrit.registry.resolution import resolve_declared_params, resolve_reference_value
from pyrit.scenario.core._technique_resolution import TechniqueResolutionError, merge_technique_factories
from pyrit.scenario.core.atomic_attack import AtomicAttack
from pyrit.scenario.core.dataset_compatibility import (
    AttackSeedGroupChecker,
    PopulationCoverage,
    ResolvedTechnique,
    SeedGroupIssueReport,
    assess_candidate_profiles,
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
from pyrit.scenario.core.dataset_sampling import sample_checked_selection, sample_with_coverage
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
    validate_default_adversarial_target,
)
from pyrit.scenario.core.scenario_technique import ScenarioTechnique
from pyrit.scenario.core.seed_group_draw import AttackSeedGroupDrawer
from pyrit.scenario.core.technique_requirements import (
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
    describe_target_incompatibility,
)
from pyrit.score import (
    CompatibleScorers,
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
    from pyrit.scenario.core.scenario_runner import ScenarioRunner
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

    ``usable`` keeps every dataset's key, without the groups that no selected technique or the
    baseline can use. ``selection`` samples it with the configuration's limits.
    """

    selection: "_ResolvedAttackGroups"
    coverage: PopulationCoverage
    usable: dict[str, list[AttackSeedGroup]]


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
                seed groups that ``get_default_seed_groups`` or the run's ``seed_groups`` ask for.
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
                neither overrides ``get_default_seed_groups`` nor passes ``default_dataset_config``.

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
        overridden = type(self).get_default_seed_groups is not Scenario.get_default_seed_groups
        if default_dataset_config is None and not overridden:  # type: ignore[ty:redundant-condition-strict]
            raise TypeError(f"{type(self).__name__} must override get_default_seed_groups().")
        self._default_dataset_config: DatasetAttackConfiguration | None = default_dataset_config
        self._uses_default_adversarial_target = uses_default_adversarial_target
        self._supplied_adversarial_target = adversarial_target

        # These will be set in initialize_async
        self._objective_target: PromptTarget | None = None
        self._objective_target_identifier: ComponentIdentifier | None = None
        self._memory_labels: dict[str, str] = {}
        self._max_concurrency: int | None = None
        self._max_retries: int = 0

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
        self._trials_per_objective = type(self).TRIALS_PER_OBJECTIVE
        # Deprecated with initialize_async and run_async.
        self._scenario_result_id_to_resume = scenario_result_id
        self._runner: ScenarioRunner | None = None
        # Set by the runner, for a list of seed groups that is empty because the saved run has its own.
        self._is_resume = False

        # Store prepared techniques for use in _build_atomic_attacks_async
        self._scenario_techniques: list[ScenarioTechnique] = []

        # Maps concrete technique name → extra request converters to append for that technique.
        self._technique_converters: dict[str, list[Converter]] = {}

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
        - **Remove:** ``return [p for p in super().supported_parameters() if p.name != "seed_groups"]``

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
                name="seed_groups",
                description=(
                    "A SeedGroupQuery to draw seed groups from, or a list of AttackSeedGroup that all run. "
                    "Defaults to the scenario's get_default_seed_groups()."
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
                    f"'{replaced}' was replaced by 'seed_groups'. Pass a query, such as seed_groups="
                    "SeedGroupQuery(dataset_names=['airt_hate'], harm_categories=['hate'], max_seed_groups=20), "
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

        An exact list is passed as ``seed_groups``, so a scenario that doesn't take them can't run it.

        Returns:
            str | None: The scenario's reason, or None when it runs exact lists.
        """
        if cls.EXACT_SELECTION_UNSUPPORTED_REASON is not None:
            return cls.EXACT_SELECTION_UNSUPPORTED_REASON
        if not any(parameter.name == "seed_groups" for parameter in cls.supported_parameters()):
            return f"{cls.__name__} doesn't take seed groups."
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
        params = self.get_resolved_params()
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
        self._dataset_config = self._apply_requested_seed_groups(params.get("seed_groups"), options=options)
        self._load_required_data_like_dataset_config()
        self._validate_runtime_configuration()
        if require_minimum_selection:
            self._require_minimum_dataset_selection(options=options)

    def _apply_requested_seed_groups(
        self, seed_groups: Any, *, options: ScenarioDatasetOptions
    ) -> DatasetAttackConfiguration:
        """
        Apply the run's ``seed_groups`` to the scenario's default.

        Args:
            seed_groups (Any): The ``seed_groups`` parameter: a query, a list of seed groups, or None for the default.
            options (ScenarioDatasetOptions): What the scenario lets a run choose.

        Returns:
            DatasetAttackConfiguration: What the run uses.

        Raises:
            DatasetConstraintError: If the scenario doesn't support what the query sets.
            SeedGroupSelectionError: If the scenario can't run a list of seed groups.
            ValueError: If ``seed_groups`` is something else, or an empty list.
        """
        default = self._dataset_config
        if seed_groups is None:
            return default
        if isinstance(seed_groups, SeedGroupQuery):
            if self._required_data is not None:
                seed_groups = self._required_data.remove_required_datasets_from_query(
                    seed_groups, population_names=default.dataset_names
                )
            return apply_seed_group_query(config=default, query=seed_groups, options=options)
        if not isinstance(seed_groups, (list, tuple)) or not all(
            isinstance(group, AttackSeedGroup) for group in seed_groups
        ):
            raise ValueError("seed_groups must be a SeedGroupQuery or a list of AttackSeedGroup.")
        # A resumed run sends the seed groups saved with it, so its list is empty.
        if not seed_groups and not self._is_resume:
            raise ValueError("seed_groups needs at least one seed group.")
        unsupported_reason = self.get_exact_selection_unsupported_reason()
        if unsupported_reason is not None:
            raise SeedGroupSelectionError(code="unsupported", detail=unsupported_reason)
        return DatasetAttackConfiguration(seed_groups=list(seed_groups), max_per_dataset="all")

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
        seed_groups = self.get_default_seed_groups()
        if not isinstance(seed_groups, SeedGroupQuery):
            return DatasetAttackConfiguration(seed_groups=list(seed_groups), max_per_dataset="all")
        filters = {"harm_categories": seed_groups.harm_categories, "data_types": seed_groups.data_types}
        return DatasetAttackConfiguration(
            sources=[DatasetSource(name=name) for name in seed_groups.dataset_names or []],
            max_per_dataset="all",
            max_total=seed_groups.max_seed_groups,
            filters={key: list(values) for key, values in filters.items() if values},
        )

    def get_default_seed_groups(self) -> SeedGroupQuery | list[AttackSeedGroup]:
        """
        Return what a run uses when it doesn't pass ``seed_groups``, or for what its query leaves out.

        Every scenario overrides this, unless it passes ``default_dataset_config``. It may read ``self.params``.
        A query without datasets means the user has to choose one.

        Returns:
            SeedGroupQuery | list[AttackSeedGroup]: The default query, or seed groups the scenario builds itself.

        Raises:
            NotImplementedError: If the scenario doesn't override it.
        """
        raise NotImplementedError(f"{type(self).__name__} doesn't define its default seed groups.")

    def get_required_data(self) -> ScenarioRequiredData | None:
        """
        Return the datasets this scenario reads in full to build its attacks, if any.

        Every row that remains after filtering is read, without sampling or a maximum. ``seed_groups``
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
        baseline skips or adapts, is reported by its position, not rejected.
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
        checker = await asyncio.to_thread(self._create_seed_group_checker, list(population))
        return await asyncio.to_thread(checker.get_issues, passed=passed, seed_groups_by_dataset=population)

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

        A scenario that takes no ``seed_groups`` reports it as configuration instead.

        Returns:
            ScenarioConfigurationIssue: The issue.
        """
        takes_datasets = any(parameter.name == "seed_groups" for parameter in self.supported_parameters())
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

    def _configuration_mismatch_message(self, scenario_result_id: uuid.UUID) -> str:
        """
        Build the error for a resume whose configuration differs from the stored run.

        Returns:
            str: The message, ending with the two ways to recover.
        """
        return (
            f"Scenario result id '{scenario_result_id}' does not match the current "
            f"'{type(self).__name__}' configuration (a different scenario, or its version, "
            f"techniques, datasets, parameters, or objective target / scorer changed). "
            f"Drop scenario_result_id to start a new scenario, or pass matching configuration to resume."
        )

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
            raise ValueError(self._configuration_mismatch_message(stored_result.id))

        logger.info(
            f"Resuming scenario '{self._name}' from existing result "
            f"(ID: {stored_result.id}, state: {stored_result.scenario_run_state})"
        )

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
        await asyncio.to_thread(self._validate_seed_group_requirements, population)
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
        ``default_dataset_config`` reads its whole selection instead, checks it as ``_check_seed_group_selection``
        describes, leaves out groups no selected technique or the baseline can use, and samples the rest.

        Override it to build seed groups from what this returns, or from other data. Readiness calls it too
        (``_resolve_run_population_async``), so an override only reads: it never changes the instance, fetches,
        or writes. Set the attacks' state up in ``_prepare_run_state_async``. An override that samples a whole
        selection its own way reads it with ``_read_checked_selection_async(warn_exclusions=apply_sampling)`` and
        samples the result's ``usable`` groups.

        Args:
            apply_sampling (bool): When True (default), sample a ``default_dataset_config`` selection to its limits.
                A draw samples either way. Resume rebuilds the population from the seed groups stored with the run
                and doesn't call this.

        Returns:
            dict[str, list[AttackSeedGroup]]: Seed groups keyed by dataset name.
        """
        # A default_dataset_config may hold inline seed groups too, with limits to sample them to.
        runs_list = self._draws_seed_groups or isinstance(self.params.get("seed_groups"), (list, tuple))
        if runs_list and self._dataset_config.source_kind is DatasetSourceKind.INLINE:
            return await self._get_passed_seed_groups_async()
        if self._draws_seed_groups:
            return await self._draw_seed_groups_async()
        checked = await self._read_checked_selection_async(warn_exclusions=apply_sampling)
        if not apply_sampling:
            return checked.usable
        return await asyncio.to_thread(sample_checked_selection, checked.selection, coverage=checked.coverage)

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
            name: sum(id(group) not in checked.coverage.usable_ids for group in groups)
            for name, groups in checked.selection.select(apply_sampling=False).items()
        }
        if any(unused.values()):
            reasons = " ".join(line for lines in checked.coverage.exclusion_reasons.values() for line in lines)
            raise IncompatibleTechniqueError(
                f"{sum(unused.values())} of the seed groups in the list can't run: no selected technique or the "
                f"baseline can use them. Remove them, or select other techniques. {reasons}"
            )
        return checked.usable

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
            max_seed_groups=config.max_total,
        )
        checker = await asyncio.to_thread(self._create_seed_group_checker, config.dataset_names)
        drawer = AttackSeedGroupDrawer(
            query=query,
            techniques=checker.runnable_techniques,
            required_types=self._get_required_seed_group_types(),
            get_seed_group_type=lambda name, group: self._get_seed_group_type(dataset_name=name, group=group),
            check_seed_groups=checker.check_drawn_seed_groups,
        )
        draw = await drawer.draw_async(memory=self._memory)
        self._seed_group_draw_report = draw.report
        if not draw.report.kept_count:
            raise DatasetConstraintError(draw.report.nothing_kept_message)
        report = draw.report
        unused_techniques = report.techniques_without_compatible_seed_groups or report.techniques_left_out_by_maximum
        logger.log(logging.WARNING if report.reached_check_limit or unused_techniques else logging.INFO, report.text)
        # The draw checked each seed group. That leaves the selection as a whole, and why no technique can run.
        await asyncio.to_thread(self._validate_whole_selection, draw.seed_groups_by_dataset)
        if not draw.any_technique_can_run:
            await asyncio.to_thread(checker.check_selection, draw.seed_groups_by_dataset)
        return draw.seed_groups_by_dataset

    async def _read_checked_selection_async(self, *, warn_exclusions: bool) -> _CheckedSelection:
        """
        Read the whole selection and check it, as ``_check_seed_group_selection`` describes, before sampling.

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
        coverage = await asyncio.to_thread(self._check_seed_group_selection, population)
        if warn_exclusions:
            for name, groups in population.items():
                excluded = sum(id(group) not in coverage.usable_ids for group in groups)
                if excluded:
                    logger.warning(
                        "Dataset '%s': excluding %d group(s) that no selected technique or baseline can use "
                        "before sampling. %s",
                        name,
                        excluded,
                        " ".join(coverage.exclusion_reasons.get(name, [])),
                    )
        return _CheckedSelection(selection=selection, coverage=coverage, usable=coverage.keep_usable(population))

    def _check_seed_group_selection(self, population: dict[str, list[AttackSeedGroup]]) -> PopulationCoverage:
        """
        Validate a selected population, then find the groups each technique and the baseline can use.

        Launch and readiness both use this one sequence. ``run_async`` still fails before sending anything if a run
        whose techniques can't be resolved here builds no attacks.

        Returns:
            PopulationCoverage: The usable groups.
        """
        self._validate_seed_group_requirements(population)
        self._validate_whole_selection(population)
        return self._create_seed_group_checker(list(population)).check_selection(population)

    def _validate_seed_group_requirements(self, population: dict[str, list[AttackSeedGroup]]) -> None:
        if self._has_seed_group_requirements():
            validate_scenario_groups(population=population, requirements=self.get_requirements().seed_group)

    def _create_seed_group_checker(self, dataset_names: Sequence[str]) -> AttackSeedGroupChecker:
        """
        Work out what decides which seed groups this run can use: its techniques, target, scorers and policy.

        Resolving a technique can read files, so async callers must run it through ``asyncio.to_thread``.

        Args:
            dataset_names (Sequence[str]): Every dataset whose seed groups will be checked.

        Returns:
            AttackSeedGroupChecker: The checks, which don't read the scenario again.
        """
        requirements = self.get_requirements()
        factories, unresolved = self._get_assessment_technique_factories()
        return AttackSeedGroupChecker(
            seed_group_requirements=requirements.seed_group,
            techniques=[
                self._resolve_technique(name=name, factory=factory, dataset_names=dataset_names)
                for name, factory in factories.items()
            ],
            unresolved_techniques=unresolved,
            baseline_seed_group_requirements=requirements.baseline_seed_group if self._include_baseline else None,
            baseline_needs_technique=self._baseline_needs_technique(),
            objective_scorers_by_dataset={
                name: self._get_objective_scorers_for_dataset(name) for name in dataset_names
            },
            incompatible_technique_policy=self._incompatible_technique_policy,
        )

    def _resolve_technique(
        self, *, name: str, factory: "AttackTechniqueFactory", dataset_names: Sequence[str]
    ) -> ResolvedTechnique:
        target_errors = self._get_technique_target_errors(factory)
        return ResolvedTechnique(
            name=name,
            seed_group_requirements=factory.requirements.seed_group,
            seed_technique=factory.seed_technique,
            validate_seed_group=(
                None if target_errors else self._get_seed_group_validator(technique_name=name, factory=factory)
            ),
            receives_seed_group=self._get_seed_group_filter(name),
            target_mismatch=(
                describe_target_incompatibility(technique_name=name, errors=target_errors) if target_errors else None
            ),
            scorer_mismatch_by_dataset=self._describe_datasets_without_scorer(factory, dataset_names=dataset_names),
        )

    def _describe_datasets_without_scorer(
        self, factory: "AttackTechniqueFactory", *, dataset_names: Sequence[str]
    ) -> dict[str, str]:
        """
        Say why no objective scorer can judge a technique, for each dataset where none can, from requirements alone.

        Args:
            factory (AttackTechniqueFactory): The selected technique's factory.
            dataset_names (Sequence[str]): The datasets to check.

        Returns:
            dict[str, str]: The reasons by dataset name.
        """
        errors = factory.check_objective_scorer()
        if errors:
            return dict.fromkeys(dataset_names, " ".join(errors))
        verdicts = self._judge_technique_by_dataset(factory, dataset_names=dataset_names)
        return {name: reason for name, reason in verdicts.items() if reason is not None}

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

    def _validate_whole_selection(  # noqa: B027
        self, population: dict[str, list[AttackSeedGroup]]
    ) -> None:
        """
        Check a selection as a whole, for problems no single group has on its own.

        Readiness and a new run's launch run it on the full selection, before sampling. A resumed run doesn't,
        and the marks on each group don't include it.
        """

    def _get_seed_group_filter(self, technique_name: str) -> Callable[[AttackSeedGroup], bool] | None:
        """
        Return which seed groups the scenario gives a technique, if it doesn't give it every one.

        A technique never skips a seed group it isn't given. A seed group's answer must not depend on the others, so
        a rule about the whole selection goes in ``_validate_whole_selection``.

        Args:
            technique_name (str): The selected technique.

        Returns:
            Callable[[AttackSeedGroup], bool] | None: Whether the technique gets a seed group. None by default.
        """
        return None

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

    def _baseline_needs_technique(self) -> bool:
        """
        Say whether the baseline sends only groups that a selected technique also runs.

        With a scorer pool, the matrix builder judges each baseline with the scorers the techniques selected,
        so it leaves out groups that no technique runs. Override this when the baseline is built another way.

        Returns:
            bool: True when the objective scorer is a pool.
        """
        return self._objective_scorer_pool is not None

    # ----- Deprecated in favor of ScenarioRunner, removed in 1.5.0 -----

    async def initialize_async(self) -> None:
        """Prepare this scenario's run. Use ``ScenarioRunner(scenario).prepare_async()``."""
        await self._get_runner().prepare_async()

    async def run_async(self) -> ScenarioResult:
        """
        Run this scenario after ``initialize_async``. Use ``ScenarioRunner(scenario).run_async()``.

        Returns:
            ScenarioResult: The saved run with every attack result.
        """
        return await self._get_runner().run_prepared_async()

    def _get_runner(self) -> "ScenarioRunner":
        if self._runner is None:
            from pyrit.scenario.core.scenario_runner import ScenarioRunner

            self._runner = ScenarioRunner(self, scenario_result_id=self._scenario_result_id_to_resume)
        return self._runner

    # ----- What the runner asks of a scenario -----

    def get_resolved_params(self) -> dict[str, Any]:
        """Return the run's parameters, with defaults filled in."""
        if not self._params_resolved:
            self.set_params_from_args(args=self.params)
        return self.params

    def _get_run_metadata(self, *, atomic_attacks: Sequence[AtomicAttack]) -> dict[str, Any]:
        """
        Return what the scenario itself chose while building, to save with a new run.

        A resumed run gets it back in ``context.stored_metadata``.

        Args:
            atomic_attacks (Sequence[AtomicAttack]): The run's attacks.

        Returns:
            dict[str, Any]: The metadata. Empty by default.
        """
        return {}

    def _build_scenario_context(
        self,
        *,
        seed_groups_by_dataset: dict[str, list[AttackSeedGroup]],
        stored_run_plan: ScenarioRunPlan | None = None,
        stored_metadata: Mapping[str, Any] | None = None,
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
            stored_metadata (Mapping[str, Any] | None): What the scenario saved with the run, on resume.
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
            stored_metadata=stored_metadata or {},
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
