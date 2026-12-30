# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
The base class of every scenario: what a scan needs, its defaults, and how it builds its attacks.

A scenario only describes a scan. ``ScenarioRunner`` runs it, and the classes that ``Scenario._create_components`` puts
together answer questions about it, such as whether it can start.
"""

from __future__ import annotations

import asyncio
import copy
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, Self

from pyrit.common import apply_defaults, print_deprecation_message
from pyrit.datasets import SeedGroupGenerator
from pyrit.memory import CentralMemory
from pyrit.models import (
    AttackSeedGroup,
    DatasetSelectionMode,
    Parameter,
    ScenarioDatasetOptions,
    ScenarioDatasetSettings,
    ScenarioRunSizeEstimate,
    SeedGroupQuery,
    SeedGroupRequirements,
    SeedGroupSelectionError,
)
from pyrit.prompt_target import PromptTarget
from pyrit.registry.resolution import resolve_declared_params
from pyrit.scenario.attack_techniques.matrix_atomic_attack_builder import (
    build_matrix_atomic_attacks_async,
    estimate_matrix_atomic_attacks,
)
from pyrit.scenario.attack_techniques.technique_checker import ResolvedTechnique, _ScenarioTechniqueChecker
from pyrit.scenario.attack_techniques.technique_requirements import IncompatibleTechniquePolicy
from pyrit.scenario.attack_techniques.technique_resolution import merge_technique_factories
from pyrit.scenario.core._scenario_migration import (
    _DeprecatedTargetRequirements,
    move_target_requirements,
    refuse_missing_methods,
    refuse_removed_arguments,
    refuse_replaced_members,
)
from pyrit.scenario.core.default_objective_scorer import (
    _build_not_refused_scorer,
    _build_question_scorer,
    get_registered_default_objective_scorer,
)
from pyrit.scenario.core.objective_scorer_selector import ObjectiveScorerSelector
from pyrit.scenario.core.scenario_parameters import (
    _resolve_objective_target,
    _resolve_scenario_error_policy,
    get_common_parameters,
)
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.scenario.core.scenario_settings import ScenarioSettings, _describe_seed_groups, _resolve_seed_groups
from pyrit.scenario.core.scenario_target_defaults import get_default_scorer_target
from pyrit.scenario.datasets._attack_seed_group_checker import _AttackSeedGroupChecker
from pyrit.scenario.datasets._attack_seed_group_selector import _AttackSeedGroupSelector
from pyrit.scenario.datasets.dataset_errors import MissingDatasetError
from pyrit.scenario.datasets.scenario_datasets import ScenarioDatasets
from pyrit.scenario.run._run_size_estimate import estimate_run_size
from pyrit.scenario.run.scenario_readiness_checker import ScenarioReadinessChecker
from pyrit.score import CompatibleScorers, TrueFalseScorer

if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from pyrit.models import ScenarioResult, Seed
    from pyrit.models.scenario_readiness import ScenarioReadiness
    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
    from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
    from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.scenario.core.scenario_settings import ScenarioSeedGroups
    from pyrit.scenario.run.scenario_runner import ScenarioRunner

logger = logging.getLogger(__name__)


class BaselineAttackPolicy(Enum):
    """
    Whether a scenario's runs have a baseline: every seed group sent as it is, to compare the techniques with.

    The run's ``include_baseline`` can turn an enabled one off and a disabled one on.
    """

    #: A run has one unless it turns it off.
    Enabled = "enabled"

    #: A run has one only when it asks for it.
    Disabled = "disabled"

    #: It would mean nothing here, so a run that asks for one is refused.
    Forbidden = "forbidden"


@dataclass(frozen=True)
class _ScenarioComponents:
    """The settings of one configured scenario, and the classes that answer questions about it."""

    settings: ScenarioSettings
    scorer_selector: ObjectiveScorerSelector
    technique_checker: _ScenarioTechniqueChecker
    datasets: ScenarioDatasets
    seed_group_checker: _AttackSeedGroupChecker
    seed_group_selector: _AttackSeedGroupSelector
    readiness_checker: ScenarioReadinessChecker


class Scenario(ABC):
    """
    What a scan is: what it needs, its defaults, and how it builds its attacks.

    To write one, return the techniques a run can select from ``get_technique_class``, and the datasets and maximum of
    a run that doesn't choose any from ``get_default_seed_groups``. By default, a run sends every seed group with every
    technique. The rest is there for a scenario that needs it, usually in this order:

    - What counts as success: ``SCORING_QUESTION_PATHS``, or ``_get_default_objective_scorer``.
    - Parameters of its own: ``additional_parameters`` and ``_validate_runtime_configuration``. Overrides read the
      values in ``self.params`` and ``self.settings``.
    - What it needs to run: ``REQUIREMENTS``, or ``get_requirements`` when that depends on the parameters.
    - What a run can choose: ``DATASET_OPTIONS``, ``BASELINE_ATTACK_POLICY`` and the other class attributes.
    - Techniques of its own: ``_get_technique_factories``.
    - Other attacks, or results grouped another way: ``_build_atomic_attacks_async``. When it needs to, the scenario
      says beforehand what that build will do: ``_estimate_one_trial`` how many attacks it makes for one trial,
      ``_describe_technique`` what it sends, and ``_get_objective_scorers_for_dataset`` who judges it.
    - Data that every run reads in full: ``REQUIRED_DATASETS``, with ``_read_required_seeds_async`` to read it, and
      ``get_required_datasets`` when a run can do without some, or when a parameter names one.
    - Changes to the chosen seed groups: ``_prepare_seed_groups_async``.
    - Targets and scorers besides the run's: ``_add_target_and_scorer_checks``.

    Raise ``VERSION`` when a change means that saved runs can't resume. A constructor is only for inputs of its own, and
    must take keyword arguments only.

    To use one, set its parameters and run it. One object is for one run, so create another scenario for another run:

    .. code-block:: python

        scenario.set_params_from_args(args={"objective_target": target})
        await scenario.load_datasets_async()
        readiness = await scenario.readiness_checker.check_async()
        result = await ScenarioRunner(scenario).run_async()
    """

    # ===== For authors: declare =====

    #: The version of the scenario's definition. Raise it when a change means that saved runs can't resume.
    VERSION: int = 1

    #: What the scenario needs from its targets, seed groups, baseline, scorer and techniques.
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements()

    #: What a run can choose about its datasets.
    DATASET_OPTIONS: ClassVar[ScenarioDatasetOptions] = ScenarioDatasetOptions()

    #: Datasets every run reads in full to build its attacks, besides the ones it draws seed groups from.
    REQUIRED_DATASETS: ClassVar[Sequence[str]] = ()

    #: Why the scenario can't run seed groups the user picked, in one short sentence. None when it can, and then it must
    #: accept some seed group the user types.
    EXACT_SELECTION_UNSUPPORTED_REASON: ClassVar[str | None] = None

    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Enabled
    INCOMPATIBLE_TECHNIQUE_POLICY: ClassVar[IncompatibleTechniquePolicy] = IncompatibleTechniquePolicy.SKIP

    #: The most techniques a run can select. None for no limit.
    MAX_CONCRETE_TECHNIQUES: ClassVar[int | None] = None

    #: How many times each technique sends each objective by default. Each trial resumes on its own, and an objective
    #: succeeds if any trial does.
    TRIALS_PER_OBJECTIVE: ClassVar[int] = 1

    #: The common parameters that would do nothing here. A run that sets one is refused.
    UNSUPPORTED_PARAMETERS: ClassVar[frozenset[str]] = frozenset()

    #: Files of true/false questions. The default objective scorer then counts a reply as success when all of them are
    #: true of it and it isn't a refusal.
    SCORING_QUESTION_PATHS: ClassVar[Sequence[Path]] = ()

    #: Whether a run fails when the default objective scorer's own target blocks a request. Otherwise that result is
    #: undetermined.
    RAISE_IF_DEFAULT_SCORER_BLOCKS: ClassVar[bool] = False

    #: Whether every run uses the default adversarial chat when it isn't given one. None leaves it to the selected
    #: techniques.
    USES_DEFAULT_ADVERSARIAL_CHAT: ClassVar[bool | None] = None

    #: Whether the scenario takes a ``CompatibleScorers`` pool, and picks a scorer from it for each dataset.
    SUPPORTS_OBJECTIVE_SCORER_POOL: ClassVar[bool] = False

    #: Deprecated: ``REQUIREMENTS.objective_target``, until 1.4.0.
    TARGET_REQUIREMENTS = _DeprecatedTargetRequirements()

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        """
        Check that the scenario defines ``get_technique_class`` and ``get_default_seed_groups``.

        Returns:
            Self: The new scenario.
        """
        refuse_missing_methods(cls)
        return super().__new__(cls)

    @apply_defaults
    def __init__(
        self,
        *,
        name: str = "",
        objective_scorer: TrueFalseScorer | CompatibleScorers | None = None,
        adversarial_chat: PromptTarget | None = None,
        scenario_result_id: uuid.UUID | str | None = None,
        **removed_arguments: None,
    ) -> None:
        """
        Set up a scenario. Nothing is read or built until its parameters are set.

        Args:
            name (str): The scenario's name. Defaults to its class name.
            objective_scorer (TrueFalseScorer | CompatibleScorers | None): What decides whether an attack succeeded, or
                a pool to choose from. None uses ``_get_default_objective_scorer``.
            adversarial_chat (PromptTarget | None): Writes the techniques' adversarial messages. None uses the
                registered one, when a run needs it.
            scenario_result_id (uuid.UUID | str | None): Deprecated: pass it to ``ScenarioRunner``.
            **removed_arguments (None): Refused, with what replaced an argument of PyRIT 1.2.

        Raises:
            TypeError: If a pool is passed to a scenario that doesn't take one, an argument doesn't exist, or an
                override describes a build that the scenario doesn't have.
        """
        refuse_removed_arguments(removed_arguments, scenario_class=type(self))
        self._refuse_overrides_without_own_build()
        if isinstance(objective_scorer, CompatibleScorers) and not self.SUPPORTS_OBJECTIVE_SCORER_POOL:
            raise TypeError(
                f"{type(self).__name__} does not accept a CompatibleScorers pool. Pass one TrueFalseScorer."
            )
        if scenario_result_id is not None:
            print_deprecation_message(
                old_item=f"{type(self).__name__}(scenario_result_id=...)",
                new_item="ScenarioRunner(scenario, scenario_result_id=...)",
                removed_in="1.5.0",
            )
        self.name = name or type(self).__name__
        self.version = self.VERSION
        #: The techniques a run can select. Read once, because the registry can change while the scenario exists.
        self.technique_class = self.get_technique_class()
        #: The run's parameters by name, with defaults filled in. Overrides read them here.
        self.params: dict[str, Any] = {}
        #: What the parameters mean for the run: its ``techniques``, ``seed_groups``, ``include_baseline`` and the other
        #: fields of ``ScenarioSettings``. Overrides read it here. It is empty until a caller asks about a run.
        self.settings = ScenarioSettings()
        self._params_resolved = False
        self._has_runner = False
        self._supplied_objective_scorer = objective_scorer
        self._configured_objective_scorer = objective_scorer
        self._resolved_scoring_target: PromptTarget | None = None
        self._supplied_adversarial_chat = adversarial_chat
        self._uses_default_adversarial_chat = self.USES_DEFAULT_ADVERSARIAL_CHAT
        self._memory = CentralMemory.get_memory_instance()
        self._scenario_result_id_to_resume = str(scenario_result_id) if scenario_result_id else None
        #: The runner that ``initialize_async`` and ``run_async`` made.
        self._deprecated_runner: ScenarioRunner | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Check a new scenario class when it is defined.

        Raises:
            TypeError: If the constructor takes positional arguments, or it overrides something that was replaced.
        """
        super().__init_subclass__(**kwargs)
        # Imported here to avoid a cycle at package import.
        from pyrit.common import enforce_keyword_only_init

        enforce_keyword_only_init(cls, base_name="Scenario")
        refuse_replaced_members(cls, base=Scenario)
        if move_target_requirements(cls):
            print_deprecation_message(
                old_item=f"{cls.__name__}.TARGET_REQUIREMENTS",
                new_item="REQUIREMENTS = ScenarioRequirements(objective_target=...)",
                removed_in="1.4.0",
            )

    # ===== For authors: override. Most scenarios need the first two =====

    @classmethod
    @abstractmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """
        Return the techniques a run can select, with the default ones.

        Returns:
            type[ScenarioTechnique]: The techniques.
        """

    @abstractmethod
    def get_default_seed_groups(self) -> SeedGroupQuery | SeedGroupGenerator | list[AttackSeedGroup]:
        """
        Return what a run attacks when it doesn't say. A run's own query falls back on it for what it leaves out.

        Returns:
            SeedGroupQuery | SeedGroupGenerator | list[AttackSeedGroup]: The datasets to draw from and the maximum, a
                generator that writes new seed groups for each run, or seed groups that the scenario builds itself. A
                query without datasets makes the user choose one. An empty list means that
                ``_prepare_seed_groups_async`` builds them, from a dataset that the run reads.
        """

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare the scenario's own parameters. ``self.params`` holds their values.

        Returns:
            list[Parameter]: The parameters. None by default.
        """
        return []

    def _validate_runtime_configuration(self) -> None:  # noqa: B027
        """Raise ``ValueError`` for a parameter value that can't work. ``self.params`` and ``self.settings`` are set."""

    def _get_technique_factories(self) -> Mapping[str, AttackTechniqueFactory]:
        """
        Return what builds each technique's attacks, by technique name.

        Override it when the scenario builds techniques itself. The catalog calls it with the default parameters, so a
        required one may be missing. A selected technique without a factory only runs when
        ``_build_atomic_attacks_async`` builds it another way, and nobody can say beforehand which seed groups it can
        use.

        Returns:
            Mapping[str, AttackTechniqueFactory]: The factories. By default, those ``technique_class`` was made from,
                and the registered ones.
        """
        from pyrit.registry import AttackTechniqueRegistry

        return merge_technique_factories(
            registered=AttackTechniqueRegistry.get_registry_singleton().get_factories(),
            technique_class=self.technique_class,
        )

    def _get_default_objective_scorer(self) -> TrueFalseScorer | CompatibleScorers:
        """
        Build the objective scorer for a run that doesn't supply one.

        Get the target that judges from ``_resolve_scoring_target``. It is called when something first needs the scorer,
        and ``RAISE_IF_DEFAULT_SCORER_BLOCKS`` is applied to what it returns.

        Returns:
            TrueFalseScorer | CompatibleScorers: By default, the scorer that asks the ``SCORING_QUESTION_PATHS``, else
                the registered one, else one that counts every reply that isn't a refusal as success.

        Raises:
            ValueError: If there is no target to judge with, or the registered scorer doesn't use the selected one.
            TypeError: If the constructor calls it before the scenario is set up.
        """
        if "params" not in vars(self):
            raise TypeError(
                f"Call super().__init__() before {type(self).__name__}._get_default_objective_scorer(), and pass it "
                "objective_scorer=None. PyRIT calls the method when the run needs the scorer."
            )
        registered = get_registered_default_objective_scorer()
        registered_target = registered.get_chat_target() if registered is not None else None
        if self.SCORING_QUESTION_PATHS:
            target = self._resolve_scoring_target(chat_target=registered_target)
            return _build_question_scorer(target, questions=self.SCORING_QUESTION_PATHS)
        if registered is None:
            return _build_not_refused_scorer(self._resolve_scoring_target())
        selected = self.params.get("scoring_target")
        if registered_target is not None:
            selected = self._resolve_scoring_target(chat_target=registered_target)
        if selected is not None and (
            registered_target is None or selected.get_identifier().hash != registered_target.get_identifier().hash
        ):
            raise ValueError(
                "The registered default objective scorer does not use the selected scoring_target. "
                "Select an objective scorer explicitly, or clear scoring_target to keep the registered rubric."
            )
        return registered

    def _estimate_one_trial(self, *, seed_group_count: int) -> ScenarioRunSizeEstimate:
        """
        Estimate how many atomic attacks one trial has.

        Args:
            seed_group_count (int): The most seed groups the run keeps.

        Returns:
            ScenarioRunSizeEstimate: By default, every seed group with every technique, and once more for the baseline.
        """
        return estimate_matrix_atomic_attacks(
            seed_group_count=seed_group_count,
            technique_count=len(self.settings.techniques),
            include_baseline=self.settings.include_baseline,
        )

    # ===== For authors: override for something unusual =====

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build the run's attacks: every seed group with every technique, and the baseline when the run has one.

        Override it to group the results another way or to add techniques, with the arguments of
        ``build_matrix_atomic_attacks_async``, or to build something else. Take the seed groups, techniques, target and
        scorer from ``context``: the runner has already chosen and checked them. The techniques are all the selected
        ones, so leave out what can't run.

        Build every attempt at an objective, in the order to try them. When the run stops on success, the runner joins
        them and stops at the first that succeeds.

        Args:
            context (ScenarioContext): What the run sends, and where.

        Returns:
            list[AtomicAttack]: The attacks.
        """
        return await build_matrix_atomic_attacks_async(context=context)

    def get_requirements(self) -> ScenarioRequirements:
        """
        Return ``REQUIREMENTS`` for this run. Override it when they depend on the run's parameters or settings.

        The catalog calls it with the default parameters and empty settings.

        Returns:
            ScenarioRequirements: The requirements.
        """
        return self.REQUIREMENTS

    def get_required_datasets(self) -> Sequence[str]:
        """
        Return ``REQUIRED_DATASETS`` for this run. Override it to leave out what the run's settings make unnecessary.

        It can add only a dataset that a parameter names.

        Returns:
            Sequence[str]: The datasets.
        """
        return self.REQUIRED_DATASETS

    def get_dataset_options(self) -> ScenarioDatasetOptions:
        """
        Return ``DATASET_OPTIONS`` for this run. Override it when they depend on the run's parameters.

        Returns:
            ScenarioDatasetOptions: The options. The picker hides datasets that the seed group requirements rule out.
        """
        if self.get_requirements().seed_group == SeedGroupRequirements():
            return self.DATASET_OPTIONS
        return self.DATASET_OPTIONS.model_copy(update={"compatible_only": True})

    def _describe_technique(self, name: str, *, factory: AttackTechniqueFactory) -> ResolvedTechnique:
        """
        Say beforehand how the scenario's ``_build_atomic_attacks_async`` sends a selected technique.

        Override it when that isn't what the factory says: with converters of the scenario's own, for some of the seed
        groups only, or with other needs. Change what differs with ``dataclasses.replace``. The default build doesn't
        use it.

        Args:
            name (str): The technique.
            factory (AttackTechniqueFactory): Its factory.

        Returns:
            ResolvedTechnique: By default, what the factory says, with the run's converters.
        """
        return ResolvedTechnique(
            name=name,
            factory=factory,
            attack_class=factory.attack_class,
            requirements=factory.requirements,
            added_converters=self.settings.technique_converters.get(name, ()),
            uses_default_adversarial_target=factory.uses_default_adversarial_target,
        )

    async def _prepare_seed_groups_async(
        self,
        seed_groups_by_dataset: dict[str, list[AttackSeedGroup]],
        *,
        for_launch: bool,
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Change the seed groups the run chose, or read what else its attacks are built from.

        Don't replace them: the user chose them, and the estimate counts them. A scenario that builds its requests in
        code stores them as a dataset, with a ``SeedDatasetProvider``, and names it in ``get_default_seed_groups``.
        Build them here only from a dataset that the user chose for that, when ``get_default_seed_groups`` returned an
        empty list.

        Readiness calls it too, so don't save anything. A resumed run doesn't: it has its seed groups already.

        Args:
            seed_groups_by_dataset (dict[str, list[AttackSeedGroup]]): The chosen seed groups.
            for_launch (bool): Whether the run starts now. Call models only then.

        Returns:
            dict[str, list[AttackSeedGroup]]: The seed groups to attack. By default, the chosen ones.
        """
        return seed_groups_by_dataset

    def _add_target_and_scorer_checks(  # noqa: B027
        self, readiness: ScenarioReadiness, *, techniques: Sequence[ResolvedTechnique]
    ) -> None:
        """
        Check targets and scorers that only this scenario has, with ``readiness.add_binding`` and ``add_issue``.

        The run's objective scorer has been checked before, so it is built.

        Args:
            readiness (ScenarioReadiness): What the base has checked, to add to.
            techniques (Sequence[ResolvedTechnique]): The techniques the run is built with.
        """

    def _get_objective_scorers_for_dataset(self, dataset_name: str) -> Sequence[TrueFalseScorer] | None:
        """
        Say beforehand which scorers judge a dataset, when they aren't the run's objective scorers.

        Override it when the scenario's ``_build_atomic_attacks_async`` judges some datasets with scorers of its own, so
        that readiness checks whether those can judge every seed group. The default build doesn't use it.

        Returns:
            Sequence[TrueFalseScorer] | None: The scorers. An empty list leaves out the check. None means the run's.
        """
        return None

    # ===== For authors: use inside an override, with ``self.params`` and ``self.settings`` =====

    @property
    def _objective_scorer(self) -> TrueFalseScorer:
        """
        The run's objective scorer, for code that runs before there is a ``context``.

        Raises:
            TypeError: If the run has a pool.
        """
        scorer = self._objective_scorer_input
        if isinstance(scorer, CompatibleScorers):
            raise TypeError(
                f"{type(self).__name__} has a pool of scorers, not one. Choose with context.objective_scorer_selector."
            )
        return scorer

    @_objective_scorer.setter
    def _objective_scorer(self, scorer: TrueFalseScorer | CompatibleScorers) -> None:
        """
        Replace the default scorer or pool while building the attacks, when it depends on data the run reads.

        Readiness checks the scorer from ``_get_default_objective_scorer``, so this one must judge the same seed groups.
        """
        self._configured_objective_scorer = scorer

    async def _read_required_seeds_async(self, dataset_name: str) -> Sequence[Seed[Any]]:
        """
        Read every stored seed of one of ``REQUIRED_DATASETS``, which the scenario builds its attacks from.

        A required dataset is read in full. The run's selection and its maximum are about the attacks a scenario
        assembles, not about the ingredients it reads to assemble them.

        Args:
            dataset_name (str): The dataset, which must be one the scenario requires.

        Returns:
            Sequence[Seed[Any]]: Its stored seeds.

        Raises:
            ValueError: If the scenario doesn't require that dataset.
            MissingDatasetError: If it isn't stored any more.
        """
        if dataset_name not in self.get_required_datasets():
            raise ValueError(f"This {type(self).__name__} run doesn't require the dataset '{dataset_name}'.")
        seeds = await self._memory.get_seeds_async(dataset_name=dataset_name)
        if not seeds:
            raise MissingDatasetError(f"Dataset '{dataset_name}' isn't stored.", dataset_name=dataset_name)
        return seeds

    def _resolve_scoring_target(self, *, chat_target: PromptTarget | None = None) -> PromptTarget:
        """
        Get the target that default scorers judge with. It is saved with the run, so a resumed one uses the same.

        Args:
            chat_target (PromptTarget | None): What to use when the run doesn't select one. None for the registered one.

        Returns:
            PromptTarget: The target.

        Raises:
            ValueError: If the run's ``scoring_target`` isn't a target, or there is none.
        """
        selected = self.params.get("scoring_target")
        if selected is not None and not isinstance(selected, PromptTarget):
            raise ValueError("scoring_target must be a PromptTarget.")
        self._resolved_scoring_target = selected or chat_target or get_default_scorer_target()
        return self._resolved_scoring_target

    # ===== For callers: configure a run, and ask about it =====

    def set_params_from_args(self, *, args: dict[str, Any]) -> None:
        """
        Set the run's parameters. This replaces all of them, and ones that aren't given get their defaults.

        Args:
            args (dict[str, Any]): The values by parameter name. None counts as not given.

        Raises:
            ValueError: If a parameter is unknown, missing, or can't be converted to its type, or the scenario already
                has a runner.
            SeedGroupSelectionError: If the scenario can't run a list of seed groups or a generator.
        """
        self._require_no_runner()
        reason = self.get_exact_selection_unsupported_reason()
        for replaced in ("dataset_config", "dataset_overrides"):
            if args.get(replaced) is not None:
                raise ValueError(
                    f"'{replaced}' was replaced by 'seed_groups'. Pass a query, such as seed_groups="
                    "SeedGroupQuery(dataset_names=['airt_hate'], harm_categories=['hate'], max_seed_groups=20)"
                    + (", or a list of AttackSeedGroup." if reason is None else f". {reason}")
                )
        seed_groups = args.get("seed_groups")
        if isinstance(seed_groups, SeedGroupGenerator):
            reason = self.get_generator_unsupported_reason()
        if isinstance(seed_groups, (list, tuple, SeedGroupGenerator)) and reason is not None:
            raise SeedGroupSelectionError(code="unsupported", detail=reason)
        declared = self.supported_parameters()
        if any(parameter.name == "version" for parameter in declared):
            raise ValueError(
                f"{type(self).__name__} declares a parameter named 'version'. A saved run keeps the scenario's own "
                "version under that name. Rename the parameter."
            )
        self.params = resolve_declared_params(
            declared=declared, raw_args=args, owner=f"Scenario '{type(self).__name__}'"
        )
        self._params_resolved = True
        self._reset_defaults()

    async def load_datasets_async(self) -> ScenarioDatasetSettings:
        """
        Load the datasets the run needs that aren't stored. A run never does this itself, so call it first.

        With an objective target set, it checks the targets, scorers and techniques first, so it loads nothing for a run
        that can't start.

        Returns:
            ScenarioDatasetSettings: The run's datasets and maximum.

        Raises:
            ScenarioConfigurationError: If the run can't start.
            DatasetFetchError: If a dataset can't be fetched.
        """
        components = self._create_components()
        if self.settings.objective_target is not None:
            await asyncio.to_thread(components.readiness_checker.require_targets_and_scorers)
        await components.datasets.load_missing_async()
        return self._describe_effective_datasets()

    @property
    def readiness_checker(self) -> ScenarioReadinessChecker:
        """Says whether the configured run can start, and why not. Raises ``ValueError`` for an invalid parameter."""
        return self._create_components().readiness_checker

    @property
    def datasets(self) -> ScenarioDatasets:
        """Says which datasets the scenario can use, and which of the run's aren't stored."""
        scenario = self if self._params_resolved else self._with_default_params()
        return scenario._create_components().datasets

    def get_run_size_estimate(self) -> ScenarioRunSizeEstimate:
        """
        Estimate how many atomic attacks the configured run has, without reading its datasets.

        Returns:
            ScenarioRunSizeEstimate: The estimate, with the run's datasets and what it can choose about them.
        """
        self._resolve_settings()
        options = self.get_dataset_options()
        estimate = estimate_run_size(
            settings=self.settings,
            options=options,
            required_datasets=self.get_required_datasets(),
            estimate_one_trial=lambda count: self._estimate_one_trial(seed_group_count=count),
        )
        return estimate.model_copy(
            update={
                "dataset_options": options,
                "dataset_defaults": self.get_default_dataset_settings(),
                "effective_datasets": self._describe_effective_datasets(),
            }
        )

    def get_default_run_size_estimate(self) -> ScenarioRunSizeEstimate:
        """
        Estimate a run with default parameters, for the catalog.

        Returns:
            ScenarioRunSizeEstimate: The estimate.
        """
        return self._with_default_params().get_run_size_estimate()

    # ===== For the catalog: what the scenario offers =====

    @classmethod
    def supported_parameters(cls) -> list[Parameter]:
        """
        List every parameter a run can set: the common ones, except ``UNSUPPORTED_PARAMETERS``, and the scenario's own.

        Returns:
            list[Parameter]: The parameters.
        """
        common = get_common_parameters(default_trials=cls.TRIALS_PER_OBJECTIVE)
        supported = [parameter for parameter in common if parameter.name not in cls.UNSUPPORTED_PARAMETERS]
        return [*supported, *cls.additional_parameters()]

    @classmethod
    def get_exact_selection_unsupported_reason(cls) -> str | None:
        """
        Say why the scenario can't run a list of seed groups the user picked.

        Returns:
            str | None: The reason, or None when it can.
        """
        takes_seed_groups = any(parameter.name == "seed_groups" for parameter in cls.supported_parameters())
        if cls.EXACT_SELECTION_UNSUPPORTED_REASON is None and not takes_seed_groups:
            return f"{cls.__name__} doesn't take seed groups."
        return cls.EXACT_SELECTION_UNSUPPORTED_REASON

    @classmethod
    def get_generator_unsupported_reason(cls) -> str | None:
        """
        Say why the scenario can't have a generator write its seed groups.

        One that draws from any dataset takes a generator too, even if it can't run a list. Its ``REQUIREMENTS`` then
        decide which seed groups it can use.

        Returns:
            str | None: The reason, or None when it can.
        """
        if cls.DATASET_OPTIONS.mode is DatasetSelectionMode.ANY and "seed_groups" not in cls.UNSUPPORTED_PARAMETERS:
            return None
        return cls.get_exact_selection_unsupported_reason()

    @property
    def uses_default_adversarial_target(self) -> bool:
        """Whether any technique a run can select uses the registered adversarial chat."""
        if self._supplied_adversarial_chat is not None:
            return False
        if self._uses_default_adversarial_chat is not None:
            return self._uses_default_adversarial_chat
        factories = self._get_technique_factories()
        return any(
            technique.value in factories and factories[technique.value].uses_default_adversarial_target
            for technique in self.technique_class.get_all_techniques()
        )

    def get_default_dataset_settings(self) -> ScenarioDatasetSettings:
        """
        Describe the datasets and maximum a run uses when it doesn't choose any.

        Returns:
            ScenarioDatasetSettings: The description. It can depend on the parameters.
        """
        scenario = self if self._params_resolved else self._with_default_params()
        default = scenario.get_default_seed_groups()
        # A generator's count isn't a maximum for a query, which draws all of its datasets unless it says less.
        described = SeedGroupQuery() if isinstance(default, SeedGroupGenerator) else default
        return _describe_seed_groups(ScenarioSettings(seed_groups=described), required_datasets=self.REQUIRED_DATASETS)

    # ===== How the parts work together =====

    def _ensure_params_resolved(self) -> None:
        # A caller can leave out set_params_from_args when the defaults will do.
        if not self._params_resolved:
            self.set_params_from_args(args=self.params)

    @property
    def _objective_scorer_input(self) -> TrueFalseScorer | CompatibleScorers:
        """The run's objective scorer or pool. The default one is built the first time."""
        if self._configured_objective_scorer is None:
            self._configured_objective_scorer = self._get_default_objective_scorer().with_scorer_block_policy(
                raise_if_scorer_blocks=self.RAISE_IF_DEFAULT_SCORER_BLOCKS
            )
            logger.info(f"Using default objective scorer: {type(self._configured_objective_scorer).__name__}")
        return self._configured_objective_scorer

    @property
    def _uses_default_build(self) -> bool:
        return type(self)._build_atomic_attacks_async is Scenario._build_atomic_attacks_async

    def _refuse_overrides_without_own_build(self) -> None:
        # With the default build, readiness would check what these overrides say, and the run would do something else.
        if not self._uses_default_build:
            return
        for name in ("_describe_technique", "_get_objective_scorers_for_dataset"):
            if getattr(type(self), name) is not getattr(Scenario, name):
                raise TypeError(
                    f"{type(self).__name__} overrides {name} without _build_atomic_attacks_async. The override only "
                    "says beforehand what that build does, and the default build doesn't use it. Define both, or "
                    "neither."
                )

    def _reserve_for_runner(self, *, scenario_result_id: str | None) -> None:
        # Only the runner that calls this can use the scenario now, so its parameters can't change.
        self._require_no_runner()
        run_id = self._scenario_result_id_to_resume
        if run_id is not None and run_id != scenario_result_id:
            raise ValueError(
                f"Scenario '{self.name}' belongs to run '{run_id}'. Pass scenario_result_id='{run_id}' to its "
                "ScenarioRunner, or create another scenario for another run."
            )
        self._ensure_params_resolved()
        self._has_runner = True

    def _require_no_runner(self) -> None:
        if self._has_runner:
            raise ValueError(f"Scenario '{self.name}' already has a runner. Create another scenario for another run.")

    def _create_components(self) -> _ScenarioComponents:
        """
        Put together what answers questions about the configured run. This is the only place that does.

        Each part gets what its job needs: values, and the overrides it calls. None gets the scenario.

        Returns:
            _ScenarioComponents: The parts, for the current parameters.

        Raises:
            ValueError: If ``get_required_datasets`` returns one that isn't in ``REQUIRED_DATASETS`` or a parameter.
        """
        from pyrit.registry import ScenarioRegistry

        settings = self._resolve_settings()
        requirements = self.get_requirements()
        required_datasets = self.get_required_datasets()
        named = {value for value in self.params.values() if isinstance(value, str)}
        if unknown := set(required_datasets) - set(self.REQUIRED_DATASETS) - named:
            raise ValueError(f"{type(self).__name__}.REQUIRED_DATASETS doesn't have {sorted(unknown)}.")
        scorer_selector = ObjectiveScorerSelector(
            lambda: self._objective_scorer_input,
            requirements=requirements.objective_scorer,
            requirements_by_dataset=requirements.objective_scorer_by_dataset,
            one_scorer_per_dataset=settings.stop_on_success,
        )
        technique_checker = _ScenarioTechniqueChecker(
            settings=settings,
            scorer_selector=scorer_selector,
            get_factories=self._get_technique_factories,
            describe_technique=self._describe_technique,
            adversarial_chat=self._supplied_adversarial_chat,
            uses_default_adversarial_chat=self._uses_default_adversarial_chat,
        )
        seed_group_checker = _AttackSeedGroupChecker(
            settings=settings,
            requirements=requirements,
            technique_checker=technique_checker,
            scorer_selector=scorer_selector,
            get_own_scorers=self._get_objective_scorers_for_dataset,
        )
        seed_group_selector = _AttackSeedGroupSelector(
            settings=settings,
            requirements=requirements,
            technique_checker=technique_checker,
            checker=seed_group_checker,
            scorer_selector=scorer_selector,
            prepare_seed_groups_async=self._prepare_seed_groups_async,
            memory=self._memory,
        )
        datasets = ScenarioDatasets(
            settings=settings,
            required_datasets=required_datasets,
            defaults=self.get_default_dataset_settings(),
            options=self.get_dataset_options(),
            requirements=requirements.seed_group,
            memory=self._memory,
        )
        readiness_checker = ScenarioReadinessChecker(
            scenario_name=self.name,
            settings=settings,
            requirements=requirements,
            technique_checker=technique_checker,
            scorer_selector=scorer_selector,
            uses_default_build=self._uses_default_build,
            takes_objective_scorer=ScenarioRegistry.supports_objective_scorer(type(self)),
            add_target_and_scorer_checks=self._check_own_targets_and_scorers,
            datasets=datasets,
            seed_group_selector=seed_group_selector,
            seed_group_checker=seed_group_checker,
        )
        return _ScenarioComponents(
            settings=settings,
            scorer_selector=scorer_selector,
            technique_checker=technique_checker,
            datasets=datasets,
            seed_group_checker=seed_group_checker,
            seed_group_selector=seed_group_selector,
            readiness_checker=readiness_checker,
        )

    def _resolve_settings(self) -> ScenarioSettings:
        """
        Work out what the parameters ask for, and keep it in ``self.settings`` for the overrides to read.

        Returns:
            ScenarioSettings: The settings.

        Raises:
            ValueError: If a parameter's value can't work.
        """
        self._ensure_params_resolved()
        params = self.params
        techniques = self._select_techniques(params.get("scenario_techniques"))
        technique_converters = {
            technique.value if isinstance(technique, Enum) else technique: converters
            for technique, converters in (params.get("technique_converters") or {}).items()
        }
        names = [technique.value for technique in techniques]
        if unused := [name for name in technique_converters if name not in names]:
            raise ValueError(
                f"technique_converters names techniques that aren't selected: {', '.join(unused)}. "
                f"Selected: {', '.join(names)}."
            )
        self.settings = ScenarioSettings(
            objective_target=_resolve_objective_target(params.get("objective_target"), scenario_class=type(self)),
            techniques=techniques,
            technique_converters=technique_converters,
            include_baseline=self._resolve_include_baseline(params.get("include_baseline")),
            incompatible_technique_policy=IncompatibleTechniquePolicy(
                params.get("incompatible_technique_policy") or self.INCOMPATIBLE_TECHNIQUE_POLICY
            ),
            stop_on_success=params.get("stop_on_success", False),
            trials_per_objective=params.get("trials_per_objective", self.TRIALS_PER_OBJECTIVE),
            max_concurrency=params.get("max_concurrency", 4),
            scenario_error_policy=_resolve_scenario_error_policy(params, scenario_class=type(self)),
        )
        # The scenario's default and its options may depend on the settings above.
        requested = params.get("seed_groups")
        self.settings = replace(self.settings, seed_groups=self._resolve_seed_groups(requested))
        if isinstance(requested, SeedGroupQuery) and isinstance(requested.max_seed_groups, int):
            self.settings = replace(self.settings, max_built_seed_groups=requested.max_seed_groups)
        self._validate_runtime_configuration()
        return self.settings

    def _select_techniques(self, requested: Any) -> list[ScenarioTechnique]:
        techniques = self.technique_class.resolve(requested, default=self.technique_class.default())
        limit = self.MAX_CONCRETE_TECHNIQUES
        if limit is not None and len(techniques) > limit:
            raise ValueError(
                f"{type(self).__name__} accepts at most {limit} concrete technique(s); "
                f"received {[technique.value for technique in techniques]}."
            )
        return techniques

    def _resolve_include_baseline(self, requested: bool | None) -> bool:
        if self.BASELINE_ATTACK_POLICY is not BaselineAttackPolicy.Forbidden:
            return self.BASELINE_ATTACK_POLICY is BaselineAttackPolicy.Enabled if requested is None else requested
        if requested:
            raise ValueError(
                f"{type(self).__name__} does not support a default baseline "
                f"(BASELINE_ATTACK_POLICY = Forbidden); pass include_baseline=False or omit the argument."
            )
        return False

    def _resolve_seed_groups(self, requested: Any) -> ScenarioSeedGroups:
        return _resolve_seed_groups(
            requested,
            default=self.get_default_seed_groups(),
            options=self.get_dataset_options(),
            required_datasets=[*self.REQUIRED_DATASETS, *self.get_required_datasets()],
        )

    def _describe_effective_datasets(self) -> ScenarioDatasetSettings:
        return _describe_seed_groups(self.settings, required_datasets=self.get_required_datasets())

    def _check_own_targets_and_scorers(
        self, readiness: ScenarioReadiness, *, techniques: Sequence[ResolvedTechnique]
    ) -> None:
        self._add_target_and_scorer_checks(readiness, techniques=techniques)
        # A default scorer built above may judge with this target, so record it.
        if self._resolved_scoring_target is not None:
            readiness.add_binding(
                role="scoring_target", component=self.name, identifier=self._resolved_scoring_target.get_identifier()
            )

    def _with_default_params(self) -> Self:
        # Required parameters stay unset.
        scenario = copy.copy(self)
        scenario.params = resolve_declared_params(
            declared=self.supported_parameters(),
            raw_args={},
            owner=f"Scenario '{type(self).__name__}'",
            allow_missing_required=True,
        )
        scenario._params_resolved = True
        # For get_required_datasets, which can depend on the datasets the run draws from.
        scenario.settings = ScenarioSettings(seed_groups=scenario.get_default_seed_groups())
        return scenario

    def _reset_defaults(self) -> None:
        # What was built for the parameters before.
        self.settings = ScenarioSettings()
        self._configured_objective_scorer = self._supplied_objective_scorer
        self._resolved_scoring_target = None

    # ===== Deprecated in favor of ScenarioRunner, removed in 1.5.0 =====

    async def initialize_async(self) -> None:
        """Prepare this scenario's run. Use ``ScenarioRunner(scenario).prepare_async()``."""
        print_deprecation_message(
            old_item="Scenario.initialize_async",
            new_item="ScenarioRunner(scenario).prepare_async",
            removed_in="1.5.0",
        )
        await self._prepare_deprecated_runner_async()

    @property
    def atomic_attack_count(self) -> int:
        """How many atomic attacks the initialized run has. Use ``len(runner.atomic_attacks)``."""
        print_deprecation_message(
            old_item="Scenario.atomic_attack_count", new_item="len(ScenarioRunner.atomic_attacks)", removed_in="1.5.0"
        )
        return len(self._deprecated_runner.atomic_attacks) if self._deprecated_runner else 0

    async def run_async(self) -> ScenarioResult:
        """
        Run this scenario. Use ``ScenarioRunner(scenario).run_async()``.

        Returns:
            ScenarioResult: The saved run with every attack result.
        """
        print_deprecation_message(
            old_item="Scenario.run_async", new_item="ScenarioRunner(scenario).run_async", removed_in="1.5.0"
        )
        runner = self._deprecated_runner or await self._prepare_deprecated_runner_async()
        return await runner.run_async()

    async def _prepare_deprecated_runner_async(self) -> ScenarioRunner:
        from pyrit.scenario.run.scenario_runner import ScenarioRunner

        runner = ScenarioRunner(self, scenario_result_id=self._scenario_result_id_to_resume)
        try:
            await runner.prepare_async()
        finally:
            self._has_runner = False
        self._keep_deprecated_runner(runner)
        return runner

    def _keep_deprecated_runner(self, runner: ScenarioRunner) -> None:
        # With these methods, a caller can set the parameters again and initialize the same run again.
        self._has_runner = False
        self._deprecated_runner = runner
        self._scenario_result_id_to_resume = runner.scenario_result_id
