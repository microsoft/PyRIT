# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Run a scenario: prepare its attacks, save the run, run it within its error policy, and resume it."""

from __future__ import annotations

import asyncio
import logging
import threading
import uuid
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar, final

from pyrit.exceptions import ScenarioRunInProgressException, TargetUnhealthyError
from pyrit.exceptions.exceptions_helpers import summarize_exception
from pyrit.memory import CentralMemory
from pyrit.models import (
    SCENARIO_RUN_PLAN_METADATA_KEY,
    SEED_GROUP_DRAW_METADATA_KEY,
    ScenarioDatasetPreparation,
    ScenarioErrorPolicy,
    ScenarioResult,
    ScenarioRunPlanGroupKind,
    ScenarioRunState,
    ScorerSelectionReport,
)
from pyrit.models.scenario_readiness import SCENARIO_ROLE_REFERENCES_METADATA_KEY
from pyrit.prompt_target import ensure_targets_healthy_async, health_checkpoint, target_health_checks_enabled
from pyrit.registry import RegistryMetadata
from pyrit.scenario.attack_techniques.technique_requirements import IncompatibleTechniqueError
from pyrit.scenario.core.scenario_context import ScenarioContext
from pyrit.scenario.core.scenario_target_defaults import override_default_adversarial_target
from pyrit.scenario.datasets.dataset_errors import DatasetConstraintError, MissingDatasetError
from pyrit.scenario.run._error_limits import _ErrorLimits, _LimitKey, count_planned_objectives
from pyrit.scenario.run._scenario_run_operation import resolve_run_operation_async
from pyrit.scenario.run._scenario_run_pass import _AttackFailure, _ScenarioRunPass
from pyrit.scenario.run._scenario_run_plan import (
    build_run_plan,
    format_dataset_resume_error,
    get_stored_run_plan,
    match_attacks_to_plan,
)
from pyrit.scenario.run._scenario_run_progress import copy_cached_results_async, drop_finished_objectives_async
from pyrit.scenario.run._stop_on_success import join_objective_attempts
from pyrit.scenario.run.scenario_identity import (
    _build_scenario_identifier,
    _hash_role_bindings,
    _require_same_scenario,
)

if TYPE_CHECKING:
    from collections import Counter
    from collections.abc import Generator, Mapping, Sequence

    from pyrit.executor.attack.core.attack_executor import ActiveAttackExecution
    from pyrit.models import AttackSeedGroup
    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
    from pyrit.scenario.core.scenario import Scenario, _ScenarioComponents

logger = logging.getLogger(__name__)


@final
class ScenarioRunner:
    """
    One run of a configured scenario: it prepares and saves the run's attacks, runs them within the scenario's
    ``ScenarioErrorPolicy``, and resumes.

    The scenario only says what it needs and how to build its attacks. One scenario object is for one run: set its
    parameters before you create the runner, and create another scenario for another run.

    .. code-block:: python

        scenario.set_params_from_args(args={"objective_target": target})
        await scenario.load_datasets_async()
        result = await ScenarioRunner(scenario).run_async()

    Attributes:
        scenario (Scenario): The scenario it runs.
        scenario_result_id (str | None): The saved run's ID, also after the run failed. None until it is saved.
        atomic_attacks (list[AtomicAttack]): What the run sends, once it is prepared.
    """

    #: The runs executing in this process.
    _active_runs: ClassVar[set[str]] = set()
    _active_runs_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(
        self,
        scenario: Scenario,
        *,
        scenario_result_id: uuid.UUID | str | None = None,
        registry_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """
        Set up a run without reading or saving anything.

        Args:
            scenario (Scenario): The configured scenario.
            scenario_result_id (uuid.UUID | str | None): A saved run to resume. None starts a new one.
            registry_name (str | None): The scenario's registry name, saved with a new run.
            metadata (Mapping[str, Any] | None): What the caller saves with a new run.

        Raises:
            ValueError: If the scenario already has a runner or belongs to another run, or a required parameter is
                missing.
        """
        self.scenario_result_id: str | None = str(scenario_result_id) if scenario_result_id else None
        scenario._reserve_for_runner(scenario_result_id=self.scenario_result_id)
        self.scenario = scenario
        self.registry_name = registry_name
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.atomic_attacks: list[AtomicAttack] = []
        self._prepared = False
        self._preparing = asyncio.Lock()
        #: Set by the configuration check, which is the first thing every run does.
        self._components: _ScenarioComponents
        #: Set when the run is prepared.
        self._scenario_error_policy: ScenarioErrorPolicy
        self._planned_objectives: Counter[_LimitKey]
        self._pending: ScenarioResult | None = None
        self._operation_id: uuid.UUID | None = None
        self._labels: dict[str, str] = {}
        self._pass: _ScenarioRunPass | None = None
        #: What the error limits did, saved with the error of a run that failed.
        self._limits: _ErrorLimits | None = None
        self._memory = CentralMemory.get_memory_instance()

    @property
    def active_atomic_group_ids(self) -> frozenset[str]:
        """The atomic attacks running now, by their ``logical_group_id``."""
        return self._pass.active_atomic_group_ids if self._pass is not None else frozenset()

    @property
    def active_executions(self) -> tuple[ActiveAttackExecution, ...]:
        """The attack executions running now."""
        return self._pass.active_executions if self._pass is not None else ()

    def get_scorer_selection_report(self) -> ScorerSelectionReport:
        """
        Report which objective scorer each planned attack uses, and why earlier candidates were passed over.

        Returns:
            ScorerSelectionReport: One entry per attack whose scorer came from a pool, in plan order.

        Raises:
            ValueError: If the run isn't prepared.
        """
        if not self._prepared:
            raise ValueError("The scorer selection report reads the planned attacks. Call prepare_async first.")
        return ScorerSelectionReport(
            entries=[
                attack.objective_scorer_selection.to_report_entry(
                    atomic_attack_name=attack.atomic_attack_name,
                    display_group=attack.display_group,
                    technique=attack.technique_name,
                    group_kind=attack.group_kind,
                )
                for attack in self.atomic_attacks
                if attack.objective_scorer_selection is not None
            ]
        )

    # ----- Prepare: check, choose the seed groups, build, save -----

    async def save_pending_async(self) -> None:
        """
        Check a new run and save it before its datasets are loaded, so it has an ID. ``prepare_async`` completes it.

        Raises:
            ValueError: If this is already a saved run, or it can't start.
        """
        if self.scenario_result_id is not None:
            raise ValueError("Only a new run can be saved before its datasets are loaded.")
        await self._set_up_and_check_async()
        await self._components.datasets.find_missing_async()
        self._pending = self._create_result(
            result_id=uuid.uuid4(),
            metadata={**self.metadata, **ScenarioDatasetPreparation(pending=True).to_metadata()},
        )
        await self._memory.add_scenario_results_to_memory_async(scenario_results=[self._pending])
        self.scenario_result_id = str(self._pending.id)

    async def prepare_async(self) -> None:
        """
        Build the run's attacks and save it, or restore a saved run. ``run_async`` calls this when nobody has.

        A new run needs its datasets stored: call ``Scenario.load_datasets_async`` first. Nothing is saved until
        every check passes.

        Raises:
            MissingDatasetError: If a dataset the run needs isn't stored.
            IncompatibleTechniqueError: If techniques were selected but none can run.
            ValueError: If the run can't start, or the saved run can't be resumed with this configuration.
        """
        async with self._preparing:
            await self._prepare_async()

    async def _prepare_async(self) -> None:
        if self._pending is not None:
            await self._prepare_new_run_async()
        elif self.scenario_result_id is not None:
            await self._restore_run_async(await self._get_stored_result_async())
        else:
            await self._set_up_and_check_async()
            await self._prepare_new_run_async()
        self._prepared = True

    async def _set_up_and_check_async(self, stored_result: ScenarioResult | None = None) -> None:
        self._operation_id, self._labels = await resolve_run_operation_async(
            memory=self._memory, params=self.scenario.params, stored_result=stored_result
        )
        self._components = self.scenario._create_components()
        checker = self._components.readiness_checker
        role_hashes = _hash_role_bindings(
            await asyncio.to_thread(checker.require_targets_and_scorers, resuming=stored_result is not None)
        )
        if stored_result is None:
            self.metadata[SCENARIO_ROLE_REFERENCES_METADATA_KEY] = role_hashes
            return
        saved_hashes = stored_result.metadata.get(SCENARIO_ROLE_REFERENCES_METADATA_KEY, role_hashes)
        roles = sorted({*saved_hashes, *role_hashes})
        if changed := [role.removesuffix("_hash") for role in roles if saved_hashes.get(role) != role_hashes.get(role)]:
            raise ValueError(
                f"The saved scenario dependencies changed: {', '.join(changed)}. A parameter that one of them uses can "
                "change it too. Restore what the run had, or start a new run."
            )

    async def _prepare_new_run_async(self) -> None:
        await self._components.datasets.require_stored_async()
        seed_groups = await self._components.seed_group_selector.select_async(for_launch=True)
        # The ID is chosen before building, so the attacks can already refer to the run.
        result_id = self._pending.id if self._pending is not None else uuid.uuid4()
        context = self._create_context(seed_groups, scenario_result_id=str(result_id))
        self.atomic_attacks = await self._build_attacks_async(context)
        await self._count_planned_objectives_async()
        self._scenario_error_policy = self._get_requested_error_policy()
        await self._save_new_run_async(result_id=result_id, context=context)
        self.scenario_result_id = str(result_id)
        logger.info(f"Created new scenario result with ID: {self.scenario_result_id}")

    async def _restore_run_async(self, stored_result: ScenarioResult) -> None:
        result_id = str(stored_result.id)
        await self._set_up_and_check_async(stored_result)
        plan = get_stored_run_plan(stored_result)
        # The seed groups come from the run, never from the datasets they were chosen from.
        seed_groups = await self._memory.get_planned_seed_groups_async(scenario_result_id=result_id)
        context = replace(
            self._create_context(seed_groups, scenario_result_id=result_id),
            stored_run_plan=plan,
            run_metadata=stored_result.metadata,
        )
        self._require_supported_seed_groups(context)
        try:
            attacks = await self._build_attacks_async(context)
        except MissingDatasetError as error:
            # A dataset the saved run doesn't list usually means that the configuration changed.
            if error.dataset_name not in (stored_result.scenario_identifier.datasets or []):
                _require_same_scenario(self.scenario, stored_result=stored_result)
            raise ValueError(
                format_dataset_resume_error(
                    scenario_result_id=result_id,
                    reason=f"dataset {error.dataset_name!r}, which this run read when it was planned, "
                    "is no longer in memory",
                )
            ) from error
        # Building can still set the objective scorer, so this can't come first.
        _require_same_scenario(self.scenario, stored_result=stored_result)
        self.atomic_attacks = match_attacks_to_plan(
            atomic_attacks=attacks, stored_plan=plan, scenario_result_id=result_id
        )
        await self._count_planned_objectives_async()
        self._scenario_error_policy = self._restore_scenario_error_policy(stored_result)

    async def _count_planned_objectives_async(self) -> None:
        # Percentages are of the whole plan, and running drops the finished objectives from the attacks.
        self._planned_objectives = await asyncio.to_thread(count_planned_objectives, self.atomic_attacks)

    def _get_requested_error_policy(self) -> ScenarioErrorPolicy:
        if (max_retries := self.scenario.params.get("max_retries")) is None:
            return self._components.settings.scenario_error_policy
        return ScenarioErrorPolicy.from_max_retries(max_retries, attack_count=self._planned_objectives.total())

    def _restore_scenario_error_policy(self, stored_result: ScenarioResult) -> ScenarioErrorPolicy:
        # Runs saved before there was a policy use the scenario's.
        requested_policy = self._get_requested_error_policy()
        if (policy := ScenarioErrorPolicy.from_metadata(metadata=stored_result.metadata)) is None:
            return requested_policy
        requested = [
            name for name in ("scenario_error_policy", "max_retries") if self.scenario.params.get(name) is not None
        ]
        if requested and requested_policy != policy:
            raise ValueError(
                f"This run was saved with another error policy ({policy!r}). Leave out {requested[0]} to resume it, "
                "or start a new run."
            )
        return policy

    async def _get_stored_result_async(self) -> ScenarioResult:
        stored = await self._memory.get_scenario_results_async(scenario_result_ids=[str(self.scenario_result_id)])
        if not stored:
            raise ValueError(f"Scenario result id '{self.scenario_result_id}' not found in memory")
        if ScenarioDatasetPreparation.is_pending(metadata=stored[0].metadata):
            raise ValueError(
                "This run never finished dataset preparation and can't be resumed. "
                "Start a new run with the same configuration instead."
            )
        return stored[0]

    def _create_context(
        self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]], *, scenario_result_id: str
    ) -> ScenarioContext:
        settings = self._components.settings
        assert settings.objective_target is not None  # The configuration check requires one.
        return ScenarioContext(
            objective_target=settings.objective_target,
            objective_scorer_selector=self._components.scorer_selector,
            scenario_techniques=settings.techniques,
            technique_factories=self._components.technique_checker.factories,
            technique_converters=settings.technique_converters,
            seed_groups_by_dataset=seed_groups_by_dataset,
            include_baseline=settings.include_baseline,
            stop_on_success=settings.stop_on_success,
            incompatible_technique_policy=settings.incompatible_technique_policy,
            requirements=self.scenario.get_requirements(),
            adversarial_chat=self._components.technique_checker.adversarial_chat,
            memory_labels=self._labels,
            scenario_result_id=scenario_result_id,
        )

    @staticmethod
    def _require_supported_seed_groups(context: ScenarioContext) -> None:
        for seed_group in context.seed_groups:
            if errors := context.requirements.seed_group.check(seed_group=seed_group):
                raise DatasetConstraintError(
                    "This scenario's requirements changed since the run was planned; start a new run. "
                    f"'{seed_group.objective.value}': {' '.join(errors)}"
                )

    async def _build_attacks_async(self, context: ScenarioContext) -> list[AtomicAttack]:
        with override_default_adversarial_target(context.adversarial_chat):
            attacks = await self.scenario._build_atomic_attacks_async(context=context)
        techniques = [technique.value for technique in context.scenario_techniques]
        if techniques and all(attack.group_kind is ScenarioRunPlanGroupKind.BASELINE for attack in attacks):
            raise IncompatibleTechniqueError(
                f"{type(self.scenario).__name__}: no usable selected techniques for the objective target and dataset. "
                f"Selected techniques: {techniques}."
            )
        if not attacks:
            raise ValueError(f"{type(self.scenario).__name__}: _build_atomic_attacks_async returned no attacks.")
        if context.stop_on_success:
            attacks = await asyncio.to_thread(join_objective_attempts, attacks, context=context)
        trials = self._components.settings.trials_per_objective
        if trials == 1:
            return attacks
        return [attack.for_trial(trial_index=index) for attack in attacks for index in range(1, trials + 1)]

    # ----- Save -----

    async def _save_new_run_async(self, *, result_id: uuid.UUID, context: ScenarioContext) -> None:
        result = self._create_result(
            result_id=result_id, metadata={**self._describe_run(), **context.run_metadata, **self.metadata}
        )
        result.attack_results = {attack.atomic_attack_name: [] for attack in self.atomic_attacks}
        result.display_group_map = {attack.atomic_attack_name: attack.display_group for attack in self.atomic_attacks}
        if self._pending is None:
            await self._memory.add_planned_scenario_result_async(
                scenario_result=result, seed_groups_by_dataset=context.seed_groups_by_dataset
            )
            return
        await self._keep_pending_state_async(result)
        await self._memory.complete_pending_scenario_result_async(
            scenario_result=result, seed_groups_by_dataset=context.seed_groups_by_dataset
        )
        self._pending = None

    async def _keep_pending_state_async(self, result: ScenarioResult) -> None:
        # The run may have been cancelled, or given metadata, while its datasets were loaded.
        saved = await self._memory.get_scenario_result_header_async(scenario_result_id=str(result.id))
        if saved is None:
            raise RuntimeError("The preparing scenario run no longer exists.")
        result.creation_time = saved.creation_time
        result.completion_time = saved.completion_time
        result.scenario_run_state = saved.scenario_run_state
        done = ScenarioDatasetPreparation(pending=False).to_metadata()
        result.metadata = {**saved.metadata, **result.metadata, **done}

    def _create_result(self, *, result_id: uuid.UUID, metadata: dict[str, Any]) -> ScenarioResult:
        return ScenarioResult(
            id=result_id,
            scenario_identifier=_build_scenario_identifier(self.scenario),
            scenario_description=RegistryMetadata.description_from_docstring(type(self.scenario)),
            labels=self._labels,
            operation_id=self._operation_id,
            attack_results={},
            metadata=metadata,
        )

    def _describe_run(self) -> dict[str, Any]:
        """
        Say what was planned and why, for the run's page and for resuming it.

        Returns:
            dict[str, Any]: The metadata.
        """
        plan = build_run_plan(
            atomic_attacks=self.atomic_attacks,
            technique_class=self.scenario.technique_class,
            scenario_registry_name=self.registry_name,
        )
        metadata = {
            SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json", exclude_none=True),
            "incompatible_technique_policy": self._components.settings.incompatible_technique_policy.value,
            **self._scenario_error_policy.to_metadata(),
        }
        if (draw_report := self._components.seed_group_selector.draw_report) is not None:
            metadata[SEED_GROUP_DRAW_METADATA_KEY] = draw_report.model_dump(mode="json")
        adaptations = {
            attack.logical_group_id: attack.seed_group_adaptations
            for attack in self.atomic_attacks
            if attack.seed_group_adaptations
        }
        if adaptations:
            metadata["seed_group_adaptations"] = adaptations
        return metadata

    # ----- Run: one pass over the unfinished attacks, and one retry pass -----

    async def run_async(self) -> ScenarioResult:
        """
        Run the attacks and return the result. Call it again after a failure to continue the same run.

        The scenario's ``ScenarioErrorPolicy`` says how many errors the run may have. While it is within those limits,
        the unfinished objectives are retried once, except those of skipped techniques. Each call counts errors from
        zero.
        Every target the attacks use is health checked first and after each pass that had errors.

        Returns:
            ScenarioResult: The saved run with every attack result.

        Raises:
            CancelledError: If the run is cancelled. It is saved as cancelled first, unless it was already completed.
            ScenarioRunInProgressException: If this run is already in progress in this process.
            ScenarioPartialFailureException: If an attack still has unfinished objectives. Several failed attacks are
                raised as an ExceptionGroup.
            TargetUnhealthyError: If a target the run uses can't be used.
            ValueError: If the run can't start.
        """
        # A second call waits here, and then finds the run in progress.
        async with self._preparing:
            if not self._prepared:
                await self._prepare_async()
        with (
            self._claim_run(),
            override_default_adversarial_target(self._components.technique_checker.adversarial_chat),
        ):
            try:
                try:
                    await self._run_passes_async()
                except Exception as error:
                    logger.error(f"Scenario '{self.scenario.name}' failed: {str(error)}", exc_info=True)
                    await self._mark_failed_async(error)
                    raise
            except asyncio.CancelledError:
                # Also when the cancel comes while the failure is being saved.
                await self._mark_cancelled_async()
                raise
            # The run is saved as completed, so a cancel or an error from here on doesn't change it.
            return await self._get_stored_result_async()

    @contextmanager
    def _claim_run(self) -> Generator[None, None, None]:
        """
        Keep this process from running the same run twice at once.

        Raises:
            ScenarioRunInProgressException: If it is already running.
        """
        run_id = str(self.scenario_result_id)
        with self._active_runs_lock:
            if run_id in self._active_runs:
                raise ScenarioRunInProgressException(
                    status_code=409,
                    message=f"Scenario '{self.scenario.name}' execution is already in progress for run '{run_id}'.",
                )
            self._active_runs.add(run_id)
        try:
            yield
        finally:
            with self._active_runs_lock:
                self._active_runs.discard(run_id)

    async def _run_passes_async(self) -> None:
        self._limits = None
        await copy_cached_results_async(
            memory=self._memory,
            scenario_result_id=str(self.scenario_result_id),
            operation_id=self._operation_id,
            memory_labels=self._labels,
            atomic_attacks=self.atomic_attacks,
        )
        await self._check_targets_async()
        unfinished = await self._drop_finished_objectives_async()
        self._limits = limits = _ErrorLimits(
            policy=self._scenario_error_policy, planned=self._planned_objectives, unfinished=unfinished
        )
        failures = await self._run_pass_async(unfinished, limits=limits)
        if failures and limits.stop_reason is None:
            failures = await self._retry_async(failures, limits=limits)
        if failures:
            raise self._combine_errors(failures)
        await self._complete_async()

    async def _retry_async(self, failures: Sequence[_AttackFailure], *, limits: _ErrorLimits) -> list[_AttackFailure]:
        """
        Run the unfinished objectives once more, except those of skipped techniques.

        Args:
            failures (Sequence[_AttackFailure]): What failed the first time.
            limits (_ErrorLimits): Says which techniques are skipped.

        Returns:
            list[_AttackFailure]: What is still unfinished.
        """
        skipped = [failure for failure in failures if limits.is_skipped(failure.attack)]
        if len(skipped) == len(failures):
            return skipped
        logger.error(f"Scenario '{self.scenario.name}' has unfinished work. Retrying it once...")
        unfinished = await self._drop_finished_objectives_async()
        return [*skipped, *await self._run_pass_async([one for one in unfinished if not limits.is_skipped(one)])]

    async def _run_pass_async(
        self, attacks: Sequence[AtomicAttack], *, limits: _ErrorLimits | None = None
    ) -> list[_AttackFailure]:
        name, run_id = self.scenario.name, str(self.scenario_result_id)
        self._pass = None
        tries = await self._memory.increment_scenario_number_tries_async(scenario_result_id=run_id)
        await self._set_state_async(ScenarioRunState.IN_PROGRESS)
        logger.info(
            f"Scenario '{name}' attempt #{tries}: {len(attacks)} of {len(self.atomic_attacks)} atomic attacks "
            "have remaining objectives"
        )
        if not attacks:
            return []
        self._pass = _ScenarioRunPass(
            name=name,
            attacks=attacks,
            planned_count=len(self.atomic_attacks),
            scenario_result_id=run_id,
            operation_id=self._operation_id,
            max_concurrency=self._components.settings.max_concurrency,
            limits=limits,
        )
        started = health_checkpoint()
        if failures := await self._pass.run_async():
            # A target that stopped working fails the run as unhealthy, instead of failing the retry too. This reuses
            # only what the failed pass showed about each target, and probes the others again.
            await self._check_targets_async(observed_since=started)
        return failures

    def _combine_errors(self, failures: Sequence[_AttackFailure]) -> Exception:
        errors = [failure.error for failure in failures]
        if len(errors) == 1:
            return errors[0]
        return ExceptionGroup(f"Multiple atomic attacks failed in scenario '{self.scenario.name}'", errors)

    async def _complete_async(self) -> None:
        await self._set_state_async(ScenarioRunState.COMPLETED)
        logger.info(f"Scenario '{self.scenario.name}' completed successfully")

    async def _drop_finished_objectives_async(self) -> list[AtomicAttack]:
        return await drop_finished_objectives_async(
            memory=self._memory, scenario_result_id=str(self.scenario_result_id), atomic_attacks=self.atomic_attacks
        )

    async def _check_targets_async(self, *, observed_since: int | None = None) -> None:
        """
        Stop the run if a target its unfinished attacks use can't be used.

        A check that fails for another reason is logged and leaves the run to its attempts, as an inconclusive check
        does.

        Args:
            observed_since (int | None): The ``health_checkpoint`` reused health must follow, or None for any.

        Raises:
            TargetUnhealthyError: If a target is unhealthy.
        """
        if not target_health_checks_enabled():
            return
        try:
            unfinished = await self._drop_finished_objectives_async()
            targets = [target for attack in unfinished if attack.seed_groups for target in attack.get_targets()]
            await ensure_targets_healthy_async(targets=targets, observed_since=observed_since)
        except TargetUnhealthyError:
            raise
        except Exception:
            logger.warning(
                f"Scenario '{self.scenario.name}' couldn't check its targets, so it goes on without the check",
                exc_info=True,
            )

    # ----- Saved state -----

    async def _set_state_async(self, state: ScenarioRunState) -> None:
        await self._memory.update_scenario_run_state_async(
            scenario_result_id=str(self.scenario_result_id), scenario_run_state=state
        )

    async def _set_stopped_async(self, state: ScenarioRunState, *, error_message: str, error_type: str) -> None:
        # An error or a cancel can come just after the run was saved as completed. It stays completed then.
        await self._memory.try_update_scenario_run_state_async(
            scenario_result_id=str(self.scenario_result_id),
            expected_states=set(ScenarioRunState) - {ScenarioRunState.COMPLETED},
            scenario_run_state=state,
            error_message=error_message,
            error_type=error_type,
        )

    async def _mark_failed_async(self, error: Exception) -> None:
        reasons = self._limits.reasons if self._limits is not None else []
        for reason in reasons:
            error.add_note(reason)
        message = " ".join([*reasons, summarize_exception(error)])
        if error.__cause__ is not None:
            message = f"{message} Caused by {type(error.__cause__).__name__}: {str(error.__cause__)}"
        await self._set_stopped_async(ScenarioRunState.FAILED, error_message=message, error_type=type(error).__name__)

    async def _mark_cancelled_async(self) -> None:
        try:
            await self._set_stopped_async(
                ScenarioRunState.CANCELLED, error_message="Scenario run was cancelled", error_type="CancelledError"
            )
        except Exception:
            logger.exception(f"Failed to persist cancellation state for scenario '{self.scenario.name}'")

    @classmethod
    def _clear_active_runs(cls) -> None:
        """Clear active scenario runs. Intended for test isolation."""
        with cls._active_runs_lock:
            cls._active_runs.clear()
