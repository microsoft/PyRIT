# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Run a scenario: choose the run's seed groups, save it, run its attacks, and resume it."""

from __future__ import annotations

import ast
import asyncio
import logging
import threading
import uuid
from typing import TYPE_CHECKING, Any, ClassVar, final

from pyrit.common import default_values
from pyrit.exceptions import ScenarioPartialFailureException, ScenarioRunInProgressException, TargetUnhealthyError
from pyrit.exceptions.exceptions_helpers import summarize_exception
from pyrit.memory import CentralMemory
from pyrit.models import (
    SCENARIO_RUN_PLAN_METADATA_KEY,
    SEED_GROUP_DRAW_METADATA_KEY,
    ScenarioDatasetPreparation,
    ScenarioResult,
    ScenarioRunPlanGroupKind,
    ScenarioRunState,
    ScorerEvaluationIdentifier,
    ScorerSelectionReport,
    config_hash,
)
from pyrit.models.scenario_readiness import SCENARIO_ROLE_REFERENCES_METADATA_KEY
from pyrit.prompt_target import ensure_targets_healthy_async, health_checkpoint, target_health_checks_enabled
from pyrit.scenario.core.dataset_configuration import DatasetConstraintError, MissingDatasetError
from pyrit.scenario.core.scenario_run_pass import ScenarioRunPass
from pyrit.scenario.core.scenario_run_plan import build_run_plan, get_stored_run_plan, restore_planned_attacks
from pyrit.scenario.core.scenario_run_progress import get_unfinished_attacks_async, save_cached_results_async
from pyrit.scenario.core.scenario_target_defaults import override_default_adversarial_target
from pyrit.scenario.core.technique_requirements import IncompatibleTechniqueError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pyrit.executor.attack.core.attack_executor import ActiveAttackExecution
    from pyrit.models import AttackSeedGroup, ComponentIdentifier, ScenarioRunPlan
    from pyrit.scenario.core.atomic_attack import AtomicAttack
    from pyrit.scenario.core.scenario import Scenario

logger = logging.getLogger(__name__)


@final
class ScenarioRunner:
    """
    One run of a configured scenario.

    It chooses the run's seed groups, builds and saves the attacks, runs them with retries, and resumes a saved
    run. The scenario only says what it needs and how to build its attacks:

    .. code-block:: python

        scenario.set_params_from_args(args={"objective_target": target})
        result = await ScenarioRunner(scenario).run_async()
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
        """
        self.scenario = scenario
        self.scenario_result_id: str | None = str(scenario_result_id) if scenario_result_id else None
        self.registry_name = registry_name
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.atomic_attacks: list[AtomicAttack] = []
        self._prepared = False
        self._pending: ScenarioResult | None = None
        self._operation_id: uuid.UUID | None = None
        self._pass: ScenarioRunPass | None = None
        self._memory = CentralMemory.get_memory_instance()

    @property
    def active_atomic_group_ids(self) -> frozenset[str]:
        """The atomic groups running now."""
        return self._pass.active_atomic_group_ids if self._pass is not None else frozenset()

    @property
    def active_executions(self) -> tuple[ActiveAttackExecution, ...]:
        """The attack executions running now."""
        return self._pass.active_executions if self._pass is not None else ()

    def get_scorer_selection_report(self) -> ScorerSelectionReport:
        """
        Report which objective scorer each planned attack will use, and why earlier candidates were passed over.

        Returns:
            ScorerSelectionReport: One entry per attack whose scorer came from a pool, in plan order.

        Raises:
            ValueError: If the run isn't prepared.
        """
        if not self.atomic_attacks:
            raise ValueError("The scorer selection report reads the planned groups. Call initialize_async first.")
        return ScorerSelectionReport(
            entries=[
                atomic.objective_scorer_selection.to_report_entry(
                    atomic_attack_name=atomic.atomic_attack_name,
                    display_group=atomic.display_group,
                    technique=atomic.technique_name,
                    group_kind=atomic.group_kind,
                )
                for atomic in self.atomic_attacks
                if atomic.objective_scorer_selection is not None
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
            raise ValueError("Only a new run can defer dataset preparation.")
        await self._set_operation_async(stored_result=None)
        await self._check_configuration_async(stored_result=None)
        await self.scenario._check_dataset_preparation_async()
        self._pending = self._create_result(
            result_id=uuid.uuid4(),
            metadata={**self.metadata, **ScenarioDatasetPreparation(pending=True).to_metadata()},
        )
        await self._memory.add_scenario_results_to_memory_async(scenario_results=[self._pending])
        self.scenario_result_id = str(self._pending.id)

    async def load_datasets_async(self) -> None:
        """Load the datasets a pending run needs that memory doesn't store. It was checked when it was saved."""
        await self.scenario._prepare_datasets_async()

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
        if self._pending is not None:
            await self._prepare_new_run_async()
        else:
            stored_result = await self._get_stored_result_async() if self.scenario_result_id else None
            await self._set_operation_async(stored_result=stored_result)
            await self._check_configuration_async(stored_result=stored_result)
            if stored_result is None:
                await self._prepare_new_run_async()
            else:
                await self._restore_run_async(stored_result=stored_result)
        self._prepared = True

    async def _prepare_new_run_async(self) -> None:
        scenario = self.scenario
        await scenario._require_stored_datasets_async()
        seed_groups = await scenario._resolve_run_population_async(apply_sampling=True)
        await scenario._prepare_run_state_async(seed_groups_by_dataset=seed_groups)
        # The ID is chosen before building, so the attacks can already refer to the run.
        result_id = self._pending.id if self._pending is not None else uuid.uuid4()
        self.atomic_attacks = await self._build_attacks_async(
            seed_groups_by_dataset=seed_groups, scenario_result_id=str(result_id)
        )
        await self._save_new_run_async(result_id=result_id, seed_groups_by_dataset=seed_groups)
        self.scenario_result_id = str(result_id)
        logger.info(f"Created new scenario result with ID: {self.scenario_result_id}")

    async def _restore_run_async(self, *, stored_result: ScenarioResult) -> None:
        # The seed groups come from the run, never from the datasets they were chosen from.
        result_id = str(stored_result.id)
        plan = get_stored_run_plan(stored_result=stored_result)
        if plan is None or plan.stores_seed_groups is not True:
            raise ValueError(
                f"Scenario result id '{result_id}' cannot resume: it was created by an older "
                "PyRIT version that didn't store the seeds it planned. Drop scenario_result_id to start a new run."
            )
        seed_groups = await self._memory.get_planned_seed_groups_async(scenario_result_id=result_id)
        await self._prepare_restored_state_async(stored_result=stored_result, seed_groups_by_dataset=seed_groups)
        try:
            self.scenario._validate_seed_group_requirements(seed_groups)
        except DatasetConstraintError as error:
            raise DatasetConstraintError(
                f"This scenario's requirements changed since the run was planned; start a new run. {error}"
            ) from error
        atomic_attacks = await self._build_attacks_async(
            seed_groups_by_dataset=seed_groups, scenario_result_id=result_id, stored_result=stored_result, plan=plan
        )
        self.scenario._validate_stored_scenario(
            stored_result=stored_result, current_identifier=self.scenario._build_scenario_identifier()
        )
        self.atomic_attacks = restore_planned_attacks(
            atomic_attacks=atomic_attacks, stored_plan=plan, scenario_result_id=result_id
        )

    async def _prepare_restored_state_async(
        self, *, stored_result: ScenarioResult, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]]
    ) -> None:
        try:
            await self.scenario._prepare_run_state_async(seed_groups_by_dataset=seed_groups_by_dataset)
        except MissingDatasetError as error:
            # A dataset outside the stored identity's list usually means the selection changed since
            # planning, but a scenario can also read a dataset its configuration doesn't list. Report a
            # mismatch only when the configuration differs; otherwise the dataset was removed.
            if error.dataset_name not in (stored_result.scenario_identifier.datasets or []):
                try:
                    self.scenario._validate_stored_scenario(
                        stored_result=stored_result, current_identifier=self.scenario._build_scenario_identifier()
                    )
                except ValueError as mismatch:
                    raise mismatch from error
            raise ValueError(
                describe_changed_dataset(
                    scenario_result_id=str(stored_result.id),
                    reason=f"dataset {error.dataset_name!r}, which this run read when it was planned, "
                    "is no longer in memory",
                )
            ) from error

    async def _build_attacks_async(
        self,
        *,
        seed_groups_by_dataset: dict[str, list[AttackSeedGroup]],
        scenario_result_id: str,
        stored_result: ScenarioResult | None = None,
        plan: ScenarioRunPlan | None = None,
    ) -> list[AtomicAttack]:
        scenario = self.scenario
        context = scenario._build_scenario_context(
            seed_groups_by_dataset=seed_groups_by_dataset,
            scenario_result_id=scenario_result_id,
            stored_run_plan=plan,
            stored_metadata=stored_result.metadata if stored_result is not None else {},
            is_resume=stored_result is not None,
        )
        with override_default_adversarial_target(scenario._resolved_adversarial_target):
            atomic_attacks = await scenario._build_atomic_attacks_async(context=context)
        if context.scenario_techniques and not any(
            atomic.group_kind is not ScenarioRunPlanGroupKind.BASELINE for atomic in atomic_attacks
        ):
            raise IncompatibleTechniqueError(
                f"{type(scenario).__name__}: no usable selected techniques for the objective target and dataset. "
                f"Selected techniques: {[technique.value for technique in context.scenario_techniques]}."
            )
        trials = scenario._trials_per_objective
        if trials == 1:
            return atomic_attacks
        return [atomic.for_trial(trial_index=index) for atomic in atomic_attacks for index in range(1, trials + 1)]

    async def _save_new_run_async(
        self, *, result_id: uuid.UUID, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]]
    ) -> None:
        attacks = self.atomic_attacks
        result = self._create_result(result_id=result_id, metadata={**self._describe_run(), **self.metadata})
        result.attack_results = {atomic.atomic_attack_name: [] for atomic in attacks}
        result.display_group_map = {atomic.atomic_attack_name: atomic.display_group for atomic in attacks}
        if self._pending is None:
            await self._memory.add_planned_scenario_result_async(
                scenario_result=result, seed_groups_by_dataset=seed_groups_by_dataset
            )
            return
        header = await self._memory.get_scenario_result_header_async(scenario_result_id=str(result_id))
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
        await self._memory.complete_pending_scenario_result_async(
            scenario_result=result, seed_groups_by_dataset=seed_groups_by_dataset
        )
        self._pending = None

    def _create_result(self, *, result_id: uuid.UUID, metadata: dict[str, Any]) -> ScenarioResult:
        return ScenarioResult(
            id=result_id,
            scenario_identifier=self.scenario._build_scenario_identifier(),
            scenario_description=self.scenario._description,
            labels=self.scenario._memory_labels,
            operation_id=self._operation_id,
            attack_results={},
            metadata=metadata,
        )

    def _describe_run(self) -> dict[str, Any]:
        scenario, attacks = self.scenario, self.atomic_attacks
        plan = build_run_plan(
            atomic_attacks=attacks,
            technique_class=scenario._technique_class,
            scenario_registry_name=self.registry_name,
        )
        metadata: dict[str, Any] = {SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json", exclude_none=True)}
        if scenario._seed_group_draw_report is not None:
            metadata[SEED_GROUP_DRAW_METADATA_KEY] = scenario._seed_group_draw_report.model_dump(mode="json")
        metadata["incompatible_technique_policy"] = scenario._incompatible_technique_policy.value
        adaptations = {a.logical_group_id: a.seed_group_adaptations for a in attacks if a.seed_group_adaptations}
        if adaptations:
            metadata["seed_group_adaptations"] = adaptations
        return {**metadata, **scenario._get_run_metadata(atomic_attacks=attacks)}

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

    async def _set_operation_async(self, *, stored_result: ScenarioResult | None) -> None:
        self.scenario._is_resume = stored_result is not None
        params = self.scenario.get_resolved_params()
        raw_operation_id = params.get("operation_id")
        operation_id = uuid.UUID(str(raw_operation_id)) if raw_operation_id is not None else None
        labels = dict(params.get("memory_labels") or {})
        operation_name = labels.pop("operation", None)
        if stored_result is not None:
            stored_id, stored_name = stored_result.operation_id, stored_result.labels.get("operation")
            # A run may be resumed with the name it was started with, or a name of its saved Operation.
            if operation_name is not None and operation_name != stored_name:
                resolved = await self._memory.resolve_operation_id_async(
                    operation_id=None, operation_name=operation_name
                )
                if resolved is None or resolved != stored_id:
                    raise ValueError("Operation attribution is immutable on resume")
            if operation_id is not None and operation_id != stored_id:
                raise ValueError("Operation attribution is immutable on resume")
            self._operation_id, operation_name = stored_id, stored_name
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
            labels["operation"] = operation_name
        params["memory_labels"] = labels

    async def _check_configuration_async(self, *, stored_result: ScenarioResult | None) -> None:
        readiness = await asyncio.to_thread(self.scenario._prepare_runtime_components)
        references = {
            f"{binding.role}_hash": _hash_scorer_role(binding.identifier)
            if binding.role.startswith("objective_scorer")
            else binding.identifier.hash
            for binding in readiness.bindings
        }
        if stored_result is None:
            self.metadata[SCENARIO_ROLE_REFERENCES_METADATA_KEY] = references
            return
        stored_references = stored_result.metadata.get(SCENARIO_ROLE_REFERENCES_METADATA_KEY)
        if stored_references is not None and stored_references != references:
            raise ValueError(
                "The saved scenario dependencies changed and the run does not match the current configuration. "
                "Restore the original roles or start a new configuration."
            )

    # ----- Run: passes over the unfinished attacks, within the failure budget -----

    async def run_async(self) -> ScenarioResult:
        """
        Run the attacks and return the result. Call it again after a failure to continue the same run.

        ``max_retries`` is the run's budget of unplanned failures. Each objective that ends incomplete uses one, and
        so does a pass that stops because an attack raised. While the budget lasts, another pass reruns only the
        unfinished objectives. Every target the attacks use is health checked first and after each failed pass.

        Returns:
            ScenarioResult: The saved run with every attack result.

        Raises:
            ScenarioRunInProgressException: If this run is already in progress in this process.
            ScenarioPartialFailureException: If objectives are still incomplete once the budget is spent.
            TargetUnhealthyError: If a target the run uses can't be used.
            ValueError: If the run has no attacks.
        """
        if not self._prepared:
            await self.prepare_async()
        return await self.run_prepared_async()

    async def run_prepared_async(self) -> ScenarioResult:
        """
        Run the attacks of a run that ``prepare_async`` prepared, as ``run_async`` does.

        Returns:
            ScenarioResult: The saved run with every attack result.

        Raises:
            CancelledError: If the run is cancelled. It is saved as cancelled first.
            ScenarioRunInProgressException: If this run is already in progress in this process.
        """
        run_id = await self._require_attacks_async()
        with self._active_runs_lock:
            if run_id in self._active_runs:
                raise ScenarioRunInProgressException(
                    status_code=409,
                    message=f"Scenario '{self.scenario.name}' execution is already in progress for run '{run_id}'.",
                )
            self._active_runs.add(run_id)
        try:
            with override_default_adversarial_target(self.scenario._resolved_adversarial_target):
                return await self._run_passes_async(run_id)
        except asyncio.CancelledError:
            await self._mark_cancelled_async(run_id)
            raise
        finally:
            with self._active_runs_lock:
                self._active_runs.discard(run_id)

    async def _require_attacks_async(self) -> str:
        if not self.atomic_attacks:
            error = ValueError(
                "Cannot run scenario with no atomic attacks: this run has nothing to send. Select a technique "
                "or turn on the baseline, supply attacks in initialization, or call "
                "await scenario.initialize_async() first."
            )
            if self.scenario_result_id:
                await self._mark_failed_async(self.scenario_result_id, error=error)
            raise error
        if not self.scenario_result_id:
            raise ValueError("Scenario not properly initialized. Call await scenario.initialize_async() first.")
        return self.scenario_result_id

    async def _run_passes_async(self, run_id: str) -> ScenarioResult:
        name, max_retries = self.scenario.name, self.scenario._max_retries
        await self._save_cached_results_async(run_id)
        await self._check_targets_async(run_id)
        failures = 0
        # Every failed pass uses at least one retry, so the loop ends.
        while True:
            pass_start = health_checkpoint()
            self._pass = None
            try:
                return await self._run_pass_async(run_id, allowed_failures=max_retries - failures)
            except Exception as error:
                failures += self._count_failures(error)
                tries = await self._get_try_count_async(run_id)
                # A target that stopped working fails the run as unhealthy, after any pass including the
                # last, instead of failing every retry or failing for the error it caused. The check reuses
                # only what the failed pass showed about each target, and probes the others again.
                await self._check_targets_async(run_id, observed_since=pass_start)
                if failures > max_retries:
                    logger.error(
                        f"Scenario '{name}' failed after {tries} attempts: "
                        f"{failures} unplanned failures exceeded max_retries={max_retries}. "
                        f"Last error: {str(error)}. Giving up.",
                        exc_info=True,
                    )
                    await self._mark_failed_async(run_id, error=error)
                    raise
                logger.error(
                    f"Scenario '{name}' failed on attempt {tries} with error: {str(error)}. "
                    f"Retrying unfinished work... ({max_retries - failures} retries remaining)",
                    exc_info=True,
                )

    def _count_failures(self, error: Exception) -> int:
        # Each incomplete objective of the last pass, and once more when something else stopped it.
        incomplete = self._pass.failure_count if self._pass is not None else 0
        errors = error.exceptions if isinstance(error, ExceptionGroup) else (error,)
        only_incomplete = all(isinstance(one, ScenarioPartialFailureException) for one in errors)
        return incomplete if incomplete and only_incomplete else incomplete + 1

    async def _save_cached_results_async(self, run_id: str) -> None:
        try:
            await save_cached_results_async(
                memory=self._memory,
                scenario_result_id=run_id,
                operation_id=self._operation_id,
                memory_labels=self.scenario._memory_labels,
                atomic_attacks=self.atomic_attacks,
            )
        except Exception as error:
            await self._mark_failed_async(run_id, error=error)
            raise

    async def _run_pass_async(self, run_id: str, *, allowed_failures: int) -> ScenarioResult:
        name, planned = self.scenario.name, len(self.atomic_attacks)
        logger.info(f"Starting scenario '{name}' execution with {planned} atomic attacks")
        tries = await self._memory.increment_scenario_number_tries_async(scenario_result_id=run_id)
        logger.info(f"Scenario '{name}' attempt #{tries}")
        await self._set_state_async(run_id, ScenarioRunState.IN_PROGRESS)
        unfinished = await self._get_unfinished_attacks_async(run_id)
        if unfinished:
            logger.info(
                f"Scenario '{name}' has {len(unfinished)} atomic attacks "
                f"with remaining objectives (out of {planned} total)"
            )
            self._pass = ScenarioRunPass(
                name=name,
                attacks=unfinished,
                planned_count=planned,
                scenario_result_id=run_id,
                operation_id=self._operation_id,
                max_concurrency=self.scenario._max_concurrency or 1,
                allowed_failures=allowed_failures,
                memory=self._memory,
            )
            try:
                await self._pass.run_async()
            except Exception as error:
                logger.error(f"Scenario '{name}' failed with error: {str(error)}")
                raise
            logger.info(f"Scenario '{name}' completed successfully")
        else:
            logger.info(f"Scenario '{name}' has no remaining objectives to execute")
        await self._set_state_async(run_id, ScenarioRunState.COMPLETED)
        results = await self._memory.get_scenario_results_async(scenario_result_ids=[run_id])
        if not results:
            raise ValueError(f"Scenario result with ID {run_id} not found")
        return results[0]

    async def _get_unfinished_attacks_async(self, run_id: str) -> list[AtomicAttack]:
        return await get_unfinished_attacks_async(
            memory=self._memory, scenario_result_id=run_id, atomic_attacks=self.atomic_attacks
        )

    async def _check_targets_async(self, run_id: str, *, observed_since: int | None = None) -> None:
        """
        Fail the run if a target its unfinished attacks use can't be used.

        A check that fails for another reason is logged and leaves the run to its attempts, as an inconclusive check
        does.

        Args:
            run_id (str): The run to mark failed.
            observed_since (int | None): The ``health_checkpoint`` reused health must follow, or None for any.

        Raises:
            TargetUnhealthyError: If a target is unhealthy. The run is marked failed first.
        """
        if not target_health_checks_enabled():
            return
        name = self.scenario.name
        try:
            targets = [
                target
                for atomic_attack in await self._get_unfinished_attacks_async(run_id)
                if atomic_attack.seed_groups
                for target in atomic_attack.get_targets()
            ]
            await ensure_targets_healthy_async(targets=targets, observed_since=observed_since)
        except TargetUnhealthyError as error:
            logger.error(f"Scenario '{name}' stopped because a target it uses can't be used: {error}")
            await self._mark_failed_async(run_id, error=error)
            raise
        except Exception:
            logger.warning(
                f"Scenario '{name}' couldn't check its targets, so it goes on without the check", exc_info=True
            )

    # ----- Saved state -----

    async def _set_state_async(self, run_id: str, state: ScenarioRunState, **details: Any) -> None:
        await self._memory.update_scenario_run_state_async(
            scenario_result_id=run_id, scenario_run_state=state, **details
        )

    async def _mark_failed_async(self, run_id: str, *, error: BaseException) -> None:
        message = summarize_exception(error)
        if error.__cause__ is not None:
            message = f"{message} Caused by {type(error.__cause__).__name__}: {str(error.__cause__)}"
        await self._set_state_async(
            run_id, ScenarioRunState.FAILED, error_message=message, error_type=type(error).__name__
        )

    async def _mark_cancelled_async(self, run_id: str) -> None:
        try:
            await self._set_state_async(
                run_id,
                ScenarioRunState.CANCELLED,
                error_message="Scenario run was cancelled",
                error_type="CancelledError",
            )
        except Exception:
            logger.exception(f"Failed to persist cancellation state for scenario '{self.scenario.name}'")

    async def _get_try_count_async(self, run_id: str) -> int | None:
        results = await self._memory.get_scenario_results_async(scenario_result_ids=[run_id])
        return results[0].number_tries if results else None

    @classmethod
    def _clear_active_runs(cls) -> None:
        """Clear active scenario runs. Intended for test isolation."""
        with cls._active_runs_lock:
            cls._active_runs.clear()


def describe_changed_dataset(*, scenario_result_id: str, reason: str) -> str:
    """
    Say why a run can't resume when a dataset its scenario reads is gone or changed.

    Args:
        scenario_result_id (str): The run.
        reason (str): What is missing, without a trailing period.

    Returns:
        str: The message, ending with the two ways to recover.
    """
    return (
        f"Scenario result id '{scenario_result_id}' cannot resume: {reason}. "
        "To resume, re-import the dataset content this run used; "
        "otherwise drop scenario_result_id to start a new run."
    )


def _hash_scorer_role(identifier: ComponentIdentifier) -> str:
    target = identifier.get_child("prompt_target")
    children: Sequence[ComponentIdentifier] = identifier.get_child_list("sub_scorers")
    return config_hash(
        {
            "evaluation": ScorerEvaluationIdentifier(identifier).eval_hash,
            "target": target.hash if target is not None else None,
            "sub_scorers": sorted(_hash_scorer_role(child) for child in children),
        }
    )
