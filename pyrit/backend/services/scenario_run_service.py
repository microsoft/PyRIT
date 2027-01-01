# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Scenario run service for executing scenarios as background tasks.

Manages the lifecycle of scenario runs: starting, tracking status,
retrieving results, and cancellation.
"""

import asyncio
import base64
import contextlib
import json
import logging
import uuid
from bisect import bisect_right
from collections import Counter, OrderedDict, deque
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import TypeAdapter, ValidationError

from pyrit.analytics import compute_outcome_statistics
from pyrit.analytics.outcome_statistics import success_percentage
from pyrit.analytics.scenario_statistics import (
    count_scenario_run,
    parse_plan_identity,
    select_execution_attack_result_ids,
)
from pyrit.auth import caller_principal_context, caller_principal_scope, get_caller_principal
from pyrit.backend.models import (
    ConversationMessagesResponse,
    PaginationInfo,
    ScenarioRunListResponse,
    filter_sensitive_fields,
)
from pyrit.backend.services.live_attack_reader import LiveAttack
from pyrit.backend.services.media_persistence import remove_created_media_async
from pyrit.backend.services.pagination import (
    decode_keyset_cursor,
    encode_keyset_cursor,
    fingerprint_filters,
    normalize_label_filters,
)
from pyrit.backend.services.saved_conversation_read_service import SavedConversationReadService
from pyrit.backend.services.scenario_configuration_resolver import ScenarioConfigurationResolver
from pyrit.backend.services.scenario_decomposition import read_decomposition_async
from pyrit.backend.services.scenario_progress_read_model import (
    ScenarioPlanLookup,
    ScenarioProgressReadModel,
    ScenarioProgressSnapshot,
)
from pyrit.backend.services.seed_group_selection import persist_seed_group_media_async
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.exceptions.exceptions_helpers import summarize_exception
from pyrit.executor.attack.core.attack_executor import ActiveAttackExecution
from pyrit.memory import (
    AttackResultKeysetCursor,
    CentralMemory,
    MemoryInterface,
    ScenarioAttemptSeedSummary,
    ScenarioHistoryAggregate,
    ScenarioHistoryKeysetCursor,
    ScenarioHistoryRunRecord,
    SQLiteMemory,
)
from pyrit.models import (
    SCENARIO_CONVERSATIONS_METADATA_KEY,
    SCENARIO_RUN_PLAN_METADATA_KEY,
    SCENARIO_RUN_STARTED_AT_METADATA_KEY,
    SEED_GROUP_DRAW_METADATA_KEY,
    AttackOutcome,
    AttackResult,
    AttackSeedGroup,
    ComponentIdentifier,
    ScenarioActiveConversation,
    ScenarioAttackResultDelta,
    ScenarioDatasetPreparation,
    ScenarioDatasetSettings,
    ScenarioErrorPolicy,
    ScenarioHierarchyNode,
    ScenarioHierarchyProjection,
    ScenarioIdentifier,
    ScenarioProducerCategoryCounts,
    ScenarioProducerCounts,
    ScenarioProgressCounts,
    ScenarioProgressHeader,
    ScenarioProgressResult,
    ScenarioQueueEntry,
    ScenarioQueueSnapshot,
    ScenarioResult,
    ScenarioRunExecutionToken,
    ScenarioRunListItem,
    ScenarioRunPlan,
    ScenarioRunPlanAtomicGroup,
    ScenarioRunPlanGroupKind,
    ScenarioRunProgress,
    ScenarioRunState,
    ScenarioSeedGroupsInput,
    ScenarioTechniqueSummary,
    ScorerIdentifier,
    SeedGroupDrawReport,
    SeedGroupGenerationRequest,
    SeedGroupInput,
    SeedGroupQuery,
    SeedGroupSelectionError,
    SeedObjective,
    StoredSeedGroupReference,
    TargetIdentifier,
    project_behavioral_identity,
)
from pyrit.models.catalog import (
    AttackErrorSummary,
    AttackRetrySummary,
    RegistryEntryOrigin,
    RunScenarioRequest,
    ScenarioRunSummary,
)
from pyrit.models.catalog.scenario import ScenarioOverloadSummary, ScenarioScorerSummary, ScenarioTargetSummary
from pyrit.models.saved_dataset_settings import convert_saved_dataset_settings, has_saved_dataset_fields
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.output.scorer.json import format_scorer_type
from pyrit.prompt_target import PromptTarget
from pyrit.registry import InitializerRegistry, ScenarioRegistry
from pyrit.registry.instance_registry import (
    PRIVATE_ENTRY_REFUSAL_KIND,
    PrivateEntryReplacementError,
    SavedEntryReplacementError,
    record_saved_entry_refusals,
    registration_origin,
)
from pyrit.registry.resolution import reject_non_external_params, resolve_declared_params
from pyrit.scenario import (
    IncompatibleTechniquePolicy,
    Scenario,
    ScenarioRunner,
    get_default_adversarial_target,
    override_default_adversarial_target,
)
from pyrit.scenario.run.scenario_identity import get_run_params_from_identifier
from pyrit.setup.initializers import FindingsInitializer

if TYPE_CHECKING:
    from pyrit.setup.pyrit_initializer import PyRITInitializer

logger = logging.getLogger(__name__)

_DEFAULT_MAX_CONCURRENT_RUNS = 1
_MAX_OVERLOAD_EVENTS = 500
_MAX_OVERLOAD_ROLES = 16
_MAX_TERMINAL_ERRORS = 100
_SCHEDULER_RETRY_INITIAL_SECONDS = 0.05
_SCHEDULER_RETRY_MAX_SECONDS = 1.0
_SCHEDULER_METADATA_KEY = "scheduler_managed_by"
_SCHEDULER_METADATA_VALUE = "ScenarioRunService.process_local_fifo"
_INTERRUPTED_ERROR_TYPE = "ScenarioInterruptedError"
_RESTART_INTERRUPTION_REASON = (
    "The backend process restarted before this scenario run completed; "
    "its executable scenario objects could not be recovered safely."
)
_SHUTDOWN_INTERRUPTION_REASON = "The backend process shut down before this scenario run completed."
_USER_CANCELLATION_REASON = "Run was cancelled by user"
_LAUNCH_REQUEST_METADATA_KEY = "scenario_launch_request_v1"
# The first launch records with an exact list held it under this field.
_PRE_RENAME_SELECTION_FIELD = "example_selection"
_LAUNCH_REFERENCES_METADATA_KEY = "scenario_launch_references_v2"
_LEGACY_LAUNCH_REFERENCES_METADATA_KEY = "scenario_launch_references_v1"
_RESERVED_INITIAL_METADATA_KEYS = frozenset(
    {
        _SCHEDULER_METADATA_KEY,
        _LAUNCH_REQUEST_METADATA_KEY,
        _LAUNCH_REFERENCES_METADATA_KEY,
        _LEGACY_LAUNCH_REFERENCES_METADATA_KEY,
        ScenarioRunExecutionToken.METADATA_KEY,
        SCENARIO_CONVERSATIONS_METADATA_KEY,
        SCENARIO_RUN_PLAN_METADATA_KEY,
        SCENARIO_RUN_STARTED_AT_METADATA_KEY,
    }
)
_INITIAL_METADATA_CONTEXT: ContextVar[Mapping[str, Any] | None] = ContextVar(
    "scenario_run_initial_metadata",
    default=None,
)
_LAUNCH_REQUEST_FIELDS = (
    "scenario_name",
    "target_name",
    "adversarial_target_name",
    "scoring_target_name",
    "techniques",
    "technique_override",
    "objective_scorer",
    "seed_groups",
    "max_concurrency",
    "scenario_error_policy",
    "max_retries",
    "include_baseline",
)
# Fields added after the first saved launch records; older records omit them.
_OPTIONAL_LAUNCH_FIELDS = frozenset(
    {
        "adversarial_target_name",
        "scoring_target_name",
        "seed_groups",
        "technique_override",
        "objective_scorer",
        "scenario_error_policy",
    }
)

_SAFE_SCENARIO_PARAMETER_NAMES = frozenset(
    {
        "adversarial_targets",
        "jailbreak_names",
        "max_attempts_per_objective",
        "max_turns",
        "num_jailbreak_attempts",
        "num_jailbreaks",
        "sub_harm",
        "incompatible_technique_policy",
        "stop_on_success",
        "trials_per_objective",
        "version",
    }
)
_STARTED_AT_ADAPTER = TypeAdapter(datetime)
_SAVED_SEED_GROUPS_ADAPTER: TypeAdapter[ScenarioSeedGroupsInput | None] = TypeAdapter(ScenarioSeedGroupsInput | None)


class ScenarioRunConflictError(ValueError):
    """A saved run cannot be admitted to the scheduler in its current state."""


class SavedEntryLaunchConflictError(ScenarioRunConflictError):
    """A launch script would replace an entry rebuilt from a saved recipe, or a name a user's private entry uses."""


class ScenarioRunNotFoundError(ValueError):
    """The requested saved run is not in the active memory database."""


class ScenarioRunNotCompletedError(ValueError):
    """Results were requested for a saved run that hasn't completed."""


@dataclass
class _PreparedRun:
    """A run ready to start, and the request-scoped default captured on the backend loop."""

    runner: ScenarioRunner
    adversarial_target: PromptTarget | None = None


@dataclass
class _ActiveTask:
    """Tracks an in-flight scenario run's asyncio task."""

    scenario_result_id: str
    task: asyncio.Task[None] | None = None
    runner: ScenarioRunner | None = None
    adversarial_target: PromptTarget | None = None
    error: str | None = None
    scenario_name: str = ""
    scenario_registry_name: str = ""
    created_at: datetime | None = None
    enqueued_at: datetime | None = None
    started_at: datetime | None = None
    execution_token: ScenarioRunExecutionToken | None = None
    cancellation_state: ScenarioRunState = ScenarioRunState.CANCELLED
    cancellation_reason: str = _USER_CANCELLATION_REASON
    cancellation_error_type: str = "CancelledError"
    retain_error_on_terminalization: bool = False
    prepare_datasets: bool = False
    # Captured at admission so a run queued behind another caller's run acts for its own caller.
    caller_principal: str | None = None


@dataclass(frozen=True, slots=True)
class _ActiveRunSnapshot:
    """Event-loop-owned state copied before database awaits allow live state to change."""

    error: str | None = None
    error_token: ScenarioRunExecutionToken | None = None
    active_group_ids: tuple[str, ...] = ()
    executions: tuple[ActiveAttackExecution, ...] = ()
    queue_position: int | None = None
    active_scenario_result_id: str | None = None


class ScenarioRunService:
    """
    Service for managing scenario run lifecycle.

    Uses CentralMemory (database) as the source of truth for run state.
    Preparation, execution, and reads run on the backend event loop.
    The preparation gate stays held through abandoned-request cleanup.
    Keeps executable objects in a process-local single-active FIFO scheduler.
    FIFO ordering therefore spans only runs submitted to the same backend
    process. Deploy one backend replica to preserve a global admission order;
    multiple replicas require a shared database-backed scheduler or lease.
    """

    def __init__(
        self,
        *,
        max_concurrent_runs: int = _DEFAULT_MAX_CONCURRENT_RUNS,
        memory: MemoryInterface | None = None,
        progress_read_model: ScenarioProgressReadModel | None = None,
    ) -> None:
        """
        Initialize the scenario run service.

        ``max_concurrent_runs`` remains accepted for configuration compatibility;
        scenario execution is always serialized to one active run.
        """
        if max_concurrent_runs < 1:
            raise ValueError("max_concurrent_runs must be at least 1.")
        self._memory = memory if memory is not None else CentralMemory.get_memory_instance()
        self._active_tasks: dict[str, _ActiveTask] = {}
        self._configuration_resolver = ScenarioConfigurationResolver()
        self._progress_read_model = (
            progress_read_model if progress_read_model is not None else ScenarioProgressReadModel(memory=self._memory)
        )
        self._saved_conversation_reader = SavedConversationReadService(memory=self._memory)
        self._technique_metadata_cache: dict[str, dict[str, ScenarioTechniqueSummary]] = {}

        self._preparations: set[asyncio.Task[_PreparedRun]] = set()
        self._preparation_errors: list[Exception] = []
        self._terminal_errors: OrderedDict[str, tuple[str, ScenarioRunExecutionToken | None]] = OrderedDict()
        self._active_scenario_result_id: str | None = None
        self._queued_runs: deque[_ActiveTask] = deque()
        self._handoff_retry_tasks: set[asyncio.Task[None]] = set()
        self._abandoned_prepare_tasks: set[asyncio.Task[None]] = set()
        self._scheduler_lock = asyncio.Lock()
        self._launch_lock = asyncio.Lock()
        self._preparation_lock = asyncio.Lock()
        self._preparing_run_ids: set[str] = set()
        self._pending_resume_requests: set[str] = set()
        self._queue_revision = 0
        self._stopping = False

    def has_active_work(self) -> bool:
        """Return whether scenario scheduling, preparation, or handoff work remains."""
        return bool(
            self._active_scenario_result_id
            or self._queued_runs
            or self._preparations
            or self._abandoned_prepare_tasks
            or self._handoff_retry_tasks
            or self._launch_lock.locked()
        )

    async def close_async(self) -> None:
        """Close a service only after all tracked work has drained."""
        if self.has_active_work():
            raise RuntimeError("Scenario work has not drained.")
        if self._preparation_errors:
            raise ExceptionGroup("Failed to clean up abandoned scenario preparations.", self._preparation_errors)

    def stop_admission(self) -> None:
        """Reject new preparations and prevent queued runs from starting."""
        self._stopping = True

    async def start_run_async(
        self,
        *,
        request: RunScenarioRequest,
        initial_metadata: Mapping[str, Any] | None = None,
    ) -> ScenarioRunSummary:
        """
        Initialize and schedule a new run or an explicitly configured continuation.

        Args:
            request: Scenario launch configuration.
            initial_metadata: Internal caller-owned scenario metadata persisted
                atomically with a fresh result. Reserved run-service keys cannot
                be supplied.

        Returns:
            ScenarioRunSummary: Current scheduled run state.
        """
        metadata = self._validate_initial_metadata(initial_metadata=initial_metadata)
        async with self._reserve_resume_request_async(request.scenario_result_id), self._launch_lock:
            await self._validate_resume_admission_async(scenario_result_id=request.scenario_result_id)
            return await self._start_run_locked_async(request=request, initial_metadata=metadata)

    async def resume_run_async(self, *, scenario_result_id: str) -> ScenarioRunSummary:
        """
        Resume a failed or cancelled run with its saved configuration through the normal scheduler.

        Returns:
            ScenarioRunSummary: Current state under the original result ID.
        """
        async with self._reserve_resume_request_async(scenario_result_id), self._launch_lock:
            stored = await self._validate_resume_admission_async(scenario_result_id=scenario_result_id)
            assert stored is not None
            request = await asyncio.to_thread(self._restore_launch_request, stored=stored)
            request = await asyncio.to_thread(self._keep_original_default_datasets, request=request, stored=stored)
            return await self._start_run_locked_async(request=request, initial_metadata={})

    async def get_launch_configuration_async(self, scenario_result_id: str) -> RunScenarioRequest | None:
        """
        Return saved launch inputs for a new run, without admitting or starting work.

        A saved list comes back as it was sent, even if a stored seed group changed since. Readiness says which. A
        generator comes back as a typed list of the objectives it wrote, or as it was sent if the run stopped
        before that or wrote a seed group that holds more than its objective, or an objective with conditions.
        The run's own operation label is left out, so the new run joins an operation only when its launch names one.

        Returns:
            RunScenarioRequest | None: The inputs, or None for an unknown run.
        """
        stored = await self._memory.get_scenario_result_header_async(scenario_result_id=scenario_result_id)
        if stored is None:
            return None
        request = await asyncio.to_thread(self._restore_launch_request, stored=stored)
        scenario_class = ScenarioRegistry.get_registry_singleton().get_class(request.scenario_name)
        seed_groups = await self._configuration_resolver.resolve_seed_groups_async(
            scenario_class=scenario_class,
            seed_groups=request.seed_groups,
            memory=self._memory,
            scenario_result_id=str(stored.id),
            inspect_only=True,
        )
        if isinstance(seed_groups, list) and not seed_groups:
            # A run that stopped before its seed groups were planned has none stored. Its scorers and targets
            # depend only on which datasets its list names, so the rows aren't read: one that changed or was
            # deleted is for readiness to mark in the form.
            entries = request.seed_groups if isinstance(request.seed_groups, list) else []
            names = {entry.dataset_name if isinstance(entry, StoredSeedGroupReference) else None for entry in entries}
            seed_groups = [AttackSeedGroup(seeds=[SeedObjective(value="unread", dataset_name=name)]) for name in names]
        elif isinstance(seed_groups, SeedGroupGenerationRequest):
            planned = await self._memory.get_planned_seed_groups_async(scenario_result_id=str(stored.id))
            written = [group for groups in planned.values() for group in groups]
            # A list can't hold more than an objective here, so other seed groups come back as what to write.
            if written and all(
                len(group.seeds) == 1 and not group.objective.conditions and not group.adversarial_prompts
                for group in written
            ):
                typed = [
                    SeedGroupInput(
                        objective=group.objective.value, harm_categories=group.objective.harm_categories or []
                    )
                    for group in written
                ]
                request = request.model_copy(update={"seed_groups": typed})
        await asyncio.to_thread(
            self._validate_rerun_references, stored=stored, request=request, seed_groups=seed_groups
        )
        payload = request.model_dump(mode="json", exclude={"scenario_result_id"})
        if request.labels is not None:
            payload["labels"] = {key: value for key, value in request.labels.items() if key != "operation"}
        return RunScenarioRequest.model_validate(payload)

    def _validate_rerun_references(
        self,
        *,
        stored: ScenarioResult,
        request: RunScenarioRequest,
        seed_groups: SeedGroupQuery | SeedGroupGenerationRequest | list[AttackSeedGroup] | None,
    ) -> None:
        """Do not silently substitute changed runtime defaults for saved components."""
        registry = ScenarioRegistry.get_registry_singleton()
        scenario_class = registry.get_class(request.scenario_name)
        reject_non_external_params(
            params=request.scenario_params or {},
            declared=scenario_class.supported_parameters(),
            owner=request.scenario_name,
        )
        metadata = registry.get_class_metadata(scenario_class)
        if metadata.scenario_version != stored.scenario_version:
            message = "The scenario version changed. Start a new configuration explicitly."
            try:
                if request.techniques:
                    self._configuration_resolver.resolve_techniques_and_converters(
                        tokens=request.techniques,
                        technique_class=metadata.technique_class,
                        scenario_name=request.scenario_name,
                    )
            except ValueError as exc:
                # The new version may lack a saved technique, and its error says what to select instead.
                raise ScenarioRunConflictError(f"{message} {exc}") from exc
            raise ScenarioRunConflictError(message)
        references = stored.metadata.get(_LAUNCH_REFERENCES_METADATA_KEY)
        if isinstance(references, dict):
            # Identity only: whether the run can start is the launch's own check.
            try:
                bindings = self._configuration_resolver.resolve_role_bindings(
                    scenario_name=request.scenario_name,
                    request=request,
                    seed_groups=seed_groups,
                )
            except ValueError as exc:
                raise ScenarioRunConflictError(
                    f"The saved scan can't run as it was saved. Review a new configuration explicitly. {exc}"
                ) from exc
            current_references = {f"{binding.role}_hash": binding.identifier.hash for binding in bindings}
            if current_references != references:
                raise ScenarioRunConflictError(
                    "The saved scan dependencies changed or are unavailable. Review a new configuration explicitly."
                )
            return
        references = stored.metadata.get(_LEGACY_LAUNCH_REFERENCES_METADATA_KEY)
        original_scorer_hash = references.get("objective_scorer_hash") if isinstance(references, dict) else None
        current_scorer = self._launch_objective_scorer_identifier(request=request, metadata=metadata)
        if request.objective_scorer is not None:
            resolved = self._configuration_resolver.resolve_constructor_kwargs(
                scenario_class=scenario_class, objective_scorer=request.objective_scorer
            )
            scorer = resolved.get("objective_scorer")
            scorer_identifier = scorer.get_identifier() if scorer is not None else None
            if getattr(scorer_identifier, "hash", None) != current_scorer:
                raise ScenarioRunConflictError(
                    "The saved objective scorer changed. Start a new configuration explicitly."
                )
        if not isinstance(original_scorer_hash, str):
            original = stored.objective_scorer_identifier
            if original is not None and current_scorer is not None and original.hash == current_scorer:
                original_scorer_hash = current_scorer
            elif original is not None and request.objective_scorer is not None and current_scorer is not None:
                raise ScenarioRunConflictError(
                    "The saved objective scorer changed. Start a new configuration explicitly."
                )
            else:
                raise ScenarioRunConflictError(
                    "The saved launch scorer identity is unavailable. Start a new configuration explicitly."
                )
        if current_scorer is None or original_scorer_hash != current_scorer:
            raise ScenarioRunConflictError("The saved objective scorer changed. Start a new configuration explicitly.")
        if request.target_name:
            current_target = self._configuration_resolver.resolve_target(target_name=request.target_name)
            original_target = stored.scenario_identifier.objective_target
            if original_target is None or current_target.get_identifier().hash != original_target.hash:
                raise ScenarioRunConflictError("The saved target changed. Start a new configuration explicitly.")
        local_factory = self._resolve_launch_local_factory(request=request)
        if self._launch_uses_default_adversarial_target(
            request=request, metadata=metadata, local_factory=local_factory
        ):
            original_hash = references.get("adversarial_target_hash") if isinstance(references, dict) else None
            if not isinstance(original_hash, str):
                raise ScenarioRunConflictError(
                    "The saved adversarial target identity is unavailable. Start a new configuration explicitly."
                )
            target = self._configuration_resolver.resolve_adversarial_target(
                target_name=request.adversarial_target_name
            )
            target = target if target is not None else get_default_adversarial_target()
            if target.get_identifier().hash != original_hash:
                raise ScenarioRunConflictError(
                    "The saved adversarial target changed. Start a new configuration explicitly."
                )

    def _launch_objective_scorer_identifier(self, *, request: RunScenarioRequest, metadata: Any) -> str | None:
        """
        Read the launch-time scorer hash without resolving a scorer instance.

        Returns:
            str | None: The pinned scorer hash, or None when no default is declared.
        """
        if request.objective_scorer is not None:
            return request.objective_scorer.identifier_hash
        identifier = metadata.default_objective_scorer_identifier
        if identifier is not None and isinstance(identifier.hash, str):
            return identifier.hash
        try:
            bindings = self._configuration_resolver.resolve_role_bindings(
                scenario_name=request.scenario_name,
                request=request,
                seed_groups=None if isinstance(request.seed_groups, list) else request.seed_groups,
            )
        except ValueError:
            return None
        return next((binding.identifier.hash for binding in bindings if binding.role == "objective_scorer"), None)

    @staticmethod
    def _selected_launch_factories(
        *,
        request: RunScenarioRequest,
        metadata: Any,
        configured_techniques: list[Any] | None,
        local_factory: Any | None,
    ) -> list[Any | None]:
        """
        Resolve selected technique factories from metadata and registry inputs only.

        The factories a scenario's technique catalog was built from win over same-named registered ones,
        as in the scenario's readiness. A selected technique with neither is left to the scenario metadata.

        Returns:
            list[Any | None]: The factory corresponding to each selected technique.
        """
        from pyrit.registry import AttackTechniqueRegistry
        from pyrit.scenario import merge_technique_factories

        technique_class = metadata.technique_class
        if not isinstance(technique_class, type):
            return [local_factory] if local_factory is not None else []
        if configured_techniques is None:
            selectors = None
            if request.techniques:
                selectors, _ = ScenarioConfigurationResolver.resolve_techniques_and_converters(
                    tokens=request.techniques,
                    technique_class=technique_class,
                    scenario_name=request.scenario_name,
                )
            configured_techniques = technique_class.resolve(selectors, default=technique_class.default())
        else:
            configured_techniques = technique_class.resolve(configured_techniques, default=technique_class.default())

        factories = merge_technique_factories(
            registered=AttackTechniqueRegistry.get_registry_singleton().get_factories(),
            technique_class=technique_class,
            extra_factories={local_factory.name: local_factory} if local_factory is not None else None,
        )
        return [factories.get(technique.value) for technique in configured_techniques]

    def _launch_uses_default_adversarial_target(
        self,
        *,
        request: RunScenarioRequest,
        metadata: Any,
        local_factory: Any | None,
        configured_techniques: list[Any] | None = None,
    ) -> bool:
        """
        Check target requirements for this run's selected factories, not its catalog.

        Returns:
            bool: Whether the selected run requires the default adversarial target.
        """
        factories = self._selected_launch_factories(
            request=request,
            metadata=metadata,
            configured_techniques=configured_techniques,
            local_factory=local_factory,
        )
        if any(factory is not None and factory.uses_default_adversarial_target for factory in factories):
            return True
        return any(factory is None for factory in factories) and metadata.uses_default_adversarial_target is True

    @staticmethod
    def _resolve_launch_local_factory(*, request: RunScenarioRequest) -> Any | None:
        """
        Rebuild a saved run-local factory from its source-pinned edit.

        Returns:
            Any | None: The selected local factory, or None without a saved edit.
        """
        if request.technique_override is None:
            return None
        from pyrit.backend.services.technique_edit_service import TechniqueEditService

        return TechniqueEditService.resolve(request.technique_override)

    def _capture_launch_references(
        self, *, request: RunScenarioRequest, scenario_class: type[Scenario], init_kwargs: dict[str, Any]
    ) -> dict[str, str]:
        """
        Pin launch-time component identities before scenario initialization.

        Returns:
            dict[str, str]: Component hashes needed to detect rerun drift.
        """
        metadata = ScenarioRegistry.get_registry_singleton().get_class_metadata(scenario_class)
        scorer_hash = self._launch_objective_scorer_identifier(request=request, metadata=metadata)
        references = {"objective_scorer_hash": scorer_hash} if scorer_hash is not None else {}
        local_factory = init_kwargs.get("local_technique_factory")
        if self._launch_uses_default_adversarial_target(
            request=request,
            metadata=metadata,
            local_factory=local_factory,
            configured_techniques=init_kwargs.get("scenario_techniques"),
        ):
            target = self._configuration_resolver.resolve_adversarial_target(
                target_name=request.adversarial_target_name
            )
            target = target if target is not None else get_default_adversarial_target()
            references["adversarial_target_hash"] = target.get_identifier().hash
        return references

    async def get_conversation_async(
        self, *, scenario_result_id: str, conversation_id: str
    ) -> ConversationMessagesResponse | None:
        """
        Read an owned scan conversation, retaining completed conversation score projection.

        Returns:
            ConversationMessagesResponse | None: Owned messages, or None for an unrelated conversation.
        """
        from pyrit.backend.mappers import pyrit_messages_to_dto_async
        from pyrit.backend.services.attack_service import get_attack_service

        metadata = await self._memory.get_conversation_metadata_async(conversation_id=conversation_id)
        if metadata is None or metadata.attack_result_id is None:
            return None
        attack_id = str(metadata.attack_result_id)
        results = await self._memory.get_attack_results_async(attack_result_ids=[attack_id])
        if not results:
            snapshot = self.snapshot_active_run(scenario_result_id=scenario_result_id)
            if not any(
                execution.attack_result_id == attack_id
                and conversation_id in execution.conversation_ids
                and execution.attribution is not None
                and execution.attribution.parent_id == scenario_result_id
                for execution in snapshot.executions
            ):
                # Publication can finish between the stored read and the active snapshot.
                results = await self._memory.get_attack_results_async(attack_result_ids=[attack_id])
                if not results:
                    header = await self._memory.get_scenario_result_header_async(scenario_result_id=scenario_result_id)
                    if header is None or not any(
                        record.attack_result_id == attack_id and record.conversation_id == conversation_id
                        for record in self._recorded_conversations(header)
                    ):
                        return None
        if results:
            if (
                results[0].attribution_parent_id != scenario_result_id
                or conversation_id not in results[0].get_active_conversation_ids()
            ):
                return None
            return await get_attack_service().get_conversation_messages_async(
                attack_result_id=attack_id, conversation_id=conversation_id
            )
        messages = await self._memory.get_conversation_messages_async(conversation_id=conversation_id)
        return ConversationMessagesResponse(
            conversation_id=conversation_id,
            messages=await pyrit_messages_to_dto_async(list(messages), memory=self._memory),
            target_response_status=None,
        )

    @staticmethod
    def _recorded_conversations(header: ScenarioResult) -> list[ScenarioActiveConversation]:
        """
        Read SDK-owned provenance, not caller labels or a runtime ownership ledger.

        Returns:
            list[ScenarioActiveConversation]: Recorded objective-conversation links.
        """
        records = header.metadata.get(SCENARIO_CONVERSATIONS_METADATA_KEY, [])
        if not isinstance(records, list):
            raise ValueError("Stored scenario conversation provenance is invalid.")
        return [ScenarioActiveConversation.model_validate(record) for record in records]

    @contextlib.asynccontextmanager
    async def _reserve_resume_request_async(self, scenario_result_id: str | None) -> AsyncGenerator[None, None]:
        """Reject overlapping resume requests even if the first attempt fails immediately."""
        if scenario_result_id is None:
            yield
            return
        if scenario_result_id in self._pending_resume_requests:
            raise ScenarioRunConflictError(f"Scenario run '{scenario_result_id}' is already being resumed.")
        self._pending_resume_requests.add(scenario_result_id)
        try:
            yield
        finally:
            self._pending_resume_requests.discard(scenario_result_id)

    async def _validate_resume_admission_async(
        self, *, scenario_result_id: str | None, failed_only: bool = False
    ) -> ScenarioResult | None:
        """
        Reject duplicate and non-resumable starts before initialization has side effects.

        Returns:
            ScenarioResult | None: The saved header, or None for a fresh launch.
        """
        if not scenario_result_id:
            return None
        if (
            scenario_result_id in self._preparing_run_ids
            or scenario_result_id in self._active_tasks
            or any(run.scenario_result_id == scenario_result_id for run in self._queued_runs)
        ):
            raise ScenarioRunConflictError(f"Scenario run '{scenario_result_id}' is already scheduled or initializing.")
        stored = await self._memory.get_scenario_result_header_async(scenario_result_id=scenario_result_id)
        if stored is None:
            raise ScenarioRunNotFoundError(f"Scenario run '{scenario_result_id}' was not found in this database.")
        eligible_states = {ScenarioRunState.FAILED}
        if not failed_only:
            eligible_states.add(ScenarioRunState.CANCELLED)
        if stored.scenario_run_state not in eligible_states:
            raise ScenarioRunConflictError(
                f"Scenario run '{scenario_result_id}' cannot resume from {stored.scenario_run_state.value}."
            )
        return stored

    def _restore_launch_request(self, *, stored: ScenarioResult) -> RunScenarioRequest:
        """
        Restore persisted inputs, never the browser's or current catalog's defaults.

        Returns:
            RunScenarioRequest: Saved launch inputs and canonical scenario parameters.
        """
        if _LAUNCH_REQUEST_METADATA_KEY not in stored.metadata:
            raise ScenarioRunConflictError(
                "This older run has no saved launch configuration and cannot be resumed through the GUI. "
                "Use the SDK or run API with the original configuration and scenario_result_id."
            )
        raw_request = stored.metadata[_LAUNCH_REQUEST_METADATA_KEY]
        if isinstance(raw_request, dict):
            self._reject_pre_rename_selection(raw_request)
            # Launch records from before per-run target selection used the server default.
            raw_request = {"adversarial_target_name": None, **raw_request}
        if not isinstance(raw_request, dict) or any(
            name not in raw_request for name in _LAUNCH_REQUEST_FIELDS if name not in _OPTIONAL_LAUNCH_FIELDS
        ):
            raise ScenarioRunConflictError("The saved launch configuration is incomplete; resume was not started.")
        try:
            # JSON validation accepts saved enum values as strings while keeping strict type checks.
            request = RunScenarioRequest.model_validate_json(
                json.dumps(
                    {
                        name: raw_request[name]
                        for name in _LAUNCH_REQUEST_FIELDS
                        if name in raw_request and name != "seed_groups"
                    }
                ),
                strict=True,
            )
            saved_error_policy = ScenarioErrorPolicy.from_metadata(metadata=stored.metadata)
        except ValidationError as exc:
            raise ScenarioRunConflictError(
                "The saved launch configuration is invalid; resume was not started."
            ) from exc
        if not request.scenario_name.strip() or (request.target_name is not None and not request.target_name.strip()):
            raise ScenarioRunConflictError("The saved scenario or target registration name is empty.")
        scenario_class = self._configuration_resolver.resolve_scenario_class(scenario_name=request.scenario_name)
        declared_names = {parameter.name for parameter in scenario_class.supported_parameters()}
        if any(
            parameter_name in declared_names and getattr(request, field_name) is None
            for parameter_name, field_name in (
                ("objective_target", "target_name"),
                ("include_baseline", "include_baseline"),
                ("max_concurrency", "max_concurrency"),
            )
        ):
            raise ScenarioRunConflictError("The saved launch configuration is incomplete; resume was not started.")
        identifier = stored.scenario_identifier
        custom_params = get_run_params_from_identifier(
            scenario_class,
            identity_params={
                name: value
                for name, value in identifier.params.items()
                if name not in {"version", "techniques", "datasets"}
            },
        )
        saved_policy = raw_request.get(
            "incompatible_technique_policy", stored.metadata.get("incompatible_technique_policy")
        )
        if saved_policy is not None:
            try:
                custom_params["incompatible_technique_policy"] = IncompatibleTechniquePolicy(saved_policy).value
            except ValueError as exc:
                raise ScenarioRunConflictError(
                    "The saved incompatible-technique policy is invalid; resume was not started."
                ) from exc
        seed_groups = self._restore_seed_groups(
            raw_request=raw_request, scenario_name=request.scenario_name, scenario_params=custom_params
        )
        if (
            "scenario_techniques" in declared_names and request.techniques is None and identifier.techniques is None
        ) or ("seed_groups" in declared_names and seed_groups is None and identifier.datasets is None):
            raise ScenarioRunConflictError("The saved scenario identity is missing techniques or datasets.")
        techniques = request.techniques
        if techniques is None and "scenario_techniques" in declared_names and identifier.techniques is not None:
            # The identity sorts the names, but a run that stops on success depends on the order it tries them in.
            order = {technique.value: index for index, technique in enumerate(scenario_class.get_technique_class())}
            techniques = sorted(identifier.techniques, key=lambda name: order.get(name, len(order)))
        # The run's own policy, which the request may have left to a default.
        scenario_error_policy = saved_error_policy or request.scenario_error_policy
        max_retries = request.max_retries if scenario_error_policy is None else None
        if max_retries is not None and (plan := self._load_run_plan(scenario_result=stored)) is not None:
            # Runs saved before there was a policy only have max_retries. A run that was never planned keeps it, because
            # translating it takes the number of attacks.
            attack_count = sum(len(group.seed_group_ids) for group in plan.atomic_groups)
            scenario_error_policy = ScenarioErrorPolicy.from_max_retries(max_retries, attack_count=attack_count)
            max_retries = None
        return request.model_copy(
            update={
                "seed_groups": seed_groups,
                "scenario_result_id": str(stored.id),
                "initializers": None,
                "initializer_args": None,
                "scenario_params": custom_params,
                "techniques": techniques,
                "labels": dict(stored.labels) if "memory_labels" in declared_names else None,
                "operation_id": stored.operation_id,
                "scenario_error_policy": scenario_error_policy,
                "max_retries": max_retries,
            },
            deep=True,
        )

    @staticmethod
    def _restore_seed_groups(
        *, raw_request: Mapping[str, Any], scenario_name: str, scenario_params: dict[str, Any]
    ) -> ScenarioSeedGroupsInput | None:
        """
        Read a saved launch's seed groups, converting the dataset fields older launches saved.

        Returns:
            ScenarioSeedGroupsInput | None: The saved query, generator, or list, or None for the scenario's default.

        Raises:
            ScenarioRunConflictError: If the saved settings are invalid.
            ValueError: If the scenario no longer accepts a saved parameter.
        """
        defaults = None
        if has_saved_dataset_fields(raw_request):
            # Outside the try, because its error names a saved parameter that the scenario no longer has.
            defaults = ScenarioRegistry.get_registry_singleton().get_dataset_defaults(
                scenario_name, scenario_params=scenario_params
            )
        try:
            if defaults is not None:
                raw_request = convert_saved_dataset_settings(raw_request, defaults=defaults)
            return _SAVED_SEED_GROUPS_ADAPTER.validate_json(json.dumps(raw_request.get("seed_groups")), strict=True)
        except ValueError as exc:
            raise ScenarioRunConflictError("The saved datasets or seed groups are invalid.") from exc

    @staticmethod
    def _keep_original_default_datasets(*, request: RunScenarioRequest, stored: ScenarioResult) -> RunScenarioRequest:
        """
        Name the datasets a resumed run used when it left them out and its scenario's defaults changed since.

        Returns:
            RunScenarioRequest: The request, with the run's datasets if its scenario now defaults to others.
        """
        query = request.seed_groups or SeedGroupQuery()
        if not isinstance(query, SeedGroupQuery) or query.dataset_names:
            return request
        defaults = ScenarioRegistry.get_registry_singleton().get_dataset_defaults(
            request.scenario_name, scenario_params=request.scenario_params
        )
        saved_names = stored.scenario_identifier.datasets or []
        names = [name for name in saved_names if name not in defaults.required_datasets]
        if not names or names == defaults.dataset_names:
            return request
        return request.model_copy(update={"seed_groups": query.model_copy(update={"dataset_names": names})})

    async def _start_run_locked_async(
        self,
        *,
        request: RunScenarioRequest,
        initial_metadata: Mapping[str, Any],
    ) -> ScenarioRunSummary:
        """
        Initialize and schedule a scenario run.

        Validates configuration eagerly. A fresh background-preparation request checks its
        sources without fetching and persists a pending run; other requests finish
        initialization before admission. On success, starts preparation/execution when
        idle or appends the run to the FIFO queue.

        Args:
            request: The run request with scenario name, target, and options.
            initial_metadata: Internal caller-owned metadata persisted with a
                fresh scenario result.

        Returns:
            ScenarioRunSummary with a stable ID and current active or queued state.

        Raises:
            ValueError: If scenario, target, initializer, or technique cannot be found.
        """
        if self._stopping:
            raise RuntimeError("Scenario run scheduling is stopping.")
        await self._preparation_lock.acquire()
        prepare_task: asyncio.Task[_PreparedRun] | None = None
        abandoned = False
        try:
            if self._stopping:
                raise RuntimeError("Scenario run scheduling is stopping.")
            request = await self._validate_run_operation_async(request=request)
            await self._validate_prepended_conversation_async(request=request)
            resumed_from_cancelled = await self._is_run_cancelled_async(scenario_result_id=request.scenario_result_id)
            if request.scenario_result_id:
                self._preparing_run_ids.add(request.scenario_result_id)
            metadata_token = _INITIAL_METADATA_CONTEXT.set(initial_metadata)
            try:
                prepare_task = asyncio.create_task(self._prepare_run_async(request=request))
            finally:
                _INITIAL_METADATA_CONTEXT.reset(metadata_token)
            self._preparations.add(prepare_task)
            prepared = await asyncio.shield(prepare_task)
            return await self._schedule_prepared_run_async(
                request=request, prepared=prepared, resumed_from_cancelled=resumed_from_cancelled
            )
        except asyncio.CancelledError:
            if prepare_task is not None:
                abandoned = True
                cleanup = asyncio.create_task(
                    self._cleanup_abandoned_prepare_async(prepare_task=prepare_task, request=request)
                )
                self._abandoned_prepare_tasks.add(cleanup)
                cleanup.add_done_callback(self._abandoned_prepare_done)
            raise
        finally:
            if not abandoned:
                self._finish_preparation(prepare_task=prepare_task, request=request)

    async def _schedule_prepared_run_async(
        self, *, request: RunScenarioRequest, prepared: _PreparedRun, resumed_from_cancelled: bool
    ) -> ScenarioRunSummary:
        """
        Validate the persisted header before admission; build details only for the returned response.

        Returns:
            ScenarioRunSummary: The persisted active, queued, or terminal state.
        """
        runner = prepared.runner
        scenario_result_id = runner.scenario_result_id
        if scenario_result_id is None:
            raise ValueError("Scenario did not produce a scenario_result_id during initialization.")
        if request.scenario_result_id and scenario_result_id != request.scenario_result_id:
            raise ValueError("Scenario initialization changed the saved result ID; resume was not started.")
        persisted = await self._memory.get_scenario_result_header_async(scenario_result_id=scenario_result_id)
        if persisted is None:
            raise RuntimeError(f"Scenario run {scenario_result_id} was not persisted during initialization.")
        if not resumed_from_cancelled and persisted.scenario_run_state == ScenarioRunState.CANCELLED:
            response = await self._build_response_async(
                scenario_result_id=scenario_result_id,
                active_error=None,
                queue_position=None,
                active_scenario_result_id=self._active_scenario_result_id,
            )
            if response is None:
                raise RuntimeError(
                    f"Scenario run {scenario_result_id} was not found in the database after initialization."
                )
            return response
        scheduled = _ActiveTask(
            scenario_result_id=scenario_result_id,
            runner=runner,
            adversarial_target=prepared.adversarial_target,
            scenario_name=persisted.scenario_name,
            scenario_registry_name=request.scenario_name,
            created_at=persisted.creation_time,
            enqueued_at=datetime.now(UTC),
            prepare_datasets=request.prepare_in_background and not request.scenario_result_id,
            caller_principal=get_caller_principal(),
        )
        await self._enqueue_run_async(scheduled=scheduled)

        snapshot = self.snapshot_active_run(scenario_result_id=scenario_result_id)
        response = await self.get_run_from_storage_async(
            scenario_result_id=scenario_result_id,
            active_error=snapshot.error,
            active_error_token=snapshot.error_token,
            queue_position=snapshot.queue_position,
            active_scenario_result_id=snapshot.active_scenario_result_id,
        )
        if response is None:
            raise RuntimeError(f"Scenario run {scenario_result_id} was not found in the database after initialization.")
        return response

    def _finish_preparation(
        self, *, prepare_task: asyncio.Task[_PreparedRun] | None, request: RunScenarioRequest
    ) -> None:
        """Release preparation ownership only after admission or abandoned cleanup."""
        if prepare_task is not None:
            self._preparations.discard(prepare_task)
        if request.scenario_result_id:
            self._preparing_run_ids.discard(request.scenario_result_id)
        self._preparation_lock.release()

    async def _is_run_cancelled_async(self, *, scenario_result_id: str | None) -> bool:
        """
        Report whether a stored run is already in the CANCELLED state.

        Reads the header only. A resumed run can have thousands of linked attack results and
        this runs on the event loop, which the rest of this path works to keep free.

        Args:
            scenario_result_id: The run being resumed, or None for a fresh run.

        Returns:
            bool: True when a stored run with this id is CANCELLED.
        """
        if not scenario_result_id:
            return False
        stored = await self._memory.get_scenario_result_header_async(scenario_result_id=scenario_result_id)
        return stored is not None and stored.scenario_run_state == ScenarioRunState.CANCELLED

    async def _cleanup_abandoned_prepare_async(
        self, *, prepare_task: asyncio.Task[_PreparedRun], request: RunScenarioRequest
    ) -> None:
        """Retain the preparation gate and resume reservation through cleanup."""
        try:
            await self._release_abandoned_prepare_async(prepare_task)
        finally:
            self._finish_preparation(prepare_task=prepare_task, request=request)

    def _abandoned_prepare_done(self, task: asyncio.Task[None]) -> None:
        """Retrieve cleanup failures and retain them for runtime shutdown."""
        self._abandoned_prepare_tasks.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("Could not clean up a cancelled scenario preparation.", exc_info=error)
            if isinstance(error, Exception):
                self._preparation_errors.append(error)

    async def _release_abandoned_prepare_async(self, prepare_task: asyncio.Task[_PreparedRun]) -> None:
        """
        Wait for abandoned preparation and conditionally cancel its stored result.

        Keep scheduler-owned runs intact. If cancellation interrupts preparation
        or admission, terminalize its unowned nonterminal result.

        Args:
            prepare_task: The retained backend-loop preparation.
        """
        try:
            prepared = await prepare_task
        except Exception as error:
            logger.warning("Abandoned scenario preparation failed after the request was cancelled: %s", error)
            return

        scenario_result_id = prepared.runner.scenario_result_id
        if scenario_result_id in self._active_tasks or any(
            run.scenario_result_id == scenario_result_id for run in self._queued_runs
        ):
            return
        if scenario_result_id:
            await self._memory.try_update_scenario_run_state_async(
                scenario_result_id=scenario_result_id,
                # Admission can persist QUEUED before cancellation prevents the queue append.
                expected_states={ScenarioRunState.CREATED, ScenarioRunState.IN_PROGRESS, ScenarioRunState.QUEUED},
                scenario_run_state=ScenarioRunState.CANCELLED,
                error_message="The start request was cancelled before the scenario was admitted to the scheduler.",
            )
        logger.warning("Abandoned scenario preparation completed after the request was cancelled.")

    async def _validate_prepended_conversation_async(self, *, request: RunScenarioRequest) -> None:
        """
        Keep the agent owner's tool results out of scan history.

        Raises:
            ValueError: If ``prepended_conversation_id`` names an agent conversation.
        """
        conversation_id = (request.scenario_params or {}).get("prepended_conversation_id")
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            return
        if await self._memory.get_copyrit_agent_conversation_async(conversation_id=conversation_id):
            raise ValueError("Cannot prepend an agent conversation to a scan.")

    async def _validate_run_operation_async(self, *, request: RunScenarioRequest) -> RunScenarioRequest:
        """
        Check the saved reference before initializers or provider-backed preparation.

        A fresh run's explicit ID wins over a deprecated ``labels.operation`` name, which is then removed.
        Otherwise the name stays for the scenario to resolve.

        Returns:
            The request carrying its stored run attribution when resuming, or its checked ID.

        Raises:
            LookupError: If a supplied Operation ID does not exist.
            ValueError: If continuation attempts to change attribution.
        """
        if request.scenario_result_id:
            stored = await self._memory.get_scenario_result_header_async(scenario_result_id=request.scenario_result_id)
            if stored is None:
                raise ScenarioRunNotFoundError(f"Scenario run '{request.scenario_result_id}' not found.")
            if request.operation_id is not None and request.operation_id != stored.operation_id:
                raise ValueError("Operation attribution is immutable on continuation")
            return request.model_copy(update={"operation_id": stored.operation_id})
        if request.operation_id is None:
            return request
        await self._memory.require_operation_async(operation_id=request.operation_id)
        # TODO(PyRIT 1.4): Remove with Operation name attribution, which the scenario resolves until then.
        labels = {key: value for key, value in (request.labels or {}).items() if key != "operation"}
        return request.model_copy(update={"labels": labels if request.labels is not None else None})

    async def _prepare_run_async(
        self,
        *,
        request: RunScenarioRequest,
        initial_metadata: Mapping[str, Any] | None = None,
    ) -> _PreparedRun:
        """
        Create the scenario of a run request, and prepare its run.

        A new run's typed seed-group media is saved to results storage first, and the saved
        launch request holds the stored values. The files are removed if the run isn't stored.

        Args:
            request: The run request with scenario name, target, and options.
            initial_metadata: Internal caller-owned metadata persisted with a
                fresh scenario result.

        Returns:
            _PreparedRun: The run, prepared or waiting for its datasets, and its scoped default.

        Raises:
            ValueError: If scenario, target, initializer, or technique cannot be found.
        """
        scenario_class = await run_legacy_sync_async(
            self._configuration_resolver.resolve_scenario_class, scenario_name=request.scenario_name
        )
        if request.scenario_params:
            reject_non_external_params(
                params=request.scenario_params,
                declared=scenario_class.supported_parameters(),
                owner=request.scenario_name,
            )
        request = request.model_copy(update={"seed_groups": await self._get_seed_groups_for_run_async(request=request)})
        request = await self._drop_unused_writer_async(request=request, scenario_class=scenario_class)
        await self._run_initializers_async(request=request)
        reference_issues, _, _ = await run_legacy_sync_async(
            self._configuration_resolver.resolve_named_roles,
            scenario_name=request.scenario_name,
            request=request,
        )
        if reference_issues:
            raise ScenarioConfigurationError(issues=reference_issues)
        declared_names = {parameter.name for parameter in scenario_class.supported_parameters()}
        objective_target = (
            self._configuration_resolver.resolve_target(target_name=request.target_name)
            if request.target_name is not None
            else None
        )
        adversarial_target = self._configuration_resolver.resolve_adversarial_target(
            target_name=request.adversarial_target_name
        )
        created_paths: list[str] = []
        try:
            if isinstance(request.seed_groups, list) and request.scenario_result_id is None:
                # Typed media is saved once here, so the run and its saved launch request hold stored paths.
                entries = await persist_seed_group_media_async(request.seed_groups, created_paths=created_paths)
                request = request.model_copy(update={"seed_groups": entries})
            with override_default_adversarial_target(adversarial_target):
                init_kwargs = await self._configuration_resolver.resolve_configuration_async(
                    scenario_name=request.scenario_name,
                    scenario_class=scenario_class,
                    objective_target=objective_target,
                    scoring_target_name=request.scoring_target_name,
                    techniques=request.techniques,
                    technique_override=request.technique_override,
                    seed_groups=request.seed_groups,
                    include_baseline=request.include_baseline,
                    max_concurrency=request.max_concurrency
                    if "max_concurrency" in declared_names or "max_concurrency" in request.model_fields_set
                    else None,
                    scenario_error_policy=request.scenario_error_policy,
                    max_retries=request.max_retries,
                    memory_labels=request.labels,
                    scenario_params=request.scenario_params,
                    scenario_result_id=request.scenario_result_id,
                )
                init_kwargs["operation_id"] = request.operation_id
                metadata = dict(
                    initial_metadata if initial_metadata is not None else (_INITIAL_METADATA_CONTEXT.get() or {})
                )
                if request.scenario_result_id:
                    stored = await self._memory.get_scenario_result_header_async(
                        scenario_result_id=request.scenario_result_id,
                    )
                    references = stored.metadata.get(_LAUNCH_REFERENCES_METADATA_KEY) if stored is not None else None
                    if isinstance(references, dict):
                        metadata["scenario_expected_role_references_v1"] = references
                runner = await self._initialize_scenario_async(
                    request=request,
                    init_kwargs=init_kwargs,
                    initial_metadata=metadata,
                )
        except BaseException:
            # The run is stored only when initialization succeeds, so nothing refers to these files yet.
            # A cleanup failure is logged; the launch's own error is the one reported.
            try:
                await remove_created_media_async(memory=self._memory, paths=created_paths)
            except Exception:
                logger.exception("Failed to remove media written for a launch that didn't start")
            raise
        return _PreparedRun(runner=runner, adversarial_target=adversarial_target)

    async def _get_seed_groups_for_run_async(self, *, request: RunScenarioRequest) -> ScenarioSeedGroupsInput | None:
        """
        Use the caller's seed groups, except that a run saved with a list or a generator resumes with that.

        Older runs have no saved launch body. The run API still accepts the caller's
        original configuration for those. Only a saved list or generator is read, so the rest of
        an older saved body does not block a run API continuation. The saved one wins,
        including when the caller omits ``seed_groups``, and different ones are
        rejected. On resume the scenario runs the seed groups stored with the run: the
        listed ones are not resolved against memory again, and none are generated again.

        Returns:
            ScenarioSeedGroupsInput | None: The seed groups for this run.

        Raises:
            SeedGroupSelectionError: If a resume request supplies a list or a generator other than the saved one,
                or other seed groups for a run saved with one.
            ScenarioRunConflictError: If the saved one is invalid or was saved before the rename.
        """
        if request.scenario_result_id is None:
            return request.seed_groups
        stored = await self._memory.get_scenario_result_header_async(scenario_result_id=request.scenario_result_id)
        raw_request = None if stored is None else stored.metadata.get(_LAUNCH_REQUEST_METADATA_KEY)
        if not isinstance(raw_request, dict):
            return request.seed_groups
        self._reject_pre_rename_selection(raw_request)
        try:
            raw_seed_groups = convert_saved_dataset_settings(raw_request, defaults=ScenarioDatasetSettings()).get(
                "seed_groups"
            )
            saved = (
                _SAVED_SEED_GROUPS_ADAPTER.validate_json(json.dumps(raw_seed_groups), strict=True)
                if isinstance(raw_seed_groups, list) or "generator" in (raw_seed_groups or {})
                else None
            )
        except ValueError as exc:
            raise ScenarioRunConflictError("The saved seed groups are invalid.") from exc
        if saved is None and not isinstance(request.seed_groups, (list, SeedGroupGenerationRequest)):
            return request.seed_groups
        if "seed_groups" in request.model_fields_set and request.seed_groups != saved:
            raise SeedGroupSelectionError(
                code="conflicting_mode",
                detail=(
                    "Resume runs the seed groups saved with the run. Omit seed_groups, or send the saved ones, to "
                    "continue the run."
                ),
            )
        return saved

    async def _drop_unused_writer_async(
        self, *, request: RunScenarioRequest, scenario_class: type[Scenario]
    ) -> RunScenarioRequest:
        """
        Leave out a resumed run's adversarial target if it only wrote the seed groups, so it needn't exist any more.

        Returns:
            RunScenarioRequest: The request, without the target when no attack of the run uses it.
        """
        if request.scenario_result_id is None or request.adversarial_target_name is None:
            return request
        metadata = ScenarioRegistry.get_registry_singleton().get_class_metadata(scenario_class)
        seed_groups = request.seed_groups
        generated = isinstance(seed_groups, SeedGroupGenerationRequest) or (
            metadata.generates_default_seed_groups
            and not (isinstance(seed_groups, SeedGroupQuery) and seed_groups.dataset_names)
        )
        stored = await self._memory.get_scenario_result_header_async(scenario_result_id=request.scenario_result_id)
        references = stored.metadata.get(_LAUNCH_REFERENCES_METADATA_KEY) if stored is not None else None
        if generated and isinstance(references, dict) and "adversarial_target_hash" not in references:
            return request.model_copy(update={"adversarial_target_name": None})
        return request

    @staticmethod
    def _reject_pre_rename_selection(raw_request: Mapping[str, Any]) -> None:
        """
        Refuse a saved launch whose exact list was stored under the field's earlier name.

        Restoring only today's fields would drop that list and run the scenario's default datasets.

        Raises:
            ScenarioRunConflictError: If the saved launch holds an exact list under the earlier name.
        """
        if raw_request.get(_PRE_RENAME_SELECTION_FIELD) is not None:
            raise ScenarioRunConflictError(
                "This run was saved with a list of seed groups in an earlier format and cannot be resumed or "
                "rerun. Start a new run and choose the seed groups again."
            )

    @staticmethod
    def _validate_initial_metadata(*, initial_metadata: Mapping[str, Any] | None) -> dict[str, Any]:
        """
        Copy caller metadata after protecting run-service-owned fields.

        Returns:
            dict[str, Any]: A detached mapping safe to merge into scenario metadata.

        Raises:
            ValueError: If the caller attempts to replace a reserved metadata key.
        """
        metadata = dict(initial_metadata or {})
        reserved = sorted(_RESERVED_INITIAL_METADATA_KEYS.intersection(metadata))
        if reserved:
            raise ValueError(f"Initial scenario metadata cannot set reserved keys: {', '.join(reserved)}")
        return metadata

    async def get_run_async(self, *, scenario_result_id: str) -> ScenarioRunSummary | None:
        """
        Get the current status of a scenario run by querying the database.

        Args:
            scenario_result_id: The scenario result ID.

        Returns:
            ScenarioRunSummary if found, None otherwise.
        """
        snapshot = self.snapshot_active_run(scenario_result_id=scenario_result_id)
        return await self.get_run_from_storage_async(
            scenario_result_id=scenario_result_id,
            active_error=snapshot.error,
            active_error_token=snapshot.error_token,
            queue_position=snapshot.queue_position,
            active_scenario_result_id=snapshot.active_scenario_result_id,
        )

    async def get_run_from_storage_async(
        self,
        *,
        scenario_result_id: str,
        active_error: str | None,
        active_error_token: ScenarioRunExecutionToken | None = None,
        queue_position: int | None = None,
        active_scenario_result_id: str | None = None,
    ) -> ScenarioRunSummary | None:
        """
        Build a run summary using database state plus an event-loop snapshot.

        Args:
            scenario_result_id: The scenario result ID.
            active_error: Error copied from the active asyncio task, if any.
            active_error_token: Execution that produced the error, if available.
            queue_position: Current 1-based waiting position, if queued.
            active_scenario_result_id: Currently executing scenario result ID.

        Returns:
            ScenarioRunSummary | None: The run summary when found.
        """
        return await self._build_response_async(
            scenario_result_id=scenario_result_id,
            active_error=active_error,
            active_error_token=active_error_token,
            queue_position=queue_position,
            active_scenario_result_id=active_scenario_result_id,
        )

    async def list_runs_async(
        self,
        *,
        scenario_names: Sequence[str] | None = None,
        statuses: Sequence[ScenarioRunState | str] | None = None,
        labels: Mapping[str, str | Sequence[str]] | None = None,
        operation_ids: Sequence[uuid.UUID] | None = None,
        reference_id: uuid.UUID | None = None,
        limit: int = 100,
        cursor: str | None = None,
        sort_by: Literal["created_at", "activity"] = "created_at",
    ) -> ScenarioRunListResponse:
        """
        List scenario runs in descending creation or activity order from the database.

        Args:
            scenario_names: Registered or persisted scenario names to match.
            statuses: Run states to match.
            labels: Labels with OR-within-key and AND-across-key semantics.
            operation_ids: Saved Operation IDs to match. Legacy runs that only carry an
                operation label never match.
            reference_id: Exact conversation, attack, finding, or scenario result ID.
            limit: Maximum number of runs to return.
            cursor: Opaque cursor from the previous page.
            sort_by: Sort by creation time or scenario activity time.

        Returns:
            ScenarioRunListResponse with runs.
        """
        normalized_names = sorted({name.strip() for name in scenario_names or [] if name.strip()})
        normalized_statuses = sorted(
            {
                status.value if isinstance(status, ScenarioRunState) else str(status).strip().upper()
                for status in statuses or []
                if str(status).strip()
            }
        )
        normalized_labels = normalize_label_filters(labels=labels)
        fingerprint_values: dict[str, Any] = {
            "scenario_names": normalized_names,
            "statuses": normalized_statuses,
            "labels": normalized_labels,
        }
        if operation_ids:
            fingerprint_values["operation_ids"] = [str(operation_id) for operation_id in operation_ids]
        if reference_id is not None:
            fingerprint_values["reference_id"] = str(reference_id)
        if sort_by != "created_at":
            fingerprint_values["sort_by"] = sort_by
        fingerprint = fingerprint_filters(filters=fingerprint_values)
        decoded_cursor = decode_keyset_cursor(cursor=cursor, fingerprint=fingerprint)
        after = (
            ScenarioHistoryKeysetCursor(
                timestamp=decoded_cursor.timestamp,
                scenario_result_id=decoded_cursor.identifier,
            )
            if decoded_cursor is not None
            else None
        )
        records, aggregates, has_more = await self._memory.get_scenario_run_history_page_async(
            scenario_names=normalized_names,
            statuses=normalized_statuses,
            labels=normalized_labels,
            operation_ids=operation_ids,
            reference_id=reference_id,
            cursor=after,
            limit=limit,
            sort_by=sort_by,
        )
        plans = {record.scenario_result_id: self._parse_history_plan(record=record) for record in records}
        aggregates = await self._recount_with_sdk_statistics_async(aggregates=aggregates, plans=plans)
        linked_ids = {record.operation_id for record in records if record.operation_id is not None}
        operation_names = (
            {
                operation.id: operation.name
                for operation in await self._memory.get_operations_async(operation_ids=list(linked_ids))
            }
            if linked_ids
            else {}
        )
        items = [
            self._build_history_summary(
                record=record,
                atomic_groups=plans[record.scenario_result_id],
                aggregate=aggregates.get(record.scenario_result_id)
                or ScenarioHistoryAggregate.empty(scenario_result_id=record.scenario_result_id),
                operation_name=operation_names.get(record.operation_id)
                if record.operation_id is not None
                else record.labels.get("operation"),
            )
            for record in records
        ]
        next_cursor = (
            encode_keyset_cursor(
                timestamp=items[-1].updated_at if sort_by == "activity" else records[-1].created_at,
                identifier=records[-1].scenario_result_id,
                fingerprint=fingerprint,
            )
            if has_more and records
            else None
        )
        return ScenarioRunListResponse(
            items=items,
            pagination=PaginationInfo(
                limit=limit,
                has_more=has_more,
                next_cursor=next_cursor,
                prev_cursor=cursor,
            ),
        )

    async def cancel_run_async(self, *, scenario_result_id: str) -> ScenarioRunSummary | None:
        """
        Cancel a running scenario.

        Args:
            scenario_result_id: The scenario result ID.

        Returns:
            Updated ScenarioRunSummary if found, None if not found.

        Raises:
            ValueError: If the run is already in a terminal state or not active.
        """
        header = await self._memory.get_scenario_result_header_async(scenario_result_id=scenario_result_id)
        if header is None:
            return None

        db_status = header.scenario_run_state
        if self._is_terminal_state(db_status):
            raise ValueError(f"Cannot cancel run in '{db_status}' state.")

        task: asyncio.Task[None] | None = None
        async with self._scheduler_lock:
            queued = next(
                (run for run in self._queued_runs if run.scenario_result_id == scenario_result_id),
                None,
            )
            if queued is not None:
                await self._memory.try_update_scenario_run_state_async(
                    scenario_result_id=scenario_result_id,
                    # A failed handoff can leave a queued run IN_PROGRESS, but it has no task until the retry starts it.
                    expected_states={ScenarioRunState.CREATED, ScenarioRunState.QUEUED, ScenarioRunState.IN_PROGRESS},
                    scenario_run_state=ScenarioRunState.CANCELLED,
                    error_message=_USER_CANCELLATION_REASON,
                    error_type="CancelledError",
                )
                self._queued_runs.remove(queued)
                self._queue_revision += 1
            elif self._active_scenario_result_id == scenario_result_id:
                active = self._active_tasks[scenario_result_id]
                active.cancellation_state = ScenarioRunState.CANCELLED
                active.cancellation_reason = _USER_CANCELLATION_REASON
                active.cancellation_error_type = "CancelledError"
                task = active.task
            else:
                latest = await self._memory.get_scenario_result_header_async(scenario_result_id=scenario_result_id)
                if latest is not None and self._is_terminal_state(latest.scenario_run_state):
                    raise ValueError(f"Cannot cancel run in '{latest.scenario_run_state}' state.")
                await self._memory.try_update_scenario_run_state_async(
                    scenario_result_id=scenario_result_id,
                    expected_states={
                        ScenarioRunState.CREATED,
                        ScenarioRunState.QUEUED,
                        ScenarioRunState.IN_PROGRESS,
                    },
                    scenario_run_state=ScenarioRunState.CANCELLED,
                    error_message=_USER_CANCELLATION_REASON,
                    error_type="CancelledError",
                )

        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        snapshot = self.snapshot_active_run(scenario_result_id=scenario_result_id)
        result = await self.get_run_from_storage_async(
            scenario_result_id=scenario_result_id,
            active_error=snapshot.error,
            active_error_token=snapshot.error_token,
            queue_position=snapshot.queue_position,
            active_scenario_result_id=snapshot.active_scenario_result_id,
        )
        if result is not None and result.status != ScenarioRunState.CANCELLED:
            raise ValueError(f"Cannot cancel run in '{result.status}' state.")
        return result

    def get_queue_snapshot(self) -> ScenarioQueueSnapshot:
        """
        Return the current in-process FIFO scheduler state.

        Returns:
            ScenarioQueueSnapshot: Active run and ordered waiting runs.
        """
        snapshot_at = datetime.now(UTC)
        active = None
        if self._active_scenario_result_id is not None:
            active_run = self._active_tasks.get(self._active_scenario_result_id)
            if active_run is not None:
                active = self._build_queue_entry(run=active_run, state=ScenarioRunState.IN_PROGRESS)
        queued = [
            self._build_queue_entry(run=run, state=ScenarioRunState.QUEUED, position=position)
            for position, run in enumerate(self._queued_runs, start=1)
        ]
        return ScenarioQueueSnapshot(
            revision=self._queue_revision,
            snapshot_at=snapshot_at,
            active=active,
            queued=queued,
        )

    async def reconcile_interrupted_runs_async(self) -> int:
        """
        Mark scheduler-managed local rows failed when executable objects were lost.

        Shared and unknown memory backends are intentionally non-destructive because
        another process may still own their runs. File-backed SQLite assumes one
        scheduler process has exclusive ownership of that database file.

        Returns:
            int: Number of reconciled rows.
        """
        if not isinstance(self._memory, SQLiteMemory):
            logger.info(
                "Skipping interrupted Scenario run reconciliation for shared or unsupported %s memory.",
                type(self._memory).__name__,
            )
            return 0

        states = (ScenarioRunState.CREATED, ScenarioRunState.QUEUED, ScenarioRunState.IN_PROGRESS)
        after_id = None
        reconciled = 0
        while True:
            interrupted, has_more = await self._memory.get_scenario_run_state_page_async(
                states=states, after_id=after_id, limit=500
            )
            for result in interrupted:
                header = await self._memory.get_scenario_result_header_async(
                    scenario_result_id=result.scenario_result_id
                )
                if header is None or header.metadata.get(_SCHEDULER_METADATA_KEY) != _SCHEDULER_METADATA_VALUE:
                    continue
                await self._memory.update_scenario_run_state_async(
                    scenario_result_id=result.scenario_result_id,
                    scenario_run_state=ScenarioRunState.FAILED,
                    error_message=_RESTART_INTERRUPTION_REASON,
                    error_type=_INTERRUPTED_ERROR_TYPE,
                )
                reconciled += 1
            if not has_more:
                return reconciled
            if not interrupted:
                raise RuntimeError(
                    "Scenario run state projection reported another page without returning a cursor row."
                )
            after_id = interrupted[-1].scenario_result_id

    async def shutdown_async(self) -> None:
        """Stop scheduling and terminalize active and queued runs for process shutdown."""
        self.stop_admission()
        task: asyncio.Task[None] | None = None
        retry_tasks: list[asyncio.Task[None]] = []
        errors: list[Exception] = []
        async with self._launch_lock:
            async with self._scheduler_lock:
                retry_tasks = list(self._handoff_retry_tasks)
                queued = list(self._queued_runs)
                self._queued_runs.clear()
                if queued:
                    self._queue_revision += 1
                for run in queued:
                    try:
                        await self._memory.update_scenario_run_state_async(
                            scenario_result_id=run.scenario_result_id,
                            scenario_run_state=ScenarioRunState.FAILED,
                            error_message=_SHUTDOWN_INTERRUPTION_REASON,
                            error_type=_INTERRUPTED_ERROR_TYPE,
                        )
                    except Exception as exc:
                        errors.append(exc)
                if self._active_scenario_result_id is not None:
                    active = self._active_tasks[self._active_scenario_result_id]
                    active.cancellation_state = ScenarioRunState.FAILED
                    active.cancellation_reason = _SHUTDOWN_INTERRUPTION_REASON
                    active.cancellation_error_type = _INTERRUPTED_ERROR_TYPE
                    task = active.task
                    if task is None or task.done():
                        try:
                            await self._memory.update_scenario_run_state_async(
                                scenario_result_id=active.scenario_result_id,
                                scenario_run_state=ScenarioRunState.FAILED,
                                error_message=_SHUTDOWN_INTERRUPTION_REASON,
                                error_type=_INTERRUPTED_ERROR_TYPE,
                            )
                        except Exception as exc:
                            errors.append(exc)
                        self._active_scenario_result_id = None
                        self._release_completed_task(scenario_result_id=active.scenario_result_id)
                        self._queue_revision += 1
        if self._abandoned_prepare_tasks:
            await asyncio.gather(*self._abandoned_prepare_tasks, return_exceptions=True)
        errors.extend(self._preparation_errors)
        self._preparation_errors.clear()
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                errors.append(exc)
        for retry_task in retry_tasks:
            retry_task.cancel()
        if retry_tasks:
            await asyncio.gather(*retry_tasks, return_exceptions=True)
        if errors:
            raise ExceptionGroup("Failed to persist one or more scenario shutdown transitions.", errors)

    async def _enqueue_run_async(self, *, scheduled: _ActiveTask) -> None:
        """Atomically enqueue a persisted initialized run or start it immediately."""
        async with self._scheduler_lock:
            if self._stopping:
                await self._memory.try_update_scenario_run_state_async(
                    scenario_result_id=scheduled.scenario_result_id,
                    expected_states={ScenarioRunState.CREATED, ScenarioRunState.IN_PROGRESS},
                    scenario_run_state=ScenarioRunState.FAILED,
                    error_message=_SHUTDOWN_INTERRUPTION_REASON,
                    error_type=_INTERRUPTED_ERROR_TYPE,
                )
                return
            scheduled_ids = {
                *(run.scenario_result_id for run in self._queued_runs),
                *self._active_tasks.keys(),
            }
            if scheduled.scenario_result_id in scheduled_ids:
                raise ValueError(f"Scenario run '{scheduled.scenario_result_id}' is already scheduled.")
            self._terminal_errors.pop(scheduled.scenario_result_id, None)
            if self._active_scenario_result_id is None:
                await self._start_scheduled_run_locked_async(scheduled=scheduled)
                return
            await self._memory.update_scenario_run_state_and_metadata_fields_async(
                scenario_result_id=scheduled.scenario_result_id,
                scenario_run_state=ScenarioRunState.QUEUED,
                metadata_fields={
                    _SCHEDULER_METADATA_KEY: _SCHEDULER_METADATA_VALUE,
                    SCENARIO_RUN_STARTED_AT_METADATA_KEY: None,
                },
            )
            self._queued_runs.append(scheduled)
            self._queue_revision += 1

    async def _start_scheduled_run_locked_async(self, *, scheduled: _ActiveTask) -> None:
        """Start one run while the scheduler lock guarantees exclusive ownership."""
        scheduled.started_at = datetime.now(UTC)
        execution_token = ScenarioRunExecutionToken(token=uuid.uuid4().hex)
        scheduled.execution_token = execution_token
        await self._memory.update_scenario_run_state_and_metadata_fields_async(
            scenario_result_id=scheduled.scenario_result_id,
            scenario_run_state=ScenarioRunState.IN_PROGRESS,
            metadata_fields={
                _SCHEDULER_METADATA_KEY: _SCHEDULER_METADATA_VALUE,
                SCENARIO_RUN_STARTED_AT_METADATA_KEY: scheduled.started_at.isoformat(),
                **execution_token.to_metadata(),
            },
        )
        self._launch_scheduled_run_locked(scheduled=scheduled)

    def _launch_scheduled_run_locked(self, *, scheduled: _ActiveTask) -> None:
        """Make a run persisted as IN_PROGRESS the active run and create its execution task."""
        self._active_scenario_result_id = scheduled.scenario_result_id
        self._active_tasks[scheduled.scenario_result_id] = scheduled
        # A queued run starts from the previous run's handoff, so give it its own admitted caller.
        scheduled.task = asyncio.create_task(
            self._execute_run_async(scenario_result_id=scheduled.scenario_result_id),
            context=caller_principal_context(scheduled.caller_principal),
        )
        self._queue_revision += 1

    async def _handoff_scheduler_async(self, *, scenario_result_id: str) -> None:
        """Release one terminal active run and start the next valid queued run once."""
        async with self._scheduler_lock:
            if self._active_scenario_result_id != scenario_result_id:
                return
            if self._stopping:
                self._active_scenario_result_id = None
                self._release_completed_task(scenario_result_id=scenario_result_id)
                self._queue_revision += 1
                return
            while self._queued_runs:
                next_run = self._queued_runs[0]
                persisted = await self._memory.get_scenario_result_header_async(
                    scenario_result_id=next_run.scenario_result_id
                )
                if persisted is not None and self._is_start_persisted(run=next_run, persisted=persisted):
                    self._launch_scheduled_run_locked(scheduled=next_run)
                elif persisted is None or persisted.scenario_run_state != ScenarioRunState.QUEUED:
                    self._queued_runs.popleft()
                    self._queue_revision += 1
                    continue
                else:
                    await self._start_scheduled_run_locked_async(scheduled=next_run)
                self._queued_runs.popleft()
                self._release_completed_task(scenario_result_id=scenario_result_id)
                return
            self._active_scenario_result_id = None
            self._release_completed_task(scenario_result_id=scenario_result_id)
            self._queue_revision += 1

    @staticmethod
    def _is_start_persisted(*, run: _ActiveTask, persisted: ScenarioResult) -> bool:
        """
        Check whether an earlier handoff attempt saved this run's start before reporting a failure.

        Returns:
            bool: True if the row is IN_PROGRESS with the start time this scheduler wrote for the run.
        """
        return (
            run.started_at is not None
            and persisted.scenario_run_state == ScenarioRunState.IN_PROGRESS
            and ScenarioRunService._load_started_at(scenario_result=persisted) == run.started_at
        )

    def _release_completed_task(self, *, scenario_result_id: str) -> None:
        """Release executable state while retaining bounded terminal error evidence."""
        completed = self._active_tasks.pop(scenario_result_id, None)
        if completed is None or completed.error is None:
            return
        self._terminal_errors[scenario_result_id] = (completed.error, completed.execution_token)
        self._terminal_errors.move_to_end(scenario_result_id)
        while len(self._terminal_errors) > _MAX_TERMINAL_ERRORS:
            self._terminal_errors.popitem(last=False)

    def _schedule_handoff_retry(self, *, scenario_result_id: str) -> None:
        """Retry a failed terminal handoff without permitting another active run."""
        retry_task = asyncio.create_task(self._retry_handoff_async(scenario_result_id=scenario_result_id))
        self._handoff_retry_tasks.add(retry_task)
        retry_task.add_done_callback(self._handoff_retry_tasks.discard)

    def _schedule_terminalization_retry(self, *, active: _ActiveTask) -> None:
        """Retry cancellation persistence before releasing the active slot."""
        retry_task = asyncio.create_task(self._retry_terminalization_async(active=active))
        self._handoff_retry_tasks.add(retry_task)
        retry_task.add_done_callback(self._handoff_retry_tasks.discard)

    def _can_retry_active_run(self, *, scenario_result_id: str) -> bool:
        """Return whether retry work may continue for the active run."""
        return not self._stopping and self._active_scenario_result_id == scenario_result_id

    async def _retry_handoff_async(self, *, scenario_result_id: str) -> None:
        """Retry scheduler handoff with bounded exponential delay until it succeeds or shutdown begins."""
        delay = _SCHEDULER_RETRY_INITIAL_SECONDS
        while self._can_retry_active_run(scenario_result_id=scenario_result_id):
            await asyncio.sleep(delay)
            try:
                await self._handoff_scheduler_async(scenario_result_id=scenario_result_id)
            except Exception:
                logger.exception("Scenario scheduler handoff retry failed for %s.", scenario_result_id)
                delay = min(delay * 2, _SCHEDULER_RETRY_MAX_SECONDS)
            else:
                return

    async def _retry_terminalization_async(self, *, active: _ActiveTask) -> None:
        """Retry a failed cancellation transition, then perform the terminal handoff."""
        delay = _SCHEDULER_RETRY_INITIAL_SECONDS
        while self._can_retry_active_run(scenario_result_id=active.scenario_result_id):
            await asyncio.sleep(delay)
            try:
                async with self._scheduler_lock:
                    if not self._can_retry_active_run(scenario_result_id=active.scenario_result_id):
                        return
                    await self._memory.try_update_scenario_run_state_async(
                        scenario_result_id=active.scenario_result_id,
                        expected_states={ScenarioRunState.CREATED, ScenarioRunState.IN_PROGRESS},
                        scenario_run_state=active.cancellation_state,
                        error_message=active.cancellation_reason,
                        error_type=active.cancellation_error_type,
                        expected_metadata_fields=(
                            active.execution_token.to_metadata() if active.execution_token is not None else None
                        ),
                    )
                    if not active.retain_error_on_terminalization:
                        active.error = None
                await self._handoff_scheduler_async(scenario_result_id=active.scenario_result_id)
            except Exception:
                logger.exception(
                    "Scenario terminal transition retry failed for %s.",
                    active.scenario_result_id,
                )
                delay = min(delay * 2, _SCHEDULER_RETRY_MAX_SECONDS)
            else:
                return

    async def _complete_handoff_async(self, *, scenario_result_id: str) -> None:
        """Complete terminal handoff even if the execution task is cancelled while waiting for the scheduler lock."""
        handoff_task = asyncio.create_task(self._handoff_scheduler_async(scenario_result_id=scenario_result_id))
        self._handoff_retry_tasks.add(handoff_task)
        handoff_task.add_done_callback(self._handoff_retry_tasks.discard)
        try:
            await asyncio.shield(handoff_task)
        except asyncio.CancelledError:
            try:
                await handoff_task
            except asyncio.CancelledError:
                return
            except Exception:
                logger.exception("Scenario scheduler handoff failed for %s; retrying.", scenario_result_id)
                if not self._stopping:
                    self._schedule_handoff_retry(scenario_result_id=scenario_result_id)
        except Exception:
            logger.exception("Scenario scheduler handoff failed for %s; retrying.", scenario_result_id)
            if not self._stopping:
                self._schedule_handoff_retry(scenario_result_id=scenario_result_id)

    @staticmethod
    def _build_queue_entry(
        *,
        run: _ActiveTask,
        state: ScenarioRunState,
        position: int | None = None,
    ) -> ScenarioQueueEntry:
        """
        Map event-loop scheduler state to the canonical queue DTO.

        Returns:
            ScenarioQueueEntry: Canonical active or queued entry.
        """
        if run.created_at is None or run.enqueued_at is None:
            raise RuntimeError(f"Scenario run '{run.scenario_result_id}' has incomplete queue timestamps.")
        return ScenarioQueueEntry(
            scenario_result_id=run.scenario_result_id,
            scenario_name=run.scenario_name,
            scenario_registry_name=run.scenario_registry_name,
            created_at=run.created_at,
            enqueued_at=run.enqueued_at,
            started_at=run.started_at,
            state=state,
            position=position,
        )

    @staticmethod
    def _is_terminal_state(state: ScenarioRunState) -> bool:
        """Return whether a scenario state is terminal."""
        return state in (ScenarioRunState.COMPLETED, ScenarioRunState.FAILED, ScenarioRunState.CANCELLED)

    async def _run_initializers_async(self, *, request: RunScenarioRequest) -> None:
        """
        Validate and execute initializers specified in the request.

        Every initializer is built before any runs, so a request naming an unknown or finding-fields
        initializer is rejected before anything changes.

        Args:
            request: The run request containing initializer names and args.

        Raises:
            ValueError: If an initializer name is not found in the registry, or an initializer sets the
                deployment's finding fields, which only setup from ``.pyrit_conf`` may do.
            SavedEntryLaunchConflictError: If an initializer would replace a saved entry.
        """
        if not request.initializers:
            return

        initializer_registry = await run_legacy_sync_async(InitializerRegistry.get_registry_singleton)
        # Setup code runs as the server, like startup: it sees only shared entries, so it can't build a
        # shared component on the caller's private target.
        with caller_principal_scope(None):
            await self._run_named_initializers_async(request=request, initializer_registry=initializer_registry)

    async def _run_named_initializers_async(
        self, *, request: RunScenarioRequest, initializer_registry: InitializerRegistry
    ) -> None:
        """
        Build the request's initializers, then execute them in order.

        Args:
            request: The run request containing initializer names and args.
            initializer_registry: The registry that builds the initializers.

        Raises:
            ValueError: If an initializer name is not found in the registry, or an initializer sets the
                deployment's finding fields.
            SavedEntryLaunchConflictError: If an initializer would replace a saved entry.
        """
        instances: list[tuple[str, PyRITInitializer]] = []
        for initializer_name in request.initializers or []:
            initializer_params = (request.initializer_args or {}).get(initializer_name)
            try:
                instance = await run_legacy_sync_async(
                    initializer_registry.create_and_configure, initializer_name, initializer_params=initializer_params
                )
            except KeyError as e:
                raise ValueError(f"Initializer not found: {e}") from None
            if isinstance(instance, FindingsInitializer):
                raise ValueError(
                    f"Initializer '{initializer_name}' sets the deployment's finding fields, so it can run only "
                    "from .pyrit_conf, not for one scenario run."
                )
            instances.append((initializer_name, instance))
        for initializer_name, instance in instances:
            # The registries refuse to replace a saved entry or a user's private entry; the record also
            # catches a refusal that the script itself caught, which would leave that entry in its place.
            with record_saved_entry_refusals() as refusals, registration_origin(RegistryEntryOrigin.TEMPORARY):
                try:
                    await instance.initialize_async()
                except SavedEntryReplacementError as error:
                    refusals.append((error.kind, error.name))
                except PrivateEntryReplacementError as error:
                    refusals.append((PRIVATE_ENTRY_REFUSAL_KIND, error.name))
                except Exception as error:
                    # A script can wrap the refusal in an error of its own; the clash is still why it stopped.
                    if refusals:
                        raise self._saved_entry_conflict(
                            initializer_name=initializer_name, refusals=refusals
                        ) from error
                    raise
            if refusals:
                raise self._saved_entry_conflict(initializer_name=initializer_name, refusals=refusals)

    @staticmethod
    def _saved_entry_conflict(
        *, initializer_name: str, refusals: list[tuple[str, str]]
    ) -> SavedEntryLaunchConflictError:
        """
        Describe the saved entries, and names private entries use, that a launch script would have replaced.

        Args:
            initializer_name (str): The launch script's name.
            refusals (list[tuple[str, str]]): The kind and name of each refused entry; the kind is
                ``PRIVATE_ENTRY_REFUSAL_KIND`` for a name a user's private entry uses.

        Returns:
            SavedEntryLaunchConflictError: The error to raise.
        """
        unique = list(dict.fromkeys(refusals))
        saved = [(kind, name) for kind, name in unique if kind != PRIVATE_ENTRY_REFUSAL_KIND]
        private = [name for kind, name in unique if kind == PRIVATE_ENTRY_REFUSAL_KIND]
        reasons: list[str] = []
        if saved:
            entries = ", ".join(f"{kind.removesuffix('s')} '{name}'" for kind, name in saved)
            reasons.append(f"The launch script '{initializer_name}' would replace the saved {entries}.")
        if private:
            names = ", ".join(f"'{name}'" for name in private)
            reasons.append(
                f"The launch script '{initializer_name}' can't register {names} because the names are in use "
                "by private entries until the server restarts."
            )
        return SavedEntryLaunchConflictError(f"{' '.join(reasons)} Leave that script out of the launch.")

    async def _initialize_scenario_async(
        self,
        *,
        request: RunScenarioRequest,
        init_kwargs: dict[str, Any],
        initial_metadata: Mapping[str, Any] | None = None,
    ) -> ScenarioRunner:
        """
        Build the scenario and prepare its run via the registry.

        Delegates the full create + set-parameters + prepare lifecycle to
        ``ScenarioRegistry.create_and_prepare_runner_async`` so the registry owns
        scenario creation and preparation. The run-specific common parameters
        are resolved before this method and forwarded as ``init_kwargs``.
        The saved launch record retains the effective concurrency so resume does
        not depend on its current default.

        Args:
            request: The run request (for scenario_name, scenario_params, and
                scenario_result_id).
            init_kwargs: The resolved common parameters to set on the scenario.
            initial_metadata: Internal caller-owned metadata persisted with a
                fresh scenario result.

        Returns:
            The prepared ``ScenarioRunner``, ready to run.
        """
        scenario_registry = ScenarioRegistry.get_registry_singleton()
        scenario_class = scenario_registry.get_class(request.scenario_name)
        declared = scenario_class.supported_parameters()
        declared_names = {parameter.name for parameter in declared}
        launch_request = request.model_dump(mode="json", include=set(_LAUNCH_REQUEST_FIELDS))
        policy_parameter = next(
            (parameter for parameter in declared if parameter.name == "incompatible_technique_policy"),
            None,
        )
        policy = (
            resolve_declared_params(
                declared=[policy_parameter],
                raw_args={
                    "incompatible_technique_policy": (request.scenario_params or {}).get(
                        "incompatible_technique_policy"
                    )
                },
                owner=f"Scenario '{request.scenario_name}'",
            )["incompatible_technique_policy"]
            if policy_parameter is not None
            else None
        )
        if policy_parameter is not None:
            launch_request["incompatible_technique_policy"] = (
                policy or scenario_class.INCOMPATIBLE_TECHNIQUE_POLICY
            ).value
        if "max_concurrency" in declared_names:
            merged_args = {**(request.scenario_params or {}), **init_kwargs}
            launch_request["max_concurrency"] = resolve_declared_params(
                declared=[parameter for parameter in declared if parameter.name == "max_concurrency"],
                raw_args={"max_concurrency": merged_args.get("max_concurrency")},
                owner=f"Scenario '{request.scenario_name}'",
            )["max_concurrency"]
        elif "max_concurrency" not in request.model_fields_set:
            launch_request["max_concurrency"] = None
        if launch_request["include_baseline"] is None and "include_baseline" in declared_names:
            baseline_parameter = next(
                (parameter for parameter in declared if parameter.name == "include_baseline"),
                None,
            )
            baseline = (
                resolve_declared_params(
                    declared=[baseline_parameter],
                    raw_args={"include_baseline": (request.scenario_params or {}).get("include_baseline")},
                    owner=f"Scenario '{request.scenario_name}'",
                )["include_baseline"]
                if baseline_parameter is not None
                else None
            )
            launch_request["include_baseline"] = (
                baseline if baseline is not None else scenario_class.BASELINE_ATTACK_POLICY.value == "enabled"
            )
        return await scenario_registry.create_and_prepare_runner_async(
            request.scenario_name,
            scenario_params=request.scenario_params or {},
            scenario_result_id=request.scenario_result_id or None,
            constructor_kwargs=self._configuration_resolver.resolve_constructor_kwargs(
                scenario_class=scenario_class,
                objective_scorer=request.objective_scorer,
            ),
            configuration_metadata=partial(
                self._resolved_role_metadata,
                expected_references=(initial_metadata or {}).get("scenario_expected_role_references_v1"),
            ),
            defer_dataset_preparation=request.prepare_in_background and not request.scenario_result_id,
            initial_metadata={
                **(initial_metadata or {}),
                _SCHEDULER_METADATA_KEY: _SCHEDULER_METADATA_VALUE,
                _LAUNCH_REQUEST_METADATA_KEY: launch_request,
            },
            **init_kwargs,
        )

    @staticmethod
    def _resolved_role_metadata(
        scenario: Scenario,
        *,
        expected_references: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        # The library's launch raises any readiness issue; this records only the roles it binds.
        references = {
            f"{binding.role}_hash": binding.identifier.hash
            for binding in scenario.readiness_checker.check_targets_and_scorers().bindings
        }
        if expected_references is not None and references != expected_references:
            raise ScenarioRunConflictError(
                "The scan dependencies changed after preflight or since the saved run. Review a new configuration."
            )
        return {_LAUNCH_REFERENCES_METADATA_KEY: references}

    async def _execute_run_async(self, *, scenario_result_id: str) -> None:
        """
        Execute a scenario run (background task entry point).

        Loads the datasets of a run that was saved before they were stored. The runner then prepares it.

        Terminal handoff releases executable objects. Bounded error evidence is
        retained separately for later status polling.

        Args:
            scenario_result_id: The scenario result ID for this run.
        """
        active = self._active_tasks[scenario_result_id]
        assert active.runner is not None
        handoff_ready = True

        try:
            with override_default_adversarial_target(active.adversarial_target):
                if active.prepare_datasets:
                    await ScenarioRegistry.load_missing_datasets_async(active.runner.scenario)
                await active.runner.run_async()

        except asyncio.CancelledError:
            expected_metadata_fields = (
                active.execution_token.to_metadata() if active.execution_token is not None else None
            )
            try:
                updated = await self._memory.try_update_scenario_run_state_async(
                    scenario_result_id=scenario_result_id,
                    expected_states={ScenarioRunState.CREATED, ScenarioRunState.IN_PROGRESS},
                    scenario_run_state=active.cancellation_state,
                    error_message=active.cancellation_reason,
                    error_type=active.cancellation_error_type,
                    expected_metadata_fields=expected_metadata_fields,
                )
                if not updated and active.cancellation_state != ScenarioRunState.CANCELLED:
                    # Scenario.run_async may already have stored CANCELLED.
                    # Match it atomically so a concurrent continuation is not overwritten.
                    await self._memory.try_update_scenario_run_state_async(
                        scenario_result_id=scenario_result_id,
                        expected_states={ScenarioRunState.CANCELLED},
                        scenario_run_state=active.cancellation_state,
                        error_message=active.cancellation_reason,
                        error_type=active.cancellation_error_type,
                        expected_metadata_fields=expected_metadata_fields,
                    )
            except Exception as exc:
                handoff_ready = False
                active.error = str(exc)
                if not self._stopping:
                    self._schedule_terminalization_retry(active=active)
                raise
            logger.info("Scenario run %s stopped in state %s.", scenario_result_id, active.cancellation_state.value)

        except Exception as e:
            error_message = summarize_exception(e)
            active.error = error_message
            active.cancellation_state = ScenarioRunState.FAILED
            active.cancellation_reason = error_message
            active.cancellation_error_type = type(e).__name__
            active.retain_error_on_terminalization = True
            expected_metadata_fields = (
                active.execution_token.to_metadata() if active.execution_token is not None else None
            )
            try:
                await self._memory.try_update_scenario_run_state_async(
                    scenario_result_id=scenario_result_id,
                    expected_states={ScenarioRunState.CREATED, ScenarioRunState.IN_PROGRESS},
                    scenario_run_state=ScenarioRunState.FAILED,
                    error_message=error_message,
                    error_type=type(e).__name__,
                    expected_metadata_fields=expected_metadata_fields,
                )
            except Exception:
                handoff_ready = False
                if not self._stopping:
                    self._schedule_terminalization_retry(active=active)
                logger.exception("Failed to persist terminal state for scenario run %s.", scenario_result_id)
            logger.exception(f"Scenario run {scenario_result_id} failed: {e}")

        finally:
            if handoff_ready:
                await self._complete_handoff_async(scenario_result_id=scenario_result_id)

    async def _build_response_async(
        self,
        *,
        scenario_result_id: str,
        active_error: str | None,
        queue_position: int | None,
        active_scenario_result_id: str | None,
        active_error_token: ScenarioRunExecutionToken | None = None,
    ) -> ScenarioRunSummary | None:
        """
        Build a ScenarioRunResponse by querying the database and merging active task state.

        Args:
            scenario_result_id: The scenario result ID.
            active_error: Error copied from the active asyncio task, if any.
            active_error_token: Execution that produced the error, if available.
            queue_position: Current 1-based waiting position, if queued.
            active_scenario_result_id: Currently executing scenario result ID.

        Returns:
            ScenarioRunResponse if found in the database, None otherwise.
        """
        results = await self._memory.get_scenario_results_async(scenario_result_ids=[scenario_result_id])
        if not results:
            return None
        if active_error_token is not None and any(
            results[0].metadata.get(key) != value for key, value in active_error_token.to_metadata().items()
        ):
            active_error = None
        return await self._build_response_from_db_async(
            scenario_result=results[0],
            active_error=active_error,
            queue_position=queue_position,
            active_scenario_result_id=active_scenario_result_id,
        )

    async def _build_response_from_db_async(
        self,
        *,
        scenario_result: ScenarioResult,
        active_error: str | None = None,
        queue_position: int | None = None,
        active_scenario_result_id: str | None = None,
    ) -> ScenarioRunSummary:
        error_results = (
            await self._memory.get_attack_results_async(
                scenario_result_id=str(scenario_result.id),
                outcome=AttackOutcome.ERROR,
            )
            if not scenario_result.error_message and scenario_result.scenario_run_state == ScenarioRunState.FAILED
            else []
        )
        return self._build_run_summary(
            scenario_result=scenario_result,
            error_results=error_results,
            active_error=active_error,
            queue_position=queue_position,
            active_scenario_result_id=active_scenario_result_id,
        )

    def _build_run_summary(
        self,
        *,
        scenario_result: ScenarioResult,
        error_results: Sequence[AttackResult],
        active_error: str | None = None,
        queue_position: int | None = None,
        active_scenario_result_id: str | None = None,
    ) -> ScenarioRunSummary:
        """
        Build a ScenarioRunResponse from a database ScenarioResult, merged with active task info.

        Args:
            scenario_result: A ScenarioResult retrieved from CentralMemory.
            error_results: Failed attack results used when the scenario has no stored error message.
            active_error: Error copied from the active asyncio task, if any.
            queue_position: Current 1-based waiting position, if queued.
            active_scenario_result_id: Currently executing scenario result ID.

        Returns:
            The API response model.
        """
        scenario_result_id = str(scenario_result.id)
        status = scenario_result.scenario_run_state

        # Primary source: DB-persisted error fields
        error = scenario_result.error_message
        error_type = scenario_result.error_type

        # Historical attack errors remain after a successful resume; only use them for failed runs.
        if not error and status == ScenarioRunState.FAILED:
            error_ars = error_results
            if error_ars:
                error = error_ars[0].error_message
                error_type = error_ars[0].error_type

        # Fallback: in-memory error for in-flight tasks where DB hasn't been updated yet. A run that completed has none,
        # even if loading its result failed afterwards.
        if not error and status != ScenarioRunState.COMPLETED:
            error = active_error

        terminal = status in (
            ScenarioRunState.COMPLETED,
            ScenarioRunState.FAILED,
            ScenarioRunState.CANCELLED,
        )
        try:
            plan = self._load_run_plan(scenario_result=scenario_result)
        except (ValidationError, ValueError):
            logger.warning(
                "Scenario run %s has invalid persisted plan metadata; using legacy run detail fields.",
                scenario_result_id,
            )
            plan = None

        # Build result fields from DB (always computed so in-progress runs show progress)
        overall_counts = self._progress_read_model.calculate_progress_counts(
            scenario_result=scenario_result,
            plan=plan,
        )
        total_attacks = overall_counts.planned if overall_counts.planned is not None else overall_counts.completed
        completed_attacks = overall_counts.completed
        objective_achieved_rate = overall_counts.success_percentage or 0
        successful_attacks = overall_counts.succeeded
        techniques_used = (
            list(dict.fromkeys(group.technique_label for group in plan.atomic_groups))
            if plan is not None
            else scenario_result.get_techniques_used()
        )
        target, datasets_used, scenario_parameters = self._safe_run_metadata(
            scenario_identifier=getattr(scenario_result, "scenario_identifier", None)
        )

        # Surface per-attack errors and retry pressure regardless of overall run status:
        # a COMPLETED scenario can still hide errored objectives or rate-limit retries.
        failed_attacks: list[AttackErrorSummary] = []
        attack_retries: list[AttackRetrySummary] = []
        overload_events: deque[Any] = deque(maxlen=_MAX_OVERLOAD_EVENTS)
        execution_ids = select_execution_attack_result_ids(scenario_result, plan=plan, use_saved_plan=False)
        for atomic_attack_name, results in scenario_result.attack_results.items():
            for attack_result in results:
                if str(attack_result.attack_result_id) not in execution_ids:
                    continue
                retries = getattr(attack_result, "total_retries", 0)

                retry_events = getattr(attack_result, "retry_events", None)
                if isinstance(retry_events, list) and retry_events:
                    overload_events.extend(retry_events)
                    truncated_retries = retry_events[:100]
                    retries_truncated = len(retry_events) > 100
                    total_r = max(0, retries) if isinstance(retries, int) else len(retry_events)
                    attack_retries.append(
                        AttackRetrySummary(
                            attack_result_id=str(attack_result.attack_result_id),
                            atomic_attack_name=atomic_attack_name,
                            total_retries=total_r,
                            retries=truncated_retries,
                            retries_truncated=retries_truncated,
                        )
                    )

                if attack_result.outcome == AttackOutcome.ERROR:
                    failed_attacks.append(
                        AttackErrorSummary(
                            atomic_attack_name=atomic_attack_name,
                            objective=attack_result.objective,
                            error_type=attack_result.error_type,
                            error_message=attack_result.error_message,
                            total_retries=max(0, retries) if isinstance(retries, int) else 0,
                            attack_result_id=str(attack_result.attack_result_id),
                        )
                    )
        total_retries = overall_counts.retries

        updated_at = scenario_result.creation_time
        if terminal and scenario_result.completion_time is not None:
            updated_at = scenario_result.completion_time

        return ScenarioRunSummary(
            scenario_result_id=scenario_result_id,
            scenario_name=scenario_result.scenario_name,
            scenario_registry_name=plan.scenario_registry_name if plan else None,
            scenario_version=scenario_result.scenario_version,
            status=status,
            dataset_preparation_pending=ScenarioDatasetPreparation.is_pending(metadata=scenario_result.metadata),
            created_at=scenario_result.creation_time,
            started_at=self._load_started_at(scenario_result=scenario_result),
            updated_at=updated_at,
            error=error,
            error_type=error_type,
            techniques_used=techniques_used,
            total_attacks=total_attacks,
            completed_attacks=completed_attacks,
            objective_achieved_rate=objective_achieved_rate,
            failed_attacks=failed_attacks,
            attack_retries=attack_retries,
            total_retries=total_retries,
            labels=scenario_result.labels,
            completed_at=scenario_result.completion_time if terminal else None,
            pyrit_version=(
                scenario_result.pyrit_version
                if isinstance(getattr(scenario_result, "pyrit_version", None), str)
                else None
            ),
            target=target,
            datasets_used=datasets_used,
            scenario_parameters=scenario_parameters,
            planned_total_available=plan is not None,
            successful_attacks=successful_attacks,
            error_attacks=len(failed_attacks),
            queue_position=queue_position,
            active_scenario_result_id=active_scenario_result_id,
            overload_summaries=self._build_overload_summaries(retry_events=overload_events),
            producer_counts=overall_counts.producer_counts,
            seed_group_draw=self._load_seed_group_draw_report(scenario_result=scenario_result),
        )

    @staticmethod
    def _parse_history_plan(*, record: ScenarioHistoryRunRecord) -> list[ScenarioRunPlanAtomicGroup] | None:
        """
        Validate the compact persisted run plan projected onto one history row.

        Returns:
            list[ScenarioRunPlanAtomicGroup] | None: Planned atomic groups, or None when the
                run has no plan or the persisted plan cannot identify units unambiguously.
        """
        if record.plan_atomic_groups is None:
            return None
        try:
            atomic_groups, _ = parse_plan_identity(
                raw_atomic_groups=record.plan_atomic_groups, raw_seed_map=record.plan_seed_id_map
            )
            return atomic_groups
        except ValueError:
            logger.warning(
                "Scenario run %s has an incomplete persisted plan; using legacy history totals.",
                record.scenario_result_id,
            )
            return None

    @staticmethod
    def _history_dataset_preparation_pending(*, record: ScenarioHistoryRunRecord) -> bool:
        """
        Read whether one history row's run has not finished preparing its datasets.

        A row whose stored state is malformed, including a JSON null, is logged and reported as pending
        so History still lists every run but offers no Resume for it. Detail and progress reads raise.

        Returns:
            bool: True if the run recorded pending or malformed preparation; False if it recorded none.
        """
        if not record.dataset_preparation_present:
            return False
        try:
            stored = record.dataset_preparation
            if stored is None:
                # The container projection reads a stored JSON null, and any scalar on SQL Server, as None.
                raise ValueError("dataset-preparation state is not an object")
            if isinstance(stored, str):
                stored = json.loads(stored)
            return ScenarioDatasetPreparation.is_pending(metadata={ScenarioDatasetPreparation.METADATA_KEY: stored})
        except ValueError as error:
            logger.warning(
                "Run %s has malformed dataset-preparation state; reporting it as not resumable: %s",
                record.scenario_result_id,
                error,
            )
            return True

    async def _recount_with_sdk_statistics_async(
        self,
        *,
        aggregates: dict[str, ScenarioHistoryAggregate],
        plans: Mapping[str, list[ScenarioRunPlanAtomicGroup] | None],
        max_deltas: int | None = None,
    ) -> dict[str, ScenarioHistoryAggregate]:
        """
        Recount runs the history aggregate can't resolve with the shared statistics.

        Attempts identified only by their atomic identifier's seeds need the logical seed group derived
        from those seeds, and the history aggregate does not read atomic identifiers. Those runs are loaded
        and counted the same way as run detail, so the history list never disagrees with it.

        Returns:
            dict[str, ScenarioHistoryAggregate]: The aggregates, with flagged runs recounted.
        """
        run_ids = [run_id for run_id, aggregate in aggregates.items() if aggregate.needs_sdk_statistics]
        if not run_ids:
            return aggregates
        recounted = dict(aggregates)
        for run_id in run_ids:
            cursor: AttackResultKeysetCursor | None = None
            all_summaries: list[ScenarioAttemptSeedSummary] = []
            while True:
                remaining_limit = min(500, max_deltas - len(all_summaries)) if max_deltas is not None else 500
                if remaining_limit <= 0:
                    break
                page, has_more = await self._memory.get_scenario_recount_summaries_async(
                    scenario_result_id=run_id,
                    cursor=cursor,
                    limit=remaining_limit,
                )
                all_summaries.extend(page)
                if not has_more or not page or (max_deltas is not None and len(all_summaries) >= max_deltas):
                    break
                cursor = AttackResultKeysetCursor(
                    timestamp=page[-1].timestamp, attack_result_id=page[-1].attack_result_id
                )

            saved_plan: ScenarioRunPlan | None = None
            header = await self._memory.get_scenario_result_header_async(scenario_result_id=run_id)
            if header is not None:
                try:
                    saved_plan = self._load_run_plan(scenario_result=header)
                except (ValidationError, ValueError):
                    logger.warning(
                        "Scenario run %s has an invalid saved run plan; recounting as legacy run.",
                        run_id,
                    )
            plan_lookup = ScenarioPlanLookup.from_plan(plan=saved_plan)
            attempts = [summary.to_scenario_attempt(plan_lookup=plan_lookup) for summary in all_summaries]
            run_counts = count_scenario_run(
                attempts=attempts, atomic_groups=saved_plan.atomic_groups if saved_plan is not None else None
            )
            overall = run_counts.overall

            is_truncated = max_deltas is not None and len(all_summaries) >= max_deltas
            raw_total_errors = (
                aggregates[run_id].raw_total_errors
                if is_truncated
                else sum(1 for d in all_summaries if d.outcome == AttackOutcome.ERROR)
            )
            raw_total_retries = (
                aggregates[run_id].raw_total_retries
                if is_truncated
                else ScenarioProgressReadModel.total_retry_pressure(
                    attempts_per_unit=Counter(a.unit for a in attempts).values(),
                    persisted_retries=(d.total_retries for d in all_summaries),
                )
            )
            raw_retrying_attacks_count = (
                aggregates[run_id].raw_retrying_attacks_count
                if is_truncated
                else sum(1 for d in all_summaries if d.has_retries or d.total_retries > 0)
            )
            merged_group_counts = {**aggregates[run_id].group_counts, **run_counts.atomic_groups}

            recounted[run_id] = replace(
                aggregates[run_id],
                unit_count=overall.completed,
                completed_units=overall.completed,
                successful_units=overall.succeeded,
                error_attempts=overall.errors,
                total_retries=overall.retries,
                outcome_successes=overall.outcomes.successes if overall.outcomes else 0,
                outcome_failures=overall.outcomes.failures if overall.outcomes else 0,
                outcome_errors=overall.outcomes.errors if overall.outcomes else 0,
                outcome_undetermined=overall.outcomes.undetermined if overall.outcomes else 0,
                raw_total_errors=raw_total_errors,
                raw_total_retries=raw_total_retries,
                raw_retrying_attacks_count=raw_retrying_attacks_count,
                group_counts=merged_group_counts,
                target_facing_attempts=overall.producer_counts.target_facing.attempts,
                target_facing_error_attempts=overall.producer_counts.target_facing.errors,
                target_facing_retries=overall.producer_counts.target_facing.retries,
                orchestration_attempts=overall.producer_counts.orchestration.attempts,
                orchestration_error_attempts=overall.producer_counts.orchestration.errors,
                orchestration_retries=overall.producer_counts.orchestration.retries,
                unknown_role_attempts=overall.producer_counts.unknown.attempts,
                unknown_role_error_attempts=overall.producer_counts.unknown.errors,
                unknown_role_retries=overall.producer_counts.unknown.retries,
            )
        return recounted

    def _build_history_summary(
        self,
        *,
        record: ScenarioHistoryRunRecord,
        atomic_groups: list[ScenarioRunPlanAtomicGroup] | None,
        aggregate: ScenarioHistoryAggregate,
        operation_name: str | None = None,
    ) -> ScenarioRunListItem:
        """
        Map lightweight persisted history projections to the public summary DTO.

        Returns:
            ScenarioRunListItem: Safe, aggregated history summary.
        """
        if atomic_groups is not None:
            atomic_groups = self._enrich_legacy_group_techniques(
                atomic_groups=atomic_groups,
                scenario_name=record.scenario_registry_name,
            )
        scenario_identifier = None
        try:
            scenario_identifier = ScenarioIdentifier.from_component_identifier(
                ComponentIdentifier.model_validate(
                    {**record.scenario_identifier, "pyrit_version": record.pyrit_version}
                )
            )
        except (ValidationError, ValueError):
            logger.warning(
                "Scenario run %s has invalid persisted identifier metadata; using legacy history fields.",
                record.scenario_result_id,
            )
        target, datasets_used, scenario_parameters = self._safe_run_metadata(scenario_identifier=scenario_identifier)
        if target is None and record.objective_target_identifier:
            try:
                target = self._safe_target_metadata(
                    target_identifier=TargetIdentifier.from_component_identifier(
                        ComponentIdentifier.model_validate(record.objective_target_identifier)
                    )
                )
            except ValidationError:
                logger.warning(
                    "Scenario run %s has invalid persisted target metadata; omitting the target summary.",
                    record.scenario_result_id,
                )
        scorer = self._safe_scorer_metadata(
            scorer_identifier=scenario_identifier.objective_scorer if scenario_identifier is not None else None
        )
        scorer_error = None
        if scorer is None and record.objective_scorer_identifier:
            try:
                scorer = self._safe_scorer_metadata(
                    scorer_identifier=ScorerIdentifier.from_component_identifier(
                        ComponentIdentifier.model_validate(record.objective_scorer_identifier)
                    )
                )
            except ValidationError as exc:
                scorer_error = self._describe_validation_error(error=exc)
                logger.warning(
                    "Scenario run %s has invalid persisted scorer metadata: %s",
                    record.scenario_result_id,
                    scorer_error,
                )

        planned_total = (
            len({(group.id, seed_group_id) for group in atomic_groups for seed_group_id in group.seed_group_ids})
            if atomic_groups is not None
            else aggregate.unit_count
        )
        completed = aggregate.completed_units
        successful = aggregate.successful_units
        status = ScenarioRunState(record.status)
        terminal = status in (
            ScenarioRunState.COMPLETED,
            ScenarioRunState.FAILED,
            ScenarioRunState.CANCELLED,
        )
        timestamps = [record.created_at]
        if aggregate.latest_attempt_timestamp is not None:
            timestamps.append(aggregate.latest_attempt_timestamp)
        if terminal and record.completed_at is not None:
            timestamps.append(record.completed_at)
        techniques = (
            list(dict.fromkeys(group.technique_label for group in atomic_groups))
            if atomic_groups is not None
            else list(aggregate.atomic_attack_names)
        )
        from pyrit.models import ScenarioProducerCategoryCounts, ScenarioProducerCounts

        producer_counts = ScenarioProducerCounts(
            target_facing=ScenarioProducerCategoryCounts(
                attempts=aggregate.target_facing_attempts,
                errors=aggregate.target_facing_error_attempts,
                retries=aggregate.target_facing_retries,
            ),
            orchestration=ScenarioProducerCategoryCounts(
                attempts=aggregate.orchestration_attempts,
                errors=aggregate.orchestration_error_attempts,
                retries=aggregate.orchestration_retries,
            ),
            unknown=ScenarioProducerCategoryCounts(
                attempts=aggregate.unknown_role_attempts,
                errors=aggregate.unknown_role_error_attempts,
                retries=aggregate.unknown_role_retries,
            ),
        )
        return ScenarioRunListItem(
            scenario_result_id=record.scenario_result_id,
            scenario_name=record.scenario_name,
            scenario_registry_name=record.scenario_registry_name,
            scenario_version=record.scenario_version,
            status=status,
            dataset_preparation_pending=self._history_dataset_preparation_pending(record=record),
            created_at=record.created_at,
            started_at=record.started_at,
            updated_at=max(timestamps),
            error=record.error_message,
            error_type=record.error_type,
            techniques_used=techniques,
            total_attacks=planned_total if atomic_groups is not None or planned_total else None,
            completed_attacks=completed,
            objective_achieved_rate=success_percentage(succeeded=successful, completed=completed) or 0,
            total_retries=aggregate.total_retries,
            labels=record.labels,
            operation_id=record.operation_id,
            operation_name=operation_name,
            completed_at=record.completed_at if terminal else None,
            pyrit_version=record.pyrit_version,
            target=target,
            scorer=scorer,
            scorer_error=scorer_error,
            datasets_used=datasets_used,
            scenario_parameters=scenario_parameters,
            planned_total_available=atomic_groups is not None,
            successful_attacks=successful,
            error_attacks=aggregate.error_attempts,
            attack_details_available=False,
            producer_counts=producer_counts,
        )

    @staticmethod
    def _load_seed_group_draw_report(*, scenario_result: ScenarioResult) -> SeedGroupDrawReport | None:
        """
        Load what the run's draw kept and skipped.

        Returns:
            SeedGroupDrawReport | None: The report, or None for a list and for runs saved without one.
        """
        report = scenario_result.metadata.get(SEED_GROUP_DRAW_METADATA_KEY)
        return None if report is None else SeedGroupDrawReport.model_validate(report)

    @staticmethod
    def _load_started_at(*, scenario_result: ScenarioResult) -> datetime | None:
        """
        Load the persisted aware execution start timestamp from scenario metadata.

        Returns:
            datetime | None: The execution start, or None for legacy or invalid metadata.
        """
        raw_value = (getattr(scenario_result, "metadata", None) or {}).get(SCENARIO_RUN_STARTED_AT_METADATA_KEY)
        if raw_value is None:
            return None
        try:
            started_at = _STARTED_AT_ADAPTER.validate_python(raw_value)
        except ValidationError:
            return None
        return started_at if started_at.tzinfo is not None else None

    @staticmethod
    def _identifier_techniques(scenario_identifier: ScenarioIdentifier | None) -> list[str]:
        """
        Read techniques when legacy persisted metadata has an identifier.

        Returns:
            list[str]: Stored techniques or an empty list.
        """
        return list(scenario_identifier.techniques or []) if scenario_identifier is not None else []

    @staticmethod
    def _safe_run_metadata(
        *,
        scenario_identifier: ScenarioIdentifier | None,
    ) -> tuple[ScenarioTargetSummary | None, list[str], dict[str, Any]]:
        """
        Project canonical identifiers to an allow-listed, secret-free API shape.

        Returns:
            tuple[ScenarioTargetSummary | None, list[str], dict[str, Any]]:
                Safe target, datasets, and scenario parameters.
        """
        if scenario_identifier is None:
            return None, [], {}

        target = ScenarioRunService._safe_target_metadata(target_identifier=scenario_identifier.objective_target)
        return (
            target,
            list(scenario_identifier.datasets or []),
            ScenarioRunService._safe_scenario_parameters(parameters=dict(scenario_identifier.params)),
        )

    @staticmethod
    def _build_overload_summaries(*, retry_events: Sequence[Any]) -> list[ScenarioOverloadSummary]:
        """
        Aggregate bounded HTTP overload evidence by component role.

        Returns:
            list[ScenarioOverloadSummary]: Most recently affected roles first.
        """
        aggregates: dict[str, dict[str, Any]] = {}
        for event in retry_events:
            status_code = getattr(event, "status_code", None)
            if not isinstance(status_code, int) or (status_code != 429 and not 500 <= status_code <= 599):
                continue
            role = str(getattr(event, "component_role", "") or "unknown")
            timestamp = getattr(event, "timestamp", None)
            if not isinstance(timestamp, datetime):
                continue
            aggregate = aggregates.setdefault(
                role,
                {
                    "count": 0,
                    "rate_limit_count": 0,
                    "server_error_count": 0,
                    "status_codes": set(),
                    "latest_timestamp": timestamp,
                },
            )
            aggregate["count"] += 1
            aggregate["rate_limit_count"] += status_code == 429
            aggregate["server_error_count"] += 500 <= status_code <= 599
            aggregate["status_codes"].add(status_code)
            aggregate["latest_timestamp"] = max(aggregate["latest_timestamp"], timestamp)
        ordered = sorted(
            aggregates.items(),
            key=lambda item: item[1]["latest_timestamp"],
            reverse=True,
        )[:_MAX_OVERLOAD_ROLES]
        return [
            ScenarioOverloadSummary(
                component_role=role,
                count=aggregate["count"],
                rate_limit_count=aggregate["rate_limit_count"],
                server_error_count=aggregate["server_error_count"],
                status_codes=sorted(aggregate["status_codes"]),
                latest_timestamp=aggregate["latest_timestamp"],
            )
            for role, aggregate in ordered
        ]

    @staticmethod
    def _safe_target_metadata(*, target_identifier: TargetIdentifier | None) -> ScenarioTargetSummary | None:
        """
        Project a target identifier to the secret-free public shape.

        Returns:
            ScenarioTargetSummary | None: Safe target metadata when available.
        """
        if target_identifier is None:
            return None
        return ScenarioTargetSummary(
            target_type=target_identifier.class_name,
            endpoint=ScenarioRunService._safe_endpoint(target_identifier.endpoint),
            model_name=target_identifier.model_name or target_identifier.underlying_model_name,
            identifier_hash=target_identifier.hash,
        )

    @staticmethod
    def _describe_validation_error(*, error: ValidationError) -> str:
        """
        Summarize a validation failure by field location and message, without echoing persisted values.

        Returns:
            str: One ``location: message`` clause per validation error.
        """
        return "; ".join(
            f"{'.'.join(str(part) for part in detail['loc']) or 'identifier'}: {detail['msg']}"
            for detail in error.errors(include_input=False, include_url=False)
        )

    @staticmethod
    def _safe_scorer_metadata(*, scorer_identifier: ScorerIdentifier | None) -> ScenarioScorerSummary | None:
        """
        Project a scorer identifier to the secret-free public shape.

        Returns:
            ScenarioScorerSummary | None: Safe scorer metadata when available.
        """
        if scorer_identifier is None:
            return None
        return ScenarioScorerSummary(
            scorer_type=scorer_identifier.class_name,
            display_type=format_scorer_type(scorer_identifier),
            identifier_hash=scorer_identifier.hash,
        )

    @staticmethod
    def _safe_scenario_parameters(*, parameters: dict[str, Any]) -> dict[str, Any]:
        """
        Return only explicitly approved, JSON-safe scenario configuration fields.

        Returns:
            dict[str, Any]: Allow-listed scenario parameters with sensitive keys removed.
        """
        filtered = filter_sensitive_fields(parameters)
        return {
            key: value
            for key, value in filtered.items()
            if key in _SAFE_SCENARIO_PARAMETER_NAMES
            and (
                value is None
                or isinstance(value, (bool, int, float, str))
                or (
                    isinstance(value, list)
                    and all(item is None or isinstance(item, (bool, int, float, str)) for item in value)
                )
            )
        }

    @staticmethod
    def _safe_endpoint(endpoint: str | None) -> str | None:
        """
        Remove endpoint credentials, query parameters, and fragments.

        Returns:
            str | None: Sanitized endpoint.
        """
        if not endpoint:
            return None
        parsed = urlsplit(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return None
        host = parsed.hostname or ""
        try:
            port = parsed.port
        except ValueError:
            port = None
        if port is not None:
            host = f"{host}:{port}"
        return urlunsplit((parsed.scheme, host, "", "", ""))

    def _get_active_task(self, *, scenario_result_id: str) -> _ActiveTask | None:
        """Return executable state for an active run."""
        active = self._active_tasks.get(scenario_result_id)
        if (
            active is not None
            and active.task is not None
            and active.task.done()
            and self._active_scenario_result_id != scenario_result_id
        ):
            self._release_completed_task(scenario_result_id=scenario_result_id)
            return None
        return active

    def snapshot_active_run(self, *, scenario_result_id: str) -> _ActiveRunSnapshot:
        """
        Copy live run state before storage awaits can change it.

        Returns:
            _ActiveRunSnapshot: An immutable copy of the active state.
        """
        active_scenario_result_id = self._active_scenario_result_id
        queue_position = next(
            (
                position
                for position, queued in enumerate(self._queued_runs, start=1)
                if queued.scenario_result_id == scenario_result_id
            ),
            None,
        )
        active = self._get_active_task(scenario_result_id=scenario_result_id)
        if active is None:
            error, error_token = self._terminal_errors.get(scenario_result_id, (None, None))
            return _ActiveRunSnapshot(
                error=error,
                error_token=error_token,
                queue_position=queue_position,
                active_scenario_result_id=active_scenario_result_id,
            )
        active_group_ids = tuple(sorted(active.runner.active_atomic_group_ids)) if active.runner is not None else ()
        return _ActiveRunSnapshot(
            error=active.error,
            error_token=active.execution_token,
            active_group_ids=active_group_ids,
            executions=active.runner.active_executions if active.runner is not None else (),
            queue_position=queue_position,
            active_scenario_result_id=active_scenario_result_id,
        )

    def find_live_attack(self, *, attack_result_id: str) -> LiveAttack | None:
        """
        Find an attack that an active scan is still running.

        Returns:
            LiveAttack | None: The running attack and its scan, or None when no active scan is running it
                or it has not started an objective conversation yet.
        """
        for scenario_result_id in list(self._active_tasks):
            snapshot = self.snapshot_active_run(scenario_result_id=scenario_result_id)
            for execution in snapshot.executions:
                if execution.attack_result_id == attack_result_id:
                    return LiveAttack.from_execution(scenario_result_id=scenario_result_id, execution=execution)
        return None

    def _load_run_plan(self, *, scenario_result: ScenarioResult) -> ScenarioRunPlan | None:
        """
        Load a validated plan from scenario metadata.

        Returns:
            ScenarioRunPlan | None: The stored plan, or None for a legacy row.
        """
        metadata = getattr(scenario_result, "metadata", None)
        raw_plan = (metadata or {}).get(SCENARIO_RUN_PLAN_METADATA_KEY)
        if raw_plan is None:
            return None
        plan = ScenarioRunPlan.model_validate(raw_plan)
        atomic_groups = self._enrich_legacy_group_techniques(
            atomic_groups=plan.atomic_groups,
            scenario_name=plan.scenario_registry_name,
        )
        return plan.model_copy(update={"atomic_groups": atomic_groups})

    def _enrich_legacy_group_techniques(
        self,
        *,
        atomic_groups: list[ScenarioRunPlanAtomicGroup],
        scenario_name: str | None,
    ) -> list[ScenarioRunPlanAtomicGroup]:
        """
        Recover technique metadata for legacy groups in full plans and compact history projections.

        Returns:
            list[ScenarioRunPlanAtomicGroup]: The original groups or copies with recovered technique metadata.
        """
        if scenario_name is None or all(group.technique_name for group in atomic_groups):
            return atomic_groups

        technique_summaries = self._get_scenario_technique_summaries(scenario_name=scenario_name)
        if not technique_summaries:
            return atomic_groups

        candidate_names = sorted(technique_summaries, key=len, reverse=True)
        enriched_groups: list[ScenarioRunPlanAtomicGroup] = []
        for group in atomic_groups:
            technique_name = group.technique_name
            # A baseline runs no technique, even when its display group shares a technique's name.
            if technique_name is None and group.kind != ScenarioRunPlanGroupKind.BASELINE:
                technique_name = next(
                    (
                        candidate
                        for candidate in candidate_names
                        if group.display_group == candidate
                        or group.atomic_attack_name == candidate
                        or group.atomic_attack_name.startswith(f"{candidate}_")
                        or group.atomic_attack_name.startswith(f"{candidate}__")
                    ),
                    None,
                )
            summary = technique_summaries.get(technique_name) if technique_name else None
            enriched_groups.append(
                group.model_copy(
                    update={
                        "technique_name": technique_name,
                        "description": group.description or (summary.description if summary else None),
                        "tags": group.tags or (list(summary.tags) if summary else []),
                    }
                )
            )
        return enriched_groups

    def _get_scenario_technique_summaries(
        self,
        *,
        scenario_name: str,
    ) -> dict[str, ScenarioTechniqueSummary]:
        """
        Get cached technique metadata without materializing unrelated scenarios.

        Returns:
            dict[str, ScenarioTechniqueSummary]: Technique metadata keyed by name.
        """
        from pyrit.registry import AttackTechniqueRegistry

        revision = AttackTechniqueRegistry.get_registry_singleton().catalog_revision
        if getattr(self, "_technique_metadata_revision", None) != revision:
            self._technique_metadata_cache.clear()
            self._technique_metadata_revision = revision
        cached = self._technique_metadata_cache.get(scenario_name)
        if cached is not None:
            return cached

        registry = ScenarioRegistry.get_registry_singleton()
        if scenario_name not in registry:
            summaries: dict[str, ScenarioTechniqueSummary] = {}
        else:
            scenario_class = registry.get_class(scenario_name)
            metadata = registry.get_class_metadata(scenario_class)
            summaries = {summary.name: summary for summary in metadata.technique_summaries}
        self._technique_metadata_cache[scenario_name] = summaries
        return summaries

    async def get_run_progress_async(
        self,
        *,
        scenario_result_id: str,
        since: str | None,
        limit: int,
    ) -> ScenarioRunProgress | None:
        """
        Snapshot live state and return compact incremental progress.

        Returns:
            ScenarioRunProgress | None: Compact progress when the run exists.
        """
        snapshot = self.snapshot_active_run(scenario_result_id=scenario_result_id)
        progress = await self.get_run_progress_from_storage_async(
            scenario_result_id=scenario_result_id,
            since=since,
            limit=limit,
            active_group_ids=snapshot.active_group_ids,
            queue_position=snapshot.queue_position,
            active_scenario_result_id=snapshot.active_scenario_result_id,
        )
        if progress is not None and not self._is_terminal_state(progress.run.status):
            progress.active_conversations = self._active_conversations(
                snapshot=snapshot, scenario_result_id=scenario_result_id
            )
        return progress

    @staticmethod
    def _active_conversations(
        *, snapshot: _ActiveRunSnapshot, scenario_result_id: str
    ) -> list[ScenarioActiveConversation]:
        conversations: list[ScenarioActiveConversation] = []
        for execution in snapshot.executions:
            identifier = execution.atomic_attack_identifier
            attribution = execution.attribution
            conversation_id = execution.current_conversation_id
            if attribution is None or attribution.parent_id != scenario_result_id or conversation_id is None:
                continue
            conversations.append(
                ScenarioActiveConversation(
                    attack_result_id=execution.attack_result_id,
                    conversation_id=conversation_id,
                    conversation_ids=list(execution.conversation_ids),
                    atomic_attack_name=attribution.parent_collection,
                    seed_group_id=attribution.seed_group_id,
                    objective=execution.objective,
                    started_at=execution.started_at,
                    technique_details=ScenarioProgressReadModel._build_attack_technique_details(
                        technique_identifier=identifier.attack_technique
                    )
                    if identifier is not None and identifier.attack_technique is not None
                    else None,
                    seed_identifiers=[
                        ScenarioProgressReadModel._build_component_identity(component_identifier=seed)
                        for seed in identifier.seed_identifiers
                    ]
                    if identifier is not None
                    else [],
                )
            )
        return conversations

    async def get_run_progress_from_storage_async(
        self,
        *,
        scenario_result_id: str,
        since: str | None,
        limit: int,
        active_group_ids: Sequence[str],
        queue_position: int | None = None,
        active_scenario_result_id: str | None = None,
    ) -> ScenarioRunProgress | None:
        """Return compact database progress using a previously captured live-state snapshot."""
        header_result = await self._memory.get_scenario_result_header_async(scenario_result_id=scenario_result_id)
        if header_result is None:
            return None

        preparing = ScenarioDatasetPreparation.is_pending(metadata=header_result.metadata)
        try:
            plan = self._load_run_plan(scenario_result=header_result)
        except (ValidationError, ValueError):
            logger.warning(
                "Scenario run %s has invalid persisted plan metadata; treating the plan as unavailable.",
                scenario_result_id,
            )
            plan = None
        plan_complete = plan is not None
        cursor, cursor_is_live = self._decode_progress_cursor(since=since, scenario_result_id=scenario_result_id)
        terminal = header_result.scenario_run_state in (
            ScenarioRunState.COMPLETED,
            ScenarioRunState.FAILED,
            ScenarioRunState.CANCELLED,
        )
        if terminal and cursor_is_live:
            # Concurrent attacks may save a result after a later-stamped one, so a cursor issued while
            # the run was live can be past results saved since. Every result is saved before the run
            # stops, so a stopped run answers that cursor from its first result; clients merge by ID.
            cursor = None
        objective_scorer_identifier = header_result.objective_scorer_identifier
        if not isinstance(objective_scorer_identifier, ComponentIdentifier):
            objective_scorer_identifier = None
        progress_snapshot = await self._progress_read_model.get_snapshot_async(
            scenario_result_id=scenario_result_id,
            plan=plan,
            plan_complete=plan_complete,
            active_group_ids=active_group_ids,
            terminal=terminal,
            objective_scorer_identifier=objective_scorer_identifier,
            # Results read after a preparing header may belong to the plan preparation is
            # about to save; report none so the caller's cursor stays put and its next poll
            # receives that plan.
            max_deltas=0 if preparing else None,
        )
        progress = self._build_progress_response(
            header_result=header_result,
            plan=plan,
            progress_snapshot=progress_snapshot,
            scenario_result_id=scenario_result_id,
            since=since,
            limit=limit,
            cursor=cursor,
            terminal=terminal,
            queue_position=queue_position,
            active_scenario_result_id=active_scenario_result_id,
            preparing=preparing,
        )
        progress.recorded_conversations = self._recorded_conversations(header_result)
        if header_result.operation_id is not None:
            operations = await self._memory.get_operations_async(operation_ids=[header_result.operation_id])
            progress.run.operation_name = operations[0].name if operations else None
        return progress

    def _build_progress_response(
        self,
        *,
        header_result: ScenarioResult,
        plan: ScenarioRunPlan | None,
        progress_snapshot: ScenarioProgressSnapshot,
        scenario_result_id: str,
        since: str | None,
        limit: int,
        cursor: AttackResultKeysetCursor | None,
        terminal: bool,
        queue_position: int | None,
        active_scenario_result_id: str | None,
        preparing: bool = False,
    ) -> ScenarioRunProgress:
        if len(progress_snapshot.deltas) != len(progress_snapshot.results):
            raise ValueError("Scenario progress deltas and results have different lengths.")
        overload_events: deque[Any] = deque(maxlen=_MAX_OVERLOAD_EVENTS)

        for delta in progress_snapshot.deltas:
            overload_events.extend(delta.retry_events)
        # Use binary search to locate the bookmark in results sorted by timestamp and ID.
        start = (
            bisect_right(
                progress_snapshot.deltas,
                (cursor.timestamp, uuid.UUID(cursor.attack_result_id)),
                key=lambda delta: (delta.timestamp, uuid.UUID(delta.attack_result_id)),
            )
            if cursor is not None
            else 0
        )
        end = start + limit
        deltas = progress_snapshot.deltas[start:end]
        results = list(progress_snapshot.results[start:end])
        has_more = end < len(progress_snapshot.deltas)
        response_plan = progress_snapshot.plan if since is None and not preparing else None
        next_cursor = (
            self._encode_progress_cursor(scenario_result_id=scenario_result_id, delta=deltas[-1], live=not terminal)
            if deltas
            else since
        )
        scenario_identifier = header_result.scenario_identifier
        target, datasets_used, scenario_parameters = self._safe_run_metadata(scenario_identifier=scenario_identifier)
        if plan is not None:
            techniques_used = list(dict.fromkeys(group.technique_label for group in plan.atomic_groups))
        else:
            techniques_used = self._identifier_techniques(scenario_identifier)
        scenario_identity = ScenarioProgressReadModel._build_component_identity(
            component_identifier=project_behavioral_identity(scenario_identifier, identifier_type=ScenarioIdentifier)
        )
        scenario_identity.parameters = filter_sensitive_fields(scenario_identity.parameters)
        return ScenarioRunProgress(
            run=ScenarioProgressHeader(
                dataset_preparation_pending=preparing,
                scenario_result_id=scenario_result_id,
                scenario_name=header_result.scenario_name,
                scenario_registry_name=plan.scenario_registry_name if plan else None,
                scenario_version=header_result.scenario_version,
                status=header_result.scenario_run_state,
                created_at=header_result.creation_time,
                started_at=self._load_started_at(scenario_result=header_result),
                completed_at=header_result.completion_time if terminal else None,
                error=header_result.error_message,
                error_type=header_result.error_type,
                pyrit_version=header_result.pyrit_version,
                target=target,
                techniques_used=techniques_used,
                datasets_used=datasets_used,
                scenario_parameters=scenario_parameters,
                labels=header_result.labels,
                operation_id=header_result.operation_id,
                description=header_result.scenario_description or None,
                scenario_identity=scenario_identity,
                queue_position=queue_position,
                active_scenario_result_id=active_scenario_result_id,
                overload_summaries=self._build_overload_summaries(retry_events=overload_events),
                seed_group_draw=self._load_seed_group_draw_report(scenario_result=header_result),
            ),
            plan=response_plan,
            results=results,
            summary=progress_snapshot.summary,
            next_cursor=next_cursor,
            has_more=has_more,
            plan_complete=plan is not None,
        )

    @staticmethod
    def _encode_progress_cursor(
        *, scenario_result_id: str, delta: ScenarioAttackResultDelta, live: bool = False
    ) -> str:
        payload: dict[str, Any] = {
            "v": 1,
            "run": scenario_result_id,
            "timestamp": delta.timestamp.isoformat(),
            "attack_result_id": delta.attack_result_id,
        }
        if live:
            payload["live"] = True
        return base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")

    @staticmethod
    def _decode_progress_cursor(
        *,
        since: str | None,
        scenario_result_id: str,
    ) -> tuple[AttackResultKeysetCursor | None, bool]:
        """
        Decode a progress cursor.

        Returns:
            tuple[AttackResultKeysetCursor | None, bool]: The keyset position, and whether it was
                issued while the run was live.

        Raises:
            ValueError: If the cursor is malformed or belongs to another run.
        """
        if since is None:
            return None, False
        try:
            padded = since + "=" * (-len(since) % 4)
            payload = json.loads(base64.urlsafe_b64decode(padded).decode())
        except Exception as exc:
            raise ValueError("Malformed scenario progress cursor.") from exc
        if not isinstance(payload, dict):
            raise ValueError("Malformed scenario progress cursor.")
        if payload.get("v") != 1 or payload.get("run") != scenario_result_id:
            raise ValueError("Cursor does not belong to this scenario run.")
        try:
            timestamp = datetime.fromisoformat(payload["timestamp"])
            attack_result_id = str(uuid.UUID(payload["attack_result_id"]))
        except Exception as exc:
            raise ValueError("Malformed scenario progress cursor.") from exc
        if timestamp.tzinfo is None:
            raise ValueError("Cursor timestamp must include a timezone.")
        live = payload.get("live") is True
        return AttackResultKeysetCursor(timestamp=timestamp, attack_result_id=attack_result_id), live

    async def _get_hierarchy_aggregate_async(
        self, *, scenario_result_id: str, plan: ScenarioRunPlan | None
    ) -> ScenarioHistoryAggregate:
        """
        Read exact shared run statistics independently of the selected hierarchy page.

        Returns:
            ScenarioHistoryAggregate: The same aggregate used by saved-run history.
        """
        aggregates = await self._memory.get_scenario_history_aggregates_async(
            scenario_result_ids=[scenario_result_id],
            plan_scenario_ids=[scenario_result_id] if plan is not None else [],
        )
        aggregates = await self._recount_with_sdk_statistics_async(
            aggregates=aggregates,
            plans={scenario_result_id: plan.atomic_groups if plan is not None else None},
        )
        return aggregates[scenario_result_id]

    @staticmethod
    def _hierarchy_counts(*, aggregate: ScenarioHistoryAggregate, planned: int | None) -> ScenarioProgressCounts:
        """
        Present the shared aggregate without choosing a second counting population.

        Returns:
            ScenarioProgressCounts: Exact logical counts, outcomes, and producer diagnostics.
        """
        return ScenarioProgressCounts(
            planned=planned,
            completed=aggregate.completed_units,
            succeeded=aggregate.successful_units,
            success_percentage=success_percentage(
                succeeded=aggregate.successful_units, completed=aggregate.completed_units
            ),
            errors=aggregate.error_attempts,
            retries=aggregate.total_retries,
            producer_counts=ScenarioProducerCounts(
                target_facing=ScenarioProducerCategoryCounts(
                    attempts=aggregate.target_facing_attempts,
                    errors=aggregate.target_facing_error_attempts,
                    retries=aggregate.target_facing_retries,
                ),
                orchestration=ScenarioProducerCategoryCounts(
                    attempts=aggregate.orchestration_attempts,
                    errors=aggregate.orchestration_error_attempts,
                    retries=aggregate.orchestration_retries,
                ),
                unknown=ScenarioProducerCategoryCounts(
                    attempts=aggregate.unknown_role_attempts,
                    errors=aggregate.unknown_role_error_attempts,
                    retries=aggregate.unknown_role_retries,
                ),
            ),
            outcomes=compute_outcome_statistics(
                {
                    AttackOutcome.SUCCESS: aggregate.outcome_successes,
                    AttackOutcome.FAILURE: aggregate.outcome_failures,
                    AttackOutcome.ERROR: aggregate.outcome_errors,
                    AttackOutcome.UNDETERMINED: aggregate.outcome_undetermined,
                }
            ),
        )

    async def _load_hierarchy_preview_async(
        self, *, scenario_result_id: str, roots: Sequence[ScenarioAttackResultDelta], max_nodes: int
    ) -> list[ScenarioAttackResultDelta]:
        """
        Resolve only the bounded preview's descendants in breadth-first batches.

        Returns:
            list[ScenarioAttackResultDelta]: Roots and saved descendants, never more than the node budget.
        """
        deltas = {delta.attack_result_id: delta for delta in roots}
        queried_ids = set(deltas)
        frontier = list(roots)
        for _ in range(10):
            if not frontier or len(deltas) >= max_nodes:
                break
            pending = (
                child_id
                for delta in frontier
                for child_id in self._progress_read_model._read_child_attack_result_ids(
                    attack_metadata=delta.attack_metadata
                )[:500]
            )
            batch: list[str] = []
            batch_limit = min(500, max_nodes - len(deltas))
            for child_id in pending:
                if child_id in queried_ids:
                    continue
                queried_ids.add(child_id)
                batch.append(child_id)
                if len(batch) >= batch_limit:
                    break
            if not batch:
                break
            frontier = list(
                await self._memory.get_scenario_attack_result_deltas_by_ids_async(
                    scenario_result_id=scenario_result_id, attack_result_ids=batch
                )
            )
            deltas.update((child.attack_result_id, child) for child in frontier)
        return list(deltas.values())

    async def get_run_hierarchy_async(
        self,
        *,
        scenario_result_id: str,
        max_nodes: int = 1000,
        cursor: str | None = None,
    ) -> ScenarioHierarchyProjection | None:
        """
        Get the bounded result hierarchy projection for a scenario run.

        Args:
            scenario_result_id: The persisted scenario run ID.
            max_nodes: Maximum nodes to assemble in the hierarchy tree.
            cursor: Optional continuation for the ascending page of true roots.

        Returns:
            ScenarioHierarchyProjection | None: The hierarchy projection, or None if the run does not exist.
        """
        header_result = await self._memory.get_scenario_result_header_async(scenario_result_id=scenario_result_id)
        if header_result is None:
            return None

        try:
            plan = self._load_run_plan(scenario_result=header_result)
        except (ValidationError, ValueError):
            logger.warning(
                "Scenario run %s has invalid persisted plan metadata; treating the plan as unavailable.",
                scenario_result_id,
            )
            plan = None
        if not 1 <= max_nodes <= 5000:
            raise ValueError("Hierarchy node budget must be between 1 and 5000.")
        fingerprint = fingerprint_filters(filters={"kind": "hierarchy-roots", "run": scenario_result_id})
        anchor = decode_keyset_cursor(cursor=cursor, fingerprint=fingerprint)
        if cursor is not None and (anchor is None or anchor.position is not None):
            raise ValueError("Invalid hierarchy root cursor.")
        root_cursor = (
            AttackResultKeysetCursor(timestamp=anchor.timestamp, attack_result_id=anchor.identifier)
            if anchor is not None
            else None
        )
        roots, has_more = await self._memory.get_scenario_root_deltas_async(
            scenario_result_id=scenario_result_id, cursor=root_cursor, limit=min(500, max_nodes)
        )
        deltas = await self._load_hierarchy_preview_async(
            scenario_result_id=scenario_result_id, roots=roots, max_nodes=max_nodes
        )
        aggregate = await self._get_hierarchy_aggregate_async(scenario_result_id=scenario_result_id, plan=plan)
        summary_plan = plan or self._progress_read_model._synthesize_legacy_plan(deltas=deltas)
        plan_lookup = ScenarioPlanLookup.from_plan(plan=summary_plan)
        results = tuple(
            self._progress_read_model._map_progress_delta(delta=delta, plan_lookup=plan_lookup) for delta in deltas
        )
        summary = self._progress_read_model._build_progress_summary(
            plan=summary_plan,
            plan_complete=plan is not None,
            results=results,
            active_group_ids=(),
            terminal=header_result.scenario_run_state
            in (ScenarioRunState.COMPLETED, ScenarioRunState.FAILED, ScenarioRunState.CANCELLED),
            objective_scorer_identifier=None,
            technique_details_by_group=self._progress_read_model._build_technique_details_by_group(
                deltas=deltas, results=results
            ),
        )
        raw_attempts = (
            aggregate.target_facing_attempts + aggregate.orchestration_attempts + aggregate.unknown_role_attempts
        )
        progress_snapshot = ScenarioProgressSnapshot(
            deltas=tuple(deltas),
            results=results,
            summary=summary,
            plan=summary_plan,
            has_more=has_more or raw_attempts > len(deltas),
        )

        hierarchy = self._progress_read_model.build_scenario_hierarchy(
            scenario_result_id=scenario_result_id,
            scenario_name=header_result.scenario_name,
            scenario_version=header_result.scenario_version,
            status=header_result.scenario_run_state,
            snapshot=progress_snapshot,
            max_nodes=max_nodes,
            overall_counts=self._hierarchy_counts(aggregate=aggregate, planned=summary.overall.planned),
            exact_total_errors=aggregate.raw_total_errors,
            exact_total_retries=aggregate.raw_total_retries,
            exact_retrying_attacks_count=aggregate.raw_retrying_attacks_count,
            exact_group_counts=aggregate.group_counts,
            root_result_ids=[root.attack_result_id for root in roots],
        )
        hierarchy.has_more = has_more
        if has_more and roots:
            hierarchy.next_cursor = encode_keyset_cursor(
                timestamp=roots[-1].timestamp,
                identifier=roots[-1].attack_result_id,
                fingerprint=fingerprint,
            )
        if cursor is None and not roots and raw_attempts:
            rootless, clipped = await self._memory.get_scenario_recount_summaries_async(
                scenario_result_id=scenario_result_id, limit=min(100, max_nodes)
            )
            hierarchy.diagnostics.rootless_result_ids = [result.attack_result_id for result in rootless]
            hierarchy.diagnostics.rootless_results_count = raw_attempts
            hierarchy.diagnostics.rootless_results_truncated = clipped

        return hierarchy

    async def get_run_hierarchy_node_async(
        self,
        *,
        scenario_result_id: str,
        attack_result_id: str,
        max_immediate_children: int = 200,
        children_cursor: str | None = None,
    ) -> ScenarioHierarchyNode | None:
        """
        Get bounded single-node hierarchy details and generic conversation projections without full-run hydration.

        Args:
            scenario_result_id: The persisted scenario run ID.
            attack_result_id: The target attack result ID.
            max_immediate_children: Maximum number of immediate child nodes to resolve.
            children_cursor: Continuation bound to this run, node, and stored child ordering.

        Returns:
            ScenarioHierarchyNode | None: The node details, or None if the node is not found in this run.
        """
        if not 1 <= max_immediate_children <= 500:
            raise ValueError("Hierarchy child page size must be between 1 and 500.")
        deltas = await self._memory.get_scenario_attack_result_deltas_by_ids_async(
            scenario_result_id=scenario_result_id,
            attack_result_ids=[attack_result_id],
        )
        if not deltas:
            return None

        target_delta = deltas[0]

        header_result = await self._memory.get_scenario_result_header_async(scenario_result_id=scenario_result_id)
        plan = None
        if header_result is not None:
            try:
                plan = self._load_run_plan(scenario_result=header_result)
            except (ValidationError, ValueError):
                logger.warning(
                    "Scenario run %s has invalid persisted plan metadata; treating the plan as unavailable.",
                    scenario_result_id,
                )
                plan = None

        plan_lookup = ScenarioPlanLookup.from_plan(plan=plan)
        target_result = self._progress_read_model._map_progress_delta(
            delta=target_delta,
            plan_lookup=plan_lookup,
        )

        child_ids = target_result.child_attack_result_ids
        fingerprint = fingerprint_filters(
            filters={
                "kind": "hierarchy-children",
                "run": scenario_result_id,
                "node": attack_result_id,
                "ordered_references": json.dumps(child_ids, separators=(",", ":")),
            }
        )
        anchor = decode_keyset_cursor(cursor=children_cursor, fingerprint=fingerprint)
        if children_cursor is not None and (
            anchor is None
            or anchor.position is None
            or not 0 <= anchor.position < len(child_ids)
            or anchor.identifier != target_delta.attack_result_id
        ):
            raise ValueError("Invalid or stale hierarchy child cursor.")
        child_offset = anchor.position if anchor is not None and anchor.position is not None else 0
        page_child_ids = child_ids[child_offset : child_offset + max_immediate_children]
        next_offset = child_offset + len(page_child_ids)
        next_children_cursor = (
            encode_keyset_cursor(
                timestamp=target_delta.timestamp,
                identifier=target_delta.attack_result_id,
                position=next_offset,
                fingerprint=fingerprint,
            )
            if next_offset < len(child_ids)
            else None
        )
        children_deltas: list[ScenarioAttackResultDelta] = []
        children_results: list[ScenarioProgressResult] = []
        if page_child_ids:
            children_deltas = list(
                await self._memory.get_scenario_attack_result_deltas_by_ids_async(
                    scenario_result_id=scenario_result_id,
                    attack_result_ids=page_child_ids,
                )
            )
            children_results = [
                self._progress_read_model._map_progress_delta(delta=d, plan_lookup=plan_lookup) for d in children_deltas
            ]

        conversations = await self._saved_conversation_reader.list_conversations_async(
            attack_result_id=attack_result_id
        )
        if conversations is None:
            return None

        node = self._progress_read_model.build_hierarchy_node(
            delta=target_delta,
            result=target_result,
            children_deltas=children_deltas,
            children_results=children_results,
            conversations=conversations.conversations,
            conversations_count=conversations.total_count,
            conversations_truncated=(
                conversations.pagination.has_more if conversations.pagination is not None else False
            ),
            children_truncated=child_offset > 0 or next_offset < len(child_ids),
            child_offset=child_offset,
            child_limit=max_immediate_children,
            next_children_cursor=next_children_cursor,
        )
        if node.has_decomposition:
            node.decomposition = await read_decomposition_async(
                memory=self._memory,
                attack_result_id=target_delta.attack_result_id,
                attack_metadata=target_delta.attack_metadata,
            )
        return node

    async def get_run_results_async(self, *, scenario_result_id: str) -> ScenarioResult | None:
        """
        Get the ScenarioResult for a completed scenario run.

        Args:
            scenario_result_id: The scenario result ID.

        Returns:
            ScenarioResult if the run is completed and results exist, None if not found.

        Raises:
            ScenarioRunNotCompletedError: If the run is not in a completed state.
        """
        return await self._get_run_results_for_states_async(
            scenario_result_id=scenario_result_id,
            allowed_states=(ScenarioRunState.COMPLETED,),
            unavailable_message="Results are only available for completed runs.",
        )

    async def get_run_artifacts_async(self, *, scenario_result_id: str) -> ScenarioResult | None:
        """
        Get saved results and evidence for a completed, failed, or cancelled run.

        Args:
            scenario_result_id (str): The scenario result ID.

        Returns:
            ScenarioResult | None: Saved run records, or None if the run was not found.

        Raises:
            ValueError: If the run is still active.
        """
        return await self._get_run_results_for_states_async(
            scenario_result_id=scenario_result_id,
            allowed_states=(ScenarioRunState.COMPLETED, ScenarioRunState.FAILED, ScenarioRunState.CANCELLED),
            unavailable_message="Artifacts are only available for terminal runs.",
        )

    async def _get_run_results_for_states_async(
        self,
        *,
        scenario_result_id: str,
        allowed_states: tuple[ScenarioRunState, ...],
        unavailable_message: str,
    ) -> ScenarioResult | None:
        results = await self._memory.get_scenario_results_async(scenario_result_ids=[scenario_result_id])
        if not results:
            return None

        scenario_result = results[0]
        run_response = await self._build_response_from_db_async(scenario_result=scenario_result)

        if run_response.status not in allowed_states:
            raise ScenarioRunNotCompletedError(f"{unavailable_message} Current status: '{run_response.status}'.")

        return scenario_result


_service_instance: ScenarioRunService | None = None


def peek_scenario_run_service() -> ScenarioRunService | None:
    """Return the existing service without constructing one for lifecycle inspection."""
    return _service_instance


def find_live_attack(attack_result_id: str) -> LiveAttack | None:
    """
    Find a running scan attack in the current service, without constructing one.

    Resolves the service on every call, so the lookup stays valid across service resets.

    Returns:
        LiveAttack | None: The running attack, or None when no active scan is running it.
    """
    service = peek_scenario_run_service()
    return service.find_live_attack(attack_result_id=attack_result_id) if service is not None else None


async def reset_scenario_run_service_async() -> None:
    """Close and discard the drained singleton."""
    global _service_instance
    if _service_instance is not None:
        await _service_instance.close_async()
        _service_instance = None


def get_scenario_run_service() -> ScenarioRunService:
    """
    Get the global scenario run service instance.

    On first call, reads ``max_concurrent_scenario_runs`` from ``app.state``
    (set by ``pyrit_backend`` CLI) if available, otherwise uses the default.

    Returns:
        The singleton ScenarioRunService instance.
    """
    global _service_instance
    if _service_instance is not None:
        return _service_instance

    max_runs = _DEFAULT_MAX_CONCURRENT_RUNS
    try:
        from pyrit.backend.main import app

        max_runs = getattr(app.state, "max_concurrent_scenario_runs", _DEFAULT_MAX_CONCURRENT_RUNS)
    except Exception:
        logger.debug(
            "Could not read max_concurrent_scenario_runs from the backend app; using the default.", exc_info=True
        )

    _service_instance = ScenarioRunService(max_concurrent_runs=max_runs)
    return _service_instance
